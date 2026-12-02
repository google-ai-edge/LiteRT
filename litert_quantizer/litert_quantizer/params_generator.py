# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Generate model tensor level quantization config."""

import collections
from collections.abc import Mapping, Sequence, Set as AbstractSet
import copy
import dataclasses
import heapq
from typing import Any, Optional
import warnings

import numpy as np

from ai_edge_litert.tools import flatbuffer_utils
from ai_edge_litert.tools import mmap_utils
from litert_quantizer import algorithm_manager
from litert_quantizer import default_policy as policy
from litert_quantizer import qtyping
from litert_quantizer import recipe_manager
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize
from litert_quantizer.algorithms.utils import common_utils
from litert_quantizer.utils import progress_utils
from litert_quantizer.utils import tfl_flatbuffer_utils

_QuantTrans = qtyping.QuantTransformation
_OpName = qtyping.TFLOperationName
_RangeMethod = naive_min_max_quantize.ActivationRangeMethod
_SUBRANGE_CHAIN_OPS = frozenset({
    qtyping.BuiltinOperator.SLICE,
    qtyping.BuiltinOperator.STRIDED_SLICE,
})


@dataclasses.dataclass(frozen=True)
class _SubgraphBoundaryCache:
  """Precomputed per-subgraph producer/consumer maps and I/O metadata."""

  producer_maps: Sequence[Mapping[int, qtyping.OperatorT]]
  consumer_maps: Sequence[Mapping[int, Sequence[qtyping.OperatorT]]]
  sg_input_sets: Sequence[AbstractSet[int]]
  sg_output_sets: Sequence[AbstractSet[int]]
  sg_in_range_methods: Sequence[_RangeMethod | None]
  sg_out_range_methods: Sequence[_RangeMethod | None]


@dataclasses.dataclass(frozen=True)
class _CompositeBoundaryContext:
  """Shared metadata for syncing a composite's boundary QSVs."""

  subgraph: qtyping.SubGraphT
  decomp_sg: qtyping.SubGraphT
  subgraph_inputs: AbstractSet[int]
  output_to_op: Mapping[int, qtyping.OperatorT]
  decomp_input_to_ops: Mapping[int, Sequence[qtyping.OperatorT]]
  model_recipe_manager: recipe_manager.RecipeManager | None
  op_quant_config: qtyping.OpQuantizationConfig | None
  sg_in_range_method: _RangeMethod | None
  comp_range_method: _RangeMethod | None
  decomp_in_range_method: _RangeMethod | None


def _build_tensor_producer_map(
    subgraph: qtyping.SubGraphT,
) -> Mapping[int, qtyping.OperatorT]:
  """Maps each non-negative output tensor index to its producing operator."""
  output_to_op: dict[int, qtyping.OperatorT] = {}
  operators = subgraph.operators if subgraph.operators is not None else ()
  for op in operators:
    outputs = op.outputs if op.outputs is not None else ()
    for out_idx in outputs:
      if out_idx >= 0:
        output_to_op[out_idx] = op
  return output_to_op


def _build_tensor_consumer_map(
    subgraph: qtyping.SubGraphT,
) -> Mapping[int, Sequence[qtyping.OperatorT]]:
  """Maps each non-negative input tensor index to its consuming operators."""
  input_to_ops: dict[int, list[qtyping.OperatorT]] = collections.defaultdict(
      list
  )
  operators = subgraph.operators if subgraph.operators is not None else ()
  for op in operators:
    inputs = op.inputs if op.inputs is not None else ()
    for in_idx in dict.fromkeys(inputs):
      if in_idx >= 0:
        input_to_ops[in_idx].append(op)
  return input_to_ops


def _get_config_activation_range_method(
    op_quant_config: qtyping.OpQuantizationConfig | None,
) -> _RangeMethod | None:
  """Returns the activation range method for a quantized op config.

  Args:
    op_quant_config: Quantization config for an operator, or None if the
      operator is not quantized.

  Returns:
    The resolved `ActivationRangeMethod`, or None if `op_quant_config` or its
    `activation_tensor_config` is None.
  """
  if (
      op_quant_config is None
      or op_quant_config.activation_tensor_config is None
  ):
    return None
  return naive_min_max_quantize.get_activation_range_method(
      op_quant_config.activation_tensor_config.algorithm_params
  )


def _has_range_method_mismatch(
    *methods: _RangeMethod | None,
) -> bool:
  """Returns True when at least two distinct non-None range methods exist."""
  return len({method for method in methods if method is not None}) > 1


def _copy_qsv(
    qsv: qtyping.QSV, *, strip_histogram: bool = False
) -> qtyping.QSV:
  """Copies a QSV dict (copy-on-write without deep-copying histograms)."""
  copied = dict(qsv) if isinstance(qsv, dict) else copy.deepcopy(qsv)
  if strip_histogram and isinstance(copied, dict):
    copied.pop('histogram', None)
  return copied


def _reshape_qsv_for_tensor(
    qsv: qtyping.QSV,
    tensor: qtyping.TensorT | None,
    *,
    src_tensor: qtyping.TensorT | None = None,
    strip_histogram: bool = False,
) -> qtyping.QSV:
  """Copies a QSV dict and sizes scalar min/max arrays to match `tensor` rank."""
  copied = _copy_qsv(qsv, strip_histogram=strip_histogram)
  if tensor is None or not isinstance(copied, dict):
    return copied
  dst_rank = max(len(tensor.shape) if tensor.shape is not None else 1, 1)
  src_rank = (
      max(len(src_tensor.shape) if src_tensor.shape is not None else 1, 1)
      if src_tensor is not None
      else None
  )
  target_shape = (1,) * dst_rank
  for key in ('min', 'max'):
    val = copied.get(key)
    if (
        isinstance(val, np.ndarray)
        and val.size == 1
        and val.shape != target_shape
        and (src_rank is None or val.ndim == src_rank)
    ):
      copied[key] = val.reshape(target_shape)
  return copied


def _sync_boundary_pair(
    model_qsvs: dict[str, qtyping.QSV],
    primary_name: str,
    secondary_name: str,
    *,
    strip_primary: bool,
    strip_secondary: bool,
) -> None:
  """Mirrors a boundary QSV between `primary_name` and `secondary_name`."""
  if primary_name in model_qsvs:
    src = model_qsvs[primary_name]
    model_qsvs[secondary_name] = _copy_qsv(src, strip_histogram=strip_secondary)
    if strip_primary:
      model_qsvs[primary_name] = _copy_qsv(src, strip_histogram=True)
  elif secondary_name in model_qsvs:
    src = model_qsvs[secondary_name]
    model_qsvs[primary_name] = _copy_qsv(src, strip_histogram=strip_primary)
    if strip_secondary:
      model_qsvs[secondary_name] = _copy_qsv(src, strip_histogram=True)


def _write_or_merge_backfilled_qsv(
    model_qsvs: dict[str, qtyping.QSV],
    decomp_name: str,
    src_qsv: qtyping.QSV,
    written_tensors: set[str],
    *,
    replace_existing: bool,
) -> None:
  """Writes or merges a backfilled QSV into `model_qsvs[decomp_name]`."""
  if replace_existing:
    model_qsvs[decomp_name] = src_qsv
    written_tensors.add(decomp_name)
    return
  prev_qsv = model_qsvs[decomp_name]
  if (
      isinstance(prev_qsv, dict)
      and isinstance(src_qsv, dict)
      and 'min' in prev_qsv
      and 'max' in prev_qsv
      and 'min' in src_qsv
      and 'max' in src_qsv
  ):
    model_qsvs[decomp_name] = {
        'min': np.minimum(prev_qsv['min'], src_qsv['min']),
        'max': np.maximum(prev_qsv['max'], src_qsv['max']),
    }


_BACKFILL_FLOAT_TENSOR_TYPES = frozenset((
    qtyping.TensorType.FLOAT32,
    qtyping.TensorType.FLOAT16,
    qtyping.TensorType.FLOAT64,
))


class ParamsGenerator:
  """Generate model tensor level quantization parameters."""

  def __init__(self, float_tflite: qtyping.ModelT):
    self.float_model: qtyping.ModelT = float_tflite

    if not tfl_flatbuffer_utils.is_float_model(self.float_model):
      warnings.warn(
          'Input model is already partially quantized. Proceeding with'
          ' re-quantization; existing quantized tensors will remain unchanged'
          ' regardless of the selected recipe.'
      )

    self._check_tensor_names_are_unique()
    self.buffer_to_tensors: dict[int, list[Any]] = (
        tfl_flatbuffer_utils.buffer_to_tensors(self.float_model)
    )
    self.model_quant_results: dict[str, qtyping.TensorTransformationParams] = {}
    self._tensor_quant_params_cache = common_utils.TensorQuantParamsCache()

  def _get_total_operations(self) -> int:
    """Returns the total number of operations.

    This is the total number of operations to process in order to generate
    quantization parameters.
    """
    total_ops = sum(
        len(subgraph.operators)
        + 2  # Input and output operators.
        for subgraph in self.float_model.subgraphs
    )
    return total_ops

  def generate_quantization_parameters(
      self,
      model_recipe_manager: recipe_manager.RecipeManager,
      model_qsvs: Optional[dict[str, qtyping.QSV]] = None,
      enable_progress_bar: bool | None = None,
  ) -> dict[str, qtyping.TensorTransformationParams]:
    """Generate the quantization parameters for the model.

    Args:
      model_recipe_manager: The recipe manager for the model.
      model_qsvs: Quantization statistics values (QSVs) for the model. This is
        obtained through calibration process.
      enable_progress_bar: Whether to enable the progress bar. By default, it is
        disabled for smaller models and enabled for larger models.

    Returns:
      model_quant_results: The quantization parameters for tensors in the model.

    Raises:
      RuntimeError: If the calibration dataset is required but not provided.
      ValueError: If multiple quantized `odml.split_cache_attention` composites
        share the same `decompositionSubgraphIndex`.
    """
    if model_recipe_manager.need_calibration() and not model_qsvs:
      raise RuntimeError(
          'Model quantization statistics values (QSVs) are required for the'
          ' input recipe. This can be obtained by running calibration on sample'
          ' dataset.'
      )

    # Shallow-copy outer and per-tensor dicts so boundary sync and
    # materialization updates never mutate the caller's calibration dictionary
    # without deep-copying multi-thousand-bin histograms.
    working_qsvs = (
        {k: _copy_qsv(v) for k, v in model_qsvs.items()}
        if model_qsvs is not None
        else {}
    )

    skip_subgraphs = self._collect_skip_subgraphs(model_recipe_manager)
    boundary_cache = None
    backfilled_tensors: AbstractSet[str] = frozenset()
    if working_qsvs:
      boundary_cache = self._build_subgraph_boundary_cache(model_recipe_manager)
      backfilled_tensors = self._sync_all_composite_boundary_qsvs(
          working_qsvs,
          model_recipe_manager=model_recipe_manager,
          skip_subgraphs=skip_subgraphs,
          boundary_cache=boundary_cache,
      )

    refreshed_backfilled_tensors: set[str] = set()
    total_ops = self._get_total_operations()
    with progress_utils.ProgressBar(
        total_ops,
        'Generating Quantization Parameters:',
        enable=enable_progress_bar,
        # Progress bar will be skipped for smaller models.
    ) as progress_bar:
      for sg_ind in self._get_subgraph_materialization_order():
        subgraph = self.float_model.subgraphs[sg_ind]

        graph_info = qtyping.GraphInfo(
            subgraph.tensors, self.float_model.buffers
        )
        # Add input/output operators to the subgraph.
        subgraph_operators = subgraph.operators + (
            tfl_flatbuffer_utils.get_subgraph_input_output_operators(subgraph)
        )
        for subgraph_op_id, op in enumerate(subgraph_operators):
          progress_bar.update_single_step()
          if isinstance(op, qtyping.IOOperator):
            subgraph_op_id = -1  # Virtual op, no real id.
          op_key, algorithm_name, op_quant_config = (
              self._resolve_op_quant_config(op, subgraph, model_recipe_manager)
          )
          if op_key is None:
            op_quant_results = self._get_params_for_no_quant_op(
                subgraph_op_id, op, subgraph.tensors
            )
            self._update_model_quant_results(op_quant_results)
            continue

          if sg_ind in skip_subgraphs:
            algorithm_name = algorithm_manager.AlgorithmName.NO_QUANTIZE

          if (
              algorithm_name == algorithm_manager.AlgorithmName.NO_QUANTIZE
              or op_quant_config is None
          ):
            side_effect_subgraphs = (
                tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op)
            )
            skip_subgraphs.update(side_effect_subgraphs)

            op_quant_results = self._get_params_for_no_quant_op(
                subgraph_op_id, op, subgraph.tensors
            )

          else:
            if op_key == _OpName.STABLEHLO_COMPOSITE and working_qsvs:
              comp_info = self._get_composite_decomp_sg_idx(op)
              if comp_info is not None and comp_info[1] not in skip_subgraphs:
                comp_name, decomp_sg_idx = comp_info
                if comp_name == policy.SPLIT_CACHE_ATTENTION_COMPOSITE:
                  # Re-sync right before materializing in case earlier ops
                  # updated `working_qsvs` after the upfront pre-pass.
                  self._sync_composite_boundary_qsvs(
                      op,
                      subgraph,
                      working_qsvs,
                      model_recipe_manager=model_recipe_manager,
                      op_quant_config=op_quant_config,
                      sg_ind=sg_ind,
                      boundary_cache=boundary_cache,
                  )
                else:
                  self._refresh_composite_input_qsvs(
                      op,
                      subgraph,
                      decomp_sg_idx,
                      working_qsvs,
                      backfilled_tensors=backfilled_tensors,
                      refreshed_tensors=refreshed_backfilled_tensors,
                      model_recipe_manager=model_recipe_manager,
                      op_quant_config=op_quant_config,
                      sg_ind=sg_ind,
                      boundary_cache=boundary_cache,
                  )
            op_info = qtyping.OpInfo(
                op, op_key, subgraph_op_id, op_quant_config
            )
            # Step2: query algorithm_manager to get/call the related function.
            materialize_func = algorithm_manager.get_quantization_func(
                algorithm_name,
                op_key,
                qtyping.QuantizeMode.MATERIALIZE,
            )
            op_quant_results = materialize_func(
                op_info=op_info,
                graph_info=graph_info,
                tensor_name_to_qsv=working_qsvs,
                tensor_quant_params_cache=self._tensor_quant_params_cache,
            )
          # Reclaim memory for op's tensors that have data.
          for tensor_idx in list(op.inputs):
            if tensor_idx != -1:
              buffer_idx = subgraph.tensors[tensor_idx].buffer
              if (
                  buffer := self.float_model.buffers[buffer_idx]
              ).data is not None:
                mmap_utils.advise_dont_need(buffer.data)

          # Step3: update the results.
          self._update_model_quant_results(op_quant_results)
    self._post_process_results()
    return self.model_quant_results

  def _resolve_op_quant_config(
      self,
      op: qtyping.OperatorT | qtyping.IOOperator,
      subgraph: qtyping.SubGraphT,
      model_recipe_manager: recipe_manager.RecipeManager,
  ) -> tuple[
      qtyping.TFLOperationName | None,
      str,
      qtyping.OpQuantizationConfig | None,
  ]:
    """Resolves op key, algorithm name, and quantization config for `op`.

    Args:
      op: Subgraph operator or virtual `IOOperator` to resolve.
      subgraph: Enclosing subgraph containing `op`.
      model_recipe_manager: Recipe manager supplying quantization configs.

    Returns:
      A `(op_key, algorithm_name, op_quant_config)` tuple. `op_key` is None
      (with `NO_QUANTIZE` and `op_quant_config=None`) if `op`'s builtin code is
      not in `TFL_OP_CODE_TO_NAME`. `op_quant_config` is None when no recipe
      rule matches the op.
    """
    if isinstance(op, qtyping.IOOperator):
      op_scope = tfl_flatbuffer_utils.get_op_scope(
          op, subgraph.tensors, subgraph_name=subgraph.name
      )
      algorithm_name, op_quant_config = (
          model_recipe_manager.get_quantization_configs(op.op_key, op_scope)
      )
      return op.op_key, algorithm_name, op_quant_config

    op_code_obj = self.float_model.operatorCodes[op.opcodeIndex]
    op_code = op_code_obj.builtinCode
    if op_code not in tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME:
      return None, algorithm_manager.AlgorithmName.NO_QUANTIZE, None
    op_key = tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME[op_code]

    op_scope = tfl_flatbuffer_utils.get_op_scope(
        op, subgraph.tensors, subgraph_name=subgraph.name
    )
    algorithm_name, op_quant_config = (
        model_recipe_manager.get_quantization_configs(op_key, op_scope)
    )
    if policy.is_non_quantizable_composite_op(
        op
    ) or policy.is_non_quantizable_custom_op(op_code_obj):
      algorithm_name = algorithm_manager.AlgorithmName.NO_QUANTIZE
    return op_key, algorithm_name, op_quant_config

  def _collect_skip_subgraphs(
      self,
      model_recipe_manager: recipe_manager.RecipeManager,
  ) -> set[int]:
    """Collects subgraph indices disabled by NO_QUANTIZE composite ops."""
    skip_subgraphs: set[int] = set()
    queue: collections.deque[int] = collections.deque()
    subgraphs = (
        self.float_model.subgraphs
        if self.float_model.subgraphs is not None
        else ()
    )
    num_subgraphs = len(subgraphs)

    def _enqueue(side_sg: int) -> None:
      if 0 <= side_sg < num_subgraphs and side_sg not in skip_subgraphs:
        skip_subgraphs.add(side_sg)
        queue.append(side_sg)

    for subgraph in subgraphs:
      operators = subgraph.operators if subgraph.operators is not None else ()
      for op in operators:
        side_sgs = tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op)
        if not side_sgs:
          continue
        op_key, algorithm_name, op_quant_config = self._resolve_op_quant_config(
            op, subgraph, model_recipe_manager
        )
        if op_key is not None and (
            algorithm_name == algorithm_manager.AlgorithmName.NO_QUANTIZE
            or op_quant_config is None
        ):
          for side_sg in side_sgs:
            _enqueue(side_sg)

    # Transitively skip any nested composite/control-flow subgraphs referenced
    # inside an already-skipped subgraph regardless of subgraph order.
    while queue:
      sg_ind = queue.popleft()
      sg_ops = subgraphs[sg_ind].operators
      for op in sg_ops if sg_ops is not None else ():
        for side_sg in tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op):
          _enqueue(side_sg)
    return skip_subgraphs

  def _get_subgraph_materialization_order(self) -> Sequence[int]:
    """Returns subgraph indices ordered so callers precede callee subgraphs."""
    num_subgraphs = len(self.float_model.subgraphs)
    callees: list[set[int]] = [set() for _ in range(num_subgraphs)]
    in_degree = [0] * num_subgraphs
    for sg_ind, subgraph in enumerate(self.float_model.subgraphs):
      operators = subgraph.operators if subgraph.operators is not None else ()
      for op in operators:
        for side_sg in tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op):
          if (
              0 <= side_sg < num_subgraphs
              and side_sg != sg_ind
              and side_sg not in callees[sg_ind]
          ):
            callees[sg_ind].add(side_sg)
            in_degree[side_sg] += 1

    ready = [idx for idx in range(num_subgraphs) if in_degree[idx] == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
      sg_ind = heapq.heappop(ready)
      order.append(sg_ind)
      for callee_ind in callees[sg_ind]:
        in_degree[callee_ind] -= 1
        if in_degree[callee_ind] == 0:
          heapq.heappush(ready, callee_ind)

    if len(order) < num_subgraphs:
      visited = set(order)
      order.extend(idx for idx in range(num_subgraphs) if idx not in visited)
    return order

  def _get_composite_decomp_sg_idx(
      self, op: qtyping.OperatorT | qtyping.IOOperator
  ) -> tuple[str, int] | None:
    """Returns `(composite_name, decomp_sg_idx)` for valid composites.

    Args:
      op: Operator or virtual `IOOperator` to inspect.

    Returns:
      A `(composite_name, decomp_sg_idx)` tuple if `op` is a
      `STABLEHLO_COMPOSITE` with a non-empty name and in-range
      `decompositionSubgraphIndex`, or None otherwise (including for
      `IOOperator`).
    """
    if isinstance(op, qtyping.IOOperator):
      return None
    opts = flatbuffer_utils.get_options_as(
        op, qtyping.StableHLOCompositeOptionsT
    )
    if not opts:
      return None
    decomp_sg_idx = opts.decompositionSubgraphIndex
    if decomp_sg_idx < 0 or decomp_sg_idx >= len(self.float_model.subgraphs):
      return None
    comp_name = tfl_flatbuffer_utils.decode_name(opts.name)
    if comp_name is None:
      return None
    return comp_name, int(decomp_sg_idx)

  def _get_split_cache_attention_decomp_sg_idx(
      self, op: qtyping.OperatorT | qtyping.IOOperator
  ) -> int | None:
    """Returns decomposition subgraph index for `odml.split_cache_attention`.

    Args:
      op: Operator or virtual `IOOperator` to inspect.

    Returns:
      The decomposition subgraph index if `op` is a valid
      `odml.split_cache_attention` composite, or None otherwise.
    """
    comp_info = self._get_composite_decomp_sg_idx(op)
    if (
        comp_info is None
        or comp_info[0] != policy.SPLIT_CACHE_ATTENTION_COMPOSITE
    ):
      return None
    return comp_info[1]

  def _has_const_buffer_data(self, tensor: qtyping.TensorT) -> bool:
    """Returns True if `tensor` references a valid non-empty buffer."""
    buffers = self.float_model.buffers
    if buffers is None or not (0 <= tensor.buffer < len(buffers)):
      return False
    buf_data = buffers[tensor.buffer].data
    return buf_data is not None and len(buf_data) > 0

  def _resolve_composite_call_site_qsv(
      self,
      call_tensor: qtyping.TensorT,
      call_name: str,
      model_qsvs: dict[str, qtyping.QSV],
      *,
      allow_const: bool,
      mismatch: bool,
      target_tensor: qtyping.TensorT | None = None,
  ) -> qtyping.QSV | None:
    """Resolves a call-site tensor's QSV (or float constant range) for backfill.

    Args:
      call_tensor: Call-site tensor in the caller subgraph.
      call_name: Decoded name of `call_tensor`.
      model_qsvs: Mutable mapping from tensor name to calibration QSV dict.
      allow_const: Whether constant float buffer data may be used when
        `call_name` is absent from `model_qsvs`.
      mismatch: Whether call-site and decomposition boundary activation range
        methods disagree (strips `'histogram'` from `model_qsvs[call_name]`).
      target_tensor: Optional destination tensor whose rank sizes scalar
        min/max QSV arrays (defaults to `call_tensor`).

    Returns:
      A copied QSV dict ready to write into the decomposition boundary tensor,
      or None if neither a calibration QSV nor valid float constant data exists.
    """
    dst_tensor = target_tensor if target_tensor is not None else call_tensor
    if mismatch and call_name in model_qsvs:
      model_qsvs[call_name] = _copy_qsv(
          model_qsvs[call_name], strip_histogram=True
      )
    is_const = self._has_const_buffer_data(call_tensor)
    if call_name in model_qsvs:
      return _copy_qsv(model_qsvs[call_name], strip_histogram=is_const)
    if (
        allow_const
        and is_const
        and call_tensor.type in _BACKFILL_FLOAT_TENSOR_TYPES
    ):
      tensor_data = tfl_flatbuffer_utils.get_tensor_data(
          call_tensor, self.float_model.buffers
      )
      if tensor_data is not None and tensor_data.size > 0:
        min_valid, max_valid = naive_min_max_quantize.DEFAULT_VALID_RANGE
        valid = tensor_data[
            np.isfinite(tensor_data)
            & (tensor_data > min_valid)
            & (tensor_data < max_valid)
        ]
        if valid.size > 0:
          return _reshape_qsv_for_tensor(
              {
                  'min': np.array([float(np.min(valid))], dtype=np.float32),
                  'max': np.array([float(np.max(valid))], dtype=np.float32),
              },
              dst_tensor,
          )
    return None

  def _build_subgraph_boundary_cache(
      self,
      model_recipe_manager: recipe_manager.RecipeManager | None,
  ) -> _SubgraphBoundaryCache:
    """Precomputes per-subgraph boundary maps, I/O sets, and range methods.

    Args:
      model_recipe_manager: Recipe manager for resolving subgraph `INPUT`/
        `OUTPUT` activation range methods, or None to populate those entries
        with None.

    Returns:
      A `_SubgraphBoundaryCache` aligned with `self.float_model.subgraphs`.
    """
    subgraphs = self.float_model.subgraphs
    producer_maps = [_build_tensor_producer_map(sg) for sg in subgraphs]
    consumer_maps = [_build_tensor_consumer_map(sg) for sg in subgraphs]
    sg_input_sets = [
        frozenset(sg.inputs) if sg.inputs is not None else frozenset()
        for sg in subgraphs
    ]
    sg_output_sets = [
        frozenset(sg.outputs) if sg.outputs is not None else frozenset()
        for sg in subgraphs
    ]
    sg_in_range_methods: list[_RangeMethod | None] = []
    sg_out_range_methods: list[_RangeMethod | None] = []
    for sg in subgraphs:
      if model_recipe_manager is None:
        sg_in_range_methods.append(None)
        sg_out_range_methods.append(None)
      else:
        sg_in_op, sg_out_op = (
            tfl_flatbuffer_utils.get_subgraph_input_output_operators(sg)
        )
        sg_in_range_methods.append(
            self._get_op_activation_range_method(
                sg_in_op, sg, model_recipe_manager
            )
        )
        sg_out_range_methods.append(
            self._get_op_activation_range_method(
                sg_out_op, sg, model_recipe_manager
            )
        )
    return _SubgraphBoundaryCache(
        producer_maps=producer_maps,
        consumer_maps=consumer_maps,
        sg_input_sets=sg_input_sets,
        sg_output_sets=sg_output_sets,
        sg_in_range_methods=sg_in_range_methods,
        sg_out_range_methods=sg_out_range_methods,
    )

  def _has_composite_boundary_mismatch(
      self,
      sg_ind: int,
      decomp_sg_idx: int,
      call_idx: int,
      decomp_idx: int,
      comp_range_method: _RangeMethod | None,
      *,
      is_input: bool,
      model_recipe_manager: recipe_manager.RecipeManager | None,
      boundary_cache: _SubgraphBoundaryCache,
  ) -> bool:
    """Returns True when quantized ops across a composite boundary disagree.

    Args:
      sg_ind: Index of the caller subgraph.
      decomp_sg_idx: Index of the decomposition subgraph.
      call_idx: Tensor index in the caller subgraph.
      decomp_idx: Corresponding tensor index in the decomposition subgraph.
      comp_range_method: Activation range method of the composite op, or None.
      is_input: True for a composite input pair, False for an output pair.
      model_recipe_manager: Recipe manager for op lookups, or None to return
        False immediately.
      boundary_cache: Precomputed per-subgraph boundary metadata.

    Returns:
      True if at least two distinct non-None range methods touch the boundary.
    """
    if model_recipe_manager is None:
      return False
    subgraph = self.float_model.subgraphs[sg_ind]
    decomp_sg = self.float_model.subgraphs[decomp_sg_idx]
    methods: list[_RangeMethod | None] = [comp_range_method]
    if is_input:
      chain = self._trace_single_source_chain(
          subgraph,
          call_idx,
          output_to_op=boundary_cache.producer_maps[sg_ind],
      )
      root_idx = chain[0]
      if root_idx in boundary_cache.sg_input_sets[sg_ind]:
        methods.append(boundary_cache.sg_in_range_methods[sg_ind])
      if (
          producer_op := boundary_cache.producer_maps[sg_ind].get(root_idx)
      ) is not None:
        methods.append(
            self._get_op_activation_range_method(
                producer_op, subgraph, model_recipe_manager
            )
        )
      for idx in chain[1:]:
        if (
            chain_op := boundary_cache.producer_maps[sg_ind].get(idx)
        ) is not None:
          methods.append(
              self._get_op_activation_range_method(
                  chain_op, subgraph, model_recipe_manager
              )
          )
      if decomp_idx in boundary_cache.sg_input_sets[decomp_sg_idx]:
        methods.append(boundary_cache.sg_in_range_methods[decomp_sg_idx])
      for consumer_op in boundary_cache.consumer_maps[decomp_sg_idx].get(
          decomp_idx, ()
      ):
        methods.append(
            self._get_op_activation_range_method(
                consumer_op, decomp_sg, model_recipe_manager
            )
        )
    else:
      if call_idx in boundary_cache.sg_output_sets[sg_ind]:
        methods.append(boundary_cache.sg_out_range_methods[sg_ind])
      for consumer_op in boundary_cache.consumer_maps[sg_ind].get(call_idx, ()):
        methods.append(
            self._get_op_activation_range_method(
                consumer_op, subgraph, model_recipe_manager
            )
        )
      if decomp_idx in boundary_cache.sg_output_sets[decomp_sg_idx]:
        methods.append(boundary_cache.sg_out_range_methods[decomp_sg_idx])
      if (
          producer_op := boundary_cache.producer_maps[decomp_sg_idx].get(
              decomp_idx
          )
      ) is not None:
        methods.append(
            self._get_op_activation_range_method(
                producer_op, decomp_sg, model_recipe_manager
            )
        )
    return _has_range_method_mismatch(*methods)

  def _strip_input_chain_histograms(
      self,
      subgraph: qtyping.SubGraphT,
      sg_ind: int,
      call_idx: int,
      model_qsvs: dict[str, qtyping.QSV],
      boundary_cache: _SubgraphBoundaryCache,
  ) -> None:
    """Strips `'histogram'` across an input tensor's single-source chain."""
    chain = self._trace_single_source_chain(
        subgraph,
        call_idx,
        output_to_op=boundary_cache.producer_maps[sg_ind],
    )
    for idx in chain:
      t_name = tfl_flatbuffer_utils.get_tensor_name(subgraph.tensors[idx])
      if t_name in model_qsvs:
        model_qsvs[t_name] = _copy_qsv(model_qsvs[t_name], strip_histogram=True)

  def _backfill_composite_decomp_boundary_qsvs(
      self,
      op: qtyping.OperatorT,
      subgraph: qtyping.SubGraphT,
      decomp_sg_idx: int,
      model_qsvs: dict[str, qtyping.QSV],
      backfilled_tensors: set[str],
      model_recipe_manager: recipe_manager.RecipeManager | None = None,
      op_quant_config: qtyping.OpQuantizationConfig | None = None,
      *,
      sg_ind: int | None = None,
      boundary_cache: _SubgraphBoundaryCache | None = None,
  ) -> None:
    """Backfills missing decomposition boundary QSVs from call-site tensors.

    When a runtime delegate (such as XNNPACK for `odml.rms_norm`) executes a
    `STABLEHLO_COMPOSITE` directly during profiler-based calibration, the
    decomposition subgraph is never invoked so its boundary I/O tensors are
    absent from `model_qsvs`. Copy call-site activation QSVs (or derive min/max
    from constant float input buffers) into missing decomposition boundary
    tensors, reconciling mismatched boundary range methods; if multiple call
    sites populate the same tensor, merge their min/max ranges and drop any
    per-site histogram.

    Args:
      op: The `STABLEHLO_COMPOSITE` operator at the call site.
      subgraph: Subgraph containing `op`.
      decomp_sg_idx: Index of the composite's decomposition subgraph.
      model_qsvs: Mutable mapping from tensor name to calibration QSV dict.
      backfilled_tensors: Set of tensor names backfilled in this upfront pass.
      model_recipe_manager: Optional recipe manager used to inspect boundary
        activation range methods.
      op_quant_config: Optional quantization config for the composite op.
      sg_ind: Optional index of `subgraph` in `self.float_model.subgraphs`.
      boundary_cache: Optional precomputed per-subgraph boundary metadata.
    """
    decomp_sg = self.float_model.subgraphs[decomp_sg_idx]
    if boundary_cache is None:
      boundary_cache = self._build_subgraph_boundary_cache(model_recipe_manager)
    if sg_ind is None:
      sg_ind = self.float_model.subgraphs.index(subgraph)
    comp_range_method = _get_config_activation_range_method(op_quant_config)
    pairs = (
        (
            op.inputs if op.inputs is not None else (),
            decomp_sg.inputs if decomp_sg.inputs is not None else (),
            True,
        ),
        (
            op.outputs if op.outputs is not None else (),
            decomp_sg.outputs if decomp_sg.outputs is not None else (),
            False,
        ),
    )
    for call_indices, decomp_indices, is_input in pairs:
      for call_idx, decomp_idx in zip(
          call_indices, decomp_indices, strict=True
      ):
        if call_idx < 0 or decomp_idx < 0:
          continue
        mismatch = self._has_composite_boundary_mismatch(
            sg_ind,
            decomp_sg_idx,
            call_idx,
            decomp_idx,
            comp_range_method,
            is_input=is_input,
            model_recipe_manager=model_recipe_manager,
            boundary_cache=boundary_cache,
        )
        decomp_name = tfl_flatbuffer_utils.get_tensor_name(
            decomp_sg.tensors[decomp_idx]
        )
        call_tensor = subgraph.tensors[call_idx]
        call_name = tfl_flatbuffer_utils.get_tensor_name(call_tensor)
        if is_input and mismatch:
          self._strip_input_chain_histograms(
              subgraph, sg_ind, call_idx, model_qsvs, boundary_cache
          )
        if (
            decomp_name in model_qsvs
            and decomp_name not in backfilled_tensors
        ):
          if mismatch:
            if call_name in model_qsvs:
              model_qsvs[call_name] = _copy_qsv(
                  model_qsvs[call_name], strip_histogram=True
              )
            model_qsvs[decomp_name] = _copy_qsv(
                model_qsvs[decomp_name], strip_histogram=True
            )
          continue
        src_qsv = self._resolve_composite_call_site_qsv(
            call_tensor,
            call_name,
            model_qsvs,
            allow_const=is_input,
            mismatch=mismatch,
            target_tensor=decomp_sg.tensors[decomp_idx],
        )
        if src_qsv is None:
          continue
        _write_or_merge_backfilled_qsv(
            model_qsvs,
            decomp_name,
            src_qsv,
            backfilled_tensors,
            replace_existing=decomp_name not in model_qsvs,
        )

  def _refresh_composite_input_qsvs(
      self,
      op: qtyping.OperatorT,
      subgraph: qtyping.SubGraphT,
      decomp_sg_idx: int,
      model_qsvs: dict[str, qtyping.QSV],
      *,
      backfilled_tensors: AbstractSet[str],
      refreshed_tensors: set[str],
      model_recipe_manager: recipe_manager.RecipeManager | None = None,
      op_quant_config: qtyping.OpQuantizationConfig | None = None,
      sg_ind: int | None = None,
      boundary_cache: _SubgraphBoundaryCache | None = None,
  ) -> None:
    """Reconciles composite input QSVs right before materializing `op`.

    Refreshes previously backfilled decomposition inputs from updated call-site
    QSVs, and re-strips mismatched call-site histograms for pre-existing
    calibrated decomposition inputs without overwriting them.

    Args:
      op: The `STABLEHLO_COMPOSITE` operator about to materialize.
      subgraph: Subgraph containing `op`.
      decomp_sg_idx: Index of the composite's decomposition subgraph.
      model_qsvs: Mutable mapping from tensor name to calibration QSV dict.
      backfilled_tensors: Set of decomposition tensor names that were
        originally missing and backfilled during the upfront pre-pass.
      refreshed_tensors: Set of tensor names already refreshed during
        materialization (tracks first-site replacement vs. multi-site merge).
      model_recipe_manager: Optional recipe manager used to inspect boundary
        activation range methods.
      op_quant_config: Optional quantization config for the composite op.
      sg_ind: Optional index of `subgraph` in `self.float_model.subgraphs`.
      boundary_cache: Optional precomputed per-subgraph boundary metadata.
    """
    decomp_sg = self.float_model.subgraphs[decomp_sg_idx]
    if boundary_cache is None:
      boundary_cache = self._build_subgraph_boundary_cache(model_recipe_manager)
    if sg_ind is None:
      sg_ind = self.float_model.subgraphs.index(subgraph)
    comp_range_method = _get_config_activation_range_method(op_quant_config)
    op_inputs = op.inputs if op.inputs is not None else ()
    decomp_inputs = decomp_sg.inputs if decomp_sg.inputs is not None else ()
    for call_idx, decomp_idx in zip(op_inputs, decomp_inputs, strict=True):
      if call_idx < 0 or decomp_idx < 0:
        continue
      decomp_name = tfl_flatbuffer_utils.get_tensor_name(
          decomp_sg.tensors[decomp_idx]
      )
      in_mismatch = self._has_composite_boundary_mismatch(
          sg_ind,
          decomp_sg_idx,
          call_idx,
          decomp_idx,
          comp_range_method,
          is_input=True,
          model_recipe_manager=model_recipe_manager,
          boundary_cache=boundary_cache,
      )
      call_tensor = subgraph.tensors[call_idx]
      call_name = tfl_flatbuffer_utils.get_tensor_name(call_tensor)
      if in_mismatch:
        self._strip_input_chain_histograms(
            subgraph, sg_ind, call_idx, model_qsvs, boundary_cache
        )
      if decomp_name not in backfilled_tensors:
        continue
      src_qsv = self._resolve_composite_call_site_qsv(
          call_tensor,
          call_name,
          model_qsvs,
          allow_const=True,
          mismatch=in_mismatch,
          target_tensor=decomp_sg.tensors[decomp_idx],
      )
      if src_qsv is None:
        continue
      _write_or_merge_backfilled_qsv(
          model_qsvs,
          decomp_name,
          src_qsv,
          refreshed_tensors,
          replace_existing=decomp_name not in refreshed_tensors,
      )

  def _get_op_activation_range_method(
      self,
      op: qtyping.OperatorT | qtyping.IOOperator,
      subgraph: qtyping.SubGraphT,
      model_recipe_manager: recipe_manager.RecipeManager | None,
  ) -> _RangeMethod | None:
    """Returns the activation range method if `op` quantizes activations.

    Args:
      op: Operator or virtual `IOOperator` to query.
      subgraph: Enclosing subgraph containing `op`.
      model_recipe_manager: Recipe manager for config lookup, or None to return
        None immediately.

    Returns:
      The resolved `ActivationRangeMethod`, or None if `model_recipe_manager`
      is None, `op` is unquantized (`NO_QUANTIZE`), or its config has no
      activation quantization config.
    """
    if model_recipe_manager is None:
      return None
    op_key, algorithm_name, op_quant_config = self._resolve_op_quant_config(
        op, subgraph, model_recipe_manager
    )
    if (
        op_key is None
        or algorithm_name == algorithm_manager.AlgorithmName.NO_QUANTIZE
    ):
      return None
    return _get_config_activation_range_method(op_quant_config)

  def _sync_all_composite_boundary_qsvs(
      self,
      model_qsvs: dict[str, qtyping.QSV],
      model_recipe_manager: recipe_manager.RecipeManager | None = None,
      *,
      skip_subgraphs: set[int] | None = None,
      boundary_cache: _SubgraphBoundaryCache | None = None,
  ) -> AbstractSet[str]:
    """Pre-syncs composite boundary QSVs across all subgraphs.

    Args:
      model_qsvs: Mutable mapping from tensor names to QSV dictionaries.
      model_recipe_manager: Optional recipe manager used to skip `NO_QUANTIZE`
        composites and reconcile boundary activation range methods.
      skip_subgraphs: Optional precomputed set of skipped subgraph indices.
      boundary_cache: Optional precomputed per-subgraph boundary metadata.

    Returns:
      Set of decomposition boundary tensor names backfilled from call-site
      tensors during this pre-pass.

    Raises:
      ValueError: If multiple quantized `odml.split_cache_attention` ops share
        the same `decompositionSubgraphIndex`.
    """
    if not model_qsvs or not self.float_model.subgraphs:
      return set()
    if skip_subgraphs is None:
      skip_subgraphs = (
          self._collect_skip_subgraphs(model_recipe_manager)
          if model_recipe_manager is not None
          else set()
      )
    if boundary_cache is None:
      boundary_cache = self._build_subgraph_boundary_cache(model_recipe_manager)
    seen_decomp_subgraphs: set[int] = set()
    backfilled_tensors: set[str] = set()
    for sg_ind in self._get_subgraph_materialization_order():
      subgraph = self.float_model.subgraphs[sg_ind]
      if sg_ind in skip_subgraphs:
        continue
      operators = subgraph.operators if subgraph.operators is not None else ()
      for op in operators:
        comp_info = self._get_composite_decomp_sg_idx(op)
        if comp_info is None:
          continue
        comp_name, decomp_sg_idx = comp_info
        op_quant_config = None
        if model_recipe_manager is not None:
          _, algorithm_name, op_quant_config = self._resolve_op_quant_config(
              op, subgraph, model_recipe_manager
          )
          if (
              algorithm_name == algorithm_manager.AlgorithmName.NO_QUANTIZE
              or op_quant_config is None
              or decomp_sg_idx in skip_subgraphs
          ):
            continue
        elif policy.is_non_quantizable_composite_op(op):
          continue
        if comp_name != policy.SPLIT_CACHE_ATTENTION_COMPOSITE:
          self._backfill_composite_decomp_boundary_qsvs(
              op,
              subgraph,
              decomp_sg_idx,
              model_qsvs,
              backfilled_tensors,
              model_recipe_manager=model_recipe_manager,
              op_quant_config=op_quant_config,
              sg_ind=sg_ind,
              boundary_cache=boundary_cache,
          )
          continue
        if decomp_sg_idx in seen_decomp_subgraphs:
          raise ValueError(
              f"Multiple quantized '{policy.SPLIT_CACHE_ATTENTION_COMPOSITE}'"
              f' ops share decomposition subgraph index {decomp_sg_idx}.'
          )
        seen_decomp_subgraphs.add(decomp_sg_idx)
        self._sync_composite_boundary_qsvs(
            op,
            subgraph,
            model_qsvs,
            model_recipe_manager=model_recipe_manager,
            op_quant_config=op_quant_config,
            sg_ind=sg_ind,
            boundary_cache=boundary_cache,
        )
    return backfilled_tensors

  def _trace_single_source_chain(
      self,
      subgraph: qtyping.SubGraphT,
      tensor_idx: int,
      output_to_op: Mapping[int, qtyping.OperatorT] | None = None,
  ) -> list[int]:
    """Traces upstream through single-source shape or broadcast ops."""
    op_codes = self.float_model.operatorCodes
    single_source_ops = {
        qtyping.BuiltinOperator.BROADCAST_TO,
        qtyping.BuiltinOperator.CONCATENATION,
        qtyping.BuiltinOperator.EXPAND_DIMS,
        qtyping.BuiltinOperator.RESHAPE,
        qtyping.BuiltinOperator.SLICE,
        qtyping.BuiltinOperator.SQUEEZE,
        qtyping.BuiltinOperator.STRIDED_SLICE,
        qtyping.BuiltinOperator.TRANSPOSE,
    }
    if output_to_op is None:
      output_to_op = _build_tensor_producer_map(subgraph)

    chain = [tensor_idx]
    curr_idx = tensor_idx
    visited = {curr_idx}
    while curr_idx in output_to_op:
      prod_op = output_to_op[curr_idx]
      op_code = op_codes[prod_op.opcodeIndex].builtinCode
      if op_code not in single_source_ops:
        break
      raw_inputs = (
          list(prod_op.inputs) if prod_op.inputs is not None else []
      )
      if op_code == qtyping.BuiltinOperator.CONCATENATION:
        if (
            not raw_inputs
            or any(i < 0 for i in raw_inputs)
            or len(set(raw_inputs)) != 1
        ):
          break
        src_idx = raw_inputs[0]
      else:
        if not raw_inputs or raw_inputs[0] < 0:
          break
        src_idx = raw_inputs[0]
      if src_idx in visited:
        break
      visited.add(src_idx)
      chain.append(src_idx)
      curr_idx = src_idx

    chain.reverse()
    return chain

  def _get_dequantized_source_qsv(
      self,
      subgraph: qtyping.SubGraphT,
      tensor_idx: int,
      output_to_op: Mapping[int, qtyping.OperatorT] | None = None,
      op_quant_config: qtyping.OpQuantizationConfig | None = None,
  ) -> qtyping.QSV | None:
    """Returns exact full-range QSV if `tensor_idx` comes from `DEQUANTIZE`.

    Args:
      subgraph: Subgraph containing `tensor_idx`.
      tensor_idx: Index of the tensor whose producer is inspected.
      output_to_op: Optional precomputed producer map; built from `subgraph`
        when None.
      op_quant_config: Optional target op quantization config used to select
        symmetric vs. asymmetric integer bounds (defaults to full symmetric
        bounds for zero-point-0 INT16 and full signed bounds for INT8 when
        None).

    Returns:
      A `{'min': ..., 'max': ...}` QSV dictionary covering the exact
      representable range of the quantized input tensor, or None if
      `tensor_idx` is not produced by a per-tensor quantized INT8/UINT8/INT16
      `DEQUANTIZE` op with a finite positive scale.
    """
    op_codes = self.float_model.operatorCodes
    if output_to_op is None:
      output_to_op = _build_tensor_producer_map(subgraph)
    prod_op = output_to_op.get(tensor_idx)
    if prod_op is None:
      return None
    if (
        op_codes[prod_op.opcodeIndex].builtinCode
        != qtyping.BuiltinOperator.DEQUANTIZE
    ):
      return None
    if (
        prod_op.inputs is None
        or len(prod_op.inputs) == 0
        or prod_op.inputs[0] < 0
    ):
      return None
    src_tensor = subgraph.tensors[prod_op.inputs[0]]
    quant = src_tensor.quantization
    if (
        quant is None
        or quant.scale is None
        or len(quant.scale) != 1
        or quant.zeroPoint is None
        or len(quant.zeroPoint) != 1
    ):
      return None
    scale = float(quant.scale[0])
    if not np.isfinite(scale) or scale <= 0.0:
      return None
    zp = int(quant.zeroPoint[0])
    act_cfg = (
        op_quant_config.activation_tensor_config
        if op_quant_config is not None
        else None
    )
    if src_tensor.type == qtyping.TensorType.INT8:
      if (
          zp == 0
          and act_cfg is not None
          and act_cfg.symmetric
          and act_cfg.num_bits == 8
      ):
        qmin, qmax = -127, 127
      else:
        qmin, qmax = -128, 127
    elif src_tensor.type == qtyping.TensorType.UINT8:
      qmin, qmax = 0, 255
    elif src_tensor.type == qtyping.TensorType.INT16:
      if zp == 0 and (
          act_cfg is None or (act_cfg.symmetric and act_cfg.num_bits == 16)
      ):
        qmin, qmax = -32767, 32767
      else:
        qmin, qmax = -32768, 32767
    else:
      return None
    out_tensor = subgraph.tensors[tensor_idx]
    rank = len(out_tensor.shape) if out_tensor.shape is not None else 1
    qsv_shape = (1,) * max(rank, 1)
    return {
        'min': np.full(qsv_shape, (qmin - zp) * scale, dtype=np.float64),
        'max': np.full(qsv_shape, (qmax - zp) * scale, dtype=np.float64),
    }

  def _sync_composite_input_qsv(
      self,
      ctx: _CompositeBoundaryContext,
      call_in_idx: int,
      decomp_in_idx: int,
      model_qsvs: dict[str, qtyping.QSV],
  ) -> None:
    """Syncs one composite input boundary pair and upstream chain QSVs."""
    chain = self._trace_single_source_chain(
        ctx.subgraph, call_in_idx, output_to_op=ctx.output_to_op
    )
    root_idx = chain[0]
    root_name = tfl_flatbuffer_utils.get_tensor_name(
        ctx.subgraph.tensors[root_idx]
    )
    call_in_name = tfl_flatbuffer_utils.get_tensor_name(
        ctx.subgraph.tensors[call_in_idx]
    )
    decomp_in_name = tfl_flatbuffer_utils.get_tensor_name(
        ctx.decomp_sg.tensors[decomp_in_idx]
    )
    # Preserve the exact representable range of already-quantized tensors
    # (such as QAT int8 KV caches and slices) dequantized into the composite
    # so quantization reproduces the original scale/zero-point bit-for-bit
    # and `tfl-fuse-qdq` eliminates redundant requantize ops.
    dequant_qsv = self._get_dequantized_source_qsv(
        ctx.subgraph,
        root_idx,
        output_to_op=ctx.output_to_op,
        op_quant_config=ctx.op_quant_config,
    )
    if dequant_qsv is not None:
      for idx in chain:
        t_tensor = ctx.subgraph.tensors[idx]
        t_name = tfl_flatbuffer_utils.get_tensor_name(t_tensor)
        model_qsvs[t_name] = _reshape_qsv_for_tensor(dequant_qsv, t_tensor)
      model_qsvs[decomp_in_name] = _reshape_qsv_for_tensor(
          dequant_qsv, ctx.decomp_sg.tensors[decomp_in_idx]
      )
      return

    root_range_method = None
    chain_op_methods: list[_RangeMethod | None] = []
    decomp_consumer_methods: list[_RangeMethod | None] = []
    if ctx.model_recipe_manager is not None:
      if root_idx in ctx.subgraph_inputs:
        root_range_method = ctx.sg_in_range_method
      elif root_idx in ctx.output_to_op:
        root_range_method = self._get_op_activation_range_method(
            ctx.output_to_op[root_idx], ctx.subgraph, ctx.model_recipe_manager
        )
      for idx in chain[1:]:
        if idx in ctx.output_to_op:
          chain_op_methods.append(
              self._get_op_activation_range_method(
                  ctx.output_to_op[idx], ctx.subgraph, ctx.model_recipe_manager
              )
          )
      for consumer_op in ctx.decomp_input_to_ops.get(decomp_in_idx, ()):
        decomp_consumer_methods.append(
            self._get_op_activation_range_method(
                consumer_op, ctx.decomp_sg, ctx.model_recipe_manager
            )
        )

    # When any participant along the upstream chain or composite boundary uses
    # a different range method (e.g., min_max vs. histogram_mse), drop
    # histograms across the entire chain and boundary pair so all ops share the
    # same min_max scale.
    strip_boundary = _has_range_method_mismatch(
        root_range_method,
        ctx.comp_range_method,
        ctx.decomp_in_range_method,
        *chain_op_methods,
        *decomp_consumer_methods,
    )

    if strip_boundary and root_name in model_qsvs:
      model_qsvs[root_name] = _copy_qsv(
          model_qsvs[root_name], strip_histogram=True
      )

    if len(chain) > 1:
      has_subrange_op = any(
          idx in ctx.output_to_op
          and self.float_model.operatorCodes[
              ctx.output_to_op[idx].opcodeIndex
          ].builtinCode
          in _SUBRANGE_CHAIN_OPS
          for idx in chain[1:]
      )
      if root_name in model_qsvs and (
          root_idx in ctx.subgraph_inputs
          or call_in_name not in model_qsvs
          or not has_subrange_op
      ):
        for idx in chain[1:]:
          t_tensor = ctx.subgraph.tensors[idx]
          t_name = tfl_flatbuffer_utils.get_tensor_name(t_tensor)
          model_qsvs[t_name] = _reshape_qsv_for_tensor(
              model_qsvs[root_name],
              t_tensor,
              src_tensor=ctx.subgraph.tensors[root_idx],
              strip_histogram=strip_boundary,
          )
      elif strip_boundary:
        for idx in chain[1:]:
          t_name = tfl_flatbuffer_utils.get_tensor_name(
              ctx.subgraph.tensors[idx]
          )
          if t_name in model_qsvs:
            model_qsvs[t_name] = _copy_qsv(
                model_qsvs[t_name], strip_histogram=True
            )

    call_in_tensor = ctx.subgraph.tensors[call_in_idx]
    decomp_in_tensor = ctx.decomp_sg.tensors[decomp_in_idx]
    _sync_boundary_pair(
        model_qsvs,
        call_in_name,
        decomp_in_name,
        strip_primary=strip_boundary,
        strip_secondary=strip_boundary
        or self._has_const_buffer_data(call_in_tensor),
    )
    if decomp_in_name not in model_qsvs:
      const_qsv = self._resolve_composite_call_site_qsv(
          call_in_tensor,
          call_in_name,
          model_qsvs,
          allow_const=True,
          mismatch=strip_boundary,
          target_tensor=decomp_in_tensor,
      )
      if const_qsv is not None:
        model_qsvs[decomp_in_name] = const_qsv

  def _sync_composite_boundary_qsvs(
      self,
      op: qtyping.OperatorT,
      subgraph: qtyping.SubGraphT,
      model_qsvs: dict[str, qtyping.QSV],
      model_recipe_manager: recipe_manager.RecipeManager | None = None,
      op_quant_config: qtyping.OpQuantizationConfig | None = None,
      *,
      sg_ind: int | None = None,
      boundary_cache: _SubgraphBoundaryCache | None = None,
  ) -> None:
    """Propagates call-site QSVs across split-cache attention boundaries."""
    decomp_sg_idx = self._get_split_cache_attention_decomp_sg_idx(op)
    if decomp_sg_idx is None:
      return
    decomp_sg = self.float_model.subgraphs[decomp_sg_idx]
    if boundary_cache is None:
      boundary_cache = self._build_subgraph_boundary_cache(model_recipe_manager)
    if sg_ind is None:
      sg_ind = self.float_model.subgraphs.index(subgraph)
    comp_range_method = _get_config_activation_range_method(op_quant_config)

    ctx = _CompositeBoundaryContext(
        subgraph=subgraph,
        decomp_sg=decomp_sg,
        subgraph_inputs=boundary_cache.sg_input_sets[sg_ind],
        output_to_op=boundary_cache.producer_maps[sg_ind],
        decomp_input_to_ops=boundary_cache.consumer_maps[decomp_sg_idx],
        model_recipe_manager=model_recipe_manager,
        op_quant_config=op_quant_config,
        sg_in_range_method=boundary_cache.sg_in_range_methods[sg_ind],
        comp_range_method=comp_range_method,
        decomp_in_range_method=boundary_cache.sg_in_range_methods[
            decomp_sg_idx
        ],
    )
    op_inputs = op.inputs if op.inputs is not None else ()
    decomp_inputs = decomp_sg.inputs if decomp_sg.inputs is not None else ()
    for call_in_idx, decomp_in_idx in zip(
        op_inputs, decomp_inputs, strict=True
    ):
      if call_in_idx < 0 or decomp_in_idx < 0:
        continue
      self._sync_composite_input_qsv(
          ctx, call_in_idx, decomp_in_idx, model_qsvs
      )

    op_outputs = op.outputs if op.outputs is not None else ()
    decomp_outputs = decomp_sg.outputs if decomp_sg.outputs is not None else ()
    for call_out_idx, decomp_out_idx in zip(
        op_outputs, decomp_outputs, strict=True
    ):
      if call_out_idx < 0 or decomp_out_idx < 0:
        continue
      call_out_name = tfl_flatbuffer_utils.get_tensor_name(
          subgraph.tensors[call_out_idx]
      )
      decomp_out_name = tfl_flatbuffer_utils.get_tensor_name(
          decomp_sg.tensors[decomp_out_idx]
      )
      strip_out_histogram = self._has_composite_boundary_mismatch(
          sg_ind,
          decomp_sg_idx,
          call_out_idx,
          decomp_out_idx,
          comp_range_method,
          is_input=False,
          model_recipe_manager=model_recipe_manager,
          boundary_cache=boundary_cache,
      )
      _sync_boundary_pair(
          model_qsvs,
          call_out_name,
          decomp_out_name,
          strip_primary=strip_out_histogram,
          strip_secondary=strip_out_histogram,
      )

  def _check_tensor_names_are_unique(self):
    """Checks if the tensor names are unique in the model."""
    global_tensor_names = set()
    for subgraph in self.float_model.subgraphs:
      for tensor in subgraph.tensors:
        tensor_name = tfl_flatbuffer_utils.get_tensor_name(tensor)
        if tensor_name in global_tensor_names:
          raise ValueError(
              'Tensor name %s is not unique in the model. Please check your'
              ' model and rename the tensor as ParamsGenerator assumes tensor'
              ' names are unique.' % tensor_name
          )
        global_tensor_names.add(tensor_name)

  def _post_process_results(self) -> None:
    """Post process the quantization results.

    Raises:
      RuntimeError: If the tensors sharing the same buffer have different
      quantization settings.
    """
    self._check_and_fix_buffer_sharing()

  def _update_model_quant_results(
      self,
      op_tensor_results: list[qtyping.TensorTransformationParams],
  ) -> None:
    """Update the op quantization results to the final output.

    Args:
      op_tensor_results: Tensor level quantization params for the op.

    Raises:
      RuntimeError: If the same tensor has multiple quantization configs.
    """

    for op_tensor_result in op_tensor_results:
      tensor_name = op_tensor_result.tensor_name
      if tensor_name not in self.model_quant_results:
        self.model_quant_results[tensor_name] = copy.copy(op_tensor_result)
      else:
        tensor_params = self.model_quant_results[tensor_name]
        # Set source op.
        if op_tensor_result.producer is not None:
          # Src params must be unique (a tensor can only be produced by one op).
          if tensor_params.producer is not None:
            raise RuntimeError(
                'Tensor %s received multiple quantization parameters from the'
                ' source op, which should not happen as every tensor should'
                ' have only one source op.' % tensor_name
            )
          tensor_params.producer = op_tensor_result.producer
        # Set target op, which can be multiple (a tensor can be consumed by
        # multiple ops).
        if op_tensor_result.consumers is not None:
          if tensor_params.consumers is None:
            tensor_params.consumers = op_tensor_result.consumers[:]
          else:
            tensor_params.consumers += op_tensor_result.consumers[:]
        self.model_quant_results[tensor_name] = tensor_params

  def _get_params_for_no_quant_op(
      self,
      subgraph_op_id: int,
      op: Any,
      subgraph_tensors: list[Any],
  ) -> list[qtyping.TensorTransformationParams]:
    """Get the quantization parameters for ops require no quantization.

    Args:
      subgraph_op_id: The op id in the subgraph.
      op: The op that needs to be parsed.
      subgraph_tensors: Tensors in the subgraph.

    Returns:
      Tensor level quantization params for the op.
    """

    def no_quant_tensor_params():
      return qtyping.OpToTensorParams(
          subgraph_op_id=subgraph_op_id,
          transformations=[_QuantTrans.NO_QUANTIZE],
      )

    tensor_params = []
    for input_tensor_idx in op.inputs:
      if input_tensor_idx != -1:
        tensor = subgraph_tensors[input_tensor_idx]
        input_tensor_params = qtyping.TensorTransformationParams(
            tensor_name=tfl_flatbuffer_utils.get_tensor_name(tensor),
            consumers=[no_quant_tensor_params()],
        )
        tensor_params.append(input_tensor_params)

    for output_tensor_idx in op.outputs:
      if output_tensor_idx != -1:
        tensor = subgraph_tensors[output_tensor_idx]
        output_tensor_params = qtyping.TensorTransformationParams(
            tensor_name=tfl_flatbuffer_utils.get_tensor_name(tensor),
            producer=no_quant_tensor_params(),
        )
        tensor_params.append(output_tensor_params)
    return tensor_params

  def _mark_tensors_requiring_buffer_duplication(
      self, buffers_to_duplicate: Sequence[int]
  ) -> None:
    """Mark tensors that require buffer duplication.

    Marking a tensor means adding a DUPLICATE_BUFFER transformation as the first
    transformation to be applied for each consumer of the tensor. Need to do
    that for each consumer to preserve a zero layer and not affect the
    horizontal optimization later in the transformation instructions generator.

    Marks all tensors within each of the provided buffers as requiring buffer
    duplication, except for the last tensor. The order of tensors is assumed to
    be the same during both the marking and transformation performer steps, as
    determined by `self.buffer_to_tensors`. This allows the final tensor to
    reuse the original buffer, as it is not marked for duplication.

    Args:
      buffers_to_duplicate: Indices of the buffers to duplicate.
    """
    for buffer_idx in buffers_to_duplicate:
      for tensor in self.buffer_to_tensors[buffer_idx][:-1]:
        tensor_name = tfl_flatbuffer_utils.get_tensor_name(tensor)
        for consumer_params in self.model_quant_results[tensor_name].consumers:  # pyrefly: ignore[not-iterable]
          consumer_params.transformations.insert(
              0, _QuantTrans.DUPLICATE_BUFFER
          )

  def _mark_tensors_requiring_tensor_duplication(
      self, tensor_names_to_duplicate
  ) -> None:
    """Mark tensors that require tensor duplication.

    Marking a tensor means adding a DUPLICATE_TENSOR transformation as the first
    transformation to be applied for each consumer of the tensor. Need to do
    that for each consumer to preserve a zero layer and not affect the
    horizontal optimization later in the transformation instructions generator.

    Args:
      tensor_names_to_duplicate: Names of tensors to duplicate.
    """
    for tensor_name in tensor_names_to_duplicate:
      for consumer_params in self.model_quant_results[tensor_name].consumers:  # pyrefly: ignore[not-iterable]
        consumer_params.transformations.insert(0, _QuantTrans.DUPLICATE_TENSOR)

  def _check_buffer_sharing_for_tensor(self, tensor: Any) -> bool:
    """Check buffer sharing for the tensor against itself.

    Args:
      tensor: The tensor to check.

    Returns:
      Whether the tensor has compatible quantization parameters.

    Raises:
      RuntimeError: If the tensor has incompatible quantization parameters
      and the buffer is not constant.
    """
    tensor_params = self.model_quant_results.get(
        tfl_flatbuffer_utils.get_tensor_name(tensor), None
    )
    if tensor_params is None:
      return True

    if _are_tensor_consumer_params_compatible(tensor_params):
      return True
    elif _is_constant_tensor(tensor, self.float_model.buffers):
      return False
    else:
      error_msg = (
          f'The tensor {tensor.name} consumers do not have the same'
          ' quantization parameters. Please modify your quantization recipe to'
          ' make sure the two tensors have the same quantization settings.'
      )
      raise RuntimeError(error_msg)

  def _check_buffer_sharing_for_self_compatible_tensors(
      self, tensor1: Any, tensor2: Any
  ) -> bool:
    """Checks that self-compatible tensors have the same quantization params.

    Self-compatible means that all tensor's consumers have the same quantization
    parameters.

    Args:
      tensor1: The first tensor to check.
      tensor2: The second tensor to check.

    Returns:
      Whether the tensors have compatible quantization parameters.

    Raises:
      RuntimeError: If the tensors have incompatible quantization parameters
      and the buffer is not constant.
    """
    tensor1_params = self.model_quant_results.get(
        tfl_flatbuffer_utils.get_tensor_name(tensor1), None
    )
    tensor2_params = self.model_quant_results.get(
        tfl_flatbuffer_utils.get_tensor_name(tensor2), None
    )

    if tensor1_params is None or tensor2_params is None:
      return True

    if _are_self_compatible_tensors_compatible_to_each_other(
        tensor1_params, tensor2_params
    ):
      return True
    elif _is_constant_tensor(tensor1, self.float_model.buffers):
      return False
    else:
      error_msg = (
          f'The tensors {tensor1.name} and {tensor2.name} do not have'
          ' the same quantization parameters even though they share the'
          ' same buffer. Please modify your quantization recipe to make'
          ' sure the two tensors have the same quantization settings.'
      )
      raise RuntimeError(error_msg)

  def _check_and_fix_buffer_sharing(self) -> None:
    """Check and fix tensor/buffer sharing issues when possible.

    This function checks if tensors sharing the same buffer have the same
    quantization settings. If not, when it's possible, it will fix it by marking
    such tensors or buffers to be duplicated. Otherwise, it will raise an error.

    Possible cases that can be fixed by duplication:
      1. A constant tensor recieves different quantization parameters from its
      consumers. In this case, the tensor is marked for duplication.
      2. Two or more tensors share the same constant buffer and have different
      quantization parameters. In this case, the buffer is marked for
      duplication.

    Raises:
      RuntimeError: If the tensors sharing the same buffer have different
        quantization settings and it can't be resolved by duplicating the
        buffer/tensor.
    """
    buffers_to_duplicate = []
    tensor_names_to_duplicate = []
    for buffer_idx, tensors in self.buffer_to_tensors.items():
      # TODO: b/458797890 - Investigate if skipping buffer_idx == 0 is a
      # correct fix, or if it just covers up a deeper issue. This is only
      # required when statically quantizing models that have already been
      # quantized dynamically.
      if not tensors or buffer_idx == 0:
        continue
      # Check if any of the tensors needs to be duplicated.
      for tensor in tensors:
        if not self._check_buffer_sharing_for_tensor(tensor):
          tensor_names_to_duplicate.append(
              tfl_flatbuffer_utils.get_tensor_name(tensor)
          )
      # Check if the buffer needs to be duplicated.
      tensor_1 = tensors[0]
      tensor_name_1 = tfl_flatbuffer_utils.get_tensor_name(tensor_1)
      if tensor_name_1 in tensor_names_to_duplicate:
        buffers_to_duplicate.append(buffer_idx)
        continue
      for tensor_2 in tensors[1:]:
        tensor_name_2 = tfl_flatbuffer_utils.get_tensor_name(tensor_2)
        if (
            tensor_name_2 in tensor_names_to_duplicate
            or not self._check_buffer_sharing_for_self_compatible_tensors(
                tensor_1, tensor_2
            )
        ):
          buffers_to_duplicate.append(buffer_idx)
          break

    # Fix the buffer sharing issues.
    self._mark_tensors_requiring_buffer_duplication(buffers_to_duplicate)
    self._mark_tensors_requiring_tensor_duplication(tensor_names_to_duplicate)


def _are_tensor_consumer_params_compatible(
    params: qtyping.TensorTransformationParams,
) -> bool:
  """Check if all tensor's consumers have the same quantization parameters."""
  if params.consumers is None or len(params.consumers) < 2:
    return True
  consumer_1 = params.consumers[0]
  for consumer in params.consumers[1:]:
    if not _compatible_tensor_params(consumer, consumer_1):
      return False
  return True


def _are_self_compatible_tensors_compatible_to_each_other(
    params1: qtyping.TensorTransformationParams,
    params2: qtyping.TensorTransformationParams,
) -> bool:
  """Check if two self compatible tensors are compatible to each other.

  Self compatible means that all tensor's consumers have the same quantization
  parameters.

  Args:
    params1: The first tensor transformation params.
    params2: The second tensor transformation params.

  Returns:
    Whether the two tensors are compatible to each other.
  """
  # Check the producer.
  if params1.producer is None or params2.producer is None:
    if params1.producer != params2.producer:
      return False
  elif not _compatible_tensor_params(params1.producer, params2.producer):
    return False

  # Check the consumers.
  if params1.consumers is None or params2.consumers is None:
    if params1.consumers != params2.consumers:
      return False
  else:
    # Since all consumer params within each tensor are the same, it's enough to
    # check only the first consumers.
    if not _compatible_tensor_params(
        params1.consumers[0], params2.consumers[0]
    ):
      return False
  return True


def _same_tensor_params_except_id(
    params1: qtyping.OpToTensorParams,
    params2: qtyping.OpToTensorParams,
) -> bool:
  """Check if two op to tensor params are the same except for subgraph_op_id."""
  return params1.transformations == params2.transformations and (
      params1.parameters == params2.parameters
      or params1.parameters is None
      and params2.parameters is None
  )


def _compatible_tensor_params(
    params1: qtyping.OpToTensorParams,
    params2: qtyping.OpToTensorParams,
) -> bool:
  """Check if two op to tensor params are compatible."""
  float_source_transformations = [
      _QuantTrans.ADD_QUANTIZE,
      _QuantTrans.NO_QUANTIZE,
      _QuantTrans.INSERT_HADAMARD_ROTATION,
      _QuantTrans.INSERT_DECOMPOSED_HADAMARD_ROTATION,
      _QuantTrans.INSERT_MULTIPLY,
  ]
  quantized_source_transformations = [
      _QuantTrans.QUANTIZE_TENSOR,
      _QuantTrans.ADD_DEQUANTIZE,
  ]
  if _same_tensor_params_except_id(params1, params2):
    return True
  # We only need to check the first transformation because transformations are
  # applied in order, and as long as the one that's immediately after the tensor
  # is the same, it's compatible.
  if (
      params1.transformations[0] in float_source_transformations
      and params2.transformations[0] in float_source_transformations
  ):
    return True
  if (
      params1.transformations[0] in quantized_source_transformations
      and params2.transformations[0] in quantized_source_transformations
      and params1.parameters == params2.parameters
  ):
    return True
  return False


def _is_constant_tensor(tensor: Any, buffers: Sequence[Any]) -> bool:
  """Check if the tensor is a constant tensor."""
  return buffers[tensor.buffer].data is not None
