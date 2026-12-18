# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Partitions a TFLite subgraph into ANE dispatch regions and CPU fallback ops.

Some operators (such as `TOPK_V2`, `ARG_MAX`, dynamic `SLICE`, and large
vocabulary `EMBEDDING_LOOKUP` tables) lower to CoreAI ops (`argsort`, `argmax`,
`gather_nd`) that Apple CoreAI executes on the Metal GPU rather than the Neural
Engine, splitting ANE execution into tiny regions separated by GPU handoffs.

This module outlines the contiguous neural-network regions into named subgraphs
so they compile into a single multi-function `.aimodel` / LCAI container, while
keeping the GPU-fallback ops on LiteRT's host CPU runtime between `DISPATCH_OP`
invocations.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import copy
import dataclasses

import flatbuffers

from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

BuiltinOperator = schema_fb.BuiltinOperator
TensorType = schema_fb.TensorType

_TFLITE_FILE_IDENTIFIER = b"TFL3"

# Vocabulary tables deeper than this use `gather_nd` in Apple CoreAI (which
# falls back to Metal GPU) and would bloat `.aimodel` if materialized to FP16.
_MAX_ANE_EMBEDDING_ROWS = 256

# Minimum number of operators required to justify an ANE dispatch partition.
# Small per-step blocks (such as 2-layer depth transformer steps of ~175 ops)
# incur more CoreAI dispatch/buffer-copy overhead than they save on ANE; keeping
# them on XNNPACK CPU leaves only large transformer blocks (e.g. the 12-layer
# temporal decoder, ~1,600 ops) as a single pure-ANE DISPATCH_OP with zero GPU.
_MIN_ANE_CLUSTER_OPS = 250

_HEAVY_ANE_OPS = frozenset({
    BuiltinOperator.FULLY_CONNECTED,
    BuiltinOperator.BATCH_MATMUL,
    BuiltinOperator.CONV_2D,
    BuiltinOperator.DEPTHWISE_CONV_2D,
    BuiltinOperator.TRANSPOSE_CONV,
    BuiltinOperator.SOFTMAX,
    BuiltinOperator.GELU,
})


@dataclasses.dataclass(frozen=True)
class AneCluster:
  """A contiguous, acyclic group of operators to offload to Apple CoreAI.

  Attributes:
    function_name: Exported CoreAI function name for this cluster.
    level: Even topological level assigned to the cluster.
    op_indices: Original subgraph 0 operator indices belonging to the cluster.
    input_tensors: Original subgraph 0 non-constant input tensor indices.
    output_tensors: Original subgraph 0 output tensor indices consumed outside
      the cluster or exported as subgraph outputs.
  """

  function_name: str
  level: int
  op_indices: tuple[int, ...]
  input_tensors: tuple[int, ...]
  output_tensors: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class PartitionPlan:
  """Partitioning of subgraph 0 into ANE clusters and host CPU operators.

  Attributes:
    ane_clusters: Ordered tuple of ANE dispatch clusters by topological level.
    cpu_op_indices: Original subgraph 0 operator indices kept on host CPU.
    op_levels: Topological level for every operator in subgraph 0 (even for ANE
      operators, odd for CPU operators).
  """

  ane_clusters: tuple[AneCluster, ...]
  cpu_op_indices: tuple[int, ...]
  op_levels: tuple[int, ...]


def _ints(values: Iterable[int] | None) -> list[int]:
  return [] if values is None else [int(v) for v in values]


def _builtin_code(opcode: schema_fb.OperatorCodeT) -> int:
  return max(opcode.builtinCode, opcode.deprecatedBuiltinCode)


def _serialize_model(model: schema_fb.ModelT) -> bytes:
  builder = flatbuffers.Builder(1024)
  builder.Finish(model.Pack(builder), file_identifier=_TFLITE_FILE_IDENTIFIER)
  return bytes(builder.Output())


def _op_code(
    op: schema_fb.OperatorT, opcodes: Sequence[schema_fb.OperatorCodeT]
) -> int:
  return _builtin_code(opcodes[int(op.opcodeIndex)])


def _is_constant_tensor(
    tensor_idx: int,
    tensors: Sequence[schema_fb.TensorT],
    buffers: Sequence[schema_fb.BufferT],
) -> bool:
  if tensor_idx < 0:
    return True
  buf_idx = int(tensors[tensor_idx].buffer)
  if buf_idx <= 0 or buf_idx >= len(buffers):
    return False
  data = buffers[buf_idx].data
  return data is not None and len(data) > 0


def _is_cpu_seed_op(
    op: schema_fb.OperatorT,
    opcodes: Sequence[schema_fb.OperatorCodeT],
    tensors: Sequence[schema_fb.TensorT],
    buffers: Sequence[schema_fb.BufferT],
) -> bool:
  """Returns True if `op` should stay on LiteRT CPU to avoid CoreAI GPU ops."""
  code = _op_code(op, opcodes)
  if code in (
      BuiltinOperator.TOPK_V2,
      BuiltinOperator.ARG_MAX,
      BuiltinOperator.SIN,
      BuiltinOperator.COS,
      BuiltinOperator.FLOOR_MOD,
      BuiltinOperator.SIGN,
  ):
    return True
  inputs = _ints(op.inputs)
  if code == BuiltinOperator.DIV and inputs:
    in0 = inputs[0]
    if 0 <= in0 < len(tensors) and int(tensors[in0].type) in (
        TensorType.INT32,
        TensorType.INT64,
    ):
      return True
  if code == BuiltinOperator.EMBEDDING_LOOKUP and len(inputs) >= 2:
    table_idx = inputs[1]
    if 0 <= table_idx < len(tensors):
      shape = _ints(tensors[table_idx].shape)
      if shape and shape[0] > _MAX_ANE_EMBEDDING_ROWS:
        return True
  if code == BuiltinOperator.SLICE and len(inputs) >= 3:
    if not _is_constant_tensor(
        inputs[1], tensors, buffers
    ) or not _is_constant_tensor(inputs[2], tensors, buffers):
      return True
  return False


_NON_FP_INT_TYPES = frozenset({
    TensorType.INT32,
    TensorType.INT64,
    TensorType.UINT32,
    TensorType.INT16,
})
_NON_FP_BOUNDARY_OUT_TYPES = _NON_FP_INT_TYPES | frozenset({TensorType.BOOL})


def _is_rank0_scalar(tensor: schema_fb.TensorT) -> bool:
  """Returns True for rank-0 scalars unsupported on ANE dispatch ports."""
  return not _ints(tensor.shape)


def _compute_levels(
    ops: Sequence[schema_fb.OperatorT],
    opcodes: Sequence[schema_fb.OperatorCodeT],
    is_cpu: Sequence[bool],
    producer_of: dict[int, int],
    consumers_of: dict[int, list[int]],
    sg_outputs: set[int],
) -> list[int]:
  """Assigns even levels to ANE ops and odd levels to CPU ops (acyclic).

  After the forward ASAP pass, pulls `UNPACK` ops whose consumers all sit at a
  higher level up to the latest acyclic even level (ALAP) so packed KV-cache
  inputs (`combine_kv_cache_ports`) unpack inside the downstream ANE cluster
  instead of forming a tiny level-0 island demoted back to CPU.

  Args:
    ops: Operators in subgraph order.
    opcodes: Operator code table referenced by `ops`.
    is_cpu: Flags indicating whether each operator in `ops` runs on CPU.
    producer_of: Mapping from tensor index to its producing operator index.
    consumers_of: Mapping from tensor index to indices of consuming operators.
    sg_outputs: Tensor indices that are subgraph outputs.

  Returns:
    Integer levels parallel to `ops`, even for ANE ops and odd for CPU ops.
  """
  levels = [0] * len(ops)
  for i, op in enumerate(ops):
    producers = [producer_of[t] for t in _ints(op.inputs) if t in producer_of]
    if is_cpu[i]:
      lvl = 1
      for p in producers:
        lvl = max(lvl, levels[p] + (0 if is_cpu[p] else 1))
      levels[i] = lvl
    else:
      lvl = 0
      for p in producers:
        lvl = max(lvl, levels[p] + (1 if is_cpu[p] else 0))
      levels[i] = lvl

  for i in range(len(ops) - 1, -1, -1):
    if is_cpu[i] or _op_code(ops[i], opcodes) != BuiltinOperator.UNPACK:
      continue
    outputs = [t for t in _ints(ops[i].outputs) if t >= 0]
    if any(t in sg_outputs for t in outputs):
      continue
    consumers: list[int] = []
    for t in outputs:
      consumers.extend(consumers_of.get(t, ()))
    if not consumers:
      continue
    alap_lvl = min(levels[c] - (1 if is_cpu[c] else 0) for c in consumers)
    if alap_lvl > levels[i]:
      levels[i] = alap_lvl
  return levels


def plan_ane_partitions(
    model: schema_fb.ModelT,
    *,
    min_ane_cluster_ops: int = _MIN_ANE_CLUSTER_OPS,
) -> PartitionPlan | None:
  """Plans acyclic ANE dispatch clusters for subgraph 0 of `model`.

  Args:
    model: Input TFLite flatbuffer model object to inspect.
    min_ane_cluster_ops: Minimum number of operators required to keep a cluster
      on ANE instead of falling back to CPU.

  Returns:
    A `PartitionPlan` describing the ANE clusters and CPU fallback operators, or
    `None` if subgraph 0 has no CPU-fallback seed operators (so the standard
    whole-subgraph compilation path should be used), has no operators, or yields
    no eligible ANE clusters or CPU fallback operators.
  """
  if not model.subgraphs:
    return None
  sg = model.subgraphs[0]
  ops = list(sg.operators or [])
  tensors = list(sg.tensors or [])
  buffers = list(model.buffers or [])
  opcodes = list(model.operatorCodes or [])
  if not ops:
    return None

  is_cpu = [_is_cpu_seed_op(op, opcodes, tensors, buffers) for op in ops]
  if not any(is_cpu):
    return None

  producer_of: dict[int, int] = {}
  consumers_of: dict[int, list[int]] = {}
  for i, op in enumerate(ops):
    for t in _ints(op.outputs):
      if t >= 0:
        producer_of[t] = i
    for t in _ints(op.inputs):
      if t >= 0:
        consumers_of.setdefault(t, []).append(i)

  sg_outputs = {t for t in _ints(sg.outputs) if t >= 0}

  # Iterate until tiny clusters and rank-0 BOOL boundary ports are eliminated.
  while True:
    levels = _compute_levels(
        ops, opcodes, is_cpu, producer_of, consumers_of, sg_outputs
    )
    groups_by_level: dict[int, list[int]] = {}
    for i, cpu_flag in enumerate(is_cpu):
      if not cpu_flag:
        groups_by_level.setdefault(levels[i], []).append(i)

    changed = False
    for _, op_idxs in sorted(groups_by_level.items()):
      op_set = set(op_idxs)
      has_heavy = any(
          _op_code(ops[i], opcodes) in _HEAVY_ANE_OPS for i in op_idxs
      )
      if len(op_idxs) < min_ane_cluster_ops or not has_heavy:
        for i in op_idxs:
          is_cpu[i] = True
        changed = True
        continue

      # Guard against empty-port clusters, rank-0 scalars, and non-float
      # boundary ports (except `DYNAMIC_UPDATE_SLICE` `start_indices` which
      # `compiler.py` host-casts to `FLOAT16` when exact).
      has_input = False
      has_output = False
      for i in op_idxs:
        code = _op_code(ops[i], opcodes)
        for pos, ti in enumerate(_ints(ops[i].inputs)):
          if ti < 0 or _is_constant_tensor(ti, tensors, buffers):
            continue
          if producer_of.get(ti) not in op_set:
            has_input = True
            t_type = int(tensors[ti].type)
            is_dus_start = (
                code == BuiltinOperator.DYNAMIC_UPDATE_SLICE
                and pos == 2
                and t_type == TensorType.INT32
            )
            if _is_rank0_scalar(tensors[ti]) or (
                t_type in _NON_FP_INT_TYPES and not is_dus_start
            ):
              is_cpu[i] = True
              changed = True
        for ti in _ints(ops[i].outputs):
          if ti < 0:
            continue
          outside = ti in sg_outputs or any(
              c not in op_set for c in consumers_of.get(ti, [])
          )
          if outside:
            has_output = True
            if (
                _is_rank0_scalar(tensors[ti])
                or int(tensors[ti].type) in _NON_FP_BOUNDARY_OUT_TYPES
            ):
              is_cpu[i] = True
              changed = True
      if not has_input or not has_output:
        for i in op_idxs:
          is_cpu[i] = True
        changed = True

    if not changed:
      break

  levels = _compute_levels(
      ops, opcodes, is_cpu, producer_of, consumers_of, sg_outputs
  )
  groups_by_level = {}
  for i, cpu_flag in enumerate(is_cpu):
    if not cpu_flag:
      groups_by_level.setdefault(levels[i], []).append(i)

  if not groups_by_level:
    return None

  clusters: list[AneCluster] = []
  for part_idx, lvl in enumerate(sorted(groups_by_level)):
    op_idxs = tuple(groups_by_level[lvl])
    op_set = set(op_idxs)

    in_set: list[int] = []
    seen_in: set[int] = set()
    out_set: list[int] = []
    seen_out: set[int] = set()

    for i in op_idxs:
      for ti in _ints(ops[i].inputs):
        if ti < 0 or ti in seen_in or _is_constant_tensor(ti, tensors, buffers):
          continue
        if producer_of.get(ti) not in op_set:
          seen_in.add(ti)
          in_set.append(ti)
      for ti in _ints(ops[i].outputs):
        if ti < 0 or ti in seen_out:
          continue
        outside = ti in sg_outputs or any(
            c not in op_set for c in consumers_of.get(ti, [])
        )
        if outside:
          seen_out.add(ti)
          out_set.append(ti)

    if not in_set or not out_set:
      for i in op_idxs:
        is_cpu[i] = True
      continue

    clusters.append(
        AneCluster(
            function_name=f"ane_part_{part_idx}",
            level=lvl,
            op_indices=op_idxs,
            input_tensors=tuple(in_set),
            output_tensors=tuple(out_set),
        )
    )

  if not clusters:
    return None

  cpu_ops = tuple(i for i, flag in enumerate(is_cpu) if flag)
  if not cpu_ops:
    return None

  return PartitionPlan(
      ane_clusters=tuple(clusters),
      cpu_op_indices=cpu_ops,
      op_levels=tuple(levels),
  )


def build_ane_subgraphs_model(
    orig_model: schema_fb.ModelT, plan: PartitionPlan
) -> bytes:
  """Builds a multi-subgraph TFLite model containing only the ANE clusters.

  Args:
    orig_model: Original TFLite flatbuffer model before partitioning.
    plan: Partitioning plan produced by `plan_ane_partitions`.

  Returns:
    Serialized TFLite flatbuffer bytes containing one subgraph and matching
    `SignatureDef` per ANE cluster in `plan`.
  """
  orig_sg = orig_model.subgraphs[0]
  orig_ops = list(orig_sg.operators or [])
  orig_tensors = list(orig_sg.tensors or [])
  orig_buffers = list(orig_model.buffers or [])

  sub_model = schema_fb.ModelT()
  sub_model.version = orig_model.version or 3
  sub_model.description = b"apple_coreai_ane_partitions"
  sub_model.operatorCodes = copy.deepcopy(orig_model.operatorCodes or [])
  sub_model.buffers = [schema_fb.BufferT()]
  sub_model.subgraphs = []
  sub_model.signatureDefs = []

  buf_map: dict[int, int] = {0: 0}

  def _copy_buffer(orig_buf_idx: int) -> int:
    if orig_buf_idx not in buf_map:
      new_idx = len(sub_model.buffers)
      sub_model.buffers.append(copy.deepcopy(orig_buffers[orig_buf_idx]))
      buf_map[orig_buf_idx] = new_idx
    return buf_map[orig_buf_idx]

  def _map_tensor(
      orig_t: int,
      t_map: dict[int, int],
      new_tensors: list[schema_fb.TensorT],
  ) -> int:
    if orig_t < 0:
      return -1
    if orig_t not in t_map:
      t_copy = copy.deepcopy(orig_tensors[orig_t])
      t_copy.buffer = _copy_buffer(int(t_copy.buffer))
      t_map[orig_t] = len(new_tensors)
      new_tensors.append(t_copy)
    return t_map[orig_t]

  for sg_idx, cluster in enumerate(plan.ane_clusters):
    new_tensors: list[schema_fb.TensorT] = []
    t_map: dict[int, int] = {}

    sg_inputs = [
        _map_tensor(t, t_map, new_tensors) for t in cluster.input_tensors
    ]
    new_ops: list[schema_fb.OperatorT] = []
    for op_idx in cluster.op_indices:
      op_copy = copy.deepcopy(orig_ops[op_idx])
      op_copy.inputs = [
          _map_tensor(t, t_map, new_tensors) for t in _ints(op_copy.inputs)
      ]
      op_copy.outputs = [
          _map_tensor(t, t_map, new_tensors) for t in _ints(op_copy.outputs)
      ]
      new_ops.append(op_copy)
    sg_outputs = [
        _map_tensor(t, t_map, new_tensors) for t in cluster.output_tensors
    ]

    sub_sg = schema_fb.SubGraphT()
    sub_sg.name = cluster.function_name.encode("utf-8")
    sub_sg.tensors = new_tensors
    sub_sg.inputs = sg_inputs
    sub_sg.outputs = sg_outputs
    sub_sg.operators = new_ops
    sub_model.subgraphs.append(sub_sg)

    sig = schema_fb.SignatureDefT()
    sig.signatureKey = cluster.function_name.encode("utf-8")
    sig.subgraphIndex = sg_idx
    sig.inputs = []
    for pos, local_t in enumerate(sg_inputs):
      tm = schema_fb.TensorMapT()
      tm.name = f"in_{pos}".encode("utf-8")
      tm.tensorIndex = local_t
      sig.inputs.append(tm)
    sig.outputs = []
    for pos, local_t in enumerate(sg_outputs):
      tm = schema_fb.TensorMapT()
      tm.name = f"out_{pos}".encode("utf-8")
      tm.tensorIndex = local_t
      sig.outputs.append(tm)
    sub_model.signatureDefs.append(sig)

  return _serialize_model(sub_model)


def _ensure_opcode(
    model: schema_fb.ModelT,
    builtin_code: int,
    custom_code: str | None = None,
) -> int:
  """Returns the opcode index for `(builtin_code, custom_code)`, adding it."""
  opcodes = model.operatorCodes or []
  for idx, oc in enumerate(opcodes):
    code = _builtin_code(oc)
    if code != builtin_code:
      continue
    if custom_code is None:
      return idx
    oc_custom = (
        oc.customCode.decode("utf-8")
        if isinstance(oc.customCode, (bytes, bytearray))
        else oc.customCode
    )
    if oc_custom == custom_code:
      return idx

  new_oc = schema_fb.OperatorCodeT()
  new_oc.builtinCode = builtin_code
  new_oc.deprecatedBuiltinCode = min(builtin_code, 127)
  if custom_code is not None:
    new_oc.customCode = custom_code.encode("utf-8")
  new_oc.version = 1
  opcodes.append(new_oc)
  model.operatorCodes = opcodes
  return len(opcodes) - 1


def stitch_dispatched_model(
    orig_model: schema_fb.ModelT,
    plan: PartitionPlan,
    container: bytes,
    host_cast_inputs: Sequence[Sequence[bool]],
    host_cast_outputs: Sequence[Sequence[bool]],
    soc_manufacturer: str,
    soc_model: str,
    bytecode_alignment: int,
) -> bytes:
  """Stitches compiled `DISPATCH_OP`s back into subgraph 0 around CPU ops.

  Args:
    orig_model: Original TFLite flatbuffer model before partitioning.
    plan: Partitioning plan produced by `plan_ane_partitions`.
    container: Serialized `.aimodel` / LCAI bytecode container holding all
      compiled ANE cluster functions.
    host_cast_inputs: Per-cluster boolean flags indicating which cluster inputs
      require a host `CAST` to `FLOAT16` before `DISPATCH_OP`.
    host_cast_outputs: Per-cluster boolean flags indicating which cluster
      outputs require a host `CAST` from `FLOAT16` back to their original dtype
      after `DISPATCH_OP`.
    soc_manufacturer: Target SoC manufacturer recorded in the build stamp.
    soc_model: Target SoC model recorded in the build stamp.
    bytecode_alignment: Byte alignment used when serializing the final model.

  Returns:
    Serialized TFLite flatbuffer bytes with ANE clusters replaced by
    `DISPATCH_OP`s (and any required host `CAST`s) and dead tensors pruned.

  Raises:
    ValueError: If `host_cast_inputs` or `host_cast_outputs` lengths do not
      match `plan.ane_clusters` or each cluster's port counts.
    RuntimeError: If the stitched subgraph does not contain the expected number
      of `DISPATCH_OP`s.
  """
  stitched_fb = copy.deepcopy(orig_model)
  sg = stitched_fb.subgraphs[0]
  orig_ops = list(sg.operators or [])
  tensors = list(sg.tensors or [])

  dispatch_opcode = _ensure_opcode(
      stitched_fb, BuiltinOperator.CUSTOM, custom_code="DISPATCH_OP"
  )
  cast_opcode: int | None = None

  scheduled: list[tuple[tuple[int, int, int], schema_fb.OperatorT]] = []
  for cpu_idx in plan.cpu_op_indices:
    scheduled.append(((plan.op_levels[cpu_idx], 0, cpu_idx), orig_ops[cpu_idx]))

  for cluster, in_cast_flags, out_cast_flags in zip(
      plan.ane_clusters, host_cast_inputs, host_cast_outputs, strict=True
  ):
    dispatch_inputs = list(cluster.input_tensors)
    in_cast_ops: list[schema_fb.OperatorT] = []
    for pos, (orig_in_idx, needs_cast) in enumerate(
        zip(cluster.input_tensors, in_cast_flags, strict=True)
    ):
      if not needs_cast:
        continue
      orig_in = tensors[orig_in_idx]
      f16_tensor = copy.deepcopy(orig_in)
      f16_tensor.type = TensorType.FLOAT16
      f16_tensor.buffer = 0
      f16_tensor.name = f"{cluster.function_name}_in_{pos}_f16".encode("utf-8")
      f16_idx = len(tensors)
      tensors.append(f16_tensor)
      dispatch_inputs[pos] = f16_idx

      if cast_opcode is None:
        cast_opcode = _ensure_opcode(stitched_fb, BuiltinOperator.CAST)
      cast_op = schema_fb.OperatorT()
      cast_op.opcodeIndex = cast_opcode
      cast_op.inputs = [orig_in_idx]
      cast_op.outputs = [f16_idx]
      cast_op.builtinOptionsType = schema_fb.BuiltinOptions.CastOptions
      cast_opts = schema_fb.CastOptionsT()
      cast_opts.inDataType = orig_in.type
      cast_opts.outDataType = TensorType.FLOAT16
      cast_op.builtinOptions = cast_opts
      in_cast_ops.append(cast_op)

    dispatch_outputs = list(cluster.output_tensors)
    cast_ops: list[schema_fb.OperatorT] = []
    for pos, (orig_out_idx, needs_cast) in enumerate(
        zip(cluster.output_tensors, out_cast_flags, strict=True)
    ):
      if not needs_cast:
        continue
      orig_out = tensors[orig_out_idx]
      f16_tensor = copy.deepcopy(orig_out)
      f16_tensor.type = TensorType.FLOAT16
      f16_tensor.buffer = 0
      f16_tensor.name = f"{cluster.function_name}_out_{pos}_f16".encode("utf-8")
      f16_idx = len(tensors)
      tensors.append(f16_tensor)
      dispatch_outputs[pos] = f16_idx

      if cast_opcode is None:
        cast_opcode = _ensure_opcode(stitched_fb, BuiltinOperator.CAST)
      cast_op = schema_fb.OperatorT()
      cast_op.opcodeIndex = cast_opcode
      cast_op.inputs = [f16_idx]
      cast_op.outputs = [orig_out_idx]
      cast_op.builtinOptionsType = schema_fb.BuiltinOptions.CastOptions
      cast_opts = schema_fb.CastOptionsT()
      cast_opts.inDataType = TensorType.FLOAT16
      cast_opts.outDataType = orig_out.type
      cast_op.builtinOptions = cast_opts
      cast_ops.append(cast_op)

    disp_op = schema_fb.OperatorT()
    disp_op.opcodeIndex = dispatch_opcode
    disp_op.inputs = dispatch_inputs
    disp_op.outputs = dispatch_outputs
    for c_pos, cast_op in enumerate(in_cast_ops):
      scheduled.append(((cluster.level, -1, c_pos), cast_op))
    scheduled.append(((cluster.level, 0, cluster.op_indices[0]), disp_op))
    for c_pos, cast_op in enumerate(cast_ops):
      scheduled.append(((cluster.level, 1, c_pos), cast_op))

  scheduled.sort(key=lambda item: item[0])
  sg.tensors = tensors
  sg.operators = [op for _, op in scheduled]

  stitched_bytes = _serialize_model(stitched_fb)
  stitched_ir = ir.Model.load_from_bytes(stitched_bytes)
  buffer_id = stitched_ir.register_buffer(container)

  stitched_sg = stitched_ir.subgraph(0)
  dispatch_ops = [op for op in stitched_sg.ops if op.is_dispatch_op]
  if len(dispatch_ops) != len(plan.ane_clusters):
    raise RuntimeError(
        f"Expected {len(plan.ane_clusters)} DISPATCH_OPs, found"
        f" {len(dispatch_ops)}."
    )
  for disp_op, cluster in zip(dispatch_ops, plan.ane_clusters, strict=True):
    stitched_ir.attach_asset(disp_op, buffer_id, cluster.function_name)

  stitched_sg.dce()
  stitched_ir.set_build_stamp(soc_manufacturer, soc_model)
  return stitched_ir.serialize(bytecode_alignment=bytecode_alignment)
