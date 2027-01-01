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

"""Algebraic and structural IR pattern rewrites (`P1`–`P10`).

`pattern_pass` runs in `default_transforms()` after `composite_pass` and before
`precision_pass` and `layout_pass`:

*   **P1** (`ONE_HOT -> [SELECT_V2(oob_mask, NaN, onehot)] -> FULLY_CONNECTED`
    to `EMBEDDING_LOOKUP`): replaces dense one-hot matrix multiplications with
    transposed-table `EMBEDDING_LOOKUP` gathers plus out-of-bounds zero/NaN
    masking.
*   **P2** (`jnp.floor_divide(a, b)` integer expansion to `FLOOR_DIV(a, b)`):
    collapses XLA/TFLite's `DIV + SIGN/LESS + FLOOR_MOD + SELECT` expansion of
    integer floor division into a single `FLOOR_DIV` operator.
*   **P3** (`CAST(BOOL -> INT32/INT64) -> TILE(multiples) -> CAST(-> BOOL)` to
    `BROADCAST_TO`): replaces integer-cast boolean tiling along singleton axes
    with a direct `BROADCAST_TO` on `BOOL`.
*   **P4** (`NOT_EQUAL(x, y) -> LOGICAL_NOT` to `EQUAL(x, y)`): folds negated
    inequality checks into a single `EQUAL`.
*   **P5** (nested same-axis `CONCATENATION` flattening): collapses chains or
    trees of single-use `CONCATENATION` operators along the same normalized axis
    into a single flat `CONCATENATION`.
*   **P6** (`TRANSPOSE` hoisting across single-root `SLICE -> elementwise ->
    CONCATENATION` DAGs): hoists post-RoPE axis permutations (or the leading
    swap of a 3-cycle permutation such as `[0, 2, 3, 1] = [0, 2, 1, 3] o
    [0, 1, 3, 2]`) upstream of single-root slice-to-concat regions whenever
    side inputs broadcast without data movement.
*   **P7** (NCHW rank-4 promotion of rank-3 `[B, S, C]` `GELU -> [MUL]` MLP
    activations): under `LayoutPolicy.NCHW`, promotes rank-3 `GELU` and `GeGLU`
    (`GELU * gate`) blocks adjacent to `FULLY_CONNECTED` / `BATCH_MATMUL` into
    `[B, C, 1, S]` so `MPSGraph` and `ANECompiler` do not wrap multi-op `GELU`
    elementwise chains in `[B, C, 1, S] <-> [B, S, 1, C]` transposes.
*   **P8** (unfused last-axis `RMSNorm` and `LayerNorm` folding to
    `odml.rms_norm`): collapses unfused last-axis `RMSNorm` chains
    (`x * RSQRT(MEAN(square(x)) + eps) [* scale]` and `SUM`-based equivalents)
    and `LayerNorm` chains (mean-centered `d * RSQRT(...)` as well as
    `SQUARED_DIFFERENCE`-based `x * inv + (-(mean * inv))` / `x * inv - mean *
    inv` expansions with `keep_dims=True` or singleton-axis `keep_dims=False` +
    `RESHAPE`) into `[MEAN(axis=-1, keep_dims=True) -> SUB ->]
    STABLEHLO_COMPOSITE` (`odml.rms_norm`) when `odml.rms_norm` is registered
    and not configured for decomposition, avoiding `FLOAT32` variance-cone GPU
    fallbacks on ANE.
*   **P9** (block-reshaped sliding-window `CONCATENATION` folding): replaces
    `[PAD(axis=1)] -> RESHAPE([1, N*B, *tail] -> [N, B, *tail]) ->
    SLICE(begin=[k, 0...], size=[W, B, *tail])_{k=0..K-1} ->
    CONCATENATION(axis=1)` with `W` direct window `SLICE` ops on `[1, T, *tail]`
    concatenated along `axis=0` (peeling unused trailing `PAD`), avoiding
    batch-splitting `RESHAPE` dimension-order violations in `ANECompiler`.
*   **P10** (Conformer `rel_shift` `PAD -> RESHAPE -> SLICE -> RESHAPE` to a
    `{0, 1}` selection `FULLY_CONNECTED`): avoids `ANECCompileOffline` errors.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import TypeGuard

from flatbuffers import flexbuffers
import numpy as np

from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ElementType = ir.ElementType
OpCode = ir.OpCode

_INT_INDEX_TYPES = frozenset({ElementType.INT32, ElementType.INT64})
_FLOAT_TABLE_TYPES = frozenset({ElementType.FLOAT16, ElementType.FLOAT32})
_WEIGHTS_FORMAT_DEFAULT = 0


class _OpEmitter:
  """Inserts operators sequentially into `subgraph` starting at `cursor`."""

  def __init__(self, subgraph: ir.Subgraph, cursor: int):
    self._subgraph = subgraph
    self._cursor = cursor

  def __call__(
      self,
      code: OpCode,
      inputs: Sequence[ir.Tensor],
      outputs: Sequence[ir.Tensor],
      builtin_options: object | None = None,
  ) -> ir.Op:
    op = self._subgraph.add_op(
        code,
        list(inputs),
        list(outputs),
        index=self._cursor,
        builtin_options=builtin_options,
    )
    self._cursor += 1
    return op


def _is_static(tensor: ir.Tensor) -> bool:
  """Whether `tensor` is ranked with all static, non-negative dimensions."""
  shape = tensor.shape
  return shape is not None and all(dim >= 0 for dim in shape)


def _no_fused_activation(op: ir.Op) -> bool:
  """Whether `op` has no fused activation function."""
  return (
      fused_activation.fused_activation_of(op)
      == fused_activation.Activation.NONE
  )


def _is_single_internal_use(
    tensor: ir.Tensor, consumer: ir.Op, position: int
) -> bool:
  """Whether `tensor` is an internal tensor used only at `(consumer, position)`."""
  return (
      not tensor.is_subgraph_output
      and not tensor.is_subgraph_input
      and tensor.users == [(consumer, position)]
  )


def _is_scalar_or_uniform_int_const(tensor: ir.Tensor, value: int) -> bool:
  """Whether `tensor` is an integer constant whose elements all equal `value`."""
  if (
      not tensor.is_constant
      or tensor.element_type not in ir_utils.INTEGER_TYPES
  ):
    return False
  arr = ir_utils.constant_array(tensor)
  return arr.size > 0 and bool(np.all(arr == value))


def _is_scalar_int_const(tensor: ir.Tensor, value: int) -> bool:
  """Whether `tensor` is a 1-element integer constant equal to `value`."""
  if (
      not tensor.is_constant
      or tensor.element_type not in ir_utils.INTEGER_TYPES
  ):
    return False
  arr = ir_utils.constant_array(tensor)
  return arr.size == 1 and int(arr.reshape(-1)[0]) == value


def _is_scalar_float_const(tensor: ir.Tensor, value: float) -> bool:
  """Whether `tensor` is a 1-element floating constant equal to `value`."""
  if not tensor.is_constant or tensor.element_type not in ir_utils.FLOAT_TYPES:
    return False
  arr = ir_utils.constant_array(tensor)
  return arr.size == 1 and float(arr.reshape(-1)[0]) == value


def _is_nan_scalar_const(tensor: ir.Tensor) -> bool:
  """Whether `tensor` is a 1-element floating `NaN` constant."""
  if not tensor.is_constant or tensor.element_type not in ir_utils.FLOAT_TYPES:
    return False
  arr = ir_utils.constant_array(tensor)
  return arr.size == 1 and bool(np.isnan(arr.reshape(-1)[0]))


def _same_tensor_or_const(lhs: ir.Tensor, rhs: ir.Tensor) -> bool:
  """Whether `lhs` and `rhs` are the same tensor or identical constants."""
  if lhs == rhs:
    return True
  if (
      lhs.is_constant
      and rhs.is_constant
      and lhs.element_type == rhs.element_type
      and lhs.shape == rhs.shape
      and lhs.quantization == rhs.quantization
  ):
    return np.array_equal(
        ir_utils.constant_array(lhs), ir_utils.constant_array(rhs)
    )
  return False


def _broadcasts_to(
    source_shape: Sequence[int], target_shape: Sequence[int]
) -> bool:
  """Whether `source_shape` broadcasts to `target_shape` without expanding it."""
  try:
    result = np.broadcast_shapes(tuple(source_shape), tuple(target_shape))
  except ValueError:
    return False
  return tuple(result) == tuple(target_shape)


def _reshape_options(shape: Sequence[int]) -> schema_fb.ReshapeOptionsT:
  options = schema_fb.ReshapeOptionsT()
  options.newShape = [int(dim) for dim in shape]
  return options


def _transpose_2d_quantization(
    quantization: ir.Quantization,
) -> ir.Quantization:
  """Transposes the axis of a 2-D tensor's quantization parameters."""
  if isinstance(quantization, ir.PerChannelQuantization):
    return ir.PerChannelQuantization(
        scales=quantization.scales,
        zero_points=quantization.zero_points,
        quantized_dimension=1 - int(quantization.quantized_dimension),
    )
  return quantization


# ------------------------------------------------------------------------- P1


def _extract_fc_weight_constant(
    w_in: ir.Tensor, out_type: ElementType
) -> tuple[ir.Tensor, bool] | None:
  """Returns `(weight_const, is_quantized)` for a transposable 2-D FC weight."""
  if w_in.is_constant:
    if (
        w_in.element_type == out_type
        and w_in.quantization is None
        and _is_static(w_in)
        and len(ir_utils.shape(w_in)) == 2
    ):
      return w_in, False
    if (
        ir_utils.is_quantized(w_in)
        and isinstance(
            w_in.quantization,
            (ir.PerTensorQuantization, ir.PerChannelQuantization),
        )
        and _is_static(w_in)
        and len(ir_utils.shape(w_in)) == 2
    ):
      return w_in, True
    return None

  producer = w_in.defining_op
  if (
      producer is not None
      and producer.code == OpCode.DEQUANTIZE
      and len(producer.inputs) == 1
  ):
    q_w = producer.inputs[0]
    if (
        q_w.is_constant
        and _is_static(q_w)
        and len(ir_utils.shape(q_w)) == 2
        and (
            q_w.quantization is None
            or isinstance(
                q_w.quantization,
                (ir.PerTensorQuantization, ir.PerChannelQuantization),
            )
        )
    ):
      return q_w, q_w.quantization is not None or q_w.element_type != out_type
  return None


def _try_rewrite_onehot_fc(subgraph: ir.Subgraph, fc: ir.Op) -> bool:
  """Rewrites `ONE_HOT -> [SELECT_V2(NaN)] -> FULLY_CONNECTED` (`P1`)."""
  if (
      fc.code != OpCode.FULLY_CONNECTED
      or len(fc.inputs) != 2
      or len(fc.outputs) != 1
      or not _no_fused_activation(fc)
  ):
    return False
  fc_opts = fc.builtin_options
  if int(getattr(fc_opts, "weightsFormat", 0)) != _WEIGHTS_FORMAT_DEFAULT:
    return False

  out_tensor = fc.outputs[0]
  if (
      out_tensor.element_type not in _FLOAT_TABLE_TYPES
      or out_tensor.quantization is not None
      or not _is_static(out_tensor)
  ):
    return False
  out_shape = ir_utils.shape(out_tensor)

  w_info = _extract_fc_weight_constant(fc.inputs[1], out_tensor.element_type)
  if w_info is None:
    return False
  w_const, w_needs_dequantize = w_info
  n, depth = ir_utils.shape(w_const)
  if n <= 0 or depth <= 0:
    return False

  lhs = fc.inputs[0]
  if not _is_single_internal_use(lhs, fc, 0):
    return False

  select_op: ir.Op | None = None
  oob_mask: ir.Tensor | None = None
  nan_const: ir.Tensor | None = None
  lhs_producer = lhs.defining_op
  if lhs_producer is None:
    return False

  if lhs_producer.code == OpCode.SELECT_V2:
    if len(lhs_producer.inputs) != 3 or len(lhs_producer.outputs) != 1:
      return False
    select_op = lhs_producer
    oob_mask, nan_const, onehot_out = select_op.inputs
    if (
        not _is_single_internal_use(onehot_out, select_op, 2)
        or not _is_nan_scalar_const(nan_const)
        or nan_const.element_type != out_tensor.element_type
        or oob_mask.element_type != ElementType.BOOL
        or not _is_static(oob_mask)
    ):
      return False
  else:
    onehot_out = lhs

  onehot_op = onehot_out.defining_op
  if (
      onehot_op is None
      or onehot_op.code != OpCode.ONE_HOT
      or len(onehot_op.inputs) != 4
      or len(onehot_op.outputs) != 1
      or onehot_out.element_type != out_tensor.element_type
      or onehot_out.quantization is not None
  ):
    return False

  indices, depth_tensor, on_tensor, off_tensor = onehot_op.inputs
  if indices.element_type not in _INT_INDEX_TYPES or not _is_static(indices):
    return False
  idx_shape = ir_utils.shape(indices)
  num_tokens = math.prod(idx_shape)
  if not idx_shape or num_tokens <= 0:
    return False

  onehot_opts = onehot_op.builtin_options
  axis = int(getattr(onehot_opts, "axis", -1))
  if axis not in (-1, len(idx_shape)):
    return False
  if (
      not _is_scalar_int_const(depth_tensor, depth)
      or not _is_scalar_float_const(on_tensor, 1.0)
      or not _is_scalar_float_const(off_tensor, 0.0)
  ):
    return False

  mask_shape = (*idx_shape, 1)
  if oob_mask is not None:
    oob_shape = ir_utils.shape(oob_mask)
    if oob_shape and (
        oob_shape[-1] != 1 or not _broadcasts_to(oob_shape, mask_shape)
    ):
      return False

  unflat_shape = (*idx_shape, n)
  if out_shape not in (unflat_shape, (num_tokens, n)):
    return False

  cursor = fc.index
  subgraph.remove_op(fc)
  _emit = _OpEmitter(subgraph, cursor)

  # 1. Transpose W[N, depth] -> W_t[depth, N].
  w_t_array = np.ascontiguousarray(ir_utils.constant_array(w_const).T)
  if not w_needs_dequantize:
    w_t = ir_utils.add_constant(
        subgraph,
        w_t_array,
        name=ir_utils.derived_name(w_const, "transposed"),
        element_type=w_const.element_type,
    )
  else:
    q_w_t = ir_utils.add_constant(
        subgraph,
        w_t_array,
        name=ir_utils.derived_name(w_const, "transposed"),
        element_type=w_const.element_type,
        quantization=_transpose_2d_quantization(w_const.quantization),
    )
    w_t = ir_utils.add_tensor_like(
        out_tensor,
        suffix="table_dequantized",
        shape=(depth, n),
        quantization=None,
    )
    _emit(OpCode.DEQUANTIZE, [q_w_t], [w_t])

  # 2. Clamp indices into [0, depth - 1].
  idx_dtype = dtypes.numpy_dtype(indices.element_type)
  zero_idx = ir_utils.add_constant(
      subgraph,
      np.array(0, dtype=idx_dtype),
      name=ir_utils.derived_name(indices, "zero"),
      element_type=indices.element_type,
  )
  max_idx = ir_utils.add_constant(
      subgraph,
      np.array(depth - 1, dtype=idx_dtype),
      name=ir_utils.derived_name(indices, "max_idx"),
      element_type=indices.element_type,
  )
  clamped_hi = ir_utils.add_tensor_like(
      indices, suffix="clamped_hi", quantization=None
  )
  _emit(OpCode.MINIMUM, [indices, max_idx], [clamped_hi])
  clamped = ir_utils.add_tensor_like(
      indices, suffix="clamped", quantization=None
  )
  _emit(OpCode.MAXIMUM, [clamped_hi, zero_idx], [clamped])

  # 3. EMBEDDING_LOOKUP on 1-D flattened indices, then unflatten if rank > 1.
  if len(idx_shape) == 1:
    flat_indices = clamped
  else:
    flat_shape_const = ir_utils.add_constant(
        subgraph,
        np.array([num_tokens], dtype=np.int32),
        name=ir_utils.derived_name(indices, "flat_shape"),
    )
    flat_indices = ir_utils.add_tensor_like(
        indices, suffix="flat", shape=(num_tokens,), quantization=None
    )
    _emit(
        OpCode.RESHAPE,
        [clamped, flat_shape_const],
        [flat_indices],
        _reshape_options((num_tokens,)),
    )

  lookup_out = ir_utils.add_tensor_like(
      out_tensor, suffix="lookup", shape=(num_tokens, n), quantization=None
  )
  _emit(OpCode.EMBEDDING_LOOKUP, [flat_indices, w_t], [lookup_out])

  if len(idx_shape) == 1:
    gathered = lookup_out
  else:
    unflat_shape_const = ir_utils.add_constant(
        subgraph,
        np.array(unflat_shape, dtype=np.int32),
        name=ir_utils.derived_name(out_tensor, "unflat_shape"),
    )
    gathered = ir_utils.add_tensor_like(
        out_tensor, suffix="gathered", shape=unflat_shape, quantization=None
    )
    _emit(
        OpCode.RESHAPE,
        [lookup_out, unflat_shape_const],
        [gathered],
        _reshape_options(unflat_shape),
    )

  # 4. Mask out-of-range indices (indices < 0 or indices >= depth) to 0.0.
  depth_const = ir_utils.add_constant(
      subgraph,
      np.array(depth, dtype=idx_dtype),
      name=ir_utils.derived_name(indices, "depth"),
      element_type=indices.element_type,
  )
  lt_zero = ir_utils.add_tensor_like(
      indices,
      suffix="lt_zero",
      element_type=ElementType.BOOL,
      quantization=None,
  )
  _emit(OpCode.LESS, [indices, zero_idx], [lt_zero])
  ge_depth = ir_utils.add_tensor_like(
      indices,
      suffix="ge_depth",
      element_type=ElementType.BOOL,
      quantization=None,
  )
  _emit(OpCode.GREATER_EQUAL, [indices, depth_const], [ge_depth])
  is_oob = ir_utils.add_tensor_like(
      indices,
      suffix="is_oob",
      element_type=ElementType.BOOL,
      quantization=None,
  )
  _emit(OpCode.LOGICAL_OR, [lt_zero, ge_depth], [is_oob])
  mask_shape_const = ir_utils.add_constant(
      subgraph,
      np.array(mask_shape, dtype=np.int32),
      name=ir_utils.derived_name(indices, "mask_shape"),
  )
  is_oob_exp = ir_utils.add_tensor_like(
      is_oob, suffix="expanded", shape=mask_shape, quantization=None
  )
  _emit(
      OpCode.RESHAPE,
      [is_oob, mask_shape_const],
      [is_oob_exp],
      _reshape_options(mask_shape),
  )

  float_dtype = dtypes.numpy_dtype(out_tensor.element_type)
  zero_float = ir_utils.add_constant(
      subgraph,
      np.array(0.0, dtype=float_dtype),
      name=ir_utils.derived_name(out_tensor, "zero"),
      element_type=out_tensor.element_type,
  )

  needs_final_reshape = out_shape != unflat_shape
  if select_op is None and not needs_final_reshape:
    _emit(OpCode.SELECT_V2, [is_oob_exp, zero_float, gathered], [out_tensor])
    return True

  zero_masked = ir_utils.add_tensor_like(
      out_tensor, suffix="zero_masked", shape=unflat_shape, quantization=None
  )
  _emit(OpCode.SELECT_V2, [is_oob_exp, zero_float, gathered], [zero_masked])
  current = zero_masked

  if select_op is not None:
    assert oob_mask is not None and nan_const is not None
    if not needs_final_reshape:
      _emit(OpCode.SELECT_V2, [oob_mask, nan_const, current], [out_tensor])
      return True
    nan_masked = ir_utils.add_tensor_like(
        out_tensor, suffix="nan_masked", shape=unflat_shape, quantization=None
    )
    _emit(OpCode.SELECT_V2, [oob_mask, nan_const, current], [nan_masked])
    current = nan_masked

  out_shape_const = ir_utils.add_constant(
      subgraph,
      np.array(out_shape, dtype=np.int32),
      name=ir_utils.derived_name(out_tensor, "out_shape"),
  )
  _emit(
      OpCode.RESHAPE,
      [current, out_shape_const],
      [out_tensor],
      _reshape_options(out_shape),
  )
  return True


# ------------------------------------------------------------------------- P2


def _is_sign_of(tensor: ir.Tensor, target: ir.Tensor) -> bool:
  """Whether `tensor` is `SIGN(target)` or a constant equal to `np.sign(target)`."""
  op = tensor.defining_op
  if op is not None and op.code == OpCode.SIGN and len(op.inputs) == 1:
    return _same_tensor_or_const(op.inputs[0], target)
  if (
      tensor.is_constant
      and target.is_constant
      and tensor.element_type in ir_utils.INTEGER_TYPES
      and target.element_type in ir_utils.INTEGER_TYPES
  ):
    target_val = ir_utils.constant_array(target)
    if target_val.size > 0 and np.all(target_val != 0):
      expected_sign = np.sign(target_val)
      if np.all(expected_sign == expected_sign.reshape(-1)[0]):
        return _is_scalar_or_uniform_int_const(
            tensor, int(expected_sign.reshape(-1)[0])
        )
  return False


def _is_less_zero(tensor: ir.Tensor, target: ir.Tensor) -> bool:
  """Whether `tensor` computes `target < 0`."""
  op = tensor.defining_op
  if op is None or len(op.inputs) != 2:
    return False
  lhs, rhs = op.inputs
  if op.code == OpCode.LESS:
    return _same_tensor_or_const(lhs, target) and (
        _is_scalar_or_uniform_int_const(rhs, 0)
    )
  if op.code == OpCode.GREATER:
    return _is_scalar_or_uniform_int_const(lhs, 0) and _same_tensor_or_const(
        rhs, target
    )
  return False


def _is_sign_diff(tensor: ir.Tensor, a: ir.Tensor, b: ir.Tensor) -> bool:
  """Whether `tensor` checks that `a` and `b` have opposite signs."""
  op = tensor.defining_op
  if op is None:
    return False
  if op.code == OpCode.NOT_EQUAL and len(op.inputs) == 2:
    u, v = op.inputs
    if (_is_sign_of(u, a) and _is_sign_of(v, b)) or (
        _is_sign_of(u, b) and _is_sign_of(v, a)
    ):
      return True
    if (_is_less_zero(u, a) and _is_less_zero(v, b)) or (
        _is_less_zero(u, b) and _is_less_zero(v, a)
    ):
      return True
  if _is_less_zero(tensor, a) and b.is_constant:
    b_val = ir_utils.constant_array(b)
    if b_val.size > 0 and np.all(b_val > 0):
      return True
  return False


def _is_rem_non_zero(tensor: ir.Tensor, a: ir.Tensor, b: ir.Tensor) -> bool:
  """Whether `tensor` computes `FLOOR_MOD(a, b) != 0`."""
  ne_op = tensor.defining_op
  if ne_op is None or ne_op.code != OpCode.NOT_EQUAL or len(ne_op.inputs) != 2:
    return False
  u, v = ne_op.inputs
  if _is_scalar_or_uniform_int_const(v, 0):
    rem = u
  elif _is_scalar_or_uniform_int_const(u, 0):
    rem = v
  else:
    return False
  mod_op = rem.defining_op
  if (
      mod_op is None
      or mod_op.code != OpCode.FLOOR_MOD
      or len(mod_op.inputs) != 2
  ):
    return False
  return _same_tensor_or_const(mod_op.inputs[0], a) and _same_tensor_or_const(
      mod_op.inputs[1], b
  )


def _is_q_minus_one(tensor: ir.Tensor, q: ir.Tensor) -> bool:
  """Whether `tensor` computes `q - 1` (via `SUB(q, 1)` or `ADD(q, -1)`)."""
  op = tensor.defining_op
  if op is None or len(op.inputs) != 2 or not _no_fused_activation(op):
    return False
  lhs, rhs = op.inputs
  if op.code == OpCode.SUB:
    return lhs == q and _is_scalar_or_uniform_int_const(rhs, 1)
  if op.code == OpCode.ADD:
    return (lhs == q and _is_scalar_or_uniform_int_const(rhs, -1)) or (
        rhs == q and _is_scalar_or_uniform_int_const(lhs, -1)
    )
  return False


def _try_rewrite_floor_div(subgraph: ir.Subgraph, select_op: ir.Op) -> bool:
  """Rewrites `jnp.floor_divide(a, b)` expansion into `FLOOR_DIV(a, b)` (`P2`)."""
  if (
      select_op.code not in (OpCode.SELECT, OpCode.SELECT_V2)
      or len(select_op.inputs) != 3
      or len(select_op.outputs) != 1
  ):
    return False
  cond, on_true, q = select_op.inputs
  out = select_op.outputs[0]
  if out.element_type not in _INT_INDEX_TYPES:
    return False

  div_op = q.defining_op
  if (
      div_op is None
      or div_op.code != OpCode.DIV
      or len(div_op.inputs) != 2
      or not _no_fused_activation(div_op)
  ):
    return False
  a, b = div_op.inputs
  if a.element_type != out.element_type or b.element_type != out.element_type:
    return False

  if not _is_q_minus_one(on_true, q):
    return False

  and_op = cond.defining_op
  if (
      and_op is None
      or and_op.code != OpCode.LOGICAL_AND
      or len(and_op.inputs) != 2
  ):
    return False
  c0, c1 = and_op.inputs
  if not (
      (_is_sign_diff(c0, a, b) and _is_rem_non_zero(c1, a, b))
      or (_is_sign_diff(c1, a, b) and _is_rem_non_zero(c0, a, b))
  ):
    return False

  insert_index = select_op.index
  subgraph.remove_op(select_op)
  subgraph.add_op(
      OpCode.FLOOR_DIV,
      [a, b],
      [out],
      index=insert_index,
  )
  return True


# ------------------------------------------------------------------------- P3


def _try_rewrite_bool_tile(subgraph: ir.Subgraph, cast_out_op: ir.Op) -> bool:
  """Rewrites `CAST(BOOL->INT) -> TILE -> CAST(->BOOL)` to `BROADCAST_TO` (`P3`)."""
  if (
      cast_out_op.code != OpCode.CAST
      or len(cast_out_op.inputs) != 1
      or len(cast_out_op.outputs) != 1
  ):
    return False
  tiled_int = cast_out_op.inputs[0]
  y = cast_out_op.outputs[0]
  if y.element_type != ElementType.BOOL or tiled_int.element_type not in (
      _INT_INDEX_TYPES
  ):
    return False

  tile_op = tiled_int.defining_op
  if (
      tile_op is None
      or tile_op.code != OpCode.TILE
      or len(tile_op.inputs) != 2
      or len(tile_op.outputs) != 1
  ):
    return False
  cast_in_out, multiples = tile_op.inputs
  if (
      cast_in_out.element_type not in _INT_INDEX_TYPES
      or not multiples.is_constant
      or multiples.element_type not in _INT_INDEX_TYPES
  ):
    return False

  cast_in_op = cast_in_out.defining_op
  if (
      cast_in_op is None
      or cast_in_op.code != OpCode.CAST
      or len(cast_in_op.inputs) != 1
  ):
    return False
  x = cast_in_op.inputs[0]
  if x.element_type != ElementType.BOOL or not _is_static(x):
    return False

  x_shape = ir_utils.shape(x)
  mults = [int(m) for m in ir_utils.constant_array(multiples).reshape(-1)]
  if len(mults) != len(x_shape) or any(m < 1 for m in mults):
    return False
  if any(dim != 1 and mult != 1 for dim, mult in zip(x_shape, mults)):
    return False

  target_shape = tuple(dim * mult for dim, mult in zip(x_shape, mults))
  if y.shape is not None and tuple(y.shape) != target_shape:
    return False
  if y.shape is None:
    y.set_shape(target_shape)

  insert_index = cast_out_op.index
  shape_const = ir_utils.add_constant(
      subgraph,
      np.array(target_shape, dtype=np.int32),
      name=ir_utils.derived_name(y, "broadcast_shape"),
  )
  subgraph.remove_op(cast_out_op)
  subgraph.add_op(
      OpCode.BROADCAST_TO,
      [x, shape_const],
      [y],
      index=insert_index,
  )
  return True


# ------------------------------------------------------------------------- P4


def _try_rewrite_not_not_equal(subgraph: ir.Subgraph, not_op: ir.Op) -> bool:
  """Rewrites `NOT_EQUAL(x, y) -> LOGICAL_NOT` into `EQUAL(x, y)` (`P4`)."""
  if (
      not_op.code != OpCode.LOGICAL_NOT
      or len(not_op.inputs) != 1
      or len(not_op.outputs) != 1
  ):
    return False
  ne_out = not_op.inputs[0]
  if not _is_single_internal_use(ne_out, not_op, 0):
    return False
  ne_op = ne_out.defining_op
  if (
      ne_op is None
      or ne_op.code != OpCode.NOT_EQUAL
      or len(ne_op.inputs) != 2
      or len(ne_op.outputs) != 1
  ):
    return False
  x, y = ne_op.inputs
  out = not_op.outputs[0]
  insert_index = not_op.index
  subgraph.remove_op(not_op)
  subgraph.add_op(
      OpCode.EQUAL,
      [x, y],
      [out],
      index=insert_index,
  )
  return True


# ------------------------------------------------------------------------- P5


def _concat_axis(op: ir.Op, rank: int) -> int | None:
  """Returns the normalized axis of a `CONCATENATION` op, or `None` if invalid."""
  raw_axis = int(getattr(op.builtin_options, "axis", 0))
  axis = raw_axis + rank if raw_axis < 0 else raw_axis
  return axis if 0 <= axis < rank else None


def _try_flatten_nested_concat(subgraph: ir.Subgraph, concat_op: ir.Op) -> bool:
  """Flattens single-use nested `CONCATENATION` ops on the same axis (`P5`)."""
  if (
      concat_op.code != OpCode.CONCATENATION
      or not concat_op.inputs
      or len(concat_op.outputs) != 1
  ):
    return False
  out = concat_op.outputs[0]
  if not _is_static(out):
    return False
  rank = len(ir_utils.shape(out))
  if rank == 0:
    return False
  axis = _concat_axis(concat_op, rank)
  if axis is None:
    return False

  new_inputs: list[ir.Tensor] = []
  flattened = False
  for pos, inp in enumerate(concat_op.inputs):
    producer = inp.defining_op
    if (
        producer is not None
        and producer.code == OpCode.CONCATENATION
        and producer.inputs
        and len(producer.outputs) == 1
        and _no_fused_activation(producer)
        and _is_single_internal_use(inp, concat_op, pos)
        and _is_static(inp)
        and len(ir_utils.shape(inp)) == rank
        and _concat_axis(producer, rank) == axis
        and inp.element_type == out.element_type
        and inp.quantization == out.quantization
        and all(
            _is_static(child)
            and len(ir_utils.shape(child)) == rank
            and child.element_type == out.element_type
            and child.quantization == out.quantization
            for child in producer.inputs
        )
    ):
      new_inputs.extend(producer.inputs)
      flattened = True
    else:
      new_inputs.append(inp)

  if not flattened:
    return False

  opts = schema_fb.ConcatenationOptionsT()
  opts.axis = axis
  opts.fusedActivationFunction = int(
      getattr(concat_op.builtin_options, "fusedActivationFunction", 0)
  )
  insert_index = concat_op.index
  subgraph.remove_op(concat_op)
  subgraph.add_op(
      OpCode.CONCATENATION,
      new_inputs,
      [out],
      index=insert_index,
      builtin_options=opts,
  )
  return True


# ------------------------------------------------------------------------- P6

_HOISTABLE_ELEMENTWISE_OPS = frozenset({
    OpCode.ADD,
    OpCode.SUB,
    OpCode.MUL,
    OpCode.DIV,
    OpCode.NEG,
})


def _non_singleton_perm_swaps(shape: Sequence[int], perm: Sequence[int]) -> int:
  """Minimum 2-axis swaps moved by `perm` among non-singleton axes of `shape`."""
  non_singleton = [axis for axis, dim in enumerate(shape) if dim != 1]
  index_of = {axis: idx for idx, axis in enumerate(non_singleton)}
  rel_perm = [index_of[axis] for axis in perm if shape[axis] != 1]
  visited = [False] * len(rel_perm)
  cycles = 0
  for i in range(len(rel_perm)):
    if visited[i]:
      continue
    cycles += 1
    cur = i
    while not visited[cur]:
      visited[cur] = True
      cur = rel_perm[cur]
  return len(rel_perm) - cycles


def _collect_slice_concat_hoist_region(
    y: ir.Tensor,
    transpose_op: ir.Op,
    prefix: tuple[int, ...],
    *,
    allow_transposed_boundaries: bool = False,
) -> tuple[ir.Tensor, set[ir.Op], set[ir.Tensor], set[ir.Tensor]] | None:
  """Collects a closed single-root slice-to-concat DAG hoistable by `prefix`."""
  y_shape = ir_utils.shape(y)
  rank = len(y_shape)
  concat_axis = (
      _concat_axis(y.defining_op, rank) if y.defining_op is not None else None
  )
  region_op_codes = _HOISTABLE_ELEMENTWISE_OPS | {OpCode.CONCATENATION}
  region_ops: set[ir.Op] = set()
  internal_tensors: set[ir.Tensor] = set()
  free_boundaries: set[ir.Tensor] = set()
  roots: set[ir.Tensor] = set()
  visited: set[ir.Tensor] = set()
  pending: list[ir.Tensor] = [y]

  while pending:
    t = pending.pop()
    if t in visited:
      continue
    visited.add(t)
    if (
        not _is_static(t)
        or t.quantization is not None
        or t.element_type != y.element_type
    ):
      return None
    t_shape = ir_utils.shape(t)
    if len(t_shape) > rank or any(dim <= 0 for dim in t_shape):
      return None
    padded = (1,) * (rank - len(t_shape)) + t_shape
    op = t.defining_op
    # A region-computed tensor one element wide on the concat axis is a narrow
    # branch of the concatenation, not a broadcast operand.
    narrow_branch_axis = (
        concat_axis if op is not None and op.code in region_op_codes else None
    )
    is_broadcast_or_const = (
        t.is_constant
        or len(t_shape) < rank
        or any(
            p == 1 and yd > 1 and axis != narrow_branch_axis
            for axis, (p, yd) in enumerate(zip(padded, y_shape))
        )
    )

    if (
        t != y
        and (op is None or op.code != OpCode.SLICE)
        and (
            len(t_shape) == 0
            or ir_utils.preserves_linear_order(padded, prefix)
            or (allow_transposed_boundaries and is_broadcast_or_const)
        )
    ):
      free_boundaries.add(t)
      continue

    if (
        len(t_shape) != rank
        or t.is_subgraph_input
        or t.is_subgraph_output
        or op is None
    ):
      return None

    if op.code == OpCode.CONCATENATION:
      if (
          len(op.outputs) != 1
          or not op.inputs
          or _concat_axis(op, rank) is None
      ):
        return None
      internal_tensors.add(t)
      region_ops.add(op)
      pending.extend(op.inputs)
    elif op.code in _HOISTABLE_ELEMENTWISE_OPS:
      if len(op.outputs) != 1 or not (1 <= len(op.inputs) <= 2):
        return None
      internal_tensors.add(t)
      region_ops.add(op)
      pending.extend(op.inputs)
    elif op.code == OpCode.SLICE:
      if len(op.inputs) != 3 or len(op.outputs) != 1:
        return None
      src, begin_t, size_t = op.inputs
      if (
          not _is_static(src)
          or src.quantization is not None
          or src.element_type != y.element_type
          or len(ir_utils.shape(src)) != rank
          or any(dim <= 0 for dim in ir_utils.shape(src))
      ):
        return None
      if (
          not begin_t.is_constant
          or not size_t.is_constant
          or begin_t.quantization is not None
          or size_t.quantization is not None
          or begin_t.element_type not in _INT_INDEX_TYPES
          or size_t.element_type not in _INT_INDEX_TYPES
          or ir_utils.shape(begin_t) != (rank,)
          or ir_utils.shape(size_t) != (rank,)
      ):
        return None
      src_shape = ir_utils.shape(src)
      begin_vals = [
          int(v) for v in ir_utils.constant_array(begin_t).reshape(-1)
      ]
      size_vals = [int(v) for v in ir_utils.constant_array(size_t).reshape(-1)]
      if any(b < 0 or b > dim for b, dim in zip(begin_vals, src_shape)):
        return None
      if any(
          s != -1 and (s < 0 or s > dim - b)
          for b, s, dim in zip(begin_vals, size_vals, src_shape)
      ):
        return None
      internal_tensors.add(t)
      region_ops.add(op)
      if (
          src.defining_op is not None
          and src.defining_op.code == OpCode.SLICE
          and not src.is_subgraph_input
          and not src.is_subgraph_output
      ):
        pending.append(src)
      else:
        roots.add(src)
    else:
      return None

  if len(roots) != 1 or not any(op.code == OpCode.SLICE for op in region_ops):
    return None
  root_x = next(iter(roots))
  if root_x in internal_tensors or root_x in free_boundaries:
    return None

  allowed_consumers = region_ops | {transpose_op}
  for t in internal_tensors:
    if t.is_subgraph_output:
      return None
    if any(user_op not in allowed_consumers for user_op, _ in t.users):
      return None
  return root_x, region_ops, internal_tensors, free_boundaries


def _hoist_subgraphs_transposes(
    subgraph: ir.Subgraph, options: options_lib.CompilerOptions
) -> bool:
  """Hoists eligible `TRANSPOSE` ops across slice-to-concat DAGs (`P6`)."""
  rewritten = False
  use_nchw = options.activation_layout == options_lib.LayoutPolicy.NCHW
  root_cache: dict[tuple[ir.Tensor, tuple[int, ...]], ir.Tensor] = {}
  boundary_cache: dict[tuple[ir.Tensor, tuple[int, ...]], ir.Tensor] = {}

  for transpose_op in list(subgraph.ops):
    if (
        transpose_op.code != OpCode.TRANSPOSE
        or len(transpose_op.inputs) != 2
        or len(transpose_op.outputs) != 1
    ):
      continue
    y, perm_tensor = transpose_op.inputs
    t_out = transpose_op.outputs[0]
    if (
        not _is_single_internal_use(y, transpose_op, 0)
        or not _is_static(y)
        or not _is_static(t_out)
        or y.quantization is not None
        or t_out.quantization is not None
        or y.element_type != t_out.element_type
        or not perm_tensor.is_constant
        or perm_tensor.element_type not in ir_utils.INTEGER_TYPES
    ):
      continue
    y_producer = y.defining_op
    if y_producer is None or y_producer.code != OpCode.CONCATENATION:
      continue

    y_shape = ir_utils.shape(y)
    rank = len(y_shape)
    if rank < 3 or any(dim <= 0 for dim in y_shape):
      continue
    concat_axis = _concat_axis(y_producer, rank)
    if concat_axis is None:
      continue
    perm = [int(d) for d in ir_utils.constant_array(perm_tensor).reshape(-1)]
    if len(perm) != rank or sorted(perm) != list(range(rank)):
      continue
    if tuple(y_shape[d] for d in perm) != ir_utils.shape(t_out):
      continue
    if use_nchw and rank == 4 and concat_axis == 1 and perm[1] != 1:
      continue

    total_swaps = _non_singleton_perm_swaps(y_shape, perm)
    if total_swaps == 0:
      continue

    identity = tuple(range(rank))
    candidates: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []
    if use_nchw and rank == 4 and concat_axis == 3 and perm[0] == 0:
      other_axes = [d for d in perm if d not in (0, 3)]
      nchw_prefix = (0, 3, other_axes[0], other_axes[1])
      if _non_singleton_perm_swaps(y_shape, nchw_prefix) > 0:
        nchw_suffix = tuple(nchw_prefix.index(d) for d in perm)
        candidates.append((nchw_prefix, nchw_suffix, True))

    candidates.append((tuple(perm), identity, False))
    prefix_swap = (*perm[:-2], perm[-1], perm[-2])
    suffix_swap = (*range(rank - 2), rank - 1, rank - 2)
    if 0 < _non_singleton_perm_swaps(y_shape, prefix_swap) < total_swaps:
      candidates.append((prefix_swap, suffix_swap, False))

    matched: (
        tuple[
            tuple[int, ...],
            tuple[int, ...],
            ir.Tensor,
            set[ir.Op],
            set[ir.Tensor],
            set[ir.Tensor],
        ]
        | None
    ) = None
    for prefix, suffix, allow_transposed_boundaries in candidates:
      collected = _collect_slice_concat_hoist_region(
          y,
          transpose_op,
          prefix,
          allow_transposed_boundaries=allow_transposed_boundaries,
      )
      if collected is not None:
        matched = (prefix, suffix, *collected)
        break
    if matched is None:
      continue

    prefix, suffix, root_x, region_ops, internal_tensors, free_boundaries = (
        matched
    )

    root_key = (root_x, prefix)
    root_perm = root_cache.get(root_key)
    if root_perm is None:
      root_shape = ir_utils.shape(root_x)
      root_target_shape = tuple(root_shape[d] for d in prefix)
      if root_x.is_constant:
        root_perm = ir_utils.add_constant(
            subgraph,
            np.ascontiguousarray(
                np.transpose(ir_utils.constant_array(root_x), prefix)
            ),
            name=ir_utils.derived_name(root_x, "hoist_transpose"),
            element_type=root_x.element_type,
        )
      elif ir_utils.preserves_linear_order(root_shape, prefix):
        if root_target_shape == root_shape:
          root_perm = root_x
        else:
          shape_const = ir_utils.add_constant(
              subgraph,
              np.array(root_target_shape, dtype=np.int32),
              name=ir_utils.derived_name(root_x, "hoist_shape"),
          )
          root_perm = ir_utils.add_tensor_like(
              root_x,
              suffix="hoist_reshape",
              shape=root_target_shape,
              quantization=None,
          )
          ir_utils.insert_op(
              OpCode.RESHAPE,
              [root_x, shape_const],
              [root_perm],
              builtin_options=_reshape_options(root_target_shape),
          )
      else:
        perm_const = ir_utils.add_constant(
            subgraph,
            np.array(prefix, dtype=np.int32),
            name=ir_utils.derived_name(root_x, "hoist_perm"),
        )
        root_perm = ir_utils.add_tensor_like(
            root_x,
            suffix="hoist_transpose",
            shape=root_target_shape,
            quantization=None,
        )
        ir_utils.insert_op(OpCode.TRANSPOSE, [root_x, perm_const], [root_perm])
      root_cache[root_key] = root_perm

    boundary_map: dict[ir.Tensor, ir.Tensor] = {root_x: root_perm}
    for b in sorted(free_boundaries, key=lambda t: t.index):
      b_shape = ir_utils.shape(b)
      if not b_shape:
        boundary_map[b] = b
        continue
      padded = (1,) * (rank - len(b_shape)) + b_shape
      target_shape = tuple(padded[d] for d in prefix)
      if target_shape == b_shape and ir_utils.preserves_linear_order(
          padded, prefix
      ):
        boundary_map[b] = b
        continue
      b_key = (b, prefix)
      b_mapped = boundary_cache.get(b_key)
      if b_mapped is None:
        if b.is_constant:
          b_mapped = ir_utils.add_constant(
              subgraph,
              np.ascontiguousarray(
                  np.transpose(
                      ir_utils.constant_array(b).reshape(padded), prefix
                  )
              ),
              name=ir_utils.derived_name(b, "hoist_transpose"),
              element_type=b.element_type,
          )
        elif ir_utils.preserves_linear_order(padded, prefix):
          shape_const = ir_utils.add_constant(
              subgraph,
              np.array(target_shape, dtype=np.int32),
              name=ir_utils.derived_name(b, "hoist_shape"),
          )
          b_mapped = ir_utils.add_tensor_like(
              b,
              suffix="hoist_reshape",
              shape=target_shape,
              quantization=None,
          )
          ir_utils.insert_op(
              OpCode.RESHAPE,
              [b, shape_const],
              [b_mapped],
              builtin_options=_reshape_options(target_shape),
          )
        else:
          b_padded = b
          if b_shape != padded:
            pad_const = ir_utils.add_constant(
                subgraph,
                np.array(padded, dtype=np.int32),
                name=ir_utils.derived_name(b, "hoist_pad_shape"),
            )
            b_padded = ir_utils.add_tensor_like(
                b,
                suffix="hoist_pad",
                shape=padded,
                quantization=None,
            )
            ir_utils.insert_op(
                OpCode.RESHAPE,
                [b, pad_const],
                [b_padded],
                builtin_options=_reshape_options(padded),
            )
          perm_const = ir_utils.add_constant(
              subgraph,
              np.array(prefix, dtype=np.int32),
              name=ir_utils.derived_name(b, "hoist_perm"),
          )
          b_mapped = ir_utils.add_tensor_like(
              b,
              suffix="hoist_transpose",
              shape=target_shape,
              quantization=None,
          )
          ir_utils.insert_op(
              OpCode.TRANSPOSE,
              [b_padded, perm_const],
              [b_mapped],
          )
        boundary_cache[b_key] = b_mapped
      boundary_map[b] = b_mapped

    for t in sorted(internal_tensors, key=lambda tensor: tensor.index):
      old_shape = ir_utils.shape(t)
      t.set_shape(tuple(old_shape[d] for d in prefix))

    for op in sorted(region_ops, key=lambda o: o.index):
      if op.code == OpCode.SLICE:
        mapped_src = boundary_map.get(op.inputs[0])
        if mapped_src is not None and mapped_src != op.inputs[0]:
          op.set_input(0, mapped_src)
        begin_arr = ir_utils.constant_array(op.inputs[1]).reshape(-1)
        new_begin = begin_arr[list(prefix)]
        if not np.array_equal(new_begin, begin_arr):
          ir_utils.replace_constant_input(
              op, 1, new_begin, suffix="hoist_begin"
          )
        size_arr = ir_utils.constant_array(op.inputs[2]).reshape(-1)
        new_size = size_arr[list(prefix)]
        if not np.array_equal(new_size, size_arr):
          ir_utils.replace_constant_input(op, 2, new_size, suffix="hoist_size")
      elif op.code == OpCode.CONCATENATION:
        for idx, inp in enumerate(op.inputs):
          mapped = boundary_map.get(inp)
          if mapped is not None and mapped != inp:
            op.set_input(idx, mapped)
        old_axis = _concat_axis(op, rank)
        assert old_axis is not None
        opts = schema_fb.ConcatenationOptionsT()
        opts.axis = prefix.index(old_axis)
        opts.fusedActivationFunction = int(
            getattr(op.builtin_options, "fusedActivationFunction", 0)
        )
        op.set_builtin_options(opts)
      else:
        for idx, inp in enumerate(op.inputs):
          mapped = boundary_map.get(inp)
          if mapped is not None and mapped != inp:
            op.set_input(idx, mapped)

    if suffix == identity:
      subgraph.remove_op(transpose_op)
      y_producer.set_output(0, t_out)
    else:
      ir_utils.replace_constant_input(
          transpose_op,
          1,
          np.array(suffix, dtype=np.int32),
          suffix="hoist_suffix",
      )
    rewritten = True

  return rewritten


# ------------------------------------------------------------------------- P7

_MATMUL_OPS = frozenset({OpCode.FULLY_CONNECTED, OpCode.BATCH_MATMUL})
_MATMUL_PASSTHROUGH_OPS = frozenset(
    {OpCode.DEQUANTIZE, OpCode.QUANTIZE, OpCode.CAST}
)


def _produced_by_matmul(tensor: ir.Tensor, max_hops: int = 4) -> bool:
  """Whether `tensor` is produced by a matmul across Q/DQ, cast, or 1-D bias."""
  cur = tensor
  for _ in range(max_hops):
    op = cur.defining_op
    if op is None:
      return False
    if op.code in _MATMUL_OPS:
      return True
    if op.code in _MATMUL_PASSTHROUGH_OPS and len(op.inputs) == 1:
      cur = op.inputs[0]
      continue
    if (
        op.code == OpCode.ADD
        and len(op.inputs) == 2
        and _no_fused_activation(op)
    ):
      lhs, rhs = op.inputs
      if rhs.is_constant and _is_static(rhs) and len(ir_utils.shape(rhs)) <= 1:
        cur = lhs
        continue
      if lhs.is_constant and _is_static(lhs) and len(ir_utils.shape(lhs)) <= 1:
        cur = rhs
        continue
    return False
  return False


def _consumed_by_matmul(tensor: ir.Tensor, depth: int = 0) -> bool:
  """Whether `tensor` feeds a matmul directly or across Q/DQ or cast ops."""
  if depth >= 4:
    return False
  for user_op, pos in tensor.users:
    if user_op.code in _MATMUL_OPS and pos == 0:
      return True
    if (
        user_op.code in _MATMUL_PASSTHROUGH_OPS
        and pos == 0
        and len(user_op.outputs) == 1
        and _consumed_by_matmul(user_op.outputs[0], depth + 1)
    ):
      return True
  return False


_TO_NCHW_PERM = (0, 3, 1, 2)
_FROM_NCHW_PERM = (0, 2, 3, 1)


def _try_promote_rank3_gelu_chain(
    subgraph: ir.Subgraph, gelu_op: ir.Op
) -> bool:
  """Promotes a single rank-3 `[B, S, C]` `GELU -> [MUL]` block to NCHW."""
  if len(gelu_op.inputs) != 1 or len(gelu_op.outputs) != 1:
    return False
  x = gelu_op.inputs[0]
  g_out = gelu_op.outputs[0]
  if (
      x.is_constant
      or not _is_static(x)
      or not _is_static(g_out)
      or x.quantization is not None
      or g_out.quantization is not None
      or x.element_type not in ir_utils.FLOAT_TYPES
      or g_out.element_type != x.element_type
  ):
    return False
  shape = ir_utils.shape(x)
  if len(shape) != 3 or ir_utils.shape(g_out) != shape:
    return False
  b, s, c = shape
  if b <= 0 or s <= 1 or c <= 1:
    return False

  mul_op: ir.Op | None = None
  mul_pos = 0
  other: ir.Tensor | None = None
  tail_out = g_out
  if len(g_out.users) == 1 and not g_out.is_subgraph_output:
    user_op, user_pos = g_out.users[0]
    if (
        user_op.code == OpCode.MUL
        and len(user_op.inputs) == 2
        and len(user_op.outputs) == 1
        and _is_single_internal_use(g_out, user_op, user_pos)
    ):
      cand_other = user_op.inputs[1 - user_pos]
      cand_out = user_op.outputs[0]
      if (
          _is_static(cand_other)
          and _is_static(cand_out)
          and cand_other.quantization is None
          and cand_out.quantization is None
          and cand_other.element_type == x.element_type
          and cand_out.element_type == x.element_type
          and ir_utils.shape(cand_other) == shape
          and ir_utils.shape(cand_out) == shape
      ):
        mul_op = user_op
        mul_pos = user_pos
        other = cand_other
        tail_out = cand_out

  if not (
      _produced_by_matmul(x)
      or (other is not None and _produced_by_matmul(other))
      or _consumed_by_matmul(tail_out)
  ):
    return False

  gelu_opts = gelu_op.builtin_options
  mul_opts = mul_op.builtin_options if mul_op is not None else None
  if mul_op is not None:
    subgraph.remove_op(gelu_op)
    cursor = mul_op.index
    subgraph.remove_op(mul_op)
  else:
    cursor = gelu_op.index
    subgraph.remove_op(gelu_op)
  _emit = _OpEmitter(subgraph, cursor)

  nhwc_shape = (b, 1, s, c)
  nchw_shape = (b, c, 1, s)
  nhwc_shape_const = ir_utils.add_constant(
      subgraph,
      np.array(nhwc_shape, dtype=np.int32),
      name=ir_utils.derived_name(tail_out, "nchw_pad_shape"),
  )
  to_nchw_const = ir_utils.add_constant(
      subgraph,
      np.array(_TO_NCHW_PERM, dtype=np.int32),
      name=ir_utils.derived_name(tail_out, "to_nchw_perm"),
  )
  from_nchw_const = ir_utils.add_constant(
      subgraph,
      np.array(_FROM_NCHW_PERM, dtype=np.int32),
      name=ir_utils.derived_name(tail_out, "from_nchw_perm"),
  )
  out_shape_const = ir_utils.add_constant(
      subgraph,
      np.array(shape, dtype=np.int32),
      name=ir_utils.derived_name(tail_out, "rank3_shape"),
  )

  def _to_nchw(src: ir.Tensor, tag: str) -> ir.Tensor:
    if src.is_constant:
      arr = np.ascontiguousarray(
          np.transpose(
              ir_utils.constant_array(src).reshape(nhwc_shape), _TO_NCHW_PERM
          )
      )
      return ir_utils.add_constant(
          subgraph,
          arr,
          name=ir_utils.derived_name(src, f"{tag}_nchw"),
          element_type=src.element_type,
      )
    padded = ir_utils.add_tensor_like(
        src, suffix=f"{tag}_rank4", shape=nhwc_shape, quantization=None
    )
    _emit(
        OpCode.RESHAPE,
        [src, nhwc_shape_const],
        [padded],
        _reshape_options(nhwc_shape),
    )
    transposed = ir_utils.add_tensor_like(
        src, suffix=f"{tag}_nchw", shape=nchw_shape, quantization=None
    )
    _emit(OpCode.TRANSPOSE, [padded, to_nchw_const], [transposed])
    return transposed

  x_nchw = _to_nchw(x, "gelu_in")
  g_nchw = ir_utils.add_tensor_like(
      g_out, suffix="gelu_nchw", shape=nchw_shape, quantization=None
  )
  _emit(OpCode.GELU, [x_nchw], [g_nchw], gelu_opts)

  if mul_op is not None:
    assert other is not None
    other_nchw = x_nchw if other == x else _to_nchw(other, "geglu_up")
    m_nchw = ir_utils.add_tensor_like(
        tail_out, suffix="geglu_nchw", shape=nchw_shape, quantization=None
    )
    mul_inputs = [g_nchw, other_nchw] if mul_pos == 0 else [other_nchw, g_nchw]
    _emit(OpCode.MUL, mul_inputs, [m_nchw], mul_opts)
    result_nchw = m_nchw
  else:
    result_nchw = g_nchw

  result_nhwc = ir_utils.add_tensor_like(
      tail_out, suffix="rank4_out", shape=nhwc_shape, quantization=None
  )
  _emit(OpCode.TRANSPOSE, [result_nchw, from_nchw_const], [result_nhwc])
  _emit(
      OpCode.RESHAPE,
      [result_nhwc, out_shape_const],
      [tail_out],
      _reshape_options(shape),
  )
  return True


def _promote_rank3_gelu_chains(
    subgraph: ir.Subgraph, options: options_lib.CompilerOptions
) -> bool:
  """Promotes rank-3 `[B, S, C]` `GELU -> [MUL]` MLP blocks to NCHW (`P7`)."""
  if (
      options.activation_layout != options_lib.LayoutPolicy.NCHW
      or options.layout_planner == options_lib.LayoutPlanner.GREEDY
  ):
    return False

  rewritten = False
  for gelu_op in [op for op in subgraph.ops if op.code == OpCode.GELU]:
    if _try_promote_rank3_gelu_chain(subgraph, gelu_op):
      rewritten = True
  return rewritten


# ------------------------------------------------------------------------- P8

_RMS_NORM_COMPOSITE_NAME = "odml.rms_norm"
_RMS_NORM_REGISTRY_KEY = (
    f"{registry_lib.COMPOSITE_PREFIX}{_RMS_NORM_COMPOSITE_NAME}"
)


def _rms_norm_options(
    eps: float, decomp_index: int
) -> schema_fb.StableHLOCompositeOptionsT:
  """Builds `StableHLOCompositeOptionsT` for `odml.rms_norm`."""
  options = schema_fb.StableHLOCompositeOptionsT()
  options.name = _RMS_NORM_COMPOSITE_NAME.encode("utf-8")
  options.decompositionSubgraphIndex = decomp_index
  options.version = 1
  encoded = bytes(flexbuffers.Dumps({"epsilon": float(eps)}))
  options.compositeAttributes = np.frombuffer(encoded, dtype=np.uint8)
  options.compositeAttributesFormat = schema_fb.CustomOptionsFormat.FLEXBUFFERS
  return options


def _add_rms_norm_decomposition(
    model: ir.Model,
    x_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    element_type: ElementType,
    eps: float,
) -> ir.Subgraph:
  """Appends a `STABLEHLO_COMPOSITE` decomposition subgraph for shape inference."""
  decomp = model.add_subgraph(
      f"{_RMS_NORM_COMPOSITE_NAME}_{len(model.subgraphs)}"
  )
  var_shape = (*x_shape[:-1], 1)
  dx = decomp.add_tensor(shape=x_shape, element_type=element_type, name="x")
  dscale = decomp.add_tensor(
      shape=scale_shape, element_type=element_type, name="scale"
  )
  sq = decomp.add_tensor(shape=x_shape, element_type=element_type, name="sq")
  var = decomp.add_tensor(
      shape=var_shape, element_type=element_type, name="var"
  )
  var_eps = decomp.add_tensor(
      shape=var_shape, element_type=element_type, name="var_eps"
  )
  inv = decomp.add_tensor(
      shape=var_shape, element_type=element_type, name="inv"
  )
  normed = decomp.add_tensor(
      shape=x_shape, element_type=element_type, name="normed"
  )
  dy = decomp.add_tensor(shape=x_shape, element_type=element_type, name="y")
  decomp.set_inputs([dx, dscale])
  decomp.set_outputs([dy])

  axis_const = ir_utils.add_constant(
      decomp, np.array([-1], dtype=np.int32), name="axis"
  )
  np_dtype = dtypes.numpy_dtype(element_type)
  eps_const = ir_utils.add_constant(
      decomp,
      np.array(eps, dtype=np_dtype),
      name="eps",
      element_type=element_type,
  )
  reducer = schema_fb.ReducerOptionsT()
  reducer.keepDims = True
  decomp.add_op(
      OpCode.MUL, [dx, dx], [sq], builtin_options=schema_fb.MulOptionsT()
  )
  decomp.add_op(OpCode.MEAN, [sq, axis_const], [var], builtin_options=reducer)
  decomp.add_op(
      OpCode.ADD,
      [var, eps_const],
      [var_eps],
      builtin_options=schema_fb.AddOptionsT(),
  )
  decomp.add_op(OpCode.RSQRT, [var_eps], [inv])
  decomp.add_op(
      OpCode.MUL, [dx, inv], [normed], builtin_options=schema_fb.MulOptionsT()
  )
  decomp.add_op(
      OpCode.MUL,
      [normed, dscale],
      [dy],
      builtin_options=schema_fb.MulOptionsT(),
  )
  return decomp


def _peel_trailing_unit_reshape(
    tensor: ir.Tensor,
    consumer: ir.Op,
    consumer_pos: int,
    reduced_shape: tuple[int, ...],
    element_type: ir.ElementType,
) -> tuple[ir.Tensor, ir.Op, int, ir.Op | None]:
  """Peels a single-use `RESHAPE(reduced_shape -> (*reduced_shape, 1))`."""
  cand = tensor.defining_op
  if cand is None or cand.code != OpCode.RESHAPE:
    return tensor, consumer, consumer_pos, None
  if (
      not _is_single_internal_use(tensor, consumer, consumer_pos)
      or not _is_static(tensor)
      or tensor.quantization is not None
      or tensor.element_type != element_type
      or ir_utils.shape(tensor) != (*reduced_shape, 1)
      or not cand.inputs
      or len(cand.outputs) != 1
      or not _no_fused_activation(cand)
  ):
    return tensor, consumer, consumer_pos, None
  pre = cand.inputs[0]
  if (
      not _is_static(pre)
      or pre.quantization is not None
      or pre.element_type != element_type
      or ir_utils.shape(pre) != reduced_shape
  ):
    return tensor, consumer, consumer_pos, None
  return pre, cand, 0, cand


def _match_rms_norm_variance_op(
    var: ir.Tensor,
    var_consumer: ir.Op,
    var_pos: int,
    stat_shape: tuple[int, ...],
    reduced_shape: tuple[int, ...],
    last_dim: int,
    allow_inner_reshape: bool,
    element_type: ir.ElementType,
) -> tuple[ir.Op, ir.Op | None, ir.Op | None] | None:
  """Matches `MEAN(sq, -1)` or `SUM(sq, -1) -> [RESHAPE] -> MUL(1/D) | DIV(D)`.

  Args:
    var: Variance tensor feeding `var_consumer` at `var_pos`.
    var_consumer: Consumer of `var` (`ADD` or a trailing-unit `RESHAPE`).
    var_pos: Input position of `var` in `var_consumer`.
    stat_shape: Expected shape of `var`.
    reduced_shape: Rank-reduced shape `x_shape[:-1]` when `keepDims=False`.
    last_dim: Size of the reduced trailing dimension `D`.
    allow_inner_reshape: Whether a trailing-unit `RESHAPE` has not yet been
      matched downstream and may appear right after `SUM`.
    element_type: Expected floating element type.

  Returns:
    `(reduce_op, scale_div_op, post_sum_reshape_op)` on match, or `None`.
  """
  defining = var.defining_op
  if (
      defining is None
      or not _is_single_internal_use(var, var_consumer, var_pos)
      or not _is_static(var)
      or var.quantization is not None
      or var.element_type != element_type
      or ir_utils.shape(var) != stat_shape
  ):
    return None

  post_sum_reshape_op: ir.Op | None = None
  if defining.code == OpCode.MEAN:
    reduce_op = defining
    scale_div_op = None
  elif defining.code in (OpCode.MUL, OpCode.DIV):
    scale_div_op = defining
    if (
        len(scale_div_op.inputs) != 2
        or len(scale_div_op.outputs) != 1
        or not _no_fused_activation(scale_div_op)
    ):
      return None
    if scale_div_op.code == OpCode.MUL:
      if (
          scale_div_op.inputs[1].is_constant
          and not scale_div_op.inputs[0].is_constant
      ):
        sum_in, factor_t, sum_pos = (
            scale_div_op.inputs[0],
            scale_div_op.inputs[1],
            0,
        )
      elif (
          scale_div_op.inputs[0].is_constant
          and not scale_div_op.inputs[1].is_constant
      ):
        sum_in, factor_t, sum_pos = (
            scale_div_op.inputs[1],
            scale_div_op.inputs[0],
            1,
        )
      else:
        return None
      if not ir_utils.is_scalar_float_close(factor_t, 1.0 / last_dim):
        return None
    else:
      sum_in, factor_t, sum_pos = (
          scale_div_op.inputs[0],
          scale_div_op.inputs[1],
          0,
      )
      if sum_in.is_constant or not ir_utils.is_scalar_float_close(
          factor_t, float(last_dim)
      ):
        return None

    sum_out, sum_consumer, sum_consumer_pos = sum_in, scale_div_op, sum_pos
    expected_sum_shape = stat_shape
    if allow_inner_reshape:
      sum_out, sum_consumer, sum_consumer_pos, post_sum_reshape_op = (
          _peel_trailing_unit_reshape(
              sum_in, scale_div_op, sum_pos, reduced_shape, element_type
          )
      )
      if post_sum_reshape_op is not None:
        expected_sum_shape = reduced_shape

    reduce_op = sum_out.defining_op
    if (
        reduce_op is None
        or not _is_single_internal_use(sum_out, sum_consumer, sum_consumer_pos)
        or reduce_op.code != OpCode.SUM
        or not _is_static(sum_out)
        or sum_out.quantization is not None
        or sum_out.element_type != element_type
        or ir_utils.shape(sum_out) != expected_sum_shape
    ):
      return None
  else:
    return None

  expected_keep_dims = allow_inner_reshape and post_sum_reshape_op is None
  if (
      len(reduce_op.inputs) != 2
      or len(reduce_op.outputs) != 1
      or not _no_fused_activation(reduce_op)
      or bool(getattr(reduce_op.builtin_options, "keepDims", False))
      != expected_keep_dims
  ):
    return None
  return reduce_op, scale_div_op, post_sum_reshape_op


def _try_rewrite_rms_norm(
    model: ir.Model, subgraph: ir.Subgraph, op: ir.Op
) -> bool:
  """Folds unfused last-axis `RMSNorm` anchored at `RSQRT` `op` (`P8`)."""
  if (
      op.code != OpCode.RSQRT
      or len(op.inputs) != 1
      or len(op.outputs) != 1
      or not _no_fused_activation(op)
  ):
    return False
  var_eps = op.inputs[0]
  inv = op.outputs[0]
  if (
      not _is_static(var_eps)
      or not _is_static(inv)
      or inv.quantization is not None
      or inv.element_type not in _FLOAT_TABLE_TYPES
      or inv.is_subgraph_output
      or len(inv.users) != 1
  ):
    return False

  post_rsqrt_reshape: ir.Op | None = None
  inv_for_mul = inv
  user_op, user_pos = inv.users[0]
  if user_op.code == OpCode.RESHAPE:
    if (
        not _is_single_internal_use(inv, user_op, user_pos)
        or user_pos != 0
        or len(user_op.outputs) != 1
        or not _no_fused_activation(user_op)
    ):
      return False
    reshaped_inv = user_op.outputs[0]
    if (
        not _is_static(reshaped_inv)
        or reshaped_inv.quantization is not None
        or reshaped_inv.element_type != inv.element_type
        or reshaped_inv.is_subgraph_output
        or len(reshaped_inv.users) != 1
    ):
      return False
    post_rsqrt_reshape = user_op
    inv_for_mul = reshaped_inv
    norm_mul_op, inv_pos = reshaped_inv.users[0]
  else:
    norm_mul_op, inv_pos = user_op, user_pos

  if (
      not _is_single_internal_use(inv_for_mul, norm_mul_op, inv_pos)
      or norm_mul_op.code != OpCode.MUL
      or len(norm_mul_op.inputs) != 2
      or len(norm_mul_op.outputs) != 1
      or not _no_fused_activation(norm_mul_op)
  ):
    return False
  x = norm_mul_op.inputs[1 - inv_pos]
  norm_out = norm_mul_op.outputs[0]
  if (
      not _is_static(x)
      or not _is_static(norm_out)
      or x.quantization is not None
      or norm_out.quantization is not None
      or x.element_type not in _FLOAT_TABLE_TYPES
      or norm_out.element_type != x.element_type
  ):
    return False
  x_shape = ir_utils.shape(x)
  if (
      not x_shape
      or any(dim <= 0 for dim in x_shape)
      or ir_utils.shape(norm_out) != x_shape
  ):
    return False

  var_shape = (*x_shape[:-1], 1)
  reduced_shape = x_shape[:-1]
  if ir_utils.shape(inv_for_mul) != var_shape:
    return False
  rsqrt_shape = reduced_shape if post_rsqrt_reshape is not None else var_shape
  if (
      ir_utils.shape(var_eps) != rsqrt_shape
      or ir_utils.shape(inv) != rsqrt_shape
  ):
    return False

  post_add_reshape: ir.Op | None = None
  add_out, add_consumer, add_consumer_pos = var_eps, op, 0
  if post_rsqrt_reshape is None:
    add_out, add_consumer, add_consumer_pos, post_add_reshape = (
        _peel_trailing_unit_reshape(
            var_eps, op, 0, reduced_shape, x.element_type
        )
    )

  has_reshape_after_add = (
      post_rsqrt_reshape is not None or post_add_reshape is not None
  )
  add_shape = reduced_shape if has_reshape_after_add else var_shape

  add_op = add_out.defining_op
  if (
      add_op is None
      or not _is_single_internal_use(add_out, add_consumer, add_consumer_pos)
      or add_op.code != OpCode.ADD
      or len(add_op.inputs) != 2
      or len(add_op.outputs) != 1
      or not _no_fused_activation(add_op)
      or ir_utils.shape(add_out) != add_shape
  ):
    return False
  if add_op.inputs[1].is_constant and not add_op.inputs[0].is_constant:
    var_in, eps_tensor, var_in_pos = add_op.inputs[0], add_op.inputs[1], 0
  elif add_op.inputs[0].is_constant and not add_op.inputs[1].is_constant:
    var_in, eps_tensor, var_in_pos = add_op.inputs[1], add_op.inputs[0], 1
  else:
    return False
  if eps_tensor.element_type not in _FLOAT_TABLE_TYPES:
    return False
  eps_arr = ir_utils.constant_array(eps_tensor)
  if eps_arr.size != 1:
    return False
  eps = float(eps_arr.reshape(-1)[0])
  if not math.isfinite(eps) or eps <= 0.0:
    return False

  post_scale_reshape: ir.Op | None = None
  var, var_consumer, var_pos = var_in, add_op, var_in_pos
  if not has_reshape_after_add:
    var, var_consumer, var_pos, post_scale_reshape = (
        _peel_trailing_unit_reshape(
            var_in, add_op, var_in_pos, reduced_shape, x.element_type
        )
    )
  has_reshape = has_reshape_after_add or post_scale_reshape is not None
  stat_shape = reduced_shape if has_reshape else var_shape

  matched_var = _match_rms_norm_variance_op(
      var,
      var_consumer,
      var_pos,
      stat_shape,
      reduced_shape,
      x_shape[-1],
      not has_reshape,
      x.element_type,
  )
  if matched_var is None:
    return False
  reduce_op, scale_div_op, post_sum_reshape = matched_var

  sq, axes_tensor = reduce_op.inputs
  if (
      not axes_tensor.is_constant
      or axes_tensor.element_type not in ir_utils.INTEGER_TYPES
  ):
    return False
  axes = [int(a) for a in ir_utils.constant_array(axes_tensor).reshape(-1)]
  if len(axes) != 1 or axes[0] not in (-1, len(x_shape) - 1):
    return False

  sq_op = sq.defining_op
  if (
      sq_op is None
      or not _is_single_internal_use(sq, reduce_op, 0)
      or len(sq_op.inputs) != 2
      or len(sq_op.outputs) != 1
      or not _no_fused_activation(sq_op)
      or not _is_static(sq)
      or sq.quantization is not None
      or sq.element_type != x.element_type
      or ir_utils.shape(sq) != x_shape
  ):
    return False
  is_mul_sq = (
      sq_op.code == OpCode.MUL and sq_op.inputs[0] == x and sq_op.inputs[1] == x
  )
  is_pow_sq = (
      sq_op.code == OpCode.POW
      and sq_op.inputs[0] == x
      and sq_op.inputs[1].is_constant
      and sq_op.inputs[1].element_type in ir_utils.FLOAT_TYPES
      and bool(np.all(ir_utils.constant_array(sq_op.inputs[1]) == 2))
  )
  if not (is_mul_sq or is_pow_sq):
    return False

  chain = [
      candidate
      for candidate in (
          sq_op,
          reduce_op,
          post_sum_reshape,
          scale_div_op,
          post_scale_reshape,
          add_op,
          post_add_reshape,
          op,
          post_rsqrt_reshape,
          norm_mul_op,
      )
      if candidate is not None
  ]
  if not all(prev.index < nxt.index for prev, nxt in zip(chain, chain[1:])):
    return False

  scale_mul_op, scale_tensor, final_out = _match_optional_trailing_scale(
      norm_out, norm_mul_op, x_shape, x.element_type
  )
  scale_tensor = _prepare_rms_scale(
      subgraph, scale_tensor, final_out, x_shape[-1], x.element_type
  )

  if scale_mul_op is not None:
    for dead in chain:
      subgraph.remove_op(dead)
    cursor = scale_mul_op.index
    subgraph.remove_op(scale_mul_op)
  else:
    for dead in chain[:-1]:
      subgraph.remove_op(dead)
    cursor = norm_mul_op.index
    subgraph.remove_op(norm_mul_op)

  _emit_rms_norm_composite(
      model, subgraph, x, scale_tensor, final_out, eps, cursor
  )
  return True


def _is_plain_float(
    tensor: ir.Tensor,
    element_type: ElementType | None = None,
    shape: tuple[int, ...] | None = None,
) -> bool:
  """Whether `tensor` is a static, unquantized float matching dtype/shape.

  Args:
    tensor: Tensor to inspect.
    element_type: Required float element type, or `None` to allow any supported
      type in `_FLOAT_TABLE_TYPES`.
    shape: Required tensor shape, or `None` to skip the shape check.

  Returns:
    `True` if `tensor` satisfies the static, unquantized, dtype, and shape
    checks.
  """
  if not _is_static(tensor) or tensor.quantization is not None:
    return False
  if element_type is None:
    if tensor.element_type not in _FLOAT_TABLE_TYPES:
      return False
  elif tensor.element_type != element_type:
    return False
  return shape is None or ir_utils.shape(tensor) == shape


def _is_plain_op(
    op: ir.Op | None, code: OpCode, num_inputs: Sequence[int]
) -> TypeGuard[ir.Op]:
  """Whether `op` is a one-output `code` op without fused activation."""
  return (
      op is not None
      and op.code == code
      and len(op.inputs) in num_inputs
      and len(op.outputs) == 1
      and _no_fused_activation(op)
  )


def _is_valid_norm_scale(
    scale: ir.Tensor,
    x_shape: tuple[int, ...],
    element_type: ElementType,
) -> bool:
  """Whether `scale` is a valid last-axis `odml.rms_norm` scale tensor."""
  if not _is_plain_float(scale, element_type):
    return False
  s_shape = ir_utils.shape(scale)
  return (
      1 <= len(s_shape) <= len(x_shape)
      and s_shape[-1] == x_shape[-1]
      and all(dim == 1 for dim in s_shape[:-1])
  )


def _match_optional_trailing_scale(
    norm_out: ir.Tensor,
    norm_op: ir.Op,
    x_shape: tuple[int, ...],
    element_type: ElementType,
) -> tuple[ir.Op | None, ir.Tensor | None, ir.Tensor]:
  """Matches an optional trailing `MUL(norm_out, gamma)` scale operator.

  Args:
    norm_out: Output tensor of the normalization operator.
    norm_op: Normalization operator producing `norm_out`.
    x_shape: Expected shape of the normalized tensor.
    element_type: Expected floating-point element type.

  Returns:
    `(scale_mul, scale_tensor, final_out)` if a valid trailing scale `MUL`
    consumes `norm_out`, or `(None, None, norm_out)` when no trailing scale is
    present.
  """
  if len(norm_out.users) == 1 and not norm_out.is_subgraph_output:
    cand_op, cand_pos = norm_out.users[0]
    if (
        _is_plain_op(cand_op, OpCode.MUL, (2,))
        and _is_single_internal_use(norm_out, cand_op, cand_pos)
        and cand_op.index > norm_op.index
    ):
      cand_scale = cand_op.inputs[1 - cand_pos]
      cand_out = cand_op.outputs[0]
      if _is_valid_norm_scale(
          cand_scale, x_shape, element_type
      ) and _is_plain_float(cand_out, element_type, x_shape):
        return cand_op, cand_scale, cand_out
  return None, None, norm_out


def _prepare_rms_scale(
    subgraph: ir.Subgraph,
    scale_tensor: ir.Tensor | None,
    final_out: ir.Tensor,
    channels: int,
    element_type: ElementType,
) -> ir.Tensor:
  """Returns a 1D (or valid broadcastable dynamic) scale for `odml.rms_norm`.

  Args:
    subgraph: Subgraph in which any new constant scale tensor is created.
    scale_tensor: Matched scale tensor, or `None` to synthesize a constant ones
      tensor of shape `(channels,)`.
    final_out: Output tensor used to derive names for synthesized constants.
    channels: Size of the normalized last dimension.
    element_type: Floating-point element type of the scale tensor.

  Returns:
    Scale tensor suitable for `odml.rms_norm`.
  """
  if scale_tensor is None:
    np_dtype = dtypes.numpy_dtype(element_type)
    return ir_utils.add_constant(
        subgraph,
        np.ones((channels,), dtype=np_dtype),
        name=ir_utils.derived_name(final_out, "rms_norm_ones"),
        element_type=element_type,
    )
  if scale_tensor.is_constant and ir_utils.shape(scale_tensor) != (channels,):
    return ir_utils.add_constant(
        subgraph,
        ir_utils.constant_array(scale_tensor).reshape((channels,)),
        name=ir_utils.derived_name(scale_tensor, "rms_scale_1d"),
        element_type=element_type,
    )
  return scale_tensor


def _emit_rms_norm_composite(
    model: ir.Model,
    subgraph: ir.Subgraph,
    x: ir.Tensor,
    scale_tensor: ir.Tensor,
    final_out: ir.Tensor,
    eps: float,
    cursor: int,
) -> None:
  """Appends decomposition subgraph and inserts `odml.rms_norm` at `cursor`."""
  decomp = _add_rms_norm_decomposition(
      model,
      ir_utils.shape(x),
      ir_utils.shape(scale_tensor),
      x.element_type,
      eps,
  )
  subgraph.add_op(
      OpCode.STABLEHLO_COMPOSITE,
      [x, scale_tensor],
      [final_out],
      index=cursor,
      builtin_options=_rms_norm_options(eps, decomp.index),
  )


def _reduces_last_axis(
    x_shape: tuple[int, ...],
    mean_op: ir.Op,
    element_type: ElementType,
) -> bool:
  """Whether `mean_op` reduces `x_shape` over its last axis plus singletons."""
  if not _is_plain_op(mean_op, OpCode.MEAN, (2,)):
    return False
  out = mean_op.outputs[0]
  axes_tensor = mean_op.inputs[1]
  if (
      not _is_plain_float(out, element_type)
      or not axes_tensor.is_constant
      or axes_tensor.element_type not in _INT_INDEX_TYPES
  ):
    return False
  rank = len(x_shape)
  raw_axes = [int(a) for a in ir_utils.constant_array(axes_tensor).reshape(-1)]
  norm_axes: list[int] = []
  for a in raw_axes:
    norm = a if a >= 0 else a + rank
    if norm < 0 or norm >= rank or norm in norm_axes:
      return False
    norm_axes.append(norm)
  if (rank - 1) not in norm_axes:
    return False
  if any(x_shape[a] != 1 for a in norm_axes if a != rank - 1):
    return False
  keep_dims = bool(getattr(mean_op.builtin_options, "keepDims", False))
  if keep_dims:
    expected = (*x_shape[:-1], 1)
  else:
    reduced = set(norm_axes)
    expected = tuple(dim for i, dim in enumerate(x_shape) if i not in reduced)
  return ir_utils.shape(out) == expected


def _is_reshape_to(
    op: ir.Op | None,
    target_shape: tuple[int, ...],
    element_type: ElementType,
) -> TypeGuard[ir.Op]:
  """Whether `op` reshapes to `target_shape` with `element_type`."""
  return _is_plain_op(op, OpCode.RESHAPE, (1, 2)) and _is_plain_float(
      op.outputs[0], element_type, target_shape
  )


def _extract_mean_variance_chain(
    rsqrt_op: ir.Op,
) -> tuple[ir.Tensor, float, ir.Op, ir.Op] | None:
  """Matches `MEAN(sq, axes) -> ADD(., eps) -> RSQRT` anchored at `rsqrt_op`.

  Args:
    rsqrt_op: Candidate `RSQRT` operator at the end of the variance chain.

  Returns:
    `(sq, eps, var_mean_op, add_op)` on match, or `None` if `rsqrt_op` is not
    fed by a valid single-use `MEAN -> ADD(eps)` chain with a finite positive
    scalar `eps`.
  """
  if not _is_plain_op(rsqrt_op, OpCode.RSQRT, (1,)):
    return None
  var_eps = rsqrt_op.inputs[0]
  inv = rsqrt_op.outputs[0]
  if (
      not _is_plain_float(inv)
      or inv.is_subgraph_output
      or not _is_plain_float(var_eps, inv.element_type, ir_utils.shape(inv))
  ):
    return None
  add_op = var_eps.defining_op
  if (
      not _is_plain_op(add_op, OpCode.ADD, (2,))
      or not _is_single_internal_use(var_eps, rsqrt_op, 0)
  ):
    return None
  if add_op.inputs[1].is_constant and not add_op.inputs[0].is_constant:
    var, eps_tensor, var_pos = add_op.inputs[0], add_op.inputs[1], 0
  elif add_op.inputs[0].is_constant and not add_op.inputs[1].is_constant:
    var, eps_tensor, var_pos = add_op.inputs[1], add_op.inputs[0], 1
  else:
    return None
  if eps_tensor.element_type not in _FLOAT_TABLE_TYPES:
    return None
  eps_arr = ir_utils.constant_array(eps_tensor)
  if eps_arr.size != 1:
    return None
  eps = float(eps_arr.reshape(-1)[0])
  if not math.isfinite(eps) or eps <= 0.0:
    return None
  inv_shape = ir_utils.shape(inv)
  var_mean_op = var.defining_op
  if (
      not _is_plain_op(var_mean_op, OpCode.MEAN, (2,))
      or not _is_single_internal_use(var, add_op, var_pos)
      or not _is_plain_float(var, inv.element_type, inv_shape)
      or not (var_mean_op.index < add_op.index < rsqrt_op.index)
  ):
    return None
  sq = var_mean_op.inputs[0]
  if not _is_plain_float(sq, inv.element_type):
    return None
  return sq, eps, var_mean_op, add_op


def _follow_optional_reshape(
    tensor: ir.Tensor,
    target_shape: tuple[int, ...],
    element_type: ElementType,
) -> tuple[ir.Tensor, ir.Op | None] | None:
  """Follows an optional single-use `RESHAPE` to `target_shape`.

  Args:
    tensor: Source tensor to inspect.
    target_shape: Desired shape after optional reshaping.
    element_type: Expected floating-point element type.

  Returns:
    `(tensor, None)` if `tensor` already has `target_shape`, `(reshaped, op)`
    if a single-use `RESHAPE` produces `target_shape`, or `None` if neither
    matches.
  """
  if not _is_plain_float(tensor, element_type):
    return None
  if ir_utils.shape(tensor) == target_shape:
    return tensor, None
  if len(tensor.users) != 1 or tensor.is_subgraph_output:
    return None
  r_op, r_pos = tensor.users[0]
  if (
      r_pos == 0
      and _is_single_internal_use(tensor, r_op, 0)
      and _is_reshape_to(r_op, target_shape, element_type)
  ):
    return r_op.outputs[0], r_op
  return None


def _is_table_float_scalar_const(tensor: ir.Tensor, value: float) -> bool:
  """Whether `tensor` is a supported-dtype 1-element float constant `value`."""
  return (
      tensor.element_type in _FLOAT_TABLE_TYPES
      and _is_scalar_float_const(tensor, value)
  )


def _match_negated_shift(
    tensor: ir.Tensor,
    element_type: ElementType,
) -> tuple[ir.Tensor, ir.Op] | None:
  """Matches single-use `SUB(0, t)`, `NEG(t)`, or `MUL(-1, t)`.

  Args:
    tensor: Input tensor `t` expected to be negated.
    element_type: Expected floating-point element type.

  Returns:
    `(negated_output, neg_op)` on match, or `None` if `tensor` does not feed a
    single-use negation op.
  """
  if len(tensor.users) != 1 or tensor.is_subgraph_output:
    return None
  neg_op, pos = tensor.users[0]
  if (
      not _is_single_internal_use(tensor, neg_op, pos)
      or len(neg_op.outputs) != 1
      or not _no_fused_activation(neg_op)
  ):
    return None
  out = neg_op.outputs[0]
  if not _is_plain_float(out, element_type, ir_utils.shape(tensor)):
    return None
  if neg_op.code == OpCode.NEG and len(neg_op.inputs) == 1:
    return out, neg_op
  if (
      neg_op.code == OpCode.SUB
      and len(neg_op.inputs) == 2
      and pos == 1
      and _is_table_float_scalar_const(neg_op.inputs[0], 0.0)
  ):
    return out, neg_op
  if (
      neg_op.code == OpCode.MUL
      and len(neg_op.inputs) == 2
      and _is_table_float_scalar_const(neg_op.inputs[1 - pos], -1.0)
  ):
    return out, neg_op
  return None


def _match_layer_norm_mean(
    sq_op: ir.Op,
) -> tuple[ir.Tensor, ir.Tensor, ir.Tensor, ir.Op, ir.Op | None] | None:
  """Matches `SQUARED_DIFFERENCE(x, [RESHAPE(]MEAN(x, last_axis)[)])`.

  Args:
    sq_op: Candidate `SQUARED_DIFFERENCE` operator.

  Returns:
    `(x, mean_kd, mean_raw, mean_op, mean_reshape)` on match where
    `mean_reshape` is `None` when `mean_op` already produces `mean_kd` with
    `keep_dims=True`, or `None` if `sq_op` does not match a last-axis mean.
  """
  if not _is_plain_op(sq_op, OpCode.SQUARED_DIFFERENCE, (2,)):
    return None
  sq = sq_op.outputs[0]
  if not _is_plain_float(sq):
    return None
  sq_shape = ir_utils.shape(sq)
  if not sq_shape or any(dim <= 0 for dim in sq_shape):
    return None
  var_shape = (*sq_shape[:-1], 1)

  for x_pos in (0, 1):
    x = sq_op.inputs[x_pos]
    mean_kd = sq_op.inputs[1 - x_pos]
    if not _is_plain_float(x, sq.element_type, sq_shape) or not _is_plain_float(
        mean_kd, sq.element_type, var_shape
    ):
      continue
    def_op = mean_kd.defining_op
    if def_op is None or def_op.index >= sq_op.index:
      continue
    if def_op.code == OpCode.MEAN:
      if def_op.inputs[0] == x and _reduces_last_axis(
          sq_shape, def_op, x.element_type
      ):
        return x, mean_kd, mean_kd, def_op, None
    elif _is_reshape_to(def_op, var_shape, x.element_type):
      mean_raw = def_op.inputs[0]
      mean_op = mean_raw.defining_op
      if (
          mean_op is not None
          and mean_op.index < def_op.index
          and mean_op.code == OpCode.MEAN
          and mean_op.inputs[0] == x
          and _is_plain_float(mean_raw, x.element_type)
          and _reduces_last_axis(sq_shape, mean_op, x.element_type)
      ):
        return x, mean_kd, mean_raw, mean_op, def_op
  return None


def _match_affine_layer_norm_tail(
    x: ir.Tensor,
    mean_kd: ir.Tensor,
    mean_raw: ir.Tensor,
    inv_raw: ir.Tensor,
    x_shape: tuple[int, ...],
    var_shape: tuple[int, ...],
) -> tuple[ir.Op, ir.Tensor | None, list[ir.Op]] | None:
  """Matches affine `x * inv -/+ mean * inv` and fused-gamma LayerNorm tails.

  Args:
    x: Input activation tensor.
    mean_kd: Mean tensor in `var_shape` (`keep_dims=True` or reshaped).
    mean_raw: Direct output tensor of the mean reduction.
    inv_raw: Direct output tensor of `RSQRT`.
    x_shape: Shape of `x`.
    var_shape: Broadcastable reduced shape `(*x_shape[:-1], 1)`.

  Returns:
    `(combine_op, fused_scale, internal_ops)` on match where `fused_scale` is
    `None` unless `gamma` was fused into `inv * gamma` before the fork, or
    `None` if no supported affine tail matches.
  """
  element_type = x.element_type

  def _match_two_branch_fork(
      inv_fork: ir.Tensor,
      prefix_ops: list[ir.Op],
      fused_scale: ir.Tensor | None,
  ) -> tuple[ir.Op, ir.Tensor | None, list[ir.Op]] | None:
    if inv_fork.is_subgraph_output or len(inv_fork.users) != 2:
      return None
    fork_shape = ir_utils.shape(inv_fork)
    expected_x_mul_shape = x_shape if fused_scale is not None else var_shape
    u0, u1 = inv_fork.users
    for (x_user, x_u_pos), (m_user, m_u_pos) in ((u0, u1), (u1, u0)):
      extra_ops = list(prefix_ops)
      if x_user.code == OpCode.MUL and (
          fork_shape == expected_x_mul_shape
          or (fused_scale is None and math.prod(fork_shape) == 1)
      ):
        x_mul, inv_x_pos = x_user, x_u_pos
      elif (
          fused_scale is None
          and x_u_pos == 0
          and _is_reshape_to(x_user, var_shape, element_type)
          and not x_user.outputs[0].is_subgraph_output
          and len(x_user.outputs[0].users) == 1
      ):
        inv_x = x_user.outputs[0]
        x_mul, inv_x_pos = inv_x.users[0]
        if not _is_single_internal_use(inv_x, x_mul, inv_x_pos):
          continue
        extra_ops.append(x_user)
      else:
        continue
      if (
          not _is_plain_op(x_mul, OpCode.MUL, (2,))
          or x_mul.inputs[1 - inv_x_pos] != x
      ):
        continue
      x_scaled = x_mul.outputs[0]
      if (
          not _is_plain_float(x_scaled, element_type, x_shape)
          or x_scaled.is_subgraph_output
          or len(x_scaled.users) != 1
      ):
        continue
      combine_op, xs_pos = x_scaled.users[0]
      if (
          not _is_single_internal_use(x_scaled, combine_op, xs_pos)
          or len(combine_op.inputs) != 2
          or len(combine_op.outputs) != 1
          or not _no_fused_activation(combine_op)
          or not _is_plain_float(combine_op.outputs[0], element_type, x_shape)
      ):
        continue
      extra_ops.append(x_mul)

      if not _is_plain_op(m_user, OpCode.MUL, (2,)):
        continue
      mean_ref = m_user.inputs[1 - m_u_pos]
      valid_means = []
      if ir_utils.shape(mean_raw) == fork_shape:
        valid_means.append(mean_raw)
      if ir_utils.shape(mean_kd) == fork_shape or fused_scale is not None:
        valid_means.append(mean_kd)
      if mean_ref not in valid_means:
        continue
      m_scaled = m_user.outputs[0]
      if not _is_plain_float(m_scaled, element_type):
        continue
      extra_ops.append(m_user)

      if combine_op.code == OpCode.ADD:
        neg_match = _match_negated_shift(m_scaled, element_type)
        if neg_match is None:
          continue
        shift_src, neg_op = neg_match
        extra_ops.append(neg_op)
        shift_pos = 1 - xs_pos
      elif combine_op.code == OpCode.SUB and xs_pos == 0:
        shift_src = m_scaled
        shift_pos = 1
      else:
        continue

      reshaped = _follow_optional_reshape(
          shift_src, expected_x_mul_shape, element_type
      )
      if reshaped is None:
        continue
      shift_t, shift_reshape = reshaped
      if shift_reshape is not None:
        extra_ops.append(shift_reshape)
      if combine_op.inputs[shift_pos] == shift_t and _is_single_internal_use(
          shift_t, combine_op, shift_pos
      ):
        return combine_op, fused_scale, extra_ops
    return None

  if len(inv_raw.users) == 2:
    res = _match_two_branch_fork(inv_raw, [], None)
    if res is not None:
      return res

  inv_kd_match = _follow_optional_reshape(inv_raw, var_shape, element_type)
  if inv_kd_match is None:
    return None
  inv_kd, inv_kd_reshape = inv_kd_match
  prefix = [inv_kd_reshape] if inv_kd_reshape is not None else []
  if inv_kd_reshape is not None and len(inv_kd.users) == 2:
    res = _match_two_branch_fork(inv_kd, prefix, None)
    if res is not None:
      return res

  if len(inv_kd.users) == 1 and not inv_kd.is_subgraph_output:
    s_mul, inv_pos = inv_kd.users[0]
    if _is_single_internal_use(inv_kd, s_mul, inv_pos) and _is_plain_op(
        s_mul, OpCode.MUL, (2,)
    ):
      gamma = s_mul.inputs[1 - inv_pos]
      s_out = s_mul.outputs[0]
      if _is_valid_norm_scale(
          gamma, x_shape, element_type
      ) and _is_plain_float(s_out, element_type, x_shape):
        return _match_two_branch_fork(s_out, [*prefix, s_mul], gamma)

  return None


def _try_rewrite_expanded_layer_norm(
    model: ir.Model,
    subgraph: ir.Subgraph,
    rsqrt_op: ir.Op,
) -> bool:
  """Folds unfused `SQUARED_DIFFERENCE`-based last-axis `LayerNorm` (`P8`)."""
  chain = _extract_mean_variance_chain(rsqrt_op)
  if chain is None:
    return False
  sq, eps, var_mean_op, add_op = chain
  sq_op = sq.defining_op
  if (
      sq_op is None
      or not _is_single_internal_use(sq, var_mean_op, 0)
      or sq_op.index >= var_mean_op.index
  ):
    return False
  mean_match = _match_layer_norm_mean(sq_op)
  if mean_match is None:
    return False
  x, mean_kd, mean_raw, mean_op, mean_reshape = mean_match
  x_shape = ir_utils.shape(x)
  var_shape = (*x_shape[:-1], 1)
  if not _reduces_last_axis(x_shape, var_mean_op, x.element_type):
    return False

  inv_raw = rsqrt_op.outputs[0]
  if inv_raw.element_type != x.element_type:
    return False

  # Form 1: centered `d = SUB(x, mean_kd)` + `MUL(d, [RESHAPE(]inv_raw[)])`.
  inv_kd_match = _follow_optional_reshape(inv_raw, var_shape, x.element_type)
  if (
      inv_kd_match is not None
      and len(inv_kd_match[0].users) == 1
      and not inv_kd_match[0].is_subgraph_output
  ):
    inv_kd, inv_reshape = inv_kd_match
    norm_mul, inv_pos = inv_kd.users[0]
    if (
        _is_single_internal_use(inv_kd, norm_mul, inv_pos)
        and _is_plain_op(norm_mul, OpCode.MUL, (2,))
        and norm_mul.index > rsqrt_op.index
    ):
      d = norm_mul.inputs[1 - inv_pos]
      norm_out = norm_mul.outputs[0]
      d_op = d.defining_op
      if (
          _is_plain_op(d_op, OpCode.SUB, (2,))
          and d_op.inputs[0] == x
          and d_op.inputs[1] == mean_kd
          and _is_plain_float(d, x.element_type, x_shape)
          and _is_plain_float(norm_out, x.element_type, x_shape)
      ):
        scale_mul, scale_tensor, final_out = _match_optional_trailing_scale(
            norm_out, norm_mul, x_shape, x.element_type
        )
        dead_ops = [sq_op, var_mean_op, add_op, rsqrt_op]
        if inv_reshape is not None:
          dead_ops.append(inv_reshape)
        if scale_mul is not None:
          dead_ops.append(norm_mul)
          final_op = scale_mul
        else:
          final_op = norm_mul
        if d_op.index >= final_op.index or any(
            dead.index >= final_op.index for dead in dead_ops
        ):
          return False
        scale_tensor = _prepare_rms_scale(
            subgraph, scale_tensor, final_out, x_shape[-1], x.element_type
        )
        for dead in dead_ops:
          subgraph.remove_op(dead)
        cursor = final_op.index
        subgraph.remove_op(final_op)
        _emit_rms_norm_composite(
            model, subgraph, d, scale_tensor, final_out, eps, cursor
        )
        return True

  # Form 2: affine expansion `x * inv - mean * inv` / `x * inv + (-(m * inv))`.
  tail = _match_affine_layer_norm_tail(
      x, mean_kd, mean_raw, inv_raw, x_shape, var_shape
  )
  if tail is None:
    return False
  combine_op, fused_scale, tail_ops = tail
  norm_out = combine_op.outputs[0]
  if fused_scale is None:
    scale_mul, scale_tensor, final_out = _match_optional_trailing_scale(
        norm_out, combine_op, x_shape, x.element_type
    )
  else:
    scale_mul, scale_tensor, final_out = None, fused_scale, norm_out

  dead_ops = [sq_op, var_mean_op, add_op, rsqrt_op, *tail_ops]
  if scale_mul is not None:
    dead_ops.append(combine_op)
    final_op = scale_mul
  else:
    final_op = combine_op

  if any(dead.index >= final_op.index for dead in dead_ops):
    return False
  if x.defining_op is not None and x.defining_op.index >= final_op.index:
    return False
  if (
      scale_tensor is not None
      and scale_tensor.defining_op is not None
      and scale_tensor.defining_op.index >= final_op.index
  ):
    return False

  scale_tensor = _prepare_rms_scale(
      subgraph, scale_tensor, final_out, x_shape[-1], x.element_type
  )
  for dead in dead_ops:
    subgraph.remove_op(dead)

  # Reuse `mean_kd` when already keepDims=True or when the mean chain remains
  # live (external user, subgraph output, or aliased as `scale_tensor`).
  mean_kd_live = (
      bool(mean_kd.users)
      or mean_kd.is_subgraph_output
      or scale_tensor == mean_kd
  )
  mean_raw_live = (
      bool(mean_raw.users)
      or mean_raw.is_subgraph_output
      or scale_tensor == mean_raw
  )
  reuse_mean = mean_reshape is None or mean_kd_live or mean_raw_live
  if not reuse_mean:
    if mean_reshape is not None:
      subgraph.remove_op(mean_reshape)
    subgraph.remove_op(mean_op)

  cursor = final_op.index
  subgraph.remove_op(final_op)

  emit = _OpEmitter(subgraph, cursor)
  if reuse_mean:
    mean_t = mean_kd
  else:
    axis_const = ir_utils.add_constant(
        subgraph,
        np.array([-1], dtype=np.int32),
        name=ir_utils.derived_name(final_out, "ln_axis"),
    )
    mean_t = ir_utils.add_tensor_like(
        final_out, suffix="ln_mean", shape=var_shape, quantization=None
    )
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    emit(OpCode.MEAN, [x, axis_const], [mean_t], reducer)
  centered_t = ir_utils.add_tensor_like(
      final_out, suffix="ln_centered", shape=x_shape, quantization=None
  )
  emit(OpCode.SUB, [x, mean_t], [centered_t], schema_fb.SubOptionsT())
  comp_cursor = cursor + (1 if reuse_mean else 2)
  _emit_rms_norm_composite(
      model, subgraph, centered_t, scale_tensor, final_out, eps, comp_cursor
  )
  return True


def _fold_rms_norms(
    model: ir.Model,
    subgraph: ir.Subgraph,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> bool:
  """Folds unfused last-axis `RMSNorm` / `LayerNorm` chains (`P8`)."""
  if (
      _RMS_NORM_REGISTRY_KEY not in registry
      or options.lowering(_RMS_NORM_REGISTRY_KEY) == "decomposition"
  ):
    return False
  rewritten = False
  for rsqrt_op in [op for op in subgraph.ops if op.code == OpCode.RSQRT]:
    if _try_rewrite_rms_norm(
        model, subgraph, rsqrt_op
    ) or _try_rewrite_expanded_layer_norm(model, subgraph, rsqrt_op):
      rewritten = True
  return rewritten


# ------------------------------------------------------------------------- P9


def _peel_unused_trailing_seq_pad(
    src_seq: ir.Tensor,
    reshape_op_index: int,
    accessed_seq_len: int,
) -> ir.Tensor:
  """Returns `x` when `src_seq = PAD(x)` only appends unused axis-1 padding."""
  pad_op = src_seq.defining_op
  if pad_op is None or pad_op.index >= reshape_op_index:
    return src_seq
  if not (
      (pad_op.code == OpCode.PAD and len(pad_op.inputs) == 2)
      or (pad_op.code == OpCode.PADV2 and len(pad_op.inputs) == 3)
  ):
    return src_seq
  if len(pad_op.outputs) != 1:
    return src_seq
  x, paddings_t = pad_op.inputs[0], pad_op.inputs[1]
  src_shape = ir_utils.shape(src_seq)
  rank = len(src_shape)
  if (
      not _is_static(x)
      or x.is_constant
      or x.element_type != src_seq.element_type
      or x.quantization != src_seq.quantization
      or len(ir_utils.shape(x)) != rank
      or not paddings_t.is_constant
      or paddings_t.quantization is not None
      or paddings_t.element_type not in _INT_INDEX_TYPES
      or ir_utils.shape(paddings_t) != (rank, 2)
  ):
    return src_seq
  x_shape = ir_utils.shape(x)
  if x_shape[0] != 1 or x_shape[2:] != src_shape[2:]:
    return src_seq
  pads = ir_utils.constant_array(paddings_t).reshape(rank, 2)
  for d in range(rank):
    if d != 1 and (int(pads[d, 0]) != 0 or int(pads[d, 1]) != 0):
      return src_seq
  pad_before = int(pads[1, 0])
  pad_after = int(pads[1, 1])
  if (
      pad_before != 0
      or pad_after < 0
      or x_shape[1] + pad_after != src_shape[1]
      or accessed_seq_len > x_shape[1]
  ):
    return src_seq
  return x


def _try_rewrite_sliding_block_concat(
    subgraph: ir.Subgraph, concat_op: ir.Op
) -> bool:
  """Rewrites block-reshaped sliding-window `CONCATENATION` ops (`P9`)."""
  if (
      concat_op.code != OpCode.CONCATENATION
      or len(concat_op.inputs) < 2
      or len(concat_op.outputs) != 1
  ):
    return False
  y = concat_op.outputs[0]
  if not _is_static(y) or y.is_constant:
    return False
  y_shape = ir_utils.shape(y)
  rank = len(y_shape)
  if rank < 2 or any(dim <= 0 for dim in y_shape):
    return False
  if _concat_axis(concat_op, rank) != 1:
    return False

  blocks_per_win = len(concat_op.inputs)
  num_windows = y_shape[0]
  if num_windows == 1 and not _no_fused_activation(concat_op):
    return False
  tail = y_shape[2:]

  src_seq: ir.Tensor | None = None
  r_shape: tuple[int, ...] = ()
  total_blocks = 0
  block_len = 0
  r_tensors: set[ir.Tensor] = set()
  min_reshape_index: int | None = None
  for k, s_k in enumerate(concat_op.inputs):
    if (
        not _is_single_internal_use(s_k, concat_op, k)
        or not _is_static(s_k)
        or s_k.element_type != y.element_type
        or s_k.quantization != y.quantization
    ):
      return False
    slice_op = s_k.defining_op
    if (
        slice_op is None
        or slice_op.code != OpCode.SLICE
        or len(slice_op.inputs) != 3
        or len(slice_op.outputs) != 1
        or slice_op.index >= concat_op.index
    ):
      return False
    cand_r, begin_t, size_t = slice_op.inputs
    if (
        not _is_static(cand_r)
        or cand_r.is_constant
        or cand_r.is_subgraph_input
        or cand_r.is_subgraph_output
        or cand_r.element_type != y.element_type
        or cand_r.quantization != y.quantization
    ):
      return False
    cand_r_shape = ir_utils.shape(cand_r)
    if not r_shape:
      if (
          len(cand_r_shape) != rank
          or any(dim <= 0 for dim in cand_r_shape)
          or cand_r_shape[2:] != tail
          or y_shape[1] != blocks_per_win * cand_r_shape[1]
      ):
        return False
      r_shape = cand_r_shape
      total_blocks = r_shape[0]
      block_len = r_shape[1]
    elif cand_r_shape != r_shape:
      return False

    reshape_op = cand_r.defining_op
    if (
        reshape_op is None
        or reshape_op.code != OpCode.RESHAPE
        or not (1 <= len(reshape_op.inputs) <= 2)
        or len(reshape_op.outputs) != 1
        or reshape_op.index >= slice_op.index
    ):
      return False
    cand_src = reshape_op.inputs[0]
    if src_seq is None:
      if (
          not _is_static(cand_src)
          or cand_src.is_constant
          or cand_src.element_type != y.element_type
          or cand_src.quantization != y.quantization
          or ir_utils.shape(cand_src) != (1, total_blocks * block_len, *tail)
      ):
        return False
      src_seq = cand_src
    elif cand_src != src_seq:
      return False

    if (
        not begin_t.is_constant
        or not size_t.is_constant
        or begin_t.quantization is not None
        or size_t.quantization is not None
        or begin_t.element_type not in _INT_INDEX_TYPES
        or size_t.element_type not in _INT_INDEX_TYPES
        or ir_utils.shape(begin_t) != (rank,)
        or ir_utils.shape(size_t) != (rank,)
    ):
      return False
    begin_vals = [int(v) for v in ir_utils.constant_array(begin_t).reshape(-1)]
    raw_sizes = [int(v) for v in ir_utils.constant_array(size_t).reshape(-1)]
    if begin_vals[0] != k or any(b != 0 for b in begin_vals[1:]):
      return False
    eff_sizes = [
        (r_shape[d] - begin_vals[d] if s == -1 else s)
        for d, s in enumerate(raw_sizes)
    ]
    if tuple(eff_sizes) != (num_windows, block_len, *tail):
      return False
    if k + num_windows > total_blocks:
      return False
    if ir_utils.shape(s_k) != (num_windows, block_len, *tail):
      return False
    r_tensors.add(cand_r)
    if min_reshape_index is None or reshape_op.index < min_reshape_index:
      min_reshape_index = reshape_op.index

  if (
      src_seq is None
      or min_reshape_index is None
      or sum(len(rt.users) for rt in r_tensors) != blocks_per_win
  ):
    return False

  win_len = blocks_per_win * block_len
  accessed_seq_len = (blocks_per_win - 1 + num_windows) * block_len
  base = _peel_unused_trailing_seq_pad(
      src_seq, min_reshape_index, accessed_seq_len
  )

  win_shape = (1, win_len, *tail)
  size_const = ir_utils.add_constant(
      subgraph,
      np.array(win_shape, dtype=np.int32),
      name=ir_utils.derived_name(y, "sliding_win_size"),
  )

  cursor = concat_op.index
  fused_act = int(
      getattr(concat_op.builtin_options, "fusedActivationFunction", 0)
  )
  subgraph.remove_op(concat_op)

  if num_windows == 1:
    begin_const = ir_utils.add_constant(
        subgraph,
        np.zeros((rank,), dtype=np.int32),
        name=ir_utils.derived_name(y, "sliding_win_begin_0"),
    )
    subgraph.add_op(
        OpCode.SLICE,
        [base, begin_const, size_const],
        [y],
        index=cursor,
    )
    return True

  windows: list[ir.Tensor] = []
  for w in range(num_windows):
    begin_arr = np.zeros((rank,), dtype=np.int32)
    begin_arr[1] = w * block_len
    begin_const = ir_utils.add_constant(
        subgraph,
        begin_arr,
        name=ir_utils.derived_name(y, f"sliding_win_begin_{w}"),
    )
    win_tensor = ir_utils.add_tensor_like(
        y,
        suffix=f"sliding_win_{w}",
        shape=win_shape,
        quantization=y.quantization,
    )
    subgraph.add_op(
        OpCode.SLICE,
        [base, begin_const, size_const],
        [win_tensor],
        index=cursor,
    )
    cursor += 1
    windows.append(win_tensor)

  opts = schema_fb.ConcatenationOptionsT()
  opts.axis = 0
  opts.fusedActivationFunction = fused_act
  subgraph.add_op(
      OpCode.CONCATENATION,
      windows,
      [y],
      index=cursor,
      builtin_options=opts,
  )
  return True


# ------------------------------------------------------------------------ P10

# Cap on the input (`Q * R`) and output (`Q * K`) columns of one slab: the
# selection weight grows as `L^4`; for `R = 2 * L - 1` the cap is `L <= 22`.
_MAX_REL_SHIFT_COLS = 1024
# The selection matmul turns one non-finite input into a `NaN` slab
# (`0 * inf`), so P10 only accepts matmul logits, reached through at most
# `_MAX_REL_SHIFT_SOURCE_HOPS` unary ops or binary ops with a finite constant.
_REL_SHIFT_SOURCE_UNARY_OPS = frozenset(
    {OpCode.RESHAPE, OpCode.TRANSPOSE, OpCode.CAST, OpCode.DEQUANTIZE}
)
_REL_SHIFT_SOURCE_CONST_BINARY_OPS = frozenset({OpCode.ADD, OpCode.MUL})
_MAX_REL_SHIFT_SOURCE_HOPS = 6


@dataclasses.dataclass(frozen=True)
class _RelShift:
  """Slab geometry of a P10 chain; it determines the selection weight."""

  out_cols: int  # Q * K.
  in_cols: int  # Q * R.
  r_len: int  # R.
  r_pad: int  # Padded row length.
  pad_left: int
  begin_last: int  # `SLICE` begin on the flattened last axis.


def _is_chain_link(
    tensor: ir.Tensor, consumer: ir.Op, element_type: ElementType
) -> bool:
  """Whether `tensor` is static, unquantized and only feeds `consumer`[0]."""
  return (
      _is_single_internal_use(tensor, consumer, 0)
      and _is_static(tensor)
      and tensor.element_type == element_type
      and tensor.quantization is None
  )


def _int_constant(
    tensor: ir.Tensor, shape: tuple[int, ...] | None = None
) -> np.ndarray | None:
  """Returns an unquantized index constant (of `shape` if given), or `None`."""
  if (
      not tensor.is_constant
      or tensor.quantization is not None
      or tensor.element_type not in _INT_INDEX_TYPES
      or (shape is not None and tensor.shape != shape)
  ):
    return None
  return ir_utils.constant_array(tensor)


def _is_transpose(op: ir.Op | None, perm: Sequence[int]) -> TypeGuard[ir.Op]:
  """Whether `op` is a `TRANSPOSE` by the constant permutation `perm`."""
  if not _is_plain_op(op, OpCode.TRANSPOSE, (2,)):
    return False
  arr = _int_constant(op.inputs[1])
  return arr is not None and arr.ndim == 1 and arr.tolist() == list(perm)


def _peel_cancelling_transpose_split(x: ir.Tensor, pad: ir.Op) -> ir.Tensor:
  """Returns `x0` if `x` only splits it, else `x`."""
  # The split `TRANSPOSE([0, 2, 1]) -> RESHAPE -> TRANSPOSE([0, 2, ..., 1])`
  # maps `x0 [d0, prod(mid), R]` to `x [d0, *mid, R]` keeping each `R` row.
  shape = ir_utils.shape(x)
  t2 = x.defining_op
  if (
      not _is_single_internal_use(x, pad, 0)
      or len(shape) < 4
      or not _is_transpose(t2, (0, *range(2, len(shape)), 1))
  ):
    return x
  d0, *mid, r_len = shape
  r_split = t2.inputs[0]
  reshape = r_split.defining_op
  if (
      not _is_chain_link(r_split, t2, x.element_type)
      or r_split.shape != (d0, r_len, *mid)
      or not _is_plain_op(reshape, OpCode.RESHAPE, (1, 2))
  ):
    return x
  t1_out = reshape.inputs[0]
  t1 = t1_out.defining_op
  if (
      not _is_chain_link(t1_out, reshape, x.element_type)
      or t1_out.shape != (d0, r_len, math.prod(mid))
      or not _is_transpose(t1, (0, 2, 1))
  ):
    return x
  x0 = t1.inputs[0]
  if (
      x0.is_constant
      or x0.element_type != x.element_type
      or x0.quantization is not None
      or x0.shape != (d0, math.prod(mid), r_len)
  ):
    return x
  return x0


def _is_finite_float_constant(tensor: ir.Tensor) -> bool:
  """Whether `tensor` is an unquantized float constant finite in float16."""
  return (
      tensor.is_constant
      and tensor.element_type in _FLOAT_TABLE_TYPES
      and tensor.quantization is None
      and dtypes.all_finite_in_float16(ir_utils.constant_array(tensor))
  )


def _is_matmul_logits(x: ir.Tensor) -> bool:
  """Whether `x` traces back to a matmul with float16-finite float constants."""
  cur = x
  for _ in range(_MAX_REL_SHIFT_SOURCE_HOPS + 1):
    op = cur.defining_op
    if op is None or not op.inputs:
      return False
    if op.code in _MATMUL_OPS:
      for t in op.inputs:
        chain = ir_utils.constant_chain(t)
        if chain is None:
          continue
        root, _ = chain
        if (
            root.element_type in ir_utils.FLOAT_TYPES
            and root.quantization is None
            and not _is_finite_float_constant(root)
        ):
          return False
      return True
    if op.code in _REL_SHIFT_SOURCE_UNARY_OPS:
      cur = op.inputs[0]
    elif op.code in _REL_SHIFT_SOURCE_CONST_BINARY_OPS and len(op.inputs) == 2:
      lhs, rhs = op.inputs
      if _is_finite_float_constant(rhs) and not lhs.is_constant:
        cur = lhs
      elif _is_finite_float_constant(lhs) and not rhs.is_constant:
        cur = rhs
      else:
        return False
    else:
      return False
  return False


def _match_rel_shift_slice(
    r_out: ir.Op, y_shape: tuple[int, ...], element_type: ElementType
) -> tuple[ir.Op, int, int] | None:
  """Matches `RESHAPE -> SLICE` before `r_out`; returns `(op, r_pad, begin)`."""
  q_len, out_cols = y_shape[-2], y_shape[-2] * y_shape[-1]
  s_out = r_out.inputs[0]
  slice_op = s_out.defining_op
  if (
      not _is_chain_link(s_out, r_out, element_type)
      or not _is_plain_op(slice_op, OpCode.SLICE, (3,))
      or slice_op.index >= r_out.index
      or not _is_chain_link(slice_op.inputs[0], slice_op, element_type)
  ):
    return None
  flat = ir_utils.shape(slice_op.inputs[0])
  if (
      len(flat) < 2
      or any(dim <= 0 for dim in flat)
      or math.prod(flat[:-1]) != math.prod(y_shape[:-2])
      or flat[-1] % q_len
  ):
    return None
  begin = _int_constant(slice_op.inputs[1], (len(flat),))
  size = _int_constant(slice_op.inputs[2], (len(flat),))
  if begin is None or size is None:
    return None
  begin, size = begin.tolist(), size.tolist()
  size = [
      f - b if s == -1 else s for f, b, s in zip(flat, begin, size, strict=True)
  ]
  if (
      any(begin[:-1])
      or begin[-1] < 0
      or size != [*flat[:-1], out_cols]
      or begin[-1] + out_cols > flat[-1]
      or ir_utils.shape(s_out) != (*flat[:-1], out_cols)
  ):
    return None
  return slice_op, flat[-1] // q_len, begin[-1]


def _match_rel_shift_pad(
    slice_op: ir.Op,
    y_shape: tuple[int, ...],
    r_pad: int,
    element_type: ElementType,
) -> ir.Op | None:
  """Matches `PAD|PADV2(0) -> RESHAPE` before `slice_op`; returns the pad."""
  r_mid = slice_op.inputs[0].defining_op
  if (
      not _is_plain_op(r_mid, OpCode.RESHAPE, (1, 2))
      or r_mid.index >= slice_op.index
      or not _is_chain_link(r_mid.inputs[0], r_mid, element_type)
  ):
    return None
  padded = ir_utils.shape(r_mid.inputs[0])
  pad = r_mid.inputs[0].defining_op
  if (
      len(padded) < 3
      or padded[-2:] != (y_shape[-2], r_pad)
      or math.prod(padded[:-2]) != math.prod(y_shape[:-2])
      or pad is None
      or pad.index >= r_mid.index
      or not (
          _is_plain_op(pad, OpCode.PAD, (2,))
          or (
              _is_plain_op(pad, OpCode.PADV2, (3,))
              and pad.inputs[2].element_type == element_type
              and pad.inputs[2].quantization is None
              and _is_scalar_float_const(pad.inputs[2], 0.0)
          )
      )
  ):
    return None
  return pad


def _rel_shift_pad_left(pad: ir.Op, element_type: ElementType) -> int | None:
  """Returns the left padding if `pad` only pads the last axis of `[.., Q, R]`."""
  padded, x = ir_utils.shape(pad.outputs[0]), pad.inputs[0]
  pads = _int_constant(pad.inputs[1], (len(padded), 2))
  if (
      not _is_static(x)
      or x.is_constant
      or x.element_type != element_type
      or x.quantization is not None
      or ir_utils.shape(x)[:-1] != padded[:-1]
      or pads is None
      or pads[:-1].any()
  ):
    return None
  r_len = ir_utils.shape(x)[-1]
  pad_left, pad_right = pads[-1].tolist()
  if (
      r_len <= 0
      or padded[-2] * r_len > _MAX_REL_SHIFT_COLS
      or min(pad_left, pad_right) < 0
      or pad_left + pad_right == 0
      or pad_left + r_len + pad_right != padded[-1]
  ):
    return None
  return pad_left


def _match_padded_rel_shift(
    r_out: ir.Op,
) -> tuple[ir.Tensor, _RelShift] | None:
  """Matches P10 ending at `r_out`; returns its source and slab geometry."""
  if not _is_plain_op(r_out, OpCode.RESHAPE, (1, 2)):
    return None
  y = r_out.outputs[0]
  if (
      not _is_static(y)
      or y.is_constant
      or y.element_type not in _FLOAT_TABLE_TYPES
      or y.quantization is not None
  ):
    return None
  y_shape = ir_utils.shape(y)
  if (
      len(y_shape) < 3
      or min(y_shape) <= 0
      or y_shape[-2] * y_shape[-1] > _MAX_REL_SHIFT_COLS
  ):
    return None
  sliced = _match_rel_shift_slice(r_out, y_shape, y.element_type)
  if sliced is None:
    return None
  slice_op, r_pad, begin_last = sliced
  pad = _match_rel_shift_pad(slice_op, y_shape, r_pad, y.element_type)
  pad_left = None if pad is None else _rel_shift_pad_left(pad, y.element_type)
  if pad is None or pad_left is None:
    return None
  source = _peel_cancelling_transpose_split(pad.inputs[0], pad)
  if not _is_matmul_logits(source):
    return None
  q_len, k_len = y_shape[-2:]
  r_len = ir_utils.shape(pad.inputs[0])[-1]
  shift = _RelShift(
      q_len * k_len, q_len * r_len, r_len, r_pad, pad_left, begin_last
  )
  return source, shift


def _rel_shift_weight(
    subgraph: ir.Subgraph,
    y: ir.Tensor,
    shift: _RelShift,
    cache: dict[tuple[_RelShift, ElementType], ir.Tensor],
) -> ir.Tensor:
  """Returns the `{0, 1}` weight of `shift`, shared per geometry and type."""
  key = (shift, y.element_type)
  if key not in cache:
    w = np.zeros(
        (shift.out_cols, shift.in_cols), dtypes.numpy_dtype(y.element_type)
    )
    for out_col in range(shift.out_cols):
      src_q, src_c = divmod(shift.begin_last + out_col, shift.r_pad)
      if shift.pad_left <= src_c < shift.pad_left + shift.r_len:
        w[out_col, src_q * shift.r_len + src_c - shift.pad_left] = 1.0
    cache[key] = ir_utils.add_constant(
        subgraph,
        w,
        name=ir_utils.derived_name(y, "rel_shift_weights"),
        element_type=y.element_type,
    )
  return cache[key]


def _try_rewrite_padded_rel_shift(
    subgraph: ir.Subgraph,
    r_out: ir.Op,
    weights_cache: dict[tuple[_RelShift, ElementType], ir.Tensor],
) -> bool:
  """P10: rewrites the chain to `RESHAPE -> FULLY_CONNECTED -> RESHAPE`."""
  match = _match_padded_rel_shift(r_out)
  if match is None:
    return False
  source, shift = match
  y = r_out.outputs[0]
  y_shape = ir_utils.shape(y)
  in_2d = (math.prod(y_shape[:-2]), shift.in_cols)
  w = _rel_shift_weight(subgraph, y, shift, weights_cache)
  emit = _OpEmitter(subgraph, r_out.index)
  subgraph.remove_op(r_out)
  in_shape = ir_utils.add_constant(
      subgraph,
      np.array(in_2d, dtype=np.int32),
      name=ir_utils.derived_name(y, "rel_shift_in_shape"),
  )
  x_2d = ir_utils.add_tensor_like(
      y, suffix="rel_shift_in_2d", shape=in_2d, quantization=None
  )
  emit(OpCode.RESHAPE, [source, in_shape], [x_2d], _reshape_options(in_2d))
  out_2d = (in_2d[0], shift.out_cols)
  fc_out = ir_utils.add_tensor_like(
      y, suffix="rel_shift_fc", shape=out_2d, quantization=None
  )
  fc_opts = schema_fb.FullyConnectedOptionsT()
  emit(OpCode.FULLY_CONNECTED, [x_2d, w], [fc_out], fc_opts)
  out_shape = ir_utils.add_constant(
      subgraph,
      np.array(y_shape, dtype=np.int32),
      name=ir_utils.derived_name(y, "rel_shift_out_shape"),
  )
  emit(OpCode.RESHAPE, [fc_out, out_shape], [y], _reshape_options(y_shape))
  return True


# ----------------------------------------------------------------------- pass


def pattern_pass(
    model: ir.Model,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
) -> None:
  """Applies algebraic and structural pattern rewrites (`P1`–`P10`) to `model`.

  Args:
    model: The model, modified in place.
    options: Compiler options.
    registry: Operator registrations.
  """
  any_rewritten = False
  for subgraph in ir_utils.compute_subgraphs(model):
    subgraph_rewritten = False
    rewrites = [
        _try_rewrite_onehot_fc,
        _try_rewrite_floor_div,
        _try_rewrite_bool_tile,
        _try_rewrite_not_not_equal,
        _try_flatten_nested_concat,
        _try_rewrite_sliding_block_concat,
    ]
    if OpCode.FULLY_CONNECTED.name in registry:
      rewrites.append(
          functools.partial(_try_rewrite_padded_rel_shift, weights_cache={})
      )
    for rewrite in rewrites:
      pass_rewritten = False
      for op in list(subgraph.ops):
        if rewrite(subgraph, op):
          pass_rewritten = True
      if pass_rewritten:
        subgraph.dce()
        subgraph_rewritten = True
    if _fold_rms_norms(model, subgraph, options, registry):
      subgraph.dce()
      subgraph_rewritten = True
    if _hoist_subgraphs_transposes(subgraph, options):
      subgraph.dce()
      subgraph_rewritten = True
    if _promote_rank3_gelu_chains(subgraph, options):
      subgraph.dce()
      subgraph_rewritten = True
    if subgraph_rewritten:
      any_rewritten = True
  if any_rewritten:
    model.infer_shapes()
