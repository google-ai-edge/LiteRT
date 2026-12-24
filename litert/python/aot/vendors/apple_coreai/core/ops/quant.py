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

"""QUANTIZE and DEQUANTIZE: the only operators that see quantized tensors.

The precision pass expresses every quantized computation with these two
operators (see `common`): DEQUANTIZE in front of consumers of quantized
activations and of compressed weights, QUANTIZE (+ DEQUANTIZE) where TFLite
re-quantizes. Both support per-tensor, per-channel and block-wise parameters
and `INT8` / `UINT8` / `INT16` / `INT32` / `INT4` / `INT2` storage:

*   DEQUANTIZE lowers `INT8` / `UINT8` affine constants to
    `blockwise_shift_scale` by default (unless `DEQUANTIZE=dequantize` is
    explicitly requested) so constant weights stay compressed and fuse into
    consumers on ANE, while dynamic `INT8` / `UINT8` activations lower to
    `dequantize` (or to `blockwise_shift_scale` under the
    `DEQUANTIZE=blockwise_shift_scale` lowering, or to explicit affine
    arithmetic where `_use_affine_arithmetic_dequantize` applies). It lowers
    `INT16` / `INT32` to explicit `(q - zero_point) * scale` arithmetic, and
    always lowers sub-byte storage and block-wise parameters to
    `blockwise_shift_scale`. Under `DEQUANTIZE=materialize`, constant quantized
    weights (including sub-byte and block-wise weights) are dequantized on the
    host into floating-point constants instead of emitting runtime
    `blockwise_shift_scale` / `dequantize` ops, while dynamic activations keep
    the standard `dequantize` / affine-arithmetic lowering. A floating operand
    (TFLite's float16 weights) is converted to the floating output type.
*   QUANTIZE lowers to explicit arithmetic for every storage type: divide by
    the scale, round half away from zero, add the zero point and saturate
    (the `quantize` primitive rounds ties to even); a quantized operand is
    re-quantized (TFLite's requantizing QUANTIZE).

Both are registered `natively_quantized` (they are the conversions the
precision pass inserts) and `LayoutClass.AGNOSTIC` (the layout pass carries
per-channel parameters along with the tensors it permutes).
"""

from collections.abc import Mapping
import weakref

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir

ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value

QUANTIZED_STORAGE_TYPES = frozenset({
    ElementType.INT2,
    ElementType.INT4,
    ElementType.INT8,
    ElementType.UINT8,
    ElementType.INT16,
    ElementType.INT32,
})
"""Storage element types of quantized tensors that can be lowered."""

_SHIFT_SCALE_STORAGE_TYPES = frozenset({
    ElementType.INT2,
    ElementType.INT4,
    ElementType.INT8,
    ElementType.UINT8,
})
"""Storage types CoreAI's `blockwise_shift_scale` kernel accepts.

The CPU runtime rejects INT16 with `unsupportedType`.
"""

_REQUANTIZE_DTYPE = np.dtype(np.float32)
"""Intermediate precision of a requantizing QUANTIZE."""

_DYNAMIC_4D_AFFINE_DEQUANTIZE_TRIGGER_SHAPE = (1, 16, 8, 128)
"""Dynamic 4-D `DEQUANTIZE` shape that triggers affine-math dequantization.

Forces affine-arithmetic dequantization on 4-D `FLOAT16` activations in the
same subgraph.
"""

_SUBGRAPH_HAS_4D_AFFINE_TRIGGER: weakref.WeakKeyDictionary[
    LoweringContext, bool
] = weakref.WeakKeyDictionary()


def _has_dynamic_4d_affine_trigger(
    subgraph: ir.Subgraph, ctx: LoweringContext | None = None
) -> bool:
  """Returns whether `subgraph` has a dynamic `(1, 16, 8, 128)` `DEQUANTIZE`."""
  if ctx is not None:
    cached = _SUBGRAPH_HAS_4D_AFFINE_TRIGGER.get(ctx)
    if cached is not None:
      return cached
  found = any(
      common.shape(op.inputs[0]) == _DYNAMIC_4D_AFFINE_DEQUANTIZE_TRIGGER_SHAPE
      for op in subgraph.ops
      if op.code == ir.OpCode.DEQUANTIZE and not op.inputs[0].is_constant
  )
  if ctx is not None:
    _SUBGRAPH_HAS_4D_AFFINE_TRIGGER[ctx] = found
  return found


def _checked_params(
    operator: str, tensor: ir.Tensor, role: str
) -> quantization.Params:
  """The quantization of a quantized `tensor`, validated against its shape.

  Args:
    operator: The operator name, for diagnostics.
    tensor: A tensor with quantized integer storage.
    role: What the tensor is (e.g. `"quantized input"`), for messages.

  Returns:
    The validated quantization parameters of `tensor`.

  Raises:
    UnsupportedConfigurationError: If the block-wise parameters are not
      constant.
    ValueError: If the storage type cannot be lowered or the parameters do
      not fit the tensor's shape.
  """
  common.require_type(operator, tensor, QUANTIZED_STORAGE_TYPES, role)
  try:
    params = quantization.params_of(tensor)
  except quantization.UnsupportedQuantizationError as error:
    raise UnsupportedConfigurationError(f"{operator}: {error}") from error
  if params is None:
    raise ValueError(f"{operator}: {common.describe(tensor)} is not quantized.")
  shape = common.shape(tensor)
  if isinstance(params, quantization.BlockwiseParams):
    try:
      params.block_shape(shape)
    except ValueError as error:
      raise ValueError(
          f"{operator}: block-wise quantization of {common.describe(tensor)}"
          f" does not fit its shape: {error}"
      ) from error
  elif not params.per_tensor:
    axis = params.quantized_dimension
    if axis >= len(shape) or shape[axis] != params.scales.size:
      raise ValueError(
          f"{operator}: {common.describe(tensor)} of shape {list(shape)} has"
          f" {params.scales.size} per-channel scales along dimension {axis}."
      )
  return params


def _use_affine_arithmetic_dequantize(
    x: ir.Tensor,
    out: ir.Tensor,
    params: quantization.Params,
    *,
    ctx: LoweringContext | None = None,
) -> bool:
  """Returns whether dynamic activation `DEQUANTIZE` should emit affine math.

  Constant weights and subgraph input ports always use `ca.dequantize` (or
  `blockwise_shift_scale`) so weights stay compressed in `.aimodel` assets and
  quantized input ports fuse at the graph boundary. For internal dynamic
  activations (`not x.is_constant and not x.is_subgraph_input`):
  - In `FLOAT32`, ANE does not support `ca.dequantize` on dynamic intermediate
    activations, so explicit `(cast(x) - zp) * scale` arithmetic is required.
  - In `FLOAT16` with per-tensor quantization, explicit affine arithmetic
    avoids ANE region-partitioning failures on intermediate activations, except
    for channels in `quantization.SINGLE_AXIS_PER_TENSOR_WIDTHS` (`64`, `3072`)
    that ANE fuses into downstream norms/activations via single-axis
    `ca.dequantize`. Rank <= 3 tensors always use affine arithmetic; rank >= 4
    tensors use affine arithmetic only when the subgraph also contains a
    dynamic `(1, 16, 8, 128)` `DEQUANTIZE`
    (`_DYNAMIC_4D_AFFINE_DEQUANTIZE_TRIGGER_SHAPE`).

  Args:
    x: Quantized input tensor of `DEQUANTIZE`.
    out: Floating output tensor of `DEQUANTIZE`.
    params: Validated quantization parameters of `x`.
    ctx: Optional lowering context used for caching the subgraph scan.

  Returns:
    `True` if `DEQUANTIZE` should be lowered to explicit affine arithmetic.
  """
  if x.is_constant or x.is_subgraph_input:
    return False
  if ElementType(out.element_type) == ElementType.FLOAT32:
    return True
  shape = common.shape(x)
  if not (
      isinstance(params, quantization.QuantParams)
      and params.per_tensor
      and bool(shape)
      and shape[-1] not in quantization.SINGLE_AXIS_PER_TENSOR_WIDTHS
  ):
    return False
  if len(shape) <= 3:
    return True
  return _has_dynamic_4d_affine_trigger(x.subgraph, ctx)


def translate_dequantize(ctx: LoweringContext, op: ir.Op) -> Value:
  """DEQUANTIZE: quantized (or float16) storage to a floating result."""
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  if not common.is_floating(out):
    raise ValueError(
        f"DEQUANTIZE: output {common.describe(out)} must be FLOAT32 or"
        f" FLOAT16, got {common.type_name(out)}."
    )
  target = dtypes.numpy_dtype(out.element_type)
  if common.is_floating(x):
    # TFLite's DEQUANTIZE of float16 weights: a plain conversion.
    return common.cast_to(ctx.value(x), ElementType(out.element_type))
  if not common.is_quantized_storage(x):
    raise UnsupportedConfigurationError(
        f"DEQUANTIZE: input {common.describe(x)} is {common.type_name(x)}"
        " without quantization parameters; DEQUANTIZE takes quantized or"
        " FLOAT16 tensors (use CAST for plain conversions)."
    )
  params = _checked_params("DEQUANTIZE", x, "quantized input")
  storage = ElementType(x.element_type)
  if x.is_constant and ctx.options.lowering("DEQUANTIZE") == "materialize":
    dequantized = quantization.dequantize_array(
        dtypes.constant_array(x), params, target
    )
    return coreai_adapter.constant(dequantized)
  value = ctx.value(x)
  if storage not in _SHIFT_SCALE_STORAGE_TYPES and isinstance(
      params, quantization.BlockwiseParams
  ):
    raise UnsupportedConfigurationError(
        f"DEQUANTIZE: block-wise quantized {storage.name} storage"
        f" ({common.describe(x)}) is not supported; CoreAI's"
        " blockwise_shift_scale takes INT2, INT4, INT8 or UINT8."
    )
  use_blockwise_shift_scale = ctx.options.lowering(
      "DEQUANTIZE"
  ) == "blockwise_shift_scale" or (
      x.is_constant and "DEQUANTIZE" not in ctx.options.lowerings
  )
  return quantization.dequantize(
      value,
      storage,
      params,
      target,
      # Constant byte-wide weights default to blockwise_shift_scale so CoreAI
      # keeps weights compressed and fuses them into consumers on ANE; dynamic
      # activations keep the lowering choice.
      blockwise_shift_scale=(
          use_blockwise_shift_scale and storage in _SHIFT_SCALE_STORAGE_TYPES
      ),
      affine_arithmetic=_use_affine_arithmetic_dequantize(
          x, out, params, ctx=ctx
      ),
  )


def translate_quantize(ctx: LoweringContext, op: ir.Op) -> Value:
  """QUANTIZE: floating values (or re-quantized integers) to storage.

  Divides by the scale, rounds half away from zero (`std::round`), adds the
  zero point and saturates to the storage range, like TFLite's reference
  `AffineQuantize`.

  Args:
    ctx: The lowering context.
    op: The `QUANTIZE` operator.

  Returns:
    The quantized integer value.
  """
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  if not common.is_quantized_storage(out):
    raise ValueError(
        f"QUANTIZE: output {common.describe(out)} must be a quantized integer"
        f" tensor, got {common.type_name(out)}"
        f"{'' if out.quantization is None else ' with parameters'}."
    )
  out_params = _checked_params("QUANTIZE", out, "quantized output")
  value = ctx.value(x)
  if common.is_quantized_storage(x):
    value = quantization.dequantize(
        value,
        x.element_type,
        _checked_params("QUANTIZE", x, "quantized input"),
        _REQUANTIZE_DTYPE,
    )
  elif not common.is_floating(x):
    raise UnsupportedConfigurationError(
        f"QUANTIZE: input {common.describe(x)} is {common.type_name(x)}"
        " without quantization parameters; QUANTIZE takes floating or"
        " quantized tensors."
    )
  return quantization.quantize(value, out.element_type, out_params)


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "DEQUANTIZE": common.register(
        translate_dequantize,
        layout_class=LayoutClass.AGNOSTIC,
        natively_quantized=True,
    ),
    "QUANTIZE": common.register(
        translate_quantize,
        layout_class=LayoutClass.AGNOSTIC,
        natively_quantized=True,
    ),
}
