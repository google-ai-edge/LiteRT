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

"""Matrix products: FULLY_CONNECTED and BATCH_MATMUL.

Both compute in the floating type the IR declares (quantized models reach
them with explicitly dequantized operands, so weights may be computed at
runtime) and have two lowerings (`CompilerOptions.lowerings`):

*   `matmul` (default): `broadcasting_batch_matmul`;
*   `conv`: a 1x1 `conv2d` over `[rows, K, 1, 1]`, which maps matrix products
    with a shared right-hand side onto the convolution engines. BATCH_MATMUL
    falls back to `matmul` (with a warning) when its right-hand side has
    non-trivial batch dimensions.

Weights are rearranged with runtime `transpose` / `reshape` operations, which
CoreAI folds for constants, so compressed weights stay compressed.
Both are layout boundaries (`LayoutClass.OPAQUE`).
"""

from collections.abc import Mapping, Sequence
import math

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value

# `FullyConnectedOptionsWeightsFormat.DEFAULT`; the shuffled int8 format is a
# TFLite-kernel storage detail without a CoreAI equivalent.
_WEIGHTS_FORMAT_DEFAULT = 0


def _swap_last_two(value: Value) -> Value:
  """Transposes the last two axes of `value`."""
  rank = len(coreai_adapter.shape_of(value))
  perm = [*range(rank - 2), rank - 1, rank - 2]
  return ca.transpose(value, np.array(perm, dtype=np.uint32))


def _conv_matmul(lhs: Value, weight_nk: Value, rows: int) -> Value:
  """`lhs [rows, K] @ weight_nk[N, K]^T` as a 1x1 convolution.

  Args:
    lhs: Left-hand side, reshaped to `[rows, K, 1, 1]` here.
    weight_nk: Right-hand side as `[N, K]` (output features first).
    rows: Number of rows of the flattened left-hand side.

  Returns:
    The `[rows, N]` product.
  """
  n, k = coreai_adapter.shape_of(weight_nk)
  result = ca.conv2d(
      common.reshape(lhs, (rows, k, 1, 1)),
      common.reshape(weight_nk, (n, k, 1, 1)),
      np.array([1, 1], dtype=np.uint32),
      np.array([1, 1], dtype=np.uint32),
      np.array(1, dtype=np.uint32),
  )
  return common.reshape(result, (rows, n))


def _add_bias(
    ctx: LoweringContext, op: ir.Op, result: Value, bias: ir.Tensor
) -> Value:
  """Adds a `[N]` bias along the last axis of `result`."""
  features = coreai_adapter.shape_of(result)[-1]
  if common.shape(bias) != (features,):
    raise ValueError(
        f"{ctx.op_name(op)}: bias {common.describe(bias)} must have shape"
        f" [{features}], got {list(common.shape(bias))}."
    )
  return ca.broadcasting_add(result, ctx.value(bias))


# ---------------------------------------------------------- FULLY_CONNECTED


def translate_fully_connected(ctx: LoweringContext, op: ir.Op) -> Value:
  """FULLY_CONNECTED: `x @ W^T + b` with `W` of shape `[N, K]`.

  The input is flattened to `[elements / K, K]` unless `keep_num_dims` keeps
  its leading dimensions. The fused activation is applied by `lowering`.
  `asymmetric_quantize_inputs` only concerns TFLite's hybrid kernels; inputs
  are already floating here, so the product is computed exactly in the
  declared type.

  Args:
    ctx: Lowering context.
    op: The `FULLY_CONNECTED` operator to lower.

  Returns:
    The lowered CoreAI value before any fused activation.
  """
  inputs = common.check_inputs(ctx, op, 2, 3)
  x, weights = inputs[0], inputs[1]
  bias = inputs[2] if len(inputs) == 3 else None
  out = common.single_output(ctx, op)
  common.require_same_type(
      "FULLY_CONNECTED", [x, weights, out, *([bias] if bias else [])]
  )
  if not common.is_floating(out):
    raise UnsupportedConfigurationError(
        f"FULLY_CONNECTED on {common.type_name(out)} tensors is not"
        " supported; it computes in FLOAT32 or FLOAT16."
    )
  options = common.options_of(op)
  weights_format = int(getattr(options, "weightsFormat", 0))
  if weights_format != _WEIGHTS_FORMAT_DEFAULT:
    raise UnsupportedConfigurationError(
        f"FULLY_CONNECTED: weights_format {weights_format} (shuffled) is not"
        " supported; only the DEFAULT format is."
    )
  weight_shape = common.shape(weights)
  if len(weight_shape) != 2:
    raise ValueError(
        f"FULLY_CONNECTED: weights {common.describe(weights)} must have rank"
        f" 2, got shape {list(weight_shape)}."
    )
  n, k = weight_shape
  input_shape = common.shape(x)
  elements = math.prod(input_shape)
  if not input_shape or k == 0 or elements % k:
    raise ValueError(
        f"FULLY_CONNECTED: an input of shape {list(input_shape)} cannot be"
        f" flattened into rows of K={k} features."
    )
  rows = elements // k
  keep_num_dims = bool(getattr(options, "keepNumDims", False))
  if keep_num_dims:
    if input_shape[-1] != k:
      raise ValueError(
          "FULLY_CONNECTED: keep_num_dims needs the last input dimension"
          f" ({input_shape[-1]}) to equal K={k}."
      )
    output_shape = (*input_shape[:-1], n)
  else:
    output_shape = (rows, n)
  lhs = common.reshape(ctx.value(x), (rows, k))
  weight_value = ctx.value(weights)
  if ctx.options.lowering("FULLY_CONNECTED") == "conv":
    result = _conv_matmul(lhs, weight_value, rows)
  else:
    result = ca.broadcasting_batch_matmul(lhs, _swap_last_two(weight_value))
  if bias is not None:
    result = _add_bias(ctx, op, result, bias)
  return common.reshape(result, output_shape)


# ------------------------------------------------------------- BATCH_MATMUL


def _matrix_shapes(
    lhs_shape: Sequence[int],
    rhs_shape: Sequence[int],
    adj_x: bool,
    adj_y: bool,
) -> tuple[tuple[int, ...], int, int, int]:
  """Batch shape and `(M, K, N)` of a BATCH_MATMUL after adjoints.

  Args:
    lhs_shape: Shape of the left-hand operand.
    rhs_shape: Shape of the right-hand operand.
    adj_x: Whether the last two axes of `lhs` are transposed.
    adj_y: Whether the last two axes of `rhs` are transposed.

  Returns:
    `(batch_shape, m, k, n)` after applying adjoints and broadcasting batch
    dimensions.

  Raises:
    ValueError: On ranks below two, mismatched contraction dimensions or
      batch dimensions that do not broadcast.
  """
  if len(lhs_shape) < 2 or len(rhs_shape) < 2:
    raise ValueError(
        "BATCH_MATMUL operands must have rank 2 or more, got shapes"
        f" {list(lhs_shape)} and {list(rhs_shape)}."
    )
  m, k = lhs_shape[-2:][::-1] if adj_x else lhs_shape[-2:]
  rhs_k, n = rhs_shape[-2:][::-1] if adj_y else rhs_shape[-2:]
  if k != rhs_k:
    raise ValueError(
        f"BATCH_MATMUL: contraction dimensions differ after adjoints: K={k}"
        f" and K={rhs_k}."
    )
  try:
    batch = np.broadcast_shapes(tuple(lhs_shape[:-2]), tuple(rhs_shape[:-2]))
  except ValueError as error:
    raise ValueError(
        f"BATCH_MATMUL: batch dimensions {list(lhs_shape[:-2])} and"
        f" {list(rhs_shape[:-2])} do not broadcast."
    ) from error
  return tuple(batch), int(m), int(k), int(n)


def translate_batch_matmul(ctx: LoweringContext, op: ir.Op) -> Value:
  """BATCH_MATMUL with `adj_x` / `adj_y` and broadcast batch dimensions."""
  lhs, rhs = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("BATCH_MATMUL", [lhs, rhs, out])
  if not common.is_floating(out):
    raise UnsupportedConfigurationError(
        f"BATCH_MATMUL on {common.type_name(out)} tensors is not supported;"
        " it computes in FLOAT32 or FLOAT16."
    )
  options = common.options_of(op)
  adj_x = bool(getattr(options, "adjX", False))
  adj_y = bool(getattr(options, "adjY", False))
  lhs_shape, rhs_shape = common.shape(lhs), common.shape(rhs)
  batch, m, _, n = _matrix_shapes(lhs_shape, rhs_shape, adj_x, adj_y)
  lhs_value = ctx.value(lhs)
  rhs_value = ctx.value(rhs)
  if adj_x:
    lhs_value = _swap_last_two(lhs_value)
  shared_rhs = all(dim == 1 for dim in rhs_shape[:-2])
  if ctx.options.lowering("BATCH_MATMUL") == "conv":
    if shared_rhs:
      # [*batch, M, K] -> [rows, K]; the RHS as [N, K].
      rows = math.prod(batch) * m
      weight_nk = common.reshape(rhs_value, rhs_shape[-2:])
      if not adj_y:
        weight_nk = _swap_last_two(weight_nk)
      result = _conv_matmul(lhs_value, weight_nk, rows)
      return common.reshape(result, (*batch, m, n))
    ctx.warn_once(
        "BATCH_MATMUL",
        "conv_fallback",
        "BATCH_MATMUL: the conv lowering needs a right-hand side without"
        f" batch dimensions (got shape {list(rhs_shape)}); using matmul.",
    )
  if adj_y:
    rhs_value = _swap_last_two(rhs_value)
  return ca.broadcasting_batch_matmul(lhs_value, rhs_value)


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "FULLY_CONNECTED": common.register(
        translate_fully_connected, layout_class=LayoutClass.OPAQUE
    ),
    "BATCH_MATMUL": common.register(
        translate_batch_matmul, layout_class=LayoutClass.OPAQUE
    ),
}
