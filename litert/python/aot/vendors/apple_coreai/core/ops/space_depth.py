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

"""Block rearrangements: SPACE_TO_DEPTH and DEPTH_TO_SPACE.

Both are `LayoutClass.SPATIAL` and see NCHW tensors after the layout pass,
with TFLite's channel packing kept: block channel `(by * b + bx) * C + c`
("DCR": depth-column-row, block row major). Rearrangements are written as
two rank-five transposes rather than one rank-six transpose, which the
Apple Neural Engine may fail to allocate.

DEPTH_TO_SPACE has a `composite` lowering (`CompilerOptions.lowerings`): the
`pixel_shuffle` composite (`PIXEL_SHUFFLE_COMPOSITE`), whose contract is
PyTorch's `pixel_shuffle` with channels packed `c * b * b + by * b + bx`
("CRD"). The translator converts TFLite's DCR packing to CRD with an explicit
channel permutation in front of the composite. This permutation stays local
to the translator on purpose (instead of an IR pass that reorders the
producer's filters): it is correct whatever produces the operand (runtime,
dequantized, block-wise or grouped weights, graph inputs), it needs no new
IR vocabulary for "CRD-packed" tensors that every other pass would have to
respect, and it is a pure `reshape` / `transpose` of the producer's result,
which the CoreAI compiler can fold into a constant convolution filter.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import spatial
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
Value = coreai_adapter.Value

PIXEL_SHUFFLE_COMPOSITE = "pixel_shuffle"
"""Name of the composite DEPTH_TO_SPACE emits under the `composite` lowering.

Attributes: `upscale_factor` (the block size). Input: `[N, C * b * b, H, W]`
with CRD channel packing; output `[N, C, H * b, W * b]`.
"""


def _permute(value: Value, shape: Sequence[int], perm: Sequence[int]) -> Value:
  """Reshapes `value` to `shape` and transposes it by `perm`."""
  return ca.transpose(
      common.reshape(value, shape), np.array(list(perm), dtype=np.uint32)
  )


def _block_size(ctx: LoweringContext, op: ir.Op) -> int:
  return spatial.positive(
      ctx.op_name(op), "block_size", ctx.builtin_options(op).blockSize
  )


def _operands(
    ctx: LoweringContext, op: ir.Op
) -> tuple[ir.Tensor, ir.Tensor, tuple[int, int, int, int], int]:
  """Validates a block rearrangement; returns input, output, shape, block."""
  name = ctx.op_name(op)
  (x,) = common.check_inputs(ctx, op, 1)
  out = common.single_output(ctx, op)
  common.require_same_type(name, [x, out])
  return x, out, spatial.nchw_shape(name, x, "input"), _block_size(ctx, op)


def translate_space_to_depth(ctx: LoweringContext, op: ir.Op) -> Value:
  """SPACE_TO_DEPTH on NCHW data, packing blocks as TFLite does (DCR)."""
  x, out, (n, c, height, width), b = _operands(ctx, op)
  if height % b or width % b:
    raise ValueError(
        f"SPACE_TO_DEPTH: spatial dimensions {height}x{width} are not"
        f" divisible by the block size {b}."
    )
  oh, ow = height // b, width // b
  spatial.check_output("SPACE_TO_DEPTH", out, (n, c * b * b, oh, ow))
  value = ctx.value(x)
  if b == 1:
    return value
  # [N, C, H, OW, bx] -> [N, bx, C, H, OW]
  value = _permute(value, (n, c, height, ow, b), (0, 4, 1, 2, 3))
  # [N, bx*C, OH, by, OW] -> [N, by, bx*C, OH, OW]
  value = _permute(value, (n, b * c, oh, b, ow), (0, 3, 1, 2, 4))
  return common.reshape(value, (n, c * b * b, oh, ow))


def _depth_to_space(value: Value, b: int, block_major: bool) -> Value:
  """Unpacks `[N, b*b*C, H, W]` into `[N, C, H*b, W*b]`.

  Args:
    value: The NCHW value.
    b: The block size.
    block_major: Whether channels are packed DCR (`(by*b + bx)*C + c`, TFLite)
      rather than CRD (`c*b*b + by*b + bx`, PyTorch).

  Returns:
    The rearranged value.
  """
  n, channels, height, width = coreai_adapter.shape_of(value)
  c = channels // (b * b)
  if block_major:
    # [N, by, bx, C*H, W] -> [N, by, C*H, W, bx]
    value = _permute(value, (n, b, b, c * height, width), (0, 1, 3, 4, 2))
    # [N, by, C, H, W*b] -> [N, C, H, by, W*b]
    value = _permute(value, (n, b, c, height, width * b), (0, 2, 3, 1, 4))
  else:
    # [N, C*by, bx, H, W] -> [N, C*by, H, W, bx]
    value = _permute(value, (n, c * b, b, height, width), (0, 1, 3, 4, 2))
    # [N, C, by, H, W*b] -> [N, C, H, by, W*b]
    value = _permute(value, (n, c, b, height, width * b), (0, 1, 3, 2, 4))
  return common.reshape(value, (n, c, height * b, width * b))


def _dcr_to_crd(value: Value, b: int) -> Value:
  """Repacks channels from `(by*b + bx)*C + c` to `c*b*b + by*b + bx`."""
  n, channels, height, width = coreai_adapter.shape_of(value)
  c = channels // (b * b)
  if c == 1:
    return value
  value = _permute(value, (n, b * b, c, height, width), (0, 2, 1, 3, 4))
  return common.reshape(value, (n, channels, height, width))


def translate_depth_to_space(ctx: LoweringContext, op: ir.Op) -> Value:
  """DEPTH_TO_SPACE on NCHW data with TFLite's (DCR) channel packing."""
  x, out, (n, channels, height, width), b = _operands(ctx, op)
  if channels % (b * b):
    raise ValueError(
        f"DEPTH_TO_SPACE: {channels} input channels are not divisible by the"
        f" squared block size {b * b}."
    )
  spatial.check_output(
      "DEPTH_TO_SPACE", out, (n, channels // (b * b), height * b, width * b)
  )
  value = ctx.value(x)
  if b == 1:
    return value
  if ctx.options.lowering("DEPTH_TO_SPACE") != "composite":
    return _depth_to_space(value, b, block_major=True)

  def body(arguments: Sequence[Value]) -> Value:
    return _depth_to_space(arguments[0], b, block_major=False)

  (result,) = ctx.composite(
      PIXEL_SHUFFLE_COMPOSITE,
      [_dcr_to_crd(value, b)],
      body,
      attributes={"upscale_factor": b},
  )
  return result


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "SPACE_TO_DEPTH": common.register(
        translate_space_to_depth, layout_class=LayoutClass.SPATIAL
    ),
    "DEPTH_TO_SPACE": common.register(
        translate_depth_to_space, layout_class=LayoutClass.SPATIAL
    ),
}
