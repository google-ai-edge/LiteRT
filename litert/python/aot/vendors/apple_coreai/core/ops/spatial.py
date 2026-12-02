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

"""Helpers shared by the spatial (NCHW) operator translators.

After the layout pass every `LayoutClass.SPATIAL` operator consumes and
produces rank-four NCHW tensors, and its weights are in the CoreAI layout
(see the invariants in `lowering`). TFLite's padding schemes stay the
translators' job: CoreAI convolutions and poolings take no padding, so
`SAME` padding becomes an explicit `pad` computed here exactly like TFLite's
`ComputePaddingHeightWidth`.
"""

from collections.abc import Sequence
import dataclasses

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
Value = coreai_adapter.Value

SAME = schema_fb.Padding.SAME
VALID = schema_fb.Padding.VALID

_PADDING_NAMES = {SAME: "SAME", VALID: "VALID"}


@dataclasses.dataclass(frozen=True)
class Window:
  """A 2-D sliding window over the H and W axes.

  Attributes:
    kernel: `(KH, KW)`.
    stride: `(SH, SW)`.
    dilation: `(DH, DW)`.
  """

  kernel: tuple[int, int]
  stride: tuple[int, int]
  dilation: tuple[int, int] = (1, 1)

  @property
  def effective_kernel(self) -> tuple[int, int]:
    """The dilated kernel extent per axis."""
    return (
        (self.kernel[0] - 1) * self.dilation[0] + 1,
        (self.kernel[1] - 1) * self.dilation[1] + 1,
    )


def positive(operator: str, name: str, value: int) -> int:
  """Returns `value` as an int, which must be at least one.

  Args:
    operator: The operator name, for diagnostics.
    name: The option or attribute name, for diagnostics.
    value: The integer value to validate.

  Returns:
    `value` converted to `int`.

  Raises:
    ValueError: If the value is smaller than one.
  """
  number = int(value)
  if number < 1:
    raise ValueError(f"{operator}: {name} must be at least 1, got {number}.")
  return number


def nchw_shape(
    operator: str, tensor: ir.Tensor, role: str
) -> tuple[int, int, int, int]:
  """The `(N, C, H, W)` shape of a rank-four data tensor.

  Args:
    operator: The operator name, for diagnostics.
    tensor: The rank-four NCHW tensor.
    role: Role description (e.g., `"input"`, `"output"`), for diagnostics.

  Returns:
    The `(n, c, h, w)` extents of `tensor`.

  Raises:
    ValueError: If the tensor is not rank four.
  """
  shape = common.shape(tensor)
  if len(shape) != 4:
    raise ValueError(
        f"{operator}: {role} {common.describe(tensor)} must be a rank-4 NCHW"
        f" tensor (as left by the layout pass), got shape {list(shape)}."
    )
  n, c, h, w = shape
  return n, c, h, w


def padding_name(padding: int) -> str:
  """`"SAME"`, `"VALID"` or the raw value."""
  return _PADDING_NAMES.get(padding, str(padding))


def axis_padding(
    operator: str,
    padding: int,
    size: int,
    effective_kernel: int,
    stride: int,
) -> tuple[int, int]:
  """TFLite's `(before, after)` padding of one spatial axis.

  Args:
    operator: The operator name, for diagnostics.
    padding: `Padding.SAME` or `Padding.VALID`.
    size: Input extent along the axis.
    effective_kernel: Dilated kernel extent along the axis.
    stride: Stride along the axis.

  Returns:
    The padding before and after the data; `after` gets the odd element.

  Raises:
    common.UnsupportedConfigurationError: For unknown padding schemes.
    ValueError: If a VALID window does not fit the input.
  """
  if padding == SAME:
    out = -(-size // stride)
    total = max((out - 1) * stride + effective_kernel - size, 0)
    return total // 2, total - total // 2
  if padding == VALID:
    if effective_kernel > size:
      raise ValueError(
          f"{operator}: a VALID window of extent {effective_kernel} does not"
          f" fit an input extent of {size}."
      )
    return 0, 0
  raise common.UnsupportedConfigurationError(
      f"{operator}: padding {padding_name(padding)} is not supported."
  )


def output_size(
    padding: int, size: int, effective_kernel: int, stride: int
) -> int:
  """TFLite's output extent of a window along one axis."""
  if padding == SAME:
    return -(-size // stride)
  return (size - effective_kernel) // stride + 1


def window_padding(
    operator: str, padding: int, height: int, width: int, window: Window
) -> tuple[int, int, int, int]:
  """`(top, bottom, left, right)` padding of a window over `H x W`."""
  kh, kw = window.effective_kernel
  top, bottom = axis_padding(operator, padding, height, kh, window.stride[0])
  left, right = axis_padding(operator, padding, width, kw, window.stride[1])
  return top, bottom, left, right


def pad_hw(value: Value, pads: Sequence[int], fill: float | int = 0) -> Value:
  """Pads the H and W axes of an NCHW value with a constant.

  Args:
    value: The NCHW value.
    pads: `(top, bottom, left, right)`.
    fill: The padding value, in `value`'s element type (`-inf` allowed for
      floating types).

  Returns:
    The padded value (`value` itself when nothing is padded).
  """
  if not any(pads):
    return value
  dtype = dtypes.numpy_dtype_of(coreai_adapter.dtype_of(value))
  return ca.pad(
      value,
      common.uint32_vector([0, 0, 0, 0, *pads]),
      coreai_adapter.constant(np.array(fill, dtype=dtype)),
      "constant",
  )


def uint32_pair(values: Sequence[int]) -> np.ndarray:
  """A `(H, W)` pair as the `uint32` array CoreAI window operands take."""
  return np.array(list(values), dtype=np.uint32)


def _axis_valid_counts(
    size: int, kernel: int, stride: int, before: int, out: int
) -> np.ndarray:
  """Number of unpadded elements under each window position along one axis."""
  start = np.arange(out) * stride - before
  return np.minimum(start + kernel, size) - np.maximum(start, 0)


def valid_counts(
    height: int,
    width: int,
    window: Window,
    pads: Sequence[int],
    out_shape: tuple[int, int],
) -> np.ndarray:
  """Number of non-padding elements under each window position.

  TFLite's average pooling divides by this count (padding is excluded).

  Args:
    height: Unpadded input height.
    width: Unpadded input width.
    window: The pooling window (dilation 1).
    pads: `(top, bottom, left, right)`.
    out_shape: `(OH, OW)`.

  Returns:
    A `float64` array of shape `(OH, OW)`.
  """
  top, _, left, _ = pads
  rows = _axis_valid_counts(
      height, window.kernel[0], window.stride[0], top, out_shape[0]
  )
  columns = _axis_valid_counts(
      width, window.kernel[1], window.stride[1], left, out_shape[1]
  )
  return np.outer(rows, columns).astype(np.float64)


def check_output(
    operator: str, out: ir.Tensor, expected: tuple[int, ...]
) -> None:
  """Checks the IR output shape against the one the options imply.

  Args:
    operator: The operator name, for diagnostics.
    out: The output tensor to validate.
    expected: Expected NCHW shape implied by the operator options.

  Raises:
    ValueError: On a mismatch.
  """
  actual = common.shape(out)
  if actual != tuple(expected):
    raise ValueError(
        f"{operator}: output {common.describe(out)} has shape {list(actual)}"
        f" but the operator's options imply {list(expected)} (NCHW)."
    )
