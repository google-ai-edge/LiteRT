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

"""Rank-four activation layouts and the permutations between them.

Only rank-four tensors carry a layout. This module is pure bookkeeping (no
SDK or IR dependency): operator emitters use it to translate permutations
(e.g. `TRANSPOSE`) and the layout pass uses it to rewrite tensor shapes and
axis attributes when it moves spatial operators to NCHW.
"""

from collections.abc import Sequence
import enum

RANK = 4
"""The only tensor rank that has a layout."""

IDENTITY = (0, 1, 2, 3)


class Layout(enum.Enum):
  """Axis order of a rank-four activation tensor."""

  NHWC = "nhwc"
  NCHW = "nchw"


_PERMUTATIONS: dict[tuple[Layout, Layout], tuple[int, int, int, int]] = {
    (Layout.NHWC, Layout.NCHW): (0, 3, 1, 2),
    (Layout.NCHW, Layout.NHWC): (0, 2, 3, 1),
}


def permutation(source: Layout, target: Layout) -> tuple[int, int, int, int]:
  """Returns the transpose permutation taking `source` order to `target`.

  Element `i` of the result is the source axis that becomes target axis `i`,
  i.e. `target_shape[i] == source_shape[permutation[i]]`.

  Args:
    source: Layout of the tensor as it is.
    target: Layout the tensor should have.

  Returns:
    A 4-tuple of axis indices mapping `source` axes into `target` order.
  """
  if source == target:
    return IDENTITY
  return _PERMUTATIONS[(source, target)]


def inverse_permutation(perm: Sequence[int]) -> tuple[int, ...]:
  """Returns the permutation that undoes `perm`."""
  if sorted(perm) != list(range(len(perm))):
    raise ValueError(f"Not a permutation: {tuple(perm)}")
  inverse = [0] * len(perm)
  for position, axis in enumerate(perm):
    inverse[axis] = position
  return tuple(inverse)


def permute_shape(
    shape: Sequence[int], source: Layout, target: Layout
) -> tuple[int, ...]:
  """Reorders a rank-four `shape` from `source` to `target` layout."""
  if len(shape) != RANK:
    raise ValueError(f"Expected a rank-{RANK} shape, got {tuple(shape)}.")
  return tuple(shape[axis] for axis in permutation(source, target))
