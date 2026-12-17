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

from absl.testing import parameterized

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import layout

Layout = layout.Layout


class LayoutTest(parameterized.TestCase):

  @parameterized.parameters(
      (Layout.NHWC, Layout.NCHW, (0, 3, 1, 2)),
      (Layout.NCHW, Layout.NHWC, (0, 2, 3, 1)),
      (Layout.NHWC, Layout.NHWC, (0, 1, 2, 3)),
      (Layout.NCHW, Layout.NCHW, (0, 1, 2, 3)),
  )
  def test_permutation(self, source, target, expected):
    self.assertEqual(layout.permutation(source, target), expected)

  def test_permutations_are_inverse_of_each_other(self):
    forward = layout.permutation(Layout.NHWC, Layout.NCHW)
    backward = layout.permutation(Layout.NCHW, Layout.NHWC)
    self.assertEqual(layout.inverse_permutation(forward), backward)
    self.assertEqual(layout.inverse_permutation(backward), forward)

  def test_inverse_permutation_rejects_non_permutation(self):
    with self.assertRaisesRegex(ValueError, "Not a permutation"):
      layout.inverse_permutation((0, 0, 1, 2))

  def test_permute_shape(self):
    self.assertEqual(
        layout.permute_shape((1, 8, 9, 3), Layout.NHWC, Layout.NCHW),
        (1, 3, 8, 9),
    )
    self.assertEqual(
        layout.permute_shape((1, 3, 8, 9), Layout.NCHW, Layout.NHWC),
        (1, 8, 9, 3),
    )

  def test_permute_shape_requires_rank_four(self):
    with self.assertRaisesRegex(ValueError, "rank-4"):
      layout.permute_shape((1, 2, 3), Layout.NHWC, Layout.NCHW)


if __name__ == "__main__":
  googletest.main()
