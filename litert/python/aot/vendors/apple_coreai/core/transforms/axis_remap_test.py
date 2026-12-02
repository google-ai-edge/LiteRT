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

"""Tests of the builtin axis remaps."""

from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import axis_remap
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ElementType = ir.ElementType
ModelBuilder = tflite_model_builder.ModelBuilder

NCHW = (0, 3, 1, 2)
SHAPE = (1, 4, 5, 6)


def _op(
    name: str,
    constants: dict[int, np.ndarray],
    *,
    options: Any = None,
    data: tuple[int, ...] = (0,),
    num_inputs: int | None = None,
    runtime: tuple[int, ...] = (),
) -> ir.Op:
  """A single-operator model; returns the operator.

  Args:
    name: The operator.
    constants: Input position to constant values.
    options: Builtin options.
    data: Positions of rank-four data inputs.
    num_inputs: Number of inputs (default: up to the last given position).
    runtime: Positions of runtime int32 vector inputs.

  Returns:
    The single `ir.Op` in the built subgraph.
  """
  builder = ModelBuilder()
  count = num_inputs or max([*constants, *data, *runtime]) + 1
  inputs = []
  for position in range(count):
    if position in constants:
      inputs.append(builder.add_constant(f"c{position}", constants[position]))
    elif position in runtime:
      inputs.append(builder.add_input(f"r{position}", (4,), ElementType.INT32))
    else:
      inputs.append(builder.add_input(f"x{position}", SHAPE))
  y = builder.add_output("y", SHAPE)
  builder.add_operator(name, inputs, [y], options)
  return builder.build().subgraph(0).ops[0]


def _values(op: ir.Op, position: int) -> np.ndarray:
  return ir_utils.constant_array(op.inputs[position])


def _options(op: ir.Op) -> Any:
  options = op.builtin_options
  assert options is not None
  return options


def _reducer(keep_dims: bool) -> schema_fb.ReducerOptionsT:
  options = schema_fb.ReducerOptionsT()
  options.keepDims = keep_dims
  return options


def _apply(name: str, op: ir.Op) -> None:
  remap = axis_remap.BUILTIN_REMAPS[name]
  assert remap.check(op) is None, remap.check(op)
  remap.apply(op, NCHW)


class OptionAxisTest(googletest.TestCase):

  def test_concatenation(self):
    options = schema_fb.ConcatenationOptionsT()
    options.axis = -1
    options.fusedActivationFunction = 1
    op = _op("CONCATENATION", {}, options=options, num_inputs=2)
    remap = axis_remap.BUILTIN_REMAPS["CONCATENATION"]
    self.assertIsNone(remap.data_inputs)
    self.assertIsNone(remap.check(op))
    remap.apply(op, NCHW)
    self.assertEqual(_options(op).axis, 1)
    self.assertEqual(_options(op).fusedActivationFunction, 1)

  def test_gather(self):
    builder = ModelBuilder()
    x = builder.add_input("x", SHAPE)
    indices = builder.add_constant("indices", np.array([0, 2], np.int32))
    y = builder.add_output("y", (1, 4, 2, 6))
    options = schema_fb.GatherOptionsT()
    options.axis = 2
    builder.add_operator("GATHER", [x, indices], [y], options)
    op = builder.build().subgraph(0).ops[0]
    _apply("GATHER", op)
    self.assertEqual(_options(op).axis, 3)

  def test_gather_rejections(self):
    builder = ModelBuilder()
    x = builder.add_input("x", SHAPE)
    indices = builder.add_constant("indices", np.zeros((2, 2), np.int32))
    y = builder.add_output("y", (1, 4, 2, 2, 6))
    options = schema_fb.GatherOptionsT()
    options.axis = 2
    builder.add_operator("GATHER", [x, indices], [y], options)
    op = builder.build().subgraph(0).ops[0]
    self.assertIn(
        "rank-one indices",
        str(axis_remap.BUILTIN_REMAPS["GATHER"].check(op)),
    )
    options.batchDims = 1
    op.set_builtin_options(options)
    self.assertIn(
        "batch_dims", str(axis_remap.BUILTIN_REMAPS["GATHER"].check(op))
    )

  def test_missing_or_bad_axis_option(self):
    op = _op("CONCATENATION", {}, num_inputs=2)
    self.assertIn(
        "no axis option",
        str(axis_remap.BUILTIN_REMAPS["CONCATENATION"].check(op)),
    )
    options = schema_fb.ConcatenationOptionsT()
    options.axis = 7
    op.set_builtin_options(options)
    self.assertIn(
        "out of range",
        str(axis_remap.BUILTIN_REMAPS["CONCATENATION"].check(op)),
    )


class AxisConstantTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("sum_keep", "SUM", [1, 2], True, [2, 3], ()),
      ("mean_drop", "MEAN", [1], False, [2], (1,)),
      ("reduce_max_negative", "REDUCE_MAX", [-1], False, [1], (3,)),
      ("reduce_min", "REDUCE_MIN", [3, 0], False, [1, 0], (0, 3)),
      ("reduce_prod", "REDUCE_PROD", [2], True, [3], ()),
  )
  def test_reductions(self, name, axes, keep_dims, expected, dropped):
    op = _op(name, {1: np.array(axes, np.int32)}, options=_reducer(keep_dims))
    remap = axis_remap.BUILTIN_REMAPS[name]
    assert remap.dropped_axes is not None
    self.assertEqual(remap.dropped_axes(op), dropped)
    _apply(name, op)
    np.testing.assert_array_equal(_values(op, 1), expected)
    self.assertEqual(op.inputs[1].element_type, ElementType.INT32)
    self.assertEqual(op.inputs[1].name, "c1/nchw")

  def test_reduce_any_and_all_are_registered(self):
    for name in ("REDUCE_ANY", "REDUCE_ALL"):
      self.assertIs(
          axis_remap.BUILTIN_REMAPS[name], axis_remap.BUILTIN_REMAPS["SUM"]
      )

  def test_arg_max_drops_its_axis(self):
    op = _op("ARG_MAX", {1: np.array([3], np.int64)})
    remap = axis_remap.BUILTIN_REMAPS["ARG_MAX"]
    assert remap.dropped_axes is not None
    self.assertEqual(remap.dropped_axes(op), (3,))
    _apply("ARG_MAX", op)
    np.testing.assert_array_equal(_values(op, 1), [1])
    self.assertEqual(op.inputs[1].element_type, ElementType.INT64)

  @parameterized.named_parameters(
      ("arg_min", "ARG_MIN", 1, np.array(2, np.int32), 3),
      ("reverse", "REVERSE_V2", 1, np.array([1, 3], np.int32), [2, 1]),
      ("cumsum", "CUMSUM", 1, np.array(1, np.int32), 2),
      ("split_v", "SPLIT_V", 2, np.array(3, np.int32), 1),
  )
  def test_axis_operand(self, name, position, axis, expected):
    constants: dict[int, np.ndarray] = {position: axis}
    if name == "SPLIT_V":
      constants[1] = np.array([3, 3], np.int32)
    op = _op(name, constants)
    _apply(name, op)
    np.testing.assert_array_equal(_values(op, position), expected)
    self.assertEqual(_values(op, position).shape, np.shape(axis))

  def test_split_axis_is_input_zero(self):
    builder = ModelBuilder()
    axis = builder.add_constant("axis", np.array(3, np.int32))
    x = builder.add_input("x", SHAPE)
    y0 = builder.add_output("y0", (1, 4, 5, 3))
    y1 = builder.add_output("y1", (1, 4, 5, 3))
    options = schema_fb.SplitOptionsT()
    options.numSplits = 2
    builder.add_operator("SPLIT", [axis, x], [y0, y1], options)
    op = builder.build().subgraph(0).ops[0]
    remap = axis_remap.BUILTIN_REMAPS["SPLIT"]
    self.assertEqual(remap.data_inputs, (1,))
    _apply("SPLIT", op)
    np.testing.assert_array_equal(_values(op, 0), 1)

  def test_runtime_and_out_of_range_axes_are_rejected(self):
    op = _op("SUM", {}, runtime=(1,), options=_reducer(True))
    self.assertIn(
        "not a constant", str(axis_remap.BUILTIN_REMAPS["SUM"].check(op))
    )
    op = _op("SUM", {1: np.array([4], np.int32)}, options=_reducer(True))
    self.assertIn(
        "out of range", str(axis_remap.BUILTIN_REMAPS["SUM"].check(op))
    )

  def test_shared_axis_constant_is_not_modified(self):
    builder = ModelBuilder()
    x = builder.add_input("x", SHAPE)
    axes = builder.add_constant("axes", np.array([1], np.int32))
    y = builder.add_output("y", (1, 1, 5, 6))
    z = builder.add_output("z", (1,), ElementType.INT32)
    builder.add_operator("SUM", [x, axes], [y], _reducer(True))
    builder.add_operator("RELU", [axes], [z])
    model = builder.build()
    op = model.subgraph(0).ops[0]
    _apply("SUM", op)
    np.testing.assert_array_equal(_values(op, 1), [2])
    relu = model.subgraph(0).ops[1]
    np.testing.assert_array_equal(_values(relu, 0), [1])
    model.validate()


class VectorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("pad", "PAD"), ("padv2", "PADV2"), ("mirror_pad", "MIRROR_PAD")
  )
  def test_paddings(self, name):
    paddings = np.array([[0, 0], [1, 2], [3, 4], [5, 6]], np.int32)
    constants: dict[int, np.ndarray] = {1: paddings}
    if name == "PADV2":
      constants[2] = np.array(0.5, np.float32)
    op = _op(name, constants)
    _apply(name, op)
    np.testing.assert_array_equal(
        _values(op, 1), [[0, 0], [5, 6], [1, 2], [3, 4]]
    )
    if name == "PADV2":
      np.testing.assert_array_equal(_values(op, 2), 0.5)

  def test_slice_and_tile(self):
    op = _op(
        "SLICE",
        {
            1: np.array([0, 1, 2, 3], np.int32),
            2: np.array([1, -1, 2, 3], np.int32),
        },
    )
    _apply("SLICE", op)
    np.testing.assert_array_equal(_values(op, 1), [0, 3, 1, 2])
    np.testing.assert_array_equal(_values(op, 2), [1, 3, -1, 2])
    op = _op("TILE", {1: np.array([1, 2, 3, 4], np.int64)})
    _apply("TILE", op)
    np.testing.assert_array_equal(_values(op, 1), [1, 4, 2, 3])

  def test_strided_slice(self):
    options = schema_fb.StridedSliceOptionsT()
    options.beginMask = 0b0010  # H
    options.endMask = 0b1000  # C
    op = _op(
        "STRIDED_SLICE",
        {
            1: np.array([0, 1, 2, 3], np.int32),
            2: np.array([1, 4, 5, 6], np.int32),
            3: np.array([1, 1, 2, 1], np.int32),
        },
        options=options,
    )
    _apply("STRIDED_SLICE", op)
    np.testing.assert_array_equal(_values(op, 1), [0, 3, 1, 2])
    np.testing.assert_array_equal(_values(op, 2), [1, 6, 4, 5])
    np.testing.assert_array_equal(_values(op, 3), [1, 1, 1, 2])
    self.assertEqual(_options(op).beginMask, 0b0100)
    self.assertEqual(_options(op).endMask, 0b0010)

  @parameterized.named_parameters(
      ("ellipsis", "ellipsisMask"),
      ("new_axis", "newAxisMask"),
      ("shrink", "shrinkAxisMask"),
  )
  def test_strided_slice_rejections(self, mask):
    options = schema_fb.StridedSliceOptionsT()
    setattr(options, mask, 1)
    op = _op(
        "STRIDED_SLICE",
        {position: np.zeros(4, np.int32) for position in (1, 2, 3)},
        options=options,
    )
    self.assertIn(
        mask, str(axis_remap.BUILTIN_REMAPS["STRIDED_SLICE"].check(op))
    )

  def test_vector_shape_and_runtime_rejections(self):
    op = _op("TILE", {1: np.array([1, 2], np.int32)})
    self.assertIn("shape", str(axis_remap.BUILTIN_REMAPS["TILE"].check(op)))
    op = _op("TILE", {}, runtime=(1,))
    self.assertIn(
        "not a constant", str(axis_remap.BUILTIN_REMAPS["TILE"].check(op))
    )

  def test_permute_mask(self):
    self.assertEqual(axis_remap.permute_mask(0b1000, NCHW), 0b0010)
    self.assertEqual(axis_remap.permute_mask(0b0001, NCHW), 0b0001)
    self.assertEqual(axis_remap.permute_mask(0b0110, NCHW), 0b1100)


class RemapForTest(googletest.TestCase):

  def test_override_and_builtin(self):
    def translate(ctx, op):
      del ctx, op

    custom = registry_lib.AxisRemap(
        check=lambda op: None, apply=lambda op, perm: None
    )
    with_override = registry_lib.OpRegistration(translate, axis_remap=custom)
    without = registry_lib.OpRegistration(translate)
    self.assertIs(axis_remap.remap_for("SUM", with_override), custom)
    self.assertIs(
        axis_remap.remap_for("SUM", without), axis_remap.BUILTIN_REMAPS["SUM"]
    )
    self.assertIsNone(axis_remap.remap_for("SOFTMAX", without))
    self.assertIsNone(axis_remap.remap_for("SOFTMAX", None))


if __name__ == "__main__":
  googletest.main()
