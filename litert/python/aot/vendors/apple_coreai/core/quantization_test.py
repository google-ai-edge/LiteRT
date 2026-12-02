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

from collections.abc import Callable, Mapping
import pathlib
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType
QuantParams = quantization.QuantParams
BlockwiseParams = quantization.BlockwiseParams
Value = coreai_adapter.Value


class QuantParamsTest(googletest.TestCase):

  def test_normalizes_arrays(self):
    params = QuantParams(np.array([[0.5]]), np.array([3]))
    self.assertEqual(params.scales.dtype, np.float32)
    self.assertEqual(params.scales.shape, (1,))
    self.assertEqual(params.zero_points.dtype, np.int64)
    self.assertTrue(params.per_tensor)
    self.assertTrue(params.has_zero_points)
    self.assertFalse(params.scales.flags.writeable)

  def test_copies_inputs(self):
    scales = np.array([0.5, 1.0], np.float32)
    params = QuantParams(scales, [0, 0], 1)
    scales[0] = 7.0
    np.testing.assert_array_equal(params.scales, [0.5, 1.0])

  def test_per_axis(self):
    params = QuantParams([0.5, 1.0], [0, 0], 1)
    self.assertFalse(params.per_tensor)
    self.assertFalse(params.has_zero_points)
    self.assertEqual(params.quantized_dimension, 1)

  def test_validation(self):
    with self.assertRaisesRegex(ValueError, "at least one scale"):
      QuantParams([], [])
    with self.assertRaisesRegex(ValueError, "2 scales but 1 zero points"):
      QuantParams([0.5, 1.0], [0])
    with self.assertRaisesRegex(ValueError, "non-negative"):
      QuantParams([0.5], [0], -1)

  def test_check_shape(self):
    QuantParams([0.5], [0]).check_shape((4, 1))
    QuantParams([0.5, 1.0, 2.0], [0, 0, 0], 1).check_shape((2, 3))
    QuantParams([0.5, 1.0, 2.0], [0, 0, 0], 1).check_shape((2, -1))
    with self.assertRaisesRegex(
        ValueError, "3 scales for quantized dimension 1 of size 1"
    ):
      QuantParams([0.5, 1.0, 2.0], [0, 0, 0], 1).check_shape((3, 1))
    with self.assertRaisesRegex(ValueError, "out of range for rank 1"):
      QuantParams([0.5, 1.0], [0, 0], 1).check_shape((2,))


class BlockwiseParamsTest(googletest.TestCase):

  def test_defaults_and_shapes(self):
    params = BlockwiseParams(np.ones((2, 3)), None, 4)
    self.assertEqual(params.zero_points.shape, (2, 3))
    self.assertFalse(params.has_zero_points)
    self.assertEqual(params.block_shape((2, 12)), (2, 3))
    scales, zero_points = params.shaped((2, 12))
    self.assertEqual(scales.shape, (2, 3))
    self.assertEqual(zero_points.dtype, np.int64)

  def test_flat_scales_are_reshaped(self):
    params = BlockwiseParams(np.arange(6.0), np.arange(6), 2)
    self.assertTrue(params.has_zero_points)
    scales, zero_points = params.shaped((3, 4))
    np.testing.assert_array_equal(scales, [[0, 1], [2, 3], [4, 5]])
    np.testing.assert_array_equal(zero_points, [[0, 1], [2, 3], [4, 5]])

  def test_validation(self):
    with self.assertRaisesRegex(ValueError, "non-empty scales"):
      BlockwiseParams(np.float32(1.0), None, 2)
    with self.assertRaisesRegex(ValueError, "zero points have shape"):
      BlockwiseParams(np.ones((2, 2)), np.zeros(3), 2)
    with self.assertRaisesRegex(ValueError, "block_size must be positive"):
      BlockwiseParams(np.ones(2), None, 0)
    params = BlockwiseParams(np.ones((2, 2)), None, 4)
    with self.assertRaisesRegex(ValueError, "rank >= 1"):
      params.block_shape(())
    with self.assertRaisesRegex(ValueError, "not a multiple"):
      params.block_shape((2, 6))
    with self.assertRaisesRegex(ValueError, "4 scales are given"):
      params.block_shape((3, 8))


class ParamsFromTest(googletest.TestCase):

  def test_none(self):
    self.assertIsNone(quantization.params_from(None))

  def test_per_tensor(self):
    params = quantization.params_from(ir.PerTensorQuantization(0.25, -3))
    assert isinstance(params, QuantParams)
    np.testing.assert_array_equal(params.scales, [0.25])
    np.testing.assert_array_equal(params.zero_points, [-3])
    self.assertEqual(params.quantized_dimension, 0)

  def test_per_channel(self):
    params = quantization.params_from(
        ir.PerChannelQuantization(np.array([0.5, 0.25]), np.array([1, 2]), 1)
    )
    assert isinstance(params, QuantParams)
    np.testing.assert_array_equal(params.scales, [0.5, 0.25])
    np.testing.assert_array_equal(params.zero_points, [1, 2])
    self.assertEqual(params.quantized_dimension, 1)

  def test_per_channel_without_zero_points(self):
    params = quantization.params_from(
        ir.PerChannelQuantization(
            np.array([0.5, 0.25, 1.0]), np.zeros(0, np.int64), 0
        )
    )
    assert isinstance(params, QuantParams)
    np.testing.assert_array_equal(params.zero_points, [0, 0, 0])

  def test_rejects_other_objects(self):
    not_quantization: Any = (0.5, 0)
    with self.assertRaisesRegex(TypeError, "Not an IR quantization"):
      quantization.params_from(not_quantization)


class ParamsOfTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.model = ir.Model.create()
    self.subgraph = self.model.add_subgraph("main")

  def test_unquantized(self):
    tensor = self.subgraph.add_tensor(
        shape=(2,), element_type=ElementType.INT8, name="x"
    )
    self.assertIsNone(quantization.params_of(tensor))
    self.assertFalse(quantization.is_quantized(tensor))

  def test_per_tensor(self):
    tensor = self.subgraph.add_tensor(
        shape=(2,),
        element_type=ElementType.INT8,
        name="x",
        quantization=ir.PerTensorQuantization(0.5, 1),
    )
    self.assertTrue(quantization.is_quantized(tensor))
    params = quantization.params_of(tensor)
    assert isinstance(params, QuantParams)
    np.testing.assert_allclose(params.scales, [0.5])

  def test_per_channel_scale_count_must_match_the_dimension(self):
    # The IR setters reject such parameters; a loaded model can carry them.
    builder = tflite_model_builder.ModelBuilder()
    filter_index = builder.add_constant(
        "filter",
        np.zeros((4, 1), np.int8),
        quantization_parameters=tflite_model_builder.quantization(
            [0.5, 0.25, 1.0], 0, 1
        ),
    )
    builder.mark_output(filter_index)
    tensor = builder.build().subgraphs[0].tensors[filter_index]
    with self.assertRaisesRegex(
        ValueError, r"'filter'.*3 scales for quantized dimension 1 of size 1"
    ):
      quantization.params_of(tensor)

  def test_blockwise(self):
    scales = self.subgraph.add_tensor(
        shape=(2, 2),
        element_type=ElementType.FLOAT16,
        name="scales",
        weights=np.array([[0.5, 1.0], [2.0, 4.0]], np.float16).tobytes(),
    )
    zero_points = self.subgraph.add_tensor(
        shape=(2, 2),
        element_type=ElementType.INT8,
        name="zero_points",
        weights=np.array([[0, 1], [-1, 2]], np.int8).tobytes(),
    )
    tensor = self.subgraph.add_tensor(
        shape=(2, 8),
        element_type=ElementType.INT4,
        name="weights",
        quantization=ir.BlockWiseQuantization(scales, zero_points, 4),
    )
    params = quantization.params_of(tensor)
    assert isinstance(params, BlockwiseParams)
    self.assertEqual(params.block_size, 4)
    np.testing.assert_array_equal(params.scales, [[0.5, 1.0], [2.0, 4.0]])
    np.testing.assert_array_equal(params.zero_points, [[0, 1], [-1, 2]])

  def test_blockwise_scales_must_be_constant(self):
    scales = self.subgraph.add_tensor(
        shape=(2, 2), element_type=ElementType.FLOAT32, name="scales"
    )
    tensor = self.subgraph.add_tensor(
        shape=(2, 8),
        element_type=ElementType.INT4,
        name="weights",
        quantization=ir.BlockWiseQuantization(scales, None, 4),
    )
    with self.assertRaisesRegex(
        quantization.UnsupportedQuantizationError,
        "'weights'.*scales must be a constant",
    ):
      quantization.params_of(tensor)


class BroadcastParamTest(googletest.TestCase):

  def test_scalar(self):
    self.assertEqual(
        quantization.broadcast_param(np.array([0.5]), 3, 0).shape, ()
    )
    self.assertEqual(
        quantization.broadcast_param(
            np.array([0.5]), 3, 0, full_rank=True
        ).shape,
        (1, 1, 1),
    )
    self.assertEqual(
        quantization.broadcast_param(
            np.array([0.5]), 0, 0, full_rank=True
        ).shape,
        (),
    )

  def test_per_axis(self):
    self.assertEqual(
        quantization.broadcast_param(np.arange(3.0), 4, 2).shape, (1, 1, 3, 1)
    )

  def test_axis_out_of_range(self):
    with self.assertRaisesRegex(ValueError, "out of range"):
      quantization.broadcast_param(np.arange(3.0), 2, 2)


class HostArrayTest(googletest.TestCase):

  def test_round_half_away_from_zero(self):
    np.testing.assert_array_equal(
        quantization.round_half_away_from_zero(
            [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49999997, 2.4, -2.6]
        ),
        [1, 2, 3, -1, -2, -3, 0, 2, -3],
    )

  def test_dequantize_per_tensor(self):
    result = quantization.dequantize_array(
        np.array([-1, 1, 3], dtype=np.int8),
        QuantParams([0.5], [1]),
        np.float32,
    )
    np.testing.assert_array_equal(result, [-1.0, 0.0, 1.0])
    self.assertEqual(result.dtype, np.float32)

  def test_dequantize_per_axis(self):
    result = quantization.dequantize_array(
        np.array([[1, 2], [3, 4]], dtype=np.int8),
        QuantParams([1.0, 10.0], [0, 1], 1),
        np.float16,
    )
    np.testing.assert_array_equal(result, [[1.0, 10.0], [3.0, 30.0]])
    self.assertEqual(result.dtype, np.float16)

  def test_dequantize_blockwise(self):
    params = BlockwiseParams([[1.0, 10.0]], [[0, 1]], 2)
    result = quantization.dequantize_array(
        np.array([[1, 2, 3, 4]], dtype=np.int8), params, np.float32
    )
    np.testing.assert_array_equal(result, [[1.0, 2.0, 20.0, 30.0]])

  def test_dequantize_requires_floating_target(self):
    with self.assertRaisesRegex(ValueError, "floating dtype"):
      quantization.dequantize_array(
          np.zeros(1, np.int8), QuantParams([1.0], [0]), np.int32
      )

  def test_dequantize_wide_storage_to_float16(self):
    result = quantization.dequantize_array(
        np.array([[150000, -100000, 400000]], dtype=np.int32),
        QuantParams([1e-6, 2e-6, 5e-7], [0, 0, 0], 1),
        np.float16,
    )
    self.assertEqual(result.dtype, np.float16)
    np.testing.assert_allclose(result, [[0.15, -0.2, 0.2]], rtol=1e-3)

  def test_dequantize_rejects_mismatched_scale_count(self):
    with self.assertRaisesRegex(ValueError, "2 scales for quantized dimension"):
      quantization.dequantize_array(
          np.zeros((1, 3), np.int8),
          QuantParams([1.0, 2.0], [0, 0], 0),
          np.float32,
      )

  def test_quantize_rounds_half_away_from_zero_and_saturates(self):
    result = quantization.quantize_array(
        np.array([0.25, 0.75, -1000.0, 1000.0], np.float32),
        QuantParams([0.5], [0]),
        ElementType.INT8,
    )
    np.testing.assert_array_equal(result, [1, 2, -128, 127])
    self.assertEqual(result.dtype, np.int8)
    int4 = quantization.quantize_array(
        np.array([100.0], np.float32), QuantParams([1.0], [0]), ElementType.INT4
    )
    np.testing.assert_array_equal(int4, [7])


class LoweringTest(parameterized.TestCase):
  """Compiles each lowering and checks its numerics on the host runtime."""

  def _run(
      self,
      x: np.ndarray,
      build: Callable[[Value], Mapping[str, Value]],
  ) -> dict[str, np.ndarray]:
    outputs, _ = self._run_with_text(x, build)
    return outputs

  def _run_with_text(
      self,
      x: np.ndarray,
      build: Callable[[Value], Mapping[str, Value]],
  ) -> tuple[dict[str, np.ndarray], str]:
    """Like `_run`, also returning the module text as authored."""
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main",
          [
              coreai_adapter.PortSpec(
                  "x", x.shape, dtypes.facade_dtype_from_numpy(x.dtype)
              )
          ],
      )
      with graph.block():
        graph.set_outputs(build(graph.arguments[0]))
      text = coreai_adapter.module_text(scope.module)
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    return coreai_adapter.run_asset(path, "main", {"x": x}), text

  def test_floating_value_is_cast(self):
    def build(x):
      same = quantization.dequantize(x, ElementType.FLOAT32, None, np.float32)
      self.assertIs(same, x)
      half = quantization.dequantize(x, ElementType.FLOAT32, None, np.float16)
      self.assertEqual(coreai_adapter.dtype_of(half), ca.float16)
      return {"y": ca.cast(half, ca.float32)}

    outputs = self._run(np.array([1.5, -2.0], np.float32), build)
    np.testing.assert_array_equal(outputs["y"], [1.5, -2.0])

  def test_unquantized_integer_is_cast(self):
    values = np.array([-7, 0, 9], np.int32)

    def build(x):
      y = quantization.dequantize(
          coreai_adapter.constant(values), ElementType.INT32, None, np.float32
      )
      return {"y": ca.broadcasting_add(y, x)}

    outputs = self._run(np.zeros(3, np.float32), build)
    np.testing.assert_array_equal(outputs["y"], values)

  @parameterized.named_parameters(
      ("int8_per_tensor", ElementType.INT8, [[-128, 0, 127]], [0.5], [1], 0),
      (
          "int8_per_axis",
          ElementType.INT8,
          [[-128, 0, 127], [1, 2, 3]],
          [0.5, 2.0],
          [1, -1],
          0,
      ),
      (
          "int8_per_axis_last",
          ElementType.INT8,
          [[-128, 0, 127], [1, 2, 3]],
          [0.5, 2.0, 0.25],
          [0, 0, 4],
          1,
      ),
      ("uint8_per_tensor", ElementType.UINT8, [[0, 128, 255]], [0.1], [128], 0),
      (
          "int16_per_tensor",
          ElementType.INT16,
          [[-32768, 0, 32767]],
          [1 / 32768],
          [0],
          0,
      ),
      (
          "int32_per_axis",
          ElementType.INT32,
          [[100, -200]],
          [0.01, 0.5],
          [0, 0],
          1,
      ),
      ("int4_per_tensor", ElementType.INT4, [[-8, -1, 0, 7]], [0.25], [1], 0),
      (
          "int4_per_axis",
          ElementType.INT4,
          [[-8, -1, 0, 7], [1, 2, 3, 4]],
          [0.5, 1.0, 2.0, 4.0],
          [0, 1, -1, 2],
          1,
      ),
      ("int2_per_tensor", ElementType.INT2, [[-2, -1, 0, 1]], [1.5], [-1], 0),
  )
  def test_dequantize(self, element_type, values, scales, zero_points, axis):
    values = np.array(values, dtype=dtypes.numpy_dtype(element_type))
    params = QuantParams(scales, zero_points, axis)
    expected = quantization.dequantize_array(values, params, np.float32)

    def build(x):
      stored = dtypes.make_array_constant(values, element_type)
      y = quantization.dequantize(stored, element_type, params, np.float32)
      self.assertEqual(coreai_adapter.dtype_of(y), ca.float32)
      self.assertEqual(coreai_adapter.shape_of(y), values.shape)
      return {"y": ca.broadcasting_add(y, x)}

    outputs = self._run(np.zeros(values.shape, np.float32), build)
    np.testing.assert_allclose(outputs["y"], expected, rtol=1e-6, atol=1e-6)

  @parameterized.named_parameters(
      ("int8", ElementType.INT8, [[-128, 0, 127, 5], [1, 2, 3, -4]]),
      ("int4", ElementType.INT4, [[-8, 0, 7, 5], [1, 2, 3, -4]]),
  )
  def test_dequantize_blockwise(self, element_type, values):
    values = np.array(values, dtype=np.int8)
    params = BlockwiseParams([[0.5, 2.0], [0.25, 4.0]], [[1, 0], [-1, 2]], 2)
    expected = quantization.dequantize_array(values, params, np.float32)

    def build(x):
      y = quantization.dequantize(
          dtypes.make_array_constant(values, element_type),
          element_type,
          params,
          np.float32,
      )
      return {"y": ca.broadcasting_add(y, x)}

    outputs = self._run(np.zeros(values.shape, np.float32), build)
    np.testing.assert_allclose(outputs["y"], expected, rtol=1e-6)

  def test_dequantize_through_blockwise_shift_scale(self):
    values = np.array([[-128, 0, 127], [1, 2, 3]], dtype=np.int8)
    params = QuantParams([0.5, 2.0], [1, -1], 0)
    expected = quantization.dequantize_array(values, params, np.float32)

    def build(x):
      y = quantization.dequantize(
          dtypes.make_array_constant(values, ElementType.INT8),
          ElementType.INT8,
          params,
          np.float32,
          blockwise_shift_scale=True,
      )
      return {"y": ca.broadcasting_add(y, x)}

    outputs, text = self._run_with_text(
        np.zeros(values.shape, np.float32), build
    )
    np.testing.assert_allclose(outputs["y"], expected, rtol=1e-6)
    self.assertIn("coreai.blockwise_shift_scale", text)
    self.assertNotIn("coreai.dequantize", text)

  def test_dequantize_to_float16(self):
    values = np.array([-128, 0, 127], dtype=np.int8)

    def build(x):
      y = quantization.dequantize(
          dtypes.make_array_constant(values, ElementType.INT8),
          ElementType.INT8,
          QuantParams([0.5], [1]),
          np.float16,
      )
      self.assertEqual(coreai_adapter.dtype_of(y), ca.float16)
      return {"y": ca.cast(ca.broadcasting_add(y, x), ca.float32)}

    outputs = self._run(np.zeros(values.shape, np.float16), build)
    np.testing.assert_allclose(outputs["y"], [-64.5, -0.5, 63.0])

  def test_dequantize_affine_arithmetic_and_single_axis_expansion(self):
    values = np.arange(-32, 32, dtype=np.int8).reshape(1, 64)
    params = QuantParams([0.25], [2])
    expected = quantization.dequantize_array(values, params, np.float16)

    def build_affine(x):
      y = quantization.dequantize(
          dtypes.make_array_constant(values, ElementType.INT8),
          ElementType.INT8,
          params,
          np.float16,
          affine_arithmetic=True,
      )
      self.assertEqual(coreai_adapter.dtype_of(y), ca.float16)
      return {"y": ca.cast(ca.broadcasting_add(y, x), ca.float32)}

    def build_single_axis(x):
      y = quantization.dequantize(
          dtypes.make_array_constant(values, ElementType.INT8),
          ElementType.INT8,
          params,
          np.float16,
      )
      self.assertEqual(coreai_adapter.dtype_of(y), ca.float16)
      return {"y": ca.cast(ca.broadcasting_add(y, x), ca.float32)}

    for builder in (build_affine, build_single_axis):
      outputs = self._run(np.zeros(values.shape, np.float16), builder)
      np.testing.assert_allclose(outputs["y"], expected, rtol=1e-3)

  @parameterized.named_parameters(
      ("head_norm_width", 64, True),
      ("mlp_width", 3072, True),
      ("narrow_width", 32, False),
      ("wide_width", 4096, False),
  )
  def test_per_tensor_dequantize_axes(self, width, single_axis):
    # See `SINGLE_AXIS_PER_TENSOR_WIDTHS`: only these widths repeat the
    # per-tensor scale along the last axis and dequantize along that axis.
    values = (np.arange(2 * width) % 256 - 128).astype(np.int8)
    values = values.reshape(2, width)
    params = QuantParams([0.25], [2])
    expected = quantization.dequantize_array(values, params, np.float16)

    def build(x):
      y = quantization.dequantize(
          dtypes.make_array_constant(values, ElementType.INT8),
          ElementType.INT8,
          params,
          np.float16,
      )
      return {"y": ca.cast(ca.broadcasting_add(y, x), ca.float32)}

    outputs, text = self._run_with_text(
        np.zeros(values.shape, np.float16), build
    )
    np.testing.assert_allclose(outputs["y"], expected, rtol=1e-3)
    if single_axis:
      # Scale, zero point and offset of shape `(width,)`; `axes = 1`.
      operands = (
          f"tensor<{width}xf16>, tensor<{width}xsi8>, tensor<{width}xf16>,"
          " tensor<si32>)"
      )
      axes = "dense<1> : tensor<si32>"
    else:
      # Scalar scale, zero point and offset; `axes = [0, 1]`.
      operands = "tensor<f16>, tensor<si8>, tensor<f16>, tensor<2xsi32>)"
      axes = "dense<[0, 1]> : tensor<2xsi32>"
    self.assertIn(
        f": (tensor<2x{width}xsi8>, {operands} -> tensor<2x{width}xf16>", text
    )
    self.assertEqual(text.count("coreai.dequantize"), 1)
    self.assertIn(axes, text)

  def test_dequantize_large_int2_constant_stored_as_int4(self):
    # `dtypes.constant_storage_type` emits such constants as `si4`; the
    # zero points must follow the value's dtype.
    count = dtypes.INT2_TO_INT4_MIN_ELEMENTS
    values = (np.arange(count) % 4 - 2).astype(np.int8).reshape(1, count)
    params = QuantParams([0.5], [1])
    expected = quantization.dequantize_array(values, params, np.float32)

    def build(x):
      stored = dtypes.make_array_constant(
          values, dtypes.constant_storage_type(ElementType.INT2, count)
      )
      self.assertEqual(coreai_adapter.dtype_of(stored), ca.int4)
      y = quantization.dequantize(stored, ElementType.INT2, params, np.float32)
      return {"y": ca.broadcasting_add(y, x)}

    outputs = self._run(np.zeros(values.shape, np.float32), build)
    np.testing.assert_allclose(outputs["y"], expected, rtol=1e-6)

  @parameterized.named_parameters(
      ("without_zero_points", [0, 0, 0], [[0.15, -0.2, 0.2]], False),
      ("with_zero_points", [50000, 0, -100000], [[0.1, -0.2, 0.25]], False),
      ("blockwise_shift_scale_flag", [0, 0, 0], [[0.15, -0.2, 0.2]], True),
  )
  def test_dequantize_int32_bias_to_float16(
      self, zero_points, expected, blockwise_shift_scale
  ):
    # A quantized convolution's bias: codes beyond float16's range (65504)
    # with scales `x_scale * w_scale` below its normal range (~6.1e-5).
    values = np.array([[150000, -100000, 400000]], dtype=np.int32)
    params = QuantParams([1e-6, 2e-6, 5e-7], zero_points, 1)

    def build(x):
      y = quantization.dequantize(
          coreai_adapter.constant(values),
          ElementType.INT32,
          params,
          np.float16,
          blockwise_shift_scale=blockwise_shift_scale,
      )
      self.assertEqual(coreai_adapter.dtype_of(y), ca.float16)
      return {"y": ca.cast(ca.broadcasting_add(y, x), ca.float32)}

    outputs, text = self._run_with_text(
        np.zeros(values.shape, np.float16), build
    )
    np.testing.assert_allclose(outputs["y"], expected, rtol=1e-3)
    # Wide storage ignores `blockwise_shift_scale` (float32 arithmetic).
    self.assertNotIn("blockwise_shift_scale", text)
    self.assertNotIn("coreai.dequantize", text)

  def test_dequantize_rejects_mismatched_scale_count(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (3, 1), ca.int16)]
      )
      with graph.block():
        with self.assertRaisesRegex(
            ValueError, "3 scales for quantized dimension 1 of size 1"
        ):
          quantization.dequantize(
              graph.arguments[0],
              ElementType.INT16,
              QuantParams([0.5, 1.0, 2.0], [0, 0, 0], 1),
              np.float32,
          )
        graph.set_outputs({"y": graph.arguments[0]})

  def test_dequantize_rejects_integer_target(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (1,), ca.int8)]
      )
      with graph.block():
        with self.assertRaisesRegex(ValueError, "floating dtype"):
          quantization.dequantize(
              graph.arguments[0],
              ElementType.INT8,
              QuantParams([0.5], [0]),
              np.int32,
          )
        graph.set_outputs({"y": graph.arguments[0]})

  @parameterized.named_parameters(
      (
          "int8_per_tensor",
          ElementType.INT8,
          [[-100.0, 0.3, 0.2, 1000.0]],
          QuantParams([0.5], [1]),
          [[-128, 2, 1, 127]],
      ),
      (
          "int8_per_axis",
          ElementType.INT8,
          [[-100.0, 0.3], [0.2, 1000.0]],
          QuantParams([0.5, 2.0], [1, 0], 1),
          [[-128, 0], [1, 127]],
      ),
      (
          "uint8_per_tensor",
          ElementType.UINT8,
          [[-100.0, 0.3, 0.2, 1000.0]],
          QuantParams([0.1], [128]),
          [[0, 131, 130, 255]],
      ),
      (
          "int16_per_tensor",
          ElementType.INT16,
          [[-2.0, 0.3, 0.2, 2.0]],
          QuantParams([1 / 32768], [0]),
          [[-32768, 9830, 6554, 32767]],
      ),
      (
          "int32_per_axis",
          ElementType.INT32,
          [[12.34, -0.3]],
          QuantParams([0.01, 0.5], [5, 0], 1),
          [[1239, -1]],
      ),
      (
          "int4_per_tensor",
          ElementType.INT4,
          [[-100.0, 0.3, 0.2, 1000.0]],
          QuantParams([0.5], [1]),
          [[-8, 2, 1, 7]],
      ),
      (
          "int8_blockwise",
          ElementType.INT8,
          [[1.0, 2.0, 30.0, -2000.0]],
          BlockwiseParams([[0.5, 10.0]], [[0, 1]], 2),
          [[2, 4, 4, -128]],
      ),
  )
  def test_quantize(self, element_type, values, params, expected):
    values = np.array(values, dtype=np.float32)

    def build(x):
      q = quantization.quantize(x, element_type, params)
      self.assertEqual(
          coreai_adapter.dtype_of(q), dtypes.facade_dtype(element_type)
      )
      self.assertEqual(coreai_adapter.shape_of(q), values.shape)
      return {"y": ca.cast(q, ca.float32)}

    outputs = self._run(values, build)
    np.testing.assert_array_equal(outputs["y"], np.array(expected, np.float32))
    np.testing.assert_array_equal(
        quantization.quantize_array(values, params, element_type), expected
    )

  @parameterized.named_parameters(
      ("int8", ElementType.INT8, QuantParams([0.5], [0]), (0, 0)),
      ("int8_zero_point", ElementType.INT8, QuantParams([0.5], [3]), (3, 3)),
      ("uint8", ElementType.UINT8, QuantParams([0.5], [128]), (128, 128)),
      (
          "int8_per_axis",
          ElementType.INT8,
          QuantParams([0.5, 0.5], [0, 1], 0),
          (0, 1),
      ),
      ("int16", ElementType.INT16, QuantParams([0.5], [0]), (0, 0)),
      ("int4", ElementType.INT4, QuantParams([0.5], [0]), (0, 0)),
      (
          "int8_blockwise",
          ElementType.INT8,
          BlockwiseParams([[0.5], [0.5]], [[0], [-1]], 7),
          (0, -1),
      ),
  )
  def test_quantize_rounds_ties_away_from_zero(
      self, element_type, params, row_zero_points
  ):
    # TFLite's reference AffineQuantize rounds with std::round: ties go away
    # from zero (0.5 -> 1, -2.5 -> -3), not to the nearest even integer.
    values = np.array(
        [[0.25, 0.75, 1.25, -0.25, -0.75, -1.25, 0.3]] * 2, np.float32
    )
    away = np.array([1, 2, 3, -1, -2, -3, 1])
    expected = away + np.array(row_zero_points).reshape(2, 1)
    np.testing.assert_array_equal(
        quantization.quantize_array(values, params, element_type), expected
    )

    def build(x):
      q = quantization.quantize(x, element_type, params)
      return {"y": ca.cast(q, ca.float32)}

    outputs = self._run(values, build)
    np.testing.assert_array_equal(outputs["y"], expected)

  def test_quantize_to_floating_type_casts(self):
    def build(x):
      half = quantization.quantize(x, ElementType.FLOAT16, None)
      self.assertEqual(coreai_adapter.dtype_of(half), ca.float16)
      self.assertIs(
          quantization.quantize(half, ElementType.FLOAT16, None), half
      )
      return {"y": ca.cast(half, ca.float32)}

    outputs = self._run(np.array([1.5, -2.0], np.float32), build)
    np.testing.assert_array_equal(outputs["y"], [1.5, -2.0])

  def test_quantize_to_unquantized_integer_casts(self):
    def build(x):
      y = quantization.quantize(x, ElementType.INT32, None)
      self.assertEqual(coreai_adapter.dtype_of(y), ca.int32)
      return {"y": ca.cast(y, ca.float32)}

    outputs = self._run(np.array([3.0, -2.0], np.float32), build)
    np.testing.assert_array_equal(outputs["y"], [3.0, -2.0])

  def test_quantize_requires_floating_value(self):
    params = QuantParams([0.5], [0])
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main",
          [
              coreai_adapter.PortSpec("x", (1,), ca.int32),
              coreai_adapter.PortSpec("q", (1,), ca.int8),
          ],
      )
      x, q = graph.arguments
      with graph.block():
        with self.assertRaisesRegex(ValueError, "floating value"):
          quantization.quantize(x, ElementType.INT8, params)
        # A value already in the storage type counts as quantized.
        self.assertIs(quantization.quantize(q, ElementType.INT8, params), q)
        graph.set_outputs({"y": x})

  @parameterized.named_parameters(
      # In float16, 7 / (1 / 3000) rounds to 21008 (float16 values in
      # [16384, 32768) are 16 apart).
      ("int16", ElementType.INT16, 1 / 3000, [7.0, -11.0, 100.0, -100.0]),
      # In float16, 2 / 2**-20 overflows (float16 ends at 65504).
      ("int32", ElementType.INT32, 2.0**-20, [1.0, 2.0, -2.0, 0.3, 100.0]),
  )
  def test_quantize_float16_to_wide_storage(
      self, element_type, scale, values
  ):
    # Under FP16 the value is float16; storage wider than a byte is quantized
    # in float32.
    values = np.array([values], np.float16)
    params = QuantParams([scale], [0])
    expected = quantization.quantize_array(
        values.astype(np.float32), params, element_type
    )

    def build(x):
      q = quantization.quantize(x, element_type, params)
      self.assertEqual(
          coreai_adapter.dtype_of(q), dtypes.facade_dtype(element_type)
      )
      return {"y": q}

    outputs = self._run(values, build)
    np.testing.assert_array_equal(outputs["y"], expected)


if __name__ == "__main__":
  googletest.main()
