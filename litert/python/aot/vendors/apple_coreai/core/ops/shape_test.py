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

"""Compile-and-run tests for ops.shape."""

from typing import Any
from unittest import mock
import warnings

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import elementwise
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import shape as shape_ops
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
UnsupportedConfigurationError = common.UnsupportedConfigurationError
quantization = tflite_model_builder.quantization

_REGISTRY = registry.build_registry(
    shape_ops.REGISTRATIONS, elementwise.REGISTRATIONS, quant.REGISTRATIONS
)
_ONE_HOT = op_test_harness.CompilerOptions(
    lowerings={"EMBEDDING_LOOKUP": "one_hot"}
)


def _rng() -> np.random.Generator:
  return np.random.default_rng(42)


def _values(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
  """Distinct test values of `dtype` (floats, integers or booleans)."""
  dtype = np.dtype(dtype)
  if dtype.kind == "f":
    return _rng().standard_normal(shape).astype(dtype)
  if dtype.kind == "b":
    return _rng().integers(0, 2, shape).astype(np.bool_)
  info = np.iinfo(dtype)
  return (
      _rng()
      .integers(max(info.min, -1000), min(info.max, 1000), shape)
      .astype(dtype)
  )


class ShapeTest(op_test_harness.OpTestCase, parameterized.TestCase):

  # ----------------------------------------------------------------- RESHAPE

  @parameterized.named_parameters(
      ("shape_operand", True, (6, 4), ElementType.FLOAT32, np.float32),
      ("infer_minus_one", True, (-1, 8), ElementType.FLOAT16, np.float16),
      ("options_only", False, (2, 12), ElementType.INT32, np.int32),
      ("bool", True, (24,), ElementType.BOOL, np.bool_),
      ("to_rank_four", True, (1, 2, 3, 4), ElementType.FLOAT32, np.float32),
  )
  def test_reshape(self, use_operand, target, element_type, dtype):
    x = _values((2, 3, 4), dtype)
    builder = ModelBuilder()
    inputs = [builder.add_input("x", (2, 3, 4), element_type)]
    options = schema_fb.ReshapeOptionsT()
    options.newShape = list(target)
    if use_operand:
      inputs.append(
          builder.add_constant("shape", np.array(target, dtype=np.int32))
      )
    expected = x.reshape(target)
    y = builder.add_output("y", expected.shape, element_type)
    builder.add_operator("RESHAPE", inputs, [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_reshape_with_runtime_shape_uses_the_output_shape(self):
    x = _values((2, 3), np.float32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2, 3)),
        builder.add_input("shape", (2,), ElementType.INT32),
    ]
    y = builder.add_output("y", (3, 2))
    builder.add_operator("RESHAPE", inputs, [y])
    model = builder.build()
    # Shape inference cannot see a runtime shape; the IR declares the output.
    outputs = self.compile_and_run(
        model,
        _REGISTRY,
        [x, np.array([3, 2], np.int32)],
        infer_shapes=False,
    )
    self.assert_outputs_close(outputs, {"y": x.reshape(3, 2)})

  def test_reshape_to_scalar(self):
    # Without a shape operand or new_shape, TFLite reshapes to a scalar.
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 1))
    y = builder.add_output("y", ())
    builder.add_operator("RESHAPE", [x], [y])
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [np.array([[2.5]], np.float32)]
    )
    self.assert_outputs_close(outputs, {"y": np.float32(2.5)})

  @parameterized.named_parameters(
      ("singleton_moves", (1, 1, 6, 4), (1, 6, 4, 1)),
      ("flatten_to_tokens", (1, 2, 3, 4), (1, 6, 4)),
      ("tokens_to_image", (1, 6, 4), (1, 2, 3, 4)),
  )
  def test_reshape_rank_four(self, in_shape, out_shape):
    x = _values(in_shape, np.float32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", in_shape),
        builder.add_constant("shape", np.array(out_shape, dtype=np.int32)),
    ]
    y = builder.add_output("y", out_shape)
    builder.add_operator("RESHAPE", inputs, [y], schema_fb.ReshapeOptionsT())
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": x.reshape(out_shape)})

  def test_reshape_rejects_wrong_element_count(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    shape = builder.add_constant("shape", np.array([4, 2], dtype=np.int32))
    y = builder.add_output("y", (4, 2))
    builder.add_operator("RESHAPE", [x, shape], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "has 8 elements but the input",
        infer_shapes=False,
    )

  def test_reshape_rejects_two_inferred_dimensions(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    shape = builder.add_constant("shape", np.array([-1, -1], dtype=np.int32))
    y = builder.add_output("y", (3, 2))
    builder.add_operator("RESHAPE", [x, shape], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "at most one -1",
        infer_shapes=False,
    )

  # --------------------------------------------------------------- TRANSPOSE

  @parameterized.named_parameters(
      ("rank3", (2, 3, 4), [2, 0, 1], ElementType.FLOAT32, np.float32),
      ("rank3_f16", (2, 3, 4), [1, 0, 2], ElementType.FLOAT16, np.float16),
      (
          "nhwc_to_nchw",
          (1, 2, 3, 4),
          [0, 3, 1, 2],
          ElementType.FLOAT32,
          np.float32,
      ),
      (
          "nchw_to_nhwc_int32",
          (1, 4, 2, 3),
          [0, 2, 3, 1],
          ElementType.INT32,
          np.int32,
      ),
      ("identity", (1, 2, 3, 4), [0, 1, 2, 3], ElementType.FLOAT32, np.float32),
  )
  def test_transpose(self, shape, perm, element_type, dtype):
    x = _values(shape, dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", shape, element_type),
        builder.add_constant("perm", np.array(perm, dtype=np.int32)),
    ]
    expected = x.transpose(perm)
    y = builder.add_output("y", expected.shape, element_type)
    builder.add_operator("TRANSPOSE", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_transpose_negative_axes(self):
    x = _values((2, 3), np.float32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2, 3)),
        builder.add_constant("perm", np.array([-1, 0], dtype=np.int32)),
    ]
    y = builder.add_output("y", (3, 2))
    builder.add_operator("TRANSPOSE", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": x.T})

  @parameterized.named_parameters(
      (
          "int8_per_tensor",
          ElementType.INT8,
          np.int8,
          quantization(0.5, -3),
          quantization(0.5, -3),
      ),
      (
          "uint8_per_tensor",
          ElementType.UINT8,
          np.uint8,
          quantization(0.1, 128),
          quantization(0.1, 128),
      ),
      # The quantized dimension follows the permuted axis (3 -> 1).
      (
          "int8_per_channel",
          ElementType.INT8,
          np.int8,
          quantization([0.1, 0.2], 0, 3),
          quantization([0.1, 0.2], 0, 1),
      ),
  )
  def test_transpose_moves_quantized_storage(
      self, element_type, dtype, in_params, out_params
  ):
    # Layout TRANSPOSEs may sit on quantized graph ports.
    x = _values((1, 2, 3, 2), dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input(
            "x", (1, 2, 3, 2), element_type, quantization_parameters=in_params
        ),
        builder.add_constant("perm", np.array([0, 3, 1, 2], dtype=np.int32)),
    ]
    y = builder.add_output(
        "y", (1, 2, 2, 3), element_type, quantization_parameters=out_params
    )
    builder.add_operator("TRANSPOSE", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": x.transpose(0, 3, 1, 2)})

  @parameterized.named_parameters(
      ("different_scale", quantization(0.5), quantization(0.25)),
      ("unquantized_output", quantization(0.5), None),
      (
          "unpermuted_channel",
          quantization([0.1, 0.2], 0, 1),
          quantization([0.1, 0.2], 0, 1),
      ),
  )
  def test_transpose_rejects_requantization(self, in_params, out_params):
    builder = ModelBuilder()
    inputs = [
        builder.add_input(
            "x", (2, 2), ElementType.INT8, quantization_parameters=in_params
        ),
        builder.add_constant("perm", np.array([1, 0], dtype=np.int32)),
    ]
    y = builder.add_output(
        "y", (2, 2), ElementType.INT8, quantization_parameters=out_params
    )
    builder.add_operator("TRANSPOSE", inputs, [y])
    self.assert_lowering_fails(
        builder.to_bytes(),
        _REGISTRY,
        UnsupportedConfigurationError,
        "TRANSPOSE: .* must carry the same per-tensor or per-channel"
        " quantization",
    )

  def test_transpose_rejects_dynamic_permutation(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    perm = builder.add_input("perm", (2,), ElementType.INT32)
    y = builder.add_output("y", (3, 2))
    builder.add_operator("TRANSPOSE", [x, perm], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"Operator 0 \(TRANSPOSE\) .* input 1 \(tensor 1 \('perm'\)\) must be a"
        " constant tensor",
        infer_shapes=False,
    )

  def test_transpose_rejects_invalid_permutation(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    perm = builder.add_constant("perm", np.array([0, 0], dtype=np.int32))
    y = builder.add_output("y", (2, 3))
    builder.add_operator("TRANSPOSE", [x, perm], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TRANSPOSE: \[0, 0\] is not a permutation",
        infer_shapes=False,
    )

  # ------------------------------------------------------------------- SLICE

  @parameterized.named_parameters(
      (
          "rank2",
          (4, 6),
          [1, 2],
          [2, -1],
          ElementType.FLOAT32,
          np.float32,
          np.int32,
      ),
      (
          "rank4",
          (1, 4, 6, 3),
          [0, 1, 2, 1],
          [1, 2, -1, 2],
          ElementType.FLOAT16,
          np.float16,
          np.int32,
      ),
      (
          "int32_int64_bounds",
          (5,),
          [1],
          [3],
          ElementType.INT32,
          np.int32,
          np.int64,
      ),
  )
  def test_slice(self, shape, begin, size, element_type, dtype, index_dtype):
    x = _values(shape, dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", shape, element_type),
        builder.add_constant("begin", np.array(begin, dtype=index_dtype)),
        builder.add_constant("size", np.array(size, dtype=index_dtype)),
    ]
    slices = tuple(
        slice(b, None if s == -1 else b + s) for b, s in zip(begin, size)
    )
    expected = x[slices]
    y = builder.add_output("y", expected.shape, element_type)
    builder.add_operator("SLICE", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_slice_dynamic_begin(self):
    x = np.arange(2 * 5 * 3, dtype=np.float32).reshape(2, 5, 3)
    builder = ModelBuilder()
    x_t = builder.add_input("x", x.shape)
    begin_t = builder.add_input("begin", (3,), ElementType.INT32)
    size_t = builder.add_constant("size", np.array([2, 2, 3], dtype=np.int32))
    y = builder.add_output("y", (2, 2, 3))
    builder.add_operator("SLICE", [x_t, begin_t, size_t], [y])
    begin_val = np.array([0, 2, 0], dtype=np.int32)
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [x, begin_val]
    )
    self.assert_outputs_close(outputs, {"y": x[:, 2:4, :]})

  def test_slice_dynamic_begin_rank1_int32(self):
    x = np.arange(32, dtype=np.int32) + 100
    builder = ModelBuilder()
    x_t = builder.add_input("x", (32,), ElementType.INT32)
    begin_t = builder.add_input("begin", (1,), ElementType.INT16)
    size_t = builder.add_constant("size", np.array([1], dtype=np.int32))
    y = builder.add_output("y", (1,), ElementType.INT32)
    builder.add_operator("SLICE", [x_t, begin_t, size_t], [y])
    outputs = self.compile_and_run(
        builder.to_bytes(),
        _REGISTRY,
        [x, np.array([7], dtype=np.int16)],
        infer_shapes=False,
    )
    self.assert_outputs_close(outputs, {"y": np.array([107], dtype=np.int32)})

  def test_slice_rejects_dynamic_size(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    begin = builder.add_constant("begin", np.array([1], dtype=np.int32))
    size = builder.add_input("size", (1,), ElementType.INT32)
    y = builder.add_output("y", (2,))
    builder.add_operator("SLICE", [x, begin, size], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"\(SLICE\) .* input 2 \(tensor 2 \('size'\)\) must be a constant",
        infer_shapes=False,
    )

  def test_slice_rejects_mixed_bound_types(self):
    # TFLite decodes `size` with the dtype of `begin`.
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    begin = builder.add_constant("begin", np.array([1], dtype=np.int32))
    size = builder.add_constant("size", np.array([2], dtype=np.int64))
    y = builder.add_output("y", (2,))
    builder.add_operator("SLICE", [x, begin, size], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"SLICE: size tensor 2 \('size'\) must be INT32, got INT64",
        infer_shapes=False,
    )

  def test_slice_rejects_out_of_range_bounds(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    begin = builder.add_constant("begin", np.array([3], dtype=np.int32))
    size = builder.add_constant("size", np.array([2], dtype=np.int32))
    y = builder.add_output("y", (2,))
    builder.add_operator("SLICE", [x, begin, size], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"SLICE: begin \[3\] and size \[2\] are out of range",
        infer_shapes=False,
    )

  # ---------------------------------------------------- STRIDED_SLICE

  def test_strided_slice_with_strides_and_masks(self):
    x = _values((2, 6, 4), np.float32)
    options = schema_fb.StridedSliceOptionsT()
    options.beginMask = 1  # axis 0: start from 0
    options.endMask = 4  # axis 2: end at dim
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 6, 4))
    begin = builder.add_constant("begin", np.array([99, 1, 1], dtype=np.int32))
    end = builder.add_constant("end", np.array([2, 6, 99], dtype=np.int32))
    strides = builder.add_constant(
        "strides", np.array([1, 2, 1], dtype=np.int32)
    )
    y = builder.add_output("y", (2, 3, 3))
    builder.add_operator(
        "STRIDED_SLICE", [x_t, begin, end, strides], [y], options
    )
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": x[:2, 1:6:2, 1:]})

  def test_strided_slice_with_shrink_and_new_axis(self):
    x = _values((3, 4), np.float32)
    options = schema_fb.StridedSliceOptionsT()
    options.shrinkAxisMask = 1  # shrink axis 0 at index 1
    options.newAxisMask = 2  # insert new axis after shrunk axis 0
    options.beginMask = 4
    options.endMask = 4
    builder = ModelBuilder()
    x_t = builder.add_input("x", (3, 4))
    begin = builder.add_constant("begin", np.array([1, 0, 0], dtype=np.int32))
    end = builder.add_constant("end", np.array([2, 0, 4], dtype=np.int32))
    strides = builder.add_constant(
        "strides", np.array([1, 1, 1], dtype=np.int32)
    )
    y = builder.add_output("y", (1, 4))
    builder.add_operator(
        "STRIDED_SLICE", [x_t, begin, end, strides], [y], options
    )
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": x[1, np.newaxis, :]})

  def test_strided_slice_rejects_negative_stride(self):
    options = schema_fb.StridedSliceOptionsT()
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    begin = builder.add_constant("begin", np.array([3], dtype=np.int32))
    end = builder.add_constant("end", np.array([0], dtype=np.int32))
    strides = builder.add_constant("strides", np.array([-1], dtype=np.int32))
    y = builder.add_output("y", (3,))
    builder.add_operator(
        "STRIDED_SLICE", [x, begin, end, strides], [y], options
    )
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        UnsupportedConfigurationError,
        "STRIDED_SLICE: negative stride -1",
        infer_shapes=False,
    )

  # ---------------------------------------------------- CONCATENATION / PACK

  @parameterized.named_parameters(
      ("float_axis1", ElementType.FLOAT32, np.float32, 1),
      ("float16_negative_axis", ElementType.FLOAT16, np.float16, -1),
      ("int32", ElementType.INT32, np.int32, 0),
      ("bool", ElementType.BOOL, np.bool_, 1),
  )
  def test_concatenation(self, element_type, dtype, axis):
    a = _values((2, 3), dtype)
    b = _values((2, 3), dtype)[::-1].copy()
    builder = ModelBuilder()
    inputs = [
        builder.add_input("a", (2, 3), element_type),
        builder.add_input("b", (2, 3), element_type),
    ]
    expected = np.concatenate([a, b], axis=axis)
    y = builder.add_output("y", expected.shape, element_type)
    concat_options = schema_fb.ConcatenationOptionsT()
    concat_options.axis = axis
    builder.add_operator("CONCATENATION", inputs, [y], concat_options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [a, b])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_concatenation_rank_four_channel_axis(self):
    a = _values((1, 2, 3, 3), np.float32)
    b = _values((1, 5, 3, 3), np.float32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("a", (1, 2, 3, 3)),
        builder.add_input("b", (1, 5, 3, 3)),
        builder.add_constant("c", np.ones((1, 1, 3, 3), np.float32)),
    ]
    y = builder.add_output("y", (1, 8, 3, 3))
    options = schema_fb.ConcatenationOptionsT()
    options.axis = 1
    builder.add_operator("CONCATENATION", inputs, [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [a, b])
    expected = np.concatenate([a, b, np.ones((1, 1, 3, 3))], axis=1)
    self.assert_outputs_close(outputs, {"y": expected})

  def test_concatenation_fused_relu(self):
    a = np.array([[-2.0, 1.0]], np.float32)
    b = np.array([[3.0, -4.0]], np.float32)
    builder = ModelBuilder()
    inputs = [builder.add_input("a", (1, 2)), builder.add_input("b", (1, 2))]
    y = builder.add_output("y", (1, 4))
    options = schema_fb.ConcatenationOptionsT()
    options.axis = 1
    options.fusedActivationFunction = schema_fb.ActivationFunctionType.RELU6
    builder.add_operator("CONCATENATION", inputs, [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [a, b])
    self.assert_outputs_close(outputs, {"y": [[0.0, 1.0, 3.0, 0.0]]})

  def test_concatenation_requantizes_mixed_scales_with_relu(self):
    # The form the precision pass produces for a quantized CONCATENATION
    # whose inputs have different scales.
    a = np.array([[-20, 10], [30, -40]], dtype=np.int8)
    b = np.array([[5, -5], [100, -100]], dtype=np.int8)
    builder = ModelBuilder()
    reals = []
    for name, scale in (("a", 0.1), ("b", 0.05)):
      stored = builder.add_input(
          name,
          (2, 2),
          ElementType.INT8,
          quantization_parameters=quantization(scale),
      )
      real = builder.add_tensor(f"{name}_real", (2, 2))
      builder.add_operator("DEQUANTIZE", [stored], [real])
      reals.append(real)
    joined = builder.add_tensor("joined", (2, 4))
    options = schema_fb.ConcatenationOptionsT()
    options.axis = 1
    options.fusedActivationFunction = schema_fb.ActivationFunctionType.RELU
    builder.add_operator("CONCATENATION", reals, [joined], options)
    y = builder.add_output(
        "y",
        (2, 4),
        ElementType.INT8,
        quantization_parameters=quantization(0.2, -10),
    )
    builder.add_operator("QUANTIZE", [joined], [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [a, b])
    real = np.concatenate([a * 0.1, b * 0.05], axis=1)
    expected = np.clip(np.rint(np.maximum(real, 0) / 0.2) - 10, -128, 127)
    self.assert_outputs_close(
        outputs,
        {"y": expected.astype(np.int8)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_concatenation_tree_splits_wide_inputs(self):
    arrays = [np.full((2, 1, 4), float(i), dtype=np.float32) for i in range(18)]
    builder = ModelBuilder()
    inputs = [builder.add_input(f"x{i}", (2, 1, 4)) for i in range(18)]
    y = builder.add_output("y", (2, 18, 4))
    options = schema_fb.ConcatenationOptionsT()
    options.axis = 1
    builder.add_operator("CONCATENATION", inputs, [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, arrays)
    self.assert_outputs_close(outputs, {"y": np.concatenate(arrays, axis=1)})

  def test_concatenation_rejects_integer_activation(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("a", (2,), ElementType.INT32),
        builder.add_input("b", (2,), ElementType.INT32),
    ]
    y = builder.add_output("y", (4,), ElementType.INT32)
    options = schema_fb.ConcatenationOptionsT()
    options.fusedActivationFunction = schema_fb.ActivationFunctionType.RELU
    builder.add_operator("CONCATENATION", inputs, [y], options)
    self.assert_lowering_fails(
        builder.to_bytes(),
        _REGISTRY,
        UnsupportedConfigurationError,
        "CONCATENATION: fused activation RELU is not supported with INT32",
    )

  def test_concatenation_rejects_mixed_types(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("a", (2,)),
        builder.add_input("b", (2,), ElementType.FLOAT16),
    ]
    y = builder.add_output("y", (4,))
    options = schema_fb.ConcatenationOptionsT()
    builder.add_operator("CONCATENATION", inputs, [y], options)
    self.assert_lowering_fails(
        builder.to_bytes(),
        _REGISTRY,
        ValueError,
        "CONCATENATION: operands and results must share one element type",
    )

  @parameterized.named_parameters(
      ("axis0", 0, ElementType.FLOAT32, np.float32),
      ("axis1_f16", 1, ElementType.FLOAT16, np.float16),
      ("last_int32", -1, ElementType.INT32, np.int32),
  )
  def test_pack_and_unpack_round_trip(self, axis, element_type, dtype):
    parts = [_values((2, 3), dtype) + i for i in range(4)]
    stacked = np.stack(parts, axis=axis)
    builder = ModelBuilder()
    inputs = [
        builder.add_input(f"p{i}", (2, 3), element_type) for i in range(4)
    ]
    packed = builder.add_tensor("packed", stacked.shape, element_type)
    pack_options = schema_fb.PackOptionsT()
    pack_options.axis = axis
    pack_options.valuesCount = 4
    builder.add_operator("PACK", inputs, [packed], pack_options)
    unpack_options = schema_fb.UnpackOptionsT()
    unpack_options.axis = axis
    unpack_options.num = 4
    outputs_indices = [
        builder.add_output(f"u{i}", (2, 3), element_type) for i in range(4)
    ]
    builder.add_operator("UNPACK", [packed], outputs_indices, unpack_options)
    packed_out = builder.add_output("packed_out", stacked.shape, element_type)
    reshape_options = schema_fb.ReshapeOptionsT()
    reshape_options.newShape = list(stacked.shape)
    builder.add_operator("RESHAPE", [packed], [packed_out], reshape_options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, parts)
    expected = {f"u{i}": part for i, part in enumerate(parts)}
    expected["packed_out"] = stacked
    self.assert_outputs_close(outputs, expected)

  def test_unpack_rank_four(self):
    x = _values((2, 3, 4, 5), np.float32)
    builder = ModelBuilder()
    inp = builder.add_input("x", (2, 3, 4, 5))
    options = schema_fb.UnpackOptionsT()
    options.axis = 1
    options.num = 3
    outs = [builder.add_output(f"u{i}", (2, 4, 5)) for i in range(3)]
    builder.add_operator("UNPACK", [inp], outs, options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {f"u{i}": x[:, i] for i in range(3)})

  def test_pack_rejects_wrong_values_count(self):
    builder = ModelBuilder()
    inputs = [builder.add_input(f"p{i}", (2,)) for i in range(2)]
    y = builder.add_output("y", (2, 2))
    options = schema_fb.PackOptionsT()
    options.valuesCount = 3
    builder.add_operator("PACK", inputs, [y], options)
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "PACK: values_count=3 but 2 inputs are given",
        infer_shapes=False,
    )

  def test_unpack_rejects_wrong_num(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3, 2))
    outs = [builder.add_output(f"u{i}", (2,)) for i in range(2)]
    options = schema_fb.UnpackOptionsT()
    options.num = 2
    builder.add_operator("UNPACK", [x], outs, options)
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"UNPACK: num=2 must equal the size of axis 0 \(3\)",
        infer_shapes=False,
    )

  # -------------------------------------------------------------- PAD / PADV2

  @parameterized.named_parameters(
      (
          "pad_rank2",
          "PAD",
          (2, 3),
          [[1, 0], [0, 2]],
          None,
          ElementType.FLOAT32,
          np.float32,
      ),
      (
          "padv2_rank2_f16",
          "PADV2",
          (2, 3),
          [[0, 1], [1, 1]],
          2.5,
          ElementType.FLOAT16,
          np.float16,
      ),
      (
          "pad_rank4",
          "PAD",
          (1, 2, 2, 3),
          [[0, 0], [1, 1], [2, 0], [0, 0]],
          None,
          ElementType.FLOAT32,
          np.float32,
      ),
      ("pad_int32", "PAD", (3,), [[2, 1]], None, ElementType.INT32, np.int32),
      ("padv2_int32", "PADV2", (3,), [[1, 1]], 7, ElementType.INT32, np.int32),
      (
          "padv2_without_fill",
          "PADV2",
          (2,),
          [[1, 0]],
          None,
          ElementType.FLOAT32,
          np.float32,
      ),
  )
  def test_pad(self, name, shape, paddings, fill, element_type, dtype):
    x = _values(shape, dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", shape, element_type),
        builder.add_constant("paddings", np.array(paddings, dtype=np.int32)),
    ]
    if fill is not None:
      inputs.append(builder.add_constant("fill", np.array(fill, dtype=dtype)))
    expected = np.pad(x, paddings, constant_values=fill or 0)
    y = builder.add_output("y", expected.shape, element_type)
    builder.add_operator(name, inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_padv2_float32_fill_for_float16_data(self):
    # constant_values is a parameter whose storage the precision pass keeps,
    # so a float32 fill may meet float16 data.
    x = np.array([1.0, 2.0], np.float16)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2,), ElementType.FLOAT16),
        builder.add_constant("paddings", np.array([[1, 1]], np.int32)),
        builder.add_constant("fill", np.float32(-0.5)),
    ]
    y = builder.add_output("y", (4,), ElementType.FLOAT16)
    builder.add_operator("PADV2", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": [-0.5, 1.0, 2.0, -0.5]})

  def test_padv2_quantized_fill_for_dequantized_data(self):
    x = np.array([[1.0, 2.0]], np.float32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (1, 2)),
        builder.add_constant("paddings", np.array([[0, 0], [1, 0]], np.int32)),
        builder.add_constant(
            "fill",
            np.int8(-6),
            quantization_parameters=quantization(0.5, -2),
        ),
    ]
    y = builder.add_output("y", (1, 3))
    builder.add_operator("PADV2", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": [[-2.0, 1.0, 2.0]]})

  def test_pad_quantized_through_explicit_conversions_uses_the_zero_point(self):
    codes = np.array([[1, 2], [3, 4]], dtype=np.int8)
    params = quantization(0.5, -7)
    builder = ModelBuilder()
    stored = builder.add_input(
        "x", (2, 2), ElementType.INT8, quantization_parameters=params
    )
    real = builder.add_tensor("real", (2, 2))
    builder.add_operator("DEQUANTIZE", [stored], [real])
    padded = builder.add_tensor("padded", (4, 3))
    paddings = builder.add_constant(
        "paddings", np.array([[1, 1], [0, 1]], np.int32)
    )
    builder.add_operator("PAD", [real, paddings], [padded])
    y = builder.add_output(
        "y", (4, 3), ElementType.INT8, quantization_parameters=params
    )
    builder.add_operator("QUANTIZE", [padded], [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [codes])
    expected = np.pad(codes, [[1, 1], [0, 1]], constant_values=-7)
    self.assert_outputs_close(outputs, {"y": expected})

  def test_padv2_requires_a_constant_fill_value(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2,))
    paddings = builder.add_constant("paddings", np.array([[1, 1]], np.int32))
    fill = builder.add_input("fill", (), ElementType.FLOAT32)
    y = builder.add_output("y", (4,))
    builder.add_operator("PADV2", [x, paddings, fill], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"\(PADV2\) .* input 2 \(tensor 2 \('fill'\)\) must be a constant",
        infer_shapes=False,
    )

  def test_pad_rejects_negative_paddings(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    paddings = builder.add_constant("paddings", np.array([[-1, 0]], np.int32))
    y = builder.add_output("y", (2,))
    builder.add_operator("PAD", [x, paddings], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "PAD: paddings must be non-negative",
        infer_shapes=False,
    )

  def test_padv2_rejects_a_float_fill_for_integer_data(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2,), ElementType.INT32)
    paddings = builder.add_constant("paddings", np.array([[1, 0]], np.int32))
    fill = builder.add_constant("fill", np.float32(0.5))
    y = builder.add_output("y", (3,), ElementType.INT32)
    builder.add_operator("PADV2", [x, paddings, fill], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"PADV2: constant_values \(tensor 2 \('fill'\)\) is FLOAT32 but the"
        " data operand is int32",
        infer_shapes=False,
    )

  # ------------------------------------------------------------ BROADCAST_TO

  @parameterized.named_parameters(
      ("rank2", (3, 1), (3, 4), ElementType.FLOAT32, np.float32),
      (
          "rank4_f16",
          (1, 1, 1, 3),
          (2, 4, 5, 3),
          ElementType.FLOAT16,
          np.float16,
      ),
      ("rank_increase_int32", (3,), (2, 3), ElementType.INT32, np.int32),
      ("identity", (2, 2), (2, 2), ElementType.FLOAT32, np.float32),
  )
  def test_broadcast_to(self, in_shape, out_shape, element_type, dtype):
    x = _values(in_shape, dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", in_shape, element_type),
        builder.add_constant("shape", np.array(out_shape, dtype=np.int32)),
    ]
    y = builder.add_output("y", out_shape, element_type)
    builder.add_operator("BROADCAST_TO", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": np.broadcast_to(x, out_shape)})

  def test_broadcast_to_rejects_incompatible_shapes(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (3,))
    shape = builder.add_constant("shape", np.array([2, 4], np.int32))
    y = builder.add_output("y", (2, 4))
    builder.add_operator("BROADCAST_TO", [x, shape], [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"BROADCAST_TO: input shape \[3\] does not broadcast to \[2, 4\]",
        infer_shapes=False,
    )

  # ------------------------------------------- GATHER_ND / EMBEDDING_LOOKUP

  @parameterized.named_parameters(
      (
          "f32_int32",
          ElementType.FLOAT32,
          np.float32,
          ElementType.INT32,
          np.int32,
      ),
      (
          "f16_int64",
          ElementType.FLOAT16,
          np.float16,
          ElementType.INT64,
          np.int64,
      ),
      ("int32_int32", ElementType.INT32, np.int32, ElementType.INT32, np.int32),
  )
  def test_gather_nd(self, element_type, dtype, index_type, index_dtype):
    params = _values((3, 4, 2), dtype)
    indices = np.array([[2, 1], [0, 3], [1, 0]], dtype=index_dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("params", (3, 4, 2), element_type),
        builder.add_input("indices", (3, 2), index_type),
    ]
    y = builder.add_output("y", (3, 2), element_type)
    builder.add_operator("GATHER_ND", inputs, [y])
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [params, indices]
    )
    self.assert_outputs_close(
        outputs, {"y": params[indices[:, 0], indices[:, 1]]}
    )

  def test_gather_nd_with_narrowed_constant_indices(self):
    params = _values((3, 4), np.float32)
    indices = np.array([[2], [0]], dtype=np.int16)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("params", (3, 4)),
        builder.add_constant("indices", indices),
    ]
    y = builder.add_output("y", (2, 4))
    builder.add_operator("GATHER_ND", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [params])
    self.assert_outputs_close(outputs, {"y": params[[2, 0]]})

  def test_gather_nd_rejects_float_indices(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("params", (3, 4)),
        builder.add_input("indices", (2, 1)),
    ]
    y = builder.add_output("y", (2, 4))
    builder.add_operator("GATHER_ND", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"GATHER_ND: indices tensor 1 \('indices'\) must be an integer tensor",
        infer_shapes=False,
    )

  @parameterized.named_parameters(
      ("float_table", None, ElementType.FLOAT32),
      ("float16_table", None, ElementType.FLOAT16),
      ("hybrid_per_tensor", quantization(0.1, 2), ElementType.FLOAT32),
      (
          "hybrid_per_row",
          quantization([0.1, 0.2, 0.4], 0, 0),
          ElementType.FLOAT32,
      ),
  )
  def test_embedding_lookup(self, table_params, element_type):
    rng = _rng()
    lookups = np.array([2, 0, 2, 1], dtype=np.int32)
    builder = ModelBuilder()
    lookups_index = builder.add_input("lookups", (4,), ElementType.INT32)
    if table_params is None:
      dtype = np.float16 if element_type == ElementType.FLOAT16 else np.float32
      table = rng.standard_normal((3, 5)).astype(dtype)
      table_index = builder.add_constant("table", table)
      real = table.astype(np.float64)
    else:
      # Hybrid lookups: the precision pass puts an explicit DEQUANTIZE in
      # front of the compressed table.
      table = rng.integers(-128, 128, (3, 5), dtype=np.int8)
      stored = builder.add_constant(
          "table", table, quantization_parameters=table_params
      )
      table_index = builder.add_tensor("table_real", (3, 5))
      builder.add_operator("DEQUANTIZE", [stored], [table_index])
      scales = np.asarray(table_params.scale, np.float64).reshape(-1, 1)
      zero_points = np.asarray(table_params.zeroPoint, np.float64).reshape(
          -1, 1
      )
      real = (table - zero_points) * scales
    y = builder.add_output("y", (4, 5), element_type)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_index, table_index], [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [lookups])
    self.assert_outputs_close(outputs, {"y": real[lookups]})

  def test_embedding_lookup_rejects_a_quantized_table(self):
    builder = ModelBuilder()
    lookups = builder.add_input("lookups", (2,), ElementType.INT32)
    table = builder.add_constant(
        "table",
        np.zeros((3, 2), np.int8),
        quantization_parameters=quantization(0.5),
    )
    y = builder.add_output("y", (2, 2))
    builder.add_operator("EMBEDDING_LOOKUP", [lookups, table], [y])
    self.assert_lowering_fails(
        builder.to_bytes(),
        _REGISTRY,
        lowering.QuantizedOperandError,
        r"EMBEDDING_LOOKUP: input 1 \(tensor 1 \('table'\)\) is quantized",
    )

  def _lookup(
      self,
      table: np.ndarray,
      lookups: np.ndarray,
      choice: str = "one_hot",
      compute_unit: str = "auto",
      *,
      run: bool = True,
  ) -> tuple[dict[str, np.ndarray], list[tuple[Any, Any]], int]:
    """Lowers (and runs) `EMBEDDING_LOOKUP` of `lookups` into `table`."""
    # Returns (outputs if `run`, `(lhs, rhs)` shapes of each `batch_matmul`,
    # count of `gather_nd` ops).
    builder = ModelBuilder()
    index_type = (
        ElementType.INT64 if lookups.dtype == np.int64 else ElementType.INT32
    )
    lookups_idx = builder.add_input("lookups", lookups.shape, index_type)
    table_idx = builder.add_constant("table", table)
    y_shape = (len(lookups), *table.shape[1:])
    y = builder.add_output("y", y_shape, ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table_idx], [y])
    options = op_test_harness.CompilerOptions(
        compute_unit=options_lib.ComputeUnit(compute_unit),
        lowerings={"EMBEDDING_LOOKUP": choice},
    )
    bmm_shapes = []
    bmm = shape_ops.ca.broadcasting_batch_matmul

    def recording_bmm(lhs: Any, rhs: Any) -> Any:
      bmm_shapes.append(
          (coreai_adapter.shape_of(lhs), coreai_adapter.shape_of(rhs))
      )
      return bmm(lhs, rhs)

    with (
        mock.patch.object(
            shape_ops.ca, "broadcasting_batch_matmul", side_effect=recording_bmm
        ),
        mock.patch.object(
            shape_ops.ca, "gather_nd", wraps=shape_ops.ca.gather_nd
        ) as gather,
    ):
      model = builder.to_bytes()
      kwargs = dict(options=options, infer_shapes=False)
      if run:
        outputs = self.compile_and_run(model, _REGISTRY, [lookups], **kwargs)
      else:
        self.compile_model(model, _REGISTRY, **kwargs)
        outputs = {}
    return outputs, bmm_shapes, gather.call_count

  @parameterized.named_parameters(
      ("one_level_depth_1", 1, 4, 1),
      ("one_level_depth_64", 64, 3, 1),
      ("factored_sliced_depth_65", 65, 4, 1),
      ("one_chunk_depth_2048", 2048, 3, 1),
      ("one_chunk_sliced_depth_2049", 2049, 3, 1),
      ("one_chunk_depth_8192", 8192, 3, 1),
      ("two_chunks_sliced_depth_8193", 8193, 2, 2),
      ("two_chunks_wide_depth_10240", 10240, 160, 2),
      ("thirteen_chunks_sliced_depth_100000", 100000, 3, 13),
      ("sixteen_chunks_max_depth_131072", 131072, 1, 16),
  )
  def test_embedding_lookup_float16_one_hot_is_exact_and_clamps(
      self, depth: int, width: int, expected_bmm_calls: int
  ):
    probes = [0, 1, 63, 64, 65, 2047, 2048, 2049, 8191, 8192, 8193, 65536]
    last_block = (depth - 1) // 64 * 64
    probes += [last_block - 1, last_block, depth - 2, depth - 1]
    lookups = np.array(
        [-(1 << 30), -1, *probes, depth, 1 << 30], dtype=np.int32
    )
    expected_idx = np.clip(lookups, 0, depth - 1)
    table = _rng().standard_normal((depth, width)).astype(np.float16)
    # Distinct exact rows around every probe expose a wrong (rounded) index.
    rows = sorted(
        set(np.clip(expected_idx[:, None] + [-1, 0, 1], 0, depth - 1).ravel())
    )
    for k, row in enumerate(rows):
      table[row] = 100 + k + (np.arange(width) % 8) / 8
    outputs, bmm_shapes, gathers = self._lookup(table, lookups)
    np.testing.assert_array_equal(outputs["y"], table[expected_idx])
    self.assertEqual(gathers, 0)
    self.assertLen(bmm_shapes, expected_bmm_calls)
    for lhs, rhs in bmm_shapes:
      # Rank 2, contracting over at most 8192 rows (see shape.py).
      self.assertEqual((len(lhs), len(rhs), lhs[1]), (2, 2, rhs[0]))
      self.assertLessEqual(lhs[1], 8192)
    self.assertEqual(sum(lhs[1] for lhs, _ in bmm_shapes), depth)

  @parameterized.named_parameters(
      ("auto_short_table", "auto", "auto", 8, np.int32, True),
      ("auto_long_table", "auto", "auto", 2048, np.int32, False),
      ("auto_gpu", "auto", "gpu", 8, np.int32, False),
      ("gather", "gather", "auto", 8, np.int64, False),
      ("one_hot_long_table", "one_hot", "auto", 2048, np.int32, True),
      ("one_hot_gpu", "one_hot", "gpu", 8, np.int64, True),
      ("one_hot_beyond_max_depth", "one_hot", "auto", 131073, np.int32, False),
  )
  def test_embedding_lookup_float16_lowering_choice(
      self, choice, compute_unit, depth, index_dtype, expect_one_hot
  ):
    table = _values((depth, 4), np.float16)
    lookups = np.array(
        [-(1 << 33), -3, 0, 3, depth - 1, depth + 9, 1 << 33], np.int64
    )
    if index_dtype == np.int32:
      lookups = np.clip(lookups, -(1 << 30), 1 << 30).astype(np.int32)
    outputs, bmm_shapes, gathers = self._lookup(
        table, lookups, choice, compute_unit
    )
    self.assertEqual(bool(bmm_shapes), expect_one_hot)
    self.assertEqual(gathers, 0 if expect_one_hot else 1)
    np.testing.assert_array_equal(
        outputs["y"], table[np.clip(lookups, 0, depth - 1)]
    )

  @parameterized.named_parameters(
      # Depth cap: 16384 rows are accepted, 16385 are not.
      ("depth_at_cap", 16384, 1024, True),
      ("depth_over_cap", 16385, 1024, False),
      # At most 32 rows per lookup: 32 * 320 = 10240.
      ("ratio_at_cap", 10240, 320, True),
      ("ratio_over_cap", 10240, 319, False),
  )
  def test_embedding_lookup_float16_auto_cost_gate(
      self, depth, num_tokens, expect_one_hot
  ):
    table = np.zeros((depth, 1), np.float16)
    lookups = np.zeros(num_tokens, np.int32)
    _, bmm_shapes, _ = self._lookup(table, lookups, "auto", run=False)
    self.assertEqual(bool(bmm_shapes), expect_one_hot)

  @parameterized.named_parameters(
      ("table_elements", "_MAX_FACTORED_LOOKUP_TABLE_ELEMENTS", "one_hot"),
      ("mask_elements", "_MAX_FACTORED_LOOKUP_ELEMENTS", "one_hot"),
      ("multiply_adds", "_MAX_ONE_HOT_LOOKUP_MACS", "auto"),
  )
  def test_embedding_lookup_float16_caps_fall_back_to_gather(self, cap, choice):
    table = np.arange(32, dtype=np.float16).reshape(8, 4)
    lookups = np.array([-3, 0, 3, 99], np.int32)
    with mock.patch.object(shape_ops, cap, 16):
      outputs, bmm_shapes, gathers = self._lookup(table, lookups, choice)
    self.assertEqual((len(bmm_shapes), gathers), (0, 1))
    np.testing.assert_array_equal(outputs["y"], table[[0, 0, 3, 7]])

  @parameterized.named_parameters(("auto", "auto"), ("one_hot", "one_hot"))
  def test_embedding_lookup_float16_non_finite_table_uses_gather(self, choice):
    table = np.array([[1, 2], [np.inf, -np.inf], [3, 4]], np.float16)
    lookups = np.array([0, 2], dtype=np.int32)
    outputs, bmm_shapes, gathers = self._lookup(table, lookups, choice)
    self.assertEqual((len(bmm_shapes), gathers), (0, 1))
    np.testing.assert_array_equal(outputs["y"], table[[0, 2]])

  @parameterized.named_parameters(
      # Row 0 is zero, but its scale overflows float16: `0 * inf = NaN`.
      ("int8_scale_overflows", ElementType.INT8, np.int8, [0, 0], 7e4, False),
      # `127 * 515.77` fits, but the float16 scale 516 makes 65532 -> inf.
      ("int8_rounding", ElementType.INT8, np.int8, [127, 0], 515.77, False),
      ("int8_finite", ElementType.INT8, np.int8, [127, -128], 2.0, True),
      ("int4_scale_overflows", ElementType.INT4, np.int8, [0, 0], 7e4, False),
      # Wider storage dequantizes in float32 and casts the result.
      ("int16_large_scale", ElementType.INT16, np.int16, [0, 0], 7e4, True),
      ("int16_overflows", ElementType.INT16, np.int16, [1000, 0], 70.0, False),
  )
  def test_embedding_lookup_float16_quantized_table_finiteness(
      self, element_type, dtype, row_0, scale, uses_one_hot
  ):
    table = np.array([row_0, [-2, 4], [6, -8]], dtype)
    builder = ModelBuilder()
    lookups_idx = builder.add_input("lookups", (2,), ElementType.INT32)
    params = quantization([scale, 0.5, 0.25], 0, 0)
    stored = builder.add_constant(
        "table", table, element_type, quantization_parameters=params
    )
    table_idx = builder.add_tensor("table_real", (3, 2), ElementType.FLOAT16)
    builder.add_operator("DEQUANTIZE", [stored], [table_idx])
    y = builder.add_output("y", (2, 2), ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table_idx], [y])
    with mock.patch.object(
        shape_ops.ca,
        "broadcasting_batch_matmul",
        wraps=shape_ops.ca.broadcasting_batch_matmul,
    ) as bmm:
      outputs = self.compile_and_run(
          builder.to_bytes(),
          _REGISTRY,
          [np.array([1, 2], np.int32)],
          options=_ONE_HOT,
      )
    self.assertEqual(bmm.called, uses_one_hot)
    self.assert_outputs_close(outputs, {"y": table[1:] * [[0.5], [0.25]]})

  @parameterized.named_parameters(
      # Float32 dequantize: `66 * 992.74 = 65520.84` overflows float16 even
      # though float16-rounded scale `992.5` gives `65505` (finite).
      ("f32_dequant_overflows_f16", [66, 0], 992.74, False),
      # Float32 dequantize: `127 * 515.77 = 65502.79` stays finite in float16
      # even though float16-rounded scale `516` overflows.
      ("f32_dequant_stays_finite", [127, 0], 515.77, True),
  )
  def test_embedding_lookup_float32_dequantize_then_cast_finiteness(
      self, row_0, scale, uses_one_hot
  ):
    table = np.array([row_0, [-2, 4], [6, -8]], np.int8)
    builder = ModelBuilder()
    lookups_idx = builder.add_input("lookups", (2,), ElementType.INT32)
    params = quantization([scale, 0.5, 0.25], 0, 0)
    stored = builder.add_constant(
        "table", table, ElementType.INT8, quantization_parameters=params
    )
    table32 = builder.add_tensor("table32", (3, 2), ElementType.FLOAT32)
    builder.add_operator("DEQUANTIZE", [stored], [table32])
    table16 = builder.add_tensor("table16", (3, 2), ElementType.FLOAT16)
    builder.add_operator("CAST", [table32], [table16])
    y = builder.add_output("y", (2, 2), ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table16], [y])
    with mock.patch.object(
        shape_ops.ca,
        "broadcasting_batch_matmul",
        wraps=shape_ops.ca.broadcasting_batch_matmul,
    ) as bmm:
      outputs = self.compile_and_run(
          builder.to_bytes(),
          _REGISTRY,
          [np.array([1, 2], np.int32)],
          options=_ONE_HOT,
      )
    self.assertEqual(bmm.called, uses_one_hot)
    self.assert_outputs_close(outputs, {"y": table[1:] * [[0.5], [0.25]]})

  def test_embedding_lookup_int_cast_chain_falls_back_to_gather(self):
    # INT16(-1) -> UINT16(65535) -> FLOAT16(+inf) must not use one-hot.
    builder = ModelBuilder()
    lookups_idx = builder.add_input("lookups", (2,), ElementType.INT32)
    stored = builder.add_constant(
        "table_i16", np.array([[-1, 1], [2, 3]], np.int16)
    )
    as_u16 = builder.add_tensor("table_u16", (2, 2), ElementType.UINT16)
    builder.add_operator("CAST", [stored], [as_u16])
    table16 = builder.add_tensor("table16", (2, 2), ElementType.FLOAT16)
    builder.add_operator("CAST", [as_u16], [table16])
    y = builder.add_output("y", (2, 2), ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table16], [y])
    with mock.patch.object(
        shape_ops.ca, "gather_nd", wraps=shape_ops.ca.gather_nd
    ) as gather:
      self.compile_model(builder.to_bytes(), _REGISTRY, options=_ONE_HOT)
    gather.assert_called_once()

  def test_embedding_lookup_float16_dynamic_table_uses_gather(self):
    table = np.array([[1, 2], [np.inf, -np.inf], [3, 4]], np.float16)
    builder = ModelBuilder()
    lookups_idx = builder.add_input("lookups", (2,), ElementType.INT32)
    table_idx = builder.add_input("table", (3, 2), ElementType.FLOAT16)
    y = builder.add_output("y", (2, 2), ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table_idx], [y])
    with mock.patch.object(
        shape_ops.ca, "gather_nd", wraps=shape_ops.ca.gather_nd
    ) as gather:
      outputs = self.compile_and_run(
          builder.to_bytes(), _REGISTRY, [np.array([0, 2], np.int32), table]
      )
    gather.assert_called_once()
    np.testing.assert_array_equal(outputs["y"], table[[0, 2]])

  def test_embedding_lookup_float32_table_overflowing_float16_uses_gather(self):
    builder = ModelBuilder()
    lookups_idx = builder.add_input("lookups", (2,), ElementType.INT32)
    values = np.array([[1, 1e5], [2, 3]], np.float32)
    table32 = builder.add_constant("table32", values)
    table_idx = builder.add_tensor("table", (2, 2), ElementType.FLOAT16)
    builder.add_operator("CAST", [table32], [table_idx])
    y = builder.add_output("y", (2, 2), ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table_idx], [y])
    with (
        mock.patch.object(
            shape_ops.ca, "gather_nd", wraps=shape_ops.ca.gather_nd
        ) as gather,
        warnings.catch_warnings(),
    ):
      warnings.simplefilter("error", RuntimeWarning)
      self.compile_model(builder.to_bytes(), _REGISTRY, options=_ONE_HOT)
    gather.assert_called_once()

  def test_embedding_lookup_rank3_float16_table(self):
    table = np.arange(24, dtype=np.float16).reshape(3, 2, 4)
    lookups = np.array([2, 0], dtype=np.int32)
    outputs, bmm_shapes, gathers = self._lookup(table, lookups)
    self.assertEqual((len(bmm_shapes), gathers), (0, 1))
    np.testing.assert_array_equal(outputs["y"], table[[2, 0]])

  @parameterized.named_parameters(
      ("output_shape", (3, 4), (2, 5), r"output shape \[2, 5\] does not match"),
      ("empty_table", (0, 4), (2, 4), r"table must have at least one row"),
  )
  def test_embedding_lookup_rejects(self, table_shape, out_shape, message):
    builder = ModelBuilder()
    lookups_idx = builder.add_input("lookups", (2,), ElementType.INT32)
    table_idx = builder.add_constant("table", np.zeros(table_shape, np.float16))
    y = builder.add_output("y", out_shape, ElementType.FLOAT16)
    builder.add_operator("EMBEDDING_LOOKUP", [lookups_idx, table_idx], [y])
    self.assert_lowering_fails(
        builder.build(), _REGISTRY, ValueError, message, infer_shapes=False
    )

  # ---------------------------------------------------- DYNAMIC_UPDATE_SLICE

  @parameterized.named_parameters(
      ("inside", [1, 2], ElementType.INT32, np.int32),
      ("clamped", [5, -3], ElementType.INT64, np.int64),
      ("int16_indices", [3, 1], ElementType.INT16, np.int16),
  )
  def test_dynamic_update_slice(self, start, index_type, index_dtype):
    operand = np.zeros((4, 6), dtype=np.float32)
    update = np.arange(6, dtype=np.float32).reshape(2, 3) + 1
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", (4, 6)),
        builder.add_input("update", (2, 3)),
        builder.add_input("start", (2,), index_type),
    ]
    y = builder.add_output("y", (4, 6))
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    outputs = self.compile_and_run(
        builder.to_bytes(),
        _REGISTRY,
        [operand, update, np.array(start, dtype=index_dtype)],
    )
    row = int(np.clip(start[0], 0, 2))
    column = int(np.clip(start[1], 0, 3))
    expected = operand.copy()
    expected[row : row + 2, column : column + 3] = update
    self.assert_outputs_close(outputs, {"y": expected})

  def test_dynamic_update_slice_int32_data(self):
    operand = np.arange(8, dtype=np.int32).reshape(2, 4)
    update = np.array([[-1, -2]], np.int32)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", (2, 4), ElementType.INT32),
        builder.add_input("update", (1, 2), ElementType.INT32),
        builder.add_constant("start", np.array([1, 1], np.int32)),
    ]
    y = builder.add_output("y", (2, 4), ElementType.INT32)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [operand, update]
    )
    expected = operand.copy()
    expected[1, 1:3] = [-1, -2]
    self.assert_outputs_close(outputs, {"y": expected})

  def test_dynamic_update_slice_single_index_uses_where(self):
    operand = np.zeros((2, 6, 4), dtype=np.float32)
    update = np.arange(8, dtype=np.float32).reshape(2, 1, 4) + 1
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", (2, 6, 4)),
        builder.add_input("update", (2, 1, 4)),
        builder.add_input("start", (3,), ElementType.INT32),
    ]
    y = builder.add_output("y", (2, 6, 4))
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    self.assertNotIn("slice_update", compiled.module_text)
    self.assertIn("broadcasting_where", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [operand, update, np.array([0, 4, 0], dtype=np.int32)]
    )
    expected = operand.copy()
    expected[:, 4:5, :] = update
    self.assert_outputs_close(outputs, {"y": expected})

  def test_dynamic_update_slice_single_index_fp16_avoids_int16(self):
    operand = np.zeros((2, 6, 4), dtype=np.float16)
    update = (np.arange(8, dtype=np.float16) + 1).reshape(2, 1, 4)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", (2, 6, 4), ElementType.FLOAT16),
        builder.add_input("update", (2, 1, 4), ElementType.FLOAT16),
        builder.add_input("start", (3,), ElementType.INT32),
    ]
    y = builder.add_output("y", (2, 6, 4), ElementType.FLOAT16)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    self.assertNotIn("slice_update", compiled.module_text)
    self.assertNotIn("si16", compiled.module_text)
    self.assertIn("broadcasting_where", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [operand, update, np.array([0, 4, 0], dtype=np.int32)]
    )
    expected = operand.copy()
    expected[:, 4:5, :] = update
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("in_range", (2, 6, 4), (2, 1, 4), [0.0, 4.0, 0.0]),
      ("clamped_negative", (2, 6, 4), (2, 1, 4), [0.0, -3.0, 0.0]),
      ("clamped_high", (2, 6, 4), (2, 1, 4), [0.0, 99.0, 0.0]),
      ("multi_axis_in_range", (4, 6, 3), (1, 1, 3), [2.0, 4.0, 0.0]),
      ("multi_axis_clamped", (4, 6, 3), (1, 1, 3), [10.0, -2.0, 0.0]),
      ("boundary_dim_2048", (1, 2048, 2), (1, 1, 2), [0.0, 2047.0, 0.0]),
  )
  def test_dynamic_update_slice_fp16_start(
      self, operand_shape, update_shape, start
  ):
    operand = np.zeros(operand_shape, dtype=np.float16)
    update = (
        np.arange(int(np.prod(update_shape)), dtype=np.float16) + 1
    ).reshape(update_shape)
    rank = len(operand_shape)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", operand_shape, ElementType.FLOAT16),
        builder.add_input("update", update_shape, ElementType.FLOAT16),
        builder.add_input("start", (rank,), ElementType.FLOAT16),
    ]
    y = builder.add_output("y", operand_shape, ElementType.FLOAT16)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    self.assertNotIn("slice_update", compiled.module_text)
    self.assertIn("broadcasting_where", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [operand, update, np.array(start, dtype=np.float16)]
    )
    expected = operand.copy()
    slices = tuple(
        slice(
            int(np.clip(s, 0, n - u)),
            int(np.clip(s, 0, n - u)) + u,
        )
        for s, u, n in zip(start, update_shape, operand_shape)
    )
    expected[slices] = update
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("fp32_operand", (2, 6, 4), (2, 1, 4), ElementType.FLOAT32),
      ("dim_over_2048", (1, 2049, 2), (1, 1, 2), ElementType.FLOAT16),
      ("multi_element_update", (2, 6, 4), (2, 2, 4), ElementType.FLOAT16),
  )
  def test_dynamic_update_slice_fp16_start_rejects_unsupported(
      self, operand_shape, update_shape, elem_type
  ):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", operand_shape, elem_type),
        builder.add_input("update", update_shape, elem_type),
        builder.add_input("start", (len(operand_shape),), ElementType.FLOAT16),
    ]
    y = builder.add_output("y", operand_shape, elem_type)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"DYNAMIC_UPDATE_SLICE: start_indices must be an integer vector",
        infer_shapes=False,
    )

  @parameterized.named_parameters(
      ("start_zero", 0, False),
      ("middle", 3, False),
      ("end", 5, False),
      ("clamped_high", 99, False),
      ("packed_start_zero", 0, True),
      ("packed_middle", 2, True),
  )
  def test_dynamic_update_slice_static_single_axis_uses_concat(
      self, start_pos, via_pack
  ):
    operand = np.arange(48, dtype=np.float32).reshape(2, 6, 4)
    update = np.arange(8, dtype=np.float32).reshape(2, 1, 4) + 100.0
    builder = ModelBuilder()
    op_in = builder.add_input("operand", (2, 6, 4))
    upd_in = builder.add_input("update", (2, 1, 4))
    if via_pack:
      c0 = builder.add_constant("c0", np.array(0, dtype=np.int32))
      c1 = builder.add_constant("c1", np.array(start_pos, dtype=np.int32))
      c2 = builder.add_constant("c2", np.array(0, dtype=np.int32))
      start = builder.add_tensor("start", (3,), ElementType.INT32)
      pack_opts = schema_fb.PackOptionsT()
      pack_opts.valuesCount = 3
      pack_opts.axis = 0
      builder.add_operator("PACK", [c0, c1, c2], [start], pack_opts)
    else:
      start = builder.add_constant(
          "start", np.array([0, start_pos, 0], dtype=np.int32)
      )
    y = builder.add_output("y", (2, 6, 4))
    builder.add_operator("DYNAMIC_UPDATE_SLICE", [op_in, upd_in, start], [y])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    self.assertNotIn("slice_update", compiled.module_text)
    self.assertNotIn("broadcasting_where", compiled.module_text)
    self.assertIn("coreai.concat", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [operand, update])
    clamped = int(np.clip(start_pos, 0, 5))
    expected = operand.copy()
    expected[:, clamped : clamped + 1, :] = update
    self.assert_outputs_close(outputs, {"y": expected})

  def test_dynamic_update_slice_rejects_oversized_updates(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("operand", (2, 2)),
        builder.add_input("update", (3, 1)),
        builder.add_input("start", (2,), ElementType.INT32),
    ]
    y = builder.add_output("y", (2, 2))
    builder.add_operator("DYNAMIC_UPDATE_SLICE", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"DYNAMIC_UPDATE_SLICE: update shape \[3, 1\] does not fit",
        infer_shapes=False,
    )

  # ------------------------------------------------------------------ CUMSUM

  @parameterized.named_parameters(
      ("inclusive", False, False, ElementType.FLOAT32, np.float32),
      ("exclusive_f16", True, False, ElementType.FLOAT16, np.float16),
      ("reverse", False, True, ElementType.FLOAT32, np.float32),
      ("exclusive_reverse_int32", True, True, ElementType.INT32, np.int32),
  )
  def test_cumsum(self, exclusive, reverse, element_type, dtype):
    x = _values((3, 5), dtype)
    if np.dtype(dtype).kind == "i":
      x = (x % 50).astype(dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (3, 5), element_type),
        builder.add_constant("axis", np.array(1, dtype=np.int32)),
    ]
    y = builder.add_output("y", (3, 5), element_type)
    cumsum_options = schema_fb.CumsumOptionsT()
    cumsum_options.exclusive = exclusive
    cumsum_options.reverse = reverse
    builder.add_operator("CUMSUM", inputs, [y], cumsum_options)
    values = x[:, ::-1] if reverse else x
    accumulator = np.int64 if np.dtype(dtype).kind == "i" else np.float64
    summed = np.cumsum(values.astype(accumulator), axis=1)
    if exclusive:
      summed = summed - values
    expected = summed[:, ::-1] if reverse else summed
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": expected})

  def test_cumsum_rejects_booleans(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (3,), ElementType.BOOL),
        builder.add_constant("axis", np.array(0, dtype=np.int32)),
    ]
    y = builder.add_output("y", (3,), ElementType.BOOL)
    builder.add_operator("CUMSUM", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        UnsupportedConfigurationError,
        "CUMSUM on BOOL tensors is not supported",
        infer_shapes=False,
    )

  # -------------------------------------------------------------- REVERSE_V2

  @parameterized.named_parameters(
      ("axis_1_f32", (2, 3, 4), [1], ElementType.FLOAT32, np.float32, np.int32),
      (
          "negative_axis_f16",
          (2, 3, 4),
          [-1],
          ElementType.FLOAT16,
          np.float16,
          np.int32,
      ),
      (
          "multiple_axes_int32",
          (2, 3, 4),
          [0, 2],
          ElementType.INT32,
          np.int32,
          np.int64,
      ),
      ("bool", (2, 3), [1], ElementType.BOOL, np.bool_, np.int32),
  )
  def test_reverse_v2(self, shape, axes, element_type, dtype, axis_dtype):
    x = _values(shape, dtype)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", shape, element_type),
        builder.add_constant("axis", np.array(axes, dtype=axis_dtype)),
    ]
    y = builder.add_output("y", shape, element_type)
    builder.add_operator("REVERSE_V2", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected = np.flip(x, axis=tuple(axes))
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_reverse_v2_rejects_duplicate_axes(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2, 3)),
        builder.add_constant("axis", np.array([1, -1], dtype=np.int32)),
    ]
    y = builder.add_output("y", (2, 3))
    builder.add_operator("REVERSE_V2", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"REVERSE_V2: duplicate axes in \[1, -1\]",
        infer_shapes=False,
    )

  def test_reverse_v2_rejects_rank_two_axis(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2, 3)),
        builder.add_constant("axis", np.array([[0]], dtype=np.int32)),
    ]
    y = builder.add_output("y", (2, 3))
    builder.add_operator("REVERSE_V2", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"REVERSE_V2: axis tensor 1 \('axis'\) must be a 1-D tensor",
        infer_shapes=False,
    )

  # -------------------------------------------------------------------- TILE

  @parameterized.named_parameters(
      (
          "rank2_f32",
          (2, 3),
          [2, 3],
          ElementType.FLOAT32,
          np.float32,
          np.int32,
      ),
      (
          "rank3_f16",
          (1, 2, 3),
          [2, 1, 4],
          ElementType.FLOAT16,
          np.float16,
          np.int64,
      ),
      (
          "rank2_int32",
          (2, 2),
          [3, 1],
          ElementType.INT32,
          np.int32,
          np.int32,
      ),
      (
          "rank1_int64",
          (3,),
          [4],
          ElementType.INT64,
          np.int64,
          np.int64,
      ),
      (
          "rank2_bool",
          (2, 3),
          [2, 2],
          ElementType.BOOL,
          np.bool_,
          np.int32,
      ),
      (
          "all_ones_identity",
          (2, 3),
          [1, 1],
          ElementType.FLOAT32,
          np.float32,
          np.int32,
      ),
  )
  def test_tile(self, shape, multiples, element_type, dtype, mult_dtype):
    x = _values(shape, dtype)
    expected = np.tile(x, multiples)
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", shape, element_type),
        builder.add_constant(
            "multiples", np.array(multiples, dtype=mult_dtype)
        ),
    ]
    y = builder.add_output("y", expected.shape, element_type)
    builder.add_operator("TILE", inputs, [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_tile_rejects_scalar_input(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", ()),
        builder.add_constant("multiples", np.array([], dtype=np.int32)),
    ]
    y = builder.add_output("y", ())
    builder.add_operator("TILE", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "TILE needs an input of rank one or more",
        infer_shapes=False,
    )

  def test_tile_rejects_mismatched_multiples_length(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2, 3)),
        builder.add_constant("multiples", np.array([2], dtype=np.int32)),
    ]
    y = builder.add_output("y", (4, 3))
    builder.add_operator("TILE", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TILE: multiples tensor 1 \('multiples'\) must be a 1-D tensor of"
        " length 2",
        infer_shapes=False,
    )

  def test_tile_rejects_non_positive_multiples(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("x", (2, 3)),
        builder.add_constant("multiples", np.array([2, 0], dtype=np.int32)),
    ]
    y = builder.add_output("y", (4, 0))
    builder.add_operator("TILE", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TILE: multiples must be positive, got \[2, 0\]",
        infer_shapes=False,
    )

  # ----------------------------------------------------------------- ONE_HOT

  @parameterized.named_parameters(
      (
          "last_axis_f32_standard_0_1",
          (2, 3),
          4,
          1.0,
          0.0,
          -1,
          ElementType.FLOAT32,
          np.float32,
          ElementType.INT32,
          np.int32,
      ),
      (
          "axis_0_f16_custom_values",
          (3,),
          5,
          2.5,
          -1.5,
          0,
          ElementType.FLOAT16,
          np.float16,
          ElementType.INT64,
          np.int64,
      ),
      (
          "axis_1_int32_standard_0_1",
          (2, 3),
          4,
          1,
          0,
          1,
          ElementType.INT32,
          np.int32,
          ElementType.INT32,
          np.int32,
      ),
      (
          "last_axis_int64_custom",
          (4,),
          3,
          10,
          -5,
          -1,
          ElementType.INT64,
          np.int64,
          ElementType.INT64,
          np.int64,
      ),
      (
          "scalar_indices_bool",
          (),
          3,
          True,
          False,
          0,
          ElementType.BOOL,
          np.bool_,
          ElementType.INT32,
          np.int32,
      ),
  )
  def test_one_hot(
      self,
      indices_shape,
      depth,
      on_val,
      off_val,
      axis,
      element_type,
      dtype,
      index_type,
      index_dtype,
  ):
    # Include out-of-range (< 0 and >= depth) indices, which TFLite maps to an
    # all-off_value slice.
    raw = np.array([-1, 0, 2, depth, 1, depth + 2], dtype=index_dtype)
    indices = np.resize(raw, indices_shape).astype(index_dtype)
    out_rank = len(indices_shape) + 1
    norm_axis = axis % out_rank
    expanded = np.expand_dims(indices, axis=norm_axis)
    iota_shape = tuple(depth if i == norm_axis else 1 for i in range(out_rank))
    iota = np.arange(depth, dtype=index_dtype).reshape(iota_shape)
    expected = np.where(
        expanded == iota,
        np.array(on_val, dtype=dtype),
        np.array(off_val, dtype=dtype),
    )
    builder = ModelBuilder()
    if not indices_shape:
      indices_in = builder.add_input("indices_in", (1,), index_type)
      indices_tensor = builder.add_tensor("indices", (), index_type)
      builder.add_operator("RESHAPE", [indices_in], [indices_tensor])
      feed = [indices.reshape(1)]
    else:
      indices_tensor = builder.add_input("indices", indices_shape, index_type)
      feed = [indices]
    inputs = [
        indices_tensor,
        builder.add_constant("depth", np.array(depth, dtype=np.int32)),
        builder.add_constant("on_value", np.array(on_val, dtype=dtype)),
        builder.add_constant("off_value", np.array(off_val, dtype=dtype)),
    ]
    y = builder.add_output("y", expected.shape, element_type)
    options = schema_fb.OneHotOptionsT()
    options.axis = axis
    builder.add_operator("ONE_HOT", inputs, [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, feed)
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_one_hot_dynamic_on_and_off_values(self):
    indices = np.array([0, 2, -1, 1], dtype=np.int32)
    on_val = np.array([3.5], dtype=np.float32)
    off_val = np.array([-0.5], dtype=np.float32)
    builder = ModelBuilder()
    indices_in = builder.add_input("indices", (4,), ElementType.INT32)
    on_in = builder.add_input("on_in", (1,), ElementType.FLOAT32)
    off_in = builder.add_input("off_in", (1,), ElementType.FLOAT32)
    on_scalar = builder.add_tensor("on_value", (), ElementType.FLOAT32)
    off_scalar = builder.add_tensor("off_value", (), ElementType.FLOAT32)
    builder.add_operator("RESHAPE", [on_in], [on_scalar])
    builder.add_operator("RESHAPE", [off_in], [off_scalar])
    inputs = [
        indices_in,
        builder.add_constant("depth", np.array(3, dtype=np.int32)),
        on_scalar,
        off_scalar,
    ]
    y = builder.add_output("y", (4, 3), ElementType.FLOAT32)
    options = schema_fb.OneHotOptionsT()
    options.axis = -1
    builder.add_operator("ONE_HOT", inputs, [y], options)
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [indices, on_val, off_val]
    )
    expected = np.where(
        indices[:, None] == np.arange(3, dtype=np.int32)[None, :],
        on_val.item(),
        off_val.item(),
    )
    self.assert_outputs_close(outputs, {"y": expected})

  def test_one_hot_rejects_non_positive_depth(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("indices", (2,), ElementType.INT32),
        builder.add_constant("depth", np.array(0, dtype=np.int32)),
        builder.add_constant("on_value", np.array(1.0, dtype=np.float32)),
        builder.add_constant("off_value", np.array(0.0, dtype=np.float32)),
    ]
    y = builder.add_output("y", (2, 0))
    builder.add_operator("ONE_HOT", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "ONE_HOT: depth must be positive, got 0",
        infer_shapes=False,
    )

  def test_one_hot_rejects_non_scalar_on_value(self):
    builder = ModelBuilder()
    inputs = [
        builder.add_input("indices", (2,), ElementType.INT32),
        builder.add_constant("depth", np.array(3, dtype=np.int32)),
        builder.add_constant("on_value", np.array([1.0], dtype=np.float32)),
        builder.add_constant("off_value", np.array(0.0, dtype=np.float32)),
    ]
    y = builder.add_output("y", (2, 3))
    builder.add_operator("ONE_HOT", inputs, [y])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"ONE_HOT: on_value tensor 2 \('on_value'\) must be a scalar",
        infer_shapes=False,
    )

  def test_strided_slice_ellipsis_offset_and_negative_bounds(self):
    x = _values((2, 3, 4), np.float32)
    options = schema_fb.StridedSliceOptionsT()
    options.ellipsisMask = 1
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 3, 4))
    b_t = builder.add_constant("begin", np.array([0, -3], dtype=np.int32))
    e_t = builder.add_constant("end", np.array([0, -1], dtype=np.int32))
    s_t = builder.add_constant("strides", np.array([1, 1], dtype=np.int32))
    y = builder.add_output("y", (2, 3, 2))
    builder.add_operator("STRIDED_SLICE", [x_t, b_t, e_t, s_t], [y], options)
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [x], infer_shapes=False
    )
    self.assert_outputs_close(outputs, {"y": x[..., -3:-1]})

    offset_opts = schema_fb.StridedSliceOptionsT()
    offset_opts.offset = True
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 3, 4))
    b_t = builder.add_constant("begin", np.array([0, 1, 1], dtype=np.int32))
    e_t = builder.add_constant("end", np.array([2, 2, 2], dtype=np.int32))
    s_t = builder.add_constant("strides", np.array([1, 1, 1], dtype=np.int32))
    y = builder.add_output("y", (2, 2, 2))
    builder.add_operator(
        "STRIDED_SLICE", [x_t, b_t, e_t, s_t], [y], offset_opts
    )
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [x], infer_shapes=False
    )
    self.assert_outputs_close(outputs, {"y": x[0:2, 1:3, 1:3]})

  def test_strided_slice_rejects_mismatched_output_shape(self):
    options = schema_fb.StridedSliceOptionsT()
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    b_t = builder.add_constant("begin", np.array([0, 0], dtype=np.int32))
    e_t = builder.add_constant("end", np.array([2, 4], dtype=np.int32))
    s_t = builder.add_constant("strides", np.array([1, 1], dtype=np.int32))
    y = builder.add_output("y", (4, 2))
    builder.add_operator("STRIDED_SLICE", [x_t, b_t, e_t, s_t], [y], options)
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"STRIDED_SLICE: output shape \[4, 2\] does not match expected shape"
        r" \[2, 4\]",
        infer_shapes=False,
    )

  def test_gather_axis0_and_axis1(self):
    x = _values((3, 4, 2), np.float32)
    for axis in (0, 1, -1):
      with self.subTest(axis=axis):
        norm_axis = axis % 3
        idx = (
            np.array([1, 0], dtype=np.int32)
            if norm_axis == 2
            else np.array([2, 0], dtype=np.int32)
        )
        options = schema_fb.GatherOptionsT()
        options.axis = axis
        expected = np.take(x, idx, axis=norm_axis)
        builder = ModelBuilder()
        x_t = builder.add_input("x", (3, 4, 2))
        idx_t = builder.add_input("idx", (2,), ElementType.INT32)
        y = builder.add_output("y", expected.shape)
        builder.add_operator("GATHER", [x_t, idx_t], [y], options)
        outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x, idx])
        self.assert_outputs_close(outputs, {"y": expected})

  def test_gather_multidim_scalar_and_int64_indices(self):
    x = _values((2, 4, 3), np.float32)
    idx_2d = np.array([[3, 1], [0, 2]], dtype=np.int64)
    options = schema_fb.GatherOptionsT()
    options.axis = 1
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4, 3))
    idx_t = builder.add_input("idx", (2, 2), ElementType.INT64)
    y = builder.add_output("y", (2, 2, 2, 3))
    builder.add_operator("GATHER", [x_t, idx_t], [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x, idx_2d])
    self.assert_outputs_close(outputs, {"y": np.take(x, idx_2d, axis=1)})

    scalar_idx = np.array(2, dtype=np.int32)
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4, 3))
    idx_t = builder.add_constant("idx", scalar_idx)
    y = builder.add_output("y", (2, 3))
    builder.add_operator("GATHER", [x_t, idx_t], [y], options)
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": np.take(x, scalar_idx, axis=1)})

  def test_gather_rejects_nonzero_batch_dims(self):
    options = schema_fb.GatherOptionsT()
    options.batchDims = 1
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    idx_t = builder.add_input("idx", (2, 1), ElementType.INT32)
    y = builder.add_output("y", (2, 1))
    builder.add_operator("GATHER", [x_t, idx_t], [y], options)
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        UnsupportedConfigurationError,
        "GATHER: batch_dims=1 is not supported",
        infer_shapes=False,
    )

  # ---------------------------------------------------------------- registry

  def test_registration_traits(self):
    # name: (layout class, parameter inputs, narrowable inputs,
    #        natively quantized)
    axis, opaque = LayoutClass.AXIS, LayoutClass.OPAQUE
    expected = {
        "RESHAPE": (opaque, (), (), False),
        "TRANSPOSE": (opaque, (1,), (), True),
        "SLICE": (axis, (2,), (1,), False),
        "STRIDED_SLICE": (axis, (1, 2, 3), (), False),
        "CONCATENATION": (axis, (), (), False),
        "PACK": (opaque, (), (), False),
        "UNPACK": (opaque, (), (), False),
        "PAD": (axis, (1,), (), False),
        "PADV2": (axis, (1, 2), (), False),
        "BROADCAST_TO": (opaque, (1,), (), False),
        "GATHER": (axis, (), (1,), False),
        "GATHER_ND": (opaque, (), (1,), False),
        "EMBEDDING_LOOKUP": (opaque, (), (0,), False),
        "DYNAMIC_UPDATE_SLICE": (opaque, (), (2,), False),
        "CUMSUM": (axis, (1,), (), False),
        "REVERSE_V2": (axis, (1,), (), False),
        "TILE": (axis, (1,), (), False),
        "ONE_HOT": (opaque, (1,), (), False),
    }
    self.assertEqual(set(shape_ops.REGISTRATIONS), set(expected))
    for name, registration in shape_ops.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(
            (
                registration.layout_class,
                registration.parameter_inputs,
                registration.narrowable_inputs,
                registration.natively_quantized,
            ),
            expected[name],
        )
        self.assertFalse(registration.handles_fused_activation)
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertEqual(registration.precision_sensitive_inputs, ())


if __name__ == "__main__":
  googletest.main()
