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

"""Compile-and-run tests for ops.quant (QUANTIZE and DEQUANTIZE)."""

from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import elementwise
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import shape as shape_ops
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
UnsupportedConfigurationError = common.UnsupportedConfigurationError
quantization = tflite_model_builder.quantization

_REGISTRY = registry.build_registry(
    quant.REGISTRATIONS, shape_ops.REGISTRATIONS, elementwise.REGISTRATIONS
)
_LOWERINGS = (
    ("default", CompilerOptions()),
    ("dequantize", CompilerOptions(lowerings={"DEQUANTIZE": "dequantize"})),
    (
        "blockwise_shift_scale",
        CompilerOptions(lowerings={"DEQUANTIZE": "blockwise_shift_scale"}),
    ),
)


def _rng() -> np.random.Generator:
  return np.random.default_rng(7)


def _storage_dtype(element_type: ElementType) -> np.dtype:
  """Host dtype of quantized storage (`int8` for sub-byte types)."""
  if element_type in (ElementType.INT2, ElementType.INT4):
    return np.dtype(np.int8)
  dtype = element_type.numpy_dtype
  assert dtype is not None, element_type
  return dtype


def _storage_range(element_type: ElementType) -> tuple[int, int]:
  bits = {ElementType.INT2: 2, ElementType.INT4: 4}.get(element_type)
  if bits is not None:
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
  info = np.iinfo(_storage_dtype(element_type))
  return int(info.min), int(info.max)


def _codes(element_type: ElementType, shape: tuple[int, ...]) -> np.ndarray:
  low, high = _storage_range(element_type)
  return (
      _rng().integers(low, high + 1, shape).astype(_storage_dtype(element_type))
  )


def _broadcast(param: Any, rank: int, axis: int) -> np.ndarray:
  param = np.asarray(param, np.float64).reshape(-1)
  if param.size == 1:
    return param.reshape(())
  shape = [1] * rank
  shape[axis] = param.size
  return param.reshape(shape)


def _dequantize(
    codes: np.ndarray, scales: Any, zero_points: Any, axis: int = 0
) -> np.ndarray:
  rank = codes.ndim
  return (
      codes.astype(np.float64) - _broadcast(zero_points, rank, axis)
  ) * _broadcast(scales, rank, axis)


def _quantize(
    real: np.ndarray,
    scales: Any,
    zero_points: Any,
    element_type: ElementType,
    axis: int = 0,
) -> np.ndarray:
  rank = real.ndim
  low, high = _storage_range(element_type)
  codes = np.rint(
      np.asarray(real, np.float64) / _broadcast(scales, rank, axis)
  ) + _broadcast(zero_points, rank, axis)
  return np.clip(codes, low, high).astype(_storage_dtype(element_type))


def _dequantize_model(
    shape: tuple[int, ...],
    element_type: ElementType,
    params: Any,
    *,
    constant: np.ndarray | None = None,
    output_type: ElementType = ElementType.FLOAT32,
) -> ModelBuilder:
  builder = ModelBuilder()
  if constant is None:
    x = builder.add_input(
        "x", shape, element_type, quantization_parameters=params
    )
  else:
    x = builder.add_constant(
        "x", constant, element_type, quantization_parameters=params
    )
  y = builder.add_output("y", shape, output_type)
  builder.add_operator("DEQUANTIZE", [x], [y])
  return builder


def _with_blockwise_quantization(
    model: ir.Model,
    tensor_name: str,
    scales: np.ndarray,
    zero_points: np.ndarray | None,
    block_size: int,
) -> ir.Model:
  """Gives tensor `tensor_name` block-wise parameters held in constants.

  Zero points are stored as an INT8 constant whatever the data's width.

  Args:
    model: The IR model containing `tensor_name`.
    tensor_name: Name of the tensor in subgraph 0 to quantize.
    scales: Per-block scale values.
    zero_points: Optional per-block zero-point values.
    block_size: Block size along the last dimension.

  Returns:
    `model`, mutated in place.
  """
  subgraph = model.subgraph(0)
  (tensor,) = [t for t in subgraph.tensors if t.name == tensor_name]
  scales_tensor = subgraph.add_tensor(
      shape=scales.shape,
      element_type=ElementType.from_numpy(scales.dtype),
      name=f"{tensor_name}_scales",
      weights=scales.tobytes(),
  )
  zero_points_tensor = None
  if zero_points is not None:
    zero_points_tensor = subgraph.add_tensor(
        shape=zero_points.shape,
        element_type=ElementType.INT8,
        name=f"{tensor_name}_zero_points",
        weights=zero_points.astype(np.int8).tobytes(),
    )
  tensor.set_quantization(
      ir.BlockWiseQuantization(scales_tensor, zero_points_tensor, block_size)
  )
  return model


def _per_tensor_activation_cases():
  cases = []
  for label, element_type, scale, zero_point in (
      ("int8", ElementType.INT8, 0.05, -3),
      ("uint8", ElementType.UINT8, 0.02, 128),
      ("int16", ElementType.INT16, 0.001, 0),
  ):
    for lowering, options in _LOWERINGS:
      cases.append(
          (f"{label}_{lowering}", element_type, scale, zero_point, options)
      )
  return cases


def _per_channel_constant_cases():
  cases = []
  for axis in (0, 1):
    for lowering, options in _LOWERINGS:
      cases.append((f"axis{axis}_{lowering}", axis, options))
  return cases


class DequantizeTest(op_test_harness.OpTestCase, parameterized.TestCase):

  @parameterized.named_parameters(*_per_tensor_activation_cases())
  def test_per_tensor_activation(
      self, element_type, scale, zero_point, options
  ):
    codes = _codes(element_type, (2, 5))
    model = _dequantize_model(
        (2, 5), element_type, quantization(scale, zero_point)
    )
    outputs = self.compile_and_run(
        model.to_bytes(), _REGISTRY, [codes], options=options
    )
    self.assert_outputs_close(
        outputs, {"y": _dequantize(codes, scale, zero_point)}
    )

  @parameterized.named_parameters(*_per_channel_constant_cases())
  def test_per_channel_constant(self, axis, options):
    codes = _codes(ElementType.INT8, (3, 4))
    count = codes.shape[axis]
    scales = np.linspace(0.01, 0.05, count)
    zero_points = np.arange(count) - 1
    model = _dequantize_model(
        (3, 4),
        ElementType.INT8,
        quantization(scales, zero_points, axis),
        constant=codes,
    )
    # A graph needs an input; feed one and add it to the weights.
    outputs = self.compile_and_run(
        _with_input(model),
        _REGISTRY,
        [np.zeros((3, 4), np.float32)],
        options=options,
    )
    self.assert_outputs_close(
        outputs, {"y": _dequantize(codes, scales, zero_points, axis)}
    )

  @parameterized.named_parameters(
      ("int8", ElementType.INT8, [0.1, 0.2, 0.3], [0, 1, -1]),
      ("uint8", ElementType.UINT8, [0.05, 0.1, 0.2], [128, 120, 132]),
  )
  def test_byte_wide_constant_uses_blockwise_shift_scale_by_default(
      self, element_type, scales, zero_points
  ):
    codes = _codes(element_type, (3, 4))
    params = quantization(scales, zero_points, 0)
    model = _with_input(
        _dequantize_model((3, 4), element_type, params, constant=codes)
    )
    default_compiled = self.compile_model(model, _REGISTRY)
    self.assertIn("blockwise_shift_scale", default_compiled.module_text)
    self.assertNotIn("coreai.dequantize", default_compiled.module_text)
    outputs = op_test_harness.run_graph(
        default_compiled, [np.zeros((3, 4), np.float32)]
    )
    self.assert_outputs_close(
        outputs, {"y": _dequantize(codes, scales, zero_points, 0)}
    )

    explicit_dequant_compiled = self.compile_model(
        model,
        _REGISTRY,
        options=CompilerOptions(lowerings={"DEQUANTIZE": "dequantize"}),
    )
    self.assertNotIn(
        "blockwise_shift_scale", explicit_dequant_compiled.module_text
    )

  def test_byte_wide_activation_uses_dequantize_by_default(self):
    model = _dequantize_model((2, 5), ElementType.INT8, quantization(0.05, -3))
    compiled = self.compile_model(model.to_bytes(), _REGISTRY)
    self.assertNotIn("blockwise_shift_scale", compiled.module_text)
    self.assertIn("coreai.dequantize", compiled.module_text)

  @parameterized.named_parameters(
      (
          "float32_internal_uses_affine_arithmetic",
          (2, 5),
          ElementType.FLOAT32,
          False,
      ),
      (
          "float16_rank3_non_single_axis_uses_affine_arithmetic",
          (1, 2, 5),
          ElementType.FLOAT16,
          False,
      ),
      (
          "float16_single_axis_width_64_uses_dequantize",
          (1, 64),
          ElementType.FLOAT16,
          True,
      ),
      (
          "float16_rank4_without_trigger_uses_dequantize",
          (1, 2, 2, 5),
          ElementType.FLOAT16,
          True,
      ),
  )
  def test_internal_dynamic_activation_dequantize_lowering(
      self, shape, float_type, expect_dequantize_op
  ):
    params = quantization(0.125, -2)
    builder = ModelBuilder()
    x = builder.add_input("x", shape, float_type)
    stored = builder.add_tensor(
        "stored", shape, ElementType.INT8, quantization_parameters=params
    )
    y = builder.add_output("y", shape, float_type)
    builder.add_operator("QUANTIZE", [x], [stored])
    builder.add_operator("DEQUANTIZE", [stored], [y])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    if expect_dequantize_op:
      self.assertIn("coreai.dequantize", compiled.module_text)
    else:
      self.assertNotIn("coreai.dequantize", compiled.module_text)

  def test_float16_rank4_internal_dequantize_with_trigger_uses_affine_math(
      self,
  ):
    params = quantization(0.125, 0)
    trigger_shape = (1, 16, 8, 128)
    other_shape = (1, 2, 2, 5)
    builder = ModelBuilder()
    x1 = builder.add_input("x1", trigger_shape, ElementType.FLOAT16)
    q1 = builder.add_tensor(
        "q1", trigger_shape, ElementType.INT8, quantization_parameters=params
    )
    y1 = builder.add_output("y1", trigger_shape, ElementType.FLOAT16)
    x2 = builder.add_input("x2", other_shape, ElementType.FLOAT16)
    q2 = builder.add_tensor(
        "q2", other_shape, ElementType.INT8, quantization_parameters=params
    )
    y2 = builder.add_output("y2", other_shape, ElementType.FLOAT16)
    builder.add_operator("QUANTIZE", [x1], [q1])
    builder.add_operator("DEQUANTIZE", [q1], [y1])
    builder.add_operator("QUANTIZE", [x2], [q2])
    builder.add_operator("DEQUANTIZE", [q2], [y2])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    self.assertNotIn("coreai.dequantize", compiled.module_text)

  @parameterized.named_parameters(
      ("int4_per_tensor", ElementType.INT4, 0.25, 1, None),
      ("int4_per_channel", ElementType.INT4, [0.1, 0.2, 0.3], [0, 1, -1], 0),
      ("int2_per_tensor", ElementType.INT2, 0.5, 0, None),
      ("int2_per_channel", ElementType.INT2, [0.5, 1.0, 2.0, 4.0], 0, 1),
  )
  def test_sub_byte_constant_stays_compressed(
      self, element_type, scales, zero_points, axis
  ):
    codes = _codes(element_type, (3, 4))
    params = quantization(scales, zero_points, axis or 0)
    model = _dequantize_model((3, 4), element_type, params, constant=codes)
    compiled = self.compile_model(_with_input(model), _REGISTRY)
    bits = 4 if element_type == ElementType.INT4 else 2
    # The weights are a packed sub-byte constant, dequantized on device.
    self.assertIn(f"xsi{bits}>", compiled.module_text)
    self.assertIn("blockwise_shift_scale", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [np.zeros((3, 4), np.float32)]
    )
    self.assert_outputs_close(
        outputs, {"y": _dequantize(codes, scales, zero_points, axis or 0)}
    )

  def test_large_int2_constant_upcasts_to_int4_storage(self):
    codes = _codes(ElementType.INT2, (32, 32))
    params = quantization(0.5, 0)
    model = _dequantize_model(
        (32, 32), ElementType.INT2, params, constant=codes
    )
    compiled = self.compile_model(_with_input(model), _REGISTRY)
    self.assertIn("xsi4>", compiled.module_text)
    self.assertIn("blockwise_shift_scale", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [np.zeros((32, 32), np.float32)]
    )
    self.assert_outputs_close(outputs, {"y": _dequantize(codes, 0.5, 0)})

  def test_int32_quantized_constant(self):
    # Quantized biases are INT32.
    codes = np.array([[-70000, 0, 12345]], np.int32)
    model = _dequantize_model(
        (1, 3), ElementType.INT32, quantization(1e-4), constant=codes
    )
    outputs = self.compile_and_run(
        _with_input(model), _REGISTRY, [np.zeros((1, 3), np.float32)]
    )
    self.assert_outputs_close(outputs, {"y": codes * 1e-4})

  @parameterized.named_parameters(
      ("int4_with_zero_points", ElementType.INT4, True, np.float16),
      ("int4_symmetric", ElementType.INT4, False, np.float32),
      ("int8_with_zero_points", ElementType.INT8, True, np.float32),
      ("int2_symmetric", ElementType.INT2, False, np.float16),
  )
  def test_blockwise_constant(self, element_type, with_zero_points, scale_type):
    rows, columns, block = 3, 8, 4
    codes = _codes(element_type, (rows, columns))
    scales = (
        np.arange(1, rows * columns // block + 1).reshape(rows, -1) * 0.125
    ).astype(scale_type)
    zero_points = None
    if with_zero_points:
      low, high = _storage_range(element_type)
      zero_points = np.clip(
          np.arange(rows * columns // block).reshape(rows, -1) - 2, low, high
      ).astype(np.int8)
    builder = _dequantize_model(
        (rows, columns), element_type, None, constant=codes
    )
    model = _with_blockwise_quantization(
        builder.build(), "x", scales, zero_points, block
    )
    compiled = self.compile_model(
        _with_input_ir(model, (rows, columns)), _REGISTRY
    )
    self.assertIn("blockwise_shift_scale", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [np.zeros((rows, columns), np.float32)]
    )
    expanded_scales = np.repeat(scales.astype(np.float64), block, axis=-1)
    expanded_zero_points = (
        0.0
        if zero_points is None
        else np.repeat(zero_points.astype(np.float64), block, axis=-1)
    )
    expected = (codes.astype(np.float64) - expanded_zero_points) * (
        expanded_scales
    )
    self.assert_outputs_close(outputs, {"y": expected})

  def test_materialize_lowering_folds_blockwise_int4_constant(self):
    rows, columns, block = 3, 8, 4
    codes = _codes(ElementType.INT4, (rows, columns))
    scales = (
        np.arange(1, rows * columns // block + 1).reshape(rows, -1) * 0.125
    ).astype(np.float16)
    builder = _dequantize_model(
        (rows, columns),
        ElementType.INT4,
        None,
        constant=codes,
    )
    model = _with_blockwise_quantization(
        builder.build(), "x", scales, None, block
    )
    compiled = self.compile_model(
        _with_input_ir(model, (rows, columns)),
        _REGISTRY,
        options=CompilerOptions(lowerings={"DEQUANTIZE": "materialize"}),
    )
    self.assertNotIn("blockwise_shift_scale", compiled.module_text)
    self.assertNotIn("coreai.dequantize", compiled.module_text)
    self.assertNotIn("si4", compiled.module_text)
    outputs = op_test_harness.run_graph(
        compiled, [np.zeros((rows, columns), np.float32)]
    )
    expanded_scales = np.repeat(scales.astype(np.float64), block, axis=-1)
    expected = codes.astype(np.float64) * expanded_scales
    self.assert_outputs_close(outputs, {"y": expected})

  def test_materialize_lowering_folds_int8_constant_and_keeps_dynamic_dequant(
      self,
  ):
    codes = _codes(ElementType.INT8, (3, 4))
    params = quantization([0.1, 0.2, 0.3], [0, 1, -1], 0)
    const_model = _with_input(
        _dequantize_model((3, 4), ElementType.INT8, params, constant=codes)
    )
    opts = CompilerOptions(lowerings={"DEQUANTIZE": "materialize"})
    const_compiled = self.compile_model(const_model, _REGISTRY, options=opts)
    self.assertNotIn("blockwise_shift_scale", const_compiled.module_text)
    self.assertNotIn("coreai.dequantize", const_compiled.module_text)
    outputs = op_test_harness.run_graph(
        const_compiled, [np.zeros((3, 4), np.float32)]
    )
    self.assert_outputs_close(
        outputs, {"y": _dequantize(codes, [0.1, 0.2, 0.3], [0, 1, -1], 0)}
    )

    dynamic_model = _dequantize_model(
        (2, 5), ElementType.INT8, quantization(0.05, -3)
    )
    dynamic_compiled = self.compile_model(
        dynamic_model.to_bytes(), _REGISTRY, options=opts
    )
    self.assertNotIn("blockwise_shift_scale", dynamic_compiled.module_text)
    self.assertIn("coreai.dequantize", dynamic_compiled.module_text)

  def test_float16_output(self):
    codes = _codes(ElementType.INT8, (4,))
    model = _dequantize_model(
        (4,),
        ElementType.INT8,
        quantization(0.1, 2),
        output_type=ElementType.FLOAT16,
    )
    outputs = self.compile_and_run(model.to_bytes(), _REGISTRY, [codes])
    self.assertEqual(outputs["y"].dtype, np.dtype(np.float16))
    self.assert_outputs_close(outputs, {"y": _dequantize(codes, 0.1, 2)})

  @parameterized.named_parameters(
      ("f16_to_f32", ElementType.FLOAT16, np.float16, ElementType.FLOAT32),
      ("f32_to_f16", ElementType.FLOAT32, np.float32, ElementType.FLOAT16),
      ("f32_to_f32", ElementType.FLOAT32, np.float32, ElementType.FLOAT32),
  )
  def test_floating_input_is_converted(self, input_type, dtype, output_type):
    # TFLite's DEQUANTIZE of float16 weights; any floating pair is accepted.
    x = np.array([0.5, -1.25, 1024.0], dtype)
    builder = ModelBuilder()
    inp = builder.add_input("x", (3,), input_type)
    out = builder.add_output("y", (3,), output_type)
    builder.add_operator("DEQUANTIZE", [inp], [out])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, output_type.numpy_dtype)
    self.assert_outputs_close(outputs, {"y": x.astype(np.float64)})

  def test_rejects_unquantized_integers(self):
    model = _dequantize_model((2,), ElementType.INT32, None)
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        UnsupportedConfigurationError,
        r"DEQUANTIZE: input tensor 0 \('x'\) is INT32 without quantization"
        " parameters",
    )

  def test_rejects_integer_output(self):
    model = _dequantize_model(
        (2,),
        ElementType.INT8,
        quantization(0.5),
        output_type=ElementType.INT32,
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"DEQUANTIZE: output tensor 1 \('y'\) must be FLOAT32 or FLOAT16",
    )

  def test_rejects_mismatched_per_channel_scales(self):
    model = _dequantize_model(
        (2, 3), ElementType.INT8, quantization([0.1, 0.2], 0, 1)
    )
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"Tensor 0 \('x'\): 2 scales for quantized dimension 1 of size 3",
    )

  def test_rejects_mismatched_blocks(self):
    codes = _codes(ElementType.INT4, (2, 6))
    builder = _dequantize_model((2, 6), ElementType.INT4, None, constant=codes)
    model = _with_blockwise_quantization(
        builder.build(), "x", np.ones((2, 2), np.float32), None, 4
    )
    self.assert_lowering_fails(
        _with_input_ir(model, (2, 6)),
        _REGISTRY,
        ValueError,
        r"DEQUANTIZE: block-wise quantization of tensor \d+ \('x'\) does not"
        " fit its shape: Last dimension 6 is not a multiple of the block size"
        " 4",
    )

  def test_rejects_blockwise_int16(self):
    codes = _codes(ElementType.INT16, (2, 4))
    builder = _dequantize_model((2, 4), ElementType.INT16, None, constant=codes)
    model = _with_blockwise_quantization(
        builder.build(), "x", np.ones((2, 1), np.float32), None, 4
    )
    self.assert_lowering_fails(
        _with_input_ir(model, (2, 4)),
        _REGISTRY,
        UnsupportedConfigurationError,
        r"DEQUANTIZE: block-wise quantized INT16 storage \(tensor \d+ \('x'\)\)"
        " is not supported",
    )

  def test_rejects_runtime_block_scales(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4), ElementType.INT8)
    scales = builder.add_input("scales", (2, 1))
    y = builder.add_output("y", (2, 4))
    builder.add_operator("DEQUANTIZE", [x], [y])
    model = builder.build()
    subgraph = model.subgraph(0)
    subgraph.tensors[x].set_quantization(
        ir.BlockWiseQuantization(subgraph.tensors[scales], None, 4)
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        "DEQUANTIZE: .*Block-wise scales must be a constant tensor",
        infer_shapes=False,
    )

  def test_rejects_unsupported_storage(self):
    model = _dequantize_model((2,), ElementType.UINT16, quantization(0.5))
    self.assert_lowering_fails(
        model.to_bytes(),
        _REGISTRY,
        ValueError,
        r"DEQUANTIZE: quantized input tensor 0 \('x'\) must be INT16 or INT2"
        " or INT32 or INT4 or INT8 or UINT8, got UINT16",
        infer_shapes=False,
    )


class QuantizeTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _quantize_model(
      self,
      shape: tuple[int, ...],
      output_type: ElementType,
      params: Any,
      *,
      input_type: ElementType = ElementType.FLOAT32,
      input_params: Any = None,
  ) -> bytes:
    builder = ModelBuilder()
    x = builder.add_input(
        "x", shape, input_type, quantization_parameters=input_params
    )
    y = builder.add_output(
        "y", shape, output_type, quantization_parameters=params
    )
    builder.add_operator("QUANTIZE", [x], [y])
    return builder.to_bytes()

  @parameterized.named_parameters(
      ("int8", ElementType.INT8, 0.05, -3),
      ("uint8", ElementType.UINT8, 0.02, 128),
      ("int16", ElementType.INT16, 0.001, 5),
  )
  def test_per_tensor(self, element_type, scale, zero_point):
    low, high = _storage_range(element_type)
    # Values away from rounding ties, spanning beyond the storage range to
    # exercise saturation.
    codes = np.linspace(low - 20, high + 20, 24) + 0.3
    real = ((codes - zero_point) * scale).astype(np.float32).reshape(2, 12)
    model = self._quantize_model(
        (2, 12), element_type, quantization(scale, zero_point)
    )
    outputs = self.compile_and_run(model, _REGISTRY, [real])
    self.assertEqual(outputs["y"].dtype, element_type.numpy_dtype)
    self.assert_outputs_close(
        outputs,
        {"y": _quantize(real, scale, zero_point, element_type)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_per_tensor_is_exact_away_from_ties(self):
    real = np.array([-1.3, -0.2, 0.0, 0.7, 2.6, 100.0, -100.0], np.float32)
    model = self._quantize_model((7,), ElementType.INT8, quantization(0.1, 4))
    outputs = self.compile_and_run(model, _REGISTRY, [real])
    self.assert_outputs_close(
        outputs, {"y": np.array([-9, 2, 4, 11, 30, 127, -128], np.int8)}
    )

  @parameterized.named_parameters(
      ("int8", ElementType.INT8, 3),
      ("uint8", ElementType.UINT8, 128),
      ("int16", ElementType.INT16, -7),
  )
  def test_per_tensor_rounds_ties_away_from_zero(
      self, element_type, zero_point
  ):
    # Exact quotients -2.5, -0.5, 0.5, 1.5 and 2.5 (half to even would give
    # -2, 0, 0, 2 and 2).
    real = np.array([-0.625, -0.125, 0.125, 0.375, 0.625], np.float32)
    model = self._quantize_model(
        (5,), element_type, quantization(0.25, zero_point)
    )
    outputs = self.compile_and_run(model, _REGISTRY, [real])
    expected = np.array([-3, -1, 1, 2, 3]) + zero_point
    self.assert_outputs_close(
        outputs, {"y": expected.astype(element_type.numpy_dtype)}
    )

  def test_per_channel(self):
    real = _rng().uniform(-3.0, 3.0, (2, 3)).astype(np.float32)
    scales, zero_points = [0.02, 0.05, 0.1], [0, 3, -4]
    model = self._quantize_model(
        (2, 3), ElementType.INT8, quantization(scales, zero_points, 1)
    )
    outputs = self.compile_and_run(model, _REGISTRY, [real])
    self.assert_outputs_close(
        outputs,
        {"y": _quantize(real, scales, zero_points, ElementType.INT8, 1)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  def test_float16_input(self):
    real = np.array([-1.0, -0.26, 0.24, 0.9, 3.0], np.float16)
    model = self._quantize_model(
        (5,),
        ElementType.INT8,
        quantization(0.125, 1),
        input_type=ElementType.FLOAT16,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [real])
    self.assert_outputs_close(
        outputs,
        {"y": _quantize(real, 0.125, 1, ElementType.INT8)},
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  @parameterized.named_parameters(
      (
          "int8_to_int8",
          ElementType.INT8,
          quantization(0.1, 2),
          ElementType.INT8,
          quantization(0.25, -1),
      ),
      (
          "uint8_to_int8",
          ElementType.UINT8,
          quantization(0.05, 128),
          ElementType.INT8,
          quantization(0.05, 0),
      ),
  )
  def test_requantize(self, input_type, input_params, output_type, params):
    codes = _codes(input_type, (2, 6))
    model = self._quantize_model(
        (2, 6),
        output_type,
        params,
        input_type=input_type,
        input_params=input_params,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [codes])
    real = _dequantize(codes, input_params.scale[0], input_params.zeroPoint[0])
    self.assert_outputs_close(
        outputs,
        {
            "y": _quantize(
                real, params.scale[0], params.zeroPoint[0], output_type
            )
        },
        tolerance=op_test_harness.QUANTIZED_TOLERANCE,
    )

  @parameterized.named_parameters(
      ("int4_per_tensor", ElementType.INT4, quantization(0.25, 1)),
      (
          "int4_per_channel",
          ElementType.INT4,
          quantization([0.25, 0.5], [0, 1], 0),
      ),
      ("int2_per_tensor", ElementType.INT2, quantization(0.5, 0)),
  )
  def test_sub_byte_round_trip(self, element_type, params):
    # QUANTIZE to sub-byte storage followed by DEQUANTIZE (emulated
    # re-quantization of an activation).
    real = _rng().uniform(-3.0, 3.0, (2, 4)).astype(np.float32)
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    stored = builder.add_tensor(
        "stored", (2, 4), element_type, quantization_parameters=params
    )
    y = builder.add_output("y", (2, 4))
    builder.add_operator("QUANTIZE", [x], [stored])
    builder.add_operator("DEQUANTIZE", [stored], [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [real])
    scales, zero_points = np.asarray(params.scale), np.asarray(params.zeroPoint)
    codes = _quantize(real, scales, zero_points, element_type, 0)
    expected = _dequantize(codes, scales, zero_points, 0)
    # One quantization step of tolerance at rounding ties.
    self.assert_outputs_close(
        outputs,
        {"y": expected},
        tolerance=op_test_harness.Tolerance(rtol=0.0, atol=float(scales.max())),
    )

  def test_blockwise_round_trip(self):
    rows, columns, block = 2, 8, 4
    real = _rng().uniform(-2.0, 2.0, (rows, columns)).astype(np.float32)
    scales = np.array([[0.25, 0.5], [0.125, 1.0]], np.float32)
    builder = ModelBuilder()
    x = builder.add_input("x", (rows, columns))
    stored = builder.add_tensor("stored", (rows, columns), ElementType.INT8)
    y = builder.add_output("y", (rows, columns))
    builder.add_operator("QUANTIZE", [x], [stored])
    builder.add_operator("DEQUANTIZE", [stored], [y])
    model = _with_blockwise_quantization(
        builder.build(), "stored", scales, None, block
    )
    outputs = self.compile_and_run(model, _REGISTRY, [real])
    expanded = np.repeat(scales.astype(np.float64), block, axis=-1)
    codes = np.clip(np.rint(real / expanded), -128, 127)
    self.assert_outputs_close(
        outputs,
        {"y": codes * expanded},
        tolerance=op_test_harness.Tolerance(rtol=0.0, atol=1.0),
    )

  def test_rejects_float_output(self):
    model = self._quantize_model((2,), ElementType.FLOAT16, None)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"QUANTIZE: output tensor 1 \('y'\) must be a quantized integer"
        " tensor, got FLOAT16",
    )

  def test_rejects_unquantized_integer_output(self):
    model = self._quantize_model((2,), ElementType.INT8, None)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"QUANTIZE: output tensor 1 \('y'\) must be a quantized integer"
        " tensor, got INT8",
    )

  def test_rejects_unquantized_integer_input(self):
    model = self._quantize_model(
        (2,),
        ElementType.INT8,
        quantization(0.5),
        input_type=ElementType.INT32,
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        r"QUANTIZE: input tensor 0 \('x'\) is INT32 without quantization"
        " parameters",
    )

  def test_registration_traits(self):
    self.assertEqual(set(quant.REGISTRATIONS), {"QUANTIZE", "DEQUANTIZE"})
    for name, registration in quant.REGISTRATIONS.items():
      with self.subTest(name):
        self.assertEqual(registration.layout_class, LayoutClass.AGNOSTIC)
        self.assertTrue(registration.natively_quantized)
        self.assertEqual(registration.parameter_inputs, ())
        self.assertEqual(registration.narrowable_inputs, ())
        self.assertEqual(registration.precision_sensitive_inputs, ())
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertFalse(registration.handles_fused_activation)


def _with_input(builder: ModelBuilder) -> ir.Model:
  """Adds a float input of the output's shape, combined with the output.

  CoreAI graphs need at least one input; models that only dequantize a
  constant get a zero-valued input added to the result (`y = x + w`).

  Args:
    builder: Builder whose subgraph output is a dequantized constant.

  Returns:
    An `ir.Model` with an extra zero-valued float input added to the output.
  """
  model = builder.build()
  subgraph = model.subgraph(0)
  (output,) = subgraph.outputs
  return _with_input_ir(model, tuple(output.shape or ()))


def _with_input_ir(model: ir.Model, shape: tuple[int, ...]) -> ir.Model:
  """IR variant of `_with_input`: `y = DEQUANTIZE(w)` becomes `x + w`."""
  subgraph = model.subgraph(0)
  (dequantized,) = subgraph.outputs
  dequantized.set_name("dequantized")
  x = subgraph.add_tensor(
      shape=shape, element_type=ElementType.FLOAT32, name="input"
  )
  total = subgraph.add_tensor(
      shape=shape, element_type=ElementType.FLOAT32, name="y"
  )
  subgraph.add_op(ir.OpCode.ADD, inputs=[x, dequantized], outputs=[total])
  subgraph.set_inputs([x])
  subgraph.set_outputs([total])
  return model


if __name__ == "__main__":
  googletest.main()
