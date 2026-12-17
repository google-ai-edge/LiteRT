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

"""Compile-and-run tests for ops.composite."""

from collections.abc import Mapping
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import all_ops
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import composite
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
UnsupportedConfigurationError = common.UnsupportedConfigurationError
quantization = tflite_model_builder.quantization
stablehlo_composite_options = tflite_model_builder.stablehlo_composite_options

_REGISTRY = registry.build_registry(
    composite.REGISTRATIONS, quant.REGISTRATIONS
)


def _rms_norm_ref(
    x: np.ndarray, scale: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
  x_f32 = x.astype(np.float32)
  mean_sq = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
  normalized = x_f32 / np.sqrt(mean_sq + np.float32(eps))
  return normalized.astype(x.dtype) * scale


def _rms_norm_model(
    x_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    *,
    out_shape: tuple[int, ...] | None = None,
    element_type: ElementType = ElementType.FLOAT32,
    scale_constant: np.ndarray | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> bytes:
  builder = ModelBuilder()
  x = builder.add_input("x", x_shape, element_type)
  if scale_constant is None:
    scale = builder.add_input("scale", scale_shape, element_type)
  else:
    scale = builder.add_constant(
        "scale", scale_constant, element_type, shape=scale_shape
    )
  y = builder.add_output(
      "y", x_shape if out_shape is None else out_shape, element_type
  )
  builder.add_operator(
      "STABLEHLO_COMPOSITE",
      [x, scale],
      [y],
      options2=stablehlo_composite_options("odml.rms_norm", -1, attributes),
  )
  return builder.to_bytes()


def _add_rms_norm_decomposition(
    builder: ModelBuilder, shape: tuple[int, ...]
) -> ModelBuilder:
  """Appends a standard FLOAT32 `odml.rms_norm` decomposition subgraph."""
  decomp = builder.add_subgraph(f"rms_norm_{builder.num_subgraphs}")
  dx = decomp.add_input("dx", shape)
  dscale = decomp.add_input("dscale", (shape[-1],))
  var_shape = (*shape[:-1], 1)
  sq = decomp.add_tensor("sq", shape)
  var = decomp.add_tensor("var", var_shape)
  var_eps = decomp.add_tensor("var_eps", var_shape)
  inv = decomp.add_tensor("inv", var_shape)
  normed = decomp.add_tensor("normed", shape)
  dy = decomp.add_output("dy", shape)
  decomp.add_operator("MUL", [dx, dx], [sq], schema_fb.MulOptionsT())
  reducer = schema_fb.ReducerOptionsT()
  reducer.keepDims = True
  axis = decomp.add_constant("axis", np.array([-1], np.int32))
  decomp.add_operator("MEAN", [sq, axis], [var], reducer)
  eps = decomp.add_constant("eps", np.array(1e-6, np.float32))
  decomp.add_operator("ADD", [var, eps], [var_eps], schema_fb.AddOptionsT())
  decomp.add_operator("RSQRT", [var_eps], [inv])
  decomp.add_operator("MUL", [dx, inv], [normed], schema_fb.MulOptionsT())
  decomp.add_operator("MUL", [normed, dscale], [dy], schema_fb.MulOptionsT())
  return decomp


def _rms_norm_cases():
  """Named parameter cases for `test_rms_norm`."""
  cases = []
  for lowering_name in ("composite", "primitive"):
    for shape_name, x_shape, scale_shape, eps in (
        ("rank2_default_eps", (2, 16), (16,), None),
        ("rank3_1d_scale", (1, 4, 16), (16,), 1e-6),
        ("rank3_3d_scale_custom_eps", (1, 4, 16), (1, 1, 16), 1e-5),
        ("rank4", (1, 4, 3, 8), (8,), 1e-6),
    ):
      for label, element_type, dtype in (
          ("f32", ElementType.FLOAT32, np.float32),
          ("f16", ElementType.FLOAT16, np.float16),
      ):
        cases.append((
            f"{lowering_name}_{shape_name}_{label}",
            lowering_name,
            x_shape,
            scale_shape,
            eps,
            element_type,
            dtype,
        ))
  return cases


class CompositeTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def test_rms_norm_composite_declaration_golden(self):
    declaration = composites.composite_declaration_text(
        composite.RMS_NORM_COMPOSITE,
        composite.RMS_NORM_INPUT_NAMES,
        ("output",),
        {"axes": -1, "eps": 1e-6},
    )
    self.assertEqual(
        declaration,
        '#coreai.composite_declaration<"rms_norm" = {input_names ='
        ' ["input", "scale"], op_attrs = {axes = -1 : si64, eps = 1.0e-06 :'
        ' f32, version = 1 : si64}, output_names = ["output"]}>',
    )

  @parameterized.named_parameters(*_rms_norm_cases())
  def test_rms_norm(
      self, lowering_name, x_shape, scale_shape, eps, element_type, dtype
  ):
    rng = np.random.default_rng(20261013)
    x = rng.uniform(-2.5, 2.5, x_shape).astype(dtype)
    scale = rng.uniform(0.5, 1.5, scale_shape).astype(dtype)
    attributes = None if eps is None else {"epsilon": eps}
    effective_eps = 1e-6 if eps is None else eps
    model = _rms_norm_model(
        x_shape,
        scale_shape,
        element_type=element_type,
        scale_constant=scale,
        attributes=attributes,
    )
    options = CompilerOptions(lowerings={composite.RMS_NORM_OP: lowering_name})
    compiled = self.compile_model(
        model, _REGISTRY, options=options, infer_shapes=False
    )
    if lowering_name == "composite":
      self.assertIn("composite_declaration", compiled.module_text)
      self.assertIn("rms_norm_0", compiled.module_text)
    else:
      self.assertNotIn("composite_declaration", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(
        outputs, {"y": _rms_norm_ref(x, scale, effective_eps)}
    )

  @parameterized.named_parameters(
      ("composite", "composite"),
      ("primitive", "primitive"),
  )
  def test_rms_norm_float16_does_not_overflow_on_large_inputs(
      self, lowering_name
  ):
    # `300.0 ** 2 = 90000.0` overflows float16 (max 65504), so internal
    # statistics must be computed in float32.
    x = np.array([[300.0, -300.0, 300.0, -300.0]], dtype=np.float16)
    scale = np.array([1.0, 2.0, 0.5, -1.0], dtype=np.float16)
    model = _rms_norm_model(
        (1, 4),
        (4,),
        element_type=ElementType.FLOAT16,
        scale_constant=scale,
        attributes={"epsilon": 1e-6},
    )
    outputs = self.compile_and_run(
        model,
        _REGISTRY,
        [x],
        options=CompilerOptions(
            lowerings={composite.RMS_NORM_OP: lowering_name}
        ),
        infer_shapes=False,
    )
    self.assertTrue(np.all(np.isfinite(outputs["y"])))
    self.assert_outputs_close(outputs, {"y": _rms_norm_ref(x, scale, 1e-6)})

  def test_rms_norm_with_dequantized_scale_constant(self):
    # EmbG2 stores RMSNorm scale weights as INT8 quantized constants that the
    # precision pass wraps in an explicit DEQUANTIZE.
    x = np.linspace(-2.0, 2.0, 8, dtype=np.float32).reshape(2, 4)
    scale_codes = np.array([50, -25, 100, 75], dtype=np.int8)
    builder = ModelBuilder()
    x_idx = builder.add_input("x", (2, 4))
    scale_stored = builder.add_constant(
        "scale_q",
        scale_codes,
        ElementType.INT8,
        quantization_parameters=quantization(0.02, 0),
    )
    scale_real = builder.add_tensor("scale", (4,))
    builder.add_operator("DEQUANTIZE", [scale_stored], [scale_real])
    y = builder.add_output("y", (2, 4))
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x_idx, scale_real],
        [y],
        options2=stablehlo_composite_options(
            "odml.rms_norm", -1, {"epsilon": 1e-6}
        ),
    )
    outputs = self.compile_and_run(
        builder.to_bytes(), _REGISTRY, [x], infer_shapes=False
    )
    expected = _rms_norm_ref(
        x, scale_codes.astype(np.float32) * np.float32(0.02), 1e-6
    )
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("composite", "composite"),
      ("primitive", "primitive"),
  )
  def test_rms_norm_default_transforms_fp16_int8_scale(self, lowering_name):
    # End to end through `defaults.default_transforms()`: the composite pass
    # keeps the composite (standard decomposition) and the precision pass
    # dequantizes the INT8 scale and runs the model in FLOAT16.
    x_shape = (1, 4, 16)
    rng = np.random.default_rng(20261030)
    x = rng.uniform(-2.0, 2.0, x_shape).astype(np.float32)
    scale_codes = rng.integers(25, 100, (16,)).astype(np.int8)
    builder = ModelBuilder()
    x_idx = builder.add_input("x", x_shape)
    scale = builder.add_constant(
        "scale_q",
        scale_codes,
        ElementType.INT8,
        quantization_parameters=quantization(0.02, 0),
    )
    y = builder.add_output("y", x_shape)
    decomp = _add_rms_norm_decomposition(builder, x_shape)
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x_idx, scale],
        [y],
        options2=stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    options = CompilerOptions(
        precision=options_lib.Precision.FP16,
        lowerings={composite.RMS_NORM_OP: lowering_name},
    )
    compiled = self.compile_model(
        builder.to_bytes(),
        all_ops.default_registry(),
        options=options,
        transforms=defaults.default_transforms(),
    )
    if lowering_name == "composite":
      self.assertIn("composite_declaration", compiled.module_text)
    else:
      self.assertNotIn("composite_declaration", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    expected = _rms_norm_ref(
        x, scale_codes.astype(np.float32) * np.float32(0.02), 1e-6
    )
    self.assert_outputs_close(outputs, {"y": expected}, options=options)

  def test_rms_norm_composite_cache_shares_matching_signatures(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    s1 = builder.add_constant("s1", np.ones((4,), dtype=np.float32))
    s2 = builder.add_constant("s2", np.full((4,), 2.0, dtype=np.float32))
    mid = builder.add_tensor("mid", (2, 4))
    y = builder.add_output("y", (2, 4))
    opts = stablehlo_composite_options("odml.rms_norm", -1, {"epsilon": 1e-6})
    builder.add_operator("STABLEHLO_COMPOSITE", [x, s1], [mid], options2=opts)
    builder.add_operator("STABLEHLO_COMPOSITE", [mid, s2], [y], options2=opts)
    compiled = self.compile_model(
        builder.to_bytes(), _REGISTRY, infer_shapes=False
    )
    self.assertIn("rms_norm_0", compiled.module_text)
    self.assertNotIn("rms_norm_1", compiled.module_text)

  def test_rms_norm_composite_cache_distinguishes_different_epsilons(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    s1 = builder.add_constant("s1", np.ones((4,), dtype=np.float32))
    s2 = builder.add_constant("s2", np.ones((4,), dtype=np.float32))
    mid = builder.add_tensor("mid", (2, 4))
    y = builder.add_output("y", (2, 4))
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, s1],
        [mid],
        options2=stablehlo_composite_options(
            "odml.rms_norm", -1, {"epsilon": 1e-6}
        ),
    )
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [mid, s2],
        [y],
        options2=stablehlo_composite_options(
            "odml.rms_norm", -1, {"epsilon": 1e-5}
        ),
    )
    compiled = self.compile_model(
        builder.to_bytes(), _REGISTRY, infer_shapes=False
    )
    self.assertIn("rms_norm_0", compiled.module_text)
    self.assertIn("rms_norm_1", compiled.module_text)

  def test_rms_norm_emits_composite_for_unaligned_sequence_length(self):
    rng = np.random.default_rng(20261014)
    x = rng.uniform(-2.0, 2.0, (1, 18, 4)).astype(np.float32)
    scale = rng.uniform(0.5, 1.5, (4,)).astype(np.float32)
    model = _rms_norm_model(
        (1, 18, 4),
        (4,),
        scale_constant=scale,
        attributes={"epsilon": 1e-6},
    )
    compiled = self.compile_model(model, _REGISTRY, infer_shapes=False)
    self.assertIn("composite_declaration", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    self.assert_outputs_close(outputs, {"y": _rms_norm_ref(x, scale, 1e-6)})

  def test_rms_norm_rejects_unlowered_decomposition_choice(self):
    model = _rms_norm_model((2, 4), (4,))
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        r"lowering='decomposition' requires"
        r" transforms\.composites\.composite_pass to run before lowering, and"
        " the composite to reference a valid decomposition subgraph",
        options=CompilerOptions(
            lowerings={composite.RMS_NORM_OP: "decomposition"}
        ),
        infer_shapes=False,
    )

  def test_rms_norm_rejects_integer_tensors(self):
    model = _rms_norm_model((2, 4), (4,), element_type=ElementType.INT32)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        r"STABLEHLO_COMPOSITE:odml\.rms_norm on INT32 tensors is not supported",
        infer_shapes=False,
    )

  def test_rms_norm_rejects_scalar_input(self):
    model = _rms_norm_model((), ())
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"STABLEHLO_COMPOSITE:odml\.rms_norm needs an input of rank one or"
        " more",
        infer_shapes=False,
    )

  @parameterized.named_parameters(
      ("wrong_channel", (2, 4), (3,)),
      ("non_unit_leading_dim", (2, 4), (2, 4)),
      ("higher_rank_scale", (2, 4), (1, 1, 4)),
      ("scalar_scale", (2, 4), ()),
  )
  def test_rms_norm_rejects_invalid_scale_shape(self, x_shape, scale_shape):
    model = _rms_norm_model(x_shape, scale_shape)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"STABLEHLO_COMPOSITE:odml\.rms_norm: scale shape",
        infer_shapes=False,
    )

  @parameterized.named_parameters(
      ("zero", 0.0),
      ("negative", -1e-6),
  )
  def test_rms_norm_rejects_non_positive_epsilon(self, eps):
    model = _rms_norm_model((2, 4), (4,), attributes={"epsilon": eps})
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"STABLEHLO_COMPOSITE:odml\.rms_norm: epsilon must be finite and"
        " positive",
        infer_shapes=False,
    )

  def test_rms_norm_rejects_bool_epsilon(self):
    # `float(True) == 1.0` would otherwise pass as a valid epsilon.
    model = _rms_norm_model((2, 4), (4,), attributes={"epsilon": True})
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"STABLEHLO_COMPOSITE:odml\.rms_norm: epsilon must be a number, got"
        " True",
        infer_shapes=False,
    )

  def test_rms_norm_rejects_unknown_attribute(self):
    model = _rms_norm_model(
        (2, 4), (4,), attributes={"epsilon": 1e-6, "axis": 0}
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        UnsupportedConfigurationError,
        r"STABLEHLO_COMPOSITE:odml\.rms_norm: unsupported composite attributes"
        r" \['axis'\]",
        infer_shapes=False,
    )

  def test_registration_traits(self):
    self.assertEqual(set(composite.REGISTRATIONS), {composite.RMS_NORM_OP})
    reg = composite.REGISTRATIONS[composite.RMS_NORM_OP]
    self.assertEqual(reg.layout_class, LayoutClass.OPAQUE)
    self.assertEqual(reg.parameter_inputs, ())
    self.assertEqual(reg.narrowable_inputs, ())
    self.assertEqual(reg.precision_sensitive_inputs, ())
    self.assertIsNone(reg.data_inputs)
    self.assertIsNone(reg.axis_remap)
    self.assertFalse(reg.handles_fused_activation)
    self.assertFalse(reg.natively_quantized)
    self.assertEqual(reg.name, "translate_rms_norm")


if __name__ == "__main__":
  googletest.main()
