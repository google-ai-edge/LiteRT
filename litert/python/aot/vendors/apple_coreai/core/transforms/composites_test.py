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

"""Unit tests for `transforms/composites.py`."""

import warnings

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import composites
from litert.python.aot.vendors.apple_coreai.core.transforms import precision
from litert.python.aot.vendors.apple_coreai.core.transforms import test_util
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
ModelBuilder = tflite_model_builder.ModelBuilder
OpCode = ir.OpCode
Precision = options_lib.Precision

REGISTRY = test_util.make_registry()


def _add_rms_norm_decomposition(
    builder: ModelBuilder,
    shape: tuple[int, ...] = (1, 4, 8),
    *,
    square: str = "MUL",
    axis: int = -1,
) -> ModelBuilder:
  """Appends a standard `odml.rms_norm` decomposition subgraph to `builder`."""
  decomp = builder.add_subgraph(f"rms_norm_{builder.num_subgraphs}")
  dx = decomp.add_input("dx", shape)
  dscale = decomp.add_input("dscale", (shape[-1],))
  sq = decomp.add_tensor("sq", shape)
  var_shape = (*shape[:-1], 1)
  var = decomp.add_tensor("var", var_shape)
  var_eps = decomp.add_tensor("var_eps", var_shape)
  inv = decomp.add_tensor("inv", var_shape)
  normed = decomp.add_tensor("normed", shape)
  dy = decomp.add_output("dy", shape)

  if square == "POW":
    two = decomp.add_constant("two", np.array(2.0, np.float32))
    decomp.add_operator("POW", [dx, two], [sq])
  else:
    decomp.add_operator("MUL", [dx, dx], [sq], schema_fb.MulOptionsT())
  reducer = schema_fb.ReducerOptionsT()
  reducer.keepDims = True
  axis_const = decomp.add_constant("axis", np.array([axis], np.int32))
  decomp.add_operator("MEAN", [sq, axis_const], [var], reducer)
  eps = decomp.add_constant("eps", np.array(1e-6, np.float32))
  decomp.add_operator("ADD", [var, eps], [var_eps], schema_fb.AddOptionsT())
  decomp.add_operator("RSQRT", [var_eps], [inv])
  decomp.add_operator("MUL", [dx, inv], [normed], schema_fb.MulOptionsT())
  decomp.add_operator("MUL", [normed, dscale], [dy], schema_fb.MulOptionsT())
  return decomp


def _add_rms_norm_variant(
    builder: ModelBuilder, variant: str, shape: tuple[int, ...] = (1, 4, 8)
) -> ModelBuilder:
  """Appends an `odml.rms_norm` decomposition subgraph shaped by `variant`.

  Supported variants compute `x * rsqrt(mean(x * x) + eps) * scale` in
  another form; the others compute something else.

  Args:
    builder: The model builder.
    variant: One of "cast_x", "reshape_scale", "scale_first", "inv_times_scale",
      "ones_factor", "sum_mul_inv_d", "sum_mul_inv_d_lhs",
      "sum_mul_inv_d_nokeepdims", "sum_div_d" (supported), "gemma_offset",
      "bias_output", "extra_factor", "relu_output", "mean_of_x",
      "sum_wrong_scale", "sum_wrong_divisor", "sum_unscaled",
      "sum_div_reversed", "sum_nokeepdims_no_reshape" (not).
    shape: Shape of `x`.

  Returns:
    The decomposition subgraph builder.
  """
  if variant in ("sum_nokeepdims_no_reshape", "sum_nokeepdims_dead_reshape"):
    shape = (4, 4)
  channels = shape[-1]
  var_shape = (*shape[:-1], 1)
  reduced_shape = shape[:-1]
  decomp = builder.add_subgraph(f"rms_norm_{builder.num_subgraphs}")
  dx = decomp.add_input("dx", shape)
  dscale = decomp.add_input("dscale", (channels,))
  dy = decomp.add_output("dy", shape)

  def mul(lhs: int, rhs: int, out_name: str) -> int:
    out = decomp.add_tensor(out_name, shape)
    decomp.add_operator("MUL", [lhs, rhs], [out], schema_fb.MulOptionsT())
    return out

  x = dx
  if variant == "cast_x":
    x = decomp.add_tensor("x_f32", shape)
    decomp.add_operator("CAST", [dx], [x])
  sq = x if variant == "mean_of_x" else mul(x, x, "sq")
  nokeepdims = variant in (
      "sum_mul_inv_d_nokeepdims",
      "sum_nokeepdims_cast_reshape_after_rsqrt",
      "sum_nokeepdims_no_reshape",
      "sum_nokeepdims_dead_reshape",
  )
  stat_shape = reduced_shape if nokeepdims else var_shape
  reducer = schema_fb.ReducerOptionsT()
  reducer.keepDims = not nokeepdims
  axis = decomp.add_constant("axis", np.array([-1], np.int32))
  if variant.startswith("sum_"):
    summed = decomp.add_tensor("summed", stat_shape)
    decomp.add_operator("SUM", [sq, axis], [summed], reducer)
    if variant == "sum_unscaled":
      var = summed
    elif variant in (
        "sum_mul_inv_d",
        "sum_mul_inv_d_lhs",
        "sum_mul_inv_d_fp16",
        "sum_mul_inv_d_nokeepdims",
        "sum_nokeepdims_cast_reshape_after_rsqrt",
        "sum_nokeepdims_no_reshape",
        "sum_nokeepdims_dead_reshape",
        "sum_wrong_scale",
        "sum_wrong_scale_lhs",
    ):
      factor_val = (
          2.0 / channels
          if variant in ("sum_wrong_scale", "sum_wrong_scale_lhs")
          else 1.0 / channels
      )
      factor_dtype = (
          np.float16 if variant == "sum_mul_inv_d_fp16" else np.float32
      )
      factor = decomp.add_constant("inv_d", np.array(factor_val, factor_dtype))
      if variant == "sum_mul_inv_d_fp16":
        factor_f32 = decomp.add_tensor("inv_d_f32", ())
        decomp.add_operator("CAST", [factor], [factor_f32])
        factor = factor_f32
      var = decomp.add_tensor("var", stat_shape)
      mul_inputs = (
          [factor, summed]
          if variant in ("sum_mul_inv_d_lhs", "sum_wrong_scale_lhs")
          else [summed, factor]
      )
      decomp.add_operator("MUL", mul_inputs, [var], schema_fb.MulOptionsT())
    else:
      divisor_val = (
          float(channels - 1)
          if variant == "sum_wrong_divisor"
          else float(channels)
      )
      divisor = decomp.add_constant("dim", np.array(divisor_val, np.float32))
      var = decomp.add_tensor("var", stat_shape)
      div_inputs = (
          [divisor, summed]
          if variant == "sum_div_reversed"
          else [summed, divisor]
      )
      decomp.add_operator("DIV", div_inputs, [var], schema_fb.DivOptionsT())
  else:
    var = decomp.add_tensor("var", var_shape)
    decomp.add_operator("MEAN", [sq, axis], [var], reducer)
  eps = decomp.add_constant("eps", np.array(1e-6, np.float32))
  var_eps = decomp.add_tensor("var_eps", stat_shape)
  decomp.add_operator("ADD", [var, eps], [var_eps], schema_fb.AddOptionsT())
  rsqrt_in = var_eps
  inv_shape = stat_shape
  if variant == "sum_mul_inv_d_nokeepdims":
    rsqrt_in = decomp.add_tensor("var_eps_reshaped", var_shape)
    rsqrt_shape = decomp.add_constant(
        "var_eps_shape", np.array(var_shape, np.int32)
    )
    decomp.add_operator("RESHAPE", [var_eps, rsqrt_shape], [rsqrt_in])
    inv_shape = var_shape
  inv = decomp.add_tensor("inv", inv_shape)
  decomp.add_operator("RSQRT", [rsqrt_in], [inv])
  if variant == "sum_nokeepdims_cast_reshape_after_rsqrt":
    inv_f16 = decomp.add_tensor("inv_f16", inv_shape, ElementType.FLOAT16)
    decomp.add_operator("CAST", [inv], [inv_f16])
    inv_reshaped = decomp.add_tensor(
        "inv_reshaped", var_shape, ElementType.FLOAT16
    )
    inv_shape_c = decomp.add_constant(
        "inv_shape", np.array(var_shape, np.int32)
    )
    decomp.add_operator("RESHAPE", [inv_f16, inv_shape_c], [inv_reshaped])
    inv_f32 = decomp.add_tensor("inv_f32", var_shape)
    decomp.add_operator("CAST", [inv_reshaped], [inv_f32])
    inv = inv_f32
  elif variant == "sum_nokeepdims_dead_reshape":
    # A trailing-unit RESHAPE of rsqrt that does NOT feed the output MUL.
    dead_reshaped = decomp.add_tensor("dead_reshaped", var_shape)
    dead_shape_c = decomp.add_constant(
        "dead_shape", np.array(var_shape, np.int32)
    )
    decomp.add_operator("RESHAPE", [inv, dead_shape_c], [dead_reshaped])

  scale = dscale
  if variant == "reshape_scale":
    scale = decomp.add_tensor("scale_3d", (1, 1, channels))
    new_shape = decomp.add_constant(
        "new_shape", np.array([1, 1, channels], np.int32)
    )
    decomp.add_operator("RESHAPE", [dscale, new_shape], [scale])
  elif variant == "gemma_offset":
    one = decomp.add_constant("one", np.array(1.0, np.float32))
    scale = decomp.add_tensor("one_plus_scale", (channels,))
    decomp.add_operator("ADD", [dscale, one], [scale], schema_fb.AddOptionsT())

  if variant == "inv_times_scale":
    inv_scale = mul(inv, scale, "inv_scale")
    decomp.add_operator("MUL", [x, inv_scale], [dy], schema_fb.MulOptionsT())
    return decomp
  normed = mul(x, inv, "normed")
  if variant == "cast_x":
    cast_back = decomp.add_tensor("normed_cast", shape)
    decomp.add_operator("CAST", [normed], [cast_back])
    normed = cast_back
  elif variant in ("ones_factor", "extra_factor"):
    value = 1.0 if variant == "ones_factor" else 0.5
    factor = decomp.add_constant(
        "final_scale", np.full((channels,), value, np.float32)
    )
    normed = mul(normed, factor, "normed_scaled")

  if variant == "scale_first":
    decomp.add_operator("MUL", [scale, normed], [dy], schema_fb.MulOptionsT())
  elif variant == "bias_output":
    product = mul(normed, scale, "product")
    bias = decomp.add_constant("bias", np.full((channels,), 0.1, np.float32))
    decomp.add_operator("ADD", [product, bias], [dy], schema_fb.AddOptionsT())
  else:
    options = schema_fb.MulOptionsT()
    if variant == "relu_output":
      options.fusedActivationFunction = schema_fb.ActivationFunctionType.RELU
    decomp.add_operator("MUL", [normed, scale], [dy], options)
  return decomp


def _rms_norm_model(
    variant: str, shape: tuple[int, ...] = (1, 4, 8)
) -> ir.Model:
  """A model whose main subgraph is one `odml.rms_norm` composite."""
  if variant in ("sum_nokeepdims_no_reshape", "sum_nokeepdims_dead_reshape"):
    shape = (4, 4)
  builder = ModelBuilder()
  x = builder.add_input("x", shape)
  scale = builder.add_constant(
      "scale", np.linspace(0.5, 1.5, shape[-1], dtype=np.float32)
  )
  y = builder.add_output("y", shape)
  decomp = _add_rms_norm_variant(builder, variant, shape)
  builder.add_operator(
      "STABLEHLO_COMPOSITE",
      [x, scale],
      [y],
      options2=tflite_model_builder.stablehlo_composite_options(
          "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
      ),
  )
  return builder.build()


class CompositesTest(parameterized.TestCase):

  @parameterized.product(
      choice=["composite", "primitive"],
      square=["MUL", "POW"],
      axis=[-1, 2],
  )
  def test_supported_rms_norm_is_kept_for_composite_and_primitive(
      self, choice, square, axis
  ):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 8))
    scale = builder.add_constant("scale", np.ones((8,), np.float32))
    y = builder.add_output("y", (1, 4, 8))
    decomp = _add_rms_norm_decomposition(
        builder, (1, 4, 8), square=square, axis=axis
    )
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    model = builder.build()
    options = CompilerOptions(lowerings={composites.RMS_NORM: choice})
    composites.composite_pass(model, options, REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        ["STABLEHLO_COMPOSITE:odml.rms_norm"],
    )

  def test_rms_norm_decomposition_lowering_inlines_and_protects_variance_cone(
      self,
  ):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 8))
    scale = builder.add_constant("scale", np.full((8,), 0.5, np.float32))
    y = builder.add_output("y", (1, 4, 8))
    decomp = _add_rms_norm_decomposition(builder, (1, 4, 8))
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    model = builder.build(signature_key="serving_default")
    options = CompilerOptions(
        precision=Precision.FP16,
        lowerings={composites.RMS_NORM: "decomposition"},
    )
    composites.composite_pass(model, options, REGISTRY)
    model.validate()
    subgraph = model.subgraph(0)
    self.assertEqual(
        test_util.op_names(subgraph),
        ["MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL"],
    )
    self.assertEqual(subgraph.outputs[0].name, "y")
    self.assertEqual(model.signatures[0].output_names, ["y"])

    precision.precision_pass(model, options, REGISTRY)
    model.validate()
    # Under FP16 with preserve IO, the inlined RMSNorm cone is protected in
    # FP32; x is already FP32 at the input port and y at the output port, or
    # with an upstream FP16 op it inserts 2 CASTs around the norm cone.
    self.assertTrue(
        all(
            op.outputs[0].element_type == ElementType.FLOAT32
            for op in subgraph.ops
            if op.code == OpCode.RSQRT
        )
    )

  def test_non_standard_rms_norm_decomposition_warns_and_inlines(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 4))
    scale = builder.add_constant("scale", np.ones((4,), np.float32))
    y = builder.add_output("y", (2, 4))

    decomp = builder.add_subgraph("bad_rms_norm")
    dx = decomp.add_input("dx", (2, 4))
    dscale = decomp.add_input("dscale", (4,))
    bias = decomp.add_constant("bias", np.full((4,), 0.1, np.float32))
    tmp = decomp.add_tensor("tmp", (2, 4))
    dy = decomp.add_output("dy", (2, 4))
    decomp.add_operator("ADD", [dx, bias], [tmp], schema_fb.AddOptionsT())
    decomp.add_operator("MUL", [tmp, dscale], [dy], schema_fb.MulOptionsT())

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    model = builder.build()
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    self.assertTrue(
        any(issubclass(w.category, lowering.LoweringWarning) for w in caught)
    )
    self.assertEqual(test_util.op_names(model.subgraph(0)), ["ADD", "MUL"])

  @parameterized.parameters(
      "cast_x",
      "reshape_scale",
      "scale_first",
      "inv_times_scale",
      "ones_factor",
      "sum_mul_inv_d",
      "sum_mul_inv_d_lhs",
      "sum_mul_inv_d_fp16",
      "sum_mul_inv_d_nokeepdims",
      "sum_nokeepdims_cast_reshape_after_rsqrt",
      "sum_div_d",
  )
  def test_equivalent_rms_norm_decompositions_are_kept(self, variant):
    model = _rms_norm_model(variant)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    self.assertEmpty(caught)
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        ["STABLEHLO_COMPOSITE:odml.rms_norm"],
    )

  @parameterized.parameters(
      # x * rsqrt(mean(x^2) + eps) * (1 + scale): the lowering would drop the
      # `1 +` offset.
      ("gemma_offset", ["MUL", "MEAN", "ADD", "RSQRT", "ADD", "MUL", "MUL"]),
      # A bias after the final MUL.
      ("bias_output", ["MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL", "ADD"]),
      # A factor other than x, rsqrt(...) and scale.
      ("extra_factor", ["MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL", "MUL"]),
      ("relu_output", ["MUL", "MEAN", "ADD", "RSQRT", "MUL", "MUL"]),
      ("mean_of_x", ["MEAN", "ADD", "RSQRT", "MUL", "MUL"]),
      # SUM with wrong scale factor (2 / D instead of 1 / D).
      ("sum_wrong_scale", ["MUL", "SUM", "MUL", "ADD", "RSQRT", "MUL", "MUL"]),
      (
          "sum_wrong_scale_lhs",
          ["MUL", "SUM", "MUL", "ADD", "RSQRT", "MUL", "MUL"],
      ),
      # SUM with wrong divisor (D - 1 instead of D).
      (
          "sum_wrong_divisor",
          ["MUL", "SUM", "DIV", "ADD", "RSQRT", "MUL", "MUL"],
      ),
      # Unscaled SUM (no 1 / D normalization).
      ("sum_unscaled", ["MUL", "SUM", "ADD", "RSQRT", "MUL", "MUL"]),
      # Non-commutative DIV (D / SUM instead of SUM / D).
      ("sum_div_reversed", ["MUL", "SUM", "DIV", "ADD", "RSQRT", "MUL", "MUL"]),
      # Rank-reducing SUM on (4, 4) without reshaping back to (4, 1).
      (
          "sum_nokeepdims_no_reshape",
          ["MUL", "SUM", "MUL", "ADD", "RSQRT", "MUL", "MUL"],
      ),
      # Rank-reducing SUM with a dead RESHAPE not on the MUL path.
      (
          "sum_nokeepdims_dead_reshape",
          ["MUL", "SUM", "MUL", "ADD", "RSQRT", "RESHAPE", "MUL", "MUL"],
      ),
  )
  def test_other_rms_norm_computations_warn_and_inline(
      self, variant, expected_ops
  ):
    model = _rms_norm_model(variant)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    self.assertTrue(
        any(
            issubclass(w.category, lowering.LoweringWarning)
            and "non-standard decomposition" in str(w.message)
            for w in caught
        )
    )
    self.assertEqual(test_util.op_names(model.subgraph(0)), expected_ops)

  @parameterized.parameters((ElementType.BFLOAT16, 2), (ElementType.FLOAT64, 8))
  def test_sum_rms_norm_with_unreadable_scale_dtype_inlines_without_crashing(
      self, element_type, itemsize
  ):
    model = _rms_norm_model("sum_mul_inv_d")
    decomp = model.subgraph(1)
    scale_mul = [op for op in decomp.ops if op.code == OpCode.MUL][1]
    bad_const = decomp.add_tensor(
        shape=(), element_type=element_type, weights=bytes(itemsize)
    )
    scale_mul.set_input(1, bad_const)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    self.assertTrue(
        any(issubclass(w.category, lowering.LoweringWarning) for w in caught)
    )
    self.assertIn("SUM", test_util.op_names(model.subgraph(0)))

  def test_sum_rms_norm_mul_with_non_sum_rhs_and_valid_lhs_inlines(self):
    # MUL(1 / D, x_sq_mean_bypass): LHS is 1/D, RHS is NOT the SUM output.
    model = _rms_norm_model("sum_mul_inv_d_lhs")
    decomp = model.subgraph(1)
    dx = decomp.inputs[0]
    scale_mul = [op for op in decomp.ops if op.code == OpCode.MUL][1]
    scale_mul.set_input(1, dx)
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    self.assertTrue(
        any(issubclass(w.category, lowering.LoweringWarning) for w in caught)
    )
    self.assertIn("SUM", test_util.op_names(model.subgraph(0)))

  def test_sum_rms_norm_reshaped_before_sum_warns_and_inlines(self):
    # Flattening (4, 4) -> (16,) before SUM(-1, keepDims=False) normalizes
    # across all elements instead of x's trailing axis and must not be kept.
    builder = ModelBuilder()
    x = builder.add_input("x", (4, 4))
    scale = builder.add_constant("scale", np.ones((4,), np.float32))
    y = builder.add_output("y", (4, 4))

    decomp = builder.add_subgraph("rms_norm_flat_sum")
    dx = decomp.add_input("dx", (4, 4))
    dscale = decomp.add_input("dscale", (4,))
    dy = decomp.add_output("dy", (4, 4))
    sq = decomp.add_tensor("sq", (4, 4))
    decomp.add_operator("MUL", [dx, dx], [sq], schema_fb.MulOptionsT())
    flat = decomp.add_tensor("flat", (16,))
    flat_shape = decomp.add_constant("flat_shape", np.array([16], np.int32))
    decomp.add_operator("RESHAPE", [sq, flat_shape], [flat])
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False
    summed = decomp.add_tensor("summed", ())
    decomp.add_operator(
        "SUM",
        [flat, decomp.add_constant("axis", np.array([-1], np.int32))],
        [summed],
        reducer,
    )
    var = decomp.add_tensor("var", ())
    decomp.add_operator(
        "MUL",
        [summed, decomp.add_constant("inv_16", np.array(1.0 / 16, np.float32))],
        [var],
        schema_fb.MulOptionsT(),
    )
    var_eps = decomp.add_tensor("var_eps", ())
    decomp.add_operator(
        "ADD",
        [var, decomp.add_constant("eps", np.array(1e-6, np.float32))],
        [var_eps],
        schema_fb.AddOptionsT(),
    )
    inv = decomp.add_tensor("inv", ())
    decomp.add_operator("RSQRT", [var_eps], [inv])
    normed = decomp.add_tensor("normed", (4, 4))
    decomp.add_operator("MUL", [dx, inv], [normed], schema_fb.MulOptionsT())
    decomp.add_operator("MUL", [normed, dscale], [dy], schema_fb.MulOptionsT())

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )
    model = builder.build()
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    self.assertTrue(
        any(
            issubclass(w.category, lowering.LoweringWarning)
            and "non-standard decomposition" in str(w.message)
            for w in caught
        )
    )
    self.assertIn("SUM", test_util.op_names(model.subgraph(0)))

  def test_exhausted_inline_depth_warns(self):
    # Composites nested one level deeper than `MAX_INLINE_DEPTH`: subgraph
    # `level_k` holds a composite decomposed by `level_{k+1}`; the last level
    # is a plain NEG. The last composite is left in place.
    depth = composites.MAX_INLINE_DEPTH + 1
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_output("y", (2, 3))
    levels = [builder.add_subgraph(f"level_{k}") for k in range(1, depth + 1)]
    for k, level in enumerate(levels):
      lx = level.add_input("lx", (2, 3))
      ly = level.add_output("ly", (2, 3))
      if k + 1 < len(levels):
        level.add_operator(
            "STABLEHLO_COMPOSITE",
            [lx],
            [ly],
            options2=tflite_model_builder.stablehlo_composite_options(
                f"custom.level_{k + 2}", levels[k + 1].index
            ),
        )
      else:
        level.add_operator("NEG", [lx], [ly])
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.level_1", levels[0].index
        ),
    )
    model = builder.build()
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    messages = [
        str(w.message)
        for w in caught
        if issubclass(w.category, lowering.LoweringWarning)
    ]
    self.assertLen(messages, 1)
    self.assertIn(
        f"stopped after {composites.MAX_INLINE_DEPTH} rounds", messages[0]
    )
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        [f"STABLEHLO_COMPOSITE:custom.level_{depth}"],
    )

    # A shallow composite inlines completely, without a warning.
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_output("y", (2, 3))
    inner = builder.add_subgraph("inner")
    ix = inner.add_input("ix", (2, 3))
    iy = inner.add_output("iy", (2, 3))
    inner.add_operator("NEG", [ix], [iy])
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.inner", inner.index
        ),
    )
    model = builder.build()
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      composites.composite_pass(model, CompilerOptions(), REGISTRY)
    self.assertEmpty(caught)
    self.assertEqual(test_util.op_names(model.subgraph(0)), ["NEG"])

  def test_unregistered_composite_is_automatically_inlined(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_output("y", (2, 3))

    decomp = builder.add_subgraph("custom_decomp")
    dx = decomp.add_input("dx", (2, 3))
    c = decomp.add_constant("c", np.array([1.0, 2.0, 3.0], np.float32))
    added = decomp.add_tensor("added", (2, 3))
    dy = decomp.add_output("dy", (2, 3))
    decomp.add_operator("ADD", [dx, c], [added], schema_fb.AddOptionsT())
    decomp.add_operator("RELU", [added], [dy])

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.affine_relu", decomp.index
        ),
    )
    model = builder.build(signature_key="serving_default")
    composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.op_names(subgraph), ["ADD", "RELU"])
    self.assertEqual(subgraph.outputs[0].name, "y")
    self.assertEqual(model.signatures[0].output_names, ["y"])

  def test_nested_and_multi_output_composites_are_inlined(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y1 = builder.add_output("y1", (2, 3))
    y2 = builder.add_output("y2", (2, 3))

    inner = builder.add_subgraph("inner")
    ix = inner.add_input("ix", (2, 3))
    iy = inner.add_output("iy", (2, 3))
    inner.add_operator("NEG", [ix], [iy])

    outer = builder.add_subgraph("outer")
    ox = outer.add_input("ox", (2, 3))
    neg_x = outer.add_tensor("neg_x", (2, 3))
    oy1 = outer.add_output("oy1", (2, 3))
    oy2 = outer.add_output("oy2", (2, 3))
    outer.add_operator(
        "STABLEHLO_COMPOSITE",
        [ox],
        [neg_x],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.inner", inner.index
        ),
    )
    outer.add_operator("RELU", [neg_x], [oy1])
    outer.add_operator("ABS", [neg_x], [oy2])

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x],
        [y1, y2],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.outer", outer.index
        ),
    )
    model = builder.build()
    composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.op_names(subgraph), ["NEG", "RELU", "ABS"])
    self.assertEqual([t.name for t in subgraph.outputs], ["y1", "y2"])

  def test_shared_decomposition_with_different_shapes_is_reinferred(self):
    builder = ModelBuilder()
    x1 = builder.add_input("x1", (2, 4))
    x2 = builder.add_input("x2", (3, 6))
    y1 = builder.add_output("y1", (2, 4))
    y2 = builder.add_output("y2", (3, 6))

    decomp = builder.add_subgraph("shared")
    dx = decomp.add_input("dx", (2, 4))
    tmp = decomp.add_tensor("tmp", (2, 4))
    dy = decomp.add_output("dy", (2, 4))
    decomp.add_operator("ABS", [dx], [tmp])
    decomp.add_operator("RELU", [tmp], [dy])

    for inp, out in ((x1, y1), (x2, y2)):
      builder.add_operator(
          "STABLEHLO_COMPOSITE",
          [inp],
          [out],
          options2=tflite_model_builder.stablehlo_composite_options(
              "custom.abs_relu", decomp.index
          ),
      )
    model = builder.build()
    composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    subgraph = model.subgraph(0)
    self.assertEqual(
        test_util.op_names(subgraph), ["ABS", "RELU", "ABS", "RELU"]
    )
    self.assertEqual(subgraph.ops[0].outputs[0].shape, (2, 4))
    self.assertEqual(subgraph.ops[2].outputs[0].shape, (3, 6))

  def test_out_of_range_decomposition_index_is_left_untouched(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_output("y", (2, 3))
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.missing_decomp", 42
        ),
    )
    model = builder.build()
    composites.composite_pass(model, CompilerOptions(), REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        ["STABLEHLO_COMPOSITE:custom.missing_decomp"],
    )
    self.assertEqual(
        lowering.unsupported_ops(model.subgraph(0), REGISTRY),
        [(0, "STABLEHLO_COMPOSITE:custom.missing_decomp")],
    )

  def test_idempotent(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_output("y", (2, 3))
    decomp = builder.add_subgraph("decomp")
    dx = decomp.add_input("dx", (2, 3))
    dy = decomp.add_output("dy", (2, 3))
    decomp.add_operator("RELU", [dx], [dy])
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "custom.relu", decomp.index
        ),
    )
    model = builder.build()
    composites.composite_pass(model, CompilerOptions(), REGISTRY)
    once = test_util.fingerprint(model)
    composites.composite_pass(model, CompilerOptions(), REGISTRY)
    self.assertEqual(test_util.fingerprint(model), once)


if __name__ == "__main__":
  googletest.main()
