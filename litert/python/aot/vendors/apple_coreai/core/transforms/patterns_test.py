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

"""Structural and numerical unit tests for `transforms/patterns.py`."""

import types

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.aot.vendors.apple_coreai.core.ops import composite as composite_ops
from litert.python.aot.vendors.apple_coreai.core.ops import elementwise
from litert.python.aot.vendors.apple_coreai.core.ops import linalg
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import reduce
from litert.python.aot.vendors.apple_coreai.core.ops import shape as shape_ops
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.aot.vendors.apple_coreai.core.transforms import patterns
from litert.python.aot.vendors.apple_coreai.core.transforms import test_util
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
ModelBuilder = tflite_model_builder.ModelBuilder
OpCode = ir.OpCode

RUNTIME_REGISTRY = registry_lib.build_registry({
    **composite_ops.REGISTRATIONS,
    **elementwise.REGISTRATIONS,
    **linalg.REGISTRATIONS,
    **shape_ops.REGISTRATIONS,
    **reduce.REGISTRATIONS,
    **quant.REGISTRATIONS,
})
STRUCTURAL_REGISTRY = test_util.make_registry()


def _build_vision_onehot_fc(
    idx_shape: tuple[int, ...] = (1, 6),
    depth: int = 8,
    features: int = 4,
    *,
    with_nan_select: bool = True,
    keep_num_dims: bool = True,
    quantized_weights: bool = False,
) -> tuple[ModelBuilder, np.ndarray]:
  """Builds Vision's `ONE_HOT -> [SELECT_V2(NaN)] -> FULLY_CONNECTED` pattern."""
  rng = np.random.default_rng(42)
  builder = ModelBuilder()
  idx = builder.add_input("idx", idx_shape, ElementType.INT32)
  depth_c = builder.add_constant("depth", np.array(depth, np.int32))
  on_c = builder.add_constant("on", np.array(1.0, np.float32))
  off_c = builder.add_constant("off", np.array(0.0, np.float32))
  onehot_shape = (*idx_shape, depth)
  onehot = builder.add_tensor("onehot", onehot_shape)
  oh_opts = schema_fb.OneHotOptionsT()
  oh_opts.axis = -1
  builder.add_operator(
      "ONE_HOT", [idx, depth_c, on_c, off_c], [onehot], oh_opts
  )

  if with_nan_select:
    zero_c = builder.add_constant("zero", np.array(0, np.int32))
    neg_one_c = builder.add_constant("neg_one", np.array(-1, np.int32))
    lt_zero = builder.add_tensor("lt_zero", idx_shape, ElementType.BOOL)
    ge_depth = builder.add_tensor("ge_depth", idx_shape, ElementType.BOOL)
    is_oob = builder.add_tensor("is_oob", idx_shape, ElementType.BOOL)
    ne_neg1 = builder.add_tensor("ne_neg1", idx_shape, ElementType.BOOL)
    bad = builder.add_tensor("bad", idx_shape, ElementType.BOOL)
    mask_shape = (*idx_shape, 1)
    mask_shape_c = builder.add_constant(
        "mask_shape", np.array(mask_shape, np.int32)
    )
    oob_mask = builder.add_tensor("oob_mask", mask_shape, ElementType.BOOL)
    nan_c = builder.add_constant("nan", np.array(np.nan, np.float32))
    fc_in = builder.add_tensor("selected", onehot_shape)

    builder.add_operator("LESS", [idx, zero_c], [lt_zero])
    builder.add_operator("GREATER_EQUAL", [idx, depth_c], [ge_depth])
    builder.add_operator("LOGICAL_OR", [lt_zero, ge_depth], [is_oob])
    builder.add_operator("NOT_EQUAL", [idx, neg_one_c], [ne_neg1])
    builder.add_operator("LOGICAL_AND", [is_oob, ne_neg1], [bad])
    reshape_opts = schema_fb.ReshapeOptionsT()
    reshape_opts.newShape = list(mask_shape)
    builder.add_operator(
        "RESHAPE", [bad, mask_shape_c], [oob_mask], reshape_opts
    )
    builder.add_operator(
        "SELECT_V2",
        [oob_mask, nan_c, onehot],
        [fc_in],
        schema_fb.SelectV2OptionsT(),
    )
  else:
    fc_in = onehot

  if quantized_weights:
    q_weights = rng.integers(-20, 20, (features, depth), dtype=np.int8)
    scales = np.linspace(0.1, 0.4, features, dtype=np.float32)
    w_tensor = builder.add_constant(
        "w",
        q_weights,
        quantization_parameters=tflite_model_builder.quantization(scales, 0, 0),
    )
    weights = q_weights.astype(np.float32) * scales[:, None]
  else:
    weights = rng.standard_normal((features, depth)).astype(np.float32)
    w_tensor = builder.add_constant("w", weights)

  num_tokens = int(np.prod(idx_shape))
  out_shape = (
      (*idx_shape, features) if keep_num_dims else (num_tokens, features)
  )
  y = builder.add_output("y", out_shape)
  fc_opts = schema_fb.FullyConnectedOptionsT()
  fc_opts.keepNumDims = keep_num_dims
  fc_opts.weightsFormat = 0
  fc_opts.fusedActivationFunction = 0
  builder.add_operator("FULLY_CONNECTED", [fc_in, w_tensor], [y], fc_opts)
  return builder, weights


def _build_floor_div_pattern(
    shape: tuple[int, ...] = (2, 4),
    *,
    constant_b: int | None = None,
    use_less_zero: bool = False,
    use_add_neg_one: bool = False,
    use_select_v2: bool = False,
) -> ModelBuilder:
  """Builds JAX/XLA's integer `jnp.floor_divide(a, b)` expansion."""
  builder = ModelBuilder()
  a = builder.add_input("a", shape, ElementType.INT32)
  if constant_b is None:
    b = builder.add_input("b", shape, ElementType.INT32)
  else:
    b = builder.add_constant("b", np.array(constant_b, np.int32))

  q = builder.add_tensor("q", shape, ElementType.INT32)
  builder.add_operator("DIV", [a, b], [q], schema_fb.DivOptionsT())

  zero = builder.add_constant("zero", np.array(0, np.int32))
  sign_diff = builder.add_tensor("sign_diff", shape, ElementType.BOOL)
  if use_less_zero:
    lt_a = builder.add_tensor("lt_a", shape, ElementType.BOOL)
    builder.add_operator("LESS", [a, zero], [lt_a])
    if constant_b is not None and constant_b > 0:
      sign_diff = lt_a
    else:
      lt_b = builder.add_tensor("lt_b", shape, ElementType.BOOL)
      builder.add_operator("LESS", [b, zero], [lt_b])
      builder.add_operator("NOT_EQUAL", [lt_a, lt_b], [sign_diff])
  else:
    sa = builder.add_tensor("sa", shape, ElementType.INT32)
    builder.add_operator("SIGN", [a], [sa])
    if constant_b is not None:
      sb = builder.add_constant(
          "sb", np.array(int(np.sign(constant_b)), np.int32)
      )
    else:
      sb = builder.add_tensor("sb", shape, ElementType.INT32)
      builder.add_operator("SIGN", [b], [sb])
    builder.add_operator("NOT_EQUAL", [sa, sb], [sign_diff])

  rem = builder.add_tensor("rem", shape, ElementType.INT32)
  rem_nz = builder.add_tensor("rem_nz", shape, ElementType.BOOL)
  builder.add_operator("FLOOR_MOD", [a, b], [rem])
  builder.add_operator("NOT_EQUAL", [rem, zero], [rem_nz])

  cond = builder.add_tensor("cond", shape, ElementType.BOOL)
  builder.add_operator("LOGICAL_AND", [sign_diff, rem_nz], [cond])

  q_minus_1 = builder.add_tensor("q_minus_1", shape, ElementType.INT32)
  if use_add_neg_one:
    neg_one = builder.add_constant("neg_one", np.array(-1, np.int32))
    builder.add_operator(
        "ADD", [q, neg_one], [q_minus_1], schema_fb.AddOptionsT()
    )
  else:
    one = builder.add_constant("one", np.array(1, np.int32))
    builder.add_operator("SUB", [q, one], [q_minus_1], schema_fb.SubOptionsT())

  y = builder.add_output("y", shape, ElementType.INT32)
  if use_select_v2:
    builder.add_operator(
        "SELECT_V2",
        [cond, q_minus_1, q],
        [y],
        schema_fb.SelectV2OptionsT(),
    )
  else:
    builder.add_operator(
        "SELECT", [cond, q_minus_1, q], [y], schema_fb.SelectOptionsT()
    )
  return builder


_REL_SHIFT_DIMS = (2, 2, 4, 5)  # (batch, heads, Q, R) of the P10 chain.
_REL_SHIFT_INNER = 3  # Contraction length of the matmul feeding P10.
# Name -> (pad_left, pad_right, SLICE begin, K) on the last axis, for R = 5.
_REL_SHIFT_LAYOUTS = types.MappingProxyType({
    "right_pad": (0, 4, 0, 8),
    "left_pad": (1, 0, 4, 5),
    "both_pads_row_crossing_begin": (1, 2, 5, 6),
})


def _rel_shift_reference(
    logits: np.ndarray, layout: tuple[int, int, int, int]
) -> np.ndarray:
  """NumPy reference of the P10 chain on `[..., Q, R]` logits."""
  pad_left, pad_right, begin, k_len = layout
  *batch, q_len, _ = logits.shape
  pads = [(0, 0)] * (logits.ndim - 1) + [(pad_left, pad_right)]
  flat = np.pad(logits, pads).reshape(*batch, -1)
  return flat[..., begin : begin + q_len * k_len].reshape(*batch, q_len, k_len)


def _add_reshape(
    builder: ModelBuilder, src: int, dst: int, shape: tuple[int, ...]
) -> None:
  opts = schema_fb.ReshapeOptionsT()
  opts.newShape = list(shape)
  new_shape = builder.add_constant(f"shape_{dst}", np.array(shape, np.int32))
  builder.add_operator("RESHAPE", [src, new_shape], [dst], opts)


class PatternsTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def _compile_and_run(
      self,
      builder: ModelBuilder,
      inputs: dict[str, np.ndarray],
      options: CompilerOptions = CompilerOptions(),
  ) -> tuple[ir.Model, dict[str, np.ndarray]]:
    model = builder.build()
    compiled = self.compile_model(
        model,
        RUNTIME_REGISTRY,
        options=options,
        transforms=defaults.default_transforms(),
    )
    return model, op_test_harness.run_graph(compiled, inputs)

  # ----------------------------------------------------------------------- P1

  @parameterized.product(
      idx_shape=[(6,), (1, 6)],
      with_nan_select=[True, False],
      keep_num_dims=[True, False],
      quantized_weights=[False, True],
  )
  def test_p1_onehot_fc_rewrites_to_embedding_lookup_and_matches_reference(
      self, idx_shape, with_nan_select, keep_num_dims, quantized_weights
  ):
    depth, features = 8, 4
    builder, weights = _build_vision_onehot_fc(
        idx_shape=idx_shape,
        depth=depth,
        features=features,
        with_nan_select=with_nan_select,
        keep_num_dims=keep_num_dims,
        quantized_weights=quantized_weights,
    )
    # Test valid indices (0, 3, 7), padding (-1), and out-of-bounds (-5, 8).
    raw_idx = np.array([0, 3, -1, 7, -5, 8], dtype=np.int32).reshape(idx_shape)
    model, outputs = self._compile_and_run(builder, {"idx": raw_idx})
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.ONE_HOT), 0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.FULLY_CONNECTED), 0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.EMBEDDING_LOOKUP), 1)

    flat_idx = raw_idx.reshape(-1)
    expected = np.zeros((flat_idx.size, features), dtype=np.float32)
    for i, val in enumerate(flat_idx):
      if 0 <= val < depth:
        expected[i] = weights[:, val]
      elif with_nan_select and val != -1:
        expected[i] = np.nan
      else:
        expected[i] = 0.0
    if keep_num_dims:
      expected = expected.reshape((*idx_shape, features))

    actual = outputs["y"]
    self.assertEqual(actual.shape, expected.shape)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(
        actual[finite], expected[finite], rtol=1e-5, atol=1e-5
    )

  # ----------------------------------------------------------------------- P2

  @parameterized.named_parameters(
      ("dynamic_sign_select", None, False, False, False),
      ("vision_const_pos_b", 3, False, False, False),
      ("const_neg_b", -3, False, False, False),
      ("less_zero_add_select_v2", None, True, True, True),
      ("less_zero_const_pos_b", 3, True, False, True),
  )
  def test_p2_floor_divide_rewrites_to_floor_div_and_matches_numpy(
      self, constant_b, use_less_zero, use_add_neg_one, use_select_v2
  ):
    shape = (2, 4)
    builder = _build_floor_div_pattern(
        shape,
        constant_b=constant_b,
        use_less_zero=use_less_zero,
        use_add_neg_one=use_add_neg_one,
        use_select_v2=use_select_v2,
    )
    a = np.array([[-7, -6, -1, 0], [1, 5, 6, 7]], dtype=np.int32)
    inputs = {"a": a}
    if constant_b is None:
      b = np.array([[3, 3, -3, 3], [-3, -3, -3, 3]], dtype=np.int32)
      inputs["b"] = b
    else:
      b = np.array(constant_b, dtype=np.int32)

    model, outputs = self._compile_and_run(builder, inputs)
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.op_names(subgraph), ["FLOOR_DIV"])
    np.testing.assert_array_equal(outputs["y"], np.floor_divide(a, b))

  # ----------------------------------------------------------------------- P3

  def test_p3_bool_cast_tile_cast_rewrites_to_broadcast_to(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2, 1, 4), ElementType.BOOL)
    c1 = builder.add_tensor("c1", (1, 2, 1, 4), ElementType.INT32)
    mults = builder.add_constant(
        "mults", np.array([1, 1, 3, 1], dtype=np.int64)
    )
    tiled = builder.add_tensor("tiled", (1, 2, 3, 4), ElementType.INT32)
    y = builder.add_output("y", (1, 2, 3, 4), ElementType.BOOL)
    builder.add_operator("CAST", [x], [c1])
    builder.add_operator("TILE", [c1, mults], [tiled])
    builder.add_operator("CAST", [tiled], [y])

    x_val = np.array(
        [[[[True, False, True, False]], [[False, True, False, True]]]],
        dtype=np.bool_,
    )
    model, outputs = self._compile_and_run(builder, {"x": x_val})
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.op_names(subgraph), ["BROADCAST_TO"])
    np.testing.assert_array_equal(outputs["y"], np.tile(x_val, (1, 1, 3, 1)))

  def test_p3_non_singleton_tile_axis_is_not_rewritten(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2), ElementType.BOOL)
    c1 = builder.add_tensor("c1", (1, 2), ElementType.INT32)
    mults = builder.add_constant("mults", np.array([1, 3], dtype=np.int32))
    tiled = builder.add_tensor("tiled", (1, 6), ElementType.INT32)
    y = builder.add_output("y", (1, 6), ElementType.BOOL)
    builder.add_operator("CAST", [x], [c1])
    builder.add_operator("TILE", [c1, mults], [tiled])
    builder.add_operator("CAST", [tiled], [y])

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)), ["CAST", "TILE", "CAST"]
    )

  # ----------------------------------------------------------------------- P4

  @parameterized.named_parameters(
      (
          "float_mask",
          ElementType.FLOAT32,
          np.array([[[[0.0, 1.0, 0.0, 2.5]]]], np.float32),
          np.array(0.0, np.float32),
      ),
      (
          "int32_values",
          ElementType.INT32,
          np.array([[1, 2, 3, 0]], np.int32),
          np.array(2, np.int32),
      ),
  )
  def test_p4_not_equal_logical_not_rewrites_to_equal(
      self, element_type, x_val, y_const_val
  ):
    builder = ModelBuilder()
    x = builder.add_input("x", x_val.shape, element_type)
    y_c = builder.add_constant("y_c", y_const_val)
    ne = builder.add_tensor("ne", x_val.shape, ElementType.BOOL)
    out = builder.add_output("out", x_val.shape, ElementType.BOOL)
    builder.add_operator("NOT_EQUAL", [x, y_c], [ne])
    builder.add_operator("LOGICAL_NOT", [ne], [out])

    model, outputs = self._compile_and_run(builder, {"x": x_val})
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.op_names(subgraph), ["EQUAL"])
    np.testing.assert_array_equal(outputs["out"], x_val == y_const_val)

  def test_p4_multi_use_not_equal_is_not_rewritten(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,), ElementType.INT32)
    zero = builder.add_constant("zero", np.array(0, np.int32))
    ne = builder.add_output("ne", (4,), ElementType.BOOL)
    out = builder.add_output("out", (4,), ElementType.BOOL)
    builder.add_operator("NOT_EQUAL", [x, zero], [ne])
    builder.add_operator("LOGICAL_NOT", [ne], [out])

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)), ["NOT_EQUAL", "LOGICAL_NOT"]
    )

  # ----------------------------------------------------------------------- P5

  def test_p5_nested_same_axis_concat_flattens_and_matches_numpy(self):
    rng = np.random.default_rng(11)
    builder = ModelBuilder()
    a = builder.add_input("a", (1, 4, 2))
    b = builder.add_input("b", (1, 4, 3))
    c = builder.add_input("c", (1, 4, 5))
    ab = builder.add_tensor("ab", (1, 4, 5))
    out = builder.add_output("out", (1, 4, 10))

    c1_opts = schema_fb.ConcatenationOptionsT()
    c1_opts.axis = -1
    builder.add_operator("CONCATENATION", [a, b], [ab], c1_opts)
    c2_opts = schema_fb.ConcatenationOptionsT()
    c2_opts.axis = 2
    builder.add_operator("CONCATENATION", [ab, c], [out], c2_opts)

    a_val = rng.standard_normal((1, 4, 2), dtype=np.float32)
    b_val = rng.standard_normal((1, 4, 3), dtype=np.float32)
    c_val = rng.standard_normal((1, 4, 5), dtype=np.float32)
    model, outputs = self._compile_and_run(
        builder, {"a": a_val, "b": b_val, "c": c_val}
    )
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.op_names(subgraph), ["CONCATENATION"])
    concat_op = subgraph.ops[0]
    self.assertLen(concat_op.inputs, 3)
    np.testing.assert_allclose(
        outputs["out"],
        np.concatenate([a_val, b_val, c_val], axis=2),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_p5_different_axis_or_multi_use_concat_is_not_flattened(self):
    builder = ModelBuilder()
    a = builder.add_input("a", (2, 2))
    b = builder.add_input("b", (2, 2))
    c = builder.add_input("c", (4, 2))
    out = builder.add_output("out", (4, 4))

    c0_opts = schema_fb.ConcatenationOptionsT()
    c0_opts.axis = 0
    ab0 = builder.add_tensor("ab0", (4, 2))
    builder.add_operator("CONCATENATION", [a, b], [ab0], c0_opts)
    c1_opts = schema_fb.ConcatenationOptionsT()
    c1_opts.axis = 1
    builder.add_operator("CONCATENATION", [ab0, c], [out], c1_opts)

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        ["CONCATENATION", "CONCATENATION"],
    )

  # ----------------------------------------------------------------------- P6

  @parameterized.named_parameters(
      (
          "nhwc_2swap",
          [0, 2, 1, 3],
          options_lib.LayoutPolicy.NHWC,
          5,
          (1, 3, 5, 8),
          3,
          False,
      ),
      # The full 3-cycle cannot be hoisted (cos/sin would need a TRANSPOSE),
      # so [0, 2, 3, 1] = [0, 2, 1, 3] o [0, 1, 3, 2] hoists [0, 2, 1, 3] and
      # leaves the [0, 1, 3, 2] suffix.
      (
          "nhwc_3cycle_rope",
          [0, 2, 3, 1],
          options_lib.LayoutPolicy.NHWC,
          5,
          (1, 3, 8, 5),
          3,
          False,
      ),
      (
          "nchw_3cycle_rope",
          [0, 2, 3, 1],
          options_lib.LayoutPolicy.NCHW,
          5,
          (1, 3, 8, 5),
          1,
          False,
      ),
      (
          "nchw_square_rope_dynamic",
          [0, 2, 3, 1],
          options_lib.LayoutPolicy.NCHW,
          2,
          (1, 3, 8, 2),
          1,
          False,
      ),
      (
          "nchw_square_rope_const",
          [0, 2, 3, 1],
          options_lib.LayoutPolicy.NCHW,
          2,
          (1, 3, 8, 2),
          1,
          True,
      ),
  )
  def test_p6_slice_rope_concat_hoists_transpose_and_matches_numpy(
      self,
      perm,
      layout_policy,
      seq_len,
      out_shape,
      expected_concat_axis,
      const_rope,
  ):
    rng = np.random.default_rng(23)
    x_val = rng.standard_normal((1, seq_len, 3, 8), dtype=np.float32)
    cos_val = rng.standard_normal((1, seq_len, 1, 2), dtype=np.float32)
    sin_val = rng.standard_normal((1, seq_len, 1, 2), dtype=np.float32)

    builder = ModelBuilder()
    x = builder.add_input("x", (1, seq_len, 3, 8))
    if const_rope:
      cos = builder.add_constant("cos", cos_val)
      sin = builder.add_constant("sin", sin_val)
      feed = {"x": x_val}
    else:
      cos = builder.add_input("cos", (1, seq_len, 1, 2))
      sin = builder.add_input("sin", (1, seq_len, 1, 2))
      feed = {"x": x_val, "cos": cos_val, "sin": sin_val}

    def _slice(src, begin, size, name):
      b_c = builder.add_constant(f"{name}_b", np.array(begin, np.int32))
      s_c = builder.add_constant(f"{name}_s", np.array(size, np.int32))
      out_t = builder.add_tensor(name, tuple(size))
      builder.add_operator("SLICE", [src, b_c, s_c], [out_t])
      return out_t

    x0 = _slice(x, [0, 0, 0, 0], [1, seq_len, 3, 2], "x0")
    x1 = _slice(x, [0, 0, 0, 2], [1, seq_len, 3, 2], "x1")
    x_pass = _slice(x, [0, 0, 0, 4], [1, seq_len, 3, 4], "x_pass")

    x0_c = builder.add_tensor("x0_c", (1, seq_len, 3, 2))
    x1_s = builder.add_tensor("x1_s", (1, seq_len, 3, 2))
    rot0 = builder.add_tensor("rot0", (1, seq_len, 3, 2))
    x1_c = builder.add_tensor("x1_c", (1, seq_len, 3, 2))
    x0_s = builder.add_tensor("x0_s", (1, seq_len, 3, 2))
    rot1 = builder.add_tensor("rot1", (1, seq_len, 3, 2))
    builder.add_operator("MUL", [x0, cos], [x0_c], schema_fb.MulOptionsT())
    builder.add_operator("MUL", [x1, sin], [x1_s], schema_fb.MulOptionsT())
    builder.add_operator("SUB", [x0_c, x1_s], [rot0], schema_fb.SubOptionsT())
    builder.add_operator("MUL", [x1, cos], [x1_c], schema_fb.MulOptionsT())
    builder.add_operator("MUL", [x0, sin], [x0_s], schema_fb.MulOptionsT())
    builder.add_operator("ADD", [x1_c, x0_s], [rot1], schema_fb.AddOptionsT())

    rot_cat = builder.add_tensor("rot_cat", (1, seq_len, 3, 4))
    c_opts1 = schema_fb.ConcatenationOptionsT()
    c_opts1.axis = 3
    builder.add_operator("CONCATENATION", [rot0, rot1], [rot_cat], c_opts1)

    full_cat = builder.add_tensor("full_cat", (1, seq_len, 3, 8))
    c_opts2 = schema_fb.ConcatenationOptionsT()
    c_opts2.axis = 3
    builder.add_operator(
        "CONCATENATION", [rot_cat, x_pass], [full_cat], c_opts2
    )

    perm_c = builder.add_constant("perm", np.array(perm, np.int32))
    out = builder.add_output("out", out_shape)
    builder.add_operator("TRANSPOSE", [full_cat, perm_c], [out])

    opts = CompilerOptions(activation_layout=layout_policy)
    hoisted = builder.build()
    patterns.pattern_pass(hoisted, opts, STRUCTURAL_REGISTRY)
    hoisted.validate()
    # The CONCATENATION now produces the output directly or through a residual
    # suffix TRANSPOSE (never the original permutation).
    last = test_util.producer(hoisted.subgraph(0).outputs[0])
    if last.code == OpCode.TRANSPOSE:
      self.assertNotEqual(test_util.perm_of(last), tuple(perm))
      last = test_util.producer(last.inputs[0])
    self.assertEqual(last.code, OpCode.CONCATENATION)
    model, outputs = self._compile_and_run(builder, feed, options=opts)
    subgraph = model.subgraph(0)
    # P5 flattened the two CONCATENATIONs into one; P6 hoisted the transpose.
    concats = [op for op in subgraph.ops if op.code == OpCode.CONCATENATION]
    self.assertLen(concats, 1)
    self.assertEqual(
        getattr(concats[0].builtin_options, "axis"), expected_concat_axis
    )

    expected_cat = np.concatenate(
        [
            x_val[..., 0:2] * cos_val - x_val[..., 2:4] * sin_val,
            x_val[..., 2:4] * cos_val + x_val[..., 0:2] * sin_val,
            x_val[..., 4:8],
        ],
        axis=3,
    )
    expected = np.transpose(expected_cat, perm)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-5)

  def test_p6_multi_root_slice_concat_is_not_hoisted(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 3, 2))
    z = builder.add_input("z", (1, 4, 3, 2))
    b_c = builder.add_constant("b", np.array([0, 0, 0, 0], np.int32))
    s_c = builder.add_constant("s", np.array([1, 4, 3, 1], np.int32))
    xs = builder.add_tensor("xs", (1, 4, 3, 1))
    zs = builder.add_tensor("zs", (1, 4, 3, 1))
    cat = builder.add_tensor("cat", (1, 4, 3, 2))
    perm_c = builder.add_constant("perm", np.array([0, 2, 1, 3], np.int32))
    out = builder.add_output("out", (1, 3, 4, 2))
    builder.add_operator("SLICE", [x, b_c, s_c], [xs])
    builder.add_operator("SLICE", [z, b_c, s_c], [zs])
    c_opts = schema_fb.ConcatenationOptionsT()
    c_opts.axis = 3
    builder.add_operator("CONCATENATION", [xs, zs], [cat], c_opts)
    builder.add_operator("TRANSPOSE", [cat, perm_c], [out])

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        ["SLICE", "SLICE", "CONCATENATION", "TRANSPOSE"],
    )

  @parameterized.named_parameters(
      # Computed from a slice of the root: part of the region, so the hoist
      # leaves only the root TRANSPOSE and the residual suffix TRANSPOSE.
      ("region_branch", False, 2),
      # A subgraph input: a free boundary that needs its own TRANSPOSE.
      ("external_branch", True, 3),
  )
  def test_p6_width_one_branch_on_concat_axis(
      self, external, expected_transposes
  ):
    # The negated branch is one element wide on the concat axis. Width one
    # there is a narrow branch of the concatenation, not a broadcast, so a
    # branch computed inside the region must not be cut off as a boundary.
    rng = np.random.default_rng(29)
    x_val = rng.standard_normal((1, 5, 3, 8), dtype=np.float32)
    feed = {"x": x_val}
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 5, 3, 8))

    def _slice(begin, size, name):
      b_c = builder.add_constant(f"{name}_b", np.array(begin, np.int32))
      s_c = builder.add_constant(f"{name}_s", np.array(size, np.int32))
      out_t = builder.add_tensor(name, tuple(size))
      builder.add_operator("SLICE", [x, b_c, s_c], [out_t])
      return out_t

    head = _slice([0, 0, 0, 0], [1, 5, 3, 7], "head")
    if external:
      tail = builder.add_input("tail", (1, 5, 3, 1))
      tail_val = rng.standard_normal((1, 5, 3, 1), dtype=np.float32)
      feed["tail"] = tail_val
    else:
      tail = _slice([0, 0, 0, 7], [1, 5, 3, 1], "tail")
      tail_val = x_val[..., 7:]
    neg_tail = builder.add_tensor("neg_tail", (1, 5, 3, 1))
    minus_one = builder.add_constant("minus_one", np.array(-1.0, np.float32))
    builder.add_operator(
        "MUL", [tail, minus_one], [neg_tail], schema_fb.MulOptionsT()
    )
    cat = builder.add_tensor("cat", (1, 5, 3, 8))
    c_opts = schema_fb.ConcatenationOptionsT()
    c_opts.axis = 3
    builder.add_operator("CONCATENATION", [head, neg_tail], [cat], c_opts)
    perm = [0, 2, 3, 1]
    perm_c = builder.add_constant("perm", np.array(perm, np.int32))
    out = builder.add_output("out", (1, 3, 8, 5))
    builder.add_operator("TRANSPOSE", [cat, perm_c], [out])

    opts = CompilerOptions(activation_layout=options_lib.LayoutPolicy.NCHW)
    _, outputs = self._compile_and_run(builder, feed, options=opts)
    expected = np.transpose(
        np.concatenate([x_val[..., :7], -tail_val], axis=3), perm
    )
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-5)

    model = builder.build()
    patterns.pattern_pass(model, opts, STRUCTURAL_REGISTRY)
    model.validate()
    subgraph = model.subgraph(0)
    self.assertEqual(
        test_util.count_ops(subgraph, OpCode.TRANSPOSE), expected_transposes
    )
    # The branch is hoisted with the region: it reads a SLICE of the
    # transposed root, or the transposed external input.
    (neg_op,) = test_util.ops_of(subgraph, OpCode.MUL)
    self.assertEqual(
        test_util.producer(neg_op.inputs[0]).code,
        OpCode.TRANSPOSE if external else OpCode.SLICE,
    )
    self.assertTrue(
        all(
            user.code != OpCode.TRANSPOSE
            for user, _ in neg_op.outputs[0].users
        )
    )

  # ----------------------------------------------------------------------- P7

  @parameterized.product(
      geglu=[True, False],
      reverse_mul_order=[False, True],
      precision=[options_lib.Precision.PRESERVE, options_lib.Precision.FP16],
  )
  def test_p7_rank3_mlp_gelu_promotes_to_nchw_and_matches_numpy(
      self, geglu, reverse_mul_order, precision
  ):
    if not geglu and reverse_mul_order:
      return
    rng = np.random.default_rng(31)
    b, s, d_in, d_hidden = 1, 6, 4, 8
    builder = ModelBuilder()
    x = builder.add_input("x", (b, s, d_in))
    w_gate = rng.standard_normal((d_hidden, d_in)).astype(np.float32) * 0.25
    w_down = rng.standard_normal((d_in, d_hidden)).astype(np.float32) * 0.25
    w_gate_c = builder.add_constant("w_gate", w_gate)
    w_down_c = builder.add_constant("w_down", w_down)

    fc_opts = schema_fb.FullyConnectedOptionsT()
    fc_opts.keepNumDims = True
    gate = builder.add_tensor("gate", (b, s, d_hidden))
    builder.add_operator("FULLY_CONNECTED", [x, w_gate_c], [gate], fc_opts)

    g_out = builder.add_tensor("g_out", (b, s, d_hidden))
    g_opts = schema_fb.GeluOptionsT()
    g_opts.approximate = True
    builder.add_operator("GELU", [gate], [g_out], g_opts)

    if geglu:
      w_up = rng.standard_normal((d_hidden, d_in)).astype(np.float32) * 0.25
      w_up_c = builder.add_constant("w_up", w_up)
      # Emit `up` after `GELU` to verify P7 preserves topological order.
      up = builder.add_tensor("up", (b, s, d_hidden))
      builder.add_operator("FULLY_CONNECTED", [x, w_up_c], [up], fc_opts)
      mlp_act = builder.add_tensor("mlp_act", (b, s, d_hidden))
      mul_ins = [up, g_out] if reverse_mul_order else [g_out, up]
      builder.add_operator("MUL", mul_ins, [mlp_act], schema_fb.MulOptionsT())
    else:
      w_up = None
      mlp_act = g_out

    y = builder.add_output("y", (b, s, d_in))
    builder.add_operator("FULLY_CONNECTED", [mlp_act, w_down_c], [y], fc_opts)

    x_val = rng.standard_normal((b, s, d_in), dtype=np.float32)
    opts = CompilerOptions(
        precision=precision,
        activation_layout=options_lib.LayoutPolicy.NCHW,
    )
    model, outputs = self._compile_and_run(builder, {"x": x_val}, options=opts)
    subgraph = model.subgraph(0)
    gelu_op = next(op for op in subgraph.ops if op.code == OpCode.GELU)
    self.assertEqual(gelu_op.outputs[0].shape, (b, d_hidden, 1, s))
    if geglu:
      mul_op = next(op for op in subgraph.ops if op.code == OpCode.MUL)
      self.assertEqual(mul_op.outputs[0].shape, (b, d_hidden, 1, s))

    gate_np = x_val @ w_gate.T
    gelu_np = (
        0.5
        * gate_np
        * (
            1.0
            + np.tanh(np.sqrt(2.0 / np.pi) * (gate_np + 0.044715 * gate_np**3))
        )
    )
    act_np = gelu_np * (x_val @ w_up.T) if w_up is not None else gelu_np
    expected = act_np @ w_down.T
    tol = 5e-3 if precision == options_lib.Precision.FP16 else 1e-5
    np.testing.assert_allclose(outputs["y"], expected, rtol=tol, atol=tol)

  def test_p7_skipped_when_nhwc_or_without_matmul_neighbor(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 4, 8))
    y = builder.add_output("y", (1, 4, 8))
    g_opts = schema_fb.GeluOptionsT()
    g_opts.approximate = True
    builder.add_operator("GELU", [x], [y], g_opts)

    model = builder.build()
    patterns.pattern_pass(
        model,
        CompilerOptions(activation_layout=options_lib.LayoutPolicy.NCHW),
        STRUCTURAL_REGISTRY,
    )
    model.validate()
    self.assertEqual(test_util.op_names(model.subgraph(0)), ["GELU"])
    self.assertEqual(model.subgraph(0).ops[0].outputs[0].shape, (1, 4, 8))

  # ----------------------------------------------------------------------- P8

  @parameterized.product(
      mean_centered=[False, True],
      square=["MUL", "POW"],
      with_scale=[True, False],
      precision=[options_lib.Precision.PRESERVE, options_lib.Precision.FP16],
  )
  def test_p8_unfused_rms_and_layer_norm_fold_to_composite_and_match_numpy(
      self, mean_centered, square, with_scale, precision
  ):
    rng = np.random.default_rng(47)
    shape = (1, 3, 4, 8)
    var_shape = (1, 3, 4, 1)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    axis_c = builder.add_constant("axis", np.array([-1], np.int32))

    if mean_centered:
      mean_t = builder.add_tensor("mean", var_shape)
      d = builder.add_tensor("d", shape)
      builder.add_operator("MEAN", [x_in, axis_c], [mean_t], reducer)
      builder.add_operator("SUB", [x_in, mean_t], [d], schema_fb.SubOptionsT())
    else:
      d = x_in

    sq = builder.add_tensor("sq", shape)
    if square == "POW":
      two_c = builder.add_constant("two", np.array(2.0, np.float32))
      builder.add_operator("POW", [d, two_c], [sq])
    else:
      builder.add_operator("MUL", [d, d], [sq], schema_fb.MulOptionsT())

    var = builder.add_tensor("var", var_shape)
    var_eps = builder.add_tensor("var_eps", var_shape)
    inv = builder.add_tensor("inv", var_shape)
    eps_c = builder.add_constant("eps", np.array(1e-6, np.float32))
    builder.add_operator("MEAN", [sq, axis_c], [var], reducer)
    builder.add_operator(
        "ADD", [var, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv])

    if with_scale:
      normed = builder.add_tensor("normed", shape)
      gamma_val = rng.uniform(0.5, 1.5, size=(1, 1, 1, 8)).astype(np.float32)
      gamma_c = builder.add_constant("gamma", gamma_val)
      y = builder.add_output("y", shape)
      builder.add_operator("MUL", [d, inv], [normed], schema_fb.MulOptionsT())
      builder.add_operator(
          "MUL", [normed, gamma_c], [y], schema_fb.MulOptionsT()
      )
    else:
      gamma_val = np.ones((8,), dtype=np.float32)
      y = builder.add_output("y", shape)
      builder.add_operator("MUL", [d, inv], [y], schema_fb.MulOptionsT())

    x_val = rng.standard_normal(shape, dtype=np.float32)
    opts = CompilerOptions(precision=precision)
    model, outputs = self._compile_and_run(builder, {"x": x_val}, options=opts)
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.RSQRT), 0)
    composites = [
        op for op in subgraph.ops if op.code == OpCode.STABLEHLO_COMPOSITE
    ]
    self.assertLen(composites, 1)
    comp = composites[0]
    self.assertEqual(
        registry_lib.op_name(comp), "STABLEHLO_COMPOSITE:odml.rms_norm"
    )
    self.assertEqual(comp.inputs[1].shape, (8,))
    if precision == options_lib.Precision.FP16:
      self.assertEqual(comp.outputs[0].element_type, ElementType.FLOAT16)

    d_np = (
        x_val - np.mean(x_val, axis=-1, keepdims=True)
        if mean_centered
        else x_val
    )
    expected = (
        d_np
        / np.sqrt(np.mean(d_np * d_np, axis=-1, keepdims=True) + 1e-6)
        * gamma_val
    )
    tol = 5e-3 if precision == options_lib.Precision.FP16 else 1e-5
    np.testing.assert_allclose(outputs["y"], expected, rtol=tol, atol=tol)

  def test_p8_skipped_when_decomposition_requested_or_non_last_axis(self):
    def _build_rmsnorm(axis: int, var_shape: tuple[int, int]) -> ModelBuilder:
      builder = ModelBuilder()
      x = builder.add_input("x", (2, 4))
      sq = builder.add_tensor("sq", (2, 4))
      var = builder.add_tensor("var", var_shape)
      var_eps = builder.add_tensor("var_eps", var_shape)
      inv = builder.add_tensor("inv", var_shape)
      y = builder.add_output("y", (2, 4))
      reducer = schema_fb.ReducerOptionsT()
      reducer.keepDims = True
      builder.add_operator("MUL", [x, x], [sq], schema_fb.MulOptionsT())
      builder.add_operator(
          "MEAN",
          [sq, builder.add_constant("axis", np.array([axis], np.int32))],
          [var],
          reducer,
      )
      builder.add_operator(
          "ADD",
          [var, builder.add_constant("eps", np.array(1e-6, np.float32))],
          [var_eps],
          schema_fb.AddOptionsT(),
      )
      builder.add_operator("RSQRT", [var_eps], [inv])
      builder.add_operator("MUL", [x, inv], [y], schema_fb.MulOptionsT())
      return builder

    model = _build_rmsnorm(-1, (2, 1)).build()
    decomp_opts = CompilerOptions(
        lowerings={"STABLEHLO_COMPOSITE:odml.rms_norm": "decomposition"}
    )
    patterns.pattern_pass(model, decomp_opts, STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.RSQRT), 1)
    self.assertEqual(
        test_util.count_ops(model.subgraph(0), OpCode.STABLEHLO_COMPOSITE), 0
    )

    model_axis0 = _build_rmsnorm(0, (1, 4)).build()
    patterns.pattern_pass(model_axis0, CompilerOptions(), STRUCTURAL_REGISTRY)
    model_axis0.validate()
    self.assertEqual(
        test_util.count_ops(model_axis0.subgraph(0), OpCode.RSQRT), 1
    )
    self.assertEqual(
        test_util.count_ops(
            model_axis0.subgraph(0), OpCode.STABLEHLO_COMPOSITE
        ),
        0,
    )

  def test_p8_fuses_rms_norm_with_dynamic_non_1d_scale(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2, 3, 8))
    gamma = builder.add_input("gamma", (1, 1, 1, 8))
    sq = builder.add_tensor("sq", (1, 2, 3, 8))
    var = builder.add_tensor("var", (1, 2, 3, 1))
    var_eps = builder.add_tensor("var_eps", (1, 2, 3, 1))
    inv = builder.add_tensor("inv", (1, 2, 3, 1))
    normed = builder.add_tensor("normed", (1, 2, 3, 8))
    y = builder.add_output("y", (1, 2, 3, 8))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("MUL", [x, x], [sq], schema_fb.MulOptionsT())
    builder.add_operator(
        "MEAN",
        [sq, builder.add_constant("axis", np.array([3], np.int32))],
        [var],
        reducer,
    )
    builder.add_operator(
        "ADD",
        [var, builder.add_constant("eps", np.array(1e-6, np.float32))],
        [var_eps],
        schema_fb.AddOptionsT(),
    )
    builder.add_operator("RSQRT", [var_eps], [inv])
    builder.add_operator("MUL", [x, inv], [normed], schema_fb.MulOptionsT())
    builder.add_operator("MUL", [normed, gamma], [y], schema_fb.MulOptionsT())

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        ["STABLEHLO_COMPOSITE:odml.rms_norm"],
    )
    comp = model.subgraph(0).ops[0]
    self.assertEqual(comp.inputs[1].shape, (1, 1, 1, 8))
    self.assertEqual(model.subgraph(1).inputs[1].shape, (1, 1, 1, 8))

  @parameterized.product(
      variant=[
          "sum_mul_keepdims",
          "sum_mul_lhs_keepdims",
          "sum_mul_nokeepdims_reshape_after_sum",
          "sum_mul_nokeepdims_reshape_after_mul",
          "sum_mul_nokeepdims_reshape_after_add",
          "sum_mul_nokeepdims_reshape_after_rsqrt",
          "sum_div_keepdims",
          "sum_div_nokeepdims_reshape_after_sum",
      ],
      precision=[options_lib.Precision.PRESERVE, options_lib.Precision.FP16],
  )
  def test_p8_sum_based_rms_norm_folds_to_composite_and_matches_numpy(
      self, variant, precision
  ):
    rng = np.random.default_rng(48)
    shape = (1, 3, 4, 8)
    channels = shape[-1]
    var_shape = (1, 3, 4, 1)
    reduced_shape = shape[:-1]
    reshape_pos = (
        variant.rsplit("_after_", maxsplit=1)[1]
        if "_after_" in variant
        else None
    )
    nokeepdims = reshape_pos is not None

    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    sq = builder.add_tensor("sq", shape)
    builder.add_operator("MUL", [x_in, x_in], [sq], schema_fb.MulOptionsT())
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = not nokeepdims
    axis_c = builder.add_constant("axis", np.array([3], np.int32))
    cur_shape = reduced_shape if nokeepdims else var_shape
    cur = builder.add_tensor("summed", cur_shape)
    builder.add_operator("SUM", [sq, axis_c], [cur], reducer)

    def _add_unit_reshape(src: int, name: str) -> int:
      dst = builder.add_tensor(name, var_shape)
      shape_c = builder.add_constant(
          f"{name}_shape", np.array(var_shape, np.int32)
      )
      builder.add_operator("RESHAPE", [src, shape_c], [dst])
      return dst

    if reshape_pos == "sum":
      cur = _add_unit_reshape(cur, "summed_4d")
      cur_shape = var_shape

    var = builder.add_tensor("var", cur_shape)
    if variant.startswith("sum_div_"):
      dim_c = builder.add_constant("dim", np.array(float(channels), np.float32))
      builder.add_operator("DIV", [cur, dim_c], [var], schema_fb.DivOptionsT())
    else:
      inv_d = builder.add_constant(
          "inv_d", np.array(1.0 / channels, np.float32)
      )
      mul_inputs = (
          [inv_d, cur] if variant == "sum_mul_lhs_keepdims" else [cur, inv_d]
      )
      builder.add_operator("MUL", mul_inputs, [var], schema_fb.MulOptionsT())
    cur = var
    if reshape_pos == "mul":
      cur = _add_unit_reshape(cur, "var_4d")
      cur_shape = var_shape

    eps_c = builder.add_constant("eps", np.array(1e-6, np.float32))
    var_eps = builder.add_tensor("var_eps", cur_shape)
    builder.add_operator(
        "ADD", [cur, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    cur = var_eps
    if reshape_pos == "add":
      cur = _add_unit_reshape(cur, "var_eps_4d")
      cur_shape = var_shape

    inv = builder.add_tensor("inv", cur_shape)
    builder.add_operator("RSQRT", [cur], [inv])
    if reshape_pos == "rsqrt":
      inv = _add_unit_reshape(inv, "inv_4d")

    normed = builder.add_tensor("normed", shape)
    gamma_val = rng.uniform(0.5, 1.5, size=(channels,)).astype(np.float32)
    gamma_c = builder.add_constant("gamma", gamma_val)
    y = builder.add_output("y", shape)
    builder.add_operator("MUL", [x_in, inv], [normed], schema_fb.MulOptionsT())
    builder.add_operator("MUL", [normed, gamma_c], [y], schema_fb.MulOptionsT())

    x_val = rng.standard_normal(shape, dtype=np.float32)
    opts = CompilerOptions(precision=precision)
    model, outputs = self._compile_and_run(builder, {"x": x_val}, options=opts)
    subgraph = model.subgraph(0)
    expected_ops = (
        ["CAST", "STABLEHLO_COMPOSITE:odml.rms_norm", "CAST"]
        if precision == options_lib.Precision.FP16
        else ["STABLEHLO_COMPOSITE:odml.rms_norm"]
    )
    self.assertEqual(test_util.op_names(subgraph), expected_ops)
    expected = (
        x_val
        / np.sqrt(np.mean(x_val * x_val, axis=-1, keepdims=True) + 1e-6)
        * gamma_val
    )
    tol = 5e-3 if precision == options_lib.Precision.FP16 else 1e-5
    np.testing.assert_allclose(outputs["y"], expected, rtol=tol, atol=tol)

  @parameterized.parameters((ElementType.BFLOAT16, 2), (ElementType.FLOAT64, 8))
  def test_p8_sum_skips_unreadable_float_scale_without_crashing(
      self, element_type, itemsize
  ):
    shape = (2, 8)
    var_shape = (2, 1)
    builder = ModelBuilder()
    x = builder.add_input("x", shape)
    sq = builder.add_tensor("sq", shape)
    summed = builder.add_tensor("summed", var_shape)
    var = builder.add_tensor("var", var_shape)
    var_eps = builder.add_tensor("var_eps", var_shape)
    inv = builder.add_tensor("inv", var_shape)
    y = builder.add_output("y", shape)
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("MUL", [x, x], [sq], schema_fb.MulOptionsT())
    builder.add_operator(
        "SUM",
        [sq, builder.add_constant("axis", np.array([-1], np.int32))],
        [summed],
        reducer,
    )
    factor = builder.add_constant("factor", np.array(1.0 / 8.0, np.float32))
    builder.add_operator(
        "MUL", [summed, factor], [var], schema_fb.MulOptionsT()
    )
    builder.add_operator(
        "ADD",
        [var, builder.add_constant("eps", np.array(1e-6, np.float32))],
        [var_eps],
        schema_fb.AddOptionsT(),
    )
    builder.add_operator("RSQRT", [var_eps], [inv])
    builder.add_operator("MUL", [x, inv], [y], schema_fb.MulOptionsT())

    model = builder.build()
    subgraph = model.subgraph(0)
    scale_mul = [op for op in subgraph.ops if op.code == OpCode.MUL][1]
    bad_scale = subgraph.add_tensor(
        shape=(), element_type=element_type, weights=bytes(itemsize)
    )
    scale_mul.set_input(1, bad_scale)
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.RSQRT), 1)
    self.assertEqual(
        test_util.count_ops(subgraph, OpCode.STABLEHLO_COMPOSITE), 0
    )

  @parameterized.parameters(
      "wrong_mul_scale",
      "wrong_divisor",
      "div_reversed",
      "nokeepdims_no_reshape",
  )
  def test_p8_sum_with_non_reciprocal_scale_is_not_folded(self, variant):
    nokeepdims = variant == "nokeepdims_no_reshape"
    shape = (4, 4) if nokeepdims else (2, 8)
    channels = shape[-1]
    var_shape = (4,) if nokeepdims else (2, 1)
    builder = ModelBuilder()
    x = builder.add_input("x", shape)
    sq = builder.add_tensor("sq", shape)
    summed = builder.add_tensor("summed", var_shape)
    var = builder.add_tensor("var", var_shape)
    var_eps = builder.add_tensor("var_eps", var_shape)
    inv = builder.add_tensor("inv", var_shape)
    y = builder.add_output("y", shape)
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = not nokeepdims
    builder.add_operator("MUL", [x, x], [sq], schema_fb.MulOptionsT())
    builder.add_operator(
        "SUM",
        [sq, builder.add_constant("axis", np.array([-1], np.int32))],
        [summed],
        reducer,
    )
    if variant in ("wrong_mul_scale", "nokeepdims_no_reshape"):
      factor_val = 1.0 / channels if nokeepdims else 2.0 / channels
      factor = builder.add_constant("factor", np.array(factor_val, np.float32))
      builder.add_operator(
          "MUL", [summed, factor], [var], schema_fb.MulOptionsT()
      )
    elif variant == "wrong_divisor":
      divisor = builder.add_constant(
          "divisor", np.array(float(channels - 1), np.float32)
      )
      builder.add_operator(
          "DIV", [summed, divisor], [var], schema_fb.DivOptionsT()
      )
    else:
      divisor = builder.add_constant(
          "divisor", np.array(float(channels), np.float32)
      )
      builder.add_operator(
          "DIV", [divisor, summed], [var], schema_fb.DivOptionsT()
      )
    builder.add_operator(
        "ADD",
        [var, builder.add_constant("eps", np.array(1e-6, np.float32))],
        [var_eps],
        schema_fb.AddOptionsT(),
    )
    builder.add_operator("RSQRT", [var_eps], [inv])
    builder.add_operator("MUL", [x, inv], [y], schema_fb.MulOptionsT())

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.RSQRT), 1)
    self.assertEqual(
        test_util.count_ops(model.subgraph(0), OpCode.STABLEHLO_COMPOSITE), 0
    )

  @parameterized.product(
      with_scale=[True, False],
      neg_mode=["sub_zero", "neg", "mul_neg_one", "sub_direct"],
      precision=[options_lib.Precision.PRESERVE, options_lib.Precision.FP16],
  )
  def test_p8_folds_ai_edge_torch_layer_norm_and_matches_numpy(
      self, with_scale, neg_mode, precision
  ):
    rng = np.random.default_rng(81)
    shape = (1, 5, 16)
    var_shape = (1, 5, 1)
    flat_shape = (5,)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    axes = builder.add_constant("axes", np.array([0, 2], np.int32))
    var_shape_c = builder.add_constant(
        "var_shape", np.array(var_shape, np.int32)
    )
    eps_c = builder.add_constant("eps", np.array(1e-5, np.float32))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False

    mean_flat = builder.add_tensor("mean_flat", flat_shape)
    mean_kd = builder.add_tensor("mean_kd", var_shape)
    sq = builder.add_tensor("sq", shape)
    var_flat = builder.add_tensor("var_flat", flat_shape)
    var_eps = builder.add_tensor("var_eps", flat_shape)
    inv_flat = builder.add_tensor("inv_flat", flat_shape)
    mean_inv = builder.add_tensor("mean_inv", flat_shape)
    inv_kd = builder.add_tensor("inv_kd", var_shape)
    x_scaled = builder.add_tensor("x_scaled", shape)
    shift_kd = builder.add_tensor("shift_kd", var_shape)

    builder.add_operator("MEAN", [x_in, axes], [mean_flat], reducer)
    builder.add_operator("RESHAPE", [mean_flat, var_shape_c], [mean_kd])
    builder.add_operator("SQUARED_DIFFERENCE", [x_in, mean_kd], [sq])
    builder.add_operator("MEAN", [sq, axes], [var_flat], reducer)
    builder.add_operator(
        "ADD", [var_flat, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv_flat])
    builder.add_operator(
        "MUL", [mean_flat, inv_flat], [mean_inv], schema_fb.MulOptionsT()
    )
    match neg_mode:
      case "sub_zero":
        zero_c = builder.add_constant("zero", np.array(0.0, np.float32))
        shift_src = builder.add_tensor("neg_mi", flat_shape)
        builder.add_operator(
            "SUB", [zero_c, mean_inv], [shift_src], schema_fb.SubOptionsT()
        )
      case "neg":
        shift_src = builder.add_tensor("neg_mi", flat_shape)
        builder.add_operator("NEG", [mean_inv], [shift_src])
      case "mul_neg_one":
        neg1_c = builder.add_constant("neg1", np.array(-1.0, np.float32))
        shift_src = builder.add_tensor("neg_mi", flat_shape)
        builder.add_operator(
            "MUL", [mean_inv, neg1_c], [shift_src], schema_fb.MulOptionsT()
        )
      case _:
        shift_src = mean_inv

    builder.add_operator("RESHAPE", [inv_flat, var_shape_c], [inv_kd])
    builder.add_operator(
        "MUL", [x_in, inv_kd], [x_scaled], schema_fb.MulOptionsT()
    )
    builder.add_operator("RESHAPE", [shift_src, var_shape_c], [shift_kd])

    combine_code = "SUB" if neg_mode == "sub_direct" else "ADD"
    combine_opts = (
        schema_fb.SubOptionsT()
        if neg_mode == "sub_direct"
        else schema_fb.AddOptionsT()
    )
    if with_scale:
      normed = builder.add_tensor("normed", shape)
      gamma_val = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
      gamma_c = builder.add_constant("gamma", gamma_val)
      y = builder.add_output("y", shape)
      builder.add_operator(
          combine_code, [x_scaled, shift_kd], [normed], combine_opts
      )
      builder.add_operator(
          "MUL", [normed, gamma_c], [y], schema_fb.MulOptionsT()
      )
    else:
      gamma_val = np.ones((16,), dtype=np.float32)
      y = builder.add_output("y", shape)
      builder.add_operator(
          combine_code, [x_scaled, shift_kd], [y], combine_opts
      )

    x_val = rng.standard_normal(shape, dtype=np.float32)
    opts = CompilerOptions(precision=precision)
    model, outputs = self._compile_and_run(builder, {"x": x_val}, options=opts)
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.RSQRT), 0)
    self.assertEqual(
        test_util.count_ops(subgraph, OpCode.SQUARED_DIFFERENCE), 0
    )
    composites = [
        op for op in subgraph.ops if op.code == OpCode.STABLEHLO_COMPOSITE
    ]
    self.assertLen(composites, 1)
    self.assertEqual(
        registry_lib.op_name(composites[0]), "STABLEHLO_COMPOSITE:odml.rms_norm"
    )
    if precision == options_lib.Precision.FP16:
      self.assertEqual(
          composites[0].outputs[0].element_type, ElementType.FLOAT16
      )

    mean_np = np.mean(x_val, axis=-1, keepdims=True)
    d_np = x_val - mean_np
    var_np = np.mean(d_np * d_np, axis=-1, keepdims=True)
    expected = d_np / np.sqrt(var_np + 1e-5) * gamma_val
    tol = 5e-3 if precision == options_lib.Precision.FP16 else 1e-5
    np.testing.assert_allclose(outputs["y"], expected, rtol=tol, atol=tol)

  @parameterized.named_parameters(
      ("tf_fused_gamma_fp32", "tf", options_lib.Precision.PRESERVE),
      ("tf_fused_gamma_fp16", "tf", options_lib.Precision.FP16),
      ("torch_sqdiff_fp32", "torch_sqdiff", options_lib.Precision.PRESERVE),
      ("torch_sqdiff_fp16", "torch_sqdiff", options_lib.Precision.FP16),
  )
  def test_p8_folds_tf_and_sqdiff_layer_norm_and_matches_numpy(
      self, variant, precision
  ):
    rng = np.random.default_rng(82)
    shape = (2, 4, 8)
    var_shape = (2, 4, 1)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    axis_c = builder.add_constant("axis", np.array([-1], np.int32))
    eps_c = builder.add_constant("eps", np.array(1e-6, np.float32))
    gamma_val = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
    gamma_c = builder.add_constant("gamma", gamma_val)
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True

    mean = builder.add_tensor("mean", var_shape)
    sq = builder.add_tensor("sq", shape)
    var = builder.add_tensor("var", var_shape)
    var_eps = builder.add_tensor("var_eps", var_shape)
    inv = builder.add_tensor("inv", var_shape)
    y = builder.add_output("y", shape)

    builder.add_operator("MEAN", [x_in, axis_c], [mean], reducer)
    builder.add_operator("SQUARED_DIFFERENCE", [x_in, mean], [sq])
    builder.add_operator("MEAN", [sq, axis_c], [var], reducer)
    builder.add_operator(
        "ADD", [var, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv])

    if variant == "tf":
      s = builder.add_tensor("s", shape)
      xs = builder.add_tensor("xs", shape)
      ms = builder.add_tensor("ms", shape)
      builder.add_operator("MUL", [inv, gamma_c], [s], schema_fb.MulOptionsT())
      builder.add_operator("MUL", [x_in, s], [xs], schema_fb.MulOptionsT())
      builder.add_operator("MUL", [mean, s], [ms], schema_fb.MulOptionsT())
      builder.add_operator("SUB", [xs, ms], [y], schema_fb.SubOptionsT())
    else:
      d = builder.add_tensor("d", shape)
      normed = builder.add_tensor("normed", shape)
      builder.add_operator("SUB", [x_in, mean], [d], schema_fb.SubOptionsT())
      builder.add_operator("MUL", [d, inv], [normed], schema_fb.MulOptionsT())
      builder.add_operator(
          "MUL", [normed, gamma_c], [y], schema_fb.MulOptionsT()
      )

    x_val = rng.standard_normal(shape, dtype=np.float32)
    opts = CompilerOptions(precision=precision)
    model, outputs = self._compile_and_run(builder, {"x": x_val}, options=opts)
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.RSQRT), 0)
    self.assertEqual(
        test_util.count_ops(subgraph, OpCode.STABLEHLO_COMPOSITE), 1
    )
    # Reuses existing keepDims=True MEAN without duplicating it.
    self.assertEqual(test_util.count_ops(subgraph, OpCode.MEAN), 1)
    d_np = x_val - np.mean(x_val, axis=-1, keepdims=True)
    var_np = np.mean(d_np * d_np, axis=-1, keepdims=True)
    expected = d_np / np.sqrt(var_np + 1e-6) * gamma_val
    tol = 5e-3 if precision == options_lib.Precision.FP16 else 1e-5
    np.testing.assert_allclose(outputs["y"], expected, rtol=tol, atol=tol)

  def test_p8_skips_layer_norm_reducing_non_singleton_extra_axis(self):
    # Reducing axis 0 when dim 0 == 2 is NOT last-axis LayerNorm.
    shape = (2, 5, 8)
    var_shape = (1, 5, 1)
    flat_shape = (5,)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    axes = builder.add_constant("axes", np.array([0, 2], np.int32))
    var_shape_c = builder.add_constant(
        "var_shape", np.array(var_shape, np.int32)
    )
    eps_c = builder.add_constant("eps", np.array(1e-5, np.float32))
    zero_c = builder.add_constant("zero", np.array(0.0, np.float32))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False

    mean_flat = builder.add_tensor("mean_flat", flat_shape)
    mean_kd = builder.add_tensor("mean_kd", var_shape)
    sq = builder.add_tensor("sq", shape)
    var_flat = builder.add_tensor("var_flat", flat_shape)
    var_eps = builder.add_tensor("var_eps", flat_shape)
    inv_flat = builder.add_tensor("inv_flat", flat_shape)
    mean_inv = builder.add_tensor("mean_inv", flat_shape)
    neg_mi = builder.add_tensor("neg_mi", flat_shape)
    inv_kd = builder.add_tensor("inv_kd", var_shape)
    x_scaled = builder.add_tensor("x_scaled", shape)
    shift_kd = builder.add_tensor("shift_kd", var_shape)
    y = builder.add_output("y", shape)

    builder.add_operator("MEAN", [x_in, axes], [mean_flat], reducer)
    builder.add_operator("RESHAPE", [mean_flat, var_shape_c], [mean_kd])
    builder.add_operator("SQUARED_DIFFERENCE", [x_in, mean_kd], [sq])
    builder.add_operator("MEAN", [sq, axes], [var_flat], reducer)
    builder.add_operator(
        "ADD", [var_flat, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv_flat])
    builder.add_operator(
        "MUL", [mean_flat, inv_flat], [mean_inv], schema_fb.MulOptionsT()
    )
    builder.add_operator(
        "SUB", [zero_c, mean_inv], [neg_mi], schema_fb.SubOptionsT()
    )
    builder.add_operator("RESHAPE", [inv_flat, var_shape_c], [inv_kd])
    builder.add_operator(
        "MUL", [x_in, inv_kd], [x_scaled], schema_fb.MulOptionsT()
    )
    builder.add_operator("RESHAPE", [neg_mi, var_shape_c], [shift_kd])
    builder.add_operator(
        "ADD", [x_scaled, shift_kd], [y], schema_fb.AddOptionsT()
    )

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.RSQRT), 1)
    self.assertEqual(
        test_util.count_ops(model.subgraph(0), OpCode.STABLEHLO_COMPOSITE), 0
    )

  def test_p8_skips_cross_axis_broadcast_of_unreshaped_inv(self):
    # On (1, 5, 5), unreshaped MUL(x, inv_flat) broadcasts along axis 2, not 1.
    shape = (1, 5, 5)
    var_shape = (1, 5, 1)
    flat_shape = (5,)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    axes = builder.add_constant("axes", np.array([0, 2], np.int32))
    var_shape_c = builder.add_constant(
        "var_shape", np.array(var_shape, np.int32)
    )
    eps_c = builder.add_constant("eps", np.array(1e-5, np.float32))
    zero_c = builder.add_constant("zero", np.array(0.0, np.float32))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False

    mean_flat = builder.add_tensor("mean_flat", flat_shape)
    mean_kd = builder.add_tensor("mean_kd", var_shape)
    sq = builder.add_tensor("sq", shape)
    var_flat = builder.add_tensor("var_flat", flat_shape)
    var_eps = builder.add_tensor("var_eps", flat_shape)
    inv_flat = builder.add_tensor("inv_flat", flat_shape)
    mean_inv = builder.add_tensor("mean_inv", flat_shape)
    neg_mi = builder.add_tensor("neg_mi", flat_shape)
    x_scaled = builder.add_tensor("x_scaled", shape)
    shift_kd = builder.add_tensor("shift_kd", var_shape)
    y = builder.add_output("y", shape)

    builder.add_operator("MEAN", [x_in, axes], [mean_flat], reducer)
    builder.add_operator("RESHAPE", [mean_flat, var_shape_c], [mean_kd])
    builder.add_operator("SQUARED_DIFFERENCE", [x_in, mean_kd], [sq])
    builder.add_operator("MEAN", [sq, axes], [var_flat], reducer)
    builder.add_operator(
        "ADD", [var_flat, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv_flat])
    builder.add_operator(
        "MUL", [mean_flat, inv_flat], [mean_inv], schema_fb.MulOptionsT()
    )
    builder.add_operator(
        "SUB", [zero_c, mean_inv], [neg_mi], schema_fb.SubOptionsT()
    )
    builder.add_operator(
        "MUL", [x_in, inv_flat], [x_scaled], schema_fb.MulOptionsT()
    )
    builder.add_operator("RESHAPE", [neg_mi, var_shape_c], [shift_kd])
    builder.add_operator(
        "ADD", [x_scaled, shift_kd], [y], schema_fb.AddOptionsT()
    )

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.RSQRT), 1)
    self.assertEqual(
        test_util.count_ops(model.subgraph(0), OpCode.STABLEHLO_COMPOSITE), 0
    )

  def test_p8_layer_norm_preserves_mean_when_aliased_as_scale(self):
    # On (1, 1, 1), mean_kd can legally serve as gamma; must not be deleted.
    shape = (1, 1, 1)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    axes = builder.add_constant("axes", np.array([0, 2], np.int32))
    var_shape_c = builder.add_constant("var_shape", np.array(shape, np.int32))
    eps_c = builder.add_constant("eps", np.array(1e-5, np.float32))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = False

    mean_flat = builder.add_tensor("mean_flat", (1,))
    mean_kd = builder.add_tensor("mean_kd", shape)
    sq = builder.add_tensor("sq", shape)
    var_flat = builder.add_tensor("var_flat", (1,))
    var_eps = builder.add_tensor("var_eps", (1,))
    inv_flat = builder.add_tensor("inv_flat", (1,))
    inv_kd = builder.add_tensor("inv_kd", shape)
    s = builder.add_tensor("s", shape)
    xs = builder.add_tensor("xs", shape)
    ms = builder.add_tensor("ms", shape)
    y = builder.add_output("y", shape)

    builder.add_operator("MEAN", [x_in, axes], [mean_flat], reducer)
    builder.add_operator("RESHAPE", [mean_flat, var_shape_c], [mean_kd])
    builder.add_operator("SQUARED_DIFFERENCE", [x_in, mean_kd], [sq])
    builder.add_operator("MEAN", [sq, axes], [var_flat], reducer)
    builder.add_operator(
        "ADD", [var_flat, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv_flat])
    builder.add_operator("RESHAPE", [inv_flat, var_shape_c], [inv_kd])
    builder.add_operator("MUL", [inv_kd, mean_kd], [s], schema_fb.MulOptionsT())
    builder.add_operator("MUL", [x_in, s], [xs], schema_fb.MulOptionsT())
    builder.add_operator("MUL", [mean_kd, s], [ms], schema_fb.MulOptionsT())
    builder.add_operator("SUB", [xs, ms], [y], schema_fb.SubOptionsT())

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.RSQRT), 0)
    self.assertEqual(
        test_util.count_ops(model.subgraph(0), OpCode.STABLEHLO_COMPOSITE), 1
    )
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.MEAN), 1)

  @parameterized.parameters((ElementType.BFLOAT16, 2), (ElementType.FLOAT64, 8))
  def test_p8_skips_unreadable_float_eps_without_crashing(
      self, element_type, itemsize
  ):
    shape = (1, 3, 4)
    var_shape = (1, 3, 1)
    builder = ModelBuilder()
    x_in = builder.add_input("x", shape)
    axis_c = builder.add_constant("axis", np.array([-1], np.int32))
    eps_c = builder.add_constant("eps", np.array(1e-5, np.float32))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    mean = builder.add_tensor("mean", var_shape)
    sq = builder.add_tensor("sq", shape)
    var = builder.add_tensor("var", var_shape)
    var_eps = builder.add_tensor("var_eps", var_shape)
    inv = builder.add_tensor("inv", var_shape)
    d = builder.add_tensor("d", shape)
    y = builder.add_output("y", shape)
    builder.add_operator("MEAN", [x_in, axis_c], [mean], reducer)
    builder.add_operator("SQUARED_DIFFERENCE", [x_in, mean], [sq])
    builder.add_operator("MEAN", [sq, axis_c], [var], reducer)
    builder.add_operator(
        "ADD", [var, eps_c], [var_eps], schema_fb.AddOptionsT()
    )
    builder.add_operator("RSQRT", [var_eps], [inv])
    builder.add_operator("SUB", [x_in, mean], [d], schema_fb.SubOptionsT())
    builder.add_operator("MUL", [d, inv], [y], schema_fb.MulOptionsT())

    model = builder.build()
    subgraph = model.subgraph(0)
    add_op = [op for op in subgraph.ops if op.code == OpCode.ADD][0]
    bad_eps = subgraph.add_tensor(
        shape=(), element_type=element_type, weights=bytes(itemsize)
    )
    add_op.set_input(1, bad_eps)
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(subgraph, OpCode.RSQRT), 1)
    self.assertEqual(
        test_util.count_ops(subgraph, OpCode.STABLEHLO_COMPOSITE), 0
    )

  @parameterized.named_parameters(
      ("unused_trailing_pad_fp32", 6, 4, False, False, 2),
      ("unused_trailing_pad_fp16_qat", 6, 4, True, False, 2),
      ("unused_trailing_pad_duplicate_reshapes_qat", 6, 4, True, True, 2),
      ("used_trailing_pad_kept", 5, 3, False, False, 2),
      ("single_window_fp32", 6, 4, False, False, 1),
  )
  def test_p9_folds_sliding_block_concat(
      self,
      seq_len: int,
      pad_after: int,
      quantized_same_scale: bool,
      duplicate_reshapes: bool,
      num_windows: int,
  ):
    builder = ModelBuilder()
    rng = np.random.default_rng(91)
    x_val = rng.uniform(-1.5, 1.5, size=(1, seq_len, 2, 4)).astype(np.float32)

    q_params = (
        tflite_model_builder.quantization(scales=0.05, zero_points=0)
        if quantized_same_scale
        else None
    )
    dtype = ElementType.INT8 if quantized_same_scale else ElementType.FLOAT32

    x_in = builder.add_input("x", (1, seq_len, 2, 4), ElementType.FLOAT32)
    if quantized_same_scale:
      x_q = builder.add_tensor(
          "x_q", (1, seq_len, 2, 4), dtype, quantization_parameters=q_params
      )
      builder.add_operator("QUANTIZE", [x_in], [x_q])
      src = x_q
    else:
      src = x_in

    padded_len = seq_len + pad_after
    total_blocks = padded_len // 2
    block_len = 2
    padded = builder.add_tensor(
        "padded", (1, padded_len, 2, 4), dtype, quantization_parameters=q_params
    )
    paddings = builder.add_constant(
        "paddings",
        np.array([[0, 0], [0, pad_after], [0, 0], [0, 0]], np.int32),
    )
    builder.add_operator("PAD", [src, paddings], [padded])

    reshaped0 = builder.add_tensor(
        "reshaped0",
        (total_blocks, block_len, 2, 4),
        dtype,
        quantization_parameters=q_params,
    )
    r_shape_c = builder.add_constant(
        "r_shape", np.array([total_blocks, block_len, 2, 4], np.int32)
    )
    r_opts = schema_fb.ReshapeOptionsT()
    r_opts.newShape = [total_blocks, block_len, 2, 4]
    builder.add_operator("RESHAPE", [padded, r_shape_c], [reshaped0], r_opts)
    if duplicate_reshapes:
      reshaped1 = builder.add_tensor(
          "reshaped1",
          (total_blocks, block_len, 2, 4),
          dtype,
          quantization_parameters=q_params,
      )
      builder.add_operator("RESHAPE", [padded, r_shape_c], [reshaped1], r_opts)
    else:
      reshaped1 = reshaped0

    s0 = builder.add_tensor(
        "s0",
        (num_windows, block_len, 2, 4),
        dtype,
        quantization_parameters=q_params,
    )
    s1 = builder.add_tensor(
        "s1",
        (num_windows, block_len, 2, 4),
        dtype,
        quantization_parameters=q_params,
    )
    sz_c = builder.add_constant(
        "sz", np.array([num_windows, block_len, 2, 4], np.int32)
    )
    builder.add_operator(
        "SLICE",
        [
            reshaped0,
            builder.add_constant("b0", np.array([0, 0, 0, 0], np.int32)),
            sz_c,
        ],
        [s0],
    )
    builder.add_operator(
        "SLICE",
        [
            reshaped1,
            builder.add_constant("b1", np.array([1, 0, 0, 0], np.int32)),
            sz_c,
        ],
        [s1],
    )

    cat_opts = schema_fb.ConcatenationOptionsT()
    cat_opts.axis = 1
    out_shape = (num_windows, 2 * block_len, 2, 4)
    if quantized_same_scale:
      cat_q = builder.add_tensor(
          "cat_q",
          out_shape,
          dtype,
          quantization_parameters=q_params,
      )
      builder.add_operator("CONCATENATION", [s0, s1], [cat_q], cat_opts)
      y_out = builder.add_output("y", out_shape, ElementType.FLOAT32)
      builder.add_operator("DEQUANTIZE", [cat_q], [y_out])
    else:
      y_out = builder.add_output("y", out_shape)
      builder.add_operator("CONCATENATION", [s0, s1], [y_out], cat_opts)

    opts = CompilerOptions(
        precision=(
            options_lib.Precision.FP16
            if quantized_same_scale
            else options_lib.Precision.PRESERVE
        )
    )
    model, outputs = self._compile_and_run(builder, {"x": x_val}, options=opts)
    subgraph = model.subgraph(0)
    self.assertEqual(test_util.count_ops(subgraph, OpCode.RESHAPE), 0)
    expected_pads = 0 if ((num_windows + 1) * block_len <= seq_len) else 1
    self.assertEqual(test_util.count_ops(subgraph, OpCode.PAD), expected_pads)
    if num_windows == 1:
      self.assertEqual(test_util.count_ops(subgraph, OpCode.CONCATENATION), 0)

    x_ref = (
        np.round(x_val / 0.05).clip(-128, 127) * np.float32(0.05)
        if quantized_same_scale
        else x_val
    )
    x_pad = np.pad(x_ref, ((0, 0), (0, pad_after), (0, 0), (0, 0)))
    expected = np.concatenate(
        [
            x_pad[:, w * block_len : (w + 2) * block_len, :, :]
            for w in range(num_windows)
        ],
        axis=0,
    )
    tol = 5e-3 if quantized_same_scale else 1e-6
    np.testing.assert_allclose(outputs["y"], expected, rtol=tol, atol=tol)

  def test_p9_skips_non_consecutive_block_slices(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 8, 2))
    reshaped = builder.add_tensor("r", (4, 2, 2))
    r_opts = schema_fb.ReshapeOptionsT()
    r_opts.newShape = [4, 2, 2]
    builder.add_operator(
        "RESHAPE",
        [x, builder.add_constant("rs", np.array([4, 2, 2], np.int32))],
        [reshaped],
        r_opts,
    )
    s0 = builder.add_tensor("s0", (2, 2, 2))
    s2 = builder.add_tensor("s2", (2, 2, 2))
    sz = builder.add_constant("sz", np.array([2, 2, 2], np.int32))
    builder.add_operator(
        "SLICE",
        [
            reshaped,
            builder.add_constant("b0", np.array([0, 0, 0], np.int32)),
            sz,
        ],
        [s0],
    )
    builder.add_operator(
        "SLICE",
        [
            reshaped,
            builder.add_constant("b2", np.array([2, 0, 0], np.int32)),
            sz,
        ],
        [s2],
    )
    y = builder.add_output("y", (2, 4, 2))
    cat_opts = schema_fb.ConcatenationOptionsT()
    cat_opts.axis = 1
    builder.add_operator("CONCATENATION", [s0, s2], [y], cat_opts)

    model = builder.build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    model.validate()
    self.assertEqual(test_util.count_ops(model.subgraph(0), OpCode.RESHAPE), 1)

  def test_pattern_pass_is_idempotent_and_skips_decomposition_subgraphs(self):
    builder = _build_floor_div_pattern((2, 4), constant_b=3)
    mlp_in = builder.add_input("mlp_in", (1, 4, 3))
    w_c = builder.add_constant("w", np.ones((5, 3), dtype=np.float32))
    fc_out = builder.add_tensor("fc_out", (1, 4, 5))
    mlp_out = builder.add_output("mlp_out", (1, 4, 5))
    fc_opts = schema_fb.FullyConnectedOptionsT()
    fc_opts.keepNumDims = True
    builder.add_operator("FULLY_CONNECTED", [mlp_in, w_c], [fc_out], fc_opts)
    builder.add_operator("GELU", [fc_out], [mlp_out], schema_fb.GeluOptionsT())

    decomp = builder.add_subgraph("decomp")
    dx = decomp.add_input("dx", (4,), ElementType.INT32)
    dzero = decomp.add_constant("dzero", np.array(0, np.int32))
    dne = decomp.add_tensor("dne", (4,), ElementType.BOOL)
    dy = decomp.add_output("dy", (4,), ElementType.BOOL)
    decomp.add_operator("NOT_EQUAL", [dx, dzero], [dne])
    decomp.add_operator("LOGICAL_NOT", [dne], [dy])

    # Reference `decomp` from a composite in the main subgraph so it is marked
    # as a decomposition subgraph.
    comp_in = builder.add_input("comp_in", (4,), ElementType.INT32)
    comp_out = builder.add_output("comp_out", (4,), ElementType.BOOL)
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [comp_in],
        [comp_out],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm", decomp.index, {"epsilon": 1e-6}
        ),
    )

    opts = CompilerOptions(activation_layout=options_lib.LayoutPolicy.NCHW)
    model = builder.build()
    patterns.pattern_pass(model, opts, STRUCTURAL_REGISTRY)
    model.validate()
    once = test_util.fingerprint(model)
    patterns.pattern_pass(model, opts, STRUCTURAL_REGISTRY)
    self.assertEqual(test_util.fingerprint(model), once)
    self.assertEqual(
        test_util.op_names(model.subgraph(1)), ["NOT_EQUAL", "LOGICAL_NOT"]
    )

  # ---------------------------------------------------------------------- P10

  def _add_rel_shift_source(
      self,
      builder: ModelBuilder,
      shape: tuple[int, ...],
      source: str,
      element_type: ir.ElementType,
      suffix: str = "",
  ) -> int:
    """Adds the `shape` tensor that feeds a P10 chain; returns its index."""
    # `source` is `input`, `[scaled_|inf_shifted_|fp16_overflow_shifted_|
    # masked_]batch_matmul` (graph inputs `a{suffix}`, `b{suffix}`; times 0.5,
    # plus -inf, plus -1e9 or plus graph input `mask`) or a `fully_connected`
    # source (see `_add_rel_shift_fc`).
    if source == "input":
      return builder.add_input("x", shape, element_type)
    dtype = np.float16 if element_type == ElementType.FLOAT16 else np.float32
    a_shape = (*shape[:-1], _REL_SHIFT_INNER)
    a = builder.add_input(f"a{suffix}", a_shape, element_type)
    logits = builder.add_tensor(f"logits{suffix}", shape, element_type)
    if source.endswith("fully_connected"):
      return self._add_rel_shift_fc(builder, a, logits, shape[-1], source)
    b_shape = (*shape[:-2], _REL_SHIFT_INNER, shape[-1])
    b = builder.add_input(f"b{suffix}", b_shape, element_type)
    bmm_opts = schema_fb.BatchMatMulOptionsT()
    builder.add_operator("BATCH_MATMUL", [a, b], [logits], bmm_opts)
    if source == "batch_matmul":
      return logits
    out = builder.add_tensor("source", shape, element_type)
    if source == "masked_batch_matmul":
      other = builder.add_input("mask", shape, element_type)
    else:
      value = {"scaled": 0.5, "inf_shifted": -np.inf}.get(source[:-13], -1e9)
      other = builder.add_constant("c", np.array(value, dtype))
    code = "MUL" if source.startswith("scaled") else "ADD"
    builder.add_operator(code, [logits, other], [out])
    return out

  def _add_rel_shift_fc(
      self, builder: ModelBuilder, a: int, logits: int, width: int, source: str
  ) -> int:
    """Float32 `FULLY_CONNECTED` of `a`, maybe with a -inf bias or -1e9 weight."""
    weights = np.ones((width, _REL_SHIFT_INNER), np.float32)
    bias = np.zeros(width, np.float32)
    bias[-1] = -np.inf if source.startswith("inf_bias") else 0
    weights[-1, 0] = -1e9 if source.startswith("fp16") else 1
    opts = schema_fb.FullyConnectedOptionsT()
    opts.keepNumDims = True
    w, b = builder.add_constant("w", weights), builder.add_constant("b", bias)
    builder.add_operator("FULLY_CONNECTED", [a, w, b], [logits], opts)
    return logits

  def _add_rel_shift_chain(
      self,
      builder: ModelBuilder,
      x: int,
      dims: tuple[int, ...],
      layout: tuple[int, int, int, int],
      element_type: ir.ElementType,
      *,
      suffix: str = "",
      pad_value: float | None = None,
      minus_one_size: bool = False,
  ) -> None:
    """Adds `[PAD|PADV2] -> RESHAPE -> SLICE -> RESHAPE` from `x` to `y`."""
    *batch, q_len, r_len = dims
    pad_left, pad_right, begin, k_len = layout
    r_pad = pad_left + r_len + pad_right
    pads = np.zeros((len(dims), 2), np.int32)
    pads[-1] = (pad_left, pad_right)
    pad_inputs = [x, builder.add_constant(f"pads{suffix}", pads)]
    if pad_value is not None:
      dtype = np.float16 if element_type == ElementType.FLOAT16 else np.float32
      pad_inputs.append(builder.add_constant("pv", np.array(pad_value, dtype)))
    padded_shape = (*batch, q_len, r_pad)
    padded = builder.add_tensor(f"padded{suffix}", padded_shape, element_type)
    pad_op = "PAD" if pad_value is None else "PADV2"
    builder.add_operator(pad_op, pad_inputs, [padded])
    flat_shape = (*batch, q_len * r_pad)
    flat = builder.add_tensor(f"r_flat{suffix}", flat_shape, element_type)
    _add_reshape(builder, padded, flat, flat_shape)
    out_shape = (*batch, q_len * k_len)
    s_out = builder.add_tensor(f"s_out{suffix}", out_shape, element_type)
    begins = np.array([0] * len(batch) + [begin], np.int32)
    sizes = np.array((*batch, -1) if minus_one_size else out_shape, np.int32)
    slice_inputs = [flat, builder.add_constant(f"b{suffix}", begins)]
    slice_inputs.append(builder.add_constant(f"s{suffix}", sizes))
    builder.add_operator("SLICE", slice_inputs, [s_out])
    y_shape = (*batch, q_len, k_len)
    y = builder.add_output(f"y{suffix}", y_shape, element_type)
    _add_reshape(builder, s_out, y, y_shape)

  def _build_rel_shift(
      self,
      *,
      peel_transposes: bool = True,
      layout: tuple[int, int, int, int] = _REL_SHIFT_LAYOUTS["right_pad"],
      source: str = "batch_matmul",
      element_type: ir.ElementType = ElementType.FLOAT32,
      dims: tuple[int, ...] = _REL_SHIFT_DIMS,
      **chain_kwargs,
  ) -> ModelBuilder:
    """Builds one P10 chain on `dims`, optionally behind a transpose split."""
    builder = ModelBuilder()
    if not peel_transposes:
      x = self._add_rel_shift_source(builder, dims, source, element_type)
    else:
      b0, mid, q_len, r_len = dims
      x0 = self._add_rel_shift_source(
          builder, (b0, mid * q_len, r_len), source, element_type
      )
      t1 = builder.add_tensor("t1", (b0, r_len, mid * q_len), element_type)
      p1 = builder.add_constant("p1", np.array([0, 2, 1], np.int32))
      builder.add_operator("TRANSPOSE", [x0, p1], [t1])
      split = (b0, r_len, mid, q_len)
      r_split = builder.add_tensor("r_split", split, element_type)
      _add_reshape(builder, t1, r_split, split)
      x = builder.add_tensor("x4", dims, element_type)
      p2 = builder.add_constant("p2", np.array([0, 2, 3, 1], np.int32))
      builder.add_operator("TRANSPOSE", [r_split, p2], [x])
    self._add_rel_shift_chain(
        builder, x, dims, layout, element_type, **chain_kwargs
    )
    return builder

  def _rel_shift_inputs(
      self, shape: tuple[int, ...], dtype=np.float32, seed=7, suffix=""
  ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Returns matmul inputs `a`, `b` and their float32 product."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((*shape[:-1], _REL_SHIFT_INNER)).astype(dtype)
    b_shape = (*shape[:-2], _REL_SHIFT_INNER, shape[-1])
    b = rng.standard_normal(b_shape).astype(dtype)
    logits = np.matmul(a.astype(np.float32), b.astype(np.float32))
    return {f"a{suffix}": a, f"b{suffix}": b}, logits

  @parameterized.product(
      peel_transposes=[False, True],
      layout=list(_REL_SHIFT_LAYOUTS),
      pad_value=[None, 0.0],
      precision=[options_lib.Precision.PRESERVE, options_lib.Precision.FP16],
  )
  def test_p10_rel_shift_rewrites_and_matches_reference(
      self, peel_transposes, layout, pad_value, precision
  ):
    builder = self._build_rel_shift(
        peel_transposes=peel_transposes,
        layout=_REL_SHIFT_LAYOUTS[layout],
        pad_value=pad_value,
    )
    opts = CompilerOptions(precision=precision)
    struct_model = builder.build()
    patterns.pattern_pass(struct_model, opts, STRUCTURAL_REGISTRY)
    struct_model.validate()
    self.assertEqual(
        test_util.op_names(struct_model.subgraph(0)),
        ["BATCH_MATMUL", "RESHAPE", "FULLY_CONNECTED", "RESHAPE"],
    )
    b0, mid, q_len, r_len = _REL_SHIFT_DIMS
    shape = (b0, mid * q_len, r_len) if peel_transposes else _REL_SHIFT_DIMS
    inputs, logits = self._rel_shift_inputs(shape)
    ref = _rel_shift_reference(
        logits.reshape(_REL_SHIFT_DIMS), _REL_SHIFT_LAYOUTS[layout]
    )
    _, out = self._compile_and_run(builder, inputs, options=opts)
    tol = 2e-2 if precision == options_lib.Precision.FP16 else 1e-5
    np.testing.assert_allclose(out["y"], ref, rtol=tol, atol=tol)

  def test_p10_rel_shift_float16_model(self):
    layout = _REL_SHIFT_LAYOUTS["both_pads_row_crossing_begin"]
    builder = self._build_rel_shift(
        peel_transposes=False,
        layout=layout,
        element_type=ElementType.FLOAT16,
        pad_value=0.0,
    )
    inputs, logits = self._rel_shift_inputs(_REL_SHIFT_DIMS, np.float16)
    model, out = self._compile_and_run(builder, inputs)
    (fc,) = test_util.ops_of(model.subgraph(0), OpCode.FULLY_CONNECTED)
    self.assertEqual(fc.inputs[1].element_type, ElementType.FLOAT16)
    ref = _rel_shift_reference(logits, layout)
    np.testing.assert_allclose(out["y"], ref, rtol=2e-2, atol=2e-2)

  @parameterized.product(
      layouts=[
          ("left_pad", "left_pad"),
          ("both_pads_row_crossing_begin", "both_pads_row_crossing_begin"),
          ("left_pad", "right_pad"),
      ],
      precision=[options_lib.Precision.PRESERVE, options_lib.Precision.FP16],
  )
  def test_p10_identical_chains_share_one_weight(self, layouts, precision):
    builder, inputs, expected = ModelBuilder(), {}, {}
    dims, f32 = _REL_SHIFT_DIMS, ElementType.FLOAT32
    for i, layout in enumerate(_REL_SHIFT_LAYOUTS[name] for name in layouts):
      x = self._add_rel_shift_source(builder, dims, "batch_matmul", f32, str(i))
      self._add_rel_shift_chain(builder, x, dims, layout, f32, suffix=str(i))
      chain_inputs, logits = self._rel_shift_inputs(dims, seed=i, suffix=str(i))
      inputs.update(chain_inputs)
      expected[f"y{i}"] = _rel_shift_reference(logits, layout)
    opts = CompilerOptions(precision=precision)
    model, out = self._compile_and_run(builder, inputs, options=opts)
    fcs = test_util.ops_of(model.subgraph(0), OpCode.FULLY_CONNECTED)
    self.assertLen(fcs, 2)
    weights = {fc.inputs[1] for fc in fcs}
    self.assertLen(weights, 1 if layouts[0] == layouts[1] else 2)
    tol = 2e-2 if precision == options_lib.Precision.FP16 else 1e-5
    for name, ref in expected.items():
      np.testing.assert_allclose(out[name], ref, rtol=tol, atol=tol)

  @parameterized.parameters(
      ("scaled_batch_matmul", ["BATCH_MATMUL", "MUL"]),
      ("fully_connected", ["FULLY_CONNECTED"]),
  )
  def test_p10_accepts_matmul_sources(self, source, source_ops):
    model = self._build_rel_shift(source=source).build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    self.assertEqual(
        test_util.op_names(model.subgraph(0)),
        [*source_ops, "RESHAPE", "FULLY_CONNECTED", "RESHAPE"],
    )

  @parameterized.product(
      source=[
          "input",
          "masked_batch_matmul",
          "inf_shifted_batch_matmul",
          "fp16_overflow_shifted_batch_matmul",
          "inf_bias_fully_connected",
          "fp16_overflow_weights_fully_connected",
      ],
      peel_transposes=[False, True],
  )
  def test_p10_skips_chains_not_fed_by_matmul_logits(
      self, source, peel_transposes
  ):
    model = self._build_rel_shift(
        source=source, peel_transposes=peel_transposes
    ).build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    names = test_util.op_names(model.subgraph(0))
    self.assertIn("PAD", names)
    self.assertEqual(
        names.count("FULLY_CONNECTED"), int(source.endswith("fully_connected"))
    )

  @parameterized.parameters((ElementType.FLOAT64, 8), (ElementType.BFLOAT16, 2))
  def test_p10_skips_unreadable_float_constant_scale(
      self, element_type, itemsize
  ):
    model = self._build_rel_shift(
        source="scaled_batch_matmul", peel_transposes=False
    ).build()
    subgraph = model.subgraph(0)
    (mul,) = test_util.ops_of(subgraph, OpCode.MUL)
    scale = subgraph.add_tensor(
        shape=(), element_type=element_type, weights=bytes(itemsize)
    )
    mul.set_input(1, scale)
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    self.assertIn("PAD", test_util.op_names(subgraph))

  def test_p10_non_finite_input_keeps_other_slabs_exact(self):
    layout = _REL_SHIFT_LAYOUTS["left_pad"]
    builder = self._build_rel_shift(peel_transposes=False, layout=layout)
    inputs, logits = self._rel_shift_inputs(_REL_SHIFT_DIMS, seed=19)
    _, finite_out = self._compile_and_run(builder, inputs)
    ref = _rel_shift_reference(logits, layout)
    np.testing.assert_allclose(finite_out["y"], ref, rtol=1e-5, atol=1e-5)
    # An `inf` in `a` makes logits slab (0, 1) non-finite, so that slab of `y`
    # may become NaN (0.0 * inf); every other slab must not change.
    inputs["a"][0, 1, 0, 0] = np.inf
    _, inf_out = self._compile_and_run(builder, inputs)
    np.testing.assert_array_equal(inf_out["y"][0, 0], finite_out["y"][0, 0])
    np.testing.assert_array_equal(inf_out["y"][1], finite_out["y"][1])

  def test_p10_skips_nonzero_padv2_or_unregistered_fc(self):
    nonzero = self._build_rel_shift(pad_value=1.0).build()
    patterns.pattern_pass(nonzero, CompilerOptions(), STRUCTURAL_REGISTRY)
    self.assertIn("PADV2", test_util.op_names(nonzero.subgraph(0)))
    no_fc = dict(STRUCTURAL_REGISTRY)
    del no_fc["FULLY_CONNECTED"]
    unregistered = self._build_rel_shift().build()
    patterns.pattern_pass(unregistered, CompilerOptions(), no_fc)
    self.assertIn("PAD", test_util.op_names(unregistered.subgraph(0)))

  @parameterized.named_parameters(
      # Q * R = Q * K = 1089: over both column caps.
      ("over_both_caps", 33, 33, 33, 33, False),
      # R = 2L - 1, K = L: L = 23 has Q * K = 529 but Q * R = 1035.
      ("over_input_cap_only", 23, 45, 23, 23, False),
      # Q * R = 1024 but slicing all padded columns gives Q * K = 1056.
      ("over_output_cap_only", 32, 32, 33, 0, False),
      ("under_input_cap", 22, 43, 22, 22, True),
      ("at_both_caps", 32, 32, 32, 32, True),
  )
  def test_p10_column_caps_and_minus_one_size(
      self, q_len, r_len, k_len, begin, expect_rewrite
  ):
    model = self._build_rel_shift(
        peel_transposes=False,
        dims=(1, q_len, r_len),
        layout=(1, 0, begin, k_len),
        minus_one_size=k_len == r_len,  # The SLICE reaches the end.
    ).build()
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    names = test_util.op_names(model.subgraph(0))
    self.assertEqual("FULLY_CONNECTED" in names, expect_rewrite)
    self.assertEqual("PAD" in names, not expect_rewrite)

  @parameterized.parameters(
      ("padded", False), ("r_flat", False), ("s_out", False), ("r_split", True)
  )
  def test_p10_skips_multi_use_intermediates(self, name, rewritten):
    model = self._build_rel_shift().build()
    subgraph = model.subgraph(0)
    tensor = test_util.tensor_by_name(subgraph, name)
    self.assertIsNotNone(tensor.shape)
    extra = subgraph.add_tensor(
        shape=tensor.shape, element_type=tensor.element_type, name="extra"
    )
    subgraph.add_op(OpCode.RELU, [tensor], [extra])
    subgraph.set_outputs([*subgraph.outputs, extra])
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    names = test_util.op_names(subgraph)
    self.assertEqual("FULLY_CONNECTED" in names, rewritten)
    # A shared transpose split is not peeled: the rewrite reads its output.
    self.assertEqual(names.count("TRANSPOSE"), 2)

  @parameterized.parameters("s_out", "y")
  def test_p10_skips_quantized_chain_tensors(self, name):
    model = self._build_rel_shift().build()
    subgraph = model.subgraph(0)
    test_util.tensor_by_name(subgraph, name).set_quantization(
        ir.PerTensorQuantization(0.5, 0)
    )
    patterns.pattern_pass(model, CompilerOptions(), STRUCTURAL_REGISTRY)
    self.assertIn("PAD", test_util.op_names(subgraph))


if __name__ == "__main__":
  googletest.main()
