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

"""Compile-and-run tests for ops.reduce."""

import re
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.ops import quant
from litert.python.aot.vendors.apple_coreai.core.ops import reduce
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
ModelBuilder = tflite_model_builder.ModelBuilder
TensorType = schema_fb.TensorType
quantization = tflite_model_builder.quantization

_REGISTRY = registry.build_registry(reduce.REGISTRATIONS, quant.REGISTRATIONS)


def _reducer_options(keep_dims: bool) -> schema_fb.ReducerOptionsT:
  options = schema_fb.ReducerOptionsT()
  options.keepDims = keep_dims
  return options


def _reduced_shape(
    shape: tuple[int, ...], axes: list[int], keep_dims: bool
) -> tuple[int, ...]:
  normalized = {axis % len(shape) for axis in axes}
  return tuple(
      1 if position in normalized else size
      for position, size in enumerate(shape)
      if keep_dims or position not in normalized
  )


def _reduction_model(
    name: str,
    shape: tuple[int, ...],
    axes: list[int],
    keep_dims: bool,
    *,
    element_type: ElementType = ElementType.FLOAT32,
    axes_dtype: Any = np.int32,
) -> bytes:
  builder = ModelBuilder()
  x = builder.add_input("x", shape, element_type)
  axes_index = builder.add_constant("axes", np.array(axes, dtype=axes_dtype))
  y = builder.add_output(
      "y", _reduced_shape(shape, axes, keep_dims), element_type
  )
  builder.add_operator(name, [x, axes_index], [y], _reducer_options(keep_dims))
  return builder.to_bytes()


def _arg_max_model(
    shape: tuple[int, ...],
    axis: int,
    output_type: ElementType,
    input_type: ElementType,
    option_type: int | None,
    *,
    axis_dtype: Any = np.int32,
) -> bytes:
  builder = ModelBuilder()
  x = builder.add_input("x", shape, input_type)
  axis_index = builder.add_constant("axis", np.array([axis], dtype=axis_dtype))
  y = builder.add_output("y", _reduced_shape(shape, [axis], False), output_type)
  options = schema_fb.ArgMaxOptionsT()
  if option_type is not None:
    options.outputType = option_type
  builder.add_operator("ARG_MAX", [x, axis_index], [y], options)
  return builder.to_bytes()


class ReduceTest(op_test_harness.OpTestCase, parameterized.TestCase):

  @parameterized.named_parameters(
      ("sum_keep", "SUM", np.sum, [1], True, ElementType.FLOAT32),
      ("sum_squeeze", "SUM", np.sum, [0, 2], False, ElementType.FLOAT32),
      (
          "sum_negative_axis_f16",
          "SUM",
          np.sum,
          [-1],
          False,
          ElementType.FLOAT16,
      ),
      (
          "sum_duplicate_axes",
          "SUM",
          np.sum,
          [1, -2],
          False,
          ElementType.FLOAT32,
      ),
      ("mean_keep", "MEAN", np.mean, [1, 2], True, ElementType.FLOAT32),
      ("mean_squeeze_f16", "MEAN", np.mean, [1], False, ElementType.FLOAT16),
      (
          "mean_all_axes_to_scalar",
          "MEAN",
          np.mean,
          [0, 1, 2],
          False,
          ElementType.FLOAT32,
      ),
      (
          "reduce_max_keep",
          "REDUCE_MAX",
          np.max,
          [1, 2],
          True,
          ElementType.FLOAT32,
      ),
      (
          "reduce_max_squeeze_f16",
          "REDUCE_MAX",
          np.max,
          [-1],
          False,
          ElementType.FLOAT16,
      ),
      (
          "reduce_min_keep",
          "REDUCE_MIN",
          np.min,
          [1, 2],
          True,
          ElementType.FLOAT32,
      ),
      (
          "reduce_min_squeeze_f16",
          "REDUCE_MIN",
          np.min,
          [-1],
          False,
          ElementType.FLOAT16,
      ),
      (
          "reduce_prod_keep",
          "REDUCE_PROD",
          np.prod,
          [1],
          True,
          ElementType.FLOAT32,
      ),
      (
          "reduce_prod_squeeze_f16",
          "REDUCE_PROD",
          np.prod,
          [0, 2],
          False,
          ElementType.FLOAT16,
      ),
  )
  def test_float_reductions(self, name, fn, axes, keep_dims, element_type):
    dtype = element_type.numpy_dtype
    x = np.random.default_rng(3).uniform(-2.0, 2.0, (2, 3, 4)).astype(dtype)
    model = _reduction_model(
        name, (2, 3, 4), axes, keep_dims, element_type=element_type
    )
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    unique = tuple(sorted({axis % 3 for axis in axes}))
    expected = fn(x.astype(np.float64), axis=unique, keepdims=keep_dims)
    self.assertEqual(outputs["y"].dtype, dtype)
    self.assert_outputs_close(outputs, {"y": expected})

  @parameterized.named_parameters(
      ("sum_int32", "SUM", np.sum, ElementType.INT32, np.int32),
      ("sum_int64", "SUM", np.sum, ElementType.INT64, np.int64),
      ("reduce_max_int32", "REDUCE_MAX", np.max, ElementType.INT32, np.int32),
      ("reduce_max_int64", "REDUCE_MAX", np.max, ElementType.INT64, np.int64),
      ("reduce_min_int32", "REDUCE_MIN", np.min, ElementType.INT32, np.int32),
      ("reduce_min_int64", "REDUCE_MIN", np.min, ElementType.INT64, np.int64),
      (
          "reduce_prod_int32",
          "REDUCE_PROD",
          np.prod,
          ElementType.INT32,
          np.int32,
      ),
      (
          "reduce_prod_int64",
          "REDUCE_PROD",
          np.prod,
          ElementType.INT64,
          np.int64,
      ),
  )
  def test_integer_reductions(self, name, fn, element_type, dtype):
    x = (np.arange(24).reshape(2, 3, 4) - 10).astype(dtype)
    model = _reduction_model(
        name, (2, 3, 4), [2], False, element_type=element_type
    )
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, np.dtype(dtype))
    self.assert_outputs_close(outputs, {"y": fn(x, axis=2)})

  @parameterized.named_parameters(
      ("reduce_all_keep", "REDUCE_ALL", np.all, [1], True),
      ("reduce_all_squeeze", "REDUCE_ALL", np.all, [0, 2], False),
      ("reduce_all_negative_axis", "REDUCE_ALL", np.all, [-1], False),
      ("reduce_any_keep", "REDUCE_ANY", np.any, [1, 2], True),
      ("reduce_any_squeeze", "REDUCE_ANY", np.any, [-1], False),
      ("reduce_any_all_axes", "REDUCE_ANY", np.any, [0, 1, 2], False),
  )
  def test_boolean_reductions(self, name, fn, axes, keep_dims):
    x = np.array(
        [
            [
                [True, True, False, True],
                [True, True, True, True],
                [False, False, False, False],
            ],
            [
                [True, False, False, True],
                [True, True, True, True],
                [False, True, False, False],
            ],
        ],
        dtype=np.bool_,
    )
    model = _reduction_model(
        name, (2, 3, 4), axes, keep_dims, element_type=ElementType.BOOL
    )
    compiled = self.compile_model(model, _REGISTRY, infer_shapes=False)
    self.assertNotIn("coreai.all", compiled.module_text)
    self.assertNotIn("coreai.any", compiled.module_text)
    outputs = op_test_harness.run_graph(compiled, [x])
    unique = tuple(sorted({axis % 3 for axis in axes}))
    expected = fn(x, axis=unique, keepdims=keep_dims)
    self.assertEqual(outputs["y"].dtype, np.dtype(np.bool_))
    self.assert_outputs_close(outputs, {"y": expected})

  def test_int64_axes_are_rejected(self):
    # TFLite's reducers read their axes as INT32 only.
    model = _reduction_model("MEAN", (2, 3), [1], True, axes_dtype=np.int64)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"MEAN: axes tensor 1 \('axes'\) must be INT32, got INT64",
        infer_shapes=False,
    )

  def test_arg_max_int64_axis(self):
    x = np.random.default_rng(2).standard_normal((2, 5)).astype(np.float32)
    model = _arg_max_model(
        (2, 5),
        1,
        ElementType.INT32,
        ElementType.FLOAT32,
        TensorType.INT32,
        axis_dtype=np.int64,
    )
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": np.argmax(x, axis=1)})

  def test_mean_of_integers_is_rejected(self):
    model = _reduction_model(
        "MEAN", (2, 3), [1], False, element_type=ElementType.INT32
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        common.UnsupportedConfigurationError,
        "MEAN on INT32 tensors is not supported",
    )

  @parameterized.named_parameters(
      ("sum", "SUM"),
      ("reduce_max", "REDUCE_MAX"),
      ("reduce_min", "REDUCE_MIN"),
      ("reduce_prod", "REDUCE_PROD"),
  )
  def test_reduction_of_booleans_is_rejected(self, name):
    model = _reduction_model(
        name, (2, 3), [1], False, element_type=ElementType.BOOL
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        common.UnsupportedConfigurationError,
        f"{name} on BOOL tensors is not supported",
        infer_shapes=False,
    )

  @parameterized.named_parameters(
      ("reduce_all_f32", "REDUCE_ALL", ElementType.FLOAT32),
      ("reduce_all_int32", "REDUCE_ALL", ElementType.INT32),
      ("reduce_any_f32", "REDUCE_ANY", ElementType.FLOAT32),
      ("reduce_any_int32", "REDUCE_ANY", ElementType.INT32),
  )
  def test_boolean_reduction_rejects_non_booleans(self, name, element_type):
    model = _reduction_model(
        name, (2, 3), [1], False, element_type=element_type
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        common.UnsupportedConfigurationError,
        f"{name} on {element_type.name} tensors is not supported",
        infer_shapes=False,
    )

  def test_quantized_mean_through_explicit_conversions(self):
    codes = np.random.default_rng(4).integers(-128, 128, (2, 8), dtype=np.int8)
    builder = ModelBuilder()
    stored = builder.add_input(
        "x",
        (2, 8),
        ElementType.INT8,
        quantization_parameters=quantization(0.1, 3),
    )
    real = builder.add_tensor("real", (2, 8))
    builder.add_operator("DEQUANTIZE", [stored], [real])
    axes = builder.add_constant("axes", np.array([1], np.int32))
    mean = builder.add_tensor("mean", (2, 1))
    builder.add_operator("MEAN", [real, axes], [mean], _reducer_options(True))
    y = builder.add_output(
        "y",
        (2, 1),
        ElementType.INT8,
        quantization_parameters=quantization(0.05, -2),
    )
    builder.add_operator("QUANTIZE", [mean], [y])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [codes])
    real_mean = ((codes.astype(np.float64) - 3) * 0.1).mean(
        axis=1, keepdims=True
    )
    expected = np.clip(np.rint(real_mean / 0.05) - 2, -128, 127).astype(np.int8)
    self.assert_outputs_close(
        outputs, {"y": expected}, tolerance=op_test_harness.QUANTIZED_TOLERANCE
    )

  @parameterized.named_parameters(
      # Axes as the layout pass leaves them for NCHW data: spatial axes 2, 3
      # and the channel axis 1.
      ("spatial_squeeze", [2, 3], False),
      ("spatial_keep", [2, 3], True),
      ("channel_squeeze", [1], False),
  )
  def test_rank_four_reduction(self, axes, keep_dims):
    x = np.random.default_rng(5).uniform(-1, 1, (2, 5, 3, 4)).astype(np.float32)
    model = _reduction_model("MEAN", (2, 5, 3, 4), axes, keep_dims)
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    expected = x.astype(np.float64).mean(axis=tuple(axes), keepdims=keep_dims)
    self.assert_outputs_close(outputs, {"y": expected})

  def test_reduce_keeps_singleton_axes(self):
    # Pins the SDK behaviour the squeeze logic relies on: CoreAI reductions
    # keep reduced axes as singleton dimensions (despite the raw wrapper
    # docstrings claiming otherwise).
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("a", (2, 3, 4), ca.float32)]
      )
      with graph.block():
        (a,) = graph.arguments
        summed = ca.reduce_sum(a, np.array([1], np.int32))
        self.assertEqual(coreai_adapter.shape_of(summed), (2, 1, 4))
        indices = ca.argmax(a, np.array(2, np.int32))
        self.assertEqual(coreai_adapter.shape_of(indices), (2, 3, 1))
        self.assertEqual(coreai_adapter.dtype_of(indices), ca.uint32)
        graph.set_outputs({"out": summed})

  @parameterized.named_parameters(
      (
          "int32_last",
          ElementType.INT32,
          -1,
          ElementType.FLOAT32,
          TensorType.INT32,
      ),
      (
          "int64_first",
          ElementType.INT64,
          0,
          ElementType.FLOAT32,
          TensorType.INT64,
      ),
      (
          "int8_storage",
          ElementType.INT32,
          1,
          ElementType.INT8,
          TensorType.INT32,
      ),
      ("f16_option_unset", ElementType.INT32, 2, ElementType.FLOAT16, None),
  )
  def test_arg_max(self, output_type, axis, input_type, option_type):
    rng = np.random.default_rng(6)
    if input_type == ElementType.INT8:
      x = rng.integers(-128, 128, (3, 4, 5), dtype=np.int8)
    else:
      x = rng.standard_normal((3, 4, 5)).astype(input_type.numpy_dtype)
    model = _arg_max_model(
        (3, 4, 5), axis, output_type, input_type, option_type
    )
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    self.assertEqual(outputs["y"].dtype, output_type.numpy_dtype)
    self.assert_outputs_close(outputs, {"y": np.argmax(x, axis=axis)})

  def test_arg_max_ties_resolve_to_the_first_index(self):
    x = np.array([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]], np.float32)
    model = _arg_max_model(
        (2, 3), 1, ElementType.INT32, ElementType.FLOAT32, TensorType.INT32
    )
    outputs = self.compile_and_run(model, _REGISTRY, [x])
    self.assert_outputs_close(outputs, {"y": np.array([1, 0], np.int32)})

  def test_arg_max_rejects_mismatched_output_type(self):
    model = _arg_max_model(
        (2, 3), 1, ElementType.INT64, ElementType.FLOAT32, TensorType.INT32
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"ARG_MAX: ArgMaxOptions.output_type INT32 does not match the INT64"
        r" output tensor 2 \('y'\)",
        infer_shapes=False,
    )

  def test_arg_max_rejects_float_output(self):
    model = _arg_max_model(
        (2, 3), 1, ElementType.FLOAT32, ElementType.FLOAT32, None
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        r"ARG_MAX: output tensor 2 \('y'\) must be INT32 or INT64",
        infer_shapes=False,
    )

  def test_arg_max_rejects_booleans(self):
    model = _arg_max_model(
        (2, 3), 1, ElementType.INT32, ElementType.BOOL, TensorType.INT32
    )
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        common.UnsupportedConfigurationError,
        "ARG_MAX on BOOL tensors is not supported",
        infer_shapes=False,
    )

  def test_axes_must_be_constant(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (2, 3))
    axes = builder.add_input("axes", (1,), ElementType.INT32)
    y = builder.add_output("y", (2,))
    builder.add_operator("SUM", [x, axes], [y], _reducer_options(False))
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"\(SUM\) .* input 1 \(tensor 1 \('axes'\)\) must be a constant",
        infer_shapes=False,
    )

  def test_axis_out_of_range_is_rejected(self):
    model = _reduction_model("SUM", (2, 3), [2], False)
    self.assert_lowering_fails(
        model,
        _REGISTRY,
        ValueError,
        "SUM: axis 2 is out of range for rank 2",
        infer_shapes=False,
    )

  def test_topk_v2_float32_and_ties(self):
    x = np.array(
        [[1.0, 5.0, 3.0, 5.0, 2.0], [-2.0, 0.0, 4.0, 4.0, -1.0]],
        dtype=np.float32,
    )
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 5))
    k_t = builder.add_constant("k", np.array(3, dtype=np.int32))
    vals = builder.add_output("values", (2, 3))
    idxs = builder.add_output("indices", (2, 3), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected_vals = np.array(
        [[5.0, 5.0, 3.0], [4.0, 4.0, 0.0]], dtype=np.float32
    )
    expected_idxs = np.array([[1, 3, 2], [2, 3, 1]], dtype=np.int32)
    self.assert_outputs_close(
        outputs, {"values": expected_vals, "indices": expected_idxs}
    )

  def test_topk_v2_uses_stable_argsort(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 5))
    k_t = builder.add_constant("k", np.array(3, dtype=np.int32))
    vals = builder.add_output("values", (2, 3))
    idxs = builder.add_output("indices", (2, 3), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    compiled = self.compile_model(builder.to_bytes(), _REGISTRY)
    bool_constants = dict(
        re.findall(
            r"(%\w+)\s*=\s*coreai\.constant dense<(true|false)> : tensor<i1>",
            compiled.module_text,
        )
    )
    match = re.search(
        r"coreai\.argsort\s+%\w+,\s*%\w+,\s*(%\w+),\s*(%\w+)\s*:",
        compiled.module_text,
    )
    if match is None:
      self.fail(f"Expected coreai.argsort in:\n{compiled.module_text}")
    descending, stable = match.groups()
    self.assertEqual(
        bool_constants.get(descending), "true", compiled.module_text
    )
    self.assertEqual(bool_constants.get(stable), "true", compiled.module_text)

  def test_topk_v2_full_width_int64_indices_and_fp16(self):
    x = np.array([[1.5, -2.0, 4.0, 0.5], [3.0, 3.0, -1.0, 2.0]], np.float16)
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4), ElementType.FLOAT16)
    k_t = builder.add_constant("k", np.array(4, dtype=np.int32))
    vals = builder.add_output("values", (2, 4), ElementType.FLOAT16)
    idxs = builder.add_output("indices", (2, 4), ElementType.INT64)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected_vals = np.array(
        [[4.0, 1.5, 0.5, -2.0], [3.0, 3.0, 2.0, -1.0]], dtype=np.float16
    )
    expected_idxs = np.array([[2, 0, 3, 1], [0, 1, 3, 2]], dtype=np.int64)
    self.assert_outputs_close(
        outputs, {"values": expected_vals, "indices": expected_idxs}
    )

  def test_topk_v2_rank1(self):
    x = np.linspace(-5.0, 5.0, 64, dtype=np.float32)
    builder = ModelBuilder()
    x_t = builder.add_input("x", (64,))
    k_t = builder.add_constant("k", np.array(8, dtype=np.int32))
    vals = builder.add_output("values", (8,))
    idxs = builder.add_output("indices", (8,), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected_idxs = np.arange(63, 55, -1, dtype=np.int32)
    self.assert_outputs_close(
        outputs, {"values": x[expected_idxs], "indices": expected_idxs}
    )

  def test_topk_v2_int32_and_ties(self):
    x = np.array([[10, 50, 30, 50, 20], [-20, 0, 40, 40, -10]], dtype=np.int32)
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 5), ElementType.INT32)
    k_t = builder.add_constant("k", np.array(3, dtype=np.int32))
    vals = builder.add_output("values", (2, 3), ElementType.INT32)
    idxs = builder.add_output("indices", (2, 3), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected_vals = np.array([[50, 50, 30], [40, 40, 0]], dtype=np.int32)
    expected_idxs = np.array([[1, 3, 2], [2, 3, 1]], dtype=np.int32)
    self.assert_outputs_close(
        outputs, {"values": expected_vals, "indices": expected_idxs}
    )

  def test_topk_v2_rank3(self):
    x = np.random.default_rng(7).uniform(-5.0, 5.0, (2, 3, 5)).astype(
        np.float32
    )
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 3, 5))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 3, 2))
    idxs = builder.add_output("indices", (2, 3, 2), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected_idxs = np.argsort(-x, axis=-1, kind="stable")[..., :2].astype(
        np.int32
    )
    expected_vals = np.take_along_axis(x, expected_idxs, axis=-1)
    self.assert_outputs_close(
        outputs, {"values": expected_vals, "indices": expected_idxs}
    )

  def test_topk_v2_int16_k_and_indices(self):
    x = np.array(
        [[1.0, 5.0, 3.0, 5.0, 2.0], [-2.0, 0.0, 4.0, 4.0, -1.0]],
        dtype=np.float32,
    )
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 5))
    k_t = builder.add_constant("k", np.array(3, dtype=np.int16))
    vals = builder.add_output("values", (2, 3))
    idxs = builder.add_output("indices", (2, 3), ElementType.INT16)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    outputs = self.compile_and_run(builder.to_bytes(), _REGISTRY, [x])
    expected_vals = np.array(
        [[5.0, 5.0, 3.0], [4.0, 4.0, 0.0]], dtype=np.float32
    )
    expected_idxs = np.array([[1, 3, 2], [2, 3, 1]], dtype=np.int16)
    self.assertEqual(outputs["indices"].dtype, np.dtype(np.int16))
    self.assert_outputs_close(
        outputs, {"values": expected_vals, "indices": expected_idxs}
    )

  def test_topk_v2_rejects_int16_indices_overflow(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (1, 32768))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int16))
    vals = builder.add_output("values", (1, 2))
    idxs = builder.add_output("indices", (1, 2), ElementType.INT16)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        common.UnsupportedConfigurationError,
        "TOPK_V2: INT16 indices cannot represent last dimension 32768",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_wrong_output_count(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 2))
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TOPK_V2: expected 2 outputs \(values, indices\), got 1",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_mismatched_values_type(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4), ElementType.FLOAT32)
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 2), ElementType.FLOAT16)
    idxs = builder.add_output("indices", (2, 2), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "TOPK_V2: operands and results must share one element type",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_invalid_indices_type(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 2))
    idxs = builder.add_output("indices", (2, 2), ElementType.FLOAT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TOPK_V2: indices tensor 3 \('indices'\) must be INT16 or INT32 or"
        " INT64, got FLOAT32",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_invalid_k_type(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int8))
    vals = builder.add_output("values", (2, 2))
    idxs = builder.add_output("indices", (2, 2), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TOPK_V2: k tensor 1 \('k'\) must be INT16 or INT32 or INT64, got"
        " INT8",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_scalar_input(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", ())
    k_t = builder.add_constant("k", np.array(1, dtype=np.int32))
    vals = builder.add_output("values", ())
    idxs = builder.add_output("indices", (), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "TOPK_V2 needs an input of rank one or more",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_mismatched_values_shape(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 3))
    idxs = builder.add_output("indices", (2, 2), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TOPK_V2: values shape \[2, 3\] does not match expected shape"
        r" \[2, 2\]",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_mismatched_indices_shape(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 2))
    idxs = builder.add_output("indices", (2, 3), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        r"TOPK_V2: indices shape \[2, 3\] does not match expected shape"
        r" \[2, 2\]",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_booleans(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4), ElementType.BOOL)
    k_t = builder.add_constant("k", np.array(2, dtype=np.int32))
    vals = builder.add_output("values", (2, 2), ElementType.BOOL)
    idxs = builder.add_output("indices", (2, 2), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        common.UnsupportedConfigurationError,
        "TOPK_V2 on BOOL tensors is not supported",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_zero_k(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(0, dtype=np.int32))
    vals = builder.add_output("values", (2, 0))
    idxs = builder.add_output("indices", (2, 0), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "TOPK_V2: k=0 is out of range for last dimension 4",
        infer_shapes=False,
    )

  def test_topk_v2_rejects_out_of_range_k(self):
    builder = ModelBuilder()
    x_t = builder.add_input("x", (2, 4))
    k_t = builder.add_constant("k", np.array(5, dtype=np.int32))
    vals = builder.add_output("values", (2, 5))
    idxs = builder.add_output("indices", (2, 5), ElementType.INT32)
    builder.add_operator("TOPK_V2", [x_t, k_t], [vals, idxs])
    self.assert_lowering_fails(
        builder.build(),
        _REGISTRY,
        ValueError,
        "TOPK_V2: k=5 is out of range for last dimension 4",
        infer_shapes=False,
    )

  def test_registration_traits(self):
    self.assertEqual(
        set(reduce.REGISTRATIONS),
        {
            "SUM",
            "MEAN",
            "REDUCE_MAX",
            "REDUCE_MIN",
            "REDUCE_PROD",
            "REDUCE_ALL",
            "REDUCE_ANY",
            "ARG_MAX",
            "TOPK_V2",
        },
    )
    for name, registration in reduce.REGISTRATIONS.items():
      with self.subTest(name):
        expected_layout = (
            LayoutClass.OPAQUE if name == "TOPK_V2" else LayoutClass.AXIS
        )
        self.assertEqual(registration.layout_class, expected_layout)
        self.assertEqual(registration.parameter_inputs, (1,))
        self.assertEqual(registration.narrowable_inputs, ())
        expected_sensitive = (0,) if name in ("SUM", "MEAN") else ()
        self.assertEqual(
            registration.precision_sensitive_inputs, expected_sensitive
        )
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        self.assertFalse(registration.handles_fused_activation)
        self.assertFalse(registration.natively_quantized)


if __name__ == "__main__":
  googletest.main()
