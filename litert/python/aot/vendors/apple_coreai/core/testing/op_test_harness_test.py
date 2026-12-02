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

"""Tests for op_test_harness, using a test-local ADD registry."""

from collections.abc import Sequence
import pathlib
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
Precision = options_lib.Precision
Tolerance = op_test_harness.Tolerance


def _translate_add(
    ctx: lowering.LoweringContext, op: ir.Op
) -> coreai_adapter.Value:
  ctx.warn_once("ADD", "test", "ADD lowered by the test registry")
  return ca.broadcasting_add(ctx.operand(op, 0), ctx.operand(op, 1))


_REGISTRY = registry.build_registry({
    "ADD": registry.OpRegistration(
        _translate_add, layout_class=registry.LayoutClass.AGNOSTIC
    ),
})


def _add_model(
    shape: Sequence[int] = (2, 3),
    *,
    named: bool = True,
    element_type: ElementType = ElementType.FLOAT32,
    output_shape: Sequence[int] | None = None,
    signature_key: str | None = None,
) -> bytes:
  builder = tflite_model_builder.ModelBuilder()
  a = builder.add_input("a" if named else "", shape, element_type)
  b = builder.add_input("b", shape, element_type)
  y = builder.add_output(
      "y", shape if output_shape is None else output_shape, element_type
  )
  builder.add_operator("ADD", [a, b], [y], schema_fb.AddOptionsT())
  return builder.to_bytes(signature_key=signature_key)


class OpTestHarnessTest(op_test_harness.OpTestCase, parameterized.TestCase):

  def test_compile_and_run_with_named_inputs(self):
    compiled = self.compile_model(_add_model(), _REGISTRY)
    self.assertEqual(compiled.graph_name, "main")
    self.assertEqual(compiled.input_names, ("a", "b"))
    self.assertEqual(compiled.output_names, ("y",))
    self.assertEqual(
        compiled.input_specs,
        (
            op_test_harness.PortSpec("a", (2, 3), ca.float32),
            op_test_harness.PortSpec("b", (2, 3), ca.float32),
        ),
    )
    self.assertEqual(
        compiled.output_specs,
        (op_test_harness.PortSpec("y", (2, 3), ca.float32),),
    )
    self.assertEqual(compiled.lowered.num_ops, 1)
    self.assertEqual(compiled.warnings, ("ADD lowered by the test registry",))
    self.assertIn("@main", compiled.module_text)
    self.assertTrue(compiled.asset_path.is_dir())
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.full((2, 3), 0.5, dtype=np.float32)
    outputs = op_test_harness.run_graph(compiled, {"a": a, "b": b})
    self.assert_outputs_close(outputs, {"y": a + b})
    positional = op_test_harness.run_graph(compiled, [a, b])
    np.testing.assert_array_equal(positional["y"], outputs["y"])

  def test_compile_and_run_shortcut(self):
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float16)
    b = np.array([[0.25, 0.5, 0.75], [1.0, 1.25, 1.5]], dtype=np.float16)
    outputs = self.compile_and_run(
        _add_model(element_type=ElementType.FLOAT16), _REGISTRY, [a, b]
    )
    self.assertEqual(outputs["y"].dtype, np.dtype(np.float16))
    self.assert_outputs_close(outputs, {"y": a + b})

  def test_accepts_loaded_ir_models(self):
    model = ir.Model.load_from_bytes(_add_model(element_type=ElementType.INT32))
    a = np.array([[1, 2, 3], [4, 5, 6]], np.int32)
    outputs = self.compile_and_run(model, _REGISTRY, [a, a])
    self.assert_outputs_close(outputs, {"y": a + a})

  def test_shape_inference_runs_before_lowering(self):
    # The output is declared with a dynamic dimension; shape inference
    # resolves it from the static inputs before the ports are fixed.
    compiled = self.compile_model(_add_model(output_shape=(-1, 3)), _REGISTRY)
    self.assertEqual(compiled.output_specs[0].shape, (2, 3))
    self.assert_lowering_fails(
        _add_model(output_shape=(-1, 3)),
        _REGISTRY,
        ValueError,
        r"Output 'y'.*dynamic shape \(-1, 3\)",
        infer_shapes=False,
    )

  def test_transforms_run_in_order_after_shape_inference(self):
    calls = []

    def record(name: str) -> op_test_harness.Transform:
      def transform(
          model: ir.Model,
          options: CompilerOptions,
          op_registry: registry.OpRegistry,
      ) -> None:
        self.assertIs(op_registry, _REGISTRY)
        self.assertIs(options.precision, Precision.FP16)
        self.assertEqual(model.subgraph(0).outputs[0].shape, (2, 3))
        calls.append(name)

      return transform

    def rename_output(
        model: ir.Model,
        options: CompilerOptions,
        op_registry: registry.OpRegistry,
    ) -> None:
      del options, op_registry
      model.subgraph(0).outputs[0].set_name("renamed")

    compiled = self.compile_model(
        _add_model(output_shape=(-1, 3)),
        _REGISTRY,
        options=CompilerOptions(precision=Precision.FP16),
        transforms=[record("first"), record("second"), rename_output],
    )
    self.assertEqual(calls, ["first", "second"])
    self.assertEqual(compiled.output_names, ("renamed",))

  def test_explicit_port_names_override_tensor_names(self):
    compiled = self.compile_model(
        _add_model(named=False),
        _REGISTRY,
        input_names=["lhs", "rhs"],
        output_names=["sum"],
        graph_name="add",
    )
    self.assertEqual(compiled.input_names, ("lhs", "rhs"))
    self.assertEqual(compiled.output_names, ("sum",))
    a = np.ones((2, 3), np.float32)
    outputs = op_test_harness.run_graph(compiled, {"lhs": a, "rhs": a})
    self.assert_outputs_close(outputs, {"sum": a + a})

  def test_unnamed_port_requires_explicit_names(self):
    with self.assertRaisesRegex(ValueError, "input 0 .* is unnamed"):
      self.compile_model(_add_model(named=False), _REGISTRY)

  def test_lowers_the_requested_subgraph(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2,))
    builder.add_operator(
        "ADD", [x, x], [builder.add_output("y", (2,))], schema_fb.AddOptionsT()
    )
    other = builder.add_subgraph("other")
    a = other.add_input("a", (3,))
    b = other.add_input("b", (3,))
    other.add_operator(
        "ADD", [a, b], [other.add_output("s", (3,))], schema_fb.AddOptionsT()
    )
    compiled = self.compile_model(
        builder.to_bytes(), _REGISTRY, subgraph_index=other.index
    )
    self.assertEqual(compiled.input_names, ("a", "b"))
    self.assertEqual(compiled.output_names, ("s",))

  def test_rejects_other_model_types(self):
    not_a_model: Any = 42
    with self.assertRaisesRegex(TypeError, "bytes, a path or an ir.Model"):
      op_test_harness.load_model(not_a_model)

  def test_run_graph_validates_inputs(self):
    compiled = self.compile_model(_add_model(), _REGISTRY)
    a = np.zeros((2, 3), np.float32)
    with self.assertRaisesRegex(ValueError, r"expects inputs \['a', 'b'\]"):
      op_test_harness.run_graph(compiled, {"a": a, "c": a})
    with self.assertRaisesRegex(ValueError, "has 2 inputs, got 1"):
      op_test_harness.run_graph(compiled, [a])
    with self.assertRaisesRegex(ValueError, "Input 'b' must be a float32"):
      op_test_harness.run_graph(compiled, {"a": a, "b": a.astype(np.int32)})
    with self.assertRaisesRegex(ValueError, r"shape \(2, 3\)"):
      op_test_harness.run_graph(compiled, {"a": a, "b": a.reshape(3, 2)})

  def test_assert_lowering_fails(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2,))
    y = builder.add_output("y", (2,))
    builder.add_operator("ABS", [x], [y])
    error = self.assert_lowering_fails(
        builder.to_bytes(),
        _REGISTRY,
        lowering.UnsupportedOpError,
        r"Operator 0 \(ABS\)",
    )
    self.assertEqual(error.operator, "ABS")

  @parameterized.named_parameters(
      (
          "f32_preserve",
          Precision.PRESERVE,
          np.float32,
          op_test_harness.FLOAT32_TOLERANCE,
      ),
      (
          "f32_fp16",
          Precision.FP16,
          np.float32,
          op_test_harness.FLOAT16_TOLERANCE,
      ),
      (
          "f16_preserve",
          Precision.PRESERVE,
          np.float16,
          op_test_harness.FLOAT16_TOLERANCE,
      ),
      ("int8", Precision.FP16, np.int8, op_test_harness.EXACT),
      ("bool", Precision.PRESERVE, np.bool_, op_test_harness.EXACT),
  )
  def test_tolerance_for(self, precision, dtype, expected):
    options = CompilerOptions(precision=precision)
    self.assertEqual(op_test_harness.tolerance_for(options, dtype), expected)

  def test_assert_arrays_close(self):
    close = op_test_harness.assert_arrays_close
    close(
        np.array([1.0, 2.0], np.float32),
        [1.0, 2.0 + 1e-7],
        op_test_harness.FLOAT32_TOLERANCE,
    )
    close(
        np.array([1, 2], np.int32),
        np.array([1, 2], np.int64),
        op_test_harness.EXACT,
    )
    close(np.array([True, False]), [True, False], op_test_harness.EXACT)
    close(
        np.array([1, 2], np.int32), [2, 1], op_test_harness.QUANTIZED_TOLERANCE
    )
    with self.assertRaisesRegex(AssertionError, "Mismatched elements"):
      close(
          np.array([1, 2], np.int32),
          [3, 2],
          op_test_harness.QUANTIZED_TOLERANCE,
      )
    with self.assertRaisesRegex(AssertionError, r"shape \(2,\) differs"):
      close(np.zeros(2, np.float32), np.zeros(3), op_test_harness.EXACT)
    with self.assertRaisesRegex(AssertionError, "dtype float32 differs"):
      close(
          np.zeros(2, np.float32), np.zeros(2, np.int32), op_test_harness.EXACT
      )
    with self.assertRaisesRegex(AssertionError, "Mismatched elements"):
      close(np.array([1, 2], np.int32), [1, 3], op_test_harness.EXACT)
    with self.assertRaisesRegex(AssertionError, "Mismatched elements"):
      close(
          np.array([1.0], np.float32), [1.1], op_test_harness.FLOAT32_TOLERANCE
      )

  def test_assert_outputs_close_checks_names_and_tolerance(self):
    outputs = {"y": np.array([1.0, 2.0], np.float32)}
    self.assert_outputs_close(outputs, {"y": [1.0, 2.0]})
    self.assert_outputs_close(
        outputs, {"y": [1.0, 2.5]}, tolerance=Tolerance(rtol=0.0, atol=0.5)
    )
    with self.assertRaises(AssertionError):
      self.assert_outputs_close(outputs, {"z": [1.0, 2.0]})
    with self.assertRaises(AssertionError):
      self.assert_outputs_close(outputs, {"y": [1.0, 2.5]})


class DispatchPathTest(op_test_harness.OpTestCase):

  def test_compile_dispatch_model_end_to_end(self):
    dispatch = self.compile_dispatch_model(
        _add_model(signature_key="serving_default"), _REGISTRY
    )
    self.assertEqual(dict(dispatch.function_names), {0: "serving_default"})
    assert dispatch.report is not None
    self.assertEqual(dispatch.report.function_names, ("serving_default",))
    self.assertEqual(dispatch.functions, dispatch.report.functions)
    self.assertEqual(
        dispatch.bytecode,
        dispatch.model_bytes[
            dispatch.bytecode_offset : dispatch.bytecode_offset
            + len(dispatch.bytecode)
        ],
    )
    self.assertTrue((dispatch.aimodel_path / "metadata.json").is_file())
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    outputs = op_test_harness.run_dispatch_model(
        dispatch, {"serving_default": {"a": a, "b": a}}
    )
    self.assert_outputs_close(outputs["serving_default"], {"y": a + a})

  def test_run_dispatch_model_validates_calls(self):
    dispatch = self.compile_dispatch_model(_add_model(), _REGISTRY)
    a = np.zeros((2, 3), np.float32)
    with self.assertRaisesRegex(ValueError, "no function 'other'"):
      op_test_harness.run_dispatch_model(dispatch, {"other": {"a": a}})
    with self.assertRaisesRegex(ValueError, r"expects inputs \['a', 'b'\]"):
      op_test_harness.run_dispatch_model(dispatch, {"main": {"a": a}})
    with self.assertRaisesRegex(
        ValueError, "Input 'b' of 'main' must be a float32"
    ):
      op_test_harness.run_dispatch_model(
          dispatch, {"main": {"a": a, "b": a.astype(np.int32)}}
      )
    with self.assertRaisesRegex(ValueError, r"shape \(2, 3\)"):
      op_test_harness.run_dispatch_model(
          dispatch, {"main": {"a": a, "b": a.reshape(3, 2)}}
      )

  def test_extract_requires_a_dispatch_model(self):
    destination = pathlib.Path(self.create_tempdir().full_path) / "x.aimodel"
    with self.assertRaisesRegex(ValueError, "no dispatch op"):
      op_test_harness.extract_dispatch_model(_add_model(), destination)
    self.assertFalse(destination.exists())


if __name__ == "__main__":
  googletest.main()
