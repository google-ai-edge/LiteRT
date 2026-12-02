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

import pathlib
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter

ca = coreai_adapter.ca

_HARD_SIGMOID_TEXT = (
    '#coreai.composite_declaration<"hard_sigmoid" = {input_names = ["input"],'
    ' op_attrs = {version = 1 : si64}, output_names = ["output"]}>'
)

_RICH_ATTRIBUTES = {
    "eps": 1e-06,
    "axes": -1,
    "flag": True,
    "mode": "fast",
    "shape": [1, 2],
    "nested": {"k": 0.5, "quoted key": 'a "b" \\ c'},
}
_RICH_TEXT = (
    '#coreai.composite_declaration<"rms_norm" = {input_names = ["input",'
    ' "scale"], op_attrs = {axes = -1 : si64, eps = 1.0e-06 : f32, flag ='
    ' true, mode = "fast", nested = {k = 0.5 : f32, "quoted key" = "a \\"b\\"'
    ' \\\\ c"}, shape = [1 : si64, 2 : si64], version = 3 : si64}, output_names'
    ' = ["output"]}>'
)


def _hard_sigmoid(arguments):
  (x,) = arguments
  dtype = coreai_adapter.dtype_of(x)
  numpy_dtype = np.float16 if dtype == ca.float16 else np.float32
  result = ca.broadcasting_add(x, coreai_adapter.constant(numpy_dtype(3.0)))
  result = ca.broadcasting_maximum(
      result, coreai_adapter.constant(numpy_dtype(0.0))
  )
  result = ca.broadcasting_minimum(
      result, coreai_adapter.constant(numpy_dtype(6.0))
  )
  return ca.broadcasting_divide(
      result, coreai_adapter.constant(numpy_dtype(6.0))
  )


class DeclarationTextTest(parameterized.TestCase):

  def test_golden_hard_sigmoid(self):
    self.assertEqual(
        composites.composite_declaration_text(
            "hard_sigmoid", ["input"], ["output"]
        ),
        _HARD_SIGMOID_TEXT,
    )

  def test_golden_rich_attributes(self):
    self.assertEqual(
        composites.composite_declaration_text(
            "rms_norm",
            ["input", "scale"],
            ["output"],
            _RICH_ATTRIBUTES,
            version=3,
        ),
        _RICH_TEXT,
    )

  def test_matching_version_attribute_is_accepted(self):
    text = composites.composite_declaration_text(
        "pixel_shuffle",
        ["input"],
        ["output"],
        {"upscale_factor": 2, "version": 1},
    )
    self.assertIn("upscale_factor = 2 : si64, version = 1 : si64", text)

  def test_conflicting_version_attribute(self):
    with self.assertRaisesRegex(ValueError, "version=2"):
      composites.composite_declaration_text(
          "pixel_shuffle", ["input"], ["output"], {"version": 2}
      )

  @parameterized.parameters(
      ("", ["input"], ["output"]),
      ("op", [], ["output"]),
      ("op", ["input"], [""]),
  )
  def test_requires_names(self, name, inputs, outputs):
    with self.assertRaises(ValueError):
      composites.composite_declaration_text(name, inputs, outputs)

  @parameterized.parameters(float("nan"), float("inf"), float("-inf"))
  def test_rejects_non_finite_floats(self, value):
    with self.assertRaisesRegex(ValueError, "cannot hold"):
      composites.composite_declaration_text(
          "op", ["input"], ["output"], {"eps": value}
      )

  def test_rejects_control_characters(self):
    with self.assertRaisesRegex(ValueError, "control characters"):
      composites.composite_declaration_text(
          "op", ["input"], ["output"], {"mode": "a\nb"}
      )

  def test_rejects_unsupported_values(self):
    unsupported: Any = {"array": np.zeros(2)}
    with self.assertRaises(TypeError):
      composites.composite_declaration_text(
          "op", ["input"], ["output"], unsupported
      )

  @parameterized.parameters(
      (0.5, "0.5"), (3.0, "3.0"), (1e-06, "1.0e-06"), (-2.5e20, "-2.5e+20")
  )
  def test_float_formatting(self, value, expected):
    text = composites.composite_declaration_text(
        "op", ["input"], ["output"], {"v": value}
    )
    self.assertIn(f"v = {expected} : f32", text)


class DeclarationParseTest(googletest.TestCase):

  def test_simple_text_is_canonical(self):
    with coreai_adapter.module_scope():
      attribute = coreai_adapter.parse_attribute(
          composites.composite_declaration_text(
              "hard_sigmoid", ["input"], ["output"]
          )
      )
      self.assertEqual(str(attribute), _HARD_SIGMOID_TEXT)

  def test_rich_text_parses_and_round_trips(self):
    with coreai_adapter.module_scope():
      attribute = coreai_adapter.parse_attribute(
          composites.composite_declaration_text(
              "rms_norm",
              ["input", "scale"],
              ["output"],
              _RICH_ATTRIBUTES,
              version=3,
          )
      )
      printed = str(attribute)
      self.assertIn('"rms_norm"', printed)
      self.assertIn("axes = -1 : si64", printed)
      self.assertIn("flag = true", printed)
      # MLIR prints escaped quotes as hex escapes.
      self.assertIn('"quoted key" = "a \\22b\\22 \\\\ c"', printed)
      self.assertEqual(coreai_adapter.parse_attribute(printed), attribute)
      self.assertEqual(coreai_adapter.parse_attribute(_RICH_TEXT), attribute)


class CompositeCacheTest(googletest.TestCase):

  def _compile(self, scope) -> pathlib.Path:
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    return path

  def test_hard_sigmoid_compiles_and_runs(self):
    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (4,), ca.float32)]
      )
      with graph.block():
        (result,) = cache.invoke("hard_sigmoid", graph.arguments, _hard_sigmoid)
        graph.set_outputs({"y": result})
      self.assertLen(cache, 1)
      text = coreai_adapter.module_text(scope.module)
      self.assertIn(_HARD_SIGMOID_TEXT, text)
      self.assertIn("@hard_sigmoid_0", text)
    path = self._compile(scope)
    outputs = coreai_adapter.run_asset(
        path, "main", {"x": np.array([-4.0, -1.0, 0.0, 3.0], np.float32)}
    )
    np.testing.assert_allclose(outputs["y"], [0.0, 1 / 3, 0.5, 1.0], rtol=1e-6)

  def test_graphs_are_shared_per_signature(self):
    bodies_run = []

    def body(arguments):
      bodies_run.append(coreai_adapter.shape_of(arguments[0]))
      return _hard_sigmoid(arguments)

    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main",
          [
              coreai_adapter.PortSpec("a", (4,), ca.float32),
              coreai_adapter.PortSpec("b", (4,), ca.float32),
              coreai_adapter.PortSpec("c", (2, 2), ca.float32),
          ],
      )
      a, b, c = graph.arguments
      with graph.block():
        (ya,) = cache.invoke("hard_sigmoid", [a], body)
        (yb,) = cache.invoke("hard_sigmoid", [b], body)
        (yc,) = cache.invoke("hard_sigmoid", [c], body)
        (yd,) = cache.invoke(
            "hard_sigmoid", [a], body, attributes={"variant": 2}
        )
        graph.set_outputs({"ya": ya, "yb": yb, "yc": yc, "yd": yd})
    self.assertEqual(bodies_run, [(4,), (2, 2), (4,)])
    self.assertLen(cache, 3)
    text = coreai_adapter.module_text(scope.module)
    for symbol in ("@hard_sigmoid_0", "@hard_sigmoid_1", "@hard_sigmoid_2"):
      self.assertIn(symbol, text)

  def test_multiple_outputs_and_named_inputs(self):
    def body(arguments):
      x, y = arguments
      return ca.broadcasting_add(x, y), ca.broadcasting_sub(x, y)

    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main",
          [
              coreai_adapter.PortSpec("x", (2,), ca.float32),
              coreai_adapter.PortSpec("y", (2,), ca.float32),
          ],
      )
      with graph.block():
        total, difference = cache.invoke(
            "add_sub",
            graph.arguments,
            body,
            input_names=["lhs", "rhs"],
            output_names=["sum", "difference"],
        )
        graph.set_outputs({"sum": total, "difference": difference})
      text = coreai_adapter.module_text(scope.module)
      self.assertIn('input_names = ["lhs", "rhs"]', text)
      self.assertIn('output_names = ["sum", "difference"]', text)
    path = self._compile(scope)
    outputs = coreai_adapter.run_asset(
        path,
        "main",
        {
            "x": np.array([5.0, 1.0], np.float32),
            "y": np.array([2.0, 3.0], np.float32),
        },
    )
    np.testing.assert_array_equal(outputs["sum"], [7.0, 4.0])
    np.testing.assert_array_equal(outputs["difference"], [3.0, -2.0])

  def test_failed_body_leaves_no_graph_behind(self):
    def raising_body(arguments):
      del arguments
      raise RuntimeError("body failed")

    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      with graph.block():
        with self.assertRaisesRegex(ValueError, "returned 1 values for 2"):
          cache.invoke(
              "op", graph.arguments, _hard_sigmoid, output_names=["a", "b"]
          )
        with self.assertRaisesRegex(RuntimeError, "body failed"):
          cache.invoke("op", graph.arguments, raising_body)
        self.assertEmpty(cache)
        self.assertNotIn("@op_0", coreai_adapter.module_text(scope.module))
        # The name is free again and the module is still well-formed.
        (result,) = cache.invoke("op", graph.arguments, _hard_sigmoid)
        graph.set_outputs({"y": result})
      self.assertLen(cache, 1)
      self.assertIn("@op_0", coreai_adapter.module_text(scope.module))
    path = self._compile(scope)
    outputs = coreai_adapter.run_asset(
        path, "main", {"x": np.array([0.0, 3.0], np.float32)}
    )
    np.testing.assert_allclose(outputs["y"], [0.5, 1.0], rtol=1e-6)

  def test_key_separates_graphs_whose_bodies_bake_host_values(self):
    bodies_run = []

    def scaled_by(factor: float):
      def body(arguments):
        bodies_run.append(factor)
        return ca.broadcasting_mul(
            arguments[0], coreai_adapter.constant(np.float32(factor))
        )

      return body

    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (3,), ca.float32)]
      )
      (x,) = graph.arguments
      with graph.block():
        (double,) = cache.invoke("scale", [x], scaled_by(2.0), key=2.0)
        (triple,) = cache.invoke("scale", [x], scaled_by(3.0), key=3.0)
        (again,) = cache.invoke("scale", [x], scaled_by(2.0), key=2.0)
        graph.set_outputs({"double": double, "triple": triple, "again": again})
      # Same declaration and operand types: only the key tells them apart.
      self.assertEqual(bodies_run, [2.0, 3.0])
      self.assertLen(cache, 2)
      text = coreai_adapter.module_text(scope.module)
      self.assertIn("@scale_0", text)
      self.assertIn("@scale_1", text)
      self.assertNotIn("@scale_2", text)
    path = self._compile(scope)
    x_data = np.array([1.0, -2.0, 0.5], np.float32)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    np.testing.assert_allclose(outputs["double"], 2 * x_data)
    np.testing.assert_allclose(outputs["triple"], 3 * x_data)
    np.testing.assert_allclose(outputs["again"], 2 * x_data)

  def test_default_key_shares_graphs_and_differs_from_explicit_keys(self):
    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      (x,) = graph.arguments
      with graph.block():
        (a,) = cache.invoke("hard_sigmoid", [x], _hard_sigmoid)
        (b,) = cache.invoke("hard_sigmoid", [x], _hard_sigmoid, key=None)
        (c,) = cache.invoke(
            "hard_sigmoid", [x], _hard_sigmoid, key=(3, 3, "SAME")
        )
        (d,) = cache.invoke(
            "hard_sigmoid", [x], _hard_sigmoid, key=(3, 3, "SAME")
        )
        graph.set_outputs({"a": a, "b": b, "c": c, "d": d})
      self.assertLen(cache, 2)

  def test_key_must_be_hashable(self):
    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      with graph.block():
        unhashable: Any = [3, 3]
        with self.assertRaisesRegex(TypeError, "key must be hashable"):
          cache.invoke("op", graph.arguments, _hard_sigmoid, key=unhashable)
        self.assertEmpty(cache)
        graph.set_outputs({"y": graph.arguments[0]})

  def test_operand_validation(self):
    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      with graph.block():
        with self.assertRaisesRegex(ValueError, "at least one operand"):
          cache.invoke("op", [], _hard_sigmoid)
        with self.assertRaisesRegex(ValueError, "1 operands but 2 input"):
          cache.invoke(
              "op", graph.arguments, _hard_sigmoid, input_names=["a", "b"]
          )
        graph.set_outputs({"y": graph.arguments[0]})


if __name__ == "__main__":
  googletest.main()
