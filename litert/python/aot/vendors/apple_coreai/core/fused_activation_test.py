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
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
Activation = fused_activation.Activation

_INPUT = np.array([-8.0, -1.5, -0.5, 0.0, 0.5, 3.0, 9.0], dtype=np.float32)


def _op(code: ir.OpCode, options: Any) -> ir.Op:
  """A two-input operator of a fresh model carrying `options`."""
  model = ir.Model.create()
  subgraph = model.add_subgraph("main")
  a = subgraph.add_tensor(shape=(2,), element_type=ir.ElementType.FLOAT32)
  b = subgraph.add_tensor(shape=(2,), element_type=ir.ElementType.FLOAT32)
  y = subgraph.add_tensor(shape=(2,), element_type=ir.ElementType.FLOAT32)
  return subgraph.add_op(code, [a, b], [y], builtin_options=options)


class ActivationEnumTest(parameterized.TestCase):

  @parameterized.parameters(list(Activation))
  def test_matches_schema(self, activation):
    self.assertEqual(
        int(activation),
        getattr(schema_fb.ActivationFunctionType, activation.name),
    )

  def test_names(self):
    self.assertEqual(fused_activation.activation_name(Activation.TANH), "TANH")
    self.assertEqual(fused_activation.activation_name(3), "RELU6")
    self.assertEqual(fused_activation.activation_name(77), "77")


class FusedActivationOfTest(googletest.TestCase):

  def test_options_with_activation(self):
    options = schema_fb.AddOptionsT()
    options.fusedActivationFunction = Activation.RELU6
    op = _op(ir.OpCode.ADD, options)
    self.assertEqual(fused_activation.fused_activation_of(op), Activation.RELU6)

  def test_options_without_activation_field(self):
    op = _op(ir.OpCode.MAXIMUM, schema_fb.MaximumMinimumOptionsT())
    self.assertEqual(fused_activation.fused_activation_of(op), Activation.NONE)

  def test_no_options(self):
    op = _op(ir.OpCode.MAXIMUM, None)
    self.assertEqual(fused_activation.fused_activation_of(op), Activation.NONE)


class ApplyTest(parameterized.TestCase):

  def _run(self, activation: int, dtype: Any) -> np.ndarray:
    x = _INPUT.astype(dtype)
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main",
          [
              coreai_adapter.PortSpec(
                  "x",
                  x.shape,
                  ca.float16 if dtype == np.float16 else ca.float32,
              )
          ],
      )
      with graph.block():
        y = fused_activation.apply(graph.arguments[0], activation)
        self.assertEqual(
            coreai_adapter.dtype_of(y),
            coreai_adapter.dtype_of(graph.arguments[0]),
        )
        graph.set_outputs({"y": ca.cast(y, ca.float32)})
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    return coreai_adapter.run_asset(path, "main", {"x": x})["y"]

  @parameterized.named_parameters(
      ("relu", Activation.RELU, np.maximum(_INPUT, 0.0)),
      ("relu6", Activation.RELU6, np.clip(_INPUT, 0.0, 6.0)),
      ("relu_n1_to_1", Activation.RELU_N1_TO_1, np.clip(_INPUT, -1.0, 1.0)),
      ("tanh", Activation.TANH, np.tanh(_INPUT)),
  )
  def test_float32(self, activation, expected):
    np.testing.assert_allclose(
        self._run(activation, np.float32), expected, rtol=1e-6, atol=1e-6
    )

  def test_float16_relu6(self):
    np.testing.assert_allclose(
        self._run(Activation.RELU6, np.float16), np.clip(_INPUT, 0.0, 6.0)
    )

  def test_none_returns_value_unchanged(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      with graph.block():
        (x,) = graph.arguments
        self.assertIs(fused_activation.apply(x, Activation.NONE), x)
        graph.set_outputs({"y": x})

  def test_sign_bit_unsupported(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      with graph.block():
        with self.assertRaisesRegex(
            fused_activation.UnsupportedActivationError, "SIGN_BIT"
        ):
          fused_activation.apply(graph.arguments[0], Activation.SIGN_BIT)
        graph.set_outputs({"y": graph.arguments[0]})

  def test_integer_value_unsupported(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.int8)]
      )
      with graph.block():
        with self.assertRaisesRegex(
            fused_activation.UnsupportedActivationError, "floating-point"
        ):
          fused_activation.apply(graph.arguments[0], Activation.RELU)
        graph.set_outputs({"y": graph.arguments[0]})


if __name__ == "__main__":
  googletest.main()
