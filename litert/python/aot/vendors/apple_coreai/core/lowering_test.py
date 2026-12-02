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

"""Tests for lowering, with a small test-local operator registry."""

from collections.abc import Sequence
import pathlib
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
ElementType = ir.ElementType
LoweringContext = lowering.LoweringContext
OpRegistration = registry.OpRegistration
PortSpec = coreai_adapter.PortSpec
Value = coreai_adapter.Value

_HARD_SIGMOID_CODE = "TestHardSigmoid"


def translate_add(ctx: LoweringContext, op: ir.Op) -> Value:
  return ca.broadcasting_add(ctx.operand(op, 0), ctx.operand(op, 1))


def translate_mul(ctx: LoweringContext, op: ir.Op) -> Value:
  return ca.broadcasting_mul(ctx.operand(op, 0), ctx.operand(op, 1))


def _hard_sigmoid_body(arguments: Sequence[Value]) -> Value:
  (x,) = arguments
  result = ca.broadcasting_add(x, coreai_adapter.constant(np.float32(3.0)))
  result = ca.relu(result)
  result = ca.broadcasting_minimum(
      result, coreai_adapter.constant(np.float32(6.0))
  )
  return ca.broadcasting_divide(
      result, coreai_adapter.constant(np.float32(6.0))
  )


def translate_hard_sigmoid(ctx: LoweringContext, op: ir.Op) -> Value:
  ctx.warn_once(
      ctx.op_name(op), "composite", "hard sigmoid is lowered as a composite"
  )
  (result,) = ctx.composite(
      "hard_sigmoid", [ctx.operand(op, 0)], _hard_sigmoid_body
  )
  return result


_REGISTRY = registry.build_registry({
    "ADD": OpRegistration(
        translate_add, layout_class=registry.LayoutClass.AGNOSTIC
    ),
    "MUL": OpRegistration(
        translate_mul, layout_class=registry.LayoutClass.AGNOSTIC
    ),
    _HARD_SIGMOID_CODE: OpRegistration(translate_hard_sigmoid),
})


def _add_options(activation: int = 0) -> Any:
  options = schema_fb.AddOptionsT()
  options.fusedActivationFunction = activation
  return options


class _Model:
  """A one-subgraph model under construction."""

  def __init__(self):
    self.model = ir.Model.create()
    self.subgraph = self.model.add_subgraph("main")

  def tensor(
      self,
      name: str,
      shape: Sequence[int] = (2, 3),
      element_type: ElementType = ElementType.FLOAT32,
  ) -> ir.Tensor:
    return self.subgraph.add_tensor(
        shape=shape, element_type=element_type, name=name
    )

  def constant(self, name: str, values: np.ndarray) -> ir.Tensor:
    return self.subgraph.add_tensor(
        shape=values.shape,
        element_type=ir.ElementType.from_numpy(values.dtype),
        name=name,
        weights=values.tobytes(),
    )

  def op(
      self,
      code: ir.OpCode,
      inputs: Sequence[ir.Tensor | None],
      outputs: Sequence[ir.Tensor],
      **kwargs: Any,
  ) -> ir.Op:
    return self.subgraph.add_op(code, list(inputs), list(outputs), **kwargs)

  def io(self, inputs: Sequence[ir.Tensor], outputs: Sequence[ir.Tensor]):
    self.subgraph.set_inputs(list(inputs))
    self.subgraph.set_outputs(list(outputs))


def _add_mul_model() -> _Model:
  """`y = (x + c) * c` with one constant `c` used twice."""
  m = _Model()
  x = m.tensor("x")
  c = m.constant("c", np.arange(6, dtype=np.float32).reshape(2, 3))
  t = m.tensor("t")
  y = m.tensor("y")
  m.op(ir.OpCode.ADD, [x, c], [t], builtin_options=_add_options())
  m.op(ir.OpCode.MUL, [t, c], [y], builtin_options=schema_fb.MulOptionsT())
  m.io([x], [y])
  return m


class LoweringTestBase(parameterized.TestCase):

  def lower(
      self,
      subgraph: ir.Subgraph,
      input_names: Sequence[str],
      output_names: Sequence[str],
      *,
      op_registry: registry.OpRegistry = _REGISTRY,
      graph_name: str = "main",
  ) -> tuple[lowering.LoweredGraph, pathlib.Path]:
    """Lowers `subgraph` into a fresh module and compiles it."""
    with coreai_adapter.module_scope() as scope:
      lowered = lowering.lower_subgraph(
          subgraph,
          scope=scope,
          graph_name=graph_name,
          input_names=input_names,
          output_names=output_names,
          registry=op_registry,
          options=options_lib.CompilerOptions(),
      )
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    return lowered, path

  def assert_lowering_fails(
      self,
      subgraph: ir.Subgraph,
      error: type[Exception],
      message: str,
      *,
      input_names: Sequence[str] = ("x",),
      output_names: Sequence[str] = ("y",),
      op_registry: registry.OpRegistry = _REGISTRY,
      graph_name: str = "main",
  ) -> Any:
    """Asserts that lowering fails; the module scope exits exceptionally."""
    with self.assertRaisesRegex(error, message) as caught:
      with coreai_adapter.module_scope() as scope:
        lowering.lower_subgraph(
            subgraph,
            scope=scope,
            graph_name=graph_name,
            input_names=input_names,
            output_names=output_names,
            registry=op_registry,
            options=options_lib.CompilerOptions(),
        )
    return caught.exception


class LowerSubgraphTest(LoweringTestBase):

  def test_add_mul_compiles_and_runs(self):
    m = _add_mul_model()
    lowered, path = self.lower(m.subgraph, ["x"], ["y"])
    self.assertEqual(lowered.name, "main")
    self.assertEqual(lowered.input_specs, (PortSpec("x", (2, 3), ca.float32),))
    self.assertEqual(lowered.output_specs, (PortSpec("y", (2, 3), ca.float32),))
    self.assertEqual(lowered.input_names, ("x",))
    self.assertEqual(lowered.output_names, ("y",))
    self.assertEqual(lowered.num_ops, 2)
    self.assertEqual(coreai_adapter.function_names(path), ["main"])
    x = np.array([[1.0, -2.5, 3.0], [0.5, 4.0, -1.0]], dtype=np.float32)
    c = np.arange(6, dtype=np.float32).reshape(2, 3)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x})
    np.testing.assert_allclose(outputs["y"], (x + c) * c, rtol=1e-6)

  def test_signature_style_port_names(self):
    m = _Model()
    a, b, y = m.tensor("a"), m.tensor("b"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, b], [y], builtin_options=_add_options())
    m.io([a, b], [y])
    names = ["serving_default_a:0", "serving_default_b:0"]
    lowered, path = self.lower(
        m.subgraph, names, ["StatefulPartitionedCall:0"], graph_name="encode"
    )
    self.assertEqual(lowered.input_names, tuple(names))
    a_data = np.ones((2, 3), np.float32)
    b_data = np.full((2, 3), 2.5, np.float32)
    outputs = coreai_adapter.run_asset(
        path, "encode", {names[0]: a_data, names[1]: b_data}
    )
    np.testing.assert_allclose(
        outputs["StatefulPartitionedCall:0"], a_data + b_data
    )

  def test_integer_ports_are_exact(self):
    m = _Model()
    x = m.tensor("x", (2, 1, 3), ElementType.INT32)
    c = m.constant("c", np.array([[[10, 20, 30]], [[40, 50, 60]]], np.int32))
    y = m.tensor("y", (2, 1, 3), ElementType.INT32)
    m.op(ir.OpCode.ADD, [x, c], [y], builtin_options=_add_options())
    m.io([x], [y])
    lowered, path = self.lower(m.subgraph, ["x"], ["y"])
    self.assertEqual(
        lowered.output_specs, (PortSpec("y", (2, 1, 3), ca.int32),)
    )
    x_data = np.array([[[1, 2, 3]], [[4, 5, 6]]], dtype=np.int32)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    self.assertEqual(outputs["y"].dtype, np.int32)
    np.testing.assert_array_equal(
        outputs["y"], x_data + np.array([[[10, 20, 30]], [[40, 50, 60]]])
    )

  def test_float16_ports(self):
    m = _Model()
    x = m.tensor("x", (4,), ElementType.FLOAT16)
    y = m.tensor("y", (4,), ElementType.FLOAT16)
    m.op(ir.OpCode.ADD, [x, x], [y], builtin_options=_add_options())
    m.io([x], [y])
    lowered, path = self.lower(m.subgraph, ["x"], ["y"])
    self.assertEqual(lowered.input_specs, (PortSpec("x", (4,), ca.float16),))
    x_data = np.array([0.5, -1.0, 2.0, 1000.0], np.float16)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    self.assertEqual(outputs["y"].dtype, np.float16)
    np.testing.assert_array_equal(outputs["y"], x_data + x_data)

  @parameterized.named_parameters(
      ("relu6", 3, lambda v: np.clip(v, 0.0, 6.0)),
      ("relu_n1_to_1", 2, lambda v: np.clip(v, -1.0, 1.0)),
      ("relu", 1, lambda v: np.maximum(v, 0.0)),
  )
  def test_fused_activation_is_applied(self, activation, reference):
    m = _Model()
    a, b, y = m.tensor("a"), m.tensor("b"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, b], [y], builtin_options=_add_options(activation))
    m.io([a, b], [y])
    _, path = self.lower(m.subgraph, ["a", "b"], ["y"])
    a_data = np.linspace(-8.0, 8.0, 6, dtype=np.float32).reshape(2, 3)
    b_data = np.full_like(a_data, 0.25)
    outputs = coreai_adapter.run_asset(path, "main", {"a": a_data, "b": b_data})
    np.testing.assert_allclose(
        outputs["y"], reference(a_data + b_data), rtol=1e-6
    )

  def test_translator_may_own_fused_activation(self):
    m = _Model()
    a, b, y = m.tensor("a"), m.tensor("b"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, b], [y], builtin_options=_add_options(3))
    m.io([a, b], [y])
    owning = registry.build_registry(
        {"ADD": OpRegistration(translate_add, handles_fused_activation=True)}
    )
    _, path = self.lower(m.subgraph, ["a", "b"], ["y"], op_registry=owning)
    a_data = np.linspace(-8.0, 8.0, 6, dtype=np.float32).reshape(2, 3)
    outputs = coreai_adapter.run_asset(path, "main", {"a": a_data, "b": a_data})
    # The activation was deliberately not applied.
    np.testing.assert_allclose(outputs["y"], a_data + a_data)

  def test_constants_are_materialized_once(self):
    seen: list[Value] = []

    def recording_add(ctx: LoweringContext, op: ir.Op) -> Value:
      seen.append(ctx.operand(op, 1))
      self.assertIsNotNone(ctx.constant(ctx.input_tensor(op, 1)))
      self.assertIsNone(ctx.constant(ctx.input_tensor(op, 0)))
      return translate_add(ctx, op)

    m = _Model()
    x = m.tensor("x")
    c = m.constant("c", np.ones((2, 3), np.float32))
    t, y = m.tensor("t"), m.tensor("y")
    m.op(ir.OpCode.ADD, [x, c], [t], builtin_options=_add_options())
    m.op(ir.OpCode.ADD, [t, c], [y], builtin_options=_add_options())
    m.io([x], [y])
    recording = registry.build_registry({"ADD": OpRegistration(recording_add)})
    _, path = self.lower(m.subgraph, ["x"], ["y"], op_registry=recording)
    self.assertLen(seen, 2)
    self.assertIs(seen[0], seen[1])
    x_data = np.zeros((2, 3), np.float32)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    np.testing.assert_array_equal(outputs["y"], np.full((2, 3), 2.0))

  def test_large_int2_constant_is_upcast_to_int4(self):
    # 1023 elements stay si2; from 1024 elements on, INT2 constants are si4.
    seen_dtypes: list[Any] = []

    def probe_int2(ctx: LoweringContext, op: ir.Op) -> Value:
      small = ctx.operand(op, 1)
      large = ctx.operand(op, 2)
      seen_dtypes.extend([
          coreai_adapter.dtype_of(small),
          coreai_adapter.dtype_of(large),
      ])
      return ctx.operand(op, 0)

    m = _Model()
    x = m.tensor("x", (2, 3), ElementType.FLOAT32)
    small_c = m.subgraph.add_tensor(
        shape=(1023,),
        element_type=ElementType.INT2,
        name="small_int2",
        weights=bytes([0x1B] * 256),
    )
    large_c = m.subgraph.add_tensor(
        shape=(32, 32),
        element_type=ElementType.INT2,
        name="large_int2",
        weights=bytes([0x1B] * 256),
    )
    y = m.tensor("y", (2, 3), ElementType.FLOAT32)
    m.op(
        ir.OpCode.ADD,
        [x, small_c, large_c],
        [y],
        builtin_options=_add_options(),
    )
    m.io([x], [y])
    reg = registry.build_registry(
        {"ADD": OpRegistration(probe_int2, parameter_inputs=(1, 2))}
    )
    self.lower(m.subgraph, ["x"], ["y"], op_registry=reg)
    self.assertEqual(seen_dtypes, [ca.int2, ca.int4])

  def test_constant_and_input_graph_outputs(self):
    m = _Model()
    x, y = m.tensor("x", (2,)), m.tensor("y", (2,))
    c = m.constant("c", np.array([1.0, 2.0, 3.0, 4.0], np.float32))
    m.op(ir.OpCode.ADD, [x, x], [y], builtin_options=_add_options())
    m.io([x], [y, c, x])
    lowered, path = self.lower(
        m.subgraph, ["x"], ["normal", "constant", "passthrough"]
    )
    self.assertEqual(
        lowered.output_specs,
        (
            PortSpec("normal", (2,), ca.float32),
            PortSpec("constant", (4,), ca.float32),
            PortSpec("passthrough", (2,), ca.float32),
        ),
    )
    x_data = np.array([1.5, -2.0], dtype=np.float32)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    np.testing.assert_allclose(outputs["normal"], x_data + x_data)
    np.testing.assert_allclose(outputs["constant"], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(outputs["passthrough"], x_data)

  def test_custom_op_composite_and_warning(self):
    m = _Model()
    x, y = m.tensor("x", (4,)), m.tensor("y", (4,))
    m.op(ir.OpCode.CUSTOM, [x], [y], custom_code=_HARD_SIGMOID_CODE)
    m.io([x], [y])
    with self.assertWarnsRegex(lowering.LoweringWarning, "composite"):
      _, path = self.lower(m.subgraph, ["x"], ["y"])
    x_data = np.array([-4.0, -1.0, 0.0, 3.0], np.float32)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    np.testing.assert_allclose(outputs["y"], [0.0, 1 / 3, 0.5, 1.0], rtol=1e-6)

  def test_composite_key_passes_through(self):
    def translate_scale(ctx: LoweringContext, op: ir.Op) -> Value:
      factor = float(op.custom_options[0])

      def body(arguments: Sequence[Value]) -> Value:
        return ca.broadcasting_mul(
            arguments[0], coreai_adapter.constant(np.float32(factor))
        )

      (result,) = ctx.composite(
          "scale", [ctx.operand(op, 0)], body, key=("scale", factor)
      )
      return result

    m = _Model()
    x = m.tensor("x", (2,))
    outputs = []
    for position, factor in enumerate((2, 3, 2)):
      y = m.tensor(f"y{position}", (2,))
      m.op(
          ir.OpCode.CUSTOM,
          [x],
          [y],
          custom_code="TestScale",
          custom_options=bytes([factor]),
      )
      outputs.append(y)
    m.io([x], outputs)
    scale_registry = registry.build_registry(
        {"TestScale": OpRegistration(translate_scale)}
    )
    with coreai_adapter.module_scope() as scope:
      cache = composites.CompositeCache(scope)
      lowering.lower_subgraph(
          m.subgraph,
          scope=scope,
          graph_name="main",
          input_names=["x"],
          output_names=["y0", "y1", "y2"],
          registry=scale_registry,
          options=options_lib.CompilerOptions(),
          composites=cache,
      )
      self.assertLen(cache, 2)
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    x_data = np.array([1.5, -4.0], np.float32)
    results = coreai_adapter.run_asset(path, "main", {"x": x_data})
    np.testing.assert_allclose(results["y0"], 2 * x_data)
    np.testing.assert_allclose(results["y1"], 3 * x_data)
    np.testing.assert_allclose(results["y2"], 2 * x_data)

  def test_graphs_share_composites_and_warnings(self):
    def model(name: str) -> ir.Subgraph:
      m = _Model()
      x, y = m.tensor(f"{name}_x", (4,)), m.tensor(f"{name}_y", (4,))
      m.op(ir.OpCode.CUSTOM, [x], [y], custom_code=_HARD_SIGMOID_CODE)
      m.io([x], [y])
      models.append(m)
      return m.subgraph

    models: list[_Model] = []
    log = lowering.WarningLog()
    with self.assertWarns(lowering.LoweringWarning):
      with coreai_adapter.module_scope() as scope:
        scope.reserve_names(["first", "second"])
        cache = composites.CompositeCache(scope)
        for name in ("first", "second"):
          lowering.lower_subgraph(
              model(name),
              scope=scope,
              graph_name=name,
              input_names=["x"],
              output_names=["y"],
              registry=_REGISTRY,
              options=options_lib.CompilerOptions(),
              composites=cache,
              warning_log=log,
          )
        self.assertLen(cache, 1)
    self.assertEqual(log.messages, ("hard sigmoid is lowered as a composite",))
    self.assertLen(log, 1)
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    x_data = np.array([-4.0, 0.0, 3.0, 9.0], np.float32)
    outputs = coreai_adapter.run_asset_functions(
        path, {"first": {"x": x_data}, "second": {"x": x_data}}
    )
    for name in ("first", "second"):
      np.testing.assert_allclose(
          outputs[name]["y"], [0.0, 0.5, 1.0, 1.0], rtol=1e-6
      )


class LoweringErrorTest(LoweringTestBase):

  def test_unsupported_operator(self):
    m = _Model()
    x, t, y = m.tensor("x"), m.tensor("t"), m.tensor("y")
    m.op(ir.OpCode.ABS, [x], [t])
    m.op(ir.OpCode.ADD, [t, t], [y], builtin_options=_add_options())
    z = m.tensor("z")
    m.op(ir.OpCode.CUSTOM, [y], [z], custom_code="Mystery")
    m.io([x], [z])
    error = self.assert_lowering_fails(
        m.subgraph,
        lowering.UnsupportedOpError,
        r"Operator 0 \(ABS\) of graph 'main'.*1 more.*Mystery",
    )
    self.assertIsInstance(error, NotImplementedError)
    assert isinstance(error, lowering.UnsupportedOpError)
    self.assertEqual(error.operator, "ABS")
    self.assertEqual(error.index, 0)
    self.assertEqual(error.graph_name, "main")
    self.assertEqual(error.unsupported, ((0, "ABS"), (2, "Mystery")))

  def test_unsupported_operator_emits_nothing(self):
    m = _Model()
    x, y = m.tensor("x"), m.tensor("y")
    m.op(ir.OpCode.ABS, [x], [y])
    m.io([x], [y])
    with coreai_adapter.module_scope() as scope:
      with self.assertRaises(lowering.UnsupportedOpError):
        lowering.lower_subgraph(
            m.subgraph,
            scope=scope,
            graph_name="main",
            input_names=["x"],
            output_names=["y"],
            registry=_REGISTRY,
            options=options_lib.CompilerOptions(),
        )
      self.assertNotIn("@main", coreai_adapter.module_text(scope.module))
    self.assertEqual(
        lowering.unsupported_ops(m.subgraph, _REGISTRY), [(0, "ABS")]
    )

  def test_failed_graph_is_discarded_and_module_stays_valid(self):
    def broken(ctx: LoweringContext, op: ir.Op) -> Value:
      del ctx, op
      raise RuntimeError("translator failed")

    m = _add_mul_model()
    broken_registry = registry.build_registry(
        {"ADD": OpRegistration(broken), "MUL": _REGISTRY["MUL"]}
    )
    with coreai_adapter.module_scope() as scope:
      with self.assertRaisesRegex(RuntimeError, "translator failed"):
        lowering.lower_subgraph(
            m.subgraph,
            scope=scope,
            graph_name="main",
            input_names=["x"],
            output_names=["y"],
            registry=broken_registry,
            options=options_lib.CompilerOptions(),
        )
      lowering.lower_subgraph(
          m.subgraph,
          scope=scope,
          graph_name="main",
          input_names=["x"],
          output_names=["y"],
          registry=_REGISTRY,
          options=options_lib.CompilerOptions(),
      )
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    self.assertEqual(coreai_adapter.function_names(path), ["main"])

  @parameterized.named_parameters(
      ("too_few_inputs", [], ["y"], "Expected 1 input name"),
      ("too_many_outputs", ["x"], ["y", "z"], "Expected 1 output name"),
      ("empty_name", [""], ["y"], "must not be empty"),
  )
  def test_name_validation(self, input_names, output_names, message):
    m = _add_mul_model()
    self.assert_lowering_fails(
        m.subgraph,
        ValueError,
        message,
        input_names=input_names,
        output_names=output_names,
    )

  def test_duplicate_names_and_empty_graph_name(self):
    m = _Model()
    a, b, y = m.tensor("a"), m.tensor("b"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, b], [y], builtin_options=_add_options())
    m.io([a, b], [y])
    self.assert_lowering_fails(
        m.subgraph, ValueError, "must be unique", input_names=["x", "x"]
    )
    self.assert_lowering_fails(
        m.subgraph,
        ValueError,
        "graph_name",
        graph_name="",
        input_names=["a", "b"],
    )

  def test_dynamic_port_shape(self):
    m = _Model()
    x, y = m.tensor("x", (-1, 3)), m.tensor("y", (-1, 3))
    m.op(ir.OpCode.ADD, [x, x], [y], builtin_options=_add_options())
    m.io([x], [y])
    self.assert_lowering_fails(
        m.subgraph, ValueError, r"Input 'x'.*dynamic shape \(-1, 3\)"
    )

  def test_unsupported_port_dtype(self):
    m = _Model()
    x = m.tensor("x", (2,), ElementType.FLOAT64)
    y = m.tensor("y", (2,), ElementType.FLOAT64)
    m.op(ir.OpCode.ADD, [x, x], [y], builtin_options=_add_options())
    m.io([x], [y])
    self.assert_lowering_fails(
        m.subgraph, ValueError, "Input 'x': Unsupported element type FLOAT64"
    )

  def test_no_outputs(self):
    m = _Model()
    x = m.tensor("x")
    m.io([x], [])
    self.assert_lowering_fails(
        m.subgraph, ValueError, "has no outputs", output_names=[]
    )

  def test_result_count_is_checked(self):
    def twice(ctx: LoweringContext, op: ir.Op) -> list[Value]:
      value = translate_add(ctx, op)
      return [value, value]

    self.assert_lowering_fails(
        _add_mul_model().subgraph,
        ValueError,
        r"twice returned 2 value\(s\) for the 1 output",
        op_registry=registry.build_registry(
            {"ADD": OpRegistration(twice), "MUL": _REGISTRY["MUL"]}
        ),
    )

  def test_result_type_is_checked(self):
    def not_a_value(ctx: LoweringContext, op: ir.Op) -> Any:
      del ctx, op
      return [np.zeros((2, 3), np.float32)]

    self.assert_lowering_fails(
        _add_mul_model().subgraph,
        ValueError,
        "not_a_value returned ndarray .* expected a value",
        op_registry=registry.build_registry(
            {"ADD": OpRegistration(not_a_value), "MUL": _REGISTRY["MUL"]}
        ),
    )

  def test_result_shape_is_checked(self):
    def wrong_shape(ctx: LoweringContext, op: ir.Op) -> Value:
      return ca.reshape(translate_add(ctx, op), [3, 2])

    self.assert_lowering_fails(
        _add_mul_model().subgraph,
        ValueError,
        r"Tensor 2 \('t'\).* shape \(2, 3\) but its value has shape \(3, 2\)",
        op_registry=registry.build_registry(
            {"ADD": OpRegistration(wrong_shape), "MUL": _REGISTRY["MUL"]}
        ),
    )

  def test_result_dtype_is_checked(self):
    def wrong_dtype(ctx: LoweringContext, op: ir.Op) -> Value:
      return ca.cast(translate_add(ctx, op), ca.float16)

    self.assert_lowering_fails(
        _add_mul_model().subgraph,
        ValueError,
        r"'t'.* is FLOAT32 \(f32\) but its value has dtype f16",
        op_registry=registry.build_registry(
            {"ADD": OpRegistration(wrong_dtype), "MUL": _REGISTRY["MUL"]}
        ),
    )

  def test_parameter_inputs_must_be_constant(self):
    m = _Model()
    a, b, y = m.tensor("a"), m.tensor("b"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, b], [y], builtin_options=_add_options())
    m.io([a, b], [y])
    weights = registry.build_registry(
        {"ADD": OpRegistration(translate_add, parameter_inputs=(1,))}
    )
    self.assert_lowering_fails(
        m.subgraph,
        ValueError,
        r"Operator 0 \(ADD\).* input 1 \(tensor 1 \('b'\)\) must be a constant",
        input_names=["a", "b"],
        op_registry=weights,
    )

  def test_context_helpers_report_absent_and_runtime_operands(self):
    def probe(ctx: LoweringContext, op: ir.Op) -> Value:
      self.assertIsNone(ctx.optional_operand(op, 2))
      self.assertIsNone(ctx.optional_input_tensor(op, 5))
      with self.assertRaisesRegex(ValueError, "has no input 2"):
        ctx.operand(op, 2)
      with self.assertRaisesRegex(
          ValueError, r"The axis of operator 0 \(ADD\) must be a constant"
      ):
        ctx.required_constant(op, 1, "axis")
      self.assertEqual(type(ctx.builtin_options(op)).__name__, "AddOptionsT")
      self.assertIs(ctx.subgraph, m.subgraph)
      self.assertEqual(ctx.graph_name, "main")
      return translate_add(ctx, op)

    m = _Model()
    a, b, y = m.tensor("a"), m.tensor("b"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, b, None], [y], builtin_options=_add_options())
    m.io([a, b], [y])
    self.lower(
        m.subgraph,
        ["a", "b"],
        ["y"],
        op_registry=registry.build_registry({"ADD": OpRegistration(probe)}),
    )

  def test_absent_parameter_inputs_are_skipped(self):
    m = _Model()
    x, y = m.tensor("x"), m.tensor("y")
    c = m.constant("c", np.ones((2, 3), np.float32))
    m.op(ir.OpCode.ADD, [x, c], [y], builtin_options=_add_options())
    m.io([x], [y])
    weights = registry.build_registry(
        {"ADD": OpRegistration(translate_add, parameter_inputs=(1, 5))}
    )
    _, path = self.lower(m.subgraph, ["x"], ["y"], op_registry=weights)
    outputs = coreai_adapter.run_asset(
        path, "main", {"x": np.zeros((2, 3), np.float32)}
    )
    np.testing.assert_array_equal(outputs["y"], np.ones((2, 3)))

  def test_bind_rejects_constants_and_rebinding(self):
    # The IR rejects operators producing such tensors, so `bind` is called
    # directly.
    m = _Model()
    x = m.tensor("x")
    c = m.constant("c", np.ones((2, 3), np.float32))
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph("main", [PortSpec("x", (2, 3), ca.float32)])
      ctx = LoweringContext(
          subgraph=m.subgraph,
          graph_name="main",
          options=options_lib.CompilerOptions(),
          scope=scope,
          composites=composites.CompositeCache(scope),
          warning_log=lowering.WarningLog(),
      )
      (argument,) = graph.arguments
      with graph.block():
        ctx.bind(x, argument)
        with self.assertRaisesRegex(
            ValueError,
            r"Tensor 0 \('x'\) of graph 'main' already has a value",
        ):
          ctx.bind(x, argument)
        with self.assertRaisesRegex(
            ValueError,
            r"Tensor 1 \('c'\) of graph 'main' is a constant and cannot be"
            " bound",
        ):
          ctx.bind(c, argument)
        graph.set_outputs({"y": argument})

  def _quantized_add_model(
      self, *, quantize: str
  ) -> tuple[_Model, Sequence[str]]:
    """`y = a + b` (INT8) where `quantize` names the quantized tensor."""
    m = _Model()
    tensors = {}
    for name in ("a", "b", "y"):
      tensors[name] = m.subgraph.add_tensor(
          shape=(2,),
          element_type=ElementType.INT8,
          name=name,
          quantization=(
              ir.PerTensorQuantization(0.5, 0) if name == quantize else None
          ),
          weights=np.array([1, 2], np.int8).tobytes() if name == "b" else None,
      )
    m.op(
        ir.OpCode.ADD,
        [tensors["a"], tensors["b"]],
        [tensors["y"]],
        builtin_options=_add_options(),
    )
    m.io([tensors["a"]], [tensors["y"]])
    return m, ("a",)

  @parameterized.named_parameters(
      ("input", "a", r"ADD: input 0 \(tensor 0 \('a'\)\) is quantized INT8"),
      (
          "constant_input",
          "b",
          r"ADD: input 1 \(tensor 1 \('b'\)\) is quantized INT8",
      ),
      ("output", "y", r"ADD: output 0 \(tensor 2 \('y'\)\) is quantized INT8"),
  )
  def test_quantized_tensors_need_a_natively_quantized_operator(
      self, quantize, message
  ):
    m, inputs = self._quantized_add_model(quantize=quantize)
    error = self.assert_lowering_fails(
        m.subgraph,
        lowering.QuantizedOperandError,
        message + r" \(operator 0 of graph 'main'\)\..*explicit DEQUANTIZE",
        input_names=inputs,
    )
    self.assertIsInstance(error, lowering.UnsupportedConfigurationError)
    self.assertIsInstance(error, NotImplementedError)

  def test_quantized_parameter_inputs_are_exempt(self):
    m, inputs = self._quantized_add_model(quantize="b")
    exempt = registry.build_registry(
        {"ADD": OpRegistration(translate_add, parameter_inputs=(1,))}
    )
    _, path = self.lower(m.subgraph, inputs, ["y"], op_registry=exempt)
    outputs = coreai_adapter.run_asset(
        path, "main", {"a": np.array([3, -4], np.int8)}
    )
    np.testing.assert_array_equal(outputs["y"], [4, -2])

  @parameterized.parameters("a", "b", "y")
  def test_natively_quantized_operators_take_quantized_tensors(self, quantize):
    m, inputs = self._quantized_add_model(quantize=quantize)
    native = registry.build_registry(
        {"ADD": OpRegistration(translate_add, natively_quantized=True)}
    )
    self.lower(m.subgraph, inputs, ["y"], op_registry=native)

  def test_fused_activation_on_integer_result_names_the_operator(self):
    m = _Model()
    x = m.tensor("x", (2,), ElementType.INT32)
    y = m.tensor("y", (2,), ElementType.INT32)
    m.op(ir.OpCode.ADD, [x, x], [y], builtin_options=_add_options(1))
    m.io([x], [y])
    error = self.assert_lowering_fails(
        m.subgraph,
        fused_activation.UnsupportedActivationError,
        r"Operator 0 \(ADD\) of graph 'main', output tensor 1 \('y'\):"
        r" Fused activation RELU requires a floating-point value, got si32",
    )
    self.assertIsInstance(error, NotImplementedError)

  def test_missing_builtin_options(self):
    def needs_options(ctx: LoweringContext, op: ir.Op) -> Value:
      ctx.builtin_options(op)
      return translate_add(ctx, op)

    m = _Model()
    a, y = m.tensor("a"), m.tensor("y")
    m.op(ir.OpCode.ADD, [a, a], [y])
    m.io([a], [y])
    self.assert_lowering_fails(
        m.subgraph,
        ValueError,
        r"Operator 0 \(ADD\) is missing its builtin options",
        input_names=["a"],
        op_registry=registry.build_registry(
            {"ADD": OpRegistration(needs_options)}
        ),
    )


class WarningLogTest(googletest.TestCase):

  def test_deduplicates_by_operator_and_reason(self):
    log = lowering.WarningLog()
    with self.assertWarnsRegex(lowering.LoweringWarning, "first"):
      log.warn_once("ADD", "layout", "first")
    log.warn_once("ADD", "layout", "again")
    with self.assertWarnsRegex(lowering.LoweringWarning, "other"):
      log.warn_once("ADD", "precision", "other")
    self.assertEqual(log.messages, ("first", "other"))


if __name__ == "__main__":
  googletest.main()
