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

"""Tests for compiler: real compilations with a test-local operator registry.

Structure is asserted on the serialized dispatch model reloaded into the
LiteRT IR and on the LCAI container sliced out of it at the dispatch op's
bytecode offset. Numerics run the bundle restored from that container on the
CoreAI host runtime.
"""

from collections.abc import Mapping, Sequence
import pathlib
import types
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.core import aot_types
from litert.python.aot.core import test_common
from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import all_ops
from litert.python.aot.vendors.apple_coreai.core.ops import shape
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.litert_model import litert_model as ir
from litert.python.litert_wrapper.compiled_model_wrapper import compiled_model as compiled_model_lib
from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb
from litert.vendors.apple_coreai.tools import aimodel_device_compiler
from litert.vendors.apple_coreai.tools import aimodel_manifest
from litert.vendors.apple_coreai.tools import fake_coreai_build
from litert.vendors.apple_coreai.tools import lcai_writer
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
CompileUnit = compiler.CompileUnit
CompilerOptions = options_lib.CompilerOptions
ElementType = ir.ElementType
LcaiElementType = lcai_fb.LcaiElementType
LcaiFunction = lcai_writer.LcaiFunction
LcaiPort = lcai_writer.LcaiPort
LoweringContext = lowering.LoweringContext
OpRegistration = registry.OpRegistration
Value = coreai_adapter.Value

# CoreAI element type names (the keys of `aimodel_manifest.ELEMENT_TYPES`) to
# the LiteRT element types they correspond to.
_COREAI_NAMES = {
    "Float32": ElementType.FLOAT32,
    "Float16": ElementType.FLOAT16,
    "Int32": ElementType.INT32,
    "UInt8": ElementType.UINT8,
    "Int64": ElementType.INT64,
    "Int16": ElementType.INT16,
    "Int8": ElementType.INT8,
    "UInt64": ElementType.UINT64,
    "UInt32": ElementType.UINT32,
    "UInt16": ElementType.UINT16,
    "Bool": ElementType.BOOL,
}


def translate_add(ctx: LoweringContext, op: ir.Op) -> Value:
  return ca.broadcasting_add(ctx.operand(op, 0), ctx.operand(op, 1))


def translate_mul(ctx: LoweringContext, op: ir.Op) -> Value:
  return ca.broadcasting_mul(ctx.operand(op, 0), ctx.operand(op, 1))


def translate_cos(ctx: LoweringContext, op: ir.Op) -> Value:
  return ca.cos(ctx.operand(op, 0))


def translate_cos_composite(ctx: LoweringContext, op: ir.Op) -> Value:
  """Lowers COS through a composite helper graph named `cos_helper_<n>`."""
  ctx.warn_once("COS", "composite", "COS is lowered through a composite")
  (result,) = ctx.composite(
      "cos_helper", [ctx.operand(op, 0)], lambda arguments: ca.cos(arguments[0])
  )
  return result


_REGISTRY = registry.build_registry({
    "ADD": OpRegistration(translate_add),
    "MUL": OpRegistration(translate_mul),
    "COS": OpRegistration(translate_cos),
})

_COMPOSITE_REGISTRY = registry.build_registry({
    "MUL": OpRegistration(translate_mul),
    "COS": OpRegistration(translate_cos_composite),
})

_Q = tflite_model_builder.quantization


# Parameters of `_quantized_conv_model`.
_QUANTIZED_CONV: Mapping[str, Any] = types.MappingProxyType({
    "x_scale": 0.5,
    "weights": (
        (np.arange(3 * 1 * 1 * 2, dtype=np.int8) - 2).reshape(3, 1, 1, 2)
    ),
    "weight_scales": np.array([0.1, 0.2, 0.3], np.float32),
    "bias": np.array([7, -20, 3], np.int32),
    "bias_scales": np.array([0.05, 0.1, 0.15], np.float32),
    "y_params": (0.25, 3),
})


def _quantized_conv_model() -> bytes:
  """int8 x -> CONV_2D(int8 per-channel filter, int32 bias) -> int8 y."""
  return _build_quantized_conv(**_QUANTIZED_CONV)


def _build_quantized_conv(
    *,
    x_scale: float,
    weights: np.ndarray,
    weight_scales: np.ndarray,
    bias: np.ndarray,
    bias_scales: np.ndarray,
    y_params: tuple[float, int],
) -> bytes:
  """`_quantized_conv_model` with the given parameters."""
  builder = tflite_model_builder.ModelBuilder()
  x = builder.add_input(
      "x",
      (1, 4, 4, 2),
      ElementType.INT8,
      quantization_parameters=_Q(x_scale, 0),
  )
  w = builder.add_constant(
      "w", weights, quantization_parameters=_Q(weight_scales, 0, 0)
  )
  b = builder.add_constant(
      "b", bias, quantization_parameters=_Q(bias_scales, 0, 0)
  )
  y = builder.add_output(
      "y", (1, 4, 4, 3), ElementType.INT8, quantization_parameters=_Q(*y_params)
  )
  options = schema_fb.Conv2DOptionsT()
  options.padding = schema_fb.Padding.VALID
  options.strideH = options.strideW = 1
  options.dilationHFactor = options.dilationWFactor = 1
  builder.add_operator("CONV_2D", [x, w, b], [y], options)
  return builder.to_bytes(signature_key="serving_default")


def _quantized_conv_reference(
    x: np.ndarray,
    *,
    x_scale: float,
    weights: np.ndarray,
    weight_scales: np.ndarray,
    bias: np.ndarray,
    bias_scales: np.ndarray,
    y_params: tuple[float, int],
) -> np.ndarray:
  """`_build_quantized_conv`'s 1x1 convolution in float64, quantized once."""
  real_weights = (
      weights.reshape(weights.shape[0], -1)
      * weight_scales.astype(np.float64)[:, None]
  )
  real = (x.astype(np.float64) * x_scale) @ real_weights.T + bias * bias_scales
  y_scale, y_zero_point = y_params
  return quantization.quantize_array(
      real,
      quantization.QuantParams([y_scale], [y_zero_point]),
      ElementType.INT8,
  )


def _run_on_litert_cpu(model_bytes: bytes, x: np.ndarray) -> np.ndarray:
  """Output `y` of `_build_quantized_conv`'s model, from LiteRT's CPU kernels."""
  with compiled_model_lib.CompiledModel.from_buffer(model_bytes) as model:
    inputs, outputs = [], []
    try:
      inputs = model.create_input_buffers(0)
      outputs = model.create_output_buffers(0)
      inputs[0].write(x)
      model.run_by_index(0, inputs, outputs)
      y_shape = (*x.shape[:-1], 3)
      return outputs[0].read(np.prod(y_shape), np.int8).reshape(y_shape)
    finally:
      for buffer in inputs + outputs:
        buffer.destroy()


def _serialized_signature_keys(model_bytes: bytes) -> list[str]:
  """Signature keys stored in a serialized model's flatbuffer."""
  model = schema_fb.Model.GetRootAs(model_bytes, 0)
  return [
      model.SignatureDefs(index).SignatureKey().decode("utf-8")
      for index in range(model.SignatureDefsLength())
  ]


def _declared_keys(model: ir.Model) -> list[str]:
  return [
      signature.key
      for signature in model.signatures
      if not signature.is_placeholder
  ]


def _port(name: str, dims: tuple[int, ...], element_type: int) -> LcaiPort:
  return LcaiPort(name, dims, element_type)


def _containers(model_bytes: bytes) -> list[lcai_writer.ParsedContainer]:
  """The distinct LCAI containers of the `DISPATCH_OP`s of a model."""
  ranges = set()
  for subgraph in ir.Model.load_from_bytes(model_bytes).subgraphs:
    for op in subgraph.ops:
      options = op.dispatch_options() if op.is_dispatch_op else None
      if options is not None:
        ranges.add((options.bytecode_offset, options.bytecode_size))
  return [
      lcai_writer.parse_lcai_container(model_bytes[offset : offset + size])
      for offset, size in sorted(ranges)
  ]


class CompilerTestBase(
    test_common.TestWithTfliteModels, parameterized.TestCase
):

  def load(self, name: str) -> ir.Model:
    return ir.Model.load_from_file(self.get_model_path(name))

  def work_dir(self) -> pathlib.Path:
    return pathlib.Path(self.create_tempdir().full_path) / "work"

  def compile(
      self, model: compiler.ModelInput, **kwargs: Any
  ) -> compiler.CompileResult:
    kwargs.setdefault("options", CompilerOptions())
    kwargs.setdefault("registry", _REGISTRY)
    return compiler.compile_model(model, work_dir=self.work_dir(), **kwargs)

  def extract(
      self, result: compiler.CompileResult
  ) -> op_test_harness.DispatchModel:
    destination = (
        pathlib.Path(self.create_tempdir().full_path) / "restored.aimodel"
    )
    return op_test_harness.extract_dispatch_model(
        result.model_bytes, destination
    )

  def run_functions(
      self,
      result: compiler.CompileResult,
      calls: Mapping[str, Mapping[str, np.ndarray]],
  ) -> dict[str, dict[str, np.ndarray]]:
    return op_test_harness.run_dispatch_model(self.extract(result), calls)

  def assert_dispatch_structure(
      self, result: compiler.CompileResult, expected: Mapping[int, str]
  ) -> ir.Model:
    """Checks dispatch ops, bytecode and build stamp of the reloaded model."""
    model = ir.Model.load_from_bytes(result.model_bytes)
    self.assertEqual(model.build_stamp(), ("Apple", "APPLE_SILICON"))
    found: dict[int, str] = {}
    ranges = set()
    for subgraph in model.subgraphs:
      dispatch_ops = [op for op in subgraph.ops if op.is_dispatch_op]
      if not dispatch_ops:
        continue
      self.assertLen(subgraph.ops, 1)
      (op,) = dispatch_ops
      self.assertEqual(op.custom_code, ir.DISPATCH_OP_CUSTOM_CODE)
      self.assertEqual(op.inputs, subgraph.inputs)
      self.assertEqual(op.outputs, subgraph.outputs)
      options = op.dispatch_options()
      assert options is not None
      found[subgraph.index] = options.name
      ranges.add((options.bytecode_offset, options.bytecode_size))
    self.assertEqual(found, dict(expected))
    ((offset, size),) = ranges
    self.assertEqual(offset % compiler.BYTECODE_ALIGNMENT, 0)
    self.assertEqual(size, result.report.bytecode_size)
    parsed = lcai_writer.parse_lcai_container(
        result.model_bytes[offset : offset + size]
    )
    self.assertEqual(parsed.functions, result.report.functions)
    self.assertIn("metadata.json", {entry.path for entry in parsed.files})
    return model

  def with_signatures(self) -> ir.Model:
    """`multi_subgraph_mul.tflite` with a signature per subgraph.

    Signature input order deliberately differs from subgraph input order.

    Returns:
      The loaded `ir.Model` with `"big"` and `"small"` signatures added.
    """
    model = self.load("multi_subgraph_mul.tflite")
    model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    for key, index, names in (
        ("big", 1, ("lhs", "rhs", "product")),
        ("small", 0, ("a", "b", "p")),
    ):
      subgraph = model.subgraph(index)
      first, second = subgraph.inputs
      model.add_signature(
          key,
          subgraph,
          [(names[0], second), (names[1], first)],
          [(names[2], subgraph.outputs[0])],
      )
    return model


class CompileModelTest(CompilerTestBase):

  def test_add_simple(self):
    result = self.compile(self.get_model_path("add_simple.tflite"))
    expected = (
        LcaiFunction(
            "main",
            [_port("arg0", (2, 2), LcaiElementType.FLOAT32)],
            [_port("tfl.add", (2, 2), LcaiElementType.FLOAT32)],
        ),
    )
    self.assertEqual(result.report.functions, expected)
    self.assert_dispatch_structure(result, {0: "main"})
    # Like every LiteRT serialization, the loader's placeholder signature of a
    # model without signatures is written back; it names the main subgraph.
    self.assertEqual(
        _serialized_signature_keys(result.model_bytes),
        [ir.DEFAULT_SIGNATURE_KEY],
    )

    report = result.report
    self.assertEqual(report.function_names, ("main",))
    (subgraph_report,) = report.subgraphs
    self.assertEqual(subgraph_report.subgraph_index, 0)
    self.assertEqual(subgraph_report.num_ops, 1)
    self.assertEqual(subgraph_report.num_ops_offloaded, 1)
    self.assertEqual(subgraph_report.input_names, ("arg0",))
    self.assertEqual(subgraph_report.output_names, ("tfl.add",))
    self.assertEqual(report.warnings, ())
    self.assertEqual(report.soc_manufacturer, "Apple")
    self.assertEqual(report.soc_model, "APPLE_SILICON")
    self.assertEqual(report.num_composites, 0)
    self.assertEqual(
        report.partition_stats(),
        aot_types.PartitionStats(
            subgraph_stats=[
                aot_types.SubgraphPartitionStats(
                    subgraph_index=0,
                    num_ops_offloaded=1,
                    num_total_ops=1,
                    num_partitions_offloaded=1,
                )
            ]
        ),
    )
    self.assertIn("subgraph 0 -> 'main': 1/1 operators", report.summary())
    self.assertTrue(result.aimodel_path.is_dir())
    self.assertEqual(result.aimodel_path.name, compiler.ASSET_NAME)

    x = np.array([[1.0, -2.5], [3.25, 4.0]], dtype=np.float32)
    outputs = self.run_functions(result, {"main": {"arg0": x}})
    np.testing.assert_allclose(outputs["main"]["tfl.add"], x + x)

  def test_compilation_is_deterministic(self):
    path = self.get_model_path("add_simple.tflite")
    self.assertEqual(
        self.compile(path).model_bytes, self.compile(path).model_bytes
    )

  @parameterized.named_parameters(
      ("bytes", "bytes"),
      ("bytearray", "bytearray"),
      ("memoryview", "memoryview"),
      ("str_path", "str"),
      ("pathlib_path", "path"),
      ("ir_model", "ir"),
  )
  def test_accepts_every_model_form(self, form):
    path = self.get_model_path("add_simple.tflite")
    model: Any = {
        "bytes": path.read_bytes,
        "bytearray": lambda: bytearray(path.read_bytes()),
        "memoryview": lambda: memoryview(path.read_bytes()),
        "str": lambda: str(path),
        "path": lambda: pathlib.Path(path),
        "ir": lambda: ir.Model.load_from_file(path),
    }[form]()
    result = self.compile(model)
    self.assertEqual(result.report.function_names, ("main",))
    self.assert_dispatch_structure(result, {0: "main"})
    if isinstance(model, ir.Model):
      # IR models are consumed by the final serialization.
      self.assertTrue(model.is_serialized)

  def test_fp16_ports(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3), ElementType.FLOAT16)
    bias = builder.add_constant("bias", np.array([0.5, -1.0, 2.0], np.float16))
    y = builder.add_output("y", (2, 3), ElementType.FLOAT16)
    builder.add_operator("ADD", [x, bias], [y], schema_fb.AddOptionsT())
    result = self.compile(builder.to_bytes(signature_key="serving_default"))
    self.assertEqual(
        result.report.functions,
        (
            LcaiFunction(
                "serving_default",
                [_port("x", (2, 3), LcaiElementType.FLOAT16)],
                [_port("y", (2, 3), LcaiElementType.FLOAT16)],
            ),
        ),
    )
    model = self.assert_dispatch_structure(result, {0: "serving_default"})
    (subgraph,) = model.subgraphs
    for tensor in subgraph.inputs + subgraph.outputs:
      self.assertEqual(tensor.element_type, ElementType.FLOAT16)
    (signature,) = model.signatures
    self.assertEqual(signature.key, "serving_default")
    x_data = np.array([[1.0, 2.0, 3.0], [-4.0, 0.25, 8.0]], np.float16)
    outputs = self.run_functions(result, {"serving_default": {"x": x_data}})
    self.assertEqual(outputs["serving_default"]["y"].dtype, np.float16)
    np.testing.assert_array_equal(
        outputs["serving_default"]["y"],
        x_data + np.array([0.5, -1.0, 2.0], np.float16),
    )

  def test_int32_constant_model(self):
    result = self.compile(self.get_model_path("simple_add3d_cst_int32.tflite"))
    (function,) = result.report.functions
    self.assertEqual(
        [port.element_type for port in (*function.inputs, *function.outputs)],
        [LcaiElementType.INT32, LcaiElementType.INT32],
    )
    (input_port,) = function.inputs
    x = np.arange(np.prod(input_port.shape), dtype=np.int32).reshape(
        input_port.shape
    )
    outputs = self.run_functions(result, {function.name: {input_port.name: x}})[
        function.name
    ]
    (output,) = outputs.values()
    self.assertEqual(output.dtype, np.int32)

  def compile_dispatch(
      self, model: compiler.ModelInput, **kwargs: Any
  ) -> op_test_harness.DispatchModel:
    return op_test_harness.compile_dispatch_model(
        model,
        _REGISTRY,
        pathlib.Path(self.create_tempdir().full_path),
        **kwargs,
    )

  def assert_outputs_are_dispatch_results(self, model_bytes: bytes) -> ir.Model:
    """Checks that every subgraph output is a distinct dispatch op result."""
    model = ir.Model.load_from_bytes(model_bytes)
    subgraph = model.subgraph(0)
    (op,) = subgraph.ops
    self.assertTrue(op.is_dispatch_op)
    self.assertEqual(op.outputs, subgraph.outputs)
    self.assertLen(set(subgraph.outputs), len(subgraph.outputs))
    for tensor in subgraph.outputs:
      self.assertFalse(tensor.is_constant)
      self.assertFalse(tensor.is_subgraph_input)
      self.assertEqual(tensor.defining_op, op)
    return model

  def test_constant_output(self):
    dispatch = self.compile_dispatch(
        self.get_model_path("constant_output_tensor.tflite")
    )
    assert dispatch.report is not None
    (function,) = dispatch.report.functions
    self.assertEqual(
        [port.name for port in function.outputs],
        ["normal_output", "constant_output"],
    )
    self.assertEqual(function.outputs[1].shape, (4,))
    model = self.assert_outputs_are_dispatch_results(dispatch.model_bytes)
    self.assertEqual(
        [tensor.name for tensor in model.subgraph(0).outputs],
        ["normal_output", "constant_output"],
    )
    x = np.array([1.5, -2.0], dtype=np.float32)
    outputs = op_test_harness.run_dispatch_model(
        dispatch, {"main": {"input": x}}
    )["main"]
    np.testing.assert_allclose(outputs["normal_output"], x + x)
    np.testing.assert_allclose(outputs["constant_output"], [1.0, 2.0, 3.0, 4.0])

  def _forwarding_model(
      self, outputs: Sequence[str] = ("y", "x", "y")
  ) -> bytes:
    """`y = x + x` with outputs listed by name (forwarded input, repeats)."""
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_tensor("y", (2, 3))
    builder.add_operator("ADD", [x, x], [y], schema_fb.AddOptionsT())
    for name in outputs:
      builder.mark_output({"x": x, "y": y}[name])
    return builder.to_bytes()

  @parameterized.named_parameters(
      ("y_x_y", ("y", "x", "y"), ("y", "x", "y_2")),
      ("y_y_x", ("y", "y", "x"), ("y", "y_1", "x")),
  )
  def test_forwarded_input_and_repeated_outputs(self, outputs, port_names):
    dispatch = self.compile_dispatch(self._forwarding_model(outputs))
    assert dispatch.report is not None
    self.assertEqual(dispatch.report.subgraphs[0].input_names, ("x",))
    self.assertEqual(dispatch.report.subgraphs[0].output_names, port_names)
    (function,) = dispatch.functions
    self.assertEqual(tuple(port.name for port in function.outputs), port_names)
    model = self.assert_outputs_are_dispatch_results(dispatch.model_bytes)
    self.assertEqual(
        tuple(tensor.name for tensor in model.subgraph(0).outputs), outputs
    )
    # The compiled function's ports and the placeholder signature of the
    # compiled model name the repeated output alike.
    placeholder = model.find_signature(ir.DEFAULT_SIGNATURE_KEY)
    self.assertTrue(placeholder.is_placeholder)
    self.assertEqual(tuple(placeholder.output_names), port_names)
    self.assertEqual(placeholder.outputs, model.subgraph(0).outputs)
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    results = op_test_harness.run_dispatch_model(dispatch, {"main": {"x": x}})[
        "main"
    ]
    for name, source in zip(port_names, outputs):
      np.testing.assert_allclose(results[name], x if source == "x" else x + x)

  def test_outputs_sharing_a_tensor_name_follow_the_placeholder_rule(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    for output_name in ("y", "y_2", "y"):
      out = builder.add_output(output_name, (2, 3))
      builder.add_operator("ADD", [x, x], [out], schema_fb.AddOptionsT())
    dispatch = self.compile_dispatch(builder.to_bytes())
    expected_names = ("y", "y_2", "y_2_1")
    assert dispatch.report is not None
    self.assertEqual(dispatch.report.subgraphs[0].output_names, expected_names)
    (function,) = dispatch.functions
    self.assertEqual(
        tuple(port.name for port in function.outputs), expected_names
    )
    model = self.assert_outputs_are_dispatch_results(dispatch.model_bytes)
    placeholder = model.find_signature(ir.DEFAULT_SIGNATURE_KEY)
    self.assertTrue(placeholder.is_placeholder)
    self.assertEqual(tuple(placeholder.output_names), expected_names)

  def test_signature_names_repeated_and_forwarded_outputs(self):
    model = ir.Model.load_from_bytes(self._forwarding_model())
    model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    subgraph = model.subgraph(0)
    (x,) = subgraph.inputs
    y = subgraph.outputs[0]
    model.add_signature(
        "serving",
        subgraph,
        [("in", x)],
        [("sum", y), ("echo", x), ("again", y)],
    )
    self.assertEqual(
        compiler.select_units(model),
        (CompileUnit(0, "serving", ("in",), ("sum", "echo", "again")),),
    )
    dispatch = self.compile_dispatch(model)
    reloaded = self.assert_outputs_are_dispatch_results(dispatch.model_bytes)
    signature = reloaded.find_signature("serving")
    self.assertEqual(signature.output_names, ["sum", "echo", "again"])
    self.assertEqual(signature.outputs, reloaded.subgraph(0).outputs)
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    outputs = op_test_harness.run_dispatch_model(
        dispatch, {"serving": {"in": data}}
    )["serving"]
    np.testing.assert_allclose(outputs["sum"], data + data)
    np.testing.assert_allclose(outputs["echo"], data)
    np.testing.assert_allclose(outputs["again"], data + data)

  def test_same_name_input_and_output_ports_and_passthrough(self):
    # IO1 + IO2: an input port and an output port share the exact same name
    # ('state'), and another output port ('passthrough') is a pure pass-through
    # of a subgraph input with the same name and no producer op.
    builder = tflite_model_builder.ModelBuilder()
    state_in = builder.add_input("state", (2, 3))
    passthrough = builder.add_input("passthrough", (2, 3))
    state_out = builder.add_output("state_next", (2, 3))
    builder.mark_output(passthrough)
    builder.add_operator(
        "ADD", [state_in, passthrough], [state_out], schema_fb.AddOptionsT()
    )
    model = builder.build()
    model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    subgraph = model.subgraph(0)
    model.add_signature(
        "serving_default",
        subgraph,
        [("state", subgraph.inputs[0]), ("passthrough", subgraph.inputs[1])],
        [("state", subgraph.outputs[0]), ("passthrough", subgraph.outputs[1])],
    )
    dispatch = self.compile_dispatch(model)
    reloaded = self.assert_outputs_are_dispatch_results(dispatch.model_bytes)
    sig = reloaded.find_signature("serving_default")
    self.assertEqual(sig.input_names, ["state", "passthrough"])
    self.assertEqual(sig.output_names, ["state", "passthrough"])
    s_val = np.arange(6, dtype=np.float32).reshape(2, 3)
    p_val = np.ones((2, 3), dtype=np.float32) * 2.0
    outputs = op_test_harness.run_dispatch_model(
        dispatch,
        {"serving_default": {"state": s_val, "passthrough": p_val}},
    )["serving_default"]
    np.testing.assert_allclose(outputs["state"], s_val + p_val)
    np.testing.assert_allclose(outputs["passthrough"], p_val)

  def test_decomposition_subgraphs_are_pruned_and_rejected_as_units(self):
    builder = tflite_model_builder.ModelBuilder(subgraph_name="main")
    x = builder.add_input("x", (2, 4))
    scale = builder.add_constant("scale", np.full((4,), 2.0, np.float32))
    y = builder.add_output("y", (2, 4))

    decomp = builder.add_subgraph("custom_decomp")
    dx = decomp.add_input("dx", (2, 4))
    dscale = decomp.add_input("dscale", (4,))
    dy = decomp.add_output("dy", (2, 4))
    decomp.add_operator("MUL", [dx, dscale], [dy], schema_fb.MulOptionsT())

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "test.scale_op", decomp.index
        ),
    )
    model_bytes = builder.to_bytes(signature_key="serving_default")
    ir_model = ir.Model.load_from_bytes(model_bytes)
    with self.assertRaisesRegex(ValueError, "decomposition subgraphs"):
      compiler.select_units(ir_model, subgraph_indices=[1])

    custom_reg = registry.build_registry({
        "STABLEHLO_COMPOSITE:test.scale_op": OpRegistration(
            lambda ctx, op: ca.broadcasting_mul(
                ctx.operand(op, 0), ctx.operand(op, 1)
            )
        )
    })
    with self.assertRaisesRegex(ValueError, "decomposition subgraphs"):
      self.compile(
          model_bytes,
          registry=custom_reg,
          subgraph_indices=[1],
          transforms=(),
      )

    result = self.compile(model_bytes, registry=custom_reg, transforms=())
    reloaded = self.assert_dispatch_structure(result, {0: "serving_default"})
    self.assertLen(reloaded.subgraphs, 1)

  def _composite_and_plain_model(self) -> ir.Model:
    """main (composite on decomposition subgraph 1) and a plain `other`.

    Subgraph 0 `main`: `y = test.scale_op(x, scale)`, decomposed by subgraph 1;
    subgraph 2 `other`: `c = a * b`. The model has no signatures.

    Returns:
      The constructed multi-subgraph `ir.Model`.
    """
    builder = tflite_model_builder.ModelBuilder(subgraph_name="main")
    x = builder.add_input("x", (2, 4))
    scale = builder.add_constant("scale", np.full((4,), 2.0, np.float32))
    y = builder.add_output("y", (2, 4))
    decomp = builder.add_subgraph("custom_decomp")
    dx = decomp.add_input("dx", (2, 4))
    dscale = decomp.add_input("dscale", (4,))
    dy = decomp.add_output("dy", (2, 4))
    decomp.add_operator("MUL", [dx, dscale], [dy], schema_fb.MulOptionsT())
    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "test.scale_op", decomp.index
        ),
    )
    other = builder.add_subgraph("other")
    a = other.add_input("a", (3,))
    b = other.add_input("b", (3,))
    c = other.add_output("c", (3,))
    other.add_operator("MUL", [a, b], [c], schema_fb.MulOptionsT())
    return builder.build()

  def _scale_op_registry(self) -> registry.OpRegistry:
    return registry.build_registry({
        "MUL": OpRegistration(translate_mul),
        "STABLEHLO_COMPOSITE:test.scale_op": OpRegistration(
            lambda ctx, op: ca.broadcasting_mul(
                ctx.operand(op, 0), ctx.operand(op, 1)
            )
        ),
    })

  def test_signature_exposing_a_decomposition_subgraph_is_rejected(self):
    model = self._composite_and_plain_model()
    model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    for key, index in (("main", 0), ("decomp", 1)):
      subgraph = model.subgraph(index)
      model.add_signature(
          key,
          subgraph,
          [(t.name, t) for t in subgraph.inputs],
          [(t.name, t) for t in subgraph.outputs],
      )
    with self.assertRaisesRegex(ValueError, r"Subgraphs \[1\] are .*decomp"):
      compiler.select_units(model)
    with self.assertRaisesRegex(ValueError, r"Subgraphs \[1\] are .*decomp"):
      compiler.select_units(model, signatures=["decomp"])
    units = compiler.select_units(model, signatures=["main"])
    self.assertEqual([unit.subgraph_index for unit in units], [0])

  def test_units_selected_by_index_are_never_pruned(self):
    # Subgraph 2 is not reachable from the main subgraph: pruning
    # unreachable subgraphs would delete it although it was just compiled.
    result = self.compile(
        self._composite_and_plain_model(),
        registry=self._scale_op_registry(),
        subgraph_indices=[0, 2],
        transforms=(),
    )
    reloaded = self.assert_dispatch_structure(result, {0: "main", 2: "other"})
    self.assertLen(reloaded.subgraphs, 3)
    self.assertEqual(
        [s.subgraph_index for s in result.report.subgraphs], [0, 2]
    )
    a = np.arange(3, dtype=np.float32)
    outputs = self.run_functions(result, {"other": {"a": a, "b": a + 1}})
    np.testing.assert_allclose(outputs["other"]["c"], a * (a + 1))

  def test_report_indices_follow_pruned_decomposition_subgraphs(self):
    # Decomposition subgraph 1 precedes compiled subgraph 2; once it is
    # pruned, subgraph 2 is subgraph 1 of the dispatch model.
    model = self._composite_and_plain_model()
    model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    for key, index in (("first", 0), ("second", 2)):
      subgraph = model.subgraph(index)
      model.add_signature(
          key,
          subgraph,
          [(t.name, t) for t in subgraph.inputs],
          [(t.name, t) for t in subgraph.outputs],
      )
    result = self.compile(
        model, registry=self._scale_op_registry(), transforms=()
    )
    reloaded = self.assert_dispatch_structure(
        result, {0: "first", 1: "second"}
    )
    self.assertLen(reloaded.subgraphs, 2)
    self.assertEqual(
        [s.subgraph_index for s in result.report.subgraphs], [0, 1]
    )
    self.assertEqual(
        [
            s.subgraph_index
            for s in result.report.partition_stats().subgraph_stats
        ],
        [0, 1],
    )
    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    a = np.arange(3, dtype=np.float32)
    outputs = self.run_functions(
        result, {"first": {"x": x}, "second": {"a": a, "b": a + 1}}
    )
    np.testing.assert_allclose(outputs["first"]["y"], x * 2.0)
    np.testing.assert_allclose(outputs["second"]["c"], a * (a + 1))

  def test_transforms_run_after_shape_inference(self):
    calls = []

    def rename_output(
        model: ir.Model,
        options: CompilerOptions,
        op_registry: registry.OpRegistry,
    ) -> None:
      self.assertIs(op_registry, _REGISTRY)
      self.assertIsInstance(options, CompilerOptions)
      calls.append("rename")
      model.subgraph(0).outputs[0].set_name("renamed")

    result = self.compile(
        self.get_model_path("add_simple.tflite"), transforms=[rename_output]
    )
    self.assertEqual(calls, ["rename"])
    self.assertEqual(result.report.subgraphs[0].output_names, ("renamed",))


class SignatureTest(CompilerTestBase):

  def test_signatures_name_the_functions_and_ports(self):
    model = self.with_signatures()
    self.assertEqual(
        compiler.select_units(model),
        (
            CompileUnit(0, "small", ("b", "a"), ("p",)),
            CompileUnit(1, "big", ("rhs", "lhs"), ("product",)),
        ),
    )
    result = self.compile(model)
    self.assertEqual(result.report.function_names, ("small", "big"))
    self.assertEqual(
        [
            (f.name, [p.name for p in f.inputs], [p.name for p in f.outputs])
            for f in result.report.functions
        ],
        [("small", ["b", "a"], ["p"]), ("big", ["rhs", "lhs"], ["product"])],
    )
    reloaded = self.assert_dispatch_structure(result, {0: "small", 1: "big"})
    self.assertEqual(
        sorted(_declared_keys(reloaded)),
        ["big", "small"],
    )
    self.assertCountEqual(
        _serialized_signature_keys(result.model_bytes), ["big", "small"]
    )
    for signature in reloaded.signatures:
      subgraph = signature.subgraph
      self.assertCountEqual(signature.inputs, subgraph.inputs)
      self.assertCountEqual(signature.outputs, subgraph.outputs)
    small = reloaded.find_signature("small")
    self.assertEqual(
        dict(zip(small.input_names, small.inputs)),
        {"a": small.subgraph.inputs[1], "b": small.subgraph.inputs[0]},
    )
    a = np.full((2, 2), 3.0, dtype=np.float32)
    b = np.full((2, 2), 0.5, dtype=np.float32)
    big = np.arange(16, dtype=np.float32).reshape(4, 4)
    outputs = self.run_functions(
        result, {"small": {"a": a, "b": b}, "big": {"lhs": big, "rhs": big}}
    )
    np.testing.assert_allclose(outputs["small"]["p"], a * b)
    np.testing.assert_allclose(outputs["big"]["product"], big * big)

  def test_signature_filter_leaves_other_subgraphs_untouched(self):
    result = self.compile(self.with_signatures(), signatures=["big"])
    self.assertEqual(result.report.function_names, ("big",))
    reloaded = self.assert_dispatch_structure(result, {1: "big"})
    untouched = reloaded.subgraph(0)
    self.assertEqual([op.code for op in untouched.ops], [ir.OpCode.MUL])
    self.assertEqual(reloaded.find_signature("small").subgraph, untouched)

  def test_two_signatures_aliasing_one_subgraph_compile_to_one_function(self):
    model = self.load("multi_subgraph_mul.tflite")
    model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    subgraph = model.subgraph(0)
    first, second = subgraph.inputs
    (output,) = subgraph.outputs
    model.add_signature(
        "one", subgraph, [("l", first), ("r", second)], [("o", output)]
    )
    model.add_signature(
        "two", subgraph, [("y", second), ("x", first)], [("z", output)]
    )
    # One unit, named after the subgraph with tensor-name ports: neither
    # signature's naming wins.
    expected = (CompileUnit(0, "main", ("arg0", "arg1"), ("tfl.mul",)),)
    self.assertEqual(compiler.select_units(model), expected)
    self.assertEqual(
        compiler.select_units(model, signatures=["two", "one"]), expected
    )
    result = self.compile(model)
    reloaded = self.assert_dispatch_structure(result, {0: "main"})
    self.assertEqual(_declared_keys(reloaded), ["one", "two"])
    for signature in reloaded.signatures:
      self.assertEqual(signature.subgraph.index, 0)
    a = np.full((2, 2), 3.0, dtype=np.float32)
    b = np.full((2, 2), 0.5, dtype=np.float32)
    outputs = self.run_functions(result, {"main": {"arg0": a, "arg1": b}})
    np.testing.assert_allclose(outputs["main"]["tfl.mul"], a * b)

  def test_reverse_signature_model(self):
    result = self.compile(self.get_model_path("reverse_signature_model.tflite"))
    self.assertEqual(result.report.function_names, ("serving_default",))
    (function,) = result.report.functions
    # Ports follow subgraph input/output order, (y, x) and (sum, prod) here,
    # and take their names from the signature by tensor.
    self.assertEqual([p.name for p in function.inputs], ["y", "x"])
    self.assertEqual([p.name for p in function.outputs], ["sum", "prod"])
    x = np.arange(8, dtype=np.float32).reshape(1, 8)
    y = np.full((1, 8), 2.0, dtype=np.float32)
    outputs = self.run_functions(result, {"serving_default": {"x": x, "y": y}})
    np.testing.assert_allclose(outputs["serving_default"]["sum"], x + y)
    np.testing.assert_allclose(outputs["serving_default"]["prod"], x * y)

  def test_subgraph_indices_compile_several_functions_into_one_bundle(self):
    result = self.compile(
        self.get_model_path("multi_subgraph_mul.tflite"),
        subgraph_indices=[1, 0],
    )
    self.assertEqual(result.report.function_names, ("main", "func1"))
    self.assert_dispatch_structure(result, {0: "main", 1: "func1"})
    self.assertEqual(
        [
            s.subgraph_index
            for s in result.report.partition_stats().subgraph_stats
        ],
        [0, 1],
    )
    small = np.arange(4, dtype=np.float32).reshape(2, 2)
    big = np.arange(16, dtype=np.float32).reshape(4, 4)
    outputs = self.run_functions(
        result,
        {
            "main": {"arg0": small, "arg1": small + 1},
            "func1": {"func1_arg0": big, "func1_arg1": big - 1},
        },
    )
    np.testing.assert_allclose(outputs["main"]["tfl.mul"], small * (small + 1))
    np.testing.assert_allclose(outputs["func1"]["tfl.mul1"], big * (big - 1))


class NamingTest(CompilerTestBase):

  def test_default_unit_without_signatures_is_the_main_subgraph(self):
    model = self.load("multi_subgraph_mul.tflite")
    self.assertEqual(
        compiler.select_units(model),
        (CompileUnit(0, "main", ("arg0", "arg1"), ("tfl.mul",)),),
    )
    model.subgraph(0).set_name("")
    model.subgraph(0).inputs[0].set_name("")
    self.assertEqual(
        compiler.select_units(model),
        (CompileUnit(0, "subgraph_0", ("input_0", "arg1"), ("tfl.mul",)),),
    )
    model.subgraph(0).inputs[0].set_name("arg1")
    with self.assertRaisesRegex(ValueError, "duplicate input names"):
      compiler.select_units(model)

  def test_function_names_are_made_unique_deterministically(self):
    model = self.load("multi_subgraph_mul_2.tflite")
    for index, name in enumerate(["main", "main", "main_1", "other"]):
      model.subgraph(index).set_name(name)
    units = compiler.select_units(model, subgraph_indices=[3, 2, 1, 0])
    self.assertEqual(
        [unit.function_name for unit in units],
        ["main_0", "main_1_1", "main_1", "other"],
    )

  def test_functions_never_collide_with_composite_symbols(self):
    # Lowering COS creates the composite `cos_helper_0`, which is also the
    # (reserved) name of the function: the composite is renamed around it.
    model = self.load("cos_mul.tflite")
    model.subgraph(0).set_name("cos_helper_0")
    result = self.compile(
        model, registry=_COMPOSITE_REGISTRY, subgraph_indices=[0]
    )
    self.assertEqual(result.report.function_names, ("cos_helper_0",))
    self.assertEqual(result.report.num_composites, 1)
    self.assertEqual(
        result.report.warnings, ("COS is lowered through a composite",)
    )
    self.assertIn("warning: COS is lowered", result.report.summary())
    self.assert_dispatch_structure(result, {0: "cos_helper_0"})
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 100, 32, 2), dtype=np.float32)
    y = rng.standard_normal((8, 100, 1, 2), dtype=np.float32)
    outputs = self.run_functions(
        result, {"cos_helper_0": {"arg0": x, "arg1": y}}
    )
    np.testing.assert_allclose(
        outputs["cos_helper_0"]["tfl.mul"], x * np.cos(y), rtol=1e-5, atol=1e-6
    )


class DefaultTransformsTest(CompilerTestBase):

  def test_quantized_convolution_matches_litert_cpu(self):
    model_bytes = _quantized_conv_model()
    dispatch = op_test_harness.compile_dispatch_model(
        model_bytes,
        all_ops.default_registry(),
        pathlib.Path(self.create_tempdir().full_path),
    )
    assert dispatch.report is not None
    # The precision and layout passes ran: the quantized NHWC convolution
    # became DEQUANTIZE / NCHW CONV_2D / QUANTIZE with explicit transposes.
    self.assertEqual(dispatch.report.subgraphs[0].num_ops, 7)
    (function,) = dispatch.functions
    self.assertEqual(
        function,
        LcaiFunction(
            "serving_default",
            [_port("x", (1, 4, 4, 2), LcaiElementType.INT8)],
            [_port("y", (1, 4, 4, 3), LcaiElementType.INT8)],
        ),
    )
    rng = np.random.default_rng(3)
    x = rng.integers(-12, 13, size=(1, 4, 4, 2), dtype=np.int8)
    outputs = op_test_harness.run_dispatch_model(
        dispatch, {"serving_default": {"x": x}}
    )["serving_default"]

    expected = _run_on_litert_cpu(model_bytes, x)
    self.assertEqual(outputs["y"].dtype, np.int8)
    self.assertGreater(len(np.unique(expected)), 4)
    op_test_harness.assert_arrays_close(
        outputs["y"], expected, op_test_harness.QUANTIZED_TOLERANCE, name="y"
    )

    # The same model in the float domain, quantized once at the end, agrees
    # with both (LiteRT's reference semantics up to rounding).
    reference = _quantized_conv_reference(x, **_QUANTIZED_CONV)
    op_test_harness.assert_arrays_close(
        outputs["y"], reference, op_test_harness.QUANTIZED_TOLERANCE, name="y"
    )

  def test_no_transforms_leaves_the_quantized_model_unlowerable(self):
    with self.assertRaisesRegex(
        lowering.QuantizedOperandError, r"CONV_2D: input 0 .* is quantized"
    ):
      op_test_harness.compile_dispatch_model(
          _quantized_conv_model(),
          all_ops.default_registry(),
          pathlib.Path(self.create_tempdir().full_path),
          transforms=(),
      )

  def test_default_is_the_default_pipeline(self):
    calls = []

    def record(
        model: ir.Model,
        options: CompilerOptions,
        op_registry: registry.OpRegistry,
    ) -> None:
      del model, options, op_registry
      calls.append("custom")

    self.compile(self.get_model_path("add_simple.tflite"), transforms=[record])
    self.assertEqual(calls, ["custom"])
    self.assertLen(defaults.default_transforms(), 4)


class Fp32OutputsTest(CompilerTestBase):
  """FP32 outputs of a float16 graph are cast after the dispatch op."""

  def _fp32_add(self) -> bytes:
    """x (float32) + constant -> y (float32)."""
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    bias = builder.add_constant("bias", np.array([0.5, -1.0, 2.0], np.float32))
    y = builder.add_output("y", (2, 3))
    builder.add_operator("ADD", [x, bias], [y], schema_fb.AddOptionsT())
    return builder.to_bytes(signature_key="serving_default")

  def test_host_cast_returns_float16_from_coreai_and_float32_to_callers(self):
    result = self.compile(
        self._fp32_add(),
        options=CompilerOptions(precision=options_lib.Precision.FP16),
        registry=None,
    )

    (function,) = result.report.functions
    self.assertEqual(
        [port.element_type for port in function.inputs],
        [LcaiElementType.FLOAT32],
    )  # Inputs keep their float32 type.
    self.assertEqual(
        function.outputs, (_port("y", (2, 3), LcaiElementType.FLOAT16),)
    )
    model = ir.Model.load_from_bytes(result.model_bytes)
    (subgraph,) = model.subgraphs
    dispatch, cast = subgraph.ops
    self.assertTrue(dispatch.is_dispatch_op)
    self.assertEqual(cast.code, ir.OpCode.CAST)
    self.assertEqual(cast.inputs, dispatch.outputs)
    self.assertEqual(dispatch.outputs[0].element_type, ElementType.FLOAT16)
    (output,) = subgraph.outputs
    self.assertEqual(output, cast.outputs[0])
    self.assertEqual(output.element_type, ElementType.FLOAT32)
    self.assertEqual(output.name, "y")
    (signature,) = model.signatures
    self.assertEqual(signature.output_names, ["y"])
    self.assertEqual(signature.outputs, [output])
    (report,) = result.report.subgraphs
    self.assertEqual(report.num_ops, report.num_ops_offloaded + 1)

    x = np.array([[1.0, 2.0, 3.0], [-4.0, 0.25, 8.0]], np.float32)
    outputs = self.run_functions(result, {"serving_default": {"x": x}})
    y = outputs["serving_default"]["y"]
    self.assertEqual(y.dtype, np.float16)
    np.testing.assert_allclose(y, x + [0.5, -1.0, 2.0], rtol=1e-3)

  def test_in_graph_keeps_float32_outputs_inside_coreai(self):
    result = self.compile(
        self._fp32_add(),
        options=CompilerOptions(
            precision=options_lib.Precision.FP16,
            fp32_outputs=options_lib.Fp32Outputs.IN_GRAPH,
        ),
        registry=None,
    )
    (function,) = result.report.functions
    self.assertEqual(
        function.outputs, (_port("y", (2, 3), LcaiElementType.FLOAT32),)
    )
    self.assert_dispatch_structure(result, {0: "serving_default"})

  def _assert_host_cast_ports(
      self, result: compiler.CompileResult, names: Sequence[str]
  ) -> ir.Subgraph:
    """Checks float16 function ports, float32 model ports and host CASTs."""
    (function,) = result.report.functions
    self.assertEqual(
        [(port.name, port.element_type) for port in function.outputs],
        [(name, LcaiElementType.FLOAT16) for name in names],
    )
    model = ir.Model.load_from_bytes(result.model_bytes)
    (subgraph,) = model.subgraphs
    dispatch, *casts = subgraph.ops
    self.assertTrue(dispatch.is_dispatch_op)
    self.assertLen(casts, len(names))
    for cast, value, output in zip(
        casts, dispatch.outputs, subgraph.outputs, strict=True
    ):
      self.assertEqual(cast.code, ir.OpCode.CAST)
      self.assertEqual(cast.inputs, [value])
      self.assertEqual(cast.outputs, [output])
      self.assertEqual(value.element_type, ElementType.FLOAT16)
      self.assertEqual(output.element_type, ElementType.FLOAT32)
    for signature in model.signatures:
      self.assertEqual(signature.outputs, subgraph.outputs)
    return subgraph

  def test_host_cast_covers_nchw_spatial_outputs(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 3))
    y = builder.add_output("y", (1, 2, 2, 3))
    options = schema_fb.Pool2DOptionsT()
    options.filterHeight = options.filterWidth = 2
    options.strideH = options.strideW = 2
    options.padding = schema_fb.Padding.VALID
    builder.add_operator("MAX_POOL_2D", [x], [y], options)
    result = self.compile(
        builder.to_bytes(signature_key="serving_default"),
        options=CompilerOptions(precision=options_lib.Precision.FP16),
        registry=None,
    )

    self._assert_host_cast_ports(result, ["y"])
    x_data = np.arange(48, dtype=np.float32).reshape(1, 4, 4, 3)
    outputs = self.run_functions(result, {"serving_default": {"x": x_data}})
    expected = x_data.reshape(1, 2, 2, 2, 2, 3).max(axis=(2, 4))
    np.testing.assert_array_equal(outputs["serving_default"]["y"], expected)

  def test_host_cast_covers_outputs_consumed_in_the_graph(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    bias = builder.add_constant("bias", np.array([0.5, -1.0, 2.0], np.float32))
    h = builder.add_output("h", (2, 3))
    z = builder.add_output("z", (2, 3))
    builder.add_operator("ADD", [x, bias], [h], schema_fb.AddOptionsT())
    builder.add_operator("ADD", [h, bias], [z], schema_fb.AddOptionsT())
    result = self.compile(
        builder.to_bytes(signature_key="serving_default"),
        options=CompilerOptions(precision=options_lib.Precision.FP16),
        registry=None,
    )

    self._assert_host_cast_ports(result, ["h", "z"])
    x_data = np.array([[1.0, 2.0, 3.0], [-4.0, 0.25, 8.0]], np.float32)
    outputs = self.run_functions(result, {"serving_default": {"x": x_data}})
    b = np.array([0.5, -1.0, 2.0], np.float32)
    np.testing.assert_allclose(outputs["serving_default"]["h"], x_data + b)
    np.testing.assert_allclose(outputs["serving_default"]["z"], x_data + 2 * b)

  def test_host_cast_covers_repeated_output_ports(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    bias = builder.add_constant("bias", np.array([0.5, -1.0, 2.0], np.float32))
    y = builder.add_tensor("y", (2, 3))
    builder.add_operator("ADD", [x, bias], [y], schema_fb.AddOptionsT())
    builder.mark_output(y)
    builder.mark_output(y)
    result = self.compile(
        builder.to_bytes(),
        options=CompilerOptions(precision=options_lib.Precision.FP16),
        registry=None,
    )

    subgraph = self._assert_host_cast_ports(result, ["y", "y_1"])
    self.assertEqual(
        [output.element_type for output in subgraph.outputs],
        [ElementType.FLOAT32, ElementType.FLOAT32],
    )
    x_data = np.array([[1.0, 2.0, 3.0], [-4.0, 0.25, 8.0]], np.float32)
    outputs = self.run_functions(result, {"main": {"x": x_data}})["main"]
    b = np.array([0.5, -1.0, 2.0], np.float32)
    np.testing.assert_allclose(outputs["y"], x_data + b)
    np.testing.assert_allclose(outputs["y_1"], x_data + b)

  def test_float32_precision_has_no_host_cast(self):
    result = self.compile(self._fp32_add())
    (function,) = result.report.functions
    self.assertEqual(
        function.outputs, (_port("y", (2, 3), LcaiElementType.FLOAT32),)
    )
    self.assert_dispatch_structure(result, {0: "serving_default"})


class HostCastInputsTest(CompilerTestBase):
  """`host_cast_fp32_inputs` only detaches casts under FP16 + PRESERVE I/O."""

  def _bool_equal_model(self) -> bytes:
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("flag", (2,), ElementType.BOOL)
    y = builder.add_output("out", (2,), ElementType.BOOL)
    builder.add_operator("EQUAL", [x, x], [y])
    return builder.to_bytes(signature_key="serving_default")

  @parameterized.named_parameters(
      (
          "fp32_precision",
          CompilerOptions(
              precision=options_lib.Precision.PRESERVE,
              host_cast_fp32_inputs=True,
          ),
      ),
      (
          "fp16_io_dtype",
          CompilerOptions(
              precision=options_lib.Precision.FP16,
              io_dtype=options_lib.IoDType.FP16,
              host_cast_fp32_inputs=True,
          ),
      ),
  )
  def test_host_cast_inputs_disabled_without_fp16_preserve_io(self, options):
    result = self.compile(
        self._bool_equal_model(),
        options=options,
        registry=None,
    )
    (function,) = result.report.functions
    self.assertEqual(
        function.inputs, (_port("flag", (2,), LcaiElementType.BOOL),)
    )
    self.assert_dispatch_structure(result, {0: "serving_default"})

  def test_detach_input_cast_accepts_internal_fp32_to_fp16_cast(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2,), ElementType.FLOAT32)
    x_f16 = builder.add_tensor("x_f16", (2,), ElementType.FLOAT16)
    y = builder.add_output("y", (2,), ElementType.FLOAT16)
    builder.add_operator("CAST", [x], [x_f16], schema_fb.CastOptionsT())
    builder.add_operator("ADD", [x_f16, x_f16], [y], schema_fb.AddOptionsT())
    subgraph = builder.build().subgraph(0)
    cast_op = subgraph.ops[0]
    inp = subgraph.inputs[0]
    # pylint: disable=protected-access
    self.assertTrue(compiler._is_detachable_fp32_to_fp16_cast(cast_op))
    self.assertEqual(compiler._detach_input_cast(inp), ElementType.FLOAT32)
    # pylint: enable=protected-access
    self.assertEqual(inp.element_type, ElementType.FLOAT16)
    self.assertEqual([op.code for op in subgraph.ops], [ir.OpCode.ADD])

  def test_detach_input_cast_rejects_non_fp16_cast(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2,), ElementType.FLOAT32)
    x_i32 = builder.add_tensor("x_i32", (2,), ElementType.INT32)
    y = builder.add_output("y", (2,), ElementType.INT32)
    builder.add_operator("CAST", [x], [x_i32], schema_fb.CastOptionsT())
    builder.add_operator("ADD", [x_i32, x_i32], [y], schema_fb.AddOptionsT())
    subgraph = builder.build().subgraph(0)
    cast_op = subgraph.ops[0]
    inp = subgraph.inputs[0]
    # pylint: disable=protected-access
    self.assertFalse(compiler._is_detachable_fp32_to_fp16_cast(cast_op))
    self.assertIsNone(compiler._detach_input_cast(inp))
    # pylint: enable=protected-access
    self.assertEqual(inp.element_type, ElementType.FLOAT32)
    self.assertEqual(
        [op.code for op in subgraph.ops], [ir.OpCode.CAST, ir.OpCode.ADD]
    )

  def test_detach_input_cast_rejects_cast_output_that_is_subgraph_output(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2,), ElementType.FLOAT32)
    y = builder.add_output("y", (2,), ElementType.FLOAT16)
    builder.add_operator("CAST", [x], [y], schema_fb.CastOptionsT())
    subgraph = builder.build().subgraph(0)
    cast_op = subgraph.ops[0]
    inp = subgraph.inputs[0]
    # pylint: disable=protected-access
    self.assertFalse(compiler._is_detachable_fp32_to_fp16_cast(cast_op))
    self.assertIsNone(compiler._detach_input_cast(inp))
    # pylint: enable=protected-access
    self.assertEqual(inp.element_type, ElementType.FLOAT32)
    self.assertEqual([op.code for op in subgraph.ops], [ir.OpCode.CAST])


class DefaultRegistryTest(CompilerTestBase):

  def test_default_registry_is_every_operator_family(self):
    seen = []

    def record(
        model: ir.Model,
        options: CompilerOptions,
        op_registry: registry.OpRegistry,
    ) -> None:
      del model, options
      seen.append(set(op_registry))

    compiler.compile_model(
        self.get_model_path("add_simple.tflite"),
        options=CompilerOptions(),
        work_dir=self.work_dir(),
        transforms=[record],
    )
    self.assertEqual(seen, [set(all_ops.default_registry())])
    self.assertLessEqual(set(shape.REGISTRATIONS), seen[0])

  def test_fp16_quantized_convolution_with_a_wide_bias(self):
    # Bias codes beyond float16's range with scales x_scale * w_scale below its
    # normal range, as in real quantized models.
    x_scale = 0.002
    weight_scales = np.array([5e-4, 1e-3, 2.5e-4], np.float32)
    model_bytes = _build_quantized_conv(
        x_scale=x_scale,
        weights=np.array([[40, -60], [90, 20], [-127, 70]], np.int8).reshape(
            3, 1, 1, 2
        ),
        weight_scales=weight_scales,
        bias=np.array([150000, -100000, 400000], np.int32),
        bias_scales=weight_scales * np.float32(x_scale),
        y_params=(0.005, 0),
    )
    result = compiler.compile_model(
        model_bytes,
        options=CompilerOptions(precision=options_lib.Precision.FP16),
        work_dir=self.work_dir(),
    )
    x = np.random.default_rng(7).integers(-100, 101, (1, 4, 4, 2), np.int8)
    outputs = self.run_functions(result, {"serving_default": {"x": x}})
    expected = _run_on_litert_cpu(model_bytes, x)
    self.assertGreater(len(np.unique(expected)), 4)
    op_test_harness.assert_arrays_close(
        outputs["serving_default"]["y"],
        expected,
        op_test_harness.QUANTIZED_TOLERANCE,
        name="y",
    )

  def test_composites_added_by_transforms_are_pruned(self):
    # An unfused last-axis RMSNorm: the default transforms fold it into an
    # `odml.rms_norm` composite with a decomposition subgraph of its own, which
    # must not survive in the dispatch model.
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (1, 4, 8))
    squared = builder.add_tensor("squared", (1, 4, 8))
    builder.add_operator("MUL", [x, x], [squared], schema_fb.MulOptionsT())
    axis = builder.add_constant("axis", np.array([-1], np.int32))
    variance = builder.add_tensor("variance", (1, 4, 1))
    reducer = schema_fb.ReducerOptionsT()
    reducer.keepDims = True
    builder.add_operator("MEAN", [squared, axis], [variance], reducer)
    eps = builder.add_constant("eps", np.array(1e-6, np.float32))
    shifted = builder.add_tensor("shifted", (1, 4, 1))
    builder.add_operator(
        "ADD", [variance, eps], [shifted], schema_fb.AddOptionsT()
    )
    inverse = builder.add_tensor("inverse", (1, 4, 1))
    builder.add_operator("RSQRT", [shifted], [inverse])
    y = builder.add_output("y", (1, 4, 8))
    builder.add_operator("MUL", [x, inverse], [y], schema_fb.MulOptionsT())
    model_bytes = builder.to_bytes(signature_key="serving_default")

    result = compiler.compile_model(
        model_bytes, options=CompilerOptions(), work_dir=self.work_dir()
    )
    self.assertEqual(result.report.num_composites, 1)
    model = ir.Model.load_from_bytes(result.model_bytes)
    (subgraph,) = model.subgraphs
    (op,) = subgraph.ops
    self.assertTrue(op.is_dispatch_op)
    data = np.random.default_rng(3).standard_normal((1, 4, 8))
    data = data.astype(np.float32)
    outputs = self.run_functions(result, {"serving_default": {"x": data}})
    expected = data / np.sqrt(np.mean(data * data, -1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(
        outputs["serving_default"]["y"], expected, rtol=1e-4, atol=1e-5
    )


class ElementTypeTest(parameterized.TestCase):

  @parameterized.parameters(sorted(aimodel_manifest.ELEMENT_TYPES.items()))
  def test_bindable_types_map_by_name(self, coreai_name, lcai_value):
    element_type = _COREAI_NAMES[coreai_name]
    self.assertEqual(compiler.lcai_element_type(element_type), lcai_value)

  def test_values_differ_from_litert_numbering(self):
    # FLOAT32 is 1 in LiteRT but 0 in TFLite/LCAI: a numeric cast is wrong.
    self.assertEqual(
        compiler.lcai_element_type(ElementType.FLOAT32), LcaiElementType.FLOAT32
    )
    self.assertNotEqual(int(ElementType.FLOAT32), LcaiElementType.FLOAT32)

  def test_unbindable_and_unknown_types(self):
    self.assertEqual(
        compiler.lcai_element_type(ElementType.INT4), LcaiElementType.INT4
    )
    self.assertNotIn(LcaiElementType.INT4, compiler.BINDABLE_ELEMENT_TYPES)
    with self.assertRaisesRegex(
        compiler.UnsupportedPortError, "FLOAT64 has no LCAI counterpart"
    ):
      compiler.lcai_element_type(ElementType.FLOAT64)


class ErrorTest(CompilerTestBase):

  def test_unsupported_operator_fails_before_compiling(self):
    work_dir = self.work_dir()
    with self.assertRaisesRegex(
        lowering.UnsupportedOpError, r"Operator 0 \(ABS\) of graph 'main'"
    ) as caught:
      compiler.compile_model(
          self.get_model_path("simple_abs_op.tflite"),
          options=CompilerOptions(),
          registry=_REGISTRY,
          work_dir=work_dir,
      )
    self.assertEqual(caught.exception.operator, "ABS")
    self.assertFalse((work_dir / compiler.ASSET_NAME).exists())

  def test_unsupported_operator_in_a_later_unit_fails_before_compiling(self):
    builder = tflite_model_builder.ModelBuilder(subgraph_name="main")
    x = builder.add_input("x", (2,))
    builder.add_operator(
        "MUL", [x, x], [builder.add_output("y", (2,))], schema_fb.MulOptionsT()
    )
    second = builder.add_subgraph("func1")
    sx = second.add_input("sx", (2,))
    second.add_operator("ABS", [sx], [second.add_output("sy", (2,))])

    lowered = []

    def recording_mul(ctx: LoweringContext, op: ir.Op) -> Value:
      lowered.append(op)
      return translate_mul(ctx, op)

    ops = registry.build_registry({"MUL": OpRegistration(recording_mul)})
    work_dir = self.work_dir()
    with self.assertRaises(lowering.UnsupportedOpError) as caught:
      compiler.compile_model(
          builder.to_bytes(),
          options=CompilerOptions(),
          registry=ops,
          work_dir=work_dir,
          subgraph_indices=[0, 1],
      )
    self.assertEqual(caught.exception.graph_name, "func1")
    self.assertEqual(caught.exception.operator, "ABS")
    self.assertEmpty(lowered)
    self.assertFalse((work_dir / compiler.ASSET_NAME).exists())

  def test_invalid_lcai_names_fail_before_compiling(self):
    long_name = "x" * 256
    for input_name, signature_key in (("x", long_name), (long_name, None)):
      builder = tflite_model_builder.ModelBuilder()
      x = builder.add_input(input_name, (2,))
      y = builder.add_output("y", (2,))
      builder.add_operator("ADD", [x, x], [y], schema_fb.AddOptionsT())
      work_dir = self.work_dir()
      with self.assertRaisesRegex(ValueError, r"Function '.*': .*255"):
        compiler.compile_model(
            builder.to_bytes(signature_key=signature_key),
            options=CompilerOptions(),
            registry=_REGISTRY,
            work_dir=work_dir,
        )
      self.assertFalse((work_dir / compiler.ASSET_NAME).exists())

  def test_unbindable_port_type_fails_before_compiling(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("flag", (2,), ElementType.INT4)
    y = builder.add_output("same", (2,), ElementType.INT4)
    builder.add_operator("ADD", [x, x], [y])
    work_dir = self.work_dir()
    ops = registry.build_registry({"ADD": OpRegistration(translate_add)})
    with self.assertRaisesRegex(
        compiler.UnsupportedPortError,
        r"Input 'flag' \(tensor 0 \('flag'\)\) of function 'main' has element"
        r" type INT4, which the CoreAI dispatch runtime cannot bind; .*FLOAT16",
    ):
      compiler.compile_model(
          builder.to_bytes(),
          options=CompilerOptions(),
          registry=ops,
          work_dir=work_dir,
      )
    self.assertFalse((work_dir / compiler.ASSET_NAME).exists())

  def test_bool_port_compiles_and_runs(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("flag", (2,), ElementType.BOOL)
    y = builder.add_output("out", (2,), ElementType.BOOL)
    builder.add_operator("EQUAL", [x, x], [y])
    ops = registry.build_registry({
        "EQUAL": OpRegistration(
            lambda ctx, op: ca.broadcasting_equal(
                ctx.operand(op, 0), ctx.operand(op, 1)
            )
        )
    })
    result = compiler.compile_model(
        builder.to_bytes(),
        options=CompilerOptions(),
        registry=ops,
        work_dir=self.work_dir(),
    )
    flag = np.array([True, False], dtype=np.bool_)
    outputs = self.run_functions(result, {"main": {"flag": flag}})
    np.testing.assert_array_equal(
        outputs["main"]["out"], np.array([True, True], dtype=np.bool_)
    )

  def test_rank_0_bool_input_port_fails_before_compiling(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("flag", (), ElementType.BOOL)
    y = builder.add_output("out", (), ElementType.BOOL)
    builder.add_operator("EQUAL", [x, x], [y])
    ops = registry.build_registry({
        "EQUAL": OpRegistration(
            lambda ctx, op: ca.broadcasting_equal(
                ctx.operand(op, 0), ctx.operand(op, 1)
            )
        )
    })
    with self.assertRaisesRegex(
        compiler.UnsupportedPortError, r"rank-0 \(scalar\) BOOL input"
    ):
      compiler.compile_model(
          builder.to_bytes(),
          options=CompilerOptions(),
          registry=ops,
          work_dir=self.work_dir(),
      )

  def test_dynamic_port_fails_before_compiling(self):
    with self.assertRaisesRegex(
        compiler.UnsupportedPortError, r"dynamic shape \(-1"
    ):
      self.compile(self.get_model_path("dynamic_add_model.tflite"))

  def test_invalid_options(self):
    bad_options: Any = {"precision": "fp16"}
    with self.assertRaisesRegex(TypeError, "options must be a CompilerOptions"):
      self.compile(
          self.get_model_path("add_simple.tflite"), options=bad_options
      )

  def test_invalid_model(self):
    not_a_model: Any = 42
    with self.assertRaisesRegex(TypeError, "model must be"):
      compiler.load_model(not_a_model)

  def test_selector_errors(self):
    plain = self.load("multi_subgraph_mul.tflite")
    with self.assertRaisesRegex(ValueError, "no signatures"):
      compiler.select_units(plain, signatures=["main"])
    with self.assertRaisesRegex(ValueError, "not both"):
      compiler.select_units(plain, signatures=["x"], subgraph_indices=[0])
    with self.assertRaisesRegex(ValueError, "out of range"):
      compiler.select_units(plain, subgraph_indices=[2])
    with self.assertRaisesRegex(ValueError, "must be unique"):
      compiler.select_units(plain, subgraph_indices=[0, 0])
    with self.assertRaisesRegex(ValueError, "At least one subgraph"):
      compiler.select_units(plain, subgraph_indices=[])
    signed = self.with_signatures()
    with self.assertRaisesRegex(ValueError, r"Unknown signatures \['nope'\]"):
      compiler.select_units(signed, signatures=["nope"])
    with self.assertRaisesRegex(ValueError, "must be unique"):
      compiler.select_units(signed, signatures=["big", "big"])
    with self.assertRaisesRegex(ValueError, "At least one signature"):
      compiler.select_units(signed, signatures=[])
    with self.assertRaisesRegex(ValueError, "no subgraphs"):
      compiler.select_units(ir.Model.create())

  def test_manifest_mismatch_is_an_internal_error(self):
    expected = [
        LcaiFunction(
            "main",
            [_port("x", (2,), LcaiElementType.FLOAT32)],
            [_port("y", (2,), LcaiElementType.FLOAT32)],
        )
    ]
    compiler.check_manifest(expected, expected, pathlib.Path("model.aimodel"))
    for actual in (
        [
            LcaiFunction(
                "main",
                [_port("x", (3,), LcaiElementType.FLOAT32)],
                [_port("y", (2,), LcaiElementType.FLOAT32)],
            )
        ],
        [
            LcaiFunction(
                "main",
                [_port("x", (2,), LcaiElementType.FLOAT16)],
                [_port("y", (2,), LcaiElementType.FLOAT32)],
            )
        ],
        [
            LcaiFunction(
                "main",
                [_port("z", (2,), LcaiElementType.FLOAT32)],
                [_port("y", (2,), LcaiElementType.FLOAT32)],
            )
        ],
        [
            LcaiFunction(
                "other",
                [_port("x", (2,), LcaiElementType.FLOAT32)],
                [_port("y", (2,), LcaiElementType.FLOAT32)],
            )
        ],
    ):
      with self.assertRaisesRegex(
          compiler.ManifestMismatchError, "Internal error"
      ):
        compiler.check_manifest(actual, expected, pathlib.Path("model.aimodel"))


class DeviceCompilationTest(CompilerTestBase):
  """`compile_model` with `soc_model`, using the fake `coreai-build`."""

  def setUp(self):
    super().setUp()
    self.fake = fake_coreai_build.write_fake_coreai_build(
        pathlib.Path(self.create_tempdir())
    )
    self.enter_context(fake_coreai_build.use_fake_coreai_build(self.fake))

  def compile_add(self, **kwargs: Any) -> compiler.CompileResult:
    return self.compile(
        self.get_model_path("add_simple.tflite"), soc_model="h18p", **kwargs
    )

  def test_packs_the_compiled_bundle_and_stamps_the_soc(self):
    result = self.compile_add()
    (container,) = _containers(result.model_bytes)
    paths = {entry.path for entry in container.files}
    self.assertIn("main-h18p.mlirb", paths)
    self.assertNotIn("main.mlirb", paths)
    self.assertEqual(container.functions, result.report.functions)
    stamp = ir.Model.load_from_bytes(result.model_bytes).build_stamp()
    self.assertEqual(stamp, ("Apple", "h18p"))
    self.assertEqual(result.report.soc_model, "h18p")
    self.assertTrue((result.aimodel_path / "main.mlirb").is_file())

  @parameterized.parameters(("gpu", "gpu"), ("neural_engine", "neural-engine"))
  def test_compute_unit_is_passed_to_coreai_build(self, compute_unit, flag):
    self.compile_add(
        options=CompilerOptions(
            compute_unit=options_lib.ComputeUnit(compute_unit)
        )
    )
    (invocation,) = fake_coreai_build.compile_invocations(self.fake)
    self.assertEqual(
        invocation[invocation.index("--preferred-compute") + 1], flag
    )

  def test_host_check_runs_before_lowering(self):
    self.enter_context(fake_coreai_build.use_non_macos_host())
    work_dir = self.work_dir()
    with self.assertRaisesRegex(
        aimodel_device_compiler.DeviceCompilationError, "needs macOS"
    ):
      compiler.compile_model(
          self.get_model_path("add_simple.tflite"),
          options=CompilerOptions(),
          registry=_REGISTRY,
          work_dir=work_dir,
          soc_model="h18p",
      )
    self.assertFalse(work_dir.exists())

  def test_rejects_unknown_soc_model_before_host_check(self):
    self.enter_context(fake_coreai_build.use_non_macos_host())
    work_dir = self.work_dir()
    with self.assertRaisesRegex(ValueError, "Unsupported soc_model"):
      compiler.compile_model(
          self.get_model_path("add_simple.tflite"),
          options=CompilerOptions(),
          registry=_REGISTRY,
          work_dir=work_dir,
          soc_model="h99x",
      )
    self.assertFalse(work_dir.exists())

  def test_failed_device_compilation_raises(self):
    fake = fake_coreai_build.write_fake_coreai_build(
        pathlib.Path(self.create_tempdir()), mode="fail"
    )
    self.enter_context(fake_coreai_build.use_fake_coreai_build(fake))
    with self.assertRaisesRegex(
        aimodel_device_compiler.DeviceCompilationError, "Exit code 1"
    ):
      self.compile_add()

  def specialize(self, model: bytes) -> bytes:
    return compiler.specialize_dispatch_model(
        model, work_dir=self.work_dir(), soc_model="h19p", compute_unit="auto"
    )

  def test_specialize_replaces_the_shared_container_and_the_stamp(self):
    portable = self.compile(
        self.get_model_path("multi_subgraph_mul.tflite"),
        subgraph_indices=[0, 1],
    )
    specialized = self.specialize(portable.model_bytes)
    (container,) = _containers(specialized)
    self.assertEqual(container.compiled_soc, "h19p")
    self.assertEqual(container.functions, portable.report.functions)
    self.assertEqual(
        ir.Model.load_from_bytes(specialized).build_stamp(), ("Apple", "h19p")
    )

  def test_specialize_rejects_a_compiled_model(self):
    with self.assertRaisesRegex(ValueError, "already compiled for h18p"):
      self.specialize(self.compile_add().model_bytes)

  def test_specialize_checks_the_host_first(self):
    self.enter_context(fake_coreai_build.use_non_macos_host())
    with self.assertRaises(aimodel_device_compiler.DeviceCompilationError):
      self.specialize(b"not a model")

  def test_specialize_rejects_a_model_without_dispatch_op(self):
    with self.assertRaisesRegex(ValueError, "no DISPATCH_OP"):
      self.specialize(self.get_model_path("add_simple.tflite").read_bytes())

  def test_specialize_rejects_dispatch_op_missing_options(self):
    portable = self.compile(
        self.get_model_path("multi_subgraph_mul.tflite"),
        subgraph_indices=[0],
    )
    ir_model = ir.Model.load_from_bytes(portable.model_bytes)
    ir_model.subgraphs[1].outline_to_dispatch_op()
    with self.assertRaisesRegex(ValueError, "missing dispatch options"):
      self.specialize(ir_model.serialize())

  def test_specialize_rejects_out_of_bounds_bytecode_range(self):
    portable = self.compile(self.get_model_path("add_simple.tflite"))
    ir_model = ir.Model.load_from_bytes(portable.model_bytes)
    op = next(op for op in ir_model.subgraphs[0].ops if op.is_dispatch_op)
    opts = op.dispatch_options()
    assert opts is not None
    # Truncate the appended bytecode while keeping the valid flatbuffer prefix.
    truncated = portable.model_bytes[: opts.bytecode_offset + 1]
    work_dir = pathlib.Path(self.create_tempdir()) / "unused"
    with self.assertRaisesRegex(ValueError, "out of bounds"):
      compiler.specialize_dispatch_model(
          truncated, work_dir=work_dir, soc_model="h19p", compute_unit="auto"
      )
    self.assertFalse(work_dir.exists())


class DusStartCompatibilityTest(googletest.TestCase):

  def _make_dus_model(
      self, element_type: ir.ElementType, *, mark_output: bool
  ) -> ir.Model:
    builder = tflite_model_builder.ModelBuilder()
    cache = builder.add_input("cache", (2, 16, 8), ElementType.FLOAT16)
    upd = builder.add_input("upd", (2, 1, 8), ElementType.FLOAT16)
    start = builder.add_input("start", (3,), element_type)
    if mark_output:
      builder.mark_output(start)
    out = builder.add_output("out", (2, 16, 8), ElementType.FLOAT16)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", [cache, upd, start], [out])
    return builder.build()

  def test_rejects_int32_dus_start_that_is_also_subgraph_output(self):
    valid_model = self._make_dus_model(ElementType.INT32, mark_output=False)
    output_model = self._make_dus_model(ElementType.INT32, mark_output=True)
    valid_start = valid_model.subgraph(0).inputs[2]
    output_start = output_model.subgraph(0).inputs[2]
    self.assertFalse(valid_start.is_subgraph_output)
    self.assertTrue(output_start.is_subgraph_output)
    # pylint: disable=protected-access
    self.assertTrue(compiler._is_fp16_compatible_dus_start(valid_start))
    self.assertFalse(compiler._is_fp16_compatible_dus_start(output_start))
    # pylint: enable=protected-access

  def test_rejects_non_int32_dus_start(self):
    int64_model = self._make_dus_model(ElementType.INT64, mark_output=False)
    int64_start = int64_model.subgraph(0).inputs[2]
    self.assertFalse(int64_start.is_subgraph_output)
    # pylint: disable=protected-access
    self.assertFalse(compiler._is_fp16_compatible_dus_start(int64_start))
    # pylint: enable=protected-access


if __name__ == "__main__":
  googletest.main()
