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

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

BuiltinOperator = schema_fb.BuiltinOperator
BuiltinOptions = schema_fb.BuiltinOptions
ElementType = ir.ElementType
ModelBuilder = tflite_model_builder.ModelBuilder
TensorType = schema_fb.TensorType


def _add_options(activation: int) -> schema_fb.AddOptionsT:
  options = schema_fb.AddOptionsT()
  options.fusedActivationFunction = activation
  return options


def _example() -> tuple[ModelBuilder, dict[str, int], np.ndarray]:
  """A model touching every builder feature; returns tensor indices."""
  builder = ModelBuilder(subgraph_name="graph")
  x = builder.add_input("x", (2, 3))
  weights = np.array([[1, -8, 7], [0, 3, -1]], dtype=np.int8)
  w = builder.add_constant(
      "w",
      weights,
      ElementType.INT4,
      quantization_parameters=tflite_model_builder.quantization(
          [0.5, 0.25], quantized_dimension=0
      ),
  )
  q = builder.add_constant(
      "q",
      np.array([3, -3, 0], dtype=np.int8),
      quantization_parameters=tflite_model_builder.quantization(0.1, 2),
  )
  bias = builder.add_constant("bias", np.array([1.5, 2.5, 3.5], np.float32))
  scalar = builder.add_constant("scalar", np.float16(2.0))
  t = builder.add_tensor("t", (2, 3))
  y = builder.add_output("y", (2, 3))
  z = builder.add_tensor("z", (2, 3))
  builder.mark_output(z)
  builder.add_operator(
      "ADD",
      [x, bias],
      [t],
      _add_options(schema_fb.ActivationFunctionType.RELU6),
  )
  builder.add_operator("GELU", [t], [y], schema_fb.GeluOptionsT())
  builder.add_operator("MyCustomOp", [y, w, q, scalar], [z], version=2)
  indices = dict(x=x, w=w, q=q, bias=bias, scalar=scalar, t=t, y=y, z=z)
  return builder, indices, weights


class TensorTypeTest(parameterized.TestCase):

  @parameterized.parameters(
      (ElementType.FLOAT32, TensorType.FLOAT32),
      (ElementType.FLOAT16, TensorType.FLOAT16),
      (ElementType.INT64, TensorType.INT64),
      (ElementType.INT32, TensorType.INT32),
      (ElementType.INT16, TensorType.INT16),
      (ElementType.INT8, TensorType.INT8),
      (ElementType.UINT8, TensorType.UINT8),
      (ElementType.UINT16, TensorType.UINT16),
      (ElementType.UINT32, TensorType.UINT32),
      (ElementType.UINT64, TensorType.UINT64),
      (ElementType.BOOL, TensorType.BOOL),
      (ElementType.INT4, TensorType.INT4),
      (ElementType.INT2, TensorType.INT2),
      (ElementType.TF_STRING, TensorType.STRING),
  )
  def test_mapping(self, element_type, expected):
    self.assertEqual(tflite_model_builder._tensor_type(element_type), expected)

  def test_none_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "no tensor type for NONE"):
      tflite_model_builder._tensor_type(ElementType.NONE)


class ModelBuilderLayoutTest(googletest.TestCase):
  """Checks the flatbuffer layout, read back with the object API."""

  def test_matches_converter_layout(self):
    builder, idx, _ = _example()
    model = schema_fb.ModelT.InitFromPackedBuf(
        builder.to_bytes(signature_key="serving_default")
    )
    self.assertLen(model.subgraphs, 1)
    subgraph = model.subgraphs[0]
    self.assertEqual(subgraph.name, b"graph")
    self.assertEqual(list(subgraph.inputs), [idx["x"]])
    self.assertEqual(list(subgraph.outputs), [idx["y"], idx["z"]])
    self.assertEqual(
        [tensor.name for tensor in subgraph.tensors],
        [b"x", b"w", b"q", b"bias", b"scalar", b"t", b"y", b"z"],
    )
    self.assertEqual(subgraph.tensors[idx["w"]].type, TensorType.INT4)
    # INT4 constants are bit-packed: 6 elements in 3 bytes.
    self.assertLen(model.buffers[subgraph.tensors[idx["w"]].buffer].data, 3)

    # Buffer 0 is empty; every constant owns one buffer; activations use 0.
    self.assertFalse(model.buffers[0].data)
    self.assertEqual(subgraph.tensors[idx["x"]].buffer, 0)
    self.assertEqual(subgraph.tensors[idx["t"]].buffer, 0)
    self.assertEqual(
        {
            subgraph.tensors[idx[name]].buffer
            for name in ("w", "q", "bias", "scalar")
        },
        {1, 2, 3, 4},
    )
    self.assertLen(model.buffers, 5)

    # Operator codes carry both fields; the deprecated one saturates.
    codes = model.operatorCodes
    self.assertEqual(
        [(code.builtinCode, code.deprecatedBuiltinCode) for code in codes],
        [
            (BuiltinOperator.ADD, BuiltinOperator.ADD),
            (
                BuiltinOperator.GELU,
                BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES,
            ),
            (BuiltinOperator.CUSTOM, BuiltinOperator.CUSTOM),
        ],
    )
    self.assertEqual(codes[2].customCode, b"MyCustomOp")
    self.assertEqual([code.version for code in codes], [1, 1, 2])
    self.assertEqual(
        subgraph.operators[0].builtinOptionsType, BuiltinOptions.AddOptions
    )

    signature = model.signatureDefs[0]
    self.assertEqual(signature.signatureKey, b"serving_default")
    self.assertEqual(
        [(entry.name, entry.tensorIndex) for entry in signature.inputs],
        [(b"x", idx["x"])],
    )

  def test_bytes_are_a_tflite_flatbuffer(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    y = builder.add_output("y", (4,))
    builder.add_operator(BuiltinOperator.COS, [x], [y])
    data = builder.to_bytes()
    self.assertIsInstance(data, bytes)
    self.assertEqual(data[4:8], b"TFL3")
    self.assertIsNone(schema_fb.ModelT.InitFromPackedBuf(data).signatureDefs)

  def test_operator_codes_are_shared(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (4,))
    t = builder.add_tensor("t", (4,))
    y = builder.add_output("y", (4,))
    builder.add_operator("COS", [x], [t])
    builder.add_operator("COS", [t], [y])
    model = schema_fb.ModelT.InitFromPackedBuf(builder.to_bytes())
    self.assertLen(model.operatorCodes, 1)
    self.assertEqual(
        [op.opcodeIndex for op in model.subgraphs[0].operators], [0, 0]
    )


class ModelBuilderIrTest(googletest.TestCase):
  """Checks what the compiler sees: the model loaded into the LiteRT IR."""

  def test_build_loads_into_the_ir(self):
    builder, idx, weights = _example()
    model = builder.build(signature_key="serving_default")
    self.assertIsInstance(model, ir.Model)
    (subgraph,) = model.subgraphs
    tensors = subgraph.tensors
    self.assertEqual(subgraph.name, "graph")
    self.assertEqual([t.index for t in subgraph.inputs], [idx["x"]])
    self.assertEqual([t.index for t in subgraph.outputs], [idx["y"], idx["z"]])
    self.assertEqual(tensors[idx["w"]].element_type, ElementType.INT4)
    self.assertEqual(tensors[idx["scalar"]].shape, ())
    self.assertEqual(tensors[idx["scalar"]].element_type, ElementType.FLOAT16)

    constants = {
        name: dtypes.constant_array(tensors[idx[name]])
        for name in ("w", "q", "bias", "scalar")
    }
    np.testing.assert_array_equal(constants["w"], weights)
    np.testing.assert_array_equal(constants["q"], [3, -3, 0])
    np.testing.assert_array_equal(constants["bias"], [1.5, 2.5, 3.5])
    self.assertEqual(float(constants["scalar"]), 2.0)
    self.assertFalse(tensors[idx["t"]].is_constant)

    params = quantization.params_of(tensors[idx["w"]])
    self.assertIsInstance(params, quantization.QuantParams)
    np.testing.assert_array_equal(params.scales, [0.5, 0.25])
    np.testing.assert_array_equal(params.zero_points, [0, 0])
    params = quantization.params_of(tensors[idx["q"]])
    self.assertIsInstance(params, quantization.QuantParams)
    np.testing.assert_allclose(params.scales, [0.1])
    np.testing.assert_array_equal(params.zero_points, [2])
    self.assertIsNone(quantization.params_of(tensors[idx["bias"]]))

    self.assertEqual(
        [registry.op_name(op) for op in subgraph.ops],
        ["ADD", "GELU", "MyCustomOp"],
    )
    add = subgraph.ops[0]
    self.assertIsInstance(add.builtin_options, schema_fb.AddOptionsT)
    self.assertEqual(
        add.builtin_options.fusedActivationFunction,
        schema_fb.ActivationFunctionType.RELU6,
    )
    self.assertIsNone(subgraph.ops[2].builtin_options)
    (signature,) = model.signatures
    self.assertEqual(signature.key, "serving_default")
    self.assertEqual(signature.input_names, ["x"])
    self.assertEqual(signature.output_names, ["y", "z"])

  def test_absent_trailing_inputs_and_custom_options(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1, 2))
    w = builder.add_constant("w", np.ones((2, 2), np.float32))
    y = builder.add_output("y", (1, 2))
    builder.add_operator(
        "FULLY_CONNECTED",
        [x, w, tflite_model_builder.ABSENT],
        [y],
        schema_fb.FullyConnectedOptionsT(),
    )
    builder.add_operator(
        "MyCustomOp",
        [y],
        [builder.add_output("z", (1, 2))],
        custom_options=b"\x01\x02",
    )
    fully_connected, custom = builder.build().subgraphs[0].ops
    # The LiteRT loader drops absent inputs.
    self.assertEqual([t.index for t in fully_connected.inputs], [x, w])
    self.assertEqual(custom.custom_options, b"\x01\x02")

  def test_mark_input_and_output_later(self):
    builder = ModelBuilder()
    a = builder.add_tensor("a", (2,))
    b = builder.add_tensor("b", (2,))
    builder.mark_input(a)
    builder.mark_output(b)
    builder.mark_output(a)
    builder.add_operator("COS", [a], [b])
    subgraph = builder.build().subgraphs[0]
    self.assertEqual([t.index for t in subgraph.inputs], [a])
    self.assertEqual([t.index for t in subgraph.outputs], [b, a])

  def test_constant_dtype_inference_and_override(self):
    builder = ModelBuilder()
    index = builder.add_constant("c", [1, 2, 3])
    int32 = builder.add_constant("i", np.array([1, 2], np.int32))
    bools = builder.add_constant("b", np.array([True, False]))
    reshaped = builder.add_constant(
        "r", np.arange(6, dtype=np.float32), shape=(2, 3)
    )
    builder.add_output("y", (1,))
    tensors = builder.build().subgraphs[0].tensors
    self.assertEqual(tensors[index].element_type, ElementType.INT64)
    self.assertEqual(tensors[int32].element_type, ElementType.INT32)
    self.assertEqual(tensors[bools].element_type, ElementType.BOOL)
    np.testing.assert_array_equal(
        dtypes.constant_array(tensors[bools]), [True, False]
    )
    self.assertEqual(dtypes.constant_array(tensors[reshaped]).shape, (2, 3))

  def test_multi_subgraph_and_stablehlo_composite(self):
    builder = ModelBuilder(subgraph_name="main")
    x = builder.add_input("x", (2, 4))
    scale = builder.add_constant("scale", np.ones((4,), np.float32))
    y = builder.add_output("y", (2, 4))

    decomp = builder.add_subgraph("odml.rms_norm_1")
    self.assertEqual(builder.index, 0)
    self.assertEqual(decomp.index, 1)
    self.assertEqual(builder.num_subgraphs, 2)
    dx = decomp.add_input("dx", (2, 4))
    dscale = decomp.add_input("dscale", (4,))
    dy = decomp.add_output("dy", (2, 4))
    decomp.add_operator("MUL", [dx, dscale], [dy], schema_fb.MulOptionsT())

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [x, scale],
        [y],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.rms_norm",
            decomp.index,
            {"epsilon": 1e-6},
            version=1,
        ),
    )
    model = builder.build(signature_key="serving_default")
    self.assertLen(model.subgraphs, 2)
    (op,) = model.subgraph(0).ops
    self.assertEqual(registry.op_name(op), "STABLEHLO_COMPOSITE:odml.rms_norm")
    attrs = registry.composite_attributes(op)
    self.assertAlmostEqual(attrs["epsilon"], 1e-6, places=10)
    opts = registry.composite_options(op)
    self.assertIsNotNone(opts)
    self.assertEqual(opts.decompositionSubgraphIndex, 1)
    self.assertEqual(model.subgraph(1).name, "odml.rms_norm_1")
    self.assertEqual(
        [registry.op_name(d_op) for d_op in model.subgraph(1).ops], ["MUL"]
    )
    from_child = schema_fb.ModelT.InitFromPackedBuf(
        decomp.to_bytes(signature_key="serving_default")
    )
    (signature,) = from_child.signatureDefs
    self.assertEqual(signature.subgraphIndex, 0)
    self.assertEqual(
        [(entry.name, entry.tensorIndex) for entry in signature.inputs],
        [(b"x", x)],
    )
    self.assertEqual(
        [(entry.name, entry.tensorIndex) for entry in signature.outputs],
        [(b"y", y)],
    )


class ModelBuilderErrorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("float_for_int4", np.zeros(2, np.float32), ElementType.INT4),
      ("int8_for_float", np.zeros(2, np.int8), ElementType.FLOAT32),
  )
  def test_constant_rejects_mismatched_storage(self, values, element_type):
    with self.assertRaisesRegex(ValueError, "stored as"):
      ModelBuilder().add_constant("c", values, element_type)

  def test_constant_rejects_unsupported_dtype(self):
    builder = ModelBuilder()
    with self.assertRaisesRegex(ValueError, "Unsupported NumPy dtype"):
      builder.add_constant("c", np.zeros(2, np.complex64))
    self.assertEqual(builder.num_tensors, 0)

  def test_constant_rejects_mismatched_shape(self):
    builder = ModelBuilder()
    with self.assertRaisesRegex(
        ValueError, r"shape \(2, 3\) holds 6 elements but 4 values"
    ):
      builder.add_constant("c", np.zeros(4, np.float32), shape=(2, 3))
    self.assertEqual(builder.num_tensors, 0)

  def test_requires_an_output(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1,))
    with self.assertRaisesRegex(
        ValueError, r"Subgraph 0 \('main'\) needs at least one output"
    ):
      builder.to_bytes()
    builder.mark_output(x)
    decomp = builder.add_subgraph("decomp")
    decomp.add_input("dx", (1,))
    with self.assertRaisesRegex(
        ValueError, r"Subgraph 1 \('decomp'\) needs at least one output"
    ):
      builder.to_bytes()

  def test_rejects_out_of_range_indices(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1,))
    with self.assertRaisesRegex(ValueError, "out of range"):
      builder.add_operator("COS", [x], [x + 1])
    with self.assertRaisesRegex(ValueError, "out of range"):
      builder.add_operator("COS", [x], [tflite_model_builder.ABSENT])
    with self.assertRaisesRegex(ValueError, "out of range"):
      builder.mark_output(5)

  def test_rejects_options_outside_the_union(self):
    builder = ModelBuilder()
    x = builder.add_input("x", (1,))
    with self.assertRaisesRegex(ValueError, "not a member of BuiltinOptions2"):
      builder.add_operator("ADD", [x, x], [x], options2=schema_fb.AddOptionsT())
    with self.assertRaisesRegex(ValueError, "not a generated options class"):
      builder.add_operator("ADD", [x, x], [x], options=object())

  def test_quantization_helper(self):
    per_axis = tflite_model_builder.quantization([0.5, 0.25], 3, 1)
    self.assertEqual(list(per_axis.scale), [0.5, 0.25])
    self.assertEqual(list(per_axis.zeroPoint), [3, 3])
    self.assertEqual(per_axis.quantizedDimension, 1)
    per_tensor = tflite_model_builder.quantization(0.1)
    self.assertEqual(list(per_tensor.scale), [np.float32(0.1)])
    self.assertEqual(list(per_tensor.zeroPoint), [0])
    with self.assertRaisesRegex(ValueError, "2 scales but 3 zero points"):
      tflite_model_builder.quantization([0.5, 0.25], [1, 2, 3])


if __name__ == "__main__":
  googletest.main()
