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

from collections.abc import Iterator
import contextlib

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import composites
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
LoweringContext = lowering.LoweringContext

# Tensor indices of `_model()`.
_F32, _F16, _Q8, _I32, _FLAG, _I16, _C_I32, _C_F32, _C_Q8, _C_I64 = range(10)
_O_ADD, _O_QADD, _O_GENERIC, _O_SOFTMAX = range(10, 14)
# Operator indices of `_model()`.
_ADD, _QUANTIZED_ADD, _GENERIC, _SOFTMAX = range(4)


def _model() -> ir.Model:
  """Inputs, constants and operators covering the helpers' cases."""
  builder = tflite_model_builder.ModelBuilder()
  builder.add_input("f32", (2,))
  builder.add_input("f16", (2,), ElementType.FLOAT16)
  builder.add_input(
      "q8",
      (2,),
      ElementType.INT8,
      quantization_parameters=tflite_model_builder.quantization(0.5, 3),
  )
  builder.add_input("i32", (2,), ElementType.INT32)
  builder.add_input("flag", (2,), ElementType.BOOL)
  builder.add_input("i16", (2,), ElementType.INT16)
  builder.add_constant("c_i32", np.array([7, -9], np.int32))
  builder.add_constant("c_f32", np.array([1.5, 2.5], np.float32))
  builder.add_constant(
      "c_q8",
      np.array([4, -4], np.int8),
      quantization_parameters=tflite_model_builder.quantization(0.25),
  )
  builder.add_constant("c_i64", np.array([5], np.int64))
  builder.add_output("o_add", (2,))
  builder.add_output(
      "o_qadd",
      (2,),
      ElementType.INT8,
      quantization_parameters=tflite_model_builder.quantization(0.5, 3),
  )
  builder.add_output("o_generic", (2,))
  builder.add_output("o_softmax", (2,))
  add_options = schema_fb.AddOptionsT()
  add_options.fusedActivationFunction = schema_fb.ActivationFunctionType.RELU6
  builder.add_operator("ADD", [_F32, _F32], [_O_ADD], add_options)
  builder.add_operator("ADD", [_Q8, _C_Q8], [_O_QADD], schema_fb.AddOptionsT())
  builder.add_operator(
      "TRANSPOSE", [_F32, _C_I32, _C_F32, _C_I64], [_O_GENERIC]
  )
  builder.add_operator("SOFTMAX", [_F32], [_O_SOFTMAX])
  return builder.build()


class CommonTest(parameterized.TestCase):

  @contextlib.contextmanager
  def _context(self) -> Iterator[tuple[LoweringContext, ir.Subgraph]]:
    """A context over `_model()` with its inputs bound, inside a graph."""
    model = _model()
    subgraph = model.subgraph(0)
    inputs = list(subgraph.inputs)
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main",
          lowering.port_specs(inputs, [t.name for t in inputs], "input"),
      )
      ctx = LoweringContext(
          subgraph=subgraph,
          graph_name="main",
          options=options_lib.CompilerOptions(),
          scope=scope,
          composites=composites.CompositeCache(scope),
          warning_log=lowering.WarningLog(),
      )
      with graph.block():
        for tensor, argument in zip(inputs, graph.arguments):
          ctx.bind(tensor, argument)
        yield ctx, subgraph
        graph.set_outputs({"out": graph.arguments[0]})

  def test_descriptions_and_predicates(self):
    subgraph = _model().subgraph(0)
    tensors = subgraph.tensors
    self.assertEqual(common.describe(tensors[_Q8]), "tensor 2 ('q8')")
    self.assertEqual(common.type_name(tensors[_Q8]), "INT8")
    self.assertEqual(common.shape(tensors[_C_I64]), (1,))
    self.assertEqual(common.rank(tensors[_F32]), 1)
    self.assertTrue(common.is_floating(tensors[_F16]))
    self.assertFalse(common.is_floating(tensors[_I32]))
    self.assertTrue(common.is_integer(tensors[_Q8]))
    self.assertFalse(common.is_integer(tensors[_FLAG]))
    self.assertTrue(common.is_bool(tensors[_FLAG]))
    self.assertTrue(common.is_quantized_storage(tensors[_Q8]))
    self.assertTrue(common.is_quantized_storage(tensors[_C_Q8]))
    self.assertFalse(common.is_quantized_storage(tensors[_I32]))

  def test_check_inputs_and_single_output(self):
    with self._context() as (ctx, subgraph):
      op = subgraph.ops[_ADD]
      self.assertEqual(
          [t.index for t in common.check_inputs(ctx, op, 2)], [_F32, _F32]
      )
      self.assertLen(common.check_inputs(ctx, op, 1, 3), 2)
      with self.assertRaisesRegex(ValueError, "ADD expects 3 inputs, got 2"):
        common.check_inputs(ctx, op, 3)
      with self.assertRaisesRegex(ValueError, "expects 3 to 4 inputs"):
        common.check_inputs(ctx, op, 3, 4)
      self.assertEqual(common.single_output(ctx, op).index, _O_ADD)

  def test_require_same_type(self):
    tensors = _model().subgraph(0).tensors
    self.assertEqual(
        common.require_same_type("OP", [tensors[_F32], tensors[_C_F32]]),
        ElementType.FLOAT32,
    )
    with self.assertRaisesRegex(
        ValueError,
        r"OP: operands and results must share one element type, got tensor 0"
        r" \('f32'\): FLOAT32, tensor 1 \('f16'\): FLOAT16. Precision changes"
        " must be explicit CAST operators.",
    ):
      common.require_same_type("OP", [tensors[_F32], tensors[_F16]])

  def test_require_type(self):
    tensors = _model().subgraph(0).tensors
    self.assertEqual(
        common.require_type("OP", tensors[_I32], common.INDEX_TYPES, "indices"),
        ElementType.INT32,
    )
    with self.assertRaisesRegex(
        ValueError,
        r"OP: indices tensor 0 \('f32'\) must be INT32 or INT64, got FLOAT32",
    ):
      common.require_type("OP", tensors[_F32], common.INDEX_TYPES, "indices")

  def test_error_type_is_the_lowering_one(self):
    self.assertIs(
        common.UnsupportedConfigurationError,
        lowering.UnsupportedConfigurationError,
    )
    self.assertTrue(
        issubclass(
            lowering.QuantizedOperandError, common.UnsupportedConfigurationError
        )
    )

  def test_reject_activation(self):
    with self._context() as (ctx, subgraph):
      common.reject_activation(ctx, subgraph.ops[_QUANTIZED_ADD], "x")
      with self.assertRaisesRegex(
          common.UnsupportedConfigurationError,
          "ADD: fused activation RELU6 is not supported with integer operands",
      ):
        common.reject_activation(ctx, subgraph.ops[_ADD], "integer operands")

  def test_normalize_axis(self):
    self.assertEqual(common.normalize_axis("OP", -1, 3), 2)
    self.assertEqual(common.normalize_axis("OP", 0, 3), 0)
    with self.assertRaisesRegex(ValueError, "OP: axis 3 is out of range"):
      common.normalize_axis("OP", 3, 3)
    with self.assertRaisesRegex(ValueError, "axis -4 is out of range"):
      common.normalize_axis("OP", -4, 3)

  def test_constants(self):
    with self._context() as (ctx, subgraph):
      op = subgraph.ops[_GENERIC]
      vector = common.constant_vector(ctx, op, 1, "axes")
      self.assertEqual(vector.dtype, np.dtype(np.int64))
      np.testing.assert_array_equal(vector, [7, -9])
      self.assertEqual(common.constant_scalar(ctx, op, 3, "axis"), 5)
      with self.assertRaisesRegex(ValueError, "axis must hold a single value"):
        common.constant_scalar(ctx, op, 1, "axis")
      with self.assertRaisesRegex(
          ValueError,
          r"The axes of operator 2 \(TRANSPOSE\) must be a constant tensor",
      ):
        common.constant_vector(ctx, op, 0, "axes")
      with self.assertRaisesRegex(
          ValueError,
          r"The axes \(tensor 7 \('c_f32'\)\) must be an integer tensor, got"
          " FLOAT32",
      ):
        common.constant_vector(ctx, op, 2, "axes")

  def test_value_helpers(self):
    with self._context() as (ctx, subgraph):
      f16 = ctx.value(subgraph.tensors[_F16])
      scalar = common.scalar_like(f16, 2.5)
      self.assertEqual(coreai_adapter.dtype_of(scalar), ca.float16)
      self.assertEqual(coreai_adapter.shape_of(scalar), ())
      self.assertEqual(
          coreai_adapter.dtype_of(common.int32_vector([1, 2])), ca.int32
      )
      self.assertEqual(
          coreai_adapter.dtype_of(common.uint32_vector([1, 2])), ca.uint32
      )
      self.assertEqual(
          coreai_adapter.shape_of(common.uint32_vector(np.zeros((2, 2)))),
          (4,),
      )
      self.assertIs(common.reshape(f16, (2,)), f16)
      self.assertEqual(
          coreai_adapter.shape_of(common.reshape(f16, (1, 2, 1))), (1, 2, 1)
      )
      self.assertIs(common.cast_to(f16, ElementType.FLOAT16), f16)
      self.assertEqual(
          coreai_adapter.dtype_of(common.cast_to(f16, ElementType.INT32)),
          ca.int32,
      )

  def test_reshape_to_scalar(self):
    with self._context() as (ctx, subgraph):
      value = ca.reshape(
          ctx.value(subgraph.tensors[_F32]), np.array([2, 1], np.int64)
      )
      sliced = ca.slice_(
          value,
          common.int32_vector([0, 0]),
          common.int32_vector([1, 1]),
          common.int32_vector([1, 1]),
      )
      self.assertEqual(coreai_adapter.shape_of(common.reshape(sliced, ())), ())

  def test_integer_widening(self):
    with self._context() as (ctx, subgraph):
      tensors = subgraph.tensors
      op = subgraph.ops[_GENERIC]
      self.assertEqual(
          common.widest_integer_type("OP", [tensors[_I16], tensors[_I32]]),
          ElementType.INT32,
      )
      self.assertEqual(
          common.widest_integer_type("OP", [tensors[_I32], tensors[_C_I64]]),
          ElementType.INT64,
      )
      with self.assertRaisesRegex(
          ValueError, "OP: operands must be integers of one family"
      ):
        common.widest_integer_type("OP", [tensors[_I32], tensors[_F32]])
      same = common.widened(ctx, op, tensors[_I32], ElementType.INT32)
      self.assertIs(same, ctx.value(tensors[_I32]))
      wide = common.widened(ctx, op, tensors[_I16], ElementType.INT32)
      self.assertEqual(coreai_adapter.dtype_of(wide), ca.int32)
      with self.assertRaisesRegex(
          ValueError,
          r"TRANSPOSE: tensor 9 \('c_i64'\) is INT64, which does not widen"
          " losslessly to INT32",
      ):
        common.widened(ctx, op, tensors[_C_I64], ElementType.INT32)
      with self.assertRaisesRegex(ValueError, "FLOAT32, which does not widen"):
        common.widened(ctx, op, tensors[_F32], ElementType.INT32)

  def test_options_of(self):
    subgraph = _model().subgraph(0)
    self.assertFalse(hasattr(common.options_of(subgraph.ops[_GENERIC]), "x"))
    self.assertEqual(
        getattr(common.options_of(subgraph.ops[_SOFTMAX]), "beta", 1.0), 1.0
    )
    self.assertEqual(
        common.options_of(subgraph.ops[_ADD]).fusedActivationFunction,
        schema_fb.ActivationFunctionType.RELU6,
    )

  def test_register_forwards_every_trait(self):
    def translate_thing(ctx, op):
      return ctx.value(op.inputs[0])

    registration = common.register(
        translate_thing,
        layout_class=LayoutClass.AGNOSTIC,
        parameter_inputs=(1,),
        narrowable_inputs=(0,),
        precision_sensitive_inputs=(0,),
        data_inputs=(0,),
    )
    # The translator is registered unwrapped: lowering itself rejects
    # quantized operands of registrations that are not natively quantized.
    self.assertIs(registration.translator, translate_thing)
    self.assertEqual(registration.name, "translate_thing")
    self.assertEqual(registration.layout_class, LayoutClass.AGNOSTIC)
    self.assertEqual(registration.parameter_inputs, (1,))
    self.assertEqual(registration.narrowable_inputs, (0,))
    self.assertEqual(registration.precision_sensitive_inputs, (0,))
    self.assertEqual(registration.data_inputs, (0,))
    self.assertIsNone(registration.axis_remap)
    self.assertFalse(registration.natively_quantized)
    self.assertFalse(registration.handles_fused_activation)

  def test_register_natively_quantized(self):
    def translate_thing(ctx, op):
      return ctx.value(op.inputs[0])

    registration = common.register(
        translate_thing,
        layout_class=LayoutClass.OPAQUE,
        natively_quantized=True,
        handles_fused_activation=True,
    )
    self.assertIs(registration.translator, translate_thing)
    self.assertTrue(registration.natively_quantized)
    self.assertTrue(registration.handles_fused_activation)
    self.assertIsNone(registration.data_inputs)
    with self._context() as (ctx, subgraph):
      value = registration.translator(ctx, subgraph.ops[_QUANTIZED_ADD])
      self.assertEqual(coreai_adapter.dtype_of(value), ca.int8)


if __name__ == "__main__":
  googletest.main()
