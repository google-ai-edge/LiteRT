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

from unittest import mock

import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core.transforms import ir_utils
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ElementType = ir.ElementType
OpCode = ir.OpCode


class _Graph:
  """A scratch subgraph."""

  def __init__(self):
    self.model = ir.Model.create()
    self.subgraph = self.model.add_subgraph("main")

  def tensor(self, name: str, shape=(2, 3), element_type=ElementType.FLOAT32):
    return self.subgraph.add_tensor(
        shape=shape, element_type=element_type, name=name
    )

  def constant(self, name: str, values: np.ndarray, **kwargs):
    return ir_utils.add_constant(self.subgraph, values, name=name, **kwargs)


class IrUtilsTest(googletest.TestCase):

  def test_predicates(self):
    graph = _Graph()
    q = graph.tensor("q", element_type=ElementType.INT8)
    q.set_quantization(ir.PerTensorQuantization(0.5, 0))
    f = graph.tensor("f")
    f.set_quantization(ir.PerTensorQuantization(0.5, 0))
    self.assertTrue(ir_utils.is_quantized(q))
    self.assertFalse(ir_utils.is_quantized(f))
    self.assertTrue(ir_utils.is_float(f))
    self.assertFalse(ir_utils.is_float(q))
    self.assertEqual(ir_utils.rank(f), 2)
    self.assertEqual(ir_utils.shape(f), (2, 3))

  def test_is_scalar_float_close(self):
    graph = _Graph()
    f32_ok = graph.constant("f32_ok", np.array(0.125, np.float32))
    f32_1x1 = graph.constant("f32_1x1", np.array([[0.125]], np.float32))
    f32_bad = graph.constant("f32_bad", np.array(0.25, np.float32))
    f16_ok = graph.constant("f16_ok", np.array(1.0 / 3.0, np.float16))
    f16_bad = graph.constant("f16_bad", np.array(0.5, np.float16))
    vec = graph.constant("vec", np.array([0.125, 0.125], np.float32))
    nan_c = graph.constant("nan_c", np.array(np.nan, np.float32))
    inf_c = graph.constant("inf_c", np.array(np.inf, np.float32))
    i32_c = graph.constant("i32_c", np.array(1, np.int32))
    non_const = graph.tensor("non_const", shape=())
    q_c = graph.constant(
        "q_c",
        np.array(1, np.int8),
        quantization=ir.PerTensorQuantization(0.125, 0),
    )
    bf16_c = graph.subgraph.add_tensor(
        shape=(), element_type=ElementType.BFLOAT16, weights=bytes(2)
    )
    f64_c = graph.subgraph.add_tensor(
        shape=(), element_type=ElementType.FLOAT64, weights=bytes(8)
    )
    unranked_c = mock.create_autospec(ir.Tensor, instance=True)
    unranked_c.is_constant = True
    unranked_c.element_type = ElementType.FLOAT32
    unranked_c.quantization = None
    unranked_c.shape = None
    dynamic_c = mock.create_autospec(ir.Tensor, instance=True)
    dynamic_c.is_constant = True
    dynamic_c.element_type = ElementType.FLOAT32
    dynamic_c.quantization = None
    dynamic_c.shape = (-1,)
    f16_zero = graph.constant("f16_zero", np.array(0.0, np.float16))
    f16_max = graph.constant("f16_max", np.array(65504.0, np.float16))

    self.assertTrue(ir_utils.is_scalar_float_close(f32_ok, 0.125))
    self.assertTrue(ir_utils.is_scalar_float_close(f32_1x1, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(f32_bad, 0.125))
    self.assertTrue(ir_utils.is_scalar_float_close(f16_ok, 1.0 / 3.0))
    self.assertFalse(ir_utils.is_scalar_float_close(f16_bad, 1.0 / 3.0))
    self.assertTrue(ir_utils.is_scalar_float_close(f16_zero, 0.0))
    self.assertFalse(ir_utils.is_scalar_float_close(f16_zero, 1e-10))
    self.assertFalse(ir_utils.is_scalar_float_close(f16_max, 1e6))
    self.assertFalse(ir_utils.is_scalar_float_close(vec, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(nan_c, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(inf_c, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(i32_c, 1.0))
    self.assertFalse(ir_utils.is_scalar_float_close(non_const, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(q_c, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(bf16_c, 0.0))
    self.assertFalse(ir_utils.is_scalar_float_close(f64_c, 0.0))
    self.assertFalse(ir_utils.is_scalar_float_close(unranked_c, 0.125))
    self.assertFalse(ir_utils.is_scalar_float_close(dynamic_c, 0.125))

  def test_add_constant_packs_sub_byte_types(self):
    graph = _Graph()
    values = np.array([-8, 7, 1, -1, 0], np.int8)
    constant = graph.constant("w", values, element_type=ElementType.INT4)
    self.assertEqual(constant.element_type, ElementType.INT4)
    self.assertEqual(constant.shape, (5,))
    np.testing.assert_array_equal(ir_utils.constant_array(constant), values)
    float_constant = graph.constant("c", np.ones((2,), np.float16))
    self.assertEqual(float_constant.element_type, ElementType.FLOAT16)

  def test_add_tensor_like(self):
    graph = _Graph()
    q = graph.tensor("q", element_type=ElementType.INT8)
    q.set_quantization(ir.PerTensorQuantization(0.5, 1))
    copy = ir_utils.add_tensor_like(q, suffix="copy")
    self.assertEqual(copy.name, "q/copy")
    self.assertEqual(copy.quantization, q.quantization)
    other = ir_utils.add_tensor_like(
        q,
        suffix="f",
        shape=(3, 2),
        element_type=ElementType.FLOAT32,
        quantization=None,
    )
    self.assertEqual(other.shape, (3, 2))
    self.assertIsNone(other.quantization)
    self.assertEqual(ir_utils.derived_name(graph.tensor(""), "x"), "x")

  def test_insert_op_goes_after_the_producer(self):
    graph = _Graph()
    x, a, b, c = (graph.tensor(name) for name in "xabc")
    graph.subgraph.add_op(OpCode.RELU, [x], [a])
    graph.subgraph.add_op(OpCode.RELU, [a], [b])
    inserted = ir_utils.insert_op(OpCode.ABS, [a], [c])
    self.assertEqual(inserted.index, 1)
    first = ir_utils.insert_op(OpCode.ABS, [x], [graph.tensor("d")])
    self.assertEqual(first.index, 0)
    self.assertEqual(ir_utils.insertion_index(x), 0)

  def test_constant_chain_and_constant_derived(self):
    graph = _Graph()
    w = graph.constant(
        "w",
        np.ones((2, 3), np.int8),
        quantization=ir.PerTensorQuantization(0.5, 0),
    )
    wf, wh, r, x, s = (
        graph.tensor(name) for name in ("wf", "wh", "r", "x", "s")
    )
    dq = graph.subgraph.add_op(OpCode.DEQUANTIZE, [w], [wf])
    cast = graph.subgraph.add_op(OpCode.CAST, [wf], [wh])
    graph.subgraph.add_op(OpCode.RELU, [wh], [r])
    graph.subgraph.add_op(OpCode.ADD, [x, wh], [s])
    self.assertEqual(ir_utils.constant_chain(w), (w, ()))
    self.assertEqual(ir_utils.constant_chain(wh), (w, (dq, cast)))
    self.assertIsNone(ir_utils.constant_chain(r))
    self.assertIsNone(ir_utils.constant_chain(x))
    memo = {}
    self.assertTrue(ir_utils.is_constant_derived(r, memo))
    self.assertFalse(ir_utils.is_constant_derived(s, memo))
    self.assertFalse(ir_utils.is_constant_derived(x, memo))

  def test_remove_if_dead_removes_dead_conversion_chains(self):
    graph = _Graph()
    w = graph.constant(
        "w",
        np.ones((2, 3), np.int8),
        quantization=ir.PerTensorQuantization(0.5, 0),
    )
    wf = graph.tensor("wf")
    graph.subgraph.add_op(OpCode.DEQUANTIZE, [w], [wf])
    ir_utils.remove_if_dead(wf)
    self.assertEmpty(graph.subgraph.ops)
    self.assertEmpty(graph.subgraph.tensors)

  def test_remove_if_dead_keeps_live_and_io_tensors(self):
    graph = _Graph()
    x, y, z = graph.tensor("x"), graph.tensor("y"), graph.tensor("z")
    graph.subgraph.add_op(OpCode.RELU, [x], [y])
    graph.subgraph.set_inputs([x])
    ir_utils.remove_if_dead(y)  # Produced by a non-conversion operator.
    ir_utils.remove_if_dead(x)  # A subgraph input.
    ir_utils.remove_if_dead(z)  # Dead and producer-less: removed.
    self.assertEqual(
        [tensor.name for tensor in graph.subgraph.tensors], ["x", "y"]
    )
    self.assertLen(graph.subgraph.ops, 1)

  def test_reencode_constant(self):
    graph = _Graph()
    c = graph.constant("c", np.array([1, 2], np.int32))
    y = graph.tensor("y", (2,), ElementType.INT32)
    op = graph.subgraph.add_op(OpCode.ABS, [c], [y])
    new = ir_utils.reencode_constant(
        c, np.array([1, 2], np.int16), ElementType.INT16
    )
    self.assertEqual(op.inputs[0], new)
    self.assertEqual(new.name, "c")
    self.assertEqual(new.element_type, ElementType.INT16)
    self.assertNotIn(c, graph.subgraph.tensors)

  def test_replace_constant_input(self):
    graph = _Graph()
    c = graph.constant("c", np.array([1, 2], np.int64))
    y = graph.tensor("y", (2,), ElementType.INT64)
    op = graph.subgraph.add_op(OpCode.ABS, [c], [y])
    new = ir_utils.replace_constant_input(op, 0, np.array([3, 4]), suffix="new")
    self.assertEqual(new.name, "c/new")
    self.assertEqual(new.element_type, ElementType.INT64)
    np.testing.assert_array_equal(ir_utils.constant_array(new), [3, 4])
    self.assertNotIn("c", [tensor.name for tensor in graph.subgraph.tensors])

  def test_preserves_linear_order(self):
    nchw = (0, 3, 1, 2)
    self.assertTrue(ir_utils.preserves_linear_order((1, 1, 1, 4), nchw))
    self.assertTrue(ir_utils.preserves_linear_order((1, 1, 6, 1), nchw))
    self.assertTrue(ir_utils.preserves_linear_order((1, 8, 8, 1), nchw))
    self.assertFalse(ir_utils.preserves_linear_order((1, 1, 6, 4), nchw))
    self.assertFalse(ir_utils.preserves_linear_order((1, 2, 3, 4), nchw))
    self.assertTrue(ir_utils.preserves_linear_order((2, 3), (0, 1)))
    self.assertFalse(ir_utils.preserves_linear_order((2, 3), (0, 1, 2)))

  def test_decomposition_and_compute_subgraphs(self):
    model = ir.Model.create()
    main = model.add_subgraph("main")
    decomp = model.add_subgraph("decomp")
    second_entry = model.add_subgraph("second_entry")
    x = main.add_tensor(
        shape=(2, 3), element_type=ElementType.FLOAT32, name="x"
    )
    y = main.add_tensor(
        shape=(2, 3), element_type=ElementType.FLOAT32, name="y"
    )
    z = main.add_tensor(
        shape=(2, 3), element_type=ElementType.FLOAT32, name="z"
    )
    opts = schema_fb.StableHLOCompositeOptionsT()
    opts.name = b"odml.rms_norm"
    opts.decompositionSubgraphIndex = 1
    main.add_op(OpCode.STABLEHLO_COMPOSITE, [x], [y], builtin_options=opts)
    bad_opts = schema_fb.StableHLOCompositeOptionsT()
    bad_opts.name = b"odml.unknown"
    bad_opts.decompositionSubgraphIndex = 99
    main.add_op(OpCode.STABLEHLO_COMPOSITE, [y], [z], builtin_options=bad_opts)

    self.assertEqual(
        ir_utils.decomposition_subgraph_indices(model), frozenset({1})
    )
    self.assertEqual(ir_utils.compute_subgraphs(model), [main, second_entry])
    self.assertNotIn(decomp, ir_utils.compute_subgraphs(model))

  def test_self_referencing_composite_is_not_a_decomposition(self):
    model = ir.Model.create()
    main = model.add_subgraph("main")
    x = main.add_tensor(
        shape=(2, 3), element_type=ElementType.FLOAT32, name="x"
    )
    y = main.add_tensor(
        shape=(2, 3), element_type=ElementType.FLOAT32, name="y"
    )
    opts = schema_fb.StableHLOCompositeOptionsT()
    opts.name = b"odml.self"
    opts.decompositionSubgraphIndex = 0
    main.add_op(OpCode.STABLEHLO_COMPOSITE, [x], [y], builtin_options=opts)

    self.assertEqual(
        ir_utils.decomposition_subgraph_indices(model), frozenset()
    )
    self.assertEqual(ir_utils.compute_subgraphs(model), [main])


if __name__ == "__main__":
  googletest.main()
