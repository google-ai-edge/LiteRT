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

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType


def _constant_tensor(
    values: np.ndarray, element_type: ElementType, raw: bytes | None = None
) -> ir.Tensor:
  """A constant tensor of a fresh single-subgraph model."""
  model = ir.Model.create()
  subgraph = model.add_subgraph("main")
  return subgraph.add_tensor(
      shape=values.shape,
      element_type=element_type,
      name="weights",
      weights=values.tobytes() if raw is None else raw,
  )


class TablesTest(parameterized.TestCase):

  @parameterized.parameters(
      (ElementType.FLOAT32, np.float32, "f32"),
      (ElementType.FLOAT16, np.float16, "f16"),
      (ElementType.INT64, np.int64, "si64"),
      (ElementType.INT32, np.int32, "si32"),
      (ElementType.INT16, np.int16, "si16"),
      (ElementType.INT8, np.int8, "si8"),
      (ElementType.UINT8, np.uint8, "ui8"),
      (ElementType.UINT16, np.uint16, "ui16"),
      (ElementType.UINT32, np.uint32, "ui32"),
      (ElementType.UINT64, np.uint64, "ui64"),
      (ElementType.BOOL, np.bool_, "i1"),
      (ElementType.INT4, np.int8, "si4"),
      (ElementType.INT2, np.int8, "si2"),
  )
  def test_mappings(self, element_type, numpy_type, facade_name):
    self.assertTrue(dtypes.is_supported(element_type))
    self.assertEqual(dtypes.numpy_dtype(element_type), np.dtype(numpy_type))
    self.assertEqual(str(dtypes.facade_dtype(element_type)), facade_name)
    self.assertEqual(
        dtypes.element_type_of(dtypes.facade_dtype(element_type)),
        element_type,
    )
    self.assertEqual(
        dtypes.numpy_dtype_of(dtypes.facade_dtype(element_type)),
        np.dtype(numpy_type),
    )

  @parameterized.parameters(
      ElementType.NONE,
      ElementType.FLOAT64,
      ElementType.BFLOAT16,
      ElementType.COMPLEX64,
  )
  def test_unsupported_element_types(self, element_type):
    self.assertFalse(dtypes.is_supported(element_type))
    with self.assertRaisesRegex(dtypes.UnsupportedDTypeError, "Unsupported"):
      dtypes.numpy_dtype(element_type)
    with self.assertRaises(dtypes.UnsupportedDTypeError):
      dtypes.facade_dtype(element_type)

  def test_unknown_integer_values(self):
    self.assertFalse(dtypes.is_supported(1234))
    self.assertEqual(dtypes.element_type_name(1234), "1234")
    with self.assertRaisesRegex(dtypes.UnsupportedDTypeError, "1234"):
      dtypes.numpy_dtype(1234)

  def test_element_type_name(self):
    self.assertEqual(dtypes.element_type_name(ElementType.INT4), "INT4")
    self.assertEqual(
        dtypes.element_type_name(int(ElementType.FLOAT32)), "FLOAT32"
    )

  def test_numpy_round_trip(self):
    for element_type in (
        ElementType.FLOAT32,
        ElementType.FLOAT16,
        ElementType.INT64,
        ElementType.INT32,
        ElementType.INT16,
        ElementType.INT8,
        ElementType.UINT8,
        ElementType.UINT16,
        ElementType.UINT32,
        ElementType.UINT64,
        ElementType.BOOL,
    ):
      self.assertEqual(
          dtypes.element_type_from_numpy(dtypes.numpy_dtype(element_type)),
          element_type,
      )
    # Anything `np.dtype` accepts works; sub-byte storage maps to INT8.
    self.assertEqual(
        dtypes.element_type_from_numpy("float16"), ElementType.FLOAT16
    )
    self.assertEqual(
        dtypes.element_type_from_numpy(dtypes.numpy_dtype(ElementType.INT4)),
        ElementType.INT8,
    )
    self.assertEqual(
        dtypes.facade_dtype_from_numpy(np.dtype(np.bool_)), ca.bool_
    )
    with self.assertRaisesRegex(dtypes.UnsupportedDTypeError, "float64"):
      dtypes.element_type_from_numpy(np.float64)
    with self.assertRaises(dtypes.UnsupportedDTypeError):
      dtypes.facade_dtype_from_numpy(np.complex64)
    with self.assertRaises(dtypes.UnsupportedDTypeError):
      dtypes.element_type_of(ca.float64)

  def test_predicates(self):
    self.assertTrue(dtypes.is_floating(ElementType.FLOAT16))
    self.assertFalse(dtypes.is_floating(ElementType.INT8))
    self.assertTrue(dtypes.is_integer(ElementType.UINT8))
    self.assertTrue(dtypes.is_integer(ElementType.INT4))
    self.assertFalse(dtypes.is_integer(ElementType.BOOL))
    self.assertFalse(dtypes.is_integer(ElementType.FLOAT32))
    self.assertTrue(dtypes.is_sub_byte(ElementType.INT4))
    self.assertTrue(dtypes.is_sub_byte(ElementType.INT2))
    self.assertFalse(dtypes.is_sub_byte(ElementType.INT8))
    self.assertEqual(dtypes.packed_bits(ElementType.INT4), 4)
    self.assertEqual(dtypes.packed_bits(ElementType.INT2), 2)
    self.assertIsNone(dtypes.packed_bits(ElementType.INT8))
    self.assertTrue(dtypes.is_floating_dtype(ca.float32))
    self.assertFalse(dtypes.is_floating_dtype(ca.int4))

  def test_all_finite_in_float16(self):
    self.assertTrue(dtypes.all_finite_in_float16(np.array([1.0, -65504.0])))
    self.assertFalse(dtypes.all_finite_in_float16(np.array([1.0, 7e4])))
    self.assertFalse(dtypes.all_finite_in_float16(np.array([np.nan])))


class UnpackTest(googletest.TestCase):

  def test_int4_low_nibble_first(self):
    # 0x7F -> [-1 (0xF), 7]; 0x80 -> [0, -8]; 0x21 -> [1, 2].
    np.testing.assert_array_equal(
        dtypes.unpack_sub_byte(bytes([0x7F, 0x80, 0x21]), 4, 6),
        np.array([-1, 7, 0, -8, 1, 2], dtype=np.int8),
    )

  def test_int4_odd_count(self):
    np.testing.assert_array_equal(
        dtypes.unpack_sub_byte(bytes([0x7F, 0x03]), 4, 3),
        np.array([-1, 7, 3], dtype=np.int8),
    )

  def test_int2_low_crumb_first(self):
    # 0b11_10_01_00 -> [0, 1, -2, -1].
    np.testing.assert_array_equal(
        dtypes.unpack_sub_byte(bytes([0b11100100]), 2, 4),
        np.array([0, 1, -2, -1], dtype=np.int8),
    )

  def test_accepts_memoryview(self):
    np.testing.assert_array_equal(
        dtypes.unpack_sub_byte(memoryview(bytes([0x21])), 4, 2), [1, 2]
    )

  def test_short_buffer(self):
    with self.assertRaisesRegex(ValueError, "Need 2 bytes"):
      dtypes.unpack_sub_byte(bytes([0]), 4, 3)

  def test_bad_width(self):
    with self.assertRaisesRegex(ValueError, "sub-byte width"):
      dtypes.unpack_sub_byte(bytes([0]), 3, 1)


class PackTest(parameterized.TestCase):

  def test_int4_low_nibble_first(self):
    packed = dtypes.pack_sub_byte(np.array([-1, 7, 0, -8, 1, 2], np.int8), 4)
    self.assertEqual(packed.dtype, np.uint8)
    np.testing.assert_array_equal(packed, [0x7F, 0x80, 0x21])

  def test_int4_odd_count_pads_with_zero(self):
    packed = dtypes.pack_sub_byte(np.array([-1, 7, 3], np.int8), 4)
    np.testing.assert_array_equal(packed, [0x7F, 0x03])

  def test_int2_low_crumb_first(self):
    packed = dtypes.pack_sub_byte(np.array([0, 1, -2, -1], np.int8), 2)
    np.testing.assert_array_equal(packed, [0b11100100])

  @parameterized.parameters((4, 7), (4, 8), (2, 5), (2, 4))
  def test_round_trip(self, bits, count):
    limit = 1 << (bits - 1)
    values = np.arange(count, dtype=np.int8) % (2 * limit) - limit
    packed = dtypes.pack_sub_byte(values.reshape(-1, 1), bits)
    self.assertLen(packed, -(-count // (8 // bits)))
    np.testing.assert_array_equal(
        dtypes.unpack_sub_byte(packed, bits, count), values
    )

  def test_empty(self):
    self.assertEmpty(dtypes.pack_sub_byte(np.zeros(0, np.int8), 4))

  def test_out_of_range(self):
    with self.assertRaisesRegex(ValueError, r"\[-8, 7\]"):
      dtypes.pack_sub_byte(np.array([8], np.int8), 4)
    with self.assertRaisesRegex(ValueError, r"\[-2, 1\]"):
      dtypes.pack_sub_byte(np.array([-3], np.int8), 2)

  def test_bad_width(self):
    with self.assertRaisesRegex(ValueError, "sub-byte width"):
      dtypes.pack_sub_byte(np.zeros(1, np.int8), 8)


class ParseConstantBufferTest(googletest.TestCase):

  def test_float32(self):
    expected = np.array([[1.5, -2.0], [0.25, 8.0]], dtype=np.float32)
    parsed = dtypes.parse_constant_buffer(
        expected.tobytes(), ElementType.FLOAT32, (2, 2)
    )
    np.testing.assert_array_equal(parsed, expected)
    self.assertTrue(parsed.flags.writeable)
    self.assertTrue(parsed.flags.owndata)

  def test_scalar(self):
    parsed = dtypes.parse_constant_buffer(
        np.int64(-7).tobytes(), ElementType.INT64, ()
    )
    self.assertEqual(parsed.shape, ())
    self.assertEqual(parsed, -7)

  def test_empty(self):
    parsed = dtypes.parse_constant_buffer(b"", ElementType.INT32, (0,))
    self.assertEqual(parsed.shape, (0,))
    self.assertEqual(parsed.dtype, np.int32)

  def test_accepts_read_only_views(self):
    data = np.frombuffer(np.arange(3, dtype=np.int16).tobytes(), np.uint8)
    self.assertFalse(data.flags.writeable)
    parsed = dtypes.parse_constant_buffer(data, ElementType.INT16, (3,))
    np.testing.assert_array_equal(parsed, [0, 1, 2])
    parsed = dtypes.parse_constant_buffer(
        memoryview(data.tobytes()), ElementType.INT16, (3,)
    )
    np.testing.assert_array_equal(parsed, [0, 1, 2])

  def test_sub_byte(self):
    parsed = dtypes.parse_constant_buffer(
        bytes([0x7F, 0x80]), ElementType.INT4, (2, 2)
    )
    np.testing.assert_array_equal(parsed, [[-1, 7], [0, -8]])
    self.assertEqual(parsed.dtype, np.int8)

  def test_bool(self):
    parsed = dtypes.parse_constant_buffer(bytes([1, 0]), ElementType.BOOL, (2,))
    np.testing.assert_array_equal(parsed, [True, False])

  def test_short_buffer(self):
    with self.assertRaisesRegex(ValueError, "needs 16"):
      dtypes.parse_constant_buffer(bytes(8), ElementType.FLOAT32, (4,))

  def test_dynamic_shape(self):
    with self.assertRaisesRegex(ValueError, "static shapes"):
      dtypes.parse_constant_buffer(bytes(8), ElementType.FLOAT32, (-1, 2))

  def test_unsupported_type(self):
    with self.assertRaises(dtypes.UnsupportedDTypeError):
      dtypes.parse_constant_buffer(bytes(8), ElementType.FLOAT64, (1,))


class ConstantArrayTest(googletest.TestCase):

  def test_reads_ir_weights(self):
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = _constant_tensor(values, ElementType.FLOAT32)
    array = dtypes.constant_array(tensor)
    np.testing.assert_array_equal(array, values)
    self.assertEqual(array.dtype, np.float32)
    self.assertTrue(array.flags.writeable)

  def test_reads_packed_int4_weights(self):
    values = np.array([[-8, -1, 0], [1, 7, 3]], dtype=np.int8)
    tensor = _constant_tensor(
        values, ElementType.INT4, dtypes.pack_sub_byte(values, 4).tobytes()
    )
    np.testing.assert_array_equal(dtypes.constant_array(tensor), values)

  def test_rejects_activations(self):
    model = ir.Model.create()
    tensor = model.add_subgraph("main").add_tensor(
        shape=(2,), element_type=ElementType.FLOAT32, name="x"
    )
    with self.assertRaisesRegex(ValueError, "'x'.* not a constant"):
      dtypes.constant_array(tensor)

  def test_reads_zero_sized_constant_without_weights_bytes(self):
    model = ir.Model.create()
    tensor = model.add_subgraph("main").add_tensor(
        shape=(0,), element_type=ElementType.INT32, name="empty"
    )
    self.assertTrue(tensor.is_constant)
    self.assertIsNone(tensor.weights_bytes)
    array = dtypes.constant_array(tensor)
    self.assertEqual(array.shape, (0,))
    self.assertEqual(array.dtype, np.int32)


class DescribeTensorTest(googletest.TestCase):

  def test_named_and_unnamed(self):
    subgraph = ir.Model.create().add_subgraph("main")
    unnamed = subgraph.add_tensor(shape=(2,), element_type=ElementType.INT8)
    named = subgraph.add_tensor(
        shape=(2,), element_type=ElementType.INT8, name="x"
    )
    self.assertEqual(dtypes.describe_tensor(unnamed), "0")
    self.assertEqual(dtypes.describe_tensor(named), "1 ('x')")


class StorageTypeTest(parameterized.TestCase):

  def test_threshold(self):
    # Changing the threshold changes which weights compile on ANE.
    self.assertEqual(dtypes.INT2_TO_INT4_MIN_ELEMENTS, 1024)

  @parameterized.named_parameters(
      ("small_int2", ElementType.INT2, 1023, ElementType.INT2),
      ("large_int2", ElementType.INT2, 1024, ElementType.INT4),
      ("larger_int2", ElementType.INT2, 4096, ElementType.INT4),
      ("int4", ElementType.INT4, 4096, ElementType.INT4),
      ("int8", ElementType.INT8, 4096, ElementType.INT8),
      ("float32", ElementType.FLOAT32, 4096, ElementType.FLOAT32),
  )
  def test_constant_storage_type(self, element_type, size, expected):
    self.assertEqual(dtypes.constant_storage_type(element_type, size), expected)

  @parameterized.named_parameters(
      ("int2_as_int4", ElementType.INT2, ca.int4, ElementType.INT4),
      ("int2_as_int2", ElementType.INT2, ca.int2, ElementType.INT2),
      ("int4", ElementType.INT4, ca.int4, ElementType.INT4),
      ("int8", ElementType.INT8, ca.int8, ElementType.INT8),
  )
  def test_value_storage_type(self, element_type, dtype, expected):
    self.assertEqual(dtypes.value_storage_type(element_type, dtype), expected)


class MakeConstantTest(googletest.TestCase):

  def _graph(self, scope):
    return scope.new_graph(
        "main", [coreai_adapter.PortSpec("x", (2, 4), ca.float32)]
    )

  def test_rejects_wrong_storage_dtype(self):
    with coreai_adapter.module_scope() as scope:
      graph = self._graph(scope)
      with graph.block():
        with self.assertRaisesRegex(ValueError, "Expected a int8 array"):
          dtypes.make_array_constant(np.zeros(2, np.int32), ElementType.INT4)
        with self.assertRaisesRegex(ValueError, r"INT4: .*\[-8, 7\]"):
          dtypes.make_array_constant(np.array([8], np.int8), ElementType.INT4)
        graph.set_outputs({"y": graph.arguments[0]})

  def test_constant_types(self):
    with coreai_adapter.module_scope() as scope:
      graph = self._graph(scope)
      with graph.block():
        for element_type, array in (
            (ElementType.FLOAT16, np.ones(2, np.float16)),
            (ElementType.INT64, np.ones(2, np.int64)),
            (ElementType.BOOL, np.ones(2, np.bool_)),
            (ElementType.INT4, np.ones(2, np.int8)),
            (ElementType.INT2, np.ones(2, np.int8)),
        ):
          value = dtypes.make_array_constant(array, element_type)
          self.assertEqual(
              coreai_adapter.dtype_of(value), dtypes.facade_dtype(element_type)
          )
          self.assertEqual(coreai_adapter.shape_of(value), (2,))
        graph.set_outputs({"y": graph.arguments[0]})

  def test_ir_constants_compute_correctly(self):
    float_values = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)
    int4_values = np.array([[-8, -1, 0, 1], [7, 3, -2, 5]], dtype=np.int8)
    int2_values = np.array([[-2, -1, 0, 1], [1, 0, -1, -2]], dtype=np.int8)
    float_tensor = _constant_tensor(float_values, ElementType.FLOAT32)
    int4_tensor = _constant_tensor(
        int4_values,
        ElementType.INT4,
        dtypes.pack_sub_byte(int4_values, 4).tobytes(),
    )
    int2_tensor = _constant_tensor(
        int2_values,
        ElementType.INT2,
        dtypes.pack_sub_byte(int2_values, 2).tobytes(),
    )
    with coreai_adapter.module_scope() as scope:
      graph = self._graph(scope)
      with graph.block():
        (x,) = graph.arguments
        floats = dtypes.make_constant(float_tensor)
        int4 = dtypes.make_constant(int4_tensor)
        int2 = dtypes.make_constant(int2_tensor)
        self.assertEqual(coreai_adapter.dtype_of(int4), ca.int4)
        graph.set_outputs({
            "float": ca.broadcasting_add(x, floats),
            "int4": ca.broadcasting_add(x, ca.cast(int4, ca.float32)),
            "int2": ca.broadcasting_add(x, ca.cast(int2, ca.float32)),
        })
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    x_data = np.full((2, 4), 0.5, dtype=np.float32)
    outputs = coreai_adapter.run_asset(path, "main", {"x": x_data})
    np.testing.assert_allclose(outputs["float"], x_data + float_values)
    np.testing.assert_array_equal(outputs["int4"], x_data + int4_values)
    np.testing.assert_array_equal(outputs["int2"], x_data + int2_values)


if __name__ == "__main__":
  googletest.main()
