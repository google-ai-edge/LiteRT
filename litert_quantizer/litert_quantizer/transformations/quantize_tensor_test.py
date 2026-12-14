# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""test for quantize tensor."""

import logging
import pathlib

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from litert_quantizer import qtyping
from litert_quantizer.transformations import quantize_tensor
from litert_quantizer.transformations import transformation_utils
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils

TEST_DATA_PREFIX_PATH = test_utils.get_path_to_datafile("..")


class QuantizeTensorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._orig_test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/insert_dequant_test.tflite"
    )
    self._model = tfl_flatbuffer_utils.read_model(self._orig_test_model_path)

  def test_quantize_constant_tensor(self):
    """test quantizing a constant tensor."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    data = np.ones([1, 112, 112, 32], dtype=np.int8)
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.ones(1), np.ones(1), True, data
            ),
        )
    )
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    buffer_id = subgraph.tensors[7].buffer
    self.assertListEqual(
        np.array(model.buffers[buffer_id].data).tolist(),
        data.flatten().tolist(),
    )
    quant_param = subgraph.tensors[7].quantization
    self.assertListEqual(np.array(quant_param.scale).tolist(), [1])
    self.assertEqual(np.array(quant_param.zeroPoint).tolist(), [1])
    self.assertEqual(quant_param.quantizedDimension, 0)

  def test_quantize_activation_tensor(self):
    """test quantizing an activation tensor."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=4,
            model=model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([22]), np.array([127])
            ),
        )
    )
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    quant_param = subgraph.tensors[4].quantization
    self.assertListEqual(np.array(quant_param.scale).tolist(), [22])
    self.assertListEqual(np.array(quant_param.zeroPoint).tolist(), [127])
    self.assertEqual(quant_param.quantizedDimension, 0)

  def test_duplicate_quantization_is_detected(self):
    """test quantizing a constant tensor."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    data = np.ones([1, 112, 112, 32], dtype=np.int8)
    buffer_id = subgraph.tensors[7].buffer
    quant_params = qtyping.UniformQuantParams(
        8, None, np.ones(1), np.ones(1), True, data
    )
    orig_buffer_data = model.buffers[buffer_id].data

    # Buffer was written with the same quant params, don't overwrite.
    buffer_origin = {buffer_id: quant_params}
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=quant_params,
            buffer_origin=buffer_origin,  # pyrefly: ignore[bad-argument-type]
        )
    )

    # Transformation is still correctly applied.
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    tensor_quant_params = subgraph.tensors[7].quantization
    self.assertListEqual(np.array(tensor_quant_params.scale).tolist(), [1])
    self.assertEqual(np.array(tensor_quant_params.zeroPoint).tolist(), [1])
    self.assertEqual(tensor_quant_params.quantizedDimension, 0)

    # Quantized buffer was not packed.
    self.assertIs(model.buffers[buffer_id].data, orig_buffer_data)

  def test_overwriting_quantization_is_detected(self):
    """test quantizing a constant tensor."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    data = np.ones([1, 112, 112, 32], dtype=np.int8)
    buffer_id = subgraph.tensors[7].buffer
    quant_params_4bit = qtyping.UniformQuantParams(
        4, None, np.ones(1), np.ones(1), True, data
    )
    quant_params_8bit = qtyping.UniformQuantParams(
        8, None, np.ones(1), np.ones(1), True, data
    )
    orig_buffer_data = model.buffers[buffer_id].data

    # Buffer was already written but with different quant params, so it should
    # be overwritten.
    buffer_origin = {buffer_id: quant_params_4bit}
    with self.assertLogs(level=logging.WARNING) as logs:
      ret = quantize_tensor.quantize_tensor(
          transformation_utils.TransformationInput(
              tensor_id=7,
              model=model,
              subgraph=subgraph,
              producer=-1,
              consumers=[4],
              quant_params=quant_params_8bit,
              buffer_origin=buffer_origin,  # pyrefly: ignore[bad-argument-type]
          )
      )

    # Make sure a warning was logged.
    self.assertIn(
        "overriding other previously quantized data", "\n".join(logs.output)
    )

    # Transformation is still correctly applied.
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    tensor_quant_params = subgraph.tensors[7].quantization
    self.assertListEqual(np.array(tensor_quant_params.scale).tolist(), [1])
    self.assertEqual(np.array(tensor_quant_params.zeroPoint).tolist(), [1])
    self.assertEqual(tensor_quant_params.quantizedDimension, 0)

    # Quantized buffer was packed.
    self.assertIsNot(model.buffers[buffer_id].data, orig_buffer_data)
    self.assertIs(buffer_origin[buffer_id], quant_params_8bit)

  def test_quantize_tensor_with_per_channel_quantization(self):
    """test quantizing an activation tensor."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=4,
            model=model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.UniformQuantParams(
                8, 3, np.ones([22]), np.zeros([22])
            ),
        )
    )
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    quant_param = subgraph.tensors[4].quantization
    self.assertListEqual(
        np.array(quant_param.scale).tolist(), np.ones([22]).tolist()
    )
    self.assertListEqual(
        np.array(quant_param.zeroPoint).tolist(), np.zeros([22]).tolist()
    )
    self.assertEqual(quant_param.quantizedDimension, 3)

  def _quantize_multi_axis_tensor(
      self,
      tensor_shape: list[int],
      quantized_dimensions: tuple[int, ...],
      block_size: int,
      scale: np.ndarray,
  ) -> qtyping.QuantizationParametersT:
    """Quantizes tensor 4 with multi-axis params, returns its quantization."""
    subgraph = self._model.subgraphs[0]
    subgraph.tensors[4].shape = np.array(tensor_shape, dtype=np.int32)
    quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=4,
            model=self._model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.UniformQuantParams(
                num_bits=8,
                quantized_dimension=None,
                quantized_dimensions=quantized_dimensions,
                scale=scale,
                zero_point=np.zeros_like(scale),
                block_size=block_size,
            ),
        )
    )
    return subgraph.tensors[4].quantization

  @parameterized.named_parameters(
      dict(
          testcase_name="channelwise",
          tensor_shape=[2, 3, 64],
          quantized_dimensions=(0, 1),
          block_size=0,
          scale_shape=(2, 3, 1),
          expected_block_shape=[1, 1, 64],
          expected_block_size=64,
      ),
      dict(
          testcase_name="blockwise",
          tensor_shape=[2, 3, 64],
          quantized_dimensions=(0, 1),
          block_size=32,
          scale_shape=(2, 3, 2),
          expected_block_shape=[1, 1, 32],
          expected_block_size=32,
      ),
      dict(
          testcase_name="blocks_not_along_last_dim",
          tensor_shape=[2, 3, 64],
          quantized_dimensions=(0, 2),
          block_size=0,
          scale_shape=(2, 1, 64),
          expected_block_shape=[1, 3, 1],
          expected_block_size=0,
      ),
      dict(
          testcase_name="channelwise_4d",
          tensor_shape=[2, 3, 1, 64],
          quantized_dimensions=(0, 1),
          block_size=0,
          scale_shape=(2, 3, 1, 1),
          expected_block_shape=[1, 1, 1, 64],
          expected_block_size=64,
      ),
      dict(
          testcase_name="blockwise_4d",
          tensor_shape=[2, 3, 1, 64],
          quantized_dimensions=(0, 1),
          block_size=32,
          scale_shape=(2, 3, 1, 2),
          expected_block_shape=[1, 1, 1, 32],
          expected_block_size=32,
      ),
  )
  def test_quantize_tensor_with_multi_axis_quantization_block_shape(
      self,
      tensor_shape,
      quantized_dimensions,
      block_size,
      scale_shape,
      expected_block_shape,
      expected_block_size,
  ):
    details = self._quantize_multi_axis_tensor(
        tensor_shape, quantized_dimensions, block_size, np.ones(scale_shape)
    ).details
    self.assertSequenceEqual(list(details.blockShape), expected_block_shape)
    self.assertEqual(details.blockSize, expected_block_size)

  def test_quantize_tensor_with_multi_axis_quantization_writes_scales(self):
    scale = np.random.uniform(size=(2, 3, 2))
    quant_param = self._quantize_multi_axis_tensor(
        tensor_shape=[2, 3, 64],
        quantized_dimensions=(0, 1),
        block_size=32,
        scale=scale,
    )
    self.assertEqual(
        quant_param.detailsType,
        qtyping.QuantizationDetails.BlockwiseQuantization,
    )
    self.assertEqual(quant_param.details.zeroPoints, -1)
    scales_tensor = self._model.subgraphs[0].tensors[quant_param.details.scales]
    self.assertEqual(scales_tensor.type, qtyping.TensorType.FLOAT32)
    np.testing.assert_array_equal(
        tfl_flatbuffer_utils.get_tensor_data(
            scales_tensor, self._model.buffers
        ),
        scale.astype(np.float32),
    )

  def test_quantize_tensor_with_multi_axis_quantization_bad_scale_shape_fails(
      self,
  ):
    with self.assertRaisesRegex(
        ValueError, r"does not match the expected shape \(2, 3, 2\)"
    ):
      self._quantize_multi_axis_tensor(
          tensor_shape=[2, 3, 64],
          quantized_dimensions=(0, 1),
          block_size=32,
          scale=np.ones((2, 3, 4)),
      )

  def test_quantize_tensor_with_nonlinear_quantization(self):
    """test quantizing an activation tensor with non-linear quantization."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=4,
            model=model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.NonLinearQuantParams(16, None),
        )
    )
    self.assertEqual(subgraph.tensors[4].type, qtyping.TensorType.FLOAT16)

  def test_blockwise_quantization_with_zero_point(self):
    """Test blockwise quantization with explicit zero point."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    tensor_wh = 112
    test_tensor_id = 7
    data = np.ones([1, tensor_wh, tensor_wh, 32]).astype(np.int8)
    quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=test_tensor_id,
            model=model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.UniformQuantParams(
                num_bits=8,
                quantized_dimension=None,
                scale=np.ones([1, tensor_wh, tensor_wh, 1]).astype(np.float16),
                zero_point=np.zeros([1, tensor_wh, tensor_wh, 1]),
                symmetric=True,
                quantized_data=data,
                block_size=32,
            ),
        )
    )
    quant_param = subgraph.tensors[test_tensor_id].quantization
    self.assertEqual(
        quant_param.detailsType,
        qtyping.QuantizationDetails.BlockwiseQuantization,
    )
    self.assertEqual(quant_param.details.blockSize, 32)
    # Check if the scale and zero point tensors are inserted correctly.
    self.assertEqual(quant_param.details.scales, 9)
    # So far we don't have zero point in blockwise quantization.
    self.assertEqual(quant_param.details.zeroPoints, -1)

  def test_int2_constant_packed_correctly(self):
    subgraph = self._model.subgraphs[0]
    model = self._model
    data = np.array(
        [
            0b00,  # First byte
            0b01,
            0b10,
            0b11,
            0b11,  # Second byte
            0b10,
            0b01,
            0b00,
            0b10,  # Third byte, four bits of padding will be added.
            0b11,
        ],
        dtype=np.int8,
    )
    expected = np.array([0b11100100, 0b00011011, 0b00001110])
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=qtyping.UniformQuantParams(
                2, None, np.ones(1), np.ones(1), True, data
            ),
        )
    )
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    buffer_id = subgraph.tensors[7].buffer
    np.testing.assert_array_equal(model.buffers[buffer_id].data, expected)
    quant_param = subgraph.tensors[7].quantization
    np.testing.assert_array_equal(quant_param.scale, [1])
    np.testing.assert_array_equal(quant_param.zeroPoint, [1])
    self.assertEqual(quant_param.quantizedDimension, 0)

  def test_int4_constant_packed_correctly(self):
    subgraph = self._model.subgraphs[0]
    model = self._model
    data = np.array(
        [
            0x0,
            0x1,
            0x2,
            0x3,
            0x4,
            0x5,
            0x6,
            0x7,
            0x8,
            0x9,
            0xA,
            0xB,
            0xC,
            0xD,
            0xE,
        ],
        dtype=np.int8,
    )
    expected = np.array([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0x0E])
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=qtyping.UniformQuantParams(
                4, None, np.ones(1), np.ones(1), True, data
            ),
        )
    )
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    buffer_id = subgraph.tensors[7].buffer
    np.testing.assert_array_equal(model.buffers[buffer_id].data, expected)
    quant_param = subgraph.tensors[7].quantization
    np.testing.assert_array_equal(quant_param.scale, [1])
    np.testing.assert_array_equal(quant_param.zeroPoint, [1])
    self.assertEqual(quant_param.quantizedDimension, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name="int5",
          num_bits=5,
      ),
      dict(
          testcase_name="int3",
          num_bits=3,
      ),
  )
  def test_int_constant_not_packed(self, num_bits):
    subgraph = self._model.subgraphs[0]
    model = self._model
    tensor_id = 7
    data = np.array([0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7], dtype=np.int8)
    expected = np.array([0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7])
    ret = quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=tensor_id,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=qtyping.UniformQuantParams(
                num_bits=num_bits,
                quantized_dimension=None,
                scale=np.ones(1),
                zero_point=np.ones(1),
                symmetric=True,
                quantized_data=data,
            ),
        )
    )
    self.assertEqual(ret.op_id, 0)
    self.assertEqual(ret.num_ops_added, 0)
    buffer_id = subgraph.tensors[tensor_id].buffer
    np.testing.assert_array_equal(model.buffers[buffer_id].data, expected)
    quant_param = subgraph.tensors[tensor_id].quantization
    np.testing.assert_array_equal(quant_param.scale, [1])
    np.testing.assert_array_equal(quant_param.zeroPoint, [1])
    self.assertEqual(quant_param.quantizedDimension, 0)

  _WEIGHT_TENSOR_ID = 7

  def _make_uniform_quant_params(
      self,
      scale_value: float = 1.0,
      quantized_data: np.ndarray | None = None,
      deferred_quantization: bool = False,
  ) -> qtyping.UniformQuantParams:
    return qtyping.UniformQuantParams(
        num_bits=8,
        quantized_dimension=0,
        scale=np.array([scale_value], dtype=np.float32),
        zero_point=np.zeros(1, dtype=np.int32),
        quantized_data=quantized_data,
        deferred_quantization=deferred_quantization,
    )

  def _run_quantize_tensor(
      self,
      quant_params: qtyping.UniformQuantParams,
      tensor_id: int = _WEIGHT_TENSOR_ID,
      buffer_origin: (
          dict[int, qtyping.UniformQuantParams | qtyping.NonLinearQuantParams]
          | None
      ) = None,
  ) -> qtyping.TransformationInfo:
    return quantize_tensor.quantize_tensor(
        transformation_utils.TransformationInput(
            tensor_id=tensor_id,
            model=self._model,
            subgraph=self._model.subgraphs[0],
            producer=-1,
            consumers=[4],
            quant_params=quant_params,
            buffer_origin={} if buffer_origin is None else buffer_origin,
        )
    )

  def _add_shared_tensor(
      self,
      name: bytes,
      shape: list[int] | None = None,
      tensor_type: int | None = None,
  ) -> int:
    subgraph = self._model.subgraphs[0]
    first_tensor = subgraph.tensors[self._WEIGHT_TENSOR_ID]
    shared_tensor = qtyping.TensorT()
    shared_tensor.name = name
    shared_tensor.buffer = first_tensor.buffer
    shared_tensor.type = (
        first_tensor.type if tensor_type is None else tensor_type
    )
    shared_tensor.shape = (
        list(first_tensor.shape) if shape is None else shape
    )
    subgraph.tensors.append(shared_tensor)
    return len(subgraph.tensors) - 1

  def test_deferred_quantization_records_buffer_and_clears_data(self):
    subgraph = self._model.subgraphs[0]
    buffer_id = subgraph.tensors[self._WEIGHT_TENSOR_ID].buffer
    orig_data = self._model.buffers[buffer_id].data
    orig_type = subgraph.tensors[self._WEIGHT_TENSOR_ID].type
    quant_params = self._make_uniform_quant_params(deferred_quantization=True)
    buffer_origin = {}
    self._run_quantize_tensor(quant_params, buffer_origin=buffer_origin)

    self.assertIsNone(self._model.buffers[buffer_id].data)
    deferred = getattr(self._model, "deferred_quant_buffers")
    self.assertIn(buffer_id, deferred)
    self.assertIs(deferred[buffer_id].source_data, orig_data)
    self.assertEqual(deferred[buffer_id].source_type, orig_type)
    self.assertIs(deferred[buffer_id].quant_params, quant_params)
    self.assertIs(buffer_origin[buffer_id], quant_params)

  def test_none_quantized_data_without_deferred_flag_does_not_defer(self):
    subgraph = self._model.subgraphs[0]
    buffer_id = subgraph.tensors[self._WEIGHT_TENSOR_ID].buffer
    orig_data = self._model.buffers[buffer_id].data
    self._run_quantize_tensor(self._make_uniform_quant_params())
    self.assertIs(self._model.buffers[buffer_id].data, orig_data)
    self.assertIsNone(getattr(self._model, "deferred_quant_buffers", None))

  def test_deferred_quantization_with_quantized_data_raises(self):
    quant_params = self._make_uniform_quant_params(
        quantized_data=np.zeros(4, dtype=np.int8),
        deferred_quantization=True,
    )
    with self.assertRaisesRegex(
        ValueError, "cannot set both deferred_quantization=True"
    ):
      self._run_quantize_tensor(quant_params)

  def test_deferred_quantization_with_missing_buffer_data_raises(self):
    subgraph = self._model.subgraphs[0]
    buffer_id = subgraph.tensors[self._WEIGHT_TENSOR_ID].buffer
    self._model.buffers[buffer_id].data = None
    with self.assertRaisesRegex(ValueError, "buffer has no data"):
      self._run_quantize_tensor(
          self._make_uniform_quant_params(deferred_quantization=True)
      )

  def test_buffer_quantized_deferred_then_eager_raises(self):
    buffer_origin = {}
    self._run_quantize_tensor(
        self._make_uniform_quant_params(deferred_quantization=True),
        buffer_origin=buffer_origin,
    )
    eager_params = self._make_uniform_quant_params(
        quantized_data=np.zeros(4, dtype=np.int8)
    )
    with self.assertRaisesRegex(
        ValueError, "already scheduled for deferred quantization"
    ):
      self._run_quantize_tensor(eager_params, buffer_origin=buffer_origin)

  def test_buffer_quantized_eager_then_deferred_raises(self):
    buffer_origin = {}
    self._run_quantize_tensor(
        self._make_uniform_quant_params(
            quantized_data=np.zeros(4, dtype=np.int8)
        ),
        buffer_origin=buffer_origin,
    )
    with self.assertRaisesRegex(ValueError, "already quantized eagerly"):
      self._run_quantize_tensor(
          self._make_uniform_quant_params(deferred_quantization=True),
          buffer_origin=buffer_origin,
      )

  def test_shared_deferred_buffer_with_matching_params_succeeds(self):
    buffer_origin = {}
    second_tensor_id = self._add_shared_tensor(b"shared_match")
    deferred_params = self._make_uniform_quant_params(
        deferred_quantization=True
    )
    self._run_quantize_tensor(deferred_params, buffer_origin=buffer_origin)
    self._run_quantize_tensor(
        deferred_params,
        tensor_id=second_tensor_id,
        buffer_origin=buffer_origin,
    )
    subgraph = self._model.subgraphs[0]
    self.assertEqual(
        subgraph.tensors[second_tensor_id].type, qtyping.TensorType.INT8
    )

  def test_repeated_deferred_call_on_same_tensor_succeeds(self):
    buffer_origin = {}
    deferred_params = self._make_uniform_quant_params(
        deferred_quantization=True
    )
    self._run_quantize_tensor(deferred_params, buffer_origin=buffer_origin)
    # Revisiting the same tensor after its type is mutated to INT8 must succeed.
    self._run_quantize_tensor(
        self._make_uniform_quant_params(deferred_quantization=True),
        buffer_origin=buffer_origin,
    )
    subgraph = self._model.subgraphs[0]
    self.assertEqual(
        subgraph.tensors[self._WEIGHT_TENSOR_ID].type, qtyping.TensorType.INT8
    )

  def test_shared_deferred_buffer_with_conflicting_params_raises(self):
    buffer_origin = {}
    second_tensor_id = self._add_shared_tensor(b"shared_param_mismatch")
    self._run_quantize_tensor(
        self._make_uniform_quant_params(
            scale_value=1.0, deferred_quantization=True
        ),
        buffer_origin=buffer_origin,
    )
    with self.assertRaisesRegex(
        ValueError, "conflicting quantization parameters"
    ):
      self._run_quantize_tensor(
          self._make_uniform_quant_params(
              scale_value=2.0, deferred_quantization=True
          ),
          tensor_id=second_tensor_id,
          buffer_origin=buffer_origin,
      )

  @parameterized.named_parameters(
      dict(testcase_name="mismatched_shape", shape=[1], tensor_type=None),
      dict(
          testcase_name="mismatched_source_type",
          shape=None,
          tensor_type=qtyping.TensorType.FLOAT16,
      ),
  )
  def test_shared_deferred_buffer_with_mismatched_metadata_raises(
      self, shape, tensor_type
  ):
    buffer_origin = {}
    second_tensor_id = self._add_shared_tensor(
        b"shared_mismatch", shape=shape, tensor_type=tensor_type
    )
    deferred_params = self._make_uniform_quant_params(
        deferred_quantization=True
    )
    self._run_quantize_tensor(deferred_params, buffer_origin=buffer_origin)
    with self.assertRaisesRegex(ValueError, "conflicts with existing deferred"):
      self._run_quantize_tensor(
          deferred_params,
          tensor_id=second_tensor_id,
          buffer_origin=buffer_origin,
      )


if __name__ == "__main__":
  absltest.main()
