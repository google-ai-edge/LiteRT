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

"""E2E tests for the quantizer for model with fully connected op."""

from collections.abc import Sequence
import copy
import logging
import pathlib
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from litert_quantizer import qtyping
from litert_quantizer import quantizer
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils


_ComputePrecision = qtyping.ComputePrecision
_OpName = qtyping.TFLOperationName
_TensorQuantConfig = qtyping.TensorQuantizationConfig
_OpQuantConfig = qtyping.OpQuantizationConfig
_AlgorithmName = quantizer.AlgorithmName

_TEST_MODEL_FOLDER = test_utils.get_path_to_datafile(
    '../models/dequantized_weights/'
)


def _unpack_int2(packed: np.ndarray) -> np.ndarray:
  """Unpacks 4 signed 2-bit values per byte in little-endian lane order."""
  unpacked = np.empty(packed.size * 4, dtype=np.int8)
  for lane in range(4):
    crumb = (packed >> (2 * lane)) & 0x03
    unpacked[lane::4] = ((crumb ^ 0x02) - 0x02).astype(np.int8)
  return unpacked


# TODO: b/398335637 - Better ways to construct op configs for different cases.
class FullyConnectedTest(test_utils.BaseOpTestCase):

  def setUp(self):
    super().setUp()
    self._op_name = _OpName.FULLY_CONNECTED

  @parameterized.product(
      # (algorithm_name, weight_tolerance, output_tolerance)
      algorithm_and_tolerances=[
          (_AlgorithmName.DEQUANTIZED_WEIGHT_RECOVERY, 1e-5, 1e-5),
          (_AlgorithmName.MIN_MAX_UNIFORM_QUANT, 1e-2, 1e-1),
          (_AlgorithmName.OCTAV, 1e-3, 1e-1),
          # Only check size reduction for MSE.
          (_AlgorithmName.MSE, 10, 10),
      ],
      # (model_name, granularity)
      model_and_granularity=[
          (
              'tensor_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.TENSORWISE,
          ),
          (
              'channel_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.CHANNELWISE,
          ),
      ],
      weight_bit_width=[4, 8],
  )
  def test_weight_only_quantization_accuracy_and_size_within_tolerance(
      self, algorithm_and_tolerances, model_and_granularity, weight_bit_width
  ):
    algorithm_key, weight_tolerance, output_tolerance = algorithm_and_tolerances
    model, granularity = model_and_granularity
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=weight_bit_width,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.FLOAT,
        explicit_dequantize=True,
    )
    expected_model_size_reduction = (
        80 if op_config.weight_tensor_config.num_bits == 4 else 65
    )
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.named_parameters(
      # `*_i4rangedvalues_fc.tflite` weights span INT4-range values with
      # `in_features=128`, so 2-bit min-max quantization has higher baseline
      # error (~0.16 / ~21.1 tensorwise, ~0.25 / ~32.8 channelwise). Bounds sit
      # just above those measured MSEs.
      dict(
          testcase_name='tensorwise',
          model='tensor_i4rangedvalues_fc.tflite',
          granularity=qtyping.QuantGranularity.TENSORWISE,
          weight_tolerance=0.2,
          output_tolerance=25.0,
      ),
      dict(
          testcase_name='channelwise',
          model='channel_i4rangedvalues_fc.tflite',
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          weight_tolerance=0.3,
          output_tolerance=36.0,
      ),
  )
  def test_int2_weight_only_quantization_accuracy_and_size_within_tolerance(
      self,
      model: str,
      granularity: qtyping.QuantGranularity,
      weight_tolerance: float,
      output_tolerance: float,
  ):
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=2,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.FLOAT,
        explicit_dequantize=True,
    )
    self.assert_quantization_accuracy_and_size(
        _AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction=85,
        weight_tolerance=weight_tolerance,
        output_tolerance=output_tolerance,
    )

  def test_blockwise_dequantized_weight_recovery_accuracy_and_size(self):
    model = 'blockwise_i4rangedvalues_fc.tflite'
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4,
            symmetric=True,
            granularity=qtyping.QuantGranularity.BLOCKWISE_32,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    weight_tolerance = 1e-4
    output_tolerance = 1.5e-1
    expected_model_size_reduction = 75
    self.assert_quantization_accuracy_and_size(
        _AlgorithmName.DEQUANTIZED_WEIGHT_RECOVERY,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.product(
      algorithms=[
          _AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          _AlgorithmName.OCTAV,
          _AlgorithmName.AWQ,
      ],
      granularity=[
          qtyping.QuantGranularity.BLOCKWISE_32,
          qtyping.QuantGranularity.BLOCKWISE_64,
          qtyping.QuantGranularity.BLOCKWISE_128,
      ],
  )
  def test_int4_blockwise_weight_only_quantization_raise_error(
      self, algorithms, granularity
  ):
    algorithm_key = algorithms
    model = 'tensor_i4rangedvalues_fc.tflite'
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.FLOAT,
        explicit_dequantize=True,
    )

    # Blockwise quantization is not supported for weight-only quantization.
    error_msg = 'Unsupported op'
    with self.assertRaisesRegex(ValueError, error_msg):
      self.quantize_and_validate(
          model_path, algorithm_key, self._op_name, op_config
      )

  @parameterized.product(
      # (algorithm_name, weight_tolerance, output_tolerance)
      algorithm_and_tolerances=[
          (_AlgorithmName.DEQUANTIZED_WEIGHT_RECOVERY, 1e-5, 1e-2),
          (_AlgorithmName.MIN_MAX_UNIFORM_QUANT, 1e-2, 1e-1),
          (_AlgorithmName.OCTAV, 1e-3, 1e-1),
          (_AlgorithmName.MSE, 10, 10),
      ],
      # (model_name, granularity)
      model_and_granularity=[
          (
              'tensor_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.TENSORWISE,
          ),
          (
              'channel_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.CHANNELWISE,
          ),
      ],
      weight_bit_width=[4, 8],
  )
  def test_dynamic_quantization_accuracy_and_size_within_tolerance(
      self, algorithm_and_tolerances, model_and_granularity, weight_bit_width
  ):

    algorithm_key, weight_tolerance, output_tolerance = algorithm_and_tolerances
    model, granularity = model_and_granularity
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=weight_bit_width,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    expected_model_size_reduction = (
        80 if op_config.weight_tensor_config.num_bits == 4 else 65
    )
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.product(
      algorithms=[
          _AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          _AlgorithmName.OCTAV,
          _AlgorithmName.AWQ,
      ],
      granularity=[
          qtyping.QuantGranularity.BLOCKWISE_32,
          qtyping.QuantGranularity.BLOCKWISE_64,
          qtyping.QuantGranularity.BLOCKWISE_128,
      ],
  )
  def test_int4_blockwise_dynamic_quantization_accuracy_and_size_within_tolerance(
      self, algorithms, granularity
  ):
    algorithm_key = algorithms
    weight_tolerance = 1e-2
    output_tolerance = 1e-1
    model = 'tensor_i4rangedvalues_fc.tflite'
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )

    expected_model_size_reduction = 65
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.product(
      # (algorithm_name, weight_tolerance, output_tolerance)
      algorithm_and_tolerances=[
          (_AlgorithmName.DEQUANTIZED_WEIGHT_RECOVERY, 1e-5, 1e-1),
          (_AlgorithmName.MIN_MAX_UNIFORM_QUANT, 1e-2, 1e-1),
          # *_i4rangedvalues_fc.tflite weights are pre-quantized integers in
          # [-7, 6] multiplied by a scale, so naive min-max has zero weight
          # error whereas OCTAV's continuous tail clipping adds slight shrinkage
          # on top of 8-bit static activation/output quantization noise. See
          # test_int4_continuous_weights_octav_beats_min_max below for
          # continuous weights.
          (_AlgorithmName.OCTAV, 1e-3, 1.5e-1),
          # Only check size reduction for MSE.
          (_AlgorithmName.MSE, 10, 10),
      ],
      # (model_name, granularity)
      model_and_granularity=[
          (
              'tensor_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.TENSORWISE,
          ),
          (
              'channel_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.CHANNELWISE,
          ),
      ],
      weight_bit_width=[4, 8],
  )
  def test_a8static_quantization_accuracy_and_size_within_tolerance(
      self, algorithm_and_tolerances, model_and_granularity, weight_bit_width
  ):
    algorithm_key, weight_tolerance, output_tolerance = algorithm_and_tolerances
    model, granularity = model_and_granularity
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        activation_tensor_config=_TensorQuantConfig(
            num_bits=8,
            symmetric=False,
            granularity=qtyping.QuantGranularity.TENSORWISE,
        ),
        weight_tensor_config=_TensorQuantConfig(
            num_bits=weight_bit_width,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    expected_model_size_reduction = (
        80 if op_config.weight_tensor_config.num_bits == 4 else 65
    )
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.product(
      # (algorithm_name, weight_tolerance, output_tolerance)
      algorithm_and_tolerances=[
          (_AlgorithmName.DEQUANTIZED_WEIGHT_RECOVERY, 1e-5, 1e-1),
          (_AlgorithmName.MIN_MAX_UNIFORM_QUANT, 1e-2, 1e-1),
          (_AlgorithmName.OCTAV, 1e-3, 1e-1),
          # Only check size reduction for MSE.
          (_AlgorithmName.MSE, 10, 10),
      ],
      # (model_name, granularity)
      model_and_granularity=[
          (
              'tensor_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.TENSORWISE,
          ),
          (
              'channel_i4rangedvalues_fc.tflite',
              qtyping.QuantGranularity.CHANNELWISE,
          ),
      ],
      weight_bit_width=[4, 8],
  )
  def test_a16static_quantization_accuracy_and_size_within_tolerance(
      self, algorithm_and_tolerances, model_and_granularity, weight_bit_width
  ):
    algorithm_key, weight_tolerance, output_tolerance = algorithm_and_tolerances
    model, granularity = model_and_granularity
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        activation_tensor_config=_TensorQuantConfig(
            num_bits=16,
            symmetric=True,
            granularity=qtyping.QuantGranularity.TENSORWISE,
        ),
        weight_tensor_config=_TensorQuantConfig(
            num_bits=weight_bit_width,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    expected_model_size_reduction = (
        80 if op_config.weight_tensor_config.num_bits == 4 else 65
    )
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  def _create_continuous_weights_fc_model(
      self,
  ) -> tuple[str, str, np.ndarray]:
    base_model_path = (
        pathlib.Path(_TEST_MODEL_FOLDER) / 'channel_i4rangedvalues_fc.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(base_model_path)
    subgraph = model.subgraphs[0]
    weight_tensors = [
        t
        for t in subgraph.tensors
        if list(t.shape) == [64, 128]
        and t.type == qtyping.TensorType.FLOAT32
        and model.buffers[t.buffer].data is not None
    ]
    self.assertLen(weight_tensors, 1)
    weight_tensor = weight_tensors[0]
    weight_tensor_name = tfl_flatbuffer_utils.get_tensor_name(weight_tensor)
    weight_shape = tuple(weight_tensor.shape)
    weight_buffer = model.buffers[weight_tensor.buffer]

    # The fixture's weights are pre-quantized INT4-range integers that min-max
    # reproduces losslessly; swap in continuous Laplace weights of the same
    # shape (in memory) so the OCTAV vs. MIN_MAX comparison is meaningful.
    rng = np.random.default_rng(1234)
    channel_scales = rng.uniform(0.5, 1.5, size=(weight_shape[0], 1)).astype(
        np.float32
    )
    continuous_weights = (
        rng.laplace(0.0, 0.08, size=weight_shape).astype(np.float32)
        * channel_scales
    )
    new_weight_bytes = (
        np.ascontiguousarray(continuous_weights, dtype=np.float32)
        .view(np.uint8)
        .ravel()
    )
    self.assertEqual(new_weight_bytes.nbytes, weight_buffer.data.nbytes)
    weight_buffer.data = new_weight_bytes

    continuous_model_path = (
        pathlib.Path(self.create_tempdir().full_path)
        / 'continuous_weights_fc.tflite'
    )
    tfl_flatbuffer_utils.write_model(model, continuous_model_path)
    return str(continuous_model_path), weight_tensor_name, continuous_weights

  def _get_weight_and_output_mse(
      self, comparison_result, weight_tensor_name: str
  ) -> tuple[float, float]:
    sig_keys = comparison_result.available_signature_keys()
    self.assertLen(sig_keys, 1)
    sig_result = comparison_result.get_signature_comparison_result(sig_keys[0])
    self.assertIn(weight_tensor_name, sig_result.constant_tensors)
    self.assertNotEmpty(sig_result.output_tensors)
    weight_mse = sig_result.constant_tensors[weight_tensor_name]['mse']
    output_mse = max(
        metrics['mse'] for metrics in sig_result.output_tensors.values()
    )
    return weight_mse, output_mse

  @parameterized.product(
      mode=['weight_only', 'dynamic', 'a8static', 'a16static'],
      granularity=[
          qtyping.QuantGranularity.TENSORWISE,
          qtyping.QuantGranularity.CHANNELWISE,
      ],
  )
  def test_int4_continuous_weights_octav_beats_min_max(
      self, mode: str, granularity: qtyping.QuantGranularity
  ):
    continuous_model_path, weight_tensor_name, _ = (
        self._create_continuous_weights_fc_model()
    )

    weight_config = _TensorQuantConfig(
        num_bits=4,
        symmetric=True,
        granularity=granularity,
    )
    if mode == 'weight_only':
      op_config = _OpQuantConfig(
          weight_tensor_config=weight_config,
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
      )
    elif mode == 'dynamic':
      op_config = _OpQuantConfig(
          weight_tensor_config=weight_config,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
      )
    elif mode == 'a8static':
      op_config = _OpQuantConfig(
          activation_tensor_config=_TensorQuantConfig(
              num_bits=8,
              symmetric=False,
              granularity=qtyping.QuantGranularity.TENSORWISE,
          ),
          weight_tensor_config=weight_config,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
      )
    else:
      self.assertEqual(mode, 'a16static')
      op_config = _OpQuantConfig(
          activation_tensor_config=_TensorQuantConfig(
              num_bits=16,
              symmetric=True,
              granularity=qtyping.QuantGranularity.TENSORWISE,
          ),
          weight_tensor_config=weight_config,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
      )

    octav_result = self.quantize_and_validate(
        model_path=continuous_model_path,
        algorithm_key=_AlgorithmName.OCTAV,
        op_name=self._op_name,
        op_config=op_config,
        num_validation_samples=16,
    )
    min_max_result = self.quantize_and_validate(
        model_path=continuous_model_path,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_name=self._op_name,
        op_config=op_config,
        num_validation_samples=16,
    )

    self.assert_model_size_reduction_above_min_pct(octav_result, 80)
    self.assert_model_size_reduction_above_min_pct(min_max_result, 80)

    octav_weight_mse, octav_output_mse = self._get_weight_and_output_mse(
        octav_result, weight_tensor_name
    )
    min_max_weight_mse, min_max_output_mse = self._get_weight_and_output_mse(
        min_max_result, weight_tensor_name
    )

    logging.info(
        'Continuous FC (%s, %s) MSE: OCTAV=(weight=%.6e, output=%.6e),'
        ' MIN_MAX=(weight=%.6e, output=%.6e)',
        mode,
        granularity.name,
        octav_weight_mse,
        octav_output_mse,
        min_max_weight_mse,
        min_max_output_mse,
    )
    # Tighter weight and output MSE tolerances on continuous weights.
    self.assertLess(octav_weight_mse, 6e-4)
    self.assertLess(octav_output_mse, 8e-2)
    # Strictly lower weight and output MSE than naive min-max quantization.
    self.assertLess(
        octav_weight_mse,
        min_max_weight_mse,
        f'Expected OCTAV weight MSE ({octav_weight_mse:.6e}) < MIN_MAX'
        f' ({min_max_weight_mse:.6e}) for ({mode}, {granularity.name}).',
    )
    self.assertLess(
        octav_output_mse,
        min_max_output_mse,
        f'Expected OCTAV output MSE ({octav_output_mse:.6e}) < MIN_MAX'
        f' ({min_max_output_mse:.6e}) for ({mode}, {granularity.name}).',
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='tensorwise',
          granularity=qtyping.QuantGranularity.TENSORWISE,
          expected_num_scales=1,
          expected_scale_prefix=[0.06852341],
      ),
      dict(
          testcase_name='channelwise',
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          expected_num_scales=64,
          expected_scale_prefix=[
              0.0898244,
              0.06222304,
              0.09146277,
              0.04172399,
          ],
      ),
  )
  def test_int2_in_int4_end_to_end(
      self,
      granularity: qtyping.QuantGranularity,
      expected_num_scales: int,
      expected_scale_prefix: list[float],
  ):
    continuous_model_path, weight_tensor_name, continuous_weights = (
        self._create_continuous_weights_fc_model()
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4,
            symmetric=True,
            granularity=granularity,
            algorithm_params={'int2_in_int4': True},
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )

    qt = quantizer.Quantizer(continuous_model_path)
    qt.update_quantization_recipe(
        algorithm_key=_AlgorithmName.OCTAV,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )
    quantization_result = qt.quantize()
    self.assertIsNotNone(quantization_result.quantized_model)

    quantized_model = tfl_flatbuffer_utils.read_model(
        quantization_result.quantized_model
    )
    q_weight_tensors = [
        t
        for t in quantized_model.subgraphs[0].tensors
        if tfl_flatbuffer_utils.get_tensor_name(t) == weight_tensor_name
    ]
    self.assertLen(q_weight_tensors, 1)
    q_weight_tensor = q_weight_tensors[0]
    self.assertEqual(q_weight_tensor.type, qtyping.TensorType.INT4)

    packed = np.frombuffer(
        quantized_model.buffers[q_weight_tensor.buffer].data, dtype=np.uint8
    )
    unpacked = np.empty(packed.size * 2, dtype=np.int8)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    unpacked[0::2] = ((low ^ 0x8) - 0x8).astype(np.int8)
    unpacked[1::2] = ((high ^ 0x8) - 0x8).astype(np.int8)
    self.assertEqual(unpacked.size, continuous_weights.size)
    self.assertSetEqual(set(np.unique(unpacked).tolist()), {-3, -1, 1, 3})

    np.testing.assert_array_equal(q_weight_tensor.quantization.zeroPoint, 0)
    stored_scale = np.asarray(
        q_weight_tensor.quantization.scale, dtype=np.float32
    )
    self.assertLen(stored_scale, expected_num_scales)
    np.testing.assert_allclose(
        stored_scale[: len(expected_scale_prefix)],
        expected_scale_prefix,
        rtol=1e-6,
        atol=1e-6,
    )

    validation_result = qt.validate()
    self.assert_model_size_reduction_above_min_pct(validation_result, 80)
    weight_mse, output_mse = self._get_weight_and_output_mse(
        validation_result, weight_tensor_name
    )
    self.assertLess(weight_mse, 4e-3)
    self.assertLess(output_mse, 0.5)

  def _assert_centered_int2_weight(
      self,
      quantized_model: qtyping.ModelT,
      weight_tensor_name: str,
      expected_block_shape: list[int],
      expected_block_size: int,
      expected_scale_shape: list[int],
      expected_scale_prefix: Sequence[float] | None = None,
  ) -> tuple[np.ndarray, np.ndarray, bytes]:
    """Asserts centered INT2 weight metadata/codes; returns codes, scale, raw."""
    subgraph = quantized_model.subgraphs[0]
    (q_weight_tensor,) = [
        t
        for t in subgraph.tensors
        if tfl_flatbuffer_utils.get_tensor_name(t) == weight_tensor_name
    ]
    self.assertEqual(q_weight_tensor.type, qtyping.TensorType.INT2)

    packed_bytes = bytes(quantized_model.buffers[q_weight_tensor.buffer].data)
    packed = np.frombuffer(packed_bytes, dtype=np.uint8)
    self.assertEqual(packed.size, 2048)
    unpacked = _unpack_int2(packed)
    self.assertSetEqual(set(np.unique(unpacked).tolist()), {-2, -1, 0, 1})

    self.assertEqual(
        q_weight_tensor.quantization.detailsType,
        qtyping.QuantizationDetails.BlockwiseQuantization,
    )
    details = q_weight_tensor.quantization.details
    self.assertSequenceEqual(list(details.blockShape), expected_block_shape)
    self.assertEqual(details.blockSize, expected_block_size)

    scales_tensor = subgraph.tensors[details.scales]
    self.assertEqual(scales_tensor.type, qtyping.TensorType.FLOAT32)
    self.assertSequenceEqual(list(scales_tensor.shape), expected_scale_shape)
    stored_scale = tfl_flatbuffer_utils.get_tensor_data(
        scales_tensor, quantized_model.buffers
    )
    self.assertIsNotNone(stored_scale)
    stored_scale = cast(np.ndarray, stored_scale)
    if expected_scale_prefix is not None:
      np.testing.assert_allclose(
          stored_scale.ravel()[: len(expected_scale_prefix)],
          expected_scale_prefix,
          rtol=1e-6,
          atol=1e-6,
      )

    zp_tensor = subgraph.tensors[details.zeroPoints]
    self.assertEqual(zp_tensor.type, qtyping.TensorType.FLOAT32)
    self.assertSequenceEqual(list(zp_tensor.shape), [1, 1])
    np.testing.assert_array_equal(
        tfl_flatbuffer_utils.get_tensor_data(
            zp_tensor, quantized_model.buffers
        ),
        np.array([[-0.5]], dtype=np.float32),
    )
    return unpacked, stored_scale, packed_bytes

  @parameterized.named_parameters(
      dict(
          testcase_name='min_max_channelwise_drq',
          algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          algorithm_params={'centered': True},
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          expected_block_shape=[1, 128],
          expected_block_size=128,
          expected_scale_shape=[64, 1],
          expected_scale_prefix=[
              0.34861878,
              0.43615136,
              0.37268195,
              0.20275746,
          ],
          expected_max_weight_mse=1.3e-2,
          expected_max_output_mse=1.7,
      ),
      dict(
          testcase_name='min_max_channelwise_weight_only',
          algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          algorithm_params={'centered': True},
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
          expected_block_shape=[1, 128],
          expected_block_size=128,
          expected_scale_shape=[64, 1],
          expected_scale_prefix=[
              0.34861878,
              0.43615136,
              0.37268195,
              0.20275746,
          ],
          expected_max_weight_mse=1.3e-2,
          expected_max_output_mse=1.7,
      ),
      dict(
          testcase_name='octav_tensorwise_drq',
          algorithm_key=_AlgorithmName.OCTAV,
          granularity=qtyping.QuantGranularity.TENSORWISE,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          expected_block_shape=[64, 128],
          expected_block_size=0,
          expected_scale_shape=[1, 1],
          expected_scale_prefix=[0.13704681],
          expected_max_weight_mse=4e-3,
          expected_max_output_mse=0.5,
      ),
      dict(
          testcase_name='octav_channelwise_drq',
          algorithm_key=_AlgorithmName.OCTAV,
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          expected_block_shape=[1, 128],
          expected_block_size=128,
          expected_scale_shape=[64, 1],
          expected_scale_prefix=[
              0.1796488,
              0.12444609,
              0.18292554,
              0.08344799,
          ],
          expected_max_weight_mse=4e-3,
          expected_max_output_mse=0.5,
      ),
  )
  def test_centered_int2_end_to_end(
      self,
      algorithm_key: str,
      granularity: qtyping.QuantGranularity,
      compute_precision: qtyping.ComputePrecision,
      explicit_dequantize: bool,
      expected_block_shape: list[int],
      expected_block_size: int,
      expected_scale_shape: list[int],
      expected_scale_prefix: list[float],
      expected_max_weight_mse: float,
      expected_max_output_mse: float,
      algorithm_params: dict[str, object] | None = None,
  ):
    continuous_model_path, weight_tensor_name, continuous_weights = (
        self._create_continuous_weights_fc_model()
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=2,
            granularity=granularity,
            **(
                {'algorithm_params': algorithm_params}
                if algorithm_params is not None
                else {}
            ),
        ),
        compute_precision=compute_precision,
        explicit_dequantize=explicit_dequantize,
    )

    qt = quantizer.Quantizer(continuous_model_path)
    qt.update_quantization_recipe(
        algorithm_key=algorithm_key,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )
    quantization_result = qt.quantize()
    self.assertIsNotNone(quantization_result.quantized_model)

    quantized_model = tfl_flatbuffer_utils.read_model(
        quantization_result.quantized_model
    )
    unpacked, stored_scale, _ = self._assert_centered_int2_weight(
        quantized_model,
        weight_tensor_name,
        expected_block_shape=expected_block_shape,
        expected_block_size=expected_block_size,
        expected_scale_shape=expected_scale_shape,
        expected_scale_prefix=expected_scale_prefix,
    )
    self.assertEqual(unpacked.size, continuous_weights.size)

    dequant_weights = (
        unpacked.reshape(64, stored_scale.shape[1], -1).astype(np.float32) + 0.5
    ) * stored_scale[..., np.newaxis]
    weight_mse = float(
        np.mean(
            (
                dequant_weights.reshape(continuous_weights.shape)
                - continuous_weights
            )
            ** 2
        )
    )
    self.assertLess(weight_mse, expected_max_weight_mse)

    # TFLite's Python Interpreter.get_tensor_details() does not yet expose
    # BlockwiseQuantization block_shape scales/zero_points for constant_tensors
    # dequantization, so weight MSE is checked above and outputs are validated
    # directly here. MIN_MAX preserves Laplace tail outliers (so output_mse is
    # ~128 * weight_mse: ~1.52 channelwise).
    validation_result = qt.validate(validate_output_tensors_only=True)
    self.assert_model_size_reduction_above_min_pct(validation_result, 85)
    self.assert_output_errors_below_tolerance(
        validation_result, expected_max_output_mse
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='octav_channelwise_drq',
          algorithm_key=_AlgorithmName.OCTAV,
          algorithm_params={'centered': False},
          expected_max_weight_mse=4e-3,
          expected_max_output_mse=0.5,
      ),
      dict(
          testcase_name='min_max_channelwise_drq',
          algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          algorithm_params=None,
          expected_max_weight_mse=1e-2,
          expected_max_output_mse=1.3,
      ),
  )
  def test_centered_int2_opt_out_end_to_end(
      self,
      algorithm_key: str,
      algorithm_params: dict[str, object] | None,
      expected_max_weight_mse: float,
      expected_max_output_mse: float,
  ):
    continuous_model_path, weight_tensor_name, _ = (
        self._create_continuous_weights_fc_model()
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=2,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            **(
                {'algorithm_params': algorithm_params}
                if algorithm_params is not None
                else {}
            ),
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )

    qt = quantizer.Quantizer(continuous_model_path)
    qt.update_quantization_recipe(
        algorithm_key=algorithm_key,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )
    quantization_result = qt.quantize()
    self.assertIsNotNone(quantization_result.quantized_model)

    quantized_model = tfl_flatbuffer_utils.read_model(
        quantization_result.quantized_model
    )
    (q_weight_tensor,) = [
        t
        for t in quantized_model.subgraphs[0].tensors
        if tfl_flatbuffer_utils.get_tensor_name(t) == weight_tensor_name
    ]
    self.assertEqual(q_weight_tensor.type, qtyping.TensorType.INT2)
    self.assertEqual(
        q_weight_tensor.quantization.detailsType,
        qtyping.QuantizationDetails.NONE,
    )
    expected_num_zps = 64
    self.assertLen(q_weight_tensor.quantization.zeroPoint, expected_num_zps)
    np.testing.assert_array_equal(
        q_weight_tensor.quantization.zeroPoint,
        np.zeros(expected_num_zps, dtype=np.int64),
    )

    validation_result = qt.validate()
    self.assert_model_size_reduction_above_min_pct(validation_result, 85)
    weight_mse, output_mse = self._get_weight_and_output_mse(
        validation_result, weight_tensor_name
    )
    self.assertLess(weight_mse, expected_max_weight_mse)
    self.assertLess(output_mse, expected_max_output_mse)

  def test_hadamard_rotation_centered_int2_end_to_end(self):
    continuous_model_path, weight_tensor_name, continuous_weights = (
        self._create_continuous_weights_fc_model()
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=2,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
        ),
        compute_precision=_ComputePrecision.INTEGER,
    )

    qt = quantizer.Quantizer(continuous_model_path)
    qt.update_quantization_recipe(
        algorithm_key=_AlgorithmName.HADAMARD_ROTATION,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )
    quantization_result = qt.quantize()
    self.assertIsNotNone(quantization_result.quantized_model)

    quantized_model = tfl_flatbuffer_utils.read_model(
        quantization_result.quantized_model
    )
    unpacked, _, _ = self._assert_centered_int2_weight(
        quantized_model,
        weight_tensor_name,
        expected_block_shape=[1, 128],
        expected_block_size=128,
        expected_scale_shape=[64, 1],
    )
    self.assertEqual(unpacked.size, continuous_weights.size)

    subgraph = quantized_model.subgraphs[0]
    custom_codes = [
        tfl_flatbuffer_utils.get_custom_code(
            quantized_model.operatorCodes[op.opcodeIndex]
        )
        for op in subgraph.operators
        if quantized_model.operatorCodes[op.opcodeIndex].builtinCode
        == qtyping.BuiltinOperator.CUSTOM
    ]
    self.assertIn('aeq.hadamard_rotation', custom_codes)

    validation_result = qt.validate(validate_output_tensors_only=True)
    self.assert_model_size_reduction_above_min_pct(validation_result, 85)
    self.assert_output_errors_below_tolerance(validation_result, 0.25)

  def _assert_decomposed_kronecker_centered_int2(
      self,
      quantized_bytes: bytes,
      weight_tensor_name: str,
      continuous_weights: np.ndarray,
      max_weight_mse: float,
      expected_scale_prefix: Sequence[float] | None = None,
  ) -> bytes:
    """Asserts Kronecker centered INT2 weights and MSE; returns packed bytes."""
    quantized_model = tfl_flatbuffer_utils.read_model(quantized_bytes)
    subgraph = quantized_model.subgraphs[0]
    (hadamard_tensor,) = [
        t
        for t in subgraph.tensors
        if tfl_flatbuffer_utils.get_tensor_name(t).endswith('_hadamard_matrix')
    ]
    (cross_tensor,) = [
        t
        for t in subgraph.tensors
        if tfl_flatbuffer_utils.get_tensor_name(t).endswith(
            '_cross_block_matrix'
        )
    ]
    self.assertEqual(hadamard_tensor.type, qtyping.TensorType.FLOAT32)
    self.assertEqual(cross_tensor.type, qtyping.TensorType.FLOAT32)
    unpacked, stored_scale, packed_bytes = self._assert_centered_int2_weight(
        quantized_model,
        weight_tensor_name,
        expected_block_shape=[1, 128],
        expected_block_size=128,
        expected_scale_shape=[64, 1],
        expected_scale_prefix=expected_scale_prefix,
    )
    self.assertEqual(unpacked.size, continuous_weights.size)

    hadamard_weight = cast(
        np.ndarray,
        tfl_flatbuffer_utils.get_tensor_data(
            hadamard_tensor, quantized_model.buffers
        ),
    )
    cross_matrix = cast(
        np.ndarray,
        tfl_flatbuffer_utils.get_tensor_data(
            cross_tensor, quantized_model.buffers
        ),
    )
    dequant_rot = (
        unpacked.reshape(continuous_weights.shape).astype(np.float32) + 0.5
    ) * stored_scale
    dequant_unrot = np.matmul(
        np.matmul(
            cross_matrix.T,
            dequant_rot.reshape(
                continuous_weights.shape[0],
                cross_matrix.shape[0],
                hadamard_weight.shape[0],
            ),
        ),
        hadamard_weight,
    ).reshape(continuous_weights.shape)
    self.assertLess(
        float(np.mean((dequant_unrot - continuous_weights) ** 2)),
        max_weight_mse,
    )
    return packed_bytes

  def test_decomposed_hadamard_centered_int2_mse_grid_end_to_end(self):
    continuous_model_path, weight_tensor_name, continuous_weights = (
        self._create_continuous_weights_fc_model()
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=2,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_params={
                'q_init_mode': 'auto',
                'scale_refinement': 'mse_grid',
            },
        ),
        compute_precision=_ComputePrecision.INTEGER,
    )
    qt = quantizer.Quantizer(continuous_model_path)
    qt.update_quantization_recipe(
        algorithm_key=_AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )
    quantized_bytes = qt.quantize().quantized_model
    self.assertIsNotNone(quantized_bytes)
    quantized_bytes = cast(bytes, quantized_bytes)

    self._assert_decomposed_kronecker_centered_int2(
        quantized_bytes,
        weight_tensor_name,
        continuous_weights,
        max_weight_mse=1.85e-3,
        expected_scale_prefix=[0.16920191, 0.12370928, 0.14630343, 0.07334275],
    )

    # Validate end-to-end outputs directly because weights are rotated and
    # Interpreter.get_tensor_details() does not yet dequantize block_shape.
    validation_result = qt.validate(validate_output_tensors_only=True)
    self.assert_output_errors_below_tolerance(validation_result, 0.22)

  def test_decomposed_hadamard_centered_int2_two_pass_preserves_int2_weight(
      self,
  ):
    continuous_model_path, weight_tensor_name, continuous_weights = (
        self._create_continuous_weights_fc_model()
    )
    pass1_op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=2,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_params={'q_init_mode': 'auto'},
        ),
        compute_precision=_ComputePrecision.INTEGER,
    )
    qt_pass1 = quantizer.Quantizer(continuous_model_path)
    qt_pass1.update_quantization_recipe(
        algorithm_key=_AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
        regex='.*',
        operation_name=self._op_name,
        op_config=pass1_op_config,
    )
    pass1_bytes = qt_pass1.quantize().quantized_model
    self.assertIsNotNone(pass1_bytes)
    pass1_bytes = cast(bytes, pass1_bytes)

    pass1_packed_bytes = self._assert_decomposed_kronecker_centered_int2(
        pass1_bytes, weight_tensor_name, continuous_weights, max_weight_mse=4e-3
    )

    # Validate end-to-end outputs directly because weights are rotated and
    # Interpreter.get_tensor_details() does not yet dequantize block_shape.
    pass1_validation = qt_pass1.validate(validate_output_tensors_only=True)
    self.assert_output_errors_below_tolerance(pass1_validation, 0.25)

    pass2_op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=8,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
        ),
        compute_precision=_ComputePrecision.INTEGER,
    )
    qt_pass2 = quantizer.Quantizer(pass1_bytes)
    qt_pass2.update_quantization_recipe(
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        regex='.*',
        operation_name=self._op_name,
        op_config=pass2_op_config,
    )
    pass2_bytes = qt_pass2.quantize().quantized_model
    self.assertIsNotNone(pass2_bytes)

    pass2_model = tfl_flatbuffer_utils.read_model(pass2_bytes)
    _, _, pass2_packed_bytes = self._assert_centered_int2_weight(
        pass2_model,
        weight_tensor_name,
        expected_block_shape=[1, 128],
        expected_block_size=128,
        expected_scale_shape=[64, 1],
    )
    self.assertEqual(pass2_packed_bytes, pass1_packed_bytes)

    pass2_subgraph = pass2_model.subgraphs[0]
    rotation_matrix_types = {}
    for tensor in pass2_subgraph.tensors:
      name = tfl_flatbuffer_utils.get_tensor_name(tensor)
      for suffix in ('_hadamard_matrix', '_cross_block_matrix'):
        if name.endswith(suffix):
          rotation_matrix_types[suffix] = tensor.type
    self.assertEqual(
        rotation_matrix_types,
        {
            '_hadamard_matrix': qtyping.TensorType.INT8,
            '_cross_block_matrix': qtyping.TensorType.INT8,
        },
    )

    validator = quantizer.Quantizer(
        continuous_model_path, previous_quantized_model=pass2_bytes
    )
    pass2_validation = validator.validate(validate_output_tensors_only=True)
    self.assert_output_errors_below_tolerance(pass2_validation, 0.25)

  @parameterized.product(
      algorithms=[
          _AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          _AlgorithmName.OCTAV,
      ],
      granularity=[
          qtyping.QuantGranularity.BLOCKWISE_32,
          qtyping.QuantGranularity.BLOCKWISE_64,
          qtyping.QuantGranularity.BLOCKWISE_128,
      ],
      activation_bit_width=[8, 16],
  )
  def test_int4_blockwise_static_quantization_raise_error(
      self, algorithms, granularity, activation_bit_width
  ):
    algorithm_key = algorithms
    model = 'tensor_i4rangedvalues_fc.tflite'
    model_path = pathlib.Path(_TEST_MODEL_FOLDER) / model
    op_config = _OpQuantConfig(
        activation_tensor_config=_TensorQuantConfig(
            num_bits=activation_bit_width,
            symmetric=True,
            granularity=qtyping.QuantGranularity.TENSORWISE,
        ),
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )

    # Blockwise quantization is not supported for static quantization.
    error_msg = 'Unsupported op'
    with self.assertRaisesRegex(ValueError, error_msg):
      self.quantize_and_validate(
          model_path, algorithm_key, self._op_name, op_config
      )

  @parameterized.product(
      weight_bit_width=[4, 8],
      algorithm=[
          _AlgorithmName.HADAMARD_ROTATION,
          _AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
      ],
  )
  def test_hadamard_rotation_accuracy_and_size_within_tolerance(
      self, weight_bit_width, algorithm
  ):
    algorithm_key = algorithm
    # TODO(b/417309114): Soft skip weight errors because they're rotated hence
    # not expected to match.
    weight_tolerance = 1
    output_tolerance = 2e-2
    model_path = test_utils.get_path_to_datafile(
        '../models/conv_fc_mnist.tflite'
    )
    granularity = qtyping.QuantGranularity.CHANNELWISE
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=weight_bit_width,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    expected_model_size_reduction = (
        80 if op_config.weight_tensor_config.num_bits == 4 else 65
    )
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.product(
      weight_bit_width=[4, 8],
  )
  def test_oscar_accuracy_and_size_within_tolerance(self, weight_bit_width):
    algorithm_key = _AlgorithmName.OSCAR
    # Weight errors are soft skipped because weights are scaled by per-channel
    # activation scales (W' = W * s) and not expected to match raw unscaled W.
    weight_tolerance = 10
    output_tolerance = 2e-2
    model_path = test_utils.get_path_to_datafile(
        '../models/conv_fc_mnist.tflite'
    )
    granularity = qtyping.QuantGranularity.CHANNELWISE
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=weight_bit_width,
            symmetric=True,
            granularity=granularity,
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    expected_model_size_reduction = (
        80 if op_config.weight_tensor_config.num_bits == 4 else 65
    )
    self.assert_quantization_accuracy_and_size(
        algorithm_key,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction,
        weight_tolerance,
        output_tolerance,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='drq_int4_default',
          weight_bit_width=4,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          algorithm_params=None,
          expected_model_size_reduction=80,
      ),
      dict(
          testcase_name='drq_int8_default',
          weight_bit_width=8,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          algorithm_params=None,
          expected_model_size_reduction=65,
      ),
      dict(
          testcase_name='woq_int4_default',
          weight_bit_width=4,
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
          algorithm_params=None,
          expected_model_size_reduction=80,
      ),
      dict(
          testcase_name='drq_int4_exact',
          weight_bit_width=4,
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          algorithm_params={'fast_mode': False},
          expected_model_size_reduction=80,
      ),
  )
  def test_awq_accuracy_and_size_within_tolerance(
      self,
      weight_bit_width,
      compute_precision,
      explicit_dequantize,
      algorithm_params,
      expected_model_size_reduction,
  ):
    model_path = test_utils.get_path_to_datafile(
        '../models/conv_fc_mnist.tflite'
    )
    weight_config = _TensorQuantConfig(
        num_bits=weight_bit_width,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params=algorithm_params or {},
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=weight_config,
        compute_precision=compute_precision,
        explicit_dequantize=explicit_dequantize,
    )
    validation_result = self.quantize_and_validate(
        model_path=model_path,
        algorithm_key=_AlgorithmName.AWQ,
        op_name=self._op_name,
        op_config=op_config,
    )
    self.assert_model_size_reduction_above_min_pct(
        validation_result, expected_model_size_reduction
    )
    self.assert_output_errors_below_tolerance(
        validation_result, output_tolerance=2e-2
    )

  def _create_branched_fc_model(self) -> tuple[str, str]:
    base_model_path = (
        pathlib.Path(_TEST_MODEL_FOLDER) / 'channel_i4rangedvalues_fc.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(base_model_path)
    # Strip signatures so adding a second subgraph output is exercised directly
    # through signatureless TFLite execution and validation.
    model.signatureDefs = None
    subgraph = model.subgraphs[0]
    fc_ops = [
        op
        for op in subgraph.operators
        if model.operatorCodes[op.opcodeIndex].builtinCode
        == qtyping.BuiltinOperator.FULLY_CONNECTED
    ]
    self.assertLen(fc_ops, 1)
    (fc_op1,) = fc_ops
    input_idx, w1_idx = fc_op1.inputs[:2]
    (out1_idx,) = fc_op1.outputs
    input_tensor = subgraph.tensors[input_idx]
    input_name = tfl_flatbuffer_utils.get_tensor_name(input_tensor)
    w1_tensor = subgraph.tensors[w1_idx]
    out1_tensor = subgraph.tensors[out1_idx]
    weight_shape = tuple(w1_tensor.shape)

    # Use distinct continuous weight distributions across the two branches so
    # AWQ selects independent, non-identical per-channel activation multipliers.
    rng = np.random.default_rng(7)
    w1 = rng.laplace(0.0, 0.05, size=weight_shape).astype(np.float32)
    w1[:, :4] *= 0.25
    w2 = rng.laplace(0.0, 0.05, size=weight_shape).astype(np.float32)
    w2[:, :4] *= 3.0
    model.buffers[w1_tensor.buffer].data = (
        np.ascontiguousarray(w1, dtype=np.float32).view(np.uint8).ravel()
    )

    w2_buf = qtyping.BufferT()
    w2_buf.data = (
        np.ascontiguousarray(w2, dtype=np.float32).view(np.uint8).ravel()
    )
    w2_buf_idx = len(model.buffers)
    model.buffers.append(w2_buf)

    w2_tensor = copy.deepcopy(w1_tensor)
    w2_tensor.name = b'branch2_weight'
    w2_tensor.buffer = w2_buf_idx
    w2_idx = len(subgraph.tensors)
    subgraph.tensors.append(w2_tensor)

    out2_buf_idx = len(model.buffers)
    model.buffers.append(qtyping.BufferT())
    out2_tensor = copy.deepcopy(out1_tensor)
    out2_tensor.name = b'branch2_output'
    out2_tensor.buffer = out2_buf_idx
    out2_idx = len(subgraph.tensors)
    subgraph.tensors.append(out2_tensor)
    subgraph.outputs.append(out2_idx)

    fc_op2 = copy.deepcopy(fc_op1)
    fc_op2.inputs = [input_idx, w2_idx]
    fc_op2.outputs = [out2_idx]
    subgraph.operators.append(fc_op2)

    branched_model_path = (
        pathlib.Path(self.create_tempdir().full_path) / 'branched_fc.tflite'
    )
    tfl_flatbuffer_utils.write_model(model, branched_model_path)
    return str(branched_model_path), input_name

  @parameterized.named_parameters(
      dict(
          testcase_name='drq_int4_channelwise',
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          granularity=qtyping.QuantGranularity.CHANNELWISE,
      ),
      dict(
          testcase_name='woq_int4_channelwise',
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
          granularity=qtyping.QuantGranularity.CHANNELWISE,
      ),
      dict(
          testcase_name='drq_int4_blockwise_32',
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          granularity=qtyping.QuantGranularity.BLOCKWISE_32,
      ),
  )
  def test_awq_branched_fc_consumers_keep_independent_multipliers(
      self, compute_precision, explicit_dequantize, granularity
  ):
    branched_model_path, input_name = self._create_branched_fc_model()
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4,
            granularity=granularity,
        ),
        compute_precision=compute_precision,
        explicit_dequantize=explicit_dequantize,
    )
    qt = quantizer.Quantizer(branched_model_path)
    qt.update_quantization_recipe(
        algorithm_key=_AlgorithmName.AWQ,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )

    rng = np.random.default_rng(11)
    def _make_outlier_samples(
        num_samples: int,
    ) -> dict[str, list[dict[str, np.ndarray]]]:
      samples = []
      for _ in range(num_samples):
        x = rng.normal(scale=0.05, size=(1, 128)).astype(np.float32)
        x[:, :4] *= 40.0
        samples.append({input_name: x})
      return {'serving_default': samples}

    calibration_result = qt.calibrate(_make_outlier_samples(8))
    quantization_result = qt.quantize(calibration_result)
    quantized_model = tfl_flatbuffer_utils.read_model(
        quantization_result.quantized_model
    )
    subgraph = quantized_model.subgraphs[0]

    mul_ops = [
        op
        for op in subgraph.operators
        if quantized_model.operatorCodes[op.opcodeIndex].builtinCode
        == qtyping.BuiltinOperator.MUL
    ]
    self.assertLen(mul_ops, 2)
    mul1_op, mul2_op = mul_ops
    mul1_in_idx, mul1_scale_idx = mul1_op.inputs
    mul2_in_idx, mul2_scale_idx = mul2_op.inputs
    (mul1_out_idx,) = mul1_op.outputs
    (mul2_out_idx,) = mul2_op.outputs
    # Both MUL ops must read from the same shared input rather than chaining.
    self.assertEqual(mul1_in_idx, mul2_in_idx)
    mul_outputs = [mul1_out_idx, mul2_out_idx]
    self.assertLen(set(mul_outputs), 2)
    fc_ops = [
        op
        for op in subgraph.operators
        if quantized_model.operatorCodes[op.opcodeIndex].builtinCode
        == qtyping.BuiltinOperator.FULLY_CONNECTED
    ]
    self.assertLen(fc_ops, 2)
    fc1_op, fc2_op = fc_ops
    fc1_in_idx, *_ = fc1_op.inputs
    fc2_in_idx, *_ = fc2_op.inputs
    self.assertCountEqual([fc1_in_idx, fc2_in_idx], mul_outputs)

    mul1_data = tfl_flatbuffer_utils.get_tensor_data(
        subgraph.tensors[mul1_scale_idx], quantized_model.buffers
    )
    mul2_data = tfl_flatbuffer_utils.get_tensor_data(
        subgraph.tensors[mul2_scale_idx], quantized_model.buffers
    )
    self.assertIsNotNone(mul1_data)
    self.assertIsNotNone(mul2_data)
    self.assertFalse(np.allclose(mul1_data, np.ones_like(mul1_data)))
    self.assertFalse(np.allclose(mul2_data, np.ones_like(mul2_data)))
    self.assertFalse(np.allclose(mul1_data, mul2_data))

    val_samples = _make_outlier_samples(4)
    validation_result = qt.validate(val_samples)
    sig_result = validation_result.get_signature_comparison_result()
    self.assertLen(sig_result.output_tensors, 2)
    self.assert_output_errors_below_tolerance(
        validation_result, output_tolerance=2e-2
    )

    baseline_qt = quantizer.Quantizer(branched_model_path)
    baseline_qt.update_quantization_recipe(
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        regex='.*',
        operation_name=self._op_name,
        op_config=op_config,
    )
    baseline_qt.quantize()
    baseline_validation = baseline_qt.validate(val_samples)
    baseline_sig = baseline_validation.get_signature_comparison_result()
    awq_total_mse = sum(
        metrics['mse'] for metrics in sig_result.output_tensors.values()
    )
    baseline_total_mse = sum(
        metrics['mse'] for metrics in baseline_sig.output_tensors.values()
    )
    self.assertLess(awq_total_mse, baseline_total_mse)

  @parameterized.named_parameters(
      dict(
          testcase_name='min_compute',
          sizing_mode='min_compute',
          randomize=False,
      ),
      dict(
          testcase_name='max_power_of_two',
          sizing_mode='max_power_of_two',
          randomize=False,
      ),
      dict(
          testcase_name='min_compute_randomized',
          sizing_mode='min_compute',
          randomize=True,
      ),
  )
  def test_decomposed_kronecker_rotation_accuracy(self, sizing_mode, randomize):
    model_path = test_utils.get_path_to_datafile(
        '../models/conv_fc_mnist.tflite'
    )
    op_config = _OpQuantConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=8,
            symmetric=True,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_params={
                'q_init_mode': 'auto',
                'sizing_mode': sizing_mode,
                'randomize': randomize,
            },
        ),
        compute_precision=_ComputePrecision.INTEGER,
        explicit_dequantize=False,
    )
    self.assert_quantization_accuracy_and_size(
        _AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
        model_path,
        self._op_name,
        op_config,
        expected_model_size_reduction=50,
        weight_tolerance=1,
        output_tolerance=2e-2,
    )


if __name__ == '__main__':
  absltest.main()
