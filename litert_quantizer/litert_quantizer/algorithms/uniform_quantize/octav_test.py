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

import logging
import pathlib
from typing import cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from litert_quantizer import qtyping
from litert_quantizer.algorithms.uniform_quantize import octav
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils


class OctavQuantizeTest(parameterized.TestCase):
  """Tests for general functions for OCTAV."""

  def setUp(self):
    super().setUp()
    np.random.seed(666)
    self._test_model_path = str(
        pathlib.Path(test_utils.get_path_to_datafile("../../tests/models"))
        / "conv_fc_mnist.tflite",
    )
    self._test_model = tfl_flatbuffer_utils.read_model(self._test_model_path)
    # The test model has one subgraph for now.
    self._graph_info = qtyping.GraphInfo(
        subgraph_tensors=self._test_model.subgraphs[0].tensors,
        buffers=self._test_model.buffers,
    )
    self._tensor_name_to_qsv = {}
    subgraph0 = self._test_model.subgraphs[0]
    self._subgraph_op_index = 3
    self._fc_op = subgraph0.operators[self._subgraph_op_index]
    self._fc_op_info = self._get_fc_op_info(None)

  def _get_fc_op_info(
      self, tensor_config: qtyping.TensorQuantizationConfig | None
  ) -> qtyping.OpInfo:
    return qtyping.OpInfo(
        op=self._fc_op,
        op_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        subgraph_op_index=self._subgraph_op_index,
        op_quant_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=tensor_config,
        ),
    )

  def test_get_tensor_quant_params_unsupported_symmetry(self):
    err_msg = "Unsupported symmetry"
    test_data = np.array([[-7, 7], [4, -4], [4, -4], [7, 7]])
    with self.assertRaisesWithPredicateMatch(
        ValueError, lambda err: err_msg in str(err)
    ):
      _ = octav.get_tensor_quant_params(
          op_info=self._fc_op_info,
          tensor_quant_config=qtyping.TensorQuantizationConfig(
              num_bits=4,
              symmetric=False,
              granularity=qtyping.QuantGranularity.CHANNELWISE,
          ),
          tensor_content=test_data,
      )

  def test_get_tensor_quant_params_success_with_qsv(self):
    # Fall back to naive_min_max_quantize.py for non-weight tensors.
    tensor_quant_params = octav.get_tensor_quant_params(
        op_info=self._fc_op_info,
        tensor_quant_config=qtyping.TensorQuantizationConfig(
            num_bits=8,
            granularity=qtyping.QuantGranularity.TENSORWISE,
        ),
        tensor_qsv={
            "min": np.array([-1]),
            "max": np.array([1]),
        },
    )

    self.assertIsNone(tensor_quant_params.quantized_dimension)
    scale = tensor_quant_params.scale
    self.assertEqual(scale.shape, (1,))
    self.assertSequenceAlmostEqual(scale.flatten(), [1 / 127])

    # Zero point should be zero for symmetric quantization.
    zp = tensor_quant_params.zero_point
    self.assertEqual(np.sum(zp), 0)
    self.assertEqual(zp.shape, (1,))

  def test_get_tensor_quant_params_sanity_tensorwise(self):
    rng = np.random.default_rng(7)
    test_data = rng.normal(0.0, 50.0, size=(3, 64)).astype(np.float32)
    test_data[0, 0] = -400.0
    test_data[1, 0] = 400.0
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=4,
        symmetric=True,
        granularity=qtyping.QuantGranularity.TENSORWISE,
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=self._get_fc_op_info(tensor_config),
        tensor_quant_config=tensor_config,
        tensor_content=test_data,
    )
    adjusted_test_data = quant_params.quantized_data * quant_params.scale
    real_max = np.max(np.abs(test_data))
    adjusted_max = np.max(np.abs(adjusted_test_data))

    # Check that some clipping occurred.
    with self.subTest(name="CheckClipping"):
      self.assertLess(adjusted_max, real_max)

    with self.subTest(name="CheckQuantParamsShapes"):
      self.assertEqual(quant_params.zero_point.shape, (1, 1))
      self.assertEqual(quant_params.scale.shape, (1, 1))
      self.assertIsNone(quant_params.quantized_dimension)
      self.assertIsNotNone(quant_params.quantized_data)
      self.assertTupleEqual(
          cast(np.ndarray, quant_params.quantized_data).shape, test_data.shape
      )

    with self.subTest(name="CheckQuantParamsValues"):
      self.assertTrue(np.all(quant_params.zero_point == 0))

  def test_get_tensor_quant_params_sanity_channelwise(self):
    # Test that the call generates quant params that are appropriately shaped,
    # have some clipping, and correct config values without checking the
    # actual values numerically.
    rng = np.random.default_rng(11)
    test_data = rng.normal(0.0, 50.0, size=(3, 64)).astype(np.float32)
    test_data[0, 0] = -400.0
    test_data[1, 0] = 400.0
    test_data[2, 0] = 350.0
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=4,
        symmetric=True,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=self._get_fc_op_info(tensor_config),
        tensor_quant_config=tensor_config,
        tensor_content=test_data,
    )
    # Dequantize output to compare with the original test data.
    adjusted_test_data = quant_params.quantized_data * quant_params.scale

    for i, row in enumerate(test_data):
      real_max = np.max(np.abs(row))
      adjusted_max = np.max(np.abs(adjusted_test_data[i]))
      # Check that some clipping occurred.
      with self.subTest(name="CheckClipping"):
        self.assertLess(adjusted_max, real_max)

    with self.subTest(name="CheckQuantParamsShapes"):
      self.assertEqual(quant_params.zero_point.shape, (test_data.shape[0], 1))
      self.assertEqual(quant_params.scale.shape, (test_data.shape[0], 1))
      self.assertIsNotNone(quant_params.quantized_data)
      self.assertTupleEqual(
          cast(np.ndarray, quant_params.quantized_data).shape, test_data.shape
      )

    with self.subTest(name="CheckQuantParamsValues"):
      self.assertTrue(np.all(quant_params.zero_point == 0))
      self.assertEqual(quant_params.quantized_dimension, 0)

  def test_get_tensor_quant_params_sanity_blockwise(self):
    # Test that the call generates quant params that are appropriately shaped,
    # have some clipping, and correct config values without checking the
    # actual values numerically.
    rng = np.random.default_rng(666)
    test_data = rng.normal(0.0, 200.0, size=(32, 128)).astype(np.float32)
    test_data[:, 0] = 1500.0
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=4,
        symmetric=True,
        granularity=qtyping.QuantGranularity.BLOCKWISE_32,
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=self._get_fc_op_info(tensor_config),
        tensor_quant_config=tensor_config,
        tensor_content=test_data,
    )

    with self.subTest(name="CheckQuantParamsShapes"):
      # Check that quant params have appropriate shapes.
      self.assertEqual(quant_params.zero_point.shape, (32, 4))
      self.assertEqual(quant_params.scale.shape, (32, 4))
      self.assertIsNotNone(quant_params.quantized_data)
      self.assertTupleEqual(
          cast(np.ndarray, quant_params.quantized_data).shape, test_data.shape
      )

    scales = np.repeat(quant_params.scale, 32, axis=1)
    adjusted_test_data = quant_params.quantized_data * scales
    for i, row in enumerate(test_data):
      real_max = np.max(np.abs(row))
      adjusted_max = np.max(np.abs(adjusted_test_data[i]))
      # Check that some clipping occurred.
      with self.subTest(name="CheckClipping"):
        self.assertLess(adjusted_max, real_max)

    with self.subTest(name="CheckQuantParamsValues"):
      self.assertTrue(np.all(quant_params.zero_point == 0))
      # See TFL_OP_TO_BLOCKWISE_WEIGHT_QUANTIZED_DIM.
      self.assertEqual(quant_params.quantized_dimension, 1)

  @parameterized.named_parameters(
      dict(
          testcase_name="channelwise",
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          expected_quantized_dim=0,
          expected_scale=[[0.385], [0.89]],
          expected_q=[
              [-3, -1, 1, 3, -3, 3, -1, 1],
              [3, -3, 1, -1, 1, -1, 3, -3],
          ],
      ),
      dict(
          testcase_name="tensorwise",
          granularity=qtyping.QuantGranularity.TENSORWISE,
          expected_quantized_dim=None,
          expected_scale=[[0.8625]],
          expected_q=[
              [-1, -1, 1, 1, -1, 1, -1, 1],
              [3, -3, 1, -1, 1, -1, 3, -3],
          ],
      ),
  )
  def test_get_tensor_quant_params_int2_in_int4(
      self,
      granularity: qtyping.QuantGranularity,
      expected_quantized_dim: int | None,
      expected_scale: list[list[float]],
      expected_q: list[list[int]],
  ):
    test_data = np.array(
        [
            [-1.5, -0.4, 0.4, 1.5, -0.9, 0.9, -0.1, 0.1],
            [3.0, -3.0, 1.1, -1.1, 0.2, -0.2, 2.5, -2.5],
        ],
        dtype=np.float32,
    )
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=4,
        symmetric=True,
        granularity=granularity,
        algorithm_params={"int2_in_int4": True},
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=self._get_fc_op_info(tensor_config),
        tensor_quant_config=tensor_config,
        tensor_content=test_data,
    )
    self.assertEqual(quant_params.num_bits, 4)
    self.assertEqual(quant_params.quantized_dimension, expected_quantized_dim)
    self.assertEqual(quant_params.scale.dtype, np.float32)
    np.testing.assert_array_equal(quant_params.zero_point, 0)
    np.testing.assert_allclose(
        quant_params.scale,
        np.array(expected_scale, dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    q_data = cast(np.ndarray, quant_params.quantized_data)
    np.testing.assert_array_equal(q_data, np.array(expected_q, dtype=np.int8))

  @parameterized.named_parameters(
      dict(
          testcase_name="int2_mid_tread",
          bits=2,
          mid_riser=False,
          expected_guess=0.023738872,
      ),
      dict(
          testcase_name="int4_mid_tread",
          bits=4,
          mid_riser=False,
          expected_guess=0.74102079,
      ),
      dict(
          testcase_name="int8_mid_tread",
          bits=8,
          mid_riser=False,
          expected_guess=1.98973,
      ),
      dict(
          testcase_name="int2_mid_riser",
          bits=2,
          mid_riser=True,
          expected_guess=0.05263158,
      ),
  )
  def test_guess_clipping_with_octav_step_scaling(
      self, bits: int, mid_riser: bool, expected_guess: float
  ):
    x = np.zeros(1000, dtype=np.float32)
    x[0] = 2.0
    guess = octav._guess_clipping_with_octav(  # pylint: disable=protected-access
        x,
        bits=bits,
        axis=0,
        max_iterations=1,
        exponent_divisor=3.0,
        early_stop=False,
        mid_riser=mid_riser,
        als_iterations=0,
    )
    np.testing.assert_allclose(guess, [expected_guess], rtol=1e-6, atol=1e-6)

  @parameterized.parameters(1, 0, -1)
  def test_get_tensor_quant_params_rejects_num_bits_less_than_2(
      self, invalid_bits: int
  ):
    test_data = np.array([[-1.0, 1.0], [0.5, -0.5]], dtype=np.float32)
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=invalid_bits,
        symmetric=True,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
    )
    with self.assertRaisesRegex(ValueError, "num_bits >= 2"):
      octav.get_tensor_quant_params(
          op_info=self._get_fc_op_info(tensor_config),
          tensor_quant_config=tensor_config,
          tensor_content=test_data,
      )

  def test_guess_clipping_with_octav_rejects_invalid_bits(self):
    x = np.array([1.0, -1.0], dtype=np.float32)
    with self.assertRaisesRegex(ValueError, "bits >= 2"):
      octav._guess_clipping_with_octav(  # pylint: disable=protected-access
          x, bits=1, axis=0, max_iterations=1, exponent_divisor=3.0
      )
    with self.assertRaisesRegex(ValueError, "bits >= 1"):
      octav._guess_clipping_with_octav(  # pylint: disable=protected-access
          x,
          bits=0,
          axis=0,
          max_iterations=1,
          exponent_divisor=3.0,
          mid_riser=True,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="int8",
          num_bits=8,
          alg_params={"int2_in_int4": True},
      ),
      dict(
          testcase_name="int2",
          num_bits=2,
          alg_params={"int2_in_int4": True},
      ),
      dict(
          testcase_name="non_bool_flag",
          num_bits=4,
          alg_params={"int2_in_int4": "false"},
      ),
  )
  def test_get_tensor_quant_params_rejects_invalid_int2_in_int4(
      self,
      num_bits: int,
      alg_params: dict[str, object],
  ):
    test_data = np.array([[-1.0, 1.0], [0.5, -0.5]], dtype=np.float32)
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=num_bits,
        symmetric=True,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params=alg_params,
    )
    with self.assertRaisesRegex(ValueError, "int2_in_int4"):
      octav.get_tensor_quant_params(
          op_info=self._get_fc_op_info(tensor_config),
          tensor_quant_config=tensor_config,
          tensor_content=test_data,
      )

  def test_get_tensor_quant_params_int2_in_int4_blockwise(self):
    base_pattern = np.array(
        [-1.5, -0.4, 0.4, 1.5, -1.0, 1.0, -0.1, 0.1], dtype=np.float32
    )
    blk_pos = np.tile(base_pattern, 4)
    blk_neg = -blk_pos
    # Shape (2, 64) with BLOCKWISE_32 -> (2, 2) blocks, including a large
    # outlier block (2e5) that exceeds float16 max if scaled after rounding.
    test_data = np.array(
        [
            np.concatenate(
                [blk_pos * np.float32(1.37), blk_pos * np.float32(1.91)]
            ),
            np.concatenate(
                [blk_neg * np.float32(2.13), blk_neg * np.float32(2e5)]
            ),
        ],
        dtype=np.float32,
    )
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=4,
        symmetric=True,
        granularity=qtyping.QuantGranularity.BLOCKWISE_32,
        algorithm_params={"int2_in_int4": True},
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=self._get_fc_op_info(tensor_config),
        tensor_quant_config=tensor_config,
        tensor_content=test_data,
    )
    self.assertEqual(quant_params.num_bits, 4)
    self.assertEqual(quant_params.block_size, 32)
    self.assertEqual(quant_params.quantized_dimension, 1)
    self.assertEqual(quant_params.scale.shape, (2, 2))
    self.assertEqual(quant_params.scale.dtype, np.float32)
    np.testing.assert_array_equal(quant_params.zero_point, 0)

    # Analytical ALS scale = 0.4 * mult (clamped to 65280 for 2e5),
    # single-rounded to bfloat16 -> float16 -> float32.
    expected_scale = np.array(
        [[0.546875, 0.765625], [0.8515625, 65280.0]], dtype=np.float32
    )
    np.testing.assert_array_equal(quant_params.scale, expected_scale)
    self.assertTrue(np.all(np.isfinite(quant_params.scale.astype(np.float16))))

    # Verify quant_params.scale is already invariant under bfloat16 -> float16
    # FlatBuffer serialization rounding.
    u32 = quant_params.scale.view(np.uint32)
    bf16_u32 = (u32 + np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))) & (
        np.uint32(0xFFFF0000)
    )
    serialized_scale = (
        bf16_u32.view(np.float32).astype(np.float16).astype(np.float32)
    )
    np.testing.assert_array_equal(quant_params.scale, serialized_scale)

    q_data = cast(np.ndarray, quant_params.quantized_data)
    expected_q_pos = np.tile(
        np.array([-3, -1, 1, 3, -3, 3, -1, 1], dtype=np.int8), 8
    )
    expected_q = np.stack([expected_q_pos, -expected_q_pos], axis=0)
    np.testing.assert_array_equal(q_data, expected_q)

  def test_get_tensor_quant_params_int2_in_int4_chunked(self):
    # (6, 16) float32 tensor (384 bytes) with _CHUNK_BYTES=64 exercises the
    # chunked quantization path at 1 row per chunk.
    two_rows = np.array(
        [
            [-1.5, -0.4, 0.4, 1.5, -0.9, 0.9, -0.1, 0.1],
            [3.0, -3.0, 1.1, -1.1, 0.2, -0.2, 2.5, -2.5],
        ],
        dtype=np.float32,
    )
    chunked_data = np.tile(two_rows, (3, 2))
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=4,
        symmetric=True,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params={"int2_in_int4": True},
    )
    with mock.patch.object(octav, "_CHUNK_BYTES", 64):
      chunked_params = octav.get_tensor_quant_params(
          op_info=self._get_fc_op_info(tensor_config),
          tensor_quant_config=tensor_config,
          tensor_content=chunked_data,
      )
    expected_two_scales = np.array([[0.385], [0.89]], dtype=np.float32)
    np.testing.assert_allclose(
        chunked_params.scale,
        np.tile(expected_two_scales, (3, 1)),
        rtol=1e-6,
        atol=1e-6,
    )
    chunked_q = cast(np.ndarray, chunked_params.quantized_data)
    expected_two_q = np.array(
        [
            [-3, -1, 1, 3, -3, 3, -1, 1],
            [3, -3, 1, -1, 1, -1, 3, -3],
        ],
        dtype=np.int8,
    )
    np.testing.assert_array_equal(chunked_q, np.tile(expected_two_q, (3, 2)))

  def test_quantize_int2_in_int4_chunked_higher_rank_matches_unchunked(self):
    rng = np.random.default_rng(123)
    for shape, q_dim, num_channels in [
        ((3, 4, 5, 8), 0, 3),
        ((2, 6, 8), 2, 8),
    ]:
      data = rng.uniform(-3.0, 3.0, size=shape).astype(np.float32)
      scales = np.linspace(0.25, 1.25, num=num_channels, dtype=np.float32)
      quant_params = qtyping.UniformQuantParams(
          scale=scales,
          zero_point=np.zeros(num_channels, dtype=np.int32),
          num_bits=4,
          symmetric=True,
          quantized_dimension=q_dim,
      )
      # pylint: disable-next=protected-access
      unchunked = octav._quantize_int2_in_int4(data, quant_params)
      with mock.patch.object(octav, "_CHUNK_BYTES", 128):
        # pylint: disable-next=protected-access
        chunked = octav._quantize_int2_in_int4(data, quant_params)
      np.testing.assert_array_equal(chunked, unchunked)

  @parameterized.product(
      distribution=["gaussian", "laplace"],
      num_bits=[2, 4],
      centered=[True, False],
  )
  def test_continuous_weights_als_beats_octav_only_and_min_max(
      self, distribution: str, num_bits: int, centered: bool
  ):
    if num_bits != 2 and centered:
      self.skipTest("centered applies only to 2-bit quantization.")
    rng = np.random.default_rng(2026)
    channel_scales = rng.uniform(0.5, 1.5, size=(64, 1)).astype(np.float32)
    if distribution == "gaussian":
      base_weights = rng.normal(0.0, 0.25, size=(64, 1024)).astype(np.float32)
    else:
      base_weights = rng.laplace(0.0, 0.2, size=(64, 1024)).astype(np.float32)
    weights = base_weights * channel_scales

    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=num_bits,
        symmetric=True,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params=({"centered": centered} if num_bits == 2 else {}),
    )
    fc_op_info = self._get_fc_op_info(tensor_config)

    # Full OCTAV-initialized ALS.
    als_params = octav.get_tensor_quant_params(
        op_info=fc_op_info,
        tensor_quant_config=tensor_config,
        tensor_content=weights,
    )
    zp_offset = np.float32(0.5) if centered else np.float32(0.0)
    als_dequant = (
        cast(np.ndarray, als_params.quantized_data).astype(np.float32)
        + zp_offset
    ) * als_params.scale

    # Continuous OCTAV initialization alone (als_iterations=0).
    orig_guess = octav._guess_clipping_with_octav  # pylint: disable=protected-access
    with mock.patch.object(
        octav,
        "_guess_clipping_with_octav",
        side_effect=lambda *args, **kwargs: orig_guess(
            *args, **(kwargs | {"als_iterations": 0})
        ),
    ):
      octav_only_params = octav.get_tensor_quant_params(
          op_info=fc_op_info,
          tensor_quant_config=tensor_config,
          tensor_content=weights,
      )
    octav_only_dequant = (
        cast(np.ndarray, octav_only_params.quantized_data).astype(np.float32)
        + zp_offset
    ) * octav_only_params.scale

    # Naive min-max on the same grid.
    if centered:
      min_max_scale = np.max(np.abs(weights), axis=1, keepdims=True) / (
          np.float32(1.5)
      )
      min_max_dequant = (
          np.clip(np.rint(weights / min_max_scale - 0.5), -2.0, 1.0) + 0.5
      ) * min_max_scale
    else:
      qmax = (1 << (num_bits - 1)) - 1
      qmin = -(1 << (num_bits - 1))
      min_max_scale = np.max(np.abs(weights), axis=1, keepdims=True) / (
          np.float32(qmax)
      )
      min_max_dequant = (
          np.clip(np.rint(weights / min_max_scale), qmin, qmax) * min_max_scale
      )

    weights_f64 = weights.astype(np.float64)
    als_mse = float(
        np.mean((als_dequant.astype(np.float64) - weights_f64) ** 2)
    )
    octav_only_mse = float(
        np.mean((octav_only_dequant.astype(np.float64) - weights_f64) ** 2)
    )
    min_max_mse = float(
        np.mean((min_max_dequant.astype(np.float64) - weights_f64) ** 2)
    )

    logging.info(
        "Continuous %s INT%d (centered=%s) MSE: als=%.6e, octav_only=%.6e,"
        " min_max=%.6e",
        distribution,
        num_bits,
        centered,
        als_mse,
        octav_only_mse,
        min_max_mse,
    )
    self.assertLess(
        als_mse,
        octav_only_mse,
        f"Expected ALS MSE ({als_mse:.6e}) < OCTAV-only ({octav_only_mse:.6e})"
        f" for {distribution} INT{num_bits} (centered={centered}).",
    )
    self.assertLess(
        octav_only_mse,
        min_max_mse,
        f"Expected OCTAV-only MSE ({octav_only_mse:.6e}) < min-max"
        f" ({min_max_mse:.6e}) for {distribution} INT{num_bits}.",
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="channelwise_default_centered",
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          alg_params={},
          expected_quantized_dim=0,
          expected_scale=[[0.77], [1.78]],
          expected_zp=[[-0.5]],
          expected_zp_dtype=np.float32,
          expected_q=[
              [-2, -1, 0, 1, -2, 1, -1, 0],
              [1, -2, 0, -1, 0, -1, 1, -2],
          ],
      ),
      dict(
          testcase_name="tensorwise_default_centered",
          granularity=qtyping.QuantGranularity.TENSORWISE,
          alg_params={},
          expected_quantized_dim=None,
          expected_scale=[[1.725]],
          expected_zp=[[-0.5]],
          expected_zp_dtype=np.float32,
          expected_q=[
              [-1, -1, 0, 0, -1, 0, -1, 0],
              [1, -2, 0, -1, 0, -1, 1, -2],
          ],
      ),
      dict(
          testcase_name="channelwise_explicit_mid_tread",
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          alg_params={"centered": False},
          expected_quantized_dim=0,
          expected_scale=[[1.2], [2.75]],
          expected_zp=[[0], [0]],
          expected_zp_dtype=np.int8,
          expected_q=[
              [-1, 0, 0, 1, -1, 1, 0, 0],
              [1, -1, 0, 0, 0, 0, 1, -1],
          ],
      ),
  )
  def test_get_tensor_quant_params_centered_int2(
      self,
      granularity: qtyping.QuantGranularity,
      alg_params: dict[str, object],
      expected_quantized_dim: int | None,
      expected_scale: list[list[float]],
      expected_zp: list[list[float]] | list[list[int]],
      expected_zp_dtype: type[np.number],
      expected_q: list[list[int]],
  ):
    test_data = np.array(
        [
            [-1.5, -0.4, 0.4, 1.5, -0.9, 0.9, -0.1, 0.1],
            [3.0, -3.0, 1.1, -1.1, 0.2, -0.2, 2.5, -2.5],
        ],
        dtype=np.float32,
    )
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=2,
        granularity=granularity,
        algorithm_params=alg_params,
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=self._get_fc_op_info(tensor_config),
        tensor_quant_config=tensor_config,
        tensor_content=test_data,
    )
    self.assertEqual(quant_params.num_bits, 2)
    self.assertEqual(quant_params.quantized_dimension, expected_quantized_dim)
    self.assertEqual(quant_params.scale.dtype, np.float32)
    self.assertEqual(quant_params.zero_point.dtype, expected_zp_dtype)
    np.testing.assert_array_equal(quant_params.zero_point, expected_zp)
    np.testing.assert_allclose(
        quant_params.scale,
        np.array(expected_scale, dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    q_data = cast(np.ndarray, quant_params.quantized_data)
    np.testing.assert_array_equal(q_data, np.array(expected_q, dtype=np.int8))

  def test_centered_int2_matches_int2_in_int4_and_beats_mid_tread(self):
    rng = np.random.default_rng(2028)
    weights = rng.laplace(0.0, 0.2, size=(16, 256)).astype(np.float32)
    centered_cfg = qtyping.TensorQuantizationConfig(
        num_bits=2,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
    )
    mid_tread_cfg = qtyping.TensorQuantizationConfig(
        num_bits=2,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params={"centered": False},
    )
    emulated_cfg = qtyping.TensorQuantizationConfig(
        num_bits=4,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params={"int2_in_int4": True},
    )

    centered_qp = octav.get_tensor_quant_params(
        self._get_fc_op_info(centered_cfg), centered_cfg, weights
    )
    mid_tread_qp = octav.get_tensor_quant_params(
        self._get_fc_op_info(mid_tread_cfg), mid_tread_cfg, weights
    )
    emulated_qp = octav.get_tensor_quant_params(
        self._get_fc_op_info(emulated_cfg), emulated_cfg, weights
    )

    centered_dequant = (
        cast(np.ndarray, centered_qp.quantized_data).astype(np.float32) + 0.5
    ) * centered_qp.scale
    emulated_dequant = (
        cast(np.ndarray, emulated_qp.quantized_data).astype(np.float32)
        * emulated_qp.scale
    )
    mid_tread_dequant = (
        cast(np.ndarray, mid_tread_qp.quantized_data).astype(np.float32)
        * mid_tread_qp.scale
    )
    np.testing.assert_allclose(
        centered_dequant, emulated_dequant, rtol=1e-6, atol=1e-6
    )
    centered_mse = float(np.mean((centered_dequant - weights) ** 2))
    mid_tread_mse = float(np.mean((mid_tread_dequant - weights) ** 2))
    self.assertLess(centered_mse, mid_tread_mse)

  def test_get_tensor_quant_params_centered_int2_multiaxis_blockwise(self):
    rng = np.random.default_rng(42)
    weights = rng.normal(0.0, 1.0, size=(2, 3, 64)).astype(np.float32)
    tensor_config = qtyping.TensorQuantizationConfig(
        num_bits=2,
        granularity=qtyping.QuantGranularity.BLOCKWISE_32,
        quantized_dimensions=(0, 1),
    )
    op_info = qtyping.OpInfo(
        op=qtyping.OperatorT(),
        op_name=qtyping.TFLOperationName.CUSTOM_OP,
        subgraph_op_index=0,
        op_quant_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=tensor_config
        ),
    )
    quant_params = octav.get_tensor_quant_params(
        op_info=op_info,
        tensor_quant_config=tensor_config,
        tensor_content=weights,
    )
    expected_zp = [[[-0.5]]]
    self.assertIsNone(quant_params.quantized_dimension)
    self.assertEqual(quant_params.quantized_dimensions, (0, 1))
    self.assertEqual(quant_params.block_size, 32)
    self.assertEqual(quant_params.scale.shape, (2, 3, 2))
    np.testing.assert_array_equal(quant_params.zero_point, expected_zp)
    self.assertIsNotNone(quant_params.quantized_data)
    q_data = cast(np.ndarray, quant_params.quantized_data)
    self.assertEqual(q_data.shape, (2, 3, 64))
    dequant = (
        q_data.reshape(2, 3, 2, 32).astype(np.float32)
        - np.asarray(expected_zp, dtype=np.float32)[..., np.newaxis]
    ) * quant_params.scale[..., np.newaxis]
    mse = float(np.mean((dequant.reshape(weights.shape) - weights) ** 2))
    self.assertLess(mse, 0.13)

  def test_centered_int2_reaches_lloyd_max_gaussian_and_exact_bimodal(self):
    rng = np.random.default_rng(77)
    gaussian = rng.normal(0.0, 1.0, size=(8, 4096)).astype(np.float32)
    cfg = qtyping.TensorQuantizationConfig(
        num_bits=2, granularity=qtyping.QuantGranularity.CHANNELWISE
    )
    qp = octav.get_tensor_quant_params(self._get_fc_op_info(cfg), cfg, gaussian)
    # 4-level Gaussian Lloyd-Max optimal step is ~0.9957 (RelRMSE ~0.3447).
    np.testing.assert_allclose(qp.scale, 0.9957, rtol=0.03)
    dequant = (
        cast(np.ndarray, qp.quantized_data).astype(np.float32) + 0.5
    ) * qp.scale
    rel_rmse = float(np.sqrt(np.mean((dequant - gaussian) ** 2)))
    self.assertLess(rel_rmse, 0.348)

    # Bimodal {-1, +1} must reconstruct exactly at +-1.5 * (2/3) = +-1.0
    # without being capped at absmax / 2.0.
    bimodal = np.array([[-1.0, 1.0, -1.0, 1.0]], dtype=np.float32)
    qp_bi = octav.get_tensor_quant_params(
        self._get_fc_op_info(cfg), cfg, bimodal
    )
    np.testing.assert_allclose(qp_bi.scale, [[2.0 / 3.0]], rtol=1e-6, atol=1e-6)
    dequant_bi = (
        cast(np.ndarray, qp_bi.quantized_data).astype(np.float32) + 0.5
    ) * qp_bi.scale
    np.testing.assert_allclose(dequant_bi, bimodal, rtol=1e-6, atol=1e-6)

  def test_guess_clipping_chunked_matches_unchunked_bit_exact(self):
    rng = np.random.default_rng(99)
    data = rng.normal(0.0, 0.05, size=(12, 64)).astype(np.float32)
    unchunked = octav._guess_clipping_with_octav(  # pylint: disable=protected-access
        data, bits=4, axis=1
    )
    with mock.patch.object(octav, "_CHUNK_BYTES", 512):
      chunked = octav._guess_clipping_with_octav(  # pylint: disable=protected-access
          data, bits=4, axis=1
      )
    np.testing.assert_array_equal(chunked, unchunked)

  def test_scale_invariance_tiny_and_extreme_outlier(self):
    rng = np.random.default_rng(101)
    base = rng.normal(0.0, 1.0, size=(4, 512)).astype(np.float32)
    tiny = base * np.float32(1e-5)
    g_base = octav._guess_clipping_with_octav(base, bits=4, axis=1)  # pylint: disable=protected-access
    g_tiny = octav._guess_clipping_with_octav(tiny, bits=4, axis=1)  # pylint: disable=protected-access
    np.testing.assert_allclose(g_tiny, g_base * np.float32(1e-5), rtol=1e-5)

    # Extreme single outlier row: ALS must snap to near-optimal step rather
    # than over-clipping the outlier under continuous uniform-noise OCTAV.
    row = np.where(np.arange(1024) % 2 == 0, 1e-3, -1e-3).astype(np.float32)
    row[0] = 100.0
    cfg = qtyping.TensorQuantizationConfig(
        num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
    )
    qp = octav.get_tensor_quant_params(
        self._get_fc_op_info(cfg), cfg, row.reshape(1, -1)
    )
    dequant = cast(np.ndarray, qp.quantized_data).astype(np.float32) * qp.scale
    mse = float(np.mean((dequant - row.reshape(1, -1)) ** 2))
    self.assertLess(mse, 1e-4)


if __name__ == "__main__":
  absltest.main()
