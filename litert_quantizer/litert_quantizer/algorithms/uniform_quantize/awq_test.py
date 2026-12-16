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

"""Tests for AWQ activation-aware weight quantization and materialization."""

import collections
import pathlib
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from litert_quantizer import qtyping
from litert_quantizer.algorithms.uniform_quantize import awq
from litert_quantizer.algorithms.uniform_quantize import common_quantize
from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor
from litert_quantizer.algorithms.utils import common_utils
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils

_TEST_DATA_PREFIX_PATH = test_utils.get_path_to_datafile('../../tests/models')
_TFLOpName = qtyping.TFLOperationName
_TensorQuantConfig = qtyping.TensorQuantizationConfig
_ComputePrecision = qtyping.ComputePrecision


def _op_info(
    op_name: _TFLOpName = _TFLOpName.FULLY_CONNECTED,
) -> qtyping.OpInfo:
  return qtyping.OpInfo(
      op=qtyping.OperatorT(),
      op_name=op_name,
      op_quant_config=qtyping.OpQuantizationConfig(),
      subgraph_op_index=-1,
  )


def _effective_dequantized_weight(
    quant_params: qtyping.UniformQuantParams,
) -> np.ndarray:
  if quant_params.quantized_data is None:
    raise ValueError('quantized_data cannot be None')
  if quant_params.custom_algorithm_param is None:
    raise ValueError('custom_algorithm_param cannot be None')
  w_scaled_dq = uniform_quantize_tensor.uniform_dequantize(
      quant_params.quantized_data, quant_params
  ).astype(np.float64)
  multiplier = np.asarray(
      quant_params.custom_algorithm_param['multiplier'], dtype=np.float64
  )
  return w_scaled_dq * multiplier


class AwqQuantParamsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._rng = np.random.default_rng(0)

  def _outlier_fc_problem(self, out_ch: int = 16, in_ch: int = 64):
    w = self._rng.normal(scale=0.5, size=(out_ch, in_ch)).astype(np.float32)
    x = self._rng.normal(scale=0.5, size=(256, in_ch)).astype(np.float64)
    # Inject strong activation outliers on the first 4 channels.
    x[:, :4] *= 40.0
    act_scale = np.mean(np.abs(x), axis=0).astype(np.float32)
    gram = ((x.T @ x) / x.shape[0]).astype(np.float32)
    return w, x, act_scale, gram

  @parameterized.named_parameters(
      dict(
          testcase_name='channelwise_int4',
          in_ch=32,
          out_ch=16,
          num_bits=4,
          granularity=qtyping.QuantGranularity.CHANNELWISE,
          expected_scale_shape=(16, 1),
          expected_block_size=0,
          expected_quantized_dimension=0,
          expected_qmin=-8,
          expected_qmax=7,
      ),
      dict(
          testcase_name='blockwise_32_int4',
          in_ch=64,
          out_ch=8,
          num_bits=4,
          granularity=qtyping.QuantGranularity.BLOCKWISE_32,
          expected_scale_shape=(8, 2),
          expected_block_size=32,
          expected_quantized_dimension=1,
          expected_qmin=-8,
          expected_qmax=7,
      ),
      dict(
          testcase_name='tensorwise_int8',
          in_ch=32,
          out_ch=12,
          num_bits=8,
          granularity=qtyping.QuantGranularity.TENSORWISE,
          expected_scale_shape=(1, 1),
          expected_block_size=0,
          expected_quantized_dimension=None,
          expected_qmin=-127,
          expected_qmax=127,
      ),
  )
  def test_fc_shapes_and_quantized_ranges(
      self,
      in_ch: int,
      out_ch: int,
      num_bits: int,
      granularity: qtyping.QuantGranularity,
      expected_scale_shape: tuple[int, int],
      expected_block_size: int,
      expected_quantized_dimension: int | None,
      expected_qmin: int,
      expected_qmax: int,
  ):
    w, _, act_scale, gram = self._outlier_fc_problem(out_ch=out_ch, in_ch=in_ch)
    quant_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(num_bits=num_bits, granularity=granularity),
        w,
        {'activation_tensor_qsv': {'act_scale': act_scale, 'gram': gram}},
    )
    self.assertEqual(quant_params.scale.shape, expected_scale_shape)
    self.assertEqual(
        quant_params.quantized_dimension, expected_quantized_dimension
    )
    self.assertEqual(quant_params.block_size, expected_block_size)
    np.testing.assert_array_equal(
        quant_params.zero_point, np.zeros(expected_scale_shape, dtype=np.int32)
    )
    q_data = cast(np.ndarray, quant_params.quantized_data)
    self.assertEqual(q_data.shape, w.shape)
    self.assertEqual(q_data.dtype, np.int8)
    self.assertGreaterEqual(int(q_data.min()), expected_qmin)
    self.assertLessEqual(int(q_data.max()), expected_qmax)
    custom_params = quant_params.custom_algorithm_param
    self.assertIsNotNone(custom_params)
    self.assertEqual(custom_params['multiplier'].shape, (in_ch,))
    self.assertEqual(custom_params['multiplier'].dtype, np.float32)

  @parameterized.named_parameters(
      dict(testcase_name='default_fast_mode', use_exact_mode=False),
      dict(testcase_name='exact_mse_opt_in', use_exact_mode=True),
  )
  def test_awq_reduces_output_mse_with_activation_outliers(
      self, use_exact_mode: bool
  ):
    w, x, act_scale, gram = self._outlier_fc_problem()
    qsv: dict[str, Any] = {'act_scale': act_scale}
    cfg_kwargs: dict[str, Any] = {}
    if use_exact_mode:
      qsv['gram'] = gram
      cfg_kwargs['algorithm_params'] = {'fast_mode': False}

    cfg = _TensorQuantConfig(
        num_bits=4,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        **cfg_kwargs,
    )
    awq_params = awq.get_tensor_quant_params(_op_info(), cfg, w, qsv)
    baseline_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
        ),
        w,
        None,
    )

    y_fp = x @ w.T
    y_awq = x @ _effective_dequantized_weight(awq_params).T
    y_base = x @ _effective_dequantized_weight(baseline_params).T
    mse_awq = float(np.mean((y_fp - y_awq) ** 2))
    mse_base = float(np.mean((y_fp - y_base) ** 2))

    self.assertLess(mse_awq, 0.25 * mse_base)
    self.assertIsNotNone(awq_params.custom_algorithm_param)
    multiplier = awq_params.custom_algorithm_param['multiplier']
    self.assertFalse(
        np.allclose(multiplier, np.ones(w.shape[1], dtype=np.float32))
    )

  def test_exact_gram_mode_uses_off_diagonal_correlations_and_beats_proxy(self):
    # Channels 0 and 1 have huge anti-correlated activations (x_1 = -x_0) and
    # identical weight columns, so their quantization errors cancel in y = X W^T
    # via the off-diagonal Gram entries C[0, 1] = -C[0, 0]. The diagonal proxy
    # ignores C[0, 1], over-scales channels 0..1, and degrades channels 2..15.
    rng = np.random.default_rng(7)
    x = rng.normal(scale=1.0, size=(128, 16)).astype(np.float64)
    latent = rng.normal(scale=40.0, size=128)
    x[:, 0] = latent
    x[:, 1] = -latent
    w = rng.normal(scale=0.5, size=(8, 16)).astype(np.float32)
    w[:, 1] = w[:, 0]

    act_scale = np.mean(np.abs(x), axis=0).astype(np.float32)
    gram = ((x.T @ x) / x.shape[0]).astype(np.float32)
    qsv = {'act_scale': act_scale, 'gram': gram}

    fast_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
        ),
        w,
        qsv,
    )
    exact_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_params={'fast_mode': False},
        ),
        w,
        qsv,
    )

    y_fp = x @ w.astype(np.float64).T
    mse_fast = float(
        np.mean((y_fp - x @ _effective_dequantized_weight(fast_params).T) ** 2)
    )
    mse_exact = float(
        np.mean((y_fp - x @ _effective_dequantized_weight(exact_params).T) ** 2)
    )
    self.assertLess(mse_exact, 0.5 * mse_fast)
    self.assertIsNotNone(fast_params.custom_algorithm_param)
    self.assertIsNotNone(exact_params.custom_algorithm_param)
    self.assertFalse(
        np.allclose(
            exact_params.custom_algorithm_param['multiplier'],
            fast_params.custom_algorithm_param['multiplier'],
        )
    )

  def test_missing_act_scale_warns_and_falls_back_to_unit_scales(self):
    w, _, _, _ = self._outlier_fc_problem(out_ch=8, in_ch=32)
    with self.assertLogs(level='WARNING') as logs:
      quant_params = awq.get_tensor_quant_params(
          _op_info(),
          _TensorQuantConfig(
              num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
          ),
          w,
          None,
      )
    self.assertIn('no activation statistics', '\n'.join(logs.output))
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    np.testing.assert_allclose(
        quant_params.custom_algorithm_param['multiplier'],
        np.ones(32, dtype=np.float32),
    )

  def test_extract_awq_stats_falls_through_when_outer_act_scale_is_none(self):
    w, x, act_scale, _ = self._outlier_fc_problem()
    qsv = {
        'act_scale': None,
        'activation_tensor_qsv': {'act_scale': act_scale},
    }
    quant_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
        ),
        w,
        qsv,
    )
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    self.assertFalse(
        np.allclose(
            quant_params.custom_algorithm_param['multiplier'],
            np.ones(w.shape[1], dtype=np.float32),
        )
    )
    y_fp = x @ w.T
    y_awq = x @ _effective_dequantized_weight(quant_params).T
    self.assertTrue(np.isfinite(np.mean((y_fp - y_awq) ** 2)))

  def test_missing_gram_in_exact_mode_warns_and_falls_back_to_proxy(self):
    w, x, act_scale, _ = self._outlier_fc_problem()
    with self.assertLogs(level='WARNING') as logs:
      quant_params = awq.get_tensor_quant_params(
          _op_info(),
          _TensorQuantConfig(
              num_bits=4,
              granularity=qtyping.QuantGranularity.CHANNELWISE,
              algorithm_params={'fast_mode': False},
          ),
          w,
          {'act_scale': act_scale},
      )
    self.assertIn('no input Gram matrix', '\n'.join(logs.output))
    y_fp = x @ w.T
    y_awq = x @ _effective_dequantized_weight(quant_params).T
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    self.assertFalse(
        np.allclose(
            quant_params.custom_algorithm_param['multiplier'],
            np.ones(64, dtype=np.float32),
        )
    )
    self.assertTrue(np.isfinite(np.mean((y_fp - y_awq) ** 2)))

  def test_default_mode_ignores_missing_gram_without_warning(self):
    w, _, act_scale, _ = self._outlier_fc_problem()
    with self.assertNoLogs(level='WARNING'):
      quant_params = awq.get_tensor_quant_params(
          _op_info(),
          _TensorQuantConfig(
              num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
          ),
          w,
          {'act_scale': act_scale},
      )
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    self.assertFalse(
        np.allclose(
            quant_params.custom_algorithm_param['multiplier'],
            np.ones(64, dtype=np.float32),
        )
    )

  def test_non_finite_gram_in_exact_mode_warns_and_falls_back_to_proxy(self):
    w, x, act_scale, gram = self._outlier_fc_problem()
    gram_nan = gram.copy()
    gram_nan[0, 0] = np.nan
    with self.assertLogs(level='WARNING') as logs:
      quant_params = awq.get_tensor_quant_params(
          _op_info(),
          _TensorQuantConfig(
              num_bits=4,
              granularity=qtyping.QuantGranularity.CHANNELWISE,
              algorithm_params={'fast_mode': False},
          ),
          w,
          {'act_scale': act_scale, 'gram': gram_nan},
      )
    self.assertIn('non-finite values', '\n'.join(logs.output))
    y_fp = x @ w.T
    y_awq = x @ _effective_dequantized_weight(quant_params).T
    self.assertTrue(np.isfinite(np.mean((y_fp - y_awq) ** 2)))
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    self.assertFalse(
        np.allclose(
            quant_params.custom_algorithm_param['multiplier'],
            np.ones(64, dtype=np.float32),
        )
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='unsupported_op',
          op_name=_TFLOpName.CONV_2D,
          weight_shape=(16, 3, 3, 32),
          error_regex='FULLY_CONNECTED only',
      ),
      dict(
          testcase_name='asymmetric_weight',
          symmetric=False,
          error_regex='symmetric weight quantization',
      ),
      dict(
          testcase_name='non_int_weight_dtype',
          num_bits=8,
          dtype=qtyping.TensorDataType.FLOAT,
          error_regex='signed integer \\(INT\\) weight quantization',
      ),
      dict(
          testcase_name='non_2d_weights',
          weight_shape=(2, 8, 16),
          error_regex='expects 2-D weights',
      ),
      dict(
          testcase_name='invalid_fast_mode_type',
          algorithm_params={'fast_mode': 'yes'},
          error_regex='must be a bool',
      ),
      dict(
          testcase_name='mismatched_act_scale_shape',
          tensor_qsv={'act_scale': np.ones(8, dtype=np.float32)},
          error_regex='act_scale has 8 channels',
      ),
      dict(
          testcase_name='mismatched_gram_shape',
          algorithm_params={'fast_mode': False},
          tensor_qsv={
              'act_scale': np.ones(16, dtype=np.float32),
              'gram': np.eye(8, dtype=np.float32),
          },
          error_regex='input Gram matrix has shape',
      ),
  )
  def test_get_tensor_quant_params_invalid_input_raises(
      self,
      *,
      error_regex: str,
      op_name: _TFLOpName = _TFLOpName.FULLY_CONNECTED,
      weight_shape: tuple[int, ...] = (8, 16),
      num_bits: int = 4,
      symmetric: bool = True,
      dtype: qtyping.TensorDataType = qtyping.TensorDataType.INT,
      algorithm_params: dict[str, Any] | None = None,
      tensor_qsv: dict[str, Any] | None = None,
  ):
    cfg_kwargs: dict[str, Any] = {
        'num_bits': num_bits,
        'symmetric': symmetric,
        'dtype': dtype,
    }
    if algorithm_params is not None:
      cfg_kwargs['algorithm_params'] = algorithm_params
    tensor_config = _TensorQuantConfig(**cfg_kwargs)
    w = self._rng.normal(size=weight_shape).astype(np.float32)
    with self.assertRaisesRegex(ValueError, error_regex):
      awq.get_tensor_quant_params(
          _op_info(op_name), tensor_config, w, tensor_qsv
      )

  def test_get_tensor_quant_params_none_content_falls_back_to_min_max(self):
    quant_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(num_bits=8, symmetric=False),
        tensor_content=None,
        tensor_qsv={'min': np.array([-2.0]), 'max': np.array([2.0])},
    )
    self.assertIsNone(quant_params.quantized_data)
    self.assertIsNone(quant_params.custom_algorithm_param)
    self.assertGreater(float(quant_params.scale.item()), 0.0)

  def test_all_zero_act_scale_stays_unit_scaled(self):
    w = self._rng.normal(scale=0.5, size=(8, 16)).astype(np.float32)
    quant_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
        ),
        w,
        {'act_scale': np.zeros(16, dtype=np.float32)},
    )
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    np.testing.assert_allclose(
        quant_params.custom_algorithm_param['multiplier'],
        np.ones(16, dtype=np.float32),
    )

  def test_extreme_act_scale_normalization_does_not_overflow(self):
    w = self._rng.normal(scale=0.5, size=(8, 16)).astype(np.float32)
    act_scale = np.full(16, 1e180, dtype=np.float64)
    act_scale[:2] = 1e182
    quant_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
        ),
        w,
        {'act_scale': act_scale},
    )
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    scales = 1.0 / np.asarray(
        quant_params.custom_algorithm_param['multiplier'], dtype=np.float64
    )
    self.assertTrue(np.all(np.isfinite(scales)))
    self.assertGreater(float(np.min(scales)), 1e-3)
    self.assertGreater(float(np.min(scales[:2])), float(np.max(scales[2:])))

  def test_partial_dead_channels_do_not_blow_up_active_scales(self):
    w = self._rng.normal(scale=0.5, size=(16, 32)).astype(np.float32)
    act_scale = np.ones(32, dtype=np.float32)
    act_scale[:4] = 20.0
    act_scale[16:] = 0.0  # Dead ReLU channels.
    gram = np.diag(act_scale * act_scale).astype(np.float32)
    quant_params = awq.get_tensor_quant_params(
        _op_info(),
        _TensorQuantConfig(
            num_bits=4,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_params={'fast_mode': False},
        ),
        w,
        {'act_scale': act_scale, 'gram': gram},
    )
    self.assertIsNotNone(quant_params.custom_algorithm_param)
    scales = 1.0 / np.asarray(
        quant_params.custom_algorithm_param['multiplier'], dtype=np.float64
    )
    self.assertLess(float(np.max(scales[:16])), 10.0)
    self.assertGreater(float(np.min(scales[:16])), 0.1)
    self.assertGreater(float(np.min(scales[:4])), float(np.max(scales[4:16])))
    np.testing.assert_array_equal(scales[16:], np.ones(16))

  def test_near_zero_active_channel_is_floored_and_does_not_distort_scales(
      self,
  ):
    w = self._rng.normal(scale=0.5, size=(16, 32)).astype(np.float32)
    cfg = _TensorQuantConfig(
        num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
    )
    act_scale_a = np.ones(32, dtype=np.float32)
    act_scale_a[:4] = 20.0
    act_scale_a[-1] = 1e-12  # Active (> 0), below 1e-8 * s_max floor.
    act_scale_b = act_scale_a.copy()
    act_scale_b[-1] = 1e-24  # Smaller active channel; hits same floor.

    params_a = awq.get_tensor_quant_params(
        _op_info(), cfg, w, {'act_scale': act_scale_a}
    )
    params_b = awq.get_tensor_quant_params(
        _op_info(), cfg, w, {'act_scale': act_scale_b}
    )
    self.assertIsNotNone(params_a.custom_algorithm_param)
    self.assertIsNotNone(params_b.custom_algorithm_param)
    mult_a = params_a.custom_algorithm_param['multiplier']
    mult_b = params_b.custom_algorithm_param['multiplier']
    np.testing.assert_allclose(mult_a, mult_b)
    self.assertFalse(np.allclose(mult_a, np.ones(32, dtype=np.float32)))
    scales_a = 1.0 / np.asarray(mult_a, dtype=np.float64)
    self.assertGreater(float(scales_a[-1]), 1e-3)
    self.assertGreater(float(np.min(scales_a[:4])), float(np.max(scales_a[4:])))


class AwqCalibrateTest(parameterized.TestCase):

  def _make_fc_graph(self):
    t_in = qtyping.TensorT()
    t_in.name = b'fc_input'
    t_in.buffer = 0
    t_out = qtyping.TensorT()
    t_out.name = b'fc_output'
    t_out.buffer = 1
    buf_in = qtyping.BufferT()
    buf_out = qtyping.BufferT()
    op = qtyping.OperatorT()
    op.inputs = [0]
    op.outputs = [1]
    graph_info = qtyping.GraphInfo(
        subgraph_tensors=[t_in, t_out],
        buffers=[buf_in, buf_out],
    )
    return op, graph_info

  def _exact_mse_op_config(self) -> qtyping.OpQuantizationConfig:
    return qtyping.OpQuantizationConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4, algorithm_params={'fast_mode': False}
        )
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='default_fast_mode_collects_act_scale_only',
          algorithm_params=None,
          expected_gram=None,
      ),
      dict(
          testcase_name='other_algorithm_params_defaults_to_fast_mode',
          algorithm_params={'other_param': 1},
          expected_gram=None,
      ),
      dict(
          testcase_name='exact_mode_collects_act_scale_and_gram',
          algorithm_params={'fast_mode': False},
          # x_flat.T @ x_flat / 4 = [[20, 0], [0, 40]] / 4 = [[5, 0], [0, 10]]
          expected_gram=[[5.0, 0.0], [0.0, 10.0]],
      ),
  )
  def test_calibrate_collects_expected_input_stats(
      self,
      algorithm_params: dict[str, Any] | None,
      expected_gram: list[list[float]] | None,
  ):
    op, graph_info = self._make_fc_graph()
    # 3-D (batch=2, seq=2, ch=2) input -> 4 token rows:
    # [[1, -2], [-3, 4], [1, 2], [-3, -4]]
    x = np.array(
        [[[1.0, -2.0], [-3.0, 4.0]], [[1.0, 2.0], [-3.0, -4.0]]],
        dtype=np.float32,
    )
    y = np.ones((2, 2, 5), dtype=np.float32)
    op_quant_config = None
    if algorithm_params is not None:
      op_quant_config = qtyping.OpQuantizationConfig(
          weight_tensor_config=_TensorQuantConfig(
              num_bits=4, algorithm_params=algorithm_params
          )
      )
    result = awq.calibrate(
        op,
        graph_info,
        {'fc_input': x, 'fc_output': y},
        op_quant_config=op_quant_config,
    )

    self.assertIn('fc_input', result)
    self.assertIn('fc_output', result)
    np.testing.assert_allclose(result['fc_input']['act_scale'], [2.0, 3.0])
    self.assertEqual(int(result['fc_input']['awq_num_samples']), 4)
    self.assertNotIn('num_samples', result['fc_input'])
    if expected_gram is None:
      self.assertNotIn('gram', result['fc_input'])
    else:
      np.testing.assert_allclose(result['fc_input']['gram'], expected_gram)
    # Output tensor should not allocate AWQ statistics.
    self.assertNotIn('act_scale', result['fc_output'])
    self.assertNotIn('gram', result['fc_output'])
    self.assertNotIn('awq_num_samples', result['fc_output'])
    self.assertNotIn('num_samples', result['fc_output'])

  def test_calibrate_filters_out_of_range_and_non_finite_rows(self):
    op, graph_info = self._make_fc_graph()
    # 3.2e38 is finite in float32 (< 3.4e38) but exceeds default valid_range
    # (-3e38, 3e38), exercising the range filter independently of inf.
    x = np.array(
        [[1.0, -3.0], [np.inf, 2.0], [3.2e38, 1.0], [-3.0, 1.0]],
        dtype=np.float32,
    )
    y = np.ones((4, 5), dtype=np.float32)
    result = awq.calibrate(
        op,
        graph_info,
        {'fc_input': x, 'fc_output': y},
        op_quant_config=self._exact_mse_op_config(),
    )
    np.testing.assert_allclose(result['fc_input']['act_scale'], [2.0, 2.0])
    self.assertEqual(int(result['fc_input']['awq_num_samples']), 2)
    np.testing.assert_allclose(
        result['fc_input']['gram'], [[5.0, -3.0], [-3.0, 5.0]]
    )

  def test_calibrate_invalidates_gram_on_float32_overflow(self):
    op, graph_info = self._make_fc_graph()
    x = np.array([[1e20, 1e20], [1e20, -1e20]], dtype=np.float32)
    y = np.ones((2, 5), dtype=np.float32)
    with self.assertLogs(level='WARNING') as logs:
      result = awq.calibrate(
          op,
          graph_info,
          {'fc_input': x, 'fc_output': y},
          op_quant_config=self._exact_mse_op_config(),
      )
    self.assertIn('overflowed float32', '\n'.join(logs.output))
    self.assertIn('act_scale', result['fc_input'])
    self.assertIn('gram', result['fc_input'])
    self.assertIsNone(result['fc_input']['gram'])

  def test_calibrate_handles_zero_channel_tensor_without_raising(self):
    op, graph_info = self._make_fc_graph()
    x_empty = np.empty((2, 0), dtype=np.float32)
    qsv_stub = {'min': np.array([[0.0]]), 'max': np.array([[0.0]])}
    with mock.patch.object(
        common_quantize,
        'collect_activation_tensor_statistics',
        autospec=True,
        spec_set=True,
        side_effect=[('fc_input', x_empty, dict(qsv_stub)), None],
    ):
      result = awq.calibrate(op, graph_info, {'fc_input': x_empty})
    self.assertNotIn('act_scale', result['fc_input'])
    self.assertNotIn('gram', result['fc_input'])


class AwqMaterializeFullyConnectedTest(parameterized.TestCase):

  _FC_SUBGRAPH_OP_INDEX = 3

  def setUp(self):
    super().setUp()
    self._test_model_path = str(
        pathlib.Path(_TEST_DATA_PREFIX_PATH) / 'conv_fc_mnist.tflite'
    )
    self._test_model = tfl_flatbuffer_utils.read_model(self._test_model_path)
    self._subgraph = self._test_model.subgraphs[0]
    self._graph_info = qtyping.GraphInfo(
        subgraph_tensors=self._subgraph.tensors,
        buffers=self._test_model.buffers,
    )
    self._fc_op = self._subgraph.operators[self._FC_SUBGRAPH_OP_INDEX]
    input_tensor, self._weight_tensor, _, _ = (
        tfl_flatbuffer_utils.parse_fc_bmm_conv_tensors(
            self._fc_op, self._subgraph.tensors
        )
    )
    weight_data = tfl_flatbuffer_utils.get_tensor_data(
        self._weight_tensor, self._graph_info.buffers
    )
    assert weight_data is not None
    self._num_weight_elements = int(np.size(weight_data))
    self._input_tensor_name = tfl_flatbuffer_utils.get_tensor_name(input_tensor)
    self._in_ch = input_tensor.shape[1]
    act_scale = np.ones(self._in_ch, dtype=np.float32)
    act_scale[: self._in_ch // 2] = 50.0
    self._tensor_name_to_qsv = {
        self._input_tensor_name: {'act_scale': act_scale}
    }

  def _make_op_info(
      self,
      *,
      op: qtyping.OperatorT | None = None,
      subgraph_op_index: int | None = None,
      compute_precision: qtyping.ComputePrecision = _ComputePrecision.INTEGER,
      explicit_dequantize: bool = False,
      activation_tensor_config: qtyping.TensorQuantizationConfig | None = None,
      min_weight_elements: int = 0,
  ) -> qtyping.OpInfo:
    return qtyping.OpInfo(
        op=op if op is not None else self._fc_op,
        op_name=_TFLOpName.FULLY_CONNECTED,
        subgraph_op_index=(
            subgraph_op_index
            if subgraph_op_index is not None
            else self._FC_SUBGRAPH_OP_INDEX
        ),
        op_quant_config=qtyping.OpQuantizationConfig(
            activation_tensor_config=activation_tensor_config,
            weight_tensor_config=_TensorQuantConfig(
                num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
            ),
            compute_precision=compute_precision,
            explicit_dequantize=explicit_dequantize,
            min_weight_elements=min_weight_elements,
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='drq_int4',
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          expected_weight_transform=[
              qtyping.QuantTransformation.QUANTIZE_TENSOR
          ],
      ),
      dict(
          testcase_name='woq_int4',
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
          expected_weight_transform=[
              qtyping.QuantTransformation.ADD_DEQUANTIZE
          ],
      ),
  )
  def test_materialize_fully_connected_modes(
      self,
      compute_precision: qtyping.ComputePrecision,
      explicit_dequantize: bool,
      expected_weight_transform: list[qtyping.QuantTransformation],
  ):
    op_info = self._make_op_info(
        compute_precision=compute_precision,
        explicit_dequantize=explicit_dequantize,
    )
    params = awq.materialize_fully_connected(
        op_info,
        self._graph_info,
        tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    self.assertLen(params, 4)
    fc_input, weight, bias, output = params

    self.assertIsNotNone(fc_input.consumers)
    self.assertEqual(
        fc_input.consumers[0].transformations,
        [qtyping.QuantTransformation.INSERT_MULTIPLY],
    )
    inp_params = fc_input.consumers[0].parameters
    self.assertIsInstance(inp_params, qtyping.UniformQuantParams)
    self.assertIsNotNone(inp_params.custom_algorithm_param)
    self.assertEqual(
        inp_params.custom_algorithm_param['multiplier'].shape, (self._in_ch,)
    )
    self.assertIsNotNone(weight.consumers)
    self.assertEqual(
        weight.consumers[0].transformations, expected_weight_transform
    )
    self.assertIsNotNone(bias.consumers)
    self.assertEqual(
        bias.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertIsNotNone(output.producer)
    self.assertEqual(
        output.producer.transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )

  def test_materialize_without_bias_returns_three_params(self):
    input_idx, weight_idx, *_ = self._fc_op.inputs
    (output_idx,) = self._fc_op.outputs
    fc_op_no_bias = qtyping.OperatorT()
    fc_op_no_bias.opcodeIndex = self._fc_op.opcodeIndex
    fc_op_no_bias.inputs = [input_idx, weight_idx, -1]
    fc_op_no_bias.outputs = list(self._fc_op.outputs)
    fc_op_no_bias.builtinOptions = self._fc_op.builtinOptions
    params = awq.materialize_fully_connected(
        self._make_op_info(op=fc_op_no_bias),
        self._graph_info,
        tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    self.assertLen(params, 3)
    expected_names = [
        tfl_flatbuffer_utils.get_tensor_name(self._subgraph.tensors[tensor_idx])
        for tensor_idx in (input_idx, weight_idx, output_idx)
    ]
    self.assertEqual([p.tensor_name for p in params], expected_names)

  def test_materialize_uses_distinct_no_quant_params_per_tensor(self):
    params = awq.materialize_fully_connected(
        self._make_op_info(min_weight_elements=self._num_weight_elements + 1),
        self._graph_info,
        tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    fc_input, weight, bias, output = params
    self.assertIsNotNone(fc_input.consumers)
    self.assertIsNotNone(weight.consumers)
    self.assertIsNotNone(bias.consumers)
    self.assertIsNotNone(output.producer)
    # Simulate ParamsGenerator mutating a shared constant weight's
    # transformations list in place for buffer/tensor duplication.
    weight.consumers[0].transformations.insert(
        0, qtyping.QuantTransformation.DUPLICATE_BUFFER
    )
    self.assertEqual(
        fc_input.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertEqual(
        bias.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertEqual(
        output.producer.transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )

  def test_materialize_reuses_cached_weight_quant_params(self):
    cache = common_utils.TensorQuantParamsCache()
    op_info = self._make_op_info()
    first = awq.materialize_fully_connected(
        op_info,
        self._graph_info,
        tensor_quant_params_cache=cache,
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    with mock.patch.object(
        awq, 'get_tensor_quant_params', autospec=True
    ) as mock_get_params:
      second = awq.materialize_fully_connected(
          op_info,
          self._graph_info,
          tensor_quant_params_cache=cache,
          tensor_name_to_qsv=self._tensor_name_to_qsv,
      )
    mock_get_params.assert_not_called()
    _, first_weight, _, _ = first
    _, second_weight, _, _ = second
    self.assertIsNotNone(first_weight.consumers)
    self.assertIsNotNone(second_weight.consumers)
    self.assertIs(
        first_weight.consumers[0].parameters,
        second_weight.consumers[0].parameters,
    )

  def test_materialize_cache_key_isolated_from_other_algorithms(self):
    cache = common_utils.TensorQuantParamsCache()
    op_info = self._make_op_info()
    weight_config = op_info.op_quant_config.weight_tensor_config
    self.assertIsNotNone(weight_config)
    # Pre-populate the shared cache as MIN_MAX_UNIFORM_QUANT would for a tied
    # EMBEDDING_LOOKUP + lm_head buffer.
    non_awq_params = qtyping.UniformQuantParams(
        num_bits=4,
        quantized_dimension=0,
        scale=np.ones((1, 1), dtype=np.float32),
        zero_point=np.zeros((1, 1), dtype=np.int32),
    )
    cache.insert(self._weight_tensor.buffer, weight_config, non_awq_params)

    params = awq.materialize_fully_connected(
        op_info,
        self._graph_info,
        tensor_quant_params_cache=cache,
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    fc_input, weight, _, _ = params
    self.assertIsNotNone(fc_input.consumers)
    self.assertIsNotNone(weight.consumers)
    self.assertEqual(
        fc_input.consumers[0].transformations,
        [qtyping.QuantTransformation.INSERT_MULTIPLY],
    )
    self.assertIsNot(weight.consumers[0].parameters, non_awq_params)
    # Non-AWQ cache entry must remain untouched for other algorithms.
    self.assertIs(
        cache.lookup(self._weight_tensor.buffer, weight_config),
        non_awq_params,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='non_fc_op',
          op_name=_TFLOpName.CONV_2D,
          op_cfg=qtyping.OpQuantizationConfig(
              weight_tensor_config=_TensorQuantConfig(num_bits=4),
              compute_precision=_ComputePrecision.INTEGER,
          ),
          error_regex='FULLY_CONNECTED only',
      ),
      dict(
          testcase_name='missing_weight_config',
          op_name=_TFLOpName.FULLY_CONNECTED,
          op_cfg=qtyping.OpQuantizationConfig(
              compute_precision=_ComputePrecision.INTEGER,
          ),
          error_regex='Weight tensor quantization config is not provided',
      ),
      dict(
          testcase_name='srq',
          op_name=_TFLOpName.FULLY_CONNECTED,
          op_cfg=qtyping.OpQuantizationConfig(
              activation_tensor_config=_TensorQuantConfig(
                  num_bits=8, symmetric=False
              ),
              weight_tensor_config=_TensorQuantConfig(
                  num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
              ),
              compute_precision=_ComputePrecision.INTEGER,
          ),
          error_regex='Static Range Quantization',
      ),
  )
  def test_materialize_rejects_invalid_op_info(
      self,
      op_name: _TFLOpName,
      op_cfg: qtyping.OpQuantizationConfig,
      error_regex: str,
  ):
    op_info = qtyping.OpInfo(
        op=self._fc_op,
        op_name=op_name,
        subgraph_op_index=self._FC_SUBGRAPH_OP_INDEX,
        op_quant_config=op_cfg,
    )
    with self.assertRaisesRegex(ValueError, error_regex):
      awq.materialize_fully_connected(
          op_info,
          self._graph_info,
          tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
          tensor_name_to_qsv=self._tensor_name_to_qsv,
      )

  def test_materialize_non_constant_weight_raises(self):
    t_in = qtyping.TensorT()
    t_in.name = b'fc_in'
    t_in.buffer = 0
    t_w = qtyping.TensorT()
    t_w.name = b'dynamic_weight'
    t_w.buffer = 0
    t_out = qtyping.TensorT()
    t_out.name = b'fc_out'
    t_out.buffer = 0
    op = qtyping.OperatorT()
    op.inputs = [0, 1]
    op.outputs = [2]
    graph_info = qtyping.GraphInfo(
        subgraph_tensors=[t_in, t_w, t_out],
        buffers=[qtyping.BufferT()],
    )
    with self.assertRaisesRegex(
        ValueError, "constant weight tensors.*'dynamic_weight'"
    ):
      awq.materialize_fully_connected(
          self._make_op_info(op=op, subgraph_op_index=0),
          graph_info,
          tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
          tensor_name_to_qsv={
              'fc_in': {'min': np.array([-1.0]), 'max': np.array([1.0])}
          },
      )

  def test_materialize_skips_already_quantized_weight(self):
    self._weight_tensor.quantization = qtyping.QuantizationParametersT()
    self._weight_tensor.quantization.scale = [0.1]
    self._weight_tensor.quantization.zeroPoint = [0]
    params = awq.materialize_fully_connected(
        self._make_op_info(),
        self._graph_info,
        tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    self.assertLen(params, 4)
    fc_input, weight, bias, output = params
    self.assertIsNotNone(fc_input.consumers)
    self.assertEqual(
        fc_input.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertIsNotNone(weight.consumers)
    self.assertEqual(
        weight.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertIsNotNone(bias.consumers)
    self.assertEqual(
        bias.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertIsNotNone(output.producer)
    self.assertEqual(
        output.producer.transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )

  def test_materialize_skips_weight_below_min_weight_elements(self):
    params = awq.materialize_fully_connected(
        self._make_op_info(min_weight_elements=self._num_weight_elements + 1),
        self._graph_info,
        tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
        tensor_name_to_qsv=self._tensor_name_to_qsv,
    )
    self.assertLen(params, 4)
    fc_input, weight, _, _ = params
    self.assertIsNotNone(fc_input.consumers)
    self.assertEqual(
        fc_input.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertIsNotNone(weight.consumers)
    self.assertEqual(
        weight.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )

  @parameterized.named_parameters(
      dict(testcase_name='missing_qsv', use_uniform_act_scale=False),
      dict(testcase_name='uniform_act_scale', use_uniform_act_scale=True),
  )
  def test_materialize_skips_insert_multiply_when_scales_are_unit(
      self, use_uniform_act_scale: bool
  ):
    qsv = None
    if use_uniform_act_scale:
      qsv = {
          self._input_tensor_name: {
              'act_scale': np.ones(self._in_ch, dtype=np.float32)
          }
      }
    params = awq.materialize_fully_connected(
        self._make_op_info(),
        self._graph_info,
        tensor_quant_params_cache=common_utils.TensorQuantParamsCache(),
        tensor_name_to_qsv=qsv,
    )
    self.assertLen(params, 4)
    fc_input, weight, _, _ = params
    self.assertIsNotNone(fc_input.consumers)
    self.assertEqual(
        fc_input.consumers[0].transformations,
        [qtyping.QuantTransformation.NO_QUANTIZE],
    )
    self.assertIsNotNone(weight.consumers)
    self.assertEqual(
        weight.consumers[0].transformations,
        [qtyping.QuantTransformation.QUANTIZE_TENSOR],
    )


class AwqConfigCheckTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='drq_exact_mse',
          compute_precision=_ComputePrecision.INTEGER,
          explicit_dequantize=False,
          algorithm_params={'fast_mode': False},
      ),
      dict(
          testcase_name='woq_default_fast_mode',
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
          algorithm_params=None,
      ),
  )
  def test_check_op_quantization_config_accepts_valid_config(
      self,
      compute_precision: qtyping.ComputePrecision,
      explicit_dequantize: bool,
      algorithm_params: dict[str, Any] | None,
  ):
    policy_entry = qtyping.OpQuantizationConfig(
        weight_tensor_config=_TensorQuantConfig(
            num_bits=4, granularity=qtyping.QuantGranularity.CHANNELWISE
        ),
        compute_precision=compute_precision,
        explicit_dequantize=explicit_dequantize,
    )
    weight_kwargs: dict[str, Any] = {
        'num_bits': 4,
        'granularity': qtyping.QuantGranularity.CHANNELWISE,
    }
    if algorithm_params is not None:
      weight_kwargs['algorithm_params'] = algorithm_params
    op_cfg = qtyping.OpQuantizationConfig(
        weight_tensor_config=_TensorQuantConfig(**weight_kwargs),
        compute_precision=compute_precision,
        explicit_dequantize=explicit_dequantize,
    )
    policy: qtyping.ConfigCheckPolicyDict = collections.OrderedDict(
        {_TFLOpName.FULLY_CONNECTED: [policy_entry]}
    )
    awq.check_op_quantization_config(
        _TFLOpName.FULLY_CONNECTED, op_cfg, policy
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='rejects_non_fc_op',
          op_name=_TFLOpName.CONV_2D,
          error_regex='FULLY_CONNECTED only',
      ),
      dict(
          testcase_name='rejects_missing_weight_config',
          include_weight=False,
          error_regex='Weight tensor quantization config is not provided',
      ),
      dict(
          testcase_name='rejects_srq',
          include_activation=True,
          error_regex='Static Range Quantization',
      ),
      dict(
          testcase_name='rejects_float_without_explicit_dequantize',
          compute_precision=_ComputePrecision.FLOAT,
          error_regex='Unsupported AWQ op_quant_config',
      ),
      dict(
          testcase_name='rejects_integer_with_explicit_dequantize',
          explicit_dequantize=True,
          error_regex='Unsupported AWQ op_quant_config',
      ),
      dict(
          testcase_name='rejects_asymmetric_weights',
          weight_symmetric=False,
          compute_precision=_ComputePrecision.FLOAT,
          explicit_dequantize=True,
          error_regex='symmetric weight quantization',
      ),
      dict(
          testcase_name='rejects_non_bool_fast_mode',
          algorithm_params={'fast_mode': 'true'},
          error_regex='must be a bool',
      ),
      dict(
          testcase_name='rejects_config_not_in_policy',
          error_regex='Unsupported op',
      ),
  )
  def test_check_op_quantization_config_rejects_invalid_config(
      self,
      *,
      error_regex: str,
      op_name: _TFLOpName = _TFLOpName.FULLY_CONNECTED,
      include_weight: bool = True,
      include_activation: bool = False,
      weight_symmetric: bool = True,
      compute_precision: qtyping.ComputePrecision = _ComputePrecision.INTEGER,
      explicit_dequantize: bool = False,
      algorithm_params: dict[str, Any] | None = None,
  ):
    op_cfg_kwargs: dict[str, Any] = {
        'compute_precision': compute_precision,
    }
    if explicit_dequantize:
      op_cfg_kwargs['explicit_dequantize'] = True
    if include_activation:
      op_cfg_kwargs['activation_tensor_config'] = _TensorQuantConfig(
          num_bits=8, symmetric=False
      )
    if include_weight:
      weight_kwargs: dict[str, Any] = {
          'num_bits': 4 if weight_symmetric else 8,
          'symmetric': weight_symmetric,
          'granularity': qtyping.QuantGranularity.CHANNELWISE,
      }
      if algorithm_params is not None:
        weight_kwargs['algorithm_params'] = algorithm_params
      op_cfg_kwargs['weight_tensor_config'] = _TensorQuantConfig(
          **weight_kwargs
      )
    op_cfg = qtyping.OpQuantizationConfig(**op_cfg_kwargs)
    with self.assertRaisesRegex(ValueError, error_regex):
      awq.check_op_quantization_config(
          op_name, op_cfg, collections.OrderedDict()
      )


if __name__ == '__main__':
  absltest.main()
