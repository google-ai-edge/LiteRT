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

"""Implements AWQ (Activation-aware Weight Quantization).

AWQ protects salient weight channels using calibration activation statistics
without backpropagation or matrix inversion. For each FULLY_CONNECTED op:

1. `calibrate` collects per-input-channel mean activation magnitudes
   (`act_scale = E[|X|]`) in O(d) memory by default (`fast_mode=True`). When
   `algorithm_params={'fast_mode': False}` is set on the weight config, it also
   collects the streamed input Gram matrix (`gram = X^T X / N`).
2. `materialize_fully_connected` performs a 1D grid search over
   `s(alpha) = s_x^alpha` (`alpha in [0, 1]`, normalized by
   `sqrt(max(s) * min(s))`) to minimize the O(d) diagonal proxy
   `sum_j s_{x,j}^2 ||dW_j||^2` by default (or exact layer-output MSE
   `Tr(dW @ C @ dW^T)` when `fast_mode=False`), quantizes the scaled weights
   `W' = W * s`, and inserts an elementwise MUL op (`x' = x * (1 / s)`) on the
   activation input via `QuantTransformation.INSERT_MULTIPLY` when scales differ
   from unity.

Scope: FULLY_CONNECTED only, supporting Weight-Only (WOQ) and Dynamic Range
(DRQ) symmetric weight quantization.
"""

from collections.abc import Mapping, MutableMapping, Sequence
import dataclasses
from typing import Any

from absl import logging
import numpy as np

from litert_quantizer import qtyping
from litert_quantizer.algorithms.uniform_quantize import common_quantize
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize
from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor
from litert_quantizer.algorithms.utils import common_utils
from litert_quantizer.utils import tfl_flatbuffer_utils


ALGORITHM_KEY = "AWQ"
_TFLOpName = qtyping.TFLOperationName
_QuantTransformation = qtyping.QuantTransformation

_EPS = 1e-12
_SCALE_CLAMP = (1e-4, 1e4)
_DEFAULT_N_GRID = 20
_FAST_MODE_KEY = "fast_mode"


def _is_fast_mode(
    weight_config: qtyping.TensorQuantizationConfig | None,
) -> bool:
  """Parses and validates the optional `fast_mode` AWQ algorithm parameter.

  Args:
    weight_config: The weight tensor quantization config, or None.

  Returns:
    False if `algorithm_params['fast_mode']` is False; True otherwise.

  Raises:
    ValueError: If `fast_mode` is present and is not a bool.
  """
  if weight_config is None or not weight_config.algorithm_params:
    return True
  fast_mode = weight_config.algorithm_params.get(_FAST_MODE_KEY, True)
  if not isinstance(fast_mode, bool):
    raise ValueError(
        f"AWQ algorithm parameter '{_FAST_MODE_KEY}' must be a bool, got"
        f" {type(fast_mode).__name__}: {fast_mode!r}."
    )
  return fast_mode


def _floor_positive(values: np.ndarray) -> np.ndarray:
  """Clamps non-positive activation scales away from zero."""
  arr = np.asarray(values, dtype=np.float64)
  return np.maximum(arr, float(np.max(arr)) * 1e-8 + _EPS)


def _quantize_scaled_weight(
    op_info: qtyping.OpInfo,
    tensor_quant_config: qtyping.TensorQuantizationConfig,
    w_scaled: np.ndarray,
    multiplier: np.ndarray,
) -> qtyping.UniformQuantParams:
  """Quantizes an AWQ-scaled weight matrix via standard min-max quantization.

  Args:
    op_info: Target op info.
    tensor_quant_config: Weight tensor quantization configuration.
    w_scaled: Scaled 2-D weight matrix (`W * s`).
    multiplier: Inverse channel scales (`1 / s`) attached as custom param.

  Returns:
    `UniformQuantParams` with quantized weights and `custom_algorithm_param`.

  Raises:
    ValueError: If blockwise granularity does not divide the reduction dim.
  """
  w_f32 = w_scaled.astype(np.float32, copy=False)
  effective_op_info = op_info
  if op_info.op_quant_config.weight_tensor_config != tensor_quant_config:
    effective_op_info = dataclasses.replace(
        op_info,
        op_quant_config=dataclasses.replace(
            op_info.op_quant_config,
            weight_tensor_config=tensor_quant_config,
        ),
    )
  quant_params = naive_min_max_quantize.get_tensor_quant_params(
      effective_op_info, tensor_quant_config, w_f32
  )
  return dataclasses.replace(
      quant_params, custom_algorithm_param={"multiplier": multiplier}
  )


def _eval_reconstruction_loss(
    w: np.ndarray,
    scales: np.ndarray,
    op_info: qtyping.OpInfo,
    tensor_quant_config: qtyping.TensorQuantizationConfig,
    act_scale: np.ndarray,
    gram: np.ndarray | None,
) -> float:
  """Evaluates AWQ output reconstruction loss for candidate scales `scales`."""
  multiplier = (1.0 / scales).astype(np.float32)
  quant_params = _quantize_scaled_weight(
      op_info, tensor_quant_config, w * scales, multiplier
  )
  assert quant_params.quantized_data is not None
  w_hat = uniform_quantize_tensor.uniform_dequantize(
      quant_params.quantized_data, quant_params
  ).astype(np.float64)
  w_hat *= multiplier.astype(np.float64)
  delta_w = np.subtract(w, w_hat, out=w_hat)
  if gram is not None:
    # Exact mean layer-output MSE: ||(W - W_hat) X||_F^2 / N = Tr(dW C dW^T).
    return float(np.sum((delta_w @ gram) * delta_w))
  # Fast O(d) diagonal proxy: sum_j s_{x,j}^2 * ||dW_{:, j}||_2^2.
  delta_w *= act_scale
  np.square(delta_w, out=delta_w)
  return float(np.sum(delta_w))


def _compute_awq_scales(
    w: np.ndarray,
    op_info: qtyping.OpInfo,
    tensor_quant_config: qtyping.TensorQuantizationConfig,
    act_scale: np.ndarray,
    gram: np.ndarray | None,
) -> np.ndarray:
  """Runs 1D grid search over alpha in [0, 1] for AWQ per-channel scales.

  Args:
    w: 2-D float64 weight matrix of shape (out_ch, in_ch).
    op_info: Target op info.
    tensor_quant_config: Weight tensor quantization configuration.
    act_scale: Per-input-channel mean absolute activation E[|X|] of shape
      (in_ch,).
    gram: Input Gram matrix C = X^T X / N of shape (in_ch, in_ch) for exact
      layer-output MSE evaluation, or None to use the O(d) diagonal proxy.

  Returns:
    Optimal per-input-channel scale vector `s` of shape (in_ch,).
  """
  in_ch = w.shape[1]
  act_scale_f64 = np.asarray(act_scale, dtype=np.float64)
  if in_ch == 0 or not np.all(np.isfinite(act_scale_f64)):
    return np.ones(in_ch, dtype=np.float64)
  s_max = float(np.max(act_scale_f64))
  if s_max <= 0.0:
    return np.ones(in_ch, dtype=np.float64)
  active_mask = act_scale_f64 > 0.0
  # Rescaling s_x by s_max preserves both s_x^alpha / sqrt(max * min) and the
  # argmin of sum_j (s_{x,j} * ||dW_j||)^2 while avoiding float64 overflow or
  # underflow on extreme activation magnitudes.
  normalized_act_scale = act_scale_f64 / s_max
  if np.all(normalized_act_scale[active_mask] == 1.0):
    return np.ones(in_ch, dtype=np.float64)
  s_x = _floor_positive(normalized_act_scale)
  loss_act_scale = np.where(active_mask, normalized_act_scale, 0.0)
  gram_f64 = np.asarray(gram, dtype=np.float64) if gram is not None else None

  # Evaluate unscaled identity (alpha = 0) first so AWQ never regresses on the
  # calibration objective relative to standard uniform quantization.
  best_scales = np.ones(in_ch, dtype=np.float64)
  best_loss = _eval_reconstruction_loss(
      w, best_scales, op_info, tensor_quant_config, loss_act_scale, gram_f64
  )

  # Grid search alpha in (0, 1] using Lin et al. geometric range normalization:
  # s = s_x^alpha / sqrt(max(s_x^alpha) * min(s_x^alpha)). Restrict bounds to
  # active channels and keep dead calibration channels unscaled (1.0) so they
  # do not receive large 1/s multipliers that blow up DRQ dynamic scaling if
  # activated at inference time.
  for ratio in np.linspace(0.0, 1.0, _DEFAULT_N_GRID)[1:]:
    scales = np.power(s_x, float(ratio))
    ref_scales = scales[active_mask]
    norm_factor = np.sqrt(float(np.max(ref_scales))) * np.sqrt(
        float(np.min(ref_scales))
    )
    scales = scales / norm_factor
    scales = np.clip(scales, *_SCALE_CLAMP)
    scales = np.where(active_mask, scales, 1.0)
    loss = _eval_reconstruction_loss(
        w, scales, op_info, tensor_quant_config, loss_act_scale, gram_f64
    )
    if loss < best_loss:
      best_loss = loss
      best_scales = scales

  return best_scales


def _extract_awq_stats(
    tensor_qsv: Mapping[str, Any] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Extracts `(act_scale, gram)` from a tensor QSV dictionary."""
  if not tensor_qsv:
    return None, None
  source = tensor_qsv
  if source.get("act_scale") is None and isinstance(
      source.get("activation_tensor_qsv"), Mapping
  ):
    source = source["activation_tensor_qsv"]
  return source.get("act_scale"), source.get("gram")


def calibrate(
    tfl_op: qtyping.OperatorT,
    graph_info: qtyping.GraphInfo,
    tensor_content_map: MutableMapping[str, np.ndarray],
    inputs_to_ignore: Sequence[int] | None = None,
    outputs_to_ignore: Sequence[int] | None = None,
    valid_range: tuple[float, float] = (
        naive_min_max_quantize.DEFAULT_VALID_RANGE
    ),
    op_quant_config: qtyping.OpQuantizationConfig | None = None,
    **_kwargs: Any,
) -> dict[str, qtyping.QSV]:
  """Collects min/max and AWQ input activation statistics (`act_scale`, `gram`).

  Collects `act_scale = E[|X|]` and its valid-row count `awq_num_samples` on
  the op's activation input tensor (`inputs[0]`) and, when `fast_mode=False` is
  configured on `op_quant_config`, also collects the streamed input Gram matrix
  `gram = X^T X / N`.

  Args:
    tfl_op: The TFLite operation.
    graph_info: Graph information needed to perform quantization for the op.
    tensor_content_map: A map of tensor name to tensor content.
    inputs_to_ignore: Input tensor indices to ignore.
    outputs_to_ignore: Output tensor indices to ignore.
    valid_range: Valid float range for min/max collection.
    op_quant_config: Optional op quantization config used to check `fast_mode`.
    **_kwargs: Unused keyword arguments for `CalibrationFunc` protocol
      compatibility.

  Returns:
    A dictionary mapping tensor names to the collected QSVs.

  Raises:
    ValueError: If `fast_mode` in `algorithm_params` is not a bool.
  """
  weight_config = (
      op_quant_config.weight_tensor_config
      if op_quant_config is not None
      else None
  )
  fast_mode = _is_fast_mode(weight_config)
  op_qsvs: dict[str, qtyping.QSV] = {}
  min_val, max_val = valid_range
  input_tensor_idx = (
      tfl_op.inputs[0]
      if tfl_op.inputs is not None and len(tfl_op.inputs) > 0
      else -1
  )

  tensor_ids = common_quantize.get_tensor_indices_requiring_calibration(
      tfl_op, graph_info, inputs_to_ignore, outputs_to_ignore
  )
  for tensor_idx in tensor_ids:
    result = common_quantize.collect_activation_tensor_statistics(
        tensor_idx,
        graph_info,
        tensor_content_map,
        valid_float_range_min=min_val,
        valid_float_range_max=max_val,
    )
    if result is None:
      continue

    tensor_name, tensor_content, base_qsvs = result
    tensor_qsvs: qtyping.QSV = dict(base_qsvs)
    # Drop batch-size `num_samples` from base_qsvs; AWQ tracks its flattened
    # valid-row count under `awq_num_samples` so hybrid recipes sharing a
    # tensor with GPTQ/OSCAR do not collide on sample-count units.
    tensor_qsvs.pop("num_samples", None)
    if (
        tensor_idx == input_tensor_idx
        and tensor_content.ndim >= 1
        and tensor_content.size > 0
    ):
      # Flatten leading batch/sequence axes onto rows so channel statistics
      # weight every token uniformly across variable-length batches.
      x = np.asarray(tensor_content, dtype=np.float64).reshape(
          (-1, tensor_content.shape[-1])
      )
      valid_rows = np.all(
          np.isfinite(x) & (x > min_val) & (x < max_val), axis=1
      )
      x = x[valid_rows]
      num_rows = x.shape[0]
      if num_rows > 0:
        float32_max = float(np.finfo(np.float32).max)
        act_scale = np.mean(np.abs(x), axis=0)
        if (
            np.all(np.isfinite(act_scale))
            and float(np.max(act_scale)) <= float32_max
        ):
          tensor_qsvs["awq_num_samples"] = np.array(num_rows)
          tensor_qsvs["act_scale"] = act_scale.astype(np.float32)
          if not fast_mode:
            gram = (x.T @ x) / num_rows
            if (
                np.all(np.isfinite(gram))
                and float(np.max(np.abs(gram))) <= float32_max
            ):
              tensor_qsvs["gram"] = gram.astype(np.float32)
            else:
              tensor_qsvs["gram"] = None
              logging.warning(
                  "AWQ: input Gram matrix for tensor '%s' overflowed float32;"
                  " invalidating Gram matrix so AWQ falls back to diagonal"
                  " proxy.",
                  tensor_name,
              )
    op_qsvs[tensor_name] = tensor_qsvs

  return op_qsvs


def get_tensor_quant_params(
    op_info: qtyping.OpInfo,
    tensor_quant_config: qtyping.TensorQuantizationConfig,
    tensor_content: np.ndarray | None = None,
    tensor_qsv: Mapping[str, Any] | None = None,
) -> qtyping.UniformQuantParams:
  """Returns AWQ quantization parameters for a tensor.

  For `FULLY_CONNECTED` weight tensors, searches per-channel scales `s` via
  1D grid search over `alpha in [0, 1]`, quantizes `W * s` using standard
  uniform min-max bounds, and attaches `custom_algorithm_param={'multiplier':
  1 / s}` for online activation compensation. Non-weight tensors fall back to
  `naive_min_max_quantize`.

  Args:
    op_info: Aggregated information about the op (e.g., quantization config).
    tensor_quant_config: The quantization config for the tensor.
    tensor_content: The content of the tensor, or None for non-weight tensors.
    tensor_qsv: Optional QSV dict containing `act_scale` (and `gram` for opt-in
      `fast_mode=False` exact output-MSE mode) directly or under
      `activation_tensor_qsv`. If absent, degrades gracefully to unit scales
      with a warning.

  Returns:
    `UniformQuantParams` with quantized weights and `custom_algorithm_param`
    containing `'multiplier'`.

  Raises:
    ValueError: If `op_info.op_name` is not `FULLY_CONNECTED`, if weights are
      not 2-D, if asymmetric or non-INT weight quantization is requested, if
      `fast_mode` is not a bool, or if QSV shapes do not match the weight
      input channels.
  """
  if tensor_content is None:
    return naive_min_max_quantize.get_tensor_quant_params(
        op_info,
        tensor_quant_config,
        tensor_content,
        dict(tensor_qsv) if tensor_qsv is not None else None,
    )

  if op_info.op_name != _TFLOpName.FULLY_CONNECTED:
    raise ValueError(
        f"AWQ supports FULLY_CONNECTED only, got: {op_info.op_name}"
    )
  if not tensor_quant_config.symmetric:
    raise ValueError(
        "AWQ supports symmetric weight quantization only, got asymmetric"
        f" config for op {op_info.op_name}."
    )
  if tensor_quant_config.dtype != qtyping.TensorDataType.INT:
    raise ValueError(
        "AWQ supports signed integer (INT) weight quantization only, got"
        f" {tensor_quant_config.dtype} for op {op_info.op_name}."
    )

  w = np.asarray(tensor_content, dtype=np.float64)
  if w.ndim != 2:
    raise ValueError(
        f"AWQ expects 2-D weights for {op_info.op_name}, got shape {w.shape}."
    )
  _, in_ch = w.shape
  fast_mode = _is_fast_mode(tensor_quant_config)
  act_scale, gram = _extract_awq_stats(tensor_qsv)

  if act_scale is None:
    logging.warning(
        "AWQ: no activation statistics (act_scale) found for op %s"
        " (index %d); falling back to unscaled uniform quantization.",
        op_info.op_name,
        op_info.subgraph_op_index,
    )
    scales = np.ones(in_ch, dtype=np.float64)
  else:
    act_scale_arr = np.asarray(act_scale, dtype=np.float64).ravel()
    if act_scale_arr.size != in_ch:
      raise ValueError(
          f"AWQ: activation act_scale has {act_scale_arr.size} channels but"
          f" {op_info.op_name} weights of shape {w.shape} expect {in_ch}."
      )

    gram_arr: np.ndarray | None = None
    if not fast_mode:
      if gram is None:
        logging.warning(
            "AWQ: no input Gram matrix found for op %s (index %d); falling"
            " back to fast_mode diagonal proxy.",
            op_info.op_name,
            op_info.subgraph_op_index,
        )
      else:
        gram_arr = np.asarray(gram, dtype=np.float64)
        if gram_arr.shape != (in_ch, in_ch):
          raise ValueError(
              f"AWQ: input Gram matrix has shape {gram_arr.shape} but"
              f" {op_info.op_name} weights of shape {w.shape} expect"
              f" ({in_ch}, {in_ch})."
          )
        if not np.all(np.isfinite(gram_arr)):
          logging.warning(
              "AWQ: input Gram matrix for op %s (index %d) contains non-finite"
              " values; falling back to fast_mode diagonal proxy.",
              op_info.op_name,
              op_info.subgraph_op_index,
          )
          gram_arr = None

    scales = _compute_awq_scales(
        w, op_info, tensor_quant_config, act_scale_arr, gram_arr
    )

  multiplier = (1.0 / scales).astype(np.float32)
  return _quantize_scaled_weight(
      op_info, tensor_quant_config, w * scales, multiplier
  )


def _get_weight_transformations(
    op_quant_config: qtyping.OpQuantizationConfig,
) -> list[qtyping.QuantTransformation]:
  """Resolves weight transformations for AWQ (WOQ vs. DRQ).

  Args:
    op_quant_config: Op quantization configuration.

  Returns:
    Weight transformation list (`ADD_DEQUANTIZE` for WOQ or `QUANTIZE_TENSOR`
    for DRQ).

  Raises:
    ValueError: If SRQ (`activation_tensor_config`) or an unsupported
      `compute_precision` / `explicit_dequantize` combination is requested.
  """
  if op_quant_config.activation_tensor_config is not None:
    raise ValueError(
        "AWQ currently supports Weight-Only (WOQ) and Dynamic Range (DRQ)"
        " modes only; Static Range Quantization (activation_tensor_config)"
        " is not yet supported."
    )
  if (
      op_quant_config.compute_precision == qtyping.ComputePrecision.FLOAT
      and op_quant_config.explicit_dequantize
  ):
    return [_QuantTransformation.ADD_DEQUANTIZE]
  if (
      op_quant_config.compute_precision == qtyping.ComputePrecision.INTEGER
      and not op_quant_config.explicit_dequantize
  ):
    return [_QuantTransformation.QUANTIZE_TENSOR]
  raise ValueError(
      "Unsupported AWQ op_quant_config: expected DRQ"
      " (compute_precision=INTEGER, explicit_dequantize=False) or WOQ"
      " (compute_precision=FLOAT, explicit_dequantize=True), got"
      f" compute_precision={op_quant_config.compute_precision},"
      f" explicit_dequantize={op_quant_config.explicit_dequantize}."
  )


def check_op_quantization_config(
    op_name: _TFLOpName,
    op_quant_config: qtyping.OpQuantizationConfig,
    config_check_policy: qtyping.ConfigCheckPolicyDict,
) -> None:
  """Validates an op quantization config for AWQ.

  Runs standard uniform quantization policy checks and additionally enforces
  AWQ's requirements (WOQ/DRQ only, symmetric integer weights, and boolean
  `fast_mode` if provided) at recipe-construction time.

  Args:
    op_name: Target TFLite operation name.
    op_quant_config: Op quantization config to validate.
    config_check_policy: Policy dict governing supported op configurations.

  Raises:
    ValueError: If `op_quant_config` violates the policy or AWQ constraints.
  """
  if op_name != _TFLOpName.FULLY_CONNECTED:
    raise ValueError(f"AWQ supports FULLY_CONNECTED only, got: {op_name}")
  _get_weight_transformations(op_quant_config)
  weight_config = op_quant_config.weight_tensor_config
  if weight_config is None:
    raise ValueError(
        "Weight tensor quantization config is not provided for AWQ"
        " quantization."
    )
  if not weight_config.symmetric:
    raise ValueError(
        "AWQ supports symmetric weight quantization only, got asymmetric"
        f" config for op {op_name}."
    )
  _is_fast_mode(weight_config)
  common_quantize.check_op_quantization_config(
      op_name, op_quant_config, config_check_policy
  )


def _get_or_compute_weight_quant_params(
    op_info: qtyping.OpInfo,
    weight_config: qtyping.TensorQuantizationConfig,
    weight_tensor: qtyping.TensorT,
    graph_info: qtyping.GraphInfo,
    tensor_quant_params_cache: common_utils.TensorQuantParamsCache,
    input_qsv: Mapping[str, Any] | None,
) -> qtyping.UniformQuantParams:
  """Gets cached or computes AWQ weight quantization parameters.

  Args:
    op_info: Aggregated op information.
    weight_config: Validated weight tensor quantization config.
    weight_tensor: Target `FULLY_CONNECTED` weight tensor.
    graph_info: Graph tensors and buffers.
    tensor_quant_params_cache: Cache of previously computed quant params.
    input_qsv: Optional calibration QSV for the op's activation input tensor.

  Returns:
    AWQ `UniformQuantParams` for `weight_tensor`.

  Raises:
    ValueError: If `weight_tensor` has no constant buffer data.
  """
  # Namespace the cache key by algorithm so shared constant weight buffers
  # (e.g., tied EMBEDDING_LOOKUP + lm_head weights) never collide with non-AWQ
  # quantization parameters in the shared TensorQuantParamsCache.
  cache_config = dataclasses.replace(
      weight_config,
      algorithm_params={
          **weight_config.algorithm_params,
          "_algorithm": ALGORITHM_KEY,
      },
  )
  if quant_params := tensor_quant_params_cache.lookup(
      weight_tensor.buffer, cache_config
  ):
    assert isinstance(quant_params, qtyping.UniformQuantParams)
    return quant_params
  tensor_data = tfl_flatbuffer_utils.get_tensor_data(
      weight_tensor, graph_info.buffers
  )
  if tensor_data is None:
    weight_name = tfl_flatbuffer_utils.get_tensor_name(weight_tensor)
    raise ValueError(
        f"AWQ requires constant weight tensors, but '{weight_name}' has no"
        " constant buffer data."
    )
  quant_params = get_tensor_quant_params(
      op_info,
      weight_config,
      tensor_data,
      tensor_qsv=input_qsv,
  )
  tensor_quant_params_cache.insert(
      weight_tensor.buffer,
      cache_config,
      quant_params,
  )
  return quant_params


def _should_skip_weight_quantization(
    op_info: qtyping.OpInfo,
    weight_tensor: qtyping.TensorT,
    graph_info: qtyping.GraphInfo,
) -> bool:
  """Returns True if the weight is already quantized or below min size."""
  if common_quantize.check_if_quantized(weight_tensor):
    return True
  min_weight_elements = op_info.op_quant_config.min_weight_elements
  if min_weight_elements > 0:
    tensor_data = tfl_flatbuffer_utils.get_tensor_data(
        weight_tensor, graph_info.buffers
    )
    if tensor_data is not None and np.size(tensor_data) < min_weight_elements:
      return True
  return False


def _is_unit_multiplier(quant_params: qtyping.UniformQuantParams) -> bool:
  """Returns True when the activation multiplier is all ones (no-op MUL)."""
  custom = quant_params.custom_algorithm_param
  if not custom or "multiplier" not in custom:
    return True
  multiplier = np.asarray(custom["multiplier"], dtype=np.float32)
  return bool(np.all(multiplier == 1.0))


def materialize_fully_connected(
    op_info: qtyping.OpInfo,
    graph_info: qtyping.GraphInfo,
    tensor_name_to_qsv: Mapping[str, Any] | None,
    tensor_quant_params_cache: common_utils.TensorQuantParamsCache,
    **_kwargs: Any,
) -> list[qtyping.TensorTransformationParams]:
  """Materializes a `FULLY_CONNECTED` op for AWQ.

  Inserts an elementwise multiplier transformation (`INSERT_MULTIPLY`) on the
  activation input tensor (skipping the op as `NO_QUANTIZE` when activation
  scales are unity, e.g., `alpha = 0` wins or stats are absent) and quantizes
  the scaled weight tensor for either Dynamic Range Quantization
  (`QUANTIZE_TENSOR`) or Weight-Only Quantization (`ADD_DEQUANTIZE`).

  Args:
    op_info: Aggregated information about the op (e.g., quantization config).
    graph_info: Graph information needed to perform quantization for the op.
    tensor_name_to_qsv: Optional map of tensor name to calibration QSVs.
    tensor_quant_params_cache: Cache of already computed quantization
      parameters.
    **_kwargs: Unused keyword arguments for `MaterializeFunc` protocol
      compatibility.

  Returns:
    Transformation parameters for the tensors associated with the op.

  Raises:
    ValueError: If `op_info.op_name` is not `FULLY_CONNECTED`, if
      `weight_tensor_config` is missing, if an unsupported quantization mode
      (such as SRQ) is requested, or if the weight tensor is non-constant.
  """
  if op_info.op_name != _TFLOpName.FULLY_CONNECTED:
    raise ValueError(
        f"AWQ supports FULLY_CONNECTED only, got: {op_info.op_name}"
    )
  weight_config = op_info.op_quant_config.weight_tensor_config
  if weight_config is None:
    raise ValueError(
        "Weight tensor quantization config is not provided for AWQ"
        " quantization."
    )

  weight_transformations = _get_weight_transformations(op_info.op_quant_config)

  input_tensor, weight_tensor, bias_tensor, output_tensor = (
      tfl_flatbuffer_utils.parse_fc_bmm_conv_tensors(
          op_info.op, graph_info.subgraph_tensors
      )
  )

  input_tensor_name = tfl_flatbuffer_utils.get_tensor_name(input_tensor)
  weight_tensor_name = tfl_flatbuffer_utils.get_tensor_name(weight_tensor)

  def _no_quant_params() -> qtyping.OpToTensorParams:
    return qtyping.OpToTensorParams(
        subgraph_op_id=op_info.subgraph_op_index,
        transformations=[_QuantTransformation.NO_QUANTIZE],
    )

  if _should_skip_weight_quantization(op_info, weight_tensor, graph_info):
    op_tensor_params = [
        qtyping.TensorTransformationParams(
            tensor_name=input_tensor_name,
            consumers=[_no_quant_params()],
        ),
        qtyping.TensorTransformationParams(
            tensor_name=weight_tensor_name,
            consumers=[_no_quant_params()],
        ),
    ]
  else:
    input_qsv = (
        tensor_name_to_qsv.get(input_tensor_name)
        if tensor_name_to_qsv is not None
        else None
    )
    quant_params = _get_or_compute_weight_quant_params(
        op_info,
        weight_config,
        weight_tensor,
        graph_info,
        tensor_quant_params_cache,
        input_qsv,
    )
    if _is_unit_multiplier(quant_params):
      input_consumer_params = _no_quant_params()
    else:
      input_consumer_params = qtyping.OpToTensorParams(
          subgraph_op_id=op_info.subgraph_op_index,
          parameters=quant_params,
          transformations=[_QuantTransformation.INSERT_MULTIPLY],
      )
    op_tensor_params = [
        qtyping.TensorTransformationParams(
            tensor_name=input_tensor_name,
            consumers=[input_consumer_params],
        ),
        qtyping.TensorTransformationParams(
            tensor_name=weight_tensor_name,
            consumers=[
                qtyping.OpToTensorParams(
                    subgraph_op_id=op_info.subgraph_op_index,
                    parameters=quant_params,
                    transformations=weight_transformations,
                )
            ],
        ),
    ]

  if bias_tensor is not None:
    op_tensor_params.append(
        qtyping.TensorTransformationParams(
            tensor_name=tfl_flatbuffer_utils.get_tensor_name(bias_tensor),
            consumers=[_no_quant_params()],
        )
    )

  op_tensor_params.append(
      qtyping.TensorTransformationParams(
          tensor_name=tfl_flatbuffer_utils.get_tensor_name(output_tensor),
          producer=_no_quant_params(),
      )
  )
  return op_tensor_params
