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

"""Implements the OCTAV quantization."""

import dataclasses
from typing import Any
import numpy as np
from litert_quantizer import qtyping
from litert_quantizer.algorithms.uniform_quantize import common_quantize
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize
from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor
from litert_quantizer.algorithms.utils import common_utils

ALGORITHM_KEY = "OCTAV"
_CHUNK_BYTES = 32 * 1024 * 1024


_OCTAV_LOW_BIT_ITERATIONS = 5
_OCTAV_HIGH_BIT_ITERATIONS = 10
_ALS_DEFAULT_ITERATIONS = 5
_CONVERGENCE_RTOL = np.float32(1e-5)


def _octav_als_chunk(
    x: np.ndarray,
    bits: int,
    axis: tuple[int, ...] | None,
    max_iterations: int,
    exponent_divisor: float,
    early_stop: bool,
    mid_riser: bool,
    als_iterations: int,
) -> np.ndarray:
  """Runs OCTAV initialization and 1D ALS clipping on one tensor chunk."""
  x_f32 = np.asarray(x, dtype=np.float32)
  if not np.all(np.isfinite(x_f32)):
    x_f32 = np.where(np.isfinite(x_f32), x_f32, np.float32(0.0))

  if axis is not None:
    shape_reduced = tuple(
        1 if k in axis else d for k, d in enumerate(x_f32.shape)
    )
    count = int(np.prod([x_f32.shape[d] for d in axis]))
  else:
    shape_reduced = (1,)
    count = x_f32.size

  if count == 0:
    return np.zeros(shape_reduced, dtype=np.float32)

  # Outermost reconstruction level multiplier M = y_max / delta:
  # - mid-riser (e.g. centered INT2 / int2_in_int4): M = 2^(B-1) - 0.5 (= 1.5
  #   for 2-bit levels {-1.5, -0.5, +0.5, +1.5}).
  # - mid-tread: M = 2^(B-1) - 1 (= 1 for 2-bit, 7 for 4-bit, 127 for 8-bit).
  if mid_riser:
    half_range_steps = float(1 << (bits - 1)) - 0.5
    q_int_min = np.float32(-(1 << (bits - 1)))
    q_int_max = np.float32((1 << (bits - 1)) - 1)
    qmin = q_int_min
    qmax = q_int_max
  else:
    qmax_val = (1 << (bits - 1)) - 1
    half_range_steps = float(qmax_val)
    narrow_range = bits >= 8
    qmin = np.float32(-qmax_val if narrow_range else -(1 << (bits - 1)))
    qmax = np.float32(qmax_val)
    q_int_min = qmin
    q_int_max = qmax

  # Compute scale-invariant peak magnitude without allocating abs(x_f32).
  x_min = np.min(x_f32, axis=axis, keepdims=True)
  x_max = np.max(x_f32, axis=axis, keepdims=True)
  s_max = np.maximum(np.abs(x_min), np.abs(x_max)).astype(np.float32)
  if axis is None:
    s_max = s_max.reshape((1,))

  tiny = np.float32(np.finfo(np.float32).tiny)
  guess = (np.float32(0.9) * s_max).astype(np.float32)
  converged = s_max <= tiny

  # Within-bin uniform noise weight 1 / (4 * exponent_divisor * M^2)
  # (= 1 / (12 * M^2) for symmetric signed quantization: 1/27 for 2-bit
  # mid-riser, 1/12 for 2-bit mid-tread, 1/588 for 4-bit, 1/193548 for 8-bit).
  noise_weight = 1.0 / (4.0 * exponent_divisor * (half_range_steps**2))
  one_minus_w = 1.0 - noise_weight
  w_times_count = noise_weight * float(count)

  # Stage 1: Undamped OCTAV fixed-point initialization.
  guess_mask = np.empty(x_f32.shape, dtype=np.bool_)
  for _ in range(max_iterations):
    if early_stop and bool(np.all(converged)):
      break
    old_guess = guess

    # Evaluate x >= old_guess and x <= -old_guess separately to avoid a
    # full-tensor abs(x) temporary, accumulating sums in float64 for
    # reduction-order invariance across SIMD widths and wide tensors.
    np.greater_equal(x_f32, old_guess, out=guess_mask)
    denom = np.count_nonzero(guess_mask, axis=axis, keepdims=True).astype(
        np.float64
    )
    num = np.sum(
        x_f32, axis=axis, where=guess_mask, keepdims=True, dtype=np.float64
    )

    np.less_equal(x_f32, -old_guess, out=guess_mask)
    denom = np.add(
        denom,
        np.count_nonzero(guess_mask, axis=axis, keepdims=True),
        out=denom,
    )
    num = np.subtract(
        num,
        np.sum(
            x_f32, axis=axis, where=guess_mask, keepdims=True, dtype=np.float64
        ),
        out=num,
    )
    if axis is None:
      denom = denom.reshape((1,))
      num = num.reshape((1,))

    denom = denom * one_minus_w + w_times_count
    active = (~converged) & (denom > float(tiny))
    safe_denom = np.where(active, denom, 1.0)
    s_new = np.where(
        active, (num / safe_denom).astype(np.float32), old_guess
    )
    s_new = np.minimum(s_new, s_max)
    if early_stop:
      newly_conv = np.abs(s_new - old_guess) <= _CONVERGENCE_RTOL * np.abs(
          s_new
      )
      converged = converged | newly_conv
    guess = s_new

  if als_iterations <= 0:
    return guess

  # Stage 2: Closed-form 1D alternating least squares (ALS) refinement
  # delta <- <x, q> / <q, q> on the exact discrete quantization grid.
  m_f32 = np.float32(half_range_steps)
  delta_max = s_max / m_f32
  delta = np.where(s_max > tiny, guess / m_f32, np.float32(0.0)).astype(
      np.float32
  )
  als_converged = s_max <= tiny
  work = np.empty_like(x_f32)
  for _ in range(als_iterations):
    if early_stop and bool(np.all(als_converged)):
      break
    old_delta = delta
    safe_delta = np.where(old_delta > tiny, old_delta, np.float32(1.0))
    np.divide(x_f32, safe_delta, out=work)
    if mid_riser:
      np.subtract(work, np.float32(0.5), out=work)
      np.rint(work, out=work)
      np.clip(work, q_int_min, q_int_max, out=work)
      np.add(work, np.float32(0.5), out=work)
    else:
      np.rint(work, out=work)
      np.clip(work, qmin, qmax, out=work)

    # Accumulate dot products in float64 to avoid precision loss on wide
    # reductions or high bit-widths (e.g. INT8/INT16).
    sum_qq = np.sum(
        np.square(work, dtype=np.float32),
        axis=axis,
        keepdims=True,
        dtype=np.float64,
    )
    np.multiply(work, x_f32, out=work)
    sum_xq = np.sum(work, axis=axis, keepdims=True, dtype=np.float64)
    if axis is None:
      sum_qq = sum_qq.reshape((1,))
      sum_xq = sum_xq.reshape((1,))

    active = (~als_converged) & (sum_qq > 0.0) & (sum_xq > 0.0)
    safe_qq = np.where(active, sum_qq, 1.0)
    d_new = np.where(
        active,
        (sum_xq / safe_qq).astype(np.float32),
        old_delta,
    )
    d_new = np.minimum(d_new, delta_max)
    if early_stop:
      newly_conv = np.abs(d_new - old_delta) <= _CONVERGENCE_RTOL * np.abs(
          d_new
      )
      als_converged = als_converged | newly_conv
    delta = d_new

  return np.minimum(delta * m_f32, s_max).astype(np.float32)


def _guess_clipping_with_octav(
    x: np.ndarray,
    bits: int,
    axis: int | tuple[int, ...] | None,
    max_iterations: int | None = None,
    exponent_divisor: float = 3.0,
    early_stop: bool = True,
    mid_riser: bool = False,
    als_iterations: int = _ALS_DEFAULT_ITERATIONS,
) -> np.ndarray:
  """Returns absolute clipping constants using OCTAV-initialized 1D ALS.

  Initializes the clipping bound with undamped OCTAV fixed-point updates
  (https://arxiv.org/abs/2206.06501, Eq. 6; default 5 iterations for <= 2 bits
  and 10 iterations for > 2 bits) from `0.9 * max(|x|)`, then refines the step
  size directly on the discrete quantization grid via closed-form 1D alternating
  least squares (`delta <- <x, q> / <q, q>`, default 5 iterations) with
  per-channel early stopping.

  Args:
    x: Tensor data to compute clipping bounds for.
    bits: Number of bits used during quantization.
    axis: Axis or axes to reduce along (`None` for tensorwise).
    max_iterations: Number of OCTAV initialization iterations. When `None`,
      defaults to 5 for `bits <= 2` and 10 for `bits > 2`.
    exponent_divisor: Divisor scaling the OCTAV quantization noise weight
      `1 / (4 * exponent_divisor * M^2)`. `3.0` corresponds to symmetric signed
      quantization (`1 / (12 * M^2)`).
    early_stop: If True, freezes each channel/block once its update satisfies
      `rtol=1e-5` relative tolerance and exits once all channels converge.
    mid_riser: If True, optimizes the symmetric mid-riser grid without a zero
      level (e.g. centered INT2 or `int2_in_int4` levels `{-1.5, -0.5, 0.5,
      1.5} * delta`), where the outermost reconstruction level is `M * delta`
      with `M = 2^(bits - 1) - 0.5` (`1.5` for 2-bit). If False (default),
      optimizes the mid-tread signed grid (`M = 2^(bits - 1) - 1`, full range
      `[-2^(bits - 1), 2^(bits - 1) - 1]` for `bits < 8` and narrow range
      `[-M, M]` for `bits >= 8`).
    als_iterations: Number of 1D ALS refinement iterations after OCTAV
      initialization (default 5; pass 0 for OCTAV initialization only).

  Returns:
    A float32 tensor of clipping bounds (`M * delta`) reduced along `axis`.

  Raises:
    ValueError: If `bits` is less than 2 for mid-tread or less than 1 for
      mid-riser.
  """
  min_bits = 1 if mid_riser else 2
  if bits < min_bits:
    raise ValueError(
        f"OCTAV requires bits >= {min_bits} when mid_riser={mid_riser},"
        f" got bits={bits}."
    )
  if max_iterations is None:
    max_iterations = (
        _OCTAV_LOW_BIT_ITERATIONS if bits <= 2 else _OCTAV_HIGH_BIT_ITERATIONS
    )
  if axis is not None:
    raw_axis = (axis,) if isinstance(axis, int) else tuple(axis)
    norm_axis = tuple(d % x.ndim for d in raw_axis)
  else:
    norm_axis = None

  # Chunk along the leading axis for large tensors when axis 0 is not reduced
  # so peak temporary memory stays bounded while per-channel early stopping
  # guarantees bit-exact parity with unchunked execution.
  if (
      norm_axis is not None
      and x.ndim > 1
      and 0 not in norm_axis
      and x.shape[0] > 1
      and x.size * np.dtype(np.float32).itemsize > _CHUNK_BYTES
  ):
    row_bytes = (x.size // x.shape[0]) * np.dtype(np.float32).itemsize
    chunk_rows = max(1, _CHUNK_BYTES // max(1, row_bytes))
    shape_reduced = tuple(
        1 if k in norm_axis else d for k, d in enumerate(x.shape)
    )
    result = np.empty(shape_reduced, dtype=np.float32)
    for k in range(0, x.shape[0], chunk_rows):
      end = min(k + chunk_rows, x.shape[0])
      result[k:end] = _octav_als_chunk(
          x[k:end],
          bits=bits,
          axis=norm_axis,
          max_iterations=max_iterations,
          exponent_divisor=exponent_divisor,
          early_stop=early_stop,
          mid_riser=mid_riser,
          als_iterations=als_iterations,
      )
    return result

  return _octav_als_chunk(
      x,
      bits=bits,
      axis=norm_axis,
      max_iterations=max_iterations,
      exponent_divisor=exponent_divisor,
      early_stop=early_stop,
      mid_riser=mid_riser,
      als_iterations=als_iterations,
  )


def to_odd_int4_codes(data: np.ndarray, scale: np.ndarray) -> np.ndarray:
  """Rounds `data` to the nearest of {-3, -1, 1, 3} * `scale` as int8.

  Args:
    data: Floating-point tensor values to quantize.
    scale: Positive half-step scale (`clip / 3`, so adjacent levels are
      `2 * scale` apart and outermost levels sit at `+-3 * scale = +-clip`).

  Returns:
    Signed `np.int8` array containing odd INT4 codes in `{-3, -1, 1, 3}`.
  """
  s_2bit = np.float32(2.0) * np.maximum(
      scale.astype(np.float32, copy=False), np.float32(1e-9)
  )
  q = 2.0 * np.clip(np.rint(data / s_2bit - 0.5), -2.0, 1.0) + 1.0
  return q.astype(np.int8)


def _quantize_int2_in_int4(
    tensor_data: np.ndarray,
    quantization_params: qtyping.UniformQuantParams,
    is_blockwise_quant: bool = False,
) -> np.ndarray:
  """Quantizes tensor to 4-level 2-bit values [-3, -1, 1, 3] stored in INT4.

  Args:
    tensor_data: Floating-point tensor data to quantize.
    quantization_params: Symmetric 4-bit quantization parameters with `scale =
      clip / 3` (adjacent mid-riser levels are `2 * scale` apart).
    is_blockwise_quant: Whether `quantization_params` uses blockwise scales.

  Returns:
    Quantized `np.int8` array containing signed INT4 codes in `{-3, -1, 1, 3}`.
  """
  if is_blockwise_quant:
    quantization_params = (
        uniform_quantize_tensor.broadcast_scale_zp_for_blockwise(
            tensor_data, quantization_params
        )
    )
  quantization_params = uniform_quantize_tensor.fix_quantization_params_rank(
      tensor_data, quantization_params
  )
  scales = quantization_params.scale

  if tensor_data.ndim > 1 and tensor_data.nbytes > _CHUNK_BYTES:
    output_shape = tensor_data.shape
    flat_data = tensor_data.reshape([-1, output_shape[-1]])
    last_scale_dim = scales.shape[-1]
    flat_scale = np.broadcast_to(
        scales, (*output_shape[:-1], last_scale_dim)
    ).reshape([-1, last_scale_dim])
    ret = np.zeros(shape=flat_data.shape, dtype=np.int8)
    chunk_rows = max(
        1,
        _CHUNK_BYTES // (output_shape[-1] * tensor_data.dtype.itemsize),
    )
    for k in range(0, flat_data.shape[0], chunk_rows):
      end = min(k + chunk_rows, flat_data.shape[0])
      ret[k:end, :] = to_odd_int4_codes(
          flat_data[k:end, :], flat_scale[k:end, :]
      )
    return np.reshape(ret, output_shape)

  return to_odd_int4_codes(tensor_data, scales)


def get_tensor_quant_params(
    op_info: qtyping.OpInfo,
    tensor_quant_config: qtyping.TensorQuantizationConfig,
    tensor_content: np.ndarray | None = None,
    tensor_qsv: dict[str, Any] | None = None,
) -> qtyping.UniformQuantParams:
  """Returns the quantization parameters for a tensor.

  Args:
    op_info: Aggregated information about the op (e.g., quantization config).
    tensor_quant_config: The quantization config for the tensor. When
      `num_bits=2` and `symmetric=True` for signed weight tensors,
      `algorithm_params['centered']` defaults to `True` to quantize weights to
      the centered 2-bit mid-riser grid `{-1.5, -0.5, 0.5, 1.5} * scale` (`{-2,
      -1, 0, 1}` with `zero_point=-0.5`); pass `algorithm_params={'centered':
      False}` to opt out for legacy mid-tread quantization (`zero_point=0`).
      Also supports `algorithm_params={'int2_in_int4': True}` when `num_bits=4`
      and `symmetric=True` to quantize weights to the 4-level 2-bit mid-riser
      codebook `{-3, -1, 1, 3} * scale` stored in signed INT4 (for evaluating or
      executing 2-bit-quantized weights on INT4 kernels).
    tensor_content: The content of the tensor. When None, it means the tensor is
      not a weight tensor (e.g. static quantization) so we fallback to using
      naive_min_max_quantize.
    tensor_qsv: A dictionary containing the min/max of the tensor.

  Returns:
    The computed `UniformQuantParams` including quantized tensor data.

  Raises:
    ValueError: If unsigned or asymmetric quantization is requested, if
      `num_bits < 2`, if `int2_in_int4` or `centered` is invalid, or if min/max
      values cannot be determined from `tensor_qsv` or `tensor_content`.
  """
  # Fallback to naive_min_max_quantize.py for non-weight tensors.
  if tensor_content is None:
    return naive_min_max_quantize.get_tensor_quant_params(
        op_info, tensor_quant_config, tensor_content, tensor_qsv
    )

  if tensor_quant_config.dtype == qtyping.TensorDataType.UINT:
    raise ValueError("Unsigned quantization is not supported by OCTAV.")

  if not tensor_quant_config.symmetric:
    raise ValueError(
        f"Unsupported symmetry: {tensor_quant_config.symmetric}. OCTAV"
        " supports symmetric quantization only for now."
    )

  if tensor_quant_config.num_bits < 2:
    raise ValueError(
        "OCTAV requires num_bits >= 2, got"
        f" num_bits={tensor_quant_config.num_bits}."
    )

  int2_in_int4 = tensor_quant_config.algorithm_params.get("int2_in_int4", False)
  if not isinstance(int2_in_int4, bool):
    raise ValueError(f"int2_in_int4 must be a boolean, got {int2_in_int4!r}.")
  if int2_in_int4 and tensor_quant_config.num_bits != 4:
    raise ValueError(
        "int2_in_int4 requires num_bits=4, got"
        f" num_bits={tensor_quant_config.num_bits}."
    )
  centered = uniform_quantize_tensor.get_centered_int2_option(
      tensor_quant_config, default_centered=True
  )

  # Use tensor_content if QSV lacks min/max (e.g., including GPTQ case).
  if not tensor_qsv or "min" not in tensor_qsv:
    # We need min/max to calculate quantization parameters, which
    # should be collected during the calibration process. However,
    # weight-only and DRQ do not require calibration, thus it is
    # possible that this information is missing here. In that case we
    # collect min/max on the spot.
    tensor_min_max = common_quantize.init_tensor_min_max(
        tensor_content,
        op_info,
    )
  else:
    tensor_min_max = tensor_qsv

  if "min" not in tensor_min_max or "max" not in tensor_min_max:
    raise ValueError(
        "min and max must be provided to produce tensor quantization"
        " parameters. Check if the correct calibration results are passed into"
        " the ParamsGenerator."
    )

  quantized_dim = common_utils.get_weight_quantized_dim(
      op_info, tensor_content, tensor_quant_config.granularity
  )
  is_multi_axis = isinstance(quantized_dim, (list, tuple))
  is_blockwise_quant = uniform_quantize_tensor.is_blockwise(
      tensor_quant_config.granularity
  )
  if is_blockwise_quant:
    # Multi-axis blockwise quantization (e.g. MoE [E, N, K]) splits the last
    # dimension into blocks.
    blockwise_quantized_dim = tensor_content.ndim - 1 if is_multi_axis else None
    reshaped_data, reduce_dims = (
        uniform_quantize_tensor.reshape_data_for_blockwise(
            tensor_content,
            op_info.op_name,
            tensor_quant_config.granularity,
            quantized_dim=blockwise_quantized_dim,
        )
    )
  else:
    reshaped_data = tensor_content
    reduce_dims = common_utils.get_reduce_dims(
        quantized_dim, tensor_content.shape
    )

  octav_bits = 2 if int2_in_int4 else tensor_quant_config.num_bits
  clipping_constants = _guess_clipping_with_octav(
      reshaped_data,
      octav_bits,
      reduce_dims,
      mid_riser=int2_in_int4 or centered,
  )
  # We created a new dimension in order to reduce properly for blockwise
  # quantization, so we need to reshape the clipping constants back to the
  # min/max shape for the next step.
  if is_blockwise_quant:
    clipping_constants = clipping_constants.reshape(tensor_min_max["min"].shape)

  min_val = tensor_min_max["min"]
  max_val = tensor_min_max["max"]
  clip_val = clipping_constants
  if int2_in_int4:
    # Mid-riser clip is the outermost reconstruction level 1.5 * delta =
    # 3 * scale. Pre-scale by 7 / 3 in float64 before
    # tensor_zp_scale_from_min_max divides by qmax=7 so the resulting scale is
    # bound / 3 (matching centered INT2's delta / 2) and blockwise
    # bfloat16/float16 rounding runs once.
    if is_blockwise_quant:
      clip_val = np.minimum(clip_val, np.float32(65280.0 * 3.0))
    min_val = min_val.astype(np.float64) * (7.0 / 3.0)
    max_val = max_val.astype(np.float64) * (7.0 / 3.0)
    clip_val = clip_val.astype(np.float64) * (7.0 / 3.0)

  zp, scale = uniform_quantize_tensor.tensor_zp_scale_from_min_max(
      min_val,
      max_val,
      tensor_quant_config.num_bits,
      tensor_quant_config.symmetric,
      tensor_quant_config.granularity,
      clip_val,
      centered=centered,
  )
  if int2_in_int4 and not is_blockwise_quant:
    scale = scale.astype(np.float32)

  quant_params = qtyping.UniformQuantParams(
      scale=scale,
      zero_point=zp,
      num_bits=tensor_quant_config.num_bits,
      symmetric=tensor_quant_config.symmetric,
      quantized_dimension=(quantized_dim if not is_multi_axis else None),
      quantized_dimensions=(quantized_dim if is_multi_axis else None),
      block_size=uniform_quantize_tensor.extract_block_size_from_granularity(
          tensor_quant_config.granularity
      ),
  )

  if int2_in_int4:
    quantized_vars = _quantize_int2_in_int4(
        tensor_content,
        quant_params,
        is_blockwise_quant=is_blockwise_quant,
    )
  else:
    quantized_vars = uniform_quantize_tensor.uniform_quantize(
        tensor_content,
        quant_params,
        is_blockwise_quant=is_blockwise_quant,
    )

  return dataclasses.replace(quant_params, quantized_data=quantized_vars)
