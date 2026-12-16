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

"""Uniform quantize in tensor level."""

from collections.abc import Sequence
import dataclasses
from typing import Any
import ml_dtypes
import numpy as np
from litert_quantizer import qtyping
from litert_quantizer.utils import tfl_flatbuffer_utils

_CHUNK_BYTES = 32 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class IntType:
  num_bits: int
  signed: bool


def is_blockwise(granularity: qtyping.QuantGranularity) -> bool:
  """Checks if the quantization granularity is blockwise."""
  return "BLOCKWISE" in str(granularity)


def get_quantized_range(qtype: IntType) -> tuple[float, float]:
  """Calculates range of the quantized type."""
  if qtype.signed:
    qmax = 2 ** (qtype.num_bits - 1) - 1
    qmin = -(2 ** (qtype.num_bits - 1))
  else:
    qmax = (2**qtype.num_bits) - 1
    qmin = 0
  return float(qmin), float(qmax)


def is_centered_int2_zero_point(
    qtype: IntType, zero_points: np.ndarray
) -> bool:
  """Returns whether `zero_points` encodes centered signed INT2 (-0.5)."""
  return (
      qtype.num_bits == 2
      and qtype.signed
      and np.issubdtype(zero_points.dtype, np.floating)
      and zero_points.size > 0
      and bool(np.all(zero_points == -0.5))
  )


def get_centered_int2_option(
    tensor_quant_config: qtyping.TensorQuantizationConfig,
    is_weight: bool = True,
    default_centered: bool = False,
) -> bool:
  """Returns whether centered signed INT2 quantization should be used.

  Args:
    tensor_quant_config: Quantization configuration for the tensor. Pass
      `"centered": True` or `"centered": False` in `algorithm_params` to
      explicitly enable or disable centered INT2 quantization (`zero_point =
      -0.5`).
    is_weight: Whether the target tensor is a constant weight tensor.
    default_centered: Whether to default to `True` when `"centered"` is omitted
      from `algorithm_params` and `num_bits == 2`.

  Returns:
    Whether centered INT2 quantization (`zero_point = -0.5`) is enabled.

  Raises:
    ValueError: If `algorithm_params["centered"]` is not a boolean, or if
      centered quantization is requested for a non-weight tensor.
  """
  default_value = default_centered and tensor_quant_config.num_bits == 2
  centered = tensor_quant_config.algorithm_params.get("centered", default_value)
  if not isinstance(centered, bool):
    raise ValueError(f"centered must be a boolean, got {centered!r}.")
  if centered and not is_weight:
    raise ValueError(
        "Centered quantization is only supported for weight tensors."
    )
  return centered


def extract_block_size_from_granularity(
    granularity: qtyping.QuantGranularity,
) -> int:
  """Get the block size for blockwise quantization."""
  if granularity == qtyping.QuantGranularity.BLOCKWISE_32:
    return 32
  elif granularity == qtyping.QuantGranularity.BLOCKWISE_64:
    return 64
  elif granularity == qtyping.QuantGranularity.BLOCKWISE_128:
    return 128
  elif granularity == qtyping.QuantGranularity.BLOCKWISE_256:
    return 256
  else:
    return 0


def _round_and_clip_inplace(
    tensor: np.ndarray, qtype: IntType, narrow: bool
) -> np.ndarray:
  """Round and clip the tensor to the given type in-place, but don't cast it."""
  qmin, qmax = get_quantized_range(qtype)
  if narrow:
    if qtype.signed:
      return np.clip(
          np.rint(tensor, out=tensor if not np.isscalar(tensor) else None),
          qmin + 1,
          qmax,
          out=tensor if not np.isscalar(tensor) else None,
      )
    else:
      raise ValueError("Unsigned data type should not have narrow range.")
  else:
    return np.clip(
        np.rint(tensor, out=tensor if not np.isscalar(tensor) else None),
        qmin,
        qmax,
        out=tensor if not np.isscalar(tensor) else None,
    )


def _get_numpy_dtype(qtype: IntType) -> type[Any]:
  if qtype.num_bits <= 8:
    return np.int8 if qtype.signed else np.uint8
  elif qtype.num_bits <= 16:
    return np.int16 if qtype.signed else np.uint16
  elif qtype.num_bits <= 32:
    return np.int32 if qtype.signed else np.uint32
  else:
    return np.int64 if qtype.signed else np.uint64


def assign_quantized_type(tensor: np.ndarray, qtype: IntType) -> np.ndarray:
  """Cast the tensor to the quantized type."""
  if qtype.num_bits <= 8:
    qtype = np.int8 if qtype.signed else np.uint8  # pyrefly: ignore[bad-assignment]
  elif qtype.num_bits <= 16:
    qtype = np.int16 if qtype.signed else np.uint16  # pyrefly: ignore[bad-assignment]
  elif qtype.num_bits <= 32:
    qtype = np.int32 if qtype.signed else np.uint32  # pyrefly: ignore[bad-assignment]
  else:
    qtype = np.int64 if qtype.signed else np.uint64  # pyrefly: ignore[bad-assignment]
  return tensor.astype(qtype, copy=False)  # pyrefly: ignore[no-matching-overload]


def fix_quantization_params_rank(
    tensor_data: np.ndarray,
    quantization_params: qtyping.UniformQuantParams,
) -> qtyping.UniformQuantParams:
  """Fix the rank of quantization parameters (scale/zero points).

  Scale and zero points need to be the same rank as tensor_data to avoid
  ambiguous broadcasting.

  Args:
    tensor_data: The tensor to be quantized.
    quantization_params: The quantization parameters.

  Returns:
    quantization_params with broadcasted scales and zero_points.
  Raises:
    ValueError: If `tensor_data`, `scale`, or `zero_point` is empty; if a
      scalar tensor or per-tensor config has non-scalar-sized `scale` or
      `zero_point`; if both `quantized_dimension` and `quantized_dimensions`
      are specified; or if `quantized_dimension` or `quantized_dimensions` is
      invalid or incompatible with parameter ranks.
  """
  scales, zero_points = (
      quantization_params.scale,
      quantization_params.zero_point,
  )
  quantized_dim = quantization_params.quantized_dimension
  quantized_dims = quantization_params.quantized_dimensions

  if tensor_data.size == 0 or scales.size == 0 or zero_points.size == 0:
    raise ValueError(
        "tensor_data, scale, and zero_point must be non-empty. Got shapes"
        f" tensor_data={tensor_data.shape}, scale={scales.shape},"
        f" zero_point={zero_points.shape}."
    )

  if tensor_data.ndim == 0:
    # TFLite FlatBuffers default `quantized_dimension` to 0 even for per-tensor
    # scalar tensors, so allow `quantized_dim in (None, 0)` with 1-element
    # scale/zero_point while rejecting multi-axis or non-zero dimensions.
    if quantized_dims is not None or (
        quantized_dim is not None and quantized_dim != 0
    ):
      raise ValueError(
          "Scalar tensor cannot specify quantized_dimension or"
          f" quantized_dimensions. Got {quantized_dim} and {quantized_dims}."
      )
    # Scalar tensor requires scalar scale and zero_point.
    if scales.size != 1 or zero_points.size != 1:
      raise ValueError(
          "Scale and zero_point must contain single element for scalar tensor."
          f" Got scale: {scales}, zero_point: {zero_points}"
      )
    return dataclasses.replace(
        quantization_params,
        scale=np.reshape(scales, ()),
        zero_point=np.reshape(zero_points, ()),
    )

  if quantized_dim is not None and quantized_dims is not None:
    raise ValueError(
        "Cannot specify both quantized_dimension and quantized_dimensions."
        f" Got {quantized_dim} and {quantized_dims}."
    )

  if quantized_dim is None and quantized_dims is None:
    if scales.size != 1 or zero_points.size != 1:
      raise ValueError(
          "Scale and zero_point must contain a single element for per-tensor"
          f" quantization. Got scale shape: {scales.shape}, zero_point shape:"
          f" {zero_points.shape}."
      )
    if tensor_data.ndim == scales.ndim and tensor_data.ndim == zero_points.ndim:
      return quantization_params
    # Per-tensor quantization (e.g. 1-D `(1,)` stats from profiler calibration)
    # broadcasts across all tensor dimensions without inflating rank.
    target_shape = (1,) * tensor_data.ndim
    if scales.ndim != tensor_data.ndim:
      scales = np.reshape(scales, target_shape)
    if zero_points.ndim != tensor_data.ndim:
      zero_points = np.reshape(zero_points, target_shape)
    return dataclasses.replace(
        quantization_params,
        scale=scales,
        zero_point=zero_points,
    )

  if quantized_dim is not None:
    if quantized_dim < 0 or quantized_dim >= tensor_data.ndim:
      raise ValueError(
          f"quantized_dimension ({quantized_dim}) out of bounds for tensor rank"
          f" {tensor_data.ndim}."
      )
    axes = (quantized_dim,)
  else:
    if not quantized_dims or len(set(quantized_dims)) != len(quantized_dims):
      raise ValueError(
          "quantized_dimensions must be non-empty without duplicates, got"
          f" {quantized_dims}."
      )
    for dim in quantized_dims:
      if dim < 0 or dim >= tensor_data.ndim:
        raise ValueError(
            f"quantized_dimensions entry ({dim}) out of bounds for tensor rank"
            f" {tensor_data.ndim}."
        )
    axes = tuple(quantized_dims)

  # Full-rank params (e.g. from `keepdims=True` min/max stats, blockwise
  # broadcasting, or a prior call to this function) are already tensor-axis
  # aligned regardless of `quantized_dimensions` order.
  if tensor_data.ndim == scales.ndim and tensor_data.ndim == zero_points.ndim:
    return quantization_params

  axis_order = tuple(np.argsort(axes).tolist())
  sorted_axes = tuple(axes[i] for i in axis_order)
  needs_transpose = axis_order != tuple(range(len(axes)))
  expand_dims = tuple(
      dim for dim in range(tensor_data.ndim) if dim not in sorted_axes
  )
  transposed = False

  def _align_param_rank(
      param: np.ndarray, *, allow_scalar: bool
  ) -> np.ndarray:
    nonlocal transposed
    if param.ndim == tensor_data.ndim:
      return param
    if allow_scalar and param.size == 1:
      return np.reshape(param, (1,) * tensor_data.ndim)
    if param.ndim == len(axes):
      if needs_transpose:
        param = np.transpose(param, axis_order)
        transposed = True
      return np.expand_dims(param, axis=expand_dims)
    raise ValueError(
        f"Ranks of scales ({scales.ndim}) and zps ({zero_points.ndim}) must be"
        f" the same as the tensor rank ({tensor_data.ndim}) or match"
        f" quantized axes {axes} (rank {len(axes)})."
    )

  aligned_scales = _align_param_rank(scales, allow_scalar=False)
  aligned_zero_points = _align_param_rank(zero_points, allow_scalar=True)

  updated_dims = sorted_axes if transposed else quantized_dims
  return dataclasses.replace(
      quantization_params,
      scale=aligned_scales,
      zero_point=aligned_zero_points,
      quantized_dimensions=updated_dims,
  )


def _get_tensor_shape_for_blockwise(
    tensor_shape: Sequence[int], quantized_dim: int, block_size: int
) -> list[int]:
  """Get the tensor shape for blockwise quantization.

  This function splits the quantize dimension of the tensor into blocks and the
  dim/blocks. Hence, min/max of the tensor can be calculated for each block
  using existing functions.

  Args:
    tensor_shape: The original shape of the tensor.
    quantized_dim: The dimension to be quantized blockwise.
    block_size: The size of the block.

  Returns:
    The new tensor shape for calculating scale and zp for blockwise
    quantization.
  """
  new_shape = []
  for index, val in enumerate(tensor_shape):
    if index == quantized_dim:
      if val % block_size != 0:
        raise ValueError(
            f"Quantized dimension {val} in tensor shape {tensor_shape} is not"
            f" divisible by block size {block_size}."
        )
      new_shape.append(int(val / block_size))
      new_shape.append(block_size)
    else:
      new_shape.append(val)
  return new_shape


def reshape_data_for_blockwise(
    tensor_data: np.ndarray,
    op_name: qtyping.TFLOperationName,
    granularity: qtyping.QuantGranularity,
    quantized_dim: int | None = None,
) -> tuple[np.ndarray, int]:
  """Reshapes data for blockwise quantization.

  Args:
    tensor_data: The original tensor data.
    op_name: The name of the TFL op.
    granularity: The quantization granularity for the tensor.
    quantized_dim: Optional dimension to be quantized blockwise. If None, uses
      the default blockwise quantized dimension for `op_name`.

  Returns:
    A tuple containing the reshaped tensor data and the new reduce dimension.
  """
  if quantized_dim is None:
    quantized_dim = (
        tfl_flatbuffer_utils.TFL_OP_TO_BLOCKWISE_WEIGHT_QUANTIZED_DIM[op_name]
    )
  block_size = extract_block_size_from_granularity(granularity)
  new_shape = _get_tensor_shape_for_blockwise(
      tensor_data.shape, quantized_dim, block_size
  )
  return tensor_data.reshape(new_shape), quantized_dim + 1


def broadcast_scale_zp_for_blockwise(
    tensor_content: np.ndarray,
    quant_params: qtyping.UniformQuantParams,
) -> qtyping.UniformQuantParams:
  """Broadcasts scale and zp for blockwise quantization.

  Args:
    tensor_content: The original tensor data.
    quant_params: The quantization parameters. For multi-axis
      `quant_params.quantized_dimensions`, blockwise quantization happens along
      the last dimension.

  Returns:
    The updated quantization parameters with broadcasted scale and zp for
    correct constant quantization.

  Raises:
    ValueError: If `quant_params.block_size` is not specified or not positive,
      or if neither `quant_params.quantized_dimension` nor
      `quant_params.quantized_dimensions` is specified.
  """
  if quant_params.block_size is None or quant_params.block_size <= 0:
    raise ValueError("Block size must be specified and positive.")
  if quant_params.quantized_dimensions is not None:
    quantized_dim = tensor_content.ndim - 1
  elif quant_params.quantized_dimension is not None:
    quantized_dim = quant_params.quantized_dimension
  else:
    raise ValueError("Quantized dimension must be specified.")
  expanded_tensor_shape = _get_tensor_shape_for_blockwise(
      tensor_content.shape, quantized_dim, quant_params.block_size
  )
  expanded_scale = np.reshape(
      np.broadcast_to(
          np.expand_dims(quant_params.scale, quantized_dim + 1),
          expanded_tensor_shape,
      ),
      tensor_content.shape,
  )
  if quant_params.zero_point is None or quant_params.zero_point.size == 0:
    expanded_zp = np.zeros_like(tensor_content, dtype=np.int32)
  elif quant_params.zero_point.size == 1:
    # `np.broadcast_to` returns a zero-stride read-only view (avoiding a
    # full-size copy on large weights) and handles 1-D `(1,)` zero points that
    # would hit `AxisError` in `np.expand_dims(..., quantized_dim + 1)`.
    expanded_zp = np.broadcast_to(
        quant_params.zero_point.reshape((1,) * tensor_content.ndim),
        tensor_content.shape,
    )
  else:
    expanded_zp = np.reshape(
        np.broadcast_to(
            np.expand_dims(quant_params.zero_point, quantized_dim + 1),
            expanded_tensor_shape,
        ),
        tensor_content.shape,
    )
  return dataclasses.replace(
      quant_params,
      scale=expanded_scale,
      zero_point=expanded_zp,
  )


def uniform_quantize(
    tensor_data: np.ndarray,
    quantization_params: qtyping.UniformQuantParams,
    is_blockwise_quant: bool = False,
) -> np.ndarray:
  """Uniform quantize a tensor.

  Args:
    tensor_data: The tensor to be quantized.
    quantization_params: The quantization parameters.
    is_blockwise_quant: Whether the tensor is blockwise quantized.

  Returns:
    The quantized tensor.

  Raises:
    ValueError: If `zero_points` is neither integer nor `-0.5` for signed INT2,
      or if `zero_points` falls outside the quantized range.
  """
  # The reshaping for blockwise quantization is unique hence we do this here
  # to avoid unexpected broadcast behavior downstream.
  if is_blockwise_quant:
    quantization_params = broadcast_scale_zp_for_blockwise(
        tensor_data, quantization_params
    )

  # quant params in flatbuffer is flattened, expand the rank to be the same
  # as the tensor rank to avoid ambiguous broadcasting.
  quantization_params = fix_quantization_params_rank(
      tensor_data, quantization_params
  )
  _is_valid_quantization_params(tensor_data, quantization_params)
  scales, zero_points = (
      quantization_params.scale,
      quantization_params.zero_point,
  )
  qtype = IntType(
      quantization_params.num_bits,
      signed=quantization_params.signed,
  )
  # For quantization with more than 8 bits, symmetric narrow-range quantization
  # is required due to assumptions made by legacy TFLite kernels. However, this
  # method is not ideal for low-bit quantization (e.g., 2-bit quantization,
  # which only has 4 bins), as it wastes a bin and there are no kernel
  # requirements for a narrow range when < 8 bits because the data is unpacked
  # to int8 before being used in the kernel.
  narrow_range = (
      quantization_params.symmetric and quantization_params.num_bits >= 8
  )
  if not is_centered_int2_zero_point(qtype, zero_points) and not np.issubdtype(
      zero_points.dtype, np.integer
  ):
    raise ValueError(f"zero_points need to be integer. Got {zero_points.dtype}")
  qmin, qmax = get_quantized_range(qtype)
  if np.any(zero_points < qmin) or np.any(zero_points > qmax):
    raise ValueError(
        f"zero_points values must be within [{qmin}, {qmax}]."
        f" But got zero_points: {zero_points}"
    )

  # For large tensors, quantize the data in chunks of the leading dimension to
  # avoid creating large intermediate values.
  if (
      tensor_data.ndim > 1
      and tensor_data.nbytes > _CHUNK_BYTES
      and tensor_data.dtype.itemsize * 8 != qtype.num_bits
  ):
    # Reshape the `tensor_data`, `scales`, and `zero_points` to just two
    # dimensions.
    output_shape = tensor_data.shape
    flat_2d_shape = [-1, output_shape[-1]]
    tensor_data = tensor_data.reshape(flat_2d_shape)
    scales = np.broadcast_to(scales, output_shape).reshape(flat_2d_shape)
    zero_points = np.broadcast_to(zero_points, output_shape).reshape(
        flat_2d_shape
    )
    ret = np.zeros(shape=tensor_data.shape, dtype=_get_numpy_dtype(qtype))

    # Use a chunk size corresponding to _CHUNK_BYTES of input data.
    chunk_size = max(
        1,
        _CHUNK_BYTES // (output_shape[-1] * tensor_data.dtype.itemsize),
    )

    # Loop over `tensor_data` rows in chunks.
    for k in range(0, tensor_data.shape[0], chunk_size):
      end = min(k + chunk_size, tensor_data.shape[0])

      # Quantize the chunk.
      q = np.divide(tensor_data[k:end, :], scales[k:end, :])
      q = np.add(q, zero_points[k:end, :], out=q)
      q = _round_and_clip_inplace(q, qtype, narrow_range)
      ret[k:end, :] = assign_quantized_type(q, qtype)

    # Reshape the flat output.
    ret = np.reshape(ret, output_shape)

  else:
    ret = np.divide(tensor_data, scales)
    ret = np.add(ret, zero_points, out=ret if not np.isscalar(ret) else None)
    ret = _round_and_clip_inplace(ret, qtype, narrow_range)
    ret = assign_quantized_type(ret, qtype)

  return ret


def uniform_dequantize(
    tensor_data: np.ndarray,
    quantization_params: qtyping.UniformQuantParams,
):
  """Uniform dequantize a tensor.

  Args:
    tensor_data: The tensor to be dequantized.
    quantization_params: The quantization parameters.

  Returns:
    The dequantized tensor.
  """
  if quantization_params.block_size != 0:
    if quantization_params.quantized_dimension is not None:
      # b/443830202: The quantized dimension is currently increased by 1 because
      # LiteRTQ expects 1 and XNNPack expects 0.
      # We only increment it if it is XNNPack style (0) to avoid double
      # increment if the caller already passed the actual LiteRTQ style
      # dimension (1).
      if quantization_params.quantized_dimension == 0:
        quantization_params = dataclasses.replace(
            quantization_params,
            quantized_dimension=quantization_params.quantized_dimension + 1,
        )
      scale_shape = list(tensor_data.shape)
      scale_shape[quantization_params.quantized_dimension] = (  # pyrefly: ignore[unsupported-operation]
          scale_shape[quantization_params.quantized_dimension]  # pyrefly: ignore[bad-index]
          // quantization_params.block_size
      )
      quantization_params = dataclasses.replace(
          quantization_params,
          scale=quantization_params.scale.reshape(scale_shape),
      )
    quantization_params = broadcast_scale_zp_for_blockwise(
        tensor_data, quantization_params
    )

  # quant params in flatbuffer is flattened, expand the rank to be the same
  # as the tensor rank to avoid ambiguous broadcasting.
  quantization_params = fix_quantization_params_rank(
      tensor_data, quantization_params
  )
  _is_valid_quantization_params(tensor_data, quantization_params)
  return np.multiply(
      tensor_data - quantization_params.zero_point, quantization_params.scale
  )


def symmetric_quantize_bias_tensor(
    bias_content: np.ndarray,
    input_tensor_quant_params: qtyping.UniformQuantParams,
    weight_tensor_quant_params: qtyping.UniformQuantParams,
    # TODO: b/477623376 - Have a debugging mode to check bias.
    check_error: bool = False,
) -> qtyping.UniformQuantParams:
  """Quantize bias tensor (symmetrically, i.e., zero_point = 0).

  We quantize bias to a much higher bit width, e.g., int32 for int8 weights. We
  can afford the cost of being symmetric all the time. This configuration fits
  TFL kernel designs.

  Args:
    bias_content: The bias content.
    input_tensor_quant_params: The quantization parameters of input tensor.
    weight_tensor_quant_params: The quantization parameters of weight tensor.
    check_error: Whether to check if the quantization error (the difference
      between the original and dequantized bias) is larger than the quantization
      scale. This check is important because bias quantization parameters are
      fixed (bias_scale = input_scale * weight_scale), which can lead to large
      quantization errors. Raising an error when the quantization error is
      larger than the scale helps to identify unexpected numerical issues.

  Returns:
    The quantized bias tensor.
  """
  input_tensor_scale = input_tensor_quant_params.scale
  weight_tensor_scale = weight_tensor_quant_params.scale
  # Bias is always 1D, make sure the scale has 1D shape as well.
  effective_output_scale = np.squeeze(input_tensor_scale * weight_tensor_scale)
  # Squeeze can produce scalar, but we want 1D tensor.
  if not effective_output_scale.shape:
    effective_output_scale = np.expand_dims(effective_output_scale, axis=0)

  # symmetric
  bias_zp = np.zeros_like(effective_output_scale, dtype=np.int32)
  # Fixed to 32 bits since most of the accelerators use int32 accumulator.
  bias_number_bits = 32
  symmetric = True
  quantized_dimension = None if len(effective_output_scale) == 1 else 0
  bias_quant_params = qtyping.UniformQuantParams(
      scale=effective_output_scale,
      zero_point=bias_zp,
      num_bits=bias_number_bits,
      symmetric=symmetric,
      quantized_dimension=quantized_dimension,
  )

  quantized_vars = uniform_quantize(bias_content, bias_quant_params)
  if check_error:
    dequantized_bias = uniform_dequantize(quantized_vars, bias_quant_params)
    max_quant_error = np.max(np.abs(dequantized_bias - bias_content))
    error_tolerance = np.maximum(1e-6, np.max(effective_output_scale))
    if max_quant_error > error_tolerance:
      raise ValueError(
          "Quantization error is too large for bias tensor quantization. Max"
          f" quantization error is {max_quant_error}, which exceed"
          f" the threshold {error_tolerance}"
      )

  # Save the int32 quantized bias as int64 if the input tensor is quantized to
  # 16 bits. This is to assume the matmul is using int64 accumulator (safe from
  # overflow). For accelerators with int32 accumulator, it is safe to cast int64
  # back to int32.
  if input_tensor_quant_params.num_bits == 16:
    quantized_vars = quantized_vars.astype(np.int64)
    bias_number_bits = 64

  # UniformQuantParams is frozen dataclass, need to recreate.
  return qtyping.UniformQuantParams(
      scale=effective_output_scale,
      zero_point=bias_zp,
      num_bits=bias_number_bits,
      quantized_dimension=quantized_dimension,
      symmetric=symmetric,
      quantized_data=quantized_vars,
  )


def tensor_zp_scale_from_min_max(
    min_value: np.ndarray,
    max_value: np.ndarray,
    num_bits: int,
    symmetric: bool,
    granularity: qtyping.QuantGranularity,
    clipping_values: np.ndarray | None = None,
    signed: bool = True,
    centered: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Get zero point and scale from min and max value.

  Args:
    min_value: The minimum value of the tensor (channelwise and blockwise
      supported).
    max_value: The maximum value of the tensor (channelwise and blockwise
      supported).
    num_bits: The number of bits of the tensor.
    symmetric: Whether the tensor is symmetric.
    granularity: The granularity of the tensor.
    clipping_values: Absolute clipping values to apply to the tensor. This will
      clip the tensors to the range [-clipping_values, clipping_values]. This
      should be the same shape as min_value and max_value. If None, no clipping
      will be applied.
    signed: Whether the tensor is signed.
    centered: Whether to use the centered signed INT2 grid (`zero_point = -0.5`
      and levels `{-1.5, -0.5, 0.5, 1.5} * scale`).

  Returns:
    The zero point and scale of the tensor.

  Raises:
    ValueError: If `centered` is enabled without signed symmetric 2-bit
      quantization.
  """
  if centered and (num_bits != 2 or not symmetric or not signed):
    raise ValueError(
        "Centered quantization requires signed symmetric 2-bit quantization,"
        f" got num_bits={num_bits}, symmetric={symmetric}, signed={signed}."
    )

  qtype = IntType(
      num_bits,
      signed=signed,
  )
  qmin, qmax = get_quantized_range(qtype)
  min_bound = 1e-9  # Avoid zero scale.
  pos_clipping_values = None if clipping_values is None else clipping_values
  neg_clipping_values = None if clipping_values is None else -clipping_values

  if is_blockwise(granularity) and not centered:
    # Legacy 1-D blockwise quantization uses float16 scale,
    # with 7 bit mantissa, so the maximum scale value is 65280 and maximum
    # representable range is [-65280 * (2 ** num_bits),
    # 65280 * (2 ** num_bits - 1)].
    # Centered INT2 stores float32 scales in BlockwiseQuantization instead.
    # Note that we have one extra value on the negative side.
    float16_max = np.broadcast_to(
        np.array(65280) * (2**num_bits - 1), max_value.shape
    )
    float16_min = np.broadcast_to(
        np.array(-65280) * (2**num_bits), min_value.shape
    )
    pos_clipping_values = (
        float16_max
        if pos_clipping_values is None
        else np.minimum(pos_clipping_values, float16_max)
    )
    neg_clipping_values = (
        float16_min
        if neg_clipping_values is None
        else np.maximum(neg_clipping_values, float16_min)
    )

  if symmetric:
    bound = np.maximum(np.abs(min_value), np.abs(max_value))
    if clipping_values is not None:
      bound = np.clip(bound, neg_clipping_values, pos_clipping_values)
    bound = np.maximum(bound, min_bound)
    if centered:
      scale = (bound / 1.5).astype(np.float32)
      zp = np.full((1,) * scale.ndim, -0.5, dtype=np.float32)
      return zp, scale
    if not qtype.signed:
      half_q = (qmax - 1) / 2
      scale = bound / half_q
      zp = np.ones_like(scale) * (half_q + 1)
    else:
      scale = bound / qmax
      zp = np.zeros_like(scale, dtype=np.int32)
  else:
    # Include 0 to the range to support zero-padding.
    # See: https://arxiv.org/pdf/1712.05877.pdf
    # This ensures bound_min <= 0 <= bound_max.
    bound_max = np.maximum(max_value, np.zeros_like(max_value))
    bound_min = np.minimum(min_value, np.zeros_like(min_value))
    bound = bound_max - bound_min
    if clipping_values is not None:
      bound = np.clip(bound, -clipping_values, clipping_values)
    bound = np.maximum(bound, min_bound)
    scale = bound / (qmax - qmin)
    zp = qmin - bound_min / scale
    zp = np.rint(zp)

  if is_blockwise(granularity):
    # Round the scale values to 7 bit mantissa.
    scale = (
        scale.astype(ml_dtypes.bfloat16).astype(np.float16).astype(np.float32)
    )

  # It's safe to cast zp to qtype without clipping because we can infer
  # qmin <= zp <= qmax from bound_min <= 0 <= bound_max.
  zp = assign_quantized_type(zp, qtype)
  return zp, scale


def _is_valid_quantization_params(
    tensor_data: np.ndarray,
    quantization_params: qtyping.UniformQuantParams,
) -> None:
  """Checks if the quantization parameters are valid.

  A valid quantization params requires:
    1. scale and zero point either have the same shape or the zero point is a
    scalar.
    2. scale and zero point have the same rank as the tensor content (avoid
    ambiguous broadcasting).
    3. If `block_size` is non-zero, the blockwise dimension
    (`quantized_dimension`, or the last dimension for multi-axis
    `quantized_dimensions`) is divisible by `block_size`.

  Args:
    tensor_data: The tensor to be quantized.
    quantization_params: The quantization parameters.

  Returns:
    True if the quantization parameters are valid.
  """
  if (
      quantization_params.scale.shape != quantization_params.zero_point.shape
      and quantization_params.zero_point.size != 1
  ):
    raise ValueError(
        "scale and zero_point must have the same shape or zero_point must have"
        f" only one element. Got {quantization_params.scale.shape} and"
        f" {quantization_params.zero_point.shape}"
    )

  tensor_rank = tensor_data.ndim
  scale_rank = quantization_params.scale.ndim
  zero_point_rank = quantization_params.zero_point.ndim
  if tensor_rank != scale_rank or (tensor_rank != zero_point_rank):
    raise ValueError(
        f"Ranks of scales ({scale_rank}) and zps"
        f" ({zero_point_rank}) must be the same as the tensor rank"
        f" ({tensor_rank})."
    )
  if quantization_params.block_size != 0:
    if quantization_params.quantized_dimensions is not None:
      blockwise_dim = tensor_data.ndim - 1
    else:
      blockwise_dim = quantization_params.quantized_dimension
    if (
        tensor_data.shape[blockwise_dim]  # pyrefly: ignore[bad-index]
        % quantization_params.block_size
        != 0
    ):
      raise ValueError(
          # pyrefly: ignore[bad-index]
          "Tensor dimension must be divisible by block size. Got dimension:"
          f" {tensor_data.shape[blockwise_dim]} and"
          f" block size: {quantization_params.block_size}"
      )
