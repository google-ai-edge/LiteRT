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

"""Operators that move, reshape, gather or combine elements.

These operators keep element values (CUMSUM sums them) and work on any
plain element type: the result has the element type of the data operand.
Shape, permutation, bound and axis operands must be constants (the compiled
graph is statically shaped); `lowering` checks every result against the IR
tensor shapes.

Axes and constant parameters are taken as the IR states them: in NCHW
regions the layout pass has already rewritten them (`LayoutClass.AXIS`:
SLICE, STRIDED_SLICE, GATHER, CONCATENATION, PAD, PADV2, REVERSE_V2, CUMSUM,
TILE). Index-based and rank-changing operators (RESHAPE, TRANSPOSE, PACK,
UNPACK, BROADCAST_TO, GATHER_ND, EMBEDDING_LOOKUP, DYNAMIC_UPDATE_SLICE,
ONE_HOT) are layout boundaries (`LayoutClass.OPAQUE`).
"""

from collections.abc import Mapping, Sequence

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value


# ----------------------------------------------------------------- RESHAPE


def _reshape_target(
    ctx: LoweringContext, op: ir.Op, x: ir.Tensor, out: ir.Tensor
) -> list[int]:
  """Resolves RESHAPE's target shape (no `-1`).

  The target comes from a constant shape operand, else from
  `ReshapeOptions.new_shape`, else from the static output shape.

  Args:
    ctx: The lowering context.
    op: The `RESHAPE` operator.
    x: Input tensor of `op`.
    out: Output tensor of `op`.

  Returns:
    The resolved static target shape as a list of dimensions.
  """
  inputs = list(op.inputs)
  input_shape = common.shape(x)
  output_shape = common.shape(out)
  requested: list[int] | None = None
  if len(inputs) == 2 and inputs[1].is_constant:
    requested = common.constant_vector(ctx, op, 1, "RESHAPE shape").tolist()
  else:
    new_shape = getattr(common.options_of(op), "newShape", None)
    if new_shape is not None and np.size(new_shape) > 0:
      requested = [int(dim) for dim in new_shape]
  if requested is None:
    if lowering.is_static_shape(output_shape):
      return list(output_shape)
    raise UnsupportedConfigurationError(
        "RESHAPE requires a constant target shape (shape operand, options or"
        " a static output tensor)."
    )
  element_count = int(np.prod(input_shape, dtype=np.int64))
  if requested.count(-1) > 1 or any(dim < -1 for dim in requested):
    raise ValueError(
        f"RESHAPE: invalid target shape {requested}; dimensions must be"
        " non-negative with at most one -1."
    )
  if -1 in requested:
    known = int(
        np.prod([dim for dim in requested if dim != -1], dtype=np.int64)
    )
    if known == 0 or element_count % known:
      raise ValueError(
          f"RESHAPE: cannot infer -1 in {requested} for {element_count}"
          " elements."
      )
    requested[requested.index(-1)] = element_count // known
  if int(np.prod(requested, dtype=np.int64)) != element_count:
    raise ValueError(
        f"RESHAPE: target shape {requested} has"
        f" {int(np.prod(requested, dtype=np.int64))} elements but the input"
        f" has {element_count}."
    )
  if lowering.is_static_shape(output_shape) and tuple(requested) != tuple(
      output_shape
  ):
    raise ValueError(
        f"RESHAPE: target shape {requested} differs from the output tensor"
        f" shape {list(output_shape)}."
    )
  return requested


def translate_reshape(ctx: LoweringContext, op: ir.Op) -> Value:
  """RESHAPE to the shape operand, `new_shape` option or output shape."""
  x = common.check_inputs(ctx, op, 1, 2)[0]
  out = common.single_output(ctx, op)
  common.require_same_type("RESHAPE", [x, out])
  return common.reshape(ctx.value(x), _reshape_target(ctx, op, x, out))


# --------------------------------------------------------------- TRANSPOSE


def _check_transposed_quantization(
    x: ir.Tensor, out: ir.Tensor, perm: Sequence[int]
) -> None:
  """Checks that a quantized TRANSPOSE keeps its quantization parameters.

  Layout TRANSPOSEs may move quantized storage (e.g. at quantized graph
  ports); they must not requantize, and per-channel parameters follow the
  permuted axis.

  Args:
    x: Input tensor of `TRANSPOSE`.
    out: Output tensor of `TRANSPOSE`.
    perm: Normalized axis permutation.

  Raises:
    UnsupportedConfigurationError: If the parameters differ (requantizing
      needs an explicit QUANTIZE) or are block-wise.
  """

  def params(tensor: ir.Tensor) -> quantization.Params | None:
    return (
        quantization.params_of(tensor)
        if common.is_quantized_storage(tensor)
        else None
    )

  source, target = params(x), params(out)
  same = False
  if isinstance(source, quantization.QuantParams) and isinstance(
      target, quantization.QuantParams
  ):
    same = (
        np.array_equal(source.scales, target.scales)
        and np.array_equal(source.zero_points, target.zero_points)
        and (
            source.per_tensor
            or perm.index(source.quantized_dimension)
            == target.quantized_dimension
        )
    )
  if not same:
    raise UnsupportedConfigurationError(
        f"TRANSPOSE: {common.describe(x)} and {common.describe(out)} must"
        " carry the same per-tensor or per-channel quantization (per-channel"
        " parameters following the permutation); requantization must be an"
        " explicit QUANTIZE."
    )


def translate_transpose(ctx: LoweringContext, op: ir.Op) -> Value:
  """TRANSPOSE by a constant permutation, of any element type.

  Quantized storage is moved as is (the registration is natively quantized)
  provided input and output share their quantization.

  Args:
    ctx: The lowering context.
    op: The `TRANSPOSE` operator.

  Returns:
    The transposed value.
  """
  x, _ = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("TRANSPOSE", [x, out])
  rank = common.rank(x)
  perm = common.constant_vector(ctx, op, 1, "TRANSPOSE permutation")
  if perm.size != rank:
    raise ValueError(
        f"TRANSPOSE: the permutation has {perm.size} entries for an input of"
        f" rank {rank}."
    )
  perm = [common.normalize_axis("TRANSPOSE", int(axis), rank) for axis in perm]
  if sorted(perm) != list(range(rank)):
    raise ValueError(
        f"TRANSPOSE: {perm} is not a permutation of the {rank} input axes."
    )
  if common.is_quantized_storage(x) or common.is_quantized_storage(out):
    _check_transposed_quantization(x, out, perm)
  value = ctx.value(x)
  if perm == list(range(rank)):
    return value
  return ca.transpose(value, np.array(perm, dtype=np.uint32))


# ------------------------------------------------------------------- SLICE


def translate_slice(ctx: LoweringContext, op: ir.Op) -> Value:
  """SLICE with constant `size` and constant or dynamic `begin`."""
  x, begin_tensor, _ = common.check_inputs(ctx, op, 3)
  out = common.single_output(ctx, op)
  common.require_same_type("SLICE", [x, out])
  rank = common.rank(x)
  # TFLite decodes both bounds with the dtype of `begin`; `precision_pass` may
  # narrow `begin` (in `narrowable_inputs`) to INT16/INT8 while keeping `size`
  # in INT32/INT64.
  size_tensor = ctx.input_tensor(op, 2)
  if not common.is_integer(begin_tensor):
    raise ValueError(
        f"SLICE: begin {common.describe(begin_tensor)} must be an integer"
        f" tensor, got {common.type_name(begin_tensor)}."
    )
  if begin_tensor.element_type in common.INDEX_TYPES:
    common.require_type(
        "SLICE", size_tensor, (begin_tensor.element_type,), "size"
    )
  else:
    common.require_type("SLICE", size_tensor, common.INDEX_TYPES, "size")
  size = common.constant_vector(ctx, op, 2, "SLICE size")
  if size.size != rank:
    raise ValueError(
        f"SLICE: size must have one entry per input axis ({rank}),"
        f" got {size.size}."
    )
  shape = np.array(common.shape(x), dtype=np.int64)
  if begin_tensor.is_constant:
    begin = common.constant_vector(ctx, op, 1, "SLICE begin")
    if begin.size != rank:
      raise ValueError(
          f"SLICE: begin and size must have one entry per input axis ({rank}),"
          f" got {begin.size} and {size.size}."
      )
    end = np.where(size == -1, shape, begin + size)
    if (
        np.any(begin < 0)
        or np.any(end > shape)
        or np.any(end < begin)
        or np.any(size < -1)
    ):
      raise ValueError(
          f"SLICE: begin {begin.tolist()} and size {size.tolist()} are out of"
          f" range for shape {shape.tolist()}."
      )
    return ca.slice_(
        ctx.value(x),
        common.int32_vector(begin),
        common.int32_vector(end),
        common.int32_vector(np.ones(rank, dtype=np.int64)),
    )
  # Dynamic `begin` with static `size`: gather along each sliced axis so the
  # output shape remains statically known for CoreAI / ANE.
  if common.shape(begin_tensor) != (rank,):
    raise ValueError(
        f"SLICE: begin must have shape [{rank}], got"
        f" {list(common.shape(begin_tensor))}."
    )
  if np.any(size < 0) or np.any(size > shape):
    raise ValueError(
        "SLICE: dynamic begin requires non-negative static size within"
        f" {shape.tolist()}, got {size.tolist()}."
    )
  begin_i32 = _index_value(ctx, op, begin_tensor)
  result = ctx.value(x)
  for axis in range(rank):
    axis_size = int(size[axis])
    axis_dim = int(shape[axis])
    if axis_size == axis_dim:
      continue
    b_a = ca.slice_(
        begin_i32,
        common.int32_vector([axis]),
        common.int32_vector([axis + 1]),
        common.int32_vector([1]),
    )
    b_a = ca.broadcasting_minimum(
        ca.broadcasting_maximum(b_a, common.int32_vector([0])),
        common.int32_vector([axis_dim - axis_size]),
    )
    idx = ca.broadcasting_add(
        b_a, coreai_adapter.constant(np.arange(axis_size, dtype=np.int32))
    )
    if axis != 0:
      move_to_front = [axis, *range(axis), *range(axis + 1, rank)]
      result = ca.transpose(result, np.array(move_to_front, dtype=np.uint32))
    result = ca.gather_nd(result, common.reshape(idx, (axis_size, 1)))
    if axis != 0:
      restore_perm = [*range(1, axis + 1), 0, *range(axis + 1, rank)]
      result = ca.transpose(result, np.array(restore_perm, dtype=np.uint32))
  return result


def translate_strided_slice(ctx: LoweringContext, op: ir.Op) -> Value:
  """STRIDED_SLICE with constant `begin`, `end`, and positive `strides`."""
  x, _, _, _ = common.check_inputs(ctx, op, 4)
  out = common.single_output(ctx, op)
  common.require_same_type("STRIDED_SLICE", [x, out])
  begin_type = common.require_type(
      "STRIDED_SLICE", ctx.input_tensor(op, 1), common.INDEX_TYPES, "begin"
  )
  common.require_type(
      "STRIDED_SLICE", ctx.input_tensor(op, 2), (begin_type,), "end"
  )
  common.require_type(
      "STRIDED_SLICE", ctx.input_tensor(op, 3), (begin_type,), "strides"
  )
  begin_raw = common.constant_vector(ctx, op, 1, "STRIDED_SLICE begin")
  end_raw = common.constant_vector(ctx, op, 2, "STRIDED_SLICE end")
  strides_raw = common.constant_vector(ctx, op, 3, "STRIDED_SLICE strides")
  n_specs = begin_raw.size
  if end_raw.size != n_specs or strides_raw.size != n_specs:
    raise ValueError(
        f"STRIDED_SLICE: begin ({begin_raw.size}), end ({end_raw.size}), and"
        f" strides ({strides_raw.size}) must have the same length."
    )
  options = common.options_of(op)
  begin_mask = int(getattr(options, "beginMask", 0))
  end_mask = int(getattr(options, "endMask", 0))
  ellipsis_mask = int(getattr(options, "ellipsisMask", 0))
  new_axis_mask = int(getattr(options, "newAxisMask", 0))
  shrink_axis_mask = int(getattr(options, "shrinkAxisMask", 0))
  offset = bool(getattr(options, "offset", False))

  in_shape = common.shape(x)
  rank = len(in_shape)
  # Count ellipsis bits (at most one is valid in TFLite).
  ellipsis_indices = [i for i in range(n_specs) if (ellipsis_mask >> i) & 1]
  if len(ellipsis_indices) > 1:
    raise ValueError(
        f"STRIDED_SLICE: multiple ellipsis bits set in mask {ellipsis_mask}."
    )
  num_new_axes = sum(
      1
      for i in range(n_specs)
      if ((new_axis_mask >> i) & 1) and not ((ellipsis_mask >> i) & 1)
  )
  num_ellipsis = len(ellipsis_indices)
  ellipsis_span = rank - (n_specs - num_new_axes - num_ellipsis)
  if ellipsis_span < 0:
    raise ValueError(
        f"STRIDED_SLICE: {n_specs} slice specs exceed input rank {rank}."
    )

  starts = np.zeros(rank, dtype=np.int64)
  ends = np.array(in_shape, dtype=np.int64)
  steps = np.ones(rank, dtype=np.int64)
  out_dims: list[int] = []

  in_axis = 0
  for spec_i in range(n_specs):
    if (ellipsis_mask >> spec_i) & 1:
      out_dims.extend(in_shape[in_axis : in_axis + ellipsis_span])
      in_axis += ellipsis_span
      continue
    if (new_axis_mask >> spec_i) & 1:
      out_dims.append(1)
      continue
    if in_axis >= rank:
      raise ValueError(
          f"STRIDED_SLICE: spec {spec_i} exceeds input rank {rank}."
      )
    dim = in_shape[in_axis]
    step = int(strides_raw[spec_i])
    if step == 0:
      raise ValueError(
          f"STRIDED_SLICE: stride on axis {in_axis} must be non-zero."
      )
    if step < 0:
      raise UnsupportedConfigurationError(
          f"STRIDED_SLICE: negative stride {step} on axis {in_axis} is not"
          " supported."
      )
    is_shrink = bool((shrink_axis_mask >> spec_i) & 1)
    if is_shrink:
      b = int(begin_raw[spec_i])
      if b < 0:
        b += dim
      if b < 0 or b >= dim:
        raise ValueError(
            f"STRIDED_SLICE: shrink index {int(begin_raw[spec_i])} is out of"
            f" range for axis {in_axis} of size {dim}."
        )
      starts[in_axis] = b
      ends[in_axis] = b + 1
      steps[in_axis] = 1
    else:
      if (begin_mask >> spec_i) & 1:
        b = 0
      else:
        b = int(begin_raw[spec_i])
        if b < 0:
          b += dim
        b = max(0, min(b, dim))
      if (end_mask >> spec_i) & 1:
        e = dim
      else:
        e = int(end_raw[spec_i])
        if offset:
          e = b + e
        elif e < 0:
          e += dim
        e = max(b, min(e, dim))
      starts[in_axis] = b
      ends[in_axis] = e
      steps[in_axis] = step
      out_dims.append(int((e - b + step - 1) // step) if e > b else 0)
    in_axis += 1

  out_dims.extend(in_shape[in_axis:])
  out_shape = common.shape(out)
  if out_shape != tuple(out_dims):
    raise ValueError(
        f"STRIDED_SLICE: output shape {list(out_shape)} does not match"
        f" expected shape {out_dims}."
    )

  if rank > 0:
    result = ca.slice_(
        ctx.value(x),
        common.int32_vector(starts),
        common.int32_vector(ends),
        common.int32_vector(steps),
    )
  else:
    result = ctx.value(x)
  sliced_shape = tuple(
      int((ends[i] - starts[i] + steps[i] - 1) // steps[i])
      if ends[i] > starts[i]
      else 0
      for i in range(rank)
  )
  if sliced_shape != out_shape:
    result = common.reshape(result, out_shape)
  return result


# -------------------------------------------------- CONCATENATION and PACK


def _variadic_inputs(ctx: LoweringContext, op: ir.Op) -> list[ir.Tensor]:
  """Returns the inputs of a variadic operator, requiring at least one."""
  return common.check_inputs(ctx, op, 1, max(1, len(op.inputs)))


def _check_activation(ctx: LoweringContext, op: ir.Op, out: ir.Tensor) -> None:
  """Rejects fused activations on non-floating results."""
  if not common.is_floating(out):
    common.reject_activation(
        ctx, op, f"{common.type_name(out)} operands (floating point only)"
    )


_MAX_CONCAT_INPUTS = 8


def _tree_concat(axis: int, values: Sequence[Value]) -> Value:
  """Concatenates `values` in chunks of at most `_MAX_CONCAT_INPUTS`."""
  current = list(values)
  if len(current) == 1:
    return current[0]
  axis_scalar = np.array(axis, dtype=np.int32)
  while len(current) > _MAX_CONCAT_INPUTS:
    next_level: list[Value] = []
    for i in range(0, len(current), _MAX_CONCAT_INPUTS):
      chunk = current[i : i + _MAX_CONCAT_INPUTS]
      next_level.append(
          chunk[0] if len(chunk) == 1 else ca.concat(axis_scalar, chunk)
      )
    current = next_level
  return current[0] if len(current) == 1 else ca.concat(axis_scalar, current)


def translate_concatenation(ctx: LoweringContext, op: ir.Op) -> Value:
  """CONCATENATION along `ConcatenationOptions.axis`.

  The fused activation (floating results only) is applied by `lowering`.

  Args:
    ctx: The lowering context.
    op: The `CONCATENATION` operator.

  Returns:
    The concatenated value.
  """
  inputs = _variadic_inputs(ctx, op)
  out = common.single_output(ctx, op)
  common.require_same_type("CONCATENATION", [*inputs, out])
  _check_activation(ctx, op, out)
  rank = common.rank(out)
  axis = common.normalize_axis(
      "CONCATENATION", int(ctx.builtin_options(op).axis), rank
  )
  for tensor in inputs:
    if common.rank(tensor) != rank:
      raise ValueError(
          f"CONCATENATION: {common.describe(tensor)} has rank"
          f" {common.rank(tensor)}, expected {rank}."
      )
  values = [ctx.value(tensor) for tensor in inputs]
  return _tree_concat(axis, values)


def translate_pack(ctx: LoweringContext, op: ir.Op) -> Value:
  """PACK: stacks equally shaped inputs along a new axis."""
  inputs = _variadic_inputs(ctx, op)
  out = common.single_output(ctx, op)
  common.require_same_type("PACK", [*inputs, out])
  options = ctx.builtin_options(op)
  shape = common.shape(inputs[0])
  for tensor in inputs:
    if common.shape(tensor) != shape:
      raise ValueError(
          f"PACK: {common.describe(tensor)} has shape"
          f" {list(common.shape(tensor))}, expected {list(shape)}."
      )
  if int(options.valuesCount) != len(inputs):
    raise ValueError(
        f"PACK: values_count={options.valuesCount} but {len(inputs)} inputs"
        " are given."
    )
  axis = common.normalize_axis("PACK", int(options.axis), len(shape) + 1)
  expanded = [*shape[:axis], 1, *shape[axis:]]
  values = [common.reshape(ctx.value(tensor), expanded) for tensor in inputs]
  if len(values) == 1:
    return values[0]
  return _tree_concat(axis, values)


# ------------------------------------------------------------------ UNPACK


def translate_unpack(ctx: LoweringContext, op: ir.Op) -> list[Value]:
  """UNPACK: splits the input along an axis into `num` tensors."""
  (x,) = common.check_inputs(ctx, op, 1)
  outputs = list(op.outputs)
  common.require_same_type("UNPACK", [x, *outputs])
  options = ctx.builtin_options(op)
  shape = common.shape(x)
  rank = len(shape)
  if rank == 0:
    raise ValueError("UNPACK needs an input of rank one or more.")
  axis = common.normalize_axis("UNPACK", int(options.axis), rank)
  num = int(options.num)
  if num != shape[axis] or num != len(outputs):
    raise ValueError(
        f"UNPACK: num={num} must equal the size of axis {axis}"
        f" ({shape[axis]}) and the number of outputs ({len(outputs)})."
    )
  value = ctx.value(x)
  squeezed = [size for position, size in enumerate(shape) if position != axis]
  results = []
  for position in range(num):
    begin = [0] * rank
    end = list(shape)
    begin[axis] = position
    end[axis] = position + 1
    sliced = ca.slice_(
        value,
        common.int32_vector(begin),
        common.int32_vector(end),
        common.int32_vector([1] * rank),
    )
    results.append(common.reshape(sliced, squeezed))
  return results


# -------------------------------------------------------------- PAD / PADV2


def _pad_value(ctx: LoweringContext, op: ir.Op, value: Value) -> Value:
  """The scalar `value` is padded with, in `value`'s element type.

  PAD pads with zero. PADV2 pads with its constant `constant_values`, read
  on the host: it is a parameter operand whose storage the precision pass
  keeps, so a float32 or quantized fill value is converted here to the data
  operand's (possibly float16) element type.

  Args:
    ctx: The lowering context.
    op: The `PAD` or `PADV2` operator.
    value: Lowered data operand of `op`.

  Returns:
    A rank-0 constant in `value`'s element type holding the pad fill value.
  """
  name = ctx.op_name(op)
  dtype = dtypes.numpy_dtype_of(coreai_adapter.dtype_of(value))
  fill_tensor = ctx.optional_input_tensor(op, 2)
  if fill_tensor is None:
    return coreai_adapter.constant(np.zeros((), dtype=dtype))
  fill = ctx.required_constant(op, 2, f"{name} constant_values")
  if fill.size != 1:
    raise ValueError(
        f"{name}: constant_values must hold one value, got shape"
        f" {list(fill.shape)}."
    )
  params = quantization.params_of(fill_tensor)
  if params is not None and common.is_integer(fill_tensor):
    if dtype.kind != "f":
      raise UnsupportedConfigurationError(
          f"{name}: quantized constant_values ({common.describe(fill_tensor)})"
          " need a floating data operand."
      )
    fill = quantization.dequantize_array(fill, params, np.float32)
  elif (fill.dtype.kind == "f") != (dtype.kind == "f") or (
      (fill.dtype.kind == "b") != (dtype.kind == "b")
  ):
    raise ValueError(
        f"{name}: constant_values ({common.describe(fill_tensor)}) is"
        f" {common.type_name(fill_tensor)} but the data operand is {dtype}."
    )
  return coreai_adapter.constant(np.asarray(fill).reshape(()).astype(dtype))


def translate_pad(ctx: LoweringContext, op: ir.Op) -> Value:
  """PAD / PADV2 with constant paddings (and a constant fill value)."""
  name = ctx.op_name(op)
  # PADV2's constant_values is optional (zero when absent); PAD has none.
  x = common.check_inputs(ctx, op, 2, 3 if name == "PADV2" else 2)[0]
  out = common.single_output(ctx, op)
  common.require_same_type(name, [x, out])
  rank = common.rank(x)
  paddings = ctx.required_constant(op, 1, f"{name} paddings")
  if paddings.dtype.kind not in "iu":
    raise ValueError(
        f"{name}: paddings must be integers, got {paddings.dtype}."
    )
  paddings = np.asarray(paddings, dtype=np.int64)
  if paddings.shape != (rank, 2):
    raise ValueError(
        f"{name}: paddings must have shape ({rank}, 2), got"
        f" {list(paddings.shape)}."
    )
  if np.any(paddings < 0):
    raise ValueError(
        f"{name}: paddings must be non-negative, got {paddings.tolist()}."
    )
  value = ctx.value(x)
  return ca.pad(
      value,
      common.uint32_vector(paddings.reshape(-1)),
      _pad_value(ctx, op, value),
      "constant",
  )


# ------------------------------------------------------------ BROADCAST_TO


def translate_broadcast_to(ctx: LoweringContext, op: ir.Op) -> Value:
  """BROADCAST_TO a constant shape (the output tensor's static shape)."""
  x, _ = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("BROADCAST_TO", [x, out])
  output_shape = common.shape(out)
  requested = common.constant_vector(ctx, op, 1, "BROADCAST_TO shape")
  if tuple(requested.tolist()) != tuple(output_shape):
    raise ValueError(
        f"BROADCAST_TO: shape {requested.tolist()} does not match the output"
        f" shape {list(output_shape)}."
    )
  input_shape = common.shape(x)
  try:
    broadcast = np.broadcast_shapes(input_shape, output_shape)
  except ValueError:
    broadcast = None
  if broadcast != tuple(output_shape):
    raise ValueError(
        f"BROADCAST_TO: input shape {list(input_shape)} does not broadcast to"
        f" {list(output_shape)}."
    )
  value = ctx.value(x)
  if input_shape == tuple(output_shape):
    return value
  return ca.broadcast_to(value, np.array(output_shape, dtype=np.int64))


# ------------------------------------------- GATHER_ND and EMBEDDING_LOOKUP


def _index_value(ctx: LoweringContext, op: ir.Op, tensor: ir.Tensor) -> Value:
  """Returns an integer index operand as an `int32` value.

  INT64 indices are narrowed (they index statically shaped tensors, so their
  in-range values fit `int32`); narrower integers (narrowed constants) are
  widened.

  Args:
    ctx: The lowering context.
    op: The operator consuming `tensor`.
    tensor: Integer index tensor operand.

  Returns:
    The index operand as an `int32` `Value`.
  """
  if not common.is_integer(tensor):
    raise ValueError(
        f"{ctx.op_name(op)}: indices {common.describe(tensor)} must be an"
        f" integer tensor, got {common.type_name(tensor)}."
    )
  if tensor.element_type == ElementType.INT64:
    return common.cast_to(ctx.value(tensor), ElementType.INT32)
  return common.widened(ctx, op, tensor, ElementType.INT32)


def translate_gather_nd(ctx: LoweringContext, op: ir.Op) -> Value:
  """GATHER_ND (no batch dimensions)."""
  params, indices = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("GATHER_ND", [params, out])
  params_shape = common.shape(params)
  indices_shape = common.shape(indices)
  if not indices_shape or indices_shape[-1] > len(params_shape):
    raise ValueError(
        f"GATHER_ND: indices of shape {list(indices_shape)} must have a last"
        f" dimension of at most the params rank ({len(params_shape)})."
    )
  expected = (*indices_shape[:-1], *params_shape[indices_shape[-1] :])
  if common.shape(out) != expected:
    raise ValueError(
        f"GATHER_ND: output shape {list(common.shape(out))} does not match"
        f" the gathered shape {list(expected)}."
    )
  return ca.gather_nd(ctx.value(params), _index_value(ctx, op, indices))


def translate_gather(ctx: LoweringContext, op: ir.Op) -> Value:
  """GATHER along `GatherOptions.axis` (`batch_dims == 0`)."""
  params, indices = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("GATHER", [params, out])
  options = common.options_of(op)
  batch_dims = int(getattr(options, "batchDims", 0))
  if batch_dims != 0:
    raise UnsupportedConfigurationError(
        f"GATHER: batch_dims={batch_dims} is not supported (expected 0)."
    )
  params_shape = common.shape(params)
  if not params_shape:
    raise ValueError("GATHER needs a params tensor of rank one or more.")
  rank = len(params_shape)
  axis = common.normalize_axis("GATHER", int(getattr(options, "axis", 0)), rank)
  indices_shape = common.shape(indices)
  expected = (*params_shape[:axis], *indices_shape, *params_shape[axis + 1 :])
  if common.shape(out) != expected:
    raise ValueError(
        f"GATHER: output shape {list(common.shape(out))} does not match"
        f" expected shape {list(expected)}."
    )
  params_val = ctx.value(params)
  if axis != 0:
    move_to_front = [axis, *range(axis), *range(axis + 1, rank)]
    params_val = ca.transpose(
        params_val, np.array(move_to_front, dtype=np.uint32)
    )
  # CoreAI's `gather_nd` requires rank >= 2 indices; promote scalar `()`
  # indices to `(1, 1)` and squeeze the leading singleton afterwards.
  idx_shape = (*indices_shape, 1) if indices_shape else (1, 1)
  idx_val = common.reshape(_index_value(ctx, op, indices), idx_shape)
  gathered = ca.gather_nd(params_val, idx_val)
  if not indices_shape:
    gathered = common.reshape(
        gathered, (*params_shape[:axis], *params_shape[axis + 1 :])
    )
  elif axis != 0:
    k = len(indices_shape)
    restore_perm = [
        *range(k, k + axis),
        *range(k),
        *range(k + axis, k + rank - 1),
    ]
    gathered = ca.transpose(gathered, np.array(restore_perm, dtype=np.uint32))
  return gathered


# Float16 one-hot `EMBEDDING_LOOKUP` (`_one_hot_embedding_lookup`). Tables of
# more than `_FACTORED_LOOKUP_BLOCK` rows factor each row index `i` into
# `(i // 64, i % 64)`; with at most 2048 blocks every compared integer is exact
# in float16.
_FACTORED_LOOKUP_BLOCK = 64
_FACTORED_LOOKUP_MAX_BLOCKS = 2048
# On the Mac host CoreAI CPU runtime, a float16 `batch_matmul` contracting over
# more than 8192 elements returned all zeros.
_MAX_SINGLE_BMM_DEPTH = 8192
# Caps on the one-hot masks and on the (padded) table.
_MAX_FACTORED_LOOKUP_ELEMENTS = 32 * 1024 * 1024
_MAX_FACTORED_LOOKUP_TABLE_ELEMENTS = 16 * 1024 * 1024
# Cost gate of the `auto` choice: the one-hot lookup does
# `tokens * depth * width` multiply-adds where `gather_nd` copies
# `tokens * width` elements, so `auto` keeps it for tables of at most 16384
# rows that are short relative to the number of lookups (positional tables)
# and caps the work. Vocabulary tables use `gather_nd` at every length.
_MAX_ONE_HOT_LOOKUP_MACS = 1 << 34
_MAX_ONE_HOT_LOOKUP_DEPTH_PER_TOKEN = 32
_MAX_ONE_HOT_LOOKUP_AUTO_DEPTH = 16384


def _is_finite_quantized_constant(
    arr: np.ndarray,
    params: quantization.Params,
    element_type: ElementType,
    output_type: ElementType,
) -> bool:
  """Whether `quantization.dequantize` to `output_type` is finite in float16."""
  # Byte-wide, sub-byte and block-wise storage compute `(q - zero_point) *
  # scale` in `output_type`; wider storage computes in float32 and casts.
  if arr.size == 0:
    return True
  in_float16 = output_type == ElementType.FLOAT16 and (
      isinstance(params, quantization.BlockwiseParams)
      or dtypes.is_sub_byte(element_type)
      or dtypes.numpy_dtype(element_type).itemsize == 1
  )
  if in_float16 and not dtypes.all_finite_in_float16(params.scales):
    return False
  compute = np.float16 if in_float16 else np.float32
  if isinstance(params, quantization.BlockwiseParams):
    scales, zps = params.shaped(arr.shape)
    blocks = arr.reshape(*scales.shape, params.block_size)
    lo_q, hi_q = blocks.min(axis=-1), blocks.max(axis=-1)
  elif params.per_tensor:
    scales, zps = params.scales[:1], params.zero_points[:1]
    lo_q, hi_q = arr.min(keepdims=True), arr.max(keepdims=True)
  else:
    params.check_shape(arr.shape)
    axes = tuple(i for i in range(arr.ndim) if i != params.quantized_dimension)
    scales, zps = params.scales, params.zero_points
    lo_q, hi_q = arr.min(axis=axes), arr.max(axis=axes)
  scales, zps = scales.astype(compute), zps.astype(compute)
  with np.errstate(over="ignore", invalid="ignore"):
    lo = (lo_q.astype(compute) - zps) * scales
    hi = (hi_q.astype(compute) - zps) * scales
  return dtypes.all_finite_in_float16(lo) and dtypes.all_finite_in_float16(hi)


def _is_finite_constant(ctx: LoweringContext, tensor: ir.Tensor) -> bool:
  """Whether `tensor` is backed by a constant with finite float16 values."""
  cur = tensor
  dequantize_out_type: ElementType | None = None
  for _ in range(4):
    arr = ctx.constant(cur)
    if arr is not None:
      if common.is_quantized_storage(cur):
        if dequantize_out_type not in (
            ElementType.FLOAT16,
            ElementType.FLOAT32,
        ):
          return False
        try:
          params = quantization.params_from(cur.quantization)
          if params is not None:
            return _is_finite_quantized_constant(
                arr, params, cur.element_type, dequantize_out_type
            )
        except (ValueError, quantization.UnsupportedQuantizationError):
          return False
      return dtypes.all_finite_in_float16(arr)
    op = cur.defining_op
    if op is None:
      return False
    if op.code == ir.OpCode.RESHAPE:
      cur = op.inputs[0]
    elif op.code == ir.OpCode.CAST:
      # Only walk casts into float16/float32; integer casts (e.g.
      # INT16(-1) -> UINT16 -> FLOAT16) can wrap values out of float16 range.
      if op.outputs[0].element_type not in (
          ElementType.FLOAT16,
          ElementType.FLOAT32,
      ):
        return False
      cur = op.inputs[0]
    elif op.code == ir.OpCode.DEQUANTIZE:
      if dequantize_out_type is not None:
        return False
      dequantize_out_type = op.outputs[0].element_type
      cur = op.inputs[0]
    else:
      return False
  return False


def _clamped_lookup_indices(
    ctx: LoweringContext, op: ir.Op, lookups: ir.Tensor, depth: int
) -> Value:
  """Clamps 1-D integer `lookups` to `[0, depth - 1]` in full width as int32."""
  if not common.is_integer(lookups):
    raise ValueError(
        f"{ctx.op_name(op)}: indices {common.describe(lookups)} must be an"
        f" integer tensor, got {common.type_name(lookups)}."
    )
  index_type = (
      ElementType.INT64
      if lookups.element_type == ElementType.INT64
      else ElementType.INT32
  )
  index_dtype = dtypes.numpy_dtype(index_type)
  widened = common.widened(ctx, op, lookups, index_type)
  clamped = ca.broadcasting_maximum(
      ca.broadcasting_minimum(
          widened,
          coreai_adapter.constant(np.array([depth - 1], dtype=index_dtype)),
      ),
      coreai_adapter.constant(np.array([0], dtype=index_dtype)),
  )
  return common.cast_to(clamped, ElementType.INT32)


def _factored_lookup_padded_depth(depth: int) -> int:
  """One-hot length for `depth` rows: whole blocks above one block."""
  block = _FACTORED_LOOKUP_BLOCK
  return depth if depth <= block else (depth + block - 1) // block * block


def _one_hot_mask(index: Value, start: int, end: int) -> Value:
  """Float16 `[T, end - start]` mask of `index [T, 1] == start..end - 1`."""
  iota = coreai_adapter.constant(
      np.arange(start, end, dtype=np.float16).reshape(1, -1)
  )
  return common.cast_to(
      ca.broadcasting_equal(common.cast_to(index, ElementType.FLOAT16), iota),
      ElementType.FLOAT16,
  )


def _slice_2d(value: Value, begin: Sequence[int], end: Sequence[int]) -> Value:
  return ca.slice_(
      value,
      common.int32_vector(begin),
      common.int32_vector(end),
      common.int32_vector([1, 1]),
  )


def _one_hot_embedding_lookup(
    table: Value, idx_1d: Value, num_tokens: int, depth: int, width: int
) -> Value:
  """Gathers rows of `table [depth, width]` with float16 one-hot matmuls."""
  # `idx_1d` holds `num_tokens` int32 indices clamped to `[0, depth - 1]`. Up
  # to 64 rows use one mask. Deeper tables use the outer product of `i // 64`
  # and `i % 64` masks (a one-level mask over 2048 rows selected wrong rows on
  # h16s NE), over chunks of at most `_MAX_SINGLE_BMM_DEPTH` rows whose
  # products are added. Every product is a rank-2 `batch_matmul`: rank-3
  # returned wrong columns for large outputs on h16s NE.
  block = _FACTORED_LOOKUP_BLOCK
  idx = common.reshape(idx_1d, [num_tokens, 1])
  if depth <= block:
    return ca.broadcasting_batch_matmul(_one_hot_mask(idx, 0, depth), table)
  num_blocks = _factored_lookup_padded_depth(depth) // block
  block_const = coreai_adapter.constant(np.full((1, 1), block, dtype=np.int32))
  q_i = ca.broadcasting_floor_divide(idx, block_const)
  r_i = ca.broadcasting_sub(idx, ca.broadcasting_mul(q_i, block_const))
  q_f16 = common.cast_to(q_i, ElementType.FLOAT16)
  m_lo = common.reshape(_one_hot_mask(r_i, 0, block), [num_tokens, 1, block])
  chunk_blocks = _MAX_SINGLE_BMM_DEPTH // block
  result = None
  for first in range(0, num_blocks, chunk_blocks):
    end = min(first + chunk_blocks, num_blocks)
    first_row, rows = first * block, min(end * block, depth) - first * block
    m_hi = _one_hot_mask(q_f16, first, end)
    m_hi = common.reshape(m_hi, [num_tokens, end - first, 1])
    one_hot = common.reshape(
        ca.broadcasting_mul(m_hi, m_lo), [num_tokens, (end - first) * block]
    )
    if rows != (end - first) * block:
      one_hot = _slice_2d(one_hot, [0, 0], [num_tokens, rows])
    chunk = table
    if rows != depth:
      chunk = _slice_2d(table, [first_row, 0], [first_row + rows, width])
    partial = ca.broadcasting_batch_matmul(one_hot, chunk)
    result = partial if result is None else ca.broadcasting_add(result, partial)
  assert result is not None
  return result


def _use_one_hot_lookup(
    ctx: LoweringContext, table: ir.Tensor, out: ir.Tensor, num_tokens: int
) -> bool:
  """Whether `EMBEDDING_LOOKUP` uses `_one_hot_embedding_lookup`."""
  # Choice `gather` never, `one_hot` whenever exact (finite rank-2 float16
  # constant table within caps), `auto` also needs non-GPU and the cost gate.
  choice = ctx.options.lowering("EMBEDDING_LOOKUP")
  if (
      choice == "gather"
      or common.rank(table) != 2
      or out.element_type != ElementType.FLOAT16
  ):
    return False
  depth, width = common.shape(table)
  padded_depth = _factored_lookup_padded_depth(depth)
  if not (
      num_tokens > 0
      and 0 < depth <= _FACTORED_LOOKUP_BLOCK * _FACTORED_LOOKUP_MAX_BLOCKS
      and width > 0
      and padded_depth * width <= _MAX_FACTORED_LOOKUP_TABLE_ELEMENTS
      and num_tokens * padded_depth <= _MAX_FACTORED_LOOKUP_ELEMENTS
  ):
    return False
  if choice == "auto" and (
      ctx.options.compute_unit is options_lib.ComputeUnit.GPU
      or depth > _MAX_ONE_HOT_LOOKUP_AUTO_DEPTH
      or depth > _MAX_ONE_HOT_LOOKUP_DEPTH_PER_TOKEN * num_tokens
      or num_tokens * depth * width > _MAX_ONE_HOT_LOOKUP_MACS
  ):
    return False
  return _is_finite_constant(ctx, table)


def translate_embedding_lookup(ctx: LoweringContext, op: ir.Op) -> Value:
  """EMBEDDING_LOOKUP: rows of the table selected by `lookups`.

  Every path first clamps `lookups` to `[0, depth - 1]`. Float16 constant
  tables may use one-hot `batch_matmul`s instead of `gather_nd`
  (`_use_one_hot_lookup`).

  Hybrid lookups (quantized table, floating output) arrive with an explicit
  DEQUANTIZE in front of the table, so the whole table is dequantized before
  the gather (rather than only the gathered rows).

  Args:
    ctx: The lowering context.
    op: The `EMBEDDING_LOOKUP` operator.

  Returns:
    The gathered embedding rows.
  """
  lookups, table = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("EMBEDDING_LOOKUP", [table, out])
  if common.rank(lookups) != 1 or common.rank(table) < 2:
    raise ValueError(
        "EMBEDDING_LOOKUP expects rank-one lookups and a table of rank at"
        f" least two, got ranks {common.rank(lookups)} and"
        f" {common.rank(table)}."
    )
  num_tokens, depth = common.shape(lookups)[0], common.shape(table)[0]
  expected = (num_tokens, *common.shape(table)[1:])
  if common.shape(out) != expected:
    raise ValueError(
        f"EMBEDDING_LOOKUP: output shape {list(common.shape(out))} does not"
        f" match the gathered shape {list(expected)}."
    )
  if depth <= 0:
    raise ValueError(
        "EMBEDDING_LOOKUP: table must have at least one row, got shape"
        f" {list(common.shape(table))}."
    )
  idx_1d = _clamped_lookup_indices(ctx, op, lookups, depth)
  if _use_one_hot_lookup(ctx, table, out, num_tokens):
    return _one_hot_embedding_lookup(
        ctx.value(table), idx_1d, num_tokens, depth, common.shape(table)[1]
    )
  indices = common.reshape(idx_1d, [num_tokens, 1])
  return ca.gather_nd(ctx.value(table), indices)


# ---------------------------------------------------- DYNAMIC_UPDATE_SLICE


def _try_static_int_vector(tensor: ir.Tensor) -> list[int] | None:
  """Returns a 1-D int list if `tensor` is a constant or `PACK` of constants."""
  if tensor.is_constant:
    return [int(v) for v in dtypes.constant_array(tensor).reshape(-1).tolist()]
  producer = tensor.defining_op
  if (
      producer is not None
      and producer.code == ir.OpCode.PACK
      and int(getattr(common.options_of(producer), "axis", 0)) == 0
      and producer.inputs
      and all(
          inp.is_constant and common.rank(inp) == 0 for inp in producer.inputs
      )
  ):
    return [int(dtypes.constant_array(inp).item()) for inp in producer.inputs]
  return None


def translate_dynamic_update_slice(ctx: LoweringContext, op: ir.Op) -> Value:
  """DYNAMIC_UPDATE_SLICE with TFLite's clamped start indices."""
  operand, update, start = common.check_inputs(ctx, op, 3)
  out = common.single_output(ctx, op)
  common.require_same_type("DYNAMIC_UPDATE_SLICE", [operand, update, out])
  operand_shape = common.shape(operand)
  update_shape = common.shape(update)
  rank = len(operand_shape)
  if (
      not rank
      or len(update_shape) != rank
      or any(
          size < 0 or size > limit
          for size, limit in zip(update_shape, operand_shape)
      )
  ):
    raise ValueError(
        f"DYNAMIC_UPDATE_SLICE: update shape {list(update_shape)} does not"
        f" fit the operand shape {list(operand_shape)}."
    )
  updated_axes = [
      i for i, (u, n) in enumerate(zip(update_shape, operand_shape)) if u < n
  ]
  is_fp16_start = (
      start.element_type == ElementType.FLOAT16
      and common.shape(start) == (rank,)
      and operand.element_type == ElementType.FLOAT16
      and all(update_shape[i] == 1 for i in updated_axes)
      and all(s > 0 for s in update_shape)
      and all(operand_shape[i] <= 2048 for i in updated_axes)
  )
  if not is_fp16_start and (
      not common.is_integer(start) or common.shape(start) != (rank,)
  ):
    raise ValueError(
        "DYNAMIC_UPDATE_SLICE: start_indices must be an integer vector with"
        f" one entry per axis ({rank}), got {common.type_name(start)} of shape"
        f" {list(common.shape(start))}."
    )
  if not updated_axes:
    return ctx.value(update)
  if is_fp16_start:
    upper_f16 = coreai_adapter.constant(
        (
            np.array(operand_shape, np.int64) - np.array(update_shape, np.int64)
        ).astype(np.float16)
    )
    begin_f16 = ca.broadcasting_minimum(
        ca.broadcasting_maximum(
            ctx.value(start),
            coreai_adapter.constant(np.array(0.0, dtype=np.float16)),
        ),
        upper_f16,
    )
    mask: Value | None = None
    for axis in updated_axes:
      dim = operand_shape[axis]
      idx = ca.slice_(
          begin_f16,
          common.int32_vector([axis]),
          common.int32_vector([axis + 1]),
          common.int32_vector([1]),
      )
      idx = common.reshape(idx, (1,) * rank)
      iota_shape = tuple(dim if j == axis else 1 for j in range(rank))
      iota = coreai_adapter.constant(
          np.arange(dim, dtype=np.float16).reshape(iota_shape)
      )
      axis_mask = ca.broadcasting_equal(iota, idx)
      mask = axis_mask if mask is None else ca.broadcasting_and(mask, axis_mask)
    assert mask is not None
    return ca.broadcasting_where(mask, ctx.value(update), ctx.value(operand))
  # When `start_indices` is statically known and only a single axis is updated,
  # lower directly to static `slice_` + `concat`. This avoids runtime index
  # math and constant-folded boolean `broadcasting_where` masks that trigger
  # `ANECCompileOffline` failures on ANE.
  static_starts = _try_static_int_vector(start)
  if (
      static_starts is not None
      and len(static_starts) == rank
      and len(updated_axes) == 1
  ):
    axis = updated_axes[0]
    dim = operand_shape[axis]
    upd_dim = update_shape[axis]
    pos = max(0, min(static_starts[axis], dim - upd_dim))
    if upd_dim == 0:
      return ctx.value(operand)
    operand_val = ctx.value(operand)
    parts: list[Value] = []
    steps = common.int32_vector([1] * rank)
    if pos > 0:
      end_before = list(operand_shape)
      end_before[axis] = pos
      parts.append(
          ca.slice_(
              operand_val,
              common.int32_vector([0] * rank),
              common.int32_vector(end_before),
              steps,
          )
      )
    parts.append(ctx.value(update))
    if pos + upd_dim < dim:
      begin_after = [0] * rank
      begin_after[axis] = pos + upd_dim
      parts.append(
          ca.slice_(
              operand_val,
              common.int32_vector(begin_after),
              common.int32_vector(operand_shape),
              steps,
          )
      )
    if len(parts) == 1:
      return parts[0]
    return ca.concat(np.array(axis, dtype=np.int32), parts)
  # Clamp in the declared index width (INT64, or INT32 for narrower types)
  # before narrowing to int32, so large INT64 indices keep TFLite's clamped
  # semantics instead of overflowing.
  index_type = (
      ElementType.INT64
      if start.element_type == ElementType.INT64
      else ElementType.INT32
  )
  index_dtype = dtypes.numpy_dtype(index_type)
  upper = coreai_adapter.constant(
      np.array(operand_shape, index_dtype) - np.array(update_shape, index_dtype)
  )
  begin = ca.broadcasting_minimum(
      ca.broadcasting_maximum(
          common.widened(ctx, op, start, index_type),
          coreai_adapter.constant(np.array(0, dtype=index_dtype)),
      ),
      upper,
  )
  begin = common.cast_to(begin, ElementType.INT32)
  # When every updated axis writes a single slice (`update_shape[axis] == 1`),
  # lower via `broadcasting_equal` + `broadcasting_where` instead of
  # `slice_update` (`mps.strided_slice_update` is unsupported on ANE and forces
  # every KV-cache update out of ANE regions onto GPU).
  if all(update_shape[i] == 1 for i in updated_axes) and all(
      s > 0 for s in update_shape
  ):
    mask: Value | None = None
    for axis in updated_axes:
      dim = operand_shape[axis]
      idx = ca.slice_(
          begin,
          common.int32_vector([axis]),
          common.int32_vector([axis + 1]),
          common.int32_vector([1]),
      )
      idx = common.reshape(idx, (1,) * rank)
      if dim <= 2048 and operand.element_type == ElementType.FLOAT16:
        # Every integer in [0, 2048] is exact in float16; matching
        # `_one_hot_mask` avoids introducing `INT16` comparisons inside FP16 ANE
        # regions.
        cmp_type = ElementType.FLOAT16
        cmp_dtype = np.float16
      elif dim <= 32767:
        cmp_type = ElementType.INT16
        cmp_dtype = np.int16
      else:
        cmp_type = ElementType.INT32
        cmp_dtype = np.int32
      idx = common.cast_to(idx, cmp_type)
      iota_shape = tuple(dim if j == axis else 1 for j in range(rank))
      iota = coreai_adapter.constant(
          np.arange(dim, dtype=cmp_dtype).reshape(iota_shape)
      )
      axis_mask = ca.broadcasting_equal(iota, idx)
      mask = axis_mask if mask is None else ca.broadcasting_and(mask, axis_mask)
    assert mask is not None
    return ca.broadcasting_where(mask, ctx.value(update), ctx.value(operand))

  end = ca.broadcasting_add(begin, common.int32_vector(update_shape))
  return ca.slice_update(
      ctx.value(operand),
      begin,
      end,
      common.int32_vector([1] * rank),
      ctx.value(update),
  )


# --------------------------------------------------- REVERSE_V2 and CUMSUM


def translate_reverse_v2(ctx: LoweringContext, op: ir.Op) -> Value:
  """REVERSE_V2 along constant `axis`."""
  x, axis_tensor = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("REVERSE_V2", [x, out])
  common.require_type("REVERSE_V2", axis_tensor, common.INDEX_TYPES, "axis")
  if common.rank(axis_tensor) > 1:
    raise ValueError(
        f"REVERSE_V2: axis {common.describe(axis_tensor)} must be a 1-D"
        f" tensor, got shape {list(common.shape(axis_tensor))}."
    )
  rank = common.rank(x)
  raw_axes = common.constant_vector(ctx, op, 1, "REVERSE_V2 axis")
  axes = [
      common.normalize_axis("REVERSE_V2", int(axis), rank) for axis in raw_axes
  ]
  if len(set(axes)) != len(axes):
    raise ValueError(
        f"REVERSE_V2: duplicate axes in {raw_axes.tolist()} for rank {rank}."
    )
  value = ctx.value(x)
  if not axes:
    return value
  return ca.reverse(value, common.int32_vector(axes))


def translate_cumsum(ctx: LoweringContext, op: ir.Op) -> Value:
  """CUMSUM along a constant axis, with `exclusive` and `reverse` options."""
  x, _ = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("CUMSUM", [x, out])
  if not (common.is_floating(x) or common.is_integer(x)):
    raise UnsupportedConfigurationError(
        f"CUMSUM on {common.type_name(x)} tensors is not supported."
    )
  options = common.options_of(op)
  exclusive = bool(getattr(options, "exclusive", False))
  reverse = bool(getattr(options, "reverse", False))
  shape = common.shape(x)
  rank = len(shape)
  if rank == 0:
    raise ValueError("CUMSUM needs an input of rank one or more.")
  axis = common.normalize_axis(
      "CUMSUM", common.constant_scalar(ctx, op, 1, "CUMSUM axis"), rank
  )
  value = ctx.value(x)
  result = ca.scan(
      value,
      np.array(axis, dtype=np.uint32),
      np.array(reverse, dtype=np.bool_),
      "sum",
  )
  if exclusive:
    # Shift the inclusive sums by one along the axis, filling with zero.
    begin = [0] * rank
    end = list(shape)
    paddings = [0] * (2 * rank)
    if reverse:
      begin[axis] = 1
      paddings[2 * axis + 1] = 1
    else:
      end[axis] = shape[axis] - 1
      paddings[2 * axis] = 1
    result = ca.pad(
        ca.slice_(
            result,
            common.int32_vector(begin),
            common.int32_vector(end),
            common.int32_vector([1] * rank),
        ),
        common.uint32_vector(paddings),
        common.scalar_like(result, 0),
        "constant",
    )
  return result


# -------------------------------------------------------- TILE and ONE_HOT


def translate_tile(ctx: LoweringContext, op: ir.Op) -> Value:
  """TILE along constant `multiples`."""
  x, multiples_tensor = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type("TILE", [x, out])
  common.require_type("TILE", multiples_tensor, common.INDEX_TYPES, "multiples")
  rank = common.rank(x)
  if rank == 0:
    raise ValueError("TILE needs an input of rank one or more.")
  if common.shape(multiples_tensor) != (rank,):
    raise ValueError(
        f"TILE: multiples {common.describe(multiples_tensor)} must be a 1-D"
        f" tensor of length {rank}, got shape"
        f" {list(common.shape(multiples_tensor))}."
    )
  multiples = [
      int(m) for m in common.constant_vector(ctx, op, 1, "TILE multiples")
  ]
  if any(m <= 0 for m in multiples):
    raise ValueError(f"TILE: multiples must be positive, got {multiples}.")
  value = ctx.value(x)
  if all(m == 1 for m in multiples):
    return value
  return ca.tile(value, common.uint32_vector(multiples))


def translate_one_hot(ctx: LoweringContext, op: ir.Op) -> Value:
  """ONE_HOT encoding of integer `indices` along `OneHotOptions.axis`."""
  indices, depth_tensor, on_value, off_value = common.check_inputs(ctx, op, 4)
  out = common.single_output(ctx, op)
  idx_type = common.require_type(
      "ONE_HOT", indices, common.INDEX_TYPES, "indices"
  )
  common.require_type("ONE_HOT", depth_tensor, (ElementType.INT32,), "depth")
  if common.shape(depth_tensor):
    raise ValueError(
        f"ONE_HOT: depth {common.describe(depth_tensor)} must be a scalar, got"
        f" shape {list(common.shape(depth_tensor))}."
    )
  depth = common.constant_scalar(ctx, op, 1, "ONE_HOT depth")
  if depth <= 0:
    raise ValueError(f"ONE_HOT: depth must be positive, got {depth}.")
  common.require_same_type("ONE_HOT", [on_value, off_value, out])
  element_type = ElementType(out.element_type)
  for role, tensor in (("on_value", on_value), ("off_value", off_value)):
    if common.shape(tensor):
      raise ValueError(
          f"ONE_HOT: {role} {common.describe(tensor)} must be a scalar, got"
          f" shape {list(common.shape(tensor))}."
      )
  raw_axis = int(getattr(common.options_of(op), "axis", -1))
  indices_shape = common.shape(indices)
  out_rank = len(indices_shape) + 1
  axis = common.normalize_axis("ONE_HOT", raw_axis, out_rank)
  expected_shape = (*indices_shape[:axis], depth, *indices_shape[axis:])
  if common.shape(out) != expected_shape:
    raise ValueError(
        f"ONE_HOT: output shape {list(common.shape(out))} does not match"
        f" expected shape {list(expected_shape)}."
    )
  idx_expanded = (*indices_shape[:axis], 1, *indices_shape[axis:])
  idx_val = common.reshape(ctx.value(indices), idx_expanded)
  iota_shape = tuple(depth if i == axis else 1 for i in range(out_rank))
  iota = coreai_adapter.constant(
      np.arange(depth, dtype=dtypes.numpy_dtype(idx_type)).reshape(iota_shape)
  )
  mask = ca.broadcasting_equal(idx_val, iota)
  on_arr = ctx.constant(on_value)
  off_arr = ctx.constant(off_value)
  if (
      not common.is_bool(out)
      and on_arr is not None
      and off_arr is not None
      and on_arr.item() == 1
      and off_arr.item() == 0
  ):
    return common.cast_to(mask, element_type)
  return ca.broadcasting_where(mask, ctx.value(on_value), ctx.value(off_value))


# ---------------------------------------------------------------- registry


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "RESHAPE": common.register(
        translate_reshape, layout_class=LayoutClass.OPAQUE
    ),
    # Layout TRANSPOSEs may carry quantized storage (e.g. at quantized ports).
    "TRANSPOSE": common.register(
        translate_transpose,
        layout_class=LayoutClass.OPAQUE,
        parameter_inputs=(1,),
        natively_quantized=True,
    ),
    "SLICE": common.register(
        translate_slice,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(2,),
        narrowable_inputs=(1,),
    ),
    "STRIDED_SLICE": common.register(
        translate_strided_slice,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1, 2, 3),
    ),
    "CONCATENATION": common.register(
        translate_concatenation, layout_class=LayoutClass.AXIS
    ),
    "PACK": common.register(translate_pack, layout_class=LayoutClass.OPAQUE),
    "UNPACK": common.register(
        translate_unpack, layout_class=LayoutClass.OPAQUE
    ),
    "PAD": common.register(
        translate_pad, layout_class=LayoutClass.AXIS, parameter_inputs=(1,)
    ),
    "PADV2": common.register(
        translate_pad,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1, 2),
    ),
    "BROADCAST_TO": common.register(
        translate_broadcast_to,
        layout_class=LayoutClass.OPAQUE,
        parameter_inputs=(1,),
    ),
    "GATHER": common.register(
        translate_gather,
        layout_class=LayoutClass.AXIS,
        narrowable_inputs=(1,),
    ),
    "GATHER_ND": common.register(
        translate_gather_nd,
        layout_class=LayoutClass.OPAQUE,
        narrowable_inputs=(1,),
    ),
    "EMBEDDING_LOOKUP": common.register(
        translate_embedding_lookup,
        layout_class=LayoutClass.OPAQUE,
        narrowable_inputs=(0,),
    ),
    "DYNAMIC_UPDATE_SLICE": common.register(
        translate_dynamic_update_slice,
        layout_class=LayoutClass.OPAQUE,
        narrowable_inputs=(2,),
    ),
    "REVERSE_V2": common.register(
        translate_reverse_v2,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "CUMSUM": common.register(
        translate_cumsum,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "TILE": common.register(
        translate_tile,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "ONE_HOT": common.register(
        translate_one_hot,
        layout_class=LayoutClass.OPAQUE,
        parameter_inputs=(1,),
    ),
}
