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

"""Reduction operators for the Apple CoreAI compiler.

Covers SUM, MEAN, REDUCE_MAX, REDUCE_MIN, REDUCE_PROD, REDUCE_ALL, REDUCE_ANY,
ARG_MAX, and TOPK_V2. CoreAI reductions keep the reduced axes as singleton
dimensions (pinned by the tests of this module); unless `keep_dims` is set, the
result is reshaped to the output shape afterwards. Axes are taken as the IR
states them (the layout pass rewrites them inside NCHW regions); TOPK_V2 is
`LayoutClass.OPAQUE` because it operates on the implicit last axis.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ca = coreai_adapter.ca
ElementType = ir.ElementType
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value

_ReduceFn = Callable[[Value, Value], Value]

# `ArgMaxOptions.output_type` is a TFLite `TensorType`; its schema default
# (FLOAT32) is never a valid ARG_MAX output type and means "not set".
_TFLITE_INDEX_TYPES: Mapping[int, ElementType] = {
    schema_fb.TensorType.INT32: ElementType.INT32,
    schema_fb.TensorType.INT64: ElementType.INT64,
}
# TFLite's TOPK_V2 accepts INT16, INT32, or INT64 for `k` and `indices`.
_TOPK_INDEX_TYPES = frozenset(
    {ElementType.INT16, ElementType.INT32, ElementType.INT64}
)
_TFLITE_FLOAT32 = schema_fb.TensorType.FLOAT32
_TFLITE_TYPE_NAMES: Mapping[int, str] = {
    value: name
    for name, value in vars(schema_fb.TensorType).items()
    if isinstance(value, int) and not name.startswith("_")
}


def _squeezed_shape(shape: tuple[int, ...], axes: list[int]) -> list[int]:
  return [size for position, size in enumerate(shape) if position not in axes]


def _reduce(
    ctx: LoweringContext,
    op: ir.Op,
    reduce_fn: _ReduceFn,
    *,
    integer_capable: bool = False,
    bool_only: bool = False,
) -> Value:
  """Lowers a reduction operator over constant axes."""
  name = ctx.op_name(op)
  x, _ = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  element_type = common.require_same_type(name, [x, out])
  if bool_only:
    if not common.is_bool(x):
      raise UnsupportedConfigurationError(
          f"{name} on {ElementType(element_type).name} tensors is not supported"
          " (it computes on BOOL tensors only)."
      )
  elif not common.is_floating(x) and not (
      integer_capable and common.is_integer(x)
  ):
    raise UnsupportedConfigurationError(
        f"{name} on {ElementType(element_type).name} tensors is not supported"
        " (CoreAI computes it in"
        f" {'integer or ' if integer_capable else ''}floating point only)."
    )
  keep_dims = bool(getattr(common.options_of(op), "keepDims", False))
  shape = common.shape(x)
  # TFLite's reducers read their axes as INT32 only.
  common.require_type(
      name, ctx.input_tensor(op, 1), (ElementType.INT32,), "axes"
  )
  axes = sorted({
      common.normalize_axis(name, int(axis), len(shape))
      for axis in common.constant_vector(ctx, op, 1, f"{name} axes")
  })
  value = ctx.value(x)
  if axes:
    value = reduce_fn(value, common.int32_vector(axes))
  if keep_dims:
    return value
  return common.reshape(value, _squeezed_shape(shape, axes))


def translate_sum(ctx: LoweringContext, op: ir.Op) -> Value:
  """SUM over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(ctx, op, ca.reduce_sum, integer_capable=True)


def translate_mean(ctx: LoweringContext, op: ir.Op) -> Value:
  """MEAN over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(ctx, op, ca.reduce_mean, integer_capable=False)


def translate_reduce_max(ctx: LoweringContext, op: ir.Op) -> Value:
  """REDUCE_MAX over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(ctx, op, ca.reduce_max, integer_capable=True)


def translate_reduce_min(ctx: LoweringContext, op: ir.Op) -> Value:
  """REDUCE_MIN over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(ctx, op, ca.reduce_min, integer_capable=True)


def translate_reduce_prod(ctx: LoweringContext, op: ir.Op) -> Value:
  """REDUCE_PROD over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(ctx, op, ca.reduce_product, integer_capable=True)


def _bool_reduce_via_fp16(
    reduce_fn: _ReduceFn, value: Value, axes: Value
) -> Value:
  """Reduces a boolean tensor via float16 to avoid i1 reductions on ANE."""
  reduced = reduce_fn(common.cast_to(value, ElementType.FLOAT16), axes)
  return ca.broadcasting_greater(
      reduced, coreai_adapter.constant(np.array(0.5, dtype=np.float16))
  )


def translate_reduce_all(ctx: LoweringContext, op: ir.Op) -> Value:
  """REDUCE_ALL over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(
      ctx,
      op,
      lambda value, axes: _bool_reduce_via_fp16(ca.reduce_min, value, axes),
      bool_only=True,
  )


def translate_reduce_any(ctx: LoweringContext, op: ir.Op) -> Value:
  """REDUCE_ANY over `axes`, honouring `ReducerOptions.keep_dims`."""
  return _reduce(
      ctx,
      op,
      lambda value, axes: _bool_reduce_via_fp16(ca.reduce_max, value, axes),
      bool_only=True,
  )


def translate_arg_max(ctx: LoweringContext, op: ir.Op) -> Value:
  """ARG_MAX along a constant axis; ties resolve to the smallest index."""
  x, _ = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  output_type = common.require_type(
      "ARG_MAX", out, common.INDEX_TYPES, "output"
  )
  declared = int(getattr(common.options_of(op), "outputType", _TFLITE_FLOAT32))
  if declared != _TFLITE_FLOAT32 and (
      _TFLITE_INDEX_TYPES.get(declared) != output_type
  ):
    raise ValueError(
        "ARG_MAX: ArgMaxOptions.output_type"
        f" {_TFLITE_TYPE_NAMES.get(declared, str(declared))} does not match"
        f" the {output_type.name} output {common.describe(out)}."
    )
  if not (common.is_floating(x) or common.is_integer(x)):
    raise UnsupportedConfigurationError(
        f"ARG_MAX on {common.type_name(x)} tensors is not supported."
    )
  shape = common.shape(x)
  if not shape:
    raise ValueError("ARG_MAX needs an input of rank one or more.")
  common.require_type(
      "ARG_MAX", ctx.input_tensor(op, 1), common.INDEX_TYPES, "axis"
  )
  axis = common.normalize_axis(
      "ARG_MAX", common.constant_scalar(ctx, op, 1, "ARG_MAX axis"), len(shape)
  )
  indices = ca.argmax(ctx.value(x), np.array(axis, dtype=np.int32))
  indices = common.reshape(indices, _squeezed_shape(shape, [axis]))
  return common.cast_to(indices, output_type)


def translate_topk_v2(ctx: LoweringContext, op: ir.Op) -> Sequence[Value]:
  """TOPK_V2 along the last axis; ties resolve to the smallest index."""
  x, _ = common.check_inputs(ctx, op, 2)
  if len(op.outputs) != 2:
    raise ValueError(
        f"TOPK_V2: expected 2 outputs (values, indices), got {len(op.outputs)}."
    )
  values_out, indices_out = op.outputs[0], op.outputs[1]
  common.require_same_type("TOPK_V2", [x, values_out])
  if not (common.is_floating(x) or common.is_integer(x)):
    raise UnsupportedConfigurationError(
        f"TOPK_V2 on {common.type_name(x)} tensors is not supported."
    )
  indices_type = common.require_type(
      "TOPK_V2", indices_out, _TOPK_INDEX_TYPES, "indices"
  )
  common.require_type(
      "TOPK_V2", ctx.input_tensor(op, 1), _TOPK_INDEX_TYPES, "k"
  )
  shape = common.shape(x)
  if not shape:
    raise ValueError("TOPK_V2 needs an input of rank one or more.")
  if (
      indices_type == ElementType.INT16
      and shape[-1] > np.iinfo(np.int16).max
  ):
    raise UnsupportedConfigurationError(
        f"TOPK_V2: INT16 indices cannot represent last dimension {shape[-1]}"
        f" (max {np.iinfo(np.int16).max})."
    )
  k = common.constant_scalar(ctx, op, 1, "TOPK_V2 k")
  if k < 1 or k > shape[-1]:
    raise ValueError(
        f"TOPK_V2: k={k} is out of range for last dimension {shape[-1]}."
    )
  expected_shape = (*shape[:-1], k)
  if common.shape(values_out) != expected_shape:
    raise ValueError(
        f"TOPK_V2: values shape {list(common.shape(values_out))} does not"
        f" match expected shape {list(expected_shape)}."
    )
  if common.shape(indices_out) != expected_shape:
    raise ValueError(
        f"TOPK_V2: indices shape {list(common.shape(indices_out))} does not"
        f" match expected shape {list(expected_shape)}."
    )
  value = ctx.value(x)
  rank = len(shape)
  last_axis = np.array(rank - 1, dtype=np.int32)
  sorted_indices = ca.argsort(value, last_axis, np.array(True), np.array(True))
  if k < shape[-1]:
    top_indices = ca.slice_(
        sorted_indices,
        common.int32_vector(np.zeros(rank, dtype=np.int64)),
        common.int32_vector(np.array(expected_shape, dtype=np.int64)),
        common.int32_vector(np.ones(rank, dtype=np.int64)),
    )
  else:
    top_indices = sorted_indices
  top_values = ca.gather_along_axis(value, top_indices, last_axis)
  return [top_values, common.cast_to(top_indices, indices_type)]


REGISTRATIONS: Mapping[str, OpRegistration] = {
    "SUM": common.register(
        translate_sum,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
        precision_sensitive_inputs=(0,),
    ),
    "MEAN": common.register(
        translate_mean,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
        precision_sensitive_inputs=(0,),
    ),
    "REDUCE_MAX": common.register(
        translate_reduce_max,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "REDUCE_MIN": common.register(
        translate_reduce_min,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "REDUCE_PROD": common.register(
        translate_reduce_prod,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "REDUCE_ALL": common.register(
        translate_reduce_all,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "REDUCE_ANY": common.register(
        translate_reduce_any,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(1,),
    ),
    "ARG_MAX": common.register(
        translate_arg_max, layout_class=LayoutClass.AXIS, parameter_inputs=(1,)
    ),
    "TOPK_V2": common.register(
        translate_topk_v2,
        layout_class=LayoutClass.OPAQUE,
        parameter_inputs=(1,),
    ),
}
