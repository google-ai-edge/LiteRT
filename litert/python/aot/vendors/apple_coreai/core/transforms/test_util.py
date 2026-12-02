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

"""Shared helpers of the transform tests.

`TRAITS` mirrors the traits the operator modules declare for the TFLite
builtins (layout classes, precision-sensitive inputs). `make_registry`
pairs them with translators: structural tests use a translator that must
never run, numerics tests pass real ones.
"""

from collections.abc import Callable, Mapping
import types
from typing import Any

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.litert_model import litert_model as ir

LayoutClass = registry_lib.LayoutClass
OpRegistration = registry_lib.OpRegistration

_AGNOSTIC = (
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "FLOOR_DIV",
    "FLOOR_MOD",
    "SQUARED_DIFFERENCE",
    "MAXIMUM",
    "MINIMUM",
    "RELU",
    "RELU6",
    "TANH",
    "LOGISTIC",
    "ABS",
    "NEG",
    "SIGN",
    "EXP",
    "CAST",
    "EQUAL",
    "NOT_EQUAL",
    "LESS",
    "LESS_EQUAL",
    "GREATER",
    "GREATER_EQUAL",
    "LOGICAL_AND",
    "LOGICAL_OR",
    "LOGICAL_NOT",
    "SELECT_V2",
)
_AXIS = (
    "CONCATENATION",
    "SUM",
    "MEAN",
    "REDUCE_MAX",
    "REDUCE_MIN",
    "REDUCE_PROD",
    "REDUCE_ANY",
    "REDUCE_ALL",
    "ARG_MAX",
    "ARG_MIN",
    "PAD",
    "PADV2",
    "MIRROR_PAD",
    "SLICE",
    "STRIDED_SLICE",
    "GATHER",
    "TILE",
    "SPLIT",
    "SPLIT_V",
    "REVERSE_V2",
    "CUMSUM",
)
_SPATIAL = (
    "CONV_2D",
    "DEPTHWISE_CONV_2D",
    "TRANSPOSE_CONV",
    "MAX_POOL_2D",
    "AVERAGE_POOL_2D",
    "RESIZE_BILINEAR",
    "RESIZE_NEAREST_NEIGHBOR",
    "SPACE_TO_DEPTH",
    "DEPTH_TO_SPACE",
)
_OPAQUE = (
    "RESHAPE",
    "SOFTMAX",
    "FULLY_CONNECTED",
    "SELECT",
    "ONE_HOT",
    "EMBEDDING_LOOKUP",
    "BROADCAST_TO",
    "STABLEHLO_COMPOSITE:odml.rms_norm",
)

TRAITS: Mapping[str, Mapping[str, Any]] = types.MappingProxyType({
    **{name: {"layout_class": LayoutClass.AGNOSTIC} for name in _AGNOSTIC},
    **{name: {"layout_class": LayoutClass.AXIS} for name in _AXIS},
    **{name: {"layout_class": LayoutClass.SPATIAL} for name in _SPATIAL},
    **{name: {"layout_class": LayoutClass.OPAQUE} for name in _OPAQUE},
    "SIN": {
        "layout_class": LayoutClass.AGNOSTIC,
        "precision_sensitive_inputs": (0,),
    },
    "COS": {
        "layout_class": LayoutClass.AGNOSTIC,
        "precision_sensitive_inputs": (0,),
    },
    "RSQRT": {
        "layout_class": LayoutClass.AGNOSTIC,
        "precision_sensitive_inputs": (0,),
    },
    "SUM": {
        "layout_class": LayoutClass.AXIS,
        "precision_sensitive_inputs": (0,),
    },
    "MEAN": {
        "layout_class": LayoutClass.AXIS,
        "precision_sensitive_inputs": (0,),
    },
    "L2_NORMALIZATION": {
        "layout_class": LayoutClass.OPAQUE,
        "precision_sensitive_inputs": (0,),
    },
    # Quantized storage passes through these (as in `core/ops`).
    "QUANTIZE": {
        "layout_class": LayoutClass.AGNOSTIC,
        "natively_quantized": True,
    },
    "DEQUANTIZE": {
        "layout_class": LayoutClass.AGNOSTIC,
        "natively_quantized": True,
    },
    "TRANSPOSE": {
        "layout_class": LayoutClass.OPAQUE,
        "natively_quantized": True,
    },
})
"""Registration traits of the builtins the tests use, by operator name."""


def must_not_lower(ctx: Any, op: ir.Op) -> Any:
  """The translator of structural tests, which never lower."""
  del ctx
  raise AssertionError(f"{op.name} must not be lowered in structural tests.")


def make_registry(
    translators: Mapping[str, Callable[..., Any]] | None = None,
    **overrides: OpRegistration,
) -> registry_lib.OpRegistry:
  """A registry with `TRAITS`.

  Args:
    translators: Operator name to translator. When given, only these operators
      are registered; otherwise every operator of `TRAITS` is registered with
      `must_not_lower`.
    **overrides: Registrations replacing or adding to the generated ones.

  Returns:
    The registry.
  """
  names = TRAITS if translators is None else translators
  registrations = {}
  for name in names:
    translator = must_not_lower if translators is None else translators[name]
    registrations[name] = OpRegistration(translator, **TRAITS.get(name, {}))
  registrations.update(overrides)
  return registry_lib.build_registry(registrations)


def op_names(subgraph: ir.Subgraph) -> list[str]:
  """The operator names of `subgraph`, in order."""
  return [registry_lib.op_name(op) for op in subgraph.ops]


def count_ops(subgraph: ir.Subgraph, code: ir.OpCode) -> int:
  """Number of operators of `code` in `subgraph`."""
  return sum(op.code == code for op in subgraph.ops)


def ops_of(subgraph: ir.Subgraph, code: ir.OpCode) -> list[ir.Op]:
  """The operators of `code` in `subgraph`, in order."""
  return [op for op in subgraph.ops if op.code == code]


def producer(tensor: ir.Tensor) -> ir.Op:
  """The producer of `tensor`, which must exist."""
  op = tensor.defining_op
  assert op is not None, f"{tensor.name!r} has no producer"
  return op


def weights(tensor: ir.Tensor) -> np.ndarray:
  """The constant data of `tensor`, which must be a constant."""
  data = tensor.weights
  assert data is not None, f"{tensor.name!r} is not a constant"
  return data


def weights_bytes(tensor: ir.Tensor) -> bytes:
  """The raw constant bytes of `tensor`, which must be a constant."""
  data = tensor.weights_bytes
  assert data is not None, f"{tensor.name!r} is not a constant"
  return bytes(data)


def quantized_dimension(tensor: ir.Tensor) -> int:
  """The quantized dimension of a per-channel quantized tensor."""
  quantization = tensor.quantization
  assert isinstance(quantization, ir.PerChannelQuantization), quantization
  return quantization.quantized_dimension


def options(op: ir.Op) -> Any:
  """The builtin options of `op`, which must have some."""
  result = op.builtin_options
  assert result is not None, f"{op.name} has no builtin options"
  return result


def perm_of(op: ir.Op) -> tuple[int, ...]:
  """The constant permutation of a `TRANSPOSE` operator."""
  data = op.inputs[1].weights
  assert data is not None
  return tuple(int(axis) for axis in np.asarray(data).reshape(-1))


def tensor_by_name(subgraph: ir.Subgraph, name: str) -> ir.Tensor:
  """The unique tensor named `name`."""
  found = [tensor for tensor in subgraph.tensors if tensor.name == name]
  if len(found) != 1:
    raise KeyError(f"{len(found)} tensors named {name!r}.")
  return found[0]


def structure(subgraph: ir.Subgraph) -> list[tuple[str, tuple[str, ...]]]:
  """Operators as `(name, input tensor names)` pairs, for exact comparisons."""
  return [
      (registry_lib.op_name(op), tuple(tensor.name for tensor in op.inputs))
      for op in subgraph.ops
  ]


def _tensor_key(tensor: ir.Tensor) -> tuple[Any, ...]:
  """Returns a tensor's fingerprint, with block-wise params by name."""
  quantization = tensor.quantization
  if isinstance(quantization, ir.BlockWiseQuantization):
    zero_points = quantization.zero_points
    quantization = (
        quantization.scales.name,
        None if zero_points is None else zero_points.name,
        quantization.block_size,
    )
  return (tensor.name, tensor.shape, tensor.element_type, quantization)


def fingerprint(model: ir.Model) -> list[Any]:
  """A structural fingerprint of a model, for idempotence checks."""
  result = []
  for subgraph in model.subgraphs:
    result.append([
        (
            op.name,
            [_tensor_key(t) for t in op.inputs],
            [_tensor_key(t) for t in op.outputs],
        )
        for op in subgraph.ops
    ])
    result.append([(t.name, t.shape, t.element_type) for t in subgraph.tensors])
  return result
