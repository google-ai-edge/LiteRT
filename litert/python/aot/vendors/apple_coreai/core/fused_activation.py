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

"""TFLite fused activation functions applied to floating-point values."""

import enum

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
Value = coreai_adapter.Value


class Activation(enum.IntEnum):
  """TFLite's `ActivationFunctionType` (values pinned by the schema)."""

  NONE = 0
  RELU = 1
  RELU_N1_TO_1 = 2
  RELU6 = 3
  TANH = 4
  SIGN_BIT = 5


class UnsupportedActivationError(NotImplementedError):
  """The fused activation cannot be applied to the given value."""


def activation_name(activation: int) -> str:
  """Returns the schema name of a fused activation, e.g. `"RELU6"`."""
  try:
    return Activation(activation).name
  except ValueError:
    return str(activation)


def fused_activation_of(op: ir.Op) -> int:
  """Returns the fused activation declared by an operator's builtin options.

  Args:
    op: The operator; operators without builtin options, or whose options have
      no `fusedActivationFunction` field, report `Activation.NONE`.

  Returns:
    The integer `Activation` code declared on `op` (`Activation.NONE` if none).
  """
  options = op.builtin_options
  if options is None:
    return Activation.NONE
  return int(getattr(options, "fusedActivationFunction", Activation.NONE))


def apply(value: Value, activation: int) -> Value:
  """Applies a fused activation to a floating-point value.

  Args:
    value: The operator result, in floating point.
    activation: An `Activation` value.

  Returns:
    `value` itself for `NONE`, otherwise the activated value.

  Raises:
    UnsupportedActivationError: For `SIGN_BIT`, unknown activations, or
      non-floating values (operators producing quantized results must apply
      the activation in the floating domain themselves; see
      `OpRegistration.handles_fused_activation`).
  """
  if activation == Activation.NONE:
    return value
  dtype = coreai_adapter.dtype_of(value)
  if not dtypes.is_floating_dtype(dtype):
    raise UnsupportedActivationError(
        f"Fused activation {activation_name(activation)} requires a"
        f" floating-point value, got {dtype}."
    )
  numpy_dtype = dtypes.numpy_dtype_of(dtype)

  def scalar(number: float) -> Value:
    return coreai_adapter.constant(np.array(number, dtype=numpy_dtype))

  if activation == Activation.RELU:
    return ca.relu(value)
  if activation == Activation.RELU6:
    return ca.broadcasting_minimum(ca.relu(value), scalar(6.0))
  if activation == Activation.RELU_N1_TO_1:
    return ca.broadcasting_minimum(
        ca.broadcasting_maximum(value, scalar(-1.0)), scalar(1.0)
    )
  if activation == Activation.TANH:
    return ca.tanh(value)
  raise UnsupportedActivationError(
      f"Fused activation {activation_name(activation)} is not supported."
  )
