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

"""Lowers one LiteRT IR subgraph to one CoreAI graph.

The IR handed to `lower_subgraph` is "CoreAI-lowering-ready": shapes are
inferred, and layout, precision and re-quantization decisions are explicit
IR operators inserted by earlier passes. Lowering is therefore a stateless
1:1 walk: every IR tensor maps to exactly one CoreAI `Value` with the
tensor's shape and element type, and every operator is handed to its
registered translator (see `registry`). The one exception is the storage of
large `INT2` constants, which are emitted as `si4` (see
`dtypes.constant_storage_type`).

`LoweringContext` is the translators' view of that walk: it resolves
operands (materializing constants once), records results after checking
them against the IR, and offers the module-wide composite cache and
warning log.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
from typing import Any
import warnings

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import composites as composites_lib
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.litert_model import litert_model as ir

PortSpec = coreai_adapter.PortSpec
Value = coreai_adapter.Value


class LoweringWarning(UserWarning):
  """A compile-time warning about a lowering compromise."""


class WarningLog:
  """Compile-time warnings, reported once per `(operator, reason)`.

  One log is shared by every graph of a module so that a warning is reported
  once per compilation. Each new warning is also issued as a
  `LoweringWarning` through the `warnings` module.
  """

  def __init__(self):
    self._keys: set[tuple[str, str]] = set()
    self._messages: list[str] = []

  def __len__(self) -> int:
    return len(self._messages)

  @property
  def messages(self) -> tuple[str, ...]:
    """The reported messages, in emission order."""
    return tuple(self._messages)

  def warn_once(self, operator: str, reason: str, message: str) -> None:
    """Reports `message` unless `(operator, reason)` was reported before."""
    key = (operator, reason)
    if key in self._keys:
      return
    self._keys.add(key)
    self._messages.append(message)
    warnings.warn(message, LoweringWarning, stacklevel=3)


class UnsupportedOpError(NotImplementedError):
  """An operator has no registered translator.

  Attributes:
    operator: The operator's registry key (see `registry.op_name`).
    index: Position of the operator in its subgraph.
    graph_name: Name of the graph being lowered.
    unsupported: Every unsupported operator of the subgraph as `(index,
      operator)` pairs, in subgraph order.
  """

  def __init__(
      self,
      operator: str,
      index: int,
      graph_name: str,
      unsupported: Sequence[tuple[int, str]] = (),
  ):
    unsupported = tuple(unsupported) or ((index, operator),)
    others = len(unsupported) - 1
    if others:
      names = sorted({name for _, name in unsupported[1:]})
      suffix = f" ({others} more unsupported operator(s): {names})"
    else:
      suffix = ""
    super().__init__(
        f"Operator {index} ({operator}) of graph {graph_name!r} is not"
        f" supported by the Apple CoreAI compiler{suffix}."
    )
    self.operator = operator
    self.index = index
    self.graph_name = graph_name
    self.unsupported = unsupported


class UnsupportedConfigurationError(NotImplementedError):
  """A valid TFLite operator configuration this compiler does not lower.

  Operator translators raise it (or a subclass) for configurations they
  cannot express; `ops.common` re-exports it.
  """


class QuantizedOperandError(UnsupportedConfigurationError):
  """A quantized tensor reaches an operator that is not natively quantized.

  Only registrations with `natively_quantized=True` (`QUANTIZE`,
  `DEQUANTIZE`, ...) take quantized integer tensors; everywhere else the
  precision pass inserts explicit `DEQUANTIZE` / `QUANTIZE` operators.
  """


@dataclasses.dataclass(frozen=True)
class LoweredGraph:
  """The outcome of lowering one subgraph.

  Attributes:
    name: The graph's symbol (runtime function) name.
    input_specs: Name, shape and dtype of every input port, in subgraph input
      order.
    output_specs: Name, shape and dtype of every output port, in subgraph output
      order.
    num_ops: Number of IR operators lowered.
  """

  name: str
  input_specs: tuple[PortSpec, ...]
  output_specs: tuple[PortSpec, ...]
  num_ops: int

  @property
  def input_names(self) -> tuple[str, ...]:
    """Input port names, in order."""
    return tuple(spec.name for spec in self.input_specs)

  @property
  def output_names(self) -> tuple[str, ...]:
    """Output port names, in order."""
    return tuple(spec.name for spec in self.output_specs)


describe_tensor = dtypes.describe_tensor


def is_static_shape(shape: Sequence[int] | None) -> bool:
  """Whether `shape` is ranked and every dimension is known."""
  return shape is not None and all(int(dim) >= 0 for dim in shape)


def tensor_shape(tensor: ir.Tensor) -> tuple[int, ...]:
  """The shape of a ranked tensor (`-1` for dynamic dimensions).

  Args:
    tensor: The ranked IR tensor.

  Returns:
    The tensor's dimensions as a tuple of ints (`-1` for dynamic dimensions).

  Raises:
    ValueError: If the tensor is unranked.
  """
  shape = tensor.shape
  if shape is None:
    raise ValueError(f"Tensor {describe_tensor(tensor)} is unranked.")
  return tuple(int(dim) for dim in shape)


class LoweringContext:
  """Lowering state of one subgraph being lowered to one CoreAI graph.

  Translators use the context to fetch operands, read constants, invoke
  composites and report warnings; `lower_subgraph` owns the lifecycle and
  records the translators' results.
  """

  def __init__(
      self,
      *,
      subgraph: ir.Subgraph,
      graph_name: str,
      options: options_lib.CompilerOptions,
      scope: coreai_adapter.ModuleScope,
      composites: composites_lib.CompositeCache,
      warning_log: WarningLog,
  ):
    """Initializes the context.

    Args:
      subgraph: The subgraph being lowered.
      graph_name: The graph's symbol name, for diagnostics.
      options: Compiler options.
      scope: The module scope the graph belongs to.
      composites: Module-wide cache of composite graphs.
      warning_log: Module-wide warning log.
    """
    self._subgraph = subgraph
    self._graph_name = graph_name
    self._options = options
    self._scope = scope
    self._composites = composites
    self._warning_log = warning_log
    self._values: dict[ir.Tensor, Value] = {}
    self._arrays: dict[ir.Tensor, np.ndarray] = {}

  # ---------------------------------------------------------------- metadata

  @property
  def options(self) -> options_lib.CompilerOptions:
    """The compiler options."""
    return self._options

  @property
  def subgraph(self) -> ir.Subgraph:
    """The subgraph being lowered."""
    return self._subgraph

  @property
  def graph_name(self) -> str:
    """The symbol name of the graph being built."""
    return self._graph_name

  @property
  def scope(self) -> coreai_adapter.ModuleScope:
    """The module scope the graph belongs to."""
    return self._scope

  @property
  def warning_log(self) -> WarningLog:
    """The module-wide warning log."""
    return self._warning_log

  def op_name(self, op: ir.Op) -> str:
    """The registry key of `op` (see `registry.op_name`)."""
    return registry_lib.op_name(op)

  def builtin_options(self, op: ir.Op) -> Any:
    """Returns `op.builtin_options`, raising if the operator has none."""
    options = op.builtin_options
    if options is None:
      raise ValueError(
          f"Operator {op.index} ({self.op_name(op)}) is missing its builtin"
          " options."
      )
    return options

  # ---------------------------------------------------------------- operands

  def input_tensor(self, op: ir.Op, position: int) -> ir.Tensor:
    """Returns input `position` of `op`, raising if it is absent."""
    tensor = self.optional_input_tensor(op, position)
    if tensor is None:
      raise ValueError(
          f"Operator {op.index} ({self.op_name(op)}) has no input {position}."
      )
    return tensor

  def optional_input_tensor(self, op: ir.Op, position: int) -> ir.Tensor | None:
    """Returns input `position` of `op`, or `None` if it is absent."""
    inputs = op.inputs
    if not 0 <= position < len(inputs):
      return None
    return inputs[position]

  def value(self, tensor: ir.Tensor) -> Value:
    """Returns the value of `tensor`.

    Constants are materialized on first use and shared afterwards, in the
    element type given by `dtypes.constant_storage_type`.

    Args:
      tensor: A subgraph input, a constant, or the output of an operator lowered
        before.

    Returns:
      The CoreAI `Value` bound to `tensor`.

    Raises:
      ValueError: If the tensor has no value yet.
    """
    value = self._values.get(tensor)
    if value is not None:
      return value
    if not tensor.is_constant:
      raise ValueError(
          f"Tensor {describe_tensor(tensor)} of graph {self._graph_name!r} has"
          " no value yet: it is neither a graph input, a constant, nor the"
          " result of an earlier operator."
      )
    array = self._constant_array(tensor)
    value = dtypes.make_array_constant(
        array, dtypes.constant_storage_type(tensor.element_type, array.size)
    )
    self._values[tensor] = value
    return value

  def operand(self, op: ir.Op, position: int) -> Value:
    """Returns the value of input `position` of `op`."""
    return self.value(self.input_tensor(op, position))

  def optional_operand(self, op: ir.Op, position: int) -> Value | None:
    """Like `operand`, returning `None` for an absent input."""
    tensor = self.optional_input_tensor(op, position)
    return None if tensor is None else self.value(tensor)

  def constant(self, tensor: ir.Tensor) -> np.ndarray | None:
    """Host array of a constant tensor, or `None` if it is not constant.

    Arrays are read-only and in the tensor's storage dtype (sub-byte types
    unpacked to `int8`).

    Args:
      tensor: The tensor.

    Returns:
      The read-only host array for `tensor`, or `None` if `tensor` is not
      constant.
    """
    if not tensor.is_constant:
      return None
    return self._constant_array(tensor)

  def required_constant(
      self, op: ir.Op, position: int, purpose: str
  ) -> np.ndarray:
    """Host array of input `position` of `op`, which must be constant.

    Args:
      op: The operator.
      position: The input position.
      purpose: What the operand is, for the error message (e.g. `"axis"`).

    Returns:
      The read-only host array of the constant input tensor.

    Raises:
      ValueError: If the input is absent or computed at runtime.
    """
    tensor = self.input_tensor(op, position)
    array = self.constant(tensor)
    if array is None:
      raise ValueError(
          f"The {purpose} of operator {op.index} ({self.op_name(op)}) must be"
          f" a constant tensor, but tensor {describe_tensor(tensor)} is"
          " computed at runtime."
      )
    return array

  def _constant_array(self, tensor: ir.Tensor) -> np.ndarray:
    array = self._arrays.get(tensor)
    if array is None:
      array = dtypes.constant_array(tensor)
      array.setflags(write=False)
      self._arrays[tensor] = array
    return array

  # ----------------------------------------------------------------- results

  def bind(self, tensor: ir.Tensor, value: Value) -> None:
    """Binds a tensor to its value after checking it against the IR.

    Args:
      tensor: The tensor; must not have a value yet and must not be constant.
      value: Its value, with the tensor's shape and CoreAI element type.

    Raises:
      ValueError: If the tensor already has a value, is a constant, or the value
        does not match the tensor's shape or element type.
    """
    if tensor.is_constant:
      raise ValueError(
          f"Tensor {describe_tensor(tensor)} of graph {self._graph_name!r} is"
          " a constant and cannot be bound."
      )
    if tensor in self._values:
      raise ValueError(
          f"Tensor {describe_tensor(tensor)} of graph {self._graph_name!r}"
          " already has a value."
      )
    self.check_value(tensor, value)
    self._values[tensor] = value

  def check_value(self, tensor: ir.Tensor, value: Value) -> None:
    """Checks that `value` has the shape and element type of `tensor`.

    Dimensions the IR leaves dynamic are not compared.

    Args:
      tensor: The IR tensor whose type and shape are expected.
      value: The CoreAI `Value` to validate against `tensor`.

    Raises:
      ValueError: On a mismatch.
    """
    expected_dtype = dtypes.facade_dtype(tensor.element_type)
    actual_dtype = coreai_adapter.dtype_of(value)
    if actual_dtype != expected_dtype:
      raise ValueError(
          f"Tensor {describe_tensor(tensor)} of graph {self._graph_name!r} is"
          f" {dtypes.element_type_name(tensor.element_type)} ({expected_dtype})"
          f" but its value has dtype {actual_dtype}."
      )
    expected_shape = tensor_shape(tensor)
    actual_shape = coreai_adapter.shape_of(value)
    if len(actual_shape) != len(expected_shape) or any(
        expected not in (-1, actual)
        for expected, actual in zip(expected_shape, actual_shape)
    ):
      raise ValueError(
          f"Tensor {describe_tensor(tensor)} of graph {self._graph_name!r} has"
          f" shape {expected_shape} but its value has shape {actual_shape}."
      )

  # --------------------------------------------------------------- utilities

  def composite(
      self,
      name: str,
      operands: Sequence[Value],
      body: composites_lib.CompositeBody,
      *,
      attributes: Mapping[str, composites_lib.AttributeValue] | None = None,
      input_names: Sequence[str] | None = None,
      output_names: Sequence[str] = ("output",),
      version: int = composites_lib.DEFAULT_VERSION,
      key: Hashable = None,
  ) -> list[Value]:
    """Invokes a composite graph; see `composites.CompositeCache.invoke`.

    Pass `key` (e.g. a tuple of kernel size, strides and padding) when the
    body depends on static values that neither `attributes` nor the operand
    types capture, so that different values never share one graph.

    Args:
      name: Composite operation name.
      operands: Input `Value`s passed to the composite call.
      body: Callable building the composite graph body from its arguments.
      attributes: Optional composite declaration attributes.
      input_names: Optional input port names; defaults to `arg0`, `arg1`, ...
      output_names: Output port names of the composite graph.
      version: Composite declaration version number.
      key: Extra cache key distinguishing specializations not captured by
        operand types or `attributes`.

    Returns:
      The output `Value`s returned by the composite graph call.
    """
    return self._composites.invoke(
        name,
        operands,
        body,
        attributes=attributes,
        input_names=input_names,
        output_names=output_names,
        version=version,
        key=key,
    )

  def warn_once(self, operator: str, reason: str, message: str) -> None:
    """Reports `message` once per compilation; see `WarningLog.warn_once`."""
    self._warning_log.warn_once(operator, reason, message)


def unsupported_ops(
    subgraph: ir.Subgraph, registry: registry_lib.OpRegistry
) -> list[tuple[int, str]]:
  """The operators of `subgraph` without a registration, in order.

  Args:
    subgraph: The subgraph to inspect.
    registry: Operator registrations.

  Returns:
    `(index, operator name)` pairs.
  """
  return [
      (op.index, registry_lib.op_name(op))
      for op in subgraph.ops
      if registry_lib.lookup(registry, op) is None
  ]


def port_specs(
    tensors: Sequence[ir.Tensor], names: Sequence[str], kind: str
) -> tuple[PortSpec, ...]:
  """The graph ports for subgraph input or output tensors.

  Args:
    tensors: The subgraph's input or output tensors, in order.
    names: Their public names (validated: one per tensor, unique, non-empty).
    kind: `"input"` or `"output"`, for messages.

  Returns:
    One port per tensor with the tensor's shape and CoreAI element type.

  Raises:
    ValueError: On invalid names or dynamic shapes.
    dtypes.UnsupportedDTypeError: On unsupported element types.
  """
  names = _validated_names(names, len(tensors), kind)
  specs = []
  for name, tensor in zip(names, tensors):
    shape = tensor.shape
    if shape is None or not is_static_shape(shape):
      raise ValueError(
          f"{kind.capitalize()} {name!r} (tensor {describe_tensor(tensor)})"
          f" has the dynamic shape {shape}; graph ports must be static."
          " Specialize the subgraph to static input shapes first."
      )
    try:
      dtype = dtypes.facade_dtype(tensor.element_type)
    except dtypes.UnsupportedDTypeError as error:
      raise dtypes.UnsupportedDTypeError(
          f"{kind.capitalize()} {name!r}: {error}"
      ) from error
    specs.append(PortSpec(name, tuple(int(dim) for dim in shape), dtype))
  return tuple(specs)


def lower_subgraph(
    subgraph: ir.Subgraph,
    *,
    scope: coreai_adapter.ModuleScope,
    graph_name: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    registry: registry_lib.OpRegistry,
    options: options_lib.CompilerOptions,
    composites: composites_lib.CompositeCache | None = None,
    warning_log: WarningLog | None = None,
) -> LoweredGraph:
  """Lowers `subgraph` into a new public graph of `scope`.

  The graph's ports are the subgraph's input and output tensors, in order,
  with their (static) shapes and element types. Operators are lowered in
  `subgraph.ops` order; fused activations are applied to the results unless
  the registration handles them.

  Args:
    subgraph: The subgraph; its shapes must be inferred.
    scope: The module scope receiving the graph.
    graph_name: Symbol (and runtime function) name of the graph.
    input_names: Public names of the subgraph inputs, in order.
    output_names: Public names of the subgraph outputs, in order.
    registry: Operator registrations.
    options: Compiler options.
    composites: Module-wide composite cache; a new one is created when omitted,
      so composites are shared only when the caller passes one.
    warning_log: Module-wide warning log; a new one is created when omitted.

  Returns:
    The lowered graph's port contract.

  Raises:
    UnsupportedOpError: If an operator has no registered translator; raised
      before anything is emitted.
    ValueError: On invalid names, dynamic port shapes, non-constant parameter
      operands or translator results that do not match the IR.
  """
  if not graph_name:
    raise ValueError("graph_name must not be empty.")
  input_tensors = list(subgraph.inputs)
  output_tensors = list(subgraph.outputs)
  if not output_tensors:
    raise ValueError(f"Subgraph {subgraph.index} has no outputs.")
  input_specs = port_specs(input_tensors, input_names, "input")
  output_specs = port_specs(output_tensors, output_names, "output")
  unsupported = unsupported_ops(subgraph, registry)
  if unsupported:
    index, name = unsupported[0]
    raise UnsupportedOpError(name, index, graph_name, unsupported)

  if composites is None:
    # Not `composites or ...`: an empty cache has length 0 and is falsy.
    composites = composites_lib.CompositeCache(scope)
  if warning_log is None:
    warning_log = WarningLog()
  ctx = LoweringContext(
      subgraph=subgraph,
      graph_name=graph_name,
      options=options,
      scope=scope,
      composites=composites,
      warning_log=warning_log,
  )
  ops = list(subgraph.ops)
  graph = scope.new_graph(graph_name, input_specs)
  try:
    with graph.block():
      for tensor, argument in zip(input_tensors, graph.arguments):
        ctx.bind(tensor, argument)
      for op in ops:
        _lower_op(ctx, registry, op)
      outputs = {}
      for spec, tensor in zip(output_specs, output_tensors):
        value = ctx.value(tensor)
        ctx.check_value(tensor, value)
        outputs[spec.name] = value
      graph.set_outputs(outputs)
  except BaseException:
    # A graph without a terminator must not survive in the module: the SDK's
    # exit-time rewrite would fail on it and mask the real error.
    scope.discard_graph(graph)
    raise
  return LoweredGraph(
      name=graph_name,
      input_specs=input_specs,
      output_specs=output_specs,
      num_ops=len(ops),
  )


@contextlib.contextmanager
def _op_scope(ctx: LoweringContext, op: ir.Op) -> Iterator[None]:
  """Attributes emitted CoreAI operations to the IR operator."""
  with coreai_adapter.op_location(ctx.graph_name, op.index + 1):
    yield


def _lower_op(
    ctx: LoweringContext, registry: registry_lib.OpRegistry, op: ir.Op
) -> None:
  """Runs one operator's translator and binds its results."""
  name = registry_lib.op_name(op)
  registration = registry[name]  # `lower_subgraph` rejected unsupported ops.
  inputs = op.inputs
  for position in registration.parameter_inputs:
    if position >= len(inputs):
      continue
    tensor = inputs[position]
    if not tensor.is_constant:
      raise ValueError(
          f"Operator {op.index} ({name}) of graph {ctx.graph_name!r}: input"
          f" {position} (tensor {describe_tensor(tensor)}) must be a constant"
          " tensor."
      )
  if not registration.natively_quantized:
    _reject_quantized(ctx, registration, op, name)
  activation = fused_activation.fused_activation_of(op)
  apply_activation = (
      activation != fused_activation.Activation.NONE
      and not registration.handles_fused_activation
  )
  with _op_scope(ctx, op):
    results = _result_values(registration.translator(ctx, op), registration, op)
    for tensor, value in zip(op.outputs, results):
      if apply_activation:
        try:
          value = fused_activation.apply(value, activation)
        except fused_activation.UnsupportedActivationError as error:
          raise fused_activation.UnsupportedActivationError(
              f"Operator {op.index} ({name}) of graph {ctx.graph_name!r},"
              f" output tensor {describe_tensor(tensor)}: {error}"
          ) from error
      ctx.bind(tensor, value)


def is_quantized_storage(tensor: ir.Tensor) -> bool:
  """Whether `tensor` holds quantized integers (integer type + parameters)."""
  return (
      tensor.quantization is not None
      and dtypes.is_supported(tensor.element_type)
      and dtypes.is_integer(tensor.element_type)
  )


def _reject_quantized(
    ctx: LoweringContext,
    registration: registry_lib.OpRegistration,
    op: ir.Op,
    name: str,
) -> None:
  """Rejects quantized integers at an operator that is not natively quantized.

  Parameter inputs (constants the translator reads on the host) are exempt.

  Args:
    ctx: The active lowering context.
    registration: The operator's registration entry.
    op: The IR operator being checked.
    name: The operator's registry key.

  Raises:
    QuantizedOperandError: Naming the operator, the role and the tensor.
  """
  exempt = frozenset(registration.parameter_inputs)
  roles = [
      (f"input {position}", tensor)
      for position, tensor in enumerate(op.inputs)
      if position not in exempt
  ]
  roles += [
      (f"output {position}", tensor)
      for position, tensor in enumerate(op.outputs)
  ]
  for role, tensor in roles:
    if is_quantized_storage(tensor):
      raise QuantizedOperandError(
          f"{name}: {role} (tensor {describe_tensor(tensor)}) is quantized"
          f" {dtypes.element_type_name(tensor.element_type)} (operator"
          f" {op.index} of graph {ctx.graph_name!r}). Operators other than"
          " QUANTIZE and DEQUANTIZE take floating or plain integer tensors;"
          " quantized values must pass through explicit DEQUANTIZE /"
          " QUANTIZE operators (inserted by the precision pass)."
      )


def _result_values(
    result: Any, registration: registry_lib.OpRegistration, op: ir.Op
) -> list[Value]:
  """Normalizes a translator's return value to one value per output."""
  if coreai_adapter.is_value(result):
    values: list[Any] = [result]
  elif result is None:
    values = []
  else:
    values = list(result)
  outputs = op.outputs
  name = registry_lib.op_name(op)
  if len(values) != len(outputs):
    raise ValueError(
        f"{registration.name} returned {len(values)} value(s) for the"
        f" {len(outputs)} output(s) of operator {op.index} ({name})."
    )
  for tensor, value in zip(outputs, values):
    if not coreai_adapter.is_value(value):
      raise ValueError(
          f"{registration.name} returned {type(value).__name__} for output"
          f" tensor {describe_tensor(tensor)} of operator {op.index} ({name});"
          " expected a value."
      )
  return values


def _validated_names(
    names: Sequence[str], count: int, kind: str
) -> tuple[str, ...]:
  """Validates the port names for `count` ports of the given `kind`."""
  names = tuple(names)
  if len(names) != count:
    raise ValueError(
        f"Expected {count} {kind} name(s) for the subgraph's {kind}s, got"
        f" {len(names)}: {list(names)}."
    )
  if any(not name for name in names):
    raise ValueError(f"{kind.capitalize()} names must not be empty.")
  if len(set(names)) != len(names):
    raise ValueError(f"{kind.capitalize()} names must be unique: {names}.")
  return names
