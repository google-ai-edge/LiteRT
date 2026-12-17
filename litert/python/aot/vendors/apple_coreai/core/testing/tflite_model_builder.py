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

"""In-memory construction of `.tflite` models for tests.

Models have one main subgraph plus optional extra subgraphs (e.g.
`STABLEHLO_COMPOSITE` decompositions) added with `add_subgraph`.

`ModelBuilder` assembles a TFLite flatbuffer from tensors, constants and
operators the way the TFLite converter lays them out: buffer 0 is empty, every
constant owns one buffer, operator codes carry both `builtinCode` and
`deprecatedBuiltinCode`, and sub-byte constants are bit-packed. Models leave
the builder as `.tflite` bytes (`to_bytes`), exactly like the models the
compiler receives, or loaded into the LiteRT IR (`build`).

Element types are given as `litert_model.ElementType` members, the vocabulary of
the compiler; the builder maps them to TFLite `TensorType`s.

Example::

    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    bias = builder.add_constant("bias", np.ones(3, np.float32))
    y = builder.add_output("y", (2, 3))
    builder.add_operator("ADD", [x, bias], [y], schema_fb.AddOptionsT())
    model = builder.build()  # An `ir.Model`.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import math
import types
from typing import Any

import flatbuffers
from flatbuffers import flexbuffers
import numpy as np
import numpy.typing as npt

from litert.python.aot.vendors.apple_coreai.core import dtypes
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

BuiltinOperator = schema_fb.BuiltinOperator
ElementType = ir.ElementType

ABSENT = -1
"""Tensor index marking an absent optional operator input."""

_BUILTIN_NAMES: Mapping[str, int] = types.MappingProxyType({
    name: value
    for name, value in vars(BuiltinOperator).items()
    if isinstance(value, int) and not name.startswith("_")
})
_TENSOR_TYPE_NAMES: Mapping[str, int] = types.MappingProxyType({
    name: value
    for name, value in vars(schema_fb.TensorType).items()
    if isinstance(value, int) and not name.startswith("_")
})
# Element types whose TFLite name differs from the LiteRT one.
_RENAMED_TENSOR_TYPES: Mapping[ElementType, str] = types.MappingProxyType({
    ElementType.TF_STRING: "STRING",
    ElementType.TF_RESOURCE: "RESOURCE",
    ElementType.TF_VARIANT: "VARIANT",
})
_OPTIONS_SUFFIX = "T"


def _tensor_type(element_type: ElementType) -> int:
  """Returns the TFLite `TensorType` of a LiteRT element type.

  Args:
    element_type: The LiteRT element type to convert.

  Returns:
    The corresponding `schema_fb.TensorType` enum value.

  Raises:
    ValueError: If TFLite has no tensor type for `element_type`.
  """
  element_type = ElementType(element_type)
  name = _RENAMED_TENSOR_TYPES.get(element_type, element_type.name)
  value = _TENSOR_TYPE_NAMES.get(name)
  if value is None:
    raise ValueError(f"TFLite has no tensor type for {element_type.name}.")
  return value


def quantization(
    scales: npt.ArrayLike,
    zero_points: npt.ArrayLike = 0,
    quantized_dimension: int = 0,
) -> schema_fb.QuantizationParametersT:
  """Builds affine quantization parameters.

  Args:
    scales: One scale (per-tensor) or one per slice (per-axis).
    zero_points: One zero point per scale, or a single value shared by all.
    quantized_dimension: The axis the slices run along (per-axis only).

  Returns:
    The parameters; attach them with the `quantization_parameters` argument of
    the tensor builder methods.

  Raises:
    ValueError: If the numbers of scales and zero points differ.
  """
  scales_array = np.atleast_1d(np.asarray(scales, dtype=np.float32))
  zero_points_array = np.atleast_1d(np.asarray(zero_points, dtype=np.int64))
  if zero_points_array.size == 1 and scales_array.size > 1:
    zero_points_array = np.repeat(zero_points_array, scales_array.size)
  if zero_points_array.size != scales_array.size:
    raise ValueError(
        f"{scales_array.size} scales but {zero_points_array.size} zero points."
    )
  parameters = schema_fb.QuantizationParametersT()
  parameters.scale = scales_array.tolist()
  parameters.zeroPoint = zero_points_array.tolist()
  parameters.quantizedDimension = int(quantized_dimension)
  return parameters


def stablehlo_composite_options(
    name: str,
    decomposition_subgraph_index: int,
    attributes: Mapping[str, Any] | None = None,
    *,
    version: int = 1,
) -> schema_fb.StableHLOCompositeOptionsT:
  """Builds `StableHLOCompositeOptionsT` for a `STABLEHLO_COMPOSITE` operator.

  Pass the returned options object via `options2=` to `add_operator`.

  Args:
    name: Composite name (e.g. `"odml.rms_norm"`).
    decomposition_subgraph_index: Index of the decomposition subgraph.
    attributes: Optional FlexBuffers attribute dictionary (e.g. `{"epsilon":
      1e-6}`).
    version: Composite version (default `1`).

  Returns:
    The populated `StableHLOCompositeOptionsT`.
  """
  options = schema_fb.StableHLOCompositeOptionsT()
  options.name = name.encode("utf-8")
  options.decompositionSubgraphIndex = int(decomposition_subgraph_index)
  options.version = int(version)
  if attributes is not None:
    encoded = bytes(flexbuffers.Dumps(dict(attributes)))
    options.compositeAttributes = np.frombuffer(encoded, dtype=np.uint8)
    options.compositeAttributesFormat = (
        schema_fb.CustomOptionsFormat.FLEXBUFFERS
    )
  return options


@dataclasses.dataclass(frozen=True)
class _OperatorCodeKey:
  builtin_code: int
  custom_code: str | None
  version: int


@dataclasses.dataclass
class _ModelTables:
  buffers: list[schema_fb.BufferT] = dataclasses.field(
      default_factory=lambda: [schema_fb.BufferT()]
  )
  operator_codes: list[schema_fb.OperatorCodeT] = dataclasses.field(
      default_factory=list
  )
  operator_code_indices: dict[_OperatorCodeKey, int] = dataclasses.field(
      default_factory=dict
  )
  subgraphs: list["ModelBuilder"] = dataclasses.field(default_factory=list)


class ModelBuilder:
  """Builds a single- or multi-subgraph TFLite model.

  Tensors are appended in call order and addressed by the indices the `add_*`
  methods return. `add_input` and `add_output` additionally register the
  tensor as a subgraph input or output; any tensor can also be registered
  later with `mark_input` / `mark_output`. Additional subgraphs (such as
  `STABLEHLO_COMPOSITE` decomposition subgraphs) are created with
  `add_subgraph` and share the model's buffer and operator-code tables.
  """

  def __init__(
      self,
      *,
      subgraph_name: str = "main",
      _tables: _ModelTables | None = None,
  ):
    """Initializes an empty model (or child subgraph builder).

    Args:
      subgraph_name: Name recorded on the subgraph.
      _tables: Shared model-wide tables when constructing a child subgraph.
    """
    self._subgraph_name = subgraph_name
    self._tables = _tables or _ModelTables()
    self._index = len(self._tables.subgraphs)
    self._tables.subgraphs.append(self)
    self._tensors: list[schema_fb.TensorT] = []
    self._operators: list[schema_fb.OperatorT] = []
    self._inputs: list[int] = []
    self._outputs: list[int] = []

  @property
  def index(self) -> int:
    """Index of this subgraph in `model.subgraphs`."""
    return self._index

  @property
  def num_subgraphs(self) -> int:
    """Total number of subgraphs in the model."""
    return len(self._tables.subgraphs)

  @property
  def num_tensors(self) -> int:
    """Number of tensors added to this subgraph so far."""
    return len(self._tensors)

  def add_subgraph(self, subgraph_name: str) -> "ModelBuilder":
    """Appends a new subgraph sharing this model's buffers and operator codes.

    Args:
      subgraph_name: Name recorded on the new subgraph.

    Returns:
      A `ModelBuilder` scoped to the new subgraph; its `index` property gives
      the subgraph's index in `model.subgraphs`.
    """
    return ModelBuilder(subgraph_name=subgraph_name, _tables=self._tables)

  def add_tensor(
      self,
      name: str,
      shape: Sequence[int],
      element_type: ElementType = ElementType.FLOAT32,
      *,
      quantization_parameters: schema_fb.QuantizationParametersT | None = None,
  ) -> int:
    """Adds an activation tensor (no data) and returns its index.

    Args:
      name: Tensor name.
      shape: Static shape; `()` for scalars.
      element_type: The tensor's element type.
      quantization_parameters: Optional affine quantization (see
        `quantization`).

    Returns:
      The new tensor's index.

    Raises:
      ValueError: If TFLite has no tensor type for `element_type`.
    """
    tensor = schema_fb.TensorT()
    tensor.name = name.encode("utf-8")
    tensor.shape = [int(dim) for dim in shape]
    tensor.type = _tensor_type(element_type)
    tensor.buffer = 0
    tensor.quantization = quantization_parameters
    self._tensors.append(tensor)
    return len(self._tensors) - 1

  def add_input(
      self,
      name: str,
      shape: Sequence[int],
      element_type: ElementType = ElementType.FLOAT32,
      *,
      quantization_parameters: schema_fb.QuantizationParametersT | None = None,
  ) -> int:
    """Adds a tensor and registers it as a subgraph input; see `add_tensor`."""
    index = self.add_tensor(
        name,
        shape,
        element_type,
        quantization_parameters=quantization_parameters,
    )
    self.mark_input(index)
    return index

  def add_output(
      self,
      name: str,
      shape: Sequence[int],
      element_type: ElementType = ElementType.FLOAT32,
      *,
      quantization_parameters: schema_fb.QuantizationParametersT | None = None,
  ) -> int:
    """Adds a tensor and registers it as a subgraph output; see `add_tensor`."""
    index = self.add_tensor(
        name,
        shape,
        element_type,
        quantization_parameters=quantization_parameters,
    )
    self.mark_output(index)
    return index

  def add_constant(
      self,
      name: str,
      values: npt.ArrayLike,
      element_type: ElementType | None = None,
      *,
      quantization_parameters: schema_fb.QuantizationParametersT | None = None,
      shape: Sequence[int] | None = None,
  ) -> int:
    """Adds a constant tensor backed by its own buffer and returns its index.

    Args:
      name: Tensor name.
      values: The constant's contents; the array dtype selects the element type
        unless `element_type` is given. Python scalars and lists are converted
        with NumPy's default dtypes, so pass arrays for exact control.
      element_type: Overrides the element type. Required for `INT4` / `INT2`,
        whose values are given as an `int8` array and stored bit-packed.
      quantization_parameters: Optional affine quantization.
      shape: Overrides the tensor shape (defaults to the array's shape).

    Returns:
      The new tensor's index.

    Raises:
      ValueError: If the dtype is unsupported, the array dtype does not match
        the storage dtype of `element_type`, or `shape` has a different element
        count than `values`.
    """
    # Not `np.ascontiguousarray`, which promotes 0-d arrays to 1-d; `tobytes`
    # serializes in C order regardless of the array's memory layout.
    array = np.asarray(values)
    if element_type is None:
      element_type = dtypes.element_type_from_numpy(array.dtype)
    storage = dtypes.numpy_dtype(element_type)
    if array.dtype != storage:
      raise ValueError(
          f"Constant {name!r}: {dtypes.element_type_name(element_type)} is"
          f" stored as {storage} but the values have dtype {array.dtype}."
      )
    if shape is not None and math.prod(shape) != array.size:
      raise ValueError(
          f"Constant {name!r}: shape {tuple(shape)} holds {math.prod(shape)}"
          f" elements but {array.size} values were given."
      )
    bits = dtypes.packed_bits(element_type)
    if bits is not None:
      raw = dtypes.pack_sub_byte(array, bits).tobytes()
    else:
      raw = array.tobytes()
    index = self.add_tensor(
        name,
        array.shape if shape is None else shape,
        element_type,
        quantization_parameters=quantization_parameters,
    )
    buffer = schema_fb.BufferT()
    buffer.data = np.frombuffer(raw, dtype=np.uint8)
    self._tables.buffers.append(buffer)
    self._tensors[index].buffer = len(self._tables.buffers) - 1
    return index

  def mark_input(self, index: int) -> None:
    """Registers tensor `index` as a subgraph input (in call order)."""
    self._check_index(index)
    self._inputs.append(index)

  def mark_output(self, index: int) -> None:
    """Registers tensor `index` as a subgraph output (in call order)."""
    self._check_index(index)
    self._outputs.append(index)

  def add_operator(
      self,
      operator: int | str,
      inputs: Sequence[int],
      outputs: Sequence[int],
      options: Any = None,
      *,
      options2: Any = None,
      custom_options: bytes | None = None,
      version: int = 1,
  ) -> None:
    """Appends an operator.

    Args:
      operator: A `schema_fb.BuiltinOperator` value or name (e.g. `"ADD"`). Any
        other string is registered as a custom operator code.
      inputs: Input tensor indices; `ABSENT` (-1) marks an absent optional
        input. The LiteRT loader drops absent inputs, so only trailing ones can
        be told apart by position.
      outputs: Output tensor indices.
      options: A `schema_fb.*OptionsT` instance from the `BuiltinOptions` union,
        or `None`.
      options2: A `schema_fb.*OptionsT` instance from the `BuiltinOptions2`
        union, or `None`.
      custom_options: Raw custom options bytes.
      version: Operator version recorded on the operator code.

    Raises:
      ValueError: On out-of-range tensor indices or options whose class is not
        a member of the respective union.
    """
    for index in inputs:
      if index != ABSENT:
        self._check_index(index)
    for index in outputs:
      self._check_index(index)
    op = schema_fb.OperatorT()
    op.opcodeIndex = self._operator_code_index(operator, version)
    op.inputs = [int(index) for index in inputs]
    op.outputs = [int(index) for index in outputs]
    if options is not None:
      op.builtinOptionsType = _union_member(schema_fb.BuiltinOptions, options)
      op.builtinOptions = options
    if options2 is not None:
      op.builtinOptions2Type = _union_member(
          schema_fb.BuiltinOptions2, options2
      )
      op.builtinOptions2 = options2
    if custom_options is not None:
      op.customOptions = np.frombuffer(custom_options, dtype=np.uint8)
    self._operators.append(op)

  def to_bytes(
      self,
      *,
      signature_key: str | None = None,
  ) -> bytes:
    """Serializes the model to `.tflite` flatbuffer bytes.

    Args:
      signature_key: When given, a signature definition with this key maps the
        main subgraph's inputs and outputs under their tensor names.

    Returns:
      The serialized model.

    Raises:
      ValueError: If any subgraph has no outputs.
    """
    subgraphs = [
        sub._to_subgraph_t()  # pylint: disable=protected-access
        for sub in self._tables.subgraphs
    ]
    model = schema_fb.ModelT()
    model.version = 3
    model.description = b"Apple CoreAI test model"
    model.operatorCodes = list(self._tables.operator_codes)
    model.subgraphs = subgraphs
    model.buffers = list(self._tables.buffers)
    if signature_key is not None:
      # The signature always describes the main subgraph, whichever builder
      # serializes the model.
      model.signatureDefs = [
          self._tables.subgraphs[0]._signature(signature_key)  # pylint: disable=protected-access
      ]
    fb_builder = flatbuffers.Builder(1024)
    fb_builder.Finish(model.Pack(fb_builder), file_identifier=b"TFL3")
    return bytes(fb_builder.Output())

  def _to_subgraph_t(self) -> schema_fb.SubGraphT:
    """Builds a `SubGraphT` for this subgraph."""
    if not self._outputs:
      raise ValueError(
          f"Subgraph {self._index} ({self._subgraph_name!r}) needs at least"
          " one output tensor."
      )
    subgraph = schema_fb.SubGraphT()
    subgraph.name = self._subgraph_name.encode("utf-8")
    subgraph.tensors = list(self._tensors)
    subgraph.inputs = list(self._inputs)
    subgraph.outputs = list(self._outputs)
    subgraph.operators = list(self._operators)
    return subgraph

  def build(
      self,
      *,
      signature_key: str | None = None,
  ) -> ir.Model:
    """Serializes the model and loads it into the LiteRT IR.

    Args:
      signature_key: See `to_bytes`.

    Returns:
      The loaded model, as the compiler would see it.
    """
    return ir.Model.load_from_bytes(self.to_bytes(signature_key=signature_key))

  def _signature(self, key: str) -> schema_fb.SignatureDefT:
    signature = schema_fb.SignatureDefT()
    signature.signatureKey = key.encode("utf-8")
    signature.subgraphIndex = 0
    signature.inputs = [self._tensor_map(index) for index in self._inputs]
    signature.outputs = [self._tensor_map(index) for index in self._outputs]
    return signature

  def _tensor_map(self, index: int) -> schema_fb.TensorMapT:
    tensor_map = schema_fb.TensorMapT()
    tensor_map.name = self._tensors[index].name
    tensor_map.tensorIndex = index
    return tensor_map

  def _check_index(self, index: int) -> None:
    if not 0 <= index < len(self._tensors):
      raise ValueError(
          f"Tensor index {index} is out of range; the model has"
          f" {len(self._tensors)} tensors."
      )

  def _operator_code_index(self, operator: int | str, version: int) -> int:
    """Returns the operator code index for `operator`, adding it if new."""
    if isinstance(operator, str):
      builtin_code = _BUILTIN_NAMES.get(operator, BuiltinOperator.CUSTOM)
      custom_code = operator if builtin_code == BuiltinOperator.CUSTOM else None
    else:
      builtin_code = int(operator)
      custom_code = None
    key = _OperatorCodeKey(builtin_code, custom_code, version)
    index = self._tables.operator_code_indices.get(key)
    if index is None:
      code = schema_fb.OperatorCodeT()
      code.builtinCode = builtin_code
      # Readers older than the extended opcode range only see the deprecated
      # field, which saturates at the placeholder value.
      code.deprecatedBuiltinCode = min(
          builtin_code, BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
      )
      code.version = version
      if custom_code is not None:
        code.customCode = custom_code.encode("utf-8")
      index = len(self._tables.operator_codes)
      self._tables.operator_codes.append(code)
      self._tables.operator_code_indices[key] = index
    return index


def _union_member(union: type[Any], options: Any) -> int:
  """Returns the union discriminator for an options object by class name."""
  class_name = type(options).__name__
  if not class_name.endswith(_OPTIONS_SUFFIX):
    raise ValueError(
        f"{class_name} is not a generated options class (expected a"
        f" '{_OPTIONS_SUFFIX}' suffix)."
    )
  member = class_name[: -len(_OPTIONS_SUFFIX)]
  value = getattr(union, member, None)
  if value is None:
    raise ValueError(f"{class_name} is not a member of {union.__name__}.")
  return int(value)
