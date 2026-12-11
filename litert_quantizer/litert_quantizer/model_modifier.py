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

"""Model Modifier class that produce the final quantized TFlite model."""

from collections.abc import Sequence
import logging
import math
import mmap
import os
import pathlib
import tempfile
from typing import TypeVar

from flatbuffers import flexbuffers
import numpy as np

from ai_edge_litert.tools import flatbuffer_utils
from ai_edge_litert.tools import mmap_utils
from litert_quantizer import qtyping
from litert_quantizer import transformation_instruction_generator
from litert_quantizer import transformation_performer
from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor
from litert_quantizer.transformations import transformation_utils
from litert_quantizer.utils import progress_utils
from litert_quantizer.utils import tfl_flatbuffer_utils


_DEQUANT_SUFFIX = "_dequant"
_QUANT_SUFFIX = "_quantized"


def _round_up_16(offset: int) -> int:
  """Round the given `offset` to the next multiple of 16."""
  return (offset + 15) & ~15


def _compute_packed_size(
    tensor_shape: Sequence[int] | None, num_bits: int
) -> int:
  """Calculates the packed byte size for a quantized tensor.

  Args:
    tensor_shape: Shape of the tensor, or `None` for a scalar.
    num_bits: Quantization bitwidth.

  Returns:
    Packed byte size required to store the quantized tensor.

  Raises:
    ValueError: If `num_bits` is not a supported quantization bitwidth.
  """
  total_elements = (
      math.prod(int(dim) for dim in tensor_shape)
      if tensor_shape is not None
      else 1
  )
  if num_bits in (2, 4):
    values_per_byte = 8 // num_bits
    return (total_elements + values_per_byte - 1) // values_per_byte
  elif 1 < num_bits <= 8:
    return total_elements
  elif 8 < num_bits <= 16:
    return total_elements * 2
  elif 16 < num_bits <= 32:
    return total_elements * 4
  elif 32 < num_bits <= 64:
    return total_elements * 8
  else:
    raise ValueError(f"Unsupported bitwidth {num_bits}.")


def _quantize_and_pack_single_buffer(
    record: qtyping.DeferredQuantBuffer,
) -> np.ndarray:
  """Quantizes and packs a single deferred buffer.

  Args:
    record: Deferred quantization record containing source bytes, shape/dtype,
      and quantization parameters.

  Returns:
    Packed quantized buffer bytes as a 1-D uint8 NumPy array.

  Raises:
    ValueError: If quantization or packing fails with a `ValueError`.
    RuntimeError: If quantization or packing fails with any other error.
  """
  tensor = record.tensor
  tensor_name = tfl_flatbuffer_utils.get_tensor_name(tensor)
  quant_params = record.quant_params
  source_data = record.source_data
  source_type = record.source_type

  try:
    raw_tensor = tfl_flatbuffer_utils.decode_tensor_data(
        source_data, source_type, tensor.shape
    )

    is_blockwise = bool(quant_params.block_size)
    quantized_tensor = uniform_quantize_tensor.uniform_quantize(
        raw_tensor, quant_params, is_blockwise_quant=is_blockwise
    )
    packed_bytes = transformation_utils.pack_data(
        quant_params.num_bits,
        np.ravel(np.asarray(quantized_tensor)).view(np.uint8),
    )
    return packed_bytes
  except ValueError as e:
    raise ValueError(
        f"Failed to quantize deferred buffer for tensor '{tensor_name}'"
        f" (buffer {tensor.buffer}): {e}"
    ) from e
  except Exception as e:
    raise RuntimeError(
        f"Failed to quantize deferred buffer for tensor '{tensor_name}'"
        f" (buffer {tensor.buffer}): {e}"
    ) from e


def _create_sibling_temp_path(
    serialize_to_path: qtyping.Path,
) -> pathlib.Path | None:
  """Creates a temporary file next to `serialize_to_path` for atomic writes.

  Args:
    serialize_to_path: Final target output path.

  Returns:
    Path to the newly created sibling temp file, or `None` if a local sibling
    temp file cannot be created (for example, for non-local/gfile paths).
  """
  output_path = pathlib.Path(serialize_to_path)
  try:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp_",
        dir=output_path.parent,
    )
    os.close(fd)
    return pathlib.Path(tmp_name)
  except OSError as e:
    logging.info(
        'Failed to create temp file next to "%s": %s',
        serialize_to_path,
        e,
    )
    return None


def _write_file_atomically(
    serialize_to_path: qtyping.Path, data: qtyping.BufferType
) -> None:
  """Writes `data` to `serialize_to_path` atomically when local."""
  temp_path = _create_sibling_temp_path(serialize_to_path)
  if temp_path is None:
    mmap_utils.set_file_contents(serialize_to_path, data)
    return
  try:
    mmap_utils.set_file_contents(temp_path, data)
    temp_path.replace(pathlib.Path(serialize_to_path))
  except Exception:
    temp_path.unlink(missing_ok=True)
    raise


class _PackedBufferData:
  """Holds a `ModelT`'s buffer data for packing."""

  data_size: int
  packed_size: int
  data_for_buffer_id: dict[int, memoryview]
  deferred_buffers: dict[int, qtyping.DeferredQuantBuffer]

  def __init__(self, model: qtyping.ModelT, min_size_bytes: int = 1024):
    self.data_for_buffer_id = {}
    self.deferred_buffers = {}
    self.data_size = 0
    self.packed_size = 0
    deferred_quant_buffers = getattr(model, "deferred_quant_buffers", {})

    for buffer_id, buffer in enumerate(model.buffers):
      if buffer_id in deferred_quant_buffers:
        record = deferred_quant_buffers[buffer_id]
        packed_bytes_size = _compute_packed_size(
            record.tensor.shape, record.quant_params.num_bits
        )
        if packed_bytes_size >= min_size_bytes:
          self.deferred_buffers[buffer_id] = record
          self.data_size += packed_bytes_size
          self.packed_size = _round_up_16(self.packed_size + packed_bytes_size)
        else:
          buffer.data = _quantize_and_pack_single_buffer(record)
      elif buffer.data is not None and min_size_bytes <= len(buffer.data):
        # Convert the buffer data to a `memoryview` of its bytes.
        buffer_data = buffer.data
        if not isinstance(buffer_data, np.ndarray):
          buffer_data = np.array(buffer_data, dtype=np.uint8)
        buffer_data = memoryview(np.ravel(buffer_data).view(np.uint8))

        # Add this buffer to the list of buffers.
        self.data_for_buffer_id[buffer_id] = buffer_data
        self.data_size += len(buffer_data)
        self.packed_size = _round_up_16(self.packed_size + len(buffer_data))
    logging.debug(
        "Created _PackedBufferData with %d eager buffers, %d deferred buffers,"
        " data_size=%d, packed_size=%d.",
        len(self.data_for_buffer_id),
        len(self.deferred_buffers),
        self.data_size,
        self.packed_size,
    )


T = TypeVar("T")


def _copy_with_views(value: T) -> T:
  """Recursively convert a nested structure without copying `np.ndarray`s.

  If the input is a `list`, this function recurses over its elements. If the
  input has a `__dict__` attribute, this function recurses over its non-`None`
  entries.

  Args:
    value: The object in which to replace `np.ndarray`s with `list`s.

  Returns:
    The modified value.
  """
  if isinstance(value, np.ndarray):
    return value.view()
  if isinstance(value, list):
    return [_copy_with_views(v) for v in value]  # pyrefly: ignore[bad-return]
  if hasattr(value, "__dict__"):
    return type(value)(**{
        k: _copy_with_views(v)
        for k, v in value.__dict__.items()
        if v is not None
    })
  return value


def _get_blockwise_scale_tensor_idx(
    subgraph: qtyping.SubGraphT, weight_idx: int
) -> int:
  """Returns the scale tensor index of a block_shape quantized weight."""
  weight = subgraph.tensors[weight_idx]
  quantization = weight.quantization
  if (
      quantization is None
      or quantization.details is None
      or quantization.detailsType
      != qtyping.QuantizationDetails.BlockwiseQuantization
      or quantization.details.blockShape is None
      or np.size(quantization.details.blockShape) == 0
  ):
    raise ValueError(
        f"Weight tensor {tfl_flatbuffer_utils.get_tensor_name(weight)} is"
        " missing BlockwiseQuantization details with a non-empty block_shape."
    )
  return quantization.details.scales


class ModelModifier:
  """Model Modifier class that produce the final quantized TFlite model."""

  def __init__(self, float_model: qtyping.ModelT):
    """Constructor.

    Args:
      float_model: the original TFlite model.
    """
    self._model: qtyping.ModelT = float_model

    self._transformation_instruction_generator = (
        transformation_instruction_generator.TransformationInstructionsGenerator()
    )
    self._transformation_performer = (
        transformation_performer.TransformationPerformer()
    )

  def _get_tensor_processing_order(
      self,
      tensor_names: set[str],
      flatbuffer_model: qtyping.ModelT,
  ) -> list[str]:
    """Get the tensor processing order obtained from `buffer_to_tensors`.

    The processing order is used to ensure that last tensor in a buffer is
    processed the last. This is required for the correctness of buffer
    duplication, as the last tensor in a buffer won't be duplicated.

    Args:
      tensor_names: Names of the tensors that need to be processed.
      flatbuffer_model: TFlite model.

    Returns:
      A list of tensor names in the processing order.
    """
    buffer_to_tensors = tfl_flatbuffer_utils.buffer_to_tensors(flatbuffer_model)

    processing_order = []
    for buffer_tensors in buffer_to_tensors.values():
      for tensor in buffer_tensors:
        tensor_name = tfl_flatbuffer_utils.get_tensor_name(tensor)
        if tensor_name in tensor_names:
          processing_order.append(tensor_name)

    return processing_order

  def modify_model(
      self,
      params: dict[str, qtyping.TensorTransformationParams],
      serialize_to_path: qtyping.Path | None = None,
      enable_progress_bar: bool | None = None,
  ) -> qtyping.BufferType:
    """Modify the model.

    Args:
      params: a dictionary with tensor name and a list of tensor transformation
        params
      serialize_to_path: If set, the quantized model will be serialized to this
        path.
      enable_progress_bar: Whether to enable the progress bar. By default, it is
        disabled for smaller models and enabled for larger models.

    Returns:
      a byte buffer that represents the serialized tflite model.
    """
    # Make a copy of the model, but don't duplicate the buffer data.
    quantized_model = _copy_with_views(self._model)

    instructions = self._transformation_instruction_generator.quant_params_to_transformation_insts(
        params, quantized_model, enable_progress_bar
    )

    tensor_processing_order = self._get_tensor_processing_order(
        set(instructions.keys()), quantized_model
    )

    self._transformation_performer.transform_graph(
        instructions, quantized_model, tensor_processing_order,
        enable_progress_bar,
    )
    del tensor_processing_order

    # Update signature defs if dequant is inserted before output.
    if self._has_transform_before_output(
        instructions, qtyping.QuantTransformation.ADD_DEQUANTIZE
    ):
      quantized_model = self._update_signature_defs(
          quantized_model, _DEQUANT_SUFFIX
      )

    # Update signature defs if quant is inserted before output.
    if self._has_transform_before_output(
        instructions, qtyping.QuantTransformation.ADD_QUANTIZE
    ):
      quantized_model = self._update_signature_defs(
          quantized_model, _QUANT_SUFFIX
      )
    del instructions

    # Update quantized MoE custom ops to match the INT8/INT4 kernel schema.
    quantized_model = self._update_quantized_moe_ops(quantized_model)

    logging.info("Serializing model...")
    packed_buffer_data = _PackedBufferData(quantized_model)
    if packed_buffer_data.packed_size < 256 * 1024:
      for buffer_id, record in packed_buffer_data.deferred_buffers.items():
        quantized_model.buffers[buffer_id].data = (
            _quantize_and_pack_single_buffer(record)
        )
      serialized_quantized_model = self._serialize_small_model(quantized_model)
      if serialize_to_path:
        _write_file_atomically(serialize_to_path, serialized_quantized_model)
    else:
      serialized_quantized_model = self._serialize_model(
          quantized_model,
          packed_buffer_data,
          serialize_to_path=serialize_to_path,
          enable_progress_bar=enable_progress_bar,
      )

    return serialized_quantized_model

  def _update_signature_defs(
      self,
      model: qtyping.ModelT,
      suffix: str,
  ) -> qtyping.ModelT:
    """Updates the signature definitions in the model.

    This function is called when a transformation (quantize or dequantize)
    is inserted before an output tensor. It updates the tensor index in the
    signature definitions to point to the newly inserted output tensor.

    Args:
      model: The TFlite ModelT object.
      suffix: The suffix to append to the tensor name.

    Returns:
      The updated TFlite ModelT object.
    """
    if not model.signatureDefs:
      return model
    for signature_def in model.signatureDefs:
      signature_key = signature_def.signatureKey.decode("utf-8")
      logging.info("Signature = %s", signature_key)
      subgraph_idx = signature_def.subgraphIndex
      subgraph = model.subgraphs[subgraph_idx]
      graph_info = qtyping.GraphInfo(subgraph.tensors, model.buffers)

      for output in subgraph.outputs:
        tensor_name = tfl_flatbuffer_utils.get_tensor_name(
            graph_info.subgraph_tensors[output]
        )
        logging.info("\tOutput tensor = `%s`", tensor_name)

        # for signature_name, tensor_details in output_details.items():
        for signature_item in signature_def.outputs:
          output_tensor = subgraph.tensors[signature_item.tensorIndex]
          output_tensor_name = tfl_flatbuffer_utils.get_tensor_name(
              output_tensor
          )
          if output_tensor_name + suffix == tensor_name:
            logging.info(
                "\t\tfound tensor mapping: `%s`->`%s` for signature name: `%s`",
                output_tensor_name,
                tensor_name,
                signature_item.name,
            )
            logging.info(
                "\t\t\tswapping tensor index: %s->%s",
                signature_item.tensorIndex,
                output,
            )
            signature_item.tensorIndex = output
            break

    return model

  def _has_transform_before_output(
      self,
      instructions: dict[str, qtyping.TensorTransformationInsts],
      transformation: qtyping.QuantTransformation,
  ) -> bool:
    """Check if the model has transformation insert to output."""
    for tensor_name, tensor_trans_insts in instructions.items():
      for instr in tensor_trans_insts.instructions:  # pyrefly: ignore[not-iterable]
        if transformation == instr.transformation and instr.consumers == [-1]:
          logging.info(
              "Found %s insert to output for tensor: %s",
              transformation,
              tensor_name,
          )
          return True
    return False

  def _update_quantized_moe_ops(
      self,
      model: qtyping.ModelT,
  ) -> qtyping.ModelT:
    """Updates quantized MoE custom ops to match the INT8/INT4 kernel schema.

    The float MoE kernel uses 7 inputs with weight_type='fp32'. When quantized,
    the LiteRT MoE kernel requires weight_type='int8' or 'int4' in custom
    options and 10 inputs, interleaving scale tensors for gate, ff1, and linear
    weights.

    Args:
      model: The TFLite ModelT object to update.

    Returns:
      The updated TFLite ModelT object.

    Raises:
      ValueError: If a quantized MoE weight is not INT8 or INT4, or is missing
        BlockwiseQuantization details with a non-empty block_shape.
    """
    for subgraph in model.subgraphs:
      for op in subgraph.operators:
        opcode = model.operatorCodes[op.opcodeIndex]
        custom_code = tfl_flatbuffer_utils.get_custom_code(opcode)
        # Only process quantized MoE ops with 7 inputs.
        if custom_code != "moe" or len(op.inputs) != 7:
          continue

        (
            src_idx,
            top_weights_idx,
            top_indices_idx,
            gate_weight_idx,
            ff1_weight_idx,
            linear_weight_idx,
            per_expert_scale_idx,
        ) = op.inputs
        gate_weight_type = subgraph.tensors[gate_weight_idx].type
        if gate_weight_type == qtyping.TensorType.FLOAT32:
          continue
        if gate_weight_type not in (
            qtyping.TensorType.INT8,
            qtyping.TensorType.INT4,
        ):
          raise ValueError(
              "Quantized MoE weights must be INT8 or INT4, got"
              f" {tfl_flatbuffer_utils.TENSOR_CODE_TO_TYPE[gate_weight_type]}."
          )

        # Update weight type in custom options to INT8 or INT4.
        custom_options = flexbuffers.Loads(bytes(op.customOptions))
        custom_options["weight_type"] = (
            "int4" if gate_weight_type == qtyping.TensorType.INT4 else "int8"
        )
        op.customOptions = flexbuffers.Dumps(custom_options)

        # Expand inputs to 10.
        gate_scale_idx = _get_blockwise_scale_tensor_idx(
            subgraph, gate_weight_idx
        )
        ff1_scale_idx = _get_blockwise_scale_tensor_idx(
            subgraph, ff1_weight_idx
        )
        linear_scale_idx = _get_blockwise_scale_tensor_idx(
            subgraph, linear_weight_idx
        )

        op.inputs = [
            src_idx,
            top_weights_idx,
            top_indices_idx,
            gate_weight_idx,
            gate_scale_idx,
            ff1_weight_idx,
            ff1_scale_idx,
            linear_weight_idx,
            linear_scale_idx,
            per_expert_scale_idx,
        ]
    return model

  def _serialize_model(
      self,
      quantized_model: qtyping.ModelT,
      packed_buffer_data: _PackedBufferData,
      serialize_to_path: qtyping.Path | None = None,
      enable_progress_bar: bool | None = None,
  ) -> qtyping.BufferType:
    """Serialize a model using external buffers.

    Args:
      quantized_model: a quantized TFlite ModelT.
      packed_buffer_data: a `_PackedBufferData` created from `quantized_model`.
      serialize_to_path: If set, the quantized model will be serialized to this
        path.
      enable_progress_bar: Whether to enable the progress bar.

    Returns:
      a `bytearray` that represents the serialized tflite model

    Raises:
      ValueError: If a deferred buffer's quantized byte length does not match
        its precomputed packed size.
    """
    # Clear the buffer data and set the offset and size to a non-zero value so
    # that they are still packed into the flatbuffer.
    for buffer_id, buffer in enumerate(quantized_model.buffers):
      if (
          buffer_id in packed_buffer_data.data_for_buffer_id
          or buffer_id in packed_buffer_data.deferred_buffers
      ):
        buffer.data = None
        buffer.offset = 1
        buffer.size = 1

    # Serialize the model.
    model_buffer = flatbuffer_utils.convert_object_to_bytearray(quantized_model)

    # Always round the buffer length up to the next multiple of 16 bytes so that
    # the buffer data is 16-byte aligned for potential faster reading with SIMD
    # instructions.
    buffer_data_offset = _round_up_16(len(model_buffer))

    # Write to a sibling temporary file and atomically rename on success so
    # serialize_to_path is never truncated on mid-write error and an input
    # file mapped as source_data is never overwritten in place.
    temp_path = (
        _create_sibling_temp_path(serialize_to_path)
        if serialize_to_path
        else None
    )
    target_mmap_path = temp_path if temp_path is not None else serialize_to_path

    # Resize the model_buffer to accommodate for the buffer data. Note that we
    # do it this way since `bytearray.resize` is only available as of
    # Python 3.14.
    combined_buffer = None
    if target_mmap_path:
      combined_buffer = mmap_utils.get_mapped_buffer_or_none(
          target_mmap_path,
          buffer_data_offset + packed_buffer_data.packed_size,
      )
    if combined_buffer is None:
      if temp_path is not None:
        temp_path.unlink(missing_ok=True)
        temp_path = None
      combined_buffer = bytearray(
          buffer_data_offset + packed_buffer_data.packed_size
      )

    model_packed = None
    mmap_closed = False
    try:
      if isinstance(combined_buffer, mmap.mmap):
        mmap_utils.advise_sequential(combined_buffer)
      combined_buffer[: len(model_buffer)] = model_buffer
      model_buffer = combined_buffer

      # Get the model's serialized representation.
      model_packed = qtyping.Model.GetRootAs(model_buffer)

      # Pack the buffer contents at the end of the model_buffer, setting the
      # correct sizes and offsets in the original quantized_model.
      all_buffer_ids = sorted(
          set(packed_buffer_data.data_for_buffer_id.keys())
          | set(packed_buffer_data.deferred_buffers.keys())
      )
      with progress_utils.ProgressBar(
          total_steps=len(all_buffer_ids),
          description="Serializing model buffers:",
          enable=enable_progress_bar,
      ) as progress_bar:
        for buffer_id in all_buffer_ids:
          packed_bytes = None
          if buffer_id in packed_buffer_data.deferred_buffers:
            record = packed_buffer_data.deferred_buffers[buffer_id]
            packed_bytes = _quantize_and_pack_single_buffer(record)
            data_to_pack = memoryview(packed_bytes)
            expected_len = _compute_packed_size(
                record.tensor.shape, record.quant_params.num_bits
            )
            if len(data_to_pack) != expected_len:
              tensor_name = tfl_flatbuffer_utils.get_tensor_name(record.tensor)
              raise ValueError(
                  f"Deferred buffer size mismatch for tensor '{tensor_name}'"
                  f" (buffer {buffer_id}): expected {expected_len} bytes, got"
                  f" {len(data_to_pack)}."
              )
            source_to_release = record.source_data
          else:
            data_to_pack = memoryview(
                packed_buffer_data.data_for_buffer_id[buffer_id]
            )
            source_to_release = data_to_pack

          buffer_len = len(data_to_pack)
          buffer = quantized_model.buffers[buffer_id]
          buffer.offset = buffer_data_offset
          buffer.size = buffer_len
          flatbuffer_utils.update_packed_buffer(
              model_packed.Buffers(buffer_id),
              offset=buffer.offset,
              size=buffer.size,
          )
          model_buffer[
              buffer_data_offset : buffer_data_offset + buffer_len
          ] = data_to_pack
          buffer_data_offset = _round_up_16(buffer_data_offset + buffer_len)
          if source_to_release is not None:
            mmap_utils.advise_dont_need(source_to_release)
          if isinstance(model_buffer, mmap.mmap):
            mmap_utils.advise_dont_need(model_buffer, 0, buffer_data_offset)
          del packed_bytes, data_to_pack
          progress_bar.update_single_step()

      # Clean up and write the buffer to a file if requested/needed.
      del model_packed
      model_packed = None
      if isinstance(model_buffer, mmap.mmap):
        model_buffer.flush()
        if temp_path is not None and serialize_to_path is not None:
          model_buffer.close()
          mmap_closed = True
          temp_path.replace(pathlib.Path(serialize_to_path))
          return mmap_utils.get_file_contents(serialize_to_path)
    except Exception:
      del model_packed
      if isinstance(combined_buffer, mmap.mmap) and not mmap_closed:
        combined_buffer.close()
      if temp_path is not None:
        temp_path.unlink(missing_ok=True)
      raise

    if not isinstance(model_buffer, mmap.mmap) and serialize_to_path:
      _write_file_atomically(serialize_to_path, model_buffer)

    return model_buffer

  def _serialize_small_model(
      self,
      quantized_model: qtyping.ModelT,
  ) -> bytearray:
    """serialize models < 2GB.

    Args:
      quantized_model: a quantized TFlite ModelT

    Returns:
      a byte buffer that represents the serialized tflite model
    """
    model_bytearray = flatbuffer_utils.convert_object_to_bytearray(
        quantized_model
    )
    return model_bytearray
