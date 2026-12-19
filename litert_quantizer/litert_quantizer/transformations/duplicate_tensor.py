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

"""Duplicate tensor transformation."""

from litert_quantizer import qtyping
from litert_quantizer.transformations import transformation_utils
from litert_quantizer.utils import tfl_flatbuffer_utils


def duplicate_tensor(
    transformation_input: transformation_utils.TransformationInput,
) -> qtyping.TransformationInfo:
  """Duplicates the tensor."""
  tensor_id = transformation_input.tensor_id
  subgraph = transformation_input.subgraph
  tensor = subgraph.tensors[tensor_id]
  buffer_data = transformation_input.model.buffers[tensor.buffer].data
  if buffer_data is None:
    tensor_name = tfl_flatbuffer_utils.get_tensor_name(tensor)
    raise ValueError(
        'Duplicate Tensor transformation supports only constant tensors.'
        f' Tensor {tensor_name} is not constant.'
    )
  base_name = (
      tensor.name.encode('utf-8')
      if isinstance(tensor.name, str)
      else (tensor.name or b'')
  )
  new_tensor_id = transformation_utils.add_new_constant_tensor(
      tensor_name=base_name + b'_duplicated',
      data=buffer_data,
      tensor_type=tensor.type,
      tensor_shape=tensor.shape,
      subgraph=subgraph,
      model=transformation_input.model,
      force_duplicate_buffer=True,
  )
  # Update the tensor name to avoid name collision in case when tensor is
  # duplicated multiple times, keeping it as bytes to match FlatBuffer tensors.
  subgraph.tensors[new_tensor_id].name += f'_{new_tensor_id}'.encode('utf-8')

  # Update the consumers' input tensor id to the duplicated tensor id.
  # Assuming transformation_input to contain all and only consumers that are
  # supposed to use this new duplicated tensor.
  for consumer in transformation_input.consumers:
    consumer_inputs = subgraph.operators[consumer].inputs
    for i in range(len(consumer_inputs)):
      if consumer_inputs[i] == tensor_id:
        consumer_inputs[i] = new_tensor_id
        break

  return qtyping.TransformationInfo(
      op_id=0, num_ops_added=0, output_tensor_id=new_tensor_id
  )
