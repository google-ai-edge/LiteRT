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

"""Test for various transformations used by quantizer."""

import pathlib

from absl.testing import absltest
import numpy as np

from litert_quantizer import qtyping
from litert_quantizer.transformations import dequant_insert
from litert_quantizer.transformations import transformation_utils
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils

TEST_DATA_PREFIX_PATH = test_utils.get_path_to_datafile("..")


class DequantInsertTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._orig_test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/insert_dequant_test.tflite"
    )
    self._model = tfl_flatbuffer_utils.read_model(self._orig_test_model_path)

  def test_dequant_insert_constant(self):
    """Test dequant insert lib on a constant tensor."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # insert dequant on the constant before the add node
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )

    # check dequant op code is added to the model
    self.assertEqual(
        model.operatorCodes[len(model.operatorCodes) - 1].builtinCode,
        dequant_opcode,
    )

    # check new tensor is correct created
    self.assertIn(b"_dequant", subgraph.tensors[9].name)
    self.assertEqual(subgraph.tensors[9].type, qtyping.TensorType.FLOAT32)
    self.assertEqual(subgraph.tensors[7].type, qtyping.TensorType.INT8)
    # checking if consumer haves the correct input
    self.assertEqual(subgraph.operators[5].inputs[0], 6)
    self.assertEqual(subgraph.operators[5].inputs[1], 9)

    # checking the inserted node has the correct input/output
    self.assertEqual(subgraph.operators[4].outputs[0], 9)
    self.assertEqual(subgraph.operators[4].inputs[0], 7)
    # checking inserted node is the dequant node
    self.assertEqual(
        subgraph.operators[4].opcodeIndex, len(model.operatorCodes) - 1
    )

  def test_dequant_insert_activation(self):
    """Test dequant insert lib on activation tensors."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # insert dequant on the output of a conv node
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=4,
            model=model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )

    # check dequant op code is added to the model
    self.assertEqual(
        model.operatorCodes[len(model.operatorCodes) - 1].builtinCode,
        dequant_opcode,
    )

    # check new tensor is correct created
    self.assertIn(b"_dequant", subgraph.tensors[9].name)
    self.assertEqual(subgraph.tensors[9].type, qtyping.TensorType.FLOAT32)
    # check original source tensor is updated
    self.assertEqual(subgraph.tensors[4].type, qtyping.TensorType.INT8)

    # checking if consumer haves the correct input
    self.assertEqual(subgraph.operators[4].inputs[0], 9)
    self.assertEqual(subgraph.operators[4].inputs[1], 5)

    # checking the inserted node has the correct input/output
    self.assertEqual(subgraph.operators[3].outputs[0], 9)
    self.assertEqual(subgraph.operators[3].inputs[0], 4)
    # checking inserted node is the dequant node
    self.assertEqual(
        subgraph.operators[3].opcodeIndex, len(model.operatorCodes) - 1
    )

  def test_dequant_insert_constant_multiple_consumers(self):
    """Test dequant insert lib on tensors with multiple consumers."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # insert dequant on the input of a conv node
    post_trans_info = dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=2,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[1, 2],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )
    self.assertEqual(post_trans_info.op_id, 1)
    self.assertEqual(post_trans_info.num_ops_added, 1)

    # check dequant op code is added to the model
    self.assertEqual(
        model.operatorCodes[len(model.operatorCodes) - 1].builtinCode,
        dequant_opcode,
    )

    # check new tensor is correct created
    self.assertIn(b"_dequant", subgraph.tensors[9].name)
    self.assertEqual(subgraph.tensors[9].type, qtyping.TensorType.FLOAT32)
    # check original source tensor has the correct type
    self.assertEqual(subgraph.tensors[2].type, qtyping.TensorType.INT8)

    # checking the inserted node has the correct input/output
    self.assertEqual(subgraph.operators[1].outputs[0], 9)
    self.assertEqual(subgraph.operators[1].inputs[0], 2)
    # checking inserted node is the dequant node
    self.assertEqual(
        subgraph.operators[1].opcodeIndex, len(model.operatorCodes) - 1
    )

    # checking if consumer haves the correct input
    self.assertEqual(subgraph.operators[2].inputs[1], 9)
    self.assertEqual(subgraph.operators[3].inputs[1], 9)

  def test_dequant_insert_activation_multiple_consumers(self):
    """Test dequant insert lib on tensors with multiple consumers."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # insert dequant on the output of a conv node
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=1,
            model=model,
            subgraph=subgraph,
            producer=0,
            consumers=[1, 2],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )

    # check dequant op code is added to the model
    self.assertEqual(
        model.operatorCodes[len(model.operatorCodes) - 1].builtinCode,
        dequant_opcode,
    )

    # check new tensor is correct created
    self.assertIn(b"_dequant", subgraph.tensors[9].name)
    self.assertEqual(subgraph.tensors[9].type, qtyping.TensorType.FLOAT32)
    # check original source tensor is updated
    self.assertEqual(subgraph.tensors[1].type, qtyping.TensorType.INT8)

    # checking the inserted node has the correct input/output
    self.assertEqual(subgraph.operators[1].outputs[0], 9)
    self.assertEqual(subgraph.operators[1].inputs[0], 1)
    # checking inserted node is the dequant node
    self.assertEqual(
        subgraph.operators[1].opcodeIndex, len(model.operatorCodes) - 1
    )

    # checking if consumer haves the correct input
    self.assertEqual(subgraph.operators[2].inputs[0], 9)
    self.assertEqual(subgraph.operators[3].inputs[0], 9)

  def test_dequant_insert_activation_multiple_consumers_select(self):
    """Test dequant insert lib on tensors with multiple consumers but only insert for one of them."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # insert dequant on the output of a conv node
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=1,
            model=model,
            subgraph=subgraph,
            producer=0,
            consumers=[1],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )

    # check dequant op code is added to the model
    self.assertEqual(
        model.operatorCodes[len(model.operatorCodes) - 1].builtinCode,
        dequant_opcode,
    )

    # check new tensor is correct created
    self.assertIn(b"_dequant", subgraph.tensors[9].name)
    self.assertEqual(subgraph.tensors[9].type, qtyping.TensorType.FLOAT32)
    # check original source tensor is updated
    self.assertEqual(subgraph.tensors[1].type, qtyping.TensorType.INT8)

    # checking the inserted node has the correct input/output
    self.assertEqual(subgraph.operators[1].outputs[0], 9)
    self.assertEqual(subgraph.operators[1].inputs[0], 1)
    # checking inserted node is the dequant node
    self.assertEqual(
        subgraph.operators[1].opcodeIndex, len(model.operatorCodes) - 1
    )

    # checking if consumer haves the correct input
    self.assertEqual(subgraph.operators[2].inputs[0], 9)
    self.assertEqual(subgraph.operators[3].inputs[0], 1)

  def test_dequant_insert_on_graph_output(self):
    """Test dequant insert lib on graph output."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # insert dequant on the graph output
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=8,
            model=model,
            subgraph=subgraph,
            producer=4,
            consumers=[-1],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )

    # check dequant op code is added to the model
    self.assertEqual(
        model.operatorCodes[len(model.operatorCodes) - 1].builtinCode,
        dequant_opcode,
    )

    # checking inserted node is the dequant node
    self.assertEqual(
        subgraph.operators[5].opcodeIndex, len(model.operatorCodes) - 1
    )

    # check if the graph output is updated
    self.assertEqual(subgraph.outputs[0], 9)

  def test_dequant_insert_centered_int2_bumps_dequant_version_not_consumer(
      self,
  ):
    subgraph = self._model.subgraphs[0]
    model = self._model
    tensor_id = 7
    subgraph.tensors[tensor_id].shape = np.array([4, 8], dtype=np.int32)
    fc_opcode_idx = transformation_utils.add_op_code(
        qtyping.BuiltinOperator.FULLY_CONNECTED, model.operatorCodes
    )
    model.operatorCodes[fc_opcode_idx].version = 9
    subgraph.operators[4].opcodeIndex = fc_opcode_idx

    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=tensor_id,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4],
            quant_params=qtyping.UniformQuantParams(
                num_bits=2,
                quantized_dimension=0,
                scale=np.ones((4, 1), dtype=np.float32),
                zero_point=np.array([[-0.5]], dtype=np.float32),
                quantized_data=np.zeros((4, 8), dtype=np.int8),
            ),
        )
    )

    dequant_opcode = model.operatorCodes[-1]
    self.assertEqual(
        dequant_opcode.builtinCode, qtyping.BuiltinOperator.DEQUANTIZE
    )
    self.assertEqual(dequant_opcode.version, 10)
    self.assertEqual(model.operatorCodes[fc_opcode_idx].version, 9)

  def test_dequant_insert_graph_output_does_not_mutate_last_op_consumer(self):
    """Test that consumer_id == -1 does not rewrite subgraph.operators[-1]."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    # Tensor 7 is consumed by the last operator (op 4). Also expose it as a
    # graph output and insert a dequant only for the graph output (-1).
    subgraph.outputs.append(7)
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[-1],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )
    # The graph output must point to the new dequant tensor, while the last
    # operator (shifted from index 4 to 5) must still consume tensor 7.
    self.assertEqual(subgraph.outputs[-1], 9)
    self.assertEqual(subgraph.operators[5].inputs[0], 6)
    self.assertEqual(subgraph.operators[5].inputs[1], 7)

  def test_dequant_insert_op_consumer_does_not_mutate_graph_output(self):
    """Test that subgraph.outputs is unchanged when -1 is not in consumers."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    # Expose tensor 4 (consumed by op 3) as a graph output too, but insert
    # dequant only for op 3.
    subgraph.outputs.append(4)
    dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=4,
            model=model,
            subgraph=subgraph,
            producer=1,
            consumers=[3],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )
    self.assertEqual(subgraph.operators[4].inputs[0], 9)
    self.assertEqual(subgraph.outputs[-1], 4)

  def test_dequant_insert_mixed_op_and_graph_output_consumers(self):
    """Test insertion before first op consumer when consumers include -1."""
    subgraph = self._model.subgraphs[0]
    model = self._model
    dequant_opcode = qtyping.BuiltinOperator.DEQUANTIZE
    # Tensor 7 is a constant (producer=-1) consumed by op 4. Also expose it as
    # a graph output and insert a dequant for both op 4 and graph output (-1).
    subgraph.outputs.append(7)
    post_trans_info = dequant_insert.insert_dequant(
        transformation_utils.TransformationInput(
            tensor_id=7,
            model=model,
            subgraph=subgraph,
            producer=-1,
            consumers=[4, -1],
            quant_params=qtyping.UniformQuantParams(
                8, None, np.array([1]), np.array([0])
            ),
        )
    )
    self.assertEqual(post_trans_info.op_id, 4)
    self.assertEqual(post_trans_info.output_tensor_id, 9)
    self.assertEqual(
        model.operatorCodes[subgraph.operators[4].opcodeIndex].builtinCode,
        dequant_opcode,
    )
    self.assertEqual(subgraph.operators[4].inputs[0], 7)
    self.assertEqual(subgraph.operators[4].outputs[0], 9)
    self.assertEqual(subgraph.operators[5].inputs[0], 6)
    self.assertEqual(subgraph.operators[5].inputs[1], 9)
    self.assertEqual(subgraph.outputs[-1], 9)

if __name__ == "__main__":
  absltest.main()
