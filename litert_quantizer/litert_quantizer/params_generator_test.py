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

from collections.abc import Generator
import copy
import pathlib
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from litert_quantizer import calibrator
from litert_quantizer import params_generator
from litert_quantizer import qtyping
from litert_quantizer import recipe_manager
from litert_quantizer.utils import histogram_utils
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils
from litert_quantizer.utils import tfl_interpreter_utils

_ComputePrecision = qtyping.ComputePrecision
_TensorDataType = qtyping.TensorDataType
_TensorQuantConfig = qtyping.TensorQuantizationConfig
_QuantTransformation = qtyping.QuantTransformation
_AlgorithmName = recipe_manager.AlgorithmName
_QuantGranularity = qtyping.QuantGranularity
_QTransf = qtyping.QuantTransformation


TEST_DATA_PREFIX_PATH = test_utils.get_path_to_datafile('')
_PARAMS_8BIT = qtyping.UniformQuantParams(8, None, np.array([1]), np.array([0]))


def _single_fc_model_representative_dataset_gen(num_samples=5):
  for _ in range(num_samples):
    yield {'input_1': np.random.rand(1, 8).astype(np.float32)}


def _int_transpose_model_representative_dataset_gen(num_samples=5):
  data = []
  for _ in range(num_samples):
    data.append({'input_2': np.random.rand(1, 2, 3, 4).astype(np.int32)})
  return data


def _get_calibration_data(
    dataset_gen: Generator[dict[str, Any], Any, None],
) -> dict[str, Any]:
  calibration_samples = [sample for sample in dataset_gen]
  calibration_data = {
      tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: calibration_samples,
  }
  return calibration_data


def _get_test_consumers(
    transformations_per_consumer: list[list[_QTransf]],
    params_per_consumer: list[qtyping.OpToTensorParams],
) -> list[qtyping.OpToTensorParams]:
  return [
      qtyping.OpToTensorParams(
          subgraph_op_id=i + 1,
          transformations=transformations_per_consumer[i],
          parameters=params_per_consumer[i],
      )
      for i in range(len(transformations_per_consumer))
  ]


def _make_f32_tensor(name: bytes) -> qtyping.TensorT:
  tensor = qtyping.TensorT()
  tensor.name = name
  tensor.shape = [1, 2]
  tensor.type = qtyping.TensorType.FLOAT32
  tensor.buffer = 0
  return tensor


def _make_composite_op(
    comp_name: bytes,
    decomp_idx: int,
    *,
    opcode_index: int = 0,
    inputs: list[int] | None = None,
    outputs: list[int] | None = None,
) -> qtyping.OperatorT:
  op = qtyping.OperatorT()
  op.opcodeIndex = opcode_index
  op.inputs = [0] if inputs is None else inputs
  op.outputs = [1] if outputs is None else outputs
  opts = qtyping.StableHLOCompositeOptionsT()
  opts.name = comp_name
  opts.decompositionSubgraphIndex = decomp_idx
  op.builtinOptions2Type = qtyping.BuiltinOptions2.StableHLOCompositeOptions
  op.builtinOptions2 = opts
  return op


class ParamsGeneratorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/conv_fc_mnist.tflite'
    )
    self._test_model = tfl_flatbuffer_utils.read_model(self._test_model_path)
    self._params_generator = params_generator.ParamsGenerator(self._test_model)
    self._recipe_manager = recipe_manager.RecipeManager()

  def test_update_model_quant_results(self):
    params_from_target = qtyping.TensorTransformationParams(
        tensor_name='test_tensor0',
        consumers=[
            qtyping.OpToTensorParams(
                subgraph_op_id=3,
                transformations=[
                    _QuantTransformation.ADD_QUANTIZE,
                    _QuantTransformation.ADD_DEQUANTIZE,
                ],
            )
        ],
    )
    # Test add new tensor from target
    self._params_generator._update_model_quant_results([params_from_target])
    self.assertIsNotNone(
        'test_tensor0' in self._params_generator.model_quant_results
    )
    tensor_params = self._params_generator.model_quant_results['test_tensor0']
    self.assertEqual(
        tensor_params,
        params_from_target,
    )
    # Test update new tensor from source
    params_from_source = qtyping.TensorTransformationParams(
        tensor_name='test_tensor0',
        producer=qtyping.OpToTensorParams(
            subgraph_op_id=3,
            transformations=[
                _QuantTransformation.ADD_DEQUANTIZE,
            ],
        ),
    )
    self._params_generator._update_model_quant_results([params_from_source])
    tensor_params = self._params_generator.model_quant_results['test_tensor0']
    self.assertEqual(
        tensor_params.producer,
        params_from_source.producer,
    )

    # We can have multiple target op params
    params_from_target2 = qtyping.TensorTransformationParams(
        tensor_name='test_tensor0',
        consumers=[
            qtyping.OpToTensorParams(
                subgraph_op_id=3,
                transformations=[
                    _QuantTransformation.NO_QUANTIZE,
                ],
            )
        ],
    )
    self._params_generator._update_model_quant_results([params_from_target2])
    tensor_params = self._params_generator.model_quant_results['test_tensor0']
    self.assertSequenceEqual(
        tensor_params.consumers,
        params_from_target.consumers + params_from_target2.consumers,
    )

    # but only a single source op params
    error_message = (
        'received multiple quantization parameters from the source op'
    )
    with self.assertRaisesWithPredicateMatch(
        RuntimeError, lambda err: error_message in str(err)
    ):
      self._params_generator._update_model_quant_results([params_from_source])

  def test_generate_config_global(self):
    # Quantize all fully_connected.
    global_recipe = [
        {
            'regex': '.*',
            'operation': 'FULLY_CONNECTED',
            'algorithm_key': 'min_max_uniform_quantize',
            'op_config': {
                'weight_tensor_config': {
                    'dtype': _TensorDataType.INT,
                    'num_bits': 8,
                    'symmetric': False,
                    'granularity': _QuantGranularity.CHANNELWISE,
                },
                # Equivalent to WEIGHT_ONLY.
                'compute_precision': _ComputePrecision.FLOAT,
                'explicit_dequantize': True,
            },
        },
    ]
    self._recipe_manager.load_quantization_recipe(global_recipe)
    tensor_quantization_params = (
        self._params_generator.generate_quantization_parameters(
            self._recipe_manager
        )
    )
    # Every tensor in the model will have their params!
    flatbuffer_model = tfl_flatbuffer_utils.read_model(self._test_model_path)
    tensors = flatbuffer_model.subgraphs[0].tensors
    self.assertLen(tensor_quantization_params, len(tensors))

    # Input tensor
    tensor_name = 'serving_default_conv2d_input:0'
    self._test_tensor_transformation_params(
        0,
        tensor_quantization_params,
        tensor_name,
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )
    # Input tensor is produced from the virtual Input op.
    transformation_config = tensor_quantization_params[tensor_name]
    self.assertIsNotNone(transformation_config.producer)
    self.assertEqual(transformation_config.producer.subgraph_op_id, -1)

    # Intermediate tensor will have no_quantize at the both end
    tensor_name = 'sequential/average_pooling2d/AvgPool'
    self._test_tensor_transformation_params(
        1,
        tensor_quantization_params,
        tensor_name,
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=False,
    )  # output from average pool
    self._test_tensor_transformation_params(
        2,
        tensor_quantization_params,
        tensor_name,
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )  # input to Reshape

    # First FC
    self._test_tensor_transformation_params(
        3,
        tensor_quantization_params,
        'sequential/flatten/Reshape',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )  # input tensor

    self._test_tensor_transformation_params(
        3,
        tensor_quantization_params,
        'arith.constant1',
        [
            _QuantTransformation.ADD_DEQUANTIZE,
        ],
        is_inbounding_tensor=True,
        num_bits=8,
        granularity=_QuantGranularity.CHANNELWISE,
        symmetric=False,
    )  # weight tensor
    self._test_tensor_transformation_params(
        3,
        tensor_quantization_params,
        'arith.constant2',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )  # bias tensor
    self._test_tensor_transformation_params(
        3,
        tensor_quantization_params,
        'sequential/dense/MatMul;sequential/dense/Relu;sequential/dense/BiasAdd',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=False,
    )  # output tensor

    # Second FC
    self._test_tensor_transformation_params(
        4,
        tensor_quantization_params,
        'sequential/dense/MatMul;sequential/dense/Relu;sequential/dense/BiasAdd',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )  # input tensor
    self._test_tensor_transformation_params(
        4,
        tensor_quantization_params,
        'arith.constant',
        [
            _QuantTransformation.ADD_DEQUANTIZE,
        ],
        is_inbounding_tensor=True,
        num_bits=8,
        granularity=_QuantGranularity.CHANNELWISE,
        symmetric=False,
    )  # weight tensor
    self._test_tensor_transformation_params(
        4,
        tensor_quantization_params,
        'sequential/dense_1/MatMul',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=False,
    )  # output tensor

    # Model output tensor
    tensor_name = 'StatefulPartitionedCall:0'
    self._test_tensor_transformation_params(
        5,
        tensor_quantization_params,
        tensor_name,
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=False,
    )
    # Output tensor is consumed by the virtual Output op.
    transformation_config = tensor_quantization_params[tensor_name]
    self.assertLen(transformation_config.consumers, 1)
    consumer = transformation_config.consumers[0]
    self.assertEqual(consumer.subgraph_op_id, -1)

  # TODO: b/330770656 - expand the test to cover mixed activation precision.
  def test_generate_config_selective(self):
    # Choose scope regex using Model Explorer
    selective_quantization_recipe = [
        {
            'regex': '.*/dense/.*',
            'operation': 'FULLY_CONNECTED',
            'algorithm_key': 'min_max_uniform_quantize',
            'op_config': {
                'weight_tensor_config': {
                    'dtype': _TensorDataType.INT,
                    'num_bits': 8,
                    'symmetric': True,
                    'granularity': _QuantGranularity.CHANNELWISE,
                },
                # Equivalent to DRQ.
                'compute_precision': _ComputePrecision.INTEGER,
                'explicit_dequantize': False,
            },
        },
        {
            'regex': '.*/dense_1/.*',
            'operation': 'FULLY_CONNECTED',
            'algorithm_key': 'min_max_uniform_quantize',
            'op_config': {
                'weight_tensor_config': {
                    'dtype': _TensorDataType.INT,
                    'num_bits': 4,
                    'symmetric': False,
                    'granularity': _QuantGranularity.TENSORWISE,
                },
                # Equivalent to WEIGHT_ONLY.
                'compute_precision': _ComputePrecision.FLOAT,
                'explicit_dequantize': True,
            },
        },
    ]
    self._recipe_manager.load_quantization_recipe(selective_quantization_recipe)
    tensor_quantization_params = (
        self._params_generator.generate_quantization_parameters(
            self._recipe_manager
        )
    )
    # FC weights for scope "dense"
    self._test_tensor_transformation_params(
        3,
        tensor_quantization_params,
        'arith.constant1',
        [_QuantTransformation.QUANTIZE_TENSOR],
        is_inbounding_tensor=True,
        num_bits=8,
        granularity=_QuantGranularity.CHANNELWISE,
        symmetric=True,
    )

    # FC weights for scope "dense1"
    self._test_tensor_transformation_params(
        4,
        tensor_quantization_params,
        'arith.constant',
        [
            _QuantTransformation.ADD_DEQUANTIZE,
        ],
        is_inbounding_tensor=True,
        num_bits=4,
        granularity=_QuantGranularity.TENSORWISE,
        symmetric=False,
    )

  def test_generate_config_edge_cases(self):

    selective_quantization_recipe = [
        # Use the tensor name as scope directly.
        {
            'regex': 'sequential/dense_1/MatMul',
            'operation': 'FULLY_CONNECTED',
            'algorithm_key': 'min_max_uniform_quantize',
            'op_config': {
                'weight_tensor_config': {
                    'num_bits': 8,
                    'symmetric': True,
                    'granularity': _QuantGranularity.CHANNELWISE,
                },
                # Equivalent to DRQ.
                'compute_precision': _ComputePrecision.INTEGER,
            },
        },
        # Scope that does not exist in the model.
        {
            'regex': '.*/dense_3/.*',
            'operation': 'FULLY_CONNECTED',
            'algorithm_key': 'min_max_uniform_quantize',
            'op_config': {
                'weight_tensor_config': {
                    'num_bits': 4,
                    'symmetric': False,
                    'granularity': _QuantGranularity.TENSORWISE,
                },
                # Equivalent to WEIGHT_ONLY.
                'compute_precision': _ComputePrecision.FLOAT,
                'explicit_dequantize': True,
            },
        },
    ]
    self._recipe_manager.load_quantization_recipe(selective_quantization_recipe)
    tensor_quantization_params = (
        self._params_generator.generate_quantization_parameters(
            self._recipe_manager
        )
    )
    # Only the second FC will be quantized
    self._test_tensor_transformation_params(
        3,
        tensor_quantization_params,
        'arith.constant1',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )

    self._test_tensor_transformation_params(
        4,
        tensor_quantization_params,
        'arith.constant',
        [_QuantTransformation.QUANTIZE_TENSOR],
        is_inbounding_tensor=True,
        num_bits=8,
        granularity=_QuantGranularity.CHANNELWISE,
        symmetric=True,
    )

  @parameterized.parameters(
      (True, _QuantGranularity.CHANNELWISE),
      (True, _QuantGranularity.TENSORWISE),
      (False, _QuantGranularity.CHANNELWISE),
      (False, _QuantGranularity.TENSORWISE),
  )
  def test_generate_config_int8xint8_single_fc(
      self, act_symmetric, channelwise_weight
  ):
    single_fc_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models/single_fc.tflite'
    )
    single_fc_model = tfl_flatbuffer_utils.read_model(single_fc_model_path)
    params_generator_single_fc = params_generator.ParamsGenerator(
        single_fc_model
    )
    self._recipe_manager.add_quantization_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_config=qtyping.OpQuantizationConfig(
            activation_tensor_config=_TensorQuantConfig(
                num_bits=8, symmetric=act_symmetric
            ),
            weight_tensor_config=_TensorQuantConfig(
                num_bits=8, symmetric=True, granularity=channelwise_weight
            ),
            # Equivalent to SRQ.
            compute_precision=_ComputePrecision.INTEGER,
        ),
    )

    # Raise error when missing QSVs.
    error_message = 'Model quantization statistics values (QSVs) are required'
    with self.assertRaisesWithPredicateMatch(
        RuntimeError, lambda err: error_message in str(err)
    ):
      params_generator_single_fc.generate_quantization_parameters(
          self._recipe_manager
      )

    # Calibrate then quantize
    model_calibrator = calibrator.Calibrator(single_fc_model_path)
    calibration_data = _get_calibration_data(
        _single_fc_model_representative_dataset_gen()
    )
    model_calibrator.calibrate(calibration_data, self._recipe_manager)
    model_qsvs = model_calibrator.get_model_qsvs()
    quant_params = params_generator_single_fc.generate_quantization_parameters(
        self._recipe_manager,
        model_qsvs,
    )
    self.assertLen(quant_params, 4)

    # Input tensor producer (from the virtual input op).
    self._test_tensor_transformation_params(
        -1,  # virtual input op.
        quant_params,
        'serving_default_input_1:0',
        [_QuantTransformation.ADD_DEQUANTIZE],
        num_bits=8,
        granularity=_QuantGranularity.TENSORWISE,
        symmetric=act_symmetric,
        is_inbounding_tensor=False,
    )
    # Input tensor consumer.
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'serving_default_input_1:0',
        [_QuantTransformation.ADD_QUANTIZE],
        num_bits=8,
        granularity=_QuantGranularity.TENSORWISE,
        symmetric=act_symmetric,
        is_inbounding_tensor=True,
    )

    # output tensor producer.
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'StatefulPartitionedCall:0',
        [_QuantTransformation.ADD_DEQUANTIZE],
        num_bits=8,
        granularity=_QuantGranularity.TENSORWISE,
        symmetric=act_symmetric,
        is_inbounding_tensor=False,
    )
    # output tensor consumer (into the virtual output op).
    self._test_tensor_transformation_params(
        -1,  # virtual output op.
        quant_params,
        'StatefulPartitionedCall:0',
        [_QuantTransformation.ADD_QUANTIZE],
        num_bits=8,
        granularity=_QuantGranularity.TENSORWISE,
        symmetric=act_symmetric,
        is_inbounding_tensor=True,
    )

    # weights
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'sequential/dense/MatMul',
        [_QuantTransformation.QUANTIZE_TENSOR],
        num_bits=8,
        granularity=channelwise_weight,
        symmetric=True,
        is_inbounding_tensor=True,
    )

    # bias
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'sequential/dense/BiasAdd/ReadVariableOp',
        [_QuantTransformation.QUANTIZE_TENSOR],
        num_bits=32,
        granularity=channelwise_weight,
        symmetric=True,
        is_inbounding_tensor=True,
    )

  @parameterized.parameters('weight_only', 'DRQ')
  def test_generate_params_buffer_sharing_graphs_succeeds(
      self, the_other_fc_difference
  ):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/weight_sharing_fcs.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    pg = params_generator.ParamsGenerator(model)
    self._recipe_manager.add_quantization_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=_TensorQuantConfig(num_bits=8, symmetric=True),
            # Equivalent to WEIGHT_ONLY.
            compute_precision=_ComputePrecision.FLOAT,
            explicit_dequantize=True,
        ),
    )
    if the_other_fc_difference == 'DRQ':
      self._recipe_manager.add_quantization_config(
          regex='PartitionedCall_1:0',
          operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
          op_config=qtyping.OpQuantizationConfig(
              # Equivalent to DRQ.
              compute_precision=_ComputePrecision.INTEGER,
          ),
      )
    quant_params = pg.generate_quantization_parameters(
        self._recipe_manager,
    )
    self.assertLen(quant_params, 6)

  @parameterized.named_parameters(
      dict(
          testcase_name='different_quant_config_fc2_no_quant',
          fc_2_num_bits=None,
          expected_tensor_with_buffer_duplication='BatchMatMulV3',
      ),
      dict(
          testcase_name='different_quant_config_fc2_int4',
          fc_2_num_bits=4,
          expected_tensor_with_buffer_duplication='BatchMatMulV3',
      ),
      dict(
          testcase_name='same_quant_config',
          fc_2_num_bits=8,
          expected_tensor_with_buffer_duplication=None,
      ),
  )
  def test_generate_params_marks_correct_buffers_for_duplication_when_distinct_tensors_share_constant_buffer(
      self,
      fc_2_num_bits,
      expected_tensor_with_buffer_duplication,
  ):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/weight_sharing_fcs.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    pg = params_generator.ParamsGenerator(model)

    # Setup the quantization config for the first FC.
    self._recipe_manager.add_quantization_config(
        regex='PartitionedCall:0',
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=_TensorQuantConfig(
                num_bits=8, granularity=qtyping.QuantGranularity.CHANNELWISE
            ),
            compute_precision=_ComputePrecision.INTEGER,
        ),
    )
    # Setup the quantization config for the second FC (weight shared with the
    # first FC).
    if fc_2_num_bits is not None:
      self._recipe_manager.add_quantization_config(
          regex='PartitionedCall_1:0',
          operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
          op_config=qtyping.OpQuantizationConfig(
              weight_tensor_config=_TensorQuantConfig(
                  num_bits=fc_2_num_bits,
                  granularity=qtyping.QuantGranularity.CHANNELWISE,
              ),
              compute_precision=_ComputePrecision.INTEGER,
          ),
      )

    quant_params = pg.generate_quantization_parameters(
        self._recipe_manager,
    )
    self.assertLen(quant_params, 6)

    # Check that the expected tensor has buffer duplication transformation as
    # the first one to be applied. And no other tensor has buffer duplication
    # transformation at all.
    for tensor_name in quant_params:
      if tensor_name == expected_tensor_with_buffer_duplication:
        self.assertIsNotNone(quant_params[tensor_name].consumers)
        for consumer in quant_params[tensor_name].consumers:
          self.assertNotEmpty(consumer.transformations)
          self.assertEqual(
              consumer.transformations[0],
              _QTransf.DUPLICATE_BUFFER,
          )
          self.assertNotIn(
              _QTransf.DUPLICATE_BUFFER, consumer.transformations[1:]
          )
      elif quant_params[tensor_name].consumers is not None:
        for consumer in quant_params[tensor_name].consumers:
          self.assertNotIn(_QTransf.DUPLICATE_BUFFER, consumer.transformations)

  def _get_fc_recipe_entry(self, regex: str, num_bits: int):
    return {
        'regex': regex,
        'operation': 'FULLY_CONNECTED',
        'algorithm_key': 'min_max_uniform_quantize',
        'op_config': {
            'weight_tensor_config': {
                'num_bits': num_bits,
                'symmetric': True,
                'granularity': 'CHANNELWISE',
                'dtype': 'INT',
                'block_size': 0,
            },
            'compute_precision': 'INTEGER',
            'explicit_dequantize': False,
            'skip_checks': False,
            'min_weight_elements': 0,
        },
    }

  @parameterized.named_parameters(
      dict(
          testcase_name='fc1_quant_fc2_no_quant',
          fc1_num_bits=8,
          fc2_num_bits=None,
      ),
      dict(
          testcase_name='fc1_no_quant_fc2_quant',
          fc1_num_bits=None,
          fc2_num_bits=8,
      ),
      dict(
          testcase_name='fc1_quant_fc2_quant_different_params',
          fc1_num_bits=8,
          fc2_num_bits=4,
      ),
  )
  def test_generate_params_marks_correct_buffers_tensors_for_duplication(
      self,
      fc1_num_bits,
      fc2_num_bits,
  ):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/constant_tensor_and_buffer_only_sharing_weight_fcs.tflite',
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    pg = params_generator.ParamsGenerator(model)

    sig1_fc1_regex = 'BatchMatMulV3;'
    sig1_fc2_regex = 'PartitionedCall:0;'
    recipe = []
    if fc1_num_bits is not None:
      recipe.append(self._get_fc_recipe_entry(sig1_fc1_regex, fc1_num_bits))
    if fc2_num_bits is not None:
      recipe.append(self._get_fc_recipe_entry(sig1_fc2_regex, fc2_num_bits))
    self._recipe_manager.load_quantization_recipe(recipe)
    quant_params = pg.generate_quantization_parameters(self._recipe_manager)

    expected_tensor = 'arith.constant'
    consumers = quant_params[expected_tensor].consumers
    self.assertLen(consumers, 2)

    # Check FC1 transformations.
    if fc1_num_bits is None:
      fc1_quant_transformation = _QTransf.NO_QUANTIZE
    else:
      fc1_quant_transformation = _QTransf.QUANTIZE_TENSOR
    self.assertEqual(
        consumers[0].transformations,
        [
            _QTransf.DUPLICATE_TENSOR,
            _QTransf.DUPLICATE_BUFFER,
            fc1_quant_transformation,
        ],
    )
    # Check FC2 transformations.
    if fc2_num_bits is None:
      fc2_quant_transformation = _QTransf.NO_QUANTIZE
    else:
      fc2_quant_transformation = _QTransf.QUANTIZE_TENSOR
    self.assertEqual(
        consumers[1].transformations,
        [
            _QTransf.DUPLICATE_TENSOR,
            _QTransf.DUPLICATE_BUFFER,
            fc2_quant_transformation,
        ],
    )
    # Check that no other tensor has tensor or buffer duplication
    # transformations.
    for tensor_name, params in quant_params.items():
      if tensor_name == expected_tensor:
        continue
      for consumer in params.consumers:
        self.assertNotIn(_QTransf.DUPLICATE_TENSOR, consumer.transformations)
        self.assertNotIn(_QTransf.DUPLICATE_BUFFER, consumer.transformations)

  def test_generate_params_returns_valid_results_when_multiple_tensor_duplication_for_one_buffer(
      self,
  ):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/constant_tensor_and_buffer_only_sharing_weight_fcs.tflite',
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    pg = params_generator.ParamsGenerator(model)

    sig1_fc1_regex = 'BatchMatMulV3;'
    sig1_fc2_regex = 'PartitionedCall:0;'
    sig2_fc1_regex = 'BatchMatMulV31;'
    sig2_fc2_regex = 'PartitionedCall_1:0;'
    recipe = [
        self._get_fc_recipe_entry(sig1_fc1_regex, num_bits=8),
        self._get_fc_recipe_entry(sig1_fc2_regex, num_bits=4),
        self._get_fc_recipe_entry(sig2_fc1_regex, num_bits=8),
        self._get_fc_recipe_entry(sig2_fc2_regex, num_bits=4),
    ]
    self._recipe_manager.load_quantization_recipe(recipe)
    quant_params = pg.generate_quantization_parameters(self._recipe_manager)

    # Check transformations for sig1.
    sig1_expected_tensor = 'arith.constant'
    sig1_consumers = quant_params[sig1_expected_tensor].consumers
    self.assertLen(sig1_consumers, 2)
    sig1_expected_transformations = [
        _QTransf.DUPLICATE_TENSOR,
        _QTransf.DUPLICATE_BUFFER,
        _QTransf.QUANTIZE_TENSOR,
    ]
    for sig1_consumer in sig1_consumers:
      self.assertEqual(
          sig1_consumer.transformations,
          sig1_expected_transformations,
      )
    # Check transformations for sig2.
    sig2_expected_tensor = 'arith.constant1'
    sig2_consumers = quant_params[sig2_expected_tensor].consumers
    self.assertLen(sig2_consumers, 2)
    sig2_expected_transformations = [
        _QTransf.DUPLICATE_TENSOR,
        _QTransf.QUANTIZE_TENSOR,
    ]
    for sig2_consumer in sig2_consumers:
      self.assertEqual(
          sig2_consumer.transformations,
          sig2_expected_transformations,
      )
    # Check that no other tensor has tensor or buffer duplication
    # transformations.
    for tensor_name, params in quant_params.items():
      if tensor_name in [sig1_expected_tensor, sig2_expected_tensor]:
        continue
      for consumer in params.consumers:
        self.assertNotIn(_QTransf.DUPLICATE_TENSOR, consumer.transformations)
        self.assertNotIn(_QTransf.DUPLICATE_BUFFER, consumer.transformations)

  @parameterized.named_parameters(
      dict(
          testcase_name='producer_incompatible',
          param1=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=qtyping.OpToTensorParams(
                  subgraph_op_id=0,
                  transformations=[_QTransf.ADD_DEQUANTIZE],
                  parameters=_PARAMS_8BIT,
              ),
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.NO_QUANTIZE],
                  ],
                  params_per_consumer=[_PARAMS_8BIT] * 4,
              ),
          ),
          param2=qtyping.TensorTransformationParams(
              tensor_name='tfl.other_quantize',
              producer=qtyping.OpToTensorParams(
                  subgraph_op_id=0,
                  transformations=[_QTransf.NO_QUANTIZE],
                  parameters=_PARAMS_8BIT,
              ),
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                  ],
                  params_per_consumer=[_PARAMS_8BIT] * 4,
              ),
          ),
          expected=False,
      ),
      dict(
          testcase_name='compatible',
          param1=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=None,
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.NO_QUANTIZE, _QTransf.ADD_QUANTIZE],
                      [_QTransf.NO_QUANTIZE],
                  ],
                  params_per_consumer=[_PARAMS_8BIT] * 4,
              ),
          ),
          param2=qtyping.TensorTransformationParams(
              tensor_name='tfl.other_quantize',
              producer=None,
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.ADD_QUANTIZE],
                  ],
                  params_per_consumer=[_PARAMS_8BIT] * 4,
              ),
          ),
          expected=True,
      ),
      dict(
          testcase_name='compatible_no_numeric_check',
          param1=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=None,
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE],
                  ],
                  params_per_consumer=[
                      qtyping.UniformQuantParams(
                          8, None, np.array([0.00028806]), np.array([0])
                      ),
                      qtyping.UniformQuantParams(
                          8, None, np.array([0.00027501]), np.array([0])
                      ),
                  ],
              ),
          ),
          param2=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=None,
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE],
                  ],
                  params_per_consumer=[
                      qtyping.UniformQuantParams(
                          8, None, np.array([0.00028806]), np.array([0])
                      ),
                      qtyping.UniformQuantParams(
                          8, None, np.array([0.00027501]), np.array([0])
                      ),
                  ],
              ),
          ),
          expected=True,
      ),
  )
  def test__are_self_compatible_tensors_compatible_to_each_other(
      self, param1, param2, expected
  ):
    self.assertEqual(
        params_generator._are_self_compatible_tensors_compatible_to_each_other(
            param1, param2
        ),
        expected,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='consumer_incompatible',
          params=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=qtyping.OpToTensorParams(
                  subgraph_op_id=0,
                  transformations=[_QTransf.NO_QUANTIZE],
                  parameters=_PARAMS_8BIT,
              ),
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.QUANTIZE_TENSOR],
                  ],
                  params_per_consumer=[_PARAMS_8BIT] * 4,
              ),
          ),
          expected=False,
      ),
      dict(
          testcase_name='compatible',
          params=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=None,
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE, _QTransf.ADD_DEQUANTIZE],
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.NO_QUANTIZE, _QTransf.ADD_QUANTIZE],
                      [_QTransf.NO_QUANTIZE],
                  ],
                  params_per_consumer=[_PARAMS_8BIT] * 4,
              ),
          ),
          expected=True,
      ),
      dict(
          testcase_name='compatible_no_numeric_check',
          params=qtyping.TensorTransformationParams(
              tensor_name='tfl.quantize',
              producer=None,
              consumers=_get_test_consumers(
                  transformations_per_consumer=[
                      [_QTransf.ADD_QUANTIZE],
                      [_QTransf.ADD_QUANTIZE],
                  ],
                  params_per_consumer=[
                      qtyping.UniformQuantParams(
                          8, None, np.array([0.00028806]), np.array([0])
                      ),
                      qtyping.UniformQuantParams(
                          8, None, np.array([0.00027501]), np.array([0])
                      ),
                  ],
              ),
          ),
          expected=True,
      ),
  )
  def test__are_tensor_consumer_params_compatible(self, params, expected):
    self.assertEqual(
        params_generator._are_tensor_consumer_params_compatible(params),
        expected,
    )

  def test_model_with_duplicated_tensor_names_fails(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/duplicated_tensor_names.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    error_message = 'Tensor name test_same_name is not unique in the model.'
    with self.assertRaisesWithPredicateMatch(
        ValueError, lambda err: error_message in str(err)
    ):
      params_generator.ParamsGenerator(model)

  def test_quantize_integer_input_output(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/single_transpose_int32.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    self._recipe_manager.add_quantization_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_config=qtyping.OpQuantizationConfig(
            activation_tensor_config=_TensorQuantConfig(
                num_bits=8, symmetric=False
            ),
            weight_tensor_config=_TensorQuantConfig(num_bits=8, symmetric=True),
            # Equivalent to SRQ.
            compute_precision=_ComputePrecision.INTEGER,
        ),
    )
    pg = params_generator.ParamsGenerator(model)

    # Calibrate then quantize.
    model_calibrator = calibrator.Calibrator(model_path)
    calibration_data = _get_calibration_data(
        _int_transpose_model_representative_dataset_gen()
    )
    model_calibrator.calibrate(calibration_data, self._recipe_manager)
    model_qsvs = model_calibrator.get_model_qsvs()
    quant_params = pg.generate_quantization_parameters(
        self._recipe_manager,
        model_qsvs,
    )
    self.assertLen(quant_params, 3)

    self._test_tensor_transformation_params(
        -1,  # virtual input op.
        quant_params,
        'serving_default_input_2:0',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=False,
    )
    # Input tensor consumer.
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'serving_default_input_2:0',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )

    # Output tensor producer.
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'PartitionedCall:0',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=False,
    )
    # output tensor consumer (into the virtual output op).
    self._test_tensor_transformation_params(
        -1,  # virtual output op.
        quant_params,
        'PartitionedCall:0',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )

    # perm
    self._test_tensor_transformation_params(
        0,
        quant_params,
        'sequential_1/permute_1/transpose/perm',
        [_QuantTransformation.NO_QUANTIZE],
        is_inbounding_tensor=True,
    )

  def _test_tensor_transformation_params(
      self,
      subgraph_op_id,
      quant_params,
      tensor_name,
      transformations,
      is_inbounding_tensor,
      num_bits=8,
      granularity=_QuantGranularity.TENSORWISE,
      symmetric=True,
      quantized_dimension=0,
  ):
    """Helper function to test tensor transformation parameters are correct."""
    self.assertIn(tensor_name, quant_params)
    transformation_config = quant_params[tensor_name]
    self.assertEqual(transformation_config.tensor_name, tensor_name)
    if is_inbounding_tensor:
      self.assertLen(transformation_config.consumers, 1)
      op_config = transformation_config.consumers[0]
    else:
      op_config = transformation_config.producer
    self.assertIsNotNone(op_config)
    self.assertEqual(op_config.subgraph_op_id, subgraph_op_id)
    self.assertSequenceEqual(op_config.transformations, transformations)
    if transformations == [_QuantTransformation.NO_QUANTIZE]:
      self.assertIsNone(op_config.parameters)
    else:
      quantization_params = op_config.parameters
      self.assertIsNotNone(quantization_params)
      if granularity is _QuantGranularity.CHANNELWISE:
        self.assertEqual(
            quantization_params.quantized_dimension, quantized_dimension
        )
      else:
        self.assertIsNone(quantization_params.quantized_dimension)
      self.assertEqual(quantization_params.num_bits, num_bits)
      if symmetric:
        self.assertEqual(np.sum(abs(quantization_params.zero_point)), 0)
      else:
        self.assertEqual(
            len(quantization_params.scale),
            len(quantization_params.zero_point),
        )

  def test_generate_params_unsupported_custom_op_marked_no_quantize(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/single_moe_multiaxis.tflite'
    )
    model = tfl_flatbuffer_utils.read_model(model_path)
    # Rename the model's only custom op ("moe") to an unsupported one.
    model.operatorCodes[0].customCode = b'unsupported_custom_op'

    # Configure recipe to match CUSTOM_OP with multi-axis quantization.
    self._recipe_manager.add_quantization_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.CUSTOM_OP,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=qtyping.TensorQuantizationConfig(
                num_bits=8,
                symmetric=True,
                dtype=qtyping.TensorDataType.INT,
                granularity=qtyping.QuantGranularity.CHANNELWISE,
                quantized_dimensions=[0, 1],
            ),
            compute_precision=qtyping.ComputePrecision.INTEGER,
        ),
    )

    pg = params_generator.ParamsGenerator(model)
    quant_params = pg.generate_quantization_parameters(self._recipe_manager)

    # The weights of the unsupported custom op aren't quantized.
    self.assertEqual(
        quant_params['arith.constant'].consumers[0].transformations,
        [_QuantTransformation.NO_QUANTIZE],
    )

  def test_sync_composite_boundary_qsvs_for_split_cache_attention(self):
    model = qtyping.ModelT()
    op_code_concat = qtyping.OperatorCodeT()
    op_code_concat.builtinCode = qtyping.BuiltinOperator.CONCATENATION
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_concat, op_code_comp]

    main_sg = qtyping.SubGraphT()
    t_sig_mask = qtyping.TensorT()
    t_sig_mask.name = b'prefill_mask'
    t_concat_mask = qtyping.TensorT()
    t_concat_mask.name = b'mask_broadcast'
    t_out = qtyping.TensorT()
    t_out.name = b'attn_out'
    main_sg.tensors = [t_sig_mask, t_concat_mask, t_out]
    main_sg.inputs = [0]
    main_sg.outputs = [2]

    concat_op = qtyping.OperatorT()
    concat_op.opcodeIndex = 0
    concat_op.inputs = [0, 0]
    concat_op.outputs = [1]

    comp_op = qtyping.OperatorT()
    comp_op.opcodeIndex = 1
    comp_op.inputs = [1]
    comp_op.outputs = [2]
    comp_opts = qtyping.StableHLOCompositeOptionsT()
    comp_opts.name = b'odml.split_cache_attention'
    comp_opts.decompositionSubgraphIndex = 1
    comp_op.builtinOptions2Type = (
        qtyping.BuiltinOptions2.StableHLOCompositeOptions
    )
    comp_op.builtinOptions2 = comp_opts
    main_sg.operators = [concat_op, comp_op]

    decomp_sg = qtyping.SubGraphT()
    dt_in = qtyping.TensorT()
    dt_in.name = b'decomp_mask_in'
    dt_out = qtyping.TensorT()
    dt_out.name = b'decomp_attn_out'
    decomp_sg.tensors = [dt_in, dt_out]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_sg.operators = []

    model.subgraphs = [main_sg, decomp_sg]
    model.buffers = []

    pg = params_generator.ParamsGenerator(model)
    model_qsvs = {
        'prefill_mask': {
            'min': np.array([-100.0], dtype=np.float32),
            'max': np.array([100.0], dtype=np.float32),
        },
        'mask_broadcast': {
            'min': np.array([-80.0], dtype=np.float32),
            'max': np.array([0.0], dtype=np.float32),
        },
        'decomp_attn_out': {
            'min': np.array([-2.5], dtype=np.float32),
            'max': np.array([2.5], dtype=np.float32),
        },
    }
    pg._sync_all_composite_boundary_qsvs(model_qsvs)

    np.testing.assert_allclose(model_qsvs['mask_broadcast']['min'], [-100.0])
    np.testing.assert_allclose(model_qsvs['mask_broadcast']['max'], [100.0])
    np.testing.assert_allclose(model_qsvs['decomp_mask_in']['min'], [-100.0])
    np.testing.assert_allclose(model_qsvs['decomp_mask_in']['max'], [100.0])
    np.testing.assert_allclose(model_qsvs['attn_out']['min'], [-2.5])
    np.testing.assert_allclose(model_qsvs['attn_out']['max'], [2.5])

  def test_sync_composite_boundary_qsvs_preserves_dequantized_input_range(self):
    model = qtyping.ModelT()
    op_code_deq = qtyping.OperatorCodeT()
    op_code_deq.builtinCode = qtyping.BuiltinOperator.DEQUANTIZE
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_deq, op_code_comp]

    main_sg = qtyping.SubGraphT()
    t_kv_q = qtyping.TensorT()
    t_kv_q.name = b'kv_cache_k_1'
    t_kv_q.type = qtyping.TensorType.INT8
    t_kv_q.shape = [1, 1, 4, 8]
    t_kv_q.quantization = qtyping.QuantizationParametersT()
    t_kv_q.quantization.scale = [0.01]
    t_kv_q.quantization.zeroPoint = [0]

    t_kv_f = qtyping.TensorT()
    t_kv_f.name = b'kv_cache_k_1_dequant'
    t_kv_f.type = qtyping.TensorType.FLOAT32
    t_kv_f.shape = [1, 1, 4, 8]

    t_out = qtyping.TensorT()
    t_out.name = b'attn_out'
    t_out.type = qtyping.TensorType.FLOAT32
    t_out.shape = [1, 1, 4, 8]
    main_sg.tensors = [t_kv_q, t_kv_f, t_out]
    main_sg.inputs = [0]
    main_sg.outputs = [2]

    deq_op = qtyping.OperatorT()
    deq_op.opcodeIndex = 0
    deq_op.inputs = [0]
    deq_op.outputs = [1]

    comp_op = qtyping.OperatorT()
    comp_op.opcodeIndex = 1
    comp_op.inputs = [1]
    comp_op.outputs = [2]
    comp_opts = qtyping.StableHLOCompositeOptionsT()
    comp_opts.name = b'odml.split_cache_attention'
    comp_opts.decompositionSubgraphIndex = 1
    comp_op.builtinOptions2Type = (
        qtyping.BuiltinOptions2.StableHLOCompositeOptions
    )
    comp_op.builtinOptions2 = comp_opts
    main_sg.operators = [deq_op, comp_op]

    decomp_sg = qtyping.SubGraphT()
    dt_in = qtyping.TensorT()
    dt_in.name = b'decomp_k_past'
    dt_in.type = qtyping.TensorType.FLOAT32
    dt_in.shape = [1, 1, 4, 8]
    dt_out = qtyping.TensorT()
    dt_out.name = b'decomp_attn_out'
    dt_out.type = qtyping.TensorType.FLOAT32
    dt_out.shape = [1, 1, 4, 8]
    decomp_sg.tensors = [dt_in, dt_out]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_sg.operators = []

    model.subgraphs = [main_sg, decomp_sg]
    model.buffers = []

    pg = params_generator.ParamsGenerator(model)
    model_qsvs = {
        'kv_cache_k_1_dequant': {
            'min': np.array([[[[-0.5]]]], dtype=np.float32),
            'max': np.array([[[[0.4]]]], dtype=np.float32),
        },
        'decomp_k_past': {
            'min': np.array([[[[-0.5]]]], dtype=np.float32),
            'max': np.array([[[[0.4]]]], dtype=np.float32),
        },
    }
    pg._sync_all_composite_boundary_qsvs(model_qsvs)

    np.testing.assert_allclose(
        model_qsvs['kv_cache_k_1_dequant']['min'], [[[[-1.28]]]]
    )
    np.testing.assert_allclose(
        model_qsvs['kv_cache_k_1_dequant']['max'], [[[[1.27]]]]
    )
    np.testing.assert_allclose(
        model_qsvs['decomp_k_past']['min'], [[[[-1.28]]]]
    )
    np.testing.assert_allclose(model_qsvs['decomp_k_past']['max'], [[[[1.27]]]])

  def _make_histogram_qsv(
      self,
      values: np.ndarray,
  ) -> dict[str, Any]:
    hist = histogram_utils.DynamicHistogram(max_tensor_bins=64)
    hist.add(values.astype(np.float32))
    return {
        'min': np.array([[[[float(np.min(values))]]]], dtype=np.float32),
        'max': np.array([[[[float(np.max(values))]]]], dtype=np.float32),
        'histogram': hist.to_dict(),
    }

  def _build_split_cache_attention_e2e_model(
      self,
      *,
      extra_comp_same_decomp: bool = False,
  ) -> qtyping.ModelT:
    model = qtyping.ModelT()
    op_code_add = qtyping.OperatorCodeT()
    op_code_add.builtinCode = qtyping.BuiltinOperator.ADD
    op_code_bcast = qtyping.OperatorCodeT()
    op_code_bcast.builtinCode = qtyping.BuiltinOperator.BROADCAST_TO
    op_code_deq = qtyping.OperatorCodeT()
    op_code_deq.builtinCode = qtyping.BuiltinOperator.DEQUANTIZE
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [
        op_code_add,
        op_code_bcast,
        op_code_deq,
        op_code_comp,
    ]

    shape_buf = qtyping.BufferT()
    shape_buf.data = np.array([1, 1, 1, 4], dtype=np.int32).tobytes()
    model.buffers = [qtyping.BufferT(), shape_buf]

    def _f32_tensor(name: bytes, shape: list[int]) -> qtyping.TensorT:
      t = qtyping.TensorT()
      t.name = name
      t.type = qtyping.TensorType.FLOAT32
      t.shape = shape
      return t

    t_mask = _f32_tensor(b'decode_mask', [1, 1, 1, 4])
    t_bcast_shape = qtyping.TensorT()
    t_bcast_shape.name = b'mask_bcast_shape'
    t_bcast_shape.type = qtyping.TensorType.INT32
    t_bcast_shape.shape = [4]
    t_bcast_shape.buffer = 1
    t_mask_bcast = _f32_tensor(b'mask_broadcast', [1, 1, 1, 4])

    t_kv_q = qtyping.TensorT()
    t_kv_q.name = b'kv_cache_k_0'
    t_kv_q.type = qtyping.TensorType.INT8
    t_kv_q.shape = [1, 1, 4, 4]
    t_kv_q.quantization = qtyping.QuantizationParametersT()
    t_kv_q.quantization.scale = [0.01]
    t_kv_q.quantization.zeroPoint = [0]
    t_kv_f = _f32_tensor(b'kv_k_dequant', [1, 1, 4, 4])

    t_q_raw = _f32_tensor(b'q_raw', [1, 1, 1, 4])
    t_q_bias = _f32_tensor(b'q_bias', [1, 1, 1, 4])
    t_q_in = _f32_tensor(b'q_in', [1, 1, 1, 4])
    t_attn_out = _f32_tensor(b'attn_out', [1, 1, 1, 4])
    t_mask_consumer_out = _f32_tensor(b'mask_consumer_out', [1, 1, 1, 4])

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'decode'
    main_sg.tensors = [
        t_mask,
        t_bcast_shape,
        t_mask_bcast,
        t_kv_q,
        t_kv_f,
        t_q_raw,
        t_q_bias,
        t_q_in,
        t_attn_out,
        t_mask_consumer_out,
    ]
    main_sg.inputs = [0, 3, 5, 6]
    main_sg.outputs = [8, 9]

    bcast_op = qtyping.OperatorT()
    bcast_op.opcodeIndex = 1
    bcast_op.inputs = [0, 1]
    bcast_op.outputs = [2]

    deq_op = qtyping.OperatorT()
    deq_op.opcodeIndex = 2
    deq_op.inputs = [3]
    deq_op.outputs = [4]

    q_add_op = qtyping.OperatorT()
    q_add_op.opcodeIndex = 0
    q_add_op.inputs = [5, 6]
    q_add_op.outputs = [7]

    mask_add_op = qtyping.OperatorT()
    mask_add_op.opcodeIndex = 0
    mask_add_op.inputs = [2, 5]
    mask_add_op.outputs = [9]

    def _make_comp_op(out_idx: int) -> qtyping.OperatorT:
      comp_op = qtyping.OperatorT()
      comp_op.opcodeIndex = 3
      comp_op.inputs = [7, 4, 2]
      comp_op.outputs = [out_idx]
      comp_opts = qtyping.StableHLOCompositeOptionsT()
      comp_opts.name = b'odml.split_cache_attention'
      comp_opts.decompositionSubgraphIndex = 1
      comp_op.builtinOptions2Type = (
          qtyping.BuiltinOptions2.StableHLOCompositeOptions
      )
      comp_op.builtinOptions2 = comp_opts
      return comp_op

    main_sg.operators = [
        bcast_op,
        deq_op,
        q_add_op,
        mask_add_op,
        _make_comp_op(8),
    ]
    if extra_comp_same_decomp:
      t_attn_out_2 = _f32_tensor(b'attn_out_2', [1, 1, 1, 4])
      main_sg.tensors.append(t_attn_out_2)
      main_sg.outputs.append(10)
      main_sg.operators.append(_make_comp_op(10))

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'decode_odml.split_cache_attention.impl'
    dt_q = _f32_tensor(b'decomp_q_in', [1, 1, 1, 4])
    dt_k = _f32_tensor(b'decomp_k_in', [1, 1, 4, 4])
    dt_mask = _f32_tensor(b'decomp_mask_in', [1, 1, 1, 4])
    dt_tmp = _f32_tensor(b'decomp_tmp', [1, 1, 1, 4])
    dt_out = _f32_tensor(b'decomp_attn_out', [1, 1, 1, 4])
    decomp_sg.tensors = [dt_q, dt_k, dt_mask, dt_tmp, dt_out]
    decomp_sg.inputs = [0, 1, 2]
    decomp_sg.outputs = [4]

    d_add_1 = qtyping.OperatorT()
    d_add_1.opcodeIndex = 0
    d_add_1.inputs = [0, 1]
    d_add_1.outputs = [3]
    d_add_2 = qtyping.OperatorT()
    d_add_2.opcodeIndex = 0
    d_add_2.inputs = [3, 2]
    d_add_2.outputs = [4]
    decomp_sg.operators = [d_add_1, d_add_2]

    model.subgraphs = [main_sg, decomp_sg]
    return model

  def _make_split_cache_attention_qsvs(self) -> dict[str, Any]:
    # Bimodal mask: sparse -1000.0 with mass near 0.0 so histogram_mse would
    # clip tightly if histogram were not stripped across min_max outer INPUT.
    mask_vals = np.concatenate(
        [np.array([-1000.0]), np.zeros(999, dtype=np.float32)]
    )
    # Activation distribution with wide outliers [-10, 10] and dense core
    # [-0.5, 0.5] so histogram_mse gives a tighter scale than min_max.
    core_vals = np.concatenate([
        np.array([-10.0, 10.0], dtype=np.float32),
        np.linspace(-0.5, 0.5, 200, dtype=np.float32),
    ])
    return {
        'decode_mask': self._make_histogram_qsv(mask_vals),
        'mask_broadcast': self._make_histogram_qsv(
            np.linspace(-50.0, 0.0, 100, dtype=np.float32)
        ),
        'kv_k_dequant': {
            'min': np.array([[[[-0.5]]]], dtype=np.float32),
            'max': np.array([[[[0.4]]]], dtype=np.float32),
        },
        'decomp_k_in': {
            'min': np.array([[[[-0.5]]]], dtype=np.float32),
            'max': np.array([[[[0.4]]]], dtype=np.float32),
        },
        'q_raw': self._make_histogram_qsv(core_vals),
        'q_bias': self._make_histogram_qsv(core_vals),
        'q_in': self._make_histogram_qsv(core_vals),
        'decomp_q_in': self._make_histogram_qsv(core_vals),
        'decomp_tmp': self._make_histogram_qsv(core_vals),
        'attn_out': self._make_histogram_qsv(core_vals),
        'decomp_attn_out': self._make_histogram_qsv(core_vals),
        'mask_consumer_out': self._make_histogram_qsv(core_vals),
    }

  def test_generate_quantization_parameters_split_cache_attention_e2e(self):
    model = self._build_split_cache_attention_e2e_model()
    rm = recipe_manager.RecipeManager()
    mse_params = {'range_method': 'histogram_mse'}
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params=mse_params,
    )
    for io_op in (
        qtyping.TFLOperationName.INPUT,
        qtyping.TFLOperationName.OUTPUT,
    ):
      rm.add_static_config(
          regex='.*',
          operation_name=io_op,
          activation_num_bits=8,
          weight_num_bits=8,
      )
    rm.add_static_config(
        regex=r'.*split_cache_attention.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params=mse_params,
    )

    model_qsvs = self._make_split_cache_attention_qsvs()
    original_qsvs = copy.deepcopy(model_qsvs)
    pg = params_generator.ParamsGenerator(model)
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)

    # Caller's QSV dict must not be mutated.
    self.assertEqual(set(model_qsvs.keys()), set(original_qsvs.keys()))
    self.assertIn('histogram', model_qsvs['decode_mask'])
    self.assertNotIn('decomp_mask_in', model_qsvs)
    np.testing.assert_allclose(model_qsvs['kv_k_dequant']['min'], [[[[-0.5]]]])

    # Exact int8 KV range preserved on both call site and `.impl` subgraph.
    kv_call_params = results['kv_k_dequant'].consumers[0].parameters
    kv_decomp_params = results['decomp_k_in'].producer.parameters
    self.assertIsNotNone(kv_call_params)
    self.assertIsNotNone(kv_decomp_params)
    np.testing.assert_allclose(kv_call_params.scale, [[[[0.01]]]], rtol=1e-5)
    np.testing.assert_array_equal(kv_call_params.zero_point, [[[[0]]]])
    self.assertEqual(kv_call_params, kv_decomp_params)

    # Outer min_max INPUT -> BROADCAST_TO -> composite -> `.impl` INPUT must
    # stay on min_max scale (1000 / 255) without bimodal histogram clipping.
    expected_mask_scale = 1000.0 / 255.0
    mask_in_params = results['decode_mask'].producer.parameters
    mask_bcast_params = results['mask_broadcast'].consumers[1].parameters
    mask_decomp_params = results['decomp_mask_in'].producer.parameters
    np.testing.assert_allclose(
        mask_in_params.scale, [[[[expected_mask_scale]]]], rtol=1e-5
    )
    self.assertEqual(mask_in_params, mask_bcast_params)
    self.assertEqual(mask_in_params, mask_decomp_params)

    # Histogram-calibrated attention body tensors still use tighter MSE scales.
    q_call_params = results['q_in'].consumers[0].parameters
    q_decomp_params = results['decomp_q_in'].producer.parameters
    self.assertLess(float(q_call_params.scale.item()), 20.0 / 255.0)
    self.assertEqual(q_call_params, q_decomp_params)

    # Composite output matches `.impl` output and min_max subgraph OUTPUT.
    out_call_params = results['attn_out'].producer.parameters
    out_decomp_params = results['decomp_attn_out'].producer.parameters
    self.assertEqual(out_call_params, out_decomp_params)
    self.assertEqual(
        out_call_params, results['attn_out'].consumers[0].parameters
    )

  def test_sync_composite_boundary_qsvs_symmetric_decomp_to_call_input(self):
    model = self._build_split_cache_attention_e2e_model()
    pg = params_generator.ParamsGenerator(model)
    model_qsvs = {
        'decomp_q_in': {
            'min': np.array([[[[-3.0]]]], dtype=np.float32),
            'max': np.array([[[[3.0]]]], dtype=np.float32),
        },
    }
    pg._sync_all_composite_boundary_qsvs(model_qsvs)
    self.assertIn('q_in', model_qsvs)
    np.testing.assert_allclose(model_qsvs['q_in']['min'], [[[[-3.0]]]])
    np.testing.assert_allclose(model_qsvs['q_in']['max'], [[[[3.0]]]])

  def test_generate_quantization_parameters_split_cache_attention_const_input(
      self,
  ):
    model = self._build_split_cache_attention_e2e_model()
    # Include non-finite and out-of-range sentinel values to verify filtering.
    const_mask = np.array(
        [-np.inf, -3.4e38, -10.0, 2.0, np.nan], dtype=np.float32
    )
    buf = qtyping.BufferT()
    buf.data = np.frombuffer(const_mask.tobytes(), dtype=np.uint8)
    buf_idx = len(model.buffers)
    model.buffers.append(buf)
    t_const_mask = qtyping.TensorT()
    t_const_mask.name = b'const_mask'
    t_const_mask.shape = [5]
    t_const_mask.type = qtyping.TensorType.FLOAT32
    t_const_mask.buffer = buf_idx
    main_sg = model.subgraphs[0]
    const_idx = len(main_sg.tensors)
    main_sg.tensors.append(t_const_mask)
    main_sg.operators[-1].inputs[2] = const_idx
    model.subgraphs[1].tensors[2].shape = [5]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    model_qsvs = self._make_split_cache_attention_qsvs()
    # Neither the constant call-site tensor nor the delegated decomposition
    # input is present in `model_qsvs`.
    self.assertNotIn('const_mask', model_qsvs)
    self.assertNotIn('decomp_mask_in', model_qsvs)

    pg = params_generator.ParamsGenerator(model)
    # All-non-finite constant buffer resolves to None.
    nan_buf = qtyping.BufferT()
    nan_buf.data = np.frombuffer(
        np.array([-np.inf, np.nan], dtype=np.float32).tobytes(), dtype=np.uint8
    )
    model.buffers.append(nan_buf)
    t_nan = qtyping.TensorT()
    t_nan.name = b'nan_const'
    t_nan.shape = [2]
    t_nan.type = qtyping.TensorType.FLOAT32
    t_nan.buffer = len(model.buffers) - 1
    self.assertIsNone(
        pg._resolve_composite_call_site_qsv(
            t_nan, 'nan_const', {}, allow_const=True, mismatch=False
        )
    )
    # 1-D constant targeting a 4-D decomposition tensor gets rank-4 QSV shape.
    t_4d_target = qtyping.TensorT()
    t_4d_target.shape = [1, 1, 1, 5]
    qsv_4d = pg._resolve_composite_call_site_qsv(
        t_const_mask,
        'const_mask',
        {},
        allow_const=True,
        mismatch=False,
        target_tensor=t_4d_target,
    )
    self.assertIsNotNone(qsv_4d)
    self.assertEqual(qsv_4d['min'].shape, (1, 1, 1, 1))
    self.assertEqual(qsv_4d['max'].shape, (1, 1, 1, 1))

    # Replace non-finite values with finite values before E2E materialization so
    # the call-site constant quantizer itself also sees valid floats.
    buf.data = np.frombuffer(
        np.array([-10.0, 0.0, 0.0, 2.0, 0.0], dtype=np.float32).tobytes(),
        dtype=np.uint8,
    )
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)
    decomp_mask_params = results['decomp_mask_in'].producer.parameters
    self.assertIsNotNone(decomp_mask_params)
    np.testing.assert_allclose(
        decomp_mask_params.scale, [12.0 / 255.0], rtol=1e-5
    )

  def test_sync_composite_input_rank_matches_dequant_reshape_and_concat_chain(
      self,
  ):
    model = self._build_split_cache_attention_e2e_model()
    op_code_reshape = qtyping.OperatorCodeT()
    op_code_reshape.builtinCode = qtyping.BuiltinOperator.RESHAPE
    op_code_logistic = qtyping.OperatorCodeT()
    op_code_logistic.builtinCode = qtyping.BuiltinOperator.LOGISTIC
    op_code_concat = qtyping.OperatorCodeT()
    op_code_concat.builtinCode = qtyping.BuiltinOperator.CONCATENATION
    model.operatorCodes.extend(
        [op_code_reshape, op_code_logistic, op_code_concat]
    )
    reshape_code = len(model.operatorCodes) - 3
    logistic_code = len(model.operatorCodes) - 2
    concat_code = len(model.operatorCodes) - 1

    main_sg = model.subgraphs[0]
    # Make kv_k_dequant 3-D and insert a RESHAPE to 4-D before the composite.
    main_sg.tensors[3].shape = [1, 4, 4]
    main_sg.tensors[4].shape = [1, 4, 4]
    t_kv_4d = qtyping.TensorT()
    t_kv_4d.name = b'kv_k_4d'
    t_kv_4d.shape = [1, 1, 4, 4]
    t_kv_4d.type = qtyping.TensorType.FLOAT32
    t_kv_4d.buffer = 0
    kv_4d_idx = len(main_sg.tensors)
    main_sg.tensors.append(t_kv_4d)
    reshape_op = qtyping.OperatorT()
    reshape_op.opcodeIndex = reshape_code
    reshape_op.inputs = [4]
    reshape_op.outputs = [kv_4d_idx]

    # Insert LOGISTIC -> single-source CONCATENATION feeding Q input.
    t_log_out = qtyping.TensorT()
    t_log_out.name = b'q_logistic'
    t_log_out.shape = [1, 1, 4]
    t_log_out.type = qtyping.TensorType.FLOAT32
    t_log_out.buffer = 0
    t_cat_out = qtyping.TensorT()
    t_cat_out.name = b'q_concat'
    t_cat_out.shape = [1, 1, 1, 4]
    t_cat_out.type = qtyping.TensorType.FLOAT32
    t_cat_out.buffer = 0
    log_idx = len(main_sg.tensors)
    cat_idx = log_idx + 1
    main_sg.tensors.extend([t_log_out, t_cat_out])
    log_op = qtyping.OperatorT()
    log_op.opcodeIndex = logistic_code
    log_op.inputs = [7]
    log_op.outputs = [log_idx]
    cat_op = qtyping.OperatorT()
    cat_op.opcodeIndex = concat_code
    cat_op.inputs = [log_idx, log_idx]
    cat_op.outputs = [cat_idx]

    comp_op = main_sg.operators[-1]
    comp_op.inputs[0] = cat_idx
    comp_op.inputs[1] = kv_4d_idx
    main_sg.operators.insert(-1, reshape_op)
    main_sg.operators.insert(-1, log_op)
    main_sg.operators.insert(-1, cat_op)

    model_qsvs = {
        'q_logistic': {
            'min': np.array([[[0.0]]], dtype=np.float32),
            'max': np.array([[[1.0]]], dtype=np.float32),
        },
        # Stale calibration range on single-source CONCATENATION output.
        'q_concat': {
            'min': np.array([[[[0.2]]]], dtype=np.float32),
            'max': np.array([[[[0.8]]]], dtype=np.float32),
        },
        'decomp_q_in': {
            'min': np.array([[[[0.2]]]], dtype=np.float32),
            'max': np.array([[[[0.8]]]], dtype=np.float32),
        },
    }
    pg = params_generator.ParamsGenerator(model)
    pg._sync_all_composite_boundary_qsvs(model_qsvs)

    # DEQUANTIZE -> RESHAPE sizes each tensor's QSV to match its own rank.
    self.assertEqual(model_qsvs['kv_k_dequant']['min'].shape, (1, 1, 1))
    self.assertEqual(model_qsvs['kv_k_4d']['min'].shape, (1, 1, 1, 1))
    self.assertEqual(model_qsvs['decomp_k_in']['min'].shape, (1, 1, 1, 1))

    # Updated LOGISTIC range propagates through single-source CONCATENATION
    # with rank-matched shapes into both `q_concat` and `decomp_q_in`.
    np.testing.assert_allclose(model_qsvs['q_concat']['min'], [[[[0.0]]]])
    np.testing.assert_allclose(model_qsvs['q_concat']['max'], [[[[1.0]]]])
    np.testing.assert_allclose(model_qsvs['decomp_q_in']['min'], [[[[0.0]]]])
    np.testing.assert_allclose(model_qsvs['decomp_q_in']['max'], [[[[1.0]]]])

  def test_generate_quantization_parameters_skips_no_quantize_composite_sync(
      self,
  ):
    model = self._build_split_cache_attention_e2e_model()
    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    rm.add_quantization_config(
        regex=r'.*split_cache_attention.*',
        operation_name=qtyping.TFLOperationName.STABLEHLO_COMPOSITE,
        algorithm_key=recipe_manager.AlgorithmName.NO_QUANTIZE,
    )
    model_qsvs = {
        'decode_mask': {
            'min': np.array([[[[-1000.0]]]], dtype=np.float32),
            'max': np.array([[[[0.0]]]], dtype=np.float32),
        },
        'mask_broadcast': {
            'min': np.array([[[[-50.0]]]], dtype=np.float32),
            'max': np.array([[[[0.0]]]], dtype=np.float32),
        },
        'kv_k_dequant': {
            'min': np.array([[[[-0.5]]]], dtype=np.float32),
            'max': np.array([[[[0.4]]]], dtype=np.float32),
        },
        'q_raw': {
            'min': np.array([[[[-1.0]]]], dtype=np.float32),
            'max': np.array([[[[1.0]]]], dtype=np.float32),
        },
        'q_bias': {
            'min': np.array([[[[-1.0]]]], dtype=np.float32),
            'max': np.array([[[[1.0]]]], dtype=np.float32),
        },
        'q_in': {
            'min': np.array([[[[-1.0]]]], dtype=np.float32),
            'max': np.array([[[[1.0]]]], dtype=np.float32),
        },
        'attn_out': {
            'min': np.array([[[[-1.0]]]], dtype=np.float32),
            'max': np.array([[[[1.0]]]], dtype=np.float32),
        },
        'mask_consumer_out': {
            'min': np.array([[[[-1.0]]]], dtype=np.float32),
            'max': np.array([[[[1.0]]]], dtype=np.float32),
        },
    }
    # Force BROADCAST_TO to NO_QUANTIZE so mask_add_op reads mask_broadcast's
    # own pre-sync QSV; if composite pre-sync ran despite NO_QUANTIZE,
    # mask_broadcast would get decode_mask's [-1000.0, 0.0] range.
    rm.add_quantization_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.BROADCAST_TO,
        algorithm_key=recipe_manager.AlgorithmName.NO_QUANTIZE,
    )
    pg = params_generator.ParamsGenerator(model)
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)

    self.assertEqual(
        results['attn_out'].producer.transformations,
        [_QuantTransformation.NO_QUANTIZE],
    )
    self.assertEqual(
        results['decomp_attn_out'].producer.transformations,
        [_QuantTransformation.NO_QUANTIZE],
    )
    mask_add_consumer = results['mask_broadcast'].consumers[0]
    np.testing.assert_allclose(
        mask_add_consumer.parameters.scale, [[[[50.0 / 255.0]]]], rtol=1e-5
    )

  def test_generate_quantization_parameters_shared_decomp_subgraph_raises(self):
    model = self._build_split_cache_attention_e2e_model(
        extra_comp_same_decomp=True
    )
    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    pg = params_generator.ParamsGenerator(model)
    with self.assertRaisesRegex(
        ValueError, 'share decomposition subgraph index 1'
    ):
      pg.generate_quantization_parameters(
          rm, model_qsvs=self._make_split_cache_attention_qsvs()
      )

  def test_generate_quantization_parameters_backfills_delegated_rms_norm_qsvs(
      self,
  ):
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    op_code_mul = qtyping.OperatorCodeT()
    op_code_mul.builtinCode = qtyping.BuiltinOperator.MUL
    model.operatorCodes = [op_code_comp, op_code_mul]

    scale_data = np.array([-0.5, 2.5], dtype=np.float32)
    empty_buf = qtyping.BufferT()
    scale_buf = qtyping.BufferT()
    scale_buf.data = np.frombuffer(scale_data.tobytes(), dtype=np.uint8)
    model.buffers = [empty_buf, scale_buf]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'decode'
    t_x = qtyping.TensorT()
    t_x.name = b'decode_x'
    t_x.shape = [1, 2]
    t_x.type = qtyping.TensorType.FLOAT32
    t_x.buffer = 0
    t_scale = qtyping.TensorT()
    t_scale.name = b'decode_rms_scale'
    t_scale.shape = [2]
    t_scale.type = qtyping.TensorType.FLOAT32
    t_scale.buffer = 1
    t_y = qtyping.TensorT()
    t_y.name = b'decode_y'
    t_y.shape = [1, 2]
    t_y.type = qtyping.TensorType.FLOAT32
    t_y.buffer = 0
    main_sg.tensors = [t_x, t_scale, t_y]
    main_sg.inputs = [0]
    main_sg.outputs = [2]

    comp_op = qtyping.OperatorT()
    comp_op.opcodeIndex = 0
    comp_op.inputs = [0, 1]
    comp_op.outputs = [2]
    comp_opts = qtyping.StableHLOCompositeOptionsT()
    comp_opts.name = b'odml.rms_norm'
    comp_opts.decompositionSubgraphIndex = 1
    comp_op.builtinOptions2Type = (
        qtyping.BuiltinOptions2.StableHLOCompositeOptions
    )
    comp_op.builtinOptions2 = comp_opts
    main_sg.operators = [comp_op]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'decode_odml.rms_norm.impl'
    t_arg0 = qtyping.TensorT()
    t_arg0.name = b'decode_odml.rms_norm.impl_arg0'
    t_arg0.shape = [1, 2]
    t_arg0.type = qtyping.TensorType.FLOAT32
    t_arg0.buffer = 0
    t_arg1 = qtyping.TensorT()
    t_arg1.name = b'decode_odml.rms_norm.impl_arg1'
    t_arg1.shape = [2]
    t_arg1.type = qtyping.TensorType.FLOAT32
    t_arg1.buffer = 0
    t_out0 = qtyping.TensorT()
    t_out0.name = b'decode_odml.rms_norm.impl_out0'
    t_out0.shape = [1, 2]
    t_out0.type = qtyping.TensorType.FLOAT32
    t_out0.buffer = 0
    decomp_sg.tensors = [t_arg0, t_arg1, t_out0]
    decomp_sg.inputs = [0, 1]
    decomp_sg.outputs = [2]
    mul_op = qtyping.OperatorT()
    mul_op.opcodeIndex = 1
    mul_op.inputs = [0, 1]
    mul_op.outputs = [2]
    decomp_sg.operators = [mul_op]

    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
    )
    rm.add_quantization_config(
        regex=r'.*odml\.rms_norm\.impl.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        algorithm_key=recipe_manager.AlgorithmName.NO_QUANTIZE,
    )
    for op_name in (
        qtyping.TFLOperationName.INPUT,
        qtyping.TFLOperationName.OUTPUT,
    ):
      rm.add_static_config(
          regex=r'.*odml\.rms_norm\.impl.*',
          operation_name=op_name,
          activation_num_bits=16,
          weight_num_bits=8,
      )

    # Simulate XNNPACK delegating `odml.rms_norm`: call-site activations have
    # QSVs, while decomposition boundary tensors are missing.
    model_qsvs = {
        'decode_x': {
            'min': np.array([-4.0], dtype=np.float32),
            'max': np.array([4.0], dtype=np.float32),
        },
        'decode_y': {
            'min': np.array([-2.0], dtype=np.float32),
            'max': np.array([2.0], dtype=np.float32),
        },
    }
    pg = params_generator.ParamsGenerator(model)
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)

    np.testing.assert_allclose(
        results['decode_odml.rms_norm.impl_arg0'].producer.parameters.scale,
        results['decode_x'].consumers[0].parameters.scale,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        results['decode_odml.rms_norm.impl_arg1'].producer.parameters.scale,
        results['decode_rms_scale'].consumers[0].parameters.scale,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        results['decode_odml.rms_norm.impl_arg1'].producer.parameters.scale,
        [2.5 / 32767.0],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        results['decode_odml.rms_norm.impl_out0'].consumers[0].parameters.scale,
        results['decode_y'].producer.parameters.scale,
        rtol=1e-6,
    )
    # Caller's QSV dict must not be mutated.
    self.assertNotIn('decode_odml.rms_norm.impl_arg0', model_qsvs)

  def test_backfill_composite_merges_multiple_call_sites(self):
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_comp]
    model.buffers = [qtyping.BufferT()]

    def _f32(name: bytes) -> qtyping.TensorT:
      t = qtyping.TensorT()
      t.name = name
      t.shape = [1, 2]
      t.type = qtyping.TensorType.FLOAT32
      t.buffer = 0
      return t

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [_f32(b'x0'), _f32(b'y0'), _f32(b'x1'), _f32(b'y1')]
    main_sg.inputs = [0, 2]
    main_sg.outputs = [1, 3]
    ops = []
    for in_idx, out_idx in ((0, 1), (2, 3)):
      op = qtyping.OperatorT()
      op.opcodeIndex = 0
      op.inputs = [in_idx]
      op.outputs = [out_idx]
      opts = qtyping.StableHLOCompositeOptionsT()
      opts.name = b'odml.rms_norm'
      opts.decompositionSubgraphIndex = 1
      op.builtinOptions2Type = qtyping.BuiltinOptions2.StableHLOCompositeOptions
      op.builtinOptions2 = opts
      ops.append(op)
    main_sg.operators = ops

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.rms_norm.impl'
    decomp_sg.tensors = [_f32(b'd_in'), _f32(b'd_out')]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_sg.operators = []
    model.subgraphs = [main_sg, decomp_sg]

    pg = params_generator.ParamsGenerator(model)
    qsvs = {
        'x0': self._make_histogram_qsv(np.array([-2.0, 1.0], dtype=np.float32)),
        'x1': self._make_histogram_qsv(np.array([-0.5, 5.0], dtype=np.float32)),
        'y0': {'min': np.array([-1.0]), 'max': np.array([1.0])},
        'y1': {'min': np.array([-3.0]), 'max': np.array([0.5])},
    }
    pg._sync_all_composite_boundary_qsvs(qsvs)
    np.testing.assert_allclose(qsvs['d_in']['min'], [[[[-2.0]]]])
    np.testing.assert_allclose(qsvs['d_in']['max'], [[[[5.0]]]])
    self.assertNotIn('histogram', qsvs['d_in'])
    np.testing.assert_allclose(qsvs['d_out']['min'], [-3.0])
    np.testing.assert_allclose(qsvs['d_out']['max'], [1.0])

  @parameterized.named_parameters(
      dict(
          testcase_name='nan_scale',
          scale=float('nan'),
          src_type=qtyping.TensorType.INT8,
          zp=0,
          expected_range=None,
          symmetric=None,
      ),
      dict(
          testcase_name='inf_scale',
          scale=float('inf'),
          src_type=qtyping.TensorType.INT8,
          zp=0,
          expected_range=None,
          symmetric=None,
      ),
      dict(
          testcase_name='asymmetric_int16_nonzero_zp',
          scale=0.5,
          src_type=qtyping.TensorType.INT16,
          zp=10,
          expected_range=(-16389.0, 16378.5),
          symmetric=True,
      ),
  )
  def test_get_dequantized_source_qsv_edge_cases(
      self, scale, src_type, zp, expected_range, symmetric
  ):
    model = qtyping.ModelT()
    op_code = qtyping.OperatorCodeT()
    op_code.builtinCode = qtyping.BuiltinOperator.DEQUANTIZE
    model.operatorCodes = [op_code]
    model.buffers = [qtyping.BufferT()]

    src = qtyping.TensorT()
    src.name = b'src'
    src.shape = [1, 4]
    src.type = src_type
    src.buffer = 0
    src.quantization = qtyping.QuantizationParametersT()
    src.quantization.scale = [scale]
    src.quantization.zeroPoint = [zp]

    dst = qtyping.TensorT()
    dst.name = b'dst'
    dst.shape = [1, 4]
    dst.type = qtyping.TensorType.FLOAT32
    dst.buffer = 0

    deq = qtyping.OperatorT()
    deq.opcodeIndex = 0
    deq.inputs = [0]
    deq.outputs = [1]

    sg = qtyping.SubGraphT()
    sg.tensors = [src, dst]
    sg.inputs = [0]
    sg.outputs = [1]
    sg.operators = [deq]
    model.subgraphs = [sg]

    op_cfg = None
    if symmetric is not None:
      op_cfg = qtyping.OpQuantizationConfig(
          activation_tensor_config=qtyping.TensorQuantizationConfig(
              num_bits=16, symmetric=symmetric
          )
      )
    pg = params_generator.ParamsGenerator(model)
    qsv = pg._get_dequantized_source_qsv(sg, 1, op_quant_config=op_cfg)
    if expected_range is None:
      self.assertIsNone(qsv)
    else:
      self.assertIsNotNone(qsv)
      np.testing.assert_allclose(qsv['min'], [[expected_range[0]]])
      np.testing.assert_allclose(qsv['max'], [[expected_range[1]]])

  def test_collect_skip_subgraphs_skips_none_op_quant_config(self):
    model = self._build_split_cache_attention_e2e_model()
    # Recipe with no matching rules for STABLEHLO_COMPOSITE yields
    # op_quant_config=None; decomposition subgraph 1 must be skipped.
    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    pg = params_generator.ParamsGenerator(model)
    self.assertIn(1, pg._collect_skip_subgraphs(rm))

  def test_collect_skip_subgraphs_transitively_skips_nested_composites(self):
    # Subgraph 0 has a NO_QUANTIZE composite pointing to subgraph 2; subgraph 2
    # contains a nested quantizable composite pointing back to subgraph 1.
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_comp]
    model.buffers = [qtyping.BufferT()]

    sg0 = qtyping.SubGraphT()
    sg0.name = b'main'
    sg0.tensors = [_make_f32_tensor(b'x0'), _make_f32_tensor(b'y0')]
    sg0.inputs = [0]
    sg0.outputs = [1]
    sg0.operators = [_make_composite_op(b'outer.unquantized', 2)]

    sg1 = qtyping.SubGraphT()
    sg1.name = b'odml.rms_norm.impl'
    sg1.tensors = [_make_f32_tensor(b'x1'), _make_f32_tensor(b'y1')]
    sg1.inputs = [0]
    sg1.outputs = [1]
    sg1.operators = []

    sg2 = qtyping.SubGraphT()
    sg2.name = b'outer.unquantized.impl'
    sg2.tensors = [_make_f32_tensor(b'x2'), _make_f32_tensor(b'y2')]
    sg2.inputs = [0]
    sg2.outputs = [1]
    sg2.operators = [_make_composite_op(b'odml.rms_norm', 1)]

    model.subgraphs = [sg0, sg1, sg2]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
    )
    pg = params_generator.ParamsGenerator(model)
    self.assertEqual(pg._collect_skip_subgraphs(rm), {1, 2})

  @parameterized.named_parameters(
      dict(
          testcase_name='decomp_input_min_max_vs_caller_histogram',
          decomp_in_method='min_max',
          decomp_consumer_method='histogram_mse',
          expected_has_histogram=False,
      ),
      dict(
          testcase_name='decomp_consumer_min_max_vs_caller_histogram',
          decomp_in_method='histogram_mse',
          decomp_consumer_method='min_max',
          expected_has_histogram=False,
      ),
      dict(
          testcase_name='all_histogram_preserved',
          decomp_in_method='histogram_mse',
          decomp_consumer_method='histogram_mse',
          expected_has_histogram=True,
      ),
  )
  def test_sync_composite_input_strips_both_sides_on_decomp_mismatch(
      self,
      decomp_in_method: str,
      decomp_consumer_method: str,
      expected_has_histogram: bool,
  ):
    model = self._build_split_cache_attention_e2e_model()
    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    rm.add_static_config(
        regex=r'.*split_cache_attention\.impl.*',
        operation_name=qtyping.TFLOperationName.INPUT,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': decomp_in_method},
    )
    rm.add_static_config(
        regex=r'.*split_cache_attention\.impl.*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': decomp_consumer_method},
    )
    qsvs = {
        'q_in': self._make_histogram_qsv(
            np.array([-8.0, 8.0], dtype=np.float32)
        ),
        'decomp_q_in': self._make_histogram_qsv(
            np.array([-8.0, 8.0], dtype=np.float32)
        ),
    }
    pg = params_generator.ParamsGenerator(model)
    pg._sync_all_composite_boundary_qsvs(qsvs, model_recipe_manager=rm)
    self.assertEqual('histogram' in qsvs['q_in'], expected_has_histogram)
    self.assertEqual(
        'histogram' in qsvs['decomp_q_in'], expected_has_histogram
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='minmax_root_feeds_histogram_chain',
          root_method='min_max',
          decomp_consumer_method='histogram_mse',
      ),
      dict(
          testcase_name='histogram_root_feeds_minmax_decomp_consumer',
          root_method='histogram_mse',
          decomp_consumer_method='min_max',
      ),
  )
  def test_sync_composite_input_strips_chain_histograms_on_mismatch(
      self, root_method: str, decomp_consumer_method: str
  ):
    model = qtyping.ModelT()
    op_code_add = qtyping.OperatorCodeT()
    op_code_add.builtinCode = qtyping.BuiltinOperator.ADD
    op_code_reshape = qtyping.OperatorCodeT()
    op_code_reshape.builtinCode = qtyping.BuiltinOperator.RESHAPE
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_add, op_code_reshape, op_code_comp]
    model.buffers = [qtyping.BufferT()]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [
        _make_f32_tensor(b'in0'),
        _make_f32_tensor(b'root_add_out'),
        _make_f32_tensor(b'reshaped_in'),
        _make_f32_tensor(b'comp_out'),
    ]
    main_sg.inputs = [0]
    main_sg.outputs = [3]

    add_op = qtyping.OperatorT()
    add_op.opcodeIndex = 0
    add_op.inputs = [0, 0]
    add_op.outputs = [1]

    reshape_op = qtyping.OperatorT()
    reshape_op.opcodeIndex = 1
    reshape_op.inputs = [1]
    reshape_op.outputs = [2]

    comp_op = _make_composite_op(
        b'odml.split_cache_attention',
        1,
        opcode_index=2,
        inputs=[2],
        outputs=[3],
    )
    main_sg.operators = [add_op, reshape_op, comp_op]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.split_cache_attention.impl'
    decomp_sg.tensors = [
        _make_f32_tensor(b'decomp_in'),
        _make_f32_tensor(b'decomp_out'),
    ]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_add = qtyping.OperatorT()
    decomp_add.opcodeIndex = 0
    decomp_add.inputs = [0, 0]
    decomp_add.outputs = [1]
    decomp_sg.operators = [decomp_add]
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    rm.add_static_config(
        regex=r'.*root_add_out.*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': root_method},
    )
    rm.add_static_config(
        regex=r'.*split_cache_attention\.impl.*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': decomp_consumer_method},
    )
    _, _, op_quant_config = params_generator.ParamsGenerator(
        model
    )._resolve_op_quant_config(comp_op, main_sg, rm)

    qsvs = {
        'root_add_out': self._make_histogram_qsv(
            np.array([-6.0, 6.0], dtype=np.float32)
        ),
        'reshaped_in': self._make_histogram_qsv(
            np.array([-6.0, 6.0], dtype=np.float32)
        ),
        'decomp_in': self._make_histogram_qsv(
            np.array([-6.0, 6.0], dtype=np.float32)
        ),
    }
    pg = params_generator.ParamsGenerator(model)
    # Invoke without precomputed `sg_in_range_method` to exercise the fallback.
    pg._sync_composite_boundary_qsvs(
        comp_op,
        main_sg,
        qsvs,
        model_recipe_manager=rm,
        op_quant_config=op_quant_config,
    )
    self.assertNotIn('histogram', qsvs['root_add_out'])
    self.assertNotIn('histogram', qsvs['reshaped_in'])
    self.assertNotIn('histogram', qsvs['decomp_in'])

  def test_sync_boundary_pair_preserves_secondary_histogram_independently(self):
    hist_qsv = self._make_histogram_qsv(np.array([-2.0, 2.0], dtype=np.float32))
    qsvs = {'primary': hist_qsv}
    params_generator._sync_boundary_pair(
        qsvs,
        'primary',
        'secondary',
        strip_primary=True,
        strip_secondary=False,
    )
    self.assertNotIn('histogram', qsvs['primary'])
    self.assertIn('histogram', qsvs['secondary'])

  def test_backfill_composite_skips_non_float_consts_and_reconciles_histograms(
      self,
  ):
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_comp]
    const_buf = qtyping.BufferT()
    const_buf.data = np.array([1, 2], dtype=np.uint8)
    model.buffers = [qtyping.BufferT(), const_buf]

    def _tensor(name: bytes, t_type: int, buf: int = 0) -> qtyping.TensorT:
      t = qtyping.TensorT()
      t.name = name
      t.shape = [1, 2]
      t.type = t_type
      t.buffer = buf
      return t

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [
        _tensor(b'x', qtyping.TensorType.FLOAT32, 0),
        _tensor(b'int4_const', qtyping.TensorType.INT4, 1),
        _tensor(b'y', qtyping.TensorType.FLOAT32, 0),
    ]
    main_sg.inputs = [0]
    main_sg.outputs = [2]
    comp_op = qtyping.OperatorT()
    comp_op.opcodeIndex = 0
    comp_op.inputs = [0, 1]
    comp_op.outputs = [2]
    comp_opts = qtyping.StableHLOCompositeOptionsT()
    comp_opts.name = b'odml.rms_norm'
    comp_opts.decompositionSubgraphIndex = 1
    comp_op.builtinOptions2Type = (
        qtyping.BuiltinOptions2.StableHLOCompositeOptions
    )
    comp_op.builtinOptions2 = comp_opts
    main_sg.operators = [comp_op]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.rms_norm.impl'
    decomp_sg.tensors = [
        _tensor(b'd_x', qtyping.TensorType.FLOAT32, 0),
        _tensor(b'd_int4', qtyping.TensorType.INT4, 0),
        _tensor(b'd_y', qtyping.TensorType.FLOAT32, 0),
    ]
    decomp_sg.inputs = [0, 1]
    decomp_sg.outputs = [2]
    decomp_sg.operators = []
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    for op_name in (
        qtyping.TFLOperationName.INPUT,
        qtyping.TFLOperationName.OUTPUT,
    ):
      rm.add_static_config(
          regex=r'.*odml\.rms_norm\.impl.*',
          operation_name=op_name,
          activation_num_bits=16,
          weight_num_bits=8,
          activation_algorithm_params={'range_method': 'min_max'},
      )

    qsvs = {
        'x': self._make_histogram_qsv(np.array([-4.0, 4.0], dtype=np.float32)),
        'y': self._make_histogram_qsv(np.array([-2.0, 2.0], dtype=np.float32)),
    }
    pg = params_generator.ParamsGenerator(model)
    pg._sync_all_composite_boundary_qsvs(qsvs, model_recipe_manager=rm)
    # Non-float INT4 constant input is skipped safely without crashing.
    self.assertNotIn('d_int4', qsvs)
    # Mismatched histogram_mse (caller) vs min_max (.impl) strips histogram on
    # both sides so boundary scales match.
    self.assertIn('d_x', qsvs)
    self.assertNotIn('histogram', qsvs['x'])
    self.assertNotIn('histogram', qsvs['d_x'])
    self.assertIn('d_y', qsvs)
    self.assertNotIn('histogram', qsvs['y'])
    self.assertNotIn('histogram', qsvs['d_y'])

  @parameterized.named_parameters(
      dict(
          testcase_name='mismatched_strips_existing_decomp_and_call',
          decomp_io_method='min_max',
          expected_has_histogram=False,
      ),
      dict(
          testcase_name='matching_preserves_existing_decomp_and_call',
          decomp_io_method='histogram_mse',
          expected_has_histogram=True,
      ),
  )
  def test_backfill_composite_reconciles_existing_decomp_qsv_histograms(
      self, decomp_io_method: str, expected_has_histogram: bool
  ):
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_comp]
    model.buffers = [qtyping.BufferT()]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [_make_f32_tensor(b'x'), _make_f32_tensor(b'y')]
    main_sg.inputs = [0]
    main_sg.outputs = [1]
    main_sg.operators = [_make_composite_op(b'odml.rms_norm', 1)]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.rms_norm.impl'
    decomp_sg.tensors = [_make_f32_tensor(b'd_x'), _make_f32_tensor(b'd_y')]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_sg.operators = []
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    for op_name in (
        qtyping.TFLOperationName.INPUT,
        qtyping.TFLOperationName.OUTPUT,
    ):
      rm.add_static_config(
          regex=r'.*odml\.rms_norm\.impl.*',
          operation_name=op_name,
          activation_num_bits=16,
          weight_num_bits=8,
          activation_algorithm_params={'range_method': decomp_io_method},
      )

    qsvs = {
        'x': self._make_histogram_qsv(np.array([-4.0, 4.0], dtype=np.float32)),
        'y': self._make_histogram_qsv(np.array([-2.0, 2.0], dtype=np.float32)),
        'd_x': self._make_histogram_qsv(
            np.array([-3.0, 3.0], dtype=np.float32)
        ),
        'd_y': self._make_histogram_qsv(
            np.array([-1.5, 1.5], dtype=np.float32)
        ),
    }
    pg = params_generator.ParamsGenerator(model)
    pg._sync_all_composite_boundary_qsvs(qsvs, model_recipe_manager=rm)
    for name in ('x', 'y', 'd_x', 'd_y'):
      self.assertEqual('histogram' in qsvs[name], expected_has_histogram)
    # Existing decomposition min/max ranges must not be overwritten.
    np.testing.assert_allclose(qsvs['d_x']['min'], [[[[-3.0]]]])
    np.testing.assert_allclose(qsvs['d_x']['max'], [[[[3.0]]]])
    np.testing.assert_allclose(qsvs['d_y']['min'], [[[[-1.5]]]])
    np.testing.assert_allclose(qsvs['d_y']['max'], [[[[1.5]]]])

  def test_generate_quantization_parameters_resyncs_when_decomp_precedes_caller(
      self,
  ):
    model = qtyping.ModelT()
    op_code_logistic = qtyping.OperatorCodeT()
    op_code_logistic.builtinCode = qtyping.BuiltinOperator.LOGISTIC
    op_code_add = qtyping.OperatorCodeT()
    op_code_add.builtinCode = qtyping.BuiltinOperator.ADD
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_logistic, op_code_add, op_code_comp]
    model.buffers = [qtyping.BufferT()]

    # Subgraph 0 is the decomposition subgraph (smaller index than caller).
    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.split_cache_attention.impl'
    decomp_sg.tensors = [
        _make_f32_tensor(b'decomp_q_in'),
        _make_f32_tensor(b'decomp_attn_out'),
    ]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_add = qtyping.OperatorT()
    decomp_add.opcodeIndex = 1
    decomp_add.inputs = [0, 0]
    decomp_add.outputs = [1]
    decomp_sg.operators = [decomp_add]

    # Subgraph 1 is the caller: LOGISTIC updates working_qsvs['q_in'] to its
    # fixed [0, 1] output range right before the composite re-syncs.
    caller_sg = qtyping.SubGraphT()
    caller_sg.name = b'main'
    caller_sg.tensors = [
        _make_f32_tensor(b'in0'),
        _make_f32_tensor(b'q_in'),
        _make_f32_tensor(b'attn_out'),
    ]
    caller_sg.inputs = [0]
    caller_sg.outputs = [2]
    logistic_op = qtyping.OperatorT()
    logistic_op.opcodeIndex = 0
    logistic_op.inputs = [0]
    logistic_op.outputs = [1]
    comp_op = _make_composite_op(
        b'odml.split_cache_attention',
        0,
        opcode_index=2,
        inputs=[1],
        outputs=[2],
    )
    caller_sg.operators = [logistic_op, comp_op]
    model.subgraphs = [decomp_sg, caller_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    wide_qsv = {
        'min': np.array([-10.0], dtype=np.float32),
        'max': np.array([10.0], dtype=np.float32),
    }
    model_qsvs = {
        'in0': copy.deepcopy(wide_qsv),
        'q_in': copy.deepcopy(wide_qsv),
        'attn_out': copy.deepcopy(wide_qsv),
        'decomp_q_in': copy.deepcopy(wide_qsv),
        'decomp_attn_out': copy.deepcopy(wide_qsv),
    }
    pg = params_generator.ParamsGenerator(model)
    self.assertEqual(pg._get_subgraph_materialization_order(), [1, 0])
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)
    # Caller materialized before decomp_sg, so LOGISTIC's fixed [0, 1] range
    # propagated into decomp_q_in before decomp_sg was materialized.
    self.assertEqual(
        results['q_in'].consumers[0].parameters,
        results['decomp_q_in'].producer.parameters,
    )
    self.assertEqual(
        results['q_in'].producer.parameters,
        results['decomp_q_in'].producer.parameters,
    )

  def test_get_subgraph_materialization_order_handles_cycles(self):
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_comp]
    model.buffers = [qtyping.BufferT()]

    sg0 = qtyping.SubGraphT()
    sg0.name = b'sg0'
    sg0.tensors = [_make_f32_tensor(b'x0'), _make_f32_tensor(b'y0')]
    sg0.inputs = [0]
    sg0.outputs = [1]
    sg0.operators = [_make_composite_op(b'cycle_a', 1)]

    sg1 = qtyping.SubGraphT()
    sg1.name = b'sg1'
    sg1.tensors = [_make_f32_tensor(b'x1'), _make_f32_tensor(b'y1')]
    sg1.inputs = [0]
    sg1.outputs = [1]
    sg1.operators = [_make_composite_op(b'cycle_b', 0)]

    sg2 = qtyping.SubGraphT()
    sg2.name = b'sg2'
    sg2.tensors = [_make_f32_tensor(b'x2'), _make_f32_tensor(b'y2')]
    sg2.inputs = [0]
    sg2.outputs = [1]
    sg2.operators = []

    model.subgraphs = [sg0, sg1, sg2]
    pg = params_generator.ParamsGenerator(model)
    self.assertEqual(pg._get_subgraph_materialization_order(), [2, 0, 1])

  def test_generate_params_refreshes_backfilled_composite_inputs(self):
    model = qtyping.ModelT()
    op_code_logistic = qtyping.OperatorCodeT()
    op_code_logistic.builtinCode = qtyping.BuiltinOperator.LOGISTIC
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_logistic, op_code_comp]
    model.buffers = [qtyping.BufferT()]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [
        _make_f32_tensor(b'in0'),
        _make_f32_tensor(b'x'),
        _make_f32_tensor(b'pre_in'),
        _make_f32_tensor(b'y'),
    ]
    main_sg.inputs = [0, 2]
    main_sg.outputs = [3]
    logistic_op = qtyping.OperatorT()
    logistic_op.opcodeIndex = 0
    logistic_op.inputs = [0]
    logistic_op.outputs = [1]
    comp_op = _make_composite_op(
        b'odml.rms_norm',
        1,
        opcode_index=1,
        inputs=[1, 2],
        outputs=[3],
    )
    main_sg.operators = [logistic_op, comp_op]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.rms_norm.impl'
    decomp_sg.tensors = [
        _make_f32_tensor(b'd_x'),
        _make_f32_tensor(b'd_pre'),
        _make_f32_tensor(b'd_y'),
    ]
    decomp_sg.inputs = [0, 1]
    decomp_sg.outputs = [2]
    decomp_sg.operators = []
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    model_qsvs = {
        'in0': {
            'min': np.array([-4.0], dtype=np.float32),
            'max': np.array([4.0], dtype=np.float32),
        },
        'x': self._make_histogram_qsv(
            np.array([-10.0, 10.0], dtype=np.float32)
        ),
        'pre_in': {
            'min': np.array([-1.0], dtype=np.float32),
            'max': np.array([1.0], dtype=np.float32),
        },
        'y': {
            'min': np.array([-2.0], dtype=np.float32),
            'max': np.array([2.0], dtype=np.float32),
        },
        # Pre-existing calibrated decomposition input must remain untouched.
        'd_pre': {
            'min': np.array([-5.0], dtype=np.float32),
            'max': np.array([5.0], dtype=np.float32),
        },
    }
    pg = params_generator.ParamsGenerator(model)
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)
    # Backfilled `d_x` refreshed to LOGISTIC's fixed [0, 1] range.
    self.assertEqual(
        results['x'].consumers[0].parameters,
        results['d_x'].producer.parameters,
    )
    self.assertEqual(
        results['x'].producer.parameters,
        results['d_x'].producer.parameters,
    )
    # Pre-existing `d_pre` kept its own [-5, 5] scale (10 / 255).
    np.testing.assert_allclose(
        results['d_pre'].producer.parameters.scale,
        [10.0 / 255.0],
        rtol=1e-5,
    )

  def test_generate_params_refreshes_merged_backfilled_inputs(self):
    model = qtyping.ModelT()
    op_code_logistic = qtyping.OperatorCodeT()
    op_code_logistic.builtinCode = qtyping.BuiltinOperator.LOGISTIC
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    model.operatorCodes = [op_code_logistic, op_code_comp]
    model.buffers = [qtyping.BufferT()]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [
        _make_f32_tensor(b'in0'),
        _make_f32_tensor(b'x0'),
        _make_f32_tensor(b'y0'),
        _make_f32_tensor(b'x1'),
        _make_f32_tensor(b'y1'),
    ]
    main_sg.inputs = [0, 3]
    main_sg.outputs = [2, 4]
    logistic_op = qtyping.OperatorT()
    logistic_op.opcodeIndex = 0
    logistic_op.inputs = [0]
    logistic_op.outputs = [1]
    comp0 = _make_composite_op(
        b'odml.rms_norm', 1, opcode_index=1, inputs=[1], outputs=[2]
    )
    comp1 = _make_composite_op(
        b'odml.rms_norm', 1, opcode_index=1, inputs=[3], outputs=[4]
    )
    main_sg.operators = [logistic_op, comp0, comp1]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.rms_norm.impl'
    decomp_sg.tensors = [_make_f32_tensor(b'd_x'), _make_f32_tensor(b'd_y')]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_sg.operators = []
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    model_qsvs = {
        'in0': {
            'min': np.array([-4.0], dtype=np.float32),
            'max': np.array([4.0], dtype=np.float32),
        },
        # Stale wide range overwritten to [0, 1] by LOGISTIC during materialize.
        'x0': {
            'min': np.array([-10.0], dtype=np.float32),
            'max': np.array([10.0], dtype=np.float32),
        },
        'x1': {
            'min': np.array([-2.0], dtype=np.float32),
            'max': np.array([3.0], dtype=np.float32),
        },
        'y0': {
            'min': np.array([-1.0], dtype=np.float32),
            'max': np.array([1.0], dtype=np.float32),
        },
        'y1': {
            'min': np.array([-1.0], dtype=np.float32),
            'max': np.array([1.0], dtype=np.float32),
        },
    }
    pg = params_generator.ParamsGenerator(model)
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)
    # Merged range across updated x0 ([0, 1]) and x1 ([-2, 3]) is [-2, 3].
    np.testing.assert_allclose(
        results['d_x'].producer.parameters.scale,
        [5.0 / 255.0],
        rtol=1e-5,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='split_cache_attention',
          comp_name=b'odml.split_cache_attention',
          decomp_sg_name=b'odml.split_cache_attention.impl',
      ),
      dict(
          testcase_name='rms_norm_backfill',
          comp_name=b'odml.rms_norm',
          decomp_sg_name=b'odml.rms_norm.impl',
      ),
  )
  def test_sync_composite_output_reconciles_caller_consumer_mismatch(
      self, comp_name: bytes, decomp_sg_name: bytes
  ):
    model = qtyping.ModelT()
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    op_code_add = qtyping.OperatorCodeT()
    op_code_add.builtinCode = qtyping.BuiltinOperator.ADD
    model.operatorCodes = [op_code_comp, op_code_add]
    model.buffers = [qtyping.BufferT()]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [
        _make_f32_tensor(b'in0'),
        _make_f32_tensor(b'comp_out'),
        _make_f32_tensor(b'consumer_out'),
    ]
    main_sg.inputs = [0]
    main_sg.outputs = [2]
    comp_op = _make_composite_op(comp_name, 1, inputs=[0], outputs=[1])
    consumer_add = qtyping.OperatorT()
    consumer_add.opcodeIndex = 1
    consumer_add.inputs = [1, 1]
    consumer_add.outputs = [2]
    main_sg.operators = [comp_op, consumer_add]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = decomp_sg_name
    decomp_sg.tensors = [
        _make_f32_tensor(b'decomp_in'),
        _make_f32_tensor(b'decomp_out'),
    ]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_sg.operators = []
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    rm.add_static_config(
        regex=r'.*consumer_out.*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=16,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'min_max'},
    )
    qsvs = {
        'in0': self._make_histogram_qsv(
            np.array([-4.0, 4.0], dtype=np.float32)
        ),
        'comp_out': self._make_histogram_qsv(
            np.array([-6.0, 6.0], dtype=np.float32)
        ),
        'consumer_out': self._make_histogram_qsv(
            np.array([-6.0, 6.0], dtype=np.float32)
        ),
        'decomp_in': self._make_histogram_qsv(
            np.array([-4.0, 4.0], dtype=np.float32)
        ),
        'decomp_out': self._make_histogram_qsv(
            np.array([-6.0, 6.0], dtype=np.float32)
        ),
    }
    pg = params_generator.ParamsGenerator(model)
    pg._sync_all_composite_boundary_qsvs(qsvs, model_recipe_manager=rm)
    self.assertNotIn('histogram', qsvs['comp_out'])
    self.assertNotIn('histogram', qsvs['decomp_out'])
    # Unrelated input boundary with all-histogram methods keeps its histogram.
    self.assertIn('histogram', qsvs['in0'])
    self.assertIn('histogram', qsvs['decomp_in'])

  @parameterized.named_parameters(
      dict(
          testcase_name='backfilled_decomp_input',
          prepopulate_decomp=False,
      ),
      dict(
          testcase_name='preexisting_decomp_input',
          prepopulate_decomp=True,
      ),
  )
  def test_generate_params_reconciles_input_consumer_mismatch(
      self, prepopulate_decomp: bool
  ):
    model = qtyping.ModelT()
    op_code_reshape = qtyping.OperatorCodeT()
    op_code_reshape.builtinCode = qtyping.BuiltinOperator.RESHAPE
    op_code_comp = qtyping.OperatorCodeT()
    op_code_comp.builtinCode = qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
    op_code_add = qtyping.OperatorCodeT()
    op_code_add.builtinCode = qtyping.BuiltinOperator.ADD
    model.operatorCodes = [op_code_reshape, op_code_comp, op_code_add]
    model.buffers = [qtyping.BufferT()]

    main_sg = qtyping.SubGraphT()
    main_sg.name = b'main'
    main_sg.tensors = [
        _make_f32_tensor(b'in0'),
        _make_f32_tensor(b'x'),
        _make_f32_tensor(b'y'),
    ]
    main_sg.inputs = [0]
    main_sg.outputs = [2]
    reshape_op = qtyping.OperatorT()
    reshape_op.opcodeIndex = 0
    reshape_op.inputs = [0]
    reshape_op.outputs = [1]
    comp_op = _make_composite_op(
        b'odml.rms_norm', 1, opcode_index=1, inputs=[1], outputs=[2]
    )
    main_sg.operators = [reshape_op, comp_op]

    decomp_sg = qtyping.SubGraphT()
    decomp_sg.name = b'odml.rms_norm.impl'
    decomp_sg.tensors = [_make_f32_tensor(b'd_x'), _make_f32_tensor(b'd_y')]
    decomp_sg.inputs = [0]
    decomp_sg.outputs = [1]
    decomp_add = qtyping.OperatorT()
    decomp_add.opcodeIndex = 2
    decomp_add.inputs = [0, 0]
    decomp_add.outputs = [1]
    decomp_sg.operators = [decomp_add]
    model.subgraphs = [main_sg, decomp_sg]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    rm.add_static_config(
        regex=r'.*odml\.rms_norm\.impl.*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'min_max'},
    )
    # Outlier distribution so histogram_mse and min_max produce distinct scales.
    vals = np.concatenate([
        np.array([-10.0, 10.0], dtype=np.float32),
        np.linspace(-0.5, 0.5, 200, dtype=np.float32),
    ])
    model_qsvs = {
        'in0': self._make_histogram_qsv(vals),
        'x': self._make_histogram_qsv(vals),
        'y': self._make_histogram_qsv(vals),
    }
    if prepopulate_decomp:
      model_qsvs['d_x'] = self._make_histogram_qsv(vals)
      model_qsvs['d_y'] = self._make_histogram_qsv(vals)
    pg = params_generator.ParamsGenerator(model)
    results = pg.generate_quantization_parameters(rm, model_qsvs=model_qsvs)
    # Boundary reconciliation strips `'histogram'` across the upstream RESHAPE
    # chain (`in0 -> x`) due to `.impl` ADD using min_max, so RESHAPE producer,
    # composite call-site consumer, and `.impl` all share the min_max scale.
    np.testing.assert_allclose(
        results['x'].consumers[0].parameters.scale,
        [[[[20.0 / 255.0]]]],
        rtol=1e-5,
    )
    self.assertEqual(
        results['x'].producer.parameters,
        results['x'].consumers[0].parameters,
    )
    self.assertEqual(
        results['x'].consumers[0].parameters,
        results['d_x'].producer.parameters,
    )

  def test_sync_composite_input_strips_const_call_site_histogram(self):
    model = self._build_split_cache_attention_e2e_model()
    # Replace `q_in` (index 7) with a constant float buffer that has an outlier
    # distribution so histogram_mse and min_max compute distinct scales.
    vals = np.concatenate([
        np.array([-10.0, 10.0], dtype=np.float32),
        np.linspace(-0.5, 0.5, 200, dtype=np.float32),
    ])
    const_buf = qtyping.BufferT()
    const_buf.data = np.frombuffer(vals.tobytes(), dtype=np.uint8)
    model.buffers.append(const_buf)
    q_in_tensor = model.subgraphs[0].tensors[7]
    q_in_tensor.shape = [1, 1, 1, len(vals)]
    q_in_tensor.buffer = len(model.buffers) - 1
    model.subgraphs[1].tensors[0].shape = [1, 1, 1, len(vals)]
    # Drop the ADD op that previously produced `q_in` (index 7).
    model.subgraphs[0].operators = [
        op
        for op in model.subgraphs[0].operators
        if 7 not in (op.outputs or ())
    ]

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': 'histogram_mse'},
    )
    unit_qsv = self._make_histogram_qsv(
        np.array([-1.0, 1.0], dtype=np.float32)
    )
    qsvs = {}
    for sg in model.subgraphs:
      for t in sg.tensors:
        if t.type == qtyping.TensorType.FLOAT32:
          qsvs[t.name.decode()] = copy.deepcopy(unit_qsv)
    qsvs['q_in'] = self._make_histogram_qsv(vals)
    qsvs['decomp_q_in'] = self._make_histogram_qsv(vals)
    pg = params_generator.ParamsGenerator(model)
    synced = copy.deepcopy(qsvs)
    pg._sync_all_composite_boundary_qsvs(synced, model_recipe_manager=rm)
    self.assertNotIn('histogram', synced['decomp_q_in'])

    results = pg.generate_quantization_parameters(rm, model_qsvs=qsvs)
    call_params = results['q_in'].consumers[0].parameters
    decomp_params = results['decomp_q_in'].producer.parameters
    # Constant `q_in` ignores histograms in `get_tensor_quant_params`; stripping
    # `'histogram'` from `decomp_q_in` ensures both sides get identical min/max
    # scale and zero-point.
    np.testing.assert_allclose(
        call_params.scale, [[[[20.0 / 255.0]]]], rtol=1e-5
    )
    np.testing.assert_array_equal(call_params.scale, decomp_params.scale)
    np.testing.assert_array_equal(
        call_params.zero_point, decomp_params.zero_point
    )


class ParamsGeneratorAlreadyQuantizedModelTest(absltest.TestCase):

  def test_check_is_float_model_succeeds_when_model_is_float(self):
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/conv_fc_mnist.tflite'
    )
    test_model = tfl_flatbuffer_utils.read_model(test_model_path)
    _ = params_generator.ParamsGenerator(test_model)

  def test_check_is_quantized_model_succeeds_when_model_is_quantized(self):
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/mnist_quantized.tflite'
    )
    test_model = tfl_flatbuffer_utils.read_model(test_model_path)
    _ = params_generator.ParamsGenerator(test_model)


if __name__ == '__main__':
  absltest.main()
