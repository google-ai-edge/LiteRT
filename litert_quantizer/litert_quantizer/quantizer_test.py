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

import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import os
import io
from litert_quantizer import algorithm_manager
from litert_quantizer import calibrator
from litert_quantizer import default_policy
from litert_quantizer import model_modifier
from litert_quantizer import model_validator
from litert_quantizer import qtyping
from litert_quantizer import quantizer
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize
from litert_quantizer.utils import recipe_utils
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_interpreter_utils

_ComputePrecision = qtyping.ComputePrecision
_TFLOpName = qtyping.TFLOperationName
_TensorQuantConfig = qtyping.TensorQuantizationConfig
_TensorDataType = qtyping.TensorDataType
_AlgorithmName = quantizer.AlgorithmName
_CalibrationMode = calibrator.CalibrationMode

TEST_DATA_PREFIX_PATH = test_utils.get_path_to_datafile('')
_MULTI_SIGNATURE_CALIBRATION_DATASET = {
    'add': [{'x': np.array([2.0], dtype=np.float32)}],
    'multiply': [{'x': np.array([1.0], dtype=np.float32)}],
}
_RNG = np.random.default_rng(66)


def _get_calibration_data(num_samples: int = 16):
  calibration_samples = []
  for _ in range(num_samples):
    calibration_samples.append(
        {'conv2d_input': _RNG.uniform(size=(1, 28, 28, 1)).astype(np.float32)}
    )
  calibration_data = {
      tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: calibration_samples,
  }
  return calibration_data


def _is_all_signature_defs_inputs_float(model_content: bytes):
  tfl_interpreter = tfl_interpreter_utils.create_tfl_interpreter(model_content)
  for signature_key in tfl_interpreter.get_signature_list():
    input_details = tfl_interpreter.get_signature_runner(
        signature_key
    ).get_input_details()
    for tensor_details in input_details.values():
      if tensor_details['dtype'] != np.float32:
        return False
  return True


def _is_all_signature_defs_outputs_float(model_content: bytes):
  tfl_interpreter = tfl_interpreter_utils.create_tfl_interpreter(model_content)
  for signature_key in tfl_interpreter.get_signature_list():
    output_details = tfl_interpreter.get_signature_runner(
        signature_key
    ).get_output_details()
    for tensor_details in output_details.values():
      if tensor_details['dtype'] != np.float32:
        return False
  return True


class QuantizerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp_save_path = self.create_tempdir().full_path
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/conv_fc_mnist.tflite'
    )
    self._test_recipe = recipe_utils.resolve_recipe('default_af32w8float')
    self._quantizer = quantizer.Quantizer(
        self._test_model_path, self._test_recipe
    )

  def test_update_quantization_recipe_succeeds(self):
    self._quantizer.load_quantization_recipe(self._test_recipe)
    scope_regex = '.*/Dense/.*'
    new_op_config = qtyping.OpQuantizationConfig(
        weight_tensor_config=_TensorQuantConfig(num_bits=4, symmetric=True),
        compute_precision=_ComputePrecision.INTEGER,  # DRQ.
    )
    self._quantizer.update_quantization_recipe(
        regex=scope_regex,
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_config=new_op_config,
    )
    updated_recipe = self._quantizer.get_quantization_recipe()
    self.assertLen(updated_recipe, 2)

    added_config = updated_recipe[-1]
    self.assertEqual(added_config['regex'], scope_regex)
    self.assertEqual(
        added_config['op_config']['compute_precision'],
        new_op_config.compute_precision,
    )

  def test_add_dynamic_config_succeeds(self):
    self._quantizer.load_quantization_recipe(self._test_recipe)
    scope_regex = '.*/Dense/.*'
    self._quantizer.add_dynamic_config(
        regex=scope_regex,
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        num_bits=8,
    )
    updated_recipe = self._quantizer.get_quantization_recipe()
    self.assertLen(updated_recipe, 2)

    added_config = updated_recipe[-1]
    self.assertEqual(added_config['regex'], scope_regex)
    self.assertEqual(
        added_config['op_config']['compute_precision'],
        qtyping.ComputePrecision.INTEGER,
    )
    self.assertFalse(added_config['op_config']['explicit_dequantize'])
    self.assertEqual(
        added_config['op_config']['weight_tensor_config']['num_bits'], 8
    )

  def test_add_weight_only_config_succeeds(self):
    self._quantizer.load_quantization_recipe(self._test_recipe)
    scope_regex = '.*/Dense/.*'
    self._quantizer.add_weight_only_config(
        regex=scope_regex,
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        num_bits=4,
    )
    updated_recipe = self._quantizer.get_quantization_recipe()
    self.assertLen(updated_recipe, 2)

    added_config = updated_recipe[-1]
    self.assertEqual(added_config['regex'], scope_regex)
    self.assertEqual(
        added_config['op_config']['compute_precision'],
        qtyping.ComputePrecision.FLOAT,
    )
    self.assertTrue(added_config['op_config']['explicit_dequantize'])
    self.assertEqual(
        added_config['op_config']['weight_tensor_config']['num_bits'], 4
    )

  def test_add_static_config_succeeds(self):
    self._quantizer.load_quantization_recipe(self._test_recipe)
    scope_regex = '.*/Dense/.*'
    self._quantizer.add_static_config(
        regex=scope_regex,
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        activation_num_bits=8,
        weight_num_bits=4,
    )
    updated_recipe = self._quantizer.get_quantization_recipe()
    self.assertLen(updated_recipe, 2)

    added_config = updated_recipe[-1]
    self.assertEqual(added_config['regex'], scope_regex)
    self.assertEqual(
        added_config['op_config']['compute_precision'],
        qtyping.ComputePrecision.INTEGER,
    )
    self.assertFalse(added_config['op_config']['explicit_dequantize'])
    self.assertEqual(
        added_config['op_config']['activation_tensor_config']['num_bits'], 8
    )
    self.assertEqual(
        added_config['op_config']['weight_tensor_config']['num_bits'], 4
    )

  def test_load_quantization_recipe_succeeds(self):
    qt = quantizer.Quantizer(self._test_model_path, None)
    qt.load_quantization_recipe(self._test_recipe)
    self.assertEqual(qt.get_quantization_recipe(), self._test_recipe)

    # Load a different recipe.
    new_recipe = recipe_utils.resolve_recipe('dynamic_wi8_afp32')
    qt.load_quantization_recipe('dynamic_wi8_afp32')
    self.assertEqual(qt.get_quantization_recipe(), new_recipe)

  @parameterized.product(
      recipe_name=[
          'default_a8w8',
          'default_a16w8',
      ],
      mode=[
          _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
          _CalibrationMode.CALIBRATION_PROFILER_BASED,
      ],
  )
  def test_calibrate_required_recipe_succeeds(self, recipe_name, mode):
    self._quantizer.load_quantization_recipe(recipe_name)
    self.assertTrue(self._quantizer.need_calibration)
    # Calibrate with empty state.
    calib_data = _get_calibration_data()
    calibration_result = self._quantizer.calibrate(calib_data, mode=mode)
    self.assertLen(calibration_result, 7)

  @parameterized.product(
      recipe_name=[
          'default_a8w8',
          'default_a16w8',
      ],
      mode=[
          _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
          _CalibrationMode.CALIBRATION_PROFILER_BASED,
      ],
  )
  def test_reloaded_calibration_succeeds(self, recipe_name, mode):
    self._quantizer.load_quantization_recipe(recipe_name)
    calib_data = _get_calibration_data()
    calibration_result = self._quantizer.calibrate(calib_data, mode=mode)
    # Load and calibrate again.
    updated_calibration_result = self._quantizer.calibrate(
        calib_data, previous_calibration_result=calibration_result, mode=mode
    )
    self.assertLen(updated_calibration_result, 7)
    self.assertNotEqual(
        calibration_result['StatefulPartitionedCall:0'],
        updated_calibration_result['StatefulPartitionedCall:0'],
    )

  def test_calibrate_unsupported_mode_raises_error(self):
    self._quantizer.load_quantization_recipe('default_a8w8')
    with self.assertRaisesRegex(
        ValueError, r'Unsupported calibration mode: .*INFERENCE'
    ):
      self._quantizer.calibrate(
          _get_calibration_data(), mode=_CalibrationMode.INFERENCE
      )

  @parameterized.product(
      recipe_name=[
          'dynamic_legacy_wi8_afp32',
          'dynamic_wi8_afp32',
          'default_af32w8float',
      ],
      mode=[
          _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
          _CalibrationMode.CALIBRATION_PROFILER_BASED,
      ],
  )
  def test_calibrate_nonrequired_recipe_succeeds(self, recipe_name, mode):
    self._quantizer.load_quantization_recipe(recipe_name)
    self.assertFalse(self._quantizer.need_calibration)
    # Empty calibration result if no calibration is required.
    calibration_result = self._quantizer.calibrate(
        _get_calibration_data(), mode=mode
    )
    self.assertEmpty(calibration_result)

  def test_quantize_no_calibration_succeeds(self):
    self._quantizer.load_quantization_recipe(self._test_recipe)
    self.assertIsNone(self._quantizer._result.quantized_model)
    quant_result = self._quantizer.quantize()
    self.assertEqual(quant_result.recipe, self._test_recipe)
    self.assertIsNotNone(quant_result.quantized_model)

  @parameterized.product(
      recipe_name=[
          'default_a8w8',
          'default_a16w8',
      ],
      mode=[
          _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
          _CalibrationMode.CALIBRATION_PROFILER_BASED,
      ],
  )
  def test_quantize_calibration_needed_succeeds(self, recipe_name, mode):
    recipe = recipe_utils.resolve_recipe(recipe_name)

    self._quantizer.load_quantization_recipe(recipe_name)
    self.assertTrue(self._quantizer.need_calibration)
    calibration_result = self._quantizer.calibrate(
        _get_calibration_data(), mode=mode
    )

    self.assertIsNone(self._quantizer._result.quantized_model)
    quant_result = self._quantizer.quantize(calibration_result)
    self.assertEqual(quant_result.recipe, recipe)
    self.assertIsNotNone(quant_result.quantized_model)

  @parameterized.parameters(
      'default_a8w8',
      'default_a16w8',
  )
  def test_quantize_calibration_needed_raise_error(self, recipe_name):
    self._quantizer.load_quantization_recipe(recipe_name)
    self.assertTrue(self._quantizer.need_calibration)
    error_message = (
        'Model quantization statistics values (QSVs) are required for the input'
        ' recipe.'
    )
    with self.assertRaisesWithPredicateMatch(
        RuntimeError, lambda err: error_message in str(err)
    ):
      self._quantizer.quantize()

  def test_quantize_no_recipe_raise_error(self):
    qt = quantizer.Quantizer(self._test_model_path, None)
    error_message = 'Can not quantize without a quantization recipe.'
    with self.assertRaisesWithPredicateMatch(
        RuntimeError, lambda err: error_message in str(err)
    ):
      qt.quantize()

  def test_save_succeeds(self):
    model_name = 'test_model'
    self._quantizer.load_quantization_recipe(self._test_recipe)
    result = self._quantizer.quantize()
    result.save(self._tmp_save_path, model_name)
    saved_recipe_path = str(
        pathlib.Path(self._tmp_save_path) / (model_name + '_recipe.json')
    )
    saved_recipe = recipe_utils.resolve_recipe(saved_recipe_path)
    self.assertEqual(saved_recipe, self._test_recipe)

  def test_saved_legacy_recipe_lacks_block_size(self):
    model_name = 'test_model'
    legacy_recipe_name = 'dynamic_legacy_wi8_afp32'
    self._quantizer.load_quantization_recipe(legacy_recipe_name)
    result = self._quantizer.quantize()
    result.save(self._tmp_save_path, model_name)
    saved_recipe_path = str(
        pathlib.Path(self._tmp_save_path) / (model_name + '_recipe.json')
    )
    saved_recipe = recipe_utils.resolve_recipe(saved_recipe_path)
    legacy_recipe = recipe_utils.resolve_recipe(legacy_recipe_name)

    self.assertNotEqual(saved_recipe, legacy_recipe)

    # Verify that the default test recipe contains 'block_size'.
    has_block_size = False
    for config in legacy_recipe:
      op_config = config.get('op_config')
      if op_config:
        weight_config = op_config.get('weight_tensor_config')
        if weight_config and 'block_size' in weight_config:
          has_block_size = True
          break
    self.assertTrue(has_block_size)

    # Verify that the saved recipe does not have 'block_size'.
    for config in saved_recipe:
      op_config = config.get('op_config')
      if op_config:
        weight_config = op_config.get('weight_tensor_config')
        if weight_config:
          self.assertNotIn('block_size', weight_config)

  def test_save_no_quantize_raise_error(self):
    error_message = 'No quantized model to save.'
    with self.assertRaisesWithPredicateMatch(
        RuntimeError, lambda err: error_message in str(err)
    ):
      self._quantizer._result.save(self._tmp_save_path, 'test_model')

  def test_export_model_succeeds(self):
    model_name = 'exported_model'
    self._quantizer.load_quantization_recipe(self._test_recipe)
    result = self._quantizer.quantize()

    exported_model_path = str(
        pathlib.Path(self._tmp_save_path) / (model_name + '.tflite')
    )
    self.assertFalse(pathlib.Path(exported_model_path).exists())
    result.export_model(exported_model_path)
    self.assertTrue(pathlib.Path(exported_model_path).exists())

  def test_compare_succeeds(self):
    self._quantizer.quantize()
    validation_result = self._quantizer.validate()
    validation_result = validation_result.get_signature_comparison_result()
    self.assertIsNotNone(validation_result)
    self.assertIn(
        'sequential/dense_1/MatMul', validation_result.intermediate_tensors
    )

  def test_validate_output_tensors_only_succeeds(self):
    self._quantizer.quantize()
    validation_result = self._quantizer.validate(
        validate_output_tensors_only=True
    )
    validation_result = validation_result.get_signature_comparison_result()
    self.assertIsNotNone(validation_result)
    self.assertEmpty(validation_result.input_tensors)
    self.assertEmpty(validation_result.constant_tensors)
    self.assertEmpty(validation_result.intermediate_tensors)
    self.assertNotEmpty(validation_result.output_tensors)
    self.assertIn('StatefulPartitionedCall:0', validation_result.output_tensors)

  def test_validate_with_quantized_model_arg_succeeds(self):
    self._quantizer.quantize()
    quantized_model = self._quantizer._result.quantized_model
    self.assertIsNotNone(quantized_model)

    new_quantizer = quantizer.Quantizer(
        self._test_model_path, previous_quantized_model=quantized_model
    )
    validation_result = new_quantizer.validate()
    validation_result = validation_result.get_signature_comparison_result()
    self.assertIsNotNone(validation_result)
    self.assertIn(
        'sequential/dense_1/MatMul', validation_result.intermediate_tensors
    )

  def test_validate_with_quantized_model_path_succeeds(self):
    quant_result = self._quantizer.quantize()
    quantized_model_path = str(
        pathlib.Path(self._tmp_save_path) / 'quantized_model.tflite'
    )
    quant_result.export_model(quantized_model_path)
    expected_size_reduction = (
        self._quantizer.validate().get_model_size_reduction()
    )

    new_quantizer = quantizer.Quantizer(
        self._test_model_path, previous_quantized_model=quantized_model_path
    )
    validation_result = new_quantizer.validate()

    self.assertEqual(
        validation_result.get_model_size_reduction(), expected_size_reduction
    )
    self.assertIn(
        'sequential/dense_1/MatMul',
        validation_result.get_signature_comparison_result().intermediate_tensors,
    )

  def test_load_custom_policies_succeeds(self):

    test_op_config = qtyping.OpQuantizationConfig(
        weight_tensor_config=_TensorQuantConfig(num_bits=4, symmetric=True),
        compute_precision=_ComputePrecision.INTEGER,
    )

    # Check if the quant config is supported by default policy.
    self._quantizer.update_quantization_recipe(
        regex='.*/Dense/.*',
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        op_config=test_op_config,
    )

    # Check if the quant config fails on dummy policy.
    dummy_policy_path = test_utils.get_path_to_datafile(
        'policies/dummy_config_policy.json'
    )
    self._quantizer.load_config_policy(dummy_policy_path)
    with self.assertRaisesRegex(
        ValueError, 'Unsupported op for .*FULLY_CONNECTED'
    ):
      self._quantizer.update_quantization_recipe(
          regex='.*/Dense/.*',
          operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
          algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
          op_config=test_op_config,
      )

    # Check if the quant config is supported by example policy in *.json file.
    default_policy_path = test_utils.get_path_to_datafile(
        'policies/example_config_policy.json'
    )
    self._quantizer.load_config_policy(default_policy_path)
    self._quantizer.update_quantization_recipe(
        regex='.*/Dense/.*',
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_config=test_op_config,
    )

    # Restore default policy to avoid side effects on other tests.
    algorithm_manager.register_config_check_policy_func(
        algorithm_manager.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        default_policy.DEFAULT_CONFIG_CHECK_POLICY,
    )

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_two_pass_quantization_with_conv_and_fc_succeeds(self, mode):
    float_model_path = self._test_model_path

    drq_recipe_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'recipes/dynamic_wi8_afp32_hadamard_recipe.json'
    )
    drq_quantizer = quantizer.Quantizer(float_model_path)
    drq_quantizer.load_quantization_recipe(drq_recipe_path)
    drq_result = drq_quantizer.quantize()
    drq_model_path = str(pathlib.Path(self._tmp_save_path) / 'drq_model.tflite')
    drq_result.export_model(drq_model_path)

    srq_recipe_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'recipes/default_a8w8_recipe.json'
    )
    srq_quantizer = quantizer.Quantizer(drq_model_path)
    srq_quantizer.load_quantization_recipe(srq_recipe_path)
    representative_dataset = (
        tfl_interpreter_utils.create_random_normal_input_data(
            drq_model_path, num_samples=1
        )
    )
    calibration_result = srq_quantizer.calibrate(
        representative_dataset, mode=mode
    )
    srq_result = srq_quantizer.quantize(calibration_result)
    srq_model_path = str(pathlib.Path(self._tmp_save_path) / 'srq_model.tflite')
    srq_result.export_model(srq_model_path)


class QuantizerBytearrayInputs(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/conv_fc_mnist.tflite'
    )
    with open(self._test_model_path, 'rb') as f:
      model_content = bytearray(f.read())
    self._test_recipe = recipe_utils.resolve_recipe('default_af32w8float')
    self._quantizer = quantizer.Quantizer(model_content, self._test_recipe)

  def test_quantize_compare_succeeds(self):
    quant_result = self._quantizer.quantize()
    self.assertEqual(quant_result.recipe, self._test_recipe)
    self.assertIsNotNone(quant_result.quantized_model)
    validation_result = self._quantizer.validate()
    validation_result = validation_result.get_signature_comparison_result()
    self.assertIsNotNone(validation_result)
    self.assertIn(
        'sequential/dense_1/MatMul', validation_result.intermediate_tensors
    )

  def test_compare_succeeds(self):
    self._quantizer.quantize()
    validation_result = self._quantizer.validate()
    validation_result = validation_result.get_signature_comparison_result()
    self.assertIsNotNone(validation_result)
    self.assertIn(
        'sequential/dense_1/MatMul', validation_result.intermediate_tensors
    )


# TODO: b/364974841 - Add more tests after multiple signatures are supported
# for calibrate and quantize.
class QuantizerMultiSignatureModelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp_save_path = self.create_tempdir().full_path
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/two_signatures.tflite'
    )
    self._test_recipe = recipe_utils.resolve_recipe('default_a8w8')
    self._calibration_result = {
        'add_x:0': {'min': -2.0, 'max': 2.0},
        'PartitionedCall:0': {'min': -8.0, 'max': 12.0},
        'multiply_x:0': {'min': -2.0, 'max': 2.0},
        'PartitionedCall_1:0': {'min': -20.0, 'max': 20.0},
    }
    self._quantizer = quantizer.Quantizer(
        self._test_model_path, self._test_recipe
    )

  @parameterized.named_parameters(
      ('default_random_data', None),
      ('specific_data', _MULTI_SIGNATURE_CALIBRATION_DATASET),
  )
  def test_validate_multiple_signatures_succeeds(self, test_data):
    self._quantizer.quantize(self._calibration_result)
    validation_result = self._quantizer.validate(test_data)
    available_signatures = validation_result.available_signature_keys()
    self.assertLen(available_signatures, 2)

    add_result = validation_result.get_signature_comparison_result('add')
    self.assertIn(quantizer.ValidationErrorMetric.MSE, add_result.error_metrics)
    self.assertIn('add_x:0', add_result.input_tensors)
    self.assertIn('PartitionedCall:0', add_result.output_tensors)
    self.assertIn('Add/y', add_result.constant_tensors)
    self.assertEmpty(add_result.intermediate_tensors)

    mul_result = validation_result.get_signature_comparison_result('multiply')
    self.assertIn(quantizer.ValidationErrorMetric.MSE, mul_result.error_metrics)
    self.assertIn('multiply_x:0', mul_result.input_tensors)
    self.assertIn('PartitionedCall_1:0', mul_result.output_tensors)
    self.assertIn('Mul/y', mul_result.constant_tensors)
    self.assertEmpty(mul_result.intermediate_tensors)

  def test_validate_add_signature_succeeds(self):
    test_data = {'add': [{'x': np.array([2.0]).astype(np.float32)}]}
    self._quantizer.quantize(self._calibration_result)
    validation_result = self._quantizer.validate(test_data)
    available_signatures = validation_result.available_signature_keys()
    self.assertLen(available_signatures, 1)
    self.assertIn('add', available_signatures)
    add_result = validation_result.get_signature_comparison_result('add')
    self.assertIn(quantizer.ValidationErrorMetric.MSE, add_result.error_metrics)
    self.assertIn('add_x:0', add_result.input_tensors)
    self.assertIn('PartitionedCall:0', add_result.output_tensors)
    self.assertIn('Add/y', add_result.constant_tensors)
    self.assertEmpty(add_result.intermediate_tensors)

  def test_validate_multiply_signature_succeeds(self):
    test_data = {'multiply': [{'x': np.array([1.0]).astype(np.float32)}]}
    self._quantizer.quantize(self._calibration_result)
    validation_result = self._quantizer.validate(test_data)
    available_signatures = validation_result.available_signature_keys()
    self.assertLen(available_signatures, 1)
    self.assertIn('multiply', available_signatures)
    mul_result = validation_result.get_signature_comparison_result('multiply')
    self.assertIn(quantizer.ValidationErrorMetric.MSE, mul_result.error_metrics)
    self.assertIn('multiply_x:0', mul_result.input_tensors)
    self.assertIn('PartitionedCall_1:0', mul_result.output_tensors)
    self.assertIn('Mul/y', mul_result.constant_tensors)
    self.assertEmpty(mul_result.intermediate_tensors)

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_validate_quantize_after_calibration_succeeds(self, mode):
    calib_result = self._quantizer.calibrate(
        _MULTI_SIGNATURE_CALIBRATION_DATASET, mode=mode
    )
    self._quantizer.quantize(calib_result)
    validation_result = self._quantizer.validate(
        _MULTI_SIGNATURE_CALIBRATION_DATASET
    )
    available_signatures = validation_result.available_signature_keys()
    self.assertLen(available_signatures, 2)

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_constant_buffer_shared_by_tensors_with_different_quantization_params_succeeds(
      self, mode
  ):
    recipe = [
        dict({
            'regex': '.*',
            'operation': 'ADD',
            'algorithm_key': 'min_max_uniform_quantize',
            'op_config': {
                'activation_tensor_config': {
                    'num_bits': 8,
                    'symmetric': False,
                    'granularity': 'TENSORWISE',
                    'dtype': 'INT',
                },
                'weight_tensor_config': {
                    'num_bits': 8,
                    'symmetric': True,
                    'granularity': 'CHANNELWISE',
                    'dtype': 'INT',
                },
                'compute_precision': 'INTEGER',
                'explicit_dequantize': False,
                'skip_checks': False,
            },
        })
    ]
    qt = quantizer.Quantizer(self._test_model_path, recipe)
    calib_result = qt.calibrate(_MULTI_SIGNATURE_CALIBRATION_DATASET, mode=mode)
    self.assertIsNotNone(qt.quantize(calib_result).quantized_model)

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_quantization_with_insufficient_calibration(self, mode):
    # Run calibration for one signature only.
    scarce_calibration_dataset = {
        'add': [{'x': np.array([2.0], dtype=np.float32)}],
    }
    calib_result = self._quantizer.calibrate(
        scarce_calibration_dataset, mode=mode
    )

    # Quantize and expect an error about missing signature in calibration data.
    error_message = 'MUL(index: 0) not found in tensor_name_to_qsv'
    with self.assertRaisesWithPredicateMatch(
        ValueError, lambda err: error_message in str(err)
    ):
      self._quantizer.quantize(calib_result)


class QuantizerToyGemma2Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp_save_path = self.create_tempdir().full_path
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / 'tests/models/toy_model_with_kv_cache_multi_signature.tflite',
    )

    self._toy_gemma2_calibration_dataset = {
        'signature_1': [{
            'cache_0': _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            'cache_1': _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            'positions': (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
            'tokens': (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
        }],
        'signature_2': [{
            'cache_0': _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            'cache_1': _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            'positions': (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
            'tokens': (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
        }],
    }

    self._test_recipe = recipe_utils.resolve_recipe('default_a8w8')

    self._quantizer = quantizer.Quantizer(
        self._test_model_path, self._test_recipe
    )

    self._quantizer.update_quantization_recipe(
        regex='.*',
        operation_name=qtyping.TFLOperationName.OUTPUT,
        algorithm_key=_AlgorithmName.NO_QUANTIZE,
    )

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_toy_gemma2_quantization_succeeds(self, mode):
    calib_result = self._quantizer.calibrate(
        self._toy_gemma2_calibration_dataset, mode=mode
    )
    self.assertIsNotNone(calib_result)
    self._quantizer.quantize(calib_result)
    self.assertIsNotNone(self._quantizer._result.quantized_model)

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_toy_gemma2_update_signature_defs_succeeds(self, mode):

    self.assertTrue(
        _is_all_signature_defs_outputs_float(
            open(self._test_model_path, 'rb').read()
        )
    )
    calib_result = self._quantizer.calibrate(
        self._toy_gemma2_calibration_dataset, mode=mode
    )
    self.assertIsNotNone(calib_result)
    self._quantizer.quantize(calib_result)
    self.assertIsNotNone(self._quantizer._result.quantized_model)
    self.assertTrue(
        _is_all_signature_defs_outputs_float(
            self._quantizer._result.quantized_model
        )
    )


class QuantizerFullyConnectedTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp_save_path = self.create_tempdir().full_path
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models/single_fc.tflite',
    )

    self._test_recipe = recipe_utils.resolve_recipe('default_a8w8')

    self._quantizer = quantizer.Quantizer(
        self._test_model_path, self._test_recipe
    )

    self._quantizer.update_quantization_recipe(
        regex='.*',
        operation_name=qtyping.TFLOperationName.INPUT,
        algorithm_key=_AlgorithmName.NO_QUANTIZE,
    )
    self._quantizer.update_quantization_recipe(
        regex='.*',
        operation_name=qtyping.TFLOperationName.OUTPUT,
        algorithm_key=_AlgorithmName.NO_QUANTIZE,
    )

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_fully_connected_quantization_succeeds(self, mode):
    calib_result = self._quantizer.calibrate(
        tfl_interpreter_utils.create_random_normal_input_data(
            self._test_model_path, num_samples=4
        ),
        mode=mode,
    )
    self.assertIsNotNone(calib_result)
    self._quantizer.quantize(calib_result)
    self.assertIsNotNone(self._quantizer._result.quantized_model)

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_fully_connected_quantization_update_signature_defs_succeeds(
      self, mode
  ):

    model_content = open(self._test_model_path, 'rb').read()
    self.assertTrue(_is_all_signature_defs_inputs_float(model_content))
    self.assertTrue(_is_all_signature_defs_outputs_float(model_content))

    calib_result = self._quantizer.calibrate(
        tfl_interpreter_utils.create_random_normal_input_data(
            self._test_model_path, num_samples=4
        ),
        mode=mode,
    )
    self.assertIsNotNone(calib_result)
    quant_result = self._quantizer.quantize(calib_result)
    self.assertIsNotNone(quant_result.quantized_model)

    self.assertTrue(
        _is_all_signature_defs_inputs_float(quant_result.quantized_model)
    )
    self.assertTrue(
        _is_all_signature_defs_outputs_float(quant_result.quantized_model)
    )


class CalibrationModesParityTest(parameterized.TestCase):

  @parameterized.parameters(
      'single_fc.tflite',
      'conv_fc_mnist.tflite',
      'two_signatures.tflite',
  )
  def test_parity_between_calibration_modes(self, model_name):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models' / model_name
    )
    input_data = tfl_interpreter_utils.create_random_normal_input_data(
        model_path, random_seed=0
    )
    _test_recipe = recipe_utils.resolve_recipe('default_a8w8')
    qt = quantizer.Quantizer(model_path, _test_recipe)
    self.assertTrue(qt.need_calibration)

    # 1. Run CALIBRATION_PRESERVE_ALL_TENSORS
    calib_preserve = qt.calibrate(
        input_data, mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS
    )
    model_preserve = qt.quantize(calib_preserve).quantized_model

    # 2. Run CALIBRATION_PROFILER_BASED
    calib_profiler = qt.calibrate(
        input_data, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    model_profiler = qt.quantize(calib_profiler).quantized_model

    # 3. Compare models by running inference. Note that quantized models
    # might be binary different due to slight floating point differences in
    # QSVs.
    validation_result = model_validator.compare_model(
        model_preserve,
        model_profiler,
        input_data,
        error_metrics=[quantizer.ValidationErrorMetric.MSE],
    )

    for sig_key in validation_result.available_signature_keys():
      sig_result = validation_result.get_signature_comparison_result(sig_key)
      for output_name, errors in sig_result.output_tensors.items():
        self.assertLess(
            errors[quantizer.ValidationErrorMetric.MSE.value],
            1e-10,
            f'Output mismatch for {sig_key}:{output_name}',
        )

  @parameterized.parameters(
      ('single_fc.tflite', 'histogram_mse', 1, 1e-10),
      ('conv_fc_mnist.tflite', 'histogram_mse', 1, 1e-10),
      ('two_signatures.tflite', 'histogram_percentile', 1, 1e-10),
      ('single_fc.tflite', 'histogram_mse', 4, 1e-4),
      ('conv_fc_mnist.tflite', 'histogram_mse', 4, 1e-4),
      ('two_signatures.tflite', 'histogram_percentile', 4, 1e-4),
  )
  @absltest.skipIf(
      not hasattr(calibrator._pywrap_tfl_calibration, 'TensorHistogram'),
      'Requires _pywrap_tfl_calibration.TensorHistogram',
  )
  def test_parity_between_calibration_modes_with_histogram_range(
      self, model_name, range_method, num_samples, mse_tol
  ):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models' / model_name
    )
    input_data = tfl_interpreter_utils.create_random_normal_input_data(
        model_path, num_samples=num_samples, random_seed=0
    )
    qt = quantizer.Quantizer(model_path)
    qt.add_static_config(
        regex='.*',
        operation_name=_TFLOpName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': range_method},
    )
    self.assertTrue(qt.need_calibration)

    calib_preserve = qt.calibrate(
        input_data, mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS
    )
    model_preserve = qt.quantize(calib_preserve).quantized_model

    calib_profiler = qt.calibrate(
        input_data, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    model_profiler = qt.quantize(calib_profiler).quantized_model

    validation_result = model_validator.compare_model(
        model_preserve,
        model_profiler,
        input_data,
        error_metrics=[quantizer.ValidationErrorMetric.MSE],
    )

    for sig_key in validation_result.available_signature_keys():
      sig_result = validation_result.get_signature_comparison_result(sig_key)
      for output_name, errors in sig_result.output_tensors.items():
        self.assertLess(
            errors[quantizer.ValidationErrorMetric.MSE.value],
            mse_tol,
            f'Output mismatch for {sig_key}:{output_name}',
        )

  @parameterized.parameters(
      _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      _CalibrationMode.CALIBRATION_PROFILER_BASED,
  )
  def test_signatureless_model_matches_signature_model(self, mode):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models/single_fc.tflite'
    )
    signatureless_model = test_utils.read_model_without_signatures(model_path)
    samples = [
        _RNG.uniform(-1.0, 1.0, size=(1, 8)).astype(np.float32)
        for _ in range(4)
    ]

    def calibrate_and_quantize(float_model, input_name):
      qt = quantizer.Quantizer(float_model)
      qt.add_static_config(
          regex='.*',
          operation_name=_TFLOpName.ALL_SUPPORTED,
          activation_num_bits=8,
          weight_num_bits=8,
      )
      calib_result = qt.calibrate(
          {
              tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [
                  {input_name: x} for x in samples
              ]
          },
          mode=mode,
      )
      return qt.quantize(calib_result).quantized_model

    expected_model = calibrate_and_quantize(model_path, 'input_1')
    # Without signatures, inputs are keyed by tensor name.
    actual_model = calibrate_and_quantize(
        signatureless_model, 'serving_default_input_1'
    )

    actual_interpreter = tfl_interpreter_utils.create_tfl_interpreter(
        actual_model
    )
    self.assertEmpty(actual_interpreter.get_signature_list())
    expected_output = tfl_interpreter_utils.invoke_interpreter_signature(
        tfl_interpreter_utils.create_tfl_interpreter(expected_model),
        {'input_1': samples[0]},
    )
    actual_output = tfl_interpreter_utils.invoke_interpreter_signature(
        actual_interpreter, {'serving_default_input_1': samples[0]}
    )
    self.assertEqual(list(actual_output), ['StatefulPartitionedCall:0'])
    np.testing.assert_array_equal(
        actual_output['StatefulPartitionedCall:0'],
        next(iter(expected_output.values())),
    )

  def test_quantize_signatureless_model_raises_on_missing_qsv(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models/single_fc.tflite'
    )
    qt = quantizer.Quantizer(
        test_utils.read_model_without_signatures(model_path)
    )
    qt.add_static_config(
        regex='.*',
        operation_name=_TFLOpName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    calib_result = qt.calibrate({
        tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [{
            'serving_default_input_1': (
                _RNG.uniform(-1.0, 1.0, size=(1, 8)).astype(np.float32)
            )
        }]
    })
    self.assertIn('StatefulPartitionedCall:0', calib_result)
    calib_result['StatefulPartitionedCall:0'] = {}

    with self.assertRaisesRegex(
        ValueError, 'Missing QSVs .* StatefulPartitionedCall:0'
    ):
      qt.quantize(calib_result)

  def test_validate_signatureless_model_with_random_data(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models/single_fc.tflite'
    )
    qt = quantizer.Quantizer(
        test_utils.read_model_without_signatures(model_path)
    )
    qt.add_static_config(
        regex='.*',
        operation_name=_TFLOpName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
    )
    calib_result = qt.calibrate({
        tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [{
            'serving_default_input_1': (
                _RNG.uniform(-1.0, 1.0, size=(1, 8)).astype(np.float32)
            )
        }]
    })
    qt.quantize(calib_result)

    validation_result = qt.validate()

    self.assertEqual(
        validation_result.available_signature_keys(),
        [tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY],
    )
    signature_result = validation_result.get_signature_comparison_result(
        tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY
    )
    self.assertIn('serving_default_input_1:0', signature_result.input_tensors)
    self.assertIn('StatefulPartitionedCall:0', signature_result.output_tensors)


class HistogramRangeMethodQsvTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models/single_fc.tflite'
    )
    self._calibration_data = {
        tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [
            {'input_1': _RNG.uniform(-1.0, 1.0, size=(1, 8)).astype(np.float32)}
            for _ in range(4)
        ]
    }

  def _create_quantizer(self, range_method: str) -> quantizer.Quantizer:
    qt = quantizer.Quantizer(self._model_path)
    qt.add_static_config(
        regex='.*',
        operation_name=_TFLOpName.ALL_SUPPORTED,
        activation_num_bits=8,
        weight_num_bits=8,
        activation_algorithm_params={'range_method': range_method},
    )
    return qt

  def test_quantize_raises_if_calibration_result_has_no_histograms(self):
    # Calibrating with a min/max recipe collects no histograms.
    calibration_result = self._create_quantizer('min_max').calibrate(
        self._calibration_data
    )
    self.assertFalse(
        any('histogram' in qsv for qsv in calibration_result.values())
    )

    with self.assertRaisesRegex(
        ValueError, 'calibration result has no histograms'
    ):
      self._create_quantizer('histogram_mse').quantize(calibration_result)

  def test_quantize_warns_for_tensors_without_histograms(self):
    qt = self._create_quantizer('histogram_mse')
    calibration_result = qt.calibrate(self._calibration_data)
    hist_tensor_names = [
        name for name, qsv in calibration_result.items() if 'histogram' in qsv
    ]
    self.assertGreater(len(hist_tensor_names), 1)
    # Keep one histogram, as for tensors with an aligned or fixed range.
    for name in hist_tensor_names[1:]:
      del calibration_result[name]['histogram']

    with mock.patch.object(
        naive_min_max_quantize.logging, 'log_first_n', autospec=True
    ) as mock_log:
      qt.quantize(calibration_result)

    self.assertTrue(
        any(
            'No histogram in QSV' in call.args[1]
            for call in mock_log.call_args_list
        )
    )


def _weight_recipe_entry(
    operation: str = 'FULLY_CONNECTED',
    num_bits: int = 8,
    granularity: str = 'CHANNELWISE',
    algorithm_key: str = _AlgorithmName.MIN_MAX_UNIFORM_QUANT,
    regex: str = '.*',
    weight_only: bool = False,
    quantized_dimensions: list[int] | None = None,
    algorithm_params: dict[str, object] | None = None,
) -> dict[str, object]:
  weight_config: dict[str, object] = {
      'num_bits': num_bits,
      'symmetric': True,
      'granularity': granularity,
      'dtype': 'INT',
  }
  if quantized_dimensions is not None:
    weight_config['quantized_dimensions'] = quantized_dimensions
  if algorithm_params is not None:
    weight_config['algorithm_params'] = algorithm_params
  return {
      'regex': regex,
      'operation': operation,
      'algorithm_key': algorithm_key,
      'op_config': {
          'weight_tensor_config': weight_config,
          'compute_precision': 'FLOAT' if weight_only else 'INTEGER',
          'explicit_dequantize': weight_only,
      },
  }


class QuantizerStreamWeightsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp_dir = pathlib.Path(self.create_tempdir().full_path)

  def _model_path(self, filename: str) -> str:
    return str(pathlib.Path(TEST_DATA_PREFIX_PATH) / 'tests/models' / filename)

  def _assert_stream_equals_eager(
      self,
      model_path: str,
      recipe: qtyping.ModelQuantizationRecipe,
      calibration_result: dict[str, qtyping.QSV] | None = None,
      expect_deferred: bool = True,
  ) -> None:
    with open(model_path, 'rb') as f:
      orig_bytes = f.read()

    stream_out = self._tmp_dir / 'stream.tflite'
    stream_qt = quantizer.Quantizer(model_path, recipe)
    with mock.patch.object(
        model_modifier,
        '_quantize_and_pack_single_buffer',
        wraps=model_modifier._quantize_and_pack_single_buffer,
        autospec=True,
    ) as spy_deferred_pack:
      res_stream = stream_qt.quantize(
          calibration_result=calibration_result,
          serialize_to_path=stream_out,
          stream_weights=True,
      )
    if expect_deferred:
      self.assertGreater(spy_deferred_pack.call_count, 0)
    else:
      self.assertEqual(spy_deferred_pack.call_count, 0)

    eager_qt = quantizer.Quantizer(model_path, recipe)
    res_eager = eager_qt.quantize(calibration_result=calibration_result)

    stream_bytes = bytes(res_stream.quantized_model)
    eager_bytes = bytes(res_eager.quantized_model)
    self.assertNotEqual(stream_bytes, orig_bytes)
    self.assertEqual(stream_bytes, eager_bytes)
    self.assertTrue(os.path.exists(str(stream_out)))
    with open(str(stream_out), 'rb') as f:
      self.assertEqual(f.read(), eager_bytes)

  def test_only_explicitly_registered_algorithms_support_weight_streaming(self):
    self.assertTrue(
        algorithm_manager.supports_weight_streaming(
            _AlgorithmName.MIN_MAX_UNIFORM_QUANT
        )
    )
    self.assertTrue(
        algorithm_manager.supports_weight_streaming(_AlgorithmName.OCTAV)
    )
    for eager_only_algo in (
        _AlgorithmName.HADAMARD_ROTATION,
        _AlgorithmName.DECOMPOSED_HADAMARD_ROTATION,
        _AlgorithmName.GPTQ,
        _AlgorithmName.OSCAR,
        _AlgorithmName.MSE,
        _AlgorithmName.DEQUANTIZED_WEIGHT_RECOVERY,
        _AlgorithmName.FLOAT_CASTING,
    ):
      self.assertFalse(
          algorithm_manager.supports_weight_streaming(eager_only_algo),
          f'{eager_only_algo} should not opt in to weight streaming',
      )

  def test_stream_weights_is_off_by_default_even_with_serialize_to_path(self):
    model_path = self._model_path('single_fc.tflite')
    recipe = recipe_utils.resolve_recipe('dynamic_wi8_afp32')
    out_path = self._tmp_dir / 'default.tflite'
    qt = quantizer.Quantizer(model_path, recipe)
    with mock.patch.object(
        qt,
        '_get_quantization_params',
        wraps=qt._get_quantization_params,
        autospec=True,
    ) as spy_get_params:
      qt.quantize(serialize_to_path=out_path)
    spy_get_params.assert_called_once()
    self.assertFalse(spy_get_params.call_args.kwargs['stream_weights'])

  @parameterized.named_parameters(
      dict(
          testcase_name='int8_weight_only_large_model',
          model_name='toy_model_with_kv_cache_multi_signature.tflite',
          recipe_or_name='default_af32w8float',
      ),
      dict(
          testcase_name='int8_drq_conv_fc',
          model_name='conv_fc_mnist.tflite',
          recipe_or_name='dynamic_wi8_afp32',
      ),
      dict(
          testcase_name='int4_drq_large_model',
          model_name='toy_model_with_kv_cache_multi_signature.tflite',
          recipe_or_name='dynamic_wi4_afp32',
      ),
      dict(
          testcase_name='int2_drq_single_fc',
          model_name='single_fc.tflite',
          recipe_or_name=[_weight_recipe_entry(num_bits=2)],
      ),
      dict(
          testcase_name='int4_blockwise_32_min_max',
          model_name='conv_fc_mnist.tflite',
          recipe_or_name=[
              _weight_recipe_entry(num_bits=4, granularity='BLOCKWISE_32')
          ],
      ),
      dict(
          testcase_name='int4_blockwise_32_octav',
          model_name='conv_fc_mnist.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  num_bits=4,
                  granularity='BLOCKWISE_32',
                  algorithm_key=_AlgorithmName.OCTAV,
              )
          ],
      ),
      dict(
          testcase_name='int8_channelwise_octav',
          model_name='conv_fc_mnist.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  operation='*', algorithm_key=_AlgorithmName.OCTAV
              )
          ],
      ),
      dict(
          testcase_name='octav_int2_in_int4_stays_eager',
          model_name='single_fc.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  num_bits=4,
                  algorithm_key=_AlgorithmName.OCTAV,
                  algorithm_params={'int2_in_int4': True},
              )
          ],
          expect_deferred=False,
      ),
      dict(
          testcase_name='embedding_int8_channelwise',
          model_name='embedding_lookup.tflite',
          recipe_or_name=[_weight_recipe_entry(operation='EMBEDDING_LOOKUP')],
      ),
      dict(
          testcase_name='embedding_int4_octav',
          model_name='embedding_lookup.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  operation='EMBEDDING_LOOKUP',
                  num_bits=4,
                  algorithm_key=_AlgorithmName.OCTAV,
              )
          ],
      ),
      dict(
          testcase_name='moe_int8_multiaxis',
          model_name='single_moe_multiaxis.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  operation='CUSTOM_OP', quantized_dimensions=[0, 1]
              )
          ],
      ),
      dict(
          testcase_name='moe_int4_blockwise_32_multiaxis',
          model_name='single_moe_multiaxis.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  operation='CUSTOM_OP',
                  num_bits=4,
                  granularity='BLOCKWISE_32',
                  quantized_dimensions=[0, 1],
              )
          ],
      ),
      dict(
          testcase_name='shared_buffer_same_quant_params',
          model_name='weight_sharing_fcs.tflite',
          recipe_or_name='dynamic_wi8_afp32',
      ),
      dict(
          testcase_name='shared_buffer_and_tensor_same_quant_params',
          model_name=(
              'constant_tensor_and_buffer_only_sharing_weight_fcs.tflite'
          ),
          recipe_or_name='dynamic_wi8_afp32',
      ),
      dict(
          testcase_name='shared_buffer_different_quant_params_duplicate_buffer',
          model_name='weight_sharing_fcs.tflite',
          recipe_or_name=[
              _weight_recipe_entry(num_bits=8),
              _weight_recipe_entry(regex='.*dense_1.*', num_bits=4),
          ],
      ),
      dict(
          testcase_name='shared_tensor_different_quant_params_duplicate_tensor',
          model_name=(
              'constant_tensor_and_buffer_only_sharing_weight_fcs.tflite'
          ),
          recipe_or_name=[
              _weight_recipe_entry(regex='BatchMatMulV3;', num_bits=8),
              _weight_recipe_entry(regex='PartitionedCall:0;', num_bits=4),
          ],
      ),
      dict(
          testcase_name='shared_tensor_same_params_drq_and_weight_only',
          model_name=(
              'constant_tensor_and_buffer_only_sharing_weight_fcs.tflite'
          ),
          recipe_or_name=[
              _weight_recipe_entry(regex='BatchMatMulV3;', num_bits=8),
              _weight_recipe_entry(
                  regex='PartitionedCall:0;', num_bits=8, weight_only=True
              ),
          ],
      ),
      dict(
          testcase_name='hadamard_rotation_mse_grid_unregistered_stays_eager',
          model_name='single_fc.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  num_bits=4,
                  algorithm_key=_AlgorithmName.HADAMARD_ROTATION,
                  algorithm_params={
                      'max_hadamard_size': 4,
                      'scale_refinement': 'mse_grid',
                  },
              )
          ],
          expect_deferred=False,
      ),
      dict(
          testcase_name='mixed_recipe_streaming_octav_and_eager_hadamard',
          model_name='conv_fc_mnist.tflite',
          recipe_or_name=[
              _weight_recipe_entry(
                  operation='CONV_2D',
                  algorithm_key=_AlgorithmName.OCTAV,
                  weight_only=True,
              ),
              _weight_recipe_entry(
                  num_bits=4,
                  algorithm_key=_AlgorithmName.HADAMARD_ROTATION,
                  algorithm_params={'max_hadamard_size': 4},
              ),
          ],
      ),
  )
  def test_stream_weights_parity_recipes(
      self, model_name, recipe_or_name, expect_deferred=True
  ):
    model_path = self._model_path(model_name)
    recipe = (
        recipe_utils.resolve_recipe(recipe_or_name)
        if isinstance(recipe_or_name, str)
        else recipe_or_name
    )
    self._assert_stream_equals_eager(
        model_path, recipe, expect_deferred=expect_deferred
    )

  def test_stream_weights_srq_parity(self):
    model_path = self._model_path('conv_fc_mnist.tflite')
    recipe = recipe_utils.resolve_recipe('default_a8w8')
    calib_data = tfl_interpreter_utils.create_random_normal_input_data(
        model_path, num_samples=2, random_seed=0
    )
    calib_result = quantizer.Quantizer(model_path, recipe).calibrate(calib_data)
    self._assert_stream_equals_eager(
        model_path, recipe, calibration_result=calib_result
    )

  def test_stream_weights_in_place_serialize_to_path_succeeds(self):
    src_path = self._model_path(
        'toy_model_with_kv_cache_multi_signature.tflite'
    )
    in_place_path = self._tmp_dir / 'in_place.tflite'
    with open(src_path, 'rb') as f_src:
      with open(str(in_place_path), 'wb') as f_dst:
        f_dst.write(f_src.read())

    recipe = recipe_utils.resolve_recipe('default_af32w8float')
    expected = bytes(
        quantizer.Quantizer(src_path, recipe).quantize().quantized_model
    )
    res = quantizer.Quantizer(in_place_path, recipe).quantize(
        serialize_to_path=in_place_path, stream_weights=True
    )
    self.assertEqual(bytes(res.quantized_model), expected)
    with open(str(in_place_path), 'rb') as f:
      self.assertEqual(f.read(), expected)


if __name__ == '__main__':
  absltest.main()
