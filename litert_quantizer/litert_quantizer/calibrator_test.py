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

"""Tests for calibrator."""

from collections.abc import Generator, Mapping
import json
import pathlib
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import os
import io
from litert_quantizer import calibrator
from litert_quantizer import qtyping
from litert_quantizer import quantizer
from litert_quantizer import recipe
from litert_quantizer import recipe_manager
from litert_quantizer.utils import histogram_range_utils
from litert_quantizer.utils import histogram_utils
from litert_quantizer.utils import qsv_utils
from litert_quantizer.utils import test_utils
from litert_quantizer.utils import tfl_flatbuffer_utils
from litert_quantizer.utils import tfl_interpreter_utils
from ai_edge_litert import _pywrap_tfl_calibration  # pylint: disable=g-direct-tensorflow-import

_ComputePrecision = qtyping.ComputePrecision
_AlgorithmName = recipe_manager.AlgorithmName
_CalibrationMode = calibrator.CalibrationMode

TEST_DATA_PREFIX_PATH = test_utils.get_path_to_datafile("")
_TENSOR_QUANT_CONFIG = qtyping.TensorQuantizationConfig

TEST_MIN_VAL, TEST_MAX_VAL = -1, 1

_RNG = np.random.default_rng(66)
_HAS_HISTOGRAM_SUPPORT = hasattr(_pywrap_tfl_calibration, "TensorHistogram")
_DELEGATED_RMS_NORM_MODEL_PATH = str(
    pathlib.Path(TEST_DATA_PREFIX_PATH)
    / "tests/models/delegated_rms_norm_composite.tflite"
)
_DELEGATED_RMS_NORM_OMITTED_INPUT_MODEL_PATH = str(
    pathlib.Path(TEST_DATA_PREFIX_PATH)
    / "tests/models/delegated_rms_norm_composite_omitted_input.tflite"
)


def _delegated_rms_norm_calib_data() -> dict[str, Any]:
  input_data = np.linspace(-2.0, 4.0, 32 * 32, dtype=np.float32).reshape(32, 32)
  return {tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [{"arg0": input_data}]}


def _representative_dataset_gen(size=(1, 8), num_samples=10):
  for _ in range(num_samples):
    vals = np.random.rand(*size).astype(np.float32)
    vals[0][0], vals[0][1] = (
        TEST_MIN_VAL,
        TEST_MAX_VAL,
    )  # fix min/max for testing
    yield {"input_1": vals}


def _get_calibration_data(
    dataset_gen: Generator[dict[str, Any], Any, None],
) -> dict[str, Any]:
  calibration_samples = [sample for sample in dataset_gen]
  calibration_data = {
      tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: calibration_samples,
  }
  return calibration_data


def _add_default_int8xint8_integer_recipe(recipe_manager_object):
  recipe_manager_object.add_quantization_config(
      regex=".*",
      operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
      algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
      op_config=qtyping.OpQuantizationConfig(
          activation_tensor_config=_TENSOR_QUANT_CONFIG(
              num_bits=8, symmetric=False
          ),
          weight_tensor_config=_TENSOR_QUANT_CONFIG(num_bits=8, symmetric=True),
          compute_precision=_ComputePrecision.INTEGER,
      ),
  )


class CalibratorTestBase(absltest.TestCase):

  mode: _CalibrationMode | None = None
  _recipe_manager: recipe_manager.RecipeManager
  _representative_dataset: dict[str, Any]

  def setUp(self):
    super().setUp()
    if self.mode is None:
      self.skipTest("Base class should not run directly.")
    np.random.seed(0)
    self._recipe_manager = recipe_manager.RecipeManager()
    dataset_gen = _representative_dataset_gen()
    self._representative_dataset = _get_calibration_data(dataset_gen)

  def _single_fc_model_init(self) -> None:
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    self._calibrator = calibrator.Calibrator(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )

  def test_calibrator_state_manipulation(self):
    self._single_fc_model_init()
    # load/get qsvs
    sample_qsv = {"serving_default_input_1:0": {"min": -10, "max": 8}}
    self._calibrator.load_model_qsvs(sample_qsv)  # pyrefly: ignore[bad-argument-type]
    model_tensor_qsvs = self._calibrator.get_model_qsvs()
    self.assertLen(model_tensor_qsvs, 1)
    self.assertIn("serving_default_input_1:0", model_tensor_qsvs)  # input
    input_qsv = model_tensor_qsvs["serving_default_input_1:0"]
    self.assertEqual(input_qsv["min"], -10)
    self.assertEqual(input_qsv["max"], 8)

    # reset qsvs
    self._calibrator.reset_model_qsvs()
    model_tensor_qsvs = self._calibrator.get_model_qsvs()
    self.assertEmpty(model_tensor_qsvs)

  def test_calibrate_single_fc_success(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager
    )
    model_tensor_qsvs = self._calibrator.get_model_qsvs()

    self.assertLen(model_tensor_qsvs, 2)
    self.assertIn("serving_default_input_1:0", model_tensor_qsvs)  # input
    input_qsv = model_tensor_qsvs["serving_default_input_1:0"]
    self.assertSequenceAlmostEqual(
        input_qsv["min"].flatten(), [TEST_MIN_VAL], delta=1e-5
    )
    self.assertSequenceAlmostEqual(
        input_qsv["max"].flatten(), [TEST_MAX_VAL], delta=1e-5
    )
    self.assertIn("StatefulPartitionedCall:0", model_tensor_qsvs)  # output
    output_qsv = model_tensor_qsvs["StatefulPartitionedCall:0"]
    # Relu, only check the min
    self.assertSequenceAlmostEqual(output_qsv["min"].flatten(), [0])

  def test_calibration_cache_is_empty_when_off(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    self.assertEmpty(self._calibrator.get_cached_output())
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager, cache_output=False
    )
    self.assertEmpty(self._calibrator.get_cached_output())

  def test_calibration_cache_when_on(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    self.assertEmpty(self._calibrator.get_cached_output())
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager, cache_output=True
    )
    self.assertLen(self._calibrator.get_cached_output(), 10)

  def test_calibration_cache_is_empty_after_reset(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager, cache_output=True
    )
    self._calibrator.clear_cached_output()
    self.assertEmpty(self._calibrator.get_cached_output())

  def test_calibrate_unsupported_ops_success(self):
    # Many ops in the following model are not supported currently.
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/branching_conv_fc.tflite"
    )
    test_calibrator = calibrator.Calibrator(test_model_path, mode=self.mode)  # pyrefly: ignore[bad-argument-type]
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    dataset_gen = _representative_dataset_gen(size=(3, 4, 4, 1))
    test_calibrator.calibrate(
        _get_calibration_data(dataset_gen),
        self._recipe_manager,
        cache_output=True,
    )
    self.assertLen(test_calibrator.get_cached_output(), 10)

  def test_calibrate_reshape_with_empty_shape_success(self):
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/reshape_with_empty_shape.tflite"
    )
    test_calibrator = calibrator.Calibrator(test_model_path, mode=self.mode)  # pyrefly: ignore[bad-argument-type]
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    calib_data = tfl_interpreter_utils.create_random_normal_input_data(
        test_model_path, num_samples=4
    )
    test_calibrator.calibrate(calib_data, self._recipe_manager)
    self.assertNotEmpty(test_calibrator.get_model_qsvs())

  def test_save_and_load_calibration_result(self):
    self._single_fc_model_init()
    # Setup some QSV
    sample_qsv = {
        "serving_default_input_1:0": {
            "min": np.array([-10.0]),
            "max": np.array([8.0]),
        }
    }
    self._calibrator.load_model_qsvs(sample_qsv)  # pyrefly: ignore[bad-argument-type]

    # Save
    temp_file = self.create_tempfile().full_path
    self._calibrator.save_calibration_result(temp_file)

    # Reset
    self._calibrator.reset_model_qsvs()
    self.assertEmpty(self._calibrator.get_model_qsvs())

    # Load
    self._calibrator.load_model_qsvs(temp_file)

    # Verify
    model_tensor_qsvs = self._calibrator.get_model_qsvs()
    self.assertLen(model_tensor_qsvs, 1)
    self.assertIn("serving_default_input_1:0", model_tensor_qsvs)
    input_qsv = model_tensor_qsvs["serving_default_input_1:0"]
    self.assertSequenceAlmostEqual(input_qsv["min"], [-10.0])
    self.assertSequenceAlmostEqual(input_qsv["max"], [8.0])

  def test_calibrate_updates_num_samples_calibrated(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    # The representative dataset has 10 samples.
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager
    )
    # Check if internal counter is updated.
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 10)

  def test_save_and_load_calibration_result_with_metadata(self):
    self._single_fc_model_init()
    # Setup some QSV
    sample_qsv = {
        "serving_default_input_1:0": {
            "min": np.array([-10.0]),
            "max": np.array([8.0]),
        }
    }
    self._calibrator.load_model_qsvs(sample_qsv)  # pyrefly: ignore[bad-argument-type]
    self._calibrator._metadata["num_samples_calibrated"] = 123

    # Save
    temp_file = self.create_tempfile().full_path
    self._calibrator.save_calibration_result(temp_file)

    # Reset
    self._calibrator.reset_model_qsvs()
    self.assertEmpty(self._calibrator.get_model_qsvs())
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 0)

    # Load
    self._calibrator.load_model_qsvs(temp_file)

    # Verify
    model_tensor_qsvs = self._calibrator.get_model_qsvs()
    self.assertLen(model_tensor_qsvs, 1)
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 123)

  def test_load_legacy_calibration_result(self):
    self._single_fc_model_init()
    # Create a legacy format file (just the dict)
    legacy_data = {
        "serving_default_input_1:0": {
            "min": [-10.0],
            "max": [8.0],
        }
    }
    temp_file = self.create_tempfile().full_path
    with open(temp_file, "w") as f:
      json.dump(legacy_data, f)

    self._calibrator.load_model_qsvs(temp_file)

    model_tensor_qsvs = self._calibrator.get_model_qsvs()
    self.assertLen(model_tensor_qsvs, 1)
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 0)

  def test_preserve_metadata_on_save(self):
    self._single_fc_model_init()
    # Create a file with custom metadata
    initial_data = {
        "model_qsvs": {
            "serving_default_input_1:0": {
                "min": [-10.0],
                "max": [8.0],
            }
        },
        "metadata": {
            "num_samples_calibrated": 10,
            "custom_field": "custom_value",
        },
    }
    temp_file = self.create_tempfile().full_path
    with open(temp_file, "w") as f:
      json.dump(initial_data, f)

    # Load
    self._calibrator.load_model_qsvs(temp_file)
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 10)

    # Perform more calibration (update num samples)
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager
    )
    # 10 initial + 10 new samples = 20
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 20)

    # Save
    self._calibrator.save_calibration_result(temp_file)

    # Reload and verify
    with open(temp_file, "r") as f:
      saved_data = json.load(f)

    self.assertEqual(saved_data["metadata"]["num_samples_calibrated"], 20)
    self.assertEqual(saved_data["metadata"]["custom_field"], "custom_value")

  def test_save_with_extra_metadata(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    self._calibrator.calibrate(
        self._representative_dataset, self._recipe_manager
    )
    temp_file = self.create_tempfile().full_path
    extra_metadata = {"model_name": "test_model", "version": "1.0"}
    self._calibrator.save_calibration_result(
        temp_file, extra_metadata=extra_metadata
    )

    with open(temp_file, "r") as f:
      saved_data = json.load(f)

    self.assertEqual(saved_data["metadata"]["num_samples_calibrated"], 10)
    self.assertEqual(saved_data["metadata"]["model_name"], "test_model")
    self.assertEqual(saved_data["metadata"]["version"], "1.0")

  def test_reset_model_qsvs_resets_counter(self):
    self._single_fc_model_init()
    self._calibrator._metadata["num_samples_calibrated"] = 100
    self._calibrator.reset_model_qsvs()
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 0)

  def test_calibrate_with_generator_dataset_succeeds(self):
    self._single_fc_model_init()
    _add_default_int8xint8_integer_recipe(self._recipe_manager)
    gen_dataset = {
        tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: (
            _representative_dataset_gen(num_samples=5)
        ),
    }
    self._calibrator.calibrate(gen_dataset, self._recipe_manager)
    self.assertEqual(self._calibrator._metadata["num_samples_calibrated"], 5)
    self.assertNotEmpty(self._calibrator.get_model_qsvs())


class CalibratorPreserveAllTensorsTest(CalibratorTestBase):
  mode = _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS


class CalibratorProfilerBasedTest(CalibratorTestBase):
  mode = _CalibrationMode.CALIBRATION_PROFILER_BASED


class CalibratorAlreadyQuantizedModelTest(parameterized.TestCase):

  @parameterized.parameters(
      (_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,),
      (_CalibrationMode.CALIBRATION_PROFILER_BASED,),
  )
  def test_check_is_float_model_succeeds_when_model_is_float(self, mode):
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/conv_fc_mnist.tflite"
    )
    _ = calibrator.Calibrator(test_model_path, mode=mode)

  @parameterized.parameters(
      (_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,),
      (_CalibrationMode.CALIBRATION_PROFILER_BASED,),
  )
  def test_check_is_quantized_model_succeeds_when_model_is_quantized(
      self, mode
  ):
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/mnist_quantized.tflite"
    )
    _ = calibrator.Calibrator(test_model_path, mode=mode)


class CalibratorToyGemma2Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    np.random.seed(0)

    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/toy_model_with_kv_cache_multi_signature.tflite"
    )

    self._toy_gemma2_calibration_dataset = {
        "signature_1": [{
            "cache_0": _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            "cache_1": _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            "positions": (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
            "tokens": (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
        }],
        "signature_2": [{
            "cache_0": _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            "cache_1": _RNG.random(size=(1, 100, 4, 4), dtype=np.float32),
            "positions": (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
            "tokens": (
                _RNG.integers(low=0, high=10, size=(1, 100)).astype(np.int32)
            ),
        }],
    }

  @parameterized.named_parameters(
      dict(
          testcase_name="preserve_all_tensors",
          mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
          expected_length=202,
      ),
      dict(
          testcase_name="profiler_based",
          mode=_CalibrationMode.CALIBRATION_PROFILER_BASED,
          expected_length=200,  # 2 fewer than preserve_all_tensors because
          # constant and bool tensors are skipped in profiler based mode.
      ),
  )
  def test_toy_gemma2_calibration_success(self, mode, expected_length):
    calib = calibrator.Calibrator(self._test_model_path, mode=mode)
    recipe_mngr = recipe_manager.RecipeManager()
    _add_default_int8xint8_integer_recipe(recipe_mngr)
    calib.calibrate(
        self._toy_gemma2_calibration_dataset,
        model_recipe_manager=recipe_mngr,
    )
    self.assertLen(calib.get_model_qsvs(), expected_length)


class CalibrationInterpreterTestBase(absltest.TestCase):

  mode: _CalibrationMode | None = None
  _test_model_path: str

  def setUp(self):
    super().setUp()
    if self.mode is None:
      self.skipTest("Base class")
    np.random.seed(0)
    self._test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )

  def test_initialization(self):
    interpreter = calibrator.CalibrationInterpreter(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )
    self.assertIsInstance(interpreter, calibrator.CalibrationInterpreter)

  def test_calibration_mode(self):
    interpreter = calibrator.CalibrationInterpreter(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )
    runner = interpreter.get_signature_runner()

    # Run inference which triggers calibration
    input_data = np.random.rand(1, 8).astype(np.float32)
    output = runner(input_1=input_data)

    # Check results
    qsvs = interpreter.get_calibration_results()
    self.assertNotEmpty(qsvs)

    # Verify input tensor qsv
    self.assertIn("serving_default_input_1:0", qsvs)
    self.assertIsNotNone(output)

  def test_save_calibration_result(self):
    interpreter = calibrator.CalibrationInterpreter(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )
    runner = interpreter.get_signature_runner()
    input_data = np.random.rand(1, 8).astype(np.float32)
    runner(input_1=input_data)

    temp_file = self.create_tempfile().full_path
    interpreter.save_calibration_result(temp_file)

    # Verify file exists and has content
    with open(temp_file, "r") as f:
      content = f.read()
      self.assertNotEmpty(content)

  def test_get_signature_list(self):
    interpreter = calibrator.CalibrationInterpreter(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )
    signatures = interpreter.get_signature_list()
    self.assertNotEmpty(signatures)
    self.assertIn("serving_default", signatures)

  def test_runner_details(self):
    interpreter = calibrator.CalibrationInterpreter(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )
    runner = interpreter.get_signature_runner()
    input_details = runner.get_input_details()
    output_details = runner.get_output_details()

    self.assertNotEmpty(input_details)
    self.assertNotEmpty(output_details)
    self.assertIn("input_1", input_details)

  def test_output_match_original_interpreter(self):
    # Run calibration interpreter
    interpreter = calibrator.CalibrationInterpreter(
        self._test_model_path,
        mode=self.mode,  # pyrefly: ignore[bad-argument-type]
    )
    calib_runner = interpreter.get_signature_runner()
    input_data = np.random.rand(1, 8).astype(np.float32)
    calib_output = calib_runner(input_1=input_data)

    # Run original interpreter
    original_interpreter = tfl_interpreter_utils.create_tfl_interpreter(
        self._test_model_path
    )
    original_runner = original_interpreter.get_signature_runner()
    original_output = original_runner(input_1=input_data)

    # Compare
    self.assertEqual(calib_output.keys(), original_output.keys())
    for key in calib_output:
      np.testing.assert_allclose(
          calib_output[key], original_output[key], rtol=1e-5, atol=1e-5
      )


class CalibrationInterpreterPreserveAllTensorsTest(
    CalibrationInterpreterTestBase
):
  mode = _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS


class CalibrationInterpreterProfilerBasedTest(CalibrationInterpreterTestBase):
  mode = _CalibrationMode.CALIBRATION_PROFILER_BASED


class CalibrationModesComparisonTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    np.random.seed(0)
    self._recipe_manager: recipe_manager.RecipeManager = (
        recipe_manager.RecipeManager()
    )
    _add_default_int8xint8_integer_recipe(self._recipe_manager)

  def _get_random_input_data(
      self, model_path: str
  ) -> dict[str, list[dict[str, np.ndarray]]]:
    with open(model_path, "rb") as f:
      tflite_model = f.read()
    return tfl_interpreter_utils.create_random_normal_input_data(
        tflite_model, num_samples=1, random_seed=0
    )

  def _compare_qsvs(
      self,
      qsvs_preserve: Mapping[str, qtyping.QSV],
      qsvs_profiler: Mapping[str, qtyping.QSV],
  ) -> None:
    """Compares Quantization Statistics Values (QSVs) from two calibration modes.

    This function compares the min/max values in the QSV dictionaries generated
    by CALIBRATION_PRESERVE_ALL_TENSORS and CALIBRATION_PROFILER_BASED modes.
    It checks for non-empty results and asserts that the keys of the QSV
    dictionaries match exactly, flattening the min/max arrays for robust
    comparison.

    Args:
      qsvs_preserve: QSV dictionary from CALIBRATION_PRESERVE_ALL_TENSORS mode.
      qsvs_profiler: QSV dictionary from CALIBRATION_PROFILER_BASED mode.
    """
    self.assertNotEmpty(qsvs_preserve)
    self.assertNotEmpty(qsvs_profiler)
    self.assertCountEqual(qsvs_preserve, qsvs_profiler)
    for tensor_name in qsvs_preserve.keys():
      stats_preserve = qsvs_preserve[tensor_name]
      stats_profiler = qsvs_profiler[tensor_name]
      # Both calibrators produce scalar min/max values, but may store them with
      # different shapes (e.g., (1, 1, 1, 1) vs (1, 1) vs (1,)) depending on
      # operator and rank of the tensor. We flatten them here for robust
      # comparison.
      np.testing.assert_allclose(
          stats_preserve["min"].flatten(),
          stats_profiler["min"].flatten(),
          rtol=1e-5,
          atol=1e-5,
      )
      np.testing.assert_allclose(
          stats_preserve["max"].flatten(),
          stats_profiler["max"].flatten(),
          rtol=1e-5,
          atol=1e-5,
      )

  @parameterized.named_parameters(
      dict(testcase_name="single_fc", model_name="single_fc.tflite"),
      dict(testcase_name="conv_mnist", model_name="conv_fc_mnist.tflite"),
      dict(testcase_name="two_signatures", model_name="two_signatures.tflite"),
      dict(
          testcase_name="delegated_rms_norm",
          model_name="delegated_rms_norm_composite.tflite",
      ),
  )
  def test_modes_results_match_with_calibrator_api(
      self, model_name: str
  ) -> None:
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models" / model_name
    )
    calib_preserve = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS
    )
    calib_profiler = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    input_data_map = self._get_random_input_data(model_path)
    calib_preserve.calibrate(input_data_map, self._recipe_manager)
    calib_profiler.calibrate(input_data_map, self._recipe_manager)

    self._compare_qsvs(
        calib_preserve.get_model_qsvs(), calib_profiler.get_model_qsvs()
    )

  @parameterized.named_parameters(
      dict(testcase_name="single_fc", model_name="single_fc.tflite"),
      dict(testcase_name="conv_mnist", model_name="conv_fc_mnist.tflite"),
      dict(testcase_name="two_signatures", model_name="two_signatures.tflite"),
      dict(
          testcase_name="delegated_rms_norm",
          model_name="delegated_rms_norm_composite.tflite",
      ),
  )
  def test_modes_results_match_with_calibration_interpreter_api(
      self, model_name: str
  ) -> None:
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models" / model_name
    )
    interpreter_preserve = calibrator.CalibrationInterpreter(
        model_path, mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS
    )
    interpreter_profiler = calibrator.CalibrationInterpreter(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    input_data_map = self._get_random_input_data(model_path)
    for sig_key, input_samples in input_data_map.items():
      runner_preserve = interpreter_preserve.get_signature_runner(sig_key)
      runner_profiler = interpreter_profiler.get_signature_runner(sig_key)
      input_data = input_samples[0]
      runner_preserve(**input_data)
      runner_profiler(**input_data)

    self._compare_qsvs(
        interpreter_preserve.get_calibration_results(),
        interpreter_profiler.get_calibration_results(),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="preserve_all_tensors",
          mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      ),
      dict(
          testcase_name="profiler_based",
          mode=_CalibrationMode.CALIBRATION_PROFILER_BASED,
      ),
  )
  def test_calibration_interpreter_collects_histograms_with_recipe(self, mode):
    if (
        mode == _CalibrationMode.CALIBRATION_PROFILER_BASED
        and not _HAS_HISTOGRAM_SUPPORT
    ):
      self.skipTest("Requires _pywrap_tfl_calibration.TensorHistogram")
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    input_data = self._get_random_input_data(model_path)
    sig_key, input_samples = next(iter(input_data.items()))

    def calibrate(**kwargs):
      interpreter = calibrator.CalibrationInterpreter(
          model_path, mode=mode, **kwargs
      )
      interpreter.get_signature_runner(sig_key)(**input_samples[0])
      return interpreter.get_calibration_results()

    default_qsvs = calibrate()
    hist_qsvs = calibrate(
        quantization_recipe=recipe.static_wi8_ai8(
            activation_algorithm_params={"range_method": "histogram_mse"}
        )
    )

    self._compare_qsvs(default_qsvs, hist_qsvs)
    for tensor_name, qsv in hist_qsvs.items():
      self.assertNotIn("histogram", default_qsvs[tensor_name])
      self.assertIn("histogram", qsv)

  @parameterized.named_parameters(
      dict(
          testcase_name="single_fc_mse",
          model_name="single_fc.tflite",
          range_method="histogram_mse",
      ),
      dict(
          testcase_name="conv_mnist_mse",
          model_name="conv_fc_mnist.tflite",
          range_method="histogram_mse",
      ),
      dict(
          testcase_name="two_signatures_percentile",
          model_name="two_signatures.tflite",
          range_method="histogram_percentile",
      ),
      dict(
          testcase_name="delegated_rms_norm_mse",
          model_name="delegated_rms_norm_composite.tflite",
          range_method="histogram_mse",
      ),
  )
  @absltest.skipIf(
      not _HAS_HISTOGRAM_SUPPORT,
      "Requires _pywrap_tfl_calibration.TensorHistogram",
  )
  def test_histogram_modes_results_match_with_calibrator_api(
      self, model_name: str, range_method: str
  ) -> None:
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models" / model_name
    )
    rm = recipe_manager.RecipeManager()
    rm.load_quantization_recipe(
        recipe.static_wi8_ai8(
            activation_algorithm_params={"range_method": range_method}
        )
    )
    calib_preserve = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS
    )
    calib_profiler = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    input_data_map = self._get_random_input_data(model_path)
    calib_preserve.calibrate(input_data_map, rm)
    calib_profiler.calibrate(input_data_map, rm)

    qsvs_preserve = calib_preserve.get_model_qsvs()
    qsvs_profiler = calib_profiler.get_model_qsvs()
    self._compare_qsvs(qsvs_preserve, qsvs_profiler)

    for tensor_name, qsv_preserve in qsvs_preserve.items():
      qsv_profiler = qsvs_profiler[tensor_name]
      self.assertIn("histogram", qsv_preserve)
      self.assertIn("histogram", qsv_profiler)

      hist_preserve = histogram_utils.DynamicHistogram.from_dict(
          qsv_preserve["histogram"]
      )
      hist_profiler = histogram_utils.DynamicHistogram.from_dict(
          qsv_profiler["histogram"]
      )
      self.assertEqual(
          int(np.sum(hist_preserve.counts)),
          int(np.sum(hist_profiler.counts)),
      )
      l1_diff = int(np.sum(np.abs(hist_preserve.counts - hist_profiler.counts)))
      self.assertLessEqual(
          l1_diff,
          max(1, int(0.001 * np.sum(hist_preserve.counts))),
      )

      lo_preserve, hi_preserve = histogram_range_utils.mse_range_from_histogram(
          hist_preserve, num_bits=8, symmetric=False
      )
      lo_profiler, hi_profiler = histogram_range_utils.mse_range_from_histogram(
          hist_profiler, num_bits=8, symmetric=False
      )
      assert hist_preserve.bin_width is not None
      bin_width = float(hist_preserve.bin_width)
      self.assertAlmostEqual(lo_preserve, lo_profiler, delta=bin_width + 1e-5)
      self.assertAlmostEqual(hi_preserve, hi_profiler, delta=bin_width + 1e-5)

  @absltest.skipIf(
      not _HAS_HISTOGRAM_SUPPORT,
      "Requires _pywrap_tfl_calibration.TensorHistogram",
  )
  def test_mixed_recipe_collects_all_histograms(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/conv_fc_mnist.tflite"
    )
    rm = recipe_manager.RecipeManager()
    # CONV_2D uses a min/max activation range; FULLY_CONNECTED uses MSE.
    rm.add_quantization_config(
        regex=".*",
        operation_name=qtyping.TFLOperationName.CONV_2D,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_config=qtyping.OpQuantizationConfig(
            activation_tensor_config=_TENSOR_QUANT_CONFIG(
                num_bits=8, symmetric=False
            ),
            weight_tensor_config=_TENSOR_QUANT_CONFIG(
                num_bits=8, symmetric=True
            ),
            compute_precision=_ComputePrecision.INTEGER,
        ),
    )
    rm.add_quantization_config(
        regex=".*",
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        algorithm_key=_AlgorithmName.MIN_MAX_UNIFORM_QUANT,
        op_config=qtyping.OpQuantizationConfig(
            activation_tensor_config=_TENSOR_QUANT_CONFIG(
                num_bits=8,
                symmetric=False,
                algorithm_params={"range_method": "histogram_mse"},
            ),
            weight_tensor_config=_TENSOR_QUANT_CONFIG(
                num_bits=8, symmetric=True
            ),
            compute_precision=_ComputePrecision.INTEGER,
        ),
    )

    calib_preserve = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS
    )
    calib_profiler = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    input_data_map = self._get_random_input_data(model_path)
    calib_preserve.calibrate(input_data_map, rm)
    calib_profiler.calibrate(input_data_map, rm)

    qsvs_preserve = calib_preserve.get_model_qsvs()
    qsvs_profiler = calib_profiler.get_model_qsvs()

    hist_tensors_preserve = {
        name for name, qsv in qsvs_preserve.items() if "histogram" in qsv
    }
    hist_tensors_profiler = {
        name for name, qsv in qsvs_profiler.items() if "histogram" in qsv
    }
    # Both modes histogram every calibrated activation tensor once any recipe
    # entry uses a histogram range; min/max ranges ignore the histograms.
    self.assertEqual(hist_tensors_preserve, set(qsvs_preserve))
    self.assertEqual(hist_tensors_profiler, set(qsvs_profiler))
    self.assertContainsSubset(hist_tensors_preserve, hist_tensors_profiler)

  @absltest.skipIf(
      not _HAS_HISTOGRAM_SUPPORT,
      "Requires _pywrap_tfl_calibration.TensorHistogram",
  )
  def test_profiler_mode_save_load_and_resume_with_histograms(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    rm = recipe_manager.RecipeManager()
    rm.load_quantization_recipe(
        recipe.static_wi8_ai8(
            activation_algorithm_params={"range_method": "histogram_mse"}
        )
    )
    full_data = tfl_interpreter_utils.create_random_normal_input_data(
        model_path, num_samples=4, random_seed=7
    )
    sig_key = next(iter(full_data))
    part1_data = {sig_key: full_data[sig_key][:2]}
    part2_data = {sig_key: full_data[sig_key][2:]}

    calib_part1 = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    calib_part1.calibrate(part1_data, rm)
    saved_path = str(
        pathlib.Path(self.create_tempdir().full_path) / "part1_qsvs.json"
    )
    calib_part1.save_calibration_result(saved_path)

    calib_resumed = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    calib_resumed.load_model_qsvs(saved_path)
    calib_resumed.calibrate(part2_data, rm)
    resumed_qsvs = calib_resumed.get_model_qsvs()

    calib_single = calibrator.Calibrator(
        model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
    )
    calib_single.calibrate(full_data, rm)
    single_qsvs = calib_single.get_model_qsvs()

    for tensor_name, single_qsv in single_qsvs.items():
      resumed_qsv = resumed_qsvs[tensor_name]
      self.assertIn("histogram", resumed_qsv)
      single_hist = histogram_utils.DynamicHistogram.from_dict(
          single_qsv["histogram"]
      )
      resumed_hist = histogram_utils.DynamicHistogram.from_dict(
          resumed_qsv["histogram"]
      )
      self.assertAlmostEqual(
          int(np.sum(resumed_hist.counts)),
          int(np.sum(single_hist.counts)),
          delta=2,
      )
      self.assertAlmostEqual(
          float(resumed_hist.global_min[0]),
          float(single_hist.global_min[0]),
          places=5,
      )
      self.assertAlmostEqual(
          float(resumed_hist.global_max[0]),
          float(single_hist.global_max[0]),
          places=5,
      )

  @absltest.skipIf(
      not _HAS_HISTOGRAM_SUPPORT,
      "Requires _pywrap_tfl_calibration.TensorHistogram",
  )
  def test_pybind_invoke_with_calibration_collects_histograms(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    interpreter = tfl_interpreter_utils.create_tfl_interpreter(model_path)
    input_detail = interpreter.get_input_details()[0]
    interpreter.set_tensor(
        input_detail["index"], np.array([[-1.0, 0.0, 0.5, 2.0] * 2], np.float32)
    )
    handle = interpreter._native_handle()  # pylint: disable=protected-access

    stats = _pywrap_tfl_calibration.InvokeWithCalibration(handle, 0)
    self.assertIsNone(stats[input_detail["name"]].histogram)

    stats = _pywrap_tfl_calibration.InvokeWithCalibration(
        handle, 0, collect_histogram=True
    )
    input_stats = stats[input_detail["name"]]
    self.assertEqual(input_stats.min, -1.0)
    self.assertEqual(input_stats.max, 2.0)
    self.assertEqual(int(np.sum(input_stats.histogram.counts)), 8)
    self.assertLess(input_stats.histogram.lower_bound, -1.0)
    self.assertGreater(input_stats.histogram.bin_width, 0.0)

  def test_profiler_mode_old_wheel_without_histogram_support(self):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    input_data_map = self._get_random_input_data(model_path)

    def old_invoke_with_calibration(interpreter_handle, subgraph_index):
      # Older ai-edge-litert packages do not accept `collect_histogram`.
      return _pywrap_tfl_calibration.InvokeWithCalibration(
          interpreter_handle, subgraph_index
      )

    with mock.patch.object(
        calibrator,
        "_pywrap_tfl_calibration",
        spec=["InvokeWithCalibration"],
        InvokeWithCalibration=old_invoke_with_calibration,
    ):
      # Histogram recipe should fail with a clear upgrade message.
      hist_rm = recipe_manager.RecipeManager()
      hist_rm.load_quantization_recipe(
          recipe.static_wi8_ai8(
              activation_algorithm_params={"range_method": "histogram_mse"}
          )
      )
      calib_hist = calibrator.Calibrator(
          model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
      )
      with self.assertRaisesRegex(ValueError, "newer ai-edge-litert"):
        calib_hist.calibrate(input_data_map, hist_rm)

      # Min/max recipe still works with the old InvokeWithCalibration.
      calib_minmax = calibrator.Calibrator(
          model_path, mode=_CalibrationMode.CALIBRATION_PROFILER_BASED
      )
      calib_minmax.calibrate(input_data_map, self._recipe_manager)

  @parameterized.named_parameters(
      dict(
          testcase_name="preserve_all_tensors",
          mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      ),
      dict(
          testcase_name="profiler_based",
          mode=_CalibrationMode.CALIBRATION_PROFILER_BASED,
      ),
  )
  def test_signatureless_model_matches_signature_model(self, mode):
    model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    signatureless_model = test_utils.read_model_without_signatures(model_path)
    self.assertEmpty(
        tfl_interpreter_utils.create_tfl_interpreter(
            signatureless_model
        ).get_signature_list()
    )
    input_data = np.random.rand(1, 8).astype(np.float32)

    calib_sig = calibrator.Calibrator(model_path, mode=mode)
    calib_sig.calibrate(
        {
            tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [
                {"input_1": input_data}
            ]
        },
        self._recipe_manager,
    )
    calib_nosig = calibrator.Calibrator(signatureless_model, mode=mode)
    # Without signatures, inputs are keyed by tensor name (":0" optional).
    calib_nosig.calibrate(
        {
            tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY: [
                {"serving_default_input_1": input_data}
            ]
        },
        self._recipe_manager,
        cache_output=True,
    )

    self._compare_qsvs(calib_sig.get_model_qsvs(), calib_nosig.get_model_qsvs())
    cached_output = calib_nosig.get_cached_output()
    self.assertLen(cached_output, 1)
    self.assertEqual(list(cached_output[0]), ["StatefulPartitionedCall:0"])

  @parameterized.product(
      (
          dict(activation_algorithm_params=None, expect_histogram=False),
          dict(
              activation_algorithm_params={"range_method": "histogram_mse"},
              expect_histogram=True,
          ),
      ),
      mode=[
          _CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
          _CalibrationMode.CALIBRATION_PROFILER_BASED,
      ],
  )
  def test_delegated_composite_propagates_boundary_qsvs(
      self,
      activation_algorithm_params: dict[str, Any] | None,
      expect_histogram: bool,
      mode: _CalibrationMode,
  ):
    if (
        expect_histogram
        and mode == _CalibrationMode.CALIBRATION_PROFILER_BASED
        and not _HAS_HISTOGRAM_SUPPORT
    ):
      self.skipTest("Requires _pywrap_tfl_calibration.TensorHistogram")
    calib_data = _delegated_rms_norm_calib_data()
    # Confirm XNNPACK actually delegates `odml.rms_norm`, leaving subgraph 1
    # unallocated so this test exercises the delegated-composite path.
    raw_interpreter = tfl_interpreter_utils.create_tfl_interpreter(
        _DELEGATED_RMS_NORM_MODEL_PATH,
        use_xnnpack=True,
        preserve_all_tensors=True,
    )
    tfl_interpreter_utils.invoke_interpreter_signature(
        raw_interpreter,
        calib_data[tfl_interpreter_utils.DEFAULT_SIGNATURE_KEY][0],
    )
    with self.assertRaisesRegex(ValueError, "Tensor data is null"):
      tfl_interpreter_utils.get_tensor_name_to_content_map(
          raw_interpreter, subgraph_index=1
      )

    # Default static recipe (without marking internal decomposition ops
    # NO_QUANTIZE) must still calibrate boundary tensors cleanly.
    rm = recipe_manager.RecipeManager()
    rm.load_quantization_recipe(
        recipe.static_wi8_ai8(
            activation_algorithm_params=activation_algorithm_params
        )
    )
    calib = calibrator.Calibrator(_DELEGATED_RMS_NORM_MODEL_PATH, mode=mode)
    calib.calibrate(calib_data, rm)
    qsvs = calib.get_model_qsvs()

    # Parent activation input, constant weight input, and output must all be
    # propagated to the decomposition subgraph's boundary tensors, while
    # internal tensors get no QSVs because the decomposition never ran.
    self.assertSequenceAlmostEqual(
        qsvs["decomp_arg0"]["min"].flatten(), [-2.0], delta=1e-5
    )
    self.assertSequenceAlmostEqual(
        qsvs["decomp_arg0"]["max"].flatten(), [4.0], delta=1e-5
    )
    self.assertSequenceAlmostEqual(
        qsvs["decomp_arg1"]["min"].flatten(), [0.5], delta=1e-5
    )
    self.assertSequenceAlmostEqual(
        qsvs["decomp_arg1"]["max"].flatten(), [2.0], delta=1e-5
    )
    np.testing.assert_allclose(
        qsvs["tfl.add"]["min"].flatten(),
        qsvs["output"]["min"].flatten(),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        qsvs["tfl.add"]["max"].flatten(),
        qsvs["output"]["max"].flatten(),
        rtol=1e-5,
        atol=1e-5,
    )
    self.assertNotIn("decomp_intermediate", qsvs)
    for tensor_name in ("decomp_arg0", "decomp_arg1", "tfl.add"):
      self.assertEqual("histogram" in qsvs[tensor_name], expect_histogram)

  @parameterized.named_parameters(
      dict(
          testcase_name="preserve_all_tensors",
          mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      ),
      dict(
          testcase_name="profiler_based",
          mode=_CalibrationMode.CALIBRATION_PROFILER_BASED,
      ),
  )
  def test_delegated_composite_quantizes_boundary_tensors(
      self, mode: _CalibrationMode
  ):
    # Because a delegated composite skips its decomposition, only boundary I/O
    # tensors are calibrated and inner decomposition ops remain NO_QUANTIZE
    # (matching NPU composite recipes).
    qt = quantizer.Quantizer(_DELEGATED_RMS_NORM_MODEL_PATH)
    qt.load_quantization_recipe(recipe.static_wi8_ai8())
    qt.update_quantization_recipe(
        regex=".*",
        operation_name=qtyping.TFLOperationName.ADD,
        algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
    )
    qsvs = qt.calibrate(_delegated_rms_norm_calib_data(), mode=mode)
    quant_result = qt.quantize(qsvs)
    assert quant_result.quantized_model is not None
    q_model = tfl_flatbuffer_utils.read_model(quant_result.quantized_model)
    decomposition_subgraph = q_model.subgraphs[1]
    boundary_indices = list(decomposition_subgraph.inputs) + list(
        decomposition_subgraph.outputs
    )
    self.assertLen(boundary_indices, 3)
    for tensor_idx in boundary_indices:
      tensor = decomposition_subgraph.tensors[tensor_idx]
      self.assertEqual(tensor.type, qtyping.TensorType.INT8)
      self.assertIsNotNone(tensor.quantization)
      self.assertIsNotNone(tensor.quantization.scale)
    decomp_arg0 = decomposition_subgraph.tensors[
        decomposition_subgraph.inputs[0]
    ]
    self.assertEqual(decomp_arg0.name, b"decomp_arg0")
    self.assertSequenceAlmostEqual(
        decomp_arg0.quantization.scale, [0.023529412], delta=1e-6
    )
    self.assertSequenceEqual(decomp_arg0.quantization.zeroPoint, [-43])

  @parameterized.named_parameters(
      dict(
          testcase_name="preserve_all_tensors",
          mode=_CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      ),
      dict(
          testcase_name="profiler_based",
          mode=_CalibrationMode.CALIBRATION_PROFILER_BASED,
      ),
  )
  def test_delegated_composite_omitted_optional_input_skipped_without_stale_reuse(
      self, mode: _CalibrationMode
  ):
    calib = calibrator.Calibrator(
        _DELEGATED_RMS_NORM_OMITTED_INPUT_MODEL_PATH, mode=mode
    )
    # Seed a stale entry in `_tensor_content_map` to verify the visit-scoped
    # `io_contents` dict is used instead of the shared map.
    calib._tensor_content_map["decomp_arg1"] = np.array(
        [99.0], dtype=np.float32
    )
    calib.calibrate(_delegated_rms_norm_calib_data(), self._recipe_manager)

    qsvs = calib.get_model_qsvs()
    self.assertNotIn("decomp_arg1", qsvs)
    self.assertSequenceAlmostEqual(
        qsvs["decomp_arg0"]["min"].flatten(), [-2.0], delta=1e-5
    )
    self.assertSequenceAlmostEqual(
        qsvs["decomp_arg0"]["max"].flatten(), [4.0], delta=1e-5
    )
    self.assertIn("tfl.add", qsvs)

  @parameterized.named_parameters(
      dict(
          testcase_name="empty",
          data=np.array([], dtype=np.float32),
          collect_histogram=True,
          expected_none=True,
      ),
      dict(
          testcase_name="bool_non_numeric",
          data=np.array([True, False], dtype=np.bool_),
          collect_histogram=True,
          expected_none=True,
      ),
      dict(
          testcase_name="int32_skips_histogram",
          data=np.array([-3, 7], dtype=np.int32),
          collect_histogram=True,
          expected_none=False,
      ),
  )
  def test_qsv_from_constant_handles_edge_dtypes(
      self, data: np.ndarray, collect_histogram: bool, expected_none: bool
  ):
    qsv = calibrator._qsv_from_constant(data, collect_histogram)
    if expected_none:
      self.assertIsNone(qsv)
    else:
      assert qsv is not None
      self.assertSequenceAlmostEqual(qsv["min"].flatten(), [-3])
      self.assertSequenceAlmostEqual(qsv["max"].flatten(), [7])
      self.assertNotIn("histogram", qsv)


class CalibrationInterpreterInferenceModeTest(absltest.TestCase):

  def test_inference_mode_raises_error_on_get_calibration_results(self):
    test_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    interpreter = calibrator.CalibrationInterpreter(
        test_model_path, mode=_CalibrationMode.INFERENCE
    )
    runner = interpreter.get_signature_runner()

    input_data = np.random.rand(1, 8).astype(np.float32)
    output = runner(input_1=input_data)

    with self.assertRaisesRegex(
        ValueError, "Calibration results are not available in INFERENCE mode."
    ):
      interpreter.get_calibration_results()
    self.assertIsNotNone(output)


class CalibratorAwqTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._single_fc_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH) / "tests/models/single_fc.tflite"
    )
    self._conv_fc_mnist_model_path = str(
        pathlib.Path(TEST_DATA_PREFIX_PATH)
        / "tests/models/conv_fc_mnist.tflite"
    )

  def _add_awq_fc_config(
      self,
      rm: recipe_manager.RecipeManager,
      algorithm_params: dict[str, Any] | None = None,
  ) -> recipe_manager.RecipeManager:
    weight_cfg = _TENSOR_QUANT_CONFIG(
        num_bits=4,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
        algorithm_params=algorithm_params or {},
    )
    rm.add_quantization_config(
        regex=".*",
        operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
        algorithm_key=_AlgorithmName.AWQ,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=weight_cfg,
            compute_precision=_ComputePrecision.FLOAT,
            explicit_dequantize=True,
        ),
    )
    return rm

  @parameterized.named_parameters(
      dict(
          testcase_name="default_omits_gram",
          algorithm_params=None,
          expect_gram=False,
      ),
      dict(
          testcase_name="fast_mode_true_omits_gram",
          algorithm_params={"fast_mode": True},
          expect_gram=False,
      ),
      dict(
          testcase_name="exact_mode_collects_gram",
          algorithm_params={"fast_mode": False},
          expect_gram=True,
      ),
  )
  def test_awq_forwards_fast_mode_to_calibrate(
      self, algorithm_params: dict[str, Any] | None, expect_gram: bool
  ):
    rm = self._add_awq_fc_config(
        recipe_manager.RecipeManager(), algorithm_params
    )
    calib = calibrator.Calibrator(self._single_fc_model_path)
    calib_data = tfl_interpreter_utils.create_random_normal_input_data(
        self._single_fc_model_path, num_samples=3, random_seed=0
    )
    calib.calibrate(calib_data, rm)
    qsvs = calib.get_model_qsvs()
    input_qsv = qsvs["serving_default_input_1:0"]
    self.assertIn("act_scale", input_qsv)
    self.assertEqual(int(input_qsv["awq_num_samples"]), 3)
    if expect_gram:
      self.assertIn("gram", input_qsv)
    else:
      self.assertNotIn("gram", input_qsv)

  def test_awq_profiler_based_calibration_raises(self):
    rm = self._add_awq_fc_config(recipe_manager.RecipeManager())
    calib = calibrator.Calibrator(
        self._single_fc_model_path,
        mode=_CalibrationMode.CALIBRATION_PROFILER_BASED,
    )
    with self.assertRaisesRegex(
        ValueError, "CALIBRATION_PRESERVE_ALL_TENSORS"
    ):
      calib.calibrate({}, rm)

  def test_awq_preserves_stats_after_upstream_op_in_hybrid_recipe(self):
    fc_input_names = (
        "sequential/flatten/Reshape",
        "sequential/dense/MatMul;sequential/dense/Relu;sequential/dense/BiasAdd",
    )

    # Upstream ops use MIN_MAX_UNIFORM_QUANT while FULLY_CONNECTED uses AWQ.
    hybrid_rm = recipe_manager.RecipeManager()
    _add_default_int8xint8_integer_recipe(hybrid_rm)
    self._add_awq_fc_config(hybrid_rm, algorithm_params={"fast_mode": False})

    baseline_rm = recipe_manager.RecipeManager()
    _add_default_int8xint8_integer_recipe(baseline_rm)

    awq_only_rm = self._add_awq_fc_config(
        recipe_manager.RecipeManager(), algorithm_params={"fast_mode": False}
    )

    calib_data = tfl_interpreter_utils.create_random_normal_input_data(
        self._conv_fc_mnist_model_path, num_samples=4, random_seed=0
    )
    hybrid_calib = calibrator.Calibrator(self._conv_fc_mnist_model_path)
    hybrid_calib.calibrate(calib_data, hybrid_rm)
    hybrid_qsvs = hybrid_calib.get_model_qsvs()

    baseline_calib = calibrator.Calibrator(self._conv_fc_mnist_model_path)
    baseline_calib.calibrate(calib_data, baseline_rm)
    baseline_qsvs = baseline_calib.get_model_qsvs()

    awq_only_calib = calibrator.Calibrator(self._conv_fc_mnist_model_path)
    awq_only_calib.calibrate(calib_data, awq_only_rm)
    awq_only_qsvs = awq_only_calib.get_model_qsvs()

    for tensor_name in fc_input_names:
      self.assertIn(tensor_name, hybrid_qsvs)
      qsv = hybrid_qsvs[tensor_name]
      self.assertEqual(int(qsv["awq_num_samples"]), 4)
      np.testing.assert_allclose(
          qsv["act_scale"],
          awq_only_qsvs[tensor_name]["act_scale"],
          rtol=1e-6,
          atol=1e-6,
      )
      np.testing.assert_allclose(
          qsv["gram"],
          awq_only_qsvs[tensor_name]["gram"],
          rtol=1e-6,
          atol=1e-6,
      )
      # Upstream min/max moving averages must not be double-updated by AWQ.
      np.testing.assert_allclose(
          qsv["min"], baseline_qsvs[tensor_name]["min"], rtol=1e-6, atol=1e-6
      )
      np.testing.assert_allclose(
          qsv["max"], baseline_qsvs[tensor_name]["max"], rtol=1e-6, atol=1e-6
      )

  def _apply_ops_as_step(self, calib, ops):
    step_tensor_qsvs: dict[str, qtyping.QSV] = {}
    step_update_funcs: dict[str, list[Any]] = {}
    for op_qsvs, update_func in ops:
      calib._merge_op_qsv_into_step(
          op_qsvs, update_func, step_tensor_qsvs, step_update_funcs
      )
    calib._update_qsvs(step_tensor_qsvs, step_update_funcs)

  def test_step_aggregation_branched_mixed_fast_mode_merges_gram(self):
    calib = calibrator.Calibrator(self._single_fc_model_path)
    # Step 1 (n=10): fast_mode=True consumer followed by fast_mode=False.
    self._apply_ops_as_step(
        calib,
        [
            (
                {
                    "t": {
                        "min": np.array([-1.0]),
                        "max": np.array([2.0]),
                        "act_scale": np.array([1.0, 3.0], dtype=np.float32),
                        "awq_num_samples": np.array(10),
                    }
                },
                qsv_utils.awq_and_moving_average_update,
            ),
            (
                {
                    "t": {
                        "min": np.array([-1.0]),
                        "max": np.array([2.0]),
                        "act_scale": np.array([1.0, 3.0], dtype=np.float32),
                        "gram": np.array(
                            [[2.0, 0.0], [0.0, 6.0]], dtype=np.float32
                        ),
                        "awq_num_samples": np.array(10),
                    }
                },
                qsv_utils.awq_and_moving_average_update,
            ),
        ],
    )
    # Step 2 (n=30): same two consumers in the same order.
    self._apply_ops_as_step(
        calib,
        [
            (
                {
                    "t": {
                        "min": np.array([-2.0]),
                        "max": np.array([3.0]),
                        "act_scale": np.array([5.0, 7.0], dtype=np.float32),
                        "awq_num_samples": np.array(30),
                    }
                },
                qsv_utils.awq_and_moving_average_update,
            ),
            (
                {
                    "t": {
                        "min": np.array([-2.0]),
                        "max": np.array([3.0]),
                        "act_scale": np.array([5.0, 7.0], dtype=np.float32),
                        "gram": np.array(
                            [[6.0, 4.0], [4.0, 10.0]], dtype=np.float32
                        ),
                        "awq_num_samples": np.array(30),
                    }
                },
                qsv_utils.awq_and_moving_average_update,
            ),
        ],
    )
    merged = calib.get_model_qsvs()["t"]
    # Weighted avg (10 * step1 + 30 * step2) / 40 for both act_scale and gram.
    np.testing.assert_allclose(merged["act_scale"], [4.0, 6.0])
    np.testing.assert_allclose(merged["gram"], [[5.0, 3.0], [3.0, 9.0]])
    self.assertEqual(int(merged["awq_num_samples"]), 40)

  @parameterized.named_parameters(
      dict(
          testcase_name="exact_then_fast_invalidates_stale_gram",
          step1_has_gram=True,
          step2_gram_modes=("omit",),
      ),
      dict(
          testcase_name="fast_then_branched_exact_invalidates_partial_gram",
          step1_has_gram=False,
          step2_gram_modes=("omit", "present"),
      ),
      dict(
          testcase_name="exact_then_overflow_none_invalidates_prior_gram",
          step1_has_gram=True,
          step2_gram_modes=("none",),
      ),
  )
  def test_step_aggregation_gram_invalidation(
      self, step1_has_gram: bool, step2_gram_modes: tuple[str, ...]
  ):
    calib = calibrator.Calibrator(self._single_fc_model_path)
    step1_qsv: qtyping.QSV = {
        "min": np.array([-1.0]),
        "max": np.array([2.0]),
        "act_scale": np.array([1.0, 3.0], dtype=np.float32),
        "awq_num_samples": np.array(10),
    }
    if step1_has_gram:
      step1_qsv["gram"] = np.array([[2.0, 0.0], [0.0, 6.0]], dtype=np.float32)
    self._apply_ops_as_step(
        calib, [({"t": step1_qsv}, qsv_utils.awq_and_moving_average_update)]
    )

    step2_ops = []
    for gram_mode in step2_gram_modes:
      qsv: qtyping.QSV = {
          "min": np.array([-2.0]),
          "max": np.array([3.0]),
          "act_scale": np.array([5.0, 7.0], dtype=np.float32),
          "awq_num_samples": np.array(30),
      }
      if gram_mode == "present":
        qsv["gram"] = np.array([[6.0, 4.0], [4.0, 10.0]], dtype=np.float32)
      elif gram_mode == "none":
        qsv["gram"] = None
      step2_ops.append(({"t": qsv}, qsv_utils.awq_and_moving_average_update))
    self._apply_ops_as_step(calib, step2_ops)

    merged = calib.get_model_qsvs()["t"]
    np.testing.assert_allclose(merged["act_scale"], [4.0, 6.0])
    self.assertEqual(int(merged["awq_num_samples"]), 40)
    self.assertIn("gram", merged)
    self.assertIsNone(merged["gram"])

  def test_step_aggregation_hybrid_min_max_and_gptq(self):
    calib = calibrator.Calibrator(self._single_fc_model_path)
    self._apply_ops_as_step(
        calib,
        [
            (
                {
                    "gptq_t": {
                        "min": np.array([-1.0]),
                        "max": np.array([2.0]),
                        "num_samples": np.array(1),
                    }
                },
                qsv_utils.moving_average_update,
            ),
            (
                {
                    "gptq_t": {
                        "min": np.array([-1.0]),
                        "max": np.array([2.0]),
                        "hessian": np.array([[2.0, 0.0], [0.0, 4.0]]),
                        "num_samples": 10,
                    }
                },
                qsv_utils.gptq_and_moving_average_update,
            ),
        ],
    )
    self._apply_ops_as_step(
        calib,
        [
            (
                {
                    "gptq_t": {
                        "min": np.array([-2.0]),
                        "max": np.array([3.0]),
                        "num_samples": np.array(1),
                    }
                },
                qsv_utils.moving_average_update,
            ),
            (
                {
                    "gptq_t": {
                        "min": np.array([-2.0]),
                        "max": np.array([3.0]),
                        "hessian": np.array([[6.0, 0.0], [0.0, 8.0]]),
                        "num_samples": 30,
                    }
                },
                qsv_utils.gptq_and_moving_average_update,
            ),
        ],
    )
    merged = calib.get_model_qsvs()["gptq_t"]
    # Weighted avg (10 * step1 + 30 * step2) / 40.
    np.testing.assert_allclose(merged["hessian"], [[5.0, 0.0], [0.0, 7.0]])
    self.assertEqual(merged["num_samples"], 40)
    np.testing.assert_allclose(merged["min"], np.array([-1.05]))
    np.testing.assert_allclose(merged["max"], np.array([2.05]))

  def test_update_qsvs_preserves_inactive_custom_stats_and_drops_bare_samples(
      self,
  ):
    calib = calibrator.Calibrator(self._single_fc_model_path)
    h1 = histogram_utils.DynamicHistogram(max_tensor_bins=16)
    h1.add(np.array([-1.0, 1.0], dtype=np.float32))
    h2 = histogram_utils.DynamicHistogram(max_tensor_bins=16)
    h2.add(np.array([-2.0, 3.0], dtype=np.float32))
    # Load pre-existing QSVs: one with OSCAR/AWQ custom stats + histogram, and
    # one with bare `num_samples` and no custom stats.
    calib.load_model_qsvs({
        "custom_t": {
            "min": np.array([-1.0]),
            "max": np.array([2.0]),
            "mu2": np.array([2.0, 4.0]),
            "num_samples": 10,
            "act_scale": np.array([1.0, 3.0], dtype=np.float32),
            "awq_num_samples": np.array(16),
            "histogram": h1.to_dict(),
        },
        "plain_t": {
            "min": np.array([-1.0]),
            "max": np.array([2.0]),
            "num_samples": np.array(1),
        },
    })
    # Step 2 runs only plain `moving_average_update` on both tensors.
    self._apply_ops_as_step(
        calib,
        [(
            {
                "custom_t": {
                    "min": np.array([-2.0]),
                    "max": np.array([3.0]),
                    "histogram": h2.to_dict(),
                },
                "plain_t": {
                    "min": np.array([-2.0]),
                    "max": np.array([3.0]),
                },
            },
            qsv_utils.moving_average_update,
        )],
    )
    custom_qsv = calib.get_model_qsvs()["custom_t"]
    np.testing.assert_allclose(custom_qsv["min"], np.array([-1.05]))
    np.testing.assert_allclose(custom_qsv["max"], np.array([2.05]))
    np.testing.assert_allclose(custom_qsv["mu2"], [2.0, 4.0])
    self.assertEqual(custom_qsv["num_samples"], 10)
    np.testing.assert_allclose(custom_qsv["act_scale"], [1.0, 3.0])
    self.assertEqual(int(custom_qsv["awq_num_samples"]), 16)
    merged_hist = histogram_utils.DynamicHistogram.from_dict(
        custom_qsv["histogram"]
    )
    self.assertEqual(np.sum(merged_hist.counts), 4)

    plain_qsv = calib.get_model_qsvs()["plain_t"]
    self.assertNotIn("num_samples", plain_qsv)

  @parameterized.named_parameters(
      dict(testcase_name="oscar_then_awq", awq_first=False),
      dict(testcase_name="awq_then_oscar", awq_first=True),
  )
  def test_step_aggregation_rank3_oscar_and_awq_do_not_collide_num_samples(
      self, awq_first: bool
  ):
    # Simulates a rank-3 (B=1, T=16, C=2) activation shared between OSCAR
    # (`num_samples=1`) and AWQ (`awq_num_samples=16`) over 2 equal-sized steps.
    calib = calibrator.Calibrator(self._single_fc_model_path)
    for mu2_val, act_scale_val in (
        ([2.0, 4.0], [1.0, 3.0]),
        ([6.0, 8.0], [5.0, 7.0]),
    ):
      oscar_op = (
          {
              "t": {
                  "min": np.array([-1.0]),
                  "max": np.array([1.0]),
                  "mu2": np.array(mu2_val, dtype=np.float64),
                  "num_samples": np.array(1),
              }
          },
          qsv_utils.oscar_and_moving_average_update,
      )
      awq_op = (
          {
              "t": {
                  "min": np.array([-1.0]),
                  "max": np.array([1.0]),
                  "act_scale": np.array(act_scale_val, dtype=np.float32),
                  "awq_num_samples": np.array(16),
              }
          },
          qsv_utils.awq_and_moving_average_update,
      )
      ops = [awq_op, oscar_op] if awq_first else [oscar_op, awq_op]
      self._apply_ops_as_step(calib, ops)

    merged = calib.get_model_qsvs()["t"]
    # Both algorithms must average 50/50 across the two equal-sized steps.
    np.testing.assert_allclose(merged["mu2"], [4.0, 6.0])
    self.assertEqual(int(merged["num_samples"]), 2)
    np.testing.assert_allclose(merged["act_scale"], [3.0, 5.0])
    self.assertEqual(int(merged["awq_num_samples"]), 32)

  def test_custom_qsv_update_func_with_derived_keys_called_once_per_step(self):
    def _accumulate_streaming_qsv(qsv: qtyping.QSV, new_qsv: qtyping.QSV):
      count = int(qsv.get("sample_count", 1)) + 1
      sum_min = qsv.get("sum_min", qsv["min"]) + new_qsv["min"]
      return {
          "min": sum_min / count,
          "max": np.maximum(qsv["max"], new_qsv["max"]),
          "sum_min": sum_min,
          "sample_count": count,
      }

    hybrid_rm = recipe_manager.RecipeManager()
    _add_default_int8xint8_integer_recipe(hybrid_rm)
    self._add_awq_fc_config(hybrid_rm, algorithm_params={"fast_mode": False})

    calib_data = tfl_interpreter_utils.create_random_normal_input_data(
        self._conv_fc_mnist_model_path, num_samples=3, random_seed=0
    )
    calib = calibrator.Calibrator(
        self._conv_fc_mnist_model_path,
        qsv_update_func=_accumulate_streaming_qsv,
    )
    calib.calibrate(calib_data, hybrid_rm)
    qsvs = calib.get_model_qsvs()
    # Shared FC input tensor touched by both upstream MIN_MAX and downstream AWQ
    # must be updated exactly once per calibration step (3 steps total).
    self.assertEqual(qsvs["sequential/flatten/Reshape"]["sample_count"], 3)


if __name__ == "__main__":
  absltest.main()
