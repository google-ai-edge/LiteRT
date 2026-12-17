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

"""Quantization Calibration."""

from collections.abc import Iterable, Mapping, Sequence, Sized
import copy
import enum
import json
from typing import Any, Callable, cast

import numpy as np
from typing_extensions import override

import os
import io
from litert_quantizer import algorithm_manager
from litert_quantizer import default_policy as policy
from litert_quantizer import qtyping
from litert_quantizer import recipe
from litert_quantizer import recipe_manager
from litert_quantizer.algorithms.uniform_quantize import common_quantize
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize
from litert_quantizer.utils import calibration_utils
from litert_quantizer.utils import histogram_utils
from litert_quantizer.utils import progress_utils
from litert_quantizer.utils import qsv_utils
from litert_quantizer.utils import tfl_flatbuffer_utils
from litert_quantizer.utils import tfl_interpreter_utils
from ai_edge_litert import _pywrap_tfl_calibration  # pylint: disable=g-direct-tensorflow-import
from ai_edge_litert import interpreter as tfl  # pylint: disable=g-direct-tensorflow-import


class CalibrationMode(enum.Enum):
  """Calibration modes for the Calibrator.

  Attributes:
    INFERENCE: Inference only mode. No calibration is performed.
    CALIBRATION_PRESERVE_ALL_TENSORS: (Default) Calibration with XNNPACK enabled
      that preserves all intermediate tensors, allowing Python to inspect their
      values.
    CALIBRATION: Keeping this for backward compatibility. Please use
      CALIBRATION_PRESERVE_ALL_TENSORS instead of this.
    CALIBRATION_PROFILER_BASED: Use TFLite's internal C++ profiler-based
      calibration. It is faster than CALIBRATION_PRESERVE_ALL_TENSORS but offers
      less flexibility in terms of what statistics can be collected.
  """
  INFERENCE = 1
  CALIBRATION_PRESERVE_ALL_TENSORS = 2
  CALIBRATION = 2
  CALIBRATION_PROFILER_BASED = 3


_SignatureInput = dict[str, Any]  # input_argument_name -> tensor_value.
_SignatureOutput = dict[
    str, np.ndarray
]  # output_argument_name -> tensor_value.
_BASE_QSV_KEYS = frozenset({"min", "max", "histogram", "num_samples"})
_QSVUpdateFunc = Callable[[qtyping.QSV, qtyping.QSV], qtyping.QSV]
_MISSING_FUNC = cast(_QSVUpdateFunc, object())
# Substring of the TFLite interpreter ValueError raised when reading a tensor
# from a subgraph that was never allocated or executed (e.g. a delegated
# composite's skipped decomposition subgraph).
_UNALLOCATED_TENSOR_ERROR = "Tensor data is null"


class CalibrationInterpreter:
  """A TFL interpreter-like interface for model calibration.

  This is a wrapper around Calibrator that replaces the TFL Interpreter to
  enable calibration. If mode is CALIBRATION, it runs calibration, otherwise it
  acts as a regular TFL interpreter for inference. When in CALIBRATION mode,
  each invocation of a signature runner will update the calibration statistics
  in self._calibrator. Calibrator is needed in both modes because it contains
  tfl interpreter instance to run the model.
  """

  def __init__(
      self,
      model_path: str,
      mode: CalibrationMode = CalibrationMode.INFERENCE,
      qsv_update_func: Callable[
          [qtyping.QSV, qtyping.QSV],
          qtyping.QSV,
      ] = _MISSING_FUNC,
      quantization_recipe: qtyping.ModelQuantizationRecipe | None = None,
  ):
    """Initializes the CalibrationInterpreter.

    Args:
      model_path: The path to the TFLite model.
      mode: The mode of the interpreter. If CALIBRATION, the interpreter will
        preserve all tensors for calibration purposes.
      qsv_update_func: The function to update the QSVs across calibration steps.
      quantization_recipe: The quantization recipe used for calibration. If
        None, calibration collects min/max statistics only (no histograms,
        GPTQ, or AWQ statistics). To quantize with a histogram activation
        `range_method` (or GPTQ/AWQ), pass the same recipe you will quantize
        with.
    """
    self._calibrator = Calibrator(
        model_path,
        mode=mode,
        qsv_update_func=qsv_update_func,
    )
    self._mode = mode
    self._quantization_recipe = quantization_recipe

  def get_signature_runner(self, signature_key: str | None = None):
    """Returns the signature runner."""
    return CalibrationSignatureRunner(
        self._calibrator,
        signature_key,
        self._mode,
        quantization_recipe=self._quantization_recipe,
    )

  def get_calibration_results(self):
    """Returns the calibration results."""
    if self._mode == CalibrationMode.INFERENCE:
      raise ValueError(
          "Calibration results are not available in INFERENCE mode."
      )
    return self._calibrator.get_model_qsvs()

  def save_calibration_result(
      self, output_path: str, extra_metadata: Mapping[str, str] | None = None
  ) -> None:
    """Saves the calibration results."""
    if self._mode == CalibrationMode.INFERENCE:
      raise ValueError(
          "Calibration results are not available in INFERENCE mode."
      )
    self._calibrator.save_calibration_result(output_path, extra_metadata)

  def get_signature_list(self) -> list[str]:
    """Returns the signature list."""
    return self._calibrator.get_signature_list()


class CalibrationSignatureRunner:
  """Wrapper around TFL signature runner to enable calibration."""

  def __init__(
      self,
      calibrator_obj: "Calibrator",
      signature_key: str | None = None,
      mode: CalibrationMode = CalibrationMode.INFERENCE,
      quantization_recipe: qtyping.ModelQuantizationRecipe | None = None,
  ):
    """Initializes the CalibrationSignatureRunner.

    Args:
      calibrator_obj: The Calibrator instance.
      signature_key: The key of the signature to run. If None, the default
        signature is used.
      mode: The mode of the runner. If CALIBRATION, invoking the runner will
        update 'calibrator_obj' with new quantization statistics values. If
        INFERENCE, the runner behaves like a standard signature runner.
      quantization_recipe: The quantization recipe to use for calibration. If
        None, calibration collects min/max statistics only (no histograms,
        GPTQ, or AWQ statistics).
    """
    self._calibrator = calibrator_obj
    self._signature_key = signature_key
    self._mode = mode
    if quantization_recipe is None:
      # A recipe without histogram range methods, GPTQ, or AWQ, so only
      # min/max statistics are collected.
      quantization_recipe = recipe.static_wi8_ai8()
    self._recipe_manager = recipe_manager.RecipeManager()
    self._recipe_manager.load_quantization_recipe(quantization_recipe)
    self._signature_runner = (
        self._calibrator._tfl_interpreter.get_signature_runner(
            self._signature_key
        )
    )

  def __call__(self, **kwargs):
    if self._mode == CalibrationMode.INFERENCE:
      return self._signature_runner(**kwargs)
    self._calibrator.calibrate(
        calibration_dataset={self._signature_key: [kwargs]},  # pyrefly: ignore[bad-argument-type, bad-assignment]
        model_recipe_manager=self._recipe_manager,
        cache_output=True,
    )
    outputs = self._calibrator.get_cached_output()
    assert len(outputs) == 1
    self._calibrator.clear_cached_output()
    return outputs[0]

  def get_input_details(self):
    """Returns the input details of the model."""
    return self._signature_runner.get_input_details()

  def get_output_details(self):
    """Returns the output details of the model."""
    return self._signature_runner.get_output_details()


class Calibrator:
  """Base class and factory for TFLite model calibrators.

  This class acts both as a factory for instantiating specific algorithm
  subclasses (via __new__) and as the shared interface for them.

  Notes on Design Architecture:

    1. Calibrator is not an abstract class because it uses the factory pattern
    via __new__ to return instances of its subclasses. Making it abstract would
    cause static type checkers (like pytype) to flag direct instantiations
    as errors. Instead, we raise NotImplementedError in methods that must be
    overridden by subclasses (e.g., _create_interpreter, _calibrate_step).

    2. We prohibit direct instantiation of any subclass of Calibrator to enforce
    the use of the factory pattern implemented in __new__. Meaning no custom
    wrapper classes are allowed to inherit directly from Calibrator.
  """

  def __new__(
      cls,
      float_tflite: str | bytes,
      num_threads: int = 16,
      mode: CalibrationMode = CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      qsv_update_func: Callable[
          [qtyping.QSV, qtyping.QSV],
          qtyping.QSV,
      ] = _MISSING_FUNC,
  ) -> "Calibrator":
    """Creates a new instance of the appropriate calibrator subclass.

    Args:
      float_tflite: The path to the TFLite model or the model content as bytes.
      num_threads: The number of threads to use for the TFLite interpreter.
      mode: The mode of the calibrator. Check the docstring of CalibrationMode
        for more details.
      qsv_update_func: The function to update the QSVs across calibration steps.

    Returns:
      An instance of the appropriate calibrator subclass based on the mode.

    Raises:
      TypeError: If trying to instantiate a subclass of Calibrator directly.
    """
    if cls is not Calibrator:
      raise TypeError(
          f"Direct instantiation of {cls.__name__} is not allowed. "
          "Please use the Calibrator factory class instead."
      )

    del float_tflite, num_threads, qsv_update_func

    if mode == CalibrationMode.INFERENCE:
      return super().__new__(_InferenceOnlyCalibrator)  # pyrefly: ignore[bad-argument-type]
    elif mode == CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS:
      return super().__new__(_PreserveAllTensorsCalibrator)  # pyrefly: ignore[bad-argument-type]
    elif mode == CalibrationMode.CALIBRATION_PROFILER_BASED:
      return super().__new__(_ProfilerBasedCalibrator)  # pyrefly: ignore[bad-argument-type]
    else:
      raise ValueError(f"Unsupported calibration mode: {mode}")

  def __init__(
      self,
      float_tflite: str | bytes,
      num_threads: int = 16,
      mode: CalibrationMode = CalibrationMode.CALIBRATION_PRESERVE_ALL_TENSORS,
      qsv_update_func: Callable[
          [qtyping.QSV, qtyping.QSV],
          qtyping.QSV,
      ] = _MISSING_FUNC,
  ):
    """Initializes the Calibrator. Check details in docstring of __new__."""
    del mode  # Used only in __new__ and passed to __init__ automatically.

    self._flatbuffer_model = tfl_flatbuffer_utils.read_model(float_tflite)
    self._tfl_interpreter = self._create_interpreter(float_tflite, num_threads)
    if qsv_update_func is _MISSING_FUNC:
      self._qsv_update_func = qsv_utils.moving_average_update
      self._is_custom_qsv_update_func = False
    else:
      self._qsv_update_func = qsv_update_func
      self._is_custom_qsv_update_func = True
    # Tensor name to tensor content.
    self._tensor_content_map: dict[str, Any] = {}
    # QSV of all the tensors in the model.
    self._model_qsvs: dict[str, qtyping.QSV] = {}
    # Cached output of the model.
    self._cached_output: list[_SignatureOutput] = []
    # Metadata for the calibration result.
    self._metadata: dict[str, Any] = {"num_samples_calibrated": 0}

  def _create_interpreter(
      self,
      float_tflite: str | bytes,
      num_threads: int,
  ) -> tfl.Interpreter:
    """Creates the TFLite interpreter."""
    raise NotImplementedError(
        "Subclasses must implement _create_interpreter()."
    )

  def _calibrate_step(
      self,
      signature_key: str | None,
      data: _SignatureInput,
      model_recipe_manager: recipe_manager.RecipeManager,
      cache_output: bool,
      pbar: progress_utils.ProgressBar,
  ) -> None:
    """Performs a single calibration step for a data sample.

    Args:
      signature_key: The signature key for the data sample.
      data: The input data for the signature.
      model_recipe_manager: The recipe manager that contains the quantization
        recipes.
      cache_output: Whether to cache the output of the model during calibration.
      pbar: The progress bar to update.
    """
    raise NotImplementedError("Subclasses must implement _calibrate_step().")

  def _validate_recipe(
      self, model_recipe_manager: recipe_manager.RecipeManager
  ) -> None:
    """Validates that the recipe is compatible with this calibrator mode.

    Args:
      model_recipe_manager: The recipe manager to validate.

    Raises:
      ValueError: If the recipe uses an algorithm unsupported by this mode.
    """
    del model_recipe_manager

  def calibrate(
      self,
      calibration_dataset: Mapping[str, Iterable[_SignatureInput]],
      model_recipe_manager: recipe_manager.RecipeManager,
      cache_output: bool = False,
  ) -> None:
    """Calibrates the model.

    Args:
      calibration_dataset: Mapping from signature key to calibration samples.
      model_recipe_manager: The recipe manager that contains the quantization
        recipes.
      cache_output: Whether to cache the output of the model during calibration.

    Raises:
      ValueError: If the recipe is incompatible with this calibrator mode.
    """
    self._validate_recipe(model_recipe_manager)
    total_ops = self._get_total_operations(calibration_dataset)
    with progress_utils.ProgressBar(
        total_steps=total_ops,
        description="Running Calibration:",
        disappear_on_finish=True,
    ) as pbar:
      for signature_key, dataset in calibration_dataset.items():
        for data in dataset:
          self._metadata["num_samples_calibrated"] += 1
          self._calibrate_step(
              signature_key, data, model_recipe_manager, cache_output, pbar
          )
        self._tfl_interpreter.reset_all_variables()

  def get_model_qsvs(self) -> dict[str, qtyping.QSV]:
    """Get the model qsvs.

    Returns:
      A dictionary of tensor name to QSV.
    """
    return self._model_qsvs

  def get_cached_output(self) -> list[_SignatureOutput]:
    """Get the cached output of the model."""
    return self._cached_output

  def clear_cached_output(self) -> None:
    """Clear the cached output of the model."""
    self._cached_output = []

  def reset_model_qsvs(self) -> None:
    """Reset the model qsvs."""
    self._model_qsvs = {}
    self._metadata = {"num_samples_calibrated": 0}

  def load_model_qsvs(self, model_qsvs: str | dict[str, qtyping.QSV]) -> None:
    """Load the model qsvs.

    Args:
      model_qsvs: A dictionary of tensor name to QSV or a path to a JSON file
        that contains the model qsvs (i.e., from save_calibration_result).
    """

    if isinstance(model_qsvs, str):
      self._model_qsvs, self._metadata = (
          calibration_utils.load_calibration_results(model_qsvs)
      )
      self._metadata["num_samples_calibrated"] = self._metadata.get(
          "num_samples_calibrated", 0
      )
    else:
      self._model_qsvs = copy.deepcopy(model_qsvs)

  def save_calibration_result(
      self, file_path: str, extra_metadata: Mapping[str, str] | None = None
  ) -> None:
    """Saves the calibration result to a json file.

    Args:
      file_path: Path to save the calibration result.
      extra_metadata: Extra metadata to save.
    """
    with open(file_path, "w") as f:
      json.dump(
          {
              "model_qsvs": self._model_qsvs,
              "metadata": {**self._metadata, **(extra_metadata or {})},
          },
          f,
          cls=calibration_utils.NumpyEncoder,
      )

  def get_signature_list(self) -> list[str]:
    """Get the signature list of the model."""
    return self._tfl_interpreter.get_signature_list()

  def _merge_op_qsv_into_step(
      self,
      op_qsvs: Mapping[str, qtyping.QSV],
      qsv_update_func: _QSVUpdateFunc,
      step_tensor_qsvs: dict[str, qtyping.QSV],
      step_update_funcs: dict[str, list[_QSVUpdateFunc]],
  ) -> None:
    """Aggregates one op's QSVs into the per-step tensor QSV maps."""
    for tensor_name, tensor_qsv in op_qsvs.items():
      step_qsv = step_tensor_qsvs.setdefault(tensor_name, {})
      # Skip bare `num_samples` from plain min/max ops so they do not shadow
      # custom-stat ops (e.g. GPTQ/OSCAR), while keeping raw keys available to
      # custom `qsv_update_func` callers.
      has_custom_stats = bool(set(tensor_qsv) - _BASE_QSV_KEYS)
      for key, value in tensor_qsv.items():
        if (
            key == "num_samples"
            and not self._is_custom_qsv_update_func
            and not has_custom_stats
        ):
          continue
        if key not in step_qsv:
          step_qsv[key] = value
      funcs = step_update_funcs.setdefault(tensor_name, [])
      if qsv_update_func not in funcs:
        funcs.append(qsv_update_func)

  def _update_qsvs(
      self,
      step_qsvs: Mapping[str, qtyping.QSV],
      tensor_update_funcs: Mapping[str, Sequence[_QSVUpdateFunc]],
  ) -> None:
    """Updates model QSVs from aggregated per-tensor QSVs for one step.

    Applies each tensor's distinct update functions once per calibration step
    against the pre-step QSV so hybrid recipes and branched consumers never
    double-update base or derived keys, and algorithm invariants (such as AWQ
    Gram invalidation) see the complete step statistics.

    Args:
      step_qsvs: Mapping of tensor name to its aggregated QSV for the step.
      tensor_update_funcs: Mapping of tensor name to the deduplicated update
        functions to apply for that tensor in this step.
    """
    for tensor_name, qsv in step_qsvs.items():
      if tensor_name not in self._model_qsvs:
        self._model_qsvs[tensor_name] = dict(qsv)
        continue

      existing_qsv = self._model_qsvs[tensor_name]
      funcs = tensor_update_funcs[tensor_name]
      if self._is_custom_qsv_update_func:
        updated_qsv = dict(funcs[0](existing_qsv, qsv))
      else:
        updated_qsv: qtyping.QSV = {}
        for func in funcs:
          updated_qsv.update(func(existing_qsv, qsv))
        # Preserve algorithm-specific statistics from ops inactive in this step
        # (e.g., cross-signature calibration).
        existing_has_custom_stats = bool(set(existing_qsv) - _BASE_QSV_KEYS)
        for key, value in existing_qsv.items():
          if key not in updated_qsv and key != "histogram":
            if key == "num_samples" and not existing_has_custom_stats:
              continue
            updated_qsv[key] = value
      if "histogram" not in updated_qsv:
        histogram = qsv_utils.merge_histograms(existing_qsv, qsv)
        if histogram is not None:
          updated_qsv["histogram"] = histogram
      self._model_qsvs[tensor_name] = updated_qsv

  def _get_total_operations(self, calibration_dataset) -> int:
    """Get the total number of OPs to go through while calibrating the model."""
    # `len(list(dataset))` would consume single-pass iterables such as
    # generators before calibration, so the progress bar leaves them out.
    data_sizes = {
        key: len(dataset) if isinstance(dataset, Sized) else 0
        for key, dataset in calibration_dataset.items()
    }
    total_ops = 0
    for key, value in data_sizes.items():
      subgraph_idx = tfl_interpreter_utils.get_signature_main_subgraph_index(
          self._tfl_interpreter, key
      )
      subgraph_inds = [subgraph_idx]
      total_operators = 0
      while subgraph_inds:
        subgraph_idx = subgraph_inds.pop()
        subgraph = self._flatbuffer_model.subgraphs[subgraph_idx]
        subgraph_operators = subgraph.operators
        if not any(
            isinstance(op, qtyping.IOOperator) for op in subgraph.operators
        ):
          subgraph_operators += (
              tfl_flatbuffer_utils.get_subgraph_input_output_operators(subgraph)
          )
        total_operators += len(subgraph_operators)
        for op in subgraph_operators:
          subgraph_inds.extend(
              tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op)
          )
      total_ops += value * total_operators
    return total_ops


class _InferenceOnlyCalibrator(Calibrator):
  """Calibrator that only supports inference and not calibration."""

  @override
  def _create_interpreter(
      self,
      float_tflite: str | bytes,
      num_threads: int,
  ) -> tfl.Interpreter:
    return tfl_interpreter_utils.create_tfl_interpreter(
        float_tflite,
        use_xnnpack=True,
        num_threads=num_threads,
        preserve_all_tensors=False,
    )

  @override
  def _calibrate_step(
      self,
      signature_key: str | None,
      data: _SignatureInput,
      model_recipe_manager: recipe_manager.RecipeManager,
      cache_output: bool,
      pbar: progress_utils.ProgressBar,
  ) -> None:
    raise NotImplementedError(
        "InferenceOnlyCalibrator does not support calibration."
    )


def _composite_boundary_tensors(
    parent_subgraph: qtyping.SubGraphT,
    op: qtyping.OperatorT,
    decomposition_subgraph: qtyping.SubGraphT,
) -> list[tuple[qtyping.TensorT, str, str]]:
  """Returns `(parent_tensor, parent_name, decomposition_name)` for composite I/O.

  A composite op's inputs and outputs match its decomposition subgraph's inputs
  and outputs by position (the composite boundary). Indices equal to `-1` mark
  omitted optional inputs or outputs and are skipped.

  Args:
    parent_subgraph: Subgraph containing the `STABLEHLO_COMPOSITE` op.
    op: The `STABLEHLO_COMPOSITE` operator.
    decomposition_subgraph: Decomposition subgraph referenced by `op`.

  Returns:
    Tuples of `(parent_tensor, parent_name, decomposition_name)` for each named
    input/output pair on the composite boundary.
  """
  boundary_tensors = []
  for parent_ids, decomposition_ids in (
      (op.inputs, decomposition_subgraph.inputs),
      (op.outputs, decomposition_subgraph.outputs),
  ):
    if parent_ids is None or decomposition_ids is None:
      continue
    for parent_idx, decomposition_idx in zip(parent_ids, decomposition_ids):
      if parent_idx == -1 or decomposition_idx == -1:
        continue
      parent_tensor = parent_subgraph.tensors[parent_idx]
      parent_name = tfl_flatbuffer_utils.get_tensor_name(parent_tensor)
      decomposition_name = tfl_flatbuffer_utils.get_tensor_name(
          decomposition_subgraph.tensors[decomposition_idx]
      )
      if parent_name and decomposition_name:
        boundary_tensors.append(
            (parent_tensor, parent_name, decomposition_name)
        )
  return boundary_tensors


def _qsv_from_constant(
    data: np.ndarray, collect_histogram: bool
) -> qtyping.QSV | None:
  """Computes valid-range min/max (and optional histogram) for a constant tensor.

  Args:
    data: Constant tensor array from the model flatbuffer.
    collect_histogram: Whether to also compute an activation histogram for float
      tensors.

  Returns:
    A QSV dict containing `min`, `max`, and optionally `histogram`; or `None` if
    `data` is empty or has a non-numeric dtype.
  """
  if data.size == 0 or (
      not np.issubdtype(data.dtype, np.number)
      and data.dtype.name != "bfloat16"
  ):
    return None
  lo, hi = naive_min_max_quantize.DEFAULT_VALID_RANGE
  qsv: qtyping.QSV = dict(
      common_quantize.get_activation_min_max(
          data, valid_float_range_min=lo, valid_float_range_max=hi
      )
  )
  if collect_histogram:
    hist = naive_min_max_quantize.compute_activation_histogram(data)
    if hist is not None:
      qsv["histogram"] = hist
  return qsv


class _PreserveAllTensorsCalibrator(Calibrator):
  """Calibrator using the preserve_all_tensors interpreter mode."""

  @override
  def _create_interpreter(
      self,
      float_tflite: str | bytes,
      num_threads: int,
  ) -> tfl.Interpreter:
    return tfl_interpreter_utils.create_tfl_interpreter(
        float_tflite,
        use_xnnpack=True,
        num_threads=num_threads,
        preserve_all_tensors=True,
    )

  @override
  def _calibrate_step(
      self,
      signature_key: str | None,
      data: _SignatureInput,
      model_recipe_manager: recipe_manager.RecipeManager,
      cache_output: bool,
      pbar: progress_utils.ProgressBar,
  ) -> None:
    op_codes = self._flatbuffer_model.operatorCodes
    collect_histogram = model_recipe_manager.need_histogram()
    # Step0: get subgraph index.
    subgraph_idx = tfl_interpreter_utils.get_signature_main_subgraph_index(
        self._tfl_interpreter, signature_key
    )
    # Aggregate per-op QSVs and update functions across all ops in this step so
    # each tensor is merged into `self._model_qsvs` once per step.
    step_tensor_qsvs: dict[str, qtyping.QSV] = {}
    step_update_funcs: dict[str, list[_QSVUpdateFunc]] = {}
    histogrammed_tensors: set[str] = set()

    # Step1: run tfl interpreter on subgraph to get tensor content.
    signature_output = tfl_interpreter_utils.invoke_interpreter_signature(
        self._tfl_interpreter, data, signature_key
    )
    if cache_output:
      self._cached_output.append(signature_output)

    # Step2: go through each op in subgraph to collect quantization statistic
    # values for this step. Each entry is `(subgraph_idx, io_contents)`; for a
    # composite op's decomposition subgraph, `io_contents` maps the
    # decomposition's input/output tensor names to the composite op's
    # input/output contents in the parent subgraph, which hold the same values.
    subgraphs_to_visit: list[tuple[int, dict[str, np.ndarray] | None]] = [
        (subgraph_idx, None)
    ]
    while subgraphs_to_visit:
      current_subgraph_idx, io_contents = subgraphs_to_visit.pop()
      decomposition_not_run = False
      tensor_content_map = self._tensor_content_map
      try:
        self._tensor_content_map.update(
            tfl_interpreter_utils.get_tensor_name_to_content_map(
                self._tfl_interpreter, current_subgraph_idx
            )
        )
      except ValueError as e:
        if io_contents is None or _UNALLOCATED_TENSOR_ERROR not in str(e):
          raise
        # A delegate (e.g. XNNPACK for `odml.rms_norm`) ran the composite op
        # directly, so its decomposition never ran and its internal tensors get
        # no QSVs. Use this visit's composite input/output contents to calibrate
        # the decomposition's inputs/outputs without mutating the shared
        # `_tensor_content_map`.
        tensor_content_map = io_contents
        decomposition_not_run = True
      subgraph = self._flatbuffer_model.subgraphs[current_subgraph_idx]
      graph_info = qtyping.GraphInfo(
          subgraph.tensors, self._flatbuffer_model.buffers
      )
      # Add input/output operators if they are not in the subgraph.
      if not any(
          isinstance(op, qtyping.IOOperator) for op in subgraph.operators
      ):
        subgraph.operators += (
            tfl_flatbuffer_utils.get_subgraph_input_output_operators(subgraph)
        )
      for op in subgraph.operators:
        pbar.update_single_step()
        if isinstance(op, qtyping.IOOperator):
          op_code_obj = None
          op_key = op.op_key
        else:
          # Only calibrate input/output pseudo-ops when the decomposition never
          # ran: its internal tensors have no data, but its inputs/outputs still
          # need QSVs.
          if decomposition_not_run:
            continue
          op_code_obj = op_codes[op.opcodeIndex]
          op_code = op_code_obj.builtinCode
          if op_code not in tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME:
            continue
          op_key = tfl_flatbuffer_utils.TFL_OP_CODE_TO_NAME[op_code]
        # Step2.1: query the quantization_recipe to get op quantization
        # settings.
        op_scope = tfl_flatbuffer_utils.get_op_scope(op, subgraph.tensors)
        algorithm_name, op_quant_config = (
            model_recipe_manager.get_quantization_configs(op_key, op_scope)
        )
        if algorithm_name == algorithm_manager.AlgorithmName.NO_QUANTIZE:
          continue
        if (
            policy.is_non_quantizable_composite_op(op)
            or policy.is_non_quantizable_custom_op(op_code_obj)
        ):
          continue

        # Step2.2: query algorithm_manager to get/call the related
        # calibration function.
        calibrate_func = algorithm_manager.get_quantization_func(
            algorithm_name, op_key, qtyping.QuantizeMode.CALIBRATE
        )
        op_to_calibrate = op
        if decomposition_not_run and isinstance(op, qtyping.IOOperator):
          # Skip decomposition boundary tensors absent from `io_contents` (e.g.
          # omitted `-1` optional parent inputs or zero-element tensors) so
          # calibration neither raises KeyError nor reuses stale tensors.
          def _has_content(idx: int) -> bool:
            return (
                idx != -1
                and tfl_flatbuffer_utils.get_tensor_name(subgraph.tensors[idx])
                in tensor_content_map
            )

          op_to_calibrate = qtyping.IOOperator(
              inputs=[idx for idx in op.inputs if _has_content(idx)],
              outputs=[idx for idx in op.outputs if _has_content(idx)],
              op_key=op.op_key,
          )
        if algorithm_name == algorithm_manager.AlgorithmName.AWQ:
          op_qsvs = calibrate_func(
              op_to_calibrate,
              graph_info,
              tensor_content_map,
              op_quant_config=op_quant_config,
          )
        else:
          op_qsvs = calibrate_func(
              op_to_calibrate, graph_info, tensor_content_map
          )
        if collect_histogram:
          # Only build histograms once per tensor in this step.
          for tensor_name, tensor_qsv in op_qsvs.items():
            tensor_content = tensor_content_map.get(tensor_name)
            if tensor_name in histogrammed_tensors or tensor_content is None:
              continue
            histogrammed_tensors.add(tensor_name)
            histogram = naive_min_max_quantize.compute_activation_histogram(
                tensor_content
            )
            if histogram is not None:
              tensor_qsv["histogram"] = histogram
        if not self._is_custom_qsv_update_func:
          qsvs_update_func = algorithm_manager.get_update_qsv_func(
              algorithm_name, op_key
          )
        else:
          qsvs_update_func = self._qsv_update_func
        self._merge_op_qsv_into_step(
            op_qsvs,
            qsvs_update_func,
            step_tensor_qsvs,
            step_update_funcs,
        )

        # Step3: Invoke any subgraphs invoked as a side effect of the op.
        for side_effect_subgraph_idx in (
            tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op)
        ):
          # Keep the composite op's input/output contents in case the delegate
          # skips its decomposition.
          io_contents = None
          if (
              op_code_obj is not None
              and op_code_obj.builtinCode
              == qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
          ):
            decomposition_subgraph = self._flatbuffer_model.subgraphs[
                side_effect_subgraph_idx
            ]
            io_contents = {
                decomposition_name: self._tensor_content_map[parent_name]
                for _, parent_name, decomposition_name in (
                    _composite_boundary_tensors(
                        subgraph, op, decomposition_subgraph
                    )
                )
                if parent_name in self._tensor_content_map
            }
          subgraphs_to_visit.append((side_effect_subgraph_idx, io_contents))

    # Step4: Merge aggregated per-tensor step QSVs into model QSVs once.
    self._update_qsvs(step_tensor_qsvs, step_update_funcs)


def _histogram_dict(stats: Any) -> dict[str, Any]:
  """Converts a `_pywrap_tfl_calibration.Range` histogram to QSV format.

  Args:
    stats: A `_pywrap_tfl_calibration.Range` with a non-None `histogram`.

  Returns:
    The histogram in `DynamicHistogram.to_dict` format.
  """
  return histogram_utils.DynamicHistogram.from_bins(
      counts=stats.histogram.counts,
      lower_bound=stats.histogram.lower_bound,
      bin_width=stats.histogram.bin_width,
      global_min=stats.min,
      global_max=stats.max,
  ).to_dict()


class _ProfilerBasedCalibrator(Calibrator):
  """Calibrator using the profiler-based calibration mode.

  1. It runs the model using _pywrap_tfl_calibration.InvokeWithCalibration()
  2. The C++ engine tracks the min/max values internally during execution.
  3. After execution, the python wrapper retrieves the statistics (tensor_stats)
  and updates self._model_qsvs.
  4. This mode supports min/max and histogram statistics only, and cannot be
  used for algorithms that require other custom statistics. When the recipe
  uses a histogram activation range, a histogram is collected for every
  activation tensor on each step and merged into the QSVs, the same way as in
  CALIBRATION_PRESERVE_ALL_TENSORS mode.
  """

  @override
  def _create_interpreter(
      self,
      float_tflite: str | bytes,
      num_threads: int,
  ) -> tfl.Interpreter:
    return tfl_interpreter_utils.create_tfl_interpreter(
        float_tflite,
        use_xnnpack=True,
        num_threads=num_threads,
        preserve_all_tensors=False,
        disable_delegate_node_fusion=True,
        force_delegate_node_profiling=True,
    )

  @override
  def _validate_recipe(
      self, model_recipe_manager: recipe_manager.RecipeManager
  ) -> None:
    """Validates that the recipe does not require unsupported custom stats.

    Raises:
      ValueError: If the recipe uses AWQ, which requires
        `CALIBRATION_PRESERVE_ALL_TENSORS` mode.
    """
    if any(
        entry["algorithm_key"] == algorithm_manager.AlgorithmName.AWQ
        for entry in model_recipe_manager.get_quantization_recipe()
    ):
      raise ValueError(
          "AWQ requires CALIBRATION_PRESERVE_ALL_TENSORS mode because"
          " CALIBRATION_PROFILER_BASED collects min/max and histogram"
          " statistics only."
      )

  @override
  def _calibrate_step(
      self,
      signature_key: str | None,
      data: _SignatureInput,
      model_recipe_manager: recipe_manager.RecipeManager,
      cache_output: bool,
      pbar: progress_utils.ProgressBar,
  ) -> None:
    del pbar  # Can't do per-op progress bar in this mode.
    collect_histogram = model_recipe_manager.need_histogram()
    if collect_histogram and not hasattr(
        _pywrap_tfl_calibration, "TensorHistogram"
    ):
      raise ValueError(
          "Histogram activation ranges in CALIBRATION_PROFILER_BASED mode"
          " require a newer ai-edge-litert package. Please upgrade"
          " ai-edge-litert or use CALIBRATION_PRESERVE_ALL_TENSORS instead."
      )

    cpp_interpreter = self._tfl_interpreter._interpreter  # pylint: disable=protected-access
    if tfl_interpreter_utils.is_signatureless_default(
        self._tfl_interpreter, signature_key
    ):
      subgraph_index = 0
      inputs, outputs = tfl_interpreter_utils.get_signatureless_tensor_indices(
          self._tfl_interpreter
      )
    else:
      signature_defs = self._tfl_interpreter._get_full_signature_list()  # pylint: disable=protected-access
      if signature_key is None:
        # Using the default signature.
        signature_key = next(iter(signature_defs))

      subgraph_index = cpp_interpreter.GetSubgraphIndexFromSignature(
          signature_key
      )
      signature_def = signature_defs[signature_key]
      inputs = signature_def["inputs"]
      outputs = signature_def["outputs"]

    # Resize and allocate input tensors.
    for input_name, value in data.items():
      input_tensor_index = inputs.get(input_name)
      if input_tensor_index is None:
        raise ValueError(f"Invalid Input name ({input_name}) for SignatureDef")
      cpp_interpreter.ResizeInputTensor(
          input_tensor_index,
          np.array(value.shape, dtype=np.int32),
          strict=False,
          subgraph_index=subgraph_index,
      )
    cpp_interpreter.AllocateTensors(subgraph_index)
    for input_name, value in data.items():
      cpp_interpreter.SetTensor(inputs[input_name], value, subgraph_index)

    # Invoke the interpreter with calibration. Older ai-edge-litert packages do
    # not accept `collect_histogram`, so only pass it when needed.
    tensor_stats = _pywrap_tfl_calibration.InvokeWithCalibration(
        self._tfl_interpreter._native_handle(),  # pylint: disable=protected-access
        subgraph_index,
        **({"collect_histogram": True} if collect_histogram else {}),
    )

    # Get inference result.
    inference_result = {
        output_name: cpp_interpreter.GetTensor(output_index, subgraph_index)
        for output_name, output_index in outputs.items()
    }
    if cache_output:
      self._cached_output.append(inference_result)

    # Update model QSVs with tensor_stats.
    op_qsvs = {}
    for tensor_name, stats in tensor_stats.items():
      # Wrap scalar values in numpy arrays to support .shape attribute.
      qsv: qtyping.QSV = {
          "min": np.array([stats.min]),
          "max": np.array([stats.max]),
      }
      if collect_histogram and stats.histogram is not None:
        qsv["histogram"] = _histogram_dict(stats)
      op_qsvs[tensor_name] = qsv
    self._fill_unprofiled_decomposition_qsvs(
        subgraph_index, op_qsvs, collect_histogram
    )
    self._update_qsvs(
        op_qsvs,
        {tensor_name: (self._qsv_update_func,) for tensor_name in op_qsvs},
    )

  def _fill_unprofiled_decomposition_qsvs(
      self,
      subgraph_index: int,
      tensor_qsvs: dict[str, qtyping.QSV],
      collect_histogram: bool,
  ) -> None:
    """Fills QSVs for composite decomposition I/O skipped by the profiler.

    When a delegate (such as XNNPACK for `odml.rms_norm`) runs a composite op
    directly, the profiler records nothing for its decomposition subgraph. This
    copies the composite op's input/output QSVs into any unprofiled
    decomposition inputs/outputs; the decomposition's internal tensors get no
    QSVs because it never ran.

    Args:
      subgraph_index: Entry subgraph index for this calibration step.
      tensor_qsvs: Per-step tensor QSVs populated by `InvokeWithCalibration`,
        updated in place.
      collect_histogram: Whether to also collect histograms for constant parent
        inputs.
    """
    op_codes = self._flatbuffer_model.operatorCodes
    subgraph_indices = [subgraph_index]
    visited: set[int] = set()
    while subgraph_indices:
      current_subgraph_idx = subgraph_indices.pop()
      if current_subgraph_idx in visited:
        continue
      visited.add(current_subgraph_idx)
      subgraph = self._flatbuffer_model.subgraphs[current_subgraph_idx]
      for op in subgraph.operators:
        if (
            isinstance(op, qtyping.IOOperator)
            or op_codes[op.opcodeIndex].builtinCode
            != qtyping.BuiltinOperator.STABLEHLO_COMPOSITE
            or policy.is_non_quantizable_composite_op(op)
        ):
          continue
        decomposition_subgraph_indices = (
            tfl_flatbuffer_utils.get_op_side_effect_subgraphs(op)
        )
        if not decomposition_subgraph_indices:
          continue
        (decomposition_subgraph_idx,) = decomposition_subgraph_indices
        subgraph_indices.append(decomposition_subgraph_idx)
        decomposition_subgraph = self._flatbuffer_model.subgraphs[
            decomposition_subgraph_idx
        ]
        self._copy_composite_boundary_qsvs(
            subgraph,
            op,
            decomposition_subgraph,
            tensor_qsvs,
            collect_histogram,
        )

  def _copy_composite_boundary_qsvs(
      self,
      parent_subgraph: qtyping.SubGraphT,
      op: qtyping.OperatorT,
      decomposition_subgraph: qtyping.SubGraphT,
      tensor_qsvs: dict[str, qtyping.QSV],
      collect_histogram: bool,
  ) -> None:
    """Copies parent QSVs or constant ranges into unprofiled composite I/O."""
    for (
        parent_tensor,
        parent_name,
        decomposition_name,
    ) in _composite_boundary_tensors(
        parent_subgraph, op, decomposition_subgraph
    ):
      if decomposition_name in tensor_qsvs:
        continue
      if parent_name in tensor_qsvs:
        # Deep-copy so later per-tensor updates do not mutate the parent
        # tensor's QSV dict or histogram arrays.
        parent_qsv = copy.deepcopy(tensor_qsvs[parent_name])
      else:
        # The profiler skips constant tensors (such as RMSNorm weights), so
        # compute min/max (and optional histogram) from the flatbuffer buffer.
        parent_data = tfl_flatbuffer_utils.get_tensor_data(
            parent_tensor, self._flatbuffer_model.buffers
        )
        parent_qsv = (
            _qsv_from_constant(parent_data, collect_histogram)
            if parent_data is not None
            else None
        )
      if parent_qsv is not None:
        tensor_qsvs[decomposition_name] = parent_qsv
