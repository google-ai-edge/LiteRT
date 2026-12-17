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

"""Utilities for QSV update."""

from typing import Any, Union

import numpy as np

from litert_quantizer import qtyping
from litert_quantizer.utils import histogram_utils


def _update_moving_average(
    smoothing_factor: Union[np.ndarray, float],
    w: np.ndarray,
    update: np.ndarray,
) -> np.ndarray:
  """Updates weight w with moving average.

  Args:
    smoothing_factor: Smoothing factor used to update w.
    w: Weights to be updated.
    update: Value used for update.

  Returns:
    Weighted sum of w and update.
  """
  return smoothing_factor * w + (1.0 - smoothing_factor) * update


def moving_average_update(
    qsv: qtyping.QSV, new_qsv: qtyping.QSV, smoothing_factor: float = 0.95
) -> qtyping.QSV:
  """Update the QSV (i.e., min/max) using moving average.

  Args:
    qsv: The quantization statistical value of the tensor (min/max) that need to
      be updated.
    new_qsv: The new QSVs (e.g., from new round of calibration).
    smoothing_factor: The weight of moving average.

  Returns:
    The updated QSV for the tensor.
  """
  if not qsv:
    return new_qsv

  updated_qsv = {}
  updated_qsv["min"] = _update_moving_average(
      smoothing_factor, qsv["min"], new_qsv["min"]
  )

  updated_qsv["max"] = _update_moving_average(
      smoothing_factor, qsv["max"], new_qsv["max"]
  )
  return updated_qsv


def _gptq_merge_hessian(
    qsv: qtyping.QSV, new_qsv: qtyping.QSV
) -> tuple[Any, int]:
  """Merges hessian and num_samples from qsv and new_qsv for GPTQ."""
  curr_avg_hessian = qsv.get("hessian")
  new_avg_hessian = new_qsv.get("hessian")
  if curr_avg_hessian is None and new_avg_hessian is None:
    return None, 0
  if curr_avg_hessian is None:
    return new_avg_hessian, new_qsv.get("num_samples", 0)
  if new_avg_hessian is None:
    return curr_avg_hessian, qsv.get("num_samples", 0)

  curr_samples = qsv.get("num_samples", 0)
  new_samples = new_qsv.get("num_samples", 0)
  total_samples = curr_samples + new_samples

  if total_samples == 0:
    return new_avg_hessian, 0

  merged_hessian = (
      curr_avg_hessian * curr_samples + new_avg_hessian * new_samples
  ) / total_samples

  return merged_hessian, total_samples


def gptq_and_moving_average_update(
    qsv: qtyping.QSV, new_qsv: qtyping.QSV
) -> qtyping.QSV:
  """Update the QSV with GPTQ logic and moving average logic."""
  if not qsv:
    return new_qsv
  updated_qsv = moving_average_update(qsv, new_qsv)

  merged_hessian, total_samples = _gptq_merge_hessian(qsv, new_qsv)
  if merged_hessian is not None:
    updated_qsv["hessian"] = merged_hessian
    updated_qsv["num_samples"] = total_samples
  return updated_qsv


def min_max_update(qsv: qtyping.QSV, new_qsv: qtyping.QSV) -> qtyping.QSV:
  """Update the QSV with minimum min values and maximum max values.

  Args:
    qsv: The quantization statistical value of the tensor (min/max) that need to
      be updated.
    new_qsv: The new QSVs (e.g., from new round of calibration).

  Returns:
    The updated QSV for the tensor.
  """
  if not qsv:
    return new_qsv

  updated_qsv = {}
  updated_qsv["min"] = np.minimum(qsv["min"], new_qsv["min"])
  updated_qsv["max"] = np.maximum(qsv["max"], new_qsv["max"])
  return updated_qsv


def _oscar_merge_mu2(qsv1: qtyping.QSV, qsv2: qtyping.QSV) -> tuple[Any, int]:
  """Merges mu2 and num_samples from qsv1 and qsv2 for OSCAR.

  Args:
    qsv1: The first quantization state variable dict.
    qsv2: The second quantization state variable dict.

  Returns:
    A tuple of (merged_mu2, total_samples), where merged_mu2 is the weighted
    average of the second moment vectors and total_samples is the sum of sample
    counts from both QSV dicts.
  """
  if "mu2" not in qsv1 and "mu2" not in qsv2:
    return None, 0
  if "mu2" not in qsv1:
    return qsv2.get("mu2"), qsv2.get("num_samples", 0)
  if "mu2" not in qsv2:
    return qsv1.get("mu2"), qsv1.get("num_samples", 0)

  curr_avg_mu2 = qsv1["mu2"]
  new_avg_mu2 = qsv2["mu2"]
  curr_samples = qsv1.get("num_samples", 0)
  new_samples = qsv2.get("num_samples", 0)
  total_samples = curr_samples + new_samples

  if total_samples == 0:
    return new_avg_mu2, 0

  merged_mu2 = (
      curr_avg_mu2 * curr_samples + new_avg_mu2 * new_samples
  ) / total_samples

  return merged_mu2, total_samples


def oscar_and_moving_average_update(
    qsv: qtyping.QSV, new_qsv: qtyping.QSV
) -> qtyping.QSV:
  """Update the QSV with OSCAR logic and moving average logic."""
  if not qsv:
    return new_qsv
  updated_qsv = moving_average_update(qsv, new_qsv)

  merged_mu2, total_samples = _oscar_merge_mu2(qsv, new_qsv)
  updated_qsv["mu2"] = merged_mu2
  updated_qsv["num_samples"] = total_samples
  return updated_qsv


def _get_awq_num_samples(qsv: qtyping.QSV) -> int:
  """Returns the AWQ sample count from `qsv`, defaulting missing/None to 0."""
  num_samples = qsv.get("awq_num_samples")
  return 0 if num_samples is None else int(num_samples)


def _awq_merge_stat(
    qsv1: qtyping.QSV, qsv2: qtyping.QSV, key: str
) -> tuple[Any, int]:
  """Merges a sample-weighted AWQ statistic (`act_scale` or `gram`).

  Uses the dedicated `awq_num_samples` row count so AWQ statistics do not
  collide with batch-size `num_samples` used by GPTQ/OSCAR on hybrid recipes.

  Args:
    qsv1: Existing QSV dict.
    qsv2: Incoming QSV dict from the next calibration step.
    key: Statistic key to merge (e.g., `"act_scale"` or `"gram"`).

  Returns:
    A tuple `(merged_value, total_samples)` where `merged_value` is None if
    neither QSV contains `key`.
  """
  val_1 = qsv1.get(key)
  val_2 = qsv2.get(key)
  if val_1 is None:
    return val_2, _get_awq_num_samples(qsv2)
  if val_2 is None:
    return val_1, _get_awq_num_samples(qsv1)

  curr_samples = _get_awq_num_samples(qsv1)
  new_samples = _get_awq_num_samples(qsv2)
  total_samples = curr_samples + new_samples
  if total_samples == 0:
    return val_2, 0

  merged = (
      np.asarray(val_1, dtype=np.float64) * curr_samples
      + np.asarray(val_2, dtype=np.float64) * new_samples
  ) / total_samples
  return merged.astype(np.float32), total_samples


def awq_and_moving_average_update(
    qsv: qtyping.QSV, new_qsv: qtyping.QSV, **_kwargs: Any
) -> qtyping.QSV:
  """Updates the QSV with AWQ sample-weighted statistics and moving average.

  Merges `min`/`max` via moving average and `act_scale`/`gram` via row-weighted
  averaging using `awq_num_samples`.

  Gram invalidation contract:
    - If neither input contains `"gram"` (`fast_mode=True`), `"gram"` is omitted
      from the returned QSV.
    - If either input explicitly invalidated `"gram"` (`"gram": None`, e.g.
      after float32 overflow), or if one input carries `"gram"` while an active
      AWQ step (`act_scale` present) lacks `"gram"`, the returned QSV sets
      `"gram": None` so callers preserving omitted keys never pair a partial
      Gram matrix with an updated `awq_num_samples`.

  Args:
    qsv: Existing QSV dict of the tensor.
    new_qsv: Incoming QSV dict from the next calibration step.
    **_kwargs: Unused keyword arguments for `UpdateQSVFunc` protocol
      compatibility.

  Returns:
    Updated QSV dict containing merged `min`/`max` and AWQ statistics.
  """
  if not qsv:
    return new_qsv
  updated_qsv = moving_average_update(qsv, new_qsv)

  merged_act_scale, total_samples = _awq_merge_stat(qsv, new_qsv, "act_scale")
  if merged_act_scale is not None:
    updated_qsv["act_scale"] = merged_act_scale
    updated_qsv["awq_num_samples"] = np.array(total_samples)

  # Fast mode: neither input carries Gram, so omit it from the merged QSV.
  if "gram" not in qsv and "gram" not in new_qsv:
    return updated_qsv

  # Propagate explicit invalidation (`gram: None`) or invalidate when an active
  # AWQ step lacks Gram so callers never keep a partial Gram matrix.
  gram_invalidated = ("gram" in qsv and qsv["gram"] is None) or (
      "gram" in new_qsv and new_qsv["gram"] is None
  )
  gram_missing_for_active_step = (
      qsv.get("act_scale") is not None and qsv.get("gram") is None
  ) or (new_qsv.get("act_scale") is not None and new_qsv.get("gram") is None)
  if gram_invalidated or gram_missing_for_active_step:
    updated_qsv["gram"] = None
  elif merged_act_scale is not None:
    updated_qsv["gram"], _ = _awq_merge_stat(qsv, new_qsv, "gram")

  return updated_qsv


def merge_histograms(
    qsv: qtyping.QSV, new_qsv: qtyping.QSV
) -> dict[str, Any] | None:
  """Merges the `histogram` entries of two QSVs.

  Args:
    qsv: The existing QSV of the tensor.
    new_qsv: The new QSV (e.g., from a new round of calibration).

  Returns:
    The merged histogram in `DynamicHistogram.to_dict` format, the histogram of
    whichever QSV has one, or None if neither has a histogram.
  """
  old_hist = qsv.get("histogram")
  new_hist = new_qsv.get("histogram")
  if old_hist and new_hist:
    hist = histogram_utils.DynamicHistogram.from_dict(old_hist)
    hist.merge(histogram_utils.DynamicHistogram.from_dict(new_hist))
    return hist.to_dict()
  return old_hist or new_hist or None
