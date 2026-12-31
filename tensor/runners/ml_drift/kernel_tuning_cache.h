/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_KERNEL_TUNING_CACHE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_KERNEL_TUNING_CACHE_H_

// Compact, CRC32C-checked persistent cache for `KernelTuningTable` entries.
// Kept separate from `PersistentWeightCache` (which holds gigabytes of
// 4 KiB-aligned model-specific weight slabs) so shape-keyed kernel choices can
// be reused across models on the same GPU, driver, precision, and storage mode.

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/ml_drift_tuning_config.h"

namespace litert::tensor {

// Stable identifier tying a tuning cache file (and performance-report
// `tuning_device` field) to a specific GPU, driver/OS build, precision, and
// storage mode.
struct TuningDeviceIdentity {
  uint64_t device_id = 0;
  uint64_t driver_id = 0;
  // Formatted as `<api>:<device_id>:<driver_id>` (e.g. `opencl:123:456`).
  std::string formatted;
};

// Formats `<api>:<device_id>:<driver_id>`.
std::string FormatTuningDeviceKey(absl::string_view api, uint64_t device_id,
                                  uint64_t driver_id);

// Computes `TuningDeviceIdentity` reusing `WeightCacheIdentifier` so OpenCL,
// Metal, performance reports, and `KernelTuningCache` share one hashing rule.
// Note: because `WeightCacheIdentifier` includes
// `PersistentWeightCache::kFormatVersion`, bumping the weight-cache format
// version also rotates `device_id`, `driver_id`, and `formatted` (invalidating
// existing tuning cache files).
TuningDeviceIdentity ComputeTuningDeviceIdentity(
    absl::string_view api, absl::string_view vendor_name,
    absl::string_view device_name, absl::string_view capability,
    absl::string_view driver_version, absl::string_view platform_version);

// Loads and verifies a `KernelTuningTable` from `path` for `expected_device`.
// Error codes:
//   - `NotFoundError`: `path` (or a parent directory) does not exist.
//   - `PermissionDeniedError`: symlink, non-regular file, ownership, or
//     group/world-writable rejection, or access denied (do not rebuild over
//     untrusted paths).
//   - `UnavailableError`: other file-open or I/O failures (e.g. sharing
//     violations or transient OS errors).
//   - `InvalidArgumentError`: empty or invalid path.
//   - `DataLossError`: truncation, invalid magic, CRC32C mismatch (covering
//     the 36-byte header prefix plus payload), oversized file, entry-cap
//     violation, size mismatch, non-zero padding, or invalid, out-of-order, or
//     duplicate entry.
//   - `FailedPreconditionError`: format version, flags, schema version, or
//     device / driver mismatch.
absl::StatusOr<KernelTuningTable> LoadKernelTuningCache(
    absl::string_view path, const TuningDeviceIdentity& expected_device);

// Atomically writes `table` (sorted canonically with a CRC32C checksum) to
// `path` bound to `device`. On POSIX, reuses `OpenValidatedParentDir`,
// `OpenValidatedCacheFileForRead` (returning `PermissionDeniedError` if an
// existing target is untrusted), and `RandomTempSuffix` to avoid symlink
// traversal, overwriting untrusted targets, or predictable temp paths.
absl::Status SaveKernelTuningCache(absl::string_view path,
                                   const TuningDeviceIdentity& device,
                                   const KernelTuningTable& table);

inline constexpr uint32_t kKernelTuningCacheFormatVersion = 1;
inline constexpr size_t kKernelTuningCacheMaxFileBytes = 512 * 1024;

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_KERNEL_TUNING_CACHE_H_
