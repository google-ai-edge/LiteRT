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

// State-safe `LRT_PROFILE` parsing, state-target selection, and logging helpers
// shared by the OpenCL, Metal, and WebGPU ML Drift runtime backends.

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PROFILE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PROFILE_H_

#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "tensor/models/common/decoder_forward_pass.h"

namespace litert::tensor::models::common::internal {

// Execution profiling verbosity selected by `LRT_PROFILE`.
enum class ProfileMode {
  kOff,
  kDetailed,  // `LRT_PROFILE=1`: full ML Drift report.
  kCompact,   // `LRT_PROFILE=2`: grouped per-op summary and top dispatches.
};

// Layer indices whose persistent externally-bound GPU state tensors can be
// mutated when `InferenceContext::Profile()` replays a pass.
struct MutableProfileStates {
  std::vector<int> kv_layers;
  std::vector<int> conv_layers;
  std::vector<int> recurrent_layers;

  bool empty() const {
    return kv_layers.empty() && conv_layers.empty() && recurrent_layers.empty();
  }
};

// Parses `env_value` ("1" -> kDetailed, "2" -> kCompact, else kOff).
ProfileMode ParseProfileMode(const char* env_value);

// Reads and parses `LRT_PROFILE` from the process environment.
ProfileMode GetProfileModeFromEnv();

// Returns layer indices whose externally-bound device state tensors are written
// by a pass with `cache_len` and `in_graph_kv_writes`.
MutableProfileStates CollectMutableProfileStates(
    const DecoderLayout& layout, int cache_len,
    const std::vector<bool>& in_graph_kv_writes);

// `LRT_PROFILE=2`: logs a compact, logcat/syslog-friendly per-op-type GPU time
// breakdown plus the most expensive individual dispatches.
void LogCompactProfile(const ml_drift::ProfilingInfo& prof, int seq_len,
                       int cache_len);

// Logs `prof` according to `mode` using `backend_label` in detailed headers.
void LogProfileResult(ProfileMode mode, absl::string_view backend_label,
                      const ml_drift::ProfilingInfo& prof, int seq_len,
                      int cache_len);

// Logs that profiling was skipped (for example, state backup failed) without
// mutating live device state.
void LogProfileSkipped(absl::string_view backend_label, int seq_len,
                       int cache_len, absl::string_view reason);

// Snapshots mutable persistent state, runs `profile`, and always invokes
// `restore` before returning (even if `profile` fails). If `snapshot` fails,
// skips `profile` and `restore`, logs the reason, and returns OK so live state
// stays intact. Returns an error only if `restore` fails after profiling ran.
absl::Status RunProfileWithStateRestore(
    ProfileMode mode, absl::string_view backend_label, int seq_len,
    int cache_len, absl::FunctionRef<absl::Status()> snapshot,
    absl::FunctionRef<absl::Status()> restore,
    absl::FunctionRef<absl::StatusOr<ml_drift::ProfilingInfo>()> profile);

}  // namespace litert::tensor::models::common::internal

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PROFILE_H_
