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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PROFILE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PROFILE_H_

#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift

namespace litert::tensor::models::common::internal {

// `LRT_PROFILE=2`: logs a compact, logcat/syslog-friendly per-op-type GPU time
// breakdown plus the most expensive individual dispatches.
void LogCompactProfile(const ml_drift::ProfilingInfo& prof, int seq_len,
                       int cache_len);

}  // namespace litert::tensor::models::common::internal

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PROFILE_H_
