// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_TESTING_FAKE_COREAI_RUNTIME_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_TESTING_FAKE_COREAI_RUNTIME_H_

#include <string>
#include <vector>

#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"  // IWYU pragma: export

// A hermetic, in-process implementation of the C ABI declared in
// `coreai_runtime_wrapper.h`, for testing the C++ dispatch layer
// (`dispatch_api_cc`) on hosts without the CoreAI framework. Linking the
// `fake_coreai_runtime` target (`alwayslink`) provides every `CoreAi*` symbol
// in place of the Swift wrapper.
//
// Behavior:
//   * `CoreAiModelLoad` succeeds only if the given directory holds a bundle
//     CoreAI accepts: a `*.aimodelc` directory without `main.mlirb` (compiled)
//     or any other directory with a regular file `main.mlirb` (an extracted
//     portable bundle). It records the load.
//   * `CoreAiModelLoadFunction` knows three functions, all on `float32`
//     tensors whose input and output buffers have the same byte size:
//       - "main":      inputs {"x"},           outputs {"y"};    y = x + x.
//       - "sub_ports": inputs {"z_rhs", "a_lhs"} (descriptor order, the
//                      reverse of the usual manifest order {"a_lhs", "z_rhs"}),
//                      outputs {"diff"};                         diff = a_lhs -
//                      z_rhs.
//       - "aux_mul":   inputs {"lhs", "rhs"},  outputs {"prod"}; prod = lhs *
//       rhs.
//     Any other name fails with "Function not found: <name>".
//   * Borrowed and owned buffers follow the contract of the header; owned
//     storage is 64-byte aligned host memory and reports storage kind 1. Owned
//     storage is thread-safe: a run or clear reserves it, and CPU locks, runs
//     and clears that overlap the reservation fail.
//   * `CoreAiFunctionRunBuffers` binds buffers by port name and records the
//     names and the `use_borrowed_io` flag of the last run.
//   * `CoreAiModelLoad` blocks while `FakeRuntimeState::load_gate` is set and
//     not yet notified, so that tests can observe loads in progress.
namespace litert::apple_coreai::fake_runtime {

// Observations of the fake runtime, shared by all threads. Read and write the
// fields while holding `mu`.
struct FakeRuntimeState {
  absl::Mutex mu;
  int model_load_count = 0;
  int model_destroy_count = 0;
  int last_compute_unit = -1;
  int last_keep_model_cache = -1;
  std::string last_loaded_path;
  int last_use_borrowed_io = -1;
  std::vector<std::string> last_input_names;
  std::vector<std::string> last_output_names;
  // Number of `CoreAiModelLoad` calls currently running, and the largest
  // number that ever ran at the same time.
  int loads_in_progress = 0;
  int max_concurrent_loads = 0;
  // Not owned. When non-null, `CoreAiModelLoad` waits until it is notified,
  // for at most `kLoadGateTimeout`.
  absl::Notification* load_gate = nullptr;
  // Not owned. When non-null, `CoreAiFunctionRunBuffers` notifies `run_entered`
  // after reserving buffers and waits for `run_gate` (up to `kLoadGateTimeout`)
  // before releasing them.
  absl::Notification* run_entered = nullptr;
  absl::Notification* run_gate = nullptr;
};

// Upper bound on how long `CoreAiModelLoad` waits for `load_gate`, so that a
// test that never notifies the gate fails instead of hanging.
inline constexpr absl::Duration kLoadGateTimeout = absl::Seconds(10);

// Returns the process-wide state of the fake runtime.
FakeRuntimeState& RuntimeState();

// Restores the state to its initial values.
void ResetRuntimeState();

}  // namespace litert::apple_coreai::fake_runtime

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_TESTING_FAKE_COREAI_RUNTIME_H_
