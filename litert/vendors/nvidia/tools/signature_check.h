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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_H_

// signature_check: scripted calls of a language model's signatures on
// LiteRT's CPU or through the NVIDIA plugin, without a host loop, and the
// comparison of what they wrote. It knows no model: it reads signature keys,
// tensor names, shapes and types.
//
// A run writes OUT_DIR/index.jsonl, one line per tensor of each call, and
// the tensors' packed bytes (signature_check_index.h). A call that fails, or
// a model that does not load, is one line with its error; the run goes on
// and fails at the end.

#include <string>

#include "litert/cc/litert_expected.h"

namespace litert::nvidia::signature_check {

struct Verdict {
  bool ok = true;
  int compared = 0;    // tensors (Compare) or rows and states (Consistency)
  std::string report;  // one line per comparison
};

// Every tensor of the run in `ref_dir` against the same call's in `test_dir`.
// Floats: the largest error over the largest magnitude of the reference, to
// `tolerance`. Integers and bools: equal. A tensor whose name has
// `idx_ring_k` ([batch, ring, width], the open block of an indexer): only the
// slots below (the position after the call) % ring, the others are never
// read. `json_path`, if not empty, gets one record per tensor.
Expected<Verdict> Compare(const std::string& ref_dir,
                          const std::string& test_dir, double tolerance,
                          const std::string& json_path);

// The run in `with` against the run in `dir` of the same model, seed and
// start on one backend, by position: each row of an output against the row
// `dir` has for that position, each state (and each `kv_cache_vstep<t>_<s>`
// as the state `kv_cache_<s>`) against the state `dir` has after the same
// positions. States that a rollback did not restore are not compared after
// it. A row or a state `dir` has no counterpart for fails.
Expected<Verdict> Consistency(const std::string& dir, const std::string& with,
                              double tolerance);

}  // namespace litert::nvidia::signature_check

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_H_
