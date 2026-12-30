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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DUMP_OUTPUT_FILTER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DUMP_OUTPUT_FILTER_H_

#include <algorithm>
#include <cstddef>
#include <vector>

namespace litert::nvidia {

// The narrowest last dimension of an output that
// LITERT_NVIDIA_DISPATCH_DUMP_IO=top<K> takes for logits: a vocabulary's
// width, not an activation's.
inline constexpr size_t kTopKDumpMinColumns = 65536;

// Which of a step's outputs are state, for the dispatch's dumps
// (LITERT_NVIDIA_DISPATCH_DUMP_IO=top<K> and
// LITERT_NVIDIA_DISPATCH_DUMP_OUTPUTS): an output whose device memory is an
// input's is not what the step computed for its caller. That is an output the
// engine declares an in-place alias of an input (`aliased_input_of_output[i]`
// is not negative; the outputs past the end of the list have no alias),
// wherever it is bound, and an output bound to the device address of one of
// the step's inputs: LiteRT-LM attaches one buffer as a KV cache's input and
// output, whether or not the engine declares the alias.
//
// `input_ptrs` holds the device addresses of the step's inputs and
// `output_ptrs` that of every output, in the outputs' order. A null address
// is no input's.
inline std::vector<bool> ClassifyStateOutputs(
    const std::vector<int>& aliased_input_of_output,
    const std::vector<const void*>& input_ptrs,
    const std::vector<const void*>& output_ptrs) {
  std::vector<bool> state(output_ptrs.size(), false);
  for (size_t i = 0; i < output_ptrs.size(); ++i) {
    state[i] = (i < aliased_input_of_output.size() &&
                aliased_input_of_output[i] >= 0) ||
               (output_ptrs[i] != nullptr &&
                std::find(input_ptrs.begin(), input_ptrs.end(),
                          output_ptrs[i]) != input_ptrs.end());
  }
  return state;
}

// The rows of logits that LITERT_NVIDIA_DISPATCH_DUMP_IO=top<K> records of a
// float output of `bytes` bytes, `element_bytes` per value, whose last
// dimension is `columns`. 0 for an output it leaves out: a state
// (ClassifyStateOutputs; a KV cache of a long context is as wide as a
// vocabulary and hundreds of megabytes), an output narrower than a
// vocabulary, and one whose values are not whole rows.
inline size_t TopKDumpRows(bool state, size_t columns, size_t bytes,
                           size_t element_bytes) {
  if (state || element_bytes == 0 || columns < kTopKDumpMinColumns) {
    return 0;
  }
  const size_t count = bytes / element_bytes;
  if (count < columns || count % columns != 0) {
    return 0;
  }
  return count / columns;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DUMP_OUTPUT_FILTER_H_
