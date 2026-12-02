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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_IN_PLACE_STATE_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_IN_PLACE_STATE_H_

#include <cstddef>
#include <utility>
#include <vector>

namespace litert::nvidia {

// Whether an output is bound in place of the input that the engine's compiler
// marked it as written over (cache_layout.h, InPlaceStateInput): the runtime
// gave the output that input's buffer, all of it and no more, and none of the
// step's other inputs lies in it. A plugin of the engine then updates the
// buffer where it is, and the output needs no buffer of its own.
//
// `inputs` holds the step's input memory, [address, bytes) per input, and
// `input` the marked input: -1 for an output without a mark. An output in
// other memory than its input's, or in part of it, or in memory that a third
// tensor shares, is not in place: the caller treats it as any other output.
inline bool BoundInPlaceOfInput(
    const std::vector<std::pair<void*, size_t>>& inputs, int input,
    const void* output, size_t bytes) {
  if (input < 0 || static_cast<size_t>(input) >= inputs.size() ||
      output == nullptr || bytes == 0 || inputs[input].first != output ||
      inputs[input].second != bytes) {
    return false;
  }
  const auto* begin = static_cast<const char*>(output);
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto* other = static_cast<const char*>(inputs[i].first);
    if (i != static_cast<size_t>(input) && other != nullptr &&
        inputs[i].second != 0 && other < begin + bytes &&
        begin < other + inputs[i].second) {
      return false;
    }
  }
  return true;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_IN_PLACE_STATE_H_
