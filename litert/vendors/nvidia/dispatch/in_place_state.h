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
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace litert::nvidia {

// Static minimum byte size of an engine tensor from its shape and element
// byte width, or 0 when dynamic (negative dim), empty rank, or sub-byte.
inline size_t EngineTensorMinBytes(const int64_t* dims, int nb_dims,
                                   size_t element_bytes) {
  if (dims == nullptr || nb_dims <= 0 || element_bytes == 0) {
    return 0;
  }
  size_t elements = 1;
  for (int i = 0; i < nb_dims; ++i) {
    if (dims[i] < 0) {
      return 0;
    }
    const size_t dim = static_cast<size_t>(dims[i]);
    if (dim != 0 && elements > std::numeric_limits<size_t>::max() / dim) {
      return 0;
    }
    elements *= dim;
  }
  if (elements > std::numeric_limits<size_t>::max() / element_bytes) {
    return 0;
  }
  return elements * element_bytes;
}

// Whether a registered tensor-buffer record of `record_bytes` covers an engine
// tensor requiring `engine_tensor_bytes` bytes (0 means dynamic/unchecked).
inline bool TensorBufferRecordFitsEngineTensor(size_t record_bytes,
                                               size_t engine_tensor_bytes) {
  return engine_tensor_bytes == 0 || record_bytes >= engine_tensor_bytes;
}

inline std::string FormatUndersizedTensorBufferError(
    std::string_view direction, std::string_view tensor_name,
    size_t record_bytes, size_t engine_tensor_bytes) {
  return std::string(direction) +
         " tensor buffer is smaller than NVIDIA engine tensor " +
         std::string(tensor_name) + ": record has " +
         std::to_string(record_bytes) + " bytes, engine expects at least " +
         std::to_string(engine_tensor_bytes) + " bytes";
}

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

// How dispatch handles an output buffer that does not have a TensorRT engine
// alias.
enum class SharedOutputDisposition {
  // Output memory does not overlap any step input (or is 0 bytes).
  kNotShared,
  // Output is bound in place of its compiler-marked input with no overlap.
  kInPlace,
  // Output shares an input's memory without an engine alias or usable in-place
  // mark and must fall back to a separate staged device buffer + copy-back.
  kStagedFallback,
};

inline SharedOutputDisposition ClassifySharedOutput(
    const std::vector<std::pair<void*, size_t>>& inputs, int in_place_input,
    const void* output, size_t bytes) {
  if (output == nullptr || bytes == 0) {
    return SharedOutputDisposition::kNotShared;
  }
  const auto* begin = static_cast<const char*>(output);
  bool shared = false;
  for (const auto& [input_ptr, input_size] : inputs) {
    const auto* input_begin = static_cast<const char*>(input_ptr);
    if (input_begin != nullptr && input_size != 0 &&
        input_begin < begin + bytes && begin < input_begin + input_size) {
      shared = true;
      break;
    }
  }
  if (!shared) {
    return SharedOutputDisposition::kNotShared;
  }
  if (BoundInPlaceOfInput(inputs, in_place_input, output, bytes)) {
    return SharedOutputDisposition::kInPlace;
  }
  return SharedOutputDisposition::kStagedFallback;
}

// ClassifySharedOutput()'s answers for the outputs of one invocation context,
// kept across steps: an answer depends only on the step's input ranges, the
// output's marked input and the output's range, and a decode loop asks for the
// same ones at every step. Addresses are compared, never dereferenced.
class SharedOutputMemo {
 public:
  // Starts a step with these input ranges. Answers computed for other ranges
  // are forgotten.
  void BeginStep(const std::vector<std::pair<void*, size_t>>& inputs) {
    if (inputs_ == inputs) {
      return;
    }
    inputs_ = inputs;
    for (Entry& entry : entries_) {
      entry.valid = false;
    }
  }

  // ClassifySharedOutput(<this step's inputs>, in_place_input, output, bytes)
  // for the output at `index`.
  SharedOutputDisposition Classify(size_t index, int in_place_input,
                                   const void* output, size_t bytes) {
    if (index >= entries_.size()) {
      entries_.resize(index + 1);
    }
    Entry& entry = entries_[index];
    if (entry.valid && entry.in_place_input == in_place_input &&
        entry.output == output && entry.bytes == bytes) {
      return entry.disposition;
    }
    ++computed_;
    entry.valid = true;
    entry.in_place_input = in_place_input;
    entry.output = output;
    entry.bytes = bytes;
    entry.disposition =
        ClassifySharedOutput(inputs_, in_place_input, output, bytes);
    return entry.disposition;
  }

  // Answers computed rather than remembered, for tests.
  uint64_t computed() const { return computed_; }

 private:
  // The answer for one output and the arguments it was computed for.
  struct Entry {
    bool valid = false;
    int in_place_input = -1;
    const void* output = nullptr;
    size_t bytes = 0;
    SharedOutputDisposition disposition = SharedOutputDisposition::kNotShared;
  };

  std::vector<std::pair<void*, size_t>> inputs_;
  std::vector<Entry> entries_;
  uint64_t computed_ = 0;
};

inline std::string FormatStagedStateWarning(std::string_view function_name,
                                            std::string_view output_name,
                                            size_t bytes) {
  return "NVIDIA dispatch " + std::string(function_name) + ": output " +
         std::string(output_name) +
         " shares an input's memory without an engine alias; falling back to "
         "staging in a separate device buffer (" +
         std::to_string(bytes) + " bytes) copied back after each step";
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_IN_PLACE_STATE_H_
