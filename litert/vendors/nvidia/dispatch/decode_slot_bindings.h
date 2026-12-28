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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DECODE_SLOT_BINDINGS_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DECODE_SLOT_BINDINGS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/vendors/nvidia/dispatch/cuda_buffer_host_cache.h"
#include "litert/vendors/nvidia/dispatch/in_place_state.h"

// The bookkeeping of decode_slots_c_api.h that needs no device: which buffers
// can be a slot, what a slot is bound to, and which slots a step may name.

namespace litert::nvidia {

// The slots of a handle are numbered 0 to kMaxDecodeSlots - 1; a step takes
// up to that many (the largest batched engine the compiler builds).
inline constexpr int32_t kMaxDecodeSlots = 8;

// A status and, when it is not kLiteRtStatusOk, why.
struct DecodeSlotStatus {
  LiteRtStatus status = kLiteRtStatusOk;
  std::string message;

  bool ok() const { return status == kLiteRtStatusOk; }
};

// One input or output of a decode step's invocation, as the dispatch has it.
struct DecodeSlotIo {
  void* device = nullptr;  // its device address
  size_t bytes = 0;
  // A CUDA tensor buffer of the dispatch library, bound where it is: not a
  // host buffer the invocation stages on the device.
  bool direct_cuda = false;
  // The engine keeps the tensor as FP32 (asked of an output only).
  bool float32 = false;
};

// What a slot is bound to: the device addresses of the decode step's inputs
// and outputs, in the engine's order, and their sizes.
struct DecodeSlotBinding {
  std::vector<void*> inputs;
  std::vector<void*> outputs;
  std::vector<size_t> input_bytes;
  std::vector<size_t> output_bytes;
};

// Whether the buffers of a decode step's invocation can be a slot's.
// `aliased_input_of_output[i]` is the input the engine itself updates in
// place as output i (a KV cache of TensorRT's own), or -1;
// `in_place_input_of_output[i]` the input that the compiler marked output i
// as a plugin's update of (cache_layout.h, InPlaceStateInput: the caches the
// CUDA plugins write, the recurrent states), or -1.
//
// A slot's step runs in a batched engine beside the other slots' steps, on
// the addresses bound here and nothing else, so the buffers must be the ones
// an invocation would bind as they are:
//  - every buffer is on the device (an invocation stages a host buffer and
//    copies it);
//  - a cache the engine updates in place has its input's buffer as its output,
//    all of it and no other input's memory (an invocation copies the input
//    over first when the output has another buffer);
//  - an output that shares memory with an input is a plugin's update of that
//    very input, bound to all of its buffer and to no other input's memory
//    (in_place_state.h, as an invocation decides it: any other shared output
//    is staged in a buffer of the invocation's own and copied back);
//  - such an update is no FP32 state (a recurrent state, which moves on at
//    every run, where a cache step writes the same row whatever ran before:
//    the dispatch runs a step of those once and never ahead, and their
//    batched steps are not supported here);
//  - no two outputs share memory.
inline DecodeSlotStatus CheckDecodeSlotIo(
    const std::vector<DecodeSlotIo>& inputs,
    const std::vector<DecodeSlotIo>& outputs,
    const std::vector<int>& aliased_input_of_output,
    const std::vector<int>& in_place_input_of_output) {
  const auto refuse = [](std::string message) {
    return DecodeSlotStatus{kLiteRtStatusErrorUnsupported, std::move(message)};
  };
  std::vector<std::pair<void*, size_t>> input_ranges;
  input_ranges.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i].direct_cuda || inputs[i].device == nullptr ||
        inputs[i].bytes == 0) {
      return refuse("input " + std::to_string(i) +
                    " is not a CUDA tensor buffer");
    }
    input_ranges.emplace_back(inputs[i].device, inputs[i].bytes);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (!outputs[i].direct_cuda || outputs[i].device == nullptr ||
        outputs[i].bytes == 0) {
      return refuse("output " + std::to_string(i) +
                    " is not a CUDA tensor buffer");
    }
    for (size_t j = 0; j < i; ++j) {
      if (ByteRangesOverlap(outputs[i].device, outputs[i].bytes,
                            outputs[j].device, outputs[j].bytes)) {
        return refuse("output " + std::to_string(i) +
                      " shares memory with output " + std::to_string(j));
      }
    }
    const int aliased =
        i < aliased_input_of_output.size() ? aliased_input_of_output[i] : -1;
    if (aliased >= 0) {
      // As for a plugin's update below: the input's buffer, all of it, and
      // no third tensor in it.
      if (!BoundInPlaceOfInput(input_ranges, aliased, outputs[i].device,
                               outputs[i].bytes)) {
        return refuse("output " + std::to_string(i) +
                      " is a cache updated in place of input " +
                      std::to_string(aliased) +
                      ", but is not bound to that input's buffer, all of it "
                      "and no other input's");
      }
      continue;
    }
    const int in_place =
        i < in_place_input_of_output.size() ? in_place_input_of_output[i] : -1;
    switch (ClassifySharedOutput(input_ranges, in_place, outputs[i].device,
                                 outputs[i].bytes)) {
      case SharedOutputDisposition::kNotShared:
        break;
      case SharedOutputDisposition::kInPlace:
        if (outputs[i].float32) {
          return refuse("output " + std::to_string(i) +
                        " is an FP32 state rewritten in place of input " +
                        std::to_string(in_place));
        }
        break;
      case SharedOutputDisposition::kStagedFallback:
        return refuse("output " + std::to_string(i) +
                      " shares memory with an input that it is not a "
                      "plugin's in-place update of");
    }
  }
  return {};
}

inline DecodeSlotBinding MakeDecodeSlotBinding(
    const std::vector<DecodeSlotIo>& inputs,
    const std::vector<DecodeSlotIo>& outputs) {
  DecodeSlotBinding binding;
  binding.inputs.reserve(inputs.size());
  binding.input_bytes.reserve(inputs.size());
  for (const DecodeSlotIo& io : inputs) {
    binding.inputs.push_back(io.device);
    binding.input_bytes.push_back(io.bytes);
  }
  binding.outputs.reserve(outputs.size());
  binding.output_bytes.reserve(outputs.size());
  for (const DecodeSlotIo& io : outputs) {
    binding.outputs.push_back(io.device);
    binding.output_bytes.push_back(io.bytes);
  }
  return binding;
}

// The slots of one handle. Not thread-safe: the handle's lock guards it.
class DecodeSlotBindings {
 public:
  static bool ValidSlot(int32_t slot) {
    return slot >= 0 && slot < kMaxDecodeSlots;
  }

  // BindNext: `slot` awaits the invocation that binds it. What an earlier
  // attempt left (its outcome) is forgotten; what the slot is bound to stays.
  DecodeSlotStatus Arm(int32_t slot) {
    if (!ValidSlot(slot)) return BadSlot(slot);
    slots_[slot].attempt = Attempt::kArmed;
    slots_[slot].refusal = {};
    return {};
  }

  // Whether the armed invocation's buffers can become the slot's beside the
  // other slots' buffers. Not when the slots would share memory that one of
  // them writes: an output of either with any buffer of the other. (Inputs
  // that no slot writes may be shared.) What the slot itself is bound to does
  // not count: the binding replaces it.
  DecodeSlotStatus CheckBind(int32_t slot,
                             const DecodeSlotBinding& binding) const {
    if (!ValidSlot(slot)) return BadSlot(slot);
    if (binding.inputs.size() != binding.input_bytes.size() ||
        binding.outputs.size() != binding.output_bytes.size()) {
      return {kLiteRtStatusErrorInvalidArgument,
              "a binding without its buffers' sizes"};
    }
    for (int32_t other = 0; other < kMaxDecodeSlots; ++other) {
      if (other == slot || !slots_[other].bound) continue;
      if (WritesInto(binding, slots_[other].binding) ||
          WritesInto(slots_[other].binding, binding)) {
        return {kLiteRtStatusErrorUnsupported,
                "slot " + std::to_string(slot) +
                    " shares memory that a step writes with slot " +
                    std::to_string(other)};
      }
    }
    return {};
  }

  // The armed invocation's buffers become the slot's, replacing what it was
  // bound to. Refused as CheckBind says, the slot staying as it was.
  DecodeSlotStatus Bind(int32_t slot, DecodeSlotBinding binding) {
    if (!ValidSlot(slot)) return BadSlot(slot);
    if (DecodeSlotStatus checked = CheckBind(slot, binding); !checked.ok()) {
      return Refuse(slot, std::move(checked));
    }
    slots_[slot].binding = std::move(binding);
    slots_[slot].bound = true;
    slots_[slot].attempt = Attempt::kBound;
    slots_[slot].refusal = {};
    return {};
  }

  // The armed invocation did not bind the slot: `why`, which is returned.
  DecodeSlotStatus Refuse(int32_t slot, DecodeSlotStatus why) {
    if (!ValidSlot(slot)) return BadSlot(slot);
    if (why.ok()) why.status = kLiteRtStatusErrorUnknown;
    slots_[slot].attempt = Attempt::kRefused;
    slots_[slot].refusal = why;
    return why;
  }

  // Bound: what became of the last Arm of `slot`.
  DecodeSlotStatus Outcome(int32_t slot) const {
    if (!ValidSlot(slot)) return BadSlot(slot);
    switch (slots_[slot].attempt) {
      case Attempt::kBound:
        return {};
      case Attempt::kRefused:
        return slots_[slot].refusal;
      case Attempt::kArmed:
        return {kLiteRtStatusErrorFailedPrecondition,
                "the armed thread invoked no decode step for slot " +
                    std::to_string(slot)};
      case Attempt::kNone:
        break;
    }
    return {kLiteRtStatusErrorFailedPrecondition,
            "slot " + std::to_string(slot) + " was not armed"};
  }

  bool bound(int32_t slot) const {
    return ValidSlot(slot) && slots_[slot].bound;
  }

  int32_t bound_count() const {
    int32_t count = 0;
    for (const Slot& slot : slots_) count += slot.bound ? 1 : 0;
    return count;
  }

  // What `slot` is bound to; null when it is not bound.
  const DecodeSlotBinding* binding(int32_t slot) const {
    return bound(slot) ? &slots_[slot].binding : nullptr;
  }

  // Whether a step may name `slot_ids`: 1 to kMaxDecodeSlots slot numbers,
  // ascending (so each at most once), all bound.
  DecodeSlotStatus CheckStep(const int32_t* slot_ids, int32_t count) const {
    if (slot_ids == nullptr || count < 1 || count > kMaxDecodeSlots) {
      return {
          kLiteRtStatusErrorInvalidArgument,
          "a step takes 1 to " + std::to_string(kMaxDecodeSlots) + " slots"};
    }
    for (int32_t i = 0; i < count; ++i) {
      if (!ValidSlot(slot_ids[i])) return BadSlot(slot_ids[i]);
      if (i > 0 && slot_ids[i] <= slot_ids[i - 1]) {
        return {kLiteRtStatusErrorInvalidArgument,
                "the slots of a step are not ascending"};
      }
    }
    for (int32_t i = 0; i < count; ++i) {
      if (!slots_[slot_ids[i]].bound) {
        return {kLiteRtStatusErrorFailedPrecondition,
                "slot " + std::to_string(slot_ids[i]) + " is not bound"};
      }
    }
    return {};
  }

 private:
  enum class Attempt { kNone, kArmed, kBound, kRefused };

  struct Slot {
    bool bound = false;
    DecodeSlotBinding binding;
    // The last Arm and what became of it.
    Attempt attempt = Attempt::kNone;
    DecodeSlotStatus refusal;
  };

  static DecodeSlotStatus BadSlot(int32_t slot) {
    return {kLiteRtStatusErrorInvalidArgument,
            "slot " + std::to_string(slot) + " is not one of 0 to " +
                std::to_string(kMaxDecodeSlots - 1)};
  }

  // Whether an output of `writer` shares memory with a buffer of `other`.
  static bool WritesInto(const DecodeSlotBinding& writer,
                         const DecodeSlotBinding& other) {
    for (size_t i = 0; i < writer.outputs.size(); ++i) {
      for (size_t j = 0; j < other.inputs.size(); ++j) {
        if (ByteRangesOverlap(writer.outputs[i], writer.output_bytes[i],
                              other.inputs[j], other.input_bytes[j])) {
          return true;
        }
      }
      for (size_t j = 0; j < other.outputs.size(); ++j) {
        if (ByteRangesOverlap(writer.outputs[i], writer.output_bytes[i],
                              other.outputs[j], other.output_bytes[j])) {
          return true;
        }
      }
    }
    return false;
  }

  std::array<Slot, kMaxDecodeSlots> slots_;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DECODE_SLOT_BINDINGS_H_
