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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_CACHE_LAYOUT_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_CACHE_LAYOUT_H_

#include <stdint.h>

#include "litert/c/litert_layout.h"
#include "litert/c/litert_tensor_buffer_types.h"

#define LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID \
  "nvidia.read_only_value_cache.v1"

// Opaque compilation-option payload. Each name is an underlying TFLite input
// tensor name, not a signature alias. The caller has established that these
// logical [1,H,D,S] tensors share physical [1,H,S,D] buffers with another
// compiled model. The compiler copies the names when the plugin is created.
typedef struct {
  uint32_t num_inputs;
  const char* const* input_names;
} LiteRtNvidiaReadOnlyValueCacheOptions;

#define LITERT_NVIDIA_SHARED_CACHE_INPUTS_ID "nvidia.shared_cache_inputs.v1"

// Opaque compilation-option payload: the underlying TFLite input tensor names
// of the KV caches this model only reads, which another compiled model of the
// process (the producer, compiled with the same settings) keeps in place. The
// compiler stores a listed cache the way it stores the producer's: a float32
// cache as FP16 unless LITERT_NVIDIA_TENSORRT_CACHE_STORAGE=native, so both
// engines read the same bytes. The compiler copies the names when the plugin
// is created.
typedef struct {
  uint32_t num_inputs;
  const char* const* input_names;
} LiteRtNvidiaSharedCacheInputs;

#ifdef __cplusplus
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>

namespace litert::nvidia {

inline constexpr LiteRtTensorBufferType kNvidiaCudaTensorBufferType =
    static_cast<LiteRtTensorBufferType>(
        kLiteRtTensorBufferTypeUserCustomBuffer + 1);

// Engine IO names are already persisted in every bytecode format. This suffix
// makes the private physical layout explicit to dispatch, including AOT hits.
// An output that a plugin writes in place of an input carries the in-place
// mark after this suffix (<name>__litert_value_cache_sd__litert_in_place_of_N),
// so both properties travel together in one name.
inline constexpr char kTransposedValueCacheSuffix[] = "__litert_value_cache_sd";

// An engine output that one of the engine's plugins writes over one of the
// engine's inputs when the runtime binds both to one buffer: a recurrent
// state, a quantized cache. Its name ends in this suffix and the index of
// that input among the engine's inputs. The compiler vouches that the input
// has no other reader in the engine and that the plugin takes both tensors as
// they are bound. TensorRT knows nothing of it (the output is no engine
// alias), so dispatch gives an unmarked output that shares an input's memory
// a buffer of its own and copies it back after every step. Like the suffix
// above, the mark travels in the names that every bytecode format persists.
inline constexpr char kInPlaceStateSuffix[] = "__litert_in_place_of_";

// The name of such an output of the engine: `name` and the mark.
inline std::string InPlaceStateOutputName(std::string_view name, int input) {
  return std::string(name) + kInPlaceStateSuffix + std::to_string(input);
}

// The engine input that a name marks its output as written in place of, or
// -1 for a name without the mark.
inline int InPlaceStateInput(std::string_view name) {
  constexpr std::string_view suffix = kInPlaceStateSuffix;
  const size_t at = name.rfind(suffix);
  if (at == std::string_view::npos) {
    return -1;
  }
  const std::string_view digits = name.substr(at + suffix.size());
  if (digits.empty() || digits.size() > 6 ||
      (digits.size() > 1 && digits[0] == '0')) {
    return -1;
  }
  int input = 0;
  for (const char digit : digits) {
    if (digit < '0' || digit > '9') {
      return -1;
    }
    input = input * 10 + (digit - '0');
  }
  return input;
}

inline bool IsTransposedValueCacheTensor(std::string_view name) {
  if (InPlaceStateInput(name) >= 0) {
    name = name.substr(0, name.rfind(kInPlaceStateSuffix));
  }
  constexpr std::string_view suffix = kTransposedValueCacheSuffix;
  return name.size() >= suffix.size() &&
         name.substr(name.size() - suffix.size()) == suffix;
}

// An engine input that represents a large 4D BOOL attention mask
// [1, 1, rows, cols] as a compact INT32 [rows + 1, 2] interval-bounds table:
// rows 0..rows-1 hold per-row half-open [lo, hi) visible key intervals, and
// row `rows` holds a 64-bit little-endian fallback device pointer (0 on the
// fast path, or a transient full BOOL device mask when any row has disjoint
// intervals or non-boolean bytes). The logical `cols` dimension travels in the
// engine input name so dispatch validates the caller's BOOL buffer size and
// keeps the mask in host memory on both JIT and AOT paths without changing
// bytecode versions.
inline constexpr char kMaskBoundsSuffix[] = "__litert_mask_bounds_";

inline std::string MaskBoundsInputName(std::string_view name, int32_t cols) {
  return std::string(name) + kMaskBoundsSuffix + std::to_string(cols);
}

// Logical key-column count encoded by `kMaskBoundsSuffix`, or 0 if `name` does
// not carry a valid bounds-mask suffix.
inline int32_t MaskBoundsCols(std::string_view name) {
  constexpr std::string_view suffix = kMaskBoundsSuffix;
  const size_t at = name.rfind(suffix);
  if (at == std::string_view::npos) {
    return 0;
  }
  const std::string_view digits = name.substr(at + suffix.size());
  if (digits.empty() || digits.size() > 10 || digits[0] == '0') {
    return 0;
  }
  uint64_t cols = 0;
  for (const char digit : digits) {
    if (digit < '0' || digit > '9') {
      return 0;
    }
    cols = cols * 10 + static_cast<uint64_t>(digit - '0');
    if (cols > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      return 0;
    }
  }
  return static_cast<int32_t>(cols);
}

inline bool IsMaskBoundsInput(std::string_view name) {
  return MaskBoundsCols(name) > 0;
}

// Logical BOOL mask byte size (`rows * cols`) corresponding to an engine
// bounds-mask tensor of `engine_tensor_bytes` = `(rows + 1) * 2 *
// sizeof(int32_t)`. Returns 0 if `name` is not a bounds-mask input or
// `engine_tensor_bytes` is invalid / overflows `size_t`.
inline size_t MaskBoundsLogicalBytes(std::string_view name,
                                     size_t engine_tensor_bytes) {
  const int32_t cols = MaskBoundsCols(name);
  constexpr size_t kRowBytes = 2 * sizeof(int32_t);
  if (cols <= 0 || engine_tensor_bytes < 2 * kRowBytes ||
      engine_tensor_bytes % kRowBytes != 0) {
    return 0;
  }
  const size_t rows = engine_tensor_bytes / kRowBytes - 1;
  const size_t cols_size = static_cast<size_t>(cols);
  if (rows > std::numeric_limits<size_t>::max() / cols_size) {
    return 0;
  }
  return rows * cols_size;
}

// Packs/unpacks a 64-bit fallback device pointer into/from the trailing two
// int32 entries (row `mask_rows`) of a bounds-mask table in explicit
// little-endian word order.
inline void PackMaskBoundsFallbackPtr(uint64_t ptr_bits,
                                      int32_t* trailing_pair) {
  trailing_pair[0] =
      static_cast<int32_t>(static_cast<uint32_t>(ptr_bits & 0xffffffffULL));
  trailing_pair[1] =
      static_cast<int32_t>(static_cast<uint32_t>(ptr_bits >> 32));
}

inline uint64_t UnpackMaskBoundsFallbackPtr(const int32_t* trailing_pair) {
  const uint64_t lo = static_cast<uint32_t>(trailing_pair[0]);
  const uint64_t hi = static_cast<uint32_t>(trailing_pair[1]);
  return lo | (hi << 32);
}

// Strides are in elements and refer to the model's logical [1,H,D,S] shape.
inline bool GetTransposedValueCacheStrides(const LiteRtLayout& logical_layout,
                                           uint32_t strides[4]) {
  if (strides == nullptr || logical_layout.rank != 4 ||
      logical_layout.dimensions[0] != 1) {
    return false;
  }
  uint64_t product = 1;
  for (int i = 1; i < 4; ++i) {
    const int32_t dimension = logical_layout.dimensions[i];
    if (dimension <= 0 || product > std::numeric_limits<uint32_t>::max() /
                                        static_cast<uint32_t>(dimension)) {
      return false;
    }
    product *= static_cast<uint32_t>(dimension);
  }
  strides[0] = static_cast<uint32_t>(product);
  strides[1] = strides[0] / logical_layout.dimensions[1];
  strides[2] = 1;
  strides[3] = static_cast<uint32_t>(logical_layout.dimensions[2]);
  return true;
}

// The hash of a list of names, 0 for an invalid list.
inline uint64_t HashCacheInputNames(uint32_t num_inputs,
                                    const char* const* input_names) {
  if (num_inputs != 0 && input_names == nullptr) {
    return 0;
  }
  uint64_t hash = 14695981039346656037ULL;
  const auto append = [&hash](uint8_t byte) {
    hash = (hash ^ byte) * 1099511628211ULL;
  };
  for (uint32_t i = 0; i < num_inputs; ++i) {
    const char* name = input_names[i];
    if (name == nullptr || name[0] == '\0') {
      return 0;
    }
    for (; *name != '\0'; ++name) {
      append(static_cast<uint8_t>(*name));
    }
    append(0);  // Names cannot contain embedded NUL, so boundaries are unique.
  }
  return hash;
}

// Use as OpaqueOptions::SetHash() so LiteRT's outer compilation cache also
// distinguishes the contract. Sort names for order-independent cache reuse;
// an unsorted list is still correct but can cause an extra cache miss.
inline uint64_t HashReadOnlyValueCacheOptions(const void* payload) {
  const auto* options =
      static_cast<const LiteRtNvidiaReadOnlyValueCacheOptions*>(payload);
  return options == nullptr
             ? 0
             : HashCacheInputNames(options->num_inputs, options->input_names);
}

// The same for LiteRtNvidiaSharedCacheInputs.
inline uint64_t HashSharedCacheInputs(const void* payload) {
  const auto* options =
      static_cast<const LiteRtNvidiaSharedCacheInputs*>(payload);
  return options == nullptr
             ? 0
             : HashCacheInputNames(options->num_inputs, options->input_names);
}

}  // namespace litert::nvidia
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_CACHE_LAYOUT_H_
