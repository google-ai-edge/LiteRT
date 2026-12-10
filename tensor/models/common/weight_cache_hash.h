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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_CACHE_HASH_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_CACHE_HASH_H_

// Shared deterministic FNV-1a fingerprinting for on-disk weight caches across
// XNNPACK (`.xnwc`) and ML Drift (`.weights`). When constant weight buffers
// expose `HasDeterministicRawHash()` (e.g. `LazyGgufMatrixBuffer`,
// `LazyPermutedBlockwiseBuffer`, `LazyConcatBuffer`), hashing samples raw
// mmap'd checkpoint bytes without materializing or unpacking weights.

#include <cstdint>

#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/internal/tensor_hash.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common::weight_cache_internal {

using ::litert::tensor::graph::hash_internal::FnvMixScalar;
// Re-exported for weight cache key/token builders.
using ::litert::tensor::graph::hash_internal::FnvMixString;
using ::litert::tensor::graph::hash_internal::kFnvOffsetBasis;

// Mixes `layout` and all constant weights reachable from `output_handles` into
// `*h`. Constant weights are hashed both sorted by name (for stable
// checkpoint-wide coverage) and in op-traversal order (to catch unnamed
// constant biases and op/weight-binding changes).
void HashDecoderLayoutAndWeights(const DecoderLayout& layout,
                                 absl::Span<const TensorHandle> output_handles,
                                 uint64_t* h);

}  // namespace litert::tensor::models::common::weight_cache_internal

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_WEIGHT_CACHE_HASH_H_
