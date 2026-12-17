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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SDPA_TRANSPOSED_KERNEL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SDPA_TRANSPOSED_KERNEL_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_support.h"  // IWYU pragma: export

namespace litert::ml_drift {

// `SupportsFusedSdpaKernels` and the other device and shape checks of the
// fused kernels are declared in `sdpa_transposed_support.h`.

// Maximum total bytes of unpacked INT8 K/V cache buffers memoized across
// KV-shared `odml.sdpa_transposed` layers within a single `GpuModelBuilder`.
// Beyond this budget, additional distinct caches fall back to per-layer
// unpacking so the memory planner can alias their transient buffers.
inline constexpr uint64_t kMaxMobileUnpackedInt4KvCacheBytes = 64ull << 20;
inline constexpr uint64_t kMaxDesktopUnpackedInt4KvCacheBytes = 256ull << 20;

// Returns the unpacked INT8 K/V memoization byte budget for `gpu_info` (64 MiB
// on mobile GPUs, 256 MiB on desktop GPUs, clamped to the device's max memory
// allocation size when reported).
uint64_t UnpackedInt4KvCacheBudgetBytes(const ::ml_drift::GpuInfo& gpu_info);

// Memoization key and entry for deduplicating `unpack_int4_kv_cache` ops across
// `odml.sdpa_transposed` layers that share the exact same packed INT4 KV cache
// tensors and active-slot runtime bound within a single `GpuModelBuilder`.
struct UnpackedInt4KvCacheKey {
  uint32_t k_id = 0;
  uint32_t v_id = 0;
  uint32_t param_id = 0;
  bool bound_by_params = false;
  int param_index = 0;

  friend bool operator==(const UnpackedInt4KvCacheKey&,
                         const UnpackedInt4KvCacheKey&) = default;

  template <typename H>
  friend H AbslHashValue(H h, const UnpackedInt4KvCacheKey& key) {
    return H::combine(std::move(h), key.k_id, key.v_id, key.param_id,
                      key.bound_by_params, key.param_index);
  }
};

struct UnpackedInt4KvCachePair {
  ::ml_drift::GpuModelBuilder::TensorHandle k;
  ::ml_drift::GpuModelBuilder::TensorHandle v;
};

// Per-builder memoization state for unpacked INT8 K/V cache pairs, bounded by
// `UnpackedInt4KvCacheBudgetBytes` (or `max_bytes_override` when set).
// Callers reusing an op selector across builders must call `Clear()` (via
// `LiteRtOpSelector::Reset()`) before each new builder. A new builder can
// reuse the address of the previous one, so `active_builder` alone does not
// identify it. `BuildSdpaTransposedGpuGraph` also compares cached tensor
// handles with `model_builder->GetTensor()`, but that check is best effort: it
// misses a new builder that holds tensors with the same IDs, descriptors, and
// shapes.
// TODO(b/585686521): Key by a monotonic builder ID (or store this cache on
// `GpuModelBuilder`) once ML Drift exposes a per-builder identity.
struct UnpackedInt4KvCache {
  absl::flat_hash_map<UnpackedInt4KvCacheKey, UnpackedInt4KvCachePair> entries;
  uint64_t cached_bytes = 0;
  const ::ml_drift::GpuModelBuilder* active_builder = nullptr;
  std::optional<uint64_t> max_bytes_override;

  void Clear() {
    entries.clear();
    cached_bytes = 0;
    active_builder = nullptr;
  }
};

// Builds `odml.sdpa_transposed` as a fused Flash-Attention kernel when one
// applies, otherwise as the decomposed BatchedMatMul + Softmax graph.
// `max_decomposed_score_bytes` is the score tensor budget of the decomposed
// prefill graph on backends without the MMA prefill kernel (see
// `UsesWorkGroupFlashPrefill`); tests lower it to run small prefill shapes on
// the work-group Flash kernel.
// `max_decomposed_score_chunk_bytes` bounds the score tensor that the
// decomposed graph materializes at once (see
// `kMaxDecomposedSdpaScoreChunkBytes`); on OpenCL and WebGPU, scores within
// `max_decomposed_score_bytes` are not split (see
// `DecomposedSdpaScoreChunkBudget`). Tests lower both to split small shapes
// into chunks.
absl::Status BuildSdpaTransposedGpuGraph(
    const std::vector<uint32_t>& input_ids, uint32_t output_id,
    const SdpaTransposedAttributes& attr,
    ::ml_drift::GpuModelBuilder* model_builder,
    uint64_t max_decomposed_score_bytes = kMaxDecomposedSdpaScoreBytes,
    uint64_t max_decomposed_score_chunk_bytes =
        kMaxDecomposedSdpaScoreChunkBytes,
    UnpackedInt4KvCache* unpacked_int4_kv_cache = nullptr);

absl::Status CreateSdpaTransposedFromNode(
    const std::vector<::ml_drift::Value*>& inputs,
    const std::vector<::ml_drift::Value*>& outputs,
    const ::ml_drift::Node& node, ::ml_drift::GpuModelBuilder* model_builder,
    UnpackedInt4KvCache* unpacked_int4_kv_cache = nullptr);

absl::Status CreateSdpaTransposedFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder,
    UnpackedInt4KvCache* unpacked_int4_kv_cache = nullptr);

// Creates an operation that unpacks the packed INT4 K and V caches written by
// `odml.cache_update` (`src_k` [1, H, S, D / 2] and `src_v` [1, H, D / 2, S]
// kUint8 BUFFER tensors, two nibbles + 8 per byte) into INT8 caches (`dst_k`
// [1, H, S, D] and `dst_v` [1, H, D, S] kUint8 BUFFER tensors, values + 128) in
// the `kOSpatialIOGroupO4I4` / `kOSpatialIOGroupI4O4` layouts read by
// `FullyConnectedInt8ExternalWeights`. If `params` is set, only the slots below
// the number of valid slots `params[param_index]`, rounded up to
// `ConvRuntimeCheckDesc::kChannelsAlignment`, are unpacked, or the first
// `empty_end_tokens` slots if `params[param_index] <= 0`.
std::unique_ptr<::ml_drift::GPUOperation> CreateUnpackInt4KvCacheToInt8(
    const ::ml_drift::TensorDescriptor& src_k,
    const ::ml_drift::TensorDescriptor& src_v,
    const ::ml_drift::TensorDescriptor& dst_k,
    const ::ml_drift::TensorDescriptor& dst_v,
    const ::ml_drift::TensorDescriptor* params, int param_index,
    int empty_end_tokens);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SDPA_TRANSPOSED_KERNEL_H_
