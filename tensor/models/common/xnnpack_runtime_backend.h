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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_XNNPACK_RUNTIME_BACKEND_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_XNNPACK_RUNTIME_BACKEND_H_

// `RuntimeBackend` over the direct XNNPACK runner, for any decoder that
// provides a `ModelTraits`:
//
//   struct MyModelTraits {
//     using Config = ...;
//     static DecoderLayout Layout(const Config&);
//     template <class Tag>
//     static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
//         const Config&, TensorMapping&, int seq_len, int cache_len);
//   };
//
// The pass keeps the whole sequence state on the host (`FlattenInputs` /
// `UnflattenOutputs`), which is the right model for CPU execution.

#if defined(__ANDROID__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

#include "xnnpack.h"  // from @XNNPACK
#include "absl/base/call_once.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/xnnpack/arithmetic.h"  // IWYU pragma: keep
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/backends/xnnpack/utils.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_xnnpack.h"  // IWYU pragma: keep
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "pthreadpool.h"  // from @pthreadpool

namespace litert::tensor::models::common {

struct XnnpackBackendOptions {
  // XNNPACK prefill / general threadpool size; <= 1 runs single-threaded.
  int num_threads = 1;
  // Optional separate threadpool size for single-token decode (`seq_len == 1`).
  // 0 uses `num_threads`. Setting e.g. `num_threads = 8, decode_num_threads =
  // 4` lets compute-bound prefill saturate all performance cores while keeping
  // memory-bound GEMV decode inside the Prime/Big core cluster.
  int decode_num_threads = 0;
  // Optional file path to load/save packed XNNPACK weights across process
  // invocations (`""` = in-memory cache only).
  std::string weight_cache_path;
  // Optional identifier for the model weights when `weight_cache_path` is set;
  // when non-empty, enables pre-Pass-1 disk cache preloading (validated by this
  // token instead of a weight-content hash) so warm starts can serve bufferless
  // weight stubs and skip reading and re-quantizing checkpoint payload bytes.
  std::string weight_cache_model_token;
  // Bucketed KV cache reshaping (binding only the active cache prefix aligned
  // to `kDefaultKvStrideAlignment`) is disabled once a compiled graph has more
  // XNNPACK values than this: the memory planner (`xnn_plan_memory`) is
  // quadratic in the number of values.
  int max_values_for_dynamic_kv_reshape = 16384;
  // When true, releases re-materializable lazy weight buffers and transient
  // `bf16` scale copies after `XnnpackRunner::PrepareRuntime()` finishes
  // packing into `SharedXnnpackState` (caller-owned heap buffers are never
  // zeroed via `MADV_DONTNEED`).
  bool low_memory = false;
};

namespace xnnpack_internal {

class SharedXnnpackState;
class XnnpackCompileWeightSession;

// Computes a 64-bit model & weight compatibility hash over the decoder layout
// and all constant weight/bias tensors reachable from `output_handles`. Used to
// validate disk-backed XNNPACK weight caches across runs.
uint64_t ComputeModelCompatibilityHash(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles);

// Pre-packs constant 2D `FullyConnected` weights reachable from
// `output_handles` into `state->weights_cache()` across up to `num_threads`
// worker threads so cold `XnnpackRunner::PrepareRuntime()` hits O(1) cache
// lookups instead of packing every matrix single-threaded. When `low_memory` is
// true, skips eager upfront scale/fallback materialization across all layers,
// streams weights even when `num_threads <= 1`, and immediately releases each
// single-FC lazy weight buffer once packed into `state->weights_cache()`. When
// `release_streamed_fc_sources` is true and `state` has an openable cold disk
// cache path, packed entries are streamed straight to disk in transient memory
// and single-use non-embedding FC source buffers in `output_handles` are
// replaced with sentinel stubs immediately after packing.
// Aggregate prepacking stats for a single compiled pass (never includes
// tensor names).
struct XnnpackPrepackStats {
  size_t tasks = 0;
  size_t workers = 0;
  bool streamed_to_disk = false;
  int64_t wall_us = 0;
  int64_t sum_us = 0;
  int64_t max_task_us = 0;
  int64_t finish_stream_us = 0;
};

// Aggregate weight-cache stats across `SharedXnnpackState`.
struct XnnpackWeightCacheStats {
  size_t look_up_hits = 0;
  size_t inserts = 0;
  size_t disk_loaded_count = 0;
  uint64_t disk_loaded_bytes = 0;
  int64_t disk_load_us = 0;
  bool preloaded = false;
  size_t disk_saved_entries = 0;
  int64_t disk_save_us = 0;
  int64_t disk_save_join_us = 0;
  // -1 while no background cold-stream flush has completed yet.
  int64_t disk_sync_flush_us = -1;
  // -1 while no background cold-stream flush has completed yet; 0/1 otherwise.
  int disk_sync_succeeded = -1;
};

// Aggregate compile-phase timings for a single XNNPACK pass. When `batch` is
// true, `finish_us` and `total_us` hold the shared batch wall time rather than
// per-pass durations (do not sum them across passes in a batch).
struct XnnpackCompileStats {
  bool batch = false;
  bool used_stubs = false;
  bool retried_without_stubs = false;
  int pass_threads = 1;
  size_t num_values = 0;
  int64_t build_us = 0;
  int64_t prepack_us = 0;
  int64_t create_us = 0;
  int64_t prepare_us = 0;
  int64_t finish_us = 0;
  int64_t total_us = 0;
  XnnpackPrepackStats prepack;
};

// Serializes `compile` and `cache` into a content-free JSON object for
// `ForwardPass::PerformanceReportJson()`.
std::string FormatXnnpackPerformanceReportJson(
    const XnnpackCompileStats& compile, const XnnpackWeightCacheStats& cache);

absl::Status PrepackGraphWeights(absl::Span<const TensorHandle> output_handles,
                                 int num_threads, SharedXnnpackState* state,
                                 bool low_memory = false,
                                 absl::string_view protected_tensor_name = "",
                                 bool release_streamed_fc_sources = false,
                                 XnnpackPrepackStats* stats = nullptr);

// Releases re-materializable lazy host weight payloads and transient `bf16`
// scale caches for packed non-embedding `FullyConnected` weights reachable from
// `output_handles` after `PrepareRuntime()` completes.
void EvictPackedGraphWeights(absl::Span<const TensorHandle> output_handles,
                             SharedXnnpackState* state,
                             absl::string_view protected_tensor_name = "");

// Releases intermediate `Operation` producers and `consumers` links reachable
// from `output_handles` once `XnnpackRunner::Create` has lowered the graph into
// an XNNPACK runtime, keeping leaf input/output `TensorGroup` identities and
// constant weight buffers intact while freeing host graph metadata.
void DetachCompiledGraphProducers(
    absl::Span<const TensorHandle> output_handles);

// Shared XNNPACK weight cache and activation workspace across all compiled
// passes (e.g. `prefill_pass_` and `decode_pass_`) of a single
// `XnnpackRuntimeBackend`.
//
// XNNPACK's built-in `xnn_internal_weights_cache_look_up` is a stub that always
// returns `XNN_CACHE_NOT_FOUND`, which forces every subsequent signature to
// re-pack all weights into temporary scratch memory before deduplicating them
// by hashing the packed bytes in `look_up_or_insert`, and once finalized cannot
// accept new insertions without invalidating existing pointers.
// `SharedXnnpackState` implements `xnn_weights_cache_provider` directly with an
// O(1) `(seed, kernel, bias, fingerprint_id)` lookup table and stable 64-byte
// aligned heap buffers per packed weight entry, so subsequent passes resolve
// already-packed weights in `LookUp` without re-packing and existing pointers
// never move when new passes are compiled.
class SharedXnnpackState {
 public:
  // ABA-free identity for a constant weight or bias tensor.
  // - When `has_deterministic_content` is true (lazy buffers implementing
  //   `HasDeterministicRawHash()`), keyed by immutable content hash + name +
  //   dtype + 2-D shape so identity survives eviction,
  //   `ReleaseLoadedWeightsIfCached()` reloads, and allocator address reuse.
  // - Otherwise, keyed by process-unique monotonic `Buffer::id()` and
  //   `Quantization::id()` (never reused after destruction).
  struct WeightIdentity {
    bool has_deterministic_content = false;
    uint64_t buffer_id = 0;
    uint64_t quantization_id = 0;
    uint64_t content_hash = 0;
    std::string name;
    Type type = Type::kUnknown;
    size_t rows = 0;
    size_t cols = 0;

    bool empty() const { return !has_deterministic_content && buffer_id == 0; }

    friend bool operator==(const WeightIdentity& lhs,
                           const WeightIdentity& rhs) {
      return std::tie(lhs.has_deterministic_content, lhs.buffer_id,
                      lhs.quantization_id, lhs.content_hash, lhs.name, lhs.type,
                      lhs.rows, lhs.cols) ==
             std::tie(rhs.has_deterministic_content, rhs.buffer_id,
                      rhs.quantization_id, rhs.content_hash, rhs.name, rhs.type,
                      rhs.rows, rhs.cols);
    }
    template <typename H>
    friend H AbslHashValue(H h, const WeightIdentity& id) {
      return H::combine(std::move(h), id.has_deterministic_content,
                        id.buffer_id, id.quantization_id, id.content_hash,
                        id.name, id.type, id.rows, id.cols);
    }
  };

  struct PrepackedFcKey {
    WeightIdentity weight;
    std::optional<WeightIdentity> bias;
    Type input_type = Type::kUnknown;
    Type output_type = Type::kUnknown;
    size_t rows = 0;
    size_t cols = 0;
    FusedActivation activation = FusedActivation::kActNone;
    bool asymmetric_quantize_inputs = false;
    FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault;

    friend bool operator==(const PrepackedFcKey& lhs,
                           const PrepackedFcKey& rhs) {
      return std::tie(lhs.weight, lhs.bias, lhs.input_type, lhs.output_type,
                      lhs.rows, lhs.cols, lhs.activation,
                      lhs.asymmetric_quantize_inputs, lhs.weights_format) ==
             std::tie(rhs.weight, rhs.bias, rhs.input_type, rhs.output_type,
                      rhs.rows, rhs.cols, rhs.activation,
                      rhs.asymmetric_quantize_inputs, rhs.weights_format);
    }
    template <typename H>
    friend H AbslHashValue(H h, const PrepackedFcKey& k) {
      return H::combine(std::move(h), k.weight, k.bias, k.input_type,
                        k.output_type, k.rows, k.cols, k.activation,
                        k.asymmetric_quantize_inputs, k.weights_format);
    }
  };

  struct SourceCacheKey {
    uint32_t seed = 0;
    WeightIdentity weight;
    uint64_t kernel_content_hash = 0;
    std::optional<WeightIdentity> bias;
    uint64_t bias_content_hash = 0;
    uint32_t fingerprint_id = 0;

    friend bool operator==(const SourceCacheKey& lhs,
                           const SourceCacheKey& rhs) {
      return std::tie(lhs.seed, lhs.weight, lhs.kernel_content_hash, lhs.bias,
                      lhs.bias_content_hash, lhs.fingerprint_id) ==
             std::tie(rhs.seed, rhs.weight, rhs.kernel_content_hash, rhs.bias,
                      rhs.bias_content_hash, rhs.fingerprint_id);
    }
    template <typename H>
    friend H AbslHashValue(H h, const SourceCacheKey& k) {
      return H::combine(std::move(h), k.seed, k.weight, k.kernel_content_hash,
                        k.bias, k.bias_content_hash, k.fingerprint_id);
    }
  };

  // Pins the invoking thread to the detected performance-core mask on Android
  // and Windows heterogeneous CPUs when `num_threads` fits within the
  // performance cluster (and disables Windows thread EcoQoS), restoring the
  // previous affinity / CPU set on destruction. No-op elsewhere.
  class ScopedPerfCorePin {
   public:
    ScopedPerfCorePin(const SharedXnnpackState* state, int num_threads);
    ~ScopedPerfCorePin();
    ScopedPerfCorePin(const ScopedPerfCorePin&) = delete;
    ScopedPerfCorePin& operator=(const ScopedPerfCorePin&) = delete;

   private:
#if defined(__ANDROID__)
    bool restore_ = false;
    cpu_set_t prev_mask_{};
#elif defined(_WIN32)
    bool restore_ = false;
    std::vector<uint32_t> prev_cpu_sets_;
#endif
  };

  static constexpr int kDefaultKvStrideAlignment = 64;

  static WeightIdentity MakeWeightIdentity(
      const graph::TensorInformation& info);

  explicit SharedXnnpackState(
      std::string weight_cache_path = "",
      int kv_stride_alignment = kDefaultKvStrideAlignment,
      std::string weight_cache_model_token = "");

  SharedXnnpackState(const SharedXnnpackState&) = delete;
  SharedXnnpackState& operator=(const SharedXnnpackState&) = delete;

  ~SharedXnnpackState();

  int KvStride(int len, int cap) const;

  absl::Status EnsureInitialized();

  void SetFinalized(bool finalized);
  bool is_finalized() const;
  void SetRecordingPassOrder(bool recording);
  bool HasPreloadedDiskCache() const;
  bool AreWeightStubsDisabled() const;
  bool NeedsModelHash() const;
  bool ContainsKernel(const void* kernel) const;
  bool ContainsSourceWeight(const WeightIdentity& weight) const;
  bool ContainsPrepackedFc(const PrepackedFcKey& key) const;

  void PrepareWeightCacheForModel(uint64_t model_hash);
  // Whether packed weights can be streamed to the disk weight cache while the
  // first (cold) pass is packed.
  bool CanStreamColdDiskCache() const;
  // Starts streaming packed weights to a temporary cache file. Returns false
  // if streaming is unavailable or the file can't be created.
  bool BeginColdDiskCacheStream();
  // Appends the packed entry at `offset` (whose packed bytes are `payload`) to
  // the cold stream. Returns false if the entry can't be persisted or the
  // write fails.
  bool FlushColdStreamEntry(size_t offset, const std::byte* payload);
  // Completes the cold stream and renames the temporary file into place.
  // Returns true on success, and also when nothing was streamed
  // (`entry_count == 0`) without a write failure.
  bool FinishColdDiskCacheStream();
  // Discards the cold stream and deletes its temporary file.
  void AbortColdDiskCacheStream();
  const void* RegisterWeightAlias(absl::string_view name,
                                  const std::shared_ptr<Buffer>& buffer);
  // Removes a transient raw-pointer alias registered by `RegisterWeightAlias`
  // before the backing host buffer is freed so recycled heap addresses cannot
  // resolve through stale aliases.
  void UnregisterWeightAlias(const void* data_ptr, const Buffer* buffer_owner);
  // Drops raw-pointer cache entries for a host weight buffer before its
  // materialized payload is evicted, so recycled heap addresses cannot hit
  // stale packed weights.
  void InvalidateEvictedPointer(const void* data_ptr);
  // Returns the 1-byte sentinel buffer that stands in for the released source
  // buffer of the streamed weight `name`. Returns `nullptr` when `name` is
  // empty or `min_packed_bytes == 0`.
  std::shared_ptr<Buffer> GetOrCreateSentinelBuffer(absl::string_view name,
                                                    uint64_t min_packed_bytes);
  // Loads the disk weight cache before the first pass is built when a
  // `weight_cache_model_token` is set, validating it by token (and
  // architecture) rather than by a weight-content model hash, and exposes the
  // names of the cached weights via `HasPreloadedWeight`.
  void PreloadWeightCache();
  // True when `name` (an exact packed weight name or a component of a fused
  // `a+b+...` packed weight) was preloaded from disk and bufferless weight
  // stubs are currently allowed.
  bool HasPreloadedWeight(absl::string_view name) const;
  // True when a packed weight named exactly `name` is cached.
  bool HasCachedWeightExact(absl::string_view name) const;
  // True when `name` is a component of a cached fused `a+b+...` weight.
  bool HasCachedFusedComponent(absl::string_view name) const;
  void RegisterSubgraphWeightAliases(
      absl::Span<const TensorHandle> output_handles,
      bool skip_unmaterialized = false, bool clear_existing = true);
  // Attaches 1-byte sentinel buffers to bufferless leaf weight stubs reachable
  // from `output_handles` (excluding `input_handles`) whose packed weights are
  // already cached. Returns false if any bufferless leaf weight is not cached
  // (or, when `allow_sentinels` is false, if any bufferless leaf weight remains
  // at all) so the caller can fall back to a full weight load.
  bool AttachSentinelsForCachedWeights(
      absl::Span<const TensorHandle> output_handles,
      absl::Span<const TensorHandle> input_handles, bool allow_sentinels);
  // Replaces eligible 2-D `FullyConnected` weight operands in `output_handles`
  // whose packed entries are already loaded from disk with fresh 1-byte
  // sentinel weight handles (plus stub blockwise quantizations), so warm
  // `.xnwc` loads without a `weight_cache_model_token` skip unpacking lazy
  // checkpoint buffers without mutating host-held `TensorGroup`s.
  void ReplaceCachedWarmFcWeightsWithSentinels(
      absl::Span<const TensorHandle> output_handles,
      absl::Span<const TensorHandle> input_handles);
  // True when `buffer` is a 1-byte sentinel buffer owned by this state.
  bool IsAllocatedSentinelBuffer(const Buffer* buffer) const;
  // Resets per-pass sentinel tracking before compiling a pass.
  void ClearCompilePassTracking();
  // Restores any `TensorInformation::buffer` slots that had sentinel buffers
  // attached during the current compile attempt back to `nullptr`.
  void RollbackAttachedSentinels();
  // Clears pending sentinel rollback slots once the pass compiled successfully.
  void CommitAttachedSentinels();
  // Returns (and clears) whether a sentinel stub missed the packed cache while
  // preparing the current pass.
  bool ConsumeSentinelMiss();
  // Controls whether `ReserveSpace()` permits allocating new packed slabs.
  // `CompileBatch()` disables new inserts during parallel Phase 2 so uncached
  // real weights shared across passes fall back cleanly instead of leaking
  // duplicate slab allocations.
  void SetAllowCacheInserts(bool allow);
  // Returns (and clears) whether `ReserveSpace()` rejected a cache insert while
  // inserts were disabled.
  bool ConsumeCacheInsertRejected();
  // Permanently disables bufferless weight stubs (after a stub miss) so later
  // passes load and pack real weights; packed entries stay valid.
  void DisableWeightStubs();
  bool weight_stubs_disabled() const;
  void SaveWeightCacheIfNeeded();

  // Returns cached subgraph-definition metadata (and a cache-owned sentinel
  // pointer) for a prepacked 2-D FC weight matching `query` (`weight`,
  // constant `bias`, `input_type`, `output_type`, `rows`, `cols`).
  std::optional<XnnPrepackedWeightInfo> LookupPrepackedWeight(
      const XnnPrepackedWeightQuery& query) const;

  xnn_weights_cache_t weights_cache() { return &provider_; }
  xnn_workspace_t workspace() const { return workspace_; }
  pthreadpool_t EnsureThreadpool(int num_threads);

  size_t look_up_hits() const;
  size_t inserts() const;
  void SetPerformanceReporting(bool enabled) {
    performance_reporting_.store(enabled, std::memory_order_relaxed);
  }
  bool performance_reporting() const {
    return performance_reporting_.load(std::memory_order_relaxed);
  }
  XnnpackWeightCacheStats SnapshotWeightCacheStats() const;

  int max_seq_len() const { return max_seq_len_; }
  int state_bank() const { return state_bank_; }
  void set_state_bank(int bank) { state_bank_ = bank & 1; }
  void FlipStateBank() { state_bank_ ^= 1; }
  bool allow_dynamic_kv_reshape() const { return allow_dynamic_kv_reshape_; }
  void set_allow_dynamic_kv_reshape(bool allow) {
    allow_dynamic_kv_reshape_ = allow;
  }
  // The KV cache storage layout of the current sequence: the compact active
  // prefix (`AppendKvTokens(contiguous_active_prefix = true)`, bound with
  // per-token reshapes) or the full capacity. Decided by `wanted` at the first
  // write of a sequence (`start_pos <= 0`, or the first one after
  // `ResetState`) and kept until the next one, so that a pass compiled
  // mid-sequence (which may clear `allow_dynamic_kv_reshape`) keeps reading
  // the layout that the earlier passes wrote.
  bool ContiguousKvForSequence(int start_pos, bool wanted) {
    if (start_pos <= 0 || !kv_layout_fixed_) {
      contiguous_kv_ = wanted;
      kv_layout_fixed_ = true;
    }
    return contiguous_kv_;
  }

  absl::Status EnsureStateAllocated(const DecoderLayout& layout,
                                    int target_max_seq_len);

  absl::Status ResetState(const DecoderLayout& layout, int target_max_seq_len);

  float* key_cache_ptr(int layer) {
    return reinterpret_cast<float*>(key_caches_[layer].get());
  }
  float* value_cache_ptr(int layer) {
    return reinterpret_cast<float*>(value_caches_[layer].get());
  }

  absl::Span<const float> key_cache_span(int layer, size_t n_floats) const {
    return absl::MakeConstSpan(
        reinterpret_cast<const float*>(key_caches_[layer].get()), n_floats);
  }
  absl::Span<const float> value_cache_span(int layer, size_t n_floats) const {
    return absl::MakeConstSpan(
        reinterpret_cast<const float*>(value_caches_[layer].get()), n_floats);
  }

  absl::Span<const float> conv_state_span(int layer, int bank) const {
    return absl::MakeConstSpan(
        reinterpret_cast<const float*>(conv_states_[bank & 1][layer].get()),
        conv_state_floats_[layer]);
  }
  absl::Span<std::byte> conv_state_bytes(int layer, int bank) {
    return absl::MakeSpan(conv_states_[bank & 1][layer].get(),
                          conv_state_floats_[layer] * sizeof(float));
  }

  absl::Span<const float> recurrent_state_span(int layer, int bank) const {
    return absl::MakeConstSpan(reinterpret_cast<const float*>(
                                   recurrent_states_[bank & 1][layer].get()),
                               recurrent_state_floats_[layer]);
  }
  absl::Span<std::byte> recurrent_state_bytes(int layer, int bank) {
    return absl::MakeSpan(recurrent_states_[bank & 1][layer].get(),
                          recurrent_state_floats_[layer] * sizeof(float));
  }

  // Updates layer `layer`'s KV cache with `seq_len` new tokens starting at
  // sequence position `start_pos`.
  //
  // When `contiguous_active_prefix` is true, the cache stores the active prefix
  // of length `min(start_pos + seq_len, cap_l)` contiguously with head stride
  // `active_len * head_dim` so `XnnpackRunner::ReshapeInput` can bind only the
  // active tokens on decode. Once `active_len == cap_l` (e.g. when a
  // sliding-window layer fills its window), the head stride remains fixed at
  // `cap_l * head_dim` and subsequent tokens overwrite `RingBufferSlot` in
  // O(1) without shifting heads.
  void AppendKvTokens(int layer, const LayerStateSpec& spec, int start_pos,
                      int seq_len, absl::Span<const float> new_k,
                      absl::Span<const float> new_v,
                      bool contiguous_active_prefix);

  // Commits only the first `commit_len` (`0 <= commit_len <= src_seq_len`)
  // tokens from `[num_kv_heads, src_seq_len, head_dim]` `new_k`/`new_v` buffers
  // (used by speculative greedy verification so rejected draft tokens never
  // enter full or ring-buffer KV caches).
  void AppendKvTokensPrefix(int layer, const LayerStateSpec& spec,
                            int start_pos, int src_seq_len, int commit_len,
                            absl::Span<const float> new_k,
                            absl::Span<const float> new_v,
                            bool contiguous_active_prefix);

  // Sequence position after the last `AppendKvTokens` (0 after a reset), i.e.
  // the head stride, in tokens, of the full-attention KV caches in the
  // contiguous active-prefix layout.
  int kv_sequence_len() const { return kv_sequence_len_; }

  // Rewinds the KV caches to the first `sequence_len` tokens of a truncated
  // sequence (`sequence_len < kv_sequence_len()`; otherwise a no-op). In the
  // contiguous active-prefix layout every head's tokens are stored with a
  // head stride of the stored length, so the kept tokens of every
  // full-attention layer move to head stride `sequence_len`; a fixed-stride
  // layout (`contiguous_active_prefix` false) only needs the shorter length.
  // Sliding-window layers are left untouched: they cannot be truncated.
  void TruncateKvTokens(const DecoderLayout& layout, int sequence_len,
                        bool contiguous_active_prefix);

 private:
  friend class XnnpackCompileWeightSession;

  // Metadata of a weight served by `XnnpackCompileWeightSession` in an earlier
  // pass, re-materialized as a bufferless stub (or with its tiny buffer).
  struct CachedWeightStub {
    std::string tensor_name;
    Type type = Type::kUnknown;
    Shape shape;
    std::shared_ptr<Quantization> quantization;
    std::shared_ptr<Buffer> buffer;

    TensorHandle Materialize() const {
      return TensorHandle(TensorInit{
          .name = tensor_name,
          .type = type,
          .shape = shape,
          .buffer = buffer,
          .quantization = quantization,
      });
    }
  };

  static constexpr size_t kAlignment = 64;
  static constexpr size_t kXnnCacheNotFound = SIZE_MAX;
  static constexpr uint32_t kDiskCacheMagic = 0x584E5743U;  // "XNWC"
  // v6 extends v5 with per-entry XNNPACK packing layout `fingerprint_value`
  // validated via `xnn_check_fingerprint`.
  static constexpr uint32_t kDiskCacheVersion = 6U;

  struct AlignedDeleter {
    void operator()(std::byte* ptr) const;
  };
  using AlignedBuffer = std::unique_ptr<std::byte[], AlignedDeleter>;
  using CacheKey = std::tuple<uint32_t, const void*, const void*, uint32_t>;

  struct WeightSlab {
    std::byte* ptr = nullptr;
    size_t cap = 0;
    size_t used = 0;
    bool uses_mmap = false;

    WeightSlab() = default;
    WeightSlab(const WeightSlab&) = delete;
    WeightSlab& operator=(const WeightSlab&) = delete;
    WeightSlab(WeightSlab&& other) noexcept;
    WeightSlab& operator=(WeightSlab&& other) noexcept;
    ~WeightSlab();
    void Reset();
  };

  struct DiskEntryMeta {
    uint32_t seed = 0;
    uint32_t fingerprint_id = 0;
    uint32_t fingerprint_value = 0;
    uint64_t kernel_hash = 0;
    uint64_t bias_hash = 0;
    uint64_t min_packed_bytes = 0;
    uint64_t size = 0;
    // Canonical weight / bias names (empty when unnamed).
    std::string weight_name;
    std::string bias_name;
  };
  // `(seed, weight_name, bias_name, fingerprint_id)` of a named disk entry.
  using DiskNameKey = std::tuple<uint32_t, std::string, std::string, uint32_t>;
  struct DiskLookupKey {
    uint32_t seed = 0;
    uint32_t fingerprint_id = 0;
    uint64_t kernel_hash = 0;
    uint64_t bias_hash = 0;
    uint64_t min_packed_bytes = 0;

    friend bool operator==(const DiskLookupKey& a, const DiskLookupKey& b) {
      return a.seed == b.seed && a.fingerprint_id == b.fingerprint_id &&
             a.kernel_hash == b.kernel_hash && a.bias_hash == b.bias_hash &&
             a.min_packed_bytes == b.min_packed_bytes;
    }
    friend bool operator!=(const DiskLookupKey& a, const DiskLookupKey& b) {
      return !(a == b);
    }
    template <typename H>
    friend H AbslHashValue(H h, const DiskLookupKey& k) {
      return H::combine(std::move(h), k.seed, k.fingerprint_id, k.kernel_hash,
                        k.bias_hash, k.min_packed_bytes);
    }
  };
  struct ConstantMeta {
    WeightIdentity weight;
    uint64_t content_hash = 0;
    uint64_t min_packed_bytes = 0;
  };

  static AlignedBuffer AllocateAligned(size_t n);
  static AlignedBuffer AllocateAlignedFloats(size_t n_floats);
  static WeightSlab AllocateNewSlab(size_t step, size_t slab_idx);
  std::byte* AllocateFromSlabLocked(size_t n)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void AppendSingleKvBuffer(float* cache_buf, const LayerStateSpec& spec,
                            int num_kv_heads, int cap_l, int start_pos,
                            int src_seq_len, int commit_len,
                            absl::Span<const float> new_kv,
                            bool contiguous_active_prefix) const;
  const void* ResolveAliasLocked(const void* ptr) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void InsertKeyOffsetLocked(const CacheKey& key, size_t offset)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void RemoveKeyFromPtrIndexLocked(const void* ptr, const CacheKey& key)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void EraseKeyOffsetLocked(CacheKey key) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void ClearKeyOffsetsLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void InvalidateRawPointerLocked(const void* ptr)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void AcquireRefcountedAliasLocked(const void* alias, const void* resolved)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void ClearUncountedAliasLocked(const void* ptr)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  bool EntryMatchesSourceKeyLocked(size_t offset,
                                   const SourceCacheKey& source_key) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  CacheKey MakeKeyLocked(const xnn_weights_cache_look_up_key* key) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  std::optional<SourceCacheKey> MakeSourceKeyLocked(
      const xnn_weights_cache_look_up_key* key) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  std::optional<DiskLookupKey> MakeDiskLookupKeyLocked(
      const xnn_weights_cache_look_up_key* key) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  std::optional<size_t> FindOrActivateSourceEntryLocked(
      const SourceCacheKey& source_key, const CacheKey& key)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  std::optional<size_t> FindOrActivateDiskEntryLocked(
      const DiskLookupKey& disk_key, const CacheKey& key,
      const std::optional<SourceCacheKey>& source_key)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void PromotePendingFcLocked(const void* kernel_ptr, const void* bias_ptr,
                              const std::optional<SourceCacheKey>& source_key)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  std::optional<size_t> FindOrActivateNamedDiskEntryLocked(
      const xnn_weights_cache_look_up_key* cache_key, const CacheKey& key,
      uint64_t min_packed_bytes) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void RollbackAttachedSentinelsLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  const void* GetOrCreateCanonicalPtrLocked(absl::string_view name)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  std::string CanonicalNameLocked(const void* ptr) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void RecordCachedWeightNameLocked(absl::string_view name, bool is_preloaded)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void RecordPassOrderLocked(size_t offset) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Maps `path` (default: `weight_cache_path_`), or `pinned_fd` directly on
  // POSIX when non-negative (without taking ownership), and loads its entries.
  void LoadWeightCacheFromDiskLocked(uint64_t expected_model_hash,
                                     bool use_model_token,
                                     absl::string_view path = {},
                                     int pinned_fd = -1)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void LoadWeightCacheEntriesFromDiskLocked(uint64_t expected_model_hash,
                                            bool use_model_token,
                                            absl::string_view path = {},
                                            int pinned_fd = -1)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void InvalidateLoadedDiskCacheLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void ClearColdStreamIndexLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void AbortColdDiskCacheStreamLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Whether `offset` was written out by `FlushColdStreamEntry()` (its payload
  // is gone until `FinishColdDiskCacheStream()` reloads the cache).
  bool IsColdStreamedLocked(size_t offset) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void UnmapDiskCacheLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Joins `disk_sync_thread_` if it is running. On Windows, then retries
  // deleting its `disk_sync_stale_path_`, else records it in
  // `stale_disk_cache_paths_`.
  void JoinDiskSyncThreadLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  static bool WriteDiskEntry(std::ostream& stream, const DiskEntryMeta& meta,
                             const std::byte* payload);
  static WeightSlab AllocateStreamingScratchSlab(size_t n);
  friend struct StreamingTaskSink;

  static void RegisterConstantFingerprints(
      void* context, absl::Span<const XnnConstantFingerprint> fingerprints);
  static xnn_status AcquireAlias(void* context, void* alias, void* original);
  static void ReleaseAliases(void* context,
                             absl::Span<const void* const> aliases);
  static size_t LookUp(void* context,
                       const xnn_weights_cache_look_up_key* cache_key);
  static void* ReserveSpace(void* context, size_t n);
  static size_t LookUpOrInsert(void* context,
                               const xnn_weights_cache_look_up_key* cache_key,
                               void* ptr, size_t size);
  static bool IsFinalized(void* context);
  static void* OffsetToAddr(void* context, size_t offset);
  static xnn_status DeleteCache(void* context);
  static xnn_status AliasData(void* context, void* alias, void* original);

  struct ColdDiskStreamState;
  mutable absl::Mutex mu_;
  std::shared_ptr<ColdDiskStreamState> cold_stream_ ABSL_GUARDED_BY(mu_);
  const int kv_stride_alignment_;
  bool initialized_ = false;
  bool finalized_ ABSL_GUARDED_BY(mu_) = false;
  bool recording_pass_order_ ABSL_GUARDED_BY(mu_) = false;
  const std::string weight_cache_path_;
  const std::string weight_cache_model_token_;
  uint64_t model_hash_ ABSL_GUARDED_BY(mu_) = 0;
  bool disk_cache_checked_ ABSL_GUARDED_BY(mu_) = false;
  xnn_weights_cache_provider provider_{};
  xnn_workspace_t workspace_ = nullptr;
  // Shared worker pools keyed by thread count (prefill and decode passes may
  // request different counts via `decode_num_threads`).
  absl::flat_hash_map<int, pthreadpool_t> threadpools_ ABSL_GUARDED_BY(mu_);
  void* disk_mmap_ptr_ ABSL_GUARDED_BY(mu_) = nullptr;
  size_t disk_mmap_size_ ABSL_GUARDED_BY(mu_) = 0;
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  // Runs `madvise(MADV_WILLNEED)` / `PrefetchVirtualMemory` on large read-only
  // `.xnwc` mappings without blocking warm init; always joined in
  // `UnmapDiskCacheLocked()` before unmapping.
  std::thread disk_prefetch_thread_ ABSL_GUARDED_BY(mu_);
  // Flushes (`fsync` / `FlushFileBuffers`) a freshly streamed cold weight
  // cache file and atomically renames it into `weight_cache_path_` off the
  // cold-start critical path. Joined before any other write to
  // `weight_cache_path_` and on destruction. Never locks `mu_`.
  std::thread disk_sync_thread_ ABSL_GUARDED_BY(mu_);
#endif
#if defined(_WIN32)
  // Cache files that could not be deleted yet because they are still mapped
  // (Windows cannot delete or replace a file with a live mapped view):
  // previous `.xnwc` files that `SaveWeightCacheIfNeeded()` or
  // `disk_sync_thread_` renamed aside, and a streamed temporary file that
  // `disk_sync_thread_` failed to flush or rename. Deleted in
  // `UnmapDiskCacheLocked()` after `disk_mmap_ptr_` is unmapped.
  std::vector<std::string> stale_disk_cache_paths_ ABSL_GUARDED_BY(mu_);
  // A renamed-aside file or failed temporary file that `disk_sync_thread_`
  // could not delete yet. Written by that thread; only accessed by others
  // after joining it (`JoinDiskSyncThreadLocked()`).
  std::string disk_sync_stale_path_;
#endif
  std::vector<WeightSlab> slabs_ ABSL_GUARDED_BY(mu_);
  std::vector<size_t> worker_active_slab_ ABSL_GUARDED_BY(mu_);
  std::vector<std::byte*> entry_ptrs_ ABSL_GUARDED_BY(mu_);
  std::vector<DiskEntryMeta> entry_meta_ ABSL_GUARDED_BY(mu_);
  std::vector<size_t> pass_entry_order_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<size_t> pass_order_seen_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<DiskLookupKey, size_t> content_to_offset_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<const void*, ConstantMeta> constant_fingerprints_
      ABSL_GUARDED_BY(mu_);
  // Per-thread pending FC promotion metadata scoped to each synchronous
  // `xnn_create_runtime_v4` call (cleared at entry and on RAII exit via
  // `ClearXnnWeightsCachePendingFingerprints`).
  struct PendingFcPrepack {
    PrepackedFcKey key;
    XnnPrepackedWeightInfo info;
    bool ambiguous = false;
  };
  using PendingFcMap = absl::flat_hash_map<std::pair<const void*, const void*>,
                                           PendingFcPrepack>;
  absl::flat_hash_map<uint64_t, PendingFcMap> pending_fc_by_thread_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<PrepackedFcKey, XnnPrepackedWeightInfo>
      prepacked_weight_meta_ ABSL_GUARDED_BY(mu_);
  // Owns 1-byte sentinel addresses handed to XNNPACK for prepacked FC weights
  // so sentinel pointers never alias live `Buffer` objects or real tensor data.
  std::deque<uint8_t> prepacked_sentinels_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<const void*> sentinel_ptrs_ ABSL_GUARDED_BY(mu_);
  size_t disk_loaded_count_ ABSL_GUARDED_BY(mu_) = 0;
  size_t saved_entries_count_ ABSL_GUARDED_BY(mu_) = 0;
  absl::flat_hash_map<CacheKey, size_t> key_to_offset_ ABSL_GUARDED_BY(mu_);
  // Reverse index from kernel / non-null bias pointers in `key_to_offset_` to
  // their `CacheKey`s so `InvalidateRawPointerLocked` is O(1) when absent.
  absl::flat_hash_map<const void*, std::vector<CacheKey>> ptr_to_cache_keys_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<SourceCacheKey, size_t> source_key_to_offset_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<const void*> known_kernels_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<WeightIdentity> known_source_weights_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<const void*, const void*> aliases_ ABSL_GUARDED_BY(mu_);
  // Pointers added via `AliasData()` (e.g. XNNPACK internal `cvt_to_fp32`
  // buffers that have no paired `ReleaseAliases()` call) so a recycled heap
  // address later claimed by a new weight clears the stale alias before use.
  absl::flat_hash_set<const void*> uncounted_aliases_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, const void*> canonical_name_ptrs_
      ABSL_GUARDED_BY(mu_);
  // Owns 1-byte sentinel addresses used as canonical cache keys for named
  // weights so canonical values remain valid pointer-stable addresses without
  // integer-to-pointer casts or dangling buffer references. `std::deque`
  // guarantees pointer stability across `push_back`.
  std::deque<uint8_t> canonical_sentinels_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<const void*, size_t> alias_ref_counts_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<const void*, std::string> canonical_ptr_to_name_
      ABSL_GUARDED_BY(mu_);
  // Named disk entries (`DiskEntryMeta::weight_name`) for sentinel stubs, which
  // carry no weight content to compute `DiskLookupKey` content hashes from.
  absl::flat_hash_map<DiskNameKey, size_t> disk_name_to_offset_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<std::string> cached_exact_names_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<std::string> cached_fused_component_names_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<std::string> preloaded_exact_names_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<std::string> preloaded_fused_component_names_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, std::shared_ptr<Buffer>> sentinel_buffers_
      ABSL_GUARDED_BY(mu_);
  // Every sentinel `Buffer*` allocated by `AttachSentinelsForCachedWeights`
  // (retained across `DisableWeightStubs`), so a sentinel mutated onto a shared
  // `TensorGroup` is never mistaken for a real weight buffer on retry.
  absl::flat_hash_set<const Buffer*> allocated_sentinel_buffers_
      ABSL_GUARDED_BY(mu_);
  // `(TensorGroup, info_index)` slots mutated in place by
  // `AttachSentinelsForCachedWeights` during the current compile attempt,
  // rolled back to `nullptr` if compilation fails.
  std::vector<std::pair<std::weak_ptr<graph::TensorGroup>, size_t>>
      pending_sentinel_slots_ ABSL_GUARDED_BY(mu_);
  // Maps active sentinel buffer data pointers to the live tensor's minimum
  // packed byte size for bounds checking in
  // `FindOrActivateNamedDiskEntryLocked`.
  absl::flat_hash_map<const void*, uint64_t> sentinel_min_packed_bytes_
      ABSL_GUARDED_BY(mu_);
  bool sentinel_miss_ ABSL_GUARDED_BY(mu_) = false;
  bool allow_cache_inserts_ ABSL_GUARDED_BY(mu_) = true;
  bool cache_insert_rejected_ ABSL_GUARDED_BY(mu_) = false;
  bool stubs_disabled_ ABSL_GUARDED_BY(mu_) = false;
  // Compile-thread-only state of `XnnpackCompileWeightSession`.
  bool allow_preloaded_stubs_ = true;
  bool allow_preloaded_fused_stubs_ = true;
  const void* stub_cache_source_ = nullptr;
  absl::flat_hash_map<std::string, CachedWeightStub> cached_weight_stubs_;
  absl::flat_hash_map<std::string, CachedWeightStub>
      cached_fused_component_stubs_;
  size_t look_up_hits_ ABSL_GUARDED_BY(mu_) = 0;
  size_t inserts_ ABSL_GUARDED_BY(mu_) = 0;
  uint64_t disk_loaded_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t disk_load_us_ ABSL_GUARDED_BY(mu_) = 0;
  bool disk_preloaded_ ABSL_GUARDED_BY(mu_) = false;
  size_t disk_saved_entries_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t disk_save_us_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t disk_save_join_us_ ABSL_GUARDED_BY(mu_) = 0;
  std::atomic<bool> performance_reporting_{false};
  // Written by `disk_sync_thread_` without locking `mu_`.
  std::atomic<int64_t> disk_sync_flush_us_{-1};
  std::atomic<int> disk_sync_succeeded_{-1};

  // Backend-owned 64-byte aligned per-layer sequence state buffers.
  int max_seq_len_ = 0;
  int num_layers_ = 0;
  int state_bank_ = 0;
  int kv_sequence_len_ = 0;
  bool allow_dynamic_kv_reshape_ = true;
  // `ContiguousKvForSequence`.
  bool kv_layout_fixed_ = false;
  bool contiguous_kv_ = false;
  std::vector<AlignedBuffer> key_caches_;
  std::vector<size_t> key_cache_floats_;
  std::vector<AlignedBuffer> value_caches_;
  std::vector<size_t> value_cache_floats_;
  std::vector<AlignedBuffer> conv_states_[2];
  std::vector<size_t> conv_state_floats_;
  std::vector<AlignedBuffer> recurrent_states_[2];
  std::vector<size_t> recurrent_state_floats_;

#if defined(__ANDROID__)
  void EnsurePerfMaskInitialized() const;
  mutable absl::once_flag perf_mask_once_;
  mutable bool has_perf_mask_ = false;
  mutable int perf_core_count_ = 0;
  mutable cpu_set_t perf_mask_{};
#endif
};

// Scoped compile-time `TensorMapping` adapter for `XnnpackRuntimeBackend`:
// disables `LazyTensorMapping` host caching while building a pass so dead
// unfused weights do not accumulate in RAM, serves bufferless stubs for weights
// already packed into `SharedXnnpackState` by earlier passes, and records the
// newly loaded weights on `Commit()`.
class XnnpackCompileWeightSession {
 public:
  XnnpackCompileWeightSession(
      SharedXnnpackState* state,
      ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix,
      bool use_stubs);
  ~XnnpackCompileWeightSession();

  XnnpackCompileWeightSession(const XnnpackCompileWeightSession&) = delete;
  XnnpackCompileWeightSession& operator=(const XnnpackCompileWeightSession&) =
      delete;

  ::litert::tensor::examples::TensorMapping& mapping();
  void EndScope();
  void Commit();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

template <class T, class = void>
struct HasEmbeddingTensorName : std::false_type {};
template <class T>
struct HasEmbeddingTensorName<T, std::void_t<decltype(T::EmbeddingTensorName())>>
    : std::true_type {};

template <class T, class = void>
struct HasBuildForwardGraph6 : std::false_type {};
template <class T>
struct HasBuildForwardGraph6<
    T, std::void_t<decltype(T::template BuildForwardGraph<XnnpackMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, bool{}, bool{}))>> : std::true_type {};

template <class T, class = void>
struct HasBuildForwardGraph5 : std::false_type {};
template <class T>
struct HasBuildForwardGraph5<
    T, std::void_t<decltype(T::template BuildForwardGraph<XnnpackMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, bool{}))>> : std::true_type {};

}  // namespace xnnpack_internal

template <class ModelTraits>
class XnnpackRuntimeBackend
    : public RuntimeBackend<typename ModelTraits::Config> {
 public:
  using Config = typename ModelTraits::Config;

  explicit XnnpackRuntimeBackend(XnnpackBackendOptions options = {})
      : options_(std::move(options)),
        state_(std::make_shared<xnnpack_internal::SharedXnnpackState>(
            options_.weight_cache_path,
            xnnpack_internal::SharedXnnpackState::kDefaultKvStrideAlignment,
            options_.weight_cache_model_token)) {}

  absl::string_view Name() const override { return "xnnpack"; }

  void SetPerformanceReporting(bool enabled) override {
    state_->SetPerformanceReporting(enabled);
  }

  void PreloadWeightCache() override { state_->PreloadWeightCache(); }

  bool HasPreloadedWeight(absl::string_view name) const override {
    return state_->HasPreloadedWeight(name);
  }

  // `XnnpackBackendOptions::max_values_for_dynamic_kv_reshape` of the passes
  // compiled from now on.
  void set_max_values_for_dynamic_kv_reshape(int max_values) {
    options_.max_values_for_dynamic_kv_reshape = max_values;
  }

  bool SupportsDeviceState() const override { return true; }
  bool SharesWeightsAcrossPasses() const override { return true; }

  absl::Status ResetState(const Config& config, int max_seq_len) override {
    LRT_TENSOR_RETURN_IF_ERROR(state_->EnsureInitialized());
    return state_->ResetState(ModelTraits::Layout(config), max_seq_len);
  }

  size_t weights_cache_look_up_hits() const override {
    return state_->look_up_hits();
  }
  size_t weights_cache_inserts() const override { return state_->inserts(); }

  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only) override {
    return CompileInternal(config, weights, seq_len, cache_len,
                           last_token_logits_only, /*kv_only_prefix=*/false);
  }
  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileKvOnlyPrefix(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) override {
    return CompileInternal(config, weights, seq_len, cache_len,
                           /*last_token_logits_only=*/true,
                           /*kv_only_prefix=*/true);
  }
  using RuntimeBackend<typename ModelTraits::Config>::Compile;

  absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> CompileBatch(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      absl::Span<const typename RuntimeBackend<Config>::CompilePassSpec> specs)
      override {
    if (specs.size() <= 1 || options_.num_threads <= 1 ||
        !state_->HasPreloadedDiskCache() || state_->AreWeightStubsDisabled()) {
      return RuntimeBackend<Config>::CompileBatch(config, weights, specs);
    }
    LRT_TENSOR_RETURN_IF_ERROR(state_->EnsureInitialized());
    state_->ClearCompilePassTracking();

    // Phase 1 (sequential, main thread): build each pass's Tensor API graph
    // with bufferless weight stubs, attach 1-byte sentinels + aliases, and
    // pre-create any needed threadpools so Phase 2 never mutates `threadpools_`
    // or `WeightMap`. Defer `weight_session->Commit()` until Phase 3 succeeds.
    struct PreparedPass {
      typename RuntimeBackend<Config>::CompilePassSpec spec;
      DecoderLayout layout;
      ForwardGraph<XnnpackMixinTag> graph;
      std::unique_ptr<xnnpack_internal::XnnpackCompileWeightSession>
          weight_session;
      int pass_threads = 1;
      pthreadpool_t pool = nullptr;
      int64_t build_us = 0;
    };
    const bool record_report = state_->performance_reporting();
    const absl::Time batch_start =
        record_report ? absl::Now() : absl::InfinitePast();
    std::vector<PreparedPass> prepared;
    prepared.reserve(specs.size());
    size_t shared_workspace_idx = 0;
    bool stub_missed = false;
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto& spec = specs[i];
      const absl::Time t_build =
          record_report ? absl::Now() : absl::InfinitePast();
      auto weight_session =
          std::make_unique<xnnpack_internal::XnnpackCompileWeightSession>(
              state_.get(), &weights, spec.kv_only_prefix, /*use_stubs=*/true);
      absl::StatusOr<ForwardGraph<XnnpackMixinTag>> graph = BuildPassGraph(
          config, weight_session->mapping(), spec.seq_len, spec.cache_len,
          spec.last_token_logits_only, spec.kv_only_prefix);
      if (!graph.ok()) {
        stub_missed = true;
        break;
      }
      if (!state_->AttachSentinelsForCachedWeights(graph->output_handles,
                                                   graph->input_handles,
                                                   /*allow_sentinels=*/true)) {
        stub_missed = true;
        break;
      }
      state_->RegisterSubgraphWeightAliases(
          graph->output_handles, /*skip_unmaterialized=*/options_.low_memory,
          /*clear_existing=*/i == 0);
      weight_session->EndScope();
      const int pass_threads =
          (spec.seq_len == 1 && options_.decode_num_threads > 0)
              ? options_.decode_num_threads
              : options_.num_threads;
      pthreadpool_t pool =
          pass_threads > 1 ? state_->EnsureThreadpool(pass_threads) : nullptr;
      if (i > 0 &&
          std::tie(spec.seq_len, spec.cache_len) >
              std::tie(prepared[shared_workspace_idx].spec.seq_len,
                       prepared[shared_workspace_idx].spec.cache_len)) {
        shared_workspace_idx = i;
      }
      prepared.push_back(PreparedPass{
          .spec = spec,
          .layout = ModelTraits::Layout(config),
          .graph = *std::move(graph),
          .weight_session = std::move(weight_session),
          .pass_threads = pass_threads,
          .pool = pool,
          .build_us =
              record_report ? absl::ToInt64Microseconds(absl::Now() - t_build)
                            : 0,
      });
    }
    auto evict_reloadable = [&]() {
      if (auto* lazy =
              dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(
                  &weights);
          lazy != nullptr) {
        lazy->EvictReloadableCache();
      }
    };
    if (stub_missed) {
      prepared.clear();
      state_->DisableWeightStubs();
      evict_reloadable();
      return RuntimeBackend<Config>::CompileBatch(config, weights, specs);
    }
    evict_reloadable();

    // Phase 2 (parallel, bounded to `options_.num_threads` and joined): lower
    // each pass into its own disjoint `xnn_subgraph_t` and prepare its
    // `xnn_runtime_t` concurrently. XNNPACK's `workspace` user list is not
    // thread-safe: passes sharing `state_->workspace()` (the largest pass, or
    // all multi-token prefill passes under `options_.low_memory`) run
    // `PrepareRuntime()` sequentially on the calling thread while private-
    // workspace passes run concurrently on workers.
    std::vector<absl::StatusOr<XnnpackRunner>> runners(prepared.size());
    std::vector<size_t> value_counts(prepared.size(), 0);
    std::vector<int64_t> create_us(record_report ? prepared.size() : 0, 0);
    std::vector<int64_t> prepare_us(record_report ? prepared.size() : 0, 0);
    std::vector<size_t> shared_ws_indices;
    std::vector<size_t> private_ws_indices;
    for (size_t i = 0; i < prepared.size(); ++i) {
      const bool use_shared_ws =
          i == shared_workspace_idx ||
          (options_.low_memory && prepared[i].spec.seq_len > 1);
      if (use_shared_ws) {
        shared_ws_indices.push_back(i);
      } else {
        private_ws_indices.push_back(i);
      }
    }
    state_->SetFinalized(false);
    state_->SetRecordingPassOrder(false);
    state_->SetAllowCacheInserts(false);
    auto create_one = [&](size_t i) {
      const absl::Time t_create =
          record_report ? absl::Now() : absl::InfinitePast();
      absl::StatusOr<XnnpackRunner> runner =
          XnnpackRunner::Create(prepared[i].graph.output_handles);
      if (!runner.ok()) {
        runners[i] = runner.status();
        return;
      }
      value_counts[i] = runner->graph().values().size();
      if (prepared[i].pass_threads > 1) {
        absl::Status tp_status =
            prepared[i].pool != nullptr
                ? runner->SetThreadpool(prepared[i].pool)
                : runner->SetNumThreads(prepared[i].pass_threads);
        if (!tp_status.ok()) {
          runners[i] = std::move(tp_status);
          return;
        }
      }
      runner->SetWeightsCache(state_->weights_cache());
      if (record_report) {
        create_us[i] = absl::ToInt64Microseconds(absl::Now() - t_create);
      }
      runners[i] = std::move(runner);
    };
    auto prepare_one = [&](size_t i, bool attach_shared_workspace) {
      if (!runners[i].ok()) return;
      const absl::Time t_prepare =
          record_report ? absl::Now() : absl::InfinitePast();
      if (attach_shared_workspace) {
        runners[i]->SetWorkspace(state_->workspace());
      }
      absl::Status prepare_status = runners[i]->PrepareRuntime();
      if (record_report) {
        prepare_us[i] = absl::ToInt64Microseconds(absl::Now() - t_prepare);
      }
      if (!prepare_status.ok()) {
        runners[i] = std::move(prepare_status);
      }
    };
    {
      const size_t max_threads =
          std::min(prepared.size(), static_cast<size_t>(options_.num_threads));
      if (!options_.low_memory || shared_ws_indices.size() <= 1) {
        std::atomic<size_t> next_idx{0};
        auto run_loop = [&]() {
          while (true) {
            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= prepared.size()) break;
            create_one(i);
            prepare_one(i, i == shared_workspace_idx);
          }
        };
        std::vector<std::thread> workers;
        workers.reserve(max_threads - 1);
        for (size_t w = 1; w < max_threads; ++w) {
          workers.emplace_back([&run_loop]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            run_loop();
          });
        }
        run_loop();
        for (std::thread& worker : workers) {
          worker.join();
        }
      } else {
        {
          std::atomic<size_t> next_idx{0};
          auto create_loop = [&]() {
            while (true) {
              const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
              if (i >= prepared.size()) break;
              create_one(i);
            }
          };
          std::vector<std::thread> workers;
          workers.reserve(max_threads - 1);
          for (size_t w = 1; w < max_threads; ++w) {
            workers.emplace_back([&create_loop]() {
#if defined(__APPLE__)
              pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
              create_loop();
            });
          }
          create_loop();
          for (std::thread& worker : workers) {
            worker.join();
          }
        }
        const size_t priv_workers = std::min(
            private_ws_indices.size(),
            static_cast<size_t>(std::max(0, options_.num_threads - 1)));
        std::atomic<size_t> next_priv{0};
        std::vector<std::thread> workers;
        workers.reserve(priv_workers);
        for (size_t w = 0; w < priv_workers; ++w) {
          workers.emplace_back([&]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            while (true) {
              const size_t k =
                  next_priv.fetch_add(1, std::memory_order_relaxed);
              if (k >= private_ws_indices.size()) break;
              prepare_one(private_ws_indices[k],
                          /*attach_shared_workspace=*/false);
            }
          });
        }
        for (size_t idx : shared_ws_indices) {
          prepare_one(idx, /*attach_shared_workspace=*/true);
        }
        while (true) {
          const size_t k = next_priv.fetch_add(1, std::memory_order_relaxed);
          if (k >= private_ws_indices.size()) break;
          prepare_one(private_ws_indices[k], /*attach_shared_workspace=*/false);
        }
        for (std::thread& worker : workers) {
          worker.join();
        }
      }
    }
    state_->SetAllowCacheInserts(true);
    state_->SetFinalized(true);

    // Phase 3 (sequential, main thread): validate all passes succeeded without
    // stub misses or uncached-weight slab-allocation rejections, commit weight
    // stubs, detach graph producers, and construct `Pass` objects.
    const bool sentinel_missed = state_->ConsumeSentinelMiss();
    const bool cache_insert_rejected = state_->ConsumeCacheInsertRejected();
    bool runner_failed = false;
    for (const absl::StatusOr<XnnpackRunner>& runner : runners) {
      if (!runner.ok()) {
        runner_failed = true;
        break;
      }
    }
    if (sentinel_missed || cache_insert_rejected || runner_failed) {
      runners.clear();
      prepared.clear();
      if (sentinel_missed || !cache_insert_rejected) {
        state_->DisableWeightStubs();
        evict_reloadable();
      }
      return RuntimeBackend<Config>::CompileBatch(config, weights, specs);
    }
    absl::string_view protected_name = "";
    if constexpr (xnnpack_internal::HasEmbeddingTensorName<ModelTraits>::value) {
      protected_name = ModelTraits::EmbeddingTensorName();
    }
    std::vector<std::unique_ptr<ForwardPass>> passes;
    passes.reserve(prepared.size());
    const absl::Time t_finish =
        record_report ? absl::Now() : absl::InfinitePast();
    for (size_t i = 0; i < prepared.size(); ++i) {
      if (prepared[i].weight_session != nullptr) {
        prepared[i].weight_session->Commit();
      }
      if (value_counts[i] >
          static_cast<size_t>(options_.max_values_for_dynamic_kv_reshape)) {
        state_->set_allow_dynamic_kv_reshape(false);
      }
      if (options_.low_memory) {
        xnnpack_internal::EvictPackedGraphWeights(
            prepared[i].graph.output_handles, state_.get(), protected_name);
      }
      xnnpack_internal::DetachCompiledGraphProducers(
          prepared[i].graph.output_handles);
    }
    state_->SaveWeightCacheIfNeeded();
    const absl::Time batch_end =
        record_report ? absl::Now() : absl::InfinitePast();
    const int64_t finish_us =
        record_report ? absl::ToInt64Microseconds(batch_end - t_finish) : 0;
    const int64_t total_us =
        record_report ? absl::ToInt64Microseconds(batch_end - batch_start) : 0;
    for (size_t i = 0; i < prepared.size(); ++i) {
      std::optional<xnnpack_internal::XnnpackCompileStats> stats;
      if (record_report) {
        stats = xnnpack_internal::XnnpackCompileStats{
            .batch = true,
            .used_stubs = true,
            .retried_without_stubs = false,
            .pass_threads = prepared[i].pass_threads,
            .num_values = value_counts[i],
            .build_us = prepared[i].build_us,
            .prepack_us = 0,
            .create_us = create_us[i],
            .prepare_us = prepare_us[i],
            .finish_us = finish_us,
            .total_us = total_us,
        };
      }
      passes.push_back(std::make_unique<Pass>(
          std::move(prepared[i].layout), std::move(prepared[i].graph), state_,
          *std::move(runners[i]), prepared[i].pass_threads, std::move(stats)));
    }
    return passes;
  }

 private:
  absl::StatusOr<ForwardGraph<XnnpackMixinTag>> BuildPassGraph(
      const Config& config,
      ::litert::tensor::examples::TensorMapping& compile_weights, int seq_len,
      int cache_len, bool last_token_logits_only, bool kv_only_prefix) {
    if constexpr (xnnpack_internal::HasBuildForwardGraph6<ModelTraits>::value) {
      return ModelTraits::template BuildForwardGraph<XnnpackMixinTag>(
          config, compile_weights, seq_len, cache_len, last_token_logits_only,
          kv_only_prefix);
    } else if constexpr (xnnpack_internal::HasBuildForwardGraph5<
                             ModelTraits>::value) {
      (void)kv_only_prefix;
      return ModelTraits::template BuildForwardGraph<XnnpackMixinTag>(
          config, compile_weights, seq_len, cache_len, last_token_logits_only);
    } else {
      (void)last_token_logits_only;
      (void)kv_only_prefix;
      return ModelTraits::template BuildForwardGraph<XnnpackMixinTag>(
          config, compile_weights, seq_len, cache_len);
    }
  }
  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileInternal(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only,
      bool kv_only_prefix) {
    LRT_TENSOR_RETURN_IF_ERROR(state_->EnsureInitialized());
    const bool use_stubs = !state_->weight_stubs_disabled();
    bool retry_without_stubs = false;
    absl::StatusOr<std::unique_ptr<ForwardPass>> pass =
        CompileOnce(config, weights, seq_len, cache_len, last_token_logits_only,
                    kv_only_prefix, use_stubs, &retry_without_stubs);
    if (!pass.ok() && retry_without_stubs) {
      state_->DisableWeightStubs();
      if (auto* lazy =
              dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(
                  &weights);
          lazy != nullptr) {
        lazy->EvictReloadableCache();
      }
      return CompileOnce(config, weights, seq_len, cache_len,
                         last_token_logits_only, kv_only_prefix,
                         /*use_stubs=*/false, &retry_without_stubs,
                         /*retried_without_stubs=*/true);
    }
    return pass;
  }

  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileOnce(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only,
      bool kv_only_prefix, bool use_stubs, bool* retry_without_stubs,
      bool retried_without_stubs = false) {
    *retry_without_stubs = false;
    const absl::Time t_start = absl::Now();
    state_->ClearCompilePassTracking();
    struct SentinelRollbackGuard {
      xnnpack_internal::SharedXnnpackState* state = nullptr;
      ~SentinelRollbackGuard() {
        if (state != nullptr) state->RollbackAttachedSentinels();
      }
    } sentinel_rollback{state_.get()};
    // Avoid pinning unfused per-layer weights in `Scope::boundary_tensors`
    // once `TryConcatConstantFcWeights` replaces them with fused projections,
    // and serve bufferless stubs for weights already packed in `state_`.
    xnnpack_internal::XnnpackCompileWeightSession weight_session(
        state_.get(), &weights, kv_only_prefix, use_stubs);
    ::litert::tensor::examples::TensorMapping& compile_weights =
        weight_session.mapping();
    // Any failure while compiling with bufferless stubs (a stub missing from
    // the packed cache, or a graph builder or lowering path that needs the
    // weight payload) retries the pass with real weights.
    const auto stub_failure = [&](absl::Status status) -> absl::Status {
      if (use_stubs && !status.ok()) *retry_without_stubs = true;
      return status;
    };
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ForwardGraph<XnnpackMixinTag> graph,
        BuildPassGraph(config, compile_weights, seq_len, cache_len,
                       last_token_logits_only, kv_only_prefix),
        stub_failure(std::move(_)));
    const absl::Time t_built = absl::Now();
    DecoderLayout layout = ModelTraits::Layout(config);
    absl::string_view protected_name = "";
    if constexpr (xnnpack_internal::HasEmbeddingTensorName<ModelTraits>::value) {
      protected_name = ModelTraits::EmbeddingTensorName();
    }
    // The retry without stubs attaches no sentinels: a bufferless weight that
    // is still reachable then (e.g. pinned before stubs were disabled) fails
    // here instead of re-attaching a sentinel that would miss again.
    if (!state_->AttachSentinelsForCachedWeights(
            graph.output_handles, graph.input_handles,
            /*allow_sentinels=*/use_stubs)) {
      return stub_failure(absl::FailedPreconditionError(
          use_stubs ? "XnnpackRuntimeBackend: bufferless weight stub missed "
                      "packed cache"
                    : "XnnpackRuntimeBackend: bufferless weight stub remains "
                      "after disabling weight stubs"));
    }
    if (state_->NeedsModelHash()) {
      std::optional<ForwardGraph<XnnpackMixinTag>> full_graph;
      if constexpr (xnnpack_internal::HasBuildForwardGraph6<
                        ModelTraits>::value) {
        if (kv_only_prefix) {
          // Hash a full (non-KV-only) graph so `model_hash_` is invariant to
          // whether a KV-only prefix pass compiles first.
          LRT_TENSOR_ASSIGN_OR_RETURN(
              full_graph,
              ModelTraits::template BuildForwardGraph<XnnpackMixinTag>(
                  config, weights, /*seq_len=*/1, cache_len,
                  /*last_token_logits_only=*/false, /*kv_only_prefix=*/false));
        }
      }
      state_->PrepareWeightCacheForModel(
          xnnpack_internal::ComputeModelCompatibilityHash(
              layout,
              full_graph ? full_graph->output_handles : graph.output_handles));
    }
    if (use_stubs && state_->HasPreloadedDiskCache()) {
      state_->ReplaceCachedWarmFcWeightsWithSentinels(graph.output_handles,
                                                      graph.input_handles);
    }
    const bool record_report = state_->performance_reporting();
    xnnpack_internal::XnnpackPrepackStats prepack_stats;
    xnnpack_internal::XnnpackPrepackStats* prepack_stats_ptr =
        record_report ? &prepack_stats : nullptr;
    if (state_->CanStreamColdDiskCache()) {
      // Evict reloadable checkpoint weights (e.g. tied `token_embd.weight`
      // cached during runtime creation) before streaming prepack so each
      // packed weight's source buffer drops to zero refs immediately.
      if (auto* lazy =
              dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(
                  &weights);
          lazy != nullptr) {
        lazy->EvictReloadableCache();
      }
      LRT_TENSOR_RETURN_IF_ERROR(xnnpack_internal::PrepackGraphWeights(
          graph.output_handles, options_.num_threads, state_.get(),
          options_.low_memory, protected_name,
          /*release_streamed_fc_sources=*/true, prepack_stats_ptr));
      state_->RegisterSubgraphWeightAliases(
          graph.output_handles, /*skip_unmaterialized=*/options_.low_memory);
    } else {
      state_->RegisterSubgraphWeightAliases(
          graph.output_handles, /*skip_unmaterialized=*/options_.low_memory);
      LRT_TENSOR_RETURN_IF_ERROR(xnnpack_internal::PrepackGraphWeights(
          graph.output_handles, options_.num_threads, state_.get(),
          options_.low_memory, protected_name,
          /*release_streamed_fc_sources=*/false, prepack_stats_ptr));
    }
    const absl::Time t_prepacked = absl::Now();
    XnnpackBuildOptions build_options;
    if (options_.low_memory) {
      build_options.prepacked_weight_lookup =
          [state = state_.get()](const XnnPrepackedWeightQuery& query) {
            return state->LookupPrepackedWeight(query);
          };
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        XnnpackRunner runner,
        XnnpackRunner::Create(graph.output_handles, std::move(build_options)),
        stub_failure(std::move(_)));
    // Evict reloadable checkpoint weights before `PrepareRuntime()` allocates
    // packed XNNPACK buffers so dead unfused `q/k/v/gate/up` host tensors do
    // not overlap with packed weight allocation on memory-constrained devices.
    if (auto* lazy =
            dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(
                &weights);
        lazy != nullptr) {
      lazy->EvictReloadableCache();
    }
    // XNNPACK's memory planner (`xnn_plan_memory`) is quadratic in the number
    // of workspace values, so per-token KV cache reshaping is only beneficial
    // on compact graphs. A sequence in flight keeps its KV layout
    // (`ContiguousKvForSequence`); the new value applies from the next one.
    if (runner.graph().values().size() >
        static_cast<size_t>(options_.max_values_for_dynamic_kv_reshape)) {
      state_->set_allow_dynamic_kv_reshape(false);
    }
    const int pass_threads = (seq_len == 1 && options_.decode_num_threads > 0)
                                 ? options_.decode_num_threads
                                 : options_.num_threads;
    if (pass_threads > 1) {
      pthreadpool_t pool = state_->EnsureThreadpool(pass_threads);
      if (pool != nullptr) {
        LRT_TENSOR_RETURN_IF_ERROR(runner.SetThreadpool(pool));
      } else {
        LRT_TENSOR_RETURN_IF_ERROR(runner.SetNumThreads(pass_threads));
      }
    }
    runner.SetWeightsCache(state_->weights_cache());
    runner.SetWorkspace(state_->workspace());
    // Mark the cache unfinalized while `PrepareRuntime()`
    // (`xnn_create_runtime_v4`) packs weights, then finalize it before any
    // `xnn_setup_runtime` call.
    state_->SetFinalized(false);
    state_->SetRecordingPassOrder(true);
    const absl::Time t_created = absl::Now();
    absl::Status prepare_status = runner.PrepareRuntime();
    const absl::Time t_prepared = absl::Now();
    state_->SetRecordingPassOrder(false);
    state_->SetFinalized(true);
    if (state_->ConsumeSentinelMiss()) {
      return stub_failure(
          prepare_status.ok()
              ? absl::InternalError("XnnpackRuntimeBackend: bufferless weight "
                                    "stub missed packed cache")
              : prepare_status);
    }
    if (!prepare_status.ok()) return stub_failure(prepare_status);
    sentinel_rollback.state = nullptr;
    state_->CommitAttachedSentinels();
    weight_session.Commit();
    if (options_.low_memory) {
      xnnpack_internal::EvictPackedGraphWeights(graph.output_handles,
                                                state_.get(), protected_name);
    }
    xnnpack_internal::DetachCompiledGraphProducers(graph.output_handles);
    state_->SaveWeightCacheIfNeeded();
    const size_t num_values = runner.graph().values().size();
    const absl::Time t_done = absl::Now();
    if (std::getenv("LRT_INIT_TIMING") != nullptr) {
      const auto ms = [](absl::Time a, absl::Time b) {
        return absl::ToDoubleMilliseconds(b - a);
      };
      ABSL_LOG(INFO) << "LRT_INIT_TIMING xnn_pass seq=" << seq_len
                     << " build_ms=" << ms(t_start, t_built)
                     << " prepack_ms=" << ms(t_built, t_prepacked)
                     << " create_ms=" << ms(t_prepacked, t_created)
                     << " prepare_ms=" << ms(t_created, t_prepared)
                     << " finish_ms=" << ms(t_prepared, t_done);
    }
    std::optional<xnnpack_internal::XnnpackCompileStats> compile_stats;
    if (record_report) {
      compile_stats = xnnpack_internal::XnnpackCompileStats{
          .batch = false,
          .used_stubs = use_stubs,
          .retried_without_stubs = retried_without_stubs,
          .pass_threads = pass_threads,
          .num_values = num_values,
          .build_us = absl::ToInt64Microseconds(t_built - t_start),
          .prepack_us = absl::ToInt64Microseconds(t_prepacked - t_built),
          .create_us = absl::ToInt64Microseconds(t_created - t_prepacked),
          .prepare_us = absl::ToInt64Microseconds(t_prepared - t_created),
          .finish_us = absl::ToInt64Microseconds(t_done - t_prepared),
          .total_us = absl::ToInt64Microseconds(t_done - t_start),
          .prepack = prepack_stats,
      };
    }
    return std::make_unique<Pass>(std::move(layout), std::move(graph), state_,
                                  std::move(runner), pass_threads,
                                  std::move(compile_stats));
  }
  class Pass : public ForwardPass {
   public:
    Pass(DecoderLayout layout, ForwardGraph<XnnpackMixinTag> graph,
         std::shared_ptr<xnnpack_internal::SharedXnnpackState> state,
         XnnpackRunner runner, int pass_threads = 1,
         std::optional<xnnpack_internal::XnnpackCompileStats> compile_stats =
             std::nullopt)
        : layout_(std::move(layout)),
          graph_(std::move(graph)),
          state_(std::move(state)),
          runner_(std::move(runner)),
          pass_threads_(pass_threads),
          compile_stats_(std::move(compile_stats)),
          uniform_sliding_window_(layout_.UniformSlidingWindow()) {
      ReserveMasks();
    }

    std::string PerformanceReportJson() const override {
      if (!compile_stats_.has_value()) return {};
      return xnnpack_internal::FormatXnnpackPerformanceReportJson(
          *compile_stats_, state_->SnapshotWeightCacheStats());
    }

    absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
      const xnnpack_internal::SharedXnnpackState::ScopedPerfCorePin perf_pin(
          state_.get(), pass_threads_);
      const bool use_device_state =
          state_ != nullptr && state_->max_seq_len() > 0 &&
          inputs.key_caches.empty() && inputs.value_caches.empty() &&
          inputs.conv_states.empty() && inputs.recurrent_states.empty();

      if (!use_device_state) {
        if (has_reshaped_inputs_) {
          LRT_TENSOR_RETURN_IF_ERROR(RestoreStaticInputShapes());
          has_reshaped_inputs_ = false;
        }
        LRT_TENSOR_ASSIGN_OR_RETURN(
            const std::vector<absl::Span<const float>> flat,
            FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
        if (flat.size() != graph_.input_handles.size()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "XnnpackRuntimeBackend: expected ", graph_.input_handles.size(),
              " input spans (stateless host caches required), got ",
              flat.size()));
        }
        for (size_t i = 0; i < flat.size(); ++i) {
          if (!HasGraphInput(graph_.input_handles[i])) continue;
          // The runner keeps a view; `inputs` outlives this call by contract.
          LRT_TENSOR_RETURN_IF_ERROR(
              runner_.SetInput(graph_.input_handles[i], flat[i]));
        }
        LRT_TENSOR_RETURN_IF_ERROR(runner_.Run());
        std::vector<std::vector<float>> results;
        results.reserve(graph_.output_handles.size());
        for (const TensorHandle& output : graph_.output_handles) {
          LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> values,
                                      runner_.ReadOutputAs<float>(output));
          results.emplace_back(values.begin(), values.end());
        }
        return UnflattenOutputs(layout_, std::move(results));
      }

      // Device-state execution path:
      // 1. Validate and bind the head inputs (`embedded_input`,
      //    `attention_mask`, `rope_cos`, `rope_sin`, and optional
      //    `local_attention_mask`, `local_rope_cos`, `local_rope_sin`,
      //    `per_layer_inputs`).
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<absl::Span<const float>> flat_head,
          FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.embedded_input, flat_head[0]));
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.rope_cos, flat_head[2]));
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.rope_sin, flat_head[3]));
      size_t head_idx = 4;
      size_t local_mask_head_idx = 0;
      if (layout_.HasLocalAttentionInputs()) {
        local_mask_head_idx = head_idx++;
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.local_rope_cos, flat_head[head_idx++]));
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.local_rope_sin, flat_head[head_idx++]));
      }
      if (layout_.HasPerLayerInputs()) {
        LRT_TENSOR_RETURN_IF_ERROR(MaybeSetInput(graph_.inputs.per_layer_inputs,
                                                 flat_head[head_idx++]));
      }

      const int num_layers = layout_.num_layers();
      // Dynamic KV cache reshaping is supported when all KV caches share a
      // uniform capacity (`active_len`), or when local sliding-window layers
      // carry separate `local_attention_mask` inputs reshaped to
      // `local_active_len`.
      const bool can_dynamic_kv_reshape =
          layout_.HasUniformKvCacheCapacity(state_->max_seq_len()) ||
          layout_.HasLocalAttentionInputs();
      const bool contiguous_kv = state_->ContiguousKvForSequence(
          inputs.start_pos,
          state_->allow_dynamic_kv_reshape() && can_dynamic_kv_reshape);
      const bool use_dynamic_kv_reshape =
          graph_.cache_len > 0 && can_dynamic_kv_reshape && contiguous_kv &&
          inputs.start_pos >= 0;
      const int eff_max_cap =
          layout_.EffectiveMaxCacheLen(state_->max_seq_len());
      const int active_len =
          use_dynamic_kv_reshape
              ? state_->KvStride(std::min(inputs.start_pos, eff_max_cap),
                                 eff_max_cap)
              : eff_max_cap;

      auto update_mask = [](std::vector<float>* dst, int start_pos, int q_len,
                            int active_cap, int sliding_window, int max_cap) {
        // Fast path: every cached slot `[0, start_pos)` is visible, which for
        // sliding-window layers only holds before the window starts dropping
        // tokens (`start_pos < sliding_window`).
        if (q_len == 1 && sliding_window != 1 && start_pos > 0 &&
            (sliding_window <= 0 ||
             (start_pos <= max_cap && start_pos < sliding_window))) {
          dst->resize(static_cast<size_t>(active_cap + 1));
          const int valid = std::min(start_pos, active_cap);
          std::fill_n(dst->data(), valid, 0.0f);
          std::fill_n(dst->data() + valid, active_cap - valid, -1e9f);
          (*dst)[active_cap] = 0.0f;
          return;
        }
        const std::vector<float> built =
            CausalRingBufferMask(start_pos, q_len, active_cap, sliding_window);
        dst->resize(built.size());
        std::copy(built.begin(), built.end(), dst->begin());
      };

      if (use_dynamic_kv_reshape) {
        const int32_t mask_shape[4] = {1, 1, graph_.seq_len,
                                       active_len + graph_.seq_len};
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeReshapeInput(graph_.inputs.attention_mask, mask_shape));
        has_reshaped_inputs_ = true;
        update_mask(&zero_mask_, inputs.start_pos, graph_.seq_len, active_len,
                    uniform_sliding_window_, eff_max_cap);
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.attention_mask, zero_mask_));
        if (layout_.HasLocalAttentionInputs()) {
          const int local_max_cap =
              layout_.LocalMaskCacheLen(state_->max_seq_len());
          const int local_active_len = state_->KvStride(
              std::min(inputs.start_pos, local_max_cap), local_max_cap);
          const int32_t local_mask_shape[4] = {
              1, 1, graph_.seq_len, local_active_len + graph_.seq_len};
          LRT_TENSOR_RETURN_IF_ERROR(MaybeReshapeInput(
              graph_.inputs.local_attention_mask, local_mask_shape));
          update_mask(&local_zero_mask_, inputs.start_pos, graph_.seq_len,
                      local_active_len, layout_.local_sliding_window,
                      local_max_cap);
          LRT_TENSOR_RETURN_IF_ERROR(MaybeSetInput(
              graph_.inputs.local_attention_mask, local_zero_mask_));
        }
      } else {
        if (has_reshaped_inputs_) {
          LRT_TENSOR_RETURN_IF_ERROR(RestoreStaticInputShapes());
          has_reshaped_inputs_ = false;
        }
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.attention_mask, flat_head[1]));
        if (layout_.HasLocalAttentionInputs()) {
          LRT_TENSOR_RETURN_IF_ERROR(
              MaybeSetInput(graph_.inputs.local_attention_mask,
                            flat_head[local_mask_head_idx]));
        }
      }

      // 2. Bind per-layer state inputs (when `cache_len > 0`) and zero-copy
      //    ping-pong output buffers for `conv_state` / `recurrent_state`.
      //    A sequence truncated since the last pass (`Truncate`) first moves
      //    its kept KV tokens to the head stride of the shorter sequence.
      if (inputs.start_pos < state_->kv_sequence_len()) {
        state_->TruncateKvTokens(layout_, std::max(0, inputs.start_pos),
                                 contiguous_kv);
      }
      const int in_bank = state_->state_bank();
      const int out_bank = graph_.cache_len == 0 ? 0 : (1 - in_bank);
      for (int l = 0; l < num_layers; ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (spec.IsNone()) continue;
        if (spec.IsKvCache()) {
          if (graph_.cache_len > 0) {
            const int cap_l = spec.EffectiveCacheLen(state_->max_seq_len());
            const int layer_len =
                use_dynamic_kv_reshape
                    ? state_->KvStride(std::min(inputs.start_pos, cap_l), cap_l)
                    : cap_l;
            if (use_dynamic_kv_reshape) {
              const int32_t k_shape[4] = {1, spec.num_kv_heads, layer_len,
                                          spec.head_dim};
              const int32_t v_shape[4] = {1, spec.EffectiveValueNumKvHeads(),
                                          layer_len, spec.head_dim};
              LRT_TENSOR_RETURN_IF_ERROR(
                  MaybeReshapeInput(graph_.inputs.key_caches[l], k_shape));
              LRT_TENSOR_RETURN_IF_ERROR(
                  MaybeReshapeInput(graph_.inputs.value_caches[l], v_shape));
            }
            const size_t k_floats =
                static_cast<size_t>(spec.KvCacheSize(layer_len));
            const size_t v_floats =
                static_cast<size_t>(spec.ValueCacheSize(layer_len));
            const absl::Span<const float> key_span =
                state_->key_cache_span(l, k_floats);
            const absl::Span<const float> value_span =
                state_->value_cache_span(l, v_floats);
            LRT_TENSOR_RETURN_IF_ERROR(
                MaybeSetInput(graph_.inputs.key_caches[l], key_span));
            LRT_TENSOR_RETURN_IF_ERROR(
                MaybeSetInput(graph_.inputs.value_caches[l], value_span));
          }
        } else {
          if (graph_.cache_len > 0) {
            const absl::Span<const float> conv_span =
                state_->conv_state_span(l, in_bank);
            LRT_TENSOR_RETURN_IF_ERROR(
                runner_.SetInput(graph_.inputs.conv_states[l], conv_span));
            if (spec.HasRecurrentState()) {
              const absl::Span<const float> rec_span =
                  state_->recurrent_state_span(l, in_bank);
              LRT_TENSOR_RETURN_IF_ERROR(runner_.SetInput(
                  graph_.inputs.recurrent_states[l], rec_span));
            }
          }
          LRT_TENSOR_RETURN_IF_ERROR(
              runner_.SetOutput(graph_.outputs.conv_states[l],
                                state_->conv_state_bytes(l, out_bank)));
          if (spec.HasRecurrentState()) {
            LRT_TENSOR_RETURN_IF_ERROR(
                runner_.SetOutput(graph_.outputs.recurrent_states[l],
                                  state_->recurrent_state_bytes(l, out_bank)));
          }
        }
      }

      // 3. Execute the XNNPACK runtime.
      LRT_TENSOR_RETURN_IF_ERROR(runner_.Run());
      state_->set_state_bank(out_bank);

      // 4. Update the backend-owned KV cache buffers from the current tokens'
      //    K/V outputs (`conv_state` and `recurrent_state` were already written
      //    directly into `out_bank` during `runner_.Run()`).
      for (int l = 0; l < num_layers; ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (!spec.IsKvCache()) continue;
        LRT_TENSOR_ASSIGN_OR_RETURN(
            LockedBufferSpan<const float> new_k,
            runner_.ReadOutputAs<float>(graph_.outputs.key_caches[l]));
        LRT_TENSOR_ASSIGN_OR_RETURN(
            LockedBufferSpan<const float> new_v,
            runner_.ReadOutputAs<float>(graph_.outputs.value_caches[l]));
        state_->AppendKvTokens(l, spec, inputs.start_pos, graph_.seq_len, new_k,
                               new_v, contiguous_kv);
      }

      // 5. Read back ONLY `logits` (or greedy argmax in-place).
      ForwardOutputs outputs;
      if (inputs.skip_logits) {
        return outputs;
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          LockedBufferSpan<const float> logits_span,
          runner_.ReadOutputAs<float>(graph_.outputs.logits));
      // Prefix argmax (`sample_argmax_prefix_channels > 0`) is not
      // implemented here, so return the full logits in that case.
      if (inputs.sample_argmax_only &&
          inputs.sample_argmax_prefix_channels <= 0 &&
          layout_.vocab_size > 0 &&
          logits_span.size() >= static_cast<size_t>(layout_.vocab_size)) {
        const size_t vocab = static_cast<size_t>(layout_.vocab_size);
        const absl::Span<const float> all_logits =
            absl::MakeConstSpan(logits_span.data(), logits_span.size());
        const auto row_argmax = [](absl::Span<const float> row) {
          return static_cast<int>(std::distance(
              row.begin(), std::max_element(row.begin(), row.end())));
        };
        outputs.sampled_token = row_argmax(all_logits.last(vocab));
        // Per the `ForwardInputs::sample_argmax_only` contract, also return
        // the argmax of every position when all positions' logits exist.
        if (!inputs.last_token_logits_only) {
          const size_t rows = all_logits.size() / vocab;
          outputs.sampled_tokens.reserve(rows);
          for (size_t r = 0; r < rows; ++r) {
            outputs.sampled_tokens.push_back(
                row_argmax(all_logits.subspan(r * vocab, vocab)));
          }
        }
        return outputs;
      }
      outputs.logits.assign(logits_span.begin(), logits_span.end());
      return outputs;
    }

   private:
    void ReserveMasks() {
      if (graph_.cache_len > 0) {
        const int max_cap = layout_.EffectiveMaxCacheLen(graph_.cache_len);
        zero_mask_.reserve(static_cast<size_t>(graph_.seq_len) *
                           (max_cap + graph_.seq_len));
        if (layout_.HasLocalAttentionInputs()) {
          const int local_cap = layout_.LocalMaskCacheLen(graph_.cache_len);
          local_zero_mask_.reserve(static_cast<size_t>(graph_.seq_len) *
                                   (local_cap + graph_.seq_len));
        }
      }
    }

    bool HasGraphInput(const TensorHandle& handle) const {
      return handle.GetStatus().ok() && runner_.graph().Lookup(handle).ok();
    }

    absl::Status MaybeSetInput(const TensorHandle& handle,
                               absl::Span<const float> data) {
      if (!HasGraphInput(handle)) return absl::OkStatus();
      return runner_.SetInput(handle, data);
    }

    absl::Status MaybeReshapeInput(const TensorHandle& handle,
                                   absl::Span<const int32_t> shape) {
      if (!HasGraphInput(handle)) return absl::OkStatus();
      return runner_.ReshapeInput(handle, shape);
    }

    absl::Status RestoreStaticInputShapes() {
      if (graph_.cache_len <= 0) return absl::OkStatus();
      const int mask_cache_len = layout_.EffectiveMaxCacheLen(graph_.cache_len);
      const int32_t mask_shape[4] = {1, 1, graph_.seq_len,
                                     mask_cache_len + graph_.seq_len};
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeReshapeInput(graph_.inputs.attention_mask, mask_shape));
      if (layout_.HasLocalAttentionInputs()) {
        const int local_mask_cache_len =
            layout_.LocalMaskCacheLen(graph_.cache_len);
        const int32_t local_mask_shape[4] = {
            1, 1, graph_.seq_len, local_mask_cache_len + graph_.seq_len};
        LRT_TENSOR_RETURN_IF_ERROR(MaybeReshapeInput(
            graph_.inputs.local_attention_mask, local_mask_shape));
      }
      for (int l = 0; l < layout_.num_layers(); ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (!spec.IsKvCache()) continue;
        const int cap_l = spec.EffectiveCacheLen(graph_.cache_len);
        const int32_t k_shape[4] = {1, spec.num_kv_heads, cap_l, spec.head_dim};
        const int32_t v_shape[4] = {1, spec.EffectiveValueNumKvHeads(), cap_l,
                                    spec.head_dim};
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeReshapeInput(graph_.inputs.key_caches[l], k_shape));
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeReshapeInput(graph_.inputs.value_caches[l], v_shape));
      }
      return absl::OkStatus();
    }

    DecoderLayout layout_;
    ForwardGraph<XnnpackMixinTag> graph_;
    std::shared_ptr<xnnpack_internal::SharedXnnpackState> state_;
    XnnpackRunner runner_;
    int pass_threads_ = 1;
    std::optional<xnnpack_internal::XnnpackCompileStats> compile_stats_;
    int uniform_sliding_window_ = 0;
    bool has_reshaped_inputs_ = false;
    std::vector<float> zero_mask_;
    std::vector<float> local_zero_mask_;
  };

  XnnpackBackendOptions options_;
  std::shared_ptr<xnnpack_internal::SharedXnnpackState> state_;
};

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_XNNPACK_RUNTIME_BACKEND_H_
