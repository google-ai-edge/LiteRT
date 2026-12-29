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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_YNNPACK_RUNTIME_BACKEND_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_YNNPACK_RUNTIME_BACKEND_H_

// `RuntimeBackend` over the direct YNNPACK runner, for any decoder that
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
// Shares one spin-before-sleep `YnnpackScheduler` + `ynn_threadpool_t` and
// backend-owned 64-byte-aligned KV/conv/recurrent state buffers across all
// compiled passes, compiles on a 64 MB stack worker thread to prevent Slinky
// recursive simplification from overflowing small OS stacks, and detaches
// Tensor IR graph producers after lowering.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/ynnpack/arithmetic.h"  // IWYU pragma: keep
#include "tensor/buffer.h"
#include "tensor/examples/ops/transformer/transformer_ops_ynnpack.h"  // IWYU pragma: keep
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/ynnpack_partitioned_runner.h"
#include "tensor/runners/ynnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace slinky {
class thread_pool_impl;
}  // namespace slinky

namespace litert::tensor::models::common {

// YNNPACK's compile time grows faster than linearly with the subgraph size.
inline constexpr int kDefaultYnnpackPartitionChunks = 18;

struct YnnpackBackendOptions {
  // YNNPACK threadpool size (invoking thread + `num_threads - 1` workers);
  // <= 1 runs single-threaded.
  int num_threads = 1;
  // Optional separate threadpool size for single-token decode (`seq_len == 1`).
  // 0 reuses `num_threads`.
  int decode_num_threads = 0;
  // Per-token KV cache reshaping (binding only the active cache prefix) is
  // disabled once any compiled chunk has more values than this.
  int max_values_for_dynamic_kv_reshape = 2048;
  // Splits each compiled pass into up to this many YNNPACK runtimes that
  // compile in parallel (see `PartitionedYnnpackRunner`); <= 1 compiles each
  // pass as a single runtime.
  int partition_chunks = kDefaultYnnpackPartitionChunks;
};

namespace ynnpack_internal {

// Runs `fn`; `YnnpackRunner::PrepareRuntime()` already executes YNNPACK/Slinky
// graph optimization and compilation on a large-stack thread via
// `internal::RunWithStackSize()`.
absl::Status RunWithLargeStack(absl::FunctionRef<absl::Status()> fn);

// Shared YNNPACK threadpool and backend-owned sequence state buffers across all
// compiled passes of a single `YnnpackRuntimeBackend`.
class SharedYnnpackState {
 public:
  explicit SharedYnnpackState(int num_threads = 1, int decode_num_threads = 0);

  SharedYnnpackState(const SharedYnnpackState&) = delete;
  SharedYnnpackState& operator=(const SharedYnnpackState&) = delete;

  ~SharedYnnpackState();

  absl::Status EnsureInitialized();

  // Runtime threadpool of prefill passes (spin-before-sleep
  // `YnnpackScheduler`), or null when single-threaded.
  ynn_threadpool_t threadpool() const { return threadpool_.get(); }
  // Runtime threadpool of a pass of `seq_len` tokens (`decode_num_threads`
  // for single-token decode passes when set).
  ynn_threadpool_t threadpool_for_pass(int seq_len) const;

  // Compilation-scoped thread-safe work-stealing `slinky::thread_pool_impl`
  // so concurrent chunk compilations can fold constants across all cores
  // without keeping idle worker threads alive for the model lifetime.
  class ScopedCompilePool {
   public:
    explicit ScopedCompilePool(int num_threads);
    ~ScopedCompilePool();
    ScopedCompilePool(ScopedCompilePool&& other) noexcept;
    ScopedCompilePool& operator=(ScopedCompilePool&& other) noexcept;
    ScopedCompilePool(const ScopedCompilePool&) = delete;
    ScopedCompilePool& operator=(const ScopedCompilePool&) = delete;

    // Null when single-threaded (`num_threads <= 1`).
    ynn_threadpool_t get() const { return threadpool_; }

   private:
    std::unique_ptr<slinky::thread_pool_impl> pool_;
    ynn_threadpool_t threadpool_ = nullptr;
  };

  ScopedCompilePool CreateCompilePool() const {
    return ScopedCompilePool(num_threads_);
  }

  int max_seq_len() const { return max_seq_len_; }
  int state_bank() const { return state_bank_; }
  void set_state_bank(int bank) { state_bank_ = bank & 1; }
  bool allow_dynamic_kv_reshape() const { return allow_dynamic_kv_reshape_; }
  void set_allow_dynamic_kv_reshape(bool allow) {
    allow_dynamic_kv_reshape_ = allow;
  }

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

  // Writes `seq_len` new K/V tokens (`[num_kv_heads, seq_len, head_dim]`)
  // starting at sequence position `start_pos` into the caches of `layer`.
  absl::Status AppendKvTokens(int layer, const LayerStateSpec& spec,
                              int start_pos, int seq_len,
                              absl::Span<const float> new_k,
                              absl::Span<const float> new_v,
                              bool contiguous_active_prefix);

  int kv_sequence_len() const { return kv_sequence_len_; }

  void TruncateKvTokens(const DecoderLayout& layout, int sequence_len,
                        bool contiguous_active_prefix);

 private:
  static constexpr size_t kAlignment = 64;
  static constexpr size_t kExtraPaddingBytes = 64;

  struct AlignedDeleter {
    void operator()(std::byte* ptr) const;
  };
  using AlignedBuffer = std::unique_ptr<std::byte[], AlignedDeleter>;

  static AlignedBuffer AllocateAligned(size_t n);
  static AlignedBuffer AllocateAlignedFloats(size_t n_floats);
  static void AppendSingleKvBuffer(float* cache_buf, const LayerStateSpec& spec,
                                   int num_kv_heads, int cap_l, int start_pos,
                                   int seq_len, absl::Span<const float> new_kv,
                                   bool contiguous_active_prefix);

  bool initialized_ = false;
  int num_threads_ = 1;
  int decode_num_threads_ = 0;
  std::unique_ptr<YnnpackScheduler> scheduler_;
  YnnpackRunner::ThreadpoolPtr threadpool_ = nullptr;
  std::unique_ptr<YnnpackScheduler> decode_scheduler_;
  YnnpackRunner::ThreadpoolPtr decode_threadpool_ = nullptr;

  int max_seq_len_ = 0;
  int num_layers_ = 0;
  int state_bank_ = 0;
  int kv_sequence_len_ = 0;
  bool allow_dynamic_kv_reshape_ = true;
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
};

struct YnnpackCompileStats {
  int64_t build_us = 0;
  int64_t create_us = 0;
  PartitionedYnnpackRunner::PrepareStats prepare;
};

// Serializes `stats` into a content-free JSON object for
// `ForwardPass::PerformanceReportJson()`.
std::string FormatYnnpackPerformanceReportJson(
    const YnnpackCompileStats& stats);

template <class T, class = void>
struct HasEmbeddingTensorName : std::false_type {};
template <class T>
struct HasEmbeddingTensorName<T, std::void_t<decltype(T::EmbeddingTensorName())>>
    : std::true_type {};

template <class T, class = void>
struct HasBuildForwardGraph6 : std::false_type {};
template <class T>
struct HasBuildForwardGraph6<
    T, std::void_t<decltype(T::template BuildForwardGraph<YnnpackMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, bool{}, bool{}))>> : std::true_type {};

template <class T, class = void>
struct HasBuildForwardGraph5 : std::false_type {};
template <class T>
struct HasBuildForwardGraph5<
    T, std::void_t<decltype(T::template BuildForwardGraph<YnnpackMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, bool{}))>> : std::true_type {};

}  // namespace ynnpack_internal

template <class ModelTraits>
class YnnpackRuntimeBackend
    : public RuntimeBackend<typename ModelTraits::Config> {
 public:
  using Config = typename ModelTraits::Config;

  explicit YnnpackRuntimeBackend(YnnpackBackendOptions options = {})
      : options_(std::move(options)),
        state_(std::make_shared<ynnpack_internal::SharedYnnpackState>(
            options_.num_threads, options_.decode_num_threads)) {}

  absl::string_view Name() const override { return "ynnpack"; }

  void SetPerformanceReporting(bool enabled) override {
    performance_reporting_ = enabled;
  }

  void set_max_values_for_dynamic_kv_reshape(int max_values) {
    options_.max_values_for_dynamic_kv_reshape = max_values;
  }

  bool SupportsDeviceState() const override { return true; }
  bool SharesWeightsAcrossPasses() const override { return true; }
  bool SupportsBlockwiseInt2() const override { return true; }
  bool SupportsNativeSubblockQuantization() const override { return true; }

  absl::Status ResetState(const Config& config, int max_seq_len) override {
    LRT_TENSOR_RETURN_IF_ERROR(state_->EnsureInitialized());
    return state_->ResetState(ModelTraits::Layout(config), max_seq_len);
  }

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

  absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> CompileBatch(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      absl::Span<const typename RuntimeBackend<Config>::CompilePassSpec> specs)
      override {
    LRT_TENSOR_RETURN_IF_ERROR(state_->EnsureInitialized());
    if (specs.empty()) return std::vector<std::unique_ptr<ForwardPass>>{};

    struct PreparedPass {
      int seq_len = 0;
      DecoderLayout layout;
      ForwardGraph<YnnpackMixinTag> graph;
      ynnpack_internal::PartitionedYnnpackRunner runner;
      int64_t build_us = 0;
      int64_t create_us = 0;
    };
    absl::string_view protected_name = "";
    if constexpr (ynnpack_internal::HasEmbeddingTensorName<ModelTraits>::value) {
      protected_name = ModelTraits::EmbeddingTensorName();
    }

    // Phase 1 (sequential): build every pass's Tensor API graph and lower into
    // YNNPACK subgraphs before running `PrepareRuntimes()`, so fused weight
    // buffers (`qkv`, `gate_up`) stay live in `FusedFcWeightCache` across all
    // passes and hit YNNPACK's `constant_cache()` on Pass 2+.
    std::vector<PreparedPass> prepared;
    prepared.reserve(specs.size());
    std::vector<std::shared_ptr<Buffer>> packed_buffers;
    int chunks = options_.partition_chunks;
    if (const char* env_chunks = std::getenv("LRT_YNN_CHUNKS");
        env_chunks != nullptr && env_chunks[0] != '\0') {
      int parsed = 0;
      if (absl::SimpleAtoi(env_chunks, &parsed) && parsed > 0) {
        chunks = parsed;
      }
    }
    const bool timing = std::getenv("LRT_INIT_TIMING") != nullptr;
    const bool report = performance_reporting_;
    for (const auto& spec : specs) {
      const absl::Time t_build =
          (timing || report) ? absl::Now() : absl::InfinitePast();
      LRT_TENSOR_ASSIGN_OR_RETURN(
          ForwardGraph<YnnpackMixinTag> graph,
          BuildPassGraph(config, weights, spec.seq_len, spec.cache_len,
                         spec.last_token_logits_only, spec.kv_only_prefix));
      const absl::Time t_create =
          (timing || report) ? absl::Now() : absl::InfinitePast();
      DecoderLayout layout = ModelTraits::Layout(config);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          ynnpack_internal::PartitionedYnnpackRunner runner,
          ynnpack_internal::PartitionedYnnpackRunner::Create(
              graph.output_handles, chunks));
      const absl::Time t_created =
          (timing || report) ? absl::Now() : absl::InfinitePast();
      if (timing) {
        ABSL_LOG(INFO) << "LRT_INIT_TIMING ynn_pass seq=" << spec.seq_len
                       << " build_ms="
                       << absl::ToDoubleMilliseconds(t_create - t_build)
                       << " create_ms="
                       << absl::ToDoubleMilliseconds(t_created - t_create)
                       << " chunks=" << runner.num_chunks()
                       << " total_vals=" << runner.num_values()
                       << " max_chunk_vals=" << runner.max_chunk_values();
      }
      // `LRT_YNN_DYNAMIC_KV=0` forces full-capacity KV binding (no per-token
      // reshapes of every chunk runtime).
      const char* dyn_kv_env = std::getenv("LRT_YNN_DYNAMIC_KV");
      const bool force_static_kv =
          dyn_kv_env != nullptr && absl::string_view(dyn_kv_env) == "0";
      if (force_static_kv ||
          runner.max_chunk_values() >
              static_cast<size_t>(options_.max_values_for_dynamic_kv_reshape)) {
        state_->set_allow_dynamic_kv_reshape(false);
      }
      runner.CollectPackedOnlyBuffers(protected_name, &packed_buffers);
      DetachCompiledGraphProducers(graph.output_handles);
      prepared.push_back(PreparedPass{
          .seq_len = spec.seq_len,
          .layout = std::move(layout),
          .graph = std::move(graph),
          .runner = std::move(runner),
          .build_us =
              report ? absl::ToInt64Microseconds(t_create - t_build) : 0,
          .create_us =
              report ? absl::ToInt64Microseconds(t_created - t_create) : 0,
      });
    }

    // Phase 2: prepare the passes one after another (each compiles its chunks
    // concurrently across all cores). Pass 0 populates YNNPACK's global
    // `constant_cache()` with every packed weight, so later passes reuse them
    // instead of packing duplicate copies (compiling passes concurrently
    // saves ~15% init time but raises peak RAM by ~700 MB on Gemma 4 E2B).
    // The compile pool is scoped to this call so its worker threads exit once
    // compilation completes.
    const ynnpack_internal::SharedYnnpackState::ScopedCompilePool compile_pool =
        state_->CreateCompilePool();
    std::vector<std::unique_ptr<ForwardPass>> passes;
    passes.reserve(prepared.size());
    for (PreparedPass& item : prepared) {
      std::optional<ynnpack_internal::YnnpackCompileStats> compile_stats;
      ynnpack_internal::PartitionedYnnpackRunner::PrepareStats* stats_ptr =
          nullptr;
      if (report) {
        compile_stats.emplace();
        compile_stats->build_us = item.build_us;
        compile_stats->create_us = item.create_us;
        stats_ptr = &compile_stats->prepare;
      }
      LRT_TENSOR_RETURN_IF_ERROR(item.runner.PrepareRuntimes(
          state_->threadpool_for_pass(item.seq_len), compile_pool.get(),
          stats_ptr));
      passes.push_back(std::make_unique<Pass>(
          std::move(item.layout), std::move(item.graph), std::move(item.runner),
          state_, std::move(compile_stats)));
    }

    // Advise the OS to drop clean file-backed pages for `packed_only` weights
    // once every pass has finished packing them. Limit release to
    // address-stable mappings (`HasStableAddressAfterRelease()`, e.g.,
    // `TfliteMappedBuffer`) so heap-backed lazy weight buffers and
    // `BlockwiseQuantization` scales are not freed back to the allocator while
    // YNNPACK's pointer-keyed `constant_cache()` holds references to them.
    absl::flat_hash_set<const Buffer*> released;
    released.reserve(packed_buffers.size());
    for (const std::shared_ptr<Buffer>& buf : packed_buffers) {
      if (buf != nullptr && buf->HasStableAddressAfterRelease() &&
          released.insert(buf.get()).second) {
        buf->ReleaseMaterializedData();
      }
    }
    return passes;
  }

  using RuntimeBackend<typename ModelTraits::Config>::Compile;

 private:
  absl::StatusOr<ForwardGraph<YnnpackMixinTag>> BuildPassGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only,
      bool kv_only_prefix) {
    if constexpr (ynnpack_internal::HasBuildForwardGraph6<ModelTraits>::value) {
      return ModelTraits::template BuildForwardGraph<YnnpackMixinTag>(
          config, weights, seq_len, cache_len, last_token_logits_only,
          kv_only_prefix);
    } else if constexpr (ynnpack_internal::HasBuildForwardGraph5<
                             ModelTraits>::value) {
      (void)kv_only_prefix;
      return ModelTraits::template BuildForwardGraph<YnnpackMixinTag>(
          config, weights, seq_len, cache_len, last_token_logits_only);
    } else {
      (void)last_token_logits_only;
      (void)kv_only_prefix;
      return ModelTraits::template BuildForwardGraph<YnnpackMixinTag>(
          config, weights, seq_len, cache_len);
    }
  }

  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileInternal(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only,
      bool kv_only_prefix) {
    const typename RuntimeBackend<Config>::CompilePassSpec spec{
        .seq_len = seq_len,
        .cache_len = cache_len,
        .last_token_logits_only = last_token_logits_only,
        .kv_only_prefix = kv_only_prefix,
    };
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<ForwardPass>> passes,
        CompileBatch(config, weights, absl::MakeConstSpan(&spec, 1)));
    return std::move(passes.front());
  }

  class Pass : public ForwardPass {
   public:
    Pass(DecoderLayout layout, ForwardGraph<YnnpackMixinTag> graph,
         ynnpack_internal::PartitionedYnnpackRunner runner,
         std::shared_ptr<ynnpack_internal::SharedYnnpackState> state,
         std::optional<ynnpack_internal::YnnpackCompileStats> compile_stats =
             std::nullopt)
        : state_(std::move(state)),
          layout_(std::move(layout)),
          graph_(std::move(graph)),
          runner_(std::move(runner)),
          compile_stats_(std::move(compile_stats)),
          uniform_kv_capacity_(
              layout_.HasUniformKvCacheCapacity(graph_.cache_len)),
          uniform_sliding_window_(layout_.UniformSlidingWindow()) {}

    std::string PerformanceReportJson() const override {
      if (!compile_stats_.has_value()) return {};
      return ynnpack_internal::FormatYnnpackPerformanceReportJson(
          *compile_stats_);
    }

    absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
      const bool use_device_state =
          state_ != nullptr && state_->max_seq_len() > 0 &&
          inputs.key_caches.empty() && inputs.value_caches.empty() &&
          inputs.conv_states.empty() && inputs.recurrent_states.empty();

      if (!use_device_state) {
        return RunStateless(inputs);
      }

      if (inputs.start_pos < 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("YnnpackRuntimeBackend: start_pos must be >= 0, got ",
                         inputs.start_pos));
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<absl::Span<const float>> flat_head,
          FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
      LRT_TENSOR_RETURN_IF_ERROR(BindHeadInputs(flat_head));

      const bool contiguous_kv = state_->ContiguousKvForSequence(
          inputs.start_pos,
          state_->allow_dynamic_kv_reshape() &&
              layout_.HasUniformKvCacheCapacity(state_->max_seq_len()));
      const bool use_dynamic_kv_reshape =
          graph_.cache_len > 0 && uniform_kv_capacity_ && contiguous_kv &&
          inputs.start_pos >= 0;
      const int eff_max_cap =
          layout_.EffectiveMaxCacheLen(state_->max_seq_len());
      const int active_len =
          use_dynamic_kv_reshape
              ? std::max(1, std::min(inputs.start_pos, eff_max_cap))
              : eff_max_cap;
      LRT_TENSOR_RETURN_IF_ERROR(BindAttentionMasks(
          inputs, flat_head, use_dynamic_kv_reshape, active_len));

      if (inputs.start_pos < state_->kv_sequence_len()) {
        state_->TruncateKvTokens(layout_, std::max(0, inputs.start_pos),
                                 contiguous_kv);
      }
      const int in_bank = state_->state_bank();
      const int out_bank = graph_.cache_len == 0 ? 0 : (1 - in_bank);
      LRT_TENSOR_RETURN_IF_ERROR(
          BindLayerStates(inputs, use_dynamic_kv_reshape, in_bank, out_bank));

      LRT_TENSOR_RETURN_IF_ERROR(runner_.Run());
      state_->set_state_bank(out_bank);
      LRT_TENSOR_RETURN_IF_ERROR(AppendKvOutputs(inputs, contiguous_kv));
      return ReadLogitsOrSample(inputs);
    }

   private:
    // Executes a stateless pass using caller-provided host caches/states,
    // restoring static input shapes and clearing any non-owning state outputs
    // bound by prior device-state runs.
    absl::StatusOr<ForwardOutputs> RunStateless(const ForwardInputs& inputs) {
      if (has_reshaped_inputs_) {
        LRT_TENSOR_RETURN_IF_ERROR(RestoreStaticInputShapes());
        has_reshaped_inputs_ = false;
      }
      LRT_TENSOR_RETURN_IF_ERROR(ClearExternalStateOutputs());
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<absl::Span<const float>> flat,
          FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
      if (flat.size() != graph_.input_handles.size()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "YnnpackRuntimeBackend: expected ", graph_.input_handles.size(),
            " input spans (stateless host caches required), got ",
            flat.size()));
      }
      for (size_t i = 0; i < flat.size(); ++i) {
        if (!HasGraphInput(graph_.input_handles[i])) continue;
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

    // Rebinds non-owning `conv_states`/`recurrent_states` external output views
    // installed by device-state runs onto pass-owned scratch buffers so
    // subsequent stateless runs never mutate `SharedYnnpackState`.
    absl::Status ClearExternalStateOutputs() {
      if (!has_external_state_outputs_) return absl::OkStatus();
      stateless_state_outputs_.clear();
      stateless_state_outputs_.reserve(
          static_cast<size_t>(layout_.num_layers()) * 2);
      const auto rebind_scratch = [&](const TensorHandle& handle,
                                      size_t num_bytes) -> absl::Status {
        if (!handle.GetStatus().ok() || num_bytes == 0) {
          return absl::OkStatus();
        }
        stateless_state_outputs_.emplace_back(num_bytes);
        return runner_.SetOutput(
            handle, absl::MakeSpan(stateless_state_outputs_.back()));
      };
      for (int l = 0; l < layout_.num_layers(); ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (spec.IsNone() || spec.IsKvCache()) continue;
        if (static_cast<size_t>(l) < graph_.outputs.conv_states.size()) {
          LRT_TENSOR_RETURN_IF_ERROR(
              rebind_scratch(graph_.outputs.conv_states[l],
                             state_->conv_state_bytes(l, 0).size()));
        }
        if (spec.HasRecurrentState() &&
            static_cast<size_t>(l) < graph_.outputs.recurrent_states.size()) {
          LRT_TENSOR_RETURN_IF_ERROR(
              rebind_scratch(graph_.outputs.recurrent_states[l],
                             state_->recurrent_state_bytes(l, 0).size()));
        }
      }
      has_external_state_outputs_ = false;
      return absl::OkStatus();
    }

    static constexpr size_t kLocalAttentionMaskHeadIdx = 4;

    // Binds token embeddings, RoPE tables, and optional local-attention or
    // per-layer inputs for a device-state run.
    absl::Status BindHeadInputs(
        absl::Span<const absl::Span<const float>> flat_head) {
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.embedded_input, flat_head[0]));
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.rope_cos, flat_head[2]));
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.rope_sin, flat_head[3]));
      size_t head_idx = kLocalAttentionMaskHeadIdx;
      if (layout_.HasLocalAttentionInputs()) {
        // `flat_head[kLocalAttentionMaskHeadIdx]` is `local_attention_mask`,
        // bound in `BindAttentionMasks`.
        ++head_idx;
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.local_rope_cos, flat_head[head_idx++]));
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.local_rope_sin, flat_head[head_idx++]));
      }
      if (layout_.HasPerLayerInputs()) {
        LRT_TENSOR_RETURN_IF_ERROR(MaybeSetInput(graph_.inputs.per_layer_inputs,
                                                 flat_head[head_idx++]));
      }
      return absl::OkStatus();
    }

    // Configures global and optional local attention masks, dynamically
    // reshaping mask inputs to the active KV prefix when enabled.
    absl::Status BindAttentionMasks(
        const ForwardInputs& inputs,
        absl::Span<const absl::Span<const float>> flat_head,
        bool use_dynamic_kv_reshape, int active_len) {
      if (use_dynamic_kv_reshape) {
        const int32_t mask_shape[4] = {1, 1, graph_.seq_len,
                                       active_len + graph_.seq_len};
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeReshapeInput(graph_.inputs.attention_mask, mask_shape));
        has_reshaped_inputs_ = true;
        if (graph_.seq_len == 1 &&
            (uniform_sliding_window_ <= 0 ||
             active_len < uniform_sliding_window_) &&
            inputs.start_pos > 0) {
          zero_mask_.assign(static_cast<size_t>(active_len + 1), 0.0f);
        } else {
          zero_mask_ =
              CausalRingBufferMask(inputs.start_pos, graph_.seq_len, active_len,
                                   uniform_sliding_window_);
        }
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.attention_mask, zero_mask_));
        if (layout_.HasLocalAttentionInputs()) {
          LRT_TENSOR_RETURN_IF_ERROR(MaybeReshapeInput(
              graph_.inputs.local_attention_mask, mask_shape));
          if (graph_.seq_len == 1 &&
              (layout_.local_sliding_window <= 0 ||
               active_len < layout_.local_sliding_window) &&
              inputs.start_pos > 0) {
            local_zero_mask_.assign(static_cast<size_t>(active_len + 1), 0.0f);
          } else {
            local_zero_mask_ =
                CausalRingBufferMask(inputs.start_pos, graph_.seq_len,
                                     active_len, layout_.local_sliding_window);
          }
          LRT_TENSOR_RETURN_IF_ERROR(MaybeSetInput(
              graph_.inputs.local_attention_mask, local_zero_mask_));
        }
        return absl::OkStatus();
      }
      if (has_reshaped_inputs_) {
        LRT_TENSOR_RETURN_IF_ERROR(RestoreStaticInputShapes());
        has_reshaped_inputs_ = false;
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          MaybeSetInput(graph_.inputs.attention_mask, flat_head[1]));
      if (layout_.HasLocalAttentionInputs()) {
        LRT_TENSOR_RETURN_IF_ERROR(
            MaybeSetInput(graph_.inputs.local_attention_mask,
                          flat_head[kLocalAttentionMaskHeadIdx]));
      }
      return absl::OkStatus();
    }

    // Binds per-layer KV caches and double-buffered conv/recurrent state
    // inputs and outputs owned by `state_`.
    absl::Status BindLayerStates(const ForwardInputs& inputs,
                                 bool use_dynamic_kv_reshape, int in_bank,
                                 int out_bank) {
      const int num_layers = layout_.num_layers();
      for (int l = 0; l < num_layers; ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (spec.IsNone()) continue;
        if (spec.IsKvCache()) {
          if (graph_.cache_len > 0) {
            const int cap_l = spec.EffectiveCacheLen(state_->max_seq_len());
            const int layer_len =
                use_dynamic_kv_reshape
                    ? std::max(1, std::min(inputs.start_pos, cap_l))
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
            LRT_TENSOR_RETURN_IF_ERROR(
                MaybeSetInput(graph_.inputs.key_caches[l],
                              state_->key_cache_span(l, k_floats)));
            LRT_TENSOR_RETURN_IF_ERROR(
                MaybeSetInput(graph_.inputs.value_caches[l],
                              state_->value_cache_span(l, v_floats)));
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
          has_external_state_outputs_ = true;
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
      return absl::OkStatus();
    }

    // Appends each KV-cache layer's newly computed K/V outputs into `state_`.
    absl::Status AppendKvOutputs(const ForwardInputs& inputs,
                                 bool contiguous_kv) {
      const int num_layers = layout_.num_layers();
      for (int l = 0; l < num_layers; ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (!spec.IsKvCache()) continue;
        LRT_TENSOR_ASSIGN_OR_RETURN(
            LockedBufferSpan<const float> new_k,
            runner_.ReadOutputAs<float>(graph_.outputs.key_caches[l]));
        LRT_TENSOR_ASSIGN_OR_RETURN(
            LockedBufferSpan<const float> new_v,
            runner_.ReadOutputAs<float>(graph_.outputs.value_caches[l]));
        LRT_TENSOR_RETURN_IF_ERROR(
            state_->AppendKvTokens(l, spec, inputs.start_pos, graph_.seq_len,
                                   new_k, new_v, contiguous_kv));
      }
      return absl::OkStatus();
    }

    // Reads full logits or computes greedy argmax tokens when requested.
    absl::StatusOr<ForwardOutputs> ReadLogitsOrSample(
        const ForwardInputs& inputs) {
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

    bool HasGraphInput(const TensorHandle& handle) const {
      return runner_.Contains(handle);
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

    // Declared before `runner_` so the runtime is destroyed before the shared
    // threadpool in `state_` and any pass-owned stateless scratch outputs.
    std::shared_ptr<ynnpack_internal::SharedYnnpackState> state_;
    std::vector<std::vector<std::byte>> stateless_state_outputs_;
    DecoderLayout layout_;
    ForwardGraph<YnnpackMixinTag> graph_;
    ynnpack_internal::PartitionedYnnpackRunner runner_;
    std::optional<ynnpack_internal::YnnpackCompileStats> compile_stats_;
    bool uniform_kv_capacity_ = true;
    int uniform_sliding_window_ = 0;
    bool has_reshaped_inputs_ = false;
    bool has_external_state_outputs_ = false;
    std::vector<float> zero_mask_;
    std::vector<float> local_zero_mask_;
  };

  YnnpackBackendOptions options_;
  std::shared_ptr<ynnpack_internal::SharedYnnpackState> state_;
  bool performance_reporting_ = false;
};

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_YNNPACK_RUNTIME_BACKEND_H_
