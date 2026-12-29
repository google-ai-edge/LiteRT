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

#include "tensor/models/common/ynnpack_runtime_backend.h"

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/ynnpack/utils.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/runners/ynnpack/runner.h"
#include "tensor/utils/macros.h"
#include "slinky/base/thread_pool.h"  // from @slinky
#include "slinky/base/thread_pool_impl.h"  // from @slinky

namespace litert::tensor::models::common::ynnpack_internal {

namespace {

// Static-storage thread init hook passed by reference (`slinky::function_ref`)
// to `slinky::thread_pool_impl` workers; must outlive thread creation.
struct YnnpackWorkerThreadInit {
  void operator()() const {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  }
};
constexpr YnnpackWorkerThreadInit kYnnpackWorkerThreadInit{};

}  // namespace

absl::Status RunWithLargeStack(absl::FunctionRef<absl::Status()> fn) {
  return fn();
}

void SharedYnnpackState::AlignedDeleter::operator()(std::byte* ptr) const {
  ::operator delete[](ptr, std::align_val_t{kAlignment});
}

SharedYnnpackState::ScopedCompilePool::ScopedCompilePool(int num_threads) {
  if (num_threads > 1) {
    pool_ = std::make_unique<slinky::thread_pool_impl>(
        num_threads - 1, kYnnpackWorkerThreadInit);
    // TODO: Switch to a concurrent-safe `ynn_create_threadpool` factory once
    // exposed in YNNPACK's C API instead of casting `slinky::thread_pool*`.
    threadpool_ = reinterpret_cast<ynn_threadpool_t>(
        static_cast<slinky::thread_pool*>(pool_.get()));
  }
}

SharedYnnpackState::ScopedCompilePool::~ScopedCompilePool() {
  threadpool_ = nullptr;
  pool_.reset();
}

SharedYnnpackState::ScopedCompilePool::ScopedCompilePool(
    ScopedCompilePool&& other) noexcept
    : pool_(std::move(other.pool_)),
      threadpool_(std::exchange(other.threadpool_, nullptr)) {}

SharedYnnpackState::ScopedCompilePool&
SharedYnnpackState::ScopedCompilePool::operator=(
    ScopedCompilePool&& other) noexcept {
  if (this != &other) {
    threadpool_ = nullptr;
    pool_ = std::move(other.pool_);
    threadpool_ = std::exchange(other.threadpool_, nullptr);
  }
  return *this;
}

SharedYnnpackState::SharedYnnpackState(int num_threads, int decode_num_threads)
    : num_threads_(num_threads), decode_num_threads_(decode_num_threads) {}

SharedYnnpackState::~SharedYnnpackState() {
  // Runtimes referencing these pools are owned by passes that hold
  // `shared_ptr<SharedYnnpackState>`, so they are already destroyed here.
  decode_threadpool_.reset();
  decode_scheduler_.reset();
  threadpool_.reset();
  scheduler_.reset();
}

absl::Status SharedYnnpackState::EnsureInitialized() {
  if (initialized_) return absl::OkStatus();
  const auto make_pool =
      [](int threads, std::unique_ptr<YnnpackScheduler>* scheduler,
         YnnpackRunner::ThreadpoolPtr* pool) -> absl::Status {
    *scheduler = std::make_unique<YnnpackScheduler>(threads - 1);
    ynn_threadpool_t raw_pool = nullptr;
    LRT_TENSOR_RETURN_IF_ERROR(YnnStatusToAbsl(
        ynn_create_threadpool(YnnpackScheduler::Vtable(), scheduler->get(),
                              /*flags=*/0, &raw_pool),
        "ynn_create_threadpool"));
    pool->reset(raw_pool);
    return absl::OkStatus();
  };
  if (num_threads_ > 1) {
    LRT_TENSOR_RETURN_IF_ERROR(make_pool(num_threads_, &scheduler_,
                                         &threadpool_));
  }
  if (decode_num_threads_ > 1 && decode_num_threads_ != num_threads_) {
    LRT_TENSOR_RETURN_IF_ERROR(make_pool(decode_num_threads_,
                                         &decode_scheduler_,
                                         &decode_threadpool_));
  }
  initialized_ = true;
  return absl::OkStatus();
}

ynn_threadpool_t SharedYnnpackState::threadpool_for_pass(int seq_len) const {
  if (seq_len == 1 && decode_num_threads_ > 0 &&
      decode_num_threads_ != num_threads_) {
    return decode_threadpool_.get();
  }
  return threadpool_.get();
}

absl::Status SharedYnnpackState::EnsureStateAllocated(
    const DecoderLayout& layout, int target_max_seq_len) {
  if (target_max_seq_len <= 0) {
    return absl::InvalidArgumentError(
        "SharedYnnpackState::EnsureStateAllocated: max_seq_len must be > 0");
  }
  const int num_layers = layout.num_layers();
  if (max_seq_len_ == target_max_seq_len && num_layers_ == num_layers) {
    return absl::OkStatus();
  }
  // Only commit the new shape once every buffer below is allocated, so a
  // failed allocation is retried on the next call instead of leaving null
  // state buffers behind the early return above.
  max_seq_len_ = 0;
  num_layers_ = 0;
  state_bank_ = 0;
  kv_sequence_len_ = 0;

  key_caches_.clear();
  value_caches_.clear();
  key_cache_floats_.assign(num_layers, 0);
  value_cache_floats_.assign(num_layers, 0);
  key_caches_.resize(num_layers);
  value_caches_.resize(num_layers);

  for (int b = 0; b < 2; ++b) {
    conv_states_[b].clear();
    recurrent_states_[b].clear();
    conv_states_[b].resize(num_layers);
    recurrent_states_[b].resize(num_layers);
  }
  conv_state_floats_.assign(num_layers, 0);
  recurrent_state_floats_.assign(num_layers, 0);

  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) continue;
    if (spec.IsKvCache()) {
      const int cap_l = spec.EffectiveCacheLen(target_max_seq_len);
      const size_t k_floats = static_cast<size_t>(spec.KvCacheSize(cap_l));
      const size_t v_floats = static_cast<size_t>(spec.ValueCacheSize(cap_l));
      key_cache_floats_[l] = k_floats;
      value_cache_floats_[l] = v_floats;
      if (k_floats > 0) {
        key_caches_[l] = AllocateAlignedFloats(k_floats);
        if (!key_caches_[l]) {
          return absl::ResourceExhaustedError(
              "Failed to allocate aligned YNNPACK KV cache buffer");
        }
      }
      if (v_floats > 0) {
        value_caches_[l] = AllocateAlignedFloats(v_floats);
        if (!value_caches_[l]) {
          return absl::ResourceExhaustedError(
              "Failed to allocate aligned YNNPACK KV cache buffer");
        }
      }
    } else {
      const size_t conv_floats = static_cast<size_t>(spec.ConvStateSize());
      conv_state_floats_[l] = conv_floats;
      if (conv_floats > 0) {
        for (int b = 0; b < 2; ++b) {
          conv_states_[b][l] = AllocateAlignedFloats(conv_floats);
          if (!conv_states_[b][l]) {
            return absl::ResourceExhaustedError(
                "Failed to allocate aligned YNNPACK conv_state buffer");
          }
        }
      }
      if (spec.HasRecurrentState()) {
        const size_t rec_floats =
            static_cast<size_t>(spec.RecurrentStateSize());
        recurrent_state_floats_[l] = rec_floats;
        if (rec_floats > 0) {
          for (int b = 0; b < 2; ++b) {
            recurrent_states_[b][l] = AllocateAlignedFloats(rec_floats);
            if (!recurrent_states_[b][l]) {
              return absl::ResourceExhaustedError(
                  "Failed to allocate aligned YNNPACK recurrent_state buffer");
            }
          }
        }
      }
    }
  }
  max_seq_len_ = target_max_seq_len;
  num_layers_ = num_layers;
  return absl::OkStatus();
}

absl::Status SharedYnnpackState::ResetState(const DecoderLayout& layout,
                                            int target_max_seq_len) {
  LRT_TENSOR_RETURN_IF_ERROR(EnsureStateAllocated(layout, target_max_seq_len));
  state_bank_ = 0;
  kv_sequence_len_ = 0;
  kv_layout_fixed_ = false;
  for (int l = 0; l < num_layers_; ++l) {
    if (key_caches_[l] && key_cache_floats_[l] > 0) {
      std::memset(key_caches_[l].get(), 0,
                  key_cache_floats_[l] * sizeof(float));
    }
    if (value_caches_[l] && value_cache_floats_[l] > 0) {
      std::memset(value_caches_[l].get(), 0,
                  value_cache_floats_[l] * sizeof(float));
    }
    for (int b = 0; b < 2; ++b) {
      if (conv_states_[b][l] && conv_state_floats_[l] > 0) {
        std::memset(conv_states_[b][l].get(), 0,
                    conv_state_floats_[l] * sizeof(float));
      }
      if (recurrent_states_[b][l] && recurrent_state_floats_[l] > 0) {
        std::memset(recurrent_states_[b][l].get(), 0,
                    recurrent_state_floats_[l] * sizeof(float));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status SharedYnnpackState::AppendKvTokens(int layer,
                                                const LayerStateSpec& spec,
                                                int start_pos, int seq_len,
                                                absl::Span<const float> new_k,
                                                absl::Span<const float> new_v,
                                                bool contiguous_active_prefix) {
  if (start_pos < 0 || seq_len < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("SharedYnnpackState::AppendKvTokens: invalid start_pos ",
                     start_pos, " or seq_len ", seq_len));
  }
  if (layer < 0 || layer >= num_layers_) {
    return absl::FailedPreconditionError(absl::StrCat(
        "SharedYnnpackState::AppendKvTokens: layer ", layer,
        " has no allocated state (", num_layers_, " layers allocated)"));
  }
  const int cap_l = spec.EffectiveCacheLen(max_seq_len_);
  if (cap_l <= 0 || seq_len == 0) return absl::OkStatus();
  const size_t cache_k_floats = static_cast<size_t>(spec.KvCacheSize(cap_l));
  const size_t cache_v_floats = static_cast<size_t>(spec.ValueCacheSize(cap_l));
  if (cache_k_floats == 0 || cache_v_floats == 0) return absl::OkStatus();
  if (key_cache_ptr(layer) == nullptr || value_cache_ptr(layer) == nullptr ||
      key_cache_floats_[layer] < cache_k_floats ||
      value_cache_floats_[layer] < cache_v_floats) {
    return absl::FailedPreconditionError(
        absl::StrCat("SharedYnnpackState::AppendKvTokens: KV cache of layer ",
                     layer, " is not allocated for ", cap_l, " tokens"));
  }
  const size_t new_k_floats = static_cast<size_t>(spec.KvCacheSize(seq_len));
  const size_t new_v_floats = static_cast<size_t>(spec.ValueCacheSize(seq_len));
  if (new_k.size() < new_k_floats || new_v.size() < new_v_floats) {
    return absl::InvalidArgumentError(
        absl::StrCat("SharedYnnpackState::AppendKvTokens: expected ",
                     new_k_floats, "/", new_v_floats,
                     " new K/V floats for layer ", layer, ", got ",
                     new_k.size(), "/", new_v.size()));
  }
  AppendSingleKvBuffer(key_cache_ptr(layer), spec, spec.num_kv_heads, cap_l,
                       start_pos, seq_len, new_k, contiguous_active_prefix);
  AppendSingleKvBuffer(value_cache_ptr(layer), spec,
                       spec.EffectiveValueNumKvHeads(), cap_l, start_pos,
                       seq_len, new_v, contiguous_active_prefix);
  kv_sequence_len_ = start_pos + seq_len;
  return absl::OkStatus();
}

void SharedYnnpackState::TruncateKvTokens(const DecoderLayout& layout,
                                          int sequence_len,
                                          bool contiguous_active_prefix) {
  if (sequence_len < 0 || sequence_len >= kv_sequence_len_) return;
  const int stored_len = kv_sequence_len_;
  kv_sequence_len_ = sequence_len;
  if (!contiguous_active_prefix || sequence_len == 0) return;
  const int num_layers = std::min(num_layers_, layout.num_layers());
  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache()) continue;
    const int cap_l = spec.EffectiveCacheLen(max_seq_len_);
    if (spec.sliding_window > 0 && stored_len > cap_l) continue;
    const size_t old_stride = static_cast<size_t>(std::min(stored_len, cap_l));
    const size_t new_stride = static_cast<size_t>(sequence_len);
    if (new_stride >= old_stride) continue;
    const size_t head_dim = static_cast<size_t>(spec.head_dim);
    const std::pair<float*, int> bufs[2] = {
        {key_cache_ptr(l), spec.num_kv_heads},
        {value_cache_ptr(l), spec.EffectiveValueNumKvHeads()},
    };
    for (const auto& [cache_buf, n_heads] : bufs) {
      if (cache_buf == nullptr) continue;
      for (int h = 1; h < n_heads; ++h) {
        const float* src =
            cache_buf + static_cast<size_t>(h) * old_stride * head_dim;
        std::copy(src, src + new_stride * head_dim,
                  cache_buf + static_cast<size_t>(h) * new_stride * head_dim);
      }
    }
  }
}

SharedYnnpackState::AlignedBuffer SharedYnnpackState::AllocateAligned(
    size_t n) {
  auto* raw = static_cast<std::byte*>(
      ::operator new[](n, std::align_val_t{kAlignment}, std::nothrow));
  return AlignedBuffer(raw);
}

SharedYnnpackState::AlignedBuffer SharedYnnpackState::AllocateAlignedFloats(
    size_t n_floats) {
  const size_t n_bytes = n_floats * sizeof(float) + kExtraPaddingBytes;
  AlignedBuffer buf = AllocateAligned(n_bytes);
  if (buf) {
    std::memset(buf.get(), 0, n_bytes);
  }
  return buf;
}

void SharedYnnpackState::AppendSingleKvBuffer(float* cache_buf,
                                              const LayerStateSpec& spec,
                                              int num_kv_heads, int cap_l,
                                              int start_pos, int seq_len,
                                              absl::Span<const float> new_kv,
                                              bool contiguous_active_prefix) {
  const size_t head_dim = static_cast<size_t>(spec.head_dim);
  if (contiguous_active_prefix && start_pos + seq_len <= cap_l) {
    const size_t prev_active = static_cast<size_t>(start_pos);
    const size_t add_len = static_cast<size_t>(seq_len);
    const size_t next_active = prev_active + add_len;
    if (prev_active == 0) {
      std::copy_n(new_kv.data(),
                  static_cast<size_t>(num_kv_heads) * add_len * head_dim,
                  cache_buf);
      return;
    }
    for (int h = num_kv_heads - 1; h >= 0; --h) {
      if (h > 0) {
        std::copy_backward(
            cache_buf + static_cast<size_t>(h) * prev_active * head_dim,
            cache_buf + static_cast<size_t>(h + 1) * prev_active * head_dim,
            cache_buf + (static_cast<size_t>(h) * next_active + prev_active) *
                            head_dim);
      }
      std::copy_n(
          new_kv.data() + static_cast<size_t>(h) * add_len * head_dim,
          add_len * head_dim,
          cache_buf +
              (static_cast<size_t>(h) * next_active + prev_active) * head_dim);
    }
    return;
  }

  if (contiguous_active_prefix && start_pos > 0 && start_pos < cap_l) {
    const size_t prev_active = static_cast<size_t>(start_pos);
    const size_t full_cap = static_cast<size_t>(cap_l);
    for (int h = num_kv_heads - 1; h >= 1; --h) {
      std::copy_backward(
          cache_buf + static_cast<size_t>(h) * prev_active * head_dim,
          cache_buf + static_cast<size_t>(h + 1) * prev_active * head_dim,
          cache_buf +
              (static_cast<size_t>(h) * full_cap + prev_active) * head_dim);
    }
  }

  const int keep = std::min(seq_len, cap_l);
  const int start_t = seq_len - keep;
  for (int h = 0; h < num_kv_heads; ++h) {
    for (int t = start_t; t < seq_len; ++t) {
      const int slot = spec.RingBufferSlot(start_pos + t, cap_l);
      if (slot < 0 || slot >= cap_l) continue;
      const size_t src = (static_cast<size_t>(h) * seq_len + t) * head_dim;
      const size_t dst = (static_cast<size_t>(h) * cap_l + slot) * head_dim;
      std::copy_n(new_kv.data() + src, head_dim, cache_buf + dst);
    }
  }
}

std::string FormatYnnpackPerformanceReportJson(
    const YnnpackCompileStats& stats) {
  return absl::StrCat(
      R"({"schema_version":1,"backend":"ynnpack","compile":{"build_us":)",
      stats.build_us, R"(,"create_us":)", stats.create_us,
      R"(,"prepare_wall_us":)", stats.prepare.wall_us,
      R"(,"prepare_chunk_sum_us":)", stats.prepare.sum_chunk_us,
      R"(,"prepare_chunk_max_us":)", stats.prepare.max_chunk_us,
      R"(,"optimize_subgraph_sum_us":)", stats.prepare.sum_optimize_us,
      R"(,"optimize_subgraph_max_us":)", stats.prepare.max_optimize_us,
      R"(,"create_runtime_sum_us":)", stats.prepare.sum_create_us,
      R"(,"create_runtime_max_us":)", stats.prepare.max_create_us,
      R"(,"chunks":)", stats.prepare.num_chunks, R"(,"total_values":)",
      stats.prepare.num_values, R"(,"max_chunk_values":)",
      stats.prepare.max_chunk_values, "}}");
}

}  // namespace litert::tensor::models::common::ynnpack_internal
