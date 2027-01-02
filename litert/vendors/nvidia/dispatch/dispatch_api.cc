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

#include <fcntl.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/numeric/int128.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/argmax_plugin.h"
#include "litert/vendors/nvidia/compiler/cache_update_plugin.h"
#include "litert/vendors/nvidia/compiler/decode_attention_plugin.h"
#include "litert/vendors/nvidia/compiler/dsa_plugin.h"
#include "litert/vendors/nvidia/compiler/gated_delta_plugin.h"
#include "litert/vendors/nvidia/compiler/gdp3_plugin.h"
#include "litert/vendors/nvidia/compiler/hyper_connection_plugin.h"
#include "litert/vendors/nvidia/compiler/int8_cache_write_plugin.h"
#include "litert/vendors/nvidia/compiler/lut_linear_plugin.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "litert/vendors/nvidia/compiler/mamba2_plugin.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "litert/vendors/nvidia/compiler/ple_tail_plugin.h"
#include "litert/vendors/nvidia/compiler/qkv_norm_rope_plugin.h"
#include "litert/vendors/nvidia/compiler/qsa_attention_plugin.h"
#include "litert/vendors/nvidia/compiler/quant_attention_plugin.h"
#include "litert/vendors/nvidia/compiler/quant_linear_plugin.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_gemm_group_plugin.h"
#include "litert/vendors/nvidia/compiler/slot_plugins.h"
#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"
#include "litert/vendors/nvidia/compiler/wide_residual_plugin.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_plugin.h"
#include "litert/vendors/nvidia/decode_slots.h"
#include "litert/vendors/nvidia/dispatch/aot_artifact.h"
#include "litert/vendors/nvidia/dispatch/capture_fallback.h"
#include "litert/vendors/nvidia/dispatch/cuda_buffer_host_cache.h"
#include "litert/vendors/nvidia/dispatch/decode_slot_bindings.h"
#include "litert/vendors/nvidia/dispatch/decode_slots_c_api.h"
#include "litert/vendors/nvidia/dispatch/deferred_run_c_api.h"
#include "litert/vendors/nvidia/dispatch/dispatch_profiler.h"
#include "litert/vendors/nvidia/dispatch/draft_chain.h"
#include "litert/vendors/nvidia/dispatch/dump_output_filter.h"
#include "litert/vendors/nvidia/dispatch/dump_outputs_spec.h"
#include "litert/vendors/nvidia/dispatch/fused_topk_registry.h"
#include "litert/vendors/nvidia/dispatch/greedy_sampler_c_api.h"
#include "litert/vendors/nvidia/dispatch/greedy_sampler_kernel.h"
#include "litert/vendors/nvidia/dispatch/in_place_state.h"
#include "litert/vendors/nvidia/dispatch/logits_snapshot.h"
#include "litert/vendors/nvidia/dispatch/mask_fill_kernel.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_budget.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_cache.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_options.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/dispatch/pending_arena.h"
#include "litert/vendors/nvidia/dispatch/pending_copies.h"
#include "litert/vendors/nvidia/dispatch/pending_copies_cuda.h"
#include "litert/vendors/nvidia/dispatch/pending_runs.h"
#include "litert/vendors/nvidia/dispatch/runtime_cache.h"
#include "litert/vendors/nvidia/dispatch/step_feed_kernel.h"
#include "litert/vendors/nvidia/dispatch/step_graph_mode.h"
#include "litert/vendors/nvidia/dispatch/step_sample_kernel.h"
#include "litert/vendors/nvidia/dispatch/step_sampler_c_api.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_copy.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_copy_c_api.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_layout.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_view.h"
#include "litert/vendors/nvidia/dispatch/token_table_c_api.h"
#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"
#include "litert/vendors/nvidia/dispatch/topk_candidates_kernel.h"
#include "litert/vendors/nvidia/dispatch/weight_store.h"
#include "litert/vendors/nvidia/dispatch/zero_copy_scatter_kernel.h"
#include "litert/vendors/nvidia/dispatch/zero_copy_upload.h"
#include "litert/vendors/nvidia/experimental/megakernel/megakernel_plugin.h"
#include "litert/vendors/nvidia/memory_profile.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "NvInferVersion.h"
#include "litert/vendors/nvidia/tensorrt_runtime.h"
#include "litert/vendors/nvidia/trtllm/head_kernels.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "litert/vendors/nvidia/upload_buffer.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "weight_loader/streaming/async_expert_bank_reader.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/stream_metrics.h"
#include "weight_loader/streaming/stream_packing.h"

#ifdef _WIN32
#define fstat NvidiaFstat
#define open NvidiaOpen
#define close _close
#define unlink NvidiaUnlink
#define fsync _commit
#define getpid _getpid
#define fdopen _fdopen
#endif

namespace {

using ::litert::Error;
using ::litert::Expected;
using ::litert::nvidia::DispatchCpuTimer;
using ::litert::nvidia::DispatchProfileMetrics;
using ::litert::nvidia::DispatchProfilingEnabled;
using ::litert::nvidia::kNvidiaCudaTensorBufferType;
using ::litert::nvidia::MappedAotArtifact;

template <typename T>
using TrtPtr = std::unique_ptr<T>;

Expected<void> CudaOk(cudaError_t error, const char* what) {
  if (error == cudaSuccess) {
    return {};
  }
  return Error(kLiteRtStatusErrorRuntimeFailure,
               std::string(what) + ": " + cudaGetErrorString(error));
}

// A token table the runtime registered (token_table_c_api.h), for the step
// feeds whose bytecode has no table of its own: the text embedder's (kind 0:
// [vocab, dim]) or the per-layer embedder's (kind 1: `layers` tables [vocab,
// dim] one after the other, FP32 scales [layers, vocab]).
struct RegisteredTokenTable {
  uint32_t kind = 0;
  uint32_t vocab = 0;
  uint32_t dim = 0;
  uint32_t layers = 0;
  uint32_t bits = 4;         // INT4 or INT2 elements
  uint32_t scale_block = 0;  // 0: FP32 scales per row, else FP16 per block
  float multiplier = 1.0f;
  void* table = nullptr;  // on the device
  void* scales = nullptr;
  bool upload_failed = false;  // the copy failed: no step feed takes it
};

// A registration: the caller's table and scales (the table read into the
// dispatch's memory when the caller gave a descriptor), for the step feeds of
// the model the caller registered it for.
struct TokenTableSource {
  RegisteredTokenTable table;
  std::vector<const void*> table_parts;
  size_t table_part_bytes = 0;
  std::vector<const void*> scale_parts;
  size_t scale_part_bytes = 0;
  std::shared_ptr<uint8_t[]> read_table;  // owns table_parts' bytes, if read
};

// What a step feed awaits.
struct AwaitedTokenTable {
  uint32_t kind;
  uint32_t vocab;
  uint32_t dim;
  uint32_t layers;
  bool operator==(const AwaitedTokenTable& other) const {
    return kind == other.kind && vocab == other.vocab && dim == other.dim &&
           layers == other.layers;
  }
};

// A step feed (an invocation context, set up in the device context of that
// serial) that awaits a table, the registration made for it once made, and
// whether its copy to the device failed (it then takes no table).
struct TokenTableWaiter {
  const void* context = nullptr;
  uint64_t device_context = 0;
  AwaitedTokenTable key;
  std::shared_ptr<const TokenTableSource> source;
  bool failed = false;
};

// A copy of a step feed's registrations to the device, on a thread of its
// own: the step feed's context goes on decoding without steps ahead and takes
// the tables at its first invocation after the thread has published them.
// The thread reads the registrations' memory, which is the caller's for as
// long as the step feed's model: the copy is stopped and waited for when the
// step feed's context goes (ForgetTokenTableWaiter).
struct TokenTableUpload {
  // Waits for the thread, which takes the registry's lock to publish: an
  // upload is let go of outside that lock.
  ~TokenTableUpload() {
    if (thread.joinable()) thread.join();
  }

  const void* context = nullptr;  // the step feed the copy is for
  int device = 0;                 // that step feed's CUDA device
  std::vector<AwaitedTokenTable> keys;
  // The registration to copy, by key (null: the table is on the device).
  std::vector<std::shared_ptr<const TokenTableSource>> sources;
  std::atomic<bool> cancelled{false};  // the step feed went: nothing is kept
  bool done = false;  // under the registry's lock: the thread is past it
  std::thread thread;
};

// The tables on the device (the first copy of a kind, vocab and dim serves
// every step feed that awaits one), the step feeds that await one, and the
// copy to the device in flight (one at a time).
struct TokenTableRegistry {
  std::mutex mutex;
  std::vector<RegisteredTokenTable> tables;
  std::vector<TokenTableWaiter> waiters;
  std::unique_ptr<TokenTableUpload> upload;
};

TokenTableRegistry& GetTokenTableRegistry() {
  static auto* registry = new TokenTableRegistry;
  return *registry;
}

// The serial of the device context this thread created last (0: none). A
// runtime registers a model's tables on the thread that creates the model,
// right after creating it (its dispatch delegate makes one device context per
// model), and before it creates another: that context's step feeds are the
// ones the registration is for. Serials, unlike addresses, are never reused.
thread_local uint64_t last_device_context = 0;

uint64_t NextDeviceContextSerial() {
  static std::atomic<uint64_t> serial{0};
  return ++serial;
}

// The decode invocations in a row after which a step feed's registered tables
// go to the device. Speculative decoding decodes plainly only at the end of
// the context window (the drafter's steps plus one or two in a row) or, when
// adaptive, for a bootstrap of 16 plain steps and the priming step after it,
// none of which should take the tables' device memory for the rest of the
// process (the drafter's chained steps take the token table, DraftFeed);
// plain decoding runs its first response's first steps without steps ahead,
// once per process.
constexpr uint64_t kTokenTableUploadInvocations = 32;

// How the session samples, for the steps run ahead (step_sampler_c_api.h):
// the configuration, and the uniform draws of the host's next samples.
struct StepSamplerState {
  std::mutex mutex;
  bool told = false;  // the session's sampler has said how it samples
  int32_t k = 1;
  float p = 1.0f;
  float temperature = 1.0f;
  double uniforms[8] = {};
  int32_t count = 0;
};

// One per thread: a runtime samples and invokes an engine's decode steps on one
// thread, and a process with several engines (an evaluation decoding several
// prompts side by side) gives each its own; one engine's draws must not steer
// another's steps ahead.
StepSamplerState& GetStepSamplerState() {
  thread_local StepSamplerState state;
  return state;
}

// The local attention's sliding window the runtime told (token_table_c_api.h),
// for a feed whose bytecode does not say (0: not told).
std::atomic<uint32_t>& StepFeedLocalWindow() {
  static std::atomic<uint32_t> window{0};
  return window;
}

// The decode invocations the host will still make after its next one
// (step_sampler_c_api.h, StepFeedSetBudget): the steps ahead stop there. A
// budget is for the invocation it was told before: a step feed's invocation
// takes it when it starts (UINT32_MAX, no bound, stays for one not told). Per
// thread, as the sampler's state above.
std::atomic<uint32_t>& StepFeedBudget() {
  thread_local std::atomic<uint32_t> budget{UINT32_MAX};
  return budget;
}

// What a decode step's own token selection leaves for the host's sampler:
// the step's k candidates (ids, values, the row's flag), or its argmax (k of
// 1), in pinned memory the feed owns, by the logits buffer's device pointer,
// for the step the host samples next. The host's selection and argmax take
// them in place of reading the logits, which a step ahead may have
// overwritten by then.
struct StepHandoff {
  const int32_t* ids = nullptr;
  const float* values = nullptr;
  const int32_t* flags = nullptr;
  int32_t k = 0;
  // The newest step ahead's completion (null: none in flight): a reader of
  // the logits buffer itself waits for it, since the steps ahead overwrite
  // the buffer.
  cudaEvent_t done = nullptr;
};

class StepHandoffRegistry {
 public:
  static StepHandoffRegistry& Get() {
    static auto* registry = new StepHandoffRegistry;
    return *registry;
  }
  void Set(const void* logits, const StepHandoff& handoff) {
    std::lock_guard<std::mutex> lock(mutex_);
    handoffs_[logits] = handoff;
  }
  void Clear(const void* logits) {
    std::lock_guard<std::mutex> lock(mutex_);
    handoffs_.erase(logits);
  }
  bool Find(const void* logits, StepHandoff* handoff) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = handoffs_.find(logits);
    if (it == handoffs_.end()) return false;
    *handoff = it->second;
    return true;
  }
  void ForgetRange(const void* begin, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uintptr_t first = reinterpret_cast<uintptr_t>(begin);
    for (auto it = handoffs_.begin(); it != handoffs_.end();) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(it->first);
      it = address >= first && address - first < std::max<size_t>(bytes, 1)
               ? handoffs_.erase(it)
               : std::next(it);
    }
  }

 private:
  std::mutex mutex_;
  std::unordered_map<const void*, StepHandoff> handoffs_;
};

// Copies a registration to the device on `stream`, on the upload's thread:
// the table on the device, or failed (without a word when `cancelled`
// stopped the copy). The registration's memory is pageable (the model file,
// mapped), so the copies go through page-locked buffers (weight_store.h): a
// synchronous copy of it from the decode loop that asked for the table held
// that loop up, for 0.3 s with the E2B's 1.2 GB of per-layer tables in the
// page cache and for 2.5 s without.
RegisteredTokenTable UploadTokenTable(const TokenTableSource& source,
                                      cudaStream_t stream,
                                      const std::atomic<bool>& cancelled) {
  const auto start = std::chrono::steady_clock::now();
  RegisteredTokenTable table = source.table;
  const size_t table_bytes =
      source.table_part_bytes * source.table_parts.size();
  const size_t scales_bytes =
      source.scale_part_bytes * source.scale_parts.size();
  std::string error;
  cudaError_t status = cudaMalloc(&table.table, table_bytes);
  if (status == cudaSuccess) status = cudaMalloc(&table.scales, scales_bytes);
  if (status != cudaSuccess) {
    error = cudaGetErrorString(status);
  } else {
    std::vector<litert::nvidia::HostToDeviceCopy> copies;
    copies.reserve(source.table_parts.size() + source.scale_parts.size());
    for (size_t i = 0; i < source.table_parts.size(); ++i) {
      copies.push_back(
          {source.table_parts[i], source.table_part_bytes,
           static_cast<uint8_t*>(table.table) + i * source.table_part_bytes});
    }
    for (size_t i = 0; i < source.scale_parts.size(); ++i) {
      copies.push_back(
          {source.scale_parts[i], source.scale_part_bytes,
           static_cast<uint8_t*>(table.scales) + i * source.scale_part_bytes});
    }
    if (auto copied = litert::nvidia::CopyToDevice(copies, stream, &cancelled);
        !copied) {
      error = copied.Error().Message();
    }
  }
  if (!error.empty() || cancelled.load()) {
    if (table.scales != nullptr) cudaFree(table.scales);
    if (table.table != nullptr) cudaFree(table.table);
    table.table = nullptr;
    table.scales = nullptr;
    table.upload_failed = true;
    if (!error.empty()) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch: the registered table [%u, %u]%s cannot be "
                 "copied to the device (%zu bytes): %s; no step feed takes it",
                 table.vocab, table.dim, table.kind == 0 ? "" : " (per-layer)",
                 table_bytes + scales_bytes, error.c_str());
    }
    return table;
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA dispatch: the registered table [%u, %u]%s copied to the "
             "device beside its decode loop (%zu bytes, %.1f ms)",
             table.vocab, table.dim, table.kind == 0 ? "" : " (per-layer)",
             table_bytes + scales_bytes,
             std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - start)
                 .count());
  return table;
}

// What a step feed has of a table it awaits: the table on the device; whether
// a registration for it is in hand; whether its copy to the device failed.
struct TokenTableState {
  std::optional<RegisteredTokenTable> table;
  bool registered = false;
  bool failed = false;
};

const RegisteredTokenTable* TableOnDevice(const TokenTableRegistry& registry,
                                          const AwaitedTokenTable& key) {
  for (const auto& table : registry.tables) {
    if (AwaitedTokenTable{table.kind, table.vocab, table.dim, table.layers} ==
        key) {
      return &table;
    }
  }
  return nullptr;
}

TokenTableWaiter* FindWaiter(TokenTableRegistry& registry, const void* context,
                             const AwaitedTokenTable& key) {
  for (auto& w : registry.waiters) {
    if (w.context == context && w.key == key) return &w;
  }
  return nullptr;
}

// The upload's thread: copies the registrations of `upload` to the device
// and publishes the tables, all or none. A copy that fails is its step
// feed's own failure and is not tried again (a decode step would otherwise
// start one at every invocation): another model's registration of the same
// table may still be copied.
void RunTokenTableUpload(TokenTableUpload* upload) {
  std::vector<RegisteredTokenTable> copies(upload->keys.size());
  cudaStream_t stream = nullptr;
  cudaError_t status = cudaSetDevice(upload->device);
  if (status == cudaSuccess) {
    status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  }
  bool copied = status == cudaSuccess;
  if (!copied) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch: the registered tables cannot be copied to "
               "the device: %s; no step feed takes them",
               cudaGetErrorString(status));
  }
  for (size_t i = 0; copied && i < copies.size(); ++i) {
    if (upload->sources[i] == nullptr) continue;
    copies[i] =
        UploadTokenTable(*upload->sources[i], stream, upload->cancelled);
    copied = !copies[i].upload_failed;
  }
  if (stream != nullptr) cudaStreamDestroy(stream);
  auto& registry = GetTokenTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  // Under the lock the step feed is either still there, and its tables are
  // published, or it went, and stopped the copy before it let go of the lock.
  const bool publish = copied && !upload->cancelled.load();
  for (size_t i = 0; i < copies.size(); ++i) {
    if (upload->sources[i] == nullptr) continue;
    if (publish) {
      registry.tables.push_back(copies[i]);
      // Every step feed that awaits such a table takes this copy.
      for (auto& w : registry.waiters) {
        if (w.key == upload->keys[i]) w.source.reset();
      }
      continue;
    }
    if (copies[i].scales != nullptr) cudaFree(copies[i].scales);
    if (copies[i].table != nullptr) cudaFree(copies[i].table);
    if (TokenTableWaiter* waiter =
            FindWaiter(registry, upload->context, upload->keys[i])) {
      waiter->failed = true;
      waiter->source.reset();
    }
  }
  upload->done = true;
}

// The tables step feed `context` (set up in the device context of serial
// `device_context`) awaits, one state per key; a wait not noted yet is noted.
// With `upload`, once every table is on the device or registered for it and
// none failed, a thread starts to copy its registrations to the device
// (TokenTableUpload; a copy from a cold page cache takes a second or two),
// unless another step feed's copy is in flight: the states of this call
// still lack those tables, and a later call finds them on the device, or
// the step feed failed.
// With `adopt`, a step feed with no registration of its own takes another
// step feed's registration of such a table: an MTP drafter embeds its tokens
// with the base model's embedder, whose registration is for the base model's
// decode step.
std::vector<TokenTableState> FindTokenTables(
    const void* context, uint64_t device_context,
    const std::vector<AwaitedTokenTable>& keys, bool upload,
    bool adopt = false) {
  auto& registry = GetTokenTableRegistry();
  std::vector<TokenTableState> states(keys.size());
  std::vector<std::shared_ptr<const TokenTableSource>> sources(keys.size());
  std::unique_ptr<TokenTableUpload> finished;  // let go of after the lock
  std::lock_guard<std::mutex> lock(registry.mutex);
  if (registry.upload != nullptr && registry.upload->done) {
    finished = std::move(registry.upload);
  }
  bool ready = true;
  bool on_device = true;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (const RegisteredTokenTable* table = TableOnDevice(registry, keys[i])) {
      states[i] = {*table, true, false};
      continue;
    }
    on_device = false;
    TokenTableWaiter* waiter = FindWaiter(registry, context, keys[i]);
    if (waiter == nullptr) {
      registry.waiters.push_back(
          {context, device_context, keys[i], nullptr, false});
      if (!adopt) {
        ready = false;
        continue;
      }
      waiter = &registry.waiters.back();
    }
    if (adopt && waiter->source == nullptr && !waiter->failed) {
      for (const auto& other : registry.waiters) {
        if (other.key == keys[i] && other.source != nullptr) {
          waiter->source = other.source;
          break;
        }
      }
    }
    states[i] = {std::nullopt, waiter->source != nullptr, waiter->failed};
    ready = ready && states[i].registered && !states[i].failed;
    sources[i] = waiter->source;
  }
  if (!upload || !ready || on_device || registry.upload != nullptr) {
    return states;
  }
  registry.upload = std::make_unique<TokenTableUpload>();
  registry.upload->context = context;
  if (cudaGetDevice(&registry.upload->device) != cudaSuccess) {
    registry.upload->device = -1;  // the thread fails the copy and says so
  }
  registry.upload->keys = keys;
  registry.upload->sources = std::move(sources);
  registry.upload->thread =
      std::thread(RunTokenTableUpload, registry.upload.get());
  return states;
}

// Forgets what a step feed awaits, when its context goes, and stops a copy
// made for it: once this returns, nothing reads the memory of that step
// feed's registrations any more.
void ForgetTokenTableWaiter(const void* context) {
  auto& registry = GetTokenTableRegistry();
  std::unique_ptr<TokenTableUpload> stopped;  // let go of after the lock
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.waiters.erase(
      std::remove_if(
          registry.waiters.begin(), registry.waiters.end(),
          [&](const TokenTableWaiter& w) { return w.context == context; }),
      registry.waiters.end());
  if (registry.upload != nullptr &&
      (registry.upload->done || registry.upload->context == context)) {
    registry.upload->cancelled = true;
    stopped = std::move(registry.upload);
  }
}

// The step feeds a registration of such a table on this thread is for: those
// of the model this thread created last that await one with none registered
// for them and no failed copy, while no such table is on the device.
bool RegistrationWanted(const TokenTableRegistry& registry,
                        const AwaitedTokenTable& key) {
  if (last_device_context == 0 || TableOnDevice(registry, key) != nullptr) {
    return false;
  }
  return std::any_of(registry.waiters.begin(), registry.waiters.end(),
                     [&](const TokenTableWaiter& w) {
                       return w.key == key && w.source == nullptr &&
                              !w.failed &&
                              w.device_context == last_device_context;
                     });
}

// Whether a registration of such a table is wanted (RegistrationWanted).
bool TokenTableWanted(const AwaitedTokenTable& key) {
  auto& registry = GetTokenTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return RegistrationWanted(registry, key);
}

// Takes a registration for the step feeds it is for (RegistrationWanted,
// checked again under the lock). Nothing is copied now: one of them has it
// copied to the device in a long decode loop (kTokenTableUploadInvocations),
// or an MTP drafter whose steps chain (DraftFeed, under speculative decoding).
// Only that copy reads the caller's memory, no longer than the step feed's
// context is there: the caller's model resources outlive it. The first copy
// of a kind, vocab and dim serves every step feed that awaits one.
LiteRtStatus TakeTokenTable(RegisteredTokenTable registered,
                            const std::vector<const void*>& table_parts,
                            size_t part_bytes,
                            const std::vector<const void*>& scale_parts,
                            size_t scale_part_bytes,
                            std::shared_ptr<uint8_t[]> read_table = nullptr) {
  auto& registry = GetTokenTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const AwaitedTokenTable key{registered.kind, registered.vocab, registered.dim,
                              registered.layers};
  const std::string what =
      registered.kind == 0
          ? "token table [" + std::to_string(registered.vocab) + ", " +
                std::to_string(registered.dim) + "]"
          : std::to_string(registered.layers) + " per-layer tables [" +
                std::to_string(registered.vocab) + ", " +
                std::to_string(registered.dim) + "]";
  auto source = std::make_shared<TokenTableSource>();
  source->table = registered;
  source->table_parts = table_parts;
  source->table_part_bytes = part_bytes;
  source->scale_parts = scale_parts;
  source->scale_part_bytes = scale_part_bytes;
  source->read_table = std::move(read_table);
  int step_feeds = 0;
  if (RegistrationWanted(registry, key)) {
    for (auto& w : registry.waiters) {
      if (w.key == key && w.source == nullptr && !w.failed &&
          w.device_context == last_device_context) {
        w.source = source;
        ++step_feeds;
      }
    }
  }
  if (step_feeds == 0) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch: no decode step of the model this thread "
               "created last wants the %s",
               what.c_str());
    return kLiteRtStatusErrorNotFound;
  }
  LITERT_LOG(
      LITERT_INFO,
      "NVIDIA dispatch: the %s registered (%zu bytes, INT%u, %s "
      "scales, multiplier %g) for %d step feed(s), copied to the device "
      "in a long decode loop",
      what.c_str(),
      part_bytes * table_parts.size() + scale_part_bytes * scale_parts.size(),
      registered.bits, registered.scale_block == 0 ? "row" : "block",
      registered.multiplier, step_feeds);
  return kLiteRtStatusOk;
}

void DropFileBackedBytecodePages(const LiteRtMemBuffer& buffer) {
  if (buffer.fd < 0 || buffer.base_addr == nullptr || buffer.size == 0) {
    return;
  }
  const int64_t page_size = static_cast<int64_t>(sysconf(_SC_PAGESIZE));
  if (page_size <= 0) {
    return;
  }
  const uintptr_t page_mask = static_cast<uintptr_t>(page_size - 1);
  const uintptr_t bytecode_begin =
      reinterpret_cast<uintptr_t>(buffer.base_addr) + buffer.offset;
  const uintptr_t bytecode_end = bytecode_begin + buffer.size;
  if (bytecode_end < bytecode_begin) {
    return;
  }
  const uintptr_t aligned_begin = bytecode_begin & ~page_mask;
  const uintptr_t aligned_end = (bytecode_end + page_mask) & ~page_mask;
  if (aligned_end <= aligned_begin) {
    return;
  }
  const size_t aligned_size = aligned_end - aligned_begin;
  if (madvise(reinterpret_cast<void*>(aligned_begin), aligned_size,
              MADV_DONTNEED) == 0) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch released file-backed bytecode pages "
               "(bytes=%zu)",
               aligned_size);
  } else {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch could not release file-backed bytecode "
               "pages: %s",
               std::strerror(errno));
  }
}

// IEEE binary16 bits to float (the dumps' half-stored values).
float HalfBitsToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exponent = (h >> 10) & 0x1fu;
  uint32_t mantissa = h & 0x3ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      exponent = 127 - 15 + 1;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x3ffu;
      bits = sign | (exponent << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

LiteRtStatus CudaStatus(cudaError_t error, const char* what) {
  if (error == cudaSuccess) {
    return kLiteRtStatusOk;
  }
  LITERT_LOG(LITERT_ERROR, "%s: %s", what, cudaGetErrorString(error));
  return kLiteRtStatusErrorRuntimeFailure;
}

Expected<nvinfer1::DataType> ToTensorRtDataType(
    litert::nvidia::TensorRtWeightDataType data_type) {
  switch (data_type) {
    case litert::nvidia::TensorRtWeightDataType::kFloat:
      return nvinfer1::DataType::kFLOAT;
    case litert::nvidia::TensorRtWeightDataType::kHalf:
      return nvinfer1::DataType::kHALF;
    case litert::nvidia::TensorRtWeightDataType::kInt8:
      return nvinfer1::DataType::kINT8;
    case litert::nvidia::TensorRtWeightDataType::kInt32:
      return nvinfer1::DataType::kINT32;
    case litert::nvidia::TensorRtWeightDataType::kBool:
      return nvinfer1::DataType::kBOOL;
    case litert::nvidia::TensorRtWeightDataType::kUint8:
      return nvinfer1::DataType::kUINT8;
    case litert::nvidia::TensorRtWeightDataType::kFp8:
      return nvinfer1::DataType::kFP8;
    case litert::nvidia::TensorRtWeightDataType::kBf16:
      return nvinfer1::DataType::kBF16;
    case litert::nvidia::TensorRtWeightDataType::kInt64:
      return nvinfer1::DataType::kINT64;
    case litert::nvidia::TensorRtWeightDataType::kInt4:
      return nvinfer1::DataType::kINT4;
    case litert::nvidia::TensorRtWeightDataType::kFp4:
      return nvinfer1::DataType::kFP4;
    case litert::nvidia::TensorRtWeightDataType::kE8m0:
      return nvinfer1::DataType::kE8M0;
  }
  return Error(kLiteRtStatusErrorInvalidArgument,
               "Unknown TensorRT refit weight type");
}

struct CudaTensorBufferInfo : HwMemoryInfo {
  // The device allocation the producer asked for: below the tensor's packed
  // size when the engine stores the tensor more compactly (a float32 KV cache
  // kept as FP16).
  size_t bytes = 0;
  // The tensor's packed size: the bytes the host sees through Lock.
  size_t packed_bytes = 0;
  void* host_cache = nullptr;
  bool host_cache_pinned = false;
  // The device's address of host_cache when the host copy is memory the
  // device maps (AllocateHostCache): an invocation's zero-copy upload reads
  // it there. Null for any other host copy, which is uploaded by a copy.
  void* host_cache_device_ptr = nullptr;
  LiteRtTensorBufferLockMode lock_mode = kLiteRtTensorBufferLockModeRead;
  bool locked = false;
  bool owns_handle = true;
  // Coherence state among host_cache, any active device snapshot, and the live
  // device buffer (logits_snapshot.h). Guarded by CudaTensorBufferRegistry's
  // mutex.
  litert::nvidia::BufferCopyState copy_state;
  // Optional 4D [1, 1, rows, cols] bool attention mask shape hints from
  // buffer creation/import (when tensor_type is provided).
  bool is_bool_tensor = false;
  int32_t mask_rows = 0;
  int32_t mask_cols = 0;
};

struct NvidiaGreedySamplerContext {
  const LiteRtRuntimeContext* runtime_context = nullptr;
  int device = -1;
  cudaStream_t stream = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  int32_t* device_result = nullptr;
  int32_t* host_result = nullptr;
  // The device's address of host_result when it is host memory the device
  // maps (EnsureNvidiaGreedySamplerResources): a kernel puts the ids there in
  // place of a device-to-host copy. Null for any other host result.
  int32_t* host_result_device = nullptr;
  // Whether host_result is page-locked memory, freed with cudaFreeHost, or
  // pageable memory (AllocateHostCopyBuffer).
  bool host_result_page_locked = true;
  size_t result_capacity = 0;
  uint64_t calls = 0;
  // Calls answered from the argmax the invocation ran itself (FusedGreedy).
  uint64_t fused_calls = 0;
  // Whether the ids of the invocation's last argmax reached host_result by
  // a kernel (EnqueueGreedyResult), not by a copy.
  bool fused_by_kernel = false;
  // Calls whose ids reached the host without a device-to-host copy.
  uint64_t zero_copy_calls = 0;
};

CudaTensorBufferInfo* AsCudaTensorBufferInfo(HwMemoryInfoPtr info) {
  return static_cast<CudaTensorBufferInfo*>(info);
}

size_t NonZeroBytes(size_t bytes) { return std::max<size_t>(bytes, 1); }

// The bytes the host sees through Lock. LiteRT reads, writes and clears a
// locked buffer at the tensor's packed size, whatever the device holds.
size_t HostBytes(const CudaTensorBufferInfo& info) {
  return info.packed_bytes == 0 ? info.bytes : info.packed_bytes;
}

// The bytes copied between the host cache and the device, and cleared: the
// host's view, no more than the device allocation.
size_t CopyBytes(const CudaTensorBufferInfo& info) {
  const size_t host_bytes = HostBytes(info);
  return info.bytes == 0 ? host_bytes : std::min(host_bytes, info.bytes);
}

bool PinnedHostStagingEnabled() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_PINNED_HOST_STAGING");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

// What the host writes for a decode step is small and comes in several
// pieces: a position, a cache parameter, an attention mask, embeddings. Each
// was a host-to-device copy on the invocation's stream. Where the driver
// runs copies on an engine of their own, beside the one that runs kernels,
// the step's first kernel waits for that engine once per step, and the wait
// costs the same whether the copies moved a few bytes or a few hundred
// kilobytes: it is the crossing between the engines that is paid for, not
// the bytes. So an invocation makes its small uploads with one kernel launch
// on its stream (zero_copy_scatter_kernel.h), which reads the host's bytes
// in place from host memory the device maps: work of the engine the step
// runs on, with no copy left to wait for. zero_copy_upload.h has the plan
// and its caps. Read at each use, so that tests toggle it in-process; a
// buffer keeps the kind of host memory it was allocated with.
// LITERT_NVIDIA_DISPATCH_ZEROCOPY_UPLOAD=0 makes every upload the copy it
// was.
bool ZeroCopyUploadEnabled() {
  return litert::nvidia::ParseZeroCopyUploadEnv(
      std::getenv("LITERT_NVIDIA_DISPATCH_ZEROCOPY_UPLOAD"));
}

// Set once a launch of the upload kernel failed: for the rest of the process
// every upload is a copy, and no host memory is mapped for the kernel.
std::atomic<bool>& ZeroCopyUploadBroken() {
  static std::atomic<bool> broken{false};
  return broken;
}

bool ZeroCopyUploadActive() {
  return ZeroCopyUploadEnabled() && !ZeroCopyUploadBroken().load();
}

static_assert(litert::nvidia::kZeroCopyMaxLaunchEntries ==
                  static_cast<size_t>(kLiteRtNvidiaZeroCopyScatterMaxEntries),
              "A planned launch is one launch of the kernel");
static_assert(litert::nvidia::kZeroCopyMaxEntryBytes <=
                  kLiteRtNvidiaZeroCopyScatterMaxEntryBytes,
              "A planned upload is one entry of the kernel");

// Page-locked host memory that the device addresses too: `host` for the
// host, `device` for a kernel (the same on every device, as the addresses of
// the devices and the host are unified). Freed with cudaFreeHost. False, with
// both null and no CUDA error left behind, when the device maps no host
// memory or the allocation fails: the caller takes memory it copies from.
bool AllocateMappedHostMemory(size_t bytes, void** host, void** device) {
  *host = nullptr;
  *device = nullptr;
  int device_index = 0;
  int can_map = 0;
  if (cudaGetDevice(&device_index) != cudaSuccess ||
      cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory,
                             device_index) != cudaSuccess ||
      can_map == 0) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  void* host_ptr = nullptr;
  if (cudaHostAlloc(&host_ptr, bytes,
                    cudaHostAllocMapped | cudaHostAllocPortable) !=
      cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  void* device_ptr = nullptr;
  if (cudaHostGetDevicePointer(&device_ptr, host_ptr, 0) != cudaSuccess ||
      device_ptr == nullptr) {
    static_cast<void>(cudaGetLastError());
    cudaFreeHost(host_ptr);
    return false;
  }
  *host = host_ptr;
  *device = device_ptr;
  return true;
}

static_assert(litert::nvidia::kCudaSuccess == cudaSuccess);
static_assert(litert::nvidia::kCudaErrorMemoryAllocation ==
              cudaErrorMemoryAllocation);
static_assert(litert::nvidia::kCudaErrorAlreadyMapped ==
              cudaErrorAlreadyMapped);

// Host memory for a small buffer that a stream copy fills or reads (a
// sampler's result, the bounds of a mask): page-locked, as it always was, or
// pageable where the driver refuses page-locked memory (upload_buffer.h).
// A copy to or from pageable memory is slower, not wrong, and a driver that
// refused one page-locked allocation has refused every one after it, down to
// a page. `what` names the buffer in the warning, which a site (`warned`)
// logs once. On failure, `error` records whether pageable allocation failed
// (with any cudaMallocHost refusal status only if the driver was asked) or
// whether cudaMallocHost returned a non-refusal CUDA error. Non-refusal CUDA
// errors are propagated without falling back or latching a refusal; only a
// handled page-lock refusal clears the CUDA error.
litert::nvidia::UploadBuffer AllocateHostCopyBuffer(
    size_t bytes, const char* what, std::atomic<bool>* warned,
    litert::nvidia::UploadBufferError* error) {
  *error = litert::nvidia::UploadBufferError{};
  cudaError_t lock_status = cudaSuccess;
  const bool page_lock = litert::nvidia::PinnedUploadBuffersEnabled();
  const litert::nvidia::UploadBuffer buffer =
      litert::nvidia::AllocateUploadBuffer(
          bytes, page_lock, &litert::nvidia::PinnedUploadBuffersRefused(),
          [&lock_status](size_t size) -> litert::nvidia::PageLockAttempt {
            int status = litert::nvidia::kCudaSuccess;
            const litert::nvidia::PageLockAttempt attempt =
                litert::nvidia::CudaPageLock(
                    size,
                    [](void** data, size_t n) {
                      return static_cast<int>(cudaMallocHost(data, n));
                    },
                    // A refusal is not an error of the caller: none is left
                    // behind for the calls after it.
                    [] { static_cast<void>(cudaGetLastError()); }, &status);
            lock_status = static_cast<cudaError_t>(status);
            return attempt;
          },
          litert::nvidia::AllocatePageableUploadMemory);
  if (buffer.data == nullptr) {
    *error = litert::nvidia::ClassifyUploadBufferFailure(
        bytes, static_cast<int>(lock_status));
    return buffer;
  }
  if (page_lock && !buffer.page_locked && !warned->exchange(true)) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch: the %s (%zu bytes) is in pageable host "
               "memory, which makes its copies slower: %s",
               what, bytes,
               lock_status != cudaSuccess
                   ? cudaGetErrorString(lock_status)
                   : "page-locked memory was refused earlier in this process");
  }
  return buffer;
}

LiteRtStatus HostCopyBufferStatusCode(
    const litert::nvidia::UploadBufferError& error) {
  switch (error.kind) {
    case litert::nvidia::UploadBufferErrorKind::kNone:
      return kLiteRtStatusOk;
    case litert::nvidia::UploadBufferErrorKind::kPageableAllocation:
      return kLiteRtStatusErrorMemoryAllocationFailure;
    case litert::nvidia::UploadBufferErrorKind::kCudaLock:
    case litert::nvidia::UploadBufferErrorKind::kCudaFree:
      return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusErrorRuntimeFailure;
}

std::string FormatHostCopyBufferError(
    const litert::nvidia::UploadBufferError& error, const char* what) {
  return litert::nvidia::FormatUploadBufferError(error, what, [](int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
  });
}

Expected<void> HostCopyBufferOk(const litert::nvidia::UploadBufferError& error,
                                const char* what) {
  if (error.ok()) {
    return {};
  }
  return Error(HostCopyBufferStatusCode(error),
               FormatHostCopyBufferError(error, what));
}

LiteRtStatus HostCopyBufferStatus(
    const litert::nvidia::UploadBufferError& error, const char* what) {
  if (error.ok()) {
    return kLiteRtStatusOk;
  }
  const std::string message = FormatHostCopyBufferError(error, what);
  LITERT_LOG(LITERT_ERROR, "%s", message.c_str());
  return HostCopyBufferStatusCode(error);
}

// Whether a buffer that falls back to AllocateHostCopyBuffer may be asked
// for as host memory the device maps first, which is page-locked too: not
// with LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS=0, and not once the driver has
// refused page-locked memory. The buffer is pageable then, and its results
// or bounds are copied.
bool MappedHostCopyBufferAllowed() {
  return litert::nvidia::PinnedUploadBuffersEnabled() &&
         !litert::nvidia::PinnedUploadBuffersRefused().load(
             std::memory_order_relaxed);
}

// Frees host memory of AllocateHostCopyBuffer, or page-locked memory from
// elsewhere (`page_locked` true), with the call that matches its kind.
// Nothing is called for null.
cudaError_t FreeHostCopyBuffer(void* data, bool page_locked) {
  cudaError_t status = cudaSuccess;
  litert::nvidia::UploadBuffer buffer{data, page_locked};
  litert::nvidia::FreeUploadBuffer(
      &buffer, [&status](void* locked) { status = cudaFreeHost(locked); },
      litert::nvidia::FreePageableUploadMemory);
  return status;
}

// A launch of the kernel failed with `status`: it is off for the rest of the
// process, said once.
void MarkZeroCopyUploadBroken(cudaError_t status) {
  if (!ZeroCopyUploadBroken().exchange(true)) {
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch: the zero-copy upload kernel failed to "
               "launch (%s); host-to-device uploads and sampler results are "
               "copies from now on",
               cudaGetErrorString(status));
  }
}

// How the results an invocation computes for a sampler (the argmax ids, the
// top-k candidates) reach the sampler's host buffers: the device-to-host
// copies the invocation enqueued for them, and whether its stream may hold
// work on a sampler's buffers. Those are the sampler's workspace, its device
// results and its host results, which a kernel writes in place of copies
// where the device maps them. The sampler's next call uses them again on a
// stream of its own, so the invocation waits for that work before it
// returns, on an error too.
struct ResultDelivery {
  int copies = 0;
  // Set before the first launch for a sampler, whatever becomes of that
  // launch and of the copies after it: a launch reports the thread's last
  // error, which an earlier call may have left, with its kernel on the
  // stream all the same, and a launch of two kernels may fail at the second.
  bool buffers_in_use = false;
};

// Enqueues an invocation's planned uploads on its stream: one launch of the
// kernel. A launch that fails turns the kernel off for the process, with one
// warning, and the uploads are copied in their order instead, as are those of
// every launch after it.
struct ZeroCopyScatterLaunch {
  cudaStream_t stream;

  litert::nvidia::ZeroCopyLaunchResult operator()(
      const litert::nvidia::ZeroCopyUpload* uploads, size_t count) const {
    if (!ZeroCopyUploadBroken().load()) {
      LiteRtNvidiaZeroCopyScatterEntry
          entries[kLiteRtNvidiaZeroCopyScatterMaxEntries];
      for (size_t i = 0; i < count; ++i) {
        entries[i].dst = uploads[i].dst;
        entries[i].src = uploads[i].src_device;
        entries[i].bytes = static_cast<uint32_t>(uploads[i].bytes);
        entries[i].reserved = 0;
      }
      const cudaError_t status = LiteRtNvidiaLaunchZeroCopyScatter(
          entries, static_cast<int32_t>(count), stream);
      if (status == cudaSuccess) {
        return litert::nvidia::ZeroCopyLaunchResult::kLaunched;
      }
      static_cast<void>(cudaGetLastError());
      MarkZeroCopyUploadBroken(status);
    }
    for (size_t i = 0; i < count; ++i) {
      const cudaError_t status =
          cudaMemcpyAsync(uploads[i].dst, uploads[i].src_host, uploads[i].bytes,
                          cudaMemcpyHostToDevice, stream);
      if (status != cudaSuccess) {
        LITERT_LOG(LITERT_ERROR,
                   "cudaMemcpyAsync H2D in place of a zero-copy upload "
                   "failed: %s",
                   cudaGetErrorString(status));
        return litert::nvidia::ZeroCopyLaunchResult::kFailed;
      }
    }
    return litert::nvidia::ZeroCopyLaunchResult::kCopied;
  }
};

// The zero-copy uploads of one invocation.
using ZeroCopyScatter =
    litert::nvidia::ZeroCopyUploadBatch<ZeroCopyScatterLaunch>;

// What the host writes to a CUDA tensor buffer reaches the device when an
// invocation reads the buffer, not when the host unlocks it: a runtime that
// locks a buffer several times before it invokes uploads it once. LiteRT-LM
// clears and then fills its attention masks before every prefill, 127 MiB
// each time at a capacity of 130048 tokens.
// LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD=0 uploads at every unlock.
bool DeferredUploadEnabled() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

bool SparseMaskUploadEnabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_DISPATCH_SPARSE_MASK_UPLOAD");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

struct BoolMaskHint {
  int32_t rows = 0;
  int32_t cols = 0;
};

struct BoolMaskStagingSlot {
  int32_t* host_bounds = nullptr;
  int32_t* device_bounds = nullptr;
  size_t capacity_rows = 0;
  cudaEvent_t done = nullptr;
  bool recorded = false;
};

struct BoolMaskStaging {
  static constexpr size_t kNumSlots = 4;
  BoolMaskStagingSlot slots[kNumSlots];
  size_t next_slot = 0;
};

litert::nvidia::BoolMaskScanPool& DefaultBoolMaskScanPool() {
  static auto* pool = new litert::nvidia::BoolMaskScanPool();
  return *pool;
}

void PopulateBoolMaskMetadata(const LiteRtRankedTensorType* tensor_type,
                              CudaTensorBufferInfo* info) {
  if (tensor_type == nullptr || info == nullptr ||
      tensor_type->element_type != kLiteRtElementTypeBool ||
      tensor_type->layout.rank != 4) {
    return;
  }
  const int32_t* dims = tensor_type->layout.dimensions;
  if (dims[0] == 1 && dims[1] == 1 && dims[2] >= 2 && dims[3] >= 4096) {
    info->is_bool_tensor = true;
    info->mask_rows = dims[2];
    info->mask_cols = dims[3];
  }
}

bool EnsureBoolMaskStagingSlot(BoolMaskStagingSlot* slot, size_t rows) {
  if (slot == nullptr) {
    return false;
  }
  if (slot->done == nullptr) {
    if (cudaEventCreateWithFlags(&slot->done, cudaEventDisableTiming) !=
        cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      slot->done = nullptr;
      return false;
    }
  }
  if (rows <= slot->capacity_rows) {
    return slot->host_bounds != nullptr && slot->device_bounds != nullptr;
  }
  if (slot->host_bounds != nullptr) {
    cudaFreeHost(slot->host_bounds);
    slot->host_bounds = nullptr;
  }
  if (slot->device_bounds != nullptr) {
    cudaFree(slot->device_bounds);
    slot->device_bounds = nullptr;
  }
  slot->capacity_rows = 0;
  const size_t target_rows = std::max<size_t>(rows, 2048);
  const size_t bounds_bytes = target_rows * 2 * sizeof(int32_t);
  if (cudaMallocHost(reinterpret_cast<void**>(&slot->host_bounds),
                     bounds_bytes) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    slot->host_bounds = nullptr;
    return false;
  }
  if (cudaMalloc(reinterpret_cast<void**>(&slot->device_bounds),
                 bounds_bytes) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    cudaFreeHost(slot->host_bounds);
    slot->host_bounds = nullptr;
    slot->device_bounds = nullptr;
    return false;
  }
  slot->capacity_rows = target_rows;
  return true;
}

// Compresses a large [rows, cols] 4D boolean mask to per-row single-interval
// bounds when possible and reconstructs the mask on device. Returns false
// without altering `dst_device` if the mask does not satisfy the single-run
// boolean invariant so callers can fall back to `cudaMemcpyAsync`.
Expected<bool> TryUploadSparseBoolMask(void* dst_device, const void* src_host,
                                       size_t copy_bytes,
                                       const BoolMaskHint& hint,
                                       BoolMaskStaging* staging,
                                       cudaStream_t stream,
                                       size_t* uploaded_bytes) {
  constexpr size_t kMinMaskUploadBytes = size_t{4} << 20;
  if (!SparseMaskUploadEnabled() || dst_device == nullptr ||
      src_host == nullptr || staging == nullptr ||
      copy_bytes < kMinMaskUploadBytes || hint.rows < 2 || hint.cols < 4096) {
    return false;
  }
  const size_t cols_u = static_cast<size_t>(hint.cols);
  if (copy_bytes % cols_u != 0 ||
      static_cast<size_t>(hint.rows) != copy_bytes / cols_u) {
    return false;
  }
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess &&
      capture_status != cudaStreamCaptureStatusNone) {
    return false;
  }
  BoolMaskStagingSlot& slot = staging->slots[staging->next_slot];
  if (slot.recorded) {
    LITERT_RETURN_IF_ERROR(CudaOk(cudaEventSynchronize(slot.done),
                                  "cudaEventSynchronize sparse mask slot"));
    slot.recorded = false;
  }
  if (!EnsureBoolMaskStagingSlot(&slot, static_cast<size_t>(hint.rows))) {
    return false;
  }
  if (!DefaultBoolMaskScanPool().Scan(static_cast<const uint8_t*>(src_host),
                                      hint.rows, hint.cols, slot.host_bounds)) {
    return false;
  }
  const size_t bounds_bytes =
      static_cast<size_t>(hint.rows) * 2 * sizeof(int32_t);
  LITERT_RETURN_IF_ERROR(
      CudaOk(cudaMemcpyAsync(slot.device_bounds, slot.host_bounds, bounds_bytes,
                             cudaMemcpyHostToDevice, stream),
             "cudaMemcpyAsync sparse mask bounds"));
  LITERT_RETURN_IF_ERROR(
      CudaOk(LiteRtNvidiaLaunchFillBoolIntervals(dst_device, slot.device_bounds,
                                                 hint.rows, hint.cols, stream),
             "LiteRtNvidiaLaunchFillBoolIntervals"));
  LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot.done, stream),
                                "cudaEventRecord sparse mask slot"));
  slot.recorded = true;
  staging->next_slot = (staging->next_slot + 1) % BoolMaskStaging::kNumSlots;
  if (uploaded_bytes != nullptr) {
    *uploaded_bytes += bounds_bytes;
  }
  return true;
}

// The CUDA tensor buffers by device pointer, for the invocations that read
// and write them through that pointer.
// The host copy of a CUDA tensor buffer: pinned when the staging allows it
// and the allocation succeeds, pageable otherwise. A pinned copy small enough
// for an invocation's zero-copy upload is memory the device maps, when the
// upload is on and the device maps host memory. The bytes past the device's
// are the host's alone: read as zeros.
LiteRtStatus AllocateHostCache(CudaTensorBufferInfo* info) {
  const size_t copy_bytes = CopyBytes(*info);
  const size_t alloc_bytes = NonZeroBytes(HostBytes(*info));
  if (PinnedHostStagingEnabled()) {
    if (ZeroCopyUploadActive() &&
        litert::nvidia::ZeroCopyMappedHostEligible(alloc_bytes) &&
        AllocateMappedHostMemory(alloc_bytes, &info->host_cache,
                                 &info->host_cache_device_ptr)) {
      info->host_cache_pinned = true;
    } else {
      const cudaError_t error = cudaMallocHost(&info->host_cache, alloc_bytes);
      if (error == cudaSuccess) {
        info->host_cache_pinned = true;
      } else {
        LITERT_LOG(LITERT_WARNING,
                   "cudaMallocHost CUDA tensor buffer staging failed for "
                   "%zu bytes (%s); falling back to pageable host staging",
                   alloc_bytes, cudaGetErrorString(error));
        cudaGetLastError();
        info->host_cache = nullptr;
      }
    }
  }
  if (info->host_cache == nullptr) {
    info->host_cache = std::malloc(alloc_bytes);
    if (info->host_cache == nullptr) {
      return kLiteRtStatusErrorMemoryAllocationFailure;
    }
    info->host_cache_pinned = false;
  }
  if (alloc_bytes > copy_bytes) {
    std::memset(static_cast<char*>(info->host_cache) + copy_bytes, 0,
                alloc_bytes - copy_bytes);
  }
  return kLiteRtStatusOk;
}

class CudaTensorBufferRegistry {
 public:
  static CudaTensorBufferRegistry& Get() {
    static auto* registry = new CudaTensorBufferRegistry;
    return *registry;
  }

  void Add(CudaTensorBufferInfo* info) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.Add(info);
  }

  void Remove(CudaTensorBufferInfo* info) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.Remove(info);
  }

  void MarkHostWrite(CudaTensorBufferInfo* info) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.MarkHostWrite(info);
  }

  void InvalidateOverlappingCurrent(const CudaTensorBufferInfo* info) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.InvalidateOverlappingCurrent(info);
  }

  // Whether the host copy is newer than the device copy.
  bool HostIsNewer(CudaTensorBufferInfo* info) {
    std::lock_guard<std::mutex> lock(mutex_);
    return info->copy_state.host_newer();
  }

  // Whether the host copy holds the device copy (a read needs no download).
  bool HostIsCurrent(CudaTensorBufferInfo* info) {
    std::lock_guard<std::mutex> lock(mutex_);
    return info->copy_state.host_current();
  }

  // Decides where a read lock of `info` gets `copy_bytes` (host copy, active
  // device snapshot, or live device buffer). When returning kDeviceSnapshot,
  // fills `snapshot_out` with the snapshot reference.
  litert::nvidia::BufferReadSource ResolveRead(
      CudaTensorBufferInfo* info, size_t copy_bytes,
      litert::nvidia::DeviceSnapshotRef* snapshot_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    const litert::nvidia::BufferReadSource source =
        info->copy_state.ResolveRead(copy_bytes);
    if (source == litert::nvidia::BufferReadSource::kDeviceSnapshot &&
        snapshot_out != nullptr) {
      *snapshot_out = info->copy_state.snapshot();
    }
    return source;
  }

  void RecordSnapshotRead(const void* owner) {
    if (owner == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    auto& stats = owner_stats_[owner];
    ++stats.snapshot_downloads;
    ++stats.snapshot_host_reads;
  }

  // Publishes a completed device snapshot for every buffer at `handle`,
  // marking any existing host copy not current so reads come from the
  // snapshot rather than the live buffer or stale host memory.
  void SetDeviceSnapshot(void* handle, const void* snapshot_ptr,
                         size_t snapshot_bytes, const void* owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      it->second->copy_state.SetDeviceSnapshot(snapshot_ptr, snapshot_bytes,
                                               owner);
    }
  }

  // Clears every buffer snapshot owned by `owner` without touching device
  // memory (called before freeing/reallocating snapshot buffers).
  void ClearDeviceSnapshotOwner(const void* owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& kv : index_.buffers()) {
      kv.second->copy_state.ClearSnapshotOwner(owner);
    }
  }

  // Restores any live buffer still pointing at a device snapshot owned by
  // `owner` back into its live device allocation before clearing the owner's
  // snapshot references and returning its transfer stats. Called on feed
  // teardown or buffer rebind before freeing or reusing snapshot buffers.
  void RestoreAndClearDeviceSnapshotOwner(
      const void* owner, cudaStream_t stream, bool* restored_out,
      litert::nvidia::LogitsTransferStats* stats_out) {
    bool restored = false;
    std::lock_guard<std::mutex> lock(mutex_);
    if (stats_out != nullptr) {
      auto stats_it = owner_stats_.find(owner);
      if (stats_it != owner_stats_.end()) {
        *stats_out = stats_it->second;
        owner_stats_.erase(stats_it);
      } else {
        *stats_out = litert::nvidia::LogitsTransferStats{};
      }
    }
    std::vector<void*> restored_handles;
    for (const auto& kv : index_.buffers()) {
      CudaTensorBufferInfo* info = kv.second;
      if (!info->copy_state.has_snapshot() ||
          info->copy_state.snapshot().owner != owner) {
        continue;
      }
      const size_t copy_bytes = CopyBytes(*info);
      bool any_dirty = false;
      auto range = index_.buffers().equal_range(info->memory_handle);
      for (auto it = range.first; it != range.second; ++it) {
        if (it->second->copy_state.host_newer()) {
          any_dirty = true;
          break;
        }
      }
      const bool already_restored =
          std::find(restored_handles.begin(), restored_handles.end(),
                    info->memory_handle) != restored_handles.end();
      if (!any_dirty && !already_restored && copy_bytes > 0 &&
          info->copy_state.ResolveRestore(info->host_cache != nullptr,
                                          copy_bytes) ==
              litert::nvidia::BufferRestoreAction::kRestoreDeviceSnapshot) {
        const void* src = info->copy_state.snapshot().ptr;
        const cudaError_t status =
            stream != nullptr
                ? cudaMemcpyAsync(info->memory_handle, src, copy_bytes,
                                  cudaMemcpyDeviceToDevice, stream)
                : cudaMemcpy(info->memory_handle, src, copy_bytes,
                             cudaMemcpyDeviceToDevice);
        if (status == cudaSuccess) {
          restored = true;
          restored_handles.push_back(info->memory_handle);
        } else {
          LITERT_LOG(LITERT_WARNING,
                     "cudaMemcpy device snapshot restore failed: %s",
                     cudaGetErrorString(status));
          static_cast<void>(cudaGetLastError());
        }
      }
      info->copy_state.ClearSnapshotOwner(owner);
    }
    if (restored_out != nullptr) *restored_out = restored;
  }

  // Restores any active device snapshot owned by `owner` into its live device
  // allocation on `stream` without clearing the snapshot reference (used when
  // yielding to another context on the same device).
  void RestoreDeviceSnapshotOwnerForYield(const void* owner,
                                          cudaStream_t stream,
                                          bool* restored_out) {
    bool restored = false;
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<void*> restored_handles;
    for (const auto& kv : index_.buffers()) {
      CudaTensorBufferInfo* info = kv.second;
      if (!info->copy_state.has_snapshot() ||
          info->copy_state.snapshot().owner != owner) {
        continue;
      }
      const size_t copy_bytes = CopyBytes(*info);
      const bool already_restored =
          std::find(restored_handles.begin(), restored_handles.end(),
                    info->memory_handle) != restored_handles.end();
      if (already_restored || copy_bytes == 0) continue;
      bool any_dirty = false;
      auto range = index_.buffers().equal_range(info->memory_handle);
      for (auto it = range.first; it != range.second; ++it) {
        if (it->second->copy_state.host_newer()) {
          any_dirty = true;
          break;
        }
      }
      if (!any_dirty &&
          info->copy_state.ResolveRestore(info->host_cache != nullptr,
                                          copy_bytes) ==
              litert::nvidia::BufferRestoreAction::kRestoreDeviceSnapshot) {
        const cudaError_t status = cudaMemcpyAsync(
            info->memory_handle, info->copy_state.snapshot().ptr, copy_bytes,
            cudaMemcpyDeviceToDevice, stream);
        if (status == cudaSuccess) {
          restored = true;
          restored_handles.push_back(info->memory_handle);
        } else {
          LITERT_LOG(LITERT_WARNING,
                     "cudaMemcpyAsync yield snapshot restore failed: %s",
                     cudaGetErrorString(status));
          static_cast<void>(cudaGetLastError());
        }
      }
    }
    if (restored_out != nullptr) *restored_out = restored;
  }

  // A non-deferred host unlock wrote straight to device memory: invalidate any
  // device snapshot or host_current mark for `handle`.
  void OnImmediateHostWrite(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      it->second->copy_state.OnImmediateHostWrite();
    }
  }

  // Finds the unique pinned, non-dirty buffer whose [memory_handle,
  // memory_handle + CopyBytes) matches [device_ptr, device_ptr + bytes)
  // exactly, so aliased subviews never cross-contaminate host caches.
  std::optional<litert::nvidia::PrefetchTarget<CudaTensorBufferInfo>>
  FindPrefetchTarget(const void* device_ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    return index_.FindPrefetchTarget(device_ptr, bytes);
  }

  // Whether the buffers at `handle` have pinned host copies that hold the
  // device copy (a read lock needs no download), and there is a buffer.
  bool PinnedHostCurrent(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    if (range.first == range.second) return false;
    for (auto it = range.first; it != range.second; ++it) {
      if (!it->second->copy_state.host_current() ||
          !it->second->host_cache_pinned) {
        return false;
      }
    }
    return true;
  }

  // Marks ONLY the specific `target` buffer current if it is still registered
  // and not host-dirty.
  void MarkHostCurrent(CudaTensorBufferInfo* target) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.MarkHostCurrent(target);
  }

  // Copies staged prefetch bytes into `target->host_cache` and marks ONLY
  // `target` current if it is still registered and matches `bytes`.
  void CopyAndMarkHostCurrent(CudaTensorBufferInfo* target, const void* src,
                              size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.CopyAndMarkHostCurrent(target, src, bytes);
  }

  // Uploads what the host wrote to buffers overlapping [handle, handle +
  // range_bytes) (or exact `handle` when range_bytes == 0), in `stream` order.
  // Returns the bytes uploaded in `bytes`. With `scatter` (an invocation's,
  // on the same stream), a host copy the device maps is taken by it in place
  // of a copy: on the device once the invocation has launched it, with what
  // else it took, and before anything else the stream writes there. It
  // counts as uploaded from here, so that a buffer bound twice goes once;
  // the invocation takes that back (MarkUploadLost) for what it never
  // launched.
  LiteRtStatus Upload(void* handle, cudaStream_t stream, size_t* bytes,
                      const BoolMaskHint* mask_hint = nullptr,
                      BoolMaskStaging* mask_staging = nullptr,
                      size_t range_bytes = 0,
                      ZeroCopyScatter* scatter = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::vector<CudaTensorBufferInfo*> dirty =
        index_.DirtyOverlapping(handle, range_bytes);
    for (CudaTensorBufferInfo* info : dirty) {
      const size_t copy_bytes = CopyBytes(*info);
      const bool exact_match =
          info->memory_handle == handle &&
          (range_bytes == 0 || copy_bytes == range_bytes);
      BoolMaskHint effective_hint{};
      bool has_hint = false;
      if (exact_match && mask_hint != nullptr) {
        effective_hint = *mask_hint;
        has_hint = true;
      } else if (info->is_bool_tensor) {
        effective_hint.rows = info->mask_rows;
        effective_hint.cols = info->mask_cols;
        has_hint = true;
      }
      if (has_hint && mask_staging != nullptr) {
        // The mask's fill kernel writes after what is pending for its bytes.
        if (scatter != nullptr &&
            !scatter->FlushOverlapping(info->memory_handle, copy_bytes)) {
          LITERT_LOG(LITERT_ERROR, "Zero-copy upload launch failed");
          return kLiteRtStatusErrorRuntimeFailure;
        }
        auto sparse_uploaded = TryUploadSparseBoolMask(
            info->memory_handle, info->host_cache, copy_bytes, effective_hint,
            mask_staging, stream, bytes);
        if (!sparse_uploaded) {
          LITERT_LOG(LITERT_ERROR, "Sparse bool mask upload failed: %s",
                     sparse_uploaded.Error().Message().c_str());
          return sparse_uploaded.Error().Status();
        }
        if (*sparse_uploaded) {
          if (scatter != nullptr) scatter->CountCopy();
          info->copy_state.OnHostUploadComplete();
          index_.InvalidateOverlappingCurrent(info);
          continue;
        }
      }
      if (scatter == nullptr ||
          !scatter->Add({info->memory_handle, info->host_cache_device_ptr,
                         info->host_cache, copy_bytes})) {
        if (scatter != nullptr) {
          // A copy writes after what is pending for its bytes, too.
          if (!scatter->FlushOverlapping(info->memory_handle, copy_bytes)) {
            LITERT_LOG(LITERT_ERROR, "Zero-copy upload launch failed");
            return kLiteRtStatusErrorRuntimeFailure;
          }
          scatter->CountCopy();
        }
        // Pageable memory is staged before cudaMemcpyAsync returns; pinned
        // memory must stay as it is until the stream gets to the copy, which
        // the invocation waits for.
        const cudaError_t status =
            cudaMemcpyAsync(info->memory_handle, info->host_cache, copy_bytes,
                            cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) {
          LITERT_LOG(LITERT_ERROR, "cudaMemcpyAsync deferred H2D failed: %s",
                     cudaGetErrorString(status));
          return kLiteRtStatusErrorRuntimeFailure;
        }
      }
      info->copy_state.OnHostUploadComplete();
      index_.InvalidateOverlappingCurrent(info);
      if (bytes != nullptr) {
        *bytes += copy_bytes;
      }
    }
    return kLiteRtStatusOk;
  }

  // An upload of the host copy `host_cache` to `handle` that Upload counted
  // as made when an invocation's zero-copy batch took it did not reach the
  // stream (the invocation failed before its launch, or the launch failed):
  // that host copy is newer than the device again, as it was before Upload.
  // Only the buffer with that host copy: another view of the same memory has
  // a host copy of its own.
  void MarkUploadLost(const void* handle, const void* host_cache) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(const_cast<void*>(handle));
    for (auto it = range.first; it != range.second; ++it) {
      CudaTensorBufferInfo* info = it->second;
      if (info->host_cache != nullptr && info->host_cache == host_cache) {
        info->copy_state.MarkHostStale(/*has_host_cache=*/true);
      }
    }
  }

  // Whether any buffer at `handle` has a host copy newer than the device's.
  bool AnyHostNewer(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second->copy_state.host_newer()) {
        return true;
      }
    }
    return false;
  }

  // The device bytes in [device_ptr, device_ptr + bytes) are about to be
  // overwritten; invalidate every overlapping registered buffer.
  void Discard(void* device_ptr, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.Discard(device_ptr, bytes);
  }

  // Reports the smallest non-zero device allocation size registered at
  // `handle` (0 when no non-zero registration exists) and whether any buffer
  // at `handle` currently points at a device logits snapshot.
  void QueryBufferInfo(void* handle, size_t* min_device_bytes,
                       bool* has_snapshot) {
    size_t min_bytes = 0;
    bool snapshot = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto range = index_.buffers().equal_range(handle);
      for (auto it = range.first; it != range.second; ++it) {
        const CudaTensorBufferInfo* info = it->second;
        if (info->bytes != 0 && (min_bytes == 0 || info->bytes < min_bytes)) {
          min_bytes = info->bytes;
        }
        if (info->copy_state.has_snapshot()) {
          snapshot = true;
        }
      }
    }
    if (min_device_bytes != nullptr) {
      *min_device_bytes = min_bytes;
    }
    if (has_snapshot != nullptr) {
      *has_snapshot = snapshot;
    }
  }

  // Copies the first `bytes` bytes of the host copy of the buffer at
  // `handle` (what the host last wrote, or the device copy as last downloaded)
  // to `out`. False without a host copy that long.
  bool ReadHostCopy(void* handle, void* out, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      CudaTensorBufferInfo* info = it->second;
      if (info->host_cache == nullptr || CopyBytes(*info) < bytes) {
        continue;
      }
      std::memcpy(out, info->host_cache, bytes);
      return true;
    }
    return false;
  }

  // Copies the first `bytes` bytes of the host-visible step's contents of
  // `handle` to `out` (for miss diagnostics): prefers a current or dirty host
  // copy, then an active device snapshot (D2H), and falls back to ReadHostCopy.
  bool ReadCurrentOrSnapshot(void* handle, void* out, size_t bytes) {
    litert::nvidia::DeviceSnapshotRef snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto range = index_.buffers().equal_range(handle);
      for (auto it = range.first; it != range.second; ++it) {
        CudaTensorBufferInfo* info = it->second;
        const litert::nvidia::BufferReadSource source =
            info->copy_state.ResolveDiagnosticRead(info->host_cache != nullptr,
                                                   CopyBytes(*info), bytes);
        if (source == litert::nvidia::BufferReadSource::kHostCopy) {
          std::memcpy(out, info->host_cache, bytes);
          return true;
        }
        if (source == litert::nvidia::BufferReadSource::kDeviceSnapshot &&
            !snapshot.valid()) {
          snapshot = info->copy_state.snapshot();
        }
      }
    }
    if (snapshot.valid()) {
      return cudaMemcpy(out, snapshot.ptr, bytes, cudaMemcpyDeviceToHost) ==
             cudaSuccess;
    }
    return ReadHostCopy(handle, out, bytes);
  }

  // Whether every host write pending on the buffers at `handle` holds the
  // `bytes` expected (the first `bytes` of the host copy are compared).
  // Nothing is marked: ConfirmHostWrite does, once every input of a step has
  // been verified.
  bool VerifyHostWrite(void* handle, const void* expected, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      CudaTensorBufferInfo* info = it->second;
      if (!info->copy_state.host_newer()) {
        continue;
      }
      if (info->host_cache == nullptr || CopyBytes(*info) < bytes ||
          std::memcmp(info->host_cache, expected, bytes) != 0) {
        return false;
      }
    }
    return true;
  }

  // The device holds what the host wrote to the buffers at `handle` (a step
  // ahead wrote the same): the pending writes are done with.
  void ConfirmHostWrite(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      it->second->copy_state.ConfirmHostWrite();
    }
  }

  // The device no longer holds the host's copy of the buffers at `handle`
  // (a step ahead wrote them in place): the host copy is uploaded again
  // before the next invocation reads them.
  void MarkHostStale(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    for (auto it = range.first; it != range.second; ++it) {
      CudaTensorBufferInfo* info = it->second;
      info->copy_state.MarkHostStale(info->host_cache != nullptr);
    }
  }

  // Restores the host-visible step's bytes into the live device buffer at
  // `handle` in `stream` order, for a GPU reader after steps ahead overwrote
  // the live buffer: host writes upload from host_cache (H2D), prefetched host
  // copies upload from host_cache (H2D), and lazy device snapshots restore D2D.
  LiteRtStatus UploadHostCopy(void* handle, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    bool any_dirty = false;
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second->copy_state.host_newer()) {
        any_dirty = true;
        break;
      }
    }
    if (any_dirty) {
      for (auto it = range.first; it != range.second; ++it) {
        CudaTensorBufferInfo* info = it->second;
        if (info->host_cache == nullptr || !info->copy_state.host_newer()) {
          continue;
        }
        const cudaError_t status =
            cudaMemcpyAsync(info->memory_handle, info->host_cache,
                            CopyBytes(*info), cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) {
          LITERT_LOG(LITERT_ERROR, "cudaMemcpyAsync host copy failed: %s",
                     cudaGetErrorString(status));
          return kLiteRtStatusErrorRuntimeFailure;
        }
        info->copy_state.OnHostUploadComplete();
      }
      return kLiteRtStatusOk;
    }
    bool restored_snapshot = false;
    for (auto it = range.first; it != range.second; ++it) {
      CudaTensorBufferInfo* info = it->second;
      const size_t copy_bytes = CopyBytes(*info);
      const litert::nvidia::BufferRestoreAction action =
          info->copy_state.ResolveRestore(info->host_cache != nullptr,
                                          copy_bytes);
      if (action == litert::nvidia::BufferRestoreAction::kUploadHostCopy) {
        const cudaError_t status =
            cudaMemcpyAsync(info->memory_handle, info->host_cache, copy_bytes,
                            cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) {
          LITERT_LOG(LITERT_ERROR, "cudaMemcpyAsync host copy failed: %s",
                     cudaGetErrorString(status));
          return kLiteRtStatusErrorRuntimeFailure;
        }
        info->copy_state.OnHostUploadComplete();
      } else if (action == litert::nvidia::BufferRestoreAction::
                               kRestoreDeviceSnapshot &&
                 !restored_snapshot) {
        const cudaError_t status = cudaMemcpyAsync(
            info->memory_handle, info->copy_state.snapshot().ptr, copy_bytes,
            cudaMemcpyDeviceToDevice, stream);
        if (status != cudaSuccess) {
          LITERT_LOG(LITERT_ERROR,
                     "cudaMemcpyAsync device snapshot restore failed: %s",
                     cudaGetErrorString(status));
          return kLiteRtStatusErrorRuntimeFailure;
        }
        restored_snapshot = true;
      }
    }
    return kLiteRtStatusOk;
  }

  // A pinned host copy of every buffer at `handle`, allocated now when a
  // buffer has none (a lock allocates it otherwise): the prefetch of a fed
  // output needs it, so that the host reads the step's outputs and not what
  // the steps ahead wrote since. False when a copy is pageable, or there is
  // no buffer.
  bool EnsurePinnedHostCache(void* handle) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto range = index_.buffers().equal_range(handle);
    bool any = false;
    for (auto it = range.first; it != range.second; ++it) {
      CudaTensorBufferInfo* info = it->second;
      if (info->host_cache == nullptr &&
          AllocateHostCache(info) != kLiteRtStatusOk) {
        return false;
      }
      if (!info->host_cache_pinned) return false;
      any = true;
    }
    return any;
  }

 private:
  std::mutex mutex_;
  litert::nvidia::CudaBufferHostCacheIndex<CudaTensorBufferInfo,
                                           decltype(&CopyBytes)>
      index_{&CopyBytes};
  std::unordered_map<const void*, litert::nvidia::LogitsTransferStats>
      owner_stats_;
};

// Greedy sampling fused into the invocation. Once a sampler has read a logits
// buffer (SampleNvidiaGreedy), the invocation that next writes that buffer
// runs the argmax on its own stream, before its synchronization, into the
// sampler's result buffers; the sampler's next call takes that result without
// a launch, a copy or a synchronization of its own (each costs a host round
// trip on WSL). A host write to the logits in between (a constrained decoder)
// leaves the host copy newer, and the sampler takes its usual path.
// LITERT_NVIDIA_DISPATCH_FUSED_SAMPLING=0 turns the fusion off.
bool FusedSamplingEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_FUSED_SAMPLING");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Top-k candidate selection fused into the invocation that writes the logits,
// of several rows or of one that no step feed serves (fused_topk_registry.h).
// Read per selector context so tests can toggle it in-process.
// LITERT_NVIDIA_DISPATCH_FUSED_TOPK=0 turns it off.
bool FusedTopKEnabled() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_FUSED_TOPK");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

litert::nvidia::FusedTopKRegistry& GlobalFusedTopKRegistry() {
  static auto* registry = new litert::nvidia::FusedTopKRegistry;
  return *registry;
}

struct FusedGreedyEntry {
  NvidiaGreedySamplerContext* context = nullptr;
  size_t rows = 0;
  size_t count = 0;
  bool fp16 = false;
  // The context's host_result holds the argmax of the buffer's current
  // contents.
  bool fresh = false;
};

// The logits buffers samplers read, by device pointer.
class FusedGreedyRegistry {
 public:
  static FusedGreedyRegistry& Get() {
    static auto* registry = new FusedGreedyRegistry;
    return *registry;
  }

  void Register(const void* logits, const FusedGreedyEntry& entry) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_[logits] = entry;
  }

  bool Find(const void* logits, FusedGreedyEntry* entry) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it == entries_.end()) {
      return false;
    }
    *entry = it->second;
    return true;
  }

  // Takes the fresh result for `logits` if it is `context`'s and matches the
  // shape; the entry is then stale until the next invocation.
  bool TakeFresh(const void* logits, const NvidiaGreedySamplerContext* context,
                 size_t rows, size_t count, bool fp16) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it == entries_.end() || !it->second.fresh ||
        it->second.context != context || it->second.rows != rows ||
        it->second.count != count || it->second.fp16 != fp16) {
      return false;
    }
    it->second.fresh = false;
    return true;
  }

  void SetFresh(const void* logits, bool fresh) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(logits);
    if (it != entries_.end()) {
      it->second.fresh = fresh;
    }
  }

  void ForgetContext(const NvidiaGreedySamplerContext* context) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end();) {
      it = it->second.context == context ? entries_.erase(it) : std::next(it);
    }
  }

  // A device allocation is going away: its views must not be sampled.
  void ForgetRange(const void* begin, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uintptr_t first = reinterpret_cast<uintptr_t>(begin);
    for (auto it = entries_.begin(); it != entries_.end();) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(it->first);
      it = address >= first && address - first < std::max<size_t>(bytes, 1)
               ? entries_.erase(it)
               : std::next(it);
    }
  }

 private:
  std::mutex mutex_;
  std::unordered_map<const void*, FusedGreedyEntry> entries_;
};

// The MTP drafter's steps chained on the device (the invocation context's
// DraftFeed): once a greedy sampler took a step's token from the argmax the
// step ran on the device (FusedGreedyRegistry, or a step ahead's handoff),
// the drafter that wrote those logits runs its round's next step. By the
// logits' device pointer; LiteRT-LM samples a drafter step on the thread that
// invoked it.
class DraftFeedRegistry {
 public:
  using Launch = std::function<void(const NvidiaGreedySamplerContext*)>;
  static DraftFeedRegistry& Get() {
    static auto* registry = new DraftFeedRegistry;
    return *registry;
  }
  void Set(const void* logits, Launch launch) {
    std::lock_guard<std::mutex> lock(mutex_);
    launches_[logits] = std::move(launch);
  }
  void Clear(const void* logits) {
    std::lock_guard<std::mutex> lock(mutex_);
    launches_.erase(logits);
  }
  // `context` took the token of the step that wrote `logits`; its argmax is
  // the context's device result.
  void Taken(const void* logits, const NvidiaGreedySamplerContext* context) {
    Launch launch;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = launches_.find(logits);
      if (it == launches_.end()) return;
      launch = it->second;
    }
    launch(context);
  }
  // A device allocation is going away: no drafter writes logits there.
  void ForgetRange(const void* begin, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uintptr_t first = reinterpret_cast<uintptr_t>(begin);
    for (auto it = launches_.begin(); it != launches_.end();) {
      const uintptr_t address = reinterpret_cast<uintptr_t>(it->first);
      it = address >= first && address - first < std::max<size_t>(bytes, 1)
               ? launches_.erase(it)
               : std::next(it);
    }
  }

 private:
  std::mutex mutex_;
  std::unordered_map<const void*, Launch> launches_;
};

LiteRtStatus ValidateCudaDevicePointer(void* device_ptr) {
  if (device_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (reinterpret_cast<uintptr_t>(device_ptr) % 256 != 0) {
    LITERT_LOG(LITERT_ERROR,
               "Imported CUDA tensor buffer is not 256-byte aligned");
    return kLiteRtStatusErrorInvalidArgument;
  }

  cudaPointerAttributes attributes;
  const cudaError_t status = cudaPointerGetAttributes(&attributes, device_ptr);
  if (status != cudaSuccess) {
    const LiteRtStatus litert_status =
        CudaStatus(status, "cudaPointerGetAttributes CUDA tensor buffer");
    cudaGetLastError();
    return litert_status;
  }
  if (attributes.devicePointer == nullptr ||
      (attributes.type != cudaMemoryTypeDevice &&
       attributes.type != cudaMemoryTypeManaged)) {
    LITERT_LOG(LITERT_ERROR,
               "Imported CUDA tensor buffer must be device or managed memory");
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

// Several LiteRT-LM engines in one process each call into the dispatch from
// their own thread, and TensorRT-RTX captures a context's CUDA graph in the
// default (global) capture mode: while one thread captures, another thread's
// allocation, copy, clear or device synchronization would fail and invalidate
// that capture. The tensor buffer calls run with this thread's interaction
// mode relaxed: they touch none of the capturing streams (non-blocking ones).
// The streams of the invocation contexts, by the host thread that last
// invoked each: a runtime's steps all run on one thread (each LiteRT-LM
// engine's own), so what a clear on that thread must wait for is on these.
class InvocationStreams {
 public:
  static InvocationStreams& Get() {
    static auto* streams = new InvocationStreams();
    return *streams;
  }

  void Note(const void* context, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_[context] = {std::this_thread::get_id(), stream};
    for (const auto& [other, entry] : entries_) {
      if (entry.first != std::this_thread::get_id()) {
        several_threads_.store(true, std::memory_order_relaxed);
      }
    }
  }

  // Whether contexts were ever invoked from two threads (several engines in
  // the process).
  bool SeveralThreads() const {
    return several_threads_.load(std::memory_order_relaxed);
  }

  void Forget(const void* context) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.erase(context);
  }

  // Waits for the steps the contexts may still run: those of the calling
  // thread's contexts when other threads invoke contexts too (several
  // engines in a process: each engine's steps run on its own thread), else
  // those of every context. Never a device synchronization: while another
  // thread captures a CUDA graph, one fails and spoils that capture. A
  // stream being captured runs nothing, and is left alone.
  cudaError_t SynchronizeInvocations() {
    std::vector<cudaStream_t> mine, all;
    bool other_threads = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& [context, entry] : entries_) {
        all.push_back(entry.second);
        if (entry.first == std::this_thread::get_id()) {
          mine.push_back(entry.second);
        } else {
          other_threads = true;
        }
      }
    }
    for (cudaStream_t stream : !mine.empty() && other_threads ? mine : all) {
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      if (cudaError_t status = cudaStreamIsCapturing(stream, &capture);
          status != cudaSuccess) {
        return status;
      }
      if (capture != cudaStreamCaptureStatusNone) continue;
      if (cudaError_t status = cudaStreamSynchronize(stream);
          status != cudaSuccess) {
        return status;
      }
    }
    return cudaSuccess;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<const void*, std::pair<std::thread::id, cudaStream_t>>
      entries_;
  std::atomic<bool> several_threads_{false};
};

// Invocation contexts that currently have a step-ahead (step feed or draft
// chain) in flight, keyed by context pointer and the thread that launched it.
class StepAheadRegistry {
 public:
  static StepAheadRegistry& Get() {
    static auto* registry = new StepAheadRegistry();
    return *registry;
  }

  void Set(const void* owner, std::thread::id thread_id) {
    if (owner == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    owners_[owner] = thread_id;
  }

  void Clear(const void* owner) {
    if (owner == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    owners_.erase(owner);
  }

  bool AnyActive(std::thread::id thread_id, bool several_threads) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (owners_.empty()) {
      return false;
    }
    if (!several_threads) {
      return true;
    }
    for (const auto& [owner, owner_thread] : owners_) {
      if (owner_thread == thread_id) {
        return true;
      }
    }
    return false;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<const void*, std::thread::id> owners_;
};

// Only once contexts run on several threads: one engine's calls stay as they
// were.
class RelaxedCaptureScope {
 public:
  explicit RelaxedCaptureScope(bool always = false)
      : active_(always || InvocationStreams::Get().SeveralThreads() ||
                DispatchSlotsSet()) {
    if (active_) cudaThreadExchangeStreamCaptureMode(&mode_);
  }
  ~RelaxedCaptureScope() {
    if (active_) cudaThreadExchangeStreamCaptureMode(&mode_);
  }
  RelaxedCaptureScope(const RelaxedCaptureScope&) = delete;
  RelaxedCaptureScope& operator=(const RelaxedCaptureScope&) = delete;

 private:
  // LITERT_NVIDIA_DISPATCH_SLOTS is set (DispatchSlots reads it too).
  static bool DispatchSlotsSet() {
    static const bool set = [] {
      const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS");
      return value != nullptr && value[0] != '\0';
    }();
    return set;
  }

  const bool active_;
  cudaStreamCaptureMode mode_ = cudaStreamCaptureModeRelaxed;
};

// The device copies that LiteRtDispatchNvidiaCopyTensorBuffersAsync queued and
// nobody has waited for yet (pending_copies.h). There are none in a process
// that never calls that entry point.
litert::nvidia::PendingCopies& PendingTensorBufferCopies() {
  static auto* pending =
      new litert::nvidia::PendingCopies(litert::nvidia::CudaPendingCopyOps());
  return *pending;
}

// Waits for the queued copies. Makes no device call when nothing is queued.
LiteRtStatus JoinPendingCopies() {
  litert::nvidia::PendingCopies& pending = PendingTensorBufferCopies();
  if (pending.Empty()) {
    return kLiteRtStatusOk;
  }
  RelaxedCaptureScope relaxed_capture(/*always=*/true);
  return CudaStatus(static_cast<cudaError_t>(pending.Join()),
                    "waiting for the queued tensor buffer copies");
}

// Waits for the queued copies if one of them reads or writes the device
// memory of `info`.
LiteRtStatus JoinPendingCopiesOf(const CudaTensorBufferInfo& info) {
  litert::nvidia::PendingCopies& pending = PendingTensorBufferCopies();
  if (pending.Empty()) {
    return kLiteRtStatusOk;
  }
  RelaxedCaptureScope relaxed_capture(/*always=*/true);
  return CudaStatus(static_cast<cudaError_t>(pending.JoinIfOverlapping(
                        reinterpret_cast<uintptr_t>(info.memory_handle),
                        std::max(info.bytes, CopyBytes(info)))),
                    "waiting for the queued copies of a tensor buffer");
}

// The invocations that returned to their caller before their work was done
// (pending_runs.h), inside a scope of LiteRtDispatchNvidiaDeferBegin. There
// are none in a process that never calls that entry point.
litert::nvidia::PendingRuns& PendingDeferredRuns() {
  static auto* pending = new litert::nvidia::PendingRuns();
  return *pending;
}

// What a failed wait for such invocations returns; the invocation that failed
// has logged why.
LiteRtStatus DeferredRunStatus(int status) {
  return status == 0 ? kLiteRtStatusOk : kLiteRtStatusErrorRuntimeFailure;
}

// Waits for the invocations that returned early. Calls nothing when there is
// none.
LiteRtStatus JoinPendingRuns() {
  litert::nvidia::PendingRuns& pending = PendingDeferredRuns();
  if (pending.Empty()) {
    return kLiteRtStatusOk;
  }
  RelaxedCaptureScope relaxed_capture(/*always=*/true);
  return DeferredRunStatus(pending.JoinAll());
}

// Waits for the work that nobody has waited for: the invocations that
// returned early, then the queued copies. For every entry point that can
// observe or change the contents of a buffer, free one, or queue work on the
// device, before it does. Makes no device call when nothing is pending.
LiteRtStatus JoinPendingWork() {
  LITERT_RETURN_IF_ERROR(JoinPendingRuns());
  return JoinPendingCopies();
}

// Waits for the pending work if any of it reads or writes the device memory of
// `info`. For the host locks: the runtime locks buffers that no pending work
// touches while that work runs.
LiteRtStatus JoinPendingWorkOf(const CudaTensorBufferInfo& info) {
  if (litert::nvidia::PendingRuns& pending = PendingDeferredRuns();
      !pending.Empty()) {
    RelaxedCaptureScope relaxed_capture(/*always=*/true);
    LITERT_RETURN_IF_ERROR(DeferredRunStatus(pending.JoinIfOverlapping(
        reinterpret_cast<uintptr_t>(info.memory_handle),
        std::max(info.bytes, CopyBytes(info)))));
  }
  return JoinPendingCopiesOf(info);
}

LiteRtStatus CreateCudaTensorBuffer(LiteRtGpuDeviceId device_id,
                                    LiteRtGpuQueueId queue_id,
                                    const LiteRtRankedTensorType* tensor_type,
                                    LiteRtTensorBufferType buffer_type,
                                    size_t bytes, size_t packed_bytes,
                                    HwMemoryInfoPtr* hw_memory_info) {
  RelaxedCaptureScope relaxed_capture;
  (void)device_id;
  (void)queue_id;
  if (hw_memory_info == nullptr || buffer_type != kNvidiaCudaTensorBufferType) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* info = new (std::nothrow) CudaTensorBufferInfo;
  if (info == nullptr) {
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  info->bytes = bytes;
  info->packed_bytes = packed_bytes;
  PopulateBoolMaskMetadata(tensor_type, info);
  // The buffer size comes from the producer's requirements; when it is
  // smaller than the tensor's packed size the producer stores the tensor
  // more compactly (a float32 KV cache kept as FP16), and the device
  // allocation, its copies and its clears are that size. The host cache
  // (Lock) stays at the tensor's packed size.
  void* device_ptr = nullptr;
  const LiteRtStatus status = CudaStatus(
      cudaMalloc(&device_ptr, NonZeroBytes(bytes != 0 ? bytes : packed_bytes)),
      "cudaMalloc CUDA tensor buffer");
  if (status != kLiteRtStatusOk) {
    delete info;
    return status;
  }
  info->memory_handle = device_ptr;
  info->raw_handle = device_ptr;
  info->owns_handle = true;
  CudaTensorBufferRegistry::Get().Add(info);
  *hw_memory_info = info;
  return kLiteRtStatusOk;
}

LiteRtStatus ImportCudaTensorBuffer(LiteRtGpuDeviceId device_id,
                                    LiteRtGpuQueueId queue_id,
                                    const LiteRtRankedTensorType* tensor_type,
                                    LiteRtTensorBufferType buffer_type,
                                    HwMemoryHandle hw_buffer_handle,
                                    size_t bytes, size_t packed_bytes,
                                    HwMemoryInfoPtr* hw_memory_info) {
  RelaxedCaptureScope relaxed_capture;
  (void)device_id;
  (void)queue_id;
  if (hw_memory_info == nullptr || buffer_type != kNvidiaCudaTensorBufferType) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LiteRtStatus status = ValidateCudaDevicePointer(hw_buffer_handle);
  if (status != kLiteRtStatusOk) {
    return status;
  }
  auto* info = new (std::nothrow) CudaTensorBufferInfo;
  if (info == nullptr) {
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  info->memory_handle = hw_buffer_handle;
  info->raw_handle = hw_buffer_handle;
  info->bytes = bytes;
  info->packed_bytes = packed_bytes;
  info->owns_handle = false;
  PopulateBoolMaskMetadata(tensor_type, info);
  CudaTensorBufferRegistry::Get().Add(info);
  *hw_memory_info = info;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyCudaTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  RelaxedCaptureScope relaxed_capture;
  // The buffer is freed whether the queued copies succeeded or not.
  const LiteRtStatus join_status = JoinPendingWork();
  auto* info = AsCudaTensorBufferInfo(hw_memory_info);
  if (info == nullptr) {
    return join_status;
  }
  CudaTensorBufferRegistry::Get().Remove(info);
  if (info->memory_handle != nullptr) {
    // A sampler that still reads another view of the allocation registers
    // again on its next call.
    FusedGreedyRegistry::Get().ForgetRange(info->memory_handle, info->bytes);
    GlobalFusedTopKRegistry().ForgetRange(info->memory_handle, info->bytes);
    DraftFeedRegistry::Get().ForgetRange(info->memory_handle, info->bytes);
  }
  LiteRtStatus status = join_status;
  if (info->host_cache != nullptr) {
    if (info->host_cache_pinned) {
      LiteRtStatus free_host_status =
          CudaStatus(cudaFreeHost(info->host_cache), "cudaFreeHost");
      if (free_host_status != kLiteRtStatusOk) {
        status = free_host_status;
      }
    } else {
      std::free(info->host_cache);
    }
    info->host_cache = nullptr;
    info->host_cache_device_ptr = nullptr;
  }
  if (info->owns_handle && info->memory_handle != nullptr) {
    LiteRtStatus free_device_status = CudaStatus(cudaFree(info->memory_handle),
                                                 "cudaFree CUDA tensor buffer");
    if (free_device_status != kLiteRtStatusOk) {
      status = free_device_status;
    }
  }
  delete info;
  return status;
}

LiteRtStatus LockCudaTensorBuffer(HwMemoryInfoPtr hw_memory_info,
                                  LiteRtTensorBufferLockMode mode,
                                  void** host_memory_ptr) {
  RelaxedCaptureScope relaxed_capture;
  auto* info = AsCudaTensorBufferInfo(hw_memory_info);
  if (info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(JoinPendingWorkOf(*info));
  if (info->locked) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  const size_t copy_bytes = CopyBytes(*info);
  if (info->host_cache == nullptr) {
    LITERT_RETURN_IF_ERROR(AllocateHostCache(info));
  }
  // A host copy that is newer than the device copy, or that already holds
  // it, is what the host reads; otherwise a completed device snapshot is read
  // in place of the live buffer that steps ahead may overwrite.
  if (copy_bytes > 0 && (mode == kLiteRtTensorBufferLockModeRead ||
                         mode == kLiteRtTensorBufferLockModeReadWrite)) {
    litert::nvidia::DeviceSnapshotRef snapshot;
    const litert::nvidia::BufferReadSource source =
        CudaTensorBufferRegistry::Get().ResolveRead(info, copy_bytes,
                                                    &snapshot);
    if (source != litert::nvidia::BufferReadSource::kHostCopy) {
      const bool from_snapshot =
          source == litert::nvidia::BufferReadSource::kDeviceSnapshot;
      const void* src_ptr = from_snapshot ? snapshot.ptr : info->memory_handle;
      LiteRtStatus status = CudaStatus(
          cudaMemcpy(info->host_cache, src_ptr, copy_bytes,
                     cudaMemcpyDeviceToHost),
          from_snapshot ? "cudaMemcpy CUDA tensor buffer D2H snapshot lock"
                        : "cudaMemcpy CUDA tensor buffer D2H lock");
      if (status != kLiteRtStatusOk) {
        return status;
      }
      if (from_snapshot) {
        CudaTensorBufferRegistry::Get().RecordSnapshotRead(snapshot.owner);
      }
    }
  }
  info->lock_mode = mode;
  info->locked = true;
  *host_memory_ptr = info->host_cache;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockCudaTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  RelaxedCaptureScope relaxed_capture;
  auto* info = AsCudaTensorBufferInfo(hw_memory_info);
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(JoinPendingWorkOf(*info));
  if (!info->locked) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  LiteRtStatus status = kLiteRtStatusOk;
  const size_t copy_bytes = CopyBytes(*info);
  if (copy_bytes > 0 &&
      (info->lock_mode == kLiteRtTensorBufferLockModeWrite ||
       info->lock_mode == kLiteRtTensorBufferLockModeReadWrite)) {
    if (DeferredUploadEnabled()) {
      CudaTensorBufferRegistry::Get().MarkHostWrite(info);
    } else {
      // The device contents change without an invocation: no fused argmax
      // of them can be fresh (a deferred write says so through host_dirty).
      FusedGreedyRegistry::Get().ForgetRange(info->memory_handle,
                                             std::max(info->bytes, copy_bytes));
      GlobalFusedTopKRegistry().ForgetRange(info->memory_handle,
                                            std::max(info->bytes, copy_bytes));
      CudaTensorBufferRegistry::Get().OnImmediateHostWrite(info->memory_handle);
      CudaTensorBufferRegistry::Get().InvalidateOverlappingCurrent(info);
      status = CudaStatus(cudaMemcpy(info->memory_handle, info->host_cache,
                                     copy_bytes, cudaMemcpyHostToDevice),
                          "cudaMemcpy CUDA tensor buffer H2D unlock");
      if (status == kLiteRtStatusOk) {
        // Pageable H2D cudaMemcpy on legacy stream 0 can return once staged
        // into CUDA's pinned buffer before DMA completes, and dispatch runs on
        // cudaStreamNonBlocking streams that do not wait on stream 0.
        status = CudaStatus(cudaStreamSynchronize(nullptr),
                            "cudaStreamSynchronize CUDA tensor buffer H2D "
                            "unlock");
      }
    }
  }
  info->locked = false;
  return status;
}

LiteRtStatus ClearCudaTensorBuffer(HwMemoryInfoPtr hw_memory_info) {
  // Always relaxed: a clear can come while another engine captures, before
  // that engine is known to run on a thread of its own.
  RelaxedCaptureScope relaxed_capture(/*always=*/true);
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  auto* info = AsCudaTensorBufferInfo(hw_memory_info);
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const size_t copy_bytes = CopyBytes(*info);
  if (copy_bytes == 0) {
    return kLiteRtStatusOk;
  }
  CudaTensorBufferRegistry::Get().Discard(info->memory_handle, copy_bytes);
  // The device contents change without an invocation: no fused argmax of them
  // can be fresh.
  FusedGreedyRegistry::Get().ForgetRange(info->memory_handle, info->bytes);
  GlobalFusedTopKRegistry().ForgetRange(info->memory_handle, info->bytes);
  // A runtime clears its states when a conversation starts over, while a
  // step the previous one ran ahead may still be writing them on its own
  // (non-blocking) stream: the zeros go in after every such write, or a
  // state rewritten in place (a gated-DeltaNet layer's) starts the next
  // conversation dirty. The runtime's steps ran on this thread's contexts.
  LITERT_RETURN_IF_ERROR(
      CudaStatus(InvocationStreams::Get().SynchronizeInvocations(),
                 "synchronizing the invocations before a clear"));
  LITERT_RETURN_IF_ERROR(
      CudaStatus(cudaMemset(info->memory_handle, 0, copy_bytes),
                 "cudaMemset CUDA tensor buffer"));
  // The memset runs on the default stream, which the invocations' streams
  // (non-blocking) do not wait for: the upload of what the host writes next
  // could land before it and be zeroed (native Windows, the 26B's vision
  // encoder read an image's patches as zeros, all or a prefix of them).
  return CudaStatus(cudaStreamSynchronize(nullptr),
                    "cudaStreamSynchronize CUDA tensor buffer clear");
}

Expected<size_t> TensorBufferPackedSize(
    const LiteRtRuntimeContext* runtime_context, LiteRtTensorBuffer buffer) {
  size_t size = 0;
  LiteRtStatus status =
      runtime_context->get_tensor_buffer_packed_size(buffer, &size);
  if (status == kLiteRtStatusOk) {
    return size;
  }
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_size(buffer, &size));
  return size;
}

void DestroyNvidiaGreedySamplerResources(NvidiaGreedySamplerContext* context) {
  if (context == nullptr) {
    return;
  }
  int previous_device = -1;
  const bool restore_device = context->device >= 0 &&
                              cudaGetDevice(&previous_device) == cudaSuccess &&
                              previous_device != context->device;
  if (restore_device) {
    cudaSetDevice(context->device);
  }
  if (context->stream != nullptr) {
    cudaStreamSynchronize(context->stream);
  }
  if (context->workspace != nullptr) {
    cudaFree(context->workspace);
  }
  if (context->device_result != nullptr) {
    cudaFree(context->device_result);
  }
  if (context->stream != nullptr) {
    cudaStreamDestroy(context->stream);
  }
  const bool pageable_result = context->host_result != nullptr &&
                               !context->host_result_page_locked &&
                               context->host_result_device == nullptr;
  FreeHostCopyBuffer(context->host_result, context->host_result_page_locked);
  context->host_result_device = nullptr;
  if (restore_device) {
    cudaSetDevice(previous_device);
  }
  FusedGreedyRegistry::Get().ForgetContext(context);
  if (context->calls > 0) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA CUDA greedy sampler completed %llu calls (%llu from "
               "the invocation's own argmax), %llu zero-copy%s",
               static_cast<unsigned long long>(context->calls),
               static_cast<unsigned long long>(context->fused_calls),
               static_cast<unsigned long long>(context->zero_copy_calls),
               pageable_result ? "; the host result is pageable memory" : "");
  }
}

// The host result of a greedy sampler for `rows` ids: host memory the device
// maps when the zero-copy upload is on and the ids are few enough for a
// kernel to deliver them (zero_copy_upload.h), with `device` its device
// address; page-locked memory as before otherwise, with `device` null, or
// pageable memory where the driver gives out none (AllocateHostCopyBuffer).
// `page_locked` tells which: FreeHostCopyBuffer frees it.
litert::nvidia::UploadBufferError AllocateGreedyHostResult(
    size_t rows, int32_t** host, int32_t** device, bool* page_locked) {
  *host = nullptr;
  *device = nullptr;
  *page_locked = true;
  const size_t bytes = rows * sizeof(int32_t);
  if (MappedHostCopyBufferAllowed() && ZeroCopyUploadActive() &&
      litert::nvidia::ZeroCopyResultEligible(bytes)) {
    void* mapped = nullptr;
    void* mapped_device = nullptr;
    if (AllocateMappedHostMemory(bytes, &mapped, &mapped_device)) {
      *host = static_cast<int32_t*>(mapped);
      *device = static_cast<int32_t*>(mapped_device);
      return {};
    }
  }
  static std::atomic<bool> warned{false};
  litert::nvidia::UploadBufferError error;
  const litert::nvidia::UploadBuffer buffer =
      AllocateHostCopyBuffer(bytes, "greedy sampler result", &warned, &error);
  if (buffer.data == nullptr) {
    return error;
  }
  *host = static_cast<int32_t*>(buffer.data);
  *page_locked = buffer.page_locked;
  return {};
}

// Enqueues on `stream` what puts the argmax ids of `rows` rows, at `device`,
// into a sampler's host result `host`. The ids stay at `device` for their
// device readers (a drafter's first step ahead, a step feed), so where the
// host result is memory the device maps (`host_device`, its device address)
// one launch of the zero-copy kernel writes them there, from device memory
// to host memory: work of the engine the argmax ran on, where the
// device-to-host copy was the copy engine's, one more crossing a step.
// `by_kernel` says so. Otherwise, with the upload off, and when the launch
// fails (the kernel is then off for the process), the copy as before.
cudaError_t EnqueueGreedyResult(int32_t* host, int32_t* host_device,
                                const int32_t* device, size_t rows,
                                cudaStream_t stream, bool* by_kernel) {
  *by_kernel = false;
  const size_t bytes = rows * sizeof(int32_t);
  if (host_device != nullptr && ZeroCopyUploadActive() &&
      litert::nvidia::ZeroCopyResultEligible(bytes)) {
    LiteRtNvidiaZeroCopyScatterEntry entry;
    // The destination is host memory, by its device address.
    entry.dst = host_device;
    entry.src = device;
    entry.bytes = static_cast<uint32_t>(bytes);
    entry.reserved = 0;
    const cudaError_t status =
        LiteRtNvidiaLaunchZeroCopyScatter(&entry, 1, stream);
    if (status == cudaSuccess) {
      *by_kernel = true;
      return cudaSuccess;
    }
    MarkZeroCopyUploadBroken(status);
  }
  return cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream);
}

LiteRtStatus EnsureNvidiaGreedySamplerResources(
    NvidiaGreedySamplerContext* context, int device, size_t count,
    size_t rows) {
  if (context->device >= 0 && context->device != device) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (context->device < 0) {
    int compute_capability_major = 0;
    const cudaError_t capability_status = cudaDeviceGetAttribute(
        &compute_capability_major, cudaDevAttrComputeCapabilityMajor, device);
    if (capability_status != cudaSuccess) {
      return CudaStatus(capability_status,
                        "cudaDeviceGetAttribute CUDA greedy sampler");
    }
    // The archive carries compute_80 PTX. Older devices can still use the
    // TensorRT-RTX path, so keep them on the CPU sampler.
    if (compute_capability_major < 8) {
      return kLiteRtStatusErrorUnsupported;
    }

    cudaStream_t stream = nullptr;
    int32_t* device_result = nullptr;
    int32_t* host_result = nullptr;
    int32_t* host_result_device = nullptr;
    bool host_result_page_locked = true;
    auto clean_up_partial_initialization = [&] {
      FreeHostCopyBuffer(host_result, host_result_page_locked);
      if (device_result != nullptr) {
        cudaFree(device_result);
      }
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
      }
    };
    cudaError_t cuda_status =
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (cuda_status != cudaSuccess) {
      clean_up_partial_initialization();
      return CudaStatus(cuda_status,
                        "cudaStreamCreateWithFlags CUDA greedy sampler");
    }
    cuda_status = cudaMalloc(reinterpret_cast<void**>(&device_result),
                             rows * sizeof(int32_t));
    if (cuda_status != cudaSuccess) {
      clean_up_partial_initialization();
      return CudaStatus(cuda_status, "cudaMalloc CUDA greedy sampler result");
    }
    const litert::nvidia::UploadBufferError host_error =
        AllocateGreedyHostResult(rows, &host_result, &host_result_device,
                                 &host_result_page_locked);
    if (!host_error.ok()) {
      clean_up_partial_initialization();
      return HostCopyBufferStatus(host_error, "CUDA greedy sampler result");
    }
    context->device = device;
    context->stream = stream;
    context->device_result = device_result;
    context->host_result = host_result;
    context->host_result_device = host_result_device;
    context->host_result_page_locked = host_result_page_locked;
    context->result_capacity = rows;
    LITERT_LOG(LITERT_INFO,
               "NVIDIA CUDA greedy sampler initialized on device %d", device);
  }
  if (context->result_capacity < rows) {
    // Previous calls synchronize before returning. Keep old allocations valid
    // until both larger result buffers have been allocated successfully.
    int32_t* device_result = nullptr;
    int32_t* host_result = nullptr;
    int32_t* host_result_device = nullptr;
    bool host_result_page_locked = true;
    LITERT_RETURN_IF_ERROR(
        CudaStatus(cudaMalloc(reinterpret_cast<void**>(&device_result),
                              rows * sizeof(int32_t)),
                   "cudaMalloc CUDA greedy sampler batched results"));
    const litert::nvidia::UploadBufferError host_error =
        AllocateGreedyHostResult(rows, &host_result, &host_result_device,
                                 &host_result_page_locked);
    if (!host_error.ok()) {
      cudaFree(device_result);
      return HostCopyBufferStatus(host_error,
                                  "CUDA greedy sampler batched results");
    }
    std::swap(context->device_result, device_result);
    std::swap(context->host_result, host_result);
    // The old host result goes below, its device address with it, as the
    // kind of memory it is.
    std::swap(context->host_result_page_locked, host_result_page_locked);
    context->host_result_device = host_result_device;
    context->result_capacity = rows;
    const cudaError_t device_free_status = cudaFree(device_result);
    const cudaError_t host_free_status =
        FreeHostCopyBuffer(host_result, host_result_page_locked);
    LITERT_RETURN_IF_ERROR(CudaStatus(
        device_free_status, "cudaFree CUDA greedy sampler old results"));
    LITERT_RETURN_IF_ERROR(CudaStatus(
        host_free_status, "cudaFreeHost CUDA greedy sampler old results"));
  }
  const size_t required = LiteRtNvidiaArgMaxRowsWorkspaceBytes(rows, count);
  if (required == 0) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (context->workspace_bytes < required) {
    if (context->workspace != nullptr) {
      LITERT_RETURN_IF_ERROR(
          CudaStatus(cudaFree(context->workspace),
                     "cudaFree CUDA greedy sampler workspace"));
      context->workspace = nullptr;
      context->workspace_bytes = 0;
    }
    LITERT_RETURN_IF_ERROR(
        CudaStatus(cudaMalloc(&context->workspace, required),
                   "cudaMalloc CUDA greedy sampler workspace"));
    context->workspace_bytes = required;
  }
  return kLiteRtStatusOk;
}

// If a sampler reads the logits at `device_ptr`, enqueues their argmax and
// what brings the ids to the sampler's host buffer (EnqueueGreedyResult: a
// kernel, or a copy) on `stream`, and lists the pointer in `enqueued`
// (SetFresh once the stream has synchronized). The
// sampler's first, direct call set the context's device and registered the
// entry; a resource failure leaves the entry stale and the sampler on its own
// path, a launch failure is an error of the invocation.
// `host_destination` (null: the sampler's own host result) takes the ids,
// `device_destination` (null: the sampler's own device result) takes the
// device argmax output, and `keep_fresh` leaves the sampler's result as it is:
// a step run ahead of the host (StepFeed / DraftFeed) must not stale the
// result the host is about to take or clobber the sampler's device result.
// Such a step's ids go to its `host_destination` by a copy, as they did.
// `delivery` (null: not asked) is told how the ids go to the host.
Expected<void> EnqueueFusedGreedy(void* device_ptr, cudaStream_t stream,
                                  std::vector<const void*>* enqueued,
                                  int32_t* host_destination = nullptr,
                                  bool keep_fresh = false,
                                  int32_t* device_destination = nullptr,
                                  ResultDelivery* delivery = nullptr) {
  FusedGreedyEntry entry;
  if (device_ptr == nullptr ||
      !FusedGreedyRegistry::Get().Find(device_ptr, &entry) ||
      entry.context == nullptr || entry.context->device < 0) {
    return {};
  }
  NvidiaGreedySamplerContext* context = entry.context;
  if (!keep_fresh) {
    FusedGreedyRegistry::Get().SetFresh(device_ptr, false);
  }
  if (EnsureNvidiaGreedySamplerResources(context, context->device, entry.count,
                                         entry.rows) != kLiteRtStatusOk) {
    return {};
  }
  int32_t* const device_result = device_destination != nullptr
                                     ? device_destination
                                     : context->device_result;
  // Before the launch, which may leave a kernel on the stream and report a
  // failure all the same (ResultDelivery).
  if (delivery != nullptr) delivery->buffers_in_use = true;
  const cudaError_t launch_status =
      entry.fp16 ? LiteRtNvidiaLaunchF16ArgMaxRows(
                       static_cast<const uint16_t*>(device_ptr), entry.rows,
                       entry.count, context->workspace,
                       context->workspace_bytes, device_result, stream)
                 : LiteRtNvidiaLaunchF32ArgMaxRows(
                       static_cast<const float*>(device_ptr), entry.rows,
                       entry.count, context->workspace,
                       context->workspace_bytes, device_result, stream);
  LITERT_RETURN_IF_ERROR(CudaOk(launch_status, "Launch fused greedy argmax"));
  if (host_destination != nullptr) {
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpyAsync(host_destination, device_result,
                               entry.rows * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync fused greedy result"));
    if (delivery != nullptr) ++delivery->copies;
  } else {
    bool by_kernel = false;
    LITERT_RETURN_IF_ERROR(CudaOk(
        EnqueueGreedyResult(context->host_result, context->host_result_device,
                            device_result, entry.rows, stream, &by_kernel),
        "cudaMemcpyAsync fused greedy result"));
    context->fused_by_kernel = by_kernel;
    if (delivery != nullptr && !by_kernel) ++delivery->copies;
  }
  enqueued->push_back(device_ptr);
  return {};
}

// IEEE half bits to float, on the host (the diagnostics).
float __half2float_host(uint16_t bits) {
  const uint32_t sign = (bits >> 15) & 1;
  const uint32_t exponent = (bits >> 10) & 0x1f;
  const uint32_t mantissa = bits & 0x3ff;
  float value;
  if (exponent == 0) {
    value = std::ldexp(static_cast<float>(mantissa), -24);
  } else if (exponent == 0x1f) {
    value = mantissa == 0 ? INFINITY : NAN;
  } else {
    value = std::ldexp(static_cast<float>(mantissa | 0x400),
                       static_cast<int>(exponent) - 25);
  }
  return sign ? -value : value;
}

// Lazy device-side logits snapshots for fed steps (logits_snapshot.h): keeps
// logits on device via a D2D copy into per-handoff snapshot slots instead of
// downloading logits to pinned host memory every step. Read per context so
// tests can toggle it in-process. LITERT_NVIDIA_DISPATCH_LAZY_LOGITS=0 takes
// the legacy pinned-host prefetch path.
bool LazyLogitsEnabled() {
  return litert::nvidia::ParseLazyLogitsEnv(
      std::getenv("LITERT_NVIDIA_DISPATCH_LAZY_LOGITS"));
}

// Maximum number of MTP drafter steps chained ahead per round (draft_chain.h).
// Read per context so tests can toggle it in-process. Unset chains the full
// learned round (up to kDraftFeedDepth = 7); =1 keeps the legacy single-step
// chain; =0 disables draft chaining.
int DraftChainDepth() {
  return litert::nvidia::ParseDraftChainDepth(
      std::getenv("LITERT_NVIDIA_DISPATCH_DRAFT_CHAIN_DEPTH"));
}

// The step feed (bytecode.h, TensorRtStepFeed): a decode step run on the
// device before the host asks for it. LITERT_NVIDIA_DISPATCH_STEP_FEED=0
// keeps every step waiting for the host.
bool StepFeedEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_STEP_FEED");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// The feed's table, when the bytecode's is a view of the model file (the
// tied head), is read where the engine's weight memory holds those bytes
// instead of a copy of its own. LITERT_NVIDIA_DISPATCH_STEP_FEED_SHARE_TABLE=0
// reads the file into a copy, as before.
bool StepFeedShareTable() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_DISPATCH_STEP_FEED_SHARE_TABLE");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// LITERT_NVIDIA_DISPATCH_STEP_FEED_FORCE_MISS=N (0 or unset: never) declares
// every Nth verified step a miss, whether the host's inputs matched or not:
// a check that the real step after a miss runs on the host's inputs, with
// the misses counted but the feed not stopped for them.
uint64_t StepFeedForcedMissEvery() {
  static const uint64_t every = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_DISPATCH_STEP_FEED_FORCE_MISS");
    return value == nullptr ? 0 : std::strtoull(value, nullptr, 10);
  }();
  return every;
}

// The feed stops when the steps run ahead miss too often: at first when the
// misses outnumber the hits (an embedder the table is not tied to, an input
// the feed does not write), later when more than this share of the steps
// missed (a sampler that picks the argmax most of the time, not always): a
// miss wastes every step ahead, more than the hits between them save.
constexpr uint64_t kStepFeedMaxMisses = 4;
constexpr uint64_t kStepFeedMissPercent = 3;
constexpr uint64_t kStepFeedMissWindow = 64;

struct ResolvedSamplerLogits {
  HwMemoryHandle handle = nullptr;
  void* device_logits = nullptr;
  size_t allocation_size = 0;
  bool fp16 = false;
  int device = -1;
};

// A dense [1, rows, count] float32 (or, unless legacy_f32_only, float16)
// NVIDIA CUDA buffer, after its producer's event: its handle, its device
// pointer and its device. Unsupported buffers, element types and layouts are
// kLiteRtStatusErrorUnsupported, so a caller can keep its host sampler.
LiteRtStatus ResolveSamplerLogits(const LiteRtRuntimeContext* runtime_context,
                                  LiteRtTensorBuffer logits, size_t rows,
                                  size_t count, bool legacy_f32_only,
                                  ResolvedSamplerLogits* resolved) {
  if (runtime_context->get_tensor_buffer_type == nullptr ||
      runtime_context->get_tensor_buffer_tensor_type == nullptr ||
      runtime_context->get_tensor_buffer_packed_size == nullptr ||
      runtime_context->get_tensor_buffer_size == nullptr ||
      runtime_context->get_tensor_buffer_offset == nullptr ||
      runtime_context->has_tensor_buffer_event == nullptr ||
      runtime_context->get_tensor_buffer_event == nullptr ||
      runtime_context->wait_event == nullptr ||
      runtime_context->get_tensor_buffer_custom_tensor_buffer_handle ==
          nullptr) {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtTensorBufferType buffer_type;
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_type(logits, &buffer_type));
  if (buffer_type != kNvidiaCudaTensorBufferType) {
    return kLiteRtStatusErrorUnsupported;
  }
  LiteRtRankedTensorType tensor_type;
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_tensor_type(logits, &tensor_type));
  const bool fp16 = tensor_type.element_type == kLiteRtElementTypeFloat16;
  if ((tensor_type.element_type != kLiteRtElementTypeFloat32 &&
       (legacy_f32_only || !fp16)) ||
      tensor_type.layout.rank != 3 || tensor_type.layout.dimensions[0] != 1 ||
      tensor_type.layout.dimensions[1] != static_cast<int32_t>(rows) ||
      tensor_type.layout.dimensions[2] != static_cast<int32_t>(count) ||
      (legacy_f32_only ? tensor_type.layout.has_strides
                       : !litert::nvidia::TensorBufferLayoutMatches(
                             tensor_type.layout, false))) {
    return kLiteRtStatusErrorUnsupported;
  }
  size_t packed_size = 0;
  size_t allocation_size = 0;
  size_t offset = 0;
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_packed_size(logits, &packed_size));
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_offset(logits, &offset));
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_size(logits, &allocation_size));
  const size_t element_bytes = fp16 ? sizeof(uint16_t) : sizeof(float);
  if (packed_size != rows * count * element_bytes) {
    return kLiteRtStatusErrorUnsupported;
  }
  bool has_event = false;
  LITERT_RETURN_IF_ERROR(
      runtime_context->has_tensor_buffer_event(logits, &has_event));
  if (has_event) {
    LiteRtEvent event = nullptr;
    LITERT_RETURN_IF_ERROR(
        runtime_context->get_tensor_buffer_event(logits, &event));
    if (event != nullptr) {
      LITERT_RETURN_IF_ERROR(
          runtime_context->wait_event(event, /*timeout_in_ms=*/-1));
    }
  }
  HwMemoryHandle handle = nullptr;
  LITERT_RETURN_IF_ERROR(
      runtime_context->get_tensor_buffer_custom_tensor_buffer_handle(logits,
                                                                     &handle));
  if (handle == nullptr) {
    return kLiteRtStatusErrorUnsupported;
  }
  LITERT_ASSIGN_OR_RETURN(auto* device_logits,
                          litert::nvidia::ResolveCudaTensorBufferView(
                              handle, allocation_size, offset, packed_size));
  if (reinterpret_cast<uintptr_t>(device_logits) % element_bytes != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  cudaPointerAttributes attributes{};
  const cudaError_t attributes_status =
      cudaPointerGetAttributes(&attributes, device_logits);
  if (attributes_status != cudaSuccess || attributes.devicePointer == nullptr ||
      (attributes.type != cudaMemoryTypeDevice &&
       attributes.type != cudaMemoryTypeManaged)) {
    cudaGetLastError();
    return kLiteRtStatusErrorUnsupported;
  }
  resolved->handle = handle;
  resolved->device_logits = device_logits;
  resolved->allocation_size = allocation_size;
  resolved->fp16 = fp16;
  resolved->device = attributes.device;
  return kLiteRtStatusOk;
}

// Two-stage tiled top-k candidate selection (topk_candidates_kernel.h).
// LITERT_NVIDIA_DISPATCH_TILED_TOPK=0 keeps the single-block kernel.
bool TiledTopKEnabled() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_TILED_TOPK");
  return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

cudaError_t LaunchTopKCandidateRows(const void* logits, bool fp16, size_t rows,
                                    size_t count, int32_t k,
                                    int32_t* device_ids, float* device_values,
                                    int32_t* device_flags, void* workspace,
                                    size_t workspace_bytes, bool tiled,
                                    cudaStream_t stream) {
  if (tiled && workspace != nullptr &&
      workspace_bytes >=
          LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(rows, count, k)) {
    return fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRowsTiled(
                      static_cast<const uint16_t*>(logits), rows, count, k,
                      device_ids, device_values, device_flags, workspace,
                      workspace_bytes, stream)
                : LiteRtNvidiaLaunchF32TopKCandidateRowsTiled(
                      static_cast<const float*>(logits), rows, count, k,
                      device_ids, device_values, device_flags, workspace,
                      workspace_bytes, stream);
  }
  return fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRows(
                    static_cast<const uint16_t*>(logits), rows, count, k,
                    device_ids, device_values, device_flags, stream)
              : LiteRtNvidiaLaunchF32TopKCandidateRows(
                    static_cast<const float*>(logits), rows, count, k,
                    device_ids, device_values, device_flags, stream);
}

// The k largest logits of every row (topk_candidates_c_api.h).
struct NvidiaTopKCandidatesContext {
  const LiteRtRuntimeContext* runtime_context = nullptr;
  int device = -1;
  cudaStream_t stream = nullptr;
  int32_t* device_ids = nullptr;
  float* device_values = nullptr;
  int32_t* device_flags = nullptr;
  int32_t* host_ids = nullptr;
  float* host_values = nullptr;
  int32_t* host_flags = nullptr;
  // Whether the three host buffers are page-locked memory, freed with
  // cudaFreeHost, or pageable memory (AllocateHostCopyBuffer): all three are
  // of one kind.
  bool host_results_page_locked = true;
  // The device's addresses of the three host buffers when they are host
  // memory the device maps (all three, or none): the candidate kernel then
  // writes its results there, where the host reads them, and nothing is
  // copied from the device buffers. The kernel stores every result once and
  // reads none back, and nothing on the device reads them.
  int32_t* host_ids_device = nullptr;
  float* host_values_device = nullptr;
  int32_t* host_flags_device = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  bool tiled = false;
  bool fused = false;
  // Candidate slots (rows * k) and row slots the buffers hold.
  size_t slots = 0;
  size_t row_slots = 0;
  uint64_t calls = 0;
  uint64_t fused_taken = 0;
  uint64_t fused_fallbacks = 0;
  // Whether the invocation's last selection wrote the host buffers in place.
  bool fused_in_place = false;
  // Calls whose candidates reached the host without a device-to-host copy.
  uint64_t zero_copy_calls = 0;
};

void FreeNvidiaTopKCandidatesBuffers(NvidiaTopKCandidatesContext* context) {
  if (context->device_ids != nullptr) cudaFree(context->device_ids);
  if (context->device_values != nullptr) cudaFree(context->device_values);
  if (context->device_flags != nullptr) cudaFree(context->device_flags);
  FreeHostCopyBuffer(context->host_ids, context->host_results_page_locked);
  FreeHostCopyBuffer(context->host_values, context->host_results_page_locked);
  FreeHostCopyBuffer(context->host_flags, context->host_results_page_locked);
  if (context->workspace != nullptr) cudaFree(context->workspace);
  context->device_ids = nullptr;
  context->device_values = nullptr;
  context->device_flags = nullptr;
  context->host_ids = nullptr;
  context->host_values = nullptr;
  context->host_flags = nullptr;
  context->host_results_page_locked = true;
  context->host_ids_device = nullptr;
  context->host_values_device = nullptr;
  context->host_flags_device = nullptr;
  context->workspace = nullptr;
  context->workspace_bytes = 0;
  context->slots = 0;
  context->row_slots = 0;
}

// The three host result buffers of a selector, for `slots` candidates of
// `rows` rows, as host memory the device maps: all three, with their device
// addresses, or none. False, with nothing allocated, when the zero-copy
// upload is off, when the candidates are too many for results written in
// place (zero_copy_upload.h), when page-locked memory is turned off or was
// refused (MappedHostCopyBufferAllowed), and when an allocation fails: the
// caller takes memory the results are copied to.
bool AllocateMappedTopKCandidateResults(NvidiaTopKCandidatesContext* context,
                                        size_t slots, size_t rows) {
  if (!MappedHostCopyBufferAllowed() || !ZeroCopyUploadActive() ||
      !litert::nvidia::ZeroCopyResultEligible(slots * sizeof(int32_t))) {
    return false;
  }
  const size_t bytes[3] = {slots * sizeof(int32_t), slots * sizeof(float),
                           rows * sizeof(int32_t)};
  void* host[3] = {nullptr, nullptr, nullptr};
  void* device[3] = {nullptr, nullptr, nullptr};
  for (int i = 0; i < 3; ++i) {
    if (!AllocateMappedHostMemory(bytes[i], &host[i], &device[i])) {
      for (int made = 0; made < i; ++made) cudaFreeHost(host[made]);
      return false;
    }
  }
  context->host_ids = static_cast<int32_t*>(host[0]);
  context->host_values = static_cast<float*>(host[1]);
  context->host_flags = static_cast<int32_t*>(host[2]);
  context->host_ids_device = static_cast<int32_t*>(device[0]);
  context->host_values_device = static_cast<float*>(device[1]);
  context->host_flags_device = static_cast<int32_t*>(device[2]);
  context->host_results_page_locked = true;
  return true;
}

// The three host result buffers of a selector, for `slots` candidates of
// `rows` rows, as memory the results are copied to: page-locked, all three,
// or, when the driver refuses any of them, pageable, all three
// (AllocateHostCopyBuffer). On any error (non-refusal CUDA failure,
// cudaFreeHost failure during conversion, or out of host memory), every
// remaining buffer is unwound and the error is returned.
litert::nvidia::UploadBufferError AllocateCopiedTopKCandidateResults(
    NvidiaTopKCandidatesContext* context, size_t slots, size_t rows) {
  const size_t bytes[3] = {slots * sizeof(int32_t), slots * sizeof(float),
                           rows * sizeof(int32_t)};
  static std::atomic<bool> warned{false};
  litert::nvidia::UploadBuffer buffers[3];
  bool all_page_locked = false;
  const litert::nvidia::UploadBufferError error =
      litert::nvidia::AllocateUniformUploadBuffers(
          bytes, 3,
          [&](size_t size, litert::nvidia::UploadBuffer* buffer) {
            litert::nvidia::UploadBufferError entry_error;
            *buffer = AllocateHostCopyBuffer(size, "top-k candidate results",
                                             &warned, &entry_error);
            return entry_error;
          },
          litert::nvidia::AllocatePageableUploadMemory,
          [](void* data) { return static_cast<int>(cudaFreeHost(data)); },
          litert::nvidia::FreePageableUploadMemory, buffers, &all_page_locked);
  if (!error.ok()) {
    return error;
  }
  context->host_ids = static_cast<int32_t*>(buffers[0].data);
  context->host_values = static_cast<float*>(buffers[1].data);
  context->host_flags = static_cast<int32_t*>(buffers[2].data);
  context->host_results_page_locked = all_page_locked;
  return {};
}

void DestroyNvidiaTopKCandidatesResources(
    NvidiaTopKCandidatesContext* context) {
  if (context == nullptr) {
    return;
  }
  GlobalFusedTopKRegistry().ForgetContext(context);
  int previous_device = -1;
  const bool restore_device = context->device >= 0 &&
                              cudaGetDevice(&previous_device) == cudaSuccess &&
                              previous_device != context->device;
  if (restore_device) {
    cudaSetDevice(context->device);
  }
  if (context->stream != nullptr) {
    cudaStreamSynchronize(context->stream);
  }
  const bool pageable_results = context->host_ids != nullptr &&
                                !context->host_results_page_locked &&
                                context->host_ids_device == nullptr;
  FreeNvidiaTopKCandidatesBuffers(context);
  if (context->stream != nullptr) {
    cudaStreamDestroy(context->stream);
    context->stream = nullptr;
  }
  if (restore_device) {
    cudaSetDevice(previous_device);
  }
  if (context->calls > 0) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA CUDA top-k candidate selection completed %llu calls "
               "(fused top-k: %llu taken, %llu fallbacks), %llu zero-copy%s",
               static_cast<unsigned long long>(context->calls),
               static_cast<unsigned long long>(context->fused_taken),
               static_cast<unsigned long long>(context->fused_fallbacks),
               static_cast<unsigned long long>(context->zero_copy_calls),
               pageable_results ? "; the host results are pageable memory"
                                : "");
  }
}

LiteRtStatus EnsureNvidiaTopKCandidatesResources(
    NvidiaTopKCandidatesContext* context, int device, size_t rows, size_t count,
    size_t k) {
  if (context->device >= 0 && context->device != device) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (context->device < 0) {
    int compute_capability_major = 0;
    const cudaError_t capability_status = cudaDeviceGetAttribute(
        &compute_capability_major, cudaDevAttrComputeCapabilityMajor, device);
    if (capability_status != cudaSuccess) {
      return CudaStatus(capability_status,
                        "cudaDeviceGetAttribute CUDA top-k candidates");
    }
    // The archive carries compute_80 PTX; older devices keep the host path.
    if (compute_capability_major < 8) {
      return kLiteRtStatusErrorUnsupported;
    }
    cudaStream_t stream = nullptr;
    LITERT_RETURN_IF_ERROR(
        CudaStatus(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags CUDA top-k candidates"));
    context->device = device;
    context->stream = stream;
    LITERT_LOG(LITERT_INFO,
               "NVIDIA CUDA top-k candidate selection initialized on device %d",
               device);
  }
  const size_t slots = rows * k;
  if (context->slots < slots || context->row_slots < rows) {
    // Previous calls synchronized before returning: the buffers are idle.
    FreeNvidiaTopKCandidatesBuffers(context);
    cudaError_t status =
        cudaMalloc(reinterpret_cast<void**>(&context->device_ids),
                   slots * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&context->device_values),
                           slots * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&context->device_flags),
                           rows * sizeof(int32_t)) != cudaSuccess
            ? cudaGetLastError()
            : cudaSuccess;
    if (status != cudaSuccess) {
      FreeNvidiaTopKCandidatesBuffers(context);
      return CudaStatus(status, "allocate CUDA top-k candidate buffers");
    }
    // The device buffers stay: a call with the zero-copy upload off copies
    // from them, whatever the host buffers are.
    if (!AllocateMappedTopKCandidateResults(context, slots, rows)) {
      const litert::nvidia::UploadBufferError host_error =
          AllocateCopiedTopKCandidateResults(context, slots, rows);
      if (!host_error.ok()) {
        FreeNvidiaTopKCandidatesBuffers(context);
        return HostCopyBufferStatus(host_error,
                                    "CUDA top-k candidate host results");
      }
    }
    context->slots = slots;
    context->row_slots = rows;
  }
  if (context->tiled) {
    const size_t required = LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(
        rows, count, static_cast<int>(k));
    if (required > 0 && context->workspace_bytes < required) {
      if (context->workspace != nullptr) {
        LITERT_RETURN_IF_ERROR(
            CudaStatus(cudaFree(context->workspace),
                       "cudaFree CUDA top-k candidates workspace"));
        context->workspace = nullptr;
        context->workspace_bytes = 0;
      }
      LITERT_RETURN_IF_ERROR(
          CudaStatus(cudaMalloc(&context->workspace, required),
                     "cudaMalloc CUDA top-k candidates workspace"));
      context->workspace_bytes = required;
    }
  }
  return kLiteRtStatusOk;
}

// If a selector context registered top-k candidates for `device_ptr`,
// enqueues the candidate kernel on `stream` before the invocation
// synchronizes: writing the selector's host buffers in place when the device
// maps them, followed by its three D2H copies otherwise. A resource failure
// leaves the entry stale so the selector falls back cleanly; a launch/copy
// failure is an invocation error. `delivery` (null: not asked) is told how
// the candidates go to the host.
Expected<void> EnqueueFusedTopK(
    void* device_ptr, size_t output_bytes, bool step_feed_logits_port,
    cudaStream_t stream,
    std::vector<std::pair<const void*, const void*>>* enqueued,
    ResultDelivery* delivery = nullptr) {
  litert::nvidia::FusedTopKEntry entry;
  if (device_ptr == nullptr ||
      !GlobalFusedTopKRegistry().BeginEnqueue(
          device_ptr, output_bytes, step_feed_logits_port,
          LiteRtNvidiaTopKCandidatesMaxK(), &entry)) {
    return {};
  }
  auto* context = static_cast<NvidiaTopKCandidatesContext*>(entry.context);
  if (context == nullptr || !context->fused || context->device < 0) {
    return {};
  }
  int current_device = -1;
  if (cudaGetDevice(&current_device) != cudaSuccess ||
      current_device != context->device) {
    return {};
  }
  if (EnsureNvidiaTopKCandidatesResources(
          context, context->device, entry.rows, entry.count,
          static_cast<size_t>(entry.k)) != kLiteRtStatusOk) {
    return {};
  }
  // Host buffers the device maps are the kernel's outputs, by their device
  // addresses: the results are where the host reads them, with no copy.
  const bool in_place =
      context->host_ids_device != nullptr && ZeroCopyUploadActive();
  // Before the launch, which may leave a kernel on the stream and report a
  // failure all the same (ResultDelivery).
  if (delivery != nullptr) delivery->buffers_in_use = true;
  const cudaError_t launch_status = LaunchTopKCandidateRows(
      device_ptr, entry.fp16, entry.rows, entry.count, entry.k,
      in_place ? context->host_ids_device : context->device_ids,
      in_place ? context->host_values_device : context->device_values,
      in_place ? context->host_flags_device : context->device_flags,
      context->workspace, context->workspace_bytes, context->tiled, stream);
  LITERT_RETURN_IF_ERROR(
      CudaOk(launch_status, "Launch fused top-k candidates"));
  context->fused_in_place = in_place;
  if (!in_place) {
    const size_t slots = entry.rows * static_cast<size_t>(entry.k);
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpyAsync(context->host_ids, context->device_ids,
                               slots * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream),
               "cudaMemcpyAsync fused top-k candidate ids"));
    if (delivery != nullptr) ++delivery->copies;
    LITERT_RETURN_IF_ERROR(CudaOk(
        cudaMemcpyAsync(context->host_values, context->device_values,
                        slots * sizeof(float), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync fused top-k candidate values"));
    if (delivery != nullptr) ++delivery->copies;
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpyAsync(context->host_flags, context->device_flags,
                               entry.rows * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync fused top-k candidate flags"));
    if (delivery != nullptr) ++delivery->copies;
  }
  enqueued->emplace_back(device_ptr, context);
  return {};
}

LiteRtStatus SelectNvidiaTopKCandidates(NvidiaTopKCandidatesContext* context,
                                        LiteRtTensorBuffer logits, size_t rows,
                                        size_t count, int32_t k, int32_t* ids,
                                        float* values, int32_t* row_flags) {
  if (context == nullptr || logits == nullptr || ids == nullptr ||
      values == nullptr || row_flags == nullptr || rows == 0 || count == 0 ||
      rows > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      count > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      rows > std::numeric_limits<size_t>::max() / count / sizeof(float) ||
      k < 1 || k > LiteRtNvidiaTopKCandidatesMaxK() ||
      static_cast<size_t>(k) > count || context->runtime_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  ResolvedSamplerLogits resolved;
  LITERT_RETURN_IF_ERROR(
      ResolveSamplerLogits(context->runtime_context, logits, rows, count,
                           /*legacy_f32_only=*/false, &resolved));
  if (context->device >= 0 && context->device != resolved.device) {
    return kLiteRtStatusErrorUnsupported;
  }
  StepHandoff handoff;
  const bool fed =
      StepHandoffRegistry::Get().Find(resolved.device_logits, &handoff);
  if (fed && rows == 1 &&
      !CudaTensorBufferRegistry::Get().AnyHostNewer(resolved.handle) &&
      handoff.k == k &&
      (handoff.flags[0] & kLiteRtNvidiaTopKCandidatesInconsistent) == 0) {
    // The decode step that feeds itself selected these for the host already
    // (its own sampling of the step's logits), and the step is synchronized.
    // A selection that failed its check is made again below, which reports
    // it as this call's own would be.
    std::copy_n(handoff.ids, k, ids);
    std::copy_n(handoff.values, k, values);
    row_flags[0] = (handoff.flags[0] & kLiteRtNvidiaTopKCandidatesNaN)
                       ? LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN
                       : 0;
    ++context->calls;
    return kLiteRtStatusOk;
  }
  const bool host_newer =
      CudaTensorBufferRegistry::Get().AnyHostNewer(resolved.handle);
  if (context->fused && !fed) {
    const size_t slots = rows * static_cast<size_t>(k);
    bool inconsistent = context->host_ids == nullptr ||
                        context->host_values == nullptr ||
                        context->host_flags == nullptr ||
                        context->slots < slots || context->row_slots < rows;
    if (!inconsistent) {
      for (size_t row = 0; row < rows; ++row) {
        if ((context->host_flags[row] &
             kLiteRtNvidiaTopKCandidatesInconsistent) != 0) {
          inconsistent = true;
          break;
        }
      }
    }
    const litert::nvidia::FusedTopKTakeResult take =
        GlobalFusedTopKRegistry().TakeFresh(resolved.device_logits, context,
                                            rows, count, k, resolved.fp16,
                                            host_newer, inconsistent);
    if (take == litert::nvidia::FusedTopKTakeResult::kTaken) {
      // The invocation that wrote these logits ran top-k selection and the
      // three downloads on its stream before synchronizing.
      std::copy_n(context->host_ids, slots, ids);
      std::copy_n(context->host_values, slots, values);
      for (size_t row = 0; row < rows; ++row) {
        row_flags[row] =
            (context->host_flags[row] & kLiteRtNvidiaTopKCandidatesNaN)
                ? LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN
                : 0;
      }
      ++context->calls;
      ++context->fused_taken;
      if (context->fused_in_place) ++context->zero_copy_calls;
      return kLiteRtStatusOk;
    }
    if (take == litert::nvidia::FusedTopKTakeResult::kFallback) {
      ++context->fused_fallbacks;
    }
  }
  int previous_device = -1;
  LITERT_RETURN_IF_ERROR(CudaStatus(cudaGetDevice(&previous_device),
                                    "cudaGetDevice top-k candidates"));
  const bool restore_device = previous_device != resolved.device;
  if (restore_device) {
    LITERT_RETURN_IF_ERROR(CudaStatus(cudaSetDevice(resolved.device),
                                      "cudaSetDevice top-k candidates"));
  }
  // A direct call is about to reuse or reallocate this context's host result
  // buffers: any fresh fused entry this context held for another logits buffer
  // is no longer valid.
  GlobalFusedTopKRegistry().InvalidateContext(context);
  LiteRtStatus status = EnsureNvidiaTopKCandidatesResources(
      context, resolved.device, rows, count, static_cast<size_t>(k));
  if (status == kLiteRtStatusOk && fed) {
    // The steps ahead overwrite the logits buffer on their own stream: the
    // reader waits for the newest, then puts the host's copy of the step's
    // logits (prefetched, with what the host wrote) back in the buffer.
    if (handoff.done != nullptr) {
      status = CudaStatus(cudaStreamWaitEvent(context->stream, handoff.done, 0),
                          "cudaStreamWaitEvent steps ahead");
    }
    if (status == kLiteRtStatusOk) {
      status = CudaTensorBufferRegistry::Get().UploadHostCopy(resolved.handle,
                                                              context->stream);
    }
  }
  if (status == kLiteRtStatusOk) {
    // What the host wrote to the logits since the device last had them (a
    // constraint's mask, applied through a host lock) reaches the device in
    // stream order before the kernel reads them, as it would before an
    // invocation read them. The upload takes the "host copy is newer" mark
    // with it, which the greedy sampler's fused path reads to decline the
    // argmax an invocation ran before the write: that argmax is forgotten
    // here, so a greedy call on the same logits afterwards reads them too.
    status = CudaTensorBufferRegistry::Get().Upload(resolved.handle,
                                                    context->stream, nullptr);
    if (status == kLiteRtStatusOk && host_newer) {
      FusedGreedyRegistry::Get().ForgetRange(resolved.handle,
                                             resolved.allocation_size);
      GlobalFusedTopKRegistry().ForgetRange(resolved.handle,
                                            resolved.allocation_size);
    }
  }
  // Host buffers the device maps are the kernel's outputs, by their device
  // addresses: the results are where the host reads them once the stream is
  // synchronized, with no copy from the device buffers. A host-to-device
  // crossing and back was what a selection cost a step beside its kernel.
  const bool in_place =
      context->host_ids_device != nullptr && ZeroCopyUploadActive();
  if (status == kLiteRtStatusOk) {
    const cudaError_t launch_status = LaunchTopKCandidateRows(
        resolved.device_logits, resolved.fp16, rows, count, k,
        in_place ? context->host_ids_device : context->device_ids,
        in_place ? context->host_values_device : context->device_values,
        in_place ? context->host_flags_device : context->device_flags,
        context->workspace, context->workspace_bytes, context->tiled,
        context->stream);
    status = CudaStatus(launch_status, "Launch CUDA top-k candidates");
  }
  const size_t slots = rows * static_cast<size_t>(k);
  if (status == kLiteRtStatusOk && !in_place) {
    status =
        CudaStatus(cudaMemcpyAsync(context->host_ids, context->device_ids,
                                   slots * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, context->stream),
                   "cudaMemcpyAsync CUDA top-k candidate ids");
  }
  if (status == kLiteRtStatusOk && !in_place) {
    status =
        CudaStatus(cudaMemcpyAsync(context->host_values, context->device_values,
                                   slots * sizeof(float),
                                   cudaMemcpyDeviceToHost, context->stream),
                   "cudaMemcpyAsync CUDA top-k candidate values");
  }
  if (status == kLiteRtStatusOk && !in_place) {
    status =
        CudaStatus(cudaMemcpyAsync(context->host_flags, context->device_flags,
                                   rows * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, context->stream),
                   "cudaMemcpyAsync CUDA top-k candidate flags");
  }
  if (context->stream != nullptr) {
    // Also complete any earlier work if a later launch or copy fails, so the
    // caller may release the logits or fall back to the host after an error.
    const LiteRtStatus sync_status =
        CudaStatus(cudaStreamSynchronize(context->stream),
                   "cudaStreamSynchronize CUDA top-k candidates");
    if (status == kLiteRtStatusOk) {
      status = sync_status;
    }
  }
  if (status == kLiteRtStatusOk) {
    for (size_t row = 0; row < rows; ++row) {
      if ((context->host_flags[row] &
           kLiteRtNvidiaTopKCandidatesInconsistent) != 0) {
        LITERT_LOG(LITERT_ERROR,
                   "NVIDIA CUDA top-k candidate selection failed for row %zu",
                   row);
        status = kLiteRtStatusErrorRuntimeFailure;
        break;
      }
    }
  }
  if (status == kLiteRtStatusOk) {
    std::copy_n(context->host_ids, slots, ids);
    std::copy_n(context->host_values, slots, values);
    for (size_t row = 0; row < rows; ++row) {
      row_flags[row] =
          (context->host_flags[row] & kLiteRtNvidiaTopKCandidatesNaN)
              ? LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN
              : 0;
    }
    ++context->calls;
    if (in_place) ++context->zero_copy_calls;
    if (litert::nvidia::ShouldRegisterFusedTopK(context->fused, rows, fed,
                                                host_newer)) {
      litert::nvidia::FusedTopKEntry entry;
      entry.context = context;
      entry.rows = rows;
      entry.count = count;
      entry.k = k;
      entry.fp16 = resolved.fp16;
      entry.fresh = false;
      GlobalFusedTopKRegistry().Register(resolved.device_logits, entry);
    }
  }
  if (restore_device) {
    const LiteRtStatus restore_status =
        CudaStatus(cudaSetDevice(previous_device), "restore CUDA device");
    if (restore_status != kLiteRtStatusOk) {
      status = restore_status;
    }
  }
  return status;
}

LiteRtStatus SampleNvidiaGreedy(NvidiaGreedySamplerContext* context,
                                LiteRtTensorBuffer logits, size_t rows,
                                size_t count, int32_t* token_ids,
                                bool legacy_f32_only) {
  if (context == nullptr || logits == nullptr || token_ids == nullptr ||
      rows == 0 || count == 0 ||
      rows > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      count > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      rows > std::numeric_limits<size_t>::max() / count / sizeof(float) ||
      context->runtime_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  ResolvedSamplerLogits resolved;
  LITERT_RETURN_IF_ERROR(ResolveSamplerLogits(context->runtime_context, logits,
                                              rows, count, legacy_f32_only,
                                              &resolved));
  HwMemoryHandle handle = resolved.handle;
  void* device_logits = resolved.device_logits;
  const bool fp16 = resolved.fp16;
  if (context->device >= 0 && context->device != resolved.device) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (FusedSamplingEnabled() &&
      !CudaTensorBufferRegistry::Get().AnyHostNewer(handle) &&
      FusedGreedyRegistry::Get().TakeFresh(device_logits, context, rows, count,
                                           fp16)) {
    // The invocation that wrote these logits ran the argmax and the copy on
    // its stream and synchronized; the result is in host memory already.
    std::copy_n(context->host_result, rows, token_ids);
    ++context->calls;
    ++context->fused_calls;
    if (context->fused_by_kernel) ++context->zero_copy_calls;
    DraftFeedRegistry::Get().Taken(device_logits, context);
    return kLiteRtStatusOk;
  }
  StepHandoff handoff;
  const bool fed = StepHandoffRegistry::Get().Find(device_logits, &handoff);
  if (fed && rows == 1 &&
      !CudaTensorBufferRegistry::Get().AnyHostNewer(handle) && handoff.k == 1) {
    // The decode step that feeds itself, or the drafter's step ahead,
    // argmaxed the step's logits already.
    token_ids[0] = handoff.ids[0];
    ++context->calls;
    ++context->fused_calls;
    DraftFeedRegistry::Get().Taken(device_logits, context);
    return kLiteRtStatusOk;
  }

  int previous_device = -1;
  LITERT_RETURN_IF_ERROR(
      CudaStatus(cudaGetDevice(&previous_device), "cudaGetDevice sampler"));
  const bool restore_device = previous_device != resolved.device;
  if (restore_device) {
    LITERT_RETURN_IF_ERROR(
        CudaStatus(cudaSetDevice(resolved.device), "cudaSetDevice sampler"));
  }
  LiteRtStatus status =
      EnsureNvidiaGreedySamplerResources(context, resolved.device, count, rows);
  const bool host_newer = CudaTensorBufferRegistry::Get().AnyHostNewer(handle);
  if (status == kLiteRtStatusOk && fed) {
    // The steps ahead overwrite the logits buffer on their own stream: the
    // reader waits for the newest, then puts the host's copy of the step's
    // logits (prefetched, with what the host wrote) back in the buffer.
    if (handoff.done != nullptr) {
      status = CudaStatus(cudaStreamWaitEvent(context->stream, handoff.done, 0),
                          "cudaStreamWaitEvent steps ahead");
    }
    if (status == kLiteRtStatusOk) {
      status = CudaTensorBufferRegistry::Get().UploadHostCopy(handle,
                                                              context->stream);
    }
  }
  if (status == kLiteRtStatusOk) {
    // What the host wrote to the logits since the device last had them (a
    // constraint's mask, applied through a host lock) reaches the device in
    // stream order before the kernel reads them, as it would before an
    // invocation read them.
    status = CudaTensorBufferRegistry::Get().Upload(handle, context->stream,
                                                    nullptr);
    if (status == kLiteRtStatusOk && host_newer) {
      // Upload cleared host_dirty, which the fused top-k path checks to decline
      // pre-write candidates: forget any fused top-k entry for this buffer.
      GlobalFusedTopKRegistry().ForgetRange(handle, resolved.allocation_size);
    }
  }
  if (status == kLiteRtStatusOk) {
    // Every row in one launch pair; only the small ID array is copied back.
    const cudaError_t launch_status =
        fp16 ? LiteRtNvidiaLaunchF16ArgMaxRows(
                   static_cast<const uint16_t*>(device_logits), rows, count,
                   context->workspace, context->workspace_bytes,
                   context->device_result, context->stream)
             : LiteRtNvidiaLaunchF32ArgMaxRows(
                   static_cast<const float*>(device_logits), rows, count,
                   context->workspace, context->workspace_bytes,
                   context->device_result, context->stream);
    status = CudaStatus(launch_status, "Launch CUDA greedy sampler argmax");
  }
  bool by_kernel = false;
  if (status == kLiteRtStatusOk) {
    status = CudaStatus(
        EnqueueGreedyResult(context->host_result, context->host_result_device,
                            context->device_result, rows, context->stream,
                            &by_kernel),
        "cudaMemcpyAsync CUDA greedy sampler result");
  }
  if (context->stream != nullptr) {
    // Also complete any earlier rows if a later launch/copy fails, so callers
    // may safely release the logits or fall back to CPU after an error.
    const LiteRtStatus sync_status =
        CudaStatus(cudaStreamSynchronize(context->stream),
                   "cudaStreamSynchronize CUDA greedy sampler");
    if (status == kLiteRtStatusOk) {
      status = sync_status;
    }
  }
  if (status == kLiteRtStatusOk) {
    std::copy_n(context->host_result, rows, token_ids);
    ++context->calls;
    if (by_kernel) ++context->zero_copy_calls;
    if (FusedSamplingEnabled()) {
      // From now on the invocation that writes these logits runs the argmax.
      FusedGreedyRegistry::Get().Register(
          device_logits, FusedGreedyEntry{context, rows, count, fp16, false});
    }
  }
  if (restore_device) {
    const LiteRtStatus restore_status =
        CudaStatus(cudaSetDevice(previous_device), "restore CUDA device");
    if (restore_status != kLiteRtStatusOk) {
      status = restore_status;
    }
  }
  return status;
}

// The LiteRT runtime binds partition boundary tensors to the first supported
// buffer type, but its planner does not yet force host buffers for boundary
// tensors that CPU kernels also consume; a CUDA-first preference then leaves
// those CPU consumers with unmapped data (b/observed as XNNPack "null data
// pointer" / cast-kernel crashes on Gemma4). Preferring host IO trades extra
// boundary copies for correctness until the planner accounts for mixed
// consumers.
bool PreferHostBoundaryIo() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_PREFER_HOST_IO");
  if (value != nullptr && value[0] != '\0') {
    return std::strcmp(value, "0") != 0;
  }
  return false;
}

std::string RuntimeCacheDir() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR");
  if (value == nullptr || value[0] == '\0') {
    value = std::getenv("LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR");
  }
  return value == nullptr ? std::string() : std::string(value);
}

bool IsCacheFileChar(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
}

std::string SanitizeCacheComponent(std::string component) {
  if (component.empty()) {
    return "anonymous";
  }
  for (char& c : component) {
    if (!IsCacheFileChar(c)) {
      c = '_';
    }
  }
  return component;
}

uint64_t Fnv1a64(const uint8_t* data, size_t size) {
  uint64_t hash = 1469598103934665603ull;
  for (size_t i = 0; i < size; ++i) {
    hash ^= static_cast<uint64_t>(data[i]);
    hash *= 1099511628211ull;
  }
  return hash;
}

std::string Hex64(uint64_t value) {
  char buffer[17];
  std::snprintf(buffer, sizeof(buffer), "%016llx",
                static_cast<unsigned long long>(value));
  return buffer;
}

std::string JoinPath(const std::string& dir, const std::string& file) {
  if (dir.empty() || dir.back() == '/') {
    return dir + file;
  }
  return dir + "/" + file;
}

bool ReadBinaryFile(const std::string& path, std::vector<uint8_t>* bytes) {
  bytes->clear();
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return false;
  }
  if (std::fseek(file, 0, SEEK_END) != 0) {
    std::fclose(file);
    return false;
  }
  const long size = std::ftell(file);
  if (size < 0 || std::fseek(file, 0, SEEK_SET) != 0) {
    std::fclose(file);
    return false;
  }
  bytes->resize(static_cast<size_t>(size));
  if (!bytes->empty() &&
      std::fread(bytes->data(), 1, bytes->size(), file) != bytes->size()) {
    std::fclose(file);
    bytes->clear();
    return false;
  }
  std::fclose(file);
  return true;
}

bool WriteBinaryFile(const std::string& path, const void* data, size_t size) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const bool ok = size == 0 ||
                  std::fwrite(data, 1, size, file) == static_cast<size_t>(size);
  const int close_status = std::fclose(file);
  return ok && close_status == 0;
}

// `half_storage`: the engine keeps this float32 tensor as FP16 (a KV cache,
// Fp16CacheStorageEnabled in the compiler), so the buffer it needs is half
// the tensor's size. LiteRT's buffer keeps the tensor's type; the dispatch
// binds and clears the bytes the engine uses.
Expected<LiteRtTensorBufferRequirements> TensorBufferRequirements(
    const LiteRtRuntimeContext* runtime_context,
    const LiteRtRankedTensorType& tensor_type, bool prefer_cuda,
    bool transposed_value_cache = false, bool half_storage = false) {
  litert::RankedTensorType ranked_type(tensor_type);
  uint32_t strides[4];
  if (transposed_value_cache && !litert::nvidia::GetTransposedValueCacheStrides(
                                    tensor_type.layout, strides)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid sequence-major NVIDIA value-cache shape");
  }
  if (ranked_type.Layout().HasStrides() &&
      !litert::nvidia::TensorBufferLayoutMatches(tensor_type.layout,
                                                 transposed_value_cache)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Tensor strides do not match the NVIDIA engine layout");
  }
  LITERT_ASSIGN_OR_RETURN(size_t size, ranked_type.Bytes());
  if (PreferHostBoundaryIo()) {
    prefer_cuda = false;
  }
  // Only a CUDA buffer is allocated at the engine's size: LiteRT reads,
  // writes and clears a host memory buffer at the tensor's packed size.
  if (half_storage && prefer_cuda) {
    size /= 2;
  }
  const LiteRtTensorBufferType cuda_buffer_types[] = {
      kNvidiaCudaTensorBufferType, kLiteRtTensorBufferTypeHostMemory};
  const LiteRtTensorBufferType host_buffer_types[] = {
      kLiteRtTensorBufferTypeHostMemory};
  const LiteRtTensorBufferType* buffer_types =
      prefer_cuda ? cuda_buffer_types : host_buffer_types;
  const int num_buffer_types = prefer_cuda ? 2 : 1;
  if (DispatchProfilingEnabled()) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch requirements prefer_cuda=%d first_type=%d "
               "num_types=%d element_type=%d rank=%d size=%zu",
               prefer_cuda, static_cast<int>(buffer_types[0]), num_buffer_types,
               tensor_type.element_type, tensor_type.layout.rank, size);
  }
  LiteRtTensorBufferRequirements requirements = nullptr;
  LITERT_RETURN_IF_ERROR(runtime_context->create_tensor_buffer_requirements(
      num_buffer_types, buffer_types, size, transposed_value_cache ? 4 : 0,
      transposed_value_cache ? strides : nullptr, &requirements));
  return requirements;
}

std::string DescribeTensorType(const LiteRtRankedTensorType& tensor_type) {
  std::string description =
      "element_type=" + std::to_string(tensor_type.element_type) + " dims=[";
  for (int i = 0; i < tensor_type.layout.rank; ++i) {
    if (i > 0) {
      description += ",";
    }
    description += std::to_string(tensor_type.layout.dimensions[i]);
  }
  description += "]";
  return description;
}

struct LockedHostBuffer {
  LiteRtTensorBuffer buffer = nullptr;
  void* host = nullptr;
  bool locked = false;
};

class ScopedHostBufferLocks {
 public:
  explicit ScopedHostBufferLocks(const LiteRtRuntimeContext* runtime_context)
      : runtime_context_(runtime_context) {}

  ~ScopedHostBufferLocks() {
    for (auto& host : locked_) {
      if (host.locked) {
        const LiteRtStatus status =
            runtime_context_->unlock_tensor_buffer(host.buffer);
        if (status != kLiteRtStatusOk) {
          LITERT_LOG(LITERT_WARNING,
                     "Failed to unlock LiteRT tensor buffer after TensorRT "
                     "dispatch error: %d",
                     status);
        }
      }
    }
  }

  void Add(LockedHostBuffer host) { locked_.push_back(host); }

  Expected<void> UnlockAll() {
    for (auto& host : locked_) {
      if (host.locked) {
        LITERT_RETURN_IF_ERROR(
            runtime_context_->unlock_tensor_buffer(host.buffer));
        host.locked = false;
      }
    }
    return {};
  }

 private:
  const LiteRtRuntimeContext* runtime_context_;
  std::vector<LockedHostBuffer> locked_;
};

// Opt-in AOT residency is scoped to one dispatch device context. Keep this
// small coordination object alive independently of that context so invocation
// destruction never has to dereference an externally owned device context.
struct AotEngineResidency {
  std::mutex mutex;
  LiteRtDispatchInvocationContext active = nullptr;
  // The opt-in mode keeps one engine of the device context resident: a
  // reload evicts the active engine. The variants of a plan (PlanVariantKey)
  // evict only when one is created; a variant reloaded later stays resident.
  bool evicts_on_reload = true;
};

bool LazyAotEnginesEnabled() {
  const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES");
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// Plans that hold all their weights (no weight store) and are refitted with
// the same constants are one partition compiled for several input sizes: the
// Gemma 4 vision encoder's signatures vision_70 ... vision_1120, of which
// LiteRT-LM runs one per image, each plan with its own copy of the encoder's
// 545 MB of weights. Returns the key of such a plan's variants: its IO counts
// and its refit constants (names, types, counts and sizes, and the first and
// last bytes of each, which tell different constants apart).
std::optional<uint64_t> PlanVariantKey(
    const litert::nvidia::TensorRtBytecode& bytecode) {
  if (bytecode.weight_store.has_value() || bytecode.trtllm_head.has_value() ||
      bytecode.step_feed.has_value() || bytecode.refit_weights.empty()) {
    return std::nullopt;
  }
  uint64_t key = 14695981039346656037ull;  // FNV-1a
  const auto mix = [&key](const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
      key = (key ^ bytes[i]) * 1099511628211ull;
    }
  };
  const uint64_t io[2] = {bytecode.input_names.size(),
                          bytecode.output_names.size()};
  mix(io, sizeof(io));
  constexpr size_t kSampleBytes = 2048;
  for (const auto& weight : bytecode.refit_weights) {
    mix(weight.name.data(), weight.name.size());
    const uint64_t shape[3] = {static_cast<uint64_t>(weight.data_type),
                               weight.count, weight.size};
    mix(shape, sizeof(shape));
    if (weight.data == nullptr) {
      continue;
    }
    const size_t head = std::min(weight.size, kSampleBytes);
    mix(weight.data, head);
    if (weight.size > head) {
      const size_t tail = std::min(weight.size - head, kSampleBytes);
      mix(weight.data + weight.size - tail, tail);
    }
  }
  return key;
}

}  // namespace

// The bytes of an engine tensor's element, 0 for a type without a whole
// byte per element.
size_t BytesOfDataType(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
      return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kFP8:
      return 1;
    case nvinfer1::DataType::kINT64:
      return 8;
    default:
      return 0;
  }
}

// Static byte size of an engine tensor, or 0 for dynamic/sub-byte/empty names.
size_t EngineTensorStaticBytes(const nvinfer1::ICudaEngine& engine,
                               const std::string& name) {
  if (name.empty()) {
    return 0;
  }
  const nvinfer1::Dims dims = engine.getTensorShape(name.c_str());
  return litert::nvidia::EngineTensorMinBytes(
      dims.d, dims.nbDims,
      BytesOfDataType(engine.getTensorDataType(name.c_str())));
}

struct ScopedCudaStream {
  cudaStream_t stream = nullptr;
  explicit ScopedCudaStream(cudaStream_t s) : stream(s) {}
  ~ScopedCudaStream() {
    if (stream != nullptr) {
      static_cast<void>(cudaStreamDestroy(stream));
    }
  }
  ScopedCudaStream(const ScopedCudaStream&) = delete;
  ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

// Coordinates Tier 0 budgets across concurrent device contexts in the same
// process (e.g. target + drafter): proportional share of `free - reserve` in
// auto mode, and one shared process-wide total in fixed device_cache_bytes
// mode (arch §4.9, H5).
class LutCacheProcessBudgetRegistry {
 public:
  static LutCacheProcessBudgetRegistry& Get() {
    static auto* instance = new LutCacheProcessBudgetRegistry();
    return *instance;
  }

  void Update(const void* owner, uint64_t bank_bytes, uint64_t minimum_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_.Update(owner, bank_bytes, minimum_bytes);
  }

  void MarkAllocated(const void* owner, uint64_t allocated_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_.MarkAllocated(owner, allocated_bytes);
  }

  void Unregister(const void* owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_.Unregister(owner);
  }

  Expected<uint64_t> ComputeSessionShare(const void* owner,
                                         uint64_t available_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    return budget_.ComputeAutoShare(owner, available_bytes);
  }

  Expected<uint64_t> ComputeFixedSessionShare(const void* owner,
                                              uint64_t fixed_budget_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    return budget_.ComputeFixedShare(owner, fixed_budget_bytes);
  }

 private:
  std::mutex mutex_;
  litert::nvidia::moe_stream_budget::ProcessBudget budget_;
};

// Process-wide ledger of unallocated activation arenas across all device
// contexts and the shared process arena, queried before MoE load and first-run
// promotion.
litert::nvidia::PendingArenaLedger& PendingArenaProcessLedger() {
  static auto* ledger = new litert::nvidia::PendingArenaLedger();
  return *ledger;
}

struct LiteRtDispatchMetricsT {
  std::vector<LiteRtMetric> entries;
};

class LiteRtDispatchDeviceContextT {
 public:
  explicit LiteRtDispatchDeviceContextT(
      const LiteRtRuntimeContext* runtime_context,
      litert::nvidia::MoeStreamParsedConfig moe_stream_config = {})
      : serial_(NextDeviceContextSerial()),
        runtime_context_(runtime_context),
        aot_residency_(LazyAotEnginesEnabled()
                           ? std::make_shared<AotEngineResidency>()
                           : nullptr),
        moe_stream_config_(std::move(moe_stream_config)),
        moe_stream_binder_(std::make_unique<DispatchMoeStreamBinder>(this)),
        moe_creator_(litert::nvidia::NewMoePluginCreator(
            /*loading_enabled=*/true, moe_stream_binder_.get())),
        windowed_router_creator_(litert::nvidia::NewWindowedRouterSelectCreator(
            moe_stream_binder_.get())),
        windowed_moe_creator_(
            litert::nvidia::NewWindowedMoeCreator(moe_stream_binder_.get())),
        lut_moe_prefetch_creator_(
            litert::nvidia::NewLutMoePrefetchCreator(moe_stream_binder_.get())),
        lut_moe_stream_creator_(
            litert::nvidia::NewLutMoeStreamCreator(moe_stream_binder_.get())) {
    FilterMismatchedSidecarLutSources();
  }

  uint64_t serial() const { return serial_; }

  ~LiteRtDispatchDeviceContextT() {
    StopMoeStreamSession();
    LutCacheProcessBudgetRegistry::Get().Unregister(this);
    PendingArenaProcessLedger().Erase(this);
    {
      std::lock_guard<std::mutex> lock(lut_cache_mutex_);
      lut_classes_.clear();
      lut_layers_by_id_.clear();
    }
    StepAheadRegistry::Get().Clear(step_ahead_owner_);
    for (auto& [handle, record] : records_) {
      if (record.owns_device_ptr && record.device_ptr != nullptr) {
        cudaFree(record.device_ptr);
      }
    }
    if (arena_ptr_ != nullptr) {
      cudaFree(arena_ptr_);
    }
  }

  void StopMoeStreamSession() {
    std::shared_ptr<litert::nvidia::MoeStreamSession> session;
    {
      std::lock_guard<std::mutex> lock(moe_stream_mutex_);
      moe_stream_stopped_.store(true, std::memory_order_release);
      session = std::move(moe_stream_session_);
      has_moe_stream_session_.store(false, std::memory_order_release);
    }
    if (session != nullptr) {
      if (moe_stream_config_.log_metrics) {
        // Before Stop(), which releases the groups the line reads.
        LITERT_LOG(LITERT_WARNING, "NVIDIA MoE stream metrics: %s",
                   session->DebugMetricsLine().c_str());
      }
      session->Stop();
    }
  }

  std::shared_ptr<litert::nvidia::MoeStreamSession> moe_stream_session() const {
    if (!has_moe_stream_session_.load(std::memory_order_acquire)) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(moe_stream_mutex_);
    return moe_stream_session_;
  }

  bool IsSidecarGroup(const std::string& group_name) const {
    for (const auto& bank : moe_stream_config_.option_banks) {
      if (bank.group_name == group_name) return true;
    }
    return false;
  }

  // Drops any sidecar LUT bank source whose on-disk header belongs to a
  // different model geometry (for example a group-name-only sidecar override
  // cloned from the base model onto a drafter).
  void FilterMismatchedSidecarLutSources() {
    if (moe_stream_config_.option_banks.empty() ||
        moe_stream_config_.sources.empty()) {
      return;
    }
    auto factory = MakeCacheSourceFactory(/*use_io_uring=*/false);
    std::vector<uint32_t> drop_ids;
    for (const auto& [id, src] : moe_stream_config_.sources) {
      if (src.packing != weight_loader::streaming::kLutMoeRecordsPackingV1 ||
          !IsSidecarGroup(src.group_name)) {
        continue;
      }
      auto probed = litert::nvidia::ProbeSidecarCacheBank(
          {id, src.length}, factory, litert::nvidia::LutBankLayerExpectation{},
          src.group_name.c_str());
      if (probed && !probed->has_value()) {
        LITERT_LOG(LITERT_WARNING,
                   "Ignoring mismatched sidecar LUT bank for group '%s' "
                   "(external_buffer_id=%u)",
                   src.group_name.c_str(), id);
        drop_ids.push_back(id);
      }
    }
    for (uint32_t id : drop_ids) {
      moe_stream_config_.sources.erase(id);
    }
  }

  litert::nvidia::MoeStreamSession::CacheSourceFactory MakeCacheSourceFactory(
      bool use_io_uring) const {
    return [this, use_io_uring](
               uint32_t external_buffer_id,
               const weight_loader::streaming::RecordGeometry& geometry,
               uint64_t bank_length,
               weight_loader::streaming::IoExecutor* executor,
               weight_loader::streaming::DirectIoMode direct_io)
        -> Expected<
            std::unique_ptr<weight_loader::streaming::ExpertRecordSource>> {
      auto it = moe_stream_config_.sources.find(external_buffer_id);
      if (it == moe_stream_config_.sources.end()) {
        return Error(kLiteRtStatusErrorNotFound,
                     "Streamed LUT bank external_buffer_id=" +
                         std::to_string(external_buffer_id) +
                         " not found in LiteRtWeightStreamSources");
      }
      const litert::nvidia::MoeStreamBankSource& src = it->second;
      if (src.packing != weight_loader::streaming::kLutMoeRecordsPackingV1) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Streamed LUT bank packing '" + src.packing + "' is not " +
                         weight_loader::streaming::kLutMoeRecordsPackingV1 +
                         " for external_buffer_id=" +
                         std::to_string(external_buffer_id));
      }
      if (bank_length != 0 && src.length != bank_length) {
        return Error(kLiteRtStatusErrorFileIO,
                     "Streamed LUT bank length mismatch for "
                     "external_buffer_id=" +
                         std::to_string(external_buffer_id) + " (group=" +
                         src.group_name + "): source has " +
                         std::to_string(src.length) + " bytes, expected " +
                         std::to_string(bank_length));
      }
      weight_loader::streaming::FileSourceOptions file_opts;
      file_opts.direct_io = direct_io;
      file_opts.executor = executor;
      file_opts.validate_scales = false;
      return litert::nvidia::OpenCacheRecordSource(
          src.AsWeightFileRange(), geometry, file_opts, use_io_uring, nullptr);
    };
  }

  Expected<std::shared_ptr<litert::nvidia::MoeStreamSession>>
  EnsureMoeStreamSession() {
    std::lock_guard<std::mutex> lock(moe_stream_mutex_);
    if (moe_stream_session_ != nullptr) {
      return moe_stream_session_;
    }
    if (moe_stream_stopped_.load(std::memory_order_acquire)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "MoeStreamSession is already stopped");
    }
    litert::nvidia::MoeStreamSessionConfig session_cfg =
        moe_stream_config_.session_config;
    const bool use_io_uring = litert::nvidia::ResolveMoeStreamUseIoUring(
        session_cfg.debug.use_io_uring);
    session_cfg.debug.use_io_uring = use_io_uring;
    const uint32_t uring_depth = std::clamp<uint32_t>(
        static_cast<uint32_t>(
            std::max<int32_t>(0, session_cfg.host_victim_slots)) +
            64u,
        128u, 512u);
    auto source_factory =
        [this, use_io_uring, uring_depth](
            uint32_t external_buffer_id,
            const weight_loader::streaming::ExpertRecordLayout& layout,
            uint64_t bank_length,
            weight_loader::streaming::IoExecutor* executor)
        -> Expected<
            std::unique_ptr<weight_loader::streaming::ExpertRecordSource>> {
      auto it = moe_stream_config_.sources.find(external_buffer_id);
      if (it == moe_stream_config_.sources.end()) {
        return Error(kLiteRtStatusErrorNotFound,
                     "Streamed external_buffer_id=" +
                         std::to_string(external_buffer_id) +
                         " not found in LiteRtWeightStreamSources");
      }
      const litert::nvidia::MoeStreamBankSource& src = it->second;
      const bool is_pool =
          src.packing == weight_loader::streaming::kMoeExpertRecordsPackingV1;
      if (is_pool) {
        if (layout.resident_scales()) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       "Streamed pool packing disagrees with v2 layout for "
                       "external_buffer_id=" +
                           std::to_string(external_buffer_id));
        }
      } else if (weight_loader::streaming::ExpertRecordFormatOfPacking(
                     src.packing.c_str()) != layout.record_format) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Streamed bank packing '" + src.packing +
                         "' disagrees with layout record_format=" +
                         std::to_string(layout.record_format) +
                         " for external_buffer_id=" +
                         std::to_string(external_buffer_id));
      }
      if (bank_length != 0 && src.length != bank_length) {
        return Error(kLiteRtStatusErrorFileIO,
                     "Streamed bank length mismatch for external_buffer_id=" +
                         std::to_string(external_buffer_id) + " (group=" +
                         src.group_name + "): source has " +
                         std::to_string(src.length) +
                         " bytes, plugin expects " +
                         std::to_string(bank_length));
      }
      weight_loader::streaming::FileSourceOptions file_opts;
      file_opts.direct_io = moe_stream_config_.direct_io;
      file_opts.executor = executor;
      file_opts.validate_scales =
          litert::nvidia::MoeStreamValidatesScales(moe_stream_config_, src);
      if (is_pool) {
        return weight_loader::streaming::OpenFileExpertRecordSource(
            src.AsWeightFileRange(), layout, file_opts);
      }
      std::string fallback_reason;
      auto source_or = litert::nvidia::OpenWindowedExpertRecordSource(
          src.AsWeightFileRange(), layout, file_opts, use_io_uring, uring_depth,
          /*used_io_uring=*/nullptr, &fallback_reason);
      if (!fallback_reason.empty() &&
          !logged_io_uring_fallback_.exchange(true,
                                              std::memory_order_acq_rel)) {
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA MoE stream: io_uring unavailable (%s); using "
                   "thread-pool file reader",
                   fallback_reason.c_str());
      }
      return source_or;
    };
    auto backend = litert::nvidia::CreateCudaMoeStreamDeviceBackend();
    if (backend == nullptr) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "CUDA MoeStreamDeviceBackend is unavailable");
    }
    int32_t num_pool_sources = 0;
    for (const auto& [id, src] : moe_stream_config_.sources) {
      if (src.packing == weight_loader::streaming::kMoeExpertRecordsPackingV1) {
        ++num_pool_sources;
      }
    }
    session_cfg.expected_pool_groups = std::max<int32_t>(1, num_pool_sources);
    LITERT_ASSIGN_OR_RETURN(
        auto session,
        litert::nvidia::MoeStreamSession::Create(
            session_cfg, std::move(source_factory), std::move(backend),
            MakeCacheSourceFactory(use_io_uring)));
    moe_stream_session_ = session;
    has_moe_stream_session_.store(true, std::memory_order_release);
    return session;
  }

  void RegisterRuntimePlugins(nvinfer1::IRuntime* runtime) {
    if (runtime == nullptr) return;
    nvinfer1::IPluginRegistry& reg = runtime->getPluginRegistry();
    if (moe_creator_ != nullptr) {
      reg.registerCreator(*moe_creator_, "");
    }
    if (windowed_router_creator_ != nullptr) {
      reg.registerCreator(*windowed_router_creator_, "");
    }
    if (windowed_moe_creator_ != nullptr) {
      reg.registerCreator(*windowed_moe_creator_, "");
    }
    if (lut_moe_prefetch_creator_ != nullptr) {
      reg.registerCreator(*lut_moe_prefetch_creator_, "");
    }
    if (lut_moe_stream_creator_ != nullptr) {
      reg.registerCreator(*lut_moe_stream_creator_, "");
    }
  }

  void ClearLastMoeStreamBindError() {
    if (moe_stream_binder_ != nullptr) {
      moe_stream_binder_->ClearLastError();
    }
  }

  Expected<void> TakeLastMoeStreamBindError() {
    if (moe_stream_binder_ != nullptr) {
      return moe_stream_binder_->TakeLastError();
    }
    return {};
  }

  Expected<void> ApplyMoeStreamDynamicOptions(
      const litert::nvidia::MoeStreamDynamicOptions& dyn) {
    if (dyn.has_ignored_static_fields &&
        !logged_ignored_static_stream_options_.exchange(
            true, std::memory_order_acq_rel)) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch: static weight streaming options passed in "
                 "run options are ignored; only watchdog_timeout_ms and "
                 "heartbeat_period_us can change dynamically");
    }
    if (!dyn.has_watchdog_timeout_ms && !dyn.has_heartbeat_period_us) {
      return {};
    }
    std::shared_ptr<litert::nvidia::MoeStreamSession> session;
    int32_t watchdog_ms = 0;
    int32_t heartbeat_us = 0;
    {
      std::lock_guard<std::mutex> lock(moe_stream_mutex_);
      if (dyn.has_watchdog_timeout_ms) {
        moe_stream_config_.session_config.watchdog_timeout_ms =
            dyn.watchdog_timeout_ms;
      }
      if (dyn.has_heartbeat_period_us) {
        moe_stream_config_.session_config.heartbeat_period_us =
            dyn.heartbeat_period_us;
      }
      watchdog_ms = moe_stream_config_.session_config.watchdog_timeout_ms;
      heartbeat_us = moe_stream_config_.session_config.heartbeat_period_us;
      session = moe_stream_session_;
    }
    if (session != nullptr) {
      LITERT_RETURN_IF_ERROR(
          session->UpdateDynamicConfig(watchdog_ms, heartbeat_us));
    }
    return {};
  }

  void StartMoeStreamMetrics(const void* invocation_key, int detail_level) {
    static_cast<void>(detail_level);
    auto session = moe_stream_session();
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    const bool new_window =
        !metrics_window_.active || metrics_window_.reported ||
        metrics_window_.started_invocations.count(invocation_key) != 0;
    if (new_window) {
      metrics_window_.started_invocations.clear();
      metrics_window_.start_snapshot =
          session != nullptr ? session->SnapshotMetrics()
                             : litert::nvidia::MoeStreamMetricsSnapshot{};
      metrics_window_.active = true;
      metrics_window_.reported = false;
    }
    metrics_window_.started_invocations.insert(invocation_key);
  }

  std::unique_ptr<LiteRtDispatchMetricsT> StopMoeStreamMetrics(
      const void* invocation_key) {
    auto out = std::make_unique<LiteRtDispatchMetricsT>();
    auto session = moe_stream_session();
    litert::nvidia::MoeStreamMetricsSnapshot start{};
    bool should_report = false;
    {
      std::lock_guard<std::mutex> lock(metrics_mutex_);
      if (metrics_window_.active && !metrics_window_.reported &&
          metrics_window_.started_invocations.count(invocation_key) != 0) {
        start = metrics_window_.start_snapshot;
        metrics_window_.reported = true;
        metrics_window_.active = false;
        metrics_window_.started_invocations.clear();
        should_report = true;
      }
    }
    if (!should_report || session == nullptr) {
      return out;
    }
    const litert::nvidia::MoeStreamMetricsSnapshot stop =
        session->SnapshotMetrics();
    auto append = [&](const char* name, int64_t val) {
      LiteRtAny any{};
      any.type = kLiteRtAnyTypeInt;
      any.int_value = val;
      out->entries.push_back(LiteRtMetric{name, any});
    };
    using namespace ::weight_loader::streaming;
    append(kMetricPrefetches, stop.prefetches - start.prefetches);
    append(kMetricCacheHits, stop.cache_hits - start.cache_hits);
    append(kMetricCacheMisses, stop.cache_misses - start.cache_misses);
    append(kMetricReselectHits, stop.reselect_hits - start.reselect_hits);
    append(kMetricReads, stop.reads - start.reads);
    append(kMetricBytesRead, stop.bytes_read - start.bytes_read);
    append(kMetricIoWaitUs, stop.io_wait_us - start.io_wait_us);
    append(kMetricStalls, stop.stalls - start.stalls);
    append(kMetricStallUs, stop.stall_us - start.stall_us);
    append(kMetricDoorbells, stop.doorbells - start.doorbells);
    append(kMetricBypassedDoorbells,
           stop.bypassed_doorbells - start.bypassed_doorbells);
    append(kMetricHostReads, stop.host_reads - start.host_reads);
    append(kMetricH2dCopies, stop.h2d_copies - start.h2d_copies);
    append(kMetricVictimVramHits,
           stop.victim_vram_hits - start.victim_vram_hits);
    append(kMetricVictimHostHits,
           stop.victim_host_hits - start.victim_host_hits);
    append(kMetricErrors, stop.errors - start.errors);
    append(kMetricDirectIo, stop.direct_io);
    append(kMetricDeviceBytes, stop.device_bytes);
    append(kMetricPinnedHostBytes, stop.pinned_host_bytes);
    if (session->has_cache_groups()) {
      append(kMetricInlineFills, stop.inline_fills - start.inline_fills);
      append(kMetricEvictions, stop.evictions - start.evictions);
      append(kMetricBankFills, stop.bank_fills - start.bank_fills);
      append(kMetricBorrowedDeviceBytes, stop.borrowed_device_bytes);
    }
    return out;
  }

  Expected<LiteRtTensorBufferHandle> RegisterTensorBuffer(
      LiteRtTensorBuffer tensor_buffer) {
    if (tensor_buffer == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument, "Null tensor buffer");
    }
    LiteRtTensorBufferType buffer_type = kLiteRtTensorBufferTypeUnknown;
    LITERT_RETURN_IF_ERROR(
        runtime_context_->get_tensor_buffer_type(tensor_buffer, &buffer_type));
    if (DispatchProfilingEnabled()) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch registering tensor buffer type=%d",
                 static_cast<int>(buffer_type));
    }
    if (buffer_type != kLiteRtTensorBufferTypeHostMemory &&
        buffer_type != kNvidiaCudaTensorBufferType) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "NVIDIA dispatch currently supports host memory and "
                   "user-custom CUDA buffers only");
    }

    LITERT_ASSIGN_OR_RETURN(
        size_t packed_size,
        TensorBufferPackedSize(runtime_context_, tensor_buffer));
    // A float32 cache the engine stores as FP16 has a buffer of half the
    // tensor's packed size (TensorBufferRequirements half_storage): the
    // engine's bytes are the buffer's.
    size_t allocation_size = 0;
    LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_size(
        tensor_buffer, &allocation_size));
    Record record;
    record.tensor_buffer = tensor_buffer;
    record.size = std::min(packed_size, allocation_size);
    LiteRtRankedTensorType tensor_type;
    LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_tensor_type(
        tensor_buffer, &tensor_type));
    // Classify once at registration, not on every token's attachment path.
    record.dense_layout =
        litert::nvidia::TensorBufferLayoutMatches(tensor_type.layout, false);
    record.transposed_value_cache_layout =
        litert::nvidia::TensorBufferLayoutMatches(tensor_type.layout, true);
    if (!record.dense_layout && !record.transposed_value_cache_layout) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "Unsupported NVIDIA tensor-buffer strides");
    }
    record.host_tensor_buffer =
        buffer_type == kLiteRtTensorBufferTypeHostMemory;
    record.owns_device_ptr = false;

    if (buffer_type == kNvidiaCudaTensorBufferType) {
      HwMemoryHandle handle = nullptr;
      LiteRtStatus status =
          runtime_context_->get_tensor_buffer_custom_tensor_buffer_handle(
              tensor_buffer, &handle);
      if (status == kLiteRtStatusOk && handle != nullptr) {
        size_t buffer_size = 0;
        size_t buffer_offset = 0;
        LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_size(
            tensor_buffer, &buffer_size));
        LITERT_RETURN_IF_ERROR(runtime_context_->get_tensor_buffer_offset(
            tensor_buffer, &buffer_offset));
        LITERT_ASSIGN_OR_RETURN(
            record.device_ptr,
            litert::nvidia::ResolveCudaTensorBufferView(
                handle, buffer_size, buffer_offset, record.size));
        record.owns_device_ptr = false;
        record.direct_cuda_buffer = true;
        record.cuda_handle = handle;
      }
    }

    // Host-backed boundary tensors only need a device staging pointer while
    // this TensorRT partition is executing. Allocating those staging buffers
    // for the full tensor-buffer lifetime makes fragmented prefill graphs hold
    // many large temporary tensors at once.
    if (record.device_ptr == nullptr && !record.host_tensor_buffer) {
      void* device_ptr = nullptr;
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMalloc(&device_ptr, std::max<size_t>(packed_size, 1)),
                 "cudaMalloc"));
      record.device_ptr = device_ptr;
      record.owns_device_ptr = true;
    }

    const LiteRtTensorBufferHandle handle = next_handle_++;
    records_[handle] = record;
    return handle;
  }

  Expected<void> UnregisterTensorBuffer(LiteRtTensorBufferHandle handle) {
    auto it = records_.find(handle);
    if (it == records_.end()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown tensor buffer handle");
    }
    if (it->second.owns_device_ptr && it->second.device_ptr != nullptr) {
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaFree(it->second.device_ptr), "cudaFree"));
    }
    records_.erase(it);
    return {};
  }

  struct Record {
    LiteRtTensorBuffer tensor_buffer = nullptr;
    void* device_ptr = nullptr;
    size_t size = 0;
    bool owns_device_ptr = true;
    bool direct_cuda_buffer = false;
    // The device pointer of the CUDA tensor buffer `device_ptr` is a view of.
    void* cuda_handle = nullptr;
    bool host_tensor_buffer = false;
    bool transient_device_ptr = false;
    bool dense_layout = true;
    bool transposed_value_cache_layout = false;
  };

  Expected<void> EnsureDevicePtr(Record* record) {
    if (record == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null tensor buffer record");
    }
    if (record->device_ptr != nullptr) {
      return {};
    }
    void* device_ptr = nullptr;
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMalloc(&device_ptr, std::max<size_t>(record->size, 1)),
               "cudaMalloc CUDA tensor buffer"));
    record->device_ptr = device_ptr;
    record->owns_device_ptr = true;
    record->transient_device_ptr = record->host_tensor_buffer;
    return {};
  }

  // Host-backed boundary tensors up to this size keep their device staging
  // buffer across invocations. Recreating it costs a cudaMalloc plus a
  // device-synchronizing cudaFree per invocation, which for the few small
  // int32 position/flag inputs of a decode step is pure overhead. Larger
  // staging buffers (fragmented prefill boundaries) are still released.
  static constexpr size_t kRetainedTransientDeviceBytes = 1 << 20;

  void ReleaseTransientDevicePtr(Record* record) {
    if (record == nullptr || !record->transient_device_ptr ||
        record->device_ptr == nullptr ||
        record->size <= kRetainedTransientDeviceBytes) {
      return;
    }
    const cudaError_t status = cudaFree(record->device_ptr);
    if (status != cudaSuccess) {
      LITERT_LOG(LITERT_WARNING,
                 "cudaFree transient CUDA tensor buffer failed: %s",
                 cudaGetErrorString(status));
    }
    record->device_ptr = nullptr;
    record->owns_device_ptr = false;
    record->transient_device_ptr = false;
  }

  // Execution contexts of this device context run sequentially, so they share
  // one activation-memory arena sized for the largest engine instead of each
  // holding its own. Contexts re-bind when the arena is reallocated (grown).
  Expected<std::pair<void*, uint64_t>> EnsureSharedActivationArena(
      size_t bytes, cudaStream_t stream) {
    RelaxedCaptureScope relaxed_capture;
    if (bytes > arena_size_) {
      if (arena_ptr_ != nullptr) {
        LITERT_RETURN_IF_ERROR(DetachBorrowedLutCaches(stream));
        // cudaFree synchronizes the device, so no in-flight work can still
        // reference the old arena afterwards.
        LITERT_RETURN_IF_ERROR(
            CudaOk(cudaFree(arena_ptr_), "cudaFree shared arena"));
        arena_ptr_ = nullptr;
        {
          std::lock_guard<std::mutex> lock(lut_cache_mutex_);
          arena_size_ = 0;
          UpdatePendingArenaLedgerLocked();
        }
      }
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMalloc(&arena_ptr_, bytes), "cudaMalloc shared arena"));
      {
        std::lock_guard<std::mutex> lock(lut_cache_mutex_);
        arena_size_ = bytes;
        UpdatePendingArenaLedgerLocked();
      }
      ++arena_version_;
    }
    return std::make_pair(arena_ptr_, arena_version_);
  }

  size_t shared_arena_size() const { return arena_size_; }

  bool HasLutMoeCaches() const {
    return has_lut_moe_caches_.load(std::memory_order_acquire);
  }

  bool HasMoeStreamSources() const {
    return !moe_stream_config_.sources.empty();
  }

  bool LutMoeBorrowEnabled() const {
    return moe_stream_config_.borrow_activation_arena;
  }

  void RegisterInvocationArenaInfo(const void* ctx, int64_t device_memory_bytes,
                                   bool is_small_engine,
                                   bool uses_process_arena,
                                   bool share_process_arena = false) {
    std::lock_guard<std::mutex> lock(lut_cache_mutex_);
    invocation_arena_infos_[ctx] = InvocationArenaInfo{
        device_memory_bytes > 0 ? static_cast<uint64_t>(device_memory_bytes)
                                : 0u,
        is_small_engine, uses_process_arena, share_process_arena};
    UpdatePendingArenaLedgerLocked();
  }

  void UnregisterInvocationArenaInfo(const void* ctx) {
    std::lock_guard<std::mutex> lock(lut_cache_mutex_);
    invocation_arena_infos_.erase(ctx);
    UpdatePendingArenaLedgerLocked();
  }

  // Updates the process-wide pending-arena ledger for this device context.
  // Requires `lut_cache_mutex_`.
  void UpdatePendingArenaLedgerLocked() {
    uint64_t private_want = 0;
    uint64_t shared_want = 0;
    bool has_shared_arena_plan = false;
    for (const auto& [ctx, info] : invocation_arena_infos_) {
      if (info.share_process_arena) {
        has_shared_arena_plan = true;
      }
      if (info.uses_process_arena) {
        shared_want = std::max(shared_want, info.arena_bytes);
      } else {
        private_want = std::max(private_want, info.arena_bytes);
      }
    }
    PendingArenaProcessLedger().UpdateOwner(
        this, private_want, static_cast<uint64_t>(arena_size_), shared_want,
        has_shared_arena_plan);
  }

  void UpdateLutMoeWholeGraphCapture(bool capture) {
    if (!HasLutMoeCaches()) return;
    std::lock_guard<std::mutex> lock(lut_cache_mutex_);
    for (auto& [id, layer] : lut_layers_by_id_) {
      layer->binding.whole_graph_capture = capture;
    }
  }

  void LogLutMoeCacheDiagnostics() {
    std::lock_guard<std::mutex> lock(lut_cache_mutex_);
    for (size_t i = 0; i < lut_classes_.size(); ++i) {
      const auto& cls = lut_classes_[i];
      const auto* mb = cls.handle.host_mailbox();
      LITERT_LOG(LITERT_WARNING,
                 "  LUT class[%zu]: layers=%zu top_k=%d n0=%d nb_max=%d "
                 "borrowed=%d(%d) bank_width=%d stride=%u mb=%p",
                 i, cls.layers.size(), cls.top_k, cls.handle.n0(), cls.nb_max,
                 cls.borrowed_slots, cls.borrowed_active ? 1 : 0,
                 cls.handle.bank_width(), cls.handle.record_stride(),
                 static_cast<const void*>(mb));
      if (mb != nullptr) {
        LITERT_LOG(LITERT_WARNING,
                   "    mailbox: req=%u served=%u count=%u hb=%u "
                   "host_status=0x%x device_status=0x%x timeout=%u stale=%u",
                   mb->request_seq, mb->served_seq, mb->count, mb->heartbeat,
                   mb->host_status, mb->device_status, mb->wait_timeout_ticks,
                   mb->stale_poll_limit);
      }
    }
  }

  Expected<void> DetachBorrowedLutCaches(cudaStream_t stream) {
    if (!HasLutMoeCaches()) return {};
    std::lock_guard<std::mutex> lock(lut_cache_mutex_);
    return DetachBorrowedLutCachesLocked(stream);
  }

  Expected<void> PrepareLutMoeCachesForInvocation(
      cudaStream_t stream, bool is_small_engine, int64_t engine_arena_bytes,
      bool uses_process_arena, bool capture_whole_graph) {
    if (!HasLutMoeCaches()) return {};
    std::lock_guard<std::mutex> lock(lut_cache_mutex_);
    if (!lut_caches_finalized_) {
      LITERT_RETURN_IF_ERROR(FinalizeLutMoeCachesLocked());
    }
    for (auto& [id, layer] : lut_layers_by_id_) {
      layer->binding.whole_graph_capture = capture_whole_graph;
    }
    if (!moe_stream_config_.borrow_activation_arena || uses_process_arena ||
        arena_ptr_ == nullptr) {
      return DetachBorrowedLutCachesLocked(stream);
    }
    uint64_t small_max = 0;
    for (const auto& [ctx, info] : invocation_arena_infos_) {
      if (!info.uses_process_arena && info.is_small_engine) {
        small_max = std::max(small_max, info.arena_bytes);
      }
    }
    if (is_small_engine && engine_arena_bytes > 0) {
      small_max =
          std::max(small_max, static_cast<uint64_t>(engine_arena_bytes));
    }
    const uint64_t arena_bytes = static_cast<uint64_t>(arena_size_);
    const uint64_t engine_bytes =
        engine_arena_bytes > 0 ? static_cast<uint64_t>(engine_arena_bytes) : 0u;
    if (!is_small_engine || arena_bytes <= small_max ||
        engine_bytes > small_max) {
      return DetachBorrowedLutCachesLocked(stream);
    }

    // Carve disjoint 256-byte-aligned borrowed regions at the tail of the
    // shared activation arena, leaving [0, small_max) untouched for small
    // engines (arch §4.9).
    const uint64_t idle = arena_bytes - small_max;
    const uint64_t borrow_cap_bytes = idle - idle / 4 - (idle % 4 != 0);
    uint64_t total_class_bank = 0;
    for (const auto& cls : lut_classes_) {
      if (cls.nb_max > 0) total_class_bank += cls.bank_bytes;
    }
    uint64_t cursor = arena_bytes;
    uint64_t lowest_borrow_offset = arena_bytes;
    std::vector<uint8_t*> desired_ptrs(lut_classes_.size(), nullptr);
    std::vector<int> desired_slots(lut_classes_.size(), 0);
    if (total_class_bank > 0 && borrow_cap_bytes > 0) {
      for (size_t i = 0; i < lut_classes_.size(); ++i) {
        const auto& cls = lut_classes_[i];
        if (cls.nb_max <= 0) continue;
        const uint64_t stride = cls.layout.record_stride;
        uint64_t class_bytes = borrow_cap_bytes;
        if (lut_classes_.size() > 1) {
          class_bytes = static_cast<uint64_t>(
              absl::uint128(borrow_cap_bytes) * cls.bank_bytes /
              total_class_bank);
        }
        int nb = static_cast<int>(
            std::min<uint64_t>(class_bytes / stride, cls.nb_max));
        while (nb > 0) {
          const uint64_t need = static_cast<uint64_t>(nb) * stride;
          if (cursor >= need) {
            const uint64_t start = (cursor - need) & ~uint64_t{255};
            if (start >= small_max) {
              desired_ptrs[i] = static_cast<uint8_t*>(arena_ptr_) + start;
              desired_slots[i] = nb;
              cursor = start;
              lowest_borrow_offset = std::min(lowest_borrow_offset, start);
              break;
            }
          }
          --nb;
        }
      }
    }
    if (engine_bytes > lowest_borrow_offset) {
      return DetachBorrowedLutCachesLocked(stream);
    }

    for (size_t i = 0; i < lut_classes_.size(); ++i) {
      auto& cls = lut_classes_[i];
      const bool want_active = desired_slots[i] > 0;
      if (cls.borrowed_active == want_active &&
          cls.borrowed_ptr == desired_ptrs[i] &&
          cls.borrowed_slots == desired_slots[i]) {
        continue;
      }
      if (cls.borrowed_active) {
        LITERT_RETURN_IF_ERROR(DetachOneClassLocked(cls, stream));
      }
      if (want_active) {
        LITERT_RETURN_IF_ERROR(
            cls.handle.SetBorrowedRegion(desired_ptrs[i], desired_slots[i]));
        LITERT_RETURN_IF_ERROR(CudaOk(
            litert::nvidia::moe_cache::LaunchSetRegions(
                cls.handle.view(), cls.handle.dedicated(), cls.handle.n0(),
                desired_ptrs[i], desired_slots[i], /*borrow=*/true, stream,
                moe_stream_config_.inline_fill_max),
            "moe_cache::LaunchSetRegions borrow on"));
        cls.borrowed_ptr = desired_ptrs[i];
        cls.borrowed_slots = desired_slots[i];
        cls.borrowed_active = true;
      }
    }
    return {};
  }

  Expected<Record*> GetRecord(LiteRtTensorBufferHandle handle) {
    auto it = records_.find(handle);
    if (it == records_.end()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown tensor buffer handle");
    }
    return &it->second;
  }

  const LiteRtRuntimeContext* runtime_context() const {
    return runtime_context_;
  }

  const std::shared_ptr<AotEngineResidency>& aot_residency() const {
    return aot_residency_;
  }

  // The residency of the variants of a plan (PlanVariantKey).
  std::shared_ptr<AotEngineResidency> VariantResidency(uint64_t key) {
    auto& residency = variant_residencies_[key];
    if (!residency) {
      residency = std::make_shared<AotEngineResidency>();
      residency->evicts_on_reload = false;
    }
    return residency;
  }

  // The step a decode context ran ahead of the host (StepFeed): the streams
  // of the other contexts of this device wait for it before they run, so a
  // prefill on another stream never races its cache rows. LiteRT-LM runs its
  // steps from one thread; this is not synchronized.
  // `yield`, when given, is called in WaitStepAhead's place for another
  // context: the owner puts back what its steps ahead overwrote (the ring
  // cache rows) and makes the other context's stream wait for that.
  void SetStepAhead(const void* owner, cudaEvent_t done,
                    std::function<Expected<void>(cudaStream_t)> yield = {}) {
    step_ahead_owner_ = owner;
    step_ahead_done_ = done;
    step_ahead_yield_ = std::move(yield);
    StepAheadRegistry::Get().Set(owner, std::this_thread::get_id());
  }
  // Whether `caller` also made this device's previous invocation: a decode
  // loop invokes its context back to back, while a speculative decoding round
  // invokes the verifier between two plain decode steps. Not synchronized,
  // like the step ahead's owner.
  bool InvokedAgain(const void* caller) {
    const bool again = last_invoker_ == caller;
    last_invoker_ = caller;
    return again;
  }
  void ClearStepAhead(const void* owner) {
    StepAheadRegistry::Get().Clear(owner);
    if (step_ahead_owner_ == owner) {
      step_ahead_owner_ = nullptr;
      step_ahead_done_ = nullptr;
      step_ahead_yield_ = {};
    }
  }
  Expected<void> WaitStepAhead(const void* caller, cudaStream_t stream) {
    if (step_ahead_owner_ == nullptr || step_ahead_owner_ == caller ||
        step_ahead_done_ == nullptr) {
      return {};
    }
    if (step_ahead_yield_) return step_ahead_yield_(stream);
    return CudaOk(cudaStreamWaitEvent(stream, step_ahead_done_, 0),
                  "cudaStreamWaitEvent step ahead");
  }

 private:
  struct InvocationArenaInfo {
    uint64_t arena_bytes = 0;
    bool is_small_engine = false;
    bool uses_process_arena = false;
    bool share_process_arena = false;
  };

  struct BoundLutLayer {
    ~BoundLutLayer() {
      if (plan_ready != nullptr) {
        static_cast<void>(cudaEventDestroy(plan_ready));
      }
      if (fills_done != nullptr) {
        static_cast<void>(cudaEventDestroy(fills_done));
      }
    }

    litert::nvidia::LutMoeCacheSpec spec{};
    weight_loader::streaming::LutMoeRecordLayout layout{};
    uint64_t bank_length = 0;
    size_t class_index = 0;
    int32_t layer_index = 0;
    litert::nvidia::LutMoeCacheBinding binding{};
    litert::nvidia::LutMoeCacheFork fork{};
    std::shared_ptr<ScopedCudaStream> fill_stream;
    cudaEvent_t plan_ready = nullptr;
    cudaEvent_t fills_done = nullptr;
    std::shared_ptr<void> cache_group_owner;
  };

  using LutLayoutKey =
      std::array<uint8_t,
                 weight_loader::streaming::kLutMoeBankHeaderStructBytes>;

  struct LutPoolClass {
    LutLayoutKey layout_key{};
    weight_loader::streaming::LutMoeRecordLayout layout{};
    int top_k = 0;
    uint64_t bank_bytes = 0;
    int nb_max = 0;
    std::vector<std::shared_ptr<BoundLutLayer>> layers;
    std::shared_ptr<ScopedCudaStream> fill_stream;
    litert::nvidia::MoeStreamSession::CacheGroupHandle handle;
    uint8_t* borrowed_ptr = nullptr;
    int borrowed_slots = 0;
    bool borrowed_active = false;
  };

  Expected<void> DetachOneClassLocked(LutPoolClass& cls, cudaStream_t stream) {
    if (!cls.borrowed_active) return {};
    const auto v = cls.handle.view();
    const int n0 = cls.handle.n0();
    LITERT_RETURN_IF_ERROR(CudaOk(
        litert::nvidia::moe_cache::LaunchDetach(
            v, n0, n0 + cls.borrowed_slots, stream),
        "moe_cache::LaunchDetach borrowed"));
    LITERT_RETURN_IF_ERROR(CudaOk(
        litert::nvidia::moe_cache::LaunchSetRegions(
            v, cls.handle.dedicated(), n0, nullptr, 0, /*borrow=*/false, stream,
            moe_stream_config_.inline_fill_max),
        "moe_cache::LaunchSetRegions borrow off"));
    // Transition from borrowed to detached happens only between decode and
    // prefill or on arena growth; syncing guarantees no prior fill targets the
    // old borrowed mirror before clearing it (arch §4.9).
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaStreamSynchronize(stream), "cudaStreamSynchronize detach"));
    LITERT_RETURN_IF_ERROR(cls.handle.SetBorrowedRegion(nullptr, 0));
    cls.borrowed_active = false;
    cls.borrowed_ptr = nullptr;
    cls.borrowed_slots = 0;
    return {};
  }

  Expected<void> DetachBorrowedLutCachesLocked(cudaStream_t stream) {
    for (auto& cls : lut_classes_) {
      if (cls.borrowed_active) {
        LITERT_RETURN_IF_ERROR(DetachOneClassLocked(cls, stream));
      }
    }
    return {};
  }

  Expected<void> FinalizeLutMoeCachesLocked() {
    if (lut_caches_finalized_ || lut_classes_.empty()) return {};
    if (lut_finalize_failed_) {
      return Error(lut_finalize_status_, lut_finalize_error_);
    }
    auto fail = [&](Error err) -> Error {
      lut_finalize_failed_ = true;
      lut_finalize_status_ = err.Status();
      lut_finalize_error_ = err.Message();
      return err;
    };

    auto session_or = EnsureMoeStreamSession();
    if (!session_or) return fail(session_or.Error());
    std::shared_ptr<litert::nvidia::MoeStreamSession> session = *session_or;

    uint64_t total_lut_bank_bytes = 0;
    std::vector<litert::nvidia::moe_stream_budget::Share> class_shares;
    class_shares.reserve(lut_classes_.size());
    for (const auto& cls : lut_classes_) {
      total_lut_bank_bytes += cls.bank_bytes;
      const uint64_t min_bytes =
          static_cast<uint64_t>(
              litert::nvidia::moe_stream_budget::MinimumSlots(cls.top_k)) *
          cls.layout.record_stride;
      class_shares.push_back({cls.bank_bytes, min_bytes});
    }

    uint64_t small_max = 0;
    uint64_t max_engine_arena = static_cast<uint64_t>(arena_size_);
    bool any_uses_process_arena = false;
    for (const auto& [ctx, info] : invocation_arena_infos_) {
      if (info.uses_process_arena) {
        any_uses_process_arena = true;
        continue;
      }
      max_engine_arena = std::max(max_engine_arena, info.arena_bytes);
      if (info.is_small_engine) {
        small_max = std::max(small_max, info.arena_bytes);
      }
    }
    const uint64_t pending_bytes =
        max_engine_arena > static_cast<uint64_t>(arena_size_)
            ? max_engine_arena - static_cast<uint64_t>(arena_size_)
            : 0u;

    const int64_t dev_budget =
        moe_stream_config_.session_config.device_cache_bytes;
    std::vector<int> class_n0(lut_classes_.size(), 0);
    if (dev_budget == 0) {
      for (size_t i = 0; i < lut_classes_.size(); ++i) {
        class_n0[i] = litert::nvidia::moe_stream_budget::MinimumSlots(
            lut_classes_[i].top_k);
      }
    } else if (dev_budget > 0) {
      auto session_share =
          LutCacheProcessBudgetRegistry::Get().ComputeFixedSessionShare(
              this, static_cast<uint64_t>(dev_budget));
      if (!session_share) return fail(session_share.Error());
      std::vector<uint64_t> budgets;
      if (lut_classes_.size() == 1) {
        budgets = {*session_share};
      } else {
        auto shared = litert::nvidia::moe_stream_budget::ShareBytes(
            *session_share, class_shares);
        if (!shared) return fail(shared.Error());
        budgets = std::move(*shared);
      }
      for (size_t i = 0; i < lut_classes_.size(); ++i) {
        auto n0 = litert::nvidia::moe_stream_budget::ResolveSlots(
            lut_classes_[i].top_k, lut_classes_[i].layout.record_stride,
            static_cast<int64_t>(budgets[i]), /*free_bytes=*/0);
        if (!n0) return fail(n0.Error());
        class_n0[i] = *n0;
      }
    } else {
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      auto mem_ok = CudaOk(cudaMemGetInfo(&free_bytes, &total_bytes),
                           "cudaMemGetInfo for LUT MoE cache budget");
      if (!mem_ok) return fail(mem_ok.Error());
      const uint64_t available =
          litert::nvidia::moe_stream_budget::AvailableBytes(
              free_bytes, pending_bytes,
              moe_stream_config_.device_reserve_bytes);
      auto session_share =
          LutCacheProcessBudgetRegistry::Get().ComputeSessionShare(this,
                                                                   available);
      if (!session_share) return fail(session_share.Error());
      auto class_budgets = litert::nvidia::moe_stream_budget::ShareBytes(
          *session_share, class_shares);
      if (!class_budgets) return fail(class_budgets.Error());
      for (size_t i = 0; i < lut_classes_.size(); ++i) {
        auto n0 = litert::nvidia::moe_stream_budget::ResolveSlots(
            lut_classes_[i].top_k, lut_classes_[i].layout.record_stride,
            static_cast<int64_t>((*class_budgets)[i]), /*free_bytes=*/0);
        if (!n0) return fail(n0.Error());
        const uint64_t total_experts =
            static_cast<uint64_t>(lut_classes_[i].layers.size()) *
            lut_classes_[i].layout.num_experts;
        const uint64_t max_useful =
            total_experts +
            static_cast<uint64_t>(
                litert::nvidia::moe_stream_budget::MinimumSlots(
                    lut_classes_[i].top_k));
        class_n0[i] = static_cast<int>(
            std::min<uint64_t>(static_cast<uint64_t>(*n0), max_useful));
      }
    }

    // Reserve metadata capacity for the largest borrowed region this device
    // context can ever observe across its engines (44 bytes/slot).
    const uint64_t borrow_arena_cap =
        (moe_stream_config_.borrow_activation_arena && !any_uses_process_arena)
            ? max_engine_arena
            : 0u;
    const uint64_t idle_cap =
        borrow_arena_cap > small_max ? (borrow_arena_cap - small_max) : 0u;
    const uint64_t borrow_cap_bytes =
        idle_cap - idle_cap / 4 - (idle_cap % 4 != 0);

    for (size_t i = 0; i < lut_classes_.size(); ++i) {
      auto& cls = lut_classes_[i];
      int nb_max = 0;
      if (borrow_cap_bytes > 0 && total_lut_bank_bytes > 0) {
        uint64_t class_borrow_bytes = borrow_cap_bytes;
        if (lut_classes_.size() > 1) {
          class_borrow_bytes = static_cast<uint64_t>(
              absl::uint128(borrow_cap_bytes) * cls.bank_bytes /
              total_lut_bank_bytes);
        }
        const uint64_t raw_nb = class_borrow_bytes / cls.layout.record_stride;
        const uint64_t room = static_cast<uint64_t>(
            std::max(0, litert::nvidia::moe_cache::kMaxKeys - class_n0[i]));
        nb_max = static_cast<int>(std::min(raw_nb, room));
      }
      cls.nb_max = nb_max;

      cudaStream_t raw_fill_stream = nullptr;
      auto st = CudaOk(
          cudaStreamCreateWithFlags(&raw_fill_stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags LUT cache fill");
      if (!st) return fail(st.Error());
      cls.fill_stream = std::make_shared<ScopedCudaStream>(raw_fill_stream);

      litert::nvidia::MoeStreamSession::CacheGroupSpec spec;
      spec.banks.reserve(cls.layers.size());
      for (const auto& layer : cls.layers) {
        spec.banks.push_back(
            {layer->spec.external_buffer_id, layer->bank_length});
      }
      spec.top_k = cls.top_k;
      spec.n0 = class_n0[i];
      spec.nb_max = nb_max;
      spec.inline_fill_max = moe_stream_config_.inline_fill_max;
      spec.direct_io = moe_stream_config_.direct_io;
      spec.total_bank_bytes = total_lut_bank_bytes;

      auto attached = session->AttachCacheGroup(spec);
      if (!attached) return fail(attached.Error());
      cls.handle = *attached;

      const auto view = cls.handle.view();
      for (auto& layer : cls.layers) {
        auto ev1 = CudaOk(
            cudaEventCreateWithFlags(&layer->plan_ready, cudaEventDisableTiming),
            "cudaEventCreateWithFlags LUT plan_ready");
        if (!ev1) return fail(ev1.Error());
        auto ev2 = CudaOk(
            cudaEventCreateWithFlags(&layer->fills_done, cudaEventDisableTiming),
            "cudaEventCreateWithFlags LUT fills_done");
        if (!ev2) return fail(ev2.Error());
        layer->fill_stream = cls.fill_stream;
        layer->fork = {};
        layer->fork.fill_stream = cls.fill_stream->stream;
        layer->fork.plan_ready = layer->plan_ready;
        layer->fork.fills_done = layer->fills_done;
        layer->cache_group_owner = cls.handle.owner();

        layer->binding.cache = view;
        layer->binding.layer = layer->layer_index;
        layer->binding.layout = {
            static_cast<int64_t>(layer->layout.record_stride),
            static_cast<int64_t>(layer->layout.up_codes_offset),
            static_cast<int64_t>(layer->layout.up_scales_offset),
            static_cast<int64_t>(layer->layout.down_codes_offset),
            static_cast<int64_t>(layer->layout.down_scales_offset)};
        if (layer->layout.has_tensor_scales()) {
          const float* scales =
              cls.handle.device_tensor_scales(layer->layer_index);
          layer->binding.up_tensor_scale = scales;
          layer->binding.down_tensor_scale =
              scales + layer->layout.num_experts;
        } else {
          layer->binding.up_tensor_scale = nullptr;
          layer->binding.down_tensor_scale = nullptr;
        }
        layer->binding.fork = &layer->fork;
        layer->binding.two_pass = moe_stream_config_.two_pass;
        // The same limit that the cache group and its regions are given.
        layer->binding.inline_fills = moe_stream_config_.inline_fill_max > 0;
        layer->binding.fill_ctas = moe_stream_config_.fill_ctas;
      }
    }

    uint64_t allocated_bytes = 0;
    for (const auto& cls : lut_classes_) {
      allocated_bytes +=
          static_cast<uint64_t>(cls.handle.n0()) * cls.layout.record_stride;
    }
    LutCacheProcessBudgetRegistry::Get().MarkAllocated(this, allocated_bytes);
    lut_caches_finalized_ = true;
    return {};
  }

  class DispatchMoeStreamBinder final
      : public litert::nvidia::MoeStreamBinder,
        public litert::nvidia::MoePoolBinder,
        public litert::nvidia::LutMoeCacheBinder {
   public:
    explicit DispatchMoeStreamBinder(LiteRtDispatchDeviceContextT* owner)
        : owner_(owner) {}

    void ClearLastError() {
      std::lock_guard<std::mutex> lock(error_mutex_);
      last_status_ = kLiteRtStatusOk;
      last_error_.clear();
    }

    Expected<void> TakeLastError() {
      std::lock_guard<std::mutex> lock(error_mutex_);
      if (last_status_ == kLiteRtStatusOk) return {};
      const LiteRtStatus st = last_status_;
      std::string msg = std::move(last_error_);
      last_status_ = kLiteRtStatusOk;
      last_error_.clear();
      return Error(st, std::move(msg));
    }

    void RegisterGroupSpec(const GroupSpec& spec) noexcept override {
      if (spec.bank_length == 0 || spec.layout.record_stride == 0) return;
      litert::nvidia::MoeStreamSession::GroupSpec s;
      s.external_buffer_id = spec.external_buffer_id;
      s.bank_length = spec.bank_length;
      s.window = spec.window;
      s.layout = spec.layout;
      if (spec.initial_ids != nullptr && spec.window > 0) {
        s.initial_ids.assign(spec.initial_ids, spec.initial_ids + spec.window);
      }
      std::lock_guard<std::mutex> lock(specs_mutex_);
      registered_specs_[spec.external_buffer_id] = std::move(s);
    }

    std::shared_ptr<void> Bind(const GroupSpec& spec,
                               LiteRtNvidiaMoeStreamGroup* group,
                               std::string* error) noexcept override {
      if (group == nullptr || owner_ == nullptr) {
        RecordError(kLiteRtStatusErrorInvalidArgument,
                    "Null group or device context", error);
        return nullptr;
      }
      auto session_or = owner_->EnsureMoeStreamSession();
      if (!session_or) {
        RecordError(session_or.Error().Status(), session_or.Error().Message(),
                    error);
        return nullptr;
      }
      std::shared_ptr<litert::nvidia::MoeStreamSession> session = *session_or;
      if (spec.bank_length == 0 && spec.layout.record_stride == 0) {
        auto found = session->FindGroup(spec.external_buffer_id);
        if (found) {
          FillGroup(*found, group);
          return found->owner();
        }
        litert::nvidia::MoeStreamSession::GroupSpec registered;
        bool has_registered = false;
        {
          std::lock_guard<std::mutex> lock(specs_mutex_);
          if (auto it = registered_specs_.find(spec.external_buffer_id);
              it != registered_specs_.end()) {
            registered = it->second;
            has_registered = true;
          }
        }
        if (!has_registered) {
          RecordError(found.Error().Status(), found.Error().Message(), error);
          return nullptr;
        }
        auto attached = session->AttachGroup(registered);
        if (!attached) {
          RecordError(attached.Error().Status(), attached.Error().Message(),
                      error);
          return nullptr;
        }
        FillGroup(*attached, group);
        return attached->owner();
      }
      litert::nvidia::MoeStreamSession::GroupSpec s;
      s.external_buffer_id = spec.external_buffer_id;
      s.bank_length = spec.bank_length;
      s.window = spec.window;
      s.layout = spec.layout;
      if (spec.initial_ids != nullptr && spec.window > 0) {
        s.initial_ids.assign(spec.initial_ids, spec.initial_ids + spec.window);
      }
      auto attached = session->AttachGroup(s);
      if (!attached) {
        RecordError(attached.Error().Status(), attached.Error().Message(),
                    error);
        return nullptr;
      }
      FillGroup(*attached, group);
      return attached->owner();
    }

    void TraceEnqueue(EnqueueKind kind, uint32_t external_buffer_id,
                      uint64_t begin_ns, uint64_t end_ns) noexcept override {
      if (owner_ == nullptr) return;
      // The session of the device context, if it has one: a plugin enqueues
      // only after it was bound to a group of it.
      const std::shared_ptr<litert::nvidia::MoeStreamSession> session =
          owner_->moe_stream_session();
      if (session == nullptr) return;
      session->RecordPluginEnqueue(
          kind == EnqueueKind::kRouterSelect
              ? litert::nvidia::MoeStreamSession::EnqueuedPlugin::kRouterSelect
              : litert::nvidia::MoeStreamSession::EnqueuedPlugin::kWindowedMoe,
          external_buffer_id, begin_ns, end_ns);
    }

    bool BindPool(const litert::nvidia::MoePoolBindSpec& spec,
                  litert::nvidia::MoePoolBinding* out) noexcept override {
      if (out == nullptr || owner_ == nullptr) {
        RecordError(kLiteRtStatusErrorInvalidArgument,
                    "Null pool binding or device context", nullptr);
        return false;
      }
      auto session_or = owner_->EnsureMoeStreamSession();
      if (!session_or) {
        RecordError(session_or.Error().Status(), session_or.Error().Message(),
                    nullptr);
        return false;
      }
      std::shared_ptr<litert::nvidia::MoeStreamSession> session = *session_or;
      litert::nvidia::MoeStreamSession::PoolGroupSpec s;
      s.external_buffer_id = spec.external_buffer_id;
      s.bank_length = spec.bank_length;
      s.experts = spec.experts;
      s.top_k = spec.top_k;
      s.model_dim = spec.model_dim;
      s.hidden_dim = spec.hidden_dim;
      s.scale_type = spec.scale_type;
      s.weight_encoding = spec.weight_encoding;
      for (int i = 0; i < 3; ++i) s.scale_repeat[i] = spec.scale_repeat[i];
      s.record_stride = spec.record_stride;
      s.record_alignment = 4096;
      auto attached = session->AttachPoolGroup(s);
      if (!attached) {
        RecordError(attached.Error().Status(), attached.Error().Message(),
                    nullptr);
        return false;
      }
      out->device_mailbox = attached->device_mailbox();
      out->device_pool_slot = attached->device_pool_slot();
      out->device_pool_records = attached->device_pool_records();
      out->pool_slots = attached->pool_slots();
      out->pool_slot_stride = attached->pool_slot_stride();
      for (int p = 0; p < 9; ++p) {
        out->piece_offsets[p] = attached->piece_offset(p);
      }
      out->compact_scales = attached->compact_scales();
      out->weight_bits = attached->weight_bits();
      out->centered = attached->centered();
      // Size T0 device stage from device_cache_bytes split across expected pool
      // layers so an L-layer model stays within the configured device budget.
      const int64_t dev_budget = session->config().device_cache_bytes;
      if (dev_budget == 0) {
        out->stage_slots = spec.top_k;
      } else if (dev_budget > 0) {
        const uint64_t num_layers = static_cast<uint64_t>(
            std::max<int32_t>(1, session->config().expected_pool_groups));
        const uint64_t per_layer_budget =
            static_cast<uint64_t>(dev_budget) / num_layers;
        const uint64_t expert_bytes = std::max<uint64_t>(
            1u, attached->pool_slot_stride());
        const int64_t max_affordable =
            static_cast<int64_t>(per_layer_budget / expert_bytes);
        const int64_t max_stage = static_cast<int64_t>(spec.experts);
        out->stage_slots = static_cast<int32_t>(
            std::clamp<int64_t>(max_affordable, spec.top_k, max_stage));
      } else {
        out->stage_slots = 0;
      }
      out->owner = attached->owner();
      return true;
    }

    std::shared_ptr<void> Bind(const litert::nvidia::LutMoeCacheSpec& spec,
                               const litert::nvidia::LutMoeCacheBinding** out,
                               std::string* error) noexcept override {
      if (out == nullptr || owner_ == nullptr) {
        RecordError(kLiteRtStatusErrorInvalidArgument,
                    "Null LUT cache binding or device context", error);
        return nullptr;
      }
      if (!litert::nvidia::lut_plugin::Valid(spec)) {
        RecordError(kLiteRtStatusErrorInvalidArgument,
                    "Invalid LutMoeCacheSpec for external_buffer_id=" +
                        std::to_string(spec.external_buffer_id),
                    error);
        return nullptr;
      }
      std::lock_guard<std::mutex> lock(owner_->lut_cache_mutex_);
      if (auto it = owner_->lut_layers_by_id_.find(spec.external_buffer_id);
          it != owner_->lut_layers_by_id_.end()) {
        const auto& existing = it->second;
        if (existing->spec.experts != spec.experts ||
            existing->spec.model_dim != spec.model_dim ||
            existing->spec.hidden_dim != spec.hidden_dim ||
            existing->spec.code_format != spec.code_format ||
            existing->spec.scale_format != spec.scale_format ||
            existing->spec.block != spec.block) {
          RecordError(kLiteRtStatusErrorInvalidArgument,
                      "Conflicting LutMoeCacheSpec for external_buffer_id=" +
                          std::to_string(spec.external_buffer_id),
                      error);
          return nullptr;
        }
        if (spec.top_k > owner_->lut_classes_[existing->class_index].top_k) {
          if (owner_->lut_caches_finalized_) {
            RecordError(kLiteRtStatusErrorInvalidArgument,
                        "Cannot increase top_k after LUT cache allocation",
                        error);
            return nullptr;
          }
          owner_->lut_classes_[existing->class_index].top_k = spec.top_k;
        }
        *out = &existing->binding;
        return existing;
      }
      if (owner_->lut_caches_finalized_) {
        RecordError(kLiteRtStatusErrorRuntimeFailure,
                    "Cannot bind new LUT MoE bank after first invocation: "
                    "external_buffer_id=" +
                        std::to_string(spec.external_buffer_id),
                    error);
        return nullptr;
      }
      auto src_it =
          owner_->moe_stream_config_.sources.find(spec.external_buffer_id);
      if (src_it == owner_->moe_stream_config_.sources.end()) {
        RecordError(kLiteRtStatusErrorNotFound,
                    "Streamed LUT bank external_buffer_id=" +
                        std::to_string(spec.external_buffer_id) +
                        " not found in LiteRtWeightStreamSources",
                    error);
        return nullptr;
      }
      const litert::nvidia::MoeStreamBankSource& src = src_it->second;
      if (src.packing != weight_loader::streaming::kLutMoeRecordsPackingV1) {
        RecordError(kLiteRtStatusErrorInvalidArgument,
                    "Streamed LUT bank packing '" + src.packing + "' is not " +
                        weight_loader::streaming::kLutMoeRecordsPackingV1,
                    error);
        return nullptr;
      }
      weight_loader::streaming::LutMoeRecordLayout layout{};
      if (owner_->IsSidecarGroup(src.group_name)) {
        litert::nvidia::LutBankLayerExpectation expected;
        expected.experts = static_cast<uint32_t>(spec.experts);
        expected.model_dim = static_cast<uint32_t>(spec.model_dim);
        expected.hidden_dim = static_cast<uint32_t>(spec.hidden_dim);
        expected.code_format = static_cast<uint32_t>(spec.code_format);
        expected.scale_format = static_cast<uint32_t>(spec.scale_format);
        expected.block = static_cast<uint32_t>(spec.block);
        auto probed = litert::nvidia::ProbeSidecarCacheBank(
            {spec.external_buffer_id, src.length},
            owner_->MakeCacheSourceFactory(/*use_io_uring=*/false), expected,
            src.group_name.c_str());
        if (!probed) {
          RecordError(probed.Error().Status(), probed.Error().Message(), error);
          return nullptr;
        }
        if (!probed->has_value()) {
          LITERT_LOG(LITERT_WARNING,
                     "Ignoring mismatched sidecar LUT bank for group '%s' "
                     "(external_buffer_id=%u)",
                     src.group_name.c_str(), spec.external_buffer_id);
          RecordError(kLiteRtStatusErrorInvalidArgument,
                      "Sidecar LUT bank header disagrees with layer spec for "
                      "external_buffer_id=" +
                          std::to_string(spec.external_buffer_id),
                      error);
          return nullptr;
        }
        layout = **probed;
      } else {
        auto layout_or = litert::nvidia::ReadCacheBankLayout(
            {spec.external_buffer_id, src.length},
            owner_->MakeCacheSourceFactory(/*use_io_uring=*/false));
        if (!layout_or) {
          RecordError(layout_or.Error().Status(), layout_or.Error().Message(),
                      error);
          return nullptr;
        }
        layout = *layout_or;
        if (layout.num_experts != static_cast<uint32_t>(spec.experts) ||
            layout.model_dim != static_cast<uint32_t>(spec.model_dim) ||
            layout.hidden_dim != static_cast<uint32_t>(spec.hidden_dim) ||
            layout.code_format != static_cast<uint32_t>(spec.code_format) ||
            layout.scale_format != static_cast<uint32_t>(spec.scale_format) ||
            layout.block != static_cast<uint32_t>(spec.block)) {
          RecordError(kLiteRtStatusErrorInvalidArgument,
                      "LUT bank header disagrees with plugin spec for "
                      "external_buffer_id=" +
                          std::to_string(spec.external_buffer_id),
                      error);
          return nullptr;
        }
      }

      LutLayoutKey key{};
      weight_loader::streaming::SerializeLutMoeBankHeader(layout, key.data());
      size_t cls_idx = owner_->lut_classes_.size();
      for (size_t i = 0; i < owner_->lut_classes_.size(); ++i) {
        if (owner_->lut_classes_[i].layout_key == key) {
          cls_idx = i;
          break;
        }
      }
      if (cls_idx == owner_->lut_classes_.size()) {
        LutPoolClass cls;
        cls.layout_key = key;
        cls.layout = layout;
        cls.top_k = spec.top_k;
        owner_->lut_classes_.push_back(std::move(cls));
      }
      auto& cls = owner_->lut_classes_[cls_idx];
      cls.top_k = std::max(cls.top_k, spec.top_k);
      cls.bank_bytes += src.length;

      auto layer = std::make_shared<BoundLutLayer>();
      layer->spec = spec;
      layer->layout = layout;
      layer->bank_length = src.length;
      layer->class_index = cls_idx;
      layer->layer_index = static_cast<int32_t>(cls.layers.size());
      layer->binding.layer = layer->layer_index;
      layer->binding.two_pass = owner_->moe_stream_config_.two_pass;
      layer->binding.inline_fills =
          owner_->moe_stream_config_.inline_fill_max > 0;
      layer->binding.fill_ctas = owner_->moe_stream_config_.fill_ctas;
      cls.layers.push_back(layer);
      owner_->lut_layers_by_id_.emplace(spec.external_buffer_id, layer);
      owner_->has_lut_moe_caches_.store(true, std::memory_order_release);

      uint64_t total_bank = 0;
      uint64_t total_min = 0;
      for (const auto& c : owner_->lut_classes_) {
        total_bank += c.bank_bytes;
        total_min +=
            static_cast<uint64_t>(
                litert::nvidia::moe_stream_budget::MinimumSlots(c.top_k)) *
            c.layout.record_stride;
      }
      LutCacheProcessBudgetRegistry::Get().Update(owner_, total_bank,
                                                  total_min);
      *out = &layer->binding;
      return layer;
    }

   private:
    static void FillGroup(
        const litert::nvidia::MoeStreamSession::GroupHandle& handle,
        LiteRtNvidiaMoeStreamGroup* group) {
      group->mailbox = handle.device_mailbox();
      group->shadow = handle.device_shadow();
      group->host_ring = handle.device_host_ring();
      group->device_ring = handle.device_ring();
      // Every kernel of a group is bound through here, so all of them have
      // the ready table of the group or none has.
      group->device_ready = handle.device_ready();
      group->host_ready = handle.device_host_ready();
      group->resident_scales = handle.resident_scales();
      group->scale_entry_bytes = handle.scale_entry_bytes();
      group->reserved = 0;
    }

    void RecordError(LiteRtStatus status, const std::string& message,
                     std::string* error) {
      if (error != nullptr) *error = message;
      std::lock_guard<std::mutex> lock(error_mutex_);
      if (last_status_ == kLiteRtStatusOk) {
        last_status_ = status;
        last_error_ = message;
      }
    }

    LiteRtDispatchDeviceContextT* owner_;
    std::mutex specs_mutex_;
    std::unordered_map<uint32_t, litert::nvidia::MoeStreamSession::GroupSpec>
        registered_specs_;
    std::mutex error_mutex_;
    LiteRtStatus last_status_ = kLiteRtStatusOk;
    std::string last_error_;
  };

  struct MoeStreamMetricsWindow {
    bool active = false;
    bool reported = false;
    litert::nvidia::MoeStreamMetricsSnapshot start_snapshot{};
    std::unordered_set<const void*> started_invocations;
  };

  // A number no other device context of the process has (token tables tell
  // device contexts apart by it).
  const uint64_t serial_;
  const LiteRtRuntimeContext* runtime_context_;
  std::shared_ptr<AotEngineResidency> aot_residency_;
  std::unordered_map<uint64_t, std::shared_ptr<AotEngineResidency>>
      variant_residencies_;
  const void* step_ahead_owner_ = nullptr;
  const void* last_invoker_ = nullptr;
  cudaEvent_t step_ahead_done_ = nullptr;
  std::function<Expected<void>(cudaStream_t)> step_ahead_yield_;
  LiteRtTensorBufferHandle next_handle_ = 1;
  std::unordered_map<LiteRtTensorBufferHandle, Record> records_;
  void* arena_ptr_ = nullptr;
  size_t arena_size_ = 0;
  uint64_t arena_version_ = 0;

  // Streaming MoE state (declaration order guarantees reverse teardown:
  // session stops before creators, binder, and bank source descriptors).
  litert::nvidia::MoeStreamParsedConfig moe_stream_config_;
  std::unique_ptr<DispatchMoeStreamBinder> moe_stream_binder_;
  std::unique_ptr<nvinfer1::IPluginCreatorV3One> moe_creator_;
  std::unique_ptr<nvinfer1::IPluginCreatorV3One> windowed_router_creator_;
  std::unique_ptr<nvinfer1::IPluginCreatorV3One> windowed_moe_creator_;
  std::unique_ptr<nvinfer1::IPluginCreatorV3One> lut_moe_prefetch_creator_;
  std::unique_ptr<nvinfer1::IPluginCreatorV3One> lut_moe_stream_creator_;
  mutable std::mutex lut_cache_mutex_;
  std::vector<LutPoolClass> lut_classes_;
  std::unordered_map<uint32_t, std::shared_ptr<BoundLutLayer>>
      lut_layers_by_id_;
  std::unordered_map<const void*, InvocationArenaInfo> invocation_arena_infos_;
  bool lut_caches_finalized_ = false;
  bool lut_finalize_failed_ = false;
  LiteRtStatus lut_finalize_status_ = kLiteRtStatusOk;
  std::string lut_finalize_error_;
  std::atomic<bool> has_lut_moe_caches_{false};
  mutable std::mutex moe_stream_mutex_;
  std::shared_ptr<litert::nvidia::MoeStreamSession> moe_stream_session_;
  std::atomic<bool> has_moe_stream_session_{false};
  std::atomic<bool> moe_stream_stopped_{false};
  std::atomic<bool> logged_ignored_static_stream_options_{false};
  std::atomic<bool> logged_io_uring_fallback_{false};
  std::mutex metrics_mutex_;
  MoeStreamMetricsWindow metrics_window_;
};

// --- Batched decode steps (LITERT_NVIDIA_DISPATCH_SLOTS) --------------------
//
// Several LiteRT-LM engines of one model in a process (an evaluation decoding
// several prompts side by side) each invoke their own decode engine. With the
// switch set, the compiler built beside each decode engine a batched engine of
// n slots for n from 2 up (compiler/slot_network.h: every layer of the step
// once per slot, the blockwise projections read once for every slot's row),
// at `<decode artifact>.slots<n>`. The decode contexts of one artifact meet
// here at every step: the steps that arrive together run as one launch of the
// batched engine over their own buffers (each slot's caches and states are its
// engine's), and a step that arrives alone runs its own engine.

// The most slots a batched step takes (0: none, the default).
int DispatchSlots() {
  static const int slots = [] {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS");
    if (value == nullptr || value[0] == '\0') return 0;
    const int parsed = std::atoi(value);
    return parsed < 2 ? 0 : std::min(parsed, 8);
  }();
  return slots;
}

// How long the first step of a batch waits for the others (microseconds).
int64_t DispatchSlotsWaitUs() {
  static const int64_t wait = [] {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS_WAIT_US");
    return value != nullptr && value[0] != '\0' ? std::atoll(value) : 4000;
  }();
  return wait;
}

// The longest a verify step (speculative decoding's) waits, with the device
// free, for the contexts that are due, when set (microseconds; 0: it launches
// with the steps that are there); -1, the default: until each one's time
// (DecodeSlotGroup::VerifyLaunchTime).
int64_t DispatchSlotsVerifyWaitUs() {
  static const int64_t wait = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS_VERIFY_WAIT_US");
    return value != nullptr && value[0] != '\0'
               ? std::max<int64_t>(std::atoll(value), 0)
               : -1;
  }();
  return wait;
}

// LITERT_NVIDIA_DISPATCH_SLOTS_PROBE=0: a slot group always batches. By
// default it measures its contexts' steps per second batched and alone, now
// and then, and keeps the faster (DecodeSlotGroup::Batching).
bool DispatchSlotsProbe() {
  static const bool probe = [] {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS_PROBE");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return probe;
}

// With batched decode steps, the contexts that are no decode step (a
// prefill's) of every engine in the process share one activation arena
// instead of one per engine: each engine's own would hold a prefill's
// activations (the 26B's: 475 MB) for every slot. Its users run one after
// the other on the device (each stream waits for the previous user's work),
// the host does not wait.
class ProcessActivationArena {
 public:
  static ProcessActivationArena& Get() {
    static auto* arena = new ProcessActivationArena();
    return *arena;
  }

  std::unique_lock<std::mutex> Lock() {
    return std::unique_lock<std::mutex>(mutex_);
  }

  // Under Lock(): the arena of at least `bytes`, its version, and its size;
  // `stream` waits for the previous user.
  Expected<std::tuple<void*, uint64_t, size_t>> Acquire(size_t bytes,
                                                        cudaStream_t stream) {
    RelaxedCaptureScope relaxed_capture;
    if (event_ == nullptr) {
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming),
                 "cudaEventCreate process arena"));
    }
    if (bytes > size_) {
      if (ptr_ != nullptr) {
        LITERT_RETURN_IF_ERROR(CudaOk(cudaEventSynchronize(event_),
                                      "cudaEventSynchronize process arena"));
        LITERT_RETURN_IF_ERROR(
            CudaOk(cudaFree(ptr_), "cudaFree process arena"));
        ptr_ = nullptr;
        size_ = 0;
        PendingArenaProcessLedger().SetSharedHave(0);
      }
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMalloc(&ptr_, bytes), "cudaMalloc process arena"));
      size_ = bytes;
      ++version_;
      PendingArenaProcessLedger().SetSharedHave(static_cast<uint64_t>(size_));
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch: one activation arena of %zu bytes for the "
                 "prefills of every engine",
                 bytes);
    }
    LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamWaitEvent(stream, event_, 0),
                                  "cudaStreamWaitEvent process arena"));
    return std::make_tuple(ptr_, version_, size_);
  }

  // Under Lock(): the work `stream` enqueued is the arena's last user.
  Expected<void> Release(cudaStream_t stream) {
    return CudaOk(cudaEventRecord(event_, stream),
                  "cudaEventRecord process arena");
  }

 private:
  std::mutex mutex_;
  void* ptr_ = nullptr;
  size_t size_ = 0;
  uint64_t version_ = 0;
  cudaEvent_t event_ = nullptr;
};

// One batched engine of n slots, its weights mapped from the store the decode
// engines share.
class SlotEngine {
 public:
  enum class GraphCaptureMode { kRecover, kOff, kStrict };

  // LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH (read as each engine is opened):
  //   "0"      : the batched engines run without TensorRT-RTX's CUDA graph
  //              capture from the start.
  //   "strict" : capture on, with no recovery when a launch fails (the launch
  //              returns an error).
  //   unset / anything else: capture on; if opened with `recover`, a failed
  //              captured launch switches the engine to kDISABLED and retries.
  static GraphCaptureMode SlotsCudaGraphMode() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH");
    if (value == nullptr || value[0] == '\0') return GraphCaptureMode::kRecover;
    if (std::strcmp(value, "0") == 0) return GraphCaptureMode::kOff;
    if (std::strcmp(value, "strict") == 0) return GraphCaptureMode::kStrict;
    return GraphCaptureMode::kRecover;
  }

  static void EndCaptureIfActive(cudaStream_t stream) {
    if (stream == nullptr) return;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess &&
        capture_status != cudaStreamCaptureStatusNone) {
      cudaGraph_t captured = nullptr;
      if (cudaStreamEndCapture(stream, &captured) == cudaSuccess &&
          captured != nullptr) {
        cudaGraphDestroy(captured);
      }
    }
  }

  static Expected<std::unique_ptr<SlotEngine>> Open(const std::string& path,
                                                    int slots,
                                                    bool recover = false) {
    RelaxedCaptureScope relaxed_capture;
    auto engine = std::unique_ptr<SlotEngine>(new SlotEngine());
    engine->slots_ = slots;
    if (!ReadBinaryFile(path, &engine->file_) || engine->file_.empty()) {
      return Error(kLiteRtStatusErrorNotFound,
                   "No batched decode engine at " + path);
    }
    LITERT_ASSIGN_OR_RETURN(
        engine->bytecode_,
        litert::nvidia::ParseTensorRtBytecode(engine->file_.data(),
                                              engine->file_.size(), nullptr));
    LITERT_RETURN_IF_ERROR(CudaOk(
        cudaStreamCreateWithFlags(&engine->stream_, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags slots"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaEventCreateWithFlags(&engine->done_, cudaEventDisableTiming),
               "cudaEventCreate slots"));
    litert::nvidia::EnsureMoePluginRegistered();
    engine->moe_creator_ =
        litert::nvidia::NewMoePluginCreator(/*loading_enabled=*/true);
    engine->runtime_.reset(nvinfer1::createInferRuntime(engine->logger_));
    if (!engine->runtime_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to create the batched engine's runtime");
    }
    if (engine->moe_creator_ != nullptr) {
      engine->runtime_->getPluginRegistry().registerCreator(
          *engine->moe_creator_, "");
    }
    engine->engine_.reset(engine->runtime_->deserializeCudaEngine(
        engine->bytecode_.engine_data, engine->bytecode_.engine_size));
    if (!engine->engine_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to deserialize the batched decode engine");
    }
    if (engine->bytecode_.weight_store.has_value()) {
      LITERT_ASSIGN_OR_RETURN(
          engine->weight_memory_,
          litert::nvidia::EngineWeightMemory::Create(
              *engine->bytecode_.weight_store, engine->stream_));
      LITERT_ASSIGN_OR_RETURN(
          engine->weight_mapping_,
          litert::nvidia::EngineWeightMapping::Create(
              *engine->engine_, *engine->weight_memory_, engine->stream_));
    }
    const GraphCaptureMode capture_mode = SlotsCudaGraphMode();
    engine->runtime_config_.reset(engine->engine_->createRuntimeConfig());
    if (engine->runtime_config_) {
      // Layer profiling times each layer: no graph then. Nor with
      // LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=0, which runs the batched
      // engines without TensorRT-RTX's capture from the start. With `recover`
      // (and not "strict"), Run takes the capture off when a launch with it
      // fails.
      engine->graph_capture_ =
          !litert::nvidia::DispatchLayerProfilingEnabled() &&
          capture_mode != GraphCaptureMode::kOff;
      engine->recover_from_capture_failure_ =
          engine->graph_capture_ && recover &&
          capture_mode != GraphCaptureMode::kStrict;
      engine->runtime_config_->setCudaGraphStrategy(
          engine->graph_capture_
              ? nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE
              : nvinfer1::CudaGraphStrategy::kDISABLED);
      const std::string dir = RuntimeCacheDir();
      if (!dir.empty()) {
        engine->cache_path_ =
            JoinPath(dir, "slots" + std::to_string(slots) + "_" +
                              Hex64(Fnv1a64(engine->bytecode_.engine_data,
                                            engine->bytecode_.engine_size)) +
                              ".trt_rtx_runtime_cache");
        engine->cache_.reset(engine->runtime_config_->createRuntimeCache());
        std::vector<uint8_t> serialized;
        if (engine->cache_ &&
            ReadBinaryFile(engine->cache_path_, &serialized) &&
            !serialized.empty()) {
          engine->cache_->deserialize(serialized.data(), serialized.size());
        }
        if (engine->cache_ &&
            !engine->runtime_config_->setRuntimeCache(*engine->cache_)) {
          engine->cache_.reset();
        }
      }
      engine->context_.reset(engine->engine_->createExecutionContext(
          engine->runtime_config_.get()));
    }
    if (!engine->context_) {
      engine->context_.reset(engine->engine_->createExecutionContext());
    }
    if (!engine->context_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to create the batched engine's context");
    }
    if (litert::nvidia::DispatchLayerProfilingEnabled()) {
      engine->layer_profiler_ =
          std::make_unique<litert::nvidia::TensorRtLayerProfiler>();
      engine->context_->setProfiler(engine->layer_profiler_.get());
    }
    for (int32_t i = 0; i < engine->engine_->getNbAuxStreams(); ++i) {
      cudaStream_t aux = nullptr;
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking),
                 "cudaStreamCreateWithFlags slots auxiliary"));
      engine->aux_streams_.push_back(aux);
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch loaded the batched decode engine of %d slots "
               "(%s, engine_bytes=%zu, device_memory_bytes=%lld, "
               "aux_streams=%d)",
               slots, path.c_str(), engine->bytecode_.engine_size,
               static_cast<long long>(engine->engine_->getDeviceMemorySizeV2()),
               engine->engine_->getNbAuxStreams());
    if (capture_mode == GraphCaptureMode::kOff) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch: the batched decode engine of %d slots runs "
                 "without CUDA graph capture "
                 "(LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=0)",
                 slots);
    } else if (engine->graph_capture_ &&
               capture_mode == GraphCaptureMode::kStrict) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch: the batched decode engine of %d slots runs "
                 "with strict CUDA graph capture "
                 "(LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=strict)",
                 slots);
    }
    return engine;
  }

  ~SlotEngine() {
    DrainStreams();
    if (profile_device_steps_ > 0 && profile_periods_ > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch slots profile: %d slots, %llu steps, device "
                 "%.3f ms per step, host period %.3f ms per step",
                 slots_, static_cast<unsigned long long>(profile_device_steps_),
                 profile_device_ms_ / profile_device_steps_,
                 profile_period_ms_ / profile_periods_);
    }
    if (layer_profiler_) {
      layer_profiler_->Dump("slots" + std::to_string(slots_));
    }
    if (profile_begin_ != nullptr) cudaEventDestroy(profile_begin_);
    if (profile_end_ != nullptr) cudaEventDestroy(profile_end_);
    if (cache_ && !cache_path_.empty()) {
      TrtPtr<nvinfer1::IHostMemory> serialized(cache_->serialize());
      if (serialized && serialized->size() > 0) {
        static_cast<void>(litert::nvidia::PersistValidatedRuntimeCache(
            *runtime_config_, serialized->data(), serialized->size(),
            cache_path_));
      }
    }
    context_.reset();
    weight_mapping_.reset();
    engine_.reset();
    runtime_config_.reset();
    runtime_.reset();
    for (cudaStream_t aux : aux_streams_) cudaStreamDestroy(aux);
    if (done_ != nullptr) cudaEventDestroy(done_);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

  // Runs the slots' steps: slot s reads and writes the buffers of steps[s]
  // (the decode engine's I/O, in its order), after the events `ready`.
  // Returns the event the slots' streams wait for.
  Expected<cudaEvent_t> Run(
      const std::vector<std::string>& input_names,
      const std::vector<std::string>& output_names,
      const std::vector<const std::vector<void*>*>& inputs,
      const std::vector<const std::vector<void*>*>& outputs,
      const std::vector<cudaEvent_t>& ready) {
    for (cudaEvent_t event : ready) {
      LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamWaitEvent(stream_, event, 0),
                                    "cudaStreamWaitEvent slot step"));
    }
    // Only the addresses that changed: setting one invalidates the captured
    // CUDA graph, and a capture per step would cost more than the step.
    const size_t per_slot = input_names.size() + output_names.size();
    if (bound_.size() != per_slot * slots_) {
      bound_.assign(per_slot * slots_, nullptr);
      names_.clear();
      for (int s = 0; s < slots_; ++s) {
        for (const auto& name : input_names) {
          names_.push_back(litert::nvidia::SlotTensorName(name, s));
        }
        for (const auto& name : output_names) {
          names_.push_back(name.empty()
                               ? std::string()
                               : litert::nvidia::SlotTensorName(name, s));
        }
      }
    }
    bool rebound = false;
    for (int s = 0; s < slots_; ++s) {
      for (size_t i = 0; i < per_slot; ++i) {
        const size_t at = s * per_slot + i;
        void* address = i < input_names.size()
                            ? (*inputs[s])[i]
                            : (*outputs[s])[i - input_names.size()];
        if (names_[at].empty() || bound_[at] == address) continue;
        if (!context_->setTensorAddress(names_[at].c_str(), address)) {
          return Error(kLiteRtStatusErrorRuntimeFailure,
                       "Batched decode engine: a tensor address");
        }
        bound_[at] = address;
        rebound = true;
      }
    }
    rebinds_ += rebound ? 1 : 0;
    if (rebound) launches_as_bound_ = 0;
    if (!aux_streams_.empty() && !aux_streams_set_) {
      context_->setAuxStreams(aux_streams_.data(),
                              static_cast<int32_t>(aux_streams_.size()));
      aux_streams_set_ = true;
    }
    if (Profiled()) ProfileBegin();
    if (!context_->enqueueV3(stream_)) {
      if (!graph_capture_ || !recover_from_capture_failure_) {
        DrainStreams();
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Batched decode engine: enqueueV3 failed");
      }
      LITERT_RETURN_IF_ERROR(LaunchWithoutGraphCapture(ready));
    }
    if (auto recorded =
            CudaOk(cudaEventRecord(done_, stream_), "cudaEventRecord slots");
        !recorded) {
      DrainStreams();
      return recorded.Error();
    }
    if (Profiled()) cudaEventRecord(profile_end_, stream_);
    ++launches_;
    ++launches_as_bound_;
    return done_;
  }

  // LITERT_NVIDIA_DISPATCH_SLOTS_PROFILE: the batched steps' device time and
  // the host's time from one batched step to the next, logged at the end.
  static bool Profiled() {
    static const bool on =
        std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS_PROFILE") != nullptr;
    return on;
  }

  // Whether the engine's launches go through TensorRT-RTX's CUDA graph
  // capture (still: a launch that failed with it took it off).
  bool graph_capture() const { return graph_capture_; }

  // Whether a failed capture switched this engine to running without CUDA
  // graphs and the retry succeeded.
  bool recovered_from_capture_failure() const {
    return recovered_from_capture_failure_;
  }

  void ProfileBegin() {
    const auto now = std::chrono::steady_clock::now();
    if (profile_begin_ == nullptr) {
      cudaEventCreate(&profile_begin_);
      cudaEventCreate(&profile_end_);
    } else if (profile_pending_) {
      // The previous step's device time (it ended before this one starts).
      float ms = 0.0f;
      if (cudaEventSynchronize(profile_end_) == cudaSuccess &&
          cudaEventElapsedTime(&ms, profile_begin_, profile_end_) ==
              cudaSuccess) {
        profile_device_ms_ += ms;
        ++profile_device_steps_;
      }
      profile_period_ms_ +=
          std::chrono::duration<double, std::milli>(now - profile_last_)
              .count();
      ++profile_periods_;
    }
    profile_last_ = now;
    cudaEventRecord(profile_begin_, stream_);
    profile_pending_ = true;
  }

  int slots() const { return slots_; }
  uint64_t launches() const { return launches_; }
  // The launches that bound an address anew (the first one included): each
  // costs a capture of the engine's CUDA graph.
  uint64_t rebinds() const { return rebinds_; }
  // Whether the last launch was one of the first with its addresses: those
  // take several times a launch's time (TensorRT-RTX prepares the context
  // at its first execution and captures its CUDA graph at the next one with
  // the same addresses).
  bool last_launch_cold() const { return launches_as_bound_ <= 3; }

 private:
  SlotEngine() = default;

  // Ends any capture left open on the engine's streams and waits for the main
  // stream and every auxiliary stream to finish before freeing an execution
  // context or returning a launch error.
  void DrainStreams() {
    static_cast<void>(cudaGetLastError());
    EndCaptureIfActive(stream_);
    for (cudaStream_t aux : aux_streams_) EndCaptureIfActive(aux);
    static_cast<void>(cudaGetLastError());
    if (stream_ != nullptr) {
      static_cast<void>(cudaStreamSynchronize(stream_));
    }
    for (cudaStream_t aux : aux_streams_) {
      if (aux != nullptr) {
        static_cast<void>(cudaStreamSynchronize(aux));
      }
    }
    static_cast<void>(cudaGetLastError());
  }

  // A launch failed in an execution context that captures the engine's CUDA
  // graph (TensorRT-RTX captures at a context's second execution, and again
  // once an address changed). Seen on an RTX 4090 with TensorRT-RTX 1.7.1:
  // the capture of a batched engine fails setting a cuDNN stream, and every
  // later launch of the engine fails with
  // cudaErrorStreamCaptureInvalidated. As for a plain engine
  // (RecoverFromWholeGraphCaptureFailure): any open capture ends, the engine's
  // stream and auxiliary streams are drained before freeing the old execution
  // context, the engine gets an execution context without graphs for good,
  // bound to the same addresses, and the launch runs there. What a capture
  // recorded did not run; a launch that failed after running in part runs
  // again after draining (a decode step writes the same cache rows again).
  Expected<void> LaunchWithoutGraphCapture(
      const std::vector<cudaEvent_t>& ready) {
    graph_capture_ = false;
    recover_from_capture_failure_ = false;
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch: a launch of the batched decode engine of %d "
               "slots failed with CUDA graph capture; the engine runs "
               "without it",
               slots_);
    DrainStreams();
    if (!runtime_config_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Batched decode engine: enqueueV3 failed");
    }
    context_.reset();
    if (!runtime_config_->setCudaGraphStrategy(
            nvinfer1::CudaGraphStrategy::kDISABLED)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Batched decode engine: cannot turn the CUDA graph "
                   "strategy off");
    }
    context_.reset(engine_->createExecutionContext(runtime_config_.get()));
    if (!context_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Batched decode engine: no execution context without "
                   "CUDA graphs");
    }
    if (layer_profiler_) context_->setProfiler(layer_profiler_.get());
    for (size_t at = 0; at < bound_.size(); ++at) {
      if (names_[at].empty() || bound_[at] == nullptr) continue;
      if (!context_->setTensorAddress(names_[at].c_str(), bound_[at])) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Batched decode engine: a tensor address");
      }
    }
    if (!aux_streams_.empty()) {
      context_->setAuxStreams(aux_streams_.data(),
                              static_cast<int32_t>(aux_streams_.size()));
      aux_streams_set_ = true;
    }
    launches_as_bound_ = 0;
    // The capture may have taken the waits that the stream was given.
    for (cudaEvent_t event : ready) {
      LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamWaitEvent(stream_, event, 0),
                                    "cudaStreamWaitEvent slot step"));
    }
    if (!context_->enqueueV3(stream_)) {
      DrainStreams();
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Batched decode engine: enqueueV3 failed without CUDA "
                   "graph capture as well");
    }
    recovered_from_capture_failure_ = true;
    return {};
  }

  int slots_ = 0;
  // TensorRT-RTX captures the engine's CUDA graph.
  bool graph_capture_ = false;
  // Whether a failed captured launch switches to kDISABLED and retries.
  bool recover_from_capture_failure_ = false;
  // Whether LaunchWithoutGraphCapture succeeded after a failed capture.
  bool recovered_from_capture_failure_ = false;
  uint64_t launches_ = 0;
  uint64_t rebinds_ = 0;
  uint64_t launches_as_bound_ = 0;
  // The tensors' names and the addresses bound to them, slot by slot.
  std::vector<std::string> names_;
  std::vector<void*> bound_;
  bool aux_streams_set_ = false;
  std::unique_ptr<litert::nvidia::TensorRtLayerProfiler> layer_profiler_;
  cudaEvent_t profile_begin_ = nullptr;
  cudaEvent_t profile_end_ = nullptr;
  bool profile_pending_ = false;
  std::chrono::steady_clock::time_point profile_last_;
  double profile_device_ms_ = 0.0;
  double profile_period_ms_ = 0.0;
  uint64_t profile_device_steps_ = 0;
  uint64_t profile_periods_ = 0;
  std::vector<uint8_t> file_;
  litert::nvidia::TensorRtBytecode bytecode_;
  litert::nvidia::TensorRtLogger logger_;
  std::unique_ptr<nvinfer1::IPluginCreatorV3One> moe_creator_;
  TrtPtr<nvinfer1::IRuntime> runtime_;
  TrtPtr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<litert::nvidia::EngineWeightMemory> weight_memory_;
  std::unique_ptr<litert::nvidia::EngineWeightMapping> weight_mapping_;
  TrtPtr<nvinfer1::IRuntimeConfig> runtime_config_;
  TrtPtr<nvinfer1::IRuntimeCache> cache_;
  std::string cache_path_;
  TrtPtr<nvinfer1::IExecutionContext> context_;
  std::vector<cudaStream_t> aux_streams_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t done_ = nullptr;
};

// The decode contexts of one decode artifact, and where their steps meet.
class DecodeSlotGroup {
  using Clock = std::chrono::steady_clock;

 public:
  // One step of a context: the device addresses of its inputs and outputs,
  // and an event recorded on its stream after its inputs.
  struct Arrival {
    const void* participant = nullptr;
    const std::vector<void*>* inputs = nullptr;
    const std::vector<void*>* outputs = nullptr;
    cudaEvent_t ready = nullptr;
    // Set under the group's lock by the step that ran the batch: 1 batched
    // (wait for `done`), 2 alone.
    int outcome = 0;
    cudaEvent_t done = nullptr;
    // When the step arrived (Step sets it).
    std::chrono::steady_clock::time_point arrived;
  };

  static std::shared_ptr<DecodeSlotGroup> Join(
      const std::string& artifact, const std::vector<std::string>& inputs,
      const std::vector<std::string>& outputs, bool decode,
      const void* participant) {
    static std::mutex mutex;
    static auto* groups =
        new std::unordered_map<std::string, std::weak_ptr<DecodeSlotGroup>>();
    std::lock_guard<std::mutex> lock(mutex);
    auto group = (*groups)[artifact].lock();
    if (!group) {
      group = std::make_shared<DecodeSlotGroup>();
      group->artifact_ = artifact;
      group->input_names_ = inputs;
      group->output_names_ = outputs;
      group->decode_ = decode;
      (*groups)[artifact] = group;
    }
    std::lock_guard<std::mutex> group_lock(group->mutex_);
    group->members_[participant] = Member{};
    return group;
  }

  // A context that can take part in the group of `artifact` was made
  // (`change` 1) or is gone (-1): how many there are.
  static int Contexts(const std::string& artifact, int change) {
    static std::mutex mutex;
    static auto* counts = new std::unordered_map<std::string, int>();
    std::lock_guard<std::mutex> lock(mutex);
    return (*counts)[artifact] += change;
  }

  // Loads now, before the contexts' first steps, the batched engines that
  // `contexts` contexts can fill.
  void Preload(int contexts) {
    std::lock_guard<std::mutex> lock(mutex_);
    Load(contexts);
  }

  // Whether no other context of the group stepped lately.
  bool Alone(const void* participant) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = Clock::now();
    for (const auto& [other, member] : members_) {
      if (other != participant &&
          now - member.seen < std::chrono::milliseconds(50)) {
        return false;
      }
    }
    return true;
  }

  void Leave(const void* participant) {
    std::lock_guard<std::mutex> lock(mutex_);
    EndFlight(participant, Clock::now(), /*learn=*/false);
    members_.erase(participant);
    cv_.notify_all();
  }

  // The context's step ended (its stream is synchronized). A verify group
  // learns from it how long a launch of that many steps takes and, at the
  // context's next step, how long the context takes to come back.
  void Completed(const void* participant) {
    if (decode_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    EndFlight(participant, Clock::now(), /*learn=*/true);
  }

  ~DecodeSlotGroup() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    cv_.notify_all();
    if (loader_.joinable()) loader_.join();
    if (decisions_ > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch: the slot group of %s ran alone after %llu "
                 "of %llu measurements",
                 artifact_.c_str(),
                 static_cast<unsigned long long>(alone_decisions_),
                 static_cast<unsigned long long>(decisions_));
    }
    if (waits_ > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch slots profile: %llu batches waited %.3f ms "
                 "on average from the first step's arrival to the launch",
                 static_cast<unsigned long long>(waits_), wait_ms_ / waits_);
    }
    if (SlotEngine::Profiled() && profile_steps_ > 0) {
      std::string sizes;
      for (size_t n = 1; n < profile_batches_.size(); ++n) {
        if (profile_batches_[n] == 0) continue;
        char text[96];
        std::snprintf(text, sizeof(text), " %zu: %llu (waited %.3f ms)", n,
                      static_cast<unsigned long long>(profile_batches_[n]),
                      profile_wait_ms_[n] / profile_batches_[n]);
        sizes += text;
      }
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch slots profile: %s group of %s: %llu steps, "
                 "%llu alone by the measurement, %llu alone while the batched "
                 "engines loaded, %llu measurements started, %llu of them "
                 "given up; launches by steps gathered:%s",
                 decode_ ? "decode" : "verify", artifact_.c_str(),
                 static_cast<unsigned long long>(profile_steps_),
                 static_cast<unsigned long long>(profile_alone_measured_),
                 static_cast<unsigned long long>(profile_alone_loading_),
                 static_cast<unsigned long long>(profile_measurements_),
                 static_cast<unsigned long long>(profile_measurements_void_),
                 sizes.c_str());
      std::string times;
      for (size_t n = 1; n < flight_time_.size(); ++n) {
        if (flight_time_[n] == Clock::duration::zero()) continue;
        char text[64];
        std::snprintf(text, sizeof(text), " %zu: %.3f ms", n,
                      Milliseconds(flight_time_[n]));
        times += text;
      }
      if (!times.empty() || profile_thinks_ > 0) {
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch slots profile: a launch takes, by its "
                   "steps:%s; a context came back %.3f ms after its step "
                   "ended with the device free, on average of %llu steps; "
                   "%llu times a context did not come when it was due",
                   times.c_str(),
                   profile_thinks_ > 0 ? profile_think_ms_ / profile_thinks_
                                       : 0.0,
                   static_cast<unsigned long long>(profile_thinks_),
                   static_cast<unsigned long long>(profile_absences_));
      }
    }
    for (auto& [slots, engine] : engines_) {
      if (engine) {
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch: %llu batched %s steps of %d slots, %llu "
                   "of them with new addresses",
                   static_cast<unsigned long long>(engine->launches()),
                   decode_ ? "decode" : "verify", slots,
                   static_cast<unsigned long long>(engine->rebinds()));
      }
    }
  }

  // Runs `arrival` with the other contexts' steps that arrive with it, as
  // one launch. True when it did (the caller's stream waits for
  // arrival.done); false when the step is to run alone.
  Expected<bool> Step(Arrival& arrival) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto now = Clock::now();
    Member& member = members_[arrival.participant];
    // A step whose end was not reported (an error on its way) ends here.
    EndFlight(arrival.participant, now, /*learn=*/false);
    if (member.seen != Clock::time_point{}) {
      // The context's time from one step of this group to the next.
      const auto gap = now - member.seen;
      member.interval = gap < std::chrono::milliseconds(100) &&
                                member.interval != Clock::duration::zero()
                            ? (member.interval + gap) / 2
                            : gap;
    }
    if (member.done != Clock::time_point{} && now - member.done < kAway &&
        member.done_idle && member.done_launches == launches_) {
      // Its time from a step's end to its next step, with no launch of the
      // group on the device meanwhile: its drafting slows down several times
      // beside another context's verify. Not after it was away, or took
      // several times its usual time (a new conversation's prefill): that
      // says nothing about a round.
      const auto think = now - member.done;
      if (member.think == Clock::duration::zero() || think < 4 * member.think) {
        member.think = member.think == Clock::duration::zero()
                           ? think
                           : (3 * member.think + think) / 4;
        group_think_ = group_think_ == Clock::duration::zero()
                           ? think
                           : (7 * group_think_ + think) / 8;
        profile_think_ms_ += Milliseconds(think);
        ++profile_thinks_;
      }
    }
    member.seen = now;
    member.absent = false;
    arrival.arrived = now;
    ++profile_steps_;
    // A verify group's batched engines load once two of its contexts step,
    // when they did not as the contexts were made (a decode group's at the
    // first steps that arrive together: an engine that decodes with a
    // drafter steps here once per conversation).
    if (!decode_ && ActiveParticipants(now) >= 2) {
      Load(static_cast<int>(ActiveParticipants(now)));
    }
    if (!Batching(now)) {
      ++profile_alone_measured_;
      Launched({arrival.participant}, now);
      return false;
    }
    pending_.push_back(&arrival);
    cv_.notify_all();
    if (decode_) {
      const auto deadline = pending_.front()->arrived +
                            std::chrono::microseconds(DispatchSlotsWaitUs());
      while (arrival.outcome == 0 &&
             pending_.size() < ExpectedParticipants(Clock::now()) &&
             static_cast<int>(pending_.size()) < DispatchSlots()) {
        if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) break;
      }
    } else {
      while (arrival.outcome == 0) {
        now = Clock::now();
        const auto launch = VerifyLaunchTime(now);
        if (launch <= now) break;
        cv_.wait_until(lock, launch);
      }
    }
    if (arrival.outcome != 0) return arrival.outcome == 1;
    // This step runs the batch of the steps that arrived.
    now = Clock::now();
    std::vector<Arrival*> batch;
    batch.swap(pending_);
    if (SlotEngine::Profiled()) {
      Clock::time_point first = batch.front()->arrived;
      for (Arrival* other : batch) first = std::min(first, other->arrived);
      const double waited = Milliseconds(now - first);
      wait_ms_ += waited;
      ++waits_;
      const size_t size = std::min(batch.size(), profile_batches_.size() - 1);
      ++profile_batches_[size];
      profile_wait_ms_[size] += waited;
    }
    std::sort(batch.begin(), batch.end(), [](Arrival* a, Arrival* b) {
      return a->participant < b->participant;
    });
    SlotEngine* engine = nullptr;
    if (batch.size() >= 2) engine = EngineFor(static_cast<int>(batch.size()));
    cudaEvent_t batch_done = nullptr;
    bool batched = false;
    if (engine != nullptr) {
      std::vector<const std::vector<void*>*> inputs, outputs;
      std::vector<cudaEvent_t> ready;
      std::vector<const void*> participants;
      for (Arrival* other : batch) {
        inputs.push_back(other->inputs);
        outputs.push_back(other->outputs);
        ready.push_back(other->ready);
        participants.push_back(other->participant);
      }
      auto done =
          engine->Run(input_names_, output_names_, inputs, outputs, ready);
      if (done) {
        batched = true;
        batch_done = *done;
        Launched(participants, now);
        if (engine->last_launch_cold() && !flights_.empty()) {
          flights_.back().cold = true;
        }
      } else {
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA dispatch: a batched decode step failed (%s); the "
                   "steps run alone",
                   done.Error().Message().c_str());
      }
    } else if (batch.size() >= 2) {
      profile_alone_loading_ += batch.size();
    }
    for (Arrival* other : batch) {
      other->outcome = batched ? 1 : 2;
      other->done = batch_done;
      if (!batched) Launched({other->participant}, now);
    }
    cv_.notify_all();
    return batched;
  }

 private:
  // A context of the group.
  struct Member {
    Clock::time_point seen;      // its last step's arrival
    Clock::duration interval{};  // its time from one step to the next
    // In a verify group: when its last step ended, whether the device was
    // then free of the group's launches and how many launches there had
    // been, how long it takes from a step's end to its next step when the
    // device stays free (the round's drafting), and whether it did not come
    // when it was due (it is waited for again once it has come).
    Clock::time_point done;
    bool done_idle = false;
    uint64_t done_launches = 0;
    Clock::duration think{};
    bool in_flight = false;
    bool absent = false;
  };

  // The steps of one launch of a verify group, on the device: a batched
  // launch or one step alone.
  struct Flight {
    std::vector<const void*> members;
    Clock::time_point launched;
    // No other launch of the group overlapped it: its time is its own.
    bool exclusive = true;
    // One of an execution context's first launches: many times a launch's
    // time, and not part of the group's batched rate.
    bool cold = false;
  };

  // A context that takes longer than this to come back was away.
  static constexpr std::chrono::milliseconds kAway{250};
  // How long a context is waited for before any context's time from a
  // step's end to its next step is known.
  static constexpr std::chrono::milliseconds kFirstThink{2};
  // The contexts that stepped within this are the group's active ones.
  static constexpr std::chrono::milliseconds kActive{2000};
  // No step waits longer than this for the others, whatever was learned.
  static constexpr std::chrono::milliseconds kLongestWait{100};

  static double Milliseconds(Clock::duration time) {
    return std::chrono::duration<double, std::milli>(time).count();
  }

  // Under the lock, in a verify group: the steps of `members` are launched.
  void Launched(std::vector<const void*> members, Clock::time_point now) {
    if (decode_) return;
    Flight flight;
    flight.launched = now;
    flight.exclusive = flights_.empty();
    for (Flight& other : flights_) other.exclusive = false;
    ++launches_;
    for (const void* participant : members) {
      auto member = members_.find(participant);
      if (member != members_.end()) member->second.in_flight = true;
    }
    flight.members = std::move(members);
    flights_.push_back(std::move(flight));
  }

  // Under the lock: the launch `participant` is part of ended (the first of
  // its contexts to say so ends it for all of them).
  void EndFlight(const void* participant, Clock::time_point now, bool learn) {
    for (auto flight = flights_.begin(); flight != flights_.end(); ++flight) {
      if (std::find(flight->members.begin(), flight->members.end(),
                    participant) == flight->members.end()) {
        continue;
      }
      const size_t steps = flight->members.size();
      if (flight->cold) {
        // What it took beyond a launch's time does not count against the
        // batched rate being measured.
        const auto usual = steps < flight_time_.size()
                               ? flight_time_[steps]
                               : Clock::duration::zero();
        if (phase_ == Phase::kMeasureBatched &&
            flight->launched > phase_start_) {
          phase_start_ += std::max(now - flight->launched - usual,
                                   Clock::duration::zero());
        }
      } else if (learn && flight->exclusive && steps < flight_time_.size()) {
        // For the profile. The shortest time seen, rising slowly: a launch
        // that shared the device with another engine's prefill took longer
        // than its own.
        const auto time = now - flight->launched;
        auto& learned = flight_time_[steps];
        learned = learned == Clock::duration::zero() || time < learned
                      ? time
                      : learned + (time - learned) / 16;
      }
      const std::vector<const void*> members = std::move(flight->members);
      flights_.erase(flight);
      if (flights_.empty()) free_since_ = now;
      for (const void* other : members) {
        auto member = members_.find(other);
        if (member == members_.end()) continue;
        member->second.in_flight = false;
        member->second.done = learn ? now : Clock::time_point{};
        member->second.done_idle = flights_.empty();
        member->second.done_launches = launches_;
      }
      cv_.notify_all();
      return;
    }
  }

  // Under the lock, in a verify group: when the pending steps launch.
  //
  // The engines of a process reach their verifies when their rounds'
  // drafting is done, each at its own time, and the device runs one launch
  // after the other: launched as they come, the verifies queue, every one
  // reads all the weights, and a context's drafting steps wait behind the
  // other contexts' verifies, one verify per step. So the group keeps its
  // contexts in step:
  //  - While a launch of the group is on the device, the steps that arrive
  //    gather (they would only queue behind it), and launch together when it
  //    ends.
  //  - With the device free, the launch waits for the contexts that are due:
  //    those whose step ended lately come back after their drafting, which
  //    takes about as long every round (Member::think, learned from the
  //    rounds with the device free). Their drafting runs unhindered
  //    meanwhile, and the next launch takes every context's step.
  // A context that does not come by its time, and what coming late may
  // cost, is not waited for until it has come again (its conversation ended,
  // or it is in a prefill): a step never waits for a context that is not
  // coming more than once. Where the contexts' own work between two verifies
  // outweighs the verify, waiting for the slowest costs more than the
  // launches save: Batching() measures that and runs the steps alone.
  Clock::time_point VerifyLaunchTime(Clock::time_point now) {
    // No more steps than the largest batched engine loaded takes.
    if (pending_.size() >= static_cast<size_t>(loaded_slots_)) return now;
    Clock::time_point first = pending_.front()->arrived;
    for (const Arrival* other : pending_) {
      first = std::min(first, other->arrived);
    }
    // A launch's end wakes the steps; the limit is for an end that is never
    // reported.
    if (!flights_.empty()) return first + kLongestWait;
    // How late a context may come: half the time of the launch without it
    // (half its own time again at least). That launch binds the batched
    // engine of one slot less to another set of contexts nearly every time
    // (its CUDA graph is captured again, about as long as the launch takes),
    // and the context left behind loses most of a round.
    const size_t steps = std::min(pending_.size(), flight_time_.size() - 1);
    const Clock::duration late = std::max<Clock::duration>(
        flight_time_[steps] / 2, std::chrono::milliseconds(1));
    Clock::time_point launch = now;
    for (auto& [participant, member] : members_) {
      if (member.absent || member.done == Clock::time_point{} ||
          now - member.done >= kAway ||
          std::find_if(pending_.begin(), pending_.end(),
                       [participant = participant](const Arrival* other) {
                         return other->participant == participant;
                       }) != pending_.end()) {
        continue;
      }
      // A context that has no time of its own yet takes the others'.
      const auto think = member.think != Clock::duration::zero()
                             ? member.think
                             : group_think_ != Clock::duration::zero()
                                   ? group_think_
                                   : Clock::duration(kFirstThink);
      auto until = member.done + think + std::max(late, think / 2);
      if (DispatchSlotsVerifyWaitUs() >= 0) {
        until = std::min(until, std::max(first, free_since_) +
                                    std::chrono::microseconds(
                                        DispatchSlotsVerifyWaitUs()));
      }
      if (until <= now) {
        member.absent = true;
        ++profile_absences_;
        continue;
      }
      launch = std::max(launch, until);
    }
    return std::min(launch, first + kLongestWait);
  }

  // Whether this arrival is batched (under the lock). Batched steps win
  // where the device bounds the step; where each context's host work does
  // (E2B: a step's device time is below the host's work per token), the
  // contexts wait for the slowest one and their own steps, overlapping on the
  // device, go faster. So the group measures: the steps per second of all
  // its contexts alone, then batched, each over 1.5 s after 0.5 s to settle
  // (the contexts fall in step, or out of it), and batches when that is
  // faster: by 2% to start batching, by anything to go on. Alone comes first
  // because it is what the engines do without the group, so the measurement
  // costs nothing where batching wins; where it loses by 15% and more, the
  // batched part ends after 1 s. The decision is kept per number of active
  // contexts (the ones that stepped in the last 2 s: a context between two
  // conversations comes and goes, and the count of a moment changes every
  // few milliseconds), for 30 s at first and twice as long each time a
  // measurement confirms it, up to 8 minutes.
  // A measurement during which the count changes is given up, and what the
  // first launches of an execution context take beyond a launch's time is
  // left out of one. Either way every step's outputs are the same.
  bool Batching(Clock::time_point now) {
    // Once the batched engines are loaded (they load in the background and
    // the steps run alone meanwhile).
    if (!DispatchSlotsProbe() || loaded_slots_ < 2) return true;
    const size_t active =
        std::min(ActiveParticipants(now), decisions_by_active_.size() - 1);
    if (active < 2) return true;
    Decision& decision = decisions_by_active_[active];
    if (phase_ != Phase::kHold && active != measured_active_) {
      phase_ = Phase::kHold;
      ++profile_measurements_void_;
    }
    constexpr auto kSettle = std::chrono::milliseconds(500);
    constexpr auto kMeasure = std::chrono::milliseconds(2000);
    constexpr auto kEarly = std::chrono::milliseconds(1500);
    constexpr auto kHold = std::chrono::seconds(30);
    constexpr auto kLongestHold = std::chrono::seconds(480);
    if (phase_ == Phase::kHold) {
      if (decision.known && now < decision.until) return !decision.alone;
      measured_active_ = active;
      StartPhase(Phase::kMeasureAlone, now);
      return false;
    }
    const auto elapsed = now - phase_start_;
    if (elapsed >= kSettle) ++phase_steps_;
    const double rate =
        elapsed > kSettle
            ? phase_steps_ /
                  std::chrono::duration<double>(elapsed - kSettle).count()
            : 0.0;
    if (phase_ == Phase::kMeasureAlone) {
      if (elapsed < kMeasure) return false;
      alone_rate_ = rate;
      StartPhase(Phase::kMeasureBatched, now);
      return true;
    }
    if (elapsed < kMeasure &&
        !(elapsed >= kEarly && rate < alone_rate_ * 0.85)) {
      return true;
    }
    const bool was_batched = decision.known && !decision.alone;
    const bool alone = !(rate > alone_rate_ * (was_batched ? 1.0 : 1.02));
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch: %zu contexts step %.0f times per second "
               "batched, %.0f alone: %s",
               active, rate, alone_rate_, alone ? "alone" : "batched");
    ++decisions_;
    alone_decisions_ += alone ? 1 : 0;
    decision.hold = decision.known && decision.alone == alone
                        ? std::min<Clock::duration>(2 * decision.hold,
                                                    kLongestHold)
                        : Clock::duration(kHold);
    decision.known = true;
    decision.alone = alone;
    decision.until = now + decision.hold;
    phase_ = Phase::kHold;
    return !alone;
  }

  // kHold: no measurement under way (the decisions kept are followed).
  enum class Phase { kMeasureAlone, kMeasureBatched, kHold };

  // What a measurement decided for a number of active contexts, and until
  // when it holds.
  struct Decision {
    bool known = false;
    bool alone = false;
    Clock::duration hold{};
    Clock::time_point until;
  };

  void StartPhase(Phase phase, Clock::time_point now) {
    phase_ = phase;
    phase_start_ = now;
    phase_steps_ = 0;
    if (phase == Phase::kMeasureAlone) ++profile_measurements_;
  }

  // The contexts a batch of decode steps waits for: those whose next step of
  // this group is due, by their time from step to step (within twice it
  // since their last one). A context that steps here now and then
  // (speculative decoding's plain steps between its rounds, or one
  // prefilling) is not waited for.
  size_t ExpectedParticipants(Clock::time_point now) const {
    size_t expected = 0;
    for (const auto& [participant, member] : members_) {
      if (member.interval == Clock::duration::zero()) continue;
      const auto since = now - member.seen;
      if (since < std::chrono::milliseconds(50) &&
          since < 2 * member.interval) {
        ++expected;
      }
    }
    return expected;
  }

  // The contexts that stepped in the last 2 s.
  size_t ActiveParticipants(Clock::time_point now) const {
    size_t active = 0;
    for (const auto& [participant, member] : members_) {
      if (member.seen != Clock::time_point{} && now - member.seen < kActive) {
        ++active;
      }
    }
    return active;
  }

  // Under the lock: has the loader thread load the batched engines of 2 to
  // `contexts` slots (DispatchSlots() at most), so that no step waits for
  // one to load. The steps run alone meanwhile, and the measurements
  // (Batching) start with the first engine loaded.
  void Load(int contexts) {
    contexts = std::min(contexts, DispatchSlots());
    if (contexts <= wanted_slots_) return;
    wanted_slots_ = contexts;
    if (!loader_.joinable()) {
      int device = 0;
      cudaGetDevice(&device);
      loader_ = std::thread([this, device] { LoadEngines(device); });
    }
    cv_.notify_all();
  }

  // The batched engine of `slots` slots, under the lock; null while it
  // loads (the steps run alone meanwhile).
  SlotEngine* EngineFor(int slots) {
    Load(decode_ ? DispatchSlots() : slots);
    if (slots > loaded_slots_) return nullptr;
    auto it = engines_.find(slots);
    return it == engines_.end() ? nullptr : it->second.get();
  }

  // The loader thread: the engines asked for (Load), opened without the
  // lock and put in place under it.
  void LoadEngines(int device) {
    cudaSetDevice(device);
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stopping_) {
      if (wanted_slots_ <= built_slots_) {
        cv_.wait(lock);
        continue;
      }
      const int contexts = wanted_slots_;
      for (int slots = 2; slots <= contexts && !stopping_; ++slots) {
        if (engines_.find(slots) == engines_.end()) {
          lock.unlock();
          auto opened = SlotEngine::Open(
              litert::nvidia::SlotArtifactPath(artifact_, slots), slots,
              /*recover=*/false);
          lock.lock();
          if (opened) {
            engines_[slots] = std::move(*opened);
          } else {
            LITERT_LOG(LITERT_WARNING,
                       "NVIDIA dispatch: no batched engine of %d slots: %s",
                       slots, opened.Error().Message().c_str());
            engines_[slots] = nullptr;
          }
        }
        // Usable from here on, the larger ones as they come.
        loaded_slots_ = std::max(loaded_slots_, slots);
      }
      built_slots_ = std::max(built_slots_, contexts);
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::string artifact_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::unordered_map<const void*, Member> members_;
  std::vector<Arrival*> pending_;
  // A verify group's launches on the device, the time of a launch by its
  // steps, and its contexts' time from a step's end to their next step.
  std::vector<Flight> flights_;
  std::array<Clock::duration, 9> flight_time_ = {};
  Clock::duration group_think_{};
  uint64_t launches_ = 0;
  // Since when the device is free of the group's launches.
  Clock::time_point free_since_;
  std::map<int, std::unique_ptr<SlotEngine>> engines_;
  std::thread loader_;
  // Under mutex_: the engines (2 to that many slots) asked for, the ones
  // the loader is done with, and the ones the steps can use.
  int wanted_slots_ = 0;
  int built_slots_ = 0;
  int loaded_slots_ = 0;
  bool stopping_ = false;
  double wait_ms_ = 0.0;
  uint64_t waits_ = 0;
  // LITERT_NVIDIA_DISPATCH_SLOTS_PROFILE: the steps that arrived, the ones
  // that ran alone and why, the launches by the steps they gathered (one: a
  // step no other joined in time) with their waits.
  uint64_t profile_steps_ = 0;
  uint64_t profile_alone_measured_ = 0;
  uint64_t profile_alone_loading_ = 0;
  uint64_t profile_measurements_ = 0;
  uint64_t profile_measurements_void_ = 0;
  uint64_t profile_absences_ = 0;
  double profile_think_ms_ = 0.0;
  uint64_t profile_thinks_ = 0;
  std::array<uint64_t, 9> profile_batches_ = {};
  std::array<double, 9> profile_wait_ms_ = {};
  bool decode_ = true;
  // Batching(): the measurement under way and the decisions kept, by the
  // number of active contexts.
  Phase phase_ = Phase::kHold;
  Clock::time_point phase_start_;
  uint64_t phase_steps_ = 0;
  size_t measured_active_ = 0;
  double alone_rate_ = 0.0;
  std::array<Decision, 9> decisions_by_active_ = {};
  uint64_t decisions_ = 0;
  uint64_t alone_decisions_ = 0;
};

// --- Decode slots stepped by the runtime (decode_slots_c_api.h) -------------
//
// One decode engine and several sequences: each sequence is a slot with tensor
// buffers of its own, bound once by an invocation that runs nothing, and the
// runtime says at every step which slots take part. A step of several slots is
// one launch of the batched engine of that many slots (SlotEngine, the
// artifacts the slot groups above use), a step of one slot a launch of the
// decode engine on that slot's buffers. Nothing here waits for a slot, meets
// another context or measures: when a step launches and with whom is the
// runtime's decision.

// What a decode slots handle and the decode context its slots are bound in
// share. Either may go first.
struct DecodeSlotsState {
  // Held by every call on the handle and, once a slot is bound in it, by
  // every invocation of the decode context: a step drives that context's
  // stream and engine from the thread that asks for it.
  std::mutex mutex;
  // The decode context (null: none yet, or gone): set when it binds its
  // first slot, cleared by its destructor.
  LiteRtDispatchInvocationContext context = nullptr;
  // The decode context is gone (its destructor says so): the handle's slots
  // were that context's, and no other context takes them.
  bool context_gone = false;
  // The handle was destroyed (the context may outlive it).
  std::atomic<bool> destroyed{false};
  // Prepare was called under LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=strict.
  bool strict_capture = false;
  litert::nvidia::DecodeSlotBindings bindings;
  // The decode context's function, its AOT artifact (the batched engines lie
  // beside it) and its inputs' and outputs' names.
  std::string function_name;
  std::string artifact;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  // The batched engines LiteRtDispatchNvidiaDecodeSlotsPrepare loaded, by
  // their slots.
  std::map<int, std::unique_ptr<SlotEngine>> engines;
  // The steps so far, by the slots they took.
  std::array<uint64_t, litert::nvidia::kMaxDecodeSlots + 1> steps = {};
  // A step's slots, as SlotEngine::Run takes them (kept between steps).
  std::vector<const std::vector<void*>*> step_inputs;
  std::vector<const std::vector<void*>*> step_outputs;
};

// LiteRtDispatchNvidiaDecodeSlotsBindNext: the slot that the calling thread's
// next invocation of a decode step binds.
struct ArmedDecodeSlot {
  std::shared_ptr<DecodeSlotsState> slots;
  int32_t slot = -1;
};

ArmedDecodeSlot& ThreadArmedDecodeSlot() {
  thread_local ArmedDecodeSlot armed;
  return armed;
}

// A decode slots handle (decode_slots_c_api.h).
struct LiteRtDispatchNvidiaDecodeSlotsT {
  std::shared_ptr<DecodeSlotsState> state =
      std::make_shared<DecodeSlotsState>();
};

// What a handle's slots ran, as the handle or its decode context goes (once:
// the counts start over): the launches by the slots they took, and each
// batched engine's launches as a slot group reports its own.
void LogDecodeSlots(DecodeSlotsState& state) {
  uint64_t total = 0;
  std::string sizes;
  for (size_t count = 1; count < state.steps.size(); ++count) {
    if (state.steps[count] == 0) continue;
    total += state.steps[count];
    char text[48];
    std::snprintf(text, sizeof(text), " %zu: %llu", count,
                  static_cast<unsigned long long>(state.steps[count]));
    sizes += text;
  }
  if (total > 0) {
    state.steps = {};
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch decode slots of %s: %llu launches for %d slots "
               "bound; launches by the slots they took:%s",
               state.function_name.c_str(),
               static_cast<unsigned long long>(total),
               state.bindings.bound_count(), sizes.c_str());
  }
  for (const auto& [count, engine] : state.engines) {
    if (engine == nullptr) continue;
    if (total == 0 && engine->launches() == 0 && engine->rebinds() == 0 &&
        !engine->recovered_from_capture_failure()) {
      continue;
    }
    const char* graph_note =
        engine->recovered_from_capture_failure()
            ? " (ran without CUDA graphs after a failed capture)"
            : (!engine->graph_capture() ? " (without CUDA graph capture)" : "");
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch: %llu batched decode steps of %d slots, %llu "
               "of them with new addresses%s",
               static_cast<unsigned long long>(engine->launches()), count,
               static_cast<unsigned long long>(engine->rebinds()), graph_note);
  }
}

class LiteRtDispatchInvocationContextT {
 public:
  static Expected<std::unique_ptr<LiteRtDispatchInvocationContextT>> Create(
      const LiteRtRuntimeContext* runtime_context,
      LiteRtDispatchDeviceContext device_context,
      LiteRtDispatchExecutableType exec_type,
      const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
      int num_inputs, int num_outputs) {
    if (runtime_context == nullptr || device_context == nullptr ||
        exec_bytecode_buffer == nullptr ||
        exec_bytecode_buffer->base_addr == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null dispatch invocation input");
    }
    const litert::nvidia::MemoryProfiler memory_profiler("dispatch");
    const uint8_t* bytecode_data = nullptr;
    size_t bytecode_size = 0;
    std::unique_ptr<MappedAotArtifact> aot_artifact;
    if (exec_type == kLiteRtDispatchExecutableTypeJitHandle) {
      const auto* jit_executable =
          static_cast<const litert::nvidia::TensorRtJitExecutable*>(
              exec_bytecode_buffer->base_addr);
      if (jit_executable->magic !=
              litert::nvidia::kTensorRtJitExecutableMagic ||
          jit_executable->version !=
              litert::nvidia::kTensorRtJitExecutableVersion ||
          jit_executable->reserved != 0 ||
          jit_executable->bytecode_data == nullptr ||
          jit_executable->bytecode_size == 0 ||
          jit_executable->bytecode_size > std::numeric_limits<size_t>::max()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid NVIDIA TensorRT JIT executable handle");
      }
      bytecode_data =
          static_cast<const uint8_t*>(jit_executable->bytecode_data);
      bytecode_size = static_cast<size_t>(jit_executable->bytecode_size);
      memory_profiler.Log("jit_handle_resolved", function_name);
    } else if (exec_type == kLiteRtDispatchExecutableTypeMlModel) {
      const auto* base =
          static_cast<const uint8_t*>(exec_bytecode_buffer->base_addr);
      if (exec_bytecode_buffer->offset >
          std::numeric_limits<size_t>::max() - exec_bytecode_buffer->size) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bytecode range overflows");
      }
      bytecode_data = base + exec_bytecode_buffer->offset;
      bytecode_size = exec_bytecode_buffer->size;
    } else {
      return Error(kLiteRtStatusErrorUnsupported,
                   "NVIDIA dispatch expects TensorRT bytecode or JIT handle");
    }
    LITERT_ASSIGN_OR_RETURN(auto aot_locator,
                            litert::nvidia::TryParseTensorRtAotLocator(
                                bytecode_data, bytecode_size));
    if (device_context->aot_residency() && !aot_locator.has_value()) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES requires "
                   "persistent AOT artifacts for every engine");
    }
    if (aot_locator.has_value()) {
      memory_profiler.Log("aot_artifact_map_begin", function_name);
      LITERT_ASSIGN_OR_RETURN(aot_artifact,
                              MappedAotArtifact::Open(*aot_locator));
      bytecode_data = aot_artifact->data();
      bytecode_size = aot_artifact->size();
      LITERT_LOG(
          LITERT_INFO,
          "NVIDIA dispatch mapped TensorRT AOT artifact for %s "
          "(bytes=%zu validation=%s path=%s)",
          function_name == nullptr ? "<null>" : function_name, bytecode_size,
          litert::nvidia::AotArtifactValidationName(aot_artifact->validation()),
          aot_locator->path.c_str());
      const char* validation_phase = "aot_artifact_validated";
      if (aot_artifact->validation() ==
          litert::nvidia::AotArtifactValidation::kTrustedFileIdentity) {
        validation_phase = "aot_artifact_validation_trusted";
      } else if (aot_artifact->validation() ==
                 litert::nvidia::AotArtifactValidation::kProcessCache) {
        validation_phase = "aot_artifact_validation_reused";
      }
      memory_profiler.Log(validation_phase, function_name);
    }
    LITERT_ASSIGN_OR_RETURN(auto bytecode,
                            litert::nvidia::ParseTensorRtBytecode(
                                bytecode_data, bytecode_size, function_name));
    if (function_name != nullptr && !bytecode.function_name.empty() &&
        bytecode.function_name != function_name) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT bytecode function name does not match call info");
    }
    if (num_inputs < 0 || num_outputs < 0 ||
        static_cast<size_t>(num_inputs) != bytecode.input_names.size() ||
        static_cast<size_t>(num_outputs) != bytecode.output_names.size()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "LiteRT dispatch IO count does not match TensorRT engine");
    }

    const std::optional<uint64_t> variant_key =
        device_context->aot_residency() == nullptr && aot_locator.has_value()
            ? PlanVariantKey(bytecode)
            : std::nullopt;
    auto context = std::unique_ptr<LiteRtDispatchInvocationContextT>(
        new LiteRtDispatchInvocationContextT(runtime_context, device_context,
                                             std::move(bytecode)));
    if (aot_locator.has_value()) {
      context->aot_fingerprint_ = aot_locator->fingerprint;
      context->aot_path_ = aot_locator->path;
    }
    if (variant_key.has_value()) {
      LITERT_RETURN_IF_ERROR(context->InitializeVariant(
          device_context->VariantResidency(*variant_key),
          std::move(*aot_locator)));
    } else if (context->aot_residency_) {
      context->aot_locator_ = std::move(aot_locator);
      std::lock_guard<std::mutex> lock(context->aot_residency_->mutex);
      if (auto* active = context->aot_residency_->active) {
        LITERT_RETURN_IF_ERROR(active->EvictAotEngine());
        context->aot_residency_->active = nullptr;
      }
      // Locations and aliases are properties of the built engine, even for
      // stripped plans before refit. Probe them without creating a context or
      // uploading refit/external-head weights, then release the probe engine.
      LITERT_RETURN_IF_ERROR(context->ProbeAotIoMetadata());
    } else {
      LITERT_RETURN_IF_ERROR(context->Initialize());
    }
    if (aot_artifact) {
      // Eager contexts have consumed the serialized data. Lazy contexts keep
      // an owning locator and reopen its validated artifact before execution.
      context->DetachSerializedBacking();
      aot_artifact.reset();
      memory_profiler.Log("aot_artifact_unmapped", function_name);
    }
    // TensorRT-RTX owns its deserialized engine and the external head has
    // copied packed weights and scales to CUDA memory. Serialized-model
    // bytecode can therefore release clean file-backed pages. JIT-handle
    // bytecode remains owned by the compiler result for handle validity.
    if (exec_type == kLiteRtDispatchExecutableTypeMlModel) {
      DropFileBackedBytecodePages(*exec_bytecode_buffer);
    }
    return context;
  }

  ~LiteRtDispatchInvocationContextT() {
    if (device_context_ != nullptr) {
      device_context_->UnregisterInvocationArenaInfo(this);
    }
    if (std::shared_ptr<DecodeSlotsState> slots = DecodeSlots()) {
      // No step of the handle's slots runs on this context from here on, so
      // the batched engines go with it, as a slot group's go with its last
      // context: while the runtime that loaded them is still there. The
      // handle's slots were bound to this context's buffers: they are no
      // other context's.
      std::lock_guard<std::mutex> lock(slots->mutex);
      if (slots->context == this) {
        slots->context = nullptr;
        slots->context_gone = true;
        LogDecodeSlots(*slots);
        slots->engines.clear();
      }
    }
    ForgetTokenTableWaiter(this);
    InvocationStreams::Get().Forget(this);
    StepAheadRegistry::Get().Clear(this);
    if (slot_group_) {
      slot_group_->Leave(this);
      slot_group_.reset();
    }
    if (slot_context_counted_) DecodeSlotGroup::Contexts(aot_path_, -1);
    if (slot_ready_ != nullptr) cudaEventDestroy(slot_ready_);
    if (aot_residency_) {
      std::lock_guard<std::mutex> lock(aot_residency_->mutex);
      if (aot_residency_->active == this) {
        aot_residency_->active = nullptr;
      }
      SynchronizeForCleanup();
      ReleaseExecutionResources(/*save_runtime_cache=*/SavesRuntimeCache());
      if (layer_profiler_) {
        layer_profiler_->Dump(bytecode_.function_name);
      }
      return;
    }
    SynchronizeForCleanup();
    SaveRuntimeCache();
    LogOwnGraphUse();
    DestroyStepFeed();
    DestroyDraftFeed();
    DestroyOwnGraphs();
    DestroyBoundsMaskSlots();
    DestroyBoolMaskStaging();
    DestroyZeroCopyStaging();
    // Tear down TensorRT execution/runtime objects before destroying the CUDA
    // streams they were enqueued or captured on (mirroring
    // ReleaseExecutionResources).
    execution_context_.reset();
    runtime_config_.reset();
    runtime_cache_.reset();
    if (decode_slots_arena_ != nullptr) {
      cudaFree(decode_slots_arena_);
      decode_slots_arena_ = nullptr;
    }
    DestroyExternalHeadResources();
    for (cudaStream_t aux_stream : aux_streams_) {
      cudaStreamDestroy(aux_stream);
    }
    aux_streams_.clear();
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    weight_mapping_.reset();
    engine_.reset();
    runtime_.reset();
    weight_memory_table_ = nullptr;
    weight_memory_.reset();
    if (layer_profiler_) {
      layer_profiler_->Dump(bytecode_.function_name);
    }
  }

  void LogOwnGraphUse() const {
    if (own_graph_captures_ == 0 && own_graph_direct_ == 0) {
      return;
    }
    int64_t replays = 0;
    for (const auto& graph : own_graphs_) {
      replays += graph.replays;
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s step graphs: %lld captures, %lld replays, "
               "%lld direct steps%s",
               bytecode_.function_name.c_str(),
               static_cast<long long>(own_graph_captures_),
               static_cast<long long>(replays),
               static_cast<long long>(own_graph_direct_),
               own_graph_enabled_ ? "" : " (capture gave up)");
  }

  Expected<LiteRtTensorBufferRequirements> GetInputRequirements(
      int index, const LiteRtRankedTensorType& tensor_type) const {
    if (index < 0 ||
        static_cast<size_t>(index) >= bytecode_.input_names.size()) {
      return Error(kLiteRtStatusErrorIndexOOB, "Input index out of bounds");
    }
    LITERT_ASSIGN_OR_RETURN(
        const bool prefer_cuda,
        PrefersCudaTensorBuffer(bytecode_.input_names[index]));
    LITERT_ASSIGN_OR_RETURN(
        const bool half_storage,
        StoredAsHalf(bytecode_.input_names[index], tensor_type));
    return TensorBufferRequirements(
        runtime_context_, tensor_type, prefer_cuda,
        litert::nvidia::IsTransposedValueCacheTensor(
            bytecode_.input_names[index]),
        half_storage);
  }

  Expected<LiteRtTensorBufferRequirements> GetOutputRequirements(
      int index, const LiteRtRankedTensorType& tensor_type) const {
    if (index < 0 ||
        static_cast<size_t>(index) >= bytecode_.output_names.size()) {
      return Error(kLiteRtStatusErrorIndexOOB, "Output index out of bounds");
    }
    if (bytecode_.output_names[index].empty()) {
      return TensorBufferRequirements(runtime_context_, tensor_type,
                                      /*prefer_cuda=*/true);
    }
    LITERT_ASSIGN_OR_RETURN(
        const bool prefer_cuda,
        PrefersCudaTensorBuffer(bytecode_.output_names[index]));
    LITERT_ASSIGN_OR_RETURN(
        const bool half_storage,
        StoredAsHalf(bytecode_.output_names[index], tensor_type));
    return TensorBufferRequirements(
        runtime_context_, tensor_type, prefer_cuda,
        litert::nvidia::IsTransposedValueCacheTensor(
            bytecode_.output_names[index]),
        half_storage);
  }

  Expected<void> AttachInput(int index, LiteRtTensorBufferHandle handle) {
    if (index < 0 || static_cast<size_t>(index) >= input_handles_.size()) {
      return Error(kLiteRtStatusErrorIndexOOB, "Input index out of bounds");
    }
    if (handle == 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Cannot attach null input tensor buffer handle");
    }
    LITERT_ASSIGN_OR_RETURN(auto* record, device_context_->GetRecord(handle));
    const bool transposed = litert::nvidia::IsTransposedValueCacheTensor(
        bytecode_.input_names[index]);
    if (!(transposed ? record->transposed_value_cache_layout
                     : record->dense_layout)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Input tensor-buffer layout does not match NVIDIA engine: " +
                       bytecode_.input_names[index]);
    }
    const size_t required_bytes =
        ExpectedEngineTensorBytes(bytecode_.input_names[index]);
    if (!litert::nvidia::TensorBufferRecordFitsEngineTensor(record->size,
                                                            required_bytes)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   litert::nvidia::FormatUndersizedTensorBufferError(
                       "Input", bytecode_.input_names[index], record->size,
                       required_bytes));
    }
    input_handles_[index] = handle;
    return {};
  }

  Expected<void> AttachOutput(int index, LiteRtTensorBufferHandle handle) {
    if (index < 0 || static_cast<size_t>(index) >= output_handles_.size()) {
      return Error(kLiteRtStatusErrorIndexOOB, "Output index out of bounds");
    }
    if (handle == 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Cannot attach null output tensor buffer handle");
    }
    LITERT_ASSIGN_OR_RETURN(auto* record, device_context_->GetRecord(handle));
    const bool transposed = litert::nvidia::IsTransposedValueCacheTensor(
        bytecode_.output_names[index]);
    if (!(transposed ? record->transposed_value_cache_layout
                     : record->dense_layout)) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          "Output tensor-buffer layout does not match NVIDIA engine: " +
              bytecode_.output_names[index]);
    }
    const size_t required_bytes =
        ExpectedEngineTensorBytes(bytecode_.output_names[index]);
    if (!litert::nvidia::TensorBufferRecordFitsEngineTensor(record->size,
                                                            required_bytes)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   litert::nvidia::FormatUndersizedTensorBufferError(
                       "Output", bytecode_.output_names[index], record->size,
                       required_bytes));
    }
    output_handles_[index] = handle;
    return {};
  }

  Expected<void> DetachInput(int index, LiteRtTensorBufferHandle handle) {
    if (index < 0 || static_cast<size_t>(index) >= input_handles_.size()) {
      return Error(kLiteRtStatusErrorIndexOOB, "Input index out of bounds");
    }
    // A step of a decode slot binds this context's addresses too.
    const std::shared_ptr<DecodeSlotsState> decode_slots = DecodeSlots();
    std::unique_lock<std::mutex> decode_slots_lock;
    if (decode_slots) {
      decode_slots_lock = std::unique_lock<std::mutex>(decode_slots->mutex);
    }
    if (input_handles_[index] == handle) {
      input_handles_[index] = 0;
      bound_input_ptrs_[index] = nullptr;
    }
    return {};
  }

  Expected<void> DetachOutput(int index, LiteRtTensorBufferHandle handle) {
    if (index < 0 || static_cast<size_t>(index) >= output_handles_.size()) {
      return Error(kLiteRtStatusErrorIndexOOB, "Output index out of bounds");
    }
    const std::shared_ptr<DecodeSlotsState> decode_slots = DecodeSlots();
    std::unique_lock<std::mutex> decode_slots_lock;
    if (decode_slots) {
      decode_slots_lock = std::unique_lock<std::mutex>(decode_slots->mutex);
    }
    if (output_handles_[index] == handle) {
      output_handles_[index] = 0;
      bound_output_ptrs_[index] = nullptr;
    }
    return {};
  }

  Expected<void> Invoke() {
    if (auto moe_session = device_context_->moe_stream_session()) {
      LITERT_RETURN_IF_ERROR(moe_session->CheckStatus());
    }
    // Once a slot of a decode slots handle is bound in this context
    // (decode_slots_c_api.h), the handle's steps run on this context's stream
    // and engine from the threads that ask for them: an invocation holds the
    // handle's lock. An armed thread's invocation of a decode step binds a
    // slot and runs nothing.
    std::shared_ptr<DecodeSlotsState> decode_slots = DecodeSlots();
    int32_t bind_slot = -1;
    if (ArmedDecodeSlot& armed = ThreadArmedDecodeSlot();
        armed.slots != nullptr && bytecode_.step_feed.has_value()) {
      decode_slots = std::move(armed.slots);
      bind_slot = armed.slot;
      armed = ArmedDecodeSlot{};
    }
    std::unique_lock<std::mutex> decode_slots_lock;
    if (decode_slots) {
      decode_slots_lock = std::unique_lock<std::mutex>(decode_slots->mutex);
    }
    if (bind_slot >= 0) return BindDecodeSlot(decode_slots, bind_slot);
    std::unique_lock<std::mutex> residency_lock;
    if (aot_residency_) {
      // Hold through completion, not just engine selection: another thread
      // must not evict this engine or reuse its activation arena mid-enqueue.
      residency_lock = std::unique_lock<std::mutex>(aot_residency_->mutex);
      LITERT_RETURN_IF_ERROR(EnsureAotEngineResident());
    }
    if (execution_context_ == nullptr) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "TensorRT execution context is not initialized");
    }
    if (noted_thread_ != std::this_thread::get_id() ||
        noted_stream_ != stream_) {
      noted_thread_ = std::this_thread::get_id();
      noted_stream_ = stream_;
      InvocationStreams::Get().Note(this, stream_);
    }
    const bool memory_profile =
        memory_profiler_.enabled() && invocation_count_ == 0;
    ++invocation_count_;
    // This context's invocations in a row on its device, this one included.
    consecutive_invocations_ =
        device_context_->InvokedAgain(this) ? consecutive_invocations_ + 1 : 1;
    // The budget the host told before this invocation is this invocation's,
    // whether or not its step feed launches anything.
    if (bytecode_.step_feed.has_value()) {
      step_budget_ = StepFeedBudget().exchange(UINT32_MAX);
    }
    if (memory_profile) {
      memory_profiler_.Log("invoke_begin", bytecode_.function_name.c_str());
    }
    const bool profile = DispatchProfilingEnabled();
    if (profile) {
      LITERT_RETURN_IF_ERROR(invocation_profiler_.Begin(stream_));
    }
    if (feed_.pending) {
      // The runtime may have registered the token table since.
      LITERT_RETURN_IF_ERROR(InitStepFeed());
    }
    if (feed_.in_flight != 0 && feed_.yielded) {
      // Another context ran since the steps ahead (their ring rows went
      // back for it): they are stale whatever the host's inputs say. Not a
      // miss of the feed's own.
      feed_.yielded = false;
      LITERT_RETURN_IF_ERROR(DropStepsAhead());
    }
    if (feed_.in_flight != 0) {
      // Steps ran ahead of this call. The host's inputs for it must be the
      // ones the oldest used (its mirrors are complete once its feed's event
      // is); then it is this step. Otherwise every step ahead ran for
      // nothing: the real step below overwrites their logits and cache rows.
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaEventSynchronize(feed_.slots[feed_.head].feed_done),
                 "cudaEventSynchronize step feed"));
      LITERT_ASSIGN_OR_RETURN(const bool matched, VerifyStepFeedInputs());
      if (matched) {
        const double host_gap_ms =
            feed_.returned_valid
                ? std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - feed_.returned)
                      .count()
                : 0.0;
        const StepFeedSlot& taken = feed_.slots[feed_.head];
        const cudaEvent_t taken_feed = taken.feed_done;
        const cudaEvent_t taken_step = taken.step_done;
        DispatchProfileMetrics ahead_metrics;
        LITERT_RETURN_IF_ERROR(TakeStepAhead(ahead_metrics, profile));
        if (profile) {
          float ahead_gpu_ms = 0.0f;
          cudaEventElapsedTime(&ahead_gpu_ms, taken_feed, taken_step);
          LITERT_LOG(LITERT_INFO,
                     "NVIDIA dispatch profile function=%s step_ahead=1 "
                     "host_between_ms=%.3f cpu_sync_ms=%.3f ahead_gpu_ms=%.3f",
                     bytecode_.function_name.c_str(), host_gap_ms,
                     ahead_metrics.cpu_sync_ms, ahead_gpu_ms);
        }
        feed_.returned = std::chrono::steady_clock::now();
        feed_.returned_valid = true;
        if (auto moe_session = device_context_->moe_stream_session()) {
          LITERT_RETURN_IF_ERROR(moe_session->CheckStatus());
        }
        return {};
      }
      LITERT_RETURN_IF_ERROR(DropStepsAhead());
      ++feed_.misses;
      const uint64_t steps = feed_.hits + feed_.misses;
      if (StepFeedForcedMissEvery() == 0 &&
          ((feed_.misses >= kStepFeedMaxMisses && feed_.hits < feed_.misses) ||
           (steps >= kStepFeedMissWindow &&
            feed_.misses * 100 > steps * kStepFeedMissPercent))) {
        feed_.stopped = true;
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch %s: the step feed stops after %llu of "
                   "%llu steps whose inputs the host did not confirm",
                   bytecode_.function_name.c_str(),
                   static_cast<unsigned long long>(feed_.misses),
                   static_cast<unsigned long long>(steps));
      }
    }
    if (draft_.chain.in_flight() > 0) {
      // One or more drafter steps ran ahead (DraftFeed): the oldest slot is
      // this step when the host's input matches its mirror.
      const StepFeedSlot& head_slot = draft_.slots[draft_.chain.head()];
      LITERT_RETURN_IF_ERROR(CudaOk(cudaEventSynchronize(head_slot.feed_done),
                                    "cudaEventSynchronize draft feed"));
      LITERT_ASSIGN_OR_RETURN(const bool matched, VerifyDraftInputs());
      if (matched) {
        DispatchCpuTimer take_timer(profile);
        LITERT_RETURN_IF_ERROR(TakeDraftStep());
        if (profile) {
          LITERT_LOG(LITERT_INFO,
                     "NVIDIA dispatch profile function=%s draft_ahead=1 "
                     "cpu_sync_ms=%.3f",
                     bytecode_.function_name.c_str(), take_timer.ElapsedMs());
        }
        if (auto moe_session = device_context_->moe_stream_session()) {
          LITERT_RETURN_IF_ERROR(moe_session->CheckStatus());
        }
        return {};
      }
      LITERT_RETURN_IF_ERROR(DropDraftStep());
    }
    if (draft_.enabled) {
      // The host runs this step: its token is the invocation's own argmax,
      // and the round counts it.
      if (draft_.logits != nullptr) {
        StepHandoffRegistry::Get().Clear(draft_.logits);
      }
      if (!draft_.chain.stopped()) LITERT_RETURN_IF_ERROR(CountDraftRound());
    }
    LITERT_RETURN_IF_ERROR(device_context_->WaitStepAhead(this, stream_));

    ScopedHostBufferLocks locked(runtime_context_);
    struct ScopedTransientDevicePtrs {
      explicit ScopedTransientDevicePtrs(
          LiteRtDispatchDeviceContext device_context)
          : device_context(device_context) {}
      ~ScopedTransientDevicePtrs() { ReleaseAll(); }
      void ReleaseAll() {
        for (auto* record : records) {
          device_context->ReleaseTransientDevicePtr(record);
        }
        records.clear();
      }
      void Add(LiteRtDispatchDeviceContextT::Record* record) {
        if (record == nullptr || !record->transient_device_ptr ||
            std::find(records.begin(), records.end(), record) !=
                records.end()) {
          return;
        }
        records.push_back(record);
      }

      LiteRtDispatchDeviceContext device_context;
      std::vector<LiteRtDispatchDeviceContextT::Record*> records;
    } transient_device_ptrs(device_context_);
    DispatchCpuTimer input_setup_timer(profile);
    DispatchProfileMetrics profile_metrics;
    // The small uploads of this invocation, made by one kernel launch after
    // the inputs (ZeroCopyUploadEnabled). The kernel reads host memory when
    // the stream gets to it, and the invocation returns only once the stream
    // is done; a return before that, on an error, waits here, before the
    // host buffers are unlocked and the transient device buffers released
    // (the locals above, destroyed after this one). On such a return the
    // uploads that were taken and never launched are not on the device: the
    // buffers whose host copies they were get them back as newer.
    ZeroCopyScatter scatter(ZeroCopyUploadActive(),
                            ZeroCopyScatterLaunch{stream_});
    // How the samplers' results of this step reach the host (the fused
    // argmax and top-k below): work on a sampler's buffers is waited for
    // like the kernel that reads host memory.
    ResultDelivery result_delivery;
    struct ZeroCopyDrain {
      ZeroCopyDrain(cudaStream_t stream, const ZeroCopyScatter* scatter,
                    const ResultDelivery* delivery)
          : stream(stream), scatter(scatter), delivery(delivery) {}
      ~ZeroCopyDrain() {
        if (synchronized) return;
        for (size_t i = 0; i < scatter->undelivered(); ++i) {
          const litert::nvidia::ZeroCopyUpload& upload =
              scatter->undelivered(i);
          CudaTensorBufferRegistry::Get().MarkUploadLost(upload.dst,
                                                         upload.src_host);
        }
        // What the stream may hold that outlives the return: a launch of
        // the uploads, or the copies put there in its place, which read host
        // memory; work on a sampler's buffers, which the sampler's next call
        // uses again on a stream of its own; a copy from the host's side of
        // a bounds slot, which the next invocation writes anew.
        const bool uploads = scatter->launch_calls() != 0;
        if (!uploads && !delivery->buffers_in_use && !bounds_mask_copied) {
          return;
        }
        const cudaError_t waited = cudaStreamSynchronize(stream);
        if (deferred) return;
        // A failed invocation says that it waited, and for what.
        const cudaError_t state =
            waited == cudaSuccess ? cudaStreamQuery(stream) : waited;
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA dispatch: a failed invocation waited for its "
                   "stream (uploads %d, sampler buffers %d, bounds mask copy "
                   "%d): %s",
                   uploads ? 1 : 0, delivery->buffers_in_use ? 1 : 0,
                   bounds_mask_copied ? 1 : 0,
                   state == cudaSuccess ? "the stream is idle"
                                        : cudaGetErrorString(state));
      }

      cudaStream_t stream;
      const ZeroCopyScatter* scatter;
      const ResultDelivery* delivery;
      // A copy from the host's side of a bounds slot is on the stream.
      bool bounds_mask_copied = false;
      // The invocation returns with its run deferred, not with an error.
      bool deferred = false;
      bool synchronized = false;
    } zero_copy_drain(stream_, &scatter, &result_delivery);
    PrepareZeroCopyStaging(scatter.enabled());

    input_ranges_.assign(input_handles_.size(), {nullptr, 0});
    for (int i = 0; i < static_cast<int>(input_handles_.size()); ++i) {
      LITERT_ASSIGN_OR_RETURN(auto* record,
                              device_context_->GetRecord(input_handles_[i]));
      const int32_t bounds_cols =
          i < static_cast<int>(bytecode_.input_names.size())
              ? litert::nvidia::MaskBoundsCols(bytecode_.input_names[i])
              : 0;
      if (bounds_cols > 0) {
        const std::string& tensor_name = bytecode_.input_names[i];
        const nvinfer1::Dims dims =
            execution_context_->getTensorShape(tensor_name.c_str());
        if (engine_->getTensorDataType(tensor_name.c_str()) !=
                nvinfer1::DataType::kINT32 ||
            dims.nbDims != 2 || dims.d[0] < 2 || dims.d[1] != 2 ||
            dims.d[0] > std::numeric_limits<int32_t>::max()) {
          return Error(kLiteRtStatusErrorRuntimeFailure,
                       "Invalid TensorRT bounds-mask tensor shape for " +
                           tensor_name);
        }
        const int32_t mask_rows = static_cast<int32_t>(dims.d[0] - 1);
        const size_t bounds_bytes =
            (static_cast<size_t>(mask_rows) + 1) * 2 * sizeof(int32_t);
        const size_t logical_bytes =
            litert::nvidia::MaskBoundsLogicalBytes(tensor_name, bounds_bytes);
        if (logical_bytes == 0 || record->size < logical_bytes) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       litert::nvidia::FormatUndersizedTensorBufferError(
                           "Input", tensor_name, record->size, logical_bytes));
        }
        LITERT_ASSIGN_OR_RETURN(
            BoundsMaskSlot* slot,
            EnsureBoundsMaskSlot(i, mask_rows, scatter.enabled()));
        uint64_t fallback_ptr_bits = 0;
        if (!record->direct_cuda_buffer) {
          ++profile_metrics.host_inputs;
          LITERT_ASSIGN_OR_RETURN(
              auto host, GetReadableHostPointer(record->tensor_buffer));
          locked.Add(host);
          if (!DefaultBoolMaskScanPool().Scan(
                  static_cast<const uint8_t*>(host.host), mask_rows,
                  bounds_cols, slot->host_bounds)) {
            LITERT_RETURN_IF_ERROR(device_context_->EnsureDevicePtr(record));
            transient_device_ptrs.Add(record);
            profile_metrics.h2d_bytes += logical_bytes;
            LITERT_RETURN_IF_ERROR(UploadHostBytes(
                record->device_ptr, host.host, logical_bytes, &scatter,
                "cudaMemcpyAsync disjoint mask fallback H2D"));
            fallback_ptr_bits = static_cast<uint64_t>(
                reinterpret_cast<uintptr_t>(record->device_ptr));
          }
        } else {
          ++profile_metrics.direct_inputs;
          LITERT_RETURN_IF_ERROR(device_context_->EnsureDevicePtr(record));
          transient_device_ptrs.Add(record);
          size_t uploaded = 0;
          LITERT_RETURN_IF_ERROR(CudaTensorBufferRegistry::Get().Upload(
              record->device_ptr, stream_, &uploaded, /*mask_hint=*/nullptr,
              &mask_staging_, record->size, &scatter));
          profile_metrics.h2d_bytes += uploaded;
          fallback_ptr_bits = static_cast<uint64_t>(
              reinterpret_cast<uintptr_t>(record->device_ptr));
        }
        litert::nvidia::PackMaskBoundsFallbackPtr(
            fallback_ptr_bits,
            slot->host_bounds + static_cast<size_t>(mask_rows) * 2);
        if (!scatter.Add({slot->device_bounds, slot->host_bounds_device,
                          slot->host_bounds, bounds_bytes})) {
          if (!scatter.FlushOverlapping(slot->device_bounds, bounds_bytes)) {
            return Error(kLiteRtStatusErrorRuntimeFailure,
                         "Zero-copy upload launch failed");
          }
          scatter.CountCopy();
          LITERT_RETURN_IF_ERROR(CudaOk(
              cudaMemcpyAsync(slot->device_bounds, slot->host_bounds,
                              bounds_bytes, cudaMemcpyHostToDevice, stream_),
              "cudaMemcpyAsync bounds mask H2D"));
          zero_copy_drain.bounds_mask_copied = true;
        }
        profile_metrics.h2d_bytes += bounds_bytes;
        input_ranges_[i] = {slot->device_bounds, bounds_bytes};
        LITERT_ASSIGN_OR_RETURN(
            const bool did_bind,
            BindTensorAddressIfNeeded(tensor_name, slot->device_bounds,
                                      &bound_input_ptrs_[i]));
        did_bind ? ++profile_metrics.set_address_calls
                 : ++profile_metrics.set_address_skips;
        continue;
      }
      LITERT_RETURN_IF_ERROR(device_context_->EnsureDevicePtr(record));
      transient_device_ptrs.Add(record);
      input_ranges_[i] = {record->device_ptr, record->size};
      BoolMaskHint mask_hint;
      const BoolMaskHint* mask_hint_ptr = nullptr;
      if (SparseMaskUploadEnabled() && record->size >= (size_t{4} << 20) &&
          engine_ != nullptr && execution_context_ != nullptr &&
          i < static_cast<int>(bytecode_.input_names.size())) {
        const char* tensor_name = bytecode_.input_names[i].c_str();
        if (tensor_name[0] != '\0' && engine_->getTensorDataType(tensor_name) ==
                                          nvinfer1::DataType::kBOOL) {
          const nvinfer1::Dims dims =
              execution_context_->getTensorShape(tensor_name);
          if (dims.nbDims == 4 && dims.d[0] == 1 && dims.d[1] == 1 &&
              dims.d[2] >= 2 && dims.d[3] >= 4096 &&
              dims.d[2] <= std::numeric_limits<int32_t>::max() &&
              dims.d[3] <= std::numeric_limits<int32_t>::max()) {
            mask_hint.rows = static_cast<int32_t>(dims.d[2]);
            mask_hint.cols = static_cast<int32_t>(dims.d[3]);
            mask_hint_ptr = &mask_hint;
          }
        }
      }
      if (!record->direct_cuda_buffer) {
        ++profile_metrics.host_inputs;
        LITERT_ASSIGN_OR_RETURN(auto host,
                                GetReadableHostPointer(record->tensor_buffer));
        locked.Add(host);
        bool sparse_uploaded = false;
        if (mask_hint_ptr != nullptr) {
          // The mask's fill kernel writes after what is pending for its
          // bytes.
          if (!scatter.FlushOverlapping(record->device_ptr, record->size)) {
            return Error(kLiteRtStatusErrorRuntimeFailure,
                         "Zero-copy upload launch failed");
          }
          size_t uploaded = 0;
          LITERT_ASSIGN_OR_RETURN(
              sparse_uploaded,
              TryUploadSparseBoolMask(record->device_ptr, host.host,
                                      record->size, *mask_hint_ptr,
                                      &mask_staging_, stream_, &uploaded));
          if (sparse_uploaded) {
            profile_metrics.h2d_bytes += uploaded;
            scatter.CountCopy();
          }
        }
        if (!sparse_uploaded) {
          profile_metrics.h2d_bytes += record->size;
          LITERT_RETURN_IF_ERROR(UploadHostBytes(record->device_ptr, host.host,
                                                 record->size, &scatter,
                                                 "cudaMemcpyAsync H2D"));
        }
      } else {
        ++profile_metrics.direct_inputs;
        size_t uploaded = 0;
        LITERT_RETURN_IF_ERROR(CudaTensorBufferRegistry::Get().Upload(
            record->device_ptr, stream_, &uploaded, mask_hint_ptr,
            &mask_staging_, record->size, &scatter));
        profile_metrics.h2d_bytes += uploaded;
      }
      LITERT_ASSIGN_OR_RETURN(
          const bool did_bind,
          BindTensorAddressIfNeeded(bytecode_.input_names[i],
                                    record->device_ptr, &bound_input_ptrs_[i]));
      did_bind ? ++profile_metrics.set_address_calls
               : ++profile_metrics.set_address_skips;
    }
    // Every input is on the stream from here: the uploads still pending go
    // in one launch, ahead of everything the step enqueues.
    if (!scatter.Flush()) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Zero-copy upload launch failed");
    }
    profile_metrics.h2d_copies = static_cast<int>(scatter.copies());
    profile_metrics.zero_copy_bytes = scatter.launched_bytes();
    profile_metrics.zero_copy_entries =
        static_cast<int>(scatter.launched_entries());
    profile_metrics.zero_copy_launches = static_cast<int>(scatter.launches());
    profile_metrics.cpu_input_setup_ms = input_setup_timer.ElapsedMs();
    if (profile) {
      LITERT_RETURN_IF_ERROR(invocation_profiler_.RecordInputsReady(stream_));
    }
    if (memory_profile) {
      memory_profiler_.Log("invoke_inputs_ready",
                           bytecode_.function_name.c_str());
    }

    DispatchCpuTimer output_setup_timer(profile);
    shared_output_memo_.BeginStep(input_ranges_);
    for (int i = 0; i < static_cast<int>(output_handles_.size()); ++i) {
      LITERT_ASSIGN_OR_RETURN(auto* record,
                              device_context_->GetRecord(output_handles_[i]));
      LITERT_RETURN_IF_ERROR(device_context_->EnsureDevicePtr(record));
      transient_device_ptrs.Add(record);
      if (record->direct_cuda_buffer) {
        // The invocation overwrites the buffer, host writes included.
        CudaTensorBufferRegistry::Get().Discard(record->device_ptr,
                                                record->size);
      }
      if (record->device_ptr != nullptr) {
        GlobalFusedTopKRegistry().Invalidate(record->device_ptr);
      }
      if (bytecode_.output_names[i].empty()) {
        // The external W2 vocabulary head writes this LiteRT output after the
        // TensorRT-RTX prefix, so it has no TensorRT engine binding.
        bound_output_ptrs_[i] = record->device_ptr;
        ++profile_metrics.set_address_skips;
        continue;
      }
      if (aliased_input_of_output_[i] >= 0) {
        // In-place cache update: the engine writes this output into the
        // aliased input's memory. LiteRT-LM passes the same buffer for both;
        // otherwise seed the output with the input and run in place there.
        const int input_index = aliased_input_of_output_[i];
        LITERT_ASSIGN_OR_RETURN(
            auto* input_record,
            device_context_->GetRecord(input_handles_[input_index]));
        if (input_record->device_ptr != record->device_ptr) {
          LITERT_RETURN_IF_ERROR(CudaOk(
              cudaMemcpyAsync(record->device_ptr, input_record->device_ptr,
                              std::min(record->size, input_record->size),
                              cudaMemcpyDeviceToDevice, stream_),
              "cudaMemcpyAsync aliased cache input"));
          LITERT_ASSIGN_OR_RETURN(
              const bool rebound,
              BindTensorAddressIfNeeded(bytecode_.input_names[input_index],
                                        record->device_ptr,
                                        &bound_input_ptrs_[input_index]));
          rebound ? ++profile_metrics.set_address_calls
                  : ++profile_metrics.set_address_skips;
        }
      }
      void* engine_output = record->device_ptr;
      if (aliased_input_of_output_[i] < 0) {
        LITERT_ASSIGN_OR_RETURN(
            engine_output,
            StageOutputSharedWithInput(i, record->device_ptr, record->size));
      }
      LITERT_ASSIGN_OR_RETURN(const bool did_bind,
                              BindTensorAddressIfNeeded(
                                  bytecode_.output_names[i], engine_output,
                                  &bound_output_ptrs_[i]));
      did_bind ? ++profile_metrics.set_address_calls
               : ++profile_metrics.set_address_skips;
    }
    profile_metrics.cpu_output_setup_ms = output_setup_timer.ElapsedMs();

    PublishMoeForeignPending();
    LITERT_RETURN_IF_ERROR(BindSharedActivationArena());
    if (memory_profile) {
      memory_profiler_.Log("invoke_outputs_and_arena_ready",
                           bytecode_.function_name.c_str());
    }
    if (DumpOutputsSpec() != nullptr) {
      ++dump_outputs_step_;
    }
    if (DispatchDumpIoEnabled()) {
      ++dump_step_;
      for (int i = 0; i < static_cast<int>(input_handles_.size()); ++i) {
        LITERT_ASSIGN_OR_RETURN(auto* record,
                                device_context_->GetRecord(input_handles_[i]));
        void* dump_ptr = record->device_ptr;
        size_t dump_size = record->size;
        if (dump_ptr == nullptr && i < static_cast<int>(input_ranges_.size())) {
          dump_ptr = input_ranges_[i].first;
          dump_size = input_ranges_[i].second;
        }
        if (DispatchDumpTopCount() == 0) {
          DumpDeviceBufferPrefix("in", bytecode_.input_names[i], dump_ptr,
                                 dump_size);
        }
        DumpDeviceBufferToFile("input", i, dump_ptr, dump_size);
      }
    }
    DispatchCpuTimer enqueue_call_timer(profile);
    if (!aux_streams_.empty()) {
      execution_context_->setAuxStreams(
          aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
    }
    LITERT_ASSIGN_OR_RETURN(const bool batched, StepWithSlots());
    std::unique_lock<std::mutex> process_arena_lock;
    if (UsesProcessArena()) {
      process_arena_lock = ProcessActivationArena::Get().Lock();
      LITERT_ASSIGN_OR_RETURN(
          auto arena, ProcessActivationArena::Get().Acquire(
                          static_cast<size_t>(device_memory_bytes_), stream_));
      PublishMoeForeignPending();
      if (std::get<0>(arena) != bound_arena_ptr_ ||
          std::get<1>(arena) != bound_arena_version_) {
        execution_context_->setDeviceMemoryV2(
            std::get<0>(arena), static_cast<int64_t>(std::get<2>(arena)));
        bound_arena_ptr_ = std::get<0>(arena);
        bound_arena_size_ = std::get<2>(arena);
        bound_arena_version_ = std::get<1>(arena);
        bound_arena_bytes_ = static_cast<int64_t>(std::get<2>(arena));
      }
    }
    if (batched) {
      last_graph_mode_ = "batched";
    } else {
      LITERT_RETURN_IF_ERROR(device_context_->PrepareLutMoeCachesForInvocation(
          stream_, is_small_engine_for_borrow_, device_memory_bytes_,
          UsesProcessArena(), whole_graph_capture_ || own_graph_enabled_));
      bool enqueue_v3_failed = false;
      auto enqueued = EnqueueStep(&enqueue_v3_failed);
      if (!enqueued) {
        if (enqueue_v3_failed &&
            TryDisableCudaGraphCapture(enqueued.Error()).HasValue()) {
          enqueued = EnqueueStep();
        } else if (CanFallbackFromWholeGraphCapture()) {
          enqueued = RecoverFromWholeGraphCaptureFailure(enqueued.Error());
        }
        LITERT_RETURN_IF_ERROR(enqueued);
      }
    }
    if (invocation_count_ == 1 && whole_graph_capture_ && !slot_group_ &&
        bytecode_.step_feed.has_value() && !UpdatesStateInPlace() &&
        execution_context_->isStreamCapturable(stream_)) {
      // TensorRT-RTX captures an engine's CUDA graph at its second
      // execution. A decode engine (the bytecode's step-feed record marks
      // one) that runs once per conversation, as speculative decoding's
      // priming step does, reaches it in the next conversation, where the
      // capture can cost seconds (native Windows, MTP: E4B 1.4 s at 8K, 12B
      // 2.6 s at 30K and 30 s at 128K); within the first conversation it
      // costs about 0.3 s at 30K (12B). The same inputs give the same
      // outputs and cache rows, so the first step runs twice, where
      // TensorRT-RTX can capture it, with the aux streams the enqueue takes.
      // Not when the step rewrites a state in place (UpdatesStateInPlace):
      // a second run would advance it twice.
      if (!aux_streams_.empty()) {
        execution_context_->setAuxStreams(
            aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
      }
      bool enqueue_v3_failed = false;
      auto repeated = EnqueueStep(&enqueue_v3_failed);
      if (!repeated) {
        if (!enqueue_v3_failed) {
          return repeated.Error();
        }
        // The first step already ran on the enqueue above; disable capture
        // without repeating the step.
        LITERT_RETURN_IF_ERROR(TryDisableCudaGraphCapture(repeated.Error()));
      }
    }
    if (process_arena_lock) {
      LITERT_RETURN_IF_ERROR(ProcessActivationArena::Get().Release(stream_));
      process_arena_lock.unlock();
    }
    profile_metrics.cpu_enqueue_call_ms = enqueue_call_timer.ElapsedMs();
    if (profile) {
      LITERT_RETURN_IF_ERROR(invocation_profiler_.RecordEnqueued(stream_));
    }
    if (memory_profile) {
      memory_profiler_.Log("invoke_enqueued", bytecode_.function_name.c_str());
    }

    DispatchCpuTimer output_copy_setup_timer(profile);
    const auto moe_session = device_context_->moe_stream_session();
    const bool defer_host_output_d2h = moe_session != nullptr;
    struct DeferredHostOutput {
      void* host;
      const void* device_ptr;
      size_t size;
    };
    std::vector<DeferredHostOutput> deferred_host_outputs;
    for (int i = 0; i < static_cast<int>(output_handles_.size()); ++i) {
      LITERT_ASSIGN_OR_RETURN(auto* record,
                              device_context_->GetRecord(output_handles_[i]));
      if (!record->direct_cuda_buffer) {
        ++profile_metrics.host_outputs;
        profile_metrics.d2h_bytes += record->size;
        LITERT_ASSIGN_OR_RETURN(auto host,
                                GetWritableHostPointer(record->tensor_buffer));
        locked.Add(host);
        if (defer_host_output_d2h) {
          // M16: never enqueue a pageable D2H copy behind a spinning MoE
          // stream wait kernel; synchronize stream_ first so the calling
          // thread cannot hold the CUDA driver lock while the transfer thread
          // serves misses on h2d_stream_.
          deferred_host_outputs.push_back(
              {host.host, record->device_ptr, record->size});
        } else {
          LITERT_RETURN_IF_ERROR(
              CudaOk(cudaMemcpyAsync(host.host, record->device_ptr,
                                     record->size, cudaMemcpyDeviceToHost,
                                     stream_),
                     "cudaMemcpyAsync D2H"));
        }
        ++profile_metrics.d2h_copies;
      } else {
        ++profile_metrics.direct_outputs;
      }
    }
    profile_metrics.cpu_output_copy_setup_ms =
        output_copy_setup_timer.ElapsedMs();
    if (profile) {
      LITERT_RETURN_IF_ERROR(invocation_profiler_.RecordOutputsReady(stream_));
    }

    // The greedy argmax of the logits a sampler reads, on this stream before
    // the synchronization (FusedGreedyRegistry).
    std::vector<const void*> fused_logits;
    if (FusedSamplingEnabled()) {
      for (int i = 0; i < static_cast<int>(output_handles_.size()); ++i) {
        LITERT_ASSIGN_OR_RETURN(auto* record,
                                device_context_->GetRecord(output_handles_[i]));
        LITERT_RETURN_IF_ERROR(EnqueueFusedGreedy(
            record->device_ptr, stream_, &fused_logits,
            /*host_destination=*/nullptr, /*keep_fresh=*/false,
            /*device_destination=*/nullptr, &result_delivery));
      }
    }

    // Top-k candidates of the logits a selector reads, on this stream before
    // synchronization (FusedTopKRegistry). Skipped on the step feed's logits
    // port while the feed runs (StepHandoff serves its single row).
    std::vector<std::pair<const void*, const void*>> fused_topk_logits;
    const bool step_feed_active =
        feed_.enabled && !feed_.stopped && bytecode_.step_feed.has_value();
    const size_t step_feed_logits_port =
        step_feed_active ? bytecode_.step_feed->logits_output_port
                         : std::numeric_limits<size_t>::max();
    for (int i = 0; i < static_cast<int>(output_handles_.size()); ++i) {
      LITERT_ASSIGN_OR_RETURN(auto* record,
                              device_context_->GetRecord(output_handles_[i]));
      LITERT_RETURN_IF_ERROR(EnqueueFusedTopK(
          record->device_ptr, record->size,
          step_feed_active && static_cast<size_t>(i) == step_feed_logits_port,
          stream_, &fused_topk_logits, &result_delivery));
    }
    profile_metrics.d2h_copies += result_delivery.copies;

    LITERT_RETURN_IF_ERROR(
        EnqueueFeedToken(0, nullptr, &profile_metrics.d2h_copies));
    bool feed_logits_snapshotted = false;
    if (feed_.enabled && !feed_.stopped && feed_.lazy_logits) {
      if (feed_.argmax_ready) {
        LITERT_ASSIGN_OR_RETURN(feed_logits_snapshotted,
                                EnqueueFeedLogitsSnapshot(feed_.host_handoff));
      }
    } else {
      // The prefetch of this step's logits lands in their pinned host copy,
      // which the steps ahead will need current: made before the prefetch,
      // not at the speculation after it (the first speculating step of a
      // session read the live buffer otherwise).
      EnsureFeedLogitsPinned();
    }
    bool draft_logits_snapshotted = false;
    int draft_host_handoff = -1;
    if (draft_.enabled && !draft_.chain.stopped()) {
      // The drafter's projected activations are read by the host after the
      // round's next steps ran ahead: from their host copy, prefetched here.
      // Step 1's logits are snapshotted on device so a later host read lock
      // never observes logits overwritten by chained steps ahead.
      LITERT_RETURN_IF_ERROR(RegisterDraftLogits());
      if (!draft_.chain.stopped()) {
        draft_host_handoff = draft_.chain.AcquireHostHandoff();
        LITERT_ASSIGN_OR_RETURN(draft_logits_snapshotted,
                                EnqueueDraftLogitsSnapshot(draft_host_handoff));
      }
    }
    LITERT_RETURN_IF_ERROR(PrefetchReadOutputs(
        nullptr, /*skip_feed_logits=*/feed_logits_snapshotted,
        /*skip_draft_logits=*/draft_logits_snapshotted,
        &profile_metrics.d2h_copies));
    if (PendingDeferredRuns().ScopeOpenOnThisThread() &&
        deferred_host_outputs.empty() && moe_session == nullptr &&
        CanDeferRun(
            memory_profile, batched, profile_metrics,
            /*transient_buffers=*/!transient_device_ptrs.records.empty(),
            /*fused_results=*/!fused_logits.empty() ||
                !fused_topk_logits.empty())) {
      auto deferred = DeferRun(profile, profile_metrics);
      zero_copy_drain.deferred = deferred.HasValue();
      return deferred;
    }
    DispatchCpuTimer sync_timer(profile);
    const char* sync_context =
        bytecode_.trtllm_head.has_value()
            ? "cudaStreamSynchronize TensorRT-RTX prefix and external W2 head"
            : "cudaStreamSynchronize";
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaStreamSynchronize(stream_), sync_context));
    zero_copy_drain.synchronized = true;
    if (!deferred_host_outputs.empty()) {
      for (const auto& copy : deferred_host_outputs) {
        LITERT_RETURN_IF_ERROR(
            CudaOk(cudaMemcpyAsync(copy.host, copy.device_ptr, copy.size,
                                   cudaMemcpyDeviceToHost, stream_),
                   "cudaMemcpyAsync D2H deferred"));
      }
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaStreamSynchronize(stream_),
                 "cudaStreamSynchronize deferred D2H"));
    }
    if (moe_session) {
      auto moe_status = moe_session->CheckStatus();
      if (!moe_status) {
        const std::string metrics = moe_session->DebugMetricsLine();
        const auto slow = moe_session->slowest_cache_fill_for_test();
        const auto lat = moe_session->latest_cache_fill_for_test();
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA dispatch %s streaming failure at invocation=%lld "
                   "graph_mode=%s: %s",
                   bytecode_.function_name.c_str(),
                   static_cast<long long>(invocation_count_), last_graph_mode_,
                   moe_status.Error().Message().c_str());
        LITERT_LOG(LITERT_WARNING, "  metrics: %s", metrics.c_str());
        LITERT_LOG(
            LITERT_WARNING,
            "  slowest_fill: seq=%u key=%d slot=%d seen=%llu(hb=%u) "
            "read=%d:%llu(hb=%u) pub=%d:%llu(hb=%u) done=%d:%llu(hb=%u) "
            "total_us=%llu",
            slow.request_seq, slow.key, slow.slot,
            static_cast<unsigned long long>(slow.seen_us), slow.seen_hb,
            slow.has_read_done ? 1 : 0,
            static_cast<unsigned long long>(slow.read_done_us),
            slow.read_done_hb, slow.has_publish_call ? 1 : 0,
            static_cast<unsigned long long>(slow.publish_call_us),
            slow.publish_call_hb, slow.completed ? 1 : 0,
            static_cast<unsigned long long>(slow.copy_done_us),
            slow.copy_done_hb, static_cast<unsigned long long>(slow.total_us));
        LITERT_LOG(
            LITERT_WARNING,
            "  latest_fill: seq=%u key=%d slot=%d seen=%llu(hb=%u) "
            "read=%d:%llu(hb=%u) pub=%d:%llu(hb=%u) done=%d:%llu(hb=%u) "
            "total_us=%llu",
            lat.request_seq, lat.key, lat.slot,
            static_cast<unsigned long long>(lat.seen_us), lat.seen_hb,
            lat.has_read_done ? 1 : 0,
            static_cast<unsigned long long>(lat.read_done_us), lat.read_done_hb,
            lat.has_publish_call ? 1 : 0,
            static_cast<unsigned long long>(lat.publish_call_us),
            lat.publish_call_hb, lat.completed ? 1 : 0,
            static_cast<unsigned long long>(lat.copy_done_us), lat.copy_done_hb,
            static_cast<unsigned long long>(lat.total_us));
        device_context_->LogLutMoeCacheDiagnostics();
        return moe_status.Error();
      }
    }
    if (slot_group_) slot_group_->Completed(this);
    for (const void* logits : fused_logits) {
      FusedGreedyRegistry::Get().SetFresh(logits, true);
    }
    for (const auto& [logits, context] : fused_topk_logits) {
      GlobalFusedTopKRegistry().MarkFresh(logits, context);
    }
    MarkPrefetched();
    if (feed_logits_snapshotted) {
      PublishFeedLogitsSnapshot(feed_.host_handoff);
      feed_.host_snapshot_ready = true;
    } else if (feed_.lazy_logits) {
      feed_.host_snapshot_ready = false;
    }
    if (draft_logits_snapshotted) {
      PublishDraftLogitsSnapshot(draft_host_handoff);
      draft_.host_snapshot_ready = true;
    } else if (draft_.enabled) {
      draft_.host_snapshot_ready = false;
    }
    // The feed selected this step's token, or not: the handoff is published
    // after the speculation below, which names the newest step ahead.
    const bool host_selected = feed_.argmax_ready;
    if (!host_selected && (feed_.enabled || feed_.stopped)) {
      ClearHandoff();  // this step's selection is not the feed's
    }
    if (aot_residency_) {
      resident_has_run_ = true;
    }
    profile_metrics.cpu_sync_ms = sync_timer.ElapsedMs();
    if (memory_profile) {
      memory_profiler_.Log("invoke_synchronized",
                           bytecode_.function_name.c_str());
    }
    const bool dump_io = DispatchDumpIoEnabled();
    const bool dump_outputs = DumpOutputsSpec() != nullptr;
    // The KV caches are state: LiteRT-LM attaches one buffer as the cache
    // input and the cache output of a step (in place, whether or not the
    // engine declares the alias). An output that shares its device memory
    // with an input is not what the step computed for its caller: the top-K
    // dump leaves it out, and the outputs dump marks it.
    std::vector<bool> state_of_output;
    if (dump_io || dump_outputs) {
      LITERT_ASSIGN_OR_RETURN(state_of_output, StateOfOutputs());
    }
    if (dump_io) {
      for (int i = 0; i < static_cast<int>(output_handles_.size()); ++i) {
        LITERT_ASSIGN_OR_RETURN(auto* record,
                                device_context_->GetRecord(output_handles_[i]));
        if (DispatchDumpTopCount() == 0) {
          DumpDeviceBufferPrefix("out", bytecode_.output_names[i],
                                 record->device_ptr, record->size);
        }
        DumpDeviceBufferTop(bytecode_.output_names[i], record->tensor_buffer,
                            record->device_ptr, record->size,
                            state_of_output[i]);
        DumpDeviceBufferToFile("output", i, record->device_ptr, record->size);
      }
    }
    if (!debug_outputs_.empty()) {
      WriteDebugOutputs();
    }
    if (dump_outputs) {
      // A prefill's whole output is its caches, one chunk per step, so a
      // context that emits nothing but state has its state dumped at every
      // step (a change in a later chunk is then named at that chunk); a
      // context with other outputs (a decode step's logits) has its state
      // dumped at its first step only, where the caches hold the prefill's
      // work.
      const bool any_non_state =
          std::find(state_of_output.begin(), state_of_output.end(), false) !=
          state_of_output.end();
      const std::string input_dims = DumpInputDims();
      for (int i = 0; i < static_cast<int>(output_handles_.size()); ++i) {
        if (state_of_output[i] && any_non_state && dump_outputs_step_ != 1) {
          continue;
        }
        LITERT_ASSIGN_OR_RETURN(auto* record,
                                device_context_->GetRecord(output_handles_[i]));
        DumpOutputToDir(i, bytecode_.output_names[i], record->tensor_buffer,
                        record->device_ptr, record->size, state_of_output[i],
                        input_dims);
      }
    }
    LITERT_RETURN_IF_ERROR(SpeculateNextStep());
    if (host_selected) PublishHandoff(feed_.host_handoff);
    feed_.returned = std::chrono::steady_clock::now();
    feed_.returned_valid = true;
    DispatchCpuTimer unlock_timer(profile);
    LITERT_RETURN_IF_ERROR(locked.UnlockAll());
    profile_metrics.cpu_unlock_ms = unlock_timer.ElapsedMs();
    if (profile) {
      LITERT_RETURN_IF_ERROR(invocation_profiler_.Finish(
          bytecode_.function_name.c_str(), profile_metrics));
    }
    if (memory_profile) {
      transient_device_ptrs.ReleaseAll();
      memory_profiler_.Log("invoke_transients_released",
                           bytecode_.function_name.c_str());
    }
    return {};
  }

  // Whether an invocation of this context whose work is queued may return to
  // its caller before the work is done (LiteRtDispatchNvidiaDeferBegin): when
  // all that Invoke() has left to do after its wait is what
  // FinishDeferredRun() does. That is the case for an invocation
  //  - that is not among the context's first two (the first runs directly,
  //    the second captures its graph; the memory profile logs the first),
  //  - whose step was not handed to a slot group (`batched`),
  //  - without a host-memory input or output, so that nothing is locked, and
  //    without a transient device buffer, so that nothing is released,
  //  - with which no sampler result was queued, so that none becomes fresh,
  //  - of a context without a step feed, a draft feed, a slot group, engine
  //    residency or an external head, so that nothing is published, handed
  //    off, speculated or noted,
  //  - while no dump and no debug output is asked for.
  bool CanDeferRun(bool memory_profile, bool batched,
                   const DispatchProfileMetrics& metrics,
                   bool transient_buffers, bool fused_results) const {
    return invocation_count_ >= 3 && !memory_profile && !batched &&
           metrics.host_inputs == 0 && metrics.host_outputs == 0 &&
           !transient_buffers && !fused_results &&
           !bytecode_.step_feed.has_value() &&
           !bytecode_.trtllm_head.has_value() && !feed_.enabled &&
           !feed_.stopped && !feed_.pending && !feed_.argmax_ready &&
           !feed_.lazy_logits && !draft_.enabled && !slot_group_ &&
           !aot_residency_ && debug_outputs_.empty() &&
           !DispatchDumpIoEnabled() && DumpOutputsSpec() == nullptr;
  }

  // Leaves the invocation, whose work is queued on the stream, pending: with
  // the device memory of its inputs and outputs, for whoever is about to
  // touch it, and with what FinishDeferredRun() needs.
  Expected<void> DeferRun(bool profile, const DispatchProfileMetrics& metrics) {
    litert::nvidia::PendingRuns::Run run;
    run.owner = this;
    run.complete = &CompleteDeferredRun;
    run.ranges.reserve(input_ranges_.size() + output_handles_.size());
    for (const auto& [device_ptr, size] : input_ranges_) {
      run.ranges.push_back({reinterpret_cast<uintptr_t>(device_ptr), size});
    }
    for (const auto handle : output_handles_) {
      LITERT_ASSIGN_OR_RETURN(auto* record, device_context_->GetRecord(handle));
      run.ranges.push_back(
          {reinterpret_cast<uintptr_t>(record->device_ptr), record->size});
    }
    deferred_profile_ = profile;
    deferred_metrics_ = metrics;
    PendingDeferredRuns().Add(std::move(run));
    // Hands the queued work to the device: a driver may hold launches back
    // until it is asked about them (WDDM).
    if (cudaStreamQuery(stream_) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
    }
    return {};
  }

  // Completes the invocation that DeferRun() left pending
  // (PendingRuns::Run::complete). Returns 0 on success.
  static int CompleteDeferredRun(void* owner) {
    auto* context = static_cast<LiteRtDispatchInvocationContextT*>(owner);
    auto finished = context->FinishDeferredRun();
    if (!finished) {
      LITERT_LOG(LITERT_ERROR,
                 "NVIDIA dispatch %s: an invocation that returned before it "
                 "completed failed: %s",
                 context->bytecode_.function_name.c_str(),
                 finished.Error().Message().c_str());
      return static_cast<int>(finished.Error().Status());
    }
    return 0;
  }

  // What Invoke() does from its wait on, for an invocation that
  // CanDeferRun() let return early.
  Expected<void> FinishDeferredRun() {
    DispatchCpuTimer sync_timer(deferred_profile_);
    LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamSynchronize(stream_),
                                  "cudaStreamSynchronize deferred run"));
    MarkPrefetched();
    feed_.returned = std::chrono::steady_clock::now();
    feed_.returned_valid = true;
    if (deferred_profile_) {
      deferred_metrics_.cpu_sync_ms = sync_timer.ElapsedMs();
      LITERT_RETURN_IF_ERROR(invocation_profiler_.Finish(
          bytecode_.function_name.c_str(), deferred_metrics_));
    }
    return {};
  }

  // LiteRtDispatchNvidiaDecodeSlotsStep (decode_slots_c_api.h), under the
  // handle's lock: one decode step of each of `count` slots of `slots` that
  // are bound in this context, as one launch, complete on return. `steps` are
  // what the slots are bound to, in ascending slot order.
  //
  // Several slots run in the batched engine of that many slots, on its own
  // stream, after what this context's stream uploaded for them; one slot runs
  // in this context's engine, bound to the slot's buffers. Either way a slot
  // gets what an invocation of this context with the slot's buffers computes,
  // bit for bit as long as TensorRT-RTX picks the same kernels for the
  // batched engine as for this one (compiler/slot_network.h): a sequence's
  // steps run in whichever engine the slots stepping with it make up, so its
  // tokens are those of the sequence alone only when all those engines agree.
  //
  // Nothing here reads or writes the device context's records (a step runs
  // beside another thread's invocation of another context of the model, a
  // prefill, which does): the slots' addresses and sizes were copied when
  // they were bound, and the registries are locked on their own.
  Expected<void> StepDecodeSlots(
      DecodeSlotsState& slots,
      const litert::nvidia::DecodeSlotBinding* const* steps, int32_t count) {
    if (execution_context_ == nullptr || stream_ == nullptr) {
      return Error(kLiteRtStatusErrorFailedPrecondition,
                   "The decode engine of the slots is not loaded");
    }
    // As an invocation: the thread that runs this context's steps is one
    // more thread of the process's contexts (the tensor buffer calls of
    // other threads then leave a CUDA graph capture alone), and a clear on
    // it waits for this context's stream.
    if (noted_thread_ != std::this_thread::get_id() ||
        noted_stream_ != stream_) {
      noted_thread_ = std::this_thread::get_id();
      noted_stream_ = stream_;
      InvocationStreams::Get().Note(this, stream_);
    }
    SlotEngine* engine = nullptr;
    if (count >= 2) {
      const auto loaded = slots.engines.find(count);
      if (loaded == slots.engines.end() || loaded->second == nullptr) {
        return Error(kLiteRtStatusErrorFailedPrecondition,
                     "No batched decode engine of " + std::to_string(count) +
                         " slots is loaded "
                         "(LiteRtDispatchNvidiaDecodeSlotsPrepare)");
      }
      engine = loaded->second.get();
    }
    for (int32_t s = 0; s < count; ++s) {
      if (steps[s]->inputs.size() != bytecode_.input_names.size() ||
          steps[s]->outputs.size() != bytecode_.output_names.size()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "A slot is not bound to this decode engine's buffers");
      }
    }
    auto launched = LaunchDecodeSlots(slots, engine, steps, count);
    if (!launched) {
      // What the launch enqueued (the uploads read the host copies of the
      // slots' inputs, or a failed one-slot launch) is done with before the
      // host goes on.
      SlotEngine::EndCaptureIfActive(stream_);
      for (cudaStream_t aux : aux_streams_) {
        SlotEngine::EndCaptureIfActive(aux);
      }
      static_cast<void>(cudaStreamSynchronize(stream_));
      for (cudaStream_t aux : aux_streams_) {
        if (aux != nullptr) static_cast<void>(cudaStreamSynchronize(aux));
      }
      static_cast<void>(cudaGetLastError());
      return launched;
    }
    ++slots.steps[count];
    return {};
  }

  Expected<void> SetOptions(LiteRtOptions options) {
    LITERT_ASSIGN_OR_RETURN(
        const litert::nvidia::MoeStreamDynamicOptions dyn,
        litert::nvidia::ParseMoeStreamDynamicOptions(runtime_context_,
                                                     options));
    return device_context_->ApplyMoeStreamDynamicOptions(dyn);
  }

  LiteRtDispatchDeviceContext device_context() const { return device_context_; }

  Expected<void> SetSchedulingInfo(
      const LiteRtSchedulingInfo* scheduling_info) {
    if (scheduling_info != nullptr) {
      scheduling_info_ = *scheduling_info;
      has_scheduling_info_ = true;
    } else {
      has_scheduling_info_ = false;
    }
    return {};
  }

 private:
  LiteRtDispatchInvocationContextT(const LiteRtRuntimeContext* runtime_context,
                                   LiteRtDispatchDeviceContext device_context,
                                   litert::nvidia::TensorRtBytecode bytecode)
      : runtime_context_(runtime_context),
        device_context_(device_context),
        aot_residency_(device_context->aot_residency()),
        bytecode_(std::move(bytecode)),
        memory_profiler_("dispatch"),
        input_handles_(bytecode_.input_names.size(), 0),
        output_handles_(bytecode_.output_names.size(), 0),
        bound_input_ptrs_(bytecode_.input_names.size(), nullptr),
        bound_output_ptrs_(bytecode_.output_names.size(), nullptr) {}

  void DetachSerializedBacking() {
    bytecode_.engine_data = nullptr;
    bytecode_.engine_size = 0;
    bytecode_.refit_weights.clear();
    bytecode_.weight_store.reset();
    if (bytecode_.trtllm_head.has_value()) {
      bytecode_.trtllm_head->packed_weights = nullptr;
      bytecode_.trtllm_head->packed_weights_size = 0;
      bytecode_.trtllm_head->bf16_scales = nullptr;
      bytecode_.trtllm_head->bf16_scales_size = 0;
    }
  }

  // The locations and types of the engine's IO tensors, which a context of
  // a residency answers from while its engine is not loaded.
  void RecordIoMetadata() {
    for (const auto& name : bytecode_.input_names) {
      tensor_locations_.emplace(name, engine_->getTensorLocation(name.c_str()));
      tensor_types_.emplace(name, engine_->getTensorDataType(name.c_str()));
      tensor_bytes_.emplace(name, EngineTensorStaticBytes(*engine_, name));
    }
    for (const auto& name : bytecode_.output_names) {
      if (!name.empty()) {
        tensor_locations_.emplace(name,
                                  engine_->getTensorLocation(name.c_str()));
        tensor_types_.emplace(name, engine_->getTensorDataType(name.c_str()));
        tensor_bytes_.emplace(name, EngineTensorStaticBytes(*engine_, name));
      }
    }
  }

  // A variant of a plan (PlanVariantKey) is created resident and evicts the
  // variant created before it: LiteRT-LM creates a vision encoder's selected
  // signatures in order of size and runs the largest (the last) for every
  // image its token budget allows. A variant that runs later is reloaded
  // from its artifact and then stays resident (EnsureAotEngineResident).
  Expected<void> InitializeVariant(
      std::shared_ptr<AotEngineResidency> residency,
      litert::nvidia::TensorRtAotLocator locator) {
    std::lock_guard<std::mutex> lock(residency->mutex);
    if (auto* resident = residency->active) {
      LITERT_RETURN_IF_ERROR(resident->EvictAotEngine());
      residency->active = nullptr;
    }
    aot_residency_ = std::move(residency);
    aot_locator_ = std::move(locator);
    LITERT_RETURN_IF_ERROR(Initialize());
    RecordIoMetadata();
    aot_residency_->active = this;
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s is a variant of a plan of other input "
               "sizes: one variant stays resident",
               bytecode_.function_name.c_str());
    return {};
  }

  Expected<void> ProbeAotIoMetadata() {
    DispatchCpuTimer probe_timer(/*enabled=*/true);
    memory_profiler_.Log("engine_metadata_probe_begin",
                         bytecode_.function_name.c_str());
    LITERT_RETURN_IF_ERROR(DeserializeEngine());
    LITERT_RETURN_IF_ERROR(RecordAliasedOutputs());
    RecordIoMetadata();
    engine_.reset();
    runtime_.reset();
    memory_profiler_.Log("engine_metadata_probe_end",
                         bytecode_.function_name.c_str());
    LITERT_LOG(LITERT_INFO,
               "NVIDIA AOT engine metadata probed: %s elapsed_ms=%.3f",
               bytecode_.function_name.c_str(), probe_timer.ElapsedMs());
    return {};
  }

  // Error/destructor cleanup cannot return a synchronization failure, but must
  // still dispose of partially created state in dependency order.
  void SynchronizeForCleanup() {
    if (stream_ != nullptr) {
      const cudaError_t status = cudaStreamSynchronize(stream_);
      if (status != cudaSuccess) {
        LITERT_LOG(
            LITERT_ERROR,
            "NVIDIA AOT engine cleanup synchronization failed for %s: %s",
            bytecode_.function_name.c_str(), cudaGetErrorString(status));
      }
    }
  }

  // The caller has synchronized the stream. Buffer handles and the shared
  // activation arena belong to the device context, not to a resident engine;
  // keep them while clearing every address cached by the old execution context.
  void ReleaseExecutionResources(bool save_runtime_cache) {
    if (save_runtime_cache) {
      SaveRuntimeCache();
    }
    LogOwnGraphUse();
    DestroyStepFeed();
    DestroyOwnGraphs();
    DestroyBoundsMaskSlots();
    DestroyBoolMaskStaging();
    DestroyZeroCopyStaging();
    if (device_context_ != nullptr) {
      device_context_->UnregisterInvocationArenaInfo(this);
    }
    execution_context_.reset();
    runtime_config_.reset();
    runtime_cache_.reset();
    DestroyExternalHeadResources();
    for (cudaStream_t aux_stream : aux_streams_) {
      cudaStreamDestroy(aux_stream);
    }
    aux_streams_.clear();
    if (stream_ != nullptr) {
      InvocationStreams::Get().Forget(this);
      noted_stream_ = nullptr;
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    weight_mapping_.reset();
    engine_.reset();
    runtime_.reset();
    weight_memory_table_ = nullptr;
    weight_memory_.reset();
    std::fill(bound_input_ptrs_.begin(), bound_input_ptrs_.end(), nullptr);
    std::fill(bound_output_ptrs_.begin(), bound_output_ptrs_.end(), nullptr);
    bound_arena_ptr_ = nullptr;
    bound_arena_size_ = 0;
    bound_arena_version_ = 0;
    bound_arena_bytes_ = 0;
    device_memory_bytes_ = -1;
    whole_graph_capture_ = false;
    completed_enqueues_ = 0;
    resident_has_run_ = false;
  }

  // Whether releasing the engine keeps its runtime cache. A variant of a plan
  // is created resident, like an eager context, and the kernels compiled for
  // its execution context then are worth keeping whether it ran or not (an
  // eager context saves at its destruction): otherwise every process compiles
  // the evicted variants' kernels again (2 s per vision transformer on the
  // Spark).
  bool SavesRuntimeCache() const {
    return resident_has_run_ || !aot_residency_->evicts_on_reload;
  }

  Expected<void> EvictAotEngine() {
    DispatchCpuTimer eviction_timer(/*enabled=*/true);
    memory_profiler_.Log("engine_eviction_begin",
                         bytecode_.function_name.c_str());
    if (stream_ != nullptr) {
      LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamSynchronize(stream_),
                                    "cudaStreamSynchronize AOT eviction"));
    }
    ReleaseExecutionResources(/*save_runtime_cache=*/SavesRuntimeCache());
    memory_profiler_.Log("engine_evicted", bytecode_.function_name.c_str());
    LITERT_LOG(LITERT_INFO, "NVIDIA AOT engine evicted: %s elapsed_ms=%.3f",
               bytecode_.function_name.c_str(), eviction_timer.ElapsedMs());
    return {};
  }

  Expected<void> EnsureAotEngineResident() {
    if (aot_residency_->active == this) {
      return {};
    }
    if (!aot_residency_->evicts_on_reload) {
      if (execution_context_ != nullptr) {
        return {};
      }
    } else if (auto* active = aot_residency_->active) {
      LITERT_RETURN_IF_ERROR(active->EvictAotEngine());
      aot_residency_->active = nullptr;
    }
    DispatchCpuTimer reload_timer(/*enabled=*/true);
    memory_profiler_.Log("engine_reload_begin",
                         bytecode_.function_name.c_str());
    LITERT_ASSIGN_OR_RETURN(auto artifact,
                            MappedAotArtifact::Open(*aot_locator_));
    LITERT_ASSIGN_OR_RETURN(auto bytecode,
                            litert::nvidia::ParseTensorRtBytecode(
                                artifact->data(), artifact->size(),
                                bytecode_.function_name.c_str()));
    if (bytecode.version != bytecode_.version ||
        bytecode.function_name != bytecode_.function_name ||
        bytecode.input_names != bytecode_.input_names ||
        bytecode.output_names != bytecode_.output_names) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Reloaded NVIDIA AOT engine has different IO metadata");
    }
    bytecode_ = std::move(bytecode);
    auto initialized = Initialize();
    if (!initialized) {
      SynchronizeForCleanup();
      ReleaseExecutionResources(/*save_runtime_cache=*/false);
      DetachSerializedBacking();
      return initialized.Error();
    }
    DetachSerializedBacking();
    artifact.reset();
    aot_residency_->active = this;
    memory_profiler_.Log("engine_reload_end", bytecode_.function_name.c_str());
    LITERT_LOG(LITERT_INFO, "NVIDIA AOT engine reloaded: %s elapsed_ms=%.3f",
               bytecode_.function_name.c_str(), reload_timer.ElapsedMs());
    return {};
  }

  Expected<void> DeserializeEngine() {
    litert::nvidia::EnsureSubbyteGemvPluginRegistered();
    litert::nvidia::EnsureArgMaxPluginRegistered();
    litert::nvidia::EnsureRotatedLinearGemmGroupPluginRegistered();
    // Experimental: only an engine compiled with LITERT_NVIDIA_MEGAKERNEL set
    // holds this plugin.
    litert::nvidia::EnsureMegakernelPluginRegistered();
    litert::nvidia::EnsureDecodeAttentionPluginRegistered();
    litert::nvidia::EnsureDsaPluginsRegistered();
    litert::nvidia::EnsureCacheUpdatePluginRegistered();
    litert::nvidia::EnsureGatedDeltaPluginsRegistered();
    litert::nvidia::EnsureGdp3PluginRegistered();
    litert::nvidia::EnsureHyperConnectionPluginRegistered();
    litert::nvidia::EnsurePleTailPluginRegistered();
    litert::nvidia::EnsureInt8CacheWritePluginRegistered();
    litert::nvidia::EnsureMamba2PluginRegistered();
    litert::nvidia::EnsureMoePluginRegistered();
    litert::nvidia::EnsureLutLinearPluginRegistered();
    litert::nvidia::EnsureLutMoePluginRegistered();
    litert::nvidia::EnsureQkvNormRopePluginRegistered();
    litert::nvidia::EnsureQsaPluginsRegistered();
    litert::nvidia::EnsureQuantAttentionPluginRegistered();
    litert::nvidia::EnsureQuantLinearPluginRegistered();
    litert::nvidia::EnsureSlotPluginsRegistered();
    litert::nvidia::EnsureWideResidualPluginsRegistered();
    litert::nvidia::EnsureWindowedMoePluginsRegistered();
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch creating TensorRT runtime for function %s "
               "(inputs=%zu outputs=%zu engine_bytes=%zu)",
               bytecode_.function_name.c_str(), bytecode_.input_names.size(),
               bytecode_.output_names.size(), bytecode_.engine_size);
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to create TensorRT runtime");
    }
    // Runtime plugin creators are strictly side-effect-free at createPlugin()
    // time (§6.1 lazy attach), so registering them unconditionally also keeps
    // AOT metadata probes side-effect-free (no session, no threads, no allocs).
    device_context_->RegisterRuntimePlugins(runtime_.get());
    device_context_->ClearLastMoeStreamBindError();
    memory_profiler_.Log("runtime_created", bytecode_.function_name.c_str());
    engine_.reset(runtime_->deserializeCudaEngine(bytecode_.engine_data,
                                                  bytecode_.engine_size));
    if (!engine_) {
      auto bind_err = device_context_->TakeLastMoeStreamBindError();
      if (!bind_err) {
        return bind_err.Error();
      }
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to deserialize TensorRT engine");
    }
    memory_profiler_.Log("engine_deserialized",
                         bytecode_.function_name.c_str());
    return {};
  }

  Expected<void> Initialize() {
    memory_profiler_.Log("context_initialize_begin",
                         bytecode_.function_name.c_str());
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags"));
    memory_profiler_.Log("stream_created", bytecode_.function_name.c_str());
    LITERT_RETURN_IF_ERROR(DeserializeEngine());
    LITERT_RETURN_IF_ERROR(RecordAliasedOutputs());
    LITERT_RETURN_IF_ERROR(MapEngineWeights());
    LITERT_RETURN_IF_ERROR(RefitEngine());
    LITERT_RETURN_IF_ERROR(InitStepFeed());
    LITERT_RETURN_IF_ERROR(InitDraftFeed());
    DumpEngineInfo();
    whole_graph_capture_ = false;
    own_graph_enabled_ = false;
    completed_enqueues_ = 0;
    device_context_->ClearLastMoeStreamBindError();
    const int64_t max_non_state_rows = ComputeMaxNonStateRows();
    is_small_engine_for_borrow_ =
        bytecode_.step_feed.has_value() ||
        (max_non_state_rows > 0 &&
         max_non_state_rows <= litert::nvidia::moe_cache::kCacheRows);
    // Streamed-MoE engines with more than one token row (prefill chunks and
    // multi-row speculative verify_4) trigger many WaitKernel misses per step
    // and can stall h2d_stream_ or trip Myelin cuDNN capture limits under
    // whole-graph capture. Keep CUDA graphs enabled for single-row decode
    // engines (while keeping arena borrowing up to kCacheRows) and for all
    // non-streaming models.
    const bool allow_cuda_graph =
        !(device_context_->HasMoeStreamSources() && max_non_state_rows != 1);
    // Which CUDA graph the steps run in: step_graph_mode.h has the rules of
    // LITERT_NVIDIA_DISPATCH_CUDA_GRAPH and of the default. The variable is
    // read at every initialization.
    litert::nvidia::StepGraphFacts graph_facts;
    graph_facts.graph_allowed = allow_cuda_graph;
    graph_facts.layer_profiling =
        litert::nvidia::DispatchLayerProfilingEnabled();
    graph_facts.shares_process_arena = bytecode_.ShareProcessArena();
    graph_facts.slots_variable_set = SlotsVariablesSet();
    const char* graph_value = std::getenv("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH");
    if (graph_facts.graph_allowed && !graph_facts.layer_profiling &&
        litert::nvidia::IsUnknownOwnStepGraphValue(graph_value)) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch context %s: "
                 "LITERT_NVIDIA_DISPATCH_CUDA_GRAPH=%s is neither own nor "
                 "own-relaxed; the context runs without a CUDA graph",
                 bytecode_.function_name.c_str(), graph_value);
    }
    const litert::nvidia::StepGraphMode graph_mode =
        litert::nvidia::ResolveStepGraphMode(graph_value, graph_facts);
    const bool own_graph =
        graph_mode == litert::nvidia::StepGraphMode::kOwn ||
        graph_mode == litert::nvidia::StepGraphMode::kOwnRelaxed;
    if (own_graph) {
      // Assigned for both modes: a context that is initialized again does not
      // keep the mode of its life before.
      own_graph_mode_ = graph_mode == litert::nvidia::StepGraphMode::kOwnRelaxed
                            ? cudaStreamCaptureModeRelaxed
                            : cudaStreamCaptureModeThreadLocal;
    }
    PublishMoeForeignPending();
    if (graph_mode != litert::nvidia::StepGraphMode::kNone) {
      // TensorRT-RTX owns whole-graph CUDA-graph capture/replay through the
      // runtime config; this collapses per-kernel launch overhead, which
      // dominates decode-step time on WSL. A context with its own step graph
      // captures the step itself instead (EnqueueStep).
      runtime_config_.reset(engine_->createRuntimeConfig());
      if (runtime_config_) {
        if (UseSharedActivationArena()) {
          runtime_config_->setExecutionContextAllocationStrategy(
              nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED);
        }
        runtime_config_->setCudaGraphStrategy(
            own_graph ? nvinfer1::CudaGraphStrategy::kDISABLED
                      : nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE);
        LITERT_RETURN_IF_ERROR(ConfigureRuntimeCache());
        execution_context_.reset(
            engine_->createExecutionContext(runtime_config_.get()));
        if (!execution_context_) {
          auto bind_err = device_context_->TakeLastMoeStreamBindError();
          if (!bind_err) return bind_err.Error();
        }
        if (execution_context_) {
          if (UseSharedActivationArena()) {
            device_memory_bytes_ = engine_->getDeviceMemorySizeV2();
          }
          own_graph_enabled_ = own_graph;
          whole_graph_capture_ = !own_graph;
          LITERT_LOG(LITERT_INFO,
                     "NVIDIA dispatch context %s uses %s "
                     "(device_memory_bytes=%lld)",
                     bytecode_.function_name.c_str(),
                     own_graph ? "its own step graph" : "CUDA graph capture",
                     static_cast<long long>(device_memory_bytes_));
        }
      }
    }
    if (!execution_context_ && UseSharedActivationArena()) {
      execution_context_.reset(engine_->createExecutionContext(
          nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
      if (!execution_context_) {
        auto bind_err = device_context_->TakeLastMoeStreamBindError();
        if (!bind_err) return bind_err.Error();
      }
      if (execution_context_) {
        device_memory_bytes_ = engine_->getDeviceMemorySizeV2();
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch context %s shares activation arena "
                   "(device_memory_bytes=%lld)",
                   bytecode_.function_name.c_str(),
                   static_cast<long long>(device_memory_bytes_));
      }
    }
    if (!execution_context_) {
      execution_context_.reset(engine_->createExecutionContext());
    }
    if (!execution_context_) {
      auto bind_err = device_context_->TakeLastMoeStreamBindError();
      if (!bind_err) return bind_err.Error();
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to create TensorRT execution context");
    }
    memory_profiler_.Log("execution_context_created",
                         bytecode_.function_name.c_str());
    LITERT_RETURN_IF_ERROR(CreateAuxStreams());
    if (litert::nvidia::DispatchLayerProfilingEnabled()) {
      if (!layer_profiler_) {
        layer_profiler_ =
            std::make_unique<litert::nvidia::TensorRtLayerProfiler>();
      }
      execution_context_->setProfiler(layer_profiler_.get());
      LITERT_LOG(LITERT_INFO, "NVIDIA layer profiling enabled for %s",
                 bytecode_.function_name.c_str());
    }
    if (const char* debug_dir =
            std::getenv("LITERT_NVIDIA_DISPATCH_DEBUG_TENSORS_DIR");
        debug_dir != nullptr && debug_dir[0] != '\0') {
      LITERT_RETURN_IF_ERROR(BindDebugOutputs(debug_dir));
    }
    LITERT_RETURN_IF_ERROR(InitializeExternalHead());
    if (SlotGroupCandidate() && !bytecode_.step_feed.has_value()) {
      // An MTP verify's batched engines load while the process's engines
      // do, from the second engine on, so that the engines' first rounds are
      // batched: loading them beside the rounds takes several seconds (the
      // device runs one launch after the other) and slows the rounds
      // meanwhile. Only once the process has a drafter: without one its
      // engines never verify, and the batched engines would be loaded for
      // nothing (they load at the first verify steps otherwise).
      slot_context_counted_ = true;
      if (const int contexts = DecodeSlotGroup::Contexts(aot_path_, 1);
          contexts >= 2 && DrafterMade().load()) {
        LITERT_RETURN_IF_ERROR(JoinSlotGroup());
        slot_group_->Preload(contexts);
      }
    } else if (DispatchSlots() >= 2 && !SlotGroupCandidate() &&
               bytecode_.output_names.size() == 2 &&
               bytecode_.input_names.size() <= 16) {
      // A drafter's step: its logits and its projected activations from a
      // handful of inputs (a prefill's, the other step without batched
      // engines, has the model's caches as inputs and outputs).
      DrafterMade().store(true);
    }
    device_context_->RegisterInvocationArenaInfo(
        this, device_memory_bytes_, is_small_engine_for_borrow_,
        UsesProcessArena(), bytecode_.ShareProcessArena());
    memory_profiler_.Log("context_initialize_end",
                         bytecode_.function_name.c_str());
    return {};
  }

  // Publishes foreign pending activation-arena bytes and whether any
  // share-process-arena plan exists in the process. Contexts whose own plan
  // carries ShareProcessArena() (diffusion-policy aux engines without MoE)
  // skip publishing so they cannot overwrite an LLM context's view.
  void PublishMoeForeignPending() const {
    if (bytecode_.ShareProcessArena()) return;
    const auto snapshot =
        PendingArenaProcessLedger().SnapshotExcluding(device_context_);
    litert::nvidia::SetMoeForeignPendingDeviceBytes(
        snapshot.pending_bytes, snapshot.has_shared_arena_plans);
  }

  // Whether an MTP drafter's context was made in this process.
  static std::atomic<bool>& DrafterMade() {
    static std::atomic<bool> made{false};
    return made;
  }

  // Whether the step can be a slot of a batched step: a decode step, or
  // another step the compiler built batched engines for (an MTP verify).
  bool SlotGroupCandidate() const {
    std::error_code exists_error;
    return DispatchSlots() >= 2 && !bytecode_.trtllm_head.has_value() &&
           !aot_path_.empty() && !own_graph_enabled_ &&
           (bytecode_.step_feed.has_value() ||
            std::filesystem::exists(
                litert::nvidia::SlotArtifactPath(aot_path_, 2), exists_error));
  }

  Expected<void> JoinSlotGroup() {
    slot_group_tried_ = true;
    slot_group_ = DecodeSlotGroup::Join(
        aot_path_, bytecode_.input_names, bytecode_.output_names,
        bytecode_.step_feed.has_value(), this);
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaEventCreateWithFlags(&slot_ready_, cudaEventDisableTiming),
               "cudaEventCreate slot ready"));
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s takes part in batched decode steps of up "
               "to %d slots",
               bytecode_.function_name.c_str(), DispatchSlots());
    return {};
  }

  // LITERT_NVIDIA_DISPATCH_DEBUG_TENSORS_DIR=<dir>: the extra outputs of an
  // engine built with LITERT_NVIDIA_TENSORRT_DEBUG_TENSORS
  // ("litert_debug_<entry>[_<match>]"), each bound to a buffer of its own and
  // written after every invocation as <dir>/<function>/step<N>/<name>.raw
  // and <name>.txt (TensorRT data type, dimensions).
  Expected<void> BindDebugOutputs(const char* dir) {
    debug_dir_ =
        JoinPath(dir, SanitizeCacheComponent(bytecode_.function_name));
    for (int e = 0; e < 256; ++e) {
      for (int k = -1; k < 16; ++k) {
        std::string name = "litert_debug_" + std::to_string(e);
        if (k >= 0) {
          name += "_" + std::to_string(k);
        }
        if (engine_->getTensorIOMode(name.c_str()) !=
            nvinfer1::TensorIOMode::kOUTPUT) {
          continue;
        }
        const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
        const nvinfer1::DataType type =
            engine_->getTensorDataType(name.c_str());
        size_t count = 1;
        std::string shape;
        for (int i = 0; i < dims.nbDims; ++i) {
          count *= static_cast<size_t>(std::max<int64_t>(dims.d[i], 0));
          shape += (i > 0 ? "," : "") + std::to_string(dims.d[i]);
        }
        size_t element_bytes = 4;
        switch (type) {
          case nvinfer1::DataType::kHALF:
          case nvinfer1::DataType::kBF16:
            element_bytes = 2;
            break;
          case nvinfer1::DataType::kINT8:
          case nvinfer1::DataType::kUINT8:
          case nvinfer1::DataType::kBOOL:
          case nvinfer1::DataType::kFP8:
            element_bytes = 1;
            break;
          case nvinfer1::DataType::kINT64:
            element_bytes = 8;
            break;
          default:
            break;
        }
        DebugOutput output;
        output.name = name;
        output.bytes = count * element_bytes;
        output.meta = "type=" + std::to_string(static_cast<int>(type)) +
                      " shape=" + shape + "\n";
        void* device = nullptr;
        LITERT_RETURN_IF_ERROR(CudaOk(
            cudaMalloc(&device, std::max<size_t>(output.bytes, 1)),
            "debug output buffer"));
        output.device = std::shared_ptr<void>(device, cudaFree);
        if (!execution_context_->setTensorAddress(name.c_str(), device)) {
          return Error(kLiteRtStatusErrorRuntimeFailure,
                       "Could not bind debug output " + name);
        }
        debug_outputs_.push_back(std::move(output));
      }
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s writes its %zu debug outputs to %s",
               bytecode_.function_name.c_str(), debug_outputs_.size(),
               debug_dir_.c_str());
    return {};
  }

  void WriteDebugOutputs() {
    ++debug_step_;
    const std::string step_dir =
        JoinPath(debug_dir_, "step" + std::to_string(debug_step_));
    std::error_code directory_error;
    std::filesystem::create_directories(step_dir, directory_error);
    cudaStreamSynchronize(stream_);
    for (const auto& output : debug_outputs_) {
      std::vector<unsigned char> host(output.bytes);
      if (cudaMemcpy(host.data(), output.device.get(), host.size(),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        continue;
      }
      const std::string base = JoinPath(step_dir, output.name);
      if (!WriteBinaryFile(base + ".raw", host.data(), host.size()) ||
          !WriteBinaryFile(base + ".txt", output.meta.data(),
                           output.meta.size())) {
        LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch could not write %s",
                   base.c_str());
      }
    }
  }

  // Outputs of in-place KV cache updates alias a network input; the engine
  // requires both to be bound to the same device address.
  //
  // Other outputs are states that a plugin of the engine writes over one of
  // its inputs when both are bound to one buffer, which the compiler marks in
  // their names (cache_layout.h, InPlaceStateInput): TensorRT knows no alias
  // for them. Bound to that input's buffer they are left there
  // (StageOutputSharedWithInput).
  Expected<void> RecordAliasedOutputs() {
    aliased_input_of_output_.assign(bytecode_.output_names.size(), -1);
    in_place_input_of_output_.assign(bytecode_.output_names.size(), -1);
    bound_in_place_.assign(bytecode_.output_names.size(), false);
    size_t aliased = 0;
    size_t in_place = 0;
    for (size_t i = 0; i < bytecode_.output_names.size(); ++i) {
      if (bytecode_.output_names[i].empty()) {
        continue;
      }
      const char* input_name =
          engine_->getAliasedInputTensor(bytecode_.output_names[i].c_str());
      if (input_name == nullptr) {
        const int input =
            litert::nvidia::InPlaceStateInput(bytecode_.output_names[i]);
        if (InPlaceStatesEnabled() && input >= 0 &&
            static_cast<size_t>(input) < bytecode_.input_names.size()) {
          in_place_input_of_output_[i] = input;
          ++in_place;
        }
        continue;
      }
      const auto it = std::find(bytecode_.input_names.begin(),
                                bytecode_.input_names.end(), input_name);
      if (it == bytecode_.input_names.end()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT output aliases an unknown input tensor");
      }
      aliased_input_of_output_[i] =
          static_cast<int>(it - bytecode_.input_names.begin());
      ++aliased;
    }
    if (aliased > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s binds %zu in-place cache outputs to "
                 "their input buffers",
                 bytecode_.function_name.c_str(), aliased);
    }
    if (in_place > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: %zu outputs are states that a plugin "
                 "updates in place of an input",
                 bytecode_.function_name.c_str(), in_place);
    }
    return {};
  }

  // LITERT_NVIDIA_DISPATCH_IN_PLACE_STATES=0 gives the states that the
  // compiler marked as updated in place (RecordAliasedOutputs) buffers of
  // their own again, copied back after each step: for telling an in-place
  // update apart from what else a step does.
  static bool InPlaceStatesEnabled() {
    static const bool enabled = [] {
      const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_IN_PLACE_STATES");
      return value == nullptr || value[0] == '\0' ||
             std::strcmp(value, "0") != 0;
    }();
    return enabled;
  }

  // The step as one slot of a batched decode step (DecodeSlotGroup), when
  // LITERT_NVIDIA_DISPATCH_SLOTS is set and this is a decode engine of an AOT
  // artifact: true when the batch ran it (this stream then waits for it),
  // false when it is to run alone.
  Expected<bool> StepWithSlots() {
    // A context whose slots the runtime steps (decode_slots_c_api.h) meets
    // no other context: an invocation of its own runs alone.
    if (DecodeSlots()) return false;
    if (!slot_group_ && !slot_group_tried_) {
      slot_group_tried_ = true;
      if (SlotGroupCandidate()) LITERT_RETURN_IF_ERROR(JoinSlotGroup());
    }
    if (!slot_group_) return false;
    LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot_ready_, stream_),
                                  "cudaEventRecord slot ready"));
    DecodeSlotGroup::Arrival arrival;
    arrival.participant = this;
    arrival.inputs = &bound_input_ptrs_;
    arrival.outputs = &bound_output_ptrs_;
    arrival.ready = slot_ready_;
    LITERT_ASSIGN_OR_RETURN(const bool batched, slot_group_->Step(arrival));
    if (batched) {
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaStreamWaitEvent(stream_, arrival.done, 0),
                 "cudaStreamWaitEvent batched step"));
    }
    return batched;
  }

  // Whether the step rewrites a state it reads in place, other than a KV
  // cache: an FP32 output that the runtime bound to the memory of one of the
  // step's inputs, where the engine does not alias the two (Qwen 3.8's
  // gated-DeltaNet conv and recurrent states; the engine's own in-place
  // outputs are its caches). A cache step writes the same row whatever ran
  // before it, so running it again changes nothing; such a state moves on
  // at every run. Decided at the first invocation, from its bindings.
  bool UpdatesStateInPlace() {
    if (states_in_place_known_) return states_in_place_ > 0;
    states_in_place_known_ = true;
    for (size_t i = 0; i < bound_output_ptrs_.size(); ++i) {
      if (bound_output_ptrs_[i] == nullptr ||
          bytecode_.output_names[i].empty() ||
          (i < aliased_input_of_output_.size() &&
           aliased_input_of_output_[i] >= 0) ||
          engine_->getTensorDataType(bytecode_.output_names[i].c_str()) !=
              nvinfer1::DataType::kFLOAT) {
        continue;
      }
      if (std::find(bound_input_ptrs_.begin(), bound_input_ptrs_.end(),
                    bound_output_ptrs_[i]) != bound_input_ptrs_.end()) {
        ++states_in_place_;
      }
    }
    if (states_in_place_ > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s rewrites %zu states in place: each step "
                 "runs once",
                 bytecode_.function_name.c_str(), states_in_place_);
    }
    return states_in_place_ > 0;
  }

  // The decode slots handle whose slots are bound in this context, if any.
  // An invocation that binds the context's first slot sets it; the runtime's
  // other calls on the context read it, from whichever thread they come.
  std::shared_ptr<DecodeSlotsState> DecodeSlots() const {
    std::lock_guard<std::mutex> lock(decode_slots_mutex_);
    return decode_slots_;
  }

  // LiteRtDispatchNvidiaDecodeSlotsBindNext (decode_slots_c_api.h): the
  // tensor buffers attached to this invocation become slot `slot` of `slots`,
  // whose lock the invocation holds, and nothing runs. Before anything of the
  // invocation itself: no input is uploaded, no output's copy state changes,
  // and the invocation does not count as one.
  //
  // The slot's steps then run on the addresses and sizes copied here, so the
  // buffers must be the ones an invocation would bind as they are, with
  // nothing staged or copied (CheckDecodeSlotIo), and no memory that a step
  // writes may be another slot's (a batched step writes every slot's outputs
  // at once).
  Expected<void> BindDecodeSlot(const std::shared_ptr<DecodeSlotsState>& slots,
                                int32_t slot) {
    const auto refuse = [&](LiteRtStatus status,
                            std::string why) -> Expected<void> {
      const litert::nvidia::DecodeSlotStatus refused =
          slots->bindings.Refuse(slot, {status, std::move(why)});
      LITERT_LOG(LITERT_ERROR,
                 "NVIDIA dispatch %s: decode slot %d is not bound: %s",
                 bytecode_.function_name.c_str(), slot,
                 refused.message.c_str());
      return Error(refused.status, refused.message);
    };
    if (slots->destroyed.load()) {
      return refuse(kLiteRtStatusErrorFailedPrecondition,
                    "the decode slots handle was destroyed");
    }
    if (slots->context_gone) {
      return refuse(kLiteRtStatusErrorFailedPrecondition,
                    "the handle's decode engine (" + slots->function_name +
                        ") is gone, and its slots with it");
    }
    if (bytecode_.trtllm_head.has_value() || own_graph_enabled_ ||
        aot_residency_ || execution_context_ == nullptr ||
        engine_ == nullptr) {
      return refuse(kLiteRtStatusErrorUnsupported,
                    "the engine has an external head, captures its own CUDA "
                    "graph, or is swapped in and out");
    }
    if (slots->context != nullptr && slots->context != this) {
      return refuse(kLiteRtStatusErrorFailedPrecondition,
                    "the handle's slots are another decode engine's (" +
                        slots->function_name + ")");
    }
    const std::shared_ptr<DecodeSlotsState> current = DecodeSlots();
    const bool first = current != slots;
    if (first && current && !current->destroyed.load()) {
      return refuse(kLiteRtStatusErrorFailedPrecondition,
                    "the engine's slots are another handle's");
    }
    std::vector<litert::nvidia::DecodeSlotIo> inputs;
    std::vector<litert::nvidia::DecodeSlotIo> outputs;
    inputs.reserve(input_handles_.size());
    outputs.reserve(output_handles_.size());
    for (int direction = 0; direction < 2; ++direction) {
      const bool output = direction == 1;
      const auto& handles = output ? output_handles_ : input_handles_;
      const auto& names =
          output ? bytecode_.output_names : bytecode_.input_names;
      auto& ios = output ? outputs : inputs;
      const char* what = output ? "output " : "input ";
      for (size_t i = 0; i < handles.size(); ++i) {
        if (handles[i] == 0) {
          return refuse(kLiteRtStatusErrorInvalidArgument,
                        what + std::to_string(i) + " has no tensor buffer");
        }
        auto record = device_context_->GetRecord(handles[i]);
        if (!record) {
          return refuse(record.Error().Status(),
                        what + std::to_string(i) + ": " +
                            record.Error().Message());
        }
        litert::nvidia::DecodeSlotIo io;
        io.device = (*record)->device_ptr;
        io.bytes = (*record)->size;
        io.direct_cuda = (*record)->direct_cuda_buffer &&
                         !(*record)->transient_device_ptr;
        if (!io.direct_cuda) {
          // CheckDecodeSlotIo's first rule, with the tensor's name.
          return refuse(kLiteRtStatusErrorUnsupported,
                        what + std::to_string(i) + " (" + names[i] +
                            ") is not a CUDA tensor buffer: " +
                            ((*record)->host_tensor_buffer
                                 ? "it is host memory"
                                 : "it is staged on the device"));
        }
        // What UpdatesStateInPlace asks of an output.
        io.float32 = output && !names[i].empty() &&
                     engine_->getTensorDataType(names[i].c_str()) ==
                         nvinfer1::DataType::kFLOAT;
        ios.push_back(io);
      }
    }
    if (const litert::nvidia::DecodeSlotStatus checked =
            litert::nvidia::CheckDecodeSlotIo(inputs, outputs,
                                              aliased_input_of_output_,
                                              in_place_input_of_output_);
        !checked.ok()) {
      return refuse(checked.status, checked.message);
    }
    litert::nvidia::DecodeSlotBinding binding =
        litert::nvidia::MakeDecodeSlotBinding(inputs, outputs);
    if (const litert::nvidia::DecodeSlotStatus checked =
            slots->bindings.CheckBind(slot, binding);
        !checked.ok()) {
      return refuse(checked.status, checked.message);
    }
    if (first) {
      if (auto taken = TakeDecodeSlots(); !taken) {
        return refuse(taken.Error().Status(), taken.Error().Message());
      }
      {
        std::lock_guard<std::mutex> lock(decode_slots_mutex_);
        decode_slots_ = slots;
      }
      slots->context = this;
      slots->function_name = bytecode_.function_name;
      slots->artifact = aot_path_;
      slots->input_names = bytecode_.input_names;
      slots->output_names = bytecode_.output_names;
    }
    // No token selection a step fed itself left for a sampler stands for
    // these logits any more (the feed is gone, its handoffs with it).
    for (const litert::nvidia::DecodeSlotIo& output : outputs) {
      StepHandoffRegistry::Get().Clear(output.device);
    }
    if (const litert::nvidia::DecodeSlotStatus bound =
            slots->bindings.Bind(slot, std::move(binding));
        !bound.ok()) {
      return Error(bound.status, bound.message);
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s: bound decode slot %d (%zu inputs, %zu "
               "outputs); %d slots bound",
               bytecode_.function_name.c_str(), slot, inputs.size(),
               outputs.size(), slots->bindings.bound_count());
    return {};
  }

  // The context's first slot is bound: from here on its steps are the ones
  // the runtime asks for, slot by slot, from any thread.
  //  - The step feed stops for good. Its steps ahead are dropped first (their
  //    ring cache rows go back), and what it left for the host's samplers is
  //    taken back: a step of a slot is no step the feed can follow, and a
  //    step ahead would write a slot's buffers while another launch runs.
  //  - The context gets activation memory of its own. The device context's
  //    arena is shared with the contexts the runtime invokes meanwhile on
  //    other threads (another slot's prefill), and an invocation binds it
  //    again when it grew, which a step does not.
  Expected<void> TakeDecodeSlots() {
    RelaxedCaptureScope relaxed_capture;
    // The context's steps meet no other context's from here on.
    if (slot_group_) {
      slot_group_->Leave(this);
      slot_group_.reset();
    }
    slot_group_tried_ = true;
    if (feed_.in_flight != 0) LITERT_RETURN_IF_ERROR(DropStepsAhead());
    LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamSynchronize(stream_),
                                  "cudaStreamSynchronize decode slots"));
    const bool fed = feed_.enabled || feed_.pending;
    DestroyStepFeed();
    feed_.stopped = true;
    feed_.pending = false;
    if (device_memory_bytes_ > 0 && decode_slots_arena_ == nullptr) {
      void* arena = nullptr;
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMalloc(&arena, static_cast<size_t>(device_memory_bytes_)),
                 "cudaMalloc decode slots arena"));
      execution_context_->setDeviceMemoryV2(arena, device_memory_bytes_);
      decode_slots_arena_ = arena;
      bound_arena_ptr_ = arena;
      bound_arena_size_ = static_cast<size_t>(device_memory_bytes_);
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s: its decode steps are launched slot by "
               "slot by the runtime%s (activation memory of its own: %lld "
               "bytes)",
               bytecode_.function_name.c_str(),
               fed ? ", the step feed is off" : "",
               static_cast<long long>(decode_slots_arena_ != nullptr
                                          ? device_memory_bytes_
                                          : 0));
    return {};
  }

  // The launch of StepDecodeSlots: `engine` is the batched engine of `count`
  // slots, null for one slot.
  Expected<void> LaunchDecodeSlots(
      DecodeSlotsState& slots, SlotEngine* engine,
      const litert::nvidia::DecodeSlotBinding* const* steps, int32_t count) {
    auto& registry = CudaTensorBufferRegistry::Get();
    // What the host wrote to the slots' inputs since the device last had
    // them goes up on this context's stream, in order before the launch.
    for (int32_t s = 0; s < count; ++s) {
      const litert::nvidia::DecodeSlotBinding& step = *steps[s];
      for (size_t i = 0; i < step.inputs.size(); ++i) {
        LITERT_RETURN_IF_ERROR(registry.Upload(
            step.inputs[i], stream_, /*bytes=*/nullptr, /*mask_hint=*/nullptr,
            /*mask_staging=*/nullptr, step.input_bytes[i]));
      }
    }
    // The launch overwrites the outputs, host writes included: their device
    // copies are the authoritative ones, and no token selection made of
    // their earlier contents is fresh.
    for (int32_t s = 0; s < count; ++s) {
      const litert::nvidia::DecodeSlotBinding& step = *steps[s];
      for (size_t i = 0; i < step.outputs.size(); ++i) {
        registry.Discard(step.outputs[i], step.output_bytes[i]);
        GlobalFusedTopKRegistry().Invalidate(step.outputs[i]);
        FusedGreedyRegistry::Get().SetFresh(step.outputs[i], false);
      }
    }
    if (engine == nullptr) {
      // One slot: this context's engine, on the slot's buffers.
      const litert::nvidia::DecodeSlotBinding& step = *steps[0];
      for (size_t i = 0; i < step.inputs.size(); ++i) {
        if (auto bound = BindTensorAddressIfNeeded(
                bytecode_.input_names[i], step.inputs[i],
                &bound_input_ptrs_[i]);
            !bound) {
          return bound.Error();
        }
      }
      for (size_t i = 0; i < step.outputs.size(); ++i) {
        if (auto bound = BindTensorAddressIfNeeded(
                bytecode_.output_names[i], step.outputs[i],
                &bound_output_ptrs_[i]);
            !bound) {
          return bound.Error();
        }
      }
      // An invocation with other buffers may have left an output staged
      // (copied to its buffer after the engine); none of a slot's is
      // (CheckDecodeSlotIo).
      for (StagedOutput& staged : staged_outputs_) staged.target = nullptr;
      if (!aux_streams_.empty()) {
        execution_context_->setAuxStreams(
            aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
      }
      // TensorRT-RTX captures this context's graph again when the slot that
      // steps alone is another than the last one's (its addresses are). A
      // capture that fails is given up for good, as a plain engine's is: the
      // step runs in a context without graphs. That is safe here: the step
      // feed is gone, and no slot has a state that a second run would move
      // on (CheckDecodeSlotIo).
      auto enqueued = EnqueueStep();
      if (!enqueued && whole_graph_capture_ && !own_graph_enabled_ &&
          !slots.strict_capture &&
          SlotEngine::SlotsCudaGraphMode() !=
              SlotEngine::GraphCaptureMode::kStrict) {
        enqueued = RecoverFromWholeGraphCaptureFailure(enqueued.Error());
      }
      LITERT_RETURN_IF_ERROR(enqueued);
      return CudaOk(cudaStreamSynchronize(stream_),
                    "cudaStreamSynchronize decode slot step");
    }
    if (slot_ready_ == nullptr) {
      LITERT_RETURN_IF_ERROR(CudaOk(
          cudaEventCreateWithFlags(&slot_ready_, cudaEventDisableTiming),
          "cudaEventCreate slot ready"));
    }
    LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot_ready_, stream_),
                                  "cudaEventRecord slot ready"));
    slots.step_inputs.clear();
    slots.step_outputs.clear();
    for (int32_t s = 0; s < count; ++s) {
      slots.step_inputs.push_back(&steps[s]->inputs);
      slots.step_outputs.push_back(&steps[s]->outputs);
    }
    LITERT_ASSIGN_OR_RETURN(
        const cudaEvent_t done,
        engine->Run(slots.input_names, slots.output_names, slots.step_inputs,
                    slots.step_outputs, {slot_ready_}));
    // The batched engine's stream waited for the uploads; the host waits for
    // the batched engine.
    return CudaOk(cudaEventSynchronize(done),
                  "cudaEventSynchronize batched decode step");
  }

  // The step feed (bytecode.h, TensorRtStepFeed): the decode steps run on
  // the device ahead of the host, kStepFeedDepth at most.
  static constexpr int kStepFeedDepth = 2;
  struct StepFeedSlot {
    // Host-mapped mirrors of the inputs the feed wrote, in one allocation:
    // the token, the embeddings, the positions, the cache parameter, the
    // local mask; the global mask's mirror is the host's copy plus the keys
    // of the steps ahead.
    void* mirror = nullptr;
    int32_t* token_mirror = nullptr;
    float* embeddings_mirror = nullptr;
    int32_t* positions_mirror = nullptr;
    int32_t* param_mirror = nullptr;
    uint8_t* local_mask_mirror = nullptr;
    uint8_t* global_mask_mirror = nullptr;
    float* per_layer_mirror = nullptr;
    cudaEvent_t feed_done = nullptr;
    cudaEvent_t step_done = nullptr;
    int32_t position = 0;  // the step's position
    int handoff = 0;       // the set its token selection went to
    bool logits_snapshotted = false;
    bool token_enqueued = false;
    // The ring cache rows this step overwrites, saved before it (device),
    // and the cache buffers they came from: a restore goes only into those.
    void* backup = nullptr;
    bool backed_up = false;
    std::vector<void*> backup_sources;
    // The outputs the host reads, staged in pinned memory per output port.
    std::vector<void*> staging;
    std::vector<size_t> staging_bytes;
    struct Prefetched {
      size_t port;
      CudaTensorBufferInfo* target;
      size_t bytes;
    };
    std::vector<Prefetched> prefetched;
  };
  struct StepFeed {
    bool enabled = false;  // the bytecode has a feed and the setup succeeded
    bool stopped = false;  // too many misses
    // The bytecode's feed has no table: the runtime's registration is awaited
    // (token_table_c_api.h) and the setup retried at each invocation.
    bool pending = false;
    bool owns_table = false;   // the table is this context's allocation
    bool owns_scales = false;  // the row scales are this context's allocation
    void* table = nullptr;     // device INT4 or INT2 [vocab, dim]
    float* row_scales = nullptr;             // device [vocab], or null
    const uint16_t* block_scales = nullptr;  // device FP16 per block, or null
    uint32_t scale_block = 0;
    float multiplier = 1.0f;
    uint32_t bits = 4;  // the table's elements: INT4 or INT2
    // What an element is taken from before its scale: -0.5 for a table of
    // centered INT2 weights (the bytecode's), 0 otherwise.
    float zero_point = 0.0f;
    // The per-layer embedder's tables (registered), when the feed writes the
    // per-layer embeddings.
    const uint8_t* per_layer_table = nullptr;
    const float* per_layer_scales = nullptr;
    uint32_t per_layer_bits = 4;
    float per_layer_multiplier = 1.0f;
    unsigned int* blocks_done = nullptr;  // the kernel's block counter
    int32_t param_count = 0;
    size_t global_bytes = 0;
    StepFeedSlot slots[kStepFeedDepth];
    int head = 0;       // the oldest step ahead's slot
    int in_flight = 0;  // the steps ahead
    // The local ring caches, when the ring is no larger than the window: a
    // step ahead at position q writes ring row q mod ring, which holds a key
    // the real step at q - 1 or q - 2 still reads after a miss (the 26B:
    // ring 1024, window 1024). Each step ahead saves those rows first and a
    // drop puts them back; a larger ring (the 12B's 1152) needs nothing, the
    // overwritten key being outside the window.
    struct CacheRow {
      size_t port = 0;         // the output
      size_t outer = 0;        // slabs before the ring axis
      size_t inner_bytes = 0;  // one row's bytes within a slab
      size_t backup_offset = 0;
    };
    std::vector<CacheRow> cache_rows;
    size_t backup_bytes = 0;
    bool restores_rows = false;
    bool cache_rows_found = false;
    bool rows_vectorized = false;      // the rows copy as one launch
    cudaEvent_t yield_done = nullptr;  // the rows put back for another context
    uint64_t yields = 0;
    // Another context ran after the steps ahead: they are dropped at the
    // next invocation whatever the host's inputs, their rows being gone.
    bool yielded = false;
    int budget_stops = 0;    // launches the budget declined, logged
    int rebound_logged = 0;  // restores skipped for a rebound cache, logged
    int32_t queued_position = 0;  // the newest step ahead's position
    // The feed's own token from the logits: the argmax, or the session's
    // sampling on the device (EnqueueFeedToken); the host samples on its
    // own and the feed's token is verified through the inputs it fed.
    NvidiaGreedySamplerContext sampler;
    int32_t* candidate_ids = nullptr;    // device [max k]
    float* candidate_values = nullptr;   // device [max k]
    int32_t* candidate_flags = nullptr;  // device [1]
    void* candidate_workspace = nullptr;
    size_t candidate_workspace_bytes = 0;
    bool tiled_topk = false;
    // The token selections handed to the host (StepHandoff), pinned sets
    // taken in turn: the one the host reads, the steps ahead's, the one
    // being enqueued.
    struct Handoff {
      int32_t* ids = nullptr;
      float* values = nullptr;
      int32_t* flags = nullptr;
      int32_t k = 0;
    };
    Handoff handoff[kStepFeedDepth + 2];
    int next_handoff = 0;
    int host_handoff = 0;       // the set of the step the host invoked
    // Lazy device-side logits snapshots indexed identically to `handoff`.
    bool lazy_logits = false;
    bool host_snapshot_ready = false;
    void* logits_snapshots[kStepFeedDepth + 2] = {};
    size_t logits_snapshot_bytes = 0;
    void* snapshot_handle = nullptr;
    uint64_t logits_prefetch_downloads = 0;
    uint64_t sampled = 0;       // tokens sampled on the device, not argmaxed
    bool argmax_ready = false;  // the token of the last step is enqueued
    uint64_t speculated = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    // The local mask's sliding window when the bytecode does not say: the
    // keys the host's mask holds once it holds fewer than the position
    // allows (0: not seen yet, the next mask keeps every key).
    uint32_t learned_window = 0;
    // When the last invocation returned (the host's time between the steps).
    std::chrono::steady_clock::time_point returned;
    bool returned_valid = false;
  };
  StepFeed feed_;

  // An MTP drafter's steps chained on the device. LiteRT-LM drafts a round of
  // steps (llm_litert_mtp_drafter.cc, RunDraftingLoop) that share the
  // position, the masks and the base model's caches it writes once per round;
  // between two steps the host takes the step's greedy token, looks its
  // embedding up and writes it, followed by the step's projected activations,
  // as the next step's input. Once the sampler took a step's token from the
  // argmax the step ran on the device (DraftFeedRegistry), the round's next
  // step runs: the feed kernel writes that input from the token table (the
  // embedder's, registered for the base model) and the activations, with a
  // host-mapped mirror, then the step and its argmax. When the host asks for
  // that step, its input must be the mirror and no other input rewritten, as
  // for a decode step (StepFeed); otherwise the step runs as asked. The
  // round's length is learned from the host's writes of the position, so no
  // step runs past a round's end. LITERT_NVIDIA_DISPATCH_STEP_FEED=0 turns it
  // off with the decode feed.
  struct DraftFeed {
    struct Handoff {
      int32_t* ids = nullptr;
      float* values = nullptr;
      int32_t* flags = nullptr;
    };
    bool enabled = false;      // a drafter's engine, set up
    size_t input_port = 0;     // FP32 [1, 1, 2 * dim]: embedding, activations
    size_t position_port = 0;  // INT32 [1]
    size_t activations_port = 0;  // output FP32 [1, 1, dim]
    size_t logits_port = 0;       // output FP32 [1, 1, vocab]
    uint32_t vocab = 0;
    uint32_t dim = 0;
    std::optional<RegisteredTokenTable> table;  // on the device
    // Ring bookkeeping: slot ring, handoff/snapshot set ring, round learning,
    // miss handling, and stop rules (draft_chain.h).
    litert::nvidia::DraftChainState chain;
    // Steps ahead (up to chain.chain_depth() <= kDraftFeedDepth): each has its
    // input's mirror (token + 2 * dim floats), events, staging, and flags.
    StepFeedSlot slots[litert::nvidia::kDraftFeedDepth];
    // Per-set pinned argmax handoff, device token, and device logits snapshot
    // (chain.handoff_count() = chain_depth + 2 sets).
    Handoff handoff[litert::nvidia::kDraftHandoffCount];
    int32_t* device_tokens = nullptr;
    void* logits_snapshots[litert::nvidia::kDraftHandoffCount] = {};
    size_t logits_snapshot_bytes = 0;
    void* snapshot_handle = nullptr;
    bool host_snapshot_ready = false;
    const void* logits = nullptr;  // the device pointer it is registered by
    bool logged_ready = false;
  };
  DraftFeed draft_;

  // The step feed's token table, slots and sampler (bytecode.h,
  // TensorRtStepFeed). Nothing to set up when the bytecode has no feed, the
  // feed is off (StepFeedEnabled), the engines are swapped in and out
  // (aot_residency_), or the step's inputs and outputs are dumped. A setup
  // that fails leaves the feed off and the step as it is.
  Expected<void> InitStepFeed() {
    if (!bytecode_.step_feed.has_value() || !StepFeedEnabled() ||
        aot_residency_ || DispatchDumpIoEnabled() ||
        DumpOutputsSpec() != nullptr ||
        device_context_->HasMoeStreamSources()) {
      return {};
    }
    if (!PrefetchOutputsEnabled()) {
      // The host reads a step's logits from their prefetched host copy
      // while the steps ahead overwrite the buffer: without the prefetch
      // every host read would be of the live buffer.
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the step feed needs the prefetch of the "
                 "outputs (LITERT_NVIDIA_DISPATCH_PREFETCH_OUTPUTS=0): off",
                 bytecode_.function_name.c_str());
      return {};
    }
    const auto& feed = *bytecode_.step_feed;
    const size_t table_bytes =
        static_cast<size_t>(feed.vocab) * feed.dim * feed.table_bits / 8;
    const auto fail = [&](const char* what, cudaError_t status) {
      LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch %s: the step feed's %s: %s",
                 bytecode_.function_name.c_str(), what,
                 cudaGetErrorString(status));
      DestroyStepFeed();
      // A setup at an invocation precedes the step's own launches, which
      // check for an error left behind (the setup's, or its cleanup's).
      static_cast<void>(cudaGetLastError());
      return Expected<void>();
    };
    std::string table_source;
    cudaError_t status = cudaSuccess;
    // The tables the runtime registers: each lookup notes what is awaited,
    // so the runtime's registrations find every want before the first step.
    const bool runtime_table =
        feed.table_offset == litert::nvidia::kTensorRtStepFeedNoTable;
    const bool per_layer_fed =
        feed.per_layer_port != litert::nvidia::kTensorRtStepFeedNoPort;
    std::vector<AwaitedTokenTable> keys;
    if (runtime_table) keys.push_back({0, feed.vocab, feed.dim, 0});
    if (per_layer_fed) {
      keys.push_back(
          {1, feed.vocab, feed.per_layer_width, feed.per_layer_count});
    }
    // The registrations go to the device in a long decode loop, the only
    // place this context's steps ahead pay for the tables' memory: copied
    // beside the loop, they are found here at a later invocation.
    const std::vector<TokenTableState> states = FindTokenTables(
        this, device_context_->serial(), keys,
        consecutive_invocations_ >= kTokenTableUploadInvocations);
    std::optional<RegisteredTokenTable> registered;
    std::optional<RegisteredTokenTable> per_layer;
    bool failed = false;
    size_t key = 0;
    if (runtime_table) {
      registered = states[key].table;
      failed = failed || states[key].failed;
      ++key;
    }
    if (per_layer_fed) {
      per_layer = states[key].table;
      failed = failed || states[key].failed;
    }
    if (failed) {
      feed_.pending = false;  // the failed copy said so; the step stays as is
      return {};
    }
    const bool text_missing = runtime_table && !registered.has_value();
    const bool per_layer_missing = per_layer_fed && !per_layer.has_value();
    if (text_missing || per_layer_missing) {
      if (!feed_.pending) {
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch %s: the step feed awaits the runtime's%s%s",
                   bytecode_.function_name.c_str(),
                   text_missing ? " token table" : "",
                   per_layer_missing ? " per-layer tables" : "");
      }
      feed_.pending = true;
      return {};
    }
    // Every table awaited is in hand: whatever follows, the setup is not
    // retried at the next invocation (a setup that fails, fails once, and
    // a retry would set the feed up over its live state).
    feed_.pending = false;
    if (per_layer_fed) {
      feed_.per_layer_table = static_cast<const uint8_t*>(per_layer->table);
      feed_.per_layer_scales = static_cast<const float*>(per_layer->scales);
      feed_.per_layer_bits = per_layer->bits;
      feed_.per_layer_multiplier = per_layer->multiplier;
    }
    if (runtime_table) {
      // The embedder's table, registered by the runtime.
      feed_.owns_table = false;
      feed_.table = registered->table;
      feed_.bits = registered->bits;
      if (registered->scale_block == 0) {
        feed_.row_scales = static_cast<float*>(registered->scales);
      } else {
        feed_.block_scales = static_cast<const uint16_t*>(registered->scales);
        feed_.scale_block = registered->scale_block;
      }
      feed_.multiplier = registered->multiplier;
      table_source = "the runtime";
    } else if (bytecode_.weight_store.has_value() &&
               weight_memory_table_ != nullptr && StepFeedShareTable()) {
      // The table is the head's weights, which this engine's weight memory
      // holds as the model file's bytes (MapEngineWeights found them): read
      // in place, for as long as the engine; only the row scales are copied.
      // Like the file branch below, only while the store is there: the row
      // scales point into the AOT artifact, which a retry of a setup that
      // awaited the runtime's tables finds unmapped (DetachSerializedBacking
      // resets the store with it).
      feed_.owns_table = false;
      feed_.owns_scales = true;
      feed_.table = const_cast<void*>(weight_memory_table_);
      feed_.bits = feed.table_bits;
      feed_.zero_point = feed.table_zero_point;
      feed_.multiplier = feed.multiplier;
      status = cudaMalloc(reinterpret_cast<void**>(&feed_.row_scales),
                          feed.row_scales_size);
      if (status != cudaSuccess) return fail("row scales", status);
      status = cudaMemcpy(feed_.row_scales, feed.row_scales,
                          feed.row_scales_size, cudaMemcpyHostToDevice);
      if (status != cudaSuccess) return fail("row scales copy", status);
      table_source = "the engine's weight memory";
    } else {
      // The table in the model file, by the weight store's path (the store
      // is there at the setup: it goes once the engine's weights are mapped).
      if (!bytecode_.weight_store.has_value()) return {};
      const std::string& path = bytecode_.weight_store->source_path;
      const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA dispatch %s: the step feed cannot open %s: %s",
                   bytecode_.function_name.c_str(), path.c_str(),
                   std::strerror(errno));
        return {};
      }
      std::vector<uint8_t> table(table_bytes);
      bool read_ok = true;
      for (size_t done = 0; done < table_bytes;) {
        const ssize_t result =
            pread(fd, table.data() + done, table_bytes - done,
                  static_cast<int64_t>(feed.table_offset + done));
        if (result < 0 && errno == EINTR) continue;
        if (result <= 0) {
          read_ok = false;
          break;
        }
        done += static_cast<size_t>(result);
      }
      close(fd);
      if (!read_ok) {
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA dispatch %s: the step feed cannot read the token "
                   "table (%zu bytes at %llu of %s)",
                   bytecode_.function_name.c_str(), table_bytes,
                   static_cast<unsigned long long>(feed.table_offset),
                   path.c_str());
        return {};
      }
      feed_.owns_table = true;
      feed_.owns_scales = true;
      feed_.bits = feed.table_bits;
      feed_.zero_point = feed.table_zero_point;
      feed_.multiplier = feed.multiplier;
      status = cudaMalloc(&feed_.table, table_bytes);
      if (status != cudaSuccess) return fail("table", status);
      status = cudaMemcpy(feed_.table, table.data(), table_bytes,
                          cudaMemcpyHostToDevice);
      if (status != cudaSuccess) return fail("table copy", status);
      status = cudaMalloc(reinterpret_cast<void**>(&feed_.row_scales),
                          feed.row_scales_size);
      if (status != cudaSuccess) return fail("row scales", status);
      status = cudaMemcpy(feed_.row_scales, feed.row_scales,
                          feed.row_scales_size, cudaMemcpyHostToDevice);
      if (status != cudaSuccess) return fail("row scales copy", status);
      table_source = path;
    }
    status = cudaMalloc(reinterpret_cast<void**>(&feed_.blocks_done),
                        sizeof(unsigned int));
    if (status != cudaSuccess) return fail("block counter", status);
    status = cudaMemset(feed_.blocks_done, 0, sizeof(unsigned int));
    if (status != cudaSuccess) return fail("block counter", status);
    const size_t max_k = static_cast<size_t>(LiteRtNvidiaTopKCandidatesMaxK());
    status = cudaMalloc(reinterpret_cast<void**>(&feed_.candidate_ids),
                        max_k * sizeof(int32_t));
    if (status != cudaSuccess) return fail("candidates", status);
    status = cudaMalloc(reinterpret_cast<void**>(&feed_.candidate_values),
                        max_k * sizeof(float));
    if (status != cudaSuccess) return fail("candidates", status);
    status = cudaMalloc(reinterpret_cast<void**>(&feed_.candidate_flags),
                        sizeof(int32_t));
    if (status != cudaSuccess) return fail("candidates", status);
    feed_.tiled_topk = TiledTopKEnabled();
    feed_.lazy_logits = LazyLogitsEnabled();
    if (feed_.tiled_topk && feed.vocab > 0) {
      const int ws_k = static_cast<int>(std::min<size_t>(feed.vocab, max_k));
      const size_t ws_bytes =
          LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(1, feed.vocab, ws_k);
      if (ws_bytes > 0) {
        status = cudaMalloc(&feed_.candidate_workspace, ws_bytes);
        if (status != cudaSuccess) return fail("candidate workspace", status);
        feed_.candidate_workspace_bytes = ws_bytes;
      }
    }
    for (StepFeed::Handoff& handoff : feed_.handoff) {
      status = cudaHostAlloc(reinterpret_cast<void**>(&handoff.ids),
                             max_k * sizeof(int32_t), cudaHostAllocDefault);
      if (status != cudaSuccess) return fail("handoff", status);
      status = cudaHostAlloc(reinterpret_cast<void**>(&handoff.values),
                             max_k * sizeof(float), cudaHostAllocDefault);
      if (status != cudaSuccess) return fail("handoff", status);
      status = cudaHostAlloc(reinterpret_cast<void**>(&handoff.flags),
                             sizeof(int32_t), cudaHostAllocDefault);
      if (status != cudaSuccess) return fail("handoff", status);
    }
    // A slot's mirrors: the token, the embeddings, the positions, the
    // parameter (up to 16 values), the per-layer embeddings, the local mask.
    const size_t per_layer_bytes = static_cast<size_t>(feed.per_layer_count) *
                                   feed.per_layer_width * sizeof(float);
    const size_t mirror_bytes = 16 +
                                static_cast<size_t>(feed.dim) * sizeof(float) +
                                16 + 16 * sizeof(int32_t) + per_layer_bytes +
                                static_cast<size_t>(feed.ring) + 64;
    for (StepFeedSlot& slot : feed_.slots) {
      status = cudaHostAlloc(&slot.mirror, mirror_bytes,
                             cudaHostAllocMapped | cudaHostAllocPortable);
      if (status != cudaSuccess) return fail("mirrors", status);
      std::memset(slot.mirror, 0, mirror_bytes);
      uint8_t* cursor = static_cast<uint8_t*>(slot.mirror);
      slot.token_mirror = reinterpret_cast<int32_t*>(cursor);
      cursor += 16;
      slot.embeddings_mirror = reinterpret_cast<float*>(cursor);
      cursor += static_cast<size_t>(feed.dim) * sizeof(float);
      slot.positions_mirror = reinterpret_cast<int32_t*>(cursor);
      cursor += 16;
      slot.param_mirror = reinterpret_cast<int32_t*>(cursor);
      cursor += 16 * sizeof(int32_t);
      slot.per_layer_mirror = reinterpret_cast<float*>(cursor);
      cursor += per_layer_bytes;
      slot.local_mask_mirror = cursor;
      // With timing: the profile reports a step ahead's device time.
      status = cudaEventCreateWithFlags(&slot.feed_done, cudaEventDefault);
      if (status != cudaSuccess) return fail("event", status);
      status = cudaEventCreateWithFlags(&slot.step_done, cudaEventDefault);
      if (status != cudaSuccess) return fail("event", status);
      slot.staging.assign(output_handles_.size(), nullptr);
      slot.staging_bytes.assign(output_handles_.size(), 0);
    }
    status =
        cudaEventCreateWithFlags(&feed_.yield_done, cudaEventDisableTiming);
    if (status != cudaSuccess) return fail("event", status);
    int device = -1;
    status = cudaGetDevice(&device);
    if (status != cudaSuccess) return fail("device", status);
    feed_.sampler.runtime_context = runtime_context_;
    feed_.sampler.device = device;
    feed_.sampler.stream = stream_;
    if (EnsureNvidiaGreedySamplerResources(&feed_.sampler, device, feed.vocab,
                                           /*rows=*/1) != kLiteRtStatusOk) {
      return fail("argmax workspace", cudaErrorMemoryAllocation);
    }
    feed_.enabled = true;
    const std::string scales_text =
        feed_.scale_block == 0 ? "row"
                               : "block " + std::to_string(feed_.scale_block);
    const std::string per_layer_text =
        feed.per_layer_port == litert::nvidia::kTensorRtStepFeedNoPort
            ? "no per-layer embeddings"
            : std::to_string(feed.per_layer_count) + " per-layer tables of [" +
                  std::to_string(feed.vocab) + ", " +
                  std::to_string(feed.per_layer_width) + "] INT" +
                  std::to_string(feed_.per_layer_bits);
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s: step feed ready (table [%u, %u] INT%u %zu "
               "bytes from %s, %s scales, multiplier %g, %s, ring %u, window "
               "%u, %d steps ahead, lazy logits %s)",
               bytecode_.function_name.c_str(), feed.vocab, feed.dim,
               feed_.bits,
               static_cast<size_t>(feed.vocab) * feed.dim * feed_.bits / 8,
               table_source.c_str(), scales_text.c_str(), feed_.multiplier,
               per_layer_text.c_str(), feed.ring, feed.window, kStepFeedDepth,
               feed_.lazy_logits ? "on" : "off");
    return {};
  }

  // The in-place cache outputs with a ring-sized axis, their row within a
  // slab and the slabs (K [1, ring, heads, dim]: one slab of heads * dim; the
  // transposed value cache, logical [1, heads, dim, ring] stored as
  // [1, heads, ring, dim]: heads slabs of dim; a value cache stored as
  // [1, heads, dim, ring]: heads * dim slabs of one value), from the records
  // bound now.
  Expected<void> FindCacheRows() {
    const auto& feed = *bytecode_.step_feed;
    feed_.cache_rows.clear();
    feed_.backup_bytes = 0;
    for (size_t i = 0; i < output_handles_.size(); ++i) {
      if (output_handles_[i] == 0) {
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(auto* record,
                              device_context_->GetRecord(output_handles_[i]));
      if (!record->direct_cuda_buffer || record->device_ptr == nullptr ||
          record->size == 0) {
        continue;
      }
      // A cache updated in place: the engine aliases the output to an input,
      // or the runtime bound the output to an input's buffer, which a plugin
      // that takes its caches as they are bound then updates (the quantized
      // caches).
      bool in_place = i < aliased_input_of_output_.size() &&
                      aliased_input_of_output_[i] >= 0;
      for (size_t j = 0; j < bound_input_ptrs_.size() && !in_place; ++j) {
        in_place = bound_input_ptrs_[j] == record->device_ptr;
      }
      if (!in_place) {
        continue;
      }
      LiteRtRankedTensorType type;
      if (runtime_context_->get_tensor_buffer_tensor_type(
              record->tensor_buffer, &type) != kLiteRtStatusOk ||
          type.layout.rank != 4 || type.layout.dimensions[0] != 1) {
        continue;
      }
      size_t dims[4] = {1, static_cast<size_t>(type.layout.dimensions[1]),
                        static_cast<size_t>(type.layout.dimensions[2]),
                        static_cast<size_t>(type.layout.dimensions[3])};
      if (record->transposed_value_cache_layout) std::swap(dims[2], dims[3]);
      const size_t volume = dims[1] * dims[2] * dims[3];
      // The engine's element, not the buffer's: a buffer may be larger than
      // the engine's storage of the tensor.
      const size_t elem = BytesOfDataType(
          engine_->getTensorDataType(bytecode_.output_names[i].c_str()));
      if (volume == 0 || elem == 0 || record->size < elem * volume) continue;
      int axis = 0;
      for (int k = 1; k < 4 && axis == 0; ++k) {
        if (dims[k] == feed.ring) axis = k;
      }
      if (axis == 0) continue;
      StepFeed::CacheRow row;
      row.port = i;
      row.outer = 1;
      for (int k = 1; k < axis; ++k) row.outer *= dims[k];
      row.inner_bytes = elem;
      for (int k = axis + 1; k < 4; ++k) row.inner_bytes *= dims[k];
      row.backup_offset = feed_.backup_bytes;
      feed_.backup_bytes += row.outer * row.inner_bytes;
      feed_.cache_rows.push_back(row);
    }
    feed_.rows_vectorized = true;
    for (StepFeedSlot& slot : feed_.slots) {
      if (slot.backup != nullptr) cudaFree(slot.backup);
      slot.backup = nullptr;
      slot.backed_up = false;
      if (feed_.backup_bytes != 0) {
        LITERT_RETURN_IF_ERROR(
            CudaOk(cudaMalloc(&slot.backup, feed_.backup_bytes),
                   "cudaMalloc step feed cache rows"));
      }
    }
    feed_.cache_rows_found = true;
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s: the step feed saves %zu ring cache rows "
               "(%zu bytes) before each step ahead: the ring of %u is within "
               "the window",
               bytecode_.function_name.c_str(), feed_.cache_rows.size(),
               feed_.backup_bytes, feed.ring);
    return {};
  }

  // The rows a step ahead at `slot.position` overwrites, to the slot's
  // backup; and back, after a drop. Both on the stream, in order: one launch
  // per 32 caches (LiteRtNvidiaLaunchRowCopies), or a cudaMemcpy2DAsync per
  // cache once that launch refused the rows.
  Expected<void> CopyCacheRows(StepFeedSlot& slot, bool restore) {
    const auto& feed = *bytecode_.step_feed;
    const size_t ring = feed.ring;
    const size_t row =
        static_cast<size_t>(((slot.position % static_cast<int32_t>(ring)) +
                             static_cast<int32_t>(ring)) %
                            static_cast<int32_t>(ring));
    std::vector<LiteRtNvidiaRowCopy> copies;
    copies.reserve(feed_.cache_rows.size());
    if (!restore) slot.backup_sources.assign(feed_.cache_rows.size(), nullptr);
    size_t skipped = 0;
    for (size_t c = 0; c < feed_.cache_rows.size(); ++c) {
      const StepFeed::CacheRow& cache = feed_.cache_rows[c];
      LITERT_ASSIGN_OR_RETURN(auto* record, device_context_->GetRecord(
                                                output_handles_[cache.port]));
      if (restore) {
        // The rows go back into the buffer they came from; another buffer
        // bound since (a session's own caches) keeps its own rows.
        if (c >= slot.backup_sources.size() ||
            slot.backup_sources[c] != record->device_ptr) {
          ++skipped;
          continue;
        }
      } else {
        slot.backup_sources[c] = record->device_ptr;
      }
      char* in_cache =
          static_cast<char*>(record->device_ptr) + row * cache.inner_bytes;
      char* backup = static_cast<char*>(slot.backup) + cache.backup_offset;
      const uint32_t pitch = static_cast<uint32_t>(ring * cache.inner_bytes);
      const uint32_t width = static_cast<uint32_t>(cache.inner_bytes);
      const uint32_t height = static_cast<uint32_t>(cache.outer);
      if (restore) {
        copies.push_back({backup, in_cache, width, pitch, width, height});
      } else {
        copies.push_back({in_cache, backup, pitch, width, width, height});
      }
    }
    if (restore && skipped != 0 && feed_.rebound_logged < 4) {
      ++feed_.rebound_logged;
      LITERT_LOG(
          LITERT_INFO,
          "NVIDIA dispatch %s: %zu of %zu cache buffers are not the ones a "
          "step ahead saved rows from: those rows stay where they are",
          bytecode_.function_name.c_str(), skipped, feed_.cache_rows.size());
    }
    if (copies.empty()) {
      slot.backed_up = !restore;
      return {};
    }
    cudaError_t copied = cudaErrorInvalidValue;
    if (feed_.rows_vectorized) {
      copied = LiteRtNvidiaLaunchRowCopies(
          copies.data(), static_cast<int>(copies.size()), stream_);
    }
    if (copied == cudaErrorInvalidValue) {
      feed_.rows_vectorized = false;
      for (const LiteRtNvidiaRowCopy& copy : copies) {
        copied = cudaMemcpy2DAsync(copy.dst, copy.dst_pitch, copy.src,
                                   copy.src_pitch, copy.width, copy.height,
                                   cudaMemcpyDeviceToDevice, stream_);
        if (copied != cudaSuccess) break;
      }
    }
    LITERT_RETURN_IF_ERROR(
        CudaOk(copied, restore ? "cache rows back" : "cache rows"));
    slot.backed_up = !restore;
    return {};
  }

  // Another context of this device is about to run (a prefill, or a step of
  // another signature) while steps ahead are in flight: the ring rows they
  // overwrote go back first, on this context's stream, and the other
  // context's stream waits for that. The steps ahead stay in flight until
  // this context's next invocation, which verifies and drops them (another
  // position by then, after the other context's work).
  Expected<void> YieldStepsAhead(cudaStream_t other) {
    bool restored = false;
    for (int k = 0; k < feed_.in_flight; ++k) {
      StepFeedSlot& slot = feed_.slots[(feed_.head + k) % kStepFeedDepth];
      if (slot.backed_up) {
        LITERT_RETURN_IF_ERROR(CopyCacheRows(slot, /*restore=*/true));
        restored = true;
      }
    }
    if (feed_.lazy_logits) {
      bool logits_restored = false;
      CudaTensorBufferRegistry::Get().RestoreDeviceSnapshotOwnerForYield(
          this, stream_, &logits_restored);
      restored = restored || logits_restored;
    }
    cudaEvent_t done = LastStepAheadEvent();
    if (restored && feed_.yield_done != nullptr) {
      LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(feed_.yield_done, stream_),
                                    "cudaEventRecord rows put back"));
      done = feed_.yield_done;
    }
    if (done != nullptr) {
      LITERT_RETURN_IF_ERROR(CudaOk(cudaStreamWaitEvent(other, done, 0),
                                    "cudaStreamWaitEvent steps ahead yielded"));
    }
    feed_.yielded = true;
    ++feed_.yields;
    return {};
  }

  // The newest step ahead's event, for the waits.
  cudaEvent_t LastStepAheadEvent() const {
    if (feed_.in_flight == 0) return nullptr;
    return feed_.slots[(feed_.head + feed_.in_flight - 1) % kStepFeedDepth]
        .step_done;
  }

  void DestroyStepFeed() {
    if (cudaEvent_t last = LastStepAheadEvent(); last != nullptr) {
      cudaEventSynchronize(last);
    }
    feed_.in_flight = 0;
    litert::nvidia::LogitsTransferStats logits_stats;
    if (feed_.enabled || feed_.speculated != 0 ||
        feed_.snapshot_handle != nullptr) {
      device_context_->ClearStepAhead(this);
      bool snapshot_restored = false;
      CudaTensorBufferRegistry::Get().RestoreAndClearDeviceSnapshotOwner(
          this, stream_, &snapshot_restored, &logits_stats);
      if (snapshot_restored && stream_ != nullptr) {
        cudaStreamSynchronize(stream_);
      }
    }
    logits_stats.prefetch_downloads = feed_.logits_prefetch_downloads;
    if (feed_.enabled || feed_.speculated != 0) {
      LITERT_LOG(
          LITERT_INFO,
          "NVIDIA dispatch %s: step feed ran %llu steps ahead: %llu "
          "taken, %llu missed, %llu yielded to another context, %llu "
          "sampled on the device, lazy logits %s (%llu logits "
          "downloads, %llu logits host reads)%s",
          bytecode_.function_name.c_str(),
          static_cast<unsigned long long>(feed_.speculated),
          static_cast<unsigned long long>(feed_.hits),
          static_cast<unsigned long long>(feed_.misses),
          static_cast<unsigned long long>(feed_.yields),
          static_cast<unsigned long long>(feed_.sampled),
          feed_.lazy_logits ? "on" : "off",
          static_cast<unsigned long long>(logits_stats.total_downloads()),
          static_cast<unsigned long long>(logits_stats.snapshot_host_reads),
          feed_.stopped ? " (stopped)" : "");
    }
    for (void*& ptr : feed_.logits_snapshots) {
      if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
    }
    feed_.logits_snapshot_bytes = 0;
    feed_.snapshot_handle = nullptr;
    for (StepFeedSlot& slot : feed_.slots) {
      if (slot.feed_done != nullptr) cudaEventDestroy(slot.feed_done);
      if (slot.step_done != nullptr) cudaEventDestroy(slot.step_done);
      if (slot.mirror != nullptr) cudaFreeHost(slot.mirror);
      if (slot.global_mask_mirror != nullptr)
        std::free(slot.global_mask_mirror);
      for (void* staging : slot.staging) {
        if (staging != nullptr) cudaFreeHost(staging);
      }
      if (slot.backup != nullptr) cudaFree(slot.backup);
      slot = StepFeedSlot();
    }
    feed_.cache_rows.clear();
    feed_.backup_bytes = 0;
    feed_.cache_rows_found = false;
    feed_.restores_rows = false;
    if (feed_.yield_done != nullptr) cudaEventDestroy(feed_.yield_done);
    feed_.yield_done = nullptr;
    feed_.yielded = false;
    feed_.sampler.stream =
        nullptr;  // the context's stream is not the sampler's to destroy
    DestroyNvidiaGreedySamplerResources(&feed_.sampler);
    ClearHandoff();
    if (feed_.blocks_done != nullptr) cudaFree(feed_.blocks_done);
    if (feed_.candidate_ids != nullptr) cudaFree(feed_.candidate_ids);
    if (feed_.candidate_values != nullptr) cudaFree(feed_.candidate_values);
    if (feed_.candidate_flags != nullptr) cudaFree(feed_.candidate_flags);
    if (feed_.candidate_workspace != nullptr) {
      cudaFree(feed_.candidate_workspace);
    }
    for (StepFeed::Handoff& handoff : feed_.handoff) {
      if (handoff.ids != nullptr) cudaFreeHost(handoff.ids);
      if (handoff.values != nullptr) cudaFreeHost(handoff.values);
      if (handoff.flags != nullptr) cudaFreeHost(handoff.flags);
    }
    if (feed_.owns_scales && feed_.row_scales != nullptr) {
      cudaFree(feed_.row_scales);
    }
    if (feed_.owns_table && feed_.table != nullptr) cudaFree(feed_.table);
    const bool stopped = feed_.stopped;
    const bool pending = feed_.pending;  // the table may still be registered
    const uint64_t counts[4] = {feed_.speculated, feed_.hits, feed_.misses,
                                feed_.sampled};
    feed_ = StepFeed();
    feed_.stopped = stopped;
    feed_.pending = pending;
    feed_.speculated = counts[0];
    feed_.hits = counts[1];
    feed_.misses = counts[2];
    feed_.sampled = counts[3];
  }

  // The device buffer and the bytes of the feed's input at `port`
  // (kTensorRtStepFeedNoPort: none).
  Expected<LiteRtDispatchDeviceContextT::Record*> FeedRecord(uint32_t port) {
    if (port == litert::nvidia::kTensorRtStepFeedNoPort ||
        port >= input_handles_.size() || input_handles_[port] == 0) {
      return nullptr;
    }
    LITERT_ASSIGN_OR_RETURN(auto* record,
                            device_context_->GetRecord(input_handles_[port]));
    if (!record->direct_cuda_buffer || record->transient_device_ptr ||
        record->device_ptr == nullptr) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "A step feed input is not a device buffer");
    }
    return record;
  }

  // Why the host's inputs are not the step ahead's: logged for the first
  // misses.
  void LogStepFeedMiss(const char* what, uint32_t port, size_t at,
                       double host_value, double mirror_value) {
    if (feed_.misses >= 8) return;
    const StepFeedSlot& slot = feed_.slots[feed_.head];
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s: the step ahead's %s (port %u) is not the "
               "host's at byte %zu: host %g, step ahead %g (position %d, "
               "token %d, handoff k %d)",
               bytecode_.function_name.c_str(), what, port, at, host_value,
               mirror_value, slot.positions_mirror[0], slot.token_mirror[0],
               feed_.handoff[slot.handoff].k);
  }

  // On an embeddings miss: the token the step ahead used against the argmax
  // of the logits the host read (its host copy), to tell a sampler that is
  // not greedy from a stale read.
  void DiagnoseEmbeddingsMiss(const StepFeedSlot& slot) {
    if (feed_.misses >= 8) return;
    const auto& feed = *bytecode_.step_feed;
    // The slot's handoff set is written on the stream after its step (before
    // step_done): read after that event, as every handoff is.
    if (slot.step_done != nullptr) cudaEventSynchronize(slot.step_done);
    {
      // The selection this step ahead made from its own logits for the step
      // after it (the token it used came from the selection before it):
      // ties among the candidates reorder the CPU's sort by probability.
      const StepFeed::Handoff& handoff = feed_.handoff[slot.handoff];
      int ties = 0;
      for (int i = 1; i < handoff.k; ++i) {
        if (handoff.values[i] == handoff.values[i - 1]) ++ties;
      }
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the step ahead at position %d used "
                 "token %d; its own selection for the next step: %d "
                 "candidates (flag %d, %d ties; the first %d %d %d, values "
                 "%g %g %g)",
                 bytecode_.function_name.c_str(), slot.positions_mirror[0] - 1,
                 slot.token_mirror[0], handoff.k,
                 handoff.k > 0 ? handoff.flags[0] : -1, ties,
                 handoff.k > 0 ? handoff.ids[0] : -1,
                 handoff.k > 1 ? handoff.ids[1] : -1,
                 handoff.k > 2 ? handoff.ids[2] : -1,
                 handoff.k > 0 ? handoff.values[0] : 0.0f,
                 handoff.k > 1 ? handoff.values[1] : 0.0f,
                 handoff.k > 2 ? handoff.values[2] : 0.0f);
    }
    auto record =
        device_context_->GetRecord(output_handles_[feed.logits_output_port]);
    if (!record.HasValue()) return;
    const size_t count = feed.vocab;
    std::vector<uint8_t> host((*record)->size);
    if (!CudaTensorBufferRegistry::Get().ReadCurrentOrSnapshot(
            (*record)->cuda_handle, host.data(), host.size())) {
      return;
    }
    int32_t best = -1;  // first maximum, the logits read as their type
    if (host.size() == count * sizeof(float)) {
      const float* values = reinterpret_cast<const float*>(host.data());
      float best_value = -INFINITY;
      for (size_t i = 0; i < count; ++i) {
        if (values[i] > best_value) {
          best_value = values[i];
          best = static_cast<int32_t>(i);
        }
      }
    } else if (host.size() == count * sizeof(uint16_t)) {
      const uint16_t* bits = reinterpret_cast<const uint16_t*>(host.data());
      float best_value = -INFINITY;
      for (size_t i = 0; i < count; ++i) {
        const float half = __half2float_host(bits[i]);
        if (half > best_value) {
          best_value = half;
          best = static_cast<int32_t>(i);
        }
      }
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s: the step ahead used token %d; the host "
               "copy of the logits (%zu bytes) has first-maximum argmax %d "
               "at position %d",
               bytecode_.function_name.c_str(), slot.token_mirror[0],
               host.size(), best, slot.positions_mirror[0] - 1);
  }

  // Whether the host's inputs for this step are the ones the oldest step
  // ahead used: the bindings, no host write to the logits, every host write
  // to a fed input matching its mirror (and clean afterwards), no other
  // input written.
  Expected<bool> VerifyStepFeedInputs() {
    const auto& feed = *bytecode_.step_feed;
    const StepFeedSlot& slot = feed_.slots[feed_.head];
    for (size_t i = 0; i < input_handles_.size(); ++i) {
      if (input_handles_[i] == 0) continue;
      auto record = device_context_->GetRecord(input_handles_[i]);
      if (!record.HasValue() || i >= bound_input_ptrs_.size() ||
          (*record)->device_ptr != bound_input_ptrs_[i]) {
        LogStepFeedMiss("input binding", static_cast<uint32_t>(i), 0, 0, 0);
        return false;
      }
    }
    for (size_t i = 0; i < output_handles_.size(); ++i) {
      if (output_handles_[i] == 0) continue;
      auto record = device_context_->GetRecord(output_handles_[i]);
      if (!record.HasValue() || i >= bound_output_ptrs_.size() ||
          (*record)->device_ptr != bound_output_ptrs_[i]) {
        LogStepFeedMiss("output binding", static_cast<uint32_t>(i), 0, 0, 0);
        return false;
      }
    }
    auto& registry = CudaTensorBufferRegistry::Get();
    {
      // The logits: a constraint's mask or a penalty.
      auto record =
          device_context_->GetRecord(output_handles_[feed.logits_output_port]);
      if (record.HasValue() && registry.AnyHostNewer((*record)->cuda_handle)) {
        LogStepFeedMiss("logits (written by the host)", feed.logits_output_port,
                        0, 0, 0);
        return false;
      }
    }
    std::vector<void*> verified;  // confirmed once every input matched
    const auto verify = [&](const char* what, uint32_t port, const void* mirror,
                            size_t bytes, size_t element) -> Expected<bool> {
      auto record_or = FeedRecord(port);
      if (!record_or.HasValue()) {
        // Rebound to host memory since the steps ahead ran: a miss.
        LogStepFeedMiss("input binding (not a device buffer)", port, 0, 0, 0);
        return false;
      }
      auto* record = *record_or;
      if (record == nullptr) return true;
      const size_t compared = std::min(bytes, record->size);
      if (registry.VerifyHostWrite(record->cuda_handle, mirror, compared)) {
        verified.push_back(record->cuda_handle);
        return true;
      }
      std::vector<uint8_t> host(compared);
      size_t at = compared;
      double host_value = 0.0;
      double mirror_value = 0.0;
      if (registry.ReadHostCopy(record->cuda_handle, host.data(), compared)) {
        const auto* expected = static_cast<const uint8_t*>(mirror);
        for (size_t i = 0; i < compared; ++i) {
          if (host[i] == expected[i]) continue;
          at = i - i % element;
          if (element == 4 && (what[0] == 'e' || what[0] == 'p')) {
            float h = 0.0f, m = 0.0f;
            std::memcpy(&h, host.data() + at, 4);
            std::memcpy(&m, expected + at, 4);
            host_value = h;
            mirror_value = m;
          } else if (element == 4) {
            int32_t h = 0, m = 0;
            std::memcpy(&h, host.data() + at, 4);
            std::memcpy(&m, expected + at, 4);
            host_value = h;
            mirror_value = m;
          } else {
            host_value = host[i];
            mirror_value = expected[i];
          }
          break;
        }
      }
      LogStepFeedMiss(what, port, at, host_value, mirror_value);
      if (what[0] == 'e') DiagnoseEmbeddingsMiss(slot);
      return false;
    };
    LITERT_ASSIGN_OR_RETURN(
        bool ok,
        verify("embeddings", feed.embeddings_port, slot.embeddings_mirror,
               static_cast<size_t>(feed.dim) * sizeof(float), 4));
    if (!ok) return false;
    LITERT_ASSIGN_OR_RETURN(
        ok, verify("positions", feed.positions_port, slot.positions_mirror,
                   sizeof(int32_t), 4));
    if (!ok) return false;
    LITERT_ASSIGN_OR_RETURN(
        ok,
        verify("param", feed.param_port, slot.param_mirror,
               static_cast<size_t>(feed_.param_count) * sizeof(int32_t), 4));
    if (!ok) return false;
    LITERT_ASSIGN_OR_RETURN(ok, verify("local mask", feed.local_mask_port,
                                       slot.local_mask_mirror, feed.ring, 1));
    if (!ok) return false;
    LITERT_ASSIGN_OR_RETURN(
        ok, verify("global mask", feed.global_mask_port,
                   slot.global_mask_mirror, feed_.global_bytes, 1));
    if (!ok) return false;
    LITERT_ASSIGN_OR_RETURN(ok,
                            verify("per-layer embeddings", feed.per_layer_port,
                                   slot.per_layer_mirror,
                                   static_cast<size_t>(feed.per_layer_count) *
                                       feed.per_layer_width * sizeof(float),
                                   4));
    if (!ok) return false;
    for (size_t i = 0; i < input_handles_.size(); ++i) {
      if (input_handles_[i] == 0) continue;
      auto record = device_context_->GetRecord(input_handles_[i]);
      if (record.HasValue() && (*record)->direct_cuda_buffer &&
          std::find(verified.begin(), verified.end(), (*record)->cuda_handle) ==
              verified.end() &&
          registry.AnyHostNewer((*record)->cuda_handle)) {
        LogStepFeedMiss("other input (written by the host)",
                        static_cast<uint32_t>(i), 0, 0, 0);
        return false;
      }
    }
    if (const uint64_t every = StepFeedForcedMissEvery();
        every != 0 && (feed_.hits + feed_.misses + 1) % every == 0) {
      if (feed_.misses < 8) {
        LITERT_LOG(
            LITERT_INFO,
            "NVIDIA dispatch %s: the step ahead at position %d is "
            "declared a miss (LITERT_NVIDIA_DISPATCH_STEP_FEED_FORCE_MISS"
            "=%llu)",
            bytecode_.function_name.c_str(),
            feed_.slots[feed_.head].positions_mirror[0],
            static_cast<unsigned long long>(every));
      }
      return false;
    }
    // Every fed input the host wrote is what the step ahead used: nothing
    // to upload for this step.
    for (void* handle : verified) registry.ConfirmHostWrite(handle);
    return true;
  }

  // After a step's work on the stream: the outputs the host has read before
  // (their host copies exist and are pinned) are copied there now, so the
  // host's next read needs no download of its own and a step run ahead may
  // overwrite the device copy. LiteRT-LM reads the logits every step: the
  // copy (half a megabyte at a 262k vocabulary) and the lock's own
  // synchronization were most of its time between the steps. A step ahead
  // copies into its slot's pinned staging instead (the host may still be
  // reading the previous step's host copy); the staging goes to the host
  // copy when the host takes the step.
  // LITERT_NVIDIA_DISPATCH_PREFETCH_OUTPUTS=0 leaves the reads to the lock.
  static bool PrefetchOutputsEnabled() {
    static const bool enabled = [] {
      const char* value =
          std::getenv("LITERT_NVIDIA_DISPATCH_PREFETCH_OUTPUTS");
      return value == nullptr || value[0] == '\0' ||
             std::strcmp(value, "0") != 0;
    }();
    return enabled;
  }

  // `d2h_copies` (null: not asked) is added the copies enqueued.
  Expected<void> PrefetchReadOutputs(StepFeedSlot* slot,
                                     bool skip_feed_logits = false,
                                     bool skip_draft_logits = false,
                                     int* d2h_copies = nullptr) {
    if (slot == nullptr) prefetched_.clear();
    if (!PrefetchOutputsEnabled()) return {};
    constexpr size_t kMaxPrefetchBytes = 8u << 20;
    for (size_t i = 0; i < output_handles_.size(); ++i) {
      if (bytecode_.step_feed.has_value() &&
          litert::nvidia::ShouldSkipLogitsPrefetch(
              feed_.enabled && !feed_.stopped && feed_.lazy_logits, i,
              bytecode_.step_feed->logits_output_port, skip_feed_logits)) {
        continue;
      }
      if (litert::nvidia::ShouldSkipLogitsPrefetch(
              draft_.enabled && !draft_.chain.stopped(), i, draft_.logits_port,
              skip_draft_logits)) {
        continue;
      }
      // Never prefetch state outputs (in-place aliased KV caches, outputs
      // staged because they share an input's memory, and states a plugin
      // updates in the input's buffer): a one-time host read such as
      // SaveContext gives them a pinned host cache, and prefetching would
      // copy every small ring or recurrent state back to the host on every
      // decode and verify step.
      if ((i < aliased_input_of_output_.size() &&
           aliased_input_of_output_[i] >= 0) ||
          (i < staged_outputs_.size() &&
           staged_outputs_[i].target != nullptr) ||
          (i < bound_in_place_.size() && bound_in_place_[i])) {
        continue;
      }
      const auto handle = output_handles_[i];
      if (handle == 0) continue;
      LITERT_ASSIGN_OR_RETURN(auto* record, device_context_->GetRecord(handle));
      if (!record->direct_cuda_buffer || record->device_ptr == nullptr ||
          record->size == 0 || record->size > kMaxPrefetchBytes) {
        continue;
      }
      const auto target = CudaTensorBufferRegistry::Get().FindPrefetchTarget(
          record->device_ptr, record->size);
      if (!target.has_value()) continue;
      void* destination = target->host_cache;
      if (slot != nullptr) {
        if (slot->staging.size() != output_handles_.size()) {
          slot->staging.assign(output_handles_.size(), nullptr);
          slot->staging_bytes.assign(output_handles_.size(), 0);
        }
        if (slot->staging[i] == nullptr ||
            slot->staging_bytes[i] < record->size) {
          if (slot->staging[i] != nullptr) cudaFreeHost(slot->staging[i]);
          slot->staging[i] = nullptr;
          slot->staging_bytes[i] = 0;
          if (cudaMallocHost(&slot->staging[i], record->size) != cudaSuccess) {
            slot->staging[i] = nullptr;
            continue;
          }
          slot->staging_bytes[i] = record->size;
        }
        destination = slot->staging[i];
      }
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMemcpyAsync(destination, record->device_ptr, record->size,
                                 cudaMemcpyDeviceToHost, stream_),
                 "cudaMemcpyAsync output prefetch"));
      if (d2h_copies != nullptr) ++*d2h_copies;
      if (feed_.enabled && !feed_.stopped && bytecode_.step_feed.has_value() &&
          i == bytecode_.step_feed->logits_output_port) {
        ++feed_.logits_prefetch_downloads;
      }
      if (slot == nullptr) {
        prefetched_.push_back(target->info);
      } else {
        slot->prefetched.push_back({i, target->info, target->bytes});
      }
    }
    return {};
  }

  // Once the stream reached the prefetches of the step the host ran: the
  // host copies hold the outputs.
  void MarkPrefetched() {
    for (CudaTensorBufferInfo* target : prefetched_) {
      CudaTensorBufferRegistry::Get().MarkHostCurrent(target);
    }
    prefetched_.clear();
  }

  // The host takes a step ahead: its staged outputs go to their host copies.
  void TakePrefetched(StepFeedSlot& slot) {
    for (const auto& prefetched : slot.prefetched) {
      CudaTensorBufferRegistry::Get().CopyAndMarkHostCurrent(
          prefetched.target, slot.staging[prefetched.port], prefetched.bytes);
    }
    slot.prefetched.clear();
  }

  // After a step's work on the stream: the feed's greedy argmax of the
  // logits. Nothing when the feed is off or a sampler takes the logits'
  // argmax from the invocation (FusedGreedyRegistry).
  // The feed's token selection of the step the host samples next, for the
  // host (StepHandoff): the set's pinned copies, complete once the step is
  // synchronized or taken.
  void PublishHandoff(int set) {
    const auto& feed = *bytecode_.step_feed;
    auto record =
        device_context_->GetRecord(output_handles_[feed.logits_output_port]);
    if (!record.HasValue()) return;
    const StepFeed::Handoff& handoff = feed_.handoff[set];
    StepHandoffRegistry::Get().Set(
        (*record)->device_ptr,
        StepHandoff{handoff.ids, handoff.values, handoff.flags, handoff.k,
                    LastStepAheadEvent()});
  }
  void ClearHandoff() {
    if (!bytecode_.step_feed.has_value() || output_handles_.empty()) return;
    const auto& feed = *bytecode_.step_feed;
    if (feed.logits_output_port >= output_handles_.size()) return;
    auto record =
        device_context_->GetRecord(output_handles_[feed.logits_output_port]);
    if (record.HasValue())
      StepHandoffRegistry::Get().Clear((*record)->device_ptr);
  }

  // The token of the logits the step just enqueued leaves, on the device:
  // the host's next sample but `uniform_offset` (0: the step the host
  // invoked, 1: the first step ahead, ...). The session's sampling when it
  // said how it samples and gave that draw (step_sampler_c_api.h): its
  // candidates and arithmetic on the device; otherwise the argmax. What was
  // selected goes to the next handoff set, noted on `slot` (a step ahead)
  // or as the host's own step's.
  // `d2h_copies` (null: not asked) is added the device-to-host copies
  // enqueued.
  Expected<void> EnqueueFeedToken(int uniform_offset, StepFeedSlot* slot,
                                  int* d2h_copies = nullptr) {
    feed_.argmax_ready = false;
    if (!feed_.enabled || feed_.stopped) return {};
    const auto& feed = *bytecode_.step_feed;
    LITERT_ASSIGN_OR_RETURN(
        auto* logits,
        device_context_->GetRecord(output_handles_[feed.logits_output_port]));
    if (!logits->direct_cuda_buffer || logits->device_ptr == nullptr) {
      return {};
    }
    const int set = feed_.next_handoff;
    feed_.next_handoff = (set + 1) % (kStepFeedDepth + 2);
    if (slot != nullptr) {
      slot->handoff = set;
    } else {
      feed_.host_handoff = set;
    }
    StepFeed::Handoff& handoff = feed_.handoff[set];
    handoff.k = 0;
    const size_t count = feed.vocab;
    const bool f32 = logits->size == count * sizeof(float);
    const bool f16 = logits->size == count * sizeof(uint16_t);
    int32_t k = 1;
    float p = 1.0f;
    float temperature = 1.0f;
    double uniform = 0.0;
    {
      auto& state = GetStepSamplerState();
      std::lock_guard<std::mutex> lock(state.mutex);
      if (state.k > 1 && uniform_offset >= 0 && uniform_offset < state.count) {
        k = state.k;
        p = state.p;
        temperature = state.temperature;
        uniform = state.uniforms[uniform_offset];
      }
    }
    if (k > 1 && k <= LiteRtNvidiaTopKCandidatesMaxK() && (f32 || f16) &&
        static_cast<size_t>(k) <= count) {
      const cudaError_t selected = LaunchTopKCandidateRows(
          logits->device_ptr, f16, /*rows=*/1, count, k, feed_.candidate_ids,
          feed_.candidate_values, feed_.candidate_flags,
          feed_.candidate_workspace, feed_.candidate_workspace_bytes,
          feed_.tiled_topk, stream_);
      LITERT_RETURN_IF_ERROR(CudaOk(selected, "Launch step feed candidates"));
      LITERT_RETURN_IF_ERROR(
          CudaOk(LiteRtNvidiaLaunchStepSample(
                     feed_.candidate_ids, feed_.candidate_values,
                     feed_.candidate_flags, k, p, temperature, uniform,
                     feed_.sampler.device_result, stream_),
                 "Launch step feed sample"));
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMemcpyAsync(handoff.ids, feed_.candidate_ids,
                                 static_cast<size_t>(k) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cudaMemcpyAsync step feed candidates"));
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMemcpyAsync(handoff.values, feed_.candidate_values,
                                 static_cast<size_t>(k) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_),
                 "cudaMemcpyAsync step feed candidates"));
      LITERT_RETURN_IF_ERROR(CudaOk(
          cudaMemcpyAsync(handoff.flags, feed_.candidate_flags, sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream_),
          "cudaMemcpyAsync step feed candidates"));
      if (d2h_copies != nullptr) *d2h_copies += 3;
      handoff.k = k;
      ++feed_.sampled;
      feed_.argmax_ready = true;
      return {};
    }
    cudaError_t launch_status = cudaErrorInvalidValue;
    if (f32) {
      launch_status = LiteRtNvidiaLaunchF32ArgMaxRows(
          static_cast<const float*>(logits->device_ptr), 1, count,
          feed_.sampler.workspace, feed_.sampler.workspace_bytes,
          feed_.sampler.device_result, stream_);
    } else if (f16) {
      launch_status = LiteRtNvidiaLaunchF16ArgMaxRows(
          static_cast<const uint16_t*>(logits->device_ptr), 1, count,
          feed_.sampler.workspace, feed_.sampler.workspace_bytes,
          feed_.sampler.device_result, stream_);
    }
    LITERT_RETURN_IF_ERROR(CudaOk(launch_status, "Launch step feed argmax"));
    LITERT_RETURN_IF_ERROR(CudaOk(
        cudaMemcpyAsync(handoff.ids, feed_.sampler.device_result,
                        sizeof(int32_t), cudaMemcpyDeviceToHost, stream_),
        "cudaMemcpyAsync step feed argmax"));
    if (d2h_copies != nullptr) ++*d2h_copies;
    handoff.flags[0] = 0;
    handoff.k = 1;
    feed_.argmax_ready = true;
    return {};
  }

  // Allocates the kStepFeedDepth + 2 device snapshot buffers for the step
  // feed's logits (indexed identically to feed_.handoff) when needed.
  bool EnsureFeedLogitsSnapshots(size_t bytes) {
    if (bytes == 0) return false;
    if (feed_.logits_snapshot_bytes >= bytes &&
        feed_.logits_snapshots[0] != nullptr) {
      return true;
    }
    if (stream_ != nullptr && cudaStreamSynchronize(stream_) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    CudaTensorBufferRegistry::Get().ClearDeviceSnapshotOwner(this);
    for (void*& ptr : feed_.logits_snapshots) {
      if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
    }
    feed_.logits_snapshot_bytes = 0;
    for (void*& ptr : feed_.logits_snapshots) {
      if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        for (void*& cleanup : feed_.logits_snapshots) {
          if (cleanup != nullptr) {
            cudaFree(cleanup);
            cleanup = nullptr;
          }
        }
        return false;
      }
    }
    feed_.logits_snapshot_bytes = bytes;
    return true;
  }

  // Enqueues a device-to-device copy of the step feed's logits into snapshot
  // set `set` on `stream_`. Returns false (and stops the feed on allocation
  // failure) if the logits cannot be snapshotted.
  Expected<bool> EnqueueFeedLogitsSnapshot(int set) {
    if (!feed_.enabled || feed_.stopped || !feed_.lazy_logits ||
        !bytecode_.step_feed.has_value() || set < 0 ||
        set >= kStepFeedDepth + 2) {
      return false;
    }
    const auto& feed = *bytecode_.step_feed;
    if (feed.logits_output_port >= output_handles_.size() ||
        output_handles_[feed.logits_output_port] == 0) {
      return false;
    }
    auto logits_or =
        device_context_->GetRecord(output_handles_[feed.logits_output_port]);
    if (!logits_or.HasValue()) return false;
    auto* logits = *logits_or;
    if (!logits->direct_cuda_buffer || logits->device_ptr == nullptr ||
        logits->device_ptr != logits->cuda_handle || logits->size == 0) {
      return false;
    }
    if (feed_.snapshot_handle != nullptr &&
        feed_.snapshot_handle != logits->cuda_handle) {
      CudaTensorBufferRegistry::Get().RestoreAndClearDeviceSnapshotOwner(
          this, stream_, nullptr, nullptr);
      feed_.snapshot_handle = nullptr;
    }
    if (!EnsureFeedLogitsSnapshots(logits->size)) {
      feed_.stopped = true;
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: cannot allocate %zu-byte device logits "
                 "snapshots: step feed off",
                 bytecode_.function_name.c_str(), logits->size);
      return false;
    }
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpyAsync(feed_.logits_snapshots[set], logits->device_ptr,
                               logits->size, cudaMemcpyDeviceToDevice, stream_),
               "cudaMemcpyAsync step feed logits snapshot"));
    return true;
  }

  // Publishes snapshot `set` as the logits buffer's active device snapshot
  // after its producing step has synchronized.
  void PublishFeedLogitsSnapshot(int set) {
    if (!bytecode_.step_feed.has_value() || set < 0 ||
        set >= kStepFeedDepth + 2 || feed_.logits_snapshots[set] == nullptr) {
      return;
    }
    const auto& feed = *bytecode_.step_feed;
    if (feed.logits_output_port >= output_handles_.size() ||
        output_handles_[feed.logits_output_port] == 0) {
      return;
    }
    auto logits_or =
        device_context_->GetRecord(output_handles_[feed.logits_output_port]);
    if (!logits_or.HasValue()) return;
    auto* logits = *logits_or;
    if (!logits->direct_cuda_buffer ||
        logits->device_ptr != logits->cuda_handle ||
        feed_.logits_snapshot_bytes < logits->size) {
      return;
    }
    CudaTensorBufferRegistry::Get().SetDeviceSnapshot(
        logits->cuda_handle, feed_.logits_snapshots[set], logits->size, this);
    feed_.snapshot_handle = logits->cuda_handle;
  }

  // Runs the steps ahead the slots allow, each over the greedy token of the
  // step before it: the feed kernel into the slot's mirrors, the step, its
  // argmax, its prefetches, its event. Nothing runs ahead without the last
  // step's argmax or after the feed stopped.
  // The logits' host copy is pinned while the feed runs, so that a step's
  // prefetch lands in it and the host's reads never touch the live buffer a
  // step ahead overwrites. False: the feed is off (no pinned copy), logged
  // once.
  bool EnsureFeedLogitsPinned() {
    if (!feed_.enabled || feed_.stopped || !bytecode_.step_feed.has_value()) {
      return false;
    }
    const auto& feed = *bytecode_.step_feed;
    if (feed.logits_output_port >= output_handles_.size() ||
        output_handles_[feed.logits_output_port] == 0) {
      return false;
    }
    auto logits =
        device_context_->GetRecord(output_handles_[feed.logits_output_port]);
    if (!logits.HasValue()) return false;
    if ((*logits)->direct_cuda_buffer &&
        !CudaTensorBufferRegistry::Get().EnsurePinnedHostCache(
            (*logits)->cuda_handle)) {
      feed_.stopped = true;
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the step feed needs a pinned host copy "
                 "of the logits and has none: off",
                 bytecode_.function_name.c_str());
      return false;
    }
    return true;
  }

  Expected<void> SpeculateNextStep() {
    if (!feed_.enabled || feed_.stopped || !feed_.argmax_ready) return {};
    if (UpdatesStateInPlace()) {
      // A step ahead advances such a state, and a dropped one (a miss, the
      // end of the response) cannot be undone as the ring rows are: the
      // whole state changes every step. Saving it before each step ahead
      // would cost more than the steps ahead save (Qwen 3.8 27B: 150 MB per
      // step against 1% of the decode time), so the feed stays off.
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: no steps ahead: the step rewrites %zu "
                 "states in place",
                 bytecode_.function_name.c_str(), states_in_place_);
      feed_.stopped = true;
      return {};
    }
    {
      // The session's sampler says how it samples at its first sample, after
      // the first step: until then, or past the second step, the argmax.
      auto& state = GetStepSamplerState();
      std::lock_guard<std::mutex> lock(state.mutex);
      if (!state.told && invocation_count_ <= 2) return {};
    }
    // A step ahead pays only in a decode loop, where the host asks for this
    // context's next step right after this one. Always-on speculative
    // decoding runs the verifier between two plain steps: no step ahead would
    // be taken, and the first one launched there costs seconds (12B MTP:
    // 2.4 s at 30K, 26 s at 128K). None until the context ran twice in a
    // row, as it does in adaptive speculative decoding's plain stretches.
    if (consecutive_invocations_ < 2) return {};
    const auto& feed = *bytecode_.step_feed;
    for (const uint32_t port :
         {feed.embeddings_port, feed.positions_port, feed.param_port,
          feed.local_mask_port, feed.global_mask_port, feed.per_layer_port}) {
      // A fed input bound to host memory, or to a transient buffer: the
      // feed cannot write it in place, and declines (the step ran as asked).
      if (!FeedRecord(port).HasValue()) {
        feed_.stopped = true;
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch %s: the step feed's input at port %u is "
                   "not a device buffer: off",
                   bytecode_.function_name.c_str(), port);
        return {};
      }
    }
    LITERT_ASSIGN_OR_RETURN(auto* embeddings, FeedRecord(feed.embeddings_port));
    LITERT_ASSIGN_OR_RETURN(auto* positions, FeedRecord(feed.positions_port));
    LITERT_ASSIGN_OR_RETURN(auto* param, FeedRecord(feed.param_port));
    LITERT_ASSIGN_OR_RETURN(auto* local_mask, FeedRecord(feed.local_mask_port));
    LITERT_ASSIGN_OR_RETURN(auto* global_mask,
                            FeedRecord(feed.global_mask_port));
    LITERT_ASSIGN_OR_RETURN(auto* per_layer, FeedRecord(feed.per_layer_port));
    const size_t per_layer_bytes = static_cast<size_t>(feed.per_layer_count) *
                                   feed.per_layer_width * sizeof(float);
    if (embeddings == nullptr || positions == nullptr ||
        embeddings->size < static_cast<size_t>(feed.dim) * sizeof(float) ||
        positions->size < sizeof(int32_t) ||
        (param != nullptr && param->size < 3 * sizeof(int32_t)) ||
        (local_mask != nullptr && local_mask->size < feed.ring) ||
        (per_layer != nullptr && per_layer->size < per_layer_bytes)) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: the step feed's inputs are not the "
                 "sizes the bytecode describes; the feed stops",
                 bytecode_.function_name.c_str());
      feed_.stopped = true;
      return {};
    }
    if (param != nullptr) {
      feed_.param_count = static_cast<int32_t>(
          std::min<size_t>(param->size / sizeof(int32_t), 16));
    }
    auto& registry = CudaTensorBufferRegistry::Get();
    // The position the host last ran (its copy), and the host's global mask
    // as it stands: the steps ahead follow from them.
    int32_t host_position = -1;
    if (!registry.ReadHostCopy(positions->cuda_handle, &host_position,
                               sizeof(host_position))) {
      return {};
    }
    std::vector<uint8_t> host_global_mask;
    if (global_mask != nullptr) {
      feed_.global_bytes = global_mask->size;
      host_global_mask.resize(feed_.global_bytes);
      if (!registry.ReadHostCopy(global_mask->cuda_handle,
                                 host_global_mask.data(), feed_.global_bytes)) {
        feed_.stopped = true;
        return {};
      }
    }
    uint32_t window = feed.window;
    if (local_mask != nullptr && window == 0) {
      if (feed_.learned_window == 0) {
        // The runtime's word on the window, before the host's masks show it.
        const uint32_t told = StepFeedLocalWindow().load();
        if (told != 0 && told <= feed.ring) feed_.learned_window = told;
      }
      if (feed_.learned_window == 0) {
        // The host's mask for this position: fewer keys than the position
        // allows means the window is full and that count.
        std::vector<uint8_t> host_mask(feed.ring);
        if (registry.ReadHostCopy(local_mask->cuda_handle, host_mask.data(),
                                  feed.ring)) {
          uint32_t count = 0;
          for (const uint8_t key : host_mask) count += key != 0 ? 1 : 0;
          if (host_position >= 0 && count > 0 &&
              count < static_cast<uint32_t>(host_position) + 1) {
            feed_.learned_window = count;
            LITERT_LOG(LITERT_INFO,
                       "NVIDIA dispatch %s: the step feed's local mask holds "
                       "%u keys of %u at position %d: the sliding window",
                       bytecode_.function_name.c_str(), count, feed.ring,
                       host_position);
          }
        }
      }
      window = feed_.learned_window != 0 ? feed_.learned_window : feed.ring;
    }
    // The host reads the step's logits from their device snapshot (when lazy
    // logits are enabled) or prefetched pinned host copy while the steps ahead
    // overwrite the live buffer.
    if (feed_.lazy_logits) {
      if (!feed_.host_snapshot_ready) return {};
    } else {
      if (!EnsureFeedLogitsPinned()) return {};
    }
    feed_.restores_rows = local_mask != nullptr && feed.ring != 0 &&
                          window != 0 && feed.ring <= window;
    if (feed_.restores_rows && !feed_.cache_rows_found) {
      if (auto found = FindCacheRows(); !found) {
        // The ring rows cannot be saved before a step ahead (no memory for
        // their backups): the feed stops; the step is as it is.
        static_cast<void>(cudaGetLastError());
        LITERT_LOG(
            LITERT_WARNING, "NVIDIA dispatch %s: the step feed stops: %s",
            bytecode_.function_name.c_str(), found.Error().Message().c_str());
        feed_.stopped = true;
        return {};
      }
    }
    // No more steps ahead than the host will ask for (the budget it told
    // before this invocation; a decode the host bounds by nothing, such as
    // another session's, is not bounded by a stale one): a bounded
    // response's end leaves none in flight.
    const uint32_t budget = step_budget_;
    if (feed_.in_flight < kStepFeedDepth &&
        static_cast<uint32_t>(feed_.in_flight) >= budget &&
        feed_.budget_stops < 4) {
      ++feed_.budget_stops;
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the step feed launches nothing past the "
                 "budget of %u (%d in flight)",
                 bytecode_.function_name.c_str(), budget, feed_.in_flight);
    }
    while (!feed_.stopped && feed_.in_flight < kStepFeedDepth &&
           static_cast<uint32_t>(feed_.in_flight) < budget) {
      StepFeedSlot& slot =
          feed_.slots[(feed_.head + feed_.in_flight) % kStepFeedDepth];
      const int32_t base =
          feed_.in_flight == 0 ? host_position : feed_.queued_position;
      slot.position = base + 1;
      if (global_mask != nullptr) {
        if (slot.global_mask_mirror == nullptr) {
          slot.global_mask_mirror =
              static_cast<uint8_t*>(std::malloc(feed_.global_bytes));
          if (slot.global_mask_mirror == nullptr) {
            feed_.stopped = true;
            return {};
          }
        }
        std::memcpy(slot.global_mask_mirror, host_global_mask.data(),
                    feed_.global_bytes);
        for (int32_t key = host_position + 1; key <= slot.position; ++key) {
          if (key >= 0 && static_cast<size_t>(key) < feed_.global_bytes) {
            slot.global_mask_mirror[key] = 1;
          }
        }
      }
      LiteRtNvidiaStepFeedParams params{};
      params.token = feed_.sampler.device_result;
      params.table = static_cast<const uint8_t*>(feed_.table);
      params.bits = static_cast<int32_t>(feed_.bits);
      params.zero_point = feed_.zero_point;
      params.row_scales = feed_.row_scales;
      params.block_scales = feed_.block_scales;
      params.scale_block = static_cast<int32_t>(feed_.scale_block);
      params.multiplier = feed_.multiplier;
      if (per_layer != nullptr) {
        params.per_layer = static_cast<float*>(per_layer->device_ptr);
        params.per_layer_table = feed_.per_layer_table;
        params.per_layer_scales = feed_.per_layer_scales;
        params.per_layer_count = static_cast<int32_t>(feed.per_layer_count);
        params.per_layer_width = static_cast<int32_t>(feed.per_layer_width);
        params.per_layer_bits = static_cast<int32_t>(feed_.per_layer_bits);
        params.per_layer_multiplier = feed_.per_layer_multiplier;
        params.per_layer_mirror = slot.per_layer_mirror;
      }
      params.vocab = static_cast<int32_t>(feed.vocab);
      params.dim = static_cast<int32_t>(feed.dim);
      params.embeddings = static_cast<float*>(embeddings->device_ptr);
      params.positions = static_cast<int32_t*>(positions->device_ptr);
      params.param =
          param != nullptr ? static_cast<int32_t*>(param->device_ptr) : nullptr;
      params.local_mask = local_mask != nullptr
                              ? static_cast<uint8_t*>(local_mask->device_ptr)
                              : nullptr;
      params.ring = static_cast<int32_t>(feed.ring);
      params.window = static_cast<int32_t>(window);
      params.global_mask = global_mask != nullptr
                               ? static_cast<uint8_t*>(global_mask->device_ptr)
                               : nullptr;
      params.global_keys =
          global_mask != nullptr ? static_cast<int32_t>(global_mask->size) : 0;
      params.blocks_done = feed_.blocks_done;
      params.token_mirror = slot.token_mirror;
      params.embeddings_mirror = slot.embeddings_mirror;
      params.positions_mirror = slot.positions_mirror;
      params.param_mirror = param != nullptr ? slot.param_mirror : nullptr;
      params.param_count = feed_.param_count;
      params.local_mask_mirror =
          local_mask != nullptr ? slot.local_mask_mirror : nullptr;
      LITERT_RETURN_IF_ERROR(CudaOk(
          LiteRtNvidiaLaunchStepFeed(&params, stream_), "LaunchStepFeed"));
      LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot.feed_done, stream_),
                                    "cudaEventRecord step feed"));
      if (feed_.restores_rows && !feed_.cache_rows.empty()) {
        LITERT_RETURN_IF_ERROR(CopyCacheRows(slot, /*restore=*/false));
      }
      if (!aux_streams_.empty()) {
        execution_context_->setAuxStreams(
            aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
      }
      // A step ahead of a context of a slot group is a slot of a batched
      // step too: the contexts' steps ahead meet as their steps do.
      LITERT_ASSIGN_OR_RETURN(const bool batched, StepWithSlots());
      if (!batched) LITERT_RETURN_IF_ERROR(EnqueueStep());
      LITERT_RETURN_IF_ERROR(EnqueueFeedToken(feed_.in_flight + 1, &slot));
      slot.logits_snapshotted = false;
      if (feed_.lazy_logits) {
        if (feed_.argmax_ready) {
          LITERT_ASSIGN_OR_RETURN(slot.logits_snapshotted,
                                  EnqueueFeedLogitsSnapshot(slot.handoff));
        }
        if (!slot.logits_snapshotted) {
          feed_.stopped = true;
        }
      }
      slot.prefetched.clear();
      LITERT_RETURN_IF_ERROR(PrefetchReadOutputs(
          &slot, /*skip_feed_logits=*/slot.logits_snapshotted));
      LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot.step_done, stream_),
                                    "cudaEventRecord step ahead"));
      ++feed_.in_flight;
      feed_.queued_position = slot.position;
      ++feed_.speculated;
      device_context_->SetStepAhead(
          this, slot.step_done,
          [this](cudaStream_t other) { return YieldStepsAhead(other); });
    }
    // The host goes on to its own work now: the queued launches must reach
    // the device without waiting for the next synchronization (on WSL the
    // driver batches submissions; a query flushes them).
    static_cast<void>(cudaStreamQuery(stream_));
    return {};
  }

  // Waits for a step ahead: polling returns as soon as it is done, where
  // sleeping on the event wakes later (WSL); past 50 ms the event is slept
  // on.
  Expected<void> WaitStepAheadDone(cudaEvent_t event) {
    const auto poll_start = std::chrono::steady_clock::now();
    cudaError_t query = cudaErrorNotReady;
    while ((query = cudaEventQuery(event)) == cudaErrorNotReady &&
           std::chrono::steady_clock::now() - poll_start <
               std::chrono::milliseconds(50)) {
    }
    if (query == cudaErrorNotReady) {
      return CudaOk(cudaEventSynchronize(event),
                    "cudaEventSynchronize step ahead");
    }
    return CudaOk(query, "cudaEventQuery step ahead");
  }

  // The host asks for the oldest step ahead: its outputs are in place, its
  // staged outputs go to the host, and the slots refill.
  Expected<void> TakeStepAhead(DispatchProfileMetrics& profile_metrics,
                               bool profile) {
    StepFeedSlot& slot = feed_.slots[feed_.head];
    DispatchCpuTimer sync_timer(profile);
    LITERT_RETURN_IF_ERROR(WaitStepAheadDone(slot.step_done));
    profile_metrics.cpu_sync_ms = sync_timer.ElapsedMs();
    TakePrefetched(slot);
    if (feed_.lazy_logits) {
      if (slot.logits_snapshotted) {
        PublishFeedLogitsSnapshot(slot.handoff);
        feed_.host_handoff = slot.handoff;
        feed_.host_snapshot_ready = true;
      } else {
        feed_.host_snapshot_ready = false;
        if (bytecode_.step_feed.has_value()) {
          auto logits = device_context_->GetRecord(
              output_handles_[bytecode_.step_feed->logits_output_port]);
          if (logits.HasValue() && (*logits)->direct_cuda_buffer) {
            CudaTensorBufferRegistry::Get().Discard((*logits)->device_ptr,
                                                    (*logits)->size);
          }
        }
      }
    }
    slot.backed_up = false;  // its cache rows are the real ones now
    const int handoff = slot.handoff;
    feed_.head = (feed_.head + 1) % kStepFeedDepth;
    --feed_.in_flight;
    if (feed_.in_flight == 0) device_context_->ClearStepAhead(this);
    ++feed_.hits;
    LITERT_RETURN_IF_ERROR(SpeculateNextStep());
    PublishHandoff(handoff);  // after the refill: the newest step ahead
    return {};
  }

  // The host's inputs are not the oldest step ahead's: every step ahead ran
  // for nothing; the real step overwrites their logits and cache rows.
  Expected<void> DropStepsAhead() {
    if (cudaEvent_t last = LastStepAheadEvent(); last != nullptr) {
      LITERT_RETURN_IF_ERROR(WaitStepAheadDone(last));
    }
    // The ring cache rows the steps ahead overwrote go back, oldest first,
    // before the real step on the stream.
    for (int k = 0; k < feed_.in_flight; ++k) {
      StepFeedSlot& slot = feed_.slots[(feed_.head + k) % kStepFeedDepth];
      if (slot.backed_up) {
        LITERT_RETURN_IF_ERROR(CopyCacheRows(slot, /*restore=*/true));
      }
    }
    for (StepFeedSlot& slot : feed_.slots) slot.prefetched.clear();
    feed_.in_flight = 0;
    feed_.head = 0;
    device_context_->ClearStepAhead(this);
    // The steps ahead wrote the fed inputs in place: the device holds the
    // newest step ahead's values, not the host's. The host's copies go up
    // again before the real step, whether the host rewrote them or not.
    const auto& feed = *bytecode_.step_feed;
    for (uint32_t port :
         {feed.embeddings_port, feed.positions_port, feed.param_port,
          feed.local_mask_port, feed.global_mask_port, feed.per_layer_port}) {
      auto record = FeedRecord(port);
      if (record.HasValue() && *record != nullptr) {
        CudaTensorBufferRegistry::Get().MarkHostStale((*record)->cuda_handle);
      }
    }
    return {};
  }

  // The newest in-flight draft step's completion event, or null if none.
  cudaEvent_t LastDraftAheadEvent() const {
    const int tail = draft_.chain.tail();
    return tail >= 0 ? draft_.slots[tail].step_done : nullptr;
  }

  // Allocates the chain.handoff_count() device snapshot buffers for the draft
  // feed's logits when needed.
  bool EnsureDraftLogitsSnapshots(size_t bytes) {
    const int count = draft_.chain.handoff_count();
    if (bytes == 0 || count <= 0) return false;
    if (draft_.logits_snapshot_bytes >= bytes &&
        draft_.logits_snapshots[0] != nullptr) {
      return true;
    }
    if (stream_ != nullptr && cudaStreamSynchronize(stream_) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    CudaTensorBufferRegistry::Get().ClearDeviceSnapshotOwner(this);
    for (int i = 0; i < litert::nvidia::kDraftHandoffCount; ++i) {
      if (draft_.logits_snapshots[i] != nullptr) {
        cudaFree(draft_.logits_snapshots[i]);
        draft_.logits_snapshots[i] = nullptr;
      }
    }
    draft_.logits_snapshot_bytes = 0;
    for (int i = 0; i < count; ++i) {
      if (cudaMalloc(&draft_.logits_snapshots[i], bytes) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        for (int j = 0; j < i; ++j) {
          if (draft_.logits_snapshots[j] != nullptr) {
            cudaFree(draft_.logits_snapshots[j]);
            draft_.logits_snapshots[j] = nullptr;
          }
        }
        return false;
      }
    }
    draft_.logits_snapshot_bytes = bytes;
    return true;
  }

  // Enqueues a D2D copy of the drafter's logits into snapshot `set` on
  // `stream_`. Returns false (and stops chaining on allocation failure) if the
  // logits cannot be snapshotted.
  Expected<bool> EnqueueDraftLogitsSnapshot(int set) {
    if (!draft_.enabled || draft_.chain.stopped() || set < 0 ||
        set >= draft_.chain.handoff_count()) {
      return false;
    }
    auto* logits = DraftRecord(true, draft_.logits_port);
    if (logits == nullptr || logits->device_ptr != logits->cuda_handle ||
        logits->size == 0) {
      return false;
    }
    if (draft_.snapshot_handle != nullptr &&
        draft_.snapshot_handle != logits->cuda_handle) {
      CudaTensorBufferRegistry::Get().RestoreAndClearDeviceSnapshotOwner(
          this, stream_, nullptr, nullptr);
      draft_.snapshot_handle = nullptr;
    }
    if (!EnsureDraftLogitsSnapshots(logits->size)) {
      draft_.chain.SetStopped();
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: cannot allocate %zu-byte draft logits "
                 "snapshots: drafter chaining off",
                 bytecode_.function_name.c_str(), logits->size);
      return false;
    }
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpyAsync(draft_.logits_snapshots[set], logits->device_ptr,
                               logits->size, cudaMemcpyDeviceToDevice, stream_),
               "cudaMemcpyAsync draft logits snapshot"));
    return true;
  }

  // Publishes snapshot `set` as the drafter logits buffer's active device
  // snapshot after its producing step has synchronized.
  void PublishDraftLogitsSnapshot(int set) {
    if (set < 0 || set >= draft_.chain.handoff_count() ||
        draft_.logits_snapshots[set] == nullptr) {
      return;
    }
    auto* logits = DraftRecord(true, draft_.logits_port);
    if (logits == nullptr || logits->device_ptr != logits->cuda_handle ||
        draft_.logits_snapshot_bytes < logits->size) {
      return;
    }
    CudaTensorBufferRegistry::Get().SetDeviceSnapshot(
        logits->cuda_handle, draft_.logits_snapshots[set], logits->size, this);
    draft_.snapshot_handle = logits->cuda_handle;
  }

  // The drafter's engine (DraftFeed): two float outputs [1, 1, n], the
  // smaller one's width doubled being an input's [1, 1, 2 * dim], one INT32
  // [1] input (the position), no cache written. Nothing else is fed.
  Expected<void> InitDraftFeed() {
    const int chain_depth = DraftChainDepth();
    if (chain_depth <= 0 || bytecode_.step_feed.has_value() ||
        !StepFeedEnabled() || aot_residency_ || DispatchDumpIoEnabled() ||
        DumpOutputsSpec() != nullptr || !PrefetchOutputsEnabled() ||
        !FusedSamplingEnabled() || bytecode_.output_names.size() != 2 ||
        engine_ == nullptr) {
      return {};
    }
    for (const int aliased : aliased_input_of_output_) {
      if (aliased >= 0) return {};
    }
    const auto width = [&](const std::string& name) -> int64_t {
      if (name.empty() || engine_->getTensorDataType(name.c_str()) !=
                              nvinfer1::DataType::kFLOAT) {
        return 0;
      }
      const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
      if (dims.nbDims != 3 || dims.d[0] != 1 || dims.d[1] != 1 ||
          dims.d[2] <= 0) {
        return 0;
      }
      return dims.d[2];
    };
    const int64_t first = width(bytecode_.output_names[0]);
    const int64_t second = width(bytecode_.output_names[1]);
    if (first == 0 || second == 0 || first == second) return {};
    const int64_t dim = std::min(first, second);
    int input_port = -1;
    int position_port = -1;
    for (size_t i = 0; i < bytecode_.input_names.size(); ++i) {
      const std::string& name = bytecode_.input_names[i];
      if (width(name) == 2 * dim) {
        if (input_port >= 0) return {};
        input_port = static_cast<int>(i);
        continue;
      }
      const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
      if (engine_->getTensorDataType(name.c_str()) ==
              nvinfer1::DataType::kINT32 &&
          dims.nbDims == 1 && dims.d[0] == 1) {
        if (position_port >= 0) return {};
        position_port = static_cast<int>(i);
      }
    }
    if (input_port < 0 || position_port < 0) return {};
    draft_.input_port = static_cast<size_t>(input_port);
    draft_.position_port = static_cast<size_t>(position_port);
    draft_.activations_port = first < second ? 0 : 1;
    draft_.logits_port = first < second ? 1 : 0;
    draft_.dim = static_cast<uint32_t>(dim);
    draft_.vocab = static_cast<uint32_t>(std::max(first, second));
    draft_.chain.Configure(chain_depth);
    const auto fail = [&](const char* what, cudaError_t status) {
      LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch %s: the draft feed's %s: %s",
                 bytecode_.function_name.c_str(), what,
                 cudaGetErrorString(status));
      DestroyDraftFeed();
      static_cast<void>(cudaGetLastError());
      return Expected<void>();
    };
    const size_t mirror_bytes =
        16 + 2 * static_cast<size_t>(dim) * sizeof(float);
    cudaError_t status = cudaSuccess;
    for (int i = 0; i < draft_.chain.chain_depth(); ++i) {
      StepFeedSlot& slot = draft_.slots[i];
      status = cudaHostAlloc(&slot.mirror, mirror_bytes,
                             cudaHostAllocMapped | cudaHostAllocPortable);
      if (status != cudaSuccess) return fail("mirror", status);
      std::memset(slot.mirror, 0, mirror_bytes);
      slot.token_mirror = static_cast<int32_t*>(slot.mirror);
      slot.embeddings_mirror =
          reinterpret_cast<float*>(static_cast<uint8_t*>(slot.mirror) + 16);
      status =
          cudaEventCreateWithFlags(&slot.feed_done, cudaEventDisableTiming);
      if (status != cudaSuccess) return fail("event", status);
      status =
          cudaEventCreateWithFlags(&slot.step_done, cudaEventDisableTiming);
      if (status != cudaSuccess) return fail("event", status);
      slot.staging.assign(output_handles_.size(), nullptr);
      slot.staging_bytes.assign(output_handles_.size(), 0);
    }
    const int handoff_count = draft_.chain.handoff_count();
    for (int i = 0; i < handoff_count; ++i) {
      DraftFeed::Handoff& handoff = draft_.handoff[i];
      status = cudaHostAlloc(reinterpret_cast<void**>(&handoff.ids),
                             sizeof(int32_t), cudaHostAllocDefault);
      if (status != cudaSuccess) return fail("handoff", status);
      status = cudaHostAlloc(reinterpret_cast<void**>(&handoff.values),
                             sizeof(float), cudaHostAllocDefault);
      if (status != cudaSuccess) return fail("handoff", status);
      status = cudaHostAlloc(reinterpret_cast<void**>(&handoff.flags),
                             sizeof(int32_t), cudaHostAllocDefault);
      if (status != cudaSuccess) return fail("handoff", status);
      // An argmax, not a selection: a top-k reader makes its own.
      handoff.values[0] = 0.0f;
      handoff.flags[0] = kLiteRtNvidiaTopKCandidatesInconsistent;
    }
    status = cudaMalloc(reinterpret_cast<void**>(&draft_.device_tokens),
                        static_cast<size_t>(handoff_count) * sizeof(int32_t));
    if (status != cudaSuccess) return fail("device tokens", status);
    draft_.enabled = true;
    LITERT_LOG(
        LITERT_INFO,
        "NVIDIA dispatch %s: an MTP drafter's step (input port %d "
        "[1, 1, %lld], position port %d, vocabulary %u, chain depth %d): "
        "its steps chain on the device once a round's length is learned",
        bytecode_.function_name.c_str(), input_port,
        static_cast<long long>(2 * dim), position_port, draft_.vocab,
        draft_.chain.chain_depth());
    return {};
  }

  void DestroyDraftFeed() {
    if (cudaEvent_t last = LastDraftAheadEvent(); last != nullptr) {
      cudaEventSynchronize(last);
    }
    litert::nvidia::LogitsTransferStats logits_stats;
    if (draft_.enabled || draft_.chain.speculated() != 0 ||
        draft_.snapshot_handle != nullptr) {
      device_context_->ClearStepAhead(this);
      bool snapshot_restored = false;
      CudaTensorBufferRegistry::Get().RestoreAndClearDeviceSnapshotOwner(
          this, stream_, &snapshot_restored, &logits_stats);
      if (snapshot_restored && stream_ != nullptr) {
        cudaStreamSynchronize(stream_);
      }
    }
    if (draft_.logits != nullptr) {
      DraftFeedRegistry::Get().Clear(draft_.logits);
      StepHandoffRegistry::Get().Clear(draft_.logits);
    }
    if (draft_.enabled || draft_.chain.speculated() != 0) {
      LITERT_LOG(
          LITERT_INFO,
          "NVIDIA dispatch %s: the drafter ran %llu steps ahead (depth %d): "
          "%llu taken, %llu missed (%llu logits downloads, %llu logits host "
          "reads)%s",
          bytecode_.function_name.c_str(),
          static_cast<unsigned long long>(draft_.chain.speculated()),
          draft_.chain.chain_depth(),
          static_cast<unsigned long long>(draft_.chain.hits()),
          static_cast<unsigned long long>(draft_.chain.misses()),
          static_cast<unsigned long long>(logits_stats.total_downloads()),
          static_cast<unsigned long long>(logits_stats.snapshot_host_reads),
          draft_.chain.stopped() ? " (stopped)" : "");
    }
    for (StepFeedSlot& slot : draft_.slots) {
      if (slot.feed_done != nullptr) cudaEventDestroy(slot.feed_done);
      if (slot.step_done != nullptr) cudaEventDestroy(slot.step_done);
      if (slot.mirror != nullptr) cudaFreeHost(slot.mirror);
      for (void* staging : slot.staging) {
        if (staging != nullptr) cudaFreeHost(staging);
      }
      slot = StepFeedSlot();
    }
    for (DraftFeed::Handoff& handoff : draft_.handoff) {
      if (handoff.ids != nullptr) cudaFreeHost(handoff.ids);
      if (handoff.values != nullptr) cudaFreeHost(handoff.values);
      if (handoff.flags != nullptr) cudaFreeHost(handoff.flags);
    }
    if (draft_.device_tokens != nullptr) {
      cudaFree(draft_.device_tokens);
    }
    for (void*& ptr : draft_.logits_snapshots) {
      if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
    }
    draft_ = DraftFeed();
  }

  // At an invocation the host made itself: a write of the position starts a
  // round. Two rounds in a row of one length teach it; another length
  // unlearns it.
  Expected<void> CountDraftRound() {
    auto* position = DraftRecord(false, draft_.position_port);
    if (position == nullptr) {
      draft_.chain.SetStopped();
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the drafter's position is not a device "
                 "buffer: its steps do not chain",
                 bytecode_.function_name.c_str());
      return {};
    }
    const bool position_written =
        CudaTensorBufferRegistry::Get().AnyHostNewer(position->cuda_handle);
    draft_.chain.OnHostStep(position_written);
    return {};
  }

  // Before a step's prefetch: the projected activations get a pinned host
  // copy, which the prefetch then keeps current, and the sampler of the
  // step's logits is told where the next step runs (DraftFeedRegistry).
  Expected<void> RegisterDraftLogits() {
    auto* activations = DraftRecord(true, draft_.activations_port);
    auto* logits = DraftRecord(true, draft_.logits_port);
    if (activations == nullptr || logits == nullptr ||
        !CudaTensorBufferRegistry::Get().EnsurePinnedHostCache(
            activations->cuda_handle)) {
      draft_.chain.SetStopped();
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the drafter's outputs have no device "
                 "buffers with pinned host copies: its steps do not chain",
                 bytecode_.function_name.c_str());
      return {};
    }
    if (logits->device_ptr != draft_.logits && draft_.logits != nullptr) {
      DraftFeedRegistry::Get().Clear(draft_.logits);
      StepHandoffRegistry::Get().Clear(draft_.logits);
    }
    // Every time: a release of the buffer forgets it (DestroyCudaTensorBuffer)
    // and another may take its address.
    draft_.logits = logits->device_ptr;
    DraftFeedRegistry::Get().Set(
        draft_.logits, [this](const NvidiaGreedySamplerContext* sampler) {
          LaunchDraftStep(sampler);
        });
    return {};
  }

  // The drafter's own records, when every input and output is a device
  // buffer the step ahead can use as bound (nothing staged from the host,
  // nothing transient), or null.
  LiteRtDispatchDeviceContextT::Record* DraftRecord(bool output, size_t port) {
    const auto& handles = output ? output_handles_ : input_handles_;
    if (port >= handles.size() || handles[port] == 0) return nullptr;
    auto record = device_context_->GetRecord(handles[port]);
    if (!record.HasValue() || !(*record)->direct_cuda_buffer ||
        (*record)->transient_device_ptr || (*record)->device_ptr == nullptr) {
      return nullptr;
    }
    return *record;
  }

  // The sampler took the token of the step this context ran last: bursts the
  // remaining steps of the learned round (up to chain_depth in flight) back to
  // back on the device stream. Each step feeds from the prior step's device
  // token and activations, runs the engine, enqueues its fused argmax into its
  // own device token and pinned handoff set, snapshots its logits D2D, and
  // prefetches its activations into slot staging. A failure stops chaining.
  void LaunchDraftStep(const NvidiaGreedySamplerContext* sampler) {
    if (!draft_.enabled || !draft_.chain.CanLaunch() ||
        !draft_.host_snapshot_ready || sampler == nullptr ||
        sampler->device_result == nullptr) {
      return;
    }
    if (!draft_.table.has_value()) {
      const std::vector<TokenTableState> states = FindTokenTables(
          this, device_context_->serial(), {{0, draft_.vocab, draft_.dim, 0}},
          /*upload=*/true, /*adopt=*/true);
      if (states[0].failed) {
        draft_.chain.SetStopped();
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch %s: the drafter's token table [%u, %u] "
                   "cannot be had: its steps do not chain",
                   bytecode_.function_name.c_str(), draft_.vocab, draft_.dim);
        return;
      }
      if (!states[0].table.has_value()) return;  // on its way to the device
      draft_.table = *states[0].table;
    }
    for (size_t i = 0; i < input_handles_.size(); ++i) {
      if (DraftRecord(false, i) == nullptr) return;
    }
    auto* input = DraftRecord(false, draft_.input_port);
    auto* activations = DraftRecord(true, draft_.activations_port);
    auto* logits = DraftRecord(true, draft_.logits_port);
    auto& registry = CudaTensorBufferRegistry::Get();
    const size_t dim_bytes = static_cast<size_t>(draft_.dim) * sizeof(float);
    FusedGreedyEntry greedy_entry;
    if (activations == nullptr || logits == nullptr ||
        input->size < 2 * dim_bytes || activations->size < dim_bytes ||
        logits->size < static_cast<size_t>(draft_.vocab) * sizeof(float) ||
        logits->device_ptr != draft_.logits ||
        logits->device_ptr != logits->cuda_handle ||
        registry.AnyHostNewer(logits->cuda_handle) ||
        // The host reads the step's activations from the host copy the step
        // prefetched, not from the device's the steps ahead overwrite.
        !registry.PinnedHostCurrent(activations->cuda_handle) ||
        !FusedGreedyRegistry::Get().Find(logits->device_ptr, &greedy_entry) ||
        greedy_entry.rows != 1 || greedy_entry.count != draft_.vocab ||
        greedy_entry.fp16) {
      return;
    }
    if (!draft_.logged_ready) {
      draft_.logged_ready = true;
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the drafter's steps chain on the device "
                 "(rounds of %u steps, depth %d, token table [%u, %u] INT%u)",
                 bytecode_.function_name.c_str(), draft_.chain.round_length(),
                 draft_.chain.chain_depth(), draft_.table->vocab,
                 draft_.table->dim, draft_.table->bits);
    }
    bool launched_any = false;
    const auto launched = [&]() -> Expected<void> {
      const RegisteredTokenTable& table = *draft_.table;
      while (draft_.chain.CanLaunch()) {
        const litert::nvidia::DraftLaunchPlan plan =
            draft_.chain.PrepareLaunch();
        StepFeedSlot& slot = draft_.slots[plan.slot_index];
        DraftFeed::Handoff& handoff = draft_.handoff[plan.handoff_set];
        int32_t* const dst_device_token =
            draft_.device_tokens + plan.handoff_set;
        const int32_t* const src_token =
            plan.source_token_set >= 0
                ? draft_.device_tokens + plan.source_token_set
                : sampler->device_result;

        LiteRtNvidiaStepFeedParams params{};
        params.token = src_token;
        params.table = static_cast<const uint8_t*>(table.table);
        params.bits = static_cast<int32_t>(table.bits);
        if (table.scale_block == 0) {
          params.row_scales = static_cast<const float*>(table.scales);
        } else {
          params.block_scales = static_cast<const uint16_t*>(table.scales);
          params.scale_block = static_cast<int32_t>(table.scale_block);
        }
        params.multiplier = table.multiplier;
        params.vocab = static_cast<int32_t>(draft_.vocab);
        params.dim = static_cast<int32_t>(draft_.dim);
        params.embeddings = static_cast<float*>(input->device_ptr);
        params.token_mirror = slot.token_mirror;
        params.embeddings_mirror = slot.embeddings_mirror;
        params.tail = static_cast<const float*>(activations->device_ptr);
        params.tail_count = static_cast<int32_t>(draft_.dim);
        LITERT_RETURN_IF_ERROR(
            CudaOk(LiteRtNvidiaLaunchStepFeed(&params, stream_),
                   "LaunchStepFeed draft"));
        slot.handoff = plan.handoff_set;
        slot.token_enqueued = false;
        slot.logits_snapshotted = false;
        LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot.feed_done, stream_),
                                      "cudaEventRecord draft feed"));
        if (!aux_streams_.empty()) {
          execution_context_->setAuxStreams(
              aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
        }
        LITERT_RETURN_IF_ERROR(EnqueueStep());
        std::vector<const void*> enqueued;
        LITERT_RETURN_IF_ERROR(EnqueueFusedGreedy(
            logits->device_ptr, stream_, &enqueued, handoff.ids,
            /*keep_fresh=*/true, dst_device_token));
        slot.token_enqueued = !enqueued.empty();
        LITERT_ASSIGN_OR_RETURN(slot.logits_snapshotted,
                                EnqueueDraftLogitsSnapshot(plan.handoff_set));
        if (!slot.logits_snapshotted) {
          return Error(kLiteRtStatusErrorRuntimeFailure,
                       "draft logits snapshot unavailable");
        }
        slot.prefetched.clear();
        LITERT_RETURN_IF_ERROR(
            PrefetchReadOutputs(&slot, /*skip_feed_logits=*/false,
                                /*skip_draft_logits=*/slot.logits_snapshotted));
        LITERT_RETURN_IF_ERROR(CudaOk(cudaEventRecord(slot.step_done, stream_),
                                      "cudaEventRecord draft step"));
        draft_.chain.CommitLaunch(plan, slot.token_enqueued);
        device_context_->SetStepAhead(this, slot.step_done);
        launched_any = true;
      }
      if (launched_any) {
        const int host_set = draft_.chain.host_handoff();
        if (host_set >= 0 && host_set < draft_.chain.handoff_count()) {
          const DraftFeed::Handoff& host_handoff = draft_.handoff[host_set];
          StepHandoffRegistry::Get().Set(
              draft_.logits,
              StepHandoff{host_handoff.ids, host_handoff.values,
                          host_handoff.flags,
                          draft_.chain.host_has_device_token() ? 1 : 0,
                          LastDraftAheadEvent()});
        }
        // The launches reach the device now, not at the next synchronization.
        static_cast<void>(cudaStreamQuery(stream_));
      }
      return {};
    }();
    if (!launched) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: the drafter's step ahead: %s; its steps "
                 "no longer chain",
                 bytecode_.function_name.c_str(),
                 launched.Error().Message().c_str());
      static_cast<void>(cudaGetLastError());
      if (stream_ != nullptr) {
        static_cast<void>(cudaStreamSynchronize(stream_));
      }
      for (int i = 0; i < draft_.chain.chain_depth(); ++i) {
        draft_.slots[i].prefetched.clear();
        draft_.slots[i].token_enqueued = false;
        draft_.slots[i].logits_snapshotted = false;
      }
      draft_.chain.OnLaunchError();
      device_context_->ClearStepAhead(this);
      if (input != nullptr) {
        registry.MarkHostStale(input->cuda_handle);
      }
    }
  }

  // Whether the host's inputs for this step are the oldest step ahead's: the
  // bindings, no host write to the logits, the host's write of the input
  // matching the mirror, no other input written.
  Expected<bool> VerifyDraftInputs() {
    const StepFeedSlot& slot = draft_.slots[draft_.chain.head()];
    if (!slot.token_enqueued) return false;
    for (size_t i = 0; i < input_handles_.size(); ++i) {
      auto* record = DraftRecord(false, i);
      if (record == nullptr || record->device_ptr != bound_input_ptrs_[i]) {
        return false;
      }
    }
    for (size_t i = 0; i < output_handles_.size(); ++i) {
      auto* record = DraftRecord(true, i);
      if (record == nullptr || record->device_ptr != bound_output_ptrs_[i]) {
        return false;
      }
    }
    auto& registry = CudaTensorBufferRegistry::Get();
    auto* input = DraftRecord(false, draft_.input_port);
    auto* logits = DraftRecord(true, draft_.logits_port);
    if (registry.AnyHostNewer(logits->cuda_handle)) return false;
    const size_t bytes = 2 * static_cast<size_t>(draft_.dim) * sizeof(float);
    if (!registry.AnyHostNewer(input->cuda_handle) ||
        !registry.VerifyHostWrite(input->cuda_handle, slot.embeddings_mirror,
                                  bytes)) {
      if (draft_.chain.misses() < 4) {
        std::vector<float> host(bytes / sizeof(float));
        size_t at = host.size();
        if (registry.ReadHostCopy(input->cuda_handle, host.data(), bytes)) {
          for (size_t i = 0; i < host.size(); ++i) {
            if (std::memcmp(&host[i], &slot.embeddings_mirror[i],
                            sizeof(float)) != 0) {
              at = i;
              break;
            }
          }
        }
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch %s: the drafter's step ahead (token %d) "
                   "is not the host's: its input differs at float %zu of %zu",
                   bytecode_.function_name.c_str(), slot.token_mirror[0], at,
                   host.size());
      }
      return false;
    }
    for (size_t i = 0; i < input_handles_.size(); ++i) {
      if (i == draft_.input_port) continue;
      if (registry.AnyHostNewer(DraftRecord(false, i)->cuda_handle)) {
        return false;
      }
    }
    registry.ConfirmHostWrite(input->cuda_handle);
    return true;
  }

  // The host asks for the oldest step ahead: its outputs are in place, the
  // staged activations go to their host copy, its device logits snapshot is
  // published, and its token goes to the sampler with the newest remaining
  // step-ahead event.
  Expected<void> TakeDraftStep() {
    StepFeedSlot& slot = draft_.slots[draft_.chain.head()];
    LITERT_RETURN_IF_ERROR(WaitStepAheadDone(slot.step_done));
    auto& registry = CudaTensorBufferRegistry::Get();
    for (size_t i = 0; i < output_handles_.size(); ++i) {
      auto* out = DraftRecord(true, i);
      registry.Discard(out->device_ptr, out->size);
    }
    TakePrefetched(slot);
    const bool logits_snapshotted = slot.logits_snapshotted;
    slot.token_enqueued = false;
    slot.logits_snapshotted = false;
    const int set = draft_.chain.OnTaken();
    if (logits_snapshotted) {
      PublishDraftLogitsSnapshot(set);
      draft_.host_snapshot_ready = true;
    } else {
      draft_.host_snapshot_ready = false;
    }
    if (draft_.chain.in_flight() == 0) {
      device_context_->ClearStepAhead(this);
    }
    const DraftFeed::Handoff& handoff = draft_.handoff[set];
    StepHandoffRegistry::Get().Set(
        draft_.logits, StepHandoff{handoff.ids, handoff.values, handoff.flags,
                                   1, LastDraftAheadEvent()});
    return {};
  }

  // The host's inputs are not the oldest step ahead's: every step ahead in
  // flight ran for nothing. Wait for the newest step ahead, drop the entire
  // chain as one miss, mark the input stale so the host's copy uploads before
  // the real step, and relearn the round length.
  Expected<void> DropDraftStep() {
    if (cudaEvent_t last = LastDraftAheadEvent(); last != nullptr) {
      LITERT_RETURN_IF_ERROR(WaitStepAheadDone(last));
    }
    for (int i = 0; i < draft_.chain.chain_depth(); ++i) {
      draft_.slots[i].prefetched.clear();
      draft_.slots[i].token_enqueued = false;
      draft_.slots[i].logits_snapshotted = false;
    }
    const bool stopped = draft_.chain.OnMiss();
    device_context_->ClearStepAhead(this);
    if (auto* input = DraftRecord(false, draft_.input_port)) {
      CudaTensorBufferRegistry::Get().MarkHostStale(input->cuda_handle);
    }
    if (stopped) {
      const uint64_t steps = draft_.chain.hits() + draft_.chain.misses();
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: the drafter's steps stop chaining after "
                 "%llu of %llu steps ahead the host did not confirm",
                 bytecode_.function_name.c_str(),
                 static_cast<unsigned long long>(draft_.chain.misses()),
                 static_cast<unsigned long long>(steps));
    }
    return {};
  }

  // A plan built without its packed plugin weights (bytecode.h,
  // TensorRtWeightStore) gets them mapped in from device memory that is filled
  // from the model file and shared by the engines of the process.
  Expected<void> MapEngineWeights() {
    if (!bytecode_.weight_store.has_value()) {
      return {};
    }
    DispatchCpuTimer map_timer(/*enabled=*/true);
    memory_profiler_.Log("engine_weights_map_begin",
                         bytecode_.function_name.c_str());
    LITERT_ASSIGN_OR_RETURN(weight_memory_,
                            litert::nvidia::EngineWeightMemory::Create(
                                *bytecode_.weight_store, stream_));
    memory_profiler_.Log("engine_weights_on_device",
                         bytecode_.function_name.c_str());
    LITERT_ASSIGN_OR_RETURN(weight_mapping_,
                            litert::nvidia::EngineWeightMapping::Create(
                                *engine_, *weight_memory_, stream_));
    LITERT_LOG(
        LITERT_INFO,
        "NVIDIA dispatch mapped the weights of %s "
        "(weight_data_bytes=%llu segment_bytes=%llu "
        "shared_segment_bytes=%llu private_bytes=%llu elapsed_ms=%.3f)",
        bytecode_.function_name.c_str(),
        static_cast<unsigned long long>(weight_memory_->weight_data_size()),
        static_cast<unsigned long long>(weight_memory_->segment_bytes()),
        static_cast<unsigned long long>(weight_memory_->shared_segment_bytes()),
        static_cast<unsigned long long>(weight_memory_->private_bytes()),
        map_timer.ElapsedMs());
    memory_profiler_.Log("engine_weights_map_end",
                         bytecode_.function_name.c_str());
    // The step feed's table, when the bytecode's is a view of the model file
    // (the tied head): found now, while the store says where its pieces
    // went (it is released after the setup).
    weight_memory_table_ = nullptr;
    if (bytecode_.step_feed.has_value() &&
        bytecode_.step_feed->table_offset !=
            litert::nvidia::kTensorRtStepFeedNoTable) {
      const auto& feed = *bytecode_.step_feed;
      weight_memory_table_ = WeightMemoryAddressOf(
          feed.table_offset,
          static_cast<uint64_t>(feed.vocab) * feed.dim * feed.table_bits / 8);
    }
    return {};
  }

  // The device address of the model file's bytes [offset, offset + size)
  // in this engine's weight memory, when one piece of a segment holds them
  // all (a piece is the file's bytes, copied as they are; the segment's
  // block is held by weight_memory_), or null.
  const void* WeightMemoryAddressOf(uint64_t offset, uint64_t size) const {
    if (weight_memory_ == nullptr || !bytecode_.weight_store.has_value() ||
        size == 0) {
      return nullptr;
    }
    for (const auto& segment : bytecode_.weight_store->segments) {
      for (const auto& piece : segment.pieces) {
        if (offset < piece.source_offset) continue;
        const uint64_t into = offset - piece.source_offset;
        if (into >= piece.size || size > piece.size - into) continue;
        for (const auto& range : weight_memory_->ranges()) {
          if (range.offset == segment.payload_offset &&
              range.size == segment.size && range.block != nullptr) {
            return static_cast<const uint8_t*>(range.block->address()) +
                   piece.segment_offset + into;
          }
        }
        return nullptr;
      }
    }
    return nullptr;
  }

  Expected<void> RefitEngine() {
    if (bytecode_.refit_weights.empty()) {
      return {};
    }
    memory_profiler_.Log("engine_refit_begin", bytecode_.function_name.c_str());
    TrtPtr<nvinfer1::IRefitter> refitter(
        nvinfer1::createInferRefitter(*engine_, logger_));
    if (!refitter) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to create TensorRT refitter");
    }

    const int32_t refittable_count = refitter->getAllWeights(0, nullptr);
    if (refittable_count < 0) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to enumerate TensorRT refit weights");
    }
    std::vector<const char*> refittable_names(refittable_count);
    if (refitter->getAllWeights(refittable_count, refittable_names.data()) !=
        refittable_count) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "TensorRT refit weight enumeration changed");
    }
    std::unordered_set<std::string> refittable;
    refittable.reserve(refittable_names.size());
    for (const char* name : refittable_names) {
      if (name != nullptr) {
        refittable.emplace(name);
      }
    }

    size_t bound_weights = 0;
    size_t bound_bytes = 0;
    for (const auto& weight : bytecode_.refit_weights) {
      LITERT_ASSIGN_OR_RETURN(auto data_type,
                              ToTensorRtDataType(weight.data_type));
      if (weight.count >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT refit weight count is too large");
      }
      // TensorRT can eliminate named constants while optimizing the graph.
      // They are harmless in the shared store and need not be supplied.
      if (refittable.find(weight.name) == refittable.end()) {
        continue;
      }
      const nvinfer1::Weights prototype =
          refitter->getWeightsPrototype(weight.name.c_str());
      if (prototype.type != data_type ||
          prototype.count != static_cast<int64_t>(weight.count)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT refit weight metadata does not match plan");
      }
      if (!refitter->setNamedWeights(
              weight.name.c_str(),
              nvinfer1::Weights{data_type, weight.data,
                                static_cast<int64_t>(weight.count)})) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "TensorRT rejected a named refit weight");
      }
      ++bound_weights;
      bound_bytes += weight.size;
    }
    memory_profiler_.Log("engine_refit_weights_bound",
                         bytecode_.function_name.c_str());
    const int32_t missing_count = refitter->getMissingWeights(0, nullptr);
    if (missing_count < 0) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to enumerate missing TensorRT refit weights");
    }
    if (missing_count != 0) {
      std::vector<const char*> missing_names(missing_count);
      if (refitter->getMissingWeights(missing_count, missing_names.data()) !=
          missing_count) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "TensorRT missing refit weight enumeration changed");
      }
      for (int32_t i = 0; i < std::min<int32_t>(missing_count, 8); ++i) {
        LITERT_LOG(LITERT_ERROR,
                   "NVIDIA TensorRT-RTX missing refit weight for %s: %s",
                   bytecode_.function_name.c_str(), missing_names[i]);
      }
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "TensorRT stripped plan has missing refit weights");
    }
    if (!refitter->refitCudaEngine()) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to refit TensorRT stripped plan");
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch refitted TensorRT plan for %s "
               "(weights=%zu bytes=%zu total_engine_weight_bytes=%lld "
               "stripped_engine_weight_bytes=%lld)",
               bytecode_.function_name.c_str(), bound_weights, bound_bytes,
               static_cast<long long>(engine_->getEngineStat(
                   nvinfer1::EngineStat::kTOTAL_WEIGHTS_SIZE)),
               static_cast<long long>(engine_->getEngineStat(
                   nvinfer1::EngineStat::kSTRIPPED_WEIGHTS_SIZE)));
    memory_profiler_.Log("engine_refit_end", bytecode_.function_name.c_str());
    return {};
  }

  Expected<void> InitializeExternalHead() {
    if (!bytecode_.trtllm_head.has_value()) {
      for (const auto& output_name : bytecode_.output_names) {
        if (output_name.empty()) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       "TensorRT bytecode has an empty output binding without "
                       "an external vocabulary head");
        }
      }
      return {};
    }

    const auto& head = *bytecode_.trtllm_head;
    if (head.weight_format !=
        litert::nvidia::TensorRtLlmHeadWeightFormat::kInt2TfliteRowMajor) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "TensorRT-RTX dispatch supports only the raw W2 external "
                   "vocabulary-head format");
    }

    int device = 0;
    cudaDeviceProp properties{};
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaGetDevice(&device), "cudaGetDevice external W2 head"));
    LITERT_RETURN_IF_ERROR(CudaOk(cudaGetDeviceProperties(&properties, device),
                                  "cudaGetDeviceProperties external W2 head"));
    const int compute_capability = properties.major * 10 + properties.minor;
    if (!litert::nvidia::IsInt2GemvComputeCapabilitySupported(
            compute_capability)) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "The external W2 vocabulary head requires SM80 or newer");
    }

    const size_t num_outputs = bytecode_.output_names.size();
    if (head.hidden_output_port >= num_outputs ||
        head.logits_output_port >= num_outputs ||
        head.hidden_output_port == head.logits_output_port ||
        bytecode_.output_names[head.hidden_output_port].empty() ||
        !bytecode_.output_names[head.logits_output_port].empty()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "External W2 head output bindings are invalid");
    }
    for (size_t i = 0; i < num_outputs; ++i) {
      if (i != head.logits_output_port && bytecode_.output_names[i].empty()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "External W2 head has an unexpected empty output "
                     "binding");
      }
    }

    if (head.k == 0 || head.n == 0 || head.k % 16 != 0 ||
        head.k > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        head.n > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        !std::isfinite(head.soft_cap) || head.soft_cap <= 0.0f) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "External W2 head dimensions or soft cap are invalid");
    }
    const uint64_t weight_elements =
        static_cast<uint64_t>(head.k) * static_cast<uint64_t>(head.n);
    const uint64_t expected_weights_size = (weight_elements + 3) / 4;
    const uint64_t expected_scales_size =
        static_cast<uint64_t>(head.n) * sizeof(uint16_t);
    if (head.packed_weights == nullptr ||
        head.packed_weights_size != expected_weights_size ||
        head.bf16_scales == nullptr ||
        head.bf16_scales_size != expected_scales_size) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "External W2 head payload size is invalid");
    }

    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMalloc(&head_weights_, head.packed_weights_size),
               "cudaMalloc external W2 head weights"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpy(head_weights_, head.packed_weights,
                          head.packed_weights_size, cudaMemcpyHostToDevice),
               "cudaMemcpy external W2 head weights H2D"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMalloc(&head_scales_, head.bf16_scales_size),
               "cudaMalloc external W2 head BF16 scales"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMemcpy(head_scales_, head.bf16_scales, head.bf16_scales_size,
                          cudaMemcpyHostToDevice),
               "cudaMemcpy external W2 head BF16 scales H2D"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMalloc(&head_input_bf16_,
                          static_cast<size_t>(head.k) * sizeof(uint16_t)),
               "cudaMalloc external W2 head BF16 input scratch"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaMalloc(&head_output_bf16_,
                          static_cast<size_t>(head.n) * sizeof(uint16_t)),
               "cudaMalloc external W2 head BF16 output scratch"));

    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch initialized external W2 vocabulary head for "
               "%s (hidden_output=%u logits_output=%u k=%u n=%u "
               "weights_bytes=%zu scales_bytes=%zu)",
               bytecode_.function_name.c_str(), head.hidden_output_port,
               head.logits_output_port, head.k, head.n,
               head.packed_weights_size, head.bf16_scales_size);
    return {};
  }

  Expected<void> LaunchExternalHead() {
    if (!bytecode_.trtllm_head.has_value()) {
      return {};
    }
    const auto& head = *bytecode_.trtllm_head;
    LITERT_ASSIGN_OR_RETURN(
        auto* hidden_record,
        device_context_->GetRecord(output_handles_[head.hidden_output_port]));
    LITERT_ASSIGN_OR_RETURN(
        auto* logits_record,
        device_context_->GetRecord(output_handles_[head.logits_output_port]));
    const size_t required_hidden_bytes =
        static_cast<size_t>(head.k) * sizeof(float);
    const size_t required_logits_bytes =
        static_cast<size_t>(head.n) * sizeof(float);
    if (hidden_record->device_ptr == nullptr ||
        hidden_record->size < required_hidden_bytes ||
        logits_record->device_ptr == nullptr ||
        logits_record->size < required_logits_bytes) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "External W2 head LiteRT output buffer is too small");
    }

    LITERT_RETURN_IF_ERROR(
        CudaOk(LiteRtNvidiaLaunchF32ToBf16(
                   static_cast<const float*>(hidden_record->device_ptr),
                   head_input_bf16_, head.k, stream_),
               "LaunchF32ToBf16 external W2 head"));
    LITERT_RETURN_IF_ERROR(
        CudaOk(LiteRtNvidiaLaunchBf16Int2PerChannelGemv(
                   head_input_bf16_, static_cast<const uint8_t*>(head_weights_),
                   head_scales_, head_output_bf16_, static_cast<int>(head.k),
                   static_cast<int>(head.n), stream_),
               "LaunchBf16Int2PerChannelGemv external W2 head"));
    LITERT_RETURN_IF_ERROR(CudaOk(
        LiteRtNvidiaLaunchBf16SoftCapToF32(
            head_output_bf16_, static_cast<float*>(logits_record->device_ptr),
            head.n, head.soft_cap, stream_),
        "LaunchBf16SoftCapToF32 external W2 head"));
    return {};
  }

  void DestroyExternalHeadResources() {
    auto free_device_memory = [](void*& pointer, const char* what) {
      if (pointer == nullptr) {
        return;
      }
      const cudaError_t status = cudaFree(pointer);
      if (status != cudaSuccess) {
        LITERT_LOG(LITERT_ERROR, "%s: %s", what, cudaGetErrorString(status));
      }
      pointer = nullptr;
    };
    free_device_memory(head_output_bf16_,
                       "cudaFree external W2 head BF16 output scratch");
    free_device_memory(head_input_bf16_,
                       "cudaFree external W2 head BF16 input scratch");
    free_device_memory(head_scales_, "cudaFree external W2 head BF16 scales");
    free_device_memory(head_weights_, "cudaFree external W2 head weights");
  }

  // TensorRT-RTX runs parallel graph branches on auxiliary streams. Unless
  // the application provides them, the runtime creates and destroys its own
  // on every enqueue (about fifteen stream create/destroy calls per Gemma 4
  // decode step in the CUDA API trace), so hand it persistent streams once.
  Expected<void> CreateAuxStreams() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_AUX_STREAMS");
    if (value != nullptr && value[0] != '\0' && std::strcmp(value, "0") == 0) {
      return {};
    }
    const int32_t count = engine_->getNbAuxStreams();
    for (int32_t i = 0; i < count; ++i) {
      cudaStream_t aux_stream = nullptr;
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking),
                 "cudaStreamCreateWithFlags auxiliary"));
      aux_streams_.push_back(aux_stream);
    }
    if (count > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s provides %d auxiliary CUDA streams",
                 bytecode_.function_name.c_str(), count);
    }
    return {};
  }

  static bool UseSharedActivationArena() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_SHARED_ARENA");
    if (value != nullptr && value[0] != '\0') {
      return std::strcmp(value, "0") != 0;
    }
    return true;
  }

  static bool ProcessArenaAllowed() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_PROCESS_ARENA");
    if (value != nullptr && value[0] != '\0') {
      return std::strcmp(value, "0") != 0;
    }
    return true;
  }

  // Whether LITERT_NVIDIA_DISPATCH_SLOTS or LITERT_NVIDIA_EXECUTOR_SLOTS is
  // set: a context then keeps TensorRT-RTX's capture by default
  // (step_graph_mode.h). Both are read at every call, not once. DispatchSlots()
  // holds the slots that the dispatch read from the first variable at its
  // first use, whatever the variable says now.
  static bool SlotsVariablesSet() {
    return DispatchSlots() >= 2 ||
           litert::nvidia::SlotsVariableSet(
               std::getenv("LITERT_NVIDIA_DISPATCH_SLOTS")) ||
           litert::nvidia::SlotsVariableSet(
               std::getenv("LITERT_NVIDIA_EXECUTOR_SLOTS"));
  }

  // The step graphs of this context's own (StepGraphMode::kOwn and
  // kOwnRelaxed): the bindings they were captured for, or seen once without a
  // graph yet (exec null).
  struct OwnGraph {
    std::vector<void*> inputs;
    std::vector<void*> outputs;
    void* arena = nullptr;
    cudaGraphExec_t exec = nullptr;
    int64_t replays = 0;
    // Where the step's staged outputs are copied (StagedTargets).
    std::vector<void*> staged_targets;
  };

  bool SameBindings(const OwnGraph& graph) const {
    return graph.inputs == bound_input_ptrs_ &&
           graph.outputs == bound_output_ptrs_ &&
           graph.arena == bound_arena_ptr_ &&
           graph.staged_targets == StagedTargets();
  }

  void DestroyOwnGraphs() {
    for (auto& graph : own_graphs_) {
      if (graph.exec != nullptr) {
        cudaGraphExecDestroy(graph.exec);
      }
    }
    own_graphs_.clear();
  }

  struct BoundsMaskSlot {
    int32_t* host_bounds = nullptr;
    // The device's address of host_bounds when it is memory the device maps
    // (the invocation's zero-copy upload reads it there), null otherwise.
    void* host_bounds_device = nullptr;
    // Whether host_bounds is page-locked memory, freed with cudaFreeHost, or
    // pageable memory (AllocateHostCopyBuffer).
    bool host_bounds_page_locked = true;
    int32_t* device_bounds = nullptr;
    int32_t capacity_rows = 0;
  };

  void DestroyBoundsMaskSlots() {
    RelaxedCaptureScope relaxed_capture(/*always=*/true);
    size_t pageable_slots = 0;
    for (BoundsMaskSlot& slot : bounds_mask_slots_) {
      if (slot.host_bounds != nullptr && !slot.host_bounds_page_locked &&
          slot.host_bounds_device == nullptr) {
        ++pageable_slots;
      }
      FreeHostCopyBuffer(slot.host_bounds, slot.host_bounds_page_locked);
      if (slot.device_bounds != nullptr) {
        cudaFree(slot.device_bounds);
      }
      slot = BoundsMaskSlot{};
    }
    bounds_mask_slots_.clear();
    if (pageable_slots > 0) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s: %zu bounds mask slots held their bounds "
                 "in pageable host memory",
                 bytecode_.function_name.c_str(), pageable_slots);
    }
  }

  // The slot of input `index`, for `rows` mask rows. With `zero_copy`, the
  // host's side of a slot allocated now is memory the device maps, when the
  // bounds are small enough for the invocation's zero-copy upload and the
  // device maps host memory; a slot keeps the memory it has. Otherwise, and
  // when page-locked memory is turned off or was refused
  // (MappedHostCopyBufferAllowed), it is page-locked memory, or pageable
  // memory where the driver gives out none (AllocateHostCopyBuffer): the
  // bounds are then copied from it as from a host tensor.
  Expected<BoundsMaskSlot*> EnsureBoundsMaskSlot(int index, int32_t rows,
                                                 bool zero_copy) {
    if (bounds_mask_slots_.size() <= static_cast<size_t>(index)) {
      bounds_mask_slots_.resize(bytecode_.input_names.size());
    }
    BoundsMaskSlot& slot = bounds_mask_slots_[index];
    if (slot.host_bounds != nullptr && slot.device_bounds != nullptr &&
        slot.capacity_rows >= rows) {
      return &slot;
    }
    RelaxedCaptureScope relaxed_capture(/*always=*/true);
    if (slot.host_bounds != nullptr) {
      FreeHostCopyBuffer(slot.host_bounds, slot.host_bounds_page_locked);
      slot.host_bounds = nullptr;
      slot.host_bounds_device = nullptr;
      slot.host_bounds_page_locked = true;
    }
    if (slot.device_bounds != nullptr) {
      cudaFree(slot.device_bounds);
      slot.device_bounds = nullptr;
    }
    slot.capacity_rows = 0;
    const size_t bytes =
        (static_cast<size_t>(rows) + 1) * 2 * sizeof(int32_t);
    void* host_ptr = nullptr;
    void* host_device_ptr = nullptr;
    bool host_page_locked = true;
    if (!zero_copy || bytes > litert::nvidia::kZeroCopyMaxEntryBytes ||
        !MappedHostCopyBufferAllowed() ||
        !AllocateMappedHostMemory(bytes, &host_ptr, &host_device_ptr)) {
      host_device_ptr = nullptr;
      static std::atomic<bool> warned{false};
      litert::nvidia::UploadBufferError host_error;
      const litert::nvidia::UploadBuffer buffer = AllocateHostCopyBuffer(
          bytes, "bounds mask slot", &warned, &host_error);
      LITERT_RETURN_IF_ERROR(HostCopyBufferOk(host_error, "bounds mask slot"));
      host_ptr = buffer.data;
      host_page_locked = buffer.page_locked;
    }
    void* dev_ptr = nullptr;
    const cudaError_t dev_status = cudaMalloc(&dev_ptr, bytes);
    if (dev_status != cudaSuccess) {
      FreeHostCopyBuffer(host_ptr, host_page_locked);
      LITERT_RETURN_IF_ERROR(CudaOk(dev_status, "cudaMalloc bounds mask slot"));
    }
    slot.host_bounds = static_cast<int32_t*>(host_ptr);
    slot.host_bounds_device = host_device_ptr;
    slot.host_bounds_page_locked = host_page_locked;
    slot.device_bounds = static_cast<int32_t*>(dev_ptr);
    slot.capacity_rows = rows;
    return &slot;
  }

  // Host memory the device maps, for the invocation's zero-copy upload of
  // inputs that come in host buffers: the kernel cannot read those where
  // they are, so their bytes are put here first (UploadHostBytes), a slice
  // each. One allocation for the context, as large as the invocation before
  // asked for: the first invocation copies as it always did and sizes the
  // allocation, the next ones find their slices.
  struct ZeroCopyStaging {
    void* host = nullptr;
    void* device = nullptr;  // the device's address of `host`
    size_t capacity = 0;
    bool failed = false;  // the allocation failed: not tried again
  };

  // Before an invocation's inputs. No kernel reads the allocation by now:
  // every invocation that launched one waited for its stream, on an error
  // too.
  void PrepareZeroCopyStaging(bool active) {
    if (active && zero_copy_cursor_.wanted() > zero_copy_staging_.capacity &&
        !zero_copy_staging_.failed) {
      RelaxedCaptureScope relaxed_capture(/*always=*/true);
      const size_t wanted = zero_copy_cursor_.wanted();
      if (zero_copy_staging_.host != nullptr) {
        cudaFreeHost(zero_copy_staging_.host);
      }
      zero_copy_staging_ = ZeroCopyStaging{};
      if (AllocateMappedHostMemory(wanted, &zero_copy_staging_.host,
                                   &zero_copy_staging_.device)) {
        zero_copy_staging_.capacity = wanted;
      } else {
        zero_copy_staging_.failed = true;
      }
    }
    zero_copy_cursor_.Begin(active ? zero_copy_staging_.capacity : 0);
  }

  void DestroyZeroCopyStaging() {
    if (zero_copy_staging_.host != nullptr) {
      RelaxedCaptureScope relaxed_capture(/*always=*/true);
      cudaFreeHost(zero_copy_staging_.host);
    }
    zero_copy_staging_ = ZeroCopyStaging{};
  }

  // Uploads the `bytes` of a host buffer at `host` to `dst` on stream_: by
  // the invocation's zero-copy upload from a slice of the staging when it
  // takes them and a slice is left, by a copy (named `what` in its error)
  // otherwise, after what is pending for the same device bytes.
  Expected<void> UploadHostBytes(void* dst, const void* host, size_t bytes,
                                 ZeroCopyScatter* scatter, const char* what) {
    if (scatter->Accepts(bytes)) {
      const size_t offset = zero_copy_cursor_.Take(bytes);
      if (offset != litert::nvidia::ZeroCopyStagingCursor::kNoSlice) {
        char* slice = static_cast<char*>(zero_copy_staging_.host) + offset;
        std::memcpy(slice, host, bytes);
        if (scatter->Add(
                {dst,
                 static_cast<const char*>(zero_copy_staging_.device) + offset,
                 slice, bytes})) {
          return {};
        }
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Zero-copy upload launch failed");
      }
    }
    if (!scatter->FlushOverlapping(dst, bytes)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Zero-copy upload launch failed");
    }
    scatter->CountCopy();
    return CudaOk(
        cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, stream_),
        what);
  }

  void DestroyBoolMaskStaging() {
    RelaxedCaptureScope relaxed_capture(/*always=*/true);
    for (BoolMaskStagingSlot& slot : mask_staging_.slots) {
      if (slot.done != nullptr) {
        if (slot.recorded) {
          cudaEventSynchronize(slot.done);
        }
        cudaEventDestroy(slot.done);
      }
      if (slot.host_bounds != nullptr) {
        cudaFreeHost(slot.host_bounds);
      }
      if (slot.device_bounds != nullptr) {
        cudaFree(slot.device_bounds);
      }
      slot = BoolMaskStagingSlot{};
    }
    mask_staging_.next_slot = 0;
  }

  static bool CudaGraphFallbackEnabled() {
    return litert::nvidia::CudaGraphFallbackEnabledFromEnv(
        std::getenv("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_FALLBACK"));
  }

  // Disables TensorRT-RTX whole-graph capture when enqueueV3 fails during
  // capture: terminates any in-progress capture, synchronizes all streams
  // before destroying the old context, recreates the context from the same
  // runtime config with CudaGraphStrategy::kDISABLED, and restores every
  // binding, device memory buffer, auxiliary stream, and profiler.
  Expected<void> TryDisableCudaGraphCapture(const Error& original_error) {
    static_assert(litert::nvidia::kStreamCaptureStatusNone ==
                      static_cast<int>(cudaStreamCaptureStatusNone),
                  "kStreamCaptureStatusNone mismatch");
    static_assert(litert::nvidia::kStreamCaptureStatusActive ==
                      static_cast<int>(cudaStreamCaptureStatusActive),
                  "kStreamCaptureStatusActive mismatch");
    static_assert(litert::nvidia::kStreamCaptureStatusInvalidated ==
                      static_cast<int>(cudaStreamCaptureStatusInvalidated),
                  "kStreamCaptureStatusInvalidated mismatch");
    static_assert(litert::nvidia::kMinCudaCaptureError ==
                      static_cast<int>(cudaErrorStreamCaptureUnsupported),
                  "kMinCudaCaptureError mismatch");
    static_assert(litert::nvidia::kMaxCudaCaptureError ==
                      static_cast<int>(cudaErrorStreamCaptureWrongThread),
                  "kMaxCudaCaptureError mismatch");
    if (!whole_graph_capture_ || !runtime_config_ || !engine_) {
      return original_error;
    }
    const cudaError_t last_error = cudaPeekAtLastError();
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    const cudaError_t capture_query =
        cudaStreamIsCapturing(stream_, &capture_status);
    if (capture_query != cudaSuccess) {
      capture_status = cudaStreamCaptureStatusNone;
    }
    const int effective_error = last_error != cudaSuccess
                                    ? static_cast<int>(last_error)
                                    : static_cast<int>(capture_query);
    litert::nvidia::CaptureFailureFacts facts;
    facts.whole_graph_capture = whole_graph_capture_;
    facts.fallback_enabled = CudaGraphFallbackEnabled();
    facts.stream_capture_status = static_cast<int>(capture_status);
    facts.last_cuda_error = effective_error;
    facts.completed_enqueues = completed_enqueues_;
    facts.updates_state_in_place = UpdatesStateInPlace();
    if (litert::nvidia::DecideCaptureFailure(facts) !=
        litert::nvidia::CaptureFailureAction::kDisableCapture) {
      return original_error;
    }
    if (litert::nvidia::IsStreamCapturing(static_cast<int>(capture_status))) {
      cudaGraph_t captured = nullptr;
      static_cast<void>(cudaStreamEndCapture(stream_, &captured));
      if (captured != nullptr) {
        static_cast<void>(cudaGraphDestroy(captured));
      }
    }
    static_cast<void>(cudaGetLastError());
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return original_error;
    }
    for (cudaStream_t aux_stream : aux_streams_) {
      if (aux_stream != nullptr &&
          cudaStreamSynchronize(aux_stream) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return original_error;
      }
    }
    if (!runtime_config_->setCudaGraphStrategy(
            nvinfer1::CudaGraphStrategy::kDISABLED)) {
      return original_error;
    }
    const auto clear_binding_cache = [&]() {
      std::fill(bound_input_ptrs_.begin(), bound_input_ptrs_.end(), nullptr);
      std::fill(bound_output_ptrs_.begin(), bound_output_ptrs_.end(), nullptr);
      bound_arena_ptr_ = nullptr;
      bound_arena_size_ = 0;
      bound_arena_version_ = 0;
      bound_arena_bytes_ = 0;
    };
    whole_graph_capture_ = false;
    completed_enqueues_ = 0;
    execution_context_.reset();
    execution_context_.reset(
        engine_->createExecutionContext(runtime_config_.get()));
    if (!execution_context_) {
      clear_binding_cache();
      return original_error;
    }
    if (layer_profiler_) {
      execution_context_->setProfiler(layer_profiler_.get());
    }
    if (bound_arena_ptr_ != nullptr && bound_arena_bytes_ > 0) {
      execution_context_->setDeviceMemoryV2(bound_arena_ptr_,
                                            bound_arena_bytes_);
    }
    if (!aux_streams_.empty()) {
      execution_context_->setAuxStreams(
          aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
    }
    for (size_t i = 0; i < bound_input_ptrs_.size(); ++i) {
      if (bound_input_ptrs_[i] == nullptr ||
          bytecode_.input_names[i].empty()) {
        continue;
      }
      if (!execution_context_->setTensorAddress(
              bytecode_.input_names[i].c_str(), bound_input_ptrs_[i])) {
        clear_binding_cache();
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Failed to rebind TensorRT input after disabling CUDA "
                     "graph capture");
      }
    }
    for (size_t i = 0; i < bound_output_ptrs_.size(); ++i) {
      if (bound_output_ptrs_[i] == nullptr ||
          bytecode_.output_names[i].empty()) {
        continue;
      }
      if (!execution_context_->setTensorAddress(
              bytecode_.output_names[i].c_str(), bound_output_ptrs_[i])) {
        clear_binding_cache();
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Failed to rebind TensorRT output after disabling CUDA "
                     "graph capture");
      }
    }
    for (const auto& output : debug_outputs_) {
      if (output.device == nullptr || output.name.empty()) {
        continue;
      }
      if (!execution_context_->setTensorAddress(output.name.c_str(),
                                                output.device.get())) {
        clear_binding_cache();
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Failed to rebind TensorRT debug output after disabling "
                     "CUDA graph capture");
      }
    }
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch %s: CUDA graph capture failed "
               "(capture_status=%d cuda_error=%d); the engine runs without "
               "CUDA graph capture",
               bytecode_.function_name.c_str(),
               static_cast<int>(capture_status), effective_error);
    return {};
  }

  // The engine, then the external head, on stream_.
  Expected<void> EnqueueDirect(bool* enqueue_v3_failed = nullptr) {
    if (enqueue_v3_failed != nullptr) *enqueue_v3_failed = false;
    if (!execution_context_->enqueueV3(stream_)) {
      if (enqueue_v3_failed != nullptr) *enqueue_v3_failed = true;
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "TensorRT enqueueV3 failed");
    }
    ++completed_enqueues_;
    LITERT_RETURN_IF_ERROR(CopyBackStagedOutputs());
    return LaunchExternalHead();
  }

  // An output bound to memory that one of the step's inputs uses, without
  // the engine declaring it an in-place alias of that input: LiteRT-LM
  // passes one buffer as a state's input and output (the Mamba2 SSM and
  // convolution states). TensorRT takes an engine's inputs and outputs not
  // to overlap: a kernel writing such an output may overwrite input values
  // another has yet to read (Nemotron 3.5's prefill writes its SSM states
  // transposed while reading the old ones, and read a few new values: up to
  // 2% off at the next layers). Such an output goes to a buffer of its own,
  // copied into LiteRT's buffer after the engine (CopyBackStagedOutputs).
  // Not a state that the compiler marked as a plugin's update of the very
  // input whose buffer it is bound to (RecordAliasedOutputs): the input has
  // no other reader, and the plugin writes only what the step changes, where
  // a buffer of its own costs the state's size in memory and two copies of
  // it per step (a cache of a long context is hundreds of megabytes).
  // Returns the address to bind the output to.
  Expected<void*> StageOutputSharedWithInput(int index, void* device_ptr,
                                             size_t size) {
    if (staged_outputs_.size() < bytecode_.output_names.size()) {
      staged_outputs_.resize(bytecode_.output_names.size());
    }
    StagedOutput& staged = staged_outputs_[index];
    staged.target = nullptr;
    bound_in_place_[index] = false;
    switch (shared_output_memo_.Classify(static_cast<size_t>(index),
                                         in_place_input_of_output_[index],
                                         device_ptr, size)) {
      case litert::nvidia::SharedOutputDisposition::kNotShared:
        return device_ptr;
      case litert::nvidia::SharedOutputDisposition::kInPlace:
        bound_in_place_[index] = true;
        if (!staged.in_place_logged) {
          staged.in_place_logged = true;
          LITERT_LOG(LITERT_INFO,
                     "NVIDIA dispatch %s: output %s is updated in place of "
                     "input %d (%zu bytes that are not copied)",
                     bytecode_.function_name.c_str(),
                     bytecode_.output_names[index].c_str(),
                     in_place_input_of_output_[index], size);
        }
        return device_ptr;
      case litert::nvidia::SharedOutputDisposition::kStagedFallback:
        break;
    }
    if (staged.capacity < size) {
      void* buffer = nullptr;
      LITERT_RETURN_IF_ERROR(
          CudaOk(cudaMalloc(&buffer, size), "cudaMalloc staged output"));
      staged.device = std::shared_ptr<void>(buffer, cudaFree);
      staged.capacity = size;
      const std::string warning = litert::nvidia::FormatStagedStateWarning(
          bytecode_.function_name, bytecode_.output_names[index], size);
      LITERT_LOG(LITERT_WARNING, "%s", warning.c_str());
    }
    staged.target = device_ptr;
    staged.bytes = size;
    return staged.device.get();
  }

  // The staged outputs' copies, up to kLiteRtNvidiaMaxCopies per kernel
  // launch: a decode step of Nemotron 3.5 stages 23 convolution states of
  // 72 KB, which as copies of their own cost it 0.9 ms.
  Expected<void> CopyBackStagedOutputs() {
    LiteRtNvidiaCopy copies[kLiteRtNvidiaMaxCopies];
    int count = 0;
    for (const auto& staged : staged_outputs_) {
      if (staged.target == nullptr) {
        continue;
      }
      copies[count++] = {staged.target, staged.device.get(), staged.bytes};
      if (count == kLiteRtNvidiaMaxCopies) {
        LITERT_RETURN_IF_ERROR(
            CudaOk(LiteRtNvidiaLaunchCopies(copies, count, stream_),
                   "LiteRtNvidiaLaunchCopies staged outputs"));
        count = 0;
      }
    }
    if (count > 0) {
      LITERT_RETURN_IF_ERROR(
          CudaOk(LiteRtNvidiaLaunchCopies(copies, count, stream_),
                 "LiteRtNvidiaLaunchCopies staged outputs"));
    }
    return {};
  }

  std::vector<void*> StagedTargets() const {
    std::vector<void*> targets;
    targets.reserve(staged_outputs_.size());
    for (const auto& staged : staged_outputs_) {
      targets.push_back(staged.target);
    }
    return targets;
  }

  // The step's work: enqueued directly, or (the context's own step graph)
  // replayed from the graph captured for the current bindings. Bindings seen
  // for the first time run directly, so that lazy work (expert arenas, kernel
  // specialization) stays out of the graph; their second step captures.
  Expected<void> EnqueueStep(bool* enqueue_v3_failed = nullptr) {
    if (enqueue_v3_failed != nullptr) *enqueue_v3_failed = false;
    if (!own_graph_enabled_) {
      if (whole_graph_capture_) {
        last_graph_mode_ = invocation_count_ <= 1
                               ? "whole_graph_eager"
                               : (invocation_count_ == 2
                                      ? "whole_graph_capture"
                                      : "whole_graph_replay");
      } else {
        last_graph_mode_ = "eager";
      }
      return EnqueueDirect(enqueue_v3_failed);
    }
    for (auto& graph : own_graphs_) {
      if (!SameBindings(graph)) {
        continue;
      }
      if (graph.exec == nullptr) {
        last_graph_mode_ = "own_graph_capture";
        return CaptureOwnGraph(&graph);
      }
      last_graph_mode_ = "own_graph_replay";
      LITERT_RETURN_IF_ERROR(CudaOk(cudaGraphLaunch(graph.exec, stream_),
                                    "cudaGraphLaunch step graph"));
      ++graph.replays;
      return {};
    }
    constexpr size_t kMaxOwnGraphs = 4;
    if (own_graphs_.size() >= kMaxOwnGraphs) {
      if (own_graphs_.front().exec != nullptr) {
        cudaGraphExecDestroy(own_graphs_.front().exec);
      }
      own_graphs_.erase(own_graphs_.begin());
    }
    own_graphs_.push_back(OwnGraph{bound_input_ptrs_, bound_output_ptrs_,
                                   bound_arena_ptr_, nullptr, 0,
                                   StagedTargets()});
    ++own_graph_direct_;
    last_graph_mode_ = "own_graph_direct";
    return EnqueueDirect();
  }

  // Whole-graph CUDA-graph capture is best effort for plain engines (no step
  // feed, no in-place state updates, no batched slot group, no drafter, and
  // not managing its own step graph).
  bool CanFallbackFromWholeGraphCapture() {
    return whole_graph_capture_ && !own_graph_enabled_ &&
           !bytecode_.step_feed.has_value() && !slot_group_ &&
           !draft_.enabled && !UpdatesStateInPlace();
  }

  // Recovers once per context when TensorRT-RTX whole-graph capture fails
  // inside enqueueV3 by recreating the execution context with CUDA graph
  // capture disabled and reapplying every binding in place.
  Expected<void> RecoverFromWholeGraphCaptureFailure(const Error& error) {
    whole_graph_capture_ = false;
    LITERT_LOG(LITERT_WARNING,
               "NVIDIA dispatch %s: CUDA graph capture failed (%s); "
               "this context runs without it",
               bytecode_.function_name.c_str(), error.Message().c_str());
    static_cast<void>(cudaGetLastError());
    SlotEngine::EndCaptureIfActive(stream_);
    for (cudaStream_t aux : aux_streams_) {
      SlotEngine::EndCaptureIfActive(aux);
    }
    static_cast<void>(cudaGetLastError());
    if (stream_ != nullptr) {
      static_cast<void>(cudaStreamSynchronize(stream_));
    }
    for (cudaStream_t aux : aux_streams_) {
      if (aux != nullptr) {
        static_cast<void>(cudaStreamSynchronize(aux));
      }
    }
    static_cast<void>(cudaGetLastError());
    if (!runtime_config_ || !engine_) {
      return error;
    }
    execution_context_.reset();
    if (!runtime_config_->setCudaGraphStrategy(
            nvinfer1::CudaGraphStrategy::kDISABLED)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to disable TensorRT CUDA graph strategy");
    }
    execution_context_.reset(
        engine_->createExecutionContext(runtime_config_.get()));
    if (!execution_context_) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to create fallback TensorRT execution context");
    }
    for (size_t i = 0; i < bound_input_ptrs_.size(); ++i) {
      if (bound_input_ptrs_[i] == nullptr ||
          bytecode_.input_names[i].empty()) {
        continue;
      }
      if (!execution_context_->setTensorAddress(
              bytecode_.input_names[i].c_str(), bound_input_ptrs_[i])) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Failed to rebind TensorRT input tensor");
      }
    }
    for (size_t i = 0; i < bound_output_ptrs_.size(); ++i) {
      if (bound_output_ptrs_[i] == nullptr ||
          bytecode_.output_names[i].empty()) {
        continue;
      }
      if (!execution_context_->setTensorAddress(
              bytecode_.output_names[i].c_str(), bound_output_ptrs_[i])) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Failed to rebind TensorRT output tensor");
      }
    }
    if (bound_arena_ptr_ != nullptr && bound_arena_size_ > 0) {
      execution_context_->setDeviceMemoryV2(
          bound_arena_ptr_, static_cast<int64_t>(bound_arena_size_));
    }
    if (layer_profiler_) {
      execution_context_->setProfiler(layer_profiler_.get());
    }
    if (!aux_streams_.empty()) {
      execution_context_->setAuxStreams(
          aux_streams_.data(), static_cast<int32_t>(aux_streams_.size()));
    }
    for (const auto& output : debug_outputs_) {
      if (!execution_context_->setTensorAddress(output.name.c_str(),
                                                output.device.get())) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Could not rebind debug output " + output.name);
      }
    }
    device_context_->UpdateLutMoeWholeGraphCapture(false);
    auto res = EnqueueStep();
    last_graph_mode_ = "whole_graph_fallback_eager";
    return res;
  }

  Expected<void> CaptureOwnGraph(OwnGraph* graph) {
    const char* name = bytecode_.function_name.c_str();
    cudaError_t status = cudaStreamBeginCapture(stream_, own_graph_mode_);
    if (status != cudaSuccess) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: cudaStreamBeginCapture: %s; the step "
                 "runs without its own graph",
                 name, cudaGetErrorString(status));
      static_cast<void>(cudaGetLastError());
      own_graph_enabled_ = false;
      last_graph_mode_ = "own_graph_fallback_eager";
      return EnqueueDirect();
    }
    const auto enqueued = EnqueueDirect();
    cudaGraph_t captured = nullptr;
    status = cudaStreamEndCapture(stream_, &captured);
    if (!enqueued || status != cudaSuccess || captured == nullptr) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: capturing the step failed (%s%s); the "
                 "step runs without its own graph",
                 name, enqueued ? "" : "enqueue failed, ",
                 cudaGetErrorString(status));
      if (captured != nullptr) {
        cudaGraphDestroy(captured);
      }
      static_cast<void>(cudaGetLastError());
      own_graph_enabled_ = false;
      last_graph_mode_ = "own_graph_fallback_eager";
      // Captured work never ran: enqueue the step for real.
      return EnqueueDirect();
    }
    ++own_graph_captures_;
    LogOwnGraph(captured);
    AutopsyOwnGraph(captured);
    TimelineOwnGraph(captured);
    cudaGraphExec_t exec = nullptr;
    status = cudaGraphInstantiate(&exec, captured, 0);
    cudaGraphDestroy(captured);
    if (status != cudaSuccess || exec == nullptr) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch %s: cudaGraphInstantiate: %s; the step runs "
                 "without its own graph",
                 name, cudaGetErrorString(status));
      static_cast<void>(cudaGetLastError());
      own_graph_enabled_ = false;
      last_graph_mode_ = "own_graph_fallback_eager";
      return EnqueueDirect();
    }
    graph->exec = exec;
    LITERT_RETURN_IF_ERROR(
        CudaOk(cudaGraphLaunch(exec, stream_), "cudaGraphLaunch step graph"));
    ++graph->replays;
    return {};
  }

  // LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_AUTOPSY=path: every kernel node of the
  // first captured step graph of each function timed on its own (a clone of
  // the graph with the other nodes removed, written to path.<function>), warm
  // and cold (two passes of a kernel that rewrites
  // 128 MB ahead of it flush L2; their own time is subtracted). A graph launch
  // costs 10-16 us here, more than most kernels, so each measurement captures
  // several launches of the node's graph into one graph and divides. One line
  // per node: index (the DOT's ID), grid, block, cold us, warm us. The CUPTI
  // tools do not see kernels on this host; this is the step's per-kernel
  // profile.
  void AutopsyOwnGraph(cudaGraph_t graph) {
    const char* path = std::getenv("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_AUTOPSY");
    if (path == nullptr || path[0] == '\0' || autopsy_done_) {
      return;
    }
    autopsy_done_ = true;
    size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess ||
        count == 0) {
      return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
      return;
    }
    constexpr size_t kFlushBytes = size_t{128} << 20;
    void* flush = nullptr;
    if (cudaMalloc(&flush, kFlushBytes) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return;
    }
    // One file per context: <path>.<tag>, where <tag> is the sanitized
    // function name for the first context of that name and appends
    // ".c<dump_context_id_>" when another model in the process shares the name.
    const std::string function_path =
        std::string(path) + "." + GraphDebugTag();
    FILE* out = std::fopen(function_path.c_str(), "w");
    if (out == nullptr) {
      cudaFree(flush);
      return;
    }
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int kIters = 10;
    auto time_graph = [&](cudaGraph_t g) -> double {
      cudaGraphExec_t exec = nullptr;
      if (cudaGraphInstantiate(&exec, g, 0) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return -1.0;
      }
      for (int i = 0; i < 2; ++i) {
        cudaGraphLaunch(exec, stream_);
      }
      cudaEventRecord(start, stream_);
      for (int i = 0; i < kIters; ++i) {
        cudaGraphLaunch(exec, stream_);
      }
      cudaEventRecord(stop, stream_);
      cudaEventSynchronize(stop);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      cudaGraphExecDestroy(exec);
      return ms * 1000.0 / kIters;
    };
    constexpr int kRepeatWarm = 10;
    constexpr int kRepeatCold = 4;
    // Two passes of the flush, captured once as a graph.
    cudaGraph_t flush_graph = nullptr;
    if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) ==
        cudaSuccess) {
      LiteRtNvidiaLaunchL2Flush(flush, kFlushBytes, stream_);
      LiteRtNvidiaLaunchL2Flush(flush, kFlushBytes, stream_);
      cudaStreamEndCapture(stream_, &flush_graph);
    }
    if (flush_graph == nullptr) {
      static_cast<void>(cudaGetLastError());
      std::fclose(out);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
      cudaFree(flush);
      return;
    }
    // `repeat` rounds of [flush,] node graph, chained as child graph nodes
    // of one graph; its time per round.
    auto time_sequence = [&](cudaGraph_t node_graph, bool with_flush,
                             int repeat) -> double {
      cudaGraph_t g = nullptr;
      if (cudaGraphCreate(&g, 0) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return -1.0;
      }
      cudaGraphNode_t previous = nullptr;
      bool ok = true;
      auto append = [&](cudaGraph_t child) {
        cudaGraphNode_t node = nullptr;
        ok = ok && cudaGraphAddChildGraphNode(
                       &node, g, previous == nullptr ? nullptr : &previous,
                       previous == nullptr ? 0 : 1, child) == cudaSuccess;
        previous = node;
      };
      for (int i = 0; i < repeat && ok; ++i) {
        if (with_flush) {
          append(flush_graph);
        }
        if (node_graph != nullptr) {
          append(node_graph);
        }
      }
      double us = -1.0;
      if (ok) {
        us = time_graph(g);
      } else {
        static_cast<void>(cudaGetLastError());
      }
      cudaGraphDestroy(g);
      return us < 0.0 ? us : us / repeat;
    };
    const double flush_us = time_sequence(nullptr, true, kRepeatCold);
    WriteGraphDebugHeader(out);
    std::fprintf(out, "# flush_us %.1f\n", flush_us);
    std::fprintf(out, "# node grid_x grid_y grid_z block_x cold_us warm_us\n");
    size_t timed = 0;
    for (size_t i = 0; i < count; ++i) {
      cudaGraphNodeType type;
      if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess ||
          type != cudaGraphNodeTypeKernel) {
        continue;
      }
      cudaGraph_t clone = nullptr;
      if (cudaGraphClone(&clone, graph) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        break;
      }
      cudaGraphNode_t keep = nullptr;
      if (cudaGraphNodeFindInClone(&keep, nodes[i], clone) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        cudaGraphDestroy(clone);
        break;
      }
      size_t clone_count = 0;
      cudaGraphGetNodes(clone, nullptr, &clone_count);
      std::vector<cudaGraphNode_t> clone_nodes(clone_count);
      cudaGraphGetNodes(clone, clone_nodes.data(), &clone_count);
      for (cudaGraphNode_t n : clone_nodes) {
        if (n != keep) {
          cudaGraphDestroyNode(n);
        }
      }
      const double warm = time_sequence(clone, false, kRepeatWarm);
      const double cold = time_sequence(clone, true, kRepeatCold) - flush_us;
      cudaKernelNodeParams params{};
      dim3 grid(0, 0, 0);
      dim3 block(0, 0, 0);
      if (cudaGraphKernelNodeGetParams(keep, &params) == cudaSuccess) {
        grid = params.gridDim;
        block = params.blockDim;
      } else {
        static_cast<void>(cudaGetLastError());
      }
      std::fprintf(out, "%zu %u %u %u %u %.2f %.2f\n", i, grid.x, grid.y,
                   grid.z, block.x, cold, warm);
      cudaGraphDestroy(clone);
      ++timed;
    }
    std::fclose(out);
    cudaGraphDestroy(flush_graph);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(flush);
    static_cast<void>(cudaGetLastError());
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s (c%d): autopsy of %zu kernel nodes written "
               "to %s (flush %.1f us)",
               bytecode_.function_name.c_str(), dump_context_id_, timed,
               function_path.c_str(), flush_us);
  }

  // LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_TIMELINE=path: the first captured step
  // graph of each context replayed with an event-record node after every
  // node, so that each node's time in the real step, with its launch gap and
  // its real data (the autopsy above replays a node alone, which a routed
  // expert kernel or a chunked attention may not survive), is the time
  // between its event and the one before. Written to path.<tag>: one line per
  // node, index (the DOT's ID), type (K kernel, M memcpy, S memset, O other),
  // end us from the step's start and its duration; the third launch of the
  // instrumented graph is the one read. Pure device-to-device memcpy nodes are
  // timed directly; host-touching memcpy nodes are replaced with empty nodes
  // in the timing clone so they do not replay transient host buffers or drop
  // the function.
  void TimelineOwnGraph(cudaGraph_t graph) {
    const char* path =
        std::getenv("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_TIMELINE");
    if (path == nullptr || path[0] == '\0' || timeline_done_) {
      return;
    }
    timeline_done_ = true;
    size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess ||
        count == 0) {
      return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
      return;
    }
    std::vector<char> types(count, 'O');
    std::vector<bool> skip_memcpy(count, false);
    size_t skipped_copies = 0;
    for (size_t i = 0; i < count; ++i) {
      cudaGraphNodeType type;
      if (cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess) {
        types[i] = type == cudaGraphNodeTypeKernel   ? 'K'
                   : type == cudaGraphNodeTypeMemcpy ? 'M'
                   : type == cudaGraphNodeTypeMemset ? 'S'
                                                     : 'O';
      }
      if (types[i] == 'M') {
        cudaMemcpy3DParms copy_params{};
        bool device_to_device = false;
        if (cudaGraphMemcpyNodeGetParams(nodes[i], &copy_params) ==
            cudaSuccess) {
          if (copy_params.kind == cudaMemcpyDeviceToDevice) {
            device_to_device = true;
          } else if (copy_params.kind == cudaMemcpyDefault) {
            cudaPointerAttributes src_attr{};
            cudaPointerAttributes dst_attr{};
            if (cudaPointerGetAttributes(&src_attr, copy_params.srcPtr.ptr) ==
                    cudaSuccess &&
                cudaPointerGetAttributes(&dst_attr, copy_params.dstPtr.ptr) ==
                    cudaSuccess &&
                src_attr.type == cudaMemoryTypeDevice &&
                dst_attr.type == cudaMemoryTypeDevice) {
              device_to_device = true;
            } else {
              static_cast<void>(cudaGetLastError());
            }
          }
        } else {
          static_cast<void>(cudaGetLastError());
        }
        if (!device_to_device) {
          skip_memcpy[i] = true;
          ++skipped_copies;
        }
      }
      if (types[i] != 'K' && types[i] != 'S' && types[i] != 'M') {
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA dispatch %s (c%d): no timeline (node %zu is not a "
                   "kernel, memcpy, or memset)",
                   bytecode_.function_name.c_str(), dump_context_id_, i);
        return;
      }
    }
    cudaGraph_t clone = nullptr;
    if (cudaGraphClone(&clone, graph) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return;
    }
    std::vector<cudaEvent_t> events(count + 1, nullptr);
    bool ok = true;
    for (size_t i = 0; ok && i <= count; ++i) {
      ok =
          cudaEventCreateWithFlags(&events[i], cudaEventDefault) == cudaSuccess;
    }
    // Every event node sits on the chain: it depends on its node and the
    // node's dependents depend on it, so an event records when its node is
    // done and before the next node starts. The start event precedes the
    // roots.
    std::vector<cudaGraphNode_t> in_clone(count, nullptr);
    for (size_t i = 0; ok && i < count; ++i) {
      ok = cudaGraphNodeFindInClone(&in_clone[i], nodes[i], clone) ==
           cudaSuccess;
    }
    // Preserve edge data. CUDA 13 promoted the CUDA 12 _v2 entry points to
    // the unsuffixed names; the signatures are otherwise identical.
#if CUDART_VERSION >= 13000
    constexpr auto get_dependencies = cudaGraphNodeGetDependencies;
    constexpr auto get_dependents = cudaGraphNodeGetDependentNodes;
    constexpr auto add_dependencies = cudaGraphAddDependencies;
#else
    constexpr auto get_dependencies = cudaGraphNodeGetDependencies_v2;
    constexpr auto get_dependents = cudaGraphNodeGetDependentNodes_v2;
    constexpr auto add_dependencies = cudaGraphAddDependencies_v2;
#endif
    // Replace any host-touching memcpy node in the timing clone with an empty
    // node preserving its dependency edges, so the remaining nodes still time.
    for (size_t i = 0; ok && i < count; ++i) {
      if (!skip_memcpy[i]) continue;
      size_t num_deps = 0;
      size_t num_next = 0;
      ok = get_dependencies(in_clone[i], nullptr, nullptr, &num_deps) ==
               cudaSuccess &&
           get_dependents(in_clone[i], nullptr, nullptr, &num_next) ==
               cudaSuccess;
      std::vector<cudaGraphNode_t> deps(num_deps);
      std::vector<cudaGraphEdgeData> dep_edges(num_deps);
      std::vector<cudaGraphNode_t> next(num_next);
      std::vector<cudaGraphEdgeData> next_edges(num_next);
      if (ok && num_deps > 0) {
        ok = get_dependencies(in_clone[i], deps.data(), dep_edges.data(),
                              &num_deps) == cudaSuccess;
      }
      if (ok && num_next > 0) {
        ok = get_dependents(in_clone[i], next.data(), next_edges.data(),
                            &num_next) == cudaSuccess;
      }
      cudaGraphNode_t empty = nullptr;
      if (ok) {
        ok = cudaGraphAddEmptyNode(&empty, clone, nullptr, 0) == cudaSuccess;
      }
      for (size_t k = 0; ok && k < num_deps; ++k) {
        ok = add_dependencies(clone, &deps[k], &empty, nullptr, 1) ==
             cudaSuccess;
      }
      for (size_t d = 0; ok && d < num_next; ++d) {
        ok = add_dependencies(clone, &empty, &next[d], nullptr, 1) ==
             cudaSuccess;
      }
      if (ok) {
        ok = cudaGraphDestroyNode(in_clone[i]) == cudaSuccess;
      }
      if (ok) {
        in_clone[i] = empty;
      }
    }
    cudaGraphNode_t event_node = nullptr;
    if (ok) {
      ok = cudaGraphAddEventRecordNode(&event_node, clone, nullptr, 0,
                                       events[count]) == cudaSuccess;
    }
    for (size_t i = 0; ok && i < count; ++i) {
      size_t dependencies = 0;
      ok = get_dependencies(in_clone[i], nullptr, nullptr, &dependencies) ==
           cudaSuccess;
      if (ok && dependencies == 0) {
        ok = add_dependencies(clone, &event_node, &in_clone[i], nullptr, 1) ==
             cudaSuccess;
      }
    }
    for (size_t i = 0; ok && i < count; ++i) {
      size_t dependents = 0;
      ok = get_dependents(in_clone[i], nullptr, nullptr, &dependents) ==
           cudaSuccess;
      std::vector<cudaGraphNode_t> next(dependents);
      std::vector<cudaGraphEdgeData> edges(dependents);
      if (ok && dependents > 0) {
        ok = get_dependents(in_clone[i], next.data(), edges.data(),
                            &dependents) == cudaSuccess;
      }
      cudaGraphNode_t after = nullptr;
      ok = ok && cudaGraphAddEventRecordNode(&after, clone, &in_clone[i], 1,
                                             events[i]) == cudaSuccess;
      for (size_t d = 0; ok && d < dependents; ++d) {
        ok = add_dependencies(clone, &after, &next[d], nullptr, 1) ==
             cudaSuccess;
      }
    }
    cudaGraphExec_t exec = nullptr;
    if (ok) {
      ok = cudaGraphInstantiate(&exec, clone, 0) == cudaSuccess;
    }
    for (int launch = 0; ok && launch < 3; ++launch) {
      ok = cudaGraphLaunch(exec, stream_) == cudaSuccess &&
           cudaStreamSynchronize(stream_) == cudaSuccess;
    }
    const std::string function_path =
        std::string(path) + "." + GraphDebugTag();
    FILE* out = ok ? std::fopen(function_path.c_str(), "w") : nullptr;
    if (out != nullptr) {
      std::vector<std::pair<float, size_t>> ends;
      ends.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, events[count], events[i]) ==
            cudaSuccess) {
          ends.emplace_back(ms * 1000.0f, i);
        } else {
          static_cast<void>(cudaGetLastError());
        }
      }
      std::sort(ends.begin(), ends.end());
      const float total = ends.empty() ? 0.0f : ends.back().first;
      WriteGraphDebugHeader(out);
      if (skipped_copies > 0) {
        std::fprintf(out, "# skipped_host_memcpy %zu\n", skipped_copies);
      }
      std::fprintf(out, "# total_us %.1f nodes %zu\n", total, count);
      std::fprintf(out, "# node type end_us dur_us\n");
      float previous = 0.0f;
      for (const auto& [end, i] : ends) {
        std::fprintf(out, "%zu %c %.1f %.1f\n", i, types[i], end,
                     end - previous);
        previous = end;
      }
      std::fclose(out);
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch %s (c%d): timeline of %zu nodes written to "
                 "%s (%.1f us, skipped_host_memcpy=%zu)",
                 bytecode_.function_name.c_str(), dump_context_id_, count,
                 function_path.c_str(), total, skipped_copies);
    } else {
      LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch %s (c%d): no timeline (%s)",
                 bytecode_.function_name.c_str(), dump_context_id_,
                 cudaGetErrorString(cudaGetLastError()));
    }
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    cudaGraphDestroy(clone);
    for (cudaEvent_t e : events) {
      if (e != nullptr) cudaEventDestroy(e);
    }
    static_cast<void>(cudaGetLastError());
  }

  // What the captured step holds; LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_DOT=dir
  // also writes it as a DOT file (kernel names, grids and arguments).
  void LogOwnGraph(cudaGraph_t graph) {
    const char* name = bytecode_.function_name.c_str();
    size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) {
      return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    if (count > 0 &&
        cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
      return;
    }
    int kernels = 0, copies = 0, memsets = 0, events = 0, others = 0;
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type;
      if (cudaGraphNodeGetType(node, &type) != cudaSuccess) {
        continue;
      }
      switch (type) {
        case cudaGraphNodeTypeKernel:
          ++kernels;
          break;
        case cudaGraphNodeTypeMemcpy:
          ++copies;
          break;
        case cudaGraphNodeTypeMemset:
          ++memsets;
          break;
        case cudaGraphNodeTypeWaitEvent:
        case cudaGraphNodeTypeEventRecord:
          ++events;
          break;
        default:
          ++others;
          break;
      }
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch %s captured its step: %zu graph nodes (%d "
               "kernels, %d copies, %d memsets, %d events, %d other)",
               name, count, kernels, copies, memsets, events, others);
    const char* dot_dir = std::getenv("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH_DOT");
    if (dot_dir != nullptr && dot_dir[0] != '\0') {
      const std::string path =
          JoinPath(dot_dir, GraphDebugTag() + "_" +
                                std::to_string(own_graph_captures_) + ".dot");
      const cudaError_t status = cudaGraphDebugDotPrint(
          graph, path.c_str(), cudaGraphDebugDotFlagsVerbose);
      LITERT_LOG(LITERT_INFO, "NVIDIA dispatch %s (c%d) step graph to %s: %s",
                 name, dump_context_id_, path.c_str(),
                 cudaGetErrorString(status));
    }
  }

  // The runtime cache file of this engine, by its function and its content.
  // An engine from an AOT artifact is named by the artifact's fingerprint:
  // the locator's, which the artifact was checked against when it was opened
  // (its bytes, or the identity of the file its writer fingerprinted), and
  // which stands in the artifact's own file name. Hashing the plan instead
  // read all of it at every start (the E2B's four plans are 223 MB and took
  // 0.34 s, the E4B's 402 MB and 0.61 s). An engine without an artifact is
  // named by a hash of its plan.
  std::string RuntimeCachePath(const std::string& dir) const {
    const std::string function_name =
        SanitizeCacheComponent(bytecode_.function_name);
    const std::string engine_key =
        aot_fingerprint_.has_value()
            ? Hex64(aot_fingerprint_->low) + Hex64(aot_fingerprint_->high)
            : Hex64(Fnv1a64(bytecode_.engine_data, bytecode_.engine_size));
    return JoinPath(
        dir, function_name + "_" + engine_key + ".trt_rtx_runtime_cache");
  }

  Expected<void> ConfigureRuntimeCache() {
    const std::string cache_dir = RuntimeCacheDir();
    if (cache_dir.empty() || runtime_config_ == nullptr) {
      return {};
    }
    runtime_cache_path_ = RuntimeCachePath(cache_dir);
    runtime_cache_.reset(runtime_config_->createRuntimeCache());
    if (!runtime_cache_) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX failed to create runtime cache for %s",
                 bytecode_.function_name.c_str());
      runtime_cache_path_.clear();
      return {};
    }

    std::vector<uint8_t> serialized_cache;
    if (ReadBinaryFile(runtime_cache_path_, &serialized_cache) &&
        !serialized_cache.empty()) {
      if (runtime_cache_->deserialize(serialized_cache.data(),
                                      serialized_cache.size())) {
        LITERT_LOG(LITERT_INFO,
                   "NVIDIA TensorRT-RTX loaded runtime cache for %s "
                   "(bytes=%zu path=%s)",
                   bytecode_.function_name.c_str(), serialized_cache.size(),
                   runtime_cache_path_.c_str());
      } else {
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA TensorRT-RTX ignored invalid runtime cache for %s "
                   "(path=%s)",
                   bytecode_.function_name.c_str(),
                   runtime_cache_path_.c_str());
      }
    }

    if (!runtime_config_->setRuntimeCache(*runtime_cache_)) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX failed to enable runtime cache for %s",
                 bytecode_.function_name.c_str());
      runtime_cache_.reset();
      runtime_cache_path_.clear();
      return {};
    }

    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX runtime cache enabled for %s (path=%s)",
               bytecode_.function_name.c_str(), runtime_cache_path_.c_str());
    return {};
  }

  void SaveRuntimeCache() {
    if (!runtime_cache_ || !runtime_config_ || runtime_cache_path_.empty()) {
      return;
    }
    TrtPtr<nvinfer1::IHostMemory> serialized_cache(runtime_cache_->serialize());
    if (!serialized_cache || serialized_cache->data() == nullptr ||
        serialized_cache->size() == 0) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX runtime cache for %s serialized empty",
                 bytecode_.function_name.c_str());
      return;
    }
    auto saved = litert::nvidia::PersistValidatedRuntimeCache(
        *runtime_config_, serialized_cache->data(), serialized_cache->size(),
        runtime_cache_path_);
    if (saved) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA TensorRT-RTX saved runtime cache for %s "
                 "(bytes=%zu path=%s)",
                 bytecode_.function_name.c_str(), serialized_cache->size(),
                 runtime_cache_path_.c_str());
    } else {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA TensorRT-RTX failed to save runtime cache for %s "
                 "(path=%s): %s",
                 bytecode_.function_name.c_str(), runtime_cache_path_.c_str(),
                 saved.Error().Message().c_str());
    }
  }

  // Debug helper: writes the deserialized engine's detailed layer/tensor
  // information as JSON to
  // $LITERT_NVIDIA_DISPATCH_ENGINE_INFO_DIR/<function>.json so post-fusion
  // kernels seen by profilers can be mapped back to shapes.
  void DumpEngineInfo() const {
    const char* dir = std::getenv("LITERT_NVIDIA_DISPATCH_ENGINE_INFO_DIR");
    if (dir == nullptr || dir[0] == '\0' || engine_ == nullptr) {
      return;
    }
    TrtPtr<nvinfer1::IEngineInspector> inspector(
        engine_->createEngineInspector());
    const char* info = inspector ? inspector->getEngineInformation(
                                       nvinfer1::LayerInformationFormat::kJSON)
                                 : nullptr;
    if (info == nullptr) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch engine info unavailable for %s",
                 bytecode_.function_name.c_str());
      return;
    }
    const std::string path = JoinPath(dir, GraphDebugTag() + ".json");
    if (WriteBinaryFile(path, info, std::strlen(info))) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch wrote engine info for %s (c%d) to %s",
                 bytecode_.function_name.c_str(), dump_context_id_,
                 path.c_str());
    }
  }

  static bool DispatchDumpIoEnabled() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_DUMP_IO");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
  }

  // LITERT_NVIDIA_DISPATCH_DUMP_IO=top<K>[:<file>] also records the K largest
  // values of every row of every large float output that is no state (the
  // logits; a long context's KV caches, as wide as a vocabulary, are left
  // out) with their indices: a numerics probe of one step against the same
  // step on another build or backend. Without <file> the rows go to the log;
  // with it, one JSON line per output and step is appended to <file>:
  //   {"context":C,"function":"decode","step":N,"output":"logits","rows":R,
  //    "columns":V,"top":[[[index,value],...],...]}
  // where C numbers the invocation contexts of the process (two models, the
  // base and its drafter, share function names).
  static int DispatchDumpTopCount() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_DUMP_IO");
    if (value == nullptr || std::strncmp(value, "top", 3) != 0) return 0;
    return std::max(0, std::atoi(value + 3));
  }

  static const char* DispatchDumpTopFile() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_DUMP_IO");
    if (value == nullptr || std::strncmp(value, "top", 3) != 0) return nullptr;
    const char* colon = std::strchr(value + 3, ':');
    return colon == nullptr || colon[1] == '\0' ? nullptr : colon + 1;
  }

  // LITERT_NVIDIA_DISPATCH_DUMP_IO=dir:<path> also writes every input and
  // output of every step to <path>/<function>/step<N>/<input|output>_<i>.raw,
  // the step's data for a run of the same signature elsewhere (run_model).
  static const char* DispatchDumpDir() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_DUMP_IO");
    if (value == nullptr || std::strncmp(value, "dir:", 4) != 0) return nullptr;
    return value + 4;
  }

  // LITERT_NVIDIA_DISPATCH_DUMP_OUTPUTS=<dir>[:<max_steps>[:<max_mb>]] (any
  // LITERT_NVIDIA_DISPATCH_DUMP_IO mode may run beside it) writes every
  // output of the first <max_steps> steps of every context (default 8) that
  // is at most <max_mb> MB (default 16), as
  // <dir>/c<context>/<function>/step<N>/out_<i>.raw, and one
  // JSON line per file to <dir>/index.jsonl, in the order the outputs were
  // produced: {"seq":S,"context":C,"function":F,"step":N,"output":i,
  // "name":...,"element_type":T,"dims":[...],"stored_half":H,"state":K,
  // "input_dims":[...],"bytes":B,"skipped":"","file":"c<C>/<F>/step<N>/out_<i>.raw"}
  // (an output above <max_mb> keeps its line with "skipped":"size" and no
  // file, so a reader knows it existed);
  // "state" marks an output whose device memory is an input's (the in-place
  // KV caches, declared as aliases by the engine or not), dumped at every
  // step of a context that emits nothing else (a prefill) and at the first
  // step of any other; "input_dims" are the step's token input's (the first
  // integer input of rank at most 2: a prefill chunk's count, a decode
  // step's one, a verify step's few), which tell the signatures apart. A
  // numerics guard compares two runs' files in that order and names the first
  // tensor that differs.
  static const char* DumpOutputsSpec() {
    const char* value = std::getenv("LITERT_NVIDIA_DISPATCH_DUMP_OUTPUTS");
    return value == nullptr || value[0] == '\0' ? nullptr : value;
  }

  static std::string DumpOutputsDir() {
    return litert::nvidia::ParseDumpOutputsSpec(DumpOutputsSpec()).dir;
  }

  static int DumpOutputsMaxSteps() {
    return litert::nvidia::ParseDumpOutputsSpec(DumpOutputsSpec()).max_steps;
  }

  static size_t DumpOutputsMaxBytes() {
    return litert::nvidia::ParseDumpOutputsSpec(DumpOutputsSpec()).max_bytes;
  }

  static uint64_t NextDumpOutputsSeq() {
    static std::atomic<uint64_t> next{0};
    return next.fetch_add(1);
  }

  // Which of the step's outputs are state, for the dumps
  // (dump_output_filter.h): from the engine's aliases and the device
  // addresses the step's tensor buffers have now.
  Expected<std::vector<bool>> StateOfOutputs() {
    std::vector<const void*> input_ptrs;
    input_ptrs.reserve(input_handles_.size());
    for (const auto handle : input_handles_) {
      if (handle == 0) continue;
      auto input_record = device_context_->GetRecord(handle);
      if (input_record.HasValue() && (*input_record)->device_ptr != nullptr) {
        input_ptrs.push_back((*input_record)->device_ptr);
      }
    }
    std::vector<const void*> output_ptrs;
    output_ptrs.reserve(output_handles_.size());
    for (const auto handle : output_handles_) {
      LITERT_ASSIGN_OR_RETURN(auto* record, device_context_->GetRecord(handle));
      output_ptrs.push_back(record->device_ptr);
    }
    return litert::nvidia::ClassifyStateOutputs(aliased_input_of_output_,
                                                input_ptrs, output_ptrs);
  }

  // The dims of the step's token input (the first integer input of rank at
  // most 2: the tokens or the positions, "[1024]" for a prefill chunk, "[1]"
  // for a decode step, "[4]" for a verify step, as Gemma's signatures
  // declare them), as a JSON array, or "[]" when there is none.
  std::string DumpInputDims() {
    if (runtime_context_ == nullptr ||
        runtime_context_->get_tensor_buffer_tensor_type == nullptr) {
      return "[]";
    }
    for (const auto handle : input_handles_) {
      if (handle == 0) continue;
      auto record = device_context_->GetRecord(handle);
      if (!record.HasValue() || (*record)->tensor_buffer == nullptr) continue;
      LiteRtRankedTensorType type{};
      if (runtime_context_->get_tensor_buffer_tensor_type(
              (*record)->tensor_buffer, &type) != kLiteRtStatusOk) {
        continue;
      }
      const bool integer = type.element_type == kLiteRtElementTypeInt32 ||
                           type.element_type == kLiteRtElementTypeInt64;
      if (!integer || type.layout.rank > 2) continue;
      std::string dims = "[";
      for (uint32_t d = 0; d < type.layout.rank; ++d) {
        dims += (d == 0 ? "" : ",") + std::to_string(type.layout.dimensions[d]);
      }
      return dims + "]";
    }
    return "[]";
  }

  void DumpOutputToDir(int index, const std::string& name,
                       LiteRtTensorBuffer tensor_buffer, void* device_ptr,
                       size_t size, bool state, const std::string& input_dims) {
    const std::string dir = DumpOutputsDir();
    if (dir.empty() || device_ptr == nullptr || size == 0 ||
        dump_outputs_step_ > DumpOutputsMaxSteps()) {
      return;
    }
    // Above the cap: an index line without a file, so a reader knows the
    // output existed and was not dumped (the caches of a long context).
    const bool skipped = size > DumpOutputsMaxBytes();
    LiteRtRankedTensorType type{};
    bool have_type = false;
    if (tensor_buffer != nullptr && runtime_context_ != nullptr &&
        runtime_context_->get_tensor_buffer_tensor_type != nullptr) {
      have_type = runtime_context_->get_tensor_buffer_tensor_type(
                      tensor_buffer, &type) == kLiteRtStatusOk;
    }
    const std::string function =
        SanitizeCacheComponent(bytecode_.function_name);
    const std::string relative = "c" + std::to_string(dump_context_id_) + "/" +
                                 function + "/step" +
                                 std::to_string(dump_outputs_step_) + "/out_" +
                                 std::to_string(index) + ".raw";
    const std::string step_dir =
        JoinPath(JoinPath(JoinPath(dir, "c" + std::to_string(dump_context_id_)),
                          function),
                 "step" + std::to_string(dump_outputs_step_));
    std::error_code directory_error;
    std::filesystem::create_directories(step_dir, directory_error);
    if (!skipped) {
      std::vector<unsigned char> bytes(size);
      cudaStreamSynchronize(stream_);
      if (cudaMemcpy(bytes.data(), device_ptr, size, cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
        (void)cudaGetLastError();
        return;
      }
      if (!WriteBinaryFile(JoinPath(dir, relative), bytes.data(),
                           bytes.size())) {
        LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch could not write %s",
                   relative.c_str());
        return;
      }
    }
    std::string dims;
    if (have_type) {
      for (uint32_t d = 0; d < type.layout.rank; ++d) {
        dims += (d == 0 ? "" : ",") + std::to_string(type.layout.dimensions[d]);
      }
    }
    bool stored_half = false;
    if (have_type) {
      const auto half = StoredAsHalf(name, type);
      stored_half = half.HasValue() && *half;
    }
    const std::string line =
        "{\"seq\":" + std::to_string(NextDumpOutputsSeq()) +
        ",\"context\":" + std::to_string(dump_context_id_) +
        ",\"function\":\"" + function +
        "\",\"step\":" + std::to_string(dump_outputs_step_) +
        ",\"output\":" + std::to_string(index) + ",\"name\":\"" +
        SanitizeCacheComponent(name) + "\",\"element_type\":" +
        std::to_string(have_type ? static_cast<int>(type.element_type) : -1) +
        ",\"dims\":[" + dims +
        "],\"stored_half\":" + (stored_half ? "true" : "false") +
        ",\"state\":" + (state ? "true" : "false") +
        ",\"input_dims\":" + input_dims + ",\"bytes\":" + std::to_string(size) +
        ",\"skipped\":" + (skipped ? "\"size\"" : "\"\"") + ",\"file\":\"" +
        (skipped ? std::string() : relative) + "\"}\n";
    static std::mutex index_mutex;
    std::lock_guard<std::mutex> lock(index_mutex);
    FILE* out = std::fopen(JoinPath(dir, "index.jsonl").c_str(), "a");
    if (out != nullptr) {
      std::fputs(line.c_str(), out);
      std::fclose(out);
    }
  }

  // The step counter of this context for the outputs dump (every Invoke).
  int dump_outputs_step_ = 0;

  void DumpDeviceBufferToFile(const char* kind, int index, void* device_ptr,
                              size_t size) {
    const char* dir = DispatchDumpDir();
    if (dir == nullptr || device_ptr == nullptr || size == 0) return;
    const std::string step_dir =
        JoinPath(JoinPath(dir, SanitizeCacheComponent(bytecode_.function_name)),
                 "step" + std::to_string(dump_step_));
    std::error_code directory_error;
    std::filesystem::create_directories(step_dir, directory_error);
    std::vector<unsigned char> bytes(size);
    cudaStreamSynchronize(stream_);
    if (cudaMemcpy(bytes.data(), device_ptr, size, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    const std::string path = JoinPath(
        step_dir, std::string(kind) + "_" + std::to_string(index) + ".raw");
    if (!WriteBinaryFile(path, bytes.data(), bytes.size())) {
      LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch could not write %s",
                 path.c_str());
    }
  }

  // The step counter of this context (each Invoke) and the context's number
  // in the process, both for the dumps above.
  int dump_step_ = 0;
  const int dump_context_id_ = NextDumpContextId();
  static int NextDumpContextId() {
    static std::atomic<int> next{0};
    return next.fetch_add(1);
  }
  static int NextFunctionOrdinal(const std::string& function_name) {
    static auto* mutex = new std::mutex();
    static auto* counts = new std::unordered_map<std::string, int>();
    std::lock_guard<std::mutex> lock(*mutex);
    return (*counts)[function_name]++;
  }
  std::string GraphDebugTag() const {
    return litert::nvidia::FormatGraphDebugTag(
        SanitizeCacheComponent(bytecode_.function_name), function_ordinal_,
        dump_context_id_);
  }
  void WriteGraphDebugHeader(FILE* out) {
    if (!model_basename_.empty()) {
      std::fprintf(
          out,
          "# context c%d function %s inputs %zu outputs %zu dims %s model %s\n",
          dump_context_id_, bytecode_.function_name.c_str(),
          bytecode_.input_names.size(), bytecode_.output_names.size(),
          DumpInputDims().c_str(), model_basename_.c_str());
    } else {
      std::fprintf(out,
                   "# context c%d function %s inputs %zu outputs %zu dims %s\n",
                   dump_context_id_, bytecode_.function_name.c_str(),
                   bytecode_.input_names.size(), bytecode_.output_names.size(),
                   DumpInputDims().c_str());
    }
  }

  void DumpDeviceBufferTop(const std::string& name,
                           LiteRtTensorBuffer tensor_buffer, void* device_ptr,
                           size_t size, bool state) {
    const int top = DispatchDumpTopCount();
    if (top <= 0 || device_ptr == nullptr || tensor_buffer == nullptr ||
        runtime_context_ == nullptr ||
        runtime_context_->get_tensor_buffer_tensor_type == nullptr) {
      return;
    }
    LiteRtRankedTensorType type;
    if (runtime_context_->get_tensor_buffer_tensor_type(tensor_buffer, &type) !=
            kLiteRtStatusOk ||
        (type.element_type != kLiteRtElementTypeFloat32 &&
         type.element_type != kLiteRtElementTypeFloat16) ||
        type.layout.rank == 0) {
      return;
    }
    const size_t columns =
        static_cast<size_t>(type.layout.dimensions[type.layout.rank - 1]);
    // Float16 logits (the 12B's) hold two bytes per value, as does a float32
    // tensor the engine keeps as FP16.
    const auto half = StoredAsHalf(name, type);
    const size_t element_bytes =
        type.element_type == kLiteRtElementTypeFloat16 ||
                (half.HasValue() && *half)
            ? 2
            : 4;
    const size_t count = size / element_bytes;
    if (dump_step_ == 1) {
      // An inventory of the outputs, once, for whoever wonders why a tensor
      // is not among the dumps.
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA dispatch dump inventory context=%d %s output=%s "
                 "type=%d rank=%u columns=%zu bytes=%zu element_bytes=%zu "
                 "state=%d",
                 dump_context_id_, bytecode_.function_name.c_str(),
                 name.c_str(), static_cast<int>(type.element_type),
                 type.layout.rank, columns, size, element_bytes, state ? 1 : 0);
    }
    // Logits only: a vocabulary's width, not an activation's, and no state
    // (a long context's KV caches are as wide as a vocabulary).
    const size_t rows =
        litert::nvidia::TopKDumpRows(state, columns, size, element_bytes);
    if (rows == 0) return;
    const size_t k = std::min(static_cast<size_t>(top), columns);
    std::vector<float> values(count);
    cudaStreamSynchronize(stream_);
    if (element_bytes == 2) {
      std::vector<uint16_t> bits(count);
      if (cudaMemcpy(bits.data(), device_ptr, count * sizeof(uint16_t),
                     cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
      }
      for (size_t i = 0; i < count; ++i) values[i] = HalfBitsToFloat(bits[i]);
    } else if (cudaMemcpy(values.data(), device_ptr, count * sizeof(float),
                          cudaMemcpyDeviceToHost) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    std::vector<int> order(columns);
    std::string json;
    for (size_t row = 0; row < rows; ++row) {
      const float* row_values = values.data() + row * columns;
      for (size_t i = 0; i < columns; ++i) order[i] = static_cast<int>(i);
      // Ties broken by index, as the CPU sampler's top-k orders them.
      std::partial_sort(order.begin(), order.begin() + k, order.end(),
                        [&](int a, int b) {
                          return row_values[a] > row_values[b] ||
                                 (row_values[a] == row_values[b] && a < b);
                        });
      std::string text;
      for (size_t i = 0; i < k; ++i) {
        char item[48];
        std::snprintf(item, sizeof(item), i == 0 ? "[%d,%.7g]" : ",[%d,%.7g]",
                      order[i], row_values[order[i]]);
        text += item;
      }
      if (DispatchDumpTopFile() == nullptr) {
        LITERT_LOG(
            LITERT_INFO,
            "NVIDIA dispatch top%zu context=%d %s step=%d %s row=%zu/%zu "
            "n=%zu: %s",
            k, dump_context_id_, bytecode_.function_name.c_str(), dump_step_,
            name.c_str(), row, rows, columns, text.c_str());
      } else {
        json += row == 0 ? "[" : ",[";
        json += text;
        json += "]";
      }
    }
    const char* file = DispatchDumpTopFile();
    if (file == nullptr) return;
    static std::mutex file_mutex;
    std::lock_guard<std::mutex> lock(file_mutex);
    FILE* out = std::fopen(file, "a");
    if (out == nullptr) {
      LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch could not append to %s",
                 file);
      return;
    }
    std::fprintf(out,
                 "{\"context\":%d,\"function\":\"%s\",\"step\":%d,"
                 "\"output\":\"%s\",\"rows\":%zu,\"columns\":%zu,"
                 "\"top\":[%s]}\n",
                 dump_context_id_, bytecode_.function_name.c_str(), dump_step_,
                 name.c_str(), rows, columns, json.c_str());
    std::fclose(out);
  }

  // Debug helper: logs the first bytes of a device buffer as floats and a
  // cheap checksum, synchronizing the stream first.
  void DumpDeviceBufferPrefix(const char* tag, const std::string& name,
                              void* device_ptr, size_t size) {
    float values[4] = {0, 0, 0, 0};
    const size_t copy_bytes = std::min(sizeof(values), size);
    cudaStreamSynchronize(stream_);
    if (cudaMemcpy(values, device_ptr, copy_bytes, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    unsigned char sample[64] = {};
    const size_t sample_bytes = std::min(sizeof(sample), size - size / 2);
    cudaMemcpy(sample, static_cast<const char*>(device_ptr) + size / 2,
               sample_bytes, cudaMemcpyDeviceToHost);
    // A failed debug copy must not leave its error for the next launch's
    // cudaGetLastError (the plugins report it as their own failure).
    (void)cudaGetLastError();
    unsigned int checksum = 0;
    for (size_t i = 0; i < sample_bytes; ++i) {
      checksum = checksum * 31 + sample[i];
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch io %s %s=%s f32[%g %g %g %g] midsum=%u", tag,
               bytecode_.function_name.c_str(), name.c_str(), values[0],
               values[1], values[2], values[3], checksum);
  }

  // A context that is no decode step, with batched decode steps on, or a plain
  // engine whose bytecode carries kTensorRtBytecodeFlagShareProcessArena (and
  // LITERT_NVIDIA_DISPATCH_PROCESS_ARENA is not "0"): it binds the process's
  // arena (ProcessActivationArena) when it enqueues instead of holding a
  // per-device-context activation arena.
  bool UsesProcessArena() {
    if (!process_arena_decided_) {
      process_arena_decided_ = true;
      std::error_code exists_error;
      const bool slot_process_arena =
          DispatchSlots() >= 2 && !bytecode_.step_feed.has_value() &&
          !draft_.enabled && !aot_residency_ &&
          (aot_path_.empty() ||
           !std::filesystem::exists(
               litert::nvidia::SlotArtifactPath(aot_path_, 2), exists_error));
      const bool plan_process_arena =
          bytecode_.ShareProcessArena() && ProcessArenaAllowed() &&
          !bytecode_.step_feed.has_value() && !draft_.enabled &&
          !aot_residency_ && !slot_group_ && !own_graph_enabled_ &&
          !UpdatesStateInPlace();
      process_arena_ = slot_process_arena || plan_process_arena;
    }
    return process_arena_ && device_memory_bytes_ > 0;
  }

  int64_t ComputeMaxNonStateRows() const {
    if (engine_ == nullptr) return 0;
    std::unordered_set<int> aliased_inputs;
    for (int idx : aliased_input_of_output_) {
      if (idx >= 0) aliased_inputs.insert(idx);
    }
    for (int idx : in_place_input_of_output_) {
      if (idx >= 0) aliased_inputs.insert(idx);
    }
    int64_t max_rows = 0;
    auto inspect_float_tensor = [&](const std::string& name) {
      if (name.empty() || litert::nvidia::IsMaskBoundsInput(name)) return;
      const nvinfer1::DataType dt = engine_->getTensorDataType(name.c_str());
      if (dt != nvinfer1::DataType::kFLOAT &&
          dt != nvinfer1::DataType::kHALF && dt != nvinfer1::DataType::kBF16) {
        return;
      }
      const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
      if (dims.nbDims < 2 || dims.nbDims > 3) return;
      int64_t rows = 1;
      for (int d = 0; d < dims.nbDims; ++d) {
        if (dims.d[d] <= 0) return;
        if (d + 1 < dims.nbDims) rows *= dims.d[d];
      }
      max_rows = std::max(max_rows, rows);
    };
    for (size_t i = 0; i < bytecode_.input_names.size(); ++i) {
      if (aliased_inputs.count(static_cast<int>(i))) continue;
      inspect_float_tensor(bytecode_.input_names[i]);
    }
    if (max_rows == 0) {
      for (size_t i = 0; i < bytecode_.input_names.size(); ++i) {
        if (aliased_inputs.count(static_cast<int>(i))) continue;
        const std::string& name = bytecode_.input_names[i];
        if (name.empty() || litert::nvidia::IsMaskBoundsInput(name)) continue;
        const nvinfer1::DataType dt = engine_->getTensorDataType(name.c_str());
        if (dt != nvinfer1::DataType::kINT32 &&
            dt != nvinfer1::DataType::kINT64) {
          continue;
        }
        const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
        if (dims.nbDims == 2 && dims.d[0] > 0 && dims.d[1] > 0) {
          max_rows = std::max(max_rows, dims.d[0] * dims.d[1]);
        } else if (dims.nbDims == 1 && dims.d[0] > 0) {
          max_rows = std::max(max_rows, dims.d[0]);
        }
      }
      for (size_t i = 0; i < bytecode_.output_names.size(); ++i) {
        if (i < aliased_input_of_output_.size() &&
            aliased_input_of_output_[i] >= 0) {
          continue;
        }
        if (i < in_place_input_of_output_.size() &&
            in_place_input_of_output_[i] >= 0) {
          continue;
        }
        inspect_float_tensor(bytecode_.output_names[i]);
      }
    }
    return max_rows;
  }

  Expected<void> BindSharedActivationArena() {
    // Bound once, to memory of this context's own (TakeDecodeSlots).
    if (decode_slots_arena_ != nullptr) return {};
    if (UsesProcessArena()) return {};
    if (device_memory_bytes_ <= 0) {
      // Nothing to bind: the engine has no activation memory (or the context
      // owns its own allocation).
      return {};
    }
    LITERT_ASSIGN_OR_RETURN(
        auto arena,
        device_context_->EnsureSharedActivationArena(
            static_cast<size_t>(device_memory_bytes_), stream_));
    // Small decode engines bind with their own device_memory_bytes_ so the
    // idle tail of the shared activation arena can hold borrowed LUT cache
    // slots safely (arch §4.9).
    const size_t bind_size =
        (device_context_->HasLutMoeCaches() &&
         device_context_->LutMoeBorrowEnabled() && is_small_engine_for_borrow_)
            ? static_cast<size_t>(device_memory_bytes_)
            : device_context_->shared_arena_size();
    if (arena.first != bound_arena_ptr_ ||
        arena.second != bound_arena_version_ ||
        bind_size != bound_arena_size_) {
      execution_context_->setDeviceMemoryV2(arena.first,
                                            static_cast<int64_t>(bind_size));
      bound_arena_ptr_ = arena.first;
      bound_arena_size_ = bind_size;
      bound_arena_version_ = arena.second;
      bound_arena_bytes_ =
          static_cast<int64_t>(device_context_->shared_arena_size());
    }
    return {};
  }

  // Minimum static bytes the engine expects for `tensor_name`, or 0 when
  // dynamic/empty/unavailable.
  size_t ExpectedEngineTensorBytes(const std::string& tensor_name) const {
    if (tensor_name.empty()) {
      return 0;
    }
    size_t raw_bytes = 0;
    if (engine_ != nullptr) {
      raw_bytes = EngineTensorStaticBytes(*engine_, tensor_name);
    } else if (aot_residency_) {
      const auto it = tensor_bytes_.find(tensor_name);
      if (it != tensor_bytes_.end()) {
        raw_bytes = it->second;
      }
    }
    if (litert::nvidia::IsMaskBoundsInput(tensor_name)) {
      return litert::nvidia::MaskBoundsLogicalBytes(tensor_name, raw_bytes);
    }
    return raw_bytes;
  }

  // Whether the engine keeps a float32 boundary tensor as FP16 (a KV cache
  // the compiler declared half: Fp16CacheStorageEnabled), from the probed
  // metadata or the engine.
  Expected<bool> StoredAsHalf(const std::string& tensor_name,
                              const LiteRtRankedTensorType& tensor_type) const {
    if (tensor_type.element_type != kLiteRtElementTypeFloat32) {
      return false;
    }
    if (aot_residency_) {
      const auto type = tensor_types_.find(tensor_name);
      if (type == tensor_types_.end()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Missing NVIDIA AOT tensor type metadata");
      }
      return type->second == nvinfer1::DataType::kHALF;
    }
    if (engine_ == nullptr) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "TensorRT engine is not initialized");
    }
    return engine_->getTensorDataType(tensor_name.c_str()) ==
           nvinfer1::DataType::kHALF;
  }

  Expected<bool> PrefersCudaTensorBuffer(const std::string& tensor_name) const {
    if (litert::nvidia::IsMaskBoundsInput(tensor_name)) {
      return false;
    }
    if (aot_residency_) {
      const auto location = tensor_locations_.find(tensor_name);
      if (location == tensor_locations_.end()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Missing NVIDIA AOT tensor location metadata");
      }
      return location->second == nvinfer1::TensorLocation::kDEVICE;
    }
    if (engine_ == nullptr) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "TensorRT engine is not initialized");
    }
    const nvinfer1::TensorLocation location =
        engine_->getTensorLocation(tensor_name.c_str());
    if (DispatchProfilingEnabled()) {
      LITERT_LOG(
          LITERT_INFO, "NVIDIA dispatch tensor location name=%s location=%s",
          tensor_name.c_str(),
          location == nvinfer1::TensorLocation::kHOST ? "HOST" : "DEVICE");
    }
    return location == nvinfer1::TensorLocation::kDEVICE;
  }

  Expected<bool> BindTensorAddressIfNeeded(const std::string& tensor_name,
                                           void* device_ptr, void** bound_ptr) {
    if (bound_ptr == nullptr) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Null TensorRT binding cache");
    }
    if (*bound_ptr == device_ptr) {
      return false;
    }
    if (!execution_context_->setTensorAddress(tensor_name.c_str(),
                                              device_ptr)) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   "Failed to bind TensorRT tensor");
    }
    *bound_ptr = device_ptr;
    return true;
  }

  Expected<LockedHostBuffer> GetReadableHostPointer(
      LiteRtTensorBuffer buffer) const {
    return GetHostPointer(buffer, kLiteRtTensorBufferLockModeRead);
  }

  Expected<LockedHostBuffer> GetWritableHostPointer(
      LiteRtTensorBuffer buffer) const {
    return GetHostPointer(buffer, kLiteRtTensorBufferLockModeWrite);
  }

  Expected<LockedHostBuffer> GetHostPointer(
      LiteRtTensorBuffer buffer, LiteRtTensorBufferLockMode mode) const {
    void* host = nullptr;
    LiteRtStatus status =
        runtime_context_->get_tensor_buffer_host_memory(buffer, &host);
    if (status == kLiteRtStatusOk && host != nullptr) {
      return LockedHostBuffer{buffer, host, false};
    }
    LITERT_RETURN_IF_ERROR(
        runtime_context_->lock_tensor_buffer(buffer, &host, mode));
    return LockedHostBuffer{buffer, host, true};
  }

  const LiteRtRuntimeContext* runtime_context_;
  LiteRtDispatchDeviceContext device_context_;
  std::shared_ptr<AotEngineResidency> aot_residency_;
  std::optional<litert::nvidia::TensorRtAotLocator> aot_locator_;
  // The content fingerprint of the AOT artifact the engine came from, if it
  // came from one (RuntimeCachePath).
  std::optional<litert::nvidia::TensorRtArtifactFingerprint> aot_fingerprint_;
  std::unordered_map<std::string, nvinfer1::TensorLocation> tensor_locations_;
  std::unordered_map<std::string, nvinfer1::DataType> tensor_types_;
  std::unordered_map<std::string, size_t> tensor_bytes_;
  bool resident_has_run_ = false;
  litert::nvidia::TensorRtBytecode bytecode_;
  // Declared after `bytecode_` so both initialize from the moved bytecode
  // before DetachSerializedBacking() resets `bytecode_.weight_store`.
  const int function_ordinal_ = NextFunctionOrdinal(bytecode_.function_name);
  const std::string model_basename_ =
      bytecode_.weight_store.has_value()
          ? litert::nvidia::PathBasename(bytecode_.weight_store->source_path)
          : std::string();
  litert::nvidia::MemoryProfiler memory_profiler_;
  litert::nvidia::TensorRtLogger logger_;
  // The device memory of the engine's weight store outlives the engine, and
  // its mapping into the engine goes before the engine.
  std::unique_ptr<litert::nvidia::EngineWeightMemory> weight_memory_;
  // The step feed's file table inside weight_memory_ (MapEngineWeights), or
  // null.
  const void* weight_memory_table_ = nullptr;
  TrtPtr<nvinfer1::IRuntime> runtime_;
  TrtPtr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<litert::nvidia::EngineWeightMapping> weight_mapping_;
  TrtPtr<nvinfer1::IRuntimeCache> runtime_cache_;
  TrtPtr<nvinfer1::IRuntimeConfig> runtime_config_;
  TrtPtr<nvinfer1::IExecutionContext> execution_context_;
  std::unique_ptr<litert::nvidia::TensorRtLayerProfiler> layer_profiler_;
  // The engine's debug outputs (BindDebugOutputs), where they go, and this
  // context's invocation count for their step directories.
  struct DebugOutput {
    std::string name;
    std::shared_ptr<void> device;
    size_t bytes = 0;
    std::string meta;
  };
  std::vector<DebugOutput> debug_outputs_;
  std::string debug_dir_;
  int debug_step_ = 0;
  litert::nvidia::DispatchInvocationProfiler invocation_profiler_;
  // Of the invocation that DeferRun() left pending: whether it is profiled,
  // and its metrics up to the wait.
  bool deferred_profile_ = false;
  DispatchProfileMetrics deferred_metrics_;
  cudaStream_t stream_ = nullptr;
  std::vector<cudaStream_t> aux_streams_;
  bool own_graph_enabled_ = false;
  // TensorRT-RTX captures this context's CUDA graph (kWHOLE_GRAPH_CAPTURE).
  bool whole_graph_capture_ = false;
  // Number of successful enqueueV3 calls on the current execution_context_.
  uint64_t completed_enqueues_ = 0;
  cudaStreamCaptureMode own_graph_mode_ = cudaStreamCaptureModeThreadLocal;
  std::vector<OwnGraph> own_graphs_;
  int64_t own_graph_captures_ = 0;
  int64_t own_graph_direct_ = 0;
  bool autopsy_done_ = false;
  bool timeline_done_ = false;
  std::vector<LiteRtTensorBufferHandle> input_handles_;
  std::vector<LiteRtTensorBufferHandle> output_handles_;
  std::vector<void*> bound_input_ptrs_;
  std::vector<void*> bound_output_ptrs_;
  // This step's input memory, [address, bytes) per input.
  std::vector<std::pair<void*, size_t>> input_ranges_;
  // How each output shares that memory (StageOutputSharedWithInput), kept
  // from step to step while the ranges and the output's buffer are the same.
  litert::nvidia::SharedOutputMemo shared_output_memo_;
  // Outputs that share an input's memory without an engine alias
  // (StageOutputSharedWithInput): the engine's buffer of each and where it
  // is copied after the engine (target null when the output is not staged).
  struct StagedOutput {
    std::shared_ptr<void> device;
    size_t capacity = 0;
    void* target = nullptr;
    size_t bytes = 0;
    // Bound in place of its input instead, and said so once.
    bool in_place_logged = false;
  };
  std::vector<StagedOutput> staged_outputs_;
  std::vector<int> aliased_input_of_output_;
  // The input that each output is a plugin's in-place update of, by the
  // compiler's mark (-1: none), and whether this step bound the output to
  // that input's buffer (RecordAliasedOutputs, StageOutputSharedWithInput).
  std::vector<int> in_place_input_of_output_;
  std::vector<bool> bound_in_place_;
  void* head_weights_ = nullptr;
  void* head_scales_ = nullptr;
  void* head_input_bf16_ = nullptr;
  void* head_output_bf16_ = nullptr;
  bool has_scheduling_info_ = false;
  LiteRtSchedulingInfo scheduling_info_{};
  // Shared activation arena bookkeeping; negative size means the context owns
  // its activation memory (kSTATIC allocation strategy).
  int64_t device_memory_bytes_ = -1;
  bool is_small_engine_for_borrow_ = false;
  void* bound_arena_ptr_ = nullptr;
  size_t bound_arena_size_ = 0;
  uint64_t bound_arena_version_ = 0;
  int64_t bound_arena_bytes_ = 0;
  uint64_t invocation_count_ = 0;
  const char* last_graph_mode_ = "none";
  // UsesProcessArena(): decided once.
  bool process_arena_decided_ = false;
  bool process_arena_ = false;
  // The thread and stream InvocationStreams knows this context by.
  std::thread::id noted_thread_;
  cudaStream_t noted_stream_ = nullptr;
  // The batched decode steps this context takes part in (StepWithSlots).
  std::string aot_path_;
  std::shared_ptr<DecodeSlotGroup> slot_group_;
  bool slot_group_tried_ = false;
  bool slot_context_counted_ = false;
  cudaEvent_t slot_ready_ = nullptr;
  // The decode slots handle whose slots are bound in this context
  // (BindDecodeSlot; read through DecodeSlots()), and the activation memory
  // the context then has of its own (TakeDecodeSlots).
  mutable std::mutex decode_slots_mutex_;
  std::shared_ptr<DecodeSlotsState> decode_slots_;
  void* decode_slots_arena_ = nullptr;
  // UpdatesStateInPlace: decided, and the states it found.
  bool states_in_place_known_ = false;
  size_t states_in_place_ = 0;
  uint64_t consecutive_invocations_ = 0;
  // The decode budget this invocation took (StepFeedBudget).
  uint32_t step_budget_ = UINT32_MAX;
  std::string runtime_cache_path_;

  // The specific buffers copied to their host caches by the step on the stream.
  std::vector<CudaTensorBufferInfo*> prefetched_;
  // Fixed per-input compact INT32 [rows + 1, 2] bounds slots so engine input
  // addresses remain constant across invocations (preserving CUDA graphs).
  std::vector<BoundsMaskSlot> bounds_mask_slots_;
  BoolMaskStaging mask_staging_;
  ZeroCopyStaging zero_copy_staging_;
  // This invocation's slices of zero_copy_staging_, and between invocations
  // what the last one asked for.
  litert::nvidia::ZeroCopyStagingCursor zero_copy_cursor_;
};

namespace {

LiteRtEnvironment static_environment = nullptr;
LiteRtOptions static_options = nullptr;
const LiteRtRuntimeContext* static_runtime_context = nullptr;
char build_id[128];

LiteRtStatus Initialize(const LiteRtRuntimeContext* runtime_context,
                        LiteRtEnvironment environment, LiteRtOptions options) {
  static_environment = environment;
  static_options = options;
  static_runtime_context = runtime_context;
  LiteRtEnvironmentOptions environment_options = nullptr;
  if (runtime_context != nullptr &&
      runtime_context->get_environment_options(
          environment, &environment_options) == kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       environment_options);
  }
  snprintf(build_id, sizeof(build_id),
           "NVIDIA TensorRT-RTX via NvInfer headers %d.%d.%d",
           NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH);
#if defined(_WIN32)
  // MSVC can take the address of an import thunk in this dispatch DLL rather
  // than the target function. Query the already loaded dependency itself.
  HMODULE sdk_module = GetModuleHandleA("tensorrt_rtx_1_7.dll");
  char sdk_path[32768] = {};
  if (!sdk_module ||
      !GetModuleFileNameA(sdk_module, sdk_path, sizeof(sdk_path))) {
    LITERT_LOG(LITERT_ERROR, "Cannot identify loaded TensorRT-RTX DLL");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  const int runtime_version = getInferLibVersion();
  const int runtime_build = getInferLibBuildVersion();
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX Windows SDK headers=%d.%d.%d.%d "
             "runtime_version=%d runtime_build=%d loaded_dll=%s",
             NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
             NV_TENSORRT_BUILD, runtime_version, runtime_build, sdk_path);
  if (runtime_version != (NV_TENSORRT_MAJOR * 100 + NV_TENSORRT_MINOR) * 100 +
                             NV_TENSORRT_PATCH ||
      runtime_build != NV_TENSORRT_BUILD) {
    LITERT_LOG(LITERT_ERROR, "TensorRT-RTX DLL does not match build headers");
    return kLiteRtStatusErrorRuntimeFailure;
  }
#else
  // Logs the runtime library and its version once, and refuses a runtime of
  // another major version or older than the headers (tensorrt_runtime.h).
  if (const LiteRtStatus status = litert::nvidia::CheckTensorRtRuntimeVersion();
      status != kLiteRtStatusOk) {
    return status;
  }
#endif
  return kLiteRtStatusOk;
}

LiteRtStatus GetVendorId(const char** vendor_id) {
  if (vendor_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *vendor_id = "NVIDIA";
  return kLiteRtStatusOk;
}

LiteRtStatus GetBuildId(const char** out_build_id) {
  if (out_build_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *out_build_id = build_id;
  return kLiteRtStatusOk;
}

LiteRtStatus GetCapabilities(int* capabilities) {
  if (capabilities == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextCreate(const LiteRtRuntimeContext* runtime_context,
                                 LiteRtOptions options,
                                 LiteRtDispatchDeviceContext* device_context) {
  if (runtime_context == nullptr || device_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto moe_stream_cfg =
      litert::nvidia::ParseMoeStreamConfig(runtime_context, options);
  if (!moe_stream_cfg) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch device context creation failed while parsing "
               "weight streaming options: %s",
               moe_stream_cfg.Error().Message().c_str());
    return moe_stream_cfg.Error().Status();
  }
  if (!moe_stream_cfg->sources.empty() &&
      std::getenv("CUDA_MODULE_LOADING") == nullptr) {
    // Streaming MoE kernels spin on stream_ while downstream TensorRT-RTX and
    // dispatch kernels continue launching; eager module loading prevents CUDA
    // 12 lazy loads from blocking h2d_stream_ submissions until watchdog
    // timeout.
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    setenv("CUDA_MODULE_LOADING", "EAGER", /*overwrite=*/0);
#endif
  }
  *device_context = new LiteRtDispatchDeviceContextT(
      runtime_context, std::move(*moe_stream_cfg));
  last_device_context = (*device_context)->serial();
  return kLiteRtStatusOk;
}

LiteRtStatus DeviceContextDestroy(LiteRtDispatchDeviceContext device_context) {
  // The context goes away whether the queued copies succeeded or not.
  const LiteRtStatus join_status = JoinPendingWork();
  if (device_context != nullptr &&
      last_device_context == device_context->serial()) {
    last_device_context = 0;
  }
  delete device_context;
  return join_status;
}

LiteRtStatus GetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (invocation_context == nullptr || tensor_type == nullptr ||
      tensor_buffer_requirements == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto requirements =
      invocation_context->GetInputRequirements(input_index, *tensor_type);
  if (!requirements) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch input requirements failed: index=%d %s: %s",
               input_index, DescribeTensorType(*tensor_type).c_str(),
               requirements.Error().Message().c_str());
    return requirements.Error().Status();
  }
  *tensor_buffer_requirements = *requirements;
  return kLiteRtStatusOk;
}

LiteRtStatus GetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  if (invocation_context == nullptr || tensor_type == nullptr ||
      tensor_buffer_requirements == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto requirements =
      invocation_context->GetOutputRequirements(output_index, *tensor_type);
  if (!requirements) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch output requirements failed: index=%d %s: %s",
               output_index, DescribeTensorType(*tensor_type).c_str(),
               requirements.Error().Message().c_str());
    return requirements.Error().Status();
  }
  *tensor_buffer_requirements = *requirements;
  return kLiteRtStatusOk;
}

LiteRtStatus RegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context, LiteRtTensorBuffer buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  if (device_context == nullptr || tensor_buffer_handle == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto handle = device_context->RegisterTensorBuffer(buffer);
  if (!handle) {
    LITERT_LOG(LITERT_ERROR, "NVIDIA dispatch buffer registration failed: %s",
               handle.Error().Message().c_str());
    return handle.Error().Status();
  }
  *tensor_buffer_handle = *handle;
  return kLiteRtStatusOk;
}

LiteRtStatus UnregisterTensorBuffer(LiteRtDispatchDeviceContext device_context,
                                    LiteRtTensorBufferHandle handle) {
  // The buffer is unregistered whether the queued copies succeeded or not.
  const LiteRtStatus join_status = JoinPendingWork();
  if (device_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(device_context->UnregisterTensorBuffer(handle));
  return join_status;
}

LiteRtStatus InvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  RelaxedCaptureScope relaxed_capture;
  auto context = LiteRtDispatchInvocationContextT::Create(
      runtime_context, device_context, exec_type, exec_bytecode_buffer,
      function_name, num_inputs, num_outputs);
  if (!context) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch invocation context creation failed for %s "
               "(inputs=%d outputs=%d bytecode_bytes=%zu): %s",
               function_name == nullptr ? "<null>" : function_name, num_inputs,
               num_outputs,
               exec_bytecode_buffer == nullptr ? 0 : exec_bytecode_buffer->size,
               context.Error().Message().c_str());
    return context.Error().Status();
  }
  *invocation_context = context->release();
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  RelaxedCaptureScope relaxed_capture;
  // The context goes away whether the queued copies succeeded or not.
  const LiteRtStatus join_status = JoinPendingWork();
  delete invocation_context;
  return join_status;
}

LiteRtStatus InvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(
      invocation_context->SetSchedulingInfo(scheduling_info));
  return kLiteRtStatusOk;
}

LiteRtStatus AttachInput(LiteRtDispatchInvocationContext invocation_context,
                         int graph_input_index,
                         LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto attached =
      invocation_context->AttachInput(graph_input_index, tensor_buffer_handle);
  if (!attached) {
    // The delegate reports only the status; the reason is logged here.
    LITERT_LOG(LITERT_ERROR, "NVIDIA dispatch failed to attach input %d: %s",
               graph_input_index, attached.Error().Message().c_str());
    return attached.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus AttachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int graph_output_index,
                          LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto attached = invocation_context->AttachOutput(graph_output_index,
                                                   tensor_buffer_handle);
  if (!attached) {
    LITERT_LOG(LITERT_ERROR, "NVIDIA dispatch failed to attach output %d: %s",
               graph_output_index, attached.Error().Message().c_str());
    return attached.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus DetachInput(LiteRtDispatchInvocationContext invocation_context,
                         int graph_input_index,
                         LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(
      invocation_context->DetachInput(graph_input_index, tensor_buffer_handle));
  return kLiteRtStatusOk;
}

LiteRtStatus DetachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int graph_output_index,
                          LiteRtTensorBufferHandle tensor_buffer_handle) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(invocation_context->DetachOutput(
      graph_output_index, tensor_buffer_handle));
  return kLiteRtStatusOk;
}

LiteRtStatus Invoke(LiteRtDispatchInvocationContext invocation_context) {
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto status = invocation_context->Invoke();
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "NVIDIA dispatch invoke failed: %s",
               status.Error().Message().c_str());
    return status.Error().Status();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus InvocationContextSetOptions(
    LiteRtDispatchInvocationContext invocation_context, LiteRtOptions options) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(invocation_context->SetOptions(options));
  return kLiteRtStatusOk;
}

LiteRtStatus StartMetricsCollection(
    LiteRtDispatchInvocationContext invocation_context, int detail_level) {
  if (invocation_context == nullptr ||
      invocation_context->device_context() == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  invocation_context->device_context()->StartMoeStreamMetrics(
      invocation_context, detail_level);
  return kLiteRtStatusOk;
}

LiteRtStatus StopMetricsCollection(
    LiteRtDispatchInvocationContext invocation_context,
    LiteRtDispatchMetrics* metrics) {
  if (invocation_context == nullptr ||
      invocation_context->device_context() == nullptr || metrics == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto collected = invocation_context->device_context()->StopMoeStreamMetrics(
      invocation_context);
  *metrics = collected.release();
  return kLiteRtStatusOk;
}

LiteRtStatus GetNumMetrics(LiteRtDispatchMetrics metrics, int* num_metrics) {
  if (metrics == nullptr || num_metrics == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_metrics = static_cast<int>(metrics->entries.size());
  return kLiteRtStatusOk;
}

LiteRtStatus GetMetric(LiteRtDispatchMetrics metrics, int metric_index,
                       LiteRtMetric* metric) {
  if (metrics == nullptr || metric == nullptr || metric_index < 0 ||
      static_cast<size_t>(metric_index) >= metrics->entries.size()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *metric = metrics->entries[static_cast<size_t>(metric_index)];
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyMetrics(LiteRtDispatchMetrics metrics) {
  delete metrics;
  return kLiteRtStatusOk;
}

static const LiteRtDispatchInterface_V1 NvidiaInterface = {
    /*.abi_header=*/{
        .struct_size = sizeof(LiteRtDispatchInterface_V1),
        .major_version = 1,
        .minor_version = 0,
        .reserved = 0,
    },
    /*.initialize=*/Initialize,
    /*.get_vendor_id=*/GetVendorId,
    /*.get_build_id=*/GetBuildId,
    /*.get_capabilities=*/GetCapabilities,
    /*.device_context_create=*/DeviceContextCreate,
    /*.device_context_destroy=*/DeviceContextDestroy,
    /*.get_input_requirements=*/GetInputRequirements,
    /*.get_output_requirements=*/GetOutputRequirements,
    /*.register_tensor_buffer=*/RegisterTensorBuffer,
    /*.unregister_tensor_buffer=*/UnregisterTensorBuffer,
    /*.invocation_context_create=*/InvocationContextCreate,
    /*.invocation_context_destroy=*/InvocationContextDestroy,
    /*.invocation_context_set_scheduling_info=*/
    InvocationContextSetSchedulingInfo,
    /*.attach_input=*/AttachInput,
    /*.attach_output=*/AttachOutput,
    /*.detach_input=*/DetachInput,
    /*.detach_output=*/DetachOutput,
    /*.invoke=*/Invoke,
    /*.start_metrics_collection=*/StartMetricsCollection,
    /*.stop_metrics_collection=*/StopMetricsCollection,
    /*.get_num_metrics=*/GetNumMetrics,
    /*.get_metric=*/GetMetric,
    /*.destroy_metrics=*/DestroyMetrics,
    /*.check_runtime_compatibility=*/CheckRuntimeCompatibility,
    /*.invocation_context_set_options=*/InvocationContextSetOptions,
};

static const LiteRtCustomTensorBufferHandlersDef_V1 NvidiaTensorBufferHandlers =
    {
        .abi_header =
            {
                .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
                .major_version = 1,
                .minor_version = 0,
                .reserved = 0,
            },
        .create_func = CreateCudaTensorBuffer,
        .destroy_func = DestroyCudaTensorBuffer,
        .lock_func = LockCudaTensorBuffer,
        .unlock_func = UnlockCudaTensorBuffer,
        .clear_func = ClearCudaTensorBuffer,
        .import_func = ImportCudaTensorBuffer,
        .device_tag = kLiteRtEnvOptionTagNull,
        .queue_tag = kLiteRtEnvOptionTagNull,
        .num_supported_buffer_types = 1,
        .supported_buffer_types = {kNvidiaCudaTensorBufferType},
    };

// Copies on the device, in the order of `copies`. With `wait`, returns when
// the copies are done. Without it, returns when they are queued, and they are
// pending (PendingTensorBufferCopies) until the next JoinPendingWork; a
// batch with a host write that has not reached the device is waited for all
// the same.
LiteRtStatus CopyNvidiaTensorBuffers(
    const LiteRtRuntimeContext* runtime_context,
    const LiteRtDispatchNvidiaTensorBufferCopy* copies, size_t num_copies,
    bool wait) {
  if (num_copies == 0) {
    return kLiteRtStatusOk;
  }
  if (copies == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t i = 0; i < num_copies; ++i) {
    if (copies[i].src == nullptr || copies[i].dst == nullptr ||
        copies[i].size == 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  if (runtime_context == nullptr ||
      runtime_context->get_tensor_buffer_type == nullptr ||
      runtime_context->get_tensor_buffer_tensor_type == nullptr ||
      runtime_context->get_tensor_buffer_packed_size == nullptr ||
      runtime_context->get_tensor_buffer_size == nullptr ||
      runtime_context->get_tensor_buffer_offset == nullptr ||
      runtime_context->get_tensor_buffer_custom_tensor_buffer_handle ==
          nullptr ||
      runtime_context->has_tensor_buffer_event == nullptr ||
      runtime_context->get_tensor_buffer_event == nullptr ||
      runtime_context->wait_event == nullptr) {
    return kLiteRtStatusErrorUnsupported;
  }

  RelaxedCaptureScope relaxed_capture(/*always=*/true);

  std::unordered_map<LiteRtTensorBuffer,
                     litert::nvidia::TensorBufferCopyBufferMeta>
      inspected;
  auto inspect_buffer =
      [&](LiteRtTensorBuffer buffer,
          litert::nvidia::TensorBufferCopyBufferMeta* out) -> LiteRtStatus {
    auto cached = inspected.find(buffer);
    if (cached != inspected.end()) {
      *out = cached->second;
      return kLiteRtStatusOk;
    }
    litert::nvidia::TensorBufferCopyBufferMeta meta;
    meta.buffer = buffer;
    LITERT_RETURN_IF_ERROR(
        runtime_context->get_tensor_buffer_type(buffer, &meta.buffer_type));
    LITERT_RETURN_IF_ERROR(runtime_context->get_tensor_buffer_tensor_type(
        buffer, &meta.tensor_type));
    LITERT_RETURN_IF_ERROR(runtime_context->get_tensor_buffer_packed_size(
        buffer, &meta.packed_size));
    if (meta.buffer_type == kNvidiaCudaTensorBufferType) {
      LITERT_RETURN_IF_ERROR(runtime_context->get_tensor_buffer_size(
          buffer, &meta.allocation_size));
      LITERT_RETURN_IF_ERROR(runtime_context->get_tensor_buffer_offset(
          buffer, &meta.buffer_offset));
      HwMemoryHandle handle = nullptr;
      LITERT_RETURN_IF_ERROR(
          runtime_context->get_tensor_buffer_custom_tensor_buffer_handle(
              buffer, &handle));
      meta.handle = handle;
      if (handle != nullptr) {
        CudaTensorBufferRegistry::Get().QueryBufferInfo(
            handle, &meta.registered_device_bytes, &meta.has_snapshot);
        if (meta.buffer_offset <= meta.allocation_size &&
            meta.packed_size <= meta.allocation_size - meta.buffer_offset) {
          auto view = litert::nvidia::ResolveCudaTensorBufferView(
              handle, meta.allocation_size, meta.buffer_offset,
              meta.packed_size);
          if (view.HasValue()) {
            cudaPointerAttributes attributes{};
            const cudaError_t attr_status =
                cudaPointerGetAttributes(&attributes, *view);
            if (attr_status == cudaSuccess &&
                attributes.devicePointer != nullptr &&
                (attributes.type == cudaMemoryTypeDevice ||
                 attributes.type == cudaMemoryTypeManaged)) {
              meta.is_cuda_device_memory = true;
              meta.device = attributes.device;
            } else {
              static_cast<void>(cudaGetLastError());
            }
          }
        }
      }
    }
    inspected.emplace(buffer, meta);
    *out = meta;
    return kLiteRtStatusOk;
  };

  std::vector<litert::nvidia::TensorBufferCopyEntryMeta> entries;
  entries.reserve(num_copies);
  for (size_t i = 0; i < num_copies; ++i) {
    litert::nvidia::TensorBufferCopyEntryMeta entry;
    LITERT_RETURN_IF_ERROR(inspect_buffer(copies[i].src, &entry.src));
    LITERT_RETURN_IF_ERROR(inspect_buffer(copies[i].dst, &entry.dst));
    entry.src_offset = copies[i].src_offset;
    entry.dst_offset = copies[i].dst_offset;
    entry.size = copies[i].size;
    entries.push_back(entry);
  }

  const bool step_ahead_active = StepAheadRegistry::Get().AnyActive(
      std::this_thread::get_id(), InvocationStreams::Get().SeveralThreads());
  std::vector<litert::nvidia::ResolvedTensorBufferCopy> resolved;
  LITERT_RETURN_IF_ERROR(litert::nvidia::ValidateAndResolveTensorBufferCopies(
      entries, step_ahead_active, &resolved));

  // Wait for producer events on every unique buffer after validation passes.
  std::unordered_set<LiteRtTensorBuffer> waited_buffers;
  std::unordered_set<LiteRtEvent> waited_events;
  auto wait_buffer_event = [&](LiteRtTensorBuffer buffer) -> LiteRtStatus {
    if (!waited_buffers.insert(buffer).second) {
      return kLiteRtStatusOk;
    }
    bool has_event = false;
    LITERT_RETURN_IF_ERROR(
        runtime_context->has_tensor_buffer_event(buffer, &has_event));
    if (!has_event) {
      return kLiteRtStatusOk;
    }
    LiteRtEvent event = nullptr;
    LITERT_RETURN_IF_ERROR(
        runtime_context->get_tensor_buffer_event(buffer, &event));
    if (event != nullptr && waited_events.insert(event).second) {
      LITERT_RETURN_IF_ERROR(
          runtime_context->wait_event(event, /*timeout_in_ms=*/-1));
    }
    return kLiteRtStatusOk;
  };
  for (size_t i = 0; i < num_copies; ++i) {
    LITERT_RETURN_IF_ERROR(wait_buffer_event(copies[i].src));
    LITERT_RETURN_IF_ERROR(wait_buffer_event(copies[i].dst));
  }

  const int target_device = resolved[0].device;
  int previous_device = -1;
  LITERT_RETURN_IF_ERROR(CudaStatus(cudaGetDevice(&previous_device),
                                    "cudaGetDevice tensor buffer copy"));
  struct ScopedDeviceRestore {
    int device = -1;
    bool restore = false;
    ~ScopedDeviceRestore() {
      if (restore) {
        static_cast<void>(cudaSetDevice(device));
      }
    }
  } device_restore{previous_device, previous_device != target_device};
  if (device_restore.restore) {
    LITERT_RETURN_IF_ERROR(CudaStatus(cudaSetDevice(target_device),
                                      "cudaSetDevice tensor buffer copy"));
  }

  LITERT_RETURN_IF_ERROR(
      CudaStatus(InvocationStreams::Get().SynchronizeInvocations(),
                 "synchronizing invocations before tensor buffer copy"));

  struct HandleRange {
    void* handle = nullptr;
    size_t alloc_bytes = 0;
  };
  std::vector<HandleRange> all_handles;
  std::unordered_map<void*, size_t> all_handle_index;
  std::vector<HandleRange> dst_handles;
  std::unordered_map<void*, size_t> dst_handle_index;
  auto note_handle = [](std::vector<HandleRange>& list,
                        std::unordered_map<void*, size_t>& index, void* handle,
                        size_t alloc_bytes) {
    auto it = index.find(handle);
    if (it == index.end()) {
      index.emplace(handle, list.size());
      list.push_back(HandleRange{handle, alloc_bytes});
    } else if (alloc_bytes > list[it->second].alloc_bytes) {
      list[it->second].alloc_bytes = alloc_bytes;
    }
  };
  for (const auto& entry : entries) {
    note_handle(all_handles, all_handle_index, entry.src.handle,
                entry.src.allocation_size);
    note_handle(all_handles, all_handle_index, entry.dst.handle,
                entry.dst.allocation_size);
    note_handle(dst_handles, dst_handle_index, entry.dst.handle,
                entry.dst.allocation_size);
  }

  LiteRtStatus status = kLiteRtStatusOk;
  auto& buffer_registry = CudaTensorBufferRegistry::Get();
  // Without `wait`: the bytes that the loop below uploads from the host.
  size_t uploaded_bytes = 0;
  // Upload pending host writes for all sources AND destinations first, so a
  // partial write into a destination preserves host-written bytes outside the
  // copied slice and same-buffer copies observe the host writes.
  for (const HandleRange& range : all_handles) {
    const bool had_host_write = buffer_registry.AnyHostNewer(range.handle);
    status = buffer_registry.Upload(range.handle, /*stream=*/nullptr,
                                    wait ? nullptr : &uploaded_bytes, nullptr,
                                    nullptr, range.alloc_bytes);
    if (status != kLiteRtStatusOk) {
      break;
    }
    if (had_host_write) {
      FusedGreedyRegistry::Get().ForgetRange(range.handle, range.alloc_bytes);
      GlobalFusedTopKRegistry().ForgetRange(range.handle, range.alloc_bytes);
      StepHandoffRegistry::Get().ForgetRange(range.handle, range.alloc_bytes);
    }
  }

  if (status == kLiteRtStatusOk) {
    for (const HandleRange& range : dst_handles) {
      buffer_registry.Discard(range.handle, range.alloc_bytes);
      FusedGreedyRegistry::Get().ForgetRange(range.handle, range.alloc_bytes);
      GlobalFusedTopKRegistry().ForgetRange(range.handle, range.alloc_bytes);
      DraftFeedRegistry::Get().ForgetRange(range.handle, range.alloc_bytes);
      StepHandoffRegistry::Get().ForgetRange(range.handle, range.alloc_bytes);
    }

    const std::vector<litert::nvidia::TensorBufferCopyBatch> batches =
        litert::nvidia::PlanTensorBufferCopyBatches(resolved,
                                                    kLiteRtNvidiaMaxCopies);
    for (const litert::nvidia::TensorBufferCopyBatch& batch : batches) {
      LiteRtNvidiaCopy batch_copies[kLiteRtNvidiaMaxCopies];
      for (size_t i = 0; i < batch.count; ++i) {
        const auto& copy = resolved[batch.begin + i];
        batch_copies[i] = LiteRtNvidiaCopy{copy.dst, copy.src, copy.bytes};
      }
      const cudaError_t launch_status = LiteRtNvidiaLaunchCopies(
          batch_copies, static_cast<int32_t>(batch.count), /*stream=*/nullptr);
      if (launch_status != cudaSuccess) {
        status = CudaStatus(launch_status,
                            "LiteRtNvidiaLaunchCopies tensor buffer copy");
        break;
      }
    }
  }

  if (!wait && uploaded_bytes > 0) {
    // An upload reads the host's copy of a buffer when the stream gets to it,
    // and the host may write that copy again once this call returns: such a
    // batch is waited for.
    PendingTensorBufferCopies().NoteBlockingFallback();
    wait = true;
  }
  if (!wait && status == kLiteRtStatusOk) {
    // The copies are on the NULL stream of `target_device`, which is current.
    std::vector<litert::nvidia::PendingCopies::Range> ranges;
    ranges.reserve(2 * resolved.size());
    size_t bytes = 0;
    for (const litert::nvidia::ResolvedTensorBufferCopy& copy : resolved) {
      ranges.push_back({reinterpret_cast<uintptr_t>(copy.src), copy.bytes});
      ranges.push_back({reinterpret_cast<uintptr_t>(copy.dst), copy.bytes});
      bytes += copy.bytes;
    }
    return CudaStatus(
        static_cast<cudaError_t>(PendingTensorBufferCopies().NoteQueued(
            target_device, ranges.data(), ranges.size(), bytes)),
        "queuing tensor buffer copies");
  }

  const LiteRtStatus sync_status =
      CudaStatus(cudaStreamSynchronize(nullptr),
                 "cudaStreamSynchronize tensor buffer copy");
  return status != kLiteRtStatusOk ? status : sync_status;
}

}  // namespace

extern "C" LiteRtStatus LiteRtDispatchNvidiaGreedySamplerCreate(
    LiteRtDispatchNvidiaGreedySampler* sampler) {
  if (sampler == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *sampler = nullptr;
  auto* context = new (std::nothrow) NvidiaGreedySamplerContext;
  if (context == nullptr) {
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  if (static_runtime_context == nullptr) {
    delete context;
    return kLiteRtStatusErrorUnsupported;
  }
  context->runtime_context = static_runtime_context;
  *sampler = context;
  return kLiteRtStatusOk;
}

extern "C" void LiteRtDispatchNvidiaGreedySamplerDestroy(
    LiteRtDispatchNvidiaGreedySampler sampler) {
  auto* context = static_cast<NvidiaGreedySamplerContext*>(sampler);
  DestroyNvidiaGreedySamplerResources(context);
  delete context;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaGreedySamplerSampleF32(
    LiteRtDispatchNvidiaGreedySampler sampler, LiteRtTensorBuffer logits,
    size_t count, int32_t* token_id) {
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  return SampleNvidiaGreedy(static_cast<NvidiaGreedySamplerContext*>(sampler),
                            logits, 1, count, token_id,
                            /*legacy_f32_only=*/true);
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaGreedySamplerSampleBatched(
    LiteRtDispatchNvidiaGreedySampler sampler, LiteRtTensorBuffer logits,
    size_t rows, size_t vocab_size, int32_t* token_ids) {
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  return SampleNvidiaGreedy(static_cast<NvidiaGreedySamplerContext*>(sampler),
                            logits, rows, vocab_size, token_ids,
                            /*legacy_f32_only=*/false);
}

extern "C" int32_t LiteRtDispatchNvidiaTopKCandidatesMaxK(void) {
  return LiteRtNvidiaTopKCandidatesMaxK();
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaTopKCandidatesCreate(
    LiteRtDispatchNvidiaTopKCandidates* selector) {
  if (selector == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *selector = nullptr;
  auto* context = new (std::nothrow) NvidiaTopKCandidatesContext;
  if (context == nullptr) {
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  if (static_runtime_context == nullptr) {
    delete context;
    return kLiteRtStatusErrorUnsupported;
  }
  context->runtime_context = static_runtime_context;
  context->tiled = TiledTopKEnabled();
  context->fused = FusedTopKEnabled();
  *selector = context;
  return kLiteRtStatusOk;
}

extern "C" void LiteRtDispatchNvidiaTopKCandidatesDestroy(
    LiteRtDispatchNvidiaTopKCandidates selector) {
  auto* context = static_cast<NvidiaTopKCandidatesContext*>(selector);
  DestroyNvidiaTopKCandidatesResources(context);
  delete context;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaTopKCandidatesSelect(
    LiteRtDispatchNvidiaTopKCandidates selector, LiteRtTensorBuffer logits,
    size_t rows, size_t vocab_size, int32_t k, int32_t* ids, float* values,
    int32_t* row_flags) {
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  return SelectNvidiaTopKCandidates(
      static_cast<NvidiaTopKCandidatesContext*>(selector), logits, rows,
      vocab_size, k, ids, values, row_flags);
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaCopyTensorBuffers(
    const LiteRtDispatchNvidiaTensorBufferCopy* copies, size_t num_copies) {
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  return CopyNvidiaTensorBuffers(static_runtime_context, copies, num_copies,
                                 /*wait=*/true);
}

// No join of the queued copies: these are queued on their stream, behind
// them. The invocations that returned early run on streams of their own, and
// are waited for.
extern "C" LiteRtStatus LiteRtDispatchNvidiaCopyTensorBuffersAsync(
    const LiteRtDispatchNvidiaTensorBufferCopy* copies, size_t num_copies) {
  LITERT_RETURN_IF_ERROR(JoinPendingRuns());
  return CopyNvidiaTensorBuffers(static_runtime_context, copies, num_copies,
                                 /*wait=*/false);
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaJoinTensorBufferCopies(void) {
  return JoinPendingCopies();
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaGetTensorBufferCopyStats(
    LiteRtDispatchNvidiaTensorBufferCopyStats* stats) {
  if (stats == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const litert::nvidia::PendingCopies::Stats pending =
      PendingTensorBufferCopies().stats();
  stats->queued_calls = pending.queued_calls;
  stats->queued_copies = pending.queued_copies;
  stats->queued_bytes = pending.queued_bytes;
  stats->joins = pending.joins;
  stats->joins_that_waited = pending.joins_that_waited;
  stats->blocking_fallbacks = pending.blocking_fallbacks;
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDeferBegin(void) {
  return DeferredRunStatus(PendingDeferredRuns().BeginScope());
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDeferEnd(void) {
  RelaxedCaptureScope relaxed_capture(/*always=*/true);
  return DeferredRunStatus(PendingDeferredRuns().EndScope());
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaGetDeferStats(
    LiteRtDispatchNvidiaDeferStats* stats) {
  if (stats == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const litert::nvidia::PendingRuns::Stats pending =
      PendingDeferredRuns().stats();
  stats->scopes = pending.scopes;
  stats->deferred_runs = pending.deferred_runs;
  stats->joins = pending.joins;
  stats->joins_that_found_runs = pending.joins_that_found_runs;
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaStepSamplerSet(int32_t k, float p,
                                                           float temperature) {
  if (k <= 0 || !(p >= 0.0f && p <= 1.0f) || !(temperature >= 0.0f)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto& state = GetStepSamplerState();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.told = true;
  state.k = k;
  state.p = p;
  state.temperature = temperature;
  state.count = 0;
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaStepSamplerPushUniforms(
    const double* uniforms, int32_t count) {
  if (count < 0 || count > 8 || (count > 0 && uniforms == nullptr)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (int32_t i = 0; i < count; ++i) {
    if (!(uniforms[i] >= 0.0 && uniforms[i] < 1.0)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  auto& state = GetStepSamplerState();
  std::lock_guard<std::mutex> lock(state.mutex);
  for (int32_t i = 0; i < count; ++i) state.uniforms[i] = uniforms[i];
  state.count = count;
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaStepFeedSetLocalWindow(
    uint32_t window) {
  StepFeedLocalWindow().store(window);
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaStepFeedSetBudget(
    uint32_t remaining) {
  static std::atomic<int> logged{0};
  if (remaining <= 2 && logged.fetch_add(1) < 4) {
    LITERT_LOG(LITERT_INFO, "NVIDIA dispatch: the step feed's budget is %u",
               remaining);
  }
  StepFeedBudget().store(remaining);
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaRegisterTokenTable(
    const LiteRtDispatchNvidiaTokenTable* table) {
  if (table == nullptr || (table->table == nullptr && table->table_fd < 0) ||
      table->scales == nullptr || table->vocab == 0 || table->dim == 0 ||
      (table->bits != 4 && table->bits != 2) ||
      (table->dim * table->bits) % 8 != 0 ||
      table->table_bytes !=
          static_cast<size_t>(table->vocab) * table->dim * table->bits / 8 ||
      !std::isfinite(table->multiplier) || table->multiplier == 0.0f) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  size_t scales_bytes = 0;
  if (table->scale_block == 0) {
    scales_bytes = static_cast<size_t>(table->vocab) * sizeof(float);
  } else if (table->dim % table->scale_block == 0) {
    scales_bytes = static_cast<size_t>(table->vocab) *
                   (table->dim / table->scale_block) * sizeof(uint16_t);
  }
  if (scales_bytes == 0 || table->scales_bytes != scales_bytes) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (static_runtime_context == nullptr) {
    return kLiteRtStatusErrorUnsupported;
  }
  RegisteredTokenTable registered;
  registered.kind = 0;
  registered.vocab = table->vocab;
  registered.dim = table->dim;
  registered.bits = table->bits;
  registered.scale_block = table->scale_block;
  registered.multiplier = table->multiplier;
  if (!TokenTableWanted(AwaitedTokenTable{0, table->vocab, table->dim, 0})) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch: no decode step of the model this thread "
               "created last wants a token table [%u, %u]",
               table->vocab, table->dim);
    return kLiteRtStatusErrorNotFound;
  }
  // The table's bytes: given, or read from the file into the dispatch's
  // memory, which the registration keeps.
  const void* table_bytes = table->table;
  std::shared_ptr<uint8_t[]> file_bytes;
  if (table_bytes == nullptr) {
    file_bytes.reset(new (std::nothrow) uint8_t[table->table_bytes]);
    if (file_bytes == nullptr) {
      LITERT_LOG(LITERT_WARNING,
                 "NVIDIA dispatch: no host memory to read the token table "
                 "[%u, %u] (%zu bytes)",
                 table->vocab, table->dim, table->table_bytes);
      return kLiteRtStatusErrorMemoryAllocationFailure;
    }
    for (size_t done = 0; done < table->table_bytes;) {
      const ssize_t result = pread(
          table->table_fd, file_bytes.get() + done, table->table_bytes - done,
          static_cast<int64_t>(table->table_offset + done));
      if (result < 0 && errno == EINTR) continue;
      if (result <= 0) {
        LITERT_LOG(LITERT_WARNING,
                   "NVIDIA dispatch: the token table [%u, %u] cannot be read "
                   "(%zu bytes at %llu): %s",
                   table->vocab, table->dim, table->table_bytes,
                   static_cast<unsigned long long>(table->table_offset),
                   result < 0 ? std::strerror(errno) : "end of file");
        return kLiteRtStatusErrorRuntimeFailure;
      }
      done += static_cast<size_t>(result);
    }
    table_bytes = file_bytes.get();
  }
  return TakeTokenTable(registered, {table_bytes}, table->table_bytes,
                        {table->scales}, scales_bytes, std::move(file_bytes));
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaRegisterPerLayerTokenTables(
    const LiteRtDispatchNvidiaPerLayerTokenTables* tables) {
  if (tables == nullptr || tables->tables == nullptr ||
      tables->row_scales == nullptr || tables->vocab == 0 ||
      tables->width == 0 || tables->layers == 0 ||
      (tables->bits != 4 && tables->bits != 2) ||
      (tables->width * tables->bits) % 8 != 0 ||
      tables->table_bytes != static_cast<size_t>(tables->vocab) *
                                 tables->width * tables->bits / 8 ||
      !std::isfinite(tables->multiplier) || tables->multiplier == 0.0f) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::vector<const void*> table_parts(tables->layers);
  std::vector<const void*> scale_parts(tables->layers);
  for (uint32_t i = 0; i < tables->layers; ++i) {
    if (tables->tables[i] == nullptr || tables->row_scales[i] == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    table_parts[i] = tables->tables[i];
    scale_parts[i] = tables->row_scales[i];
  }
  if (static_runtime_context == nullptr) {
    return kLiteRtStatusErrorUnsupported;
  }
  RegisteredTokenTable registered;
  registered.kind = 1;
  registered.vocab = tables->vocab;
  registered.dim = tables->width;
  registered.layers = tables->layers;
  registered.bits = tables->bits;
  registered.scale_block = 0;
  registered.multiplier = tables->multiplier;
  if (!TokenTableWanted(
          AwaitedTokenTable{1, tables->vocab, tables->width, tables->layers})) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA dispatch: no decode step of the model this thread "
               "created last wants %u per-layer tables [%u, %u]",
               tables->layers, tables->vocab, tables->width);
    return kLiteRtStatusErrorNotFound;
  }
  return TakeTokenTable(registered, table_parts, tables->table_bytes,
                        scale_parts,
                        static_cast<size_t>(tables->vocab) * sizeof(float));
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsCreate(
    LiteRtDispatchNvidiaDecodeSlots* slots) {
  if (slots == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *slots = new (std::nothrow) LiteRtDispatchNvidiaDecodeSlotsT;
  return *slots != nullptr ? kLiteRtStatusOk
                           : kLiteRtStatusErrorMemoryAllocationFailure;
}

extern "C" void LiteRtDispatchNvidiaDecodeSlotsDestroy(
    LiteRtDispatchNvidiaDecodeSlots slots) {
  if (slots == nullptr) {
    return;
  }
  if (ArmedDecodeSlot& armed = ThreadArmedDecodeSlot();
      armed.slots == slots->state) {
    armed = ArmedDecodeSlot{};
  }
  {
    RelaxedCaptureScope relaxed_capture;
    DecodeSlotsState& state = *slots->state;
    // After the step in flight, or the decode context's invocation.
    std::lock_guard<std::mutex> lock(state.mutex);
    state.destroyed.store(true);
    state.context = nullptr;
    LogDecodeSlots(state);
    state.engines.clear();
  }
  delete slots;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsBindNext(
    LiteRtDispatchNvidiaDecodeSlots slots, int32_t slot) {
  if (slots == nullptr ||
      !litert::nvidia::DecodeSlotBindings::ValidSlot(slot)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  {
    std::lock_guard<std::mutex> lock(slots->state->mutex);
    slots->state->bindings.Arm(slot);
  }
  ThreadArmedDecodeSlot() = ArmedDecodeSlot{slots->state, slot};
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsBound(
    LiteRtDispatchNvidiaDecodeSlots slots, int32_t slot) {
  if (slots == nullptr ||
      !litert::nvidia::DecodeSlotBindings::ValidSlot(slot)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (ArmedDecodeSlot& armed = ThreadArmedDecodeSlot();
      armed.slots == slots->state && armed.slot == slot) {
    armed = ArmedDecodeSlot{};
  }
  std::lock_guard<std::mutex> lock(slots->state->mutex);
  const litert::nvidia::DecodeSlotStatus outcome =
      slots->state->bindings.Outcome(slot);
  if (!outcome.ok()) {
    LITERT_LOG(LITERT_WARNING, "NVIDIA dispatch decode slots: %s",
               outcome.message.c_str());
  }
  return outcome.status;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsPrepare(
    LiteRtDispatchNvidiaDecodeSlots slots, int32_t max_active) {
  if (slots == nullptr || max_active < 1 ||
      max_active > litert::nvidia::kMaxDecodeSlots) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  DecodeSlotsState& state = *slots->state;
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.context == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch decode slots: no slot is bound yet, so the "
               "decode engine whose batched engines to load is not known");
    return kLiteRtStatusErrorFailedPrecondition;
  }
  state.strict_capture =
      SlotEngine::SlotsCudaGraphMode() == SlotEngine::GraphCaptureMode::kStrict;
  if (max_active < 2) {
    return kLiteRtStatusOk;
  }
  // The variable that has the compiler build the batched engines also has
  // this library ready for contexts invoked from several threads (the
  // prefills' process arena, the tensor buffer calls beside a CUDA graph
  // capture): steps of several slots come from several threads.
  if (DispatchSlots() < max_active) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch decode slots of %s: no batched decode engines "
               "of up to %d slots: LITERT_NVIDIA_DISPATCH_SLOTS is %d in this "
               "process and must be %d or more",
               state.function_name.c_str(), max_active, DispatchSlots(),
               max_active);
    return kLiteRtStatusErrorNotFound;
  }
  if (state.artifact.empty()) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch decode slots of %s: the decode engine has no "
               "AOT artifact, so there are no batched decode engines beside "
               "it",
               state.function_name.c_str());
    return kLiteRtStatusErrorNotFound;
  }
  RelaxedCaptureScope relaxed_capture;
  for (int32_t count = 2; count <= max_active; ++count) {
    if (state.engines.find(count) != state.engines.end()) {
      continue;
    }
    auto opened = SlotEngine::Open(
        litert::nvidia::SlotArtifactPath(state.artifact, count), count,
        /*recover=*/true);
    if (!opened) {
      LITERT_LOG(LITERT_ERROR,
                 "NVIDIA dispatch decode slots of %s: no batched decode "
                 "engine of %d slots (%s); the compiler builds it with "
                 "LITERT_NVIDIA_DISPATCH_SLOTS at %d or more",
                 state.function_name.c_str(), count,
                 opened.Error().Message().c_str(), count);
      return opened.Error().Status();
    }
    state.engines[count] = std::move(*opened);
  }
  return kLiteRtStatusOk;
}

extern "C" LiteRtStatus LiteRtDispatchNvidiaDecodeSlotsStep(
    LiteRtDispatchNvidiaDecodeSlots slots, const int32_t* slot_ids,
    int32_t count) {
  // As an invocation: after the work that nobody has waited for.
  LITERT_RETURN_IF_ERROR(JoinPendingWork());
  if (slots == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  DecodeSlotsState& state = *slots->state;
  std::lock_guard<std::mutex> lock(state.mutex);
  if (const litert::nvidia::DecodeSlotStatus checked =
          state.bindings.CheckStep(slot_ids, count);
      !checked.ok()) {
    LITERT_LOG(LITERT_ERROR, "NVIDIA dispatch decode slots: no step: %s",
               checked.message.c_str());
    return checked.status;
  }
  if (state.context == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch decode slots: no step: the decode engine of "
               "the slots is gone");
    return kLiteRtStatusErrorFailedPrecondition;
  }
  std::array<const litert::nvidia::DecodeSlotBinding*,
             litert::nvidia::kMaxDecodeSlots>
      steps = {};
  for (int32_t i = 0; i < count; ++i) {
    steps[i] = state.bindings.binding(slot_ids[i]);
  }
  auto stepped = state.context->StepDecodeSlots(state, steps.data(), count);
  if (!stepped) {
    LITERT_LOG(LITERT_ERROR,
               "NVIDIA dispatch decode slots: a step of %d slots failed: %s",
               count, stepped.Error().Message().c_str());
    return stepped.Error().Status();
  }
  return kLiteRtStatusOk;
}

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchQueryInterface(
    LiteRtDispatchInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtInterfaceBasic) {
      *out_interface = &NvidiaInterface;
      return kLiteRtStatusOk;
    } else if (interface_id == kLiteRtInterfaceCustomTensorBufferHandlers) {
      *out_interface = &NvidiaTensorBufferHandlers;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}

namespace litert::nvidia {

void SetMoeStreamServerPausedForTest(
    LiteRtDispatchDeviceContextT* device_context, bool paused) {
  if (device_context == nullptr) return;
  if (auto session = device_context->moe_stream_session()) {
    session->PauseServerForTest(paused);
  }
}

std::shared_ptr<MoeStreamSession> GetMoeStreamSessionForTest(
    LiteRtDispatchDeviceContextT* device_context) {
  if (device_context == nullptr) return nullptr;
  return device_context->moe_stream_session();
}

}  // namespace litert::nvidia
