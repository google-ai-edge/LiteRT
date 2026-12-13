/* Copyright 2025 Google LLC.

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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_WEBGPU_MODEL_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_WEBGPU_MODEL_RUNNER_H_

// ML Drift WebGPU (Dawn) backend for `MlDriftModelRunnerBase` and
// `CompiledMlDriftModelRunner`.
//
// Execution model: `MlDriftWebGpuEnvironment` owns the Dawn device and its
// single queue. Uploads (`wgpu::Queue::WriteBuffer`, which copies the host
// bytes into Dawn staging memory before returning), the command buffers of
// `InferenceContext::AddToQueue` and the copies below execute in submission
// order. `WaitForCompletion()` blocks until the GPU finished all submitted
// work.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#ifdef __EMSCRIPTEN__
#include <webgpu/webgpu.h>
#else
#include "webgpu/webgpu.h"  // from @dawn
#endif  // __EMSCRIPTEN__

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift  // IWYU pragma: export
#include "ml_drift/webgpu/inference_context.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "tensor/buffer.h"
#include "tensor/runners/ml_drift/ml_drift_model_runner_base.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

// File-backed store for the Dawn blob cache (compiled backend shaders /
// pipelines, e.g. DXIL on D3D12), so that later processes skip the WGSL ->
// backend shader compilation. Entries are keyed by two independent 64-bit
// hashes of Dawn's cache key. Thread-safe.
//
// On POSIX, the cache file is opened relative to its validated parent
// directory (see `OpenValidatedParentDir`), must be a regular file owned by
// the current user and not writable by other users, and is replaced through a
// private (0600), randomly named temporary file, so other local users can't
// substitute the compiled pipelines or redirect the writes.
class WebGpuPipelineDiskCache {
 public:
  // The default bound of the bytes of all entries.
  static constexpr uint64_t kDefaultMaxTotalBytes = uint64_t{512} << 20;

  explicit WebGpuPipelineDiskCache(
      std::string path, uint64_t max_total_bytes = kDefaultMaxTotalBytes);

  // Reads the cache file (missing, untrusted or corrupt files leave the cache
  // empty).
  void Load();
  // Writes the cache file (atomically, through a temporary file) if entries
  // were stored since the last `Load()` / `Save()`.
  absl::Status Save();

  // Dawn `DawnLoadCacheDataCallback` semantics: with an empty `value`, returns
  // the stored size (0 when missing); otherwise copies the entry into `value`
  // if it fits and returns its size (0 when missing or too small).
  size_t LoadEntry(absl::Span<const uint8_t> key, absl::Span<uint8_t> value);
  // Ignores entries over 64 MB, and new entries once the cache holds
  // `max_total_bytes` or a million entries.
  void StoreEntry(absl::Span<const uint8_t> key,
                  absl::Span<const uint8_t> value);

  const std::string& path() const { return path_; }
  size_t num_entries() const;
  size_t num_hits() const;
  size_t num_stores() const;

 private:
  struct Key {
    uint64_t a = 0;
    uint64_t b = 0;
    template <typename H>
    friend H AbslHashValue(H h, const Key& k) {
      return H::combine(std::move(h), k.a, k.b);
    }
    friend bool operator==(const Key& x, const Key& y) {
      return x.a == y.a && x.b == y.b;
    }
  };
  static Key HashKey(absl::Span<const uint8_t> key);

  // Parses a cache file of `file_size` bytes, read with `read` (which reads
  // exactly the requested bytes or fails).
  void LoadFrom(absl::FunctionRef<bool(char* data, size_t size)> read,
                uint64_t file_size);
  // Serializes the entries with `write` (false on errors).
  bool WriteTo(absl::FunctionRef<bool(const char* data, size_t size)> write)
      const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  const std::string path_;
  const uint64_t max_total_bytes_;
  mutable absl::Mutex mutex_;
  absl::flat_hash_map<Key, std::string> entries_ ABSL_GUARDED_BY(mutex_);
  // The bytes of all values of `entries_`.
  uint64_t total_bytes_ ABSL_GUARDED_BY(mutex_) = 0;
  bool dirty_ ABSL_GUARDED_BY(mutex_) = false;
  size_t hits_ ABSL_GUARDED_BY(mutex_) = 0;
  size_t stores_ ABSL_GUARDED_BY(mutex_) = 0;
};

// `ml_drift::webgpu::Environment` plus the options and bookkeeping the
// Tensor API runners need: an optional on-disk Dawn pipeline cache, and
// throttling of queued `WriteBuffer` uploads (Dawn keeps their staging copies
// until the GPU consumed them).
namespace ml_drift_webgpu_internal {
// Owns the Dawn pipeline disk cache of `MlDriftWebGpuEnvironment`. A base
// class declared before `ml_drift::webgpu::Environment`, so the cache outlives
// the environment's compute pipelines, which may still be compiling (and
// storing into the cache) while the environment is destroyed.
struct PipelineDiskCacheOwner {
  std::unique_ptr<WebGpuPipelineDiskCache> pipeline_cache_;
};
}  // namespace ml_drift_webgpu_internal

class MlDriftWebGpuEnvironment
    : private ml_drift_webgpu_internal::PipelineDiskCacheOwner,
      public ml_drift::webgpu::Environment {
 public:
  struct Options {
    // File for the Dawn blob (compiled pipeline) cache; empty disables it.
    std::string pipeline_cache_path;
    // Prefers a low-power adapter on multi-GPU machines.
    bool use_low_power = false;
    // Compiles models with BUFFER tensors even where textures are faster
    // (`ml_drift::webgpu::GetFastestStorageType`), e.g. for callers that
    // only handle linear buffers.
    bool force_buffer_storage = false;
    // Threads compiling the compute pipelines (WGSL -> DXIL / SPIR-V) in the
    // background while the model is built and its weights are uploaded
    // (`ml_drift::webgpu::ComputePipelineCache::set_executor`); pipelines are
    // awaited when first encoded. 0 compiles on the calling thread; negative
    // picks a default from the number of CPU cores.
    int compile_threads = -1;
  };

  MlDriftWebGpuEnvironment();
  explicit MlDriftWebGpuEnvironment(wgpu::BackendType preferred_backend_type);
  ~MlDriftWebGpuEnvironment() override;

  MlDriftWebGpuEnvironment(const MlDriftWebGpuEnvironment&) = delete;
  MlDriftWebGpuEnvironment& operator=(const MlDriftWebGpuEnvironment&) =
      delete;

  // Must be called before `Init()`.
  void SetOptions(Options options) { options_ = std::move(options); }
  const Options& options() const { return options_; }

  // Creates the Dawn device (D3D12 on Windows, Metal on Apple, Vulkan
  // elsewhere) with ShaderF16 / subgroups when available. Idempotent.
  absl::Status Init();
  bool initialized() const { return initialized_; }

  // `CompiledMlDriftModelRunner::Profile()` passes this to
  // `InferenceContext::Profile()`.
  const ml_drift::webgpu::Environment& profiling_queue() const { return *this; }

  // Blocks until the GPU completed all submitted work.
  absl::Status WaitForCompletion() const;

  // Accounts `bytes` of queued `WriteBuffer` uploads and waits for the GPU
  // once more than `max_pending_upload_bytes()` are pending, so that Dawn
  // releases their staging memory (bounds the peak host memory of large
  // weight uploads).
  absl::Status NoteQueuedUploadBytes(size_t bytes);
  // `WaitForCompletion()`, then lets Dawn free the staging memory of the
  // completed uploads.
  absl::Status WaitForUploads();
  static size_t max_pending_upload_bytes() { return 64u << 20; }

  // Writes the pipeline cache file if new pipelines were compiled.
  void SavePipelineCache();
  WebGpuPipelineDiskCache* pipeline_cache() const {
    return pipeline_cache_.get();
  }

 private:
  Options options_;
  bool initialized_ = false;
  size_t pending_upload_bytes_ = 0;
};

// `ml_drift::webgpu::InferenceContext` (adds nothing; named so that the
// backend traits mirror the other APIs).
using MlDriftWebGpuInferenceContext = ml_drift::webgpu::InferenceContext;

// Rewrites the C conditional expressions `c ? a : b` of an ML Drift kernel
// into WGSL `select(b, a, c)` calls (both branches are evaluated). ML Drift's
// WGSL translation only understands `x = c ? a : b;` statements and fails on
// nested or embedded conditionals. Statements `x = c ? a : b;` whose branches
// read memory (`[...]` or `.Read*(...)` accessors) are lowered to `if` /
// `else` instead, because `select()` would read out of bounds where `c`
// guards the read (Dawn runs without robustness checks). Returns
// `Unimplemented` for such guarded reads in other expressions.
absl::StatusOr<std::string> RewriteTernariesAsWgslSelect(
    absl::string_view code);

// Renames the local variables of an ML Drift kernel that are WGSL reserved
// words (e.g. `active`) to `lrt_<name>`.
std::string RenameWgslReservedLocals(absl::string_view code);

// True if `tensor` is stored in a linear `wgpu::Buffer` (BUFFER storage).
bool IsWebGpuLinearBufferTensor(const ml_drift::webgpu::SpatialTensor& tensor);

// Writes `size` bytes of `data` into the buffer of `tensor` at its offset
// (`size` and the offset must be multiples of 4).
absl::Status WriteWebGpuTensorBytes(MlDriftWebGpuEnvironment& env,
                                    ml_drift::webgpu::SpatialTensor& tensor,
                                    const void* data, size_t size);

// Returns the `wgpu::Buffer` of `buffer` if it is a LiteRT WebGPU buffer
// (`kWebGpuBuffer`, `kWebGpuBufferFp16` or `kWebGpuBufferPacked`) of at least
// `min_size` bytes.
absl::StatusOr<wgpu::Buffer> GetLitertWebGpuBuffer(Buffer& buffer,
                                                   uint64_t min_size);

// Uploads the constant (weight) bytes of `tensor` like
// `WriteWebGpuTensorBytes`, through explicitly created and destroyed staging
// buffers (up to 16 MB each) for large linear buffers. Dawn's
// `queue.WriteBuffer` keeps the staging memory of large uploads resident
// (about the size of the weights on D3D12), while destroyed staging buffers
// are released once their copy completed.
absl::Status UploadWebGpuConstTensorBytes(
    MlDriftWebGpuEnvironment& env, ml_drift::webgpu::SpatialTensor& tensor,
    const void* data, size_t size);

struct MlDriftWebGpuBackend {
  using Environment = MlDriftWebGpuEnvironment;
  using InferenceContext = MlDriftWebGpuInferenceContext;
  using Tensor = ml_drift::webgpu::SpatialTensor;

  static absl::Status InitEnvironment(Environment* env) { return env->Init(); }

  static ml_drift::GpuInfo GetGpuInfoForBuilder(const Environment& env,
                                                bool env_initialized) {
    return env_initialized && env.initialized() ? env.GetInfo()
                                                : ml_drift::GpuInfo{};
  }

  static ml_drift::TensorStorageType GetStorageTypeForBuilder(
      const Environment& env, bool env_initialized);

  static absl::Status InitInferenceContext(
      InferenceContext* ctx, const ml_drift::CreateGpuModelInfo& create_info,
      ml_drift::GpuModel* model, Environment* env,
      const ml_drift::ExternalTensorsInfo& external_tensors = {});

  static absl::Status SetInputTensorFloat(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
      const ml_drift::TensorFloat32& tensor);

  static absl::Status SetInputTensorInt32(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
      const ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>&
          tensor);

  static absl::Status GetOutputTensorFloat(InferenceContext* ctx,
                                           Environment* env,
                                           ml_drift::ValueId id,
                                           ml_drift::TensorFloat32* tensor);

  static absl::Status GetOutputTensorInt32(InferenceContext* ctx,
                                           Environment* env,
                                           ml_drift::ValueId id,
                                           ml_drift::TensorInt32* tensor);

  static Tensor* GetTensor(InferenceContext* ctx, ml_drift::ValueId id) {
    return ctx->GetTensor(id);
  }

  // Bounds the Dawn staging memory of the constant uploads of one model
  // compilation: `UploadWebGpuConstTensorBytes` copies the host bytes before
  // returning, so the host owners can be released right away, and the batch
  // waits for the GPU every
  // `MlDriftWebGpuEnvironment::max_pending_upload_bytes()`.
  class ConstTensorUploadBatch {
   public:
    explicit ConstTensorUploadBatch(Environment* env) : env_(env) {}
    ConstTensorUploadBatch(const ConstTensorUploadBatch&) = delete;
    ConstTensorUploadBatch& operator=(const ConstTensorUploadBatch&) = delete;

    // The host bytes are copied into staging buffers; nothing to drain for
    // them.
    bool ShouldDrainPendingHostBytes(size_t pending_bytes,
                                     bool all_host_data) const {
      return !all_host_data &&
             pending_bytes >= Environment::max_pending_upload_bytes();
    }
    absl::Status Write(Tensor* tensor, const uint8_t* data, size_t size) {
      return UploadWebGpuConstTensorBytes(*env_, *tensor, data, size);
    }
    // Uploads are ordered before any later submission on the same queue.
    absl::Status Flush() { return absl::OkStatus(); }
    absl::Status Drain() { return env_->WaitForUploads(); }
    absl::Status Finish() { return Drain(); }

   private:
    Environment* env_;
  };

  static absl::Status CreateConstTensor(
      Environment* env, const ml_drift::TensorDescriptor& desc, Tensor* tensor,
      ConstTensorUploadBatch* upload_batch = nullptr);

  // Creates a constant tensor with the layout of `desc` (without data) holding
  // the packed bytes `data`, which are copied (a discrete GPU can't read host
  // memory; `zero_copy` is ignored and `*keep_alive` stays empty).
  static absl::Status CreateConstTensorFromHostData(
      Environment* env, const ml_drift::TensorDescriptor& desc,
      absl::Span<const uint8_t> data, bool zero_copy, Tensor* tensor,
      std::shared_ptr<const void>* keep_alive,
      std::shared_ptr<const void> host_owner = nullptr,
      ConstTensorUploadBatch* upload_batch = nullptr);

  static absl::Status UploadTensorDescriptorData(
      Tensor* tensor, Environment* env, const ml_drift::TensorDescriptor& desc);

  static absl::Status TensorToDescriptor(Tensor* tensor, Environment* env,
                                         ml_drift::TensorDescriptor* desc);

  static absl::Status AddToQueue(InferenceContext* ctx, Environment* env) {
    return ctx->AddToQueue(*env);
  }

  static absl::Status WaitForCompletion(Environment* env) {
    return env->WaitForCompletion();
  }

  // Copies between LiteRT WebGPU buffers and BUFFER tensors.
  static absl::Status CopyBufferToTensor(InferenceContext* ctx,
                                         Environment* env, ml_drift::ValueId id,
                                         Buffer* generic_buffer);
  static absl::Status CopyTensorToBuffer(InferenceContext* ctx,
                                         Environment* env, ml_drift::ValueId id,
                                         Buffer* generic_buffer);
  static absl::StatusOr<std::unique_ptr<Buffer>> CreateInputBuffer(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id);
  static absl::StatusOr<std::shared_ptr<Buffer>> CreateOutputBuffer(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id);
};

template <typename ModelFunctor, typename Inputs, typename Outputs>
using MlDriftWebGpuModelRunner =
    MlDriftModelRunnerBase<MlDriftWebGpuBackend, ModelFunctor, Inputs, Outputs>;

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_WEBGPU_MODEL_RUNNER_H_
