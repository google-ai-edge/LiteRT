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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_CL_MODEL_RUNNER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_CL_MODEL_RUNNER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/cl/environment.h"  // from @ml_drift
#include "ml_drift/cl/inference_context.h"  // from @ml_drift
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "ml_drift/cl/tensor.h"  // from @ml_drift
#include "ml_drift/cl/util.h"  // from @ml_drift
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "tensor/backends/ml_drift/ml_drift_buffer.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/runners/litert/litert_buffer.h"
#include "tensor/runners/ml_drift/ml_drift_model_runner_base.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"
#include <CL/cl.h>

namespace litert::tensor {

struct MlDriftClBackend {
  using Environment = ml_drift::cl::Environment;
  using InferenceContext = ml_drift::cl::InferenceContext;
  using Tensor = ml_drift::cl::Tensor;

  static absl::Status InitEnvironment(Environment* env) {
    ABSL_LOG(INFO) << "Loading OpenCL and creating environment";
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::LoadOpenCL());
    return ml_drift::cl::CreateEnvironment(env);
  }

  static ml_drift::GpuInfo GetGpuInfoForBuilder(Environment& env,
                                                bool env_initialized) {
    if (env_initialized) {
      return env.device().GetInfo();
    }
    return ml_drift::GpuInfo();
  }

  static ml_drift::TensorStorageType GetStorageTypeForBuilder(
      const Environment& env, bool /*env_initialized*/) {
    return ml_drift::cl::GetFastestStorageType(env.device().GetInfo());
  }

  static absl::Status InitInferenceContext(
      InferenceContext* ctx, const ml_drift::CreateGpuModelInfo& create_info,
      ml_drift::GpuModel* model, Environment* env,
      const ml_drift::ExternalTensorsInfo& external_tensors = {}) {
    ml_drift::cl::CreateInferenceInfo cii;
    cii.options = ml_drift::cl::CreateFromModelHints(create_info.hints);
    cii.external_tensors = external_tensors;
    return ctx->InitFromGpuModel(cii, model, env);
  }

  static absl::Status SetInputTensorFloat(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
      const ml_drift::TensorFloat32& tensor) {
    return ctx->SetInputTensor(id, tensor, env->queue());
  }

  static absl::Status SetInputTensorInt32(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id,
      const ml_drift::Tensor<ml_drift::BHWC, ml_drift::DataType::kInt32>&
          tensor) {
    return ctx->SetInputTensor(id, tensor, env->queue());
  }

  static absl::Status GetOutputTensorFloat(InferenceContext* ctx,
                                           Environment* env,
                                           ml_drift::ValueId id,
                                           ml_drift::TensorFloat32* tensor) {
    return ctx->GetOutputTensor(id, env->queue(), tensor);
  }

  static absl::Status GetOutputTensorInt32(InferenceContext* ctx,
                                           Environment* env,
                                           ml_drift::ValueId id,
                                           ml_drift::TensorInt32* tensor) {
    return ctx->GetOutputTensor(id, env->queue(), tensor);
  }

  static Tensor* GetTensor(InferenceContext* ctx, ml_drift::ValueId id) {
    return ctx->GetTensor(id);
  }

  static bool UseStagingUploadForConstTensor(
      Environment* env, const ml_drift::TensorDescriptor& desc,
      size_t data_size) {
    constexpr size_t kMinStagingBytes = 64 * 1024;
    if (data_size < kMinStagingBytes) return false;
    const ml_drift::TensorStorageType storage = desc.GetStorageType();
    if (storage != ml_drift::TensorStorageType::kBuffer &&
        storage != ml_drift::TensorStorageType::kImageBuffer) {
      return false;
    }
    if (env->device().GetInfo().IsMali()) {
      // Mali OpenCL returns incorrect results when uploading via a staging
      // buffer (matches LiteRT's `GpuInferenceContextOpenCl`).
      return false;
    }
    if (const std::optional<bool> forced = BoolFromEnv("LRT_CL_STAGING_UPLOAD");
        forced.has_value()) {
      return *forced;
    }
    if (env->device().GetInfo().IsNvidia()) {
      // On discrete NVIDIA GPUs, device buffers live in VRAM so staging copies
      // do not save host RSS and add per-tensor synchronization overhead.
      return false;
    }
    return true;
  }

  // Batches constant-weight uploads across a single model compilation:
  // - Reuses one bounded `CL_MEM_ALLOC_HOST_PTR` staging buffer on GPUs using
  //   staged uploads (Adreno, ...), coalescing small tensors and chunking large
  //   tensors to avoid per-tensor `clCreateBuffer`/`clFinish` stalls and
  //   multi-hundred-MB staging peaks.
  // - Enqueues non-staging `HostData` uploads with `async=true` (NVIDIA, Mali,
  //   textures, and `< 64 KiB` buffers), keeping host owners alive until
  //   completion (single sync at `Finish()` on discrete NVIDIA VRAM; capped at
  //   `kMaxPinnedHostBytes` on mobile unified memory).
  class ConstTensorUploadBatch {
   public:
    static constexpr size_t kDefaultStagingCapacityBytes = 16 * 1024 * 1024;
    static constexpr size_t kMaxPinnedHostBytes = 32 * 1024 * 1024;
    static constexpr size_t kParallelCopyThresholdBytes = 2 * 1024 * 1024;
    static constexpr size_t kParallelCopyGrainBytes = 1024 * 1024;

    static size_t DefaultStagingCapacityBytes() {
      if (const char* env_mb = std::getenv("LRT_CL_STAGING_CHUNK_MB");
          env_mb != nullptr && env_mb[0] != '\0') {
        int mb = 0;
        if (absl::SimpleAtoi(env_mb, &mb) && mb > 0) {
          return static_cast<size_t>(std::clamp(mb, 1, 64)) * 1024 * 1024;
        }
      }
      return kDefaultStagingCapacityBytes;
    }

    explicit ConstTensorUploadBatch(
        Environment* env,
        size_t staging_capacity_bytes = DefaultStagingCapacityBytes())
        : env_(env),
          staging_capacity_bytes_(
              std::max<size_t>(64 * 1024, staging_capacity_bytes)) {}

    ConstTensorUploadBatch(const ConstTensorUploadBatch&) = delete;
    ConstTensorUploadBatch& operator=(const ConstTensorUploadBatch&) = delete;

    ABSL_ATTRIBUTE_NO_SANITIZE_CFI ~ConstTensorUploadBatch() {
      CleanupBestEffort();
    }

    // Stages `data` for a copy into `dst_mem` that is enqueued by the next
    // `Flush()`, `Drain()` or `Finish()` (or when the staging buffer fills
    // up). `dst_mem` is retained until the copy is enqueued.
    ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status StageBufferCopy(
        cl_mem dst_mem, absl::Span<const uint8_t> data) {
      if (data.empty()) return absl::OkStatus();
      if (dst_mem == nullptr) {
        return absl::InvalidArgumentError(
            "Staged copy destination buffer is null");
      }
      const uint8_t* const src = data.data();
      const size_t data_size = data.size();
      size_t dst_offset = 0;
      while (dst_offset < data_size) {
        if (stage_used_ == staging_capacity_bytes_) {
          LRT_TENSOR_RETURN_IF_ERROR(FlushStaging());
        }
        LRT_TENSOR_RETURN_IF_ERROR(EnsureMapped());
        const size_t avail = staging_capacity_bytes_ - stage_used_;
        const size_t chunk = std::min(avail, data_size - dst_offset);
        uint8_t* dst_ptr = static_cast<uint8_t*>(mapped_ptr_) + stage_used_;
        const uint8_t* src_ptr = src + dst_offset;
        if (chunk >= kParallelCopyThresholdBytes) {
          ParallelFor(
              chunk, kParallelCopyGrainBytes,
              [dst_ptr, src_ptr](size_t begin, size_t end) {
                std::memcpy(dst_ptr + begin, src_ptr + begin, end - begin);
              },
              /*max_threads=*/4);
        } else {
          std::memcpy(dst_ptr, src_ptr, chunk);
        }
        ml_drift::cl::clRetainMemObject(dst_mem);
        pending_copies_.push_back(PendingCopy{
            .dst = dst_mem,
            .src_offset = stage_used_,
            .dst_offset = dst_offset,
            .size = chunk,
        });
        const size_t aligned_end = (stage_used_ + chunk + 63u) & ~size_t{63u};
        stage_used_ = std::min(staging_capacity_bytes_, aligned_end);
        dst_offset += chunk;
      }
      return absl::OkStatus();
    }

    absl::Status WriteAsyncHostData(Tensor* tensor,
                                    absl::Span<const uint8_t> data,
                                    std::shared_ptr<const void> host_owner) {
      if (tensor == nullptr) {
        return absl::InvalidArgumentError(
            "WriteAsyncHostData: null destination tensor");
      }
      const size_t data_size = tensor->GetMemorySizeInBytes();
      if (data.size() < data_size) {
        return absl::InvalidArgumentError(absl::StrCat(
            "WriteAsyncHostData: host buffer too small (", data.size(), " < ",
            data_size, ")"));
      }
      if (data_size == 0) return absl::OkStatus();
      if (data.data() == nullptr) {
        return absl::InvalidArgumentError(
            "WriteAsyncHostData: null host buffer for non-empty tensor");
      }
      if (host_owner == nullptr) {
        return tensor->WriteData(data.data(), env_->queue(), /*async=*/false);
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          tensor->WriteData(data.data(), env_->queue(), /*async=*/true));
      has_pending_gpu_work_ = true;
      if (pinned_hosts_.empty() || pinned_hosts_.back() != host_owner) {
        pinned_hosts_.push_back(std::move(host_owner));
      }
      pinned_bytes_ += data_size;
      if (!env_->device().GetInfo().IsNvidia() &&
          pinned_bytes_ >= kMaxPinnedHostBytes) {
        LRT_TENSOR_RETURN_IF_ERROR(env_->queue()->WaitForCompletion());
        pinned_hosts_.clear();
        pinned_bytes_ = 0;
        has_pending_gpu_work_ = false;
      }
      return absl::OkStatus();
    }

    // Returns true when `pending_bytes` of host-backed weight buffers should be
    // drained and released mid-upload. Discrete NVIDIA GPUs pipeline warm
    // `host_data` uploads asynchronously until `Finish()`, while mobile GPUs
    // and descriptor-backed uploads drain once pending bytes reach at least
    // `max(kMaxPinnedHostBytes, staging_capacity_bytes_)`.
    bool ShouldDrainPendingHostBytes(size_t pending_bytes,
                                     bool all_host_data) const {
      if (all_host_data && env_->device().GetInfo().IsNvidia()) {
        return false;
      }
      return pending_bytes >=
             std::max(kMaxPinnedHostBytes, staging_capacity_bytes_);
    }

    // Flushes any staged copies to the in-order OpenCL command queue without
    // releasing the reusable staging buffer. Used before enqueuing GPU work
    // (e.g. `RunGpuWeightConversions`) that consumes the uploaded buffers.
    ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status Flush() {
      return FlushStaging();
    }

    // Flushes staged copies and waits for all enqueued writes/copies to
    // complete, releasing pinned host owners while keeping `stage_mem_` alive
    // for subsequent upload batches.
    ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status Drain() {
      absl::Status status = FlushStaging();
      if (has_pending_gpu_work_) {
        const absl::Status wait_status = env_->queue()->WaitForCompletion();
        if (!wait_status.ok()) {
          // The enqueued transfers may still read the pinned host buffers, so
          // keep them alive and let `CleanupBestEffort()` retry `clFinish`.
          return status.ok() ? wait_status : status;
        }
        has_pending_gpu_work_ = false;
      }
      pinned_hosts_.clear();
      pinned_bytes_ = 0;
      return status;
    }

    ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status Finish() {
      absl::Status status = Drain();
      if (stage_mem_ != nullptr) {
        ml_drift::cl::clReleaseMemObject(stage_mem_);
        stage_mem_ = nullptr;
      }
      return status;
    }

   private:
    struct PendingCopy {
      cl_mem dst;
      size_t src_offset;
      size_t dst_offset;
      size_t size;
    };

    ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status EnsureMapped() {
      if (stage_mem_ == nullptr) {
        cl_int err = CL_SUCCESS;
        stage_mem_ = ml_drift::cl::clCreateBuffer(
            env_->context().context(), CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR,
            staging_capacity_bytes_, nullptr, &err);
        if (err != CL_SUCCESS || stage_mem_ == nullptr) {
          stage_mem_ = nullptr;
          return absl::ResourceExhaustedError(absl::StrCat(
              "Failed to create staging buffer (", staging_capacity_bytes_,
              " bytes): ", ml_drift::cl::CLErrorCodeToString(err)));
        }
      }
      if (mapped_ptr_ == nullptr) {
        cl_int err = CL_SUCCESS;
        mapped_ptr_ = ml_drift::cl::clEnqueueMapBuffer(
            env_->queue()->queue(), stage_mem_, CL_TRUE, CL_MAP_WRITE, 0,
            staging_capacity_bytes_, 0, nullptr, nullptr, &err);
        if (mapped_ptr_ == nullptr || err != CL_SUCCESS) {
          mapped_ptr_ = nullptr;
          return absl::ResourceExhaustedError(
              absl::StrCat("Failed to map staging buffer: ",
                           ml_drift::cl::CLErrorCodeToString(err)));
        }
        // `CL_TRUE` map on the in-order queue waited for all prior enqueued
        // writes and copies, so previously pinned host buffers are safe to
        // release.
        pinned_hosts_.clear();
        pinned_bytes_ = 0;
      }
      return absl::OkStatus();
    }

    ABSL_ATTRIBUTE_NO_SANITIZE_CFI absl::Status FlushStaging() {
      if (mapped_ptr_ != nullptr) {
        const cl_int err = ml_drift::cl::clEnqueueUnmapMemObject(
            env_->queue()->queue(), stage_mem_, mapped_ptr_, 0, nullptr,
            nullptr);
        mapped_ptr_ = nullptr;
        if (err != CL_SUCCESS) {
          ReleasePendingCopies();
          stage_used_ = 0;
          return absl::UnknownError(
              absl::StrCat("Failed to unmap staging buffer: ",
                           ml_drift::cl::CLErrorCodeToString(err)));
        }
      }
      for (const PendingCopy& copy : pending_copies_) {
        const cl_int err = ml_drift::cl::clEnqueueCopyBuffer(
            env_->queue()->queue(), stage_mem_, copy.dst, copy.src_offset,
            copy.dst_offset, copy.size, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
          ReleasePendingCopies();
          stage_used_ = 0;
          return absl::UnknownError(
              absl::StrCat("Failed to enqueue staged buffer copy: ",
                           ml_drift::cl::CLErrorCodeToString(err)));
        }
        has_pending_gpu_work_ = true;
      }
      if (!pending_copies_.empty()) {
        ml_drift::cl::clFlush(env_->queue()->queue());
      }
      ReleasePendingCopies();
      stage_used_ = 0;
      return absl::OkStatus();
    }

    // Releases the destination buffers retained by `StageBufferCopy()`.
    ABSL_ATTRIBUTE_NO_SANITIZE_CFI void ReleasePendingCopies() {
      for (const PendingCopy& copy : pending_copies_) {
        ml_drift::cl::clReleaseMemObject(copy.dst);
      }
      pending_copies_.clear();
    }

    ABSL_ATTRIBUTE_NO_SANITIZE_CFI void CleanupBestEffort() {
      if (env_ == nullptr) return;
      if (mapped_ptr_ != nullptr && stage_mem_ != nullptr) {
        ml_drift::cl::clEnqueueUnmapMemObject(env_->queue()->queue(),
                                              stage_mem_, mapped_ptr_, 0,
                                              nullptr, nullptr);
        mapped_ptr_ = nullptr;
      }
      if (has_pending_gpu_work_ || !pinned_hosts_.empty()) {
        ml_drift::cl::clFinish(env_->queue()->queue());
        has_pending_gpu_work_ = false;
      }
      ReleasePendingCopies();
      pinned_hosts_.clear();
      pinned_bytes_ = 0;
      if (stage_mem_ != nullptr) {
        ml_drift::cl::clReleaseMemObject(stage_mem_);
        stage_mem_ = nullptr;
      }
    }

    Environment* env_ = nullptr;
    size_t staging_capacity_bytes_ = kDefaultStagingCapacityBytes;
    cl_mem stage_mem_ = nullptr;
    void* mapped_ptr_ = nullptr;
    size_t stage_used_ = 0;
    std::vector<PendingCopy> pending_copies_;
    std::vector<std::shared_ptr<const void>> pinned_hosts_;
    size_t pinned_bytes_ = 0;
    bool has_pending_gpu_work_ = false;
  };

  static absl::Status CreateConstTensor(
      Environment* env, const ml_drift::TensorDescriptor& desc, Tensor* tensor,
      ConstTensorUploadBatch* upload_batch = nullptr) {
    const auto& data = desc.GetData();
    const uint64_t expected_size = desc.GetMemorySizeInBytes();
    if (!data.empty() && data.size() < expected_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Constant tensor data has ", data.size(),
                       " bytes, expected ", expected_size));
    }
    if (!data.empty() &&
        UseStagingUploadForConstTensor(env, desc,
                                       static_cast<size_t>(expected_size))) {
      const size_t data_size = static_cast<size_t>(expected_size);
      ml_drift::TensorDescriptor desc_without_data;
      desc.CopyWithoutData(&desc_without_data);
      LRT_TENSOR_RETURN_IF_ERROR(
          tensor->CreateFromDescriptor(desc_without_data, env->context()));
      if (upload_batch != nullptr) {
        return upload_batch->StageBufferCopy(
            tensor->GetMemoryPtrForWriting(),
            absl::MakeConstSpan(data).first(data_size));
      }
      return WriteConstDataViaStaging(env, data, tensor);
    }
    return tensor->CreateFromDescriptor(desc, env->context());
  }

  // Uploads `data` into a `kBuffer`/`kImageBuffer` `tensor` through a
  // short-lived `CL_MEM_ALLOC_HOST_PTR` staging buffer. Unlike
  // `ml_drift::cl::Tensor::WriteDataViaStaging`, this checks that `data` covers
  // the tensor and, on failure, releases only the staging buffer: the tensor
  // keeps sole ownership of its `cl_mem`, so `Tensor::Release()` cannot release
  // it twice.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  static absl::Status WriteConstDataViaStaging(Environment* env,
                                               absl::Span<const uint8_t> data,
                                               Tensor* tensor) {
    const size_t size = tensor->GetMemorySizeInBytes();
    if (data.size() < size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Constant tensor data has ", data.size(), " bytes, expected ", size));
    }
    cl_mem dst = tensor->GetMemoryPtrForWriting();
    if (dst == nullptr) {
      return absl::InternalError("Constant tensor memory is null");
    }
    if (size == 0) return absl::OkStatus();
    cl_command_queue queue = env->queue()->queue();
    cl_int error = CL_SUCCESS;
    cl_mem staging = ml_drift::cl::clCreateBuffer(
        env->context().context(), CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR,
        size, nullptr, &error);
    if (staging == nullptr || error != CL_SUCCESS) {
      return absl::ResourceExhaustedError(
          absl::StrCat("clCreateBuffer(CL_MEM_ALLOC_HOST_PTR) of ", size,
                       " bytes: ", ml_drift::cl::CLErrorCodeToString(error)));
    }
    // OpenCL defers the release until enqueued commands using it complete.
    const absl::Cleanup release_staging = [staging] {
      ReleaseMemObject(staging);
    };
    void* mapped = ml_drift::cl::clEnqueueMapBuffer(
        queue, staging, CL_TRUE, CL_MAP_WRITE, /*offset=*/0, size,
        /*num_events_in_wait_list=*/0, nullptr, nullptr, &error);
    if (mapped == nullptr || error != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("Failed to map staging buffer: ",
                       ml_drift::cl::CLErrorCodeToString(error)));
    }
    std::memcpy(mapped, data.data(), size);
    error = ml_drift::cl::clEnqueueUnmapMemObject(queue, staging, mapped,
                                                  /*num_events_in_wait_list=*/0,
                                                  nullptr, nullptr);
    if (error != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("Failed to unmap staging buffer: ",
                       ml_drift::cl::CLErrorCodeToString(error)));
    }
    error = ml_drift::cl::clEnqueueCopyBuffer(
        queue, staging, dst, /*src_offset=*/0, /*dst_offset=*/0, size,
        /*num_events_in_wait_list=*/0, nullptr, nullptr);
    if (error != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("Failed to enqueue staging copy: ",
                       ml_drift::cl::CLErrorCodeToString(error)));
    }
    error = ml_drift::cl::clFinish(queue);
    if (error != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("Failed to finish staging copy: ",
                       ml_drift::cl::CLErrorCodeToString(error)));
    }
    return absl::OkStatus();
  }

  // Creates a constant tensor with the layout of `desc` (without data) holding
  // the packed bytes `data`. With `zero_copy`, first tries to create the
  // tensor over `data` itself: a `CL_MEM_USE_HOST_PTR` buffer (and a 2D image
  // over that buffer for 2D texture storage), returned in `*keep_alive`; then
  // `data` and `*keep_alive` must outlive `tensor`. Otherwise (or where that
  // isn't possible, e.g. unaligned `data` or texture rows) copies `data` into
  // a new tensor and leaves `*keep_alive` empty.
  static absl::Status CreateConstTensorFromHostData(
      Environment* env, const ml_drift::TensorDescriptor& desc,
      absl::Span<const uint8_t> data, bool zero_copy, Tensor* tensor,
      std::shared_ptr<const void>* keep_alive,
      std::shared_ptr<const void> host_owner = nullptr,
      ConstTensorUploadBatch* upload_batch = nullptr) {
    keep_alive->reset();
    const uint64_t expected_size = desc.GetMemorySizeInBytes();
    if (data.size() < expected_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Constant tensor data has ", data.size(),
                       " bytes, expected ", expected_size));
    }
    const size_t data_size = static_cast<size_t>(expected_size);
    if (zero_copy) {
      absl::StatusOr<std::shared_ptr<const void>> wrapped =
          WrapHostData(env, desc, data, tensor);
      if (wrapped.ok() && *wrapped != nullptr) {
        *keep_alive = *std::move(wrapped);
        return absl::OkStatus();
      }
      if (!wrapped.ok()) {
        ABSL_LOG_FIRST_N(WARNING, 1)
            << "Copying constant tensors instead of creating them over host "
               "memory: "
            << wrapped.status().message();
      }
    }
    ml_drift::TensorDescriptor desc_without_data;
    desc.CopyWithoutData(&desc_without_data);
    LRT_TENSOR_RETURN_IF_ERROR(
        tensor->CreateFromDescriptor(desc_without_data, env->context()));
    if (UseStagingUploadForConstTensor(env, desc_without_data, data_size)) {
      // On Adreno OpenCL, uploading large `kBuffer`/`kImageBuffer` weights via
      // a short-lived staging buffer (`clEnqueueCopyBuffer`) avoids permanently
      // CPU-mapping the destination `cl_mem` into the process's `RssFile`/
      // `RssShmem`, cutting warm GPU Peak RSS by ~1-2 GB.
      if (upload_batch != nullptr) {
        return upload_batch->StageBufferCopy(
            tensor->GetMemoryPtrForWriting(),
            absl::MakeConstSpan(data).first(data_size));
      }
      return WriteConstDataViaStaging(env, data, tensor);
    }
    if (upload_batch != nullptr && host_owner != nullptr) {
      return upload_batch->WriteAsyncHostData(
          tensor, absl::MakeConstSpan(data).first(data_size),
          std::move(host_owner));
    }
    return tensor->WriteData(data.data(), env->queue(), /*async=*/false);
  }

  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  static void ReleaseMemObject(cl_mem mem) {
    ml_drift::cl::clReleaseMemObject(mem);
  }

  // `CreateConstTensorFromHostData` without copying: the buffer wrapping
  // `data`, or null if `desc` / `data` don't allow it.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  static absl::StatusOr<std::shared_ptr<const void>> WrapHostData(
      Environment* env, const ml_drift::TensorDescriptor& desc,
      absl::Span<const uint8_t> data, Tensor* tensor) {
    const ml_drift::GpuInfo& gpu_info = env->device().GetInfo();
    const ml_drift::TensorStorageType storage = desc.GetStorageType();
    const bool texture = storage == ml_drift::TensorStorageType::kTexture2D;
    if (!texture && storage != ml_drift::TensorStorageType::kBuffer &&
        storage != ml_drift::TensorStorageType::kImageBuffer) {
      return nullptr;
    }
    const size_t base_alignment =
        std::max<size_t>(1, gpu_info.opencl_info.base_addr_align_in_bits / 8);
    if (reinterpret_cast<uintptr_t>(data.data()) % base_alignment != 0) {
      return nullptr;
    }
    const uint64_t pitch_alignment = gpu_info.opencl_info.image_pitch_alignment;
    if (texture && (!gpu_info.opencl_info.IsImage2dFromBufferSupported() ||
                    pitch_alignment == 0 ||
                    desc.GetStorageDims()[0] % pitch_alignment != 0)) {
      return nullptr;
    }
    // A 2D image over a buffer also needs its base address aligned to
    // `image_base_address_alignment` pixels.
    const uint64_t image_base_alignment =
        gpu_info.opencl_info.image_base_address_alignment *
        static_cast<uint64_t>(desc.GetElementSize()) *
        ml_drift::SizeOf(desc.GetDataType());
    if (texture && image_base_alignment > 1 &&
        reinterpret_cast<uintptr_t>(data.data()) % image_base_alignment != 0) {
      return nullptr;
    }
    const size_t size = desc.GetMemorySizeInBytes();
    cl_int error = CL_SUCCESS;
    cl_mem buffer = ml_drift::cl::clCreateBuffer(
        env->context().context(), CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, size,
        const_cast<uint8_t*>(data.data()), &error);
    if (buffer == nullptr || error != CL_SUCCESS) {
      return absl::UnavailableError(
          absl::StrCat("clCreateBuffer(CL_MEM_USE_HOST_PTR) of ", size,
                       " bytes: ", ml_drift::cl::CLErrorCodeToString(error)));
    }
    std::shared_ptr<const void> owner(buffer, &ReleaseMemObject);
    ml_drift::TensorDescriptor desc_without_data;
    desc.CopyWithoutData(&desc_without_data);
    if (texture) {
      LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensorSharedImage2DBuffer(
          env->context(), buffer, desc_without_data,
          static_cast<int>(pitch_alignment), tensor));
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensorShared(
          env->context(), buffer, desc_without_data, tensor));
    }
    return owner;
  }

  static absl::Status UploadTensorDescriptorData(
      Tensor* tensor, Environment* env,
      const ml_drift::TensorDescriptor& desc) {
    return tensor->UploadDescriptorData(desc, env->queue());
  }

  static absl::Status TensorToDescriptor(Tensor* tensor, Environment* env,
                                         ml_drift::TensorDescriptor* desc) {
    return tensor->ToDescriptor(desc, env->queue());
  }

  static absl::Status AddToQueue(InferenceContext* ctx, Environment* env) {
    return ctx->AddToQueue(env->queue());
  }

  static absl::Status WaitForCompletion(Environment* env) {
    return env->queue()->WaitForCompletion();
  }

  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  static absl::Status CopyBufferToTensor(InferenceContext* ctx,
                                         Environment* env, ml_drift::ValueId id,
                                         Buffer* generic_buffer) {
    cl_mem src_mem = nullptr;
    if (auto mld_buffer = generic_buffer->As<MlDriftBuffer>();
        mld_buffer.ok()) {
      src_mem = mld_buffer->GetMemoryForWriting();
    } else if (auto litert_buffer = generic_buffer->As<LitertBuffer>();
               litert_buffer.ok()) {
      auto cl_mem_res = litert_buffer->tensor_buffer().GetOpenClMemory();
      if (!cl_mem_res) {
        return absl::InvalidArgumentError(
            "LitertBuffer does not contain an OpenCL memory handle");
      }
      src_mem = reinterpret_cast<cl_mem>(*cl_mem_res);
    } else {
      return absl::InvalidArgumentError(
          "Unsupported buffer type for MlDriftClBackend::CopyBufferToTensor");
    }
    auto* tensor = ctx->GetTensor(id);
    if (!tensor) {
      return absl::InternalError(
          absl::StrCat("Internal tensor not found for id: ", id));
    }
    auto dst_mem = tensor->GetMemoryPtrForWriting();
    if (!src_mem || !dst_mem) {
      return absl::InternalError("Buffer memory is null");
    }
    if (src_mem == dst_mem) return absl::OkStatus();

    cl_int error_code;
    auto storage_type = tensor->GetStorageType();
    if (storage_type == ml_drift::TensorStorageType::kBuffer ||
        storage_type == ml_drift::TensorStorageType::kImageBuffer) {
      error_code = ml_drift::cl::clEnqueueCopyBuffer(
          env->queue()->queue(), src_mem, dst_mem, 0, 0,
          tensor->GetMemorySizeInBytes(), 0, nullptr, nullptr);
    } else {
      auto region3d = tensor->GetDescriptor().GetFullTensorRegion();
      size_t region[3] = {static_cast<size_t>(region3d.x),
                          static_cast<size_t>(region3d.y),
                          static_cast<size_t>(region3d.z)};
      size_t origin[3] = {0, 0, 0};
      error_code = ml_drift::cl::clEnqueueCopyBufferToImage(
          env->queue()->queue(), src_mem, dst_mem, 0, origin, region, 0,
          nullptr, nullptr);
    }
    if (error_code != CL_SUCCESS) {
      return absl::UnknownError(
          absl::StrCat("Failed to copy buffer to tensor - ",
                       ml_drift::cl::CLErrorCodeToString(error_code)));
    }
    return absl::OkStatus();
  }

  static absl::StatusOr<std::unique_ptr<Buffer>> CreateInputBuffer(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id) {
    auto* tensor = ctx->GetTensor(id);
    if (!tensor) {
      return absl::InternalError("Internal tensor not found");
    }
    size_t size_bytes = tensor->GetMemorySizeInBytes();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto buf, MlDriftBuffer::Create(id, *ctx, *env->queue(), size_bytes));
    return std::unique_ptr<Buffer>(std::move(buf));
  }

  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  static absl::Status CopyTensorToBuffer(InferenceContext* ctx,
                                         Environment* env, ml_drift::ValueId id,
                                         Buffer* generic_buffer) {
    auto* tensor = ctx->GetTensor(id);
    if (!tensor) {
      return absl::InternalError("Internal tensor not found");
    }
    auto src_mem = tensor->GetMemoryPtrForWriting();
    cl_mem dst_mem = nullptr;
    const Tensor* dst_tensor = nullptr;
    MlDriftBuffer* mld_buffer_ptr = nullptr;
    if (auto mld_buffer = generic_buffer->As<MlDriftBuffer>();
        mld_buffer.ok()) {
      mld_buffer_ptr = &(*mld_buffer);
      dst_mem = mld_buffer_ptr->GetMemoryForWriting();
      dst_tensor = mld_buffer_ptr->context()
                       ? mld_buffer_ptr->context()->GetTensor(
                             mld_buffer_ptr->value_id())
                       : nullptr;
    } else if (auto litert_buffer = generic_buffer->As<LitertBuffer>();
               litert_buffer.ok()) {
      auto cl_mem_res = litert_buffer->tensor_buffer().GetOpenClMemory();
      if (!cl_mem_res) {
        return absl::InvalidArgumentError(
            "LitertBuffer does not contain an OpenCL memory handle");
      }
      dst_mem = reinterpret_cast<cl_mem>(*cl_mem_res);
    } else {
      return absl::InvalidArgumentError(
          "Unsupported buffer type for MlDriftClBackend::CopyTensorToBuffer");
    }
    if (src_mem == dst_mem) {
      return absl::OkStatus();
    }

    auto IsImage = [](ml_drift::TensorStorageType type) {
      return type == ml_drift::TensorStorageType::kTexture2D ||
             type == ml_drift::TensorStorageType::kTexture3D ||
             type == ml_drift::TensorStorageType::kTextureArray ||
             type == ml_drift::TensorStorageType::kSingleTexture2D;
    };
    bool src_is_image = IsImage(tensor->GetStorageType());
    bool dst_is_image = false;
    if (dst_tensor) {
      dst_is_image = IsImage(dst_tensor->GetStorageType());
    } else if (dst_mem) {
      cl_mem_object_type mem_type = 0;
      if (ml_drift::cl::clGetMemObjectInfo(
              dst_mem, CL_MEM_TYPE, sizeof(mem_type), &mem_type, nullptr) ==
          CL_SUCCESS) {
        dst_is_image = (mem_type == CL_MEM_OBJECT_IMAGE2D ||
                        mem_type == CL_MEM_OBJECT_IMAGE3D ||
                        mem_type == CL_MEM_OBJECT_IMAGE2D_ARRAY ||
                        mem_type == CL_MEM_OBJECT_IMAGE1D ||
                        mem_type == CL_MEM_OBJECT_IMAGE1D_ARRAY ||
                        mem_type == CL_MEM_OBJECT_IMAGE1D_BUFFER);
      }
    }

    size_t origin[3] = {0, 0, 0};
    auto region3d = tensor->GetDescriptor().GetFullTensorRegion();
    size_t region[3] = {static_cast<size_t>(region3d.x),
                        static_cast<size_t>(region3d.y),
                        static_cast<size_t>(region3d.z)};

    cl_int error_code;
    if (!src_is_image && !dst_is_image) {
      error_code = ml_drift::cl::clEnqueueCopyBuffer(
          env->queue()->queue(), src_mem, dst_mem, 0, 0,
          tensor->GetMemorySizeInBytes(), 0, nullptr, nullptr);
    } else if (src_is_image && !dst_is_image) {
      error_code = ml_drift::cl::clEnqueueCopyImageToBuffer(
          env->queue()->queue(), src_mem, dst_mem, origin, region, 0, 0,
          nullptr, nullptr);
    } else if (!src_is_image && dst_is_image) {
      error_code = ml_drift::cl::clEnqueueCopyBufferToImage(
          env->queue()->queue(), src_mem, dst_mem, 0, origin, region, 0,
          nullptr, nullptr);
    } else {
      error_code = ml_drift::cl::clEnqueueCopyImage(
          env->queue()->queue(), src_mem, dst_mem, origin, origin, region, 0,
          nullptr, nullptr);
    }

    if (error_code != CL_SUCCESS) {
      return absl::UnknownError(
          absl::StrCat("Failed to copy tensor to buffer - ",
                       ml_drift::cl::CLErrorCodeToString(error_code)));
    }
    if (mld_buffer_ptr) {
      mld_buffer_ptr->Invalidate();
    }
    return absl::OkStatus();
  }

  static absl::StatusOr<std::shared_ptr<Buffer>> CreateOutputBuffer(
      InferenceContext* ctx, Environment* env, ml_drift::ValueId id) {
    auto* tensor = ctx->GetTensor(id);
    if (!tensor) {
      return absl::InternalError("Internal tensor not found");
    }
    size_t size_bytes = tensor->GetMemorySizeInBytes();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto buf, MlDriftBuffer::Create(id, *ctx, *env->queue(), size_bytes));
    return std::shared_ptr<Buffer>(std::move(buf));
  }
};

template <typename ModelFunctor, typename Inputs, typename Outputs>
class MlDriftModelRunner
    : public MlDriftModelRunnerBase<MlDriftClBackend, ModelFunctor, Inputs,
                                    Outputs> {
 public:
  using Base =
      MlDriftModelRunnerBase<MlDriftClBackend, ModelFunctor, Inputs, Outputs>;
  using Base::Base;
  using Base::GetOutput;
  using Base::SetInput;

  absl::StatusOr<std::unique_ptr<MlDriftBuffer>> AllocateBuffer(
      size_t size_bytes) {
    return MlDriftBuffer::Create(this->env().context(), *this->env().queue(),
                                 size_bytes);
  }

  absl::Status SetInput(const std::string& name, MlDriftBuffer& buffer);
  absl::Status GetOutput(const std::string& name, MlDriftBuffer& buffer);
  absl::StatusOr<std::unique_ptr<MlDriftBuffer>> GetInputBuffer(
      const std::string& name);

  absl::StatusOr<ml_drift::ProfilingInfo> Profile() {
    LRT_TENSOR_RETURN_IF_ERROR(this->EnsureEnvInitialized());
    ml_drift::ProfilingInfo profiling_info;
    LRT_TENSOR_RETURN_IF_ERROR(this->inference_context().Profile(
        this->env().profiling_queue(), &profiling_info));
    return profiling_info;
  }
};

template <typename ModelFunctor, typename Inputs, typename Outputs>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status MlDriftModelRunner<ModelFunctor, Inputs, Outputs>::SetInput(
    const std::string& name, MlDriftBuffer& buffer) {
  LRT_TENSOR_RETURN_IF_ERROR(this->EnsureEnvInitialized());
  const auto& tensors = this->cached_input_tensors_;
  if (!tensors.contains(name)) {
    return absl::NotFoundError(absl::StrCat("Input tensor not found: ", name));
  }
  const auto raw_tensor_ptr = tensors.at(name)->GetRaw();
  auto it = this->conversion_ctx().graph_tensor_to_handle.find(raw_tensor_ptr);
  if (it == this->conversion_ctx().graph_tensor_to_handle.end()) {
    return absl::NotFoundError(
        absl::StrCat("Input tensor handle not found: ", name));
  }
  const auto& th = it->second;
  auto* tensor = this->inference_context().GetTensor(th.id);
  if (!tensor) {
    return absl::InternalError(
        absl::StrCat("Internal tensor not found for id: ", th.id));
  }
  auto src_mem = buffer.GetMemoryForWriting();
  auto dst_mem = tensor->GetMemoryPtrForWriting();
  if (!src_mem) {
    return absl::InternalError("Source buffer memory is null");
  }
  if (!dst_mem) {
    return absl::InternalError(
        absl::StrCat("Destination tensor memory is null for id: ", th.id));
  }
  if (src_mem == dst_mem) {
    return absl::OkStatus();
  }

  cl_int error_code;
  auto storage_type = tensor->GetStorageType();
  if (storage_type == ml_drift::TensorStorageType::kBuffer ||
      storage_type == ml_drift::TensorStorageType::kImageBuffer) {
    error_code = ml_drift::cl::clEnqueueCopyBuffer(
        this->env().queue()->queue(), src_mem, dst_mem, 0, 0,
        tensor->GetMemorySizeInBytes(), 0, nullptr, nullptr);
  } else {
    auto region3d = tensor->GetDescriptor().GetFullTensorRegion();
    size_t region[3] = {static_cast<size_t>(region3d.x),
                        static_cast<size_t>(region3d.y),
                        static_cast<size_t>(region3d.z)};
    size_t origin[3] = {0, 0, 0};
    error_code = ml_drift::cl::clEnqueueCopyBufferToImage(
        this->env().queue()->queue(), src_mem, dst_mem, 0, origin, region, 0,
        nullptr, nullptr);
  }
  if (error_code != CL_SUCCESS) {
    return absl::UnknownError(
        absl::StrCat("Failed to copy buffer to tensor - ",
                     ml_drift::cl::CLErrorCodeToString(error_code)));
  }
  return absl::OkStatus();
}

template <typename ModelFunctor, typename Inputs, typename Outputs>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status MlDriftModelRunner<ModelFunctor, Inputs, Outputs>::GetOutput(
    const std::string& name, MlDriftBuffer& buffer) {
  LRT_TENSOR_RETURN_IF_ERROR(this->EnsureEnvInitialized());
  if (!this->name_to_tensor_map().contains(name)) {
    return absl::NotFoundError(absl::StrCat("Output tensor not found: ", name));
  }
  const auto& tensor_obj = this->name_to_tensor_map().at(name);
  if (!this->conversion_ctx().graph_tensor_to_handle.contains(tensor_obj)) {
    return absl::NotFoundError(absl::StrCat(
        "Output tensor ", name, " was not found in the ML Drift model map."));
  }
  const auto& tensor_handle =
      this->conversion_ctx().graph_tensor_to_handle.at(tensor_obj);
  auto* tensor = this->inference_context().GetTensor(tensor_handle.id);
  if (!tensor) {
    return absl::InternalError("Internal tensor not found");
  }
  auto src_mem = tensor->GetMemoryPtrForWriting();
  auto dst_mem = buffer.GetMemoryForWriting();
  auto* dst_tensor = buffer.context()
                         ? buffer.context()->GetTensor(buffer.value_id())
                         : nullptr;
  if (src_mem == dst_mem) {
    return absl::OkStatus();
  }

  auto IsImage = [](ml_drift::TensorStorageType type) {
    return type == ml_drift::TensorStorageType::kTexture2D ||
           type == ml_drift::TensorStorageType::kTexture3D ||
           type == ml_drift::TensorStorageType::kTextureArray ||
           type == ml_drift::TensorStorageType::kSingleTexture2D;
  };
  auto dst_storage_type = dst_tensor ? dst_tensor->GetStorageType()
                                     : ml_drift::TensorStorageType::kBuffer;
  bool src_is_image = IsImage(tensor->GetStorageType());
  bool dst_is_image = IsImage(dst_storage_type);

  size_t origin[3] = {0, 0, 0};
  auto region3d = tensor->GetDescriptor().GetFullTensorRegion();
  size_t region[3] = {static_cast<size_t>(region3d.x),
                      static_cast<size_t>(region3d.y),
                      static_cast<size_t>(region3d.z)};

  cl_int error_code;
  if (!src_is_image && !dst_is_image) {
    error_code = ml_drift::cl::clEnqueueCopyBuffer(
        this->env().queue()->queue(), src_mem, dst_mem, 0, 0,
        tensor->GetMemorySizeInBytes(), 0, nullptr, nullptr);
  } else if (src_is_image && !dst_is_image) {
    error_code = ml_drift::cl::clEnqueueCopyImageToBuffer(
        this->env().queue()->queue(), src_mem, dst_mem, origin, region, 0, 0,
        nullptr, nullptr);
  } else if (!src_is_image && dst_is_image) {
    error_code = ml_drift::cl::clEnqueueCopyBufferToImage(
        this->env().queue()->queue(), src_mem, dst_mem, 0, origin, region, 0,
        nullptr, nullptr);
  } else {
    error_code = ml_drift::cl::clEnqueueCopyImage(
        this->env().queue()->queue(), src_mem, dst_mem, origin, origin, region,
        0, nullptr, nullptr);
  }

  if (error_code != CL_SUCCESS) {
    return absl::UnknownError(
        absl::StrCat("Failed to copy tensor to buffer - ",
                     ml_drift::cl::CLErrorCodeToString(error_code)));
  }
  buffer.Invalidate();
  return absl::OkStatus();
}

template <typename ModelFunctor, typename Inputs, typename Outputs>
absl::StatusOr<std::unique_ptr<MlDriftBuffer>>
MlDriftModelRunner<ModelFunctor, Inputs, Outputs>::GetInputBuffer(
    const std::string& name) {
  LRT_TENSOR_RETURN_IF_ERROR(this->EnsureEnvInitialized());
  const auto& tensors = this->cached_input_tensors_;
  if (!tensors.contains(name)) {
    return absl::NotFoundError(absl::StrCat("Input tensor not found: ", name));
  }
  const auto raw_tensor_ptr = tensors.at(name)->GetRaw();
  auto it = this->conversion_ctx().graph_tensor_to_handle.find(raw_tensor_ptr);
  if (it == this->conversion_ctx().graph_tensor_to_handle.end()) {
    return absl::NotFoundError(
        absl::StrCat("Input tensor handle not found: ", name));
  }
  const auto& th = it->second;
  auto* tensor = this->inference_context().GetTensor(th.id);
  if (!tensor) {
    return absl::InternalError(
        absl::StrCat("Internal tensor not found for id: ", th.id));
  }
  return MlDriftBuffer::Create(th.id, this->inference_context(),
                               *this->env().queue(),
                               tensor->GetMemorySizeInBytes());
}

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_RUNNERS_ML_DRIFT_CL_MODEL_RUNNER_H_
