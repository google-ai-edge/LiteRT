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

#include "tensor/models/common/ml_drift_webgpu_buffers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

namespace litert::tensor::models::common::ml_drift_webgpu_internal {
namespace {

// The largest buffer of `usage` the device can create (0 if unknown).
uint64_t MaxBufferSize(const ml_drift::webgpu::Environment& env,
                       wgpu::BufferUsage usage) {
  const ml_drift::GpuInfo& info = env.GetInfo();
  // Storage buffers are bound whole, so they must also fit
  // maxStorageBufferBindingSize (`GetMaxBufferSize()` is the smaller one).
  if ((usage & wgpu::BufferUsage::Storage) != wgpu::BufferUsage::None) {
    return info.GetMaxBufferSize();
  }
  return info.webgpu_info.max_buffer_size;
}

// The size of the buffer to create for `spec`, or an error above the limits.
absl::StatusOr<uint64_t> CheckedBufferSize(
    const ml_drift::webgpu::Environment& env, const BufferSpec& spec) {
  const uint64_t max_size = MaxBufferSize(env, spec.usage);
  if (max_size > 0 && spec.size > max_size) {
    return absl::ResourceExhaustedError(
        absl::StrCat("A WebGPU buffer of ", spec.size,
                     " bytes exceeds the device's max buffer size of ",
                     max_size, " bytes"));
  }
  // `spec.size <= max_size` (well below 2^64), or the device reports the
  // error.
  return std::max<uint64_t>(4, (spec.size + 3) & ~uint64_t{3});
}

// An error if the device reported errors since it reported `errors_before`
// (`oom_before` out of memory ones): `ResourceExhaustedError` when out of
// memory, `InternalError` otherwise.
absl::Status CheckNoNewDeviceErrors(const ml_drift::webgpu::Environment& env,
                                    int errors_before, int oom_before,
                                    absl::string_view what) {
  const int errors = env.GetDeviceUnhandledErrorsTotalCount() - errors_before;
  if (errors <= 0) return absl::OkStatus();
  const int ooms = env.GetDeviceUnhandledErrorsOutOfMemoryCount() - oom_before;
  const std::string message =
      absl::StrCat("WebGPU reported ", errors, " error(s) (", ooms,
                   " out of memory) while creating ", what);
  return ooms > 0 ? absl::ResourceExhaustedError(message)
                  : absl::InternalError(message);
}

}  // namespace

absl::Status ReplaceBuffers(const ml_drift::webgpu::Environment& env,
                            absl::Span<const BufferSpec> specs,
                            absl::Span<wgpu::Buffer* const> targets) {
  if (specs.size() != targets.size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("ReplaceBuffers: ", specs.size(), " specs for ",
                     targets.size(), " targets"));
  }
  std::vector<uint64_t> sizes(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    if (targets[i] == nullptr) {
      return absl::InvalidArgumentError("ReplaceBuffers: null target");
    }
    absl::StatusOr<uint64_t> size = CheckedBufferSize(env, specs[i]);
    if (!size.ok()) return size.status();
    sizes[i] = *size;
  }
  const int errors_before = env.GetDeviceUnhandledErrorsTotalCount();
  const int oom_before = env.GetDeviceUnhandledErrorsOutOfMemoryCount();
  std::vector<wgpu::Buffer> buffers(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    const wgpu::BufferDescriptor desc = {
        .usage = specs[i].usage,
        .size = sizes[i],
    };
    buffers[i] = env.device().CreateBuffer(&desc);
    if (!buffers[i]) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Failed to allocate a WebGPU buffer of ", sizes[i], " bytes"));
    }
  }
  if (absl::Status status =
          CheckNoNewDeviceErrors(env, errors_before, oom_before, "buffers");
      !status.ok()) {
    return status;
  }
  for (size_t i = 0; i < specs.size(); ++i) {
    *targets[i] = std::move(buffers[i]);
  }
  return absl::OkStatus();
}

absl::StatusOr<wgpu::Buffer> CreateCheckedBuffer(
    const ml_drift::webgpu::Environment& env, const BufferSpec& spec) {
  wgpu::Buffer buffer;
  if (absl::Status status = ReplaceBuffers(env, {spec}, {&buffer});
      !status.ok()) {
    return status;
  }
  return buffer;
}

absl::StatusOr<wgpu::BindGroup> MakeBindGroup(
    const ml_drift::webgpu::Environment& env,
    const wgpu::ComputePipeline& pipeline,
    absl::Span<const wgpu::Buffer> buffers) {
  if (!pipeline) {
    return absl::FailedPreconditionError("MakeBindGroup: null pipeline");
  }
  std::vector<wgpu::BindGroupEntry> entries(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i) {
    if (!buffers[i]) {
      return absl::FailedPreconditionError(
          absl::StrCat("MakeBindGroup: buffer ", i, " is null"));
    }
    entries[i].binding = static_cast<uint32_t>(i);
    entries[i].buffer = buffers[i];
    entries[i].offset = 0;
    entries[i].size = buffers[i].GetSize();
  }
  const int errors_before = env.GetDeviceUnhandledErrorsTotalCount();
  const int oom_before = env.GetDeviceUnhandledErrorsOutOfMemoryCount();
  wgpu::BindGroupDescriptor desc;
  desc.layout = pipeline.GetBindGroupLayout(0);
  desc.entryCount = entries.size();
  desc.entries = entries.data();
  wgpu::BindGroup bind_group = env.device().CreateBindGroup(&desc);
  if (!bind_group) {
    return absl::InternalError("Failed to create a WebGPU bind group");
  }
  if (absl::Status status = CheckNoNewDeviceErrors(env, errors_before,
                                                   oom_before, "a bind group");
      !status.ok()) {
    return status;
  }
  return bind_group;
}

}  // namespace litert::tensor::models::common::ml_drift_webgpu_internal
