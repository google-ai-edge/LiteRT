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

#include "tensor/models/common/ml_drift_runtime_backend.h"

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#if defined(_WIN32)
#include <atomic>
#endif
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "ml_drift/cl/buffer.h"  // from @ml_drift
#include "ml_drift/cl/cl_command_queue.h"  // from @ml_drift
#include "ml_drift/cl/cl_event.h"  // from @ml_drift
#include "ml_drift/cl/cl_kernel.h"  // from @ml_drift
#include "ml_drift/cl/compiled_program_cache_generated.h"  // from @ml_drift
#include "ml_drift/cl/environment.h"  // from @ml_drift
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "ml_drift/cl/tensor.h"  // from @ml_drift
#include "ml_drift/cl/util.h"  // from @ml_drift
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/gpu_logits.h"
#include "tensor/models/common/ml_drift_persistent_weight_cache.h"
#include "tensor/models/common/ml_drift_profile.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/runners/ml_drift/cache_file_util.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_cl_model_runner.h"
#include "tensor/runners/ml_drift/persistent_weight_cache.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor::models::common {

using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;

namespace {

#if defined(_WIN32)
// Dynamically resolves Windows 10/11 power-throttling and CPU-set APIs so the
// code compiles cleanly against older `_WIN32_WINNT` headers while preventing
// Windows 11 hybrid schedulers from demoting OpenCL enqueue threads to EcoQoS
// or E-cores (which roughly doubles per-dispatch CPU overhead on NVIDIA).
class WindowsPerfCoreRuntime {
 public:
  struct PowerThrottlingState {
    ULONG version;
    ULONG control_mask;
    ULONG state_mask;
  };
  static constexpr ULONG kPowerThrottlingVersion = 1;
  static constexpr ULONG kPowerThrottlingExecutionSpeed = 0x1;

  using SetProcessInfoFn = BOOL(WINAPI*)(HANDLE, PROCESS_INFORMATION_CLASS,
                                         LPVOID, DWORD);
  using SetThreadInfoFn = BOOL(WINAPI*)(HANDLE, THREAD_INFORMATION_CLASS,
                                        LPVOID, DWORD);
  using GetSystemCpuSetsFn = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG,
                                           PULONG, HANDLE, ULONG);
  using GetThreadCpuSetsFn = BOOL(WINAPI*)(HANDLE, PULONG, ULONG, PULONG);
  using SetThreadCpuSetsFn = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);

  static const WindowsPerfCoreRuntime& Get() {
    static const auto* instance = new WindowsPerfCoreRuntime();
    return *instance;
  }

  void DisableThreadEcoQos() const {
    if (set_thread_info_ == nullptr) return;
    PowerThrottlingState state{kPowerThrottlingVersion,
                               kPowerThrottlingExecutionSpeed, 0};
    (void)set_thread_info_(GetCurrentThread(), ThreadPowerThrottling, &state,
                           sizeof(state));
  }

  bool HasHybridPCores() const {
    return !p_core_ids_.empty() && set_thread_cpu_sets_ != nullptr;
  }

  const std::vector<ULONG>& p_core_ids() const { return p_core_ids_; }
  GetThreadCpuSetsFn get_thread_cpu_sets() const {
    return get_thread_cpu_sets_;
  }
  SetThreadCpuSetsFn set_thread_cpu_sets() const {
    return set_thread_cpu_sets_;
  }

 private:
  WindowsPerfCoreRuntime() {
    HMODULE kernel32 = GetModuleHandleA("kernel32.dll");
    if (kernel32 == nullptr) return;
    set_process_info_ = reinterpret_cast<SetProcessInfoFn>(
        GetProcAddress(kernel32, "SetProcessInformation"));
    set_thread_info_ = reinterpret_cast<SetThreadInfoFn>(
        GetProcAddress(kernel32, "SetThreadInformation"));
    get_sys_cpu_sets_ = reinterpret_cast<GetSystemCpuSetsFn>(
        GetProcAddress(kernel32, "GetSystemCpuSetInformation"));
    get_thread_cpu_sets_ = reinterpret_cast<GetThreadCpuSetsFn>(
        GetProcAddress(kernel32, "GetThreadSelectedCpuSets"));
    set_thread_cpu_sets_ = reinterpret_cast<SetThreadCpuSetsFn>(
        GetProcAddress(kernel32, "SetThreadSelectedCpuSets"));

    if (set_process_info_ != nullptr) {
      PowerThrottlingState state{kPowerThrottlingVersion,
                                 kPowerThrottlingExecutionSpeed, 0};
      (void)set_process_info_(GetCurrentProcess(), ProcessPowerThrottling,
                              &state, sizeof(state));
    }
    if (get_sys_cpu_sets_ == nullptr) return;
    ULONG needed_bytes = 0;
    (void)get_sys_cpu_sets_(nullptr, 0, &needed_bytes, GetCurrentProcess(), 0);
    if (needed_bytes == 0) return;
    std::vector<uint8_t> buffer(needed_bytes);
    if (!get_sys_cpu_sets_(
            reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()),
            needed_bytes, &needed_bytes, GetCurrentProcess(), 0)) {
      return;
    }
    BYTE min_eff = 255;
    BYTE max_eff = 0;
    for (ULONG off = 0; off + sizeof(DWORD) * 2 <= needed_bytes;) {
      const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(
          buffer.data() + off);
      if (info->Size == 0 || off + info->Size > needed_bytes) break;
      if (info->Type == CpuSetInformation) {
        min_eff = std::min(min_eff, info->CpuSet.EfficiencyClass);
        max_eff = std::max(max_eff, info->CpuSet.EfficiencyClass);
      }
      off += info->Size;
    }
    if (min_eff >= max_eff) return;
    for (ULONG off = 0; off + sizeof(DWORD) * 2 <= needed_bytes;) {
      const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(
          buffer.data() + off);
      if (info->Size == 0 || off + info->Size > needed_bytes) break;
      if (info->Type == CpuSetInformation &&
          info->CpuSet.EfficiencyClass == max_eff) {
        p_core_ids_.push_back(info->CpuSet.Id);
      }
      off += info->Size;
    }
  }

  SetProcessInfoFn set_process_info_ = nullptr;
  SetThreadInfoFn set_thread_info_ = nullptr;
  GetSystemCpuSetsFn get_sys_cpu_sets_ = nullptr;
  GetThreadCpuSetsFn get_thread_cpu_sets_ = nullptr;
  SetThreadCpuSetsFn set_thread_cpu_sets_ = nullptr;
  std::vector<ULONG> p_core_ids_;
};

class ScopedWindowsPerfCoreHint {
 public:
  explicit ScopedWindowsPerfCoreHint(bool enabled) {
    if (!enabled) return;
    const WindowsPerfCoreRuntime& rt = WindowsPerfCoreRuntime::Get();
    rt.DisableThreadEcoQos();
    if (!rt.HasHybridPCores()) return;
    if (rt.get_thread_cpu_sets() != nullptr) {
      ULONG required = 0;
      (void)rt.get_thread_cpu_sets()(GetCurrentThread(), nullptr, 0, &required);
      if (required > 0) {
        prev_ids_.resize(required);
        if (!rt.get_thread_cpu_sets()(GetCurrentThread(), prev_ids_.data(),
                                      required, &required)) {
          prev_ids_.clear();
        }
      }
    }
    const std::vector<ULONG>& ids = rt.p_core_ids();
    if (rt.set_thread_cpu_sets()(GetCurrentThread(), ids.data(),
                                 static_cast<ULONG>(ids.size()))) {
      applied_ = true;
    }
  }

  ~ScopedWindowsPerfCoreHint() {
    if (!applied_) return;
    const WindowsPerfCoreRuntime& rt = WindowsPerfCoreRuntime::Get();
    if (rt.set_thread_cpu_sets() != nullptr) {
      (void)rt.set_thread_cpu_sets()(
          GetCurrentThread(), prev_ids_.empty() ? nullptr : prev_ids_.data(),
          static_cast<ULONG>(prev_ids_.size()));
    }
  }

  ScopedWindowsPerfCoreHint(const ScopedWindowsPerfCoreHint&) = delete;
  ScopedWindowsPerfCoreHint& operator=(const ScopedWindowsPerfCoreHint&) =
      delete;

 private:
  std::vector<ULONG> prev_ids_;
  bool applied_ = false;
};
#else
class ScopedWindowsPerfCoreHint {
 public:
  explicit ScopedWindowsPerfCoreHint(bool /*enabled*/) {}
  ScopedWindowsPerfCoreHint(const ScopedWindowsPerfCoreHint&) = delete;
  ScopedWindowsPerfCoreHint& operator=(const ScopedWindowsPerfCoreHint&) =
      delete;
};
#endif  // defined(_WIN32)

// Writes the single-token keys / values `src` ([1, H, 1, C]) into slot `slot`
// of a KV cache ([1, H, capacity, C]) as one compute dispatch instead of an
// image / buffer-rect transfer (one thread per (head, slice) row).
constexpr char kClKvCopySource[] = R"(
__constant sampler_t lrt_smp =
    CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
__kernel void lrt_kv_copy_img(__read_only image2d_t src,
                              __write_only image2d_t dst, int slot,
                              int rows) {
  int y = get_global_id(0);
  if (y >= rows) return;
  write_imagef(dst, (int2)(slot, y), read_imagef(src, lrt_smp, (int2)(0, y)));
}
__kernel void lrt_kv_copy_buf8(__global const uint2* src, __global uint2* dst,
                               int src_w, int dst_w, int slot, int rows) {
  int y = get_global_id(0);
  if (y >= rows) return;
  dst[y * dst_w + slot] = src[y * src_w];
}
__kernel void lrt_kv_copy_buf16(__global const uint4* src, __global uint4* dst,
                                int src_w, int dst_w, int slot, int rows) {
  int y = get_global_id(0);
  if (y >= rows) return;
  dst[y * dst_w + slot] = src[y * src_w];
}
__kernel void lrt_kv_copy_buf4(__global const uint* src, __global uint* dst,
                               int src_w, int dst_w, int slot, int rows) {
  int y = get_global_id(0);
  if (y >= rows) return;
  dst[y * dst_w + slot] = src[y * src_w];
}
__kernel void lrt_kv_copy_img_int(__read_only image2d_t src,
                                  __write_only image2d_t dst, int slot,
                                  int rows) {
  int y = get_global_id(0);
  if (y >= rows) return;
  write_imagei(dst, (int2)(slot, y), read_imagei(src, lrt_smp, (int2)(0, y)));
}
)";

bool IsImageStorage(ml_drift::TensorStorageType type) {
  return type == ml_drift::TensorStorageType::kTexture2D ||
         type == ml_drift::TensorStorageType::kTexture3D ||
         type == ml_drift::TensorStorageType::kTextureArray ||
         type == ml_drift::TensorStorageType::kSingleTexture2D;
}

// Whether `tensor` is a `storage_type` tensor with the default physical
// layouts and batch and depth 1, so `TensorDescriptor::GetPhysicalCoordsWHS`
// stores its pixel `(x, y, s)` at column `x` of 2D image row
// `y * slices + s` (`kTexture2D`, `kXisWBDC4YisHC`) or of buffer row
// `s * height + y` (`kBuffer` / `kImageBuffer`, `kDCHWBC4`).
bool HasDefaultLayout(const ml_drift::cl::Tensor& tensor,
                      ml_drift::TensorStorageType storage_type) {
  const ml_drift::TensorDescriptor desc = tensor.GetDescriptor();
  const ml_drift::Layout layout = desc.GetLayout();
  if (layout != ml_drift::Layout::kHWC && layout != ml_drift::Layout::kBHWC &&
      layout != ml_drift::Layout::kHWDC && layout != ml_drift::Layout::kBHWDC) {
    return false;
  }
  return desc == ml_drift::TensorDescriptor(desc.GetDataType(), storage_type,
                                            layout) &&
         tensor.Batch() == 1 && tensor.Depth() == 1;
}

// Copies the columns `[image_x, image_x + width)` of every `(y, s)` row of the
// `kTexture2D` `image` to (`image_to_buffer`) or from the columns
// `[buffer_x, buffer_x + width)` of the same `(y, s)` row of the `kBuffer` /
// `kImageBuffer` `buffer` (see `HasDefaultLayout`). A buffer is e.g. a KV cache
// demoted from a 2D image because it is wider than the max image width.
ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status CopyImageBufferColumns(ml_drift::cl::Environment& env,
                                    const ml_drift::cl::Tensor& image,
                                    const ml_drift::cl::Tensor& buffer,
                                    bool image_to_buffer, int image_x,
                                    int buffer_x, int width) {
  const ml_drift::TensorStorageType buffer_type = buffer.GetStorageType();
  if (!HasDefaultLayout(image, ml_drift::TensorStorageType::kTexture2D) ||
      (buffer_type != ml_drift::TensorStorageType::kBuffer &&
       buffer_type != ml_drift::TensorStorageType::kImageBuffer) ||
      !HasDefaultLayout(buffer, buffer_type) ||
      image.GetDataType() != buffer.GetDataType() ||
      image.Height() != buffer.Height() || image.Slices() != buffer.Slices()) {
    return absl::UnimplementedError(
        "Image <-> buffer copy: unsupported storage types, layouts or shapes");
  }
  const int height = image.Height();
  const int slices = image.Slices();
  const int image_width = image.Width();
  const int buffer_width = buffer.Width();
  if (height <= 0 || slices <= 0 || image_width <= 0 || buffer_width <= 0 ||
      image_x < 0 || buffer_x < 0 || width <= 0 ||
      static_cast<int64_t>(image_x) + width > image_width ||
      static_cast<int64_t>(buffer_x) + width > buffer_width) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CopyImageBufferColumns: invalid dimensions or bounds (image_x=",
        image_x, ", buffer_x=", buffer_x, ", width=", width,
        ", image_width=", image_width, ", buffer_width=", buffer_width,
        ", height=", height, ", slices=", slices, ")"));
  }
  const size_t pixel_bytes = ml_drift::SizeOf(buffer.GetDataType()) *
                             buffer.GetDescriptor().GetElementSize();
  if (pixel_bytes == 0) {
    return absl::InvalidArgumentError(
        "CopyImageBufferColumns: invalid pixel byte size");
  }
  const int64_t total_rows = static_cast<int64_t>(height) * slices;
  const uint64_t row_bytes = static_cast<uint64_t>(buffer_width) * pixel_bytes;
  if (static_cast<uint64_t>(total_rows) >
      std::numeric_limits<size_t>::max() / row_bytes) {
    return absl::InvalidArgumentError(
        "CopyImageBufferColumns: copy size exceeds size_t");
  }
  cl_command_queue queue = env.queue()->queue();
  // The image row `y * slices + s` is the buffer row `s * height + y` when
  // `height == 1` or `slices == 1`, so whole dense rows copy at once.
  const bool dense =
      (height == 1 || slices == 1) && buffer_x == 0 && width == buffer_width;
  const int64_t num_copies = dense ? 1 : total_rows;
  for (int64_t r = 0; r < num_copies; ++r) {
    const int64_t y = r / slices;
    const int64_t s = r % slices;
    const size_t image_origin[3] = {static_cast<size_t>(image_x),
                                    static_cast<size_t>(r), 0};
    const size_t region[3] = {
        static_cast<size_t>(width),
        dense ? static_cast<size_t>(total_rows) : size_t{1}, 1};
    const size_t buffer_offset =
        ((static_cast<size_t>(s) * static_cast<size_t>(height) +
          static_cast<size_t>(y)) *
             static_cast<size_t>(buffer_width) +
         static_cast<size_t>(buffer_x)) *
        pixel_bytes;
    const cl_int err =
        image_to_buffer
            ? ml_drift::cl::clEnqueueCopyImageToBuffer(
                  queue, image.GetMemoryPtr(), buffer.GetMemoryPtrForWriting(),
                  image_origin, region, buffer_offset, 0, nullptr, nullptr)
            : ml_drift::cl::clEnqueueCopyBufferToImage(
                  queue, buffer.GetMemoryPtrForWriting(), image.GetMemoryPtr(),
                  buffer_offset, image_origin, region, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("Image <-> buffer copy failed: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
  }
  return absl::OkStatus();
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status ZeroGpuTensor(ml_drift::cl::Environment& env,
                           ml_drift::cl::Tensor& tensor) {
  cl_command_queue queue = env.queue()->queue();
  if (IsImageStorage(tensor.GetStorageType())) {
    const float fill_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t origin[3] = {0, 0, 0};
    const ml_drift::int3 region3d =
        tensor.GetDescriptor().GetFullTensorRegion();
    const size_t region[3] = {static_cast<size_t>(region3d.x),
                              static_cast<size_t>(region3d.y),
                              static_cast<size_t>(region3d.z)};
    if (ml_drift::cl::clEnqueueFillImage != nullptr) {
      const cl_int err = ml_drift::cl::clEnqueueFillImage(
          queue, tensor.GetMemoryPtr(), fill_color, origin, region, 0, nullptr,
          nullptr);
      if (err == CL_SUCCESS) return absl::OkStatus();
    }
  } else if (ml_drift::cl::clEnqueueFillBuffer != nullptr) {
    const float zero = 0.0f;
    const cl_int err = ml_drift::cl::clEnqueueFillBuffer(
        queue, tensor.GetMemoryPtrForWriting(), &zero, sizeof(zero), 0,
        tensor.GetMemorySizeInBytes(), 0, nullptr, nullptr);
    if (err == CL_SUCCESS) return absl::OkStatus();
  }
  std::vector<uint8_t> zeros(tensor.GetMemorySizeInBytes(), 0);
  return tensor.WriteData(zeros.data(), env.queue(), /*async=*/false);
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status CopyGpuTensorFull(ml_drift::cl::Environment& env,
                               const ml_drift::cl::Tensor& src,
                               ml_drift::cl::Tensor& dst) {
  cl_mem src_mem = src.GetMemoryPtrForWriting();
  cl_mem dst_mem = dst.GetMemoryPtrForWriting();
  if (src_mem == nullptr || dst_mem == nullptr) {
    return absl::InvalidArgumentError("CopyGpuTensorFull: null tensor memory");
  }
  if (src_mem == dst_mem) return absl::OkStatus();

  const ml_drift::BHWDC src_shape = src.GetDescriptor().GetBHWDCShape();
  const ml_drift::BHWDC dst_shape = dst.GetDescriptor().GetBHWDCShape();
  if (src_shape != dst_shape || src.GetDataType() != dst.GetDataType() ||
      src.GetMemorySizeInBytes() != dst.GetMemorySizeInBytes() ||
      src.GetDescriptor().IsCC4Layout() != dst.GetDescriptor().IsCC4Layout() ||
      src_shape.b <= 0 || src_shape.h <= 0 || src_shape.w <= 0 ||
      src_shape.d <= 0 || src_shape.c <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CopyGpuTensorFull: mismatched or invalid tensors (", src_shape.b, ", ",
        src_shape.h, ", ", src_shape.w, ", ", src_shape.d, ", ", src_shape.c,
        ") vs (", dst_shape.b, ", ", dst_shape.h, ", ", dst_shape.w, ", ",
        dst_shape.d, ", ", dst_shape.c, ")"));
  }

  cl_command_queue queue = env.queue()->queue();
  const bool src_is_image = IsImageStorage(src.GetStorageType());
  const bool dst_is_image = IsImageStorage(dst.GetStorageType());
  // A dense 2D image <-> buffer copy would transpose the `(y, s)` rows (see
  // `CopyImageBufferColumns`).
  const ml_drift::cl::Tensor& image = src_is_image ? src : dst;
  if (src_is_image != dst_is_image &&
      image.GetStorageType() == ml_drift::TensorStorageType::kTexture2D) {
    return src_is_image ? CopyImageBufferColumns(
                              env, src, dst, /*image_to_buffer=*/true,
                              /*image_x=*/0, /*buffer_x=*/0, src.Width())
                        : CopyImageBufferColumns(env, dst, src,
                                                 /*image_to_buffer=*/false,
                                                 /*image_x=*/0, /*buffer_x=*/0,
                                                 src.Width());
  }
  if (!src_is_image && !dst_is_image) {
    if (src.GetMemorySizeInBytes() > std::numeric_limits<size_t>::max()) {
      return absl::InvalidArgumentError(
          "CopyGpuTensorFull: buffer size exceeds size_t");
    }
    const cl_int err = ml_drift::cl::clEnqueueCopyBuffer(
        queue, src_mem, dst_mem, 0, 0,
        static_cast<size_t>(src.GetMemorySizeInBytes()), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("CopyGpuTensorFull failed: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
    return absl::OkStatus();
  }
  const size_t origin[3] = {0, 0, 0};
  const ml_drift::int3 region3d = image.GetDescriptor().GetFullTensorRegion();
  if (region3d.x <= 0 || region3d.y <= 0 || region3d.z <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("CopyGpuTensorFull: invalid tensor region (", region3d.x,
                     ", ", region3d.y, ", ", region3d.z, ")"));
  }
  const size_t region[3] = {static_cast<size_t>(region3d.x),
                            static_cast<size_t>(region3d.y),
                            static_cast<size_t>(region3d.z)};

  cl_int err = CL_SUCCESS;
  if (src_is_image && dst_is_image) {
    if (src.GetStorageType() != dst.GetStorageType() ||
        src.GetDescriptor().GetFullTensorRegion() !=
            dst.GetDescriptor().GetFullTensorRegion()) {
      return absl::InvalidArgumentError(
          "CopyGpuTensorFull: mismatched image storage type or region");
    }
    err = ml_drift::cl::clEnqueueCopyImage(queue, src.GetMemoryPtr(),
                                           dst.GetMemoryPtr(), origin, origin,
                                           region, 0, nullptr, nullptr);
  } else if (src_is_image && !dst_is_image) {
    err = ml_drift::cl::clEnqueueCopyImageToBuffer(queue, src.GetMemoryPtr(),
                                                   dst_mem, origin, region, 0,
                                                   0, nullptr, nullptr);
  } else {
    err = ml_drift::cl::clEnqueueCopyBufferToImage(
        queue, src_mem, dst.GetMemoryPtr(), 0, origin, region, 0, nullptr,
        nullptr);
  }
  if (err != CL_SUCCESS) {
    return absl::InternalError(absl::StrCat(
        "CopyGpuTensorFull failed: ", ml_drift::cl::CLErrorCodeToString(err)));
  }
  return absl::OkStatus();
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status CopyKvRangeToGpuCache(ml_drift::cl::Environment& env,
                                   const ml_drift::cl::Tensor& src,
                                   ml_drift::cl::Tensor& dst_cache,
                                   int src_start_pos, int dst_start_pos,
                                   int copy_len) {
  const int src_width = src.Width();
  const int dst_width = dst_cache.Width();
  if (src_start_pos < 0 || dst_start_pos < 0 || copy_len <= 0 ||
      src_width <= 0 || dst_width <= 0 ||
      int64_t{src_start_pos} + copy_len > src_width ||
      int64_t{dst_start_pos} + copy_len > dst_width) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CopyKvRangeToGpuCache: src [", src_start_pos, ", ",
        int64_t{src_start_pos} + copy_len, ") / dst [", dst_start_pos, ", ",
        int64_t{dst_start_pos} + copy_len, ") out of range for widths (",
        src_width, ", ", dst_width, ")"));
  }
  if (src.Height() != dst_cache.Height() ||
      src.Slices() != dst_cache.Slices() ||
      src.GetDataType() != dst_cache.GetDataType() || dst_cache.Height() <= 0 ||
      dst_cache.Slices() <= 0) {
    return absl::InvalidArgumentError(
        "CopyKvRangeToGpuCache: mismatched or invalid height, slices, or "
        "data type");
  }
  const int64_t rows_64 = int64_t{dst_cache.Height()} * dst_cache.Slices();
  const size_t pixel_bytes = ml_drift::SizeOf(dst_cache.GetDataType()) *
                             dst_cache.GetDescriptor().GetElementSize();
  const int max_width = std::max(src_width, dst_width);
  if (rows_64 <= 0 ||
      static_cast<uint64_t>(rows_64) > std::numeric_limits<size_t>::max() ||
      pixel_bytes == 0 ||
      static_cast<uint64_t>(max_width) >
          std::numeric_limits<size_t>::max() / pixel_bytes) {
    return absl::InvalidArgumentError(
        "CopyKvRangeToGpuCache: copy geometry exceeds size_t");
  }
  const size_t rows = static_cast<size_t>(rows_64);
  cl_command_queue queue = env.queue()->queue();
  const bool src_is_image = IsImageStorage(src.GetStorageType());
  const bool dst_is_image = IsImageStorage(dst_cache.GetStorageType());

  if (src_is_image != dst_is_image) {
    return src_is_image
               ? CopyImageBufferColumns(env, src, dst_cache,
                                        /*image_to_buffer=*/true, src_start_pos,
                                        dst_start_pos, copy_len)
               : CopyImageBufferColumns(env, dst_cache, src,
                                        /*image_to_buffer=*/false,
                                        dst_start_pos, src_start_pos, copy_len);
  }

  cl_int err = CL_SUCCESS;
  if (src_is_image) {
    // Only 2D images store the `(y, s)` rows as the `rows` image rows.
    if (!HasDefaultLayout(src, ml_drift::TensorStorageType::kTexture2D) ||
        !HasDefaultLayout(dst_cache, ml_drift::TensorStorageType::kTexture2D)) {
      return absl::UnimplementedError(
          "CopyKvRangeToGpuCache: image copies support only 2D images");
    }
    const size_t src_origin[3] = {static_cast<size_t>(src_start_pos), 0, 0};
    const size_t dst_origin[3] = {static_cast<size_t>(dst_start_pos), 0, 0};
    const size_t region[3] = {static_cast<size_t>(copy_len), rows, 1};
    err = ml_drift::cl::clEnqueueCopyImage(
        queue, src.GetMemoryPtr(), dst_cache.GetMemoryPtr(), src_origin,
        dst_origin, region, 0, nullptr, nullptr);
  } else {
    if (!HasDefaultLayout(src, src.GetStorageType()) ||
        !HasDefaultLayout(dst_cache, dst_cache.GetStorageType())) {
      return absl::UnimplementedError(
          "CopyKvRangeToGpuCache: buffer copies require default layout");
    }
    cl_mem src_mem = src.GetMemoryPtrForWriting();
    cl_mem dst_mem = dst_cache.GetMemoryPtrForWriting();
    if (src_mem == nullptr || dst_mem == nullptr) {
      return absl::InvalidArgumentError(
          "CopyKvRangeToGpuCache: null buffer handle");
    }
    const size_t src_origin[3] = {
        static_cast<size_t>(src_start_pos) * pixel_bytes, 0, 0};
    const size_t dst_origin[3] = {
        static_cast<size_t>(dst_start_pos) * pixel_bytes, 0, 0};
    const size_t region[3] = {static_cast<size_t>(copy_len) * pixel_bytes, rows,
                              1};
    const size_t src_row_pitch = static_cast<size_t>(src_width) * pixel_bytes;
    const size_t dst_row_pitch = static_cast<size_t>(dst_width) * pixel_bytes;
    err = ml_drift::cl::clEnqueueCopyBufferRect(
        queue, src_mem, dst_mem, src_origin, dst_origin, region, src_row_pitch,
        /*src_slice_pitch=*/0, dst_row_pitch,
        /*dst_slice_pitch=*/0, 0, nullptr, nullptr);
  }
  if (err != CL_SUCCESS) {
    return absl::InternalError(
        absl::StrCat("CopyKvRangeToGpuCache failed: ",
                     ml_drift::cl::CLErrorCodeToString(err)));
  }
  return absl::OkStatus();
}

absl::Status CopyKvSliceToGpuCache(ml_drift::cl::Environment& env,
                                   const LayerStateSpec& spec,
                                   const ml_drift::cl::Tensor& src,
                                   ml_drift::cl::Tensor& dst_cache,
                                   int start_pos, int seq_len) {
  const int cap_l = dst_cache.Width();
  if (cap_l <= 0 || seq_len <= 0) return absl::OkStatus();
  if (spec.sliding_window <= 0) {
    return CopyKvRangeToGpuCache(env, src, dst_cache, /*src_start_pos=*/0,
                                 /*dst_start_pos=*/start_pos, seq_len);
  }
  const int keep = std::min(seq_len, cap_l);
  const int src_offset = seq_len - keep;
  const int dst_slot = spec.RingBufferSlot(start_pos + src_offset, cap_l);
  const int first_len = std::min(keep, cap_l - dst_slot);
  LRT_TENSOR_RETURN_IF_ERROR(CopyKvRangeToGpuCache(
      env, src, dst_cache, src_offset, dst_slot, first_len));
  if (first_len < keep) {
    LRT_TENSOR_RETURN_IF_ERROR(
        CopyKvRangeToGpuCache(env, src, dst_cache, src_offset + first_len,
                              /*dst_start_pos=*/0, keep - first_len));
  }
  return absl::OkStatus();
}

inline ml_drift::half FloatToHalfClamped(float v) {
  return ml_drift::half(std::clamp(v, -ml_drift::kMaxHalf, ml_drift::kMaxHalf));
}

absl::Status ReadGpuTensorRaw(ml_drift::cl::Environment& env,
                              const ml_drift::cl::Tensor& tensor, void* dst) {
  if (IsImageStorage(tensor.GetStorageType())) {
    return env.queue()->EnqueueReadImage(
        tensor.GetMemoryPtr(), tensor.GetDescriptor().GetFullTensorRegion(),
        dst, /*async=*/false);
  }
  return env.queue()->EnqueueReadBuffer(tensor.GetMemoryPtrForWriting(),
                                        tensor.GetMemorySizeInBytes(), dst,
                                        /*async=*/false);
}

template <typename TileFn>
void ForEachSliceTile(int full_slices, int W, size_t total_elems,
                      const TileFn& tile_fn) {
  constexpr int kTileS = 32;
  constexpr int kTileW = 32;
  const size_t num_s_tiles =
      static_cast<size_t>((int64_t{full_slices} + kTileS - 1) / kTileS);
  auto run_tiles = [&](size_t t_begin, size_t t_end) {
    for (size_t t = t_begin; t < t_end; ++t) {
      const int s0 = static_cast<int>(t) * kTileS;
      const int s_end = s0 + std::min(kTileS, full_slices - s0);
      for (int w0 = 0; w0 < W;) {
        const int w_end = w0 + std::min(kTileW, W - w0);
        tile_fn(s0, s_end, w0, w_end);
        w0 = w_end;
      }
    }
  };
  if (total_elems >= 65536 && num_s_tiles >= 4) {
    ParallelFor(num_s_tiles, /*min_grain=*/2, run_tiles, /*max_threads=*/8);
  } else {
    run_tiles(0, num_s_tiles);
  }
}

// Writes `src` into `tensor` on `queue`, converted and laid out through the
// scratch vectors. An asynchronous write (`async`) may read `src` or the
// scratch vectors until it completes.
absl::Status UploadFloatInput(ml_drift::cl::CLCommandQueue* queue,
                              ml_drift::cl::Tensor& tensor,
                              absl::Span<const float> src,
                              std::vector<float>* f32_scratch,
                              std::vector<ml_drift::half>* f16_scratch,
                              bool async = true) {
  if (queue == nullptr) {
    return absl::InvalidArgumentError("UploadFloatInput: queue is null");
  }
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  if (shape.b < 0 || shape.h < 0 || shape.w < 0 || shape.d < 0 || shape.c < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UploadFloatInput: invalid tensor shape (", shape.b, ", ", shape.h,
        ", ", shape.w, ", ", shape.d, ", ", shape.c, ")"));
  }
  uint64_t expected_elems = 1;
  for (const int dim : {shape.b, shape.h, shape.w, shape.d, shape.c}) {
    const uint64_t d = static_cast<uint64_t>(dim);
    if (d != 0 && expected_elems > std::numeric_limits<uint64_t>::max() / d) {
      return absl::InvalidArgumentError(
          "UploadFloatInput: tensor element count overflow");
    }
    expected_elems *= d;
  }
  if (static_cast<uint64_t>(src.size()) != expected_elems) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UploadFloatInput: got ", src.size(), " values for a [", shape.b, ", ",
        shape.h, ", ", shape.w, ", ", shape.d, ", ", shape.c, "] tensor"));
  }
  if (shape.b == 1 && shape.h == 1 && shape.d == 1 &&
      tensor.GetStorageType() !=
          ml_drift::TensorStorageType::kSingleTexture2D &&
      !tensor.GetDescriptor().IsCC4Layout()) {
    const int W = shape.w;
    const int C = shape.c;
    const int slices = ml_drift::DivideRoundUp(C, 4);
    const uint64_t total_elems_u64 =
        static_cast<uint64_t>(slices) * static_cast<uint64_t>(W) * 4;
    if (total_elems_u64 > std::numeric_limits<size_t>::max()) {
      return absl::InvalidArgumentError(
          "UploadFloatInput: packed element count exceeds size_t");
    }
    const size_t total_elems = static_cast<size_t>(total_elems_u64);
    if (tensor.GetDataType() == ml_drift::DataType::kFloat32) {
      if (W == 1 && C % 4 == 0) {
        return tensor.WriteData(src.data(), queue, async);
      }
      if (f32_scratch == nullptr) {
        return absl::InvalidArgumentError(
            "UploadFloatInput: f32_scratch is null");
      }
      f32_scratch->resize(total_elems);
      float* dst_ptr = f32_scratch->data();
      if (W == 1) {
        absl::c_copy(src, f32_scratch->begin());
        for (size_t c = static_cast<size_t>(C); c < total_elems; ++c) {
          dst_ptr[c] = 0.0f;
        }
      } else {
        const int full_slices = C / 4;
        ForEachSliceTile(
            full_slices, W, total_elems,
            [&](int s0, int s_end, int w0, int w_end) {
              for (int s = s0; s < s_end; ++s) {
                float* out_slice = dst_ptr + static_cast<size_t>(s) * W * 4;
                const size_t src_c_offset = static_cast<size_t>(s) * 4;
                for (int w = w0; w < w_end; ++w) {
                  std::memcpy(
                      out_slice + static_cast<size_t>(w) * 4,
                      src.data() + static_cast<size_t>(w) * C + src_c_offset,
                      4 * sizeof(float));
                }
              }
            });
        if (C % 4 != 0) {
          float* out_slice = dst_ptr + static_cast<size_t>(full_slices) * W * 4;
          const size_t rem_base = static_cast<size_t>(full_slices) * 4;
          for (int w = 0; w < W; ++w) {
            const float* row = src.data() + static_cast<size_t>(w) * C;
            float* out4 = out_slice + static_cast<size_t>(w) * 4;
            for (int rem = 0; rem < C % 4; ++rem) {
              out4[rem] = row[rem_base + rem];
            }
            for (int rem = C % 4; rem < 4; ++rem) {
              out4[rem] = 0.0f;
            }
          }
        }
      }
      return tensor.WriteData(f32_scratch->data(), queue, async);
    }
    if (tensor.GetDataType() == ml_drift::DataType::kFloat16) {
      if (f16_scratch == nullptr) {
        return absl::InvalidArgumentError(
            "UploadFloatInput: f16_scratch is null");
      }
      f16_scratch->resize(total_elems);
      ml_drift::half* dst_ptr = f16_scratch->data();
      if (W == 1) {
        int c = 0;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
    (defined(__aarch64__) || (defined(__ARM_FP) && (__ARM_FP & 2)))
        const float32x4_t v_min = vdupq_n_f32(-65504.0f);
        const float32x4_t v_max = vdupq_n_f32(65504.0f);
        for (; c <= C - 4; c += 4) {
          const float32x4_t v =
              vmaxq_f32(vminq_f32(vld1q_f32(src.data() + c), v_max), v_min);
          vst1_u16(reinterpret_cast<uint16_t*>(dst_ptr + c),
                   vreinterpret_u16_f16(vcvt_f16_f32(v)));
        }
#endif
        for (; c < C; ++c) {
          dst_ptr[c] = FloatToHalfClamped(src[c]);
        }
        for (size_t rem = static_cast<size_t>(C); rem < total_elems; ++rem) {
          dst_ptr[rem] = ml_drift::half(0.0f);
        }
      } else {
        const int full_slices = C / 4;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
    (defined(__aarch64__) || (defined(__ARM_FP) && (__ARM_FP & 2)))
        const float32x4_t v_min = vdupq_n_f32(-65504.0f);
        const float32x4_t v_max = vdupq_n_f32(65504.0f);
#endif
        ForEachSliceTile(
            full_slices, W, total_elems,
            [&](int s0, int s_end, int w0, int w_end) {
              for (int s = s0; s < s_end; ++s) {
                ml_drift::half* out_slice =
                    dst_ptr + static_cast<size_t>(s) * W * 4;
                const size_t src_c_offset = static_cast<size_t>(s) * 4;
                for (int w = w0; w < w_end; ++w) {
                  ml_drift::half* out4 = out_slice + static_cast<size_t>(w) * 4;
                  const float* in4 =
                      src.data() + static_cast<size_t>(w) * C + src_c_offset;
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
    (defined(__aarch64__) || (defined(__ARM_FP) && (__ARM_FP & 2)))
                  const float32x4_t v =
                      vmaxq_f32(vminq_f32(vld1q_f32(in4), v_max), v_min);
                  vst1_u16(reinterpret_cast<uint16_t*>(out4),
                           vreinterpret_u16_f16(vcvt_f16_f32(v)));
#else
                  out4[0] = FloatToHalfClamped(in4[0]);
                  out4[1] = FloatToHalfClamped(in4[1]);
                  out4[2] = FloatToHalfClamped(in4[2]);
                  out4[3] = FloatToHalfClamped(in4[3]);
#endif
                }
              }
            });
        if (C % 4 != 0) {
          ml_drift::half* out_slice =
              dst_ptr + static_cast<size_t>(full_slices) * W * 4;
          const size_t rem_base = static_cast<size_t>(full_slices) * 4;
          for (int w = 0; w < W; ++w) {
            const float* row = src.data() + static_cast<size_t>(w) * C;
            ml_drift::half* out4 = out_slice + static_cast<size_t>(w) * 4;
            for (int rem = 0; rem < C % 4; ++rem) {
              out4[rem] = FloatToHalfClamped(row[rem_base + rem]);
            }
            for (int rem = C % 4; rem < 4; ++rem) {
              out4[rem] = ml_drift::half(0.0f);
            }
          }
        }
      }
      return tensor.WriteData(f16_scratch->data(), queue, async);
    }
  }
  ml_drift::TensorDescriptor desc = tensor.GetDescriptor();
  desc.UploadData(src.data());
  return tensor.UploadDescriptorData(desc, queue);
}

absl::Status DownloadFloatOutput(ml_drift::cl::Environment& env,
                                 const ml_drift::cl::Tensor& tensor,
                                 bool last_token_logits_only,
                                 bool sample_argmax_only,
                                 ForwardOutputs* outputs,
                                 std::vector<float>* f32_scratch,
                                 std::vector<ml_drift::half>* f16_scratch) {
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  if (shape.b == 1 && shape.h == 1 && shape.d == 1 &&
      tensor.GetStorageType() !=
          ml_drift::TensorStorageType::kSingleTexture2D) {
    // [W, C] logits in ML Drift's 4-channel slices.
    const int W = shape.w;
    const int C = shape.c;
    const size_t total_elems =
        static_cast<size_t>(ml_drift::DivideRoundUp(C, 4)) * W * 4;
    if (tensor.GetDataType() == ml_drift::DataType::kFloat32) {
      if (W == 1 && C % 4 == 0 && !sample_argmax_only) {
        outputs->logits.resize(static_cast<size_t>(C));
        return ReadGpuTensorRaw(env, tensor, outputs->logits.data());
      }
      f32_scratch->resize(total_elems);
      LRT_TENSOR_RETURN_IF_ERROR(
          ReadGpuTensorRaw(env, tensor, f32_scratch->data()));
      SelectGpuLogits(f32_scratch->data(), GpuLogitsLayout::kChannelSlices, W,
                      C, last_token_logits_only, sample_argmax_only, outputs);
      return absl::OkStatus();
    }
    if (tensor.GetDataType() == ml_drift::DataType::kFloat16) {
      f16_scratch->resize(total_elems);
      LRT_TENSOR_RETURN_IF_ERROR(
          ReadGpuTensorRaw(env, tensor, f16_scratch->data()));
      SelectGpuLogits(f16_scratch->data(), GpuLogitsLayout::kChannelSlices, W,
                      C, last_token_logits_only, sample_argmax_only, outputs);
      return absl::OkStatus();
    }
  }
  // Any other layout: download through a descriptor, as row-major BHWC.
  ml_drift::TensorDescriptor desc;
  LRT_TENSOR_RETURN_IF_ERROR(tensor.ToDescriptor(&desc, env.queue()));
  ml_drift::TensorFloat32 t;
  desc.DownloadData(&t);
  const int channels = t.shape.c;
  const int rows = t.shape.b * t.shape.h * t.shape.w;
  if (rows <= 0 || channels <= 0) {
    return absl::InternalError("Downloaded an empty logits tensor.");
  }
  if (!last_token_logits_only && !sample_argmax_only) {
    outputs->logits = std::move(t.data);
    return absl::OkStatus();
  }
  SelectGpuLogits(t.data.data(), GpuLogitsLayout::kRowMajor, rows, channels,
                  last_token_logits_only, sample_argmax_only, outputs);
  return absl::OkStatus();
}

using ml_drift_cache_internal::GetWeightCacheLoadMode;
using ml_drift_cache_internal::ProcessMemorySummary;
using ml_drift_cache_internal::WeightCacheLoadMode;

// Largest OpenCL program cache file that `ReadProgramCacheFile` loads.
constexpr int64_t kMaxProgramCacheBytes = int64_t{1} << 30;

// Reads the OpenCL program cache at `path`, rejecting non-regular files and
// files over `kMaxProgramCacheBytes`. On POSIX (`__linux__` and `__APPLE__`),
// also validates the parent directory and rejects symlinks, FIFOs (without
// blocking), and group/world-writable or foreign-owned files.
absl::StatusOr<std::vector<uint8_t>> ReadProgramCacheFile(
    const std::string& path) {
  if (absl::StrContains(path, '\0')) {
    return absl::InvalidArgumentError("Cache file path contains NUL byte");
  }
#if defined(__linux__) || defined(__APPLE__)
  LRT_TENSOR_ASSIGN_OR_RETURN(const ValidatedParentDir dir,
                              OpenValidatedParentDir(path));
  const absl::Cleanup close_dir = [dir_fd = dir.fd] { close(dir_fd); };
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int fd,
      OpenValidatedCacheFileForRead(dir.fd, dir.file_name, path));
  const absl::Cleanup close_fd = [fd] { close(fd); };
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    return absl::FailedPreconditionError(
        absl::StrCat(path, " is not a regular file"));
  }
  if (st.st_size < 0 || st.st_size > kMaxProgramCacheBytes) {
    return absl::FailedPreconditionError(
        absl::StrCat(path, " has invalid size (", st.st_size, " bytes)"));
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(st.st_size));
  size_t size = 0;
  while (size < bytes.size()) {
    const ssize_t n = read(fd, bytes.data() + size, bytes.size() - size);
    if (n < 0) {
      if (errno == EINTR) continue;
      return absl::UnavailableError(
          absl::StrCat("Can't read ", path, ": ", std::strerror(errno)));
    }
    if (n == 0) break;
    size += static_cast<size_t>(n);
  }
  bytes.resize(size);
  return bytes;
#elif defined(_WIN32)
  const HANDLE handle =
      CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                  /*lpSecurityAttributes=*/nullptr, OPEN_EXISTING,
                  FILE_FLAG_OPEN_REPARSE_POINT, /*hTemplateFile=*/nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    const DWORD err = GetLastError();
    if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
      return absl::NotFoundError(path);
    }
    return absl::UnavailableError(
        absl::StrCat("Can't open ", path, ": error ", err));
  }
  absl::Cleanup close_handle = [handle] { CloseHandle(handle); };
  if (GetFileType(handle) != FILE_TYPE_DISK) {
    return absl::FailedPreconditionError(
        absl::StrCat(path, " is not a regular file"));
  }
  BY_HANDLE_FILE_INFORMATION file_info;
  if (!GetFileInformationByHandle(handle, &file_info) ||
      (file_info.dwFileAttributes &
       (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) != 0) {
    return absl::FailedPreconditionError(
        absl::StrCat(path, " is not a regular file"));
  }
  LARGE_INTEGER file_size;
  if (!GetFileSizeEx(handle, &file_size) || file_size.QuadPart < 0 ||
      file_size.QuadPart > kMaxProgramCacheBytes) {
    return absl::FailedPreconditionError(
        absl::StrCat(path, " has invalid size"));
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(file_size.QuadPart));
  size_t size = 0;
  while (size < bytes.size()) {
    const DWORD chunk = static_cast<DWORD>(std::min<size_t>(
        bytes.size() - size, std::numeric_limits<DWORD>::max()));
    DWORD n = 0;
    if (!ReadFile(handle, bytes.data() + size, chunk, &n, nullptr)) {
      return absl::UnavailableError(
          absl::StrCat("Can't read ", path, ": error ", GetLastError()));
    }
    if (n == 0) break;
    size += static_cast<size_t>(n);
  }
  bytes.resize(size);
  return bytes;
#else
  (void)path;
  return absl::UnimplementedError(
      "Program cache reads are not supported on this platform");
#endif
}

// Checks that `bytes` is a `CompiledCache` FlatBuffer with all of the optional
// fields that `ml_drift::cl::ProgramCache::AddSerializedCache` dereferences
// without null checks (`driver_version`, `programs`, and each `binary`).
absl::Status ValidateProgramCache(absl::Span<const uint8_t> bytes) {
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  if (!ml_drift::cl::data::VerifyCompiledCacheBuffer(verifier)) {
    return absl::InvalidArgumentError("Corrupted program cache");
  }
  const ml_drift::cl::data::CompiledCache* cache =
      ml_drift::cl::data::GetCompiledCache(bytes.data());
  if (cache->driver_version() == nullptr || cache->programs() == nullptr) {
    return absl::InvalidArgumentError(
        "Program cache lacks a driver version or programs");
  }
  for (const ml_drift::cl::data::Program* program : *cache->programs()) {
    if (program == nullptr || program->binary() == nullptr) {
      return absl::InvalidArgumentError("Program cache entry lacks a binary");
    }
  }
  return absl::OkStatus();
}

// Replaces `path` with `data` atomically by writing a new exclusively created
// temporary file next to it and renaming it into place. On POSIX (`__linux__`
// and `__APPLE__`), also validates the parent directory and any pre-existing
// target and operates relative to the validated parent directory descriptor.
absl::Status WriteProgramCacheFile(const std::string& path,
                                   absl::Span<const uint8_t> data) {
  if (absl::StrContains(path, '\0')) {
    return absl::InvalidArgumentError("Cache file path contains NUL byte");
  }
#if defined(__linux__) || defined(__APPLE__)
  LRT_TENSOR_ASSIGN_OR_RETURN(const ValidatedParentDir dir,
                              OpenValidatedParentDir(path));
  const absl::Cleanup close_dir = [dir_fd = dir.fd] { close(dir_fd); };
  struct stat existing_st;
  if (fstatat(dir.fd, dir.file_name.c_str(), &existing_st,
              AT_SYMLINK_NOFOLLOW) == 0) {
    if (!S_ISREG(existing_st.st_mode)) {
      return absl::PermissionDeniedError(
          absl::StrCat("Cache file ", path, " is not a regular file"));
    }
    if (existing_st.st_uid != geteuid()) {
      return absl::PermissionDeniedError(absl::StrCat(
          "Cache file ", path, " is not owned by the current user"));
    }
    if ((existing_st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
      return absl::PermissionDeniedError(
          absl::StrCat("Cache file ", path, " is writable by other users"));
    }
  } else if (errno != ENOENT) {
    const int err = errno;
    if (err == EACCES || err == EPERM) {
      return absl::PermissionDeniedError(
          absl::StrCat("Can't stat ", path, ": ", std::strerror(err)));
    }
    return absl::UnavailableError(
        absl::StrCat("Can't stat ", path, ": ", std::strerror(err)));
  }
  const std::string tmp_name =
      absl::StrCat(dir.file_name, ".tmp.", RandomTempSuffix());
  const int fd =
      openat(dir.fd, tmp_name.c_str(),
             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) {
    const int open_err = errno;
    const std::string msg =
        absl::StrCat("Can't create a temporary file for ", path, ": ",
                     std::strerror(open_err));
    if (open_err == EACCES || open_err == EPERM) {
      return absl::PermissionDeniedError(msg);
    }
    return absl::UnavailableError(msg);
  }
  bool ok = true;
  int err = 0;
  size_t written = 0;
  while (ok && written < data.size()) {
    const ssize_t n = write(fd, data.data() + written, data.size() - written);
    if (n < 0 && errno == EINTR) continue;
    ok = n > 0;
    if (ok) {
      written += static_cast<size_t>(n);
    } else {
      err = n < 0 ? errno : EIO;
    }
  }
  if (close(fd) != 0) {
    if (ok) err = errno;
    ok = false;
  }
  if (ok &&
      renameat(dir.fd, tmp_name.c_str(), dir.fd, dir.file_name.c_str()) != 0) {
    err = errno;
    ok = false;
  }
  if (!ok) {
    unlinkat(dir.fd, tmp_name.c_str(), 0);
    const std::string msg =
        absl::StrCat("Can't write ", path, ": ", std::strerror(err));
    if (err == EACCES || err == EPERM) {
      return absl::PermissionDeniedError(msg);
    }
    return absl::UnavailableError(msg);
  }
  return absl::OkStatus();
#elif defined(_WIN32)
  static std::atomic<uint64_t> counter{0};
  const int pid = _getpid();
  HANDLE handle = INVALID_HANDLE_VALUE;
  std::string tmp_path;
  for (int attempt = 0; attempt < 16 && handle == INVALID_HANDLE_VALUE;
       ++attempt) {
    tmp_path =
        absl::StrCat(path, ".tmp.", pid, ".", absl::ToUnixNanos(absl::Now()),
                     ".", counter.fetch_add(1, std::memory_order_relaxed));
    handle = CreateFileA(tmp_path.c_str(), GENERIC_WRITE, /*dwShareMode=*/0,
                         /*lpSecurityAttributes=*/nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                         /*hTemplateFile=*/nullptr);
    if (handle == INVALID_HANDLE_VALUE && GetLastError() != ERROR_FILE_EXISTS) {
      break;
    }
  }
  if (handle == INVALID_HANDLE_VALUE) {
    return absl::UnavailableError(
        absl::StrCat("Can't create a temporary file for ", path, ": error ",
                     GetLastError()));
  }
  bool ok = true;
  size_t written = 0;
  while (ok && written < data.size()) {
    const DWORD chunk = static_cast<DWORD>(std::min<size_t>(
        data.size() - written, std::numeric_limits<DWORD>::max()));
    DWORD n = 0;
    ok = WriteFile(handle, data.data() + written, chunk, &n, nullptr) && n > 0;
    if (ok) written += static_cast<size_t>(n);
  }
  ok = CloseHandle(handle) && ok;
  if (!ok ||
      !MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
    DeleteFileA(tmp_path.c_str());
    return absl::UnavailableError(absl::StrCat("Can't write ", path));
  }
  return absl::OkStatus();
#else
  (void)path;
  (void)data;
  return absl::UnimplementedError(
      "Program cache writes are not supported on this platform");
#endif
}

}  // namespace

struct MlDriftDeviceState {
  ml_drift::cl::Environment env;
  bool env_initialized = false;
  ml_drift::CalculationsPrecision precision =
      ml_drift::CalculationsPrecision::kF32;
  bool performance_reporting = false;
  bool allow_8bit_convs = false;
  bool convert_weights_on_gpu = false;
  bool prefer_performance_cores = true;
  std::string program_cache_path;
  std::string weight_cache_path;
  std::string weight_cache_model_token;
  uint64_t weight_cache_id = 0;
  bool weight_cache_verify_all = false;
  bool weight_cache_opened = false;
  bool weight_cache_writable = true;
  // Set during a sequential `CompileBatch` (`BeginMlDriftCompileBatch`): the
  // cache is finished (or appended to) once by `EndMlDriftCompileBatch`.
  bool defer_weight_cache_finish = false;
  absl::Duration deferred_weight_cache_insert_time;
  // Building: receives the packed weights of the first compiled pass (of the
  // whole batch inside a `CompileBatch`).
  std::unique_ptr<PersistentWeightCache> weight_cache;
  absl::Status weight_cache_status;
  // Names already written to `weight_cache_path`; any new shared weights
  // uploaded by later passes (e.g. a long prefill after an initial short pass)
  // are staged here and appended at the end of that compilation.
  absl::flat_hash_set<std::string> persisted_weight_names;
  absl::flat_hash_set<std::string> preloaded_exact_names;
  absl::flat_hash_set<std::string> preloaded_fused_component_names;
  bool allow_preloaded_fused_stubs = true;
  std::vector<std::pair<std::string, ml_drift::TensorDescriptor>>
      pending_weight_cache_uploads;

  void SetWeightCacheOnUpload() {
    if (weight_cache_path.empty() || !weight_cache_writable) return;
    shared_weights.on_upload = [this](const std::string& name,
                                      const ml_drift::TensorDescriptor& desc) {
      if (persisted_weight_names.contains(name)) return;
      if (weight_cache != nullptr) {
        if (!weight_cache_status.ok()) return;
        weight_cache_status = weight_cache->Insert(name, desc);
        if (weight_cache_status.ok()) persisted_weight_names.insert(name);
        return;
      }
      if (weight_cache_writable) {
        pending_weight_cache_uploads.emplace_back(name, desc);
      }
    };
  }

  // Opens `weight_cache_path` once: pre-populates `shared_weights` from a
  // valid cache, or starts writing one from the next pass's packed weights.
  void MaybeOpenWeightCache() {
    if (weight_cache_opened) return;
    weight_cache_opened = true;
    if (weight_cache_path.empty()) return;
    if (weight_cache_model_token.empty()) {
      ABSL_LOG(WARNING)
          << "GPU weight cache '" << weight_cache_path
          << "' without a model token: another model using the same path "
             "would get the same cache identifier";
    }
    const absl::Time start = absl::Now();
    const ml_drift::GpuInfo& gpu_info = env.device().GetInfo();
    const auto& cl_info = gpu_info.opencl_info;
    const std::string gpu_key =
        absl::StrCat(cl_info.device_name, "|", cl_info.vendor_name, "|",
                     cl_info.driver_version, "|", cl_info.platform_version, "|",
                     gpu_info.GetComputeUnitsCount());
    // Everything else that selects packed layouts (GPU weight conversion
    // produces the same bytes as the CPU path).
    const std::string options_key = absl::StrCat(
        "precision=", static_cast<int>(precision), " storage=",
        static_cast<int>(MlDriftClBackend::GetStorageTypeForBuilder(
            env, /*env_initialized=*/true)),
        " int8_convs=", allow_8bit_convs || Allow8BitConvsFromEnv());
    const WeightCacheLoadMode mode = GetWeightCacheLoadMode(gpu_info);
    weight_cache_id =
        WeightCacheIdentifier(weight_cache_model_token, gpu_key, options_key);
    weight_cache_verify_all = mode.verify_all_bytes;
    absl::StatusOr<std::unique_ptr<PersistentWeightCache>> cache =
        PersistentWeightCache::Open(
            weight_cache_path, weight_cache_id,
            {.map_data = mode.map_data,
             .verify_all_bytes = mode.verify_all_bytes});
    if (!cache.ok()) {
      ABSL_LOG(WARNING) << "GPU weight cache disabled: "
                        << cache.status().message();
      weight_cache_writable = false;
      return;
    }
    if ((*cache)->loaded()) {
      size_t inserted = 0;
      for (auto& [name, desc] : (*cache)->ReleaseDescriptors()) {
        persisted_weight_names.insert(name);
        inserted +=
            shared_weights.descriptors.try_emplace(name, std::move(desc))
                .second;
      }
      for (auto& [name, weight] : (*cache)->ReleaseMappedWeights()) {
        persisted_weight_names.insert(name);
        if (!shared_weights.descriptors
                 .try_emplace(name, std::move(weight.desc))
                 .second) {
          continue;
        }
        shared_weights.host_data.insert_or_assign(
            name, Runner::SharedWeightsCache::HostData{
                      .data = weight.data, .owner = std::move(weight.mapping)});
        ++inserted;
      }
      shared_weights.zero_copy_host_data = mode.zero_copy;
      preloaded_exact_names.clear();
      preloaded_fused_component_names.clear();
      const ml_drift::DataType expected_scale_type =
          ml_drift::DeduceDataTypeFromPrecision(precision);
      for (const std::string& name : persisted_weight_names) {
        if (absl::EndsWith(name, ".sum_i")) {
          continue;
        }
        auto record_preloaded = [&](absl::string_view logical_name) {
          preloaded_exact_names.emplace(logical_name);
          if (absl::StrContains(logical_name, '+')) {
            for (absl::string_view part : absl::StrSplit(logical_name, '+')) {
              if (!part.empty() &&
                  !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
                preloaded_fused_component_names.emplace(part);
              }
            }
          }
        };
        if (absl::StrContains(name, ':')) {
          auto moe = ml_drift_cache_internal::ExtractCompleteMoeWeightBaseName(
              name, expected_scale_type, [&](absl::string_view k) {
                return persisted_weight_names.contains(k);
              });
          if (!moe.has_value()) continue;
          const auto desc_it = shared_weights.descriptors.find(name);
          if (desc_it == shared_weights.descriptors.end()) continue;
          if (!moe->is_quantized) {
            size_t payload_bytes = desc_it->second.GetData().size();
            if (payload_bytes == 0) {
              if (const auto host_it = shared_weights.host_data.find(name);
                  host_it != shared_weights.host_data.end()) {
                payload_bytes = host_it->second.data.size();
              }
            }
            if (payload_bytes < 65536) continue;
          }
          record_preloaded(moe->base_name);
          continue;
        }
        const auto desc_it = shared_weights.descriptors.find(name);
        if (desc_it == shared_weights.descriptors.end()) {
          continue;
        }
        const ml_drift::DataType dtype = desc_it->second.GetDataType();
        // 2D texture INT4 / INT8 weights are packed as `kUint16` / `kUint32`
        // (see `CreatePackedWeightsTensorDescriptor`).
        const bool is_texture_packed_quantized_weight =
            desc_it->second.GetStorageType() ==
                ml_drift::TensorStorageType::kTexture2D &&
            (dtype == ml_drift::DataType::kUint16 ||
             dtype == ml_drift::DataType::kUint32);
        const bool is_quantized_weight = dtype == ml_drift::DataType::kInt2 ||
                                         dtype == ml_drift::DataType::kUint2 ||
                                         dtype == ml_drift::DataType::kInt4 ||
                                         dtype == ml_drift::DataType::kUint4 ||
                                         dtype == ml_drift::DataType::kInt8 ||
                                         dtype == ml_drift::DataType::kUint8 ||
                                         is_texture_packed_quantized_weight;
        if (is_quantized_weight) {
          const int scale_type_int = static_cast<int>(expected_scale_type);
          const int f32_type_int =
              static_cast<int>(ml_drift::DataType::kFloat32);
          // FP16 runs persist promoted scales/zero points as `<kFloat32>`
          // (matching Metal and WebGPU warm-cache loading).
          const auto has_param = [&](absl::string_view kind) {
            return persisted_weight_names.contains(
                       absl::StrCat(name, kind, scale_type_int)) ||
                   (expected_scale_type == ml_drift::DataType::kFloat16 &&
                    persisted_weight_names.contains(
                        absl::StrCat(name, kind, f32_type_int)));
          };
          if (!has_param(":scale:")) {
            continue;
          }
          // When both `:zp:` and `.sum_i` are persisted, long-prefill INT8
          // activation convolutions require `:zp_add:` as well; do not serve a
          // bufferless stub unless `:zp_add:` is also persisted.
          if (has_param(":zp:") &&
              persisted_weight_names.contains(absl::StrCat(name, ".sum_i")) &&
              !has_param(":zp_add:")) {
            continue;
          }
        }
        size_t payload_bytes = desc_it->second.GetData().size();
        if (payload_bytes == 0) {
          if (const auto host_it = shared_weights.host_data.find(name);
              host_it != shared_weights.host_data.end()) {
            payload_bytes = host_it->second.data.size();
          }
        }
        // Only stub quantized or large (>= 64 KiB) matrix weights; tiny 1-D
        // norms and scalar multipliers (< 1 MiB total) keep their host buffers
        // so scalar-constant fusion (e.g. layer_scalar) and norm hooks match
        // cold start identically.
        if (!is_quantized_weight && payload_bytes < 65536) {
          continue;
        }
        record_preloaded(name);
      }
      for (const std::string& exact : preloaded_exact_names) {
        absl::string_view base = exact;
        if (absl::ConsumeSuffix(&base, ".gate") &&
            preloaded_exact_names.contains(absl::StrCat(base, ".up"))) {
          preloaded_fused_component_names.emplace(base);
        }
      }
      // Keep `on_upload` set so later passes that pack new shared weights
      // (e.g. a long prefill after a short initial pass) append them to disk.
      SetWeightCacheOnUpload();
      ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE loaded " << inserted << " weights ("
                     << static_cast<double>((*cache)->data_bytes()) / (1 << 20)
                     << " MB) from '" << weight_cache_path << "' in "
                     << absl::ToDoubleMilliseconds(absl::Now() - start)
                     << " ms (mmap=" << mode.map_data
                     << " zero_copy=" << mode.zero_copy
                     << " verify_all=" << mode.verify_all_bytes << ") "
                     << ProcessMemorySummary();
      return;
    }
    weight_cache = *std::move(cache);
    weight_cache_status = absl::OkStatus();
    SetWeightCacheOnUpload();
  }

  // Aborts an in-progress cache build or append (e.g. if `Compile` returns an
  // error before `MaybeFinishWeightCache`), clearing
  // `shared_weights.on_upload`, discarding any staged uploads or temporary
  // file, and resetting persisted tracking if the initial build failed mid-way.
  void AbortWeightCache() {
    shared_weights.on_upload = nullptr;
    defer_weight_cache_finish = false;
    if (weight_cache != nullptr) {
      persisted_weight_names.clear();
      preloaded_exact_names.clear();
      preloaded_fused_component_names.clear();
      weight_cache.reset();
    }
    weight_cache_writable = false;
    weight_cache_status = absl::OkStatus();
    pending_weight_cache_uploads.clear();
    pending_weight_cache_uploads.shrink_to_fit();
  }

  // Finishes the cache started by `MaybeOpenWeightCache` after the first
  // compiled pass, or appends newly uploaded weights from later passes.
  void MaybeFinishWeightCache(absl::Duration insert_time) {
    if (defer_weight_cache_finish) {
      // Inside a `CompileBatch`: written once by `EndMlDriftCompileBatch()`,
      // so weights that only a later pass of the batch uploads (e.g. the
      // standalone `layer_scalar` multiply of the last KV-owner layer in an
      // early-sliced prefill) don't need a `PersistentWeightCache::Append`,
      // which rewrites the whole file.
      deferred_weight_cache_insert_time += insert_time;
      return;
    }
    if (weight_cache != nullptr) {
      const absl::Time start = absl::Now();
      absl::Status status = weight_cache_status;
      if (status.ok() && weight_cache->num_entries() == 0) {
        status = absl::NotFoundError("no packed weights");
      }
      if (status.ok()) status = weight_cache->Finish();
      if (status.ok()) {
        // `shared_weights.on_upload` is already set from `MaybeOpenWeightCache`
        // so later passes stage new weights into
        // `pending_weight_cache_uploads`.
        ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE wrote "
                       << weight_cache->num_entries() << " weights ("
                       << static_cast<double>(weight_cache->data_bytes()) /
                              (1 << 20)
                       << " MB) to '" << weight_cache_path << "' (build pass "
                       << absl::ToDoubleMilliseconds(insert_time)
                       << " ms, finish "
                       << absl::ToDoubleMilliseconds(absl::Now() - start)
                       << " ms) " << ProcessMemorySummary();
      } else {
        persisted_weight_names.clear();
        weight_cache_writable = false;
        shared_weights.on_upload = nullptr;
        ABSL_LOG(WARNING) << "Not writing the GPU weight cache '"
                          << weight_cache_path << "': " << status.message();
      }
      weight_cache.reset();
      pending_weight_cache_uploads.clear();
      pending_weight_cache_uploads.shrink_to_fit();
      return;
    }
    if (pending_weight_cache_uploads.empty()) return;
    const absl::Time start = absl::Now();
    size_t added_bytes = 0;
    for (const auto& [name, desc] : pending_weight_cache_uploads) {
      added_bytes += desc.GetData().size();
    }
    // Caveat: `Append()` rewrites and atomically renames over
    // `weight_cache_path` while `shared_weights.zero_copy_owners` may still
    // hold an active `mmap` of the previous file. On POSIX, the unlinked inode
    // remains allocated (~2x cache size on disk) until the process exits; on
    // Windows, renaming over a mapped file fails (logged and cache updates
    // disabled below).
    const absl::Status status = PersistentWeightCache::Append(
        weight_cache_path, weight_cache_id, pending_weight_cache_uploads,
        weight_cache_verify_all);
    if (status.ok()) {
      const size_t added_count = pending_weight_cache_uploads.size();
      for (const auto& [name, desc] : pending_weight_cache_uploads) {
        persisted_weight_names.insert(name);
      }
      // Names the first few appended weights: each append rewrites the whole
      // cache file, so unexpected ones are worth tracking down.
      constexpr size_t kMaxLoggedNames = 4;
      std::string names;
      for (size_t i = 0; i < std::min(added_count, kMaxLoggedNames); ++i) {
        absl::StrAppend(&names, i == 0 ? "" : ", ",
                        pending_weight_cache_uploads[i].first);
      }
      if (added_count > kMaxLoggedNames) absl::StrAppend(&names, ", ...");
      ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE appended " << added_count
                     << " weights ("
                     << static_cast<double>(added_bytes) / (1 << 20)
                     << " MB: " << names << ") to '" << weight_cache_path
                     << "' in "
                     << absl::ToDoubleMilliseconds(absl::Now() - start)
                     << " ms " << ProcessMemorySummary();
    } else {
      weight_cache_writable = false;
      shared_weights.on_upload = nullptr;
      ABSL_LOG(WARNING) << "Not updating the GPU weight cache '"
                        << weight_cache_path << "': " << status.message();
    }
    weight_cache_status = absl::OkStatus();
    pending_weight_cache_uploads.clear();
    pending_weight_cache_uploads.shrink_to_fit();
  }

  size_t last_saved_program_count = 0;
  int max_seq_len = 0;
  int num_layers = 0;
  bool conv_recurrent_allocated = false;
  std::vector<ml_drift::cl::Tensor> key_caches;
  std::vector<ml_drift::cl::Tensor> value_caches;
  std::vector<ml_drift::cl::Tensor> conv_states;
  std::vector<ml_drift::cl::Tensor> recurrent_states;
  static constexpr int kDefaultArgMaxRows = 64;
  ml_drift::cl::Buffer argmax_buffer;
  int argmax_buffer_rows = 0;
  ml_drift::cl::CLKernel argmax_f16_kernel;
  ml_drift::cl::CLKernel argmax_f32_kernel;
  ml_drift::cl::CLKernel argmax_img2d_kernel;
  bool argmax_f16_initialized = false;
  bool argmax_f32_initialized = false;
  bool argmax_img2d_initialized = false;
  // Buffer copy of single-token image-storage logits (e.g. the 2D textures of
  // Mali and PowerVR) for `RunGpuArgMax`.
  ml_drift::cl::Tensor argmax_logits;
  bool argmax_logits_ready = false;
  Runner::SharedWeightsCache shared_weights;

  // Metadata stubs (bufferless for GPU-cached weights, or retaining <= 64 KB
  // host buffers for 1-D norms/scalars) keyed by `TensorMapping` model name so
  // Passes 2..N reuse GPU-resident weights without re-unpacking multi-GB
  // checkpoints or re-allocating fused QKV/Gate+Up host buffers.
  struct CachedWeightStub {
    std::string tensor_name;
    Type type = Type::kFP32;
    Shape shape;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<Quantization> quantization;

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
  const ::litert::tensor::examples::TensorMapping* stub_cache_source = nullptr;
  absl::flat_hash_map<std::string, CachedWeightStub> cached_weight_stubs;
  // Stubs for weights that only appear inside `+`-joined fused projections in
  // `shared_weights.descriptors`; only served on non-`kv_only_prefix` passes.
  absl::flat_hash_map<std::string, CachedWeightStub>
      cached_fused_component_stubs;

  // Copies the single-token image-storage `logits` into `argmax_logits` on the
  // device: the vocabulary slices keep their order, and the copy is much
  // cheaper than downloading the logits to the host. Without `enqueue_copy`,
  // only checks the layout and allocates `argmax_logits`.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  absl::StatusOr<const ml_drift::cl::Tensor*> CopyImageLogitsToBuffer(
      const ml_drift::cl::Tensor& logits, bool enqueue_copy = true) {
    const ml_drift::BHWDC shape = logits.GetDescriptor().GetBHWDCShape();
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 || shape.w != 1) {
      return absl::UnimplementedError(
          "GPU argmax over image logits needs a single token");
    }
    cl_mem image = logits.GetMemoryPtr();
    size_t width = 0;
    size_t height = 0;
    if (ml_drift::cl::clGetImageInfo(image, CL_IMAGE_WIDTH, sizeof(width),
                                     &width, nullptr) != CL_SUCCESS ||
        ml_drift::cl::clGetImageInfo(image, CL_IMAGE_HEIGHT, sizeof(height),
                                     &height, nullptr) != CL_SUCCESS) {
      return absl::UnimplementedError("Can't query the logits image");
    }
    if (height == 0) height = 1;  // 1D images report a height of 0.
    if (width * height !=
        static_cast<size_t>(ml_drift::DivideRoundUp(shape.c, 4))) {
      return absl::UnimplementedError(
          "Unexpected image layout of the logits for GPU argmax");
    }
    // (Re)allocated when the logits type or width changes.
    if (!argmax_logits_ready ||
        argmax_logits.GetDataType() != logits.GetDataType() ||
        argmax_logits.Channels() != shape.c) {
      ml_drift::TensorDescriptor desc(logits.GetDataType(),
                                      ml_drift::TensorStorageType::kBuffer,
                                      ml_drift::Layout::kHWC);
      desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, shape.c));
      LRT_TENSOR_RETURN_IF_ERROR(
          ml_drift::cl::CreateTensor(env.context(), desc, &argmax_logits));
      argmax_logits_ready = true;
    }
    if (!enqueue_copy) return &argmax_logits;
    const size_t origin[3] = {0, 0, 0};
    const size_t region[3] = {width, height, 1};
    if (ml_drift::cl::clEnqueueCopyImageToBuffer(
            env.queue()->queue(), image, argmax_logits.GetMemoryPtrForWriting(),
            origin, region, /*dst_offset=*/0, /*num_events_in_wait_list=*/0,
            /*event_wait_list=*/nullptr, /*event=*/nullptr) != CL_SUCCESS) {
      return absl::InternalError("Copying the logits image failed");
    }
    return &argmax_logits;
  }
  // A second in-order queue that writes the token inputs of deferred decode
  // steps, while the main queue waits for them behind a user event.
  ml_drift::cl::CLCommandQueue token_queue;
  bool token_queue_ready = false;

  absl::Status EnsureTokenQueue() {
    if (token_queue_ready) return absl::OkStatus();
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateCLCommandQueue(
        env.device(), env.context(), &token_queue));
    token_queue_ready = true;
    return absl::OkStatus();
  }

  ml_drift::cl::CLKernel kv_copy_img_kernel;
  ml_drift::cl::CLKernel kv_copy_buf8_kernel;
  ml_drift::cl::CLKernel kv_copy_buf16_kernel;
  // INT8 caches (`LayerStateSpec::int8_kv_cache`).
  ml_drift::cl::CLKernel kv_copy_buf4_kernel;
  ml_drift::cl::CLKernel kv_copy_img_int_kernel;
  bool kv_copy_ready = false;

  // Copies the single-token `src` into slot `slot` of the cache `dst` with a
  // compute kernel; returns Unimplemented for unsupported layouts.
  absl::Status CopyKvTokenWithKernel(const ml_drift::cl::Tensor& src,
                                     ml_drift::cl::Tensor& dst, int slot) {
    if (!kv_copy_ready) {
      LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
          kClKvCopySource, "lrt_kv_copy_img", env.context(), env.device(),
          &kv_copy_img_kernel));
      LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
          kClKvCopySource, "lrt_kv_copy_buf8", env.context(), env.device(),
          &kv_copy_buf8_kernel));
      LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
          kClKvCopySource, "lrt_kv_copy_buf16", env.context(), env.device(),
          &kv_copy_buf16_kernel));
      LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
          kClKvCopySource, "lrt_kv_copy_buf4", env.context(), env.device(),
          &kv_copy_buf4_kernel));
      LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
          kClKvCopySource, "lrt_kv_copy_img_int", env.context(), env.device(),
          &kv_copy_img_int_kernel));
      kv_copy_ready = true;
    }
    const int rows = dst.Height() * dst.Slices();
    if (rows <= 0) return absl::OkStatus();
    // Same bounds as `CopyKvRangeToGpuCache`: a slot past the cache would
    // write into the next row (buffers) or out of bounds (images).
    if (slot < 0 || slot >= dst.Width()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "KV copy: slot ", slot, " is out of range for a cache of ",
          dst.Width(), " tokens"));
    }
    if (src.Width() != 1 || src.Height() * src.Slices() != rows ||
        src.GetDataType() != dst.GetDataType()) {
      return absl::UnimplementedError(
          "KV copy kernel: the source is not one token of the cache's rows.");
    }
    const bool int8 = dst.GetDataType() == ml_drift::DataType::kInt8;
    const bool src_img = IsImageStorage(src.GetStorageType());
    const bool dst_img = IsImageStorage(dst.GetStorageType());
    ml_drift::cl::CLKernel* kernel = nullptr;
    if (src_img && dst_img) {
      if (src.GetStorageType() != ml_drift::TensorStorageType::kTexture2D ||
          dst.GetStorageType() != ml_drift::TensorStorageType::kTexture2D) {
        return absl::UnimplementedError("KV copy kernel: 2D textures only.");
      }
      kernel = int8 ? &kv_copy_img_int_kernel : &kv_copy_img_kernel;
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetMemory(0, src.GetMemoryPtr()));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetMemory(1, dst.GetMemoryPtr()));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(2, slot));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(3, rows));
    } else if (!src_img && !dst_img) {
      const size_t pixel_bytes = ml_drift::SizeOf(dst.GetDataType()) *
                                 dst.GetDescriptor().GetElementSize();
      if (pixel_bytes == 4) {
        kernel = &kv_copy_buf4_kernel;
      } else if (pixel_bytes == 8) {
        kernel = &kv_copy_buf8_kernel;
      } else if (pixel_bytes == 16) {
        kernel = &kv_copy_buf16_kernel;
      } else {
        return absl::UnimplementedError("KV copy kernel: pixel size.");
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          kernel->SetMemory(0, src.GetMemoryPtrForWriting()));
      LRT_TENSOR_RETURN_IF_ERROR(
          kernel->SetMemory(1, dst.GetMemoryPtrForWriting()));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(2, src.Width()));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(3, dst.Width()));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(4, slot));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(5, rows));
    } else {
      return absl::UnimplementedError("KV copy kernel: mixed storage.");
    }
    return env.queue()->Dispatch(
        *kernel, ml_drift::int3(ml_drift::DivideRoundUp(rows, 64), 1, 1),
        ml_drift::int3(64, 1, 1));
  }

  absl::Status EnsureArgMaxBufferRows(int num_rows) {
    if (num_rows <= argmax_buffer_rows) {
      return absl::OkStatus();
    }
    const int alloc_rows = std::max(num_rows, kDefaultArgMaxRows);
    ml_drift::cl::Buffer new_buffer;
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateReadWriteBuffer(
        static_cast<size_t>(alloc_rows) * sizeof(int32_t), &env.context(),
        &new_buffer));
    argmax_buffer = std::move(new_buffer);
    argmax_buffer_rows = alloc_rows;
    return absl::OkStatus();
  }

  absl::Status EnsureEnv() {
    if (env_initialized) return absl::OkStatus();
    LRT_TENSOR_RETURN_IF_ERROR(MlDriftClBackend::InitEnvironment(&env));
    const auto& cl_info = env.device().GetInfo().opencl_info;
    ABSL_LOG(INFO) << "Initialized ML Drift OpenCL device: '"
                   << cl_info.device_name << "' (vendor='"
                   << cl_info.vendor_name << "', driver='"
                   << cl_info.driver_version << "', compute_units="
                   << env.device().GetInfo().GetComputeUnitsCount() << ")";
    if (!env.IsSupported(precision)) {
      ABSL_LOG(WARNING) << "OpenCL device '" << cl_info.device_name
                        << "' does not support cl_khr_fp16; falling back to "
                           "CalculationsPrecision::kF32.";
      precision = ml_drift::CalculationsPrecision::kF32;
    }
    LRT_TENSOR_RETURN_IF_ERROR(EnsureArgMaxBufferRows(kDefaultArgMaxRows));
    InitArgMaxReadMode();
    if (program_cache_path.empty()) {
      if (const char* env_path = std::getenv("LRT_GPU_PROGRAM_CACHE_PATH");
          env_path != nullptr && env_path[0] != '\0') {
        program_cache_path = env_path;
      }
    }
    if (!program_cache_path.empty() && env.program_cache() != nullptr) {
      absl::StatusOr<std::vector<uint8_t>> bytes =
          ReadProgramCacheFile(program_cache_path);
      if (!bytes.ok() && !absl::IsNotFound(bytes.status())) {
        ABSL_LOG(WARNING) << "Ignoring the OpenCL program cache: "
                          << bytes.status().message();
      }
      if (bytes.ok()) {
        if (!bytes->empty()) {
          absl::Status cache_status = ValidateProgramCache(*bytes);
          if (cache_status.ok()) {
            cache_status = env.program_cache()->AddSerializedCache(
                env.context(), env.device(), absl::MakeConstSpan(*bytes));
          }
          if (!cache_status.ok()) {
            ABSL_LOG(WARNING)
                << "Failed to load OpenCL program cache from '"
                << program_cache_path << "': " << cache_status.message();
          } else {
            last_saved_program_count = env.program_cache()->GetProgramCount();
          }
        }
      }
    }
    env_initialized = true;
    return absl::OkStatus();
  }

  void MaybeSaveProgramCache() {
    if (program_cache_path.empty() || env.program_cache() == nullptr) return;
    const size_t current_count = env.program_cache()->GetProgramCount();
    if (current_count <= last_saved_program_count) return;
    std::vector<uint8_t> serialized;
    absl::Status status =
        env.program_cache()->GetSerializedCache(env.device(), &serialized);
    if (!status.ok() || serialized.empty()) return;
    if (WriteProgramCacheFile(program_cache_path, serialized).ok()) {
      last_saved_program_count = current_count;
    }
  }

  // OpenCL on-device greedy argmax reduction over `logits_tensor`. Apple Metal
  // implements the equivalent GPU argmax kernel (`EncodeArgMax`) in
  // `ml_drift_runtime_backend_metal.mm`.
  // Enqueues the argmax over the channels of the last row of
  // `logits_tensor` (a buffer) into `argmax_buffer`.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  bool SupportsTexture2DArgMax(const ml_drift::cl::Tensor& logits_tensor,
                               bool* swap_xy) const {
    if (logits_tensor.GetStorageType() !=
        ml_drift::TensorStorageType::kTexture2D) {
      return false;
    }
    const ml_drift::BHWDC shape = logits_tensor.GetDescriptor().GetBHWDCShape();
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 || shape.w <= 0 ||
        shape.c <= 0) {
      return false;
    }
    cl_mem image = logits_tensor.GetMemoryPtr();
    size_t img_width = 0;
    size_t img_height = 0;
    if (image == nullptr ||
        ml_drift::cl::clGetImageInfo(image, CL_IMAGE_WIDTH, sizeof(img_width),
                                     &img_width, nullptr) != CL_SUCCESS ||
        ml_drift::cl::clGetImageInfo(image, CL_IMAGE_HEIGHT, sizeof(img_height),
                                     &img_height, nullptr) != CL_SUCCESS) {
      return false;
    }
    if (img_height == 0) img_height = 1;
    const size_t slices = ml_drift::DivideRoundUp(shape.c, 4);
    const bool cc4 = logits_tensor.GetDescriptor().IsCC4Layout();
    const size_t expected_w = cc4 ? slices : static_cast<size_t>(shape.w);
    const size_t expected_h = cc4 ? static_cast<size_t>(shape.w) : slices;
    if (img_width != expected_w || img_height != expected_h) {
      return false;
    }
    if (swap_xy != nullptr) *swap_xy = cc4;
    return true;
  }

  bool CanRunGpuArgMax(const ml_drift::cl::Tensor& logits_tensor) const {
    const ml_drift::BHWDC shape = logits_tensor.GetDescriptor().GetBHWDCShape();
    const ml_drift::DataType type = logits_tensor.GetDataType();
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 || shape.w <= 0 ||
        shape.c <= 0 || argmax_buffer.GetMemoryPtr() == nullptr ||
        (type != ml_drift::DataType::kFloat16 &&
         type != ml_drift::DataType::kFloat32)) {
      return false;
    }
    const ml_drift::TensorStorageType storage = logits_tensor.GetStorageType();
    if (storage == ml_drift::TensorStorageType::kBuffer ||
        storage == ml_drift::TensorStorageType::kImageBuffer) {
      return true;
    }
    return SupportsTexture2DArgMax(logits_tensor, nullptr);
  }

  // Enqueues the GPU argmax kernel over `logits_tensor` into `argmax_buffer`.
  // When `last_token_logits_only` is true, computes only the final row into
  // `argmax_buffer[0]`; otherwise computes all `[0, w)` rows into
  // `argmax_buffer[0..w-1]`.
  absl::Status EnqueueGpuArgMax(const ml_drift::cl::Tensor& logits_tensor,
                                bool last_token_logits_only = true) {
    static constexpr char kArgMaxClSource[] = R"(
inline void lrt_update_best_full4(float4 v, int c0, float* best_val,
                                  int* best_idx) {
  if (v.x > *best_val || (v.x == *best_val && c0 < *best_idx)) {
    *best_val = v.x;
    *best_idx = c0;
  }
  if (v.y > *best_val || (v.y == *best_val && c0 + 1 < *best_idx)) {
    *best_val = v.y;
    *best_idx = c0 + 1;
  }
  if (v.z > *best_val || (v.z == *best_val && c0 + 2 < *best_idx)) {
    *best_val = v.z;
    *best_idx = c0 + 2;
  }
  if (v.w > *best_val || (v.w == *best_val && c0 + 3 < *best_idx)) {
    *best_val = v.w;
    *best_idx = c0 + 3;
  }
}

inline void lrt_update_best_tail4(float4 v, int c_base, int channels,
                                  float* best_val, int* best_idx) {
  float lanes[4] = {v.x, v.y, v.z, v.w};
  for (int rem = 0; rem < 4 && (c_base + rem) < channels; ++rem) {
    float val = lanes[rem];
    int c = c_base + rem;
    if (val > *best_val || (val == *best_val && c < *best_idx)) {
      *best_val = val;
      *best_idx = c;
    }
  }
}

inline void lrt_reduce_argmax(float best_val, int best_idx, int channels,
                              __local float* shared_val,
                              __local int* shared_idx, int tid,
                              __global int* out_idx, int out_offset) {
  shared_val[tid] = best_val;
  shared_idx[tid] = best_idx;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      float other_val = shared_val[tid + stride];
      int other_idx = shared_idx[tid + stride];
      if (other_val > best_val ||
          (other_val == best_val && other_idx < best_idx)) {
        best_val = other_val;
        best_idx = other_idx;
        shared_val[tid] = best_val;
        shared_idx[tid] = best_idx;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tid == 0) {
    out_idx[out_offset] = (best_idx < channels) ? best_idx : 0;
  }
}

__kernel void lrt_argmax_f32(__global const float4* src,
                             __global int* out_idx,
                             int width,
                             int channels,
                             int row_start,
                             int cc4_layout) {
  __local float shared_val[256];
  __local int shared_idx[256];
  int tid = get_local_id(0);
  int group_y = get_group_id(1);
  int row = row_start + group_y;
  int full_slices = channels >> 2;
  int total_slices = (channels + 3) >> 2;
  long base = cc4_layout ? ((long)row * total_slices) : (long)row;
  long stride = cc4_layout ? 1L : (long)width;
  float best_val = -INFINITY;
  int best_idx = channels;
  for (int s = tid; s < full_slices; s += 256) {
    float4 v = src[base + (long)s * stride];
    lrt_update_best_full4(v, s << 2, &best_val, &best_idx);
  }
  if (full_slices < total_slices && (full_slices & 255) == tid) {
    float4 v = src[base + (long)full_slices * stride];
    lrt_update_best_tail4(v, full_slices << 2, channels, &best_val, &best_idx);
  }
  lrt_reduce_argmax(best_val, best_idx, channels, shared_val, shared_idx, tid,
                    out_idx, group_y);
}

__kernel void lrt_argmax_f16(__global const half* src,
                             __global int* out_idx,
                             int width,
                             int channels,
                             int row_start,
                             int cc4_layout) {
  __local float shared_val[256];
  __local int shared_idx[256];
  int tid = get_local_id(0);
  int group_y = get_group_id(1);
  int row = row_start + group_y;
  int full_slices = channels >> 2;
  int total_slices = (channels + 3) >> 2;
  long base = cc4_layout ? ((long)row * total_slices) : (long)row;
  long stride = cc4_layout ? 1L : (long)width;
  float best_val = -INFINITY;
  int best_idx = channels;
  for (int s = tid; s < full_slices; s += 256) {
    float4 v = vload_half4((size_t)(base + (long)s * stride), src);
    lrt_update_best_full4(v, s << 2, &best_val, &best_idx);
  }
  if (full_slices < total_slices && (full_slices & 255) == tid) {
    float4 v = vload_half4((size_t)(base + (long)full_slices * stride), src);
    lrt_update_best_tail4(v, full_slices << 2, channels, &best_val, &best_idx);
  }
  lrt_reduce_argmax(best_val, best_idx, channels, shared_val, shared_idx, tid,
                    out_idx, group_y);
}

__kernel void lrt_argmax_img2d(__read_only image2d_t src,
                               __global int* out_idx,
                               int channels,
                               int row_start,
                               int swap_xy) {
  const sampler_t kSampler =
      CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE |
      CLK_FILTER_NEAREST;
  __local float shared_val[256];
  __local int shared_idx[256];
  int tid = get_local_id(0);
  int group_y = get_group_id(1);
  int row = row_start + group_y;
  int full_slices = channels >> 2;
  int total_slices = (channels + 3) >> 2;
  float best_val = -INFINITY;
  int best_idx = channels;
  for (int s = tid; s < full_slices; s += 256) {
    int2 coord = swap_xy ? (int2)(s, row) : (int2)(row, s);
    float4 v = read_imagef(src, kSampler, coord);
    lrt_update_best_full4(v, s << 2, &best_val, &best_idx);
  }
  if (full_slices < total_slices && (full_slices & 255) == tid) {
    int2 coord =
        swap_xy ? (int2)(full_slices, row) : (int2)(row, full_slices);
    float4 v = read_imagef(src, kSampler, coord);
    lrt_update_best_tail4(v, full_slices << 2, channels, &best_val, &best_idx);
  }
  lrt_reduce_argmax(best_val, best_idx, channels, shared_val, shared_idx, tid,
                    out_idx, group_y);
}
)";
    if (!CanRunGpuArgMax(logits_tensor)) {
      return absl::InvalidArgumentError(
          "Unsupported logits tensor layout for GPU ArgMax");
    }
    const ml_drift::BHWDC shape = logits_tensor.GetDescriptor().GetBHWDCShape();
    const int width = shape.w;
    const int channels = shape.c;
    const int num_rows = last_token_logits_only ? 1 : width;
    const int row_start = last_token_logits_only ? (width - 1) : 0;
    LRT_TENSOR_RETURN_IF_ERROR(EnsureArgMaxBufferRows(num_rows));

    bool swap_xy = false;
    if (SupportsTexture2DArgMax(logits_tensor, &swap_xy)) {
      if (!argmax_img2d_initialized) {
        LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
            kArgMaxClSource, "lrt_argmax_img2d", env.context(), env.device(),
            &argmax_img2d_kernel));
        argmax_img2d_initialized = true;
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          argmax_img2d_kernel.SetMemory(0, logits_tensor.GetMemoryPtr()));
      LRT_TENSOR_RETURN_IF_ERROR(
          argmax_img2d_kernel.SetMemory(1, argmax_buffer.GetMemoryPtr()));
      LRT_TENSOR_RETURN_IF_ERROR(argmax_img2d_kernel.SetBytes(2, channels));
      LRT_TENSOR_RETURN_IF_ERROR(argmax_img2d_kernel.SetBytes(3, row_start));
      LRT_TENSOR_RETURN_IF_ERROR(
          argmax_img2d_kernel.SetBytes(4, static_cast<int>(swap_xy ? 1 : 0)));
      return env.queue()->Dispatch(argmax_img2d_kernel,
                                   ml_drift::int3(1, num_rows, 1),
                                   ml_drift::int3(256, 1, 1));
    }

    ml_drift::cl::CLKernel* kernel = nullptr;
    if (logits_tensor.GetDataType() == ml_drift::DataType::kFloat16) {
      if (!argmax_f16_initialized) {
        LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
            kArgMaxClSource, "lrt_argmax_f16", env.context(), env.device(),
            &argmax_f16_kernel));
        argmax_f16_initialized = true;
      }
      kernel = &argmax_f16_kernel;
    } else if (logits_tensor.GetDataType() == ml_drift::DataType::kFloat32) {
      if (!argmax_f32_initialized) {
        LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
            kArgMaxClSource, "lrt_argmax_f32", env.context(), env.device(),
            &argmax_f32_kernel));
        argmax_f32_initialized = true;
      }
      kernel = &argmax_f32_kernel;
    } else {
      return absl::InvalidArgumentError(
          "Unsupported logits data type for GPU ArgMax");
    }

    const int cc4_layout = logits_tensor.GetDescriptor().IsCC4Layout() ? 1 : 0;
    LRT_TENSOR_RETURN_IF_ERROR(
        kernel->SetMemory(0, logits_tensor.GetMemoryPtrForWriting()));
    LRT_TENSOR_RETURN_IF_ERROR(
        kernel->SetMemory(1, argmax_buffer.GetMemoryPtr()));
    LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(2, width));
    LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(3, channels));
    LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(4, row_start));
    LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(5, cc4_layout));
    return env.queue()->Dispatch(*kernel, ml_drift::int3(1, num_rows, 1),
                                 ml_drift::int3(256, 1, 1));
  }

  // Runs the argmax of `EnqueueGpuArgMax` and populates `outputs`.
  // `decode_step`: a single-token pass (see `WaitForRead`).
  absl::Status RunGpuArgMax(const ml_drift::cl::Tensor& logits_tensor,
                            bool decode_step, bool last_token_logits_only,
                            ForwardOutputs* outputs) {
    const int width = logits_tensor.GetDescriptor().GetBHWDCShape().w;
    const int num_rows = last_token_logits_only ? 1 : width;
    LRT_TENSOR_RETURN_IF_ERROR(
        EnqueueGpuArgMax(logits_tensor, last_token_logits_only));
    std::vector<int32_t> best_indices(num_rows, 0);
    LRT_TENSOR_RETURN_IF_ERROR(
        ReadArgMaxResults(decode_step, absl::MakeSpan(best_indices)));
    if (last_token_logits_only) {
      outputs->sampled_tokens.clear();
      outputs->sampled_token = static_cast<int>(best_indices[0]);
    } else {
      outputs->sampled_tokens.resize(num_rows);
      for (int i = 0; i < num_rows; ++i) {
        outputs->sampled_tokens[i] = static_cast<int>(best_indices[i]);
      }
      outputs->sampled_token = outputs->sampled_tokens.back();
    }
    return absl::OkStatus();
  }

  // GPU top-k (`EnqueueGpuTopK`): each work group of `kTopKThreads` threads
  // sorts `kTopKGroup` (value, token) pairs in local memory (bitonic, by
  // larger value, then smaller token) and keeps the first `k`; levels repeat
  // over the groups' results until one group is left.
  //
  // Why a custom kernel rather than `ml_drift::GpuModelBuilder::TopK`: the
  // graph op bakes a fixed `top_k_size` at compile time, requires
  // `vocab_size % 4 == 0`, and runs `ceil(k / 4)` sequential passes over the
  // full logits buffer (e.g. 64 dispatches for k = 256). Running outside the
  // graph here allows dynamic `k` in `[1, kMaxTopK]` without recompiling,
  // handles `channels % 4 != 0`, matches the host sampler's tie order, and
  // reads the full logits once (~4-5 dispatches total).
  static constexpr int kTopKGroup = 1024;
  static constexpr int kTopKThreads = 256;
  static constexpr int kMaxTopK = 256;
  ml_drift::cl::CLKernel topk_f16_kernel;
  ml_drift::cl::CLKernel topk_f32_kernel;
  ml_drift::cl::CLKernel topk_pairs_kernel;
  bool topk_kernels_ready = false;
  // Ping-pong values / tokens of the levels.
  ml_drift::cl::Buffer topk_values[2];
  ml_drift::cl::Buffer topk_tokens[2];
  size_t topk_capacity = 0;

  bool SupportsGpuTopK() const {
    if (!env_initialized) return false;
    const auto& cl_info = env.device().GetInfo().opencl_info;
    return cl_info.max_work_group_size_x >= kTopKThreads &&
           cl_info.max_work_group_total_size >= kTopKThreads;
  }

  // Enqueues the top `k` (1 <= k <= kMaxTopK) channels of the single-token
  // logits buffer `logits` (`k` < channels), in descending order; returns
  // the index of the `topk_values` / `topk_tokens` buffers that hold them.
  absl::StatusOr<int> EnqueueGpuTopK(const ml_drift::cl::Tensor& logits,
                                     int k) {
    if (!SupportsGpuTopK()) {
      return absl::UnimplementedError(absl::StrCat(
          "OpenCL device max work group size is smaller than ", kTopKThreads));
    }
    static constexpr char kTopKClSource[] = R"(
#define LRT_GROUP 1024
#define LRT_THREADS 256
// Rank class of (v, i): 0 for a real value, 1 for a NaN logit of a real token,
// 2 for padding (NaN value, token -1).
#define LRT_RANK_CLASS(v, i) (isnan(v) ? ((i) < 0 ? 2 : 1) : 0)
// Whether (va, ia) ranks before (vb, ib): lower rank class first; within real
// values, larger value, then smaller token; within NaN logits, smaller token.
// So padding never ranks before a real token, even when every logit is NaN.
#define LRT_BEFORE(va, ia, vb, ib)                                         \
  (LRT_RANK_CLASS(va, ia) != LRT_RANK_CLASS(vb, ib)                        \
       ? LRT_RANK_CLASS(va, ia) < LRT_RANK_CLASS(vb, ib)                   \
       : (LRT_RANK_CLASS(va, ia) == 0                                      \
              ? ((va) > (vb) || ((va) == (vb) && (ia) < (ib)))             \
              : (LRT_RANK_CLASS(va, ia) == 1 && (ia) < (ib))))
#define LRT_TOPK_BODY(LOAD_VAL, LOAD_ID)                                    \
  __local float vals[LRT_GROUP];                                            \
  __local int ids[LRT_GROUP];                                               \
  const int tid = get_local_id(0);                                          \
  const int group = get_group_id(0);                                        \
  const int base = group * LRT_GROUP;                                       \
  for (int j = tid; j < LRT_GROUP; j += LRT_THREADS) {                      \
    const int i = base + j;                                                 \
    if (i < n) {                                                            \
      vals[j] = LOAD_VAL(i);                                                \
      ids[j] = LOAD_ID(i);                                                  \
    } else {                                                                \
      vals[j] = NAN;                                                        \
      ids[j] = -1;                                                          \
    }                                                                       \
  }                                                                         \
  barrier(CLK_LOCAL_MEM_FENCE);                                             \
  /* Bitonic sort of the group by rank. */                                  \
  for (int size = 2; size <= LRT_GROUP; size <<= 1) {                       \
    for (int stride = size >> 1; stride > 0; stride >>= 1) {                \
      for (int t = tid; t < LRT_GROUP / 2; t += LRT_THREADS) {              \
        const int a = 2 * stride * (t / stride) + t % stride;               \
        const int b = a + stride;                                           \
        const float va = vals[a];                                           \
        const float vb = vals[b];                                           \
        const int ia = ids[a];                                              \
        const int ib = ids[b];                                              \
        const bool b_first = LRT_BEFORE(vb, ib, va, ia);                    \
        const bool a_first = LRT_BEFORE(va, ia, vb, ib);                    \
        if ((a & size) == 0 ? b_first : a_first) {                          \
          vals[a] = vb;                                                     \
          vals[b] = va;                                                     \
          ids[a] = ib;                                                      \
          ids[b] = ia;                                                      \
        }                                                                   \
      }                                                                     \
      barrier(CLK_LOCAL_MEM_FENCE);                                         \
    }                                                                       \
  }                                                                         \
  for (int r = tid; r < k; r += LRT_THREADS) {                              \
    out_val[group * k + r] = vals[r];                                       \
    out_id[group * k + r] = ids[r];                                         \
  }

#define LRT_LOAD_F16(i) vload_half((i), src)
#define LRT_LOAD_F32(i) src[(i)]
#define LRT_LOAD_POS(i) (i)
#define LRT_LOAD_PAIR_VAL(i) src_val[(i)]
#define LRT_LOAD_PAIR_ID(i) src_id[(i)]

__kernel void lrt_topk_f16(__global const half* src, int n, int k,
                           __global float* out_val, __global int* out_id) {
  LRT_TOPK_BODY(LRT_LOAD_F16, LRT_LOAD_POS)
}
__kernel void lrt_topk_f32(__global const float* src, int n, int k,
                           __global float* out_val, __global int* out_id) {
  LRT_TOPK_BODY(LRT_LOAD_F32, LRT_LOAD_POS)
}
__kernel void lrt_topk_pairs(__global const float* src_val,
                             __global const int* src_id, int n, int k,
                             __global float* out_val, __global int* out_id) {
  LRT_TOPK_BODY(LRT_LOAD_PAIR_VAL, LRT_LOAD_PAIR_ID)
}
)";
    const ml_drift::BHWDC shape = logits.GetDescriptor().GetBHWDCShape();
    const int channels = shape.c;
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 || shape.w != 1 || k < 1 ||
        k > kMaxTopK || k >= channels) {
      return absl::InvalidArgumentError(
          absl::StrCat("GPU top-", k, " needs one token of more channels"));
    }
    const bool f16 = logits.GetDataType() == ml_drift::DataType::kFloat16;
    if (!f16 && logits.GetDataType() != ml_drift::DataType::kFloat32) {
      return absl::InvalidArgumentError("GPU top-k needs float logits");
    }
    if (!topk_kernels_ready) {
      for (const auto& [name, kernel] :
           {std::pair<const char*, ml_drift::cl::CLKernel*>{"lrt_topk_f16",
                                                            &topk_f16_kernel},
            {"lrt_topk_f32", &topk_f32_kernel},
            {"lrt_topk_pairs", &topk_pairs_kernel}}) {
        LRT_TENSOR_RETURN_IF_ERROR(env.program_cache()->GetOrCreateCLKernel(
            kTopKClSource, name, env.context(), env.device(), kernel));
      }
      topk_kernels_ready = true;
    }
    const int first_groups = ml_drift::DivideRoundUp(channels, kTopKGroup);
    const size_t capacity = static_cast<size_t>(first_groups) * k;
    if (capacity > topk_capacity) {
      for (int i = 0; i < 2; ++i) {
        LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateReadWriteBuffer(
            capacity * sizeof(float), &env.context(), &topk_values[i]));
        LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateReadWriteBuffer(
            capacity * sizeof(int32_t), &env.context(), &topk_tokens[i]));
      }
      topk_capacity = capacity;
    }
    int n = channels;
    int out = 0;
    bool first = true;
    while (true) {
      const int groups = ml_drift::DivideRoundUp(n, kTopKGroup);
      ml_drift::cl::CLKernel* kernel = nullptr;
      int arg = 0;
      if (first) {
        kernel = f16 ? &topk_f16_kernel : &topk_f32_kernel;
        LRT_TENSOR_RETURN_IF_ERROR(
            kernel->SetMemory(arg++, logits.GetMemoryPtrForWriting()));
      } else {
        kernel = &topk_pairs_kernel;
        LRT_TENSOR_RETURN_IF_ERROR(
            kernel->SetMemory(arg++, topk_values[1 - out].GetMemoryPtr()));
        LRT_TENSOR_RETURN_IF_ERROR(
            kernel->SetMemory(arg++, topk_tokens[1 - out].GetMemoryPtr()));
      }
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(arg++, n));
      LRT_TENSOR_RETURN_IF_ERROR(kernel->SetBytes(arg++, k));
      LRT_TENSOR_RETURN_IF_ERROR(
          kernel->SetMemory(arg++, topk_values[out].GetMemoryPtr()));
      LRT_TENSOR_RETURN_IF_ERROR(
          kernel->SetMemory(arg++, topk_tokens[out].GetMemoryPtr()));
      LRT_TENSOR_RETURN_IF_ERROR(
          env.queue()->Dispatch(*kernel, ml_drift::int3(groups, 1, 1),
                                ml_drift::int3(kTopKThreads, 1, 1)));
      if (groups == 1) return out;
      n = groups * k;
      out = 1 - out;
      first = false;
    }
  }

  // Enqueues non-blocking reads of the `k` results of `EnqueueGpuTopK` in
  // buffers `index`; the returned event completes after both. On errors, the
  // read of `values` may already be queued: the caller keeps `values` and
  // `tokens` alive until the queue drains. The queue is not finished here: a
  // deferred step waits behind its user event, and so would the finish.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  absl::StatusOr<ml_drift::cl::CLEvent> EnqueueTopKRead(int index, int k,
                                                        float* values,
                                                        int32_t* tokens) {
    cl_command_queue queue = env.queue()->queue();
    cl_int err = ml_drift::cl::clEnqueueReadBuffer(
        queue, topk_values[index].GetMemoryPtr(), CL_FALSE, /*offset=*/0,
        k * sizeof(float), values, 0, nullptr, nullptr);
    cl_event read_event = nullptr;
    if (err == CL_SUCCESS) {
      err = ml_drift::cl::clEnqueueReadBuffer(
          queue, topk_tokens[index].GetMemoryPtr(), CL_FALSE, /*offset=*/0,
          k * sizeof(int32_t), tokens, 0, nullptr, &read_event);
    }
    if (err != CL_SUCCESS) {
      return absl::UnknownError(
          absl::StrCat("Failed to read the GPU top-k: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
    return ml_drift::cl::CLEvent(read_event);
  }

  // How `ReadArgMaxResult` waits for the sampled token
  // (`LRT_ASYNC_ARGMAX_READ`).
  enum class ArgMaxReadMode {
    // A blocking `clEnqueueReadBuffer`.
    kBlocking = 0,
    // A non-blocking read and a flush, then polling the read's event status.
    kPoll = 1,
    // A non-blocking read, then polling the read's event status with a flush
    // of the queue before every poll (`CLEvent::ActiveWait(queue)`).
    kPollFlush = 2,
    // A non-blocking read and a flush, then `clWaitForEvents`.
    kEventWait = 3,
  };
  ArgMaxReadMode argmax_read_mode = ArgMaxReadMode::kBlocking;

  // Picks `argmax_read_mode`: `LRT_ASYNC_ARGMAX_READ=0..3` (see
  // `ArgMaxReadMode`), else the per-vendor default.
  void InitArgMaxReadMode() {
    if (const char* value = std::getenv("LRT_ASYNC_ARGMAX_READ");
        value != nullptr && value[0] >= '0' && value[0] <= '3' &&
        value[1] == '\0') {
      argmax_read_mode = static_cast<ArgMaxReadMode>(value[0] - '0');
      return;
    }
    // Spinning with flushes cuts the decode step by ~30% on Mali-G715 (Pixel
    // 9: 95 -> 63 ms per token): the host enqueues the next step at full CPU
    // clock (~3 ms instead of ~23 ms). Within noise on Adreno 830 / 840 and
    // PowerVR CXTP, where the blocking read saves the CPU the spinning.
    argmax_read_mode = env.device().GetInfo().IsMali()
                           ? ArgMaxReadMode::kPollFlush
                           : ArgMaxReadMode::kBlocking;
  }

  // Reads the INT32 results of the GPU argmax kernel once the queue runs it.
  absl::Status ReadArgMaxResults(bool decode_step,
                                 absl::Span<int32_t> best_indices) {
    if (best_indices.empty()) return absl::OkStatus();
    if (best_indices.size() > static_cast<size_t>(argmax_buffer_rows)) {
      return absl::InvalidArgumentError(
          absl::StrCat("ArgMax read of ", best_indices.size(),
                       " rows exceeds buffer capacity ", argmax_buffer_rows));
    }
    const size_t bytes = best_indices.size() * sizeof(int32_t);
    if (argmax_read_mode == ArgMaxReadMode::kBlocking) {
      return env.queue()->EnqueueReadBuffer(argmax_buffer.GetMemoryPtr(), bytes,
                                            best_indices.data(),
                                            /*async=*/false);
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const ml_drift::cl::CLEvent event,
        EnqueueArgMaxRead(best_indices.data(),
                          static_cast<int>(best_indices.size())));
    absl::Status status = WaitForRead(event, decode_step);
    if (!status.ok()) {
      // The failed read may still write `best_indices`, which can be on the
      // caller's stack: finish the queue before returning. No deferred step
      // waits for its token inputs here (`Run` drains them first).
      env.queue()->WaitForCompletion().IgnoreError();
    }
    return status;
  }

  // Enqueues a non-blocking read of the GPU argmax result into `dst`.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  absl::StatusOr<ml_drift::cl::CLEvent> EnqueueArgMaxRead(int32_t* dst,
                                                          int num_rows = 1) {
    if (num_rows <= 0 || num_rows > argmax_buffer_rows) {
      return absl::InvalidArgumentError(
          absl::StrCat("ArgMax read of ", num_rows,
                       " rows exceeds buffer capacity ", argmax_buffer_rows));
    }
    cl_event read_event = nullptr;
    const cl_int err = ml_drift::cl::clEnqueueReadBuffer(
        env.queue()->queue(), argmax_buffer.GetMemoryPtr(), CL_FALSE,
        /*offset=*/0, static_cast<size_t>(num_rows) * sizeof(int32_t), dst,
        /*num_events_in_wait_list=*/0, /*event_wait_list=*/nullptr,
        &read_event);
    if (err != CL_SUCCESS) {
      return absl::UnknownError(
          absl::StrCat("Failed to read the GPU argmax result: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
    return ml_drift::cl::CLEvent(read_event);
  }

  absl::Status RunGpuTopK(const ml_drift::cl::Tensor& logits, int k,
                          bool decode_step, ForwardOutputs* outputs) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const int index, EnqueueGpuTopK(logits, k));
    outputs->top_k_logits.resize(k);
    std::vector<int32_t> raw_tokens(k);
    absl::StatusOr<ml_drift::cl::CLEvent> event = EnqueueTopKRead(
        index, k, outputs->top_k_logits.data(), raw_tokens.data());
    if (!event.ok()) {
      // The read of the values may already be queued: wait before
      // `outputs->top_k_logits` or `raw_tokens` can go out of scope.
      env.queue()->WaitForCompletion().IgnoreError();
      return event.status();
    }
    absl::Status status = WaitForRead(*event, decode_step);
    if (!status.ok()) {
      // Wait before `raw_tokens` goes out of scope while a read is in flight.
      env.queue()->WaitForCompletion().IgnoreError();
      return status;
    }
    outputs->top_k_tokens.assign(raw_tokens.begin(), raw_tokens.end());
    return absl::OkStatus();
  }

  // Waits for the read `event` of the queue as `argmax_read_mode` says (a
  // blocking wait in place of a blocking read for `kBlocking`). Only decode
  // steps (`decode_step`) spin on the result: longer passes (e.g. a prefill)
  // wait for it in the driver instead of spinning a CPU core for the whole
  // pass. On errors, the read may still be queued and write its destination
  // later: the caller keeps the destination alive until the queue drains. The
  // queue is not finished here: with deferred steps, the next step waits
  // behind its user event, and so would the finish.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  absl::Status WaitForRead(const ml_drift::cl::CLEvent& event,
                           bool decode_step) {
    cl_command_queue queue = env.queue()->queue();
    cl_event read_event = event.event();
    ArgMaxReadMode mode = argmax_read_mode;
    if (!decode_step &&
        (mode == ArgMaxReadMode::kPoll || mode == ArgMaxReadMode::kPollFlush)) {
      mode = ArgMaxReadMode::kEventWait;
    }
    const auto read_error = [](absl::string_view what, cl_int error) {
      return absl::UnknownError(
          absl::StrCat(what, ": ", ml_drift::cl::CLErrorCodeToString(error)));
    };
    const bool flush_every_poll = mode == ArgMaxReadMode::kPollFlush;
    if (!flush_every_poll) ml_drift::cl::clFlush(queue);
    if (mode == ArgMaxReadMode::kEventWait ||
        mode == ArgMaxReadMode::kBlocking) {
      const cl_int wait_err = ml_drift::cl::clWaitForEvents(1, &read_event);
      if (wait_err != CL_SUCCESS) {
        return read_error("Waiting for the GPU argmax result failed", wait_err);
      }
      return absl::OkStatus();
    }
    // Spins on the event instead of sleeping in the driver: the blocking
    // waits wake up late and let the CPU clock down between tokens.
    while (true) {
      if (flush_every_poll) ml_drift::cl::clFlush(queue);
      cl_int status = CL_QUEUED;
      const cl_int info_err = ml_drift::cl::clGetEventInfo(
          read_event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status),
          &status, /*param_value_size_ret=*/nullptr);
      if (info_err != CL_SUCCESS || status < 0) {
        return read_error("Reading the GPU argmax result failed",
                          info_err != CL_SUCCESS ? info_err : status);
      }
      if (status == CL_COMPLETE) return absl::OkStatus();
    }
  }

  // A state tensor of the float type of `precision`, or INT8 with `int8`
  // (with the storage type that the runner gives INT8 graph inputs).
  ml_drift::TensorDescriptor MakeDesc(const ml_drift::BHWC& shape,
                                      bool int8 = false) const {
    const ml_drift::GpuInfo& gpu_info = env.device().GetInfo();
    const ml_drift::TensorStorageType storage_type =
        ml_drift::cl::GetFastestStorageType(gpu_info);
    const ml_drift::DataType data_type =
        int8 ? ml_drift::DataType::kInt8
             : ml_drift::DeduceDataTypeFromPrecision(precision);
    ml_drift::TensorDescriptor desc(data_type, storage_type,
                                    ml_drift::Layout::kHWC);
    if (int8) desc.UpdateToSupportedStorageType(gpu_info, shape).IgnoreError();
    desc.SetBHWCShape(shape);
    desc.UpdateToSupportedStorageType(gpu_info, desc.GetBHWDCShape())
        .IgnoreError();
    return desc;
  }

  absl::Status EnsureConvRecurrentAllocated(const DecoderLayout& layout) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureEnv());
    if (conv_recurrent_allocated) {
      if (num_layers == layout.num_layers()) {
        return absl::OkStatus();
      }
      return absl::FailedPreconditionError(absl::StrCat(
          "MlDriftDeviceState::EnsureConvRecurrentAllocated: cannot reallocate "
          "GPU state tensors from num_layers=",
          num_layers, " to num_layers=", layout.num_layers(),
          " because existing compiled ForwardPasses hold pointers to the "
          "allocated cl::Tensor objects."));
    }
    num_layers = layout.num_layers();
    conv_states.clear();
    recurrent_states.clear();
    conv_states.resize(num_layers);
    recurrent_states.resize(num_layers);

    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone() || spec.kind == LayerStateKind::kKvCache) continue;
      const ml_drift::TensorDescriptor conv_desc = MakeDesc(ml_drift::BHWC(
          1, 1, spec.conv_state_shape[0], spec.conv_state_shape[1]));
      LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensor(
          env.context(), conv_desc, &conv_states[l]));
      LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, conv_states[l]));
      if (spec.kind == LayerStateKind::kConvRecurrent) {
        const ml_drift::TensorDescriptor rec_desc = MakeDesc(ml_drift::BHWC(
            1, spec.recurrent_state_shape[0], spec.recurrent_state_shape[1],
            spec.recurrent_state_shape[2]));
        LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensor(
            env.context(), rec_desc, &recurrent_states[l]));
        LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, recurrent_states[l]));
      }
    }
    conv_recurrent_allocated = true;
    return env.queue()->WaitForCompletion();
  }

  absl::Status EnsureAllocated(const DecoderLayout& layout,
                               int target_max_seq_len) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureConvRecurrentAllocated(layout));
    if (target_max_seq_len <= 0) {
      return absl::OkStatus();
    }
    if (max_seq_len == target_max_seq_len &&
        num_layers == layout.num_layers()) {
      return absl::OkStatus();
    }
    if (max_seq_len != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "MlDriftDeviceState::EnsureAllocated: cannot reallocate GPU state "
          "tensors from (max_seq_len=",
          max_seq_len, ", num_layers=", num_layers, ") to (max_seq_len=",
          target_max_seq_len, ", num_layers=", layout.num_layers(),
          ") because existing compiled ForwardPasses hold pointers to the "
          "allocated cl::Tensor objects."));
    }
    max_seq_len = target_max_seq_len;
    key_caches.clear();
    value_caches.clear();
    key_caches.resize(num_layers);
    value_caches.resize(num_layers);

    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.kind != LayerStateKind::kKvCache) continue;
      const int cap_l = spec.EffectiveCacheLen(max_seq_len);
      const ml_drift::TensorDescriptor k_desc =
          MakeDesc(ml_drift::BHWC(1, spec.num_kv_heads, cap_l, spec.head_dim),
                   spec.int8_kv_cache);
      const ml_drift::TensorDescriptor v_desc = MakeDesc(
          ml_drift::BHWC(1, spec.EffectiveValueNumKvHeads(), cap_l,
                         spec.head_dim),
          spec.int8_kv_cache);
      LRT_TENSOR_RETURN_IF_ERROR(
          ml_drift::cl::CreateTensor(env.context(), k_desc, &key_caches[l]));
      LRT_TENSOR_RETURN_IF_ERROR(
          ml_drift::cl::CreateTensor(env.context(), v_desc, &value_caches[l]));
      LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, key_caches[l]));
      LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, value_caches[l]));
    }
    return env.queue()->WaitForCompletion();
  }

  absl::Status Reset(const DecoderLayout& layout, int target_max_seq_len) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureAllocated(layout, target_max_seq_len));
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        if (max_seq_len > 0) {
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, key_caches[l]));
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, value_caches[l]));
        }
      } else {
        LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, conv_states[l]));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, recurrent_states[l]));
        }
      }
    }
    return absl::OkStatus();
  }
};

namespace {

class MlDriftLayoutForwardPass : public ForwardPass {
 public:
  MlDriftLayoutForwardPass(DecoderLayout layout,
                           ForwardGraph<MlDriftMixinTag> graph,
                           std::unique_ptr<Runner> runner,
                           std::shared_ptr<MlDriftDeviceState> state,
                           bool has_bound_device_state,
                           std::vector<bool> in_graph_kv_writes)
      : layout_(std::move(layout)),
        graph_(std::move(graph)),
        runner_(std::move(runner)),
        state_(std::move(state)),
        has_bound_device_state_(has_bound_device_state),
        in_graph_kv_writes_(std::move(in_graph_kv_writes)) {}

  std::string PerformanceReportJson() const override {
    std::string json = runner_->CollectedPerformanceReportJson();
    if (json.empty()) return json;
    const auto& gpu = state_->env.device().GetInfo();
    const auto& cl = gpu.opencl_info;
    if (cl.device_name.empty() || cl.driver_version.empty()) return json;
    // Include the actual execution precision and storage, not just CLI flags.
    const std::string capability = absl::StrCat(
        gpu.GetComputeUnitsCount(), ":", gpu.GetMaxWorkGroupTotalSize(), ":",
        static_cast<int>(state_->precision), ":",
        static_cast<int>(MlDriftClBackend::GetStorageTypeForBuilder(
            state_->env, /*env_initialized=*/true)));
    const uint64_t device =
        WeightCacheIdentifier(cl.vendor_name, cl.device_name, capability);
    const uint64_t driver = WeightCacheIdentifier(
        "opencl", cl.driver_version, cl.platform_version);
    json.insert(1, absl::StrCat("\"tuning_device\":\"opencl:", device, ":",
                                driver, "\","));
    return json;
  }

  absl::Status InitPointers() {
    if (const char* env = std::getenv("LRT_KV_COPY_KERNEL"); env != nullptr) {
      kv_copy_kernel_ = std::string_view(env) != "0";
    } else {
      kv_copy_kernel_ = state_->env.device().GetInfo().IsMali();
    }
    const size_t num_head = static_cast<size_t>(layout_.NumHeadInputs());
    if (graph_.input_handles.size() < num_head) {
      return absl::InvalidArgumentError(absl::StrCat(
          "InitPointers: expected at least ", num_head,
          " head input handles, got ", graph_.input_handles.size()));
    }
    in_head_.resize(num_head, nullptr);
    head_f32_scratch_.resize(num_head);
    head_f16_scratch_.resize(num_head);
    for (size_t i = 0; i < num_head; ++i) {
      absl::StatusOr<ml_drift::cl::Tensor*> t = runner_->GetBackendTensor(
          std::string(graph_.input_handles[i].GetName()));
      if (!t.ok()) {
        if (absl::IsNotFound(t.status())) continue;
        return t.status();
      }
      int64_t expected_elems = 1;
      for (const int dim : graph_.input_handles[i].GetShape()) {
        if (dim < 0 ||
            (dim > 0 &&
             expected_elems > std::numeric_limits<int64_t>::max() / dim)) {
          return absl::InvalidArgumentError(
              absl::StrCat("InitPointers: invalid shape for head input ",
                           graph_.input_handles[i].GetName()));
        }
        expected_elems *= dim;
      }
      const ml_drift::BHWDC bhwc = (*t)->GetDescriptor().GetBHWDCShape();
      if (bhwc.b < 0 || bhwc.h < 0 || bhwc.w < 0 || bhwc.d < 0 || bhwc.c < 0 ||
          bhwc.DimensionsProduct() != expected_elems) {
        return absl::InvalidArgumentError(absl::StrCat(
            "InitPointers: compiled shape of ",
            graph_.input_handles[i].GetName(), " does not match layout"));
      }
      in_head_[i] = *t;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(out_logits_,
                                runner_->GetBackendTensor("logits"));
    if (graph_.kv_write_pos.GetStatus().ok()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(in_kv_write_pos_,
                                  runner_->GetBackendTensor("kv_write_pos"));
      // `kv_write_pos_host_` holds exactly these 4 INT32 values.
      if (in_kv_write_pos_->GetDataType() != ml_drift::DataType::kInt32 ||
          in_kv_write_pos_->GetDescriptor().GetBHWDCShape() !=
              ml_drift::BHWDC(1, 1, 1, 1, 4)) {
        return absl::InvalidArgumentError(
            "kv_write_pos must be an INT32 [1, 1, 1, 4] tensor");
      }
    }
    const int num_layers = layout_.num_layers();
    out_key_or_conv_.resize(num_layers, nullptr);
    out_val_or_rec_.resize(num_layers, nullptr);
    in_key_or_conv_.resize(num_layers, nullptr);
    in_val_or_rec_.resize(num_layers, nullptr);
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        const bool in_graph_kv =
            l < static_cast<int>(in_graph_kv_writes_.size()) &&
            in_graph_kv_writes_[l];
        if (!in_graph_kv) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              out_key_or_conv_[l],
              runner_->GetBackendTensor(absl::StrCat("key_", l)));
          LRT_TENSOR_ASSIGN_OR_RETURN(
              out_val_or_rec_[l],
              runner_->GetBackendTensor(absl::StrCat("value_", l)));
        }
        if (graph_.cache_len > 0) {
          if (absl::StatusOr<ml_drift::cl::Tensor*> k_in =
                  runner_->GetBackendTensor(absl::StrCat("key_cache_", l));
              k_in.ok()) {
            in_key_or_conv_[l] = *k_in;
          } else if (!absl::IsNotFound(k_in.status())) {
            return k_in.status();
          }
          if (absl::StatusOr<ml_drift::cl::Tensor*> v_in =
                  runner_->GetBackendTensor(absl::StrCat("value_cache_", l));
              v_in.ok()) {
            in_val_or_rec_[l] = *v_in;
          } else if (!absl::IsNotFound(v_in.status())) {
            return v_in.status();
          }
        }
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            out_key_or_conv_[l],
            runner_->GetBackendTensor(absl::StrCat("conv_state_", l)));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              out_val_or_rec_[l],
              runner_->GetBackendTensor(absl::StrCat("recurrent_state_", l)));
        }
        if (graph_.cache_len > 0) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              in_key_or_conv_[l],
              runner_->GetBackendTensor(absl::StrCat("conv_state_in_", l)));
          if (spec.kind == LayerStateKind::kConvRecurrent) {
            LRT_TENSOR_ASSIGN_OR_RETURN(
                in_val_or_rec_[l], runner_->GetBackendTensor(
                                       absl::StrCat("recurrent_state_in_", l)));
          }
        }
      }
    }
    InitDeferredSteps();
    return absl::OkStatus();
  }

  void ReleaseCompileTemporaries() {
    DetachCompiledGraphProducers(graph_.output_handles);
    if (runner_ != nullptr) {
      runner_->ReleaseCompileTemporaries(
          /*keep_io_lookup=*/!has_bound_device_state_);
    }
  }

  // Writes the new keys / values (or conv / recurrent states) of the pass's
  // tokens, starting at `start_pos`, into the device sequence state.
  absl::Status UpdateDeviceState(int start_pos) {
    for (int l = 0; l < layout_.num_layers(); ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        // The graph wrote them into the caches.
        if (in_graph_kv_writes_[l]) continue;
        if (graph_.seq_len == 1 && kv_copy_kernel_) {
          const int cap = state_->key_caches[l].Width();
          const int slot = spec.sliding_window > 0
                               ? spec.RingBufferSlot(start_pos, cap)
                               : start_pos;
          absl::Status s = state_->CopyKvTokenWithKernel(
              *out_key_or_conv_[l], state_->key_caches[l], slot);
          if (s.ok()) {
            LRT_TENSOR_RETURN_IF_ERROR(state_->CopyKvTokenWithKernel(
                *out_val_or_rec_[l], state_->value_caches[l], slot));
            continue;
          }
          if (!absl::IsUnimplemented(s)) return s;
        }
        LRT_TENSOR_RETURN_IF_ERROR(CopyKvSliceToGpuCache(
            state_->env, spec, *out_key_or_conv_[l], state_->key_caches[l],
            start_pos, graph_.seq_len));
        LRT_TENSOR_RETURN_IF_ERROR(CopyKvSliceToGpuCache(
            state_->env, spec, *out_val_or_rec_[l], state_->value_caches[l],
            start_pos, graph_.seq_len));
      } else {
        LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
            state_->env, *out_key_or_conv_[l], state_->conv_states[l]));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
              state_->env, *out_val_or_rec_[l], state_->recurrent_states[l]));
        }
      }
    }
    return absl::OkStatus();
  }

  ~MlDriftLayoutForwardPass() override {
    if (absl::Status s = DrainDeferredSteps(); !s.ok()) {
      ABSL_LOG(ERROR) << "Draining the deferred decode steps failed: " << s;
    }
  }

  // Decode passes on the device state with a GPU argmax, unless
  // `LRT_PIPELINED_DECODE=0`.
  bool SupportsDeferredSteps() const override {
    return deferred_steps_supported_;
  }

  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  absl::StatusOr<int64_t> EnqueueDeferredStep(
      const ForwardInputs& inputs) override {
    ScopedWindowsPerfCoreHint perf_hint(state_ != nullptr &&
                                        state_->prefer_performance_cores);
    if (!deferred_steps_supported_) {
      return absl::UnimplementedError("This pass has no deferred steps");
    }
    if (next_step_id_ - next_wait_id_ >= kMaxDeferredSteps) {
      return absl::FailedPreconditionError(absl::StrCat(
          "More than ", kMaxDeferredSteps, " deferred steps in flight"));
    }
    if (inputs.sample_top_k < 0 || inputs.sample_top_k > MaxDeferredTopK() ||
        inputs.sample_top_k >= layout_.vocab_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported top-k of a deferred step: ", inputs.sample_top_k));
    }
    DeferredStep& step = steps_[next_step_id_ % steps_.size()];
    // The token inputs are written later; FlattenInputs checks the others.
    ForwardInputs flat_inputs = inputs;
    flat_inputs.embedded_input = zero_token_inputs_[0];
    if (layout_.HasPerLayerInputs()) {
      flat_inputs.per_layer_inputs = zero_token_inputs_[1];
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::vector<absl::Span<const float>> flat_head,
        FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, flat_inputs));
    ml_drift::cl::CLCommandQueue* queue = state_->env.queue();
    // If an error occurs before `next_step_id_++` registers this step with
    // `DrainDeferredSteps()`, drain any already-queued async uploads so they
    // cannot read `step.*` host buffers after reuse or destruction. An earlier
    // step that still waits for its token inputs is drained with them (it then
    // runs on stale ones): the queue never finishes behind its user event.
    absl::Cleanup drain_pre_register = [this, queue] {
      if (next_provide_id_ != next_step_id_) {
        DrainDeferredSteps().IgnoreError();
      } else {
        queue->WaitForCompletion().IgnoreError();
      }
    };
    // In queue order after the previous step, which has read these inputs by
    // then; the step owns copies of the host data until it completes.
    for (size_t i = 0; i < in_head_.size(); ++i) {
      // ML Drift prunes head inputs that the pass does not read.
      if (IsTokenInput(i) || in_head_[i] == nullptr) continue;
      step.head[i].assign(flat_head[i].begin(), flat_head[i].end());
      LRT_TENSOR_RETURN_IF_ERROR(
          UploadFloatInput(queue, *in_head_[i], step.head[i], &step.f32[i],
                           &step.f16[i], /*async=*/true));
    }
    if (in_kv_write_pos_ != nullptr) {
      step.kv_write_pos = {inputs.start_pos, 0, 0, 0};
      LRT_TENSOR_RETURN_IF_ERROR(in_kv_write_pos_->WriteData(
          step.kv_write_pos.data(), queue, /*async=*/true));
    }
    // The rest of the step waits for `ProvideStepTokenInputs`.
    cl_int err = CL_SUCCESS;
    step.user_event =
        ml_drift::cl::clCreateUserEvent(state_->env.context().context(), &err);
    if (err != CL_SUCCESS || step.user_event == nullptr) {
      step.user_event = nullptr;
      return absl::InternalError(
          absl::StrCat("clCreateUserEvent failed: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
    step.id = next_step_id_++;
    std::move(drain_pre_register).Cancel();
    err = ml_drift::cl::clEnqueueBarrierWithWaitList(
        queue->queue(), 1, &step.user_event, /*event=*/nullptr);
    if (err != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("clEnqueueBarrierWithWaitList failed: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
    LRT_TENSOR_RETURN_IF_ERROR(runner_->Enqueue());
    // `env.queue()` is an in-order queue and `key_caches`/`value_caches` are
    // single-buffered in place: this only enqueues the KV writes for
    // `inputs.start_pos` after `runner_->Enqueue()`, so the next step's
    // forward pass always reads the updated caches. `ProvideStepTokenInputs`
    // enforces `next_wait_id_ == id`, and `kMaxDeferredSteps == 2` caps
    // lookahead to at most 1 extra step (covered by `ring_buffer_spare_slot`).
    LRT_TENSOR_RETURN_IF_ERROR(UpdateDeviceState(inputs.start_pos));
    LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::cl::Tensor* argmax_source,
                                ArgMaxSource(/*enqueue_copy=*/true));
    step.top_k = inputs.sample_top_k;
    if (step.top_k > 0) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const int index, state_->EnqueueGpuTopK(*argmax_source, step.top_k));
      step.topk_values.resize(step.top_k);
      step.topk_tokens.resize(step.top_k);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          step.read_event,
          state_->EnqueueTopKRead(index, step.top_k, step.topk_values.data(),
                                  step.topk_tokens.data()));
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(state_->EnqueueGpuArgMax(*argmax_source));
      LRT_TENSOR_ASSIGN_OR_RETURN(step.read_event,
                                  state_->EnqueueArgMaxRead(&step.token));
    }
    ml_drift::cl::clFlush(queue->queue());
    return step.id;
  }

  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  absl::Status ProvideStepTokenInputs(
      int64_t id, absl::Span<const float> embedded_input,
      absl::Span<const float> per_layer_inputs) override {
    ScopedWindowsPerfCoreHint perf_hint(state_ != nullptr &&
                                        state_->prefer_performance_cores);
    if (id != next_provide_id_ || id >= next_step_id_) {
      return absl::FailedPreconditionError(
          absl::StrCat("Token inputs for deferred step ", id,
                       " out of order (next is ", next_provide_id_, ")"));
    }
    // The token inputs are written on the token queue right into the input
    // tensors, which only the previous (completed) steps and this (waiting)
    // one read.
    if (next_wait_id_ != id) {
      return absl::FailedPreconditionError(
          "Wait for the previous deferred step before providing the token "
          "inputs of the next one");
    }
    DeferredStep& step = steps_[id % steps_.size()];
    LRT_TENSOR_RETURN_IF_ERROR(state_->EnsureTokenQueue());
    absl::Status status = WriteTokenInput(0, embedded_input, step);
    if (status.ok() && layout_.HasPerLayerInputs()) {
      status = WriteTokenInput(in_head_.size() - 1, per_layer_inputs, step);
    }
    // Under OpenCL 1.2, explicitly finish `token_queue` before completing the
    // user event so the writes to `in_head_` are guaranteed visible to the
    // compute queue (`env.queue()`) across queues.
    if (const cl_int finish_err =
            ml_drift::cl::clFinish(state_->token_queue.queue());
        finish_err != CL_SUCCESS && status.ok()) {
      status = absl::InternalError(
          absl::StrCat("clFinish(token_queue) failed: ",
                       ml_drift::cl::CLErrorCodeToString(finish_err)));
    }
    // Released even on errors, so that the queue does not wait forever (the
    // step then runs on stale token inputs).
    LRT_TENSOR_RETURN_IF_ERROR(ReleaseStep(step));
    ++next_provide_id_;
    ml_drift::cl::clFlush(state_->env.queue()->queue());
    return status;
  }

  absl::StatusOr<int> WaitStepToken(int64_t id) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(DeferredStep * step, WaitStep(id, false));
    return static_cast<int>(step->token);
  }

  int MaxDeviceTopK() const override {
    return has_bound_device_state_ && state_ != nullptr &&
                   state_->SupportsGpuTopK()
               ? MlDriftDeviceState::kMaxTopK
               : 0;
  }

  int MaxDeferredTopK() const override {
    return deferred_steps_supported_ && state_->SupportsGpuTopK()
               ? MlDriftDeviceState::kMaxTopK
               : 0;
  }

  absl::Status WaitStepTopK(int64_t id, std::vector<float>* logits,
                            std::vector<int>* tokens) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(DeferredStep * step, WaitStep(id, true));
    logits->assign(step->topk_values.begin(), step->topk_values.end());
    tokens->assign(step->topk_tokens.begin(), step->topk_tokens.end());
    return absl::OkStatus();
  }

  absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
    ScopedWindowsPerfCoreHint perf_hint(state_ != nullptr &&
                                        state_->prefer_performance_cores);
    LRT_TENSOR_RETURN_IF_ERROR(DrainDeferredSteps());
    if (has_bound_device_state_) {
      // `CompileMlDriftLayoutPass` bound the persistent GPU state tensors to
      // this pass, so it always runs on the device state: the host path below
      // would overwrite those tensors with `SetInput`.
      if (!inputs.key_caches.empty() || !inputs.value_caches.empty() ||
          !inputs.conv_states.empty() || !inputs.recurrent_states.empty()) {
        return absl::FailedPreconditionError(
            "This ML Drift pass keeps the sequence state on the GPU; pass no "
            "host state (empty state vectors in ForwardInputs).");
      }
      // The new keys and values are written to the KV caches that
      // `ResetState` allocates.
      if (state_ == nullptr || state_->max_seq_len <= 0) {
        return absl::FailedPreconditionError(
            "The GPU sequence state is not allocated; call ResetState() "
            "before running this pass.");
      }
    } else {
      // The host state is float.
      for (const LayerStateSpec& spec : layout_.layers) {
        if (spec.IsKvCache() && spec.int8_kv_cache) {
          return absl::FailedPreconditionError(
              "INT8 KV caches are kept on the GPU; call ResetState() before "
              "running this pass.");
        }
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<absl::Span<const float>> flat,
          FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
      for (size_t i = 0; i < flat.size(); ++i) {
        const TensorHandle& placeholder = graph_.input_handles[i];
        const std::string name(placeholder.GetName());
        TensorHandle fed(TensorInit{
            .name = name,
            .type = Type::kFP32,
            .shape = placeholder.GetShape(),
            .buffer = std::vector<float>(flat[i].begin(), flat[i].end())});
        LRT_TENSOR_RETURN_IF_ERROR(runner_->SetInput(name, fed));
      }
      LRT_TENSOR_RETURN_IF_ERROR(runner_->Run());
      std::vector<std::vector<float>> results;
      results.reserve(graph_.output_handles.size());
      for (const TensorHandle& output : graph_.output_handles) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            std::vector<float> values,
            runner_->GetFloatOutput(std::string(output.GetName())));
        results.push_back(std::move(values));
      }
      return UnflattenOutputs(layout_, std::move(results));
    }

    const absl::Time t_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::vector<absl::Span<const float>> flat_head,
        FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
    for (size_t i = 0; i < in_head_.size(); ++i) {
      if (in_head_[i] == nullptr) continue;
      LRT_TENSOR_RETURN_IF_ERROR(
          UploadFloatInput(state_->env.queue(), *in_head_[i], flat_head[i],
                           &head_f32_scratch_[i], &head_f16_scratch_[i]));
    }

    const int num_layers = layout_.num_layers();
    if (graph_.cache_len > 0) {
      for (int l = 0; l < num_layers; ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (spec.IsNone()) continue;
        if (spec.kind == LayerStateKind::kKvCache) {
          if (in_key_or_conv_[l] != nullptr) {
            LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
                state_->env, state_->key_caches[l], *in_key_or_conv_[l]));
          }
          if (in_val_or_rec_[l] != nullptr) {
            LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
                state_->env, state_->value_caches[l], *in_val_or_rec_[l]));
          }
        } else {
          LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
              state_->env, state_->conv_states[l], *in_key_or_conv_[l]));
          if (spec.kind == LayerStateKind::kConvRecurrent) {
            LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
                state_->env, state_->recurrent_states[l], *in_val_or_rec_[l]));
          }
        }
      }
    }

    if (in_kv_write_pos_ != nullptr) {
      // The previous pass has completed (`Run` waits for its outputs), so
      // the asynchronous write may read `kv_write_pos_host_`.
      kv_write_pos_host_ = {inputs.start_pos, 0, 0, 0};
      LRT_TENSOR_RETURN_IF_ERROR(in_kv_write_pos_->WriteData(
          kv_write_pos_host_.data(), state_->env.queue(), /*async=*/true));
    }

    // `LRT_DECODE_TIMING=1`: logs the host time of the input uploads, of
    // enqueuing the graph and of the KV copies + readback, per 16 runs.
    const bool timing = std::getenv("LRT_DECODE_TIMING") != nullptr;
    const absl::Time t_enqueue = absl::Now();
    LRT_TENSOR_RETURN_IF_ERROR(runner_->Enqueue());
    const absl::Time t_enqueued = absl::Now();

    LRT_TENSOR_RETURN_IF_ERROR(UpdateDeviceState(inputs.start_pos));

    ForwardOutputs outputs;
    bool handled_on_device = false;
    if (!inputs.skip_logits) {
      // Prefix argmax with tail logits is not implemented on OpenCL: honor the
      // `ForwardInputs::sample_argmax_prefix_channels` fallback contract by
      // returning the full output tensor.
      const int logits_channels =
          out_logits_->GetDescriptor().GetBHWDCShape().c;
      const bool prefix_argmax_with_tail =
          inputs.sample_argmax_prefix_channels > 0 &&
          inputs.sample_argmax_prefix_channels < logits_channels;
      const bool sample_argmax_only =
          inputs.sample_argmax_only && !prefix_argmax_with_tail;
      if (sample_argmax_only && state_->CanRunGpuArgMax(*out_logits_)) {
        LRT_TENSOR_RETURN_IF_ERROR(state_->RunGpuArgMax(
            *out_logits_, /*decode_step=*/graph_.seq_len == 1,
            inputs.last_token_logits_only, &outputs));
        handled_on_device = true;
      } else if (sample_argmax_only &&
                 IsImageStorage(out_logits_->GetStorageType()) &&
                 state_->argmax_buffer.GetMemoryPtr() != nullptr) {
        if (absl::StatusOr<const ml_drift::cl::Tensor*> logits =
                state_->CopyImageLogitsToBuffer(*out_logits_);
            logits.ok()) {
          LRT_TENSOR_RETURN_IF_ERROR(state_->RunGpuArgMax(
              **logits, /*decode_step=*/graph_.seq_len == 1,
              inputs.last_token_logits_only, &outputs));
          handled_on_device = true;
        }
      } else if (inputs.sample_top_k > 0 &&
                 inputs.sample_top_k <= MaxDeviceTopK() &&
                 inputs.sample_top_k < layout_.vocab_size &&
                 out_logits_->GetDescriptor().GetBHWDCShape().w == 1 &&
                 out_logits_->GetDescriptor().GetBHWDCShape().b == 1 &&
                 out_logits_->GetDescriptor().GetBHWDCShape().h == 1 &&
                 out_logits_->GetDescriptor().GetBHWDCShape().d == 1) {
        const ml_drift::cl::Tensor* topk_source = nullptr;
        if (!IsImageStorage(out_logits_->GetStorageType()) &&
            state_->CanRunGpuArgMax(*out_logits_)) {
          topk_source = out_logits_;
        } else if (IsImageStorage(out_logits_->GetStorageType()) &&
                   state_->argmax_buffer.GetMemoryPtr() != nullptr) {
          if (absl::StatusOr<const ml_drift::cl::Tensor*> logits =
                  state_->CopyImageLogitsToBuffer(*out_logits_);
              logits.ok()) {
            topk_source = *logits;
          }
        }
        if (topk_source != nullptr) {
          LRT_TENSOR_RETURN_IF_ERROR(state_->RunGpuTopK(
              *topk_source, inputs.sample_top_k,
              /*decode_step=*/graph_.seq_len == 1, &outputs));
          handled_on_device = true;
        }
      }
      if (!handled_on_device) {
        LRT_TENSOR_RETURN_IF_ERROR(DownloadFloatOutput(
            state_->env, *out_logits_, inputs.last_token_logits_only,
            sample_argmax_only, &outputs, &logits_f32_scratch_,
            &logits_f16_scratch_));
      }
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(state_->env.queue()->WaitForCompletion());
    }
    const internal::ProfileMode profile_mode =
        profiled_ ? internal::ProfileMode::kOff
                  : internal::GetProfileModeFromEnv();
    if (profile_mode != internal::ProfileMode::kOff) {
      profiled_ = true;
      // Wait for `env.queue()` and re-upload `in_head_` / `in_kv_write_pos_`
      // before `Profile()` runs on `profiling_queue()`, because ML Drift's
      // memory manager may reuse input buffers for later internal tensors
      // during `Enqueue()`. Snapshot and restore all mutable externally-bound
      // state tensors so replay cannot corrupt subsequent steps.
      LRT_TENSOR_RETURN_IF_ERROR(state_->env.queue()->WaitForCompletion());
      for (size_t i = 0; i < in_head_.size(); ++i) {
        if (in_head_[i] == nullptr) continue;
        LRT_TENSOR_RETURN_IF_ERROR(
            UploadFloatInput(state_->env.queue(), *in_head_[i], flat_head[i],
                             &head_f32_scratch_[i], &head_f16_scratch_[i]));
      }
      if (in_kv_write_pos_ != nullptr) {
        LRT_TENSOR_RETURN_IF_ERROR(in_kv_write_pos_->WriteData(
            kv_write_pos_host_.data(), state_->env.queue(), /*async=*/false));
      }
      LRT_TENSOR_RETURN_IF_ERROR(state_->env.queue()->WaitForCompletion());
      std::vector<ml_drift::cl::Tensor*> mutable_tensors;
      if (has_bound_device_state_) {
        const internal::MutableProfileStates targets =
            internal::CollectMutableProfileStates(layout_, graph_.cache_len,
                                                  in_graph_kv_writes_);
        const auto add_if_allocated = [&](ml_drift::cl::Tensor* tensor) {
          if (tensor != nullptr &&
              tensor->GetMemoryPtrForWriting() != nullptr) {
            mutable_tensors.push_back(tensor);
          }
        };
        for (int l : targets.kv_layers) {
          if (l < static_cast<int>(state_->key_caches.size())) {
            add_if_allocated(&state_->key_caches[l]);
          }
          if (l < static_cast<int>(state_->value_caches.size())) {
            add_if_allocated(&state_->value_caches[l]);
          }
        }
        for (int l : targets.conv_layers) {
          if (l < static_cast<int>(state_->conv_states.size())) {
            add_if_allocated(&state_->conv_states[l]);
          }
        }
        for (int l : targets.recurrent_layers) {
          if (l < static_cast<int>(state_->recurrent_states.size())) {
            add_if_allocated(&state_->recurrent_states[l]);
          }
        }
      }
      std::vector<ml_drift::cl::Tensor> backups;
      LRT_TENSOR_RETURN_IF_ERROR(internal::RunProfileWithStateRestore(
          profile_mode, "ML Drift", graph_.seq_len, graph_.cache_len,
          [&]() -> absl::Status {
            if (mutable_tensors.empty()) return absl::OkStatus();
            backups.resize(mutable_tensors.size());
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensor(
                  state_->env.context(), mutable_tensors[i]->GetDescriptor(),
                  &backups[i]));
            }
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              if (absl::Status status = CopyGpuTensorFull(
                      state_->env, *mutable_tensors[i], backups[i]);
                  !status.ok()) {
                if (i > 0) {
                  state_->env.queue()->WaitForCompletion().IgnoreError();
                }
                return status;
              }
            }
            return state_->env.queue()->WaitForCompletion();
          },
          [&]() -> absl::Status {
            if (mutable_tensors.empty()) return absl::OkStatus();
            if (state_->env.profiling_queue() != nullptr) {
              LRT_TENSOR_RETURN_IF_ERROR(
                  state_->env.profiling_queue()->WaitForCompletion());
            }
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              if (absl::Status status = CopyGpuTensorFull(
                      state_->env, backups[i], *mutable_tensors[i]);
                  !status.ok()) {
                if (i > 0) {
                  state_->env.queue()->WaitForCompletion().IgnoreError();
                }
                return status;
              }
            }
            return state_->env.queue()->WaitForCompletion();
          },
          [&]() { return runner_->Profile(); }));
    }
    if (timing && !inputs.skip_logits) {
      LogDecodeTiming(t_start, t_enqueue, t_enqueued, handled_on_device);
    }
    return outputs;
  }

  // Releases every deferred step that still waits for its token inputs (it
  // then runs on stale ones) and waits for all of them.
  absl::Status DrainDeferredSteps() override {
    if (next_wait_id_ == next_step_id_) return absl::OkStatus();
    absl::Status status = absl::OkStatus();
    for (DeferredStep& step : steps_) {
      status.Update(ReleaseStep(step));
      step.read_event = ml_drift::cl::CLEvent();
    }
    next_provide_id_ = next_wait_id_ = next_step_id_;
    status.Update(state_->env.queue()->WaitForCompletion());
    return status;
  }

 private:
  // A decode step enqueued by `EnqueueDeferredStep`.
  struct DeferredStep {
    int64_t id = -1;
    // Completed by `ProvideStepTokenInputs`; the queue waits for it before
    // the step's graph.
    cl_event user_event = nullptr;
    // Read of the step's argmax token into `token`.
    ml_drift::cl::CLEvent read_event;
    int32_t token = -1;
    // `ForwardInputs::sample_top_k`, and the read top-k logits / tokens.
    int top_k = 0;
    std::vector<float> topk_values;
    std::vector<int32_t> topk_tokens;
    std::array<int32_t, 4> kv_write_pos = {0, 0, 0, 0};
    // Host data of the asynchronous input writes, per head input.
    std::vector<std::vector<float>> head;
    std::vector<std::vector<float>> f32;
    std::vector<std::vector<ml_drift::half>> f16;
    // Scratch of the (blocking) token input writes.
    std::vector<float> token_f32;
    std::vector<ml_drift::half> token_f16;
  };

  // Waits for the results of step `id`, the next one, of a top-k step when
  // `top_k`.
  absl::StatusOr<DeferredStep*> WaitStep(int64_t id, bool top_k) {
    if (id != next_wait_id_ || id >= next_provide_id_) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Waiting for deferred step ", id, " out of order (next is ",
          next_wait_id_, ", token inputs provided up to ", next_provide_id_ - 1,
          ")"));
    }
    DeferredStep& step = steps_[id % steps_.size()];
    if ((step.top_k > 0) != top_k) {
      return absl::FailedPreconditionError(top_k ? "Deferred step without top-k"
                                                 : "Deferred top-k step");
    }
    // Deferred steps are single-token decode steps. Advance `next_wait_id_`
    // only after `WaitForRead` succeeds so `DrainDeferredSteps()` still runs
    // `WaitForCompletion()` if waiting on the last queued step fails.
    LRT_TENSOR_RETURN_IF_ERROR(
        state_->WaitForRead(step.read_event, /*decode_step=*/true));
    step.read_event = ml_drift::cl::CLEvent();
    ++next_wait_id_;
    return &step;
  }

  // Whether head input `i` depends on the token (`embedded_input` and
  // `per_layer_inputs`).
  bool IsTokenInput(size_t i) const {
    return i == 0 || (layout_.HasPerLayerInputs() && i + 1 == in_head_.size());
  }

  // Blocking write of the token input `values` into head input `i` on the
  // token queue.
  absl::Status WriteTokenInput(size_t i, absl::Span<const float> values,
                               DeferredStep& step) {
    const size_t expected = zero_token_inputs_[i == 0 ? 0 : 1].size();
    if (values.size() != expected) {
      return absl::InvalidArgumentError(
          absl::StrCat("Deferred step token input ", i, " has ", values.size(),
                       " values, expected ", expected));
    }
    if (in_head_[i] == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrCat("Deferred step token input ", i, " is not bound"));
    }
    return UploadFloatInput(&state_->token_queue, *in_head_[i], values,
                            &step.token_f32, &step.token_f16,
                            /*async=*/false);
  }

  // Completes and releases the user event of `step`, if any.
  ABSL_ATTRIBUTE_NO_SANITIZE_CFI
  static absl::Status ReleaseStep(DeferredStep& step) {
    if (step.user_event == nullptr) return absl::OkStatus();
    const cl_int err =
        ml_drift::cl::clSetUserEventStatus(step.user_event, CL_COMPLETE);
    ml_drift::cl::clReleaseEvent(step.user_event);
    step.user_event = nullptr;
    if (err != CL_SUCCESS) {
      return absl::InternalError(
          absl::StrCat("clSetUserEventStatus failed: ",
                       ml_drift::cl::CLErrorCodeToString(err)));
    }
    return absl::OkStatus();
  }

  // The buffer tensor that the GPU argmax reads: the logits, or their buffer
  // copy for image logits (copied with `enqueue_copy`).
  absl::StatusOr<const ml_drift::cl::Tensor*> ArgMaxSource(bool enqueue_copy) {
    const ml_drift::BHWDC shape = out_logits_->GetDescriptor().GetBHWDCShape();
    const ml_drift::DataType type = out_logits_->GetDataType();
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 ||
        state_->argmax_buffer.GetMemoryPtr() == nullptr ||
        (type != ml_drift::DataType::kFloat16 &&
         type != ml_drift::DataType::kFloat32)) {
      return absl::UnimplementedError("No GPU argmax over these logits");
    }
    // Image buffers read as the underlying buffer.
    if (out_logits_->GetStorageType() == ml_drift::TensorStorageType::kBuffer ||
        out_logits_->GetStorageType() ==
            ml_drift::TensorStorageType::kImageBuffer) {
      return out_logits_;
    }
    if (IsImageStorage(out_logits_->GetStorageType())) {
      return state_->CopyImageLogitsToBuffer(*out_logits_, enqueue_copy);
    }
    return absl::UnimplementedError(
        absl::StrCat("No GPU argmax over logits of storage type ",
                     ml_drift::ToString(out_logits_->GetStorageType())));
  }

  // Sets up the deferred steps of single-token passes on the device state.
  void InitDeferredSteps() {
    const char* env = std::getenv("LRT_PIPELINED_DECODE");
    // On Mali, user-event barriers cost ~14-20 ms per decode step. On Intel
    // OpenCL (verified on Intel Arc B390 GPU, driver 32.0.101.8860), a
    // non-blocking clEnqueueReadBuffer enqueued behind an unsignaled
    // user-event clEnqueueBarrierWithWaitList on the same in-order queue can
    // return uninitialized argmax_buffer contents after clWaitForEvents even
    // though token_queue is finished before clSetUserEventStatus(CL_COMPLETE)
    // (OpenCL 1.2 driver ordering bug). Leave pipelined decode off by default
    // on both unless opted in via LRT_PIPELINED_DECODE=1.
    const auto& gpu_info = state_->env.device().GetInfo();
    const bool default_enabled = !gpu_info.IsMali() && !gpu_info.IsIntel();
    const bool enabled =
        env == nullptr ? default_enabled : std::string_view(env) != "0";
    if (!has_bound_device_state_ || graph_.seq_len != 1 ||
        graph_.cache_len <= 0) {
      return;
    }
    // Deferred steps write the token inputs directly, so they need both to be
    // bound (ML Drift prunes inputs that the pass does not read).
    if (in_head_.empty() || in_head_[0] == nullptr ||
        (layout_.HasPerLayerInputs() && in_head_.back() == nullptr)) {
      ABSL_LOG(INFO) << "Pipelined decode (deferred steps): off (unbound "
                        "token inputs)";
      return;
    }
    const bool has_cl_api =
        ml_drift::cl::clCreateUserEvent != nullptr &&
        ml_drift::cl::clSetUserEventStatus != nullptr &&
        ml_drift::cl::clEnqueueBarrierWithWaitList != nullptr;
    const absl::Status argmax = ArgMaxSource(/*enqueue_copy=*/false).status();
    deferred_steps_supported_ = enabled && has_cl_api && argmax.ok();
    ABSL_LOG(INFO) << "Pipelined decode (deferred steps): "
                   << (deferred_steps_supported_ ? "on" : "off")
                   << " (LRT_PIPELINED_DECODE " << (enabled ? "on" : "off")
                   << ", OpenCL 1.2 events " << has_cl_api
                   << ", GPU argmax: " << argmax << ")";
    if (!deferred_steps_supported_) return;
    zero_token_inputs_ = {
        std::vector<float>(layout_.hidden_size, 0.0f),
        std::vector<float>(layout_.TotalPerLayerInputDim(), 0.0f)};
    for (DeferredStep& step : steps_) {
      step.head.resize(in_head_.size());
      step.f32.resize(in_head_.size());
      step.f16.resize(in_head_.size());
    }
  }

  void LogDecodeTiming(absl::Time t_start, absl::Time t_enqueue,
                       absl::Time t_enqueued, bool gpu_argmax) {
    const absl::Time t_done = absl::Now();
    if (graph_.seq_len > 1) {
      ABSL_LOG(WARNING) << "LRT_DECODE_TIMING seq_len=" << graph_.seq_len
                        << " gpu_argmax=" << gpu_argmax << " upload_ms="
                        << absl::ToDoubleMilliseconds(t_enqueue - t_start)
                        << " enqueue_ms="
                        << absl::ToDoubleMilliseconds(t_enqueued - t_enqueue)
                        << " copies_readback_wait_ms="
                        << absl::ToDoubleMilliseconds(t_done - t_enqueued);
      return;
    }
    timing_upload_ += t_enqueue - t_start;
    timing_enqueue_ += t_enqueued - t_enqueue;
    timing_wait_ += t_done - t_enqueued;
    if (++timing_runs_ < 16) return;
    ABSL_LOG(WARNING) << "LRT_DECODE_TIMING seq_len=" << graph_.seq_len
                      << " gpu_argmax=" << gpu_argmax << " upload_ms="
                      << absl::ToDoubleMilliseconds(timing_upload_) / 16
                      << " enqueue_ms="
                      << absl::ToDoubleMilliseconds(timing_enqueue_) / 16
                      << " copies_readback_wait_ms="
                      << absl::ToDoubleMilliseconds(timing_wait_) / 16;
    timing_runs_ = 0;
    timing_upload_ = timing_enqueue_ = timing_wait_ = absl::ZeroDuration();
  }

  DecoderLayout layout_;
  ForwardGraph<MlDriftMixinTag> graph_;
  std::unique_ptr<Runner> runner_;
  std::shared_ptr<MlDriftDeviceState> state_;
  bool has_bound_device_state_ = false;
  // Per layer: the graph writes the new keys / values into the device caches
  // (`ForwardGraph::kv_write_pos`), so `UpdateDeviceState` skips them.
  std::vector<bool> in_graph_kv_writes_;
  ml_drift::cl::Tensor* in_kv_write_pos_ = nullptr;
  std::array<int32_t, 4> kv_write_pos_host_ = {0, 0, 0, 0};
  bool profiled_ = false;
  // Decode passes write their new keys / values into the KV caches with a
  // compute kernel instead of image / buffer-rect transfers: -10 to -13% per
  // decode token at a 1K context on Mali-G715, neutral on Adreno 840 and
  // PowerVR CXTP, so on by default on Mali only (`InitPointers`).
  // `LRT_KV_COPY_KERNEL=1` / `=0` forces it on / off.
  bool kv_copy_kernel_ = false;
  int timing_runs_ = 0;
  absl::Duration timing_upload_;
  absl::Duration timing_enqueue_;
  absl::Duration timing_wait_;
  // `DecoderLayout::NumHeadInputs()` entries each.
  std::vector<ml_drift::cl::Tensor*> in_head_;
  ml_drift::cl::Tensor* out_logits_ = nullptr;
  std::vector<ml_drift::cl::Tensor*> out_key_or_conv_;
  std::vector<ml_drift::cl::Tensor*> out_val_or_rec_;
  std::vector<ml_drift::cl::Tensor*> in_key_or_conv_;
  std::vector<ml_drift::cl::Tensor*> in_val_or_rec_;
  std::vector<std::vector<float>> head_f32_scratch_;
  std::vector<std::vector<ml_drift::half>> head_f16_scratch_;
  std::vector<float> logits_f32_scratch_;
  std::vector<ml_drift::half> logits_f16_scratch_;
  // Deferred steps (`EnqueueDeferredStep`), by id modulo the size.
  bool deferred_steps_supported_ = false;
  std::array<DeferredStep, kMaxDeferredSteps + 1> steps_;
  int64_t next_step_id_ = 0;
  int64_t next_provide_id_ = 0;
  int64_t next_wait_id_ = 0;
  // Zero `embedded_input` and `per_layer_inputs` for `FlattenInputs`.
  std::vector<std::vector<float>> zero_token_inputs_;
};

}  // namespace

namespace internal {

std::shared_ptr<MlDriftDeviceState> CreateMlDriftDeviceState(
    const MlDriftBackendOptions& options) {
  auto state = std::make_shared<MlDriftDeviceState>();
  const bool force_f32f16 = BoolFromEnv("LRT_F32F16").value_or(false);
  state->allow_8bit_convs = Allow8BitConvsFromEnv(options.allow_8bit_convs);
  state->convert_weights_on_gpu = options.convert_weights_on_gpu;
  state->prefer_performance_cores =
      BoolFromEnv("LRT_PREFER_PERF_CORES")
          .value_or(options.prefer_performance_cores);
  state->precision =
      options.use_fp16
          ? (force_f32f16 ? ml_drift::CalculationsPrecision::kF32F16
                          : ml_drift::CalculationsPrecision::kF16)
          : ml_drift::CalculationsPrecision::kF32;
  // Every pass compiles a freshly built graph with `shared_weights`, so the
  // host copies of fused weights can be dropped once they are uploaded.
  state->shared_weights.release_fused_host_buffers = true;
  state->program_cache_path = options.program_cache_path;
  state->weight_cache_path = options.weight_cache_path;
  state->weight_cache_model_token = options.weight_cache_model_token;
  return state;
}

void SetMlDriftPerformanceReporting(MlDriftDeviceState& state, bool enabled) {
  state.performance_reporting = enabled;
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI
absl::Status CheckMlDriftAvailable() {
  const absl::Status status = ml_drift::cl::LoadOpenCL();
  if (status.ok()) {
    cl_uint num_platforms = 0;
    const cl_int err =
        ml_drift::cl::clGetPlatformIDs(0, nullptr, &num_platforms);
    if (err == CL_SUCCESS && num_platforms > 0) return absl::OkStatus();
  }
  return absl::FailedPreconditionError(absl::StrCat(
      "The ml_drift backend needs an OpenCL GPU and this machine has none (",
      status.ok() ? "no OpenCL platforms found" : status.message(),
      "). Run on a GPU host, or exercise ML Drift through a remote GPU test."));
}

absl::Status ResetMlDriftDeviceState(const DecoderLayout& layout,
                                     int max_seq_len,
                                     MlDriftDeviceState* state) {
  return state->Reset(layout, max_seq_len);
}

absl::StatusOr<bool> TryCopyMlDriftDeviceConvRecurrentStates(
    MlDriftDeviceState* /*state*/,
    absl::Span<const std::pair<int, int>> /*src_to_dst_layers*/) {
  return false;
}

absl::Status PrepareMlDriftDeviceStateForCompile(const DecoderLayout& layout,
                                                 int cache_len,
                                                 MlDriftDeviceState* state) {
  return state->EnsureAllocated(layout, cache_len);
}

bool UseMlDriftKvCacheWrites(const DecoderLayout& layout, int seq_len,
                             int cache_len, const MlDriftDeviceState* state) {
  // Only passes that `CompileMlDriftLayoutPass` binds to the device state.
  if (seq_len <= 0 || cache_len <= 0 || state == nullptr ||
      !state->conv_recurrent_allocated ||
      state->num_layers != layout.num_layers() ||
      state->max_seq_len != cache_len) {
    return false;
  }
  if (const char* env = std::getenv("LRT_FUSED_KV_WRITE"); env != nullptr) {
    return std::string_view(env) != "0";
  }
  return true;
}

namespace {

// Binds the in-graph KV cache writes of a decode pass to the device KV caches:
// for every KV cache layer whose new keys / values the graph writes itself
// (`ForwardGraph::key_cache_writes` / `value_cache_writes`), the write outputs
// become the device caches (`MlDriftDeviceState::key_caches` /
// `value_caches`), so that the graph updates the GPU caches in place instead
// of `UpdateDeviceState` appending the new keys / values after the graph.
// Nothing is written to disk. Returns the layers that write in the graph.
absl::StatusOr<std::vector<bool>> BindInGraphKvCacheWrites(
    const DecoderLayout& layout, const ForwardGraph<MlDriftMixinTag>& graph,
    const Runner& runner, MlDriftDeviceState& state,
    ml_drift::ExternalTensorsInfo* external_tensors) {
  std::vector<bool> in_graph_kv_writes(layout.num_layers(), false);
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache() ||
        l >= static_cast<int>(graph.key_cache_writes.size()) ||
        l >= static_cast<int>(graph.value_cache_writes.size()) ||
        !graph.key_cache_writes[l].GetStatus().ok() ||
        !graph.value_cache_writes[l].GetStatus().ok()) {
      continue;
    }
    // A ring buffer needs the spare slot: the write lands before the
    // attention reads the cache.
    if (spec.sliding_window > 0 && !spec.ring_buffer_spare_slot) {
      return absl::InvalidArgumentError(
          absl::StrCat("Layer ", l,
                       " writes its ring-buffer KV cache in the graph without "
                       "LayerStateSpec::ring_buffer_spare_slot"));
    }
    bool compatible = true;
    // The descriptors that differ, for the warning below.
    std::string mismatches;
    for (const auto& [name, cache] :
         {std::pair<std::string, ml_drift::cl::Tensor*>{
              absl::StrCat("key_cache_write_", l), &state.key_caches[l]},
          {absl::StrCat("value_cache_write_", l), &state.value_caches[l]}}) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::TensorDescriptor desc,
                                  runner.GetTensorDescriptor(name));
      const ml_drift::TensorDescriptor& cache_desc = cache->GetDescriptor();
      if (desc.GetStorageType() == cache_desc.GetStorageType() &&
          desc.GetDataType() == cache_desc.GetDataType() &&
          desc.GetLayout() == cache_desc.GetLayout() &&
          desc.GetBHWDCShape() == cache_desc.GetBHWDCShape()) {
        continue;
      }
      compatible = false;
      absl::StrAppend(&mismatches, " ", name, " is [",
                      ml_drift::ToStringWithShape(desc),
                      "], the device cache is [",
                      ml_drift::ToStringWithShape(cache_desc), "].");
    }
    // The device caches are created with their own descriptors
    // (`EnsureAllocated`), while ML Drift picks the descriptors of the write
    // outputs for the pass. They can differ, e.g. when ML Drift stores the
    // writes in another storage type or layout on some GPUs, or when the
    // graph's cache length differs from the allocated caches. Binding them
    // anyway would make the kernels index the caches wrongly.
    if (!compatible) {
      // The writes then go to scratch tensors; `UpdateDeviceState` appends
      // the keys / values as usual.
      ABSL_LOG(WARNING) << "Layer " << l
                        << ": the in-graph KV cache writes do not match the "
                           "device caches; appending them after the graph."
                        << mismatches;
      continue;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const ml_drift::ValueId key_id,
        runner.GetTensorValueId(absl::StrCat("key_cache_write_", l)));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const ml_drift::ValueId value_id,
        runner.GetTensorValueId(absl::StrCat("value_cache_write_", l)));
    external_tensors->immutable_tensors[key_id] = &state.key_caches[l];
    external_tensors->immutable_tensors[value_id] = &state.value_caches[l];
    in_graph_kv_writes[l] = true;
  }
  return in_graph_kv_writes;
}

}  // namespace

absl::StatusOr<std::unique_ptr<ForwardPass>> CompileMlDriftLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftDeviceState> state) {
  // The KV caches the graph keeps as INT8 must be the INT8 device caches.
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache()) continue;
    for (const auto* list :
         {&graph.outputs.key_caches, &graph.outputs.value_caches,
          &graph.inputs.key_caches, &graph.inputs.value_caches}) {
      if (l < static_cast<int>(list->size()) && (*list)[l].GetStatus().ok() &&
          ((*list)[l].GetType() == Type::kI8) != spec.int8_kv_cache) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Layer ", l, " keys / values are ", ToString((*list)[l].GetType()),
            " but the layout's KV cache is ",
            spec.int8_kv_cache ? "INT8" : "float"));
      }
    }
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  state->MaybeOpenWeightCache();
  absl::Cleanup abort_weight_cache = [&] { state->AbortWeightCache(); };
  // The in-graph KV cache writes (`ForwardGraph::kv_write_pos`) follow the
  // inputs / outputs of `FlattenInputs` / `UnflattenOutputs`.
  std::vector<TensorHandle> runner_inputs = graph.input_handles;
  const bool has_kv_writes = graph.kv_write_pos.GetStatus().ok();
  const bool bind_device_state =
      state->conv_recurrent_allocated &&
      state->num_layers == layout.num_layers() &&
      (graph.cache_len == 0 ||
       (state->max_seq_len > 0 && graph.cache_len == state->max_seq_len));
  // `kv_write_pos` is only fed (and the writes only land in the KV caches) on
  // cached passes bound to the allocated device caches (see
  // `UseMlDriftKvCacheWrites`).
  if (has_kv_writes &&
      !(bind_device_state && graph.cache_len > 0 && graph.seq_len >= 1)) {
    return absl::InvalidArgumentError(
        "In-graph KV cache writes need a cached pass (seq_len >= 1) over the "
        "allocated device KV caches");
  }
  // Emit per-layer state outputs (and in-graph KV writes) in layer order
  // BEFORE `logits` so `GetExecutionPlan` lowers each layer's KV writes inside
  // that layer and frees fused QKV intermediates immediately.
  std::vector<TensorHandle> runner_outputs;
  runner_outputs.reserve(graph.output_handles.size() +
                         graph.key_cache_writes.size() +
                         graph.value_cache_writes.size());
  absl::flat_hash_map<std::string, TensorHandle> kv_write_by_out;
  absl::flat_hash_set<std::string> emitted_kv_writes;
  if (has_kv_writes) {
    for (int l = 0; l < layout.num_layers(); ++l) {
      if (l < static_cast<int>(graph.key_cache_writes.size()) &&
          graph.key_cache_writes[l].GetStatus().ok()) {
        kv_write_by_out.emplace(absl::StrCat("key_", l),
                                graph.key_cache_writes[l]);
      }
      if (l < static_cast<int>(graph.value_cache_writes.size()) &&
          graph.value_cache_writes[l].GetStatus().ok()) {
        kv_write_by_out.emplace(absl::StrCat("value_", l),
                                graph.value_cache_writes[l]);
      }
    }
  }
  const TensorHandle* logits_out = nullptr;
  for (const TensorHandle& out : graph.output_handles) {
    if (out.GetName() == "logits") {
      logits_out = &out;
      continue;
    }
    runner_outputs.push_back(out);
    if (auto it = kv_write_by_out.find(out.GetName());
        it != kv_write_by_out.end()) {
      runner_outputs.push_back(it->second);
      emitted_kv_writes.insert(std::string(it->second.GetName()));
    }
  }
  if (has_kv_writes) {
    runner_inputs.push_back(graph.kv_write_pos);
    for (const auto* list :
         {&graph.key_cache_writes, &graph.value_cache_writes}) {
      for (const TensorHandle& t : *list) {
        if (t.GetStatus().ok() && !emitted_kv_writes.contains(t.GetName())) {
          runner_outputs.push_back(t);
        }
      }
    }
  }
  if (logits_out != nullptr) {
    runner_outputs.push_back(*logits_out);
  }
  auto runner = std::make_unique<Runner>(
      std::move(runner_inputs), std::move(runner_outputs), state->precision,
      &state->env, &state->shared_weights, state->allow_8bit_convs);
  runner->SetConvertWeightsOnGpu(state->convert_weights_on_gpu);
  if (state->performance_reporting) {
    runner->EnablePerformanceReporting();
  }
  const absl::Time prepare_start = absl::Now();
  const size_t programs_before =
      state->env.program_cache() != nullptr
          ? state->env.program_cache()->GetProgramCount()
          : 0;
  LRT_TENSOR_RETURN_IF_ERROR(runner->Prepare());
  const absl::Duration prepare_time = absl::Now() - prepare_start;

  ml_drift::ExternalTensorsInfo external_tensors;
  if (bind_device_state) {
    auto bind_external = [&](const std::string& name,
                             ml_drift::cl::Tensor* tensor) -> absl::Status {
      absl::StatusOr<ml_drift::ValueId> id = runner->GetTensorValueId(name);
      if (!id.ok()) {
        if (absl::IsNotFound(id.status())) return absl::OkStatus();
        return id.status();
      }
      external_tensors.immutable_tensors[*id] = tensor;
      return absl::OkStatus();
    };
    for (int l = 0; l < layout.num_layers(); ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        if (graph.cache_len > 0) {
          LRT_TENSOR_RETURN_IF_ERROR(bind_external(
              absl::StrCat("key_cache_", l), &state->key_caches[l]));
          LRT_TENSOR_RETURN_IF_ERROR(bind_external(
              absl::StrCat("value_cache_", l), &state->value_caches[l]));
        }
      } else {
        if (graph.cache_len == 0) {
          LRT_TENSOR_RETURN_IF_ERROR(bind_external(
              absl::StrCat("conv_state_", l), &state->conv_states[l]));
          if (spec.kind == LayerStateKind::kConvRecurrent) {
            LRT_TENSOR_RETURN_IF_ERROR(
                bind_external(absl::StrCat("recurrent_state_", l),
                              &state->recurrent_states[l]));
          }
        } else {
          // Leave `conv_state_<l>` on an internal output tensor (matching
          // `seq_len > 1`) and copy it back in `UpdateDeviceState`. Aliasing
          // it to `conv_state_in_<l>` introduces write-after-read hazards when
          // `conv_state_<l>` is written before a consumer reads
          // `conv_state_in_<l>` (e.g. decomposed state outputs scheduled
          // before `logits`), and inter-workgroup data races when sibling
          // workgroups share a key head in a fused decode conv kernel.
          LRT_TENSOR_RETURN_IF_ERROR(bind_external(
              absl::StrCat("conv_state_in_", l), &state->conv_states[l]));
          if (spec.kind == LayerStateKind::kConvRecurrent) {
            LRT_TENSOR_RETURN_IF_ERROR(
                bind_external(absl::StrCat("recurrent_state_in_", l),
                              &state->recurrent_states[l]));
            LRT_TENSOR_RETURN_IF_ERROR(
                bind_external(absl::StrCat("recurrent_state_", l),
                              &state->recurrent_states[l]));
          }
        }
      }
    }
  }

  // Layers whose new keys / values the graph writes into the bound caches.
  std::vector<bool> in_graph_kv_writes(layout.num_layers(), false);
  // Checked above: only decode passes over the allocated caches write them
  // in the graph (`EnsureAllocated` allocates no KV caches for
  // `cache_len == 0`).
  if (has_kv_writes) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        in_graph_kv_writes,
        BindInGraphKvCacheWrites(layout, graph, *runner, *state,
                                 &external_tensors));
  }

  LRT_TENSOR_RETURN_IF_ERROR(runner->BuildModel(external_tensors));
  const size_t programs_after =
      state->env.program_cache() != nullptr
          ? state->env.program_cache()->GetProgramCount()
          : 0;
  // One line per compiled pass with the host time of every compile phase.
  ABSL_LOG(INFO) << "LRT_INIT_TIMING seq_len=" << graph.seq_len
                 << " cache_len=" << graph.cache_len
                 << " prepare_ms=" << absl::ToDoubleMilliseconds(prepare_time)
                 << " " << runner->CompileTimingString()
                 << " new_programs=" << (programs_after - programs_before)
                 << " in_graph_kv_writes="
                 << absl::c_count(in_graph_kv_writes, true) << " compile_ms="
                 << absl::ToDoubleMilliseconds(absl::Now() - prepare_start)
                 << " " << ProcessMemorySummary();
  state->MaybeSaveProgramCache();
  std::move(abort_weight_cache).Cancel();
  state->MaybeFinishWeightCache(absl::Now() - prepare_start);
  auto pass = std::make_unique<MlDriftLayoutForwardPass>(
      layout, std::move(graph), std::move(runner), std::move(state),
      bind_device_state, std::move(in_graph_kv_writes));
  LRT_TENSOR_RETURN_IF_ERROR(pass->InitPointers());
  pass->ReleaseCompileTemporaries();
  return pass;
}

bool SupportsParallelMlDriftCompile() { return false; }

absl::StatusOr<std::unique_ptr<PreparedMlDriftPass>> PrepareMlDriftLayoutPass(
    const DecoderLayout& /*layout*/, ForwardGraph<MlDriftMixinTag> /*graph*/,
    std::shared_ptr<MlDriftDeviceState> /*state*/) {
  return absl::UnimplementedError(
      "Two-phase parallel pass compilation is not supported on OpenCL");
}

absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>>
FinalizeMlDriftLayoutPasses(
    std::vector<std::unique_ptr<PreparedMlDriftPass>> /*prepared*/,
    std::shared_ptr<MlDriftDeviceState> /*state*/) {
  return absl::UnimplementedError(
      "Two-phase parallel pass compilation is not supported on OpenCL");
}

void AbortMlDriftWeightCache(MlDriftDeviceState* state) {
  if (state != nullptr) state->AbortWeightCache();
}

void BeginMlDriftCompileBatch(MlDriftDeviceState* state) {
  if (state == nullptr) return;
  state->defer_weight_cache_finish = true;
  state->deferred_weight_cache_insert_time = absl::ZeroDuration();
}

void EndMlDriftCompileBatch(MlDriftDeviceState* state) {
  if (state == nullptr || !state->defer_weight_cache_finish) return;
  state->defer_weight_cache_finish = false;
  // A failed pass already aborted the cache (`AbortWeightCache`), which makes
  // this a no-op.
  state->MaybeFinishWeightCache(state->deferred_weight_cache_insert_time);
}

size_t MlDriftWeightsCacheHits(const MlDriftDeviceState* state) {
  return state != nullptr ? state->shared_weights.cache_hits : 0;
}

size_t MlDriftWeightsCacheInserts(const MlDriftDeviceState* state) {
  return state != nullptr ? state->shared_weights.cache_misses : 0;
}

void MlDriftPreloadWeightCache(MlDriftDeviceState* state) {
  if (state == nullptr || state->weight_cache_path.empty() ||
      state->weight_cache_model_token.empty()) {
    return;
  }
  if (!state->EnsureEnv().ok()) return;
  state->MaybeOpenWeightCache();
}

bool MlDriftNeedsWeightCacheModelToken(const MlDriftDeviceState* state) {
  return state != nullptr && !state->weight_cache_path.empty() &&
         !state->weight_cache_opened && state->weight_cache_model_token.empty();
}

void EnsureMlDriftWeightCacheModelToken(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles,
    MlDriftDeviceState* state) {
  if (!MlDriftNeedsWeightCacheModelToken(state)) return;
  state->weight_cache_model_token =
      ml_drift_cache_internal::ResolveMlDriftWeightCacheModelToken(
          state->weight_cache_model_token, layout, output_handles);
}

bool MlDriftHasPreloadedWeight(const MlDriftDeviceState* state,
                               absl::string_view name) {
  if (state == nullptr) return false;
  if (state->preloaded_exact_names.contains(name)) return true;
  if (state->allow_preloaded_fused_stubs &&
      state->preloaded_fused_component_names.contains(name)) {
    return true;
  }
  return false;
}

void MlDriftSharePreloadedWeights(const MlDriftDeviceState* src,
                                  MlDriftDeviceState* dst,
                                  absl::string_view weight_name) {
  if (src == nullptr || dst == nullptr || src == dst || weight_name.empty()) {
    return;
  }
  if (src->precision != dst->precision ||
      src->allow_8bit_convs != dst->allow_8bit_convs) {
    return;
  }
  const std::string prefix = absl::StrCat(weight_name, ":");
  const std::string sum_i_name = absl::StrCat(weight_name, ".sum_i");
  auto matches = [&](absl::string_view key) {
    return key == weight_name || key == sum_i_name ||
           absl::StartsWith(key, prefix);
  };
  // Once `src` has compiled a pass, its uploaded descriptors are stripped of
  // their host bytes; copying them would make `dst` fail to compile. Share
  // atomically only when every matched descriptor still has backing bytes.
  std::vector<std::string> keys;
  for (const auto& [key, desc] : src->shared_weights.descriptors) {
    if (!matches(key)) continue;
    if (dst->shared_weights.descriptors.contains(key)) continue;
    if (desc.GetData().empty() &&
        !src->shared_weights.host_data.contains(key)) {
      return;
    }
    keys.push_back(key);
  }
  for (const std::string& key : keys) {
    dst->shared_weights.descriptors.emplace(
        key, src->shared_weights.descriptors.at(key));
    if (auto it = src->shared_weights.host_data.find(key);
        it != src->shared_weights.host_data.end()) {
      dst->shared_weights.host_data.insert_or_assign(key, it->second);
    }
    dst->persisted_weight_names.insert(key);
  }
  if (!keys.empty()) {
    dst->shared_weights.zero_copy_host_data =
        dst->shared_weights.zero_copy_host_data ||
        src->shared_weights.zero_copy_host_data;
    if (src->preloaded_exact_names.contains(weight_name)) {
      dst->preloaded_exact_names.emplace(weight_name);
    }
  }
}

bool MlDriftSupportsDeviceMaskAndRope() { return false; }

absl::StatusOr<std::vector<uint8_t>> ReadProgramCacheFileForTesting(
    const std::string& path) {
  return ReadProgramCacheFile(path);
}

absl::Status WriteProgramCacheFileForTesting(const std::string& path,
                                             absl::Span<const uint8_t> data) {
  return WriteProgramCacheFile(path, data);
}

absl::StatusOr<ForwardOutputs> RunGpuArgMaxForTesting(
    MlDriftDeviceState* state, absl::Span<const float> logits, int rows,
    int channels, bool texture2d, bool cc4_layout, bool fp16,
    bool last_token_logits_only) {
  if (state == nullptr) {
    return absl::InvalidArgumentError("MlDriftDeviceState is null");
  }
  if (rows <= 0 || channels <= 0 ||
      logits.size() != static_cast<size_t>(rows) * channels) {
    return absl::InvalidArgumentError("Invalid logits shape for GPU argmax");
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  if (fp16 &&
      !state->env.IsSupported(ml_drift::CalculationsPrecision::kF32F16)) {
    return absl::FailedPreconditionError(
        "The OpenCL device does not support cl_khr_fp16");
  }
  const ml_drift::DataType dtype =
      fp16 ? ml_drift::DataType::kFloat16 : ml_drift::DataType::kFloat32;
  ml_drift::TensorDescriptor desc =
      texture2d
          ? ml_drift::TensorDescriptor(
                dtype, ml_drift::TensorStorageType::kTexture2D,
                ml_drift::Layout::kBHWC,
                cc4_layout ? ml_drift::TensorDescriptor::PhysicalLayout2D::
                                 kXisCC4YisDHWB
                           : ml_drift::TensorDescriptor::PhysicalLayout2D::
                                 kXisWBDC4YisHC)
          : ml_drift::TensorDescriptor(
                dtype, ml_drift::TensorStorageType::kBuffer,
                ml_drift::Layout::kBHWC,
                cc4_layout
                    ? ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4
                    : ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  desc.SetBHWCShape(ml_drift::BHWC(1, 1, rows, channels));
  desc.UploadData(logits.data());
  ml_drift::cl::Tensor gpu_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(
      ml_drift::cl::CreateTensor(state->env.context(), desc, &gpu_tensor));
  ForwardOutputs outputs;
  LRT_TENSOR_RETURN_IF_ERROR(state->RunGpuArgMax(
      gpu_tensor, /*decode_step=*/rows == 1, last_token_logits_only, &outputs));
  return outputs;
}

absl::Status RunGpuTopKForTesting(MlDriftDeviceState* state,
                                  absl::Span<const float> logits, int k,
                                  bool fp16, std::vector<float>* top_values,
                                  std::vector<int>* top_tokens) {
  if (state == nullptr || top_values == nullptr || top_tokens == nullptr) {
    return absl::InvalidArgumentError("Null argument to RunGpuTopKForTesting");
  }
  if (logits.empty()) {
    return absl::InvalidArgumentError("Logits must not be empty");
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  if (fp16 &&
      !state->env.IsSupported(ml_drift::CalculationsPrecision::kF32F16)) {
    return absl::FailedPreconditionError(
        "The OpenCL device does not support cl_khr_fp16");
  }
  const ml_drift::DataType dtype =
      fp16 ? ml_drift::DataType::kFloat16 : ml_drift::DataType::kFloat32;
  ml_drift::TensorDescriptor desc(
      dtype, ml_drift::TensorStorageType::kBuffer, ml_drift::Layout::kBHWC,
      ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, static_cast<int>(logits.size())));
  desc.UploadData(logits.data());
  ml_drift::cl::Tensor gpu_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(
      ml_drift::cl::CreateTensor(state->env.context(), desc, &gpu_tensor));
  LRT_TENSOR_ASSIGN_OR_RETURN(const int index,
                              state->EnqueueGpuTopK(gpu_tensor, k));
  std::vector<float> values(k);
  std::vector<int32_t> tokens(k);
  // The reads write `values` and `tokens` asynchronously: finish the queue
  // before they go out of scope, also on errors.
  absl::Cleanup finish_queue = [state] {
    state->env.queue()->WaitForCompletion().IgnoreError();
  };
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ml_drift::cl::CLEvent read_event,
      state->EnqueueTopKRead(index, k, values.data(), tokens.data()));
  LRT_TENSOR_RETURN_IF_ERROR(
      state->WaitForRead(read_event, /*decode_step=*/true));
  *top_values = std::move(values);
  top_tokens->assign(tokens.begin(), tokens.end());
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> CopyGpuTensorFullForTesting(
    MlDriftDeviceState* state, absl::Span<const float> src_values, int src_h,
    int src_w, int src_c, bool src_texture2d, int dst_h, int dst_w, int dst_c,
    bool dst_texture2d) {
  if (state == nullptr || src_h <= 0 || src_w <= 0 || src_c <= 0 ||
      dst_h <= 0 || dst_w <= 0 || dst_c <= 0) {
    return absl::InvalidArgumentError(
        "Invalid argument to CopyGpuTensorFullForTesting");
  }
  const int64_t expected_src = static_cast<int64_t>(src_h) * src_w * src_c;
  if (static_cast<int64_t>(src_values.size()) != expected_src) {
    return absl::InvalidArgumentError(
        "CopyGpuTensorFullForTesting: src_values size mismatch");
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  ml_drift::TensorDescriptor src_desc(
      ml_drift::DataType::kFloat32,
      src_texture2d ? ml_drift::TensorStorageType::kTexture2D
                    : ml_drift::TensorStorageType::kBuffer,
      ml_drift::Layout::kHWC);
  src_desc.SetBHWCShape(ml_drift::BHWC(1, src_h, src_w, src_c));
  src_desc.UploadData(src_values.data());
  ml_drift::cl::Tensor src_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(
      ml_drift::cl::CreateTensor(state->env.context(), src_desc, &src_tensor));

  ml_drift::TensorDescriptor dst_desc(
      ml_drift::DataType::kFloat32,
      dst_texture2d ? ml_drift::TensorStorageType::kTexture2D
                    : ml_drift::TensorStorageType::kBuffer,
      ml_drift::Layout::kHWC);
  dst_desc.SetBHWCShape(ml_drift::BHWC(1, dst_h, dst_w, dst_c));
  ml_drift::cl::Tensor dst_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(
      ml_drift::cl::CreateTensor(state->env.context(), dst_desc, &dst_tensor));

  LRT_TENSOR_RETURN_IF_ERROR(
      CopyGpuTensorFull(state->env, src_tensor, dst_tensor));
  LRT_TENSOR_RETURN_IF_ERROR(state->env.queue()->WaitForCompletion());
  ml_drift::TensorDescriptor out_desc;
  LRT_TENSOR_RETURN_IF_ERROR(
      dst_tensor.ToDescriptor(&out_desc, state->env.queue()));
  ml_drift::TensorFloat32 out;
  out_desc.DownloadData(&out);
  return out.data;
}

absl::Status CopyImageBufferColumnsForTesting(MlDriftDeviceState* state,
                                              int image_h, int image_w,
                                              int image_c, int buffer_h,
                                              int buffer_w, int buffer_c,
                                              bool image_to_buffer, int image_x,
                                              int buffer_x, int width) {
  if (state == nullptr || image_h <= 0 || image_w <= 0 || image_c <= 0 ||
      buffer_h <= 0 || buffer_w <= 0 || buffer_c <= 0) {
    return absl::InvalidArgumentError(
        "Invalid argument to CopyImageBufferColumnsForTesting");
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  ml_drift::TensorDescriptor img_desc(ml_drift::DataType::kFloat32,
                                      ml_drift::TensorStorageType::kTexture2D,
                                      ml_drift::Layout::kHWC);
  img_desc.SetBHWCShape(ml_drift::BHWC(1, image_h, image_w, image_c));
  ml_drift::cl::Tensor image_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensor(
      state->env.context(), img_desc, &image_tensor));

  ml_drift::TensorDescriptor buf_desc(ml_drift::DataType::kFloat32,
                                      ml_drift::TensorStorageType::kBuffer,
                                      ml_drift::Layout::kHWC);
  buf_desc.SetBHWCShape(ml_drift::BHWC(1, buffer_h, buffer_w, buffer_c));
  ml_drift::cl::Tensor buffer_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(ml_drift::cl::CreateTensor(
      state->env.context(), buf_desc, &buffer_tensor));

  LRT_TENSOR_RETURN_IF_ERROR(
      CopyImageBufferColumns(state->env, image_tensor, buffer_tensor,
                             image_to_buffer, image_x, buffer_x, width));
  return state->env.queue()->WaitForCompletion();
}

absl::StatusOr<std::vector<float>> UploadFloatInputForTesting(
    MlDriftDeviceState* state, absl::Span<const float> src, int b, int h, int w,
    int c, bool fp16, bool texture2d) {
  if (state == nullptr || b <= 0 || h <= 0 || w <= 0 || c <= 0) {
    return absl::InvalidArgumentError(
        "Invalid argument to UploadFloatInputForTesting");
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  if (fp16 &&
      !state->env.IsSupported(ml_drift::CalculationsPrecision::kF32F16)) {
    return absl::FailedPreconditionError(
        "The OpenCL device does not support cl_khr_fp16");
  }
  const ml_drift::DataType dtype =
      fp16 ? ml_drift::DataType::kFloat16 : ml_drift::DataType::kFloat32;
  const ml_drift::TensorStorageType storage =
      texture2d ? ml_drift::TensorStorageType::kTexture2D
                : ml_drift::TensorStorageType::kBuffer;
  ml_drift::TensorDescriptor desc(dtype, storage, ml_drift::Layout::kBHWC);
  desc.SetBHWCShape(ml_drift::BHWC(b, h, w, c));
  ml_drift::cl::Tensor gpu_tensor;
  LRT_TENSOR_RETURN_IF_ERROR(
      ml_drift::cl::CreateTensor(state->env.context(), desc, &gpu_tensor));

  std::vector<float> f32_scratch;
  std::vector<ml_drift::half> f16_scratch;
  LRT_TENSOR_RETURN_IF_ERROR(UploadFloatInput(state->env.queue(), gpu_tensor,
                                              src, &f32_scratch, &f16_scratch,
                                              /*async=*/false));
  LRT_TENSOR_RETURN_IF_ERROR(state->env.queue()->WaitForCompletion());
  ml_drift::TensorDescriptor out_desc;
  LRT_TENSOR_RETURN_IF_ERROR(
      gpu_tensor.ToDescriptor(&out_desc, state->env.queue()));
  ml_drift::TensorFloat32 out;
  out_desc.DownloadData(&out);
  return out.data;
}

class MlDriftCompileWeightSession::Impl
    : public ::litert::tensor::examples::TensorMapping {
 public:
  static constexpr size_t kMaxRetainedTinyBufferBytes = 65536;

  Impl(MlDriftDeviceState* state,
       ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix)
      : state_(state),
        weights_(weights),
        kv_only_prefix_(kv_only_prefix),
        scope_retention_(/*retain_leaf_tensors=*/false),
        // Fuses bufferless projection stubs only into a cached fused weight
        // (including split MoE `.gate` / `.up` weights stored under `:moe_*`
        // keys); projections cached separately stay unfused so each binds its
        // own cached entry instead of a missing `+`-joined one.
        fused_stub_filter_([this](absl::string_view fused_name) {
          return state_ == nullptr ||
                 state_->shared_weights.descriptors.contains(fused_name) ||
                 cached_moe_base_names_.contains(fused_name);
        }) {
    if (state_ != nullptr) {
      const ml_drift::DataType expected_scale_type =
          ml_drift::DeduceDataTypeFromPrecision(state_->precision);
      for (const auto& [name, unused_desc] :
           state_->shared_weights.descriptors) {
        if (!absl::StrContains(name, ':')) continue;
        if (auto moe =
                ml_drift_cache_internal::ExtractCompleteMoeWeightBaseName(
                    name, expected_scale_type, [&](absl::string_view k) {
                      return state_->shared_weights.descriptors.contains(k);
                    });
            moe.has_value()) {
          cached_moe_base_names_.emplace(moe->base_name);
        }
      }
      prev_allow_fused_stubs_ = state_->allow_preloaded_fused_stubs;
      state_->allow_preloaded_fused_stubs = !kv_only_prefix_;
      if (state_->stub_cache_source != weights_) {
        state_->cached_weight_stubs.clear();
        state_->cached_fused_component_stubs.clear();
        state_->stub_cache_source = weights_;
      }
    }
    lazy_ =
        dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(weights_);
    if (lazy_ != nullptr) {
      prev_cache_loaded_ = lazy_->cache_loaded_tensors();
      lazy_->SetCacheLoadedTensors(false);
    }
  }

  ~Impl() override {
    if (state_ != nullptr) {
      state_->allow_preloaded_fused_stubs = prev_allow_fused_stubs_;
    }
    if (lazy_ != nullptr) {
      lazy_->SetCacheLoadedTensors(prev_cache_loaded_);
    }
  }

  absl::StatusOr<TensorHandle> Get(absl::string_view model_name) override {
    if (state_ != nullptr) {
      if (auto it = state_->cached_weight_stubs.find(model_name);
          it != state_->cached_weight_stubs.end()) {
        return it->second.Materialize();
      }
      if (!kv_only_prefix_) {
        if (auto it = state_->cached_fused_component_stubs.find(model_name);
            it != state_->cached_fused_component_stubs.end()) {
          return it->second.Materialize();
        }
      }
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle tensor, weights_->Get(model_name));
    if (state_ != nullptr) {
      if (absl::StatusOr<const graph::TensorInformation&> info =
              graph::GetInfo(tensor.GetRaw());
          info.ok()) {
        MlDriftDeviceState::CachedWeightStub rec;
        rec.tensor_name = info->name;
        rec.type = info->type;
        rec.shape = info->shape;
        rec.quantization = info->quantization;
        if (info->buffer != nullptr) {
          if (absl::StatusOr<size_t> bytes = info->buffer->ByteSize();
              bytes.ok() && *bytes <= kMaxRetainedTinyBufferBytes) {
            rec.buffer = info->buffer;
          }
        }
        if (rec.buffer == nullptr) StripStubQuantization(rec);
        recorded_.insert_or_assign(std::string(model_name), std::move(rec));
      }
    }
    return tensor;
  }

  absl::Status Set(absl::string_view model_name, TensorHandle tensor) override {
    if (state_ != nullptr) {
      state_->cached_weight_stubs.erase(model_name);
      state_->cached_fused_component_stubs.erase(model_name);
    }
    return weights_->Set(model_name, std::move(tensor));
  }

  void Commit() {
    if (state_ == nullptr || recorded_.empty()) return;
    absl::flat_hash_set<std::string> exact_names;
    absl::flat_hash_set<std::string> fused_component_names;
    const ml_drift::DataType expected_scale_type =
        ml_drift::DeduceDataTypeFromPrecision(state_->precision);
    auto record_cached = [&](absl::string_view logical_name) {
      if (absl::StrContains(logical_name, '+')) {
        for (absl::string_view part : absl::StrSplit(logical_name, '+')) {
          if (!part.empty() &&
              !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
            fused_component_names.emplace(part);
          }
        }
      } else {
        exact_names.emplace(logical_name);
      }
    };
    for (const auto& [name, _] : state_->shared_weights.descriptors) {
      if (absl::EndsWith(name, ".sum_i")) {
        continue;
      }
      if (absl::StrContains(name, ':')) {
        if (auto moe =
                ml_drift_cache_internal::ExtractCompleteMoeWeightBaseName(
                    name, expected_scale_type, [&](absl::string_view k) {
                      return state_->shared_weights.descriptors.contains(k);
                    });
            moe.has_value()) {
          record_cached(moe->base_name);
        }
        continue;
      }
      record_cached(name);
    }
    for (const std::string& exact : exact_names) {
      absl::string_view base = exact;
      if (absl::ConsumeSuffix(&base, ".gate") &&
          exact_names.contains(absl::StrCat(base, ".up"))) {
        fused_component_names.emplace(base);
      }
    }
    for (auto& [model_name, rec] : recorded_) {
      const bool is_exact =
          !rec.tensor_name.empty() && exact_names.contains(rec.tensor_name);
      const bool is_fused_component =
          !rec.tensor_name.empty() &&
          fused_component_names.contains(rec.tensor_name);
      if (is_fused_component) {
        // Keep every component of a fused projection bufferless, including
        // tiny ones that would otherwise retain their host buffer: a group
        // that mixes host-backed and bufferless weights is not fused again
        // (`TryConcatConstantFcWeights`), and its unfused or differently fused
        // bufferless parts would not match any `shared_weights` descriptor.
        // Components that also have an exact descriptor (e.g. `k_proj` /
        // `v_proj` compiled unfused by a KV-only prefix pass) resolve from it
        // in every pass, so they are served as exact stubs.
        rec.buffer = nullptr;
        StripStubQuantization(rec);
        if (is_exact) {
          state_->cached_fused_component_stubs.erase(model_name);
          state_->cached_weight_stubs.insert_or_assign(model_name,
                                                       std::move(rec));
        } else if (!kv_only_prefix_) {
          state_->cached_fused_component_stubs.insert_or_assign(model_name,
                                                                std::move(rec));
        }
      } else if (rec.buffer != nullptr || is_exact) {
        if (rec.buffer == nullptr) StripStubQuantization(rec);
        state_->cached_weight_stubs.insert_or_assign(model_name,
                                                     std::move(rec));
      }
    }
    recorded_.clear();
    // An earlier pass (e.g. a KV-only prefix pass that compiled `k_proj` /
    // `v_proj` unfused) may have cached tiny host-backed stubs of weights that
    // are now fused components; strip them so the group stays bufferless.
    for (auto it = state_->cached_weight_stubs.begin();
         it != state_->cached_weight_stubs.end();) {
      MlDriftDeviceState::CachedWeightStub& stub = it->second;
      if (stub.buffer == nullptr || stub.tensor_name.empty() ||
          !fused_component_names.contains(stub.tensor_name)) {
        ++it;
        continue;
      }
      stub.buffer = nullptr;
      StripStubQuantization(stub);
      if (exact_names.contains(stub.tensor_name)) {
        ++it;
        continue;
      }
      state_->cached_fused_component_stubs.insert_or_assign(it->first,
                                                            std::move(stub));
      state_->cached_weight_stubs.erase(it++);
    }
  }

 private:
  // Strips large block-32 scale/zero-point vectors from bufferless stubs;
  // subsequent passes resolve `:scale:`/`:zp:` directly from
  // `shared_weights.descriptors`.
  static void StripStubQuantization(MlDriftDeviceState::CachedWeightStub& rec) {
    if (rec.quantization == nullptr) return;
    auto bwq = rec.quantization->As<const BlockwiseQuantization>();
    if (!bwq.ok()) return;
    const bool materialized = bwq->IsMaterialized();
    if (materialized && bwq->scales.empty()) return;
    // An unmaterialized lazy weight only knows that its zero points may be
    // non-zero (`kMayHaveFloat`), so its stub stays symmetric:
    // `CreateScaleAndZeroPointToFCTensor` then binds the `:zp:` descriptor
    // of a bufferless stub only if Pass 1 stored one in
    // `shared_weights.descriptors`.
    ZeroPoints stub_zp;
    if (materialized && bwq->MayHaveFloatZeroPoints()) {
      stub_zp = ZeroPoints::Float(std::vector<float>{1.0f});
    } else if (materialized && bwq->HasIntegerZeroPoints()) {
      stub_zp = ZeroPoints::From(std::vector<int64_t>{1});
    }
    rec.quantization = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{}, std::move(stub_zp), bwq->block_size,
        bwq->quantized_dimension);
  }

  MlDriftDeviceState* state_ = nullptr;
  ::litert::tensor::examples::TensorMapping* weights_ = nullptr;
  ::litert::tensor::examples::LazyTensorMapping* lazy_ = nullptr;
  bool prev_cache_loaded_ = true;
  bool prev_allow_fused_stubs_ = true;
  bool kv_only_prefix_ = false;
  graph::ScopeBoundaryRetentionGuard scope_retention_;
  absl::flat_hash_set<std::string> cached_moe_base_names_;
  BufferlessFcFusionFilter fused_stub_filter_;
  absl::flat_hash_map<std::string, MlDriftDeviceState::CachedWeightStub>
      recorded_;
};

MlDriftCompileWeightSession::MlDriftCompileWeightSession(
    MlDriftDeviceState* state,
    ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix)
    : impl_(std::make_unique<Impl>(state, weights, kv_only_prefix)) {}

MlDriftCompileWeightSession::~MlDriftCompileWeightSession() = default;

::litert::tensor::examples::TensorMapping&
MlDriftCompileWeightSession::mapping() {
  return *impl_;
}

void MlDriftCompileWeightSession::Commit() { impl_->Commit(); }

}  // namespace internal
}  // namespace litert::tensor::models::common
