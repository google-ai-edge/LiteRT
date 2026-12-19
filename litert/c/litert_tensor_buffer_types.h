// Copyright 2025 Google LLC.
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

#ifndef ODML_LITERT_LITERT_C_LITERT_TENSOR_BUFFER_TYPES_H_
#define ODML_LITERT_LITERT_C_LITERT_TENSOR_BUFFER_TYPES_H_

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct AHardwareBuffer AHardwareBuffer;

// The required byte alignment for host memory tensor buffers on CPU.
//
// This is an immutable ABI constant guaranteed across all LiteRT versions and
// runtime environments (including LiteRT in Google Play services). Callers
// using host memory for CPU inference must ensure their buffers are aligned to
// at least this boundary. Changing this value is a breaking ABI change that
// requires increasing the LiteRT major version.
//
// Hardware accelerators or custom delegates with different alignment
// requirements specify them dynamically via LiteRtTensorBufferRequirements.
// LINT.IfChange(host_memory_buffer_alignment)
#define LITERT_HOST_MEMORY_BUFFER_ALIGNMENT 64
// LINT.ThenChange(internal/litert_runtime_c_api.h:version_number)

typedef void (*LiteRtHostMemoryDeallocator)(void* addr);
typedef void (*LiteRtAhwbDeallocator)(AHardwareBuffer* ahwb);
typedef void (*LiteRtIonDeallocator)(void* ion_buffer_addr);
typedef void (*LiteRtDmaBufDeallocator)(void* dmabuf_buffer_addr);
typedef void (*LiteRtFastRpcDeallocator)(void* fastrpc_buffer_addr);
typedef void (*LiteRtOpenClDeallocator)(void* opencl_buffer_addr);
typedef void (*LiteRtGlBufferDeallocator)(void* gl_buffer_addr);
typedef void (*LiteRtGlTextureDeallocator)(void* gl_texture_addr);
typedef void (*LiteRtWebGpuBufferDeallocator)(void* webgpu_buffer_addr);
typedef void (*LiteRtWebGpuTextureDeallocator)(void* webgpu_texture_addr);
typedef void (*LiteRtMetalDeallocator)(void* metal_buffer_addr);
typedef void (*LiteRtVulkanMemoryDeallocator)(void* vulkan_memory_addr);

// LINT.IfChange(tensor_buffer_types)
typedef enum {
  kLiteRtTensorBufferTypeUnknown = 0,
  kLiteRtTensorBufferTypeHostMemory = 1,
  kLiteRtTensorBufferTypeAhwb = 2,
  kLiteRtTensorBufferTypeIon = 3,
  kLiteRtTensorBufferTypeDmaBuf = 4,
  kLiteRtTensorBufferTypeFastRpc = 5,
  kLiteRtTensorBufferTypeGlBuffer = 6,
  kLiteRtTensorBufferTypeGlTexture = 7,

  // 10-19 are reserved for OpenCL memory objects.
  // TODO b/421905729 - May consider reorganize the enum values with the next
  // LiteRT release.
  kLiteRtTensorBufferTypeOpenClBuffer = 10,
  kLiteRtTensorBufferTypeOpenClBufferFp16 = 11,
  kLiteRtTensorBufferTypeOpenClTexture = 12,
  kLiteRtTensorBufferTypeOpenClTextureFp16 = 13,
  kLiteRtTensorBufferTypeOpenClBufferPacked = 14,
  kLiteRtTensorBufferTypeOpenClImageBuffer = 15,
  kLiteRtTensorBufferTypeOpenClImageBufferFp16 = 16,

  // 20-29 are reserved for WebGPU memory objects.
  kLiteRtTensorBufferTypeWebGpuBuffer = 20,
  kLiteRtTensorBufferTypeWebGpuBufferFp16 = 21,
  kLiteRtTensorBufferTypeWebGpuTexture = 22,
  kLiteRtTensorBufferTypeWebGpuTextureFp16 = 23,
  kLiteRtTensorBufferTypeWebGpuImageBuffer = 24,
  kLiteRtTensorBufferTypeWebGpuImageBufferFp16 = 25,
  kLiteRtTensorBufferTypeWebGpuBufferPacked = 26,

  // 30-39 are reserved for Metal memory objects.
  kLiteRtTensorBufferTypeMetalBuffer = 30,
  kLiteRtTensorBufferTypeMetalBufferFp16 = 31,
  kLiteRtTensorBufferTypeMetalTexture = 32,
  kLiteRtTensorBufferTypeMetalTextureFp16 = 33,
  kLiteRtTensorBufferTypeMetalBufferPacked = 34,

  // 40-49 are reserved for Vulkan memory objects.
  // WARNING: Vulkan support is experimental.
  kLiteRtTensorBufferTypeVulkanBuffer = 40,
  kLiteRtTensorBufferTypeVulkanBufferFp16 = 41,
  kLiteRtTensorBufferTypeVulkanTexture = 42,
  kLiteRtTensorBufferTypeVulkanTextureFp16 = 43,
  kLiteRtTensorBufferTypeVulkanImageBuffer = 44,
  kLiteRtTensorBufferTypeVulkanImageBufferFp16 = 45,
  kLiteRtTensorBufferTypeVulkanBufferPacked = 46,

  // 100 - 199 are reserved for users custom memory objects.
  // They should provide CPU access via lock() and unlock().
  //
  // Vendor runtimes that expose their own memory objects through this range
  // must each claim a distinct value so that they can coexist in one process.
  // Values claimed so far:
  //   100: generic user custom buffer (also used by Intel OpenVINO tensors),
  //   101: NVIDIA CUDA memory (vendors/nvidia/cache_layout.h),
  //   102: Apple CoreAI tensors (vendors/apple_coreai),
  //   103: Google Tensor CPU-cached DMA-BUF tensors (vendors/google_tensor).
  // New vendors take the next free value and record it in this list.
  kLiteRtTensorBufferTypeUserCustomBuffer = 100,
  kLiteRtTensorBufferTypeOpenVINOTensorBuffer = 100,
  kLiteRtTensorBufferTypeUserCustomBufferEnd = 199,
} LiteRtTensorBufferType;
// LINT.ThenChange(
//   ../kotlin/src/main/kotlin/com/google/ai/edge/litert/TensorBuffer.kt:tensor_buffer_types,
//   ../objc/apis/LRTTensorBuffer.h:tensor_buffer_types
// )

// 102 is used by Apple CoreAI tensors (vendors/apple_coreai). Defined outside
// the unnamed LiteRtTensorBufferType enum so that the stable C ABI
// descriptor (final_abi.stg) for LiteRtTensorBufferType remains unchanged.
#ifdef __cplusplus
inline constexpr LiteRtTensorBufferType
    kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer =
        static_cast<LiteRtTensorBufferType>(
            kLiteRtTensorBufferTypeUserCustomBuffer + 2);
#else
#define kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer \
  ((LiteRtTensorBufferType)(kLiteRtTensorBufferTypeUserCustomBuffer + 2))
#endif  // __cplusplus

// 103 is used by Google Tensor CPU-cached DMA-BUF tensor buffers supporting
// both IO-coherent (zero CMO) and non-coherent (DMA_BUF_IOCTL_SYNC CMO) modes
// (vendors/google_tensor). Defined outside the unnamed LiteRtTensorBufferType
// enum so that the stable C ABI descriptor (final_abi.stg) for
// LiteRtTensorBufferType remains unchanged.
#ifdef __cplusplus
inline constexpr LiteRtTensorBufferType
    kLiteRtTensorBufferTypeGoogleTensorBuffer =
        static_cast<LiteRtTensorBufferType>(
            kLiteRtTensorBufferTypeUserCustomBuffer + 3);
#else
#define kLiteRtTensorBufferTypeGoogleTensorBuffer \
  ((LiteRtTensorBufferType)(kLiteRtTensorBufferTypeUserCustomBuffer + 3))
#endif  // __cplusplus

// Custom buffer handle payload for `kLiteRtTensorBufferTypeGoogleTensorBuffer`.
// Pass a `LiteRtGoogleTensorBufferHandle*` to
// `LiteRtCreateTensorBufferFromCustomHandle` to import a DMA-BUF `fd` (the
// buffer duplicates `fd` with `F_DUPFD_CLOEXEC` so the caller may close its
// original descriptor after import; callers importing the same underlying
// DMA-BUF multiple times are responsible for using consistent coherency
// policies across imports). Cast the `HwMemoryHandle` from
// `LiteRtGetTensorBufferCustomTensorBufferHandle` to
// `const LiteRtGoogleTensorBufferHandle*` to inspect the buffer's active `fd`.
typedef struct LiteRtGoogleTensorBufferHandle {
  int fd;
} LiteRtGoogleTensorBufferHandle;

inline bool IsUserCustomBuffer(LiteRtTensorBufferType buffer_type) {
  return buffer_type >= kLiteRtTensorBufferTypeUserCustomBuffer &&
         buffer_type <= kLiteRtTensorBufferTypeUserCustomBufferEnd;
}

inline bool IsOpenClMemory(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeOpenClBuffer ||
         buffer_type == kLiteRtTensorBufferTypeOpenClBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeOpenClTexture ||
         buffer_type == kLiteRtTensorBufferTypeOpenClTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked ||
         buffer_type == kLiteRtTensorBufferTypeOpenClImageBuffer ||
         buffer_type == kLiteRtTensorBufferTypeOpenClImageBufferFp16;
}

inline bool IsWebGpuMemory(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeWebGpuBuffer ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuTexture ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuImageBuffer ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuImageBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuBufferPacked;
}

inline bool IsMetalMemory(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeMetalBuffer ||
         buffer_type == kLiteRtTensorBufferTypeMetalBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeMetalTexture ||
         buffer_type == kLiteRtTensorBufferTypeMetalTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked;
}

inline bool IsVulkanMemory(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeVulkanBuffer ||
         buffer_type == kLiteRtTensorBufferTypeVulkanBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanTexture ||
         buffer_type == kLiteRtTensorBufferTypeVulkanTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanImageBuffer ||
         buffer_type == kLiteRtTensorBufferTypeVulkanImageBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanBufferPacked;
}

inline bool IsGpuBuffer(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeGlBuffer ||
         buffer_type == kLiteRtTensorBufferTypeOpenClBuffer ||
         buffer_type == kLiteRtTensorBufferTypeOpenClBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeOpenClBufferPacked ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuBuffer ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuBufferPacked ||
         buffer_type == kLiteRtTensorBufferTypeMetalBuffer ||
         buffer_type == kLiteRtTensorBufferTypeMetalBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeMetalBufferPacked ||
         buffer_type == kLiteRtTensorBufferTypeVulkanBuffer ||
         buffer_type == kLiteRtTensorBufferTypeVulkanBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanBufferPacked;
}

inline bool IsGpuTexture(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeGlTexture ||
         buffer_type == kLiteRtTensorBufferTypeOpenClTexture ||
         buffer_type == kLiteRtTensorBufferTypeOpenClTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuTexture ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeMetalTexture ||
         buffer_type == kLiteRtTensorBufferTypeMetalTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanTexture ||
         buffer_type == kLiteRtTensorBufferTypeVulkanTextureFp16;
}

inline bool IsGpuImageBuffer(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeOpenClImageBuffer ||
         buffer_type == kLiteRtTensorBufferTypeOpenClImageBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuImageBuffer ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuImageBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanImageBuffer ||
         buffer_type == kLiteRtTensorBufferTypeVulkanImageBufferFp16;
}

inline bool IsGpuFloat16Memory(LiteRtTensorBufferType buffer_type) {
  return buffer_type == kLiteRtTensorBufferTypeOpenClBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeOpenClTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeOpenClImageBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeWebGpuImageBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeMetalBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeMetalTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanBufferFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanTextureFp16 ||
         buffer_type == kLiteRtTensorBufferTypeVulkanImageBufferFp16;
}

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_C_LITERT_TENSOR_BUFFER_TYPES_H_
