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

#include "ml_drift_delegate/delegate/buffer_handler_utils.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace litert::ml_drift {

absl::StatusOr<::ml_drift::TensorDescriptor> CreateTensorDescriptor(
    const LiteRtRankedTensorType& tensor_type,
    LiteRtTensorBufferType buffer_type) {
  // Dimensions are mapped the same way as `ExtractTensorShape()` in
  // ir_model_builder_helper.cc so that a wrapped or allocated buffer matches
  // the shape the delegate assigns to the corresponding graph tensor.
  ::ml_drift::BHWDC shape;
  const int32_t* dims = tensor_type.layout.dimensions;
  switch (tensor_type.layout.rank) {
    case 0:
      shape = ::ml_drift::BHWDC(1, 1, 1, 1, 1);
      break;
    case 1:
      if (dims[0] == 0) {
        // Special temporary scalar buffer (rank 1, dim 0).
        shape = ::ml_drift::BHWDC(1, 1, 1, 1, 1);
      } else {
        shape = ::ml_drift::BHWDC(dims[0], 1, 1, 1, 1);
      }
      break;
    case 2:
      shape = ::ml_drift::BHWDC(dims[0], 1, 1, 1, dims[1]);
      break;
    case 3:
      shape = ::ml_drift::BHWDC(dims[0], 1, dims[1], 1, dims[2]);
      break;
    case 4:
      shape = ::ml_drift::BHWDC(dims[0], dims[1], dims[2], 1, dims[3]);
      break;
    case 5:
      shape = ::ml_drift::BHWDC(dims[0], dims[1], dims[2], dims[3], dims[4]);
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Rank ", tensor_type.layout.rank, " tensor is not supported."));
  }

  ::ml_drift::DataType data_type;
  switch (tensor_type.element_type) {
    case kLiteRtElementTypeFloat32:
      data_type = IsGpuFloat16Memory(buffer_type)
                      ? ::ml_drift::DataType::kFloat16
                      : ::ml_drift::DataType::kFloat32;
      break;
    case kLiteRtElementTypeBool:
      data_type = ::ml_drift::DataType::kBool;
      break;
    case kLiteRtElementTypeInt32:
      data_type = ::ml_drift::DataType::kInt32;
      break;
    case kLiteRtElementTypeFloat16:
      data_type = ::ml_drift::DataType::kFloat16;
      break;
    case kLiteRtElementTypeInt8:
      data_type = ::ml_drift::DataType::kInt8;
      break;
    case kLiteRtElementTypeUInt8:
      data_type = ::ml_drift::DataType::kUint8;
      break;
    case kLiteRtElementTypeUInt32:
      data_type = ::ml_drift::DataType::kUint32;
      break;
    case kLiteRtElementTypeInt64:
      data_type = ::ml_drift::DataType::kInt64;
      break;
    case kLiteRtElementTypeUInt64:
      data_type = ::ml_drift::DataType::kUint64;
      break;
    case kLiteRtElementTypeInt16:
      data_type = ::ml_drift::DataType::kInt16;
      break;
    case kLiteRtElementTypeUInt16:
      data_type = ::ml_drift::DataType::kUint16;
      break;
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4: {
      if (!IsGpuBuffer(buffer_type)) {
        return absl::InvalidArgumentError(
            "4-bit tensors only support GPU buffer storage.");
      }
      if (shape.b < 0 || shape.h < 0 || shape.w < 0 || shape.d < 0 ||
          shape.c < 0) {
        return absl::InvalidArgumentError(
            "4-bit tensors require non-negative static dimensions.");
      }
      constexpr uint64_t kMaxPackedBytes =
          static_cast<uint64_t>(std::numeric_limits<int>::max() - 3);
      constexpr uint64_t kMaxElements = kMaxPackedBytes * 2;
      uint64_t num_elements = 0;
      if (shape.b != 0 && shape.h != 0 && shape.w != 0 && shape.d != 0 &&
          shape.c != 0) {
        num_elements = 1;
        const int axis_sizes[] = {shape.b, shape.h, shape.w, shape.d, shape.c};
        for (const int dim : axis_sizes) {
          const uint64_t dim_u64 = static_cast<uint64_t>(dim);
          if (dim_u64 > kMaxElements / num_elements) {
            return absl::InvalidArgumentError(
                "4-bit tensor exceeds maximum size.");
          }
          num_elements *= dim_u64;
        }
      }
      // ML Drift's SizeOf(DataType::kInt4/kUint4) is 1 byte/element and
      // TensorDescriptor lacks sub-byte UploadData/DownloadData paths; linear
      // 4-bit buffers are represented as packed kUint8 bytes (as in
      // weights_conversion.cc). Flattening to HWC(1, 1, packed_bytes) handles
      // arbitrary 1D-5D shapes (including odd channel sizes) without per-row
      // 4-byte BHWC channel padding.
      const uint64_t packed_bytes = (num_elements + 1) / 2;
      return ::ml_drift::CreateHwcTensorDescriptor(
          ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
          ::ml_drift::HWC(1, 1, static_cast<int>(packed_bytes)));
    }
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported element type: ", tensor_type.element_type));
  }

  ::ml_drift::TensorStorageType storage_type;
  if (IsGpuBuffer(buffer_type)) {
    storage_type = ::ml_drift::TensorStorageType::kBuffer;
  } else if (IsGpuTexture(buffer_type)) {
    storage_type = ::ml_drift::TensorStorageType::kTexture2D;
  } else if (IsGpuImageBuffer(buffer_type)) {
    storage_type = ::ml_drift::TensorStorageType::kImageBuffer;
  } else {
    return absl::InvalidArgumentError("Unsupported buffer type.");
  }

  // Pick HWC/BHWC/HWDC/BHWDC based on whether the batch and depth axes are
  // present, as `IrModel::add_tensor()` does for the delegate's own graph
  // tensors. `!= 1` (rather than `> 1`) keeps the existing behavior of
  // zero-sized batches mapping to BHWC.
  const bool has_b = shape.b != 1;
  const bool has_d = shape.d != 1;
  if (!has_d) {
    if (!has_b) {
      return ::ml_drift::CreateHwcTensorDescriptor(
          data_type, storage_type, ::ml_drift::HWC(shape.h, shape.w, shape.c));
    }
    return ::ml_drift::CreateBhwcTensorDescriptor(
        data_type, storage_type,
        ::ml_drift::BHWC(shape.b, shape.h, shape.w, shape.c));
  }
  ::ml_drift::TensorDescriptor tensor_desc(
      data_type, storage_type,
      has_b ? ::ml_drift::Layout::kBHWDC : ::ml_drift::Layout::kHWDC);
  tensor_desc.SetBHWDCShape(shape);
  return tensor_desc;
}

void ConvertDataToDescriptor(void* host_memory,
                             ::ml_drift::TensorDescriptor& desc,
                             LiteRtElementType src_type) {
  if (src_type == kLiteRtElementTypeBool) {
    desc.UploadData(reinterpret_cast<bool*>(host_memory));
  } else if (src_type == kLiteRtElementTypeInt32) {
    desc.UploadData(reinterpret_cast<int32_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeFloat16) {
    desc.UploadData(reinterpret_cast<::ml_drift::half*>(host_memory));
  } else if (src_type == kLiteRtElementTypeInt8) {
    desc.UploadData(reinterpret_cast<int8_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeUInt8 ||
             src_type == kLiteRtElementTypeInt4 ||
             src_type == kLiteRtElementTypeUInt4) {
    desc.UploadData(reinterpret_cast<uint8_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeUInt32) {
    desc.UploadData(reinterpret_cast<uint32_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeInt64) {
    desc.UploadData(reinterpret_cast<int64_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeUInt64) {
    desc.UploadData(reinterpret_cast<uint64_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeInt16) {
    desc.UploadData(reinterpret_cast<int16_t*>(host_memory));
  } else if (src_type == kLiteRtElementTypeUInt16) {
    desc.UploadData(reinterpret_cast<uint16_t*>(host_memory));
  } else {
    desc.UploadData(reinterpret_cast<float*>(host_memory));
  }
}

void ConvertDataFromDescriptor(const ::ml_drift::TensorDescriptor& desc,
                               void* host_memory, LiteRtElementType dst_type) {
  if (dst_type == kLiteRtElementTypeBool) {
    desc.DownloadData(reinterpret_cast<bool*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeInt32) {
    desc.DownloadData(reinterpret_cast<int32_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeFloat16) {
    desc.DownloadData(reinterpret_cast<::ml_drift::half*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeInt8) {
    desc.DownloadData(reinterpret_cast<int8_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeUInt8 ||
             dst_type == kLiteRtElementTypeInt4 ||
             dst_type == kLiteRtElementTypeUInt4) {
    desc.DownloadData(reinterpret_cast<uint8_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeUInt32) {
    desc.DownloadData(reinterpret_cast<uint32_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeInt64) {
    desc.DownloadData(reinterpret_cast<int64_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeUInt64) {
    desc.DownloadData(reinterpret_cast<uint64_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeInt16) {
    desc.DownloadData(reinterpret_cast<int16_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeUInt16) {
    desc.DownloadData(reinterpret_cast<uint16_t*>(host_memory));
  } else {
    desc.DownloadData(reinterpret_cast<float*>(host_memory));
  }
}

namespace {

bool IsElementTypeCompatibleWithDescriptor(LiteRtElementType elem_type,
                                           ::ml_drift::DataType desc_type) {
  switch (elem_type) {
    case kLiteRtElementTypeFloat32:
      return desc_type == ::ml_drift::DataType::kFloat32 ||
             desc_type == ::ml_drift::DataType::kFloat16;
    case kLiteRtElementTypeFloat16:
      return desc_type == ::ml_drift::DataType::kFloat16;
    case kLiteRtElementTypeBool:
      return desc_type == ::ml_drift::DataType::kBool;
    case kLiteRtElementTypeInt32:
      return desc_type == ::ml_drift::DataType::kInt32;
    case kLiteRtElementTypeUInt32:
      return desc_type == ::ml_drift::DataType::kUint32;
    case kLiteRtElementTypeInt64:
      return desc_type == ::ml_drift::DataType::kInt64;
    case kLiteRtElementTypeUInt64:
      return desc_type == ::ml_drift::DataType::kUint64;
    case kLiteRtElementTypeInt16:
      return desc_type == ::ml_drift::DataType::kInt16;
    case kLiteRtElementTypeUInt16:
      return desc_type == ::ml_drift::DataType::kUint16;
    case kLiteRtElementTypeInt8:
      return desc_type == ::ml_drift::DataType::kInt8;
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4:
      return desc_type == ::ml_drift::DataType::kUint8;
    default:
      return false;
  }
}

bool GetHostElementLayout(LiteRtElementType elem_type, size_t* size_out,
                          size_t* align_out) {
  switch (elem_type) {
    case kLiteRtElementTypeFloat32:
      *size_out = sizeof(float);
      *align_out = alignof(float);
      return true;
    case kLiteRtElementTypeFloat16:
      *size_out = sizeof(::ml_drift::half);
      *align_out = alignof(::ml_drift::half);
      return true;
    case kLiteRtElementTypeBool:
      *size_out = sizeof(uint8_t);
      *align_out = alignof(uint8_t);
      return true;
    case kLiteRtElementTypeInt32:
      *size_out = sizeof(int32_t);
      *align_out = alignof(int32_t);
      return true;
    case kLiteRtElementTypeUInt32:
      *size_out = sizeof(uint32_t);
      *align_out = alignof(uint32_t);
      return true;
    case kLiteRtElementTypeInt64:
      *size_out = sizeof(int64_t);
      *align_out = alignof(int64_t);
      return true;
    case kLiteRtElementTypeUInt64:
      *size_out = sizeof(uint64_t);
      *align_out = alignof(uint64_t);
      return true;
    case kLiteRtElementTypeInt16:
      *size_out = sizeof(int16_t);
      *align_out = alignof(int16_t);
      return true;
    case kLiteRtElementTypeUInt16:
      *size_out = sizeof(uint16_t);
      *align_out = alignof(uint16_t);
      return true;
    case kLiteRtElementTypeInt8:
      *size_out = sizeof(int8_t);
      *align_out = alignof(int8_t);
      return true;
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4:
      *size_out = sizeof(uint8_t);
      *align_out = alignof(uint8_t);
      return true;
    default:
      return false;
  }
}

struct ValidatedBufferLayout {
  size_t required_gpu_bytes = 0;
  size_t required_host_bytes = 0;
  size_t host_align = 1;
  size_t gpu_align = 1;
};

bool ValidateBufferDescriptor(const ::ml_drift::TensorDescriptor& desc,
                              LiteRtElementType elem_type, bool allow_linear,
                              ValidatedBufferLayout* layout_out) {
  if (!IsElementTypeCompatibleWithDescriptor(elem_type, desc.GetDataType())) {
    return false;
  }
  size_t host_elem_size = 0;
  size_t host_align = 1;
  if (!GetHostElementLayout(elem_type, &host_elem_size, &host_align)) {
    return false;
  }
  const ::ml_drift::TensorStorageType storage_type = desc.GetStorageType();
  if (storage_type != ::ml_drift::TensorStorageType::kBuffer &&
      storage_type != ::ml_drift::TensorStorageType::kImageBuffer) {
    return false;
  }
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (shape.b < 0 || shape.h < 0 || shape.w < 0 || shape.d < 0 || shape.c < 0) {
    return false;
  }
  switch (desc.GetLayout()) {
    case ::ml_drift::Layout::kHWC:
    case ::ml_drift::Layout::kBHWC:
    case ::ml_drift::Layout::kHWDC:
    case ::ml_drift::Layout::kBHWDC:
      break;
    case ::ml_drift::Layout::kLinear:
      if (!allow_linear || desc.GetElementSize() != 4 || shape.b != 1 ||
          shape.h != 1 || shape.w != 1 || shape.d != 1) {
        return false;
      }
      break;
    default:
      return false;
  }
  const size_t gpu_align = desc.GetDataType() == ::ml_drift::DataType::kFloat16
                               ? alignof(::ml_drift::half)
                               : host_align;
  if (shape.b == 0 || shape.h == 0 || shape.w == 0 || shape.d == 0 ||
      shape.c == 0) {
    *layout_out = {0, 0, host_align, gpu_align};
    return true;
  }
  constexpr uint64_t kMaxInt =
      static_cast<uint64_t>(std::numeric_limits<int>::max());
  if (static_cast<uint64_t>(shape.c) > kMaxInt - 3) {
    return false;
  }
  const uint64_t aligned_c = ((static_cast<uint64_t>(shape.c) + 3) / 4) * 4;
  // DataFromBHWDC / DataToBHWDC / DataFromLinear index host and GPU buffers
  // using signed 32-bit `int` offsets; verify the padded element count fits in
  // `int` so neither GetLinearIndex() nor shape.LinearIndex() can overflow.
  uint64_t padded_elements = aligned_c;
  uint64_t logical_elements = static_cast<uint64_t>(shape.c);
  const int dims[] = {shape.b, shape.h, shape.w, shape.d};
  for (const int dim : dims) {
    const uint64_t dim_u64 = static_cast<uint64_t>(dim);
    if (dim_u64 > kMaxInt / padded_elements) {
      return false;
    }
    padded_elements *= dim_u64;
    logical_elements *= dim_u64;
  }
  const size_t gpu_elem_size = ::ml_drift::SizeOf(desc.GetDataType());
  if (gpu_elem_size == 0 ||
      padded_elements > std::numeric_limits<size_t>::max() / gpu_elem_size ||
      logical_elements > std::numeric_limits<size_t>::max() / host_elem_size) {
    return false;
  }
  const uint64_t required_gpu_bytes = padded_elements * gpu_elem_size;
  if (required_gpu_bytes != desc.GetMemorySizeInBytes()) {
    return false;
  }
  const uint64_t required_host_bytes = logical_elements * host_elem_size;
  *layout_out = {static_cast<size_t>(required_gpu_bytes),
                 static_cast<size_t>(required_host_bytes), host_align,
                 gpu_align};
  return true;
}

bool IsAligned(const void* ptr, size_t alignment) {
  return (reinterpret_cast<uintptr_t>(ptr) % alignment) == 0;
}

// Byte-safe bool conversion helpers that operate on `uint8_t*` and normalize
// values to 0/1, avoiding `bool*` undefined behavior on non-boolean bytes.
void UploadBoolToBuffer(const uint8_t* src,
                        const ::ml_drift::TensorDescriptor& desc,
                        uint8_t* gpu_data, size_t gpu_buffer_bytes) {
  static_assert(sizeof(bool) == 1, "bool must be 1 byte for byte-safe copy");
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  const int slices = (shape.c + 3) / 4;
  if (desc.GetLayout() == ::ml_drift::Layout::kLinear) {
    for (int s = 0; s < slices; ++s) {
      for (int c = 0; c < 4; ++c) {
        const int idx = s * 4 + c;
        gpu_data[idx] = (idx < shape.c && src[idx] != 0) ? 1 : 0;
      }
    }
    return;
  }
  for (int b = 0; b < shape.b; ++b) {
    for (int s = 0; s < slices; ++s) {
      for (int y = 0; y < shape.h; ++y) {
        for (int x = 0; x < shape.w; ++x) {
          for (int d = 0; d < shape.d; ++d) {
            for (int c = 0; c < 4; ++c) {
              uint8_t value = 0;
              if (s * 4 + c < shape.c) {
                const int cpu_index =
                    shape.LinearIndex({b, y, x, d, s * 4 + c});
                value = src[cpu_index] != 0 ? 1 : 0;
              }
              const int gpu_index =
                  desc.GetLinearIndex(shape, b, x, y, d, s, c);
              if (gpu_index >= 0 &&
                  static_cast<size_t>(gpu_index) < gpu_buffer_bytes) {
                gpu_data[gpu_index] = value;
              }
            }
          }
        }
      }
    }
  }
}

void DownloadBoolFromBuffer(const uint8_t* gpu_data,
                            const ::ml_drift::TensorDescriptor& desc,
                            uint8_t* dst) {
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  const int slices = (shape.c + 3) / 4;
  for (int b = 0; b < shape.b; ++b) {
    for (int s = 0; s < slices; ++s) {
      for (int y = 0; y < shape.h; ++y) {
        for (int x = 0; x < shape.w; ++x) {
          for (int d = 0; d < shape.d; ++d) {
            for (int c = 0; c < 4; ++c) {
              if (s * 4 + c >= shape.c) {
                continue;
              }
              const int cpu_index = shape.LinearIndex({b, y, x, d, s * 4 + c});
              const int gpu_index =
                  desc.GetLinearIndex(shape, b, x, y, d, s, c);
              dst[cpu_index] = gpu_data[gpu_index] != 0 ? 1 : 0;
            }
          }
        }
      }
    }
  }
}

template <typename T>
void UploadToBufferImpl(const void* host_memory,
                        const ::ml_drift::TensorDescriptor& desc,
                        void* gpu_buffer, size_t gpu_buffer_bytes) {
  const auto* src = static_cast<const T*>(host_memory);
  if (desc.GetLayout() == ::ml_drift::Layout::kLinear) {
    if (desc.GetDataType() == ::ml_drift::DataType::kFloat16) {
      ::ml_drift::DataFromLinear(src, desc,
                                 static_cast<::ml_drift::half*>(gpu_buffer));
    } else {
      ::ml_drift::DataFromLinear(src, desc, static_cast<T*>(gpu_buffer));
    }
    return;
  }
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (desc.GetDataType() == ::ml_drift::DataType::kFloat16) {
    auto* gpu_data = static_cast<::ml_drift::half*>(gpu_buffer);
    ::ml_drift::DataFromBHWDC(
        src, shape, desc,
        absl::MakeSpan(gpu_data, gpu_buffer_bytes / sizeof(::ml_drift::half)));
  } else {
    auto* gpu_data = static_cast<T*>(gpu_buffer);
    ::ml_drift::DataFromBHWDC(
        src, shape, desc,
        absl::MakeSpan(gpu_data, gpu_buffer_bytes / sizeof(T)));
  }
}

template <typename T>
void DownloadFromBufferImpl(const void* gpu_buffer,
                            const ::ml_drift::TensorDescriptor& desc,
                            void* host_memory) {
  auto* dst = static_cast<T*>(host_memory);
  const ::ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (desc.GetDataType() == ::ml_drift::DataType::kFloat16) {
    const auto* gpu_data = static_cast<const ::ml_drift::half*>(gpu_buffer);
    ::ml_drift::DataToBHWDC(gpu_data, shape, desc, dst);
  } else {
    const auto* gpu_data = static_cast<const T*>(gpu_buffer);
    ::ml_drift::DataToBHWDC(gpu_data, shape, desc, dst);
  }
}

}  // namespace

bool ConvertDataToBuffer(const void* host_memory, size_t host_memory_bytes,
                         const ::ml_drift::TensorDescriptor& desc,
                         LiteRtElementType src_type, void* gpu_buffer,
                         size_t gpu_buffer_bytes) {
  ValidatedBufferLayout layout;
  if (!ValidateBufferDescriptor(desc, src_type, /*allow_linear=*/true,
                                &layout)) {
    return false;
  }
  if (layout.required_gpu_bytes == 0) {
    return true;
  }
  if (host_memory == nullptr || gpu_buffer == nullptr ||
      host_memory_bytes < layout.required_host_bytes ||
      gpu_buffer_bytes < layout.required_gpu_bytes ||
      !IsAligned(host_memory, layout.host_align) ||
      !IsAligned(gpu_buffer, layout.gpu_align)) {
    return false;
  }
  if (src_type == kLiteRtElementTypeBool) {
    UploadBoolToBuffer(static_cast<const uint8_t*>(host_memory), desc,
                       static_cast<uint8_t*>(gpu_buffer),
                       layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeInt32) {
    UploadToBufferImpl<int32_t>(host_memory, desc, gpu_buffer,
                                layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeFloat16) {
    UploadToBufferImpl<::ml_drift::half>(host_memory, desc, gpu_buffer,
                                         layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeInt8) {
    UploadToBufferImpl<int8_t>(host_memory, desc, gpu_buffer,
                               layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeUInt8 ||
             src_type == kLiteRtElementTypeInt4 ||
             src_type == kLiteRtElementTypeUInt4) {
    UploadToBufferImpl<uint8_t>(host_memory, desc, gpu_buffer,
                                layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeUInt32) {
    UploadToBufferImpl<uint32_t>(host_memory, desc, gpu_buffer,
                                 layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeInt64) {
    UploadToBufferImpl<int64_t>(host_memory, desc, gpu_buffer,
                                layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeUInt64) {
    UploadToBufferImpl<uint64_t>(host_memory, desc, gpu_buffer,
                                 layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeInt16) {
    UploadToBufferImpl<int16_t>(host_memory, desc, gpu_buffer,
                                layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeUInt16) {
    UploadToBufferImpl<uint16_t>(host_memory, desc, gpu_buffer,
                                 layout.required_gpu_bytes);
  } else if (src_type == kLiteRtElementTypeFloat32) {
    UploadToBufferImpl<float>(host_memory, desc, gpu_buffer,
                              layout.required_gpu_bytes);
  } else {
    return false;
  }
  return true;
}

bool ConvertDataFromBuffer(const void* gpu_buffer, size_t gpu_buffer_bytes,
                           const ::ml_drift::TensorDescriptor& desc,
                           void* host_memory, size_t host_memory_bytes,
                           LiteRtElementType dst_type) {
  ValidatedBufferLayout layout;
  if (!ValidateBufferDescriptor(desc, dst_type, /*allow_linear=*/false,
                                &layout)) {
    return false;
  }
  if (layout.required_gpu_bytes == 0) {
    return true;
  }
  if (gpu_buffer == nullptr || host_memory == nullptr ||
      gpu_buffer_bytes < layout.required_gpu_bytes ||
      host_memory_bytes < layout.required_host_bytes ||
      !IsAligned(gpu_buffer, layout.gpu_align) ||
      !IsAligned(host_memory, layout.host_align)) {
    return false;
  }
  if (dst_type == kLiteRtElementTypeBool) {
    DownloadBoolFromBuffer(static_cast<const uint8_t*>(gpu_buffer), desc,
                           static_cast<uint8_t*>(host_memory));
  } else if (dst_type == kLiteRtElementTypeInt32) {
    DownloadFromBufferImpl<int32_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeFloat16) {
    DownloadFromBufferImpl<::ml_drift::half>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeInt8) {
    DownloadFromBufferImpl<int8_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeUInt8 ||
             dst_type == kLiteRtElementTypeInt4 ||
             dst_type == kLiteRtElementTypeUInt4) {
    DownloadFromBufferImpl<uint8_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeUInt32) {
    DownloadFromBufferImpl<uint32_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeInt64) {
    DownloadFromBufferImpl<int64_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeUInt64) {
    DownloadFromBufferImpl<uint64_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeInt16) {
    DownloadFromBufferImpl<int16_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeUInt16) {
    DownloadFromBufferImpl<uint16_t>(gpu_buffer, desc, host_memory);
  } else if (dst_type == kLiteRtElementTypeFloat32) {
    DownloadFromBufferImpl<float>(gpu_buffer, desc, host_memory);
  } else {
    return false;
  }
  return true;
}

}  // namespace litert::ml_drift
