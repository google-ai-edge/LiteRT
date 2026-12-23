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

#include <cstdint>
#include <limits>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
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

}  // namespace litert::ml_drift
