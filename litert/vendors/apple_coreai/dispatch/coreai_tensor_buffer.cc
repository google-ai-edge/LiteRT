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

#include "litert/vendors/apple_coreai/dispatch/coreai_tensor_buffer.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai {

const char* MapElementType(LiteRtElementType type) {
  switch (type) {
    case kLiteRtElementTypeFloat32:
      return "float32";
    case kLiteRtElementTypeFloat16:
      return "float16";
    case kLiteRtElementTypeInt64:
      return "int64";
    case kLiteRtElementTypeInt32:
      return "int32";
    case kLiteRtElementTypeInt16:
      return "int16";
    case kLiteRtElementTypeInt8:
      return "int8";
    case kLiteRtElementTypeUInt64:
      return "uint64";
    case kLiteRtElementTypeUInt32:
      return "uint32";
    case kLiteRtElementTypeUInt16:
      return "uint16";
    case kLiteRtElementTypeUInt8:
      return "uint8";
    case kLiteRtElementTypeBool:
      return "bool";
    default:
      return "unknown";
  }
}

bool IsBindableElementType(LiteRtElementType type) {
  return absl::string_view(MapElementType(type)) != "unknown";
}

Expected<LiteRtElementType> MapLcaiElementType(schema::LcaiElementType type) {
  switch (type) {
    case schema::LcaiElementType_FLOAT32:
      return kLiteRtElementTypeFloat32;
    case schema::LcaiElementType_FLOAT16:
      return kLiteRtElementTypeFloat16;
    case schema::LcaiElementType_INT32:
      return kLiteRtElementTypeInt32;
    case schema::LcaiElementType_UINT8:
      return kLiteRtElementTypeUInt8;
    case schema::LcaiElementType_INT64:
      return kLiteRtElementTypeInt64;
    case schema::LcaiElementType_BOOL:
      return kLiteRtElementTypeBool;
    case schema::LcaiElementType_INT16:
      return kLiteRtElementTypeInt16;
    case schema::LcaiElementType_INT8:
      return kLiteRtElementTypeInt8;
    case schema::LcaiElementType_UINT64:
      return kLiteRtElementTypeUInt64;
    case schema::LcaiElementType_UINT32:
      return kLiteRtElementTypeUInt32;
    case schema::LcaiElementType_UINT16:
      return kLiteRtElementTypeUInt16;
    case schema::LcaiElementType_INT4:
      return kLiteRtElementTypeInt4;
    case schema::LcaiElementType_INT2:
      return kLiteRtElementTypeInt2;
  }
  return Error(kLiteRtStatusErrorUnsupported,
               absl::StrFormat("Unsupported LCAI element type: %d",
                               static_cast<int>(type)));
}

Expected<void> ValidateTensorTypeAgainstPortSpec(
    const LiteRtRankedTensorType& tensor_type, const LcaiPortSpec& port_spec) {
  LITERT_ASSIGN_OR_RETURN(LiteRtElementType expected_type,
                          MapLcaiElementType(port_spec.element_type));
  if (tensor_type.element_type != expected_type) {
    return Error(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat(
            "Port '%s' element type mismatch: tensor has %d, manifest expects "
            "%d",
            port_spec.name, static_cast<int>(tensor_type.element_type),
            static_cast<int>(expected_type)));
  }
  if (tensor_type.layout.rank != port_spec.shape.size()) {
    return Error(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrFormat(
            "Port '%s' rank mismatch: tensor has rank %u, manifest expects %zu",
            port_spec.name, tensor_type.layout.rank, port_spec.shape.size()));
  }
  for (size_t i = 0; i < port_spec.shape.size(); ++i) {
    const int64_t actual_dim = tensor_type.layout.dimensions[i];
    const int64_t expected_dim = port_spec.shape[i];
    if (actual_dim != expected_dim) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrFormat("Port '%s' dimension %zu mismatch: tensor has %d, "
                          "manifest expects %d",
                          port_spec.name, i, actual_dim, expected_dim));
    }
  }
  return {};
}

Expected<size_t> DenseBufferSize(const LiteRtRankedTensorType& type) {
  const auto& layout = type.layout;
  if (layout.rank > LITERT_TENSOR_MAX_RANK) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Tensor rank exceeds limit");
  }
  size_t element_bytes = 0;
  switch (type.element_type) {
    case kLiteRtElementTypeFloat32:
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
      element_bytes = 4;
      break;
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
      element_bytes = 2;
      break;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
      element_bytes = 8;
      break;
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeBool:
      element_bytes = 1;
      break;
    default:
      return Error(kLiteRtStatusErrorUnsupported, "Unsupported tensor dtype");
  }
  bool empty = false;
  for (unsigned int i = 0; i < layout.rank; ++i) {
    if (layout.dimensions[i] < 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Dynamic or negative tensor dimensions are unsupported");
    }
    empty |= layout.dimensions[i] == 0;
  }
  if (empty) {
    return size_t{0};
  }
  size_t elements = 1;
  for (int i = static_cast<int>(layout.rank) - 1; i >= 0; --i) {
    const size_t dim = static_cast<size_t>(layout.dimensions[i]);
    if (layout.has_strides && dim > 1 && layout.strides[i] != elements) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "Only dense tensor strides are supported");
    }
    if (dim > static_cast<size_t>(std::numeric_limits<intptr_t>::max()) /
                  element_bytes / elements) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Tensor byte size overflow");
    }
    elements *= dim;
  }
  return elements * element_bytes;
}

namespace {

LiteRtStatus BridgeStatus(int status, const char* error) {
  if (status != 0) {
    LITERT_LOG(LITERT_ERROR, "%s",
               error != nullptr ? error : "CoreAI owned buffer error");
  }
  std::free(const_cast<char*>(error));
  return status == 0 ? kLiteRtStatusOk : kLiteRtStatusErrorRuntimeFailure;
}

LiteRtStatus CreateOwnedBuffer(LiteRtGpuDeviceId /*device_id*/,
                               LiteRtGpuQueueId /*queue_id*/,
                               const LiteRtRankedTensorType* type,
                               LiteRtTensorBufferType buffer_type, size_t bytes,
                               size_t packed_bytes, HwMemoryInfoPtr* result) {
  if (result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *result = nullptr;
  if (type == nullptr || buffer_type != kCoreAiOwnedTensorBuffer) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto size = DenseBufferSize(*type);
  if (!size) {
    return size.Error().Status();
  }
  if (bytes < *size ||
      (packed_bytes != 0 && packed_bytes != *size && packed_bytes != bytes)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const char* error = nullptr;
  CoreAiBufferHandle handle = CoreAiOwnedBufferCreate(
      type->layout.dimensions, static_cast<int>(type->layout.rank),
      MapElementType(type->element_type), bytes, &error);
  if (handle == nullptr) {
    return BridgeStatus(-1, error);
  }
  auto* info = new (std::nothrow) HwMemoryInfo{handle, handle};
  if (info == nullptr) {
    CoreAiBufferDestroy(handle);
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  *result = info;
  return kLiteRtStatusOk;
}

// Creates a view of `type` onto the first `bytes` of the existing owned buffer
// `source` (e.g. a smaller context bucket's KV cache aliasing the largest one).
// The view retains the underlying storage itself, so it stays valid if the
// source buffer is destroyed first, and is released by `DestroyOwnedBuffer`
// like any owned buffer.
LiteRtStatus ImportOwnedBuffer(LiteRtGpuDeviceId /*device_id*/,
                               LiteRtGpuQueueId /*queue_id*/,
                               const LiteRtRankedTensorType* type,
                               LiteRtTensorBufferType buffer_type,
                               HwMemoryHandle source, size_t bytes,
                               size_t packed_bytes, HwMemoryInfoPtr* result) {
  if (result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *result = nullptr;
  if (type == nullptr || source == nullptr ||
      buffer_type != kCoreAiOwnedTensorBuffer) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto size = DenseBufferSize(*type);
  if (!size) {
    return size.Error().Status();
  }
  if (bytes < *size ||
      (packed_bytes != 0 && packed_bytes != *size && packed_bytes != bytes)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // `CoreAiOwnedBufferView` rejects views that exceed the source's capacity.
  const char* error = nullptr;
  CoreAiBufferHandle view = CoreAiOwnedBufferView(
      source, type->layout.dimensions, static_cast<int>(type->layout.rank),
      MapElementType(type->element_type), /*byte_offset=*/0, bytes, &error);
  if (view == nullptr) {
    BridgeStatus(-1, error);
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* info = new (std::nothrow) HwMemoryInfo{view, view};
  if (info == nullptr) {
    CoreAiBufferDestroy(view);
    return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  *result = info;
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyOwnedBuffer(HwMemoryInfoPtr info) {
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  CoreAiBufferDestroy(info->memory_handle);
  delete info;
  return kLiteRtStatusOk;
}

LiteRtStatus LockOwnedBuffer(HwMemoryInfoPtr info,
                             LiteRtTensorBufferLockMode mode, void** pointer) {
  if (info == nullptr || pointer == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const char* error = nullptr;
  int status = CoreAiOwnedBufferLock(info->memory_handle,
                                     static_cast<int>(mode), pointer, &error);
  return BridgeStatus(status, error);
}

LiteRtStatus UnlockOwnedBuffer(HwMemoryInfoPtr info) {
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const char* error = nullptr;
  int status = CoreAiOwnedBufferUnlock(info->memory_handle, &error);
  return BridgeStatus(status, error);
}

LiteRtStatus ClearOwnedBuffer(HwMemoryInfoPtr info) {
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const char* error = nullptr;
  int status = CoreAiOwnedBufferClear(info->memory_handle, &error);
  return BridgeStatus(status, error);
}

}  // namespace

const LiteRtCustomTensorBufferHandlersDef_V1 coreai_tensor_buffer_handlers = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .create_func = CreateOwnedBuffer,
    .destroy_func = DestroyOwnedBuffer,
    .lock_func = LockOwnedBuffer,
    .unlock_func = UnlockOwnedBuffer,
    .clear_func = ClearOwnedBuffer,
    .import_func = ImportOwnedBuffer,
    .device_tag = kLiteRtEnvOptionTagNull,
    .queue_tag = kLiteRtEnvOptionTagNull,
    .num_supported_buffer_types = 1,
    .supported_buffer_types = {kCoreAiOwnedTensorBuffer},
};

}  // namespace litert::apple_coreai
