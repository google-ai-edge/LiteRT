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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_BUFFER_HANDLER_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_BUFFER_HANDLER_UTILS_H_

#include <cstddef>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace litert::ml_drift {

// Creates a ML Drift tensor descriptor from the given LiteRT tensor type and
// buffer type.
absl::StatusOr<::ml_drift::TensorDescriptor> CreateTensorDescriptor(
    const LiteRtRankedTensorType& tensor_type,
    LiteRtTensorBufferType buffer_type);

// Converts the data in `host_memory` and stores in `desc`.
void ConvertDataToDescriptor(void* host_memory,
                             ::ml_drift::TensorDescriptor& desc,
                             LiteRtElementType src_type);
// Converts the data in `desc` and stores in `host_memory`.
void ConvertDataFromDescriptor(const ::ml_drift::TensorDescriptor& desc,
                               void* host_memory, LiteRtElementType dst_type);

// Converts the data in `host_memory` directly into a CPU-accessible GPU buffer
// described by `desc`, avoiding an intermediate descriptor buffer allocation.
// Both `host_memory` and `gpu_buffer` must be aligned to their respective
// element types (`src_type` on host and `desc.GetDataType()` on GPU), and
// `kLiteRtElementTypeBool` transfers raw bytes normalized to 0/1.
// Returns true on success or false if pointers are null or misaligned,
// `host_memory_bytes` is smaller than the logical tensor byte size,
// `gpu_buffer_bytes` is smaller than `desc.GetMemorySizeInBytes()`, or `desc` /
// `src_type` has an incompatible dtype, unsupported storage/layout, or
// overflowing bounds.
bool ConvertDataToBuffer(const void* host_memory, size_t host_memory_bytes,
                         const ::ml_drift::TensorDescriptor& desc,
                         LiteRtElementType src_type, void* gpu_buffer,
                         size_t gpu_buffer_bytes);

// Converts data directly from a CPU-accessible GPU buffer described by `desc`
// into `host_memory`, avoiding an intermediate descriptor buffer allocation.
// Both `gpu_buffer` and `host_memory` must be aligned to their respective
// element types (`desc.GetDataType()` on GPU and `dst_type` on host), and
// `kLiteRtElementTypeBool` transfers raw bytes normalized to 0/1.
// Returns true on success or false if pointers are null or misaligned,
// `gpu_buffer_bytes` is smaller than `desc.GetMemorySizeInBytes()`,
// `host_memory_bytes` is smaller than the logical tensor byte size, or `desc` /
// `dst_type` has an incompatible dtype, unsupported storage/layout, or
// overflowing bounds.
bool ConvertDataFromBuffer(const void* gpu_buffer, size_t gpu_buffer_bytes,
                           const ::ml_drift::TensorDescriptor& desc,
                           void* host_memory, size_t host_memory_bytes,
                           LiteRtElementType dst_type);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_BUFFER_HANDLER_UTILS_H_
