#ifndef LITERT_VENDORS_AMD_AMD_BUFFER_TYPE_H_
#define LITERT_VENDORS_AMD_AMD_BUFFER_TYPE_H_

// The LiteRT tensor buffer type of AMD device memory (hipMalloc).
// libLiteRtDispatch_AMD.so implements it through the custom tensor buffer
// handlers interface, and MIGraphX programs read and write such buffers without
// a copy.
//
// 100..199 (kLiteRtTensorBufferTypeUserCustomBuffer..End) are left to vendors;
// 100 is OpenVINO's and 101 NVIDIA's CUDA buffers, and registering other
// handlers under a used number fails. The value is part of the interface to
// applications: do not change it.

#include "litert/c/litert_tensor_buffer_types.h"

namespace amd {

inline constexpr LiteRtTensorBufferType kHipTensorBufferType =
    static_cast<LiteRtTensorBufferType>(
        kLiteRtTensorBufferTypeUserCustomBuffer + 2);

}  // namespace amd

#endif  // LITERT_VENDORS_AMD_AMD_BUFFER_TYPE_H_
