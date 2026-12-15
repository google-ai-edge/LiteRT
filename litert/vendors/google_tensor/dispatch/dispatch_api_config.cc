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

#include "litert/vendors/google_tensor/dispatch/dispatch_api_config.h"

#include <cstdio>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/google_tensor/dispatch/google_tensor_buffer.h"
#include "litert/vendors/google_tensor/dispatch/sb_api.h"
#include "litert/vendors/google_tensor/dispatch/sb_api_features.h"

namespace litert::google_tensor {

namespace {

// Indicates whether `InitializeDispatchApiConfig` has been called.
//
// NOTE: all constants are expected to be initialized in
// `InitializeDispatchApiConfig`.
bool TheDispatchApiConfigIsInitialized = false;

// Aborts the calling process if the Dispatch API config is not initialized,
// else a nop.
#define CHECK_DISPATCH_API_CONFIG_INIT()                      \
  do {                                                        \
    if (!TheDispatchApiConfigIsInitialized) {                 \
      LITERT_FATAL("Dispatch API config is not initialized"); \
    }                                                         \
  } while (0)

// Google Tensor Dispatch API build ID.
char TheBuildId[256];

// Capabilities of the available SouthBound implementation.
int TheCapabilities = 0;

// Supported tensor buffer types in default order (platform default first,
// `kGoogleTensorBuffer` appended when managed allocation is supported).
absl::NoDestructor<std::vector<LiteRtTensorBufferType>>
    TheSupportedTensorBufferTypes;

// Supported tensor buffer types in coherent-preferred order
// (`kGoogleTensorBuffer` first when managed allocation is supported).
absl::NoDestructor<std::vector<LiteRtTensorBufferType>>
    TheCoherentSupportedTensorBufferTypes;

// Whether SouthBound reports DMA-BUF registration capability (enables
// registering imported `kGoogleTensorBuffer` instances even in processes that
// cannot open `/dev/dma_heap/system`).
bool TheDmaBufRegistrationSupported = false;

}  // namespace

LiteRtStatus InitializeDispatchApiConfig(
    LiteRtEnvironmentOptions environment_options, LiteRtOptions options) {
  const char* sb_api_version = thrGetVendorApiVersion();
  const char* sb_vendor_id = thrGetVendorId();
  snprintf(TheBuildId, sizeof(TheBuildId),
           "GoogleTensor Dispatch API version %d.%d.%d, SB API version %s, "
           "vendor id: %s",
           LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
           LITERT_API_VERSION_PATCH, sb_api_version, sb_vendor_id);

  TheCapabilities = kLiteRtDispatchCapabilitiesBasic;
  if (GoogleTensorSouthBoundFeatureSupported(
          GoogleTensorSouthBoundFeature::kRobustFences)) {
    TheCapabilities |= kLiteRtDispatchCapabilitiesAsync;
    // SouthBound 0.21.0+ supports multiple in-flight async invocations.
    if (GoogleTensorSouthBoundMajorVersion() > 0 ||
        GoogleTensorSouthBoundMinorVersion() >= 21) {
      TheCapabilities |= kLiteRtDispatchCapabilitiesMultiInflightAsync;
    }
  }
  if (GoogleTensorSouthBoundFeatureSupported(
          GoogleTensorSouthBoundFeature::kIndexedNodeBinding)) {
    TheCapabilities |= kLiteRtDispatchCapabilitiesGraph;
  }

  std::vector<LiteRtTensorBufferType> base_types = {
#if LITERT_HAS_AHWB_SUPPORT
      kLiteRtTensorBufferTypeAhwb,
#endif
  };
  TheDmaBufRegistrationSupported = false;
#if LITERT_HAS_DMABUF_SUPPORT
  if (GoogleTensorSouthBoundFeatureSupported(
          GoogleTensorSouthBoundFeature::kDmaBufRegistration)) {
    base_types.push_back(kLiteRtTensorBufferTypeDmaBuf);
    TheDmaBufRegistrationSupported = true;
  }
#endif
  if (base_types.empty()) {
    base_types.push_back(kLiteRtTensorBufferTypeHostMemory);
  }

  *TheSupportedTensorBufferTypes = base_types;
  *TheCoherentSupportedTensorBufferTypes = std::move(base_types);
  if (TheDmaBufRegistrationSupported && IsGoogleTensorBufferSupported()) {
    TheSupportedTensorBufferTypes->push_back(
        kLiteRtTensorBufferTypeGoogleTensorBuffer);
    TheCoherentSupportedTensorBufferTypes->insert(
        TheCoherentSupportedTensorBufferTypes->begin(),
        kLiteRtTensorBufferTypeGoogleTensorBuffer);
  }

  TheDispatchApiConfigIsInitialized = true;
  return kLiteRtStatusOk;
}

const char* absl_nonnull GetTheBuildId() {
  CHECK_DISPATCH_API_CONFIG_INIT();
  return TheBuildId;
}

int GetTheCapabilities() {
  CHECK_DISPATCH_API_CONFIG_INIT();
  return TheCapabilities;
}

absl::Span<const LiteRtTensorBufferType> GetTheSupportedTensorBufferTypes(
    bool prefer_coherent) {
  CHECK_DISPATCH_API_CONFIG_INIT();
  return prefer_coherent ? *TheCoherentSupportedTensorBufferTypes
                         : *TheSupportedTensorBufferTypes;
}

bool IsTensorBufferTypeSupported(LiteRtTensorBufferType type) {
  CHECK_DISPATCH_API_CONFIG_INIT();
  if (type == kLiteRtTensorBufferTypeGoogleTensorBuffer) {
    return TheDmaBufRegistrationSupported;
  }
  return absl::c_linear_search(*TheSupportedTensorBufferTypes, type);
}

}  // namespace litert::google_tensor
