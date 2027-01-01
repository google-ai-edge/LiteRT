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

#include "litert/c/options/litert_cpu_options.h"

#include <stdint.h>

#include <optional>
#include <string>

#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

struct LrtCpuOptions {
  std::optional<LiteRtCpuKernelMode> kernel_mode;
  std::optional<bool> enable_ynnpack;
  std::optional<std::string> ynnpack_allowed_ops;
  std::optional<int32_t> num_threads;
  std::optional<uint32_t> flags;
  std::optional<std::string> weight_cache_file_path;
  std::optional<int> weight_cache_file_descriptor;
  std::optional<bool> hint_fully_delegated_to_single_delegate;
};

namespace {

bool IsValidCpuKernelMode(LiteRtCpuKernelMode mode) {
  switch (mode) {
    case kLiteRtCpuKernelModeDelegate:
    case kLiteRtCpuKernelModeBuiltin:
    case kLiteRtCpuKernelModeReference:
      return true;
  }
  return false;
}

const char* CpuKernelModeToString(LiteRtCpuKernelMode mode) {
  switch (mode) {
    case kLiteRtCpuKernelModeDelegate:
      return "delegate";
    case kLiteRtCpuKernelModeBuiltin:
      return "builtin";
    case kLiteRtCpuKernelModeReference:
      return "reference";
  }
  return nullptr;
}

}  // namespace

LiteRtStatus LrtCreateCpuOptions(LrtCpuOptions** options) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  *options = new LrtCpuOptions();
  return kLiteRtStatusOk;
}

void LrtDestroyCpuOptions(LrtCpuOptions* options) { delete options; }

LiteRtStatus LrtGetOpaqueCpuOptionsData(const LrtCpuOptions* options,
                                        const char** identifier, void** payload,
                                        void (**payload_deleter)(void*)) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(identifier != nullptr, kLiteRtStatusErrorInvalidArgument,
                "identifier is null.");
  LITERT_ENSURE(payload != nullptr, kLiteRtStatusErrorInvalidArgument,
                "payload is null.");
  LITERT_ENSURE(payload_deleter != nullptr, kLiteRtStatusErrorInvalidArgument,
                "payload_deleter is null.");

  litert::internal::OptionsEncoder encoder;
  if (options->kernel_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        "kernel_mode", CpuKernelModeToString(*options->kernel_mode)));
  }
  if (options->enable_ynnpack.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("enable_ynnpack", *options->enable_ynnpack));
  }
  if (options->ynnpack_allowed_ops.has_value()) {
    absl::StrAppend(&toml_data,
                    absl::StrFormat("ynnpack_allowed_ops = \"%s\"\n",
                                    *options->ynnpack_allowed_ops));
  }
  if (options->num_threads.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("num_threads", *options->num_threads));
  }
  if (options->flags.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt("flags", *options->flags));
  }
  if (options->hint_fully_delegated_to_single_delegate.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("hint_fully_delegated_to_single_delegate",
                           *options->hint_fully_delegated_to_single_delegate));
  }
  if (options->weight_cache_file_path.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        "weight_cache_file_path", *options->weight_cache_file_path));
  }
  if (options->weight_cache_file_descriptor.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("weight_cache_file_descriptor",
                          *options->weight_cache_file_descriptor));
  }

  *identifier = LrtGetCpuOptionsIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);

  return kLiteRtStatusOk;
}

// The identifier is shared with LiteRT runtimes built from other versions and
// must stay "xnnpack" (historical name), even though the options also cover
// other CPU backends.
const char* LrtGetCpuOptionsIdentifier() { return "xnnpack"; }

LiteRtStatus LrtSetCpuOptionsKernelMode(LrtCpuOptions* options,
                                        LiteRtCpuKernelMode mode) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(IsValidCpuKernelMode(mode), kLiteRtStatusErrorInvalidArgument,
                "kernel mode is invalid.");
  options->kernel_mode = mode;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsKernelMode(const LrtCpuOptions* options,
                                        LiteRtCpuKernelMode* const mode) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(mode != nullptr, kLiteRtStatusErrorInvalidArgument,
                "mode is null.");
  if (!options->kernel_mode.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *mode = *options->kernel_mode;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsEnableYNNPack(LrtCpuOptions* options,
                                           bool enable_ynnpack) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  options->enable_ynnpack = enable_ynnpack;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsEnableYNNPack(const LrtCpuOptions* options,
                                           bool* const enable_ynnpack) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(enable_ynnpack != nullptr, kLiteRtStatusErrorInvalidArgument,
                "enable_ynnpack is null.");
  if (!options->enable_ynnpack.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *enable_ynnpack = *options->enable_ynnpack;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsYNNPackAllowedOps(LrtCpuOptions* options,
                                               const char* allowed_ops) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(allowed_ops != nullptr, kLiteRtStatusErrorInvalidArgument,
                "allowed_ops is null.");
  options->ynnpack_allowed_ops = std::string(allowed_ops);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsYNNPackAllowedOps(const LrtCpuOptions* options,
                                               const char** const allowed_ops) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(allowed_ops != nullptr, kLiteRtStatusErrorInvalidArgument,
                "allowed_ops is null.");
  if (!options->ynnpack_allowed_ops.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *allowed_ops = options->ynnpack_allowed_ops->c_str();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsNumThread(LrtCpuOptions* options,
                                       int num_threads) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  options->num_threads = num_threads;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsNumThread(const LrtCpuOptions* options,
                                       int* const num_threads) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(num_threads != nullptr, kLiteRtStatusErrorInvalidArgument,
                "num_threads is null.");
  if (!options->num_threads.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *num_threads = *options->num_threads;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsXNNPackFlags(LrtCpuOptions* options,
                                          uint32_t flags) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  options->flags = flags;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsHintFullyDelegatedToSingleDelegate(
    LrtCpuOptions* options, bool hint_fully_delegated_to_single_delegate) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  options->hint_fully_delegated_to_single_delegate =
      hint_fully_delegated_to_single_delegate;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsXNNPackFlags(const LrtCpuOptions* options,
                                          uint32_t* const flags) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(flags != nullptr, kLiteRtStatusErrorInvalidArgument,
                "flags is null.");
  if (!options->flags.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *flags = *options->flags;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsXnnPackWeightCachePath(LrtCpuOptions* options,
                                                    const char* path) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(path != nullptr, kLiteRtStatusErrorInvalidArgument,
                "path is null.");
  if (options->weight_cache_file_descriptor.has_value()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->weight_cache_file_path = std::string(path);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsXnnPackWeightCachePath(
    const LrtCpuOptions* options, const char** const path) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(path != nullptr, kLiteRtStatusErrorInvalidArgument,
                "path is null.");
  if (!options->weight_cache_file_path.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *path = options->weight_cache_file_path->c_str();
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSetCpuOptionsXnnPackWeightCacheFileDescriptor(
    LrtCpuOptions* options, int fd) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  if (options->weight_cache_file_path.has_value()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->weight_cache_file_descriptor = fd;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtGetCpuOptionsXnnPackWeightCacheFileDescriptor(
    const LrtCpuOptions* options, int* const fd) {
  LITERT_ENSURE(options != nullptr, kLiteRtStatusErrorInvalidArgument,
                "options is null.");
  LITERT_ENSURE(fd != nullptr, kLiteRtStatusErrorInvalidArgument,
                "fd is null.");
  if (!options->weight_cache_file_descriptor.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *fd = *options->weight_cache_file_descriptor;
  return kLiteRtStatusOk;
}
