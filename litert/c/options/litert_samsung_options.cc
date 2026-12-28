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

#include "litert/c/options/litert_samsung_options.h"

#include <cstdint>
#include <optional>
#include <string>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/internal/litert_toml_parser.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

struct LrtSamsungOptionsT {
  // Set to true when compile LLM.
  std::optional<bool> enable_large_model_support;
  std::optional<std::string> soc_model;
  std::optional<LrtSamsungOptionsPerformanceMode> performance_mode;
};

const char* LrtSamsungOptionsGetIdentifier() { return "samsung"; }

LiteRtStatus LrtCreateSamsungOptions(LrtSamsungOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *options = new LrtSamsungOptionsT;
  return kLiteRtStatusOk;
}

void LrtDestroySamsungOptions(LrtSamsungOptions options) {
  if (options != nullptr) {
    delete options;
  }
}

LiteRtStatus LrtCreateSamsungOptionsFromToml(const char* toml_payload,
                                             LrtSamsungOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(LrtCreateSamsungOptions(options));

  if (toml_payload == nullptr || toml_payload[0] == '\0') {
    return kLiteRtStatusOk;
  }

  LrtSamsungOptionsT& options_ref = **options;
  auto status = litert::internal::ParseToml(
      toml_payload,
      [&options_ref](absl::string_view key,
                     absl::string_view value) -> LiteRtStatus {
        if (key == "enable_large_model_support") {
          LITERT_ASSIGN_OR_RETURN(options_ref.enable_large_model_support,
                                  litert::internal::ParseTomlBool(value));
          return kLiteRtStatusOk;
        }
        if (key == "samsung_soc_model") {
          options_ref.soc_model = std::string(value);
          return kLiteRtStatusOk;
        }
        if (key == "performance_mode") {
          LITERT_ASSIGN_OR_RETURN(int64_t v,
                                  litert::internal::ParseTomlInt(value));
          return LrtSamsungOptionsSetPerformanceMode(
              &options_ref, static_cast<LrtSamsungOptionsPerformanceMode>(v));
        }
        return kLiteRtStatusOk;
      });

  if (status != kLiteRtStatusOk) {
    LrtDestroySamsungOptions(*options);
    *options = nullptr;
  }

  return status;
}

LiteRtStatus LrtGetOpaqueSamsungOptionsData(LrtSamsungOptions options,
                                            const char** identifier,
                                            void** payload,
                                            void (**payload_deleter)(void*)) {
  if (options == nullptr || identifier == nullptr || payload == nullptr ||
      payload_deleter == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  litert::internal::OptionsEncoder encoder;
  if (options->enable_large_model_support.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool(
        "enable_large_model_support", *options->enable_large_model_support));
  }
  if (options->soc_model.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("samsung_soc_model", *options->soc_model));
  }
  if (options->performance_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("performance_mode", *options->performance_mode));
  }

  *identifier = LrtSamsungOptionsGetIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);
  return kLiteRtStatusOk;
}

// enable_large_model_support ------------------------------------------------
LiteRtStatus LrtSamsungOptionsSetEnableLargeModelSupport(
    LrtSamsungOptions options, bool enable_large_model_support) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->enable_large_model_support = enable_large_model_support;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSamsungOptionsGetEnableLargeModelSupport(
    LrtSamsungOptions options, bool* enable_large_model_support) {
  if (options == nullptr || enable_large_model_support == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *enable_large_model_support =
      options->enable_large_model_support.value_or(false);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSamsungOptionsSetSocModel(LrtSamsungOptions options,
                                          const char* soc_model) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (soc_model != nullptr) {
    options->soc_model = std::string(soc_model);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSamsungOptionsGetSocModel(LrtSamsungOptions options,
                                          const char** soc_model) {
  if (options == nullptr || soc_model == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  static constexpr char kDefaultSocModel[] = "";
  *soc_model = options->soc_model.has_value() ? options->soc_model->c_str()
                                              : kDefaultSocModel;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSamsungOptionsSetPerformanceMode(
    LrtSamsungOptions options,
    LrtSamsungOptionsPerformanceMode performance_mode) {
  if (options == nullptr ||
      performance_mode < kLiteRtSamsungPerformanceModeLowPower ||
      performance_mode > kLiteRtSamsungPerformanceModePerformance) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->performance_mode = performance_mode;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtSamsungOptionsGetPerformanceMode(
    LrtSamsungOptions options,
    LrtSamsungOptionsPerformanceMode* performance_mode) {
  if (options == nullptr || performance_mode == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->performance_mode.has_value()) {
    return kLiteRtStatusErrorNotFound;
  }
  *performance_mode = *options->performance_mode;
  return kLiteRtStatusOk;
}
