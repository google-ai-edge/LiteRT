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
//
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
// <open-source-office@arm.com> SPDX-License-Identifier: Apache-2.0
//

#include "litert/c/options/litert_arm_vulkan_ml_options.h"

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/internal/litert_toml_parser.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_macros.h"

struct LrtArmVulkanMLOptionsT {
  bool enable_just_in_time = false;
  bool dump_op_timings = false;
  bool float_fallback = true;
};

const char* LrtArmVulkanMLOptionsGetIdentifier() { return "ArmVulkanML"; }

LiteRtStatus LrtCreateArmVulkanMLOptions(LrtArmVulkanMLOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *options = new LrtArmVulkanMLOptionsT;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtCreateArmVulkanMLOptionsFromToml(
    const char* toml_payload, LrtArmVulkanMLOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(LrtCreateArmVulkanMLOptions(options));

  if (toml_payload == nullptr || toml_payload[0] == '\0') {
    return kLiteRtStatusOk;
  }

  LrtArmVulkanMLOptionsT& options_ref = **options;
  auto status = litert::internal::ParseToml(
      toml_payload,
      [&options_ref](absl::string_view key,
                     absl::string_view value) -> LiteRtStatus {
        if (key == "enable_just_in_time") {
          LITERT_ASSIGN_OR_RETURN(options_ref.enable_just_in_time,
                                  litert::internal::ParseTomlBool(value));
        } else if (key == "dump_op_timings") {
          LITERT_ASSIGN_OR_RETURN(options_ref.dump_op_timings,
                                  litert::internal::ParseTomlBool(value));
        } else if (key == "float_fallback") {
          LITERT_ASSIGN_OR_RETURN(options_ref.float_fallback,
                                  litert::internal::ParseTomlBool(value));
        }
        return kLiteRtStatusOk;
      });

  if (status != kLiteRtStatusOk) {
    LrtDestroyArmVulkanMLOptions(*options);
    *options = nullptr;
  }

  return status;
}

void LrtDestroyArmVulkanMLOptions(LrtArmVulkanMLOptions options) {
  delete options;
}

LiteRtStatus LrtGetOpaqueArmVulkanMLOptionsData(
    LrtArmVulkanMLOptions options, const char** identifier, void** payload,
    void (**payload_deleter)(void*)) {
  if (options == nullptr || identifier == nullptr || payload == nullptr ||
      payload_deleter == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  litert::internal::OptionsEncoder encoder;
  LITERT_RETURN_IF_ERROR(
      encoder.EncodeBool("enable_just_in_time", options->enable_just_in_time));
  LITERT_RETURN_IF_ERROR(
      encoder.EncodeBool("dump_op_timings", options->dump_op_timings));
  LITERT_RETURN_IF_ERROR(
      encoder.EncodeBool("float_fallback", options->float_fallback));

  *identifier = LrtArmVulkanMLOptionsGetIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtArmVulkanMLOptionsSetEnableJustInTime(
    LrtArmVulkanMLOptions options, bool enable_just_in_time) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->enable_just_in_time = enable_just_in_time;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtArmVulkanMLOptionsGetEnableJustInTime(
    LrtArmVulkanMLOptions options, bool* enable_just_in_time) {
  if (options == nullptr || enable_just_in_time == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *enable_just_in_time = options->enable_just_in_time;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtArmVulkanMLOptionsSetDumpOpTimings(
    LrtArmVulkanMLOptions options, bool dump_op_timings) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->dump_op_timings = dump_op_timings;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtArmVulkanMLOptionsGetDumpOpTimings(
    LrtArmVulkanMLOptions options, bool* dump_op_timings) {
  if (options == nullptr || dump_op_timings == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *dump_op_timings = options->dump_op_timings;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtArmVulkanMLOptionsSetFloatFallback(
    LrtArmVulkanMLOptions options, bool enable) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->float_fallback = enable;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtArmVulkanMLOptionsGetFloatFallback(
    LrtArmVulkanMLOptions options, bool* enabled) {
  if (options == nullptr || enabled == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *enabled = options->float_fallback;
  return kLiteRtStatusOk;
}
