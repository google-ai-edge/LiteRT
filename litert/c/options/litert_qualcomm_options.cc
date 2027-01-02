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
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/c/options/litert_qualcomm_options.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_options_encoder.h"
#include "litert/c/internal/litert_options_helper.h"
#include "litert/c/internal/litert_toml_parser.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_macros.h"

using litert::internal::ParseToml;

namespace {

struct CustomOpPackage {
  std::string name = "";
  std::string interface_provider = "";
  std::string compile_package_path = "";
  std::string dispatch_package_path = "";
  std::string target = "";
};

LiteRtStatus ParseCustomOpPackageValue(absl::string_view value,
                                       CustomOpPackage& package) {
  size_t start = 0;
  while (start <= value.size()) {
    const size_t end = value.find(';', start);
    const size_t token_end =
        (end == absl::string_view::npos) ? value.size() : end;
    absl::string_view token = value.substr(start, token_end - start);
    start = token_end + 1;

    if (token.empty()) {
      continue;
    }

    const size_t colon_pos = token.find(':');
    if (colon_pos == absl::string_view::npos) {
      return kLiteRtStatusErrorInvalidArgument;
    }

    const absl::string_view key = token.substr(0, colon_pos);
    const absl::string_view val = token.substr(colon_pos + 1);

    if (key == "name") {
      package.name = val;
    } else if (key == "interface_provider") {
      package.interface_provider = val;
    } else if (key == "compile_package_path") {
      package.compile_package_path = val;
    } else if (key == "dispatch_package_path") {
      package.dispatch_package_path = val;
    } else if (key == "target") {
      package.target = val;
    } else {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  return kLiteRtStatusOk;
}

}  // namespace

struct LrtQualcommOptionsT {
  std::optional<LrtQualcommOptionsLogLevel> log_level;
  std::optional<LrtQualcommOptionsProfiling> profiling;
  std::optional<bool> use_htp_preference;
  std::optional<bool> use_qint16_as_quint16;
  std::optional<bool> use_int64_bias_as_int32;
  std::optional<LrtQualcommOptionsBackend> qnn_backend;
  std::optional<bool> enable_weight_sharing;
  std::optional<bool> enable_just_in_time;
  std::optional<LrtQualcommOptionsOpNameFormat> op_name_format;
  std::optional<bool> use_conv_hmx;
  std::optional<bool> use_fold_relu;
  std::optional<bool> htp_dlbc;
  std::optional<bool> htp_dlbc_weights;
  std::optional<std::int32_t> htp_p_point;
  std::optional<std::int32_t> htp_weight_sharing_channel_tile_size;
  std::optional<LrtQualcommOptionsHtpPerformanceMode> htp_performance_mode;
  std::optional<LrtQualcommOptionsDspPerformanceMode> dsp_performance_mode;
  std::optional<LrtQualcommOptionsHtpPerfCtrlMode> htp_perf_ctrl_mode;
  std::optional<LrtQualcommOptionsHtpPdSession> htp_pd_session;
  std::optional<LrtQualcommOptionsDspPerfCtrlMode> dsp_perf_ctrl_mode;
  std::optional<LrtQualcommOptionsDspPdSession> dsp_pd_session;
  std::optional<LrtQualcommOptionsDspEncoding> dsp_encoding;
  std::optional<std::vector<std::int32_t>> dump_tensor_ids;
  std::optional<std::string> tensor_dump_dir;
  std::optional<std::string> ir_json_dir;
  std::optional<std::string> dlc_dir;
  std::optional<std::string> lpai_prepare_config;
  std::optional<std::string> graph_transform;
  std::optional<std::uint32_t> vtcm_size;
  std::optional<std::uint32_t> htp_device_id;
  std::optional<bool> htp_context_init_acceleration;
  std::optional<std::string> htp_concurrent_deserialization_patch_dir;
  std::optional<std::uint32_t> num_hvx_threads;
  std::optional<std::uint32_t> htp_file_read_memory_budget_mb;
  std::optional<LrtQualcommOptionsOptimizationLevel> optimization_level;
  std::optional<LrtQualcommOptionsGraphPriority> graph_priority;
  std::optional<std::string> saver_output_dir;
  std::optional<LrtQualcommOptionsGraphIOTensorMemType>
      graph_io_tensor_mem_type;
  std::optional<std::string> schematic_dir;
  std::optional<CustomOpPackage> custom_op_package;
  std::optional<LrtQualcommOptionsLpaiTarget> lpai_target;
  std::optional<std::uint32_t> lpai_fps;
  std::optional<std::uint32_t> lpai_ftrt_ratio;
  std::optional<LrtQualcommOptionsLpaiClientPerfType> lpai_client_perf_type;
  std::optional<LrtQualcommOptionsLpaiCoreAffinityType> lpai_core_affinity_type;
  std::optional<std::uint32_t> lpai_core_selection;
  std::optional<std::string> qnn_lib_dir;
  std::optional<std::string> dsp_skel_dir;
};

LiteRtStatus LrtCreateQualcommOptionsFromToml(const char* toml_payload,
                                              LrtQualcommOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  LrtQualcommOptions parsed_options = nullptr;
  if (LrtCreateQualcommOptions(&parsed_options) != kLiteRtStatusOk)
    return kLiteRtStatusErrorRuntimeFailure;

  auto status = ParseToml(
      toml_payload,
      [&parsed_options](absl::string_view key,
                        absl::string_view value) -> LiteRtStatus {
        LiteRtStatus status = kLiteRtStatusOk;
        if (key == "log_level") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLogLevel(
              parsed_options, static_cast<LrtQualcommOptionsLogLevel>(*v));
        } else if (key == "profiling") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetProfiling(
              parsed_options, static_cast<LrtQualcommOptionsProfiling>(*v));
        } else if (key == "use_htp_preference") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetUseHtpPreference(parsed_options, *v);
        } else if (key == "use_qint16_as_quint16") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetUseQint16AsQuint16(parsed_options, *v);
        } else if (key == "use_int64_bias_as_int32") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetUseInt64BiasAsInt32(parsed_options, *v);
        } else if (key == "qnn_backend") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetBackend(
              parsed_options, static_cast<LrtQualcommOptionsBackend>(*v));
        } else if (key == "enable_weight_sharing") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetEnableWeightSharing(parsed_options, *v);
        } else if (key == "enable_just_in_time") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return v.Error().Status();
          LrtQualcommOptionsSetEnableJustInTime(parsed_options, *v);
        } else if (key == "op_name_format") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetOpNameFormat(
              parsed_options,
              static_cast<LrtQualcommOptionsOpNameFormat>(*v));
        } else if (key == "use_conv_hmx") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetUseConvHMX(parsed_options, *v);
        } else if (key == "use_fold_relu") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetUseFoldReLU(parsed_options, *v);
        } else if (key == "htp_dlbc") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpDlbc(parsed_options, *v);
        } else if (key == "htp_dlbc_weights") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpDlbcWeights(parsed_options, *v);
        } else if (key == "htp_p_point") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpPPoint(parsed_options, *v);
        } else if (key == "htp_weight_sharing_channel_tile_size") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpWeightSharingChannelTileSize(
              parsed_options, *v);
        } else if (key == "htp_performance_mode") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpPerformanceMode(
              parsed_options,
              static_cast<LrtQualcommOptionsHtpPerformanceMode>(*v));
        } else if (key == "dsp_performance_mode") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetDspPerformanceMode(
              parsed_options,
              static_cast<LrtQualcommOptionsDspPerformanceMode>(*v));
        } else if (key == "htp_perf_ctrl_mode") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpPerfCtrlMode(
              parsed_options,
              static_cast<LrtQualcommOptionsHtpPerfCtrlMode>(*v));
        } else if (key == "htp_pd_session") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpPdSession(
              parsed_options, static_cast<LrtQualcommOptionsHtpPdSession>(*v));
        } else if (key == "dsp_perf_ctrl_mode") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetDspPerfCtrlMode(
              parsed_options,
              static_cast<LrtQualcommOptionsDspPerfCtrlMode>(*v));
        } else if (key == "dsp_pd_session") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetDspPdSession(
              parsed_options, static_cast<LrtQualcommOptionsDspPdSession>(*v));
        } else if (key == "dsp_encoding") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          if (*v < kLiteRtQualcommDspEncodingStatic ||
              *v > kLiteRtQualcommDspEncodingDynamic) {
            return kLiteRtStatusErrorInvalidArgument;
          }
          status = LrtQualcommOptionsSetDspEncoding(
              parsed_options, static_cast<LrtQualcommOptionsDspEncoding>(*v));
        } else if (key == "dump_tensor_ids") {
          auto parts = litert::internal::ParseTomlStringArray(value);
          if (!parts) return litert::ToLiteRtStatus(parts.Error().StatusCC());
          std::vector<int32_t> ids;
          for (auto& part : parts.Value()) {
            auto v = litert::internal::ParseTomlInt(part);
            if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
            ids.push_back(*v);
          }
          status = LrtQualcommOptionsSetDumpTensorIds(parsed_options,
                                                      ids.data(), ids.size());
        } else if (key == "tensor_dump_dir") {
          status = LrtQualcommOptionsSetTensorDumpDir(
              parsed_options, std::string(value).c_str());
        } else if (key == "ir_json_dir") {
          status = LrtQualcommOptionsSetIrJsonDir(parsed_options,
                                                  std::string(value).c_str());
        } else if (key == "dlc_dir") {
          status = LrtQualcommOptionsSetDlcDir(parsed_options,
                                               std::string(value).c_str());
        } else if (key == "lpai_prepare_config") {
          status = LrtQualcommOptionsSetLpaiPrepareConfig(
              parsed_options, std::string(value).c_str());
        } else if (key == "graph_transform") {
          status = LrtQualcommOptionsSetGraphTransform(
              parsed_options, std::string(value).c_str());
        } else if (key == "vtcm_size") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetVtcmSize(parsed_options,
                                                 static_cast<uint32_t>(*v));
        } else if (key == "htp_device_id") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpDeviceId(parsed_options,
                                                    static_cast<uint32_t>(*v));
        } else if (key == "htp_context_init_acceleration") {
          auto v = litert::internal::ParseTomlBool(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpContextInitAcceleration(
              parsed_options, *v);
        } else if (key == "htp_concurrent_deserialization_patch_dir") {
          status = LrtQualcommOptionsSetHtpConcurrentDeserializationPatchDir(
              parsed_options, std::string(value).c_str());
        } else if (key == "num_hvx_threads") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetNumHvxThreads(
              parsed_options, static_cast<uint32_t>(*v));
        } else if (key == "htp_file_read_memory_budget_mb") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetHtpFileReadMemoryBudgetMB(
              parsed_options, static_cast<uint32_t>(*v));
        } else if (key == "optimization_level") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetOptimizationLevel(
              parsed_options,
              static_cast<LrtQualcommOptionsOptimizationLevel>(*v));
        } else if (key == "graph_priority") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetGraphPriority(
              parsed_options, static_cast<LrtQualcommOptionsGraphPriority>(*v));
        } else if (key == "saver_output_dir") {
          status = LrtQualcommOptionsSetSaverOutputDir(
              parsed_options, std::string(value).c_str());
        } else if (key == "schematic_dir") {
          status = LrtQualcommOptionsSetSchematicDir(
              parsed_options, std::string(value).c_str());
        } else if (key == "graph_io_tensor_mem_type") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetGraphIOTensorMemType(
              parsed_options,
              static_cast<LrtQualcommOptionsGraphIOTensorMemType>(*v));
        } else if (key == "custom_op_package") {
          CustomOpPackage package;
          status = ParseCustomOpPackageValue(value, package);
          if (status == kLiteRtStatusOk) {
            parsed_options->custom_op_package = package;
          }
        } else if (key == "lpai_target") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLpaiTarget(
              parsed_options, static_cast<LrtQualcommOptionsLpaiTarget>(*v));
        } else if (key == "lpai_fps") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLpaiFps(parsed_options,
                                                static_cast<uint32_t>(*v));
        } else if (key == "lpai_ftrt_ratio") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLpaiFtrtRatio(
              parsed_options, static_cast<uint32_t>(*v));
        } else if (key == "lpai_client_perf_type") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLpaiClientPerfType(
              parsed_options,
              static_cast<LrtQualcommOptionsLpaiClientPerfType>(*v));
        } else if (key == "lpai_core_affinity_type") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLpaiCoreAffinityType(
              parsed_options,
              static_cast<LrtQualcommOptionsLpaiCoreAffinityType>(*v));
        } else if (key == "lpai_core_selection") {
          auto v = litert::internal::ParseTomlInt(value);
          if (!v) return litert::ToLiteRtStatus(v.Error().StatusCC());
          status = LrtQualcommOptionsSetLpaiCoreSelection(
              parsed_options, static_cast<uint32_t>(*v));
        } else if (key == "qnn_lib_dir") {
          status = LrtQualcommOptionsSetQnnLibDir(parsed_options,
                                                  std::string(value).c_str());
        } else if (key == "dsp_skel_dir") {
          status = LrtQualcommOptionsSetDspSkelDir(parsed_options,
                                                   std::string(value).c_str());
        }

        return status;
      });

  if (status != kLiteRtStatusOk) {
    LrtDestroyQualcommOptions(parsed_options);
    return status;
  }

  *options = parsed_options;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtCreateQualcommOptions(LrtQualcommOptions* options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *options = new LrtQualcommOptionsT;
  return kLiteRtStatusOk;
}

void LrtDestroyQualcommOptions(LrtQualcommOptions options) { delete options; }

LiteRtStatus LrtGetOpaqueQualcommOptionsData(LrtQualcommOptions options,
                                             const char** identifier,
                                             void** payload,
                                             void (**payload_deleter)(void*)) {
  if (options == nullptr || identifier == nullptr || payload == nullptr ||
      payload_deleter == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  litert::internal::OptionsEncoder encoder;
  if (options->log_level.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("log_level", static_cast<int>(*options->log_level)));
  }
  if (options->profiling.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("profiling", static_cast<int>(*options->profiling)));
  }
  if (options->use_htp_preference.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("use_htp_preference", *options->use_htp_preference));
  }
  if (options->use_qint16_as_quint16.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool("use_qint16_as_quint16",
                                              *options->use_qint16_as_quint16));
  }
  if (options->use_int64_bias_as_int32.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool(
        "use_int64_bias_as_int32", *options->use_int64_bias_as_int32));
  }
  if (options->qnn_backend.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "qnn_backend", static_cast<int>(*options->qnn_backend)));
  }
  if (options->enable_weight_sharing.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool("enable_weight_sharing",
                                              *options->enable_weight_sharing));
  }
  if (options->enable_just_in_time.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool("enable_just_in_time",
                                              *options->enable_just_in_time));
  }
  if (options->op_name_format.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "op_name_format", static_cast<int>(*options->op_name_format)));
  }
  if (options->use_conv_hmx.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("use_conv_hmx", *options->use_conv_hmx));
  }
  if (options->use_fold_relu.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("use_fold_relu", *options->use_fold_relu));
  }
  if (options->htp_dlbc.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeBool("htp_dlbc", *options->htp_dlbc));
  }
  if (options->htp_dlbc_weights.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("htp_dlbc_weights", *options->htp_dlbc_weights));
  }
  if (options->htp_p_point.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("htp_p_point", *options->htp_p_point));
  }
  if (options->htp_weight_sharing_channel_tile_size.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("htp_weight_sharing_channel_tile_size",
                          *options->htp_weight_sharing_channel_tile_size));
  }
  if (options->htp_performance_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("htp_performance_mode",
                          static_cast<int>(*options->htp_performance_mode)));
  }
  if (options->dsp_performance_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("dsp_performance_mode",
                          static_cast<int>(*options->dsp_performance_mode)));
  }
  if (options->htp_perf_ctrl_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "htp_perf_ctrl_mode", static_cast<int>(*options->htp_perf_ctrl_mode)));
  }
  if (options->htp_pd_session.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "htp_pd_session", static_cast<int>(*options->htp_pd_session)));
  }
  if (options->dsp_perf_ctrl_mode.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "dsp_perf_ctrl_mode", static_cast<int>(*options->dsp_perf_ctrl_mode)));
  }
  if (options->dsp_pd_session.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "dsp_pd_session", static_cast<int>(*options->dsp_pd_session)));
  }
  if (options->dsp_encoding.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "dsp_encoding", static_cast<int>(*options->dsp_encoding)));
  }
  if (options->dump_tensor_ids.has_value()) {
    std::vector<std::string> id_strings;
    id_strings.reserve(options->dump_tensor_ids->size());
    for (int32_t id : *options->dump_tensor_ids) {
      id_strings.push_back(absl::StrCat(id));
    }
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeStringArray("dump_tensor_ids", id_strings));
  }
  if (options->tensor_dump_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("tensor_dump_dir", *options->tensor_dump_dir));
  }
  if (options->ir_json_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("ir_json_dir", *options->ir_json_dir));
  }
  if (options->dlc_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString("dlc_dir", *options->dlc_dir));
  }
  if (options->graph_transform.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("graph_transform", *options->graph_transform));
  }
  if (options->vtcm_size.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt("vtcm_size", *options->vtcm_size));
  }
  if (options->htp_device_id.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("htp_device_id", *options->htp_device_id));
  }
  if (options->htp_context_init_acceleration.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeBool("htp_context_init_acceleration",
                           *options->htp_context_init_acceleration));
  }
  if (options->htp_concurrent_deserialization_patch_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        "htp_concurrent_deserialization_patch_dir",
        *options->htp_concurrent_deserialization_patch_dir));
  }
  if (options->num_hvx_threads.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("num_hvx_threads", *options->num_hvx_threads));
  }
  if (options->htp_file_read_memory_budget_mb.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("htp_file_read_memory_budget_mb",
                          *options->htp_file_read_memory_budget_mb));
  }
  if (options->optimization_level.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "optimization_level", static_cast<int>(*options->optimization_level)));
  }
  if (options->graph_priority.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "graph_priority", static_cast<int>(*options->graph_priority)));
  }
  if (options->saver_output_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("saver_output_dir", *options->saver_output_dir));
  }
  if (options->schematic_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("schematic_dir", *options->schematic_dir));
  }
  if (options->graph_io_tensor_mem_type.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "graph_io_tensor_mem_type",
        static_cast<int>(*options->graph_io_tensor_mem_type)));
  }
  if (options->custom_op_package.has_value()) {
    const auto& package = *options->custom_op_package;
    LITERT_RETURN_IF_ERROR(encoder.EncodeString(
        "custom_op_package",
        absl::StrCat("name:", package.name,
                     ";interface_provider:", package.interface_provider,
                     ";compile_package_path:", package.compile_package_path,
                     ";dispatch_package_path:", package.dispatch_package_path,
                     ";target:", package.target, ";")));
  }
  if (options->lpai_target.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt(
        "lpai_target", static_cast<int>(*options->lpai_target)));
  }
  if (options->lpai_fps.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt("lpai_fps", *options->lpai_fps));
  }
  if (options->lpai_ftrt_ratio.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("lpai_ftrt_ratio", *options->lpai_ftrt_ratio));
  }
  if (options->lpai_client_perf_type.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("lpai_client_perf_type",
                          static_cast<int>(*options->lpai_client_perf_type)));
  }
  if (options->lpai_core_affinity_type.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeInt("lpai_core_affinity_type",
                          static_cast<int>(*options->lpai_core_affinity_type)));
  }
  if (options->lpai_core_selection.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeInt("lpai_core_selection",
                                             *options->lpai_core_selection));
  }
  if (options->lpai_prepare_config.has_value()) {
    LITERT_RETURN_IF_ERROR(encoder.EncodeString("lpai_prepare_config",
                                                *options->lpai_prepare_config));
  }
  if (options->qnn_lib_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("qnn_lib_dir", *options->qnn_lib_dir));
  }
  if (options->dsp_skel_dir.has_value()) {
    LITERT_RETURN_IF_ERROR(
        encoder.EncodeString("dsp_skel_dir", *options->dsp_skel_dir));
  }
  *identifier = LrtQualcommOptionsGetIdentifier();
  litert::internal::MakeCStringPayload(encoder.Str(), payload, payload_deleter);

  return kLiteRtStatusOk;
}

const char* LrtQualcommOptionsGetIdentifier() { return "qualcomm"; }

// GLOBAL OPTIONS //////////////////////////////////////////////////////////////

// log_level -------------------------------------------------------------------

LiteRtStatus LrtQualcommOptionsSetLogLevel(
    LrtQualcommOptions options, LrtQualcommOptionsLogLevel log_level) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->log_level = log_level;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLogLevel(
    LrtQualcommOptions options, LrtQualcommOptionsLogLevel* log_level) {
  if (log_level == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *log_level = options->log_level.value_or(kLiteRtQualcommLogLevelInfo);

  return kLiteRtStatusOk;
}

// Profiling -------------------------------------------------------------------

LiteRtStatus LrtQualcommOptionsSetProfiling(
    LrtQualcommOptions options, LrtQualcommOptionsProfiling profiling) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->profiling = profiling;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetProfiling(
    LrtQualcommOptions options, LrtQualcommOptionsProfiling* profiling) {
  if (options == nullptr || profiling == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *profiling = options->profiling.value_or(kLiteRtQualcommProfilingOff);

  return kLiteRtStatusOk;
}

// Saver -------------------------------------------------------------------
LiteRtStatus LrtQualcommOptionsSetSaverOutputDir(LrtQualcommOptions options,
                                                 const char* saver_output_dir) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->saver_output_dir = saver_output_dir;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetSaverOutputDir(
    LrtQualcommOptions options, const char** saver_output_dir) {
  if (options == nullptr || saver_output_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *saver_output_dir = options->saver_output_dir.has_value()
                          ? options->saver_output_dir->c_str()
                          : "";

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetSchematicDir(LrtQualcommOptions options,
                                               const char* schematic_dir) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->schematic_dir = schematic_dir;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetSchematicDir(LrtQualcommOptions options,
                                               const char** schematic_dir) {
  if (options == nullptr || schematic_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *schematic_dir =
      options->schematic_dir.has_value() ? options->schematic_dir->c_str() : "";

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetCustomOpPackage(
    LrtQualcommOptions options, const char* name,
    const char* interface_provider, const char* compile_package_path,
    const char* dispatch_package_path, const char* target) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  CustomOpPackage package;
  package.name = name;
  package.interface_provider = interface_provider;
  package.compile_package_path = compile_package_path;
  package.dispatch_package_path = dispatch_package_path;
  package.target = target;

  options->custom_op_package = std::move(package);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetCustomOpPackage(
    LrtQualcommOptions options, const char** name,
    const char** interface_provider, const char** compile_package_path,
    const char** dispatch_package_path, const char** target) {
  if (options == nullptr || name == nullptr || interface_provider == nullptr ||
      compile_package_path == nullptr || dispatch_package_path == nullptr ||
      target == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  if (!options->custom_op_package.has_value()) {
    *name = "";
    *interface_provider = "";
    *compile_package_path = "";
    *dispatch_package_path = "";
    *target = "";
    return kLiteRtStatusOk;
  }

  const auto& package = *options->custom_op_package;
  *name = package.name.c_str();
  *interface_provider = package.interface_provider.c_str();
  *compile_package_path = package.compile_package_path.c_str();
  *dispatch_package_path = package.dispatch_package_path.c_str();
  *target = package.target.c_str();
  return kLiteRtStatusOk;
}

// COMPILATION OPTIONS /////////////////////////////////////////////////////////

LiteRtStatus LrtQualcommOptionsSetUseHtpPreference(LrtQualcommOptions options,
                                                   bool use_htp_preference) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // This option is deprecated and no-op.
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetUseHtpPreference(LrtQualcommOptions options,
                                                   bool* use_htp_preference) {
  if (use_htp_preference == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *use_htp_preference = options->use_htp_preference.value_or(false);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetUseQint16AsQuint16(
    LrtQualcommOptions options, bool use_qint16_as_quint16) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // This option is deprecated and no-op.
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetUseQint16AsQuint16(
    LrtQualcommOptions options, bool* use_qint16_as_quint16) {
  if (use_qint16_as_quint16 == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *use_qint16_as_quint16 = options->use_qint16_as_quint16.value_or(false);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetUseInt64BiasAsInt32(
    LrtQualcommOptions options, bool use_int64_bias_as_int32) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->use_int64_bias_as_int32 = use_int64_bias_as_int32;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetUseInt64BiasAsInt32(
    LrtQualcommOptions options, bool* use_int64_bias_as_int32) {
  if (use_int64_bias_as_int32 == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *use_int64_bias_as_int32 = options->use_int64_bias_as_int32.value_or(true);

  return kLiteRtStatusOk;
}

// enable_weight_sharing -------------------------------------------------------

LiteRtStatus LrtQualcommOptionsSetEnableWeightSharing(
    LrtQualcommOptions options, bool enable_weight_sharing) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->enable_weight_sharing = enable_weight_sharing;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetEnableWeightSharing(
    LrtQualcommOptions options, bool* enable_weight_sharing) {
  if (enable_weight_sharing == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *enable_weight_sharing = options->enable_weight_sharing.value_or(false);

  return kLiteRtStatusOk;
}

// enable_just_in_time
// -------------------------------------------------------------

LiteRtStatus LrtQualcommOptionsSetEnableJustInTime(LrtQualcommOptions options,
                                                   bool enable_just_in_time) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->enable_just_in_time = enable_just_in_time;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetEnableJustInTime(LrtQualcommOptions options,
                                                   bool* enable_just_in_time) {
  if (enable_just_in_time == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *enable_just_in_time = options->enable_just_in_time.value_or(false);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDumpTensorIds(LrtQualcommOptions options,
                                                const std::int32_t* ids,
                                                size_t number_of_ids) {
  if (options == nullptr || ids == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->dump_tensor_ids =
      std::vector<std::int32_t>(ids, ids + number_of_ids);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDumpTensorIds(LrtQualcommOptions options,
                                                const std::int32_t** ids,
                                                size_t* number_of_ids) {
  if (ids == nullptr || number_of_ids == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!options->dump_tensor_ids.has_value()) {
    *ids = nullptr;
    *number_of_ids = 0;
  } else {
    *ids = options->dump_tensor_ids->data();
    *number_of_ids = options->dump_tensor_ids->size();
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetUseConvHMX(LrtQualcommOptions options,
                                             bool use_conv_hmx) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->use_conv_hmx = use_conv_hmx;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetUseConvHMX(LrtQualcommOptions options,
                                             bool* use_conv_hmx) {
  if (use_conv_hmx == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *use_conv_hmx = options->use_conv_hmx.value_or(true);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetUseFoldReLU(LrtQualcommOptions options,
                                              bool use_fold_relu) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->use_fold_relu = use_fold_relu;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetUseFoldReLU(LrtQualcommOptions options,
                                              bool* use_fold_relu) {
  if (use_fold_relu == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *use_fold_relu = options->use_fold_relu.value_or(true);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetOpNameFormat(
    LrtQualcommOptions options,
    LrtQualcommOptionsOpNameFormat op_name_format) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->op_name_format = op_name_format;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetOpNameFormat(
    LrtQualcommOptions options,
    LrtQualcommOptionsOpNameFormat* op_name_format) {
  if (op_name_format == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *op_name_format = options->op_name_format.value_or(
      kLiteRtQualcommOpNameFormatBasic);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpDlbc(LrtQualcommOptions options,
                                          bool htp_dlbc) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_dlbc = htp_dlbc;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpDlbc(LrtQualcommOptions options,
                                          bool* htp_dlbc) {
  if (htp_dlbc == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_dlbc = options->htp_dlbc.value_or(false);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpDlbcWeights(LrtQualcommOptions options,
                                                 bool htp_dlbc_weights) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_dlbc_weights = htp_dlbc_weights;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpDlbcWeights(LrtQualcommOptions options,
                                                 bool* htp_dlbc_weights) {
  if (htp_dlbc_weights == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_dlbc_weights = options->htp_dlbc_weights.value_or(false);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetGraphIOTensorMemType(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphIOTensorMemType graph_io_tensor_mem_type) {
  if (options == nullptr ||
      graph_io_tensor_mem_type > kLiteRtQualcommGraphIOTensorMemTypeMemHandle ||
      graph_io_tensor_mem_type < kLiteRtQualcommGraphIOTensorMemTypeRaw) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->graph_io_tensor_mem_type = graph_io_tensor_mem_type;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetGraphIOTensorMemType(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphIOTensorMemType* graph_io_tensor_mem_type) {
  if (options == nullptr || graph_io_tensor_mem_type == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *graph_io_tensor_mem_type = options->graph_io_tensor_mem_type.value_or(
      kLiteRtQualcommGraphIOTensorMemTypeMemHandle);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpPPoint(LrtQualcommOptions options,
                                            std::int32_t htp_p_point) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_p_point = htp_p_point;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpPPoint(LrtQualcommOptions options,
                                            std::int32_t* htp_p_point) {
  if (htp_p_point == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_p_point = options->htp_p_point.value_or(0);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpWeightSharingChannelTileSize(
    LrtQualcommOptions options,
    std::int32_t htp_weight_sharing_channel_tile_size) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_weight_sharing_channel_tile_size =
      htp_weight_sharing_channel_tile_size;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpWeightSharingChannelTileSize(
    LrtQualcommOptions options,
    std::int32_t* htp_weight_sharing_channel_tile_size) {
  if (htp_weight_sharing_channel_tile_size == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_weight_sharing_channel_tile_size =
      options->htp_weight_sharing_channel_tile_size.value_or(0);

  return kLiteRtStatusOk;
}

// DISPATCH OPTIONS ////////////////////////////////////////////////////////////

LiteRtStatus LrtQualcommOptionsSetTensorDumpDir(LrtQualcommOptions options,
                                             const char* tensor_dump_dir) {
  if (options == nullptr || tensor_dump_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->tensor_dump_dir = tensor_dump_dir;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetTensorDumpDir(LrtQualcommOptions options,
                                             const char** tensor_dump_dir) {
  if (options == nullptr || tensor_dump_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *tensor_dump_dir = options->tensor_dump_dir.has_value()
                         ? options->tensor_dump_dir->c_str()
                         : "";
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerformanceMode htp_performance_mode) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_performance_mode = htp_performance_mode;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerformanceMode* htp_performance_mode) {
  if (options == nullptr || htp_performance_mode == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_performance_mode = options->htp_performance_mode.value_or(
      kLiteRtQualcommHtpPerformanceModeDefault);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDspPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerformanceMode dsp_performance_mode) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->dsp_performance_mode = dsp_performance_mode;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDspPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerformanceMode* dsp_performance_mode) {
  if (options == nullptr || dsp_performance_mode == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *dsp_performance_mode = options->dsp_performance_mode.value_or(
      kLiteRtQualcommDspPerformanceModeDefault);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerfCtrlMode htp_perf_ctrl_mode) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_perf_ctrl_mode = htp_perf_ctrl_mode;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerfCtrlMode* htp_perf_ctrl_mode) {
  if (options == nullptr || htp_perf_ctrl_mode == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_perf_ctrl_mode = options->htp_perf_ctrl_mode.value_or(
      kLiteRtQualcommHtpPerfCtrlModeManual);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpPdSession(
    LrtQualcommOptions options, LrtQualcommOptionsHtpPdSession htp_pd_session) {
  if (options == nullptr || htp_pd_session < kLiteRtQualcommHtpUnsignedPd ||
      htp_pd_session > kLiteRtQualcommHtpAdaptivePd) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_pd_session = htp_pd_session;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpPdSession(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPdSession* htp_pd_session) {
  if (options == nullptr || htp_pd_session == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_pd_session =
      options->htp_pd_session.value_or(kLiteRtQualcommHtpUnsignedPd);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDspPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerfCtrlMode dsp_perf_ctrl_mode) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->dsp_perf_ctrl_mode = dsp_perf_ctrl_mode;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDspPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerfCtrlMode* dsp_perf_ctrl_mode) {
  if (options == nullptr || dsp_perf_ctrl_mode == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *dsp_perf_ctrl_mode = options->dsp_perf_ctrl_mode.value_or(
      kLiteRtQualcommDspPerfCtrlModeManual);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDspPdSession(
    LrtQualcommOptions options, LrtQualcommOptionsDspPdSession dsp_pd_session) {
  if (options == nullptr || dsp_pd_session < kLiteRtQualcommDspUnsignedPd ||
      dsp_pd_session > kLiteRtQualcommDspAdaptivePd) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->dsp_pd_session = dsp_pd_session;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDspPdSession(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPdSession* dsp_pd_session) {
  if (options == nullptr || dsp_pd_session == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *dsp_pd_session =
      options->dsp_pd_session.value_or(kLiteRtQualcommDspUnsignedPd);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDspEncoding(
    LrtQualcommOptions options, LrtQualcommOptionsDspEncoding dsp_encoding) {
  if (options == nullptr ||
      dsp_encoding < kLiteRtQualcommDspEncodingStatic ||
      dsp_encoding > kLiteRtQualcommDspEncodingDynamic) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->dsp_encoding = dsp_encoding;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDspEncoding(
    LrtQualcommOptions options, LrtQualcommOptionsDspEncoding* dsp_encoding) {
  if (options == nullptr || dsp_encoding == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *dsp_encoding =
      options->dsp_encoding.value_or(kLiteRtQualcommDspEncodingStatic);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetIrJsonDir(LrtQualcommOptions options,
                                            const char* ir_json_dir) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->ir_json_dir = ir_json_dir;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetIrJsonDir(LrtQualcommOptions options,
                                            const char** ir_json_dir) {
  if (options == nullptr || ir_json_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *ir_json_dir =
      options->ir_json_dir.has_value() ? options->ir_json_dir->c_str() : "";

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDlcDir(LrtQualcommOptions options,
                                         const char* dlc_dir) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->dlc_dir = dlc_dir;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDlcDir(LrtQualcommOptions options,
                                         const char** dlc_dir) {
  if (options == nullptr || dlc_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *dlc_dir = options->dlc_dir.has_value() ? options->dlc_dir->c_str() : "";

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetLpaiPrepareConfig(
    LrtQualcommOptions options, const char* lpai_prepare_config) {
  if (options == nullptr || lpai_prepare_config == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_prepare_config = lpai_prepare_config;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiPrepareConfig(
    LrtQualcommOptions options, const char** lpai_prepare_config) {
  if (options == nullptr || lpai_prepare_config == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_prepare_config = options->lpai_prepare_config.has_value()
                             ? options->lpai_prepare_config->c_str()
                             : "";
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetGraphTransform(LrtQualcommOptions options,
                                                 const char* graph_transform) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->graph_transform = graph_transform;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetGraphTransform(LrtQualcommOptions options,
                                                 const char** graph_transform) {
  if (options == nullptr || graph_transform == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *graph_transform = options->graph_transform.has_value()
                         ? options->graph_transform->c_str()
                         : "";

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetVtcmSize(LrtQualcommOptions options,
                                           std::uint32_t vtcm_size) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->vtcm_size = vtcm_size;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetVtcmSize(LrtQualcommOptions options,
                                           std::uint32_t* vtcm_size) {
  if (options == nullptr || vtcm_size == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *vtcm_size = options->vtcm_size.value_or(0);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpDeviceId(LrtQualcommOptions options,
                                              std::uint32_t htp_device_id) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_device_id = htp_device_id;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpDeviceId(LrtQualcommOptions options,
                                              std::uint32_t* htp_device_id) {
  if (options == nullptr || htp_device_id == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *htp_device_id = options->htp_device_id.value_or(0);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpFileReadMemoryBudgetMB(
    LrtQualcommOptions options, std::uint32_t budget_mb) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->htp_file_read_memory_budget_mb = budget_mb;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpFileReadMemoryBudgetMB(
    LrtQualcommOptions options, std::uint32_t* budget_mb) {
  if (options == nullptr || budget_mb == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *budget_mb = options->htp_file_read_memory_budget_mb.value_or(0);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpContextInitAcceleration(
    LrtQualcommOptions options, bool htp_context_init_acceleration) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->htp_context_init_acceleration = htp_context_init_acceleration;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpContextInitAcceleration(
    LrtQualcommOptions options, bool* htp_context_init_acceleration) {
  if (options == nullptr || htp_context_init_acceleration == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *htp_context_init_acceleration =
      options->htp_context_init_acceleration.value_or(false);
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetHtpConcurrentDeserializationPatchDir(
    LrtQualcommOptions options, const char* patch_dir) {
  if (options == nullptr || patch_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  options->htp_concurrent_deserialization_patch_dir = patch_dir;
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetHtpConcurrentDeserializationPatchDir(
    LrtQualcommOptions options, const char** patch_dir) {
  if (options == nullptr || patch_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *patch_dir = options->htp_concurrent_deserialization_patch_dir.has_value()
                   ? options->htp_concurrent_deserialization_patch_dir->c_str()
                   : "";
  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetNumHvxThreads(LrtQualcommOptions options,
                                                std::uint32_t num_hvx_threads) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->num_hvx_threads = num_hvx_threads;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetNumHvxThreads(
    LrtQualcommOptions options, std::uint32_t* num_hvx_threads) {
  if (options == nullptr || num_hvx_threads == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *num_hvx_threads = options->num_hvx_threads.value_or(0);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetOptimizationLevel(
    LrtQualcommOptions options,
    LrtQualcommOptionsOptimizationLevel optimization_level) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->optimization_level = optimization_level;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetOptimizationLevel(
    LrtQualcommOptions options,
    LrtQualcommOptionsOptimizationLevel* optimization_level) {
  if (options == nullptr || optimization_level == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *optimization_level =
      options->optimization_level.value_or(kHtpOptimizeForInferenceO3);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetGraphPriority(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphPriority graph_priority) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->graph_priority = graph_priority;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetGraphPriority(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphPriority* graph_priority) {
  if (options == nullptr || graph_priority == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *graph_priority =
      options->graph_priority.value_or(kLiteRTQualcommGraphPriorityDefault);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetBackend(
    LrtQualcommOptions options, LrtQualcommOptionsBackend qnn_backend) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->qnn_backend = qnn_backend;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetBackend(
    LrtQualcommOptions options, LrtQualcommOptionsBackend* qnn_backend) {
  if (qnn_backend == nullptr || options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *qnn_backend = options->qnn_backend.value_or(kLiteRtQualcommBackendHtp);

  return kLiteRtStatusOk;
}

// LPAI OPTIONS ////////////////////////////////////////////////////////////////

LiteRtStatus LrtQualcommOptionsSetLpaiTarget(
    LrtQualcommOptions options, LrtQualcommOptionsLpaiTarget lpai_target) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_target = lpai_target;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiTarget(
    LrtQualcommOptions options, LrtQualcommOptionsLpaiTarget* lpai_target) {
  if (options == nullptr || lpai_target == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_target = options->lpai_target.value_or(kLiteRtQualcommLpaiTargetAdsp);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetLpaiFps(LrtQualcommOptions options,
                                          std::uint32_t lpai_fps) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_fps = lpai_fps;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiFps(LrtQualcommOptions options,
                                          std::uint32_t* lpai_fps) {
  if (options == nullptr || lpai_fps == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_fps = options->lpai_fps.value_or(1);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetLpaiFtrtRatio(LrtQualcommOptions options,
                                                std::uint32_t lpai_ftrt_ratio) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_ftrt_ratio = lpai_ftrt_ratio;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiFtrtRatio(
    LrtQualcommOptions options, std::uint32_t* lpai_ftrt_ratio) {
  if (options == nullptr || lpai_ftrt_ratio == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_ftrt_ratio = options->lpai_ftrt_ratio.value_or(10);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetLpaiClientPerfType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiClientPerfType lpai_client_perf_type) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_client_perf_type = lpai_client_perf_type;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiClientPerfType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiClientPerfType* lpai_client_perf_type) {
  if (options == nullptr || lpai_client_perf_type == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_client_perf_type = options->lpai_client_perf_type.value_or(
      kLiteRtQualcommLpaiClientPerfTypeDefault);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetLpaiCoreAffinityType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiCoreAffinityType lpai_core_affinity_type) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_core_affinity_type = lpai_core_affinity_type;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiCoreAffinityType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiCoreAffinityType* lpai_core_affinity_type) {
  if (options == nullptr || lpai_core_affinity_type == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_core_affinity_type = options->lpai_core_affinity_type.value_or(
      kLiteRtQualcommLpaiCoreAffinityTypeDefault);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetLpaiCoreSelection(
    LrtQualcommOptions options, std::uint32_t lpai_core_selection) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->lpai_core_selection = lpai_core_selection;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetLpaiCoreSelection(
    LrtQualcommOptions options, std::uint32_t* lpai_core_selection) {
  if (options == nullptr || lpai_core_selection == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *lpai_core_selection = options->lpai_core_selection.value_or(0);

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetQnnLibDir(LrtQualcommOptions options,
                                            const char* qnn_lib_dir) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->qnn_lib_dir = qnn_lib_dir;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetQnnLibDir(LrtQualcommOptions options,
                                            const char** qnn_lib_dir) {
  if (options == nullptr || qnn_lib_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *qnn_lib_dir =
      options->qnn_lib_dir.has_value() ? options->qnn_lib_dir->c_str() : "";

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsSetDspSkelDir(LrtQualcommOptions options,
                                             const char* dsp_skel_dir) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  options->dsp_skel_dir = dsp_skel_dir;

  return kLiteRtStatusOk;
}

LiteRtStatus LrtQualcommOptionsGetDspSkelDir(LrtQualcommOptions options,
                                             const char** dsp_skel_dir) {
  if (options == nullptr || dsp_skel_dir == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *dsp_skel_dir =
      options->dsp_skel_dir.has_value() ? options->dsp_skel_dir->c_str() : "";

  return kLiteRtStatusOk;
}
