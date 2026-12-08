// Copyright 2024 Google LLC.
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

#include <stdio.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_op_options.h"
#include "litert/c/options/litert_google_tensor_options.h"
#include "litert/c/options/litert_google_tensor_options_type.h"
#include "litert/cc/internal/litert_c_types_printing.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_opaque_options_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_serialize.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/google_tensor/adapter.h"
// copybara:uncomment_begin(google-only)
// #ifdef BUILD_FOR_3P
// #include "litert/vendors/google_tensor/compiler/google_tensor_options_3p.pb.h"
// #else
// copybara:uncomment_end
#include "litert/vendors/google_tensor/compiler/google_tensor_options.pb.h"
// copybara:uncomment_begin(google-only)
// #endif  // BUILD_FOR_3P
// copybara:uncomment_end
#include "google/protobuf/text_format.h"  // from @com_google_protobuf
#include "re2/re2.h"  // from @com_googlesource_code_re2
#include "tflite/converter/schema/schema_generated.h"

//
// Configurations
//

using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    DeviceType;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    GoogleTensorCompilerConfig;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    GoogleTensorOptions;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    GoogleTensorOptionsShardingIntensity;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    GoogleTensorOptionsTruncationType;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    OpFilter;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    OpFilters;

namespace google_tensor {

constexpr char kPluginManufacturer[] = "Google";

constexpr const char* kPluginSocModels[] = {
    "Tensor_G3",
    "Tensor_G4",
    "Tensor_G5",
    "Tensor_G6",
    // copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
    // "Tensor_G7",
// #endif  // !BUILD_FOR_3P
    // copybara:uncomment_end
};  // get the name for plugin soc model

LiteRtStatus GetDeviceType(absl::string_view soc_model,
                           DeviceType* device_type) {
  if (soc_model == "Tensor_G3") {
    *device_type = ::third_party::odml::litert::litert::vendors::google_tensor::
        compiler::DEVICE_TYPE_TENSOR_G3;
  } else if (soc_model == "Tensor_G4") {
    *device_type = ::third_party::odml::litert::litert::vendors::google_tensor::
        compiler::DEVICE_TYPE_TENSOR_G4;
  } else if (soc_model == "Tensor_G5") {
    *device_type = ::third_party::odml::litert::litert::vendors::google_tensor::
        compiler::DEVICE_TYPE_TENSOR_G5;
  } else if (soc_model == "Tensor_G6") {
    *device_type = ::third_party::odml::litert::litert::vendors::google_tensor::
        compiler::DEVICE_TYPE_TENSOR_G6;
    // copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
  // } else if (soc_model == "Tensor_G7") {
    // *device_type = ::third_party::odml::litert::litert::vendors::google_tensor::
        // compiler::DEVICE_TYPE_TENSOR_G7;
// #endif  // !BUILD_FOR_3P
    // copybara:uncomment_end
  } else {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

constexpr LiteRtOpCode kUnSupportedOps[] = {
    kLiteRtOpCodeTflAssignVariable,
    kLiteRtOpCodeTflBidirectionalSequenceLstm,
    kLiteRtOpCodeTflBroadcastArgs,
    kLiteRtOpCodeTflBucketize,
    kLiteRtOpCodeTflCallOnce,
    kLiteRtOpCodeTflComplexAbs,
    kLiteRtOpCodeTflConv3dTranspose,
    kLiteRtOpCodeTflDensify,
    kLiteRtOpCodeTflFakeQuant,
    kLiteRtOpCodeTflHashtable,
    kLiteRtOpCodeTflHashtableFind,
    kLiteRtOpCodeTflHashtableImport,
    kLiteRtOpCodeTflHashtableSize,
    kLiteRtOpCodeTflImag,
    kLiteRtOpCodeTflLocalResponseNormalization,
    kLiteRtOpCodeTflMatrixDiag,
    kLiteRtOpCodeTflMatrixSetDiag,
    kLiteRtOpCodeTflMultinomial,
    kLiteRtOpCodeTflNonMaxSuppressionV4,
    kLiteRtOpCodeTflNonMaxSuppressionV5,
    kLiteRtOpCodeTflRandomStandardNormal,
    kLiteRtOpCodeTflRandomUniform,
    kLiteRtOpCodeTflRank,
    kLiteRtOpCodeTflReadVariable,
    kLiteRtOpCodeTflReal,
    kLiteRtOpCodeTflReduceProd,
    kLiteRtOpCodeTflReverseSequence,
    kLiteRtOpCodeTflRfft2d,
    kLiteRtOpCodeTflSegmentSum,
    kLiteRtOpCodeTflShape,
    kLiteRtOpCodeTflSparseToDense,
    kLiteRtOpCodeTflSvdf,
    kLiteRtOpCodeTflUnidirectionalSequenceRnn,
    kLiteRtOpCodeTflUnique,
    kLiteRtOpCodeTflUnsortedSegmentMax,
    kLiteRtOpCodeTflUnsortedSegmentMin,
    kLiteRtOpCodeTflUnsortedSegmentProd,
    kLiteRtOpCodeTflUnsortedSegmentSum,
    kLiteRtOpCodeTflVarHandle,
    kLiteRtOpCodeTflWhere,
    kLiteRtOpCodeTflCustom,
    kLiteRtOpCodeShloScatter,
    kLiteRtOpCodeShloWindow,
};

constexpr const char* kSupportedStableHloCompositeOps[] = {
    "odml.rms_norm", "odml.group_norm", "odml.scaled_dot_product_attention"};
// clang format on

constexpr auto kNumPluginSocModels =
    sizeof(kPluginSocModels) / sizeof(kPluginSocModels[0]);

constexpr int kDefaultMaxLoggedOffloadReasons = 5;
constexpr char kMaxLoggedOffloadReasonsEnvVar[] =
    "LITERT_MAX_LOGGED_OFFLOAD_REASONS";

}  // namespace google_tensor

LiteRtStatus LrtOptionsToGoogleTensorOptions(
    LrtGoogleTensorOptions lrt_options,
    third_party::odml::litert::litert::vendors::google_tensor::compiler::
        GoogleTensorOptions& google_tensor_options) {
  // FLOAT TRUNCATION TYPE
  LrtGoogleTensorOptionsTruncationType float_trunc;
  LITERT_RETURN_IF_ERROR(
      LrtGoogleTensorOptionsGetFloatTruncationType(lrt_options, &float_trunc));
  switch (float_trunc) {
    case kLiteRtGoogleTensorFloatTruncationTypeAuto:
      google_tensor_options.set_float_truncation_type(
          GoogleTensorOptionsTruncationType::FLOAT_TRUNCATION_TYPE_AUTO);
      break;
    case kLiteRtGoogleTensorFloatTruncationTypeNoTruncation:
      google_tensor_options.set_float_truncation_type(
          GoogleTensorOptionsTruncationType::
              FLOAT_TRUNCATION_TYPE_NO_TRUNCATION);
      break;
    case kLiteRtGoogleTensorFloatTruncationTypeBfloat16:
      google_tensor_options.set_float_truncation_type(
          GoogleTensorOptionsTruncationType::FLOAT_TRUNCATION_TYPE_BFLOAT16);
      break;
    case kLiteRtGoogleTensorFloatTruncationTypeHalf:
      google_tensor_options.set_float_truncation_type(
          GoogleTensorOptionsTruncationType::FLOAT_TRUNCATION_TYPE_HALF);
      break;
  }

  // INT64 TO INT32 TRUNCATION
  bool int64_to_int32;
  LITERT_RETURN_IF_ERROR(LrtGoogleTensorOptionsGetInt64ToInt32Truncation(
      lrt_options, &int64_to_int32));
  google_tensor_options.set_int64_to_int32_truncation(int64_to_int32);

  // DUMP OP TIMINGS
  bool dump_op_timings;
  LITERT_RETURN_IF_ERROR(
      LrtGoogleTensorOptionsGetDumpOpTimings(lrt_options, &dump_op_timings));
  google_tensor_options.set_dump_op_timings(dump_op_timings);

  // ENABLE LARGE MODEL SUPPORT
  bool enable_large_model_support;
  LITERT_RETURN_IF_ERROR(LrtGoogleTensorOptionsGetEnableLargeModelSupport(
      lrt_options, &enable_large_model_support));
  google_tensor_options.set_enable_large_model_support(
      enable_large_model_support);

  // ENABLE 4BIT COMPILATION
  bool enable_4bit;
  LITERT_RETURN_IF_ERROR(LrtGoogleTensorOptionsGetEnable4BitCompilation(
      lrt_options, &enable_4bit));
  google_tensor_options.set_enable_four_bit_compilation(enable_4bit);

  // SHARDING INTENSITY
  LrtGoogleTensorOptionsShardingIntensity sharding_intensity;
  LITERT_RETURN_IF_ERROR(LrtGoogleTensorOptionsGetShardingIntensity(
      lrt_options, &sharding_intensity));
  switch (sharding_intensity) {
    case kLiteRtGoogleTensorShardingIntensityMinimal:
      google_tensor_options.set_sharding_intensity(
          GoogleTensorOptionsShardingIntensity::SHARDING_INTENSITY_MINIMAL);
      break;
    case kLiteRtGoogleTensorShardingIntensityModerate:
      google_tensor_options.set_sharding_intensity(
          GoogleTensorOptionsShardingIntensity::SHARDING_INTENSITY_MODERATE);
      break;
    case kLiteRtGoogleTensorShardingIntensityExtensive:
      google_tensor_options.set_sharding_intensity(
          GoogleTensorOptionsShardingIntensity::SHARDING_INTENSITY_EXTENSIVE);
      break;
    case kLiteRtGoogleTensorShardingIntensityMaximum:
      google_tensor_options.set_sharding_intensity(
          GoogleTensorOptionsShardingIntensity::SHARDING_INTENSITY_MAXIMUM);
      break;
    default:
      google_tensor_options.set_sharding_intensity(
          GoogleTensorOptionsShardingIntensity::SHARDING_INTENSITY_UNSPECIFIED);
      break;
  }

  // ENABLE DYNAMIC RANGE QUANTIZATION
  bool enable_drq;
  LITERT_RETURN_IF_ERROR(
      LrtGoogleTensorOptionsGetEnableDynamicRangeQuantization(lrt_options,
                                                              &enable_drq));
  google_tensor_options.set_enable_dynamic_range_quantization(enable_drq);

  // OP FILTERS PROTO TEXT FILE
  const char* op_filters_path;
  LITERT_RETURN_IF_ERROR(
      LrtGoogleTensorOptionsGetOpFiltersProto(lrt_options, &op_filters_path));
  google_tensor_options.set_op_filters_proto(op_filters_path);

  // EXTRA OPTIONS PATH
  const char* extra_options_path;
  LITERT_RETURN_IF_ERROR(LrtGoogleTensorOptionsGetExtraOptionsPath(
      lrt_options, &extra_options_path));
  google_tensor_options.set_extra_options_path(extra_options_path);

  // EXTRA OPTIONS
  const char* extra_options;
  LITERT_RETURN_IF_ERROR(
      LrtGoogleTensorOptionsGetExtraOptions(lrt_options, &extra_options));
  google_tensor_options.set_extra_options(extra_options);

  // copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
  // // EXPERIMENTAL ENABLE INPUT VALIDATOR
  // bool experimental_enable_input_validator;
  // LITERT_RETURN_IF_ERROR(
      // LrtGoogleTensorOptionsGetExperimentalEnableInputValidator(
          // lrt_options, &experimental_enable_input_validator));
  // google_tensor_options.set_experimental_enable_input_validator(
      // experimental_enable_input_validator);
// #endif  // !BUILD_FOR_3P
  // copybara:uncomment_end

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginVersion(LiteRtApiVersion* api_version) {
  if (api_version == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s", "api_version is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  api_version->major = LITERT_API_VERSION_MAJOR;
  api_version->minor = LITERT_API_VERSION_MINOR;
  api_version->patch = LITERT_API_VERSION_PATCH;
  return kLiteRtStatusOk;
}

const char* LiteRtGetCompilerPluginSocManufacturer() {
  return google_tensor::kPluginManufacturer;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtHwAccelerators* supported_hardware) {
  if (!compiler_plugin || !supported_hardware) {
    LITERT_LOG(LITERT_ERROR, "%s",
               "compiler_plugin or supported_hardware is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  *supported_hardware = kLiteRtHwAcceleratorNpu;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtParamIndex* num_supported_soc_models) {
  if (compiler_plugin == nullptr || num_supported_soc_models == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s",
               "compiler_plugin or num_supported_soc_models is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_supported_soc_models = google_tensor::kNumPluginSocModels;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (compiler_plugin == nullptr ||
      soc_model_idx >= google_tensor::kNumPluginSocModels ||
      soc_model_name == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s",
               "compiler_plugin or soc_model_idx or soc_model_name is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  *soc_model_name = google_tensor::kPluginSocModels[soc_model_idx];
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (compiler_plugin == nullptr || sdk_version == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s", "compiler_plugin or sdk_version is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  // No-op implementation for Google Tensor plugin.
  // TODO: Add the SDK version to the plugin.
  *sdk_version = "";
  return kLiteRtStatusOk;
}

//
// Compiled Result Definition
//

struct LiteRtCompiledResultT {
  std::vector<std::string> byte_codes;
  std::vector<std::string> per_op_data;
  bool one_byte_code_per_call = false;
};

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  if (!compiled_result || !byte_code || !byte_code_size) {
    LITERT_LOG(LITERT_ERROR, "%s",
               "compiled_result or byte_code or byte_code_size is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (byte_code_idx >= compiled_result->byte_codes.size()) {
    LITERT_LOG(LITERT_ERROR, "byte_code_idx (%d) is out of bounds (size %d)",
               static_cast<int>(byte_code_idx),
               static_cast<int>(compiled_result->byte_codes.size()));
    return kLiteRtStatusErrorIndexOOB;
  }
  *byte_code = compiled_result->byte_codes[byte_code_idx].data();
  *byte_code_size = compiled_result->byte_codes[byte_code_idx].size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (!compiled_result || !num_byte_code) {
    LITERT_LOG(LITERT_ERROR, "%s",
               "compiled_result or num_byte_code is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_byte_code = compiled_result->byte_codes.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultCallInfo(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex call_idx,
    const void** call_info, size_t* call_info_size,
    LiteRtParamIndex* byte_code_idx) {
  if (!compiled_result || !call_info || !call_info_size) {
    LITERT_LOG(LITERT_ERROR, "%s",
               "compiled_result or call_info or call_info_size is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  } else if (call_idx >= compiled_result->per_op_data.size()) {
    LITERT_LOG(LITERT_ERROR, "%s", "call_idx is out of bounds");
    return kLiteRtStatusErrorIndexOOB;
  }

  *call_info = compiled_result->per_op_data.at(call_idx).data();
  *call_info_size = compiled_result->per_op_data.at(call_idx).size();
  *byte_code_idx = compiled_result->one_byte_code_per_call ? call_idx : 0;

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompiledResultCalls(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_calls) {
  if (!compiled_result || !num_calls) {
    LITERT_LOG(LITERT_ERROR, "%s", "compiled_result or num_calls is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_calls = compiled_result->per_op_data.size();
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompiledResult(LiteRtCompiledResult compiled_result) {
  delete compiled_result;
}

//
// Plugin Definition
//

// Plugins can hold state.
class LiteRtCompilerPluginT {
 public:
  explicit LiteRtCompilerPluginT(const LiteRtCompilerContext* ctx,
                                 LiteRtEnvironmentOptions env,
                                 LiteRtOptions options)
      : ctx_(ctx) {
    if (options) {
      opts_ = litert::internal::OptionsWrapper(
          litert::internal::ContextWrapper(ctx), options,
          litert::OwnHandle::kNo);
      if (opts_) {
        opq_ = opts_->GetOpaqueOptions();
      }
    }
    LITERT_LOG(LITERT_INFO, "%s", "Loading Google Tensor Compiler Adapter");
    // TODO(b/508022996): Refactor LiteRtCompilerPluginT to avoid initialization
    // in constructor.
    adapter_or_ = litert::google_tensor::Adapter::Create(
        /*shared_library_dir=*/std::nullopt);
  }

  litert::Expected<LrtGoogleTensorOptions> CreateGoogleTensorOptions() const {
    litert::Expected<LrtGoogleTensorOptions> google_tensor_opts =
        litert::Error(kLiteRtStatusErrorNotFound, "No options found");

    if (opq_) {
      auto target_opq_status =
          opq_->FindOpaqueOptions(LrtGoogleTensorOptionsGetIdentifier());
      if (target_opq_status) {
        const char* payload =
            static_cast<const char*>(target_opq_status.Value());
        LrtGoogleTensorOptions options;
        auto status = LrtCreateGoogleTensorOptionsFromToml(payload, &options);
        if (status == kLiteRtStatusOk) {
          google_tensor_opts = options;
        } else {
          google_tensor_opts =
              litert::Error(status, "Failed to parse Google Tensor options");
        }
      }
    }

    if (!google_tensor_opts) {
      LITERT_LOG(LITERT_INFO, "%s",
                 "No custom google tensor options found, creating default "
                 "options");
      LrtGoogleTensorOptions options;
      auto status = LrtCreateGoogleTensorOptions(&options);
      if (status == kLiteRtStatusOk) {
        google_tensor_opts = options;
      } else {
        google_tensor_opts = litert::Error(
            status, "Failed to create default Google Tensor options");
      }
    }

    return google_tensor_opts;
  }

  ::litert::Expected<litert::internal::OpaqueOptionsWrapper>&
  GetOpaqueOptions() {
    return opq_;
  }
  void SetLiteRtVersion(LiteRtApiVersion v) { litert_version_ = v; }
  LiteRtApiVersion GetLiteRtVersion() const { return litert_version_; }
  const LiteRtCompilerContext* ctx() const { return ctx_; }

  litert::Expected<litert::google_tensor::Adapter*> GetAdapter() {
    if (!adapter_or_) {
      return adapter_or_.Error();
    }
    return adapter_or_->get();
  }

  LiteRtStatus ReadOpFilters(const std::string& path,
                             OpFilters& op_filters) const {
    if (path.empty()) {
      return kLiteRtStatusOk;
    }

#if defined(__ANDROID__) || defined(__APPLE__)
    // On Android and iOS, google::protobuf::TextFormat is not supported
    // due to the use of Proto Lite. We will skip loading OpFilters
    // from a textproto file on these platforms.
    LITERT_LOG(LITERT_INFO,
               "OpFilters textproto parsing is disabled on mobile platforms.");
    // Return OK, effectively using default/empty OpFilters.
    return kLiteRtStatusOk;
#else
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
      LITERT_LOG(LITERT_ERROR, "Failed to open OpFilters file: %s",
                 path.c_str());
      return kLiteRtStatusErrorNotFound;
    }

    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string proto_text = ss.str();

    if (!google::protobuf::TextFormat::ParseFromString(proto_text, &op_filters)) {
      LITERT_LOG(LITERT_ERROR, "Failed to parse OpFilters proto text from: %s",
                 path.c_str());
      return kLiteRtStatusErrorInvalidArgument;
    }
    return kLiteRtStatusOk;
#endif
  }

 private:
  const LiteRtCompilerContext* ctx_;
  litert::Expected<litert::internal::OptionsWrapper> opts_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null options");
  litert::Expected<litert::internal::OpaqueOptionsWrapper> opq_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null opaque options");
  LiteRtApiVersion litert_version_{LITERT_API_VERSION_MAJOR,
                                   LITERT_API_VERSION_MINOR,
                                   LITERT_API_VERSION_PATCH};
  litert::Expected<litert::google_tensor::Adapter::Ptr> adapter_or_;
};

LiteRtStatus LiteRtCreateCompilerPlugin(
    const LiteRtCompilerContext* compiler_context,
    LiteRtCompilerPlugin* compiler_plugin, LiteRtEnvironmentOptions env,
    LiteRtOptions options) {
  LiteRtPropagateMinLoggerSeverityWithCompilerContext(compiler_context, env);

  *compiler_plugin = new LiteRtCompilerPluginT(compiler_context, env, options);
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin compiler_plugin) {
  if (compiler_plugin == nullptr) {
    return;
  }
  delete compiler_plugin;
}

namespace google_tensor {

// Enum to indicate the outcome of applying filters to an operation.
enum class FilterOutcome {
  // Filters indicate the operation should run on the TPU.
  kRunOnTpu,
  // Filters indicate the operation should NOT run on the TPU and should
  // fall back to another delegate or CPU.
  kDoNotRunOnTpu,
};

// Applies the OpFilters to the given op and returns whether the filters
// indicate the op should run on TPU or not.
FilterOutcome GetFilterOutcome(const litert::compiler::Op& op,
                               const OpFilters& op_filters) {
  const auto& filters = op_filters.filters();
  // If there are no filters or op outputs to match against, run on TPU if
  // filter behavior is `MATCHES_NOT_RUN_ON_TPU`, otherwise do not run on TPU.
  if (filters.empty() || op.Outputs().empty()) {
    return op_filters.filter_behavior() == OpFilters::MATCHES_NOT_RUN_ON_TPU
               ? FilterOutcome::kRunOnTpu
               : FilterOutcome::kDoNotRunOnTpu;
  }
  if (op_filters.filter_behavior() == OpFilters::MATCHES_NOT_RUN_ON_TPU) {
    // Blocklist behavior: If any filter matches, do not run on TPU.
    for (const auto& filter : filters) {
      if (filter.op_name_pattern().empty()) {
        LITERT_LOG(LITERT_WARNING, "Empty op_name_pattern in OpFilter.");
        continue;
      }
      for (const auto& output : op.Outputs()) {
        const auto& tensor_name = output.Name();
        if (RE2::FullMatch(tensor_name, filter.op_name_pattern())) {
          LITERT_LOG(LITERT_INFO,
                     "Op with output tensor '%.*s' will NOT RUN ON TPU "
                     "due to MATCHES_NOT_RUN_ON_TPU filter pattern '%s'",
                     static_cast<int>(tensor_name.length()), tensor_name.data(),
                     filter.op_name_pattern().c_str());
          return FilterOutcome::kDoNotRunOnTpu;
        }
      }
    }
    // No filter matched -> run on TPU.
    return FilterOutcome::kRunOnTpu;
  } else {
    // Allowlist behavior: If any filter matches, run on TPU.
    for (const auto& filter : filters) {
      if (filter.op_name_pattern().empty()) {
        LITERT_LOG(LITERT_WARNING, "Empty op_name_pattern in OpFilter.");
        continue;
      }
      for (const auto& output : op.Outputs()) {
        const auto& tensor_name = output.Name();
        if (RE2::FullMatch(tensor_name, filter.op_name_pattern())) {
          LITERT_LOG(LITERT_INFO,
                     "Op with output tensor '%.*s' will RUN ON TPU "
                     "due to MATCHES_RUN_ON_TPU filter pattern '%s'",
                     static_cast<int>(tensor_name.length()), tensor_name.data(),
                     filter.op_name_pattern().c_str());
          return FilterOutcome::kRunOnTpu;
        }
      }
    }
    // No filter matched -> do not run on TPU.
    return FilterOutcome::kDoNotRunOnTpu;
  }
}

bool IsGroupNormCompositeOpSupported(const litert::compiler::Op& op) {
  // Google Tensor's `odml.group_norm` lowering requires 3 inputs
  // `(input, scale, bias)` and 1 output. Reject composite ops with fewer
  // operands (e.g. bias-free LayerNorm) so LiteRT inlines their decomposition
  // subgraph.
  const size_t num_inputs = op.Inputs().size();
  const size_t num_outputs = op.Outputs().size();
  if (num_inputs != 3 || num_outputs != 1) {
    LITERT_LOG(
        LITERT_INFO,
        "Unsupported odml.group_norm composite: expected 3 inputs and 1 "
        "output, got %zu inputs and %zu outputs.",
        num_inputs, num_outputs);
    return false;
  }
  return true;
}

bool IsShloCompositeOpSupported(const litert::compiler::Op& op) {
  if (op.Code() == kLiteRtOpCodeShloComposite) {
    const char* custom_op_name = nullptr;
    if (op.ctx() == nullptr ||
        op.ctx()->get_shlo_composite_op_name == nullptr ||
        op.ctx()->get_shlo_composite_op_name(op.Get(), &custom_op_name) !=
            kLiteRtStatusOk ||
        custom_op_name == nullptr) {
      return false;
    }
    if (strcmp(custom_op_name, "odml.group_norm") == 0) {
      return IsGroupNormCompositeOpSupported(op);
    }
    // check if the name of the composite op is in the list of
    // kSupportedStableHloCompositeOps.
    for (auto supported_op : kSupportedStableHloCompositeOps) {
      if (strcmp(supported_op, custom_op_name) == 0) {
        return true;
      }
    }
    LITERT_LOG(LITERT_INFO, "unsupported composite op: %s", custom_op_name);
  }
  return false;
}

bool IsOpSupported(const litert::compiler::Op& op, const OpFilters& op_filters,
                   absl::string_view op_filters_path = "",
                   std::string* offload_reason = nullptr) {
  // Check if the composite op is supported.
  if (op.Code() == kLiteRtOpCodeShloComposite) {
    if (!IsShloCompositeOpSupported(op)) {
      if (offload_reason != nullptr) {
        *offload_reason = "Composite operation is not supported.";
      }
      return false;
    }
  } else {
    // Check if the op is in the list of unsupported ops.
    for (auto unsupported_op : kUnSupportedOps) {
      if (unsupported_op == op.Code()) {
        if (offload_reason != nullptr) {
          *offload_reason = "Op is not supported on the Google Tensor NPU.";
        }
        return false;
      }
    }
  }

  // Check against user-defined OpFilters. An op is supported for TPU
  // delegation if the filters outcome is kRunOnTpu.
  if (GetFilterOutcome(op, op_filters) != FilterOutcome::kRunOnTpu) {
    if (offload_reason != nullptr) {
      *offload_reason = op_filters_path.empty()
                            ? "Excluded by user-provided op filter."
                            : absl::StrCat(
                                  "Excluded by user-provided op filter (",
                                  op_filters_path, ").");
    }
    return false;
  }
  return true;
}

}  // namespace google_tensor

namespace {

using OpCodeMap =
    absl::flat_hash_map<std::pair<LiteRtOpCode, std::string>, int32_t>;

// Populates the compiler configuration within GoogleTensorOptions.
LiteRtStatus PopulateCompilerConfig(
    LiteRtCompilerPlugin compiler_plugin, absl::string_view soc_model,
    GoogleTensorOptions& google_tensor_options) {
  LITERT_ASSIGN_OR_RETURN(const litert::google_tensor::Adapter* const adapter,
                          compiler_plugin->GetAdapter());

  GoogleTensorCompilerConfig* const compiler_config =
      google_tensor_options.mutable_compiler_config();
  compiler_config->set_compilation_client(
      GoogleTensorCompilerConfig::COMPILATION_CLIENT_LITERT_PLUGIN);

  const LiteRtApiVersion litert_version = compiler_plugin->GetLiteRtVersion();
  const std::string api_version_str =
      absl::StrFormat("%d.%d.%d", litert_version.major, litert_version.minor,
                      litert_version.patch);
  compiler_config->set_litert_version(api_version_str);

  // In the ODC flow, LiteRT doesn't set a valid value to soc_model, relying on
  // underlying layers to infer it. This allows the device type to be set as
  // unspecified. On the other hand, the AOT flow requires soc_model to
  // determine the device type for ahead-of-time compilation.
  if (adapter->IsAot()) {
    const std::string valid_soc_model = [soc_model]() -> std::string {
      absl::string_view soc_model_view =
          soc_model.empty() ? "Tensor_G3" : soc_model;
      if (soc_model_view == "g5" || soc_model_view == "g4" ||
          soc_model_view == "g3") {
        LITERT_LOG(
            LITERT_WARNING,
            "g3/g4/g5 is deprecated. Please use Tensor_G3/G4/G5 instead.");
        return absl::StrCat("Tensor_", absl::AsciiStrToUpper(soc_model_view));
      }
      return std::string(soc_model_view);
    }();
    // Set device type.
    DeviceType device_type;
    const LiteRtStatus status =
        google_tensor::GetDeviceType(valid_soc_model, &device_type);
    if (status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_ERROR, "Invalid soc model for device type: %s",
                 valid_soc_model.c_str());
      return kLiteRtStatusErrorInvalidArgument;
    }
    compiler_config->set_device(device_type);
  } else {
    compiler_config->set_device(
        ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
            DEVICE_TYPE_UNSPECIFIED);
  }
  return kLiteRtStatusOk;
}

// Inserts a new operator code (opcode + custom name) into the global
// OperatorCode list, or returns its index if it has already been registered.
int32_t GetOrInsertOpCode(
    LiteRtOpCode op_code, absl::string_view custom_code,
    std::vector<litert::internal::TflOpCodePtr>& new_op_codes,
    OpCodeMap& op_code_to_index) {
  std::pair<LiteRtOpCode, std::string> key =
      std::make_pair(op_code, std::string(custom_code));
  OpCodeMap::const_iterator it = op_code_to_index.find(key);
  if (it != op_code_to_index.end()) {
    return it->second;
  }

  auto new_code = std::make_unique<tflite::OperatorCodeT>();
  new_code->builtin_code = static_cast<tflite::BuiltinOperator>(op_code);
  new_code->deprecated_builtin_code = static_cast<int8_t>(std::min<int32_t>(
      new_code->builtin_code,
      tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES));
  if (!custom_code.empty()) {
    new_code->custom_code = std::string(custom_code);
  }
  new_code->version = 1;
  new_op_codes.push_back(std::move(new_code));
  int32_t new_index = new_op_codes.size() - 1;
  op_code_to_index[key] = new_index;
  return new_index;
}

// Scans all operations in the model's main subgraph, rebuilds the global
// OperatorCode list, and updates each operation's internal opcode index to
// reference the new list. Preserves original OperatorCodeT metadata when
// `src_op_codes` is provided.
void ReconstructTflOpCodes(
    LiteRtModelT& temp_model,
    absl::Span<const litert::internal::TflOpCodePtr> src_op_codes = {}) {
  std::vector<litert::internal::TflOpCodePtr> new_op_codes;
  absl::flat_hash_map<int32_t, int32_t> src_ind_to_new_index;
  OpCodeMap op_code_to_index;

  LiteRtSubgraph subgraph = temp_model.MainSubgraph();
  for (LiteRtOpT* op : subgraph->Ops()) {
    const int32_t src_ind = litert::internal::GetTflOpCodeInd(*op);
    if (src_ind >= 0 &&
        static_cast<size_t>(src_ind) < src_op_codes.size() &&
        src_op_codes[src_ind] != nullptr) {
      auto [it, inserted] = src_ind_to_new_index.emplace(
          src_ind, static_cast<int32_t>(new_op_codes.size()));
      if (inserted) {
        new_op_codes.push_back(
            std::make_unique<tflite::OperatorCodeT>(*src_op_codes[src_ind]));
      }
      litert::internal::SetTflOpCodeInd(*op, it->second);
      continue;
    }

    std::string custom_code_str = "";
    if (op->OpCode() == kLiteRtOpCodeTflCustom) {
      if (litert::Expected<absl::string_view> custom_code = op->CustomCode()) {
        custom_code_str = std::string(*custom_code);
      }
    }
    int32_t new_index = GetOrInsertOpCode(op->OpCode(), custom_code_str,
                                          new_op_codes, op_code_to_index);
    litert::internal::SetTflOpCodeInd(*op, new_index);
  }

  litert::internal::SetTflOpCodes(temp_model, std::move(new_op_codes));
}

// Clones the given subgraph's operations, tensors, and connectivity into a
// temporary model container and serializes it to a FlatBuffer byte stream.
// Emits a model signature when `signature_key` is non-empty and preserves
// original operator codes when `src_op_codes` is non-empty.
litert::Expected<litert::OwningBufferRef<uint8_t>> SerializeSubgraph(
    LiteRtSubgraph subgraph, absl::string_view signature_key = "",
    absl::Span<const litert::internal::TflOpCodePtr> src_op_codes = {}) {
  LiteRtModelT temp_model;
  LiteRtSubgraphT& dest_subgraph = temp_model.EmplaceSubgraph();
  absl::flat_hash_map<const LiteRtTensorT*, LiteRtTensorT*> tensor_map;

  // Clone all subgraph inputs.
  for (const LiteRtTensorT* src_input : subgraph->Inputs()) {
    auto dest_input_expected =
        litert::internal::MakeClone(dest_subgraph, *src_input);
    if (!dest_input_expected.HasValue()) {
      return dest_input_expected.Error();
    }
    LiteRtTensorT* dest_input = *dest_input_expected;
    dest_subgraph.Inputs().push_back(dest_input);
    tensor_map[src_input] = dest_input;
  }

  // Clone all ops.
  for (const LiteRtOpT* src_op : subgraph->Ops()) {
    LiteRtOpT& dest_op = litert::internal::MakeClone(dest_subgraph, *src_op);

    // Attach inputs.
    for (const LiteRtTensorT* src_input : src_op->Inputs()) {
      LiteRtTensorT*& dest_input = tensor_map[src_input];
      if (dest_input == nullptr) {
        auto dest_input_expected =
            litert::internal::MakeClone(dest_subgraph, *src_input);
        if (!dest_input_expected.HasValue()) {
          return dest_input_expected.Error();
        }
        dest_input = *dest_input_expected;
      }
      litert::internal::AttachInput(dest_input, dest_op);
    }

    // Attach outputs.
    for (const LiteRtTensorT* src_output : src_op->Outputs()) {
      auto dest_output_expected =
          litert::internal::MakeClone(dest_subgraph, *src_output);
      if (!dest_output_expected.HasValue()) {
        return dest_output_expected.Error();
      }
      LiteRtTensorT* dest_output = *dest_output_expected;
      tensor_map[src_output] = dest_output;
      litert::internal::AttachOutput(dest_output, dest_op);
    }

    if (dest_op.OpCode() == kLiteRtOpCodeShloComposite) {
      tflite::BuiltinOptions2Union new_opts =
          litert::internal::GetTflOptions2(dest_op);
      if (new_opts.type == tflite::BuiltinOptions2_StableHLOCompositeOptions) {
        tflite::StableHLOCompositeOptionsT* stablehlo_opts =
            new_opts.AsStableHLOCompositeOptions();
        stablehlo_opts->decomposition_subgraph_index = -1;
        litert::internal::SetTflOptions2(dest_op, std::move(new_opts));
      }
    }
  }

  // Populate subgraph outputs.
  for (const LiteRtTensorT* src_output : subgraph->Outputs()) {
    absl::flat_hash_map<const LiteRtTensorT*, LiteRtTensorT*>::const_iterator
        it = tensor_map.find(src_output);
    if (it == tensor_map.end()) {
      return litert::Unexpected(kLiteRtStatusErrorNotFound,
                                "Output tensor not found in map");
    }
    dest_subgraph.Outputs().push_back(it->second);
  }

  if (!signature_key.empty()) {
    std::vector<std::string> input_names;
    std::vector<LiteRtTensor> input_tensors;
    input_names.reserve(dest_subgraph.NumInputs());
    input_tensors.reserve(dest_subgraph.NumInputs());
    for (LiteRtTensor tensor : dest_subgraph.Inputs()) {
      input_names.push_back(std::string(tensor->Name()));
      input_tensors.push_back(tensor);
    }
    std::vector<std::string> output_names;
    std::vector<LiteRtTensor> output_tensors;
    output_names.reserve(dest_subgraph.NumOutputs());
    output_tensors.reserve(dest_subgraph.NumOutputs());
    for (LiteRtTensor tensor : dest_subgraph.Outputs()) {
      output_names.push_back(std::string(tensor->Name()));
      output_tensors.push_back(tensor);
    }
    temp_model.EmplaceSignature(
        &dest_subgraph, std::move(input_names), std::move(input_tensors),
        std::move(output_names), std::move(output_tensors),
        std::string(signature_key));
  }

  ReconstructTflOpCodes(temp_model, src_op_codes);

  // Serialize the temp_model
  auto serialized = litert::internal::SerializeModel(std::move(temp_model),
                                                     /*bytecode_alignment=*/1);
  if (!serialized.HasValue()) {
    return litert::Unexpected(serialized.Error().Status(),
                              "Failed to serialize temporary model");
  }

  return std::move(*serialized);
}

// Gets and converts options from the compiler plugin.
litert::Expected<GoogleTensorOptions> GetGoogleTensorOptions(
    LiteRtCompilerPlugin compiler_plugin) {
  auto lrt_google_tensor_options_expected =
      compiler_plugin->CreateGoogleTensorOptions();
  if (!lrt_google_tensor_options_expected) {
    return lrt_google_tensor_options_expected.Error();
  }
  auto lrt_google_tensor_options = *lrt_google_tensor_options_expected;

  GoogleTensorOptions google_tensor_options;
  LiteRtStatus status = LrtOptionsToGoogleTensorOptions(
      lrt_google_tensor_options, google_tensor_options);
  LrtDestroyGoogleTensorOptions(lrt_google_tensor_options);

  if (status != kLiteRtStatusOk) {
    return litert::Unexpected(
        status, "Failed to convert LrtOptions to GoogleTensorOptions");
  }
  return google_tensor_options;
}

// Gets unsupported op indices and reasons dynamically using the adapter.
litert::Expected<absl::flat_hash_map<int32_t, std::string>>
GetUnsupportedOpsDynamic(litert::google_tensor::Adapter* adapter,
                         LiteRtSubgraph subgraph,
                         const GoogleTensorOptions& google_tensor_options) {
  std::string options_str;
  if (!google_tensor_options.SerializeToString(&options_str)) {
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure,
                              "Failed to serialize GoogleTensorOptions");
  }

  auto serialize_expected = SerializeSubgraph(subgraph);
  if (!serialize_expected.HasValue()) {
    return serialize_expected.Error();
  }
  litert::OwningBufferRef<uint8_t> serialized_buf =
      std::move(*serialize_expected);

  auto unsupported_ops = adapter->GetUnsupportedOps(
      reinterpret_cast<const char*>(serialized_buf.Data()),
      serialized_buf.Size(), options_str.data(), options_str.size());

  if (!unsupported_ops.HasValue()) {
    return unsupported_ops.Error();
  }

  absl::flat_hash_map<int32_t, std::string> result;
  result.reserve(unsupported_ops->size());
  for (litert::google_tensor::UnsupportedOp& op : *unsupported_ops) {
    result.emplace(op.op_index, std::move(op.reason));
  }
  return result;
}

// Collects and batch-validates all SHLO composite ops in the subgraph using the
// adapter. Falls back to the static list of supported composite ops when the
// adapter is unavailable or returns an unexpected number of results. Returns a
// map from op index to its support status, with an entry for every composite op
// in `ops`.
absl::flat_hash_map<int, bool> ValidateCompositeOpsBatch(
    const std::vector<litert::compiler::Op>& ops,
    litert::google_tensor::Adapter* adapter,
    absl::string_view serialized_options) {
  absl::flat_hash_map<int, bool> composite_support_map;
  std::vector<int> composite_op_indices;
  std::vector<litert::google_tensor::CompositeOpDescriptor> composite_ops;

  const auto populate_tensor_types =
      [](absl::Span<const litert::compiler::Tensor> tensors,
         std::vector<LiteRtElementType>& element_types,
         std::vector<LiteRtQuantizationTypeId>& quantization_types) {
        element_types.reserve(tensors.size());
        quantization_types.reserve(tensors.size());
        for (const litert::compiler::Tensor& tensor : tensors) {
          element_types.push_back(
              static_cast<LiteRtElementType>(tensor.ElementType()));
          quantization_types.push_back(tensor.QTypeId());
        }
      };

  for (int i = 0; i < ops.size(); ++i) {
    const litert::compiler::Op& op = ops[i];
    if (op.Code() == kLiteRtOpCodeShloComposite) {
      const char* custom_op_name = nullptr;
      if (op.ctx() != nullptr &&
          op.ctx()->get_shlo_composite_op_name != nullptr &&
          op.ctx()->get_shlo_composite_op_name(op.Get(), &custom_op_name) ==
              kLiteRtStatusOk &&
          custom_op_name != nullptr) {
        composite_op_indices.push_back(i);
        litert::google_tensor::CompositeOpDescriptor descriptor;
        descriptor.name = custom_op_name;
        populate_tensor_types(op.Inputs(), descriptor.operand_types,
                              descriptor.operand_quantization_types);
        populate_tensor_types(op.Outputs(), descriptor.result_types,
                              descriptor.result_quantization_types);
        composite_ops.push_back(std::move(descriptor));
      } else {
        composite_support_map[i] = false;
      }
    }
  }

  if (composite_ops.empty()) {
    return composite_support_map;
  }

  litert::Expected<std::vector<bool>> are_supported =
      adapter != nullptr ? adapter->AreCompositesSupported(
                               composite_ops, serialized_options.data(),
                               serialized_options.size())
                         : litert::Unexpected(kLiteRtStatusErrorNotFound);

  if (are_supported.HasValue() &&
      are_supported->size() == composite_op_indices.size()) {
    for (size_t k = 0; k < composite_op_indices.size(); ++k) {
      const int op_index = composite_op_indices[k];
      composite_support_map[op_index] =
          (*are_supported)[k] &&
          google_tensor::IsShloCompositeOpSupported(ops[op_index]);
    }
  } else {
    if (!are_supported.HasValue()) {
      LITERT_LOG(LITERT_WARNING,
                 "Composite op validation via adapter failed (%s); falling "
                 "back to static list.",
                 are_supported.Error().Message().c_str());
    }
    // Fall back to the static list of supported composite ops.
    for (const int op_index : composite_op_indices) {
      composite_support_map[op_index] =
          google_tensor::IsShloCompositeOpSupported(ops[op_index]);
    }
  }

  return composite_support_map;
}

struct OffloadedOpDiagnostic {
  int op_index;
  LiteRtOpCode op_code;
  std::string reason;
};

// Returns the maximum number of CPU-offloaded op reasons to log.
// Defaults to google_tensor::kDefaultMaxLoggedOffloadReasons (5). Can be
// overridden via LITERT_MAX_LOGGED_OFFLOAD_REASONS: a negative value (e.g., -1)
// logs all offloaded ops, 0 suppresses the per-op table, and a positive integer
// N logs up to N offloaded ops.
int GetMaxLoggedOffloadReasons() {
  const char* env_val =
      std::getenv(google_tensor::kMaxLoggedOffloadReasonsEnvVar);
  int max_logged = google_tensor::kDefaultMaxLoggedOffloadReasons;
  if (env_val != nullptr && absl::SimpleAtoi(env_val, &max_logged)) {
    return max_logged;
  }
  return google_tensor::kDefaultMaxLoggedOffloadReasons;
}

void LogPartitioningDiagnostics(
    size_t total_ops, absl::Span<const OffloadedOpDiagnostic> offloaded_ops) {
  const size_t cpu_op_count = offloaded_ops.size();
  const size_t npu_op_count = total_ops - cpu_op_count;
  LITERT_LOG(
      LITERT_INFO,
      "Partitioning summary: %zu ops on NPU, %zu ops offloaded to CPU (Total: "
      "%zu).",
      npu_op_count, cpu_op_count, total_ops);

  const int max_logged = GetMaxLoggedOffloadReasons();
  if (cpu_op_count == 0 || max_logged == 0) {
    return;
  }

  const size_t num_to_log =
      max_logged < 0 ? cpu_op_count
                     : std::min(cpu_op_count, static_cast<size_t>(max_logged));

  std::string table =
      "CPU-offloaded operations:\n"
      "  Op Index | Op Code                | Reason\n"
      "  ---------+------------------------+-----------------------------------"
      "--------------------------------";
  for (size_t i = 0; i < num_to_log; ++i) {
    const OffloadedOpDiagnostic& diag = offloaded_ops[i];
    absl::StrAppendFormat(&table, "\n  %-8d | %-22s | %s", diag.op_index,
                          litert::GetOpCodeStringView(diag.op_code),
                          diag.reason);
  }
  if (cpu_op_count > num_to_log) {
    absl::StrAppendFormat(
        &table,
        "\n  ... %zu additional unsupported op diagnostics omitted (set %s=-1 "
        "to log all).",
        cpu_op_count - num_to_log,
        google_tensor::kMaxLoggedOffloadReasonsEnvVar);
  }
  LITERT_LOG(LITERT_INFO, "%s", table.c_str());
}

}  // namespace

LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin compiler_plugin,
                                           const char* soc_model,
                                           LiteRtSubgraph subgraph,
                                           LiteRtOpList selected_ops) {
  if (compiler_plugin == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s", "compiler_plugin is nullptr");
    return kLiteRtStatusErrorInvalidArgument;
  }

  auto google_tensor_options_expected = GetGoogleTensorOptions(compiler_plugin);
  if (!google_tensor_options_expected) {
    LITERT_LOG(LITERT_ERROR, "Failed to get GoogleTensorOptions: %s",
               google_tensor_options_expected.Error().Message().c_str());
    return google_tensor_options_expected.Error().Status();
  }
  GoogleTensorOptions google_tensor_options =
      std::move(*google_tensor_options_expected);

  LITERT_ASSIGN_OR_RETURN(litert::google_tensor::Adapter* adapter,
                          compiler_plugin->GetAdapter());

  // Set compilation configuration.
  LITERT_RETURN_IF_ERROR(PopulateCompilerConfig(
      compiler_plugin, soc_model ? soc_model : "", google_tensor_options));

  OpFilters op_filters;
  LITERT_RETURN_IF_ERROR(compiler_plugin->ReadOpFilters(
      google_tensor_options.op_filters_proto(), op_filters));

  std::string serialized_options = google_tensor_options.SerializeAsString();

  litert::compiler::Subgraph graph(compiler_plugin->ctx(), subgraph);
  std::vector<litert::compiler::Op> ops = graph.Ops();

  bool enable_input_validation = false;
  // copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
  // // TODO(b/551885395): Remove this experimental flag once the feature is
  // // matured.
  // const DeviceType device_type =
      // google_tensor_options.compiler_config().device();
  // const bool is_input_validator_supported_device =
      // device_type == DeviceType::DEVICE_TYPE_TENSOR_G5 ||
      // device_type == DeviceType::DEVICE_TYPE_TENSOR_G6 ||
      // device_type == DeviceType::DEVICE_TYPE_TENSOR_G7;
  // enable_input_validation =
      // google_tensor_options.experimental_enable_input_validator() &&
      // is_input_validator_supported_device;
// #endif  // !BUILD_FOR_3P
  // copybara:uncomment_end

  bool use_static_fallback = true;
  absl::flat_hash_map<int32_t, std::string> unsupported_ops_map;
  absl::flat_hash_map<int, bool> composite_support_map;

  if (enable_input_validation) {
    // Batch validate all SHLO composite ops in the subgraph and store support
    // info when input validation is enabled.
    composite_support_map =
        ValidateCompositeOpsBatch(ops, adapter, serialized_options);

    const bool has_unsupported_composite = absl::c_any_of(
        composite_support_map, [](const auto& p) { return !p.second; });

    if (has_unsupported_composite) {
      LITERT_LOG(LITERT_INFO,
                 "Graph contains unsupported composite ops. Dynamic validation "
                 "did not run. Falling back to static mapping.");
    } else {
      litert::Expected<absl::flat_hash_map<int32_t, std::string>>
          unsupported_ops_expected = GetUnsupportedOpsDynamic(
              adapter, subgraph, google_tensor_options);
      if (unsupported_ops_expected.HasValue()) {
        unsupported_ops_map = std::move(*unsupported_ops_expected);
        use_static_fallback = false;
      } else {
        LITERT_LOG(
            LITERT_WARNING,
            "GetUnsupportedOpsDynamic failed: %s. Dynamic validation did not "
            "run. Falling back to static mapping.",
            unsupported_ops_expected.Error().Message().c_str());
      }
    }
  }

  std::vector<OffloadedOpDiagnostic> offloaded_ops;
  for (int i = 0; i < ops.size(); ++i) {
    const litert::compiler::Op& op = ops[i];
    if (op.Code() == kLiteRtOpCodeShloComposite) {
      // Composite ops are resolved by `ValidateCompositeOpsBatch` ahead of the
      // loop when input validation is enabled; otherwise fall back to the
      // static list of supported composite ops.
      bool is_supported = false;
      if (enable_input_validation) {
        const auto it = composite_support_map.find(i);
        is_supported = it != composite_support_map.end() && it->second;
      } else {
        is_supported = google_tensor::IsShloCompositeOpSupported(op);
      }
      if (!is_supported) {
        offloaded_ops.push_back(
            {i, op.Code(), "Composite operation is not supported."});
        continue;
      }
      if (google_tensor::GetFilterOutcome(op, op_filters) !=
          google_tensor::FilterOutcome::kRunOnTpu) {
        std::string offload_reason =
            google_tensor_options.op_filters_proto().empty()
                ? "Excluded by user-provided op filter."
                : absl::StrCat("Excluded by user-provided op filter (",
                               google_tensor_options.op_filters_proto(), ").");
        offloaded_ops.push_back({i, op.Code(), std::move(offload_reason)});
        continue;
      }
    } else if (use_static_fallback) {
      std::string offload_reason;
      if (!google_tensor::IsOpSupported(
              op, op_filters, google_tensor_options.op_filters_proto(),
              &offload_reason)) {
        offloaded_ops.push_back({i, op.Code(), std::move(offload_reason)});
        continue;
      }
    } else {
      auto it = unsupported_ops_map.find(i);
      if (it != unsupported_ops_map.end()) {
        offloaded_ops.push_back(
            {i, op.Code(),
             it->second.empty() ? "Unsupported operation"
                                : std::move(it->second)});
        continue;
      }
    }

    LITERT_RETURN_IF_ERROR(
        compiler_plugin->ctx()->push_op(selected_ops, op.Get(), 0));
  }

  LogPartitioningDiagnostics(ops.size(), offloaded_ops);

  return kLiteRtStatusOk;
}

void MakeUniqueSignatureKeysPerSubgraph(LiteRtModelT* model,
                                        size_t num_subgraphs,
                                        char** signature_keys) {
  for (size_t i = 0; i < num_subgraphs; ++i) {
    signature_keys[i] = strdup(absl::StrCat("subgraph_", i, "_fn").c_str());
  }
}

void FreeSignatureKeys(size_t num_subgraphs, char** signature_keys) {
  if (signature_keys) {
    for (size_t i = 0; i < num_subgraphs; ++i) {
      ::free(signature_keys[i]);
    }
  }
  ::free(signature_keys);
}

namespace {

// Compiles a serialized TFLite model buffer via `adapter` and returns the
// single resulting compiled bytecode module.
litert::Expected<std::string> CompileModelBuffer(
    litert::google_tensor::Adapter& adapter, absl::string_view model_buffer,
    absl::string_view options_str) {
  char** compiled_code_data = nullptr;
  size_t* compiled_code_sizes = nullptr;
  size_t num_bytecodes = 0;
  // Ensure memory allocated by the C API is freed.
  absl::Cleanup code_cleanup = [&] {
    if (compiled_code_data) {
      adapter.FreeCompiledCode(compiled_code_data, compiled_code_sizes,
                               num_bytecodes);
    }
  };

  const litert::Expected<void> compile_status = adapter.Compile(
      model_buffer.data(), model_buffer.size(), options_str.data(),
      options_str.size(), &compiled_code_data, &compiled_code_sizes,
      &num_bytecodes);
  if (!compile_status) {
    LITERT_LOG(LITERT_ERROR, "%s", compile_status.Error().Message().c_str());
    return compile_status.Error();
  }
  if (num_bytecodes != 1) {
    LITERT_LOG(LITERT_ERROR,
               "Compiler returned unexpected number of bytecodes. "
               "Expected: 1, Actual: %zu",
               num_bytecodes);
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        "Compiler returned unexpected number of bytecodes.");
  }
  if (compiled_code_data == nullptr || compiled_code_sizes == nullptr ||
      compiled_code_data[0] == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "Compiler returned null bytecode buffer or size array.");
    return litert::Unexpected(
        kLiteRtStatusErrorRuntimeFailure,
        "Compiler returned null bytecode buffer or size array.");
  }

  return std::string(compiled_code_data[0], compiled_code_sizes[0]);
}

// Compiles each partition subgraph individually for multi-subgraph On-Device
// Compilation (ODC), populating one standalone compiled module per partition.
// TODO(b/462579220): Compile all subgraphs in a single call once the ODC
// backend supports multi-subgraph models natively.
LiteRtStatus CompilePartitionsOdc(litert::compiler::Model& model,
                                  absl::string_view options_str,
                                  litert::google_tensor::Adapter& adapter,
                                  LiteRtCompiledResult* compiled_result) {
  const size_t num_partitions = model.NumSubgraphs();
  const auto& src_op_codes = litert::internal::GetTflOpCodes(*model.Get());
  auto result = std::make_unique<LiteRtCompiledResultT>();
  result->one_byte_code_per_call = true;
  result->byte_codes.reserve(num_partitions);
  result->per_op_data.reserve(num_partitions);

  for (size_t i = 0; i < num_partitions; ++i) {
    LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(i));
    std::string signature_key = absl::StrCat("subgraph_", i, "_fn");
    LITERT_ASSIGN_OR_RETURN(
        auto serialized_subgraph,
        SerializeSubgraph(subgraph.Get(), signature_key, src_op_codes));
    const absl::string_view model_buffer(
        reinterpret_cast<const char*>(serialized_subgraph.Data()),
        serialized_subgraph.Size());
    LITERT_ASSIGN_OR_RETURN(
        std::string compiled_bytecode,
        CompileModelBuffer(adapter, model_buffer, options_str));
    result->byte_codes.push_back(std::move(compiled_bytecode));
    result->per_op_data.push_back(std::move(signature_key));
  }

  *compiled_result = result.release();
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  if (compiler_plugin == nullptr || partitions == nullptr ||
      compiled_result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  litert::compiler::Model model(compiler_plugin->ctx(), partitions);
  const auto num_partitions = model.NumSubgraphs();

  LITERT_ASSIGN_OR_RETURN(auto adapter, compiler_plugin->GetAdapter());
  if (adapter->IsAot()) {
    // soc_model is required for AOT mode.
    if (soc_model == nullptr) {
      LITERT_LOG(LITERT_ERROR, "%s", "soc_model is nullptr in AOT mode");
      return kLiteRtStatusErrorInvalidArgument;
    }
  } else {
    // Allow unspecified soc model for ODC mode.
    if (soc_model == nullptr) {
      soc_model = "Unspecified";
    }
  }

  LITERT_LOG(LITERT_INFO,
             "Starting GoogleTensor Compilation for %d subgraphs, soc_model=%s",
             num_partitions, soc_model);

  if (num_partitions == 0) {
    LITERT_LOG(LITERT_ERROR,
               "No subgraphs selected for GoogleTensor compilation.");
    return kLiteRtStatusErrorInvalidArgument;
  }

  LITERT_ASSIGN_OR_RETURN(GoogleTensorOptions google_tensor_options,
                          GetGoogleTensorOptions(compiler_plugin));
  LITERT_RETURN_IF_ERROR(PopulateCompilerConfig(compiler_plugin, soc_model,
                                                google_tensor_options));

  std::string google_tensor_options_str;
  if (!google_tensor_options.SerializeToString(&google_tensor_options_str)) {
    LITERT_LOG(LITERT_ERROR, "%s", "Failed to serialize opaque options proto.");
    return kLiteRtStatusErrorRuntimeFailure;
  }

  // Keep single-subgraph ODC on the standard C API serialization path below to
  // avoid cloning tensors/weights and preserve original FlatBuffer metadata.
  if (!adapter->IsAot() && num_partitions > 1) {
    return CompilePartitionsOdc(model, google_tensor_options_str, *adapter,
                                compiled_result);
  }

  // Serialize model.
  LITERT_LOG(LITERT_INFO, "%s", "Serializing model");
  litert::OwningBufferRef buf;
  auto [data, size, offset] = buf.GetWeak();
  LiteRtModelSerializationOptions opts{};
  opts.bytecode_alignment = 1;
  char** signatures =
      static_cast<char**>(calloc(num_partitions, sizeof(char*)));
  if (signatures == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Failed to allocate buffers for signatures.");
    return kLiteRtStatusErrorInvalidArgument;
  }
  absl::Cleanup signatures_cleanup = [num_partitions, signatures]() {
    FreeSignatureKeys(num_partitions, signatures);
  };

  MakeUniqueSignatureKeysPerSubgraph(model.Get(), num_partitions, signatures);
  LITERT_RETURN_IF_ERROR(
      compiler_plugin->ctx()->serialize_model_with_signatures(
          partitions, &data, &size, &offset, false, signatures, num_partitions,
          opts));

  const absl::string_view buffer_str(reinterpret_cast<const char*>(buf.Data()),
                                     buf.Size());

  // Compile model.
  LITERT_LOG(LITERT_INFO, "%s", "Compiling model...");

  // TODO(b/398984678): add support for multiple bytecodes
  LITERT_ASSIGN_OR_RETURN(
      std::string compiled_bytecode,
      CompileModelBuffer(*adapter, buffer_str, google_tensor_options_str));

  // Result
  auto result = std::make_unique<LiteRtCompiledResultT>();

  // Append the CustomOp TFLite file as the bytecode.
  result->byte_codes.push_back(std::move(compiled_bytecode));

  // Append signature names as per_op_data.
  for (auto i = 0; i < num_partitions; ++i) {
    result->per_op_data.push_back(signatures[i]);
  }

  *compiled_result = result.release();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginRegisterAllTransformations(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtTransformation** transformations, LiteRtParamIndex* num_patterns) {
  *num_patterns = 0;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(
    LiteRtApiVersion api_version, LiteRtCompilerPlugin compiler_plugin,
    LiteRtEnvironmentOptions env, LiteRtOptions options,
    const char* soc_model_name) {
  compiler_plugin->SetLiteRtVersion(api_version);
  return kLiteRtStatusOk;
}

namespace {

static const LiteRtCompilerPluginInterface_V1
    GoogleTensorCompilerPluginInterface = {
        .abi_header =
            {
                .struct_size = sizeof(LiteRtCompilerPluginInterface_V1),
                .major_version = 1,
                .minor_version = 0,
                .reserved = 0,
            },
        .get_compiler_plugin_version = LiteRtGetCompilerPluginVersion,
        .get_compiler_plugin_soc_manufacturer =
            LiteRtGetCompilerPluginSocManufacturer,
        .create_compiler_plugin = LiteRtCreateCompilerPlugin,
        .destroy_compiler_plugin = LiteRtDestroyCompilerPlugin,
        .get_compiler_plugin_supported_hardware =
            LiteRtGetCompilerPluginSupportedHardware,
        .get_num_compiler_plugin_supported_models =
            LiteRtGetNumCompilerPluginSupportedSocModels,
        .get_compiler_plugin_supported_soc_model =
            LiteRtGetCompilerPluginSupportedSocModel,
        .compiler_plugin_partition = LiteRtCompilerPluginPartition,
        .compiler_plugin_compile = LiteRtCompilerPluginCompile,
        .destroy_compiled_result = LiteRtDestroyCompiledResult,
        .get_compiled_result_byte_code = LiteRtGetCompiledResultByteCode,
        .get_compiled_result_num_byte_code =
            LiteRtCompiledResultNumByteCodeModules,
        .get_compiled_result_call_info = LiteRtGetCompiledResultCallInfo,
        .get_num_compiled_result_calls = LiteRtGetNumCompiledResultCalls,
        .register_all_transformations =
            LiteRtCompilerPluginRegisterAllTransformations,
        .get_compiler_plugin_sdk_version = LiteRtGetCompilerPluginSDKVersion,
        .get_compiled_result_handle = nullptr,
        .check_compiler_compatibility =
            LiteRtCompilerPluginCheckCompilerCompatibility,
    };

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtCompilerPluginQueryInterface(
    LiteRtCompilerPluginInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtCompilerPluginInterfaceBasic) {
      *out_interface = &GoogleTensorCompilerPluginInterface;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
