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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"   // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"
#include "litert/c/options/litert_arm_vulkan_ml_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_extended_model.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_opaque_options_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_arm_vulkan_ml_options.h"
#include "litert/compiler/cc/litert_builder.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/compiler/cc/litert_quantization.h"
#include "litert/vendors/arm_vulkan_ml/common/arm_vulkan_ml_jit_executable.h"
#include "litert/vendors/arm_vulkan_ml/compiler/op_registry.h"
#include "litert/vendors/arm_vulkan_ml/compiler/operation.h"
#include "litert/vendors/arm_vulkan_ml/compiler/partition.h"
#include "litert/vendors/arm_vulkan_ml/compiler/softmax.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"

namespace {

constexpr char kPluginManufacturer[] = "ArmVulkanML";
constexpr char kDefaultSocModel[] = "Generic";

LiteRtStatus FoldFullyConnectedWeights(const LiteRtCompilerContext* context,
                                       LiteRtBuilder handle, LiteRtOp op) {
  using namespace litert::compiler;
  const Op dequantize(context, op);
  if (dequantize.Code() != kLiteRtOpCodeTflDequantize ||
      dequantize.Inputs().size() != 1 || dequantize.Outputs().size() != 1)
    return kLiteRtStatusPatternNoMatch;
  const auto input = *dequantize.Input(0);
  const auto output = dequantize.Outputs()[0];
  const auto src = input.RankedTensorType();
  const auto dst = output.RankedTensorType();
  if (!input.IsConstant() || !src || !dst ||
      src->ElementType() != litert::ElementType::Int8 ||
      dst->ElementType() != litert::ElementType::Float32 ||
      src->Layout().HasStrides() || dst->Layout().HasStrides() ||
      src->Layout().Dimensions().size() != 2 ||
      src->Layout().Dimensions() != dst->Layout().Dimensions() ||
      output.IsSubgraphOutput(handle))
    return kLiteRtStatusPatternNoMatch;
  const auto uses = output.Uses();
  if (uses.empty()) return kLiteRtStatusPatternNoMatch;
  for (const auto& use : uses) {
    if (use.user_arg_ind != 1 ||
        use.user.Code() != kLiteRtOpCodeTflFullyConnected)
      return kLiteRtStatusPatternNoMatch;
    std::string reason;
    if (!litert::arm_vulkan_ml::AnalyzeOperation(litert::Op(use.user.Get()),
                                                 reason))
      return kLiteRtStatusPatternNoMatch;
  }
  const auto dims = src->Layout().Dimensions();
  if (dims[0] <= 0 || dims[1] <= 0 || dims[0] > 65536 || dims[1] > 65536 ||
      static_cast<uint64_t>(dims[0]) * dims[1] !=
          input.Weights().Bytes().size())
    return kLiteRtStatusPatternNoMatch;
  const auto weights = DequantizeWeights(input);
  if (!weights ||
      std::any_of(weights->begin(), weights->end(),
                  [](float value) { return !std::isfinite(value); }))
    return kLiteRtStatusPatternNoMatch;
  const Builder builder(context, handle);
  const auto spec = RankedTensorSpecBuilder(*dst)
                        .WithTensorName(std::string(output.Name()))
                        .Build();
  LITERT_ASSIGN_OR_RETURN(auto constant, builder.BuildTensor(spec));
  LITERT_RETURN_IF_ERROR(builder.BuildWeights<float>(*weights, constant));
  for (const auto& use : uses)
    LITERT_RETURN_IF_ERROR(
        builder.SetOpInput(use.user, use.user_arg_ind, constant));
  LITERT_RETURN_IF_ERROR(builder.EraseOp(dequantize));
  return kLiteRtStatusOk;
}

}  // namespace

class LiteRtCompilerPluginT {
 public:
  LiteRtCompilerPluginT(const LiteRtCompilerContext* compiler_context,
                        LiteRtOptions options) {
    if (options == nullptr) {
      return;
    }

    litert_options_ = litert::internal::OptionsWrapper(
        litert::internal::ContextWrapper(compiler_context), options,
        litert::OwnHandle::kNo);
    if (!litert_options_) {
      return;
    }

    opaque_options_ = litert_options_->GetOpaqueOptions();
    if (!opaque_options_) {
      return;
    }

    litert::Expected<void*> target_options = opaque_options_->FindOpaqueOptions(
        LrtArmVulkanMLOptionsGetIdentifier());
    if (!target_options) {
      return;
    }

    const char* payload = static_cast<const char*>(target_options.Value());
    LrtArmVulkanMLOptions arm_vulkan_ml_options = nullptr;
    LiteRtStatus status =
        LrtCreateArmVulkanMLOptionsFromToml(payload, &arm_vulkan_ml_options);
    if (status == kLiteRtStatusOk) {
      arm_vulkan_ml_options_ =
          litert::arm_vulkan_ml::ArmVulkanMLOptions(arm_vulkan_ml_options);
    } else {
      LITERT_LOG(LITERT_ERROR, "Failed to parse ArmVulkanML options: %d",
                 status);
    }
  }

  bool IsJitRequested() const {
    if (!arm_vulkan_ml_options_) {
      return false;
    }
    litert::Expected<bool> enable_just_in_time =
        arm_vulkan_ml_options_->GetEnableJustInTime();
    return enable_just_in_time && *enable_just_in_time;
  }

  bool IsDumpOpTimingsRequested() const {
    if (!arm_vulkan_ml_options_) {
      return false;
    }
    litert::Expected<bool> dump_op_timings =
        arm_vulkan_ml_options_->GetDumpOpTimings();
    return dump_op_timings && *dump_op_timings;
  }

  litert::Expected<bool> GetFloatFallback() const {
    if (!arm_vulkan_ml_options_) {
      return true;
    }
    litert::Expected<bool> float_fallback =
        arm_vulkan_ml_options_->GetFloatFallback();
    if (!float_fallback) {
      LITERT_LOG(LITERT_ERROR,
                 "Failed to read ArmVulkanML float_fallback option: %s",
                 float_fallback.Error().Message().c_str());
      return float_fallback.Error();
    }
    return *float_fallback;
  }

 private:
  litert::Expected<litert::arm_vulkan_ml::ArmVulkanMLOptions>
      arm_vulkan_ml_options_ = litert::Error(kLiteRtStatusErrorNotFound,
                                             "ArmVulkanML options not found");
  litert::Expected<litert::internal::OptionsWrapper> litert_options_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null options");
  litert::Expected<litert::internal::OpaqueOptionsWrapper> opaque_options_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null opaque options");
};

struct LiteRtCompiledResultT {
  std::vector<std::vector<char>> byte_codes;
  std::vector<std::string> call_infos;
  std::vector<std::unique_ptr<litert::arm_vulkan_ml::ArmVulkanMLJitExecutable>>
      executables;
};

namespace {

LiteRtStatus EnsureJitMode(LiteRtCompilerPlugin compiler_plugin) {
  if (compiler_plugin == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (!compiler_plugin->IsJitRequested()) {
    LITERT_LOG(LITERT_ERROR,
               "Arm ML extensions for Vulkan compiler only supports the JIT "
               "flow. Set the ArmVulkanML enable_just_in_time option to use "
               "this plugin.");
    return kLiteRtStatusErrorUnsupported;
  }
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus LiteRtGetCompilerPluginVersion(LiteRtApiVersion* api_version) {
  if (api_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  api_version->major = LITERT_API_VERSION_MAJOR;
  api_version->minor = LITERT_API_VERSION_MINOR;
  api_version->patch = LITERT_API_VERSION_PATCH;
  return kLiteRtStatusOk;
}

const char* LiteRtGetCompilerPluginSocManufacturer() {
  return kPluginManufacturer;
}

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (compiler_plugin == nullptr || sdk_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *sdk_version = "TFSC-2.0.0/TOSA.001000.1-direct-v1";
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateCompilerPlugin(
    const LiteRtCompilerContext* compiler_context,
    LiteRtCompilerPlugin* compiler_plugin, LiteRtEnvironmentOptions env,
    LiteRtOptions options) {
  static_cast<void>(env);
  if (compiler_plugin == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *compiler_plugin = new LiteRtCompilerPluginT(compiler_context, options);
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin compiler_plugin) {
  delete compiler_plugin;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtHwAccelerators* supported_hardware) {
  if (compiler_plugin == nullptr || supported_hardware == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *supported_hardware = kLiteRtHwAcceleratorNpu;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtParamIndex* num_supported_soc_models) {
  if (compiler_plugin == nullptr || num_supported_soc_models == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_supported_soc_models = 1;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (compiler_plugin == nullptr || soc_model_name == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (soc_model_idx != 0) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *soc_model_name = kDefaultSocModel;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin compiler_plugin,
                                           const char* soc_model,
                                           LiteRtSubgraph subgraph,
                                           LiteRtOpList selected_ops) {
  static_cast<void>(soc_model);
  if (subgraph == nullptr || selected_ops == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_RETURN_IF_ERROR(EnsureJitMode(compiler_plugin));

  const bool dump_timings = compiler_plugin->IsDumpOpTimingsRequested();
  const absl::Time partition_start_time =
      dump_timings ? absl::Now() : absl::InfinitePast();
  size_t total_ops = 0;
  size_t accepted_ops = 0;

  litert::Subgraph graph(subgraph);
  LITERT_ASSIGN_OR_RETURN(const bool allow_float_fallback,
                          compiler_plugin->GetFloatFallback());
  for (const auto& op : graph.Ops()) {
    ++total_ops;
    std::string reason;
    if (auto plan = litert::arm_vulkan_ml::AnalyzeOperation(op, reason)) {
      if (!allow_float_fallback && plan->requires_float_fallback) {
        continue;
      }
      ++accepted_ops;
      LITERT_RETURN_IF_ERROR(LiteRtPushOp(selected_ops, op.Get(), 0));
    }
  }
  if (dump_timings) {
    LITERT_LOG(LITERT_INFO,
               "[ArmVulkanML][Timing][Partition] total=%.3f ms "
               "(accepted=%zu/%zu ops)",
               absl::ToDoubleMilliseconds(absl::Now() - partition_start_time),
               accepted_ops, total_ops);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  static_cast<void>(soc_model);
  if (partitions == nullptr || compiled_result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *compiled_result = nullptr;
  LITERT_RETURN_IF_ERROR(EnsureJitMode(compiler_plugin));

  const bool dump_timings = compiler_plugin->IsDumpOpTimingsRequested();
  const absl::Time compile_start_time =
      dump_timings ? absl::Now() : absl::InfinitePast();

  auto result = std::make_unique<LiteRtCompiledResultT>();
  litert::ExtendedModel model =
      litert::ExtendedModel::CreateFromNonOwnedHandle(partitions);
  if (model.NumSubgraphs() == 0) return kLiteRtStatusErrorInvalidArgument;
  LITERT_ASSIGN_OR_RETURN(const bool allow_float_fallback,
                          compiler_plugin->GetFloatFallback());
  constexpr litert::arm_vulkan_ml::Int16NormMode int16_norm_mode =
      litert::arm_vulkan_ml::Int16NormMode::kAuto;
  constexpr litert::arm_vulkan_ml::SoftmaxLutType softmax_lut =
      litert::arm_vulkan_ml::SoftmaxLutType::kAuto;
  for (size_t i = 0; i < model.NumSubgraphs(); ++i) {
    litert::Expected<litert::Subgraph> graph = model.Subgraph(i);
    if (!graph) return graph.Error().Status();
    std::string reason;
    litert::arm_vulkan_ml::CompileTimingReport timing;
    std::shared_ptr<const litert::arm_vulkan_ml::CompiledPartition> partition =
        litert::arm_vulkan_ml::CompilePartition(
            *graph, reason, nullptr, nullptr, softmax_lut, 32, int16_norm_mode,
            dump_timings ? &timing : nullptr);
    if (!partition) {
      LITERT_LOG(LITERT_ERROR, "ArmVulkanML partition %zu: %s", i,
                 reason.c_str());
      return kLiteRtStatusErrorUnsupported;
    }
    if (!allow_float_fallback && partition->requires_float_fallback) {
      LITERT_LOG(LITERT_ERROR,
                 "ArmVulkanML partition %zu requires PRO-FP float fallback, "
                 "which is disabled. Enable ArmVulkanML float_fallback to use "
                 "it.",
                 i);
      return kLiteRtStatusErrorUnsupported;
    }
    if (dump_timings) {
      LITERT_LOG(
          LITERT_INFO,
          "[ArmVulkanML][Timing][CompilePartition:%zu] total=%.3f ms | "
          "ImportGraph=%.3f ms | OptimizeGraph=%.3f ms | "
          "TfscEmitAndConstDedup=%.3f ms | SpirvWriteAndFinalize=%.3f ms "
          "(spirv_bytes=%zu, constants=%zu, constant_bytes=%zu, reused=%zu)",
          i, timing.total_ms, timing.import_ms, timing.optimize_ms,
          timing.tfsc_emit_ms, timing.spirv_serialize_ms, timing.spirv_bytes,
          timing.constant_count, timing.constant_bytes,
          timing.reused_constants);
    }
    auto executable =
        std::make_unique<litert::arm_vulkan_ml::ArmVulkanMLJitExecutable>();
    executable->partition = std::move(partition);
    result->executables.push_back(std::move(executable));
    result->call_infos.push_back("arm_vulkan_ml_" + std::to_string(i));
    // Core dispatch metadata expects a module index even in the JIT flow.
    // The payload is the JIT handle, not a serialized VGF or SPIR-V bytecode.
    result->byte_codes.emplace_back();
  }
  if (dump_timings) {
    LITERT_LOG(LITERT_INFO,
               "[ArmVulkanML][Timing][PluginCompileTotal] total=%.3f ms "
               "(partitions=%zu)",
               absl::ToDoubleMilliseconds(absl::Now() - compile_start_time),
               model.NumSubgraphs());
  }
  *compiled_result = result.release();
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompiledResult(LiteRtCompiledResult result) { delete result; }

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  if (compiled_result == nullptr || byte_code == nullptr ||
      byte_code_size == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (byte_code_idx < 0 || static_cast<size_t>(byte_code_idx) >=
                               compiled_result->byte_codes.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *byte_code = compiled_result->byte_codes[byte_code_idx].data();
  *byte_code_size = compiled_result->byte_codes[byte_code_idx].size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (compiled_result == nullptr || num_byte_code == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_byte_code = compiled_result->byte_codes.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultHandle(LiteRtCompiledResult compiled_result,
                                           LiteRtParamIndex call_idx,
                                           LiteRtJitExecutable* handle) {
  if (compiled_result == nullptr || handle == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (call_idx < 0 ||
      static_cast<size_t>(call_idx) >= compiled_result->call_infos.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *handle = reinterpret_cast<LiteRtJitExecutable>(
      compiled_result->executables[call_idx].get());
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultCallInfo(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex call_idx,
    const void** call_info, size_t* call_info_size,
    LiteRtParamIndex* byte_code_idx) {
  if (compiled_result == nullptr || call_info == nullptr ||
      call_info_size == nullptr || byte_code_idx == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (call_idx < 0 ||
      static_cast<size_t>(call_idx) >= compiled_result->call_infos.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *call_info = compiled_result->call_infos[call_idx].data();
  *call_info_size = compiled_result->call_infos[call_idx].size();
  *byte_code_idx = call_idx;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompiledResultCalls(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_calls) {
  if (compiled_result == nullptr || num_calls == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_calls = compiled_result->call_infos.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginRegisterAllTransformations(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtTransformation** transformations, LiteRtParamIndex* num_patterns) {
  if (compiler_plugin == nullptr || transformations == nullptr ||
      num_patterns == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LITERT_ASSIGN_OR_RETURN(const bool allow_float_fallback,
                          compiler_plugin->GetFloatFallback());
  static LiteRtTransformation fold_weights{FoldFullyConnectedWeights,
                                           "FoldFullyConnectedWeights"};
  *transformations = allow_float_fallback ? &fold_weights : nullptr;
  *num_patterns = allow_float_fallback ? 1 : 0;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(
    LiteRtApiVersion api_version, LiteRtCompilerPlugin compiler_plugin,
    LiteRtEnvironmentOptions env, LiteRtOptions options,
    const char* soc_model_name) {
  static_cast<void>(compiler_plugin);
  static_cast<void>(env);
  static_cast<void>(options);
  static_cast<void>(soc_model_name);
  if (api_version.major != LITERT_API_VERSION_MAJOR) {
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  }
  return kLiteRtStatusOk;
}

namespace {

constexpr LiteRtCompilerPluginInterface_V1 kCompilerPluginInterface = {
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
    .get_compiled_result_num_byte_code = LiteRtCompiledResultNumByteCodeModules,
    .get_compiled_result_call_info = LiteRtGetCompiledResultCallInfo,
    .get_num_compiled_result_calls = LiteRtGetNumCompiledResultCalls,
    .register_all_transformations =
        LiteRtCompilerPluginRegisterAllTransformations,
    .get_compiler_plugin_sdk_version = LiteRtGetCompilerPluginSDKVersion,
    .get_compiled_result_handle = LiteRtGetCompiledResultHandle,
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
    switch (interface_id) {
      case kLiteRtCompilerPluginInterfaceBasic:
        *out_interface = &kCompilerPluginInterface;
        return kLiteRtStatusOk;
      default:
        return kLiteRtStatusErrorUnsupported;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
