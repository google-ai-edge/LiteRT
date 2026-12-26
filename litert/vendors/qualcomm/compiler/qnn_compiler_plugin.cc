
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
//
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdio.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "QnnCommon.h"  // from @qairt
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_compiler_context.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/options/litert_qualcomm_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/qualcomm/common.h"
#include "litert/vendors/qualcomm/compiler/qnn_compose_graph.h"
#include "litert/vendors/qualcomm/compiler/transformations/attention_chunk_transformation.h"
#include "litert/vendors/qualcomm/compiler/transformations/entry_embedding_transformation.h"
#include "litert/vendors/qualcomm/compiler/transformations/gqa_transformation.h"
#include "litert/vendors/qualcomm/compiler/transformations/fold_const_dequantize.h"
#include "litert/vendors/qualcomm/compiler/transformations/legalize_int32_ops_transformation.h"
#include "litert/vendors/qualcomm/compiler/transformations/mlp_quant_transformation.h"
#include "litert/vendors/qualcomm/compiler/transformations/orphan_cleanup_transformation.h"
#include "litert/vendors/qualcomm/compiler/transformations/rope_transformation.h"
#include "litert/vendors/qualcomm/core/backends/backend_factory.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/context_config_builder.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "litert/vendors/qualcomm/qnn_manager.h"

using ::litert::qnn::QnnManager;
using LiteRtBufferId = uint32_t;
using LiteRtContextHandleIdx = uint32_t;
using WeightSharingMap =
    absl::flat_hash_map<LiteRtBufferId, LiteRtContextHandleIdx>;

//
// Configurations
//

namespace {

constexpr char kPluginManufacturer[] = "Qualcomm";
constexpr LiteRtParamIndex kDefaultPartitionIndex = 0;
constexpr LiteRtParamIndex kDefaultPartitionNum = 1;

static constexpr absl::string_view kEntryPointNameFmt = "qnn_partition_%d";

LiteRtStatus ResolveTargetSocInfo(const ::qnn::Options& options,
                                  const char* soc_model,
                                  std::optional<::qnn::SocInfo>& soc_info) {
  if (options.GetBackendType() == ::qnn::BackendType::kLpaiBackend) {
    const auto requested_soc_info = ::qnn::FindOrCreateSocInfo(soc_model);
    if (requested_soc_info.has_value() &&
        requested_soc_info->lpai_hw_version != 0) {
      soc_info = *requested_soc_info;
      return kLiteRtStatusOk;
    }

    LITERT_LOG(LITERT_ERROR, "Invalid LPAI target: %s.",
               soc_model != nullptr ? soc_model : "(unset)");
    return kLiteRtStatusErrorInvalidArgument;
  }

  soc_info = ::qnn::FindOrCreateSocInfo(soc_model);
  if (soc_model != nullptr && !soc_info.has_value()) {
    LITERT_LOG(LITERT_ERROR, "Unexpected SoC model: %s", soc_model);
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

bool IsWeightSharingSupported() {
#if defined(__x86_64__) || defined(_M_X64)
  // TODO(jiunkaiy): Enable weight sharing only on SoCs v73 and later.
  // For now, rely on the QAIRT SDK to disable it on unsupported platforms.
  return true;
#else
  return false;
#endif
}

LiteRtStatus MoveSchematic(absl::string_view graph_name,
                           absl::string_view dest_dir_str) {
  if (dest_dir_str.empty()) return kLiteRtStatusOk;
  std::error_code ec;
  std::filesystem::path dest_dir = std::string(dest_dir_str);
  std::filesystem::path schematic_file_name(
      absl::StrCat(graph_name, "_schematic.bin"));
  std::filesystem::path src_path =
      std::filesystem::current_path(ec) / schematic_file_name;
  if (ec) {
    LITERT_LOG(LITERT_ERROR, "Failed to get current CWD for schematic move: %s",
               ec.message().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (!std::filesystem::exists(src_path, ec) || ec) {
    LITERT_LOG(LITERT_ERROR, "QNN schematic file does not exist at %s: %s",
               src_path.c_str(), ec ? ec.message().c_str() : "Not found");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::filesystem::create_directories(dest_dir, ec);
  if (ec) {
    LITERT_LOG(LITERT_ERROR, "Failed to create directory %s: %s",
               dest_dir.c_str(), ec.message().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::filesystem::path dest_path = dest_dir / schematic_file_name;
  if (std::filesystem::exists(dest_path, ec) && !ec) {
    if (std::filesystem::equivalent(src_path, dest_path, ec)) {
      // Source and destination are the same file, no need to copy.
      return kLiteRtStatusOk;
    }
    if (ec) {
      // Ignore error from equivalent if it's just because file doesn't exist,
      // but here we already checked exists(dest_path), so it shouldn't fail
      // unless there is a permissions issue.
      LITERT_LOG(LITERT_ERROR, "Failed to check if paths are equivalent: %s",
                 ec.message().c_str());
      return kLiteRtStatusErrorRuntimeFailure;
    }
  }
  std::filesystem::copy_file(src_path, dest_path,
                             std::filesystem::copy_options::overwrite_existing,
                             ec);
  if (ec) {
    LITERT_LOG(LITERT_ERROR, "Failed to copy schematic file from %s to %s: %s",
               src_path.c_str(), dest_path.c_str(), ec.message().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::filesystem::remove(src_path, ec);
  if (ec) {
    LITERT_LOG(LITERT_ERROR, "Failed to remove source schematic file %s: %s",
               src_path.c_str(), ec.message().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

::qnn::ContextConfigs BuildCompileContextConfigs(
    const ::qnn::Options& options, bool enable_effective_weight_sharing) {
  ::qnn::ContextConfigsBuilder builder;
  if (enable_effective_weight_sharing) {
    builder.Emplace<::qnn::HtpWeightSharingConfig>(true);
    LITERT_LOG(LITERT_INFO, "Enable weight sharing feature");
  } else if (const auto performance_mode = options.GetGpuPerformanceMode();
             options.GetBackendType() == ::qnn::BackendType::kGpuBackend &&
             performance_mode != ::qnn::GpuPerformanceMode::kDefault) {
    builder.Emplace<::qnn::GpuPerformanceConfig>(performance_mode);
  }
  return std::move(builder).Build();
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

LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtHwAccelerators* supported_hardware) {
  if (!compiler_plugin || !supported_hardware) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *supported_hardware = kLiteRtHwAcceleratorNpu;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtParamIndex* num_supported_soc_models) {
  if (!compiler_plugin || !num_supported_soc_models) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_supported_soc_models = ::qnn::kSocInfos.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (!compiler_plugin || !soc_model_name) {
    return kLiteRtStatusErrorInvalidArgument;
  } else if (soc_model_idx < 0 || soc_model_idx >= ::qnn::kSocInfos.size()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *soc_model_name = ::qnn::kSocInfos[soc_model_idx].soc_name.data();
  return kLiteRtStatusOk;
}

//
// Compiled Result Definition
//

struct LiteRtCompiledResultT {
  std::vector<std::vector<char>> context_bin;
  std::vector<std::string> graph_names;
  // byte_code_index[i] is the index of the byte code in context_bin that
  // corresponds to the i-th call.
  std::vector<size_t> byte_code_index;
  // Hold the context handles for Just-In-Time if enabled.
  std::vector<QnnManager::ContextHandle> context_handles;
  // Hold the QnnJitGraph for each subgraph for Just-In-Time.
  std::vector<std::unique_ptr<litert::qnn::QnnJitGraph>> jit_graphs;
};

LiteRtStatus LiteRtGetCompiledResultHandle(LiteRtCompiledResult compiled_result,
                                           LiteRtParamIndex call_idx,
                                           LiteRtJitExecutable* handle) {
  if (!compiled_result || !handle) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (compiled_result->jit_graphs.empty()) {
    *handle = nullptr;
    return kLiteRtStatusOk;
  }
  if (call_idx >= compiled_result->jit_graphs.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *handle = reinterpret_cast<LiteRtJitExecutable>(
      compiled_result->jit_graphs[call_idx].get());
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  if (!compiled_result || !byte_code || !byte_code_size) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  *byte_code = compiled_result->context_bin[byte_code_idx].data();
  *byte_code_size = compiled_result->context_bin[byte_code_idx].size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultCallInfo(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex call_idx,
    const void** call_info, size_t* call_info_size,
    LiteRtParamIndex* byte_code_idx) {
  if (!compiled_result || !call_info || !call_info_size) {
    return kLiteRtStatusErrorInvalidArgument;
  } else if (call_idx >= compiled_result->graph_names.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }

  *call_info = compiled_result->graph_names.at(call_idx).data();
  *call_info_size = compiled_result->graph_names.at(call_idx).size();
  *byte_code_idx = compiled_result->byte_code_index[call_idx];

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompiledResultCalls(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_calls) {
  if (!compiled_result || !num_calls) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_calls = compiled_result->graph_names.size();
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompiledResult(LiteRtCompiledResult compiled_result) {
  delete compiled_result;
}

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (!compiled_result || !num_byte_code) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_byte_code = !compiled_result->jit_graphs.empty()
                       ? compiled_result->jit_graphs.size()
                       : compiled_result->context_bin.size();
  return kLiteRtStatusOk;
}

//
// Plugin Definition
//

// Plugins can hold state.
class LiteRtCompilerPluginT {
 public:
  LiteRtCompilerPluginT(const LiteRtCompilerContext* ctx,
                        LiteRtEnvironmentOptions env_options,
                        LiteRtOptions litert_options)
      : ctx_(ctx) {
    if (litert_options) {
      opts_ = litert::internal::OptionsWrapper(
          litert::internal::ContextWrapper(ctx), litert_options,
          litert::OwnHandle::kNo);
      if (opts_) {
        auto opq = opts_->GetOpaqueOptions();
        if (opq) {
          auto target_opq_status =
              opq->FindOpaqueOptions(LrtQualcommOptionsGetIdentifier());
          if (target_opq_status) {
            const char* options_data =
                static_cast<const char*>(target_opq_status.Value());
            LrtQualcommOptions options_handle = nullptr;
            if (LrtCreateQualcommOptionsFromToml(
                    options_data, &options_handle) == kLiteRtStatusOk) {
              qualcomm_options_ =
                  litert::qualcomm::QualcommOptions(options_handle);
              InitQnnOptions(qnn_options_, qualcomm_options_.Value());
            }
          }
        }
      }
    }

    if (env_options && ctx) {
      LiteRtAny compiler_plugin_lib_dir_any;
      auto status = ctx->get_environment_options_value(
          env_options, kLiteRtEnvOptionTagCompilerPluginLibraryDir,
          &compiler_plugin_lib_dir_any);
      if (status == kLiteRtStatusOk && compiler_plugin_lib_dir_any.str_value) {
        shared_library_dir_ =
            std::string(compiler_plugin_lib_dir_any.str_value);
      }
    }
  }

  const ::qnn::Options& Options() const { return qnn_options_; }

  QnnManager* GetOrCreateQnnManager(const ::qnn::Options& options) {
    if (qnn_manager_) {
      if (qnn_manager_->GetOptions().GetBackendType() ==
          options.GetBackendType()) {
        return qnn_manager_.get();
      }
      LITERT_LOG(LITERT_INFO,
                 "Recreating QNN manager because backend type changed from %d "
                 "to %d",
                 static_cast<int>(qnn_manager_->GetOptions().GetBackendType()),
                 static_cast<int>(options.GetBackendType()));
    }
    auto qnn_manager_or = QnnManager::Create(options, shared_library_dir_);
    if (!qnn_manager_or) {
      LITERT_LOG(LITERT_ERROR, "%s", qnn_manager_or.Error().Message().data());
      return nullptr;
    }
    qnn_backend_.reset();
    qnn_manager_ = std::move(*qnn_manager_or);
    return qnn_manager_.get();
  }

  ::qnn::QnnBackend* GetOrCreateQnnBackend(
      const ::qnn::Options& options, std::optional<::qnn::SocInfo> soc_info) {
    if (qnn_backend_) {
      if (soc_info.has_value() &&
          qnn_backend_->GetSocInfo().soc_model != soc_info->soc_model) {
        LITERT_LOG(LITERT_ERROR,
                   "QNN backend SoC mismatch: current %s, target %s",
                   qnn_backend_->GetSocInfo().soc_name.data(),
                   soc_info->soc_name.data());
        return nullptr;
      }
      return qnn_backend_.get();
    }
    auto backend = ::qnn::CreateBackend(qnn_manager_->Api(), options, soc_info,
                                        true, qnn_manager_->GetSdkVersion());
    if (!backend) {
      LITERT_LOG(LITERT_ERROR, "Failed to initialize QNN backend");
      return nullptr;
    }
    qnn_backend_ = std::move(backend);
    return qnn_backend_.get();
  }

  const LiteRtCompilerContext* ctx() const { return ctx_; }

  std::vector<LiteRtTransformation>& Transformations() {
    return transformations_;
  }

 private:
  const LiteRtCompilerContext* ctx_;
  litert::Expected<litert::internal::OptionsWrapper> opts_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null options");
  litert::Expected<litert::qualcomm::QualcommOptions> qualcomm_options_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null Qualcomm options");
  ::qnn::Options qnn_options_{};
  std::optional<std::string> shared_library_dir_;
  QnnManager::Ptr qnn_manager_ = nullptr;
  std::unique_ptr<::qnn::QnnBackend> qnn_backend_ = nullptr;
  std::vector<LiteRtTransformation> transformations_;
};

LiteRtStatus LiteRtCreateCompilerPlugin(
    const LiteRtCompilerContext* compiler_context,
    LiteRtCompilerPlugin* compiler_plugin, LiteRtEnvironmentOptions env,
    LiteRtOptions options) {
  if (compiler_context == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Compiler context is null");
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (options == nullptr || env == nullptr) {
    LITERT_LOG(LITERT_WARNING,
               "QNN compiler plugin created with null options, these will be "
               "defaulted.");
  }
  // Propagate the min logger severity from the environment.
  if (env != nullptr) {
    LiteRtPropagateMinLoggerSeverityWithCompilerContext(compiler_context, env);
  }

  auto* plugin = new LiteRtCompilerPluginT(compiler_context, env, options);
  if (!plugin->GetOrCreateQnnManager(plugin->Options())) {
    delete plugin;
    return kLiteRtStatusErrorRuntimeFailure;
  }
  *compiler_plugin = plugin;
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin compiler_plugin) {
  delete compiler_plugin;
}

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (!compiler_plugin || !sdk_version) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  QnnManager* qnn_manager =
      compiler_plugin->GetOrCreateQnnManager(compiler_plugin->Options());
  if (!qnn_manager) {
    LITERT_LOG(LITERT_ERROR, "QNN manager is not initialized");
    return kLiteRtStatusErrorRuntimeFailure;
  }

  const char* build_id = nullptr;
  if (qnn_manager->Api() == nullptr) {
    LITERT_LOG(LITERT_ERROR, "QNN API not resolved");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (qnn_manager->Api()->backendGetBuildId(&build_id) != QNN_SUCCESS) {
    LITERT_LOG(LITERT_ERROR, "Failed to get QNN backend build ID");
    return kLiteRtStatusErrorRuntimeFailure;
  }

  *sdk_version = build_id;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin compiler_plugin,
                                           const char* soc_model,
                                           LiteRtSubgraph subgraph,
                                           LiteRtOpList selected_ops) {
  ::litert::compiler::Subgraph graph(compiler_plugin->ctx(), subgraph);
  std::optional<::qnn::SocInfo> opt_soc_model;
  LITERT_RETURN_IF_ERROR(ResolveTargetSocInfo(compiler_plugin->Options(),
                                              soc_model, opt_soc_model));
  QnnManager* qnn_manager =
      compiler_plugin->GetOrCreateQnnManager(compiler_plugin->Options());
  if (!qnn_manager) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  ::qnn::QnnBackend* qnn_backend = compiler_plugin->GetOrCreateQnnBackend(
      compiler_plugin->Options(), opt_soc_model);
  if (!qnn_backend) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  const auto ops = graph.Ops();
  for (size_t op_index = 0; op_index < ops.size(); ++op_index) {
    const auto& op = ops[op_index];
    // default constructed, won't add tensor to QNN
    ::qnn::TensorPool tensor_pool;
    std::vector<::qnn::TensorWrapperRef> input_tensors;
    for (const auto& input : op.Inputs()) {
      ::qnn::TensorWrapper* res{nullptr};
      LITERT_RETURN_IF_ERROR(
          litert::qnn::ConvertTensor(input, tensor_pool, res));
      input_tensors.emplace_back(*res);
    }

    std::vector<::qnn::TensorWrapperRef> output_tensors;
    for (const auto& output : op.Outputs()) {
      ::qnn::TensorWrapper* res{nullptr};
      LITERT_RETURN_IF_ERROR(
          litert::qnn::ConvertTensor(output, tensor_pool, res));
      output_tensors.emplace_back(*res);
    }

    std::vector<::qnn::OpWrapper> op_wrappers;
    LITERT_RETURN_IF_ERROR(litert::qnn::ConvertOp(
        compiler_plugin->Options(), op, tensor_pool, input_tensors,
        output_tensors, op_wrappers, op_index, qnn_manager->GetSdkVersion()));

    // Empty op_wrappers means the op is not supported by QNN.
    if (op_wrappers.empty()) {
      continue;
    }

    // Validate all OPs by QNN.
    if (std::all_of(
            op_wrappers.begin(), op_wrappers.end(),
            [qnn_manager, qnn_backend](::qnn::OpWrapper& op_wrapper) -> bool {
              return kLiteRtStatusOk ==
                     qnn_manager->ValidateOp(*qnn_backend, op_wrapper);
            })) {
      LITERT_RETURN_IF_ERROR(
          // Use default partition index if vendor doesn't support multiple
          // partitions.
          compiler_plugin->ctx()->push_op(selected_ops, op.Get(),
                                          kDefaultPartitionIndex));
    } else {
      LITERT_LOG(LITERT_ERROR, "%s",
                 litert::qnn::DescribeUnsupportedOp(op_index, op).c_str());
    }
  }

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  litert::compiler::Model model(compiler_plugin->ctx(), partitions);
  auto num_partitions = model.NumSubgraphs();

  LITERT_LOG(LITERT_INFO, "Starting QNN compilation for %d subgraphs.",
             num_partitions);

  auto backend_options = compiler_plugin->Options();
  auto compose_graph_options = compiler_plugin->Options();
  std::optional<::qnn::SocInfo> opt_soc_model;
  LITERT_RETURN_IF_ERROR(
      ResolveTargetSocInfo(backend_options, soc_model, opt_soc_model));
  if (soc_model != nullptr) {
    LITERT_LOG(LITERT_INFO, "Compiling QNN SoC target: %s", soc_model);
  }
  if (backend_options.GetBackendType() == ::qnn::BackendType::kLpaiBackend) {
    LITERT_LOG(LITERT_INFO, "LPAI HW version: v%u.",
               opt_soc_model->lpai_hw_version);
  }

  auto result = std::make_unique<LiteRtCompiledResultT>();
  // Prepare one context binary per partition, since each partition is a
  // separate subgraph that maps to a single Dispatch Op in the compiled the
  // model.
  result->context_bin.resize(num_partitions);
  result->byte_code_index.resize(num_partitions);
  if (!backend_options.GetSchematicDir().empty()) {
    LITERT_LOG(LITERT_INFO,
               "Schematic directory is set. Enabling optrace profiling. "
               "(Original profiling level: %d)",
               static_cast<int>(backend_options.GetProfiling()));
    backend_options.SetProfiling(::qnn::Profiling::kOptrace);
  }
  if (!backend_options.GetSaverOutputDir().empty()) {
    LITERT_LOG(
        LITERT_WARNING,
        "Overriding graph IO tensor mem type to Raw because Saver is enabled.");
    backend_options.SetGraphIOTensorMemType(::qnn::GraphIOTensorMemType::kRaw);
    compose_graph_options.SetGraphIOTensorMemType(
        ::qnn::GraphIOTensorMemType::kRaw);
  }
  const bool ir_backend_override =
      !backend_options.GetDlcDir().empty() &&
      backend_options.GetBackendType() != ::qnn::BackendType::kIrBackend;
  if (ir_backend_override) {
    LITERT_LOG(LITERT_WARNING,
               "Using IR Backend for compilation because DLC dir is set.");
    backend_options.SetBackendType(::qnn::BackendType::kIrBackend);
  }

  if (backend_options.GetBackendType() == ::qnn::BackendType::kIrBackend) {
    std::string dlc_dir(backend_options.GetDlcDir());
    if (!dlc_dir.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(dlc_dir, ec);
      if (ec) {
        LITERT_LOG(LITERT_ERROR, "Failed to create DLC directory %s: %s",
                   dlc_dir.c_str(), ec.message().c_str());
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }
  } else if (backend_options.GetBackendType() ==
             ::qnn::BackendType::kHtpBackend) {
    std::string schematic_dir(backend_options.GetSchematicDir());
    if (!schematic_dir.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(schematic_dir, ec);
      if (ec) {
        LITERT_LOG(LITERT_ERROR, "Failed to create schematic directory %s: %s",
                   schematic_dir.c_str(), ec.message().c_str());
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }
  }

  QnnManager* qnn_manager =
      compiler_plugin->GetOrCreateQnnManager(backend_options);
  if (!qnn_manager) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  ::qnn::QnnBackend* qnn_backend =
      compiler_plugin->GetOrCreateQnnBackend(backend_options, opt_soc_model);
  if (!qnn_backend) {
    return kLiteRtStatusErrorRuntimeFailure;
  }

  // Map of LiteRt buffer id to context handle index.
  // This map memerizes the last context handle index of a weight was registered
  // in.
  WeightSharingMap weight_sharing_map;
  LiteRtContextHandleIdx next_context_handle_idx = 0;

  const bool share_contexts = backend_options.GetEnableWeightSharing();
  std::vector<QnnManager::ContextHandle> context_handles;

  // Compile each partition (subgraph) individually.
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    LiteRtContextHandleIdx context_handle_idx = next_context_handle_idx;
    uint64_t largest_weight_size = 0;
    // Check all weights in this subgraph, see if any of them were previously
    // seen and added to existing qnn context, use the largest weight size to
    // determine which context to use.
    LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(partition_idx));
    if (share_contexts) {
      for (const auto& op : subgraph.Ops()) {
        for (const auto& input : op.Inputs()) {
          if (input.IsConstant()) {
            auto buffer_id = input.Weights().BufferId();
            auto it = weight_sharing_map.find(buffer_id);
            if (it != weight_sharing_map.end()) {
              if (input.Weights().Bytes().size() >= largest_weight_size) {
                context_handle_idx = it->second;
                largest_weight_size = input.Weights().Bytes().size();
              }
            }
          }
        }
      }
    }
    // If we didn't find a existing context handle for this subgraph, create a
    // new one.
    if (context_handle_idx == next_context_handle_idx) {
      // Initialize context.
      LITERT_LOG(LITERT_INFO, "%s", "Creating context handle");
      bool enable_effective_weight_sharing = false;
      if (backend_options.GetEnableWeightSharing()) {
        if (backend_options.GetBackendType() !=
            ::qnn::BackendType::kHtpBackend) {
          LITERT_LOG(LITERT_ERROR,
                     "Weight sharing is only supported in HTP backend.");
          return kLiteRtStatusErrorInvalidArgument;
        }
        if (num_partitions != kDefaultPartitionNum &&
            IsWeightSharingSupported()) {
          enable_effective_weight_sharing = true;
        } else {
          LITERT_LOG(LITERT_WARNING,
                     "Disable weight sharing feature. Only support with "
                     "multiple partitions and on x86-64 host");
        }
      }
      const auto context_configs = BuildCompileContextConfigs(
          backend_options, enable_effective_weight_sharing);
      auto context_handle = qnn_manager->CreateContextHandle(
          *qnn_backend,
          context_configs.NullTerminatedConfigs(),
          backend_options.GetProfiling());
      if (!context_handle) {
        LITERT_LOG(LITERT_ERROR, "%s", context_handle.Error().Message().data());
        return context_handle.Error().Status();
      }
      context_handles.push_back(std::move(context_handle.Value()));
      LITERT_LOG(LITERT_INFO, "%s", "Context handle created");
      ++next_context_handle_idx;
    }
    // Set context handle index for all weight buffers in this subgraph.
    LITERT_ASSIGN_OR_RETURN(auto partition, model.Subgraph(partition_idx));
    for (const auto& op : partition.Ops()) {
      for (const auto& input : op.Inputs()) {
        if (input.IsConstant()) {
          auto buffer_id = input.Weights().BufferId();
          weight_sharing_map[buffer_id] = context_handle_idx;
        }
      }
    }

    // Compose graphs.
    LITERT_LOG(LITERT_INFO, "%s", "Composing graph");
    std::string& entry_point_name = result->graph_names.emplace_back();
    result->byte_code_index[partition_idx] = context_handle_idx;
    entry_point_name = absl::StrFormat(kEntryPointNameFmt, partition_idx);
    LITERT_LOG(LITERT_INFO, "Entry point name: %s", entry_point_name.c_str());

    std::vector<::qnn::TensorWrapper> inputs;
    std::vector<::qnn::TensorWrapper> outputs;

    LITERT_RETURN_IF_ERROR(litert::qnn::ComposeGraph(
        compiler_plugin->ctx(), *qnn_manager, *qnn_backend,
        context_handles[context_handle_idx].Get(),
        context_handles[context_handle_idx].get_profile_handle(),
        partition.Get(), entry_point_name, compose_graph_options, &inputs,
        &outputs));
    LITERT_LOG(LITERT_INFO, "%s", "Graph composed");

    if (!backend_options.GetSchematicDir().empty() &&
        qnn_manager->GetSdkVersion() < ::qnn::SdkVersion{2, 50, 0}) {
      LITERT_RETURN_IF_ERROR(
          MoveSchematic(entry_point_name, backend_options.GetSchematicDir()));
    }

    if (backend_options.GetEnableJustInTime()) {
      auto jit_graph = std::make_unique<litert::qnn::QnnJitGraph>();
      jit_graph->context_handle = context_handles[context_handle_idx].Get();
      jit_graph->profile_handle =
          context_handles[context_handle_idx].get_profile_handle();
      jit_graph->graph_name = entry_point_name;
      jit_graph->inputs = std::move(inputs);
      jit_graph->outputs = std::move(outputs);
      result->jit_graphs.push_back(std::move(jit_graph));
    }
  }

  if (!backend_options.GetSaverOutputDir().empty()) {
    LITERT_LOG(LITERT_WARNING,
               "Since Saver is enabled, functional context binaries are "
               "excluded from the compiled TFLite.");
    result->context_bin.resize(next_context_handle_idx);
    *compiled_result = result.release();
    return kLiteRtStatusOk;
  }

  if (backend_options.GetBackendType() == ::qnn::BackendType::kIrBackend) {
    LITERT_LOG(LITERT_WARNING,
               "Since IR backend is enabled, functional context binaries are "
               "excluded from the compiled TFLite.");
    result->context_bin.resize(next_context_handle_idx);
    *compiled_result = result.release();
    return kLiteRtStatusOk;
  } else if (backend_options.GetEnableJustInTime()) {
    LITERT_LOG(LITERT_INFO,
               "Just-In-Time enabled. Skipping context binary generation.");
    result->context_handles = std::move(context_handles);
  } else {
    // Generate context binary.
    result->context_bin.resize(next_context_handle_idx);
    for (int i = 0; i < next_context_handle_idx; ++i) {
      LITERT_LOG(LITERT_INFO, "%s", "Generating context binary");
      LITERT_RETURN_IF_ERROR(qnn_manager->GenerateContextBinary(
          context_handles[i].Get(), result->context_bin[i]));
      LITERT_LOG(LITERT_INFO, "Context binary %d generated", i);
    }
  }
  *compiled_result = result.release();

  return kLiteRtStatusOk;
}

namespace {

// Experimental graph transformations (disabled by default; enabled manually
// via comma-separated tokens in QualcommOptions::GetGraphTransform()).
struct GraphTransformFilter {
  bool legalize_int32_sign = false;
  bool legalize_int32_reduce_max = false;
  bool entry_embedding = false;
  bool mlp_quant = false;
  bool attention_chunk = false;
  bool rope = false;
  bool gqa = false;
  bool fold_const_dequantize = false;

  static GraphTransformFilter FromOptions(absl::string_view graph_transform) {
    GraphTransformFilter filter;
    if (graph_transform.empty()) {
      return filter;
    }
    const auto tokens = absl::StrSplit(graph_transform, ',', absl::SkipEmpty());
    for (absl::string_view raw_token : tokens) {
      absl::string_view token = absl::StripAsciiWhitespace(raw_token);
      bool enable = true;
      if (!token.empty() && token.front() == '-') {
        enable = false;
        token.remove_prefix(1);
      }
      if (token == "experimental_all") {
        filter.legalize_int32_sign = enable;
        filter.legalize_int32_reduce_max = enable;
        filter.entry_embedding = enable;
        filter.mlp_quant = enable;
        filter.attention_chunk = enable;
        filter.rope = enable;
        filter.gqa = enable;
      } else if (token == "experimental_legalize") {
        filter.legalize_int32_sign = enable;
        filter.legalize_int32_reduce_max = enable;
      } else if (token == "experimental_model") {
        filter.entry_embedding = enable;
        filter.mlp_quant = enable;
        filter.attention_chunk = enable;
        filter.rope = enable;
      } else if (token == "int32_sign") {
        filter.legalize_int32_sign = enable;
      } else if (token == "int32_reduce_max") {
        filter.legalize_int32_reduce_max = enable;
      } else if (token == "entry_embedding") {
        filter.entry_embedding = enable;
      } else if (token == "mlp_quant") {
        filter.mlp_quant = enable;
      } else if (token == "attention_chunk") {
        filter.attention_chunk = enable;
      } else if (token == "rope") {
        filter.rope = enable;
      } else if (token == "gqa") {
        filter.gqa = enable;
      } else if (token == "fold_const_dequantize") {
        filter.fold_const_dequantize = enable;
      }
    }
    return filter;
  }
};

}  // namespace

LiteRtStatus LiteRtCompilerPluginRegisterAllTransformations(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtTransformation** transformations, LiteRtParamIndex* num_patterns) {
  if (!compiler_plugin || !transformations || !num_patterns) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  ResetOrphanRegistry();
  ResetRopeTransformationState();
  ResetAttentionChunkTransformationState();
  ResetEntryEmbeddingTransformationState();
  compiler_plugin->Transformations().clear();

  const auto filter = GraphTransformFilter::FromOptions(
      compiler_plugin->Options().GetGraphTransform());

  if (filter.gqa) {
    compiler_plugin->Transformations().push_back({
        &GqaTransformation,
        "GqaTransformation",
        100,
    });
  }
  if (filter.legalize_int32_sign) {
    compiler_plugin->Transformations().push_back({
        &LegalizeInt32SignTransformation,
        "LegalizeInt32SignTransformation",
        100,
    });
  }
  if (filter.legalize_int32_reduce_max) {
    compiler_plugin->Transformations().push_back({
        &LegalizeInt32ReduceMaxTransformation,
        "LegalizeInt32ReduceMaxTransformation",
        100,
    });
  }
  if (filter.entry_embedding) {
    compiler_plugin->Transformations().push_back({
        &EntryEmbeddingTransformation,
        "EntryEmbeddingTransformation",
        100,
    });
    compiler_plugin->Transformations().push_back({
        &EntryEmbeddingTrigFoldTransformation,
        "EntryEmbeddingTrigFoldTransformation",
        95,
    });
  }
  if (filter.mlp_quant) {
    compiler_plugin->Transformations().push_back({
        &MLPInt8QuantTransformation,
        "MLPInt8QuantTransformation",
        100,
    });
  }
  if (filter.attention_chunk) {
    compiler_plugin->Transformations().push_back({
        &AttentionChunkTransformation,
        "AttentionChunkTransformation",
        100,
    });
  }
  if (filter.rope) {
    compiler_plugin->Transformations().push_back({
        &RopeTransformation,
        "RopeTransformation",
        90,
    });
  }
  if (filter.entry_embedding || filter.rope || filter.attention_chunk ||
      filter.gqa) {
    compiler_plugin->Transformations().push_back({
        &OrphanCleanupTransformation,
        "OrphanCleanupTransformation",
        80,
    });
  }
  if (filter.fold_const_dequantize) {
    compiler_plugin->Transformations().push_back({
        &FoldConstDequantizeTransformation,
        "FoldConstDequantizeTransformation",
        100,
    });
  }

  *num_patterns = compiler_plugin->Transformations().size();
  *transformations = compiler_plugin->Transformations().data();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(
    LiteRtApiVersion api_version, LiteRtCompilerPlugin compiler_plugin,
    LiteRtEnvironmentOptions env, LiteRtOptions options,
    const char* soc_model_name) {
  // Check LiteRt API version for backward compatibility.
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    LITERT_LOG(
        LITERT_ERROR,
        "Incompatible compiler version. Found LiteRT API version %d.%d.%d, "
        "but version <= %d.%d.%d is required.",
        api_version.major, api_version.minor, api_version.patch,
        kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  } else if (LiteRtCompareApiVersion(api_version, kApiVersion) < 0) {
    LITERT_LOG(LITERT_WARNING,
               "LiteRT API version (%d.%d.%d) is older than the "
               "compiler plugin version (%d.%d.%d). An update is recommended.",
               api_version.major, api_version.minor, api_version.patch,
               kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
  }

  // Check if the SoC model is supported.
  // TODO(jiunkaiy): Validate SoC support through the global config API.
  std::optional<::qnn::SocInfo> soc_info;
  LITERT_RETURN_IF_ERROR(ResolveTargetSocInfo(compiler_plugin->Options(),
                                              soc_model_name, soc_info));

  // Check if the QAIRT SDK version meets the minimum required version.
  QnnManager* qnn_manager =
      compiler_plugin->GetOrCreateQnnManager(compiler_plugin->Options());
  if (!qnn_manager) {
    LITERT_LOG(LITERT_ERROR, "Failed to obtain QNN manager");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  // The QNN fix for QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION was introduced in
  // v2.35.0.
  const auto sdk_version = qnn_manager->GetSdkVersion();
  if (sdk_version < ::qnn::SdkVersion{2, 35, 0}) {
    LITERT_LOG(LITERT_ERROR,
               "QAIRT SDK v%d.%d.%d is not supported; please upgrade to "
               "v2.35.0 or later",
               sdk_version.major, sdk_version.minor, sdk_version.patch);
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  }
  return kLiteRtStatusOk;
}

namespace {

static const LiteRtCompilerPluginInterface_V1 QnnCompilerPluginInterface = {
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
    if (interface_id == kLiteRtCompilerPluginInterfaceBasic) {
      *out_interface = &QnnCompilerPluginInterface;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
