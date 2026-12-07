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

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>  // NOLINT
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <tuple>
#include <utility>
#include <vector>

#include "neuron/api/NeuronAdapter.h"
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/options/litert_mediatek_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_opaque_options_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/mediatek/compiler/compile_model.h"
#include "litert/vendors/mediatek/compiler/create_model.h"
#include "litert/vendors/mediatek/compiler/legalizations/common_op_legalization.h"
#include "litert/vendors/mediatek/compiler/legalizations/operand_map.h"
#include "litert/vendors/mediatek/compiler/transformations/attention_chunk_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/attention_mask_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/entry_embedding_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/index_arith_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/mlp_quant_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/orphan_cleanup_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/rms_norm_quant_transformation.h"
#include "litert/vendors/mediatek/compiler/transformations/rope_transformation.h"
#include "litert/vendors/mediatek/neuron_adapter_api.h"
#include "litert/vendors/mediatek/schema/neuron_schema_generated.h"
#include "litert/vendors/mediatek/schema/schema_resolver.h"

//
// Configurations
//

using litert::Error;
using litert::Expected;
using litert::mediatek::NeuronAdapterApi;
using litert::mediatek::NeuronCompilationPtr;
using litert::mediatek::NeuronModelPtr;
using litert::mediatek::OperandMap;

namespace {

namespace fs = std::filesystem;

constexpr char kPluginManufacturer[] = "MediaTek";

// clang-format off
constexpr std::pair<const char*, const char*> kPluginSocModels[] = {
    {"mt6853", "mt6853"},
    {"mt6877", "mt6877"},
    {"mt6878", "mt6878"},
    {"mt6879", "mt6879"},
    {"mt6886", "mt6886"},
    {"mt6893", "mt6893"},
    {"mt6895", "mt6895"},
    {"mt6897", "mt6897"},
    {"mt6899", "mt6899"},
    {"mt6983", "mt6983"},
    {"mt6985", "mt6985"},
    {"mt6989", "mt6989"},
    {"mt6991", "mt6991"},
    {"mt6993", "mt6993"},
    {"mt8171", "mt8171"},
    {"mt8188", "mt8188"},
    {"mt8189", "mt8189"},
};

// LINT.IfChange(supported_ops)
constexpr LiteRtOpCode kSupportedOps[] = {
    kLiteRtOpCodeTflAdd,
    kLiteRtOpCodeTflMul,
    kLiteRtOpCodeTflBatchMatmul,
    kLiteRtOpCodeTflFullyConnected,
    kLiteRtOpCodeTflReshape,
    kLiteRtOpCodeTflTranspose,
    kLiteRtOpCodeTflRsqrt,
    kLiteRtOpCodeTflConcatenation,
    kLiteRtOpCodeTflQuantize,
    kLiteRtOpCodeTflSlice,
    kLiteRtOpCodeTflStridedSlice,
    kLiteRtOpCodeTflSplit,
    kLiteRtOpCodeTflSub,
    kLiteRtOpCodeTflTanh,
    kLiteRtOpCodeTflSoftmax,
    kLiteRtOpCodeTflMean,
    kLiteRtOpCodeTflGelu,
    kLiteRtOpCodeTflPad,
    kLiteRtOpCodeTflLogistic,
    kLiteRtOpCodeTflSum,
    kLiteRtOpCodeTflConv2d,
    kLiteRtOpCodeTflDepthwiseConv2d,
    kLiteRtOpCodeTflSquaredDifference,
    kLiteRtOpCodeTflResizeBilinear,
    kLiteRtOpCodeTflResizeNearestNeighbor,
    kLiteRtOpCodeTflTransposeConv,
    kLiteRtOpCodeTflMaxPool2d,
    kLiteRtOpCodeTflDequantize,
    kLiteRtOpCodeTflPadv2,
    kLiteRtOpCodeTflHardSwish,
    kLiteRtOpCodeTflAveragePool2d,
    kLiteRtOpCodeTflReduceMax,
    kLiteRtOpCodeTflSqrt,
    kLiteRtOpCodeTflDiv,
    kLiteRtOpCodeTflCast,
    kLiteRtOpCodeTflPrelu,
    kLiteRtOpCodeTflLeakyRelu,
    kLiteRtOpCodeTflMaximum,
    kLiteRtOpCodeTflRelu,
    kLiteRtOpCodeTflAbs,
    kLiteRtOpCodeTflGreater,
    kLiteRtOpCodeTflMinimum,
    kLiteRtOpCodeTflTile,
    kLiteRtOpCodeTflUnpack,
    kLiteRtOpCodeTflLess,
    kLiteRtOpCodeShloComposite,
    kLiteRtOpCodeTflL2Normalization,
};
// LINT.ThenChange(./MediaTek_Neuro_Compiler.md:supported_ops)
// clang-format on

constexpr auto kNumPluginSocModels =
    sizeof(kPluginSocModels) / sizeof(kPluginSocModels[0]);

std::optional<const char*> FindSocModel(absl::string_view soc_model_name) {
  std::optional<const char*> soc_model;
  for (auto i = 0; i < kNumPluginSocModels; ++i) {
    if (absl::EqualsIgnoreCase(soc_model_name, kPluginSocModels[i].first)) {
      soc_model = kPluginSocModels[i].second;
      break;
    }
  }
  return soc_model;
}

void remove_directory(const std::string& path_to_remove) {
  // remove_all recursively deletes the directory and all its contents.
  std::uintmax_t count = fs::remove_all(path_to_remove);

  if (count > 0) {
    LITERT_LOG(LITERT_INFO,
               "Successfully removed directory and its contents: %s (%ju "
               "items deleted)",
               path_to_remove.c_str(), count);
  } else {
    // This might happen if the path didn't exist to begin with.
    LITERT_LOG(LITERT_INFO, "Could not remove or path did not exist: %s",
               path_to_remove.c_str());
  }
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
  *num_supported_soc_models = kNumPluginSocModels;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (!compiler_plugin || !soc_model_name) {
    return kLiteRtStatusErrorInvalidArgument;
  } else if (soc_model_idx < 0 || soc_model_idx >= kNumPluginSocModels) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *soc_model_name = kPluginSocModels[soc_model_idx].first;
  return kLiteRtStatusOk;
}

//
// Compiled Result Definition
//

// TODO: Revisit this struct after we extend the compiler plugin API to return
// results with more than one single bytecode.
struct LiteRtCompiledResultT {
  std::vector<std::string> graph_names;
  neuron::BytecodeBuilder bytebuilder;
};

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (!compiled_result || !num_byte_code) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // TODO(yunandrew) MTK should have one byte code per call. But now only one
  // bytecode is created for all partitions.
  *num_byte_code = 1;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  if (!compiled_result || !byte_code || !byte_code_size ||
      (byte_code_idx >= compiled_result->graph_names.size())) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *byte_code = compiled_result->bytebuilder.GetBytecode().first;
  *byte_code_size = compiled_result->bytebuilder.GetBytecode().second;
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

  auto& graph_name = compiled_result->graph_names[call_idx];
  *call_info = graph_name.data();
  *call_info_size = graph_name.size();
  // TODO: MTK should have one byte code per call.
  // Only one bytecode is created for all partitions, so the byte code index is
  // always 0.
  *byte_code_idx = 0;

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

//
// Plugin Definition
//

class LiteRtCompilerPluginT {
 public:
  LiteRtCompilerPluginT(const LiteRtCompilerContext* ctx,
                        LiteRtEnvironmentOptions env, LiteRtOptions options)
      : ctx_(ctx) {
    const char* mt_payload = "";
    if (options) {
      opts_ = litert::internal::OptionsWrapper(
          litert::internal::ContextWrapper(ctx), options,
          litert::OwnHandle::kNo);
      if (opts_) {
        opq_ = opts_->GetOpaqueOptions();
        if (opq_) {
          auto target_opq_status = opq_->FindOpaqueOptions("mediatek");
          if (target_opq_status) {
            mt_payload = static_cast<const char*>(target_opq_status.Value());
          }
        }
      }
    }
    if (auto status =
            LrtCreateMediatekOptionsFromToml(mt_payload, &mediatek_opts_);
        status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_ERROR, "Failed to parse mediatek options: %d", status);
    }
  }

  ~LiteRtCompilerPluginT() { LrtDestroyMediatekOptions(mediatek_opts_); }

  LrtMediatekOptions* GetMediatekOptions() { return mediatek_opts_; }

  ::litert::Expected<litert::internal::OpaqueOptionsWrapper>&
  GetOpaqueOptions() {
    return opq_;
  }

  void SetSubgraphIndex(int index) { subgraph_index_ = index; }
  int GetSubgraphIndex() const { return subgraph_index_; }
  const LiteRtCompilerContext* ctx() const { return ctx_; }

  const std::string* CachedSdkVersion() const {
    return sdk_version_.has_value() ? &*sdk_version_ : nullptr;
  }
  void SetSdkVersion(std::string sdk_version) {
    sdk_version_ = std::move(sdk_version);
  }

  std::vector<LiteRtTransformation>& Transformations() {
    return transformations_;
  }

 private:
  const LiteRtCompilerContext* ctx_;
  litert::Expected<litert::internal::OptionsWrapper> opts_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null options");
  litert::Expected<litert::internal::OpaqueOptionsWrapper> opq_ =
      litert::Error(kLiteRtStatusErrorInvalidArgument, "Null opaque options");
  LrtMediatekOptions* mediatek_opts_ = nullptr;
  int subgraph_index_ = 0;
  std::optional<std::string> sdk_version_;
  std::vector<LiteRtTransformation> transformations_;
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
  delete compiler_plugin;
}

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (!compiler_plugin || !sdk_version) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (const std::string* cached = compiler_plugin->CachedSdkVersion()) {
    *sdk_version = cached->c_str();
    return kLiteRtStatusOk;
  }

  // Load NeuronAdapter once to read the runtime version (e.g. "np8.2.24").
  auto api = NeuronAdapterApi::Create(
      /*shared_library_dir=*/std::nullopt,
      compiler_plugin->GetMediatekOptions());
  if (!api) {
    LITERT_LOG(LITERT_ERROR, "Failed to load NeuronAdapter for SDK version: %s",
               api.Error().Message().c_str());
    return api.Error().Status();
  }
  const auto& v = (*api)->RuntimeVersion();
  compiler_plugin->SetSdkVersion(
      absl::StrFormat("np%u.%u.%u", v.major, v.minor, v.patch));
  *sdk_version = compiler_plugin->CachedSdkVersion()->c_str();
  return kLiteRtStatusOk;
}

namespace {

LiteRtStatus SetNeuronEnvironment(const char* soc_model) {
  // If we are running AOT on host, we dump the DLA to a directory for easier
  // debugging.
#ifndef __ANDROID__
  char* dla_directory_name = std::getenv("MTKNN_ADAPTER_DLA_DIR");
  char dla_directory_template[] = "/tmp/tempdir_dla.XXXXXXX";

  if (dla_directory_name == nullptr) {
    dla_directory_name = mkdtemp(dla_directory_template);
    if (dla_directory_name == nullptr) {
      int error_code = errno;
      LITERT_LOG(LITERT_ERROR,
                 "Failed to make DLA temporary directory, (errno=%d)",
                 error_code);
      return kLiteRtStatusErrorFileIO;
    }
    setenv("MTKNN_ADAPTER_DLA_DIR", dla_directory_name, /*overwrite=*/1);
  } else {
    std::error_code ec;
    fs::create_directories(dla_directory_name, ec);
  }

  LITERT_LOG(LITERT_INFO, "DLA dump directory path: %s", dla_directory_name);
#endif

  // A null soc_model is passed when performing JIT compilation.
  if (soc_model) {
    setenv("MTKNN_ADAPTER_DLA_PLATFORM", soc_model, /*overwrite=*/1);
  }

  return kLiteRtStatusOk;
}

Expected<std::tuple<std::optional<const char*>, NeuronAdapterApi::Ptr>>
CreateNeuronAdapterApi(const char* soc_model,
                       LiteRtCompilerPlugin compiler_plugin) {
  auto opt_soc_model = soc_model ? FindSocModel(soc_model) : std::nullopt;
  if (opt_soc_model) {
    LITERT_LOG(LITERT_INFO, "Compiling for MediaTek architecture: %s",
               *opt_soc_model);
  } else if (soc_model) {
    LITERT_LOG(LITERT_ERROR, "Unexpected SoC model: %s", soc_model);
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Failed to create Neuron Adapter API");
  }

  // Initialize SDK and load mediatek shared libraries.
  LITERT_ASSIGN_OR_RETURN(auto api, NeuronAdapterApi::Create(
                                        /*shared_library_dir=*/std::nullopt,
                                        compiler_plugin->GetMediatekOptions()));

  return std::make_tuple(opt_soc_model, std::move(api));
}

// TODO update this function to match the new legalizations.
bool IsOpSupported(const litert::compiler::Op& op,
                   const NeuronAdapterApi& neuron_adapter_api) {
  // NOTE: Currently we are demoing by just mapping simple f32 mul ops.  Use a
  // very loose guard for now -- only checking if op code is supported.
  for (auto supported_op : kSupportedOps) {
    if (op.Code() == supported_op &&
        litert::mediatek::VerifyCommonOp(op, op.Code(), neuron_adapter_api)) {
      return true;
    }
  }
  return false;
}

bool IsDataMovementOp(LiteRtOpCode code) {
  switch (code) {
    case kLiteRtOpCodeTflReshape:
    case kLiteRtOpCodeTflSlice:
    case kLiteRtOpCodeTflStridedSlice:
    case kLiteRtOpCodeTflCast:
    case kLiteRtOpCodeTflTranspose:
    case kLiteRtOpCodeTflConcatenation:
    case kLiteRtOpCodeTflSqueeze:
    case kLiteRtOpCodeTflExpandDims:
    case kLiteRtOpCodeTflSplit:
    case kLiteRtOpCodeTflUnpack:
    case kLiteRtOpCodeTflPack:
    case kLiteRtOpCodeTflTile:
      return true;
    default:
      return false;
  }
}

bool IsFloatOrQuantized(const litert::compiler::Tensor& t) {
  if (t.Get() == nullptr || t.IsConstant()) return false;
  const auto type = t.ElementType();
  return t.HasQuantization() || type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16 ||
         type == litert::ElementType::BFloat16;
}

// Unselects connected components of selected ops that are not worth a
// separate NPU dispatch: components consisting solely of data movement
// operations, or containing no floating-point/quantized compute tensors.
void DropTrivialComponents(const std::vector<litert::compiler::Op>& ops,
                           std::vector<bool>& selected) {
  const char* keep = std::getenv("LITERT_MEDIATEK_KEEP_TRIVIAL_PARTITIONS");
  if (keep != nullptr && keep[0] != '\0' && keep[0] != '0') return;
  const int n = static_cast<int>(ops.size());
  absl::flat_hash_map<LiteRtOp, int> index;
  for (int i = 0; i < n; ++i) index[ops[i].Get()] = i;
  std::vector<int> parent(n);
  for (int i = 0; i < n; ++i) parent[i] = i;
  auto find = [&](int x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (int i = 0; i < n; ++i) {
    if (!selected[i]) continue;
    for (const auto& out : ops[i].Outputs()) {
      for (const auto& use : out.Uses()) {
        auto it = index.find(use.user.Get());
        if (it != index.end() && selected[it->second]) {
          parent[find(i)] = find(it->second);
        }
      }
    }
  }
  absl::flat_hash_map<int, bool> all_data_movement;
  absl::flat_hash_map<int, bool> has_float;
  for (int i = 0; i < n; ++i) {
    if (!selected[i]) continue;
    const int root = find(i);
    auto dm = all_data_movement.emplace(root, true).first;
    dm->second = dm->second && IsDataMovementOp(ops[i].Code());
    auto fl = has_float.emplace(root, false).first;
    for (const auto& t : ops[i].Inputs()) {
      fl->second = fl->second || IsFloatOrQuantized(t);
    }
    for (const auto& t : ops[i].Outputs()) {
      fl->second = fl->second || IsFloatOrQuantized(t);
    }
  }
  bool has_non_trivial_component = false;
  for (const auto& [root, is_dm] : all_data_movement) {
    if (!is_dm && has_float[root]) {
      has_non_trivial_component = true;
      break;
    }
  }
  if (!has_non_trivial_component) return;
  for (int i = 0; i < n; ++i) {
    if (!selected[i]) continue;
    const int root = find(i);
    if (all_data_movement[root] || !has_float[root]) {
      selected[i] = false;
    }
  }
}

}  // namespace

LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin compiler_plugin,
                                           const char* soc_model,
                                           LiteRtSubgraph subgraph,
                                           LiteRtOpList selected_ops) {
  LITERT_CHECK_STATUS_OK(SetNeuronEnvironment(soc_model));

  auto soc_and_api = CreateNeuronAdapterApi(soc_model, compiler_plugin);
  if (!soc_and_api) {
    return soc_and_api.Error().Status();
  }

  LrtMediatekOptions* mtk_options = compiler_plugin->GetMediatekOptions();
  bool disable_dla_dir_removal = false;
  LrtGetMediatekOptionsDisableDlaDirRemoval(mtk_options,
                                            &disable_dla_dir_removal);
  absl::Cleanup dla_directory_cleanup = [disable_dla_dir_removal] {
    if (!disable_dla_dir_removal) {
      const char* dla_directory_name = std::getenv("MTKNN_ADAPTER_DLA_DIR");
      if (dla_directory_name) {
        remove_directory(dla_directory_name);
      }
    }
  };

  auto& [opt_soc_model, neuron_adapter_api] = soc_and_api.Value();

  litert::compiler::Subgraph graph(compiler_plugin->ctx(), subgraph);
  auto num_ops = graph.Ops().size();
  const auto& ops = graph.Ops();

  bool use_get_supported_operations = true;
  LrtGetMediatekOptionsUseGetSupportedOperations(mtk_options,
                                                 &use_get_supported_operations);

  // Use the static IsOpSupported list when either the SDK can't handle
  // NEURON_UNKNOWN ops or the user opted out of the get_supported_operations
  // path. Otherwise let the Neuron compiler decide which ops it can run.
  if (!use_get_supported_operations ||
      !neuron_adapter_api->IsFeatureEnabled(
          litert::mediatek::NeuronFeatureType::NEURON_FEATURE_UNKNOWN_OP)) {
    std::vector<bool> selected(num_ops);
    for (int op_idx = 0; op_idx < num_ops; ++op_idx) {
      selected[op_idx] = IsOpSupported(ops[op_idx], *neuron_adapter_api);
    }
    DropTrivialComponents(ops, selected);
    for (int op_idx = 0; op_idx < num_ops; ++op_idx) {
      if (!selected[op_idx]) {
        continue;
      }
      LITERT_RETURN_IF_ERROR(
          ops[op_idx].ctx()->push_op(selected_ops, ops[op_idx].Get(), 0));
    }
    return kLiteRtStatusOk;
  }
  LITERT_LOG(LITERT_INFO, "Use Get supported operations for partition.");

  Expected<void> status;
  // Mark un-legalized ops as unknown ops.
  absl::flat_hash_set<int> unknown_op_indices;
  for (int op_idx = 0; op_idx < num_ops; ++op_idx) {
    const auto& op = ops[op_idx];
    if (!IsOpSupported(op, *neuron_adapter_api)) {
      LITERT_LOG(LITERT_ERROR, "Unlegalized op: %d", op.Code());
      unknown_op_indices.insert(op_idx);
    }
  }

  // Create Model of the subgraph
  LITERT_ASSIGN_OR_RETURN(auto model, neuron_adapter_api->CreateModel());
  OperandMap operand_map(*neuron_adapter_api, model.get());
  status = CreateModel(compiler_plugin->ctx(), *neuron_adapter_api, graph,
                       "get supported graph", model.get(), &operand_map,
                       &unknown_op_indices);
  if (!status) {
    LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
    return status.Error().Status();
  }

  // Get supported operations of the subgraph
  auto support_flags = std::make_unique<bool[]>(num_ops);
  status = GetSupportedOperations(
      *neuron_adapter_api, model.get(), opt_soc_model,
      compiler_plugin->GetMediatekOptions(),
      compiler_plugin->GetSubgraphIndex(), support_flags.get(), num_ops);

  if (!status) {
    LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
    return status.Error().Status();
  }
  std::vector<bool> selected(num_ops);
  for (int op_idx = 0; op_idx < num_ops; ++op_idx) {
    selected[op_idx] = support_flags[op_idx];
  }
  DropTrivialComponents(ops, selected);
  for (int op_idx = 0; op_idx < num_ops; ++op_idx) {
    if (selected[op_idx]) {
      LITERT_RETURN_IF_ERROR(
          ops[op_idx].ctx()->push_op(selected_ops, ops[op_idx].Get(), 0));
    }
  }
  return kLiteRtStatusOk;
}

namespace {

struct CompilationResult {
  NeuronModelPtr model;
  NeuronCompilationPtr compilation;
};

Expected<std::vector<uint8_t>> CompilePartition(
    const LiteRtCompilerContext* ctx, NeuronAdapterApi& neuron_adapter_api,
    const litert::compiler::Subgraph& partition, const std::string& graph_name,
    std::optional<std::string> soc_model, LrtMediatekOptions* mediatek_opts,
    const int subgraph_index) {
  LITERT_ASSIGN_OR_RETURN(auto model, neuron_adapter_api.CreateModel());
  OperandMap operand_map(neuron_adapter_api, model.get());
  LITERT_RETURN_IF_ERROR(CreateModel(ctx, neuron_adapter_api, partition,
                                     graph_name, model.get(), &operand_map));

  auto compilation = CompileModel(neuron_adapter_api, model.get(), soc_model,
                                  mediatek_opts, subgraph_index);
  if (!compilation) {
    return compilation.Error();
  }

  size_t bytecode_size;
  if (neuron_adapter_api.api().compilation_get_compiled_network_size(
          compilation->get(), &bytecode_size) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to get compiled network size");
  }

  std::vector<uint8_t> bytecode(bytecode_size);
  if (neuron_adapter_api.api().compilation_store_compiled_network(
          compilation->get(), bytecode.data(), bytecode.size()) !=
      NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to get compiled network");
  }

  return bytecode;
}

Expected<CompilationResult> CompilePartitionKeepAlive(
    const LiteRtCompilerContext* ctx, NeuronAdapterApi& neuron_adapter_api,
    const litert::compiler::Subgraph& partition, const std::string& graph_name,
    std::optional<std::string> soc_model, LrtMediatekOptions* mediatek_opts,
    const int subgraph_index) {
  LITERT_ASSIGN_OR_RETURN(auto model, neuron_adapter_api.CreateModel());
  OperandMap operand_map(neuron_adapter_api, model.get());
  LITERT_RETURN_IF_ERROR(CreateModel(ctx, neuron_adapter_api, partition,
                                     graph_name, model.get(), &operand_map));

  auto compilation = CompileModel(neuron_adapter_api, model.get(), soc_model,
                                  mediatek_opts, subgraph_index);
  if (!compilation) {
    return compilation.Error();
  }

  return CompilationResult{std::move(model), std::move(*compilation)};
}

Expected<std::vector<uint8_t>> StoreCompiledNetwork(
    NeuronAdapterApi& neuron_adapter_api, NeuronCompilation* compilation) {
  size_t bytecode_size;
  if (neuron_adapter_api.api().compilation_get_compiled_network_size(
          compilation, &bytecode_size) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to get compiled network size");
  }

  std::vector<uint8_t> bytecode(bytecode_size);
  if (neuron_adapter_api.api().compilation_store_compiled_network(
          compilation, bytecode.data(), bytecode.size()) != NEURON_NO_ERROR) {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "Failed to get compiled network");
  }

  return bytecode;
}

}  // namespace

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  LITERT_CHECK_STATUS_OK(SetNeuronEnvironment(soc_model));

  auto soc_and_api = CreateNeuronAdapterApi(soc_model, compiler_plugin);
  if (!soc_and_api) {
    return soc_and_api.Error().Status();
  }

  LrtMediatekOptions* mtk_options = compiler_plugin->GetMediatekOptions();
  bool disable_dla_dir_removal = false;
  LrtGetMediatekOptionsDisableDlaDirRemoval(mtk_options,
                                            &disable_dla_dir_removal);
  absl::Cleanup dla_directory_cleanup = [disable_dla_dir_removal] {
    if (!disable_dla_dir_removal) {
      const char* dla_directory_name = std::getenv("MTKNN_ADAPTER_DLA_DIR");
      if (dla_directory_name) {
        remove_directory(dla_directory_name);
      }
    }
  };

  litert::compiler::Model model(compiler_plugin->ctx(), partitions);
  const auto num_partitions = model.NumSubgraphs();

  LITERT_LOG(LITERT_INFO,
             "Starting MediaTek Compilation for %d subgraphs, soc_model=%s",
             num_partitions, soc_model);

  auto& [opt_soc_model, api] = soc_and_api.Value();

  // Record Neuron SDK version in bytecode schema for runtime compatibility
  // check.
  const auto& neuron_version = api->RuntimeVersion();
  LITERT_LOG(LITERT_INFO, "Recording Neuron SDK version in bytecode: %u.%u.%u",
             neuron_version.major, neuron_version.minor, neuron_version.patch);

  auto result = std::make_unique<LiteRtCompiledResultT>();
  result->bytebuilder.SetNeuronVersion(
      neuron_version.major, neuron_version.minor, neuron_version.patch);

  bool enable_weight_share = false;
  LrtGetMediatekOptionsEnableWeightShare(mtk_options, &enable_weight_share);
  const bool use_weight_share =
      enable_weight_share && api->SupportsExtractShared();
  if (enable_weight_share && !use_weight_share) {
    LITERT_LOG(LITERT_WARNING,
               "Weight share requested but this NeuronAdapter cannot extract "
               "shared weights; compiling without weight share");
  }

  if (use_weight_share && num_partitions >= 1) {
    LITERT_LOG(LITERT_INFO,
               "Weight share enabled: compiling %d partition(s) with "
               "ExtractShared",
               num_partitions);

    // Phase 1: Compile all partitions, keep compilations alive
    std::vector<CompilationResult> compilations;
    std::vector<std::string> graph_names;
    for (auto i = 0; i < num_partitions; ++i) {
      auto graph_name = absl::StrFormat("Partition_%d", i);
      LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(i));
      compiler_plugin->SetSubgraphIndex(i);
      auto comp_result = CompilePartitionKeepAlive(
          compiler_plugin->ctx(), *api, subgraph, graph_name, opt_soc_model,
          compiler_plugin->GetMediatekOptions(),
          compiler_plugin->GetSubgraphIndex());
      if (!comp_result) {
        LITERT_LOG(LITERT_INFO, "%s", comp_result.Error().Message().c_str());
        return comp_result.Error().Status();
      }
      compilations.push_back(std::move(*comp_result));
      graph_names.push_back(graph_name);
    }

    // Phase 2: Create NeuronExtractShared context (UNION mode)
    NeuronExtractShared* es = nullptr;
    if (api->api().extract_shared_create(
            &es, litert::mediatek::kNeuronExtractSharedModeUnion, nullptr) !=
        NEURON_NO_ERROR) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    // C++17 lambdas cannot capture the structured binding `api` directly.
    absl::Cleanup es_cleanup = [&es, &adapter = *api]() {
      adapter.api().extract_shared_free(es);
    };

    // Add all compilations
    for (auto& comp : compilations) {
      if (api->api().extract_shared_add_compilation(
              es, comp.compilation.get()) != NEURON_NO_ERROR) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
    }

    // Phase 3: Extract shared weights (modifies compilations in-place)
    if (api->api().extract_shared_extract(es) != NEURON_NO_ERROR) {
      LITERT_LOG(LITERT_ERROR, "NeuronExtractShared_extract failed");
      return kLiteRtStatusErrorRuntimeFailure;
    }

    // Phase 4: Get extracted shared buffer
    size_t shared_size = 0;
    if (api->api().extract_shared_get_extracted_size(es, &shared_size) !=
        NEURON_NO_ERROR) {
      return kLiteRtStatusErrorRuntimeFailure;
    }

    if (shared_size == 0) {
      // No shared data extracted, fall back to normal flow
      LITERT_LOG(LITERT_INFO,
                 "ExtractShared produced no shared data, using normal flow");
      for (int i = 0; i < num_partitions; ++i) {
        auto bytecode =
            StoreCompiledNetwork(*api, compilations[i].compilation.get());
        if (!bytecode) {
          return bytecode.Error().Status();
        }
        auto bufferIdx = result->bytebuilder.AddBuffer(
            graph_names[i], (int8_t*)bytecode->data(), bytecode->size());
        result->bytebuilder.AddCompiledNetwork(
            graph_names[i], NeuronSchema::CompiledType_AdapterCache, bufferIdx);
        result->graph_names.emplace_back(graph_names[i]);
      }
    } else {
      // Store the shared buffer
      std::vector<uint8_t> shared_data(shared_size);
      if (api->api().extract_shared_get_extracted_data(
              es, shared_data.data(), shared_size) != NEURON_NO_ERROR) {
        return kLiteRtStatusErrorRuntimeFailure;
      }

      std::string shared_id = "shared_weights";
      auto shared_buffer_idx = result->bytebuilder.AddBuffer(
          shared_id, (int8_t*)shared_data.data(), shared_data.size());

      LITERT_LOG(LITERT_INFO,
                 "ExtractShared: shared buffer size=%zu, index=%d", shared_size,
                 shared_buffer_idx);

      // Phase 5: Store each (now smaller) compiled network with
      // weight_share_index
      for (int i = 0; i < num_partitions; ++i) {
        auto bytecode =
            StoreCompiledNetwork(*api, compilations[i].compilation.get());
        if (!bytecode) {
          return bytecode.Error().Status();
        }
        auto bufferIdx = result->bytebuilder.AddBuffer(
            graph_names[i], (int8_t*)bytecode->data(), bytecode->size());
        result->bytebuilder.AddCompiledNetwork(
            graph_names[i], NeuronSchema::CompiledType_AdapterCache, bufferIdx,
            {shared_buffer_idx});
        result->graph_names.emplace_back(graph_names[i]);
      }
    }
  } else {
    // Original flow (unchanged)
    for (auto i = 0; i < num_partitions; ++i) {
      auto graph_name = absl::StrFormat("Partition_%d", i);
      LITERT_ASSIGN_OR_RETURN(auto subgraph, model.Subgraph(i));
      // TODO(b/424234937): Remove this once the bug is fixed.
      compiler_plugin->SetSubgraphIndex(i);
      auto bytecode =
          CompilePartition(compiler_plugin->ctx(), *api, subgraph, graph_name,
                           opt_soc_model, compiler_plugin->GetMediatekOptions(),
                           compiler_plugin->GetSubgraphIndex());
      if (!bytecode) {
        LITERT_LOG(LITERT_INFO, "%s", bytecode.Error().Message().c_str());
        return bytecode.Error().Status();
      }
      auto bufferIdx = result->bytebuilder.AddBuffer(
          graph_name, (int8_t*)bytecode->data(), bytecode->size());
      result->bytebuilder.AddCompiledNetwork(
          graph_name, NeuronSchema::CompiledType_AdapterCache, bufferIdx);
      result->graph_names.emplace_back(graph_name);
    }
  }

  if (!result->bytebuilder.Finish()) {
    return kLiteRtStatusErrorCompilation;
  }
  *compiled_result = result.release();
  return kLiteRtStatusOk;
}

namespace {

// Opt-out filter for graph transformations, optionally configured via the
// LITERT_MEDIATEK_GRAPH_TRANSFORM environment variable as a comma-separated
// list of tokens, e.g. "no_rope,no_mlp_quant" or "no_transforms".
struct GraphTransformFilter {
  bool rms_norm_quant = true;
  bool attention_mask = true;
  bool entry_embedding = true;
  bool rope = true;
  bool mlp_quant = true;
  bool attention_chunk = true;
  bool floor_div = true;
  bool one_hot_arith = true;

  static GraphTransformFilter FromEnv() {
    GraphTransformFilter f;
    const char* env = std::getenv("LITERT_MEDIATEK_GRAPH_TRANSFORM");
    if (env == nullptr) {
      return f;
    }
    for (absl::string_view token :
         absl::StrSplit(env, ',', absl::SkipWhitespace())) {
      token = absl::StripAsciiWhitespace(token);
      if (token == "no_transforms") {
        f = {false, false, false, false, false, false, false, false};
      } else if (token == "no_rms_norm_quant") {
        f.rms_norm_quant = false;
      } else if (token == "no_attention_mask") {
        f.attention_mask = false;
      } else if (token == "no_entry_embedding") {
        f.entry_embedding = false;
      } else if (token == "no_rope") {
        f.rope = false;
      } else if (token == "no_mlp_quant") {
        f.mlp_quant = false;
      } else if (token == "no_attention_chunk") {
        f.attention_chunk = false;
      } else if (token == "no_floor_div") {
        f.floor_div = false;
      } else if (token == "no_one_hot_arith") {
        f.one_hot_arith = false;
      }
    }
    return f;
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
  const auto filter = GraphTransformFilter::FromEnv();
  auto& list = compiler_plugin->Transformations();
  list.clear();
  if (filter.rms_norm_quant) {
    list.push_back(
        {&RmsNormQuantTransformation, "RmsNormQuantTransformation", 100});
  }
  if (filter.attention_mask) {
    list.push_back(
        {&AttentionMaskTransformation, "AttentionMaskTransformation", 100});
  }
  if (filter.entry_embedding) {
    list.push_back(
        {&EntryEmbeddingTransformation, "EntryEmbeddingTransformation", 100});
    // Only fires on trig chains registered by EntryEmbeddingTransformation.
    list.push_back({&EntryEmbeddingTrigFoldTransformation,
                    "EntryEmbeddingTrigFoldTransformation", 95});
  }
  if (filter.mlp_quant) {
    list.push_back(
        {&MLPInt8QuantTransformation, "MLPInt8QuantTransformation", 100});
  }
  if (filter.attention_chunk) {
    list.push_back(
        {&AttentionChunkTransformation, "AttentionChunkTransformation", 100});
  }
  if (filter.rope) {
    list.push_back({&RopeTransformation, "RopeTransformation", 90});
  }
  if (filter.floor_div) {
    list.push_back({&FloorDivTransformation, "FloorDivTransformation", 90});
  }
  if (filter.one_hot_arith) {
    list.push_back(
        {&OneHotArithTransformation, "OneHotArithTransformation", 90});
  }
  if (filter.entry_embedding || filter.rope || filter.attention_chunk ||
      filter.one_hot_arith) {
    list.push_back(
        {&OrphanCleanupTransformation, "OrphanCleanupTransformation", 80});
  }
  *num_patterns = list.size();
  *transformations = list.data();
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
    LITERT_LOG(LITERT_ERROR,
               "LiteRT API version too new for compiler plugin. Caller version "
               "%d.%d.%d "
               "requires plugin version <= %d.%d.%d.",
               api_version.major, api_version.minor, api_version.patch,
               kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
    return kLiteRtStatusErrorUnsupportedCompilerVersion;
  }

  // Check if the SoC model is supported.
  if (soc_model_name != nullptr) {
    auto soc_model = FindSocModel(soc_model_name);
    if (!soc_model.has_value()) {
      LITERT_LOG(LITERT_ERROR, "Unsupported SoC model: %s", soc_model_name);
      return kLiteRtStatusErrorUnsupportedCompilerVersion;
    }
    LITERT_LOG(LITERT_INFO, "SoC model %s is supported", soc_model_name);
  } else {
    LITERT_LOG(LITERT_INFO, "SoC model name is not specified");
  }

  return kLiteRtStatusOk;
}

namespace {

static const LiteRtCompilerPluginInterface_V1 MediatekCompilerPluginInterface =
    {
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
      *out_interface = &MediatekCompilerPluginInterface;
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
