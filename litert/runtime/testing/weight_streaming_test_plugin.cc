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

// A compiler plugin for the weight streaming tests of the compiled model. It
// takes every MUL op, "compiles" it to a few bytes, and tells the test what it
// was given along the way (weight_streaming_test_observer.h).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/runtime/testing/weight_streaming_test_observer.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"

struct LiteRtCompilerPluginT {
  const LiteRtCompilerContext* compiler_context = nullptr;
  // The test's observer, null if the options have none.
  const LiteRtWeightStreamingTestObserver* observer = nullptr;
};

struct LiteRtCompiledResultT {
  std::string byte_code;
  std::vector<std::string> call_infos;
};

namespace {

constexpr char kManufacturer[] = "WeightStreamingTest";
constexpr char kSocModel[] = "WeightStreamingTestSoc";
constexpr char kSdkVersion[] = "1.0.0-weight-streaming-test";

LiteRtStatus GetVersion(LiteRtApiVersion* api_version) {
  if (api_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  api_version->major = LITERT_API_VERSION_MAJOR;
  api_version->minor = LITERT_API_VERSION_MINOR;
  api_version->patch = LITERT_API_VERSION_PATCH;
  return kLiteRtStatusOk;
}

const char* GetSocManufacturer() { return kManufacturer; }

LiteRtStatus CreatePlugin(const LiteRtCompilerContext* compiler_context,
                          LiteRtCompilerPlugin* compiler_plugin,
                          LiteRtEnvironmentOptions env, LiteRtOptions options) {
  auto* plugin = new LiteRtCompilerPluginT();
  plugin->compiler_context = compiler_context;
  LiteRtOpaqueOptions opaque_options = nullptr;
  void* payload = nullptr;
  if (options != nullptr &&
      compiler_context->get_opaque_options(options, &opaque_options) ==
          kLiteRtStatusOk &&
      opaque_options != nullptr &&
      compiler_context->find_opaque_options_data(
          opaque_options, LITERT_WEIGHT_STREAMING_TEST_OBSERVER_ID, &payload) ==
          kLiteRtStatusOk) {
    plugin->observer =
        static_cast<const LiteRtWeightStreamingTestObserver*>(payload);
  }
  if (plugin->observer != nullptr &&
      plugin->observer->on_plugin_create != nullptr) {
    plugin->observer->on_plugin_create(plugin->observer->user_data, options);
  }
  *compiler_plugin = plugin;
  return kLiteRtStatusOk;
}

void DestroyPlugin(LiteRtCompilerPlugin compiler_plugin) {
  delete compiler_plugin;
}

LiteRtStatus GetSupportedHardware(LiteRtCompilerPlugin compiler_plugin,
                                  LiteRtHwAccelerators* supported_hardware) {
  if (compiler_plugin == nullptr || supported_hardware == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *supported_hardware = kLiteRtHwAcceleratorNpu;
  return kLiteRtStatusOk;
}

LiteRtStatus GetNumSocModels(LiteRtCompilerPlugin compiler_plugin,
                             LiteRtParamIndex* num_supported_soc_models) {
  if (compiler_plugin == nullptr || num_supported_soc_models == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_supported_soc_models = 1;
  return kLiteRtStatusOk;
}

LiteRtStatus GetSocModel(LiteRtCompilerPlugin compiler_plugin,
                         LiteRtParamIndex soc_model_idx,
                         const char** soc_model_name) {
  if (compiler_plugin == nullptr || soc_model_name == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (soc_model_idx != 0) {
    return kLiteRtStatusErrorUnsupported;
  }
  *soc_model_name = kSocModel;
  return kLiteRtStatusOk;
}

LiteRtStatus GetSdkVersion(LiteRtCompilerPlugin compiler_plugin,
                           const char** sdk_version) {
  if (compiler_plugin == nullptr || sdk_version == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *sdk_version = kSdkVersion;
  return kLiteRtStatusOk;
}

LiteRtStatus CheckCompilerCompatibility(LiteRtApiVersion api_version,
                                        LiteRtCompilerPlugin compiler_plugin,
                                        LiteRtEnvironmentOptions env,
                                        LiteRtOptions options,
                                        const char* soc_model_name) {
  return kLiteRtStatusOk;
}

// Every MUL op goes to partition 0.
LiteRtStatus Partition(LiteRtCompilerPlugin compiler_plugin,
                       const char* soc_model, LiteRtSubgraph c_subgraph,
                       LiteRtOpList selected_ops) {
  if (compiler_plugin == nullptr || c_subgraph == nullptr ||
      selected_ops == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const LiteRtCompilerContext* ctx = compiler_plugin->compiler_context;
  litert::compiler::Subgraph subgraph(ctx, c_subgraph);
  for (const auto& op : subgraph.Ops()) {
    if (op.Code() == kLiteRtOpCodeTflMul) {
      LITERT_RETURN_IF_ERROR(ctx->push_op(selected_ops, op.Get(), 0));
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus PartitionV2(LiteRtCompilerPlugin compiler_plugin,
                         const char* soc_model, LiteRtModel c_model,
                         LiteRtParamIndex subgraph_index,
                         LiteRtOpList selected_ops) {
  if (compiler_plugin == nullptr || c_model == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LiteRtSubgraph c_subgraph = nullptr;
  LITERT_RETURN_IF_ERROR(compiler_plugin->compiler_context->get_model_subgraph(
      c_model, subgraph_index, &c_subgraph));
  return Partition(compiler_plugin, soc_model, c_subgraph, selected_ops);
}

// The byte code says nothing of the weights: what the test wants to know is
// what weights the plugin could have read.
LiteRtStatus CompileV2(LiteRtCompilerPlugin compiler_plugin,
                       const char* soc_model, LiteRtModel partitions,
                       LiteRtParamIndex num_entry_subgraphs,
                       LiteRtCompiledResult* compiled_result) {
  if (compiler_plugin == nullptr || partitions == nullptr ||
      compiled_result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const LiteRtCompilerContext* ctx = compiler_plugin->compiler_context;
  const LiteRtWeightStreamingTestObserver* observer = compiler_plugin->observer;
  litert::compiler::Model model(ctx, partitions);
  auto* result = new LiteRtCompiledResultT();
  result->byte_code = "weight_streaming_test_byte_code";
  for (LiteRtParamIndex i = 0; i < num_entry_subgraphs; ++i) {
    auto subgraph = model.Subgraph(i);
    if (!subgraph) {
      delete result;
      return subgraph.Error().Status();
    }
    // The constants of the partition: what no op of it defines and what is
    // not an input of it. A constant whose weights are streamed has no bytes
    // here (Tensor::IsConstant() is false for it).
    const auto partition_inputs = subgraph->Inputs();
    for (const auto& op : subgraph->Ops()) {
      for (const auto& input : op.Inputs()) {
        if (input.DefiningOp().has_value()) {
          continue;
        }
        bool is_partition_input = false;
        for (const auto& partition_input : partition_inputs) {
          is_partition_input |= partition_input.Get() == input.Get();
        }
        if (is_partition_input) {
          continue;
        }
        auto weights = input.Weights();
        if (observer != nullptr && observer->on_compile_constant != nullptr) {
          observer->on_compile_constant(observer->user_data, weights.BufferId(),
                                        weights.Bytes().size());
        }
      }
    }
    result->call_infos.push_back("partition_" + std::to_string(i));
  }
  if (observer != nullptr && observer->on_compile != nullptr) {
    observer->on_compile(observer->user_data,
                         static_cast<int>(num_entry_subgraphs));
  }
  *compiled_result = result;
  return kLiteRtStatusOk;
}

LiteRtStatus Compile(LiteRtCompilerPlugin compiler_plugin,
                     const char* soc_model, LiteRtModel partitions,
                     LiteRtCompiledResult* compiled_result) {
  if (compiler_plugin == nullptr || partitions == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  litert::compiler::Model model(compiler_plugin->compiler_context, partitions);
  return CompileV2(compiler_plugin, soc_model, partitions, model.NumSubgraphs(),
                   compiled_result);
}

void DestroyCompiledResult(LiteRtCompiledResult compiled_result) {
  delete compiled_result;
}

LiteRtStatus GetByteCode(LiteRtCompiledResult compiled_result,
                         LiteRtParamIndex byte_code_idx, const void** byte_code,
                         size_t* byte_code_size) {
  if (compiled_result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *byte_code = compiled_result->byte_code.data();
  *byte_code_size = compiled_result->byte_code.size();
  return kLiteRtStatusOk;
}

LiteRtStatus GetNumByteCodeModules(LiteRtCompiledResult compiled_result,
                                   LiteRtParamIndex* num_byte_code) {
  *num_byte_code = 1;
  return kLiteRtStatusOk;
}

LiteRtStatus GetCallInfo(LiteRtCompiledResult compiled_result,
                         LiteRtParamIndex call_idx, const void** call_info,
                         size_t* call_info_size,
                         LiteRtParamIndex* byte_code_idx) {
  if (compiled_result == nullptr ||
      call_idx >= compiled_result->call_infos.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  *call_info = compiled_result->call_infos[call_idx].data();
  *call_info_size = compiled_result->call_infos[call_idx].size();
  *byte_code_idx = 0;
  return kLiteRtStatusOk;
}

LiteRtStatus GetNumCalls(LiteRtCompiledResult compiled_result,
                         LiteRtParamIndex* num_calls) {
  if (compiled_result == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_calls = compiled_result->call_infos.size();
  return kLiteRtStatusOk;
}

LiteRtStatus RegisterAllTransformations(LiteRtCompilerPlugin compiler_plugin,
                                        LiteRtTransformation** transformations,
                                        LiteRtParamIndex* num_patterns) {
  *num_patterns = 0;
  *transformations = nullptr;
  return kLiteRtStatusOk;
}

// The plugin has no executable to hand over: it only writes byte code.
LiteRtStatus GetCompiledResultHandle(LiteRtCompiledResult compiled_result,
                                     LiteRtParamIndex call_idx,
                                     LiteRtJitExecutable* handle) {
  if (compiled_result == nullptr || handle == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *handle = nullptr;
  return kLiteRtStatusOk;
}

const LiteRtCompilerPluginInterface_V1 kInterface = {
    .abi_header = {
        .struct_size = sizeof(LiteRtCompilerPluginInterface_V1),
        .major_version = 1,
        .minor_version = LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
        .reserved = 0,
    },
    .get_compiler_plugin_version = GetVersion,
    .get_compiler_plugin_soc_manufacturer = GetSocManufacturer,
    .create_compiler_plugin = CreatePlugin,
    .destroy_compiler_plugin = DestroyPlugin,
    .get_compiler_plugin_supported_hardware = GetSupportedHardware,
    .get_num_compiler_plugin_supported_models = GetNumSocModels,
    .get_compiler_plugin_supported_soc_model = GetSocModel,
    .compiler_plugin_partition = Partition,
    .compiler_plugin_compile = Compile,
    .destroy_compiled_result = DestroyCompiledResult,
    .get_compiled_result_byte_code = GetByteCode,
    .get_compiled_result_num_byte_code = GetNumByteCodeModules,
    .get_compiled_result_call_info = GetCallInfo,
    .get_num_compiled_result_calls = GetNumCalls,
    .register_all_transformations = RegisterAllTransformations,
    .get_compiler_plugin_sdk_version = GetSdkVersion,
    .get_compiled_result_handle = GetCompiledResultHandle,
    .check_compiler_compatibility = CheckCompilerCompatibility,
    .compiler_plugin_partition_v2 = PartitionV2,
    .compiler_plugin_compile_v2 = CompileV2,
};

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtCompilerPluginQueryInterface(
    LiteRtCompilerPluginInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1 &&
      interface_id == kLiteRtCompilerPluginInterfaceBasic) {
    *out_interface = &kInterface;
    return kLiteRtStatusOk;
  }
  return kLiteRtStatusErrorUnsupported;
}
