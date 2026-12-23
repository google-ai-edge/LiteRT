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

// libLiteRtCompilerPlugin_AMD.so: partitions a LiteRT model and compiles each
// partition into a MIGraphX program (the AMD counterpart of the TensorRT engine
// built by vendors/nvidia).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
// litert_macros.h has two unused parameters, which -Wextra reports in the
// standalone build.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#pragma GCC diagnostic pop
#include "litert/vendors/amd/amd_bytecode.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/compiler/amd_lowering.h"
#include "litert/vendors/amd/migraphx_api.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"

struct LiteRtCompilerPluginT {
  const LiteRtCompilerContext* ctx = nullptr;
  bool jit = false;         // `jit = true` in the "amd_options" TOML payload
  std::string sdk_version;  // see BuildCompilerSdkVersion()
};

struct LiteRtCompiledResultT {
  const amd::mgx::Api* api = nullptr;
  std::string
      module_bytes;  // every partition's program plus the shared weights
  amd::DecodedModule module;  // views into module_bytes; JIT programs read
                              // their weights from it
  std::vector<std::string> entry_points;
  std::vector<std::unique_ptr<amd::JitProgram>> jit;  // empty for AOT

  ~LiteRtCompiledResultT() {
    for (auto& j : jit) {
      if (j && j->program) api->program_destroy(j->program);
    }
  }
};

namespace {

using amd::mgx::kSuccess;
using amd::mgx::Owned;

constexpr const char* kSocModels[] = {amd::kSocModelGpu, amd::kSocModelRef};

template <class F>
LiteRtStatus Guard(F&& f) {
  try {
    return f();
  } catch (...) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

// Minimal `key = true` scan; the payload is a TOML string (see
// BUILD_YOUR_OWN_BACKEND.md, sec. 6).
bool TomlBool(std::string_view toml, std::string_view key) {
  while (!toml.empty()) {
    const size_t eol = toml.find('\n');
    std::string_view line = toml.substr(0, eol);
    toml = eol == std::string_view::npos ? std::string_view()
                                         : toml.substr(eol + 1);
    auto trim = [](std::string_view s) {
      while (!s.empty() &&
             (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) {
        s.remove_prefix(1);
      }
      while (!s.empty() &&
             (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) {
        s.remove_suffix(1);
      }
      return s;
    };
    const size_t eq = line.find('=');
    if (eq == std::string_view::npos) continue;
    if (trim(line.substr(0, eq)) == key && trim(line.substr(eq + 1)) == "true")
      return true;
  }
  return false;
}

bool ReadJitOption(const LiteRtCompilerContext* ctx, LiteRtOptions options) {
  if (!options || !LITERT_ABI_HAS_API(ctx, 1, get_opaque_options) ||
      !LITERT_ABI_HAS_API(ctx, 1, find_opaque_options_data)) {
    return false;
  }
  LiteRtOpaqueOptions head = nullptr;
  void* payload = nullptr;
  if (ctx->get_opaque_options(options, &head) != kLiteRtStatusOk || !head ||
      ctx->find_opaque_options_data(head, amd::kOptionsPayloadId, &payload) !=
          kLiteRtStatusOk ||
      !payload) {
    return false;
  }
  return TomlBool(static_cast<const char*>(payload), "jit");
}

// MIGraphX's C API, or why it cannot be used.
litert::Expected<const amd::mgx::Api*> GetMigraphxApi() {
  const amd::mgx::Api* api = amd::mgx::GetApi();
  if (!api) {
    AMD_LOG("MIGraphX unavailable: %s", amd::mgx::ApiError().c_str());
    return litert::Unexpected(kLiteRtStatusErrorRuntimeFailure);
  }
  return api;
}

// The MIGraphX target of a SoC model; an empty name selects the default.
litert::Expected<const char*> GetMigraphxTarget(const char* soc_model) {
  const char* target = soc_model && *soc_model ? amd::MigraphxTarget(soc_model)
                                               : amd::DefaultMigraphxTarget();
  if (!target) return litert::Unexpected(kLiteRtStatusErrorUnsupported);
  return target;
}

// LiteRT puts this string in the key of its compilation cache, so it names
// everything that changes the compiled result: the MIGraphX release (the one
// the program is compiled and serialized by), the bytecode layout, how the
// plugin compiles (AOT or JIT) and the target used when the host names none.
std::string BuildCompilerSdkVersion(bool jit) {
  std::string version = amd::mgx::LibraryVersion();
  if (version.empty()) version = "unavailable";
  return "MIGraphX " + version + " bytecode=" + amd::kBytecodeFormat +
         " mode=" + (jit ? "jit" : "aot") +
         " default-target=" + amd::DefaultMigraphxTarget();
}

LiteRtStatus LiteRtGetCompilerPluginVersion(LiteRtApiVersion* api_version) {
  if (!api_version) return kLiteRtStatusErrorInvalidArgument;
  api_version->major = LITERT_API_VERSION_MAJOR;
  api_version->minor = LITERT_API_VERSION_MINOR;
  api_version->patch = LITERT_API_VERSION_PATCH;
  return kLiteRtStatusOk;
}

const char* LiteRtGetCompilerPluginSocManufacturer() { return amd::kVendorId; }

LiteRtStatus LiteRtGetCompilerPluginSDKVersion(
    LiteRtCompilerPlugin compiler_plugin, const char** sdk_version) {
  if (!compiler_plugin || !sdk_version)
    return kLiteRtStatusErrorInvalidArgument;
  *sdk_version = compiler_plugin->sdk_version.c_str();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateCompilerPlugin(
    const LiteRtCompilerContext* compiler_context,
    LiteRtCompilerPlugin* compiler_plugin, LiteRtEnvironmentOptions env,
    LiteRtOptions options) {
  if (!compiler_context || !compiler_plugin)
    return kLiteRtStatusErrorInvalidArgument;
  // Take the host's minimum log severity; a host without the option keeps the
  // default.
  LiteRtPropagateMinLoggerSeverityWithCompilerContext(compiler_context, env);
  auto* plugin = new (std::nothrow) LiteRtCompilerPluginT();
  if (!plugin) return kLiteRtStatusErrorMemoryAllocationFailure;
  plugin->ctx = compiler_context;
  plugin->jit = ReadJitOption(compiler_context, options);
  plugin->sdk_version = BuildCompilerSdkVersion(plugin->jit);
  *compiler_plugin = plugin;
  return kLiteRtStatusOk;
}

void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin compiler_plugin) {
  delete compiler_plugin;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtHwAccelerators* supported_hardware) {
  if (!compiler_plugin || !supported_hardware)
    return kLiteRtStatusErrorInvalidArgument;
  // Same as vendors/nvidia: a GPU engine surfaced through the generic NPU
  // accelerator path.
  *supported_hardware = static_cast<LiteRtHwAccelerators>(
      kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorNpu);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(
    LiteRtCompilerPlugin compiler_plugin,
    LiteRtParamIndex* num_supported_soc_models) {
  if (!compiler_plugin || !num_supported_soc_models)
    return kLiteRtStatusErrorInvalidArgument;
  *num_supported_soc_models = sizeof(kSocModels) / sizeof(kSocModels[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(
    LiteRtCompilerPlugin compiler_plugin, LiteRtParamIndex soc_model_idx,
    const char** soc_model_name) {
  if (!compiler_plugin || !soc_model_name)
    return kLiteRtStatusErrorInvalidArgument;
  if (soc_model_idx >= sizeof(kSocModels) / sizeof(kSocModels[0]))
    return kLiteRtStatusErrorIndexOOB;
  *soc_model_name = kSocModels[soc_model_idx];
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(
    [[maybe_unused]] LiteRtApiVersion api_version,
    [[maybe_unused]] LiteRtCompilerPlugin compiler_plugin,
    [[maybe_unused]] LiteRtEnvironmentOptions env,
    [[maybe_unused]] LiteRtOptions options, const char* soc_model_name) {
  if (soc_model_name && *soc_model_name &&
      !amd::MigraphxTarget(soc_model_name)) {
    return kLiteRtStatusErrorUnsupported;
  }
  LITERT_RETURN_IF_ERROR(GetMigraphxApi());
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompilerPluginPartition(
    LiteRtCompilerPlugin compiler_plugin,
    [[maybe_unused]] const char* soc_model, LiteRtSubgraph subgraph,
    LiteRtOpList selected_ops) {
  if (!compiler_plugin || !subgraph || !selected_ops)
    return kLiteRtStatusErrorInvalidArgument;
  const LiteRtCompilerContext* ctx = compiler_plugin->ctx;
  LiteRtParamIndex num_ops = 0;
  LITERT_RETURN_IF_ERROR(ctx->get_num_subgraph_ops(subgraph, &num_ops));
  for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
    LiteRtOp op = nullptr;
    LITERT_RETURN_IF_ERROR(ctx->get_subgraph_op(subgraph, i, &op));
    if (amd::IsOpSupported(ctx, op)) {
      LITERT_RETURN_IF_ERROR(
          ctx->push_op(selected_ops, op, /*partition_index=*/0));
    } else if (const char* log = amd::GetEnv("LITERT_AMD_LOG_UNSUPPORTED_OPS");
               log && *log == '1') {
      LiteRtOpCode code = kLiteRtOpCodeTflCustom;
      ctx->get_op_code(op, &code);
      const char* name = "";
      if (code == kLiteRtOpCodeShloComposite &&
          LITERT_ABI_HAS_API(ctx, 1, get_shlo_composite_op_name)) {
        if (ctx->get_shlo_composite_op_name(op, &name) != kLiteRtStatusOk ||
            !name)
          name = "";
      }
      LITERT_LOG(LITERT_INFO,
                 "AMD MIGraphX leaves op %d on the CPU: code %d %s",
                 static_cast<int>(i), static_cast<int>(code), name);
    }
  }
  return kLiteRtStatusOk;
}

// Collects the shared weights of all partitions into one module.
class ModuleSink final : public amd::WeightSink {
 public:
  explicit ModuleSink(amd::ModuleBuilder* module) : module_(module) {}
  bool Add(const void* data, size_t size, uint32_t* index) override {
    *index = module_->AddWeight(data, size);
    return true;
  }

  const std::string& Keep(std::string bytes) override {
    return kept_.emplace_back(std::move(bytes));
  }

 private:
  amd::ModuleBuilder* module_;
  std::deque<std::string> kept_;  // stable addresses
};

// The programs read and write device buffers that Dispatch owns (offload_copy
// off), so the weights can stay resident and be shared.
bool CompileProgram(const amd::mgx::Api& api, amd::mgx::Handle program,
                    const char* target) {
  // Experimental: LITERT_AMD_FP16=1 runs all float ops in FP16
  // (migraphx_quantize_fp16); LITERT_AMD_FP16=dot,convolution quantizes only
  // the listed MIGraphX ops (migraphx_quantize_fp16_with_op_names), keeping
  // sensitive ops like RMSNorm/softmax/GDN in FP32.
  if (const char* fp16 = amd::GetEnv("LITERT_AMD_FP16"); fp16 && fp16[0]) {
    if (std::string_view(fp16) == "1") {
      if (!api.quantize_fp16) {
        AMD_LOG(
            "LITERT_AMD_FP16=1 but libmigraphx lacks migraphx_quantize_fp16");
        return false;
      }
      if (api.quantize_fp16(program) != kSuccess) {
        AMD_LOG("migraphx_quantize_fp16 failed");
        return false;
      }
    } else if (std::string_view(fp16) != "0") {
      if (!api.quantize_op_names_create || !api.quantize_op_names_destroy ||
          !api.quantize_op_names_add || !api.quantize_fp16_with_op_names) {
        AMD_LOG(
            "LITERT_AMD_FP16=%s but libmigraphx lacks "
            "migraphx_quantize_fp16_with_op_names",
            fp16);
        return false;
      }
      Owned op_names(api.quantize_op_names_destroy);
      if (api.quantize_op_names_create(op_names.out()) != kSuccess) {
        AMD_LOG("migraphx_quantize_op_names_create failed");
        return false;
      }
      std::string_view rest(fp16);
      while (!rest.empty()) {
        size_t comma = rest.find(',');
        std::string op(rest.substr(0, comma));
        if (!op.empty() &&
            api.quantize_op_names_add(op_names.get(), op.c_str()) != kSuccess) {
          AMD_LOG("migraphx_quantize_op_names_add(%s) failed", op.c_str());
          return false;
        }
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
      }
      if (api.quantize_fp16_with_op_names(program, op_names.get()) !=
          kSuccess) {
        AMD_LOG("migraphx_quantize_fp16_with_op_names(%s) failed", fp16);
        return false;
      }
    }
  }
  Owned mgx_target(api.target_destroy);
  Owned options(api.compile_options_destroy);
  if (api.target_create(mgx_target.out(), target) != kSuccess ||
      api.compile_options_create(options.out()) != kSuccess ||
      api.compile_options_set_offload_copy(options.get(), false) != kSuccess) {
    return false;
  }
  return api.program_compile(program, mgx_target.get(), options.get()) ==
         kSuccess;
}

LiteRtStatus LiteRtCompilerPluginCompile(
    LiteRtCompilerPlugin compiler_plugin, const char* soc_model,
    LiteRtModel partitions, LiteRtCompiledResult* compiled_result) {
  if (!compiler_plugin || !partitions || !compiled_result)
    return kLiteRtStatusErrorInvalidArgument;
  LITERT_ASSIGN_OR_RETURN(const char* target, GetMigraphxTarget(soc_model));
  LITERT_ASSIGN_OR_RETURN(const amd::mgx::Api* api, GetMigraphxApi());
  const LiteRtCompilerContext* ctx = compiler_plugin->ctx;

  return Guard([&]() -> LiteRtStatus {
    LiteRtParamIndex num_subgraphs = 0;
    LITERT_RETURN_IF_ERROR(
        ctx->get_num_model_subgraphs(partitions, &num_subgraphs));
    auto result = std::make_unique<LiteRtCompiledResultT>();
    result->api = api;
    amd::SetLoweringTargetGpu(target != nullptr &&
                              std::strcmp(target, "gpu") == 0);
    amd::ModuleBuilder module;
    ModuleSink sink(&module);
    for (LiteRtParamIndex i = 0; i < num_subgraphs; ++i) {
      LiteRtSubgraph subgraph = nullptr;
      LITERT_RETURN_IF_ERROR(ctx->get_model_subgraph(partitions, i, &subgraph));
      amd::LoweredProgram lowered;
      if (!amd::LowerSubgraph(ctx, *api, subgraph, &lowered, &sink)) {
        AMD_LOG("failed to lower partition %zu", static_cast<size_t>(i));
        return kLiteRtStatusErrorCompilation;
      }
      if (!CompileProgram(*api, lowered.program.get(), target)) {
        AMD_LOG("migraphx_program_compile failed for target '%s'", target);
        return kLiteRtStatusErrorCompilation;
      }
      std::string blob;
      if (!amd::mgx::SaveProgram(*api, lowered.program.get(), &blob)) {
        return kLiteRtStatusErrorSerialization;
      }
      std::string name = "partition_" + std::to_string(i);
      module.AddProgram(name, target, lowered.num_inputs, lowered.num_outputs,
                        lowered.weights, std::move(blob));
      result->entry_points.push_back(std::move(name));
      if (compiler_plugin->jit) {
        auto jit = std::make_unique<amd::JitProgram>();
        jit->num_inputs = lowered.num_inputs;
        jit->num_outputs = lowered.num_outputs;
        jit->target = target;
        jit->weights = lowered.weights;
        jit->program =
            lowered.program.Release();  // freed by LiteRtCompiledResultT
        result->jit.push_back(std::move(jit));
      }
    }
    result->module_bytes = module.Build();
    if (!amd::DecodeModule(result->module_bytes.data(),
                           result->module_bytes.size(), &result->module)) {
      return kLiteRtStatusErrorSerialization;
    }
    for (auto& j : result->jit) j->module = &result->module;
    *compiled_result = result.release();
    return kLiteRtStatusOk;
  });
}

void LiteRtDestroyCompiledResult(LiteRtCompiledResult compiled_result) {
  delete compiled_result;
}

LiteRtStatus LiteRtCompiledResultNumByteCodeModules(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_byte_code) {
  if (!compiled_result || !num_byte_code)
    return kLiteRtStatusErrorInvalidArgument;
  *num_byte_code =
      compiled_result->jit.empty()
          ? 1
          : compiled_result->entry_points.size();  // JIT handles are per call
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultByteCode(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex byte_code_idx,
    const void** byte_code, size_t* byte_code_size) {
  if (!compiled_result || !byte_code || !byte_code_size)
    return kLiteRtStatusErrorInvalidArgument;
  if (byte_code_idx >=
      (compiled_result->jit.empty() ? 1 : compiled_result->entry_points.size()))
    return kLiteRtStatusErrorIndexOOB;
  *byte_code = compiled_result->module_bytes.data();
  *byte_code_size = compiled_result->module_bytes.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumCompiledResultCalls(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex* num_calls) {
  if (!compiled_result || !num_calls) return kLiteRtStatusErrorInvalidArgument;
  *num_calls = compiled_result->entry_points.size();
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultCallInfo(
    LiteRtCompiledResult compiled_result, LiteRtParamIndex call_idx,
    const void** call_info, size_t* call_info_size,
    LiteRtParamIndex* byte_code_idx) {
  if (!compiled_result || !call_info || !call_info_size || !byte_code_idx) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (call_idx >= compiled_result->entry_points.size())
    return kLiteRtStatusErrorIndexOOB;
  *call_info = compiled_result->entry_points[call_idx].data();
  *call_info_size = compiled_result->entry_points[call_idx].size();
  *byte_code_idx = compiled_result->jit.empty()
                       ? 0
                       : call_idx;  // AOT calls share one module
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledResultHandle(LiteRtCompiledResult compiled_result,
                                           LiteRtParamIndex byte_code_idx,
                                           LiteRtJitExecutable* handle) {
  if (!compiled_result || !handle) return kLiteRtStatusErrorInvalidArgument;
  if (compiled_result->jit.empty()) {
    *handle = nullptr;  // AOT: Dispatch loads the serialized bytecode
    return kLiteRtStatusOk;
  }
  if (byte_code_idx >= compiled_result->jit.size())
    return kLiteRtStatusErrorIndexOOB;
  *handle = reinterpret_cast<LiteRtJitExecutable>(
      compiled_result->jit[byte_code_idx].get());
  return kLiteRtStatusOk;
}

const LiteRtCompilerPluginInterface_V1 kAmdCompilerPluginInterfaceV1 = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtCompilerPluginInterface_V1),
            .major_version = LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
            .minor_version = LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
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
    .register_all_transformations = nullptr,
    .get_compiler_plugin_sdk_version = LiteRtGetCompilerPluginSDKVersion,
    .get_compiled_result_handle = LiteRtGetCompiledResultHandle,
    .check_compiler_compatibility =
        LiteRtCompilerPluginCheckCompilerCompatibility,
};

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtCompilerPluginQueryInterface(
    LiteRtCompilerPluginInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (!out_interface) return kLiteRtStatusErrorInvalidArgument;
  if (litert_runtime_version.major >= 1 &&
      interface_id == kLiteRtCompilerPluginInterfaceBasic) {
    *out_interface = &kAmdCompilerPluginInterfaceV1;
    return kLiteRtStatusOk;
  }
  return kLiteRtStatusErrorUnsupported;
}
