// libLiteRtCompilerPlugin_AMD.so: partitions a LiteRT model and compiles each
// partition into a MIGraphX program (the AMD counterpart of the TensorRT engine
// built by vendors/nvidia).

#include <cstddef>
#include <cstdint>
#include <cstring>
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
#include "litert/vendors/amd/amd_bytecode.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/compiler/amd_lowering.h"
#include "litert/vendors/amd/migraphx_api.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"

struct LiteRtCompilerPluginT {
  const LiteRtCompilerContext* ctx = nullptr;
  bool jit = false;  // `jit = true` in the "amd_options" TOML payload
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
constexpr char kSdkVersion[] = "migraphx-c";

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

LiteRtStatus AmdGetPluginVersion(LiteRtApiVersion* version) {
  if (!version) return kLiteRtStatusErrorInvalidArgument;
  *version = {1, 0, 0};
  return kLiteRtStatusOk;
}

const char* AmdGetSocManufacturer() { return amd::kVendorId; }

LiteRtStatus AmdGetSdkVersion(LiteRtCompilerPlugin plugin,
                              const char** sdk_version) {
  if (!plugin || !sdk_version) return kLiteRtStatusErrorInvalidArgument;
  *sdk_version = kSdkVersion;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdCreatePlugin(const LiteRtCompilerContext* ctx,
                             LiteRtCompilerPlugin* out,
                             LiteRtEnvironmentOptions env,
                             LiteRtOptions options) {
  if (!ctx || !out) return kLiteRtStatusErrorInvalidArgument;
  // Take the host's minimum log severity; a host without the option keeps the
  // default.
  LiteRtPropagateMinLoggerSeverityWithCompilerContext(ctx, env);
  auto* plugin = new (std::nothrow) LiteRtCompilerPluginT();
  if (!plugin) return kLiteRtStatusErrorMemoryAllocationFailure;
  plugin->ctx = ctx;
  plugin->jit = ReadJitOption(ctx, options);
  *out = plugin;
  return kLiteRtStatusOk;
}

void AmdDestroyPlugin(LiteRtCompilerPlugin plugin) { delete plugin; }

LiteRtStatus AmdGetSupportedHardware(LiteRtCompilerPlugin plugin,
                                     LiteRtHwAccelerators* hw) {
  if (!plugin || !hw) return kLiteRtStatusErrorInvalidArgument;
  // Same as vendors/nvidia: a GPU engine surfaced through the generic NPU
  // accelerator path.
  *hw = static_cast<LiteRtHwAccelerators>(kLiteRtHwAcceleratorGpu |
                                          kLiteRtHwAcceleratorNpu);
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetNumSocModels(LiteRtCompilerPlugin plugin,
                                LiteRtParamIndex* num) {
  if (!plugin || !num) return kLiteRtStatusErrorInvalidArgument;
  *num = sizeof(kSocModels) / sizeof(kSocModels[0]);
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetSocModel(LiteRtCompilerPlugin plugin, LiteRtParamIndex idx,
                            const char** name) {
  if (!plugin || !name) return kLiteRtStatusErrorInvalidArgument;
  if (idx >= sizeof(kSocModels) / sizeof(kSocModels[0]))
    return kLiteRtStatusErrorIndexOOB;
  *name = kSocModels[idx];
  return kLiteRtStatusOk;
}

LiteRtStatus AmdCheckCompilerCompatibility(LiteRtApiVersion,
                                           LiteRtCompilerPlugin,
                                           LiteRtEnvironmentOptions,
                                           LiteRtOptions,
                                           const char* soc_model_name) {
  if (soc_model_name && *soc_model_name &&
      !amd::MigraphxTarget(soc_model_name)) {
    return kLiteRtStatusErrorUnsupported;
  }
  return amd::mgx::GetApi() ? kLiteRtStatusOk
                            : kLiteRtStatusErrorRuntimeFailure;
}

LiteRtStatus AmdPartition(LiteRtCompilerPlugin plugin, const char*,
                          LiteRtSubgraph subgraph, LiteRtOpList selected_ops) {
  if (!plugin || !subgraph || !selected_ops)
    return kLiteRtStatusErrorInvalidArgument;
  const LiteRtCompilerContext* ctx = plugin->ctx;
  LiteRtParamIndex num_ops = 0;
  if (ctx->get_num_subgraph_ops(subgraph, &num_ops) != kLiteRtStatusOk) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
    LiteRtOp op = nullptr;
    if (ctx->get_subgraph_op(subgraph, i, &op) != kLiteRtStatusOk) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    if (amd::IsOpSupported(ctx, op)) {
      if (ctx->push_op(selected_ops, op, /*partition_index=*/0) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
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

 private:
  amd::ModuleBuilder* module_;
};

// The programs read and write device buffers that Dispatch owns (offload_copy
// off), so the weights can stay resident and be shared.
bool CompileProgram(const amd::mgx::Api& api, amd::mgx::Handle program,
                    const char* target) {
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

LiteRtStatus AmdCompile(LiteRtCompilerPlugin plugin, const char* soc_model,
                        LiteRtModel partitions,
                        LiteRtCompiledResult* compiled_result) {
  if (!plugin || !partitions || !compiled_result)
    return kLiteRtStatusErrorInvalidArgument;
  const char* target = soc_model && *soc_model ? amd::MigraphxTarget(soc_model)
                                               : amd::DefaultMigraphxTarget();
  if (!target) return kLiteRtStatusErrorUnsupported;
  const amd::mgx::Api* api = amd::mgx::GetApi();
  if (!api) {
    AMD_LOG("MIGraphX unavailable: %s", amd::mgx::ApiError().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  const LiteRtCompilerContext* ctx = plugin->ctx;

  return Guard([&]() -> LiteRtStatus {
    LiteRtParamIndex num_subgraphs = 0;
    if (ctx->get_num_model_subgraphs(partitions, &num_subgraphs) !=
        kLiteRtStatusOk) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    auto result = std::make_unique<LiteRtCompiledResultT>();
    result->api = api;
    amd::ModuleBuilder module;
    ModuleSink sink(&module);
    for (LiteRtParamIndex i = 0; i < num_subgraphs; ++i) {
      LiteRtSubgraph subgraph = nullptr;
      amd::LoweredProgram lowered;
      if (ctx->get_model_subgraph(partitions, i, &subgraph) !=
              kLiteRtStatusOk ||
          !amd::LowerSubgraph(ctx, *api, subgraph, &lowered, &sink)) {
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
      if (plugin->jit) {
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

void AmdDestroyCompiledResult(LiteRtCompiledResult result) { delete result; }

LiteRtStatus AmdGetNumByteCodeModules(LiteRtCompiledResult result,
                                      LiteRtParamIndex* num) {
  if (!result || !num) return kLiteRtStatusErrorInvalidArgument;
  *num = result->jit.empty()
             ? 1
             : result->entry_points.size();  // JIT handles are per call
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetByteCode(LiteRtCompiledResult result, LiteRtParamIndex idx,
                            const void** byte_code, size_t* size) {
  if (!result || !byte_code || !size) return kLiteRtStatusErrorInvalidArgument;
  if (idx >= (result->jit.empty() ? 1 : result->entry_points.size()))
    return kLiteRtStatusErrorIndexOOB;
  *byte_code = result->module_bytes.data();
  *size = result->module_bytes.size();
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetNumCalls(LiteRtCompiledResult result,
                            LiteRtParamIndex* num) {
  if (!result || !num) return kLiteRtStatusErrorInvalidArgument;
  *num = result->entry_points.size();
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetCallInfo(LiteRtCompiledResult result,
                            LiteRtParamIndex call_idx, const void** call_info,
                            size_t* call_info_size,
                            LiteRtParamIndex* byte_code_idx) {
  if (!result || !call_info || !call_info_size || !byte_code_idx) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (call_idx >= result->entry_points.size())
    return kLiteRtStatusErrorIndexOOB;
  *call_info = result->entry_points[call_idx].data();
  *call_info_size = result->entry_points[call_idx].size();
  *byte_code_idx =
      result->jit.empty() ? 0 : call_idx;  // AOT calls share one module
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetCompiledResultHandle(LiteRtCompiledResult result,
                                        LiteRtParamIndex idx,
                                        LiteRtJitExecutable* handle) {
  if (!result || !handle) return kLiteRtStatusErrorInvalidArgument;
  if (result->jit.empty()) {
    *handle = nullptr;  // AOT: Dispatch loads the serialized bytecode
    return kLiteRtStatusOk;
  }
  if (idx >= result->jit.size()) return kLiteRtStatusErrorIndexOOB;
  *handle = reinterpret_cast<LiteRtJitExecutable>(result->jit[idx].get());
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
    .get_compiler_plugin_version = AmdGetPluginVersion,
    .get_compiler_plugin_soc_manufacturer = AmdGetSocManufacturer,
    .create_compiler_plugin = AmdCreatePlugin,
    .destroy_compiler_plugin = AmdDestroyPlugin,
    .get_compiler_plugin_supported_hardware = AmdGetSupportedHardware,
    .get_num_compiler_plugin_supported_models = AmdGetNumSocModels,
    .get_compiler_plugin_supported_soc_model = AmdGetSocModel,
    .compiler_plugin_partition = AmdPartition,
    .compiler_plugin_compile = AmdCompile,
    .destroy_compiled_result = AmdDestroyCompiledResult,
    .get_compiled_result_byte_code = AmdGetByteCode,
    .get_compiled_result_num_byte_code = AmdGetNumByteCodeModules,
    .get_compiled_result_call_info = AmdGetCallInfo,
    .get_num_compiled_result_calls = AmdGetNumCalls,
    .register_all_transformations = nullptr,
    .get_compiler_plugin_sdk_version = AmdGetSdkVersion,
    .get_compiled_result_handle = AmdGetCompiledResultHandle,
    .check_compiler_compatibility = AmdCheckCompilerCompatibility,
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
