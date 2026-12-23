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

// Stage 2 - Offline AOT (BUILD_YOUR_OWN_BACKEND.md sec. 1 and 8, step 2).
//
// libLiteRtCompilerPlugin_AMD.so partitions a model and compiles it; the
// produced bytecode is then executed through libLiteRtDispatch_AMD.so with the
// unsupported op (square) falling back to the host, i.e. what `apply_plugin` +
// `run_model` do. Runs on Linux with the bundled mock MIGraphX or, with
// --migraphx_lib=system, real ROCm.

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "litert/vendors/amd/tests/host/test_common.h"

using namespace amdtest;

namespace {

size_t Partition(const LiteRtCompilerPluginInterface_V1* p,
                 LiteRtCompilerPlugin plugin, LiteRtSubgraphT& g,
                 std::vector<LiteRtOp>* selected = nullptr) {
  LiteRtOpListT list;
  REQUIRE_OK(p->compiler_plugin_partition(plugin, "AmdRef", &g, &list));
  if (selected) *selected = list.ops;
  return list.ops.size();
}

void TestIdentity(const LiteRtCompilerPluginInterface_V1* p,
                  LiteRtCompilerPlugin plugin) {
  CHECK(p->abi_header.struct_size == sizeof(LiteRtCompilerPluginInterface_V1));
  CHECK(std::string(p->get_compiler_plugin_soc_manufacturer()) == "AMD");
  LiteRtApiVersion version{};
  REQUIRE_OK(p->get_compiler_plugin_version(&version));
  CHECK(version.major == LITERT_API_VERSION_MAJOR &&
        version.minor == LITERT_API_VERSION_MINOR &&
        version.patch == LITERT_API_VERSION_PATCH);

  LiteRtHwAccelerators hw = kLiteRtHwAcceleratorNone;
  REQUIRE_OK(p->get_compiler_plugin_supported_hardware(plugin, &hw));
  CHECK((hw & kLiteRtHwAcceleratorGpu) && (hw & kLiteRtHwAcceleratorNpu));

  LiteRtParamIndex n = 0;
  REQUIRE_OK(p->get_num_compiler_plugin_supported_models(plugin, &n));
  CHECK(n == 2);
  std::set<std::string> models;
  for (LiteRtParamIndex i = 0; i < n; ++i) {
    const char* name = nullptr;
    REQUIRE_OK(p->get_compiler_plugin_supported_soc_model(plugin, i, &name));
    models.insert(name);
  }
  CHECK(models == std::set<std::string>({"AmdGpu", "AmdRef"}));
  const char* oob = nullptr;
  CHECK_STATUS(p->get_compiler_plugin_supported_soc_model(plugin, n, &oob),
               kLiteRtStatusErrorIndexOOB);

  const char* sdk = nullptr;
  REQUIRE_OK(p->get_compiler_plugin_sdk_version(plugin, &sdk));
  CHECK(sdk && *sdk);
  // The string keys LiteRT's compilation cache, so it must say what was used.
  CHECK(std::string(sdk).find("MIGraphX ") == 0);
  CHECK(std::string(sdk).find("bytecode=AMDMGX02") != std::string::npos);
  std::printf("sdk version: %s\n", sdk);
  CHECK_STATUS(p->check_compiler_compatibility({1, 0, 0}, plugin, nullptr,
                                               nullptr, "AmdRef"),
               kLiteRtStatusOk);
  CHECK_STATUS(p->check_compiler_compatibility({1, 0, 0}, plugin, nullptr,
                                               nullptr, "Bogus"),
               kLiteRtStatusErrorUnsupported);
}

// Ops the lowering cannot express must stay on the host.
void TestPartitionRejections(const LiteRtCompilerPluginInterface_V1* p,
                             LiteRtCompilerPlugin plugin) {
  LiteRtSubgraphT g;
  const std::vector<int> dims = {2, 4};
  LiteRtTensor a = fake::AddTensor(g, dims), b = fake::AddTensor(g, dims);

  fake::AddOp(g, kLiteRtOpCodeTflAdd, {a, b}, fake::AddTensor(g, dims),
              /*fused_activation=*/5);
  CHECK(Partition(p, plugin, g) ==
        0);  // a fused sign-bit activation is not lowered

  g.ops.clear();
  LiteRtTensor mismatched = fake::AddTensor(g, {3, 4});
  fake::AddOp(g, kLiteRtOpCodeTflAdd, {a, mismatched},
              fake::AddTensor(g, dims));
  CHECK(Partition(p, plugin, g) ==
        0);  // shapes that do not broadcast to the output

  g.ops.clear();
  LiteRtTensor ints = fake::AddTensor(g, dims);
  ints->type.element_type = kLiteRtElementTypeInt32;
  fake::AddOp(g, kLiteRtOpCodeTflRelu, {ints}, fake::AddTensor(g, dims));
  CHECK(Partition(p, plugin, g) == 0);  // only fp32/fp16

  g.ops.clear();
  LiteRtTensor dynamic = fake::AddTensor(g, {-1, 4});
  fake::AddOp(g, kLiteRtOpCodeTflTanh, {dynamic}, fake::AddTensor(g, {-1, 4}));
  CHECK(Partition(p, plugin, g) == 0);  // static shapes only

  g.ops.clear();
  fake::AddOp(g, kLiteRtOpCodeTflTanh, {a}, fake::AddTensor(g, dims));
  CHECK(Partition(p, plugin, g) == 1);  // control: a supported op is selected
}

}  // namespace

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);
  unsetenv("MIGRAPHX_MOCK_GPU");

  void* plugin_lib = OpenLib(cfg.plugin_lib);
  const auto* p = QueryPlugin(plugin_lib);
  LiteRtCompilerPlugin plugin = nullptr;
  REQUIRE_OK(p->create_compiler_plugin(fake::CompilerContext(), &plugin,
                                       nullptr, nullptr));
  TestIdentity(p, plugin);
  TestPartitionRejections(p, plugin);

  // Partition the model: everything except square is selected.
  auto model = BuildTestModel();
  std::vector<LiteRtOp> selected;
  CHECK(Partition(p, plugin, model->graph, &selected) == 4);
  const std::set<LiteRtOp> picked(selected.begin(), selected.end());
  CHECK(picked ==
        std::set<LiteRtOp>({model->add, model->mul, model->sub, model->relu}));

  // The host outlines connected selected ops: {add, mul} and {sub, relu}.
  auto partitions = fake::ExtractPartitions(model->graph, selected);
  REQUIRE(partitions->subgraphs.size() == 2);

  // Compile for the requested SoC model.
  LiteRtCompiledResult result = nullptr;
  REQUIRE_OK(p->compiler_plugin_compile(plugin, cfg.soc_model.c_str(),
                                        partitions.get(), &result));
  LiteRtParamIndex num_modules = 0, num_calls = 0;
  REQUIRE_OK(p->get_compiled_result_num_byte_code(result, &num_modules));
  REQUIRE_OK(p->get_num_compiled_result_calls(result, &num_calls));
  CHECK(num_modules == 1 && num_calls == 2);  // one module holds both programs

  std::vector<std::string> bytecode(num_calls);
  std::vector<LiteRtMemBuffer> mem(num_calls);
  for (LiteRtParamIndex i = 0; i < num_calls; ++i) {
    const void* info = nullptr;
    size_t info_size = 0;
    LiteRtParamIndex module_idx = 99;
    REQUIRE_OK(p->get_compiled_result_call_info(result, i, &info, &info_size,
                                                &module_idx));
    CHECK(std::string(static_cast<const char*>(info), info_size) ==
          "partition_" + std::to_string(i));
    CHECK(module_idx == 0);
    const void* code = nullptr;
    size_t size = 0;
    REQUIRE_OK(
        p->get_compiled_result_byte_code(result, module_idx, &code, &size));
    CHECK(size > 48 && std::memcmp(code, "AMDMGX02", 8) == 0);
    bytecode[i].assign(static_cast<const char*>(code), size);
    mem[i] = LiteRtMemBuffer{-1, bytecode[i].data(), 0, bytecode[i].size(), 0};

    LiteRtJitExecutable handle = reinterpret_cast<LiteRtJitExecutable>(1);
    REQUIRE_OK(p->get_compiled_result_handle(result, i, &handle));
    CHECK(handle == nullptr);  // AOT: no live JIT handle
  }
  const void* none = nullptr;
  size_t none_size = 0;
  CHECK_STATUS(
      p->get_compiled_result_byte_code(result, num_modules, &none, &none_size),
      kLiteRtStatusErrorIndexOOB);

  // Execute the compiled partitions through Dispatch and compare with a CPU run
  // of the model.
  void* dispatch_lib = OpenLib(cfg.dispatch_lib);
  const auto* d = QueryDispatch(dispatch_lib);
  REQUIRE_OK(d->initialize(fake::RuntimeContext(), nullptr, nullptr));
  std::vector<float> got;
  REQUIRE_OK(RunPipeline(d, kLiteRtDispatchExecutableTypeMlModel, mem[0],
                         mem[1], InputX0(), InputX1(), &got));
  CHECK(AllClose(got, ReferenceModel(InputX0(), InputX1())));

  // The same compiled model must give input-dependent results, not a baked-in
  // constant.
  std::vector<float> x0 = InputX0(), x1 = InputX1();
  for (float& v : x0) v = -v * 0.5f;
  for (float& v : x1) v += 0.3f;
  REQUIRE_OK(RunPipeline(d, kLiteRtDispatchExecutableTypeMlModel, mem[0],
                         mem[1], x0, x1, &got));
  CHECK(AllClose(got, ReferenceModel(x0, x1)));

  p->destroy_compiled_result(result);

  // Compile-time errors.
  CHECK_STATUS(
      p->compiler_plugin_compile(plugin, "Bogus", partitions.get(), &result),
      kLiteRtStatusErrorUnsupported);
  if (cfg.using_mock) {
    // The mock has no GPU: the "gpu" target must fail to compile until
    // MIGRAPHX_MOCK_GPU is set.
    CHECK_STATUS(
        p->compiler_plugin_compile(plugin, "AmdGpu", partitions.get(), &result),
        kLiteRtStatusErrorCompilation);
    setenv("MIGRAPHX_MOCK_GPU", "1", 1);
    REQUIRE_OK(p->compiler_plugin_compile(plugin, "AmdGpu", partitions.get(),
                                          &result));
    p->destroy_compiled_result(result);
    unsetenv("MIGRAPHX_MOCK_GPU");

    // A JIT compile passes no SoC model: the target is "gpu" unless
    // LITERT_AMD_MIGRAPHX_TARGET says "ref".
    unsetenv("LITERT_AMD_MIGRAPHX_TARGET");
    CHECK_STATUS(
        p->compiler_plugin_compile(plugin, nullptr, partitions.get(), &result),
        kLiteRtStatusErrorCompilation);
    setenv("LITERT_AMD_MIGRAPHX_TARGET", "ref", 1);
    REQUIRE_OK(
        p->compiler_plugin_compile(plugin, nullptr, partitions.get(), &result));
    p->destroy_compiled_result(result);
    unsetenv("LITERT_AMD_MIGRAPHX_TARGET");
  }

  p->destroy_compiler_plugin(plugin);
  if (cfg.using_mock)
    CHECK(MockLiveHandles(cfg) == 0);  // no MIGraphX handle leaked
  return Finish("stage2_aot");
}
