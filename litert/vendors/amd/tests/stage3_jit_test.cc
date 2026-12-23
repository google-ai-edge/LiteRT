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

// Stage 3 - On-device JIT (BUILD_YOUR_OWN_BACKEND.md sec. 1, 6 and 8, step 3;
// JIT_COMPILATION.md).
//
// The plugin is configured through an "amd_options" opaque TOML payload (`jit =
// true`) and keeps the compiled MIGraphX programs in memory. Dispatch receives
// them as kLiteRtDispatchExecutableTypeJitHandle with no serialization step.
// Runs on Linux with the bundled mock MIGraphX or, with --migraphx_lib=system,
// real ROCm.

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/tests/host/test_common.h"

using namespace amdtest;

namespace {

struct Compiled {
  LiteRtCompilerPlugin plugin = nullptr;
  LiteRtCompiledResult result = nullptr;
  std::unique_ptr<LiteRtModelT> partitions;
  std::unique_ptr<LiteRtOptionsT> options;
};

// Runs partition + outline + compile with `toml` as the "amd_options" payload
// ("" = no options).
Compiled Compile(const LiteRtCompilerPluginInterface_V1* p, const Config& cfg,
                 TestModel& model, const std::string& toml) {
  Compiled c;
  if (!toml.empty()) c.options = fake::MakeOptions(toml);
  REQUIRE_OK(p->create_compiler_plugin(fake::CompilerContext(), &c.plugin,
                                       nullptr, c.options.get()));
  LiteRtOpListT list;
  REQUIRE_OK(p->compiler_plugin_partition(c.plugin, cfg.soc_model.c_str(),
                                          &model.graph, &list));
  c.partitions = fake::ExtractPartitions(model.graph, list.ops);
  REQUIRE(c.partitions->subgraphs.size() == 2);
  REQUIRE_OK(p->compiler_plugin_compile(c.plugin, cfg.soc_model.c_str(),
                                        c.partitions.get(), &c.result));
  return c;
}

void Destroy(const LiteRtCompilerPluginInterface_V1* p, Compiled& c) {
  p->destroy_compiled_result(c.result);
  p->destroy_compiler_plugin(c.plugin);
  c = Compiled{};
}

LiteRtJitExecutable Handle(const LiteRtCompilerPluginInterface_V1* p,
                           const Compiled& c, int i) {
  LiteRtJitExecutable h = nullptr;
  REQUIRE_OK(p->get_compiled_result_handle(c.result, i, &h));
  return h;
}

LiteRtMemBuffer JitMem(LiteRtJitExecutable h) {
  return LiteRtMemBuffer{-1, reinterpret_cast<const void*>(h), 0, 0, 0};
}

}  // namespace

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);
  unsetenv("MIGRAPHX_MOCK_GPU");
  constexpr auto kJit = kLiteRtDispatchExecutableTypeJitHandle;

  void* plugin_lib = OpenLib(cfg.plugin_lib);
  const auto* p = QueryPlugin(plugin_lib);
  void* dispatch_lib = OpenLib(cfg.dispatch_lib);
  const auto* d = QueryDispatch(dispatch_lib);
  REQUIRE_OK(d->initialize(fake::RuntimeContext(), nullptr, nullptr));
  auto model = BuildTestModel();
  const std::vector<float> x0 = InputX0(), x1 = InputX1();
  const std::vector<float> expected = ReferenceModel(x0, x1);

  // Control: without `jit = true` the result carries no live handle (AOT path).
  for (const char* toml : {"", "jit = false\n", "other = true\n"}) {
    Compiled aot = Compile(p, cfg, *model, toml);
    CHECK(Handle(p, aot, 0) == nullptr && Handle(p, aot, 1) == nullptr);
    Destroy(p, aot);
  }

  Compiled jit = Compile(p, cfg, *model, "# amd options\njit = true\n");
  LiteRtJitExecutable h0 = Handle(p, jit, 0), h1 = Handle(p, jit, 1);
  CHECK(h0 != nullptr && h1 != nullptr && h0 != h1);
  LiteRtParamIndex num_calls = 0, num_modules = 0;
  REQUIRE_OK(p->get_num_compiled_result_calls(jit.result, &num_calls));
  REQUIRE_OK(p->get_compiled_result_num_byte_code(jit.result, &num_modules));
  CHECK(num_calls == 2 &&
        num_modules ==
            2);  // bytecode is still produced, like the example plugin
  LiteRtJitExecutable oob = nullptr;
  CHECK_STATUS(p->get_compiled_result_handle(jit.result, 2, &oob),
               kLiteRtStatusErrorIndexOOB);

  // Dispatch runs the live programs directly.
  std::vector<float> got;
  REQUIRE_OK(
      RunPipeline(d, kJit, JitMem(h0), JitMem(h1), x0, x1, &got, /*runs=*/3));
  CHECK(AllClose(got, expected));

  // Several invocation contexts share one JIT program; runs must be serialized
  // and correct.
  std::atomic<int> bad{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&, t] {
      std::vector<float> a = x0, b = x1;
      for (float& v : a) v += 0.1f * static_cast<float>(t);
      const std::vector<float> want = ReferenceModel(a, b);
      for (int i = 0; i < 25; ++i) {
        std::vector<float> out;
        if (RunPipeline(d, kJit, JitMem(h0), JitMem(h1), a, b, &out) !=
                kLiteRtStatusOk ||
            !AllClose(out, want)) {
          bad.fetch_add(1);
        }
      }
    });
  }
  for (std::thread& w : workers) w.join();
  CHECK(bad.load() == 0);

  // Invalid handles and arities must be rejected without touching the memory
  // behind them.
  alignas(8) static const unsigned char kZeros[256] = {};
  const std::vector<LiteRtRankedTensorType> ty = {
      fake::FloatType({kRows, kCols}), fake::FloatType({kRows, kCols})};
  const std::vector<LiteRtRankedTensorType> ty_out = {
      fake::FloatType({kRows, kCols})};
  CHECK_STATUS(RunDispatch(d, kJit, LiteRtMemBuffer{-1, kZeros, 0, 0, 0}, ty,
                           ty_out, {x0, x1}, nullptr),
               kLiteRtStatusErrorInvalidArgument);  // bad magic
  CHECK_STATUS(RunDispatch(d, kJit, LiteRtMemBuffer{-1, nullptr, 0, 0, 0}, ty,
                           ty_out, {x0, x1}, nullptr),
               kLiteRtStatusErrorInvalidArgument);  // null handle
  CHECK_STATUS(
      RunDispatch(d, kJit, JitMem(h0), {ty[0]}, ty_out, {x0}, nullptr),
      kLiteRtStatusErrorInvalidArgument);  // handle has 2 inputs, caller says 1
  CHECK_STATUS(
      RunDispatch(d, kJit, JitMem(h0), ty, {ty_out[0], ty_out[0]}, {x0, x1},
                  nullptr),
      kLiteRtStatusErrorInvalidArgument);  // handle has 1 output, caller says 2

  // The compiled result owns the programs and may only be released after all
  // users are gone.
  Destroy(p, jit);
  if (cfg.using_mock)
    CHECK(MockLiveHandles(cfg) == 0);  // no MIGraphX handle leaked
  return Finish("stage3_jit");
}
