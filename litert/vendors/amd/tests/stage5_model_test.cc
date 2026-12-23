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

// Stage 5 - A whole .tflite model through the real LiteRT runtime
// (libLiteRt.so, C API).
//
// The model is compiled twice with the same runtime: for the CPU, and for
// NPU|CPU so that the runtime JIT-compiles it with
// libLiteRtCompilerPlugin_AMD.so and runs the partitions through
// libLiteRtDispatch_AMD.so. Both run on the same random input and the outputs
// are compared. Runs on the bundled mock MIGraphX or, with
// --migraphx_lib=system, on real ROCm (set LITERT_AMD_MIGRAPHX_TARGET=ref to
// use the CPU reference target on a machine without a GPU).

#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (0)

#define REQUIRE_OK(expr)                                                   \
  do {                                                                     \
    const LiteRtStatus s_ = (expr);                                        \
    if (s_ != kLiteRtStatusOk) {                                           \
      std::fprintf(stderr, "%s:%d: %s -> status %d\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(s_));                           \
      std::exit(2);                                                        \
    }                                                                      \
  } while (0)

struct Config {
  std::string model;
  std::string lib_dir;       // holds libLiteRtDispatch_AMD.so and
                             // libLiteRtCompilerPlugin_AMD.so
  std::string migraphx_lib;  // empty: the system MIGraphX
  float abs_tol = 1e-3f;
  float rel_tol = 1e-3f;
  int runs = 3;
  int min_delegated_nodes = 1;  // nodes the AMD backend must have taken over
  bool allow_constant_output =
      false;  // else a constant reference output fails the test
  bool using_mock = false;
};

std::string ExeDir() {
  char buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return ".";
  std::string path(buf, static_cast<size_t>(n));
  return path.substr(0, path.find_last_of('/'));
}

Config ParseArgs(int argc, char** argv) {
  Config c;
  c.lib_dir = ExeDir();
  const std::string mock = c.lib_dir + "/libmigraphx_c_mock.so";
  if (access(mock.c_str(), R_OK) == 0) c.migraphx_lib = mock;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char* flag) -> const char* {
      const size_t n = std::strlen(flag);
      return a.compare(0, n, flag) == 0 ? a.c_str() + n : nullptr;
    };
    if (const char* v = value("--model="))
      c.model = v;
    else if (const char* v = value("--lib_dir="))
      c.lib_dir = v;
    else if (const char* v = value("--migraphx_lib="))
      c.migraphx_lib = v;
    else if (const char* v = value("--abs_tol="))
      c.abs_tol = std::strtof(v, nullptr);
    else if (const char* v = value("--rel_tol="))
      c.rel_tol = std::strtof(v, nullptr);
    else if (const char* v = value("--runs="))
      c.runs = std::max(1, std::atoi(v));
    else if (const char* v = value("--min_delegated_nodes="))
      c.min_delegated_nodes = std::atoi(v);
    else if (a == "--allow_constant_output")
      c.allow_constant_output = true;
    else {
      std::fprintf(stderr,
                   "unknown flag %s\nflags: --model= --lib_dir= "
                   "--migraphx_lib=<path>|system "
                   "--abs_tol= --rel_tol= --runs= --min_delegated_nodes= "
                   "--allow_constant_output\n",
                   a.c_str());
      std::exit(2);
    }
  }
  if (c.model.empty()) {
    std::fprintf(stderr, "--model=<file.tflite> is required\n");
    std::exit(2);
  }
  if (c.migraphx_lib == "system") c.migraphx_lib.clear();
  if (c.migraphx_lib.empty()) {
    unsetenv("LITERT_AMD_MIGRAPHX_LIB");
  } else {
    setenv("LITERT_AMD_MIGRAPHX_LIB", c.migraphx_lib.c_str(), 1);
    c.using_mock = c.migraphx_lib.find("migraphx_c_mock") != std::string::npos;
  }
  // The runtime gives the plugin no SoC model, so the plugin defaults to the
  // "gpu" target, which the mock only accepts when told it has a GPU.
  if (c.using_mock) setenv("MIGRAPHX_MOCK_GPU", "1", 1);
  std::printf("model=%s\nlib_dir=%s\nmigraphx=%s\n", c.model.c_str(),
              c.lib_dir.c_str(), c.using_mock ? "<mock>" : "<system>");
  return c;
}

int MockRunCount(const Config& c) {
  if (!c.using_mock) return -1;
  void* h = dlopen(c.migraphx_lib.c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (!h) return -1;
  auto fn = reinterpret_cast<int (*)()>(dlsym(h, "mock_migraphx_run_count"));
  return fn ? fn() : -1;
}

size_t Elements(const LiteRtRankedTensorType& t) {
  size_t n = 1;
  for (unsigned i = 0; i < t.layout.rank; ++i)
    n *= static_cast<size_t>(t.layout.dimensions[i]);
  return n;
}

std::string Shape(const LiteRtRankedTensorType& t) {
  std::string s;
  for (unsigned i = 0; i < t.layout.rank; ++i) {
    s += (i ? "x" : "") + std::to_string(t.layout.dimensions[i]);
  }
  return s.empty() ? "scalar" : s;
}

std::vector<float> Random(size_t n, uint32_t seed) {
  std::vector<float> v(n);
  uint32_t s = seed * 2654435761u + 12345u;
  for (float& x : v) {
    s = s * 1664525u + 1013904223u;
    x = static_cast<float>(s >> 8) / static_cast<float>(1u << 24) * 2.f - 1.f;
  }
  return v;
}

struct Signature {
  std::vector<LiteRtRankedTensorType> inputs, outputs;
};

Signature ReadSignature(LiteRtModel model) {
  LiteRtSignature sig = nullptr;
  REQUIRE_OK(LiteRtGetModelSignature(model, 0, &sig));
  Signature out;
  LiteRtParamIndex n_in = 0, n_out = 0;
  REQUIRE_OK(LiteRtGetNumSignatureInputs(sig, &n_in));
  REQUIRE_OK(LiteRtGetNumSignatureOutputs(sig, &n_out));
  for (LiteRtParamIndex i = 0; i < n_in; ++i) {
    LiteRtTensor t = nullptr;
    LiteRtRankedTensorType type;
    REQUIRE_OK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
    REQUIRE_OK(LiteRtGetRankedTensorType(t, &type));
    out.inputs.push_back(type);
  }
  for (LiteRtParamIndex i = 0; i < n_out; ++i) {
    LiteRtTensor t = nullptr;
    LiteRtRankedTensorType type;
    REQUIRE_OK(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t));
    REQUIRE_OK(LiteRtGetRankedTensorType(t, &type));
    out.outputs.push_back(type);
  }
  return out;
}

struct Outcome {
  std::vector<std::vector<float>> outputs;
  double compile_ms = 0, first_run_ms = 0, best_run_ms = 0;
  int delegated_nodes = 0;  // nodes taken by non-CPU accelerators
};

double Ms(std::chrono::steady_clock::time_point a,
          std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// `req` stays owned by the compiled model.
LiteRtTensorBuffer MakeBuffer(LiteRtEnvironment env,
                              const LiteRtRankedTensorType& type,
                              LiteRtTensorBufferRequirements req) {
  LiteRtTensorBuffer buffer = nullptr;
  REQUIRE_OK(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req,
                                                             &buffer));
  return buffer;
}

// Compiles the model for `hw`, runs it `runs` times and reads the outputs back.
Outcome Execute(LiteRtEnvironment env, const std::string& path,
                LiteRtHwAcceleratorSet hw,
                const std::vector<std::vector<float>>& inputs, int runs,
                const char* label) {
  Outcome out;
  LiteRtModel model = nullptr;
  REQUIRE_OK(LiteRtCreateModelFromFile(env, path.c_str(), &model));
  const Signature sig = ReadSignature(model);

  LiteRtOptions options = nullptr;
  REQUIRE_OK(LiteRtCreateOptions(&options));
  REQUIRE_OK(LiteRtSetOptionsHardwareAccelerators(options, hw));

  const auto t0 = std::chrono::steady_clock::now();
  LiteRtCompiledModel compiled = nullptr;
  REQUIRE_OK(LiteRtCreateCompiledModel(env, model, options, &compiled));
  out.compile_ms = Ms(t0, std::chrono::steady_clock::now());

  LiteRtDelegationMetricsConst metrics = nullptr;
  REQUIRE_OK(LiteRtCompiledModelGetDelegationMetrics(compiled, &metrics));
  int total_nodes = 0;
  LiteRtParamIndex n_accel = 0;
  REQUIRE_OK(LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total_nodes));
  REQUIRE_OK(LiteRtGetNumDelegationMetricsAccelerators(metrics, &n_accel));
  std::printf("[%s] %d nodes", label, total_nodes);
  for (LiteRtParamIndex i = 0; i < n_accel; ++i) {
    LiteRtAcceleratorDelegationMetricsConst a = nullptr;
    const char* name = "";
    LiteRtHwAcceleratorSet type = 0;
    int nodes = 0, parts = 0;
    REQUIRE_OK(LiteRtGetDelegationMetricsAccelerator(metrics, i, &a));
    REQUIRE_OK(LiteRtGetAcceleratorDelegationMetricsName(a, &name));
    REQUIRE_OK(LiteRtGetAcceleratorDelegationMetricsHardwareType(a, &type));
    REQUIRE_OK(
        LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(a, &nodes));
    REQUIRE_OK(LiteRtGetAcceleratorDelegationMetricsPartitionCount(a, &parts));
    std::printf(", %s: %d nodes in %d partition(s)", name, nodes, parts);
    if (!(type & kLiteRtHwAcceleratorCpu)) out.delegated_nodes += nodes;
  }
  std::printf("\n");

  std::vector<LiteRtTensorBuffer> in_buf, out_buf;
  for (size_t i = 0; i < sig.inputs.size(); ++i) {
    LiteRtTensorBufferRequirements req = nullptr;
    REQUIRE_OK(
        LiteRtGetCompiledModelInputBufferRequirements(compiled, 0, i, &req));
    in_buf.push_back(MakeBuffer(env, sig.inputs[i], req));
    void* addr = nullptr;
    size_t bytes = 0;
    REQUIRE_OK(LiteRtGetTensorBufferPackedSize(in_buf.back(), &bytes));
    REQUIRE_OK(LiteRtLockTensorBuffer(in_buf.back(), &addr,
                                      kLiteRtTensorBufferLockModeWrite));
    std::memcpy(addr, inputs[i].data(),
                std::min(bytes, inputs[i].size() * sizeof(float)));
    REQUIRE_OK(LiteRtUnlockTensorBuffer(in_buf.back()));
  }
  for (size_t i = 0; i < sig.outputs.size(); ++i) {
    LiteRtTensorBufferRequirements req = nullptr;
    REQUIRE_OK(
        LiteRtGetCompiledModelOutputBufferRequirements(compiled, 0, i, &req));
    out_buf.push_back(MakeBuffer(env, sig.outputs[i], req));
  }

  for (int r = 0; r < runs; ++r) {
    const auto t1 = std::chrono::steady_clock::now();
    REQUIRE_OK(LiteRtRunCompiledModel(compiled, 0, in_buf.size(), in_buf.data(),
                                      out_buf.size(), out_buf.data()));
    const double ms = Ms(t1, std::chrono::steady_clock::now());
    if (r == 0) out.first_run_ms = out.best_run_ms = ms;
    out.best_run_ms = std::min(out.best_run_ms, ms);
  }
  for (size_t i = 0; i < out_buf.size(); ++i) {
    void* addr = nullptr;
    REQUIRE_OK(LiteRtLockTensorBuffer(out_buf[i], &addr,
                                      kLiteRtTensorBufferLockModeRead));
    const float* f = static_cast<const float*>(addr);
    out.outputs.emplace_back(f, f + Elements(sig.outputs[i]));
    REQUIRE_OK(LiteRtUnlockTensorBuffer(out_buf[i]));
  }
  std::printf("[%s] compile %.1f ms, first run %.2f ms, best run %.2f ms\n",
              label, out.compile_ms, out.first_run_ms, out.best_run_ms);

  for (LiteRtTensorBuffer b : in_buf) LiteRtDestroyTensorBuffer(b);
  for (LiteRtTensorBuffer b : out_buf) LiteRtDestroyTensorBuffer(b);
  LiteRtDestroyCompiledModel(compiled);
  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  return out;
}

size_t ArgMax(const std::vector<float>& v) {
  return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

}  // namespace

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);

  LiteRtEnvOption env_options[2];
  env_options[0].tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir;
  env_options[0].value.type = kLiteRtAnyTypeString;
  env_options[0].value.str_value = cfg.lib_dir.c_str();
  env_options[1].tag = kLiteRtEnvOptionTagDispatchLibraryDir;
  env_options[1].value.type = kLiteRtAnyTypeString;
  env_options[1].value.str_value = cfg.lib_dir.c_str();
  LiteRtEnvironment env = nullptr;
  REQUIRE_OK(LiteRtCreateEnvironment(2, env_options, &env));

  // Read the signature once to build the shared input.
  LiteRtModel probe = nullptr;
  REQUIRE_OK(LiteRtCreateModelFromFile(env, cfg.model.c_str(), &probe));
  const Signature sig = ReadSignature(probe);
  LiteRtDestroyModel(probe);
  std::vector<std::vector<float>> inputs;
  for (size_t i = 0; i < sig.inputs.size(); ++i) {
    if (sig.inputs[i].element_type != kLiteRtElementTypeFloat32) {
      std::fprintf(
          stderr,
          "input %zu is not float32; this test only feeds float32 inputs\n", i);
      return 2;
    }
    std::printf("input %zu: %s\n", i, Shape(sig.inputs[i]).c_str());
    inputs.push_back(
        Random(Elements(sig.inputs[i]), static_cast<uint32_t>(i + 1)));
  }

  const Outcome cpu =
      Execute(env, cfg.model, kLiteRtHwAcceleratorCpu, inputs, cfg.runs, "cpu");
  const Outcome amd =
      Execute(env, cfg.model,
              static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorNpu |
                                                  kLiteRtHwAcceleratorCpu),
              inputs, cfg.runs, "amd");

  CHECK(amd.delegated_nodes >= cfg.min_delegated_nodes);
  if (cfg.using_mock) CHECK(MockRunCount(cfg) >= cfg.runs);

  CHECK(cpu.outputs.size() == amd.outputs.size());
  for (size_t o = 0; o < std::min(cpu.outputs.size(), amd.outputs.size());
       ++o) {
    const auto& want = cpu.outputs[o];
    const auto& got = amd.outputs[o];
    CHECK(want.size() == got.size());
    double max_abs = 0;
    size_t bad = 0;
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
      const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
      max_abs = std::max(max_abs, d);
      if (!(d <= cfg.abs_tol + cfg.rel_tol * std::fabs(want[i]))) ++bad;
    }
    const auto [lo, hi] = std::minmax_element(want.begin(), want.end());
    std::printf(
        "output %zu: %s, cpu range [%.4g, %.4g], max |amd - cpu| = %.3g, "
        "mismatches %zu/%zu, "
        "argmax cpu=%zu amd=%zu\n",
        o, Shape(sig.outputs[o]).c_str(), want.empty() ? 0.f : *lo,
        want.empty() ? 0.f : *hi, max_abs, bad, want.size(), ArgMax(want),
        ArgMax(got));
    CHECK(bad == 0);
    if (want.size() > 1 && *lo == *hi && !cfg.allow_constant_output) {
      std::fprintf(stderr,
                   "output %zu is constant on the CPU, so the comparison "
                   "proves nothing\n",
                   o);
      CHECK(false);
    }
    if (want.size() > 1) CHECK(ArgMax(want) == ArgMax(got));
  }

  LiteRtDestroyEnvironment(env);
  if (g_failures != 0) {
    std::printf("stage5_model: FAILED (%d check(s))\n", g_failures);
    return 1;
  }
  std::printf("stage5_model: PASSED\n");
  return 0;
}
