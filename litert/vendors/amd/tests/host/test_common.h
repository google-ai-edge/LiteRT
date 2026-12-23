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

#ifndef LITERT_VENDORS_AMD_TESTS_HOST_TEST_COMMON_H_
#define LITERT_VENDORS_AMD_TESTS_HOST_TEST_COMMON_H_

// Shared plumbing for the three per-stage test apps: library loading, a minimal
// CHECK framework, a reusable Dispatch driver, and the model used by the AOT
// and JIT stages.

#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "litert/vendors/amd/tests/host/fake_host.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace amdtest {

inline std::atomic<int> g_failures{0};

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      g_failures.fetch_add(1);                                              \
    }                                                                       \
  } while (0)

#define CHECK_STATUS(expr, expected)                                          \
  do {                                                                        \
    const LiteRtStatus s_ = (expr);                                           \
    if (s_ != (expected)) {                                                   \
      std::fprintf(stderr, "%s:%d: %s -> status %d, expected %d\n", __FILE__, \
                   __LINE__, #expr, static_cast<int>(s_),                     \
                   static_cast<int>(expected));                               \
      g_failures.fetch_add(1);                                                \
    }                                                                         \
  } while (0)

#define REQUIRE(cond)                                                         \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "%s:%d: REQUIRE failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                    \
      std::exit(2);                                                           \
    }                                                                         \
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
  std::string dispatch_lib;
  std::string plugin_lib;
  std::string migraphx_lib;  // empty: use the system MIGraphX
  std::string soc_model = "AmdRef";
  bool using_mock = false;
};

inline std::string ExeDir() {
  char buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  REQUIRE(n > 0);
  std::string path(buf, static_cast<size_t>(n));
  return path.substr(0, path.find_last_of('/'));
}

// Flags: --dispatch_lib= --plugin_lib= --soc_model=
// --migraphx_lib=<path>|system. Defaults: libraries next to the executable,
// MIGraphX replaced by the bundled mock.
inline Config ParseArgs(int argc, char** argv) {
  const std::string dir = ExeDir();
  Config c;
  c.dispatch_lib = dir + "/libLiteRtDispatch_AMD.so";
  c.plugin_lib = dir + "/libLiteRtCompilerPlugin_AMD.so";
  c.migraphx_lib = dir + "/libmigraphx_c_mock.so";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char* flag) -> const char* {
      const size_t n = std::strlen(flag);
      return a.compare(0, n, flag) == 0 ? a.c_str() + n : nullptr;
    };
    if (const char* v = value("--dispatch_lib="))
      c.dispatch_lib = v;
    else if (const char* v = value("--plugin_lib="))
      c.plugin_lib = v;
    else if (const char* v = value("--soc_model="))
      c.soc_model = v;
    else if (const char* v = value("--migraphx_lib="))
      c.migraphx_lib = v;
    else {
      std::fprintf(stderr, "unknown flag %s\n", a.c_str());
      std::exit(2);
    }
  }
  if (c.migraphx_lib == "system") {
    c.migraphx_lib.clear();
    unsetenv("LITERT_AMD_MIGRAPHX_LIB");
  } else {
    setenv("LITERT_AMD_MIGRAPHX_LIB", c.migraphx_lib.c_str(), 1);
    c.using_mock = c.migraphx_lib.find("migraphx_c_mock") != std::string::npos;
  }
  std::printf("dispatch=%s\nplugin=%s\nmigraphx=%s soc_model=%s\n",
              c.dispatch_lib.c_str(), c.plugin_lib.c_str(),
              c.using_mock ? "<mock>" : "<system>", c.soc_model.c_str());
  return c;
}

inline void* OpenLib(const std::string& path) {
  void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) std::fprintf(stderr, "dlopen(%s): %s\n", path.c_str(), dlerror());
  REQUIRE(h != nullptr);
  return h;
}

template <class F>
F Symbol(void* lib, const char* name) {
  void* s = dlsym(lib, name);
  REQUIRE(s != nullptr);
  return reinterpret_cast<F>(s);
}

inline const LiteRtDispatchInterface_V1* QueryDispatch(void* lib) {
  auto query = Symbol<LiteRtDispatchQueryInterfaceT>(
      lib, "LiteRtDispatchQueryInterface");
  LiteRtInterface iface = nullptr;
  REQUIRE_OK(query(kLiteRtInterfaceBasic, LiteRtApiVersion{1, 0, 0}, &iface));
  return static_cast<const LiteRtDispatchInterface_V1*>(iface);
}

inline const LiteRtCompilerPluginInterface_V1* QueryPlugin(void* lib) {
  auto query = Symbol<LiteRtCompilerPluginQueryInterfaceT>(
      lib, "LiteRtCompilerPluginQueryInterface");
  LiteRtInterface iface = nullptr;
  REQUIRE_OK(query(kLiteRtCompilerPluginInterfaceBasic,
                   LiteRtApiVersion{1, 0, 0}, &iface));
  return static_cast<const LiteRtCompilerPluginInterface_V1*>(iface);
}

// Number of MIGraphX handles the mock still holds; -1 if the mock is not
// loaded.
inline int MockLiveHandles(const Config& c) {
  if (!c.using_mock) return -1;
  void* h = dlopen(c.migraphx_lib.c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (!h) return -1;
  auto fn = reinterpret_cast<int (*)()>(dlsym(h, "mock_migraphx_live_handles"));
  return fn ? fn() : -1;
}

inline uint16_t FloatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7FFFFFu;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  if (((x >> 23) & 0xFF) == 0xFF)
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp <= 0) {  // subnormal or zero
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u,
                   shift = static_cast<uint32_t>(14 - exp);
    uint32_t half = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1))) ++half;
  return static_cast<uint16_t>(sign | half);
}

inline float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, x;
  if (exp == 0 && mant == 0) {
    x = sign;
  } else if (exp == 0) {  // subnormal: normalize
    exp = 1;
    while ((mant & 0x400u) == 0) {
      mant <<= 1;
      --exp;
    }
    x = sign | ((exp + 112) << 23) | ((mant & 0x3FFu) << 13);
  } else if (exp == 31) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

inline bool AllClose(const std::vector<float>& a, const std::vector<float>& b,
                     float tol = 1e-5f) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(std::fabs(a[i] - b[i]) <= tol)) return false;
  }
  return true;
}

// Drives Dispatch like LiteRT's DispatchDelegate: requirements -> register ->
// attach -> invoke.
inline LiteRtStatus RunDispatch(
    const LiteRtDispatchInterface_V1* d, LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer& mem,
    const std::vector<LiteRtRankedTensorType>& in_types,
    const std::vector<LiteRtRankedTensorType>& out_types,
    const std::vector<std::vector<float>>& inputs,
    std::vector<std::vector<float>>* outputs, int runs = 1,
    const char* function = "partition_0") {
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  LiteRtDispatchDeviceContext dev = nullptr;
  if (LiteRtStatus s = d->device_context_create(rc, nullptr, &dev);
      s != kLiteRtStatusOk)
    return s;
  LiteRtDispatchInvocationContext inv = nullptr;
  LiteRtStatus status = d->invocation_context_create(
      rc, dev, exec_type, &mem, function, static_cast<int>(in_types.size()),
      static_cast<int>(out_types.size()), &inv);

  struct Io {
    LiteRtTensorBuffer buffer;
    LiteRtTensorBufferHandle handle;
  };
  std::vector<Io> in_io, out_io;
  auto bind = [&](bool is_input, size_t i, const LiteRtRankedTensorType& type,
                  std::vector<Io>* io) -> LiteRtStatus {
    LiteRtTensorBufferRequirements req = nullptr;
    LiteRtStatus s =
        is_input
            ? d->get_input_requirements(inv, static_cast<int>(i), &type, &req)
            : d->get_output_requirements(inv, static_cast<int>(i), &type, &req);
    if (s != kLiteRtStatusOk) return s;
    const auto& r = fake::Requirements(req);
    CHECK(!r.types.empty() && r.types[0] == kLiteRtTensorBufferTypeHostMemory);
    CHECK(r.alignment == 64);
    Io entry{fake::NewBuffer(r.size), 0};
    io->push_back(entry);
    if (is_input && type.element_type == kLiteRtElementTypeFloat16) {
      auto* dst = static_cast<uint16_t*>(fake::BufferData(entry.buffer));
      for (size_t k = 0; k < r.size / sizeof(uint16_t); ++k)
        dst[k] = FloatToHalf(inputs[i][k]);
    } else if (is_input) {
      std::memcpy(fake::BufferData(entry.buffer), inputs[i].data(), r.size);
    }
    s = d->register_tensor_buffer(dev, entry.buffer, &io->back().handle);
    if (s != kLiteRtStatusOk) return s;
    return is_input
               ? d->attach_input(inv, static_cast<int>(i), io->back().handle)
               : d->attach_output(inv, static_cast<int>(i), io->back().handle);
  };

  if (status == kLiteRtStatusOk) {
    for (size_t i = 0; i < in_types.size() && status == kLiteRtStatusOk; ++i) {
      status = bind(true, i, in_types[i], &in_io);
    }
    for (size_t i = 0; i < out_types.size() && status == kLiteRtStatusOk; ++i) {
      status = bind(false, i, out_types[i], &out_io);
    }
    for (int r = 0; r < runs && status == kLiteRtStatusOk; ++r)
      status = d->invoke(inv);
    if (status == kLiteRtStatusOk && outputs) {
      outputs->clear();
      for (size_t i = 0; i < out_io.size(); ++i) {
        size_t elements = 1;
        for (unsigned k = 0; k < out_types[i].layout.rank; ++k) {
          elements *= static_cast<size_t>(out_types[i].layout.dimensions[k]);
        }
        if (out_types[i].element_type == kLiteRtElementTypeFloat16) {
          const auto* h =
              static_cast<const uint16_t*>(fake::BufferData(out_io[i].buffer));
          outputs->emplace_back(elements);
          for (size_t k = 0; k < elements; ++k)
            outputs->back()[k] = HalfToFloat(h[k]);
          continue;
        }
        // Integer and bool outputs are reported by value, so that tests compare
        // them as floats.
        const void* raw = fake::BufferData(out_io[i].buffer);
        auto convert = [&](auto* typed) {
          outputs->emplace_back(elements);
          for (size_t k = 0; k < elements; ++k)
            outputs->back()[k] = static_cast<float>(typed[k]);
        };
        switch (out_types[i].element_type) {
          case kLiteRtElementTypeInt32:
            convert(static_cast<const int32_t*>(raw));
            continue;
          case kLiteRtElementTypeInt64:
            convert(static_cast<const int64_t*>(raw));
            continue;
          case kLiteRtElementTypeBool:
          case kLiteRtElementTypeUInt8:
            convert(static_cast<const uint8_t*>(raw));
            continue;
          case kLiteRtElementTypeInt8:
            convert(static_cast<const int8_t*>(raw));
            continue;
          case kLiteRtElementTypeInt16:
            convert(static_cast<const int16_t*>(raw));
            continue;
          case kLiteRtElementTypeUInt16:
            convert(static_cast<const uint16_t*>(raw));
            continue;
          case kLiteRtElementTypeUInt32:
            convert(static_cast<const uint32_t*>(raw));
            continue;
          case kLiteRtElementTypeUInt64:
            convert(static_cast<const uint64_t*>(raw));
            continue;
          case kLiteRtElementTypeFloat64:
            convert(static_cast<const double*>(raw));
            continue;
          case kLiteRtElementTypeBFloat16: {
            const auto* h = static_cast<const uint16_t*>(raw);
            outputs->emplace_back(elements);
            for (size_t k = 0; k < elements; ++k) {
              const uint32_t bits = static_cast<uint32_t>(h[k]) << 16;
              std::memcpy(&outputs->back()[k], &bits, 4);
            }
            continue;
          }
          default:
            break;
        }
        const float* p = static_cast<const float*>(raw);
        outputs->emplace_back(p, p + elements);
      }
    }
  }

  for (Io& io : in_io) CHECK(fake::OutstandingLocks(io.buffer) == 0);
  for (Io& io : out_io) CHECK(fake::OutstandingLocks(io.buffer) == 0);
  if (inv) {
    for (size_t i = 0; i < in_io.size(); ++i) {
      d->detach_input(inv, static_cast<int>(i), in_io[i].handle);
    }
    for (size_t i = 0; i < out_io.size(); ++i) {
      d->detach_output(inv, static_cast<int>(i), out_io[i].handle);
    }
  }
  for (Io& io : in_io) d->unregister_tensor_buffer(dev, io.handle);
  for (Io& io : out_io) d->unregister_tensor_buffer(dev, io.handle);
  for (Io& io : in_io) fake::FreeBuffer(io.buffer);
  for (Io& io : out_io) fake::FreeBuffer(io.buffer);
  if (inv) d->invocation_context_destroy(inv);
  d->device_context_destroy(dev);
  return status;
}

// ---- The model used by the AOT and JIT stages ----
//
//   t0 = add(x0, x1)         \  partition A (AMD)
//   t1 = mul(t0, c)          /
//   t2 = square(t1)             a custom op: not supported -> stays on the host
//   (CPU fallback) t3 = sub(t2, x1)         \  partition B (AMD) t4 = relu(t3)
//   /

constexpr int kRows = 2;
constexpr int kCols = 4;

struct TestModel {
  LiteRtSubgraphT graph;
  LiteRtOp add, mul, cpu_op, sub, relu;
  LiteRtTensor x0, x1;
};

inline const std::vector<float>& ConstantC() {
  static const std::vector<float> c = {1.f,  2.f,   3.f,  4.f,
                                       0.5f, 0.25f, -1.f, -2.f};
  return c;
}

inline std::unique_ptr<TestModel> BuildTestModel() {
  auto m = std::make_unique<TestModel>();
  LiteRtSubgraphT& g = m->graph;
  const std::vector<int> dims = {kRows, kCols};
  m->x0 = fake::AddTensor(g, dims);
  m->x1 = fake::AddTensor(g, dims);
  LiteRtTensor c = fake::AddConstant(g, dims, ConstantC());
  LiteRtTensor t0 = fake::AddTensor(g, dims), t1 = fake::AddTensor(g, dims);
  LiteRtTensor t2 = fake::AddTensor(g, dims), t3 = fake::AddTensor(g, dims);
  LiteRtTensor t4 = fake::AddTensor(g, dims);
  m->add = fake::AddOp(g, kLiteRtOpCodeTflAdd, {m->x0, m->x1}, t0);
  m->mul = fake::AddOp(g, kLiteRtOpCodeTflMul, {t0, c}, t1);
  m->cpu_op = fake::AddOp(g, kLiteRtOpCodeTflCustom, {t1}, t2);
  m->sub = fake::AddOp(g, kLiteRtOpCodeTflSub, {t2, m->x1}, t3);
  m->relu = fake::AddOp(g, kLiteRtOpCodeTflRelu, {t3}, t4);
  g.inputs = {m->x0, m->x1};
  g.outputs = {t4};
  return m;
}

inline std::vector<float> HostSquare(const std::vector<float>& x) {
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * x[i];
  return y;
}

inline std::vector<float> ReferenceModel(const std::vector<float>& x0,
                                         const std::vector<float>& x1) {
  const std::vector<float>& c = ConstantC();
  std::vector<float> t1(x0.size());
  for (size_t i = 0; i < x0.size(); ++i) t1[i] = (x0[i] + x1[i]) * c[i];
  std::vector<float> t2 = HostSquare(t1), t4(x0.size());
  for (size_t i = 0; i < x0.size(); ++i) t4[i] = std::fmax(t2[i] - x1[i], 0.f);
  return t4;
}

inline std::vector<float> InputX0() {
  return {0.1f, -0.5f, 1.0f, 2.0f, -1.5f, 0.3f, 0.7f, -2.0f};
}
inline std::vector<float> InputX1() {
  return {0.5f, 0.5f, -0.25f, 1.0f, 0.0f, -1.0f, 0.2f, 0.1f};
}

// Runs the whole model: partition A on AMD, square on the host, partition B on
// AMD.
inline LiteRtStatus RunPipeline(const LiteRtDispatchInterface_V1* d,
                                LiteRtDispatchExecutableType type,
                                const LiteRtMemBuffer& mem_a,
                                const LiteRtMemBuffer& mem_b,
                                const std::vector<float>& x0,
                                const std::vector<float>& x1,
                                std::vector<float>* result, int runs = 1) {
  const std::vector<LiteRtRankedTensorType> ty2 = {
      fake::FloatType({kRows, kCols}), fake::FloatType({kRows, kCols})};
  const std::vector<LiteRtRankedTensorType> ty1 = {
      fake::FloatType({kRows, kCols})};
  std::vector<std::vector<float>> out_a, out_b;
  if (LiteRtStatus s = RunDispatch(d, type, mem_a, ty2, ty1, {x0, x1}, &out_a,
                                   runs, "partition_0");
      s != kLiteRtStatusOk) {
    return s;
  }
  const std::vector<float> t2 = HostSquare(out_a[0]);
  if (LiteRtStatus s = RunDispatch(d, type, mem_b, ty2, ty1, {t2, x1}, &out_b,
                                   runs, "partition_1");
      s != kLiteRtStatusOk) {
    return s;
  }
  *result = out_b[0];
  return kLiteRtStatusOk;
}

inline int Finish(const char* name) {
  if (g_failures.load()) {
    std::printf("%s: FAILED (%d check(s))\n", name, g_failures.load());
    return 1;
  }
  std::printf("%s: PASSED\n", name);
  return 0;
}

}  // namespace amdtest

#endif  // LITERT_VENDORS_AMD_TESTS_HOST_TEST_COMMON_H_
