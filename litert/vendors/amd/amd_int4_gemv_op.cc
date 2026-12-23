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

#include "litert/vendors/amd/amd_int4_gemv_op.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "litert/vendors/amd/amd_custom_op_util.h"

// The GPU code object is not part of this repository. A build that provides it
// (AMD_KERNEL_DIR in CMakeLists.txt) defines `kInt4GemvHsaco`; without it the
// operator is never registered and the lowering keeps its generic path.
#ifdef AMD_HAS_CUSTOM_KERNELS
#include "amd_int4_gemv_hsaco.inc"
#else
static constexpr const unsigned char* kInt4GemvHsaco = nullptr;
#endif

namespace amd::mgx {
namespace {

using GetDeviceCountFn = int (*)(int*);
using DeviceAttrFn = int (*)(int*, int, int);

constexpr int kHipDeviceAttributeMultiprocessorCount =
    63;  // hipDeviceAttributeMultiprocessorCount

const Api* g_api = nullptr;
std::atomic<bool> g_registered{false};

// Kernel table [x type: f32,f16][scale type: f16,f32][k class: 1,2,4,8
// chunks][rows per wave: 1,2,4]
struct Kernels {
  std::mutex mu;
  bool tried = false;
  bool ok = false;
  void* fn[2][2][4][3] = {};
  HipModuleLaunchFn launch = nullptr;
  int cus = 4;
};
Kernels& K() {
  static Kernels k;
  return k;
}

// Loads the code object and resolves all entry points. Must run outside of a
// HIP stream capture, so the dispatch library calls it (through
// PrepareInt4GemvKernels) when it loads a program.
bool EnsureKernels(const Api& api, std::string* err) {
  Kernels& k = K();
  std::lock_guard<std::mutex> lock(k.mu);
  if (k.tried) {
    if (!k.ok) *err = "kernels are not available";
    return k.ok;
  }
  k.tried = true;
  auto load = reinterpret_cast<HipModuleLoadDataFn>(
      HipRuntimeSymbol(api, "hipModuleLoadData"));
  auto get = reinterpret_cast<HipModuleGetFunctionFn>(
      HipRuntimeSymbol(api, "hipModuleGetFunction"));
  k.launch = reinterpret_cast<HipModuleLaunchFn>(
      HipRuntimeSymbol(api, "hipModuleLaunchKernel"));
  if (!load || !get || !k.launch) {
    *err = "HIP module API not found";
    return false;
  }
  if (auto attr = reinterpret_cast<DeviceAttrFn>(
          HipRuntimeSymbol(api, "hipDeviceGetAttribute"))) {
    int n = 0;
    if (attr(&n, kHipDeviceAttributeMultiprocessorCount, 0) == 0 && n > 0)
      k.cus = n;
  }
  void* mod = nullptr;
  if (int s = load(&mod, kInt4GemvHsaco); s != 0 || !mod) {
    *err = "hipModuleLoadData failed (" + std::to_string(s) + ")";
    return false;
  }
  static const char* kX[2] = {"xf32", "xf16"};
  static const char* kS[2] = {"sf16", "sf32"};
  static const int kC[4] = {1, 2, 4, 8};
  static const int kR[3] = {1, 2, 4};
  int found = 0;
  for (int x = 0; x < 2; ++x)
    for (int s = 0; s < 2; ++s)
      for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 3; ++r) {
          char name[64];
          std::snprintf(name, sizeof(name), "gemv_%s_%s_k%d_r%d", kX[x], kS[s],
                        kC[c], kR[r]);
          void* f = nullptr;
          if (get(&f, mod, name) == 0 && f) {
            k.fn[x][s][c][r] = f;
            ++found;
          }
        }
  k.ok = found > 0;
  if (!k.ok) *err = "no kernels in the embedded code object";
  return k.ok;
}

// ---- custom-op callbacks (signatures of migraphx.h, see Step 0 notes) ----
int OpCopy(void** out, void* in) {
  *out = in;
  return kSuccess;
}
int OpDelete(void*) { return kSuccess; }
int OpRunsOnOffloadTarget(bool* out, void*, char*, size_t) {
  *out = true;
  return kSuccess;
}
// The result is the output allocation, the last input. Declared as an alias so
// MIGraphX turns that allocation into the program's output parameter instead of
// adding a copy.
int OpOutputAlias(size_t* out, size_t* out_size, void*, char*, size_t,
                  Handle shapes) {
  size_t n = 0;
  if (g_api->shapes_size(&n, shapes) != kSuccess || n == 0) return 1;
  out[0] = n - 1;
  *out_size = 1;
  return kSuccess;
}
int OpComputeShape(Handle out, void*, char* msg, size_t msg_size,
                   Handle shapes) {
  size_t n = 0;
  if (g_api->shapes_size(&n, shapes) != kSuccess || n != 4) {
    SetOpMessage(
        msg, msg_size,
        "amd_int4_gemv expects 4 inputs (x, packed weight, scales, output)");
    return 1;
  }
  CHandle last = nullptr;
  if (g_api->shapes_get(&last, shapes, n - 1) != kSuccess ||
      g_api->shape_assign_to(out, last) != kSuccess)
    return 1;
  return kSuccess;
}

int OpCompute(Handle out, void*, char* msg, size_t msg_size, Handle ctx, Handle,
              Handle inputs) {
  const Api& api = *g_api;
  OpArg x, w, s, y;
  if (!GetOpArg(api, inputs, 0, &x) || !GetOpArg(api, inputs, 1, &w) ||
      !GetOpArg(api, inputs, 2, &s) || !GetOpArg(api, inputs, 3, &y)) {
    SetOpMessage(msg, msg_size, "amd_int4_gemv: cannot read the arguments");
    return 1;
  }
  std::string err;
  if (!EnsureKernels(api, &err)) {
    SetOpMessage(msg, msg_size, ("amd_int4_gemv: " + err).c_str());
    return 1;
  }
  const size_t n = y.elements, kk = x.elements;
  if (w.elements != n * (kk / 2) || s.elements != n * (kk / 32) ||
      kk % 32 != 0) {
    SetOpMessage(msg, msg_size, "amd_int4_gemv: inconsistent shapes");
    return 1;
  }
  const int xi = x.type == api.types.k_float ? 0 : 1;
  if (xi == 1 && x.type != api.types.k_half) {
    SetOpMessage(msg, msg_size, "amd_int4_gemv: x must be fp32 or fp16");
    return 1;
  }
  const int si = s.type == api.types.k_half ? 0 : 1;
  const size_t chunks = (kk / 32 + 31) / 32;
  const int ci = chunks <= 1 ? 0 : chunks <= 2 ? 1 : chunks <= 4 ? 2 : 3;
  if (chunks > 8) {
    SetOpMessage(msg, msg_size, "amd_int4_gemv: K too large");
    return 1;
  }
  Kernels& kern = K();
  // Rows per wave, tuned on gfx1153: 4 for K <= 1024, 2 otherwise.
  int ri = chunks <= 1 ? 2 : 1;
  const bool wide = WideGpu(api);
  if (wide) ri = 0;  // gfx1151: R=1 is the fastest for every shape of the model
  void* fn = kern.fn[xi][si][ci][ri];
  while (!fn && ri > 0) fn = kern.fn[xi][si][ci][--ri];
  if (!fn) {
    SetOpMessage(msg, msg_size,
                 "amd_int4_gemv: no kernel for this configuration");
    return 1;
  }
  const int rows_per_wave = ri == 2 ? 4 : ri == 1 ? 2 : 1;
  const unsigned waves = 8;  // 256 threads
  size_t blocks = (n + rows_per_wave * waves - 1) / (rows_per_wave * waves);
  const size_t cap = static_cast<size_t>(kern.cus) * (wide ? 2 : 8);
  blocks = std::max<size_t>(1, std::min(blocks, cap));
  void* stream = nullptr;
  if (api.context_get_queue(&stream, ctx) != kSuccess) {
    SetOpMessage(msg, msg_size, "amd_int4_gemv: no HIP stream");
    return 1;
  }
  const char* wp = w.data;
  const char* sp = s.data;
  const char* xp = x.data;
  char* yp = y.data;
  int ni = static_cast<int>(n), ki = static_cast<int>(kk);
  void* args[] = {&wp, &sp, &xp, &yp, &ni, &ki};
  if (int st = kern.launch(fn, static_cast<unsigned>(blocks), 1, 1, waves * 32,
                           1, 1, 0, stream, args, nullptr);
      st != 0) {
    SetOpMessage(
        msg, msg_size,
        ("amd_int4_gemv: hipModuleLaunchKernel failed " + std::to_string(st))
            .c_str());
    return 1;
  }
  CHandle last = nullptr;
  if (api.arguments_get(&last, inputs, 3) != kSuccess ||
      api.argument_assign_to(out, last) != kSuccess)
    return 1;
  return kSuccess;
}

}  // namespace

bool Int4GemvOpAvailable() { return g_registered.load(); }

bool RegisterInt4GemvOp(const Api& api) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (g_registered.load()) return true;
#ifndef AMD_HAS_CUSTOM_KERNELS
  return false;
#endif
  if (!api.experimental_custom_op_create ||
      !api.experimental_custom_op_register ||
      !api.experimental_custom_op_set_compute ||
      !api.experimental_custom_op_set_compute_shape ||
      !api.experimental_custom_op_set_output_alias ||
      !api.experimental_custom_op_set_runs_on_offload_target ||
      !api.experimental_custom_op_destroy || !api.context_get_queue ||
      !api.argument_assign_to || !api.shape_assign_to || !api.shape_lengths ||
      !api.shape_type || !api.module_add_allocation) {
    return false;
  }
  g_api = &api;
  Handle op = nullptr;
  if (api.experimental_custom_op_create(
          &op, reinterpret_cast<void*>(&g_api),
          reinterpret_cast<void*>(&OpCopy), reinterpret_cast<void*>(&OpDelete),
          "amd_int4_gemv_op", kInt4GemvOpName) != kSuccess ||
      !op)
    return false;
  const bool ok =
      api.experimental_custom_op_set_compute(
          op, reinterpret_cast<void*>(&OpCompute)) == kSuccess &&
      api.experimental_custom_op_set_compute_shape(
          op, reinterpret_cast<void*>(&OpComputeShape)) == kSuccess &&
      api.experimental_custom_op_set_output_alias(
          op, reinterpret_cast<void*>(&OpOutputAlias)) == kSuccess &&
      api.experimental_custom_op_set_runs_on_offload_target(
          op, reinterpret_cast<void*>(&OpRunsOnOffloadTarget)) == kSuccess &&
      api.experimental_custom_op_register(op) == kSuccess;
  api.experimental_custom_op_destroy(op);
  if (ok) g_registered = true;
  return ok;
}

bool PrepareInt4GemvKernels(const Api& api, std::string* error) {
  std::string err;
  const bool ok = EnsureKernels(api, &err);
  if (!ok && error) *error = err;
  return ok;
}

}  // namespace amd::mgx
