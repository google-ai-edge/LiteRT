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

#include "litert/vendors/amd/amd_custom_op_util.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

#include "litert/vendors/amd/amd_common.h"

namespace amd::mgx {

void* HipRuntimeSymbol(const Api& api, const char* name) {
  if (api.handle) {
    if (void* s = dlsym(api.handle, name)) return s;
  }
  if (void* s = dlsym(RTLD_DEFAULT, name)) return s;
  static void* lib = [] {
    if (const char* env = GetEnv("LITERT_AMD_DISPATCH_HIP_LIB"); env && *env)
      return dlopen(env, RTLD_NOW | RTLD_GLOBAL);
    for (const char* n : {"libamdhip64.so", "libamdhip64.so.7",
                          "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"}) {
      if (void* h = dlopen(n, RTLD_NOW | RTLD_GLOBAL)) return h;
    }
    return static_cast<void*>(nullptr);
  }();
  return lib ? dlsym(lib, name) : nullptr;
}

bool GetOpArg(const Api& api, Handle inputs, size_t i, OpArg* a) {
  CHandle arg = nullptr, shape = nullptr;
  if (api.arguments_get(&arg, inputs, i) != kSuccess ||
      api.argument_buffer(&a->data, arg) != kSuccess ||
      api.argument_shape(&shape, arg) != kSuccess)
    return false;
  const size_t* lens = nullptr;
  size_t n = 0;
  if (api.shape_lengths(&lens, &n, shape) != kSuccess ||
      api.shape_type(&a->type, shape) != kSuccess)
    return false;
  a->dims.assign(lens, lens + n);
  a->strides.clear();
  const size_t* st = nullptr;
  size_t ns = 0;
  if (api.shape_strides && api.shape_strides(&st, &ns, shape) == kSuccess &&
      ns == n)
    a->strides.assign(st, st + ns);
  a->elements = 1;
  for (size_t d : a->dims) a->elements *= d;
  return true;
}

void SetOpMessage(char* msg, size_t n, const char* text) {
  if (msg && n) std::snprintf(msg, n, "%s", text);
}

bool WideGpu(const Api& api) {
  static const bool wide = [&api] {
    if (const char* e = std::getenv("LITERT_AMD_WIDE_GPU"); e && *e)
      return *e != '0';
    using DeviceAttrFn = int (*)(int*, int, int);
    constexpr int kMultiprocessorCount =
        63;  // hipDeviceAttributeMultiprocessorCount
    auto attr = reinterpret_cast<DeviceAttrFn>(
        HipRuntimeSymbol(api, "hipDeviceGetAttribute"));
    int cus = 0;
    return attr && attr(&cus, kMultiprocessorCount, 0) == 0 && cus >= 16;
  }();
  return wide;
}

}  // namespace amd::mgx
