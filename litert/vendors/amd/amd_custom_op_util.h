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

#ifndef LITERT_VENDORS_AMD_AMD_CUSTOM_OP_UTIL_H_
#define LITERT_VENDORS_AMD_AMD_CUSTOM_OP_UTIL_H_

// Helpers shared by the MIGraphX custom operators that launch their own HIP
// kernels.

#include <cstddef>
#include <vector>

#include "litert/vendors/amd/migraphx_api.h"

namespace amd::mgx {

using HipModuleLoadDataFn = int (*)(void**, const void*);
using HipModuleGetFunctionFn = int (*)(void**, void*, const char*);
using HipModuleLaunchFn = int (*)(void*, unsigned, unsigned, unsigned, unsigned,
                                  unsigned, unsigned, unsigned, void*, void**,
                                  void**);

// A HIP runtime entry point, or nullptr.
void* HipRuntimeSymbol(const Api& api, const char* name);

// True on GPUs with at least 16 compute units (gfx1151 has 32, gfx1153 has 4),
// where the kernels use launch shapes tuned for a wide GPU.
// LITERT_AMD_WIDE_GPU=0|1 overrides it. Read once per process.
bool WideGpu(const Api& api);

// One argument of a custom operator's compute callback.
struct OpArg {
  char* data = nullptr;
  int type = -1;
  std::vector<size_t> dims;
  std::vector<size_t> strides;  // in elements; often not packed, even after an
                                // emitted `contiguous`
  size_t elements = 1;
};
bool GetOpArg(const Api& api, Handle inputs, size_t i, OpArg* a);

// Writes `text` to the message buffer MIGraphX passes to a callback.
void SetOpMessage(char* msg, size_t n, const char* text);

}  // namespace amd::mgx

#endif  // LITERT_VENDORS_AMD_AMD_CUSTOM_OP_UTIL_H_
