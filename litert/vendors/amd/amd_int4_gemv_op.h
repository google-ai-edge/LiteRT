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

#ifndef LITERT_VENDORS_AMD_AMD_INT4_GEMV_OP_H_
#define LITERT_VENDORS_AMD_AMD_INT4_GEMV_OP_H_

#include <string>

#include "litert/vendors/amd/migraphx_api.h"

namespace amd::mgx {

// Name of the MIGraphX custom operator that computes y[1,N] = W_int4[N,K] *
// x[1,K] for a block-32 symmetric int4 weight (decode, M = 1). Inputs: x [1,K]
// (fp32 or fp16), packed weight [N,K/2] (int8, first element in the low
// nibble), scales [N,K/32] (fp16 or fp32), and the output allocation [1,N] of
// x's type (a GPU custom operator writes into its last input and returns it).
inline constexpr const char* kInt4GemvOpName = "amd_int4_gemv";

// Registers the operator with the loaded MIGraphX (once per process; later
// calls are no-ops). The operator launches a GPU kernel from an embedded code
// object through the HIP module API, which is resolved at first use. Returns
// false when the library lacks the custom-operator entry points; the lowering
// then keeps its generic int4 path.
bool RegisterInt4GemvOp(const Api& api);

// Loads the embedded code object now (outside of any HIP stream capture).
// Dispatch calls this when it loads a program; the first launch does it
// otherwise.
bool PrepareInt4GemvKernels(const Api& api, std::string* error = nullptr);

// True when the operator is registered in this process.
bool Int4GemvOpAvailable();

}  // namespace amd::mgx

#endif  // LITERT_VENDORS_AMD_AMD_INT4_GEMV_OP_H_
