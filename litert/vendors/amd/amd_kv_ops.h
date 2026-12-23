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

#ifndef LITERT_VENDORS_AMD_AMD_KV_OPS_H_
#define LITERT_VENDORS_AMD_AMD_KV_OPS_H_

#include <string>

#include "litert/vendors/amd/migraphx_api.h"

namespace amd::mgx {

// MIGraphX custom operator that writes new entries into a KV cache in place.
// Inputs: the cache, the update (the cache's dims except along the slot axis)
// and the start slot (int32 [1]). The result aliases the cache, so a program
// whose cache is an input parameter returns that very buffer and MIGraphX adds
// no copy. The program modifies its input: only emit it when nothing else reads
// the cache as it was before the update.
inline constexpr const char* kKvUpdateOpName = "amd_kv_update";

// Split-K decode attention over a transposed fp16 V cache ([1, Hkv, D, S]).
// Inputs: q ([1, Hq, 1, D] f32), k ([1, Hkv, S, D] f16), v ([1, Hkv, D, S]
// f16), mask ([1, 1, 1, S] bool), scratch (f32), out ([1, Hq, 1, D] f16/f32).
// Output aliases `out`. Skips 256-slot blocks that are fully masked.
inline constexpr const char* kSdpaDecodeOpName = "amd_sdpa_decode";
// Prefill (T > 1) counterpart: a block-skipping multi-query attention over the
// same caches.
inline constexpr const char* kSdpaPrefillOpName = "amd_sdpa_prefill";
inline constexpr int kSdpaDecodeBlockSlots = 256;
// Largest KV cache amd_sdpa_prefill supports (128 blocks of 256 slots).
inline constexpr int kSdpaPrefillMaxSlots = 32768;

// The whole odml.gated_delta_block in one kernel (dk == dv == 128, T <= 256).
// Inputs: qkv [1, T, N], zba [1, T, M], a_log [H], dt_bias [H], norm weight
// [dv], cfg [3] = {eps, norm_eps, sigmoid gate}, mask [T], state [1, H, dk,
// dv], state_out (same), out [1, T, H * dv]; all f32. Output aliases `out`.
inline constexpr const char* kGatedDeltaOpName = "amd_gated_delta";
// (x, y) -> x, ordered after y: exposes a buffer that the operator producing y
// also wrote.
inline constexpr const char* kAfterOpName = "amd_after";

// Registers the operators once per process; false when the library lacks the
// entry points.
bool RegisterKvOps(const Api& api);
bool KvOpsAvailable();

// Loads the embedded code object now, outside of any HIP stream capture.
bool PrepareKvOpsKernels(const Api& api, std::string* error = nullptr);

}  // namespace amd::mgx

#endif  // LITERT_VENDORS_AMD_AMD_KV_OPS_H_
