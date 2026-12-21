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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_KERNELS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_KERNELS_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache {

// Resolve the cache kernels on the current device before any concurrent
// waits. LaunchInit also preloads the expert projections and routing kernels.
cudaError_t Preload();

// All addresses in v remain valid for the life of the graph. Initialize once
// before capture and order region changes before the next plan. Only the
// dedicated region must persist between invocations. Detach a borrowed range
// before its memory is reused, including on activation arena reallocation.
cudaError_t LaunchInit(View v, cudaStream_t stream);
cudaError_t LaunchSetRegions(View v, uint8_t* dedicated, int n0,
                             uint8_t* borrowed, int nb, bool borrow,
                             cudaStream_t stream, int inline_fill_max = 8);
cudaError_t LaunchDetach(View v, int first, int limit, cudaStream_t stream);

// The plan contains [hits, misses], each an [experts] INT32 array. A slot
// of -1 is skipped. Fill may run on a side stream after the plan. Wait polls
// one table (misses or one bank wave), masking failed entries in place. Merge
// folds the surviving misses into hits when the two-pass optimization is off.
cudaError_t LaunchPlan(View v, int layer, const int32_t* ids, int rows,
                       int top_k, int32_t* plan, cudaStream_t stream);
cudaError_t LaunchFill(View v, cudaStream_t stream);
cudaError_t LaunchWait(View v, int layer, int32_t* slots, cudaStream_t stream);
cudaError_t LaunchMerge(View v, int32_t* plan, cudaStream_t stream);

// For prefill, reuse the last bank_width dedicated slots in waves. BankPlan
// produces the entire wave table and posts wave zero. Post later waves after
// the previous pass finishes reading the slots. Empty waves are no-ops.
cudaError_t LaunchBankPlan(View v, int layer, const int32_t* ids, int rows,
                           int top_k, cudaStream_t stream);
cudaError_t LaunchBankPost(View v, int layer, int wave, cudaStream_t stream);

// Transfer stream only. Publish follows the copy of this exact reservation.
// Push copies one record from page-locked, device-mapped host memory using
// streaming loads and then publishes READY via CAS (avoiding the copy engine
// while a captured graph may be waiting, M17). A mapped host record published
// via LaunchPublishHost must be immutable until session teardown.
cudaError_t LaunchPush(View v, Fill fill, const void* mapped_src,
                       cudaStream_t stream);
cudaError_t LaunchPublish(View v, Fill fill, cudaStream_t stream);
cudaError_t LaunchPublishHost(View v, int key, const uint8_t* mapped_record,
                              cudaStream_t stream);

// Kernel-only helpers for streamed plugin enqueue() (no copy-engine nodes
// inside captured graphs, M17). All kernels are preloaded by Preload().
cudaError_t LaunchCopyInt32(int32_t* dst, const int32_t* src, size_t count,
                            cudaStream_t stream);
cudaError_t LaunchZeroBytes(void* dst, size_t bytes, cudaStream_t stream);

}  // namespace litert::nvidia::moe_cache

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_KERNELS_H_
