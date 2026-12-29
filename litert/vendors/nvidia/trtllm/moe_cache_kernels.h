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
//
// A plan made with `inline_fills` false keeps no fill for LaunchFill, whatever
// the pool's inline limit is: every miss rings the host, and the caller need
// not launch a fill. A non-null `token` is one INT32 that the kernel sets to
// zero, also when the plan or the wait fails: a streamed plugin's ordering
// output, written without a launch of its own.
cudaError_t LaunchPlan(View v, int layer, const int32_t* ids, int rows,
                       int top_k, int32_t* plan, cudaStream_t stream,
                       int32_t* token = nullptr, bool inline_fills = true);
cudaError_t LaunchFill(View v, cudaStream_t stream,
                       int fill_ctas = kDefaultFillCtas);
cudaError_t LaunchWait(View v, int layer, int32_t* slots, cudaStream_t stream,
                       int32_t* token = nullptr);
cudaError_t LaunchMerge(View v, int32_t* plan, cudaStream_t stream);

// The wait of a decode step in one launch, for a plan that must stay as it
// is (a plugin's input tensor): polls the plan's misses and writes `tables`,
// a separate [2, experts] array, for the miss pass and the combine. Without
// `merge`, tables is the plan with every miss that did not arrive masked; a
// hit pass can run before this, from the plan itself. With `merge`, the
// arrived misses join the hits in tables[0] and tables[1] is empty.
cudaError_t LaunchWaitPlan(View v, int layer, const int32_t* plan,
                           int32_t* tables, bool merge, cudaStream_t stream,
                           int32_t* token = nullptr);

// A prefill batch (more than kCacheRows rows). BankPlan fills v.wave_tables,
// [1 + Waves(experts, bank_width)][experts] (PlanBank() in
// moe_cache_class_lru.h): table 0 has the used experts whose records are
// READY, which a pass can compute at once, and table 1 + w those of wave w.
// It posts wave 0. The misses of a batch take at most bank_width slots:
// either all at once, or as two halves that the waves take in turn.
//
// For each wave w, in this order: wait for table 1 + w; BankPost(w + 1), if
// there is such a wave; then the pass over table 1 + w. Wave w + 1 arrives in
// the other half while wave w is computed, and the host has no request left
// when the next one is posted. A wave without experts posts nothing, and its
// wait and pass do nothing. Requires bank_width >= 2 for a layer of more
// than one expert.
//
// A non-null `plan` is a [2, experts] array that BankPlan zeroes: the plan
// output of a prefetch, which a batch does not use.
cudaError_t LaunchBankPlan(View v, int layer, const int32_t* ids, int rows,
                           int top_k, cudaStream_t stream,
                           int32_t* token = nullptr, int32_t* plan = nullptr);
// 1 <= wave < Waves(experts, bank_width).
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

// Kernel-only helper for streamed plugin enqueue() (no copy-engine nodes
// inside captured graphs, M17). All kernels are preloaded by Preload().
cudaError_t LaunchZeroBytes(void* dst, size_t bytes, cudaStream_t stream);

}  // namespace litert::nvidia::moe_cache

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_KERNELS_H_
