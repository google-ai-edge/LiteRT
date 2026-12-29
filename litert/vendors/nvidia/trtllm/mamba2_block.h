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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_BLOCK_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_BLOCK_H_

#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"  // IWYU pragma: export

// The pointers inside weights and args are device addresses. The launch reads
// the binary mask on the caller's stream. For a right-padded sequence neither
// state advances past the valid prefix. No allocations or synchronization.
extern "C" cudaError_t LiteRtNvidiaLaunchMamba2Block(
    const LiteRtNvidiaMamba2BlockShape* shape,
    const LiteRtNvidiaMamba2BlockWeights* weights,
    const LiteRtNvidiaMamba2BlockArgs* args, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MAMBA2_BLOCK_H_
