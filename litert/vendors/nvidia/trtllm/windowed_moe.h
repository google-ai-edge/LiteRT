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

// CUDA kernels for sliding-window lookahead MoE:
//   - LiteRtNvidiaLaunchWindowedRouterSelect: single-block (512-thread)
//     strided-scan router over any int32 E with K <= 256 and constant
//     shared memory (<= 16 KiB, independent of E).
//   - LiteRtNvidiaLaunchWindowedMoe: gated host/device ring acquisition +
//     cint2/int4 ungated SiLU windowed MoE compute with failure latching,
//     watchdog/heartbeat bounds, and CUDA Global Graph Capture safety.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WINDOWED_MOE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WINDOWED_MOE_H_

#include <stddef.h>
#include <stdint.h>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"

#ifdef __cplusplus
extern "C" {
#endif

struct LiteRtNvidiaWindowedMoeShape {
  int32_t rows;               // T: 1..4096
  int32_t experts;            // E: >= 2 (any int32)
  int32_t window;             // K: 1..256, K < E
  int32_t latent;             // L: positive multiple of 32
  int32_t ffw;                // F: positive multiple of 32
  int32_t weight_bits;        // 2 (cint2/int2) or 4 (int4)
  float zero_point_offset;    // any finite value (e.g. 1.5, 2.0, 8.0)
  int32_t record_stride;      // positive multiple of 4096
  int32_t gate_offset;        // byte offset of gate_packed in record
  int32_t down_offset;        // byte offset of down_packed in record
  // Byte offsets of fp16 gate_scale[F] and down_scale[L]: inside a record when
  // resident_scales == 0 (format 1), or inside a scale entry when
  // resident_scales != 0 (format 2).
  int32_t gate_scale_offset;
  int32_t down_scale_offset;
  int32_t combine;            // 0 sqrt_softmax, 1 softmax, 2 sigmoid
  int32_t logits_type;        // 0 fp32, 1 fp16, 2 bf16
  int32_t activation_type;    // 0 fp32, 1 fp16, 2 bf16
  // Initial expert ids used when state_in[window] == 0; first `window` used.
  int32_t initial_ids[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];
  // 0: format 1 (scales inside each streamed record).
  // 1: format 2 (scales live in group->resident_scales[expert * entry_bytes]).
  int32_t resident_scales;
};

// Device-visible pointers of one attached bank group; null mailbox = unbound.
// A group that is filled up to device_ring and zero after it (a binder that
// knows no more) runs as it did before the fields after it existed.
struct LiteRtNvidiaMoeStreamGroup {
  LiteRtNvidiaMoeStreamMailbox* mailbox;
  LiteRtNvidiaMoeStreamShadow* shadow;
  const uint8_t* host_ring;    // slot k at host_ring + k * record_stride
  const uint8_t* device_ring;  // same geometry; null: host ring only
  // The device ready table of the group (moe_stream_mailbox.h): device
  // memory, one word per slot. Null: the kernels learn from the mailbox that
  // a record is on the device ring. Every launch of a group (the router and
  // the MoE) must be given the table, or none: a kernel that posts a wanted
  // id without it leaves in the table what was ready for the id that the
  // slot wanted before, which a kernel that has the table would then take
  // for the record of that id when the slot wants it again.
  uint64_t* device_ready;
  // Pinned mapped host ready table for host-RAM victim cache indirection
  // (moe_stream_mailbox.h); null when host victim caching is off.
  const uint64_t* host_ready;
  // Format 2 resident scale table (device-visible, E * scale_entry_bytes);
  // null and 0 for format 1.
  const uint8_t* resident_scales;
  uint32_t scale_entry_bytes;
  uint32_t reserved;
};

// Validates full MoE shape: experts >= 2, 1 <= window <= 256, window < experts,
// 1 <= rows <= 4096, latent & ffw positive multiples of 32, weight_bits 2 or 4,
// finite zero_point_offset, non-overlapping record fields inside record_stride.
bool LiteRtNvidiaWindowedMoeSupports(
    const LiteRtNvidiaWindowedMoeShape* shape);

// Validates router-only shape fields (does not require latent/ffw/record).
bool LiteRtNvidiaWindowedRouterSupports(
    const LiteRtNvidiaWindowedMoeShape* shape);

// Scratch workspace bytes required by LiteRtNvidiaLaunchWindowedMoe.
size_t LiteRtNvidiaWindowedMoeWorkspaceBytes(
    const LiteRtNvidiaWindowedMoeShape* shape);

// Queries cudaFuncAttributes and launch geometry (grid_blocks == 1,
// block_threads == 512) of the router-select kernel for `logits_type`.
cudaError_t LiteRtNvidiaWindowedRouterKernelInfo(int32_t logits_type,
                                                 cudaFuncAttributes* attrs,
                                                 int32_t* grid_blocks,
                                                 int32_t* block_threads);

// Single-block router select kernel. Safe for in-place state_out == state_in.
// When rows == 1 and group != nullptr && group->mailbox != nullptr, posts the
// updated window and rings the mailbox doorbell (or counts a bypass).
cudaError_t LiteRtNvidiaLaunchWindowedRouterSelect(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group /*nullable*/, const void* logits,
    const int32_t* state_in, int32_t* state_out, int32_t* trace, float* weights,
    cudaStream_t stream);

// As LiteRtNvidiaLaunchWindowedRouterSelect. `freeze_window != 0` keeps the
// expert of every slot: the scan, the weights, the trace, the step count and
// the post run as usual, but the window that is posted never changes, so the
// doorbell does not ring and nothing is streamed. A control to measure a run
// against, not a mode of the op.
cudaError_t LiteRtNvidiaLaunchWindowedRouterSelectEx(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group /*nullable*/, int32_t freeze_window,
    const void* logits, const int32_t* state_in, int32_t* state_out,
    int32_t* trace, float* weights, cudaStream_t stream);

// Windowed MoE kernel sequence (launches 1-4 per row): acquires the K-1
// resident slots in parallel, computes them, acquires the arriving slot under
// bounded wait, computes it, and writes z_out (or zeros on failure).
// Assumes the router already posted primary for rows == 1 (see Ex variant for
// unbound router).
cudaError_t LiteRtNvidiaLaunchWindowedMoe(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group, const void* z_in,
    const int32_t* trace, const float* weights, void* workspace, void* z_out,
    cudaStream_t stream);

// Extended entry point allowing the caller to specify whether the MoE gate
// kernel is the primary poster (`router_bound == 0`) or a repeat post
// (`router_bound != 0`, when the lookahead router already posted for T == 1).
cudaError_t LiteRtNvidiaLaunchWindowedMoeEx(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group, int32_t router_bound,
    const void* z_in, const int32_t* trace, const float* weights,
    void* workspace, void* z_out, cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_WINDOWED_MOE_H_
