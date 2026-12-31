/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Metal (Apple GPU) implementation of the `ml_drift_runtime_backend.h`
// internal API. It mirrors the OpenCL implementation in
// ml_drift_runtime_backend.cc (same GPU-resident state layout, external tensor
// bindings and host I/O packing) with the OpenCL queue operations replaced by
// Metal blit / compute encoders on `MlDriftMetalEnvironment`'s command queue.
// The BUILD file selects this file on Apple platforms and the OpenCL one
// everywhere else.
//
// TODO: b/577601974 - Share `MlDriftDeviceState` and `MlDriftLayoutForwardPass`
// with ml_drift_runtime_backend.cc by templating them over a small per-API
// device-ops interface (zero-fill, copy, strided KV copy, upload, download), so
// that only those ops stay per API.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#include <dispatch/dispatch.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#endif
#if TARGET_OS_IOS
#include <os/proc.h>
#endif
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift/metal/common.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/gpu_logits.h"
#include "tensor/models/common/ml_drift_persistent_weight_cache.h"
#include "tensor/models/common/ml_drift_profile.h"
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/kernel_tuning_cache.h"
#include "tensor/runners/ml_drift/ml_drift_metal_model_runner.h"
#include "tensor/runners/ml_drift/persistent_weight_cache.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor::models::common {

using MetalTensor = ::ml_drift::metal::MetalSpatialTensor;

namespace ml_drift_metal_internal {

const char* SafeErrorUtf8(NSError* error) {
  if (error == nil) return "";
  NSString* desc = [error localizedDescription];
  if (desc == nil) return "";
  const char* utf8 = [desc UTF8String];
  return utf8 != nullptr ? utf8 : "";
}

// `CompiledMlDriftModelRunner` over Metal.
class MetalRunner : public CompiledMlDriftModelRunner<MlDriftMetalBackend> {
 public:
  using CompiledMlDriftModelRunner<MlDriftMetalBackend>::
      CompiledMlDriftModelRunner;
};

// Copies `rows` rows of `row_words` 32-bit words between two buffers with
// different row pitches (the Metal counterpart of `clEnqueueCopyBufferRect`,
// which blit encoders do not have), and computes GPU-side greedy argmax over
// the last token's logits row in `[1, 1, W, C]` `DCHWBC4` buffer layout.
class StridedCopyKernel {
 public:
  absl::Status Init(id<MTLDevice> device) {
    if (pipeline_ != nil) return absl::OkStatus();
    static constexpr char kSource[] = R"(
#include <metal_stdlib>
using namespace metal;

struct StridedCopyParams {
  uint src_row_pitch;
  uint dst_row_pitch;
  uint row_words;
  uint rows;
};

kernel void lrt_strided_copy_u32(device const uint* src [[buffer(0)]],
                                 device uint* dst [[buffer(1)]],
                                 constant StridedCopyParams& p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.row_words || gid.y >= p.rows) return;
  dst[gid.y * p.dst_row_pitch + gid.x] = src[gid.y * p.src_row_pitch + gid.x];
}

struct ArgMaxParams {
  uint width;
  uint channels;
  uint row_start;
  uint num_groups;
};

template <typename Vec4T>
inline void ArgMaxGroupDCHWBC4(device const Vec4T* src,
                               constant ArgMaxParams& p, uint tid,
                               uint simd_lane, uint simd_id, uint simd_size,
                               uint num_simdgroups, uint group_x, uint group_y,
                               threadgroup float* shared_val,
                               threadgroup int* shared_idx,
                               thread float& out_val,
                               thread int& out_idx) {
  float best_val = -INFINITY;
  int best_idx = int(p.channels);
  const uint row = p.row_start + group_y;
  const uint full_slices = p.channels >> 2;
  const uint total_slices = (p.channels + 3u) >> 2;
  const uint step = p.num_groups * 256u;
  for (uint s = group_x * 256u + tid; s < full_slices; s += step) {
    const float4 v = float4(src[ulong(s) * p.width + row]);
    const int c0 = int(s << 2);
    if (v.x > best_val || (v.x == best_val && c0 < best_idx)) {
      best_val = v.x;
      best_idx = c0;
    }
    if (v.y > best_val || (v.y == best_val && c0 + 1 < best_idx)) {
      best_val = v.y;
      best_idx = c0 + 1;
    }
    if (v.z > best_val || (v.z == best_val && c0 + 2 < best_idx)) {
      best_val = v.z;
      best_idx = c0 + 2;
    }
    if (v.w > best_val || (v.w == best_val && c0 + 3 < best_idx)) {
      best_val = v.w;
      best_idx = c0 + 3;
    }
  }
  if (full_slices < total_slices && group_x == 0u && tid == 0u) {
    const float4 v = float4(src[ulong(full_slices) * p.width + row]);
    const uint c_base = full_slices << 2;
    const float lanes[4] = {v.x, v.y, v.z, v.w};
    for (uint rem = 0u; rem < 4u && (c_base + rem) < p.channels; ++rem) {
      const float val = lanes[rem];
      const int c = int(c_base + rem);
      if (val > best_val || (val == best_val && c < best_idx)) {
        best_val = val;
        best_idx = c;
      }
    }
  }

  for (ushort offset = ushort(simd_size >> 1); offset > 0u; offset >>= 1u) {
    const float other_val = simd_shuffle_xor(best_val, offset);
    const int other_idx = simd_shuffle_xor(best_idx, offset);
    if (other_val > best_val ||
        (other_val == best_val && other_idx < best_idx)) {
      best_val = other_val;
      best_idx = other_idx;
    }
  }
  if (simd_lane == 0u) {
    shared_val[simd_id] = best_val;
    shared_idx[simd_id] = best_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_simdgroups <= simd_size) {
    if (simd_id == 0u) {
      best_val =
          (simd_lane < num_simdgroups) ? shared_val[simd_lane] : -INFINITY;
      best_idx = (simd_lane < num_simdgroups) ? shared_idx[simd_lane]
                                              : int(p.channels);
      for (ushort offset = ushort(simd_size >> 1); offset > 0u; offset >>= 1u) {
        const float other_val = simd_shuffle_xor(best_val, offset);
        const int other_idx = simd_shuffle_xor(best_idx, offset);
        if (other_val > best_val ||
            (other_val == best_val && other_idx < best_idx)) {
          best_val = other_val;
          best_idx = other_idx;
        }
      }
    }
  } else {
    for (uint stride = num_simdgroups >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        const float other_val = shared_val[tid + stride];
        const int other_idx = shared_idx[tid + stride];
        if (other_val > shared_val[tid] ||
            (other_val == shared_val[tid] && other_idx < shared_idx[tid])) {
          shared_val[tid] = other_val;
          shared_idx[tid] = other_idx;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      best_val = shared_val[0];
      best_idx = shared_idx[0];
    }
  }
  out_val = best_val;
  out_idx = best_idx;
}

kernel void lrt_argmax_f16(device const half4* src [[buffer(0)]],
                           device int* out_idx [[buffer(1)]],
                           constant ArgMaxParams& p [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_id [[simdgroup_index_in_threadgroup]],
                           uint simd_size [[threads_per_simdgroup]],
                           uint num_simdgroups [[simdgroups_per_threadgroup]],
                           uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float shared_val[64];
  threadgroup int shared_idx[64];
  float best_val;
  int best_idx;
  ArgMaxGroupDCHWBC4(src, p, tid, simd_lane, simd_id, simd_size, num_simdgroups,
                     0u, gid.y, shared_val, shared_idx, best_val, best_idx);
  if (tid == 0u) {
    out_idx[gid.y] = (best_idx < int(p.channels)) ? best_idx : 0;
  }
}

kernel void lrt_argmax_f32(device const float4* src [[buffer(0)]],
                           device int* out_idx [[buffer(1)]],
                           constant ArgMaxParams& p [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_id [[simdgroup_index_in_threadgroup]],
                           uint simd_size [[threads_per_simdgroup]],
                           uint num_simdgroups [[simdgroups_per_threadgroup]],
                           uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float shared_val[64];
  threadgroup int shared_idx[64];
  float best_val;
  int best_idx;
  ArgMaxGroupDCHWBC4(src, p, tid, simd_lane, simd_id, simd_size, num_simdgroups,
                     0u, gid.y, shared_val, shared_idx, best_val, best_idx);
  if (tid == 0u) {
    out_idx[gid.y] = (best_idx < int(p.channels)) ? best_idx : 0;
  }
}

kernel void lrt_argmax_stage1_f16(
    device const half4* src [[buffer(0)]],
    device float* partial_val [[buffer(1)]],
    device int* partial_idx [[buffer(2)]],
    constant ArgMaxParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simdgroups [[simdgroups_per_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float shared_val[64];
  threadgroup int shared_idx[64];
  float best_val;
  int best_idx;
  ArgMaxGroupDCHWBC4(src, p, tid, simd_lane, simd_id, simd_size, num_simdgroups,
                     gid.x, gid.y, shared_val, shared_idx, best_val, best_idx);
  if (tid == 0u) {
    const uint slot = gid.y * p.num_groups + gid.x;
    partial_val[slot] = best_val;
    partial_idx[slot] = best_idx;
  }
}

kernel void lrt_argmax_stage1_f32(
    device const float4* src [[buffer(0)]],
    device float* partial_val [[buffer(1)]],
    device int* partial_idx [[buffer(2)]],
    constant ArgMaxParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simdgroups [[simdgroups_per_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float shared_val[64];
  threadgroup int shared_idx[64];
  float best_val;
  int best_idx;
  ArgMaxGroupDCHWBC4(src, p, tid, simd_lane, simd_id, simd_size, num_simdgroups,
                     gid.x, gid.y, shared_val, shared_idx, best_val, best_idx);
  if (tid == 0u) {
    const uint slot = gid.y * p.num_groups + gid.x;
    partial_val[slot] = best_val;
    partial_idx[slot] = best_idx;
  }
}

kernel void lrt_argmax_stage2(
    device const float* partial_val [[buffer(0)]],
    device const int* partial_idx [[buffer(1)]],
    device int* out_idx [[buffer(2)]],
    constant ArgMaxParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simdgroups [[simdgroups_per_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float shared_val[16];
  threadgroup int shared_idx[16];
  const uint base = gid.y * p.num_groups;
  float best_val = (tid < p.num_groups) ? partial_val[base + tid] : -INFINITY;
  int best_idx =
      (tid < p.num_groups) ? partial_idx[base + tid] : int(p.channels);
  for (ushort offset = ushort(simd_size >> 1); offset > 0u; offset >>= 1u) {
    const float other_val = simd_shuffle_xor(best_val, offset);
    const int other_idx = simd_shuffle_xor(best_idx, offset);
    if (other_val > best_val ||
        (other_val == best_val && other_idx < best_idx)) {
      best_val = other_val;
      best_idx = other_idx;
    }
  }
  if (simd_lane == 0u) {
    shared_val[simd_id] = best_val;
    shared_idx[simd_id] = best_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_simdgroups <= simd_size) {
    if (simd_id == 0u) {
      best_val =
          (simd_lane < num_simdgroups) ? shared_val[simd_lane] : -INFINITY;
      best_idx = (simd_lane < num_simdgroups) ? shared_idx[simd_lane]
                                              : int(p.channels);
      for (ushort offset = ushort(simd_size >> 1); offset > 0u; offset >>= 1u) {
        const float other_val = simd_shuffle_xor(best_val, offset);
        const int other_idx = simd_shuffle_xor(best_idx, offset);
        if (other_val > best_val ||
            (other_val == best_val && other_idx < best_idx)) {
          best_val = other_val;
          best_idx = other_idx;
        }
      }
    }
  } else {
    for (uint stride = num_simdgroups >> 1; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        const float other_val = shared_val[tid + stride];
        const int other_idx = shared_idx[tid + stride];
        if (other_val > shared_val[tid] ||
            (other_val == shared_val[tid] && other_idx < shared_idx[tid])) {
          shared_val[tid] = other_val;
          shared_idx[tid] = other_idx;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      best_val = shared_val[0];
      best_idx = shared_idx[0];
    }
  }
  if (tid == 0u) {
    out_idx[gid.y] = (best_idx < int(p.channels)) ? best_idx : 0;
  }
}

struct CausalMaskParams {
  int start_pos;
  int seq_len;
  int cache_capacity;
  int sliding_window;
  int kv_len;
  uint has_cache;
};

inline float EvalCausalMaskEntry(constant CausalMaskParams& p, int q, int c,
                                 float neg_inf) {
  if (c >= p.kv_len) return 0.0f;
  if (p.has_cache == 0u) {
    const int first_query_pos = p.kv_len - p.seq_len;
    const int q_pos = first_query_pos + q;
    const long valid_begin = (p.sliding_window > 0)
        ? clamp(long(q_pos) - long(p.sliding_window) + 1L, 0L, long(p.kv_len))
        : 0L;
    const long valid_end = clamp(long(q_pos) + 1L, valid_begin, long(p.kv_len));
    return (long(c) >= valid_begin && long(c) < valid_end) ? 0.0f : neg_inf;
  }
  if (c < p.cache_capacity) {
    const long q_pos = long(p.start_pos) + long(q);
    if (p.start_pos <= p.cache_capacity) {
      const long clamped_start = max(0L, long(p.start_pos));
      const long valid_begin = (p.sliding_window > 0)
          ? clamp(q_pos - long(p.sliding_window) + 1L, 0L, clamped_start)
          : 0L;
      const long valid_end =
          clamp(clamped_start, valid_begin, long(p.cache_capacity));
      return (long(c) >= valid_begin && long(c) < valid_end) ? 0.0f : neg_inf;
    }
    if (p.sliding_window > 0 && p.cache_capacity > 0) {
      const long cap64 = long(p.cache_capacity);
      const long oldest_slot = long(p.start_pos) % cap64;
      const long age_offset = (long(c) - oldest_slot + cap64) % cap64;
      const long k_pos = long(p.start_pos) - cap64 + age_offset;
      return (q_pos - k_pos >= long(p.sliding_window)) ? neg_inf : 0.0f;
    }
    return 0.0f;
  }
  const int j = c - p.cache_capacity;
  const long c_begin = (p.sliding_window > 0)
      ? clamp(long(q) - long(p.sliding_window) + 1L, 0L, long(p.seq_len))
      : 0L;
  const long c_end = clamp(long(q) + 1L, c_begin, long(p.seq_len));
  return (long(j) >= c_begin && long(j) < c_end) ? 0.0f : neg_inf;
}

kernel void lrt_fill_causal_mask_f16(device half4* dst [[buffer(0)]],
                                     constant CausalMaskParams& p [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint slices = (uint(p.kv_len) + 3u) >> 2;
  if (gid.x >= uint(p.seq_len) || gid.y >= slices) return;
  const int q = int(gid.x);
  const int c0 = int(gid.y << 2);
  const float neg_inf = -65504.0f;
  const float4 v = float4(
      EvalCausalMaskEntry(p, q, c0 + 0, neg_inf),
      EvalCausalMaskEntry(p, q, c0 + 1, neg_inf),
      EvalCausalMaskEntry(p, q, c0 + 2, neg_inf),
      EvalCausalMaskEntry(p, q, c0 + 3, neg_inf));
  dst[ulong(gid.y) * ulong(p.seq_len) + ulong(gid.x)] = half4(v);
}

kernel void lrt_fill_causal_mask_f32(device float4* dst [[buffer(0)]],
                                     constant CausalMaskParams& p [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint slices = (uint(p.kv_len) + 3u) >> 2;
  if (gid.x >= uint(p.seq_len) || gid.y >= slices) return;
  const int q = int(gid.x);
  const int c0 = int(gid.y << 2);
  const float neg_inf = -1e9f;
  const float4 v = float4(
      EvalCausalMaskEntry(p, q, c0 + 0, neg_inf),
      EvalCausalMaskEntry(p, q, c0 + 1, neg_inf),
      EvalCausalMaskEntry(p, q, c0 + 2, neg_inf),
      EvalCausalMaskEntry(p, q, c0 + 3, neg_inf));
  dst[ulong(gid.y) * ulong(p.seq_len) + ulong(gid.x)] = v;
}

struct RopeFillParams {
  int start_pos;
  int seq_len;
  int rotary_dim;
  int rope_angles;
  uint write_mask;
};

inline void EvalRopeLane(constant RopeFillParams& p,
                         constant float* inv_freqs,
                         int t, int c,
                         thread float& out_cos,
                         thread float& out_sin) {
  if (c >= p.rotary_dim) {
    out_cos = 0.0f;
    out_sin = 0.0f;
    return;
  }
  const int half_dim = p.rotary_dim >> 1;
  const int i = (c < half_dim) ? c : (c - half_dim);
  if (i < p.rope_angles) {
    const float angle = float(p.start_pos + t) * inv_freqs[i];
    out_cos = precise::cos(angle);
    out_sin = precise::sin(angle);
  } else {
    out_cos = 1.0f;
    out_sin = 0.0f;
  }
}

kernel void lrt_fill_rope_f16(device half4* cos_dst [[buffer(0)]],
                              device half4* sin_dst [[buffer(1)]],
                              constant RopeFillParams& p [[buffer(2)]],
                              constant float* inv_freqs [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint slices = (uint(p.rotary_dim) + 3u) >> 2;
  if (gid.x >= uint(p.seq_len) || gid.y >= slices) return;
  const int t = int(gid.x);
  const int c0 = int(gid.y << 2);
  float c_vals[4];
  float s_vals[4];
  for (int k = 0; k < 4; ++k) {
    EvalRopeLane(p, inv_freqs, t, c0 + k, c_vals[k], s_vals[k]);
  }
  const ulong idx = ulong(gid.y) * ulong(p.seq_len) + ulong(gid.x);
  if ((p.write_mask & 1u) != 0u) {
    cos_dst[idx] = half4(c_vals[0], c_vals[1], c_vals[2], c_vals[3]);
  }
  if ((p.write_mask & 2u) != 0u) {
    sin_dst[idx] = half4(s_vals[0], s_vals[1], s_vals[2], s_vals[3]);
  }
}

kernel void lrt_fill_rope_f32(device float4* cos_dst [[buffer(0)]],
                              device float4* sin_dst [[buffer(1)]],
                              constant RopeFillParams& p [[buffer(2)]],
                              constant float* inv_freqs [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint slices = (uint(p.rotary_dim) + 3u) >> 2;
  if (gid.x >= uint(p.seq_len) || gid.y >= slices) return;
  const int t = int(gid.x);
  const int c0 = int(gid.y << 2);
  float c_vals[4];
  float s_vals[4];
  for (int k = 0; k < 4; ++k) {
    EvalRopeLane(p, inv_freqs, t, c0 + k, c_vals[k], s_vals[k]);
  }
  const ulong idx = ulong(gid.y) * ulong(p.seq_len) + ulong(gid.x);
  if ((p.write_mask & 1u) != 0u) {
    cos_dst[idx] = float4(c_vals[0], c_vals[1], c_vals[2], c_vals[3]);
  }
  if ((p.write_mask & 2u) != 0u) {
    sin_dst[idx] = float4(s_vals[0], s_vals[1], s_vals[2], s_vals[3]);
  }
}
)";
    @autoreleasepool {
      device_ = device;
      NSError* error = nil;
      id<MTLLibrary> library =
          [device newLibraryWithSource:[NSString stringWithUTF8String:kSource]
                               options:[[MTLCompileOptions alloc] init]
                                 error:&error];
      if (library == nil) {
        return absl::InternalError(absl::StrCat(
            "Failed to compile the runtime helper kernels: ",
            SafeErrorUtf8(error)));
      }
      auto load_pipeline = [&](NSString* name,
                               const char* desc) -> absl::StatusOr<id<MTLComputePipelineState>> {
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (fn == nil) {
          return absl::InternalError(absl::StrCat(desc, " not found"));
        }
        NSError* pipe_err = nil;
        id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn
                                                                                 error:&pipe_err];
        if (pipe == nil) {
          return absl::InternalError(
              absl::StrCat("Failed to create ", desc, " pipeline: ", SafeErrorUtf8(pipe_err)));
        }
        return pipe;
      };
      LRT_TENSOR_ASSIGN_OR_RETURN(pipeline_,
                                  load_pipeline(@"lrt_strided_copy_u32", "strided copy"));
      LRT_TENSOR_ASSIGN_OR_RETURN(argmax_f16_pipeline_,
                                  load_pipeline(@"lrt_argmax_f16", "argmax_f16"));
      LRT_TENSOR_ASSIGN_OR_RETURN(argmax_f32_pipeline_,
                                  load_pipeline(@"lrt_argmax_f32", "argmax_f32"));
      LRT_TENSOR_ASSIGN_OR_RETURN(argmax_stage1_f16_pipeline_,
                                  load_pipeline(@"lrt_argmax_stage1_f16", "argmax_stage1_f16"));
      LRT_TENSOR_ASSIGN_OR_RETURN(argmax_stage1_f32_pipeline_,
                                  load_pipeline(@"lrt_argmax_stage1_f32", "argmax_stage1_f32"));
      LRT_TENSOR_ASSIGN_OR_RETURN(argmax_stage2_pipeline_,
                                  load_pipeline(@"lrt_argmax_stage2", "argmax_stage2"));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          fill_causal_mask_f16_pipeline_,
          load_pipeline(@"lrt_fill_causal_mask_f16", "fill_causal_mask_f16"));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          fill_causal_mask_f32_pipeline_,
          load_pipeline(@"lrt_fill_causal_mask_f32", "fill_causal_mask_f32"));
      LRT_TENSOR_ASSIGN_OR_RETURN(fill_rope_f16_pipeline_,
                                  load_pipeline(@"lrt_fill_rope_f16", "fill_rope_f16"));
      LRT_TENSOR_ASSIGN_OR_RETURN(fill_rope_f32_pipeline_,
                                  load_pipeline(@"lrt_fill_rope_f32", "fill_rope_f32"));
      LRT_TENSOR_RETURN_IF_ERROR(EnsureArgMaxPartialRows(1));
    }
    return absl::OkStatus();
  }

  absl::Status EncodeWithEncoder(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> src,
                                 size_t src_byte_offset, id<MTLBuffer> dst, size_t dst_byte_offset,
                                 uint32_t src_row_pitch_words, uint32_t dst_row_pitch_words,
                                 uint32_t row_words, uint32_t rows) {
    if (pipeline_ == nil) {
      return absl::FailedPreconditionError("StridedCopyKernel not initialized");
    }
    if (row_words == 0 || rows == 0) return absl::OkStatus();
    if (src_byte_offset % 4 != 0 || dst_byte_offset % 4 != 0) {
      return absl::InvalidArgumentError(
          "StridedCopyKernel: offsets must be 4-byte aligned");
    }
    struct {
      uint32_t src_row_pitch;
      uint32_t dst_row_pitch;
      uint32_t row_words;
      uint32_t rows;
    } params = {src_row_pitch_words, dst_row_pitch_words, row_words, rows};
    const NSUInteger tg_x = std::max<NSUInteger>(
        1, std::min<NSUInteger>(pipeline_.threadExecutionWidth, 64));
    const NSUInteger tg_y = std::max<NSUInteger>(
        1, std::min<NSUInteger>(
               pipeline_.maxTotalThreadsPerThreadgroup / tg_x, 4));
    [encoder setComputePipelineState:pipeline_];
    [encoder setBuffer:src offset:src_byte_offset atIndex:0];
    [encoder setBuffer:dst offset:dst_byte_offset atIndex:1];
    [encoder setBytes:&params length:sizeof(params) atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake((row_words + tg_x - 1) / tg_x,
                                              (rows + tg_y - 1) / tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    return absl::OkStatus();
  }

  absl::Status Encode(id<MTLCommandBuffer> command_buffer, id<MTLBuffer> src,
                      size_t src_byte_offset, id<MTLBuffer> dst, size_t dst_byte_offset,
                      uint32_t src_row_pitch_words, uint32_t dst_row_pitch_words,
                      uint32_t row_words, uint32_t rows) {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder =
          [command_buffer computeCommandEncoder];
      auto cleanup_encoder =
          absl::MakeCleanup([&]() { [encoder endEncoding]; });
      return EncodeWithEncoder(encoder, src, src_byte_offset, dst,
                               dst_byte_offset, src_row_pitch_words,
                               dst_row_pitch_words, row_words, rows);
    }
  }

  absl::Status EncodeArgMax(id<MTLComputeCommandEncoder> encoder, const MetalTensor& src,
                            id<MTLBuffer> dst_idx_buffer, bool last_token_logits_only = true,
                            uint32_t max_channels = 0u) {
    const ml_drift::DataType dtype = src.GetDataType();
    id<MTLComputePipelineState> single_pipeline = nil;
    id<MTLComputePipelineState> stage1_pipeline = nil;
    if (dtype == ml_drift::DataType::kFloat16) {
      single_pipeline = argmax_f16_pipeline_;
      stage1_pipeline = argmax_stage1_f16_pipeline_;
    } else if (dtype == ml_drift::DataType::kFloat32) {
      single_pipeline = argmax_f32_pipeline_;
      stage1_pipeline = argmax_stage1_f32_pipeline_;
    }
    if (single_pipeline == nil) {
      return absl::FailedPreconditionError("ArgMax pipeline not initialized");
    }
    const ml_drift::BHWDC shape = src.GetDescriptor().GetBHWDCShape();
    if (shape.w <= 0 || shape.c <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "EncodeArgMax requires shape.w > 0 and shape.c > 0, got w=", shape.w,
          ", c=", shape.c));
    }
    const uint32_t width = static_cast<uint32_t>(shape.w);
    const uint32_t full_channels = static_cast<uint32_t>(shape.c);
    const uint32_t channels =
        (max_channels > 0u && max_channels < full_channels) ? max_channels : full_channels;
    const uint32_t num_rows = last_token_logits_only ? 1u : width;
    const uint32_t row_start = last_token_logits_only ? (width - 1u) : 0u;
    struct {
      uint32_t width;
      uint32_t channels;
      uint32_t row_start;
      uint32_t num_groups;
    } params = {width, channels, row_start, 1u};
    if (channels >= kArgMaxTwoStageMinChannels && stage1_pipeline != nil &&
        argmax_stage2_pipeline_ != nil) {
      LRT_TENSOR_RETURN_IF_ERROR(EnsureArgMaxPartialRows(num_rows));
      params.num_groups = kArgMaxNumGroups;
      [encoder setComputePipelineState:stage1_pipeline];
      [encoder setBuffer:src.GetBufferHandle() offset:MetalTensorBufferOffset(src) atIndex:0];
      [encoder setBuffer:argmax_partial_val_buf_ offset:0 atIndex:1];
      [encoder setBuffer:argmax_partial_idx_buf_ offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(kArgMaxNumGroups, num_rows, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [encoder setComputePipelineState:argmax_stage2_pipeline_];
      [encoder setBuffer:argmax_partial_val_buf_ offset:0 atIndex:0];
      [encoder setBuffer:argmax_partial_idx_buf_ offset:0 atIndex:1];
      [encoder setBuffer:dst_idx_buffer offset:0 atIndex:2];
      [encoder setBytes:&params length:sizeof(params) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(1, num_rows, 1)
              threadsPerThreadgroup:MTLSizeMake(kArgMaxNumGroups, 1, 1)];
      return absl::OkStatus();
    }
    [encoder setComputePipelineState:single_pipeline];
    [encoder setBuffer:src.GetBufferHandle() offset:MetalTensorBufferOffset(src) atIndex:0];
    [encoder setBuffer:dst_idx_buffer offset:0 atIndex:1];
    [encoder setBytes:&params length:sizeof(params) atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(1, num_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return absl::OkStatus();
  }

  bool HasMaskAndRopePipelines() const {
    return fill_causal_mask_f16_pipeline_ != nil &&
           fill_causal_mask_f32_pipeline_ != nil &&
           fill_rope_f16_pipeline_ != nil &&
           fill_rope_f32_pipeline_ != nil;
  }

  absl::Status EncodeFillCausalMask(id<MTLComputeCommandEncoder> encoder,
                                    const MetalTensor& dst, int start_pos,
                                    int seq_len, int cache_capacity,
                                    int sliding_window, bool has_cache) {
    const ml_drift::DataType dtype = dst.GetDataType();
    id<MTLComputePipelineState> pipe = nil;
    if (dtype == ml_drift::DataType::kFloat16) {
      pipe = fill_causal_mask_f16_pipeline_;
    } else if (dtype == ml_drift::DataType::kFloat32) {
      pipe = fill_causal_mask_f32_pipeline_;
    }
    if (pipe == nil) {
      return absl::FailedPreconditionError("FillCausalMask pipeline unavailable");
    }
    const int kv_len = has_cache ? (cache_capacity + seq_len) : seq_len;
    if (seq_len <= 0 || kv_len <= 0) return absl::OkStatus();
    const uint32_t slices = static_cast<uint32_t>((kv_len + 3) / 4);
    struct {
      int32_t start_pos;
      int32_t seq_len;
      int32_t cache_capacity;
      int32_t sliding_window;
      int32_t kv_len;
      uint32_t has_cache;
    } params = {start_pos, seq_len, cache_capacity, sliding_window, kv_len,
                has_cache ? 1u : 0u};
    const NSUInteger tg_x = (seq_len == 1) ? 1 : std::min<NSUInteger>(seq_len, 32);
    const NSUInteger tg_y =
        (seq_len == 1) ? std::min<NSUInteger>(slices, 256)
                       : std::min<NSUInteger>(slices, 8);
    [encoder setComputePipelineState:pipe];
    [encoder setBuffer:dst.GetBufferHandle() offset:MetalTensorBufferOffset(dst) atIndex:0];
    [encoder setBytes:&params length:sizeof(params) atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(seq_len) + tg_x - 1) / tg_x,
                                              (slices + tg_y - 1) / tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    return absl::OkStatus();
  }

  absl::Status EncodeFillRopeTables(id<MTLComputeCommandEncoder> encoder,
                                    const MetalTensor* cos_dst,
                                    const MetalTensor* sin_dst, int start_pos,
                                    int seq_len, int rotary_dim,
                                    absl::Span<const float> inv_freqs) {
    if (cos_dst == nullptr && sin_dst == nullptr) return absl::OkStatus();
    if (seq_len <= 0 || rotary_dim <= 0) return absl::OkStatus();
    const MetalTensor* ref = (cos_dst != nullptr) ? cos_dst : sin_dst;
    const ml_drift::DataType dtype = ref->GetDataType();
    if (cos_dst != nullptr && sin_dst != nullptr &&
        cos_dst->GetDataType() != sin_dst->GetDataType()) {
      return absl::InvalidArgumentError("EncodeFillRopeTables: cos/sin dtype mismatch");
    }
    id<MTLComputePipelineState> pipe = nil;
    if (dtype == ml_drift::DataType::kFloat16) {
      pipe = fill_rope_f16_pipeline_;
    } else if (dtype == ml_drift::DataType::kFloat32) {
      pipe = fill_rope_f32_pipeline_;
    }
    if (pipe == nil) {
      return absl::FailedPreconditionError("FillRopeTables pipeline unavailable");
    }
    const uint32_t slices = static_cast<uint32_t>((rotary_dim + 3) / 4);
    const uint32_t write_mask =
        (cos_dst != nullptr ? 1u : 0u) | (sin_dst != nullptr ? 2u : 0u);
    struct {
      int32_t start_pos;
      int32_t seq_len;
      int32_t rotary_dim;
      int32_t rope_angles;
      uint32_t write_mask;
    } params = {start_pos, seq_len, rotary_dim,
                static_cast<int32_t>(inv_freqs.size()), write_mask};
    const float dummy_freq = 0.0f;
    const void* freq_ptr = inv_freqs.empty() ? &dummy_freq : inv_freqs.data();
    const size_t freq_bytes =
        inv_freqs.empty() ? sizeof(float) : inv_freqs.size() * sizeof(float);
    const NSUInteger tg_x = (seq_len == 1) ? 1 : std::min<NSUInteger>(seq_len, 32);
    const NSUInteger tg_y =
        (seq_len == 1) ? std::min<NSUInteger>(slices, 64)
                       : std::min<NSUInteger>(slices, 8);
    const MetalTensor* cos_bound = (cos_dst != nullptr) ? cos_dst : sin_dst;
    const MetalTensor* sin_bound = (sin_dst != nullptr) ? sin_dst : cos_dst;
    [encoder setComputePipelineState:pipe];
    [encoder setBuffer:cos_bound->GetBufferHandle()
                offset:MetalTensorBufferOffset(*cos_bound)
               atIndex:0];
    [encoder setBuffer:sin_bound->GetBufferHandle()
                offset:MetalTensorBufferOffset(*sin_bound)
               atIndex:1];
    [encoder setBytes:&params length:sizeof(params) atIndex:2];
    [encoder setBytes:freq_ptr length:freq_bytes atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(seq_len) + tg_x - 1) / tg_x,
                                              (slices + tg_y - 1) / tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    return absl::OkStatus();
  }

 private:
  static constexpr uint32_t kArgMaxNumGroups = 64u;
  static constexpr uint32_t kArgMaxTwoStageMinChannels = 16384u;

  absl::Status EnsureArgMaxPartialRows(uint32_t num_rows) {
    if (num_rows <= argmax_partial_rows_ && argmax_partial_val_buf_ != nil &&
        argmax_partial_idx_buf_ != nil) {
      return absl::OkStatus();
    }
    if (device_ == nil) {
      return absl::FailedPreconditionError("StridedCopyKernel not initialized");
    }
    const size_t count = static_cast<size_t>(num_rows) * static_cast<size_t>(kArgMaxNumGroups);
    @autoreleasepool {
      id<MTLBuffer> val_buf = [device_ newBufferWithLength:count * sizeof(float)
                                                   options:MTLResourceStorageModePrivate];
      id<MTLBuffer> idx_buf = [device_ newBufferWithLength:count * sizeof(int32_t)
                                                   options:MTLResourceStorageModePrivate];
      if (val_buf == nil || idx_buf == nil) {
        return absl::InternalError("Failed to allocate Metal argmax partial reduction buffers");
      }
      argmax_partial_val_buf_ = val_buf;
      argmax_partial_idx_buf_ = idx_buf;
      argmax_partial_rows_ = num_rows;
    }
    return absl::OkStatus();
  }

  id<MTLDevice> device_ = nil;
  id<MTLComputePipelineState> pipeline_ = nil;
  id<MTLComputePipelineState> argmax_f16_pipeline_ = nil;
  id<MTLComputePipelineState> argmax_f32_pipeline_ = nil;
  id<MTLComputePipelineState> argmax_stage1_f16_pipeline_ = nil;
  id<MTLComputePipelineState> argmax_stage1_f32_pipeline_ = nil;
  id<MTLComputePipelineState> argmax_stage2_pipeline_ = nil;
  id<MTLComputePipelineState> fill_causal_mask_f16_pipeline_ = nil;
  id<MTLComputePipelineState> fill_causal_mask_f32_pipeline_ = nil;
  id<MTLComputePipelineState> fill_rope_f16_pipeline_ = nil;
  id<MTLComputePipelineState> fill_rope_f32_pipeline_ = nil;
  id<MTLBuffer> argmax_partial_val_buf_ = nil;
  id<MTLBuffer> argmax_partial_idx_buf_ = nil;
  uint32_t argmax_partial_rows_ = 0;
};

}  // namespace ml_drift_metal_internal

using ml_drift_metal_internal::MetalRunner;
using ml_drift_metal_internal::StridedCopyKernel;

namespace {

// Returns true if `<name>:zp:` and `<name>.sum_i` are cached without
// `<name>:zp_add:`. Long-prefill INT8-activation convolutions need the
// additive zero point, which is only materialized from a host-backed weight,
// so such a weight must not be served as a bufferless stub (mirrors
// `ml_drift_runtime_backend.cc`). FP16 runs may persist FP32 parameters.
template <typename ContainsFn>
bool IsMissingCachedZpAdd(absl::string_view name, ContainsFn contains) {
  const auto has_param = [&](absl::string_view kind) {
    return contains(absl::StrCat(name, kind, static_cast<int>(ml_drift::DataType::kFloat16))) ||
           contains(absl::StrCat(name, kind, static_cast<int>(ml_drift::DataType::kFloat32)));
  };
  return has_param(":zp:") && contains(absl::StrCat(name, ".sum_i")) && !has_param(":zp_add:");
}

bool SameStorage(const MetalTensor& a, const MetalTensor& b) {
  if (&a == &b) return true;
  if (a.GetBufferHandle() != nil || b.GetBufferHandle() != nil) {
    return a.GetBufferHandle() == b.GetBufferHandle() &&
           MetalTensorBufferOffset(a) == MetalTensorBufferOffset(b);
  }
  return a.GetTextureHandle() != nil &&
         a.GetTextureHandle() == b.GetTextureHandle();
}

bool IsTextureStorage(ml_drift::TensorStorageType type) {
  return type == ml_drift::TensorStorageType::kTexture2D ||
         type == ml_drift::TensorStorageType::kTexture3D ||
         type == ml_drift::TensorStorageType::kTextureArray ||
         type == ml_drift::TensorStorageType::kSingleTexture2D;
}

size_t PixelBytes(const MetalTensor& tensor) {
  return ml_drift::SizeOf(tensor.GetDataType()) *
         tensor.GetDescriptor().GetElementSize();
}

// True if `a` and `b` store elements with the same type, storage and physical
// layout (the logical `Layout` may differ, e.g. HWC vs. BHWC with batch 1).
bool SameElementLayout(const ml_drift::TensorDescriptor& a,
                       const ml_drift::TensorDescriptor& b) {
  return a.GetDataType() == b.GetDataType() &&
         a.GetStorageType() == b.GetStorageType() &&
         a.IsCC4Layout() == b.IsCC4Layout();
}

std::string DescribeTensor(const ml_drift::TensorDescriptor& desc) {
  const ml_drift::BHWDC& s = desc.GetBHWDCShape();
  return absl::StrCat(ml_drift::ToString(desc.GetDataType()), " ",
                      ml_drift::ToString(desc.GetStorageType()),
                      desc.IsCC4Layout() ? " CC4" : "", " BHWDC(", s.b, ", ",
                      s.h, ", ", s.w, ", ", s.d, ", ", s.c, ")");
}

absl::Status ZeroGpuTensor(MlDriftMetalEnvironment& env, MetalTensor& tensor) {
  if (IsMetalLinearBufferTensor(tensor)) {
    @autoreleasepool {
      id<MTLBlitCommandEncoder> blit =
          [env.command_buffer() blitCommandEncoder];
      [blit fillBuffer:tensor.GetBufferHandle()
                 range:NSMakeRange(MetalTensorBufferOffset(tensor),
                                   tensor.GetMemorySizeInBytes())
                 value:0];
      [blit endEncoding];
    }
    return absl::OkStatus();
  }
  // `WriteData` copies `zeros` into a staging buffer and commits its own
  // command buffer to the queue. When `unretained_cb()` is enabled, wait for
  // completion so the temporary staging buffer outlives the unretained blit.
  std::vector<uint8_t> zeros(tensor.GetMemorySizeInBytes(), 0);
  const bool wait_for_completion = env.unretained_cb();
  return env.CommitDirectlyToQueue(
      [&](id<MTLCommandQueue> queue) -> absl::Status {
        @autoreleasepool {
          return tensor.WriteData(queue, zeros.data(), wait_for_completion);
        }
      });
}

absl::Status CopyGpuTensorFull(
    MlDriftMetalEnvironment& env, const MetalTensor& src, MetalTensor& dst,
    id<MTLBlitCommandEncoder> __strong* shared_blit_encoder = nullptr) {
  if (SameStorage(src, dst)) return absl::OkStatus();
  const uint64_t size = src.GetMemorySizeInBytes();
  if (dst.GetMemorySizeInBytes() != size ||
      !SameElementLayout(src.GetDescriptor(), dst.GetDescriptor()) ||
      src.GetDescriptor().GetBHWDCShape() !=
          dst.GetDescriptor().GetBHWDCShape()) {
    return absl::InvalidArgumentError(
        absl::StrCat("CopyGpuTensorFull: mismatched tensors ",
                     DescribeTensor(src.GetDescriptor()), " vs ",
                     DescribeTensor(dst.GetDescriptor())));
  }
  if (IsMetalLinearBufferTensor(src) && IsMetalLinearBufferTensor(dst)) {
    if (shared_blit_encoder != nullptr) {
      if (*shared_blit_encoder == nil) {
        *shared_blit_encoder = [env.command_buffer() blitCommandEncoder];
      }
      [*shared_blit_encoder copyFromBuffer:src.GetBufferHandle()
                              sourceOffset:MetalTensorBufferOffset(src)
                                  toBuffer:dst.GetBufferHandle()
                         destinationOffset:MetalTensorBufferOffset(dst)
                                      size:size];
      return absl::OkStatus();
    }
    @autoreleasepool {
      id<MTLBlitCommandEncoder> blit =
          [env.command_buffer() blitCommandEncoder];
      [blit copyFromBuffer:src.GetBufferHandle()
               sourceOffset:MetalTensorBufferOffset(src)
                   toBuffer:dst.GetBufferHandle()
          destinationOffset:MetalTensorBufferOffset(dst)
                       size:size];
      [blit endEncoding];
    }
    return absl::OkStatus();
  }
  if (IsTextureStorage(src.GetStorageType()) &&
      src.GetTextureHandle() != nil && dst.GetTextureHandle() != nil) {
    if (shared_blit_encoder != nullptr) {
      if (*shared_blit_encoder == nil) {
        *shared_blit_encoder = [env.command_buffer() blitCommandEncoder];
      }
      [*shared_blit_encoder copyFromTexture:src.GetTextureHandle()
                                  toTexture:dst.GetTextureHandle()];
      return absl::OkStatus();
    }
    @autoreleasepool {
      id<MTLBlitCommandEncoder> blit =
          [env.command_buffer() blitCommandEncoder];
      [blit copyFromTexture:src.GetTextureHandle()
                  toTexture:dst.GetTextureHandle()];
      [blit endEncoding];
    }
    return absl::OkStatus();
  }
  return absl::UnimplementedError(
      "CopyGpuTensorFull: unsupported Metal storage combination");
}

absl::Status CopyKvRangeToGpuCache(
    MlDriftMetalEnvironment& env, StridedCopyKernel& strided_copy, const MetalTensor& src,
    MetalTensor& dst_cache, int src_start_pos, int dst_start_pos, int copy_len,
    id<MTLComputeCommandEncoder> __strong* shared_compute_encoder = nullptr) {
  const int src_width = src.Width();
  const int dst_width = dst_cache.Width();
  if (src_start_pos < 0 || dst_start_pos < 0 || copy_len <= 0 ||
      src_start_pos + copy_len > src_width ||
      dst_start_pos + copy_len > dst_width) {
    return absl::InvalidArgumentError(
        absl::StrCat("CopyKvRangeToGpuCache: src [", src_start_pos, ", ",
                     src_start_pos + copy_len, ") / dst [", dst_start_pos, ", ",
                     dst_start_pos + copy_len, ") out of range for widths (",
                     src_width, ", ", dst_width, ")"));
  }
  if (src.Height() != dst_cache.Height() ||
      src.Slices() != dst_cache.Slices() || src.Batch() != 1 ||
      dst_cache.Batch() != 1 || src.Depth() != 1 || dst_cache.Depth() != 1 ||
      !SameElementLayout(src.GetDescriptor(), dst_cache.GetDescriptor())) {
    return absl::InvalidArgumentError(
        absl::StrCat("CopyKvRangeToGpuCache: incompatible tensors ",
                     DescribeTensor(src.GetDescriptor()), " and cache ",
                     DescribeTensor(dst_cache.GetDescriptor())));
  }
  const size_t pixel_bytes = PixelBytes(dst_cache);
  if (IsMetalLinearBufferTensor(src) && IsMetalLinearBufferTensor(dst_cache)) {
    if (pixel_bytes % 4 != 0) {
      return absl::UnimplementedError(
          "CopyKvRangeToGpuCache: pixel size must be a multiple of 4 bytes");
    }
    const size_t pixel_words = pixel_bytes / 4;
    // Default BUFFER layout (DCHWBC4): rows are (slice, y) pairs of `width`
    // pixels. CC4 layout (DHWBCC4): rows are y, each `width * slices` pixels
    // with the slices of one x contiguous.
    const bool cc4 = dst_cache.GetDescriptor().IsCC4Layout();
    const size_t slices = static_cast<size_t>(dst_cache.Slices());
    const size_t group = cc4 ? slices : 1;
    const size_t rows = cc4 ? static_cast<size_t>(dst_cache.Height())
                            : static_cast<size_t>(dst_cache.Height()) * slices;
    const size_t src_offset =
        MetalTensorBufferOffset(src) + src_start_pos * group * pixel_bytes;
    const size_t dst_offset = MetalTensorBufferOffset(dst_cache) +
                              dst_start_pos * group * pixel_bytes;
    if (shared_compute_encoder != nullptr) {
      if (*shared_compute_encoder == nil) {
        *shared_compute_encoder = [env.command_buffer() computeCommandEncoder];
      }
      return strided_copy.EncodeWithEncoder(
          *shared_compute_encoder, src.GetBufferHandle(), src_offset, dst_cache.GetBufferHandle(),
          dst_offset, static_cast<uint32_t>(src_width * group * pixel_words),
          static_cast<uint32_t>(dst_width * group * pixel_words),
          static_cast<uint32_t>(copy_len * group * pixel_words), static_cast<uint32_t>(rows));
    }
    return strided_copy.Encode(
        env.command_buffer(), src.GetBufferHandle(), src_offset,
        dst_cache.GetBufferHandle(), dst_offset,
        static_cast<uint32_t>(src_width * group * pixel_words),
        static_cast<uint32_t>(dst_width * group * pixel_words),
        static_cast<uint32_t>(copy_len * group * pixel_words),
        static_cast<uint32_t>(rows));
  }
  if (src.GetStorageType() == ml_drift::TensorStorageType::kTexture2D &&
      src.GetTextureHandle() != nil && dst_cache.GetTextureHandle() != nil) {
    // TEXTURE_2D (XisWBDC4YisHC): x = width, y = height * slices.
    const std::vector<uint64_t> dims = dst_cache.GetDescriptor().GetStorageDims();
    const uint64_t rows =
        static_cast<uint64_t>(dst_cache.Height()) * dst_cache.Slices();
    if (dims.size() != 2 || dims[0] != static_cast<uint64_t>(dst_width) ||
        dims[1] != rows) {
      return absl::UnimplementedError(
          "CopyKvRangeToGpuCache: unsupported TEXTURE_2D physical layout");
    }
    if (shared_compute_encoder != nullptr && *shared_compute_encoder != nil) {
      [*shared_compute_encoder endEncoding];
      *shared_compute_encoder = nil;
    }
    @autoreleasepool {
      id<MTLBlitCommandEncoder> blit =
          [env.command_buffer() blitCommandEncoder];
      [blit copyFromTexture:src.GetTextureHandle()
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(src_start_pos, 0, 0)
                      sourceSize:MTLSizeMake(copy_len, rows, 1)
                       toTexture:dst_cache.GetTextureHandle()
                destinationSlice:0
                destinationLevel:0
               destinationOrigin:MTLOriginMake(dst_start_pos, 0, 0)];
      [blit endEncoding];
    }
    return absl::OkStatus();
  }
  return absl::UnimplementedError(
      "CopyKvRangeToGpuCache: unsupported Metal storage combination");
}

absl::Status CopyKvSliceToGpuCache(
    MlDriftMetalEnvironment& env, StridedCopyKernel& strided_copy, const LayerStateSpec& spec,
    const MetalTensor& src, MetalTensor& dst_cache, int start_pos, int seq_len,
    id<MTLComputeCommandEncoder> __strong* shared_compute_encoder = nullptr) {
  const int cap_l = dst_cache.Width();
  if (cap_l <= 0 || seq_len <= 0) return absl::OkStatus();
  if (spec.sliding_window <= 0) {
    return CopyKvRangeToGpuCache(env, strided_copy, src, dst_cache,
                                 /*src_start_pos=*/0,
                                 /*dst_start_pos=*/start_pos, seq_len, shared_compute_encoder);
  }
  const int keep = std::min(seq_len, cap_l);
  const int src_offset = seq_len - keep;
  const int dst_slot = spec.RingBufferSlot(start_pos + src_offset, cap_l);
  const int first_len = std::min(keep, cap_l - dst_slot);
  LRT_TENSOR_RETURN_IF_ERROR(CopyKvRangeToGpuCache(env, strided_copy, src, dst_cache, src_offset,
                                                   dst_slot, first_len, shared_compute_encoder));
  if (first_len < keep) {
    LRT_TENSOR_RETURN_IF_ERROR(
        CopyKvRangeToGpuCache(env, strided_copy, src, dst_cache, src_offset + first_len,
                              /*dst_start_pos=*/0, keep - first_len, shared_compute_encoder));
  }
  return absl::OkStatus();
}

inline ml_drift::half FloatToHalfClamped(float v) {
  return ml_drift::half(std::clamp(v, -ml_drift::kMaxHalf, ml_drift::kMaxHalf));
}

// True for [1, 1, W, C] tensors in a CPU-visible linear buffer with the
// default (DCHWBC4) layout: element (w, c) lives at ((c / 4) * W + w) * 4 +
// c % 4.
bool IsPackedRowTensor(const MetalTensor& tensor) {
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  return shape.b == 1 && shape.h == 1 && shape.d == 1 &&
         IsMetalLinearBufferTensor(tensor) &&
         !tensor.GetDescriptor().IsCC4Layout();
}

// Encodes a host -> tensor copy of `size` bytes into the open command buffer
// (via a temporary shared buffer, so `data` may be freed on return).
absl::Status EncodeUpload(MlDriftMetalEnvironment& env, MetalTensor& tensor,
                          const void* data, size_t size) {
  if (size != tensor.GetMemorySizeInBytes()) {
    return absl::InternalError(
        absl::StrCat("EncodeUpload: ", size, " bytes for a ",
                     tensor.GetMemorySizeInBytes(), "-byte tensor"));
  }
  @autoreleasepool {
    id<MTLBuffer> staging =
        [env.device() newBufferWithBytes:data
                                  length:size
                                 options:MTLResourceStorageModeShared];
    if (staging == nil) {
      return absl::InternalError("Failed to allocate a Metal staging buffer");
    }
    id<MTLCommandBuffer> cb = env.command_buffer();
    if (env.unretained_cb()) {
      // Unretained command buffers do not retain referenced MTLBuffers;
      // capture `staging` in the completion handler so ARC keeps it alive
      // until the GPU blit completes.
      [cb addCompletedHandler:^(id<MTLCommandBuffer> /*completed*/) {
        (void)staging;
      }];
    }
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:staging
             sourceOffset:0
                 toBuffer:tensor.GetBufferHandle()
        destinationOffset:MetalTensorBufferOffset(tensor)
                     size:size];
    [blit endEncoding];
  }
  return absl::OkStatus();
}

constexpr int kPackTileS = 32;
constexpr int kPackTileW = 32;
constexpr size_t kPackParallelMinElems = 65536;

// Packs `[W, C]` row-major floats into ML Drift's `[S, W, 4]` PHWC4 layout
// using cache-blocked 32x32 slice-token tiles and GCD parallel slice chunks.
template <typename Dst, typename Store4Fn, typename ToDstFn>
void PackRowTiled(const float* src_ptr, int W, int C, size_t total_elems, Dst* dst_ptr,
                  const Store4Fn& store4, const ToDstFn& to_dst) {
  const int full_slices = C / 4;
  const size_t num_s_tiles = static_cast<size_t>((full_slices + kPackTileS - 1) / kPackTileS);
  auto pack_tile_range = [&](size_t t_begin, size_t t_end) {
    for (size_t t = t_begin; t < t_end; ++t) {
      const int s0 = static_cast<int>(t) * kPackTileS;
      const int s_end = std::min(full_slices, s0 + kPackTileS);
      for (int w0 = 0; w0 < W; w0 += kPackTileW) {
        const int w_end = std::min(W, w0 + kPackTileW);
        for (int s = s0; s < s_end; ++s) {
          Dst* out_slice = dst_ptr + static_cast<size_t>(s) * W * 4;
          for (int w = w0; w < w_end; ++w) {
            store4(out_slice + static_cast<size_t>(w) * 4,
                   src_ptr + static_cast<size_t>(w) * C + static_cast<size_t>(s) * 4);
          }
        }
      }
    }
  };
  if (total_elems >= kPackParallelMinElems && num_s_tiles >= 4) {
    const size_t workers = std::min<size_t>(8, (num_s_tiles + 1) / 2);
    const size_t chunk = (num_s_tiles + workers - 1) / workers;
    const auto* pack_fn = &pack_tile_range;
    dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t worker) {
      const size_t t_begin = worker * chunk;
      if (t_begin >= num_s_tiles) return;
      const size_t t_end = std::min(num_s_tiles, t_begin + chunk);
      (*pack_fn)(t_begin, t_end);
    });
  } else if (num_s_tiles > 0) {
    pack_tile_range(0, num_s_tiles);
  }
  if (C % 4 != 0) {
    Dst* out_slice = dst_ptr + static_cast<size_t>(full_slices) * W * 4;
    const int rem_count = C % 4;
    for (int w = 0; w < W; ++w) {
      Dst* out4 = out_slice + static_cast<size_t>(w) * 4;
      const float* row =
          src_ptr + static_cast<size_t>(w) * C + static_cast<size_t>(full_slices) * 4;
      for (int rem = 0; rem < rem_count; ++rem) {
        out4[rem] = to_dst(row[rem]);
      }
      for (int rem = rem_count; rem < 4; ++rem) {
        out4[rem] = Dst(0.0f);
      }
    }
  }
}

void PackRowFloat32(absl::Span<const float> src, int W, int C, size_t total_elems, float* dst_ptr) {
  if (W <= 0 || C <= 0) return;
  if (W == 1) {
    std::copy(src.begin(), src.end(), dst_ptr);
    for (size_t c = static_cast<size_t>(C); c < total_elems; ++c) {
      dst_ptr[c] = 0.0f;
    }
    return;
  }
  PackRowTiled(
      src.data(), W, C, total_elems, dst_ptr,
      [](float* out4, const float* in4) { std::memcpy(out4, in4, 4 * sizeof(float)); },
      [](float v) { return v; });
}

void PackRowFloat16(absl::Span<const float> src, int W, int C, size_t total_elems,
                    ml_drift::half* dst_ptr) {
  static_assert(sizeof(ml_drift::half) == sizeof(uint16_t), "ml_drift::half must be 16 bits");
  if (W <= 0 || C <= 0) return;
  const float* src_ptr = src.data();
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
    (defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE))
  const float32x4_t v_max = vdupq_n_f32(ml_drift::kMaxHalf);
  const float32x4_t v_min = vdupq_n_f32(-ml_drift::kMaxHalf);
  auto store4 = [v_max, v_min](ml_drift::half* out4, const float* in4) {
    const float32x4_t raw = vld1q_f32(in4);
    const float32x4_t clamped = vmaxq_f32(vminq_f32(raw, v_max), v_min);
    // Match `std::clamp` in `FloatToHalfClamped`: preserve NaN lanes
    // (`vminq_f32`/`vmaxq_f32` return the non-NaN bound on ARM64).
    const float32x4_t v = vbslq_f32(vceqq_f32(raw, raw), clamped, raw);
    uint16_t bits[4];
    vst1_u16(bits, vreinterpret_u16_f16(vcvt_f16_f32(v)));
    std::memcpy(out4, bits, sizeof(bits));
  };
#else
  auto store4 = [](ml_drift::half* out4, const float* in4) {
    out4[0] = FloatToHalfClamped(in4[0]);
    out4[1] = FloatToHalfClamped(in4[1]);
    out4[2] = FloatToHalfClamped(in4[2]);
    out4[3] = FloatToHalfClamped(in4[3]);
  };
#endif
  if (W == 1) {
    int c = 0;
    for (; c + 4 <= C; c += 4) {
      store4(dst_ptr + c, src_ptr + c);
    }
    for (; c < C; ++c) {
      dst_ptr[c] = FloatToHalfClamped(src_ptr[c]);
    }
    for (size_t pad = static_cast<size_t>(C); pad < total_elems; ++pad) {
      dst_ptr[pad] = ml_drift::half(0.0f);
    }
    return;
  }
  PackRowTiled(src_ptr, W, C, total_elems, dst_ptr, store4, FloatToHalfClamped);
}

void ReleaseAppleMallocPressure() {
#if defined(__APPLE__)
  const char* env = std::getenv("LRT_METAL_MALLOC_PRESSURE_RELIEF");
  if (env != nullptr && env[0] == '0' && env[1] == '\0') return;
  malloc_zone_pressure_relief(nullptr, 0);
#endif
}

std::string MetalMemoryString() {
  std::string out;
#if defined(__APPLE__)
  task_vm_info_data_t vm_info = {};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) ==
      KERN_SUCCESS) {
    absl::StrAppendFormat(
        &out, "phys_footprint_mb=%.1f peak_phys_footprint_mb=%.1f",
        static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0),
        static_cast<double>(vm_info.ledger_phys_footprint_peak) / (1024.0 * 1024.0));
  }
#endif
  struct rusage usage = {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    absl::StrAppendFormat(&out, "%sru_maxrss_mb=%.1f", out.empty() ? "" : " ",
                          static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0));
  }
  return out;
}

absl::Status PackRowIntoBuffer(const MetalTensor& tensor, absl::Span<const float> src,
                               void* dst_ptr) {
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  const int W = shape.w;
  const int C = shape.c;
  const int slices = ml_drift::DivideRoundUp(C, 4);
  const size_t total_elems = static_cast<size_t>(slices) * W * 4;
  if (src.size() != static_cast<size_t>(W) * C) {
    return absl::InvalidArgumentError(absl::StrCat("PackRowIntoBuffer: got ", src.size(),
                                                   " values for a [", W, ", ", C, "] tensor"));
  }
  if (tensor.GetDataType() == ml_drift::DataType::kFloat32) {
    PackRowFloat32(src, W, C, total_elems, static_cast<float*>(dst_ptr));
    return absl::OkStatus();
  }
  if (tensor.GetDataType() == ml_drift::DataType::kFloat16) {
    PackRowFloat16(src, W, C, total_elems, static_cast<ml_drift::half*>(dst_ptr));
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError("PackRowIntoBuffer: unsupported dtype");
}

absl::Status UploadFloatInput(MlDriftMetalEnvironment& env,
                              MetalTensor& tensor, absl::Span<const float> src,
                              std::vector<float>* f32_scratch,
                              std::vector<ml_drift::half>* f16_scratch) {
  if (IsPackedRowTensor(tensor)) {
    const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
    const int W = shape.w;
    const int C = shape.c;
    const int slices = ml_drift::DivideRoundUp(C, 4);
    const size_t total_elems = static_cast<size_t>(slices) * W * 4;
    if (src.size() != static_cast<size_t>(W) * C) {
      return absl::InvalidArgumentError(
          absl::StrCat("UploadFloatInput: got ", src.size(),
                       " values for a [", W, ", ", C, "] tensor"));
    }
    if (!env.has_in_flight_work() && (tensor.GetDataType() == ml_drift::DataType::kFloat32 ||
                                      tensor.GetDataType() == ml_drift::DataType::kFloat16)) {
      return PackRowIntoBuffer(tensor, src, tensor.GetBufferPointer());
    }
    if (tensor.GetDataType() == ml_drift::DataType::kFloat32) {
      if (W == 1 && C % 4 == 0) {
        return EncodeUpload(env, tensor, src.data(), src.size() * sizeof(float));
      }
      f32_scratch->resize(total_elems);
      PackRowFloat32(src, W, C, total_elems, f32_scratch->data());
      return EncodeUpload(env, tensor, f32_scratch->data(),
                          f32_scratch->size() * sizeof(float));
    }
    if (tensor.GetDataType() == ml_drift::DataType::kFloat16) {
      f16_scratch->resize(total_elems);
      PackRowFloat16(src, W, C, total_elems, f16_scratch->data());
      return EncodeUpload(env, tensor, f16_scratch->data(),
                          f16_scratch->size() * sizeof(ml_drift::half));
    }
  }
  ml_drift::TensorDescriptor desc = tensor.GetDescriptor();
  desc.UploadData(src.data());
  return MlDriftMetalBackend::UploadTensorDescriptorData(&tensor, &env, desc);
}

absl::Status UploadKvWritePos(MlDriftMetalEnvironment& env, MetalTensor& tensor,
                              int32_t start_pos) {
  const std::array<int32_t, 4> pos = {start_pos, 0, 0, 0};
  if (IsMetalLinearBufferTensor(tensor)) {
    if (!env.has_in_flight_work()) {
      std::memcpy(tensor.GetBufferPointer(), pos.data(), sizeof(pos));
      return absl::OkStatus();
    }
    return EncodeUpload(env, tensor, pos.data(), sizeof(pos));
  }
  ml_drift::TensorInt32 t;
  t.shape = ml_drift::BHWC(1, 1, 1, 4);
  t.data.assign(pos.begin(), pos.end());
  ml_drift::TensorDescriptor desc = tensor.GetDescriptor();
  desc.UploadData(t);
  return MlDriftMetalBackend::UploadTensorDescriptorData(&tensor, &env, desc);
}

template <typename SrcT>
void ExtractPackedRowChannelTail(const SrcT* src, int width, int channels, int start_channel,
                                 bool last_token_logits_only, std::vector<float>* out) {
  const int num_rows = last_token_logits_only ? 1 : width;
  const int row_start = last_token_logits_only ? (width - 1) : 0;
  const int tail_channels = channels - start_channel;
  out->resize(static_cast<size_t>(num_rows) * static_cast<size_t>(tail_channels));
  const int start_slice = start_channel / 4;
  const int total_slices = (channels + 3) / 4;
  for (int r = 0; r < num_rows; ++r) {
    const int row = row_start + r;
    float* dst_row = out->data() + static_cast<size_t>(r) * static_cast<size_t>(tail_channels);
    for (int s = start_slice; s < total_slices; ++s) {
      const SrcT* p = src + (static_cast<size_t>(s) * static_cast<size_t>(width) + row) * 4;
      const int c0 = s * 4;
      for (int lane = 0; lane < 4; ++lane) {
        const int c = c0 + lane;
        if (c >= start_channel && c < channels) {
          dst_row[c - start_channel] = static_cast<float>(p[lane]);
        }
      }
    }
  }
}

absl::Status DownloadFloatOutput(MlDriftMetalEnvironment& env,
                                 const MetalTensor& tensor,
                                 bool last_token_logits_only,
                                 bool sample_argmax_only,
                                 ForwardOutputs* outputs) {
  // Shared-storage buffers are CPU-coherent once the GPU work completed.
  LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
  if (IsPackedRowTensor(tensor)) {
    // [W, C] logits in ML Drift's 4-channel slices.
    const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
    if (tensor.GetDataType() == ml_drift::DataType::kFloat32) {
      SelectGpuLogits(static_cast<const float*>(tensor.GetBufferPointer()),
                      GpuLogitsLayout::kChannelSlices, shape.w, shape.c,
                      last_token_logits_only, sample_argmax_only, outputs);
      return absl::OkStatus();
    }
    if (tensor.GetDataType() == ml_drift::DataType::kFloat16) {
      SelectGpuLogits(
          static_cast<const ml_drift::half*>(tensor.GetBufferPointer()),
          GpuLogitsLayout::kChannelSlices, shape.w, shape.c,
          last_token_logits_only, sample_argmax_only, outputs);
      return absl::OkStatus();
    }
  }
  // Any other layout: download through a descriptor, as row-major BHWC.
  ml_drift::TensorDescriptor desc;
  @autoreleasepool {
    LRT_TENSOR_RETURN_IF_ERROR(tensor.ToDescriptor(&desc, env.device()));
  }
  ml_drift::TensorFloat32 t;
  desc.DownloadData(&t);
  const int channels = t.shape.c;
  const int rows = t.shape.b * t.shape.h * t.shape.w;
  if (rows <= 0 || channels <= 0) {
    return absl::InternalError("Downloaded an empty logits tensor.");
  }
  if (!last_token_logits_only && !sample_argmax_only) {
    outputs->logits = std::move(t.data);
    return absl::OkStatus();
  }
  SelectGpuLogits(t.data.data(), GpuLogitsLayout::kRowMajor, rows, channels,
                  last_token_logits_only, sample_argmax_only, outputs);
  return absl::OkStatus();
}

std::optional<bool> GetEnvBool(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return std::nullopt;
  return absl::string_view(value) != "0";
}

using ml_drift_cache_internal::GetWeightCacheLoadMode;
using ml_drift_cache_internal::WeightCacheLoadMode;

bool IsQuantizedWeightType(ml_drift::DataType dtype) {
  return dtype == ml_drift::DataType::kInt2 || dtype == ml_drift::DataType::kUint2 ||
         dtype == ml_drift::DataType::kInt4 || dtype == ml_drift::DataType::kUint4 ||
         dtype == ml_drift::DataType::kInt8 || dtype == ml_drift::DataType::kUint8;
}

bool CheckedMulU64(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool IsValidMetalCachedWeightDescriptor(const ml_drift::TensorDescriptor& desc,
                                        const ml_drift::GpuInfo& gpu_info, size_t payload_bytes) {
  const ml_drift::DataType dtype = desc.GetDataType();
  bool texture_pixel_format_ok = false;
  switch (dtype) {
    case ml_drift::DataType::kFloat16:
    case ml_drift::DataType::kFloat32:
    case ml_drift::DataType::kBfloat16:
    case ml_drift::DataType::kUint8:
    case ml_drift::DataType::kInt8:
    case ml_drift::DataType::kUint16:
    case ml_drift::DataType::kInt16:
    case ml_drift::DataType::kUint32:
    case ml_drift::DataType::kInt32:
    case ml_drift::DataType::kBool:
      texture_pixel_format_ok = true;
      break;
    case ml_drift::DataType::kInt4:
    case ml_drift::DataType::kUint4:
    case ml_drift::DataType::kInt3:
    case ml_drift::DataType::kUint3:
    case ml_drift::DataType::kInt2:
    case ml_drift::DataType::kUint2:
    case ml_drift::DataType::kInt1:
    case ml_drift::DataType::kUint1:
      texture_pixel_format_ok = false;
      break;
    default:
      return false;
  }
  const ml_drift::TensorStorageType storage = desc.GetStorageType();
  switch (storage) {
    case ml_drift::TensorStorageType::kBuffer:
      break;
    case ml_drift::TensorStorageType::kImageBuffer:
    case ml_drift::TensorStorageType::kTexture2D:
    case ml_drift::TensorStorageType::kTexture3D:
    case ml_drift::TensorStorageType::kTextureArray:
    case ml_drift::TensorStorageType::kSingleTexture2D:
      if (!texture_pixel_format_ok) return false;
      break;
    default:
      return false;
  }
  const ml_drift::Layout layout = desc.GetLayout();
  const int layout_val = static_cast<int>(layout);
  if (layout_val < static_cast<int>(ml_drift::Layout::kScalar) ||
      layout_val > static_cast<int>(ml_drift::Layout::kHWD)) {
    return false;
  }
  const ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (shape.b <= 0 || shape.h <= 0 || shape.w <= 0 || shape.d <= 0 || shape.c <= 0) {
    return false;
  }
  if (storage == ml_drift::TensorStorageType::kSingleTexture2D && shape.c != 1 && shape.c != 2 &&
      shape.c != 4) {
    return false;
  }
  if (storage != ml_drift::TensorStorageType::kBuffer) {
    const int channels = (storage == ml_drift::TensorStorageType::kSingleTexture2D) ? shape.c : 4;
    if (ml_drift::metal::DataTypeToPixelFormat(dtype, channels, /*normalized=*/false) ==
        MTLPixelFormatInvalid) {
      return false;
    }
  }
  const uint64_t b = static_cast<uint64_t>(shape.b);
  const uint64_t h = static_cast<uint64_t>(shape.h);
  const uint64_t w = static_cast<uint64_t>(shape.w);
  const uint64_t d = static_cast<uint64_t>(shape.d);
  const uint64_t slices = (static_cast<uint64_t>(shape.c) + 3u) / 4u;
  // `TensorDescriptor::GetGpuResources` computes `w * h` and `w * h * b` in
  // signed 32-bit `int`.
  uint64_t wh_check = 0;
  uint64_t whb_check = 0;
  if (!CheckedMulU64(w, h, &wh_check) ||
      wh_check > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
      !CheckedMulU64(wh_check, b, &whb_check) ||
      whb_check > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    return false;
  }
  std::vector<uint64_t> checked_dims;
  if (layout == ml_drift::Layout::kLinear) {
    if (b != 1 || h != 1 || w != 1 || d != 1) return false;
    switch (storage) {
      case ml_drift::TensorStorageType::kBuffer:
      case ml_drift::TensorStorageType::kImageBuffer:
        checked_dims = {slices};
        break;
      case ml_drift::TensorStorageType::kTextureArray:
      case ml_drift::TensorStorageType::kTexture3D:
        checked_dims = {slices, 1u, 1u};
        break;
      case ml_drift::TensorStorageType::kTexture2D:
      case ml_drift::TensorStorageType::kSingleTexture2D:
        checked_dims = {slices, 1u};
        break;
      default:
        return false;
    }
  } else if (layout == ml_drift::Layout::kHW) {
    // `kHW` storage holds a single 4-channel slice per (w, h) element.
    if (b != 1 || d != 1 || shape.c > 4) return false;
    switch (storage) {
      case ml_drift::TensorStorageType::kBuffer:
      case ml_drift::TensorStorageType::kImageBuffer: {
        uint64_t wh = 0;
        if (!CheckedMulU64(w, h, &wh)) return false;
        checked_dims = {wh};
        break;
      }
      case ml_drift::TensorStorageType::kTextureArray:
      case ml_drift::TensorStorageType::kTexture3D:
        checked_dims = {w, h, 1u};
        break;
      case ml_drift::TensorStorageType::kTexture2D:
      case ml_drift::TensorStorageType::kSingleTexture2D:
        checked_dims = {w, h};
        break;
      default:
        return false;
    }
  } else {
    uint64_t wb = 0;
    uint64_t wbd = 0;
    if (!CheckedMulU64(w, b, &wb) || !CheckedMulU64(wb, d, &wbd)) return false;
    switch (storage) {
      case ml_drift::TensorStorageType::kBuffer:
      case ml_drift::TensorStorageType::kImageBuffer: {
        uint64_t wbdh = 0;
        uint64_t total = 0;
        if (!CheckedMulU64(wbd, h, &wbdh) || !CheckedMulU64(wbdh, slices, &total)) {
          return false;
        }
        checked_dims = {total};
        break;
      }
      case ml_drift::TensorStorageType::kTextureArray:
      case ml_drift::TensorStorageType::kTexture3D: {
        uint64_t ds = 0;
        if (!CheckedMulU64(d, slices, &ds)) return false;
        checked_dims = {wb, h, ds};
        break;
      }
      case ml_drift::TensorStorageType::kTexture2D:
        if (desc.IsCC4Layout()) {
          uint64_t wbdh = 0;
          if (!CheckedMulU64(wbd, h, &wbdh)) return false;
          checked_dims = {slices, wbdh};
        } else {
          uint64_t hs = 0;
          if (!CheckedMulU64(h, slices, &hs)) return false;
          checked_dims = {wbd, hs};
        }
        break;
      case ml_drift::TensorStorageType::kSingleTexture2D:
        checked_dims = {wbd, h};
        break;
      default:
        return false;
    }
  }
  if (desc.GetStorageDims() != checked_dims) return false;
  if (storage != ml_drift::TensorStorageType::kBuffer) {
    for (uint64_t dim : checked_dims) {
      if (dim == 0 || dim > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return false;
      }
    }
  }
  uint64_t total_elems = 1;
  for (uint64_t dim : checked_dims) {
    if (!CheckedMulU64(total_elems, dim, &total_elems)) return false;
  }
  const uint64_t elem_size = storage == ml_drift::TensorStorageType::kSingleTexture2D
                                 ? static_cast<uint64_t>(shape.c)
                                 : 4u;
  const uint64_t dtype_bytes = static_cast<uint64_t>(ml_drift::SizeOf(dtype));
  uint64_t elem_bytes = 0;
  uint64_t checked_bytes = 0;
  if (!CheckedMulU64(elem_size, dtype_bytes, &elem_bytes) ||
      !CheckedMulU64(total_elems, elem_bytes, &checked_bytes) || checked_bytes == 0 ||
      checked_bytes > std::numeric_limits<size_t>::max()) {
    return false;
  }
  // Also guard `GetSizeInBytesForShape(shape)` inside `CanCreateTensorWithShape`.
  const uint64_t aligned_c = storage == ml_drift::TensorStorageType::kSingleTexture2D
                                 ? static_cast<uint64_t>(shape.c)
                                 : slices * 4u;
  uint64_t shape_bytes = aligned_c;
  for (uint64_t factor : {b, w, h, d, dtype_bytes}) {
    if (!CheckedMulU64(shape_bytes, factor, &shape_bytes)) return false;
  }
  if (desc.GetMemorySizeInBytes() != checked_bytes) return false;
  // `GetSizeInBytesForShape` aligns `shape.c` up to a multiple of 4 in `int`.
  if (storage != ml_drift::TensorStorageType::kSingleTexture2D &&
      shape.c > std::numeric_limits<int>::max() - 3) {
    return false;
  }
  if (!desc.CanCreateTensorWithShape(gpu_info, shape).ok()) return false;
  return payload_bytes >= static_cast<size_t>(checked_bytes);
}

}  // namespace

struct MlDriftDeviceState {
  ~MlDriftDeviceState() {
    @autoreleasepool {
      if (env.initialized()) {
        env.WaitForCompletion().IgnoreError();
      }
      shared_weights.tensors.clear();
      shared_weights.zero_copy_owners.clear();
      shared_weights.host_data.clear();
      argmax_buffer = nil;
      strided_copy = StridedCopyKernel();
      recurrent_states.clear();
      conv_states.clear();
      value_caches.clear();
      key_caches.clear();
    }
  }

  // Declared first so that it is destroyed after every tensor below.
  MlDriftMetalEnvironment env;
  bool env_initialized = false;
  ml_drift::CalculationsPrecision precision =
      ml_drift::CalculationsPrecision::kF32;
  int max_seq_len = 0;
  int num_layers = 0;
  bool performance_reporting = false;
  bool allow_8bit_convs = false;
  // Latched once per `MlDriftDeviceState` so `MaybeOpenWeightCache()` and every
  // `MetalRunner` agree even if iOS available memory changes between calls.
  mutable std::optional<bool> latched_use_8bit_convs;
  bool conv_recurrent_allocated = false;
  std::vector<MetalTensor> key_caches;
  std::vector<MetalTensor> value_caches;
  std::vector<MetalTensor> conv_states;
  std::vector<MetalTensor> recurrent_states;
  StridedCopyKernel strided_copy;
  static constexpr int kDefaultArgMaxRows = 64;
  id<MTLBuffer> argmax_buffer = nil;
  int argmax_buffer_rows = 0;
  MetalRunner::SharedWeightsCache shared_weights;

  // Persistent weight cache (`MlDriftBackendOptions::weight_cache_path`), as
  // in the OpenCL backend: the first run writes the packed weights of its
  // passes, later runs map them and skip packing (and, through
  // `MlDriftHasPreloadedWeight`, reading the checkpoint weights).
  std::string weight_cache_path;
  std::string weight_cache_model_token;
  uint64_t weight_cache_id = 0;
  bool weight_cache_verify_all = false;
  bool weight_cache_zero_copy = false;
  bool weight_cache_streamed = false;
  bool weight_cache_opened = false;
  bool weight_cache_writable = true;
  // Building: receives the packed weights of the first compiled pass.
  std::unique_ptr<PersistentWeightCache> weight_cache;
  // Pipelined background writer for cold zero-copy `.mdwc` streaming: moves
  // packed descriptors out of `on_pack_move` into a bounded FIFO so weight
  // packing overlaps disk writes and CRC32C without inflating peak RSS.
  class AsyncWeightCacheWriter {
   public:
#if TARGET_OS_IOS
    static constexpr size_t kMaxQueuedBytes = 32ULL << 20;
#else
    static constexpr size_t kMaxQueuedBytes = 64ULL << 20;
#endif

    // Fallible factory: returns `nullptr` if thread creation fails (e.g.
    // `EAGAIN`/`ENOMEM` under iOS/macOS resource pressure) so the caller can
    // fall back to synchronous `PersistentWeightCache::Insert()`.
    static std::unique_ptr<AsyncWeightCacheWriter> Create(PersistentWeightCache* cache) {
      std::unique_ptr<AsyncWeightCacheWriter> writer(new AsyncWeightCacheWriter(cache));
      const int rc = pthread_create(&writer->thread_, /*attr=*/nullptr, &ThreadEntry, writer.get());
      if (rc != 0) {
        return nullptr;
      }
      writer->thread_started_ = true;
      return writer;
    }

    ~AsyncWeightCacheWriter() { Abort(); }

    AsyncWeightCacheWriter(const AsyncWeightCacheWriter&) = delete;
    AsyncWeightCacheWriter& operator=(const AsyncWeightCacheWriter&) = delete;

    bool Enqueue(std::string name, ml_drift::TensorDescriptor& desc) {
      const size_t bytes = desc.GetData().size();
      absl::MutexLock lock(mu_);
      while (status_.ok() && !stop_ && queued_bytes_ > 0 &&
             queued_bytes_ + bytes > kMaxQueuedBytes) {
        cv_space_.Wait(&mu_);
      }
      if (!status_.ok() || stop_) return false;
      queued_bytes_ += bytes;
      queue_.push_back(Item{std::move(name), std::move(desc), bytes});
      cv_item_.Signal();
      if (bytes > kMaxQueuedBytes) {
        // Wait until an oversized tensor is persisted and released, so the
        // producer doesn't allocate its next batch while it's still resident.
        while (status_.ok() && !stop_ && queued_bytes_ > 0) {
          cv_space_.Wait(&mu_);
        }
      }
      return true;
    }

    absl::Status Drain() {
      {
        absl::MutexLock lock(mu_);
        stop_ = true;
        cv_item_.Signal();
        cv_space_.SignalAll();
      }
      JoinThread();
      absl::MutexLock lock(mu_);
      return status_;
    }

    void Abort() {
      {
        absl::MutexLock lock(mu_);
        stop_ = true;
        aborted_ = true;
        queue_.clear();
        queued_bytes_ = 0;
        cv_item_.Signal();
        cv_space_.SignalAll();
      }
      JoinThread();
    }

   private:
    explicit AsyncWeightCacheWriter(PersistentWeightCache* cache) : cache_(cache) {}

    struct Item {
      std::string name;
      ml_drift::TensorDescriptor desc;
      size_t bytes = 0;
    };

    static void* ThreadEntry(void* arg) {
      static_cast<AsyncWeightCacheWriter*>(arg)->Run();
      return nullptr;
    }

    void JoinThread() {
      if (thread_started_) {
        (void)pthread_join(thread_, /*retval=*/nullptr);
        thread_started_ = false;
      }
    }

    void Run() {
      while (true) {
        Item item;
        {
          absl::MutexLock lock(mu_);
          while (queue_.empty() && !stop_) {
            cv_item_.Wait(&mu_);
          }
          if (aborted_ || (queue_.empty() && stop_)) break;
          item = std::move(queue_.front());
          queue_.pop_front();
        }
        absl::Status s;
#if defined(__cpp_exceptions)
        try {
          s = cache_->Insert(item.name, item.desc);
        } catch (const std::exception& e) {
          s = absl::InternalError(e.what());
        } catch (...) {
          s = absl::InternalError("Unknown exception in AsyncWeightCacheWriter");
        }
#else
        s = cache_->Insert(item.name, item.desc);
#endif
        // Release heap bytes before waking the producer so active plus queued
        // weight bytes stay bounded to `kMaxQueuedBytes` (or one oversized
        // tensor).
        item.desc = ml_drift::TensorDescriptor();
        released_bytes_since_trim_ += item.bytes;
        if (released_bytes_since_trim_ >= (256ULL << 20)) {
          released_bytes_since_trim_ = 0;
          ReleaseAppleMallocPressure();
        }
        {
          absl::MutexLock lock(mu_);
          if (queued_bytes_ >= item.bytes) {
            queued_bytes_ -= item.bytes;
          } else {
            queued_bytes_ = 0;
          }
          if (!s.ok() && status_.ok()) {
            status_ = std::move(s);
            queue_.clear();
            queued_bytes_ = 0;
          }
          cv_space_.Signal();
        }
      }
    }

    PersistentWeightCache* cache_ = nullptr;
    absl::Mutex mu_;
    absl::CondVar cv_item_;
    absl::CondVar cv_space_;
    std::deque<Item> queue_ ABSL_GUARDED_BY(mu_);
    size_t queued_bytes_ ABSL_GUARDED_BY(mu_) = 0;
    size_t released_bytes_since_trim_ = 0;
    bool stop_ ABSL_GUARDED_BY(mu_) = false;
    bool aborted_ ABSL_GUARDED_BY(mu_) = false;
    absl::Status status_ ABSL_GUARDED_BY(mu_);
    pthread_t thread_{};
    bool thread_started_ = false;
  };
  std::unique_ptr<AsyncWeightCacheWriter> async_weight_writer;
  absl::Status weight_cache_status;
  // Names already written to `weight_cache_path`; new shared weights of later
  // passes are staged in `pending_weight_cache_uploads` and appended at the
  // end of their compilation.
  absl::flat_hash_set<std::string> persisted_weight_names;
  absl::flat_hash_set<std::string> streamed_weight_names;
  absl::flat_hash_set<std::string> preloaded_exact_names;
  absl::flat_hash_set<std::string> preloaded_fused_component_names;
  bool allow_preloaded_fused_stubs = true;
  std::vector<std::pair<std::string, ml_drift::TensorDescriptor>> pending_weight_cache_uploads;

  // Metadata stubs (bufferless for GPU-resident weights, or retaining <= 64 KB
  // host buffers for 1-D norms / scalars) keyed by `TensorMapping` model name,
  // so that passes 2..N reuse the GPU weights without reading the checkpoint
  // again.
  struct CachedWeightStub {
    std::string tensor_name;
    Type type = Type::kFP32;
    Shape shape;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<Quantization> quantization;

    TensorHandle Materialize() const {
      return TensorHandle(TensorInit{
          .name = tensor_name,
          .type = type,
          .shape = shape,
          .buffer = buffer,
          .quantization = quantization,
      });
    }
  };
  const ::litert::tensor::examples::TensorMapping* stub_cache_source = nullptr;
  absl::flat_hash_map<std::string, CachedWeightStub> cached_weight_stubs;
  // Stubs for weights that only appear inside `+`-joined fused projections in
  // `shared_weights.descriptors`; only served on non-`kv_only_prefix` passes.
  absl::flat_hash_map<std::string, CachedWeightStub> cached_fused_component_stubs;

  void SetWeightCacheOnUpload() {
    if (weight_cache_path.empty() || !weight_cache_writable) return;
    shared_weights.on_upload = [this](const std::string& name,
                                      const ml_drift::TensorDescriptor& desc) {
      if (persisted_weight_names.contains(name)) return;
      if (weight_cache != nullptr) {
        if (!weight_cache_status.ok()) return;
        if (async_weight_writer != nullptr) {
          ml_drift::TensorDescriptor copy = desc;
          if (!async_weight_writer->Enqueue(name, copy)) {
            weight_cache_status = async_weight_writer->Drain();
            async_weight_writer.reset();
            return;
          }
          persisted_weight_names.insert(name);
          return;
        }
        weight_cache_status = weight_cache->Insert(name, desc);
        if (weight_cache_status.ok()) persisted_weight_names.insert(name);
        return;
      }
      if (weight_cache_writable) {
        pending_weight_cache_uploads.emplace_back(name, desc);
      }
    };
  }

  // Opens `weight_cache_path` once: pre-populates `shared_weights` from a
  // valid cache, or starts writing one from the next pass's packed weights.
  void MaybeOpenWeightCache() {
    if (weight_cache_opened) return;
    weight_cache_opened = true;
    if (weight_cache_path.empty()) return;
    if (weight_cache_model_token.empty()) {
      ABSL_LOG(WARNING) << "GPU weight cache '" << weight_cache_path
                        << "' disabled: missing weight_cache_model_token";
      weight_cache_writable = false;
      return;
    }
    const absl::Time start = absl::Now();
    const ml_drift::GpuInfo& gpu_info = env.GetInfo();
    std::string device_name;
    std::string os_version;
    @autoreleasepool {
      if (NSString* name = env.device().name; name != nil) {
        device_name = [name UTF8String];
      }
      // The Metal compiler and driver ship with the OS.
      if (NSString* os = [[NSProcessInfo processInfo] operatingSystemVersionString]; os != nil) {
        os_version = [os UTF8String];
      }
    }
    const std::string gpu_key =
        absl::StrCat("metal|", device_name, "|", os_version,
                     "|family=", static_cast<int>(gpu_info.apple_info.gpu_family),
                     "|msl=", static_cast<int>(gpu_info.metal_info.language_version),
                     "|cu=", gpu_info.GetComputeUnitsCount());
    // Everything else that selects packed layouts.
    const std::string options_prefix =
        absl::StrCat("precision=", static_cast<int>(precision), " storage=",
                     static_cast<int>(MlDriftMetalBackend::GetStorageTypeForBuilder(
                         env, /*env_initialized=*/true)),
                     " int8_convs=");
    const bool deterministic_8bit = Use8BitConvsDeterministic();
    const bool effective_8bit = Use8BitConvs();
    const WeightCacheLoadMode mode = GetWeightCacheLoadMode(gpu_info);
    weight_cache_verify_all = mode.verify_all_bytes;
    weight_cache_zero_copy = mode.zero_copy;
    bool read_only_reuse = false;
    absl::StatusOr<std::unique_ptr<PersistentWeightCache>> cache;
    // On iOS, if transient memory headroom disabled 8-bit convs on a device
    // that normally enables them, try reusing an existing `int8_convs=1` cache
    // read-only first: packed weight layouts are identical and `.sum_i` entries
    // are ignored when `allow_8bit_convs_` is false, avoiding a cold repack
    // right when Jetsam headroom is tightest.
    if (!effective_8bit && deterministic_8bit) {
      const uint64_t id_8bit =
          WeightCacheIdentifier(weight_cache_model_token, gpu_key, absl::StrCat(options_prefix, 1));
      absl::StatusOr<std::unique_ptr<PersistentWeightCache>> reused = PersistentWeightCache::Open(
          weight_cache_path, id_8bit,
          {.map_data = mode.map_data,
           .verify_all_bytes = mode.verify_all_bytes,
           .load_only = true});
      if (reused.ok() && (*reused)->loaded()) {
        weight_cache_id = id_8bit;
        read_only_reuse = true;
        cache = std::move(reused);
      } else if (absl::IsPermissionDenied(reused.status())) {
        // Don't probe a rejected path again.
        ABSL_LOG(WARNING) << "GPU weight cache disabled: " << reused.status().message();
        weight_cache_writable = false;
        return;
      }
    }
    if (!read_only_reuse) {
      weight_cache_id = WeightCacheIdentifier(weight_cache_model_token, gpu_key,
                                              absl::StrCat(options_prefix, effective_8bit));
      cache = PersistentWeightCache::Open(
          weight_cache_path, weight_cache_id,
          {.map_data = mode.map_data, .verify_all_bytes = mode.verify_all_bytes});
    }
    if (!cache.ok()) {
      ABSL_LOG(WARNING) << "GPU weight cache disabled: " << cache.status().message();
      weight_cache_writable = false;
      return;
    }
    while ((*cache)->loaded()) {
      auto loaded_descs = (*cache)->ReleaseDescriptors();
      auto loaded_mapped = (*cache)->ReleaseMappedWeights();
      bool all_valid = true;
      for (const auto& [name, desc] : loaded_descs) {
        if (!IsValidMetalCachedWeightDescriptor(desc, gpu_info, desc.GetData().size())) {
          ABSL_LOG(WARNING) << "GPU weight cache '" << weight_cache_path
                            << "' rejected invalid descriptor for '" << name << "'";
          all_valid = false;
          break;
        }
      }
      if (all_valid) {
        for (const auto& [name, weight] : loaded_mapped) {
          if (!IsValidMetalCachedWeightDescriptor(weight.desc, gpu_info, weight.data.size())) {
            ABSL_LOG(WARNING) << "GPU weight cache '" << weight_cache_path
                              << "' rejected invalid mapped descriptor for '" << name << "'";
            all_valid = false;
            break;
          }
        }
      }
      if (!all_valid) {
        loaded_descs.clear();
        loaded_mapped.clear();
        (*cache).reset();
        if (!read_only_reuse) {
          // Rebuild without unlinking by path: the new build atomically
          // replaces the rejected file when it finishes.
          cache = PersistentWeightCache::Open(
              weight_cache_path, weight_cache_id,
              {.map_data = mode.map_data,
               .verify_all_bytes = mode.verify_all_bytes,
               .force_rebuild = true});
        }
        if (read_only_reuse || !cache.ok() || *cache == nullptr || (*cache)->loaded()) {
          weight_cache_writable = false;
          return;
        }
        break;
      }
      size_t inserted = 0;
      for (auto& [name, desc] : loaded_descs) {
        persisted_weight_names.insert(name);
        inserted += shared_weights.descriptors.try_emplace(name, std::move(desc)).second;
      }
      for (auto& [name, weight] : loaded_mapped) {
        persisted_weight_names.insert(name);
        if (!shared_weights.descriptors.try_emplace(name, std::move(weight.desc)).second) {
          continue;
        }
        shared_weights.host_data.insert_or_assign(
            name, MetalRunner::SharedWeightsCache::HostData{.data = weight.data,
                                                            .owner = std::move(weight.mapping),
                                                            .owns_enclosing_pages = true});
        ++inserted;
      }
      if (read_only_reuse) {
        weight_cache_writable = false;
      }
      shared_weights.zero_copy_host_data = mode.zero_copy;
      preloaded_exact_names.clear();
      preloaded_fused_component_names.clear();
      const ml_drift::DataType expected_scale_type =
          ml_drift::DeduceDataTypeFromPrecision(precision);
      for (const std::string& name : persisted_weight_names) {
        if (absl::EndsWith(name, ".sum_i")) {
          continue;
        }
        auto record_preloaded = [&](absl::string_view logical_name) {
          preloaded_exact_names.emplace(logical_name);
          if (absl::StrContains(logical_name, '+')) {
            for (absl::string_view part : absl::StrSplit(logical_name, '+')) {
              if (!part.empty() &&
                  !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
                preloaded_fused_component_names.emplace(part);
              }
            }
          }
        };
        if (absl::StrContains(name, ':')) {
          auto moe = ml_drift_cache_internal::ExtractCompleteMoeWeightBaseName(
              name, expected_scale_type, [&](absl::string_view k) {
                return persisted_weight_names.contains(k);
              });
          if (!moe.has_value()) continue;
          const auto desc_it = shared_weights.descriptors.find(name);
          if (desc_it == shared_weights.descriptors.end()) continue;
          if (!moe->is_quantized) {
            size_t payload_bytes = desc_it->second.GetData().size();
            if (payload_bytes == 0) {
              if (const auto host_it = shared_weights.host_data.find(name);
                  host_it != shared_weights.host_data.end()) {
                payload_bytes = host_it->second.data.size();
              }
            }
            if (payload_bytes < 65536) continue;
          }
          record_preloaded(moe->base_name);
          continue;
        }
        const auto desc_it = shared_weights.descriptors.find(name);
        if (desc_it == shared_weights.descriptors.end()) continue;
        const ml_drift::DataType dtype = desc_it->second.GetDataType();
        const bool is_quantized_weight =
            IsQuantizedWeightType(dtype) ||
            (desc_it->second.GetStorageType() == ml_drift::TensorStorageType::kTexture2D &&
             (dtype == ml_drift::DataType::kUint16 || dtype == ml_drift::DataType::kUint32));
        // FP16 runs persist subnormal FP16 scales promoted to FP32 as `:scale:<kFloat32>`.
        const auto has_scale = [&](ml_drift::DataType scale_type) {
          return persisted_weight_names.contains(
              absl::StrCat(name, ":scale:", static_cast<int>(scale_type)));
        };
        if (is_quantized_weight && !has_scale(expected_scale_type) &&
            !(expected_scale_type == ml_drift::DataType::kFloat16 &&
              has_scale(ml_drift::DataType::kFloat32))) {
          continue;
        }
        if (is_quantized_weight &&
            IsMissingCachedZpAdd(name, [&](const std::string& key) {
              return persisted_weight_names.contains(key);
            })) {
          continue;
        }
        size_t payload_bytes = desc_it->second.GetData().size();
        if (payload_bytes == 0) {
          if (const auto host_it = shared_weights.host_data.find(name);
              host_it != shared_weights.host_data.end()) {
            payload_bytes = host_it->second.data.size();
          }
        }
        // Only stub quantized or large (>= 64 KiB) matrix weights; tiny 1-D
        // norms and scalar multipliers keep their host buffers so that
        // scalar-constant fusion and norm hooks match a cold start.
        if (!is_quantized_weight && payload_bytes < 65536) {
          continue;
        }
        record_preloaded(name);
      }
      for (const std::string& exact : preloaded_exact_names) {
        absl::string_view base = exact;
        if (absl::ConsumeSuffix(&base, ".gate") &&
            preloaded_exact_names.contains(absl::StrCat(base, ".up"))) {
          preloaded_fused_component_names.emplace(base);
        }
      }
      // Keep `on_upload` set so that later passes that pack new shared
      // weights append them to the file.
      SetWeightCacheOnUpload();
      ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE loaded " << inserted << " weights ("
                     << static_cast<double>((*cache)->data_bytes()) / (1 << 20) << " MB) from '"
                     << weight_cache_path << "' in "
                     << absl::ToDoubleMilliseconds(absl::Now() - start)
                     << " ms (mmap=" << mode.map_data << " zero_copy=" << mode.zero_copy
                     << " verify_all=" << mode.verify_all_bytes << ") " << MetalMemoryString();
      return;
    }
    weight_cache = *std::move(cache);
    weight_cache_status = absl::OkStatus();
    SetWeightCacheOnUpload();
    if (weight_cache_zero_copy) {
      // Stream packed weights straight into the cache file during `Prepare()`
      // via a bounded async writer thread and drop their heap bytes
      // immediately; `FlushBuiltWeightCacheForZeroCopy` drains, finishes, and
      // memory-maps the file before `BuildModel()` so cold runs also bind GPU
      // weight tensors via `newBufferWithBytesNoCopy`.
      // Persist the very first weight synchronously before starting the async
      // writer so an immediate cache-write failure (e.g. ENOSPC) preserves
      // `desc` and leaves `weight_cache_streamed == false` for the non-fatal
      // in-RAM fallback in `FlushBuiltWeightCacheForZeroCopy()`.
      shared_weights.on_pack_move = [this](const std::string& name,
                                           ml_drift::TensorDescriptor& desc) {
        if (weight_cache == nullptr || !weight_cache_status.ok() ||
            persisted_weight_names.contains(name)) {
          return false;
        }
        if (!weight_cache_streamed) {
          weight_cache_status = weight_cache->Insert(name, desc);
          if (!weight_cache_status.ok()) return false;
          async_weight_writer = AsyncWeightCacheWriter::Create(weight_cache.get());
          persisted_weight_names.insert(name);
          streamed_weight_names.insert(name);
          weight_cache_streamed = true;
          return true;
        }
        if (async_weight_writer == nullptr) {
          // Thread creation failed under resource pressure; fall back to
          // synchronous writes while still dropping host bytes immediately.
          weight_cache_status = weight_cache->Insert(name, desc);
          if (!weight_cache_status.ok()) return false;
          desc = ml_drift::TensorDescriptor();
          persisted_weight_names.insert(name);
          streamed_weight_names.insert(name);
          return true;
        }
        if (!async_weight_writer->Enqueue(name, desc)) {
          weight_cache_status = async_weight_writer->Drain();
          async_weight_writer.reset();
          return false;
        }
        persisted_weight_names.insert(name);
        streamed_weight_names.insert(name);
        return true;
      };
    }
  }

  // On a cold zero-copy build, writes any remaining packed descriptors added
  // during `Prepare()` (e.g. scales / norms) to `weight_cache`, finishes the
  // `.mdwc` file, and reopens it memory-mapped into `shared_weights.host_data`
  // so `BuildModel()` creates zero-copy Metal buffers without a heap copy.
  absl::Status FlushBuiltWeightCacheForZeroCopy(absl::Duration build_time) {
    shared_weights.on_pack = nullptr;
    shared_weights.on_pack_move = nullptr;
    if (async_weight_writer != nullptr) {
      absl::Status async_status = async_weight_writer->Drain();
      async_weight_writer.reset();
      if (weight_cache_status.ok() && !async_status.ok()) {
        weight_cache_status = std::move(async_status);
      }
    }
    if (weight_cache == nullptr || !weight_cache_zero_copy) {
      return absl::OkStatus();
    }
    if (!weight_cache_status.ok()) {
      if (weight_cache_streamed) return weight_cache_status;
      ABSL_LOG(WARNING) << "Not writing the GPU weight cache '" << weight_cache_path
                        << "': " << weight_cache_status.message();
      weight_cache.reset();
      weight_cache_writable = false;
      shared_weights.on_upload = nullptr;
      return absl::OkStatus();
    }
    for (auto& [name, desc] : shared_weights.descriptors) {
      if (desc.GetData().empty() || persisted_weight_names.contains(name) ||
          shared_weights.tensors.contains(name)) {
        continue;
      }
      weight_cache_status = weight_cache->Insert(name, desc);
      if (!weight_cache_status.ok()) break;
      persisted_weight_names.insert(name);
      streamed_weight_names.insert(name);
      weight_cache_streamed = true;
      ml_drift::TensorDescriptor dataless;
      desc.CopyWithoutData(&dataless);
      desc = std::move(dataless);
    }
    if (weight_cache_status.ok() && weight_cache->num_entries() == 0) {
      // Weightless graph; let `MaybeFinishWeightCache` handle cleanup.
      return absl::OkStatus();
    }
    const absl::Time finish_start = absl::Now();
    if (weight_cache_status.ok()) {
      weight_cache_status = weight_cache->Finish();
    }
    if (!weight_cache_status.ok()) {
      if (weight_cache_streamed) return weight_cache_status;
      ABSL_LOG(WARNING) << "Not writing the GPU weight cache '" << weight_cache_path
                        << "': " << weight_cache_status.message();
      persisted_weight_names.clear();
      weight_cache.reset();
      weight_cache_writable = false;
      shared_weights.on_upload = nullptr;
      return absl::OkStatus();
    }
    const size_t num_entries = weight_cache->num_entries();
    const size_t data_bytes = weight_cache->data_bytes();
    ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE wrote " << num_entries << " weights ("
                   << static_cast<double>(data_bytes) / (1 << 20) << " MB) to '"
                   << weight_cache_path << "' (build pass "
                   << absl::ToDoubleMilliseconds(build_time) << " ms, finish "
                   << absl::ToDoubleMilliseconds(absl::Now() - finish_start) << " ms) "
                   << MetalMemoryString();
    weight_cache.reset();
    pending_weight_cache_uploads.clear();
    pending_weight_cache_uploads.shrink_to_fit();
    ReleaseAppleMallocPressure();

    const absl::Time map_start = absl::Now();
    absl::StatusOr<std::unique_ptr<PersistentWeightCache>> mapped = PersistentWeightCache::Open(
        weight_cache_path, weight_cache_id, {.map_data = true, .verify_all_bytes = false});
    if (!mapped.ok()) return mapped.status();
    if (!(*mapped)->loaded()) {
      return absl::InternalError(absl::StrCat("Failed to reopen freshly written weight cache '",
                                              weight_cache_path, "' for zero-copy mapping"));
    }
    size_t mapped_count = 0;
    for (auto& [name, weight] : (*mapped)->ReleaseMappedWeights()) {
      if (shared_weights.tensors.contains(name)) continue;
      shared_weights.host_data.insert_or_assign(
          name, MetalRunner::SharedWeightsCache::HostData{.data = weight.data,
                                                          .owner = std::move(weight.mapping),
                                                          .owns_enclosing_pages = true});
      ++mapped_count;
    }
    shared_weights.zero_copy_host_data = true;
    streamed_weight_names.clear();
    weight_cache_streamed = false;
    ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE mapped " << mapped_count << " freshly cached weights ("
                   << static_cast<double>((*mapped)->data_bytes()) / (1 << 20) << " MB) in "
                   << absl::ToDoubleMilliseconds(absl::Now() - map_start) << " ms "
                   << MetalMemoryString();
    return absl::OkStatus();
  }

  // Aborts an in-progress cache build or append (e.g. when a compilation
  // fails before `MaybeFinishWeightCache`): clears `shared_weights.on_upload`
  // and `on_pack`, removes any streamed dataless descriptors, and discards the
  // staged uploads or temporary file.
  void AbortWeightCache() {
    shared_weights.on_upload = nullptr;
    shared_weights.on_pack = nullptr;
    shared_weights.on_pack_move = nullptr;
    if (async_weight_writer != nullptr) {
      async_weight_writer->Abort();
      async_weight_writer.reset();
    }
    if (!streamed_weight_names.empty()) {
      for (const std::string& name : streamed_weight_names) {
        shared_weights.descriptors.erase(name);
      }
      // Drop any bufferless stubs committed during `CompileBatch()`'s prepare
      // phase before the streamed descriptors were backed by an mmap, so a
      // subsequent compile reloads host weights instead of hitting missing
      // shared descriptors.
      cached_weight_stubs.clear();
      cached_fused_component_stubs.clear();
      stub_cache_source = nullptr;
      streamed_weight_names.clear();
    }
    weight_cache_streamed = false;
    if (weight_cache != nullptr) {
      persisted_weight_names.clear();
      preloaded_exact_names.clear();
      preloaded_fused_component_names.clear();
      weight_cache.reset();
    }
    weight_cache_writable = false;
    weight_cache_status = absl::OkStatus();
    pending_weight_cache_uploads.clear();
    pending_weight_cache_uploads.shrink_to_fit();
    ReleaseAppleMallocPressure();
  }

  // Finishes the cache started by `MaybeOpenWeightCache` after the first
  // compiled pass, or appends the weights uploaded by later passes.
  void MaybeFinishWeightCache(absl::Duration insert_time) {
    if (weight_cache != nullptr) {
      const absl::Time start = absl::Now();
      absl::Status status = weight_cache_status;
      if (status.ok() && weight_cache->num_entries() == 0) {
        status = absl::NotFoundError("no packed weights");
      }
      if (status.ok()) status = weight_cache->Finish();
      if (status.ok()) {
        ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE wrote " << weight_cache->num_entries() << " weights ("
                       << static_cast<double>(weight_cache->data_bytes()) / (1 << 20) << " MB) to '"
                       << weight_cache_path << "' (build pass "
                       << absl::ToDoubleMilliseconds(insert_time) << " ms, finish "
                       << absl::ToDoubleMilliseconds(absl::Now() - start) << " ms) "
                       << MetalMemoryString();
      } else {
        persisted_weight_names.clear();
        weight_cache_writable = false;
        shared_weights.on_upload = nullptr;
        ABSL_LOG(WARNING) << "Not writing the GPU weight cache '" << weight_cache_path
                          << "': " << status.message();
      }
      weight_cache.reset();
      pending_weight_cache_uploads.clear();
      pending_weight_cache_uploads.shrink_to_fit();
      ReleaseAppleMallocPressure();
      return;
    }
    if (pending_weight_cache_uploads.empty()) return;
    const absl::Time start = absl::Now();
    size_t added_bytes = 0;
    for (const auto& [name, desc] : pending_weight_cache_uploads) {
      added_bytes += desc.GetData().size();
    }
    // `Append()` renames a new file over `weight_cache_path` while
    // `shared_weights.zero_copy_owners` may still map the previous one: the
    // unlinked file stays allocated until the process exits.
    const absl::Status status = PersistentWeightCache::Append(
        weight_cache_path, weight_cache_id, pending_weight_cache_uploads, weight_cache_verify_all);
    if (status.ok()) {
      for (const auto& [name, desc] : pending_weight_cache_uploads) {
        persisted_weight_names.insert(name);
      }
      ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE appended " << pending_weight_cache_uploads.size()
                     << " weights (" << static_cast<double>(added_bytes) / (1 << 20) << " MB) to '"
                     << weight_cache_path << "' in "
                     << absl::ToDoubleMilliseconds(absl::Now() - start) << " ms "
                     << MetalMemoryString();
    } else {
      weight_cache_writable = false;
      shared_weights.on_upload = nullptr;
      ABSL_LOG(WARNING) << "Not updating the GPU weight cache '" << weight_cache_path
                        << "': " << status.message();
    }
    weight_cache_status = absl::OkStatus();
    pending_weight_cache_uploads.clear();
    pending_weight_cache_uploads.shrink_to_fit();
    ReleaseAppleMallocPressure();
  }
  absl::Status EnsureArgMaxBufferRows(int num_rows) {
    if (num_rows <= argmax_buffer_rows && argmax_buffer != nil) {
      return absl::OkStatus();
    }
    const int alloc_rows = std::max(num_rows, kDefaultArgMaxRows);
    @autoreleasepool {
      id<MTLBuffer> new_buffer =
          [env.device() newBufferWithLength:static_cast<size_t>(alloc_rows) * sizeof(int32_t)
                                    options:MTLResourceStorageModeShared];
      if (new_buffer == nil) {
        return absl::InternalError("Failed to allocate Metal argmax buffer");
      }
      if (argmax_buffer != nil) {
        env.UnregisterMetalBuffer(argmax_buffer);
      }
      argmax_buffer = new_buffer;
      argmax_buffer_rows = alloc_rows;
      env.RegisterMetalBuffer(argmax_buffer);
      env.CommitResidencySet();
    }
    return absl::OkStatus();
  }

  absl::Status EnsureEnv() {
    if (env_initialized) return absl::OkStatus();
    LRT_TENSOR_RETURN_IF_ERROR(MlDriftMetalBackend::InitEnvironment(&env));
    LRT_TENSOR_RETURN_IF_ERROR(strided_copy.Init(env.device()));
    LRT_TENSOR_RETURN_IF_ERROR(EnsureArgMaxBufferRows(kDefaultArgMaxRows));
    // Metal always supports FP16 storage and arithmetic, so `precision` is
    // kept as requested.
    env_initialized = true;
    return absl::OkStatus();
  }

  // Deterministic hardware + config/env check for 8-bit Metal convs (excludes
  // transient iOS `os_proc_available_memory()` headroom so cache keys remain
  // stable across launches).
  bool Use8BitConvsDeterministic() const {
    if (Allow8BitConvsFromEnv()) return true;
    const char* e = std::getenv("LRT_METAL_8BIT_CONVS");
    bool force = false;
    if (e != nullptr && e[0] != '\0') {
      const std::string_view sv(e);
      if (sv == "0") return false;
      force = (sv == "force");
      if (!force && sv != "1" && sv != "auto") return false;
    } else if (!allow_8bit_convs) {
      return false;
    }
    const ml_drift::GpuInfo& gi = env.GetInfo();
    if (!(gi.IsApple() && gi.apple_info.gpu_family >= ml_drift::AppleInfo::Family::kApple10 &&
          gi.metal_info.IsMslVersionEqualOrHigher(4, 0))) {
      return false;
    }
    const uint64_t phys_mb = [NSProcessInfo processInfo].physicalMemory >> 20;
    if (force) return true;
    return phys_mb >= 10240;
  }

  // INT8 convolutions over dynamically INT8-quantized activations
  // (`conv_apple_mpp` INT8) pay off on Apple GPUs with Metal 4 tensor ops
  // (A19 / M5 and newer); elsewhere ML Drift would fall back to float kernels
  // on the larger INT8 weights. Latched once per `MlDriftDeviceState` so
  // `MaybeOpenWeightCache()` and every `MetalRunner` agree.
  bool Use8BitConvs() const {
    if (latched_use_8bit_convs.has_value()) return *latched_use_8bit_convs;
    if (Allow8BitConvsFromEnv()) {
      latched_use_8bit_convs = true;
      return true;
    }
    const char* e = std::getenv("LRT_METAL_8BIT_CONVS");
    const bool force = (e != nullptr && std::string_view(e) == "force");
    if (!Use8BitConvsDeterministic()) {
      latched_use_8bit_convs = false;
      return false;
    }
    const uint64_t phys_mb = [NSProcessInfo processInfo].physicalMemory >> 20;
    if (force) {
      ABSL_LOG(INFO) << "Enabling LRT_METAL_8BIT_CONVS=force (device RAM " << phys_mb << " MB)";
      latched_use_8bit_convs = true;
      return true;
    }
#if TARGET_OS_IOS
    const size_t avail_mb = os_proc_available_memory() >> 20;
    if (avail_mb < 1024) {
      ABSL_LOG(INFO) << "Skipping 8-bit Metal convs: available headroom " << avail_mb
                     << " MB < 1024 MB (device RAM " << phys_mb << " MB)";
      latched_use_8bit_convs = false;
      return false;
    }
    ABSL_LOG(INFO) << "Enabling 8-bit Metal convs (device RAM " << phys_mb
                   << " MB, available headroom " << avail_mb << " MB)";
#endif
    latched_use_8bit_convs = true;
    return true;
  }

  // A state tensor of the float type of `precision`, or INT8 with `int8`
  // (with the storage type that the runner gives INT8 graph inputs).
  ml_drift::TensorDescriptor MakeDesc(const ml_drift::BHWC& shape, bool int8 = false) const {
    const ml_drift::TensorStorageType storage_type =
        ml_drift::metal::GetFastestStorageType(env.GetInfo());
    const ml_drift::DataType data_type =
        int8 ? ml_drift::DataType::kInt8 : ml_drift::DeduceDataTypeFromPrecision(precision);
    ml_drift::TensorDescriptor desc(data_type, storage_type,
                                    ml_drift::Layout::kHWC);
    if (int8) {
      desc.UpdateToSupportedStorageType(env.GetInfo(), shape).IgnoreError();
    }
    desc.SetBHWCShape(shape);
    return desc;
  }

  absl::Status CreateStateTensor(const ml_drift::BHWC& shape, MetalTensor* tensor,
                                 bool int8 = false) {
    @autoreleasepool {
      LRT_TENSOR_RETURN_IF_ERROR(
          ml_drift::metal::CreateTensor(env.device(), MakeDesc(shape, int8), tensor));
    }
    return ZeroGpuTensor(env, *tensor);
  }

  absl::Status EnsureConvRecurrentAllocated(const DecoderLayout& layout) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureEnv());
    if (conv_recurrent_allocated) {
      if (num_layers == layout.num_layers()) {
        return absl::OkStatus();
      }
      return absl::FailedPreconditionError(absl::StrCat(
          "MlDriftDeviceState::EnsureConvRecurrentAllocated: cannot reallocate "
          "GPU state tensors from num_layers=",
          num_layers, " to num_layers=", layout.num_layers(),
          " because existing compiled ForwardPasses hold pointers to the "
          "allocated Metal tensors."));
    }
    num_layers = layout.num_layers();
    conv_states.clear();
    recurrent_states.clear();
    conv_states.resize(num_layers);
    recurrent_states.resize(num_layers);

    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone() || spec.kind == LayerStateKind::kKvCache) continue;
      LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(
          ml_drift::BHWC(1, 1, spec.conv_state_shape[0],
                         spec.conv_state_shape[1]),
          &conv_states[l]));
      if (spec.kind == LayerStateKind::kConvRecurrent) {
        LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(
            ml_drift::BHWC(1, spec.recurrent_state_shape[0],
                           spec.recurrent_state_shape[1],
                           spec.recurrent_state_shape[2]),
            &recurrent_states[l]));
      }
    }
    conv_recurrent_allocated = true;
    return env.WaitForCompletion();
  }

  absl::Status EnsureAllocated(const DecoderLayout& layout,
                               int target_max_seq_len) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureConvRecurrentAllocated(layout));
    if (target_max_seq_len <= 0) {
      return absl::OkStatus();
    }
    if (max_seq_len == target_max_seq_len &&
        num_layers == layout.num_layers()) {
      return absl::OkStatus();
    }
    if (max_seq_len != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "MlDriftDeviceState::EnsureAllocated: cannot reallocate GPU state "
          "tensors from (max_seq_len=",
          max_seq_len, ", num_layers=", num_layers, ") to (max_seq_len=",
          target_max_seq_len, ", num_layers=", layout.num_layers(),
          ") because existing compiled ForwardPasses hold pointers to the "
          "allocated Metal tensors."));
    }
    max_seq_len = target_max_seq_len;
    key_caches.clear();
    value_caches.clear();
    key_caches.resize(num_layers);
    value_caches.resize(num_layers);

    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.kind != LayerStateKind::kKvCache) continue;
      const int cap_l = spec.EffectiveCacheLen(max_seq_len);
      const ml_drift::BHWC k_shape(1, spec.num_kv_heads, cap_l, spec.head_dim);
      const ml_drift::BHWC v_shape(1, spec.EffectiveValueNumKvHeads(), cap_l, spec.head_dim);
      LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(k_shape, &key_caches[l], spec.int8_kv_cache));
      LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(v_shape, &value_caches[l], spec.int8_kv_cache));
    }
    return env.WaitForCompletion();
  }

  absl::Status Reset(const DecoderLayout& layout, int target_max_seq_len) {
    const bool had_conv_recurrent = conv_recurrent_allocated;
    const bool had_kv_cache =
        (max_seq_len == target_max_seq_len && target_max_seq_len > 0);
    LRT_TENSOR_RETURN_IF_ERROR(EnsureAllocated(layout, target_max_seq_len));
    // `EnsureAllocated` zero-fills any newly allocated state tensors, so only
    // pre-existing tensors need to be zeroed here.
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        if (had_kv_cache && max_seq_len > 0) {
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, key_caches[l]));
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, value_caches[l]));
        }
      } else if (had_conv_recurrent) {
        LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, conv_states[l]));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(env, recurrent_states[l]));
        }
      }
    }
    return env.WaitForCompletion();
  }
};

namespace {

class MlDriftLayoutForwardPass : public ForwardPass {
 public:
  MlDriftLayoutForwardPass(DecoderLayout layout, ForwardGraph<MlDriftMixinTag> graph,
                           std::unique_ptr<MetalRunner> runner,
                           std::shared_ptr<MlDriftDeviceState> state,
                           MlDriftMetalEnvironment::ScopedResidencySet pass_residency_set,
                           bool has_bound_device_state, std::vector<bool> in_graph_kv_writes)
      : layout_(std::move(layout)),
        graph_(std::move(graph)),
        state_(std::move(state)),
        pass_residency_set_(std::move(pass_residency_set)),
        runner_(std::move(runner)),
        has_bound_device_state_(has_bound_device_state),
        in_graph_kv_writes_(std::move(in_graph_kv_writes)) {}

  ~MlDriftLayoutForwardPass() override {
    @autoreleasepool {
      if (absl::Status s = DrainDeferredSteps(); !s.ok()) {
        ABSL_LOG(ERROR) << "Draining the deferred Metal decode steps failed: " << s;
      }
      if (state_ != nullptr && state_->env.initialized()) {
        state_->env.WaitForCompletion().IgnoreError();
      }
      pass_residency_set_.Reset();
      step_event_ = nil;
      steps_ = {};
      runner_.reset();
    }
  }

  std::string PerformanceReportJson() const override {
    std::string json = runner_->CollectedPerformanceReportJson();
    if (json.empty()) return json;
    @autoreleasepool {
      NSString* name = state_->env.device().name;
      NSString* os = [[NSProcessInfo processInfo] operatingSystemVersionString];
      if (name.length == 0 || os.length == 0) return json;
      const auto& gpu = state_->env.GetInfo();
      const auto capability = absl::StrCat(
          static_cast<int>(gpu.apple_info.gpu_family), ":", gpu.GetComputeUnitsCount(), ":",
          static_cast<int>(state_->precision), ":",
          static_cast<int>(MlDriftMetalBackend::GetStorageTypeForBuilder(
              state_->env, /*env_initialized=*/true)));
      // Metal drivers are distributed with the OS.
      const TuningDeviceIdentity identity = ComputeTuningDeviceIdentity(
          "metal", "metal", [name UTF8String], capability, [os UTF8String],
          absl::StrCat(static_cast<int>(gpu.metal_info.language_version)));
      json.insert(1, absl::StrCat("\"tuning_device\":\"", identity.formatted, "\","));
    }
    return json;
  }

  absl::Status InitPointers() {
    const size_t num_head = static_cast<size_t>(layout_.NumHeadInputs());
    in_head_.resize(num_head, nullptr);
    head_f32_scratch_.resize(num_head);
    head_f16_scratch_.resize(num_head);
    for (size_t i = 0; i < num_head; ++i) {
      absl::StatusOr<MetalTensor*> t =
          runner_->GetBackendTensor(std::string(graph_.input_handles[i].GetName()));
      if (!t.ok()) {
        if (absl::IsNotFound(t.status())) continue;
        return t.status();
      }
      in_head_[i] = *t;
    }
    InitDeviceMaskAndRope();
    LRT_TENSOR_ASSIGN_OR_RETURN(out_logits_,
                                runner_->GetBackendTensor("logits"));
    if (graph_.kv_write_pos.GetStatus().ok()) {
      absl::StatusOr<MetalTensor*> t = runner_->GetBackendTensor("kv_write_pos");
      if (!t.ok()) {
        if (!absl::IsNotFound(t.status())) return t.status();
      } else {
        in_kv_write_pos_ = *t;
        if (in_kv_write_pos_->GetDataType() != ml_drift::DataType::kInt32 ||
            in_kv_write_pos_->GetDescriptor().GetBHWDCShape() != ml_drift::BHWDC(1, 1, 1, 1, 4)) {
          return absl::InvalidArgumentError("kv_write_pos must be an INT32 [1, 1, 1, 4] tensor");
        }
      }
    }
    const int num_layers = layout_.num_layers();
    out_key_or_conv_.resize(num_layers, nullptr);
    out_val_or_rec_.resize(num_layers, nullptr);
    in_key_or_conv_.resize(num_layers, nullptr);
    in_val_or_rec_.resize(num_layers, nullptr);
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        const bool in_graph_kv =
            l < static_cast<int>(in_graph_kv_writes_.size()) && in_graph_kv_writes_[l];
        if (!in_graph_kv) {
          LRT_TENSOR_ASSIGN_OR_RETURN(out_key_or_conv_[l],
                                      runner_->GetBackendTensor(absl::StrCat("key_", l)));
          LRT_TENSOR_ASSIGN_OR_RETURN(out_val_or_rec_[l],
                                      runner_->GetBackendTensor(absl::StrCat("value_", l)));
        }
        if (graph_.cache_len > 0) {
          if (absl::StatusOr<MetalTensor*> k_in =
                  runner_->GetBackendTensor(absl::StrCat("key_cache_", l));
              k_in.ok()) {
            in_key_or_conv_[l] = *k_in;
          } else if (!absl::IsNotFound(k_in.status())) {
            return k_in.status();
          }
          if (absl::StatusOr<MetalTensor*> v_in =
                  runner_->GetBackendTensor(absl::StrCat("value_cache_", l));
              v_in.ok()) {
            in_val_or_rec_[l] = *v_in;
          } else if (!absl::IsNotFound(v_in.status())) {
            return v_in.status();
          }
        }
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            out_key_or_conv_[l],
            runner_->GetBackendTensor(absl::StrCat("conv_state_", l)));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              out_val_or_rec_[l],
              runner_->GetBackendTensor(absl::StrCat("recurrent_state_", l)));
        }
        if (graph_.cache_len > 0) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              in_key_or_conv_[l],
              runner_->GetBackendTensor(absl::StrCat("conv_state_in_", l)));
          if (spec.kind == LayerStateKind::kConvRecurrent) {
            LRT_TENSOR_ASSIGN_OR_RETURN(
                in_val_or_rec_[l], runner_->GetBackendTensor(
                                       absl::StrCat("recurrent_state_in_", l)));
          }
        }
      }
    }
    return absl::OkStatus();
  }

  // Drops what only the compilation needed once `InitPointers()` resolved the
  // bound tensors: the graph's operations (and the host weight buffers they
  // reference) and the runner's GPU model and lookup tables.
  void ReleaseCompileTemporaries() {
    DetachCompiledGraphProducers(graph_.output_handles);
    DetachCompiledGraphProducers(graph_.key_cache_writes);
    DetachCompiledGraphProducers(graph_.value_cache_writes);
    if (runner_ != nullptr) {
      runner_->ReleaseCompileTemporaries(
          /*keep_io_lookup=*/!has_bound_device_state_);
    }
  }

  void InitDeferredSteps() {
    const char* env = std::getenv("LRT_PIPELINED_DECODE");
    const bool enabled = env == nullptr || std::string_view(env) != "0";
    if (!has_bound_device_state_ || graph_.seq_len != 1 || graph_.cache_len <= 0 ||
        in_head_.empty() || out_logits_ == nullptr || state_->argmax_buffer == nil) {
      return;
    }
    // Deferred steps write the token inputs directly, so they need both to be
    // bound (ML Drift prunes inputs that the pass does not read).
    if (in_head_[0] == nullptr || (layout_.HasPerLayerInputs() && in_head_.back() == nullptr)) {
      ABSL_LOG(INFO) << "Pipelined decode (Metal MTLSharedEvent): off (unbound token inputs)";
      return;
    }
    const ml_drift::DataType logits_dtype = out_logits_->GetDataType();
    const bool argmax_ok =
        IsPackedRowTensor(*out_logits_) && (logits_dtype == ml_drift::DataType::kFloat16 ||
                                            logits_dtype == ml_drift::DataType::kFloat32);
    const bool token_inputs_ok =
        IsPackedRowTensor(*in_head_[0]) &&
        (!layout_.HasPerLayerInputs() || IsPackedRowTensor(*in_head_.back()));
    const bool kv_pos_ok =
        in_kv_write_pos_ == nullptr || IsMetalLinearBufferTensor(*in_kv_write_pos_);
    if (!enabled || !argmax_ok || !token_inputs_ok || !kv_pos_ok) {
      ABSL_LOG(INFO) << "Pipelined decode (Metal MTLSharedEvent): off"
                     << " (LRT_PIPELINED_DECODE " << (enabled ? "on" : "off")
                     << ", argmax_ok=" << argmax_ok << ", token_inputs_ok=" << token_inputs_ok
                     << ", kv_pos_ok=" << kv_pos_ok << ")";
      return;
    }
    @autoreleasepool {
      id<MTLDevice> device = state_->env.device();
      step_event_ = [device newSharedEvent];
      if (step_event_ == nil) return;
      step_event_.signaledValue = 0;
      zero_token_inputs_ = {std::vector<float>(layout_.hidden_size, 0.0f),
                            std::vector<float>(layout_.TotalPerLayerInputDim(), 0.0f)};
      for (DeferredStep& step : steps_) {
        step.token_emb_buf = [device newBufferWithLength:in_head_[0]->GetMemorySizeInBytes()
                                                 options:MTLResourceStorageModeShared];
        if (layout_.HasPerLayerInputs()) {
          step.token_pli_buf = [device newBufferWithLength:in_head_.back()->GetMemorySizeInBytes()
                                                   options:MTLResourceStorageModeShared];
        }
        if (in_kv_write_pos_ != nullptr) {
          const size_t kv_pos_bytes = in_kv_write_pos_->GetMemorySizeInBytes();
          step.kv_write_pos_buf = [device newBufferWithLength:kv_pos_bytes
                                                      options:MTLResourceStorageModeShared];
        }
        step.argmax_buf = [device newBufferWithLength:sizeof(int32_t)
                                              options:MTLResourceStorageModeShared];
        if (step.token_emb_buf == nil ||
            (layout_.HasPerLayerInputs() && step.token_pli_buf == nil) ||
            (in_kv_write_pos_ != nullptr && step.kv_write_pos_buf == nil) ||
            step.argmax_buf == nil) {
          step_event_ = nil;
          steps_ = {};
          return;
        }
      }
      for (const DeferredStep& step : steps_) {
        pass_residency_set_.AddBuffer(step.token_emb_buf);
        pass_residency_set_.AddBuffer(step.token_pli_buf);
        pass_residency_set_.AddBuffer(step.kv_write_pos_buf);
        pass_residency_set_.AddBuffer(step.argmax_buf);
      }
      pass_residency_set_.Commit();
      deferred_steps_supported_ = true;
      ABSL_LOG(INFO) << "Pipelined decode (Metal MTLSharedEvent): on";
    }
  }

  bool SupportsDeferredSteps() const override { return deferred_steps_supported_; }

  absl::StatusOr<int64_t> EnqueueDeferredStep(const ForwardInputs& inputs) override {
    if (!deferred_steps_supported_) {
      return absl::UnimplementedError("This pass has no deferred steps");
    }
    if (next_step_id_ - next_wait_id_ >= kMaxDeferredSteps) {
      return absl::FailedPreconditionError(
          absl::StrCat("More than ", kMaxDeferredSteps, " deferred steps in flight"));
    }
    if (inputs.sample_top_k != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported top-k of a Metal deferred step: ", inputs.sample_top_k));
    }
    const int64_t step_id = next_step_id_;
    DeferredStep& step = steps_[step_id % steps_.size()];
    step.cbs.clear();
    const absl::Time enqueue_start = absl::Now();

    @autoreleasepool {
      MlDriftMetalEnvironment& env = state_->env;
      MlDriftMetalEnvironment::ScopedStepCapture capture(&env, &step.cbs);
      // Creating the command buffer first sets `env.has_in_flight_work()`,
      // forcing non-token `UploadFloatInput` calls to stage blits inside the
      // command buffer after any prior command buffer instead of writing shared
      // buffers early.
      (void)env.command_buffer();
      // If `UploadOrFillHeadInputs` or `EncodeStateInputs` fails before we wait
      // on `step_event_`, flush and drain any partial blits so the open command
      // buffer is not left uncommitted. An earlier step that still waits for
      // its token inputs is drained with them (it then runs on stale ones): the
      // queue never completes behind its unsignaled `step_event_` value.
      auto flush_early_error = absl::MakeCleanup([&] {
        if (next_provide_id_ != next_step_id_) {
          DrainDeferredSteps().IgnoreError();
        } else {
          env.WaitForCompletion().IgnoreError();
        }
      });
      LRT_TENSOR_RETURN_IF_ERROR(
          UploadOrFillHeadInputs(env, inputs, /*skip_token_inputs=*/true));
      LRT_TENSOR_RETURN_IF_ERROR(EncodeStateInputs(env));
      std::move(flush_early_error).Cancel();
      // Re-fetch `cb` in case a non-packed-row `UploadFloatInput` flushed the
      // earlier command buffer via `CommitDirectlyToQueue()`.
      id<MTLCommandBuffer> cb = env.command_buffer();
      [cb encodeWaitForEvent:step_event_ value:static_cast<uint64_t>(step_id + 1)];
      // If encoding fails from here on, `cb` already waits on `step_event_`:
      // retire the step and drain (which signals the event and commits `cb`)
      // so the queue cannot stall and event values stay tied to step ids.
      bool step_enqueued = false;
      auto abandon_step = absl::MakeCleanup([&] {
        if (step_enqueued) return;
        ++next_step_id_;
        DrainDeferredSteps().IgnoreError();
      });
      const bool blit_tokens = !env.direct_token_write();
      const bool blit_kv_pos = in_kv_write_pos_ != nullptr && step.kv_write_pos_buf != nil;
      if (blit_tokens || blit_kv_pos) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit_tokens) {
          [blit copyFromBuffer:step.token_emb_buf
                   sourceOffset:0
                       toBuffer:in_head_[0]->GetBufferHandle()
              destinationOffset:MetalTensorBufferOffset(*in_head_[0])
                           size:in_head_[0]->GetMemorySizeInBytes()];
          if (layout_.HasPerLayerInputs()) {
            MetalTensor* pli = in_head_.back();
            [blit copyFromBuffer:step.token_pli_buf
                     sourceOffset:0
                         toBuffer:pli->GetBufferHandle()
                destinationOffset:MetalTensorBufferOffset(*pli)
                             size:pli->GetMemorySizeInBytes()];
          }
        }
        // Always update `in_kv_write_pos_` inside the command buffer (even when
        // `direct_token_write_` skips token blits) so a speculative step
        // drained before `ProvideStepTokenInputs()` still advances its KV write
        // position instead of overwriting the previously committed KV slot.
        if (blit_kv_pos) {
          const std::array<int32_t, 4> pos = {inputs.start_pos, 0, 0, 0};
          std::memcpy([step.kv_write_pos_buf contents], pos.data(), sizeof(pos));
          [blit copyFromBuffer:step.kv_write_pos_buf
                   sourceOffset:0
                       toBuffer:in_kv_write_pos_->GetBufferHandle()
              destinationOffset:MetalTensorBufferOffset(*in_kv_write_pos_)
                           size:in_kv_write_pos_->GetMemorySizeInBytes()];
        }
        [blit endEncoding];
      }
      {
        MlDriftMetalEnvironment::ScopedEncodeOverrides decode_override(
            &env, env.decode_flush_period(), env.decode_tasks_per_encoder());
        LRT_TENSOR_RETURN_IF_ERROR(runner_->Enqueue());
      }
      // With `flush_period() > 0`, `Enqueue()` commits `cb` and the model in
      // command buffers of its own: encode the outputs and argmax into the
      // current open command buffer, the last of the step.
      cb = env.command_buffer();

      id<MTLComputeCommandEncoder> compute_encoder = nil;
      auto close_compute_encoder = [&]() {
        if (compute_encoder != nil) {
          [compute_encoder endEncoding];
          compute_encoder = nil;
        }
      };
      auto cleanup_encoder = absl::MakeCleanup(close_compute_encoder);
      LRT_TENSOR_RETURN_IF_ERROR(EncodeStateOutputs(env, inputs.start_pos, &compute_encoder));
      if (compute_encoder == nil) {
        compute_encoder = [cb computeCommandEncoder];
      }
      absl::Status argmax_status =
          state_->strided_copy.EncodeArgMax(compute_encoder, *out_logits_, step.argmax_buf,
                                            /*last_token_logits_only=*/true);
      close_compute_encoder();
      LRT_TENSOR_RETURN_IF_ERROR(argmax_status);

      step.step_id = step_id;
      step.cb = cb;
      step.enqueue_ms = absl::ToDoubleMilliseconds(absl::Now() - enqueue_start);
      step_enqueued = true;
      ++next_step_id_;
      env.Flush();
      return step_id;
    }
  }

  absl::Status ProvideStepTokenInputs(int64_t step_id, absl::Span<const float> embedded_input,
                                      absl::Span<const float> per_layer_inputs) override {
    if (step_id != next_provide_id_ || step_id >= next_step_id_) {
      return absl::FailedPreconditionError(absl::StrCat("Token inputs for deferred step ", step_id,
                                                        " out of order (next is ", next_provide_id_,
                                                        ")"));
    }
    if (next_wait_id_ != step_id) {
      return absl::FailedPreconditionError(
          "Wait for the previous deferred step before providing the token "
          "inputs of the next one");
    }
    DeferredStep& step = steps_[step_id % steps_.size()];
    absl::Status status;
    if (state_->env.direct_token_write()) {
      // `next_wait_id_ == step_id` guarantees the previous GPU step has fully
      // completed and this step is blocked on `step_event_`, so writing the
      // unified-memory input tensors directly avoids an `MTLBlitCommandEncoder`.
      status = PackRowIntoBuffer(*in_head_[0], embedded_input, in_head_[0]->GetBufferPointer());
      if (status.ok() && layout_.HasPerLayerInputs()) {
        status = PackRowIntoBuffer(*in_head_.back(), per_layer_inputs,
                                   in_head_.back()->GetBufferPointer());
      }
      std::atomic_thread_fence(std::memory_order_release);
    } else {
      status = PackRowIntoBuffer(*in_head_[0], embedded_input, [step.token_emb_buf contents]);
      if (status.ok() && layout_.HasPerLayerInputs()) {
        status =
            PackRowIntoBuffer(*in_head_.back(), per_layer_inputs, [step.token_pli_buf contents]);
      }
    }
    // Always unblock the GPU event even on error so the queue cannot stall.
    step_event_.signaledValue = static_cast<uint64_t>(step_id + 1);
    ++next_provide_id_;
    return status;
  }

  absl::StatusOr<int> WaitStepToken(int64_t step_id) override {
    if (step_id != next_wait_id_ || step_id >= next_provide_id_) {
      return absl::FailedPreconditionError(
          absl::StrCat("Waiting for deferred step ", step_id, " out of order (next is ",
                       next_wait_id_, ", provided up to ", next_provide_id_ - 1, ")"));
    }
    DeferredStep& step = steps_[step_id % steps_.size()];
    ++next_wait_id_;
    @autoreleasepool {
      absl::Cleanup clear_step_cbs = [&] { step.cbs.clear(); };
      id<MTLCommandBuffer> cb = step.cb;
      step.cb = nil;
      double after_wait_sec = 0.0;
      if (cb != nil) {
        if (state_->env.spin_wait()) {
          while (cb.status < MTLCommandBufferStatusCompleted) {
#if defined(__aarch64__) || defined(__arm64__)
            __asm__ __volatile__("yield" ::: "memory");
#endif
            sched_yield();
          }
        } else {
          [cb waitUntilCompleted];
        }
        after_wait_sec = static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
        if (cb.status == MTLCommandBufferStatusError) {
          // An earlier (chunked model) command buffer of the step may hold the
          // root cause: report it first.
          absl::Status earlier = next_wait_id_ == next_step_id_
                                     ? state_->env.WaitForCompletion()
                                     : state_->env.ConsumeCommandBufferErrors();
          if (!earlier.ok()) return earlier;
          NSString* desc = cb.error != nil ? [cb.error localizedDescription] : @"unknown";
          const char* utf8 = [desc UTF8String];
          return absl::InternalError(absl::StrCat("Metal deferred command buffer failed: ",
                                                  utf8 != nullptr ? utf8 : "unknown"));
        }
      }
      if (next_wait_id_ == next_step_id_) {
        LRT_TENSOR_RETURN_IF_ERROR(state_->env.WaitForCompletion());
      } else {
        // Failures of the step's earlier (chunked model) command buffers.
        LRT_TENSOR_RETURN_IF_ERROR(state_->env.ConsumeCommandBufferErrors());
      }
      if (cb != nil) {
        RecordStepGpuTimestamps(step, cb, after_wait_sec);
      }
      return static_cast<int>(*static_cast<const int32_t*>([step.argmax_buf contents]));
    }
  }

  DecodeTimingBreakdown LastDecodeTimingBreakdown() const override {
    DecodeTimingBreakdown out;
    if (timing_steps_ <= 0) return out;
    const double inv = 1.0 / static_cast<double>(timing_steps_);
    out.steps = timing_steps_;
    out.gpu_sum_ms = timing_gpu_sum_ms_ * inv;
    out.gpu_span_ms = timing_gpu_span_ms_ * inv;
    out.cb0_ms = timing_cb0_ms_ * inv;
    out.cb_last_ms = timing_cb_last_ms_ * inv;
    out.intra_cb_gap_ms = timing_intra_cb_gap_ms_ * inv;
    out.inter_step_gap_ms =
        timing_inter_step_count_ > 0
            ? timing_inter_step_gap_ms_ / static_cast<double>(timing_inter_step_count_)
            : 0.0;
    out.wakeup_ms = timing_wakeup_ms_ * inv;
    out.enqueue_ms = timing_enqueue_ms_ * inv;
    out.num_cbs = timing_num_cbs_ * inv;
    return out;
  }

  void ResetDecodeTimingBreakdown() override {
    timing_steps_ = 0;
    timing_inter_step_count_ = 0;
    timing_gpu_sum_ms_ = 0.0;
    timing_gpu_span_ms_ = 0.0;
    timing_cb0_ms_ = 0.0;
    timing_cb_last_ms_ = 0.0;
    timing_intra_cb_gap_ms_ = 0.0;
    timing_inter_step_gap_ms_ = 0.0;
    timing_wakeup_ms_ = 0.0;
    timing_enqueue_ms_ = 0.0;
    timing_num_cbs_ = 0.0;
    prev_step_gpu_end_sec_ = 0.0;
  }

  absl::Status DrainDeferredSteps() override {
    if (next_wait_id_ == next_step_id_) return absl::OkStatus();
    if (step_event_ != nil) {
      step_event_.signaledValue = static_cast<uint64_t>(next_step_id_);
    }
    for (DeferredStep& step : steps_) {
      step.cb = nil;
      step.cbs.clear();
    }
    next_provide_id_ = next_wait_id_ = next_step_id_;
    return state_->env.WaitForCompletion();
  }

  absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
    LRT_TENSOR_RETURN_IF_ERROR(DrainDeferredSteps());
    @autoreleasepool {
      return RunImpl(inputs);
    }
  }

 private:
  struct DeferredStep {
    int64_t step_id = -1;
    id<MTLCommandBuffer> cb = nil;
    std::vector<id<MTLCommandBuffer>> cbs;
    double enqueue_ms = 0.0;
    id<MTLBuffer> token_emb_buf = nil;
    id<MTLBuffer> token_pli_buf = nil;
    id<MTLBuffer> kv_write_pos_buf = nil;
    id<MTLBuffer> argmax_buf = nil;
  };

  void RecordStepGpuTimestamps(const DeferredStep& step, id<MTLCommandBuffer> last_cb,
                               double after_wait_sec) {
    std::vector<std::pair<double, double>> intervals;
    double first_cb_ms = 0.0;
    double last_cb_ms = 0.0;
    auto collect = [&](id<MTLCommandBuffer> c) {
      if (c == nil || c.status != MTLCommandBufferStatusCompleted) return;
      const double gs = c.GPUStartTime;
      const double ge = c.GPUEndTime;
      if (gs > 0.0 && ge >= gs) {
        const double dur_ms = (ge - gs) * 1000.0;
        if (intervals.empty()) first_cb_ms = dur_ms;
        last_cb_ms = dur_ms;
        intervals.emplace_back(gs, ge);
      }
    };
    if (!step.cbs.empty()) {
      intervals.reserve(step.cbs.size());
      for (id<MTLCommandBuffer> c : step.cbs) collect(c);
    } else {
      collect(last_cb);
    }
    if (intervals.empty()) return;
    // Merge overlapping `[gs, ge]` GPU intervals so chunked command buffers
    // (`decode_flush_period() > 0`) do not double-count active GPU time or
    // mask real intra-step idle gaps.
    std::sort(intervals.begin(), intervals.end());
    const double first_start = intervals.front().first;
    double cur_start = first_start;
    double cur_end = intervals.front().second;
    double active_sec = 0.0;
    for (size_t i = 1; i < intervals.size(); ++i) {
      if (intervals[i].first <= cur_end) {
        cur_end = std::max(cur_end, intervals[i].second);
      } else {
        active_sec += cur_end - cur_start;
        cur_start = intervals[i].first;
        cur_end = intervals[i].second;
      }
    }
    active_sec += cur_end - cur_start;
    const double last_end = cur_end;
    const double sum_ms = active_sec * 1000.0;
    const double span_ms = (last_end - first_start) * 1000.0;
    const double intra_gap_ms = std::max(0.0, span_ms - sum_ms);
    double wakeup_ms = 0.0;
    if (after_wait_sec >= last_end && (after_wait_sec - last_end) < 1.0) {
      wakeup_ms = (after_wait_sec - last_end) * 1000.0;
    }
    if (prev_step_gpu_end_sec_ > 0.0 && first_start >= prev_step_gpu_end_sec_ &&
        (first_start - prev_step_gpu_end_sec_) < 1.0) {
      timing_inter_step_gap_ms_ += (first_start - prev_step_gpu_end_sec_) * 1000.0;
      ++timing_inter_step_count_;
    }
    prev_step_gpu_end_sec_ = last_end;
    ++timing_steps_;
    timing_gpu_sum_ms_ += sum_ms;
    timing_gpu_span_ms_ += span_ms;
    timing_cb0_ms_ += first_cb_ms;
    timing_cb_last_ms_ += last_cb_ms;
    timing_intra_cb_gap_ms_ += intra_gap_ms;
    timing_wakeup_ms_ += wakeup_ms;
    timing_enqueue_ms_ += step.enqueue_ms;
    timing_num_cbs_ += static_cast<double>(intervals.size());
  }

  bool IsTokenInput(size_t i) const {
    return i == 0 || (layout_.HasPerLayerInputs() && i + 1 == in_head_.size());
  }

  absl::Status EncodeStateInputs(MlDriftMetalEnvironment& env) {
    if (graph_.cache_len <= 0) return absl::OkStatus();
    const int num_layers = layout_.num_layers();
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        if (in_key_or_conv_[l] != nullptr) {
          LRT_TENSOR_RETURN_IF_ERROR(
              CopyGpuTensorFull(env, state_->key_caches[l], *in_key_or_conv_[l]));
        }
        if (in_val_or_rec_[l] != nullptr) {
          LRT_TENSOR_RETURN_IF_ERROR(
              CopyGpuTensorFull(env, state_->value_caches[l], *in_val_or_rec_[l]));
        }
      } else {
        LRT_TENSOR_RETURN_IF_ERROR(
            CopyGpuTensorFull(env, state_->conv_states[l], *in_key_or_conv_[l]));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(
              CopyGpuTensorFull(env, state_->recurrent_states[l], *in_val_or_rec_[l]));
        }
      }
    }
    return absl::OkStatus();
  }

  absl::Status EncodeStateOutputs(MlDriftMetalEnvironment& env, int start_pos,
                                  id<MTLComputeCommandEncoder> __strong* compute_encoder) {
    auto close_compute_encoder = [&]() {
      if (*compute_encoder != nil) {
        [*compute_encoder endEncoding];
        *compute_encoder = nil;
      }
    };
    const int num_layers = layout_.num_layers();
    // Pass 1: Batch all conv/recurrent state copies into a single
    // `MTLBlitCommandEncoder` (avoiding dozens of interleaved blit/compute
    // encoder switches on hybrid GDN+attention decoders and MTP rollbacks).
    {
      id<MTLBlitCommandEncoder> blit_encoder = nil;
      auto close_blit = absl::MakeCleanup([&]() {
        if (blit_encoder != nil) {
          [blit_encoder endEncoding];
          blit_encoder = nil;
        }
      });
      for (int l = 0; l < num_layers; ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (spec.IsNone() || spec.kind == LayerStateKind::kKvCache) continue;
        if (!SameStorage(*out_key_or_conv_[l], state_->conv_states[l]) ||
            (spec.kind == LayerStateKind::kConvRecurrent &&
             !SameStorage(*out_val_or_rec_[l], state_->recurrent_states[l]))) {
          close_compute_encoder();
        }
        LRT_TENSOR_RETURN_IF_ERROR(
            CopyGpuTensorFull(env, *out_key_or_conv_[l], state_->conv_states[l], &blit_encoder));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
              env, *out_val_or_rec_[l], state_->recurrent_states[l], &blit_encoder));
        }
      }
    }
    // Pass 2: Encode all KV cache slice copies in one shared compute encoder,
    // leaving it open for the trailing `EncodeArgMax` dispatch.
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone() || spec.kind != LayerStateKind::kKvCache) continue;
      if (l < static_cast<int>(in_graph_kv_writes_.size()) && in_graph_kv_writes_[l]) {
        continue;
      }
      LRT_TENSOR_RETURN_IF_ERROR(CopyKvSliceToGpuCache(
          env, state_->strided_copy, spec, *out_key_or_conv_[l], state_->key_caches[l], start_pos,
          graph_.seq_len, compute_encoder));
      LRT_TENSOR_RETURN_IF_ERROR(CopyKvSliceToGpuCache(
          env, state_->strided_copy, spec, *out_val_or_rec_[l], state_->value_caches[l], start_pos,
          graph_.seq_len, compute_encoder));
    }
    return absl::OkStatus();
  }

  absl::StatusOr<ForwardOutputs> RunImpl(const ForwardInputs& inputs) {
    if (has_bound_device_state_) {
      // `CompileMlDriftLayoutPass` bound the persistent GPU state tensors to
      // this pass, so it always runs on the device state: the host path below
      // would overwrite those tensors with `SetInput`.
      if (!inputs.key_caches.empty() || !inputs.value_caches.empty() ||
          !inputs.conv_states.empty() || !inputs.recurrent_states.empty()) {
        return absl::FailedPreconditionError(
            "This ML Drift pass keeps the sequence state on the GPU; pass no "
            "host state (empty state vectors in ForwardInputs).");
      }
      // The new keys and values are written to the KV caches that
      // `ResetState` allocates.
      if (state_ == nullptr || state_->max_seq_len <= 0) {
        return absl::FailedPreconditionError(
            "The GPU sequence state is not allocated; call ResetState() "
            "before running this pass.");
      }
    } else {
      // The host state is float.
      for (const LayerStateSpec& spec : layout_.layers) {
        if (spec.IsKvCache() && spec.int8_kv_cache) {
          return absl::FailedPreconditionError(
              "INT8 KV caches are kept on the GPU; call ResetState() before "
              "running this pass.");
        }
      }
      MaskAndRopeTables fallback_tables;
      ForwardInputs stateless_inputs = inputs;
      if (OmittedMaskAndRope(inputs)) {
        FillMaskAndRopeTables(layout_, inputs.start_pos, graph_.seq_len,
                              graph_.cache_len, &fallback_tables);
        fallback_tables.BindTo(&stateless_inputs);
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<absl::Span<const float>> flat,
          FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, stateless_inputs));
      for (size_t i = 0; i < flat.size(); ++i) {
        const TensorHandle& placeholder = graph_.input_handles[i];
        const std::string name(placeholder.GetName());
        TensorHandle fed(TensorInit{
            .name = name,
            .type = Type::kFP32,
            .shape = placeholder.GetShape(),
            .buffer = std::vector<float>(flat[i].begin(), flat[i].end())});
        LRT_TENSOR_RETURN_IF_ERROR(runner_->SetInput(name, fed));
      }
      LRT_TENSOR_RETURN_IF_ERROR(runner_->Run());
      std::vector<std::vector<float>> results;
      results.reserve(graph_.output_handles.size());
      for (const TensorHandle& output : graph_.output_handles) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            std::vector<float> values,
            runner_->GetFloatOutput(std::string(output.GetName())));
        results.push_back(std::move(values));
      }
      return UnflattenOutputs(layout_, std::move(results));
    }

    MlDriftMetalEnvironment& env = state_->env;
    if (in_kv_write_pos_ != nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(UploadKvWritePos(env, *in_kv_write_pos_, inputs.start_pos));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        UploadOrFillHeadInputs(env, inputs, /*skip_token_inputs=*/false));
    LRT_TENSOR_RETURN_IF_ERROR(EncodeStateInputs(env));

    // Encodes the model after the uploads / copies above into the open command
    // buffer (committed in chunks when `flush_period() > 0`); KV cache updates
    // and GPU argmax are appended into the last open command buffer before
    // `WaitForCompletion()` commits it and waits for all of them.
    LRT_TENSOR_RETURN_IF_ERROR(runner_->Enqueue());

    id<MTLComputeCommandEncoder> compute_encoder = nil;
    auto close_compute_encoder = [&]() {
      if (compute_encoder != nil) {
        [compute_encoder endEncoding];
        compute_encoder = nil;
      }
    };
    auto cleanup_encoder = absl::MakeCleanup(close_compute_encoder);

    LRT_TENSOR_RETURN_IF_ERROR(EncodeStateOutputs(env, inputs.start_pos, &compute_encoder));

    ForwardOutputs outputs;
    if (inputs.skip_logits) {
      close_compute_encoder();
      LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
    } else {
      const ml_drift::DataType logits_dtype = out_logits_->GetDataType();
      const ml_drift::BHWDC logits_shape = out_logits_->GetDescriptor().GetBHWDCShape();
      const bool prefix_argmax_with_tail =
          inputs.sample_argmax_prefix_channels > 0 &&
          inputs.sample_argmax_prefix_channels < logits_shape.c;
      if ((inputs.sample_argmax_only || prefix_argmax_with_tail) &&
          IsPackedRowTensor(*out_logits_) &&
          (logits_dtype == ml_drift::DataType::kFloat16 ||
           logits_dtype == ml_drift::DataType::kFloat32) &&
          state_->argmax_buffer != nil) {
        const int width = logits_shape.w;
        const int num_rows = inputs.last_token_logits_only ? 1 : width;
        const uint32_t argmax_channels =
            prefix_argmax_with_tail ? static_cast<uint32_t>(inputs.sample_argmax_prefix_channels)
                                    : 0u;
        absl::Status argmax_status = state_->EnsureArgMaxBufferRows(num_rows);
        if (argmax_status.ok()) {
          if (compute_encoder == nil) {
            compute_encoder = [env.command_buffer() computeCommandEncoder];
          }
          argmax_status = state_->strided_copy.EncodeArgMax(
              compute_encoder, *out_logits_, state_->argmax_buffer, inputs.last_token_logits_only,
              argmax_channels);
        }
        close_compute_encoder();
        LRT_TENSOR_RETURN_IF_ERROR(argmax_status);
        LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
        const int32_t* indices = static_cast<const int32_t*>([state_->argmax_buffer contents]);
        if (inputs.last_token_logits_only) {
          outputs.sampled_tokens.clear();
          outputs.sampled_token = static_cast<int>(indices[0]);
        } else {
          outputs.sampled_tokens.resize(num_rows);
          for (int i = 0; i < num_rows; ++i) {
            outputs.sampled_tokens[i] = static_cast<int>(indices[i]);
          }
          outputs.sampled_token = outputs.sampled_tokens.back();
        }
        if (prefix_argmax_with_tail) {
          if (logits_dtype == ml_drift::DataType::kFloat16) {
            ExtractPackedRowChannelTail(
                static_cast<const ml_drift::half*>(out_logits_->GetBufferPointer()),
                logits_shape.w, logits_shape.c, inputs.sample_argmax_prefix_channels,
                inputs.last_token_logits_only, &outputs.logits);
          } else {
            ExtractPackedRowChannelTail(
                static_cast<const float*>(out_logits_->GetBufferPointer()), logits_shape.w,
                logits_shape.c, inputs.sample_argmax_prefix_channels,
                inputs.last_token_logits_only, &outputs.logits);
          }
        }
      } else {
        close_compute_encoder();
        LRT_TENSOR_RETURN_IF_ERROR(DownloadFloatOutput(
            env, *out_logits_, inputs.last_token_logits_only,
            inputs.sample_argmax_only && !prefix_argmax_with_tail, &outputs));
      }
    }

    const internal::ProfileMode profile_mode =
        profiled_ ? internal::ProfileMode::kOff : internal::GetProfileModeFromEnv();
    if (profile_mode != internal::ProfileMode::kOff) {
      profiled_ = true;
      // Run profiling after `EncodeStateOutputs()` and output readback (matching
      // OpenCL), snapshotting and restoring mutable externally-bound state so
      // replay cannot corrupt subsequent steps.
      LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
      if (in_kv_write_pos_ != nullptr) {
        LRT_TENSOR_RETURN_IF_ERROR(UploadKvWritePos(env, *in_kv_write_pos_, inputs.start_pos));
      }
      LRT_TENSOR_RETURN_IF_ERROR(UploadOrFillHeadInputs(env, inputs, /*skip_token_inputs=*/false));
      LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
      std::vector<MetalTensor*> mutable_tensors;
      if (has_bound_device_state_) {
        const internal::MutableProfileStates targets =
            internal::CollectMutableProfileStates(layout_, graph_.cache_len, in_graph_kv_writes_);
        const auto add_if_allocated = [&](MetalTensor* tensor) {
          if (tensor != nullptr &&
              (tensor->GetBufferHandle() != nil || tensor->GetTextureHandle() != nil)) {
            mutable_tensors.push_back(tensor);
          }
        };
        for (int l : targets.kv_layers) {
          if (l < static_cast<int>(state_->key_caches.size())) {
            add_if_allocated(&state_->key_caches[l]);
          }
          if (l < static_cast<int>(state_->value_caches.size())) {
            add_if_allocated(&state_->value_caches[l]);
          }
        }
        for (int l : targets.conv_layers) {
          if (l < static_cast<int>(state_->conv_states.size())) {
            add_if_allocated(&state_->conv_states[l]);
          }
        }
        for (int l : targets.recurrent_layers) {
          if (l < static_cast<int>(state_->recurrent_states.size())) {
            add_if_allocated(&state_->recurrent_states[l]);
          }
        }
      }
      std::vector<MetalTensor> backups;
      LRT_TENSOR_RETURN_IF_ERROR(internal::RunProfileWithStateRestore(
          profile_mode, "ML Drift Metal", graph_.seq_len, graph_.cache_len,
          [&]() -> absl::Status {
            if (mutable_tensors.empty()) return absl::OkStatus();
            backups.resize(mutable_tensors.size());
            @autoreleasepool {
              for (size_t i = 0; i < mutable_tensors.size(); ++i) {
                LRT_TENSOR_RETURN_IF_ERROR(ml_drift::metal::CreateTensor(
                    env.device(), mutable_tensors[i]->GetDescriptor(), &backups[i]));
              }
              for (size_t i = 0; i < mutable_tensors.size(); ++i) {
                if (absl::Status status = CopyGpuTensorFull(env, *mutable_tensors[i], backups[i]);
                    !status.ok()) {
                  if (i > 0) env.WaitForCompletion().IgnoreError();
                  return status;
                }
              }
            }
            return env.WaitForCompletion();
          },
          [&]() -> absl::Status {
            if (mutable_tensors.empty()) return absl::OkStatus();
            LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              if (absl::Status status = CopyGpuTensorFull(env, backups[i], *mutable_tensors[i]);
                  !status.ok()) {
                if (i > 0) env.WaitForCompletion().IgnoreError();
                return status;
              }
            }
            return env.WaitForCompletion();
          },
          [&]() { return runner_->Profile(); }));
    }
    return outputs;
  }

  static bool OmittedMaskAndRope(const ForwardInputs& inputs) {
    return inputs.attention_mask.empty() && inputs.rope_cos.empty() && inputs.rope_sin.empty() &&
           inputs.local_attention_mask.empty() && inputs.local_rope_cos.empty() &&
           inputs.local_rope_sin.empty();
  }

  static std::vector<float> ComputeRopeInvFreqs(int rotary_dim, float theta, float proportion) {
    const int half = rotary_dim / 2;
    int rope_angles = 0;
    if (proportion >= 1.0f) {
      rope_angles = half;
    } else if (proportion > 0.0f) {
      rope_angles = static_cast<int>(proportion * static_cast<float>(half));
    }
    std::vector<float> inv_freqs(static_cast<size_t>(std::max(0, rope_angles)));
    if (rope_angles <= 0 || rotary_dim <= 0) return inv_freqs;
    const float inv_rotary_dim = 1.0f / static_cast<float>(rotary_dim);
    for (int i = 0; i < rope_angles; ++i) {
      inv_freqs[i] =
          1.0f / std::pow(theta, static_cast<float>(2 * i) * inv_rotary_dim);
    }
    return inv_freqs;
  }

  void InitDeviceMaskAndRope() {
    rope_inv_freqs_ = ComputeRopeInvFreqs(layout_.rotary_dim, layout_.rope_theta,
                                          layout_.rope_proportion);
    if (layout_.HasLocalAttentionInputs()) {
      local_rope_inv_freqs_ = ComputeRopeInvFreqs(
          layout_.local_rotary_dim, layout_.local_rope_theta,
          layout_.local_rope_proportion);
    }
    auto ok_packed = [&](const MetalTensor* t, int expected_c) {
      if (t == nullptr) return true;
      if (!IsPackedRowTensor(*t)) return false;
      const ml_drift::DataType dt = t->GetDataType();
      if (dt != ml_drift::DataType::kFloat16 && dt != ml_drift::DataType::kFloat32) {
        return false;
      }
      const ml_drift::BHWDC shape = t->GetDescriptor().GetBHWDCShape();
      return shape.w == graph_.seq_len && shape.c == expected_c;
    };
    const int mask_cache_len =
        graph_.cache_len > 0 ? layout_.EffectiveMaxCacheLen(graph_.cache_len) : 0;
    const int kv_len = mask_cache_len + graph_.seq_len;
    bool ok = has_bound_device_state_ && state_ != nullptr &&
              internal::MlDriftSupportsDeviceMaskAndRope() &&
              state_->strided_copy.HasMaskAndRopePipelines() &&
              rope_inv_freqs_.size() <= 1024 &&
              local_rope_inv_freqs_.size() <= 1024 &&
              in_head_.size() >= 4 &&
              ok_packed(in_head_[1], kv_len) &&
              ok_packed(in_head_[2], layout_.rotary_dim) &&
              ok_packed(in_head_[3], layout_.rotary_dim);
    if (ok && in_head_[2] != nullptr && in_head_[3] != nullptr &&
        in_head_[2]->GetDataType() != in_head_[3]->GetDataType()) {
      ok = false;
    }
    if (ok && layout_.HasLocalAttentionInputs()) {
      const int local_kv_len =
          layout_.LocalMaskCacheLen(graph_.cache_len) + graph_.seq_len;
      ok = in_head_.size() >= 7 &&
           ok_packed(in_head_[4], local_kv_len) &&
           ok_packed(in_head_[5], layout_.local_rotary_dim) &&
           ok_packed(in_head_[6], layout_.local_rotary_dim);
      if (ok && in_head_[5] != nullptr && in_head_[6] != nullptr &&
          in_head_[5]->GetDataType() != in_head_[6]->GetDataType()) {
        ok = false;
      }
    }
    can_gpu_fill_mask_and_rope_ = ok;
  }

  absl::Status UploadOrFillHeadInputs(MlDriftMetalEnvironment& env,
                                      const ForwardInputs& inputs,
                                      bool skip_token_inputs) {
    const bool omitted = OmittedMaskAndRope(inputs);
    if (omitted && can_gpu_fill_mask_and_rope_) {
      if (!skip_token_inputs) {
        const size_t expected_emb =
            static_cast<size_t>(graph_.seq_len) * layout_.hidden_size;
        if (inputs.embedded_input.size() != expected_emb) {
          return absl::InvalidArgumentError(absl::StrCat(
              "embedded_input: expected ", expected_emb, " floats, got ",
              inputs.embedded_input.size()));
        }
        if (in_head_[0] != nullptr) {
          LRT_TENSOR_RETURN_IF_ERROR(UploadFloatInput(
              env, *in_head_[0], inputs.embedded_input, &head_f32_scratch_[0],
              &head_f16_scratch_[0]));
        }
        if (layout_.HasPerLayerInputs()) {
          const size_t expected_pli = static_cast<size_t>(graph_.seq_len) *
                                      layout_.TotalPerLayerInputDim();
          if (inputs.per_layer_inputs.size() != expected_pli) {
            return absl::InvalidArgumentError(absl::StrCat(
                "per_layer_inputs: expected ", expected_pli, " floats, got ",
                inputs.per_layer_inputs.size()));
          }
          const size_t pli_idx = in_head_.size() - 1;
          if (in_head_[pli_idx] != nullptr) {
            LRT_TENSOR_RETURN_IF_ERROR(UploadFloatInput(
                env, *in_head_[pli_idx], inputs.per_layer_inputs,
                &head_f32_scratch_[pli_idx], &head_f16_scratch_[pli_idx]));
          }
        }
      }
      const bool need_global_mask = in_head_[1] != nullptr;
      const bool need_global_rope =
          in_head_[2] != nullptr || in_head_[3] != nullptr;
      const bool has_local = layout_.HasLocalAttentionInputs();
      const bool need_local_mask = has_local && in_head_[4] != nullptr;
      const bool need_local_rope =
          has_local && (in_head_[5] != nullptr || in_head_[6] != nullptr);
      if (need_global_mask || need_global_rope || need_local_mask ||
          need_local_rope) {
        id<MTLComputeCommandEncoder> encoder =
            [env.command_buffer() computeCommandEncoder];
        auto end_encoder = absl::MakeCleanup([&]() { [encoder endEncoding]; });
        const bool has_cache = graph_.cache_len > 0;
        if (need_global_mask) {
          LRT_TENSOR_RETURN_IF_ERROR(state_->strided_copy.EncodeFillCausalMask(
              encoder, *in_head_[1], inputs.start_pos, graph_.seq_len,
              has_cache ? layout_.EffectiveMaxCacheLen(graph_.cache_len) : 0,
              layout_.UniformSlidingWindow(), has_cache));
        }
        if (need_global_rope) {
          LRT_TENSOR_RETURN_IF_ERROR(state_->strided_copy.EncodeFillRopeTables(
              encoder, in_head_[2], in_head_[3], inputs.start_pos,
              graph_.seq_len, layout_.rotary_dim, rope_inv_freqs_));
        }
        if (need_local_mask) {
          LRT_TENSOR_RETURN_IF_ERROR(state_->strided_copy.EncodeFillCausalMask(
              encoder, *in_head_[4], inputs.start_pos, graph_.seq_len,
              has_cache ? layout_.LocalMaskCacheLen(graph_.cache_len) : 0,
              layout_.local_sliding_window, has_cache));
        }
        if (need_local_rope) {
          LRT_TENSOR_RETURN_IF_ERROR(state_->strided_copy.EncodeFillRopeTables(
              encoder, in_head_[5], in_head_[6], inputs.start_pos,
              graph_.seq_len, layout_.local_rotary_dim, local_rope_inv_freqs_));
        }
      }
      return absl::OkStatus();
    }

    ForwardInputs flat_inputs = inputs;
    if (skip_token_inputs) {
      flat_inputs.embedded_input = zero_token_inputs_[0];
      if (layout_.HasPerLayerInputs()) {
        flat_inputs.per_layer_inputs = zero_token_inputs_[1];
      }
    }
    MaskAndRopeTables fallback_tables;
    if (omitted) {
      FillMaskAndRopeTables(layout_, inputs.start_pos, graph_.seq_len,
                            graph_.cache_len, &fallback_tables);
      fallback_tables.BindTo(&flat_inputs);
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::vector<absl::Span<const float>> flat_head,
        FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, flat_inputs));
    for (size_t i = 0; i < in_head_.size(); ++i) {
      if ((skip_token_inputs && IsTokenInput(i)) || in_head_[i] == nullptr) {
        continue;
      }
      LRT_TENSOR_RETURN_IF_ERROR(UploadFloatInput(
          env, *in_head_[i], flat_head[i], &head_f32_scratch_[i],
          &head_f16_scratch_[i]));
    }
    return absl::OkStatus();
  }

  DecoderLayout layout_;
  ForwardGraph<MlDriftMixinTag> graph_;
  // Declared before `pass_residency_set_` and `runner_` so the shared Metal
  // device state outlives the pass's residency set, `InferenceContext`, and
  // external tensor bindings.
  std::shared_ptr<MlDriftDeviceState> state_;
  MlDriftMetalEnvironment::ScopedResidencySet pass_residency_set_;
  std::unique_ptr<MetalRunner> runner_;
  bool has_bound_device_state_ = false;
  bool can_gpu_fill_mask_and_rope_ = false;
  std::vector<float> rope_inv_freqs_;
  std::vector<float> local_rope_inv_freqs_;
  // Per layer: the graph writes the new keys / values into the device caches
  // (`ForwardGraph::kv_write_pos`), so `EncodeStateOutputs` skips them.
  std::vector<bool> in_graph_kv_writes_;
  MetalTensor* in_kv_write_pos_ = nullptr;
  bool profiled_ = false;
  bool deferred_steps_supported_ = false;
  id<MTLSharedEvent> step_event_ = nil;
  std::array<DeferredStep, kMaxDeferredSteps> steps_;
  int64_t next_step_id_ = 0;
  int64_t next_provide_id_ = 0;
  int64_t next_wait_id_ = 0;
  int timing_steps_ = 0;
  int timing_inter_step_count_ = 0;
  double timing_gpu_sum_ms_ = 0.0;
  double timing_gpu_span_ms_ = 0.0;
  double timing_cb0_ms_ = 0.0;
  double timing_cb_last_ms_ = 0.0;
  double timing_intra_cb_gap_ms_ = 0.0;
  double timing_inter_step_gap_ms_ = 0.0;
  double timing_wakeup_ms_ = 0.0;
  double timing_enqueue_ms_ = 0.0;
  double timing_num_cbs_ = 0.0;
  double prev_step_gpu_end_sec_ = 0.0;
  std::vector<std::vector<float>> zero_token_inputs_;
  // `DecoderLayout::NumHeadInputs()` entries each.
  std::vector<MetalTensor*> in_head_;
  MetalTensor* out_logits_ = nullptr;
  std::vector<MetalTensor*> out_key_or_conv_;
  std::vector<MetalTensor*> out_val_or_rec_;
  std::vector<MetalTensor*> in_key_or_conv_;
  std::vector<MetalTensor*> in_val_or_rec_;
  std::vector<std::vector<float>> head_f32_scratch_;
  std::vector<std::vector<ml_drift::half>> head_f16_scratch_;
};

}  // namespace

namespace internal {

std::shared_ptr<MlDriftDeviceState> CreateMlDriftDeviceState(
    const MlDriftBackendOptions& options) {
  auto state = std::make_shared<MlDriftDeviceState>();
  const bool force_f32f16 =
      std::getenv("LRT_F32F16") != nullptr &&
      std::string_view(std::getenv("LRT_F32F16")) == "1";
  state->precision =
      options.use_fp16 ? (force_f32f16 ? ml_drift::CalculationsPrecision::kF32F16
                                       : ml_drift::CalculationsPrecision::kF16)
                       : ml_drift::CalculationsPrecision::kF32;
  state->allow_8bit_convs = options.allow_8bit_convs;
  // Every pass compiles a freshly built graph with `shared_weights`, so the
  // host copies of fused weights can be dropped once they are uploaded.
  state->shared_weights.release_fused_host_buffers = true;
  state->weight_cache_path = options.weight_cache_path;
  state->weight_cache_model_token = options.weight_cache_model_token;
  // OpenCL-only options.
  if (options.convert_weights_on_gpu || !options.program_cache_path.empty()) {
    ABSL_LOG_FIRST_N(INFO, 1) << "MlDriftBackendOptions::convert_weights_on_gpu and "
                                 "program_cache_path are OpenCL-only; ignoring them on Metal";
  }
  return state;
}

void SetMlDriftPerformanceReporting(MlDriftDeviceState& state, bool enabled) {
  state.performance_reporting = enabled;
}

absl::Status CheckMlDriftAvailable() {
  static const bool kHasMetalDevice = [] {
    @autoreleasepool {
      return MTLCreateSystemDefaultDevice() != nil;
    }
  }();
  if (kHasMetalDevice) return absl::OkStatus();
  return absl::FailedPreconditionError(
      "The ml_drift backend needs a Metal GPU and this machine has none "
      "(MTLCreateSystemDefaultDevice() returned nil).");
}

absl::Status ResetMlDriftDeviceState(const DecoderLayout& layout,
                                     int max_seq_len,
                                     MlDriftDeviceState* state) {
  @autoreleasepool {
    return state->Reset(layout, max_seq_len);
  }
}

absl::StatusOr<bool> TryCopyMlDriftDeviceConvRecurrentStates(
    MlDriftDeviceState* state,
    absl::Span<const std::pair<int, int>> src_to_dst_layers) {
  if (state == nullptr) return false;
  if (src_to_dst_layers.empty()) return true;
  if (!state->conv_recurrent_allocated || state->max_seq_len <= 0) {
    return false;
  }
  const int n_conv = static_cast<int>(state->conv_states.size());
  const int n_rec = static_cast<int>(state->recurrent_states.size());
  auto compatible_non_empty = [](const MetalTensor& src, const MetalTensor& dst) {
    const uint64_t size = src.GetMemorySizeInBytes();
    // Mirror the storage kinds `CopyGpuTensorFull` can blit, so an unsupported
    // pair falls back before any blit is encoded.
    const bool copyable =
        (IsMetalLinearBufferTensor(src) && IsMetalLinearBufferTensor(dst)) ||
        (IsTextureStorage(src.GetStorageType()) && src.GetTextureHandle() != nil &&
         dst.GetTextureHandle() != nil);
    return size > 0 && copyable && dst.GetMemorySizeInBytes() == size &&
           SameElementLayout(src.GetDescriptor(), dst.GetDescriptor()) &&
           src.GetDescriptor().GetBHWDCShape() == dst.GetDescriptor().GetBHWDCShape();
  };
  for (const auto& [src_l, dst_l] : src_to_dst_layers) {
    if (src_l < 0 || src_l >= n_conv || dst_l < 0 || dst_l >= n_conv ||
        src_l >= n_rec || dst_l >= n_rec) {
      return false;
    }
    if (!compatible_non_empty(state->conv_states[src_l], state->conv_states[dst_l])) {
      return false;
    }
    const bool src_has_rec = state->recurrent_states[src_l].GetMemorySizeInBytes() > 0;
    const bool dst_has_rec = state->recurrent_states[dst_l].GetMemorySizeInBytes() > 0;
    if (src_has_rec != dst_has_rec) return false;
    if (src_has_rec &&
        !compatible_non_empty(state->recurrent_states[src_l], state->recurrent_states[dst_l])) {
      return false;
    }
  }
  @autoreleasepool {
    id<MTLBlitCommandEncoder> blit_encoder = nil;
    auto close_blit = absl::MakeCleanup([&]() {
      if (blit_encoder != nil) {
        [blit_encoder endEncoding];
        blit_encoder = nil;
      }
    });
    for (const auto& [src_l, dst_l] : src_to_dst_layers) {
      LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
          state->env, state->conv_states[src_l], state->conv_states[dst_l], &blit_encoder));
      if (state->recurrent_states[src_l].GetMemorySizeInBytes() > 0) {
        LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(state->env, state->recurrent_states[src_l],
                                                     state->recurrent_states[dst_l],
                                                     &blit_encoder));
      }
    }
    if (blit_encoder != nil) {
      [blit_encoder endEncoding];
      blit_encoder = nil;
    }
    state->env.Flush();
  }
  return true;
}

absl::Status PrepareMlDriftDeviceStateForCompile(const DecoderLayout& layout,
                                                 int cache_len,
                                                 MlDriftDeviceState* state) {
  @autoreleasepool {
    return state->EnsureAllocated(layout, cache_len);
  }
}

bool UseMlDriftKvCacheWrites(const DecoderLayout& layout, int seq_len, int cache_len,
                             const MlDriftDeviceState* state) {
  // Only passes that `CompileMlDriftLayoutPass` binds to the device state.
  if (seq_len <= 0 || cache_len <= 0 || state == nullptr || !state->conv_recurrent_allocated ||
      state->num_layers != layout.num_layers() || state->max_seq_len != cache_len) {
    return false;
  }
  for (int l = 0; l < layout.num_layers(); ++l) {
    if (!layout.layers[l].IsKvCache()) continue;
    if (l >= static_cast<int>(state->key_caches.size()) ||
        l >= static_cast<int>(state->value_caches.size()) ||
        state->key_caches[l].GetBufferHandle() == nil ||
        state->value_caches[l].GetBufferHandle() == nil) {
      return false;
    }
  }
  if (const char* env = std::getenv("LRT_FUSED_KV_WRITE"); env != nullptr) {
    return absl::string_view(env) != "0";
  }
  return true;
}

namespace {

// Binds the in-graph KV cache writes of a decode pass to the device KV caches,
// mirroring the OpenCL backend so `EncodeStateOutputs` skips those layers.
absl::StatusOr<std::vector<bool>> BindInGraphKvCacheWrites(
    const DecoderLayout& layout, const ForwardGraph<MlDriftMixinTag>& graph,
    const MetalRunner& runner, MlDriftDeviceState& state,
    ml_drift::ExternalTensorsInfo* external_tensors) {
  std::vector<bool> in_graph_kv_writes(layout.num_layers(), false);
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache() || l >= static_cast<int>(graph.key_cache_writes.size()) ||
        l >= static_cast<int>(graph.value_cache_writes.size()) ||
        !graph.key_cache_writes[l].GetStatus().ok() ||
        !graph.value_cache_writes[l].GetStatus().ok()) {
      continue;
    }
    if (spec.sliding_window > 0 && !spec.ring_buffer_spare_slot) {
      return absl::InvalidArgumentError(
          absl::StrCat("Layer ", l,
                       " writes its ring-buffer KV cache in the graph without "
                       "LayerStateSpec::ring_buffer_spare_slot"));
    }
    bool compatible = true;
    std::string mismatches;
    for (const auto& [name, cache] :
         {std::pair<std::string, MetalTensor*>{absl::StrCat("key_cache_write_", l),
                                               &state.key_caches[l]},
          {absl::StrCat("value_cache_write_", l), &state.value_caches[l]}}) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::TensorDescriptor desc,
                                  runner.GetTensorDescriptor(name));
      const ml_drift::TensorDescriptor& cache_desc = cache->GetDescriptor();
      // Write-only textures that the graph writes through a linear buffer
      // need the cache to own an `MTLBuffer`; texture-only caches (e.g. on
      // non-Apple1 `kTexture2D` devices) have none.
      const bool needs_buffer_backing =
          desc.GetUseBufferForWriteOnlyTexture2d() ||
          desc.GetUseBufferForWriteOnlyImageBuffer();
      if (SameElementLayout(desc, cache_desc) &&
          desc.GetBHWDCShape() == cache_desc.GetBHWDCShape() &&
          (!needs_buffer_backing || cache->GetBufferHandle() != nil)) {
        continue;
      }
      compatible = false;
      absl::StrAppend(&mismatches, " ", name, " is [", DescribeTensor(desc),
                      "], the device cache is [", DescribeTensor(cache_desc), "].");
    }
    if (!compatible) {
      ABSL_LOG(WARNING) << "Layer " << l
                        << ": the in-graph KV cache writes do not match the "
                           "device caches; appending them after the graph."
                        << mismatches;
      continue;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::ValueId key_id,
                                runner.GetTensorValueId(absl::StrCat("key_cache_write_", l)));
    LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::ValueId value_id,
                                runner.GetTensorValueId(absl::StrCat("value_cache_write_", l)));
    external_tensors->immutable_tensors[key_id] = &state.key_caches[l];
    external_tensors->immutable_tensors[value_id] = &state.value_caches[l];
    in_graph_kv_writes[l] = true;
  }
  return in_graph_kv_writes;
}

struct MetalPreparedMlDriftPass : PreparedMlDriftPass {
  DecoderLayout layout;
  ForwardGraph<MlDriftMixinTag> graph;
  std::unique_ptr<MetalRunner> runner;
  ml_drift::ExternalTensorsInfo external_tensors;
  bool bind_device_state = false;
  std::vector<bool> in_graph_kv_writes;
  absl::Time prepare_start;
  absl::Duration prepare_time;
};

absl::StatusOr<std::unique_ptr<ForwardPass>> FinalizeOneMetalPass(
    MetalPreparedMlDriftPass& prep, std::shared_ptr<MlDriftDeviceState> state) {
  @autoreleasepool {
    LRT_TENSOR_RETURN_IF_ERROR(prep.runner->BuildModel(prep.external_tensors));
    MlDriftMetalEnvironment::ScopedResidencySet pass_residency_set;
    if (state != nullptr && state->env.use_residency_set()) {
      pass_residency_set = MlDriftMetalEnvironment::ScopedResidencySet(&state->env);
      pass_residency_set.AddInferenceContextResources(prep.runner->inference_context());
      pass_residency_set.Commit();
    }
    const double intermediate_mb =
        static_cast<double>(prep.runner->inference_context().GetIntermediateTensorsSize()) /
        (1024.0 * 1024.0);
    const double const_mb =
        static_cast<double>(prep.runner->inference_context().GetConstantTensorsSize()) /
        (1024.0 * 1024.0);
    // One line per compiled pass with the host time of every compile phase.
    ABSL_LOG(INFO) << "LRT_INIT_TIMING seq_len=" << prep.graph.seq_len
                   << " cache_len=" << prep.graph.cache_len
                   << " prepare_ms=" << absl::ToDoubleMilliseconds(prep.prepare_time) << " "
                   << prep.runner->CompileTimingString() << " in_graph_kv_writes="
                   << std::count(prep.in_graph_kv_writes.begin(), prep.in_graph_kv_writes.end(),
                                 true)
                   << " compile_ms=" << absl::ToDoubleMilliseconds(absl::Now() - prep.prepare_start)
                   << absl::StrFormat(" intermediate_mb=%.2f const_mb=%.2f ", intermediate_mb,
                                      const_mb)
                   << MetalMemoryString();
    auto pass = std::make_unique<MlDriftLayoutForwardPass>(
        std::move(prep.layout), std::move(prep.graph), std::move(prep.runner), std::move(state),
        std::move(pass_residency_set), prep.bind_device_state, std::move(prep.in_graph_kv_writes));
    LRT_TENSOR_RETURN_IF_ERROR(pass->InitPointers());
    pass->InitDeferredSteps();
    pass->ReleaseCompileTemporaries();
    return pass;
  }
}

}  // namespace

bool SupportsParallelMlDriftCompile() {
  return GetEnvBool("LRT_METAL_PARALLEL_COMPILE").value_or(true);
}

void AbortMlDriftWeightCache(MlDriftDeviceState* state) {
  if (state != nullptr) state->AbortWeightCache();
}

void BeginMlDriftCompileBatch(MlDriftDeviceState* /*state*/) {}

void EndMlDriftCompileBatch(MlDriftDeviceState* /*state*/) {}

absl::StatusOr<std::unique_ptr<PreparedMlDriftPass>> PrepareMlDriftLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftDeviceState> state) {
  // The KV caches the graph keeps as INT8 must be the INT8 device caches.
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache()) continue;
    for (const auto* list : {&graph.outputs.key_caches, &graph.outputs.value_caches,
                             &graph.inputs.key_caches, &graph.inputs.value_caches}) {
      if (l < static_cast<int>(list->size()) && (*list)[l].GetStatus().ok() &&
          ((*list)[l].GetType() == Type::kI8) != spec.int8_kv_cache) {
        return absl::InvalidArgumentError(
            absl::StrCat("Layer ", l, " keys / values are ", ToString((*list)[l].GetType()),
                         " but the layout's KV cache is ", spec.int8_kv_cache ? "INT8" : "float"));
      }
    }
  }
  @autoreleasepool {
    LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
    state->MaybeOpenWeightCache();
    absl::Cleanup abort_weight_cache = [&] { state->AbortWeightCache(); };
    std::vector<TensorHandle> runner_inputs = graph.input_handles;
    const bool has_kv_writes = graph.kv_write_pos.GetStatus().ok();
    const bool bind_device_state =
        state->conv_recurrent_allocated &&
        state->num_layers == layout.num_layers() &&
        (graph.cache_len == 0 ||
         (state->max_seq_len > 0 && graph.cache_len == state->max_seq_len));
    if (has_kv_writes && !(bind_device_state && graph.cache_len > 0 && graph.seq_len >= 1)) {
      return absl::InvalidArgumentError(
          "In-graph KV cache writes need a cached pass (seq_len >= 1) over the "
          "allocated device KV caches");
    }
    // Omit per-layer `key_l` / `value_l` outputs when in-graph KV writes will
    // land directly in buffer-backed device KV caches so `MemoryManager` does
    // not pin 20 separate prefill KV output tensors across the entire graph.
    absl::flat_hash_set<std::string> omitted_kv_outputs;
    if (has_kv_writes && bind_device_state) {
      for (int l = 0; l < layout.num_layers(); ++l) {
        const LayerStateSpec& spec = layout.layers[l];
        if (!spec.IsKvCache() || l >= static_cast<int>(graph.key_cache_writes.size()) ||
            l >= static_cast<int>(graph.value_cache_writes.size()) ||
            !graph.key_cache_writes[l].GetStatus().ok() ||
            !graph.value_cache_writes[l].GetStatus().ok()) {
          continue;
        }
        if (spec.sliding_window > 0 && !spec.ring_buffer_spare_slot) continue;
        if (state->key_caches[l].GetBufferHandle() != nil &&
            state->value_caches[l].GetBufferHandle() != nil) {
          omitted_kv_outputs.insert(absl::StrCat("key_", l));
          omitted_kv_outputs.insert(absl::StrCat("value_", l));
        }
      }
    }
    // Emit per-layer state outputs in ascending layer order BEFORE `logits` and
    // substitute `key_cache_writes[l]` / `value_cache_writes[l]` in place of
    // omitted `key_l` / `value_l` outputs. Because `GetExecutionPlan` lowers
    // `flat_outputs` in DFS order, keeping per-layer KV writes at their layer
    // position ensures `qsa_pack_kv_cache` runs inside layer `l` and frees
    // fused QKV/indexer intermediates before layer `l + 1` starts instead of
    // pinning them across all layers until the end of the graph.
    std::vector<TensorHandle> runner_outputs;
    runner_outputs.reserve(graph.output_handles.size() + graph.key_cache_writes.size() +
                           graph.value_cache_writes.size());
    absl::flat_hash_map<std::string, TensorHandle> kv_write_replacements;
    absl::flat_hash_set<std::string> emitted_kv_writes;
    if (has_kv_writes) {
      for (int l = 0; l < layout.num_layers(); ++l) {
        if (l < static_cast<int>(graph.key_cache_writes.size()) &&
            graph.key_cache_writes[l].GetStatus().ok()) {
          kv_write_replacements.emplace(absl::StrCat("key_", l), graph.key_cache_writes[l]);
        }
        if (l < static_cast<int>(graph.value_cache_writes.size()) &&
            graph.value_cache_writes[l].GetStatus().ok()) {
          kv_write_replacements.emplace(absl::StrCat("value_", l), graph.value_cache_writes[l]);
        }
      }
    }
    const TensorHandle* logits_out = nullptr;
    for (const TensorHandle& out : graph.output_handles) {
      if (out.GetName() == "logits") {
        logits_out = &out;
        continue;
      }
      const std::string out_name(out.GetName());
      if (!omitted_kv_outputs.contains(out_name)) {
        runner_outputs.push_back(out);
      }
      if (auto it = kv_write_replacements.find(out_name); it != kv_write_replacements.end()) {
        runner_outputs.push_back(it->second);
        emitted_kv_writes.insert(std::string(it->second.GetName()));
      }
    }
    if (has_kv_writes) {
      runner_inputs.push_back(graph.kv_write_pos);
      for (const auto* list : {&graph.key_cache_writes, &graph.value_cache_writes}) {
        for (const TensorHandle& t : *list) {
          if (t.GetStatus().ok() && !emitted_kv_writes.contains(t.GetName())) {
            runner_outputs.push_back(t);
          }
        }
      }
    }
    if (logits_out != nullptr) {
      runner_outputs.push_back(*logits_out);
    }
    auto runner = std::make_unique<MetalRunner>(std::move(runner_inputs), std::move(runner_outputs),
                                                state->precision, &state->env,
                                                &state->shared_weights, state->Use8BitConvs());
    if (state->performance_reporting) {
      runner->EnablePerformanceReporting();
    }
    const absl::Time prepare_start = absl::Now();
    LRT_TENSOR_RETURN_IF_ERROR(runner->Prepare());
    const absl::Duration prepare_time = absl::Now() - prepare_start;
    // The graph has been lowered into `runner`'s model builder; detach its
    // producers now so unfused host weight buffers are freed before GPU memory
    // is allocated.
    DetachCompiledGraphProducers(graph.output_handles);
    DetachCompiledGraphProducers(graph.key_cache_writes);
    DetachCompiledGraphProducers(graph.value_cache_writes);
    if (state->weight_cache_streamed && !state->weight_cache_status.ok()) {
      return state->weight_cache_status;
    }

    ml_drift::ExternalTensorsInfo external_tensors;
    std::vector<bool> in_graph_kv_writes(layout.num_layers(), false);
    if (bind_device_state) {
      auto bind_external = [&](const std::string& name, MetalTensor* tensor) -> absl::Status {
        absl::StatusOr<ml_drift::ValueId> id = runner->GetTensorValueId(name);
        if (!id.ok()) {
          if (absl::IsNotFound(id.status())) return absl::OkStatus();
          return id.status();
        }
        // The kernels address the external tensor with the descriptor the
        // GPU model assigned to `name`.
        LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::TensorDescriptor model_desc,
                                    runner->GetTensorDescriptor(name));
        const ml_drift::TensorDescriptor state_desc = tensor->GetDescriptor();
        if (!SameElementLayout(model_desc, state_desc) ||
            model_desc.GetBHWDCShape() != state_desc.GetBHWDCShape()) {
          return absl::FailedPreconditionError(absl::StrCat(
              "Cannot bind GPU state tensor '", name, "': the model expects ",
              DescribeTensor(model_desc), " but the state tensor is ",
              DescribeTensor(state_desc)));
        }
        external_tensors.immutable_tensors[*id] = tensor;
        return absl::OkStatus();
      };
      for (int l = 0; l < layout.num_layers(); ++l) {
        const LayerStateSpec& spec = layout.layers[l];
        if (spec.IsNone()) continue;
        if (spec.kind == LayerStateKind::kKvCache) {
          if (graph.cache_len > 0) {
            LRT_TENSOR_RETURN_IF_ERROR(bind_external(
                absl::StrCat("key_cache_", l), &state->key_caches[l]));
            LRT_TENSOR_RETURN_IF_ERROR(bind_external(
                absl::StrCat("value_cache_", l), &state->value_caches[l]));
          }
        } else {
          if (graph.cache_len == 0) {
            LRT_TENSOR_RETURN_IF_ERROR(bind_external(
                absl::StrCat("conv_state_", l), &state->conv_states[l]));
            if (spec.kind == LayerStateKind::kConvRecurrent) {
              LRT_TENSOR_RETURN_IF_ERROR(
                  bind_external(absl::StrCat("recurrent_state_", l),
                                &state->recurrent_states[l]));
            }
          } else {
            // Leave `conv_state_<l>` on an internal output tensor (matching
            // `seq_len > 1`) and copy it back in `EncodeStateOutputs`. Aliasing
            // it to `conv_state_in_<l>` introduces write-after-read hazards when
            // `conv_state_<l>` is written before a consumer reads
            // `conv_state_in_<l>` (e.g. decomposed state outputs scheduled before
            // `logits`), and inter-workgroup data races when sibling workgroups
            // share a key head in a fused decode conv kernel.
            LRT_TENSOR_RETURN_IF_ERROR(bind_external(
                absl::StrCat("conv_state_in_", l), &state->conv_states[l]));
            if (spec.kind == LayerStateKind::kConvRecurrent) {
              LRT_TENSOR_RETURN_IF_ERROR(
                  bind_external(absl::StrCat("recurrent_state_in_", l),
                                &state->recurrent_states[l]));
              LRT_TENSOR_RETURN_IF_ERROR(
                  bind_external(absl::StrCat("recurrent_state_", l),
                                &state->recurrent_states[l]));
            }
          }
        }
      }
      if (has_kv_writes) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            in_graph_kv_writes,
            BindInGraphKvCacheWrites(layout, graph, *runner, *state, &external_tensors));
        for (int l = 0; l < layout.num_layers(); ++l) {
          if (!in_graph_kv_writes[l] && omitted_kv_outputs.contains(absl::StrCat("key_", l))) {
            return absl::FailedPreconditionError(
                absl::StrCat("Layer ", l,
                             " omitted key/value graph outputs for in-graph KV writes but "
                             "BindInGraphKvCacheWrites could not bind the device caches"));
          }
        }
      }
    }

    auto prep = std::make_unique<MetalPreparedMlDriftPass>();
    prep->layout = layout;
    prep->graph = std::move(graph);
    prep->runner = std::move(runner);
    prep->external_tensors = std::move(external_tensors);
    prep->bind_device_state = bind_device_state;
    prep->in_graph_kv_writes = std::move(in_graph_kv_writes);
    prep->prepare_start = prepare_start;
    prep->prepare_time = prepare_time;
    std::move(abort_weight_cache).Cancel();
    return prep;
  }
}

absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> FinalizeMlDriftLayoutPasses(
    std::vector<std::unique_ptr<PreparedMlDriftPass>> prepared,
    std::shared_ptr<MlDriftDeviceState> state) {
  if (prepared.empty()) return std::vector<std::unique_ptr<ForwardPass>>{};
  absl::Cleanup abort_weight_cache = [&] { state->AbortWeightCache(); };
  const bool had_cold_cache_work = state->weight_cache != nullptr || state->weight_cache_streamed ||
                                   !state->pending_weight_cache_uploads.empty();
  const size_t initial_cache_misses = state->shared_weights.cache_misses;
  std::vector<MetalPreparedMlDriftPass*> items;
  items.reserve(prepared.size());
  absl::Time earliest_prepare = absl::InfiniteFuture();
  for (const auto& p : prepared) {
    auto* metal_prep = dynamic_cast<MetalPreparedMlDriftPass*>(p.get());
    if (metal_prep == nullptr) {
      return absl::InvalidArgumentError(
          "FinalizeMlDriftLayoutPasses received an incompatible prepared pass");
    }
    if (metal_prep->prepare_start < earliest_prepare) {
      earliest_prepare = metal_prep->prepare_start;
    }
    items.push_back(metal_prep);
  }
  LRT_TENSOR_RETURN_IF_ERROR(
      state->FlushBuiltWeightCacheForZeroCopy(absl::Now() - earliest_prepare));

  std::vector<absl::StatusOr<std::unique_ptr<ForwardPass>>> results(items.size());
  if (items.size() == 1) {
    results[0] = FinalizeOneMetalPass(*items[0], state);
  } else {
    ParallelFor(
        items.size(), /*min_grain=*/1,
        [&](size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            results[i] = FinalizeOneMetalPass(*items[i], state);
          }
        },
        /*max_threads=*/items.size());
  }
  std::vector<std::unique_ptr<ForwardPass>> passes;
  passes.reserve(results.size());
  for (auto& res : results) {
    if (!res.ok()) return res.status();
    passes.push_back(std::move(*res));
  }
  std::move(abort_weight_cache).Cancel();
  state->MaybeFinishWeightCache(absl::Now() - earliest_prepare);
  if (had_cold_cache_work || state->shared_weights.cache_misses > initial_cache_misses) {
    ReleaseAppleMallocPressure();
  }
  return passes;
}

absl::StatusOr<std::unique_ptr<ForwardPass>> CompileMlDriftLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftDeviceState> state) {
  LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<PreparedMlDriftPass> prep,
                              PrepareMlDriftLayoutPass(layout, std::move(graph), state));
  std::vector<std::unique_ptr<PreparedMlDriftPass>> batch;
  batch.push_back(std::move(prep));
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<ForwardPass>> passes,
                              FinalizeMlDriftLayoutPasses(std::move(batch), std::move(state)));
  return std::move(passes[0]);
}

size_t MlDriftWeightsCacheHits(const MlDriftDeviceState* state) {
  return state != nullptr ? state->shared_weights.cache_hits : 0;
}

size_t MlDriftWeightsCacheInserts(const MlDriftDeviceState* state) {
  return state != nullptr ? state->shared_weights.cache_misses : 0;
}

void MlDriftPreloadWeightCache(MlDriftDeviceState* state) {
  if (state == nullptr || state->weight_cache_path.empty() ||
      state->weight_cache_model_token.empty()) {
    return;
  }
  @autoreleasepool {
    if (!state->EnsureEnv().ok()) return;
    state->MaybeOpenWeightCache();
  }
}

bool MlDriftNeedsWeightCacheModelToken(const MlDriftDeviceState* state) {
  return state != nullptr && !state->weight_cache_path.empty() &&
         !state->weight_cache_opened && state->weight_cache_model_token.empty();
}

void EnsureMlDriftWeightCacheModelToken(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles,
    MlDriftDeviceState* state) {
  if (!MlDriftNeedsWeightCacheModelToken(state)) return;
  state->weight_cache_model_token =
      ml_drift_cache_internal::ResolveMlDriftWeightCacheModelToken(
          state->weight_cache_model_token, layout, output_handles);
}

bool MlDriftHasPreloadedWeight(const MlDriftDeviceState* state, absl::string_view name) {
  if (state == nullptr) return false;
  if (state->preloaded_exact_names.contains(name)) return true;
  return state->allow_preloaded_fused_stubs &&
         state->preloaded_fused_component_names.contains(name);
}

void MlDriftSharePreloadedWeights(const MlDriftDeviceState* src, MlDriftDeviceState* dst,
                                  absl::string_view weight_name) {
  if (src == nullptr || dst == nullptr || src == dst || weight_name.empty()) {
    return;
  }
  if (!src->env_initialized || src->precision != dst->precision) {
    return;
  }
  // `Use8BitConvsDeterministic()` reads the GPU info, so make sure `dst` (e.g.
  // a sibling drafter without its own weight cache) has its environment.
  @autoreleasepool {
    if (!dst->EnsureEnv().ok()) return;
  }
  if (src->Use8BitConvsDeterministic() != dst->Use8BitConvsDeterministic()) {
    return;
  }
  const std::string prefix = absl::StrCat(weight_name, ":");
  const std::string sum_i_name = absl::StrCat(weight_name, ".sum_i");
  auto matches = [&](absl::string_view key) {
    return key == weight_name || key == sum_i_name || absl::StartsWith(key, prefix);
  };
  // Once `src` has compiled a pass, its uploaded descriptors are stripped of
  // their host bytes; copying them would make `dst` fail to compile. Share
  // atomically only when every matched descriptor still has backing bytes.
  std::vector<std::string> keys;
  for (const auto& [key, desc] : src->shared_weights.descriptors) {
    if (!matches(key)) continue;
    if (dst->shared_weights.descriptors.contains(key)) continue;
    if (desc.GetData().empty() && !src->shared_weights.host_data.contains(key)) {
      return;
    }
    keys.push_back(key);
  }
  for (const std::string& key : keys) {
    dst->shared_weights.descriptors.emplace(key, src->shared_weights.descriptors.at(key));
    if (auto it = src->shared_weights.host_data.find(key);
        it != src->shared_weights.host_data.end()) {
      dst->shared_weights.host_data.insert_or_assign(key, it->second);
    }
    dst->persisted_weight_names.insert(key);
  }
  if (!keys.empty()) {
    dst->shared_weights.zero_copy_host_data =
        dst->shared_weights.zero_copy_host_data || src->shared_weights.zero_copy_host_data;
    if (src->preloaded_exact_names.contains(weight_name)) {
      dst->preloaded_exact_names.emplace(weight_name);
    }
  }
}

bool MlDriftSupportsDeviceMaskAndRope() {
  return GetEnvBool("LRT_METAL_DEVICE_MASK_ROPE").value_or(true);
}

// Same as the OpenCL backend's: serves `MlDriftDeviceState` stubs for the
// weights that the GPU already holds and records the weights of this pass, so
// that `Commit()` turns the ones uploaded by it into stubs.
class MlDriftCompileWeightSession::Impl : public ::litert::tensor::examples::TensorMapping {
 public:
  static constexpr size_t kMaxRetainedTinyBufferBytes = 65536;

  Impl(MlDriftDeviceState* state, ::litert::tensor::examples::TensorMapping* weights,
       bool kv_only_prefix)
      : state_(state),
        weights_(weights),
        kv_only_prefix_(kv_only_prefix),
        scope_retention_(/*retain_leaf_tensors=*/false),
        fused_stub_filter_([this](absl::string_view fused_name) {
          return state_ == nullptr ||
                 state_->shared_weights.descriptors.contains(fused_name) ||
                 cached_moe_base_names_.contains(fused_name);
        }) {
    if (state_ != nullptr) {
      const ml_drift::DataType expected_scale_type =
          ml_drift::DeduceDataTypeFromPrecision(state_->precision);
      for (const auto& [name, unused_desc] : state_->shared_weights.descriptors) {
        if (!absl::StrContains(name, ':')) continue;
        if (auto moe = ml_drift_cache_internal::ExtractCompleteMoeWeightBaseName(
                name, expected_scale_type, [&](absl::string_view k) {
                  return state_->shared_weights.descriptors.contains(k);
                });
            moe.has_value()) {
          cached_moe_base_names_.emplace(moe->base_name);
        }
      }
      prev_allow_fused_stubs_ = state_->allow_preloaded_fused_stubs;
      state_->allow_preloaded_fused_stubs = !kv_only_prefix_;
      if (state_->stub_cache_source != weights_) {
        state_->cached_weight_stubs.clear();
        state_->cached_fused_component_stubs.clear();
        state_->stub_cache_source = weights_;
      }
    }
    lazy_ = dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(weights_);
    if (lazy_ != nullptr) {
      prev_cache_loaded_ = lazy_->cache_loaded_tensors();
      lazy_->SetCacheLoadedTensors(false);
    }
  }

  ~Impl() override {
    if (state_ != nullptr) {
      state_->allow_preloaded_fused_stubs = prev_allow_fused_stubs_;
    }
    if (lazy_ != nullptr) {
      lazy_->SetCacheLoadedTensors(prev_cache_loaded_);
    }
  }

  absl::StatusOr<TensorHandle> Get(absl::string_view model_name) override {
    if (state_ != nullptr) {
      if (auto it = state_->cached_weight_stubs.find(model_name);
          it != state_->cached_weight_stubs.end()) {
        return it->second.Materialize();
      }
      if (!kv_only_prefix_) {
        if (auto it = state_->cached_fused_component_stubs.find(model_name);
            it != state_->cached_fused_component_stubs.end()) {
          return it->second.Materialize();
        }
      }
    }
    absl::StatusOr<TensorHandle> tensor = weights_->Get(model_name);
    if (!tensor.ok() || state_ == nullptr) return tensor;
    auto info = graph::GetInfo(tensor->GetRaw());
    if (!info.ok()) return tensor;
    MlDriftDeviceState::CachedWeightStub rec;
    rec.tensor_name = info->name;
    rec.type = info->type;
    rec.shape = info->shape;
    rec.quantization = info->quantization;
    if (info->buffer != nullptr) {
      if (absl::StatusOr<size_t> bytes = info->buffer->ByteSize();
          bytes.ok() && *bytes <= kMaxRetainedTinyBufferBytes) {
        rec.buffer = info->buffer;
      }
    }
    if (rec.buffer == nullptr) StripStubQuantization(rec);
    recorded_.insert_or_assign(std::string(model_name), std::move(rec));
    return tensor;
  }

  absl::Status Set(absl::string_view model_name, TensorHandle tensor) override {
    // Drop the stub recorded by an earlier `Get` so `Commit()` doesn't re-add it.
    recorded_.erase(model_name);
    if (state_ != nullptr) {
      state_->cached_weight_stubs.erase(model_name);
      state_->cached_fused_component_stubs.erase(model_name);
    }
    return weights_->Set(model_name, std::move(tensor));
  }

  void Commit() {
    if (state_ == nullptr || recorded_.empty()) return;
    absl::flat_hash_set<std::string> exact_names;
    absl::flat_hash_set<std::string> fused_component_names;
    const ml_drift::DataType expected_scale_type =
        ml_drift::DeduceDataTypeFromPrecision(state_->precision);
    auto record_cached = [&](absl::string_view logical_name) {
      if (absl::StrContains(logical_name, '+')) {
        for (absl::string_view part : absl::StrSplit(logical_name, '+')) {
          if (!part.empty() &&
              !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
            fused_component_names.emplace(part);
          }
        }
      } else {
        exact_names.emplace(logical_name);
      }
    };
    for (const auto& [name, unused_desc] : state_->shared_weights.descriptors) {
      if (absl::EndsWith(name, ".sum_i")) {
        continue;
      }
      if (absl::StrContains(name, ':')) {
        if (auto moe = ml_drift_cache_internal::ExtractCompleteMoeWeightBaseName(
                name, expected_scale_type, [&](absl::string_view k) {
                  return state_->shared_weights.descriptors.contains(k);
                });
            moe.has_value()) {
          record_cached(moe->base_name);
        }
        continue;
      }
      if (IsMissingCachedZpAdd(name, [&](const std::string& key) {
            return state_->shared_weights.descriptors.contains(key);
          })) {
        continue;
      }
      record_cached(name);
    }
    for (const std::string& exact : exact_names) {
      absl::string_view base = exact;
      if (absl::ConsumeSuffix(&base, ".gate") &&
          exact_names.contains(absl::StrCat(base, ".up"))) {
        fused_component_names.emplace(base);
      }
    }
    for (auto& [model_name, rec] : recorded_) {
      const bool is_exact = !rec.tensor_name.empty() && exact_names.contains(rec.tensor_name);
      const bool is_fused_component =
          !rec.tensor_name.empty() && fused_component_names.contains(rec.tensor_name);
      if (is_fused_component) {
        // Keep every component of a fused projection bufferless, including
        // tiny ones that would otherwise retain their host buffer: a group
        // that mixes host-backed and bufferless weights is not fused again
        // (`TryConcatConstantFcWeights`), and its unfused or differently fused
        // bufferless parts would not match any `shared_weights` descriptor.
        // Components that also have an exact descriptor (e.g. `k_proj` /
        // `v_proj` compiled unfused by a KV-only prefix pass) resolve from it
        // in every pass, so they are served as exact stubs.
        rec.buffer = nullptr;
        StripStubQuantization(rec);
        if (is_exact) {
          state_->cached_fused_component_stubs.erase(model_name);
          state_->cached_weight_stubs.insert_or_assign(model_name, std::move(rec));
        } else if (!kv_only_prefix_) {
          state_->cached_fused_component_stubs.insert_or_assign(model_name, std::move(rec));
        }
      } else if (rec.buffer != nullptr || is_exact) {
        if (rec.buffer == nullptr) StripStubQuantization(rec);
        state_->cached_weight_stubs.insert_or_assign(model_name, std::move(rec));
      }
    }
    recorded_.clear();
    // An earlier pass (e.g. a KV-only prefix pass that compiled `k_proj` /
    // `v_proj` unfused) may have cached retained tiny host buffers that are
    // now fused components; strip them so the group stays bufferless.
    for (auto it = state_->cached_weight_stubs.begin(); it != state_->cached_weight_stubs.end();) {
      MlDriftDeviceState::CachedWeightStub& stub = it->second;
      if (stub.buffer == nullptr || stub.tensor_name.empty() ||
          !fused_component_names.contains(stub.tensor_name)) {
        ++it;
        continue;
      }
      stub.buffer = nullptr;
      StripStubQuantization(stub);
      if (exact_names.contains(stub.tensor_name)) {
        ++it;
        continue;
      }
      state_->cached_fused_component_stubs.insert_or_assign(it->first, std::move(stub));
      state_->cached_weight_stubs.erase(it++);
    }
  }

 private:
  // Strips large block-32 scale/zero-point vectors from bufferless stubs;
  // subsequent passes resolve `:scale:`/`:zp:` directly from
  // `shared_weights.descriptors`.
  static void StripStubQuantization(MlDriftDeviceState::CachedWeightStub& rec) {
    if (rec.quantization == nullptr) return;
    auto bwq = rec.quantization->As<const BlockwiseQuantization>();
    if (!bwq.ok()) return;
    const bool materialized = bwq->IsMaterialized();
    if (materialized && bwq->scales.empty()) return;
    // An unmaterialized lazy weight only knows that its zero points may be
    // non-zero (`kMayHaveFloat`), so its stub stays symmetric:
    // `CreateScaleAndZeroPointToFCTensor` then binds the `:zp:` descriptor
    // of a bufferless stub only if Pass 1 stored one in
    // `shared_weights.descriptors`.
    ZeroPoints stub_zp;
    if (materialized && bwq->MayHaveFloatZeroPoints()) {
      stub_zp = ZeroPoints::Float(std::vector<float>{1.0f});
    } else if (materialized && bwq->HasIntegerZeroPoints()) {
      stub_zp = ZeroPoints::From(std::vector<int64_t>{1});
    }
    rec.quantization = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{}, std::move(stub_zp), bwq->block_size, bwq->quantized_dimension);
  }
  MlDriftDeviceState* state_ = nullptr;
  ::litert::tensor::examples::TensorMapping* weights_ = nullptr;
  ::litert::tensor::examples::LazyTensorMapping* lazy_ = nullptr;
  bool prev_cache_loaded_ = true;
  bool prev_allow_fused_stubs_ = true;
  bool kv_only_prefix_ = false;
  graph::ScopeBoundaryRetentionGuard scope_retention_;
  absl::flat_hash_set<std::string> cached_moe_base_names_;
  BufferlessFcFusionFilter fused_stub_filter_;
  absl::flat_hash_map<std::string, MlDriftDeviceState::CachedWeightStub> recorded_;
};

MlDriftCompileWeightSession::MlDriftCompileWeightSession(
    MlDriftDeviceState* state, ::litert::tensor::examples::TensorMapping* weights,
    bool kv_only_prefix)
    : impl_(std::make_unique<Impl>(state, weights, kv_only_prefix)) {}

MlDriftCompileWeightSession::~MlDriftCompileWeightSession() = default;

::litert::tensor::examples::TensorMapping& MlDriftCompileWeightSession::mapping() { return *impl_; }

void MlDriftCompileWeightSession::Commit() { impl_->Commit(); }

void PackMetalRowFloat32ForTesting(absl::Span<const float> src, int w, int c,
                                   absl::Span<float> dst) {
  if (w <= 0 || c <= 0) return;
  const size_t slices = static_cast<size_t>((c + 3) / 4);
  const size_t total_elems = slices * static_cast<size_t>(w) * 4;
  if (src.size() != static_cast<size_t>(w) * static_cast<size_t>(c) ||
      dst.size() < total_elems) {
    return;
  }
  PackRowFloat32(src, w, c, total_elems, dst.data());
}

void PackMetalRowFloat16ForTesting(absl::Span<const float> src, int w, int c,
                                   absl::Span<uint16_t> dst) {
  if (w <= 0 || c <= 0) return;
  const size_t slices = static_cast<size_t>((c + 3) / 4);
  const size_t total_elems = slices * static_cast<size_t>(w) * 4;
  if (src.size() != static_cast<size_t>(w) * static_cast<size_t>(c) ||
      dst.size() < total_elems) {
    return;
  }
  std::vector<ml_drift::half> tmp(total_elems);
  PackRowFloat16(src, w, c, total_elems, tmp.data());
  std::memcpy(dst.data(), tmp.data(), total_elems * sizeof(uint16_t));
}

}  // namespace internal
}  // namespace litert::tensor::models::common
