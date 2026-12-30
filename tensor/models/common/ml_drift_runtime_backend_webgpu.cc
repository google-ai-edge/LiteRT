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

// WebGPU (Dawn) implementation of the `ml_drift_runtime_backend.h`
// `internal::*WebGpu*` API, selected at runtime by
// `MlDriftBackendOptions::gpu_api`. It mirrors the Metal implementation in
// ml_drift_runtime_backend_metal.mm (same GPU-resident state layout, external
// tensor bindings and host I/O packing) with the queue operations replaced by
// WebGPU command encoders, `wgpu::Queue::WriteBuffer` uploads and mapped
// readback buffers, and the helper kernels (strided KV copy, argmax, top-k)
// written in WGSL.
//
// Every tensor uses BUFFER storage (`MlDriftWebGpuEnvironment::Options::
// force_buffer_storage`), so state copies are buffer copies.
//
// Decode steps are pipelined (`ForwardPass::SupportsDeferredSteps`) by
// recording the command buffers of step t + 1 while the GPU runs step t; they
// are submitted once the token inputs of step t + 1 are known.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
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
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/instance.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_api_util.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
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
#include "tensor/models/common/ml_drift_webgpu_buffers.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_webgpu_model_runner.h"
#include "tensor/runners/ml_drift/persistent_weight_cache.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor::models::common {

using WebGpuTensor = ::ml_drift::webgpu::SpatialTensor;

namespace ml_drift_webgpu_internal {

// `CompiledMlDriftModelRunner` over WebGPU.
class WebGpuRunner : public CompiledMlDriftModelRunner<MlDriftWebGpuBackend> {
 public:
  using CompiledMlDriftModelRunner<MlDriftWebGpuBackend>::
      CompiledMlDriftModelRunner;
};

// Number of model nodes per command buffer (`LRT_WEBGPU_NODES_PER_ENCODER`,
// default 64 like `ml_drift::webgpu::InferenceContext::AddToQueue`).
int NodesPerEncoder() {
  static const int kNodes = [] {
    const char* env = std::getenv("LRT_WEBGPU_NODES_PER_ENCODER");
    if (env != nullptr) {
      const int value = std::atoi(env);
      if (value > 0) return value;
    }
    return 64;
  }();
  return kNodes;
}

absl::StatusOr<wgpu::ComputePipeline> CreatePipeline(
    const wgpu::Device& device, const std::string& source,
    const char* entry_point) {
  wgpu::ShaderModule module =
      ::ml_drift::webgpu::CreateComputeShaderModule(device, source);
  if (!module) {
    return absl::InternalError(
        absl::StrCat("Failed to create the WGSL module of ", entry_point));
  }
  wgpu::ComputePipelineDescriptor desc;
  desc.compute.module = module;
  desc.compute.entryPoint = entry_point;
  wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&desc);
  if (!pipeline) {
    return absl::InternalError(
        absl::StrCat("Failed to create the WebGPU pipeline ", entry_point));
  }
  return pipeline;
}

// WGSL helper kernels of the runtime: strided 32-bit copies between two
// buffers (KV cache updates outside the graph), and greedy argmax and top-k
// over logits rows.
constexpr char kStridedCopySource[] = R"(
struct Params {
  src_offset : u32,
  dst_offset : u32,
  src_pitch : u32,
  dst_pitch : u32,
  row_words : u32,
  rows : u32,
  pad0 : u32,
  pad1 : u32,
};
@group(0) @binding(0) var<storage, read> src : array<u32>;
@group(0) @binding(1) var<storage, read_write> dst : array<u32>;
@group(0) @binding(2) var<uniform> p : Params;

@compute @workgroup_size(64, 4, 1)
fn lrt_strided_copy(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= p.row_words || gid.y >= p.rows) {
    return;
  }
  dst[p.dst_offset + gid.y * p.dst_pitch + gid.x] =
      src[p.src_offset + gid.y * p.src_pitch + gid.x];
}
)";

// `T` is replaced by `f32` or `f16`.
constexpr char kArgMaxSourceTemplate[] = R"(
struct Params {
  width : u32,
  channels : u32,
  row_start : u32,
  num_groups : u32,
  src_base : u32,
  cc4 : u32,
  pad0 : u32,
  pad1 : u32,
};
@group(0) @binding(0) var<storage, read> src : array<vec4<T>>;
@group(0) @binding(1) var<storage, read_write> out_val : array<f32>;
@group(0) @binding(2) var<storage, read_write> out_idx : array<i32>;
@group(0) @binding(3) var<uniform> p : Params;

var<workgroup> shared_val : array<f32, 256>;
var<workgroup> shared_idx : array<i32, 256>;

fn load(s : u32, row : u32) -> vec4<f32> {
  let total = (p.channels + 3u) >> 2u;
  if (p.cc4 != 0u) {
    return vec4<f32>(src[p.src_base + row * total + s]);
  }
  return vec4<f32>(src[p.src_base + s * p.width + row]);
}

// IEEE-754 bit-pattern NaN test: D3D12 disables IEEE strictness, so the
// compiler may fold `v != v` to false.
fn lrt_is_nan(v : f32) -> bool {
  let bits = bitcast<u32>(v);
  return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

// `i == channels` marks an empty slot: it never wins, and any non-NaN value
// beats it, including logits below -3.4e38 and -inf.
fn better(v : f32, i : i32, bv : f32, bi : i32) -> bool {
  let n = i32(p.channels);
  if (i >= n) { return false; }
  if (bi >= n) { return !lrt_is_nan(v); }
  return v > bv || (v == bv && i < bi);
}

// One workgroup of 256 threads reduces slices
// [group_x * 256, ...) with stride num_groups * 256 of row `row_start +
// group_y`; writes its best (value, index) at `group_y * num_groups +
// group_x`.
@compute @workgroup_size(256, 1, 1)
fn lrt_argmax_stage1(@builtin(local_invocation_index) tid : u32,
                     @builtin(workgroup_id) wg : vec3<u32>) {
  let row = p.row_start + wg.y;
  let full = p.channels >> 2u;
  let total = (p.channels + 3u) >> 2u;
  let step = p.num_groups * 256u;
  var best_v = -3.4e38;
  var best_i = i32(p.channels);
  for (var s = wg.x * 256u + tid; s < full; s += step) {
    let v = load(s, row);
    let c0 = i32(s << 2u);
    if (better(v.x, c0, best_v, best_i)) { best_v = v.x; best_i = c0; }
    if (better(v.y, c0 + 1, best_v, best_i)) { best_v = v.y; best_i = c0 + 1; }
    if (better(v.z, c0 + 2, best_v, best_i)) { best_v = v.z; best_i = c0 + 2; }
    if (better(v.w, c0 + 3, best_v, best_i)) { best_v = v.w; best_i = c0 + 3; }
  }
  if (full < total && wg.x == 0u && tid == 0u) {
    let v = load(full, row);
    let c_base = full << 2u;
    var lanes = array<f32, 4>(v.x, v.y, v.z, v.w);
    for (var rem = 0u; rem < 4u; rem++) {
      if (c_base + rem < p.channels) {
        let c = i32(c_base + rem);
        if (better(lanes[rem], c, best_v, best_i)) {
          best_v = lanes[rem];
          best_i = c;
        }
      }
    }
  }
  shared_val[tid] = best_v;
  shared_idx[tid] = best_i;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      let ov = shared_val[tid + stride];
      let oi = shared_idx[tid + stride];
      if (better(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
        shared_val[tid] = best_v;
        shared_idx[tid] = best_i;
      }
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let slot = wg.y * p.num_groups + wg.x;
    out_val[slot] = best_v;
    out_idx[slot] = best_i;
  }
}
)";

constexpr char kArgMaxStage2Source[] = R"(
struct Params {
  width : u32,
  channels : u32,
  row_start : u32,
  num_groups : u32,
  src_base : u32,
  cc4 : u32,
  pad0 : u32,
  pad1 : u32,
};
@group(0) @binding(0) var<storage, read> partial_val : array<f32>;
@group(0) @binding(1) var<storage, read> partial_idx : array<i32>;
@group(0) @binding(2) var<storage, read_write> out_idx : array<i32>;
@group(0) @binding(3) var<uniform> p : Params;

var<workgroup> shared_val : array<f32, 64>;
var<workgroup> shared_idx : array<i32, 64>;

// IEEE-754 bit-pattern NaN test: D3D12 disables IEEE strictness, so the
// compiler may fold `v != v` to false.
fn lrt_is_nan(v : f32) -> bool {
  let bits = bitcast<u32>(v);
  return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

// `i == channels` marks an empty slot: it never wins, and any non-NaN value
// beats it, including logits below -3.4e38 and -inf.
fn better(v : f32, i : i32, bv : f32, bi : i32) -> bool {
  let n = i32(p.channels);
  if (i >= n) { return false; }
  if (bi >= n) { return !lrt_is_nan(v); }
  return v > bv || (v == bv && i < bi);
}

@compute @workgroup_size(64, 1, 1)
fn lrt_argmax_stage2(@builtin(local_invocation_index) tid : u32,
                     @builtin(workgroup_id) wg : vec3<u32>) {
  let base = wg.y * p.num_groups;
  var best_v = -3.4e38;
  var best_i = i32(p.channels);
  if (tid < p.num_groups) {
    best_v = partial_val[base + tid];
    best_i = partial_idx[base + tid];
  }
  shared_val[tid] = best_v;
  shared_idx[tid] = best_i;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      let ov = shared_val[tid + stride];
      let oi = shared_idx[tid + stride];
      if (better(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
        shared_val[tid] = best_v;
        shared_idx[tid] = best_i;
      }
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    out_idx[wg.y] = select(0, best_i, best_i < i32(p.channels));
  }
}
)";

// Top-k (port of the OpenCL `lrt_topk_*` kernels): each workgroup sorts 1024
// (value, token) pairs in workgroup memory (bitonic; larger value, then
// smaller token; NaN logits after real values, padding last) and keeps the
// first `k`. `LOAD_VAL(i)` / `LOAD_ID(i)` and the source bindings are
// substituted per variant.
constexpr char kTopKSourceTemplate[] = R"(
struct Params {
  n : u32,
  k : u32,
  src_base : u32,
  pad0 : u32,
};
SOURCE_BINDINGS
@group(0) @binding(2) var<storage, read_write> out_val : array<f32>;
@group(0) @binding(3) var<storage, read_write> out_id : array<i32>;
@group(0) @binding(4) var<uniform> p : Params;

var<workgroup> vals : array<f32, 1024>;
var<workgroup> ids : array<i32, 1024>;

// IEEE-754 bit-pattern NaN test: D3D12 disables IEEE strictness, so the
// compiler may fold `v != v` to false.
fn lrt_is_nan(v : f32) -> bool {
  let bits = bitcast<u32>(v);
  return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

// 0 for a real value, 1 for a NaN logit of a real token, 2 for padding
// (token -1).
fn rank_class(v : f32, i : i32) -> i32 {
  if (i < 0) {
    return 2;
  }
  if (lrt_is_nan(v)) {
    return 1;
  }
  return 0;
}

fn before(va : f32, ia : i32, vb : f32, ib : i32) -> bool {
  let ca = rank_class(va, ia);
  let cb = rank_class(vb, ib);
  if (ca != cb) {
    return ca < cb;
  }
  if (ca == 0) {
    return va > vb || (va == vb && ia < ib);
  }
  return ca == 1 && ia < ib;
}

@compute @workgroup_size(256, 1, 1)
fn lrt_topk(@builtin(local_invocation_index) tid : u32,
            @builtin(workgroup_id) wg : vec3<u32>) {
  let base = wg.x * 1024u;
  for (var j = tid; j < 1024u; j += 256u) {
    let i = base + j;
    if (i < p.n) {
      vals[j] = LOAD_VAL(i);
      ids[j] = LOAD_ID(i);
    } else {
      vals[j] = 0.0;
      ids[j] = -1;
    }
  }
  workgroupBarrier();
  for (var size = 2u; size <= 1024u; size = size << 1u) {
    for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {
      for (var t = tid; t < 512u; t += 256u) {
        let a = 2u * stride * (t / stride) + t % stride;
        let b = a + stride;
        let va = vals[a];
        let vb = vals[b];
        let ia = ids[a];
        let ib = ids[b];
        let b_first = before(vb, ib, va, ia);
        let a_first = before(va, ia, vb, ib);
        if (select(a_first, b_first, (a & size) == 0u)) {
          vals[a] = vb;
          vals[b] = va;
          ids[a] = ib;
          ids[b] = ia;
        }
      }
      workgroupBarrier();
    }
  }
  for (var r = tid; r < p.k; r += 256u) {
    out_val[wg.x * p.k + r] = vals[r];
    out_id[wg.x * p.k + r] = ids[r];
  }
}
)";

std::string Substitute(absl::string_view src,
                       absl::Span<const std::pair<absl::string_view,
                                                  absl::string_view>>
                           replacements) {
  std::string out(src);
  for (const auto& [from, to] : replacements) {
    size_t pos = 0;
    while ((pos = out.find(from, pos)) != std::string::npos) {
      out.replace(pos, from.size(), to);
      pos += to.size();
    }
  }
  return out;
}

// A uniform buffer write that a recorded (not yet submitted) step applies
// right before its submission.
struct ParamWrite {
  wgpu::Buffer buffer;
  std::array<uint32_t, 8> values;
};

class HelperKernels {
 public:
  static constexpr uint32_t kArgMaxNumGroups = 64u;
  static constexpr uint32_t kArgMaxTwoStageMinChannels = 16384u;
  static constexpr int kTopKGroup = 1024;
  static constexpr int kMaxTopK = 256;

  absl::Status Init(const ml_drift::webgpu::Environment& env, bool has_f16) {
    if (strided_copy_) return absl::OkStatus();
    env_ = &env;
    const wgpu::Device& device = env.device();
    has_f16_ = has_f16;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        strided_copy_,
        CreatePipeline(device, kStridedCopySource, "lrt_strided_copy"));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        argmax_stage1_f32_,
        CreatePipeline(device,
                       Substitute(kArgMaxSourceTemplate, {{"<T>", "<f32>"}}),
                       "lrt_argmax_stage1"));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        argmax_stage2_,
        CreatePipeline(device, kArgMaxStage2Source, "lrt_argmax_stage2"));
    const std::string topk_values_bindings =
        "@group(0) @binding(0) var<storage, read> src : array<SRC_T>;\n"
        "@group(0) @binding(1) var<storage, read> src_id_unused : "
        "array<i32>;\n";
    LRT_TENSOR_ASSIGN_OR_RETURN(
        topk_f32_,
        CreatePipeline(
            device,
            Substitute(kTopKSourceTemplate,
                       {{"SOURCE_BINDINGS", topk_values_bindings},
                        {"SRC_T", "f32"},
                        {"LOAD_VAL(i)", "f32(src[p.src_base + i])"},
                        {"LOAD_ID(i)",
                         "(i32(i) + 0 * src_id_unused[0])"}}),
            "lrt_topk"));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        topk_pairs_,
        CreatePipeline(
            device,
            Substitute(
                kTopKSourceTemplate,
                {{"SOURCE_BINDINGS",
                  "@group(0) @binding(0) var<storage, read> src : "
                  "array<f32>;\n"
                  "@group(0) @binding(1) var<storage, read> src_id : "
                  "array<i32>;\n"},
                 {"LOAD_VAL(i)", "src[i]"},
                 {"LOAD_ID(i)", "src_id[i]"}}),
            "lrt_topk"));
    if (has_f16_) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          argmax_stage1_f16_,
          CreatePipeline(
              device,
              absl::StrCat("enable f16;\n",
                           Substitute(kArgMaxSourceTemplate,
                                      {{"<T>", "<f16>"}})),
              "lrt_argmax_stage1"));
      LRT_TENSOR_ASSIGN_OR_RETURN(
          topk_f16_,
          CreatePipeline(
              device,
              absl::StrCat(
                  "enable f16;\n",
                  Substitute(kTopKSourceTemplate,
                             {{"SOURCE_BINDINGS", topk_values_bindings},
                              {"SRC_T", "f16"},
                              {"LOAD_VAL(i)", "f32(src[p.src_base + i])"},
                              {"LOAD_ID(i)",
                               "(i32(i) + 0 * src_id_unused[0])"}})),
              "lrt_topk"));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        dummy_ids_,
        CreateCheckedBuffer(env, {.usage = wgpu::BufferUsage::Storage,
                                  .size = 16}));
    return absl::OkStatus();
  }

  bool has_f16() const { return has_f16_; }

  // Encodes a copy of `rows` rows of `row_words` 32-bit words from `src` (at
  // word `src_offset`, rows `src_pitch` words apart) to `dst`, using the
  // uniform buffer `params` (16 + 16 bytes) and bind group cache `*bind_group`
  // (created on first use for these buffers).
  // With `deferred_params`, the parameters are appended to it instead of
  // written now.
  absl::Status EncodeStridedCopy(const wgpu::Queue& queue,
                                 wgpu::ComputePassEncoder& pass,
                                 const wgpu::Buffer& src,
                                 const wgpu::Buffer& dst,
                                 const wgpu::Buffer& params,
                                 wgpu::BindGroup* bind_group,
                                 uint32_t src_offset, uint32_t dst_offset,
                                 uint32_t src_pitch, uint32_t dst_pitch,
                                 uint32_t row_words, uint32_t rows,
                                 std::vector<ParamWrite>* deferred_params) {
    if (!*bind_group) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          *bind_group,
          MakeBindGroup(*env_, strided_copy_, {src, dst, params}));
    }
    const std::array<uint32_t, 8> values = {
        src_offset, dst_offset, src_pitch, dst_pitch, row_words, rows, 0, 0};
    if (deferred_params != nullptr) {
      deferred_params->push_back({params, values});
    } else {
      queue.WriteBuffer(params, 0, values.data(), sizeof(values));
    }
    pass.SetPipeline(strided_copy_);
    pass.SetBindGroup(0, *bind_group);
    pass.DispatchWorkgroups(ml_drift::DivideRoundUp(row_words, 64u),
                            ml_drift::DivideRoundUp(rows, 4u), 1);
    return absl::OkStatus();
  }

  const wgpu::ComputePipeline& strided_copy() const { return strided_copy_; }
  const wgpu::ComputePipeline* argmax_stage1(ml_drift::DataType type) const {
    if (type == ml_drift::DataType::kFloat32) return &argmax_stage1_f32_;
    if (type == ml_drift::DataType::kFloat16 && has_f16_) {
      return &argmax_stage1_f16_;
    }
    return nullptr;
  }
  const wgpu::ComputePipeline& argmax_stage2() const { return argmax_stage2_; }
  const wgpu::ComputePipeline* topk(ml_drift::DataType type) const {
    if (type == ml_drift::DataType::kFloat32) return &topk_f32_;
    if (type == ml_drift::DataType::kFloat16 && has_f16_) return &topk_f16_;
    return nullptr;
  }
  const wgpu::ComputePipeline& topk_pairs() const { return topk_pairs_; }
  const wgpu::Buffer& dummy_ids() const { return dummy_ids_; }

 private:
  // Set by `Init`; outlives the kernels (`MlDriftWebGpuDeviceState::env`).
  const ml_drift::webgpu::Environment* env_ = nullptr;
  bool has_f16_ = false;
  wgpu::ComputePipeline strided_copy_;
  wgpu::ComputePipeline argmax_stage1_f32_;
  wgpu::ComputePipeline argmax_stage1_f16_;
  wgpu::ComputePipeline argmax_stage2_;
  wgpu::ComputePipeline topk_f32_;
  wgpu::ComputePipeline topk_f16_;
  wgpu::ComputePipeline topk_pairs_;
  wgpu::Buffer dummy_ids_;
};

}  // namespace ml_drift_webgpu_internal

using ml_drift_webgpu_internal::HelperKernels;
using ml_drift_webgpu_internal::ParamWrite;
using ml_drift_webgpu_internal::WebGpuRunner;

namespace {

// Returns true if `<name>:zp:` and `<name>.sum_i` are cached without
// `<name>:zp_add:`. Long-prefill INT8-activation convolutions need the
// additive zero point, which is only materialized from a host-backed weight,
// so such a weight must not be served as a bufferless stub (same as the
// OpenCL and Metal backends). FP16 runs may persist FP32 parameters.
template <typename ContainsFn>
bool IsMissingCachedZpAdd(absl::string_view name, ContainsFn contains) {
  const auto has_param = [&](absl::string_view kind) {
    return contains(absl::StrCat(
               name, kind, static_cast<int>(ml_drift::DataType::kFloat16))) ||
           contains(absl::StrCat(
               name, kind, static_cast<int>(ml_drift::DataType::kFloat32)));
  };
  return has_param(":zp:") && contains(absl::StrCat(name, ".sum_i")) &&
         !has_param(":zp_add:");
}

bool SameStorage(const WebGpuTensor& a, const WebGpuTensor& b) {
  if (&a == &b) return true;
  return a.GetBufferHandle() != nullptr &&
         a.GetBufferHandle().Get() == b.GetBufferHandle().Get() &&
         a.offset() == b.offset();
}

size_t PixelBytes(const WebGpuTensor& tensor) {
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

uint64_t Align4(uint64_t size) { return (size + 3) & ~uint64_t{3}; }

// The first `size` bytes of the mapped `buffer`. Dawn returns no range (e.g.
// after a device loss or when the buffer was destroyed) even when the map
// succeeded.
absl::StatusOr<const void*> MappedReadback(const wgpu::Buffer& buffer,
                                           uint64_t size) {
  const void* data = buffer.GetConstMappedRange(0, size);
  if (data == nullptr) {
    return absl::InternalError(absl::StrCat("The mapped range of a ", size,
                                            "-byte WebGPU readback is null"));
  }
  return data;
}

absl::Status ZeroGpuTensor(wgpu::CommandEncoder& encoder,
                           const WebGpuTensor& tensor) {
  if (!IsWebGpuLinearBufferTensor(tensor)) {
    return absl::UnimplementedError("ZeroGpuTensor: needs BUFFER storage");
  }
  const uint64_t size = Align4(tensor.GetMemorySizeInBytes());
  if (tensor.offset() % 4 != 0 ||
      tensor.offset() + size > tensor.GetBufferHandle().GetSize()) {
    return absl::InternalError("ZeroGpuTensor: unaligned tensor");
  }
  encoder.ClearBuffer(tensor.GetBufferHandle(), tensor.offset(), size);
  return absl::OkStatus();
}

absl::Status CopyGpuTensorFull(wgpu::CommandEncoder& encoder,
                               const WebGpuTensor& src, WebGpuTensor& dst) {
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
  if (!IsWebGpuLinearBufferTensor(src) || !IsWebGpuLinearBufferTensor(dst)) {
    return absl::UnimplementedError(
        "CopyGpuTensorFull: unsupported WebGPU storage combination");
  }
  encoder.CopyBufferToBuffer(src.GetBufferHandle(), src.offset(),
                             dst.GetBufferHandle(), dst.offset(), Align4(size));
  return absl::OkStatus();
}

// Cached strided-copy bindings of one KV range copy of a pass.
struct StridedCopyBinding {
  wgpu::Buffer params;
  wgpu::BindGroup bind_group;
};

absl::Status CopyKvRangeToGpuCache(MlDriftWebGpuEnvironment& env,
                                   HelperKernels& kernels,
                                   wgpu::ComputePassEncoder& pass,
                                   StridedCopyBinding& binding,
                                   const WebGpuTensor& src,
                                   WebGpuTensor& dst_cache, int src_start_pos,
                                   int dst_start_pos, int copy_len,
                                   std::vector<ParamWrite>* deferred_params) {
  const int src_width = src.Width();
  const int dst_width = dst_cache.Width();
  // In 64 bits: `start_pos + copy_len` can't overflow and wrap past the check
  // (the strided copy then writes out of bounds without robustness checks).
  const int64_t src_end = int64_t{src_start_pos} + copy_len;
  const int64_t dst_end = int64_t{dst_start_pos} + copy_len;
  if (src_start_pos < 0 || dst_start_pos < 0 || copy_len <= 0 ||
      src_end > src_width || dst_end > dst_width) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CopyKvRangeToGpuCache: src [", src_start_pos, ", ", src_end,
        ") / dst [", dst_start_pos, ", ", dst_end,
        ") out of range for widths (", src_width, ", ", dst_width, ")"));
  }
  if (src.Height() != dst_cache.Height() ||
      src.Slices() != dst_cache.Slices() || src.Batch() != 1 ||
      dst_cache.Batch() != 1 || src.Depth() != 1 || dst_cache.Depth() != 1 ||
      !SameElementLayout(src.GetDescriptor(), dst_cache.GetDescriptor()) ||
      !IsWebGpuLinearBufferTensor(src) ||
      !IsWebGpuLinearBufferTensor(dst_cache)) {
    return absl::InvalidArgumentError(
        absl::StrCat("CopyKvRangeToGpuCache: incompatible tensors ",
                     DescribeTensor(src.GetDescriptor()), " and cache ",
                     DescribeTensor(dst_cache.GetDescriptor())));
  }
  const size_t pixel_bytes = PixelBytes(dst_cache);
  if (pixel_bytes % 4 != 0 || src.offset() % 4 != 0 ||
      dst_cache.offset() % 4 != 0) {
    return absl::UnimplementedError(
        "CopyKvRangeToGpuCache: pixel size and offsets must be multiples of 4 "
        "bytes");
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
  const uint64_t row_words = group * pixel_words;
  const uint64_t src_offset_words =
      src.offset() / 4 + static_cast<uint64_t>(src_start_pos) * row_words;
  const uint64_t dst_offset_words =
      dst_cache.offset() / 4 + static_cast<uint64_t>(dst_start_pos) * row_words;
  const uint64_t src_pitch_words = static_cast<uint64_t>(src_width) * row_words;
  const uint64_t dst_pitch_words = static_cast<uint64_t>(dst_width) * row_words;
  const uint64_t copy_words = static_cast<uint64_t>(copy_len) * row_words;
  constexpr uint64_t kMaxWords = std::numeric_limits<uint32_t>::max();
  if (src_offset_words > kMaxWords || dst_offset_words > kMaxWords ||
      src_pitch_words > kMaxWords || dst_pitch_words > kMaxWords ||
      copy_words > kMaxWords || rows > kMaxWords) {
    return absl::InvalidArgumentError(
        "CopyKvRangeToGpuCache: copy geometry exceeds 32-bit word offsets");
  }
  if (!binding.params) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        binding.params,
        ml_drift_webgpu_internal::CreateCheckedBuffer(
            env, {.usage = wgpu::BufferUsage::Uniform |
                           wgpu::BufferUsage::CopyDst,
                  .size = 32}));
  }
  return kernels.EncodeStridedCopy(
      env.queue(), pass, src.GetBufferHandle(), dst_cache.GetBufferHandle(),
      binding.params, &binding.bind_group,
      static_cast<uint32_t>(src_offset_words),
      static_cast<uint32_t>(dst_offset_words),
      static_cast<uint32_t>(src_pitch_words),
      static_cast<uint32_t>(dst_pitch_words), static_cast<uint32_t>(copy_words),
      static_cast<uint32_t>(rows), deferred_params);
}

inline ml_drift::half FloatToHalfClamped(float v) {
  return ml_drift::half(
      std::clamp(v, -ml_drift::kMaxHalf, ml_drift::kMaxHalf));
}

// True for [1, 1, W, C] tensors in a linear buffer with the default (DCHWBC4)
// layout: element (w, c) lives at ((c / 4) * W + w) * 4 + c % 4.
bool IsPackedRowTensor(const WebGpuTensor& tensor) {
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  return shape.b == 1 && shape.h == 1 && shape.d == 1 &&
         IsWebGpuLinearBufferTensor(tensor) &&
         !tensor.GetDescriptor().IsCC4Layout();
}

constexpr int kPackTileS = 32;
constexpr int kPackTileW = 32;
constexpr size_t kPackParallelMinElems = 65536;

// Packs `[W, C]` row-major floats into ML Drift's `[S, W, 4]` PHWC4 layout
// using cache-blocked 32x32 slice-token tiles and parallel slice chunks.
template <typename Dst, typename Store4Fn, typename ToDstFn>
void PackRowTiled(const float* src_ptr, int W, int C, Dst* dst_ptr,
                  const Store4Fn& store4, const ToDstFn& to_dst) {
  const int full_slices = C / 4;
  const size_t num_s_tiles =
      static_cast<size_t>((full_slices + kPackTileS - 1) / kPackTileS);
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
                   src_ptr + static_cast<size_t>(w) * C +
                       static_cast<size_t>(s) * 4);
          }
        }
      }
    }
  };
  const size_t total_elems = static_cast<size_t>(W) * C;
  if (total_elems >= kPackParallelMinElems && num_s_tiles >= 4) {
    ParallelFor(num_s_tiles, /*min_grain=*/1, pack_tile_range,
                /*max_threads=*/8);
  } else if (num_s_tiles > 0) {
    pack_tile_range(0, num_s_tiles);
  }
  if (C % 4 != 0) {
    Dst* out_slice = dst_ptr + static_cast<size_t>(full_slices) * W * 4;
    const int rem_count = C % 4;
    for (int w = 0; w < W; ++w) {
      Dst* out4 = out_slice + static_cast<size_t>(w) * 4;
      const float* row = src_ptr + static_cast<size_t>(w) * C +
                         static_cast<size_t>(full_slices) * 4;
      for (int rem = 0; rem < rem_count; ++rem) out4[rem] = to_dst(row[rem]);
      for (int rem = rem_count; rem < 4; ++rem) out4[rem] = Dst(0.0f);
    }
  }
}

// Packs `src` (`[W, C]` row-major) into `*dst` in the PHWC4 layout of
// `tensor` (FP32 or FP16).
absl::Status PackRow(const WebGpuTensor& tensor, absl::Span<const float> src,
                     std::vector<uint8_t>* dst) {
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  const int W = shape.w;
  const int C = shape.c;
  const int slices = ml_drift::DivideRoundUp(C, 4);
  const size_t total_elems = static_cast<size_t>(slices) * W * 4;
  if (src.size() != static_cast<size_t>(W) * C) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PackRow: got ", src.size(), " values for a [", W, ", ", C,
        "] tensor"));
  }
  if (tensor.GetDataType() == ml_drift::DataType::kFloat32) {
    dst->resize(total_elems * sizeof(float));
    float* out = reinterpret_cast<float*>(dst->data());
    if (W == 1) {
      absl::c_copy(src, out);
      std::fill(out + C, out + total_elems, 0.0f);
      return absl::OkStatus();
    }
    PackRowTiled(
        src.data(), W, C, out,
        [](float* out4, const float* in4) {
          std::memcpy(out4, in4, 4 * sizeof(float));
        },
        [](float v) { return v; });
    return absl::OkStatus();
  }
  if (tensor.GetDataType() == ml_drift::DataType::kFloat16) {
    dst->resize(total_elems * sizeof(ml_drift::half));
    ml_drift::half* out = reinterpret_cast<ml_drift::half*>(dst->data());
    if (W == 1) {
      for (int c = 0; c < C; ++c) out[c] = FloatToHalfClamped(src[c]);
      for (size_t c = C; c < total_elems; ++c) out[c] = ml_drift::half(0.0f);
      return absl::OkStatus();
    }
    PackRowTiled(
        src.data(), W, C, out,
        [](ml_drift::half* out4, const float* in4) {
          out4[0] = FloatToHalfClamped(in4[0]);
          out4[1] = FloatToHalfClamped(in4[1]);
          out4[2] = FloatToHalfClamped(in4[2]);
          out4[3] = FloatToHalfClamped(in4[3]);
        },
        FloatToHalfClamped);
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError("PackRow: unsupported dtype");
}

// Writes the row-major floats `src` into `tensor` (packing them into its
// layout), via `scratch`.
absl::Status UploadFloatInput(MlDriftWebGpuEnvironment& env,
                              WebGpuTensor& tensor,
                              absl::Span<const float> src,
                              std::vector<uint8_t>* scratch) {
  const ml_drift::BHWDC shape = tensor.GetDescriptor().GetBHWDCShape();
  if (shape.b < 0 || shape.h < 0 || shape.w < 0 || shape.d < 0 || shape.c < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UploadFloatInput: invalid tensor shape (", shape.b, ", ", shape.h,
        ", ", shape.w, ", ", shape.d, ", ", shape.c, ")"));
  }
  uint64_t expected_elems = 1;
  for (const int dim : {shape.b, shape.h, shape.w, shape.d, shape.c}) {
    const uint64_t d = static_cast<uint64_t>(dim);
    if (d != 0 && expected_elems > std::numeric_limits<uint64_t>::max() / d) {
      return absl::InvalidArgumentError(
          "UploadFloatInput: tensor element count overflow");
    }
    expected_elems *= d;
  }
  if (static_cast<uint64_t>(src.size()) != expected_elems) {
    return absl::InvalidArgumentError(absl::StrCat(
        "UploadFloatInput: got ", src.size(), " values for a [", shape.b, ", ",
        shape.h, ", ", shape.w, ", ", shape.d, ", ", shape.c, "] tensor"));
  }
  if (IsPackedRowTensor(tensor) &&
      (tensor.GetDataType() == ml_drift::DataType::kFloat32 ||
       tensor.GetDataType() == ml_drift::DataType::kFloat16)) {
    LRT_TENSOR_RETURN_IF_ERROR(PackRow(tensor, src, scratch));
    return WriteWebGpuTensorBytes(env, tensor, scratch->data(),
                                  std::min<size_t>(
                                      scratch->size(),
                                      tensor.GetMemorySizeInBytes()));
  }
  ml_drift::TensorDescriptor desc = tensor.GetDescriptor();
  desc.UploadData(src.data());
  return MlDriftWebGpuBackend::UploadTensorDescriptorData(&tensor, &env, desc);
}

absl::Status UploadKvWritePos(MlDriftWebGpuEnvironment& env,
                              WebGpuTensor& tensor, int32_t start_pos) {
  const std::array<int32_t, 4> pos = {start_pos, 0, 0, 0};
  return WriteWebGpuTensorBytes(env, tensor, pos.data(), sizeof(pos));
}

// A host-readable copy target, (re)allocated to at least `size` bytes.
absl::Status EnsureReadback(const ml_drift::webgpu::Environment& env,
                            uint64_t size, wgpu::Buffer* buffer) {
  if (*buffer && buffer->GetSize() >= Align4(size)) return absl::OkStatus();
  return ml_drift_webgpu_internal::ReplaceBuffers(
      env,
      {{.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
        .size = size}},
      {buffer});
}

// The outcome of a `MapAsync`, written by its callback.
struct MapResult {
  wgpu::MapAsyncStatus status = wgpu::MapAsyncStatus::Error;
  std::string message;
};

// An in-flight `MapAsync` of a readback buffer. The callback owns a reference
// to `result` (captured by value), so it stays valid if the `PendingMap` is
// destroyed before Dawn runs or cancels the callback (e.g. after `FinishMap`
// timed out, when the buffer or device is destroyed later).
struct PendingMap {
  wgpu::Future future;
  std::shared_ptr<MapResult> result;
  bool pending = false;
};

void StartMap(const wgpu::Buffer& buffer, uint64_t size, PendingMap* map) {
  map->pending = true;
  map->result = std::make_shared<MapResult>();
  map->future = buffer.MapAsync(
      wgpu::MapMode::Read, 0, Align4(size), wgpu::CallbackMode::WaitAnyOnly,
      [result = map->result](wgpu::MapAsyncStatus status,
                             wgpu::StringView message) {
        result->status = status;
        result->message = std::string(std::string_view(message));
      });
}

// Drops a readback buffer whose map failed or timed out, so that it isn't
// reused while still map-pending or mapped (`EnsureReadback` creates another).
void DiscardReadback(wgpu::Buffer* buffer) {
  if (*buffer) {
    buffer->Unmap();
    *buffer = nullptr;
  }
}

// Waits for `map`; then the buffer's mapped range is readable until `Unmap()`.
absl::Status FinishMap(const wgpu::Device& device, PendingMap* map) {
  if (!map->pending) {
    return absl::FailedPreconditionError("No pending readback");
  }
  map->pending = false;
  LRT_TENSOR_RETURN_IF_ERROR(::ml_drift::webgpu::Instance::Wait(
      device, map->future, absl::Seconds(120)));
  if (map->result->status != wgpu::MapAsyncStatus::Success) {
    return absl::InternalError(absl::StrCat(
        "Mapping a WebGPU readback buffer failed: ", map->result->message));
  }
  return absl::OkStatus();
}

std::optional<bool> GetEnvBool(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return std::nullopt;
  return absl::string_view(value) != "0";
}

bool CheckedMulU64(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

// The storage dims `desc` must have for its shape, layout and storage type,
// overflow-checked; false for unsupported combinations.
bool ExpectedStorageDims(const ml_drift::TensorDescriptor& desc,
                         std::vector<uint64_t>* dims) {
  const ml_drift::TensorStorageType storage = desc.GetStorageType();
  const ml_drift::Layout layout = desc.GetLayout();
  const ml_drift::BHWDC shape = desc.GetBHWDCShape();
  const uint64_t b = static_cast<uint64_t>(shape.b);
  const uint64_t h = static_cast<uint64_t>(shape.h);
  const uint64_t w = static_cast<uint64_t>(shape.w);
  const uint64_t d = static_cast<uint64_t>(shape.d);
  const uint64_t slices = (static_cast<uint64_t>(shape.c) + 3u) / 4u;
  if (layout == ml_drift::Layout::kLinear) {
    if (b != 1 || h != 1 || w != 1 || d != 1) return false;
    switch (storage) {
      case ml_drift::TensorStorageType::kBuffer:
      case ml_drift::TensorStorageType::kImageBuffer:
        *dims = {slices};
        return true;
      case ml_drift::TensorStorageType::kTextureArray:
      case ml_drift::TensorStorageType::kTexture3D:
        *dims = {slices, 1u, 1u};
        return true;
      case ml_drift::TensorStorageType::kTexture2D:
      case ml_drift::TensorStorageType::kSingleTexture2D:
        *dims = {slices, 1u};
        return true;
      default:
        return false;
    }
  }
  if (layout == ml_drift::Layout::kHW) {
    // `kHW` storage holds a single 4-channel slice per (w, h) element.
    if (b != 1 || d != 1 || shape.c > 4) return false;
    switch (storage) {
      case ml_drift::TensorStorageType::kBuffer:
      case ml_drift::TensorStorageType::kImageBuffer: {
        uint64_t wh = 0;
        if (!CheckedMulU64(w, h, &wh)) return false;
        *dims = {wh};
        return true;
      }
      case ml_drift::TensorStorageType::kTextureArray:
      case ml_drift::TensorStorageType::kTexture3D:
        *dims = {w, h, 1u};
        return true;
      case ml_drift::TensorStorageType::kTexture2D:
      case ml_drift::TensorStorageType::kSingleTexture2D:
        *dims = {w, h};
        return true;
      default:
        return false;
    }
  }
  uint64_t wb = 0;
  uint64_t wbd = 0;
  if (!CheckedMulU64(w, b, &wb) || !CheckedMulU64(wb, d, &wbd)) return false;
  switch (storage) {
    case ml_drift::TensorStorageType::kBuffer:
    case ml_drift::TensorStorageType::kImageBuffer: {
      uint64_t wbdh = 0;
      uint64_t total = 0;
      if (!CheckedMulU64(wbd, h, &wbdh) ||
          !CheckedMulU64(wbdh, slices, &total)) {
        return false;
      }
      *dims = {total};
      return true;
    }
    case ml_drift::TensorStorageType::kTextureArray:
    case ml_drift::TensorStorageType::kTexture3D: {
      uint64_t ds = 0;
      if (!CheckedMulU64(d, slices, &ds)) return false;
      *dims = {wb, h, ds};
      return true;
    }
    case ml_drift::TensorStorageType::kTexture2D:
      if (desc.IsCC4Layout()) {
        uint64_t wbdh = 0;
        if (!CheckedMulU64(wbd, h, &wbdh)) return false;
        *dims = {slices, wbdh};
      } else {
        uint64_t hs = 0;
        if (!CheckedMulU64(h, slices, &hs)) return false;
        *dims = {wbd, hs};
      }
      return true;
    case ml_drift::TensorStorageType::kSingleTexture2D:
      *dims = {wbd, h};
      return true;
    default:
      return false;
  }
}

// True when a descriptor read from a persistent weight cache file is safe to
// allocate and upload on this device: a supported data type, layout and
// storage type, storage dims and byte sizes consistent with its shape and
// free of overflow (`TensorDescriptor` and `SpatialTensor` compute them in
// unchecked `uint64_t` / `int`), within the device limits, and backed by at
// least `payload_bytes` of data.
bool IsValidWebGpuCachedWeightDescriptor(const ml_drift::TensorDescriptor& desc,
                                         const ml_drift::GpuInfo& gpu_info,
                                         size_t payload_bytes) {
  const ml_drift::DataType dtype = desc.GetDataType();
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
    case ml_drift::DataType::kInt4:
    case ml_drift::DataType::kUint4:
    case ml_drift::DataType::kInt3:
    case ml_drift::DataType::kUint3:
    case ml_drift::DataType::kInt2:
    case ml_drift::DataType::kUint2:
    case ml_drift::DataType::kInt1:
    case ml_drift::DataType::kUint1:
      break;
    default:
      return false;
  }
  const ml_drift::TensorStorageType storage = desc.GetStorageType();
  const ml_drift::BHWDC shape = desc.GetBHWDCShape();
  if (shape.b <= 0 || shape.h <= 0 || shape.w <= 0 || shape.d <= 0 ||
      shape.c <= 0) {
    return false;
  }
  switch (storage) {
    case ml_drift::TensorStorageType::kBuffer:
    case ml_drift::TensorStorageType::kImageBuffer:
      break;
    case ml_drift::TensorStorageType::kTexture2D:
    case ml_drift::TensorStorageType::kTexture3D:
    case ml_drift::TensorStorageType::kTextureArray:
    case ml_drift::TensorStorageType::kSingleTexture2D: {
      if (storage == ml_drift::TensorStorageType::kSingleTexture2D &&
          shape.c != 1 && shape.c != 2 && shape.c != 4) {
        return false;
      }
      const int channels =
          storage == ml_drift::TensorStorageType::kSingleTexture2D ? shape.c
                                                                    : 4;
      if (::ml_drift::webgpu::DataTypeToTextureFormat(dtype, channels) ==
          wgpu::TextureFormat::Undefined) {
        return false;
      }
      break;
    }
    default:
      return false;
  }
  const int layout_val = static_cast<int>(desc.GetLayout());
  if (layout_val < static_cast<int>(ml_drift::Layout::kScalar) ||
      layout_val > static_cast<int>(ml_drift::Layout::kHWD)) {
    return false;
  }
  // `TensorDescriptor::GetGpuResources` computes `w * h` and `w * h * b` in
  // signed 32-bit `int`.
  uint64_t wh = 0;
  uint64_t whb = 0;
  constexpr uint64_t kIntMax = std::numeric_limits<int>::max();
  if (!CheckedMulU64(shape.w, shape.h, &wh) || wh > kIntMax ||
      !CheckedMulU64(wh, shape.b, &whb) || whb > kIntMax) {
    return false;
  }
  std::vector<uint64_t> dims;
  if (!ExpectedStorageDims(desc, &dims) || desc.GetStorageDims() != dims) {
    return false;
  }
  // `SpatialTensor` sizes textures and their uploads in `int`.
  if (storage != ml_drift::TensorStorageType::kBuffer &&
      storage != ml_drift::TensorStorageType::kImageBuffer) {
    for (const uint64_t dim : dims) {
      if (dim == 0 || dim > kIntMax) return false;
    }
  }
  uint64_t total_elems = 1;
  for (const uint64_t dim : dims) {
    if (!CheckedMulU64(total_elems, dim, &total_elems)) return false;
  }
  const uint64_t elem_size =
      storage == ml_drift::TensorStorageType::kSingleTexture2D
          ? static_cast<uint64_t>(shape.c)
          : 4u;
  const uint64_t dtype_bytes = static_cast<uint64_t>(ml_drift::SizeOf(dtype));
  uint64_t elem_bytes = 0;
  uint64_t checked_bytes = 0;
  if (!CheckedMulU64(elem_size, dtype_bytes, &elem_bytes) ||
      !CheckedMulU64(total_elems, elem_bytes, &checked_bytes) ||
      checked_bytes == 0 ||
      checked_bytes > std::numeric_limits<size_t>::max()) {
    return false;
  }
  // Texture uploads (`WriteDataToTexture`) and allocations
  // (`SpatialTensor::AllocateTensorMemory`) compute the total byte size in
  // signed 32-bit `int`.
  if (storage != ml_drift::TensorStorageType::kBuffer &&
      storage != ml_drift::TensorStorageType::kImageBuffer &&
      checked_bytes > kIntMax) {
    return false;
  }
  // Also guard `GetSizeInBytesForShape(shape)` in `CanCreateTensorWithShape`,
  // which aligns `shape.c` up to a multiple of 4 in `int`.
  if (storage != ml_drift::TensorStorageType::kSingleTexture2D &&
      shape.c > std::numeric_limits<int>::max() - 3) {
    return false;
  }
  const uint64_t aligned_c =
      storage == ml_drift::TensorStorageType::kSingleTexture2D
          ? static_cast<uint64_t>(shape.c)
          : static_cast<uint64_t>((shape.c + 3) / 4) * 4u;
  uint64_t shape_bytes = aligned_c;
  for (const uint64_t factor :
       {static_cast<uint64_t>(shape.b), static_cast<uint64_t>(shape.w),
        static_cast<uint64_t>(shape.h), static_cast<uint64_t>(shape.d),
        dtype_bytes}) {
    if (!CheckedMulU64(shape_bytes, factor, &shape_bytes)) return false;
  }
  if (desc.GetMemorySizeInBytes() != checked_bytes) return false;
  if (!desc.CanCreateTensorWithShape(gpu_info, shape).ok()) return false;
  return payload_bytes >= static_cast<size_t>(checked_bytes);
}

}  // namespace

struct MlDriftWebGpuDeviceState {
  ~MlDriftWebGpuDeviceState() {
    if (env_initialized) env.WaitForCompletion().IgnoreError();
    shared_weights.tensors.clear();
    shared_weights.zero_copy_owners.clear();
    shared_weights.host_data.clear();
    recurrent_states.clear();
    conv_states.clear();
    value_caches.clear();
    key_caches.clear();
  }

  // Declared first so that it is destroyed after every tensor below.
  MlDriftWebGpuEnvironment env;
  bool env_initialized = false;
  bool performance_reporting = false;
  ml_drift::CalculationsPrecision precision =
      ml_drift::CalculationsPrecision::kF32;
  bool allow_8bit_convs = false;
  int max_seq_len = 0;
  int num_layers = 0;
  bool conv_recurrent_allocated = false;
  std::vector<WebGpuTensor> key_caches;
  std::vector<WebGpuTensor> value_caches;
  std::vector<WebGpuTensor> conv_states;
  std::vector<WebGpuTensor> recurrent_states;
  HelperKernels kernels;
  // Argmax: partial (value, index) pairs of the two-stage reduction and the
  // indices, `argmax_rows` rows.
  wgpu::Buffer argmax_partial_val;
  wgpu::Buffer argmax_partial_idx;
  wgpu::Buffer argmax_indices;
  int argmax_rows = 0;
  uint64_t argmax_buffers_gen = 0;
  // Top-k ping-pong values / tokens of the reduction levels.
  wgpu::Buffer topk_values[2];
  wgpu::Buffer topk_tokens[2];
  size_t topk_capacity = 0;
  uint64_t topk_buffers_gen = 0;
  WebGpuRunner::SharedWeightsCache shared_weights;

  // Persistent weight cache (`MlDriftBackendOptions::weight_cache_path`), as
  // in the OpenCL backend.
  std::string weight_cache_path;
  std::string weight_cache_model_token;
  uint64_t weight_cache_id = 0;
  bool weight_cache_verify_all = false;
  bool weight_cache_opened = false;
  bool weight_cache_writable = true;
  // Set during a `CompileBatch` (`BeginMlDriftWebGpuCompileBatch`).
  bool defer_weight_cache_finish = false;
  absl::Duration deferred_weight_cache_insert_time;
  std::unique_ptr<PersistentWeightCache> weight_cache;
  absl::Status weight_cache_status;
  absl::flat_hash_set<std::string> persisted_weight_names;
  absl::flat_hash_set<std::string> preloaded_exact_names;
  absl::flat_hash_set<std::string> preloaded_fused_component_names;
  bool allow_preloaded_fused_stubs = true;
  std::vector<std::pair<std::string, ml_drift::TensorDescriptor>>
      pending_weight_cache_uploads;

  // Metadata stubs of the weights the GPU holds (see the OpenCL backend).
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
  absl::flat_hash_map<std::string, CachedWeightStub>
      cached_fused_component_stubs;

  void SetWeightCacheOnUpload() {
    if (weight_cache_path.empty() || !weight_cache_writable) return;
    shared_weights.on_upload = [this](const std::string& name,
                                      const ml_drift::TensorDescriptor& desc) {
      if (persisted_weight_names.contains(name)) return;
      if (weight_cache != nullptr) {
        if (!weight_cache_status.ok()) return;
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
    const std::string gpu_key =
        absl::StrCat("webgpu|", env.GetPlatformDescription(), "|vendor=",
                     static_cast<int>(gpu_info.vendor),
                     "|cu=", gpu_info.GetComputeUnitsCount());
    const std::string options_key = absl::StrCat(
        "precision=", static_cast<int>(precision), " storage=",
        static_cast<int>(MlDriftWebGpuBackend::GetStorageTypeForBuilder(
            env, /*env_initialized=*/true)),
        " int8_convs=", allow_8bit_convs);
    weight_cache_id =
        WeightCacheIdentifier(weight_cache_model_token, gpu_key, options_key);
    // Discrete GPUs copy the weights anyway: map them (no heap copy), and
    // only check the ends of every weight.
    const bool map_data = GetEnvBool("LRT_WEIGHT_CACHE_MMAP").value_or(true);
    weight_cache_verify_all =
        !map_data || GetEnvBool("LRT_WEIGHT_CACHE_VERIFY").value_or(false);
    absl::StatusOr<std::unique_ptr<PersistentWeightCache>> cache =
        PersistentWeightCache::Open(
            weight_cache_path, weight_cache_id,
            {.map_data = map_data, .verify_all_bytes = weight_cache_verify_all});
    if (!cache.ok()) {
      ABSL_LOG(WARNING) << "GPU weight cache disabled: "
                        << cache.status().message();
      weight_cache_writable = false;
      return;
    }
    if ((*cache)->loaded()) {
      auto loaded_descs = (*cache)->ReleaseDescriptors();
      auto loaded_mapped = (*cache)->ReleaseMappedWeights();
      // The cache checks its index and payload CRCs, not the descriptors:
      // validate them before allocating anything from them.
      bool all_valid = true;
      for (const auto& [name, desc] : loaded_descs) {
        if (!IsValidWebGpuCachedWeightDescriptor(desc, gpu_info,
                                                 desc.GetData().size())) {
          ABSL_LOG(WARNING) << "GPU weight cache '" << weight_cache_path
                            << "' rejected invalid descriptor for '" << name
                            << "'";
          all_valid = false;
          break;
        }
      }
      if (all_valid) {
        for (const auto& [name, weight] : loaded_mapped) {
          if (!IsValidWebGpuCachedWeightDescriptor(weight.desc, gpu_info,
                                                   weight.data.size())) {
            ABSL_LOG(WARNING) << "GPU weight cache '" << weight_cache_path
                              << "' rejected invalid mapped descriptor for '"
                              << name << "'";
            all_valid = false;
            break;
          }
        }
      }
      if (!all_valid) {
        loaded_descs.clear();
        loaded_mapped.clear();
        cache->reset();
        // Rebuild: the new build atomically replaces the rejected file when
        // it finishes.
        cache = PersistentWeightCache::Open(
            weight_cache_path, weight_cache_id,
            {.map_data = map_data,
             .verify_all_bytes = weight_cache_verify_all,
             .force_rebuild = true});
        if (!cache.ok() || *cache == nullptr || (*cache)->loaded()) {
          weight_cache_writable = false;
          return;
        }
        weight_cache = *std::move(cache);
        weight_cache_status = absl::OkStatus();
        SetWeightCacheOnUpload();
        return;
      }
      size_t inserted = 0;
      for (auto& [name, desc] : loaded_descs) {
        persisted_weight_names.insert(name);
        inserted +=
            shared_weights.descriptors.try_emplace(name, std::move(desc))
                .second;
      }
      for (auto& [name, weight] : loaded_mapped) {
        persisted_weight_names.insert(name);
        if (!shared_weights.descriptors
                 .try_emplace(name, std::move(weight.desc))
                 .second) {
          continue;
        }
        shared_weights.host_data.insert_or_assign(
            name, WebGpuRunner::SharedWeightsCache::HostData{
                      .data = weight.data, .owner = std::move(weight.mapping)});
        ++inserted;
      }
      shared_weights.zero_copy_host_data = false;
      preloaded_exact_names.clear();
      preloaded_fused_component_names.clear();
      const ml_drift::DataType expected_scale_type =
          ml_drift::DeduceDataTypeFromPrecision(precision);
      for (const std::string& name : persisted_weight_names) {
        if (absl::EndsWith(name, ".sum_i") || absl::StrContains(name, ':')) {
          continue;
        }
        const auto desc_it = shared_weights.descriptors.find(name);
        if (desc_it == shared_weights.descriptors.end()) continue;
        const ml_drift::DataType dtype = desc_it->second.GetDataType();
        const bool is_quantized_weight = dtype == ml_drift::DataType::kInt2 ||
                                         dtype == ml_drift::DataType::kUint2 ||
                                         dtype == ml_drift::DataType::kInt4 ||
                                         dtype == ml_drift::DataType::kUint4 ||
                                         dtype == ml_drift::DataType::kInt8 ||
                                         dtype == ml_drift::DataType::kUint8;
        // FP16 runs persist subnormal FP16 scales promoted to FP32 as
        // `:scale:<kFloat32>`.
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
        // Only stub quantized or large (>= 64 KiB) matrix weights.
        if (!is_quantized_weight && payload_bytes < 65536) continue;
        if (absl::StrContains(name, '+')) {
          for (absl::string_view part : absl::StrSplit(name, '+')) {
            if (!part.empty() &&
                !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
              preloaded_fused_component_names.emplace(part);
            }
          }
        } else {
          preloaded_exact_names.insert(name);
        }
      }
      SetWeightCacheOnUpload();
      ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE loaded " << inserted << " weights ("
                     << static_cast<double>((*cache)->data_bytes()) / (1 << 20)
                     << " MB) from '" << weight_cache_path << "' in "
                     << absl::ToDoubleMilliseconds(absl::Now() - start)
                     << " ms (webgpu, mmap=" << map_data << ")";
      return;
    }
    weight_cache = *std::move(cache);
    weight_cache_status = absl::OkStatus();
    SetWeightCacheOnUpload();
  }

  void AbortWeightCache() {
    defer_weight_cache_finish = false;
    deferred_weight_cache_insert_time = absl::ZeroDuration();
    shared_weights.on_upload = nullptr;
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
  }

  void MaybeFinishWeightCache(absl::Duration insert_time) {
    if (defer_weight_cache_finish) {
      // Inside a `CompileBatch`: written once by `EndCompileBatch()`.
      deferred_weight_cache_insert_time += insert_time;
      return;
    }
    if (weight_cache != nullptr) {
      const absl::Time start = absl::Now();
      absl::Status status = weight_cache_status;
      if (status.ok() && weight_cache->num_entries() == 0) {
        status = absl::NotFoundError("no packed weights");
      }
      if (status.ok()) status = weight_cache->Finish();
      if (status.ok()) {
        ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE wrote "
                       << weight_cache->num_entries() << " weights ("
                       << static_cast<double>(weight_cache->data_bytes()) /
                              (1 << 20)
                       << " MB) to '" << weight_cache_path << "' (build pass "
                       << absl::ToDoubleMilliseconds(insert_time)
                       << " ms, finish "
                       << absl::ToDoubleMilliseconds(absl::Now() - start)
                       << " ms)";
      } else {
        persisted_weight_names.clear();
        weight_cache_writable = false;
        shared_weights.on_upload = nullptr;
        ABSL_LOG(WARNING) << "Not writing the GPU weight cache '"
                          << weight_cache_path << "': " << status.message();
      }
      weight_cache.reset();
      pending_weight_cache_uploads.clear();
      pending_weight_cache_uploads.shrink_to_fit();
      return;
    }
    if (pending_weight_cache_uploads.empty()) return;
    const absl::Time start = absl::Now();
    const absl::Status status = PersistentWeightCache::Append(
        weight_cache_path, weight_cache_id, pending_weight_cache_uploads,
        weight_cache_verify_all);
    if (status.ok()) {
      for (const auto& [name, desc] : pending_weight_cache_uploads) {
        persisted_weight_names.insert(name);
      }
      ABSL_LOG(INFO) << "LRT_WEIGHT_CACHE appended "
                     << pending_weight_cache_uploads.size() << " weights in "
                     << absl::ToDoubleMilliseconds(absl::Now() - start)
                     << " ms";
    } else {
      weight_cache_writable = false;
      shared_weights.on_upload = nullptr;
      ABSL_LOG(WARNING) << "Not updating the GPU weight cache '"
                        << weight_cache_path << "': " << status.message();
    }
    weight_cache_status = absl::OkStatus();
    pending_weight_cache_uploads.clear();
    pending_weight_cache_uploads.shrink_to_fit();
  }

  absl::Status EnsureEnv() {
    if (env_initialized) return absl::OkStatus();
    LRT_TENSOR_RETURN_IF_ERROR(env.Init());
    const bool has_f16 = env.GetInfo().webgpu_info.supports_fp16;
    if (!has_f16 && precision != ml_drift::CalculationsPrecision::kF32) {
      ABSL_LOG(WARNING) << "WebGPU device without ShaderF16; falling back to "
                           "CalculationsPrecision::kF32.";
      precision = ml_drift::CalculationsPrecision::kF32;
    }
    LRT_TENSOR_RETURN_IF_ERROR(kernels.Init(env, has_f16));
    LRT_TENSOR_RETURN_IF_ERROR(EnsureArgMaxRows(64));
    env_initialized = true;
    return absl::OkStatus();
  }

  absl::Status EnsureArgMaxRows(int rows) {
    if (rows <= argmax_rows) return absl::OkStatus();
    const int alloc_rows = std::max(rows, 64);
    const uint64_t partial =
        static_cast<uint64_t>(alloc_rows) * HelperKernels::kArgMaxNumGroups;
    // All or nothing: a failed growth keeps the current buffers and rows.
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift_webgpu_internal::ReplaceBuffers(
        env,
        {{.usage = wgpu::BufferUsage::Storage, .size = partial * sizeof(float)},
         {.usage = wgpu::BufferUsage::Storage,
          .size = partial * sizeof(int32_t)},
         {.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
          .size = static_cast<uint64_t>(alloc_rows) * sizeof(int32_t)}},
        {&argmax_partial_val, &argmax_partial_idx, &argmax_indices}));
    argmax_rows = alloc_rows;
    ++argmax_buffers_gen;
    return absl::OkStatus();
  }

  absl::Status EnsureTopKCapacity(size_t capacity) {
    if (capacity <= topk_capacity) return absl::OkStatus();
    const wgpu::BufferUsage usage =
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc;
    const uint64_t values_bytes =
        static_cast<uint64_t>(capacity) * sizeof(float);
    const uint64_t tokens_bytes =
        static_cast<uint64_t>(capacity) * sizeof(int32_t);
    // All or nothing: a failed growth keeps the current buffers and capacity.
    LRT_TENSOR_RETURN_IF_ERROR(ml_drift_webgpu_internal::ReplaceBuffers(
        env,
        {{.usage = usage, .size = values_bytes},
         {.usage = usage, .size = tokens_bytes},
         {.usage = usage, .size = values_bytes},
         {.usage = usage, .size = tokens_bytes}},
        {&topk_values[0], &topk_tokens[0], &topk_values[1], &topk_tokens[1]}));
    topk_capacity = capacity;
    ++topk_buffers_gen;
    return absl::OkStatus();
  }

  // A state tensor of the float type of `precision`, or INT8 with `int8`.
  ml_drift::TensorDescriptor MakeDesc(const ml_drift::BHWC& shape,
                                      bool int8 = false) const {
    const ml_drift::DataType data_type =
        int8 ? ml_drift::DataType::kInt8
             : ml_drift::DeduceDataTypeFromPrecision(precision);
    ml_drift::TensorDescriptor desc(data_type,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kHWC);
    desc.SetBHWCShape(shape);
    return desc;
  }

  absl::Status CreateStateTensor(const ml_drift::BHWC& shape,
                                 WebGpuTensor* tensor,
                                 wgpu::CommandEncoder& encoder,
                                 bool int8 = false) {
    LRT_TENSOR_RETURN_IF_ERROR(::ml_drift::webgpu::CreateTensor(
        env.device(), MakeDesc(shape, int8), tensor));
    return ZeroGpuTensor(encoder, *tensor);
  }

  absl::Status Submit(wgpu::CommandEncoder& encoder) {
    wgpu::CommandBuffer cb = encoder.Finish();
    env.queue().Submit(1, &cb);
    return env.WaitForCompletion();
  }

  absl::Status EnsureConvRecurrentAllocated(const DecoderLayout& layout) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureEnv());
    if (conv_recurrent_allocated) {
      if (num_layers == layout.num_layers()) return absl::OkStatus();
      return absl::FailedPreconditionError(absl::StrCat(
          "MlDriftWebGpuDeviceState: cannot reallocate GPU state tensors from "
          "num_layers=",
          num_layers, " to num_layers=", layout.num_layers(),
          " because existing compiled ForwardPasses hold pointers to them."));
    }
    const int target_num_layers = layout.num_layers();
    std::vector<WebGpuTensor> new_conv_states(target_num_layers);
    std::vector<WebGpuTensor> new_recurrent_states(target_num_layers);
    wgpu::CommandEncoder encoder = env.device().CreateCommandEncoder();
    for (int l = 0; l < target_num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone() || spec.kind == LayerStateKind::kKvCache) continue;
      LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(
          ml_drift::BHWC(1, 1, spec.conv_state_shape[0],
                         spec.conv_state_shape[1]),
          &new_conv_states[l], encoder));
      if (spec.kind == LayerStateKind::kConvRecurrent) {
        LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(
            ml_drift::BHWC(1, spec.recurrent_state_shape[0],
                           spec.recurrent_state_shape[1],
                           spec.recurrent_state_shape[2]),
            &new_recurrent_states[l], encoder));
      }
    }
    LRT_TENSOR_RETURN_IF_ERROR(Submit(encoder));
    num_layers = target_num_layers;
    conv_states = std::move(new_conv_states);
    recurrent_states = std::move(new_recurrent_states);
    conv_recurrent_allocated = true;
    return absl::OkStatus();
  }

  absl::Status EnsureAllocated(const DecoderLayout& layout,
                               int target_max_seq_len) {
    LRT_TENSOR_RETURN_IF_ERROR(EnsureConvRecurrentAllocated(layout));
    if (target_max_seq_len <= 0) return absl::OkStatus();
    if (max_seq_len == target_max_seq_len &&
        num_layers == layout.num_layers()) {
      return absl::OkStatus();
    }
    if (max_seq_len != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "MlDriftWebGpuDeviceState: cannot reallocate GPU state tensors from "
          "(max_seq_len=",
          max_seq_len, ", num_layers=", num_layers, ") to (max_seq_len=",
          target_max_seq_len, ", num_layers=", layout.num_layers(),
          ") because existing compiled ForwardPasses hold pointers to them."));
    }
    std::vector<WebGpuTensor> new_key_caches(num_layers);
    std::vector<WebGpuTensor> new_value_caches(num_layers);
    wgpu::CommandEncoder encoder = env.device().CreateCommandEncoder();
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.kind != LayerStateKind::kKvCache) continue;
      const int cap_l = spec.EffectiveCacheLen(target_max_seq_len);
      const ml_drift::BHWC kv_shape(1, spec.num_kv_heads, cap_l, spec.head_dim);
      LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(
          kv_shape, &new_key_caches[l], encoder, spec.int8_kv_cache));
      LRT_TENSOR_RETURN_IF_ERROR(CreateStateTensor(
          kv_shape, &new_value_caches[l], encoder, spec.int8_kv_cache));
    }
    LRT_TENSOR_RETURN_IF_ERROR(Submit(encoder));
    key_caches = std::move(new_key_caches);
    value_caches = std::move(new_value_caches);
    max_seq_len = target_max_seq_len;
    return absl::OkStatus();
  }

  absl::Status Reset(const DecoderLayout& layout, int target_max_seq_len) {
    const bool had_conv_recurrent = conv_recurrent_allocated;
    // Existing KV caches are zeroed even when `target_max_seq_len <= 0` (which
    // keeps them as they are); `EnsureAllocated` zero-fills newly allocated
    // state tensors and fails rather than reallocating existing ones.
    const bool had_kv_cache = max_seq_len > 0;
    LRT_TENSOR_RETURN_IF_ERROR(EnsureAllocated(layout, target_max_seq_len));
    wgpu::CommandEncoder encoder = env.device().CreateCommandEncoder();
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        if (had_kv_cache && max_seq_len > 0) {
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(encoder, key_caches[l]));
          LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(encoder, value_caches[l]));
        }
      } else if (had_conv_recurrent) {
        LRT_TENSOR_RETURN_IF_ERROR(ZeroGpuTensor(encoder, conv_states[l]));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(
              ZeroGpuTensor(encoder, recurrent_states[l]));
        }
      }
    }
    return Submit(encoder);
  }
};

namespace {

// Encodes the greedy argmax of the rows `[row_start, row_start + num_rows)` of
// `logits` into the first `num_rows` int32 of `state.argmax_indices`.
class ArgMaxEncoder {
 public:
  absl::Status Prepare(MlDriftWebGpuDeviceState& state,
                       const WebGpuTensor& logits, bool last_token_only) {
    const ml_drift::BHWDC shape = logits.GetDescriptor().GetBHWDCShape();
    const ml_drift::DataType type = logits.GetDataType();
    const wgpu::ComputePipeline* stage1 = state.kernels.argmax_stage1(type);
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 || shape.w <= 0 ||
        shape.c <= 0 || stage1 == nullptr ||
        !IsWebGpuLinearBufferTensor(logits)) {
      return absl::UnimplementedError(
          absl::StrCat("No WebGPU argmax over ",
                       DescribeTensor(logits.GetDescriptor())));
    }
    const size_t vec4_bytes = 4 * ml_drift::SizeOf(type);
    if (logits.offset() % vec4_bytes != 0) {
      return absl::UnimplementedError("Unaligned logits tensor");
    }
    const uint32_t width = static_cast<uint32_t>(shape.w);
    const uint32_t channels = static_cast<uint32_t>(shape.c);
    num_rows_ = last_token_only ? 1u : width;
    LRT_TENSOR_RETURN_IF_ERROR(state.EnsureArgMaxRows(num_rows_));
    // Not ready until every object below is created.
    ready_ = false;
    num_groups_ = channels >= HelperKernels::kArgMaxTwoStageMinChannels
                      ? HelperKernels::kArgMaxNumGroups
                      : 1u;
    const std::array<uint32_t, 8> params = {
        width,
        channels,
        last_token_only ? width - 1u : 0u,
        num_groups_,
        static_cast<uint32_t>(logits.offset() / vec4_bytes),
        logits.GetDescriptor().IsCC4Layout() ? 1u : 0u,
        0,
        0};
    LRT_TENSOR_ASSIGN_OR_RETURN(
        params_, ml_drift_webgpu_internal::CreateCheckedBuffer(
                     state.env, {.usage = wgpu::BufferUsage::Uniform |
                                          wgpu::BufferUsage::CopyDst,
                                 .size = sizeof(params)}));
    state.env.queue().WriteBuffer(params_, 0, params.data(), sizeof(params));
    stage1_ = *stage1;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        stage1_bind_group_,
        ml_drift_webgpu_internal::MakeBindGroup(
            state.env, stage1_,
            {logits.GetBufferHandle(), state.argmax_partial_val,
             state.argmax_partial_idx, params_}));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        stage2_bind_group_,
        ml_drift_webgpu_internal::MakeBindGroup(
            state.env, state.kernels.argmax_stage2(),
            {state.argmax_partial_val, state.argmax_partial_idx,
             state.argmax_indices, params_}));
    stage2_ = state.kernels.argmax_stage2();
    prepared_gen_ = state.argmax_buffers_gen;
    ready_ = true;
    return absl::OkStatus();
  }

  bool ready_for(const MlDriftWebGpuDeviceState& state) const {
    return ready_ && prepared_gen_ == state.argmax_buffers_gen;
  }
  uint32_t num_rows() const { return num_rows_; }

  void Encode(wgpu::ComputePassEncoder& pass) const {
    pass.SetPipeline(stage1_);
    pass.SetBindGroup(0, stage1_bind_group_);
    pass.DispatchWorkgroups(num_groups_, num_rows_, 1);
    pass.SetPipeline(stage2_);
    pass.SetBindGroup(0, stage2_bind_group_);
    pass.DispatchWorkgroups(1, num_rows_, 1);
  }

 private:
  bool ready_ = false;
  uint64_t prepared_gen_ = 0;
  uint32_t num_rows_ = 0;
  uint32_t num_groups_ = 1;
  wgpu::Buffer params_;
  wgpu::ComputePipeline stage1_;
  wgpu::ComputePipeline stage2_;
  wgpu::BindGroup stage1_bind_group_;
  wgpu::BindGroup stage2_bind_group_;
};

// Encodes the top `k` logits of a single-token logits tensor; the result is
// at `result_index()` of `state.topk_values` / `state.topk_tokens`.
class TopKEncoder {
 public:
  absl::Status Prepare(MlDriftWebGpuDeviceState& state,
                       const WebGpuTensor& logits, int k) {
    const ml_drift::BHWDC shape = logits.GetDescriptor().GetBHWDCShape();
    const ml_drift::DataType type = logits.GetDataType();
    const wgpu::ComputePipeline* first = state.kernels.topk(type);
    const int channels = shape.c;
    if (shape.b != 1 || shape.h != 1 || shape.d != 1 || shape.w != 1 || k < 1 ||
        k > HelperKernels::kMaxTopK || k >= channels || first == nullptr ||
        !IsWebGpuLinearBufferTensor(logits)) {
      return absl::InvalidArgumentError(
          absl::StrCat("No WebGPU top-", k, " over ",
                       DescribeTensor(logits.GetDescriptor())));
    }
    if (k == k_ && &logits == logits_ && !levels_.empty() &&
        prepared_gen_ == state.topk_buffers_gen) {
      return absl::OkStatus();
    }
    const size_t elem_bytes = ml_drift::SizeOf(type);
    if (logits.offset() % elem_bytes != 0) {
      return absl::UnimplementedError("Unaligned logits tensor");
    }
    const int first_groups =
        ml_drift::DivideRoundUp(channels, HelperKernels::kTopKGroup);
    LRT_TENSOR_RETURN_IF_ERROR(
        state.EnsureTopKCapacity(static_cast<size_t>(first_groups) * k));
    // Build into a local vector and commit only after every level succeeds,
    // so a partial failure cannot leave a matching-but-incomplete cache.
    std::vector<Level> levels;
    int n = channels;
    int out = 0;
    bool is_first = true;
    while (true) {
      const int groups = ml_drift::DivideRoundUp(n, HelperKernels::kTopKGroup);
      Level level;
      level.groups = static_cast<uint32_t>(groups);
      const std::array<uint32_t, 4> params = {
          static_cast<uint32_t>(n), static_cast<uint32_t>(k),
          is_first ? static_cast<uint32_t>(logits.offset() / elem_bytes) : 0u,
          0u};
      LRT_TENSOR_ASSIGN_OR_RETURN(
          level.params, ml_drift_webgpu_internal::CreateCheckedBuffer(
                            state.env, {.usage = wgpu::BufferUsage::Uniform |
                                                 wgpu::BufferUsage::CopyDst,
                                        .size = sizeof(params)}));
      state.env.queue().WriteBuffer(level.params, 0, params.data(),
                                    sizeof(params));
      if (is_first) {
        level.pipeline = *first;
        LRT_TENSOR_ASSIGN_OR_RETURN(
            level.bind_group,
            ml_drift_webgpu_internal::MakeBindGroup(
                state.env, level.pipeline,
                {logits.GetBufferHandle(), state.kernels.dummy_ids(),
                 state.topk_values[out], state.topk_tokens[out],
                 level.params}));
      } else {
        level.pipeline = state.kernels.topk_pairs();
        LRT_TENSOR_ASSIGN_OR_RETURN(
            level.bind_group,
            ml_drift_webgpu_internal::MakeBindGroup(
                state.env, level.pipeline,
                {state.topk_values[1 - out], state.topk_tokens[1 - out],
                 state.topk_values[out], state.topk_tokens[out],
                 level.params}));
      }
      levels.push_back(std::move(level));
      if (groups == 1) break;
      n = groups * k;
      out = 1 - out;
      is_first = false;
    }
    levels_ = std::move(levels);
    result_index_ = out;
    k_ = k;
    logits_ = &logits;
    prepared_gen_ = state.topk_buffers_gen;
    return absl::OkStatus();
  }

  int k() const { return k_; }
  int result_index() const { return result_index_; }

  void Encode(wgpu::ComputePassEncoder& pass) const {
    for (const Level& level : levels_) {
      pass.SetPipeline(level.pipeline);
      pass.SetBindGroup(0, level.bind_group);
      pass.DispatchWorkgroups(level.groups, 1, 1);
    }
  }

 private:
  struct Level {
    uint32_t groups = 1;
    wgpu::Buffer params;
    wgpu::ComputePipeline pipeline;
    wgpu::BindGroup bind_group;
  };
  std::vector<Level> levels_;
  int result_index_ = 0;
  int k_ = 0;
  const WebGpuTensor* logits_ = nullptr;
  uint64_t prepared_gen_ = 0;
};

class MlDriftWebGpuLayoutForwardPass : public ForwardPass {
 public:
  MlDriftWebGpuLayoutForwardPass(DecoderLayout layout,
                                 ForwardGraph<MlDriftMixinTag> graph,
                                 std::unique_ptr<WebGpuRunner> runner,
                                 std::shared_ptr<MlDriftWebGpuDeviceState> state,
                                 bool has_bound_device_state,
                                 std::vector<bool> in_graph_kv_writes)
      : layout_(std::move(layout)),
        graph_(std::move(graph)),
        state_(std::move(state)),
        runner_(std::move(runner)),
        has_bound_device_state_(has_bound_device_state),
        in_graph_kv_writes_(std::move(in_graph_kv_writes)) {}

  std::string PerformanceReportJson() const override {
    return runner_->CollectedPerformanceReportJson();
  }

  ~MlDriftWebGpuLayoutForwardPass() override {
    if (absl::Status s = DrainDeferredSteps(); !s.ok()) {
      ABSL_LOG(ERROR) << "Draining the deferred WebGPU decode steps failed: "
                      << s;
    }
    if (state_ != nullptr) state_->env.WaitForCompletion().IgnoreError();
  }

  absl::Status InitPointers() {
    const size_t num_head = static_cast<size_t>(layout_.NumHeadInputs());
    if (graph_.input_handles.size() < num_head) {
      return absl::InvalidArgumentError(absl::StrCat(
          "InitPointers: expected at least ", num_head,
          " head input handles, got ", graph_.input_handles.size()));
    }
    in_head_.resize(num_head, nullptr);
    head_scratch_.resize(num_head);
    for (size_t i = 0; i < num_head; ++i) {
      absl::StatusOr<WebGpuTensor*> t = runner_->GetBackendTensor(
          std::string(graph_.input_handles[i].GetName()));
      if (!t.ok()) {
        if (absl::IsNotFound(t.status())) continue;
        return t.status();
      }
      int64_t expected_elems = 1;
      for (const int dim : graph_.input_handles[i].GetShape()) {
        if (dim < 0 ||
            (dim > 0 &&
             expected_elems > std::numeric_limits<int64_t>::max() / dim)) {
          return absl::InvalidArgumentError(
              absl::StrCat("InitPointers: invalid shape for head input ",
                           graph_.input_handles[i].GetName()));
        }
        expected_elems *= dim;
      }
      const ml_drift::BHWDC bhwc = (*t)->GetDescriptor().GetBHWDCShape();
      if (bhwc.b < 0 || bhwc.h < 0 || bhwc.w < 0 || bhwc.d < 0 || bhwc.c < 0 ||
          bhwc.DimensionsProduct() != expected_elems) {
        return absl::InvalidArgumentError(absl::StrCat(
            "InitPointers: compiled shape of ",
            graph_.input_handles[i].GetName(), " does not match layout"));
      }
      in_head_[i] = *t;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(out_logits_,
                                runner_->GetBackendTensor("logits"));
    if (const ml_drift::BHWDC logits_shape =
            out_logits_->GetDescriptor().GetBHWDCShape();
        logits_shape.b <= 0 || logits_shape.h <= 0 || logits_shape.w <= 0 ||
        logits_shape.d <= 0 || logits_shape.c <= 0) {
      return absl::InvalidArgumentError(
          "InitPointers: the logits tensor has an empty shape");
    }
    if (graph_.kv_write_pos.GetStatus().ok()) {
      absl::StatusOr<WebGpuTensor*> t =
          runner_->GetBackendTensor("kv_write_pos");
      if (!t.ok()) {
        if (!absl::IsNotFound(t.status())) return t.status();
      } else {
        in_kv_write_pos_ = *t;
        if (in_kv_write_pos_->GetDataType() != ml_drift::DataType::kInt32 ||
            in_kv_write_pos_->GetDescriptor().GetBHWDCShape() !=
                ml_drift::BHWDC(1, 1, 1, 1, 4)) {
          return absl::InvalidArgumentError(
              "kv_write_pos must be an INT32 [1, 1, 1, 4] tensor");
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
        LRT_TENSOR_ASSIGN_OR_RETURN(
            out_key_or_conv_[l],
            runner_->GetBackendTensor(absl::StrCat("key_", l)));
        LRT_TENSOR_ASSIGN_OR_RETURN(
            out_val_or_rec_[l],
            runner_->GetBackendTensor(absl::StrCat("value_", l)));
        if (graph_.cache_len > 0) {
          if (absl::StatusOr<WebGpuTensor*> k_in =
                  runner_->GetBackendTensor(absl::StrCat("key_cache_", l));
              k_in.ok()) {
            in_key_or_conv_[l] = *k_in;
          } else if (!absl::IsNotFound(k_in.status())) {
            return k_in.status();
          }
          if (absl::StatusOr<WebGpuTensor*> v_in =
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
    kv_copy_bindings_.resize(static_cast<size_t>(num_layers) * 4);
    return absl::OkStatus();
  }

  // Drops what only the compilation needed once `InitPointers()` resolved the
  // bound tensors.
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
    const bool enabled = GetEnvBool("LRT_PIPELINED_DECODE").value_or(true);
    if (!has_bound_device_state_ || graph_.seq_len != 1 ||
        graph_.cache_len <= 0 || in_head_.empty() || out_logits_ == nullptr) {
      return;
    }
    // Deferred steps write the token inputs directly, so they need both to be
    // bound (ML Drift prunes inputs that the pass does not read).
    const bool token_inputs_ok =
        in_head_[0] != nullptr && IsPackedRowTensor(*in_head_[0]) &&
        (!layout_.HasPerLayerInputs() ||
         (in_head_.back() != nullptr && IsPackedRowTensor(*in_head_.back())));
    const bool argmax_ok = last_token_argmax_.ready_for(*state_) ||
                           PrepareArgMax(/*last_token_only=*/true).ok();
    if (!enabled || !token_inputs_ok || !argmax_ok) {
      ABSL_LOG(INFO) << "Pipelined decode (WebGPU pre-recorded steps): off"
                     << " (LRT_PIPELINED_DECODE " << (enabled ? "on" : "off")
                     << ", token_inputs_ok=" << token_inputs_ok
                     << ", argmax_ok=" << argmax_ok << ")";
      return;
    }
    deferred_steps_supported_ = true;
    ABSL_LOG(INFO) << "Pipelined decode (WebGPU pre-recorded steps): on";
  }

  bool SupportsDeferredSteps() const override {
    return deferred_steps_supported_;
  }

  int MaxDeviceTopK() const override {
    return has_bound_device_state_ && out_logits_ != nullptr &&
                   state_->kernels.topk(out_logits_->GetDataType()) != nullptr
               ? HelperKernels::kMaxTopK
               : 0;
  }
  int MaxDeferredTopK() const override {
    return deferred_steps_supported_ ? MaxDeviceTopK() : 0;
  }

  absl::StatusOr<int64_t> EnqueueDeferredStep(
      const ForwardInputs& inputs) override {
    if (!deferred_steps_supported_) {
      return absl::UnimplementedError("This pass has no deferred steps");
    }
    if (next_step_id_ - next_wait_id_ >= kMaxDeferredSteps) {
      return absl::FailedPreconditionError(absl::StrCat(
          "More than ", kMaxDeferredSteps, " deferred steps in flight"));
    }
    if (inputs.sample_top_k < 0 || inputs.sample_top_k > MaxDeferredTopK() ||
        inputs.sample_top_k >= layout_.vocab_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported top-k of a deferred step: ", inputs.sample_top_k));
    }
    const int64_t step_id = next_step_id_;
    DeferredStep& step = steps_[step_id % steps_.size()];
    step = DeferredStep{.readback = std::move(step.readback)};
    // The non-token head inputs are uploaded when the step is submitted: an
    // earlier step that is not submitted yet may still read them.
    ForwardInputs flat_inputs = inputs;
    zero_token_inputs_.resize(2);
    zero_token_inputs_[0].assign(layout_.hidden_size, 0.0f);
    zero_token_inputs_[1].assign(layout_.TotalPerLayerInputDim(), 0.0f);
    flat_inputs.embedded_input = zero_token_inputs_[0];
    if (layout_.HasPerLayerInputs()) {
      flat_inputs.per_layer_inputs = zero_token_inputs_[1];
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::vector<absl::Span<const float>> flat_head,
        FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, flat_inputs));
    step.head_inputs.resize(in_head_.size());
    for (size_t i = 0; i < in_head_.size(); ++i) {
      if (IsTokenInput(i) || in_head_[i] == nullptr) continue;
      step.head_inputs[i].assign(flat_head[i].begin(), flat_head[i].end());
    }
    step.start_pos = inputs.start_pos;
    step.top_k = inputs.sample_top_k;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        step.command_buffers,
        RecordStep(inputs.start_pos, step.top_k, &step.readback,
                   &step.readback_size, &step.param_writes));
    step.step_id = step_id;
    ++next_step_id_;
    return step_id;
  }

  absl::Status ProvideStepTokenInputs(
      int64_t step_id, absl::Span<const float> embedded_input,
      absl::Span<const float> per_layer_inputs) override {
    if (step_id != next_provide_id_ || step_id >= next_step_id_) {
      return absl::FailedPreconditionError(
          absl::StrCat("Token inputs for deferred step ", step_id,
                       " out of order (next is ", next_provide_id_, ")"));
    }
    DeferredStep& step = steps_[step_id % steps_.size()];
    MlDriftWebGpuEnvironment& env = state_->env;
    for (size_t i = 0; i < in_head_.size(); ++i) {
      if (in_head_[i] == nullptr) continue;
      absl::Span<const float> values;
      if (i == 0) {
        values = embedded_input;
      } else if (IsTokenInput(i)) {
        values = per_layer_inputs;
      } else {
        values = step.head_inputs[i];
      }
      LRT_TENSOR_RETURN_IF_ERROR(
          UploadFloatInput(env, *in_head_[i], values, &head_scratch_[i]));
    }
    if (in_kv_write_pos_ != nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(
          UploadKvWritePos(env, *in_kv_write_pos_, step.start_pos));
    }
    // Only now: a failed upload leaves the step unsubmitted, to be retried.
    ++next_provide_id_;
    for (const ParamWrite& w : step.param_writes) {
      env.queue().WriteBuffer(w.buffer, 0, w.values.data(), sizeof(w.values));
    }
    step.param_writes.clear();
    env.queue().Submit(step.command_buffers.size(),
                       step.command_buffers.data());
    step.command_buffers.clear();
    step.submitted = true;
    StartMap(step.readback, step.readback_size, &step.map);
    return absl::OkStatus();
  }

  absl::StatusOr<int> WaitStepToken(int64_t step_id) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(DeferredStep * step,
                                WaitStep(step_id, /*expect_top_k=*/false));
    absl::Cleanup unmap = [step] { step->readback.Unmap(); };
    LRT_TENSOR_ASSIGN_OR_RETURN(const void* data,
                                MappedReadback(step->readback, 4));
    int32_t token = 0;
    std::memcpy(&token, data, sizeof(token));
    return static_cast<int>(token);
  }

  absl::Status WaitStepTopK(int64_t step_id, std::vector<float>* logits,
                            std::vector<int>* tokens) override {
    LRT_TENSOR_ASSIGN_OR_RETURN(DeferredStep * step,
                                WaitStep(step_id, /*expect_top_k=*/true));
    absl::Status status = ReadTopK(step->readback, step->top_k, logits, tokens);
    step->readback.Unmap();
    return status;
  }

  absl::Status DrainDeferredSteps() override {
    if (next_wait_id_ == next_step_id_) return absl::OkStatus();
    absl::Status status;
    for (int64_t id = next_wait_id_; id < next_step_id_; ++id) {
      DeferredStep& step = steps_[id % steps_.size()];
      step.command_buffers.clear();
      step.param_writes.clear();
      if (step.map.pending) {
        absl::Status s = FinishMap(state_->env.device(), &step.map);
        if (s.ok()) {
          step.readback.Unmap();
        } else {
          DiscardReadback(&step.readback);
        }
        status.Update(s);
      }
    }
    next_provide_id_ = next_wait_id_ = next_step_id_;
    // Also synchronizes the queue after a step whose readback failed or timed
    // out, so that no queued work still uses the drained steps' buffers.
    if (state_ != nullptr) status.Update(state_->env.WaitForCompletion());
    return status;
  }

  absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
    LRT_TENSOR_RETURN_IF_ERROR(DrainDeferredSteps());
    return RunImpl(inputs);
  }

 private:
  struct DeferredStep {
    int64_t step_id = -1;
    int start_pos = 0;
    int top_k = 0;
    // Per head input; empty for the token inputs.
    std::vector<std::vector<float>> head_inputs;
    std::vector<wgpu::CommandBuffer> command_buffers;
    // Written right before `command_buffers` are submitted.
    std::vector<ParamWrite> param_writes;
    bool submitted = false;
    wgpu::Buffer readback;
    uint64_t readback_size = 0;
    PendingMap map;
  };

  bool IsTokenInput(size_t i) const {
    return i == 0 || (layout_.HasPerLayerInputs() && i + 1 == in_head_.size());
  }

  absl::Status PrepareArgMax(bool last_token_only) {
    ArgMaxEncoder& encoder =
        last_token_only ? last_token_argmax_ : all_rows_argmax_;
    if (encoder.ready_for(*state_)) return absl::OkStatus();
    return encoder.Prepare(*state_, *out_logits_, last_token_only);
  }

  absl::StatusOr<DeferredStep*> WaitStep(int64_t step_id, bool expect_top_k) {
    if (step_id != next_wait_id_ || step_id >= next_provide_id_) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Waiting for deferred step ", step_id, " out of order (next is ",
          next_wait_id_, ", provided up to ", next_provide_id_ - 1, ")"));
    }
    DeferredStep& step = steps_[step_id % steps_.size()];
    // Reject the wrong wait method before consuming the step, so the caller
    // can still wait for it with the matching method.
    if ((step.top_k > 0) != expect_top_k) {
      return absl::FailedPreconditionError(
          expect_top_k ? "Deferred step without top-k"
                       : "Deferred step with top-k");
    }
    // Advance `next_wait_id_` only after the readback succeeds, so that
    // `DrainDeferredSteps()` still waits for the queue if it fails.
    if (absl::Status s = FinishMap(state_->env.device(), &step.map); !s.ok()) {
      DiscardReadback(&step.readback);
      return s;
    }
    ++next_wait_id_;
    return &step;
  }

  static absl::Status ReadTopK(const wgpu::Buffer& readback, int k,
                               std::vector<float>* logits,
                               std::vector<int>* tokens) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const void* mapped,
                                MappedReadback(readback, Align4(k * 8)));
    const uint8_t* data = static_cast<const uint8_t*>(mapped);
    logits->resize(k);
    tokens->resize(k);
    std::memcpy(logits->data(), data, k * sizeof(float));
    std::vector<int32_t> raw(k);
    std::memcpy(raw.data(), data + k * sizeof(float), k * sizeof(int32_t));
    tokens->assign(raw.begin(), raw.end());
    return absl::OkStatus();
  }

  // Encodes the state input copies (none when the state is bound zero-copy).
  absl::Status EncodeStateInputs(wgpu::CommandEncoder& encoder) {
    if (graph_.cache_len <= 0) return absl::OkStatus();
    const int num_layers = layout_.num_layers();
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone()) continue;
      if (spec.kind == LayerStateKind::kKvCache) {
        if (in_key_or_conv_[l] != nullptr) {
          LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
              encoder, state_->key_caches[l], *in_key_or_conv_[l]));
        }
        if (in_val_or_rec_[l] != nullptr) {
          LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
              encoder, state_->value_caches[l], *in_val_or_rec_[l]));
        }
      } else {
        LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
            encoder, state_->conv_states[l], *in_key_or_conv_[l]));
        if (spec.kind == LayerStateKind::kConvRecurrent) {
          LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
              encoder, state_->recurrent_states[l], *in_val_or_rec_[l]));
        }
      }
    }
    return absl::OkStatus();
  }

  // Encodes the KV cache updates of the layers the graph does not write and
  // the conv / recurrent state copies.
  absl::Status EncodeStateOutputs(wgpu::CommandEncoder& encoder,
                                  int start_pos,
                                  std::vector<ParamWrite>* deferred_params) {
    const int num_layers = layout_.num_layers();
    // KV copies first, in one compute pass.
    bool any_kv_copy = false;
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.kind == LayerStateKind::kKvCache &&
          !(l < static_cast<int>(in_graph_kv_writes_.size()) &&
            in_graph_kv_writes_[l])) {
        any_kv_copy = true;
        break;
      }
    }
    if (any_kv_copy) {
      wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
      absl::Status kv_status;
      for (int l = 0; l < num_layers && kv_status.ok(); ++l) {
        const LayerStateSpec& spec = layout_.layers[l];
        if (spec.kind != LayerStateKind::kKvCache ||
            (l < static_cast<int>(in_graph_kv_writes_.size()) &&
             in_graph_kv_writes_[l])) {
          continue;
        }
        kv_status.Update(CopyKvSlice(
            pass, spec, l, /*kv=*/0, *out_key_or_conv_[l],
            state_->key_caches[l], start_pos, deferred_params));
        if (kv_status.ok()) {
          kv_status.Update(CopyKvSlice(
              pass, spec, l, /*kv=*/1, *out_val_or_rec_[l],
              state_->value_caches[l], start_pos, deferred_params));
        }
      }
      pass.End();
      LRT_TENSOR_RETURN_IF_ERROR(kv_status);
    }
    for (int l = 0; l < num_layers; ++l) {
      const LayerStateSpec& spec = layout_.layers[l];
      if (spec.IsNone() || spec.kind == LayerStateKind::kKvCache) continue;
      LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
          encoder, *out_key_or_conv_[l], state_->conv_states[l]));
      if (spec.kind == LayerStateKind::kConvRecurrent) {
        LRT_TENSOR_RETURN_IF_ERROR(CopyGpuTensorFull(
            encoder, *out_val_or_rec_[l], state_->recurrent_states[l]));
      }
    }
    return absl::OkStatus();
  }

  absl::Status CopyKvSlice(wgpu::ComputePassEncoder& pass,
                           const LayerStateSpec& spec, int layer, int kv,
                           const WebGpuTensor& src, WebGpuTensor& dst_cache,
                           int start_pos,
                           std::vector<ParamWrite>* deferred_params) {
    const int cap_l = dst_cache.Width();
    const int seq_len = graph_.seq_len;
    if (cap_l <= 0 || seq_len <= 0) return absl::OkStatus();
    if (start_pos < 0 ||
        int64_t{start_pos} + seq_len > std::numeric_limits<int>::max()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid KV cache start position ", start_pos));
    }
    auto binding = [&](int part) -> StridedCopyBinding& {
      return kv_copy_bindings_[(static_cast<size_t>(layer) * 2 + kv) * 2 +
                               part];
    };
    if (spec.sliding_window <= 0) {
      return CopyKvRangeToGpuCache(
          state_->env, state_->kernels, pass, binding(0), src, dst_cache,
          /*src_start_pos=*/0,
          /*dst_start_pos=*/start_pos, seq_len, deferred_params);
    }
    const int keep = std::min(seq_len, cap_l);
    const int src_offset = seq_len - keep;
    const int dst_slot = spec.RingBufferSlot(start_pos + src_offset, cap_l);
    const int first_len = std::min(keep, cap_l - dst_slot);
    LRT_TENSOR_RETURN_IF_ERROR(CopyKvRangeToGpuCache(
        state_->env, state_->kernels, pass, binding(0), src, dst_cache,
        src_offset, dst_slot, first_len, deferred_params));
    if (first_len < keep) {
      LRT_TENSOR_RETURN_IF_ERROR(CopyKvRangeToGpuCache(
          state_->env, state_->kernels, pass, binding(1), src, dst_cache,
          src_offset + first_len, /*dst_start_pos=*/0, keep - first_len,
          deferred_params));
    }
    return absl::OkStatus();
  }

  // Records the command buffers of one step on the device state: state input
  // copies, the model, state output copies, then (with a readback) argmax or
  // top-k of the last token copied into `*readback`.
  absl::StatusOr<std::vector<wgpu::CommandBuffer>> RecordStep(
      int start_pos, int top_k, wgpu::Buffer* readback,
      uint64_t* readback_size, std::vector<ParamWrite>* deferred_params) {
    MlDriftWebGpuEnvironment& env = state_->env;
    std::vector<wgpu::CommandBuffer> cbs;
    {
      wgpu::CommandEncoder pre = env.device().CreateCommandEncoder();
      LRT_TENSOR_RETURN_IF_ERROR(EncodeStateInputs(pre));
      cbs.push_back(pre.Finish());
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<wgpu::CommandBuffer> model_cbs,
        runner_->inference_context().CreateCommandBuffers(
            env, ml_drift_webgpu_internal::NodesPerEncoder()));
    for (auto& cb : model_cbs) cbs.push_back(std::move(cb));
    wgpu::CommandEncoder post = env.device().CreateCommandEncoder();
    LRT_TENSOR_RETURN_IF_ERROR(
        EncodeStateOutputs(post, start_pos, deferred_params));
    if (readback != nullptr) {
      if (top_k > 0) {
        LRT_TENSOR_RETURN_IF_ERROR(topk_.Prepare(*state_, *out_logits_, top_k));
        *readback_size = static_cast<uint64_t>(top_k) * 8;
        LRT_TENSOR_RETURN_IF_ERROR(
            EnsureReadback(env, *readback_size, readback));
        wgpu::ComputePassEncoder pass = post.BeginComputePass();
        topk_.Encode(pass);
        pass.End();
        const int index = topk_.result_index();
        post.CopyBufferToBuffer(state_->topk_values[index], 0, *readback, 0,
                                top_k * sizeof(float));
        post.CopyBufferToBuffer(state_->topk_tokens[index], 0, *readback,
                                top_k * sizeof(float), top_k * sizeof(int32_t));
      } else {
        LRT_TENSOR_RETURN_IF_ERROR(PrepareArgMax(/*last_token_only=*/true));
        *readback_size = sizeof(int32_t);
        LRT_TENSOR_RETURN_IF_ERROR(
            EnsureReadback(env, *readback_size, readback));
        wgpu::ComputePassEncoder pass = post.BeginComputePass();
        last_token_argmax_.Encode(pass);
        pass.End();
        post.CopyBufferToBuffer(state_->argmax_indices, 0, *readback, 0, 4);
      }
    }
    cbs.push_back(post.Finish());
    return cbs;
  }

  absl::StatusOr<ForwardOutputs> RunImpl(const ForwardInputs& inputs) {
    if (has_bound_device_state_) {
      if (!inputs.key_caches.empty() || !inputs.value_caches.empty() ||
          !inputs.conv_states.empty() || !inputs.recurrent_states.empty()) {
        return absl::FailedPreconditionError(
            "This ML Drift pass keeps the sequence state on the GPU; pass no "
            "host state (empty state vectors in ForwardInputs).");
      }
      if (state_ == nullptr || state_->max_seq_len <= 0) {
        return absl::FailedPreconditionError(
            "The GPU sequence state is not allocated; call ResetState() "
            "before running this pass.");
      }
    } else {
      for (const LayerStateSpec& spec : layout_.layers) {
        if (spec.IsKvCache() && spec.int8_kv_cache) {
          return absl::FailedPreconditionError(
              "INT8 KV caches are kept on the GPU; call ResetState() before "
              "running this pass.");
        }
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<absl::Span<const float>> flat,
          FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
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

    MlDriftWebGpuEnvironment& env = state_->env;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::vector<absl::Span<const float>> flat_head,
        FlattenInputs(layout_, graph_.seq_len, graph_.cache_len, inputs));
    auto upload_inputs = [&]() -> absl::Status {
      for (size_t i = 0; i < in_head_.size(); ++i) {
        if (in_head_[i] == nullptr) continue;
        LRT_TENSOR_RETURN_IF_ERROR(UploadFloatInput(
            env, *in_head_[i], flat_head[i], &head_scratch_[i]));
      }
      if (in_kv_write_pos_ != nullptr) {
        LRT_TENSOR_RETURN_IF_ERROR(
            UploadKvWritePos(env, *in_kv_write_pos_, inputs.start_pos));
      }
      return absl::OkStatus();
    };
    LRT_TENSOR_RETURN_IF_ERROR(upload_inputs());

    enum class Readout { kNone, kArgMax, kTopK, kLogits };
    Readout readout = Readout::kLogits;
    const ml_drift::DataType logits_type = out_logits_->GetDataType();
    if (inputs.skip_logits) {
      readout = Readout::kNone;
    } else if (inputs.sample_argmax_only &&
               PrepareArgMax(inputs.last_token_logits_only).ok()) {
      readout = Readout::kArgMax;
    } else if (inputs.sample_top_k > 0 &&
               inputs.sample_top_k <= MaxDeviceTopK() &&
               inputs.sample_top_k < layout_.vocab_size &&
               out_logits_->GetDescriptor().GetBHWDCShape().w == 1 &&
               topk_.Prepare(*state_, *out_logits_, inputs.sample_top_k)
                   .ok()) {
      readout = Readout::kTopK;
    }

    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<wgpu::CommandBuffer> cbs,
        RecordStep(inputs.start_pos, /*top_k=*/0, /*readback=*/nullptr,
                   /*readback_size=*/nullptr, /*deferred_params=*/nullptr));
    wgpu::CommandEncoder tail = env.device().CreateCommandEncoder();
    uint64_t readback_size = 0;
    const ArgMaxEncoder& argmax =
        inputs.last_token_logits_only ? last_token_argmax_ : all_rows_argmax_;
    switch (readout) {
      case Readout::kNone:
        break;
      case Readout::kArgMax: {
        readback_size = argmax.num_rows() * sizeof(int32_t);
        LRT_TENSOR_RETURN_IF_ERROR(
            EnsureReadback(env, readback_size, &readback_));
        wgpu::ComputePassEncoder pass = tail.BeginComputePass();
        argmax.Encode(pass);
        pass.End();
        tail.CopyBufferToBuffer(state_->argmax_indices, 0, readback_, 0,
                                Align4(readback_size));
        break;
      }
      case Readout::kTopK: {
        const int k = topk_.k();
        readback_size = static_cast<uint64_t>(k) * 8;
        LRT_TENSOR_RETURN_IF_ERROR(
            EnsureReadback(env, readback_size, &readback_));
        wgpu::ComputePassEncoder pass = tail.BeginComputePass();
        topk_.Encode(pass);
        pass.End();
        const int index = topk_.result_index();
        tail.CopyBufferToBuffer(state_->topk_values[index], 0, readback_, 0,
                                k * sizeof(float));
        tail.CopyBufferToBuffer(state_->topk_tokens[index], 0, readback_,
                                k * sizeof(float), k * sizeof(int32_t));
        break;
      }
      case Readout::kLogits: {
        if (!IsWebGpuLinearBufferTensor(*out_logits_)) {
          return absl::UnimplementedError("Logits need BUFFER storage");
        }
        readback_size = out_logits_->GetMemorySizeInBytes();
        LRT_TENSOR_RETURN_IF_ERROR(
            EnsureReadback(env, readback_size, &readback_));
        tail.CopyBufferToBuffer(out_logits_->GetBufferHandle(),
                                out_logits_->offset(), readback_, 0,
                                Align4(readback_size));
        break;
      }
    }
    cbs.push_back(tail.Finish());
    env.queue().Submit(cbs.size(), cbs.data());
    cbs.clear();

    ForwardOutputs outputs;
    if (readout == Readout::kNone) {
      LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
    } else {
      // `map` may go out of scope with the map still pending (if `FinishMap`
      // fails): its callback only references the shared `map.result`.
      PendingMap map;
      StartMap(readback_, readback_size, &map);
      if (absl::Status s = FinishMap(env.device(), &map); !s.ok()) {
        DiscardReadback(&readback_);
        return s;
      }
      absl::Cleanup unmap = [this] { readback_.Unmap(); };
      if (readout == Readout::kArgMax) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            const void* mapped,
            MappedReadback(readback_, Align4(readback_size)));
        const int32_t* indices = static_cast<const int32_t*>(mapped);
        if (inputs.last_token_logits_only) {
          outputs.sampled_tokens.clear();
          outputs.sampled_token = static_cast<int>(indices[0]);
        } else {
          const int num_rows = static_cast<int>(argmax.num_rows());
          outputs.sampled_tokens.assign(indices, indices + num_rows);
          outputs.sampled_token = outputs.sampled_tokens.back();
        }
      } else if (readout == Readout::kTopK) {
        LRT_TENSOR_RETURN_IF_ERROR(ReadTopK(readback_, topk_.k(),
                                            &outputs.top_k_logits,
                                            &outputs.top_k_tokens));
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            const void* data, MappedReadback(readback_, Align4(readback_size)));
        const ml_drift::BHWDC shape =
            out_logits_->GetDescriptor().GetBHWDCShape();
        if (shape.w <= 0 || shape.c <= 0) {
          return absl::InternalError("Read back an empty logits tensor.");
        }
        if (IsPackedRowTensor(*out_logits_)) {
          if (logits_type == ml_drift::DataType::kFloat32) {
            SelectGpuLogits(static_cast<const float*>(data),
                            GpuLogitsLayout::kChannelSlices, shape.w, shape.c,
                            inputs.last_token_logits_only,
                            inputs.sample_argmax_only, &outputs);
          } else if (logits_type == ml_drift::DataType::kFloat16) {
            SelectGpuLogits(static_cast<const ml_drift::half*>(data),
                            GpuLogitsLayout::kChannelSlices, shape.w, shape.c,
                            inputs.last_token_logits_only,
                            inputs.sample_argmax_only, &outputs);
          } else {
            return absl::UnimplementedError("Unsupported logits type");
          }
        } else {
          // Any other layout: through a descriptor, as row-major BHWC.
          ml_drift::TensorDescriptor desc = out_logits_->GetDescriptor();
          std::vector<uint8_t> bytes(
              static_cast<const uint8_t*>(data),
              static_cast<const uint8_t*>(data) + readback_size);
          desc.SetData(std::move(bytes));
          ml_drift::TensorFloat32 t;
          desc.DownloadData(&t);
          const int channels = t.shape.c;
          const int rows = t.shape.b * t.shape.h * t.shape.w;
          if (rows <= 0 || channels <= 0) {
            return absl::InternalError("Downloaded an empty logits tensor.");
          }
          if (!inputs.last_token_logits_only && !inputs.sample_argmax_only) {
            outputs.logits = std::move(t.data);
          } else {
            SelectGpuLogits(t.data.data(), GpuLogitsLayout::kRowMajor, rows,
                            channels, inputs.last_token_logits_only,
                            inputs.sample_argmax_only, &outputs);
          }
        }
      }
    }

    const internal::ProfileMode profile_mode =
        profiled_ ? internal::ProfileMode::kOff
                  : internal::GetProfileModeFromEnv();
    if (profile_mode != internal::ProfileMode::kOff) {
      profiled_ = true;
      // Snapshot and restore mutable externally-bound state so repeated
      // profiling dispatches cannot corrupt subsequent steps.
      LRT_TENSOR_RETURN_IF_ERROR(upload_inputs());
      LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
      std::vector<WebGpuTensor*> mutable_tensors;
      if (has_bound_device_state_) {
        const internal::MutableProfileStates targets =
            internal::CollectMutableProfileStates(layout_, graph_.cache_len,
                                                  in_graph_kv_writes_);
        const auto add_if_allocated = [&](WebGpuTensor* tensor) {
          if (tensor != nullptr && tensor->IsValidMemory()) {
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
      std::vector<WebGpuTensor> backups;
      const auto check_errors = [&](int errors_before, int oom_before,
                                    absl::string_view what) -> absl::Status {
        const int errors =
            env.GetDeviceUnhandledErrorsTotalCount() - errors_before;
        if (errors <= 0) return absl::OkStatus();
        const int ooms =
            env.GetDeviceUnhandledErrorsOutOfMemoryCount() - oom_before;
        const std::string message =
            absl::StrCat("WebGPU reported ", errors, " error(s) (", ooms,
                         " out of memory) while ", what);
        return ooms > 0 ? absl::ResourceExhaustedError(message)
                        : absl::InternalError(message);
      };
      LRT_TENSOR_RETURN_IF_ERROR(internal::RunProfileWithStateRestore(
          profile_mode, "ML Drift WebGPU", graph_.seq_len, graph_.cache_len,
          [&]() -> absl::Status {
            if (mutable_tensors.empty()) return absl::OkStatus();
            const int errors_before = env.GetDeviceUnhandledErrorsTotalCount();
            const int oom_before =
                env.GetDeviceUnhandledErrorsOutOfMemoryCount();
            backups.resize(mutable_tensors.size());
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              LRT_TENSOR_RETURN_IF_ERROR(::ml_drift::webgpu::CreateTensor(
                  env.device(), mutable_tensors[i]->GetDescriptor(),
                  &backups[i]));
            }
            // Under native Dawn, `CreateTensor` may return OK with an error
            // buffer on OOM; check before encoding so OOM skips `Submit`.
            LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
            LRT_TENSOR_RETURN_IF_ERROR(check_errors(
                errors_before, oom_before, "allocating profile backups"));
            wgpu::CommandEncoder encoder = env.device().CreateCommandEncoder();
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              LRT_TENSOR_RETURN_IF_ERROR(
                  CopyGpuTensorFull(encoder, *mutable_tensors[i], backups[i]));
            }
            LRT_TENSOR_RETURN_IF_ERROR(state_->Submit(encoder));
            return check_errors(errors_before, oom_before,
                                "submitting profile backups");
          },
          [&]() -> absl::Status {
            if (mutable_tensors.empty()) return absl::OkStatus();
            LRT_TENSOR_RETURN_IF_ERROR(env.WaitForCompletion());
            const int errors_before = env.GetDeviceUnhandledErrorsTotalCount();
            const int oom_before =
                env.GetDeviceUnhandledErrorsOutOfMemoryCount();
            wgpu::CommandEncoder encoder = env.device().CreateCommandEncoder();
            for (size_t i = 0; i < mutable_tensors.size(); ++i) {
              LRT_TENSOR_RETURN_IF_ERROR(
                  CopyGpuTensorFull(encoder, backups[i], *mutable_tensors[i]));
            }
            LRT_TENSOR_RETURN_IF_ERROR(state_->Submit(encoder));
            return check_errors(errors_before, oom_before,
                                "restoring profile backups");
          },
          [&]() { return runner_->Profile(); }));
    }
    return outputs;
  }

  DecoderLayout layout_;
  ForwardGraph<MlDriftMixinTag> graph_;
  // Declared before `runner_` so the device state outlives the runner's
  // `InferenceContext` and external tensor bindings.
  std::shared_ptr<MlDriftWebGpuDeviceState> state_;
  std::unique_ptr<WebGpuRunner> runner_;
  bool has_bound_device_state_ = false;
  std::vector<bool> in_graph_kv_writes_;
  WebGpuTensor* in_kv_write_pos_ = nullptr;
  bool profiled_ = false;
  bool deferred_steps_supported_ = false;
  std::array<DeferredStep, kMaxDeferredSteps> steps_;
  int64_t next_step_id_ = 0;
  int64_t next_provide_id_ = 0;
  int64_t next_wait_id_ = 0;
  std::vector<std::vector<float>> zero_token_inputs_;
  std::vector<WebGpuTensor*> in_head_;
  WebGpuTensor* out_logits_ = nullptr;
  std::vector<WebGpuTensor*> out_key_or_conv_;
  std::vector<WebGpuTensor*> out_val_or_rec_;
  std::vector<WebGpuTensor*> in_key_or_conv_;
  std::vector<WebGpuTensor*> in_val_or_rec_;
  std::vector<std::vector<uint8_t>> head_scratch_;
  // Per (layer, key / value, ring buffer part).
  std::vector<StridedCopyBinding> kv_copy_bindings_;
  ArgMaxEncoder last_token_argmax_;
  ArgMaxEncoder all_rows_argmax_;
  TopKEncoder topk_;
  wgpu::Buffer readback_;
};

// Binds the in-graph KV cache writes of a decode pass to the device KV caches,
// so `EncodeStateOutputs` skips those layers.
absl::StatusOr<std::vector<bool>> BindInGraphKvCacheWrites(
    const DecoderLayout& layout, const ForwardGraph<MlDriftMixinTag>& graph,
    const WebGpuRunner& runner, MlDriftWebGpuDeviceState& state,
    ml_drift::ExternalTensorsInfo* external_tensors) {
  std::vector<bool> in_graph_kv_writes(layout.num_layers(), false);
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache() ||
        l >= static_cast<int>(graph.key_cache_writes.size()) ||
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
         {std::pair<std::string, WebGpuTensor*>{
              absl::StrCat("key_cache_write_", l), &state.key_caches[l]},
          {absl::StrCat("value_cache_write_", l), &state.value_caches[l]}}) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const ml_drift::TensorDescriptor desc,
                                  runner.GetTensorDescriptor(name));
      const ml_drift::TensorDescriptor cache_desc = cache->GetDescriptor();
      if (SameElementLayout(desc, cache_desc) &&
          desc.GetBHWDCShape() == cache_desc.GetBHWDCShape()) {
        continue;
      }
      compatible = false;
      absl::StrAppend(&mismatches, " ", name, " is [", DescribeTensor(desc),
                      "], the device cache is [", DescribeTensor(cache_desc),
                      "].");
    }
    if (!compatible) {
      ABSL_LOG(WARNING) << "Layer " << l
                        << ": the in-graph KV cache writes do not match the "
                           "device caches; appending them after the graph."
                        << mismatches;
      continue;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const ml_drift::ValueId key_id,
        runner.GetTensorValueId(absl::StrCat("key_cache_write_", l)));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const ml_drift::ValueId value_id,
        runner.GetTensorValueId(absl::StrCat("value_cache_write_", l)));
    external_tensors->immutable_tensors[key_id] = &state.key_caches[l];
    external_tensors->immutable_tensors[value_id] = &state.value_caches[l];
    in_graph_kv_writes[l] = true;
  }
  return in_graph_kv_writes;
}

}  // namespace

namespace internal {

bool MlDriftWebGpuCompiledIn() { return true; }

bool UseMlDriftWebGpu(const MlDriftBackendOptions& options) {
  switch (options.gpu_api) {
    case MlDriftBackendOptions::GpuApi::kWebGpu:
      return true;
    case MlDriftBackendOptions::GpuApi::kNative:
      return false;
    case MlDriftBackendOptions::GpuApi::kAuto: {
      const char* env = std::getenv("LRT_GPU_API");
      return env != nullptr && absl::EqualsIgnoreCase(env, "webgpu");
    }
  }
  return false;
}

std::shared_ptr<MlDriftWebGpuDeviceState> CreateMlDriftWebGpuDeviceState(
    const MlDriftBackendOptions& options) {
  auto state = std::make_shared<MlDriftWebGpuDeviceState>();
  // FP16 like the native OpenCL / Metal backends (and LiteRT's WebGPU
  // delegate); `LRT_F32F16=1` keeps FP16 storage with FP32 arithmetic.
  const bool force_f32f16 = BoolFromEnv("LRT_F32F16").value_or(false);
  state->precision =
      options.use_fp16
          ? (force_f32f16 ? ml_drift::CalculationsPrecision::kF32F16
                          : ml_drift::CalculationsPrecision::kF16)
          : ml_drift::CalculationsPrecision::kF32;
  state->allow_8bit_convs = BoolFromEnv("LRT_WEBGPU_8BIT_CONVS")
                                .value_or(Allow8BitConvsFromEnv(
                                    options.allow_8bit_convs));
  // Every pass compiles a freshly built graph with `shared_weights`, so the
  // host copies of fused weights can be dropped once they are uploaded.
  state->shared_weights.release_fused_host_buffers = true;
  state->weight_cache_path = options.weight_cache_path;
  state->weight_cache_model_token = options.weight_cache_model_token;
  std::string pipeline_cache_path = options.program_cache_path;
  if (pipeline_cache_path.empty()) {
    if (const char* env_path = std::getenv("LRT_GPU_PROGRAM_CACHE_PATH");
        env_path != nullptr && env_path[0] != '\0') {
      pipeline_cache_path = env_path;
    }
  }
  state->env.SetOptions({.pipeline_cache_path = pipeline_cache_path,
                         .use_low_power = false,
                         .force_buffer_storage = true});
  if (options.convert_weights_on_gpu) {
    ABSL_LOG_FIRST_N(INFO, 1)
        << "MlDriftBackendOptions::convert_weights_on_gpu is OpenCL-only; "
           "packing the weights on the CPU on WebGPU";
  }
  return state;
}

void SetMlDriftWebGpuPerformanceReporting(MlDriftWebGpuDeviceState& state,
                                         bool enabled) {
  state.performance_reporting = enabled;
}

absl::Status CheckMlDriftWebGpuAvailable() {
  static const absl::Status* const kStatus = [] {
    // Creating the instance and requesting an adapter is cheap compared to a
    // device; the environment of the device state makes the device.
    wgpu::RequestAdapterOptions options;
    options.powerPreference = wgpu::PowerPreference::HighPerformance;
#if defined(__APPLE__)
    options.backendType = wgpu::BackendType::Metal;
#elif defined(_WIN32)
    options.backendType = wgpu::BackendType::D3D12;
#else
    options.backendType = wgpu::BackendType::Vulkan;
#endif
    const wgpu::Instance& instance = ::ml_drift::webgpu::Instance::Get();
    if (!instance) {
      return new absl::Status(absl::FailedPreconditionError(
          "The ml_drift WebGPU backend could not create a Dawn instance."));
    }
    bool found = false;
    instance.RequestAdapter(
        &options, wgpu::CallbackMode::AllowSpontaneous,
        [](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter,
           wgpu::StringView, bool* found) {
          *found = status == wgpu::RequestAdapterStatus::Success && adapter;
        },
        &found);
    if (found) return new absl::Status();
    return new absl::Status(absl::FailedPreconditionError(
        "The ml_drift WebGPU backend needs a GPU with a D3D12 / Vulkan / Metal "
        "driver and Dawn found no adapter."));
  }();
  return *kStatus;
}

absl::Status ResetMlDriftWebGpuDeviceState(const DecoderLayout& layout,
                                           int max_seq_len,
                                           MlDriftWebGpuDeviceState* state) {
  return state->Reset(layout, max_seq_len);
}

absl::Status PrepareMlDriftWebGpuDeviceStateForCompile(
    const DecoderLayout& layout, int cache_len,
    MlDriftWebGpuDeviceState* state) {
  return state->EnsureAllocated(layout, cache_len);
}

bool UseMlDriftWebGpuKvCacheWrites(const DecoderLayout& layout, int seq_len,
                                   int cache_len,
                                   const MlDriftWebGpuDeviceState* state) {
  if (seq_len != 1 || cache_len <= 0 || state == nullptr ||
      !state->conv_recurrent_allocated ||
      state->num_layers != layout.num_layers() ||
      state->max_seq_len != cache_len) {
    return false;
  }
  return GetEnvBool("LRT_FUSED_KV_WRITE").value_or(true);
}

absl::StatusOr<std::unique_ptr<ForwardPass>> CompileMlDriftWebGpuLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftWebGpuDeviceState> state) {
  const absl::Time compile_start = absl::Now();
  // The KV caches the graph keeps as INT8 must be the INT8 device caches.
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (!spec.IsKvCache()) continue;
    for (const auto* list :
         {&graph.outputs.key_caches, &graph.outputs.value_caches,
          &graph.inputs.key_caches, &graph.inputs.value_caches}) {
      if (l < static_cast<int>(list->size()) && (*list)[l].GetStatus().ok() &&
          ((*list)[l].GetType() == Type::kI8) != spec.int8_kv_cache) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Layer ", l, " keys / values are ", ToString((*list)[l].GetType()),
            " but the layout's KV cache is ",
            spec.int8_kv_cache ? "INT8" : "float"));
      }
    }
  }
  LRT_TENSOR_RETURN_IF_ERROR(state->EnsureEnv());
  state->MaybeOpenWeightCache();
  absl::Cleanup abort_weight_cache = [&] { state->AbortWeightCache(); };
  std::vector<TensorHandle> runner_inputs = graph.input_handles;
  std::vector<TensorHandle> runner_outputs = graph.output_handles;
  const bool has_kv_writes = graph.kv_write_pos.GetStatus().ok();
  const bool bind_device_state =
      state->conv_recurrent_allocated &&
      state->num_layers == layout.num_layers() &&
      (graph.cache_len == 0 ||
       (state->max_seq_len > 0 && graph.cache_len == state->max_seq_len));
  if (has_kv_writes &&
      !(bind_device_state && graph.cache_len > 0 && graph.seq_len == 1)) {
    return absl::InvalidArgumentError(
        "In-graph KV cache writes need a decode pass (seq_len = 1) over the "
        "allocated device KV caches");
  }
  if (has_kv_writes) {
    runner_inputs.push_back(graph.kv_write_pos);
    for (const auto* list :
         {&graph.key_cache_writes, &graph.value_cache_writes}) {
      for (const TensorHandle& t : *list) {
        if (t.GetStatus().ok()) runner_outputs.push_back(t);
      }
    }
  }
  auto runner = std::make_unique<WebGpuRunner>(
      std::move(runner_inputs), std::move(runner_outputs), state->precision,
      &state->env, &state->shared_weights, state->allow_8bit_convs);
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

  ml_drift::ExternalTensorsInfo external_tensors;
  std::vector<bool> in_graph_kv_writes(layout.num_layers(), false);
  if (bind_device_state) {
    auto bind_external = [&](const std::string& name,
                             WebGpuTensor* tensor) -> absl::Status {
      absl::StatusOr<ml_drift::ValueId> id = runner->GetTensorValueId(name);
      if (!id.ok()) {
        if (absl::IsNotFound(id.status())) return absl::OkStatus();
        return id.status();
      }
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
          // `conv_state_in_<l>` (e.g. decomposed state outputs scheduled
          // before `logits`), and inter-workgroup data races when sibling
          // workgroups share a key head in a fused decode conv kernel.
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
          BindInGraphKvCacheWrites(layout, graph, *runner, *state,
                                   &external_tensors));
    }
  }

  LRT_TENSOR_RETURN_IF_ERROR(runner->BuildModel(external_tensors));
  const double intermediate_mb =
      static_cast<double>(
          runner->inference_context()
              .GetSizeOfMemoryAllocatedForIntermediateTensors()) /
      (1024.0 * 1024.0);
  const double const_mb =
      static_cast<double>(
          runner->inference_context().GetSizeOfMemoryAllocatedForConstTensors()) /
      (1024.0 * 1024.0);
  int num_in_graph_kv_writes = 0;
  for (bool b : in_graph_kv_writes) num_in_graph_kv_writes += b ? 1 : 0;
  ABSL_LOG(INFO) << "LRT_INIT_TIMING seq_len=" << graph.seq_len
                 << " cache_len=" << graph.cache_len << " api=webgpu"
                 << " prepare_ms=" << absl::ToDoubleMilliseconds(prepare_time)
                 << " " << runner->CompileTimingString()
                 << " in_graph_kv_writes=" << num_in_graph_kv_writes
                 << " pipeline_cache_hits="
                 << (state->env.pipeline_cache() != nullptr
                         ? state->env.pipeline_cache()->num_hits()
                         : 0)
                 << " pipeline_cache_stores="
                 << (state->env.pipeline_cache() != nullptr
                         ? state->env.pipeline_cache()->num_stores()
                         : 0)
                 << " compile_ms="
                 << absl::ToDoubleMilliseconds(absl::Now() - compile_start)
                 << absl::StrFormat(" intermediate_mb=%.2f const_mb=%.2f",
                                    intermediate_mb, const_mb);
  auto pass = std::make_unique<MlDriftWebGpuLayoutForwardPass>(
      layout, std::move(graph), std::move(runner), state, bind_device_state,
      std::move(in_graph_kv_writes));
  LRT_TENSOR_RETURN_IF_ERROR(pass->InitPointers());
  pass->InitDeferredSteps();
  pass->ReleaseCompileTemporaries();
  std::move(abort_weight_cache).Cancel();
  state->MaybeFinishWeightCache(absl::Now() - compile_start);
  state->env.SavePipelineCache();
  return pass;
}

void AbortMlDriftWebGpuWeightCache(MlDriftWebGpuDeviceState* state) {
  if (state != nullptr) state->AbortWeightCache();
}

void BeginMlDriftWebGpuCompileBatch(MlDriftWebGpuDeviceState* state) {
  if (state == nullptr) return;
  state->defer_weight_cache_finish = true;
  state->deferred_weight_cache_insert_time = absl::ZeroDuration();
}

void EndMlDriftWebGpuCompileBatch(MlDriftWebGpuDeviceState* state) {
  if (state == nullptr || !state->defer_weight_cache_finish) return;
  state->defer_weight_cache_finish = false;
  // A failed pass already aborted the cache (`AbortWeightCache`), which makes
  // this a no-op.
  state->MaybeFinishWeightCache(state->deferred_weight_cache_insert_time);
}

size_t MlDriftWebGpuWeightsCacheHits(const MlDriftWebGpuDeviceState* state) {
  return state != nullptr ? state->shared_weights.cache_hits : 0;
}

size_t MlDriftWebGpuWeightsCacheInserts(
    const MlDriftWebGpuDeviceState* state) {
  return state != nullptr ? state->shared_weights.cache_misses : 0;
}

void MlDriftWebGpuPreloadWeightCache(MlDriftWebGpuDeviceState* state) {
  // Without a model token, the first compiled pass derives one (see
  // `EnsureMlDriftWebGpuWeightCacheModelToken`) and opens the cache.
  if (state == nullptr || state->weight_cache_path.empty() ||
      state->weight_cache_model_token.empty()) {
    return;
  }
  if (!state->EnsureEnv().ok()) return;
  state->MaybeOpenWeightCache();
}

bool MlDriftWebGpuNeedsWeightCacheModelToken(
    const MlDriftWebGpuDeviceState* state) {
  return state != nullptr && !state->weight_cache_path.empty() &&
         !state->weight_cache_opened && state->weight_cache_model_token.empty();
}

void EnsureMlDriftWebGpuWeightCacheModelToken(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles,
    MlDriftWebGpuDeviceState* state) {
  if (!MlDriftWebGpuNeedsWeightCacheModelToken(state)) return;
  state->weight_cache_model_token =
      ml_drift_cache_internal::ResolveMlDriftWeightCacheModelToken(
          state->weight_cache_model_token, layout, output_handles);
}

bool MlDriftWebGpuHasPreloadedWeight(const MlDriftWebGpuDeviceState* state,
                                     absl::string_view name) {
  if (state == nullptr) return false;
  if (state->preloaded_exact_names.contains(name)) return true;
  return state->allow_preloaded_fused_stubs &&
         state->preloaded_fused_component_names.contains(name);
}

// Same as the OpenCL backend's `MlDriftCompileWeightSession::Impl`: serves
// stubs for the weights that the GPU already holds and records the weights of
// this pass, so that `Commit()` turns the ones uploaded by it into stubs.
class MlDriftWebGpuCompileWeightSession::Impl
    : public ::litert::tensor::examples::TensorMapping {
 public:
  static constexpr size_t kMaxRetainedTinyBufferBytes = 65536;

  Impl(MlDriftWebGpuDeviceState* state,
       ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix)
      : state_(state),
        weights_(weights),
        kv_only_prefix_(kv_only_prefix),
        scope_retention_(/*retain_leaf_tensors=*/false),
        // Keeps projections unfused unless the GPU holds their fused weight,
        // so that bufferless stubs don't fuse into a weight that isn't in
        // `shared_weights` (same as the OpenCL and Metal backends).
        fused_stub_filter_([state](absl::string_view fused_name) {
          return state == nullptr ||
                 state->shared_weights.descriptors.contains(fused_name);
        }) {
    if (state_ != nullptr) {
      prev_allow_fused_stubs_ = state_->allow_preloaded_fused_stubs;
      state_->allow_preloaded_fused_stubs = !kv_only_prefix_;
      if (state_->stub_cache_source != weights_) {
        state_->cached_weight_stubs.clear();
        state_->cached_fused_component_stubs.clear();
        state_->stub_cache_source = weights_;
      }
    }
    lazy_ =
        dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(weights_);
    if (lazy_ != nullptr) {
      prev_cache_loaded_ = lazy_->cache_loaded_tensors();
      lazy_->SetCacheLoadedTensors(false);
    }
  }

  ~Impl() override {
    if (state_ != nullptr) {
      state_->allow_preloaded_fused_stubs = prev_allow_fused_stubs_;
    }
    if (lazy_ != nullptr) lazy_->SetCacheLoadedTensors(prev_cache_loaded_);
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
    MlDriftWebGpuDeviceState::CachedWeightStub rec;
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
    // Drop the stub recorded by an earlier `Get` so `Commit()` doesn't re-add
    // it.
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
    for (const auto& [name, unused_desc] : state_->shared_weights.descriptors) {
      if (absl::EndsWith(name, ".sum_i") || absl::StrContains(name, ':')) {
        continue;
      }
      if (IsMissingCachedZpAdd(name, [&](const std::string& key) {
            return state_->shared_weights.descriptors.contains(key);
          })) {
        continue;
      }
      if (absl::StrContains(name, '+')) {
        for (absl::string_view part : absl::StrSplit(name, '+')) {
          if (!part.empty() &&
              !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
            fused_component_names.emplace(part);
          }
        }
      } else {
        exact_names.insert(name);
      }
    }
    for (auto& [model_name, rec] : recorded_) {
      const bool is_exact =
          !rec.tensor_name.empty() && exact_names.contains(rec.tensor_name);
      const bool is_fused_component = !rec.tensor_name.empty() &&
                                      fused_component_names.contains(
                                          rec.tensor_name);
      if (is_fused_component) {
        rec.buffer = nullptr;
        StripStubQuantization(rec);
        if (is_exact) {
          state_->cached_fused_component_stubs.erase(model_name);
          state_->cached_weight_stubs.insert_or_assign(model_name,
                                                       std::move(rec));
        } else if (!kv_only_prefix_) {
          state_->cached_fused_component_stubs.insert_or_assign(
              model_name, std::move(rec));
        }
      } else if (rec.buffer != nullptr || is_exact) {
        state_->cached_weight_stubs.insert_or_assign(model_name,
                                                     std::move(rec));
      }
    }
    recorded_.clear();
    for (auto it = state_->cached_weight_stubs.begin();
         it != state_->cached_weight_stubs.end();) {
      MlDriftWebGpuDeviceState::CachedWeightStub& stub = it->second;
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
      state_->cached_fused_component_stubs.insert_or_assign(it->first,
                                                            std::move(stub));
      state_->cached_weight_stubs.erase(it++);
    }
  }

 private:
  static void StripStubQuantization(
      MlDriftWebGpuDeviceState::CachedWeightStub& rec) {
    if (rec.quantization == nullptr) return;
    auto bwq = rec.quantization->As<const BlockwiseQuantization>();
    if (!bwq.ok()) return;
    const bool materialized = bwq->IsMaterialized();
    if (materialized && bwq->scales.empty()) return;
    ZeroPoints stub_zp;
    if (materialized && bwq->MayHaveFloatZeroPoints()) {
      stub_zp = ZeroPoints::Float(std::vector<float>{1.0f});
    } else if (materialized && bwq->HasIntegerZeroPoints()) {
      stub_zp = ZeroPoints::From(std::vector<int64_t>{1});
    }
    rec.quantization = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{}, std::move(stub_zp), bwq->block_size,
        bwq->quantized_dimension);
  }

  MlDriftWebGpuDeviceState* state_ = nullptr;
  ::litert::tensor::examples::TensorMapping* weights_ = nullptr;
  ::litert::tensor::examples::LazyTensorMapping* lazy_ = nullptr;
  bool prev_cache_loaded_ = true;
  bool prev_allow_fused_stubs_ = true;
  bool kv_only_prefix_ = false;
  graph::ScopeBoundaryRetentionGuard scope_retention_;
  BufferlessFcFusionFilter fused_stub_filter_;
  absl::flat_hash_map<std::string, MlDriftWebGpuDeviceState::CachedWeightStub>
      recorded_;
};

MlDriftWebGpuCompileWeightSession::MlDriftWebGpuCompileWeightSession(
    MlDriftWebGpuDeviceState* state,
    ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix)
    : impl_(std::make_unique<Impl>(state, weights, kv_only_prefix)) {}

MlDriftWebGpuCompileWeightSession::~MlDriftWebGpuCompileWeightSession() =
    default;

::litert::tensor::examples::TensorMapping&
MlDriftWebGpuCompileWeightSession::mapping() {
  return *impl_;
}

void MlDriftWebGpuCompileWeightSession::Commit() { impl_->Commit(); }

}  // namespace internal
}  // namespace litert::tensor::models::common
