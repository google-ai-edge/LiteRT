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

// TODO: b/577601974 - Agree on where fused GPU ops beyond simple ones belong
// (`models/<model>`, `models/common`, `litert/ml_drift`, or ML Drift), and
// write that policy into the Tensor API AGENTS.md.

#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::graph {
namespace {

using MlDriftTensorHandle = ::ml_drift::GpuModelBuilder::TensorHandle;

constexpr char kGdnRecurrenceShuffleShader[] = R"(
#pragma OPENCL EXTENSION ucl_wave_simd: enable
MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int k_lane = tid % K_THREADS;
  int v_lane = tid / K_THREADS;
  int v_slice = ucl::GetGroupId<0>() * V_TILE + v_lane;
  int h = ucl::GetGroupId<1>();
  int h_k = h / GQA_RATIO;
  int b = ucl::GetGroupId<2>();
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.output.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);
  SNAPSHOT_BATCH_REF
  int v_qkv_slice = V_OFFSET_SLICES + h * V_SLICES + v_slice;

  STATE_INIT_DECLS

  PREFETCH_INIT
  for (int t = 0; t < SEQ_LEN_EXPR; ++t) {
    LOAD_GATE
    LOAD_K
    LOAD_V
    LOAD_Q
    PREFETCH_NEXT
    float4 decay_vec = ucl::Init<float4>(gate_vec.x);
    float4 beta_factor = ucl::Init<float4>(gate_vec.y);

    DECAY_STEP

    float4 kv_mem = ucl::Init<float4>(0.0f);
    KV_MEM_STEP

    SIMD_REDUCE_KV_MEM

    float4 delta_slice = (v_vec - kv_mem) * beta_factor;

    UPDATE_STATE_STEP
    STATE_SNAPSHOT_STEP

    float4 my_attn_out = ucl::Init<float4>(0.0f);
    ATTN_OUT_STEP

    SIMD_REDUCE_ATTN_OUT

    if (k_lane == 0) {
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(my_attn_out); args.output.Write(lrt_wv, t, h, v_slice); }
    }
  }

  STATE_WRITE_OUT_STEP
}
)";

constexpr char kGdnRecurrenceSharedMemV2Shader[] = R"(
MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int k_slice = tid & 31;
  int v_local = tid >> 5;
  int v_slice = ucl::GetGroupId<0>() * 2 + v_local;
  int h = ucl::GetGroupId<1>();
  int h_k = h / GQA_RATIO;
  int b = ucl::GetGroupId<2>();
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.output.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);
  SNAPSHOT_BATCH_REF
  int v_qkv_slice = V_OFFSET_SLICES + h * V_SLICES + v_slice;

  __local float4 scratch_kv[128];
  __local float4 scratch_out[128];
  __local float scratch_kq[64];

  int k_base = k_slice * 4;
  float4 s0 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 0, h, v_slice));
  float4 s1 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 1, h, v_slice));
  float4 s2 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 2, h, v_slice));
  float4 s3 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 3, h, v_slice));

  for (int t = 0; t < SEQ_LEN_EXPR; ++t) {
    int buf_base = (t & 1) * 64 + v_local * 32;
    int kq_base = (t & 1) * 32;
    float4 gate_vec = ucl::Convert<float4>(args.gates.Read(t, h, 0));
    float4 decay_vec = ucl::Init<float4>(gate_vec.x);
    float4 beta_factor = ucl::Init<float4>(gate_vec.y);

    s0 = s0 * decay_vec;
    s1 = s1 * decay_vec;
    s2 = s2 * decay_vec;
    s3 = s3 * decay_vec;

    float4 k_val = ucl::Convert<float4>(args.k_t.Read(t, h_k, k_slice));
    float4 q_val = ucl::Convert<float4>(args.q_t.Read(t, h_k, k_slice));

    float4 kv_mem = s0 * ucl::Init<float4>(k_val.x) +
                    s1 * ucl::Init<float4>(k_val.y) +
                    s2 * ucl::Init<float4>(k_val.z) +
                    s3 * ucl::Init<float4>(k_val.w);
    float4 sq_mem = s0 * ucl::Init<float4>(q_val.x) +
                    s1 * ucl::Init<float4>(q_val.y) +
                    s2 * ucl::Init<float4>(q_val.z) +
                    s3 * ucl::Init<float4>(q_val.w);
    scratch_kv[buf_base + k_slice] = kv_mem;
    scratch_out[buf_base + k_slice] = sq_mem;
    if (v_local == 0) {
      scratch_kq[kq_base + k_slice] = dot(k_val, q_val);
    }
    ucl::SyncThreads<WorkGroup, Local>();
    if (k_slice < 8) {
      int idx = buf_base + k_slice;
      scratch_kv[idx] = scratch_kv[idx] + scratch_kv[idx + 8] +
                        scratch_kv[idx + 16] + scratch_kv[idx + 24];
      scratch_out[idx] = scratch_out[idx] + scratch_out[idx + 8] +
                         scratch_out[idx + 16] + scratch_out[idx + 24];
      if (v_local == 0) {
        int kidx = kq_base + k_slice;
        scratch_kq[kidx] = scratch_kq[kidx] + scratch_kq[kidx + 8] +
                           scratch_kq[kidx + 16] + scratch_kq[kidx + 24];
      }
    }
    ucl::SyncThreads<WorkGroup, Local>();
    kv_mem = scratch_kv[buf_base + 0] + scratch_kv[buf_base + 1] +
             scratch_kv[buf_base + 2] + scratch_kv[buf_base + 3] +
             scratch_kv[buf_base + 4] + scratch_kv[buf_base + 5] +
             scratch_kv[buf_base + 6] + scratch_kv[buf_base + 7];

    float4 v_vec = ucl::Convert<float4>(args.qkv.Read(t, b, v_qkv_slice));
    float4 delta_slice = (v_vec - kv_mem) * beta_factor;

    s0 = s0 + delta_slice * ucl::Init<float4>(k_val.x);
    s1 = s1 + delta_slice * ucl::Init<float4>(k_val.y);
    s2 = s2 + delta_slice * ucl::Init<float4>(k_val.z);
    s3 = s3 + delta_slice * ucl::Init<float4>(k_val.w);
    SHARED_STATE_SNAPSHOT_STEP

    if (k_slice == 0) {
      float4 sq_sum = scratch_out[buf_base + 0] + scratch_out[buf_base + 1] +
                      scratch_out[buf_base + 2] + scratch_out[buf_base + 3] +
                      scratch_out[buf_base + 4] + scratch_out[buf_base + 5] +
                      scratch_out[buf_base + 6] + scratch_out[buf_base + 7];
      float kq_sum = scratch_kq[kq_base + 0] + scratch_kq[kq_base + 1] +
                     scratch_kq[kq_base + 2] + scratch_kq[kq_base + 3] +
                     scratch_kq[kq_base + 4] + scratch_kq[kq_base + 5] +
                     scratch_kq[kq_base + 6] + scratch_kq[kq_base + 7];
      float4 out_sum = sq_sum + delta_slice * ucl::Init<float4>(kq_sum);
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(out_sum); args.output.Write(lrt_wv, t, h, v_slice); }
    }
  }

  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s0), k_base + 0, h, v_slice);
  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s1), k_base + 1, h, v_slice);
  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s2), k_base + 2, h, v_slice);
  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s3), k_base + 3, h, v_slice);
}
)";

constexpr char kGdnRecurrenceSharedMemShader[] = R"(
MAIN_FUNCTION($0) {
  int k_slice = ucl::GetLocalId<0>();
  int v_slice = ucl::GetGroupId<0>();
  int h = ucl::GetGroupId<1>();
  int h_k = h / GQA_RATIO;
  int b = ucl::GetGroupId<2>();
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.output.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);
  SNAPSHOT_BATCH_REF
  int v_qkv_slice = V_OFFSET_SLICES + h * V_SLICES + v_slice;

  __local float4 scratch_kv[HEAD_K_DIM_SLICES];
  __local float4 scratch_out[HEAD_K_DIM_SLICES];
  __local float scratch_kq[HEAD_K_DIM_SLICES];

  int k_base = k_slice * 4;
  float4 s0 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 0, h, v_slice));
  float4 s1 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 1, h, v_slice));
  float4 s2 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 2, h, v_slice));
  float4 s3 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 3, h, v_slice));

  for (int t = 0; t < SEQ_LEN_EXPR; ++t) {
    float4 gate_vec = ucl::Convert<float4>(args.gates.Read(t, h, 0));
    float4 decay_vec = ucl::Init<float4>(gate_vec.x);
    float4 beta_factor = ucl::Init<float4>(gate_vec.y);

    s0 = s0 * decay_vec;
    s1 = s1 * decay_vec;
    s2 = s2 * decay_vec;
    s3 = s3 * decay_vec;

    float4 k_val = ucl::Convert<float4>(args.k_t.Read(t, h_k, k_slice));
    float4 q_val = ucl::Convert<float4>(args.q_t.Read(t, h_k, k_slice));

    float4 kv_mem = s0 * ucl::Init<float4>(k_val.x) +
                    s1 * ucl::Init<float4>(k_val.y) +
                    s2 * ucl::Init<float4>(k_val.z) +
                    s3 * ucl::Init<float4>(k_val.w);
    float4 sq_mem = s0 * ucl::Init<float4>(q_val.x) +
                    s1 * ucl::Init<float4>(q_val.y) +
                    s2 * ucl::Init<float4>(q_val.z) +
                    s3 * ucl::Init<float4>(q_val.w);
    float kq_dot = dot(k_val, q_val);

    SHARED_REDUCE_KV_MEM

    float4 v_vec = ucl::Convert<float4>(args.qkv.Read(t, b, v_qkv_slice));
    float4 delta_slice = (v_vec - kv_mem) * beta_factor;

    s0 = s0 + delta_slice * ucl::Init<float4>(k_val.x);
    s1 = s1 + delta_slice * ucl::Init<float4>(k_val.y);
    s2 = s2 + delta_slice * ucl::Init<float4>(k_val.z);
    s3 = s3 + delta_slice * ucl::Init<float4>(k_val.w);
    SHARED_STATE_SNAPSHOT_STEP

    SHARED_REDUCE_ATTN_OUT
  }

  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s0), k_base + 0, h, v_slice);
  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s1), k_base + 1, h, v_slice);
  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s2), k_base + 2, h, v_slice);
  args.recurrent_state_out.Write(ucl::Convert<args.recurrent_state_out::type>(s3), k_base + 3, h, v_slice);
}
)";

std::string EmitRecurrentSnapshotWriteBlock(int seq_len, int num_v_heads,
                                            absl::string_view indent) {
  return absl::StrCat(indent, "if (t < ", seq_len - 1, ") {\n", indent,
                      "  int snap_h = t * ", num_v_heads, " + h;\n", indent,
                      "  args.recurrent_snapshots_out.Write("
                      "ucl::Convert<args.recurrent_snapshots_out::type>(s0), "
                      "k_base + 0, snap_h, v_slice);\n",
                      indent,
                      "  args.recurrent_snapshots_out.Write("
                      "ucl::Convert<args.recurrent_snapshots_out::type>(s1), "
                      "k_base + 1, snap_h, v_slice);\n",
                      indent,
                      "  args.recurrent_snapshots_out.Write("
                      "ucl::Convert<args.recurrent_snapshots_out::type>(s2), "
                      "k_base + 2, snap_h, v_slice);\n",
                      indent,
                      "  args.recurrent_snapshots_out.Write("
                      "ucl::Convert<args.recurrent_snapshots_out::type>(s3), "
                      "k_base + 3, snap_h, v_slice);\n",
                      indent, "}");
}

std::unique_ptr<::ml_drift::GPUOperation> CreateGdnRecurrenceOp(
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::TensorDescriptor& q_desc,
    const ::ml_drift::TensorDescriptor& k_desc,
    const ::ml_drift::TensorDescriptor& qkv_desc,
    const ::ml_drift::TensorDescriptor& gates_desc,
    const ::ml_drift::TensorDescriptor& state_in_desc,
    const ::ml_drift::TensorDescriptor& out_desc,
    const ::ml_drift::TensorDescriptor& state_out_desc, int v_offset_slices,
    const ::ml_drift::TensorDescriptor* recurrent_snapshots_desc = nullptr) {
  const auto q_shape = q_desc.GetBHWCShape();
  const auto out_shape = out_desc.GetBHWCShape();
  const int B = out_shape.b;
  const int H = out_shape.h;
  const int seq_len = out_shape.w;
  const int H_k = q_shape.h;
  const int gqa_ratio = H / H_k;
  const int D_k = q_shape.c;
  const int D_v = out_shape.c;
  const int q_slices = D_k / 4;
  const int v_slices = D_v / 4;

  const bool can_use_shuffle =
      SupportsWave32Vec4Shuffle(gpu_info) && (q_slices == 32);
  const bool use_shared_v2 =
      !can_use_shuffle && (q_slices == 32) && (v_slices % 2 == 0);

  int v_tile = 1;
  if (can_use_shuffle) {
    if (gpu_info.IsApiMetal()) {
      // On Apple GPUs, launching more 32-thread SIMD-groups across the GPU
      // cores hides state-register latency better than packing 4 value slices
      // per wave: v_tile=1 (512 waves) is fastest for decode and short
      // prefills, while v_tile=2 (256 waves) is fastest for long prefills.
      v_tile = (seq_len >= 256 && v_slices % 2 == 0 && q_slices >= 2) ? 2 : 1;
    } else if (v_slices % 4 == 0 && q_slices >= 4) {
      v_tile = 4;
    } else if (v_slices % 2 == 0 && q_slices >= 2) {
      v_tile = 2;
    }
    // Value slices per wave (`LRT_GDN_VTILE=1|2|4`, for tuning): fewer slices
    // per wave mean more waves (more latency hiding) but more shuffle rounds.
    if (const char* env = std::getenv("LRT_GDN_VTILE")) {
      int value = 0;
      if (absl::SimpleAtoi(env, &value) &&
          (value == 1 || value == 2 || value == 4) && v_slices % value == 0) {
        v_tile = value;
      }
    }
  }
  const int v_groups = v_slices / v_tile;
  const int k_threads = q_slices / v_tile;
  const int k_rounds = q_slices / k_threads;

  const ::ml_drift::int3 wg_size =
      use_shared_v2 ? ::ml_drift::int3(64, 1, 1)
                    : ::ml_drift::int3(q_slices, 1, 1);
  const ::ml_drift::int3 grid_size =
      use_shared_v2 ? ::ml_drift::int3(32 * v_slices, H, B)
                    : ::ml_drift::int3(q_slices * v_groups, H, B);
  auto op = std::make_unique<FixedWorkgroupOp>(grid_size, wg_size);
  op->AddSrcTensor("q_t", q_desc);
  op->AddSrcTensor("k_t", k_desc);
  op->AddSrcTensor("qkv", qkv_desc);
  op->AddSrcTensor("gates", gates_desc);
  op->AddSrcTensor("recurrent_state_in", state_in_desc);
  op->AddDstTensor("output", out_desc);
  op->AddDstTensor("recurrent_state_out", state_out_desc);
  const bool has_snapshots = recurrent_snapshots_desc != nullptr && seq_len > 1;
  if (has_snapshots) {
    op->AddDstTensor("recurrent_snapshots_out", *recurrent_snapshots_desc);
  }

  std::string code =
      can_use_shuffle ? kGdnRecurrenceShuffleShader
                      : (use_shared_v2 ? kGdnRecurrenceSharedMemV2Shader
                                       : kGdnRecurrenceSharedMemShader);

  // Per-step inputs of the shuffle kernel. With software pipelining the loads
  // of step t + 1 are issued at the start of step t, so their memory latency
  // overlaps the state-dependent arithmetic of step t instead of stalling
  // every step of the sequential recurrence. `LRT_GDN_PREFETCH=0` disables it.
  {
    const std::vector<std::pair<std::string, std::string>> step_inputs = {
        {"gate_vec", "args.gates.Read(T_IDX, h, 0)"},
        {"k_loaded", "args.k_t.Read(T_IDX, h_k, tid)"},
        {"v_vec", "args.qkv.Read(T_IDX, b, v_qkv_slice)"},
        {"q_loaded", "args.q_t.Read(T_IDX, h_k, tid)"},
    };
    const char* prefetch_env = std::getenv("LRT_GDN_PREFETCH");
    const bool prefetch =
        seq_len > 1 &&
        (prefetch_env == nullptr || absl::string_view(prefetch_env) != "0");
    std::string prefetch_init;
    std::string prefetch_next;
    std::vector<std::string> loads;
    for (const auto& [name, read] : step_inputs) {
      const std::string convert = absl::StrCat("ucl::Convert<float4>(", read,
                                               ")");
      if (prefetch) {
        absl::StrAppend(&prefetch_init, "  float4 ", name, "_next = ",
                        absl::StrReplaceAll(convert, {{"T_IDX", "0"}}), ";\n");
        absl::StrAppend(&prefetch_next, "      ", name, "_next = ",
                        absl::StrReplaceAll(convert, {{"T_IDX", "t_next"}}),
                        ";\n");
        loads.push_back(absl::StrCat("float4 ", name, " = ", name, "_next;"));
      } else {
        loads.push_back(absl::StrCat(
            "float4 ", name, " = ",
            absl::StrReplaceAll(convert, {{"T_IDX", "t"}}), ";"));
      }
    }
    if (prefetch) {
      prefetch_next = absl::StrCat("    {\n      int t_next = min(t + 1, ",
                                   seq_len - 1, ");\n", prefetch_next,
                                   "    }");
    }
    absl::StrReplaceAll({{"PREFETCH_INIT", prefetch_init},
                         {"PREFETCH_NEXT", prefetch_next},
                         {"LOAD_GATE", loads[0]},
                         {"LOAD_K", loads[1]},
                         {"LOAD_V", loads[2]},
                         {"LOAD_Q", loads[3]}},
                        &code);
  }

  std::string state_init_decls;
  std::string decay_step;
  std::string kv_mem_step;
  std::string simd_reduce_kv_mem;
  std::string update_state_step;
  std::string state_snapshot_step;
  std::string attn_out_step;
  std::string simd_reduce_attn_out;
  std::string state_write_out_step;

  for (int m = 0; m < k_rounds; ++m) {
    const std::string ms = std::to_string(m);
    const std::string k_slice_expr =
        (m == 0) ? "k_lane" : "(k_lane + " + ms + " * K_THREADS)";
    const std::string lane_expr =
        (m == 0) ? "k_lane" : "k_lane + " + ms + " * K_THREADS";
    const std::string shuffle_k_expr =
        "ucl::WaveShuffle(k_loaded, ucl::Convert<uint>(" + lane_expr + "))";
    const std::string shuffle_q_expr =
        "ucl::WaveShuffle(q_loaded, ucl::Convert<uint>(" + lane_expr + "))";

    state_init_decls +=
        "  int k_base_" + ms + " = " + k_slice_expr + " * 4;\n" +
        "  float4 s0_" + ms +
        " = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base_" + ms +
        " + 0, h, v_slice));\n" + "  float4 s1_" + ms +
        " = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base_" + ms +
        " + 1, h, v_slice));\n" + "  float4 s2_" + ms +
        " = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base_" + ms +
        " + 2, h, v_slice));\n" + "  float4 s3_" + ms +
        " = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base_" + ms +
        " + 3, h, v_slice));\n";

    decay_step += "    s0_" + ms + " = s0_" + ms + " * decay_vec;\n" +
                  "    s1_" + ms + " = s1_" + ms + " * decay_vec;\n" +
                  "    s2_" + ms + " = s2_" + ms + " * decay_vec;\n" +
                  "    s3_" + ms + " = s3_" + ms + " * decay_vec;\n";

    kv_mem_step +=
        "    {\n"
        "      float4 k_val_" +
        ms + " = " + shuffle_k_expr +
        ";\n"
        "      kv_mem += s0_" +
        ms + " * ucl::Init<float4>(k_val_" + ms + ".x) +\n" +
        "                s1_" + ms + " * ucl::Init<float4>(k_val_" + ms +
        ".y) +\n" + "                s2_" + ms +
        " * ucl::Init<float4>(k_val_" + ms + ".z) +\n" +
        "                s3_" + ms + " * ucl::Init<float4>(k_val_" + ms +
        ".w);\n"
        "    }\n";

    update_state_step +=
        "    {\n"
        "      float4 k_val_" +
        ms + " = " + shuffle_k_expr +
        ";\n"
        "      s0_" +
        ms + " = s0_" + ms + " + delta_slice * ucl::Init<float4>(k_val_" +
        ms + ".x);\n" + "      s1_" + ms + " = s1_" + ms +
        " + delta_slice * ucl::Init<float4>(k_val_" + ms + ".y);\n" +
        "      s2_" + ms + " = s2_" + ms +
        " + delta_slice * ucl::Init<float4>(k_val_" + ms + ".z);\n" +
        "      s3_" + ms + " = s3_" + ms +
        " + delta_slice * ucl::Init<float4>(k_val_" + ms +
        ".w);\n"
        "    }\n";

    attn_out_step +=
        "    {\n"
        "      float4 q_val_" +
        ms + " = " + shuffle_q_expr +
        ";\n"
        "      my_attn_out += s0_" +
        ms + " * ucl::Init<float4>(q_val_" + ms + ".x) +\n" +
        "                     s1_" + ms + " * ucl::Init<float4>(q_val_" +
        ms + ".y) +\n" + "                     s2_" + ms +
        " * ucl::Init<float4>(q_val_" + ms + ".z) +\n" +
        "                     s3_" + ms + " * ucl::Init<float4>(q_val_" +
        ms +
        ".w);\n"
        "    }\n";

    state_write_out_step +=
        "  args.recurrent_state_out.Write("
        "ucl::Convert<args.recurrent_state_out::type>(s0_" +
        ms + "), k_base_" + ms + " + 0, h, v_slice);\n" +
        "  args.recurrent_state_out.Write("
        "ucl::Convert<args.recurrent_state_out::type>(s1_" +
        ms + "), k_base_" + ms + " + 1, h, v_slice);\n" +
        "  args.recurrent_state_out.Write("
        "ucl::Convert<args.recurrent_state_out::type>(s2_" +
        ms + "), k_base_" + ms + " + 2, h, v_slice);\n" +
        "  args.recurrent_state_out.Write("
        "ucl::Convert<args.recurrent_state_out::type>(s3_" +
        ms + "), k_base_" + ms + " + 3, h, v_slice);\n";
    if (has_snapshots) {
      state_snapshot_step +=
          "      args.recurrent_snapshots_out.Write("
          "ucl::Convert<args.recurrent_snapshots_out::type>(s0_" +
          ms + "), k_base_" + ms + " + 0, snap_h, v_slice);\n" +
          "      args.recurrent_snapshots_out.Write("
          "ucl::Convert<args.recurrent_snapshots_out::type>(s1_" +
          ms + "), k_base_" + ms + " + 1, snap_h, v_slice);\n" +
          "      args.recurrent_snapshots_out.Write("
          "ucl::Convert<args.recurrent_snapshots_out::type>(s2_" +
          ms + "), k_base_" + ms + " + 2, snap_h, v_slice);\n" +
          "      args.recurrent_snapshots_out.Write("
          "ucl::Convert<args.recurrent_snapshots_out::type>(s3_" +
          ms + "), k_base_" + ms + " + 3, snap_h, v_slice);\n";
    }
  }
  if (has_snapshots) {
    state_snapshot_step = absl::StrCat("    if (t < ", seq_len - 1,
                                       ") {\n      int snap_h = t * ", H,
                                       " + h;\n", state_snapshot_step, "    }");
  }
  const std::string shared_state_snapshot_step =
      has_snapshots ? EmitRecurrentSnapshotWriteBlock(seq_len, H, "    ") : "";
  const std::string snapshot_batch_ref =
      has_snapshots ? "args.recurrent_snapshots_out.SetBatchRef(b);" : "";

  for (int offset = 1; offset < k_threads; offset *= 2) {
    const std::string os = std::to_string(offset);
    simd_reduce_kv_mem +=
        "    kv_mem += ucl::WaveShuffleXor(kv_mem, " + os + "u);\n";
    simd_reduce_attn_out +=
        "    my_attn_out += ucl::WaveShuffleXor(my_attn_out, " + os + "u);\n";
  }

  const std::string step_end_sync =
      (seq_len > 1) ? "ucl::SyncThreads<WorkGroup, Local>();" : "";

  std::string shared_reduce_kv_mem;
  std::string shared_reduce_attn_out;
  if (q_slices == 1) {
    shared_reduce_kv_mem = "    // q_slices == 1: no reduction needed.";
    shared_reduce_attn_out = R"(    float4 out_sum = sq_mem + delta_slice * ucl::Init<float4>(kq_dot);
    { args.output::type lrt_wv = ucl::Convert<args.output::type>(out_sum); args.output.Write(lrt_wv, t, h, v_slice); })";
  } else if (q_slices == 32) {
    shared_reduce_kv_mem = R"(scratch_kv[k_slice] = kv_mem;
    scratch_out[k_slice] = sq_mem;
    scratch_kq[k_slice] = kq_dot;
    ucl::SyncThreads<WorkGroup, Local>();
    if (k_slice < 8) {
      scratch_kv[k_slice] = scratch_kv[k_slice] + scratch_kv[k_slice + 8] +
                            scratch_kv[k_slice + 16] + scratch_kv[k_slice + 24];
      scratch_out[k_slice] = scratch_out[k_slice] + scratch_out[k_slice + 8] +
                             scratch_out[k_slice + 16] + scratch_out[k_slice + 24];
      scratch_kq[k_slice] = scratch_kq[k_slice] + scratch_kq[k_slice + 8] +
                            scratch_kq[k_slice + 16] + scratch_kq[k_slice + 24];
    }
    ucl::SyncThreads<WorkGroup, Local>();
    kv_mem = scratch_kv[0] + scratch_kv[1] + scratch_kv[2] + scratch_kv[3] +
             scratch_kv[4] + scratch_kv[5] + scratch_kv[6] + scratch_kv[7];)";
    shared_reduce_attn_out =
        absl::StrCat(R"(if (k_slice == 0) {
      float4 sq_sum = scratch_out[0] + scratch_out[1] + scratch_out[2] + scratch_out[3] +
                      scratch_out[4] + scratch_out[5] + scratch_out[6] + scratch_out[7];
      float kq_sum = scratch_kq[0] + scratch_kq[1] + scratch_kq[2] + scratch_kq[3] +
                     scratch_kq[4] + scratch_kq[5] + scratch_kq[6] + scratch_kq[7];
      float4 out_sum = sq_sum + delta_slice * ucl::Init<float4>(kq_sum);
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(out_sum); args.output.Write(lrt_wv, t, h, v_slice); }
    }
    )",
                     step_end_sync);
  } else {
    shared_reduce_kv_mem = R"(scratch_kv[k_slice] = kv_mem;
    scratch_out[k_slice] = sq_mem;
    scratch_kq[k_slice] = kq_dot;
    ucl::SyncThreads<WorkGroup, Local>();
    // Halves the number of partial sums each step, folding in the odd one out
    // when it is odd, so that any number of key slices is reduced.
    for (int n = HEAD_K_DIM_SLICES; n > 1; n = (n + 1) / 2) {
      int stride = (n + 1) / 2;
      if (k_slice < stride && k_slice + stride < n) {
        scratch_kv[k_slice] += scratch_kv[k_slice + stride];
        scratch_out[k_slice] += scratch_out[k_slice + stride];
        scratch_kq[k_slice] += scratch_kq[k_slice + stride];
      }
      ucl::SyncThreads<WorkGroup, Local>();
    }
    kv_mem = scratch_kv[0];)";
    shared_reduce_attn_out =
        absl::StrCat(R"(if (k_slice == 0) {
      float4 out_sum = scratch_out[0] + delta_slice * ucl::Init<float4>(scratch_kq[0]);
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(out_sum); args.output.Write(lrt_wv, t, h, v_slice); }
    }
    )",
                     step_end_sync);
  }

  absl::StrReplaceAll(
      {{"STATE_INIT_DECLS", absl::StripAsciiWhitespace(state_init_decls)},
       {"DECAY_STEP", absl::StripAsciiWhitespace(decay_step)},
       {"KV_MEM_STEP", absl::StripAsciiWhitespace(kv_mem_step)},
       {"SIMD_REDUCE_KV_MEM", absl::StripAsciiWhitespace(simd_reduce_kv_mem)},
       {"UPDATE_STATE_STEP", absl::StripAsciiWhitespace(update_state_step)},
       {"STATE_SNAPSHOT_STEP", absl::StripAsciiWhitespace(state_snapshot_step)},
       {"SHARED_STATE_SNAPSHOT_STEP", shared_state_snapshot_step},
       {"SNAPSHOT_BATCH_REF", snapshot_batch_ref},
       {"ATTN_OUT_STEP", absl::StripAsciiWhitespace(attn_out_step)},
       {"SIMD_REDUCE_ATTN_OUT",
        absl::StripAsciiWhitespace(simd_reduce_attn_out)},
       {"STATE_WRITE_OUT_STEP",
        absl::StripAsciiWhitespace(state_write_out_step)},
       {"STEP_END_SYNC", step_end_sync},
       {"SHARED_REDUCE_KV_MEM", shared_reduce_kv_mem},
       {"SHARED_REDUCE_ATTN_OUT", shared_reduce_attn_out}},
      &code);

  absl::StrReplaceAll({{"SEQ_LEN_EXPR", std::to_string(seq_len)},
                       {"V_TILE", std::to_string(v_tile)},
                       {"K_THREADS", std::to_string(k_threads)},
                       {"HEAD_K_DIM_SLICES", std::to_string(q_slices)},
                       {"V_OFFSET_SLICES", std::to_string(v_offset_slices)},
                       {"V_SLICES", std::to_string(v_slices)},
                       {"GQA_RATIO", std::to_string(gqa_ratio)}},
                      &code);

  if (can_use_shuffle) {
    ResolveWaveSimd(gpu_info, &code);
  }

  op->code_ = std::move(code);
  return op;
}

// Whether the 32-lane work groups of the Gated DeltaNet prep / post kernels
// reduce with SIMD shuffles: on Apple GPUs such a work group is a single
// SIMD-group, so the shuffles replace the local-memory tree and its barriers.
// `LRT_GDN_WAVE_REDUCE=0|1` overrides.
bool UseWaveReduce32(const ::ml_drift::GpuInfo& gpu_info) {
  if (const char* env = std::getenv("LRT_GDN_WAVE_REDUCE")) {
    if (absl::string_view(env) == "0") return false;
    if (absl::string_view(env) == "1") {
      return SupportsWave32Vec4Shuffle(gpu_info);
    }
  }
  return gpu_info.IsApple() && SupportsWave32Vec4Shuffle(gpu_info);
}

// Tokens per work group of the Gated DeltaNet conv / post kernels
// (`LRT_GDN_TOKENS_PER_GROUP=1|2|4|8` overrides): long sequences amortize the
// per-group work over several tokens.
int TokensPerGdnWorkGroup(int seq_len) {
  if (const char* env = std::getenv("LRT_GDN_TOKENS_PER_GROUP")) {
    int value = 0;
    if (absl::SimpleAtoi(env, &value) &&
        (value == 1 || value == 2 || value == 4 || value == 8)) {
      return value;
    }
  }
  return seq_len >= 16 ? 4 : 1;
}

// Code filling the array `<sums>[TOKENS]` (declared by the caller) with the
// sums of the float expression `value` (in terms of the token index `j`) over
// the 32 lanes (`lane` = local id) of a work group. The local-memory variant
// needs `__local float <scratch>[TOKENS * 32];` in the kernel and uniform
// control flow; the wave variant needs the `ucl_wave_simd` pragma and
// `ResolveWaveSimd`.
std::string WorkGroupSums32(bool wave, absl::string_view value,
                            absl::string_view sums, absl::string_view scratch,
                            absl::string_view lane) {
  if (wave) {
    return absl::StrReplaceAll(
        R"(for (int j = 0; j < TOKENS; ++j) {
    float part = VALUE;
    part += ucl::WaveShuffleXor(part, 16u);
    part += ucl::WaveShuffleXor(part, 8u);
    part += ucl::WaveShuffleXor(part, 4u);
    part += ucl::WaveShuffleXor(part, 2u);
    part += ucl::WaveShuffleXor(part, 1u);
    SUMS[j] = part;
  }
)",
        {{"VALUE", value}, {"SUMS", sums}});
  }
  return absl::StrReplaceAll(
      R"(for (int j = 0; j < TOKENS; ++j) {
    SCRATCH[j * 32 + LANE] = VALUE;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (LANE < 8) {
    for (int j = 0; j < TOKENS; ++j) {
      int i = j * 32 + LANE;
      SCRATCH[i] += SCRATCH[i + 8] + SCRATCH[i + 16] + SCRATCH[i + 24];
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
  for (int j = 0; j < TOKENS; ++j) {
    int i = j * 32;
    SUMS[j] = SCRATCH[i] + SCRATCH[i + 1] + SCRATCH[i + 2] + SCRATCH[i + 3] +
              SCRATCH[i + 4] + SCRATCH[i + 5] + SCRATCH[i + 6] + SCRATCH[i + 7];
  }
)",
      {{"SCRATCH", scratch},
       {"LANE", lane},
       {"VALUE", value},
       {"SUMS", sums}});
}

// --- Chunked Gated DeltaNet recurrence (long prefills) ----------------------
//
// The sequential kernel above walks the T tokens one after the other. For long
// prefills the chunked (WY / UT transform) form of the delta rule (Yang et
// al., "Gated Delta Networks", 2024; `torch_chunk_gated_delta_rule` in Hugging
// Face transformers) turns most of the work into small matrix products. For
// the tokens i, j = 0..C-1 of a chunk, with the cumulative log decay
// gamma_i = sum_{m <= i} log(decay_m) and S the state at the chunk start:
//
//   L   = tril(beta_i (k_i . k_j) exp(gamma_i - gamma_j), -1),  T = (I + L)^-1
//   QKm = tril((q_i . k_j) exp(gamma_i - gamma_j)),             M = QKm T
//   R   = beta * (V - exp(gamma) * (K S))
//   V'  = T R                                   (the per-token deltas)
//   O   = exp(gamma) * (Q S) + QKm V' = exp(gamma) * (Q S) + M R
//   S   = exp(gamma_C) S + K^T (exp(gamma_C - gamma) * V')
//
// `gdn_chunk_prep` computes T, M and the decay factors of all chunks in
// parallel; `gdn_chunk_scan` then walks the chunks of each head in order, one
// SIMD group per (head, value tile), with the fp32 state tile in local memory.
// Exponents are never positive, so nothing overflows for strong decay.

struct GdnChunkConfig {
  // Tokens per chunk.
  int chunk = 32;
  // Value slices (4 value channels each) per `gdn_chunk_scan` SIMD group.
  int value_slices = 2;
  // Loads the operands of the next iteration of the scan loops ahead.
  bool prefetch = false;
  // Synchronizes the (single SIMD group) scan workgroup with SIMD-group
  // barriers instead of workgroup barriers (Metal only).
  bool simd_barriers = false;
};

constexpr int kGdnChunkLanes = 32;
// Shortest sequence that takes the chunked path (decode and short prefills
// keep the sequential kernel).
constexpr int kGdnChunkMinTokens = 128;
// Local memory available to a workgroup.
constexpr int kGdnLocalMemoryBudget = 32 * 1024;

// `LRT_GDN_CHUNK_CFG=<chunk>x<value_slices>[p][b]` (e.g. `32x2`; `p` enables
// `prefetch`, `b` `simd_barriers`), for tuning.
GdnChunkConfig GetGdnChunkConfig(const ::ml_drift::GpuInfo& gpu_info) {
  GdnChunkConfig config;
  const bool metal_wave32 =
      gpu_info.IsApiMetal() && !gpu_info.metal_info.is_simulator &&
      (gpu_info.IsApple() || gpu_info.IsWaveSizeEqualTo32());
  const char* env = std::getenv("LRT_GDN_CHUNK_CFG");
  if (env != nullptr) {
    absl::string_view value(env);
    while (!value.empty() && (value.back() == 'p' || value.back() == 'b')) {
      (value.back() == 'p' ? config.prefetch : config.simd_barriers) = true;
      value.remove_suffix(1);
    }
    const std::vector<absl::string_view> parts = absl::StrSplit(value, 'x');
    int chunk = 0;
    int value_slices = 0;
    if (parts.size() == 2 && absl::SimpleAtoi(parts[0], &chunk) &&
        absl::SimpleAtoi(parts[1], &value_slices)) {
      config.chunk = chunk;
      config.value_slices = value_slices;
    }
  } else if (metal_wave32) {
    // `gdn_chunk_scan` runs a single 32-lane SIMD group per workgroup; Metal
    // `simdgroup_barrier` synchronizes local memory without a full workgroup
    // barrier on 32-lane SIMD GPUs.
    config.simd_barriers = true;
  }
  config.simd_barriers = config.simd_barriers && metal_wave32;
  return config;
}

// Local memory of `gdn_chunk_prep` (decays, betas, L and QKm) and of
// `gdn_chunk_scan` (state tile, R and V' of a value tile).
int GdnChunkPrepLocalMemoryBytes(int chunk) {
  return 4 * (3 * chunk + 2 * chunk * chunk);
}
int GdnChunkScanLocalMemoryBytes(const GdnChunkConfig& config, int k_slices) {
  return 16 * config.value_slices * (4 * k_slices + 2 * config.chunk);
}

bool IsGdnChunkConfigSupported(const GdnChunkConfig& config, int k_slices,
                               int v_slices) {
  if (config.value_slices <= 0 ||
      kGdnChunkLanes % config.value_slices != 0) {
    return false;
  }
  const int row_lanes = kGdnChunkLanes / config.value_slices;
  if (config.chunk < 4 || config.chunk % 4 != 0 ||
      config.chunk % row_lanes != 0 ||
      GdnChunkPrepLocalMemoryBytes(config.chunk) > kGdnLocalMemoryBudget) {
    return false;
  }
  const int rows_per_lane = config.chunk / row_lanes;
  if (rows_per_lane != 1 && rows_per_lane != 2 && rows_per_lane != 4) {
    return false;
  }
  return k_slices % row_lanes == 0 && v_slices % config.value_slices == 0 &&
         GdnChunkScanLocalMemoryBytes(config, k_slices) <=
             kGdnLocalMemoryBudget;
}

// Whether the recurrence of a `seq_len`-token pass takes the chunked path.
// `LRT_GDN_CHUNKED=0` disables it, `LRT_GDN_CHUNKED=1` forces it for any
// prefill (for tests and tuning).
bool UseGdnChunked(int seq_len, int k_slices, int v_slices,
                   const GdnChunkConfig& config) {
  if (!IsGdnChunkConfigSupported(config, k_slices, v_slices)) return false;
  if (const char* env = std::getenv("LRT_GDN_CHUNKED")) {
    const absl::string_view mode(env);
    if (mode == "0") return false;
    if (mode == "1") return seq_len > 1;
  }
  return seq_len >= kGdnChunkMinTokens;
}

// `gdn_chunk_prep`: one workgroup per (chunk, value head). Row
// `(h * num_chunks + n) * chunk + m` of `chunk_mats` holds column m of T and
// M, interleaved by row pairs: float4 p is (T[2p][m], T[2p + 1][m], M[2p][m],
// M[2p + 1][m]), so a scan lane reads the T and M entries of its two rows with
// one load. `chunk_gates` holds (exp(gamma_i), beta_i, exp(gamma_C - gamma_i),
// exp(gamma_C)) per token. Tokens past `seq_len` get beta = 0 and decay = 1,
// so they change nothing.
std::string GenerateGdnChunkPrepCode(const ::ml_drift::GpuInfo& gpu_info,
                                     int chunk, int wg_size, int k_slices,
                                     int seq_len, int num_chunks,
                                     int gqa_ratio) {
  const int nb = chunk / 4;
  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(", wg_size,
                    ", 1, 1)))\n");
  }
  absl::StrAppend(&c, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int n = ucl::GetGroupId<0>();
  int h = ucl::GetGroupId<1>();
  int b = ucl::GetGroupId<2>();
  int h_k = h / )",
                  gqa_ratio, R"(;
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.gates.SetBatchRef(b);
  args.chunk_mats.SetBatchRef(b);
  args.chunk_gates.SetBatchRef(b);
  int t0 = n * )",
                  chunk, R"(;
  int mrow0 = (h * )",
                  num_chunks, " + n) * ", chunk, R"(;
  __local float lg_sh[)",
                  chunk, R"(];
  __local float gam_sh[)",
                  chunk, R"(];
  __local float beta_sh[)",
                  chunk, R"(];
  __local float l_sh[)",
                  chunk * chunk, R"(];
  __local float qk_sh[)",
                  chunk * chunk, R"(];
  if (tid < )",
                  chunk, R"() {
    int t = t0 + tid;
    float lg = 0.0f;
    float bt = 0.0f;
    if (t < )",
                  seq_len, R"() {
      float4 gv = ucl::Convert<float4>(args.gates.Read(t, h, 0));
      lg = log(max(gv.x, 1e-30f));
      bt = gv.y;
    }
    lg_sh[tid] = lg;
    beta_sh[tid] = bt;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (tid < )",
                  chunk, R"() {
    float acc = 0.0f;
    for (int m = 0; m <= tid; ++m) {
      acc += lg_sh[m];
    }
    gam_sh[tid] = acc;
  }
  ucl::SyncThreads<WorkGroup, Local>();
)");

  // K K^T and Q K^T of a 4x4 block of the chunk, scaled into L and QKm.
  const char* const kComp[4] = {"x", "y", "z", "w"};
  absl::StrAppend(&c, "  if (tid < ", nb * nb, ") {\n", "    int bi = tid / ",
                  nb, ";\n", "    int bj = tid % ", nb, ";\n");
  for (int r = 0; r < 4; ++r) {
    absl::StrAppend(&c, "    float4 a", r, " = ucl::Init<float4>(0.0f);\n",
                    "    float4 c", r, " = ucl::Init<float4>(0.0f);\n");
  }
  absl::StrAppend(&c, "    if (bi >= bj) {\n");
  for (int r = 0; r < 4; ++r) {
    absl::StrAppend(&c, "      int tr", r, " = min(t0 + 4 * bi + ", r, ", ",
                    seq_len - 1, ");\n", "      int tc", r,
                    " = min(t0 + 4 * bj + ", r, ", ", seq_len - 1, ");\n");
  }
  absl::StrAppend(&c, "      for (int s = 0; s < ", k_slices, "; ++s) {\n");
  for (int r = 0; r < 4; ++r) {
    absl::StrAppend(
        &c, "        float4 kr", r,
        " = ucl::Convert<float4>(args.k_t.Read(tr", r, ", h_k, s));\n",
        "        float4 qr", r, " = ucl::Convert<float4>(args.q_t.Read(tr", r,
        ", h_k, s));\n", "        float4 kc", r,
        " = ucl::Convert<float4>(args.k_t.Read(tc", r, ", h_k, s));\n");
  }
  for (int r = 0; r < 4; ++r) {
    absl::StrAppend(&c, "        a", r, " += ucl::Init<float4>(dot(kr", r,
                    ", kc0), dot(kr", r, ", kc1), dot(kr", r, ", kc2), dot(kr",
                    r, ", kc3));\n", "        c", r,
                    " += ucl::Init<float4>(dot(qr", r, ", kc0), dot(qr", r,
                    ", kc1), dot(qr", r, ", kc2), dot(qr", r, ", kc3));\n");
  }
  absl::StrAppend(&c, "      }\n    }\n");
  for (int r = 0; r < 4; ++r) {
    absl::StrAppend(&c, "    float gr", r, " = gam_sh[4 * bi + ", r, "];\n",
                    "    float br", r, " = beta_sh[4 * bi + ", r, "];\n",
                    "    float gc", r, " = gam_sh[4 * bj + ", r, "];\n");
  }
  for (int r = 0; r < 4; ++r) {
    for (int cc = 0; cc < 4; ++cc) {
      const std::string diff = absl::StrCat("4 * (bi - bj) + ", r - cc);
      const std::string idx =
          absl::StrCat("(4 * bi + ", r, ") * ", chunk, " + 4 * bj + ", cc);
      absl::StrAppend(&c, "    {\n      float d = exp(min(gr", r, " - gc", cc,
                      ", 0.0f));\n", "      l_sh[", idx, "] = (", diff,
                      " > 0) ? br", r, " * a", r, ".", kComp[cc],
                      " * d : 0.0f;\n", "      qk_sh[", idx, "] = (", diff,
                      " >= 0) ? c", r, ".", kComp[cc], " * d : 0.0f;\n",
                      "    }\n");
    }
  }
  absl::StrAppend(&c, "  }\n  ucl::SyncThreads<WorkGroup, Local>();\n");

  // Column `tid` of T = (I + L)^-1 by forward substitution and of M = QKm T,
  // unrolled so that the columns stay in registers.
  absl::StrAppend(&c, "  if (tid < ", chunk, ") {\n");
  for (int i = 0; i < chunk; ++i) {
    absl::StrAppend(&c, "    float x", i, " = (tid == ", i,
                    ") ? 1.0f : 0.0f;\n");
  }
  for (int i = 1; i < chunk; ++i) {
    absl::StrAppend(&c, "    {\n      float acc =");
    for (int m = 0; m < i; ++m) {
      absl::StrAppend(&c, m == 0 ? " " : "\n          + ", "l_sh[",
                      i * chunk + m, "] * x", m);
    }
    absl::StrAppend(&c, ";\n      x", i, " = (", i, " > tid) ? -acc : x", i,
                    ";\n    }\n");
  }
  for (int i = 0; i < chunk; ++i) {
    absl::StrAppend(&c, "    float y", i, " =");
    for (int m = 0; m <= i; ++m) {
      absl::StrAppend(&c, m == 0 ? " " : "\n        + ", "qk_sh[",
                      i * chunk + m, "] * x", m);
    }
    absl::StrAppend(&c, ";\n");
  }
  for (int p = 0; p < chunk / 2; ++p) {
    absl::StrAppend(
        &c,
        "    { args.chunk_mats::type lrt_wv = "
        "ucl::Convert<args.chunk_mats::type>(ucl::Init<float4>(x",
        2 * p, ", x", 2 * p + 1, ", y", 2 * p, ", y", 2 * p + 1,
        ")); args.chunk_mats.Write(lrt_wv, ", p, ", mrow0 + tid, 0); }\n");
  }
  absl::StrAppend(&c, "    float gi = gam_sh[tid];\n", "    float gl = gam_sh[",
                  chunk - 1, "];\n",
                  "    args.chunk_gates.Write(ucl::Convert<args.chunk_gates::"
                  "type>(ucl::Init<float4>(exp(gi), beta_sh[tid], exp(gl - "
                  "gi), exp(gl))), t0 + tid, h, 0);\n",
                  "  }\n}\n");
  return c;
}

// `gdn_chunk_scan`: one SIMD group per (value tile of `value_slices` slices,
// value head). Lane (j, r) handles value slice j of the tile; of the chunk it
// owns rows r * rows_per_lane + q, and of the state the key slices
// r + u * row_lanes, which it updates in local memory, where all lanes read
// the state tile for K S and Q S. R and V' are exchanged in local memory too.
std::string GenerateGdnChunkScanCode(const ::ml_drift::GpuInfo& gpu_info,
                                     const GdnChunkConfig& config, int k_slices,
                                     int v_slices, int seq_len, int num_chunks,
                                     int gqa_ratio, int v_offset_slices) {
  const int chunk = config.chunk;
  const int vs = config.value_slices;
  const int rl = kGdnChunkLanes / vs;
  const int rpl = chunk / rl;
  const int ksl = k_slices / rl;
  const bool prefetch = config.prefetch;
  const char* const kComp[4] = {"x", "y", "z", "w"};
  const std::string sync =
      absl::StrCat("    ucl::SyncThreads<",
                   config.simd_barriers ? "SubGroup" : "WorkGroup",
                   ", Local>();\n");

  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(", kGdnChunkLanes,
                    ", 1, 1)))\n");
  }
  absl::StrAppend(&c, R"(MAIN_FUNCTION($0) {
  int lane = ucl::GetLocalId<0>();
  int j = lane / )",
                  rl, R"(;
  int r = lane % )",
                  rl, R"(;
  int vt = ucl::GetGroupId<0>();
  int h = ucl::GetGroupId<1>();
  int b = ucl::GetGroupId<2>();
  int h_k = h / )",
                  gqa_ratio, R"(;
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.chunk_mats.SetBatchRef(b);
  args.chunk_gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.output.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);
  int v_slice = vt * )",
                  vs, R"( + j;
  int v_qkv_slice = )",
                  v_offset_slices, " + h * ", v_slices, R"( + v_slice;
  __local float4 s_sh[)",
                  k_slices * 4 * vs, R"(];
  __local float4 r_sh[)",
                  chunk * vs, R"(];
  __local float4 vd_sh[)",
                  chunk * vs, "];\n");
  if (rpl == 1) {
    absl::StrAppend(&c, "  int pair = r / 2;\n  int sel = r % 2;\n");
  }

  // Row 4 * k_slice + cc of the state tile owned by the lane.
  const auto state_row = [&](int u, int cc) {
    return absl::StrCat("4 * (r + ", u * rl, ") + ", cc);
  };
  const auto state_sh = [&](int u, int cc) {
    return absl::StrCat("s_sh[(", state_row(u, cc), ") * ", vs, " + j]");
  };
  for (int u = 0; u < ksl; ++u) {
    for (int cc = 0; cc < 4; ++cc) {
      absl::StrAppend(&c, "  ", state_sh(u, cc),
                      " = ucl::Convert<float4>(args.recurrent_state_in.Read(",
                      state_row(u, cc), ", h, v_slice));\n");
    }
  }
  absl::StrAppend(&c, sync, "  for (int n = 0; n < ", num_chunks, "; ++n) {\n",
                  "    int t0 = n * ", chunk, ";\n", "    int mrow0 = (h * ",
                  num_chunks, " + n) * ", chunk, ";\n");

  // P = K S and QS = Q S for the lane's rows.
  for (int q = 0; q < rpl; ++q) {
    absl::StrAppend(&c, "    int i", q, " = r * ", rpl, " + ", q, ";\n",
                    "    int tq", q, " = min(t0 + i", q, ", ", seq_len - 1,
                    ");\n", "    float4 p", q, " = ucl::Init<float4>(0.0f);\n",
                    "    float4 qs", q, " = ucl::Init<float4>(0.0f);\n");
  }
  const auto kq_read = [&](absl::string_view tensor, int q,
                           absl::string_view ks) {
    return absl::StrCat("ucl::Convert<float4>(args.", tensor, ".Read(tq", q,
                        ", h_k, ", ks, "))");
  };
  if (prefetch) {
    for (int q = 0; q < rpl; ++q) {
      absl::StrAppend(&c, "    float4 kn", q, " = ", kq_read("k_t", q, "0"),
                      ";\n", "    float4 qn", q, " = ", kq_read("q_t", q, "0"),
                      ";\n");
    }
  }
  absl::StrAppend(&c, "    for (int ks = 0; ks < ", k_slices, "; ++ks) {\n");
  if (prefetch) {
    absl::StrAppend(&c, "      int ks_next = min(ks + 1, ", k_slices - 1,
                    ");\n");
  }
  for (int q = 0; q < rpl; ++q) {
    if (prefetch) {
      absl::StrAppend(&c, "      float4 kv", q, " = kn", q, ";\n",
                      "      float4 qv", q, " = qn", q, ";\n", "      kn", q,
                      " = ", kq_read("k_t", q, "ks_next"), ";\n", "      qn",
                      q, " = ", kq_read("q_t", q, "ks_next"), ";\n");
    } else {
      absl::StrAppend(&c, "      float4 kv", q, " = ", kq_read("k_t", q, "ks"),
                      ";\n", "      float4 qv", q, " = ",
                      kq_read("q_t", q, "ks"), ";\n");
    }
  }
  for (int cc = 0; cc < 4; ++cc) {
    absl::StrAppend(&c, "      float4 s", cc, " = s_sh[(ks * 4 + ", cc, ") * ",
                    vs, " + j];\n");
  }
  for (int q = 0; q < rpl; ++q) {
    absl::StrAppend(&c, "      p", q, " += kv", q, ".x * s0 + kv", q,
                    ".y * s1 + kv", q, ".z * s2 + kv", q, ".w * s3;\n",
                    "      qs", q, " += qv", q, ".x * s0 + qv", q,
                    ".y * s1 + qv", q, ".z * s2 + qv", q, ".w * s3;\n");
  }
  absl::StrAppend(&c, "    }\n");

  // R = beta * (V - exp(gamma) * P).
  for (int q = 0; q < rpl; ++q) {
    absl::StrAppend(
        &c, "    float4 g", q,
        " = ucl::Convert<float4>(args.chunk_gates.Read(t0 + i", q,
        ", h, 0));\n", "    float4 v", q,
        " = ucl::Convert<float4>(args.qkv.Read(tq", q, ", b, v_qkv_slice));\n",
        "    r_sh[i", q, " * ", vs, " + j] = g", q, ".y * (v", q, " - g", q,
        ".x * p", q, ");\n");
  }
  absl::StrAppend(&c, sync);

  // V' = T R and O = exp(gamma) * QS + M R in one pass over the rows m of R.
  const int pairs = std::max(rpl / 2, 1);
  const auto tm_read = [&](int pr, absl::string_view m) {
    const std::string x =
        rpl == 1 ? "pair" : absl::StrCat("r * ", rpl / 2, " + ", pr);
    return absl::StrCat("ucl::Convert<float4>(args.chunk_mats.Read(", x,
                        ", mrow0 + ", m, ", 0))");
  };
  for (int q = 0; q < rpl; ++q) {
    absl::StrAppend(&c, "    float4 x", q, " = ucl::Init<float4>(0.0f);\n",
                    "    float4 o", q, " = g", q, ".x * qs", q, ";\n");
  }
  if (prefetch) {
    for (int pr = 0; pr < pairs; ++pr) {
      absl::StrAppend(&c, "    float4 tn", pr, " = ", tm_read(pr, "0"), ";\n");
    }
  }
  absl::StrAppend(&c, "    for (int m = 0; m < ", chunk, "; ++m) {\n");
  for (int pr = 0; pr < pairs; ++pr) {
    if (prefetch) {
      absl::StrAppend(&c, "      float4 tm", pr, " = tn", pr, ";\n", "      tn",
                      pr, " = ", tm_read(pr, absl::StrCat("min(m + 1, ",
                                                          chunk - 1, ")")),
                      ";\n");
    } else {
      absl::StrAppend(&c, "      float4 tm", pr, " = ", tm_read(pr, "m"),
                      ";\n");
    }
  }
  absl::StrAppend(&c, "      float4 rm = r_sh[m * ", vs, " + j];\n");
  if (rpl == 1) {
    absl::StrAppend(&c, "      x0 += (sel != 0 ? tm0.y : tm0.x) * rm;\n",
                    "      o0 += (sel != 0 ? tm0.w : tm0.z) * rm;\n");
  } else {
    for (int pr = 0; pr < pairs; ++pr) {
      absl::StrAppend(&c, "      x", 2 * pr, " += tm", pr, ".x * rm;\n",
                      "      x", 2 * pr + 1, " += tm", pr, ".y * rm;\n",
                      "      o", 2 * pr, " += tm", pr, ".z * rm;\n", "      o",
                      2 * pr + 1, " += tm", pr, ".w * rm;\n");
    }
  }
  absl::StrAppend(&c, "    }\n");
  for (int q = 0; q < rpl; ++q) {
    absl::StrAppend(&c, "    if (t0 + i", q, " < ", seq_len, ") {\n",
                    "      { args.output::type lrt_wv = "
                    "ucl::Convert<args.output::type>(o",
                    q, "); args.output.Write(lrt_wv, t0 + i", q,
                    ", h, v_slice); }\n", "    }\n", "    vd_sh[i", q, " * ",
                    vs, " + j] = g", q, ".z * x", q, ";\n");
  }
  absl::StrAppend(&c, sync);

  // S = exp(gamma_C) S + K^T (exp(gamma_C - gamma) * V'), in groups of at
  // most two key slices per lane. The state tile is not read again before the
  // barrier at the end of the chunk.
  absl::StrAppend(&c, "    float dc = g0.w;\n");
  const auto k_read = [&](int u, absl::string_view i) {
    return absl::StrCat("ucl::Convert<float4>(args.k_t.Read(min(t0 + ", i, ", ",
                        seq_len - 1, "), h_k, r + ", u * rl, "))");
  };
  for (int u0 = 0; u0 < ksl; u0 += 2) {
    const int u1 = std::min(ksl, u0 + 2);
    absl::StrAppend(&c, "    {\n");
    for (int u = u0; u < u1; ++u) {
      for (int cc = 0; cc < 4; ++cc) {
        absl::StrAppend(&c, "      float4 st", u, "_", cc, " = ",
                        state_sh(u, cc), " * dc;\n");
      }
      if (prefetch) {
        absl::StrAppend(&c, "      float4 kp", u, " = ", k_read(u, "0"),
                        ";\n");
      }
    }
    absl::StrAppend(&c, "      for (int i = 0; i < ", chunk, "; ++i) {\n");
    for (int u = u0; u < u1; ++u) {
      if (prefetch) {
        absl::StrAppend(&c, "        float4 k", u, " = kp", u, ";\n",
                        "        kp", u, " = ",
                        k_read(u, absl::StrCat("min(i + 1, ", chunk - 1, ")")),
                        ";\n");
      } else {
        absl::StrAppend(&c, "        float4 k", u, " = ", k_read(u, "i"),
                        ";\n");
      }
    }
    absl::StrAppend(&c, "        float4 vdi = vd_sh[i * ", vs, " + j];\n");
    for (int u = u0; u < u1; ++u) {
      for (int cc = 0; cc < 4; ++cc) {
        absl::StrAppend(&c, "        st", u, "_", cc, " += k", u, ".",
                        kComp[cc], " * vdi;\n");
      }
    }
    absl::StrAppend(&c, "      }\n");
    for (int u = u0; u < u1; ++u) {
      for (int cc = 0; cc < 4; ++cc) {
        absl::StrAppend(&c, "      ", state_sh(u, cc), " = st", u, "_", cc,
                        ";\n");
      }
    }
    absl::StrAppend(&c, "    }\n");
  }
  absl::StrAppend(&c, sync, "  }\n");
  for (int u = 0; u < ksl; ++u) {
    for (int cc = 0; cc < 4; ++cc) {
      absl::StrAppend(&c,
                      "  args.recurrent_state_out.Write(ucl::Convert<args."
                      "recurrent_state_out::type>(",
                      state_sh(u, cc), "), ", state_row(u, cc),
                      ", h, v_slice);\n");
    }
  }
  absl::StrAppend(&c, "}\n");
  return c;
}

// Apple Metal `simdgroup_matrix` (`ucl::wave_matrix`) chunked GDN scan:
// 4 SIMD groups (128 threads) per (16-channel value tile, value head) inside
// 16 KiB aliased threadgroup memory (2 WGs/core = 8 SIMD groups/core), keeping
// the recurrent state `S[k_dim, 16]` and all accumulators in exact FP32 while
// running all 5 chunk matrix multiplies (`P = K S`, `QS = Q S`, `V' = T R`,
// `O = exp(gamma)*QS + M R`, `S = d*S + K^T V'_d`) on hardware 8x8 simdgroup
// matrix units with lower-triangular skipping on `T R` / `M R`, 8 KiB Step-1
// aliasing (K_STEP=32, 4 iterations instead of 8), and fused in-loop `dc`
// state scaling. For FP16 activation graphs (`fp16_inputs = true`), uses
// `simdgroup_matrix<half, 8, 8>` inputs -> `simdgroup_matrix<float, 8, 8>`
// accumulators (2x Apple Silicon matrix throughput).
bool UseGdnChunkScanWaveMatrix(const ::ml_drift::GpuInfo& gpu_info,
                               const GdnChunkConfig& config, int k_slices,
                               int v_slices) {
  if (!gpu_info.IsApiMetal() || !gpu_info.IsApple() ||
      gpu_info.metal_info.is_simulator ||
      gpu_info.apple_info.gpu_family < ::ml_drift::AppleInfo::Family::kApple7 ||
      !gpu_info.metal_info.IsSIMDMatMulSupported() ||
      (!gpu_info.supported_wave_sizes.empty() &&
       !gpu_info.IsWaveSizeEqualTo32()) ||
      !::ml_drift::IsValidWorkgroup(gpu_info, ::ml_drift::int3(128, 1, 1))) {
    return false;
  }
  if (const char* cfg_env = std::getenv("LRT_GDN_CHUNK_CFG");
      cfg_env != nullptr && cfg_env[0] != '\0') {
    return false;
  }
  if (const char* no_wm_env = std::getenv("LRT_GDN_CHUNK_NO_WM");
      no_wm_env != nullptr && absl::string_view(no_wm_env) == "1") {
    return false;
  }
  return config.chunk == 32 && k_slices >= 8 && k_slices % 8 == 0 &&
         k_slices <= 32 && v_slices >= 4 && v_slices % 4 == 0;
}

std::string GenerateGdnChunkScanWaveMatrixCode(int k_slices, int v_slices,
                                               int seq_len, int num_chunks,
                                               int gqa_ratio,
                                               int v_offset_slices,
                                               bool fp16_inputs) {
  const int k_dim = k_slices * 4;
  const std::string mat_t = fp16_inputs ? "half" : "float";
  const std::string vec_t = fp16_inputs ? "half4" : "float4";
  std::string c;
  absl::StrAppend(&c, R"(#pragma OPENCL EXTENSION ucl_wave_matrix: enable
MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int vt = ucl::GetGroupId<0>();
  int h = ucl::GetGroupId<1>();
  int b = ucl::GetGroupId<2>();
  int h_k = h / )",
                  gqa_ratio, R"(;
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.chunk_mats.SetBatchRef(b);
  args.chunk_gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.output.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);
  int v_slice_base = vt * 4;
  int v_qkv_base = )",
                  v_offset_slices, " + h * ", v_slices, R"( + v_slice_base;
  int lt = tid >> 2;
  int vs_j = tid & 3;
  int lt_k0 = tid >> 3;
  int lk_k0 = tid & 7;
  // 16 KiB total threadgroup memory for `k_dim = 128` (2 WGs/core):
  //   s_sh4 : k_dim * 16 floats (8 KiB, exact FP32 recurrent state)
  //   work4 : 2048 floats       (8 KiB, aliased across phases)
  __local float4 s_sh4[)",
                  k_dim * 4, R"(];
  __local float4 work4[512];
  __local float* s_sh = (__local float*)s_sh4;
  __local float* r_sh = (__local float*)work4;
  __local float* qs_sh = (__local float*)(work4 + 128);
  __local float4* r_sh4 = work4;
  __local float4* qs_sh4 = work4 + 128;
)");
  if (fp16_inputs) {
    absl::StrAppend(&c, R"(  __local half* work_h = (__local half*)work4;
  __local half4* work_h4 = (__local half4*)work4;
  // Step 1 (`work_h` 0..2559 = 5 KiB): K[32,32] + Q[32,32] + S_sub[32,16].
  __local half* k_loc = work_h;
  __local half* q_loc = work_h + 1024;
  __local half* s_loc = work_h + 2048;
  __local half4* k_loc4 = work_h4;
  __local half4* q_loc4 = work_h4 + 256;
  __local half4* s_loc4 = work_h4 + 512;
  // Step 2/3 (`work` 4..7 KiB): T/M[32,32] + R_half[32,16] disjoint from r_sh/qs_sh.
  __local half* tm_loc = work_h + 2048;
  __local half* r_loc = work_h + 3072;
  __local half4* r_loc4 = work_h4 + 768;
  // Step 4: K[32,32] at `work_h + 0` (2 KiB), Vd_half[32,16] at `work_h + 3072`.
  __local half* vd_loc = work_h + 3072;
  __local half4* vd_loc4 = work_h4 + 768;
)");
  } else {
    absl::StrAppend(
        &c,
        R"(  // Step 1 (`work4` 0..511 = 8 KiB): K[32,32] + Q[32,32] in FP32.
  __local float* k_loc = (__local float*)work4;
  __local float* q_loc = (__local float*)(work4 + 256);
  __local float4* k_loc4 = work4;
  __local float4* q_loc4 = work4 + 256;
  // Step 2/3/4: `buf_a` [32,32] at `work4 + 256` (4 KiB), disjoint from r_sh/qs_sh.
  __local float* tm_loc = (__local float*)(work4 + 256);
  __local float4* k_upd4 = work4 + 256;
)");
  }
  absl::StrAppend(&c, R"(
  // Load initial recurrent state S[k_dim, 16].
  for (int idx = tid; idx < )",
                  k_dim * 4, R"(; idx += 128) {
    s_sh4[idx] = ucl::Convert<float4>(
        args.recurrent_state_in.Read(idx >> 2, h, v_slice_base + (idx & 3)));
  }
  ucl::SyncThreads<WorkGroup, Local>();

  for (int n = 0; n < )",
                  num_chunks, R"(; ++n) {
    int t0 = n * 32;
    int mrow0 = (h * )",
                  num_chunks, R"( + n) * 32;
    int tq = min(t0 + lt, )",
                  seq_len - 1, R"();
    int tq_k0 = min(t0 + lt_k0, )",
                  seq_len - 1, R"();
    int tq_k1 = min(t0 + lt_k0 + 16, )",
                  seq_len - 1, R"();

    // 1. P = K @ S and QS = Q @ S (4 K-blocks of 32 -> half the barriers!).
    ucl::wave_matrix<accum, float, 8, 8> p0 =
        ucl::wave_matrix<accum, float, 8, 8>(0.0f);
    ucl::wave_matrix<accum, float, 8, 8> p1 =
        ucl::wave_matrix<accum, float, 8, 8>(0.0f);
    ucl::wave_matrix<accum, float, 8, 8> qs0 =
        ucl::wave_matrix<accum, float, 8, 8>(0.0f);
    ucl::wave_matrix<accum, float, 8, 8> qs1 =
        ucl::wave_matrix<accum, float, 8, 8>(0.0f);
    for (int k_outer = 0; k_outer < )",
                  k_slices, R"(; k_outer += 8) {
      k_loc4[tid] = ucl::Convert<)",
                  vec_t, R"(>(args.k_t.Read(tq_k0, h_k, k_outer + lk_k0));
      k_loc4[128 + tid] = ucl::Convert<)",
                  vec_t, R"(>(args.k_t.Read(tq_k1, h_k, k_outer + lk_k0));
      q_loc4[tid] = ucl::Convert<)",
                  vec_t, R"(>(args.q_t.Read(tq_k0, h_k, k_outer + lk_k0));
      q_loc4[128 + tid] = ucl::Convert<)",
                  vec_t, R"(>(args.q_t.Read(tq_k1, h_k, k_outer + lk_k0));
)");
  if (fp16_inputs) {
    absl::StrAppend(&c,
                    "      s_loc4[tid] = half4(s_sh4[k_outer * 16 + tid]);\n");
  }
  absl::StrAppend(&c, R"(      ucl::SyncThreads<WorkGroup, Local>();
      for (int kk = 0; kk < 32; kk += 8) {
)");
  if (fp16_inputs) {
    absl::StrAppend(&c, R"(        int s_off = kk * 16;
        ucl::wave_matrix<right, half, 8, 8> b0;
        ucl::wave_matrix<right, half, 8, 8> b1;
        ucl::WaveMatrixLoad(b0, s_loc, s_off, 16, true);
        ucl::WaveMatrixLoad(b1, s_loc, s_off + 8, 16, true);
)");
  } else {
    absl::StrAppend(&c, R"(        int s_off = (k_outer * 4 + kk) * 16;
        ucl::wave_matrix<right, float, 8, 8> b0;
        ucl::wave_matrix<right, float, 8, 8> b1;
        ucl::WaveMatrixLoad(b0, s_sh, s_off, 16, true);
        ucl::WaveMatrixLoad(b1, s_sh, s_off + 8, 16, true);
)");
  }
  absl::StrAppend(&c, "        ucl::wave_matrix<left, ", mat_t,
                  R"(, 8, 8> ak;
        ucl::WaveMatrixLoad(ak, k_loc, sg * 256 + kk, 32, true);
        ucl::WaveMatrixMAC(p0, ak, b0);
        ucl::WaveMatrixMAC(p1, ak, b1);
        ucl::wave_matrix<left, )",
                  mat_t, R"(, 8, 8> aq;
        ucl::WaveMatrixLoad(aq, q_loc, sg * 256 + kk, 32, true);
        ucl::WaveMatrixMAC(qs0, aq, b0);
        ucl::WaveMatrixMAC(qs1, aq, b1);
      }
      ucl::SyncThreads<WorkGroup, Local>();
    }
    ucl::WaveMatrixStore(p0, r_sh, sg * 128, 16);
    ucl::WaveMatrixStore(p1, r_sh, sg * 128 + 8, 16);
    ucl::WaveMatrixStore(qs0, qs_sh, sg * 128, 16);
    ucl::WaveMatrixStore(qs1, qs_sh, sg * 128 + 8, 16);
    ucl::SyncThreads<WorkGroup, Local>();

    // 2. R = beta * (V - exp(gamma) * P), QS = exp(gamma) * QS, and cache
    //    `chunk_mats` (T and M) once in registers for both triangular matmuls.
    float4 gv = ucl::Convert<float4>(args.chunk_gates.Read(t0 + lt, h, 0));
    float4 vv = ucl::Convert<float4>(args.qkv.Read(tq, b, v_qkv_base + vs_j));
    float4 rv = gv.y * (vv - gv.x * r_sh4[tid]);
)");
  if (fp16_inputs) {
    absl::StrAppend(&c, "    r_loc4[tid] = half4(rv);\n");
  } else {
    absl::StrAppend(&c, "    r_sh4[tid] = rv;\n");
  }
  absl::StrAppend(&c, R"(    qs_sh4[tid] = gv.x * qs_sh4[tid];

    float4 tm0 = ucl::Convert<float4>(
        args.chunk_mats.Read(tid & 15, mrow0 + (tid >> 4), 0));
    float4 tm1 = ucl::Convert<float4>(
        args.chunk_mats.Read(tid & 15, mrow0 + ((128 + tid) >> 4), 0));
    float4 tm2 = ucl::Convert<float4>(
        args.chunk_mats.Read(tid & 15, mrow0 + ((256 + tid) >> 4), 0));
    float4 tm3 = ucl::Convert<float4>(
        args.chunk_mats.Read(tid & 15, mrow0 + ((384 + tid) >> 4), 0));
    int tp = tid & 15;
    int tm_col0 = tid >> 4;
    tm_loc[(2 * tp) * 32 + tm_col0] = )",
                  mat_t, R"((tm0.x);
    tm_loc[(2 * tp + 1) * 32 + tm_col0] = )",
                  mat_t, R"((tm0.y);
    tm_loc[(2 * tp) * 32 + (tm_col0 + 8)] = )",
                  mat_t, R"((tm1.x);
    tm_loc[(2 * tp + 1) * 32 + (tm_col0 + 8)] = )",
                  mat_t, R"((tm1.y);
    tm_loc[(2 * tp) * 32 + (tm_col0 + 16)] = )",
                  mat_t, R"((tm2.x);
    tm_loc[(2 * tp + 1) * 32 + (tm_col0 + 16)] = )",
                  mat_t, R"((tm2.y);
    tm_loc[(2 * tp) * 32 + (tm_col0 + 24)] = )",
                  mat_t, R"((tm3.x);
    tm_loc[(2 * tp + 1) * 32 + (tm_col0 + 24)] = )",
                  mat_t, R"((tm3.y);
    ucl::SyncThreads<WorkGroup, Local>();

    // 3a. V' = T @ R (lower-triangular: only m_blk <= sg is non-zero).
    ucl::wave_matrix<accum, float, 8, 8> v0 =
        ucl::wave_matrix<accum, float, 8, 8>(0.0f);
    ucl::wave_matrix<accum, float, 8, 8> v1 =
        ucl::wave_matrix<accum, float, 8, 8>(0.0f);
    for (int mb = 0; mb <= sg; ++mb) {
      int m0 = mb * 8;
      ucl::wave_matrix<left, )",
                  mat_t, R"(, 8, 8> at;
      ucl::WaveMatrixLoad(at, tm_loc, sg * 256 + m0, 32, true);
      ucl::wave_matrix<right, )",
                  mat_t, R"(, 8, 8> br0;
      ucl::wave_matrix<right, )",
                  mat_t, R"(, 8, 8> br1;
      ucl::WaveMatrixLoad(br0, )",
                  fp16_inputs ? "r_loc" : "r_sh", R"(, m0 * 16, 16, true);
      ucl::WaveMatrixLoad(br1, )",
                  fp16_inputs ? "r_loc" : "r_sh", R"(, m0 * 16 + 8, 16, true);
      ucl::WaveMatrixMAC(v0, at, br0);
      ucl::WaveMatrixMAC(v1, at, br1);
    }
    ucl::SyncThreads<WorkGroup, Local>();

    // 3b. O = exp(gamma) * QS + M @ R (reuse register-cached tm0..tm3).
    tm_loc[(2 * tp) * 32 + tm_col0] = )",
                  mat_t, R"((tm0.z);
    tm_loc[(2 * tp + 1) * 32 + tm_col0] = )",
                  mat_t, R"((tm0.w);
    tm_loc[(2 * tp) * 32 + (tm_col0 + 8)] = )",
                  mat_t, R"((tm1.z);
    tm_loc[(2 * tp + 1) * 32 + (tm_col0 + 8)] = )",
                  mat_t, R"((tm1.w);
    tm_loc[(2 * tp) * 32 + (tm_col0 + 16)] = )",
                  mat_t, R"((tm2.z);
    tm_loc[(2 * tp + 1) * 32 + (tm_col0 + 16)] = )",
                  mat_t, R"((tm2.w);
    tm_loc[(2 * tp) * 32 + (tm_col0 + 24)] = )",
                  mat_t, R"((tm3.z);
    tm_loc[(2 * tp + 1) * 32 + (tm_col0 + 24)] = )",
                  mat_t, R"((tm3.w);
    ucl::SyncThreads<WorkGroup, Local>();

    ucl::wave_matrix<accum, float, 8, 8> o0;
    ucl::wave_matrix<accum, float, 8, 8> o1;
    ucl::WaveMatrixLoad(o0, qs_sh, sg * 128, 16, true);
    ucl::WaveMatrixLoad(o1, qs_sh, sg * 128 + 8, 16, true);
    for (int mb = 0; mb <= sg; ++mb) {
      int m0 = mb * 8;
      ucl::wave_matrix<left, )",
                  mat_t, R"(, 8, 8> am;
      ucl::WaveMatrixLoad(am, tm_loc, sg * 256 + m0, 32, true);
      ucl::wave_matrix<right, )",
                  mat_t, R"(, 8, 8> br0;
      ucl::wave_matrix<right, )",
                  mat_t, R"(, 8, 8> br1;
      ucl::WaveMatrixLoad(br0, )",
                  fp16_inputs ? "r_loc" : "r_sh", R"(, m0 * 16, 16, true);
      ucl::WaveMatrixLoad(br1, )",
                  fp16_inputs ? "r_loc" : "r_sh", R"(, m0 * 16 + 8, 16, true);
      ucl::WaveMatrixMAC(o0, am, br0);
      ucl::WaveMatrixMAC(o1, am, br1);
    }
    ucl::SyncThreads<WorkGroup, Local>();
    ucl::WaveMatrixStore(o0, qs_sh, sg * 128, 16);
    ucl::WaveMatrixStore(o1, qs_sh, sg * 128 + 8, 16);
    ucl::WaveMatrixStore(v0, r_sh, sg * 128, 16);
    ucl::WaveMatrixStore(v1, r_sh, sg * 128 + 8, 16);
    ucl::SyncThreads<WorkGroup, Local>();

    if (t0 + lt < )",
                  seq_len, R"() {
      args.output::type lrt_wv = ucl::Convert<args.output::type>(qs_sh4[tid]);
      args.output.Write(lrt_wv, t0 + lt, h, v_slice_base + vs_j);
    }
)");
  if (fp16_inputs) {
    absl::StrAppend(&c, "    vd_loc4[tid] = half4(gv.z * r_sh4[tid]);\n");
  } else {
    absl::StrAppend(&c, "    r_sh4[tid] = gv.z * r_sh4[tid];\n");
  }
  absl::StrAppend(&c, R"(    float dc = gv.w;
    ucl::SyncThreads<WorkGroup, Local>();

    // 4. S = exp(gamma_C) * S + K^T @ V'_d (dc scaling fused into k_outer!).
    for (int k_outer = 0; k_outer < )",
                  k_slices, R"(; k_outer += 8) {
      s_sh4[k_outer * 16 + tid] *= dc;
      )",
                  fp16_inputs ? "k_loc4" : "k_upd4", R"([tid] = ucl::Convert<)",
                  vec_t, R"(>(args.k_t.Read(tq_k0, h_k, k_outer + lk_k0));
      )",
                  fp16_inputs ? "k_loc4" : "k_upd4",
                  R"([128 + tid] = ucl::Convert<)", vec_t,
                  R"(>(args.k_t.Read(tq_k1, h_k, k_outer + lk_k0));
      ucl::SyncThreads<WorkGroup, Local>();
      int k_base = k_outer * 4 + sg * 8;
      ucl::wave_matrix<accum, float, 8, 8> s0;
      ucl::wave_matrix<accum, float, 8, 8> s1;
      ucl::WaveMatrixLoad(s0, s_sh, k_base * 16, 16, true);
      ucl::WaveMatrixLoad(s1, s_sh, k_base * 16 + 8, 16, true);
      for (int tt = 0; tt < 32; tt += 8) {
        ucl::wave_matrix<left, )",
                  mat_t, R"(, 8, 8> kt;
        ucl::WaveMatrixLoad(kt, )",
                  fp16_inputs ? "k_loc" : "tm_loc",
                  R"(, tt * 32 + sg * 8, 32, false);
        ucl::wave_matrix<right, )",
                  mat_t, R"(, 8, 8> vd0;
        ucl::wave_matrix<right, )",
                  mat_t, R"(, 8, 8> vd1;
        ucl::WaveMatrixLoad(vd0, )",
                  fp16_inputs ? "vd_loc" : "r_sh", R"(, tt * 16, 16, true);
        ucl::WaveMatrixLoad(vd1, )",
                  fp16_inputs ? "vd_loc" : "r_sh", R"(, tt * 16 + 8, 16, true);
        ucl::WaveMatrixMAC(s0, kt, vd0);
        ucl::WaveMatrixMAC(s1, kt, vd1);
      }
      ucl::WaveMatrixStore(s0, s_sh, k_base * 16, 16);
      ucl::WaveMatrixStore(s1, s_sh, k_base * 16 + 8, 16);
      ucl::SyncThreads<WorkGroup, Local>();
    }
  }

  // Write final recurrent state S[k_dim, 16].
  for (int idx = tid; idx < )",
                  k_dim * 4, R"(; idx += 128) {
    args.recurrent_state_out::type lrt_wv =
        ucl::Convert<args.recurrent_state_out::type>(s_sh4[idx]);
    args.recurrent_state_out.Write(lrt_wv, idx >> 2, h,
                                   v_slice_base + (idx & 3));
  }
}
)");
  return c;
}

// Optimized 64-thread `gdn_chunk_prep` for `chunk == 32` across OpenCL,
// Metal, and WebGPU (`9.6 KiB` local memory, zero pointer casts):
// - Packs all 36 lower-triangular 4x4 blocks (`0 <= bj <= bi < 8`) onto
//   threads `0..35` via a 3-op triangle-folding bijection and computes both
//   `K K^T` and `Q K^T` in one barrier-free loop, sharing `K` column loads
//   and halving `exp()` evaluations vs separate passes.
// - Pads `l_sh`/`qk_sh` stride to 33 (eliminating shared-memory bank
//   conflicts) and computes `T = (I + L)^-1` in-place via parallel 4x4 -> 8x8
//   -> 16x16 -> 32x32 block triangular inversion (zero register spills and
//   ~2x faster shader compilation than 32-step unrolled forward substitution).
// - Computes `M = QKm T` across all 64 threads with 16-lane coalesced writes
//   along `p = 0..15` to `chunk_mats`.
bool UseGdnChunkPrepTiled(const ::ml_drift::GpuInfo& gpu_info, int chunk,
                          int k_slices) {
  if (const char* env = std::getenv("LRT_GDN_CHUNK_PREP_OPT");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  return chunk == 32 && k_slices >= 4 &&
         ::ml_drift::IsValidWorkgroup(gpu_info, ::ml_drift::int3(64, 1, 1));
}

std::string GenerateGdnChunkPrepTiledCode(const ::ml_drift::GpuInfo& gpu_info,
                                          int k_slices, int seq_len,
                                          int num_chunks, int gqa_ratio) {
  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(64, 1, 1)))\n");
  }
  absl::StrAppend(&c, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int n = ucl::GetGroupId<0>();
  int h = ucl::GetGroupId<1>();
  int b = ucl::GetGroupId<2>();
  int h_k = h / )",
                  gqa_ratio, R"(;
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.gates.SetBatchRef(b);
  args.chunk_mats.SetBatchRef(b);
  args.chunk_gates.SetBatchRef(b);
  int t0 = n * 32;
  int mrow0 = (h * )",
                  num_chunks, R"( + n) * 32;
  __local float lg_sh[32];
  __local float gam_sh[32];
  __local float beta_sh[32];
  __local float l_sh[1056];
  __local float qk_sh[1056];
  __local float tmp_sh[272];
  if (tid < 32) {
    int t = t0 + tid;
    float lg = 0.0f;
    float bt = 0.0f;
    if (t < )",
                  seq_len, R"() {
      float4 gv = ucl::Convert<float4>(args.gates.Read(t, h, 0));
      lg = log(max(gv.x, 1e-30f));
      bt = gv.y;
    }
    lg_sh[tid] = lg;
    beta_sh[tid] = bt;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (tid < 32) {
    float acc = 0.0f;
    for (int m = 0; m <= tid; ++m) {
      acc += lg_sh[m];
    }
    gam_sh[tid] = acc;
  }
  ucl::SyncThreads<WorkGroup, Local>();

  // Pack all 36 lower-triangular 4x4 blocks onto threads 0..35 and compute
  // both `K K^T` and `Q K^T` in one pass sharing `K` column loads and `exp()`.
  if (tid < 36) {
    int r_raw = tid / 9;
    int c_raw = tid - r_raw * 9;
    int bi = (c_raw <= r_raw) ? r_raw : (7 - r_raw);
    int bj = (c_raw <= r_raw) ? c_raw : (8 - c_raw);
    int rb = bi * 4;
    int cb = bj * 4;
    int tr0 = min(t0 + rb + 0, )",
                  seq_len - 1, R"();
    int tr1 = min(t0 + rb + 1, )",
                  seq_len - 1, R"();
    int tr2 = min(t0 + rb + 2, )",
                  seq_len - 1, R"();
    int tr3 = min(t0 + rb + 3, )",
                  seq_len - 1, R"();
    int tc0 = min(t0 + cb + 0, )",
                  seq_len - 1, R"();
    int tc1 = min(t0 + cb + 1, )",
                  seq_len - 1, R"();
    int tc2 = min(t0 + cb + 2, )",
                  seq_len - 1, R"();
    int tc3 = min(t0 + cb + 3, )",
                  seq_len - 1, R"();
    float4 a0 = ucl::Init<float4>(0.0f);
    float4 a1 = ucl::Init<float4>(0.0f);
    float4 a2 = ucl::Init<float4>(0.0f);
    float4 a3 = ucl::Init<float4>(0.0f);
    float4 c0 = ucl::Init<float4>(0.0f);
    float4 c1 = ucl::Init<float4>(0.0f);
    float4 c2 = ucl::Init<float4>(0.0f);
    float4 c3 = ucl::Init<float4>(0.0f);
    for (int s = 0; s < )",
                  k_slices, R"(; ++s) {
      float4 kr0 = ucl::Convert<float4>(args.k_t.Read(tr0, h_k, s));
      float4 kr1 = ucl::Convert<float4>(args.k_t.Read(tr1, h_k, s));
      float4 kr2 = ucl::Convert<float4>(args.k_t.Read(tr2, h_k, s));
      float4 kr3 = ucl::Convert<float4>(args.k_t.Read(tr3, h_k, s));
      float4 qr0 = ucl::Convert<float4>(args.q_t.Read(tr0, h_k, s));
      float4 qr1 = ucl::Convert<float4>(args.q_t.Read(tr1, h_k, s));
      float4 qr2 = ucl::Convert<float4>(args.q_t.Read(tr2, h_k, s));
      float4 qr3 = ucl::Convert<float4>(args.q_t.Read(tr3, h_k, s));
      float4 kc0 = ucl::Convert<float4>(args.k_t.Read(tc0, h_k, s));
      float4 kc1 = ucl::Convert<float4>(args.k_t.Read(tc1, h_k, s));
      float4 kc2 = ucl::Convert<float4>(args.k_t.Read(tc2, h_k, s));
      float4 kc3 = ucl::Convert<float4>(args.k_t.Read(tc3, h_k, s));
      a0 += ucl::Init<float4>(dot(kr0, kc0), dot(kr0, kc1), dot(kr0, kc2), dot(kr0, kc3));
      a1 += ucl::Init<float4>(dot(kr1, kc0), dot(kr1, kc1), dot(kr1, kc2), dot(kr1, kc3));
      a2 += ucl::Init<float4>(dot(kr2, kc0), dot(kr2, kc1), dot(kr2, kc2), dot(kr2, kc3));
      a3 += ucl::Init<float4>(dot(kr3, kc0), dot(kr3, kc1), dot(kr3, kc2), dot(kr3, kc3));
      c0 += ucl::Init<float4>(dot(qr0, kc0), dot(qr0, kc1), dot(qr0, kc2), dot(qr0, kc3));
      c1 += ucl::Init<float4>(dot(qr1, kc0), dot(qr1, kc1), dot(qr1, kc2), dot(qr1, kc3));
      c2 += ucl::Init<float4>(dot(qr2, kc0), dot(qr2, kc1), dot(qr2, kc2), dot(qr2, kc3));
      c3 += ucl::Init<float4>(dot(qr3, kc0), dot(qr3, kc1), dot(qr3, kc2), dot(qr3, kc3));
    }
    float gr0 = gam_sh[rb + 0]; float br0 = beta_sh[rb + 0];
    float gr1 = gam_sh[rb + 1]; float br1 = beta_sh[rb + 1];
    float gr2 = gam_sh[rb + 2]; float br2 = beta_sh[rb + 2];
    float gr3 = gam_sh[rb + 3]; float br3 = beta_sh[rb + 3];
    float gc0 = gam_sh[cb + 0];
    float gc1 = gam_sh[cb + 1];
    float gc2 = gam_sh[cb + 2];
    float gc3 = gam_sh[cb + 3];
)");
  const char* const kComp[4] = {"x", "y", "z", "w"};
  for (int r = 0; r < 4; ++r) {
    for (int cc = 0; cc < 4; ++cc) {
      absl::StrAppend(&c, "    {\n      int idx = (rb + ", r, ") * 33 + cb + ",
                      cc, ";\n", "      float d = exp(min(gr", r, " - gc", cc,
                      ", 0.0f));\n", "      l_sh[idx] = (rb + ", r, " > cb + ",
                      cc, ") ? br", r, " * a", r, ".", kComp[cc],
                      " * d : 0.0f;\n", "      qk_sh[idx] = (rb + ", r,
                      " >= cb + ", cc, ") ? c", r, ".", kComp[cc],
                      " * d : 0.0f;\n", "    }\n");
    }
  }
  absl::StrAppend(&c, R"(  }
  ucl::SyncThreads<WorkGroup, Local>();

  // In-place parallel block triangular inversion `T = (I + L)^-1` in `l_sh`
  // (stride 33 eliminates bank conflicts).
  // Level 0: invert eight 4x4 unit lower-triangular diagonal blocks.
  if (tid < 8) {
    int base = tid * 4;
    float l10 = l_sh[(base + 1) * 33 + (base + 0)];
    float l20 = l_sh[(base + 2) * 33 + (base + 0)];
    float l21 = l_sh[(base + 2) * 33 + (base + 1)];
    float l30 = l_sh[(base + 3) * 33 + (base + 0)];
    float l31 = l_sh[(base + 3) * 33 + (base + 1)];
    float l32 = l_sh[(base + 3) * 33 + (base + 2)];
    float t10 = -l10;
    float t21 = -l21;
    float t20 = -l20 - l21 * t10;
    float t32 = -l32;
    float t31 = -l31 - l32 * t21;
    float t30 = -l30 - l31 * t10 - l32 * t20;
    l_sh[(base + 0) * 33 + (base + 0)] = 1.0f;
    l_sh[(base + 1) * 33 + (base + 0)] = t10;
    l_sh[(base + 1) * 33 + (base + 1)] = 1.0f;
    l_sh[(base + 2) * 33 + (base + 0)] = t20;
    l_sh[(base + 2) * 33 + (base + 1)] = t21;
    l_sh[(base + 2) * 33 + (base + 2)] = 1.0f;
    l_sh[(base + 3) * 33 + (base + 0)] = t30;
    l_sh[(base + 3) * 33 + (base + 1)] = t31;
    l_sh[(base + 3) * 33 + (base + 2)] = t32;
    l_sh[(base + 3) * 33 + (base + 3)] = 1.0f;
  }
  ucl::SyncThreads<WorkGroup, Local>();

  // Level 1: merge 4x4 -> 8x8 (four 4x4 off-diagonal blocks = 64 entries).
  {
    int m_bi = tid >> 4;
    int m_r = (tid >> 2) & 3;
    int m_c = tid & 3;
    int row_off = m_bi * 8 + 4;
    int col_off = m_bi * 8;
    float u = -l_sh[(row_off + m_r) * 33 + (col_off + m_c)];
    for (int k = 0; k < m_r; ++k) {
      u -= l_sh[(row_off + m_r) * 33 + (row_off + k)] *
           l_sh[(row_off + k) * 33 + (col_off + m_c)];
    }
    tmp_sh[(m_bi * 4 + m_r) * 5 + m_c] = u;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  {
    int m_bi = tid >> 4;
    int m_r = (tid >> 2) & 3;
    int m_c = tid & 3;
    int row_off = m_bi * 8 + 4;
    int col_off = m_bi * 8;
    float v = tmp_sh[(m_bi * 4 + m_r) * 5 + m_c];
    for (int k = m_c + 1; k < 4; ++k) {
      v += tmp_sh[(m_bi * 4 + m_r) * 5 + k] *
           l_sh[(col_off + k) * 33 + (col_off + m_c)];
    }
    l_sh[(row_off + m_r) * 33 + (col_off + m_c)] = v;
  }
  ucl::SyncThreads<WorkGroup, Local>();

  // Level 2: merge 8x8 -> 16x16 (two 8x8 off-diagonal blocks = 128 entries).
  {
    int m_bi = tid >> 5;
    int m_r0 = (tid >> 3) & 3;
    int m_r1 = m_r0 + 4;
    int m_c = tid & 7;
    int row_off = m_bi * 16 + 8;
    int col_off = m_bi * 16;
    float u0 = -l_sh[(row_off + m_r0) * 33 + (col_off + m_c)];
    for (int k = 0; k < m_r0; ++k) {
      u0 -= l_sh[(row_off + m_r0) * 33 + (row_off + k)] *
            l_sh[(row_off + k) * 33 + (col_off + m_c)];
    }
    float u1 = -l_sh[(row_off + m_r1) * 33 + (col_off + m_c)];
    for (int k = 0; k < m_r1; ++k) {
      u1 -= l_sh[(row_off + m_r1) * 33 + (row_off + k)] *
            l_sh[(row_off + k) * 33 + (col_off + m_c)];
    }
    tmp_sh[(m_bi * 8 + m_r0) * 9 + m_c] = u0;
    tmp_sh[(m_bi * 8 + m_r1) * 9 + m_c] = u1;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  {
    int m_bi = tid >> 5;
    int m_r0 = (tid >> 3) & 3;
    int m_r1 = m_r0 + 4;
    int m_c = tid & 7;
    int row_off = m_bi * 16 + 8;
    int col_off = m_bi * 16;
    float v0 = tmp_sh[(m_bi * 8 + m_r0) * 9 + m_c];
    float v1 = tmp_sh[(m_bi * 8 + m_r1) * 9 + m_c];
    for (int k = m_c + 1; k < 8; ++k) {
      float ta = l_sh[(col_off + k) * 33 + (col_off + m_c)];
      v0 += tmp_sh[(m_bi * 8 + m_r0) * 9 + k] * ta;
      v1 += tmp_sh[(m_bi * 8 + m_r1) * 9 + k] * ta;
    }
    l_sh[(row_off + m_r0) * 33 + (col_off + m_c)] = v0;
    l_sh[(row_off + m_r1) * 33 + (col_off + m_c)] = v1;
  }
  ucl::SyncThreads<WorkGroup, Local>();

  // Level 3: merge 16x16 -> 32x32 (one 16x16 off-diagonal block = 256 entries).
  {
    int m_r_base = tid >> 4;
    int m_c = tid & 15;
    for (int row_pass = 0; row_pass < 4; ++row_pass) {
      int m_r = m_r_base + row_pass * 4;
      float u = -l_sh[(16 + m_r) * 33 + m_c];
      for (int k = 0; k < m_r; ++k) {
        u -= l_sh[(16 + m_r) * 33 + (16 + k)] * l_sh[(16 + k) * 33 + m_c];
      }
      tmp_sh[m_r * 17 + m_c] = u;
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();
  {
    int m_r_base = tid >> 4;
    int m_c = tid & 15;
    float v0 = tmp_sh[(m_r_base + 0) * 17 + m_c];
    float v1 = tmp_sh[(m_r_base + 4) * 17 + m_c];
    float v2 = tmp_sh[(m_r_base + 8) * 17 + m_c];
    float v3 = tmp_sh[(m_r_base + 12) * 17 + m_c];
    for (int k = m_c + 1; k < 16; ++k) {
      float ta = l_sh[k * 33 + m_c];
      v0 += tmp_sh[(m_r_base + 0) * 17 + k] * ta;
      v1 += tmp_sh[(m_r_base + 4) * 17 + k] * ta;
      v2 += tmp_sh[(m_r_base + 8) * 17 + k] * ta;
      v3 += tmp_sh[(m_r_base + 12) * 17 + k] * ta;
    }
    l_sh[(16 + m_r_base + 0) * 33 + m_c] = v0;
    l_sh[(16 + m_r_base + 4) * 33 + m_c] = v1;
    l_sh[(16 + m_r_base + 8) * 33 + m_c] = v2;
    l_sh[(16 + m_r_base + 12) * 33 + m_c] = v3;
  }
  ucl::SyncThreads<WorkGroup, Local>();

  // Compute `M = QKm T` across all 64 threads with striped columns (balanced
  // warp work) and 16-lane coalesced writes along `p`.
  int p = tid & 15;
  int m_grp = tid >> 4;
  int i0 = p * 2;
  int i1 = i0 + 1;
  for (int dm = 0; dm < 8; ++dm) {
    int m = dm * 4 + m_grp;
    float x0 = 0.0f;
    float x1 = 0.0f;
    float y0 = 0.0f;
    float y1 = 0.0f;
    if (i1 >= m) {
      if (i0 >= m) {
        x0 = l_sh[i0 * 33 + m];
        for (int k = m; k <= i0; ++k) {
          y0 += qk_sh[i0 * 33 + k] * l_sh[k * 33 + m];
        }
      }
      x1 = l_sh[i1 * 33 + m];
      for (int k = m; k <= i1; ++k) {
        y1 += qk_sh[i1 * 33 + k] * l_sh[k * 33 + m];
      }
    }
    args.chunk_mats::type lrt_wv = ucl::Convert<args.chunk_mats::type>(
        ucl::Init<float4>(x0, x1, y0, y1));
    args.chunk_mats.Write(lrt_wv, p, mrow0 + m, 0);
  }
  if (tid < 32) {
    float gi = gam_sh[tid];
    float gl = gam_sh[31];
    args.chunk_gates.Write(
        ucl::Convert<args.chunk_gates::type>(
            ucl::Init<float4>(exp(gi), beta_sh[tid], exp(gl - gi), exp(gl))),
        t0 + tid, h, 0);
  }
}
)");
  return c;
}

// Selects value slices (`8` = `wg=64`, `20.0 KiB` primary for OpenCL /
// non-Apple Metal; `4` = `wg=32`, `10.0 KiB` fallback for WebGPU's 16 KiB
// workgroup storage limit or when `v_slices % 8 != 0`), or `0` if unsupported.
int SelectGdnChunkScanTiledValueSlices(const ::ml_drift::GpuInfo& gpu_info,
                                       const GdnChunkConfig& config,
                                       int k_slices, int v_slices) {
  if (gpu_info.IsApiMetal() && gpu_info.IsApple() &&
      !gpu_info.metal_info.is_simulator) {
    return 0;
  }
  if (const char* cfg_env = std::getenv("LRT_GDN_CHUNK_CFG");
      cfg_env != nullptr && cfg_env[0] != '\0') {
    return 0;
  }
  if (const char* env = std::getenv("LRT_GDN_CHUNK_TILED");
      env != nullptr && absl::string_view(env) == "0") {
    return 0;
  }
  if (config.chunk != 32 || k_slices < 16 || k_slices % 16 != 0) {
    return 0;
  }
  const int k_dim = k_slices * 4;
  int mem_budget = kGdnLocalMemoryBudget;
  if (gpu_info.IsApiWebGpu()) {
    const int webgpu_max =
        gpu_info.webgpu_info.max_compute_workgroup_storage_size > 0
            ? gpu_info.webgpu_info.max_compute_workgroup_storage_size
            : 16 * 1024;
    mem_budget = std::min(mem_budget, webgpu_max);
  } else if (gpu_info.IsGlsl()) {
    mem_budget = std::min(mem_budget, 16 * 1024);
  }
  for (const int vs : {8, 4}) {
    if (v_slices < vs || v_slices % vs != 0) continue;
    const int wg = 8 * vs;  // 64 for vs=8, 32 for vs=4 (2x2 register tile).
    const int local_bytes = 16 * (k_dim * vs + 32 * vs);
    if (local_bytes <= mem_budget &&
        ::ml_drift::IsValidWorkgroup(gpu_info, ::ml_drift::int3(wg, 1, 1))) {
      return vs;
    }
  }
  return 0;
}

// Optimized 2x2 outer-product `gdn_chunk_scan` for OpenCL, WebGPU, and
// non-Apple Metal GPUs (`chunk == 32`, `vs = 8` / `wg = 64` at `20.0 KiB`
// primary, `vs = 4` / `wg = 32` at `10.0 KiB` WebGPU fallback, 4 barriers per
// chunk):
// - Each thread owns 2 token rows x 2 `float4` value slices (`2x8` floats)
//   in Phases 1-2 and 4 `k`-rows x 2 `float4` value slices in Phase 3,
//   doubling `s_sh` and `r_sh` arithmetic intensity with zero bank conflicts.
// - Software-prefetches next `K`/`Q` slices in Phase 1 and next `K` token in
//   Phase 3 to overlap L1/L2 latency with FP32 FMAs, and skips strictly
//   upper-triangular columns (`m > i1`) in Phase 2.
std::string GenerateGdnChunkScanTiledCode(const ::ml_drift::GpuInfo& gpu_info,
                                          int vs, int k_slices, int v_slices,
                                          int seq_len, int num_chunks,
                                          int gqa_ratio, int v_offset_slices) {
  const int wg = 8 * vs;
  const int k_dim = k_slices * 4;
  const int k_passes = k_slices / 16;  // 2 for d=128, 1 for d=64.
  const int gc_shift = (vs == 8) ? 2 : 1;
  const int gc_mask = (vs == 8) ? 3 : 1;
  constexpr int kInitJp = 4;
  const char* const kComp[4] = {"x", "y", "z", "w"};
  std::string c;
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&c, "__attribute__((reqd_work_group_size(", wg,
                    ", 1, 1)))\n");
  }
  absl::StrAppend(&c, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int vt = ucl::GetGroupId<0>();
  int h = ucl::GetGroupId<1>();
  int b = ucl::GetGroupId<2>();
  int h_k = h / )",
                  gqa_ratio, R"(;
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.chunk_mats.SetBatchRef(b);
  args.chunk_gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.output.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);
  int v_slice_base = vt * )",
                  vs, R"(;
  int v_qkv_base = )",
                  v_offset_slices, " + h * ", v_slices, R"( + v_slice_base;
  __local float4 s_sh[)",
                  k_dim * vs, R"(];
  __local float4 r_sh[)",
                  32 * vs, R"(];

  // Load initial recurrent state `S[k_dim, vs]` with 32-lane coalesced reads.
  {
    int s_j0 = tid >> 5;
    int s_k0 = tid & 31;
    for (int jp = 0; jp < )",
                  kInitJp, R"(; ++jp) {
      int sj = s_j0 + jp * )",
                  (vs == 8 ? 2 : 1), R"(;
      for (int kr = s_k0; kr < )",
                  k_dim, R"(; kr += 32) {
        s_sh[kr * )",
                  vs, R"( + sj] = ucl::Convert<float4>(
            args.recurrent_state_in.Read(kr, h, v_slice_base + sj));
      }
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();

  int gr = tid >> )",
                  gc_shift, R"(;
  int gc = tid & )",
                  gc_mask, R"(;
  int j0 = gc * 2;
  int j1 = j0 + 1;
  int i0 = gr * 2;
  int i1 = i0 + 1;

  for (int n = 0; n < )",
                  num_chunks, R"(; ++n) {
    int t0 = n * 32;
    int mrow0 = (h * )",
                  num_chunks, R"( + n) * 32;
    int tq0 = min(t0 + i0, )",
                  seq_len - 1, R"();
    int tq1 = min(t0 + i1, )",
                  seq_len - 1, R"();

    // Phase 1: `P = K S` and `QS = Q S` (2x2 register tile, prefetched K/Q).
    float4 p0a = ucl::Init<float4>(0.0f); float4 p0b = ucl::Init<float4>(0.0f);
    float4 p1a = ucl::Init<float4>(0.0f); float4 p1b = ucl::Init<float4>(0.0f);
    float4 qs0a = ucl::Init<float4>(0.0f); float4 qs0b = ucl::Init<float4>(0.0f);
    float4 qs1a = ucl::Init<float4>(0.0f); float4 qs1b = ucl::Init<float4>(0.0f);
    float4 kn0 = ucl::Convert<float4>(args.k_t.Read(tq0, h_k, 0));
    float4 kn1 = ucl::Convert<float4>(args.k_t.Read(tq1, h_k, 0));
    float4 qn0 = ucl::Convert<float4>(args.q_t.Read(tq0, h_k, 0));
    float4 qn1 = ucl::Convert<float4>(args.q_t.Read(tq1, h_k, 0));
    for (int ks = 0; ks < )",
                  k_slices, R"(; ++ks) {
      float4 kv0 = kn0; float4 kv1 = kn1;
      float4 qv0 = qn0; float4 qv1 = qn1;
      int ks_next = min(ks + 1, )",
                  k_slices - 1, R"();
      kn0 = ucl::Convert<float4>(args.k_t.Read(tq0, h_k, ks_next));
      kn1 = ucl::Convert<float4>(args.k_t.Read(tq1, h_k, ks_next));
      qn0 = ucl::Convert<float4>(args.q_t.Read(tq0, h_k, ks_next));
      qn1 = ucl::Convert<float4>(args.q_t.Read(tq1, h_k, ks_next));
      int sb = ks * )",
                  4 * vs, R"(;
)");
  for (int cc = 0; cc < 4; ++cc) {
    absl::StrAppend(
        &c, "      {\n", "        float4 sa = s_sh[sb + ", cc * vs, " + j0];\n",
        "        float4 sbv = s_sh[sb + ", cc * vs, " + j1];\n",
        "        p0a += kv0.", kComp[cc], " * sa; p0b += kv0.", kComp[cc],
        " * sbv;\n", "        p1a += kv1.", kComp[cc], " * sa; p1b += kv1.",
        kComp[cc], " * sbv;\n", "        qs0a += qv0.", kComp[cc],
        " * sa; qs0b += qv0.", kComp[cc], " * sbv;\n", "        qs1a += qv1.",
        kComp[cc], " * sa; qs1b += qv1.", kComp[cc], " * sbv;\n", "      }\n");
  }
  absl::StrAppend(&c, R"(    }

    float4 g0 = ucl::Convert<float4>(args.chunk_gates.Read(t0 + i0, h, 0));
    float4 g1 = ucl::Convert<float4>(args.chunk_gates.Read(t0 + i1, h, 0));
    float4 v0a = ucl::Convert<float4>(args.qkv.Read(tq0, b, v_qkv_base + j0));
    float4 v0b = ucl::Convert<float4>(args.qkv.Read(tq0, b, v_qkv_base + j1));
    float4 v1a = ucl::Convert<float4>(args.qkv.Read(tq1, b, v_qkv_base + j0));
    float4 v1b = ucl::Convert<float4>(args.qkv.Read(tq1, b, v_qkv_base + j1));
    r_sh[i0 * )",
                  vs, R"( + j0] = g0.y * (v0a - g0.x * p0a);
    r_sh[i0 * )",
                  vs, R"( + j1] = g0.y * (v0b - g0.x * p0b);
    r_sh[i1 * )",
                  vs, R"( + j0] = g1.y * (v1a - g1.x * p1a);
    r_sh[i1 * )",
                  vs, R"( + j1] = g1.y * (v1b - g1.x * p1b);
    ucl::SyncThreads<WorkGroup, Local>();

    // Phase 2: `V' = T R` and `O = exp(gamma) * QS + M R` (lower-triangular
    // `m <= i1`, zero inner barriers).
    float4 x0a = ucl::Init<float4>(0.0f); float4 x0b = ucl::Init<float4>(0.0f);
    float4 x1a = ucl::Init<float4>(0.0f); float4 x1b = ucl::Init<float4>(0.0f);
    float4 o0a = g0.x * qs0a; float4 o0b = g0.x * qs0b;
    float4 o1a = g1.x * qs1a; float4 o1b = g1.x * qs1b;
    for (int m = 0; m <= i1; ++m) {
      float4 tm = ucl::Convert<float4>(args.chunk_mats.Read(gr, mrow0 + m, 0));
      float4 rma = r_sh[m * )",
                  vs, R"( + j0];
      float4 rmb = r_sh[m * )",
                  vs, R"( + j1];
      x0a += tm.x * rma; x0b += tm.x * rmb;
      x1a += tm.y * rma; x1b += tm.y * rmb;
      o0a += tm.z * rma; o0b += tm.z * rmb;
      o1a += tm.w * rma; o1b += tm.w * rmb;
    }
    if (t0 + i0 < )",
                  seq_len, R"() {
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(o0a); args.output.Write(lrt_wv, t0 + i0, h, v_slice_base + j0); }
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(o0b); args.output.Write(lrt_wv, t0 + i0, h, v_slice_base + j1); }
    }
    if (t0 + i1 < )",
                  seq_len, R"() {
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(o1a); args.output.Write(lrt_wv, t0 + i1, h, v_slice_base + j0); }
      { args.output::type lrt_wv = ucl::Convert<args.output::type>(o1b); args.output.Write(lrt_wv, t0 + i1, h, v_slice_base + j1); }
    }
    ucl::SyncThreads<WorkGroup, Local>();
    r_sh[i0 * )",
                  vs, R"( + j0] = g0.z * x0a; r_sh[i0 * )", vs,
                  R"( + j1] = g0.z * x0b;
    r_sh[i1 * )",
                  vs, R"( + j0] = g1.z * x1a; r_sh[i1 * )", vs,
                  R"( + j1] = g1.z * x1b;
    ucl::SyncThreads<WorkGroup, Local>();

    // Phase 3: `S = exp(gamma_C) * S + K^T V'_d` (prefetched K, 2x2 tile).
    float dc = g0.w;
)");
  for (int u = 0; u < k_passes; ++u) {
    absl::StrAppend(
        &c, "    {\n", "      int ks = gr + ", u * 16, ";\n",
        "      int sb = ks * ", 4 * vs, ";\n", "      float4 s0a = s_sh[sb + ",
        0 * vs, " + j0] * dc;\n", "      float4 s0b = s_sh[sb + ", 0 * vs,
        " + j1] * dc;\n", "      float4 s1a = s_sh[sb + ", 1 * vs,
        " + j0] * dc;\n", "      float4 s1b = s_sh[sb + ", 1 * vs,
        " + j1] * dc;\n", "      float4 s2a = s_sh[sb + ", 2 * vs,
        " + j0] * dc;\n", "      float4 s2b = s_sh[sb + ", 2 * vs,
        " + j1] * dc;\n", "      float4 s3a = s_sh[sb + ", 3 * vs,
        " + j0] * dc;\n", "      float4 s3b = s_sh[sb + ", 3 * vs,
        " + j1] * dc;\n",
        "      float4 kn = ucl::Convert<float4>(args.k_t.Read(min(t0, ",
        seq_len - 1, "), h_k, ks));\n",
        "      for (int i = 0; i < 32; ++i) {\n", "        float4 kv = kn;\n",
        "        kn = ucl::Convert<float4>(args.k_t.Read(\n",
        "            min(t0 + min(i + 1, 31), ", seq_len - 1, "), h_k, ks));\n",
        "        float4 vda = r_sh[i * ", vs, " + j0];\n",
        "        float4 vdb = r_sh[i * ", vs, " + j1];\n",
        "        s0a += kv.x * vda; s0b += kv.x * vdb;\n",
        "        s1a += kv.y * vda; s1b += kv.y * vdb;\n",
        "        s2a += kv.z * vda; s2b += kv.z * vdb;\n",
        "        s3a += kv.w * vda; s3b += kv.w * vdb;\n", "      }\n",
        "      s_sh[sb + ", 0 * vs, " + j0] = s0a;\n", "      s_sh[sb + ",
        0 * vs, " + j1] = s0b;\n", "      s_sh[sb + ", 1 * vs,
        " + j0] = s1a;\n", "      s_sh[sb + ", 1 * vs, " + j1] = s1b;\n",
        "      s_sh[sb + ", 2 * vs, " + j0] = s2a;\n", "      s_sh[sb + ",
        2 * vs, " + j1] = s2b;\n", "      s_sh[sb + ", 3 * vs,
        " + j0] = s3a;\n", "      s_sh[sb + ", 3 * vs, " + j1] = s3b;\n",
        "    }\n");
  }
  absl::StrAppend(&c, R"(    ucl::SyncThreads<WorkGroup, Local>();
  }

  // Write final recurrent state `S[k_dim, vs]` with 32-lane coalesced writes.
  {
    int s_j0 = tid >> 5;
    int s_k0 = tid & 31;
    for (int jp = 0; jp < )",
                  kInitJp, R"(; ++jp) {
      int sj = s_j0 + jp * )",
                  (vs == 8 ? 2 : 1), R"(;
      for (int kr = s_k0; kr < )",
                  k_dim, R"(; kr += 32) {
        args.recurrent_state_out.Write(
            ucl::Convert<args.recurrent_state_out::type>(s_sh[kr * )",
                  vs, R"( + sj]), kr, h, v_slice_base + sj);
      }
    }
  }
}
)");
  return c;
}

// Adds `gdn_chunk_prep` + `gdn_chunk_scan` in place of the sequential
// `gdn_recurrence` kernel (same inputs and outputs).
void AddGdnChunkedRecurrence(MlDriftBuildContext& ctx,
                             const GdnChunkConfig& config,
                             const MlDriftTensorHandle& q_norm,
                             const MlDriftTensorHandle& k_norm,
                             const MlDriftTensorHandle& qkv,
                             const MlDriftTensorHandle& gates,
                             const MlDriftTensorHandle& state_in,
                             const MlDriftTensorHandle& attn_out,
                             const MlDriftTensorHandle& state_out,
                             int v_offset_slices) {
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  const auto q_shape = q_norm.tensor_desc.GetBHWCShape();
  const auto out_shape = attn_out.tensor_desc.GetBHWCShape();
  const int batch = out_shape.b;
  const int num_v_heads = out_shape.h;
  const int seq_len = out_shape.w;
  const int gqa_ratio = num_v_heads / q_shape.h;
  const int k_slices = q_shape.c / 4;
  const int v_slices = out_shape.c / 4;
  const int chunk = config.chunk;
  const int num_chunks = ::ml_drift::DivideRoundUp(seq_len, chunk);
  const int nb = chunk / 4;

  auto chunk_mats = ctx.gpu_model_builder->AddTensor(
      ::ml_drift::BHWC(batch, num_v_heads * num_chunks * chunk, 2 * nb, 4),
      ::ml_drift::DataType::kFloat32);
  auto chunk_gates = ctx.gpu_model_builder->AddTensor(
      ::ml_drift::BHWC(batch, num_v_heads, num_chunks * chunk, 4),
      ::ml_drift::DataType::kFloat32);

  const bool use_tiled_prep = UseGdnChunkPrepTiled(gpu_info, chunk, k_slices);
  const int prep_wg =
      use_tiled_prep ? 64 : std::max({nb * nb, chunk, kGdnChunkLanes});
  auto prep_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(prep_wg * num_chunks, num_v_heads, batch),
      ::ml_drift::int3(prep_wg, 1, 1));
  prep_op->AddSrcTensor("q_t", q_norm.tensor_desc);
  prep_op->AddSrcTensor("k_t", k_norm.tensor_desc);
  prep_op->AddSrcTensor("gates", gates.tensor_desc);
  prep_op->AddDstTensor("chunk_mats", chunk_mats.tensor_desc);
  prep_op->AddDstTensor("chunk_gates", chunk_gates.tensor_desc);
  prep_op->code_ =
      use_tiled_prep
          ? GenerateGdnChunkPrepTiledCode(gpu_info, k_slices, seq_len,
                                          num_chunks, gqa_ratio)
          : GenerateGdnChunkPrepCode(gpu_info, chunk, prep_wg, k_slices,
                                     seq_len, num_chunks, gqa_ratio);
  ctx.gpu_model_builder->AddGpuOperation({q_norm, k_norm, gates},
                                         {chunk_mats, chunk_gates},
                                         std::move(prep_op), "gdn_chunk_prep");

  const bool use_wave_matrix =
      UseGdnChunkScanWaveMatrix(gpu_info, config, k_slices, v_slices);
  const char* wm_fp32_env = std::getenv("LRT_GDN_CHUNK_WM_FP32");
  const bool force_wm_fp32 =
      wm_fp32_env != nullptr && absl::string_view(wm_fp32_env) == "1";
  const bool fp16_wm =
      use_wave_matrix &&
      q_norm.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
      !force_wm_fp32;
  const int tiled_vs = use_wave_matrix
                           ? 0
                           : SelectGdnChunkScanTiledValueSlices(
                                 gpu_info, config, k_slices, v_slices);
  const int scan_wg = use_wave_matrix
                          ? 128
                          : ((tiled_vs > 0) ? (8 * tiled_vs) : kGdnChunkLanes);
  const int scan_vs =
      use_wave_matrix ? 4 : ((tiled_vs > 0) ? tiled_vs : config.value_slices);
  const int v_tiles = v_slices / scan_vs;
  auto scan_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(scan_wg * v_tiles, num_v_heads, batch),
      ::ml_drift::int3(scan_wg, 1, 1));
  scan_op->AddSrcTensor("q_t", q_norm.tensor_desc);
  scan_op->AddSrcTensor("k_t", k_norm.tensor_desc);
  scan_op->AddSrcTensor("qkv", qkv.tensor_desc);
  scan_op->AddSrcTensor("chunk_mats", chunk_mats.tensor_desc);
  scan_op->AddSrcTensor("chunk_gates", chunk_gates.tensor_desc);
  scan_op->AddSrcTensor("recurrent_state_in", state_in.tensor_desc);
  scan_op->AddDstTensor("output", attn_out.tensor_desc);
  scan_op->AddDstTensor("recurrent_state_out", state_out.tensor_desc);
  scan_op->code_ =
      use_wave_matrix
          ? GenerateGdnChunkScanWaveMatrixCode(k_slices, v_slices, seq_len,
                                               num_chunks, gqa_ratio,
                                               v_offset_slices, fp16_wm)
          : ((tiled_vs > 0)
                 ? GenerateGdnChunkScanTiledCode(gpu_info, tiled_vs, k_slices,
                                                 v_slices, seq_len, num_chunks,
                                                 gqa_ratio, v_offset_slices)
                 : GenerateGdnChunkScanCode(gpu_info, config, k_slices,
                                            v_slices, seq_len, num_chunks,
                                            gqa_ratio, v_offset_slices));
  ctx.gpu_model_builder->AddGpuOperation(
      {q_norm, k_norm, qkv, chunk_mats, chunk_gates, state_in},
      {attn_out, state_out}, std::move(scan_op), "gdn_chunk_scan");
}

// Adds the Gated DeltaNet recurrence: long prefills use the chunked form
// (`gdn_chunk_prep` + `gdn_chunk_scan`), while decode and short prefills use
// the sequential scan keeping `recurrent_state` in registers.
void AddGdnRecurrence(
    MlDriftBuildContext& ctx, const MlDriftTensorHandle& q_norm,
    const MlDriftTensorHandle& k_norm, const MlDriftTensorHandle& v_src,
    const MlDriftTensorHandle& gates, const MlDriftTensorHandle& state_in,
    const MlDriftTensorHandle& attn_out, const MlDriftTensorHandle& state_out,
    int v_src_offset_slices,
    const MlDriftTensorHandle* recurrent_snapshots_out = nullptr) {
  const auto q_shape = q_norm.tensor_desc.GetBHWCShape();
  const auto out_shape = attn_out.tensor_desc.GetBHWCShape();
  const int seq_len = out_shape.w;
  const int k_slices = q_shape.c / 4;
  const int v_slices = out_shape.c / 4;
  const GdnChunkConfig chunk_config =
      GetGdnChunkConfig(ctx.gpu_model_builder->gpu_info());
  if (recurrent_snapshots_out == nullptr &&
      UseGdnChunked(seq_len, k_slices, v_slices, chunk_config)) {
    AddGdnChunkedRecurrence(ctx, chunk_config, q_norm, k_norm, v_src, gates,
                            state_in, attn_out, state_out, v_src_offset_slices);
    return;
  }
  auto rec_op = CreateGdnRecurrenceOp(
      ctx.gpu_model_builder->gpu_info(), q_norm.tensor_desc, k_norm.tensor_desc,
      v_src.tensor_desc, gates.tensor_desc, state_in.tensor_desc,
      attn_out.tensor_desc, state_out.tensor_desc, v_src_offset_slices,
      recurrent_snapshots_out != nullptr ? &recurrent_snapshots_out->tensor_desc
                                         : nullptr);
  std::vector<MlDriftTensorHandle> dsts = {attn_out, state_out};
  if (recurrent_snapshots_out != nullptr) {
    dsts.push_back(*recurrent_snapshots_out);
  }
  ctx.gpu_model_builder->AddGpuOperation(
      {q_norm, k_norm, v_src, gates, state_in}, dsts, std::move(rec_op),
      "gdn_recurrence");
}

// 3-buffer fallback kernel writing packed post-token `conv_state` snapshots
// `[B, (seq_len - 1) * state_len, conv_dim]` when `capture_snapshots` is true
// and the single-dispatch fused verify kernel is disabled or exceeds WebGPU's
// per-stage buffer/texture limits.
void AddGdnConvSnapshots(MlDriftBuildContext& ctx,
                         const MlDriftTensorHandle& qkv,
                         const MlDriftTensorHandle& conv_state_in,
                         const MlDriftTensorHandle& conv_snapshots_out,
                         int batch, int seq_len, int state_len,
                         int conv_slices) {
  const int total_rows = (seq_len - 1) * state_len;
  auto op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(::ml_drift::DivideRoundUp(conv_slices, 32) * 32,
                       total_rows, batch),
      ::ml_drift::int3(32, 1, 1));
  op->AddSrcTensor("qkv", qkv.tensor_desc);
  op->AddSrcTensor("conv_state_in", conv_state_in.tensor_desc);
  op->AddDstTensor("conv_snapshots_out", conv_snapshots_out.tensor_desc);
  op->args_.AddInt("conv_slices", conv_slices);
  op->args_.AddInt("state_len", state_len);
  op->code_ = R"(MAIN_FUNCTION($0) {
  int ch = ucl::GetGlobalId<0>();
  int snap_row = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (ch >= args.conv_slices) {
    return;
  }
  int t = snap_row / args.state_len;
  int row = snap_row % args.state_len;
  int src_idx = t + 1 + row;
  float4 v;
  if (src_idx < args.state_len) {
    v = ucl::Convert<float4>(args.conv_state_in.Read(src_idx, b, ch));
  } else {
    v = ucl::Convert<float4>(args.qkv.Read(src_idx - args.state_len, b, ch));
  }
  { args.conv_snapshots_out::type lrt_wv = ucl::Convert<args.conv_snapshots_out::type>(v); args.conv_snapshots_out.Write(lrt_wv, snap_row, b, ch); }
}
)";
  ctx.gpu_model_builder->AddGpuOperation({qkv, conv_state_in},
                                         {conv_snapshots_out}, std::move(op),
                                         "gdn_conv_snapshots");
}

// Single-dispatch small-batch verify kernel (`2 <= seq_len <= 8`,
// `fused_conv == true`, `head_k_dim == head_v_dim == 128`) fusing causal
// depthwise conv1d + SiLU + Q/K L2 normalization + `(decay, beta)` gates +
// register-resident multi-token recurrent state update (with optional in-kernel
// packed `recurrent_snapshots_out` and `conv_snapshots_out` capture) + per-head
// RMSNorm + SiLU/sigmoid output gate into one 256-thread (8-warp) workgroup per
// `(value_head, batch)` (`LRT_GDN_FUSE_VERIFY=0` disables).
bool TryAddFusedVerifyGdnConvRecurrencePostNorm(
    MlDriftBuildContext& ctx, const GatedDeltaNetRecurrentOperation& data,
    const MlDriftTensorHandle& qkv, const MlDriftTensorHandle& z,
    const MlDriftTensorHandle& a, const MlDriftTensorHandle& b,
    const MlDriftTensorHandle& state_in, const MlDriftTensorHandle& a_log,
    const MlDriftTensorHandle& dt_bias, const MlDriftTensorHandle& gated_norm,
    const MlDriftTensorHandle& conv_state_in,
    const MlDriftTensorHandle& conv_filter, const MlDriftTensorHandle& out_o,
    const MlDriftTensorHandle& state_out,
    const MlDriftTensorHandle& conv_state_out,
    const MlDriftTensorHandle* recurrent_snapshots_out,
    const MlDriftTensorHandle* conv_snapshots_out, int batch, int seq_len,
    int num_k_heads, int num_v_heads, int k_dim, int v_dim, int k_slices,
    int v_slices, bool fused_ab, int z_offset_slices, int a_offset_slices,
    int b_offset_slices) {
  if (seq_len < 2 || seq_len > 8 || k_slices != 32 || v_slices != 32 ||
      data.conv_kernel_size < 2 || data.conv_kernel_size > 8) {
    return false;
  }
  if (const char* env = std::getenv("LRT_GDN_FUSE_VERIFY");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  if ((gpu_info.GetMaxWorkGroupSizeForX() > 0 &&
       gpu_info.GetMaxWorkGroupSizeForX() < 256) ||
      (gpu_info.GetMaxWorkGroupTotalSize() > 0 &&
       gpu_info.GetMaxWorkGroupTotalSize() < 256)) {
    return false;
  }
  const bool capture_snapshots = data.capture_snapshots;
  const int src_count = fused_ab ? 9 : 10;
  const int dst_count = capture_snapshots ? 5 : 3;
  const int total_buffers = src_count + dst_count;
  if (ExceedsWebGpuStorageBufferLimit(gpu_info, total_buffers)) {
    return false;
  }
  if (gpu_info.GetMaxBufferArguments() > 0 &&
      total_buffers > gpu_info.GetMaxBufferArguments()) {
    return false;
  }
  if (gpu_info.IsApiWebGpu()) {
    std::vector<const MlDriftTensorHandle*> dst_list = {&out_o, &state_out,
                                                        &conv_state_out};
    if (capture_snapshots) {
      dst_list.push_back(recurrent_snapshots_out);
      dst_list.push_back(conv_snapshots_out);
    }
    int storage_textures = 0;
    for (const MlDriftTensorHandle* t : dst_list) {
      if (t->tensor_desc.GetStorageType() !=
              ml_drift::TensorStorageType::kBuffer &&
          t->tensor_desc.GetStorageType() !=
              ml_drift::TensorStorageType::kImageBuffer) {
        ++storage_textures;
      }
    }
    const int max_storage_textures = std::max<int>(
        4, static_cast<int>(
               gpu_info.webgpu_info.max_storage_textures_per_shader_stage));
    if (storage_textures > max_storage_textures) {
      return false;
    }
  }

  const int gqa_ratio = num_v_heads / num_k_heads;
  const int kernel_size = data.conv_kernel_size;
  const int state_len = kernel_size - 1;
  const int win_len = state_len + seq_len;
  // `phase1_store_wave` invokes `ucl::WaveSum` inside `sg`-divergent branches
  // (failing WGSL uniformity validation) and requires exact 32-wide subgroup
  // arithmetic (excluding WebGPU and iOS Simulator).
  const bool exact_wave32_sum =
      (gpu_info.IsApiMetal() && gpu_info.IsApple() &&
       !gpu_info.metal_info.is_simulator &&
       (gpu_info.supported_wave_sizes.empty() ||
        gpu_info.IsWaveSizeEqualTo32())) ||
      (gpu_info.IsApiOpenCl() && gpu_info.IsWaveSizeEqualTo32()) ||
      (gpu_info.IsGlsl() && gpu_info.IsWaveSizeEqualTo32() &&
       gpu_info.SupportsExtension("GL_KHR_shader_subgroup_arithmetic"));
  const bool wave = UseWaveReduce32(gpu_info) && exact_wave32_sum;
  // Shared memory: q_sh/k_sh/v_sh/y_sh (4 * seq_len * 32 * 16B) + gate_sh
  // (seq_len * 8B) + tg_sq (seq_len * 8 * 4B), plus red_kv/red_sq/kq_sh when
  // `!wave`.
  const int required_local_bytes =
      seq_len * 2088 + (wave ? 0 : (8192 + seq_len * 4));
  if (gpu_info.IsApiWebGpu()) {
    const int max_local_bytes =
        gpu_info.webgpu_info.max_compute_workgroup_storage_size > 0
            ? gpu_info.webgpu_info.max_compute_workgroup_storage_size
            : 16384;
    if (required_local_bytes > max_local_bytes) {
      return false;
    }
  }
  const std::string read_b_expr =
      fused_ab ? "args.a.Read(t, batch_idx, args.b_offset_slices + h_slice)"
               : "args.b.Read(t, batch_idx, h_slice)";
  const absl::string_view gate_expr =
      data.sigmoid_output_gate
          ? "ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + exp(-z_val))"
          : "z_val / (ucl::Init<float4>(1.0f) + exp(-z_val))";

  auto fused_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(256, num_v_heads, batch), ::ml_drift::int3(256, 1, 1));
  fused_op->AddSrcTensor("qkv", qkv.tensor_desc);
  fused_op->AddSrcTensor("conv_state_in", conv_state_in.tensor_desc);
  fused_op->AddSrcTensor("conv_filter", conv_filter.tensor_desc);
  fused_op->AddSrcTensor("a", a.tensor_desc);
  if (!fused_ab) {
    fused_op->AddSrcTensor("b", b.tensor_desc);
  }
  fused_op->AddSrcTensor("a_log", a_log.tensor_desc);
  fused_op->AddSrcTensor("dt_bias", dt_bias.tensor_desc);
  fused_op->AddSrcTensor("recurrent_state_in", state_in.tensor_desc);
  fused_op->AddSrcTensor("z", z.tensor_desc);
  fused_op->AddSrcTensor("gated_norm", gated_norm.tensor_desc);
  fused_op->AddDstTensor("out_o", out_o.tensor_desc);
  fused_op->AddDstTensor("recurrent_state_out", state_out.tensor_desc);
  fused_op->AddDstTensor("conv_state_out", conv_state_out.tensor_desc);
  if (capture_snapshots) {
    fused_op->AddDstTensor("recurrent_snapshots_out",
                           recurrent_snapshots_out->tensor_desc);
    fused_op->AddDstTensor("conv_snapshots_out",
                           conv_snapshots_out->tensor_desc);
  }
  fused_op->args_.AddInt("num_k_heads", num_k_heads);
  fused_op->args_.AddInt("a_offset_slices", a_offset_slices);
  fused_op->args_.AddInt("b_offset_slices", b_offset_slices);
  fused_op->args_.AddInt("z_offset_slices", z_offset_slices);
  fused_op->args_.AddFloat("q_scale",
                           1.0f / std::sqrt(static_cast<float>(k_dim)));
  fused_op->args_.AddFloat("qk_eps", 1e-6f);
  fused_op->args_.AddFloat("inv_v_dim", 1.0f / static_cast<float>(v_dim));
  fused_op->args_.AddFloat("eps", data.rms_norm_eps);

  std::string code;
  if (wave) {
    code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&code,
                    "__attribute__((reqd_work_group_size(256, 1, 1)))\n");
  }
  absl::StrAppend(&code, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int h = ucl::GetGroupId<1>();
  int batch_idx = ucl::GetGroupId<2>();
  int h_k = h / GQA_RATIO;
  bool write_qk_conv = (h == h_k * GQA_RATIO);
  args.recurrent_state_in.SetBatchRef(batch_idx);
  args.recurrent_state_out.SetBatchRef(batch_idx);
  SNAPSHOT_BATCH_REF

  __local float4 q_sh[SEQ_LEN_32];
  __local float4 k_sh[SEQ_LEN_32];
  __local float4 v_sh[SEQ_LEN_32];
  __local float4 y_sh[SEQ_LEN_32];
  __local float2 gate_sh[SEQ_LEN];
  __local float tg_sq[SEQ_LEN_8];
  NON_WAVE_LOCAL_DECL

  if (sg < 3) {
    int ch = (sg == 0) ? (h_k * 32 + lane)
           : ((sg == 1) ? ((args.num_k_heads + h_k) * 32 + lane)
                        : ((2 * args.num_k_heads + h) * 32 + lane));
    float4 win[WIN_LEN];
    for (int i = 0; i < STATE_LEN; ++i) {
      win[i] = ucl::Convert<float4>(args.conv_state_in.Read(i, batch_idx, ch));
    }
    for (int t = 0; t < SEQ_LEN; ++t) {
      win[STATE_LEN + t] = ucl::Convert<float4>(args.qkv.Read(t, batch_idx, ch));
    }
    float4 filt[KERNEL_SIZE];
    for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
      filt[tap] = ucl::Convert<float4>(args.conv_filter.Read(tap, 0, ch));
    }
    if (sg == 2 || write_qk_conv) {
      for (int row = 0; row < STATE_LEN; ++row) {
        args.conv_state_out.Write(
            ucl::Convert<args.conv_state_out::type>(win[SEQ_LEN + row]), row,
            batch_idx, ch);
      }
      CONV_SNAPSHOT_WRITE_BLOCK
    }
    for (int t = 0; t < SEQ_LEN; ++t) {
      float4 sum = ucl::Init<float4>(0.0f);
      for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
        sum += win[t + tap] * filt[tap];
      }
      float4 act = sum / (ucl::Init<float4>(1.0f) + exp(-sum));
      PHASE1_STORE_BLOCK
    }
  } else if (sg == 3 && lane < SEQ_LEN) {
    int t = lane;
    int h_slice = h / 4;
    int h_comp = h % 4;
    float4 a_vec = ucl::Convert<float4>(
        args.a.Read(t, batch_idx, args.a_offset_slices + h_slice));
    float4 b_vec = ucl::Convert<float4>(READ_B_EXPR);
    float4 alog_vec = ucl::Convert<float4>(args.a_log.Read(0, 0, h_slice));
    float4 dt_vec = ucl::Convert<float4>(args.dt_bias.Read(0, 0, h_slice));
    float a_val = a_vec.w;
    float b_val = b_vec.w;
    float alog_val = alog_vec.w;
    float dt_val = dt_vec.w;
    if (h_comp == 0) {
      a_val = a_vec.x; b_val = b_vec.x; alog_val = alog_vec.x; dt_val = dt_vec.x;
    } else if (h_comp == 1) {
      a_val = a_vec.y; b_val = b_vec.y; alog_val = alog_vec.y; dt_val = dt_vec.y;
    } else if (h_comp == 2) {
      a_val = a_vec.z; b_val = b_vec.z; alog_val = alog_vec.z; dt_val = dt_vec.z;
    }
    float ax = a_val + dt_val;
    float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
    float g = -exp(alog_val) * sp;
    float decay = exp(g);
    float beta = 1.0f / (1.0f + exp(-b_val));
    gate_sh[t] = ucl::Init<float2>(decay, beta);
  }
  ucl::SyncThreads<WorkGroup, Local>();
  PHASE1_POST_SYNC_BLOCK

  float sg_sq[SEQ_LEN];
  for (int t = 0; t < SEQ_LEN; ++t) {
    sg_sq[t] = 0.0f;
  }

  int k_base = lane * 4;
  for (int j = 0; j < 4; ++j) {
    int v_slice = sg * 4 + j;
    float4 s0 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 0, h, v_slice));
    float4 s1 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 1, h, v_slice));
    float4 s2 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 2, h, v_slice));
    float4 s3 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 3, h, v_slice));

    for (int t = 0; t < SEQ_LEN; ++t) {
      float2 g_t = gate_sh[t];
      float4 decay_vec = ucl::Init<float4>(g_t.x);
      float4 beta_factor = ucl::Init<float4>(g_t.y);
      float4 k_val = k_sh[t * 32 + lane];
      float4 q_val = q_sh[t * 32 + lane];

      s0 *= decay_vec;
      s1 *= decay_vec;
      s2 *= decay_vec;
      s3 *= decay_vec;

      float4 kv_mem = s0 * k_val.x + s1 * k_val.y + s2 * k_val.z + s3 * k_val.w;
      float4 sq_mem = s0 * q_val.x + s1 * q_val.y + s2 * q_val.z + s3 * q_val.w;
      KV_SQ_REDUCE_BLOCK

      float4 v_vec = v_sh[t * 32 + v_slice];
      float4 delta = (v_vec - kv_mem) * beta_factor;

      s0 += delta * k_val.x;
      s1 += delta * k_val.y;
      s2 += delta * k_val.z;
      s3 += delta * k_val.w;
      REC_SNAPSHOT_WRITE_BLOCK

      float4 y_tj = sq_mem + delta * ucl::Init<float4>(KQ_SUM_EXPR);
      if (lane == 0) {
        y_sh[t * 32 + v_slice] = y_tj;
        sg_sq[t] += dot(y_tj, y_tj);
      }
    }

    args.recurrent_state_out.Write(
        ucl::Convert<args.recurrent_state_out::type>(s0), k_base + 0, h,
        v_slice);
    args.recurrent_state_out.Write(
        ucl::Convert<args.recurrent_state_out::type>(s1), k_base + 1, h,
        v_slice);
    args.recurrent_state_out.Write(
        ucl::Convert<args.recurrent_state_out::type>(s2), k_base + 2, h,
        v_slice);
    args.recurrent_state_out.Write(
        ucl::Convert<args.recurrent_state_out::type>(s3), k_base + 3, h,
        v_slice);
  }

  if (lane == 0) {
    for (int t = 0; t < SEQ_LEN; ++t) {
      tg_sq[t * 8 + sg] = sg_sq[t];
    }
  }
  ucl::SyncThreads<WorkGroup, Local>();

  if (tid < SEQ_LEN_32) {
    int out_t = tid >> 5;
    int out_v = tid & 31;
    int sq_base = out_t * 8;
    float total_sq = (tg_sq[sq_base + 0] + tg_sq[sq_base + 1]) +
                     (tg_sq[sq_base + 2] + tg_sq[sq_base + 3]) +
                     (tg_sq[sq_base + 4] + tg_sq[sq_base + 5]) +
                     (tg_sq[sq_base + 6] + tg_sq[sq_base + 7]);
    float inv_rms = rsqrt(total_sq * args.inv_v_dim + args.eps);
    int out_slice = h * 32 + out_v;
    float4 y_val = y_sh[out_t * 32 + out_v];
    float4 w = ucl::Convert<float4>(args.gated_norm.Read(0, 0, out_v));
    float4 z_val = ucl::Convert<float4>(
        args.z.Read(out_t, batch_idx, args.z_offset_slices + out_slice));
    float4 gate_z = GATE_EXPR;
    float4 res = y_val * inv_rms * w * gate_z;
    { args.out_o::type lrt_wv = ucl::Convert<args.out_o::type>(res); args.out_o.Write(lrt_wv, out_t, batch_idx, out_slice); }
  }
}
)");

  const absl::string_view phase1_store_wave = R"(if (sg == 0) {
        float q_sq = ucl::WaveSum(dot(act, act));
        q_sh[t * 32 + lane] = act * (rsqrt(q_sq + args.qk_eps) * args.q_scale);
      } else if (sg == 1) {
        float k_sq = ucl::WaveSum(dot(act, act));
        k_sh[t * 32 + lane] = act * rsqrt(k_sq + args.qk_eps);
      } else {
        v_sh[t * 32 + lane] = act;
      })";
  const absl::string_view phase1_store_local = R"(if (sg == 0) {
        q_sh[t * 32 + lane] = act;
      } else if (sg == 1) {
        k_sh[t * 32 + lane] = act;
      } else {
        v_sh[t * 32 + lane] = act;
      })";
  const absl::string_view phase1_post_sync_wave = R"(
  float kq_sum[SEQ_LEN];
  for (int t = 0; t < SEQ_LEN; ++t) {
    kq_sum[t] = ucl::WaveSum(dot(k_sh[t * 32 + lane], q_sh[t * 32 + lane]));
  })";
  const absl::string_view phase1_post_sync_local = R"(
  if (sg < SEQ_LEN) {
    int b0 = sg * 32;
    float4 qv = q_sh[b0 + lane];
    float4 kv = k_sh[b0 + lane];
    red_kv[tid] = ucl::Init<float4>(dot(qv, qv), dot(kv, kv), 0.0f, 0.0f);
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (sg < SEQ_LEN && lane < 8) {
    int idx = sg * 32 + lane;
    red_kv[idx] = red_kv[idx] + red_kv[idx + 8] +
                  red_kv[idx + 16] + red_kv[idx + 24];
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (sg < SEQ_LEN) {
    int b0 = sg * 32;
    float4 qk_s = (red_kv[b0 + 0] + red_kv[b0 + 1]) +
                  (red_kv[b0 + 2] + red_kv[b0 + 3]) +
                  (red_kv[b0 + 4] + red_kv[b0 + 5]) +
                  (red_kv[b0 + 6] + red_kv[b0 + 7]);
    float4 qn = q_sh[b0 + lane] * (rsqrt(qk_s.x + args.qk_eps) * args.q_scale);
    float4 kn = k_sh[b0 + lane] * rsqrt(qk_s.y + args.qk_eps);
    q_sh[b0 + lane] = qn;
    k_sh[b0 + lane] = kn;
    red_sq[tid] = ucl::Init<float4>(dot(kn, qn), 0.0f, 0.0f, 0.0f);
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (sg < SEQ_LEN && lane < 8) {
    int idx = sg * 32 + lane;
    red_sq[idx].x = red_sq[idx].x + red_sq[idx + 8].x +
                    red_sq[idx + 16].x + red_sq[idx + 24].x;
  }
  ucl::SyncThreads<WorkGroup, Local>();
  if (sg < SEQ_LEN && lane == 0) {
    int b0 = sg * 32;
    kq_sh[sg] = (red_sq[b0 + 0].x + red_sq[b0 + 1].x) +
                (red_sq[b0 + 2].x + red_sq[b0 + 3].x) +
                (red_sq[b0 + 4].x + red_sq[b0 + 5].x) +
                (red_sq[b0 + 6].x + red_sq[b0 + 7].x);
  }
  ucl::SyncThreads<WorkGroup, Local>();)";
  const absl::string_view kv_sq_reduce_wave = R"(kv_mem = ucl::Init<float4>(
          ucl::WaveSum(kv_mem.x), ucl::WaveSum(kv_mem.y),
          ucl::WaveSum(kv_mem.z), ucl::WaveSum(kv_mem.w));
      sq_mem = ucl::Init<float4>(
          ucl::WaveSum(sq_mem.x), ucl::WaveSum(sq_mem.y),
          ucl::WaveSum(sq_mem.z), ucl::WaveSum(sq_mem.w));)";
  const absl::string_view kv_sq_reduce_local = R"(red_kv[tid] = kv_mem;
      red_sq[tid] = sq_mem;
      ucl::SyncThreads<WorkGroup, Local>();
      if (lane < 8) {
        int idx = sg * 32 + lane;
        red_kv[idx] = red_kv[idx] + red_kv[idx + 8] +
                      red_kv[idx + 16] + red_kv[idx + 24];
        red_sq[idx] = red_sq[idx] + red_sq[idx + 8] +
                      red_sq[idx + 16] + red_sq[idx + 24];
      }
      ucl::SyncThreads<WorkGroup, Local>();
      {
        int b0 = sg * 32;
        kv_mem = (red_kv[b0 + 0] + red_kv[b0 + 1]) +
                 (red_kv[b0 + 2] + red_kv[b0 + 3]) +
                 (red_kv[b0 + 4] + red_kv[b0 + 5]) +
                 (red_kv[b0 + 6] + red_kv[b0 + 7]);
        sq_mem = (red_sq[b0 + 0] + red_sq[b0 + 1]) +
                 (red_sq[b0 + 2] + red_sq[b0 + 3]) +
                 (red_sq[b0 + 4] + red_sq[b0 + 5]) +
                 (red_sq[b0 + 6] + red_sq[b0 + 7]);
      }
      ucl::SyncThreads<WorkGroup, Local>();)";

  const std::string conv_snap_write =
      capture_snapshots
          ? R"(for (int t_snap = 0; t_snap < SEQ_LEN_MINUS_1; ++t_snap) {
        for (int row = 0; row < STATE_LEN; ++row) {
          args.conv_snapshots_out.Write(
              ucl::Convert<args.conv_snapshots_out::type>(
                  win[t_snap + 1 + row]),
              t_snap * STATE_LEN + row, batch_idx, ch);
        }
      })"
          : "";
  const std::string rec_snap_write =
      capture_snapshots
          ? EmitRecurrentSnapshotWriteBlock(seq_len, num_v_heads, "      ")
          : "";

  // Pass 1: expand template blocks (which may reference numeric placeholders).
  absl::StrReplaceAll(
      {{"SNAPSHOT_BATCH_REF",
        capture_snapshots
            ? "args.recurrent_snapshots_out.SetBatchRef(batch_idx);"
            : ""},
       {"NON_WAVE_LOCAL_DECL",
        wave ? ""
             : "__local float4 red_kv[256];\n  __local float4 red_sq[256];\n"
               "  __local float kq_sh[SEQ_LEN];"},
       {"CONV_SNAPSHOT_WRITE_BLOCK", conv_snap_write},
       {"REC_SNAPSHOT_WRITE_BLOCK", rec_snap_write},
       {"PHASE1_STORE_BLOCK", wave ? phase1_store_wave : phase1_store_local},
       {"PHASE1_POST_SYNC_BLOCK",
        wave ? phase1_post_sync_wave : phase1_post_sync_local},
       {"KV_SQ_REDUCE_BLOCK", wave ? kv_sq_reduce_wave : kv_sq_reduce_local},
       {"KQ_SUM_EXPR", wave ? "kq_sum[t]" : "kq_sh[t]"},
       {"READ_B_EXPR", read_b_expr},
       {"GATE_EXPR", gate_expr}},
      &code);
  // Pass 2: substitute numeric constants inside the expanded shader.
  absl::StrReplaceAll({{"GQA_RATIO", absl::StrCat(gqa_ratio)},
                       {"KERNEL_SIZE", absl::StrCat(kernel_size)},
                       {"STATE_LEN", absl::StrCat(state_len)},
                       {"WIN_LEN", absl::StrCat(win_len)},
                       {"SEQ_LEN_MINUS_1", absl::StrCat(seq_len - 1)},
                       {"SEQ_LEN_32", absl::StrCat(seq_len * 32)},
                       {"SEQ_LEN_8", absl::StrCat(seq_len * 8)},
                       {"SEQ_LEN", absl::StrCat(seq_len)}},
                      &code);
  if (wave) {
    ResolveWaveSimd(gpu_info, &code);
  }
  fused_op->code_ = std::move(code);

  std::vector<MlDriftTensorHandle> srcs = {qkv, conv_state_in, conv_filter, a};
  if (!fused_ab) srcs.push_back(b);
  srcs.push_back(a_log);
  srcs.push_back(dt_bias);
  srcs.push_back(state_in);
  srcs.push_back(z);
  srcs.push_back(gated_norm);
  std::vector<MlDriftTensorHandle> dsts = {out_o, state_out, conv_state_out};
  if (capture_snapshots) {
    dsts.push_back(*recurrent_snapshots_out);
    dsts.push_back(*conv_snapshots_out);
  }
  ctx.gpu_model_builder->AddGpuOperation(
      srcs, dsts, std::move(fused_op), "gdn_verify_conv_recurrence_post_norm");
  return true;
}

}  // namespace

absl::Status OpMixin<SplitQGateOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SplitQGate expects 1 input, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const SplitQGateOperation& data,
                              op.As<SplitQGateOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SplitQGate expects 2 outputs, got ", outputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto q_raw, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto q_out, GetTensorHandle(ctx, outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto gate_out, GetTensorHandle(ctx, outputs[1]));

  const int d_slices = data.head_dim / 4;
  ml_drift::GPUOperation gpu_op;
  gpu_op.AddSrcTensor("q_raw", q_raw.tensor_desc);
  gpu_op.AddDstTensor("q_out", q_out.tensor_desc);
  gpu_op.AddDstTensor("gate_out", gate_out.tensor_desc);
  gpu_op.args_.AddInt("d_slices", d_slices);
  gpu_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  gpu_op.code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int h = linear_xb / args.q_out.Batch();
  int B = linear_xb % args.q_out.Batch();
  int t = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (h >= args.q_out.Width() || t >= args.q_out.Height() || s >= args.q_out.Slices()) {
    return;
  }
  args.q_out.SetBatchRef(B);
  int q_slice = (h * 2) * args.d_slices + s;
  int g_slice = (h * 2 + 1) * args.d_slices + s;
  { args.q_out::type lrt_wv = ucl::Convert<args.q_out::type>(args.q_raw.Read(t, B, q_slice)); args.q_out.Write(lrt_wv, h, t, s); }
  args.gate_out.Write(args.q_raw.Read(t, B, g_slice), t, B, h * args.d_slices + s);
}
)";
  ctx.gpu_model_builder->AddGpuOperation(
      {q_raw}, {q_out, gate_out},
      std::make_unique<ml_drift::GPUOperation>(std::move(gpu_op)),
      "split_q_gate");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<DualQkNormOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() < 4) {
    return absl::InvalidArgumentError(absl::StrCat(
        "DualQkNorm expects at least 4 inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const DualQkNormOperation& data,
                              op.As<DualQkNormOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "DualQkNorm expects 2 outputs, got ", outputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto q, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto k, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto q_norm, GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto k_norm, GetTensorHandle(ctx, op.inputs[3]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto q_out, GetTensorHandle(ctx, outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto k_out, GetTensorHandle(ctx, outputs[1]));

  const auto q_shape = q.tensor_desc.GetBHWCShape();
  const auto k_shape = k.tensor_desc.GetBHWCShape();
  const int batch = q_shape.b;
  const int num_q_heads = q_shape.h;
  const int num_k_heads = k_shape.h;
  const int seq_len = q_shape.w;
  const int head_dim = q_shape.c;
  const int d_slices = head_dim / 4;
  const int total_heads = num_q_heads + num_k_heads;

  auto gpu_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(seq_len * batch, total_heads, 1),
      ::ml_drift::int3(1, 1, 1));
  gpu_op->AddSrcTensor("q", q.tensor_desc);
  gpu_op->AddSrcTensor("k", k.tensor_desc);
  gpu_op->AddSrcTensor("q_norm", q_norm.tensor_desc);
  gpu_op->AddSrcTensor("k_norm", k_norm.tensor_desc);
  gpu_op->AddDstTensor("q_out", q_out.tensor_desc);
  gpu_op->AddDstTensor("k_out", k_out.tensor_desc);
  gpu_op->args_.AddInt("num_q_heads", num_q_heads);
  gpu_op->args_.AddInt("d_slices", d_slices);
  gpu_op->args_.AddFloat("inv_dim", 1.0f / static_cast<float>(head_dim));
  gpu_op->args_.AddFloat("eps", data.epsilon);
  gpu_op->code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.q.Batch();
  int B = linear_xb % args.q.Batch();
  int h = ucl::GetGlobalId<1>();
  if (t >= args.q.Width() || h >= args.num_q_heads + args.k.Height()) {
    return;
  }
  args.q.SetBatchRef(B);
  args.k.SetBatchRef(B);
  args.q_out.SetBatchRef(B);
  args.k_out.SetBatchRef(B);

  if (h < args.num_q_heads) {
    float sum_sq = 0.0f;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.q.Read(t, h, s));
      sum_sq += dot(v, v);
    }
    float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.q.Read(t, h, s));
      float4 w = ucl::Convert<float4>(args.q_norm.Read(0, 0, s));
      { args.q_out::type lrt_wv = ucl::Convert<args.q_out::type>(v * inv_rms * w); args.q_out.Write(lrt_wv, t, h, s); }
    }
  } else {
    int hk = h - args.num_q_heads;
    float sum_sq = 0.0f;
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.k.Read(t, hk, s));
      sum_sq += dot(v, v);
    }
    float inv_rms = rsqrt(sum_sq * args.inv_dim + args.eps);
    for (int s = 0; s < args.d_slices; ++s) {
      float4 v = ucl::Convert<float4>(args.k.Read(t, hk, s));
      float4 w = ucl::Convert<float4>(args.k_norm.Read(0, 0, s));
      args.k_out.Write(ucl::Convert<args.k_out::type>(v * inv_rms * w), t, hk, s);
    }
  }
}
)";
  ctx.gpu_model_builder->AddGpuOperation(
      {q, k, q_norm, k_norm}, {q_out, k_out}, std::move(gpu_op),
      "dual_qk_norm");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<PartialRopeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 3) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PartialRope expects 3 inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const PartialRopeOperation& data,
                              op.As<PartialRopeOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto x, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto cos, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto sin, GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  const int rotary_dim = data.rotary_dim;
  const int rot_slices = rotary_dim / 4;
  const int half_rot_slices = rotary_dim / 8;

  ml_drift::GPUOperation gpu_op;
  gpu_op.AddSrcTensor("x", x.tensor_desc);
  gpu_op.AddSrcTensor("cos", cos.tensor_desc);
  gpu_op.AddSrcTensor("sin", sin.tensor_desc);
  gpu_op.AddDstTensor("out", out.tensor_desc);
  gpu_op.args_.AddInt("rotary_dim", rotary_dim);
  gpu_op.args_.AddInt("rot_slices", rot_slices);
  gpu_op.args_.AddInt("half_rot_slices", half_rot_slices);
  gpu_op.tensor_to_grid_ = ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
  gpu_op.code_ = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.out.Batch();
  int B = linear_xb % args.out.Batch();
  int h = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (t >= args.out.Width() || h >= args.out.Height() || s >= args.out.Slices()) {
    return;
  }
  args.x.SetBatchRef(B);
  args.out.SetBatchRef(B);

  float4 x_val = ucl::Convert<float4>(args.x.Read(t, h, s));
  if (s >= args.rot_slices) {
    { args.out::type lrt_wv = ucl::Convert<args.out::type>(x_val); args.out.Write(lrt_wv, t, h, s); }
    return;
  }
  float4 c_val = ucl::Convert<float4>(args.cos.Read(t, 0, s));
  float4 s_val = ucl::Convert<float4>(args.sin.Read(t, 0, s));
  float4 res;
  if (args.rotary_dim == 4) {
    float4 rot_x = ucl::Init<float4>(-x_val.z, -x_val.w, x_val.x, x_val.y);
    res = x_val * c_val + rot_x * s_val;
  } else if (s < args.half_rot_slices) {
    float4 p_val = ucl::Convert<float4>(args.x.Read(t, h, s + args.half_rot_slices));
    res = x_val * c_val - p_val * s_val;
  } else {
    float4 p_val = ucl::Convert<float4>(args.x.Read(t, h, s - args.half_rot_slices));
    res = x_val * c_val + p_val * s_val;
  }
  { args.out::type lrt_wv = ucl::Convert<args.out::type>(res); args.out.Write(lrt_wv, t, h, s); }
}
)";
  ctx.gpu_model_builder->AddGpuOperation(
      {x, cos, sin}, {out},
      std::make_unique<ml_drift::GPUOperation>(std::move(gpu_op)),
      "partial_rope");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<SigmoidGateOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  if (op.inputs.size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SigmoidGate expects 2 inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto x, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto gate, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

  if (x.tensor_desc.GetDataType() != gate.tensor_desc.GetDataType()) {
    gate = ctx.gpu_model_builder->Cast(gate, x.tensor_desc.GetDataType());
  }

  ml_drift::ElementwiseDescriptor op_desc;
  op_desc.code = R"(
    float4 x_val = ucl::Convert<float4>(in_value);
    float4 g_val = ucl::Convert<float4>(in2_value);
    float4 res = x_val / (ucl::Init<float4>(1.0f) + exp(-g_val));
    out_value = ucl::Convert<args.dst_tensor::type>(res);
  )";

  ml_drift::OperationDef definition;
  definition.src_tensors.push_back(x.tensor_desc);
  definition.src_tensors.push_back(gate.tensor_desc);
  definition.dst_tensors.push_back(out.tensor_desc);

  ctx.gpu_model_builder->AddGpuOperation(
      {x, gate}, {out},
      std::make_unique<ml_drift::GPUOperation>(ml_drift::CreateGpuOperation(
          definition, std::move(op_desc), gate.tensor_desc.GetBHWCShape(),
          out.tensor_desc.GetBHWCShape())),
      "sigmoid_gate");
  return CheckGpuOpOk(ctx, op);
}

// Single-dispatch decode kernel (`seq_len == 1`, `fused_conv == true`,
// `head_k_dim == head_v_dim == 128`) fusing depthwise causal conv1d + SiLU +
// Q/K L2 normalization + `(decay, beta)` gates + recurrent state update +
// per-head RMSNorm + SiLU/sigmoid output gate into one 256-thread (8-warp)
// workgroup per `(value_head, batch)` (`LRT_GDN_FUSE_DECODE_CONV=0` disables).
bool TryAddFusedDecodeGdnConvRecurrencePostNorm(
    MlDriftBuildContext& ctx, const GatedDeltaNetRecurrentOperation& data,
    const MlDriftTensorHandle& qkv, const MlDriftTensorHandle& z,
    const MlDriftTensorHandle& a, const MlDriftTensorHandle& b,
    const MlDriftTensorHandle& state_in, const MlDriftTensorHandle& a_log,
    const MlDriftTensorHandle& dt_bias, const MlDriftTensorHandle& gated_norm,
    const MlDriftTensorHandle& conv_state_in,
    const MlDriftTensorHandle& conv_filter, const MlDriftTensorHandle& out_o,
    const MlDriftTensorHandle& state_out,
    const MlDriftTensorHandle& conv_state_out, int batch, int seq_len,
    int num_k_heads, int num_v_heads, int k_dim, int v_dim, int k_slices,
    int v_slices, bool fused_ab, int z_offset_slices, int a_offset_slices,
    int b_offset_slices) {
  if (seq_len != 1 || k_slices != 32 || v_slices != 32 ||
      data.conv_kernel_size < 2 || data.conv_kernel_size > 8) {
    return false;
  }
  if (const char* env = std::getenv("LRT_GDN_FUSE_DECODE_CONV");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  if (const char* env = std::getenv("LRT_GDN_FUSE_DECODE_POST_NORM");
      env != nullptr && absl::string_view(env) == "0") {
    return false;
  }
  const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
  if ((gpu_info.GetMaxWorkGroupSizeForX() > 0 &&
       gpu_info.GetMaxWorkGroupSizeForX() < 256) ||
      (gpu_info.GetMaxWorkGroupTotalSize() > 0 &&
       gpu_info.GetMaxWorkGroupTotalSize() < 256)) {
    return false;
  }
  // Sources: qkv, conv_state_in, conv_filter, a, [b,] a_log, dt_bias,
  // state_in, z, gated_norm; destinations: out_o, state_out, conv_state_out.
  const int total_buffers = (fused_ab ? 9 : 10) + 3;
  if (ExceedsWebGpuStorageBufferLimit(gpu_info, total_buffers)) {
    return false;
  }
  if (gpu_info.GetMaxBufferArguments() > 0 &&
      total_buffers > gpu_info.GetMaxBufferArguments()) {
    return false;
  }

  const int gqa_ratio = num_v_heads / num_k_heads;
  const int kernel_size = data.conv_kernel_size;
  const int state_len = kernel_size - 1;
  // `phase1_store_wave` invokes `ucl::WaveSum` inside `sg`-divergent branches
  // (failing WGSL uniformity validation) and requires exact 32-wide subgroup
  // arithmetic (excluding WebGPU and iOS Simulator).
  const bool exact_wave32_sum =
      (gpu_info.IsApiMetal() && gpu_info.IsApple() &&
       !gpu_info.metal_info.is_simulator &&
       (gpu_info.supported_wave_sizes.empty() ||
        gpu_info.IsWaveSizeEqualTo32())) ||
      (gpu_info.IsApiOpenCl() && gpu_info.IsWaveSizeEqualTo32()) ||
      (gpu_info.IsGlsl() && gpu_info.IsWaveSizeEqualTo32() &&
       gpu_info.SupportsExtension("GL_KHR_shader_subgroup_arithmetic"));
  const bool wave = UseWaveReduce32(gpu_info) && exact_wave32_sum;
  const std::string read_b_expr =
      fused_ab ? "args.a.Read(0, batch_idx, args.b_offset_slices + h_slice)"
               : "args.b.Read(0, batch_idx, h_slice)";
  const absl::string_view gate_expr =
      data.sigmoid_output_gate
          ? "ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + exp(-z_val))"
          : "z_val / (ucl::Init<float4>(1.0f) + exp(-z_val))";

  auto fused_op = std::make_unique<FixedWorkgroupOp>(
      ::ml_drift::int3(256, num_v_heads, batch), ::ml_drift::int3(256, 1, 1));
  fused_op->AddSrcTensor("qkv", qkv.tensor_desc);
  fused_op->AddSrcTensor("conv_state_in", conv_state_in.tensor_desc);
  fused_op->AddSrcTensor("conv_filter", conv_filter.tensor_desc);
  fused_op->AddSrcTensor("a", a.tensor_desc);
  if (!fused_ab) {
    fused_op->AddSrcTensor("b", b.tensor_desc);
  }
  fused_op->AddSrcTensor("a_log", a_log.tensor_desc);
  fused_op->AddSrcTensor("dt_bias", dt_bias.tensor_desc);
  fused_op->AddSrcTensor("recurrent_state_in", state_in.tensor_desc);
  fused_op->AddSrcTensor("z", z.tensor_desc);
  fused_op->AddSrcTensor("gated_norm", gated_norm.tensor_desc);
  fused_op->AddDstTensor("out_o", out_o.tensor_desc);
  fused_op->AddDstTensor("recurrent_state_out", state_out.tensor_desc);
  fused_op->AddDstTensor("conv_state_out", conv_state_out.tensor_desc);
  fused_op->args_.AddInt("num_k_heads", num_k_heads);
  fused_op->args_.AddInt("a_offset_slices", a_offset_slices);
  fused_op->args_.AddInt("b_offset_slices", b_offset_slices);
  fused_op->args_.AddInt("z_offset_slices", z_offset_slices);
  fused_op->args_.AddFloat("q_scale",
                           1.0f / std::sqrt(static_cast<float>(k_dim)));
  fused_op->args_.AddFloat("qk_eps", 1e-6f);
  fused_op->args_.AddFloat("inv_v_dim", 1.0f / static_cast<float>(v_dim));
  fused_op->args_.AddFloat("eps", data.rms_norm_eps);

  std::string code;
  if (wave) {
    code = "#pragma OPENCL EXTENSION ucl_wave_simd: enable\n";
  }
  if (gpu_info.IsApiOpenCl()) {
    absl::StrAppend(&code,
                    "__attribute__((reqd_work_group_size(256, 1, 1)))\n");
  }
  absl::StrAppend(&code, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int h = ucl::GetGroupId<1>();
  int batch_idx = ucl::GetGroupId<2>();
  int h_k = h / GQA_RATIO;
  bool write_qk_conv = (h == h_k * GQA_RATIO);
  args.recurrent_state_in.SetBatchRef(batch_idx);
  args.recurrent_state_out.SetBatchRef(batch_idx);

  __local float4 q_sh[32];
  __local float4 k_sh[32];
  __local float4 v_sh[32];
  __local float2 gate_sh;
  __local float tg_sq[8];
  NON_WAVE_LOCAL_DECL

  if (sg < 3) {
    int ch = (2 * args.num_k_heads + h) * 32 + lane;
    if (sg == 0) {
      ch = h_k * 32 + lane;
    } else if (sg == 1) {
      ch = (args.num_k_heads + h_k) * 32 + lane;
    }
    float4 x[KERNEL_SIZE];
    for (int i = 0; i < STATE_LEN; ++i) {
      x[i] = ucl::Convert<float4>(args.conv_state_in.Read(i, batch_idx, ch));
    }
    x[STATE_LEN] = ucl::Convert<float4>(args.qkv.Read(0, batch_idx, ch));
    float4 sum = ucl::Init<float4>(0.0f);
    for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
      float4 w = ucl::Convert<float4>(args.conv_filter.Read(tap, 0, ch));
      sum += x[tap] * w;
    }
    float4 act = sum / (ucl::Init<float4>(1.0f) + exp(-sum));
    if (sg == 2 || write_qk_conv) {
      for (int row = 0; row < STATE_LEN; ++row) {
        args.conv_state_out.Write(
            ucl::Convert<args.conv_state_out::type>(x[row + 1]), row, batch_idx,
            ch);
      }
    }
    PHASE1_STORE_BLOCK
  } else if (sg == 3 && lane == 0) {
    int h_slice = h / 4;
    int h_comp = h % 4;
    float4 a_vec = ucl::Convert<float4>(
        args.a.Read(0, batch_idx, args.a_offset_slices + h_slice));
    float4 b_vec = ucl::Convert<float4>(READ_B_EXPR);
    float4 alog_vec = ucl::Convert<float4>(args.a_log.Read(0, 0, h_slice));
    float4 dt_vec = ucl::Convert<float4>(args.dt_bias.Read(0, 0, h_slice));
    float a_val = a_vec.w;
    float b_val = b_vec.w;
    float alog_val = alog_vec.w;
    float dt_val = dt_vec.w;
    if (h_comp == 0) {
      a_val = a_vec.x; b_val = b_vec.x; alog_val = alog_vec.x; dt_val = dt_vec.x;
    } else if (h_comp == 1) {
      a_val = a_vec.y; b_val = b_vec.y; alog_val = alog_vec.y; dt_val = dt_vec.y;
    } else if (h_comp == 2) {
      a_val = a_vec.z; b_val = b_vec.z; alog_val = alog_vec.z; dt_val = dt_vec.z;
    }
    float ax = a_val + dt_val;
    float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
    float g = -exp(alog_val) * sp;
    float decay = exp(g);
    float beta = 1.0f / (1.0f + exp(-b_val));
    gate_sh = ucl::Init<float2>(decay, beta);
  }
  ucl::SyncThreads<WorkGroup, Local>();
  PHASE1_POST_SYNC_BLOCK

  float4 decay_vec = ucl::Init<float4>(gate_sh.x);
  float4 beta_factor = ucl::Init<float4>(gate_sh.y);
  float4 q_val = q_sh[lane];
  float4 k_val = k_sh[lane];
  KQ_SUM_BLOCK

  int k_base = lane * 4;
  float4 y0 = ucl::Init<float4>(0.0f);
  float4 y1 = ucl::Init<float4>(0.0f);
  float4 y2 = ucl::Init<float4>(0.0f);
  float4 y3 = ucl::Init<float4>(0.0f);
  float sg_sq = 0.0f;
  for (int j = 0; j < 4; ++j) {
    int v_slice = sg * 4 + j;
    float4 s0 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 0, h, v_slice)) * decay_vec;
    float4 s1 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 1, h, v_slice)) * decay_vec;
    float4 s2 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 2, h, v_slice)) * decay_vec;
    float4 s3 = ucl::Convert<float4>(
        args.recurrent_state_in.Read(k_base + 3, h, v_slice)) * decay_vec;

    float4 kv_mem = s0 * k_val.x + s1 * k_val.y + s2 * k_val.z + s3 * k_val.w;
    float4 sq_mem = s0 * q_val.x + s1 * q_val.y + s2 * q_val.z + s3 * q_val.w;
    KV_SQ_REDUCE_BLOCK

    float4 v_vec = v_sh[v_slice];
    float4 delta = (v_vec - kv_mem) * beta_factor;

    s0 += delta * k_val.x;
    s1 += delta * k_val.y;
    s2 += delta * k_val.z;
    s3 += delta * k_val.w;
    { args.recurrent_state_out::type lrt_sw = ucl::Convert<args.recurrent_state_out::type>(s0); args.recurrent_state_out.Write(lrt_sw, k_base + 0, h, v_slice); }
    { args.recurrent_state_out::type lrt_sw = ucl::Convert<args.recurrent_state_out::type>(s1); args.recurrent_state_out.Write(lrt_sw, k_base + 1, h, v_slice); }
    { args.recurrent_state_out::type lrt_sw = ucl::Convert<args.recurrent_state_out::type>(s2); args.recurrent_state_out.Write(lrt_sw, k_base + 2, h, v_slice); }
    { args.recurrent_state_out::type lrt_sw = ucl::Convert<args.recurrent_state_out::type>(s3); args.recurrent_state_out.Write(lrt_sw, k_base + 3, h, v_slice); }

    float4 y_j = sq_mem + delta * kq_sum;
    if (j == 0) { y0 = y_j; }
    else if (j == 1) { y1 = y_j; }
    else if (j == 2) { y2 = y_j; }
    else { y3 = y_j; }
    if (lane == 0) sg_sq += dot(y_j, y_j);
  }

  if (lane == 0) tg_sq[sg] = sg_sq;
  ucl::SyncThreads<WorkGroup, Local>();

  if (lane < 4) {
    float total_sq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]) +
                     (tg_sq[4] + tg_sq[5]) + (tg_sq[6] + tg_sq[7]);
    float inv_rms = rsqrt(total_sq * args.inv_v_dim + args.eps);
    int v_slice = sg * 4 + lane;
    int out_slice = h * 32 + v_slice;
    float4 y_val = y3;
    if (lane == 0) {
      y_val = y0;
    } else if (lane == 1) {
      y_val = y1;
    } else if (lane == 2) {
      y_val = y2;
    }
    float4 w = ucl::Convert<float4>(args.gated_norm.Read(0, 0, v_slice));
    float4 z_val = ucl::Convert<float4>(
        args.z.Read(0, batch_idx, args.z_offset_slices + out_slice));
    float4 gate_z = GATE_EXPR;
    float4 res = y_val * inv_rms * w * gate_z;
    { args.out_o::type lrt_wv = ucl::Convert<args.out_o::type>(res); args.out_o.Write(lrt_wv, 0, batch_idx, out_slice); }
  }
}
)");

  const absl::string_view phase1_store_wave = R"(if (sg == 0) {
      float q_sq = ucl::WaveSum(dot(act, act));
      q_sh[lane] = act * (rsqrt(q_sq + args.qk_eps) * args.q_scale);
    } else if (sg == 1) {
      float k_sq = ucl::WaveSum(dot(act, act));
      k_sh[lane] = act * rsqrt(k_sq + args.qk_eps);
    } else {
      v_sh[lane] = act;
    })";
  const absl::string_view phase1_store_local = R"(if (sg == 0) {
      q_sh[lane] = act;
      red4[tid] = ucl::Init<float4>(dot(act, act), 0.0f, 0.0f, 0.0f);
    } else if (sg == 1) {
      k_sh[lane] = act;
      red4[tid] = ucl::Init<float4>(dot(act, act), 0.0f, 0.0f, 0.0f);
    } else {
      v_sh[lane] = act;
    })";
  const absl::string_view phase1_post_sync_local = R"(
  for (int stride = 16; stride > 0; stride >>= 1) {
    if (sg < 2 && lane < stride) {
      red4[tid].x += red4[tid + stride].x;
    }
    ucl::SyncThreads<WorkGroup, Local>();
  }
  if (sg == 0) {
    q_sh[lane] *= rsqrt(red4[0].x + args.qk_eps) * args.q_scale;
  } else if (sg == 1) {
    k_sh[lane] *= rsqrt(red4[32].x + args.qk_eps);
  }
  ucl::SyncThreads<WorkGroup, Local>();)";
  const absl::string_view kq_sum_wave =
      "float kq_sum = ucl::WaveSum(dot(k_val, q_val));";
  const absl::string_view kq_sum_local =
      R"(red4[tid] = ucl::Init<float4>(dot(k_val, q_val), 0.0f, 0.0f, 0.0f);
  ucl::SyncThreads<WorkGroup, Local>();
  for (int stride = 16; stride > 0; stride >>= 1) {
    if (lane < stride) {
      red4[tid].x += red4[tid + stride].x;
    }
    ucl::SyncThreads<WorkGroup, Local>();
  }
  float kq_sum = red4[sg * 32].x;
  ucl::SyncThreads<WorkGroup, Local>();)";
  const absl::string_view kv_sq_reduce_wave = R"(kv_mem = ucl::Init<float4>(
        ucl::WaveSum(kv_mem.x), ucl::WaveSum(kv_mem.y),
        ucl::WaveSum(kv_mem.z), ucl::WaveSum(kv_mem.w));
    sq_mem = ucl::Init<float4>(
        ucl::WaveSum(sq_mem.x), ucl::WaveSum(sq_mem.y),
        ucl::WaveSum(sq_mem.z), ucl::WaveSum(sq_mem.w));)";
  const absl::string_view kv_sq_reduce_local = R"(red4[tid] = kv_mem;
    ucl::SyncThreads<WorkGroup, Local>();
    for (int stride = 16; stride > 0; stride >>= 1) {
      if (lane < stride) {
        red4[tid] += red4[tid + stride];
      }
      ucl::SyncThreads<WorkGroup, Local>();
    }
    kv_mem = red4[sg * 32];
    ucl::SyncThreads<WorkGroup, Local>();
    red4[tid] = sq_mem;
    ucl::SyncThreads<WorkGroup, Local>();
    for (int stride = 16; stride > 0; stride >>= 1) {
      if (lane < stride) {
        red4[tid] += red4[tid + stride];
      }
      ucl::SyncThreads<WorkGroup, Local>();
    }
    sq_mem = red4[sg * 32];
    ucl::SyncThreads<WorkGroup, Local>();)";

  absl::StrReplaceAll(
      {{"NON_WAVE_LOCAL_DECL", wave ? "" : "__local float4 red4[256];"},
       {"PHASE1_STORE_BLOCK", wave ? phase1_store_wave : phase1_store_local},
       {"PHASE1_POST_SYNC_BLOCK", wave ? "" : phase1_post_sync_local},
       {"KQ_SUM_BLOCK", wave ? kq_sum_wave : kq_sum_local},
       {"KV_SQ_REDUCE_BLOCK", wave ? kv_sq_reduce_wave : kv_sq_reduce_local},
       {"READ_B_EXPR", read_b_expr},
       {"GATE_EXPR", gate_expr},
       {"GQA_RATIO", absl::StrCat(gqa_ratio)},
       {"KERNEL_SIZE", absl::StrCat(kernel_size)},
       {"STATE_LEN", absl::StrCat(state_len)}},
      &code);
  if (wave) {
    ResolveWaveSimd(gpu_info, &code);
  }
  fused_op->code_ = std::move(code);

  std::vector<MlDriftTensorHandle> srcs = {qkv, conv_state_in, conv_filter, a};
  if (!fused_ab) srcs.push_back(b);
  srcs.push_back(a_log);
  srcs.push_back(dt_bias);
  srcs.push_back(state_in);
  srcs.push_back(z);
  srcs.push_back(gated_norm);
  ctx.gpu_model_builder->AddGpuOperation(
      srcs, {out_o, state_out, conv_state_out}, std::move(fused_op),
      "gdn_conv_recurrence_post_norm");
  return true;
}

absl::Status
OpMixin<GatedDeltaNetRecurrentOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const GatedDeltaNetRecurrentOperation& data,
                              op.As<GatedDeltaNetRecurrentOperation>());
  // With `conv_kernel_size > 0` input 0 is the pre-conv projection, and the
  // causal conv1d + SiLU runs in kernel 1 (see `GatedDeltaNetConvRecurrent`).
  const bool fused_conv = data.conv_kernel_size > 0;
  const bool capture_snapshots = data.capture_snapshots;
  if (capture_snapshots && !fused_conv) {
    return absl::InvalidArgumentError(
        "GatedDeltaNetRecurrent capture_snapshots requires conv_kernel_size > "
        "0.");
  }
  const size_t expected_inputs = fused_conv ? 10 : 8;
  const size_t expected_outputs = fused_conv ? (capture_snapshots ? 5 : 3) : 2;
  if (op.inputs.size() != expected_inputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("GatedDeltaNetRecurrent expects ", expected_inputs,
                     " inputs, got ", op.inputs.size()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  if (outputs.size() != expected_outputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("GatedDeltaNetRecurrent expects ", expected_outputs,
                     " outputs, got ", outputs.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(auto qkv, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto z, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto a, GetTensorHandle(ctx, op.inputs[2]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto b, GetTensorHandle(ctx, op.inputs[3]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto state_in,
                              GetTensorHandle(ctx, op.inputs[4]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto a_log, GetTensorHandle(ctx, op.inputs[5]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto dt_bias, GetTensorHandle(ctx, op.inputs[6]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto gated_norm,
                              GetTensorHandle(ctx, op.inputs[7]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out_o, GetTensorHandle(ctx, outputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto state_out, GetTensorHandle(ctx, outputs[1]));
  MlDriftTensorHandle conv_state_in;
  MlDriftTensorHandle conv_filter;
  MlDriftTensorHandle conv_state_out;
  MlDriftTensorHandle recurrent_snapshots_out;
  MlDriftTensorHandle conv_snapshots_out;
  if (fused_conv) {
    LRT_TENSOR_ASSIGN_OR_RETURN(conv_state_in,
                                GetTensorHandle(ctx, op.inputs[8]));
    LRT_TENSOR_ASSIGN_OR_RETURN(conv_filter,
                                GetTensorHandle(ctx, op.inputs[9]));
    LRT_TENSOR_ASSIGN_OR_RETURN(conv_state_out,
                                GetTensorHandle(ctx, outputs[2]));
    if (capture_snapshots) {
      LRT_TENSOR_ASSIGN_OR_RETURN(recurrent_snapshots_out,
                                  GetTensorHandle(ctx, outputs[3]));
      LRT_TENSOR_ASSIGN_OR_RETURN(conv_snapshots_out,
                                  GetTensorHandle(ctx, outputs[4]));
    }
  }

  const int num_k_heads = data.num_k_heads;
  const int num_v_heads = data.num_v_heads;
  const int k_dim = data.head_k_dim;
  const int v_dim = data.head_v_dim;
  if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads % num_k_heads != 0 ||
      k_dim <= 0 || k_dim % 4 != 0 || v_dim <= 0 || v_dim % 4 != 0) {
    return absl::InvalidArgumentError(
        "GatedDeltaNetRecurrent invalid head counts or dimensions.");
  }

  const auto qkv_shape = qkv.tensor_desc.GetBHWCShape();
  const int batch = state_in.tensor_desc.GetBHWCShape().b;
  const int seq_len = qkv_shape.w;
  const int k_slices = k_dim / 4;
  const int v_slices = v_dim / 4;
  const int k_offset_slices = num_k_heads * k_slices;
  const int v_offset_slices = 2 * k_offset_slices;
  const int conv_slices = 2 * num_k_heads * k_slices + num_v_heads * v_slices;
  const int value_slices = num_v_heads * v_slices;
  // Compare channel width as well as handle id: when `fused_conv` is false,
  // `qkv` is the post-conv output tensor rather than the fused projection, so
  // `z.id != qkv.id` even when `z` (and `a`/`b`) still come from
  // `qkvz`/`qkvzab`.
  const bool fused_qkvz =
      (z.id == qkv.id) || (z.tensor_desc.GetBHWCShape().c > value_slices * 4);
  const bool fused_ab = (a.id == b.id);
  const bool ab_in_qkv = (a.id == qkv.id) || (fused_qkvz && a.id == z.id);
  if (fused_ab && num_v_heads % 4 != 0) {
    // `b` follows `a` in the pre-fused input and has to start on a 4-channel
    // slice.
    return absl::InvalidArgumentError(absl::StrCat(
        "GatedDeltaNetRecurrent with fused a/b inputs needs num_v_heads % 4 "
        "== 0, got ",
        num_v_heads));
  }
  const int z_offset_slices = fused_qkvz ? conv_slices : 0;
  const int a_offset_slices = ab_in_qkv ? (conv_slices + value_slices) : 0;
  const int b_offset_slices =
      fused_ab ? (a_offset_slices + num_v_heads / 4) : 0;
  const ml_drift::DataType act_type = qkv.tensor_desc.GetDataType();
  if (capture_snapshots && (seq_len < 2 || data.conv_kernel_size < 2)) {
    return absl::InvalidArgumentError(
        "GatedDeltaNetRecurrent capture_snapshots requires seq_len >= 2 and "
        "conv_kernel_size >= 2.");
  }

  if (fused_conv &&
      TryAddFusedVerifyGdnConvRecurrencePostNorm(
          ctx, data, qkv, z, a, b, state_in, a_log, dt_bias, gated_norm,
          conv_state_in, conv_filter, out_o, state_out, conv_state_out,
          capture_snapshots ? &recurrent_snapshots_out : nullptr,
          capture_snapshots ? &conv_snapshots_out : nullptr, batch, seq_len,
          num_k_heads, num_v_heads, k_dim, v_dim, k_slices, v_slices, fused_ab,
          z_offset_slices, a_offset_slices, b_offset_slices)) {
    return CheckGpuOpOk(ctx, op);
  }

  if (fused_conv &&
      TryAddFusedDecodeGdnConvRecurrencePostNorm(
          ctx, data, qkv, z, a, b, state_in, a_log, dt_bias, gated_norm,
          conv_state_in, conv_filter, out_o, state_out, conv_state_out, batch,
          seq_len, num_k_heads, num_v_heads, k_dim, v_dim, k_slices, v_slices,
          fused_ab, z_offset_slices, a_offset_slices, b_offset_slices)) {
    return CheckGpuOpOk(ctx, op);
  }

  auto q_norm = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_k_heads, seq_len, k_dim), act_type);
  auto k_norm = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_k_heads, seq_len, k_dim), act_type);
  auto gates = ctx.gpu_model_builder->AddTensor(
      ml_drift::BHWC(batch, num_v_heads, seq_len, 4),
      ml_drift::DataType::kFloat32);
  const ::ml_drift::GpuInfo& gdn_gpu_info = ctx.gpu_model_builder->gpu_info();
  const char* fuse_post_norm_env = std::getenv("LRT_GDN_FUSE_DECODE_POST_NORM");
  const bool fuse_decode_post_norm =
      seq_len == 1 && k_slices == 32 && v_slices == 32 &&
      gdn_gpu_info.IsApiMetal() && !gdn_gpu_info.metal_info.is_simulator &&
      SupportsWave32Vec4Shuffle(gdn_gpu_info) &&
      (gdn_gpu_info.supported_wave_sizes.empty() ||
       gdn_gpu_info.IsWaveSizeEqualTo32()) &&
      ::ml_drift::IsValidWorkgroup(gdn_gpu_info, ::ml_drift::int3(256, 1, 1)) &&
      (fuse_post_norm_env == nullptr ||
       absl::string_view(fuse_post_norm_env) != "0");
  MlDriftTensorHandle attn_out;
  if (!fuse_decode_post_norm) {
    attn_out = ctx.gpu_model_builder->AddTensor(
        ml_drift::BHWC(batch, num_v_heads, seq_len, v_dim), act_type);
  }

  const std::string read_b_expr =
      fused_ab ? "args.a.Read(t, B, args.b_offset_slices + h_slice)"
               : "args.b.Read(t, B, h_slice)";
  std::vector<MlDriftTensorHandle> prep_src =
      fused_ab ? std::vector<MlDriftTensorHandle>{qkv, a, a_log, dt_bias}
               : std::vector<MlDriftTensorHandle>{qkv, a, b, a_log, dt_bias};

  // The value rows read by the recurrence: the `v` channels of the convolved
  // `qkv`, or the `v` tensor written by the fused conv kernel.
  MlDriftTensorHandle v_src = qkv;
  int v_src_offset_slices = v_offset_slices;

  // Kernel 1: Fused Q/K L2 normalization + `(decay, beta)` gate computation.
  if (fused_conv) {
    // Kernel 1 with the causal depthwise conv1d + SiLU of the pre-conv
    // projection in front: one 32-lane work group per (token, head) for the
    // q, k and v heads; the q / k groups L2-normalize the head, the v groups
    // compute the gates, and all of them roll `conv_state_out`.
    if (k_slices > 32 || v_slices > 32 || data.conv_kernel_size < 1) {
      return absl::InvalidArgumentError(
          "GatedDeltaNetRecurrent: the fused conv supports head dims <= 128.");
    }
    v_src = ctx.gpu_model_builder->AddTensor(
        ml_drift::BHWC(1, batch, seq_len, num_v_heads * v_dim), act_type);
    v_src_offset_slices = 0;
    // Tokens per work group: each lane convolves `tokens` consecutive tokens
    // of its channel slice from one register window of tokens + state_len
    // rows, so neighbouring tokens share their input rows instead of
    // re-reading them from memory.
    const int tokens = TokensPerGdnWorkGroup(seq_len);
    const int state_len = data.conv_kernel_size - 1;
    const ::ml_drift::GpuInfo& gpu_info = ctx.gpu_model_builder->gpu_info();
    // WebGPU caps storage buffers per shader stage; when the fused conv + gate
    // kernel exceeds it, compute the GDN gates in a separate dispatch. Sources:
    // qkv, conv_state_in, conv_filter, a, [b,] a_log, dt_bias; destinations:
    // q_norm, k_norm, v_out, gates, conv_state_out.
    const int conv_total_buffers = (fused_ab ? 6 : 7) + 5;
    // On texture-backed activations the 5 destinations are storage textures,
    // which WebGPU caps per stage too (spec minimum 4).
    int conv_storage_textures = 0;
    for (const MlDriftTensorHandle* t :
         {&q_norm, &k_norm, &v_src, &gates, &conv_state_out}) {
      if (t->tensor_desc.GetStorageType() !=
              ml_drift::TensorStorageType::kBuffer &&
          t->tensor_desc.GetStorageType() !=
              ml_drift::TensorStorageType::kImageBuffer) {
        ++conv_storage_textures;
      }
    }
    const int max_storage_textures = std::max<int>(
        4, static_cast<int>(
               gpu_info.webgpu_info.max_storage_textures_per_shader_stage));
    const bool split_gates =
        ExceedsWebGpuStorageBufferLimit(gpu_info, conv_total_buffers) ||
        (gpu_info.IsApiWebGpu() &&
         conv_storage_textures > max_storage_textures);
    auto conv_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(32 * ml_drift::DivideRoundUp(seq_len, tokens) * batch,
                         2 * num_k_heads + num_v_heads, 1),
        ::ml_drift::int3(32, 1, 1));
    conv_op->AddSrcTensor("qkv", qkv.tensor_desc);
    conv_op->AddSrcTensor("conv_state_in", conv_state_in.tensor_desc);
    conv_op->AddSrcTensor("conv_filter", conv_filter.tensor_desc);
    if (!split_gates) {
      conv_op->AddSrcTensor("a", a.tensor_desc);
      if (!fused_ab) {
        conv_op->AddSrcTensor("b", b.tensor_desc);
      }
      conv_op->AddSrcTensor("a_log", a_log.tensor_desc);
      conv_op->AddSrcTensor("dt_bias", dt_bias.tensor_desc);
    }
    conv_op->AddDstTensor("q_norm", q_norm.tensor_desc);
    conv_op->AddDstTensor("k_norm", k_norm.tensor_desc);
    conv_op->AddDstTensor("v_out", v_src.tensor_desc);
    if (!split_gates) {
      conv_op->AddDstTensor("gates", gates.tensor_desc);
    }
    conv_op->AddDstTensor("conv_state_out", conv_state_out.tensor_desc);
    conv_op->args_.AddInt("num_k_heads", num_k_heads);
    conv_op->args_.AddInt("k_slices", k_slices);
    conv_op->args_.AddInt("v_slices", v_slices);
    conv_op->args_.AddInt("seq_len", seq_len);
    if (!split_gates) {
      conv_op->args_.AddInt("a_offset_slices", a_offset_slices);
      conv_op->args_.AddInt("b_offset_slices", b_offset_slices);
    }
    conv_op->args_.AddFloat("q_scale",
                            1.0f / std::sqrt(static_cast<float>(k_dim)));
    conv_op->args_.AddFloat("eps", 1e-6f);
    std::string conv_code = R"(WAVE_PRAGMA
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int t0 = (group_x / args.q_norm.Batch()) * TOKENS;
  int B = group_x % args.q_norm.Batch();
  int head = ucl::GetGroupId<1>();
  int s = ucl::GetLocalId<0>();
  args.q_norm.SetBatchRef(B);
  args.k_norm.SetBatchRef(B);

  LOCAL_DECL
  int qk_heads = 2 * args.num_k_heads;
  bool is_qk = head < qk_heads;
  int head_slices = is_qk ? args.k_slices : args.v_slices;
  int ch = is_qk ? head * args.k_slices + s
                 : qk_heads * args.k_slices + (head - qk_heads) * args.v_slices + s;
  // Named `is_active` because `active` is a reserved keyword in WGSL.
  bool is_active = s < head_slices;

  // Rows t0 - STATE_LEN .. t0 + TOKENS - 1 of [conv_state_in; qkv].
  float4 x[WIN_LEN];
  float4 acc[TOKENS];
  for (int j = 0; j < TOKENS; ++j) {
    acc[j] = ucl::Init<float4>(0.0f);
  }
  if (is_active) {
    for (int i = 0; i < WIN_LEN; ++i) {
      int pos = t0 - STATE_LEN + i;
      if (pos < 0) {
        x[i] = ucl::Convert<float4>(args.conv_state_in.Read(pos + STATE_LEN, B, ch));
      } else if (pos < args.seq_len) {
        x[i] = ucl::Convert<float4>(args.qkv.Read(pos, B, ch));
      } else {
        x[i] = ucl::Init<float4>(0.0f);
      }
    }
    float4 w[KERNEL_SIZE];
    for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
      w[tap] = ucl::Convert<float4>(args.conv_filter.Read(tap, 0, ch));
    }
    for (int j = 0; j < TOKENS; ++j) {
      float4 sum = ucl::Init<float4>(0.0f);
      for (int tap = 0; tap < KERNEL_SIZE; ++tap) {
        sum += x[j + tap] * w[tap];
      }
      acc[j] = sum / (ucl::Init<float4>(1.0f) + exp(-sum));
    }

    // `conv_state_out` = the last STATE_LEN rows of [conv_state_in; qkv].
    if (args.seq_len >= STATE_LEN) {
      for (int j = 0; j < TOKENS; ++j) {
        int pos = t0 + j;
        int row = pos - (args.seq_len - STATE_LEN);
        if (row >= 0 && pos < args.seq_len) {
          args.conv_state_out.Write(
              ucl::Convert<args.conv_state_out::type>(x[j + STATE_LEN]), row, B, ch);
        }
      }
    } else if (t0 == 0) {
      for (int row = 0; row < STATE_LEN; ++row) {
        int pos = args.seq_len - STATE_LEN + row;
        float4 r;
        if (pos < 0) {
          r = ucl::Convert<float4>(args.conv_state_in.Read(pos + STATE_LEN, B, ch));
        } else {
          r = ucl::Convert<float4>(args.qkv.Read(pos, B, ch));
        }
        args.conv_state_out.Write(ucl::Convert<args.conv_state_out::type>(r), row, B, ch);
      }
    }
  }

  if (is_qk) {
    float sum_sq[TOKENS];
    QK_SUM_SQ
    if (is_active) {
      bool is_q = head < args.num_k_heads;
      float scale = is_q ? args.q_scale : 1.0f;
      for (int j = 0; j < TOKENS; ++j) {
        int t = t0 + j;
        if (t >= args.seq_len) break;
        float4 r = acc[j] * (rsqrt(sum_sq[j] + args.eps) * scale);
        if (is_q) {
          { args.q_norm::type lrt_wv = ucl::Convert<args.q_norm::type>(r); args.q_norm.Write(lrt_wv, t, head, s); }
        } else {
          args.k_norm.Write(ucl::Convert<args.k_norm::type>(r), t, head - args.num_k_heads, s);
        }
      }
    }
    return;
  }

  int h_v = head - qk_heads;
  if (is_active) {
    for (int j = 0; j < TOKENS; ++j) {
      int t = t0 + j;
      if (t >= args.seq_len) break;
      args.v_out.Write(ucl::Convert<args.v_out::type>(acc[j]), t, B, h_v * args.v_slices + s);
    }
  }
  GATE_COMPUTE_BLOCK
}
)";
    const std::string gate_compute_block = R"(args.gates.SetBatchRef(B);
  // Lane j computes the (decay, beta) gates of token t0 + j.
  int t = t0 + s;
  if (s < TOKENS && t < args.seq_len) {
    int h_slice = h_v / 4;
    int h_comp = h_v % 4;
    float4 a_vec = ucl::Convert<float4>(args.a.Read(t, B, args.a_offset_slices + h_slice));
    float4 b_vec = ucl::Convert<float4>(READ_B_EXPR);
    float4 alog_vec = ucl::Convert<float4>(args.a_log.Read(0, 0, h_slice));
    float4 dt_vec = ucl::Convert<float4>(args.dt_bias.Read(0, 0, h_slice));
    float a_val = a_vec.w;
    float b_val = b_vec.w;
    float alog_val = alog_vec.w;
    float dt_val = dt_vec.w;
    if (h_comp == 0) {
      a_val = a_vec.x; b_val = b_vec.x; alog_val = alog_vec.x; dt_val = dt_vec.x;
    } else if (h_comp == 1) {
      a_val = a_vec.y; b_val = b_vec.y; alog_val = alog_vec.y; dt_val = dt_vec.y;
    } else if (h_comp == 2) {
      a_val = a_vec.z; b_val = b_vec.z; alog_val = alog_vec.z; dt_val = dt_vec.z;
    }

    float ax = a_val + dt_val;
    float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
    float g = -exp(alog_val) * sp;
    float decay = exp(g);
    float beta = 1.0f / (1.0f + exp(-b_val));
    float4 gate_out = ucl::Init<float4>(decay, beta, 0.0f, 0.0f);
    args.gates.Write(ucl::Convert<args.gates::type>(gate_out), t, h_v, 0);
  })";
    const bool wave = UseWaveReduce32(gpu_info);
    absl::StrReplaceAll(
        {{"WAVE_PRAGMA",
          wave ? "#pragma OPENCL EXTENSION ucl_wave_simd: enable" : ""},
         {"LOCAL_DECL",
          wave ? ""
               : absl::StrCat("__local float shared_sq[", tokens * 32, "];")},
         {"QK_SUM_SQ",
          WorkGroupSums32(wave, "is_active ? dot(acc[j], acc[j]) : 0.0f",
                          "sum_sq", "shared_sq", "s")},
         {"GATE_COMPUTE_BLOCK", split_gates ? "" : gate_compute_block}},
        &conv_code);
    absl::StrReplaceAll({{"READ_B_EXPR", read_b_expr},
                         {"WIN_LEN", absl::StrCat(tokens + state_len)},
                         {"TOKENS", absl::StrCat(tokens)},
                         {"KERNEL_SIZE", absl::StrCat(data.conv_kernel_size)},
                         {"STATE_LEN", absl::StrCat(state_len)}},
                        &conv_code);
    if (wave) {
      ResolveWaveSimd(gpu_info, &conv_code);
    }
    conv_op->code_ = std::move(conv_code);
    std::vector<MlDriftTensorHandle> conv_src = {qkv, conv_state_in,
                                                 conv_filter};
    std::vector<MlDriftTensorHandle> conv_dst = {q_norm, k_norm, v_src};
    if (!split_gates) {
      conv_src.push_back(a);
      if (!fused_ab) conv_src.push_back(b);
      conv_src.push_back(a_log);
      conv_src.push_back(dt_bias);
      conv_dst.push_back(gates);
    }
    conv_dst.push_back(conv_state_out);
    ctx.gpu_model_builder->AddGpuOperation(
        conv_src, conv_dst, std::move(conv_op), "gdn_conv_prep_qk_gates");
    if (split_gates) {
      // One (token, value head) per thread; up to 32 heads per work group.
      auto gates_op = std::make_unique<FixedWorkgroupOp>(
          ::ml_drift::int3(seq_len * batch, num_v_heads, 1),
          ::ml_drift::int3(1, std::min(num_v_heads, 32), 1));
      gates_op->AddSrcTensor("a", a.tensor_desc);
      if (!fused_ab) {
        gates_op->AddSrcTensor("b", b.tensor_desc);
      }
      gates_op->AddSrcTensor("a_log", a_log.tensor_desc);
      gates_op->AddSrcTensor("dt_bias", dt_bias.tensor_desc);
      gates_op->AddDstTensor("gates", gates.tensor_desc);
      gates_op->args_.AddInt("a_offset_slices", a_offset_slices);
      gates_op->args_.AddInt("b_offset_slices", b_offset_slices);
      std::string gates_code = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.gates.Batch();
  int B = linear_xb % args.gates.Batch();
  int h_v = ucl::GetGlobalId<1>();
  if (t >= args.gates.Width() || h_v >= args.gates.Height()) {
    return;
  }
  args.gates.SetBatchRef(B);
  int h_slice = h_v / 4;
  int h_comp = h_v % 4;
  float4 a_vec = ucl::Convert<float4>(args.a.Read(t, B, args.a_offset_slices + h_slice));
  float4 b_vec = ucl::Convert<float4>(READ_B_EXPR);
  float4 alog_vec = ucl::Convert<float4>(args.a_log.Read(0, 0, h_slice));
  float4 dt_vec = ucl::Convert<float4>(args.dt_bias.Read(0, 0, h_slice));
  float a_val = a_vec.w;
  float b_val = b_vec.w;
  float alog_val = alog_vec.w;
  float dt_val = dt_vec.w;
  if (h_comp == 0) {
    a_val = a_vec.x; b_val = b_vec.x; alog_val = alog_vec.x; dt_val = dt_vec.x;
  } else if (h_comp == 1) {
    a_val = a_vec.y; b_val = b_vec.y; alog_val = alog_vec.y; dt_val = dt_vec.y;
  } else if (h_comp == 2) {
    a_val = a_vec.z; b_val = b_vec.z; alog_val = alog_vec.z; dt_val = dt_vec.z;
  }
  float ax = a_val + dt_val;
  float sp = (ax > 20.0f) ? ax : log(1.0f + exp(ax));
  float g = -exp(alog_val) * sp;
  float decay = exp(g);
  float beta = 1.0f / (1.0f + exp(-b_val));
  float4 gate_out = ucl::Init<float4>(decay, beta, 0.0f, 0.0f);
  args.gates::type lrt_wv = ucl::Convert<args.gates::type>(gate_out);
  args.gates.Write(lrt_wv, t, h_v, 0);
}
)";
      absl::StrReplaceAll({{"READ_B_EXPR", read_b_expr}}, &gates_code);
      gates_op->code_ = std::move(gates_code);
      std::vector<MlDriftTensorHandle> gates_src =
          fused_ab ? std::vector<MlDriftTensorHandle>{a, a_log, dt_bias}
                   : std::vector<MlDriftTensorHandle>{a, b, a_log, dt_bias};
      ctx.gpu_model_builder->AddGpuOperation(
          gates_src, {gates}, std::move(gates_op), "gdn_prep_gates_only");
    }
  } else if (k_slices == 32) {
    auto prep_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(32 * seq_len * batch, num_v_heads, 1),
        ::ml_drift::int3(32, 1, 1));
    prep_op->AddSrcTensor("qkv", qkv.tensor_desc);
    prep_op->AddSrcTensor("a", a.tensor_desc);
    if (!fused_ab) {
      prep_op->AddSrcTensor("b", b.tensor_desc);
    }
    prep_op->AddSrcTensor("a_log", a_log.tensor_desc);
    prep_op->AddSrcTensor("dt_bias", dt_bias.tensor_desc);
    prep_op->AddDstTensor("q_norm", q_norm.tensor_desc);
    prep_op->AddDstTensor("k_norm", k_norm.tensor_desc);
    prep_op->AddDstTensor("gates", gates.tensor_desc);
    prep_op->args_.AddInt("num_k_heads", num_k_heads);
    prep_op->args_.AddInt("k_offset_slices", k_offset_slices);
    prep_op->args_.AddInt("a_offset_slices", a_offset_slices);
    prep_op->args_.AddInt("b_offset_slices", b_offset_slices);
    prep_op->args_.AddFloat("q_scale",
                            1.0f / std::sqrt(static_cast<float>(k_dim)));
    prep_op->args_.AddFloat("eps", 1e-6f);
    std::string prep_code = R"(
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int t = group_x / args.gates.Batch();
  int B = group_x % args.gates.Batch();
  int h_v = ucl::GetGroupId<1>();
  int s = ucl::GetLocalId<0>();
  args.q_norm.SetBatchRef(B);
  args.k_norm.SetBatchRef(B);
  args.gates.SetBatchRef(B);

  __local float2 shared_qk[32];
  if (h_v < args.num_k_heads) {
    int q_base = h_v * 32;
    int k_base = args.k_offset_slices + h_v * 32;
    float4 q_v = ucl::Convert<float4>(args.qkv.Read(t, B, q_base + s));
    float4 k_v = ucl::Convert<float4>(args.qkv.Read(t, B, k_base + s));
    shared_qk[s] = ucl::Init<float2>(dot(q_v, q_v), dot(k_v, k_v));
    ucl::SyncThreads<WorkGroup, Local>();
    if (s < 8) {
      shared_qk[s] += shared_qk[s + 8] + shared_qk[s + 16] + shared_qk[s + 24];
    }
    ucl::SyncThreads<WorkGroup, Local>();
    float2 qk_sum = shared_qk[0] + shared_qk[1] + shared_qk[2] + shared_qk[3] +
                    shared_qk[4] + shared_qk[5] + shared_qk[6] + shared_qk[7];
    float q_inv = rsqrt(qk_sum.x + args.eps) * args.q_scale;
    float k_inv = rsqrt(qk_sum.y + args.eps);
    { args.q_norm::type lrt_wv = ucl::Convert<args.q_norm::type>(q_v * q_inv); args.q_norm.Write(lrt_wv, t, h_v, s); }
    args.k_norm.Write(ucl::Convert<args.k_norm::type>(k_v * k_inv), t, h_v, s);
  }

  if (s == 0) {
    int h_slice = h_v / 4;
    int h_comp = h_v % 4;
    float4 a_vec = ucl::Convert<float4>(args.a.Read(t, B, args.a_offset_slices + h_slice));
    float4 b_vec = ucl::Convert<float4>(READ_B_EXPR);
    float4 alog_vec = ucl::Convert<float4>(args.a_log.Read(0, 0, h_slice));
    float4 dt_vec = ucl::Convert<float4>(args.dt_bias.Read(0, 0, h_slice));
    float a_val = a_vec.w;
    float b_val = b_vec.w;
    float alog_val = alog_vec.w;
    float dt_val = dt_vec.w;
    if (h_comp == 0) {
      a_val = a_vec.x; b_val = b_vec.x; alog_val = alog_vec.x; dt_val = dt_vec.x;
    } else if (h_comp == 1) {
      a_val = a_vec.y; b_val = b_vec.y; alog_val = alog_vec.y; dt_val = dt_vec.y;
    } else if (h_comp == 2) {
      a_val = a_vec.z; b_val = b_vec.z; alog_val = alog_vec.z; dt_val = dt_vec.z;
    }

    float x = a_val + dt_val;
    float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    float g = -exp(alog_val) * sp;
    float decay = exp(g);
    float beta = 1.0f / (1.0f + exp(-b_val));
    float4 gate_out = ucl::Init<float4>(decay, beta, 0.0f, 0.0f);
    args.gates.Write(ucl::Convert<args.gates::type>(gate_out), t, h_v, 0);
  }
}
)";
    absl::StrReplaceAll({{"READ_B_EXPR", read_b_expr}}, &prep_code);
    prep_op->code_ = std::move(prep_code);
    ctx.gpu_model_builder->AddGpuOperation(
        prep_src, {q_norm, k_norm, gates},
        std::move(prep_op), "gdn_prep_qk_gates");
  } else {
    auto prep_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len * batch, num_v_heads, 1),
        ::ml_drift::int3(1, 1, 1));
    prep_op->AddSrcTensor("qkv", qkv.tensor_desc);
    prep_op->AddSrcTensor("a", a.tensor_desc);
    if (!fused_ab) {
      prep_op->AddSrcTensor("b", b.tensor_desc);
    }
    prep_op->AddSrcTensor("a_log", a_log.tensor_desc);
    prep_op->AddSrcTensor("dt_bias", dt_bias.tensor_desc);
    prep_op->AddDstTensor("q_norm", q_norm.tensor_desc);
    prep_op->AddDstTensor("k_norm", k_norm.tensor_desc);
    prep_op->AddDstTensor("gates", gates.tensor_desc);
    prep_op->args_.AddInt("num_k_heads", num_k_heads);
    prep_op->args_.AddInt("k_slices", k_slices);
    prep_op->args_.AddInt("k_offset_slices", k_offset_slices);
    prep_op->args_.AddInt("a_offset_slices", a_offset_slices);
    prep_op->args_.AddInt("b_offset_slices", b_offset_slices);
    prep_op->args_.AddFloat("q_scale",
                            1.0f / std::sqrt(static_cast<float>(k_dim)));
    prep_op->args_.AddFloat("eps", 1e-6f);
    std::string prep_code = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.gates.Batch();
  int B = linear_xb % args.gates.Batch();
  int h_v = ucl::GetGlobalId<1>();
  if (t >= args.gates.Width() || h_v >= args.gates.Height()) {
    return;
  }
  args.q_norm.SetBatchRef(B);
  args.k_norm.SetBatchRef(B);
  args.gates.SetBatchRef(B);

  if (h_v < args.num_k_heads) {
    int q_base = h_v * args.k_slices;
    int k_base = args.k_offset_slices + h_v * args.k_slices;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (int s = 0; s < args.k_slices; ++s) {
      float4 q_v = ucl::Convert<float4>(args.qkv.Read(t, B, q_base + s));
      float4 k_v = ucl::Convert<float4>(args.qkv.Read(t, B, k_base + s));
      q_sum += dot(q_v, q_v);
      k_sum += dot(k_v, k_v);
    }
    float q_inv = rsqrt(q_sum + args.eps) * args.q_scale;
    float k_inv = rsqrt(k_sum + args.eps);
    for (int s = 0; s < args.k_slices; ++s) {
      float4 q_v = ucl::Convert<float4>(args.qkv.Read(t, B, q_base + s)) * q_inv;
      float4 k_v = ucl::Convert<float4>(args.qkv.Read(t, B, k_base + s)) * k_inv;
      { args.q_norm::type lrt_wv = ucl::Convert<args.q_norm::type>(q_v); args.q_norm.Write(lrt_wv, t, h_v, s); }
      args.k_norm.Write(ucl::Convert<args.k_norm::type>(k_v), t, h_v, s);
    }
  }

  int h_slice = h_v / 4;
  int h_comp = h_v % 4;
  float4 a_vec = ucl::Convert<float4>(args.a.Read(t, B, args.a_offset_slices + h_slice));
  float4 b_vec = ucl::Convert<float4>(READ_B_EXPR);
  float4 alog_vec = ucl::Convert<float4>(args.a_log.Read(0, 0, h_slice));
  float4 dt_vec = ucl::Convert<float4>(args.dt_bias.Read(0, 0, h_slice));
  float a_val = a_vec.w;
  float b_val = b_vec.w;
  float alog_val = alog_vec.w;
  float dt_val = dt_vec.w;
  if (h_comp == 0) {
    a_val = a_vec.x; b_val = b_vec.x; alog_val = alog_vec.x; dt_val = dt_vec.x;
  } else if (h_comp == 1) {
    a_val = a_vec.y; b_val = b_vec.y; alog_val = alog_vec.y; dt_val = dt_vec.y;
  } else if (h_comp == 2) {
    a_val = a_vec.z; b_val = b_vec.z; alog_val = alog_vec.z; dt_val = dt_vec.z;
  }

  float x = a_val + dt_val;
  float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
  float g = -exp(alog_val) * sp;
  float decay = exp(g);
  float beta = 1.0f / (1.0f + exp(-b_val));
  float4 gate_out = ucl::Init<float4>(decay, beta, 0.0f, 0.0f);
  args.gates.Write(ucl::Convert<args.gates::type>(gate_out), t, h_v, 0);
}
)";
    absl::StrReplaceAll({{"READ_B_EXPR", read_b_expr}}, &prep_code);
    prep_op->code_ = std::move(prep_code);
    ctx.gpu_model_builder->AddGpuOperation(
        prep_src, {q_norm, k_norm, gates},
        std::move(prep_op), "gdn_prep_qk_gates");
  }

  // Kernel 2 + 3: On Apple Metal Wave32 decode (`seq_len == 1`, `k_slices ==
  // 32`, `v_slices == 32`), fuse `gdn_recurrence` + `gdn_post_rmsnorm_gate`
  // into a single 256-thread (8-SG/head, 4 v_slices/SG) kernel, reusing
  // `q/k/gates` 4x and eliminating 30 serial dispatches + 30 `attn_out` buffers
  // per token.
  constexpr absl::string_view kSigmoidGateScalar =
      "ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + exp(-z_val))";
  constexpr absl::string_view kSiluGateScalar =
      "z_val / (ucl::Init<float4>(1.0f) + exp(-z_val))";
  const absl::string_view gate_expr_scalar =
      data.sigmoid_output_gate ? kSigmoidGateScalar : kSiluGateScalar;
  if (fuse_decode_post_norm) {
    const int gqa_ratio = num_v_heads / num_k_heads;
    auto fused_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(256, num_v_heads, batch), ::ml_drift::int3(256, 1, 1));
    fused_op->AddSrcTensor("q_t", q_norm.tensor_desc);
    fused_op->AddSrcTensor("k_t", k_norm.tensor_desc);
    fused_op->AddSrcTensor("qkv", v_src.tensor_desc);
    fused_op->AddSrcTensor("gates", gates.tensor_desc);
    fused_op->AddSrcTensor("recurrent_state_in", state_in.tensor_desc);
    fused_op->AddSrcTensor("z", z.tensor_desc);
    fused_op->AddSrcTensor("gated_norm", gated_norm.tensor_desc);
    fused_op->AddDstTensor("out_o", out_o.tensor_desc);
    fused_op->AddDstTensor("recurrent_state_out", state_out.tensor_desc);
    fused_op->args_.AddInt("z_offset_slices", z_offset_slices);
    fused_op->args_.AddFloat("inv_v_dim", 1.0f / static_cast<float>(v_dim));
    fused_op->args_.AddFloat("eps", data.rms_norm_eps);
    std::string fcode = absl::StrCat(R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int h = ucl::GetGroupId<1>();
  int h_k = h / )",
                                     gqa_ratio, R"(;
  int b = ucl::GetGroupId<2>();
  args.q_t.SetBatchRef(b);
  args.k_t.SetBatchRef(b);
  args.gates.SetBatchRef(b);
  args.recurrent_state_in.SetBatchRef(b);
  args.recurrent_state_out.SetBatchRef(b);

  float4 gate_vec = ucl::Convert<float4>(args.gates.Read(0, h, 0));
  float4 decay_vec = float4(gate_vec.x);
  float4 beta_factor = float4(gate_vec.y);
  float4 k_val = ucl::Convert<float4>(args.k_t.Read(0, h_k, lane));
  float4 q_val = ucl::Convert<float4>(args.q_t.Read(0, h_k, lane));
  float kq_sum = simd_sum(dot(k_val, q_val));

  int k_base = lane * 4;
  int v_base_qkv = )",
                                     v_src_offset_slices, R"( + h * 32;
  float4 y0, y1, y2, y3;
  float sg_sq = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int v_slice = sg * 4 + j;
    float4 s0 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 0, h, v_slice)) * decay_vec;
    float4 s1 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 1, h, v_slice)) * decay_vec;
    float4 s2 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 2, h, v_slice)) * decay_vec;
    float4 s3 = ucl::Convert<float4>(args.recurrent_state_in.Read(k_base + 3, h, v_slice)) * decay_vec;

    float4 kv_mem = s0 * k_val.x + s1 * k_val.y + s2 * k_val.z + s3 * k_val.w;
    float4 sq_mem = s0 * q_val.x + s1 * q_val.y + s2 * q_val.z + s3 * q_val.w;
    kv_mem = float4(simd_sum(kv_mem.x), simd_sum(kv_mem.y), simd_sum(kv_mem.z), simd_sum(kv_mem.w));
    sq_mem = float4(simd_sum(sq_mem.x), simd_sum(sq_mem.y), simd_sum(sq_mem.z), simd_sum(sq_mem.w));

    float4 v_vec = ucl::Convert<float4>(args.qkv.Read(0, b, v_base_qkv + v_slice));
    float4 delta = (v_vec - kv_mem) * beta_factor;

    s0 += delta * k_val.x;
    s1 += delta * k_val.y;
    s2 += delta * k_val.z;
    s3 += delta * k_val.w;
    { args.recurrent_state_out::type lrt_wv = ucl::Convert<args.recurrent_state_out::type>(s0); args.recurrent_state_out.Write(lrt_wv, k_base + 0, h, v_slice); }
    { args.recurrent_state_out::type lrt_wv = ucl::Convert<args.recurrent_state_out::type>(s1); args.recurrent_state_out.Write(lrt_wv, k_base + 1, h, v_slice); }
    { args.recurrent_state_out::type lrt_wv = ucl::Convert<args.recurrent_state_out::type>(s2); args.recurrent_state_out.Write(lrt_wv, k_base + 2, h, v_slice); }
    { args.recurrent_state_out::type lrt_wv = ucl::Convert<args.recurrent_state_out::type>(s3); args.recurrent_state_out.Write(lrt_wv, k_base + 3, h, v_slice); }

    float4 y_j = sq_mem + delta * kq_sum;
    if (j == 0) y0 = y_j;
    else if (j == 1) y1 = y_j;
    else if (j == 2) y2 = y_j;
    else y3 = y_j;
    if (lane == 0) sg_sq += dot(y_j, y_j);
  }

  threadgroup float tg_sq[8];
  if (lane == 0) tg_sq[sg] = sg_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane < 4) {
    float total_sq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]) +
                     (tg_sq[4] + tg_sq[5]) + (tg_sq[6] + tg_sq[7]);
    float inv_rms = rsqrt(total_sq * args.inv_v_dim + args.eps);
    int v_slice = sg * 4 + lane;
    int out_slice = h * 32 + v_slice;
    float4 y_val = (lane == 0) ? y0 : ((lane == 1) ? y1 : ((lane == 2) ? y2 : y3));
    float4 w = ucl::Convert<float4>(args.gated_norm.Read(0, 0, v_slice));
    float4 z_val = ucl::Convert<float4>(args.z.Read(0, b, args.z_offset_slices + out_slice));
    float4 gate_z = )",
                                     gate_expr_scalar, R"(;
    float4 res = y_val * inv_rms * w * gate_z;
    { args.out_o::type lrt_wv = ucl::Convert<args.out_o::type>(res); args.out_o.Write(lrt_wv, 0, b, out_slice); }
  }
}
)");
    fused_op->code_ = std::move(fcode);
    ctx.gpu_model_builder->AddGpuOperation(
        {q_norm, k_norm, v_src, gates, state_in, z, gated_norm},
        {out_o, state_out}, std::move(fused_op),
        "gdn_recurrence_post_norm_fused");
    return CheckGpuOpOk(ctx, op);
  }

  // Kernel 2: the recurrence, reading `v` directly from `v_src`. Long prefills
  // use the chunked form (`gdn_chunk_prep` + `gdn_chunk_scan`); decode and
  // short prefills the sequential scan keeping `recurrent_state` in registers.
  if (capture_snapshots) {
    AddGdnConvSnapshots(ctx, qkv, conv_state_in, conv_snapshots_out, batch,
                        seq_len, data.conv_kernel_size - 1, conv_slices);
  }
  AddGdnRecurrence(ctx, q_norm, k_norm, v_src, gates, state_in, attn_out,
                   state_out, v_src_offset_slices,
                   capture_snapshots ? &recurrent_snapshots_out : nullptr);

  // Kernel 3: Fused per-head RMSNorm + SiLU(z) / sigmoid(z) gate + layout merge
  // to `[B, T, H_v * D_v]`.
  constexpr absl::string_view kSigmoidGateVec =
      "ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + exp(-z_val[j]))";
  constexpr absl::string_view kSiluGateVec =
      "z_val[j] / (ucl::Init<float4>(1.0f) + exp(-z_val[j]))";
  const absl::string_view gate_expr_vec =
      data.sigmoid_output_gate ? kSigmoidGateVec : kSiluGateVec;
  if (v_slices == 32) {
    const int tokens = TokensPerGdnWorkGroup(seq_len);
    auto post_norm_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(32 * ml_drift::DivideRoundUp(seq_len, tokens) * batch,
                         num_v_heads, 1),
        ::ml_drift::int3(32, 1, 1));
    post_norm_op->AddSrcTensor("attn_out", attn_out.tensor_desc);
    post_norm_op->AddSrcTensor("z", z.tensor_desc);
    post_norm_op->AddSrcTensor("gated_norm", gated_norm.tensor_desc);
    post_norm_op->AddDstTensor("out_o", out_o.tensor_desc);
    post_norm_op->args_.AddInt("z_offset_slices", z_offset_slices);
    post_norm_op->args_.AddInt("seq_len", seq_len);
    post_norm_op->args_.AddFloat("inv_v_dim", 1.0f / static_cast<float>(v_dim));
    post_norm_op->args_.AddFloat("eps", data.rms_norm_eps);
    // Each lane handles one slice of `tokens` consecutive tokens; all loads
    // are issued before the reductions.
    std::string post_code = R"(WAVE_PRAGMA
MAIN_FUNCTION($0) {
  int group_x = ucl::GetGroupId<0>();
  int t0 = (group_x / args.attn_out.Batch()) * TOKENS;
  int B = group_x % args.attn_out.Batch();
  int h_v = ucl::GetGroupId<1>();
  int s = ucl::GetLocalId<0>();
  args.attn_out.SetBatchRef(B);

  LOCAL_DECL
  int out_slice = h_v * 32 + s;
  float4 w = ucl::Convert<float4>(args.gated_norm.Read(0, 0, s));
  float4 v[TOKENS];
  float4 z_val[TOKENS];
  for (int j = 0; j < TOKENS; ++j) {
    int t = min(t0 + j, args.seq_len - 1);
    v[j] = ucl::Convert<float4>(args.attn_out.Read(t, h_v, s));
    z_val[j] = ucl::Convert<float4>(args.z.Read(t, B, args.z_offset_slices + out_slice));
  }
  float sum_sq[TOKENS];
  SUM_SQ
  for (int j = 0; j < TOKENS; ++j) {
    int t = t0 + j;
    if (t >= args.seq_len) break;
    float inv_rms = rsqrt(sum_sq[j] * args.inv_v_dim + args.eps);
    float4 gate_z = GATE_EXPR;
    float4 res = v[j] * inv_rms * w * gate_z;
    { args.out_o::type lrt_wv = ucl::Convert<args.out_o::type>(res); args.out_o.Write(lrt_wv, t, B, out_slice); }
  }
}
)";
    const bool wave = UseWaveReduce32(ctx.gpu_model_builder->gpu_info());
    absl::StrReplaceAll(
        {{"WAVE_PRAGMA",
          wave ? "#pragma OPENCL EXTENSION ucl_wave_simd: enable" : ""},
         {"LOCAL_DECL",
          wave ? ""
               : absl::StrCat("__local float shared_sq[", tokens * 32, "];")},
         {"SUM_SQ", WorkGroupSums32(wave, "dot(v[j], v[j])", "sum_sq",
                                    "shared_sq", "s")},
         {"GATE_EXPR", gate_expr_vec}},
        &post_code);
    absl::StrReplaceAll({{"TOKENS", absl::StrCat(tokens)}}, &post_code);
    if (wave) {
      ResolveWaveSimd(ctx.gpu_model_builder->gpu_info(), &post_code);
    }
    post_norm_op->code_ = std::move(post_code);
    ctx.gpu_model_builder->AddGpuOperation({attn_out, z, gated_norm}, {out_o},
                                           std::move(post_norm_op),
                                           "gdn_post_rmsnorm_gate");
  } else {
    auto post_norm_op = std::make_unique<FixedWorkgroupOp>(
        ::ml_drift::int3(seq_len * batch, num_v_heads, 1),
        ::ml_drift::int3(1, 1, 1));
    post_norm_op->AddSrcTensor("attn_out", attn_out.tensor_desc);
    post_norm_op->AddSrcTensor("z", z.tensor_desc);
    post_norm_op->AddSrcTensor("gated_norm", gated_norm.tensor_desc);
    post_norm_op->AddDstTensor("out_o", out_o.tensor_desc);
    post_norm_op->args_.AddInt("v_slices", v_slices);
    post_norm_op->args_.AddInt("z_offset_slices", z_offset_slices);
    post_norm_op->args_.AddFloat("inv_v_dim", 1.0f / static_cast<float>(v_dim));
    post_norm_op->args_.AddFloat("eps", data.rms_norm_eps);
    std::string post_code = R"(
MAIN_FUNCTION($0) {
  int linear_xb = ucl::GetGlobalId<0>();
  int t = linear_xb / args.attn_out.Batch();
  int B = linear_xb % args.attn_out.Batch();
  int h_v = ucl::GetGlobalId<1>();
  if (t >= args.attn_out.Width() || h_v >= args.attn_out.Height()) {
    return;
  }
  args.attn_out.SetBatchRef(B);

  float sum_sq = 0.0f;
  for (int s = 0; s < args.v_slices; ++s) {
    float4 v = ucl::Convert<float4>(args.attn_out.Read(t, h_v, s));
    sum_sq += dot(v, v);
  }
  float inv_rms = rsqrt(sum_sq * args.inv_v_dim + args.eps);
  int base_slice = h_v * args.v_slices;
  for (int s = 0; s < args.v_slices; ++s) {
    float4 v = ucl::Convert<float4>(args.attn_out.Read(t, h_v, s));
    float4 w = ucl::Convert<float4>(args.gated_norm.Read(0, 0, s));
    float4 z_val = ucl::Convert<float4>(args.z.Read(t, B, args.z_offset_slices + base_slice + s));
    float4 gate_z = GATE_EXPR;
    float4 res = v * inv_rms * w * gate_z;
    { args.out_o::type lrt_wv = ucl::Convert<args.out_o::type>(res); args.out_o.Write(lrt_wv, t, B, base_slice + s); }
  }
}
)";
    absl::StrReplaceAll({{"GATE_EXPR", gate_expr_scalar}}, &post_code);
    post_norm_op->code_ = std::move(post_code);
    ctx.gpu_model_builder->AddGpuOperation({attn_out, z, gated_norm}, {out_o},
                                           std::move(post_norm_op),
                                           "gdn_post_rmsnorm_gate");
  }

  return CheckGpuOpOk(ctx, op);
}

}  // namespace litert::tensor::graph
