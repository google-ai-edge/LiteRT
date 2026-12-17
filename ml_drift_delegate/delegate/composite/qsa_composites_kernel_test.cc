// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_kernel.h"
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/qsa_indexer_update_kernel.h"
#include "ml_drift_delegate/delegate/composite/qsa_indexer_update_parser.h"
#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_kernel.h"
#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"

namespace litert::ml_drift {
namespace {

using ::testing::FloatNear;
using ::testing::Not;
using ::testing::Pointwise;

std::vector<float> MakePatternData(int n, int seed) {
  std::vector<float> out(n);
  for (int i = 0; i < n; ++i) {
    out[i] = 0.25f * std::sin(0.37f * static_cast<float>(i + seed));
  }
  return out;
}

std::vector<float> ReferenceSparseGqa(
    const std::vector<float>& q, const std::vector<float>& k_cache,
    const std::vector<float>& v_cache, const std::vector<int>& selected_blocks,
    const std::vector<float>& mask, int num_q_heads, int num_kv_heads,
    int seq_len, int head_dim, int cache_len, int block_topk, float scale) {
  const int num_groups = num_q_heads / num_kv_heads;
  std::vector<float> out(seq_len * num_q_heads * head_dim, 0.0f);
  for (int qp = 0; qp < seq_len; ++qp) {
    std::vector<bool> keep_tok(cache_len, false);
    for (int k = 0; k < block_topk; ++k) {
      int b = selected_blocks[qp * block_topk + k];
      if (b >= 0 && b < cache_len / 4) {
        for (int r = 0; r < 4; ++r) {
          keep_tok[b * 4 + r] = true;
        }
      }
    }
    for (int b = 0; b < cache_len / 4; ++b) {
      int vis_cnt = 0;
      for (int r = 0; r < 4; ++r) {
        if (mask[qp * cache_len + b * 4 + r] == 0.0f) ++vis_cnt;
      }
      if (vis_cnt > 0 && vis_cnt < 4) {
        for (int r = 0; r < 4; ++r) {
          if (mask[qp * cache_len + b * 4 + r] == 0.0f) {
            keep_tok[b * 4 + r] = true;
          }
        }
      }
    }

    for (int qh = 0; qh < num_q_heads; ++qh) {
      const int kvh = qh / num_groups;
      std::vector<float> logits(cache_len,
                                -std::numeric_limits<float>::infinity());
      float max_l = -std::numeric_limits<float>::infinity();
      for (int t = 0; t < cache_len; ++t) {
        if (!keep_tok[t] || mask[qp * cache_len + t] != 0.0f) continue;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          float qv = q[(qh * seq_len + qp) * head_dim + d];
          float kv = k_cache[(kvh * cache_len + t) * head_dim + d];
          dot += qv * kv;
        }
        logits[t] = dot * scale;
        max_l = std::max(max_l, logits[t]);
      }
      if (!std::isfinite(max_l)) {
        continue;
      }
      float sum = 0.0f;
      std::vector<float> probs(cache_len, 0.0f);
      for (int t = 0; t < cache_len; ++t) {
        if (std::isfinite(logits[t])) {
          probs[t] = std::exp(logits[t] - max_l);
          sum += probs[t];
        }
      }
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int t = 0; t < cache_len; ++t) {
          if (probs[t] > 0.0f) {
            float vv = v_cache[(kvh * head_dim + d) * cache_len + t];
            acc += (probs[t] / sum) * vv;
          }
        }
        out[(qp * num_q_heads + qh) * head_dim + d] = acc;
      }
    }
  }
  return out;
}

std::vector<::ml_drift::GpuInfo> MakeAllFiveGpuApiInfos() {
  std::vector<::ml_drift::GpuInfo> infos;

  ::ml_drift::GpuInfo metal;
  metal.gpu_api = ::ml_drift::GpuApi::kMetal;
  infos.push_back(metal);

  ::ml_drift::GpuInfo metal_simd;
  metal_simd.gpu_api = ::ml_drift::GpuApi::kMetal;
  metal_simd.supported_wave_sizes = {32};
  infos.push_back(metal_simd);

  ::ml_drift::GpuInfo opencl;
  opencl.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  opencl.opencl_info.cl_version = ::ml_drift::OpenClVersion::kCl2_0;
  opencl.opencl_info.supports_fp16 = true;
  infos.push_back(opencl);

  ::ml_drift::GpuInfo vulkan;
  vulkan.gpu_api = ::ml_drift::GpuApi::kVulkan;
  vulkan.vulkan_info.extensions = {"VK_KHR_shader_float16_int8"};
  infos.push_back(vulkan);

  ::ml_drift::GpuInfo opengl;
  opengl.gpu_api = ::ml_drift::GpuApi::kOpenGl;
  infos.push_back(opengl);

  ::ml_drift::GpuInfo webgpu;
  webgpu.gpu_api = ::ml_drift::GpuApi::kWebGpu;
  webgpu.webgpu_info.supports_fp16 = true;
  infos.push_back(webgpu);

  return infos;
}

TEST(QsaCompositesCodegenTest, AssemblesAcrossAllFiveGpuApisF32AndF16) {
  for (const ::ml_drift::GpuInfo& gpu_info : MakeAllFiveGpuApiInfos()) {
    for (const auto storage : {::ml_drift::TensorStorageType::kBuffer,
                               ::ml_drift::TensorStorageType::kTexture2D}) {
      for (auto [precision, dtype] :
           std::vector<std::pair<::ml_drift::CalculationsPrecision,
                                 ::ml_drift::DataType>>{
               {::ml_drift::CalculationsPrecision::kF32,
                ::ml_drift::DataType::kFloat32},
               {::ml_drift::CalculationsPrecision::kF16,
                ::ml_drift::DataType::kFloat16}}) {
        for (bool bool_mask : {false, true}) {
          for (bool from_cache_update : {false, true}) {
            for (int seq_len : {1, 16}) {
              ::ml_drift::GpuModelBuilder builder(gpu_info, /*hints=*/{},
                                                  precision, storage);
              auto q_idx = builder.AddTensor(
                  ::ml_drift::BHWC(1, seq_len, 8, 128), dtype);
              auto k_idx_new = builder.AddTensor(
                  ::ml_drift::BHWC(1, 1, seq_len, 128), dtype);
              // 1D TFLite shape BHWC(D_idx, 1, 1, 1).
              auto k_norm_w =
                  builder.AddTensor(::ml_drift::BHWC(128, 1, 1, 1), dtype);
              auto b_cos =
                  builder.AddTensor(::ml_drift::BHWC(1, 1, 8192, 64), dtype);
              auto b_sin =
                  builder.AddTensor(::ml_drift::BHWC(1, 1, 8192, 64), dtype);
              auto start_pos = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 1),
                                                 ::ml_drift::DataType::kInt32);
              auto mask = builder.AddTensor(
                  ::ml_drift::BHWC(1, 1, seq_len, 32768),
                  bool_mask ? ::ml_drift::DataType::kBool : dtype);
              auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, seq_len, 16),
                                            ::ml_drift::DataType::kInt32);
              // External in-place state buffers (`new_ring_k`,
              // `new_block_k_pool`) always use BUFFER storage (`max_blocks =
              // 8192` also exercises `scores_tmp` under default `kTexture2D`).
              ::ml_drift::TensorDescriptor ring_desc(
                  dtype, ::ml_drift::TensorStorageType::kBuffer,
                  ::ml_drift::Layout::kBHWC);
              ring_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 4, 128));
              auto new_ring = builder.AddTensor(ring_desc);
              ::ml_drift::TensorDescriptor pool_desc(
                  dtype, ::ml_drift::TensorStorageType::kBuffer,
                  ::ml_drift::Layout::kBHWC);
              pool_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 8192, 128));
              auto new_pool = builder.AddTensor(pool_desc);

              auto q_main = builder.AddTensor(
                  ::ml_drift::BHWC(1, 8, seq_len, 256), dtype);
              auto kc =
                  builder.AddTensor(::ml_drift::BHWC(1, 2, 32768, 256), dtype);
              auto vc =
                  builder.AddTensor(::ml_drift::BHWC(1, 2, 256, 32768), dtype);
              auto attn_out = builder.AddTensor(
                  ::ml_drift::BHWC(1, seq_len, 8, 256), dtype);
              auto gate = builder.AddTensor(
                  ::ml_drift::BHWC(1, seq_len, 8, 256), dtype);

              QsaIndexerUpdateAttributes idx_attr{
                  .compress_ratio = 4,
                  .block_topk = 16,
                  .rms_norm_eps = 1e-6f,
                  .scale = 0.088388f,
              };
              ASSERT_TRUE(BuildQsaIndexerUpdateGpuGraph(
                              {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id,
                               b_sin.id, start_pos.id, mask.id},
                              {topk.id, new_ring.id, new_pool.id}, idx_attr,
                              &builder)
                              .ok());

              SparseSdpaTransposedAttributes sdpa_attr{
                  .compress_ratio = 4,
                  .block_topk = 16,
                  .scale = 0.0625f,
                  .k_ts_idx = 2,
                  .v_ts_idx = 3,
                  .from_cache_update = from_cache_update,
              };
              ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(
                              {q_main.id, kc.id, vc.id, topk.id, mask.id},
                              {attn_out.id}, sdpa_attr, &builder)
                              .ok());
              // Exercise post-op elementwise fusion (`ResolveLinking`) onto
              // both Split-KV combine (`seq_len = 1`) and single-pass
              // (`seq_len = 16`).
              auto gated_out = builder.Multiplication(attn_out, gate);

              ::ml_drift::GpuModel gpu_model;
              const absl::Status status = builder.GetGpuModel(
                  std::vector<std::pair<uint32_t, uint32_t>>{{q_idx.id, 0},
                                                             {k_idx_new.id, 1},
                                                             {k_norm_w.id, 2},
                                                             {b_cos.id, 3},
                                                             {b_sin.id, 4},
                                                             {start_pos.id, 5},
                                                             {mask.id, 6},
                                                             {q_main.id, 7},
                                                             {kc.id, 8},
                                                             {vc.id, 9},
                                                             {gate.id, 10}},
                  std::vector<std::pair<uint32_t, uint32_t>>{
                      {gated_out.id, 0}, {new_ring.id, 1}, {new_pool.id, 2}},
                  &gpu_model);
              ASSERT_TRUE(status.ok()) << status;
            }
          }
        }
      }
    }
  }
}

TEST(QsaCompositesCodegenTest,
     RejectsNonBufferStorageOnInPlaceIndexerOutputs) {
  const ::ml_drift::GpuInfo gpu_info = MakeAllFiveGpuApiInfos()[0];
  ::ml_drift::GpuModelBuilder builder(
      gpu_info, /*hints=*/{}, ::ml_drift::CalculationsPrecision::kF32,
      ::ml_drift::TensorStorageType::kTexture2D);
  auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, 1, 4, 16),
                                 ::ml_drift::DataType::kFloat32);
  auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 16),
                                     ::ml_drift::DataType::kFloat32);
  auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(16, 1, 1, 1),
                                    ::ml_drift::DataType::kFloat32);
  auto b_cos = builder.AddTensor(::ml_drift::BHWC(1, 1, 8, 8),
                                 ::ml_drift::DataType::kFloat32);
  auto b_sin = builder.AddTensor(::ml_drift::BHWC(1, 1, 8, 8),
                                 ::ml_drift::DataType::kFloat32);
  auto start_pos = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 1),
                                     ::ml_drift::DataType::kInt32);
  auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 32),
                                ::ml_drift::DataType::kFloat32);
  auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 2),
                                ::ml_drift::DataType::kInt32);
  // Explicitly force `kTexture2D` on `new_ring` (`AddTensor(BHWC)` falls back
  // to `kBuffer` when `image2d_max_width` is unset on `gpu_info`).
  ::ml_drift::TensorDescriptor ring_tex_desc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kTexture2D,
      ::ml_drift::Layout::kBHWC);
  ring_tex_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 4, 16));
  auto new_ring = builder.AddTensor(ring_tex_desc);
  auto new_pool = builder.AddTensor(::ml_drift::BHWC(1, 1, 8, 16),
                                    ::ml_drift::DataType::kFloat32);

  QsaIndexerUpdateAttributes attr{
      .compress_ratio = 4,
      .block_topk = 2,
      .rms_norm_eps = 1e-6f,
      .scale = 0.25f,
  };
  EXPECT_TRUE(absl::IsUnimplemented(BuildQsaIndexerUpdateGpuGraph(
      {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id, start_pos.id,
       mask.id},
      {topk.id, new_ring.id, new_pool.id}, attr, &builder)));
}

TEST(QsaCompositesCodegenTest,
     OneMillionContextScoresTmpFitsD3D12AndWebGpuLimits) {
  // 1M context (`max_blocks = 262,144`, `seq_len = 1024`): previously
  // `scores_tmp` was `BHWC(1, 1024, 262144, 4)` float32 = 4 GiB, exceeding
  // D3D12's 2 GiB single-buffer cap. Packing 4 blocks per `float4` and tiling
  // `seq_len` must keep every intermediate tensor <= 64 MiB across all 5 GPU
  // APIs.
  constexpr int kSeqLen = 1024;
  constexpr int kMaxBlocks = 262144;
  constexpr int kCacheLen = kMaxBlocks * 4;
  constexpr int kBlockTopk = 512;
  constexpr uint64_t kMaxExpectedIntermediateBytes = uint64_t{64} << 20;

  for (::ml_drift::GpuInfo gpu_info : MakeAllFiveGpuApiInfos()) {
    if (gpu_info.IsApiWebGpu()) {
      gpu_info.webgpu_info.max_buffer_size = uint64_t{2} << 30;
      gpu_info.webgpu_info.max_storage_buffer_binding_size = uint64_t{2} << 30;
    }
    ::ml_drift::GpuModelBuilder builder(gpu_info, /*hints=*/{},
                                        ::ml_drift::CalculationsPrecision::kF16,
                                        ::ml_drift::TensorStorageType::kBuffer);
    auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, kSeqLen, 4, 128),
                                   ::ml_drift::DataType::kFloat16);
    auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, kSeqLen, 128),
                                       ::ml_drift::DataType::kFloat16);
    auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(128, 1, 1, 1),
                                      ::ml_drift::DataType::kFloat16);
    auto b_cos = builder.AddTensor(::ml_drift::BHWC(1, 1, kMaxBlocks, 64),
                                   ::ml_drift::DataType::kFloat16);
    auto b_sin = builder.AddTensor(::ml_drift::BHWC(1, 1, kMaxBlocks, 64),
                                   ::ml_drift::DataType::kFloat16);
    auto start_pos = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 1),
                                       ::ml_drift::DataType::kInt32);
    auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, kSeqLen, kCacheLen),
                                  ::ml_drift::DataType::kBool);
    auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, kSeqLen, kBlockTopk),
                                  ::ml_drift::DataType::kInt32);
    ::ml_drift::TensorDescriptor ring_desc(
        ::ml_drift::DataType::kFloat16, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kBHWC);
    ring_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 4, 128));
    auto new_ring = builder.AddTensor(ring_desc);
    ::ml_drift::TensorDescriptor pool_desc(
        ::ml_drift::DataType::kFloat16, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kBHWC);
    pool_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, kMaxBlocks, 128));
    auto new_pool = builder.AddTensor(pool_desc);

    QsaIndexerUpdateAttributes attr{
        .compress_ratio = 4,
        .block_topk = kBlockTopk,
        .rms_norm_eps = 1e-6f,
        .scale = 0.088388f,
    };
    ASSERT_TRUE(BuildQsaIndexerUpdateGpuGraph(
                    {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
                     start_pos.id, mask.id},
                    {topk.id, new_ring.id, new_pool.id}, attr, &builder)
                    .ok());

    ::ml_drift::GpuModel gpu_model;
    const absl::Status status = builder.GetGpuModel(
        std::vector<std::pair<uint32_t, uint32_t>>{{q_idx.id, 0},
                                                   {k_idx_new.id, 1},
                                                   {k_norm_w.id, 2},
                                                   {b_cos.id, 3},
                                                   {b_sin.id, 4},
                                                   {start_pos.id, 5},
                                                   {mask.id, 6}},
        std::vector<std::pair<uint32_t, uint32_t>>{
            {topk.id, 0}, {new_ring.id, 1}, {new_pool.id, 2}},
        &gpu_model);
    ASSERT_TRUE(status.ok()) << status;

    int qsa_score_nodes = 0;
    for (const auto& node : gpu_model.nodes) {
      if (node.name == "qsa_score") {
        ++qsa_score_nodes;
        ASSERT_EQ(node.outputs.size(), 1);
        const uint64_t bytes =
            gpu_model.tensors.at(node.outputs[0]).GetMemorySizeInBytes();
        EXPECT_LE(bytes, kMaxExpectedIntermediateBytes)
            << "scores_tmp exceeded 64 MiB: " << bytes;
      }
    }
    EXPECT_EQ(qsa_score_nodes, 16);
  }
}

TEST(QsaCompositesCodegenTest, QsaScoreBoundedDispatchAcrossAllFiveGpuApis) {
  // Verifies `QsaScoreOp` uses a bounded `tile_seq_len`-aware grid-stride loop
  // over `score_slices = (max_blocks + 3) / 4` across all 5 GPU APIs:
  // - 256K prefill (`S=1024, max_blocks=65536` -> `tile_seq_len=256`):
  //   `grid.x == 256` (4 WGs/row, 1,024 WGs/tile vs 65,536).
  // - 1M prefill (`S=1024, max_blocks=262144` -> `tile_seq_len=64`):
  //   `grid.x == 1024` (16 WGs/row, 1,024 WGs/tile vs 65,536).
  // - 1M decode (`S=1, max_blocks=262144` -> `tile_seq_len=1`):
  //   `grid.x == 16384` (256 WGs vs 1,024).
  struct Case {
    int seq_len;
    int max_blocks;
    int expected_grid_x;
    int expected_grid_y;
  };
  const Case cases[] = {
      {1024, 65536, 256, 256},
      {1024, 262144, 1024, 64},
      {1, 262144, 16384, 1},
  };
  for (const Case& tc : cases) {
    for (::ml_drift::GpuInfo gpu_info : MakeAllFiveGpuApiInfos()) {
      if (gpu_info.IsApiWebGpu()) {
        gpu_info.webgpu_info.max_buffer_size = uint64_t{2} << 30;
        gpu_info.webgpu_info.max_storage_buffer_binding_size = uint64_t{2}
                                                               << 30;
      }
      ::ml_drift::GpuModelBuilder builder(
          gpu_info, /*hints=*/{}, ::ml_drift::CalculationsPrecision::kF16,
          ::ml_drift::TensorStorageType::kBuffer);
      const int cache_len = tc.max_blocks * 4;
      auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, tc.seq_len, 4, 128),
                                     ::ml_drift::DataType::kFloat16);
      auto k_idx_new =
          builder.AddTensor(::ml_drift::BHWC(1, 1, tc.seq_len, 128),
                            ::ml_drift::DataType::kFloat16);
      auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(128, 1, 1, 1),
                                        ::ml_drift::DataType::kFloat16);
      auto b_cos = builder.AddTensor(::ml_drift::BHWC(1, 1, tc.max_blocks, 64),
                                     ::ml_drift::DataType::kFloat16);
      auto b_sin = builder.AddTensor(::ml_drift::BHWC(1, 1, tc.max_blocks, 64),
                                     ::ml_drift::DataType::kFloat16);
      auto start_pos = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 1),
                                         ::ml_drift::DataType::kInt32);
      auto mask =
          builder.AddTensor(::ml_drift::BHWC(1, 1, tc.seq_len, cache_len),
                            ::ml_drift::DataType::kBool);
      auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, tc.seq_len, 512),
                                    ::ml_drift::DataType::kInt32);
      auto new_ring = builder.AddTensor(::ml_drift::BHWC(1, 1, 4, 128),
                                        ::ml_drift::DataType::kFloat16);
      auto new_pool =
          builder.AddTensor(::ml_drift::BHWC(1, 1, tc.max_blocks, 128),
                            ::ml_drift::DataType::kFloat16);
      QsaIndexerUpdateAttributes attr{
          .compress_ratio = 4,
          .block_topk = 512,
          .rms_norm_eps = 1e-6f,
          .scale = 0.088388f,
      };
      ASSERT_TRUE(BuildQsaIndexerUpdateGpuGraph(
                      {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
                       start_pos.id, mask.id},
                      {topk.id, new_ring.id, new_pool.id}, attr, &builder)
                      .ok());
      ::ml_drift::GpuModel gpu_model;
      ASSERT_TRUE(
          builder
              .GetGpuModel(
                  std::vector<std::pair<uint32_t, uint32_t>>{{q_idx.id, 0},
                                                             {k_idx_new.id, 1},
                                                             {k_norm_w.id, 2},
                                                             {b_cos.id, 3},
                                                             {b_sin.id, 4},
                                                             {start_pos.id, 5},
                                                             {mask.id, 6}},
                  std::vector<std::pair<uint32_t, uint32_t>>{
                      {topk.id, 0}, {new_ring.id, 1}, {new_pool.id, 2}},
                  &gpu_model)
              .ok());
      int score_nodes = 0;
      for (const auto& node : gpu_model.nodes) {
        if (node.name == "qsa_score") {
          ++score_nodes;
          std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
          node.gpu_operation->GetPossibleDispatches(
              ::ml_drift::TuningType::kFast, gpu_info, ::ml_drift::KernelInfo{},
              &dispatches);
          ASSERT_EQ(dispatches.size(), 1);
          EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(64, 1, 1));
          EXPECT_EQ(
              dispatches[0].work_groups_count,
              ::ml_drift::int3(tc.expected_grid_x / 64, tc.expected_grid_y, 1));
        }
      }
      EXPECT_GT(score_nodes, 0);
    }
  }
}

class QsaCompositesKernelTest : public ::testing::Test {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    if (!exec_env->IsStorageSupported(::ml_drift::TensorStorageType::kBuffer,
                                      ::ml_drift::DataType::kFloat32)) {
      GTEST_SKIP() << "Float32 BUFFER storage not supported.";
    }
  }
};

TEST_F(QsaCompositesKernelTest, SparseSdpaTransposedLargeHeadDimMatchesCpu) {
  // D = 160 (> 128, so `tid + 32 < head_slices` is exercised), NaN in masked V.
  const int H_q = 4, H_kv = 2, S = 1, D = 160, cache_len = 16, block_topk = 2;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                      ::ml_drift::CalculationsPrecision::kF32,
                                      storage);
  auto q = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D),
                             ::ml_drift::DataType::kFloat32);
  auto kc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                              ::ml_drift::DataType::kFloat32);
  auto vc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, D, cache_len),
                              ::ml_drift::DataType::kFloat32);
  auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, S, cache_len),
                                ::ml_drift::DataType::kFloat32);
  auto out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                               ::ml_drift::DataType::kFloat32);

  std::vector<int> selected_blocks = {0, 2};
  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      topk_cpu;
  topk_cpu.shape = ::ml_drift::BHWC(1, 1, S, block_topk);
  topk_cpu.data = selected_blocks;
  ::ml_drift::TensorDescriptor topk_desc(::ml_drift::DataType::kInt32, storage,
                                         ::ml_drift::Layout::kBHWC);
  topk_desc.UploadData(topk_cpu);
  auto topk = builder.AddConstantTensor(std::move(topk_desc));

  SparseSdpaTransposedAttributes attr{
      .compress_ratio = 4,
      .block_topk = block_topk,
      .scale = scale,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
      .from_cache_update = false,
  };
  ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(
                  {q.id, kc.id, vc.id, topk.id, mask.id}, {out.id}, attr,
                  &builder)
                  .ok());
  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(
      builder
          .GetGpuModel(
              std::vector<std::pair<uint32_t, uint32_t>>{
                  {q.id, 0}, {kc.id, 1}, {vc.id, 2}, {mask.id, 3}},
              std::vector<std::pair<uint32_t, uint32_t>>{{out.id, 0}},
              &gpu_model)
          .ok());

  std::vector<float> q_data = MakePatternData(H_q * S * D, 1);
  std::vector<float> kc_data = MakePatternData(H_kv * cache_len * D, 7);
  std::vector<float> vc_data = MakePatternData(H_kv * D * cache_len, 13);
  // Poison unwritten KV slots 13..15 with NaN to ensure 0 * NaN never occurs.
  for (int kvh = 0; kvh < H_kv; ++kvh) {
    for (int d = 0; d < D; ++d) {
      for (int t = 13; t < cache_len; ++t) {
        vc_data[(kvh * D + d) * cache_len + t] =
            std::numeric_limits<float>::quiet_NaN();
      }
    }
  }
  std::vector<float> mask_data(S * cache_len, -10000.0f);
  for (int t = 0; t <= 12; ++t) mask_data[t] = 0.0f;

  std::vector<float> expected = ReferenceSparseGqa(
      q_data, kc_data, vc_data, selected_blocks, mask_data, H_q, H_kv, S, D,
      cache_len, block_topk, scale);

  auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };
  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tf32(::ml_drift::BHWC(1, H_q, S, D), q_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), kc_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, D, cache_len), vc_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, cache_len), mask_data),
  };
  ::ml_drift::TensorFloat32 out_cpu =
      make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_cpu};
  const absl::Status exec_status =
      exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
  ASSERT_TRUE(exec_status.ok()) << exec_status;
  EXPECT_THAT(out_cpu.data, Pointwise(FloatNear(1e-4f), expected));
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedPackedFromCacheUpdateBoolMaskAndFp16) {
  const int H_q = 4, H_kv = 2, S = 2, D = 16, cache_len = 16, block_topk = 2;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;
  const bool fp16_ok = exec_env->IsStorageSupported(
      storage, ::ml_drift::DataType::kFloat16);
  const auto dtype = fp16_ok ? ::ml_drift::DataType::kFloat16
                             : ::ml_drift::DataType::kFloat32;
  const auto precision = fp16_ok ? ::ml_drift::CalculationsPrecision::kF16
                                 : ::ml_drift::CalculationsPrecision::kF32;

  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                      precision, storage);
  auto q = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D), dtype);
  // Linear BUFFER descriptors matching `odml.cache_update` packed outputs.
  ::ml_drift::TensorDescriptor kc_desc(dtype, storage,
                                       ::ml_drift::Layout::kBHWC);
  kc_desc.SetBHWCShape(::ml_drift::BHWC(1, H_kv, cache_len, D));
  auto kc = builder.AddTensor(kc_desc);
  ::ml_drift::TensorDescriptor vc_desc(dtype, storage,
                                       ::ml_drift::Layout::kBHWC);
  vc_desc.SetBHWCShape(::ml_drift::BHWC(1, H_kv, D, cache_len));
  auto vc = builder.AddTensor(vc_desc);
  auto out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D), dtype);

  std::vector<int> selected_blocks = {0, 1, 0, 2};
  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      topk_cpu;
  topk_cpu.shape = ::ml_drift::BHWC(1, 1, S, block_topk);
  topk_cpu.data = selected_blocks;
  ::ml_drift::TensorDescriptor topk_desc(::ml_drift::DataType::kInt32, storage,
                                         ::ml_drift::Layout::kBHWC);
  topk_desc.UploadData(topk_cpu);
  auto topk = builder.AddConstantTensor(std::move(topk_desc));

  std::vector<uint8_t> bool_mask_vec(S * cache_len, 0);
  std::vector<float> float_mask_ref(S * cache_len, -10000.0f);
  for (int t = 0; t <= 12; ++t) {
    bool_mask_vec[0 * cache_len + t] = 1;
    float_mask_ref[0 * cache_len + t] = 0.0f;
  }
  for (int t = 0; t <= 13; ++t) {
    bool_mask_vec[1 * cache_len + t] = 1;
    float_mask_ref[1 * cache_len + t] = 0.0f;
  }
  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kBool>
      mask_cpu;
  mask_cpu.shape = ::ml_drift::BHWC(1, 1, S, cache_len);
  mask_cpu.data = bool_mask_vec;
  ::ml_drift::TensorDescriptor mask_desc(::ml_drift::DataType::kBool, storage,
                                         ::ml_drift::Layout::kBHWC);
  mask_desc.UploadData(mask_cpu);
  auto mask = builder.AddConstantTensor(std::move(mask_desc));

  SparseSdpaTransposedAttributes attr{
      .compress_ratio = 4,
      .block_topk = block_topk,
      .scale = scale,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
      .from_cache_update = true,
  };
  ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(
                  {q.id, kc.id, vc.id, topk.id, mask.id}, {out.id}, attr,
                  &builder)
                  .ok());
  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(
      builder
          .GetGpuModel(std::vector<std::pair<uint32_t, uint32_t>>{
                           {q.id, 0}, {kc.id, 1}, {vc.id, 2}},
                       std::vector<std::pair<uint32_t, uint32_t>>{{out.id, 0}},
                       &gpu_model)
          .ok());

  std::vector<float> q_data = MakePatternData(H_q * S * D, 4);
  std::vector<float> kc_logical = MakePatternData(H_kv * cache_len * D, 8);
  std::vector<float> vc_logical = MakePatternData(H_kv * D * cache_len, 12);
  // UploadData on BHWC(1, H_kv, cache_len, D) permutes slices in channel-major
  // order; for a linear `Read(idx)` test we want GPU buffer[vec_idx] to equal
  // `PackKeyCacheForCacheUpdate`, so pass BHWC(1, 1, 1, total) or map through
  // `RearrangeK` / `RearrangeV` from `fused_sdpa_cache_update_kernel_test.cc`.
  std::vector<float> kc_packed(kc_logical.size(), 0.0f);
  for (int bk = 0; bk < H_kv; ++bk) {
    for (int s = 0; s < cache_len; ++s) {
      for (int h = 0; h < D; ++h) {
        int orig_idx = (bk * cache_len + s) * D + h;
        int linear_hb = bk * (D / 4) + (h / 4);
        int bk_src = linear_hb % H_kv;
        int h_src = (linear_hb / H_kv) * 4 + (h % 4);
        kc_packed[(bk_src * cache_len + s) * D + h_src] = kc_logical[orig_idx];
      }
    }
  }
  std::vector<float> vc_packed(vc_logical.size(), 0.0f);
  for (int bk = 0; bk < H_kv; ++bk) {
    for (int h = 0; h < D; ++h) {
      for (int s = 0; s < cache_len; ++s) {
        int orig_idx = (bk * D + h) * cache_len + s;
        int rhs = ((bk * (cache_len / 4) + (s / 4)) * (D / 4) + (h / 4)) * 4 +
                  (s % 4);
        int h_src = rhs % D;
        int temp = rhs / D;
        int bk_src = temp % H_kv;
        int s_src = (temp / H_kv) * 4 + (h % 4);
        vc_packed[(bk_src * D + h_src) * cache_len + s_src] =
            vc_logical[orig_idx];
      }
    }
  }

  std::vector<float> expected = ReferenceSparseGqa(
      q_data, kc_logical, vc_logical, selected_blocks, float_mask_ref, H_q,
      H_kv, S, D, cache_len, block_topk, scale);

  auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };
  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tf32(::ml_drift::BHWC(1, H_q, S, D), q_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), kc_packed),
      make_tf32(::ml_drift::BHWC(1, H_kv, D, cache_len), vc_packed),
  };
  ::ml_drift::TensorFloat32 out_cpu =
      make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_cpu};
  const absl::Status exec_status =
      exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
  ASSERT_TRUE(exec_status.ok()) << exec_status;
  const float tol = fp16_ok ? 2e-3f : 1e-4f;
  EXPECT_THAT(out_cpu.data, Pointwise(FloatNear(tol), expected));
}

TEST_F(QsaCompositesKernelTest,
       EndToEndIndexer1DNormWeightRotaryAndInPlaceStateAliasing) {
  const int H_idx = 5, D_idx = 16, R = 4, max_blocks = 8, cache_len = 32;
  const int rotary_dim = 8, block_topk = 2;
  const int H_q = 4, H_kv = 2, S = 1, D = 16;
  const float idx_scale = 1.0f / std::sqrt(static_cast<float>(D_idx));
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                      ::ml_drift::CalculationsPrecision::kF32,
                                      storage);
  auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, S, H_idx, D_idx),
                                 ::ml_drift::DataType::kFloat32);
  auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, S, D_idx),
                                     ::ml_drift::DataType::kFloat32);
  auto ring_init = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                     ::ml_drift::DataType::kFloat32);
  auto pool_init =
      builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                        ::ml_drift::DataType::kFloat32);
  // Seed `ring_k` and `block_k_pool` before `BuildQsaIndexerUpdateGpuGraph`
  // reads and mutates them in-place on GPU (`kGpuOptimizedInplace`).
  auto ring_k = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                  ::ml_drift::DataType::kFloat32);
  auto block_k_pool =
      builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                        ::ml_drift::DataType::kFloat32);
  builder.Copy(ring_init, ring_k);
  builder.Copy(pool_init, block_k_pool);
  // TFLite 1D shape BHWC(D_idx, 1, 1, 1).
  auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(D_idx, 1, 1, 1),
                                    ::ml_drift::DataType::kFloat32);
  auto b_cos = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                                 ::ml_drift::DataType::kFloat32);
  auto b_sin = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                                 ::ml_drift::DataType::kFloat32);
  auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, S, cache_len),
                                ::ml_drift::DataType::kFloat32);
  auto q_main = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D),
                                  ::ml_drift::DataType::kFloat32);
  auto kc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                              ::ml_drift::DataType::kFloat32);
  auto vc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, D, cache_len),
                              ::ml_drift::DataType::kFloat32);

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      start_pos_cpu;
  start_pos_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 1);
  // Completes block 4 (tokens 16..19), 5 blocks valid.
  start_pos_cpu.data = {19};
  ::ml_drift::TensorDescriptor start_pos_desc(::ml_drift::DataType::kInt32,
                                              storage,
                                              ::ml_drift::Layout::kBHWC);
  start_pos_desc.UploadData(start_pos_cpu);
  auto start_pos = builder.AddConstantTensor(std::move(start_pos_desc));

  auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, S, block_topk),
                                ::ml_drift::DataType::kInt32);
  auto attn_out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                                    ::ml_drift::DataType::kFloat32);

  QsaIndexerUpdateAttributes idx_attr{
      .compress_ratio = R,
      .block_topk = block_topk,
      .rms_norm_eps = 1e-6f,
      .scale = idx_scale,
  };
  ASSERT_TRUE(
      BuildQsaIndexerUpdateGpuGraph(
          {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
           start_pos.id, mask.id},
          {topk.id, ring_k.id, block_k_pool.id}, idx_attr, &builder)
          .ok());

  SparseSdpaTransposedAttributes sdpa_attr{
      .compress_ratio = R,
      .block_topk = block_topk,
      .scale = attn_scale,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
  };
  ASSERT_TRUE(
      BuildSparseSdpaTransposedGpuGraph(
          {q_main.id, kc.id, vc.id, topk.id, mask.id}, {attn_out.id}, sdpa_attr,
          &builder)
          .ok());

  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(
      builder
          .GetGpuModel(
              std::vector<std::pair<uint32_t, uint32_t>>{
                  {q_idx.id, 0},
                  {k_idx_new.id, 1},
                  {ring_init.id, 2},
                  {pool_init.id, 3},
                  {k_norm_w.id, 4},
                  {b_cos.id, 5},
                  {b_sin.id, 6},
                  {mask.id, 7},
                  {q_main.id, 8},
                  {kc.id, 9},
                  {vc.id, 10}},
              std::vector<std::pair<uint32_t, uint32_t>>{
                  {attn_out.id, 0}, {ring_k.id, 1}, {block_k_pool.id, 2}},
              &gpu_model)
          .ok());

  auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };
  std::vector<float> mask_data(S * cache_len, -10000.0f);
  for (int t = 0; t <= 19; ++t) mask_data[t] = 0.0f;

  std::vector<float> q_idx_data = MakePatternData(S * H_idx * D_idx, 2);
  std::vector<float> k_idx_new_data = MakePatternData(S * D_idx, 5);
  std::vector<float> ring_k_data = MakePatternData(R * D_idx, 9);
  std::vector<float> pool_data = MakePatternData(max_blocks * D_idx, 11);
  // Make blocks 1 and 3 identical to exercise deterministic tie-breaking too.
  for (int d = 0; d < D_idx; ++d) {
    pool_data[3 * D_idx + d] = pool_data[1 * D_idx + d];
  }
  std::vector<float> k_norm_data = MakePatternData(D_idx, 31);
  for (float& w : k_norm_data) w = 0.8f + w;
  std::vector<float> b_cos_data(max_blocks * rotary_dim);
  std::vector<float> b_sin_data(max_blocks * rotary_dim);
  for (int i = 0; i < max_blocks * rotary_dim; ++i) {
    const float angle = 0.13f * static_cast<float>(i + 1);
    b_cos_data[i] = std::cos(angle);
    b_sin_data[i] = std::sin(angle);
  }
  std::vector<float> q_main_data = MakePatternData(H_q * S * D, 3);
  std::vector<float> kc_data = MakePatternData(H_kv * cache_len * D, 17);
  std::vector<float> vc_data = MakePatternData(H_kv * D * cache_len, 23);

  std::vector<float> expected_ring(R * D_idx, 0.0f);
  std::vector<float> expected_pool = pool_data;
  {
    std::vector<float> pooled(D_idx, 0.0f);
    float sq_sum = 0.0f;
    for (int d = 0; d < D_idx; ++d) {
      float sum_r = k_idx_new_data[d];
      for (int r = 0; r < R - 1; ++r) sum_r += ring_k_data[r * D_idx + d];
      pooled[d] = sum_r / static_cast<float>(R);
      sq_sum += pooled[d] * pooled[d];
    }
    float inv_rms =
        1.0f / std::sqrt(sq_sum / static_cast<float>(D_idx) + 1e-6f);
    for (int d = 0; d < D_idx; ++d) {
      pooled[d] = pooled[d] * inv_rms * k_norm_data[d];
    }
    const int half_rot = rotary_dim / 2;
    for (int d = 0; d < D_idx; ++d) {
      float out_v = pooled[d];
      if (d < rotary_dim) {
        float c = b_cos_data[4 * rotary_dim + d];
        float s = b_sin_data[4 * rotary_dim + d];
        float partner =
            (d < half_rot) ? -pooled[d + half_rot] : pooled[d - half_rot];
        out_v = out_v * c + partner * s;
      }
      expected_pool[4 * D_idx + d] = out_v;
    }
  }
  std::vector<std::pair<float, int>> block_scores;
  for (int b = 0; b < 5; ++b) {
    float score = 0.0f;
    for (int h = 0; h < H_idx; ++h) {
      float dot = 0.0f;
      for (int d = 0; d < D_idx; ++d) {
        dot += q_idx_data[h * D_idx + d] * expected_pool[b * D_idx + d];
      }
      score += std::max(dot, 0.0f);
    }
    block_scores.push_back({score * idx_scale, b});
  }
  std::sort(block_scores.begin(), block_scores.end(),
            [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });
  std::vector<int> selected_blocks = {block_scores[0].second,
                                      block_scores[1].second};
  std::vector<float> expected_attn = ReferenceSparseGqa(
      q_main_data, kc_data, vc_data, selected_blocks, mask_data, H_q, H_kv, S,
      D, cache_len, block_topk, attn_scale);

  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tf32(::ml_drift::BHWC(1, S, H_idx, D_idx), q_idx_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, D_idx), k_idx_new_data),
      make_tf32(::ml_drift::BHWC(1, 1, R, D_idx), ring_k_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx), pool_data),
      make_tf32(::ml_drift::BHWC(D_idx, 1, 1, 1), k_norm_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_cos_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_sin_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, cache_len), mask_data),
      make_tf32(::ml_drift::BHWC(1, H_q, S, D), q_main_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), kc_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, D, cache_len), vc_data),
  };
  ::ml_drift::TensorFloat32 out_attn =
      make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
  ::ml_drift::TensorFloat32 out_ring =
      make_tf32(::ml_drift::BHWC(1, 1, R, D_idx), {});
  ::ml_drift::TensorFloat32 out_pool =
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx), {});
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {
      &out_attn, &out_ring, &out_pool};

  const absl::Status exec_status =
      exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
  ASSERT_TRUE(exec_status.ok()) << exec_status;
  EXPECT_THAT(out_ring.data, Pointwise(FloatNear(1e-5f), expected_ring));
  EXPECT_THAT(out_pool.data, Pointwise(FloatNear(1e-4f), expected_pool));
  EXPECT_THAT(out_attn.data, Pointwise(FloatNear(1e-4f), expected_attn));
}

TEST_F(QsaCompositesKernelTest, PaddedPrefillDoesNotCorruptRingOrBlockPool) {
  // Prefill S = 8 at pos0 = 0 with only 5 valid tokens (0..4) and 3 padded
  // tokens (5..7): block 0 completes, ring_k[0] = k_idx_new[4], ring_k[1..3]=0,
  // and block 1 in block_k_pool MUST remain untouched despite S = 8!
  const int S = 8, H_idx = 2, D_idx = 8, R = 4, max_blocks = 4, cache_len = 16;
  const int rotary_dim = 8, block_topk = 2;
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                      ::ml_drift::CalculationsPrecision::kF32,
                                      storage);
  auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, S, H_idx, D_idx),
                                 ::ml_drift::DataType::kFloat32);
  auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, S, D_idx),
                                     ::ml_drift::DataType::kFloat32);
  auto ring_init = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                     ::ml_drift::DataType::kFloat32);
  auto pool_init =
      builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                        ::ml_drift::DataType::kFloat32);
  auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(D_idx, 1, 1, 1),
                                    ::ml_drift::DataType::kFloat32);
  auto b_cos = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                                 ::ml_drift::DataType::kFloat32);
  auto b_sin = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                                 ::ml_drift::DataType::kFloat32);
  auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, S, cache_len),
                                ::ml_drift::DataType::kFloat32);

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      start_pos_cpu;
  start_pos_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 1);
  start_pos_cpu.data = {0};
  ::ml_drift::TensorDescriptor start_pos_desc(::ml_drift::DataType::kInt32,
                                              storage,
                                              ::ml_drift::Layout::kBHWC);
  start_pos_desc.UploadData(start_pos_cpu);
  auto start_pos = builder.AddConstantTensor(std::move(start_pos_desc));

  auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, S, block_topk),
                                ::ml_drift::DataType::kInt32);
  auto new_ring = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                    ::ml_drift::DataType::kFloat32);
  auto new_pool = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                                    ::ml_drift::DataType::kFloat32);
  builder.Copy(ring_init, new_ring);
  builder.Copy(pool_init, new_pool);

  QsaIndexerUpdateAttributes idx_attr{
      .compress_ratio = R,
      .block_topk = block_topk,
      .rms_norm_eps = 1e-6f,
      .scale = 0.25f,
  };
  ASSERT_TRUE(
      BuildQsaIndexerUpdateGpuGraph(
          {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
           start_pos.id, mask.id},
          {topk.id, new_ring.id, new_pool.id}, idx_attr, &builder)
          .ok());

  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(
      builder
          .GetGpuModel(
              std::vector<std::pair<uint32_t, uint32_t>>{
                  {q_idx.id, 0},
                  {k_idx_new.id, 1},
                  {ring_init.id, 2},
                  {pool_init.id, 3},
                  {k_norm_w.id, 4},
                  {b_cos.id, 5},
                  {b_sin.id, 6},
                  {mask.id, 7}},
              std::vector<std::pair<uint32_t, uint32_t>>{
                  {new_ring.id, 0}, {new_pool.id, 1}},
              &gpu_model)
          .ok());

  std::vector<float> q_idx_data = MakePatternData(S * H_idx * D_idx, 1);
  std::vector<float> k_idx_new_data = MakePatternData(S * D_idx, 2);
  // Put huge values in right-padded tokens 5..7 so any leak into block 1 or
  // ring_k[1..3] fails immediately.
  for (int t = 5; t < S; ++t) {
    for (int d = 0; d < D_idx; ++d) {
      k_idx_new_data[t * D_idx + d] = 999.0f;
    }
  }
  std::vector<float> ring_k_data(R * D_idx, -7.0f);
  std::vector<float> pool_data = MakePatternData(max_blocks * D_idx, 9);
  std::vector<float> k_norm_data(D_idx, 1.0f);
  std::vector<float> b_cos_data(max_blocks * rotary_dim, 1.0f);
  std::vector<float> b_sin_data(max_blocks * rotary_dim, 0.0f);

  std::vector<float> mask_data(S * cache_len, -10000.0f);
  for (int t = 0; t < 5; ++t) {
    for (int kv = 0; kv <= t; ++kv) {
      mask_data[t * cache_len + kv] = 0.0f;
    }
  }

  std::vector<float> expected_ring(R * D_idx, 0.0f);
  for (int d = 0; d < D_idx; ++d) {
    expected_ring[0 * D_idx + d] = k_idx_new_data[4 * D_idx + d];
  }
  std::vector<float> expected_pool = pool_data;
  {
    std::vector<float> pooled(D_idx, 0.0f);
    float sq_sum = 0.0f;
    for (int d = 0; d < D_idx; ++d) {
      float sum_r = 0.0f;
      for (int r = 0; r < 4; ++r) sum_r += k_idx_new_data[r * D_idx + d];
      pooled[d] = sum_r / 4.0f;
      sq_sum += pooled[d] * pooled[d];
    }
    float inv_rms =
        1.0f / std::sqrt(sq_sum / static_cast<float>(D_idx) + 1e-6f);
    for (int d = 0; d < D_idx; ++d) {
      expected_pool[0 * D_idx + d] = pooled[d] * inv_rms;
    }
  }

  auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };
  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tf32(::ml_drift::BHWC(1, S, H_idx, D_idx), q_idx_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, D_idx), k_idx_new_data),
      make_tf32(::ml_drift::BHWC(1, 1, R, D_idx), ring_k_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx), pool_data),
      make_tf32(::ml_drift::BHWC(D_idx, 1, 1, 1), k_norm_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_cos_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_sin_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, cache_len), mask_data),
  };
  ::ml_drift::TensorFloat32 out_ring =
      make_tf32(::ml_drift::BHWC(1, 1, R, D_idx), {});
  ::ml_drift::TensorFloat32 out_pool =
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx), {});
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_ring, &out_pool};

  const absl::Status exec_status =
      exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
  ASSERT_TRUE(exec_status.ok()) << exec_status;
  EXPECT_THAT(out_ring.data, Pointwise(FloatNear(1e-5f), expected_ring));
  EXPECT_THAT(out_pool.data, Pointwise(FloatNear(1e-4f), expected_pool));
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaSplitKvGqa4VerifyAndPrefillMatchesCpu) {
  // Exercises `gqa_ratio = 4` (`heads_per_wg = 4`), `D = 256`, `block_topk =
  // 16` (`prep_slices = 6` -> `splits = 3` for `S in {1, 5}` and `splits = 1`
  // for `S = 16`), boundary blocks, NaN in masked V, and fused post-op gate.
  const int H_q = 8, H_kv = 2, D = 256, cache_len = 128, block_topk = 16;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  for (int S : {1, 5, 16}) {
    ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                        ::ml_drift::CalculationsPrecision::kF32,
                                        storage);
    auto q = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D),
                               ::ml_drift::DataType::kFloat32);
    auto kc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                                ::ml_drift::DataType::kFloat32);
    auto vc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, D, cache_len),
                                ::ml_drift::DataType::kFloat32);
    auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, S, cache_len),
                                  ::ml_drift::DataType::kFloat32);
    auto attn_out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                                      ::ml_drift::DataType::kFloat32);
    auto gate = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                                  ::ml_drift::DataType::kFloat32);

    std::vector<int> selected_blocks(S * block_topk, -1);
    for (int qp = 0; qp < S; ++qp) {
      for (int k = 0; k < block_topk; ++k) {
        selected_blocks[qp * block_topk + k] =
            (k == 15 && qp == 0) ? 24 : (k + (qp % 6));
      }
    }
    ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                       ::ml_drift::DataType::kInt32>
        topk_cpu;
    topk_cpu.shape = ::ml_drift::BHWC(1, 1, S, block_topk);
    topk_cpu.data = selected_blocks;
    ::ml_drift::TensorDescriptor topk_desc(::ml_drift::DataType::kInt32,
                                           storage, ::ml_drift::Layout::kBHWC);
    topk_desc.UploadData(topk_cpu);
    auto topk = builder.AddConstantTensor(std::move(topk_desc));

    SparseSdpaTransposedAttributes attr{
        .compress_ratio = 4,
        .block_topk = block_topk,
        .scale = scale,
        .k_ts_idx = 2,
        .v_ts_idx = 3,
        .from_cache_update = false,
    };
    ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(
                    {q.id, kc.id, vc.id, topk.id, mask.id}, {attn_out.id}, attr,
                    &builder)
                    .ok());
    auto gated_out = builder.Multiplication(attn_out, gate);

    ::ml_drift::GpuModel gpu_model;
    ASSERT_TRUE(
        builder
            .GetGpuModel(
                std::vector<std::pair<uint32_t, uint32_t>>{{q.id, 0},
                                                           {kc.id, 1},
                                                           {vc.id, 2},
                                                           {mask.id, 3},
                                                           {gate.id, 4}},
                std::vector<std::pair<uint32_t, uint32_t>>{{gated_out.id, 0}},
                &gpu_model)
            .ok());

    std::vector<float> q_data = MakePatternData(H_q * S * D, 1 + S);
    std::vector<float> kc_data = MakePatternData(H_kv * cache_len * D, 7);
    std::vector<float> vc_data = MakePatternData(H_kv * D * cache_len, 13);
    std::vector<float> gate_data = MakePatternData(S * H_q * D, 19);
    for (int kvh = 0; kvh < H_kv; ++kvh) {
      for (int d = 0; d < D; ++d) {
        for (int t = 115; t < cache_len; ++t) {
          vc_data[(kvh * D + d) * cache_len + t] =
              std::numeric_limits<float>::quiet_NaN();
        }
      }
    }
    std::vector<float> mask_data(S * cache_len, -10000.0f);
    for (int qp = 0; qp < S; ++qp) {
      const int vis_end = 98 + qp;
      for (int t = 0; t <= vis_end; ++t) {
        mask_data[qp * cache_len + t] = 0.0f;
      }
    }

    std::vector<float> expected =
        ReferenceSparseGqa(q_data, kc_data, vc_data, selected_blocks, mask_data,
                           H_q, H_kv, S, D, cache_len, block_topk, scale);
    for (size_t i = 0; i < expected.size(); ++i) {
      expected[i] *= gate_data[i];
    }

    auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
      ::ml_drift::TensorFloat32 t;
      t.shape = shape;
      t.data = std::move(data);
      return t;
    };
    std::vector<::ml_drift::TensorFloat32> src_cpu = {
        make_tf32(::ml_drift::BHWC(1, H_q, S, D), q_data),
        make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), kc_data),
        make_tf32(::ml_drift::BHWC(1, H_kv, D, cache_len), vc_data),
        make_tf32(::ml_drift::BHWC(1, 1, S, cache_len), mask_data),
        make_tf32(::ml_drift::BHWC(1, S, H_q, D), gate_data),
    };
    ::ml_drift::TensorFloat32 out_cpu =
        make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
    std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_cpu};
    const absl::Status exec_status =
        exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
    ASSERT_TRUE(exec_status.ok()) << exec_status;
    EXPECT_THAT(out_cpu.data, Pointwise(FloatNear(1e-4f), expected));
  }
}

TEST_F(QsaCompositesKernelTest,
       IndexerShortContextFastPathAndLargePoolTopkMatchesCpu) {
  // Exercises both `end_blk_bound <= block_topk` (`start_pos_val = 18` -> 4
  // complete blocks <= `block_topk = 8`) and `end_blk_bound > block_topk`
  // (`start_pos_val = 142` -> 35 complete blocks > `block_topk = 8`) with
  // boolean mask, `index_n_heads = 8`, `D_idx = 32`, `max_blocks = 64`.
  const int H_idx = 8, D_idx = 32, R = 4, max_blocks = 64, cache_len = 256;
  const int rotary_dim = 16, block_topk = 8;
  const int H_q = 8, H_kv = 2, S = 1, D = 64;
  const float idx_scale = 1.0f / std::sqrt(static_cast<float>(D_idx));
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  for (int start_pos_val : {18, 142}) {
    ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                        ::ml_drift::CalculationsPrecision::kF32,
                                        storage);
    auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, S, H_idx, D_idx),
                                   ::ml_drift::DataType::kFloat32);
    auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, S, D_idx),
                                       ::ml_drift::DataType::kFloat32);
    auto ring_init = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                       ::ml_drift::DataType::kFloat32);
    auto pool_init =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                          ::ml_drift::DataType::kFloat32);
    auto ring_k = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                    ::ml_drift::DataType::kFloat32);
    auto block_k_pool =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                          ::ml_drift::DataType::kFloat32);
    builder.Copy(ring_init, ring_k);
    builder.Copy(pool_init, block_k_pool);
    auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(D_idx, 1, 1, 1),
                                      ::ml_drift::DataType::kFloat32);
    auto b_cos =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                          ::ml_drift::DataType::kFloat32);
    auto b_sin =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                          ::ml_drift::DataType::kFloat32);
    auto q_main = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D),
                                    ::ml_drift::DataType::kFloat32);
    auto kc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                                ::ml_drift::DataType::kFloat32);
    auto vc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, D, cache_len),
                                ::ml_drift::DataType::kFloat32);

    ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                       ::ml_drift::DataType::kInt32>
        start_pos_cpu;
    start_pos_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 1);
    start_pos_cpu.data = {start_pos_val};
    ::ml_drift::TensorDescriptor start_pos_desc(
        ::ml_drift::DataType::kInt32, storage, ::ml_drift::Layout::kBHWC);
    start_pos_desc.UploadData(start_pos_cpu);
    auto start_pos = builder.AddConstantTensor(std::move(start_pos_desc));

    std::vector<uint8_t> bool_mask_vec(cache_len, 0);
    std::vector<float> float_mask_ref(cache_len, -10000.0f);
    for (int t = 0; t <= start_pos_val; ++t) {
      bool_mask_vec[t] = 1;
      float_mask_ref[t] = 0.0f;
    }
    ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                       ::ml_drift::DataType::kBool>
        mask_cpu;
    mask_cpu.shape = ::ml_drift::BHWC(1, 1, S, cache_len);
    mask_cpu.data = bool_mask_vec;
    ::ml_drift::TensorDescriptor mask_desc(::ml_drift::DataType::kBool, storage,
                                           ::ml_drift::Layout::kBHWC);
    mask_desc.UploadData(mask_cpu);
    auto mask = builder.AddConstantTensor(std::move(mask_desc));

    auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, S, block_topk),
                                  ::ml_drift::DataType::kInt32);
    auto attn_out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                                      ::ml_drift::DataType::kFloat32);

    QsaIndexerUpdateAttributes idx_attr{
        .compress_ratio = R,
        .block_topk = block_topk,
        .rms_norm_eps = 1e-6f,
        .scale = idx_scale,
    };
    ASSERT_TRUE(BuildQsaIndexerUpdateGpuGraph(
                    {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
                     start_pos.id, mask.id},
                    {topk.id, ring_k.id, block_k_pool.id}, idx_attr, &builder)
                    .ok());

    SparseSdpaTransposedAttributes sdpa_attr{
        .compress_ratio = R,
        .block_topk = block_topk,
        .scale = attn_scale,
        .k_ts_idx = 2,
        .v_ts_idx = 3,
    };
    ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(
                    {q_main.id, kc.id, vc.id, topk.id, mask.id}, {attn_out.id},
                    sdpa_attr, &builder)
                    .ok());

    ::ml_drift::GpuModel gpu_model;
    ASSERT_TRUE(
        builder
            .GetGpuModel(
                std::vector<std::pair<uint32_t, uint32_t>>{{q_idx.id, 0},
                                                           {k_idx_new.id, 1},
                                                           {ring_init.id, 2},
                                                           {pool_init.id, 3},
                                                           {k_norm_w.id, 4},
                                                           {b_cos.id, 5},
                                                           {b_sin.id, 6},
                                                           {q_main.id, 7},
                                                           {kc.id, 8},
                                                           {vc.id, 9}},
                std::vector<std::pair<uint32_t, uint32_t>>{{attn_out.id, 0}},
                &gpu_model)
            .ok());

    std::vector<float> q_idx_data = MakePatternData(S * H_idx * D_idx, 2);
    std::vector<float> k_idx_new_data = MakePatternData(S * D_idx, 5);
    std::vector<float> ring_k_data = MakePatternData(R * D_idx, 9);
    std::vector<float> pool_data = MakePatternData(max_blocks * D_idx, 11);
    std::vector<float> k_norm_data(D_idx, 1.0f);
    std::vector<float> b_cos_data(max_blocks * rotary_dim, 1.0f);
    std::vector<float> b_sin_data(max_blocks * rotary_dim, 0.0f);
    std::vector<float> q_main_data = MakePatternData(H_q * S * D, 3);
    std::vector<float> kc_data = MakePatternData(H_kv * cache_len * D, 17);
    std::vector<float> vc_data = MakePatternData(H_kv * D * cache_len, 23);

    const int complete_blocks = (start_pos_val + 1) / R;
    std::vector<std::pair<float, int>> block_scores;
    for (int b = 0; b < complete_blocks; ++b) {
      float score = 0.0f;
      for (int h = 0; h < H_idx; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < D_idx; ++d) {
          dot += q_idx_data[h * D_idx + d] * pool_data[b * D_idx + d];
        }
        score += std::max(dot, 0.0f);
      }
      block_scores.push_back({score * idx_scale, b});
    }
    std::sort(block_scores.begin(), block_scores.end(),
              [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
              });
    std::vector<int> selected_blocks(block_topk, -1);
    for (int k = 0;
         k < std::min(block_topk, static_cast<int>(block_scores.size())); ++k) {
      selected_blocks[k] = block_scores[k].second;
    }
    std::vector<float> expected_attn = ReferenceSparseGqa(
        q_main_data, kc_data, vc_data, selected_blocks, float_mask_ref, H_q,
        H_kv, S, D, cache_len, block_topk, attn_scale);

    auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
      ::ml_drift::TensorFloat32 t;
      t.shape = shape;
      t.data = std::move(data);
      return t;
    };
    std::vector<::ml_drift::TensorFloat32> src_cpu = {
        make_tf32(::ml_drift::BHWC(1, S, H_idx, D_idx), q_idx_data),
        make_tf32(::ml_drift::BHWC(1, 1, S, D_idx), k_idx_new_data),
        make_tf32(::ml_drift::BHWC(1, 1, R, D_idx), ring_k_data),
        make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx), pool_data),
        make_tf32(::ml_drift::BHWC(D_idx, 1, 1, 1), k_norm_data),
        make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_cos_data),
        make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_sin_data),
        make_tf32(::ml_drift::BHWC(1, H_q, S, D), q_main_data),
        make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), kc_data),
        make_tf32(::ml_drift::BHWC(1, H_kv, D, cache_len), vc_data),
    };
    ::ml_drift::TensorFloat32 out_attn =
        make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
    std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_attn};

    const absl::Status exec_status =
        exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
    ASSERT_TRUE(exec_status.ok()) << exec_status;
    EXPECT_THAT(out_attn.data, Pointwise(FloatNear(1e-4f), expected_attn));
  }
}

TEST(QsaCompositesCodegenTest,
     SparseSdpaInt8KvCacheAssemblesAcrossAllFiveApis) {
  for (const ::ml_drift::GpuInfo& gpu_info : MakeAllFiveGpuApiInfos()) {
    for (auto [precision, dtype] :
         std::vector<std::pair<::ml_drift::CalculationsPrecision,
                               ::ml_drift::DataType>>{
             {::ml_drift::CalculationsPrecision::kF32,
              ::ml_drift::DataType::kFloat32},
             {::ml_drift::CalculationsPrecision::kF16,
              ::ml_drift::DataType::kFloat16}}) {
      for (bool bool_mask : {false, true}) {
        for (int seq_len : {1, 16}) {
          for (bool with_params : {false, true}) {
            ::ml_drift::GpuModelBuilder builder(
                gpu_info, /*hints=*/{}, precision,
                ::ml_drift::TensorStorageType::kBuffer);
            auto q =
                builder.AddTensor(::ml_drift::BHWC(1, 8, seq_len, 256), dtype);
            auto kc = builder.AddTensor(1, 2, 1024, 256,
                                        ::ml_drift::TensorStorageType::kBuffer,
                                        ::ml_drift::DataType::kUint8);
            auto vc = builder.AddTensor(1, 2, 256, 1024,
                                        ::ml_drift::TensorStorageType::kBuffer,
                                        ::ml_drift::DataType::kUint8);
            auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, seq_len, 16),
                                          ::ml_drift::DataType::kInt32);
            auto mask = builder.AddTensor(
                ::ml_drift::BHWC(1, 1, seq_len, 1024),
                bool_mask ? ::ml_drift::DataType::kBool : dtype);
            auto params = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 7),
                                            ::ml_drift::DataType::kInt32);
            auto out =
                builder.AddTensor(::ml_drift::BHWC(1, seq_len, 8, 256), dtype);

            SparseSdpaTransposedAttributes attr{
                .compress_ratio = 4,
                .block_topk = 16,
                .scale = 0.0625f,
                .k_ts_idx = 2,
                .v_ts_idx = 3,
                .from_cache_update = true,
                .kv_cache_dtype = ::ml_drift::DataType::kInt8,
                .scale_k = 0.02f,
                .scale_v = 0.03f,
            };
            std::vector<uint32_t> input_ids = {q.id, kc.id, vc.id, topk.id,
                                               mask.id};
            std::vector<std::pair<uint32_t, uint32_t>> graph_inputs = {
                {q.id, 0}, {kc.id, 1}, {vc.id, 2}, {topk.id, 3}, {mask.id, 4}};
            if (with_params) {
              input_ids.push_back(params.id);
              graph_inputs.push_back({params.id, 5});
            }
            ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(input_ids, {out.id},
                                                          attr, &builder)
                            .ok());
            ::ml_drift::GpuModel gpu_model;
            const absl::Status status = builder.GetGpuModel(
                graph_inputs,
                std::vector<std::pair<uint32_t, uint32_t>>{{out.id, 0}},
                &gpu_model);
            ASSERT_TRUE(status.ok()) << status;
            bool found_prepare = false;
            for (const auto& node : gpu_model.nodes) {
              if (node.name == "sparse_prepare_blocks") {
                found_prepare = true;
                EXPECT_EQ(node.inputs.size(), with_params ? 3 : 2);
              }
            }
            EXPECT_TRUE(found_prepare);
          }
        }
      }
    }
  }
}

TEST(QsaCompositesCodegenTest, SparseSdpaInt8KvCacheValidatesAttributes) {
  const ::ml_drift::GpuInfo gpu_info = MakeAllFiveGpuApiInfos()[0];
  auto build_with = [&](::ml_drift::DataType k_type,
                        ::ml_drift::DataType v_type,
                        const SparseSdpaTransposedAttributes& attr,
                        ::ml_drift::TensorStorageType k_storage =
                            ::ml_drift::TensorStorageType::kBuffer,
                        ::ml_drift::TensorStorageType v_storage =
                            ::ml_drift::TensorStorageType::kBuffer) {
    ::ml_drift::GpuModelBuilder builder(
        gpu_info, /*hints=*/{}, ::ml_drift::CalculationsPrecision::kF32,
        ::ml_drift::TensorStorageType::kBuffer);
    auto q = builder.AddTensor(::ml_drift::BHWC(1, 4, 1, 16),
                               ::ml_drift::DataType::kFloat32);
    auto kc = builder.AddTensor(::ml_drift::CreateBhwcTensorDescriptor(
        k_type, k_storage, ::ml_drift::BHWC(1, 2, 16, 16)));
    auto vc = builder.AddTensor(::ml_drift::CreateBhwcTensorDescriptor(
        v_type, v_storage, ::ml_drift::BHWC(1, 2, 16, 16)));
    auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 2),
                                  ::ml_drift::DataType::kInt32);
    auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 16),
                                  ::ml_drift::DataType::kBool);
    auto out = builder.AddTensor(::ml_drift::BHWC(1, 1, 4, 16),
                                 ::ml_drift::DataType::kFloat32);
    return BuildSparseSdpaTransposedGpuGraph(
        {q.id, kc.id, vc.id, topk.id, mask.id}, {out.id}, attr, &builder);
  };

  SparseSdpaTransposedAttributes valid_int8{
      .compress_ratio = 4,
      .block_topk = 2,
      .scale = 0.25f,
      .from_cache_update = true,
      .kv_cache_dtype = ::ml_drift::DataType::kInt8,
      .scale_k = 0.02f,
      .scale_v = 0.03f,
  };
  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kUint8, ::ml_drift::DataType::kFloat32,
      valid_int8)));

  SparseSdpaTransposedAttributes no_cache_update = valid_int8;
  no_cache_update.from_cache_update = false;
  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kUint8, ::ml_drift::DataType::kUint8,
      no_cache_update)));

  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kUint8, ::ml_drift::DataType::kUint8, valid_int8,
      ::ml_drift::TensorStorageType::kTexture2D,
      ::ml_drift::TensorStorageType::kBuffer)));
  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kUint8, ::ml_drift::DataType::kUint8, valid_int8,
      ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::TensorStorageType::kTexture2D)));

  SparseSdpaTransposedAttributes missing_scale = valid_int8;
  missing_scale.scale_k.reset();
  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kUint8, ::ml_drift::DataType::kUint8,
      missing_scale)));

  SparseSdpaTransposedAttributes bad_scale = valid_int8;
  bad_scale.scale_v = 0.0f;
  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kUint8, ::ml_drift::DataType::kUint8, bad_scale)));

  EXPECT_TRUE(absl::IsInvalidArgument(build_with(
      ::ml_drift::DataType::kFloat32, ::ml_drift::DataType::kFloat32,
      valid_int8)));
}

TEST(QsaCompositesCodegenTest, SparseSdpaTransposedValidatesParamsInput) {
  const ::ml_drift::GpuInfo gpu_info = MakeAllFiveGpuApiInfos()[0];
  auto build_with_params = [&](::ml_drift::DataType params_dtype,
                               int num_params, int query_start_param_idx) {
    ::ml_drift::GpuModelBuilder builder(gpu_info, /*hints=*/{},
                                        ::ml_drift::CalculationsPrecision::kF32,
                                        ::ml_drift::TensorStorageType::kBuffer);
    auto q = builder.AddTensor(::ml_drift::BHWC(1, 4, 1, 16),
                               ::ml_drift::DataType::kFloat32);
    auto kc = builder.AddTensor(::ml_drift::BHWC(1, 2, 16, 16),
                                ::ml_drift::DataType::kFloat32);
    auto vc = builder.AddTensor(::ml_drift::BHWC(1, 2, 16, 16),
                                ::ml_drift::DataType::kFloat32);
    auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 2),
                                  ::ml_drift::DataType::kInt32);
    auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, 1, 16),
                                  ::ml_drift::DataType::kBool);
    auto params =
        builder.AddTensor(::ml_drift::BHWC(1, 1, 1, num_params), params_dtype);
    auto out = builder.AddTensor(::ml_drift::BHWC(1, 1, 4, 16),
                                 ::ml_drift::DataType::kFloat32);
    SparseSdpaTransposedAttributes attr{
        .compress_ratio = 4,
        .block_topk = 2,
        .scale = 0.25f,
        .k_ts_idx = 2,
        .v_ts_idx = 3,
        .query_start_param_idx = query_start_param_idx,
    };
    return BuildSparseSdpaTransposedGpuGraph(
        {q.id, kc.id, vc.id, topk.id, mask.id, params.id}, {out.id}, attr,
        &builder);
  };

  EXPECT_TRUE(absl::IsInvalidArgument(
      build_with_params(::ml_drift::DataType::kFloat32, 4, 0)));
  EXPECT_TRUE(absl::IsInvalidArgument(
      build_with_params(::ml_drift::DataType::kInt32, 4, -1)));
  EXPECT_TRUE(absl::IsInvalidArgument(
      build_with_params(::ml_drift::DataType::kInt32, 4, 4)));
}

void RunSparseSdpaInt8KvCacheAccuracyTest(
    ::ml_drift::TestExecutionEnvironment* exec_env, int H_q, int H_kv, int S,
    int D, int cache_len, int block_topk,
    const std::vector<int>& selected_blocks, int visible_tokens, float scale_k,
    float scale_v, std::optional<int> query_start = std::nullopt,
    bool expect_match = true, bool bidirectional_prefix = false) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                      ::ml_drift::CalculationsPrecision::kF32,
                                      storage);
  auto q = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D),
                             ::ml_drift::DataType::kFloat32);
  auto src_k = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                                 ::ml_drift::DataType::kFloat32);
  auto src_v = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                                 ::ml_drift::DataType::kFloat32);
  auto kc = builder.AddTensor(1, H_kv, cache_len, D, storage,
                              ::ml_drift::DataType::kUint8);
  auto vc = builder.AddTensor(1, H_kv, D, cache_len, storage,
                              ::ml_drift::DataType::kUint8);
  auto out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                               ::ml_drift::DataType::kFloat32);

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      param_cpu;
  param_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 4);
  param_cpu.data = {0, cache_len, cache_len, 0};
  ::ml_drift::TensorDescriptor param_desc(::ml_drift::DataType::kInt32, storage,
                                          ::ml_drift::Layout::kBHWC);
  param_desc.UploadData(param_cpu);
  auto param_tensor = builder.AddConstantTensor(std::move(param_desc));

  ::ml_drift::OperationDef cache_op_def;
  cache_op_def.src_tensors = {src_k.tensor_desc, src_v.tensor_desc,
                              param_tensor.tensor_desc};
  cache_op_def.dst_tensors = {kc.tensor_desc, vc.tensor_desc};
  AddValuesToCacheAttributes cache_attr;
  cache_attr.kv_cache_batch_size = H_kv;
  cache_attr.cache_size = cache_len;
  cache_attr.head_size = D;
  cache_attr.kv_cache_dtype = ::ml_drift::DataType::kInt8;
  cache_attr.scale_k = scale_k;
  cache_attr.scale_v = scale_v;
  ::ml_drift::ir::IrOp cache_ir_op(::ml_drift::ir::IrOpId{0});
  cache_ir_op.name = kAddValuesToCacheType;
  cache_ir_op.attr = cache_attr;
  auto cache_op = CreateAddValuesToCacheFromNode(cache_op_def, cache_ir_op);
  ASSERT_TRUE(cache_op.ok()) << cache_op.status();
  builder.AddGpuOperation({src_k, src_v, param_tensor}, {kc, vc},
                          std::move(*cache_op), kAddValuesToCacheType);

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      topk_cpu;
  topk_cpu.shape = ::ml_drift::BHWC(1, 1, S, block_topk);
  topk_cpu.data = selected_blocks;
  ::ml_drift::TensorDescriptor topk_desc(::ml_drift::DataType::kInt32, storage,
                                         ::ml_drift::Layout::kBHWC);
  topk_desc.UploadData(topk_cpu);
  auto topk = builder.AddConstantTensor(std::move(topk_desc));

  std::vector<uint8_t> bool_mask_vec(S * cache_len, 0);
  std::vector<float> float_mask_ref(S * cache_len, -10000.0f);
  for (int qp = 0; qp < S; ++qp) {
    const int vis =
        std::min(cache_len, bidirectional_prefix ? (visible_tokens + S - 1)
                                                 : (visible_tokens + qp));
    for (int t = 0; t < vis; ++t) {
      bool_mask_vec[qp * cache_len + t] = 1;
      float_mask_ref[qp * cache_len + t] = 0.0f;
    }
  }
  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kBool>
      mask_cpu;
  mask_cpu.shape = ::ml_drift::BHWC(1, 1, S, cache_len);
  mask_cpu.data = bool_mask_vec;
  ::ml_drift::TensorDescriptor mask_desc(::ml_drift::DataType::kBool, storage,
                                         ::ml_drift::Layout::kBHWC);
  mask_desc.UploadData(mask_cpu);
  auto mask = builder.AddConstantTensor(std::move(mask_desc));

  SparseSdpaTransposedAttributes sdpa_attr{
      .compress_ratio = 4,
      .block_topk = block_topk,
      .scale = scale,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
      .from_cache_update = true,
      .kv_cache_dtype = ::ml_drift::DataType::kInt8,
      .scale_k = scale_k,
      .scale_v = scale_v,
  };
  std::vector<uint32_t> sdpa_input_ids = {q.id, kc.id, vc.id, topk.id, mask.id};
  if (query_start.has_value()) {
    // Runtime params as `odml.cache_update` receives them for the step that
    // holds the query rows: {write offset, active tokens, ...}.
    ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                       ::ml_drift::DataType::kInt32>
        sdpa_param_cpu;
    sdpa_param_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 4);
    sdpa_param_cpu.data = {*query_start, *query_start + S, *query_start + S, 0};
    ::ml_drift::TensorDescriptor sdpa_param_desc(
        ::ml_drift::DataType::kInt32, storage, ::ml_drift::Layout::kBHWC);
    sdpa_param_desc.UploadData(sdpa_param_cpu);
    auto sdpa_params = builder.AddConstantTensor(std::move(sdpa_param_desc));
    sdpa_input_ids.push_back(sdpa_params.id);
  }
  ASSERT_TRUE(BuildSparseSdpaTransposedGpuGraph(sdpa_input_ids, {out.id},
                                                sdpa_attr, &builder)
                  .ok());

  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(
      builder
          .GetGpuModel(std::vector<std::pair<uint32_t, uint32_t>>{
                           {q.id, 0}, {src_k.id, 1}, {src_v.id, 2}},
                       std::vector<std::pair<uint32_t, uint32_t>>{{out.id, 0}},
                       &gpu_model)
          .ok());

  std::vector<float> q_data = MakePatternData(H_q * S * D, 3);
  // Populate exact INT8-grid multiples of `scale_k` / `scale_v` so quantization
  // is exact and GPU output matches the FP32 CPU reference directly.
  std::vector<float> k_data(H_kv * cache_len * D, 0.0f);
  std::vector<float> src_v_data(H_kv * cache_len * D, 0.0f);
  std::vector<float> v_ref_data(H_kv * D * cache_len, 0.0f);
  for (int kvh = 0; kvh < H_kv; ++kvh) {
    for (int t = 0; t < cache_len; ++t) {
      for (int d = 0; d < D; ++d) {
        const int qk = ((kvh * 37 + t * 13 + d * 7) % 199) - 99;
        const int qv = ((kvh * 29 + t * 17 + d * 11) % 199) - 99;
        const float kf = static_cast<float>(qk) * scale_k;
        const float vf = static_cast<float>(qv) * scale_v;
        k_data[(kvh * cache_len + t) * D + d] = kf;
        src_v_data[(kvh * cache_len + t) * D + d] = vf;
        v_ref_data[(kvh * D + d) * cache_len + t] = vf;
      }
    }
  }

  std::vector<float> expected = ReferenceSparseGqa(
      q_data, k_data, v_ref_data, selected_blocks, float_mask_ref, H_q, H_kv, S,
      D, cache_len, block_topk, scale);

  auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };
  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tf32(::ml_drift::BHWC(1, H_q, S, D), q_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), k_data),
      make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D), src_v_data),
  };
  ::ml_drift::TensorFloat32 out_cpu =
      make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_cpu};
  const absl::Status exec_status =
      exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model);
  ASSERT_TRUE(exec_status.ok()) << exec_status;
  if (expect_match) {
    EXPECT_THAT(out_cpu.data, Pointwise(FloatNear(1e-4f), expected));
  } else {
    EXPECT_THAT(out_cpu.data, Not(Pointwise(FloatNear(1e-4f), expected)));
  }
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedInt8KvCacheMatchesCpuSinglePassLargeHeadDim) {
  // D = 160 (> 128 -> exercises second slice) and `prep_slices = 3` (`splits =
  // 1`), covering inline INT8 dequantization + `scale_v` in `SparseSdpaOp`.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/2, /*D=*/160, /*cache_len=*/16,
      /*block_topk=*/2, /*selected_blocks=*/{0, 2, 1, 2}, /*visible_tokens=*/13,
      /*scale_k=*/0.01f, /*scale_v=*/0.02f);
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedInt8KvCacheMatchesCpuSplitKv) {
  // S = 1 and block_topk = 12 (`prep_slices = 5 >= 4` -> `splits > 1`),
  // covering `SparseSdpaOp` split accumulation + `SparseFlashDecodeCombineOp`
  // `scale_v` folding.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/1, /*D=*/32, /*cache_len=*/64,
      /*block_topk=*/12,
      /*selected_blocks=*/{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      /*visible_tokens=*/51, /*scale_k=*/0.015f, /*scale_v=*/0.03f);
}

// The tests below pass the optional `params` input, which bounds the scan for
// partially visible slices to the tokens `[query_start, query_start + S]`. Row
// `r` of the causal mask shows `visible_tokens + r` tokens, so query row 0 is
// at cache position `visible_tokens - 1`.

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedWithParamsMatchesCpuOnDecode) {
  // The partially visible slice 12 (tokens 48..50) is not in `topk`, so it
  // only contributes when the bounded scan finds it. `splits > 1`.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/1, /*D=*/32, /*cache_len=*/64,
      /*block_topk=*/12,
      /*selected_blocks=*/{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      /*visible_tokens=*/51, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/50);
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedWithParamsMatchesCpuOnDecodeAtSliceBoundary) {
  // 52 visible tokens end exactly on a slice boundary, so no slice is
  // partially visible and slice 12 is dropped because it is not in `topk`.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/1, /*D=*/32, /*cache_len=*/64,
      /*block_topk=*/12,
      /*selected_blocks=*/{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      /*visible_tokens=*/52, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/51);
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedWithParamsMatchesCpuOnPrefillInLongCache) {
  // 256 cache slices (more than the 64 threads of the scan work group) and 8
  // query rows at cache positions 517..524, whose partially visible slices are
  // 129, 129, none, 130, 130, 130, none, 131. Rows 1 and 4 also select their
  // partially visible slice in `topk`, which must not be attended twice.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/8, /*D=*/32, /*cache_len=*/1024,
      /*block_topk=*/4,
      /*selected_blocks=*/{0,   7,   100, 128, 3,   129, 64, -1, 1,  50, 127,
                           128, 2,   9,   77,  129, 130, 5,  6,  7,  11, 12,
                           13,  129, 0,   60,  120, 130, 4,  8,  16, 32},
      /*visible_tokens=*/518, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/517);
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedWithParamsMatchesCpuOnBidirectionalPrefix) {
  // All 5 rows share prefix visibility [0, 522) (e.g., bidirectional vision
  // chunk at positions 517..521): partially visible slice 130 is still within
  // `[query_start / 4, (query_start + S) / 4]`.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/5, /*D=*/32, /*cache_len=*/1024,
      /*block_topk=*/4,
      /*selected_blocks=*/{0,  7,   100, 128, 1,  50, 127, 128, 2,  9,
                           77, 129, 3,   11,  12, 13, 4,   8,   16, 32},
      /*visible_tokens=*/518, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/517, /*expect_match=*/true,
      /*bidirectional_prefix=*/true);
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedWithParamsMatchesCpuAtCacheStartAndEnd) {
  // Query rows at cache positions 0..1: the scan starts at slice 0.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/2, /*D=*/32, /*cache_len=*/64,
      /*block_topk=*/2, /*selected_blocks=*/{-1, -1, 3, -1},
      /*visible_tokens=*/1, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/0);
  // Query rows at cache positions 60..63: the scan is clamped to the last
  // slice, and the last row sees the whole cache.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/4, /*D=*/32, /*cache_len=*/64,
      /*block_topk=*/2, /*selected_blocks=*/{0, 14, 1, 13, 2, 15, 3, 9},
      /*visible_tokens=*/61, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/60);
}

TEST_F(QsaCompositesKernelTest,
       SparseSdpaTransposedParamsBoundTheScanForPartiallyVisibleSlices) {
  // Same inputs as `...WithParamsMatchesCpuOnDecode`, but `params` places the
  // query at cache position 8: the scan covers slice 2 only and misses the
  // partially visible slice 12, so the output differs from the reference.
  RunSparseSdpaInt8KvCacheAccuracyTest(
      exec_env, /*H_q=*/4, /*H_kv=*/2, /*S=*/1, /*D=*/32, /*cache_len=*/64,
      /*block_topk=*/12,
      /*selected_blocks=*/{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
      /*visible_tokens=*/51, /*scale_k=*/0.015f, /*scale_v=*/0.03f,
      /*query_start=*/8, /*expect_match=*/false);
}

TEST_F(QsaCompositesKernelTest,
       IndexerUpdateTiledPrefillAndNonMultipleOf4BlocksMatchesSingleTile) {
  // Exercises both non-multiple-of-4 `max_blocks = 13` (`score_slices = 4`,
  // trailing padding lanes in packed `scores_tmp`) and multi-tile `seq_len`
  // (`S = 6`, forced into 3 tiles of 2 via `max_buffer_size` cap + `Concat`).
  const int S = 6, H_idx = 4, D_idx = 16, R = 4, max_blocks = 13;
  const int cache_len = max_blocks * R;
  const int rotary_dim = 8, block_topk = 3;
  const int H_q = 4, H_kv = 2, D = 16;
  const float idx_scale = 1.0f / std::sqrt(static_cast<float>(D_idx));
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;

  auto run_model = [&](bool force_tiling) -> std::vector<float> {
    ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                        ::ml_drift::CalculationsPrecision::kF32,
                                        storage);
    auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, S, H_idx, D_idx),
                                   ::ml_drift::DataType::kFloat32);
    auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, S, D_idx),
                                       ::ml_drift::DataType::kFloat32);
    auto ring_init = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                       ::ml_drift::DataType::kFloat32);
    auto pool_init =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                          ::ml_drift::DataType::kFloat32);
    auto ring_k = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                    ::ml_drift::DataType::kFloat32);
    auto block_k_pool =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                          ::ml_drift::DataType::kFloat32);
    builder.Copy(ring_init, ring_k);
    builder.Copy(pool_init, block_k_pool);
    auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(D_idx, 1, 1, 1),
                                      ::ml_drift::DataType::kFloat32);
    auto b_cos =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                          ::ml_drift::DataType::kFloat32);
    auto b_sin =
        builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                          ::ml_drift::DataType::kFloat32);
    ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                       ::ml_drift::DataType::kInt32>
        start_pos_cpu;
    start_pos_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 1);
    start_pos_cpu.data = {40};
    ::ml_drift::TensorDescriptor start_pos_desc(
        ::ml_drift::DataType::kInt32, storage, ::ml_drift::Layout::kBHWC);
    start_pos_desc.UploadData(start_pos_cpu);
    auto start_pos = builder.AddConstantTensor(std::move(start_pos_desc));
    auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, S, cache_len),
                                  ::ml_drift::DataType::kFloat32);
    auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, S, block_topk),
                                  ::ml_drift::DataType::kInt32);
    auto q_main = builder.AddTensor(::ml_drift::BHWC(1, H_q, S, D),
                                    ::ml_drift::DataType::kFloat32);
    auto kc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, cache_len, D),
                                ::ml_drift::DataType::kFloat32);
    auto vc = builder.AddTensor(::ml_drift::BHWC(1, H_kv, D, cache_len),
                                ::ml_drift::DataType::kFloat32);
    auto attn_out = builder.AddTensor(::ml_drift::BHWC(1, S, H_q, D),
                                      ::ml_drift::DataType::kFloat32);

    QsaIndexerUpdateAttributes idx_attr{
        .compress_ratio = R,
        .block_topk = block_topk,
        .rms_norm_eps = 1e-6f,
        .scale = idx_scale,
    };
    // `score_slices = 4` -> `row_bytes = 64`; budget `128` -> `tile_seq_len =
    // 2` (3 tiles for `S = 6`).
    const uint64_t scores_budget = force_tiling ? 128 : (uint64_t{64} << 20);
    EXPECT_TRUE(BuildQsaIndexerUpdateGpuGraph(
                    {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
                     start_pos.id, mask.id},
                    {topk.id, ring_k.id, block_k_pool.id}, idx_attr, &builder,
                    scores_budget)
                    .ok());

    SparseSdpaTransposedAttributes sdpa_attr{
        .compress_ratio = R,
        .block_topk = block_topk,
        .scale = attn_scale,
        .k_ts_idx = 2,
        .v_ts_idx = 3,
        .from_cache_update = false,
    };
    EXPECT_TRUE(BuildSparseSdpaTransposedGpuGraph(
                    {q_main.id, kc.id, vc.id, topk.id, mask.id}, {attn_out.id},
                    sdpa_attr, &builder)
                    .ok());

    ::ml_drift::GpuModel gpu_model;
    EXPECT_TRUE(
        builder
            .GetGpuModel(
                std::vector<std::pair<uint32_t, uint32_t>>{{q_idx.id, 0},
                                                           {k_idx_new.id, 1},
                                                           {ring_init.id, 2},
                                                           {pool_init.id, 3},
                                                           {k_norm_w.id, 4},
                                                           {b_cos.id, 5},
                                                           {b_sin.id, 6},
                                                           {mask.id, 7},
                                                           {q_main.id, 8},
                                                           {kc.id, 9},
                                                           {vc.id, 10}},
                std::vector<std::pair<uint32_t, uint32_t>>{{attn_out.id, 0}},
                &gpu_model)
            .ok());

    int score_nodes = 0;
    for (const auto& node : gpu_model.nodes) {
      if (node.name == "qsa_score") ++score_nodes;
    }
    EXPECT_EQ(score_nodes, force_tiling ? 3 : 1);

    std::vector<float> mask_data(S * cache_len, -10000.0f);
    for (int qp = 0; qp < S; ++qp) {
      for (int t = 0; t <= 40 + qp; ++t) {
        mask_data[qp * cache_len + t] = 0.0f;
      }
    }
    auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
      ::ml_drift::TensorFloat32 t;
      t.shape = shape;
      t.data = std::move(data);
      return t;
    };
    std::vector<::ml_drift::TensorFloat32> src_cpu = {
        make_tf32(::ml_drift::BHWC(1, S, H_idx, D_idx),
                  MakePatternData(S * H_idx * D_idx, 1)),
        make_tf32(::ml_drift::BHWC(1, 1, S, D_idx),
                  MakePatternData(S * D_idx, 3)),
        make_tf32(::ml_drift::BHWC(1, 1, R, D_idx),
                  MakePatternData(R * D_idx, 5)),
        make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                  MakePatternData(max_blocks * D_idx, 7)),
        make_tf32(::ml_drift::BHWC(D_idx, 1, 1, 1), MakePatternData(D_idx, 9)),
        make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                  std::vector<float>(max_blocks * rotary_dim, 1.0f)),
        make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                  std::vector<float>(max_blocks * rotary_dim, 0.0f)),
        make_tf32(::ml_drift::BHWC(1, 1, S, cache_len), mask_data),
        make_tf32(::ml_drift::BHWC(1, H_q, S, D),
                  MakePatternData(H_q * S * D, 13)),
        make_tf32(::ml_drift::BHWC(1, H_kv, cache_len, D),
                  MakePatternData(H_kv * cache_len * D, 17)),
        make_tf32(::ml_drift::BHWC(1, H_kv, D, cache_len),
                  MakePatternData(H_kv * D * cache_len, 19)),
    };
    ::ml_drift::TensorFloat32 out_attn =
        make_tf32(::ml_drift::BHWC(1, S, H_q, D), {});
    std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_attn};
    EXPECT_TRUE(exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model).ok());
    return out_attn.data;
  };

  std::vector<float> single_tile = run_model(/*force_tiling=*/false);
  std::vector<float> multi_tile = run_model(/*force_tiling=*/true);
  EXPECT_THAT(multi_tile, Pointwise(FloatNear(1e-5f), single_tile));
}

TEST_F(QsaCompositesKernelTest, QsaScoreGridStridePrefillMatchesCpu) {
  // Forces multiple grid-stride iterations in `QsaScoreOp`:
  // `S = 256` -> `max_wgs_x = 4`, `grid_x = 256`, `slice_stride = 256`.
  // `max_blocks = 1280` -> `score_slices = 320` (> `slice_stride = 256`), so
  // threads `bs0 < 64` execute 2 grid-stride iterations while reusing `smem_q`.
  const int S = 256, H_idx = 2, D_idx = 16, R = 4, max_blocks = 1280;
  const int cache_len = max_blocks * R;
  const int rotary_dim = 8, block_topk = 4;
  const float idx_scale = 1.0f / std::sqrt(static_cast<float>(D_idx));
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;
  // `start_pos = 4200` -> `start_blk = 1050`, so blocks 1030..1045 (slices
  // 257..261, all >= `slice_stride = 256`) stay intact in `pool_data`.
  const int start_pos_val = 4200;

  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), /*hints=*/{},
                                      ::ml_drift::CalculationsPrecision::kF32,
                                      storage);
  auto q_idx = builder.AddTensor(::ml_drift::BHWC(1, S, H_idx, D_idx),
                                 ::ml_drift::DataType::kFloat32);
  auto k_idx_new = builder.AddTensor(::ml_drift::BHWC(1, 1, S, D_idx),
                                     ::ml_drift::DataType::kFloat32);
  auto ring_init = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                     ::ml_drift::DataType::kFloat32);
  auto pool_init =
      builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                        ::ml_drift::DataType::kFloat32);
  auto ring_k = builder.AddTensor(::ml_drift::BHWC(1, 1, R, D_idx),
                                  ::ml_drift::DataType::kFloat32);
  auto block_k_pool =
      builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, D_idx),
                        ::ml_drift::DataType::kFloat32);
  builder.Copy(ring_init, ring_k);
  builder.Copy(pool_init, block_k_pool);
  auto k_norm_w = builder.AddTensor(::ml_drift::BHWC(D_idx, 1, 1, 1),
                                    ::ml_drift::DataType::kFloat32);
  auto b_cos = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                                 ::ml_drift::DataType::kFloat32);
  auto b_sin = builder.AddTensor(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim),
                                 ::ml_drift::DataType::kFloat32);
  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      start_pos_cpu;
  start_pos_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 1);
  start_pos_cpu.data = {start_pos_val};
  ::ml_drift::TensorDescriptor start_pos_desc(::ml_drift::DataType::kInt32,
                                              storage,
                                              ::ml_drift::Layout::kBHWC);
  start_pos_desc.UploadData(start_pos_cpu);
  auto start_pos = builder.AddConstantTensor(std::move(start_pos_desc));
  auto mask = builder.AddTensor(::ml_drift::BHWC(1, 1, S, cache_len),
                                ::ml_drift::DataType::kFloat32);
  auto topk = builder.AddTensor(::ml_drift::BHWC(1, 1, S, block_topk),
                                ::ml_drift::DataType::kInt32);

  QsaIndexerUpdateAttributes idx_attr{
      .compress_ratio = R,
      .block_topk = block_topk,
      .rms_norm_eps = 1e-6f,
      .scale = idx_scale,
  };
  ASSERT_TRUE(BuildQsaIndexerUpdateGpuGraph(
                  {q_idx.id, k_idx_new.id, k_norm_w.id, b_cos.id, b_sin.id,
                   start_pos.id, mask.id},
                  {topk.id, ring_k.id, block_k_pool.id}, idx_attr, &builder)
                  .ok());
  auto topk_f32 = builder.Cast(topk, ::ml_drift::DataType::kFloat32);

  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(
      builder
          .GetGpuModel(
              std::vector<std::pair<uint32_t, uint32_t>>{{q_idx.id, 0},
                                                         {k_idx_new.id, 1},
                                                         {ring_init.id, 2},
                                                         {pool_init.id, 3},
                                                         {k_norm_w.id, 4},
                                                         {b_cos.id, 5},
                                                         {b_sin.id, 6},
                                                         {mask.id, 7}},
              std::vector<std::pair<uint32_t, uint32_t>>{{topk_f32.id, 0}},
              &gpu_model)
          .ok());

  for (const auto& node : gpu_model.nodes) {
    if (node.name == "qsa_score") {
      std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
      node.gpu_operation->GetPossibleDispatches(
          ::ml_drift::TuningType::kFast, exec_env->GetGpuInfo(),
          ::ml_drift::KernelInfo{}, &dispatches);
      ASSERT_EQ(dispatches.size(), 1);
      EXPECT_EQ(dispatches[0].work_groups_count, ::ml_drift::int3(4, S, 1));
    }
  }

  // Place distinct high-scoring vectors in blocks beyond slice 256 (blocks
  // 1030, 1035, 1040, 1045) so iteration 2 must execute to find the top-4.
  std::vector<float> q_idx_data(S * H_idx * D_idx, 1.0f);
  std::vector<float> k_idx_new_data(S * D_idx, 0.01f);
  std::vector<float> ring_k_data(R * D_idx, 0.0f);
  std::vector<float> pool_data(max_blocks * D_idx, 0.01f);
  const std::vector<int> target_blocks = {1030, 1035, 1040, 1045};
  for (int i = 0; i < 4; ++i) {
    for (int d = 0; d < D_idx; ++d) {
      pool_data[target_blocks[i] * D_idx + d] = 10.0f + static_cast<float>(i);
    }
  }
  std::vector<float> k_norm_data(D_idx, 1.0f);
  std::vector<float> b_cos_data(max_blocks * rotary_dim, 1.0f);
  std::vector<float> b_sin_data(max_blocks * rotary_dim, 0.0f);
  std::vector<float> mask_data(S * cache_len, -10000.0f);
  for (int qp = 0; qp < S; ++qp) {
    for (int t = 0; t <= start_pos_val + qp; ++t) {
      mask_data[qp * cache_len + t] = 0.0f;
    }
  }

  auto make_tf32 = [](::ml_drift::BHWC shape, std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };
  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tf32(::ml_drift::BHWC(1, S, H_idx, D_idx), q_idx_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, D_idx), k_idx_new_data),
      make_tf32(::ml_drift::BHWC(1, 1, R, D_idx), ring_k_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, D_idx), pool_data),
      make_tf32(::ml_drift::BHWC(D_idx, 1, 1, 1), k_norm_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_cos_data),
      make_tf32(::ml_drift::BHWC(1, 1, max_blocks, rotary_dim), b_sin_data),
      make_tf32(::ml_drift::BHWC(1, 1, S, cache_len), mask_data),
  };
  ::ml_drift::TensorFloat32 out_topk =
      make_tf32(::ml_drift::BHWC(1, 1, S, block_topk), {});
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_topk};
  ASSERT_TRUE(exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model).ok());

  for (int qp : {0, 127, 255}) {
    std::vector<int> selected;
    for (int k = 0; k < block_topk; ++k) {
      selected.push_back(
          static_cast<int>(std::lround(out_topk.data[qp * block_topk + k])));
    }
    std::sort(selected.begin(), selected.end());
    EXPECT_EQ(selected, target_blocks) << "mismatch at query row " << qp;
  }
}

}  // namespace
}  // namespace litert::ml_drift
