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

#include "litert/vendors/nvidia/compiler/decode_attention_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/global_attention.h"

namespace litert::nvidia {
namespace {

// Descriptor-only tests: malformed buffers must be rejected before CUDA work.
class DecodeAttentionPluginTest : public testing::Test {
 protected:
  void SetUp() override {
    plugin_.reset(CreateDecodeAttentionPlugin(-1.0e9f));
    ASSERT_NE(plugin_, nullptr);
    runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin_->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime_, nullptr);
    inputs_[0].dims = nvinfer1::Dims4{1, 8, 4, 512};
    inputs_[0].type = nvinfer1::DataType::kBF16;
    inputs_[1].dims = nvinfer1::Dims4{1, 8, 32768, 512};
    inputs_[1].type = nvinfer1::DataType::kHALF;
    inputs_[2] = inputs_[1];
    inputs_[3].dims = nvinfer1::Dims4{1, 1, 1, 32768};
    inputs_[3].type = nvinfer1::DataType::kBOOL;
    for (auto& input : inputs_) input.format = nvinfer1::TensorFormat::kLINEAR;
    output_ = inputs_[0];
  }

  int ShapeStatus() {
    return runtime_->onShapeChange(inputs_.data(), inputs_.size(), &output_, 1);
  }

  std::unique_ptr<nvinfer1::IPluginV3> plugin_;
  nvinfer1::IPluginV3OneRuntime* runtime_ = nullptr;
  std::array<nvinfer1::PluginTensorDesc, 4> inputs_{};
  nvinfer1::PluginTensorDesc output_{};
};

TEST_F(DecodeAttentionPluginTest, AcceptsSupportedShapesAndTypes) {
  for (auto type : {nvinfer1::DataType::kHALF, nvinfer1::DataType::kBF16}) {
    for (int depth : {128, 256, 512}) {
      for (int rows : {1, 4, 16}) {
        inputs_[0].type = type;
        inputs_[0].dims.d[2] = rows;
        for (int i = 0; i < 3; ++i) inputs_[i].dims.d[3] = depth;
        output_ = inputs_[0];
        for (int mask_rows : {1, rows}) {
          inputs_[3].dims.d[2] = mask_rows;
          EXPECT_EQ(ShapeStatus(), 0);
        }
      }
    }
  }
}

TEST_F(DecodeAttentionPluginTest, AcceptsSingleHeadRowsInMultiplesOf16) {
  // Decode (16 query rows) and prefill (16 rows per prompt token) over a
  // single-head cache of depth 512; mask row r % mask_rows serves row r.
  inputs_[1].dims = nvinfer1::Dims4{1, 1, 32768, 512};
  inputs_[2] = inputs_[1];
  for (auto type : {nvinfer1::DataType::kHALF, nvinfer1::DataType::kBF16}) {
    for (int tokens : {1, 8, 128, 1024}) {
      inputs_[0].type = type;
      inputs_[0].dims = nvinfer1::Dims4{1, 1, 16 * tokens, 512};
      output_ = inputs_[0];
      for (int mask_rows : {1, tokens, 16 * tokens}) {
        inputs_[3].dims.d[2] = mask_rows;
        EXPECT_EQ(ShapeStatus(), 0)
            << "tokens=" << tokens << " mask_rows=" << mask_rows;
      }
    }
  }
}

TEST_F(DecodeAttentionPluginTest, RejectsUnsupportedSingleHeadShapes) {
  inputs_[1].dims = nvinfer1::Dims4{1, 1, 32768, 512};
  inputs_[2] = inputs_[1];
  inputs_[0].dims = nvinfer1::Dims4{1, 1, 48, 512};
  output_ = inputs_[0];
  inputs_[3].dims.d[2] = 5;  // Does not divide the rows.
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[0].dims.d[2] = 24;  // More than 16 rows, not a multiple of 16.
  output_ = inputs_[0];
  inputs_[3].dims.d[2] = 1;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[0].dims = nvinfer1::Dims4{1, 1, 32, 256};  // Depth 256.
  output_ = inputs_[0];
  inputs_[1].dims.d[3] = 256;
  inputs_[2] = inputs_[1];
  EXPECT_NE(ShapeStatus(), 0);
  // Two cache heads run the tensor-core kernel once per head (Gemma 4
  // 26B-A4B's global layers), still with rows the mask rows divide.
  inputs_[0].dims = nvinfer1::Dims4{1, 2, 32, 512};
  output_ = inputs_[0];
  inputs_[1].dims = nvinfer1::Dims4{1, 2, 32768, 512};
  inputs_[2] = inputs_[1];
  EXPECT_EQ(ShapeStatus(), 0);
  inputs_[0].dims.d[2] = 24;
  output_ = inputs_[0];
  EXPECT_NE(ShapeStatus(), 0);
}

TEST_F(DecodeAttentionPluginTest, RowTokensTakeAFewTokensOfSeveralHeads) {
  // Gemma 4 26B's verify step: two KV heads of depth 512 with eight query
  // heads each, and the four of its five tokens that fill 16-row tiles.
  const LiteRtNvidiaInt8CacheParams int8 = {0.01f, -3, 0.02f, 4,
                                            /*value_columns=*/true};
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, /*new_keys=*/true, nullptr,
                                        /*window=*/0, /*row_tokens=*/4),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, &int8, 0, 4), nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, 0, -1),
            nullptr);
  plugin_.reset(CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, 0, 4));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime_, nullptr);
  inputs_[0].dims = nvinfer1::Dims4{1, 2, 32, 512};
  inputs_[1].dims = nvinfer1::Dims4{1, 2, 32768, 512};
  inputs_[2] = inputs_[1];
  output_ = inputs_[0];
  for (int mask_rows : {1, 4}) {
    inputs_[3].dims.d[2] = mask_rows;
    EXPECT_EQ(ShapeStatus(), 0) << "mask_rows=" << mask_rows;
  }
  // The workspace holds the partial sums of both tiles at a 16-row launch's
  // split count.
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin_->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  std::array<nvinfer1::DynamicPluginTensorDesc, 4> dynamic{};
  for (int i = 0; i < 4; ++i) {
    dynamic[i].desc = inputs_[i];
    dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs_[i].dims;
  }
  nvinfer1::DynamicPluginTensorDesc dynamic_output{};
  dynamic_output.desc = output_;
  EXPECT_EQ(
      build->getWorkspaceSize(dynamic.data(), 4, &dynamic_output, 1),
      LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(32, 4, 4, 32768, 512));
  // A mask of two rows is neither shared nor a row per token; ten or six
  // heads do not fill a tile; the kernel takes depth 512 alone.
  inputs_[3].dims.d[2] = 2;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[3].dims.d[2] = 4;
  for (int rows : {40, 24}) {
    inputs_[0].dims.d[2] = rows;
    output_ = inputs_[0];
    EXPECT_NE(ShapeStatus(), 0) << "rows=" << rows;
  }
  inputs_[0].dims.d[2] = 32;
  for (int i = 0; i < 3; ++i) inputs_[i].dims.d[3] = 256;
  output_ = inputs_[0];
  EXPECT_NE(ShapeStatus(), 0);
  // Any number of tokens is one launch for the KV heads: the five of the
  // verify step (40 rows a KV head) and the one of a decode step (8 rows),
  // with a mask row per token or one for all, in that launch's workspace.
  for (int i = 0; i < 3; ++i) inputs_[i].dims.d[3] = 512;
  for (int row_tokens : {1, 5}) {
    plugin_.reset(
        CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, 0, row_tokens));
    ASSERT_NE(plugin_, nullptr);
    runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin_->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime_, nullptr);
    build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        plugin_->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kBUILD));
    ASSERT_NE(build, nullptr);
    inputs_[0].dims = nvinfer1::Dims4{1, 2, 8 * row_tokens, 512};
    output_ = inputs_[0];
    dynamic_output.desc = output_;
    for (int mask_rows : {1, row_tokens}) {
      SCOPED_TRACE(::testing::Message() << "row_tokens=" << row_tokens
                                        << " mask_rows=" << mask_rows);
      inputs_[3].dims.d[2] = mask_rows;
      EXPECT_EQ(ShapeStatus(), 0);
      for (int i = 0; i < 4; ++i) {
        dynamic[i].desc = inputs_[i];
        dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs_[i].dims;
      }
      const size_t workspace =
          build->getWorkspaceSize(dynamic.data(), 4, &dynamic_output, 1);
      EXPECT_GT(workspace, 0u);
      EXPECT_EQ(workspace,
                LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
                    2, 8 * row_tokens, row_tokens, mask_rows, 32768, 512));
    }
  }
}

// The value of FP16 bits.
double HalfValue(uint16_t bits) {
  const int exponent = (bits >> 10) & 0x1f;
  const int mantissa = bits & 0x3ff;
  const double magnitude = exponent == 0
                               ? std::ldexp(mantissa, -24)
                               : std::ldexp(mantissa + 1024, exponent - 25);
  return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

// The value of BF16 bits: the upper half of a float's.
double Bf16Value(uint16_t bits) {
  const uint32_t word = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

TEST_F(DecodeAttentionPluginTest, RowTokensEnqueueMatchesReference) {
  // The verify step's attention through the plugin: five tokens of eight
  // query heads on each of two KV heads of depth 512 (q [1, 2, 40, 512] BF16)
  // over 4096 keys, a mask row per token. Every output row is compared with
  // softmax(select(mask, q . k, fill)) . v over the whole cache in FP64: it
  // may be off by half a unit of BF16 (the rounding of the result) plus 1e-4
  // of the larger of 1 and the row's largest value. The CUDA runtime's
  // declarations are those the plugin's header brings for its own interface.
  int device = 0;
  int major = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device) != cudaSuccess ||
      major < 8) {
    GTEST_SKIP() << "Requires a GPU of compute capability 8.0 or newer.";
  }
  constexpr int kKvHeads = 2;
  constexpr int kQueryHeads = 8;
  constexpr int kTokens = 5;
  constexpr int kRows = kQueryHeads * kTokens;
  constexpr int kSeq = 4096;
  constexpr int kDepth = 512;
  constexpr float kFill = -1.0e4f;
  uint32_t state = 2463534242u;
  const auto next = [&]() -> uint32_t {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  // BF16 queries of magnitude in [1/16, 1) that FP16, in which the kernel
  // multiplies them, holds exactly; FP16 keys in [1/32, 1/2) and values in
  // [1/4, 4), of either sign.
  std::vector<uint16_t> q(static_cast<size_t>(kKvHeads) * kRows * kDepth);
  for (uint16_t& bits : q) {
    const uint32_t r = next();
    bits = static_cast<uint16_t>(((r & 1u) << 15) |
                                 ((123u + ((r >> 1) & 3u)) << 7) |
                                 ((r >> 8) & 0x7fu));
  }
  std::vector<uint16_t> k(static_cast<size_t>(kKvHeads) * kSeq * kDepth);
  std::vector<uint16_t> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    const uint32_t r = next();
    k[i] = static_cast<uint16_t>(((r & 1u) << 15) |
                                 ((10u + ((r >> 1) & 3u)) << 10) |
                                 ((r >> 8) & 0x3ffu));
    const uint32_t s = next();
    v[i] = static_cast<uint16_t>(((s & 1u) << 15) |
                                 ((13u + ((s >> 1) & 3u)) << 10) |
                                 ((s >> 8) & 0x3ffu));
  }
  // Token t sees the keys up to 3000 + t, but for every seventh.
  std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0);
  for (int t = 0; t < kTokens; ++t) {
    for (int j = 0; j <= 3000 + t; ++j) {
      mask[static_cast<size_t>(t) * kSeq + j] = j % 7 != 6;
    }
  }

  plugin_.reset(CreateDecodeAttentionPlugin(kFill, false, nullptr, 0, kTokens));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime_, nullptr);
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin_->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  inputs_[0].dims = nvinfer1::Dims4{1, kKvHeads, kRows, kDepth};
  inputs_[0].type = nvinfer1::DataType::kBF16;
  inputs_[1].dims = nvinfer1::Dims4{1, kKvHeads, kSeq, kDepth};
  inputs_[2] = inputs_[1];
  inputs_[3].dims = nvinfer1::Dims4{1, 1, kTokens, kSeq};
  output_ = inputs_[0];
  ASSERT_EQ(ShapeStatus(), 0);
  std::array<nvinfer1::DynamicPluginTensorDesc, 4> dynamic{};
  for (int i = 0; i < 4; ++i) {
    dynamic[i].desc = inputs_[i];
    dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs_[i].dims;
  }
  nvinfer1::DynamicPluginTensorDesc dynamic_output{};
  dynamic_output.desc = output_;
  const size_t workspace_bytes =
      build->getWorkspaceSize(dynamic.data(), 4, &dynamic_output, 1);
  ASSERT_GT(workspace_bytes, 0u);

  struct Buffer {
    const void* host;
    size_t bytes;
  };
  const size_t out_bytes = q.size() * sizeof(uint16_t);
  const std::array<Buffer, 6> buffers = {{
      {q.data(), out_bytes},
      {k.data(), k.size() * sizeof(uint16_t)},
      {v.data(), v.size() * sizeof(uint16_t)},
      {mask.data(), mask.size()},
      {nullptr, out_bytes},
      {nullptr, workspace_bytes},
  }};
  std::array<void*, 6> on_device{};
  for (size_t i = 0; i < buffers.size(); ++i) {
    ASSERT_EQ(cudaMalloc(&on_device[i], buffers[i].bytes), cudaSuccess);
    if (buffers[i].host != nullptr) {
      ASSERT_EQ(cudaMemcpy(on_device[i], buffers[i].host, buffers[i].bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
  }
  ASSERT_EQ(cudaMemset(on_device[4], 0xff, out_bytes), cudaSuccess);
  const std::array<const void*, 4> input_buffers = {on_device[0], on_device[1],
                                                    on_device[2], on_device[3]};
  void* output_buffer = on_device[4];
  ASSERT_EQ(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                              &output_buffer, on_device[5], /*stream=*/nullptr),
            0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> out(q.size());
  ASSERT_EQ(
      cudaMemcpy(out.data(), on_device[4], out_bytes, cudaMemcpyDeviceToHost),
      cudaSuccess);
  for (void* pointer : on_device) {
    EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }

  std::vector<double> q_value(q.size());
  for (size_t i = 0; i < q.size(); ++i) {
    q_value[i] = Bf16Value(q[i]);
  }
  std::vector<double> k_value(k.size());
  std::vector<double> v_value(v.size());
  for (size_t i = 0; i < k.size(); ++i) {
    k_value[i] = HalfValue(k[i]);
    v_value[i] = HalfValue(v[i]);
  }
  std::vector<double> scores(kSeq);
  std::vector<double> expected(kDepth);
  for (int head = 0; head < kKvHeads; ++head) {
    const double* keys = &k_value[static_cast<size_t>(head) * kSeq * kDepth];
    const double* values = &v_value[static_cast<size_t>(head) * kSeq * kDepth];
    for (int row = 0; row < kRows; ++row) {
      // row = query head * tokens + token; the token's mask row.
      const uint8_t* visible = &mask[static_cast<size_t>(row % kTokens) * kSeq];
      const size_t at = (static_cast<size_t>(head) * kRows + row) * kDepth;
      double max_score = -INFINITY;
      for (int j = 0; j < kSeq; ++j) {
        double score = kFill;
        if (visible[j]) {
          score = 0.0;
          for (int d = 0; d < kDepth; ++d) {
            score +=
                q_value[at + d] * keys[static_cast<size_t>(j) * kDepth + d];
          }
        }
        scores[j] = score;
        max_score = std::max(max_score, score);
      }
      std::fill(expected.begin(), expected.end(), 0.0);
      double sum = 0.0;
      for (int j = 0; j < kSeq; ++j) {
        const double p = std::exp(scores[j] - max_score);
        if (p == 0.0) continue;  // adds nothing to either sum
        sum += p;
        for (int d = 0; d < kDepth; ++d) {
          expected[d] += p * values[static_cast<size_t>(j) * kDepth + d];
        }
      }
      double norm = 1.0;
      for (double& value : expected) {
        value /= sum;
        norm = std::max(norm, std::fabs(value));
      }
      int failures = 0;
      double worst = 0.0;
      for (int d = 0; d < kDepth; ++d) {
        const double value = Bf16Value(out[at + d]);
        if (!std::isfinite(value)) {
          ++failures;
          continue;
        }
        // Half the spacing of BF16 values at the reference: eight bits.
        const double rounding =
            0.5 *
            std::ldexp(
                1.0, std::ilogb(std::max(std::fabs(expected[d]), 1.0e-30)) - 7);
        const double error = std::fabs(value - expected[d]);
        if (error > rounding + 1.0e-4 * norm) {
          ++failures;
        }
        worst = std::max(worst, error - rounding);
      }
      EXPECT_EQ(failures, 0) << "head=" << head << " row=" << row
                             << " worst error past the rounding=" << worst
                             << " allowed=" << 1.0e-4 * norm;
    }
  }
}

TEST_F(DecodeAttentionPluginTest, AcceptsInt8CachesWithColumnValues) {
  // Gemma 4 E4B: INT8 per-tensor caches, two KV heads of depth 256, four
  // query rows per head, the value cache stored [1, H, D, S].
  const LiteRtNvidiaInt8CacheParams int8 = {0.01f, -3, 0.02f, 4,
                                            /*value_columns=*/true};
  plugin_.reset(
      CreateDecodeAttentionPlugin(-1.0e9f, /*new_keys=*/false, &int8));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime_, nullptr);
  inputs_[0].dims = nvinfer1::Dims4{1, 2, 4, 256};
  inputs_[1].dims = nvinfer1::Dims4{1, 2, 2048, 256};
  inputs_[1].type = nvinfer1::DataType::kINT8;
  inputs_[2].dims = nvinfer1::Dims4{1, 2, 256, 2048};
  inputs_[2].type = nvinfer1::DataType::kINT8;
  inputs_[3].dims = nvinfer1::Dims4{1, 1, 4, 2048};
  output_ = inputs_[0];
  EXPECT_EQ(ShapeStatus(), 0);
  inputs_[3].dims.d[2] = 1;
  EXPECT_EQ(ShapeStatus(), 0);
  // FP16 caches, a row-layout value cache and other depths are rejected.
  inputs_[1].type = nvinfer1::DataType::kHALF;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[1].type = nvinfer1::DataType::kINT8;
  inputs_[2].dims = inputs_[1].dims;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[2].dims = nvinfer1::Dims4{1, 2, 256, 2048};
  inputs_[0].dims.d[3] = 64;
  inputs_[1].dims.d[3] = 64;
  inputs_[2].dims.d[2] = 64;
  output_ = inputs_[0];
  EXPECT_NE(ShapeStatus(), 0);
  // The INT8 plugin takes no fresh keys and no non-positive scale.
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e9f, /*new_keys=*/true, &int8),
            nullptr);
  LiteRtNvidiaInt8CacheParams bad = int8;
  bad.v_scale = 0.0f;
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e9f, false, &bad), nullptr);
}

TEST_F(DecodeAttentionPluginTest, WindowedInt8CachesTakeAStartInput) {
  // Window mode: INT8 caches of the full context, a fifth int32 [1] input
  // holding the first key read, and `window` keys read from there.
  const LiteRtNvidiaInt8CacheParams int8 = {0.02f, 0, 0.03f, -1,
                                            /*value_columns=*/true};
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e9f, false, nullptr, 576),
            nullptr);  // only with INT8 caches
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e9f, false, &int8, 100),
            nullptr);  // a multiple of 16
  plugin_.reset(CreateDecodeAttentionPlugin(-1.0e9f, false, &int8, 576));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime_, nullptr);
  std::array<nvinfer1::PluginTensorDesc, 5> inputs{};
  inputs[0].dims = nvinfer1::Dims4{1, 2, 4, 256};
  inputs[0].type = nvinfer1::DataType::kBF16;
  inputs[1].dims = nvinfer1::Dims4{1, 2, 2048, 256};
  inputs[1].type = nvinfer1::DataType::kINT8;
  inputs[2].dims = nvinfer1::Dims4{1, 2, 256, 2048};
  inputs[2].type = nvinfer1::DataType::kINT8;
  inputs[3].dims = nvinfer1::Dims4{1, 1, 4, 2048};
  inputs[3].type = nvinfer1::DataType::kBOOL;
  inputs[4].dims.nbDims = 1;
  inputs[4].dims.d[0] = 1;
  inputs[4].type = nvinfer1::DataType::kINT32;
  for (auto& input : inputs) input.format = nvinfer1::TensorFormat::kLINEAR;
  output_ = inputs[0];
  auto status = [&]() {
    return runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1);
  };
  EXPECT_EQ(status(), 0);
  // Without the start input, with a non-int32 start, or with caches shorter
  // than the window the descriptors are rejected.
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), 4, &output_, 1), 0);
  inputs[4].type = nvinfer1::DataType::kHALF;
  EXPECT_NE(status(), 0);
  inputs[4].type = nvinfer1::DataType::kINT32;
  inputs[1].dims.d[2] = 512;
  inputs[2].dims.d[3] = 512;
  inputs[3].dims.d[3] = 512;
  EXPECT_NE(status(), 0);
}

TEST_F(DecodeAttentionPluginTest, Int8CachesOfDepth512TakePrefillRows) {
  // The prefill of Gemma 4 E2B (one KV head, eight query heads) and E4B (two
  // KV heads of four query heads) through their global layers: INT8 caches
  // of depth 512, the value cache stored [1, H, D, S], and the mask of the
  // chunk's tokens or the model's tiling of it over the query heads.
  LiteRtNvidiaInt8CacheParams int8 = {0.001f, 0, 0.02f, 0,
                                      /*value_columns=*/true};
  const auto create = [&]() {
    plugin_.reset(
        CreateDecodeAttentionPlugin(-1.0e30f, /*new_keys=*/false, &int8));
    ASSERT_NE(plugin_, nullptr);
    runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin_->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime_, nullptr);
  };
  const auto set_shape = [&](int heads, int rows, int mask_rows, int seq,
                             int depth) {
    inputs_[0].dims = nvinfer1::Dims4{1, heads, rows, depth};
    inputs_[1].dims = nvinfer1::Dims4{1, heads, seq, depth};
    inputs_[1].type = nvinfer1::DataType::kINT8;
    inputs_[2].dims = nvinfer1::Dims4{1, heads, depth, seq};
    inputs_[2].type = nvinfer1::DataType::kINT8;
    inputs_[3].dims = nvinfer1::Dims4{1, 1, mask_rows, seq};
    output_ = inputs_[0];
  };
  create();
  for (int tokens : {128, 1024}) {
    set_shape(1, 8 * tokens, tokens, 31744, 512);
    EXPECT_EQ(ShapeStatus(), 0) << "tokens=" << tokens;
    set_shape(1, 8 * tokens, 8 * tokens, 31744, 512);
    EXPECT_EQ(ShapeStatus(), 0) << "tokens=" << tokens;
    set_shape(2, 4 * tokens, tokens, 2048, 512);
    EXPECT_EQ(ShapeStatus(), 0) << "tokens=" << tokens;
  }
  // A whole chunk runs in one split: its workspace holds the bitmaps of the
  // mask, not partial sums.
  set_shape(1, 8192, 1024, 31744, 512);
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin_->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  std::array<nvinfer1::DynamicPluginTensorDesc, 4> dynamic{};
  for (int i = 0; i < 4; ++i) {
    dynamic[i].desc = inputs_[i];
    dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs_[i].dims;
  }
  nvinfer1::DynamicPluginTensorDesc dynamic_output{};
  dynamic_output.desc = output_;
  const size_t workspace =
      build->getWorkspaceSize(dynamic.data(), 4, &dynamic_output, 1);
  EXPECT_GT(workspace, 0u);
  EXPECT_LT(workspace, size_t{1} << 20);
  // Rows and mask rows in whole blocks of 64, a cache the value columns of
  // which are read in whole 16-byte vectors, depth 512.
  set_shape(1, 32, 4, 31744, 512);
  EXPECT_NE(ShapeStatus(), 0);
  set_shape(1, 8192, 1000, 31744, 512);
  EXPECT_NE(ShapeStatus(), 0);
  set_shape(1, 8192, 1024, 32003, 512);
  EXPECT_NE(ShapeStatus(), 0);
  set_shape(1, 8192, 1024, 31744, 256);
  EXPECT_NE(ShapeStatus(), 0);
  // A value cache stored as rows keeps to the decode kernel's 16 rows.
  int8.value_columns = false;
  create();
  set_shape(1, 8192, 1024, 31744, 512);
  inputs_[2].dims = inputs_[1].dims;
  EXPECT_NE(ShapeStatus(), 0);
  set_shape(1, 16, 1, 31744, 512);
  inputs_[2].dims = inputs_[1].dims;
  EXPECT_EQ(ShapeStatus(), 0);
}

TEST_F(DecodeAttentionPluginTest, RejectsInvalidShapeArguments) {
  EXPECT_NE(runtime_->onShapeChange(nullptr, 4, &output_, 1), 0);
  EXPECT_NE(runtime_->onShapeChange(inputs_.data(), 4, nullptr, 1), 0);
  for (int count : {0, 3, 5}) {
    EXPECT_NE(runtime_->onShapeChange(inputs_.data(), count, &output_, 1), 0);
  }
  for (int count : {0, 2}) {
    EXPECT_NE(runtime_->onShapeChange(inputs_.data(), 4, &output_, count), 0);
  }
}

TEST_F(DecodeAttentionPluginTest, RejectsMismatchedValueCache) {
  --inputs_[2].dims.d[2];
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[2] = inputs_[1];
  inputs_[2].dims.nbDims = 3;
  EXPECT_NE(ShapeStatus(), 0);
}

TEST_F(DecodeAttentionPluginTest, RejectsUnsupportedMaskAndBatch) {
  inputs_[3].dims.d[1] = 8;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[3].dims.d[1] = 1;
  inputs_[3].dims.d[2] = 2;  // Neither broadcast nor the four query rows.
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[3].dims.d[2] = 1;
  inputs_[1].dims.d[0] = 2;
  inputs_[2] = inputs_[1];
  EXPECT_NE(ShapeStatus(), 0);
}

TEST_F(DecodeAttentionPluginTest, RejectsInvalidOutputAndTypes) {
  output_.dims.d[3] = 256;
  EXPECT_NE(ShapeStatus(), 0);
  output_ = inputs_[0];
  output_.type = nvinfer1::DataType::kHALF;
  EXPECT_NE(ShapeStatus(), 0);
  output_ = inputs_[0];
  inputs_[2].type = nvinfer1::DataType::kBF16;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[2].type = nvinfer1::DataType::kHALF;
  inputs_[1].format = nvinfer1::TensorFormat::kCHW2;
  EXPECT_NE(ShapeStatus(), 0);
}

TEST_F(DecodeAttentionPluginTest, RejectsInvalidDimensions) {
  for (int64_t rows : {int64_t{-1}, int64_t{0}, int64_t{17},
                       int64_t{1} + std::numeric_limits<int32_t>::max()}) {
    inputs_[0].dims.d[2] = rows;
    output_ = inputs_[0];
    EXPECT_NE(ShapeStatus(), 0);
  }
}

TEST_F(DecodeAttentionPluginTest, RejectsUnsupportedDepth) {
  for (int depth : {64, 192, 1024}) {
    for (int i = 0; i < 3; ++i) inputs_[i].dims.d[3] = depth;
    output_ = inputs_[0];
    EXPECT_NE(ShapeStatus(), 0);
  }
}

TEST_F(DecodeAttentionPluginTest, EnqueueRejectsNullDescriptors) {
  EXPECT_NE(
      runtime_->enqueue(nullptr, &output_, nullptr, nullptr, nullptr, nullptr),
      0);
  EXPECT_NE(runtime_->enqueue(inputs_.data(), nullptr, nullptr, nullptr,
                              nullptr, nullptr),
            0);
}

TEST_F(DecodeAttentionPluginTest, EnqueueRejectsMissingBuffers) {
  // Host sentinels stand in for non-null pointers; each call has a missing
  // required argument and must return before launching a kernel.
  uint16_t sentinel = 0;
  std::array<const void*, 4> input_buffers;
  input_buffers.fill(&sentinel);
  void* output_buffer = &sentinel;
  EXPECT_NE(runtime_->enqueue(inputs_.data(), &output_, nullptr, &output_buffer,
                              &sentinel, nullptr),
            0);
  EXPECT_NE(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                              nullptr, &sentinel, nullptr),
            0);
  EXPECT_NE(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                              &output_buffer, nullptr, nullptr),
            0);
  output_buffer = nullptr;
  EXPECT_NE(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                              &output_buffer, &sentinel, nullptr),
            0);
  output_buffer = &sentinel;
  for (int i = 0; i < 4; ++i) {
    input_buffers[i] = nullptr;
    EXPECT_NE(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                                &output_buffer, &sentinel, nullptr),
              0)
        << "input=" << i;
    input_buffers[i] = &sentinel;
  }
}

// Prefill over a cache followed by the keys of the chunk.
class NewKeysAttentionPluginTest : public testing::Test {
 protected:
  void SetUp() override {
    plugin_.reset(CreateDecodeAttentionPlugin(-45824.0f, /*new_keys=*/true));
    ASSERT_NE(plugin_, nullptr);
    runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin_->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime_, nullptr);
    SetShape(/*heads=*/8, /*tokens=*/1024, /*query_heads=*/2, /*depth=*/256,
             /*cache_len=*/1152);
  }

  void SetShape(int heads, int tokens, int query_heads, int depth,
                int cache_len) {
    inputs_[0].dims = nvinfer1::Dims4{1, heads, query_heads * tokens, depth};
    inputs_[0].type = nvinfer1::DataType::kBF16;
    inputs_[1].dims = nvinfer1::Dims4{1, heads, cache_len, depth};
    inputs_[1].type = nvinfer1::DataType::kHALF;
    inputs_[2] = inputs_[1];
    inputs_[3].dims = nvinfer1::Dims4{1, 1, tokens, cache_len + tokens};
    inputs_[3].type = nvinfer1::DataType::kBOOL;
    inputs_[4].dims = nvinfer1::Dims4{1, heads, tokens, depth};
    inputs_[4].type = nvinfer1::DataType::kHALF;
    inputs_[5] = inputs_[4];
    for (auto& input : inputs_) input.format = nvinfer1::TensorFormat::kLINEAR;
    output_ = inputs_[0];
  }

  int ShapeStatus() {
    return runtime_->onShapeChange(inputs_.data(), inputs_.size(), &output_, 1);
  }

  std::unique_ptr<nvinfer1::IPluginV3> plugin_;
  nvinfer1::IPluginV3OneRuntime* runtime_ = nullptr;
  std::array<nvinfer1::PluginTensorDesc, 6> inputs_{};
  nvinfer1::PluginTensorDesc output_{};
};

TEST_F(NewKeysAttentionPluginTest, AcceptsRingCachesAndSingleHeadCaches) {
  for (auto type : {nvinfer1::DataType::kHALF, nvinfer1::DataType::kBF16}) {
    for (int tokens : {128, 1024}) {
      SetShape(8, tokens, 2, 256, 1152);
      inputs_[0].type = type;
      output_ = inputs_[0];
      EXPECT_EQ(ShapeStatus(), 0) << "tokens=" << tokens;
      inputs_[3].dims.d[2] = 2 * tokens;  // A mask row per query row.
      EXPECT_EQ(ShapeStatus(), 0) << "tokens=" << tokens;
      SetShape(1, tokens, 16, 512, 4096);
      EXPECT_EQ(ShapeStatus(), 0) << "tokens=" << tokens;
    }
  }
}

TEST_F(NewKeysAttentionPluginTest, RejectsUnsupportedShapes) {
  SetShape(8, 32, 2, 256, 1152);  // Half a block of query rows.
  EXPECT_NE(ShapeStatus(), 0);
  SetShape(8, 1024, 2, 256, 1150);  // The new keys must start a tile.
  EXPECT_NE(ShapeStatus(), 0);
  SetShape(8, 1024, 2, 128, 1152);  // Depth 128.
  EXPECT_NE(ShapeStatus(), 0);
  SetShape(8, 1024, 2, 256, 1152);
  --inputs_[3].dims.d[3];  // The mask covers the cache and the new keys.
  EXPECT_NE(ShapeStatus(), 0);
  SetShape(8, 1024, 2, 256, 1152);
  inputs_[4].dims.d[1] = 4;
  inputs_[5] = inputs_[4];
  EXPECT_NE(ShapeStatus(), 0);
  SetShape(8, 1024, 2, 256, 1152);
  --inputs_[5].dims.d[2];
  EXPECT_NE(ShapeStatus(), 0);
}

TEST_F(NewKeysAttentionPluginTest, RejectsInvalidCountsAndTypes) {
  for (int count : {0, 4, 5, 7}) {
    EXPECT_NE(runtime_->onShapeChange(inputs_.data(), count, &output_, 1), 0);
  }
  inputs_[4].type = nvinfer1::DataType::kBF16;
  EXPECT_NE(ShapeStatus(), 0);
  inputs_[4].type = nvinfer1::DataType::kHALF;
  inputs_[5].format = nvinfer1::TensorFormat::kCHW2;
  EXPECT_NE(ShapeStatus(), 0);
}

TEST_F(NewKeysAttentionPluginTest, EnqueueRejectsMissingBuffers) {
  uint16_t sentinel = 0;
  std::array<const void*, 6> input_buffers;
  input_buffers.fill(&sentinel);
  input_buffers[5] = nullptr;
  void* output_buffer = &sentinel;
  EXPECT_NE(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                              &output_buffer, &sentinel, nullptr),
            0);
}

TEST_F(DecodeAttentionPluginTest, RejectsNewKeyInputs) {
  std::array<nvinfer1::PluginTensorDesc, 6> inputs{};
  for (int i = 0; i < 4; ++i) inputs[i] = inputs_[i];
  inputs[4] = inputs[5] = inputs_[1];
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), 6, &output_, 1), 0);
}

}  // namespace
}  // namespace litert::nvidia
