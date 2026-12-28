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
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/global_attention.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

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
  // INT8 caches as the model stores them (value columns) take a launch of
  // tokens too; value rows do not, nor do a window's keys.
  LiteRtNvidiaInt8CacheParams int8_rows = int8;
  int8_rows.value_columns = false;
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, &int8_rows, 0, 4),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, &int8, /*window=*/576,
                                        /*row_tokens=*/4),
            nullptr);
  for (int row_tokens : {4, 5}) {
    std::unique_ptr<nvinfer1::IPluginV3> int8_plugin(
        CreateDecodeAttentionPlugin(-1.0e4f, false, &int8, 0, row_tokens));
    EXPECT_NE(int8_plugin, nullptr) << "row_tokens=" << row_tokens;
  }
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
  // The same launch over INT8 caches stored [1, H, S, D] and [1, H, D, S]:
  // the tokens that fill 16-row tiles and those that do not, with a mask row
  // per token or one for all, in the workspace of the launch over FP16
  // caches.
  for (int row_tokens : {4, 5}) {
    plugin_.reset(
        CreateDecodeAttentionPlugin(-1.0e4f, false, &int8, 0, row_tokens));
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
    inputs_[1].dims = nvinfer1::Dims4{1, 2, 32768, 512};
    inputs_[1].type = nvinfer1::DataType::kINT8;
    inputs_[2].dims = nvinfer1::Dims4{1, 2, 512, 32768};
    inputs_[2].type = nvinfer1::DataType::kINT8;
    inputs_[3].dims = nvinfer1::Dims4{1, 1, row_tokens, 32768};
    output_ = inputs_[0];
    dynamic_output.desc = output_;
    for (int mask_rows : {1, row_tokens}) {
      SCOPED_TRACE(::testing::Message() << "INT8 row_tokens=" << row_tokens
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
                LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
                    2, 8 * row_tokens, row_tokens, mask_rows, 32768, 512));
      EXPECT_EQ(workspace,
                LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
                    2, 8 * row_tokens, row_tokens, mask_rows, 32768, 512));
    }
    SCOPED_TRACE(::testing::Message() << "INT8 row_tokens=" << row_tokens);
    // Value rows; FP16 caches; a mask row per query row; rows that are not
    // whole tokens of a power of two of heads; a cache length that is not a
    // multiple of 16; more than 16 tokens.
    inputs_[2].dims = nvinfer1::Dims4{1, 2, 32768, 512};
    EXPECT_NE(ShapeStatus(), 0);
    inputs_[2].dims = nvinfer1::Dims4{1, 2, 512, 32768};
    inputs_[1].type = nvinfer1::DataType::kHALF;
    inputs_[2].type = nvinfer1::DataType::kHALF;
    EXPECT_NE(ShapeStatus(), 0);
    inputs_[1].type = nvinfer1::DataType::kINT8;
    inputs_[2].type = nvinfer1::DataType::kINT8;
    inputs_[3].dims.d[2] = 8 * row_tokens;
    EXPECT_NE(ShapeStatus(), 0);
    inputs_[3].dims.d[2] = row_tokens;
    EXPECT_EQ(ShapeStatus(), 0);
    for (int rows : {8 * row_tokens + 1, 6 * row_tokens, 32 * row_tokens}) {
      inputs_[0].dims.d[2] = rows;
      output_ = inputs_[0];
      EXPECT_NE(ShapeStatus(), 0) << "rows=" << rows;
    }
    inputs_[0].dims.d[2] = 8 * row_tokens;
    output_ = inputs_[0];
    inputs_[1].dims.d[2] = 32770;
    inputs_[2].dims.d[3] = 32770;
    inputs_[3].dims.d[3] = 32770;
    EXPECT_NE(ShapeStatus(), 0);
    inputs_[1].dims.d[2] = 32768;
    inputs_[2].dims.d[3] = 32768;
    inputs_[3].dims.d[3] = 32768;
    EXPECT_EQ(ShapeStatus(), 0);
  }
  // Seventeen tokens are past the launch over INT8 caches (they are the
  // tiled kernel's rows), which the launch over FP16 caches takes.
  plugin_.reset(CreateDecodeAttentionPlugin(-1.0e4f, false, &int8, 0, 17));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime_, nullptr);
  inputs_[0].dims = nvinfer1::Dims4{1, 2, 8 * 17, 512};
  inputs_[3].dims = nvinfer1::Dims4{1, 1, 17, 32768};
  output_ = inputs_[0];
  EXPECT_NE(ShapeStatus(), 0);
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

TEST_F(DecodeAttentionPluginTest, Int8RowTokensEnqueueMatchesReference) {
  // The verify step's attention over INT8 caches through the plugin: five
  // tokens of eight query heads on each of four KV heads of depth 512
  // (q [1, 4, 40, 512] BF16) over 4096 keys stored as the model stores them
  // (k [1, 4, 4096, 512], v [1, 4, 512, 4096]) with zero points that are not
  // zero, a mask row per token with holes, and one token that sees no key.
  // Every output row is compared with
  //   v_scale * (softmax(select(mask, k_scale * (q . (k - k_zero)), fill)) .
  //              (v - v_zero))
  // over the whole cache in FP64, at RowTokensEnqueueMatchesReference's
  // tolerance: half a unit of BF16 plus 1e-4 of the larger of 1 and the row's
  // largest value. The hidden token's rows are the average of all values.
  int device = 0;
  int major = 0;
  int shared_bytes = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device) != cudaSuccess ||
      cudaDeviceGetAttribute(&shared_bytes,
                             cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device) != cudaSuccess ||
      major < 8 || shared_bytes < 62400) {
    GTEST_SKIP() << "Requires a GPU of compute capability 8.0 or newer that "
                    "grants a block 62 KB of shared memory.";
  }
  EXPECT_TRUE(LiteRtNvidiaGlobalAttentionHeadsInt8Available());
  constexpr int kKvHeads = 4;
  constexpr int kQueryHeads = 8;
  constexpr int kTokens = 5;
  constexpr int kHiddenToken = 2;
  constexpr int kRows = kQueryHeads * kTokens;
  constexpr int kSeq = 4096;
  constexpr int kDepth = 512;
  constexpr float kFill = -1.0e4f;
  constexpr size_t kGuardBytes = 4096;
  const LiteRtNvidiaInt8CacheParams int8 = {0.0039f, -17, 0.0317f, 29,
                                            /*value_columns=*/true};
  uint32_t state = 2463534242u;
  const auto next = [&]() -> uint32_t {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  // BF16 queries of magnitude in [1/16, 1) that FP16, in which the kernel
  // multiplies them, holds exactly; keys and values of every INT8 level.
  std::vector<uint16_t> q(static_cast<size_t>(kKvHeads) * kRows * kDepth);
  for (uint16_t& bits : q) {
    const uint32_t r = next();
    bits = static_cast<uint16_t>(((r & 1u) << 15) |
                                 ((123u + ((r >> 1) & 3u)) << 7) |
                                 ((r >> 8) & 0x7fu));
  }
  // k [heads][seq][depth] and v [heads][depth][seq].
  std::vector<int8_t> k(static_cast<size_t>(kKvHeads) * kSeq * kDepth);
  std::vector<int8_t> v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    const uint32_t r = next();
    k[i] = static_cast<int8_t>(r >> 8);
    v[i] = static_cast<int8_t>(r >> 20);
  }
  // Token t sees the keys up to 3000 + t, but for every seventh; the hidden
  // token sees none.
  std::vector<uint8_t> mask(static_cast<size_t>(kTokens) * kSeq, 0);
  for (int t = 0; t < kTokens; ++t) {
    if (t == kHiddenToken) continue;
    for (int j = 0; j <= 3000 + t; ++j) {
      mask[static_cast<size_t>(t) * kSeq + j] = j % 7 != 6;
    }
  }

  plugin_.reset(CreateDecodeAttentionPlugin(kFill, false, &int8, 0, kTokens));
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
  inputs_[1].type = nvinfer1::DataType::kINT8;
  inputs_[2].dims = nvinfer1::Dims4{1, kKvHeads, kDepth, kSeq};
  inputs_[2].type = nvinfer1::DataType::kINT8;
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
  EXPECT_EQ(workspace_bytes,
            LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
                kKvHeads, kRows, kTokens, kTokens, kSeq, kDepth));

  struct Buffer {
    const void* host;
    size_t bytes;
  };
  // The output and the workspace are followed by guard bytes.
  const size_t out_bytes = q.size() * sizeof(uint16_t);
  const std::array<Buffer, 6> buffers = {{
      {q.data(), out_bytes},
      {k.data(), k.size()},
      {v.data(), v.size()},
      {mask.data(), mask.size()},
      {nullptr, out_bytes + kGuardBytes},
      {nullptr, workspace_bytes + kGuardBytes},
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
  ASSERT_EQ(cudaMemset(on_device[4], 0xff, out_bytes + kGuardBytes),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(static_cast<char*>(on_device[5]) + workspace_bytes, 0xa5,
                       kGuardBytes),
            cudaSuccess);
  const std::array<const void*, 4> input_buffers = {on_device[0], on_device[1],
                                                    on_device[2], on_device[3]};
  void* output_buffer = on_device[4];
  ASSERT_EQ(runtime_->enqueue(inputs_.data(), &output_, input_buffers.data(),
                              &output_buffer, on_device[5], /*stream=*/nullptr),
            0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<uint16_t> out((out_bytes + kGuardBytes) / sizeof(uint16_t));
  ASSERT_EQ(cudaMemcpy(out.data(), on_device[4], out_bytes + kGuardBytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  std::vector<uint8_t> guard(kGuardBytes);
  ASSERT_EQ(cudaMemcpy(guard.data(),
                       static_cast<char*>(on_device[5]) + workspace_bytes,
                       kGuardBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (void* pointer : on_device) {
    EXPECT_EQ(cudaFree(pointer), cudaSuccess);
  }
  EXPECT_EQ(std::count(out.begin() + q.size(), out.end(),
                       static_cast<uint16_t>(0xffff)),
            static_cast<ptrdiff_t>(kGuardBytes / sizeof(uint16_t)))
      << "the launch wrote past the output";
  EXPECT_EQ(std::count(guard.begin(), guard.end(), static_cast<uint8_t>(0xa5)),
            static_cast<ptrdiff_t>(kGuardBytes))
      << "the launch wrote past its workspace";
  out.resize(q.size());
  // Every row was written: none holds the 0xffff words it was filled with,
  // which are NaNs, nor any other value that is not finite.
  EXPECT_EQ(std::count_if(
                out.begin(), out.end(),
                [](uint16_t bits) { return !std::isfinite(Bf16Value(bits)); }),
            0);

  const double k_scale = int8.k_scale;
  const double v_scale = int8.v_scale;
  std::vector<double> q_value(q.size());
  for (size_t i = 0; i < q.size(); ++i) {
    q_value[i] = Bf16Value(q[i]);
  }
  std::vector<double> scores(kSeq);
  std::vector<double> expected(kDepth);
  for (int head = 0; head < kKvHeads; ++head) {
    const int8_t* keys = &k[static_cast<size_t>(head) * kSeq * kDepth];
    const int8_t* values = &v[static_cast<size_t>(head) * kDepth * kSeq];
    // The average of all the head's values: a row that sees no key.
    std::vector<double> mean(kDepth);
    for (int d = 0; d < kDepth; ++d) {
      int64_t sum = 0;
      for (int j = 0; j < kSeq; ++j) {
        sum += values[static_cast<size_t>(d) * kSeq + j];
      }
      mean[d] = v_scale * (static_cast<double>(sum) / kSeq - int8.v_zero_point);
    }
    for (int row = 0; row < kRows; ++row) {
      // row = query head * tokens + token; the token's mask row.
      const int token = row % kTokens;
      const uint8_t* visible = &mask[static_cast<size_t>(token) * kSeq];
      const size_t at = (static_cast<size_t>(head) * kRows + row) * kDepth;
      double max_score = -INFINITY;
      for (int j = 0; j < kSeq; ++j) {
        double score = kFill;
        if (visible[j]) {
          score = 0.0;
          for (int d = 0; d < kDepth; ++d) {
            score +=
                q_value[at + d] *
                (keys[static_cast<size_t>(j) * kDepth + d] - int8.k_zero_point);
          }
          score *= k_scale;
        }
        scores[j] = score;
        max_score = std::max(max_score, score);
      }
      double sum = 0.0;
      for (int j = 0; j < kSeq; ++j) {
        scores[j] = std::exp(scores[j] - max_score);
        sum += scores[j];
      }
      double norm = 1.0;
      for (int d = 0; d < kDepth; ++d) {
        const int8_t* column = values + static_cast<size_t>(d) * kSeq;
        double value = 0.0;
        for (int j = 0; j < kSeq; ++j) {
          value += scores[j] * (column[j] - int8.v_zero_point);
        }
        expected[d] = v_scale * value / sum;
        norm = std::max(norm, std::fabs(expected[d]));
      }
      if (token == kHiddenToken) {
        // The reference of a row whose scores are all the fill is the
        // average.
        for (int d = 0; d < kDepth; ++d) {
          ASSERT_NEAR(expected[d], mean[d], 1.0e-9)
              << "head=" << head << " row=" << row << " d=" << d;
        }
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

// The value of every FP16 bit pattern.
const std::vector<double>& HalfValueTable() {
  static const std::vector<double>* const table = [] {
    auto* values = new std::vector<double>(65536);
    for (int bits = 0; bits < 65536; ++bits) {
      (*values)[bits] = HalfValue(static_cast<uint16_t>(bits));
    }
    return values;
  }();
  return *table;
}

struct CudaFreeDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using DeviceBuffer = std::unique_ptr<void, CudaFreeDeleter>;

// Device memory of `bytes` bytes, holding `host`'s when it is not null; null
// when the device has none.
DeviceBuffer DeviceCopy(const void* host, size_t bytes) {
  void* pointer = nullptr;
  if (cudaMalloc(&pointer, bytes) != cudaSuccess) {
    return nullptr;
  }
  DeviceBuffer buffer(pointer);
  if (host != nullptr &&
      cudaMemcpy(pointer, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    return nullptr;
  }
  return buffer;
}

// The kernel launches that a stream capture of `launch` records; -1 when the
// capture or the launch (which returns 0 for success) fails.
int CapturedKernelLaunches(const std::function<int(cudaStream_t)>& launch) {
  cudaStream_t stream = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess) {
    return -1;
  }
  int kernels = -1;
  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) ==
      cudaSuccess) {
    const int status = launch(stream);
    cudaGraph_t graph = nullptr;
    size_t count = 0;
    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
        graph != nullptr && status == 0 &&
        cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess) {
      std::vector<cudaGraphNode_t> nodes(count);
      if (count == 0 ||
          cudaGraphGetNodes(graph, nodes.data(), &count) == cudaSuccess) {
        kernels = 0;
        for (const cudaGraphNode_t node : nodes) {
          cudaGraphNodeType type;
          if (cudaGraphNodeGetType(node, &type) == cudaSuccess &&
              type == cudaGraphNodeTypeKernel) {
            ++kernels;
          }
        }
      }
    }
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
  }
  cudaStreamDestroy(stream);
  return kernels;
}

// Many query rows of each of two KV heads of depth 512 over `seq` keys: row r
// of a head is under mask row r % mask_rows.
struct PrefillHeadsShape {
  int rows;
  int mask_rows;
  int seq;
  // Whether the heads share one launch of the tiled kernel when told to.
  bool batched;
};

// One enqueue of the attention over the device buffers; 0 for success.
using PrefillHeadsEnqueue = std::function<int(
    const void* q, const void* k, const void* v, const void* mask, void* out,
    void* workspace, cudaStream_t stream)>;

// Runs the attention of `shape` with the heads told to share a launch and
// told not to (`set_head_batch` with 1 and 0; -1 at the end), in a workspace
// of `workspace_bytes` followed by guard bytes. A sample of the rows of both
// results is compared with softmax(select(mask, q . k, fill)) . v over the
// whole cache in FP64, within the bound the prefill tests of the kernels hold
// them to (1.5e-3 for FP16 and 1e-2 for BF16 of the larger of 1 and the
// row's largest value). A capture of each tells whether the heads shared a
// launch: fewer kernel launches when they do, and the same launches and the
// same bits when the shape keeps a launch per head.
void CheckPrefillHeads(const PrefillHeadsShape& shape, bool bf16, float fill,
                       size_t workspace_bytes,
                       const std::function<void(int)>& set_head_batch,
                       const PrefillHeadsEnqueue& enqueue) {
  constexpr int kHeads = 2;
  constexpr int kDepth = 512;
  constexpr size_t kGuardBytes = 4096;
  const int rows = shape.rows;
  const int seq = shape.seq;
  uint32_t state =
      2463534242u + static_cast<uint32_t>(rows) * 7919u + (bf16 ? 104729u : 0u);
  const auto next = [&]() -> uint32_t {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  };
  // Queries of magnitude in [1/16, 1) (BF16 ones that FP16, in which the
  // kernel multiplies them, holds exactly), FP16 keys in [1/32, 1/2) and
  // values in [1/4, 4), of either sign.
  std::vector<uint16_t> q(static_cast<size_t>(kHeads) * rows * kDepth);
  for (uint16_t& bits : q) {
    const uint32_t r = next();
    bits = bf16 ? static_cast<uint16_t>(((r & 1u) << 15) |
                                        ((123u + ((r >> 1) & 3u)) << 7) |
                                        ((r >> 8) & 0x7fu))
                : static_cast<uint16_t>(((r & 1u) << 15) |
                                        ((11u + ((r >> 1) & 3u)) << 10) |
                                        ((r >> 8) & 0x3ffu));
  }
  std::vector<uint16_t> k(static_cast<size_t>(kHeads) * seq * kDepth);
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
  // The chunk's tokens are the cache's last keys: token t sees the keys up
  // to its own.
  const auto visible_keys = [&](int mask_row) {
    return seq - shape.mask_rows + mask_row + 1;
  };
  std::vector<uint8_t> mask(static_cast<size_t>(shape.mask_rows) * seq, 0);
  for (int t = 0; t < shape.mask_rows; ++t) {
    std::fill_n(mask.begin() + static_cast<size_t>(t) * seq, visible_keys(t),
                static_cast<uint8_t>(1));
  }

  const size_t out_bytes = q.size() * sizeof(uint16_t);
  const DeviceBuffer q_device = DeviceCopy(q.data(), out_bytes);
  const DeviceBuffer k_device =
      DeviceCopy(k.data(), k.size() * sizeof(uint16_t));
  const DeviceBuffer v_device =
      DeviceCopy(v.data(), v.size() * sizeof(uint16_t));
  const DeviceBuffer mask_device = DeviceCopy(mask.data(), mask.size());
  const DeviceBuffer out_device = DeviceCopy(nullptr, out_bytes);
  const DeviceBuffer workspace =
      DeviceCopy(nullptr, workspace_bytes + kGuardBytes);
  ASSERT_NE(q_device, nullptr);
  ASSERT_NE(k_device, nullptr);
  ASSERT_NE(v_device, nullptr);
  ASSERT_NE(mask_device, nullptr);
  ASSERT_NE(out_device, nullptr);
  ASSERT_NE(workspace, nullptr);
  char* const guard = static_cast<char*>(workspace.get()) + workspace_bytes;
  ASSERT_EQ(cudaMemset(guard, 0xa5, kGuardBytes), cudaSuccess);
  const auto launch = [&](cudaStream_t stream) {
    return enqueue(q_device.get(), k_device.get(), v_device.get(),
                   mask_device.get(), out_device.get(), workspace.get(),
                   stream);
  };
  struct RestoreHeadBatch {
    const std::function<void(int)>& set;
    ~RestoreHeadBatch() { set(-1); }
  };
  const RestoreHeadBatch restore{set_head_batch};

  // The results with the heads told to share a launch ([1]) and not ([0]).
  std::vector<uint16_t> out[2];
  for (const int head_batch : {1, 0}) {
    SCOPED_TRACE(::testing::Message() << "head_batch=" << head_batch);
    set_head_batch(head_batch);
    ASSERT_EQ(cudaMemset(out_device.get(), 0xff, out_bytes), cudaSuccess);
    ASSERT_EQ(launch(/*stream=*/nullptr), 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    out[head_batch].resize(q.size());
    ASSERT_EQ(cudaMemcpy(out[head_batch].data(), out_device.get(), out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<uint8_t> guard_host(kGuardBytes);
    ASSERT_EQ(cudaMemcpy(guard_host.data(), guard, kGuardBytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::count(guard_host.begin(), guard_host.end(),
                         static_cast<uint8_t>(0xa5)),
              static_cast<ptrdiff_t>(kGuardBytes))
        << "the launch wrote past the plugin's workspace";
  }

  // The first and the last rows of the head, rows on both sides of a change
  // of mask row and of a block of 64 rows, and rows in between.
  std::vector<int> sampled = {0,
                              1,
                              63,
                              64,
                              shape.mask_rows - 1,
                              shape.mask_rows % rows,
                              rows / 2 - 1,
                              rows / 2 + 37,
                              rows - shape.mask_rows / 2 - 1,
                              rows - 2,
                              rows - 1};
  std::sort(sampled.begin(), sampled.end());
  sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
  const double bound = bf16 ? 1.0e-2 : 1.5e-3;
  const std::vector<double>& half = HalfValueTable();
  std::vector<double> scores(seq);
  std::vector<double> expected(kDepth);
  std::vector<double> q_row(kDepth);
  for (int head = 0; head < kHeads; ++head) {
    const uint16_t* keys = &k[static_cast<size_t>(head) * seq * kDepth];
    const uint16_t* values = &v[static_cast<size_t>(head) * seq * kDepth];
    for (const int row : sampled) {
      const size_t at = (static_cast<size_t>(head) * rows + row) * kDepth;
      for (int d = 0; d < kDepth; ++d) {
        q_row[d] = bf16 ? Bf16Value(q[at + d]) : half[q[at + d]];
      }
      const int visible = visible_keys(row % shape.mask_rows);
      double max_score = -INFINITY;
      for (int j = 0; j < seq; ++j) {
        double score = fill;
        if (j < visible) {
          const uint16_t* key = keys + static_cast<size_t>(j) * kDepth;
          score = 0.0;
          for (int d = 0; d < kDepth; ++d) {
            score += q_row[d] * half[key[d]];
          }
        }
        scores[j] = score;
        max_score = std::max(max_score, score);
      }
      std::fill(expected.begin(), expected.end(), 0.0);
      double sum = 0.0;
      for (int j = 0; j < seq; ++j) {
        const double p = std::exp(scores[j] - max_score);
        if (p == 0.0) continue;  // adds nothing to either sum
        sum += p;
        const uint16_t* value = values + static_cast<size_t>(j) * kDepth;
        for (int d = 0; d < kDepth; ++d) {
          expected[d] += p * half[value[d]];
        }
      }
      double scale = 1.0;
      for (double& value : expected) {
        value /= sum;
        scale = std::max(scale, std::fabs(value));
      }
      for (const int head_batch : {1, 0}) {
        double worst = 0.0;
        bool finite = true;
        for (int d = 0; d < kDepth; ++d) {
          const uint16_t bits = out[head_batch][at + d];
          const double value = bf16 ? Bf16Value(bits) : half[bits];
          finite = finite && std::isfinite(value);
          worst = std::max(worst, std::fabs(value - expected[d]));
        }
        EXPECT_TRUE(finite) << "head_batch=" << head_batch << " head=" << head
                            << " row=" << row;
        EXPECT_LE(worst, bound * scale) << "head_batch=" << head_batch
                                        << " head=" << head << " row=" << row;
      }
    }
  }

  // The launches of each, as a capture records them.
  int launches[2] = {0, 0};
  for (const int head_batch : {1, 0}) {
    set_head_batch(head_batch);
    launches[head_batch] = CapturedKernelLaunches(launch);
    EXPECT_GT(launches[head_batch], 0) << "head_batch=" << head_batch;
  }
  if (shape.batched) {
    EXPECT_LT(launches[1], launches[0]) << "the heads did not share a launch";
  } else {
    EXPECT_EQ(launches[1], launches[0]);
    EXPECT_TRUE(out[1] == out[0])
        << "a launch per head either way must give the same bits";
  }
}

TEST_F(DecodeAttentionPluginTest, PrefillHeadsEnqueueMatchesReference) {
  // Prefill through global layers of two KV heads of depth 512: 128, 1024,
  // 4096 and 8192 query rows a head (8192: a chunk of 1024 tokens of eight
  // query heads) over 2048 keys, FP16 and BF16 queries, in the workspace the
  // plugin asks an engine for, which is that of a launch per head. The heads
  // share one launch of the tiled kernel where theirs fits that workspace
  // (128 and 8192 rows) and keep a launch each where it does not (1024 and
  // 4096 rows), where LITERT_NVIDIA_TILED_ATTENTION_HEAD_BATCH changes
  // nothing.
  int device = 0;
  int major = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device) != cudaSuccess ||
      major < 8) {
    GTEST_SKIP() << "Requires a GPU of compute capability 8.0 or newer.";
  }
  constexpr int kKvHeads = 2;
  constexpr int kDepth = 512;
  constexpr float kFill = -45824.0f;
  const PrefillHeadsShape shapes[] = {{128, 64, 2048, true},
                                      {1024, 128, 2048, false},
                                      {4096, 512, 2048, false},
                                      {8192, 1024, 2048, true}};
  plugin_.reset(CreateDecodeAttentionPlugin(kFill));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime_, nullptr);
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin_->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  for (PrefillHeadsShape shape : shapes) {
    for (const bool bf16 : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << shape.rows << " mask_rows=" << shape.mask_rows
                   << " seq=" << shape.seq << " bf16=" << bf16);
      inputs_[0].dims = nvinfer1::Dims4{1, kKvHeads, shape.rows, kDepth};
      inputs_[0].type =
          bf16 ? nvinfer1::DataType::kBF16 : nvinfer1::DataType::kHALF;
      inputs_[1].dims = nvinfer1::Dims4{1, kKvHeads, shape.seq, kDepth};
      inputs_[2] = inputs_[1];
      inputs_[3].dims = nvinfer1::Dims4{1, 1, shape.mask_rows, shape.seq};
      output_ = inputs_[0];
      ASSERT_EQ(ShapeStatus(), 0);
      std::array<nvinfer1::DynamicPluginTensorDesc, 4> dynamic{};
      for (int i = 0; i < 4; ++i) {
        dynamic[i].desc = inputs_[i];
        dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs_[i].dims;
      }
      nvinfer1::DynamicPluginTensorDesc dynamic_output{};
      dynamic_output.desc = output_;
      // The workspace of a launch per head, whether the heads share one or
      // not: what an engine built before they did holds.
      const size_t workspace_bytes =
          build->getWorkspaceSize(dynamic.data(), 4, &dynamic_output, 1);
      ASSERT_EQ(workspace_bytes,
                LiteRtNvidiaGlobalAttentionWorkspaceBytes(
                    shape.rows, shape.mask_rows, shape.seq, kDepth));
      const LiteRtNvidiaAttentionShape heads_shape = {
          kKvHeads, shape.rows, shape.mask_rows, kDepth, shape.seq, 0};
      const size_t batched_bytes =
          LiteRtNvidiaTiledAttentionWorkspaceBytes(&heads_shape);
      ASSERT_GT(batched_bytes, 0u);
      EXPECT_EQ(batched_bytes <= workspace_bytes, shape.batched);
      // A device without the tiled kernel keeps a launch per head.
      shape.batched = batched_bytes <= workspace_bytes &&
                      LiteRtNvidiaGlobalAttentionRunsTiled(
                          shape.rows, shape.mask_rows, shape.seq);
      CheckPrefillHeads(
          shape, bf16, kFill, workspace_bytes,
          [](int enabled) { SetDecodeAttentionTiledHeadBatch(enabled); },
          [&](const void* q, const void* k, const void* v, const void* mask,
              void* out, void* workspace, cudaStream_t stream) {
            const std::array<const void*, 4> input_buffers = {q, k, v, mask};
            void* output_buffer = out;
            return static_cast<int>(runtime_->enqueue(
                inputs_.data(), &output_, input_buffers.data(), &output_buffer,
                workspace, stream));
          });
      if (::testing::Test::HasFatalFailure()) return;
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

TEST_F(DecodeAttentionPluginTest, BiasSinkAndPosModeDescriptorsAndWorkspace) {
  const LiteRtNvidiaInt8CacheParams int8 = {0.01f, 0, 0.02f, 0,
                                            /*value_columns=*/true};
  // Invalid combinations must be rejected at creation time.
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, /*new_keys=*/false, nullptr,
                                        /*window=*/0, /*row_tokens=*/0,
                                        /*has_rel_bias=*/true,
                                        /*has_sink=*/false, /*has_pos=*/false),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, /*window=*/64,
                                        0, false, /*has_sink=*/true,
                                        /*has_pos=*/false),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, /*new_keys=*/true, nullptr, 0,
                                        0, false, /*has_sink=*/true, false),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, &int8, 0, 0, false,
                                        /*has_sink=*/true, false),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, 0,
                                        /*row_tokens=*/4, false,
                                        /*has_sink=*/true, false),
            nullptr);
  EXPECT_EQ(CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, /*window=*/-1,
                                        0, false, false, /*has_pos=*/true),
            nullptr);

  // Full Inkling sliding mode: rel_bias + sink + pos + window=1024.
  plugin_.reset(CreateDecodeAttentionPlugin(
      -1.0e4f, /*new_keys=*/false, nullptr, /*window=*/1024, /*row_tokens=*/0,
      /*has_rel_bias=*/true, /*has_sink=*/true, /*has_pos=*/true));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin_->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(runtime_, nullptr);
  ASSERT_NE(build, nullptr);

  std::array<nvinfer1::PluginTensorDesc, 7> inputs{};
  inputs[0].dims = nvinfer1::Dims4{1, 8, 3, 128};
  inputs[0].type = nvinfer1::DataType::kBF16;
  inputs[1].dims = nvinfer1::Dims4{1, 8, 4096, 128};
  inputs[1].type = nvinfer1::DataType::kHALF;
  inputs[2] = inputs[1];
  inputs[3].dims = nvinfer1::Dims4{1, 1, 1, 4096};
  inputs[3].type = nvinfer1::DataType::kBOOL;
  inputs[4].dims = nvinfer1::Dims4{1, 8, 3, 1024};
  inputs[4].type = nvinfer1::DataType::kBF16;
  inputs[5].dims = nvinfer1::Dims4{1, 8, 3, 1};
  inputs[5].type = nvinfer1::DataType::kBF16;
  inputs[6].dims.nbDims = 1;
  inputs[6].dims.d[0] = 1;
  inputs[6].type = nvinfer1::DataType::kINT32;
  for (auto& input : inputs) input.format = nvinfer1::TensorFormat::kLINEAR;
  output_ = inputs[0];

  EXPECT_EQ(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  // Workspace must be sized for full seq (4096), NOT window (1024).
  std::array<nvinfer1::DynamicPluginTensorDesc, 7> dynamic{};
  for (size_t i = 0; i < inputs.size(); ++i) {
    dynamic[i].desc = inputs[i];
    dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs[i].dims;
  }
  nvinfer1::DynamicPluginTensorDesc dynamic_output{};
  dynamic_output.desc = output_;
  EXPECT_EQ(build->getWorkspaceSize(dynamic.data(), inputs.size(),
                                    &dynamic_output, 1),
            LiteRtNvidiaDecodeAttentionWorkspaceBytes(8, 3, 4096, 128));

  // Type and shape mismatches on optional inputs must be rejected.
  inputs[4].type = nvinfer1::DataType::kHALF;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  inputs[4].type = nvinfer1::DataType::kBF16;
  inputs[5].dims.d[3] = 2;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  inputs[5].dims.d[3] = 1;
  inputs[6].type = nvinfer1::DataType::kHALF;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  inputs[6].type = nvinfer1::DataType::kINT32;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), 6, &output_, 1), 0);

  // Missing buffers rejected before launch.
  uint16_t sentinel = 0;
  std::array<const void*, 7> input_buffers;
  input_buffers.fill(&sentinel);
  void* output_buffer = &sentinel;
  for (size_t i = 4; i < input_buffers.size(); ++i) {
    input_buffers[i] = nullptr;
    EXPECT_NE(runtime_->enqueue(inputs.data(), &output_, input_buffers.data(),
                                &output_buffer, &sentinel, nullptr),
              0)
        << "input=" << i;
    input_buffers[i] = &sentinel;
  }
}

TEST_F(DecodeAttentionPluginTest,
       PrefillBiasModeDescriptorsZeroWorkspaceAndNullWorkspaceValidation) {
  plugin_.reset(CreateDecodeAttentionPlugin(
      -1.0e4f, /*new_keys=*/false, nullptr, /*window=*/1024, /*row_tokens=*/0,
      /*has_rel_bias=*/true, /*has_sink=*/true, /*has_pos=*/true));
  ASSERT_NE(plugin_, nullptr);
  runtime_ = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin_->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin_->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(runtime_, nullptr);
  ASSERT_NE(build, nullptr);

  std::array<nvinfer1::PluginTensorDesc, 7> inputs{};
  inputs[0].dims = nvinfer1::Dims4{1, 8, 1536, 128};
  inputs[0].type = nvinfer1::DataType::kBF16;
  inputs[1].dims = nvinfer1::Dims4{1, 8, 4096, 128};
  inputs[1].type = nvinfer1::DataType::kHALF;
  inputs[2] = inputs[1];
  inputs[3].dims = nvinfer1::Dims4{1, 1, 512, 4096};
  inputs[3].type = nvinfer1::DataType::kBOOL;
  inputs[4].dims = nvinfer1::Dims4{1, 512, 24, 1024};
  inputs[4].type = nvinfer1::DataType::kBF16;
  inputs[5].dims = nvinfer1::Dims4{1, 8, 1536, 1};
  inputs[5].type = nvinfer1::DataType::kBF16;
  inputs[6].dims.nbDims = 1;
  inputs[6].dims.d[0] = 512;
  inputs[6].type = nvinfer1::DataType::kINT32;
  for (auto& input : inputs) input.format = nvinfer1::TensorFormat::kLINEAR;
  output_ = inputs[0];

  EXPECT_EQ(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  std::array<nvinfer1::DynamicPluginTensorDesc, 7> dynamic{};
  for (size_t i = 0; i < inputs.size(); ++i) {
    dynamic[i].desc = inputs[i];
    dynamic[i].min = dynamic[i].opt = dynamic[i].max = inputs[i].dims;
  }
  nvinfer1::DynamicPluginTensorDesc dynamic_output{};
  dynamic_output.desc = output_;
  dynamic_output.min = dynamic_output.opt = dynamic_output.max = output_.dims;
  EXPECT_EQ(build->getWorkspaceSize(dynamic.data(), inputs.size(),
                                    &dynamic_output, 1),
            0u);

  // Reject mismatched rel_bias token dim, pos length, and unsupported depth.
  inputs[4].dims.d[1] = 128;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  inputs[4].dims.d[1] = 512;
  inputs[6].dims.d[0] = 128;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  inputs[6].dims.d[0] = 512;
  inputs[0].dims.d[3] = 256;
  inputs[1].dims.d[3] = 256;
  inputs[2].dims.d[3] = 256;
  output_.dims.d[3] = 256;
  EXPECT_NE(runtime_->onShapeChange(inputs.data(), inputs.size(), &output_, 1),
            0);
  inputs[0].dims.d[3] = 128;
  inputs[1].dims.d[3] = 128;
  inputs[2].dims.d[3] = 128;
  output_.dims.d[3] = 128;

  // Prefill bias allows workspace==nullptr, but still rejects null I/O buffers.
  uint16_t sentinel = 0;
  std::array<const void*, 7> input_buffers;
  input_buffers.fill(&sentinel);
  void* output_buffer = &sentinel;
  for (size_t i = 0; i < input_buffers.size(); ++i) {
    input_buffers[i] = nullptr;
    EXPECT_NE(runtime_->enqueue(inputs.data(), &output_, input_buffers.data(),
                                &output_buffer, /*workspace=*/nullptr, nullptr),
              0)
        << "input=" << i;
    input_buffers[i] = &sentinel;
  }
  void* null_out = nullptr;
  EXPECT_NE(runtime_->enqueue(inputs.data(), &output_, input_buffers.data(),
                              &null_out, /*workspace=*/nullptr, nullptr),
            0);
}

}  // namespace
}  // namespace litert::nvidia
