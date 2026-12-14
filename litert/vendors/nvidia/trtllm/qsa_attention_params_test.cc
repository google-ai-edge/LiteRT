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

// What the sparse attention launch (qsa_sparse_attention.h) decides on the
// host, before anything reaches a device: which parameters it takes, and the
// workspace it asks for. Runs without a GPU.

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"
#include "litert/vendors/nvidia/trtllm/qsa_sparse_attention.h"

namespace {

// A decode step over INT8 caches that the launch takes.
LiteRtNvidiaQsaAttentionParams Int8Params() {
  LiteRtNvidiaQsaAttentionParams p = {};
  p.rows = 1;
  p.q_heads = 8;
  p.kv_heads = 2;
  p.head_dim = 128;
  p.cache_len = 4096;
  p.block_topk = 64;
  p.q_type = kLiteRtNvidiaQsaBFloat16;
  p.cache_type = kLiteRtNvidiaQsaCacheInt8;
  p.value_columns = 1;
  p.mask_type = kLiteRtNvidiaQsaMaskBool;
  p.scale = 0.125f;
  p.k_scale = 0.01f;
  p.v_scale = 0.02f;
  return p;
}

TEST(QsaAttentionParamsTest, TakesInt8CachesWithPositiveFiniteScales) {
  LiteRtNvidiaQsaAttentionParams p = Int8Params();
  EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
  p.value_columns = 0;
  EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
  p.rows = 1024;
  EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
}

TEST(QsaAttentionParamsTest, RefusesInt8CachesWithoutUsableScales) {
  const float bad[] = {0.0f, -0.01f, std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::quiet_NaN()};
  for (const float scale : bad) {
    LiteRtNvidiaQsaAttentionParams p = Int8Params();
    p.k_scale = scale;
    EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p)) << "k " << scale;
    EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), 0u);
    p = Int8Params();
    p.v_scale = scale;
    EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p)) << "v " << scale;
    EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), 0u);
  }
}

// The launch returns before it touches the device or any of its operands.
TEST(QsaAttentionParamsTest, LaunchRefusesInt8CachesWithoutScales) {
  LiteRtNvidiaQsaAttentionParams p = Int8Params();
  p.k_scale = 0.0f;
  p.v_scale = 0.0f;
  int32_t operand = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchQsaAttention(&p, &operand, &operand, &operand,
                                           &operand, &operand, nullptr,
                                           &operand, &operand, nullptr),
            cudaErrorInvalidValue);
}

TEST(QsaAttentionParamsTest, Int8IsATypeOfCachesOnly) {
  LiteRtNvidiaQsaAttentionParams p = Int8Params();
  p.q_type = kLiteRtNvidiaQsaCacheInt8;
  EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p));
}

TEST(QsaAttentionParamsTest, FloatCachesNeedNoScales) {
  for (const int32_t type :
       {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16}) {
    LiteRtNvidiaQsaAttentionParams p = Int8Params();
    p.cache_type = type;
    p.k_scale = 0.0f;
    p.v_scale = 0.0f;
    EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p)) << type;
  }
  LiteRtNvidiaQsaAttentionParams p = Int8Params();
  p.cache_type = kLiteRtNvidiaQsaBFloat16;
  EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p));
}

// INT8 caches take the steps FP32 caches take, lists and partial sums in the
// workspace alike; FP16 caches holding values as rows have a path of their
// own for one row, which needs less.
TEST(QsaAttentionParamsTest, Int8CachesAskForTheWorkspaceOfFloat32Caches) {
  for (const int rows : {1, 4, 1024}) {
    for (const int columns : {0, 1}) {
      LiteRtNvidiaQsaAttentionParams p = Int8Params();
      p.rows = rows;
      p.value_columns = columns;
      p.block_topk = 512;
      p.cache_len = 1 << 20;
      const size_t int8_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
      EXPECT_GT(int8_bytes, 0u);
      p.cache_type = kLiteRtNvidiaQsaFloat32;
      EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), int8_bytes)
          << rows << " rows, columns " << columns;
    }
  }
}

// The longest cache the launch takes, with INT8 caches as with others.
TEST(QsaAttentionParamsTest, TakesACacheOfUpToTwoToTheTwentyKeys) {
  LiteRtNvidiaQsaAttentionParams p = Int8Params();
  p.block_topk = 512;
  p.cache_len = 1 << 20;
  EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
  p.cache_len = (1 << 20) + 1;
  EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p));
}

// With int8_tiled enabled, multi-row steps over INT8 caches holding values as
// rows take the tiled plan's workspace (matching FP16 tiled for prefill chunks
// where the multi-row plan dominates one-row); single-row decode, column-major
// caches, and int8_tiled == 0 keep the CUDA-core FP32 plan's workspace.
TEST(QsaAttentionParamsTest, Int8TiledUsesTiledWorkspaceForMultiRowRowsOnly) {
  LiteRtNvidiaQsaAttentionParams p = Int8Params();
  p.q_heads = 16;
  p.kv_heads = 2;
  p.head_dim = 256;
  p.cache_len = 262144;
  p.block_topk = 512;

  // Single-row decode keeps the CUDA-core workspace even with int8_tiled set.
  p.rows = 1;
  p.value_columns = 0;
  p.int8_tiled = 0;
  const size_t decode_legacy = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
  for (int32_t mode : {1, 2}) {
    p.int8_tiled = mode;
    EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), decode_legacy)
        << "decode mode=" << mode;
  }

  // Column-major INT8 caches never tile.
  p.rows = 1024;
  p.value_columns = 1;
  p.int8_tiled = 0;
  const size_t generic_1024 = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
  for (int32_t mode : {1, 2}) {
    p.int8_tiled = mode;
    EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), generic_1024)
        << "columns mode=" << mode;
  }

  // Row-major multi-row INT8 caches with int8_tiled = 1 or 2 share the exact
  // same tiled plan workspace.
  p.value_columns = 0;
  p.int8_tiled = 1;
  const size_t int8_tiled_1024 = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
  EXPECT_GT(int8_tiled_1024, generic_1024);
  p.int8_tiled = 2;
  EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), int8_tiled_1024);
  LiteRtNvidiaQsaAttentionParams fp16 = p;
  fp16.cache_type = kLiteRtNvidiaQsaFloat16;
  fp16.k_scale = 0.0f;
  fp16.v_scale = 0.0f;
  fp16.int8_tiled = 0;
  EXPECT_EQ(int8_tiled_1024, LiteRtNvidiaQsaAttentionWorkspaceBytes(&fp16));
}

TEST(QsaAttentionParamsTest,
     OutTypeAndQueryRoundTypeValidationAndWorkspaceInvariance) {
  const LiteRtNvidiaQsaAttentionParams base = Int8Params();
  const size_t base_ws = LiteRtNvidiaQsaAttentionWorkspaceBytes(&base);
  ASSERT_GT(base_ws, 0u);
  for (int32_t out_type :
       {kLiteRtNvidiaQsaTypeDefault, kLiteRtNvidiaQsaTypeFloat32,
        kLiteRtNvidiaQsaTypeFloat16, kLiteRtNvidiaQsaTypeBFloat16}) {
    for (int32_t q_round_type :
         {kLiteRtNvidiaQsaTypeDefault, kLiteRtNvidiaQsaTypeFloat32,
          kLiteRtNvidiaQsaTypeFloat16, kLiteRtNvidiaQsaTypeBFloat16}) {
      LiteRtNvidiaQsaAttentionParams p = base;
      p.out_type = out_type;
      p.q_round_type = q_round_type;
      EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p))
          << "out_type=" << out_type << " q_round_type=" << q_round_type;
      EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), base_ws);
    }
  }
  for (int32_t bad : {-1, 4, 99}) {
    LiteRtNvidiaQsaAttentionParams p = base;
    p.out_type = bad;
    EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p)) << "out_type=" << bad;
    EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), 0u);
    p = base;
    p.q_round_type = bad;
    EXPECT_FALSE(LiteRtNvidiaQsaAttentionSupports(&p))
        << "q_round_type=" << bad;
    EXPECT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p), 0u);
  }
}

}  // namespace
