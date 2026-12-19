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

#include "litert/vendors/nvidia/trtllm/decode_attention_tc128_policy.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(DecodeAttentionTc128PolicyTest, SupportsOnlyWideGqaDepth128Decode) {
  for (const int32_t heads : {1, 2, 4, 8, 16}) {
    EXPECT_TRUE(DecodeAttentionTc128Supports(heads, 16, 1, 128));
    EXPECT_TRUE(DecodeAttentionTc128Supports(heads, 16, 16, 128));
  }

  // Rejects non-128 head depths (e.g. depth-256 local / depth-512 global).
  for (const int32_t depth : {0, 64, 96, 127, 129, 192, 256, 512}) {
    EXPECT_FALSE(DecodeAttentionTc128Supports(2, 16, 1, depth))
        << "depth=" << depth;
  }

  // Rejects narrow-GQA decode (rows < 16) and multi-token prefill (rows > 16).
  for (const int32_t rows : {0, 1, 2, 4, 6, 8, 12, 15, 17, 32, 128, 2048}) {
    EXPECT_FALSE(DecodeAttentionTc128Supports(2, rows, 1, 128))
        << "rows=" << rows;
    EXPECT_FALSE(DecodeAttentionTc128Supports(2, rows, rows, 128))
        << "rows=" << rows;
  }

  // Rejects unsupported mask_rows and non-positive heads.
  for (const int32_t mask_rows : {-1, 0, 2, 4, 8, 15, 17, 32}) {
    EXPECT_FALSE(DecodeAttentionTc128Supports(2, 16, mask_rows, 128))
        << "mask_rows=" << mask_rows;
  }
  EXPECT_FALSE(DecodeAttentionTc128Supports(0, 16, 1, 128));
  EXPECT_FALSE(DecodeAttentionTc128Supports(-2, 16, 1, 128));
}

TEST(DecodeAttentionTc128PolicyTest, SplitCountBoundsAcrossContextAndHeads) {
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(0, 2048), 0);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 0), 0);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, -16), 0);

  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 1), 1);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 64), 1);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 65), 2);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 2048), 32);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 8192), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 16384), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 32768), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 65536), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 262144), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 393216), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 1048576), 128);
  // No int32 overflow near INT32_MAX.
  EXPECT_EQ(
      DecodeAttentionTc128MaxSplits(2, std::numeric_limits<int32_t>::max()),
      128);

  // Total splits across heads remain bounded at 256.
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(1, 65536), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2, 65536), 128);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(4, 65536), 64);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(8, 65536), 32);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(16, 65536), 16);
  EXPECT_EQ(DecodeAttentionTc128MaxSplits(2048, 65536), 1);
}

TEST(DecodeAttentionTc128PolicyTest, WorkspaceSizingAndAlignment) {
  // Invalid shapes return 0.
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(0, 16, 1, 2048, 128), 0u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 8, 1, 2048, 128), 0u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 2, 2048, 128), 0u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 1, 0, 128), 0u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 1, 2048, 256), 0u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 1, 2048, 512), 0u);

  // Single-split (seq <= 64) allocates only the mask summary.
  EXPECT_EQ(DecodeAttentionTc128SummaryBytes(1), 512u);
  EXPECT_EQ(DecodeAttentionTc128SummaryBytes(16), 1024u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 1, 64, 128), 512u);
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 16, 64, 128), 1024u);

  // seq = 2048 -> 32 splits, 64 parts:
  // acc = 64 * 16 * 128 * 4 = 524288 B, stat = 64 * 16 * 4 = 4096 B.
  EXPECT_EQ(DecodeAttentionTc128WorkspaceBytes(2, 16, 1, 2048, 128),
            512u + 524288u + 2u * 4096u);

  // Long context (8k..1M) caps identically at 2,130,432 B (mask_rows=1) and
  // 2,130,944 B (mask_rows=16), well under 2.1 MiB.
  constexpr size_t kExpectedCappedMask1 = 512u + 2097152u + 2u * 16384u;
  constexpr size_t kExpectedCappedMask16 = 1024u + 2097152u + 2u * 16384u;
  for (const int32_t seq :
       {8192, 16384, 32768, 65536, 262144, 393216, 1048576}) {
    const size_t bytes1 =
        DecodeAttentionTc128WorkspaceBytes(2, 16, 1, seq, 128);
    const size_t bytes16 =
        DecodeAttentionTc128WorkspaceBytes(2, 16, 16, seq, 128);
    EXPECT_EQ(bytes1, kExpectedCappedMask1) << "seq=" << seq;
    EXPECT_EQ(bytes16, kExpectedCappedMask16) << "seq=" << seq;
    EXPECT_EQ(bytes1 % kDecodeAttentionTc128WorkspaceAlign, 0u);
    EXPECT_EQ(bytes16 % kDecodeAttentionTc128WorkspaceAlign, 0u);
  }

  // Many KV heads never exceed the ~2.04 MiB workspace ceiling.
  for (const int32_t heads : {1, 2, 4, 8, 16, 32, 2048}) {
    const size_t bytes =
        DecodeAttentionTc128WorkspaceBytes(heads, 16, 16, 1048576, 128);
    EXPECT_GT(bytes, 0u);
    EXPECT_LE(bytes, kExpectedCappedMask16) << "heads=" << heads;
  }
}

}  // namespace
}  // namespace litert::nvidia
