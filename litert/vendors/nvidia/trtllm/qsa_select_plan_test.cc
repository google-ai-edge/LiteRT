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

#include "litert/vendors/nvidia/trtllm/qsa_select_plan.h"

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia::qsa {
namespace {

// Whether a CTA that selects among `count` keys with `keys` keys a thread
// reads them all: a thread reads the first `keys` of its run.
bool HoldsEveryKey(int32_t count, int32_t keys) {
  return SelectRun(count, SelectThreads(count, keys)) <= keys;
}

// The keys of `count` that the CTA does not read: those past the first
// `keys` of a thread's run.
int32_t UnreadKeys(int32_t count, int32_t keys) {
  const int32_t run = SelectRun(count, SelectThreads(count, keys));
  int32_t unread = 0;
  for (int32_t i = 0; i < count; ++i) unread += i % run >= keys ? 1 : 0;
  return unread;
}

// Row lengths up to 20,000 blocks, and those at and around every multiple of
// the smallest chunk up to 1,100 chunks (9 million tokens).
std::vector<int32_t> RowLengths() {
  std::vector<int32_t> lengths;
  for (int32_t blocks = 1; blocks <= 20000; ++blocks) lengths.push_back(blocks);
  for (int32_t chunks = 10; chunks <= 1100; ++chunks) {
    for (int32_t delta : {-1, 0, 1}) {
      lengths.push_back(chunks * kSelectChunk + delta);
    }
  }
  return lengths;
}

// Every selection the kernels take, and a sample of the larger ones.
std::vector<int32_t> Selections() {
  std::vector<int32_t> selections;
  for (int32_t topk = 1; topk <= 600; ++topk) selections.push_back(topk);
  for (int32_t topk = 601; topk <= 4096; topk += 7) selections.push_back(topk);
  selections.push_back(4096);
  return selections;
}

TEST(QsaSelectPlanTest, ThreadsAreWholeWarpsOfACta) {
  EXPECT_EQ(SelectThreads(1, kStageKeys), 32);
  EXPECT_EQ(SelectThreads(256, kStageKeys), 32);
  EXPECT_EQ(SelectThreads(257, kStageKeys), 64);
  EXPECT_EQ(SelectThreads(2048, kStageKeys), 256);
  EXPECT_EQ(SelectThreads(4096, kStageKeys), 512);
  EXPECT_EQ(SelectThreads(8192, kStageKeys), kSelectThreads);
  EXPECT_EQ(SelectThreads(32768, kKeysPerThread), kSelectThreads);
  // No more than a CTA has, however many keys.
  EXPECT_EQ(SelectThreads(65536, kKeysPerThread), kSelectThreads);
}

TEST(QsaSelectPlanTest, RunsAreMultiplesOfFourThatCoverTheKeys) {
  for (int32_t threads : {32, 64, 256, 544, 1024}) {
    for (int32_t count : {0, 1, 3, 4, 5, 2048, 4095, 8192, 16896, 32768}) {
      const int32_t run = SelectRun(count, threads);
      EXPECT_EQ(run % 4, 0);
      EXPECT_GE(int64_t{run} * threads, count);
      EXPECT_LT(int64_t{run - 4} * threads, count) << count << " " << threads;
    }
  }
}

// The requirement of the kernel, for every CTA of every plan: the chunks of
// the first stage (the last one may be short), the candidates of the second,
// and the rows of one stage.
TEST(QsaSelectPlanTest, EveryCtaHoldsEveryKeyItIsGiven) {
  for (const int32_t blocks : RowLengths()) {
    for (const int32_t topk : Selections()) {
      const int32_t chunk = SelectChunkBlocks(blocks, topk);
      if (chunk == 0) {
        ASSERT_EQ(SelectChunks(blocks, topk), 0);
        ASSERT_EQ(SelectCandidates(blocks, topk), 0);
        if (blocks <= kKeysPerThread * kSelectThreads) {
          ASSERT_TRUE(HoldsEveryKey(blocks, kKeysPerThread))
              << blocks << " blocks";
        }
        continue;
      }
      const int32_t chunks = SelectChunks(blocks, topk);
      ASSERT_EQ(chunks, (blocks + chunk - 1) / chunk);
      // A first-stage CTA has the threads of a whole chunk.
      const int32_t stage_threads = SelectThreads(chunk, kStageKeys);
      ASSERT_LE(SelectRun(chunk, stage_threads), kStageKeys)
          << blocks << " blocks, top " << topk;
      const int32_t last = blocks - (chunks - 1) * chunk;
      ASSERT_GE(last, 1);
      ASSERT_LE(SelectRun(last, stage_threads), kStageKeys);
      const int32_t candidates = SelectCandidates(blocks, topk);
      ASSERT_EQ(candidates, chunks * topk);
      ASSERT_LE(candidates, kKeysPerThread * kSelectThreads);
      ASSERT_TRUE(HoldsEveryKey(candidates, SelectListKeys(candidates)))
          << blocks << " blocks, top " << topk << ": " << candidates
          << " candidates";
    }
  }
}

// A chunk is a whole number of the smallest ones (its rows start 16-byte
// aligned where the row does), no more than a first-stage CTA holds, and at
// least four selections long.
TEST(QsaSelectPlanTest, ChunksAreMultiplesOfTheSmallestAndFitTheFirstStage) {
  for (const int32_t blocks : RowLengths()) {
    for (const int32_t topk : Selections()) {
      const int32_t chunk = SelectChunkBlocks(blocks, topk);
      if (chunk == 0) continue;
      ASSERT_EQ(chunk % kSelectChunk, 0);
      ASSERT_LE(chunk, kStageKeys * kSelectThreads);
      ASSERT_GE(chunk, 4 * topk);
      ASSERT_GT(blocks, 2 * kSelectChunk);
    }
  }
}

// Where chunks of the smallest size leave no more candidates than the second
// stage holds, the plan is the one with those chunks: the launches such rows
// had before chunks could grow.
TEST(QsaSelectPlanTest, SmallestChunksWhereTheySuffice) {
  for (const int32_t blocks : RowLengths()) {
    for (const int32_t topk : Selections()) {
      const bool two_stages =
          blocks > 2 * kSelectChunk && 4 * topk <= kSelectChunk;
      const int64_t smallest =
          (int64_t{blocks} + kSelectChunk - 1) / kSelectChunk * topk;
      if (two_stages && smallest <= kKeysPerThread * kSelectThreads) {
        ASSERT_EQ(SelectChunkBlocks(blocks, topk), kSelectChunk)
            << blocks << " blocks, top " << topk;
      } else if (!two_stages) {
        ASSERT_EQ(SelectChunkBlocks(blocks, topk), 0)
            << blocks << " blocks, top " << topk;
      } else {
        ASSERT_NE(SelectChunkBlocks(blocks, topk), kSelectChunk)
            << blocks << " blocks, top " << topk;
      }
    }
  }
}

TEST(QsaSelectPlanTest, ChunksGrowWithTheRow) {
  // A context of 2^20 tokens with 512 places: 128 of the smallest chunks
  // would leave 65,536 candidates, of which a second-stage CTA reads half.
  EXPECT_FALSE(HoldsEveryKey(128 * 512, kKeysPerThread));
  EXPECT_EQ(UnreadKeys(128 * 512, kKeysPerThread), 32768);
  EXPECT_EQ(SelectChunkBlocks(1 << 18, 512), 4096);
  EXPECT_EQ(SelectChunks(1 << 18, 512), 64);
  EXPECT_EQ(SelectCandidates(1 << 18, 512), 32768);
  EXPECT_EQ(UnreadKeys(32768, kKeysPerThread), 0);
  // The fewest places that overflowed it there, and the most that did not.
  EXPECT_FALSE(HoldsEveryKey(128 * 257, kKeysPerThread));
  EXPECT_EQ(SelectChunkBlocks(1 << 18, 257), 4096);
  EXPECT_EQ(SelectChunkBlocks(1 << 18, 256), kSelectChunk);
  // A few blocks more need the next size, which holds twice the row.
  EXPECT_EQ(SelectChunkBlocks((1 << 18) + 5, 512), 8192);
  EXPECT_EQ(SelectChunks((1 << 18) + 5, 512), 33);
  EXPECT_EQ(SelectChunkBlocks(1 << 19, 512), 8192);
  EXPECT_EQ(SelectCandidates(1 << 19, 512), 32768);
  // Past that no chunk of a first-stage CTA is large enough: one stage, from
  // the scores in memory.
  EXPECT_EQ(SelectChunkBlocks((1 << 19) + 1, 512), 0);
  EXPECT_EQ(SelectChunkBlocks(1 << 20, 512), 0);
  // Fewer places leave fewer candidates: longer rows keep small chunks.
  EXPECT_EQ(SelectChunkBlocks(1 << 20, 64), kSelectChunk);
  EXPECT_EQ(SelectChunkBlocks(1 << 21, 64), 4096);
  // The rows that select in two stages with the smallest chunks as before.
  EXPECT_EQ(SelectChunkBlocks(1 << 17, 512), kSelectChunk);
  EXPECT_EQ(SelectCandidates(1 << 17, 512), 32768);
  EXPECT_EQ(SelectChunkBlocks(40000, 512), kSelectChunk);
  EXPECT_EQ(SelectChunkBlocks(9000, 300), kSelectChunk);
  EXPECT_EQ(SelectListKeys(SelectCandidates(9000, 300)), kStageKeys);
  EXPECT_EQ(SelectListKeys(SelectCandidates(40000, 512)), kKeysPerThread);
  // And those that never did: short rows and large selections.
  EXPECT_EQ(SelectChunkBlocks(4096, 512), 0);
  EXPECT_EQ(SelectChunkBlocks(40000, 513), 0);
  EXPECT_EQ(SelectChunkBlocks(1 << 18, 0), 0);
}

TEST(QsaSelectPlanTest, StreamSelectionBoundsAndInvariants) {
  EXPECT_EQ(kStreamGroups % kStreamThreads, 0);
  EXPECT_EQ(kStreamMaxBlocks % (32 * kStreamThreads), 0);
  EXPECT_LE(kStreamMaxTopk, kStreamBuf);
  EXPECT_LE(kStreamMaxTopk, kStreamGroups);
  for (const int32_t blocks :
       {1, 2048, 4096, 4097, 4100, 8192, 16384, 32768, 40000, 65536, 65537}) {
    for (const int32_t topk : {0, 1, 256, 257, 512, 1024, 1025, 4096}) {
      const bool want =
          blocks > 4096 && blocks <= 65536 && topk >= 1 && topk <= 1024;
      EXPECT_EQ(SelectsByStream(blocks, topk), want)
          << blocks << " blocks, top " << topk;
    }
  }
}

}  // namespace
}  // namespace litert::nvidia::qsa
