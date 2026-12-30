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

#include "litert/vendors/nvidia/dispatch/dump_output_filter.h"

#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// One allocation stands for a step's device memory: only addresses count.
class ClassifyStateOutputsTest : public testing::Test {
 protected:
  char memory_[64] = {};
  const void* tokens_ = memory_;
  const void* cache_a_ = memory_ + 8;
  const void* cache_b_ = memory_ + 16;
  const void* logits_ = memory_ + 32;
  const void* elsewhere_ = memory_ + 48;
};

TEST_F(ClassifyStateOutputsTest, AnAliasedOutputIsStateWhereverItIsBound) {
  // In its input's buffer, in a buffer of its own (dispatch seeds it and
  // rebinds the input), and without device memory.
  EXPECT_EQ(ClassifyStateOutputs({1, 1, 1}, {tokens_, cache_a_},
                                 {cache_a_, elsewhere_, nullptr}),
            (std::vector<bool>{true, true, true}));
  // Input 0 can be aliased: only a negative entry is no alias.
  EXPECT_EQ(ClassifyStateOutputs({0}, {cache_a_}, {elsewhere_}),
            (std::vector<bool>{true}));
}

TEST_F(ClassifyStateOutputsTest, AnOutputAtAnInputsAddressIsState) {
  // No engine alias: bound in place of a marked input, or staged and copied
  // back, the output's buffer is an input's.
  EXPECT_EQ(ClassifyStateOutputs({-1, -1}, {tokens_, cache_a_, cache_b_},
                                 {cache_b_, cache_a_}),
            (std::vector<bool>{true, true}));
}

TEST_F(ClassifyStateOutputsTest, AnOutputInABufferOfItsOwnIsNotState) {
  EXPECT_EQ(ClassifyStateOutputs({-1}, {tokens_, cache_a_}, {logits_}),
            (std::vector<bool>{false}));
  EXPECT_EQ(ClassifyStateOutputs({-1}, {}, {logits_}),
            (std::vector<bool>{false}));
}

TEST_F(ClassifyStateOutputsTest, OnlyAnInputsOwnAddressCounts) {
  // An output that starts inside an input's buffer, or behind it, is at no
  // input's address: what LITERT_NVIDIA_DISPATCH_DUMP_OUTPUTS has marked so
  // far.
  const void* inside_cache_a = memory_ + 9;
  EXPECT_EQ(
      ClassifyStateOutputs({-1, -1}, {cache_a_}, {inside_cache_a, cache_b_}),
      (std::vector<bool>{false, false}));
}

TEST_F(ClassifyStateOutputsTest, ANullAddressIsNoInputs) {
  EXPECT_EQ(ClassifyStateOutputs({-1}, {nullptr, cache_a_}, {nullptr}),
            (std::vector<bool>{false}));
}

TEST_F(ClassifyStateOutputsTest, OutputsPastTheAliasListHaveNoAlias) {
  EXPECT_EQ(ClassifyStateOutputs({}, {cache_a_}, {cache_a_, logits_}),
            (std::vector<bool>{true, false}));
  EXPECT_EQ(ClassifyStateOutputs({2}, {cache_a_}, {elsewhere_, logits_}),
            (std::vector<bool>{true, false}));
  // One flag per output, whatever the list's length.
  EXPECT_EQ(ClassifyStateOutputs({-1, 0, 0}, {cache_a_}, {logits_}),
            (std::vector<bool>{false}));
  EXPECT_TRUE(ClassifyStateOutputs({}, {}, {}).empty());
}

TEST_F(ClassifyStateOutputsTest, ADecodeStepKeepsItsLogitsAndAPrefillNothing) {
  // A decode step: two caches in place, one an engine alias and one not, and
  // the logits.
  EXPECT_EQ(ClassifyStateOutputs({1, -1, -1}, {tokens_, cache_a_, cache_b_},
                                 {cache_a_, cache_b_, logits_}),
            (std::vector<bool>{true, true, false}));
  // A prefill: nothing but caches.
  EXPECT_EQ(ClassifyStateOutputs({1, 2}, {tokens_, cache_a_, cache_b_},
                                 {cache_a_, cache_b_}),
            (std::vector<bool>{true, true}));
}

constexpr size_t kFloat32Bytes = 4;
// Float16 values, and float32 values the engine keeps as FP16.
constexpr size_t kHalfBytes = 2;

TEST(TopKDumpRowsTest, DecodeLogitsAreOneRow) {
  // [1, 1, V] or [1, V].
  for (const size_t vocab :
       {size_t{65536}, size_t{65537}, size_t{200000}, size_t{262144}}) {
    EXPECT_EQ(TopKDumpRows(/*state=*/false, vocab, vocab * kFloat32Bytes,
                           kFloat32Bytes),
              1u)
        << vocab;
    EXPECT_EQ(
        TopKDumpRows(/*state=*/false, vocab, vocab * kHalfBytes, kHalfBytes),
        1u)
        << vocab;
  }
}

TEST(TopKDumpRowsTest, VerifyAndPrefillLogitsKeepEveryRow) {
  for (const size_t vocab : {size_t{65536}, size_t{200000}, size_t{262144}}) {
    // A verify step's [1, R, V].
    for (const size_t rows : {size_t{4}, size_t{5}}) {
      EXPECT_EQ(TopKDumpRows(/*state=*/false, vocab,
                             rows * vocab * kFloat32Bytes, kFloat32Bytes),
                rows)
          << vocab;
      EXPECT_EQ(TopKDumpRows(/*state=*/false, vocab, rows * vocab * kHalfBytes,
                             kHalfBytes),
                rows)
          << vocab;
    }
  }
  // A prefill chunk's [1, T, V].
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 65536,
                         size_t{1024} * 65536 * kFloat32Bytes, kFloat32Bytes),
            1024u);
}

TEST(TopKDumpRowsTest, AStateIsLeftOutHoweverWide) {
  // A float32 value cache [1, 2, 8, 65536] of a context of 65,536 tokens,
  // kept as FP16: as wide as a vocabulary.
  constexpr size_t kCacheBytes = size_t{2} * 8 * 65536 * kHalfBytes;
  EXPECT_EQ(TopKDumpRows(/*state=*/true, 65536, kCacheBytes, kHalfBytes), 0u);
  // Only the state flag tells it from 16 rows of logits.
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 65536, kCacheBytes, kHalfBytes), 16u);
  // The cache [1, 2, 8, 131072] of a context twice as long: wider than the
  // narrowest vocabulary.
  constexpr size_t kLongCacheBytes = size_t{2} * 8 * 131072 * kHalfBytes;
  EXPECT_EQ(TopKDumpRows(/*state=*/true, 131072, kLongCacheBytes, kHalfBytes),
            0u);
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 131072, kLongCacheBytes, kHalfBytes),
            16u);
  // A state of any shape.
  EXPECT_EQ(TopKDumpRows(/*state=*/true, 262144, size_t{262144} * kFloat32Bytes,
                         kFloat32Bytes),
            0u);
}

TEST(TopKDumpRowsTest, AnOutputNarrowerThanAVocabularyIsLeftOut) {
  EXPECT_EQ(kTopKDumpMinColumns, size_t{65536});
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 65535, size_t{65535} * kFloat32Bytes,
                         kFloat32Bytes),
            0u);
  // An activation [1, 1, 4096], and a cache of a shorter context.
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 4096, size_t{4096} * kFloat32Bytes,
                         kFloat32Bytes),
            0u);
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 32768,
                         size_t{2} * 8 * 32768 * kHalfBytes, kHalfBytes),
            0u);
  EXPECT_EQ(TopKDumpRows(/*state=*/false, 0, 1024, kFloat32Bytes), 0u);
}

TEST(TopKDumpRowsTest, ValuesThatAreNotWholeRowsAreLeftOut) {
  constexpr size_t kVocab = 65536;
  EXPECT_EQ(TopKDumpRows(/*state=*/false, kVocab, (kVocab - 1) * kFloat32Bytes,
                         kFloat32Bytes),
            0u);
  // One row and a half.
  EXPECT_EQ(TopKDumpRows(/*state=*/false, kVocab, kVocab * 6, kFloat32Bytes),
            0u);
  EXPECT_EQ(TopKDumpRows(/*state=*/false, kVocab, 0, kFloat32Bytes), 0u);
  EXPECT_EQ(TopKDumpRows(/*state=*/false, kVocab, kVocab * kFloat32Bytes, 0),
            0u);
  // A dynamic last dimension (-1) read as a size.
  EXPECT_EQ(TopKDumpRows(/*state=*/false, std::numeric_limits<size_t>::max(),
                         kVocab * kFloat32Bytes, kFloat32Bytes),
            0u);
  // Bytes behind the last whole value are no value.
  EXPECT_EQ(TopKDumpRows(/*state=*/false, kVocab, kVocab * kFloat32Bytes + 3,
                         kFloat32Bytes),
            1u);
}

}  // namespace
}  // namespace litert::nvidia
