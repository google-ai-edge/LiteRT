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

#include "litert/runtime/tensor_identifier.h"

#include <cstddef>

#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/hash/hash.h"  // from @com_google_absl

namespace litert::internal {
namespace {

TEST(TensorIdentifierTest, EqualityAndFlatHashMapLookup) {
  absl::flat_hash_map<TfLiteTensorIdentifier, int, TensorIdentifierHash,
                      TensorIdentifierEqual>
      tensor_map;
  constexpr int kNumSubgraphs = 4;
  constexpr int kTensorsPerSubgraph = 256;
  for (int s = 0; s < kNumSubgraphs; ++s) {
    for (int t = 0; t < kTensorsPerSubgraph; ++t) {
      tensor_map.emplace(TfLiteTensorIdentifier{s, t},
                         s * kTensorsPerSubgraph + t);
    }
  }
  EXPECT_EQ(tensor_map.size(), kNumSubgraphs * kTensorsPerSubgraph);
  for (int s = 0; s < kNumSubgraphs; ++s) {
    for (int t = 0; t < kTensorsPerSubgraph; ++t) {
      auto it = tensor_map.find(TfLiteTensorIdentifier{s, t});
      ASSERT_NE(it, tensor_map.end());
      EXPECT_EQ(it->second, s * kTensorsPerSubgraph + t);
    }
  }
}

TEST(TensorIdentifierTest, MatchesAbslHash) {
  const TfLiteTensorIdentifier id{3, 42};
  EXPECT_EQ(TensorIdentifierHash()(id),
            absl::Hash<TfLiteTensorIdentifier>()(id));
}

TEST(TensorIdentifierTest, HighBitsHaveEntropyAcrossSequentialIds) {
  // SwissTable MultiplyHigh H1 indexing relies on entropy in the high bits of
  // the hash; an unmixed std::hash<int> XOR leaves the top bits zero on libc++.
  absl::flat_hash_set<std::size_t> high_buckets;
  constexpr int kNumTensors = 1024;
  constexpr int kShift = sizeof(std::size_t) * 8 - 10;
  for (int t = 0; t < kNumTensors; ++t) {
    const std::size_t h = TensorIdentifierHash()(TfLiteTensorIdentifier{0, t});
    high_buckets.insert(h >> kShift);
  }
  // With uniform 10-bit top buckets across 1024 keys, expected unique buckets
  // is ~647 (vs. 1 for an unmixed identity hash).
  EXPECT_GT(high_buckets.size(), 500);
}

}  // namespace
}  // namespace litert::internal
