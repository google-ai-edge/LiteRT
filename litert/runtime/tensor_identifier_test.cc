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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/hash/hash_testing.h"  // from @com_google_absl

namespace litert::internal {
namespace {

using ::testing::Pair;
using ::testing::UnorderedElementsAre;

TEST(TensorIdentifierTest, ImplementsAbslHashCorrectly) {
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      TfLiteTensorIdentifier{0, 0},
      TfLiteTensorIdentifier{0, 0},
      TfLiteTensorIdentifier{0, 1},
      TfLiteTensorIdentifier{1, 0},
      TfLiteTensorIdentifier{1, 1},
      TfLiteTensorIdentifier{-1, -1},
      TfLiteTensorIdentifier{123, 456},
      TfLiteTensorIdentifier{456, 123},
  }));
}

TEST(TensorIdentifierTest, SupportsDefaultHashContainers) {
  absl::flat_hash_set<TfLiteTensorIdentifier> tensor_set;
  tensor_set.insert({0, 1});
  tensor_set.insert({1, 0});
  tensor_set.insert({0, 1});
  EXPECT_THAT(tensor_set, UnorderedElementsAre(TfLiteTensorIdentifier{0, 1},
                                               TfLiteTensorIdentifier{1, 0}));

  absl::flat_hash_map<TfLiteTensorIdentifier, int> tensor_map;
  tensor_map[{0, 1}] = 10;
  tensor_map[{1, 0}] = 20;
  tensor_map[{0, 1}] = 30;
  EXPECT_THAT(tensor_map,
              UnorderedElementsAre(Pair(TfLiteTensorIdentifier{0, 1}, 30),
                                   Pair(TfLiteTensorIdentifier{1, 0}, 20)));
}

}  // namespace
}  // namespace litert::internal
