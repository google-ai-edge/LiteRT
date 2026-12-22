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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PRODUCT_GROUPS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PRODUCT_GROUPS_H_

#include <cstddef>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl

// Pure-host island-split check for matched op groups (such as plain-op
// factorized MLPs) whose product ops only have a lowering when the whole group
// lands in one compiled engine.
//
// Plain functions without TensorRT or CUDA headers, so that host CPU tests and
// Windows non-CUDA builds cover them directly.
namespace litert::nvidia {

// A matched group of ops indexed into a subgraph's op array: `members` holds
// every op required for the region matcher to succeed in the compiled engine,
// and `products` holds the subset of ops that have no standalone lowering and
// must be dropped back to the CPU whenever the group is split.
struct ProductGroup {
  std::vector<int> members;
  std::vector<int> products;
};

// Returns the indices in `groups` of every group that has at least one selected
// product (`island_of[p] >= 0`) and does not have all of its `members` (and
// `products`) in the same non-negative island. Unselected ops have island `-1`
// (and out-of-range or negative op indices are treated as unselected).
inline std::vector<size_t> SplitGroups(absl::Span<const ProductGroup> groups,
                                       absl::Span<const int> island_of) {
  const auto island_of_op = [&](int op) -> int {
    if (op < 0 || static_cast<size_t>(op) >= island_of.size()) {
      return -1;
    }
    return island_of[static_cast<size_t>(op)];
  };
  std::vector<size_t> split;
  for (size_t i = 0; i < groups.size(); ++i) {
    const ProductGroup& group = groups[i];
    int product_island = -1;
    for (const int p : group.products) {
      const int island = island_of_op(p);
      if (island >= 0) {
        product_island = island;
        break;
      }
    }
    if (product_island < 0) {
      continue;
    }
    bool intact = !group.members.empty();
    for (const int m : group.members) {
      if (island_of_op(m) != product_island) {
        intact = false;
        break;
      }
    }
    if (intact) {
      for (const int p : group.products) {
        if (island_of_op(p) != product_island) {
          intact = false;
          break;
        }
      }
    }
    if (!intact) {
      split.push_back(i);
    }
  }
  return split;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PRODUCT_GROUPS_H_
