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

#include "litert/vendors/nvidia/compiler/product_groups.h"

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

TEST(ProductGroupsTest, EmptyInputReturnsNoSplitGroups) {
  EXPECT_TRUE(SplitGroups({}, {}).empty());
  const std::vector<int> islands = {0, 0, -1};
  EXPECT_TRUE(SplitGroups({}, islands).empty());
}

TEST(ProductGroupsTest, IntactGroupInSingleIslandIsKept) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2, 3, 4}, /*products=*/{1, 3}},
  };
  const std::vector<int> island_of = {2, 2, 2, 2, 2};
  EXPECT_TRUE(SplitGroups(groups, island_of).empty());
}

TEST(ProductGroupsTest, GroupSplitAcrossTwoIslandsIsReturned) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2, 3, 4}, /*products=*/{1, 3}},
  };
  const std::vector<int> island_of = {0, 0, 0, 1, 1};
  EXPECT_EQ(SplitGroups(groups, island_of), (std::vector<size_t>{0}));
}

TEST(ProductGroupsTest, GroupWithUnselectedMemberIsReturned) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2, 3, 4}, /*products=*/{1, 3}},
  };
  // Both products are selected in island 0, but non-product member 2 is on CPU.
  const std::vector<int> island_of = {0, 0, -1, 0, 0};
  EXPECT_EQ(SplitGroups(groups, island_of), (std::vector<size_t>{0}));
}

TEST(ProductGroupsTest, GroupWithPartiallySelectedProductsIsReturned) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2, 3}, /*products=*/{1, 3}},
  };
  // Product 1 is in island 0 while product 3 is unselected.
  const std::vector<int> island_of = {0, 0, 0, -1};
  EXPECT_EQ(SplitGroups(groups, island_of), (std::vector<size_t>{0}));
}

TEST(ProductGroupsTest, GroupWithNoSelectedProductsIsNotReturned) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2, 3, 4}, /*products=*/{1, 3}},
  };
  // Non-product members stay selected in different islands, while all products
  // are already on CPU (-1): the group has no product left to drop.
  const std::vector<int> island_of = {0, -1, 1, -1, 2};
  EXPECT_TRUE(SplitGroups(groups, island_of).empty());
}

TEST(ProductGroupsTest, TwoGroupsReturnsOnlySplitGroup) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2}, /*products=*/{1}},
      {/*members=*/{3, 4, 5}, /*products=*/{4}},
  };
  const std::vector<int> island_of = {0, 0, 0, 1, 1, 2};
  EXPECT_EQ(SplitGroups(groups, island_of), (std::vector<size_t>{1}));
}

TEST(ProductGroupsTest, CascadingSplitConvergesAcrossIterations) {
  const std::vector<ProductGroup> groups = {
      {/*members=*/{0, 1, 2}, /*products=*/{1}},
      {/*members=*/{3, 4, 5}, /*products=*/{4}},
  };
  // Iteration 1: group 0 is split (member 2 unselected), group 1 is intact in
  // island 0.
  std::vector<int> island_of = {0, 0, -1, 0, 0, 0};
  EXPECT_EQ(SplitGroups(groups, island_of), (std::vector<size_t>{0}));

  // Dropping group 0's product (op 1) triggers re-islanding where group 1's
  // members land in islands 0 and 1.
  island_of = {0, -1, -1, 0, 1, 1};
  EXPECT_EQ(SplitGroups(groups, island_of), (std::vector<size_t>{1}));

  // Dropping group 1's product (op 4) leaves no product selected in either
  // group; the fixed-point loop terminates cleanly.
  island_of = {0, -1, -1, 0, -1, 1};
  EXPECT_TRUE(SplitGroups(groups, island_of).empty());
}

TEST(ProductGroupsTest, EmptyMembersOrOutOfRangeIdsHandledSafely) {
  // Empty products: nothing selected -> not split.
  const std::vector<ProductGroup> no_products = {
      {/*members=*/{0, 1}, /*products=*/{}},
  };
  const std::vector<int> island_of = {0, 1};
  EXPECT_TRUE(SplitGroups(no_products, island_of).empty());

  // Empty members with a selected product -> split.
  const std::vector<ProductGroup> no_members = {
      {/*members=*/{}, /*products=*/{0}},
  };
  EXPECT_EQ(SplitGroups(no_members, island_of), (std::vector<size_t>{0}));

  // Negative or out-of-range member ID is treated as unselected (-1).
  const std::vector<ProductGroup> bad_member = {
      {/*members=*/{0, -5}, /*products=*/{0}},
      {/*members=*/{0, 99}, /*products=*/{0}},
  };
  EXPECT_EQ(SplitGroups(bad_member, island_of), (std::vector<size_t>{0, 1}));

  // Negative / out-of-range product IDs only -> no selected product.
  const std::vector<ProductGroup> bad_product = {
      {/*members=*/{0, 1}, /*products=*/{-1, 42}},
  };
  EXPECT_TRUE(SplitGroups(bad_product, island_of).empty());
}

}  // namespace
}  // namespace litert::nvidia
