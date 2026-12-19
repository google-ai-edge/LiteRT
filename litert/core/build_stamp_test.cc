// Copyright 2024 Google LLC.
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

#include "litert/core/build_stamp.h"

#include <cstdint>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/test/matchers.h"

namespace litert::internal {

namespace {

using ::testing::litert::IsError;

static constexpr absl::string_view kSocModel = "TestSocModel";
static constexpr absl::string_view kSocMan = "TestSocMan";

TEST(TestBuildStamp, MakeBuildStampInputsTooLarge) {
  // NOLINTNEXTLINE
  std::string long_manufacturer(256, 'a');
  auto res = MakeBuildStamp(long_manufacturer, kSocModel);
  EXPECT_THAT(res, IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(TestBuildStamp, MakeBuildStamp) {
  auto stamp = MakeBuildStamp(kSocMan, kSocModel);
  auto pstamp = ParseBuildStamp(*stamp);
  auto [man, model] = *pstamp;
  EXPECT_EQ(man, kSocMan);
  EXPECT_EQ(model, kSocModel);
}

TEST(TestBuildStamp, ParseBuildStampWithUnterminatedFields) {
  // A stamp that did not come from MakeBuildStamp, with both fixed size fields
  // filled to the last byte.
  const std::string serialized(kSocManufacturerMaxLen + kSocModelMaxLen + 2,
                               'a');
  OwningBufferRef<uint8_t> buf(
      reinterpret_cast<const uint8_t*>(serialized.data()), serialized.size());

  auto pstamp = ParseBuildStamp(buf);
  ASSERT_TRUE(pstamp);
  auto [man, model] = *pstamp;
  EXPECT_EQ(man.size(), kSocManufacturerMaxLen + 1);
  EXPECT_EQ(model.size(), kSocModelMaxLen + 1);
}

}  // namespace

}  // namespace litert::internal
