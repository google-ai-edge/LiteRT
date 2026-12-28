// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/tools/flags/input_shape_flags.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_compiler_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_compiler_options.h"
#include "litert/test/matchers.h"

namespace litert {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Pair;

std::string ToToml(const CompilerOptions& options) {
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  if (LrtGetOpaqueCompilerOptionsData(options.Get(), &identifier, &payload,
                                      &payload_deleter) != kLiteRtStatusOk) {
    return "";
  }
  std::string toml_str(static_cast<const char*>(payload));
  if (payload_deleter) payload_deleter(payload);
  return toml_str;
}

class InputShapeFlagsTest : public ::testing::Test {
 protected:
  void SetUp() override { ResetFlags(); }
  void TearDown() override { ResetFlags(); }

 private:
  static void ResetFlags() {
    absl::SetFlag(&FLAGS_input_shape_sig_key, "");
    absl::SetFlag(&FLAGS_input_shape, {});
    absl::SetFlag(&FLAGS_input_shape_by_tensor, {});
    absl::SetFlag(&FLAGS_input_shape_by_sig, {});
  }
};

TEST_F(InputShapeFlagsTest, NoFlagsGiveNoOverrides) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto overrides,
                              GetInputShapeOverridesFromFlags());
  EXPECT_TRUE(overrides.empty());
  EXPECT_TRUE(overrides.signature_key.empty());
}

TEST_F(InputShapeFlagsTest, ParsesAllModes) {
  absl::SetFlag(&FLAGS_input_shape_sig_key, "serving_default");
  absl::SetFlag(&FLAGS_input_shape, {"1:200:200:3", "1:-1"});
  absl::SetFlag(&FLAGS_input_shape_by_tensor, {"arg@0@1:8"});
  absl::SetFlag(&FLAGS_input_shape_by_sig, {"image@1:224:224:3"});

  LITERT_ASSERT_OK_AND_ASSIGN(auto overrides,
                              GetInputShapeOverridesFromFlags());
  EXPECT_FALSE(overrides.empty());
  EXPECT_EQ(overrides.signature_key, "serving_default");
  EXPECT_THAT(overrides.positional,
              ElementsAre(ElementsAre(1, 200, 200, 3), ElementsAre(1, -1)));
  EXPECT_THAT(overrides.by_tensor,
              ElementsAre(Pair("arg@0", ElementsAre(1, 8))));
  EXPECT_THAT(overrides.by_signature,
              ElementsAre(Pair("image", ElementsAre(1, 224, 224, 3))));
}

TEST_F(InputShapeFlagsTest, MalformedPositionalSpecsFail) {
  for (const char* bad : {"", "1:abc:3", "1::3", "a@1:2"}) {
    absl::SetFlag(&FLAGS_input_shape, {bad});
    EXPECT_FALSE(GetInputShapeOverridesFromFlags().HasValue())
        << "spec: " << bad;
  }
}

TEST_F(InputShapeFlagsTest, MalformedNamedSpecsFail) {
  for (const char* bad : {"missing_at_sign", "@1:2:3", "arg0@", "arg0@1:x"}) {
    absl::SetFlag(&FLAGS_input_shape_by_tensor, {bad});
    absl::SetFlag(&FLAGS_input_shape_by_sig, {});
    EXPECT_FALSE(GetInputShapeOverridesFromFlags().HasValue())
        << "input_shape_by_tensor spec: " << bad;

    absl::SetFlag(&FLAGS_input_shape_by_tensor, {});
    absl::SetFlag(&FLAGS_input_shape_by_sig, {bad});
    EXPECT_FALSE(GetInputShapeOverridesFromFlags().HasValue())
        << "input_shape_by_sig spec: " << bad;
  }
}

TEST_F(InputShapeFlagsTest, PositionalInputShapesUpdateCompilerOptions) {
  absl::SetFlag(&FLAGS_input_shape_sig_key, "serving_default");
  absl::SetFlag(&FLAGS_input_shape, {"1:224:224:3", "1:-1"});

  LITERT_ASSERT_OK_AND_ASSIGN(auto options, CompilerOptions::Create());
  LITERT_ASSERT_OK(UpdateCompilerOptionsInputShapesFromFlags(options));

  EXPECT_THAT(
      ToToml(options),
      HasSubstr("positional_input_shapes = "
                "[\"serving_default@1:224:224:3\", \"serving_default@1:-1\"]"));
}

TEST_F(InputShapeFlagsTest, NamedInputShapesUpdateCompilerOptions) {
  absl::SetFlag(&FLAGS_input_shape_by_tensor, {"arg0@1:224:224:3"});
  absl::SetFlag(&FLAGS_input_shape_by_sig, {"image@1:224:224:3"});

  LITERT_ASSERT_OK_AND_ASSIGN(auto options, CompilerOptions::Create());
  LITERT_ASSERT_OK(UpdateCompilerOptionsInputShapesFromFlags(options));

  const std::string toml_str = ToToml(options);
  EXPECT_THAT(toml_str,
              HasSubstr("tensor_input_shapes = [\"@arg0@1:224:224:3\"]"));
  EXPECT_THAT(toml_str,
              HasSubstr("signature_input_shapes = [\"@image@1:224:224:3\"]"));
}

TEST_F(InputShapeFlagsTest, NoOverridesLeaveCompilerOptionsUntouched) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, CompilerOptions::Create());
  LITERT_ASSERT_OK(AddInputShapeOverrides(InputShapeOverrides{}, options));
  EXPECT_THAT(ToToml(options), ::testing::Not(HasSubstr("input_shapes")));
}

}  // namespace
}  // namespace litert
