// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry.h"

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/op_api.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"

namespace litert::ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::IsNull;
using ::testing::NotNull;

class ScaleOp : public ::ml_drift::OpBase<ScaleOp> {
 public:
  MLD_OP_ATTRS(MLD_OP_ATTR(float, alpha, 1.0f);)

  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    return absl::OkStatus();
  }
};

class NoAttrsOp : public ::ml_drift::OpBase<NoAttrsOp> {
 public:
  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    return absl::OkStatus();
  }
};

TEST(MlDriftCustomOpRegistryTest, EmptyRegistryFindsNothing) {
  MlDriftCustomOpRegistry registry;
  EXPECT_THAT(registry.Find("my_scale"), IsNull());
  EXPECT_THAT(registry.Names(), IsEmpty());
}

TEST(MlDriftCustomOpRegistryTest, RegisteredOpIsFoundAndCreated) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<ScaleOp>("my_scale").ok());

  const MlDriftCustomOpRegistry::Entry* entry = registry.Find("my_scale");
  ASSERT_THAT(entry, NotNull());
  ASSERT_TRUE(entry->factory);
  EXPECT_THAT(entry->factory(), NotNull());
  EXPECT_THAT(registry.Find("other"), IsNull());
}

TEST(MlDriftCustomOpRegistryTest, OptionsDefaultToUnset) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<NoAttrsOp>("no_attrs").ok());

  const MlDriftCustomOpRegistry::Entry* entry = registry.Find("no_attrs");
  ASSERT_THAT(entry, NotNull());
  EXPECT_FALSE(entry->read_attrs);
}

TEST(MlDriftCustomOpRegistryTest, OptionsAreStored) {
  int reader_calls = 0;
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(
      registry
          .Register<ScaleOp>(
              "my_scale",
              {.read_attrs = [&reader_calls](absl::Span<const uint8_t> data)
                   -> absl::StatusOr<::ml_drift::OpAttrs> {
                ++reader_calls;
                return ::ml_drift::OpAttrs{{"alpha", 2.5f}};
              }})
          .ok());

  const MlDriftCustomOpRegistry::Entry* entry = registry.Find("my_scale");
  ASSERT_THAT(entry, NotNull());
  ASSERT_TRUE(entry->read_attrs);
  EXPECT_TRUE(entry->read_attrs({}).ok());
  EXPECT_EQ(reader_calls, 1);
}

TEST(MlDriftCustomOpRegistryTest, RejectsEmptyName) {
  MlDriftCustomOpRegistry registry;
  EXPECT_EQ(registry.Register<ScaleOp>("").code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(registry.Names(), IsEmpty());
}

TEST(MlDriftCustomOpRegistryTest, RejectsDuplicateNameAndKeepsFirst) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry
                  .Register<ScaleOp>(
                      "my_op", {.read_attrs = [](absl::Span<const uint8_t>)
                                    -> absl::StatusOr<::ml_drift::OpAttrs> {
                        return ::ml_drift::OpAttrs{};
                      }})
                  .ok());
  EXPECT_EQ(registry.Register<NoAttrsOp>("my_op").code(),
            absl::StatusCode::kAlreadyExists);

  const MlDriftCustomOpRegistry::Entry* entry = registry.Find("my_op");
  ASSERT_THAT(entry, NotNull());
  EXPECT_TRUE(entry->read_attrs);
  EXPECT_THAT(registry.Names(), ElementsAre("my_op"));
}

TEST(MlDriftCustomOpRegistryTest, NamesAreSorted) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<ScaleOp>("b_op").ok());
  ASSERT_TRUE(registry.Register<NoAttrsOp>("a_op").ok());
  ASSERT_TRUE(registry.Register<ScaleOp>("c_op").ok());
  EXPECT_THAT(registry.Names(), ElementsAre("a_op", "b_op", "c_op"));
}

TEST(MlDriftCustomOpRegistryTest, EntryPointerSurvivesLaterRegistrations) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<ScaleOp>("first").ok());
  const MlDriftCustomOpRegistry::Entry* first = registry.Find("first");
  for (int i = 0; i < 100; ++i) {
    ASSERT_TRUE(registry.Register<NoAttrsOp>("op_" + std::to_string(i)).ok());
  }
  EXPECT_EQ(registry.Find("first"), first);
}

TEST(MlDriftCustomOpRegistryTest, AddressRoundTripsThroughEnvironmentOption) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<ScaleOp>("my_scale").ok());

  const std::vector<litert::EnvironmentOptions::Option> env_options = {
      {litert::EnvironmentOptions::Tag::kMlDriftCustomOpRegistry, &registry},
  };
  auto env =
      litert::Environment::Create(litert::EnvironmentOptions(env_options));
  ASSERT_TRUE(env);
  auto options = env->GetOptions();
  ASSERT_TRUE(options);
  auto value = options->GetOption(
      litert::EnvironmentOptions::Tag::kMlDriftCustomOpRegistry);
  ASSERT_TRUE(value);

  const void* address = nullptr;
  if (std::holds_alternative<void*>(*value)) {
    address = std::get<void*>(*value);
  } else if (std::holds_alternative<const void*>(*value)) {
    address = std::get<const void*>(*value);
  }
  ASSERT_EQ(address, &registry);
  const auto* from_env = static_cast<const MlDriftCustomOpRegistry*>(address);
  EXPECT_THAT(from_env->Find("my_scale"), NotNull());
}

}  // namespace
}  // namespace litert::ml_drift
