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

#include "litert/runtime/shape_specialization_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/runtime/magic_number_utils.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"

namespace litert::internal {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::litert::IsError;

using Entry = LiteRtCompilerOptionsShapeSpecializationEntry;

// Magic numbers of model_magic_test.tflite: the context length (all
// signatures) and the prefill length ("prefill" signatures).
constexpr int64_t kContextMagicNumber = 8209;
constexpr int64_t kPrefillMagicNumber = 4099;
constexpr int64_t kContextLength = 8192;
constexpr int64_t kPrefillLength = 4096;

// Magic number of magic_number_composite.tflite, used by the shape of input
// "x" (1 x 131 x 8) and inside the decomposition of a composite op.
constexpr int64_t kCompositeMagicNumber = 131;
// Its composite op "odml.cache_update" has the attribute `cache_size` 2 * 4099.
constexpr int64_t kCompositeAttributeMagicNumber = 4099;

// LiteRtMagicNumberConfigs with room for `configs`.
class MagicNumberConfigs {
 public:
  explicit MagicNumberConfigs(std::vector<LiteRtMagicNumberConfig> configs)
      : storage_(static_cast<LiteRtMagicNumberConfigs*>(calloc(
                     1, sizeof(LiteRtMagicNumberConfigs) +
                            sizeof(LiteRtMagicNumberConfig) * configs.size())),
                 &free) {
    storage_->num_configs = configs.size();
    for (size_t i = 0; i < configs.size(); ++i) {
      storage_->configs[i] = configs[i];
    }
  }

  const LiteRtMagicNumberConfigs* get() const { return storage_.get(); }

 private:
  std::unique_ptr<LiteRtMagicNumberConfigs, void (*)(void*)> storage_;
};

std::unique_ptr<LiteRtModelT> LoadTestModel(absl::string_view name) {
  auto model = LoadModelFromFile(testing::GetTestFilePath(name));
  if (!model) {
    ADD_FAILURE() << "Failed to load " << name;
    return nullptr;
  }
  return std::move(*model);
}

const LiteRtSignatureT& FindSignature(const LiteRtModelT& model,
                                      absl::string_view key) {
  for (const auto* signature : model.Signatures()) {
    if (signature->Key() == key) {
      return *signature;
    }
  }
  ADD_FAILURE() << "No signature " << key;
  return *model.Signatures().front();
}

// Returns the dims of `tensor` with each multiple of `magic_number` rescaled
// to `target`.
std::vector<int32_t> DimsWith(const LiteRtTensorT& tensor, int64_t magic_number,
                              int64_t target) {
  const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
  std::vector<int32_t> dims(layout.dimensions, layout.dimensions + layout.rank);
  for (auto& dim : dims) {
    if (dim > 0 && dim % magic_number == 0) {
      dim = dim / magic_number * target;
    }
  }
  return dims;
}

class ShapeSpecializationUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_ = LoadTestModel("model_magic_test.tflite");
    ASSERT_NE(model_, nullptr);
  }

  // Entries that clone "prefill" as `new_key` for `prefill_length`: one entry
  // per signature input whose shape has the prefill magic number.
  std::vector<Entry> PrefillEntries(const std::string& new_key,
                                    int64_t prefill_length) const {
    const auto& prefill = FindSignature(*model_, "prefill");
    std::vector<Entry> entries;
    for (size_t i = 0; i < prefill.InputNames().size(); ++i) {
      const LiteRtTensorT& tensor = *prefill.GetInputTensor(i);
      // The context length keeps its configured target.
      std::vector<int32_t> dims =
          DimsWith(tensor, kContextMagicNumber, kContextLength);
      bool has_prefill_dim = false;
      for (auto& dim : dims) {
        if (dim % kPrefillMagicNumber == 0) {
          dim = dim / kPrefillMagicNumber * prefill_length;
          has_prefill_dim = true;
        }
      }
      if (has_prefill_dim) {
        entries.push_back({"prefill", new_key, prefill.InputNames()[i], dims});
      }
    }
    EXPECT_FALSE(entries.empty());
    return entries;
  }

  std::unique_ptr<LiteRtModelT> model_;
  MagicNumberConfigs configs_{{
      {kContextMagicNumber, kContextLength, nullptr},
      {kPrefillMagicNumber, kPrefillLength, "prefill"},
  }};
};

TEST_F(ShapeSpecializationUtilsTest, RetargetsMagicNumber) {
  const std::vector<Entry> entries = PrefillEntries("prefill_128", 128);
  auto result =
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 1);
  EXPECT_FALSE((*result)[0].fully_delegated_only);

  const auto& prefill = FindSignature(*model_, "prefill");
  const auto& spec = (*result)[0].subgraph;
  EXPECT_EQ(model_->Subgraphs()[spec.source_subgraph_index],
            &prefill.GetSubgraph());
  EXPECT_EQ(spec.signature_key, "prefill_128");
  EXPECT_EQ(spec.source_signature_key, "prefill");
  EXPECT_THAT(spec.input_dims, IsEmpty());

  // The overrides are those of the configured magic numbers, except for the
  // target of the prefill length.
  const MagicNumberReplacement replacements[] = {
      {kContextMagicNumber, kContextLength, /*applied_to_model=*/true},
      {kPrefillMagicNumber, 128}};
  auto expected = ComputeMagicNumberOverrides(
      *model_, prefill.GetSubgraph(), absl::MakeConstSpan(replacements));
  ASSERT_TRUE(expected);
  EXPECT_FALSE(expected->tensor_dims.empty());
  EXPECT_EQ(spec.tensor_dims, expected->tensor_dims);
  EXPECT_EQ(spec.constant_overrides, expected->constant_overrides);
}

TEST_F(ShapeSpecializationUtilsTest, KeepsOrderOfSpecializations) {
  std::vector<Entry> entries = PrefillEntries("prefill_128", 128);
  const std::vector<Entry> more = PrefillEntries("prefill_1280", 1280);
  entries.insert(entries.end(), more.begin(), more.end());
  auto result =
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 2);
  EXPECT_EQ((*result)[0].subgraph.signature_key, "prefill_128");
  EXPECT_EQ((*result)[1].subgraph.signature_key, "prefill_1280");
  EXPECT_NE((*result)[0].subgraph.tensor_dims,
            (*result)[1].subgraph.tensor_dims);
}

TEST_F(ShapeSpecializationUtilsTest, ConfiguredTargetsNeedNoOverrides) {
  // The new signature is patched like its source when the magic numbers of
  // the model are replaced.
  auto result = BuildSubgraphsWithSpecializedShapes(
      *model_, configs_.get(), PrefillEntries("prefill_copy", kPrefillLength));
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 1);
  EXPECT_THAT((*result)[0].subgraph.tensor_dims, IsEmpty());
  EXPECT_THAT((*result)[0].subgraph.constant_overrides, IsEmpty());
  EXPECT_THAT((*result)[0].subgraph.input_dims, IsEmpty());
  EXPECT_FALSE((*result)[0].fully_delegated_only);
}

TEST_F(ShapeSpecializationUtilsTest, RejectsUnregisteredMagicNumber) {
  // Without configs the prefill length is a plain static dimension.
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(
                  *model_, /*magic_number_configs=*/nullptr,
                  PrefillEntries("prefill_128", 128)),
              IsError(kLiteRtStatusErrorUnsupported));

  // The same when the config is registered for other signatures only.
  MagicNumberConfigs decode_only(
      {{kPrefillMagicNumber, kPrefillLength, "decode"}});
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, decode_only.get(),
                                          PrefillEntries("prefill_128", 128)),
      IsError(kLiteRtStatusErrorUnsupported));
}

TEST_F(ShapeSpecializationUtilsTest, RejectsMagicNumberAsItsOwnTarget) {
  // Asking for the shapes stored in the model would silently give those of
  // the configured targets instead.
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(
                  *model_, configs_.get(),
                  PrefillEntries("prefill_raw", kPrefillMagicNumber)),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(ShapeSpecializationUtilsTest, RejectsInvalidEntries) {
  const std::vector<Entry> valid = PrefillEntries("prefill_128", 128);

  std::vector<Entry> entries = valid;
  for (auto& entry : entries) entry.source_signature_key = "no_such_signature";
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  entries = valid;
  for (auto& entry : entries) entry.new_signature_key = "decode";
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  entries = valid;
  entries[0].input_name = "no_such_input";
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  entries = valid;
  entries[0].dims.push_back(1);
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  entries = valid;
  entries[0].dims[0] = -1;
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  // The same input twice.
  entries = valid;
  entries.push_back(valid[0]);
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  entries = valid;
  for (auto& entry : entries) entry.new_signature_key = "";
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));

  // Inputs of one new signature from two source signatures.
  entries = valid;
  entries.push_back(valid[0]);
  entries.back().source_signature_key = "decode";
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(ShapeSpecializationUtilsTest, RejectsInconsistentTargets) {
  // The same magic number cannot have two targets in one specialization.
  std::vector<Entry> entries = PrefillEntries("prefill_128", 128);
  const std::vector<Entry> other = PrefillEntries("prefill_128", 256);
  if (entries.size() < 2) {
    GTEST_SKIP() << "Needs two inputs with the prefill magic number";
  }
  entries.back() = other.back();
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model_, configs_.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(ShapeSpecializationUtilsCompositeTest,
     MagicNumberInDecompositionNeedsFullDelegation) {
  auto model = LoadTestModel("magic_number_composite.tflite");
  ASSERT_NE(model, nullptr);
  // The second magic number is used by an attribute of a composite op, which
  // all instances share. It keeps its configured target, so it is no obstacle.
  MagicNumberConfigs configs({{kCompositeMagicNumber, 128, nullptr},
                              {kCompositeAttributeMagicNumber, 4096, nullptr}});
  const std::vector<Entry> entries = {
      {"serving_default", "serving_64", "x", {1, 64, 8}}};
  auto result =
      BuildSubgraphsWithSpecializedShapes(*model, configs.get(), entries);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 1);
  EXPECT_TRUE((*result)[0].fully_delegated_only);
}

TEST(ShapeSpecializationUtilsCompositeTest, EmptySourceKeyIsFirstSignature) {
  auto model = LoadTestModel("magic_number_composite.tflite");
  ASSERT_NE(model, nullptr);
  MagicNumberConfigs configs({{kCompositeMagicNumber, 128, nullptr}});
  // Both entries name "serving_default".
  const std::vector<Entry> entries = {
      {"", "serving_64", "x", {1, 64, 8}},
      {"serving_default", "serving_64", "scale", {8}}};
  auto result =
      BuildSubgraphsWithSpecializedShapes(*model, configs.get(), entries);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 1);
  EXPECT_EQ((*result)[0].subgraph.source_signature_key, "serving_default");
  EXPECT_FALSE((*result)[0].subgraph.tensor_dims.empty());
}

// Input "x" of the composite model, 1 x 131 x 8, with its first dimension
// replaced by `dim`.
std::unique_ptr<LiteRtModelT> LoadCompositeModelWithFirstDim(int32_t dim) {
  auto model = LoadTestModel("magic_number_composite.tflite");
  if (model != nullptr) {
    LiteRtTensorT& x =
        *FindSignature(*model, "serving_default").GetInputTensor(0);
    x.Type().second.ranked_tensor_type.layout.dimensions[0] = dim;
  }
  return model;
}

TEST(ShapeSpecializationUtilsCompositeTest, DynamicAndMagicDimsInOneInput) {
  auto model = LoadCompositeModelWithFirstDim(-1);
  ASSERT_NE(model, nullptr);
  MagicNumberConfigs configs({{kCompositeMagicNumber, 128, nullptr}});
  const std::vector<Entry> entries = {
      {"serving_default", "serving_64", "x", {2, 64, 8}}};
  auto result =
      BuildSubgraphsWithSpecializedShapes(*model, configs.get(), entries);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 1);
  const auto& spec = (*result)[0].subgraph;
  EXPECT_THAT(spec.input_dims, ElementsAre(Pair(0, ElementsAre(2, 64, 8))));
  // The magic number got its new target in the rest of the subgraph.
  EXPECT_FALSE(spec.tensor_dims.empty());
  EXPECT_TRUE((*result)[0].fully_delegated_only);

  // The magic dimension is checked like that of a static input.
  const std::vector<Entry> raw = {
      {"serving_default", "serving_raw", "x", {2, kCompositeMagicNumber, 8}}};
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(*model, configs.get(), raw),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(ShapeSpecializationUtilsCompositeTest, RejectsDimThatIsNoMultiple) {
  // The first dimension is twice the magic number, so it stays even.
  auto model = LoadCompositeModelWithFirstDim(2 * kCompositeMagicNumber);
  ASSERT_NE(model, nullptr);
  MagicNumberConfigs configs({{kCompositeMagicNumber, 128, nullptr}});
  const std::vector<Entry> entries = {
      {"serving_default", "serving_odd", "x", {127, 128, 8}}};
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model, configs.get(), entries),
      IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST(ShapeSpecializationUtilsCompositeTest, IgnoresSmallMagicNumber) {
  auto model = LoadTestModel("magic_number_composite.tflite");
  ASSERT_NE(model, nullptr);
  // Magic numbers are greater than 10: 2 is not one, so the last dimension of
  // input "x", 8, is a plain dimension and not 4 times a magic number.
  MagicNumberConfigs configs({{2, 4, nullptr}});
  const std::vector<Entry> entries = {
      {"serving_default", "serving_wide", "x", {1, kCompositeMagicNumber, 16}}};
  EXPECT_THAT(
      BuildSubgraphsWithSpecializedShapes(*model, configs.get(), entries),
      IsError(kLiteRtStatusErrorUnsupported));
}

TEST(ShapeSpecializationUtilsDynamicTest, DynamicInputUsesInputDims) {
  auto model = LoadTestModel("simple_add_dynamic_shape_signature.tflite");
  ASSERT_NE(model, nullptr);
  // Both inputs are ? x 128 x 4.
  const std::vector<Entry> entries = {
      {"serving_default", "batch_2", "arg0", {2, 128, 4}},
      {"serving_default", "batch_2", "arg1", {2, 128, 4}}};
  auto result = BuildSubgraphsWithSpecializedShapes(
      *model, /*magic_number_configs=*/nullptr, entries);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->size(), 1);
  const auto& spec = (*result)[0].subgraph;
  EXPECT_THAT(spec.input_dims, ElementsAre(Pair(0, ElementsAre(2, 128, 4)),
                                           Pair(1, ElementsAre(2, 128, 4))));
  EXPECT_THAT(spec.tensor_dims, IsEmpty());
  EXPECT_FALSE((*result)[0].fully_delegated_only);
}

TEST(ShapeSpecializationUtilsDynamicTest, RejectsInvalidDynamicEntries) {
  auto model = LoadTestModel("simple_add_dynamic_shape_signature.tflite");
  ASSERT_NE(model, nullptr);
  // Every dynamic input needs a shape.
  const std::vector<Entry> one_input = {
      {"serving_default", "batch_2", "arg0", {2, 128, 4}}};
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(
                  *model, /*magic_number_configs=*/nullptr, one_input),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // A static dimension that is not a magic number cannot change.
  const std::vector<Entry> static_change = {
      {"serving_default", "batch_2", "arg0", {2, 64, 4}}};
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(
                  *model, /*magic_number_configs=*/nullptr, static_change),
              IsError(kLiteRtStatusErrorUnsupported));
}

TEST(ShapeSpecializationUtilsDynamicTest, RejectsModelWithoutSignatures) {
  auto model = LoadTestModel("simple_add_dynamic_shape.tflite");
  ASSERT_NE(model, nullptr);
  // The only signature is the placeholder of the model's main subgraph.
  const LiteRtSignatureT& placeholder = *model->Signatures().front();
  const std::vector<Entry> entries = {{std::string(placeholder.Key()),
                                       "batch_2",
                                       placeholder.InputNames()[0],
                                       {2, 128, 4}}};
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(
                  *model, /*magic_number_configs=*/nullptr, entries),
              IsError(kLiteRtStatusErrorInvalidArgument));

  // An empty source key does not name the placeholder either.
  const std::vector<Entry> first = {
      {"", "batch_2", placeholder.InputNames()[0], {2, 128, 4}}};
  EXPECT_THAT(BuildSubgraphsWithSpecializedShapes(
                  *model, /*magic_number_configs=*/nullptr, first),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

}  // namespace
}  // namespace litert::internal
