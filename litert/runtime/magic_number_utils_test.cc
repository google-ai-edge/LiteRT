// Copyright 2025 Google LLC.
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

#include "litert/runtime/magic_number_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/environment.h"
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "tflite/converter/schema/schema_generated.h"

#ifdef _WIN32
#include <windows.h>
#endif

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::litert::IsError;
using ::testing::litert::IsOkAndHolds;

namespace litert::internal {
namespace {

// Built by full_model_magic_test.textproto with random weights.
constexpr absl::string_view kTestModelPath = "model_magic_test.tflite";

class MagicNumberUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto model = LoadModelFromFile(testing::GetTestFilePath(kTestModelPath),
                                   /*allow_motifications=*/true);
    ASSERT_TRUE(model);
    model_ = std::move(*model);
  }

  // Returns the subgraph of signature `key`, which must exist.
  const LiteRtSubgraphT& SignatureSubgraph(absl::string_view key) const {
    for (const auto* signature : model_->Signatures()) {
      if (signature->Key() == key) {
        return signature->GetSubgraph();
      }
    }
    ADD_FAILURE() << "No signature " << key;
    return model_->Subgraph(0);
  }

  LiteRtEnvironmentT env_;
  std::unique_ptr<LiteRtModelT> model_;
};

TEST_F(MagicNumberUtilsTest, ReplaceMagicNumbersIfAny_NoMagicNumberConfigs) {
  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_), IsOkAndHolds(0));
  EXPECT_FALSE(model_->FlatbufferModified());
}

TEST_F(MagicNumberUtilsTest, ReplaceMagicNumbersIfAny_NoMagicNumberFound) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(alloca(
          sizeof(LiteRtMagicNumberConfigs) + sizeof(LiteRtMagicNumberConfig)));
  magic_number_configs->num_configs = 1;
  magic_number_configs->configs[0].magic_number = 12347;
  magic_number_configs->configs[0].target_number = 12288;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_), IsOkAndHolds(0));
  // Configs that match nothing leave the model identified by its file.
  EXPECT_FALSE(model_->FlatbufferModified());
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_SuccessWithVerifications_LongContext) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 8192;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 4096;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 10;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_8192";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_8192";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_), IsOkAndHolds(3206));
  EXPECT_TRUE(model_->FlatbufferModified());
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_SuccessWithVerifications_MediumContext) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 1280;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 1024;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 5;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_1280";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_1280";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_), IsOkAndHolds(3206));
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_FailureWithVerifications_ShortContext) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 128;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 64;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 3;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_128";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_128";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorUnknown));
  // A failed verification can follow writes to the FlatBuffer.
  EXPECT_TRUE(model_->FlatbufferModified());
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_SuccessWithSupersetVerifications_ShortContext) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 128;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 64;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 3;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_128";
  verifications->verifications[0].is_superset = true;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_128";
  verifications->verifications[1].is_superset = true;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_), IsOkAndHolds(3206));
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_SuccessWithoutVerifications) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 1280;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 1024;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 5;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_), IsOkAndHolds(3206));
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_FailureWithWrongTestSignatures) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 1280;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 1024;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 5;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_1280";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "wrong_test_decode";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorUnknown));
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_FailedWithWrongContextLength) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 1240;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 1024;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 5;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_1280";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_1280";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorUnknown));
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_FailedWithWrongPrefillLength) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 1280;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 512;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 5;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_1280";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_1280";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorUnknown));
}

TEST_F(MagicNumberUtilsTest,
       ReplaceMagicNumbersIfAny_FailureWithWrongDecodeBatchSize) {
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = 8209;
  magic_number_configs->configs[0].target_number = 1280;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = 4099;
  magic_number_configs->configs[1].target_number = 1024;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = 11;
  magic_number_configs->configs[2].target_number = 7;
  magic_number_configs->configs[2].signature_prefix = "decode";

  LiteRtMagicNumberVerifications* verifications =
      reinterpret_cast<LiteRtMagicNumberVerifications*>(
          alloca(sizeof(LiteRtMagicNumberVerifications) +
                 sizeof(LiteRtMagicNumberVerification) * 2));
  verifications->num_verifications = 2;
  verifications->verifications[0].signature = "prefill";
  verifications->verifications[0].test_signature = "test_prefill_1280";
  verifications->verifications[0].is_superset = false;
  verifications->verifications[1].signature = "decode";
  verifications->verifications[1].test_signature = "test_decode_1280";
  verifications->verifications[1].is_superset = false;

  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}},
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberVerifications,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = verifications}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));

  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorUnknown));
}

// The magic numbers (primes) of model_magic_test.tflite.
constexpr int64_t kContextMagicNumber = 8209;    // All signatures.
constexpr int64_t kPrefillMagicNumber = 4099;    // "prefill" only.
constexpr int64_t kDecodeBatchMagicNumber = 11;  // "decode" only.

// A LiteRtMagicNumberConfigs that owns its storage.
class MagicNumberConfigs {
 public:
  explicit MagicNumberConfigs(
      const std::vector<LiteRtMagicNumberConfig>& configs)
      : storage_(static_cast<LiteRtMagicNumberConfigs*>(calloc(
                     1, sizeof(LiteRtMagicNumberConfigs) +
                            sizeof(LiteRtMagicNumberConfig) * configs.size())),
                 &free) {
    storage_->num_configs = configs.size();
    for (size_t i = 0; i < configs.size(); ++i) {
      storage_->configs[i] = configs[i];
    }
  }

  const LiteRtMagicNumberConfigs& get() const { return *storage_; }

  // Makes `env` replace the magic numbers as configured.
  void AddTo(LiteRtEnvironmentT& env) const {
    const LiteRtEnvOption options[] = {
        {.tag = kLiteRtEnvOptionTagMagicNumberConfigs,
         .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                            .ptr_value = storage_.get()}}};
    LITERT_EXPECT_OK(env.AddOptions(absl::MakeConstSpan(options)));
  }

 private:
  std::unique_ptr<LiteRtMagicNumberConfigs, void (*)(void*)> storage_;
};

// The shape and, for constants, the contents of every tensor of a subgraph,
// keyed by tensor index.
struct SubgraphSnapshot {
  std::map<int, std::vector<int>> dims;
  std::map<int, std::vector<uint8_t>> constants;
};

// Records the current shapes and constant contents of `subgraph`, to compare
// its state before and after magic numbers are replaced.
SubgraphSnapshot TakeSnapshot(const LiteRtSubgraphT& subgraph) {
  SubgraphSnapshot snapshot;
  for (const auto* tensor : subgraph.Tensors()) {
    const int index = tensor->TensorIndex();
    if (tensor->Type().first == kLiteRtRankedTensorType) {
      const auto& layout = tensor->Type().second.ranked_tensor_type.layout;
      snapshot.dims[index].assign(layout.dimensions,
                                  layout.dimensions + layout.rank);
    }
    const auto weights = tensor->Weights().Buffer();
    if (weights.Size() > 0) {
      snapshot.constants[index].assign(weights.Data(),
                                       weights.Data() + weights.Size());
    }
  }
  return snapshot;
}

// Returns `snapshot` with `overrides` applied. Every override must be of a
// tensor of the snapshot, the only one for it, and a change.
SubgraphSnapshot ApplyOverrides(SubgraphSnapshot snapshot,
                                const MagicNumberOverrides& overrides) {
  const SubgraphSnapshot original = snapshot;
  std::set<int> seen;
  for (const auto& [index, dims] : overrides.tensor_dims) {
    auto it = original.dims.find(index);
    if (it == original.dims.end() || it->second == dims ||
        !seen.insert(index).second) {
      ADD_FAILURE() << "unexpected dims override of tensor " << index;
    }
    snapshot.dims[index] = dims;
  }
  seen.clear();
  for (const auto& [index, bytes] : overrides.constant_overrides) {
    auto it = original.constants.find(index);
    if (it == original.constants.end() || it->second == bytes ||
        !seen.insert(index).second) {
      ADD_FAILURE() << "unexpected constant override of tensor " << index;
    }
    snapshot.constants[index] = bytes;
  }
  return snapshot;
}

// Counts the tensors of `actual` that differ from `expected`. Comparing the
// maps directly would print megabytes of weights on a mismatch.
int CountMismatches(const SubgraphSnapshot& expected,
                    const SubgraphSnapshot& actual) {
  int mismatches = expected.dims.size() != actual.dims.size();
  for (const auto& [index, dims] : expected.dims) {
    auto it = actual.dims.find(index);
    if (it == actual.dims.end() || it->second != dims) {
      ADD_FAILURE() << "dims of tensor " << index << " differ";
      if (++mismatches > 5) return mismatches;
    }
  }
  mismatches += expected.constants.size() != actual.constants.size();
  for (const auto& [index, bytes] : expected.constants) {
    auto it = actual.constants.find(index);
    if (it == actual.constants.end() || it->second != bytes) {
      ADD_FAILURE() << "contents of constant tensor " << index << " differ";
      if (++mismatches > 5) return mismatches;
    }
  }
  return mismatches;
}

TEST_F(MagicNumberUtilsTest,
       ComputeMagicNumberOverrides_MatchesReplacingInPlace) {
  const LiteRtSubgraphT& prefill = SignatureSubgraph("prefill");
  const LiteRtSubgraphT& decode = SignatureSubgraph("decode");
  const SubgraphSnapshot prefill_before = TakeSnapshot(prefill);
  const SubgraphSnapshot decode_before = TakeSnapshot(decode);

  const MagicNumberReplacement prefill_replacements[] = {
      {kContextMagicNumber, 8192}, {kPrefillMagicNumber, 4096}};
  const MagicNumberReplacement decode_replacements[] = {
      {kContextMagicNumber, 8192}, {kDecodeBatchMagicNumber, 10}};
  auto prefill_overrides = ComputeMagicNumberOverrides(
      *model_, prefill, absl::MakeConstSpan(prefill_replacements));
  ASSERT_TRUE(prefill_overrides);
  auto decode_overrides = ComputeMagicNumberOverrides(
      *model_, decode, absl::MakeConstSpan(decode_replacements));
  ASSERT_TRUE(decode_overrides);
  EXPECT_FALSE(prefill_overrides->tensor_dims.empty());
  EXPECT_FALSE(prefill_overrides->constant_overrides.empty());
  EXPECT_FALSE(decode_overrides->tensor_dims.empty());
  EXPECT_FALSE(decode_overrides->constant_overrides.empty());
  EXPECT_FALSE(prefill_overrides->composite_decompositions_have_magic_numbers);
  EXPECT_FALSE(decode_overrides->composite_decompositions_have_magic_numbers);

  // Computing the overrides leaves the model alone.
  EXPECT_EQ(CountMismatches(prefill_before, TakeSnapshot(prefill)), 0);
  EXPECT_EQ(CountMismatches(decode_before, TakeSnapshot(decode)), 0);

  // Replacing the same magic numbers in place gives the overridden subgraphs.
  LiteRtMagicNumberConfigs* magic_number_configs =
      reinterpret_cast<LiteRtMagicNumberConfigs*>(
          alloca(sizeof(LiteRtMagicNumberConfigs) +
                 sizeof(LiteRtMagicNumberConfig) * 3));
  magic_number_configs->num_configs = 3;
  magic_number_configs->configs[0].magic_number = kContextMagicNumber;
  magic_number_configs->configs[0].target_number = 8192;
  magic_number_configs->configs[0].signature_prefix = nullptr;
  magic_number_configs->configs[1].magic_number = kPrefillMagicNumber;
  magic_number_configs->configs[1].target_number = 4096;
  magic_number_configs->configs[1].signature_prefix = "prefill";
  magic_number_configs->configs[2].magic_number = kDecodeBatchMagicNumber;
  magic_number_configs->configs[2].target_number = 10;
  magic_number_configs->configs[2].signature_prefix = "decode";
  LiteRtEnvOption magic_number_options[] = {
      {.tag = LiteRtEnvOptionTag::kLiteRtEnvOptionTagMagicNumberConfigs,
       .value = LiteRtAny{.type = kLiteRtAnyTypeVoidPtr,
                          .ptr_value = magic_number_configs}}};
  LITERT_EXPECT_OK(env_.AddOptions(absl::MakeConstSpan(magic_number_options)));
  ASSERT_TRUE(ReplaceMagicNumbersIfAny(env_, *model_));

  EXPECT_EQ(CountMismatches(ApplyOverrides(prefill_before, *prefill_overrides),
                            TakeSnapshot(prefill)),
            0);
  EXPECT_EQ(CountMismatches(ApplyOverrides(decode_before, *decode_overrides),
                            TakeSnapshot(decode)),
            0);
}

TEST_F(MagicNumberUtilsTest, ComputeMagicNumberOverrides_SeveralTargets) {
  const LiteRtSubgraphT& prefill = SignatureSubgraph("prefill");
  const MagicNumberReplacement to_128[] = {{kPrefillMagicNumber, 128}};
  const MagicNumberReplacement to_512[] = {{kPrefillMagicNumber, 512}};
  auto overrides_128 = ComputeMagicNumberOverrides(*model_, prefill,
                                                   absl::MakeConstSpan(to_128));
  auto overrides_512 = ComputeMagicNumberOverrides(*model_, prefill,
                                                   absl::MakeConstSpan(to_512));
  ASSERT_TRUE(overrides_128);
  ASSERT_TRUE(overrides_512);
  // The same tensors change, to different shapes.
  ASSERT_EQ(overrides_128->tensor_dims.size(),
            overrides_512->tensor_dims.size());
  ASSERT_FALSE(overrides_128->tensor_dims.empty());
  for (size_t i = 0; i < overrides_128->tensor_dims.size(); ++i) {
    EXPECT_EQ(overrides_128->tensor_dims[i].first,
              overrides_512->tensor_dims[i].first);
    EXPECT_NE(overrides_128->tensor_dims[i].second,
              overrides_512->tensor_dims[i].second);
  }
}

TEST_F(MagicNumberUtilsTest, ComputeMagicNumberOverrides_NoMagicNumber) {
  const LiteRtSubgraphT& prefill = SignatureSubgraph("prefill");
  const MagicNumberReplacement replacements[] = {{kDecodeBatchMagicNumber, 10}};
  auto overrides = ComputeMagicNumberOverrides(
      *model_, prefill, absl::MakeConstSpan(replacements));
  ASSERT_TRUE(overrides);
  EXPECT_TRUE(overrides->tensor_dims.empty());
  EXPECT_TRUE(overrides->constant_overrides.empty());
}

TEST_F(MagicNumberUtilsTest, ComputeMagicNumberOverrides_InvalidReplacement) {
  const LiteRtSubgraphT& prefill = SignatureSubgraph("prefill");
  for (const MagicNumberReplacement replacement :
       {MagicNumberReplacement{0, 128}, MagicNumberReplacement{1, 128},
        // Magic numbers are greater than 10.
        MagicNumberReplacement{7, 128}, MagicNumberReplacement{10, 128},
        MagicNumberReplacement{-kPrefillMagicNumber, 128},
        MagicNumberReplacement{kPrefillMagicNumber, 0},
        MagicNumberReplacement{kPrefillMagicNumber, -1}}) {
    EXPECT_THAT(ComputeMagicNumberOverrides(
                    *model_, prefill, absl::MakeConstSpan(&replacement, 1)),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
}

TEST_F(MagicNumberUtilsTest, ComputeMagicNumberOverrides_TargetOverflows) {
  const LiteRtSubgraphT& prefill = SignatureSubgraph("prefill");
  // The replaced value does not fit a tensor dimension.
  for (const int64_t target : {int64_t{std::numeric_limits<int32_t>::max()} + 1,
                               std::numeric_limits<int64_t>::max()}) {
    const MagicNumberReplacement replacement = {kPrefillMagicNumber, target};
    EXPECT_THAT(ComputeMagicNumberOverrides(
                    *model_, prefill, absl::MakeConstSpan(&replacement, 1)),
                IsError(kLiteRtStatusErrorInvalidArgument));
  }
}

// The target of the first replacement is a multiple of the second magic
// number, which must not apply to it: not in the same value, and not when a
// shape parameter is used by several ops.
TEST_F(MagicNumberUtilsTest, TargetIsNotReplacedAgain) {
  const LiteRtSubgraphT& prefill = SignatureSubgraph("prefill");
  const SubgraphSnapshot before = TakeSnapshot(prefill);
  constexpr int64_t kPrefillTarget = 2 * kContextMagicNumber;
  constexpr int64_t kContextTarget = 8192;
  const MagicNumberReplacement replacements[] = {
      {kPrefillMagicNumber, kPrefillTarget},
      {kContextMagicNumber, kContextTarget}};
  auto overrides = ComputeMagicNumberOverrides(
      *model_, prefill, absl::MakeConstSpan(replacements));
  ASSERT_TRUE(overrides);

  int num_prefill = 0;
  int num_context = 0;
  auto replaced = [&](int64_t value) {
    if (value % kPrefillMagicNumber == 0 && value != 0) {
      ++num_prefill;
      return value / kPrefillMagicNumber * kPrefillTarget;
    }
    if (value % kContextMagicNumber == 0 && value != 0) {
      ++num_context;
      return value / kContextMagicNumber * kContextTarget;
    }
    return value;
  };

  for (const auto& [tensor_index, dims] : overrides->tensor_dims) {
    const std::vector<int>& old_dims = before.dims.at(tensor_index);
    ASSERT_EQ(dims.size(), old_dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
      EXPECT_EQ(dims[i], replaced(old_dims[i])) << "tensor " << tensor_index;
    }
  }
  EXPECT_GT(num_prefill, 0);
  EXPECT_GT(num_context, 0);

  // Shape parameters keep their size; a constant whose own shape changed is
  // cut instead.
  num_prefill = 0;
  num_context = 0;
  for (const auto& [tensor_index, bytes] : overrides->constant_overrides) {
    const std::vector<uint8_t>& old_bytes = before.constants.at(tensor_index);
    const auto& type =
        prefill.Tensor(tensor_index).Type().second.ranked_tensor_type;
    if (type.element_type != kLiteRtElementTypeInt32 ||
        bytes.size() != old_bytes.size()) {
      continue;
    }
    for (size_t i = 0; i + sizeof(int32_t) <= bytes.size();
         i += sizeof(int32_t)) {
      int32_t old_value = 0;
      int32_t new_value = 0;
      memcpy(&old_value, old_bytes.data() + i, sizeof(int32_t));
      memcpy(&new_value, bytes.data() + i, sizeof(int32_t));
      EXPECT_EQ(new_value, replaced(old_value)) << "tensor " << tensor_index;
    }
  }
  EXPECT_GT(num_prefill, 0);
  EXPECT_GT(num_context, 0);

  // Replacing in place does the same.
  MagicNumberConfigs configs({
      {kPrefillMagicNumber, kPrefillTarget, "prefill"},
      {kContextMagicNumber, kContextTarget, nullptr},
  });
  configs.AddTo(env_);
  ASSERT_TRUE(ReplaceMagicNumbersIfAny(env_, *model_));
  EXPECT_EQ(CountMismatches(ApplyOverrides(before, *overrides),
                            TakeSnapshot(prefill)),
            0);
}

TEST_F(MagicNumberUtilsTest, ReplaceMagicNumbersIfAny_InvalidConfigs) {
  // A magic number must be greater than 10.
  MagicNumberConfigs small_magic_number({{7, 128, nullptr}});
  small_magic_number.AddTo(env_);
  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(MagicNumberUtilsTest, ReplaceMagicNumbersIfAny_TargetOverflows) {
  MagicNumberConfigs overflow(
      {{kPrefillMagicNumber, std::numeric_limits<int64_t>::max(), "prefill"}});
  overflow.AddTo(env_);
  EXPECT_THAT(ReplaceMagicNumbersIfAny(env_, *model_),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

#ifdef _WIN32
// A runtime can map the model file read-only on Windows, so that the size of
// the file is not charged when it is mapped. The pass makes the pages that it
// writes to copy-on-write. A write to any other page faults here.
TEST(MagicNumberUtilsFileViewTest, ReplacesMagicNumbersInAReadOnlyFileView) {
  const std::string path = testing::GetTestFilePath(kTestModelPath);
  HANDLE file =
      CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(file, INVALID_HANDLE_VALUE);
  LARGE_INTEGER file_size{};
  ASSERT_TRUE(GetFileSizeEx(file, &file_size));
  const size_t size = static_cast<size_t>(file_size.QuadPart);
  HANDLE section =
      CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  ASSERT_NE(section, nullptr);
  const uint8_t* view = static_cast<const uint8_t*>(
      MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0));
  ASSERT_NE(view, nullptr);
  const std::vector<uint8_t> in_file(view, view + size);

  {
    auto model = LoadModelFromBuffer(BufferRef<uint8_t>(view, size));
    ASSERT_TRUE(model);
    LiteRtEnvironmentT env;
    MagicNumberConfigs configs({
        {kContextMagicNumber, 8192, nullptr},
        {kPrefillMagicNumber, 4096, "prefill"},
        {kDecodeBatchMagicNumber, 10, "decode"},
    });
    configs.AddTo(env);
    EXPECT_THAT(ReplaceMagicNumbersIfAny(env, **model), IsOkAndHolds(3206));
  }

  // The pages that the pass asked for are private copies, and they hold every
  // replaced value. Every other page is still the file's, and still
  // read-only.
  constexpr size_t kPage = 4096;
  size_t private_pages = 0;
  size_t changed_pages = 0;
  for (size_t at = 0; at < size; at += kPage) {
    MEMORY_BASIC_INFORMATION region{};
    ASSERT_EQ(VirtualQuery(view + at, &region, sizeof(region)), sizeof(region));
    const size_t length = size - at < kPage ? size - at : kPage;
    const bool changed = memcmp(view + at, in_file.data() + at, length) != 0;
    if (region.Protect == PAGE_READWRITE) {
      ++private_pages;
    } else {
      EXPECT_EQ(region.Protect, PAGE_READONLY) << "page at " << at;
      EXPECT_FALSE(changed) << "page at " << at;
    }
    if (changed) ++changed_pages;
  }
  EXPECT_GT(changed_pages, 0);
  EXPECT_LT(private_pages * 10, size / kPage)
      << "more than the pages that the pass asked for are private copies";

  std::vector<uint8_t> on_disk(size);
  DWORD read = 0;
  ASSERT_TRUE(
      ReadFile(file, on_disk.data(), static_cast<DWORD>(size), &read, nullptr));
  ASSERT_EQ(read, size);
  EXPECT_TRUE(on_disk == in_file) << "the model file was written to";

  UnmapViewOfFile(view);
  CloseHandle(section);
  CloseHandle(file);
}
#endif  // _WIN32

TEST(GetMagicNumberReplacementsTest, MatchesPrefix) {
  MagicNumberConfigs configs({
      {kContextMagicNumber, 8192, nullptr},
      {kPrefillMagicNumber, 4096, "prefill"},
      {kDecodeBatchMagicNumber, 10, "decode"},
  });

  const auto prefill = GetMagicNumberReplacements(configs.get(), "prefill_128");
  ASSERT_EQ(prefill.size(), 2);
  EXPECT_EQ(prefill[0].magic_number, kContextMagicNumber);
  EXPECT_EQ(prefill[0].target_number, 8192);
  EXPECT_TRUE(prefill[0].applied_to_model);
  EXPECT_EQ(prefill[1].magic_number, kPrefillMagicNumber);
  EXPECT_EQ(prefill[1].target_number, 4096);
  EXPECT_TRUE(prefill[1].applied_to_model);

  const auto decode = GetMagicNumberReplacements(configs.get(), "decode");
  ASSERT_EQ(decode.size(), 2);
  EXPECT_EQ(decode[1].magic_number, kDecodeBatchMagicNumber);

  EXPECT_EQ(GetMagicNumberReplacements(configs.get(), "other").size(), 1);
}

// The tests below build small models in memory for values that the test models
// do not have.
constexpr int64_t kMagic = 131;
constexpr int64_t kOtherMagic = 257;

LiteRtTensorT& AddTensor(LiteRtSubgraphT& subgraph,
                         LiteRtElementType element_type,
                         const std::vector<int32_t>& dims) {
  auto& tensor = subgraph.EmplaceTensor();
  tensor.SetTensorIndex(subgraph.Tensors().size() - 1);
  tensor.SetType(MakeRankedTensorType(element_type, dims));
  return tensor;
}

// Adds a constant vector of `values`.
template <typename T>
LiteRtTensorT& AddConstant(LiteRtSubgraphT& subgraph,
                           LiteRtElementType element_type,
                           const std::vector<T>& values) {
  auto& tensor =
      AddTensor(subgraph, element_type, {static_cast<int32_t>(values.size())});
  SetWeightsFromOwnedBuffer(
      tensor.Weights(),
      OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(values.data()),
                               values.size() * sizeof(T)));
  return tensor;
}

// Adds a RESHAPE of a new tensor to the shape given by `shape`.
void AddReshape(LiteRtSubgraphT& subgraph, LiteRtTensorT& shape) {
  auto& input = AddTensor(subgraph, kLiteRtElementTypeFloat32, {2, 2});
  auto& output = AddTensor(subgraph, kLiteRtElementTypeFloat32, {4});
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflReshape);
  AttachInput(&input, op);
  AttachInput(&shape, op);
  AttachOutput(&output, op);
}

// Adds a composite op `name` whose decomposition is subgraph
// `decomposition_index`.
void AddComposite(LiteRtSubgraphT& subgraph, const std::string& name,
                  int decomposition_index) {
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeShloComposite);
  tflite::StableHLOCompositeOptionsT opts;
  opts.name = name;
  opts.decomposition_subgraph_index = decomposition_index;
  TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  options.Set(std::move(opts));
  SetTflOptions2(op, std::move(options));
}

template <typename T>
std::vector<T> ValuesOf(const std::vector<uint8_t>& bytes) {
  std::vector<T> values(bytes.size() / sizeof(T));
  memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
  return values;
}

TEST(ComputeMagicNumberOverridesInMemoryTest, SharedShapeParameter) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& shape = AddConstant<int32_t>(
      subgraph, kLiteRtElementTypeInt32,
      {1, static_cast<int32_t>(kMagic), static_cast<int32_t>(kOtherMagic)});
  // Used by two ops.
  AddReshape(subgraph, shape);
  AddReshape(subgraph, shape);

  // The target of the first replacement is a multiple of the second magic
  // number.
  const MagicNumberReplacement replacements[] = {{kMagic, 2 * kOtherMagic},
                                                 {kOtherMagic, 256}};
  auto overrides = ComputeMagicNumberOverrides(
      model, subgraph, absl::MakeConstSpan(replacements));
  ASSERT_TRUE(overrides);
  EXPECT_THAT(overrides->tensor_dims, IsEmpty());
  ASSERT_EQ(overrides->constant_overrides.size(), 1);
  EXPECT_EQ(overrides->constant_overrides[0].first, shape.TensorIndex());
  EXPECT_THAT(ValuesOf<int32_t>(overrides->constant_overrides[0].second),
              ElementsAre(1, 2 * kOtherMagic, 256));
}

TEST(ComputeMagicNumberOverridesInMemoryTest, NegativeMultiples) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& shape = AddConstant<int64_t>(subgraph, kLiteRtElementTypeInt64,
                                     {-1, -kMagic, -3 * kMagic});
  AddReshape(subgraph, shape);

  const MagicNumberReplacement replacement = {kMagic, 128};
  auto overrides = ComputeMagicNumberOverrides(
      model, subgraph, absl::MakeConstSpan(&replacement, 1));
  ASSERT_TRUE(overrides);
  ASSERT_EQ(overrides->constant_overrides.size(), 1);
  EXPECT_THAT(ValuesOf<int64_t>(overrides->constant_overrides[0].second),
              ElementsAre(-1, -128, -3 * 128));
}

TEST(ComputeMagicNumberOverridesInMemoryTest, Int64ParameterOverflows) {
  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  // The multiplication itself overflows, for positive and negative factors.
  for (const int64_t value : {2 * kMagic, -2 * kMagic}) {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& shape =
        AddConstant<int64_t>(subgraph, kLiteRtElementTypeInt64, {value});
    AddReshape(subgraph, shape);
    for (const int64_t target : {kInt64Max, kInt64Max / 2 + 1}) {
      const MagicNumberReplacement replacement = {kMagic, target};
      EXPECT_THAT(ComputeMagicNumberOverrides(
                      model, subgraph, absl::MakeConstSpan(&replacement, 1)),
                  IsError(kLiteRtStatusErrorInvalidArgument))
          << value << " with target " << target;
    }
    // The largest target that fits.
    const MagicNumberReplacement fits = {kMagic, kInt64Max / 2};
    EXPECT_TRUE(ComputeMagicNumberOverrides(model, subgraph,
                                            absl::MakeConstSpan(&fits, 1)));
  }
}

TEST(ComputeMagicNumberOverridesInMemoryTest, Int32ParameterOverflows) {
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  for (const int32_t value :
       {static_cast<int32_t>(2 * kMagic), static_cast<int32_t>(-2 * kMagic)}) {
    LiteRtModelT model;
    auto& subgraph = model.EmplaceSubgraph();
    auto& shape =
        AddConstant<int32_t>(subgraph, kLiteRtElementTypeInt32, {value});
    AddReshape(subgraph, shape);
    // Twice the target is just above the largest, or below the smallest,
    // int32.
    const MagicNumberReplacement replacement = {kMagic, kInt32Max / 2 + 2};
    EXPECT_THAT(ComputeMagicNumberOverrides(
                    model, subgraph, absl::MakeConstSpan(&replacement, 1)),
                IsError(kLiteRtStatusErrorInvalidArgument))
        << value;
  }
}

TEST(ComputeMagicNumberOverridesInMemoryTest, DynamicDimension) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  // No dims can be set on a tensor that still has a dynamic dimension.
  AddTensor(subgraph, kLiteRtElementTypeFloat32,
            {-1, static_cast<int32_t>(kMagic)});
  auto& fixed = AddTensor(subgraph, kLiteRtElementTypeFloat32,
                          {1, static_cast<int32_t>(kMagic)});

  const MagicNumberReplacement replacement = {kMagic, 128};
  auto overrides = ComputeMagicNumberOverrides(
      model, subgraph, absl::MakeConstSpan(&replacement, 1));
  ASSERT_TRUE(overrides);
  ASSERT_EQ(overrides->tensor_dims.size(), 1);
  EXPECT_EQ(overrides->tensor_dims[0].first, fixed.TensorIndex());
  EXPECT_THAT(overrides->tensor_dims[0].second, ElementsAre(1, 128));
}

TEST(ComputeMagicNumberOverridesInMemoryTest, UnloadedExternalConstant) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  // A constant in an external buffer has no bytes until the buffer is loaded.
  auto& constant = AddTensor(subgraph, kLiteRtElementTypeFloat32,
                             {static_cast<int32_t>(kMagic)});
  BufferContext context;
  context.external = ExternalBufferRef{};
  SetWeightsFromOwnedBuffer(constant.Weights(), OwningBufferRef<uint8_t>(),
                            context);

  // Its new contents cannot be given.
  const MagicNumberReplacement replacement = {kMagic, 128};
  EXPECT_THAT(ComputeMagicNumberOverrides(model, subgraph,
                                          absl::MakeConstSpan(&replacement, 1)),
              IsError(kLiteRtStatusErrorUnsupported));
  // Nothing is asked of it if its shape has no magic number.
  const MagicNumberReplacement other = {kOtherMagic, 128};
  EXPECT_TRUE(ComputeMagicNumberOverrides(model, subgraph,
                                          absl::MakeConstSpan(&other, 1)));
}

TEST(ComputeMagicNumberOverridesInMemoryTest, NoReplacements) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  AddTensor(subgraph, kLiteRtElementTypeFloat32, {131});
  auto overrides = ComputeMagicNumberOverrides(model, subgraph, {});
  ASSERT_TRUE(overrides);
  EXPECT_THAT(overrides->tensor_dims, IsEmpty());
  EXPECT_THAT(overrides->constant_overrides, IsEmpty());
}

// A main subgraph with a composite op, and its decomposition (subgraph 1).
class DecompositionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    main_ = &model_.EmplaceSubgraph();
    decomposition_ = &model_.EmplaceSubgraph();
    AddComposite(*main_, "odml.rms_norm", /*decomposition_index=*/1);
  }

  bool DecompositionFlag(const MagicNumberReplacement& replacement) {
    auto overrides = ComputeMagicNumberOverrides(
        model_, *main_, absl::MakeConstSpan(&replacement, 1));
    EXPECT_TRUE(overrides);
    return overrides && overrides->composite_decompositions_have_magic_numbers;
  }

  LiteRtModelT model_;
  LiteRtSubgraphT* main_ = nullptr;
  LiteRtSubgraphT* decomposition_ = nullptr;
};

TEST_F(DecompositionTest, ActivationShapeIsNotReported) {
  // The shapes of a decomposition follow from the inputs of the composite op.
  AddTensor(*decomposition_, kLiteRtElementTypeFloat32,
            {1, static_cast<int32_t>(kMagic)});
  EXPECT_FALSE(DecompositionFlag({kMagic, 128}));
}

TEST_F(DecompositionTest, ConstantShapeIsReported) {
  AddConstant<float>(*decomposition_, kLiteRtElementTypeFloat32,
                     std::vector<float>(kMagic));
  EXPECT_TRUE(DecompositionFlag({kMagic, 128}));
}

TEST_F(DecompositionTest, ShapeParameterIsReported) {
  auto& shape = AddConstant<int32_t>(*decomposition_, kLiteRtElementTypeInt32,
                                     {1, static_cast<int32_t>(kMagic)});
  AddReshape(*decomposition_, shape);
  EXPECT_TRUE(DecompositionFlag({kMagic, 128}));
  // The model gets this one for all instances.
  EXPECT_FALSE(DecompositionFlag({kMagic, 128, /*applied_to_model=*/true}));
}

// Built from magic_number_composite.mlir. Its main subgraph has two composite
// ops: "odml.rms_norm", whose decomposition has a shape parameter with
// kDecompositionMagicNumber, and "odml.cache_update", whose attribute
// `cache_size` is a multiple of kAttributeMagicNumber.
constexpr absl::string_view kCompositeModelPath =
    "magic_number_composite.tflite";
constexpr int64_t kDecompositionMagicNumber = 131;
constexpr int64_t kAttributeMagicNumber = 4099;
constexpr int64_t kUnusedMagicNumber = 8209;

class ComputeMagicNumberOverridesCompositeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto model =
        LoadModelFromFile(testing::GetTestFilePath(kCompositeModelPath));
    ASSERT_TRUE(model);
    model_ = std::move(*model);
  }

  std::unique_ptr<LiteRtModelT> model_;
};

TEST_F(ComputeMagicNumberOverridesCompositeTest, NoMagicNumber) {
  const MagicNumberReplacement replacements[] = {{kUnusedMagicNumber, 64}};
  auto overrides = ComputeMagicNumberOverrides(
      *model_, model_->Subgraph(0), absl::MakeConstSpan(replacements));
  ASSERT_TRUE(overrides);
  EXPECT_FALSE(overrides->composite_decompositions_have_magic_numbers);
  EXPECT_TRUE(overrides->tensor_dims.empty());
  EXPECT_TRUE(overrides->constant_overrides.empty());
}

TEST_F(ComputeMagicNumberOverridesCompositeTest,
       RejectsMagicNumberInCompositeAttribute) {
  const MagicNumberReplacement replacements[] = {{kAttributeMagicNumber, 64}};
  EXPECT_THAT(ComputeMagicNumberOverrides(*model_, model_->Subgraph(0),
                                          absl::MakeConstSpan(replacements)),
              IsError(kLiteRtStatusErrorUnsupported));
}

TEST_F(ComputeMagicNumberOverridesCompositeTest,
       AcceptsMagicNumberAppliedToModelInCompositeAttribute) {
  // The attribute is the same for all instances if the model gets the
  // replacement too.
  const MagicNumberReplacement replacements[] = {
      {kAttributeMagicNumber, 64, /*applied_to_model=*/true}};
  auto overrides = ComputeMagicNumberOverrides(
      *model_, model_->Subgraph(0), absl::MakeConstSpan(replacements));
  ASSERT_TRUE(overrides);
  EXPECT_FALSE(overrides->composite_decompositions_have_magic_numbers);
}

TEST_F(ComputeMagicNumberOverridesCompositeTest, CompositeAttributeOverflows) {
  // `cache_size` is twice the magic number, so the multiplication overflows.
  const MagicNumberReplacement replacements[] = {
      {kAttributeMagicNumber, std::numeric_limits<int64_t>::max()}};
  EXPECT_THAT(ComputeMagicNumberOverrides(*model_, model_->Subgraph(0),
                                          absl::MakeConstSpan(replacements)),
              IsError(kLiteRtStatusErrorInvalidArgument));
}

TEST_F(ComputeMagicNumberOverridesCompositeTest,
       ReportsMagicNumberInDecompositionShapeParameter) {
  const MagicNumberReplacement replacements[] = {
      {kDecompositionMagicNumber, 64}};
  auto overrides = ComputeMagicNumberOverrides(
      *model_, model_->Subgraph(0), absl::MakeConstSpan(replacements));
  ASSERT_TRUE(overrides);
  EXPECT_TRUE(overrides->composite_decompositions_have_magic_numbers);
  // The tensors of the main subgraph are overridden; the decomposition itself
  // cannot be.
  ASSERT_FALSE(overrides->tensor_dims.empty());
  for (const auto& [tensor_index, dims] : overrides->tensor_dims) {
    EXPECT_THAT(dims, ::testing::ElementsAre(1, 64, 8))
        << "tensor " << tensor_index;
  }
  EXPECT_TRUE(overrides->constant_overrides.empty());
}

}  // namespace
}  // namespace litert::internal
