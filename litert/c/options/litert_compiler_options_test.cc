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

#include "litert/c/options/litert_compiler_options.h"

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/test/matchers.h"

namespace litert::compiler {
namespace {

TEST(LiteRtCompilerOptionsTest, CreateAndGet) {
  EXPECT_NE(LrtCreateCompilerOptions(nullptr), kLiteRtStatusOk);

  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  const char* id;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));
  LiteRtOpaqueOptions opaque_options = nullptr;
  LITERT_ASSERT_OK(
      LiteRtCreateOpaqueOptions(id, payload, payload_deleter, &opaque_options));
  auto opaque_options_cleanup = absl::MakeCleanup(
      [opaque_options] { LiteRtDestroyOpaqueOptions(opaque_options); });

  const char* get_id;
  LITERT_ASSERT_OK(LiteRtGetOpaqueOptionsIdentifier(opaque_options, &get_id));
  EXPECT_STREQ(get_id, LrtGetCompilerOptionsIdentifier());
}

TEST(LiteRtCompilerOptionsTest, GetOpaqueDataFailsWithNullArgs) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;

  EXPECT_EQ(
      LrtGetOpaqueCompilerOptionsData(nullptr, &id, &payload, &payload_deleter),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetOpaqueCompilerOptionsData(options, nullptr, &payload,
                                            &payload_deleter),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LrtGetOpaqueCompilerOptionsData(options, &id, nullptr, &payload_deleter),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetOpaqueCompilerOptionsData(options, &id, &payload, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(LiteRtCompilerOptionsTest, GetOpaqueDataSerializesSetFields) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  LITERT_ASSERT_OK(LrtSetCompilerOptionsPartitionStrategy(
      options, kLiteRtCompilerOptionsPartitionStrategyWeaklyConnected));
  LITERT_ASSERT_OK(LrtSetCompilerOptionsDummyOption(options, true));
  LITERT_ASSERT_OK(LrtSetCompilerOptionsMaxPartitions(options, 3));
  LITERT_ASSERT_OK(
      LrtSetCompilerOptionsRejectPartialCompilation(options, true));

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));

  EXPECT_STREQ(id, LrtGetCompilerOptionsIdentifier());
  EXPECT_STREQ(static_cast<const char*>(payload),
               "partition_strategy = 1\n"
               "dummy_option = true\n"
               "max_partitions = 3\n"
               "reject_partial_compilation = true\n");

  payload_deleter(payload);
}

TEST(LiteRtCompilerOptionsTest, DummyOptions) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  LITERT_ASSERT_OK(LrtSetCompilerOptionsDummyOption(options, true));

  bool dummy_option;
  LITERT_ASSERT_OK(LrtGetCompilerOptionsDummyOption(options, &dummy_option));
  EXPECT_TRUE(dummy_option);
}

TEST(LiteRtCompilerOptionsTest, MaxPartitions) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  size_t max_partitions;
  EXPECT_EQ(LrtGetCompilerOptionsMaxPartitions(options, &max_partitions),
            kLiteRtStatusErrorNotFound);

  LITERT_ASSERT_OK(LrtSetCompilerOptionsMaxPartitions(options, 5));

  LITERT_ASSERT_OK(
      LrtGetCompilerOptionsMaxPartitions(options, &max_partitions));
  EXPECT_EQ(max_partitions, 5);
}

TEST(LiteRtCompilerOptionsTest, RejectPartialCompilation) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  bool reject_partial_compilation = false;
  EXPECT_EQ(LrtSetCompilerOptionsRejectPartialCompilation(nullptr, true),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetCompilerOptionsRejectPartialCompilation(
                nullptr, &reject_partial_compilation),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetCompilerOptionsRejectPartialCompilation(options, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetCompilerOptionsRejectPartialCompilation(
                options, &reject_partial_compilation),
            kLiteRtStatusErrorNotFound);

  LITERT_ASSERT_OK(
      LrtSetCompilerOptionsRejectPartialCompilation(options, true));
  LITERT_ASSERT_OK(LrtGetCompilerOptionsRejectPartialCompilation(
      options, &reject_partial_compilation));
  EXPECT_TRUE(reject_partial_compilation);

  LITERT_ASSERT_OK(
      LrtSetCompilerOptionsRejectPartialCompilation(options, false));
  LITERT_ASSERT_OK(LrtGetCompilerOptionsRejectPartialCompilation(
      options, &reject_partial_compilation));
  EXPECT_FALSE(reject_partial_compilation);

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));
  EXPECT_STREQ(static_cast<const char*>(payload),
               "reject_partial_compilation = false\n");
  payload_deleter(payload);
}

TEST(LiteRtCompilerOptionsTest, SplitCacheAttention) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  LiteRtCompilerOptionsSplitCacheAttention mode;
  EXPECT_EQ(LrtGetCompilerOptionsSplitCacheAttention(options, &mode),
            kLiteRtStatusErrorNotFound);

  LITERT_ASSERT_OK(LrtSetCompilerOptionsSplitCacheAttention(
      options, kLiteRtCompilerOptionsSplitCacheAttentionAdaptive));
  LITERT_ASSERT_OK(LrtGetCompilerOptionsSplitCacheAttention(options, &mode));
  EXPECT_EQ(mode, kLiteRtCompilerOptionsSplitCacheAttentionAdaptive);

  // 3 is representable by the enum type but is not a defined mode.
  EXPECT_EQ(LrtSetCompilerOptionsSplitCacheAttention(
                options,
                static_cast<LiteRtCompilerOptionsSplitCacheAttention>(3)),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtSetCompilerOptionsSplitCacheAttention(
                nullptr, kLiteRtCompilerOptionsSplitCacheAttentionStandard),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetCompilerOptionsSplitCacheAttention(nullptr, &mode),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtGetCompilerOptionsSplitCacheAttention(options, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));
  EXPECT_STREQ(static_cast<const char*>(payload),
               "split_cache_attention = 2\n");
  payload_deleter(payload);
}

TEST(LiteRtCompilerOptionsTest, GetDefaultPartitionStrategy) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  LiteRtCompilerOptionsPartitionStrategy partition_strategy;
  EXPECT_EQ(
      LrtGetCompilerOptionsPartitionStrategy(options, &partition_strategy),
      kLiteRtStatusErrorNotFound);
}

TEST(LiteRtCompilerOptionsTest, SetAndGetWCPartitionStrategy) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  LiteRtCompilerOptionsPartitionStrategy partition_strategy;
  LITERT_ASSERT_OK(LrtSetCompilerOptionsPartitionStrategy(
      options, kLiteRtCompilerOptionsPartitionStrategyWeaklyConnected));
  LITERT_ASSERT_OK(
      LrtGetCompilerOptionsPartitionStrategy(options, &partition_strategy));
  EXPECT_EQ(partition_strategy,
            kLiteRtCompilerOptionsPartitionStrategyWeaklyConnected);
}

TEST(LiteRtCompilerOptionsTest, SetAndGetAcyclicPartitionStrategy) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  LiteRtCompilerOptionsPartitionStrategy partition_strategy;
  LITERT_ASSERT_OK(LrtSetCompilerOptionsPartitionStrategy(
      options, kLiteRtCompilerOptionsPartitionStrategyAcyclic));
  LITERT_ASSERT_OK(
      LrtGetCompilerOptionsPartitionStrategy(options, &partition_strategy));
  EXPECT_EQ(partition_strategy, kLiteRtCompilerOptionsPartitionStrategyAcyclic);

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));
  EXPECT_STREQ(static_cast<const char*>(payload), "partition_strategy = 2\n");
  payload_deleter(payload);

  // Unknown enum value (within underlying 2-bit enum range [0, 3]) is rejected.
  EXPECT_EQ(
      LrtSetCompilerOptionsPartitionStrategy(
          options, static_cast<LiteRtCompilerOptionsPartitionStrategy>(3)),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtSetCompilerOptionsPartitionStrategy(
                nullptr, kLiteRtCompilerOptionsPartitionStrategyAcyclic),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(LiteRtCompilerOptionsTest, AddInputShapesSerializesToToml) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  const int32_t shape1[] = {1, 224, 224, 3};
  const int32_t shape2[] = {1, 10};
  LITERT_ASSERT_OK(LrtAddCompilerOptionsPositionalInputShape(
      options, "serving_default", shape1, 4));
  LITERT_ASSERT_OK(
      LrtAddCompilerOptionsPositionalInputShape(options, "", shape2, 2));

  LITERT_ASSERT_OK(LrtAddCompilerOptionsTensorInputShape(
      options, "serving_default", "arg0", shape1, 4));

  LITERT_ASSERT_OK(LrtAddCompilerOptionsSignatureInputShape(
      options, "serving_default", "image", shape1, 4));

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));

  EXPECT_STREQ(id, LrtGetCompilerOptionsIdentifier());
  EXPECT_STREQ(static_cast<const char*>(payload),
               "positional_input_shapes = [\"serving_default@1:224:224:3\", "
               "\"@1:10\"]\n"
               "tensor_input_shapes = "
               "[\"serving_default@arg0@1:224:224:3\"]\n"
               "signature_input_shapes = "
               "[\"serving_default@image@1:224:224:3\"]\n");

  payload_deleter(payload);
}

TEST(LiteRtCompilerOptionsTest, AddInputShapesInvalidArgs) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  const int32_t shape[] = {1, 224, 224, 3};
  EXPECT_EQ(LrtAddCompilerOptionsPositionalInputShape(nullptr, "", shape, 4),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsPositionalInputShape(options, "", nullptr, 4),
            kLiteRtStatusErrorInvalidArgument);
  // Rank 0 (0-D scalar input) is allowed, even with nullptr dims.
  EXPECT_EQ(LrtAddCompilerOptionsPositionalInputShape(options, "", nullptr, 0),
            kLiteRtStatusOk);

  EXPECT_EQ(
      LrtAddCompilerOptionsTensorInputShape(options, "", nullptr, shape, 4),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsTensorInputShape(options, "", "", shape, 4),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LrtAddCompilerOptionsTensorInputShape(options, "", "arg0", nullptr, 4),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LrtAddCompilerOptionsTensorInputShape(options, "", "arg0", nullptr, 0),
      kLiteRtStatusOk);

  EXPECT_EQ(
      LrtAddCompilerOptionsSignatureInputShape(options, "", nullptr, shape, 4),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsSignatureInputShape(options, "", "", shape, 4),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsSignatureInputShape(options, "", "image",
                                                     nullptr, 4),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsSignatureInputShape(options, "", "image",
                                                     nullptr, 0),
            kLiteRtStatusOk);
}

TEST(LiteRtCompilerOptionsTest, AddShapeSpecializationSerializesToToml) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  const int32_t tokens[] = {1, 128};
  const int32_t tokens512[] = {1, 512};
  LITERT_ASSERT_OK(LrtAddCompilerOptionsShapeSpecializationInputShape(
      options, "prefill", "prefill_128", "tokens", tokens, 2));
  LITERT_ASSERT_OK(LrtAddCompilerOptionsShapeSpecializationInputShape(
      options, "prefill", "prefill_128", "positions", tokens, 2));
  LITERT_ASSERT_OK(LrtAddCompilerOptionsShapeSpecializationInputShape(
      options, nullptr, "main_512", "tokens", tokens512, 2));

  const char* id = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(options, &id, &payload,
                                                   &payload_deleter));
  EXPECT_STREQ(static_cast<const char*>(payload),
               "shape_specializations = [\"prefill@prefill_128@tokens@1:128\", "
               "\"prefill@prefill_128@positions@1:128\", "
               "\"@main_512@tokens@1:512\"]\n");
  payload_deleter(payload);
}

TEST(LiteRtCompilerOptionsTest, AddShapeSpecializationInvalidArgs) {
  LrtCompilerOptions* options;
  LITERT_ASSERT_OK(LrtCreateCompilerOptions(&options));
  auto options_cleanup =
      absl::MakeCleanup([options] { LrtDestroyCompilerOptions(options); });

  const int32_t dims[] = {1, 128};
  const int32_t dynamic[] = {1, -1};
  const int32_t zero[] = {0, 128};
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                nullptr, "prefill", "p128", "tokens", dims, 2),
            kLiteRtStatusErrorInvalidArgument);
  // Add mode needs an explicit, non-empty new key.
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", nullptr, "tokens", dims, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "", "tokens", dims, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p128", "", dims, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p128", "tokens", nullptr, 2),
            kLiteRtStatusErrorInvalidArgument);
  // Keys may not contain the '@' separator.
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "pre@fill", "p128", "tokens", dims, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p@128", "tokens", dims, 2),
            kLiteRtStatusErrorInvalidArgument);
  // Add mode requires fully static dims.
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p128", "tokens", dynamic, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p128", "tokens", zero, 2),
            kLiteRtStatusErrorInvalidArgument);
  // 0-D scalar is fine; '@' inside the input name is fine.
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p128", "step", nullptr, 0),
            kLiteRtStatusOk);
  EXPECT_EQ(LrtAddCompilerOptionsShapeSpecializationInputShape(
                options, "prefill", "p128", "func@0/arg0", dims, 2),
            kLiteRtStatusOk);
}

// Opaque option identifiers are a wire contract between the client-side API
// and the LiteRT runtime, which can come from different LiteRT versions (e.g.
// LiteRT in Google Play services, or a dynamically loaded libLiteRt.so).
// Renaming one makes the options silently ignored on a version mismatch, so
// this value must never change.
TEST(LiteRtCompilerOptionsTest, IdentifierIsStable) {
  EXPECT_STREQ(LrtGetCompilerOptionsIdentifier(), "compiler_options_string");
}

}  // namespace
}  // namespace litert::compiler
