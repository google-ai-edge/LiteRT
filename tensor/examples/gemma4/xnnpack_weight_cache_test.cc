/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/examples/gemma4/xnnpack_weight_cache.h"

#include <chrono>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "experimental.h"  // from @XNNPACK
#include "xnnpack.h"  // from @XNNPACK
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"
#include "tflite/delegates/xnnpack/weight_cache.h"

namespace litert::tensor::examples::gemma4 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Ne;
using ::testing::NotNull;

// Creates an empty directory for the test.
std::filesystem::path MakeTestDir(absl::string_view name) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / std::string(name);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void WriteFile(const std::filesystem::path& path, absl::string_view contents) {
  std::ofstream file(path, std::ios::binary);
  file << contents;
}

TensorHandle Fp32Weight(std::vector<int32_t> shape, size_t num_values) {
  // The vector is copied into a buffer that the tensor owns.
  return TensorHandle({.name = "w",
                       .type = Type::kFP32,
                       .shape = std::move(shape),
                       .buffer = std::vector<float>(num_values, 1.0f)});
}

TEST(WeightCacheIdentifierTest, IsStableForTheSameWeight) {
  const TensorHandle a = Fp32Weight({2, 3}, 6);
  const TensorHandle b = Fp32Weight({2, 3}, 6);
  EXPECT_EQ(WeightCacheIdentifier("w", a, 7), WeightCacheIdentifier("w", b, 7));
}

TEST(WeightCacheIdentifierTest, ChangesWithTheWeightOrTheCheckpoint) {
  const TensorHandle weight = Fp32Weight({2, 3}, 6);
  const uint64_t id = WeightCacheIdentifier("w", weight, 7);
  EXPECT_NE(WeightCacheIdentifier("v", weight, 7), id);
  EXPECT_NE(WeightCacheIdentifier("w", weight, 8), id);
  EXPECT_NE(WeightCacheIdentifier("w", Fp32Weight({3, 2}, 6), 7), id);
  EXPECT_NE(WeightCacheIdentifier("w", Fp32Weight({2, 3}, 8), 7), id);
  // Same shape and byte size, another type.
  EXPECT_NE(WeightCacheIdentifier("w",
                                  TensorHandle({.name = "w",
                                                .type = Type::kI32,
                                                .shape = {2, 3},
                                                .buffer = std::vector<int32_t>(
                                                    6, 1)}),
                                  7),
            id);

  const std::vector<int8_t> data(6, 1);
  const auto quantized = [&](float scale, int block_size) {
    return TensorHandle(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = std::make_shared<SpanCpuBuffer>(data),
         .quantization = std::make_shared<BlockwiseQuantization>(
             std::vector<float>{scale, scale}, std::vector<int64_t>{0},
             block_size, /*quantized_dimension=*/0)});
  };
  const uint64_t quantized_id =
      WeightCacheIdentifier("w", quantized(0.5f, 3), 7);
  EXPECT_NE(quantized_id, id);
  EXPECT_EQ(WeightCacheIdentifier("w", quantized(0.5f, 3), 7), quantized_id);
  EXPECT_NE(WeightCacheIdentifier("w", quantized(0.25f, 3), 7), quantized_id);
  EXPECT_NE(WeightCacheIdentifier("w", quantized(0.5f, 1), 7), quantized_id);
}

TEST(WeightCacheIdentifierTest, ChangesWithThePerChannelQuantization) {
  const std::vector<int8_t> data(40, 1);
  const auto quantized = [&](std::vector<float> scales,
                             ZeroPoints zero_points) {
    return TensorHandle(
        {.name = "w",
         .type = Type::kI8,
         .shape = {40, 1},
         .buffer = data,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::move(scales), std::move(zero_points),
             /*quantized_dimension=*/0)});
  };
  // More scales than the sampled head and tail.
  std::vector<float> scales(40, 0.5f);
  const uint64_t id = WeightCacheIdentifier(
      "w", quantized(scales, ZeroPoints::Int({1, 1})), 7);
  EXPECT_EQ(WeightCacheIdentifier(
                "w", quantized(scales, ZeroPoints::Int({1, 1})), 7),
            id);
  EXPECT_NE(WeightCacheIdentifier(
                "w", quantized(scales, ZeroPoints::Float({1, 1})), 7),
            id);
  EXPECT_NE(WeightCacheIdentifier(
                "w", quantized(scales, ZeroPoints::Int({1, 2})), 7),
            id);
  scales.back() = 0.25f;
  EXPECT_NE(WeightCacheIdentifier(
                "w", quantized(scales, ZeroPoints::Int({1, 1})), 7),
            id);
}

TEST(WeightCacheIdentifierTest, IsStableAcrossLazyBlockwiseMaterialization) {
  const std::vector<int8_t> data(64, 1);
  const auto lazy_quantization = [](const size_t num_blocks) {
    return BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, num_blocks,
        [num_blocks] {
          return BlockwiseQuantization::MaterializedBlockwiseParams{
              .scales = std::vector<float>(num_blocks, 0.5f),
              .float_zero_points = std::vector<float>(num_blocks, 1.0f),
          };
        },
        {.zero_points =
             BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat});
  };
  const auto quantized =
      [&](std::shared_ptr<BlockwiseQuantization> quantization) {
        return TensorHandle({.name = "w",
                             .type = Type::kI8,
                             .shape = {2, 32},
                             .buffer = std::make_shared<SpanCpuBuffer>(data),
                             .quantization = std::move(quantization)});
      };
  const std::shared_ptr<BlockwiseQuantization> quantization =
      lazy_quantization(2);
  const TensorHandle weight = quantized(quantization);
  const uint64_t id = WeightCacheIdentifier("w", weight, 7);
  EXPECT_FALSE(quantization->IsMaterialized());

  quantization->EnsureMaterialized();
  ASSERT_TRUE(quantization->IsMaterialized());
  EXPECT_EQ(WeightCacheIdentifier("w", weight, 7), id);

  quantization->ReleaseMaterializedData();
  ASSERT_FALSE(quantization->IsMaterialized());
  EXPECT_EQ(WeightCacheIdentifier("w", weight, 7), id);

  // The number of blocks tells lazy weights apart.
  EXPECT_EQ(WeightCacheIdentifier("w", quantized(lazy_quantization(2)), 7), id);
  EXPECT_NE(WeightCacheIdentifier("w", quantized(lazy_quantization(4)), 7), id);
}

TEST(CheckpointFingerprintTest, ChangesWhenTheCheckpointChanges) {
  const std::filesystem::path dir = MakeTestDir("fingerprint");
  const std::filesystem::path file = dir / "model.safetensors";
  WriteFile(file, "abc");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const uint64_t original,
                                  CheckpointFingerprint(file.string()));
  EXPECT_THAT(CheckpointFingerprint(file.string()), IsOkAndHolds(original));

  // A directory uses its .safetensors files.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const uint64_t directory,
                                  CheckpointFingerprint(dir.string()));
  WriteFile(dir / "notes.txt", "ignored");
  EXPECT_THAT(CheckpointFingerprint(dir.string()), IsOkAndHolds(directory));

  // Rewritten with another size.
  WriteFile(file, "abcd");
  EXPECT_THAT(CheckpointFingerprint(file.string()), IsOkAndHolds(Ne(original)));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const uint64_t resized,
                                  CheckpointFingerprint(file.string()));
  // Same size, newer.
  std::filesystem::last_write_time(
      file, std::filesystem::last_write_time(file) + std::chrono::seconds(5));
  EXPECT_THAT(CheckpointFingerprint(file.string()), IsOkAndHolds(Ne(resized)));
  EXPECT_THAT(CheckpointFingerprint(dir.string()), IsOkAndHolds(Ne(directory)));

  EXPECT_THAT(CheckpointFingerprint((dir / "missing").string()),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(CheckpointFingerprintTest, OnlyUsesRegularSafetensorsFiles) {
  const std::filesystem::path dir = MakeTestDir("fingerprint_files");
  EXPECT_THAT(CheckpointFingerprint(dir.string()),
              StatusIs(absl::StatusCode::kNotFound));
  WriteFile(dir / "model.safetensors", "abc");
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const uint64_t fingerprint,
                                  CheckpointFingerprint(dir.string()));
  std::filesystem::create_directory(dir / "backup.safetensors");
  EXPECT_THAT(CheckpointFingerprint(dir.string()), IsOkAndHolds(fingerprint));
  // Every shard counts.
  WriteFile(dir / "model-2.safetensors", "def");
  EXPECT_THAT(CheckpointFingerprint(dir.string()),
              IsOkAndHolds(Ne(fingerprint)));
}

TEST(OpenWeightCacheTest, SelectsTheCache) {
  const std::filesystem::path dir = MakeTestDir("open");
  const std::string weights = (dir / "model.safetensors").string();
  WriteFile(weights, "abc");

  tflite::xnnpack::MMapWeightCacheProvider none;
  EXPECT_THAT(OpenWeightCache("", weights, none), IsOk());
  EXPECT_FALSE(none.IsActive());

  tflite::xnnpack::MMapWeightCacheProvider in_memory;
  EXPECT_THAT(OpenWeightCache(":memory", weights, in_memory), IsOk());
  EXPECT_TRUE(in_memory.IsActive());
  EXPECT_EQ(in_memory.GetFilePath(), tflite::xnnpack::kInMemoryCachePath);

  tflite::xnnpack::MMapWeightCacheProvider automatic;
  EXPECT_THAT(OpenWeightCache(kAutoWeightCache, weights, automatic), IsOk());
  EXPECT_TRUE(automatic.IsActive());
  EXPECT_EQ(automatic.GetFilePath(), weights + ".cache");
  EXPECT_TRUE(automatic.CanStartBuildStep());

  tflite::xnnpack::MMapWeightCacheProvider missing_dir;
  EXPECT_THAT(OpenWeightCache((dir / "no" / "such" / "dir.cache").string(),
                              weights, missing_dir),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(OpenWeightCacheTest, AutoFallsBackToMemoryNextToReadOnlyWeights) {
  const std::filesystem::path dir = MakeTestDir("read_only");
  const std::string weights = (dir / "model.safetensors").string();
  WriteFile(weights, "abc");
  std::filesystem::permissions(dir, std::filesystem::perms::owner_read |
                                        std::filesystem::perms::owner_exec);
  if (std::ofstream(dir / "probe")) {
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
    GTEST_SKIP() << "The test directory is still writable (e.g. as root).";
  }

  tflite::xnnpack::MMapWeightCacheProvider provider;
  EXPECT_THAT(OpenWeightCache(kAutoWeightCache, weights, provider), IsOk());
  EXPECT_TRUE(provider.IsActive());
  EXPECT_EQ(provider.GetFilePath(), tflite::xnnpack::kInMemoryCachePath);
  // An explicit path doesn't fall back.
  tflite::xnnpack::MMapWeightCacheProvider explicit_path;
  EXPECT_THAT(OpenWeightCache(weights + ".cache", weights, explicit_path),
              StatusIs(absl::StatusCode::kInternal));
  std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
}

TEST(OpenWeightCacheTest, AutoPutsTheCacheNextToADirectoryWithASeparator) {
  const std::filesystem::path dir = MakeTestDir("trailing_separator");
  const std::filesystem::path weights = dir / "checkpoint";
  std::filesystem::create_directory(weights);

  tflite::xnnpack::MMapWeightCacheProvider provider;
  EXPECT_THAT(
      OpenWeightCache(kAutoWeightCache, weights.string() + "//", provider),
      IsOk());
  EXPECT_TRUE(provider.IsActive());
  EXPECT_EQ(provider.GetFilePath(), weights.string() + ".cache");
}

// Registers a test packing fingerprint: cache files only keep buffers that
// have one, and loading a file checks it.
constexpr xnn_fingerprint kTestFingerprint{/*id=*/0xf00d, /*value=*/0xb33f};

// A cache key for `values`, mapped with `XnnpackWeightCacheHooks`.
xnn_weights_cache_look_up_key LookUpKey(const std::vector<float>& values) {
  xnn_set_fingerprint(kTestFingerprint);
  return {.seed = 42,
          .kernel = values.data(),
          .bias = nullptr,
          .fingerprint_id = kTestFingerprint.id};
}

// Packs a fake buffer for `key` in `cache` and returns its offset.
size_t Insert(tflite::xnnpack::MMapWeightCacheProvider& cache,
              const xnn_weights_cache_look_up_key& key) {
  void* const space = cache.ReserveSpace(16);
  if (space == nullptr) {
    return SIZE_MAX;
  }
  std::memset(space, 0, 16);
  return cache.LookUpOrInsert(&key, space, 16);
}

TEST(OpenWeightCacheTest, RebuildsAFileThatMissedForAnotherCheckpoint) {
  const std::filesystem::path dir = MakeTestDir("stale_file");
  const std::string cache_path = (dir / "model.cache").string();
  const std::vector<float> values(16, 1.0f);
  TensorHandle weight({.name = "w",
                       .type = Type::kFP32,
                       .shape = {4, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(values)});
  const xnn_weights_cache_look_up_key key = LookUpKey(values);
  {
    // Cold run: builds the file for checkpoint 1.
    tflite::xnnpack::MMapWeightCacheProvider provider;
    ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
    ASSERT_TRUE(provider.CanStartBuildStep());
    XnnpackWeightCacheHooks hooks(&provider, /*checkpoint_fingerprint=*/1);
    ASSERT_THAT(hooks.OnLoaded("w", weight), IsOk());
    ASSERT_TRUE(provider.StartBuildStep());
    EXPECT_NE(Insert(provider, key), SIZE_MAX);
    ASSERT_TRUE(provider.StopBuildStep());
    provider.StopBuild();
  }
  {
    // Warm run for the same checkpoint: hits.
    tflite::xnnpack::MMapWeightCacheProvider provider;
    ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
    EXPECT_FALSE(provider.CanStartBuildStep());
    XnnpackWeightCacheHooks hooks(&provider, /*checkpoint_fingerprint=*/1);
    ASSERT_THAT(hooks.OnLoaded("w", weight), IsOk());
    EXPECT_NE(provider.LookUp(&key), SIZE_MAX);
  }
  {
    // Checkpoint 2 misses: the provider flags the file as stale.
    tflite::xnnpack::MMapWeightCacheProvider provider;
    ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
    EXPECT_FALSE(provider.CanStartBuildStep());
    XnnpackWeightCacheHooks hooks(&provider, /*checkpoint_fingerprint=*/2);
    ASSERT_THAT(hooks.OnLoaded("w", weight), IsOk());
    EXPECT_EQ(provider.LookUp(&key), SIZE_MAX);
    EXPECT_NE(Insert(provider, key), SIZE_MAX);
  }
  // The next run builds the file again.
  tflite::xnnpack::MMapWeightCacheProvider provider;
  ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
  EXPECT_TRUE(provider.CanStartBuildStep());
}

TEST(WeightCacheBuildGuardTest, FlagsAnUnfinishedBuildAsStale) {
  const std::filesystem::path dir = MakeTestDir("build_guard");
  const std::string cache_path = (dir / "model.cache").string();
  {
    // E.g. the run fails before packing the weights.
    tflite::xnnpack::MMapWeightCacheProvider provider;
    const WeightCacheBuildGuard guard(provider);
    ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
    ASSERT_TRUE(provider.CanStartBuildStep());
  }
  {
    // The empty cache isn't loaded: it is built again, to completion.
    tflite::xnnpack::MMapWeightCacheProvider provider;
    const WeightCacheBuildGuard guard(provider);
    ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
    ASSERT_TRUE(provider.CanStartBuildStep());
    ASSERT_TRUE(provider.StartBuildStep());
    ASSERT_TRUE(provider.StopBuildStep());
    provider.StopBuild();
  }
  // A finished cache is loaded.
  tflite::xnnpack::MMapWeightCacheProvider provider;
  ASSERT_THAT(OpenWeightCache(cache_path, "", provider), IsOk());
  EXPECT_FALSE(provider.CanStartBuildStep());
}

TEST(XnnpackWeightCacheHooksTest, StaleCheckpointMissesInReloadedCache) {
  const std::vector<float> values(16, 1.0f);
  TensorHandle weight_a({.name = "w",
                         .type = Type::kFP32,
                         .shape = {4, 4},
                         .buffer = std::make_shared<SpanCpuBuffer>(values)});

  // Null weight cache is a no-op.
  XnnpackWeightCacheHooks noop_hooks(/*weight_cache=*/nullptr, 1);
  EXPECT_THAT(noop_hooks.OnLoaded("layer.0.w", weight_a), IsOk());

  // Build an in-memory cache for fingerprint 1 and insert a packed entry (see
  // `OpenWeightCacheTest.RebuildsAFileThatMissedForAnotherCheckpoint` for a
  // cache file).
  tflite::xnnpack::MMapWeightCacheProvider provider;
  ASSERT_THAT(OpenWeightCache(":memory", "", provider), IsOk());
  XnnpackWeightCacheHooks hooks_a(&provider, /*checkpoint_fingerprint=*/1);
  EXPECT_THAT(hooks_a.OnLoaded("layer.0.w", weight_a), IsOk());
  const xnn_weights_cache_look_up_key key_a{
      .seed = 42,
      .kernel = values.data(),
      .bias = nullptr,
      .fingerprint_id = 0,
  };
  void* space = provider.ReserveSpace(16);
  ASSERT_THAT(space, NotNull());
  const size_t offset = provider.LookUpOrInsert(&key_a, space, 16);
  EXPECT_NE(offset, SIZE_MAX);
  EXPECT_EQ(provider.LookUp(&key_a), offset);

  // A second buffer registered under a different checkpoint fingerprint misses.
  const std::vector<float> values_b(16, 2.0f);
  TensorHandle weight_b({.name = "w",
                         .type = Type::kFP32,
                         .shape = {4, 4},
                         .buffer = std::make_shared<SpanCpuBuffer>(values_b)});
  XnnpackWeightCacheHooks hooks_b(&provider, /*checkpoint_fingerprint=*/2);
  EXPECT_THAT(hooks_b.OnLoaded("layer.0.w", weight_b), IsOk());
  const xnn_weights_cache_look_up_key key_b{
      .seed = 42,
      .kernel = values_b.data(),
      .bias = nullptr,
      .fingerprint_id = 0,
  };
  EXPECT_EQ(provider.LookUp(&key_b), SIZE_MAX);
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
