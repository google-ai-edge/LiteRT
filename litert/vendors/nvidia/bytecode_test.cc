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

#include "litert/vendors/nvidia/bytecode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// The platform's absolute form of a POSIX absolute path: Windows needs a drive.
std::string NativeAbsolutePath(const std::string& posix_path) {
#ifdef _WIN32
  return "C:" + posix_path;
#else
  return posix_path;
#endif
}

void AppendLe32(std::vector<uint8_t>& bytes, uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    bytes.push_back(static_cast<uint8_t>(value >> shift));
  }
}

void AppendLe64(std::vector<uint8_t>& bytes, uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    bytes.push_back(static_cast<uint8_t>(value >> shift));
  }
}

void AppendFixedString(std::vector<uint8_t>& bytes, const std::string& value) {
  AppendLe32(bytes, value.size());
  bytes.insert(bytes.end(), value.begin(), value.end());
}

// This intentionally does not call PackTensorRtBytecode: it fixes the legacy
// wire layout independently so a simultaneous packer/parser drift is caught.
std::vector<uint8_t> MakeHandAuthoredHeadBytecode(uint32_t version,
                                                  uint32_t weight_format) {
  constexpr uint32_t kWireMagic = 0x4e52544c;
  constexpr uint32_t kK = 64;
  constexpr uint32_t kN = 64;
  const uint64_t weight_bytes =
      weight_format ==
              static_cast<uint32_t>(
                  TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved)
          ? static_cast<uint64_t>(kK) * kN / 2
          : static_cast<uint64_t>(kK) * kN / 4;

  std::vector<uint8_t> bytes;
  AppendLe32(bytes, kWireMagic);
  AppendLe32(bytes, version);
  AppendFixedString(bytes, "partition_0");
  AppendLe32(bytes, 0);  // Inputs.
  AppendLe32(bytes, 2);  // Outputs.
  AppendFixedString(bytes, "hidden");
  AppendFixedString(bytes, "");
  AppendLe64(bytes, 1);  // Engine size.
  bytes.push_back(0xa5);
  AppendLe32(bytes, 0);  // Hidden port.
  AppendLe32(bytes, 1);  // Logits port.
  AppendLe32(bytes, kK);
  AppendLe32(bytes, kN);
  AppendLe32(bytes, 0x41f00000);  // 30.0f.
  if (version == kTensorRtBytecodeVersionWithTypedHead) {
    AppendLe32(bytes, weight_format);
  }
  AppendLe64(bytes, weight_bytes);
  bytes.insert(bytes.end(), weight_bytes, 0x87);
  AppendLe64(bytes, static_cast<uint64_t>(kN) * sizeof(uint16_t));
  bytes.insert(bytes.end(), kN * sizeof(uint16_t), 0x3f);
  return bytes;
}

TEST(TensorRtBytecodeTest, TensorRtLlmHeadArchitectureEligibility) {
  EXPECT_FALSE(IsTensorRtLlmHeadComputeCapabilitySupported(75));
  EXPECT_TRUE(IsTensorRtLlmHeadComputeCapabilitySupported(80));
  EXPECT_TRUE(IsTensorRtLlmHeadComputeCapabilitySupported(89));
  EXPECT_FALSE(IsTensorRtLlmHeadComputeCapabilitySupported(90));
  EXPECT_FALSE(IsTensorRtLlmHeadComputeCapabilitySupported(100));
  EXPECT_TRUE(IsTensorRtLlmHeadComputeCapabilitySupported(120));
  EXPECT_TRUE(IsTensorRtLlmHeadComputeCapabilitySupported(121));

  EXPECT_FALSE(IsInt2GemvComputeCapabilitySupported(79));
  EXPECT_TRUE(IsInt2GemvComputeCapabilitySupported(80));
  EXPECT_TRUE(IsInt2GemvComputeCapabilitySupported(90));
  EXPECT_TRUE(IsInt2GemvComputeCapabilitySupported(100));
  EXPECT_TRUE(IsInt2GemvComputeCapabilitySupported(120));
}

TEST(TensorRtBytecodeTest, VersionThreeRoundTripsNativeInt2HeadViews) {
  const std::vector<uint8_t> engine = {9, 7, 5, 3};
  const std::vector<uint8_t> weights(64 * 64 / 4, 0x93);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0x3f);
  const TensorRtLlmHead head{
      /*hidden_output_port=*/0,
      /*logits_output_port=*/1,
      /*k=*/64,
      /*n=*/64,
      /*soft_cap=*/30.0f,
      /*weight_format=*/TensorRtLlmHeadWeightFormat::kInt2TfliteRowMajor,
      /*packed_weights=*/weights.data(),
      /*packed_weights_size=*/weights.size(),
      /*bf16_scales=*/scales.data(),
      /*bf16_scales_size=*/scales.size(),
  };
  auto packed = PackTensorRtBytecode("partition_0", {"input_0"}, {"hidden", ""},
                                     engine.data(), engine.size(), &head);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();

  auto parsed = ParseTensorRtBytecode(packed->data(), packed->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithTypedHead);
  ASSERT_TRUE(parsed->trtllm_head.has_value());
  EXPECT_EQ(parsed->trtllm_head->weight_format,
            TensorRtLlmHeadWeightFormat::kInt2TfliteRowMajor);
  EXPECT_EQ(std::vector<uint8_t>(parsed->trtllm_head->packed_weights,
                                 parsed->trtllm_head->packed_weights +
                                     parsed->trtllm_head->packed_weights_size),
            weights);
  EXPECT_EQ(std::vector<uint8_t>(parsed->trtllm_head->bf16_scales,
                                 parsed->trtllm_head->bf16_scales +
                                     parsed->trtllm_head->bf16_scales_size),
            scales);
}

TEST(TensorRtBytecodeTest, PackerRejectsUnknownHeadWeightFormat) {
  const std::vector<uint8_t> engine = {1};
  const std::vector<uint8_t> weights(64 * 64 / 4, 0);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0);
  const TensorRtLlmHead head{0,
                             1,
                             64,
                             64,
                             30.0f,
                             static_cast<TensorRtLlmHeadWeightFormat>(99),
                             weights.data(),
                             weights.size(),
                             scales.data(),
                             scales.size()};
  EXPECT_FALSE(PackTensorRtBytecode("partition_0", {}, {"hidden", ""},
                                    engine.data(), engine.size(), &head)
                   .HasValue());
}

TEST(TensorRtBytecodeTest, ParserRejectsUnknownVersionThreeHeadWeightFormat) {
  const auto bytes = MakeHandAuthoredHeadBytecode(
      kTensorRtBytecodeVersionWithTypedHead, /*weight_format=*/99);
  EXPECT_FALSE(ParseTensorRtBytecode(bytes.data(), bytes.size()).HasValue());
}

TEST(TensorRtBytecodeTest, VersionOneRoundTripIsStillSupported) {
  const std::vector<uint8_t> engine = {1, 3, 5, 7};
  auto packed = PackTensorRtBytecode("partition_0", {"input_0"}, {"output_0"},
                                     engine.data(), engine.size());
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();

  auto parsed = ParseTensorRtBytecode(packed->data(), packed->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersion);
  EXPECT_EQ(parsed->function_name, "partition_0");
  EXPECT_EQ(parsed->input_names, std::vector<std::string>({"input_0"}));
  EXPECT_EQ(parsed->output_names, std::vector<std::string>({"output_0"}));
  EXPECT_EQ(std::vector<uint8_t>(parsed->engine_data,
                                 parsed->engine_data + parsed->engine_size),
            engine);
  EXPECT_FALSE(parsed->trtllm_head.has_value());
}

TEST(TensorRtBytecodeTest, SharedWeightBundleSelectsEngineAndWeightViews) {
  std::vector<TensorRtSharedWeight> shared_weights;
  shared_weights.push_back(
      {TensorRtWeightDataType::kFloat, 2, {1, 2, 3, 4, 5, 6, 7, 8}});
  shared_weights.push_back(
      {TensorRtWeightDataType::kInt4, 5, {0x12, 0x34, 0x05}});
  const std::vector<uint8_t> engine_0 = {9, 8, 7};
  const std::vector<uint8_t> engine_1 = {6, 5, 4, 3};

  TensorRtBundleEntry entry_0;
  entry_0.function_name = "partition_0";
  entry_0.input_names = {"input_0"};
  entry_0.output_names = {"output_0"};
  entry_0.engine_data = engine_0.data();
  entry_0.engine_size = engine_0.size();
  entry_0.refit_weights = {{"matrix", 0}};
  TensorRtBundleEntry entry_1;
  entry_1.function_name = "partition_1";
  entry_1.input_names = {"input_1"};
  entry_1.output_names = {"output_1"};
  entry_1.engine_data = engine_1.data();
  entry_1.engine_size = engine_1.size();
  entry_1.refit_weights = {{"matrix_alias", 0}, {"packed", 1}};

  auto packed =
      PackTensorRtSharedWeightBundle(shared_weights, {entry_0, entry_1});
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  EXPECT_FALSE(
      ParseTensorRtBytecode(packed->data(), packed->size()).HasValue());

  auto parsed =
      ParseTensorRtBytecode(packed->data(), packed->size(), "partition_1");
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithSharedWeights);
  EXPECT_EQ(parsed->function_name, "partition_1");
  EXPECT_EQ(parsed->input_names, std::vector<std::string>({"input_1"}));
  EXPECT_EQ(parsed->output_names, std::vector<std::string>({"output_1"}));
  EXPECT_EQ(std::vector<uint8_t>(parsed->engine_data,
                                 parsed->engine_data + parsed->engine_size),
            engine_1);
  ASSERT_EQ(parsed->refit_weights.size(), 2);
  EXPECT_EQ(parsed->refit_weights[0].name, "matrix_alias");
  EXPECT_EQ(parsed->refit_weights[0].data_type, TensorRtWeightDataType::kFloat);
  EXPECT_EQ(parsed->refit_weights[0].count, 2);
  EXPECT_EQ(std::vector<uint8_t>(
                parsed->refit_weights[0].data,
                parsed->refit_weights[0].data + parsed->refit_weights[0].size),
            shared_weights[0].data);
  EXPECT_EQ(parsed->refit_weights[1].name, "packed");
  EXPECT_EQ(parsed->refit_weights[1].data_type, TensorRtWeightDataType::kInt4);
  EXPECT_EQ(parsed->refit_weights[1].count, 5);
  EXPECT_EQ(std::vector<uint8_t>(
                parsed->refit_weights[1].data,
                parsed->refit_weights[1].data + parsed->refit_weights[1].size),
            shared_weights[1].data);
  EXPECT_FALSE(
      ParseTensorRtBytecode(packed->data(), packed->size(), "missing_partition")
          .HasValue());
}

TEST(TensorRtBytecodeTest, SharedWeightBundleRejectsInvalidReferences) {
  std::vector<TensorRtSharedWeight> shared_weights = {
      {TensorRtWeightDataType::kInt8, 1, {7}}};
  const std::vector<uint8_t> engine = {1};
  TensorRtBundleEntry entry;
  entry.function_name = "partition_0";
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.refit_weights = {{"weight", 1}};
  EXPECT_FALSE(
      PackTensorRtSharedWeightBundle(shared_weights, {entry}).HasValue());
}

TEST(TensorRtBytecodeTest, SharedWeightShardKeepsAndRemapsReferencedWeights) {
  std::vector<TensorRtSharedWeight> shared_weights = {
      {TensorRtWeightDataType::kInt8, 2, {1, 2}},
      {TensorRtWeightDataType::kInt8, 3, {3, 4, 5}},
      {TensorRtWeightDataType::kInt4, 5, {0x12, 0x34, 0x05}}};
  const std::vector<uint8_t> engine = {9, 8, 7};
  TensorRtBundleEntry entry;
  entry.function_name = "partition_1";
  entry.input_names = {"input"};
  entry.output_names = {"output"};
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.refit_weights = {{"packed", 2}, {"first", 0}, {"packed_alias", 2}};

  auto shard = PackTensorRtSharedWeightShard(shared_weights, entry);
  ASSERT_TRUE(shard.HasValue()) << shard.Error().Message();
  auto full = PackTensorRtSharedWeightBundle(shared_weights, {entry});
  ASSERT_TRUE(full.HasValue()) << full.Error().Message();
  EXPECT_LT(shard->size(), full->size());

  auto parsed =
      ParseTensorRtBytecode(shard->data(), shard->size(), "partition_1");
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  ASSERT_EQ(parsed->refit_weights.size(), 3);
  EXPECT_EQ(std::vector<uint8_t>(
                parsed->refit_weights[0].data,
                parsed->refit_weights[0].data + parsed->refit_weights[0].size),
            shared_weights[2].data);
  EXPECT_EQ(std::vector<uint8_t>(
                parsed->refit_weights[1].data,
                parsed->refit_weights[1].data + parsed->refit_weights[1].size),
            shared_weights[0].data);
  EXPECT_EQ(parsed->refit_weights[2].data, parsed->refit_weights[0].data);
}

TEST(TensorRtBytecodeTest, SharedWeightShardRejectsInvalidReferences) {
  const std::vector<TensorRtSharedWeight> shared_weights = {
      {TensorRtWeightDataType::kInt8, 1, {7}}};
  const std::vector<uint8_t> engine = {1};
  TensorRtBundleEntry entry;
  entry.function_name = "partition_0";
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.refit_weights = {{"weight", 1}};
  EXPECT_FALSE(PackTensorRtSharedWeightShard(shared_weights, entry).HasValue());
}

// A store with a private run, a segment of two pieces, a gap and a second
// segment, for an engine whose weight data is five granules. The second run
// reads the first four bytes of `run_data`, so it must hold at least four.
TensorRtWeightStore MakeWeightStore(const std::vector<uint8_t>& run_data) {
  constexpr uint64_t kGranule = 2 << 20;
  TensorRtWeightStore store;
  store.source_path = NativeAbsolutePath("/models/gemma.litertlm");
  store.source_size = 1 << 30;
  store.source_identity = {11, 22, 33, 44, 55, 66};
  store.granule = kGranule;
  store.weight_data_size = 5 * kGranule;
  TensorRtWeightSegment first;
  first.holder_name = "weight_holder_0";
  first.size = 2 * kGranule;
  first.payload_offset = kGranule;
  first.key = {0x1111, 0x2222};
  first.pieces = {{4096, 1000, 0}, {8192, 3 << 20, 1024}};
  TensorRtWeightSegment second;
  second.holder_name = "weight_holder_3";
  second.size = kGranule;
  second.payload_offset = 4 * kGranule;
  second.key = {0x3333, 0x4444};
  second.pieces = {{1 << 29, kGranule, 0}};
  store.segments = {first, second};
  store.private_runs = {{128, run_data.data(), run_data.size()},
                        {3 * kGranule + 4096, run_data.data(), 4}};
  return store;
}

#ifdef _WIN32
TEST(TensorRtBytecodeTest, WindowsAbsolutePathsRoundTrip) {
  const std::vector<uint8_t> run_data = {1, 2, 3, 4, 5, 6, 7};
  const std::vector<uint8_t> engine = {9, 8, 7};
  for (const std::string path :
       {"C:/models/gemma.litertlm", R"(\\?\C:\models\gemma.litertlm)",
        "//?/C:/models/gemma.litertlm", R"(\\server\share\gemma.litertlm)"}) {
    auto store = MakeWeightStore(run_data);
    store.source_path = path;
    TensorRtBundleEntry entry;
    entry.function_name = "partition_0";
    entry.input_names = {"input"};
    entry.output_names = {"output"};
    entry.engine_data = engine.data();
    entry.engine_size = engine.size();
    entry.weight_store = &store;
    auto shard = PackTensorRtSharedWeightShard({}, entry);
    ASSERT_TRUE(shard.HasValue()) << shard.Error().Message();
    auto parsed =
        ParseTensorRtBytecode(shard->data(), shard->size(), "partition_0");
    ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
    ASSERT_TRUE(parsed->weight_store.has_value());
    EXPECT_EQ(parsed->weight_store->source_path, path);
    TensorRtAotLocator locator{path, 123, {7, 11}};
    auto packed = PackTensorRtAotLocator(locator);
    ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
    auto restored = TryParseTensorRtAotLocator(packed->data(), packed->size());
    ASSERT_TRUE(restored.HasValue()) << restored.Error().Message();
    ASSERT_TRUE(restored->has_value());
    EXPECT_EQ(restored->value().path, path);
  }
  EXPECT_FALSE(
      PackTensorRtAotLocator({"relative/file.bin", 1, {2, 3}}).HasValue());
  EXPECT_FALSE(
      PackTensorRtAotLocator({"C:relative.bin", 1, {2, 3}}).HasValue());
}
#endif

TEST(TensorRtBytecodeTest, WeightStoreRoundTripsInAShard) {
  const std::vector<uint8_t> run_data = {1, 2, 3, 4, 5, 6, 7};
  const TensorRtWeightStore store = MakeWeightStore(run_data);
  const std::vector<uint8_t> engine = {9, 8, 7};
  TensorRtBundleEntry entry;
  entry.function_name = "partition_0";
  entry.input_names = {"input"};
  entry.output_names = {"output"};
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.weight_store = &store;

  auto shard = PackTensorRtSharedWeightShard({}, entry);
  ASSERT_TRUE(shard.HasValue()) << shard.Error().Message();
  auto parsed =
      ParseTensorRtBytecode(shard->data(), shard->size(), "partition_0");
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithWeightStore);
  EXPECT_EQ(std::vector<uint8_t>(parsed->engine_data,
                                 parsed->engine_data + parsed->engine_size),
            engine);
  ASSERT_TRUE(parsed->weight_store.has_value());
  const TensorRtWeightStore& read = *parsed->weight_store;
  EXPECT_EQ(read.source_path, store.source_path);
  EXPECT_EQ(read.source_size, store.source_size);
  EXPECT_EQ(read.source_identity, store.source_identity);
  EXPECT_EQ(read.granule, store.granule);
  EXPECT_EQ(read.weight_data_size, store.weight_data_size);
  ASSERT_EQ(read.segments.size(), 2);
  for (size_t i = 0; i < read.segments.size(); ++i) {
    EXPECT_EQ(read.segments[i].holder_name, store.segments[i].holder_name);
    EXPECT_EQ(read.segments[i].size, store.segments[i].size);
    EXPECT_EQ(read.segments[i].payload_offset,
              store.segments[i].payload_offset);
    EXPECT_EQ(read.segments[i].key, store.segments[i].key);
    ASSERT_EQ(read.segments[i].pieces.size(), store.segments[i].pieces.size());
    for (size_t j = 0; j < read.segments[i].pieces.size(); ++j) {
      EXPECT_EQ(read.segments[i].pieces[j].source_offset,
                store.segments[i].pieces[j].source_offset);
      EXPECT_EQ(read.segments[i].pieces[j].size,
                store.segments[i].pieces[j].size);
      EXPECT_EQ(read.segments[i].pieces[j].segment_offset,
                store.segments[i].pieces[j].segment_offset);
    }
  }
  ASSERT_EQ(read.private_runs.size(), 2);
  EXPECT_EQ(read.private_runs[0].offset, 128);
  EXPECT_EQ(std::vector<uint8_t>(
                read.private_runs[0].data,
                read.private_runs[0].data + read.private_runs[0].size),
            run_data);
  EXPECT_EQ(read.private_runs[1].offset, store.private_runs[1].offset);
  EXPECT_EQ(read.private_runs[1].size, 4);
  // The run data aliases the bytecode buffer.
  EXPECT_GE(read.private_runs[0].data, shard->data());
  EXPECT_LT(read.private_runs[0].data, shard->data() + shard->size());

  // Every truncation is rejected.
  for (size_t size = shard->size() - 1; size > shard->size() - 64; --size) {
    EXPECT_FALSE(
        ParseTensorRtBytecode(shard->data(), size, "partition_0").HasValue());
  }
}

TEST(TensorRtBytecodeTest, StepFeedRoundTripsInAShardAsVersionEight) {
  const std::vector<uint8_t> run_data = {1, 2, 3, 4};
  const TensorRtWeightStore store = MakeWeightStore(run_data);
  const std::vector<uint8_t> engine = {4, 5};
  // Three rows' FP32 scales as little-endian bytes.
  const std::vector<uint8_t> scales = {0, 0,    0x80, 0x3f, 0,    0,
                                       0, 0x40, 0,    0,    0x40, 0x40};
  TensorRtStepFeed feed;
  feed.embeddings_port = 0;
  feed.positions_port = 1;
  feed.param_port = 2;
  feed.local_mask_port = 3;
  feed.logits_output_port = 1;
  feed.vocab = 3;
  feed.dim = 8;
  feed.ring = 1152;
  feed.window = 1024;
  feed.table_offset = 5591923696ull;
  feed.multiplier = 61.967735f;
  feed.row_scales = scales.data();
  feed.row_scales_size = scales.size();
  feed.per_layer_port = 4;
  feed.per_layer_count = 42;
  feed.per_layer_width = 256;
  // A table of centered INT2 weights.
  feed.table_bits = 2;
  feed.table_zero_point = -0.5f;
  TensorRtBundleEntry entry;
  entry.function_name = "decode";
  entry.input_names = {
      "embeddings",           "positions", "param", "local_mask",
      "per_layer_embeddings", "cache"};
  entry.output_names = {"cache_out", "logits"};
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.weight_store = &store;
  entry.step_feed = &feed;

  auto shard = PackTensorRtSharedWeightShard({}, entry);
  ASSERT_TRUE(shard.HasValue()) << shard.Error().Message();
  auto parsed = ParseTensorRtBytecode(shard->data(), shard->size(), "decode");
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithFeedTableFormat);
  ASSERT_TRUE(parsed->weight_store.has_value());
  ASSERT_TRUE(parsed->step_feed.has_value());
  const TensorRtStepFeed& read = *parsed->step_feed;
  EXPECT_EQ(read.table_bits, 2u);
  EXPECT_EQ(read.table_zero_point, -0.5f);
  EXPECT_EQ(read.per_layer_port, 4u);
  EXPECT_EQ(read.per_layer_count, 42u);
  EXPECT_EQ(read.per_layer_width, 256u);
  EXPECT_EQ(read.embeddings_port, 0u);
  EXPECT_EQ(read.positions_port, 1u);
  EXPECT_EQ(read.param_port, 2u);
  EXPECT_EQ(read.local_mask_port, 3u);
  EXPECT_EQ(read.global_mask_port, kTensorRtStepFeedNoPort);
  EXPECT_EQ(read.logits_output_port, 1u);
  EXPECT_EQ(read.vocab, 3u);
  EXPECT_EQ(read.dim, 8u);
  EXPECT_EQ(read.ring, 1152u);
  EXPECT_EQ(read.window, 1024u);
  EXPECT_EQ(read.table_offset, feed.table_offset);
  EXPECT_EQ(read.multiplier, feed.multiplier);
  EXPECT_EQ(std::vector<uint8_t>(read.row_scales,
                                 read.row_scales + read.row_scales_size),
            scales);
  // The scales alias the bytecode buffer.
  EXPECT_GE(read.row_scales, shard->data());
  EXPECT_LT(read.row_scales, shard->data() + shard->size());
  for (size_t size = shard->size() - 1; size > shard->size() - 48; --size) {
    EXPECT_FALSE(
        ParseTensorRtBytecode(shard->data(), size, "decode").HasValue());
  }

  // An entry without a feed in the same bundle parses with none; an entry
  // without a store stays store-less.
  TensorRtBundleEntry plain;
  plain.function_name = "prefill";
  plain.engine_data = engine.data();
  plain.engine_size = engine.size();
  auto bundle = PackTensorRtSharedWeightBundle({}, {entry, plain});
  ASSERT_TRUE(bundle.HasValue()) << bundle.Error().Message();
  auto second =
      ParseTensorRtBytecode(bundle->data(), bundle->size(), "prefill");
  ASSERT_TRUE(second.HasValue()) << second.Error().Message();
  EXPECT_EQ(second->version, kTensorRtBytecodeVersionWithFeedTableFormat);
  EXPECT_FALSE(second->step_feed.has_value());
  EXPECT_FALSE(second->weight_store.has_value());
}

TEST(TensorRtBytecodeTest, StepFeedWithoutATableRoundTrips) {
  const std::vector<uint8_t> run_data = {1, 2, 3, 4};
  const TensorRtWeightStore store = MakeWeightStore(run_data);
  const std::vector<uint8_t> engine = {4, 5};
  TensorRtStepFeed feed;
  feed.embeddings_port = 0;
  feed.positions_port = 1;
  feed.global_mask_port = 2;
  feed.logits_output_port = 0;
  feed.vocab = 262144;
  feed.dim = 2816;
  feed.table_offset = kTensorRtStepFeedNoTable;
  feed.multiplier = 53.066f;
  TensorRtBundleEntry entry;
  entry.function_name = "decode";
  entry.input_names = {"embeddings", "positions", "mask"};
  entry.output_names = {"logits"};
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.weight_store = &store;
  entry.step_feed = &feed;
  auto shard = PackTensorRtSharedWeightShard({}, entry);
  ASSERT_TRUE(shard.HasValue()) << shard.Error().Message();
  auto parsed = ParseTensorRtBytecode(shard->data(), shard->size(), "decode");
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  ASSERT_TRUE(parsed->step_feed.has_value());
  const TensorRtStepFeed& read = *parsed->step_feed;
  EXPECT_EQ(read.table_offset, kTensorRtStepFeedNoTable);
  EXPECT_EQ(read.row_scales_size, 0u);
  EXPECT_EQ(read.vocab, 262144u);
  EXPECT_EQ(read.dim, 2816u);
  EXPECT_EQ(read.global_mask_port, 2u);
  EXPECT_EQ(read.local_mask_port, kTensorRtStepFeedNoPort);
  EXPECT_EQ(read.ring, 0u);
  EXPECT_EQ(read.multiplier, feed.multiplier);
  EXPECT_EQ(read.per_layer_port, kTensorRtStepFeedNoPort);
  EXPECT_EQ(read.per_layer_count, 0u);
}

TEST(TensorRtBytecodeTest, StepFeedRejectsInvalidRecords) {
  const std::vector<uint8_t> engine = {4, 5};
  const std::vector<uint8_t> scales(8, 0);
  const auto packs = [&](const TensorRtStepFeed& feed) {
    TensorRtBundleEntry entry;
    entry.function_name = "decode";
    entry.input_names = {"embeddings", "positions", "local_mask"};
    entry.output_names = {"logits"};
    entry.engine_data = engine.data();
    entry.engine_size = engine.size();
    entry.step_feed = &feed;
    return PackTensorRtSharedWeightShard({}, entry).HasValue();
  };
  TensorRtStepFeed feed;
  feed.embeddings_port = 0;
  feed.positions_port = 1;
  feed.local_mask_port = 2;
  feed.vocab = 2;
  feed.dim = 4;
  feed.ring = 16;
  feed.window = 8;
  feed.multiplier = 2.0f;
  feed.row_scales = scales.data();
  feed.row_scales_size = scales.size();
  EXPECT_TRUE(packs(feed));
  TensorRtStepFeed bad = feed;
  bad.embeddings_port = kTensorRtStepFeedNoPort;  // the embeddings are required
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.positions_port = 3;  // past the inputs
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.table_offset = kTensorRtStepFeedNoTable;  // no table: no scales either
  EXPECT_FALSE(packs(bad));
  bad.row_scales = nullptr;
  bad.row_scales_size = 0;
  EXPECT_TRUE(packs(bad));
  bad = feed;
  bad.row_scales_size = 0;  // a table in the file needs its scales
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.per_layer_count = 3;  // per-layer dims need their port
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.per_layer_port = 1;  // and the port its dims
  EXPECT_FALSE(packs(bad));
  bad.per_layer_count = 3;
  bad.per_layer_width = 8;
  EXPECT_TRUE(packs(bad));
  bad = feed;
  bad.logits_output_port = 1;  // past the outputs
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.row_scales_size = 4;  // not one scale per row
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.dim = 3;  // nibbles pair up
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.table_bits = 8;  // a table of INT4 or INT2 elements
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.table_bits = 2;
  bad.dim = 6;  // INT2 rows end on a byte
  EXPECT_FALSE(packs(bad));
  bad.dim = 4;
  bad.table_zero_point = -0.5f;
  EXPECT_TRUE(packs(bad));
  bad = feed;
  bad.window = 17;  // within the ring
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.local_mask_port = kTensorRtStepFeedNoPort;  // a ring needs a mask port
  EXPECT_FALSE(packs(bad));
  bad = feed;
  bad.multiplier = 0.0f;
  EXPECT_FALSE(packs(bad));
}

TEST(TensorRtBytecodeTest, BundleWithoutAWeightStoreKeepsVersionFour) {
  const std::vector<TensorRtSharedWeight> shared_weights = {
      {TensorRtWeightDataType::kInt8, 1, {7}}};
  const std::vector<uint8_t> engine = {1};
  TensorRtBundleEntry entry;
  entry.function_name = "partition_0";
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.refit_weights = {{"weight", 0}};
  auto shard = PackTensorRtSharedWeightShard(shared_weights, entry);
  ASSERT_TRUE(shard.HasValue()) << shard.Error().Message();
  auto parsed =
      ParseTensorRtBytecode(shard->data(), shard->size(), "partition_0");
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithSharedWeights);
  EXPECT_FALSE(parsed->weight_store.has_value());
}

TEST(TensorRtBytecodeTest, WeightStoreAndStoreLessEnginesShareABundle) {
  const std::vector<uint8_t> run_data = {1, 2, 3, 4};
  const TensorRtWeightStore store = MakeWeightStore(run_data);
  const std::vector<TensorRtSharedWeight> shared_weights = {
      {TensorRtWeightDataType::kInt8, 1, {7}}};
  const std::vector<uint8_t> engine = {1, 2};
  TensorRtBundleEntry with_store;
  with_store.function_name = "partition_0";
  with_store.engine_data = engine.data();
  with_store.engine_size = engine.size();
  with_store.weight_store = &store;
  TensorRtBundleEntry without_store;
  without_store.function_name = "partition_1";
  without_store.engine_data = engine.data();
  without_store.engine_size = engine.size();
  without_store.refit_weights = {{"weight", 0}};
  auto bundle = PackTensorRtSharedWeightBundle(shared_weights,
                                               {with_store, without_store});
  ASSERT_TRUE(bundle.HasValue()) << bundle.Error().Message();
  auto first =
      ParseTensorRtBytecode(bundle->data(), bundle->size(), "partition_0");
  ASSERT_TRUE(first.HasValue()) << first.Error().Message();
  EXPECT_TRUE(first->weight_store.has_value());
  EXPECT_TRUE(first->refit_weights.empty());
  auto second =
      ParseTensorRtBytecode(bundle->data(), bundle->size(), "partition_1");
  ASSERT_TRUE(second.HasValue()) << second.Error().Message();
  EXPECT_FALSE(second->weight_store.has_value());
  EXPECT_EQ(second->refit_weights.size(), 1);
}

TEST(TensorRtBytecodeTest, WeightStoreRejectsInvalidLayouts) {
  const std::vector<uint8_t> run_data = {1, 2, 3, 4, 5, 6, 7};
  const std::vector<uint8_t> engine = {1};
  const auto packs = [&](const TensorRtWeightStore& store) {
    TensorRtBundleEntry entry;
    entry.function_name = "partition_0";
    entry.engine_data = engine.data();
    entry.engine_size = engine.size();
    entry.weight_store = &store;
    return PackTensorRtSharedWeightShard({}, entry).HasValue();
  };
  EXPECT_TRUE(packs(MakeWeightStore(run_data)));
  {
    auto store = MakeWeightStore(run_data);
    store.source_path = "relative.litertlm";
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.granule = 3 << 20;  // not a power of two
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[0].payload_offset += 4096;  // not on a granule boundary
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[1].payload_offset = 2 * store.granule;  // overlaps the first
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[1].size = 2 * store.granule;  // past the weight data
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[1].holder_name = store.segments[0].holder_name;
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[0].pieces[1].segment_offset = 500;  // overlaps the first
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[0].pieces[1].size = store.segments[0].size;  // past the end
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments[0].pieces[0].source_offset = store.source_size;
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.private_runs[1].offset = store.granule + 16;  // inside a segment
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.private_runs[1].offset = 130;  // overlaps the first run
    EXPECT_FALSE(packs(store));
  }
  {
    auto store = MakeWeightStore(run_data);
    store.segments.clear();
    EXPECT_FALSE(packs(store));
  }
}

TEST(TensorRtBytecodeTest, SharedWeightBundleRejectsOverflowingInt4Count) {
  std::vector<TensorRtSharedWeight> shared_weights = {
      {TensorRtWeightDataType::kInt4,
       std::numeric_limits<uint64_t>::max(),
       {}}};
  const std::vector<uint8_t> engine = {1};
  TensorRtBundleEntry entry;
  entry.function_name = "partition_0";
  entry.engine_data = engine.data();
  entry.engine_size = engine.size();
  entry.refit_weights = {{"weight", 0}};
  EXPECT_FALSE(
      PackTensorRtSharedWeightBundle(shared_weights, {entry}).HasValue());
}

TEST(TensorRtBytecodeTest, AotLocatorRoundTrips) {
  const std::vector<uint8_t> artifact = {1, 3, 5, 7, 9};
  TensorRtAotLocator locator{
      NativeAbsolutePath("/tmp/tensorrt/artifact.trt_aot"), artifact.size(),
      FingerprintTensorRtArtifact(artifact.data(), artifact.size()),
      TensorRtAotFileIdentity{/*device=*/3,
                              /*inode=*/5,
                              /*mtime_seconds=*/7,
                              /*mtime_nanoseconds=*/11,
                              /*ctime_seconds=*/13,
                              /*ctime_nanoseconds=*/17}};
  auto packed = PackTensorRtAotLocator(locator);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  ASSERT_LT(packed->size(), 128);

  auto parsed = TryParseTensorRtAotLocator(packed->data(), packed->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  ASSERT_TRUE(parsed->has_value());
  EXPECT_EQ(parsed->value().path, locator.path);
  EXPECT_EQ(parsed->value().artifact_size, locator.artifact_size);
  EXPECT_EQ(parsed->value().fingerprint, locator.fingerprint);
  EXPECT_EQ(parsed->value().file_identity, locator.file_identity);
  EXPECT_EQ(parsed->value().version, kTensorRtAotLocatorVersion);
}

TEST(TensorRtBytecodeTest, LegacyAotLocatorStillParsesWithoutFileIdentity) {
  constexpr uint32_t kAotLocatorMagic = 0x414e524c;
  const std::string path = NativeAbsolutePath("/tmp/legacy.trt_aot");
  std::vector<uint8_t> packed;
  AppendLe32(packed, kAotLocatorMagic);
  AppendLe32(packed, 1);  // Legacy locator version.
  AppendLe64(packed, 123);
  AppendLe64(packed, 7);
  AppendLe64(packed, 11);
  AppendFixedString(packed, path);

  auto parsed = TryParseTensorRtAotLocator(packed.data(), packed.size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  ASSERT_TRUE(parsed->has_value());
  EXPECT_EQ(parsed->value().path, path);
  EXPECT_EQ(parsed->value().artifact_size, 123);
  EXPECT_EQ(parsed->value().fingerprint, (TensorRtArtifactFingerprint{7, 11}));
  EXPECT_FALSE(parsed->value().file_identity.has_value());
  EXPECT_EQ(parsed->value().version, 1);
}

TEST(TensorRtBytecodeTest, AotFingerprintIsChunkComposable) {
  std::vector<uint8_t> bytes(kTensorRtAotFingerprintChunkBytes + 17);
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>(i * 31);
  }
  TensorRtAotFingerprintBuilder builder;
  builder.Add(bytes.data(), kTensorRtAotFingerprintChunkBytes);
  builder.Add(bytes.data() + kTensorRtAotFingerprintChunkBytes, 17);
  EXPECT_EQ(builder.Finish(),
            FingerprintTensorRtAotArtifact(bytes.data(), bytes.size()));
  bytes.back() ^= 1;
  EXPECT_FALSE(builder.Finish() ==
               FingerprintTensorRtAotArtifact(bytes.data(), bytes.size()));
}

TEST(TensorRtBytecodeTest, OrdinaryBytecodeIsNotAnAotLocator) {
  const std::vector<uint8_t> engine = {1};
  auto packed = PackTensorRtBytecode("partition_0", {}, {"output"},
                                     engine.data(), engine.size());
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  auto parsed = TryParseTensorRtAotLocator(packed->data(), packed->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_FALSE(parsed->has_value());
}

TEST(TensorRtBytecodeTest, AotLocatorRejectsRelativeAndTruncatedData) {
  TensorRtAotLocator relative{"artifact.trt_aot", 1, {2, 3}};
  EXPECT_FALSE(PackTensorRtAotLocator(relative).HasValue());

  TensorRtAotLocator locator{
      NativeAbsolutePath("/tmp/artifact.trt_aot"), 1, {2, 3}};
  auto packed = PackTensorRtAotLocator(locator);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  packed->pop_back();
  EXPECT_FALSE(
      TryParseTensorRtAotLocator(packed->data(), packed->size()).HasValue());
}

// A locator handed to LiteRT is padded to a multiple of the alignment, so
// what LiteRT writes behind it does not move with the length of the path;
// it reads back as the locator it was, as an unpadded one of an earlier
// build or of the index does, and anything else behind a locator is an
// error.
TEST(TensorRtBytecodeTest, AotLocatorPaddingHidesThePathLength) {
  std::vector<size_t> padded_sizes;
  for (const char* path :
       {"/tmp/cache/artifact.trt_aot", "/tmp/cache1/artifact.trt_aot",
        "/tmp/cache12/artifact.trt_aot"}) {
    SCOPED_TRACE(path);
    const TensorRtAotLocator locator{
        NativeAbsolutePath(path),
        5,
        {2, 3},
        TensorRtAotFileIdentity{3, 5, 7, 11, 13, 17}};
    auto packed = PackTensorRtAotLocator(locator);
    ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
    std::vector<uint8_t> padded = *packed;
    PadTensorRtAotLocator(padded);
    EXPECT_EQ(padded.size() % kTensorRtAotLocatorAlignment, 0u);
    EXPECT_GE(padded.size(), packed->size());
    EXPECT_LT(padded.size() - packed->size(), kTensorRtAotLocatorAlignment);
    EXPECT_TRUE(std::equal(packed->begin(), packed->end(), padded.begin()));
    padded_sizes.push_back(padded.size());
    for (const std::vector<uint8_t>* bytes : {&*packed, &padded}) {
      auto parsed = TryParseTensorRtAotLocator(bytes->data(), bytes->size());
      ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
      ASSERT_TRUE(parsed->has_value());
      EXPECT_EQ(parsed->value().path, locator.path);
      EXPECT_EQ(parsed->value().artifact_size, locator.artifact_size);
      EXPECT_EQ(parsed->value().fingerprint, locator.fingerprint);
      EXPECT_EQ(parsed->value().file_identity, locator.file_identity);
    }
    // Padding it again changes nothing.
    std::vector<uint8_t> again = padded;
    PadTensorRtAotLocator(again);
    EXPECT_EQ(again, padded);
    // A whole alignment of zeros, or anything but zeros, is not padding.
    std::vector<uint8_t> too_long = *packed;
    too_long.resize(packed->size() + kTensorRtAotLocatorAlignment, 0);
    EXPECT_FALSE(TryParseTensorRtAotLocator(too_long.data(), too_long.size())
                     .HasValue());
    if (padded.size() > packed->size()) {
      std::vector<uint8_t> garbage = padded;
      garbage.back() = 1;
      EXPECT_FALSE(TryParseTensorRtAotLocator(garbage.data(), garbage.size())
                       .HasValue());
    }
  }
  // Paths one character apart give locators of the same length, or of
  // lengths a whole alignment apart.
  for (size_t i = 1; i < padded_sizes.size(); ++i) {
    EXPECT_EQ(
        (padded_sizes[i] - padded_sizes[0]) % kTensorRtAotLocatorAlignment, 0u);
  }
}

TEST(TensorRtBytecodeTest, ArtifactFingerprintDependsOnAllBytes) {
  const std::vector<uint8_t> first = {1, 2, 3, 4};
  const std::vector<uint8_t> second = {1, 2, 3, 5};
  EXPECT_EQ(FingerprintTensorRtArtifact(first.data(), first.size()),
            FingerprintTensorRtArtifact(first.data(), first.size()));
  EXPECT_FALSE(FingerprintTensorRtArtifact(first.data(), first.size()) ==
               FingerprintTensorRtArtifact(second.data(), second.size()));
}

TEST(TensorRtBytecodeTest, AotManifestRoundTrips) {
  TensorRtAotLocator locator{
      NativeAbsolutePath("/tmp/artifact.trt_aot"), 123, {7, 11}};
  auto packed_locator = PackTensorRtAotLocator(locator);
  ASSERT_TRUE(packed_locator.HasValue()) << packed_locator.Error().Message();
  TensorRtAotManifest manifest{
      {13, 17}, {*packed_locator}, {"partition_0", "partition_1"}, {0, 0}};
  auto packed = PackTensorRtAotManifest(manifest);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  auto parsed = ParseTensorRtAotManifest(packed->data(), packed->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->cache_key, manifest.cache_key);
  EXPECT_EQ(parsed->locators, manifest.locators);
  EXPECT_EQ(parsed->call_infos, manifest.call_infos);
  EXPECT_EQ(parsed->bytecode_indices, manifest.bytecode_indices);
}

TEST(TensorRtBytecodeTest, AotManifestRejectsInvalidIndexAndTruncation) {
  TensorRtAotLocator locator{
      NativeAbsolutePath("/tmp/artifact.trt_aot"), 123, {7, 11}};
  auto packed_locator = PackTensorRtAotLocator(locator);
  ASSERT_TRUE(packed_locator.HasValue()) << packed_locator.Error().Message();
  TensorRtAotManifest invalid{
      {13, 17}, {*packed_locator}, {"partition_0"}, {1}};
  EXPECT_FALSE(PackTensorRtAotManifest(invalid).HasValue());

  invalid.bytecode_indices[0] = 0;
  auto packed = PackTensorRtAotManifest(invalid);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  packed->pop_back();
  EXPECT_FALSE(
      ParseTensorRtAotManifest(packed->data(), packed->size()).HasValue());
}

TEST(TensorRtBytecodeTest, VersionTwoRoundTripsTensorRtLlmHeadViews) {
  const std::vector<uint8_t> engine = {2, 4, 6, 8};
  const std::vector<uint8_t> weights(64 * 64 / 2, 0x87);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0x3f);
  const TensorRtLlmHead head{
      /*hidden_output_port=*/0,
      /*logits_output_port=*/1,
      /*k=*/64,
      /*n=*/64,
      /*soft_cap=*/30.0f,
      /*weight_format=*/
      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved,
      /*packed_weights=*/weights.data(),
      /*packed_weights_size=*/weights.size(),
      /*bf16_scales=*/scales.data(),
      /*bf16_scales_size=*/scales.size(),
  };
  auto packed = PackTensorRtBytecode("partition_0", {"input_0"}, {"hidden", ""},
                                     engine.data(), engine.size(), &head);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();

  auto parsed = ParseTensorRtBytecode(packed->data(), packed->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithTrtLlmHead);
  ASSERT_TRUE(parsed->trtllm_head.has_value());
  EXPECT_EQ(parsed->trtllm_head->hidden_output_port, 0);
  EXPECT_EQ(parsed->trtllm_head->logits_output_port, 1);
  EXPECT_EQ(parsed->trtllm_head->k, 64);
  EXPECT_EQ(parsed->trtllm_head->n, 64);
  EXPECT_FLOAT_EQ(parsed->trtllm_head->soft_cap, 30.0f);
  EXPECT_EQ(parsed->trtllm_head->weight_format,
            TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved);
  EXPECT_EQ(std::vector<uint8_t>(parsed->trtllm_head->packed_weights,
                                 parsed->trtllm_head->packed_weights +
                                     parsed->trtllm_head->packed_weights_size),
            weights);
  EXPECT_EQ(std::vector<uint8_t>(parsed->trtllm_head->bf16_scales,
                                 parsed->trtllm_head->bf16_scales +
                                     parsed->trtllm_head->bf16_scales_size),
            scales);
}

TEST(TensorRtBytecodeTest, ParsesFixedLegacyVersionTwoWireFormat) {
  const auto bytes = MakeHandAuthoredHeadBytecode(
      kTensorRtBytecodeVersionWithTrtLlmHead,
      static_cast<uint32_t>(
          TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved));
  auto parsed = ParseTensorRtBytecode(bytes.data(), bytes.size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithTrtLlmHead);
  EXPECT_EQ(parsed->function_name, "partition_0");
  EXPECT_EQ(parsed->output_names, std::vector<std::string>({"hidden", ""}));
  ASSERT_TRUE(parsed->trtllm_head.has_value());
  EXPECT_EQ(parsed->trtllm_head->weight_format,
            TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved);
  EXPECT_EQ(parsed->trtllm_head->packed_weights_size, 64 * 64 / 2);
  EXPECT_EQ(parsed->trtllm_head->bf16_scales_size, 64 * sizeof(uint16_t));
  EXPECT_EQ(parsed->trtllm_head->packed_weights[0], 0x87);
  EXPECT_EQ(parsed->trtllm_head->bf16_scales[0], 0x3f);
}

TEST(TensorRtBytecodeTest, VersionTwoRequiresEmptyLogitsBinding) {
  const std::vector<uint8_t> engine = {1};
  const std::vector<uint8_t> weights(64 * 64 / 2, 0);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0);
  const TensorRtLlmHead head{
      0,
      1,
      64,
      64,
      30.0f,
      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved,
      weights.data(),
      weights.size(),
      scales.data(),
      scales.size()};

  auto packed = PackTensorRtBytecode("partition_0", {}, {"hidden", "logits"},
                                     engine.data(), engine.size(), &head);
  EXPECT_FALSE(packed.HasValue());
}

TEST(TensorRtBytecodeTest, VersionTwoRejectsTruncatedScalePayload) {
  const std::vector<uint8_t> engine = {1};
  const std::vector<uint8_t> weights(64 * 64 / 2, 0);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0);
  const TensorRtLlmHead head{
      0,
      1,
      64,
      64,
      30.0f,
      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved,
      weights.data(),
      weights.size(),
      scales.data(),
      scales.size()};
  auto packed = PackTensorRtBytecode("partition_0", {}, {"hidden", ""},
                                     engine.data(), engine.size(), &head);
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  packed->pop_back();

  EXPECT_FALSE(
      ParseTensorRtBytecode(packed->data(), packed->size()).HasValue());
}

TEST(TensorRtBytecodeTest, VersionTwoRejectsInvalidMetadata) {
  const std::vector<uint8_t> engine = {1};
  const std::vector<uint8_t> weights(64 * 64 / 2, 0);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0);

  TensorRtLlmHead invalid_ports{
      0,
      0,
      64,
      64,
      30.0f,
      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved,
      weights.data(),
      weights.size(),
      scales.data(),
      scales.size()};
  EXPECT_FALSE(PackTensorRtBytecode("partition_0", {}, {"hidden", ""},
                                    engine.data(), engine.size(),
                                    &invalid_ports)
                   .HasValue());

  TensorRtLlmHead invalid_cap{
      0,
      1,
      64,
      64,
      NAN,
      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved,
      weights.data(),
      weights.size(),
      scales.data(),
      scales.size()};
  EXPECT_FALSE(PackTensorRtBytecode("partition_0", {}, {"hidden", ""},
                                    engine.data(), engine.size(), &invalid_cap)
                   .HasValue());

  TensorRtLlmHead invalid_weight_size{
      0,
      1,
      64,
      64,
      30.0f,
      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved,
      weights.data(),
      weights.size() - 1,
      scales.data(),
      scales.size()};
  EXPECT_FALSE(PackTensorRtBytecode("partition_0", {}, {"hidden", ""},
                                    engine.data(), engine.size(),
                                    &invalid_weight_size)
                   .HasValue());
}

TEST(TensorRtBytecodeTest, RejectsUnexpectedTrailingData) {
  const std::vector<uint8_t> engine = {1};
  auto packed = PackTensorRtBytecode("partition_0", {}, {"output"},
                                     engine.data(), engine.size());
  ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
  packed->push_back(0);
  EXPECT_FALSE(
      ParseTensorRtBytecode(packed->data(), packed->size()).HasValue());
}

TEST(TensorRtBytecodeTest, RejectsImpossibleStringCountBeforeAllocation) {
  std::vector<uint8_t> bytes;
  AppendLe32(bytes, 0x4e52544c);
  AppendLe32(bytes, kTensorRtBytecodeVersion);
  AppendFixedString(bytes, "partition_0");
  AppendLe32(bytes, std::numeric_limits<uint32_t>::max());
  EXPECT_FALSE(ParseTensorRtBytecode(bytes.data(), bytes.size()).HasValue());
}

TEST(TensorRtBytecodeTest, PlanFlagsRoundTripAndValidation) {
  const std::vector<uint8_t> engine = {0x11, 0x22, 0x33, 0x44, 0x55};

  // Default (flags == 0) stays version 1 and ShareProcessArena() is false.
  auto unflagged = PackTensorRtBytecode("part_0", {"in0"}, {"out0"},
                                        engine.data(), engine.size());
  ASSERT_TRUE(unflagged.HasValue()) << unflagged.Error().Message();
  auto parsed_unflagged =
      ParseTensorRtBytecode(unflagged->data(), unflagged->size());
  ASSERT_TRUE(parsed_unflagged.HasValue())
      << parsed_unflagged.Error().Message();
  EXPECT_EQ(parsed_unflagged->version, kTensorRtBytecodeVersion);
  EXPECT_EQ(parsed_unflagged->flags, 0u);
  EXPECT_FALSE(parsed_unflagged->ShareProcessArena());

  // Share-process-arena flag emits version 9 and round-trips cleanly.
  auto flagged = PackTensorRtBytecode(
      "part_0", {"in0", "in1"}, {"out0"}, engine.data(), engine.size(),
      /*trtllm_head=*/nullptr, kTensorRtBytecodeFlagShareProcessArena);
  ASSERT_TRUE(flagged.HasValue()) << flagged.Error().Message();
  EXPECT_EQ(flagged->size(), unflagged->size() + sizeof(uint32_t) +
                                 sizeof(uint32_t) + 3);
  auto parsed = ParseTensorRtBytecode(flagged->data(), flagged->size());
  ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
  EXPECT_EQ(parsed->version, kTensorRtBytecodeVersionWithFlags);
  EXPECT_EQ(parsed->function_name, "part_0");
  EXPECT_EQ(parsed->input_names, (std::vector<std::string>{"in0", "in1"}));
  EXPECT_EQ(parsed->output_names, (std::vector<std::string>{"out0"}));
  EXPECT_EQ(parsed->engine_size, engine.size());
  EXPECT_EQ(std::vector<uint8_t>(parsed->engine_data,
                                 parsed->engine_data + parsed->engine_size),
            engine);
  EXPECT_EQ(parsed->flags, kTensorRtBytecodeFlagShareProcessArena);
  EXPECT_TRUE(parsed->ShareProcessArena());

  // Reject unknown flag bits on pack and parse.
  EXPECT_FALSE(PackTensorRtBytecode("part_0", {"in0"}, {"out0"}, engine.data(),
                                    engine.size(), nullptr, 1u << 1)
                   .HasValue());
  {
    std::vector<uint8_t> corrupt = *flagged;
    corrupt[corrupt.size() - 4] = 0x02;
    EXPECT_FALSE(
        ParseTensorRtBytecode(corrupt.data(), corrupt.size()).HasValue());
  }

  // Reject truncated version 9 (missing flags word) and trailing garbage.
  {
    std::vector<uint8_t> truncated(flagged->begin(),
                                   flagged->end() - sizeof(uint32_t));
    EXPECT_FALSE(
        ParseTensorRtBytecode(truncated.data(), truncated.size()).HasValue());
  }
  {
    std::vector<uint8_t> trailing = *flagged;
    trailing.push_back(0);
    EXPECT_FALSE(
        ParseTensorRtBytecode(trailing.data(), trailing.size()).HasValue());
  }

  // Reject combining flags with an external LLM head.
  const std::vector<uint8_t> weights(64 * 64 / 4, 0x93);
  const std::vector<uint8_t> scales(64 * sizeof(uint16_t), 0x3f);
  const TensorRtLlmHead head{
      0,
      1,
      64,
      64,
      30.0f,
      TensorRtLlmHeadWeightFormat::kInt2TfliteRowMajor,
      weights.data(),
      weights.size(),
      scales.data(),
      scales.size(),
  };
  EXPECT_FALSE(PackTensorRtBytecode("part_0", {}, {"hidden", ""}, engine.data(),
                                    engine.size(), &head,
                                    kTensorRtBytecodeFlagShareProcessArena)
                   .HasValue());
}

}  // namespace
}  // namespace litert::nvidia
