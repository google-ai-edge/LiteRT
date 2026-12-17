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

#include "tensor/models/common/tensor_api_decoder.h"

#include <sys/stat.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

class FakeDecoder : public TensorApiDecoder {
 public:
  explicit FakeDecoder(const DecoderOptions& options) {
    info_.model_type = "fake";
    info_.vocab_size = 4;
    info_.max_seq_len = options.max_seq_len;
  }

  const DecoderInfo& info() const override { return info_; }
  int position() const override { return position_; }
  absl::StatusOr<std::vector<float>> Append(
      absl::Span<const int> tokens) override {
    position_ += static_cast<int>(tokens.size());
    return std::vector<float>(info_.vocab_size, 0.0f);
  }
  absl::Status Truncate(int position) override {
    position_ = position;
    return absl::OkStatus();
  }
  absl::Status Warmup() override { return absl::OkStatus(); }
  bool IsEndOfTurn(int token) const override { return token == 3; }

 private:
  DecoderInfo info_;
  int position_ = 0;
};

DecoderFactory FakeFactory() {
  return [](const DecoderOptions& options)
             -> absl::StatusOr<std::unique_ptr<TensorApiDecoder>> {
    return std::make_unique<FakeDecoder>(options);
  };
}

// Writes `json` as `config.json` into a fresh directory under the test's
// temporary directory and returns the directory.
std::string WriteConfig(absl::string_view name, absl::string_view json) {
  const std::string dir = absl::StrCat(::testing::TempDir(), "/", name);
  mkdir(dir.c_str(), 0755);
  std::ofstream(absl::StrCat(dir, "/config.json")) << json;
  return dir;
}

TEST(DecoderRegistryTest, TryRegisterRejectsDuplicatesAndEmptyArguments) {
  DecoderRegistry registry;
  ASSERT_OK(registry.TryRegister("fake", FakeFactory()));
  EXPECT_TRUE(registry.IsRegistered("fake"));
  EXPECT_THAT(registry.TryRegister("fake", FakeFactory()),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_THAT(registry.TryRegister("", FakeFactory()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(registry.TryRegister("other", nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(registry.IsRegistered("other"));

  // Static registration replaces an existing factory.
  registry.Register("fake", FakeFactory());
  EXPECT_THAT(registry.ModelTypes(), ElementsAre("fake"));
}

TEST(DecoderRegistryTest, CreatesRegisteredDecodersAndListsTypesOnMiss) {
  DecoderRegistry registry;
  registry.Register("zeta", FakeFactory());
  registry.Register("alpha", FakeFactory());
  EXPECT_THAT(registry.ModelTypes(), ElementsAre("alpha", "zeta"));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TensorApiDecoder> decoder,
                       registry.Create("alpha", {.max_seq_len = 16}));
  EXPECT_EQ(decoder->info().max_seq_len, 16);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                       decoder->Append({1, 2}));
  EXPECT_EQ(logits.size(), 4u);
  EXPECT_EQ(decoder->position(), 2);

  EXPECT_THAT(
      registry.Create("missing", {}),
      StatusIs(absl::StatusCode::kNotFound, HasSubstr("[alpha, zeta]")));
  ASSERT_OK(registry.Unregister("zeta"));
  EXPECT_FALSE(registry.IsRegistered("zeta"));
  EXPECT_THAT(registry.Unregister("zeta"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ReadModelTypeTest, ReadsTheRootOrTheTextConfigModelType) {
  EXPECT_THAT(ReadModelType(WriteConfig(
                  "root", R"({"model_type": "lfm2", "vocab_size": 4})")),
              IsOkAndHolds("lfm2"));
  EXPECT_THAT(
      ReadModelType(WriteConfig(
          "nested", R"({"text_config": {"model_type": "qwen3_5_text"}})")),
      IsOkAndHolds("qwen3_5_text"));
  EXPECT_THAT(ReadModelType(WriteConfig("both", R"({"model_type": "qwen3_5",
                              "text_config": {"model_type": "qwen3_5_text"}})")),
              IsOkAndHolds("qwen3_5"));
  EXPECT_THAT(ReadModelType(WriteConfig("none", R"({"vocab_size": 4})")),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ReadModelType(WriteConfig("not_an_object", "[1, 2]")),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ReadModelType(absl::StrCat(::testing::TempDir(), "/does_not_exist")),
      StatusIs(absl::StatusCode::kNotFound));
}

TEST(DecoderOptionsTest, MapsToRuntimeOptions) {
  static constexpr char kFakeTflite[] = "TFL3dummy";
  const DecoderOptions options{
      .model_dir = "/models/m",
      .gguf_path = "/models/m/weights.gguf",
      .tflite_models = {.prefill_decode = kFakeTflite,
                        .is_file_backed_mmap = true},
      .max_seq_len = 64,
      .prefill_buckets = {8, 32},
      .weight_quantization = WeightQuantization::kQ4_0,
      .quantize_tied_head = true,
      .head_weight_quantization = WeightQuantization::kInt8Channel,
      .ple_weight_quantization = WeightQuantization::kInt8Channel,
      .q4_block_size = 64,
      .moe_q4_block_size = 128,
      .load_tokenizer = true,
      .weight_cache_path = "/cache/m.xnwc",
      .weight_cache_model_token = "token-1",
  };
  const RuntimeOptions runtime = options.ToRuntimeOptions();
  EXPECT_EQ(runtime.weight_cache_path, "/cache/m.xnwc");
  EXPECT_EQ(runtime.weight_cache_model_token, "token-1");
  EXPECT_EQ(runtime.model_dir, "/models/m");
  EXPECT_EQ(runtime.gguf_path, "/models/m/weights.gguf");
  EXPECT_EQ(runtime.tflite_models.prefill_decode, kFakeTflite);
  EXPECT_TRUE(runtime.tflite_models.is_file_backed_mmap);
  EXPECT_EQ(runtime.max_seq_len, 64);
  EXPECT_THAT(runtime.prefill_buckets, ElementsAre(8, 32));
  EXPECT_EQ(runtime.weight_quantization, WeightQuantization::kQ4_0);
  EXPECT_TRUE(runtime.quantize_tied_head);
  EXPECT_EQ(runtime.head_weight_quantization, WeightQuantization::kInt8Channel);
  EXPECT_EQ(runtime.ple_weight_quantization, WeightQuantization::kInt8Channel);
  EXPECT_EQ(runtime.q4_block_size, 64);
  EXPECT_EQ(runtime.moe_q4_block_size, 128);
  EXPECT_TRUE(runtime.load_tokenizer);
  const RuntimeOptions defaults = DecoderOptions{}.ToRuntimeOptions();
  EXPECT_FALSE(defaults.load_tokenizer);
  EXPECT_EQ(defaults.head_weight_quantization, std::nullopt);
  EXPECT_EQ(defaults.ple_weight_quantization, std::nullopt);
  EXPECT_EQ(defaults.q4_block_size, 0);
  EXPECT_EQ(defaults.moe_q4_block_size, 0);

  EXPECT_EQ(DecoderHardwareName(DecoderHardware::kCpu), "cpu");
  EXPECT_EQ(DecoderHardwareName(DecoderHardware::kGpu), "gpu");
}

TEST(DecoderOptionsTest, ValidatesQ4BlockSizes) {
  DecoderRegistry registry;
  registry.Register("fake", FakeFactory());

  for (const int valid : {0, 32, 64, 128, 256}) {
    const DecoderOptions options{.q4_block_size = valid,
                                 .moe_q4_block_size = valid};
    EXPECT_OK(ValidateDecoderOptions(options));
    EXPECT_OK(registry.Create("fake", options));
  }

  for (const int invalid : {-1, 16, 48, 512}) {
    EXPECT_THAT(ValidateDecoderOptions({.q4_block_size = invalid}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("q4_block_size")));
    EXPECT_THAT(registry.Create("fake", {.q4_block_size = invalid}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("q4_block_size")));
    EXPECT_THAT(ValidateDecoderOptions({.moe_q4_block_size = invalid}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("moe_q4_block_size")));
    EXPECT_THAT(registry.Create("fake", {.moe_q4_block_size = invalid}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("moe_q4_block_size")));
  }
}

TEST(DecoderOptionsTest, DefaultPrefillBucketsFitTheSequence) {
  constexpr int kDefaults[] = {256, 64, 16};
  EXPECT_THAT(WithDefaultPrefillBuckets({.max_seq_len = 100}, kDefaults)
                  .prefill_buckets,
              ElementsAre(64, 16));
  EXPECT_THAT(WithDefaultPrefillBuckets({.max_seq_len = 256}, kDefaults)
                  .prefill_buckets,
              ElementsAre(256, 64, 16));
  // Buckets that the options set stay.
  EXPECT_THAT(WithDefaultPrefillBuckets(
                  {.max_seq_len = 256, .prefill_buckets = {32}}, kDefaults)
                  .prefill_buckets,
              ElementsAre(32));
}

TEST(CpuDefaultsTest, SelectAppleCpuThreadsCountsNonEfficiencyPerfLevels) {
  // Apple M5 Max: 6 Super + 12 Performance -> clamped to 16.
  EXPECT_EQ(decoder_internal::SelectAppleCpuThreads(6, "Performance", 12), 16);
  // Apple M4 Max: 12 Performance + 4 Efficiency -> 12.
  EXPECT_EQ(decoder_internal::SelectAppleCpuThreads(12, "Efficiency", 4), 12);
  // iPhone Pro: 2 Performance + 4 Efficiency -> 2.
  EXPECT_EQ(decoder_internal::SelectAppleCpuThreads(2, "Efficiency", 4), 2);
  // Apple Ultra: 24 Performance + 8 Efficiency -> clamped to 16.
  EXPECT_EQ(decoder_internal::SelectAppleCpuThreads(24, "Efficiency", 8), 16);
  // Missing perflevel1 name leaves perflevel0 unchanged.
  EXPECT_EQ(decoder_internal::SelectAppleCpuThreads(8, "", 4), 8);
  // Invalid perflevel0 falls back (returns 0).
  EXPECT_EQ(decoder_internal::SelectAppleCpuThreads(0, "Performance", 12), 0);
}

TEST(CpuDefaultsTest, SelectCpuDecodeThreadsMatchesPlatformTargets) {
  // macOS SME2: 3 decode threads for int4_channel, 4 otherwise.
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                16, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/18),
            3);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                16, WeightQuantization::kQ4_0, /*is_apple=*/true,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/18),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                16, WeightQuantization::kNone, /*is_apple=*/true,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/18),
            4);
  // macOS non-SME2: cap at 4; 4-core Mac reuses primary pool (0).
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                12, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/16),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                4, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/8),
            0);
  // iOS (2P+4E iPhone): bump 1-token decode to 4 threads (from 2 or 6 prefill);
  // 4P iPad reuses 4 (0).
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                2, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/true, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/6),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                6, WeightQuantization::kQ4_0, /*is_apple=*/true,
                /*is_ios=*/true, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/6),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                2, WeightQuantization::kMixedQ2Q4Channel, /*is_apple=*/true,
                /*is_ios=*/true, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/6),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                4, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/true, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/10),
            0);
  // Explicit single-threaded callers stay single-threaded even on iOS.
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                1, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/true, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/6),
            0);
  // Android: cap at 6 (8->6, 6->0, 4->0).
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                8, WeightQuantization::kMixedQ2Q4Channel, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/true, /*has_arm_sme2=*/true,
                /*total_cpus=*/8),
            6);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                6, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/true, /*has_arm_sme2=*/false,
                /*total_cpus=*/8),
            0);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                4, WeightQuantization::kMixedQ2Q4Channel, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/true, /*has_arm_sme2=*/false,
                /*total_cpus=*/8),
            0);
  // Linux: reuse primary pool (0).
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                8, WeightQuantization::kInt4Channel, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/16),
            0);
  // Windows: cap 1-token decode to the performance cluster (up to 4 threads).
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                16, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/16, /*is_windows=*/true, /*perf_cores=*/4),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                16, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/24, /*is_windows=*/true, /*perf_cores=*/8),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                8, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/12, /*is_windows=*/true, /*perf_cores=*/2),
            2);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                4, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/8, /*is_windows=*/true, /*perf_cores=*/4),
            0);
  // Windows without a detected performance cluster caps at 4; a single
  // performance core still uses 2 decode threads.
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                8, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/8, /*is_windows=*/true, /*perf_cores=*/0),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                8, WeightQuantization::kQ4_0, /*is_apple=*/false,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/false,
                /*total_cpus=*/12, /*is_windows=*/true, /*perf_cores=*/1),
            2);
  EXPECT_EQ(decoder_internal::SelectCpuDecodeThreads(
                0, WeightQuantization::kInt4Channel, /*is_apple=*/true,
                /*is_ios=*/false, /*is_android=*/false, /*has_arm_sme2=*/true,
                /*total_cpus=*/18),
            0);
}

TEST(CpuDefaultsTest, SelectWindowsCpuThreadsUsesPhysicalCoresUpTo16) {
  // Intel Panther Lake (4P+8E+4LPE, no SMT): 16 physical cores -> 16.
  EXPECT_EQ(decoder_internal::SelectWindowsCpuThreads(16, 16), 16);
  // Intel Arrow Lake (8P+16E, no SMT): 24 physical cores -> clamped to 16.
  EXPECT_EQ(decoder_internal::SelectWindowsCpuThreads(24, 24), 16);
  // Compact 8-core laptop -> 8.
  EXPECT_EQ(decoder_internal::SelectWindowsCpuThreads(8, 16), 8);
  // Fallback when CPU-set topology is unavailable.
  EXPECT_EQ(decoder_internal::SelectWindowsCpuThreads(0, 16), 8);
  EXPECT_EQ(decoder_internal::SelectWindowsCpuThreads(0, 0), 4);
}

TEST(CpuDefaultsTest, SelectCpuPrefillThreadsUsesEfficiencyCoresForIosQ4) {
  // iPhone (2P+4E): non-SME2 q4_0/kNone uses all 6 cores; SME2 per-channel
  // schemes stay on the 2 performance cores.
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kQ4_0, /*is_ios=*/true,
                /*total_cpus=*/6),
            6);
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kNone, /*is_ios=*/true,
                /*total_cpus=*/6),
            6);
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kInt4Channel, /*is_ios=*/true,
                /*total_cpus=*/6),
            2);
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kMixedQ2Q4Channel, /*is_ios=*/true,
                /*total_cpus=*/6),
            2);
  // 4-core iOS device caps at total_cpus; 10-core iPad caps at 6 unless
  // perf_threads is already higher.
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kQ4_0, /*is_ios=*/true,
                /*total_cpus=*/4),
            4);
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                4, WeightQuantization::kQ4_0, /*is_ios=*/true,
                /*total_cpus=*/10),
            6);
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                8, WeightQuantization::kQ4_0, /*is_ios=*/true,
                /*total_cpus=*/10),
            8);
  // Non-iOS platforms (macOS, Android, Linux, Windows) keep perf_threads.
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                12, WeightQuantization::kQ4_0, /*is_ios=*/false,
                /*total_cpus=*/16),
            12);
  // Unknown perf or total core counts keep perf_threads.
  for (const int perf_threads : {0, -1}) {
    EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                  perf_threads, WeightQuantization::kQ4_0, /*is_ios=*/true,
                  /*total_cpus=*/6),
              perf_threads);
  }
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kQ4_0, /*is_ios=*/true,
                /*total_cpus=*/0),
            2);
  EXPECT_EQ(decoder_internal::SelectCpuPrefillThreads(
                2, WeightQuantization::kQ4_0, /*is_ios=*/true,
                /*total_cpus=*/2),
            2);
}

TEST(CpuDefaultsTest, HostDefaultsAreValid) {
  const int threads = DefaultCpuThreads();
  EXPECT_GE(threads, 1);
  EXPECT_LE(threads, 16);
  const int prefill_threads =
      DefaultCpuPrefillThreads(WeightQuantization::kQ4_0);
  EXPECT_GE(prefill_threads, threads);
  EXPECT_LE(prefill_threads, 16);
  const int decode_threads =
      DefaultCpuDecodeThreads(threads, WeightQuantization::kInt4Channel);
  EXPECT_GE(decode_threads, 0);
  EXPECT_LE(decode_threads, std::max(threads, 4));
  // Smoke-check HostSupportsArmSme2() is callable on all hosts.
  (void)HostSupportsArmSme2();
}

}  // namespace
}  // namespace litert::tensor::models::common
