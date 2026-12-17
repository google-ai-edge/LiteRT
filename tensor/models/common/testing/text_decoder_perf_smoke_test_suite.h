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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_PERF_SMOKE_TEST_SUITE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_PERF_SMOKE_TEST_SUITE_H_

// Model-agnostic performance smoke suite for `TextDecoderRuntime<ModelTraits>`
// on synthetic weights: `Benchmark()` fills every metric and the quantized /
// low-memory configurations run the protocol end to end. Same fixture
// contract as `text_decoder_runtime_test_suite.h`; instantiate in the
// `litert::tensor::models::common::testing` namespace.

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "tensor/examples/utils/minijson.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common::testing {

template <class Fixture>
class TextDecoderPerfSmokeTest : public ::testing::Test {};

TYPED_TEST_SUITE_P(TextDecoderPerfSmokeTest);

// `Benchmark()` fills every metric and the three report formats agree with the
// options.
TYPED_TEST_P(TextDecoderPerfSmokeTest, BenchmarkEmitsAllMetrics) {
  using ::testing::Gt;
  using ::testing::HasSubstr;
  using Traits = typename TypeParam::Traits;
  using Runtime = TextDecoderRuntime<Traits>;
  const auto config = TypeParam::TinyConfig();
  const DecoderLayout layout = Traits::Layout(config);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> runtime,
      Runtime::CreateSynthetic(config, {.max_seq_len = 32},
                               TypeParam::MakeBackend(/*num_threads=*/2)));

  ASSERT_OK_AND_ASSIGN(const BenchmarkMetrics metrics,
                       runtime->Benchmark({.prefill_tokens = 8,
                                           .decode_steps = 4,
                                           .num_runs = 2,
                                           .warmup = true}));

  EXPECT_EQ(metrics.backend, runtime->backend_name());
  EXPECT_EQ(metrics.weights_mode, "none");
  EXPECT_FALSE(metrics.quantize_tied_head);
  EXPECT_FALSE(metrics.low_memory);
  EXPECT_EQ(metrics.num_layers, layout.num_layers());
  EXPECT_EQ(metrics.hidden_size, layout.hidden_size);
  EXPECT_EQ(metrics.vocab_size, layout.vocab_size);
  EXPECT_EQ(metrics.prefill_tokens, 8);
  EXPECT_EQ(metrics.decode_steps, 4);
  EXPECT_EQ(metrics.max_seq_len, 32);
  EXPECT_EQ(metrics.num_runs, 2);
  EXPECT_THAT(metrics.prefill_compile_ms, Gt(0.0));
  EXPECT_THAT(metrics.decode_compile_ms, Gt(0.0));
  EXPECT_THAT(metrics.prefill_median_ms, Gt(0.0));
  EXPECT_THAT(metrics.prefill_mean_ms, Gt(0.0));
  EXPECT_THAT(metrics.prefill_tok_per_s, Gt(0.0));
  EXPECT_THAT(metrics.decode_median_ms_per_tok, Gt(0.0));
  EXPECT_THAT(metrics.decode_p90_ms_per_tok, Gt(0.0));
  EXPECT_GE(metrics.decode_p90_ms_per_tok, metrics.decode_median_ms_per_tok);
  EXPECT_GE(metrics.decode_p99_ms_per_tok, metrics.decode_p90_ms_per_tok);
  EXPECT_THAT(metrics.decode_mean_ms_per_tok, Gt(0.0));
  EXPECT_THAT(metrics.decode_tok_per_s, Gt(0.0));
  EXPECT_DOUBLE_EQ(metrics.ttft_ms, metrics.prefill_median_ms);
  EXPECT_THAT(metrics.peak_rss_bytes, Gt(0));
  EXPECT_EQ(metrics.generated_tokens.size(), 5u);
  // `create_start`, `created`, the compiles, `warmup`, and `benchmark_end`.
  std::vector<std::string> stages;
  for (const MemorySnapshot& snapshot : metrics.memory_stages) {
    stages.push_back(snapshot.stage);
    EXPECT_GE(snapshot.peak_rss_bytes, snapshot.rss_bytes) << snapshot.stage;
  }
  EXPECT_THAT(stages, ::testing::IsSupersetOf({"create_start", "created",
                                               "prefill_compiled",
                                               "decode_compiled", "warmup",
                                               "benchmark_end"}));
  EXPECT_EQ(stages.front(), "create_start");
  EXPECT_EQ(stages.back(), "benchmark_end");
  EXPECT_THAT(runtime->memory_stages(), ::testing::SizeIs(stages.size()));
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  EXPECT_THAT(metrics.steady_rss_bytes, Gt(0));
  EXPECT_LE(metrics.steady_rss_bytes, metrics.peak_rss_bytes);
#endif

  const std::string summary = metrics.ToSummaryString();
  EXPECT_THAT(summary, HasSubstr("Prefill (pp8):"));
  EXPECT_THAT(summary, HasSubstr("Decode  (tg4):"));
  EXPECT_THAT(summary, HasSubstr("Memory by stage (MB):"));
  EXPECT_THAT(summary, HasSubstr("    warmup "));

  const std::string json_line = metrics.ToJsonLine();
  minijson::value parsed;
  const char* it = json_line.c_str();
  ASSERT_EQ(minijson::parse_object(it, parsed), minijson::no_error);
  const auto* obj = parsed.as<minijson::object>();
  ASSERT_NE(obj, nullptr);
  minijson::value field;
  ASSERT_TRUE(obj->at("backend", &field));
  ASSERT_NE(field.as<minijson::string>(), nullptr);
  EXPECT_EQ(*field.as<minijson::string>(), metrics.backend);
  ASSERT_TRUE(obj->at("weights_mode", &field));
  ASSERT_NE(field.as<minijson::string>(), nullptr);
  EXPECT_EQ(*field.as<minijson::string>(), "none");
  ASSERT_TRUE(obj->at("prefill_tokens", &field));
  ASSERT_NE(field.as<minijson::number>(), nullptr);
  EXPECT_DOUBLE_EQ(*field.as<minijson::number>(), 8.0);
  ASSERT_TRUE(obj->at("decode_steps", &field));
  ASSERT_NE(field.as<minijson::number>(), nullptr);
  EXPECT_DOUBLE_EQ(*field.as<minijson::number>(), 4.0);
  ASSERT_TRUE(obj->at("prefill_tok_per_s", &field));
  ASSERT_NE(field.as<minijson::number>(), nullptr);
  EXPECT_THAT(*field.as<minijson::number>(), Gt(0.0));
  ASSERT_TRUE(obj->at("decode_tok_per_s", &field));
  ASSERT_NE(field.as<minijson::number>(), nullptr);
  EXPECT_THAT(*field.as<minijson::number>(), Gt(0.0));
  ASSERT_TRUE(obj->at("peak_rss_bytes", &field));
  ASSERT_NE(field.as<minijson::number>(), nullptr);
  EXPECT_THAT(*field.as<minijson::number>(), Gt(0.0));
  ASSERT_TRUE(obj->at("steady_rss_bytes", &field));
  ASSERT_NE(field.as<minijson::number>(), nullptr);
  EXPECT_DOUBLE_EQ(*field.as<minijson::number>(),
                   static_cast<double>(metrics.steady_rss_bytes));
  minijson::value stages_value;
  ASSERT_TRUE(obj->at("memory_stages", &stages_value));
  const auto* stage_array = stages_value.as<minijson::array>();
  ASSERT_NE(stage_array, nullptr);
  ASSERT_EQ(stage_array->size(), metrics.memory_stages.size());
  const auto* first_stage = (*stage_array)[0].as<minijson::object>();
  ASSERT_NE(first_stage, nullptr);
  minijson::value stage_field;
  ASSERT_TRUE(first_stage->at("stage", &stage_field));
  ASSERT_NE(stage_field.as<minijson::string>(), nullptr);
  EXPECT_EQ(*stage_field.as<minijson::string>(), "create_start");
  ASSERT_TRUE(first_stage->at("rss_bytes", &stage_field));
  ASSERT_NE(stage_field.as<minijson::number>(), nullptr);
  EXPECT_DOUBLE_EQ(*stage_field.as<minijson::number>(),
                   static_cast<double>(metrics.memory_stages[0].rss_bytes));

  const std::string report = metrics.ToHarnessReport();
  EXPECT_THAT(report, HasSubstr("================== Benchmark Results"));
  EXPECT_THAT(report, HasSubstr("Prefill Throughput  :"));
  EXPECT_THAT(report, HasSubstr("Decode Throughput   :"));
  EXPECT_THAT(report, HasSubstr("CPU Memory (Peak/Avg) :"));

  EXPECT_THAT(runtime->Benchmark({.prefill_tokens = 30, .decode_steps = 4}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

// The quantized + low-memory configurations run the benchmark protocol end
// to end (prefill pass released and recompiled, decode pass pre-compiled).
TYPED_TEST_P(TextDecoderPerfSmokeTest, QuantizedAndLowMemoryModesBenchmark) {
  using ::testing::Gt;
  using Traits = typename TypeParam::Traits;
  using Runtime = TextDecoderRuntime<Traits>;
  const auto config = TypeParam::TinyQuantizableConfig();
  for (const WeightQuantization scheme :
       {WeightQuantization::kInt8Channel, WeightQuantization::kQ4_0}) {
    SCOPED_TRACE(WeightQuantizationName(scheme));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Runtime> runtime,
        Runtime::CreateSynthetic(config,
                                 {.max_seq_len = 16,
                                  .release_prefill_pass_after_run = true,
                                  .weight_quantization = scheme,
                                  .quantize_tied_head = true},
                                 TypeParam::MakeBackend(/*num_threads=*/2)));
    ASSERT_OK_AND_ASSIGN(const BenchmarkMetrics metrics,
                         runtime->Benchmark({.prefill_tokens = 4,
                                             .decode_steps = 3,
                                             .num_runs = 1,
                                             .warmup = true}));
    EXPECT_EQ(metrics.weights_mode, WeightQuantizationName(scheme));
    EXPECT_TRUE(metrics.quantize_tied_head);
    EXPECT_TRUE(metrics.low_memory);
    EXPECT_THAT(metrics.prefill_compile_ms, Gt(0.0));
    EXPECT_THAT(metrics.decode_compile_ms, Gt(0.0));
    EXPECT_THAT(metrics.prefill_median_ms, Gt(0.0));
    EXPECT_THAT(metrics.decode_median_ms_per_tok, Gt(0.0));
    EXPECT_EQ(metrics.generated_tokens.size(), 4u);
  }
}

REGISTER_TYPED_TEST_SUITE_P(TextDecoderPerfSmokeTest, BenchmarkEmitsAllMetrics,
                            QuantizedAndLowMemoryModesBenchmark);

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_TEXT_DECODER_PERF_SMOKE_TEST_SUITE_H_
