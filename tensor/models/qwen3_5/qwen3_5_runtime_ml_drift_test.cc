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

// GPU runtime tests of `Qwen3_5Runtime` on `common::MlDriftRuntimeBackend`
// (ML Drift over OpenCL, or over Metal on Apple platforms) with synthetic
// hybrid models. They cover the device-state runtime that the graph-level
// tests do not: GPU prefill matches XNNPACK, and decode steps from the
// GPU-resident KV caches and Gated DeltaNet conv / recurrent states reproduce
// a full prefill (prefill(T) + decode == prefill(T + 1)), also after a chunked
// prefill and in FP16.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <ios>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/testing/logit_matchers.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/qwen3_5/qwen3_5_runtime.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/models/qwen3_5/test_model.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3_5 {
namespace {

using ::litert::tensor::examples::LazyTensorMapping;
using ::testing::HasSubstr;
using ::testing::SizeIs;

using MlDriftRuntimeBackend = common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>;
using XnnpackRuntimeBackend = common::XnnpackRuntimeBackend<Qwen3_5ModelTraits>;

constexpr int kMaxSeqLen = 8;

absl::StatusOr<std::unique_ptr<Qwen3_5Runtime>> CreateRuntime(
    const TestModel& model, RuntimeOptions options,
    std::unique_ptr<RuntimeBackend> backend) {
  LazyTensorMapping weights(ToGraphConvention(CreateWeights(model)));
  return Qwen3_5Runtime::CreateFromWeights(model.config, std::move(weights),
                                           options, std::move(backend));
}

std::unique_ptr<RuntimeBackend> MlDrift(bool use_fp16 = false) {
  return std::make_unique<MlDriftRuntimeBackend>(
      common::MlDriftBackendOptions{.use_fp16 = use_fp16});
}

using ::litert::tensor::models::common::testing::ExpectAllClose;

struct ModelCase {
  const char* name;
  TestModel (*make)();
  // FP32 tolerances (GPU vs. XNNPACK, and GPU decode vs. GPU prefill).
  float atol;
  float rtol;
  // FP16 (`MlDriftBackendOptions::use_fp16`) vs. XNNPACK FP32 tolerances.
  float fp16_atol;
  float fp16_rtol;
};

class Qwen3_5MlDriftRuntimeTest : public ::testing::TestWithParam<ModelCase> {
 protected:
  void SetUp() override {
    if (absl::Status s = MlDriftRuntimeBackend::CheckAvailable(); !s.ok()) {
      GTEST_SKIP() << s.message();
    }
  }
};

TEST_P(Qwen3_5MlDriftRuntimeTest, PrefillMatchesXnnpack) {
  const ModelCase& c = GetParam();
  const TestModel model = c.make();
  const int vocab = model.config.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto cpu, CreateRuntime(model, {.max_seq_len = kMaxSeqLen},
                              std::make_unique<XnnpackRuntimeBackend>()));
  ASSERT_OK_AND_ASSIGN(
      auto gpu, CreateRuntime(model, {.max_seq_len = kMaxSeqLen}, MlDrift()));

  const std::vector<int> tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu->Prefill(tokens));
  ASSERT_THAT(gpu_logits, SizeIs(tokens.size() * vocab));
  ExpectAllClose(gpu_logits, cpu_logits, c.atol, c.rtol);
}

TEST_P(Qwen3_5MlDriftRuntimeTest, DecodeFromDeviceStateMatchesFullPrefill) {
  const ModelCase& c = GetParam();
  const TestModel model = c.make();
  const int vocab = model.config.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto gpu, CreateRuntime(model, {.max_seq_len = kMaxSeqLen}, MlDrift()));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       gpu->Prefill(full_tokens));
  ASSERT_THAT(full_logits, SizeIs(full_tokens.size() * vocab));

  // A shorter prefill reproduces the prefix, and a decode step over the state
  // it left on the GPU reproduces the last row of the full prefill.
  const std::vector<int> prefix_tokens = {1, 3, 5};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       gpu->Prefill(prefix_tokens));
  ExpectAllClose(prefix_logits,
                 absl::MakeConstSpan(full_logits).first(3 * vocab), c.atol,
                 c.rtol);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       gpu->Decode(full_tokens.back()));
  ASSERT_THAT(decode_logits, SizeIs(vocab));
  EXPECT_EQ(gpu->position(), 4);
  ExpectAllClose(decode_logits, absl::MakeConstSpan(full_logits).last(vocab),
                 c.atol, c.rtol);

  // The greedy-token entry points agree with the host argmax.
  ASSERT_OK_AND_ASSIGN(const int next, gpu->PrefillNextToken(prefix_tokens));
  EXPECT_EQ(next, ArgMax(absl::MakeConstSpan(prefix_logits).last(vocab)));
  ASSERT_OK_AND_ASSIGN(const int next2,
                       gpu->DecodeNextToken(full_tokens.back()));
  EXPECT_EQ(next2, ArgMax(decode_logits));
}

TEST_P(Qwen3_5MlDriftRuntimeTest, MultiStepDecodeMatchesFullPrefill) {
  const ModelCase& c = GetParam();
  const TestModel model = c.make();
  const int vocab = model.config.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto gpu, CreateRuntime(model, {.max_seq_len = kMaxSeqLen}, MlDrift()));

  const std::vector<int> tokens = {2, 4, 1, 7, 3, 6};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       gpu->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(std::vector<float> step_logits,
                       gpu->Prefill(absl::MakeConstSpan(tokens).first(2)));
  for (size_t i = 2; i < tokens.size(); ++i) {
    SCOPED_TRACE(i);
    ASSERT_OK_AND_ASSIGN(step_logits, gpu->Decode(tokens[i]));
    ExpectAllClose(step_logits,
                   absl::MakeConstSpan(full_logits).subspan(i * vocab, vocab),
                   c.atol, c.rtol);
  }
}

TEST_P(Qwen3_5MlDriftRuntimeTest, ChunkedPrefillMatchesFullPrefill) {
  const ModelCase& c = GetParam();
  const TestModel model = c.make();
  ASSERT_OK_AND_ASSIGN(
      auto ref, CreateRuntime(model, {.max_seq_len = kMaxSeqLen}, MlDrift()));
  ASSERT_OK_AND_ASSIGN(
      auto chunked,
      CreateRuntime(model, {.max_seq_len = kMaxSeqLen, .prefill_chunk_size = 2},
                    MlDrift()));

  // Two 2-token chunks over the GPU-resident state, one tail token, then a
  // decode step.
  const std::vector<int> prompt = {2, 4, 1, 7, 3};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_prefill,
                       ref->Prefill(prompt));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> chunk_prefill,
                       chunked->Prefill(prompt));
  ExpectAllClose(chunk_prefill, ref_prefill, c.atol, c.rtol);

  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_decode, ref->Decode(5));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> chunk_decode,
                       chunked->Decode(5));
  ExpectAllClose(chunk_decode, ref_decode, c.atol, c.rtol);
}

// `Append` extends the GPU-resident state from a nonzero position through the
// bucket passes and the decode pass.
TEST_P(Qwen3_5MlDriftRuntimeTest, AppendMatchesFullPrefill) {
  const ModelCase& c = GetParam();
  const TestModel model = c.make();
  const int vocab = model.config.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto ref, CreateRuntime(model, {.max_seq_len = kMaxSeqLen}, MlDrift()));
  ASSERT_OK_AND_ASSIGN(
      auto appended,
      CreateRuntime(model, {.max_seq_len = kMaxSeqLen, .prefill_buckets = {2}},
                    MlDrift()));
  ASSERT_OK(appended->Warmup());

  // One decode step, then a 2-token bucket and a decode step, then a bucket.
  const std::vector<int> tokens = {2, 4, 1, 7, 3, 6};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       ref->Prefill(tokens));
  size_t end = 0;
  for (const size_t piece : {size_t{1}, size_t{3}, size_t{2}}) {
    SCOPED_TRACE(end);
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> logits,
        appended->Append(absl::MakeConstSpan(tokens).subspan(end, piece)));
    end += piece;
    ExpectAllClose(
        logits,
        absl::MakeConstSpan(full_logits).subspan((end - 1) * vocab, vocab),
        c.atol, c.rtol);
  }
  EXPECT_EQ(appended->position(), 6);
}

TEST_P(Qwen3_5MlDriftRuntimeTest, Fp16PrefillAndDecodeTrackXnnpack) {
  const ModelCase& c = GetParam();
  const TestModel model = c.make();
  const int vocab = model.config.vocab_size;
  ASSERT_OK_AND_ASSIGN(
      auto cpu, CreateRuntime(model, {.max_seq_len = kMaxSeqLen},
                              std::make_unique<XnnpackRuntimeBackend>()));
  ASSERT_OK_AND_ASSIGN(
      auto gpu, CreateRuntime(model, {.max_seq_len = kMaxSeqLen},
                              MlDrift(/*use_fp16=*/true)));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu->Prefill(full_tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       gpu->Prefill(full_tokens));
  ExpectAllClose(full_logits, cpu_logits, c.fp16_atol, c.fp16_rtol);

  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       gpu->Prefill({1, 3, 5}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       gpu->Decode(full_tokens.back()));
  ExpectAllClose(decode_logits, absl::MakeConstSpan(cpu_logits).last(vocab),
                 c.fp16_atol, c.fp16_rtol);

  ASSERT_OK_AND_ASSIGN(const int next_fp16, gpu->PrefillNextToken({1, 3, 5}));
  EXPECT_EQ(next_fp16, ArgMax(absl::MakeConstSpan(prefix_logits).last(vocab)));
  ASSERT_OK_AND_ASSIGN(const int next2_fp16,
                       gpu->DecodeNextToken(full_tokens.back()));
  EXPECT_EQ(next2_fp16, ArgMax(decode_logits));
}

TEST(Qwen3_5SdpaTest, ReportsDecodeChoiceWithoutChangingState) {
  if (absl::Status s = MlDriftRuntimeBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const TestModel model = RealSizeHybridModel();
  // Use a cache large enough for the coalesced Metal and wide Adreno paths.
  ASSERT_OK_AND_ASSIGN(
      auto gpu,
      CreateRuntime(model, {.max_seq_len = 256,
                            .enable_performance_reporting = true},
                    MlDrift()));
  ASSERT_OK(gpu->Prefill({1, 3, 5}).status());
  ASSERT_OK(gpu->Decode(2).status());
  const auto passes = gpu->PerformancePasses();
  ASSERT_THAT(passes, SizeIs(2));
  EXPECT_THAT(passes.back().json, HasSubstr(R"("decode_)"));
  EXPECT_THAT(passes.back().json, HasSubstr(R"("execution":null)"));
#if defined(__APPLE__)
  EXPECT_THAT(passes.back().json, HasSubstr(R"("tuning_device":"metal:)"));
#else
  EXPECT_THAT(passes.back().json, HasSubstr(R"("tuning_device":"opencl:)"));
#endif
  EXPECT_EQ(gpu->position(), 4);
  ASSERT_OK_AND_ASSIGN(const auto next, gpu->Decode(4));
  ASSERT_OK_AND_ASSIGN(const auto full, gpu->Prefill({1, 3, 5, 2, 4}));
  ExpectAllClose(next, absl::MakeConstSpan(full).last(model.config.vocab_size),
                 /*atol=*/2e-4f, /*rtol=*/2e-4f);
}

TEST(Qwen3_5MlDriftProgramCacheTest, SavesAndReloadsProgramCacheFromDisk) {
  if (absl::Status s = MlDriftRuntimeBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const TestModel model = TinyHybridModel();
  const std::string cache_path = absl::StrCat(
      ::testing::TempDir(), "/qwen3_5_ml_drift_program_cache.bin");
  std::remove(cache_path.c_str());

  ASSERT_OK_AND_ASSIGN(
      auto gpu1,
      CreateRuntime(model, {.max_seq_len = kMaxSeqLen},
                    std::make_unique<MlDriftRuntimeBackend>(
                        common::MlDriftBackendOptions{
                            .program_cache_path = cache_path})));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> logits1,
                       gpu1->Prefill({1, 3, 5, 2}));
#if !defined(__APPLE__)
  {
    std::ifstream in(cache_path, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(in.good());
    EXPECT_GT(in.tellg(), 0);
  }
#endif

  ASSERT_OK_AND_ASSIGN(
      auto gpu2,
      CreateRuntime(model, {.max_seq_len = kMaxSeqLen},
                    std::make_unique<MlDriftRuntimeBackend>(
                        common::MlDriftBackendOptions{
                            .program_cache_path = cache_path})));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> logits2,
                       gpu2->Prefill({1, 3, 5, 2}));
  ExpectAllClose(logits2, logits1, 1e-6f, 1e-6f);
  std::remove(cache_path.c_str());
}

TEST(Qwen3_5MlDriftSubblockTest,
     MlDriftSupportsNativeSubblockInt2AndInt8HybridWeights) {
  if (absl::Status s = MlDriftRuntimeBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  TestModel model = TinyHybridModel();
  model.config.hidden_size = 32;
  model.config.intermediate_size = 64;
  model.config.head_dim = 16;
  model.config.linear_key_head_dim = 16;
  model.config.linear_value_head_dim = 16;
  const int vocab = model.config.vocab_size;

  auto quant_map = ToGraphConvention(CreateWeights(model));
  auto ref_map = quant_map;
  std::vector<std::string> sorted_names;
  sorted_names.reserve(quant_map.size());
  for (const auto& [name, _] : quant_map) {
    sorted_names.push_back(name);
  }
  std::sort(sorted_names.begin(), sorted_names.end());
  int linear_idx = 0;
  for (const std::string& name : sorted_names) {
    TensorHandle& tensor = quant_map.at(name);
    if (name == weights::kEmbedTokens || tensor.GetShape().size() != 2 ||
        tensor.GetType() != Type::kFP32) {
      continue;
    }
    const int rows = tensor.GetShape()[0];
    const int cols = tensor.GetShape()[1];
    if (cols % 16 != 0) continue;
    if (linear_idx % 2 == 0) {
      constexpr int kBlockSize = 16;
      const int blocks_per_row = cols / kBlockSize;
      std::vector<int8_t> q_vals(rows * cols);
      for (int i = 0; i < rows * cols; ++i) {
        q_vals[i] = static_cast<int8_t>(((i * 5 + linear_idx * 3) % 4) - 2);
      }
      std::vector<int2_t> packed((q_vals.size() + 3) / 4);
      for (size_t i = 0; i < q_vals.size(); ++i) {
        switch (i & 3) {
          case 0:
            packed[i >> 2].a = q_vals[i];
            break;
          case 1:
            packed[i >> 2].b = q_vals[i];
            break;
          case 2:
            packed[i >> 2].c = q_vals[i];
            break;
          case 3:
            packed[i >> 2].d = q_vals[i];
            break;
        }
      }
      std::vector<float> scales(rows * blocks_per_row);
      std::vector<float> float_zps(rows * blocks_per_row);
      for (int b = 0; b < rows * blocks_per_row; ++b) {
        scales[b] = 0.01f * static_cast<float>((b % 5) + 1);
        float_zps[b] = -0.5f + 0.25f * static_cast<float>(b % 4);
      }
      std::vector<float> deq(rows * cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          const int blk = r * blocks_per_row + (c / kBlockSize);
          deq[r * cols + c] =
              scales[blk] *
              (static_cast<float>(q_vals[r * cols + c]) - float_zps[blk]);
        }
      }
      tensor = TensorHandle(TensorInit{
          .name = name,
          .type = Type::kI2,
          .shape = {rows, cols},
          .buffer = OwningCpuBuffer::Copy<Type::kI2>(packed),
          .quantization = std::make_shared<BlockwiseQuantization>(
              std::move(scales), ZeroPoints::Float(std::move(float_zps)),
              kBlockSize, /*quantized_dimension=*/0)});
      ref_map[name] = TensorHandle(TensorInit{.name = name,
                                              .type = Type::kFP32,
                                              .shape = {rows, cols},
                                              .buffer = std::move(deq)});
    } else {
      ASSERT_OK_AND_ASSIGN(TensorHandle i8,
                           common::QuantizeTensorToInt8Channel(name, tensor));
      ASSERT_OK_AND_ASSIGN(
          const PerChannelAffineQuantization& pcq,
          i8.GetQuantization()->As<PerChannelAffineQuantization>());
      ASSERT_OK_AND_ASSIGN(Buffer & buf, i8.GetBuffer());
      auto locked = buf.Lock();
      const auto src = locked.As<const int8_t>();
      std::vector<float> deq(rows * cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          deq[r * cols + c] =
              pcq.scales[r] * static_cast<float>(src.data()[r * cols + c]);
        }
      }
      tensor = std::move(i8);
      ref_map[name] = TensorHandle(TensorInit{.name = name,
                                              .type = Type::kFP32,
                                              .shape = {rows, cols},
                                              .buffer = std::move(deq)});
    }
    ++linear_idx;
  }
  EXPECT_GT(linear_idx, 4);

  ASSERT_OK_AND_ASSIGN(auto ref_rt,
                       Qwen3_5Runtime::CreateFromWeights(
                           model.config, LazyTensorMapping(std::move(ref_map)),
                           RuntimeOptions{.max_seq_len = 8},
                           std::make_unique<XnnpackRuntimeBackend>()));
  const std::vector<int> tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_full,
                       ref_rt->Prefill(tokens));

  for (bool use_fp16 : {false, true}) {
    SCOPED_TRACE(use_fp16 ? "fp16" : "fp32");
    ASSERT_OK_AND_ASSIGN(
        auto quant_rt,
        Qwen3_5Runtime::CreateFromWeights(
            model.config, LazyTensorMapping(quant_map),
            RuntimeOptions{.max_seq_len = 8}, MlDrift(use_fp16)));
    EXPECT_TRUE(quant_rt->backend().SupportsNativeSubblockQuantization());
    EXPECT_FALSE(quant_rt->backend().SupportsNativeSubblockStackedExperts());

    ASSERT_OK_AND_ASSIGN(const std::vector<float> quant_full,
                         quant_rt->Prefill(tokens));
    const float tol = use_fp16 ? 5e-2f : 1e-3f;
    ExpectAllClose(quant_full, ref_full, tol, tol);

    ASSERT_OK_AND_ASSIGN(std::vector<float> prefix_logits,
                         quant_rt->Prefill({1, 3, 5}));
    (void)prefix_logits;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> quant_dec,
                         quant_rt->Decode(tokens.back()));
    ExpectAllClose(quant_dec, absl::MakeConstSpan(quant_full).last(vocab), tol,
                   tol);
  }
}

// FP16 tolerances: FP16 storage and accumulation through the 1024- and
// 3584-wide reductions of the real-size model.
INSTANTIATE_TEST_SUITE_P(
    Models, Qwen3_5MlDriftRuntimeTest,
    ::testing::Values(ModelCase{"TinyHybrid", &TinyHybridModel, 1e-4f, 1e-4f,
                                5e-2f, 5e-2f},
                      ModelCase{"TinyGroupedHybrid", &TinyGroupedHybridModel,
                                1e-4f, 1e-4f, 5e-2f, 5e-2f},
                      ModelCase{"Tiny27BRegimeHybrid",
                                &Tiny27BRegimeHybridModel, 1e-4f, 1e-4f, 5e-2f,
                                5e-2f},
                      ModelCase{"RealSizeHybrid", &RealSizeHybridModel, 2e-4f,
                                2e-4f, 1.5e-1f, 1e-1f}),
    [](const ::testing::TestParamInfo<ModelCase>& info) {
      return std::string(info.param.name);
    });

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
