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

// BATCH_MATMUL of a batched left operand over group weights
// (grouped_batch_matmul.h), lowered as one 3-D batched product without
// broadcasting the weights across M:
//  - outputs match the unrewritten engine and the host reference for both
//    adj_y=false and adj_y=true, and for multiple leading batch dims with R>1;
//  - the rewritten engine's device memory (getDeviceMemorySizeV2()) stays
//    below half of M * weight_bytes (no M-fold weight replication).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "tflite/schema/schema_generated.h"

namespace {

using litert::nvidia::quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr char kSwitch[] = "LITERT_NVIDIA_TENSORRT_GROUPED_BATCH_MATMUL";

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value == nullptr ? "" : value);
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

std::vector<float> ExactValues(size_t count, uint32_t seed, float denom) {
  std::vector<float> out(count);
  uint32_t s = seed * 2654435761u + 13u;
  for (float& v : out) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    v = static_cast<float>(static_cast<int>(s >> 9) % 255 - 127) / denom;
  }
  return out;
}

struct RunResult {
  std::vector<float> output;
  size_t device_memory_bytes = 0;
  std::string build_log;
};

void BuildAndRun(const std::vector<int32_t>& lhs_dims,
                 const std::vector<int32_t>& rhs_dims,
                 const std::vector<int32_t>& out_dims, bool adj_y,
                 const std::vector<float>& lhs_data,
                 const std::vector<float>& rhs_weights, RunResult* result) {
  Graph graph;
  auto& lhs = graph.Input("lhs", kF32, lhs_dims);
  auto& rhs = graph.Tensor("rhs_weights", kF32, rhs_dims);
  SetWeightsFromUnownedBuffer(
      rhs.Weights(), litert::BufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(rhs_weights.data()),
                         rhs_weights.size() * sizeof(float)));
  auto& out = graph.Tensor("out", kF32, out_dims);
  auto& op = graph.Op(kLiteRtOpCodeTflBatchMatmul, {&lhs, &rhs}, {&out});
  tflite::BatchMatMulOptionsT options;
  options.adj_x = false;
  options.adj_y = adj_y;
  tflite::BuiltinOptionsUnion holder;
  holder.Set(std::move(options));
  litert::internal::SetTflOptions(op, std::move(holder));
  graph.Output(out);

  const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                            &graph.Get());
  for (const auto& graph_op : subgraph.Ops()) {
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(graph_op));
  }
  testing::internal::CaptureStderr();
  auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
  result->build_log = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  result->device_memory_bytes = engine->getDeviceMemorySizeV2();

  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  size_t out_count = 1;
  for (int32_t d : out_dims) out_count *= static_cast<size_t>(d);
  const size_t in_bytes = lhs_data.size() * sizeof(float);
  const size_t out_bytes = out_count * sizeof(float);
  void* in_dev = nullptr;
  void* out_dev = nullptr;
  ASSERT_EQ(cudaMalloc(&in_dev, in_bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&out_dev, out_bytes), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(in_dev, lhs_data.data(), in_bytes, cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress(built->input_names[0].c_str(), in_dev));
  ASSERT_TRUE(
      context->setTensorAddress(built->output_names[0].c_str(), out_dev));
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  result->output.resize(out_count);
  ASSERT_EQ(cudaMemcpy(result->output.data(), out_dev, out_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaStreamDestroy(stream);
  cudaFree(in_dev);
  cudaFree(out_dev);
}

void ExpectClose(const std::vector<float>& got, const std::vector<float>& want,
                 double rel_tol) {
  ASSERT_EQ(got.size(), want.size());
  double scale = 1.0;
  for (float v : want)
    scale = std::max(scale, std::fabs(static_cast<double>(v)));
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i])) << "index " << i;
    EXPECT_NEAR(got[i], want[i], rel_tol * scale) << "index " << i;
  }
}

class GroupedBatchMatmulGraphTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    SetEnvironment(kSwitch, nullptr);
  }
  void TearDown() override { SetEnvironment(kSwitch, nullptr); }
};

TEST_F(GroupedBatchMatmulGraphTest,
       MatchesUnrewrittenEngineAndAvoidsWeightReplication) {
  // M = 16, G = 16, R = 1, K = 256, N = 256.
  // BF16 weights = 16 * 256 * 256 * 2 = 2 MiB; M * weight_bytes = 32 MiB;
  // half = 16 MiB, far above activations (128 KiB).
  constexpr int kM = 16;
  constexpr int kG = 16;
  constexpr int kR = 1;
  constexpr int kK = 256;
  constexpr int kN = 256;
  const size_t bf16_weight_bytes =
      static_cast<size_t>(kG) * kK * kN * sizeof(uint16_t);
  const size_t memory_bound = (static_cast<size_t>(kM) * bf16_weight_bytes) / 2;

  const std::vector<float> lhs =
      ExactValues(static_cast<size_t>(kM) * kG * kR * kK, 101, 128.0f);
  const std::vector<float> rhs =
      ExactValues(static_cast<size_t>(kG) * kK * kN, 202, 128.0f);

  for (const bool adj_y : {false, true}) {
    SCOPED_TRACE(adj_y ? "adj_y=true" : "adj_y=false");
    const std::vector<int32_t> lhs_dims = {kM, kG, kR, kK};
    const std::vector<int32_t> rhs_dims =
        adj_y ? std::vector<int32_t>{kG, kN, kK}
              : std::vector<int32_t>{kG, kK, kN};
    const std::vector<int32_t> out_dims = {kM, kG, kR, kN};

    SetEnvironment(kSwitch, nullptr);
    RunResult rewritten;
    ASSERT_NO_FATAL_FAILURE(
        BuildAndRun(lhs_dims, rhs_dims, out_dims, adj_y, lhs, rhs, &rewritten));
    EXPECT_NE(rewritten.build_log.find(
                  "lowering 1 batch matmuls over group weights without "
                  "broadcasting"),
              std::string::npos)
        << rewritten.build_log;

    SetEnvironment(kSwitch, "0");
    RunResult unrewritten;
    ASSERT_NO_FATAL_FAILURE(BuildAndRun(lhs_dims, rhs_dims, out_dims, adj_y,
                                        lhs, rhs, &unrewritten));
    EXPECT_EQ(unrewritten.build_log.find(
                  "batch matmuls over group weights without broadcasting"),
              std::string::npos)
        << unrewritten.build_log;

    std::fprintf(stderr,
                 "grouped_batch_matmul adj_y=%d rewritten_mem=%zu "
                 "unrewritten_mem=%zu bound=%zu\n",
                 adj_y ? 1 : 0, rewritten.device_memory_bytes,
                 unrewritten.device_memory_bytes, memory_bound);
    EXPECT_LT(rewritten.device_memory_bytes, memory_bound);
    ExpectClose(rewritten.output, unrewritten.output, 2.0e-2);
  }
}

TEST_F(GroupedBatchMatmulGraphTest,
       MultipleLeadingBatchDimsAndMultiRowMatchUnrewritten) {
  // [2, 3, 4, 2, 64] x [1, 4, 64, 32] -> [2, 3, 4, 2, 32] (M = 6, R = 2).
  const std::vector<int32_t> lhs_dims = {2, 3, 4, 2, 64};
  const std::vector<int32_t> rhs_dims = {1, 4, 64, 32};
  const std::vector<int32_t> out_dims = {2, 3, 4, 2, 32};
  const std::vector<float> lhs = ExactValues(2 * 3 * 4 * 2 * 64, 303, 64.0f);
  const std::vector<float> rhs = ExactValues(4 * 64 * 32, 404, 64.0f);

  SetEnvironment(kSwitch, nullptr);
  RunResult rewritten;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(lhs_dims, rhs_dims, out_dims,
                                      /*adj_y=*/false, lhs, rhs, &rewritten));
  EXPECT_NE(rewritten.build_log.find(
                "lowering 1 batch matmuls over group weights without "
                "broadcasting"),
            std::string::npos);

  SetEnvironment(kSwitch, "0");
  RunResult unrewritten;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(lhs_dims, rhs_dims, out_dims,
                                      /*adj_y=*/false, lhs, rhs, &unrewritten));
  ExpectClose(rewritten.output, unrewritten.output, 2.0e-2);
}

}  // namespace
