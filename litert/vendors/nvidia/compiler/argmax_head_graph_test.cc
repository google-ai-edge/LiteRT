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

// Vocabulary-head ARG_MAX through the TensorRT graph builder and its CUDA
// plugin: per-channel INT4 FULLY_CONNECTED stays on the FP32-logits GEMV path
// for rows 1..8 whether or not logits are also exported as a graph output, and
// ARG_MAX selects the lowest index on ties.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/argmax_plugin.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "tflite/schema/schema_generated.h"

namespace {

using litert::nvidia::quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kI4 = kLiteRtElementTypeInt4;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kI64 = kLiteRtElementTypeInt64;

// Packs signed INT4 values two per byte, low nibble first (TFLite layout).
std::vector<uint8_t> PackInt4(const std::vector<int8_t>& values) {
  std::vector<uint8_t> packed((values.size() + 1) / 2, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint8_t nibble = static_cast<uint8_t>(values[i]) & 0x0F;
    packed[i / 2] |= (i % 2 == 0) ? nibble : static_cast<uint8_t>(nibble << 4);
  }
  return packed;
}

float RoundToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    return value;
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  bits &= 0xFFFF0000u;
  float rounded = 0.0f;
  std::memcpy(&rounded, &bits, sizeof(rounded));
  return rounded;
}

std::vector<float> ReferenceLogits(const std::vector<float>& x,
                                   const std::vector<int8_t>& weights,
                                   const std::vector<float>& scales, int rows,
                                   int dim, int vocab) {
  std::vector<float> out(static_cast<size_t>(rows) * vocab, 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int v = 0; v < vocab; ++v) {
      float acc = 0.0f;
      for (int c = 0; c < dim; ++c) {
        const float act = RoundToBf16(x[static_cast<size_t>(r) * dim + c]);
        const float w =
            static_cast<float>(weights[static_cast<size_t>(v) * dim + c]);
        acc += act * w;
      }
      out[static_cast<size_t>(r) * vocab + v] = acc * scales[v];
    }
  }
  return out;
}

std::vector<int32_t> ReferenceArgMax(const std::vector<float>& logits, int rows,
                                     int vocab) {
  std::vector<int32_t> result(rows, 0);
  for (int r = 0; r < rows; ++r) {
    int32_t best_idx = 0;
    float best_val = logits[static_cast<size_t>(r) * vocab];
    for (int v = 1; v < vocab; ++v) {
      const float val = logits[static_cast<size_t>(r) * vocab + v];
      if (val > best_val) {
        best_val = val;
        best_idx = v;
      }
    }
    result[r] = best_idx;
  }
  return result;
}

class Engine {
 public:
  void Build(Graph& graph, const std::vector<size_t>& input_bytes,
             const std::vector<size_t>& output_bytes) {
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph.Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_EQ(built->input_names.size(), input_bytes.size());
    ASSERT_EQ(built->output_names.size(), output_bytes.size());
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    ASSERT_NE(runtime_, nullptr);
    engine_.reset(runtime_->deserializeCudaEngine(built->engine.data(),
                                                  built->engine.size()));
    ASSERT_NE(engine_, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine_->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    layers_ = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    context_.reset(engine_->createExecutionContext());
    ASSERT_NE(context_, nullptr);
    input_bytes_ = input_bytes;
    output_bytes_ = output_bytes;
    for (size_t i = 0; i < input_bytes.size(); ++i) {
      void* ptr = nullptr;
      ASSERT_EQ(cudaMalloc(&ptr, input_bytes[i]), cudaSuccess);
      inputs_.push_back(ptr);
      ASSERT_TRUE(
          context_->setTensorAddress(built->input_names[i].c_str(), ptr));
    }
    for (size_t i = 0; i < output_bytes.size(); ++i) {
      void* ptr = nullptr;
      ASSERT_EQ(cudaMalloc(&ptr, output_bytes[i]), cudaSuccess);
      outputs_.push_back(ptr);
      ASSERT_TRUE(
          context_->setTensorAddress(built->output_names[i].c_str(), ptr));
    }
  }

  ~Engine() {
    for (void* ptr : inputs_) cudaFree(ptr);
    for (void* ptr : outputs_) cudaFree(ptr);
  }

  const std::string& layers() const { return layers_; }

  template <typename T>
  void SetInput(int index, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), input_bytes_[index]);
    ASSERT_EQ(cudaMemcpy(inputs_[index], host.data(), input_bytes_[index],
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  void Run() {
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    const bool ok = context_->enqueueV3(stream);
    const cudaError_t sync = cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    ASSERT_TRUE(ok);
    ASSERT_EQ(sync, cudaSuccess);
  }

  template <typename T>
  std::vector<T> Output(int index) {
    std::vector<T> host(output_bytes_[index] / sizeof(T));
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index], output_bytes_[index],
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

 private:
  litert::nvidia::TensorRtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<size_t> input_bytes_;
  std::vector<size_t> output_bytes_;
  std::vector<void*> inputs_;
  std::vector<void*> outputs_;
  std::string layers_;
};

TEST(ArgMaxHeadGraphTest, PluginCreatorAndDescriptorValidation) {
  litert::nvidia::EnsureArgMaxPluginRegistered();
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      litert::nvidia::CreateArgMaxPlugin());
  ASSERT_NE(plugin, nullptr);
  auto* core = static_cast<nvinfer1::IPluginV3OneCore*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kCORE));
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(core, nullptr);
  ASSERT_NE(build, nullptr);
  EXPECT_STREQ(core->getPluginName(), "LiteRtNvidiaArgMax");
  EXPECT_STREQ(core->getPluginVersion(), "1");
  EXPECT_EQ(build->getNbOutputs(), 1);

  nvinfer1::DataType in_type = nvinfer1::DataType::kFLOAT;
  nvinfer1::DataType out_type = nvinfer1::DataType::kHALF;
  EXPECT_EQ(build->getOutputDataTypes(&out_type, 1, &in_type, 1), 0);
  EXPECT_EQ(out_type, nvinfer1::DataType::kINT32);

  nvinfer1::DynamicPluginTensorDesc in_desc{};
  in_desc.desc.type = nvinfer1::DataType::kFLOAT;
  in_desc.desc.format = nvinfer1::TensorFormat::kLINEAR;
  in_desc.desc.dims = nvinfer1::Dims{2, {4, 512}};
  in_desc.max = in_desc.desc.dims;
  nvinfer1::DynamicPluginTensorDesc out_desc{};
  out_desc.desc.type = nvinfer1::DataType::kINT32;
  out_desc.desc.format = nvinfer1::TensorFormat::kLINEAR;
  out_desc.desc.dims = nvinfer1::Dims{1, {4}};
  out_desc.max = out_desc.desc.dims;
  EXPECT_GT(build->getWorkspaceSize(&in_desc, 1, &out_desc, 1), 0u);

  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaArgMax", "1", ""));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> from_null(
      creator->createPlugin("a", nullptr, nvinfer1::TensorRTPhase::kRUNTIME));
  EXPECT_NE(from_null, nullptr);
  nvinfer1::PluginFieldCollection empty{0, nullptr};
  std::unique_ptr<nvinfer1::IPluginV3> from_empty(
      creator->createPlugin("b", &empty, nvinfer1::TensorRTPhase::kRUNTIME));
  EXPECT_NE(from_empty, nullptr);
  int32_t bogus = 1;
  nvinfer1::PluginField extra{"bogus", &bogus, nvinfer1::PluginFieldType::kINT32,
                              1};
  nvinfer1::PluginFieldCollection non_empty{1, &extra};
  EXPECT_EQ(creator->createPlugin("c", &non_empty,
                                  nvinfer1::TensorRTPhase::kRUNTIME),
            nullptr);
}

TEST(ArgMaxHeadGraphTest, Int4PerChannelHeadAndArgMaxMatchReferenceWithTies) {
  constexpr int32_t kDim = 64;
  constexpr int32_t kVocab = 512;

  std::vector<int8_t> weights(static_cast<size_t>(kVocab) * kDim, 0);
  std::vector<float> scales(kVocab, 0.05f);
  for (int v = 0; v < kVocab; ++v) {
    for (int c = 0; c < kDim; ++c) {
      weights[static_cast<size_t>(v) * kDim + c] =
          static_cast<int8_t>(((v * 5 + c * 3) % 5) - 2);
    }
  }
  auto set_block = [&](int v, int c_begin, int c_end, int8_t val, float scale) {
    for (int c = 0; c < kDim; ++c) {
      weights[static_cast<size_t>(v) * kDim + c] = 0;
    }
    for (int c = c_begin; c < c_end; ++c) {
      weights[static_cast<size_t>(v) * kDim + c] = val;
    }
    scales[v] = scale;
  };
  // Row 0 (cols 0..15): exact tie at 7, 256 (block boundary), and 511 -> 7.
  set_block(7, 0, 16, 4, 1.0f);
  set_block(256, 0, 16, 4, 1.0f);
  set_block(511, 0, 16, 4, 1.0f);
  // Row 1 (cols 16..31): exact tie at 0 and 255 -> 0.
  set_block(0, 16, 32, 4, 1.0f);
  set_block(255, 16, 32, 4, 1.0f);
  // Row 2 (cols 32..47): cross-block tie at 255 and 256 -> 255.
  for (int c = 32; c < 48; ++c) {
    weights[static_cast<size_t>(255) * kDim + c] = 4;
    weights[static_cast<size_t>(256) * kDim + c] = 4;
  }
  // Row 3 (cols 48..63): FP32 scale/output resolution beats BF16 rounding
  // (64.064f vs 64.0f; both round to 64.0 in BF16 where ULP is 0.5) -> 384.
  set_block(383, 48, 64, 4, 1.0f);
  set_block(384, 48, 64, 4, 1.001f);

  const std::vector<uint8_t> packed = PackInt4(weights);
  const std::vector<int64_t> zps(kVocab, 0);

  for (int32_t rows : {1, 4}) {
    for (bool export_logits : {false, true}) {
      SCOPED_TRACE("rows=" + std::to_string(rows) +
                   " export_logits=" + std::to_string(export_logits));
      Graph graph;
      auto& x = graph.Input("hidden", kF32, {1, rows, kDim});
      auto& w = graph.Tensor("lm_head_w", kI4, {kVocab, kDim});
      SetWeightsFromUnownedBuffer(
          w.Weights(), litert::BufferRef<uint8_t>(packed.data(), packed.size()));
      w.SetQarams(
          MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, w));
      auto& logits = graph.Tensor("logits", kF32, {1, rows, kVocab});
      auto& fc = graph.Op(kLiteRtOpCodeTflFullyConnected, {&x, &w}, {&logits});
      tflite::FullyConnectedOptionsT fc_opts;
      fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
      fc_opts.weights_format =
          tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
      fc_opts.keep_num_dims = true;
      fc_opts.asymmetric_quantize_inputs = false;
      tflite::BuiltinOptionsUnion fc_u;
      fc_u.Set(std::move(fc_opts));
      litert::internal::SetTflOptions(fc, std::move(fc_u));

      auto& axis = graph.Constant("axis", {-1});
      auto& draft_ids = graph.Tensor("draft_ids", kI32, {1, rows});
      auto& argmax =
          graph.Op(kLiteRtOpCodeTflArgMax, {&logits, &axis}, {&draft_ids});
      tflite::ArgMaxOptionsT argmax_opts;
      argmax_opts.output_type = tflite::TensorType_INT32;
      tflite::BuiltinOptionsUnion argmax_u;
      argmax_u.Set(std::move(argmax_opts));
      litert::internal::SetTflOptions(argmax, std::move(argmax_u));

      if (export_logits) {
        graph.Output(logits);
      }
      graph.Output(draft_ids);

      std::vector<size_t> out_bytes;
      if (export_logits) {
        out_bytes.push_back(static_cast<size_t>(rows) * kVocab * sizeof(float));
      }
      out_bytes.push_back(static_cast<size_t>(rows) * sizeof(int32_t));

      Engine engine;
      ASSERT_NO_FATAL_FAILURE(engine.Build(
          graph, {static_cast<size_t>(rows) * kDim * sizeof(float)},
          out_bytes));
      EXPECT_NE(engine.layers().find("cuda_subbyte_gemv_"), std::string::npos)
          << engine.layers();
      EXPECT_NE(engine.layers().find("cuda_argmax_"), std::string::npos)
          << engine.layers();

      std::vector<float> host_x(static_cast<size_t>(rows) * kDim, 0.0f);
      for (int r = 0; r < rows; ++r) {
        for (int c = r * 16; c < (r + 1) * 16; ++c) {
          host_x[static_cast<size_t>(r) * kDim + c] = 1.0f;
        }
      }
      engine.SetInput(0, host_x);
      ASSERT_NO_FATAL_FAILURE(engine.Run());

      const std::vector<float> ref_logits =
          ReferenceLogits(host_x, weights, scales, rows, kDim, kVocab);
      const std::vector<int32_t> ref_ids =
          ReferenceArgMax(ref_logits, rows, kVocab);
      const std::vector<int32_t> expected_ids =
          rows == 1 ? std::vector<int32_t>{7}
                    : std::vector<int32_t>{7, 0, 255, 384};
      ASSERT_EQ(ref_ids, expected_ids);

      const int id_out_index = export_logits ? 1 : 0;
      EXPECT_EQ(engine.Output<int32_t>(id_out_index), ref_ids);
      if (export_logits) {
        const auto got_logits = engine.Output<float>(0);
        ASSERT_EQ(got_logits.size(), ref_logits.size());
        for (size_t i = 0; i < ref_logits.size(); ++i) {
          EXPECT_NEAR(got_logits[i], ref_logits[i], 1e-4f) << "index=" << i;
        }
      }
    }
  }
}

TEST(ArgMaxHeadGraphTest, Int64OutputAndScalarShapeWork) {
  constexpr int32_t kVocab = 300;
  // 1D [kVocab] -> scalar {} INT64.
  Graph graph;
  auto& logits = graph.Input("logits", kF32, {kVocab});
  auto& axis = graph.Constant("axis", {0});
  auto& out = graph.Tensor("idx", kI64, {});
  auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax, {&logits, &axis}, {&out});
  tflite::ArgMaxOptionsT argmax_opts;
  argmax_opts.output_type = tflite::TensorType_INT64;
  tflite::BuiltinOptionsUnion argmax_u;
  argmax_u.Set(std::move(argmax_opts));
  litert::internal::SetTflOptions(argmax, std::move(argmax_u));
  graph.Output(out);

  Engine engine;
  ASSERT_NO_FATAL_FAILURE(
      engine.Build(graph, {kVocab * sizeof(float)}, {sizeof(int64_t)}));
  EXPECT_NE(engine.layers().find("cuda_argmax_"), std::string::npos)
      << engine.layers();

  std::vector<float> host_logits(kVocab, -2.0f);
  host_logits[123] = 5.5f;
  host_logits[299] = 5.5f;  // Tie: must pick 123.
  engine.SetInput(0, host_logits);
  ASSERT_NO_FATAL_FAILURE(engine.Run());
  const auto got = engine.Output<int64_t>(0);
  ASSERT_EQ(got.size(), 1u);
  EXPECT_EQ(got[0], 123);
}

}  // namespace
