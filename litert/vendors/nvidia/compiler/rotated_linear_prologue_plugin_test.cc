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

#include "litert/vendors/nvidia/compiler/rotated_linear_prologue_plugin.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = rotated_linear_prologue_reference;

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

uint32_t FloatBits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      ADD_FAILURE() << "TensorRT-RTX: " << message;
    }
  }
};

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  bool Allocate(size_t bytes) {
    if (bytes == 0) return true;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }
};

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ~ScopedStream() {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
    static_cast<void>(cudaGetLastError());
  }
  bool Create() {
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
};

class DeterministicRng {
 public:
  explicit DeterministicRng(uint32_t seed) : state_(seed) {}
  float NextSigned() {
    state_ = state_ * 1664525u + 1013904223u;
    const int32_t centered =
        static_cast<int32_t>((state_ >> 8) & 0xfffu) - 2048;
    return static_cast<float>(centered) / 2048.0f;
  }

 private:
  uint32_t state_;
};

std::vector<float> MakeNonSymmetricMatrix(int32_t n, uint32_t seed) {
  DeterministicRng rng(seed);
  std::vector<float> mat(static_cast<size_t>(n) * static_cast<size_t>(n));
  const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      const float skew = r < c ? 0.65f : (r > c ? -0.45f : 0.25f);
      mat[static_cast<size_t>(r) * n + c] =
          (rng.NextSigned() * 0.5f + skew) * inv_sqrt_n;
    }
  }
  return mat;
}

std::vector<float> TransposeMatrix(const std::vector<float>& mat, int32_t n) {
  std::vector<float> out(mat.size());
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      out[static_cast<size_t>(c) * n + r] = mat[static_cast<size_t>(r) * n + c];
    }
  }
  return out;
}

struct PluginCase {
  nvinfer1::Dims x_dims;
  int32_t rows;
  int32_t input_size;
  int32_t d;
  bool two_stage;
  int32_t quant;
  int32_t emit;
  bool emit_row_scale = true;
  bool emit_row_sum = true;
};

struct PluginOutputs {
  std::vector<uint16_t> activation;
  std::vector<float> row_scale;
  std::vector<float> row_sum;
};

// Builds a TensorRT engine with one LiteRtNvidiaRotatedLinearPrologue layer,
// serializes and deserializes it (exercising plugin creator registration and
// round-trip serialization), then runs it on a plain context and optionally
// runs 3x (plain, capture, replay) under kWHOLE_GRAPH_CAPTURE.
void BuildAndRunPlugin(const PluginCase& c, const std::vector<uint16_t>& x_bf16,
                       const std::vector<float>& rot_d,
                       const std::vector<float>& rot_m,
                       bool verify_whole_graph_capture,
                       PluginOutputs* out_plain) {
  EnsureSubbyteGemvPluginRegistered();
  const size_t total =
      static_cast<size_t>(c.rows) * static_cast<size_t>(c.input_size);
  ASSERT_EQ(x_bf16.size(), total);

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);

  auto* x_input = network->addInput("x", nvinfer1::DataType::kBF16, c.x_dims);
  ASSERT_NE(x_input, nullptr);

  std::vector<nvinfer1::ITensor*> plugin_inputs = {x_input};
  if (c.d > 0) {
    ASSERT_EQ(rot_d.size(),
              static_cast<size_t>(c.d) * static_cast<size_t>(c.d));
    nvinfer1::Weights rd_weights{nvinfer1::DataType::kFLOAT, rot_d.data(),
                                 static_cast<int64_t>(rot_d.size())};
    auto* rd_layer =
        network->addConstant(nvinfer1::Dims{2, {c.d, c.d}}, rd_weights);
    ASSERT_NE(rd_layer, nullptr);
    plugin_inputs.push_back(rd_layer->getOutput(0));
  }
  if (c.two_stage) {
    const int32_t m = c.input_size / c.d;
    ASSERT_EQ(rot_m.size(), static_cast<size_t>(m) * static_cast<size_t>(m));
    nvinfer1::Weights rm_weights{nvinfer1::DataType::kFLOAT, rot_m.data(),
                                 static_cast<int64_t>(rot_m.size())};
    auto* rm_layer =
        network->addConstant(nvinfer1::Dims{2, {m, m}}, rm_weights);
    ASSERT_NE(rm_layer, nullptr);
    plugin_inputs.push_back(rm_layer->getOutput(0));
  }

  std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateRotatedLinearProloguePlugin(
      c.d, c.two_stage, c.quant, c.emit, c.emit_row_scale, c.emit_row_sum));
  ASSERT_NE(plugin, nullptr);
  auto* plugin_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, plugin_inputs.data(),
      static_cast<int32_t>(plugin_inputs.size()), *plugin);
  ASSERT_NE(plugin_layer, nullptr);
  const int32_t expected_outputs =
      1 + (c.emit_row_scale ? 1 : 0) + (c.emit_row_sum ? 1 : 0);
  ASSERT_EQ(plugin_layer->getNbOutputs(), expected_outputs);

  auto* act_out = plugin_layer->getOutput(0);
  auto* scale_out = c.emit_row_scale ? plugin_layer->getOutput(1) : nullptr;
  auto* sum_out = c.emit_row_sum
                      ? plugin_layer->getOutput(1 + (c.emit_row_scale ? 1 : 0))
                      : nullptr;
  ASSERT_NE(act_out, nullptr);
  EXPECT_EQ(act_out->getType(), nvinfer1::DataType::kBF16);
  const nvinfer1::Dims act_dims = act_out->getDimensions();
  ASSERT_EQ(act_dims.nbDims, c.x_dims.nbDims);
  for (int32_t i = 0; i < c.x_dims.nbDims; ++i) {
    EXPECT_EQ(act_dims.d[i], c.x_dims.d[i]);
  }
  act_out->setName("activation");
  network->markOutput(*act_out);

  if (scale_out != nullptr) {
    EXPECT_EQ(scale_out->getType(), nvinfer1::DataType::kFLOAT);
    const nvinfer1::Dims scale_dims = scale_out->getDimensions();
    ASSERT_EQ(scale_dims.nbDims, c.x_dims.nbDims);
    for (int32_t i = 0; i < c.x_dims.nbDims; ++i) {
      const int64_t expected_scalar_dim =
          (i + 1 == c.x_dims.nbDims) ? 1 : c.x_dims.d[i];
      EXPECT_EQ(scale_dims.d[i], expected_scalar_dim);
    }
    scale_out->setName("row_scale");
    network->markOutput(*scale_out);
  }
  if (sum_out != nullptr) {
    EXPECT_EQ(sum_out->getType(), nvinfer1::DataType::kFLOAT);
    const nvinfer1::Dims sum_dims = sum_out->getDimensions();
    ASSERT_EQ(sum_dims.nbDims, c.x_dims.nbDims);
    for (int32_t i = 0; i < c.x_dims.nbDims; ++i) {
      const int64_t expected_scalar_dim =
          (i + 1 == c.x_dims.nbDims) ? 1 : c.x_dims.d[i];
      EXPECT_EQ(sum_dims.d[i], expected_scalar_dim);
    }
    sum_out->setName("row_sum");
    network->markOutput(*sum_out);
  }

  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  network.reset();
  plugin.reset();

  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  ASSERT_NE(engine, nullptr);

  ScopedDeviceBuffer d_x;
  ScopedDeviceBuffer d_act;
  ScopedDeviceBuffer d_scale;
  ScopedDeviceBuffer d_sum;
  const size_t act_bytes = total * sizeof(uint16_t);
  const size_t row_bytes = static_cast<size_t>(c.rows) * sizeof(float);
  ASSERT_TRUE(d_x.Allocate(act_bytes));
  ASSERT_TRUE(d_act.Allocate(act_bytes));
  if (c.emit_row_scale) ASSERT_TRUE(d_scale.Allocate(row_bytes));
  if (c.emit_row_sum) ASSERT_TRUE(d_sum.Allocate(row_bytes));
  ASSERT_EQ(
      cudaMemcpy(d_x.ptr, x_bf16.data(), act_bytes, cudaMemcpyHostToDevice),
      cudaSuccess);

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  out_plain->activation.assign(total, 0);
  out_plain->row_scale.assign(
      c.emit_row_scale ? static_cast<size_t>(c.rows) : 0, 0.0f);
  out_plain->row_sum.assign(c.emit_row_sum ? static_cast<size_t>(c.rows) : 0,
                            0.0f);
  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    ASSERT_TRUE(plain->setTensorAddress("x", d_x.ptr));
    ASSERT_TRUE(plain->setTensorAddress("activation", d_act.ptr));
    if (c.emit_row_scale) {
      ASSERT_TRUE(plain->setTensorAddress("row_scale", d_scale.ptr));
    }
    if (c.emit_row_sum) {
      ASSERT_TRUE(plain->setTensorAddress("row_sum", d_sum.ptr));
    }
    ASSERT_EQ(cudaMemsetAsync(d_act.ptr, 0, act_bytes, stream.stream),
              cudaSuccess);
    if (c.emit_row_scale) {
      ASSERT_EQ(cudaMemsetAsync(d_scale.ptr, 0, row_bytes, stream.stream),
                cudaSuccess);
    }
    if (c.emit_row_sum) {
      ASSERT_EQ(cudaMemsetAsync(d_sum.ptr, 0, row_bytes, stream.stream),
                cudaSuccess);
    }
    ASSERT_TRUE(plain->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_plain->activation.data(), d_act.ptr, act_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    if (c.emit_row_scale) {
      ASSERT_EQ(cudaMemcpy(out_plain->row_scale.data(), d_scale.ptr, row_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    if (c.emit_row_sum) {
      ASSERT_EQ(cudaMemcpy(out_plain->row_sum.data(), d_sum.ptr, row_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
  }

  if (!verify_whole_graph_capture) {
    return;
  }

  std::vector<uint16_t> cap_act(total, 0);
  std::vector<float> cap_scale(
      c.emit_row_scale ? static_cast<size_t>(c.rows) : 0, 0.0f);
  std::vector<float> cap_sum(c.emit_row_sum ? static_cast<size_t>(c.rows) : 0,
                             0.0f);
  {
    // TensorRT-RTX kWHOLE_GRAPH_CAPTURE leaves small internal host allocations
    // that HeapLeakChecker flags; scope the disabler strictly to the
    // capture execution block.
    absl::LeakCheckDisabler leak_disabler;
    std::unique_ptr<nvinfer1::IRuntimeConfig> runtime_config(
        engine->createRuntimeConfig());
    ASSERT_NE(runtime_config, nullptr);
    ASSERT_TRUE(runtime_config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    std::unique_ptr<nvinfer1::IExecutionContext> captured(
        engine->createExecutionContext(runtime_config.get()));
    ASSERT_NE(captured, nullptr);
    ASSERT_TRUE(captured->setTensorAddress("x", d_x.ptr));
    ASSERT_TRUE(captured->setTensorAddress("activation", d_act.ptr));
    if (c.emit_row_scale) {
      ASSERT_TRUE(captured->setTensorAddress("row_scale", d_scale.ptr));
    }
    if (c.emit_row_sum) {
      ASSERT_TRUE(captured->setTensorAddress("row_sum", d_sum.ptr));
    }

    // Call 0 = plain, call 1 = capture, call 2 = replay.
    for (int call = 0; call < 3; ++call) {
      ASSERT_EQ(cudaMemsetAsync(d_act.ptr, 0, act_bytes, stream.stream),
                cudaSuccess)
          << "before call " << call;
      if (c.emit_row_scale) {
        ASSERT_EQ(cudaMemsetAsync(d_scale.ptr, 0, row_bytes, stream.stream),
                  cudaSuccess)
            << "before call " << call;
      }
      if (c.emit_row_sum) {
        ASSERT_EQ(cudaMemsetAsync(d_sum.ptr, 0, row_bytes, stream.stream),
                  cudaSuccess)
            << "before call " << call;
      }
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "before call " << call;
      ASSERT_TRUE(captured->enqueueV3(stream.stream))
          << "enqueueV3 failed on call " << call;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "cudaStreamSynchronize failed on call " << call;
    }

    ASSERT_EQ(cudaMemcpy(cap_act.data(), d_act.ptr, act_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    if (c.emit_row_scale) {
      ASSERT_EQ(cudaMemcpy(cap_scale.data(), d_scale.ptr, row_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    if (c.emit_row_sum) {
      ASSERT_EQ(cudaMemcpy(cap_sum.data(), d_sum.ptr, row_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
  }

  EXPECT_EQ(cap_act, out_plain->activation);
  ASSERT_EQ(cap_scale.size(), out_plain->row_scale.size());
  ASSERT_EQ(cap_sum.size(), out_plain->row_sum.size());
  for (size_t r = 0; r < cap_scale.size(); ++r) {
    EXPECT_EQ(FloatBits(cap_scale[r]), FloatBits(out_plain->row_scale[r]))
        << "captured row_scale mismatch at row " << r;
  }
  for (size_t r = 0; r < cap_sum.size(); ++r) {
    EXPECT_EQ(FloatBits(cap_sum[r]), FloatBits(out_plain->row_sum[r]))
        << "captured row_sum mismatch at row " << r;
  }
}

void VerifyBitExactAgainstReference(const PluginCase& c,
                                    const std::vector<uint16_t>& x_bf16,
                                    const std::vector<float>& rot_d,
                                    const std::vector<float>& rot_m,
                                    const PluginOutputs& got,
                                    bool check_transpose_control) {
  const ref::Shape ref_shape = {c.rows,  c.input_size, c.d, c.two_stage ? 1 : 0,
                                c.quant, c.emit};
  const ref::Output expected = ref::RunPrologue(
      ref_shape, x_bf16.data(), c.d > 0 ? rot_d.data() : nullptr,
      c.two_stage ? rot_m.data() : nullptr);

  ASSERT_EQ(got.activation.size(), expected.activation_bf16.size());
  if (c.emit_row_scale) {
    ASSERT_EQ(got.row_scale.size(), expected.row_scale.size());
    for (int32_t r = 0; r < c.rows; ++r) {
      ASSERT_EQ(FloatBits(got.row_scale[static_cast<size_t>(r)]),
                FloatBits(expected.row_scale[static_cast<size_t>(r)]))
          << "row_scale mismatch at row " << r;
    }
  } else {
    EXPECT_TRUE(got.row_scale.empty());
  }
  if (c.emit_row_sum) {
    ASSERT_EQ(got.row_sum.size(), expected.row_sum.size());
    for (int32_t r = 0; r < c.rows; ++r) {
      ASSERT_EQ(FloatBits(got.row_sum[static_cast<size_t>(r)]),
                FloatBits(expected.row_sum[static_cast<size_t>(r)]))
          << "row_sum mismatch at row " << r;
    }
  } else {
    EXPECT_TRUE(got.row_sum.empty());
  }
  for (size_t i = 0; i < got.activation.size(); ++i) {
    ASSERT_EQ(got.activation[i], expected.activation_bf16[i])
        << "activation mismatch at element " << i;
  }

  if (check_transpose_control) {
    if (c.d > 1) {
      const std::vector<float> rot_d_t = TransposeMatrix(rot_d, c.d);
      const ref::Output transposed =
          ref::RunPrologue(ref_shape, x_bf16.data(), rot_d_t.data(),
                           c.two_stage ? rot_m.data() : nullptr);
      EXPECT_NE(got.activation, transposed.activation_bf16)
          << "rot_d transpose control failed to differ";
    }
    if (c.two_stage && c.input_size / c.d > 1) {
      const int32_t m = c.input_size / c.d;
      const std::vector<float> rot_m_t = TransposeMatrix(rot_m, m);
      const ref::Output transposed = ref::RunPrologue(
          ref_shape, x_bf16.data(), rot_d.data(), rot_m_t.data());
      EXPECT_NE(got.activation, transposed.activation_bf16)
          << "rot_m transpose control failed to differ";
    }
  }
}

TEST(RotatedLinearProloguePluginTest, RejectsInvalidFactoryAndCreatorArgs) {
  EnsureSubbyteGemvPluginRegistered();
  EXPECT_TRUE(RotatedLinearPrologueEnabled());
  // Factory checks.
  EXPECT_NE(
      std::unique_ptr<nvinfer1::IPluginV3>(CreateRotatedLinearProloguePlugin(
          0, false, kLiteRtNvidiaRotatedLinearQuantMain)),
      nullptr);
  EXPECT_NE(
      std::unique_ptr<nvinfer1::IPluginV3>(CreateRotatedLinearProloguePlugin(
          16, true, kLiteRtNvidiaRotatedLinearQuantAll,
          kLiteRtNvidiaRotatedLinearEmitInteger)),
      nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(
                0, true, kLiteRtNvidiaRotatedLinearQuantMain),
            nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(
                -1, false, kLiteRtNvidiaRotatedLinearQuantMain),
            nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(
                257, false, kLiteRtNvidiaRotatedLinearQuantMain),
            nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(16, false, -1), nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(16, false, 3), nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(
                16, false, kLiteRtNvidiaRotatedLinearQuantMain, -1),
            nullptr);
  EXPECT_EQ(CreateRotatedLinearProloguePlugin(
                16, false, kLiteRtNvidiaRotatedLinearQuantMain, 2),
            nullptr);

  // Registry lookup + creator checks.
  auto* registry = getPluginRegistry();
  ASSERT_NE(registry, nullptr);
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      registry->getCreator("LiteRtNvidiaRotatedLinearPrologue", "1", ""));
  ASSERT_NE(creator, nullptr);

  EXPECT_EQ(
      creator->createPlugin("p", nullptr, nvinfer1::TensorRTPhase::kBUILD),
      nullptr);

  int32_t d = 16;
  int32_t two_stage = 1;
  int32_t quant = kLiteRtNvidiaRotatedLinearQuantMain;
  int32_t emit = kLiteRtNvidiaRotatedLinearEmitInteger;

  // Missing required field (`quant`).
  std::array<nvinfer1::PluginField, 2> missing_quant = {{
      {"d", &d, nvinfer1::PluginFieldType::kINT32, 1},
      {"two_stage", &two_stage, nvinfer1::PluginFieldType::kINT32, 1},
  }};
  nvinfer1::PluginFieldCollection fc_missing{
      static_cast<int32_t>(missing_quant.size()), missing_quant.data()};
  EXPECT_EQ(
      creator->createPlugin("p", &fc_missing, nvinfer1::TensorRTPhase::kBUILD),
      nullptr);

  // Wrong type for `emit`.
  float bad_emit = 1.0f;
  std::array<nvinfer1::PluginField, 4> bad_type_fields = {{
      {"d", &d, nvinfer1::PluginFieldType::kINT32, 1},
      {"two_stage", &two_stage, nvinfer1::PluginFieldType::kINT32, 1},
      {"quant", &quant, nvinfer1::PluginFieldType::kINT32, 1},
      {"emit", &bad_emit, nvinfer1::PluginFieldType::kFLOAT32, 1},
  }};
  nvinfer1::PluginFieldCollection fc_bad_type{
      static_cast<int32_t>(bad_type_fields.size()), bad_type_fields.data()};
  EXPECT_EQ(
      creator->createPlugin("p", &fc_bad_type, nvinfer1::TensorRTPhase::kBUILD),
      nullptr);

  // Valid with explicit `emit` / `emit_row_scale` / `emit_row_sum`, and valid
  // with omitted optional fields (defaults to 0 -> 1 output).
  int32_t emit_row_scale = 1;
  int32_t emit_row_sum = 1;
  std::array<nvinfer1::PluginField, 6> valid_fields = {{
      {"d", &d, nvinfer1::PluginFieldType::kINT32, 1},
      {"two_stage", &two_stage, nvinfer1::PluginFieldType::kINT32, 1},
      {"quant", &quant, nvinfer1::PluginFieldType::kINT32, 1},
      {"emit", &emit, nvinfer1::PluginFieldType::kINT32, 1},
      {"emit_row_scale", &emit_row_scale, nvinfer1::PluginFieldType::kINT32, 1},
      {"emit_row_sum", &emit_row_sum, nvinfer1::PluginFieldType::kINT32, 1},
  }};
  nvinfer1::PluginFieldCollection fc_valid{
      static_cast<int32_t>(valid_fields.size()), valid_fields.data()};
  std::unique_ptr<nvinfer1::IPluginV3> p_three(
      creator->createPlugin("p", &fc_valid, nvinfer1::TensorRTPhase::kBUILD));
  ASSERT_NE(p_three, nullptr);
  EXPECT_EQ(static_cast<nvinfer1::IPluginV3OneBuild*>(
                p_three->getCapabilityInterface(
                    nvinfer1::PluginCapabilityType::kBUILD))
                ->getNbOutputs(),
            3);

  nvinfer1::PluginFieldCollection fc_default_emit{3, valid_fields.data()};
  std::unique_ptr<nvinfer1::IPluginV3> p_one(creator->createPlugin(
      "p", &fc_default_emit, nvinfer1::TensorRTPhase::kBUILD));
  ASSERT_NE(p_one, nullptr);
  EXPECT_EQ(
      static_cast<nvinfer1::IPluginV3OneBuild*>(
          p_one->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD))
          ->getNbOutputs(),
      1);

  // Reject out-of-range emit_row_scale / emit_row_sum.
  int32_t bad_flag = 2;
  std::array<nvinfer1::PluginField, 4> bad_scale_flag = {{
      {"d", &d, nvinfer1::PluginFieldType::kINT32, 1},
      {"two_stage", &two_stage, nvinfer1::PluginFieldType::kINT32, 1},
      {"quant", &quant, nvinfer1::PluginFieldType::kINT32, 1},
      {"emit_row_scale", &bad_flag, nvinfer1::PluginFieldType::kINT32, 1},
  }};
  nvinfer1::PluginFieldCollection fc_bad_scale{
      static_cast<int32_t>(bad_scale_flag.size()), bad_scale_flag.data()};
  EXPECT_EQ(creator->createPlugin("p", &fc_bad_scale,
                                  nvinfer1::TensorRTPhase::kBUILD),
            nullptr);

  std::array<nvinfer1::PluginField, 4> bad_sum_flag = {{
      {"d", &d, nvinfer1::PluginFieldType::kINT32, 1},
      {"two_stage", &two_stage, nvinfer1::PluginFieldType::kINT32, 1},
      {"quant", &quant, nvinfer1::PluginFieldType::kINT32, 1},
      {"emit_row_sum", &bad_flag, nvinfer1::PluginFieldType::kINT32, 1},
  }};
  nvinfer1::PluginFieldCollection fc_bad_sum{
      static_cast<int32_t>(bad_sum_flag.size()), bad_sum_flag.data()};
  EXPECT_EQ(
      creator->createPlugin("p", &fc_bad_sum, nvinfer1::TensorRTPhase::kBUILD),
      nullptr);

  // Direct enqueue() pointer-aliasing rejection (runs without GPU).
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      p_three->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  nvinfer1::PluginTensorDesc in_desc[3] = {};
  in_desc[0].dims = nvinfer1::Dims{2, {4, 128}};
  in_desc[0].type = nvinfer1::DataType::kBF16;
  in_desc[1].dims = nvinfer1::Dims{2, {16, 16}};
  in_desc[1].type = nvinfer1::DataType::kFLOAT;
  in_desc[2].dims = nvinfer1::Dims{2, {8, 8}};
  in_desc[2].type = nvinfer1::DataType::kFLOAT;
  int dummy_in0 = 0, dummy_in1 = 0, dummy_in2 = 0;
  int dummy_out0 = 0, dummy_out1 = 0, dummy_out2 = 0;
  const void* in_ptrs[3] = {&dummy_in0, &dummy_in1, &dummy_in2};
  // Output aliases input 0.
  void* alias_in0[3] = {&dummy_in0, &dummy_out1, &dummy_out2};
  EXPECT_NE(
      runtime->enqueue(in_desc, nullptr, in_ptrs, alias_in0, nullptr, nullptr),
      0);
  // Output 1 aliases input 1.
  void* alias_in1[3] = {&dummy_out0, &dummy_in1, &dummy_out2};
  EXPECT_NE(
      runtime->enqueue(in_desc, nullptr, in_ptrs, alias_in1, nullptr, nullptr),
      0);
  // Output 2 aliases output 1.
  void* alias_out12[3] = {&dummy_out0, &dummy_out1, &dummy_out1};
  EXPECT_NE(runtime->enqueue(in_desc, nullptr, in_ptrs, alias_out12, nullptr,
                             nullptr),
            0);
  // Null output pointer rejected.
  void* null_out[3] = {&dummy_out0, nullptr, &dummy_out2};
  EXPECT_NE(
      runtime->enqueue(in_desc, nullptr, in_ptrs, null_out, nullptr, nullptr),
      0);
}

TEST(RotatedLinearProloguePluginTest, SerializesAndMatchesReferenceBitExact) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  const PluginCase cases[] = {
      // Unrotated (1 input), 1-output (activation only) and 3-output.
      {nvinfer1::Dims{3, {1, 1, 96}}, 1, 96, 0, false,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, false},
      {nvinfer1::Dims{3, {1, 128, 96}}, 128, 96, 0, false,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitInteger, true, true},
      // 1-stage rotation (2 inputs), 1-output and 2-output (row_sum only).
      {nvinfer1::Dims{2, {1, 64}}, 1, 64, 16, false,
       kLiteRtNvidiaRotatedLinearQuantNone,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, false},
      {nvinfer1::Dims{4, {2, 1, 3, 64}}, 6, 64, 16, false,
       kLiteRtNvidiaRotatedLinearQuantAll,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, true},
      // 2-stage rotation (3 inputs), 1-, 2-, and 3-output configs across modes.
      {nvinfer1::Dims{3, {1, 1, 128}}, 1, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantNone,
       kLiteRtNvidiaRotatedLinearEmitInteger, true, false},
      {nvinfer1::Dims{3, {1, 1, 128}}, 1, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, false},
      {nvinfer1::Dims{3, {1, 128, 128}}, 128, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, true},
      {nvinfer1::Dims{3, {1, 128, 128}}, 128, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitInteger, true, true},
      {nvinfer1::Dims{3, {1, 128, 108}}, 128, 108, 12, true,
       kLiteRtNvidiaRotatedLinearQuantAll,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, true},
      {nvinfer1::Dims{3, {1, 3, 108}}, 3, 108, 12, true,
       kLiteRtNvidiaRotatedLinearQuantAll,
       kLiteRtNvidiaRotatedLinearEmitInteger, true, true},
  };

  DeterministicRng rng(7777u);
  for (size_t idx = 0; idx < std::size(cases); ++idx) {
    const PluginCase& c = cases[idx];
    SCOPED_TRACE(::testing::Message()
                 << "case=" << idx << " rows=" << c.rows << " I="
                 << c.input_size << " d=" << c.d << " two_stage=" << c.two_stage
                 << " quant=" << c.quant << " emit=" << c.emit);
    std::vector<uint16_t> x(static_cast<size_t>(c.rows) * c.input_size);
    for (uint16_t& v : x) {
      v = ref::FloatToBf16Bits(rng.NextSigned() * 3.0f);
    }
    const std::vector<float> rot_d =
        c.d > 0
            ? MakeNonSymmetricMatrix(c.d, 1000u + static_cast<uint32_t>(idx))
            : std::vector<float>{};
    const int32_t m = c.d > 0 ? c.input_size / c.d : 0;
    const std::vector<float> rot_m =
        c.two_stage
            ? MakeNonSymmetricMatrix(m, 2000u + static_cast<uint32_t>(idx))
            : std::vector<float>{};

    PluginOutputs got;
    BuildAndRunPlugin(c, x, rot_d, rot_m,
                      /*verify_whole_graph_capture=*/false, &got);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    VerifyBitExactAgainstReference(c, x, rot_d, rot_m, got,
                                   /*check_transpose_control=*/true);
  }
}

TEST(RotatedLinearProloguePluginTest, WholeGraphCaptureMatchesUncaptured) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  const PluginCase capture_cases[] = {
      // Decode (1 row), 2-stage QuantMain emit=0, 1-output (production path).
      {nvinfer1::Dims{3, {1, 1, 128}}, 1, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, false},
      // Prefill (128 rows), 2-stage QuantMain emit=0, 2-output (centered INT2).
      {nvinfer1::Dims{3, {1, 128, 128}}, 128, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, true},
      // Prefill (128 rows), 2-stage QuantAll emit=1, 3-output.
      {nvinfer1::Dims{3, {1, 128, 128}}, 128, 128, 16, true,
       kLiteRtNvidiaRotatedLinearQuantAll,
       kLiteRtNvidiaRotatedLinearEmitInteger, true, true},
      // Unrotated (1 input), QuantMain emit=0, 1-output.
      {nvinfer1::Dims{3, {1, 4, 96}}, 4, 96, 0, false,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, false},
      // Max input size (I = 8192 -> 64 KiB dynamic smem opt-in under capture).
      {nvinfer1::Dims{3, {1, 2, 8192}}, 2, 8192, 64, true,
       kLiteRtNvidiaRotatedLinearQuantMain,
       kLiteRtNvidiaRotatedLinearEmitDequantized, false, false},
  };

  DeterministicRng rng(31415u);
  for (size_t idx = 0; idx < std::size(capture_cases); ++idx) {
    const PluginCase& c = capture_cases[idx];
    SCOPED_TRACE(::testing::Message()
                 << "capture_case=" << idx << " rows=" << c.rows << " I="
                 << c.input_size << " d=" << c.d << " two_stage=" << c.two_stage
                 << " quant=" << c.quant << " emit=" << c.emit);
    std::vector<uint16_t> x(static_cast<size_t>(c.rows) * c.input_size);
    for (uint16_t& v : x) {
      v = ref::FloatToBf16Bits(rng.NextSigned() * 2.5f);
    }
    const std::vector<float> rot_d =
        c.d > 0
            ? MakeNonSymmetricMatrix(c.d, 3000u + static_cast<uint32_t>(idx))
            : std::vector<float>{};
    const int32_t m = c.d > 0 ? c.input_size / c.d : 0;
    const std::vector<float> rot_m =
        c.two_stage
            ? MakeNonSymmetricMatrix(m, 4000u + static_cast<uint32_t>(idx))
            : std::vector<float>{};

    PluginOutputs got;
    BuildAndRunPlugin(c, x, rot_d, rot_m,
                      /*verify_whole_graph_capture=*/true, &got);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    VerifyBitExactAgainstReference(c, x, rot_d, rot_m, got,
                                   /*check_transpose_control=*/true);
  }
}

}  // namespace
}  // namespace litert::nvidia
