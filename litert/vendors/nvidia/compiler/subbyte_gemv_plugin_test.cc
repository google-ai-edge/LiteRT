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

#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace litert::nvidia {
namespace {

// The CUDA GEMM's error against double precision, relative to a row's norm:
// BF16 rounding alone is about 1.7e-3 on the fp16 kernel; the int8 kernel,
// the default (LITERT_NVIDIA_GEMM_INT8 unset or not "0"), quantizes the
// activations to int8 per block of 128 input dims and lands near 4e-3.
double GemmTolerance() {
  const char* value = std::getenv("LITERT_NVIDIA_GEMM_INT8");
  return value != nullptr && std::strcmp(value, "0") == 0 ? 3.0e-3 : 1.0e-2;
}

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      ADD_FAILURE() << "TensorRT-RTX: " << message;
    }
  }
};

uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

TEST(SubbyteGemvPluginTest, SerializesAndMatchesReference) {
  // {bit width, output channels, input channels}. Include Gemma 4 12B's
  // INT4 feed-forward projections and its 480 MiB vocabulary projection.
  // The latter exercises large packed constants through engine serialization,
  // not just a direct kernel launch. The odd row count covers a partial CTA.
  constexpr std::array<std::array<int32_t, 3>, 8> kCases = {{
      {2, 8, 64},
      {4, 8, 64},
      {8, 8, 64},
      {8, 1536, 256},
      {4, 9, 3840},
      {4, 15360, 3840},
      {4, 3840, 15360},
      {4, 262144, 3840},
  }};
  for (const auto& [bit_width, kRows, kColumns] : kCases) {
    SCOPED_TRACE(::testing::Message() << "bit_width=" << bit_width << " rows="
                                      << kRows << " columns=" << kColumns);
    const int values_per_byte = 8 / bit_width;
    const int value_count = 1 << bit_width;
    std::vector<uint16_t> activation(kColumns);
    std::vector<uint8_t> packed(kRows * kColumns / values_per_byte, 0);
    std::vector<uint16_t> scales(kRows);
    for (int column = 0; column < kColumns; ++column) {
      activation[column] =
          FloatToBf16Bits(static_cast<float>((column * 7) % 23 - 11) / 8.0f);
    }
    for (int row = 0; row < kRows; ++row) {
      scales[row] = FloatToBf16Bits(0.125f * static_cast<float>(row % 8 + 1));
      for (int column = 0; column < kColumns; ++column) {
        const int8_t value =
            static_cast<int8_t>((row + 3 * column) & (value_count - 1)) -
            value_count / 2;
        const size_t index = static_cast<size_t>(row) * kColumns + column;
        packed[index / values_per_byte] |=
            (static_cast<uint8_t>(value) & (value_count - 1))
            << (bit_width * (index % values_per_byte));
      }
    }

    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(/*flags=*/0));
    ASSERT_NE(network, nullptr);
    auto* activation_input =
        network->addInput("activation", nvinfer1::DataType::kBF16,
                          nvinfer1::Dims{4, {1, 1, 1, kColumns}});
    ASSERT_NE(activation_input, nullptr);

    nvinfer1::Weights packed_weights{nvinfer1::DataType::kINT8, packed.data(),
                                     static_cast<int64_t>(packed.size())};
    auto* packed_layer = network->addConstant(
        nvinfer1::Dims{1, {static_cast<int32_t>(packed.size())}},
        packed_weights);
    ASSERT_NE(packed_layer, nullptr);
    nvinfer1::Weights scale_weights{nvinfer1::DataType::kBF16, scales.data(),
                                    static_cast<int64_t>(scales.size())};
    auto* scale_layer =
        network->addConstant(nvinfer1::Dims{1, {kRows}}, scale_weights);
    ASSERT_NE(scale_layer, nullptr);

    std::unique_ptr<nvinfer1::IPluginV3> plugin(
        CreateSubbyteGemvPlugin(bit_width, kRows, kColumns));
    ASSERT_NE(plugin, nullptr);
    nvinfer1::ITensor* inputs[] = {activation_input, packed_layer->getOutput(0),
                                   scale_layer->getOutput(0)};
    auto* plugin_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network, inputs, std::size(inputs), *plugin);
    ASSERT_NE(plugin_layer, nullptr);
    auto* output = plugin_layer->getOutput(0);
    ASSERT_NE(output, nullptr);
    output->setName("output");
    network->markOutput(*output);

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
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    uint16_t* device_activation = nullptr;
    uint16_t* device_output = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_activation),
                         activation.size() * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_output),
                         kRows * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_activation, activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress("activation", device_activation));
    ASSERT_TRUE(context->setTensorAddress("output", device_output));
    ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
    std::vector<uint16_t> actual(kRows);
    ASSERT_EQ(
        cudaMemcpy(actual.data(), device_output,
                   actual.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    cudaFree(device_activation);
    cudaFree(device_output);

    for (int row = 0; row < kRows; ++row) {
      float accumulator = 0.0f;
      for (int column = 0; column < kColumns; ++column) {
        const size_t index = static_cast<size_t>(row) * kColumns + column;
        const uint8_t bits = (packed[index / values_per_byte] >>
                              (bit_width * (index % values_per_byte))) &
                             (value_count - 1);
        const int sign_bit = 1 << (bit_width - 1);
        const int weight = (bits ^ sign_bit) - sign_bit;
        accumulator += Bf16BitsToFloat(activation[column]) * weight;
      }
      const uint16_t expected =
          FloatToBf16Bits(accumulator * Bf16BitsToFloat(scales[row]));
      EXPECT_EQ(actual[row], expected)
          << "bit_width=" << bit_width << " row=" << row;
    }
  }
}

TEST(SubbyteGemvPluginTest, FewRowsRunAsBatchedGemv) {
  // A verify step: a few activation rows against INT2 or INT4 weights run on
  // the batched GEMV of the plugin built without the GEMM, like decode.
  struct Case {
    int32_t bit_width;
    int32_t rows;  // activation rows
    int32_t channels;
    int32_t columns;
  };
  for (const Case& test_case :
       {Case{4, 4, 130, 256}, Case{2, 4, 136, 1536}, Case{4, 8, 64, 4096},
        Case{2, 8, 24, 64}, Case{8, 4, 256, 1536}, Case{8, 5, 24, 64}}) {
    SCOPED_TRACE(::testing::Message()
                 << "bits=" << test_case.bit_width << " rows=" << test_case.rows
                 << " channels=" << test_case.channels
                 << " columns=" << test_case.columns);
    const int columns = test_case.columns;
    const int channels = test_case.channels;
    const int bit_width = test_case.bit_width;
    std::vector<uint16_t> activation(static_cast<size_t>(test_case.rows) *
                                     columns);
    std::vector<uint8_t> packed(
        static_cast<size_t>(channels) * columns * bit_width / 8, 0);
    std::vector<uint16_t> scales(channels);
    uint32_t state = 777u + channels + columns + bit_width;
    const auto next = [&]() {
      state = state * 1664525u + 1013904223u;
      return state >> 8;
    };
    for (auto& value : activation) {
      value =
          FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
    }
    for (auto& byte : packed) {
      byte = static_cast<uint8_t>(next());
    }
    for (auto& scale : scales) {
      scale =
          FloatToBf16Bits(0.004f + static_cast<float>(next() % 8) / 1024.0f);
    }

    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(/*flags=*/0));
    ASSERT_NE(network, nullptr);
    auto* activation_input =
        network->addInput("activation", nvinfer1::DataType::kBF16,
                          nvinfer1::Dims{3, {1, test_case.rows, columns}});
    ASSERT_NE(activation_input, nullptr);
    nvinfer1::Weights packed_weights{nvinfer1::DataType::kINT8, packed.data(),
                                     static_cast<int64_t>(packed.size())};
    auto* packed_layer = network->addConstant(
        nvinfer1::Dims{1, {static_cast<int32_t>(packed.size())}},
        packed_weights);
    ASSERT_NE(packed_layer, nullptr);
    nvinfer1::Weights scale_weights{nvinfer1::DataType::kBF16, scales.data(),
                                    static_cast<int64_t>(scales.size())};
    auto* scale_layer =
        network->addConstant(nvinfer1::Dims{1, {channels}}, scale_weights);
    ASSERT_NE(scale_layer, nullptr);
    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateSubbyteGemvPlugin(
        bit_width, channels, columns, /*gate=*/0, /*gemm=*/false));
    ASSERT_NE(plugin, nullptr);
    nvinfer1::ITensor* inputs[] = {activation_input, packed_layer->getOutput(0),
                                   scale_layer->getOutput(0)};
    auto* plugin_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network, inputs, std::size(inputs), *plugin);
    ASSERT_NE(plugin_layer, nullptr);
    auto* output = plugin_layer->getOutput(0);
    ASSERT_NE(output, nullptr);
    const auto output_dims = output->getDimensions();
    ASSERT_EQ(output_dims.nbDims, 3);
    EXPECT_EQ(output_dims.d[1], test_case.rows);
    EXPECT_EQ(output_dims.d[2], channels);
    output->setName("output");
    network->markOutput(*output);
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
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    uint16_t* device_activation = nullptr;
    uint16_t* device_output = nullptr;
    const size_t output_elements =
        static_cast<size_t>(test_case.rows) * channels;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_activation),
                         activation.size() * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_output),
                         output_elements * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_activation, activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress("activation", device_activation));
    ASSERT_TRUE(context->setTensorAddress("output", device_output));
    ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> actual(output_elements);
    ASSERT_EQ(
        cudaMemcpy(actual.data(), device_output,
                   actual.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    cudaFree(device_activation);
    cudaFree(device_output);

    const uint32_t mask = (1u << bit_width) - 1;
    const int sign = 1 << (bit_width - 1);
    for (int row = 0; row < test_case.rows; ++row) {
      for (int channel = 0; channel < channels; ++channel) {
        double sum = 0.0;
        for (int column = 0; column < columns; ++column) {
          const size_t index = static_cast<size_t>(channel) * columns + column;
          const size_t bit = index * bit_width;
          const int bits = (packed[bit / 8] >> (bit % 8)) & mask;
          sum += static_cast<double>(
                     Bf16BitsToFloat(activation[row * columns + column])) *
                 ((bits ^ sign) - sign);
        }
        const double expected = sum * Bf16BitsToFloat(scales[channel]);
        const double value = Bf16BitsToFloat(actual[row * channels + channel]);
        EXPECT_NEAR(value, expected, 1e-2 * std::fabs(expected) + 1e-3)
            << "row=" << row << " channel=" << channel;
      }
    }
  }
}

TEST(SubbyteGemvPluginTest, ManyRowsRunAsGemm) {
  // Prefill: 128 activation rows against INT4 weights, plain and with the
  // gate and up projections of a feed-forward block fused (GELU gate).
  struct Case {
    int32_t channels;  // output channels
    int32_t columns;
    int32_t gate;
  };
  constexpr int kActivationRows = 128;
  for (const Case& test_case : {Case{130, 256, 0}, Case{3840, 1024, 0},
                                Case{64, 512, 1}, Case{250, 256, 2}}) {
    SCOPED_TRACE(::testing::Message() << "channels=" << test_case.channels
                                      << " columns=" << test_case.columns
                                      << " gate=" << test_case.gate);
    const int columns = test_case.columns;
    const int weight_rows =
        test_case.gate != 0 ? 2 * test_case.channels : test_case.channels;
    std::vector<uint16_t> activation(kActivationRows * columns);
    std::vector<uint8_t> packed(weight_rows * columns / 2, 0);
    std::vector<uint16_t> scales(weight_rows);
    uint32_t state = 12345u + weight_rows + columns;
    const auto next = [&]() {
      state = state * 1664525u + 1013904223u;
      return state >> 8;
    };
    for (auto& value : activation) {
      value =
          FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
    }
    for (auto& byte : packed) {
      byte = static_cast<uint8_t>(next());
    }
    for (auto& scale : scales) {
      scale =
          FloatToBf16Bits(0.004f + static_cast<float>(next() % 8) / 1024.0f);
    }

    const LiteRtNvidiaGemmShape shape = {kActivationRows, columns,
                                         test_case.channels, test_case.gate};
    ASSERT_EQ(LiteRtNvidiaSubbyteGemmWeightBytes(&shape), packed.size());

    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(/*flags=*/0));
    ASSERT_NE(network, nullptr);
    auto* activation_input =
        network->addInput("activation", nvinfer1::DataType::kBF16,
                          nvinfer1::Dims{3, {1, kActivationRows, columns}});
    ASSERT_NE(activation_input, nullptr);
    nvinfer1::Weights packed_weights{nvinfer1::DataType::kINT8, packed.data(),
                                     static_cast<int64_t>(packed.size())};
    auto* packed_layer = network->addConstant(
        nvinfer1::Dims{1, {static_cast<int32_t>(packed.size())}},
        packed_weights);
    ASSERT_NE(packed_layer, nullptr);
    nvinfer1::Weights scale_weights{nvinfer1::DataType::kBF16, scales.data(),
                                    static_cast<int64_t>(scales.size())};
    auto* scale_layer =
        network->addConstant(nvinfer1::Dims{1, {weight_rows}}, scale_weights);
    ASSERT_NE(scale_layer, nullptr);
    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateSubbyteGemvPlugin(
        /*bit_width=*/4, weight_rows, columns, test_case.gate,
        /*gemm=*/true));
    ASSERT_NE(plugin, nullptr);
    nvinfer1::ITensor* inputs[] = {activation_input, packed_layer->getOutput(0),
                                   scale_layer->getOutput(0)};
    auto* plugin_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network, inputs, std::size(inputs), *plugin);
    ASSERT_NE(plugin_layer, nullptr);
    auto* output = plugin_layer->getOutput(0);
    ASSERT_NE(output, nullptr);
    const auto output_dims = output->getDimensions();
    ASSERT_EQ(output_dims.nbDims, 3);
    EXPECT_EQ(output_dims.d[1], kActivationRows);
    EXPECT_EQ(output_dims.d[2], test_case.channels);
    output->setName("output");
    network->markOutput(*output);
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
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);
    uint16_t* device_activation = nullptr;
    uint16_t* device_output = nullptr;
    const size_t output_elements =
        static_cast<size_t>(kActivationRows) * test_case.channels;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_activation),
                         activation.size() * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_output),
                         output_elements * sizeof(uint16_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_activation, activation.data(),
                         activation.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress("activation", device_activation));
    ASSERT_TRUE(context->setTensorAddress("output", device_output));
    ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
    std::vector<uint16_t> actual(output_elements);
    ASSERT_EQ(
        cudaMemcpy(actual.data(), device_output,
                   actual.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    cudaFree(device_activation);
    cudaFree(device_output);

    const auto dot = [&](int row, int channel) {
      double sum = 0.0;
      for (int column = 0; column < columns; ++column) {
        const size_t index = static_cast<size_t>(channel) * columns + column;
        const int bits = (packed[index / 2] >> (4 * (index % 2))) & 15;
        sum += static_cast<double>(
                   Bf16BitsToFloat(activation[row * columns + column])) *
               ((bits ^ 8) - 8);
      }
      return sum * Bf16BitsToFloat(scales[channel]);
    };
    const auto gelu = [&](double x) {
      return test_case.gate == 1
                 ? 0.5 * x *
                       (1.0 + std::tanh(0.7978845608028654 *
                                        (x + 0.044715 * x * x * x)))
                 : 0.5 * x * (1.0 + std::erf(x * 0.7071067811865476));
    };
    for (int row : {0, 1, 63, 127}) {
      double error = 0.0;
      double norm = 0.0;
      for (int channel = 0; channel < test_case.channels; ++channel) {
        const double expected = test_case.gate != 0
                                    ? gelu(dot(row, channel)) *
                                          dot(row, test_case.channels + channel)
                                    : dot(row, channel);
        const double value =
            Bf16BitsToFloat(actual[row * test_case.channels + channel]);
        error += (value - expected) * (value - expected);
        norm += expected * expected;
      }
      EXPECT_LE(std::sqrt(error), GemmTolerance() * std::sqrt(norm))
          << "row=" << row;
    }
  }
}

TEST(SubbyteGemvPluginTest, ReadsWeightsAtAnOffsetInAHolder) {
  // Two projections read their packed weights from one INT64 holder constant:
  // the segment starts at the first granule boundary in the holder (here its
  // first byte, with a 16-byte granule), a GEMV at offset 128 and a GEMM at
  // the offset after it.
  constexpr int kColumns = 256;
  constexpr int kGemvRows = 9;
  constexpr int kGemmChannels = 130;
  constexpr int kActivationRows = 128;
  constexpr int64_t kGranule = 16;
  constexpr int64_t kGemvOffset = 128;
  const int64_t gemv_bytes = kGemvRows * kColumns / 2;
  const int64_t gemm_offset = (kGemvOffset + gemv_bytes + 127) / 128 * 128;
  const int64_t gemm_bytes = kGemmChannels * kColumns / 2;
  const int64_t segment_bytes = (gemm_offset + gemm_bytes + 127) / 128 * 128;
  std::vector<uint64_t> holder((segment_bytes + kGranule) / 8,
                               0xa5a5a5a5a5a5a5a5ull);
  auto* holder_bytes = reinterpret_cast<uint8_t*>(holder.data());
  uint32_t state = 77;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (int64_t i = 0; i < gemv_bytes; ++i) {
    holder_bytes[kGemvOffset + i] = static_cast<uint8_t>(next());
  }
  for (int64_t i = 0; i < gemm_bytes; ++i) {
    holder_bytes[gemm_offset + i] = static_cast<uint8_t>(next());
  }
  std::vector<uint16_t> gemv_scales(kGemvRows);
  std::vector<uint16_t> gemm_scales(kGemmChannels);
  for (auto& scale : gemv_scales) {
    scale = FloatToBf16Bits(0.125f * static_cast<float>(next() % 8 + 1));
  }
  for (auto& scale : gemm_scales) {
    scale = FloatToBf16Bits(0.004f + static_cast<float>(next() % 8) / 1024.0f);
  }
  std::vector<uint16_t> row(kColumns);
  std::vector<uint16_t> rows(static_cast<size_t>(kActivationRows) * kColumns);
  for (auto& value : row) {
    value = FloatToBf16Bits(static_cast<float>(next() % 23) / 8.0f - 1.375f);
  }
  for (auto& value : rows) {
    value = FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
  }

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);
  auto* row_input = network->addInput("row", nvinfer1::DataType::kBF16,
                                      nvinfer1::Dims{2, {1, kColumns}});
  auto* rows_input =
      network->addInput("rows", nvinfer1::DataType::kBF16,
                        nvinfer1::Dims{2, {kActivationRows, kColumns}});
  ASSERT_NE(row_input, nullptr);
  ASSERT_NE(rows_input, nullptr);
  auto* holder_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(holder.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT64, holder.data(),
                        static_cast<int64_t>(holder.size())});
  ASSERT_NE(holder_layer, nullptr);
  auto* gemv_scale_layer =
      network->addConstant(nvinfer1::Dims{1, {kGemvRows}},
                           nvinfer1::Weights{nvinfer1::DataType::kBF16,
                                             gemv_scales.data(), kGemvRows});
  auto* gemm_scale_layer = network->addConstant(
      nvinfer1::Dims{1, {kGemmChannels}},
      nvinfer1::Weights{nvinfer1::DataType::kBF16, gemm_scales.data(),
                        kGemmChannels});
  ASSERT_NE(gemv_scale_layer, nullptr);
  ASSERT_NE(gemm_scale_layer, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> gemv(CreateSubbyteGemvPlugin(
      /*bit_width=*/4, kGemvRows, kColumns, /*gate=*/0, /*gemm=*/false,
      kGemvOffset, kGranule));
  std::unique_ptr<nvinfer1::IPluginV3> gemm(CreateSubbyteGemvPlugin(
      /*bit_width=*/4, kGemmChannels, kColumns, /*gate=*/0, /*gemm=*/true,
      gemm_offset, kGranule));
  ASSERT_NE(gemv, nullptr);
  ASSERT_NE(gemm, nullptr);
  nvinfer1::ITensor* gemv_inputs[] = {row_input, holder_layer->getOutput(0),
                                      gemv_scale_layer->getOutput(0)};
  nvinfer1::ITensor* gemm_inputs[] = {rows_input, holder_layer->getOutput(0),
                                      gemm_scale_layer->getOutput(0)};
  auto* gemv_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, gemv_inputs, std::size(gemv_inputs), *gemv);
  auto* gemm_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, gemm_inputs, std::size(gemm_inputs), *gemm);
  ASSERT_NE(gemv_layer, nullptr);
  ASSERT_NE(gemm_layer, nullptr);
  gemv_layer->getOutput(0)->setName("row_output");
  gemm_layer->getOutput(0)->setName("rows_output");
  network->markOutput(*gemv_layer->getOutput(0));
  network->markOutput(*gemm_layer->getOutput(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  network.reset();
  gemv.reset();
  gemm.reset();

  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  uint16_t* device_row = nullptr;
  uint16_t* device_rows = nullptr;
  uint16_t* device_row_output = nullptr;
  uint16_t* device_rows_output = nullptr;
  const size_t rows_output_count =
      static_cast<size_t>(kActivationRows) * kGemmChannels;
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_row), row.size() * 2),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_rows), rows.size() * 2),
            cudaSuccess);
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&device_row_output), kGemvRows * 2),
      cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_rows_output),
                       rows_output_count * 2),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_row, row.data(), row.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(device_rows, rows.data(), rows.size() * 2,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress("row", device_row));
  ASSERT_TRUE(context->setTensorAddress("rows", device_rows));
  ASSERT_TRUE(context->setTensorAddress("row_output", device_row_output));
  ASSERT_TRUE(context->setTensorAddress("rows_output", device_rows_output));
  ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
  std::vector<uint16_t> row_output(kGemvRows);
  std::vector<uint16_t> rows_output(rows_output_count);
  ASSERT_EQ(cudaMemcpy(row_output.data(), device_row_output, kGemvRows * 2,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(rows_output.data(), device_rows_output,
                       rows_output_count * 2, cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaFree(device_row);
  cudaFree(device_rows);
  cudaFree(device_row_output);
  cudaFree(device_rows_output);

  const auto weight = [&](int64_t offset, int channel, int column) {
    const uint8_t byte =
        holder_bytes[offset +
                     (static_cast<int64_t>(channel) * kColumns + column) / 2];
    const int nibble = (byte >> ((column & 1) * 4)) & 15;
    return (nibble ^ 8) - 8;
  };
  for (int channel = 0; channel < kGemvRows; ++channel) {
    float accumulator = 0.0f;
    for (int column = 0; column < kColumns; ++column) {
      accumulator +=
          Bf16BitsToFloat(row[column]) * weight(kGemvOffset, channel, column);
    }
    EXPECT_EQ(
        row_output[channel],
        FloatToBf16Bits(accumulator * Bf16BitsToFloat(gemv_scales[channel])))
        << "channel=" << channel;
  }
  for (int m : {0, 77, kActivationRows - 1}) {
    double error = 0.0;
    double norm = 0.0;
    for (int channel = 0; channel < kGemmChannels; ++channel) {
      double sum = 0.0;
      for (int column = 0; column < kColumns; ++column) {
        sum += static_cast<double>(Bf16BitsToFloat(
                   rows[static_cast<size_t>(m) * kColumns + column])) *
               weight(gemm_offset, channel, column);
      }
      const double expected = sum * Bf16BitsToFloat(gemm_scales[channel]);
      const double value = Bf16BitsToFloat(
          rows_output[static_cast<size_t>(m) * kGemmChannels + channel]);
      error += (value - expected) * (value - expected);
      norm += expected * expected;
    }
    EXPECT_LE(std::sqrt(error), GemmTolerance() * std::sqrt(norm))
        << "row=" << m;
  }
}

TEST(SubbyteGemvPluginTest, RejectsInvalidHolders) {
  const auto create = [](int64_t weight_offset, int64_t holder_granule) {
    return std::unique_ptr<nvinfer1::IPluginV3>(CreateSubbyteGemvPlugin(
        /*bit_width=*/4, /*rows=*/128, /*columns=*/256, /*gate=*/0,
        /*gemm=*/false, weight_offset, holder_granule));
  };
  EXPECT_NE(create(0, 0), nullptr);
  EXPECT_NE(create(0, 2 << 20), nullptr);
  EXPECT_NE(create(128, 2 << 20), nullptr);
  // An offset needs a holder; the granule is a power of two of at least 16
  // bytes and the offset keeps the kernels' 16-byte alignment.
  EXPECT_EQ(create(128, 0), nullptr);
  EXPECT_EQ(create(0, 3 << 20), nullptr);
  EXPECT_EQ(create(0, 8), nullptr);
  EXPECT_EQ(create(-128, 2 << 20), nullptr);
  EXPECT_EQ(create(8, 2 << 20), nullptr);
}

TEST(SubbyteGemvPluginTest, RejectsInvalidGatesAndGemmShapes) {
  const auto create = [](int32_t bit_width, int32_t rows, int32_t columns,
                         int32_t gate, bool gemm) {
    return std::unique_ptr<nvinfer1::IPluginV3>(
        CreateSubbyteGemvPlugin(bit_width, rows, columns, gate, gemm));
  };
  EXPECT_NE(create(4, 128, 256, /*gate=*/1, /*gemm=*/true), nullptr);
  EXPECT_NE(create(4, 130, 256, /*gate=*/0, /*gemm=*/true), nullptr);
  // 3 is the SiLU gate (Qwen 3.5's SwiGLU); the first value that names no gate
  // is 4.
  EXPECT_NE(create(4, 128, 256, /*gate=*/3, /*gemm=*/true), nullptr);
  EXPECT_EQ(create(4, 128, 256, /*gate=*/4, /*gemm=*/true), nullptr);
  EXPECT_EQ(create(4, 129, 256, /*gate=*/1, /*gemm=*/true), nullptr);
  // The GEMM takes INT4 weights and input dims in multiples of 128, and a
  // gate needs the GEMM.
  EXPECT_EQ(create(2, 128, 256, /*gate=*/1, /*gemm=*/true), nullptr);
  EXPECT_EQ(create(2, 128, 256, /*gate=*/0, /*gemm=*/true), nullptr);
  EXPECT_EQ(create(4, 128, 272, /*gate=*/0, /*gemm=*/true), nullptr);
  EXPECT_EQ(create(4, 128, 256, /*gate=*/1, /*gemm=*/false), nullptr);
}

TEST(SubbyteGemvPluginTest, RowPositionsAreTheGemms) {
  const auto create = [](bool gemm, bool row_positions) {
    return std::unique_ptr<nvinfer1::IPluginV3>(CreateSubbyteGemvPlugin(
        /*bit_width=*/4, /*rows=*/128, /*columns=*/256, /*gate=*/0, gemm,
        /*weight_offset=*/0, /*holder_granule=*/0, /*scale_block=*/0,
        /*scale_offset=*/-1, /*norm_eps=*/-1.0f, /*norm_multiplier=*/1.0f,
        row_positions));
  };
  EXPECT_NE(create(/*gemm=*/true, /*row_positions=*/true), nullptr);
  EXPECT_EQ(create(/*gemm=*/false, /*row_positions=*/true), nullptr);
}

TEST(SubbyteGemvPluginTest, Int8ManyRowsRunAsGemmAndShareHolder) {
  // One INT64 holder feeds both a decode GEMV (1 row) and a prefill GEMM
  // (128 rows) over the same signed INT8 per-channel weights [260, 256], with
  // no new serialized plugin fields (still 13).
  constexpr int32_t kChannels = 260;
  constexpr int32_t kColumns = 256;
  constexpr int32_t kGemmRows = 128;
  constexpr int64_t kGranule = 16;
  constexpr int64_t kWeightOffset = 128;
  const int64_t weight_bytes = static_cast<int64_t>(kChannels) * kColumns;
  const int64_t segment_bytes =
      (kWeightOffset + weight_bytes + 127) / 128 * 128;

  std::vector<uint64_t> holder((segment_bytes + kGranule) / 8,
                               0xa5a5a5a5a5a5a5a5ull);
  auto* holder_bytes = reinterpret_cast<uint8_t*>(holder.data());
  uint32_t state = 88081u;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (int64_t i = 0; i < weight_bytes; ++i) {
    holder_bytes[kWeightOffset + i] = static_cast<uint8_t>(next());
  }
  std::vector<uint16_t> scales(kChannels);
  for (auto& s : scales) {
    s = FloatToBf16Bits(0.002f + static_cast<float>(next() % 8) / 2048.0f);
  }
  std::vector<uint16_t> decode_act(kColumns);
  std::vector<uint16_t> prefill_act(static_cast<size_t>(kGemmRows) * kColumns);
  for (auto& v : decode_act) {
    v = FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
  }
  for (auto& v : prefill_act) {
    v = FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
  }

  std::unique_ptr<nvinfer1::IPluginV3> gemv_plugin(CreateSubbyteGemvPlugin(
      /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/false,
      kWeightOffset, kGranule));
  std::unique_ptr<nvinfer1::IPluginV3> gemm_plugin(CreateSubbyteGemvPlugin(
      /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/true,
      kWeightOffset, kGranule));
  ASSERT_NE(gemv_plugin, nullptr);
  ASSERT_NE(gemm_plugin, nullptr);
  const auto* gemv_fields = static_cast<nvinfer1::IPluginV3OneRuntime*>(
                                gemv_plugin->getCapabilityInterface(
                                    nvinfer1::PluginCapabilityType::kRUNTIME))
                                ->getFieldsToSerialize();
  ASSERT_NE(gemv_fields, nullptr);
  EXPECT_EQ(gemv_fields->nbFields, 13);
  const auto* gemm_fields = static_cast<nvinfer1::IPluginV3OneRuntime*>(
                                gemm_plugin->getCapabilityInterface(
                                    nvinfer1::PluginCapabilityType::kRUNTIME))
                                ->getFieldsToSerialize();
  ASSERT_NE(gemm_fields, nullptr);
  EXPECT_EQ(gemm_fields->nbFields, 14);

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);
  auto* row_in = network->addInput("row", nvinfer1::DataType::kBF16,
                                   nvinfer1::Dims{2, {1, kColumns}});
  auto* rows_in =
      network->addInput("rows", nvinfer1::DataType::kBF16,
                        nvinfer1::Dims{3, {1, kGemmRows, kColumns}});
  auto* holder_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int32_t>(holder.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT64, holder.data(),
                        static_cast<int64_t>(holder.size())});
  auto* scale_layer = network->addConstant(
      nvinfer1::Dims{1, {kChannels}},
      nvinfer1::Weights{nvinfer1::DataType::kBF16, scales.data(), kChannels});
  ASSERT_NE(row_in, nullptr);
  ASSERT_NE(rows_in, nullptr);
  ASSERT_NE(holder_layer, nullptr);
  ASSERT_NE(scale_layer, nullptr);

  nvinfer1::ITensor* gemv_inputs[] = {row_in, holder_layer->getOutput(0),
                                      scale_layer->getOutput(0)};
  nvinfer1::ITensor* gemm_inputs[] = {rows_in, holder_layer->getOutput(0),
                                      scale_layer->getOutput(0)};
  auto* gemv_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, gemv_inputs, std::size(gemv_inputs), *gemv_plugin);
  auto* gemm_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, gemm_inputs, std::size(gemm_inputs), *gemm_plugin);
  ASSERT_NE(gemv_layer, nullptr);
  ASSERT_NE(gemm_layer, nullptr);
  auto* gemv_out = gemv_layer->getOutput(0);
  auto* gemm_out = gemm_layer->getOutput(0);
  gemv_out->setName("gemv_out");
  gemm_out->setName("gemm_out");
  network->markOutput(*gemv_out);
  network->markOutput(*gemm_out);

  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  network.reset();
  gemv_plugin.reset();
  gemm_plugin.reset();

  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  uint16_t* d_row = nullptr;
  uint16_t* d_rows = nullptr;
  uint16_t* d_gemv_out = nullptr;
  uint16_t* d_gemm_out = nullptr;
  const size_t gemm_out_count = static_cast<size_t>(kGemmRows) * kChannels;
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_row),
                       decode_act.size() * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_rows),
                       prefill_act.size() * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_gemv_out),
                       kChannels * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_gemm_out),
                       gemm_out_count * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_row, decode_act.data(), decode_act.size() * sizeof(uint16_t),
                 cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_rows, prefill_act.data(),
                 prefill_act.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress("row", d_row));
  ASSERT_TRUE(context->setTensorAddress("rows", d_rows));
  ASSERT_TRUE(context->setTensorAddress("gemv_out", d_gemv_out));
  ASSERT_TRUE(context->setTensorAddress("gemm_out", d_gemm_out));
  ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> actual_gemv(kChannels);
  std::vector<uint16_t> actual_gemm(gemm_out_count);
  ASSERT_EQ(cudaMemcpy(actual_gemv.data(), d_gemv_out,
                       kChannels * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(actual_gemm.data(), d_gemm_out,
                 gemm_out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
      cudaSuccess);
  cudaFree(d_row);
  cudaFree(d_rows);
  cudaFree(d_gemv_out);
  cudaFree(d_gemm_out);

  const auto* weights =
      reinterpret_cast<const int8_t*>(holder_bytes + kWeightOffset);
  const auto check_row = [&](const uint16_t* act_row, const uint16_t* got_row) {
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (int ch = 0; ch < kChannels; ++ch) {
      double sum = 0.0;
      for (int c = 0; c < kColumns; ++c) {
        sum += static_cast<double>(Bf16BitsToFloat(act_row[c])) *
               weights[static_cast<size_t>(ch) * kColumns + c];
      }
      const double expected = sum * Bf16BitsToFloat(scales[ch]);
      const double got = Bf16BitsToFloat(got_row[ch]);
      err_sq += (got - expected) * (got - expected);
      ref_sq += expected * expected;
    }
    EXPECT_LE(std::sqrt(err_sq), 3.0e-3 * std::sqrt(ref_sq));
  };
  check_row(decode_act.data(), actual_gemv.data());
  for (int r : {0, 1, 63, 64, 127}) {
    check_row(prefill_act.data() + static_cast<size_t>(r) * kColumns,
              actual_gemm.data() + static_cast<size_t>(r) * kChannels);
  }

  // Invalid INT8 GEMM configurations are rejected.
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, kChannels, kColumns,
                /*gate=*/kLiteRtNvidiaGemmGateSilu, /*gemm=*/true),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/true,
                0, 0, /*scale_block=*/32),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/true,
                0, 0, 0, -1, -1.0f, 1.0f, /*row_positions=*/true),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/true,
                0, 0, 0, -1, /*norm_eps=*/1e-6f),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, /*rows=*/129, kColumns, /*gate=*/0,
                /*gemm=*/true),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, kChannels, /*columns=*/48, /*gate=*/0,
                /*gemm=*/true),
            nullptr);
}

// Legacy serialized INT8 GEMM engines (without int8_stream_k_workspace) must
// run without Stream-K splitting so they never write past their smaller
// workspace, and dynamic-profile engines whose smaller row counts qualify for
// Stream-K while max rows does not must allocate enough workspace for both.
TEST(SubbyteGemvPluginTest, Int8GemmLegacyPluginAndDynamicProfileWorkspace) {
  ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
  EnsureSubbyteGemvPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaSubbyteGemv", "1", ""));
  ASSERT_NE(creator, nullptr);

  struct ScopedInt8StreamOverride {
    explicit ScopedInt8StreamOverride(int32_t mode) {
      LiteRtNvidiaSetInt8WeightGemmStream(mode);
    }
    ~ScopedInt8StreamOverride() { LiteRtNvidiaSetInt8WeightGemmStream(-1); }
  };
  struct CudaDeleter {
    void operator()(void* ptr) const {
      if (ptr != nullptr) cudaFree(ptr);
    }
  };
  using UniqueCudaPtr = std::unique_ptr<void, CudaDeleter>;
  const auto alloc_cuda = [](size_t bytes) {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    return UniqueCudaPtr(ptr);
  };

  // Part 1: Deserialized legacy INT8 GEMM plugin on {1024, 8192, 260}.
  {
    constexpr int32_t kRows = 1024;
    constexpr int32_t kColumns = 8192;
    constexpr int32_t kChannels = 260;
    const LiteRtNvidiaGemmShape shape = {kRows, kColumns, kChannels, 0, 0, 8};
    ASSERT_GT(LiteRtNvidiaInt8WeightGemmPartBytes(&shape), 0u);

    std::unique_ptr<nvinfer1::IPluginV3> fresh(CreateSubbyteGemvPlugin(
        /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/true));
    ASSERT_NE(fresh, nullptr);
    const auto* fresh_fields = static_cast<nvinfer1::IPluginV3OneRuntime*>(
                                   fresh->getCapabilityInterface(
                                       nvinfer1::PluginCapabilityType::kRUNTIME))
                                   ->getFieldsToSerialize();
    ASSERT_NE(fresh_fields, nullptr);
    std::vector<nvinfer1::PluginField> legacy_fields;
    for (int32_t i = 0; i < fresh_fields->nbFields; ++i) {
      if (std::strcmp(fresh_fields->fields[i].name,
                      "int8_stream_k_workspace") != 0) {
        legacy_fields.push_back(fresh_fields->fields[i]);
      }
    }
    const nvinfer1::PluginFieldCollection legacy_col = {
        static_cast<int32_t>(legacy_fields.size()), legacy_fields.data()};
    std::unique_ptr<nvinfer1::IPluginV3> legacy(creator->createPlugin(
        "legacy_int8_gemm", &legacy_col, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(legacy, nullptr);

    uint32_t state = 987654321u;
    const auto next = [&]() {
      state = state * 1664525u + 1013904223u;
      return state >> 8;
    };
    std::vector<uint16_t> act(static_cast<size_t>(kRows) * kColumns);
    for (auto& v : act) {
      v = FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
    }
    std::vector<uint8_t> weights(static_cast<size_t>(kChannels) * kColumns);
    for (auto& b : weights) b = static_cast<uint8_t>(next());
    std::vector<uint16_t> scales(kChannels);
    for (auto& s : scales) {
      s = FloatToBf16Bits(0.002f + static_cast<float>(next() % 16) / 4096.0f);
    }

    const size_t legacy_ws =
        LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape) -
        LiteRtNvidiaInt8WeightGemmPartBytes(&shape);
    constexpr size_t kCanaryBytes = 65536;
    const size_t out_count = static_cast<size_t>(kRows) * kChannels;
    UniqueCudaPtr d_act = alloc_cuda(act.size() * sizeof(uint16_t));
    UniqueCudaPtr d_w = alloc_cuda(weights.size());
    UniqueCudaPtr d_s = alloc_cuda(scales.size() * sizeof(uint16_t));
    UniqueCudaPtr d_out = alloc_cuda(out_count * sizeof(uint16_t));
    UniqueCudaPtr d_ref = alloc_cuda(out_count * sizeof(uint16_t));
    UniqueCudaPtr d_ws = alloc_cuda(legacy_ws + kCanaryBytes);
    ASSERT_TRUE(d_act && d_w && d_s && d_out && d_ref && d_ws);
    ASSERT_EQ(cudaMemcpy(d_act.get(), act.data(), act.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w.get(), weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s.get(), scales.data(),
                         scales.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(static_cast<char*>(d_ws.get()) + legacy_ws, 0x5a,
                         kCanaryBytes),
              cudaSuccess);

    std::array<nvinfer1::PluginTensorDesc, 3> in_desc{};
    in_desc[0].type = nvinfer1::DataType::kBF16;
    in_desc[0].dims = nvinfer1::Dims3{1, kRows, kColumns};
    in_desc[1].type = nvinfer1::DataType::kINT8;
    in_desc[1].dims =
        nvinfer1::Dims{1, {static_cast<int64_t>(weights.size())}};
    in_desc[2].type = nvinfer1::DataType::kBF16;
    in_desc[2].dims = nvinfer1::Dims{1, {kChannels}};
    for (auto& d : in_desc) d.format = nvinfer1::TensorFormat::kLINEAR;
    nvinfer1::PluginTensorDesc out_desc{};
    out_desc.type = nvinfer1::DataType::kBF16;
    out_desc.format = nvinfer1::TensorFormat::kLINEAR;
    out_desc.dims = nvinfer1::Dims3{1, kRows, kChannels};
    const void* in_ptrs[] = {d_act.get(), d_w.get(), d_s.get()};
    void* out_ptrs[] = {d_out.get()};

    auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        legacy->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_EQ(runtime->onShapeChange(in_desc.data(), 3, &out_desc, 1), 0);
    {
      ScopedInt8StreamOverride guard(1);
      ASSERT_EQ(runtime->enqueue(in_desc.data(), &out_desc, in_ptrs, out_ptrs,
                                 d_ws.get(), /*stream=*/nullptr),
                0);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint8_t> canary(kCanaryBytes);
    ASSERT_EQ(cudaMemcpy(canary.data(),
                         static_cast<const char*>(d_ws.get()) + legacy_ws,
                         kCanaryBytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(std::all_of(canary.begin(), canary.end(),
                            [](uint8_t b) { return b == 0x5a; }));

    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
                  &shape, d_act.get(), nullptr, 0.0f, 1.0f,
                  static_cast<const uint8_t*>(d_w.get()), d_s.get(),
                  d_ref.get(), d_ws.get(), /*tile_size=*/128,
                  /*stream=*/nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> got(out_count), ref(out_count);
    ASSERT_EQ(cudaMemcpy(got.data(), d_out.get(), out_count * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref.data(), d_ref.get(), out_count * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(got, ref);
  }

  // Part 2: Dynamic-profile TRT engine [128, 512, 1024] for K=512, N=2048.
  {
    constexpr int32_t kColumns = 512;
    constexpr int32_t kChannels = 2048;
    constexpr int32_t kMaxRows = 1024;
    uint32_t state = 24681357u;
    const auto next = [&]() {
      state = state * 1664525u + 1013904223u;
      return state >> 8;
    };
    std::vector<uint16_t> act(static_cast<size_t>(kMaxRows) * kColumns);
    for (auto& v : act) {
      v = FloatToBf16Bits(static_cast<float>(next() % 2048) / 512.0f - 2.0f);
    }
    std::vector<uint8_t> weights(static_cast<size_t>(kChannels) * kColumns);
    for (auto& b : weights) b = static_cast<uint8_t>(next());
    std::vector<uint16_t> scales(kChannels);
    for (auto& s : scales) {
      s = FloatToBf16Bits(0.002f + static_cast<float>(next() % 16) / 4096.0f);
    }

    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(/*flags=*/0));
    ASSERT_NE(network, nullptr);
    auto* x_in = network->addInput("x", nvinfer1::DataType::kBF16,
                                   nvinfer1::Dims3{1, -1, kColumns});
    auto* w_layer = network->addConstant(
        nvinfer1::Dims{1, {static_cast<int64_t>(weights.size())}},
        nvinfer1::Weights{nvinfer1::DataType::kINT8, weights.data(),
                          static_cast<int64_t>(weights.size())});
    auto* s_layer = network->addConstant(
        nvinfer1::Dims{1, {kChannels}},
        nvinfer1::Weights{nvinfer1::DataType::kBF16, scales.data(), kChannels});
    ASSERT_NE(x_in, nullptr);
    ASSERT_NE(w_layer, nullptr);
    ASSERT_NE(s_layer, nullptr);

    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateSubbyteGemvPlugin(
        /*bit_width=*/8, kChannels, kColumns, /*gate=*/0, /*gemm=*/true));
    ASSERT_NE(plugin, nullptr);
    nvinfer1::ITensor* ins[] = {x_in, w_layer->getOutput(0),
                                s_layer->getOutput(0)};
    auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network, ins, std::size(ins), *plugin);
    ASSERT_NE(layer, nullptr);
    layer->getOutput(0)->setName("y");
    network->markOutput(*layer->getOutput(0));

    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(config, nullptr);
    auto* profile = builder->createOptimizationProfile();
    ASSERT_NE(profile, nullptr);
    ASSERT_TRUE(profile->setDimensions(
        "x", nvinfer1::OptProfileSelector::kMIN,
        nvinfer1::Dims3{1, 128, kColumns}));
    ASSERT_TRUE(profile->setDimensions(
        "x", nvinfer1::OptProfileSelector::kOPT,
        nvinfer1::Dims3{1, 512, kColumns}));
    ASSERT_TRUE(profile->setDimensions(
        "x", nvinfer1::OptProfileSelector::kMAX,
        nvinfer1::Dims3{1, kMaxRows, kColumns}));
    ASSERT_EQ(config->addOptimizationProfile(profile), 0);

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
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    UniqueCudaPtr d_x = alloc_cuda(act.size() * sizeof(uint16_t));
    UniqueCudaPtr d_y =
        alloc_cuda(static_cast<size_t>(kMaxRows) * kChannels * sizeof(uint16_t));
    ASSERT_TRUE(d_x && d_y);
    ASSERT_EQ(cudaMemcpy(d_x.get(), act.data(), act.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress("x", d_x.get()));
    ASSERT_TRUE(context->setTensorAddress("y", d_y.get()));

    ScopedInt8StreamOverride guard(1);
    for (const int32_t run_rows : {512, 1024}) {
      SCOPED_TRACE(::testing::Message() << "run_rows=" << run_rows);
      ASSERT_TRUE(
          context->setInputShape("x", nvinfer1::Dims3{1, run_rows, kColumns}));
      ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> got(static_cast<size_t>(run_rows) * kChannels);
      ASSERT_EQ(cudaMemcpy(got.data(), d_y.get(), got.size() * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (const int r : {0, run_rows / 2, run_rows - 1}) {
        double err_sq = 0.0;
        double ref_sq = 0.0;
        for (int ch = 0; ch < kChannels; ch += 17) {
          double sum = 0.0;
          for (int c = 0; c < kColumns; ++c) {
            sum += static_cast<double>(
                       Bf16BitsToFloat(act[static_cast<size_t>(r) * kColumns + c])) *
                   static_cast<int8_t>(
                       weights[static_cast<size_t>(ch) * kColumns + c]);
          }
          const double expected = sum * Bf16BitsToFloat(scales[ch]);
          const double v =
              Bf16BitsToFloat(got[static_cast<size_t>(r) * kChannels + ch]);
          err_sq += (v - expected) * (v - expected);
          ref_sq += expected * expected;
        }
        EXPECT_LE(std::sqrt(err_sq), 3.0e-3 * std::sqrt(ref_sq));
      }
    }
  }
}

// Wide scale blocks and zero points through an engine. The plugin's inputs in
// their order (activation, weights, scales, zero points, the fused norm's
// scale vector), as constants of their own and as one holder that the three
// weight inputs share, give the bits of the kernel's own launch over the same
// data: one row, a verify step's rows, a SwiGLU gate with the norm fused, and
// a wide scale block without zero points.
TEST(SubbyteGemvPluginTest, WideScaleBlocksAndZeroPointsRunInOneLaunch) {
  constexpr int32_t kColumns = 6144;
  constexpr int32_t kBlock = 256;
  constexpr int32_t kBlocks = kColumns / kBlock;
  constexpr int32_t kPlainRows = 520;
  constexpr int32_t kGatedChannels = 258;
  constexpr int32_t kGatedRows = 2 * kGatedChannels;
  constexpr int32_t kVerifyRows = 3;
  constexpr float kEps = 1e-6f;
  constexpr float kMultiplier = 0.75f;
  // The gated projection's weights, scales and zero points in one segment,
  // which starts at the holder's first byte with a 16-byte granule.
  constexpr int64_t kGranule = 16;
  constexpr int64_t kWeightOffset = 256;
  constexpr int64_t kGatedWeightBytes =
      static_cast<int64_t>(kGatedRows) * kColumns / 2;
  constexpr int64_t kGatedBlocks = static_cast<int64_t>(kGatedRows) * kBlocks;
  constexpr int64_t kScaleOffset = kWeightOffset + kGatedWeightBytes;
  constexpr int64_t kZeroPointOffset =
      kScaleOffset + kGatedBlocks * static_cast<int64_t>(sizeof(uint16_t));
  constexpr int64_t kSegmentBytes =
      (kZeroPointOffset + kGatedBlocks * static_cast<int64_t>(sizeof(float)) +
       127) /
      128 * 128;
  ASSERT_EQ(kScaleOffset % 16, 0);
  ASSERT_EQ(kZeroPointOffset % 4, 0);

  uint32_t state = 4099;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  // FP16 scales in [2^-7, 2^-6) and FP32 zero points on a grid of 2^-12 in
  // [-8, 8), most of which FP16 does not hold.
  const auto next_scale = [&]() {
    return static_cast<uint16_t>((8u << 10) | (next() & 0x3ffu));
  };
  const auto next_zero_point = [&]() {
    return static_cast<float>(next() % 65536u) / 4096.0f - 8.0f;
  };
  const auto scale_value = [](uint16_t bits) {
    return (1.0 + static_cast<double>(bits & 0x3ffu) / 1024.0) / 128.0;
  };

  std::vector<uint8_t> plain_weights(static_cast<size_t>(kPlainRows) *
                                     kColumns / 2);
  std::vector<uint16_t> plain_scales(static_cast<size_t>(kPlainRows) * kBlocks);
  std::vector<float> plain_zero_points(plain_scales.size());
  for (auto& byte : plain_weights) byte = static_cast<uint8_t>(next());
  for (auto& scale : plain_scales) scale = next_scale();
  for (auto& zero_point : plain_zero_points) zero_point = next_zero_point();

  std::vector<uint64_t> holder((kSegmentBytes + kGranule) / 8,
                               0xa5a5a5a5a5a5a5a5ull);
  auto* holder_bytes = reinterpret_cast<uint8_t*>(holder.data());
  for (int64_t i = 0; i < kGatedWeightBytes; ++i) {
    holder_bytes[kWeightOffset + i] = static_cast<uint8_t>(next());
  }
  for (int64_t i = 0; i < kGatedBlocks; ++i) {
    const uint16_t scale = next_scale();
    const float zero_point = next_zero_point();
    std::memcpy(holder_bytes + kScaleOffset + i * sizeof(uint16_t), &scale,
                sizeof(scale));
    std::memcpy(holder_bytes + kZeroPointOffset + i * sizeof(float),
                &zero_point, sizeof(zero_point));
  }
  std::vector<float> norm_scale(kColumns);
  for (auto& value : norm_scale) {
    value = 0.75f + static_cast<float>(next() % 256u) / 512.0f;
  }
  std::vector<uint16_t> row(kColumns);
  std::vector<uint16_t> rows(static_cast<size_t>(kVerifyRows) * kColumns);
  for (auto& value : row) {
    value = FloatToBf16Bits(static_cast<float>(next() % 2048u) / 512.0f - 2.0f);
  }
  for (auto& value : rows) {
    value = FloatToBf16Bits(static_cast<float>(next() % 2048u) / 512.0f - 2.0f);
  }

  const auto create_plain = [&](bool has_zero_points) {
    return std::unique_ptr<nvinfer1::IPluginV3>(CreateSubbyteGemvPlugin(
        /*bit_width=*/4, kPlainRows, kColumns, /*gate=*/0, /*gemm=*/false,
        /*weight_offset=*/0, /*holder_granule=*/0, kBlock,
        /*scale_offset=*/-1, /*norm_eps=*/-1.0f, /*norm_multiplier=*/1.0f,
        /*row_positions=*/false, /*int8_blockwise=*/false, /*slot_rows=*/false,
        /*output_fp32=*/false, /*scales_fp32=*/false, /*gate_first=*/0,
        /*gate_size=*/0, has_zero_points));
  };
  auto plain = create_plain(true);
  auto verify = create_plain(true);
  auto scaled = create_plain(false);
  std::unique_ptr<nvinfer1::IPluginV3> gated(CreateSubbyteGemvPlugin(
      /*bit_width=*/4, kGatedRows, kColumns, kLiteRtNvidiaGemmGateSilu,
      /*gemm=*/false, kWeightOffset, kGranule, kBlock, kScaleOffset, kEps,
      kMultiplier, /*row_positions=*/false, /*int8_blockwise=*/false,
      /*slot_rows=*/false, /*output_fp32=*/false, /*scales_fp32=*/false,
      /*gate_first=*/0, /*gate_size=*/0, /*has_zero_points=*/true,
      kZeroPointOffset));
  ASSERT_NE(plain, nullptr);
  ASSERT_NE(verify, nullptr);
  ASSERT_NE(scaled, nullptr);
  ASSERT_NE(gated, nullptr);
  const auto field_count = [](nvinfer1::IPluginV3& plugin) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
               plugin.getCapabilityInterface(
                   nvinfer1::PluginCapabilityType::kRUNTIME))
        ->getFieldsToSerialize()
        ->nbFields;
  };
  EXPECT_EQ(field_count(*scaled), 13);
  EXPECT_EQ(field_count(*plain), 14);
  EXPECT_EQ(field_count(*gated), 15);

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);
  auto* row_input = network->addInput("row", nvinfer1::DataType::kBF16,
                                      nvinfer1::Dims{2, {1, kColumns}});
  auto* rows_input =
      network->addInput("rows", nvinfer1::DataType::kBF16,
                        nvinfer1::Dims{3, {1, kVerifyRows, kColumns}});
  ASSERT_NE(row_input, nullptr);
  ASSERT_NE(rows_input, nullptr);
  auto* weights_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(plain_weights.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, plain_weights.data(),
                        static_cast<int64_t>(plain_weights.size())});
  auto* scales_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(plain_scales.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kHALF, plain_scales.data(),
                        static_cast<int64_t>(plain_scales.size())});
  auto* zero_points_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(plain_zero_points.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, plain_zero_points.data(),
                        static_cast<int64_t>(plain_zero_points.size())});
  auto* holder_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(holder.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT64, holder.data(),
                        static_cast<int64_t>(holder.size())});
  auto* norm_layer = network->addConstant(
      nvinfer1::Dims{1, {kColumns}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, norm_scale.data(),
                        kColumns});
  ASSERT_NE(weights_layer, nullptr);
  ASSERT_NE(scales_layer, nullptr);
  ASSERT_NE(zero_points_layer, nullptr);
  ASSERT_NE(holder_layer, nullptr);
  ASSERT_NE(norm_layer, nullptr);
  nvinfer1::ITensor* plain_inputs[] = {
      row_input, weights_layer->getOutput(0), scales_layer->getOutput(0),
      zero_points_layer->getOutput(0)};
  nvinfer1::ITensor* verify_inputs[] = {
      rows_input, weights_layer->getOutput(0), scales_layer->getOutput(0),
      zero_points_layer->getOutput(0)};
  nvinfer1::ITensor* scaled_inputs[] = {
      row_input, weights_layer->getOutput(0), scales_layer->getOutput(0)};
  nvinfer1::ITensor* gated_inputs[] = {
      row_input, holder_layer->getOutput(0), holder_layer->getOutput(0),
      holder_layer->getOutput(0), norm_layer->getOutput(0)};
  auto* plain_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, plain_inputs, std::size(plain_inputs), *plain);
  auto* verify_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, verify_inputs, std::size(verify_inputs), *verify);
  auto* scaled_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, scaled_inputs, std::size(scaled_inputs), *scaled);
  auto* gated_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, gated_inputs, std::size(gated_inputs), *gated);
  ASSERT_NE(plain_layer, nullptr);
  ASSERT_NE(verify_layer, nullptr);
  ASSERT_NE(scaled_layer, nullptr);
  ASSERT_NE(gated_layer, nullptr);
  plain_layer->getOutput(0)->setName("plain_output");
  verify_layer->getOutput(0)->setName("verify_output");
  scaled_layer->getOutput(0)->setName("scaled_output");
  gated_layer->getOutput(0)->setName("gated_output");
  network->markOutput(*plain_layer->getOutput(0));
  network->markOutput(*verify_layer->getOutput(0));
  network->markOutput(*scaled_layer->getOutput(0));
  network->markOutput(*gated_layer->getOutput(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(config, nullptr);
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  network.reset();
  plain.reset();
  verify.reset();
  scaled.reset();
  gated.reset();

  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  // Device copies of everything: the engine's inputs and outputs, and the
  // data of the kernel's own launches.
  std::vector<void*> allocations;
  const auto upload = [&](const void* host, size_t bytes) -> void* {
    void* device = nullptr;
    EXPECT_EQ(cudaMalloc(&device, bytes), cudaSuccess);
    if (device != nullptr) {
      allocations.push_back(device);
      if (host != nullptr) {
        EXPECT_EQ(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
    }
    return device;
  };
  const size_t verify_count = static_cast<size_t>(kVerifyRows) * kPlainRows;
  void* d_row = upload(row.data(), row.size() * sizeof(uint16_t));
  void* d_rows = upload(rows.data(), rows.size() * sizeof(uint16_t));
  void* d_plain_output = upload(nullptr, kPlainRows * sizeof(uint16_t));
  void* d_verify_output = upload(nullptr, verify_count * sizeof(uint16_t));
  void* d_scaled_output = upload(nullptr, kPlainRows * sizeof(uint16_t));
  void* d_gated_output = upload(nullptr, kGatedChannels * sizeof(uint16_t));
  void* d_weights = upload(plain_weights.data(), plain_weights.size());
  void* d_scales =
      upload(plain_scales.data(), plain_scales.size() * sizeof(uint16_t));
  void* d_zero_points = upload(plain_zero_points.data(),
                               plain_zero_points.size() * sizeof(float));
  void* d_segment = upload(holder_bytes, kSegmentBytes);
  void* d_norm = upload(norm_scale.data(), norm_scale.size() * sizeof(float));
  void* d_reference = upload(nullptr, verify_count * sizeof(uint16_t));
  ASSERT_EQ(allocations.size(), 12u);

  ASSERT_TRUE(context->setTensorAddress("row", d_row));
  ASSERT_TRUE(context->setTensorAddress("rows", d_rows));
  ASSERT_TRUE(context->setTensorAddress("plain_output", d_plain_output));
  ASSERT_TRUE(context->setTensorAddress("verify_output", d_verify_output));
  ASSERT_TRUE(context->setTensorAddress("scaled_output", d_scaled_output));
  ASSERT_TRUE(context->setTensorAddress("gated_output", d_gated_output));
  ASSERT_TRUE(context->enqueueV3(/*stream=*/nullptr));
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto download = [&](const void* device, size_t count) {
    std::vector<uint16_t> host(count);
    EXPECT_EQ(cudaMemcpy(host.data(), device, count * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  };
  const std::vector<uint16_t> plain_output =
      download(d_plain_output, kPlainRows);
  const std::vector<uint16_t> verify_output =
      download(d_verify_output, verify_count);
  const std::vector<uint16_t> scaled_output =
      download(d_scaled_output, kPlainRows);
  const std::vector<uint16_t> gated_output =
      download(d_gated_output, kGatedChannels);

  // The kernel's own launches over the same data.
  const auto launch = [&](const void* activation, const void* weights,
                          const void* scales, const void* zero_points,
                          const void* norm, int launch_rows, int channels,
                          int gate) {
    EXPECT_EQ(LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
                  activation, static_cast<const uint8_t*>(weights), scales,
                  static_cast<const float*>(zero_points), kBlock,
                  static_cast<const float*>(norm), kEps, kMultiplier,
                  d_reference, launch_rows, kColumns, channels, gate,
                  /*slot_rows=*/0, /*stream=*/nullptr),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return download(d_reference, static_cast<size_t>(launch_rows) * channels);
  };
  EXPECT_EQ(plain_output, launch(d_row, d_weights, d_scales, d_zero_points,
                                 nullptr, 1, kPlainRows, 0));
  EXPECT_EQ(verify_output, launch(d_rows, d_weights, d_scales, d_zero_points,
                                  nullptr, kVerifyRows, kPlainRows, 0));
  EXPECT_EQ(scaled_output,
            launch(d_row, d_weights, d_scales, nullptr, nullptr, 1, kPlainRows,
                   0));
  const auto* segment = static_cast<const uint8_t*>(d_segment);
  EXPECT_EQ(gated_output,
            launch(d_row, segment + kWeightOffset, segment + kScaleOffset,
                   segment + kZeroPointOffset, d_norm, 1, kGatedChannels,
                   kLiteRtNvidiaGemmGateSilu));
  for (void* allocation : allocations) cudaFree(allocation);

  // The plain projection against sum s (q - z) x in double: its rows' error
  // is BF16's rounding. Without the zero points the outputs are others.
  double error = 0.0;
  double norm = 0.0;
  size_t same_without_zero_points = 0;
  for (int channel = 0; channel < kPlainRows; ++channel) {
    double sum = 0.0;
    for (int block = 0; block < kBlocks; ++block) {
      const size_t at = static_cast<size_t>(channel) * kBlocks + block;
      double partial = 0.0;
      for (int column = block * kBlock; column < (block + 1) * kBlock;
           ++column) {
        const uint8_t byte =
            plain_weights[(static_cast<size_t>(channel) * kColumns + column) /
                          2];
        const int nibble = (byte >> ((column & 1) * 4)) & 15;
        partial += (static_cast<double>((nibble ^ 8) - 8) -
                    plain_zero_points[at]) *
                   Bf16BitsToFloat(row[column]);
      }
      sum += scale_value(plain_scales[at]) * partial;
    }
    const double value = Bf16BitsToFloat(plain_output[channel]);
    error += (value - sum) * (value - sum);
    norm += sum * sum;
    same_without_zero_points +=
        plain_output[channel] == scaled_output[channel] ? 1 : 0;
  }
  EXPECT_LE(std::sqrt(error), 3.0e-3 * std::sqrt(norm));
  EXPECT_LT(same_without_zero_points, static_cast<size_t>(kPlainRows) / 10);
}

// ============================================================================
// LiteRtNvidiaRotatedLinearGroup tests
// ============================================================================

nvinfer1::PluginTensorDesc MakeGroupTensorDesc(nvinfer1::DataType type,
                                               const nvinfer1::Dims& dims) {
  nvinfer1::PluginTensorDesc desc{};
  desc.dims = dims;
  desc.type = type;
  desc.format = nvinfer1::TensorFormat::kLINEAR;
  desc.scale = 1.0f;
  return desc;
}

RotatedLinearGroupSpec MakeValidGroupSpec() {
  // Inputs:
  //   0: x BF16 [..., 64]
  //   1: rot_d FP32 [8, 8]
  //   2: rot_m FP32 [8, 8]
  //   3: weights/holder 0
  //   4: weights/holder 1
  //   5: scales FP32 [total_scales]
  RotatedLinearGroupSpec spec;
  spec.columns = 64;
  spec.num_inputs = 6;
  spec.keys = {
      {/*d=*/8, /*two_stage=*/true, /*rot_d_input=*/1, /*rot_m_input=*/2,
       /*tiles=*/2},
      {/*d=*/0, /*two_stage=*/false, /*rot_d_input=*/-1, /*rot_m_input=*/-1,
       /*tiles=*/0},
  };
  spec.members = {
      {/*key=*/0, /*bit_width=*/2, /*channels=*/16, /*centered=*/true,
       /*weight_input=*/3, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/0, /*output_index=*/0, /*output_offset=*/0},
      {/*key=*/0, /*bit_width=*/4, /*channels=*/24, /*centered=*/false,
       /*weight_input=*/3, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/16, /*output_index=*/0, /*output_offset=*/16},
      {/*key=*/1, /*bit_width=*/8, /*channels=*/20, /*centered=*/false,
       /*weight_input=*/4, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/40, /*output_index=*/1, /*output_offset=*/0},
  };
  spec.output_widths = {40, 20};
  return spec;
}

float RoundHalfToEvenHost(float x) {
  const float f = std::floor(x);
  const float diff = x - f;
  if (diff < 0.5f) return f;
  if (diff > 0.5f) return f + 1.0f;
  const int64_t fi = static_cast<int64_t>(f);
  return (fi & 1) == 0 ? f : f + 1.0f;
}

int32_t ClampInt8Host(float v) {
  if (v < -128.0f) return -128;
  if (v > 127.0f) return 127;
  return static_cast<int32_t>(v);
}

std::vector<float> HostKroneckerRotate(const std::vector<uint16_t>& x_bf16,
                                       int32_t rows, int32_t columns, int32_t d,
                                       bool two_stage,
                                       const std::vector<float>& rot_d,
                                       const std::vector<float>& rot_m) {
  std::vector<float> out(static_cast<size_t>(rows) * columns, 0.0f);
  if (d == 0) {
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = Bf16BitsToFloat(x_bf16[i]);
    }
    return out;
  }
  const int32_t m = columns / d;
  std::vector<float> stage1(static_cast<size_t>(columns), 0.0f);
  for (int32_t r = 0; r < rows; ++r) {
    const uint16_t* xr = x_bf16.data() + static_cast<size_t>(r) * columns;
    for (int32_t i = 0; i < m; ++i) {
      for (int32_t j = 0; j < d; ++j) {
        float acc = 0.0f;
        for (int32_t k = 0; k < d; ++k) {
          acc = std::fma(Bf16BitsToFloat(xr[i * d + k]), rot_d[j * d + k], acc);
        }
        stage1[i * d + j] = acc;
      }
    }
    float* out_r = out.data() + static_cast<size_t>(r) * columns;
    if (!two_stage) {
      std::copy(stage1.begin(), stage1.end(), out_r);
    } else {
      for (int32_t p = 0; p < m; ++p) {
        for (int32_t j = 0; j < d; ++j) {
          float acc = 0.0f;
          for (int32_t k = 0; k < m; ++k) {
            acc = std::fma(rot_m[p * m + k], stage1[k * d + j], acc);
          }
          out_r[p * d + j] = acc;
        }
      }
    }
  }
  return out;
}

std::vector<float> HostDynamicInt8Member(const std::vector<float>& rot_rows,
                                         int32_t rows, int32_t columns,
                                         const uint8_t* packed,
                                         int32_t bit_width, int32_t channels,
                                         const float* scales, bool centered) {
  std::vector<float> y(static_cast<size_t>(rows) * channels, 0.0f);
  const int32_t values_per_byte = 8 / bit_width;
  const uint32_t mask = (1u << bit_width) - 1u;
  const int32_t sign = 1 << (bit_width - 1);
  for (int32_t r = 0; r < rows; ++r) {
    const float* x = rot_rows.data() + static_cast<size_t>(r) * columns;
    float rmin = 0.0f;
    float rmax = 0.0f;
    double row_sum = 0.0;
    for (int32_t c = 0; c < columns; ++c) {
      rmin = std::min(rmin, x[c]);
      rmax = std::max(rmax, x[c]);
      row_sum += static_cast<double>(x[c]);
    }
    const float range = rmax - rmin;
    const float row_scale = range / 255.0f;
    const float inv = 255.0f / std::max(range, 1e-30f);
    const int32_t zp =
        ClampInt8Host(RoundHalfToEvenHost(std::fma(-rmin, inv, -128.0f)));
    std::vector<int32_t> q_int(static_cast<size_t>(columns));
    for (int32_t c = 0; c < columns; ++c) {
      const int32_t q = ClampInt8Host(
          RoundHalfToEvenHost(std::fma(x[c], inv, static_cast<float>(zp))));
      q_int[static_cast<size_t>(c)] = q - zp;
    }
    for (int32_t ch = 0; ch < channels; ++ch) {
      double acc = 0.0;
      for (int32_t c = 0; c < columns; ++c) {
        const size_t idx = static_cast<size_t>(ch) * columns + c;
        const int32_t raw = (packed[idx / values_per_byte] >>
                             (bit_width * (idx % values_per_byte))) &
                            mask;
        const int32_t code = (raw ^ sign) - sign;
        acc += static_cast<double>(q_int[static_cast<size_t>(c)]) * code;
      }
      double t = acc * static_cast<double>(row_scale) *
                 static_cast<double>(scales[ch]);
      if (centered) {
        t += 0.5 * static_cast<double>(scales[ch]) * row_sum;
      }
      y[static_cast<size_t>(r) * channels + ch] = static_cast<float>(t);
    }
  }
  return y;
}

int32_t Bf16OrderedIndex(uint16_t bits) {
  return (bits & 0x8000u) != 0 ? -static_cast<int32_t>(bits & 0x7fffu)
                               : static_cast<int32_t>(bits);
}

TEST(SubbyteGemvPluginTest, RotatedLinearGroupFieldRoundTripAndCreatorRejects) {
  EnsureSubbyteGemvPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaRotatedLinearGroup", "1",
                                      ""));
  ASSERT_NE(creator, nullptr);

  const RotatedLinearGroupSpec valid = MakeValidGroupSpec();
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGroupPlugin(valid));
  ASSERT_NE(plugin, nullptr);

  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  const nvinfer1::PluginFieldCollection* fields =
      runtime->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  EXPECT_EQ(fields->nbFields, 21);
  // Verify serialized key_tiles preserves explicit tiles for rotated keys and
  // 0 for unrotated keys.
  const nvinfer1::PluginField* tiles_field = nullptr;
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    if (std::strcmp(fields->fields[i].name, "key_tiles") == 0) {
      tiles_field = &fields->fields[i];
      break;
    }
  }
  ASSERT_NE(tiles_field, nullptr);
  ASSERT_EQ(tiles_field->length, 2);
  const auto* tiles_data = static_cast<const int32_t*>(tiles_field->data);
  EXPECT_EQ(tiles_data[0], 2);
  EXPECT_EQ(tiles_data[1], 0);

  // Round-trip via creator and clone.
  std::unique_ptr<nvinfer1::IPluginV3> roundtrip(creator->createPlugin(
      "roundtrip", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(roundtrip, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> cloned(roundtrip->clone());
  ASSERT_NE(cloned, nullptr);

  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      cloned->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);
  EXPECT_EQ(build->getNbOutputs(), 2);

  // Verify data type inference and workspace sizing.
  const nvinfer1::DataType in_types[6] = {
      nvinfer1::DataType::kBF16,  nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kINT8,
      nvinfer1::DataType::kINT8,  nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType out_types[2] = {nvinfer1::DataType::kINT32,
                                     nvinfer1::DataType::kINT32};
  EXPECT_EQ(build->getOutputDataTypes(out_types, 2, in_types, 6), 0);
  EXPECT_EQ(out_types[0], nvinfer1::DataType::kBF16);
  EXPECT_EQ(out_types[1], nvinfer1::DataType::kBF16);

  nvinfer1::DataType bad_in_types[6] = {
      nvinfer1::DataType::kBF16,  nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kINT64,
      nvinfer1::DataType::kINT8,  nvinfer1::DataType::kFLOAT};
  EXPECT_NE(build->getOutputDataTypes(out_types, 2, bad_in_types, 6), 0);

  EXPECT_GT(build->getWorkspaceSize(nullptr, 0, nullptr, 0), 0u);

  // Verify > 16 tiles pads tile_ranges workspace to a multiple of 16 pairs.
  {
    RotatedLinearGroupSpec wide_tiles;
    wide_tiles.columns = 80;
    wide_tiles.num_inputs = 4;
    wide_tiles.keys = {{/*d=*/80, /*two_stage=*/false, /*rot_d_input=*/1,
                        /*rot_m_input=*/-1, /*tiles=*/20}};
    wide_tiles.members = {{/*key=*/0, /*bit_width=*/4, /*channels=*/16,
                           /*centered=*/false, /*weight_input=*/2,
                           /*weight_offset=*/0, /*holder_granule=*/0,
                           /*scale_offset=*/0, /*output_index=*/0,
                           /*output_offset=*/0}};
    wide_tiles.output_widths = {16};
    std::unique_ptr<nvinfer1::IPluginV3> wide_plugin(
        CreateRotatedLinearGroupPlugin(wide_tiles));
    ASSERT_NE(wide_plugin, nullptr);
    auto* wide_build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        wide_plugin->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kBUILD));
    ASSERT_NE(wide_build, nullptr);
    // max_rows = 8: rot_buf = align256(8 * 80 * 4 = 2560) = 2560;
    // range_buf = align256(8 * 32 * 2 * 4 = 2048) = 2048; total = 4608.
    EXPECT_EQ(wide_build->getWorkspaceSize(nullptr, 0, nullptr, 0), 4608u);
  }

  // Unrotated-only group needs 0 workspace.
  RotatedLinearGroupSpec unrot;
  unrot.columns = 64;
  unrot.num_inputs = 3;
  unrot.keys = {{0, false, -1, -1}};
  unrot.members = {{0, 4, 32, false, 1, 0, 0, 0, 0, 0}};
  unrot.output_widths = {32};
  std::unique_ptr<nvinfer1::IPluginV3> unrot_plugin(
      CreateRotatedLinearGroupPlugin(unrot));
  ASSERT_NE(unrot_plugin, nullptr);
  auto* unrot_build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      unrot_plugin->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kBUILD));
  EXPECT_EQ(unrot_build->getWorkspaceSize(nullptr, 0, nullptr, 0), 0u);

  // Creator rejects: null, missing field, wrong type, wrong array length,
  // duplicate field.
  EXPECT_EQ(
      creator->createPlugin("null", nullptr, nvinfer1::TensorRTPhase::kBUILD),
      nullptr);
  {
    std::vector<nvinfer1::PluginField> missing(
        fields->fields, fields->fields + fields->nbFields - 1);
    nvinfer1::PluginFieldCollection col{static_cast<int32_t>(missing.size()),
                                        missing.data()};
    EXPECT_EQ(
        creator->createPlugin("missing", &col, nvinfer1::TensorRTPhase::kBUILD),
        nullptr);
  }
  {
    std::vector<nvinfer1::PluginField> dup(fields->fields,
                                           fields->fields + fields->nbFields);
    dup.push_back(fields->fields[0]);
    nvinfer1::PluginFieldCollection col{static_cast<int32_t>(dup.size()),
                                        dup.data()};
    EXPECT_EQ(
        creator->createPlugin("dup", &col, nvinfer1::TensorRTPhase::kBUILD),
        nullptr);
  }
  {
    std::vector<nvinfer1::PluginField> bad_type(
        fields->fields, fields->fields + fields->nbFields);
    bad_type[0].type = nvinfer1::PluginFieldType::kFLOAT32;
    nvinfer1::PluginFieldCollection col{static_cast<int32_t>(bad_type.size()),
                                        bad_type.data()};
    EXPECT_EQ(creator->createPlugin("bad_type", &col,
                                    nvinfer1::TensorRTPhase::kBUILD),
              nullptr);
  }
  {
    std::vector<nvinfer1::PluginField> bad_len(
        fields->fields, fields->fields + fields->nbFields);
    bad_len[5].length = 1;  // key_d length 1 != num_keys 2
    nvinfer1::PluginFieldCollection col{static_cast<int32_t>(bad_len.size()),
                                        bad_len.data()};
    EXPECT_EQ(
        creator->createPlugin("bad_len", &col, nvinfer1::TensorRTPhase::kBUILD),
        nullptr);
  }

  // Factory rejects invalid specs.
  {
    auto bad = valid;
    bad.columns = 24;  // not a multiple of 16
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[1].centered = true;  // INT4 cannot be centered
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.keys[1].two_stage = true;  // d == 0 cannot be two_stage
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[0].output_offset = 4;  // overlap / gap in output 0
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.output_widths[0] = 44;  // uncovered trailing columns
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[0].weight_input = 1;  // collides with rot_d FP32 input
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[0].holder_granule = 16;  // conflicts with member 1's granule 0
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].holder_granule = 24;  // not a power of two
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].holder_granule = 16;
    bad.members[2].weight_offset = 8;  // not 16-byte aligned
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].weight_offset = 16;  // non-zero offset without holder
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].key = 0;  // key 1 becomes orphan
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    std::vector<nvinfer1::PluginField> zero_tiles(
        fields->fields, fields->fields + fields->nbFields);
    const int32_t bad_tiles[2] = {0, 0};
    for (auto& f : zero_tiles) {
      if (std::strcmp(f.name, "key_tiles") == 0) {
        f.data = bad_tiles;
      }
    }
    nvinfer1::PluginFieldCollection col{static_cast<int32_t>(zero_tiles.size()),
                                        zero_tiles.data()};
    EXPECT_EQ(creator->createPlugin("zero_tiles", &col,
                                    nvinfer1::TensorRTPhase::kRUNTIME),
              nullptr);
  }
  {
    auto bad = valid;
    bad.keys[0].tiles = -1;  // negative tiles
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.keys[0].tiles = 3;  // exceeds max_tiles = d / 4 = 2
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.keys[1].tiles = 1;  // non-zero tiles on unrotated key
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
  {
    auto auto_tiles = valid;
    auto_tiles.keys[0].tiles = 0;  // 0 resolves to concrete >= 1 on creation
    std::unique_ptr<nvinfer1::IPluginV3> p(
        CreateRotatedLinearGroupPlugin(auto_tiles));
    ASSERT_NE(p, nullptr);
    auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_NE(rt, nullptr);
    const auto* pf = rt->getFieldsToSerialize();
    ASSERT_NE(pf, nullptr);
    for (int32_t i = 0; i < pf->nbFields; ++i) {
      if (std::strcmp(pf->fields[i].name, "key_tiles") == 0) {
        const auto* td = static_cast<const int32_t*>(pf->fields[i].data);
        EXPECT_GE(td[0], 1);
        EXPECT_EQ(td[1], 0);
      }
    }
  }
  {
    auto bad = valid;
    bad.num_inputs = 7;  // unused input index
    EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);
  }
}

TEST(SubbyteGemvPluginTest, RotatedLinearGroupAliasingAndShapeGuards) {
  const RotatedLinearGroupSpec spec = MakeValidGroupSpec();
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGroupPlugin(spec));
  ASSERT_NE(plugin, nullptr);
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);

  const nvinfer1::PluginTensorDesc in_desc[6] = {
      MakeGroupTensorDesc(nvinfer1::DataType::kBF16,
                          nvinfer1::Dims{3, {1, 2, 64}}),
      MakeGroupTensorDesc(nvinfer1::DataType::kFLOAT,
                          nvinfer1::Dims{2, {8, 8}}),
      MakeGroupTensorDesc(nvinfer1::DataType::kFLOAT,
                          nvinfer1::Dims{2, {8, 8}}),
      MakeGroupTensorDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {1024}}),
      MakeGroupTensorDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {2048}}),
      MakeGroupTensorDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {60}}),
  };
  const nvinfer1::PluginTensorDesc out_desc[2] = {
      MakeGroupTensorDesc(nvinfer1::DataType::kBF16,
                          nvinfer1::Dims{3, {1, 2, 40}}),
      MakeGroupTensorDesc(nvinfer1::DataType::kBF16,
                          nvinfer1::Dims{3, {1, 2, 20}}),
  };
  EXPECT_EQ(runtime->onShapeChange(in_desc, 6, out_desc, 2), 0);

  // > 8 rows rejected by onShapeChange.
  nvinfer1::PluginTensorDesc too_many_in[6];
  std::copy(std::begin(in_desc), std::end(in_desc), std::begin(too_many_in));
  too_many_in[0].dims = nvinfer1::Dims{3, {1, 9, 64}};
  nvinfer1::PluginTensorDesc too_many_out[2];
  std::copy(std::begin(out_desc), std::end(out_desc), std::begin(too_many_out));
  too_many_out[0].dims = nvinfer1::Dims{3, {1, 9, 40}};
  too_many_out[1].dims = nvinfer1::Dims{3, {1, 9, 20}};
  EXPECT_NE(runtime->onShapeChange(too_many_in, 6, too_many_out, 2), 0);

  // Distinct dummy addresses spaced far apart to test aliasing checks before
  // any CUDA launch is attempted.
  alignas(256) uint8_t buf[9][4096] = {};
  const void* inputs[6] = {buf[0], buf[1], buf[2], buf[3], buf[4], buf[5]};
  void* outputs[2] = {buf[6], buf[7]};
  void* ws = buf[8];

  // Null workspace rejected when a rotated key is present.
  EXPECT_NE(
      runtime->enqueue(in_desc, out_desc, inputs, outputs, nullptr, nullptr),
      0);
  // Output aliases x.
  {
    void* aliased_out[2] = {buf[0], buf[7]};
    EXPECT_NE(
        runtime->enqueue(in_desc, out_desc, inputs, aliased_out, ws, nullptr),
        0);
  }
  // Output 1 aliases output 0.
  {
    void* aliased_out[2] = {buf[6], buf[6]};
    EXPECT_NE(
        runtime->enqueue(in_desc, out_desc, inputs, aliased_out, ws, nullptr),
        0);
  }
  // Output aliases workspace.
  {
    void* aliased_out[2] = {buf[6], ws};
    EXPECT_NE(
        runtime->enqueue(in_desc, out_desc, inputs, aliased_out, ws, nullptr),
        0);
  }
  // Workspace aliases x.
  EXPECT_NE(
      runtime->enqueue(in_desc, out_desc, inputs, outputs, buf[0], nullptr), 0);
  // Null output rejected.
  {
    void* null_out[2] = {buf[6], nullptr};
    EXPECT_NE(
        runtime->enqueue(in_desc, out_desc, inputs, null_out, ws, nullptr), 0);
  }
}

TEST(SubbyteGemvPluginTest,
     RotatedLinearGroupMultiHolderConcatAndCaptureReplay) {
  EnsureSubbyteGemvPluginRegistered();
  // Exercises:
  //   - Two rotation keys on one x: key 0 (2-stage d=16, m=8 for I=128) and
  //     key 1 (unrotated).
  //   - Four members mixing INT2 centered, INT4, INT8, and INT2 non-centered.
  //   - Two distinct INT64 weight holders (members 0 & 1 share holder A at
  //     different aligned offsets; members 2 & 3 share holder B).
  //   - Two outputs: output 0 is a concatenated output of members 0 + 1 + 2;
  //     output 1 is standalone member 3.
  //   - Engine serialization, deserialization, rows=1 & rows=4 execution vs
  //     exact host reference, and CUDA graph capture/replay byte equality.
  constexpr int32_t kColumns = 128;
  constexpr int32_t kD = 16;
  constexpr int32_t kM = kColumns / kD;  // 8
  constexpr int32_t kRows = 4;
  constexpr int64_t kGranule = 16;
  constexpr int32_t kCh0 = 24;  // INT2 centered, key 0, holder A, out 0 [0..24)
  constexpr int32_t kCh1 =
      36;  // INT4,          key 0, holder A, out 0 [24..60)
  constexpr int32_t kCh2 =
      18;  // INT8,          key 1, holder B, out 0 [60..78)
  constexpr int32_t kCh3 = 20;  // INT2 plain,    key 0, holder B, out 1 [0..20)
  constexpr int32_t kOut0 = kCh0 + kCh1 + kCh2;
  constexpr int32_t kOut1 = kCh3;
  constexpr int32_t kTotalScales = kCh0 + kCh1 + kCh2 + kCh3;

  const int64_t w0_bytes = static_cast<int64_t>(kCh0) * kColumns * 2 / 8;
  const int64_t w1_bytes = static_cast<int64_t>(kCh1) * kColumns * 4 / 8;
  const int64_t w2_bytes = static_cast<int64_t>(kCh2) * kColumns * 8 / 8;
  const int64_t w3_bytes = static_cast<int64_t>(kCh3) * kColumns * 2 / 8;

  const int64_t w0_off = 128;
  const int64_t w1_off = (w0_off + w0_bytes + 127) / 128 * 128;
  const int64_t seg_a_bytes = (w1_off + w1_bytes + 127) / 128 * 128;

  const int64_t w2_off = 256;
  const int64_t w3_off = (w2_off + w2_bytes + 127) / 128 * 128;
  const int64_t seg_b_bytes = (w3_off + w3_bytes + 127) / 128 * 128;

  // Fill holders with sentinel pattern; write packed weights at aligned offsets
  // relative to the start of the segment (16-byte granule aligns to the first
  // byte of TensorRT's constant allocation).
  std::vector<uint64_t> holder_a((seg_a_bytes + kGranule) / 8,
                                 0x5a5a5a5a5a5a5a5aull);
  std::vector<uint64_t> holder_b((seg_b_bytes + kGranule) / 8,
                                 0xa5a5a5a5a5a5a5a5ull);
  auto* ha_bytes = reinterpret_cast<uint8_t*>(holder_a.data());
  auto* hb_bytes = reinterpret_cast<uint8_t*>(holder_b.data());

  uint32_t state = 20260401u;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (int64_t i = 0; i < w0_bytes; ++i) {
    ha_bytes[w0_off + i] = static_cast<uint8_t>(next());
  }
  for (int64_t i = 0; i < w1_bytes; ++i) {
    ha_bytes[w1_off + i] = static_cast<uint8_t>(next());
  }
  for (int64_t i = 0; i < w2_bytes; ++i) {
    hb_bytes[w2_off + i] = static_cast<uint8_t>(next());
  }
  for (int64_t i = 0; i < w3_bytes; ++i) {
    hb_bytes[w3_off + i] = static_cast<uint8_t>(next());
  }

  // Build orthogonal-ish non-symmetric rotation matrices.
  std::vector<float> rot_d(kD * kD);
  for (int32_t i = 0; i < kD * kD; ++i) {
    rot_d[i] = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }
  std::vector<float> rot_m(kM * kM);
  for (int32_t i = 0; i < kM * kM; ++i) {
    rot_m[i] = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.35f;
  }

  std::vector<float> scales(kTotalScales);
  for (int32_t i = 0; i < kTotalScales; ++i) {
    scales[i] = 0.005f + static_cast<float>(next() % 64) / 2048.0f;
  }

  // Nonzero DC-biased BF16 activations across kRows rows.
  std::vector<uint16_t> x_bf16(static_cast<size_t>(kRows) * kColumns);
  for (int32_t r = 0; r < kRows; ++r) {
    const float dc = 0.35f * static_cast<float>(r + 1);
    for (int32_t c = 0; c < kColumns; ++c) {
      const float v = dc + static_cast<float>(next() % 1024) / 512.0f - 1.0f;
      x_bf16[static_cast<size_t>(r) * kColumns + c] = FloatToBf16Bits(v);
    }
  }

  // Build TRT-RTX engine with LiteRtNvidiaRotatedLinearGroup.
  RotatedLinearGroupSpec spec;
  spec.columns = kColumns;
  spec.num_inputs = 6;
  spec.keys = {
      {/*d=*/kD, /*two_stage=*/true, /*rot_d_input=*/1, /*rot_m_input=*/2,
       /*tiles=*/4},
      {/*d=*/0, /*two_stage=*/false, /*rot_d_input=*/-1, /*rot_m_input=*/-1,
       /*tiles=*/0},
  };
  spec.members = {
      {/*key=*/0, /*bit_width=*/2, /*channels=*/kCh0, /*centered=*/true,
       /*weight_input=*/3, /*weight_offset=*/w0_off,
       /*holder_granule=*/kGranule, /*scale_offset=*/0, /*output_index=*/0,
       /*output_offset=*/0},
      {/*key=*/0, /*bit_width=*/4, /*channels=*/kCh1, /*centered=*/false,
       /*weight_input=*/3, /*weight_offset=*/w1_off,
       /*holder_granule=*/kGranule, /*scale_offset=*/kCh0, /*output_index=*/0,
       /*output_offset=*/kCh0},
      {/*key=*/1, /*bit_width=*/8, /*channels=*/kCh2, /*centered=*/false,
       /*weight_input=*/4, /*weight_offset=*/w2_off,
       /*holder_granule=*/kGranule, /*scale_offset=*/kCh0 + kCh1,
       /*output_index=*/0, /*output_offset=*/kCh0 + kCh1},
      {/*key=*/0, /*bit_width=*/2, /*channels=*/kCh3, /*centered=*/false,
       /*weight_input=*/4, /*weight_offset=*/w3_off,
       /*holder_granule=*/kGranule, /*scale_offset=*/kCh0 + kCh1 + kCh2,
       /*output_index=*/1, /*output_offset=*/0},
  };
  spec.output_widths = {kOut0, kOut1};

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);

  auto* x_in = network->addInput("x", nvinfer1::DataType::kBF16,
                                 nvinfer1::Dims{3, {1, kRows, kColumns}});
  ASSERT_NE(x_in, nullptr);
  auto* rd_layer = network->addConstant(
      nvinfer1::Dims{2, {kD, kD}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rot_d.data(),
                        static_cast<int64_t>(rot_d.size())});
  auto* rm_layer = network->addConstant(
      nvinfer1::Dims{2, {kM, kM}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rot_m.data(),
                        static_cast<int64_t>(rot_m.size())});
  auto* ha_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(holder_a.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT64, holder_a.data(),
                        static_cast<int64_t>(holder_a.size())});
  auto* hb_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(holder_b.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT64, holder_b.data(),
                        static_cast<int64_t>(holder_b.size())});
  auto* sc_layer =
      network->addConstant(nvinfer1::Dims{1, {kTotalScales}},
                           nvinfer1::Weights{nvinfer1::DataType::kFLOAT,
                                             scales.data(), kTotalScales});
  ASSERT_NE(rd_layer, nullptr);
  ASSERT_NE(rm_layer, nullptr);
  ASSERT_NE(ha_layer, nullptr);
  ASSERT_NE(hb_layer, nullptr);
  ASSERT_NE(sc_layer, nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGroupPlugin(spec));
  ASSERT_NE(plugin, nullptr);
  nvinfer1::ITensor* inputs[] = {x_in,
                                 rd_layer->getOutput(0),
                                 rm_layer->getOutput(0),
                                 ha_layer->getOutput(0),
                                 hb_layer->getOutput(0),
                                 sc_layer->getOutput(0)};
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(*network, inputs,
                                                   std::size(inputs), *plugin);
  ASSERT_NE(layer, nullptr);
  ASSERT_EQ(layer->getNbOutputs(), 2);
  auto* out0 = layer->getOutput(0);
  auto* out1 = layer->getOutput(1);
  ASSERT_NE(out0, nullptr);
  ASSERT_NE(out1, nullptr);
  EXPECT_EQ(out0->getDimensions().d[2], kOut0);
  EXPECT_EQ(out1->getDimensions().d[2], kOut1);
  out0->setName("out0");
  out1->setName("out1");
  network->markOutput(*out0);
  network->markOutput(*out1);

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
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  uint16_t* d_x = nullptr;
  uint16_t* d_out0 = nullptr;
  uint16_t* d_out1 = nullptr;
  const size_t out0_elems = static_cast<size_t>(kRows) * kOut0;
  const size_t out1_elems = static_cast<size_t>(kRows) * kOut1;
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_x),
                       x_bf16.size() * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_out0),
                       out0_elems * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&d_out1),
                       out1_elems * sizeof(uint16_t)),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, x_bf16.data(), x_bf16.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress("x", d_x));
  ASSERT_TRUE(context->setTensorAddress("out0", d_out0));
  ASSERT_TRUE(context->setTensorAddress("out1", d_out1));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Uncaptured run.
  ASSERT_EQ(cudaMemsetAsync(d_out0, 0, out0_elems * sizeof(uint16_t), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(d_out1, 0, out1_elems * sizeof(uint16_t), stream),
            cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> plain_out0(out0_elems);
  std::vector<uint16_t> plain_out1(out1_elems);
  ASSERT_EQ(cudaMemcpy(plain_out0.data(), d_out0, out0_elems * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(plain_out1.data(), d_out1, out1_elems * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  // CUDA graph capture & replay must be byte-for-byte equal to plain execution.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(d_out0, 0, out0_elems * sizeof(uint16_t), stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(d_out1, 0, out1_elems * sizeof(uint16_t), stream),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> replay_out0(out0_elems);
  std::vector<uint16_t> replay_out1(out1_elems);
  ASSERT_EQ(cudaMemcpy(replay_out0.data(), d_out0,
                       out0_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(replay_out1.data(), d_out1,
                       out1_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(replay_out0, plain_out0);
  EXPECT_EQ(replay_out1, plain_out1);

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaFree(d_x);
  cudaFree(d_out0);
  cudaFree(d_out1);

  // Compare against host reference (within 1 BF16 ulp).
  const std::vector<float> key0_rot = HostKroneckerRotate(
      x_bf16, kRows, kColumns, kD, /*two_stage=*/true, rot_d, rot_m);
  const std::vector<float> key1_rot = HostKroneckerRotate(
      x_bf16, kRows, kColumns, /*d=*/0, /*two_stage=*/false, {}, {});
  const std::vector<float> ref0 =
      HostDynamicInt8Member(key0_rot, kRows, kColumns, ha_bytes + w0_off, 2,
                            kCh0, scales.data(), /*centered=*/true);
  const std::vector<float> ref1 =
      HostDynamicInt8Member(key0_rot, kRows, kColumns, ha_bytes + w1_off, 4,
                            kCh1, scales.data() + kCh0, /*centered=*/false);
  const std::vector<float> ref2 =
      HostDynamicInt8Member(key1_rot, kRows, kColumns, hb_bytes + w2_off, 8,
                            kCh2, scales.data() + kCh0 + kCh1,
                            /*centered=*/false);
  const std::vector<float> ref3 =
      HostDynamicInt8Member(key0_rot, kRows, kColumns, hb_bytes + w3_off, 2,
                            kCh3, scales.data() + kCh0 + kCh1 + kCh2,
                            /*centered=*/false);

  const auto check_slice = [](const std::vector<uint16_t>& actual,
                              int32_t stride, int32_t offset,
                              const std::vector<float>& expected, int32_t rows,
                              int32_t channels, const char* label) {
    for (int32_t r = 0; r < rows; ++r) {
      for (int32_t ch = 0; ch < channels; ++ch) {
        const uint16_t got_bits =
            actual[static_cast<size_t>(r) * stride + offset + ch];
        const uint16_t exp_bits =
            FloatToBf16Bits(expected[static_cast<size_t>(r) * channels + ch]);
        const int32_t ulp =
            std::abs(Bf16OrderedIndex(got_bits) - Bf16OrderedIndex(exp_bits));
        EXPECT_LE(ulp, 1) << label << " row=" << r << " ch=" << ch
                          << " got=" << Bf16BitsToFloat(got_bits)
                          << " exp=" << expected[r * channels + ch];
      }
    }
  };
  check_slice(plain_out0, kOut0, 0, ref0, kRows, kCh0, "m0_int2_centered");
  check_slice(plain_out0, kOut0, kCh0, ref1, kRows, kCh1, "m1_int4");
  check_slice(plain_out0, kOut0, kCh0 + kCh1, ref2, kRows, kCh2,
              "m2_unrot_int8");
  check_slice(plain_out1, kOut1, 0, ref3, kRows, kCh3, "m3_int2_plain");
}

TEST(SubbyteGemvPluginTest, Fp32OutputAndScalesFieldsAndNumerics) {
  // Default per-channel GEMV still serializes exactly 13 fields (default
  // engines unchanged). Setting output_fp32 / scales_fp32 adds only the set
  // optional fields and round-trips through creator, clone, and SlotRowsTwin.
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaSubbyteGemv", "1", ""));
  ASSERT_NE(creator, nullptr);
  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  auto build_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneBuild*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  };

  {
    std::unique_ptr<nvinfer1::IPluginV3> def(
        CreateSubbyteGemvPlugin(/*bit_width=*/4, /*rows=*/16, /*columns=*/64));
    ASSERT_NE(def, nullptr);
    EXPECT_EQ(runtime_of(def.get())->getFieldsToSerialize()->nbFields, 13);

    std::unique_ptr<nvinfer1::IPluginV3> both(CreateSubbyteGemvPlugin(
        /*bit_width=*/4, /*rows=*/16, /*columns=*/64, /*gate=*/0,
        /*gemm=*/false, /*weight_offset=*/0, /*holder_granule=*/0,
        /*scale_block=*/0, /*scale_offset=*/-1, /*norm_eps=*/-1.0f,
        /*norm_multiplier=*/1.0f, /*row_positions=*/false,
        /*int8_blockwise=*/false, /*slot_rows=*/false, /*output_fp32=*/true,
        /*scales_fp32=*/true));
    ASSERT_NE(both, nullptr);
    const auto* fields = runtime_of(both.get())->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(fields->nbFields, 15);

    std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
        "restored", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(runtime_of(restored.get())->getFieldsToSerialize()->nbFields, 15);
    const nvinfer1::DataType in_types[3] = {nvinfer1::DataType::kBF16,
                                            nvinfer1::DataType::kINT8,
                                            nvinfer1::DataType::kFLOAT};
    nvinfer1::DataType out_type = nvinfer1::DataType::kBF16;
    ASSERT_EQ(
        build_of(restored.get())->getOutputDataTypes(&out_type, 1, in_types, 3),
        0);
    EXPECT_EQ(out_type, nvinfer1::DataType::kFLOAT);

    std::unique_ptr<nvinfer1::IPluginV3> twin(
        SubbyteGemvSlotRowsPlugin(*restored));
    ASSERT_NE(twin, nullptr);
    EXPECT_EQ(runtime_of(twin.get())->getFieldsToSerialize()->nbFields, 15);

    // Reject FP32 output/scales on GEMM or blockwise plugins.
    EXPECT_EQ(CreateSubbyteGemvPlugin(
                  /*bit_width=*/4, /*rows=*/16, /*columns=*/64, /*gate=*/0,
                  /*gemm=*/true, 0, 0, 0, -1, -1.0f, 1.0f, false, false, false,
                  /*output_fp32=*/true, /*scales_fp32=*/false),
              nullptr);
    EXPECT_EQ(CreateSubbyteGemvPlugin(
                  /*bit_width=*/4, /*rows=*/16, /*columns=*/64, /*gate=*/0,
                  /*gemm=*/false, 0, 0, /*scale_block=*/32, -1, -1.0f, 1.0f,
                  false, false, false, /*output_fp32=*/false,
                  /*scales_fp32=*/true),
              nullptr);
  }

  // Build and execute an engine with FP32 output and FP32 scales and verify
  // bitwise match against direct kernel output (no BF16 logit rounding).
  constexpr int32_t kRows = 2;
  constexpr int32_t kColumns = 64;
  constexpr int32_t kChannels = 19;
  std::vector<uint16_t> act(static_cast<size_t>(kRows) * kColumns);
  for (size_t i = 0; i < act.size(); ++i) {
    act[i] = FloatToBf16Bits(1.5f + 0.125f * static_cast<int>(i % 15 - 7));
  }
  std::vector<uint8_t> packed(static_cast<size_t>(kChannels) * kColumns / 2);
  for (size_t i = 0; i < packed.size(); ++i) {
    packed[i] = static_cast<uint8_t>((i * 47 + 9) & 0xffu);
  }
  std::vector<float> scales(kChannels);
  for (int32_t c = 0; c < kChannels; ++c) {
    scales[c] = 0.031719f + 0.002113f * static_cast<float>(c % 7);
  }

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);
  auto* act_in = network->addInput("x", nvinfer1::DataType::kBF16,
                                   nvinfer1::Dims{3, {1, kRows, kColumns}});
  auto* w_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int32_t>(packed.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, packed.data(),
                        static_cast<int64_t>(packed.size())});
  auto* s_layer = network->addConstant(
      nvinfer1::Dims{1, {kChannels}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, scales.data(), kChannels});
  ASSERT_NE(act_in, nullptr);
  ASSERT_NE(w_layer, nullptr);
  ASSERT_NE(s_layer, nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateSubbyteGemvPlugin(
      /*bit_width=*/4, kChannels, kColumns, /*gate=*/0, /*gemm=*/false, 0, 0, 0,
      -1, -1.0f, 1.0f, false, false, false, /*output_fp32=*/true,
      /*scales_fp32=*/true));
  ASSERT_NE(plugin, nullptr);
  nvinfer1::ITensor* inputs[] = {act_in, w_layer->getOutput(0),
                                 s_layer->getOutput(0)};
  auto* layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network, inputs, 3, *plugin);
  ASSERT_NE(layer, nullptr);
  auto* out = layer->getOutput(0);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(out->getType(), nvinfer1::DataType::kFLOAT);
  out->setName("y");
  network->markOutput(*out);

  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  network.reset();
  plugin.reset();

  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  std::unique_ptr<nvinfer1::ICudaEngine> engine(
      runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  void* d_x = nullptr;
  void* d_w = nullptr;
  void* d_s = nullptr;
  void* d_y = nullptr;
  void* d_ref = nullptr;
  const size_t y_elems = static_cast<size_t>(kRows) * kChannels;
  ASSERT_EQ(cudaMalloc(&d_x, act.size() * sizeof(uint16_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_w, packed.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_s, scales.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_y, y_elems * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_ref, y_elems * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, act.data(), act.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_w, packed.data(), packed.size(), cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_s, scales.data(), scales.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress("x", d_x));
  ASSERT_TRUE(context->setTensorAddress("y", d_y));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
                d_x, static_cast<const uint8_t*>(d_w), d_s, nullptr, 0.0f, 1.0f,
                d_ref, /*bit_width=*/4, kRows, kColumns, kChannels,
                /*output_fp32=*/1, /*scales_fp32=*/1, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<uint32_t> got_bits(y_elems);
  std::vector<uint32_t> ref_bits(y_elems);
  ASSERT_EQ(cudaMemcpy(got_bits.data(), d_y, y_elems * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(ref_bits.data(), d_ref, y_elems * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(got_bits, ref_bits);

  cudaStreamDestroy(stream);
  cudaFree(d_x);
  cudaFree(d_w);
  cudaFree(d_s);
  cudaFree(d_y);
  cudaFree(d_ref);
}

TEST(SubbyteGemvPluginTest, RangedInt8SwigluFieldsValidationAndNumerics) {
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaSubbyteGemv", "1", ""));
  ASSERT_NE(creator, nullptr);
  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  auto build_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneBuild*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  };

  // Unranged plugin serializes no gate_first or gate_size fields.
  {
    std::unique_ptr<nvinfer1::IPluginV3> plain(
        CreateSubbyteGemvPlugin(/*bit_width=*/8, /*rows=*/1280,
                                /*columns=*/2048));
    ASSERT_NE(plain, nullptr);
    const auto* fields = runtime_of(plain.get())->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(fields->nbFields, 13);
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      EXPECT_STRNE(fields->fields[i].name, "gate_first");
      EXPECT_STRNE(fields->fields[i].name, "gate_size");
    }
  }

  // Ranged plugin with plain rows: 2 outputs, 15 serialized fields, creator
  // round-trip, and null SlotRowsTwin.
  {
    std::unique_ptr<nvinfer1::IPluginV3> ranged(CreateSubbyteGemvPlugin(
        /*bit_width=*/8, /*rows=*/1280, /*columns=*/2048,
        /*gate=*/kLiteRtNvidiaGemmGateSilu, /*gemm=*/false, 0, 0, 0, -1, -1.0f,
        1.0f, false, false, false, false, false, /*gate_first=*/256,
        /*gate_size=*/512));
    ASSERT_NE(ranged, nullptr);
    EXPECT_EQ(build_of(ranged.get())->getNbOutputs(), 2);
    EXPECT_EQ(SubbyteGemvSlotRowsPlugin(*ranged), nullptr);
    const auto* fields = runtime_of(ranged.get())->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(fields->nbFields, 15);
    bool saw_first = false;
    bool saw_size = false;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      if (std::strcmp(fields->fields[i].name, "gate_first") == 0) {
        saw_first = true;
      }
      if (std::strcmp(fields->fields[i].name, "gate_size") == 0) {
        saw_size = true;
      }
    }
    EXPECT_TRUE(saw_first);
    EXPECT_TRUE(saw_size);

    std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
        "restored_ranged", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(build_of(restored.get())->getNbOutputs(), 2);
    EXPECT_EQ(runtime_of(restored.get())->getFieldsToSerialize()->nbFields, 15);
  }

  // Ranged plugin with rows == 2 * gate_size: 1 output.
  {
    std::unique_ptr<nvinfer1::IPluginV3> one_out(CreateSubbyteGemvPlugin(
        /*bit_width=*/8, /*rows=*/1024, /*columns=*/2048,
        /*gate=*/kLiteRtNvidiaGemmGateSilu, /*gemm=*/false, 0, 0, 0, -1, -1.0f,
        1.0f, false, false, false, false, false, /*gate_first=*/0,
        /*gate_size=*/512));
    ASSERT_NE(one_out, nullptr);
    EXPECT_EQ(build_of(one_out.get())->getNbOutputs(), 1);
  }

  // Rejections listed in §3.8.
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/4, 1280, 2048, kLiteRtNvidiaGemmGateSilu, false,
                0, 0, 0, -1, -1.0f, 1.0f, false, false, false, false, false, 0,
                512),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, 1280, 2048, kLiteRtNvidiaGemmGateSilu,
                /*gemm=*/true, 0, 0, 0, -1, -1.0f, 1.0f, false, false, false,
                false, false, 0, 512),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, 1280, 2048, kLiteRtNvidiaGemmGateSilu, false,
                0, 0, /*scale_block=*/32, -1, -1.0f, 1.0f, false, false, false,
                false, false, 0, 512),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, 1280, 2048, kLiteRtNvidiaGemmGateGeluTanh,
                false, 0, 0, 0, -1, -1.0f, 1.0f, false, false, false, false,
                false, 0, 512),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, 1280, 2048, kLiteRtNvidiaGemmGateSilu, false,
                0, 0, 0, -1, /*norm_eps=*/1e-6f, 1.0f, false, false, false,
                false, false, 0, 512),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, 1024, 2048, kLiteRtNvidiaGemmGateSilu, false,
                0, 0, 0, -1, -1.0f, 1.0f, false, false, false, false, false,
                /*gate_first=*/1, /*gate_size=*/512),
            nullptr);
  EXPECT_EQ(CreateSubbyteGemvPlugin(
                /*bit_width=*/8, 1280, 2048, 0, false, 0, 0, 0, -1, -1.0f, 1.0f,
                false, false, false, false, false, /*gate_first=*/16,
                /*gate_size=*/0),
            nullptr);

  // Build and execute 2-output and 1-output ranged plugins; outputs match
  // LiteRtNvidiaLaunchBf16Int8SwigluGemv bit for bit.
  struct RunCase {
    int32_t rows;
    int32_t columns;
    int32_t gate_first;
    int32_t gate_size;
  };
  for (const RunCase& c : {RunCase{640, 512, 128, 256},
                           RunCase{512, 512, 0, 256}}) {
    const int32_t plain_rows = c.rows - 2 * c.gate_size;
    std::vector<uint16_t> act(c.columns);
    for (int32_t k = 0; k < c.columns; ++k) {
      act[k] = FloatToBf16Bits(-0.8f + 0.05f * static_cast<int>(k % 33));
    }
    std::vector<uint8_t> weights(static_cast<size_t>(c.rows) * c.columns);
    for (size_t i = 0; i < weights.size(); ++i) {
      weights[i] = static_cast<uint8_t>((i * 59 + 13) & 0xffu);
    }
    std::vector<uint16_t> scales(c.rows);
    for (int32_t r = 0; r < c.rows; ++r) {
      scales[r] = FloatToBf16Bits(0.004f + 0.0005f * static_cast<int>(r % 13));
    }

    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(/*flags=*/0));
    ASSERT_NE(network, nullptr);
    auto* act_in = network->addInput("x", nvinfer1::DataType::kBF16,
                                     nvinfer1::Dims{3, {1, 1, c.columns}});
    auto* w_layer = network->addConstant(
        nvinfer1::Dims{1, {static_cast<int32_t>(weights.size())}},
        nvinfer1::Weights{nvinfer1::DataType::kINT8, weights.data(),
                          static_cast<int64_t>(weights.size())});
    auto* s_layer = network->addConstant(
        nvinfer1::Dims{1, {c.rows}},
        nvinfer1::Weights{nvinfer1::DataType::kBF16, scales.data(), c.rows});
    ASSERT_NE(act_in, nullptr);
    ASSERT_NE(w_layer, nullptr);
    ASSERT_NE(s_layer, nullptr);

    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateSubbyteGemvPlugin(
        /*bit_width=*/8, c.rows, c.columns, kLiteRtNvidiaGemmGateSilu,
        /*gemm=*/false, 0, 0, 0, -1, -1.0f, 1.0f, false, false, false, false,
        false, c.gate_first, c.gate_size));
    ASSERT_NE(plugin, nullptr);
    nvinfer1::ITensor* inputs[] = {act_in, w_layer->getOutput(0),
                                   s_layer->getOutput(0)};
    auto* layer =
        tensorrt_rtx_1_5_0_99::AddPluginV3(*network, inputs, 3, *plugin);
    ASSERT_NE(layer, nullptr);
    ASSERT_EQ(layer->getNbOutputs(), plain_rows > 0 ? 2 : 1);
    auto* out0 = layer->getOutput(0);
    ASSERT_NE(out0, nullptr);
    EXPECT_EQ(out0->getDimensions().d[2], c.gate_size);
    out0->setName("gated");
    network->markOutput(*out0);
    if (plain_rows > 0) {
      auto* out1 = layer->getOutput(1);
      ASSERT_NE(out1, nullptr);
      EXPECT_EQ(out1->getDimensions().d[2], plain_rows);
      out1->setName("plain");
      network->markOutput(*out1);
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    ASSERT_NE(serialized, nullptr);
    network.reset();
    plugin.reset();

    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IExecutionContext> context(
        engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    void* d_x = nullptr;
    void* d_w = nullptr;
    void* d_s = nullptr;
    void* d_gated = nullptr;
    void* d_plain = nullptr;
    void* d_ref_gated = nullptr;
    void* d_ref_plain = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, act.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_w, weights.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_s, scales.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gated, static_cast<size_t>(c.gate_size) * 2),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ref_gated, static_cast<size_t>(c.gate_size) * 2),
              cudaSuccess);
    if (plain_rows > 0) {
      ASSERT_EQ(cudaMalloc(&d_plain, static_cast<size_t>(plain_rows) * 2),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&d_ref_plain, static_cast<size_t>(plain_rows) * 2),
                cudaSuccess);
    }
    ASSERT_EQ(
        cudaMemcpy(d_x, act.data(), act.size() * 2, cudaMemcpyHostToDevice),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w, weights.data(), weights.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_s, scales.data(), scales.size() * 2,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(context->setTensorAddress("x", d_x));
    ASSERT_TRUE(context->setTensorAddress("gated", d_gated));
    if (plain_rows > 0) {
      ASSERT_TRUE(context->setTensorAddress("plain", d_plain));
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(context->enqueueV3(stream));
    ASSERT_EQ(LiteRtNvidiaLaunchBf16Int8SwigluGemv(
                  d_x, static_cast<const uint8_t*>(d_w), d_s, d_ref_gated,
                  d_ref_plain, c.columns, c.rows, c.gate_first, c.gate_size,
                  stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<uint16_t> got_g(c.gate_size);
    std::vector<uint16_t> ref_g(c.gate_size);
    ASSERT_EQ(cudaMemcpy(got_g.data(), d_gated, got_g.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(ref_g.data(), d_ref_gated, ref_g.size() * 2,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(got_g, ref_g);
    if (plain_rows > 0) {
      std::vector<uint16_t> got_p(plain_rows);
      std::vector<uint16_t> ref_p(plain_rows);
      ASSERT_EQ(cudaMemcpy(got_p.data(), d_plain, got_p.size() * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ref_p.data(), d_ref_plain, ref_p.size() * 2,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(got_p, ref_p);
    }

    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_s);
    cudaFree(d_gated);
    cudaFree(d_ref_gated);
    if (d_plain != nullptr) cudaFree(d_plain);
    if (d_ref_plain != nullptr) cudaFree(d_ref_plain);
  }
}

TEST(RotatedLinearGroupPluginTest, OutputFp32FieldRoundTripAndValidation) {
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaRotatedLinearGroup", "1",
                                      ""));
  ASSERT_NE(creator, nullptr);
  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };
  auto build_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneBuild*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  };

  RotatedLinearGroupSpec spec;
  spec.columns = 64;
  spec.num_inputs = 4;  // x, w0, w1, scales
  spec.keys = {{/*d=*/0, /*two_stage=*/false, -1, -1, 0}};
  spec.members = {
      {/*key=*/0, /*bit_width=*/2, /*channels=*/16, /*centered=*/true,
       /*weight_input=*/1, 0, 0, /*scale_offset=*/0, /*output_index=*/0,
       /*output_offset=*/0},
      {/*key=*/0, /*bit_width=*/4, /*channels=*/12, /*centered=*/false,
       /*weight_input=*/2, 0, 0, /*scale_offset=*/16, /*output_index=*/1,
       /*output_offset=*/0},
  };
  spec.output_widths = {16, 12};

  // All-false output_fp32 canonicalizes to 21 fields (unchanged default).
  spec.output_fp32 = {false, false};
  std::unique_ptr<nvinfer1::IPluginV3> all_bf16(
      CreateRotatedLinearGroupPlugin(spec));
  ASSERT_NE(all_bf16, nullptr);
  EXPECT_EQ(runtime_of(all_bf16.get())->getFieldsToSerialize()->nbFields, 21);

  // Mixed FP32 + BF16 outputs serialize 22 fields and round-trip cleanly.
  spec.output_fp32 = {true, false};
  std::unique_ptr<nvinfer1::IPluginV3> mixed(
      CreateRotatedLinearGroupPlugin(spec));
  ASSERT_NE(mixed, nullptr);
  const auto* fields = runtime_of(mixed.get())->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  EXPECT_EQ(fields->nbFields, 22);

  std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
      "restored", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(runtime_of(restored.get())->getFieldsToSerialize()->nbFields, 22);
  const nvinfer1::DataType in_types[4] = {
      nvinfer1::DataType::kBF16, nvinfer1::DataType::kINT8,
      nvinfer1::DataType::kINT8, nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType out_types[2] = {};
  ASSERT_EQ(
      build_of(restored.get())->getOutputDataTypes(out_types, 2, in_types, 4),
      0);
  EXPECT_EQ(out_types[0], nvinfer1::DataType::kFLOAT);
  EXPECT_EQ(out_types[1], nvinfer1::DataType::kBF16);

  // Mismatched output_fp32 length rejected.
  RotatedLinearGroupSpec bad = spec;
  bad.output_fp32 = {true};
  EXPECT_EQ(CreateRotatedLinearGroupPlugin(bad), nullptr);

  // Creator rejects invalid value in output_fp32 field.
  std::vector<nvinfer1::PluginField> bad_fields(
      fields->fields, fields->fields + fields->nbFields);
  const int32_t bad_flags[2] = {2, 0};
  for (auto& f : bad_fields) {
    if (std::strcmp(f.name, "output_fp32") == 0) {
      f.data = bad_flags;
    }
  }
  const nvinfer1::PluginFieldCollection bad_fc{
      static_cast<int32_t>(bad_fields.size()), bad_fields.data()};
  EXPECT_EQ(
      creator->createPlugin("bad", &bad_fc, nvinfer1::TensorRTPhase::kRUNTIME),
      nullptr);
}

TEST(RotatedLinearGroupPluginTest,
     FusedSingleLaunchMatchesTwoLaunchesAndGraphCapture) {
  struct ScopedFusedToggle {
    explicit ScopedFusedToggle(int32_t enabled) {
      SetRotatedGroupPluginFusedForTest(enabled);
      LiteRtNvidiaSetRotatedGroupFusedForTest(enabled);
    }
    ~ScopedFusedToggle() {
      SetRotatedGroupPluginFusedForTest(-1);
      LiteRtNvidiaSetRotatedGroupFusedForTest(-1);
    }
  };

  constexpr int32_t kRows = 1;
  constexpr int32_t kColumns = 1024;
  constexpr int32_t kD = 32;
  constexpr int32_t kM = kColumns / kD;
  constexpr int32_t kCh0 = 64;
  constexpr int32_t kCh1 = 96;
  constexpr int32_t kTotalScales = kCh0 + kCh1;

  uint32_t seed = 0x51a7f319u;
  auto next = [&]() -> uint32_t {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 16;
  };

  std::vector<uint8_t> w0(static_cast<size_t>(kCh0) * kColumns * 2 / 8);
  std::vector<uint8_t> w1(static_cast<size_t>(kCh1) * kColumns * 4 / 8);
  for (uint8_t& b : w0) b = static_cast<uint8_t>(next() & 0xffu);
  for (uint8_t& b : w1) b = static_cast<uint8_t>(next() & 0xffu);

  std::vector<float> rot_d(static_cast<size_t>(kD) * kD);
  std::vector<float> rot_m(static_cast<size_t>(kM) * kM);
  for (float& v : rot_d) {
    v = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }
  for (float& v : rot_m) {
    v = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }
  std::vector<float> scales(kTotalScales);
  for (float& s : scales) {
    s = 0.005f + static_cast<float>(next() % 64) / 2048.0f;
  }

  RotatedLinearGroupSpec spec;
  spec.columns = kColumns;
  spec.num_inputs = 6;  // x, rot_d, rot_m, w0, w1, scales
  spec.keys = {
      {/*d=*/kD, /*two_stage=*/true, /*rot_d_input=*/1, /*rot_m_input=*/2,
       /*tiles=*/4},
  };
  spec.members = {
      {/*key=*/0, /*bit_width=*/2, /*channels=*/kCh0, /*centered=*/true,
       /*weight_input=*/3, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/0, /*output_index=*/0, /*output_offset=*/0},
      {/*key=*/0, /*bit_width=*/4, /*channels=*/kCh1, /*centered=*/false,
       /*weight_input=*/4, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/kCh0, /*output_index=*/1, /*output_offset=*/0},
  };
  spec.output_widths = {kCh0, kCh1};

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);

  auto* x_in = network->addInput("x", nvinfer1::DataType::kBF16,
                                 nvinfer1::Dims{3, {1, kRows, kColumns}});
  auto* rd_layer = network->addConstant(
      nvinfer1::Dims{2, {kD, kD}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rot_d.data(),
                        static_cast<int64_t>(rot_d.size())});
  auto* rm_layer = network->addConstant(
      nvinfer1::Dims{2, {kM, kM}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rot_m.data(),
                        static_cast<int64_t>(rot_m.size())});
  auto* w0_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(w0.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, w0.data(),
                        static_cast<int64_t>(w0.size())});
  auto* w1_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(w1.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, w1.data(),
                        static_cast<int64_t>(w1.size())});
  auto* sc_layer =
      network->addConstant(nvinfer1::Dims{1, {kTotalScales}},
                           nvinfer1::Weights{nvinfer1::DataType::kFLOAT,
                                             scales.data(), kTotalScales});
  ASSERT_NE(x_in, nullptr);
  ASSERT_NE(rd_layer, nullptr);
  ASSERT_NE(rm_layer, nullptr);
  ASSERT_NE(w0_layer, nullptr);
  ASSERT_NE(w1_layer, nullptr);
  ASSERT_NE(sc_layer, nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGroupPlugin(spec));
  ASSERT_NE(plugin, nullptr);
  nvinfer1::ITensor* inputs[] = {
      x_in,
      rd_layer->getOutput(0),
      rm_layer->getOutput(0),
      w0_layer->getOutput(0),
      w1_layer->getOutput(0),
      sc_layer->getOutput(0),
  };
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(*network, inputs,
                                                   std::size(inputs), *plugin);
  ASSERT_NE(layer, nullptr);
  layer->getOutput(0)->setName("out0");
  layer->getOutput(1)->setName("out1");
  network->markOutput(*layer->getOutput(0));
  network->markOutput(*layer->getOutput(1));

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
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  uint16_t* d_x = nullptr;
  uint16_t* d_out0 = nullptr;
  uint16_t* d_out1 = nullptr;
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&d_x), kColumns * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&d_out0), kCh0 * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&d_out1), kCh1 * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress("x", d_x));
  ASSERT_TRUE(context->setTensorAddress("out0", d_out0));
  ASSERT_TRUE(context->setTensorAddress("out1", d_out1));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Capture a CUDA graph with the fused launch enabled, then replay 3 times
  // with distinct inputs and verify bit-for-bit parity against the two-launch
  // fallback on every replay.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  {
    ScopedFusedToggle fused_on(1);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const bool enqueued = context->enqueueV3(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_TRUE(enqueued);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);
  }

  for (int replay = 0; replay < 3; ++replay) {
    std::vector<uint16_t> x_bf16(kColumns);
    const float dc = 0.25f * static_cast<float>(replay + 1);
    for (int32_t c = 0; c < kColumns; ++c) {
      const float v = dc + static_cast<float>(next() % 1024) / 512.0f - 1.0f;
      x_bf16[c] = FloatToBf16Bits(v);
    }
    ASSERT_EQ(cudaMemcpy(d_x, x_bf16.data(), kColumns * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    std::vector<uint16_t> fused_out0(kCh0);
    std::vector<uint16_t> fused_out1(kCh1);
    {
      ScopedFusedToggle fused_on(1);
      ASSERT_EQ(cudaMemsetAsync(d_out0, 0, kCh0 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(d_out1, 0, kCh1 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(fused_out0.data(), d_out0, kCh0 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(fused_out1.data(), d_out1, kCh1 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }

    std::vector<uint16_t> two_out0(kCh0);
    std::vector<uint16_t> two_out1(kCh1);
    {
      ScopedFusedToggle fused_off(0);
      ASSERT_EQ(cudaMemsetAsync(d_out0, 0, kCh0 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(d_out1, 0, kCh1 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(two_out0.data(), d_out0, kCh0 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(two_out1.data(), d_out1, kCh1 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }

    EXPECT_EQ(fused_out0, two_out0) << "replay=" << replay;
    EXPECT_EQ(fused_out1, two_out1) << "replay=" << replay;
  }

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaFree(d_x);
  cudaFree(d_out0);
  cudaFree(d_out1);
}

TEST(RotatedLinearGroupPluginTest,
     InlineSingleLaunchMatchesTwoLaunchesAndGraphCapture) {
  struct ScopedInlineToggle {
    explicit ScopedInlineToggle(int32_t enabled) {
      LiteRtNvidiaSetRotatedGroupInlineForTest(enabled);
    }
    ~ScopedInlineToggle() { LiteRtNvidiaSetRotatedGroupInlineForTest(-1); }
  };

  constexpr int32_t kRows = 1;
  constexpr int32_t kColumns = 512;
  constexpr int32_t kD = 32;
  constexpr int32_t kM = kColumns / kD;
  constexpr int32_t kCh0 = 64;
  constexpr int32_t kCh1 = 96;
  constexpr int32_t kTotalScales = kCh0 + kCh1;

  uint32_t seed = 0x62b8e42au;
  auto next = [&]() -> uint32_t {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 16;
  };

  std::vector<uint8_t> w0(static_cast<size_t>(kCh0) * kColumns * 2 / 8);
  std::vector<uint8_t> w1(static_cast<size_t>(kCh1) * kColumns * 4 / 8);
  for (uint8_t& b : w0) b = static_cast<uint8_t>(next() & 0xffu);
  for (uint8_t& b : w1) b = static_cast<uint8_t>(next() & 0xffu);

  std::vector<float> rot_d(static_cast<size_t>(kD) * kD);
  std::vector<float> rot_m(static_cast<size_t>(kM) * kM);
  for (float& v : rot_d) {
    v = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }
  for (float& v : rot_m) {
    v = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }
  std::vector<float> scales(kTotalScales);
  for (float& s : scales) {
    s = 0.005f + static_cast<float>(next() % 64) / 2048.0f;
  }

  RotatedLinearGroupSpec spec;
  spec.columns = kColumns;
  spec.num_inputs = 6;  // x, rot_d, rot_m, w0, w1, scales
  spec.keys = {
      {/*d=*/kD, /*two_stage=*/true, /*rot_d_input=*/1, /*rot_m_input=*/2,
       /*tiles=*/2},
  };
  spec.members = {
      {/*key=*/0, /*bit_width=*/2, /*channels=*/kCh0, /*centered=*/true,
       /*weight_input=*/3, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/0, /*output_index=*/0, /*output_offset=*/0},
      {/*key=*/0, /*bit_width=*/4, /*channels=*/kCh1, /*centered=*/false,
       /*weight_input=*/4, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/kCh0, /*output_index=*/1, /*output_offset=*/0},
  };
  spec.output_widths = {kCh0, kCh1};

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);

  auto* x_in = network->addInput("x", nvinfer1::DataType::kBF16,
                                 nvinfer1::Dims{3, {1, kRows, kColumns}});
  auto* rd_layer = network->addConstant(
      nvinfer1::Dims{2, {kD, kD}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rot_d.data(),
                        static_cast<int64_t>(rot_d.size())});
  auto* rm_layer = network->addConstant(
      nvinfer1::Dims{2, {kM, kM}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rot_m.data(),
                        static_cast<int64_t>(rot_m.size())});
  auto* w0_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(w0.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, w0.data(),
                        static_cast<int64_t>(w0.size())});
  auto* w1_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(w1.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, w1.data(),
                        static_cast<int64_t>(w1.size())});
  auto* sc_layer =
      network->addConstant(nvinfer1::Dims{1, {kTotalScales}},
                           nvinfer1::Weights{nvinfer1::DataType::kFLOAT,
                                             scales.data(), kTotalScales});
  ASSERT_NE(x_in, nullptr);
  ASSERT_NE(rd_layer, nullptr);
  ASSERT_NE(rm_layer, nullptr);
  ASSERT_NE(w0_layer, nullptr);
  ASSERT_NE(w1_layer, nullptr);
  ASSERT_NE(sc_layer, nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGroupPlugin(spec));
  ASSERT_NE(plugin, nullptr);
  nvinfer1::ITensor* inputs[] = {
      x_in,
      rd_layer->getOutput(0),
      rm_layer->getOutput(0),
      w0_layer->getOutput(0),
      w1_layer->getOutput(0),
      sc_layer->getOutput(0),
  };
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(*network, inputs,
                                                   std::size(inputs), *plugin);
  ASSERT_NE(layer, nullptr);
  layer->getOutput(0)->setName("out0");
  layer->getOutput(1)->setName("out1");
  network->markOutput(*layer->getOutput(0));
  network->markOutput(*layer->getOutput(1));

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
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);

  uint16_t* d_x = nullptr;
  uint16_t* d_out0 = nullptr;
  uint16_t* d_out1 = nullptr;
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&d_x), kColumns * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&d_out0), kCh0 * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&d_out1), kCh1 * sizeof(uint16_t)),
      cudaSuccess);
  ASSERT_TRUE(context->setTensorAddress("x", d_x));
  ASSERT_TRUE(context->setTensorAddress("out0", d_out0));
  ASSERT_TRUE(context->setTensorAddress("out1", d_out1));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Capture both inline-on and inline-off graphs on the same deserialized
  // engine and verify inline saves one kernel launch node.
  cudaGraph_t inline_graph = nullptr;
  cudaGraphExec_t inline_exec = nullptr;
  size_t inline_nodes = 0;
  {
    ScopedInlineToggle inline_on(1);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const bool enqueued = context->enqueueV3(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &inline_graph), cudaSuccess);
    ASSERT_TRUE(enqueued);
    ASSERT_NE(inline_graph, nullptr);
    ASSERT_EQ(cudaGraphGetNodes(inline_graph, nullptr, &inline_nodes),
              cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&inline_exec, inline_graph, /*flags=*/0),
              cudaSuccess);
  }
  size_t two_nodes = 0;
  {
    ScopedInlineToggle inline_off(0);
    cudaGraph_t two_graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const bool enqueued = context->enqueueV3(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &two_graph), cudaSuccess);
    ASSERT_TRUE(enqueued);
    ASSERT_NE(two_graph, nullptr);
    ASSERT_EQ(cudaGraphGetNodes(two_graph, nullptr, &two_nodes), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(two_graph), cudaSuccess);
  }
  EXPECT_EQ(inline_nodes + 1u, two_nodes);

  for (int replay = 0; replay < 3; ++replay) {
    std::vector<uint16_t> x_bf16(kColumns);
    const float dc = 0.25f * static_cast<float>(replay + 1);
    for (int32_t c = 0; c < kColumns; ++c) {
      const float v = dc + static_cast<float>(next() % 1024) / 512.0f - 1.0f;
      x_bf16[c] = FloatToBf16Bits(v);
    }
    ASSERT_EQ(cudaMemcpy(d_x, x_bf16.data(), kColumns * sizeof(uint16_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    std::vector<uint16_t> inline_out0(kCh0);
    std::vector<uint16_t> inline_out1(kCh1);
    {
      ScopedInlineToggle inline_on(1);
      ASSERT_EQ(cudaMemsetAsync(d_out0, 0, kCh0 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(d_out1, 0, kCh1 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(inline_exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(inline_out0.data(), d_out0, kCh0 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(inline_out1.data(), d_out1, kCh1 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }

    std::vector<uint16_t> two_out0(kCh0);
    std::vector<uint16_t> two_out1(kCh1);
    {
      ScopedInlineToggle inline_off(0);
      ASSERT_EQ(cudaMemsetAsync(d_out0, 0, kCh0 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(d_out1, 0, kCh1 * sizeof(uint16_t), stream),
                cudaSuccess);
      ASSERT_TRUE(context->enqueueV3(stream));
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(two_out0.data(), d_out0, kCh0 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(two_out1.data(), d_out1, kCh1 * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }

    EXPECT_EQ(inline_out0, two_out0) << "replay=" << replay;
    EXPECT_EQ(inline_out1, two_out1) << "replay=" << replay;
  }

  cudaGraphExecDestroy(inline_exec);
  cudaGraphDestroy(inline_graph);
  cudaStreamDestroy(stream);
  cudaFree(d_x);
  cudaFree(d_out0);
  cudaFree(d_out1);
}

}  // namespace
}  // namespace litert::nvidia
