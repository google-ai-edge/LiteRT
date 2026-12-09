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

#include "litert/vendors/nvidia/compiler/concat_last_axis_plugin.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/concat_last_axis.h"

namespace litert::nvidia {
namespace {

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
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

nvinfer1::PluginTensorDesc MakeTensorDesc(nvinfer1::DataType type,
                                          nvinfer1::Dims dims) {
  nvinfer1::PluginTensorDesc desc{};
  desc.dims = dims;
  desc.type = type;
  desc.format = nvinfer1::TensorFormat::kLINEAR;
  desc.scale = -1.0f;
  return desc;
}

std::vector<uint8_t> MakeDeterministicBytes(size_t num_bytes, uint32_t seed) {
  std::vector<uint8_t> out(num_bytes);
  uint32_t state = seed;
  for (size_t i = 0; i < num_bytes; ++i) {
    state = state * 1664525u + 1013904223u;
    out[i] = static_cast<uint8_t>((state >> 16) ^ i);
  }
  return out;
}

struct ConcatPluginCase {
  nvinfer1::DataType type;
  int32_t outer_rows;
  std::vector<int32_t> widths;
  // Optional index mapping for testing shared input buffers ([A, B, B], [A,
  // A]).
  std::vector<int32_t> buffer_slot_for_input;
};

void BuildSerializeAndRunCase(const ConcatPluginCase& c) {
  EnsureSubbyteGemvPluginRegistered();
  const int32_t num_inputs = static_cast<int32_t>(c.widths.size());
  ASSERT_GE(num_inputs, kLiteRtNvidiaConcatLastAxisMinInputs);
  ASSERT_LE(num_inputs, kLiteRtNvidiaConcatLastAxisMaxInputs);
  const int32_t elem_bytes = c.type == nvinfer1::DataType::kFLOAT ? 4 : 2;
  const int32_t total_width =
      std::accumulate(c.widths.begin(), c.widths.end(), 0);

  TestLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(/*flags=*/0));
  ASSERT_NE(network, nullptr);

  std::vector<std::string> input_names;
  std::vector<nvinfer1::ITensor*> input_tensors;
  input_names.reserve(num_inputs);
  input_tensors.reserve(num_inputs);
  for (int32_t i = 0; i < num_inputs; ++i) {
    input_names.push_back("in_" + std::to_string(i));
    auto* tensor =
        network->addInput(input_names.back().c_str(), c.type,
                          nvinfer1::Dims{3, {1, c.outer_rows, c.widths[i]}});
    ASSERT_NE(tensor, nullptr);
    input_tensors.push_back(tensor);
  }

  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateConcatLastAxisPlugin(num_inputs));
  ASSERT_NE(plugin, nullptr);
  auto* plugin_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network, input_tensors.data(), num_inputs, *plugin);
  ASSERT_NE(plugin_layer, nullptr);
  ASSERT_EQ(plugin_layer->getNbOutputs(), 1);

  auto* out_tensor = plugin_layer->getOutput(0);
  ASSERT_NE(out_tensor, nullptr);
  EXPECT_EQ(out_tensor->getType(), c.type);
  const nvinfer1::Dims out_dims = out_tensor->getDimensions();
  ASSERT_EQ(out_dims.nbDims, 3);
  EXPECT_EQ(out_dims.d[0], 1);
  EXPECT_EQ(out_dims.d[1], c.outer_rows);
  EXPECT_EQ(out_dims.d[2], total_width);
  out_tensor->setName("out");
  network->markOutput(*out_tensor);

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

  // Determine unique buffer slots (allows testing shared device pointers such
  // as [A, B, B] and [A, A]).
  std::vector<int32_t> slot_for_input = c.buffer_slot_for_input;
  if (slot_for_input.empty()) {
    slot_for_input.resize(num_inputs);
    std::iota(slot_for_input.begin(), slot_for_input.end(), 0);
  }
  ASSERT_EQ(slot_for_input.size(), static_cast<size_t>(num_inputs));

  std::vector<std::vector<uint8_t>> host_inputs(num_inputs);
  std::vector<ScopedDeviceBuffer> dev_inputs(num_inputs);
  for (int32_t i = 0; i < num_inputs; ++i) {
    const int32_t slot = slot_for_input[i];
    ASSERT_GE(slot, 0);
    ASSERT_LT(slot, num_inputs);
    if (slot == i) {
      const size_t bytes = static_cast<size_t>(c.outer_rows) * c.widths[i] *
                           static_cast<size_t>(elem_bytes);
      host_inputs[i] =
          MakeDeterministicBytes(bytes, 1000u + static_cast<uint32_t>(i));
      ASSERT_TRUE(dev_inputs[i].Allocate(bytes));
      ASSERT_EQ(cudaMemcpy(dev_inputs[i].ptr, host_inputs[i].data(), bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    } else {
      ASSERT_EQ(c.widths[i], c.widths[slot]);
      host_inputs[i] = host_inputs[slot];
    }
  }

  const size_t out_bytes = static_cast<size_t>(c.outer_rows) * total_width *
                           static_cast<size_t>(elem_bytes);
  std::vector<uint8_t> expected(out_bytes, 0);
  for (int32_t r = 0; r < c.outer_rows; ++r) {
    size_t dst_col_bytes = 0;
    for (int32_t i = 0; i < num_inputs; ++i) {
      const size_t row_bytes =
          static_cast<size_t>(c.widths[i]) * static_cast<size_t>(elem_bytes);
      const size_t dst_offset =
          static_cast<size_t>(r) * total_width * elem_bytes + dst_col_bytes;
      const size_t src_offset = static_cast<size_t>(r) * row_bytes;
      std::memcpy(expected.data() + dst_offset,
                  host_inputs[i].data() + src_offset, row_bytes);
      dst_col_bytes += row_bytes;
    }
  }

  ScopedDeviceBuffer dev_out;
  ASSERT_TRUE(dev_out.Allocate(out_bytes));
  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  auto bind_addresses = [&](nvinfer1::IExecutionContext* ctx) {
    for (int32_t i = 0; i < num_inputs; ++i) {
      ASSERT_TRUE(ctx->setTensorAddress(input_names[i].c_str(),
                                        dev_inputs[slot_for_input[i]].ptr));
    }
    ASSERT_TRUE(ctx->setTensorAddress("out", dev_out.ptr));
  };

  // Plain execution.
  std::vector<uint8_t> plain_out(out_bytes, 0);
  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    bind_addresses(plain.get());
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    ASSERT_EQ(cudaMemsetAsync(dev_out.ptr, 0, out_bytes, stream.stream),
              cudaSuccess);
    ASSERT_TRUE(plain->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(plain_out.data(), dev_out.ptr, out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(plain_out, expected);
  }

  // 3x kWHOLE_GRAPH_CAPTURE: plain -> capture -> replay.
  std::vector<uint8_t> captured_out(out_bytes, 0);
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
    bind_addresses(captured.get());
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    for (int call = 0; call < 3; ++call) {
      ASSERT_EQ(cudaMemsetAsync(dev_out.ptr, 0, out_bytes, stream.stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
      ASSERT_TRUE(captured->enqueueV3(stream.stream)) << "call=" << call;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    }
    ASSERT_EQ(cudaMemcpy(captured_out.data(), dev_out.ptr, out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  EXPECT_EQ(captured_out, expected);
}

TEST(ConcatLastAxisPluginTest, CreatorRoundTripsAndRejectsInvalidParams) {
  EnsureSubbyteGemvPluginRegistered();
  EXPECT_EQ(CreateConcatLastAxisPlugin(1), nullptr);
  EXPECT_EQ(CreateConcatLastAxisPlugin(5), nullptr);

  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaConcatLastAxis", "1", ""));
  ASSERT_NE(creator, nullptr);

  for (int32_t n = kLiteRtNvidiaConcatLastAxisMinInputs;
       n <= kLiteRtNvidiaConcatLastAxisMaxInputs; ++n) {
    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateConcatLastAxisPlugin(n));
    ASSERT_NE(plugin, nullptr);
    auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        plugin->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    ASSERT_NE(runtime, nullptr);
    const nvinfer1::PluginFieldCollection* fields =
        runtime->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    ASSERT_EQ(fields->nbFields, 1);

    std::unique_ptr<nvinfer1::IPluginV3> roundtrip(creator->createPlugin(
        "roundtrip", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(roundtrip, nullptr);
    auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        roundtrip->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kBUILD));
    ASSERT_NE(build, nullptr);
    EXPECT_EQ(build->getNbOutputs(), 1);
    EXPECT_EQ(build->getWorkspaceSize(nullptr, 0, nullptr, 0), 0u);

    nvinfer1::DataType in_types[] = {
        nvinfer1::DataType::kBF16, nvinfer1::DataType::kBF16,
        nvinfer1::DataType::kBF16, nvinfer1::DataType::kBF16};
    nvinfer1::DataType out_type = nvinfer1::DataType::kINT32;
    EXPECT_EQ(build->getOutputDataTypes(&out_type, 1, in_types, n), 0);
    EXPECT_EQ(out_type, nvinfer1::DataType::kBF16);

    in_types[n - 1] = nvinfer1::DataType::kFLOAT;
    EXPECT_NE(build->getOutputDataTypes(&out_type, 1, in_types, n), 0);

    in_types[0] = nvinfer1::DataType::kINT32;
    in_types[1] = nvinfer1::DataType::kINT32;
    EXPECT_NE(build->getOutputDataTypes(&out_type, 1, in_types, n), 0);

    // Format combination and configurePlugin validation.
    std::vector<nvinfer1::DynamicPluginTensorDesc> in_out(n + 1);
    for (int32_t i = 0; i <= n; ++i) {
      in_out[i].desc = MakeTensorDesc(nvinfer1::DataType::kFLOAT,
                                      nvinfer1::Dims{2, {128, 32}});
      if (i == n) {
        in_out[i].desc.dims.d[1] = 32 * n;
      }
    }
    EXPECT_TRUE(build->supportsFormatCombination(0, in_out.data(), n, 1));
    EXPECT_TRUE(build->supportsFormatCombination(n, in_out.data(), n, 1));
    EXPECT_EQ(build->configurePlugin(in_out.data(), n, &in_out[n], 1), 0);

    in_out[1].desc.type = nvinfer1::DataType::kBF16;
    EXPECT_FALSE(build->supportsFormatCombination(1, in_out.data(), n, 1));
    EXPECT_NE(build->configurePlugin(in_out.data(), n, &in_out[n], 1), 0);
    in_out[1].desc.type = nvinfer1::DataType::kFLOAT;
    in_out[1].desc.dims.d[0] = 64;
    EXPECT_NE(build->configurePlugin(in_out.data(), n, &in_out[n], 1), 0);
  }

  // Invalid creator calls.
  EXPECT_EQ(
      creator->createPlugin("null", nullptr, nvinfer1::TensorRTPhase::kBUILD),
      nullptr);
  int32_t bad_count = 1;
  nvinfer1::PluginField bad_range{"num_inputs", &bad_count,
                                  nvinfer1::PluginFieldType::kINT32, 1};
  nvinfer1::PluginFieldCollection bad_range_col{1, &bad_range};
  EXPECT_EQ(creator->createPlugin("bad_range", &bad_range_col,
                                  nvinfer1::TensorRTPhase::kBUILD),
            nullptr);

  bad_count = 5;
  EXPECT_EQ(creator->createPlugin("too_many", &bad_range_col,
                                  nvinfer1::TensorRTPhase::kBUILD),
            nullptr);

  float float_count = 2.0f;
  nvinfer1::PluginField bad_type{"num_inputs", &float_count,
                                 nvinfer1::PluginFieldType::kFLOAT32, 1};
  nvinfer1::PluginFieldCollection bad_type_col{1, &bad_type};
  EXPECT_EQ(creator->createPlugin("bad_type", &bad_type_col,
                                  nvinfer1::TensorRTPhase::kBUILD),
            nullptr);

  int32_t missing_value = 2;
  nvinfer1::PluginField missing_field{"other_field", &missing_value,
                                      nvinfer1::PluginFieldType::kINT32, 1};
  nvinfer1::PluginFieldCollection missing_col{1, &missing_field};
  EXPECT_EQ(creator->createPlugin("missing", &missing_col,
                                  nvinfer1::TensorRTPhase::kBUILD),
            nullptr);
}

TEST(ConcatLastAxisPluginTest, EnqueueRejectsNullAliasedAndMismatched) {
  std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateConcatLastAxisPlugin(2));
  ASSERT_NE(plugin, nullptr);
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);

  const nvinfer1::PluginTensorDesc in_desc[2] = {
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 128, 64}}),
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 128, 32}})};
  const nvinfer1::PluginTensorDesc out_desc = MakeTensorDesc(
      nvinfer1::DataType::kBF16, nvinfer1::Dims{3, {1, 128, 96}});

  uint16_t dummy_a = 0;
  uint16_t dummy_b = 0;
  uint16_t dummy_out = 0;

  // Null input / output pointers.
  const void* null_in0[2] = {nullptr, &dummy_b};
  void* valid_out[1] = {&dummy_out};
  EXPECT_NE(runtime->enqueue(in_desc, &out_desc, null_in0, valid_out, nullptr,
                             nullptr),
            0);

  const void* valid_in[2] = {&dummy_a, &dummy_b};
  void* null_out[1] = {nullptr};
  EXPECT_NE(runtime->enqueue(in_desc, &out_desc, valid_in, null_out, nullptr,
                             nullptr),
            0);

  // Output aliasing inputs[0] or inputs[1].
  void* alias0[1] = {&dummy_a};
  EXPECT_NE(
      runtime->enqueue(in_desc, &out_desc, valid_in, alias0, nullptr, nullptr),
      0);
  void* alias1[1] = {&dummy_b};
  EXPECT_NE(
      runtime->enqueue(in_desc, &out_desc, valid_in, alias1, nullptr, nullptr),
      0);

  // Leading dimension mismatch and width sum mismatch (does not touch
  // pointers).
  nvinfer1::PluginTensorDesc mismatch_rows[2] = {
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 128, 64}}),
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 64, 32}})};
  EXPECT_NE(runtime->enqueue(mismatch_rows, &out_desc, valid_in, valid_out,
                             nullptr, nullptr),
            0);

  const nvinfer1::PluginTensorDesc wrong_out = MakeTensorDesc(
      nvinfer1::DataType::kBF16, nvinfer1::Dims{3, {1, 128, 80}});
  EXPECT_NE(runtime->enqueue(in_desc, &wrong_out, valid_in, valid_out, nullptr,
                             nullptr),
            0);
}

TEST(ConcatLastAxisPluginTest, ExecutesAndCapturesAcrossInputsDtypesAndRows) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";

  const std::vector<ConcatPluginCase> cases = {
      // 2 inputs, BF16, decode (rows = 1) and prefill (rows = 128).
      {nvinfer1::DataType::kBF16, 1, {64, 96}, {}},
      {nvinfer1::DataType::kBF16, 128, {256, 128}, {}},
      // 3 inputs, BF16, prefill (rows = 128) matching zba concat.
      {nvinfer1::DataType::kBF16, 128, {128, 64, 32}, {}},
      // 4 inputs, BF16, prefill (rows = 128) matching 4-part projection concat.
      {nvinfer1::DataType::kBF16, 128, {64, 32, 8, 16}, {}},
      // 2, 3 & 4 inputs, FP32, rows in {1, 128}.
      {nvinfer1::DataType::kFLOAT, 1, {3, 5, 1}, {}},
      {nvinfer1::DataType::kFLOAT, 1, {4, 8, 12, 16}, {}},
      {nvinfer1::DataType::kFLOAT, 128, {64, 48}, {}},
      // Duplicate input buffers [A, A] and [A, B, B] (allowed read-only alias).
      {nvinfer1::DataType::kBF16, 128, {64, 64}, {0, 0}},
      {nvinfer1::DataType::kFLOAT, 128, {48, 32, 32}, {0, 1, 1}},
  };

  for (size_t idx = 0; idx < cases.size(); ++idx) {
    SCOPED_TRACE(::testing::Message()
                 << "case=" << idx << " rows=" << cases[idx].outer_rows
                 << " inputs=" << cases[idx].widths.size());
    BuildSerializeAndRunCase(cases[idx]);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
  }
}

}  // namespace
}  // namespace litert::nvidia
