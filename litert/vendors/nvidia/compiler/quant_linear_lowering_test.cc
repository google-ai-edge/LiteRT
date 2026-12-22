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

// The lowering of a statically quantized model's products (FindQuantRegions in
// tensorrt_graph_builder.cc): graphs with the op sequences of one of its
// blocks, at small dims, are compiled and run against the host references of
// the kernels composed the same way.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/quant_gemm.h"
#include "litert/vendors/nvidia/trtllm/quant_linear.h"
#include "litert/vendors/nvidia/trtllm/quant_linear_reference.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace {

class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name_)) {
      had_previous_ = true;
      previous_ = prev;
    }
    if (value != nullptr) {
      setenv(name_, value, 1);
    } else {
      unsetenv(name_);
    }
  }
  ~ScopedTestEnv() {
    if (had_previous_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  const char* name_;
  bool had_previous_ = false;
  std::string previous_;
};

class DefaultTestEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "bf16"));
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS", "0"));
    envs_.push_back(std::make_unique<ScopedTestEnv>(
        "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0"));
  }

  void TearDown() override {
    while (!envs_.empty()) envs_.pop_back();
  }

 private:
  std::vector<std::unique_ptr<ScopedTestEnv>> envs_;
};

[[maybe_unused]] const ::testing::Environment* const kDefaultTestEnvironment =
    ::testing::AddGlobalTestEnvironment(new DefaultTestEnvironment());

namespace ref = litert::nvidia::quant_reference;

class Random {
 public:
  explicit Random(uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint32_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 7;
    state_ ^= state_ << 17;
    return static_cast<uint32_t>(state_ >> 32);
  }
  float Float(float low, float high) {
    return low + (high - low) * (Next() >> 8) / 16777216.0f;
  }
  std::vector<float> Floats(size_t count, float low, float high) {
    std::vector<float> values(count);
    for (auto& value : values) value = Float(low, high);
    return values;
  }
  std::vector<uint8_t> Bytes(size_t count) {
    std::vector<uint8_t> bytes(count);
    for (auto& byte : bytes) byte = static_cast<uint8_t>(Next());
    return bytes;
  }

 private:
  uint64_t state_;
};

// A LiteRT subgraph under construction: tensors, constants and the ops of such
// a model's blocks.
class Graph {
 public:
  Graph() : graph_(model_.EmplaceSubgraph()) {}

  LiteRtSubgraphT& subgraph() { return graph_; }

  LiteRtTensorT& Tensor(LiteRtElementType type,
                        const std::vector<int32_t>& dims) {
    auto& tensor = graph_.EmplaceTensor();
    tensor.SetName("t" + std::to_string(next_name_++));
    tensor.SetType(MakeRankedTensorType(type, dims));
    return tensor;
  }

  LiteRtTensorT& Input(LiteRtElementType type, const std::vector<int32_t>& dims,
                       const char* name) {
    auto& tensor = Tensor(type, dims);
    tensor.SetName(name);
    graph_.Inputs().push_back(&tensor);
    return tensor;
  }

  void Output(LiteRtTensorT& tensor, const char* name) {
    tensor.SetName(name);
    graph_.Outputs().push_back(&tensor);
  }

  // An INT8 tensor with a scale and zero point 0.
  LiteRtTensorT& Int8(const std::vector<int32_t>& dims, float scale) {
    auto& tensor = Tensor(kLiteRtElementTypeInt8, dims);
    tensor.SetQarams(MakePerTensorQuantization(scale, 0));
    return tensor;
  }

  template <typename T>
  LiteRtTensorT& Constant(LiteRtElementType type,
                          const std::vector<int32_t>& dims,
                          const std::vector<T>& values) {
    auto& storage = storage_.emplace_back(values.size() * sizeof(T));
    std::memcpy(storage.data(), values.data(), storage.size());
    auto& tensor = Tensor(type, dims);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(storage.data(), storage.size()));
    return tensor;
  }

  LiteRtTensorT& Ints(const std::vector<int32_t>& values) {
    return Constant(kLiteRtElementTypeInt32,
                    {static_cast<int32_t>(values.size())}, values);
  }

  // A FLOAT16 scalar, as the model's residual and query multipliers are.
  LiteRtTensorT& Scalar16(float value) {
    return Constant(kLiteRtElementTypeFloat16, {},
                    std::vector<uint16_t>{ref::HalfBits(value)});
  }

  LiteRtTensorT& Scalar32(float value) {
    return Constant(kLiteRtElementTypeFloat32, {}, std::vector<float>{value});
  }

  // INT4 weights [rows, columns] with a scale per row.
  LiteRtTensorT& Int4Weights(int32_t rows, int32_t columns,
                             const std::vector<uint8_t>& packed,
                             const std::vector<float>& scales) {
    auto& weights = Constant(kLiteRtElementTypeInt4, {rows, columns}, packed);
    const std::vector<int64_t> zero_points(rows, 0);
    weights.SetQarams(MakePerChannelQuantization(scales, zero_points,
                                                 /*quantized_dim=*/0, weights));
    return weights;
  }

  // Centered INT2 weights of `dims` with a scale per output: the scale tensor
  // has 1 at `input_axis`; the zero-point tensor has either those same
  // per-output dims or `[1] * rank` when `unit_zero_point` is true.
  LiteRtTensorT& CenteredInt2Weights(const std::vector<int32_t>& dims,
                                     size_t input_axis,
                                     const std::vector<uint8_t>& packed,
                                     const std::vector<float>& scales,
                                     bool unit_zero_point = false,
                                     float zero_point_value = -0.5f) {
    auto& weights = Constant(kLiteRtElementTypeInt2, dims, packed);
    std::vector<int32_t> scale_dims = dims;
    scale_dims[input_axis] = 1;
    auto& scale_tensor =
        Constant(kLiteRtElementTypeFloat32, scale_dims, scales);
    const std::vector<int32_t> zp_dims =
        unit_zero_point ? std::vector<int32_t>(dims.size(), 1) : scale_dims;
    const std::vector<float> zp_values(unit_zero_point ? 1u : scales.size(),
                                       zero_point_value);
    auto& zero_points = Constant(kLiteRtElementTypeFloat32, zp_dims, zp_values);
    weights.SetQarams(MakeBlockWiseQuantization(&scale_tensor, &zero_points,
                                                /*block_size=*/0));
    return weights;
  }

  LiteRtOpT& Op(LiteRtOpCode code, const std::vector<LiteRtTensorT*>& inputs,
                LiteRtTensorT& output) {
    auto& op = graph_.EmplaceOp();
    op.SetOpCode(code);
    for (auto* input : inputs) litert::internal::AttachInput(input, op);
    litert::internal::AttachOutput(&output, op);
    return op;
  }

  LiteRtTensorT& Cast(LiteRtTensorT& input, LiteRtElementType type) {
    auto& output = Tensor(type, Dims(input));
    Op(kLiteRtOpCodeTflCast, {&input}, output);
    return output;
  }

  LiteRtTensorT& Reshape(LiteRtTensorT& input,
                         const std::vector<int32_t>& dims) {
    auto& output = Like(input, dims);
    auto& op = Op(kLiteRtOpCodeTflReshape, {&input, &Ints(dims)}, output);
    tflite::ReshapeOptionsT reshape;
    reshape.new_shape = dims;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(reshape));
    litert::internal::SetTflOptions(op, std::move(options));
    return output;
  }

  LiteRtTensorT& Transpose(LiteRtTensorT& input,
                           const std::vector<int32_t>& perm) {
    const auto dims = Dims(input);
    std::vector<int32_t> out_dims(dims.size());
    for (size_t i = 0; i < perm.size(); ++i) out_dims[i] = dims[perm[i]];
    auto& output = Like(input, out_dims);
    Op(kLiteRtOpCodeTflTranspose, {&input, &Ints(perm)}, output);
    return output;
  }

  LiteRtTensorT& Slice(LiteRtTensorT& input, const std::vector<int32_t>& begin,
                       const std::vector<int32_t>& size) {
    auto& output = Like(input, size);
    Op(kLiteRtOpCodeTflSlice, {&input, &Ints(begin), &Ints(size)}, output);
    return output;
  }

  LiteRtTensorT& Concat(LiteRtTensorT& a, LiteRtTensorT& b, int32_t axis) {
    auto dims = Dims(a);
    dims[axis] += Dims(b)[axis];
    auto& output = Like(a, dims);
    auto& op = Op(kLiteRtOpCodeTflConcatenation, {&a, &b}, output);
    tflite::ConcatenationOptionsT concatenation;
    concatenation.axis = axis;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(concatenation));
    litert::internal::SetTflOptions(op, std::move(options));
    return output;
  }

  LiteRtTensorT& Quantize(LiteRtTensorT& input, float scale) {
    auto& output = Int8(Dims(input), scale);
    Op(kLiteRtOpCodeTflQuantize, {&input}, output);
    return output;
  }

  LiteRtTensorT& Dequantize(
      LiteRtTensorT& input,
      LiteRtElementType type = kLiteRtElementTypeFloat16) {
    auto& output = Tensor(type, Dims(input));
    Op(kLiteRtOpCodeTflDequantize, {&input}, output);
    return output;
  }

  LiteRtTensorT& Binary(LiteRtOpCode code, LiteRtTensorT& a, LiteRtTensorT& b) {
    auto& output = Tensor(ElementType(a), Dims(a));
    auto& op = Op(code, {&a, &b}, output);
    tflite::BuiltinOptionsUnion options;
    if (code == kLiteRtOpCodeTflMul) {
      options.Set(tflite::MulOptionsT());
    } else {
      options.Set(tflite::AddOptionsT());
    }
    litert::internal::SetTflOptions(op, std::move(options));
    return output;
  }

  LiteRtTensorT& Unary(LiteRtOpCode code, LiteRtTensorT& input) {
    auto& output = Tensor(ElementType(input), Dims(input));
    Op(code, {&input}, output);
    return output;
  }

  // CAST -> odml.rms_norm -> CAST around a FLOAT16 tensor.
  LiteRtTensorT& Norm(LiteRtTensorT& input, const std::vector<float>& weights) {
    auto& wide = Cast(input, kLiteRtElementTypeFloat32);
    auto& gain = Constant(kLiteRtElementTypeFloat32,
                          {static_cast<int32_t>(weights.size())}, weights);
    auto& normed = Tensor(kLiteRtElementTypeFloat32, Dims(input));
    auto& op = Op(kLiteRtOpCodeShloComposite, {&wide, &gain}, normed);
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.Float("epsilon", 1e-6f);
    attributes.EndMap(map);
    attributes.Finish();
    SetComposite(op, "odml.rms_norm", attributes.GetBuffer());
    return Cast(normed, kLiteRtElementTypeFloat16);
  }

  LiteRtTensorT& Rope(LiteRtTensorT& input, LiteRtTensorT& positions,
                      float max_timescale, float proportion) {
    auto& output = Tensor(kLiteRtElementTypeFloat16, Dims(input));
    auto& op = Op(kLiteRtOpCodeShloComposite, {&input, &positions}, output);
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.Float("max_timescale", max_timescale);
    attributes.Float("min_timescale", 1.0f);
    attributes.Float("proportion", proportion);
    attributes.EndMap(map);
    attributes.Finish();
    SetComposite(op, "odml.rope", attributes.GetBuffer());
    return output;
  }

  // FULLY_CONNECTED that keeps the leading dims.
  LiteRtTensorT& FullyConnected(LiteRtTensorT& input, LiteRtTensorT& weights,
                                LiteRtTensorT& output) {
    auto& op = Op(kLiteRtOpCodeTflFullyConnected, {&input, &weights}, output);
    tflite::FullyConnectedOptionsT fc;
    fc.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc));
    litert::internal::SetTflOptions(op, std::move(options));
    return output;
  }

  LiteRtTensorT& BatchMatmul(LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                             LiteRtTensorT& output) {
    auto& op = Op(kLiteRtOpCodeTflBatchMatmul, {&lhs, &rhs}, output);
    tflite::BatchMatMulOptionsT matmul;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(matmul));
    litert::internal::SetTflOptions(op, std::move(options));
    return output;
  }

  // odml.factorized_mlp(x, six weights) -> y FLOAT16 with the six INT8 scales
  // as attributes, as the carve tool writes it. With `exported`, the same op
  // as a model exported with the composite has it: odml.blocked_ffw (or
  // odml.block_ffw), with the scale at each stage's input and output.
  LiteRtTensorT& FactorizedMlpComposite(
      LiteRtTensorT& x, const std::vector<LiteRtTensorT*>& weights,
      const float* scales, bool exported = false,
      const char* exported_name = "odml.blocked_ffw",
      const char* extra_attr_key = nullptr,
      const char* extra_attr_value = nullptr) {
    auto& output = Tensor(kLiteRtElementTypeFloat16, Dims(x));
    std::vector<LiteRtTensorT*> inputs = {&x};
    inputs.insert(inputs.end(), weights.begin(), weights.end());
    auto& op = Op(kLiteRtOpCodeShloComposite, inputs, output);
    flexbuffers::Builder attributes;
    const auto map = attributes.StartMap();
    attributes.String("activation", "silu");
    if (exported) {
      const std::pair<const char*, int> names[8] = {
          {"u1_in_scale", 0},  {"u1_out_scale", 1}, {"u2_in_scale", 1},
          {"u2_out_scale", 2}, {"d1_in_scale", 3},  {"d1_out_scale", 4},
          {"d2_in_scale", 4},  {"d2_out_scale", 5}};
      for (const auto& [name, i] : names) attributes.Float(name, scales[i]);
    } else {
      attributes.Int("version", 1);
      const char* names[6] = {"scale_in",  "scale_up1",   "scale_up2",
                              "scale_act", "scale_down1", "scale_out"};
      for (int i = 0; i < 6; ++i) attributes.Float(names[i], scales[i]);
    }
    if (extra_attr_key != nullptr) {
      attributes.String(extra_attr_key,
                        extra_attr_value != nullptr ? extra_attr_value : "");
    }
    attributes.EndMap(map);
    attributes.Finish();
    SetComposite(op, exported ? exported_name : "odml.factorized_mlp",
                 attributes.GetBuffer());
    return output;
  }

  static std::vector<int32_t> Dims(const LiteRtTensorT& tensor) {
    const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
    return std::vector<int32_t>(layout.dimensions,
                                layout.dimensions + layout.rank);
  }

  static LiteRtElementType ElementType(const LiteRtTensorT& tensor) {
    return tensor.Type().second.ranked_tensor_type.element_type;
  }

 private:
  // A tensor of `dims` with the element type and quantization of `like`.
  LiteRtTensorT& Like(LiteRtTensorT& like, const std::vector<int32_t>& dims) {
    auto& tensor = Tensor(ElementType(like), dims);
    if (like.Qparams().first == kLiteRtQuantizationPerTensor) {
      tensor.SetQarams(
          MakePerTensorQuantization(like.Qparams().second.per_tensor.scale, 0));
    }
    return tensor;
  }

  static void SetComposite(LiteRtOpT& op, const char* name,
                           const std::vector<uint8_t>& attributes) {
    tflite::StableHLOCompositeOptionsT composite;
    composite.name = name;
    composite.composite_attributes = attributes;
    tflite::BuiltinOptions2Union options;
    options.Set(std::move(composite));
    litert::internal::SetTflOptions2(op, std::move(options));
  }

  LiteRtModelT model_;
  LiteRtSubgraphT& graph_;
  std::deque<std::vector<uint8_t>> storage_;
  int next_name_ = 0;
};

// The outputs of a compiled graph by name, as raw bytes, and its layers.
struct RunResult {
  std::map<std::string, std::vector<uint8_t>> outputs;
  std::string layers;
};

// Compiles `graph` and runs it once on `inputs` (raw bytes by tensor name).
void RunGraph(Graph& graph,
              const std::map<std::string, std::vector<uint8_t>>& inputs,
              RunResult* result) {
  const auto* context = LrtGetCompilerContext();
  for (auto* op : graph.subgraph().Ops()) {
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(context, op)))
        << "op code " << op->OpCode();
  }
  auto built = litert::nvidia::BuildTensorRtEngine(
      litert::compiler::Subgraph(context, &graph.subgraph()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  result->layers = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  std::unique_ptr<nvinfer1::IExecutionContext> execution(
      engine->createExecutionContext());
  ASSERT_NE(execution, nullptr);
  std::vector<void*> buffers;
  const auto bytes_of = [&](const std::string& name) {
    const auto dims = engine->getTensorShape(name.c_str());
    size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) count *= dims.d[i];
    switch (engine->getTensorDataType(name.c_str())) {
      case nvinfer1::DataType::kFLOAT:
      case nvinfer1::DataType::kINT32:
        return count * 4;
      case nvinfer1::DataType::kHALF:
      case nvinfer1::DataType::kBF16:
        return count * 2;
      default:
        return count;
    }
  };
  const auto& graph_inputs = graph.subgraph().Inputs();
  ASSERT_EQ(built->input_names.size(), graph_inputs.size());
  for (size_t i = 0; i < graph_inputs.size(); ++i) {
    const std::string& name = built->input_names[i];
    const auto found = inputs.find(std::string(graph_inputs[i]->Name()));
    ASSERT_NE(found, inputs.end()) << graph_inputs[i]->Name();
    ASSERT_EQ(found->second.size(), bytes_of(name)) << name;
    void* device = nullptr;
    ASSERT_EQ(cudaMalloc(&device, found->second.size()), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device, found->second.data(), found->second.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(execution->setTensorAddress(name.c_str(), device));
    buffers.push_back(device);
  }
  const auto& graph_outputs = graph.subgraph().Outputs();
  ASSERT_EQ(built->output_names.size(), graph_outputs.size());
  std::vector<std::pair<std::string, void*>> device_outputs;
  for (size_t i = 0; i < graph_outputs.size(); ++i) {
    const std::string& name = built->output_names[i];
    void* device = nullptr;
    ASSERT_EQ(cudaMalloc(&device, bytes_of(name)), cudaSuccess);
    ASSERT_TRUE(execution->setTensorAddress(name.c_str(), device));
    buffers.push_back(device);
    device_outputs.emplace_back(std::string(graph_outputs[i]->Name()), device);
    result->outputs[device_outputs.back().first].resize(bytes_of(name));
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(execution->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  for (const auto& [name, device] : device_outputs) {
    auto& bytes = result->outputs[name];
    ASSERT_EQ(
        cudaMemcpy(bytes.data(), device, bytes.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  for (void* buffer : buffers) EXPECT_EQ(cudaFree(buffer), cudaSuccess);
}

template <typename T>
std::vector<uint8_t> RawBytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<uint8_t> HalfBytes(const std::vector<float>& values) {
  std::vector<uint16_t> halves(values.size());
  for (size_t i = 0; i < values.size(); ++i)
    halves[i] = ref::HalfBits(values[i]);
  return RawBytes(halves);
}

// FLOAT16 output bytes as floats.
std::vector<float> HalfFloats(const std::vector<uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / 2);
  for (size_t i = 0; i < values.size(); ++i) {
    uint16_t half = 0;
    std::memcpy(&half, bytes.data() + 2 * i, sizeof(half));
    values[i] = ref::HalfValue(half);
  }
  return values;
}

std::vector<float> RoundedToFp16(std::vector<float> values) {
  for (auto& value : values) value = ref::RoundToFp16(value);
  return values;
}

size_t CountOf(const std::string& text, const std::string& word) {
  size_t count = 0;
  for (size_t at = text.find(word); at != std::string::npos;
       at = text.find(word, at + word.size())) {
    ++count;
  }
  return count;
}

// Every element equal: the FLOAT16 values the reference computes.
void ExpectSame(const std::vector<float>& actual,
                const std::vector<float>& expected, const char* what) {
  ASSERT_EQ(actual.size(), expected.size()) << what;
  size_t different = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != expected[i] && ++different <= 5) {
      ADD_FAILURE() << what << " " << i << ": " << actual[i] << " expected "
                    << expected[i];
    }
  }
  EXPECT_EQ(different, 0u) << what << " of " << actual.size();
}

// Rotated values: equal but where the device's sine or cosine rounds to the
// other FLOAT16 neighbour.
void ExpectRotated(const std::vector<float>& actual,
                   const std::vector<float>& expected, const char* what) {
  ASSERT_EQ(actual.size(), expected.size()) << what;
  size_t different = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] == expected[i]) continue;
    ++different;
    ASSERT_NEAR(actual[i], expected[i],
                4e-3f * std::max(1.0f, std::fabs(expected[i])))
        << what << " " << i;
  }
  EXPECT_LE(different, actual.size() / 50 + 1) << what;
}

// [1, tokens, heads, depth] values as [1, heads, tokens, depth].
std::vector<float> HeadMajor(const std::vector<float>& values, int tokens,
                             int heads, int depth) {
  std::vector<float> result(values.size());
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      std::copy_n(
          values.begin() + (static_cast<size_t>(t) * heads + h) * depth, depth,
          result.begin() + (static_cast<size_t>(h) * tokens + t) * depth);
    }
  }
  return result;
}

LiteRtNvidiaQuantLinearParams Int4Params(int rows, int columns) {
  LiteRtNvidiaQuantLinearParams params = {};
  params.layout = kLiteRtNvidiaQuantLayoutRows;
  params.bit_width = 4;
  params.rows = rows;
  params.columns = columns;
  params.segments = 1;
  params.swap0 = 1;
  params.swap1 = 1;
  params.activation = kLiteRtNvidiaQuantInt8;
  params.requant = kLiteRtNvidiaQuantRequantFp32;
  return params;
}

// XNNPACK's per-row requantization scale.
std::vector<float> Int4Multipliers(float input_scale,
                                   const std::vector<float>& weight_scales,
                                   float output_scale) {
  std::vector<float> multipliers;
  for (const float scale : weight_scales) {
    const float product = input_scale * scale;
    multipliers.push_back(product / output_scale);
  }
  return multipliers;
}

constexpr int kWidth = 64;  // the residual stream
constexpr int kHeads = 4;   // query heads
constexpr int kKvHeads = 2;
constexpr int kDepth = 16;  // head size

// The front of a block that writes a cache (prefill and decode blocks 0 to
// 19): the stream's norm and QUANTIZE, the q, k and v projections, their
// head norms, the rotation of q and k and the query's scalar. The glue runs
// in the projections' launch; then one qkv rope launch.
void RunQkvFront(int tokens, bool rotate_through_reshape, float proportion) {
  SCOPED_TRACE(testing::Message() << tokens << " tokens");
  Random random(11 + tokens);
  const float in_scale = 0.06697f;
  const float q_scale = 0.1162f;
  const float kv_scale = 0.1423f;
  const float q_multiplier = 0.125f;
  const float max_timescale = proportion < 1.0f ? 1000000.0f : 10000.0f;
  const int q_rows = kHeads * kDepth;
  const int kv_rows = kKvHeads * kDepth;
  const auto stream_norm = random.Floats(kWidth, 0.5f, 2.0f);
  const auto q_norm = random.Floats(kDepth, 0.5f, 2.0f);
  const auto k_norm = random.Floats(kDepth, 0.5f, 2.0f);
  const auto v_norm = random.Floats(kDepth, 0.5f, 2.0f);
  const auto q_weights = random.Bytes(q_rows * kWidth / 2);
  const auto k_weights = random.Bytes(kv_rows * kWidth / 2);
  const auto v_weights = random.Bytes(kv_rows * kWidth / 2);
  const auto q_scales = random.Floats(q_rows, 0.004f, 0.008f);
  const auto k_scales = random.Floats(kv_rows, 0.004f, 0.008f);
  const auto v_scales = random.Floats(kv_rows, 0.004f, 0.008f);

  Graph g;
  auto& embeddings =
      g.Input(kLiteRtElementTypeFloat32, {1, tokens, kWidth}, "embeddings");
  auto& input_pos = g.Input(kLiteRtElementTypeInt32, {tokens}, "input_pos");
  auto& x = g.Cast(embeddings, kLiteRtElementTypeFloat16);
  auto& positions = g.Reshape(input_pos, {1, tokens});
  auto& xq = g.Quantize(g.Norm(x, stream_norm), in_scale);
  const auto head = [&](const std::vector<uint8_t>& packed,
                        const std::vector<float>& scales, int heads,
                        float scale,
                        const std::vector<float>& norm) -> LiteRtTensorT& {
    auto& weights = g.Int4Weights(heads * kDepth, kWidth, packed, scales);
    auto& projected = g.FullyConnected(
        xq, weights, g.Int8({1, tokens, heads * kDepth}, scale));
    return g.Norm(
        g.Dequantize(g.Reshape(projected, {1, tokens, heads, kDepth})), norm);
  };
  const auto rotate = [&](LiteRtTensorT& normed, int heads) -> LiteRtTensorT& {
    auto& turned = rotate_through_reshape
                       ? g.Reshape(normed, {1, heads, tokens, kDepth})
                       : g.Transpose(normed, {0, 2, 1, 3});
    return g.Rope(turned, positions, max_timescale, proportion);
  };
  auto& q = g.Binary(
      kLiteRtOpCodeTflMul,
      rotate(head(q_weights, q_scales, kHeads, q_scale, q_norm), kHeads),
      g.Scalar16(q_multiplier));
  auto& k =
      rotate(head(k_weights, k_scales, kKvHeads, kv_scale, k_norm), kKvHeads);
  auto& v = head(v_weights, v_scales, kKvHeads, kv_scale, v_norm);
  g.Output(q, "q");
  g.Output(k, "k");
  g.Output(v, "v");

  const auto values =
      random.Floats(static_cast<size_t>(tokens) * kWidth, -3.0f, 3.0f);
  std::vector<int32_t> position_values(tokens);
  for (int t = 0; t < tokens; ++t) position_values[t] = 4090 + 7 * t;
  RunResult result;
  RunGraph(g,
           {{"embeddings", RawBytes(values)},
            {"input_pos", RawBytes(position_values)}},
           &result);
  if (testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_glue"), 0u) << result.layers;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_projections"), 1u);
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_qkv_rope"), 1u);

  LiteRtNvidiaQuantGlueParams glue = {};
  glue.width = kWidth;
  glue.x_type = kLiteRtNvidiaQuantFp16;
  glue.norm = 1;
  glue.norm_eps = 1e-6f;
  glue.quantize = kLiteRtNvidiaQuantGlueStatic;
  glue.quantize_scale = ref::RoundToFp16(1.0f / in_scale);
  const auto quantized =
      ref::Glue(glue, tokens, RoundedToFp16(values), {}, {}, stream_norm);
  std::vector<uint8_t> weights = q_weights;
  weights.insert(weights.end(), k_weights.begin(), k_weights.end());
  weights.insert(weights.end(), v_weights.begin(), v_weights.end());
  auto multipliers = Int4Multipliers(in_scale, q_scales, q_scale);
  for (const auto* scales : {&k_scales, &v_scales}) {
    const auto more = Int4Multipliers(in_scale, *scales, kv_scale);
    multipliers.insert(multipliers.end(), more.begin(), more.end());
  }
  const auto projected =
      ref::Linear(Int4Params(q_rows + 2 * kv_rows, kWidth), tokens,
                  std::vector<float>(quantized.q.begin(), quantized.q.end()),
                  weights, multipliers, {}, {});
  LiteRtNvidiaQuantQkvRopeParams rope = {};
  rope.tokens = tokens;
  rope.q_heads = kHeads;
  rope.k_heads = kKvHeads;
  rope.v_heads = kKvHeads;
  rope.depth = kDepth;
  rope.q_scale = ref::RoundToFp16(q_scale);
  rope.k_scale = ref::RoundToFp16(kv_scale);
  rope.v_scale = ref::RoundToFp16(kv_scale);
  rope.epsilon = 1e-6f;
  rope.q_multiplier = q_multiplier;
  auto inverse = ref::InverseTimescales(kDepth, 1.0f, max_timescale);
  const int rotated = static_cast<int>(std::lround(proportion * kDepth / 2));
  std::fill(inverse.begin() + rotated, inverse.end(), 0.0f);
  const auto expected = ref::QkvRope(
      rope, std::vector<int8_t>(projected.begin(), projected.end()),
      position_values, q_norm, k_norm, v_norm, inverse);
  ExpectRotated(HalfFloats(result.outputs["q"]), expected.q, "q");
  ExpectRotated(HalfFloats(result.outputs["k"]), expected.k, "k");
  ExpectSame(HalfFloats(result.outputs["v"]), expected.v, "v");
}

TEST(QuantLinearLoweringTest, QkvFrontOfADecodeBlock) {
  RunQkvFront(/*tokens=*/1, /*rotate_through_reshape=*/true,
              /*proportion=*/1.0f);
}

TEST(QuantLinearLoweringTest, QkvFrontOfAPrefillBlock) {
  RunQkvFront(/*tokens=*/5, /*rotate_through_reshape=*/false,
              /*proportion=*/1.0f);
  // A global layer rotates a quarter of the head.
  RunQkvFront(/*tokens=*/3, /*rotate_through_reshape=*/false,
              /*proportion=*/0.25f);
}

// The factorized MLP's weights and scales at small dims: the stream's halves
// [C] -> [R1] each, regrouped into B blocks of 2 R1 / B -> [N] per block ->
// SiLU -> [2 D] per block -> its halves [B D] -> [R4] each.
struct FactorizedMlp {
  static constexpr int kC = kWidth / 2;
  static constexpr int kR1 = 64;
  static constexpr int kB = 4;
  static constexpr int kK2 = 2 * kR1 / kB;
  static constexpr int kN = 48;
  static constexpr int kD = 16;
  static constexpr int kR4 = kWidth / 2;

  explicit FactorizedMlp(Random& random)
      : up1{random.Bytes(kR1 * kC / 4), random.Bytes(kR1 * kC / 4)},
        up2(random.Bytes(kB * kK2 * kN / 4)),
        down1(random.Bytes(kB * kN * 2 * kD / 4)),
        down2{random.Bytes(kR4 * kB * kD / 4), random.Bytes(kR4 * kB * kD / 4)},
        up1_scales{random.Floats(kR1, 0.02f, 0.04f),
                   random.Floats(kR1, 0.02f, 0.04f)},
        up2_scales(random.Floats(kB * kN, 0.05f, 0.08f)),
        down1_scales(random.Floats(kB * 2 * kD, 0.02f, 0.04f)),
        down2_scales{random.Floats(kR4, 0.01f, 0.03f),
                     random.Floats(kR4, 0.01f, 0.03f)} {}

  // The ops of the model's graph from the stream's INT8 tensor `xq`
  // [m, 2 C] to the INT8 result [m, 2 R4].
  LiteRtTensorT& Build(Graph& g, LiteRtTensorT& xq, int m, bool rank4,
                       bool unit_zero_point = false) const {
    LiteRtTensorT* halves[2];
    for (int half = 0; half < 2; ++half) {
      auto& weights = g.CenteredInt2Weights({kR1, kC}, 1, up1[half],
                                            up1_scales[half], unit_zero_point);
      auto& product = g.FullyConnected(g.Slice(xq, {0, half * kC}, {m, kC}),
                                       weights, g.Int8({m, kR1}, scales[1]));
      halves[half] = &g.Reshape(product, {m, kB, 1, kR1 / kB});
    }
    auto& blocks =
        g.Reshape(g.Concat(*halves[0], *halves[1], 2), {m, kB, 1, kK2});
    // The decode graph's weights have a leading 1, the prefill's do not.
    const auto block_dims = [&](int inputs, int outputs) {
      return rank4 ? std::vector<int32_t>{1, kB, inputs, outputs}
                   : std::vector<int32_t>{kB, inputs, outputs};
    };
    auto& up2_weights = g.CenteredInt2Weights(
        block_dims(kK2, kN), rank4 ? 2 : 1, up2, up2_scales, unit_zero_point);
    auto& wide =
        g.BatchMatmul(blocks, up2_weights, g.Int8({m, kB, 1, kN}, scales[2]));
    auto& real = g.Dequantize(g.Reshape(wide, {m, kB * kN}));
    auto& silu = g.Binary(kLiteRtOpCodeTflMul, real,
                          g.Unary(kLiteRtOpCodeTflLogistic, real));
    auto& activated = g.Reshape(g.Quantize(silu, scales[3]), {m, kB, 1, kN});
    auto& down1_weights =
        g.CenteredInt2Weights(block_dims(kN, 2 * kD), rank4 ? 2 : 1, down1,
                              down1_scales, unit_zero_point);
    auto& narrow =
        g.Reshape(g.BatchMatmul(activated, down1_weights,
                                g.Int8({m, kB, 1, 2 * kD}, scales[4])),
                  {m, kB, 2, kD});
    LiteRtTensorT* results[2];
    for (int half = 0; half < 2; ++half) {
      auto& weights = g.CenteredInt2Weights(
          {kR4, kB * kD}, 1, down2[half], down2_scales[half], unit_zero_point);
      auto& rows = g.Reshape(g.Slice(narrow, {0, 0, half, 0}, {m, kB, 1, kD}),
                             {m, kB * kD});
      results[half] =
          &g.FullyConnected(rows, weights, g.Int8({m, kR4}, scales[5]));
    }
    return g.Concat(*results[0], *results[1], 1);
  }

  // The 26-op exported decomposition form of an odml.blocked_ffw composite:
  // unlike `Build`, DEQUANTIZE reads `up2` directly as a 4-D tensor and
  // `down1` reads the 4-D QUANTIZE directly (no reshapes around the SiLU),
  // with rank-3 block weights and `[1] * rank` `-0.5f` zero points.
  LiteRtTensorT& BuildExportedDecomposition(Graph& g, LiteRtTensorT& x, int m,
                                            bool unit_zero_point = true) const {
    auto& x_q = g.Quantize(x, scales[0]);
    auto& x_2d = g.Reshape(x_q, {m, 2 * kC});
    LiteRtTensorT* halves[2];
    for (int half = 0; half < 2; ++half) {
      auto& weights = g.CenteredInt2Weights({kR1, kC}, 1, up1[half],
                                            up1_scales[half], unit_zero_point);
      auto& product = g.FullyConnected(g.Slice(x_2d, {0, half * kC}, {m, kC}),
                                       weights, g.Int8({m, kR1}, scales[1]));
      halves[half] = &g.Reshape(product, {m, kB, 1, kR1 / kB});
    }
    auto& u2_in =
        g.Reshape(g.Concat(*halves[0], *halves[1], 2), {m, kB, 1, kK2});
    auto& up2_weights = g.CenteredInt2Weights({kB, kK2, kN}, 1, up2, up2_scales,
                                              unit_zero_point);
    auto& mid_q =
        g.BatchMatmul(u2_in, up2_weights, g.Int8({m, kB, 1, kN}, scales[2]));
    auto& mid_f = g.Dequantize(mid_q);
    auto& mid_act = g.Binary(kLiteRtOpCodeTflMul, mid_f,
                             g.Unary(kLiteRtOpCodeTflLogistic, mid_f));
    auto& d1_in = g.Quantize(mid_act, scales[3]);
    auto& down1_weights = g.CenteredInt2Weights({kB, kN, 2 * kD}, 1, down1,
                                                down1_scales, unit_zero_point);
    auto& d1_out = g.BatchMatmul(d1_in, down1_weights,
                                 g.Int8({m, kB, 1, 2 * kD}, scales[4]));
    auto& d1_4d = g.Reshape(d1_out, {m, kB, 2, kD});
    LiteRtTensorT* results[2];
    for (int half = 0; half < 2; ++half) {
      auto& weights = g.CenteredInt2Weights(
          {kR4, kB * kD}, 1, down2[half], down2_scales[half], unit_zero_point);
      auto& rows = g.Reshape(g.Slice(d1_4d, {0, 0, half, 0}, {m, kB, 1, kD}),
                             {m, kB * kD});
      results[half] =
          &g.FullyConnected(rows, weights, g.Int8({m, kR4}, scales[5]));
    }
    auto& y_q =
        g.Reshape(g.Concat(*results[0], *results[1], 1), {1, m, 2 * kR4});
    return g.Dequantize(y_q);
  }

  // The same MLP as the composite the carve tool makes of those ops, from
  // the FLOAT16 tensor `x` [1, m, 2 C] in front of its QUANTIZE.
  LiteRtTensorT& BuildComposite(Graph& g, LiteRtTensorT& x, bool rank4,
                                bool exported = false,
                                const char* exported_name = "odml.blocked_ffw",
                                const char* extra_attr_key = nullptr,
                                const char* extra_attr_value = nullptr,
                                bool unit_zero_point = false,
                                float zero_point_value = -0.5f) const {
    const auto block_dims = [&](int inputs, int outputs) {
      return rank4 ? std::vector<int32_t>{1, kB, inputs, outputs}
                   : std::vector<int32_t>{kB, inputs, outputs};
    };
    const size_t block_axis = rank4 ? 2 : 1;
    return g.FactorizedMlpComposite(
        x,
        {&g.CenteredInt2Weights({kR1, kC}, 1, up1[0], up1_scales[0],
                                unit_zero_point, zero_point_value),
         &g.CenteredInt2Weights({kR1, kC}, 1, up1[1], up1_scales[1],
                                unit_zero_point, zero_point_value),
         &g.CenteredInt2Weights(block_dims(kK2, kN), block_axis, up2,
                                up2_scales, unit_zero_point, zero_point_value),
         &g.CenteredInt2Weights(block_dims(kN, 2 * kD), block_axis, down1,
                                down1_scales, unit_zero_point,
                                zero_point_value),
         &g.CenteredInt2Weights({kR4, kB * kD}, 1, down2[0], down2_scales[0],
                                unit_zero_point, zero_point_value),
         &g.CenteredInt2Weights({kR4, kB * kD}, 1, down2[1], down2_scales[1],
                                unit_zero_point, zero_point_value)},
        scales, exported, exported_name, extra_attr_key, extra_attr_value);
  }

  // The reference: the four products on the INT8 rows `xq`.
  std::vector<float> Reference(const std::vector<float>& xq, int m) const {
    const auto join = [](const std::vector<uint8_t>& a,
                         const std::vector<uint8_t>& b) {
      std::vector<uint8_t> all(a);
      all.insert(all.end(), b.begin(), b.end());
      return all;
    };
    const auto join_scales = [](const std::vector<float>& a,
                                const std::vector<float>& b) {
      std::vector<float> all(a);
      all.insert(all.end(), b.begin(), b.end());
      return all;
    };
    const auto ratio = [&](int from, int to) {
      return static_cast<double>(scales[from]) /
             static_cast<double>(scales[to]);
    };
    LiteRtNvidiaQuantLinearParams params = {};
    params.layout = kLiteRtNvidiaQuantLayoutRows;
    params.bit_width = 2;
    params.rows = 2 * kR1;
    params.columns = kC;
    params.segments = 2;
    params.swap0 = 2;
    params.swap1 = kB;
    params.requant = kLiteRtNvidiaQuantRequantDouble;
    params.ratio = ratio(0, 1);
    auto stage = ref::Linear(params, m, xq, join(up1[0], up1[1]),
                             join_scales(up1_scales[0], up1_scales[1]), {}, {});
    // The SiLU between the INT8 tensors, per INT8 value.
    std::vector<int8_t> silu(256);
    for (int q = -128; q <= 127; ++q) {
      const float x = ref::RoundToFp16(q * ref::RoundToFp16(scales[2]));
      const float logistic = ref::RoundToFp16(
          static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x)))));
      silu[q + 128] = static_cast<int8_t>(ref::Quantize(
          ref::RoundToFp16(x * logistic), ref::RoundToFp16(1.0f / scales[3])));
    }
    params = {};
    params.layout = kLiteRtNvidiaQuantLayoutBlocks;
    params.bit_width = 2;
    params.rows = kB * kN;
    params.columns = kK2;
    params.segments = kB;
    params.swap0 = 1;
    params.swap1 = 1;
    params.requant = kLiteRtNvidiaQuantRequantDouble;
    params.lut = 1;
    params.ratio = ratio(1, 2);
    stage = ref::Linear(params, m, stage, up2, up2_scales, silu, {});
    params.rows = kB * 2 * kD;
    params.columns = kN;
    params.swap0 = kB;
    params.swap1 = 2;
    params.lut = 0;
    params.ratio = ratio(3, 4);
    stage = ref::Linear(params, m, stage, down1, down1_scales, {}, {});
    params = {};
    params.layout = kLiteRtNvidiaQuantLayoutRows;
    params.bit_width = 2;
    params.rows = 2 * kR4;
    params.columns = kB * kD;
    params.segments = 2;
    params.swap0 = 1;
    params.swap1 = 1;
    params.requant = kLiteRtNvidiaQuantRequantDouble;
    params.ratio = ratio(4, 5);
    return ref::Linear(params, m, stage, join(down2[0], down2[1]),
                       join_scales(down2_scales[0], down2_scales[1]), {}, {});
  }

  std::vector<uint8_t> up1[2];
  std::vector<uint8_t> up2;
  std::vector<uint8_t> down1;
  std::vector<uint8_t> down2[2];
  std::vector<float> up1_scales[2];
  std::vector<float> up2_scales;
  std::vector<float> down1_scales;
  std::vector<float> down2_scales[2];
  // Of the input, up-1, up-2, the SiLU, down-1 and down-2.
  float scales[6] = {0.02716f, 0.06822f, 0.114f, 0.05113f, 0.02303f, 0.02726f};
};

// The back of a block and the front of the next one that reads another block's
// cache (decode blocks 20 to 49): the attention output's QUANTIZE and output
// projection, the residual update, the norm and QUANTIZE in front of the
// factorized MLP, the MLP, the second residual update, the next block's norm,
// QUANTIZE and query projection with its head norm, rotation and scalar.
// Launches: the output projection (it quantizes its float input), a glue, the
// four of the factorized MLP (for a decode step's one row, one launch that runs
// the glue in front too), the query projection (it runs the glue in front of
// it), a qkv rope.
void RunBlockBack(int tokens, bool prefill, bool carved = false,
                  bool exported = false,
                  const char* exported_name = "odml.blocked_ffw",
                  RunResult* out_result = nullptr,
                  bool unit_zero_point = false) {
  SCOPED_TRACE(testing::Message()
               << tokens << " tokens, carved " << carved << ", exported "
               << exported << " (" << exported_name
               << "), unit_zp=" << unit_zero_point);
  Random random(23 + tokens);
  const float attention_scale = 0.04118f;
  const float projected_scale = 0.05521f;
  const float next_scale = 0.03644f;
  const float q_scale = 0.131f;
  const float q_multiplier = 0.125f;
  const float c_x[2] = {0.796f, 0.5376f};
  const float c_y[2] = {0.6055f, 0.8433f};
  const FactorizedMlp factorized_mlp(random);
  const auto out_weights = random.Bytes(kWidth * kWidth / 2);
  const auto out_scales = random.Floats(kWidth, 0.006f, 0.009f);
  const auto q_weights = random.Bytes(kWidth * kWidth / 2);
  const auto q_scales = random.Floats(kWidth, 0.006f, 0.009f);
  const auto norm_after_attention = random.Floats(kWidth, 0.5f, 2.0f);
  const auto norm_before_mlp = random.Floats(kWidth, 0.5f, 2.0f);
  const auto norm_after_mlp = random.Floats(kWidth, 0.5f, 2.0f);
  const auto norm_next = random.Floats(kWidth, 0.5f, 2.0f);
  const auto q_norm = random.Floats(kDepth, 0.5f, 2.0f);

  Graph g;
  auto& x = g.Input(kLiteRtElementTypeFloat16, {1, tokens, kWidth}, "x");
  auto& attention = g.Input(kLiteRtElementTypeFloat16,
                            {1, kHeads, tokens, kDepth}, "attention");
  auto& input_pos = g.Input(kLiteRtElementTypeInt32, {tokens}, "input_pos");
  auto& positions = g.Reshape(input_pos, {1, tokens});
  // The prefill quantizes the attention output head-major and transposes
  // the INT8 tensor; the decode reshapes its one token first.
  LiteRtTensorT* rows = nullptr;
  if (prefill) {
    rows = &g.Reshape(
        g.Transpose(g.Quantize(attention, attention_scale), {0, 2, 1, 3}),
        {1, tokens, kWidth});
  } else {
    rows =
        &g.Reshape(g.Quantize(g.Reshape(attention, {1, tokens, kHeads, kDepth}),
                              attention_scale),
                   {1, tokens, kWidth});
  }
  auto& projected = g.FullyConnected(
      *rows, g.Int4Weights(kWidth, kWidth, out_weights, out_scales),
      g.Int8({1, tokens, kWidth}, projected_scale));
  const auto residual = [&](LiteRtTensorT& stream, LiteRtTensorT& branch,
                            const std::vector<float>& norm,
                            int i) -> LiteRtTensorT& {
    return g.Binary(
        kLiteRtOpCodeTflAdd,
        g.Binary(kLiteRtOpCodeTflMul, stream, g.Scalar16(c_x[i])),
        g.Binary(kLiteRtOpCodeTflMul,
                 g.Norm(Graph::ElementType(branch) == kLiteRtElementTypeInt8
                            ? g.Dequantize(branch)
                            : branch,
                        norm),
                 g.Scalar16(c_y[i])));
  };
  auto& x1 = residual(x, projected, norm_after_attention, 0);
  // The carved model has the MLP as one composite between the FLOAT16
  // tensors around it, and so has a model exported with the composite (whose
  // block weights have no leading 1); a model exported without it has its ops.
  LiteRtTensorT* mlp_out = nullptr;
  if (carved || exported) {
    mlp_out = &factorized_mlp.BuildComposite(
        g, g.Norm(x1, norm_before_mlp), /*rank4=*/!prefill && !exported,
        exported, exported_name, /*extra_attr_key=*/nullptr,
        /*extra_attr_value=*/nullptr, unit_zero_point);
  } else {
    auto& mlp_in =
        g.Quantize(g.Reshape(g.Norm(x1, norm_before_mlp), {tokens, kWidth}),
                   factorized_mlp.scales[0]);
    mlp_out =
        &g.Reshape(factorized_mlp.Build(g, mlp_in, tokens, /*rank4=*/!prefill),
                   {1, tokens, kWidth});
  }
  auto& x2 = residual(x1, *mlp_out, norm_after_mlp, 1);
  auto& next = g.Quantize(g.Norm(x2, norm_next), next_scale);
  auto& q_projected =
      g.FullyConnected(next, g.Int4Weights(kWidth, kWidth, q_weights, q_scales),
                       g.Int8({1, tokens, kWidth}, q_scale));
  auto& q_normed =
      g.Norm(g.Dequantize(g.Reshape(q_projected, {1, tokens, kHeads, kDepth})),
             q_norm);
  auto& q = g.Binary(
      kLiteRtOpCodeTflMul,
      g.Rope(prefill ? g.Transpose(q_normed, {0, 2, 1, 3})
                     : g.Reshape(q_normed, {1, kHeads, tokens, kDepth}),
             positions, 10000.0f, 1.0f),
      g.Scalar16(q_multiplier));
  g.Output(x2, "x2");
  g.Output(q, "q");

  const auto x_values = RoundedToFp16(
      random.Floats(static_cast<size_t>(tokens) * kWidth, -3.0f, 3.0f));
  const auto attention_values = RoundedToFp16(
      random.Floats(static_cast<size_t>(tokens) * kWidth, -5.5f, 5.5f));
  std::vector<int32_t> position_values(tokens);
  for (int t = 0; t < tokens; ++t) position_values[t] = 700 + t;
  RunResult result;
  RunGraph(g,
           {{"x", HalfBytes(x_values)},
            {"attention", HalfBytes(attention_values)},
            {"input_pos", RawBytes(position_values)}},
           &result);
  if (testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_projections"), 2u)
      << result.layers;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_glue"), tokens == 1 ? 0u : 1u);
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_factorized_mlp"),
            tokens == 1 ? 1u : 4u);
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_qkv_rope"), 1u);

  // The attention output arrives [1, heads, tokens, depth]; the projection
  // reads [tokens, heads * depth].
  std::vector<float> attention_rows(attention_values.size());
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      // The decode's reshape keeps the order of its one token.
      const size_t from = prefill || tokens == 1
                              ? (static_cast<size_t>(h) * tokens + t) * kDepth
                              : (static_cast<size_t>(t) * kHeads + h) * kDepth;
      std::copy_n(attention_values.begin() + from, kDepth,
                  attention_rows.begin() +
                      (static_cast<size_t>(t) * kHeads + h) * kDepth);
    }
  }
  auto out_params = Int4Params(kWidth, kWidth);
  out_params.activation = kLiteRtNvidiaQuantFp16;
  out_params.quantize_scale = ref::RoundToFp16(1.0f / attention_scale);
  const auto projected_q = ref::Linear(
      out_params, tokens, attention_rows, out_weights,
      Int4Multipliers(attention_scale, out_scales, projected_scale), {}, {});
  LiteRtNvidiaQuantGlueParams glue = {};
  glue.width = kWidth;
  glue.x_type = kLiteRtNvidiaQuantFp16;
  glue.branch = 1;
  glue.norm = 1;
  glue.quantize = kLiteRtNvidiaQuantGlueStatic;
  glue.branch_scale = ref::RoundToFp16(projected_scale);
  glue.branch_eps = 1e-6f;
  glue.c_x = ref::RoundToFp16(c_x[0]);
  glue.c_y = ref::RoundToFp16(c_y[0]);
  glue.norm_eps = 1e-6f;
  glue.quantize_scale = ref::RoundToFp16(1.0f / factorized_mlp.scales[0]);
  const auto before_mlp =
      ref::Glue(glue, tokens, x_values,
                std::vector<int8_t>(projected_q.begin(), projected_q.end()),
                norm_after_attention, norm_before_mlp);
  const auto mlp = factorized_mlp.Reference(
      std::vector<float>(before_mlp.q.begin(), before_mlp.q.end()), tokens);
  glue.branch_scale = ref::RoundToFp16(factorized_mlp.scales[5]);
  glue.c_x = ref::RoundToFp16(c_x[1]);
  glue.c_y = ref::RoundToFp16(c_y[1]);
  glue.quantize_scale = ref::RoundToFp16(1.0f / next_scale);
  const auto after_mlp = ref::Glue(glue, tokens, before_mlp.x,
                                   std::vector<int8_t>(mlp.begin(), mlp.end()),
                                   norm_after_mlp, norm_next);
  ExpectSame(HalfFloats(result.outputs["x2"]), after_mlp.x, "x2");
  const auto q_rows = ref::Linear(
      Int4Params(kWidth, kWidth), tokens,
      std::vector<float>(after_mlp.q.begin(), after_mlp.q.end()), q_weights,
      Int4Multipliers(next_scale, q_scales, q_scale), {}, {});
  LiteRtNvidiaQuantQkvRopeParams rope = {};
  rope.tokens = tokens;
  rope.q_heads = kHeads;
  rope.depth = kDepth;
  rope.q_scale = ref::RoundToFp16(q_scale);
  rope.epsilon = 1e-6f;
  rope.q_multiplier = q_multiplier;
  const auto expected = ref::QkvRope(
      rope, std::vector<int8_t>(q_rows.begin(), q_rows.end()), position_values,
      q_norm, {}, {}, ref::InverseTimescales(kDepth, 1.0f, 10000.0f));
  ExpectRotated(HalfFloats(result.outputs["q"]), expected.q, "q");
  if (out_result != nullptr) {
    *out_result = std::move(result);
  }
}

TEST(QuantLinearLoweringTest, BackOfADecodeBlock) {
  RunBlockBack(/*tokens=*/1, /*prefill=*/false);
}

TEST(QuantLinearLoweringTest, BackOfAPrefillBlock) {
  RunBlockBack(/*tokens=*/6, /*prefill=*/true);
}

// The same blocks of the carved model: odml.factorized_mlp is lowered as the
// four launches of its ops, behind the same glue, with the same results.
TEST(QuantLinearLoweringTest, BackOfACarvedBlock) {
  RunBlockBack(/*tokens=*/1, /*prefill=*/false, /*carved=*/true);
  RunBlockBack(/*tokens=*/6, /*prefill=*/true, /*carved=*/true);
}

// The same blocks of a model exported with the composite: odml.blocked_ffw and
// odml.block_ffw lower identically to odml.factorized_mlp, bit for bit, across
// decode (1 token, rank-3 block weights) and prefill (6 tokens).
TEST(QuantLinearLoweringTest, BackOfAnExportedCompositeBlock) {
  RunResult carved_decode;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(/*tokens=*/1, /*prefill=*/false,
                                       /*carved=*/true, /*exported=*/false,
                                       "odml.blocked_ffw", &carved_decode));
  RunResult exported_decode;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(/*tokens=*/1, /*prefill=*/false,
                                       /*carved=*/false, /*exported=*/true,
                                       "odml.blocked_ffw", &exported_decode));
  EXPECT_EQ(exported_decode.outputs["x2"], carved_decode.outputs["x2"]);
  EXPECT_EQ(exported_decode.outputs["q"], carved_decode.outputs["q"]);

  RunResult alias_decode;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(/*tokens=*/1, /*prefill=*/false,
                                       /*carved=*/false, /*exported=*/true,
                                       "odml.block_ffw", &alias_decode));
  EXPECT_EQ(alias_decode.outputs["x2"], carved_decode.outputs["x2"]);
  EXPECT_EQ(alias_decode.outputs["q"], carved_decode.outputs["q"]);

  RunResult carved_prefill;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(/*tokens=*/6, /*prefill=*/true,
                                       /*carved=*/true, /*exported=*/false,
                                       "odml.blocked_ffw", &carved_prefill));
  RunResult exported_prefill;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(/*tokens=*/6, /*prefill=*/true,
                                       /*carved=*/false, /*exported=*/true,
                                       "odml.blocked_ffw", &exported_prefill));
  EXPECT_EQ(exported_prefill.outputs["x2"], carved_prefill.outputs["x2"]);
  EXPECT_EQ(exported_prefill.outputs["q"], carved_prefill.outputs["q"]);
}

// Exported composites carrying a dynamic quantization spec or unknown
// attribute are declined cleanly with their tracked-ops reject token.
TEST(QuantLinearLoweringTest, ExportedCompositeDeclinesDynamicAndUnknownAttrs) {
  Random random(41);
  const FactorizedMlp factorized_mlp(random);
  const auto* context = LrtGetCompilerContext();

  {
    Graph g;
    auto& x = g.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "x");
    auto& out = factorized_mlp.BuildComposite(
        g, x, /*rank4=*/false, /*exported=*/true, "odml.blocked_ffw",
        /*extra_attr_key=*/"u1_quant_spec", /*extra_attr_value=*/"dynamic");
    g.Output(out, "y");
    ASSERT_EQ(g.subgraph().Ops().size(), 1u);
    const litert::compiler::Op op(context, g.subgraph().Ops()[0]);
    EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(op));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(op);
    EXPECT_STREQ(tracked.kind, "odml.blocked_ffw");
    EXPECT_STREQ(tracked.reject_reason, "dynamic_quant");
  }

  {
    Graph g;
    auto& x = g.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "x");
    auto& out = factorized_mlp.BuildComposite(
        g, x, /*rank4=*/false, /*exported=*/true, "odml.block_ffw",
        /*extra_attr_key=*/"extra_attr", /*extra_attr_value=*/"1");
    g.Output(out, "y");
    ASSERT_EQ(g.subgraph().Ops().size(), 1u);
    const litert::compiler::Op op(context, g.subgraph().Ops()[0]);
    EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(op));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(op);
    EXPECT_STREQ(tracked.kind, "odml.block_ffw");
    EXPECT_STREQ(tracked.reject_reason, "unknown_attribute");
  }
}

// Exported composites whose six weights carry one-element `[1] * rank` `-0.5f`
// zero-point tensors ([1, 1] edge, [1, 1, 1] block) lower bit-identically to
// the per-output zero-point form across decode (1 token) and prefill (6
// tokens).
TEST(QuantLinearLoweringTest,
     ExportedCompositeWithUnitZeroPointsMatchesPerOutput) {
  RunResult per_out_decode;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(
      /*tokens=*/1, /*prefill=*/false, /*carved=*/false, /*exported=*/true,
      "odml.blocked_ffw", &per_out_decode, /*unit_zero_point=*/false));
  RunResult unit_decode;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(
      /*tokens=*/1, /*prefill=*/false, /*carved=*/false, /*exported=*/true,
      "odml.blocked_ffw", &unit_decode, /*unit_zero_point=*/true));
  EXPECT_EQ(unit_decode.outputs["x2"], per_out_decode.outputs["x2"]);
  EXPECT_EQ(unit_decode.outputs["q"], per_out_decode.outputs["q"]);

  RunResult per_out_prefill;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(
      /*tokens=*/6, /*prefill=*/true, /*carved=*/false, /*exported=*/true,
      "odml.blocked_ffw", &per_out_prefill, /*unit_zero_point=*/false));
  RunResult unit_prefill;
  ASSERT_NO_FATAL_FAILURE(RunBlockBack(
      /*tokens=*/6, /*prefill=*/true, /*carved=*/false, /*exported=*/true,
      "odml.blocked_ffw", &unit_prefill, /*unit_zero_point=*/true));
  EXPECT_EQ(unit_prefill.outputs["x2"], per_out_prefill.outputs["x2"]);
  EXPECT_EQ(unit_prefill.outputs["q"], per_out_prefill.outputs["q"]);
}

// Exported composites with one-element `[1] * rank` zero points whose value is
// not `-0.5f` are declined with `weights_form`.
TEST(QuantLinearLoweringTest,
     ExportedCompositeDeclinesNonCenteredUnitZeroPoint) {
  Random random(43);
  const FactorizedMlp factorized_mlp(random);
  const auto* context = LrtGetCompilerContext();

  for (const float bad_zp : {0.0f, -0.25f}) {
    SCOPED_TRACE(bad_zp);
    Graph g;
    auto& x = g.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "x");
    auto& out = factorized_mlp.BuildComposite(
        g, x, /*rank4=*/false, /*exported=*/true, "odml.blocked_ffw",
        /*extra_attr_key=*/nullptr, /*extra_attr_value=*/nullptr,
        /*unit_zero_point=*/true, /*zero_point_value=*/bad_zp);
    g.Output(out, "y");
    ASSERT_EQ(g.subgraph().Ops().size(), 1u);
    const litert::compiler::Op op(context, g.subgraph().Ops()[0]);
    EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(op));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(op);
    EXPECT_STREQ(tracked.kind, "odml.blocked_ffw");
    EXPECT_STREQ(tracked.reject_reason, "weights_form");
  }
}

// The tail of the decode graph: the final norm, whose FLOAT16 result is the
// model's hidden state output (through a CAST) and the head's input, the
// vocabulary product on centered INT2 weights and the soft cap. A glue (the
// row's dynamic quantization) and the head's product, with the cap in it.
// With `residual` the last residual update is in front of the final norm, as
// in the model, and the glue takes it too.
void RunHead(bool residual) {
  SCOPED_TRACE(residual);
  Random random(31);
  constexpr int kVocab = 512;
  const float cap = 30.0f;
  const float branch_in_scale = 0.04118f;
  const float branch_scale = 0.05521f;
  const float c_x = 0.5376f;
  const float c_y = 0.8433f;
  const auto final_norm = random.Floats(kWidth, 0.5f, 2.0f);
  const auto branch_norm = random.Floats(kWidth, 0.5f, 2.0f);
  const auto branch_weights = random.Bytes(kWidth * kWidth / 2);
  const auto branch_scales = random.Floats(kWidth, 0.006f, 0.009f);
  const auto weights = random.Bytes(kVocab * kWidth / 4);
  const auto scales = random.Floats(kVocab, 0.02f, 0.025f);

  Graph g;
  auto& x = g.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "x");
  LiteRtTensorT* stream = &x;
  if (residual) {
    auto& branch_in =
        g.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "branch");
    auto& branch = g.FullyConnected(
        g.Quantize(branch_in, branch_in_scale),
        g.Int4Weights(kWidth, kWidth, branch_weights, branch_scales),
        g.Int8({1, 1, kWidth}, branch_scale));
    stream = &g.Binary(
        kLiteRtOpCodeTflAdd, g.Binary(kLiteRtOpCodeTflMul, x, g.Scalar16(c_x)),
        g.Binary(kLiteRtOpCodeTflMul, g.Norm(g.Dequantize(branch), branch_norm),
                 g.Scalar16(c_y)));
  }
  auto& hidden = g.Norm(*stream, final_norm);
  g.Output(g.Cast(hidden, kLiteRtElementTypeFloat32), "activations");
  auto& product = g.FullyConnected(
      hidden, g.CenteredInt2Weights({kVocab, kWidth}, 1, weights, scales),
      g.Tensor(kLiteRtElementTypeFloat16, {1, 1, kVocab}));
  auto& capped =
      g.Binary(kLiteRtOpCodeTflMul,
               g.Unary(kLiteRtOpCodeTflTanh,
                       g.Binary(kLiteRtOpCodeTflMul,
                                g.Cast(product, kLiteRtElementTypeFloat32),
                                g.Scalar32(1.0f / cap))),
               g.Scalar32(cap));
  g.Output(capped, "logits");

  const auto x_values = RoundedToFp16(random.Floats(kWidth, -3.0f, 3.0f));
  const auto branch_values = RoundedToFp16(random.Floats(kWidth, -5.0f, 5.0f));
  std::map<std::string, std::vector<uint8_t>> inputs = {
      {"x", HalfBytes(x_values)}};
  if (residual) inputs["branch"] = HalfBytes(branch_values);
  RunResult result;
  RunGraph(g, inputs, &result);
  if (testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_head"), 2u) << result.layers;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_projections"),
            residual ? 1u : 0u);

  LiteRtNvidiaQuantGlueParams glue = {};
  glue.width = kWidth;
  glue.x_type = kLiteRtNvidiaQuantFp16;
  glue.norm = 1;
  glue.norm_eps = 1e-6f;
  glue.quantize = kLiteRtNvidiaQuantGlueDynamic;
  std::vector<int8_t> branch_q;
  if (residual) {
    auto branch_params = Int4Params(kWidth, kWidth);
    branch_params.activation = kLiteRtNvidiaQuantFp16;
    branch_params.quantize_scale = ref::RoundToFp16(1.0f / branch_in_scale);
    const auto projected = ref::Linear(
        branch_params, 1, branch_values, branch_weights,
        Int4Multipliers(branch_in_scale, branch_scales, branch_scale), {}, {});
    branch_q.assign(projected.begin(), projected.end());
    glue.branch = 1;
    glue.branch_scale = ref::RoundToFp16(branch_scale);
    glue.branch_eps = 1e-6f;
    glue.c_x = ref::RoundToFp16(c_x);
    glue.c_y = ref::RoundToFp16(c_y);
  }
  const auto quantized =
      ref::Glue(glue, 1, x_values, branch_q, branch_norm, final_norm);
  LiteRtNvidiaQuantLinearParams params = {};
  params.layout = kLiteRtNvidiaQuantLayoutRows;
  params.bit_width = 2;
  params.rows = kVocab;
  params.columns = kWidth;
  params.segments = 1;
  params.swap0 = 1;
  params.swap1 = 1;
  params.requant = kLiteRtNvidiaQuantRequantLogits;
  params.cap_in = 1.0f / cap;
  params.cap_out = cap;
  const auto expected = ref::Linear(
      params, 1, std::vector<float>(quantized.q.begin(), quantized.q.end()),
      weights, scales, {}, quantized.row_scale);
  std::vector<float> logits(kVocab);
  std::memcpy(logits.data(), result.outputs["logits"].data(),
              logits.size() * sizeof(float));
  for (int i = 0; i < kVocab; ++i) {
    // The device's tanh and the host's differ in the last bits.
    ASSERT_NEAR(logits[i], expected[i], 1e-5f * std::fabs(expected[i]) + 1e-6f)
        << i;
  }
  // The hidden state output keeps its FLOAT16 values.
  std::vector<float> hidden_values(kWidth);
  std::memcpy(hidden_values.data(), result.outputs["activations"].data(),
              hidden_values.size() * sizeof(float));
  ExpectSame(hidden_values, quantized.z, "activations");
}

TEST(QuantLinearLoweringTest, HeadMatchesTheDynamicRangeKernel) {
  RunHead(/*residual=*/false);
  RunHead(/*residual=*/true);
}

// Projections whose results ops outside the quant regions read: three
// FULLY_CONNECTED ops on one QUANTIZE are one launch, and each DEQUANTIZE
// takes the real view of its columns of the INT8 result, exact at scales
// that the activation type represents.
TEST(QuantLinearLoweringTest, ProjectionResultsFeedOpsOutsideRegions) {
  Random random(41);
  constexpr int kTokens = 2;
  const float in_scale = 0.05f;
  const int rows[3] = {kWidth, kWidth / 2, kWidth / 2};
  // Powers of two: exact in every float type.
  const float out_scales[3] = {0.25f, 0.5f, 0.125f};
  Graph g;
  auto& x = g.Input(kLiteRtElementTypeFloat16, {1, kTokens, kWidth}, "x");
  auto& xq = g.Quantize(x, in_scale);
  std::vector<uint8_t> weights[3];
  std::vector<float> scales[3];
  const char* names[3] = {"a", "b", "c"};
  for (int i = 0; i < 3; ++i) {
    weights[i] = random.Bytes(rows[i] * kWidth / 2);
    scales[i] = random.Floats(rows[i], 0.004f, 0.008f);
    auto& projected = g.FullyConnected(
        xq, g.Int4Weights(rows[i], kWidth, weights[i], scales[i]),
        g.Int8({1, kTokens, rows[i]}, out_scales[i]));
    g.Output(g.Dequantize(projected), names[i]);
  }
  const auto x_values =
      RoundedToFp16(random.Floats(kTokens * kWidth, -5.0f, 5.0f));
  RunResult result;
  RunGraph(g, {{"x", HalfBytes(x_values)}}, &result);
  if (testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_projections"), 1u)
      << result.layers;
  for (int i = 0; i < 3; ++i) {
    auto params = Int4Params(rows[i], kWidth);
    params.activation = kLiteRtNvidiaQuantFp16;
    params.quantize_scale = ref::RoundToFp16(1.0f / in_scale);
    auto expected = ref::Linear(
        params, kTokens, x_values, weights[i],
        Int4Multipliers(in_scale, scales[i], out_scales[i]), {}, {});
    for (auto& value : expected) value *= out_scales[i];
    ExpectSame(HalfFloats(result.outputs[names[i]]), expected, names[i]);
  }
}

// The rows of a prefill chunk: a product of whole tiles runs on the tensor
// cores (quant_gemm.h), which quantize the float activation into the
// plugin's workspace first, with the row kernels' results.
TEST(QuantLinearLoweringTest, ManyRowsHaveRowKernelsResults) {
  Random random(47);
  constexpr int kTokens = 128;
  constexpr int kColumns = 128;
  constexpr int kRows = 256;
  const float in_scale = 0.05f;
  const float out_scale = 0.25f;
  Graph g;
  auto& x = g.Input(kLiteRtElementTypeFloat16, {1, kTokens, kColumns}, "x");
  const auto weights = random.Bytes(kRows * kColumns / 2);
  const auto scales = random.Floats(kRows, 0.004f, 0.008f);
  auto& projected = g.FullyConnected(
      g.Quantize(x, in_scale), g.Int4Weights(kRows, kColumns, weights, scales),
      g.Int8({1, kTokens, kRows}, out_scale));
  g.Output(g.Dequantize(projected), "y");
  const auto x_values =
      RoundedToFp16(random.Floats(kTokens * kColumns, -5.0f, 5.0f));
  RunResult result;
  RunGraph(g, {{"x", HalfBytes(x_values)}}, &result);
  if (testing::Test::HasFatalFailure()) return;
  auto params = Int4Params(kRows, kColumns);
  params.activation = kLiteRtNvidiaQuantFp16;
  params.quantize_scale = ref::RoundToFp16(1.0f / in_scale);
  ASSERT_TRUE(LiteRtNvidiaQuantGemmSupports(&params, kTokens));
  auto expected =
      ref::Linear(params, kTokens, x_values, weights,
                  Int4Multipliers(in_scale, scales, out_scale), {}, {});
  for (auto& value : expected) value *= out_scale;
  ExpectSame(HalfFloats(result.outputs["y"]), expected, "y");
}

// The rows of a prefill chunk behind a glue: the layer runs the glue into its
// workspace and the product on the tensor cores, with the results of the
// glue and row kernels.
TEST(QuantLinearLoweringTest, ManyRowsBehindAGlueHaveRowKernelsResults) {
  Random random(53);
  constexpr int kTokens = 128;
  constexpr int kColumns = 128;
  constexpr int kRows = 256;
  const float in_scale = 0.03f;
  const float out_scale = 0.25f;
  const auto norm = random.Floats(kColumns, 0.5f, 2.0f);
  Graph g;
  auto& x = g.Input(kLiteRtElementTypeFloat16, {1, kTokens, kColumns}, "x");
  const auto weights = random.Bytes(kRows * kColumns / 2);
  const auto scales = random.Floats(kRows, 0.004f, 0.008f);
  auto& projected =
      g.FullyConnected(g.Quantize(g.Norm(x, norm), in_scale),
                       g.Int4Weights(kRows, kColumns, weights, scales),
                       g.Int8({1, kTokens, kRows}, out_scale));
  g.Output(g.Dequantize(projected), "y");
  const auto x_values =
      RoundedToFp16(random.Floats(kTokens * kColumns, -3.0f, 3.0f));
  RunResult result;
  RunGraph(g, {{"x", HalfBytes(x_values)}}, &result);
  if (testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_glue"), 0u) << result.layers;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant_projections"), 1u);
  LiteRtNvidiaQuantGlueParams glue = {};
  glue.width = kColumns;
  glue.x_type = kLiteRtNvidiaQuantFp16;
  glue.norm = 1;
  glue.norm_eps = 1e-6f;
  glue.quantize = kLiteRtNvidiaQuantGlueStatic;
  glue.quantize_scale = ref::RoundToFp16(1.0f / in_scale);
  const auto quantized = ref::Glue(glue, kTokens, x_values, {}, {}, norm);
  const auto params = Int4Params(kRows, kColumns);
  ASSERT_TRUE(LiteRtNvidiaQuantGemmSupports(&params, kTokens));
  auto expected = ref::Linear(
      params, kTokens,
      std::vector<float>(quantized.q.begin(), quantized.q.end()), weights,
      Int4Multipliers(in_scale, scales, out_scale), {}, {});
  for (auto& value : expected) value *= out_scale;
  ExpectSame(HalfFloats(result.outputs["y"]), expected, "y");
}

// The Gemma 4 E2B and E4B have the same INT4 products between FLOAT32
// tensors. They are not quant regions: they keep the FP16-activation
// lowering, which carries the INT8 tensors as reals (no rounding), so the
// result is the float product to the activation type's precision.
TEST(QuantLinearLoweringTest, ProductsBetweenFloat32TensorsKeepTheirLowering) {
  Random random(43);
  constexpr int kTokens = 1;
  const float in_scale = 0.05f;
  const float out_scale = 0.25f;
  const auto weights = random.Bytes(kWidth * kWidth / 2);
  const auto scales = random.Floats(kWidth, 0.004f, 0.008f);
  Graph g;
  auto& x = g.Input(kLiteRtElementTypeFloat32, {1, kTokens, kWidth}, "x");
  auto& projected = g.FullyConnected(
      g.Quantize(x, in_scale), g.Int4Weights(kWidth, kWidth, weights, scales),
      g.Int8({1, kTokens, kWidth}, out_scale));
  g.Output(g.Dequantize(projected, kLiteRtElementTypeFloat32), "y");
  // Multiples of 1/8: exact in the activation type.
  std::vector<float> x_values(kTokens * kWidth);
  for (auto& value : x_values) {
    value = 0.125f * (static_cast<int>(random.Next() % 33) - 16);
  }
  RunResult result;
  RunGraph(g, {{"x", RawBytes(x_values)}}, &result);
  if (testing::Test::HasFatalFailure()) return;
  EXPECT_EQ(CountOf(result.layers, "cuda_quant"), 0u) << result.layers;
  std::vector<float> y(kTokens * kWidth);
  std::memcpy(y.data(), result.outputs["y"].data(), y.size() * sizeof(float));
  for (int row = 0; row < kWidth; ++row) {
    float expected = 0.0f;
    for (int k = 0; k < kWidth; ++k) {
      expected += x_values[k] *
                  ref::PackedWeight(weights.data(), 4,
                                    static_cast<size_t>(row) * kWidth + k);
    }
    expected *= scales[row];
    EXPECT_NEAR(y[row], expected, 0.02f * std::fabs(expected) + 1e-2f) << row;
  }
}

// Plain centered INT2 FULLY_CONNECTED and BATCH_MATMUL ops are taken at
// partition time only when they belong to a matched plain-op factorized MLP
// (or, for FLOAT16->FLOAT16 FULLY_CONNECTED, as the vocabulary logits head);
// orphan INT8->INT8 centered INT2 products are declined cleanly.
TEST(QuantLinearLoweringTest,
     PlainOpFactorizedMlpProductsSupportedAndOrphansDeclined) {
  Random random(59);
  const FactorizedMlp factorized_mlp(random);
  const auto* context = LrtGetCompilerContext();

  // Plain-op factorized MLP graphs (decode tokens=1 rank-4 weights and prefill
  // tokens=6 rank-3 weights, with both per-output and unit `[1] * rank` zero
  // points): all six centered INT2 products are taken and reported as one
  // 24-op / 6-product group.
  for (const auto& [tokens, rank4] :
       {std::pair<int, bool>{1, true}, std::pair<int, bool>{6, false}}) {
    for (const bool unit_zp : {false, true}) {
      SCOPED_TRACE(testing::Message() << "tokens=" << tokens << " rank4="
                                      << rank4 << " unit_zp=" << unit_zp);
      Graph g;
      auto& x = g.Input(kLiteRtElementTypeFloat16, {1, tokens, kWidth}, "x");
      auto& xq =
          g.Quantize(g.Reshape(x, {tokens, kWidth}), factorized_mlp.scales[0]);
      auto& yq = factorized_mlp.Build(g, xq, tokens, rank4, unit_zp);
      g.Output(g.Dequantize(g.Reshape(yq, {1, tokens, kWidth})), "y");

      int fc_count = 0;
      int bmm_count = 0;
      for (auto* op_ptr : g.subgraph().Ops()) {
        const litert::compiler::Op op(context, op_ptr);
        EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
            << "op code " << op_ptr->OpCode();
        if (op_ptr->OpCode() == kLiteRtOpCodeTflFullyConnected) ++fc_count;
        if (op_ptr->OpCode() == kLiteRtOpCodeTflBatchMatmul) ++bmm_count;
      }
      EXPECT_EQ(fc_count, 4);
      EXPECT_EQ(bmm_count, 2);

      const auto groups = litert::nvidia::CollectFactorizedMlpProductGroups(
          litert::compiler::Subgraph(context, &g.subgraph()));
      ASSERT_EQ(groups.size(), 1u);
      EXPECT_EQ(groups[0].members.size(), 24u);
      EXPECT_EQ(groups[0].products.size(), 6u);
    }
  }

  // Orphan INT8->INT8 centered INT2 FULLY_CONNECTED and BATCH_MATMUL ops are
  // declined for both per-output and `[1] * rank` zero points.
  for (const bool unit_zp : {false, true}) {
    SCOPED_TRACE(testing::Message() << "orphan unit_zp=" << unit_zp);
    {
      Graph g;
      auto& x = g.Input(kLiteRtElementTypeInt8, {1, FactorizedMlp::kC}, "x");
      x.SetQarams(MakePerTensorQuantization(factorized_mlp.scales[0], 0));
      auto& w = g.CenteredInt2Weights({FactorizedMlp::kR1, FactorizedMlp::kC},
                                      1, factorized_mlp.up1[0],
                                      factorized_mlp.up1_scales[0], unit_zp);
      auto& y = g.FullyConnected(
          x, w, g.Int8({1, FactorizedMlp::kR1}, factorized_mlp.scales[1]));
      g.Output(y, "y");
      ASSERT_EQ(g.subgraph().Ops().size(), 1u);
      EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
          litert::compiler::Op(context, g.subgraph().Ops()[0])));
      EXPECT_TRUE(litert::nvidia::CollectFactorizedMlpProductGroups(
                      litert::compiler::Subgraph(context, &g.subgraph()))
                      .empty());
    }
    for (const bool rank4 : {false, true}) {
      Graph g;
      auto& x = g.Input(kLiteRtElementTypeInt8,
                        {1, FactorizedMlp::kB, 1, FactorizedMlp::kK2}, "x");
      x.SetQarams(MakePerTensorQuantization(factorized_mlp.scales[1], 0));
      const std::vector<int32_t> dims =
          rank4 ? std::vector<int32_t>{1, FactorizedMlp::kB, FactorizedMlp::kK2,
                                       FactorizedMlp::kN}
                : std::vector<int32_t>{FactorizedMlp::kB, FactorizedMlp::kK2,
                                       FactorizedMlp::kN};
      auto& w = g.CenteredInt2Weights(dims, rank4 ? 2 : 1, factorized_mlp.up2,
                                      factorized_mlp.up2_scales, unit_zp);
      auto& y =
          g.BatchMatmul(x, w,
                        g.Int8({1, FactorizedMlp::kB, 1, FactorizedMlp::kN},
                               factorized_mlp.scales[2]));
      g.Output(y, "y");
      ASSERT_EQ(g.subgraph().Ops().size(), 1u);
      EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(
          litert::compiler::Op(context, g.subgraph().Ops()[0])));
      EXPECT_TRUE(litert::nvidia::CollectFactorizedMlpProductGroups(
                      litert::compiler::Subgraph(context, &g.subgraph()))
                      .empty());
    }
    // Standalone FLOAT16->FLOAT16 centered INT2 logits head stays supported.
    {
      constexpr int kVocab = 128;
      const auto head_weights = random.Bytes(kVocab * kWidth / 4);
      const auto head_scales = random.Floats(kVocab, 0.02f, 0.025f);
      Graph g;
      auto& x = g.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "x");
      auto& w = g.CenteredInt2Weights({kVocab, kWidth}, 1, head_weights,
                                      head_scales, unit_zp);
      auto& y = g.FullyConnected(
          x, w, g.Tensor(kLiteRtElementTypeFloat16, {1, 1, kVocab}));
      g.Output(y, "logits");
      ASSERT_EQ(g.subgraph().Ops().size(), 1u);
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(
          litert::compiler::Op(context, g.subgraph().Ops()[0])));
    }
  }
}

// When an exported odml.blocked_ffw composite is declined (for instance due to
// dynamic quantization) and inlined into its 26-op decomposition (4-D middle
// tensors around SiLU, `[1] * rank` `-0.5f` zero points), all six centered INT2
// products are declined while the remaining 20 ops stay eligible; every taken
// island compiles and runs cleanly on TensorRT without hitting
// `Unsupported TensorRT quantization metadata`, and interleaving CPU fallback
// for the six declined products matches the host reference.
TEST(QuantLinearLoweringTest,
     ExportedDecompositionDeclinesProductsAndCompilesSupportedIslands) {
  Random random(67);
  FactorizedMlp mlp(random);
  // Exact powers of two keep INT8<->BF16 island boundary round-trips exact on
  // the data-movement islands while exercising the full 6-product pipeline.
  // They shrink from stage to stage so that the INT8 values of every stage
  // span most of their range: with coarser scales the result is almost all
  // zeros and the comparisons below could not fail.
  const float exact_scales[6] = {1.0f / 32,  1.0f / 128,  1.0f / 256,
                                 1.0f / 256, 1.0f / 2048, 1.0f / 8192};
  std::copy_n(exact_scales, 6, mlp.scales);
  const auto* context = LrtGetCompilerContext();

  // First confirm the declined exported composite with unit zero points is
  // rejected before inlining.
  {
    Graph declined;
    auto& x = declined.Input(kLiteRtElementTypeFloat16, {1, 1, kWidth}, "x");
    auto& out = mlp.BuildComposite(
        declined, x, /*rank4=*/false, /*exported=*/true, "odml.blocked_ffw",
        /*extra_attr_key=*/"u1_quant_spec", /*extra_attr_value=*/"dynamic",
        /*unit_zero_point=*/true);
    declined.Output(out, "y");
    ASSERT_EQ(declined.subgraph().Ops().size(), 1u);
    const litert::compiler::Op op(context, declined.subgraph().Ops()[0]);
    EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(op));
    const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(op);
    EXPECT_STREQ(tracked.kind, "odml.blocked_ffw");
    EXPECT_STREQ(tracked.reject_reason, "dynamic_quant");
  }

  const auto int8_bytes_to_floats = [](const std::vector<uint8_t>& bytes) {
    std::vector<float> out(bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i) {
      out[i] = static_cast<float>(static_cast<int8_t>(bytes[i]));
    }
    return out;
  };
  const auto floats_to_int8_bytes = [](const std::vector<float>& values) {
    std::vector<uint8_t> out(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      out[i] = static_cast<uint8_t>(static_cast<int8_t>(values[i]));
    }
    return out;
  };

  for (const int tokens : {1, 6}) {
    SCOPED_TRACE(testing::Message() << "tokens=" << tokens);
    // Partition predicate check on the full 26-op inlined decomposition.
    {
      Graph decomp;
      auto& x =
          decomp.Input(kLiteRtElementTypeFloat16, {1, tokens, kWidth}, "x");
      auto& y = mlp.BuildExportedDecomposition(decomp, x, tokens,
                                               /*unit_zero_point=*/true);
      decomp.Output(y, "y");
      ASSERT_EQ(decomp.subgraph().Ops().size(), 26u);
      EXPECT_TRUE(litert::nvidia::CollectFactorizedMlpProductGroups(
                      litert::compiler::Subgraph(context, &decomp.subgraph()))
                      .empty());
      int declined_products = 0;
      int supported_other = 0;
      for (auto* op_ptr : decomp.subgraph().Ops()) {
        const litert::compiler::Op op(context, op_ptr);
        const bool is_product =
            op_ptr->OpCode() == kLiteRtOpCodeTflFullyConnected ||
            op_ptr->OpCode() == kLiteRtOpCodeTflBatchMatmul;
        if (is_product) {
          EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(op))
              << "op code " << op_ptr->OpCode();
          ++declined_products;
        } else {
          EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
              << "op code " << op_ptr->OpCode();
          ++supported_other;
        }
      }
      EXPECT_EQ(declined_products, 6);
      EXPECT_EQ(supported_other, 20);
    }

    // Build and run all five taken non-product islands on TensorRT,
    // interleaving CPU `ref::Linear` for the six declined centered INT2
    // products, and compare the hybrid output against the host reference.
    const auto x_values = RoundedToFp16(
        random.Floats(static_cast<size_t>(tokens) * kWidth, -3.5f, 3.5f));
    std::vector<float> xq_ref(x_values.size());
    for (size_t i = 0; i < x_values.size(); ++i) {
      xq_ref[i] = static_cast<float>(
          ref::Quantize(x_values[i], ref::RoundToFp16(1.0f / mlp.scales[0])));
    }

    // Island 0: QUANTIZE -> RESHAPE -> SLICE x 2.
    RunResult island0;
    {
      Graph g;
      auto& x = g.Input(kLiteRtElementTypeFloat16, {1, tokens, kWidth}, "x");
      auto& x_2d = g.Reshape(g.Quantize(x, mlp.scales[0]), {tokens, kWidth});
      g.Output(g.Slice(x_2d, {0, 0}, {tokens, FactorizedMlp::kC}), "xi0");
      g.Output(
          g.Slice(x_2d, {0, FactorizedMlp::kC}, {tokens, FactorizedMlp::kC}),
          "xi1");
      ASSERT_NO_FATAL_FAILURE(
          RunGraph(g, {{"x", HalfBytes(x_values)}}, &island0));
    }
    const auto xi0 = int8_bytes_to_floats(island0.outputs["xi0"]);
    const auto xi1 = int8_bytes_to_floats(island0.outputs["xi1"]);
    for (int t = 0; t < tokens; ++t) {
      for (int c = 0; c < FactorizedMlp::kC; ++c) {
        EXPECT_EQ(xi0[static_cast<size_t>(t) * FactorizedMlp::kC + c],
                  xq_ref[static_cast<size_t>(t) * kWidth + c]);
        EXPECT_EQ(
            xi1[static_cast<size_t>(t) * FactorizedMlp::kC + c],
            xq_ref[static_cast<size_t>(t) * kWidth + FactorizedMlp::kC + c]);
      }
    }

    const auto ratio = [&](int from, int to) {
      return static_cast<double>(mlp.scales[from]) /
             static_cast<double>(mlp.scales[to]);
    };

    // Declined products 1 & 2 (CPU): up1_0, up1_1.
    LiteRtNvidiaQuantLinearParams up1_params = {};
    up1_params.layout = kLiteRtNvidiaQuantLayoutRows;
    up1_params.bit_width = 2;
    up1_params.rows = FactorizedMlp::kR1;
    up1_params.columns = FactorizedMlp::kC;
    up1_params.segments = 1;
    up1_params.swap0 = 1;
    up1_params.swap1 = 1;
    up1_params.requant = kLiteRtNvidiaQuantRequantDouble;
    up1_params.ratio = ratio(0, 1);
    const auto u1_0 = ref::Linear(up1_params, tokens, xi0, mlp.up1[0],
                                  mlp.up1_scales[0], {}, {});
    const auto u1_1 = ref::Linear(up1_params, tokens, xi1, mlp.up1[1],
                                  mlp.up1_scales[1], {}, {});

    // Island 1: RESHAPE x 2 -> CONCATENATION(axis=2) -> RESHAPE.
    RunResult island1;
    {
      Graph g;
      auto& in0 =
          g.Input(kLiteRtElementTypeInt8, {tokens, FactorizedMlp::kR1}, "u1_0");
      in0.SetQarams(MakePerTensorQuantization(mlp.scales[1], 0));
      auto& in1 =
          g.Input(kLiteRtElementTypeInt8, {tokens, FactorizedMlp::kR1}, "u1_1");
      in1.SetQarams(MakePerTensorQuantization(mlp.scales[1], 0));
      auto& r0 = g.Reshape(in0, {tokens, FactorizedMlp::kB, 1,
                                 FactorizedMlp::kR1 / FactorizedMlp::kB});
      auto& r1 = g.Reshape(in1, {tokens, FactorizedMlp::kB, 1,
                                 FactorizedMlp::kR1 / FactorizedMlp::kB});
      auto& u2_in = g.Reshape(g.Concat(r0, r1, 2), {tokens, FactorizedMlp::kB,
                                                    1, FactorizedMlp::kK2});
      g.Output(u2_in, "u2_in");
      ASSERT_NO_FATAL_FAILURE(RunGraph(g,
                                       {{"u1_0", floats_to_int8_bytes(u1_0)},
                                        {"u1_1", floats_to_int8_bytes(u1_1)}},
                                       &island1));
    }
    const auto u2_in = int8_bytes_to_floats(island1.outputs["u2_in"]);
    constexpr int kChunk = FactorizedMlp::kR1 / FactorizedMlp::kB;
    for (int t = 0; t < tokens; ++t) {
      for (int b = 0; b < FactorizedMlp::kB; ++b) {
        for (int c = 0; c < kChunk; ++c) {
          const size_t dst = (static_cast<size_t>(t) * FactorizedMlp::kB + b) *
                                 FactorizedMlp::kK2 +
                             c;
          const size_t src =
              static_cast<size_t>(t) * FactorizedMlp::kR1 + b * kChunk + c;
          EXPECT_EQ(u2_in[dst], u1_0[src]);
          EXPECT_EQ(u2_in[dst + kChunk], u1_1[src]);
        }
      }
    }

    // Declined product 3 (CPU): up2.
    LiteRtNvidiaQuantLinearParams up2_params = {};
    up2_params.layout = kLiteRtNvidiaQuantLayoutBlocks;
    up2_params.bit_width = 2;
    up2_params.rows = FactorizedMlp::kB * FactorizedMlp::kN;
    up2_params.columns = FactorizedMlp::kK2;
    up2_params.segments = FactorizedMlp::kB;
    up2_params.swap0 = 1;
    up2_params.swap1 = 1;
    up2_params.requant = kLiteRtNvidiaQuantRequantDouble;
    up2_params.ratio = ratio(1, 2);
    const auto mid_q =
        ref::Linear(up2_params, tokens, u2_in, mlp.up2, mlp.up2_scales, {}, {});

    // Island 2 (4-D SiLU): DEQUANTIZE -> LOGISTIC, MUL -> QUANTIZE.
    RunResult island2;
    {
      Graph g;
      auto& in =
          g.Input(kLiteRtElementTypeInt8,
                  {tokens, FactorizedMlp::kB, 1, FactorizedMlp::kN}, "mid_q");
      in.SetQarams(MakePerTensorQuantization(mlp.scales[2], 0));
      auto& real = g.Dequantize(in);
      auto& act = g.Binary(kLiteRtOpCodeTflMul, real,
                           g.Unary(kLiteRtOpCodeTflLogistic, real));
      g.Output(g.Quantize(act, mlp.scales[3]), "d1_in");
      ASSERT_NO_FATAL_FAILURE(
          RunGraph(g, {{"mid_q", floats_to_int8_bytes(mid_q)}}, &island2));
    }
    const auto d1_in = int8_bytes_to_floats(island2.outputs["d1_in"]);
    ASSERT_EQ(d1_in.size(), mid_q.size());
    // Island 2 has no quant products so it executes in BF16 activation mode;
    // every element must stay within 1 INT8 LSB of the FP16 SiLU host table.
    for (size_t i = 0; i < mid_q.size(); ++i) {
      const float x_f =
          ref::RoundToFp16(mid_q[i] * ref::RoundToFp16(mlp.scales[2]));
      const float logistic = ref::RoundToFp16(static_cast<float>(
          1.0 / (1.0 + std::exp(-static_cast<double>(x_f)))));
      const int expected_q =
          ref::Quantize(ref::RoundToFp16(x_f * logistic),
                        ref::RoundToFp16(1.0f / mlp.scales[3]));
      EXPECT_LE(std::fabs(d1_in[i] - static_cast<float>(expected_q)), 1.0f)
          << "index=" << i;
    }

    // Declined product 4 (CPU): down1.
    LiteRtNvidiaQuantLinearParams down1_params = {};
    down1_params.layout = kLiteRtNvidiaQuantLayoutBlocks;
    down1_params.bit_width = 2;
    down1_params.rows = FactorizedMlp::kB * 2 * FactorizedMlp::kD;
    down1_params.columns = FactorizedMlp::kN;
    down1_params.segments = FactorizedMlp::kB;
    down1_params.swap0 = 1;
    down1_params.swap1 = 1;
    down1_params.requant = kLiteRtNvidiaQuantRequantDouble;
    down1_params.ratio = ratio(3, 4);
    const auto d1_out = ref::Linear(down1_params, tokens, d1_in, mlp.down1,
                                    mlp.down1_scales, {}, {});

    // Island 3: RESHAPE -> SLICE x 2 -> RESHAPE x 2.
    RunResult island3;
    {
      Graph g;
      auto& in = g.Input(kLiteRtElementTypeInt8,
                         {tokens, FactorizedMlp::kB, 1, 2 * FactorizedMlp::kD},
                         "d1_out");
      in.SetQarams(MakePerTensorQuantization(mlp.scales[4], 0));
      auto& d1_4d =
          g.Reshape(in, {tokens, FactorizedMlp::kB, 2, FactorizedMlp::kD});
      g.Output(
          g.Reshape(g.Slice(d1_4d, {0, 0, 0, 0},
                            {tokens, FactorizedMlp::kB, 1, FactorizedMlp::kD}),
                    {tokens, FactorizedMlp::kB * FactorizedMlp::kD}),
          "d2_in0");
      g.Output(
          g.Reshape(g.Slice(d1_4d, {0, 0, 1, 0},
                            {tokens, FactorizedMlp::kB, 1, FactorizedMlp::kD}),
                    {tokens, FactorizedMlp::kB * FactorizedMlp::kD}),
          "d2_in1");
      ASSERT_NO_FATAL_FAILURE(
          RunGraph(g, {{"d1_out", floats_to_int8_bytes(d1_out)}}, &island3));
    }
    const auto d2_in0 = int8_bytes_to_floats(island3.outputs["d2_in0"]);
    const auto d2_in1 = int8_bytes_to_floats(island3.outputs["d2_in1"]);
    for (int t = 0; t < tokens; ++t) {
      for (int b = 0; b < FactorizedMlp::kB; ++b) {
        for (int d = 0; d < FactorizedMlp::kD; ++d) {
          const size_t dst = (static_cast<size_t>(t) * FactorizedMlp::kB + b) *
                                 FactorizedMlp::kD +
                             d;
          const size_t src = (static_cast<size_t>(t) * FactorizedMlp::kB + b) *
                                 (2 * FactorizedMlp::kD) +
                             d;
          EXPECT_EQ(d2_in0[dst], d1_out[src]);
          EXPECT_EQ(d2_in1[dst], d1_out[src + FactorizedMlp::kD]);
        }
      }
    }

    // Declined products 5 & 6 (CPU): down2_0, down2_1.
    LiteRtNvidiaQuantLinearParams down2_params = {};
    down2_params.layout = kLiteRtNvidiaQuantLayoutRows;
    down2_params.bit_width = 2;
    down2_params.rows = FactorizedMlp::kR4;
    down2_params.columns = FactorizedMlp::kB * FactorizedMlp::kD;
    down2_params.segments = 1;
    down2_params.swap0 = 1;
    down2_params.swap1 = 1;
    down2_params.requant = kLiteRtNvidiaQuantRequantDouble;
    down2_params.ratio = ratio(4, 5);
    const auto d2_0 = ref::Linear(down2_params, tokens, d2_in0, mlp.down2[0],
                                  mlp.down2_scales[0], {}, {});
    const auto d2_1 = ref::Linear(down2_params, tokens, d2_in1, mlp.down2[1],
                                  mlp.down2_scales[1], {}, {});

    // Island 4: CONCATENATION(axis=1) -> RESHAPE -> DEQUANTIZE.
    RunResult island4;
    {
      Graph g;
      auto& in0 =
          g.Input(kLiteRtElementTypeInt8, {tokens, FactorizedMlp::kR4}, "d2_0");
      in0.SetQarams(MakePerTensorQuantization(mlp.scales[5], 0));
      auto& in1 =
          g.Input(kLiteRtElementTypeInt8, {tokens, FactorizedMlp::kR4}, "d2_1");
      in1.SetQarams(MakePerTensorQuantization(mlp.scales[5], 0));
      auto& y = g.Dequantize(g.Reshape(g.Concat(in0, in1, 1),
                                       {1, tokens, 2 * FactorizedMlp::kR4}));
      g.Output(y, "y");
      ASSERT_NO_FATAL_FAILURE(RunGraph(g,
                                       {{"d2_0", floats_to_int8_bytes(d2_0)},
                                        {"d2_1", floats_to_int8_bytes(d2_1)}},
                                       &island4));
    }
    const auto hybrid_y = HalfFloats(island4.outputs["y"]);
    // Exact check of Island 4's concat + reshape + dequantize output.
    std::vector<float> expected_island4(static_cast<size_t>(tokens) *
                                        (2 * FactorizedMlp::kR4));
    for (int t = 0; t < tokens; ++t) {
      for (int r = 0; r < FactorizedMlp::kR4; ++r) {
        expected_island4[static_cast<size_t>(t) * (2 * FactorizedMlp::kR4) +
                         r] =
            d2_0[static_cast<size_t>(t) * FactorizedMlp::kR4 + r] *
            mlp.scales[5];
        expected_island4[static_cast<size_t>(t) * (2 * FactorizedMlp::kR4) +
                         FactorizedMlp::kR4 + r] =
            d2_1[static_cast<size_t>(t) * FactorizedMlp::kR4 + r] *
            mlp.scales[5];
      }
    }
    ExpectSame(hybrid_y, expected_island4, "hybrid_island4");

    // End-to-end check against the pure-host `FactorizedMlp::Reference`
    // (allowing only the small bounded BF16 SiLU rounding from Island 2).
    const auto full_ref_q = mlp.Reference(xq_ref, tokens);
    ASSERT_EQ(hybrid_y.size(), full_ref_q.size());
    for (size_t i = 0; i < hybrid_y.size(); ++i) {
      EXPECT_NEAR(hybrid_y[i], full_ref_q[i] * mlp.scales[5],
                  4.0f * mlp.scales[5])
          << "index=" << i;
    }
  }
}

}  // namespace
