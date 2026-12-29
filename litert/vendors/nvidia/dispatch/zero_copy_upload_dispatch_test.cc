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

// What the host writes for an invocation reaches the device by one kernel
// launch in place of a copy each (LITERT_NVIDIA_DISPATCH_ZEROCOPY_UPLOAD),
// through the public dispatch function table: the engine reads exactly what
// was written, whichever way it came, and the invocation's profile says
// which way that was.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/dispatch/greedy_sampler_c_api.h"
#include "litert/vendors/nvidia/dispatch/page_lock_test_answers.h"
#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/upload_buffer.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace litert::nvidia {
namespace {

constexpr char kZeroCopyUpload[] = "LITERT_NVIDIA_DISPATCH_ZEROCOPY_UPLOAD";
// "0" makes the small host buffers of the dispatch pageable memory, as they
// are where the driver gives out no page-locked memory for them, memory the
// device maps included.
constexpr char kPinnedUploadBuffers[] = "LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS";
// What a failed invocation says when it waited for its stream: for the
// uploads of its kernel, for work on a sampler's buffers, for the copy of a
// mask's bounds.
constexpr char kWaitedForItsStream[] =
    "a failed invocation waited for its stream";
// What an invocation context says of bounds slots in pageable memory when it
// lets go of them.
constexpr char kPageableBoundsSlots[] =
    "bounds mask slots held their bounds in pageable host memory";

// An environment variable set to `value`, or unset for a null one, while this
// lives.
class ScopedEnvironment {
 public:
  ScopedEnvironment(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      previous_ = previous;
    }
    if (value != nullptr) {
      setenv(name, value, /*overwrite=*/1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnvironment() {
    if (previous_) {
      setenv(name_.c_str(), previous_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

bool HasCapableGpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    return false;
  }
  int device = 0;
  int major = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device) != cudaSuccess) {
    return false;
  }
  return major >= 8;
}

// Only buffer metadata is mocked. TensorRT, the CUDA tensor buffers of the
// dispatch, their host copies and the dispatch function table are real.
struct TestBuffer {
  bool is_host = false;
  void* device_ptr = nullptr;
  // A CUDA tensor buffer of the dispatch (create_func or import_func): the
  // host writes it through its lock.
  HwMemoryInfoPtr info = nullptr;
  // Device memory of the test's own (an output).
  bool owns_device_ptr = false;
  // A host buffer's bytes.
  std::vector<uint8_t> host;
  LiteRtRankedTensorType type{};
  size_t bytes = 0;
  LiteRtTensorBufferHandle handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.create_tensor_buffer_requirements =
      LiteRtCreateTensorBufferRequirements;
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer buffer,
                                      LiteRtTensorBufferType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->is_host
                ? kLiteRtTensorBufferTypeHostMemory
                : kNvidiaCudaTensorBufferType;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                             LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = reinterpret_cast<TestBuffer*>(buffer)->bytes;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_packed_size = context.get_tensor_buffer_size;
  context.get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_host_memory = [](LiteRtTensorBuffer buffer,
                                             void** host_addr) {
    auto* test_buffer = reinterpret_cast<TestBuffer*>(buffer);
    if (!test_buffer->is_host) {
      return kLiteRtStatusErrorUnsupported;
    }
    *host_addr = test_buffer->host.data();
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        auto* test_buffer = reinterpret_cast<TestBuffer*>(buffer);
        if (test_buffer->is_host) {
          return kLiteRtStatusErrorUnsupported;
        }
        *handle = test_buffer->device_ptr;
        return kLiteRtStatusOk;
      };
  context.has_tensor_buffer_event = [](LiteRtTensorBuffer, bool* has) {
    *has = false;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_event = [](LiteRtTensorBuffer, LiteRtEvent* event) {
    *event = nullptr;
    return kLiteRtStatusOk;
  };
  context.wait_event = [](LiteRtEvent, int64_t) { return kLiteRtStatusOk; };
  return context;
}

LiteRtRankedTensorType TensorType(LiteRtElementType element_type,
                                  std::initializer_list<int32_t> dims) {
  LiteRtRankedTensorType type{};
  type.element_type = element_type;
  type.layout.rank = static_cast<unsigned int>(dims.size());
  std::copy(dims.begin(), dims.end(), type.layout.dimensions);
  return type;
}

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      ADD_FAILURE() << "TensorRT-RTX: " << message;
    }
  }
};

// The process's stderr, where LiteRT logs, while this lives: handed over (and
// printed) by Take, or printed when this goes, as on a failed assertion.
class StderrCapture {
 public:
  StderrCapture() { testing::internal::CaptureStderr(); }
  ~StderrCapture() {
    if (!taken_) Take();
  }
  std::string Take() {
    taken_ = true;
    const std::string log = testing::internal::GetCapturedStderr();
    std::fputs(log.c_str(), stderr);
    return log;
  }

 private:
  bool taken_ = false;
};

// What an invocation's profile says of its uploads: the bytes the host wrote
// that reached the device, the host-to-device copies among them, and the
// bytes, uploads and launches of the kernel that took the place of copies.
struct Uploads {
  long long h2d_bytes = -1;
  long long h2d_copies = -1;
  long long zero_copy_bytes = -1;
  long long zero_copy_entries = -1;
  long long zero_copy_launches = -1;
  // And of what goes the other way: the outputs in host buffers, and the
  // device-to-host copies the invocation enqueued before it synchronized.
  long long host_outputs = -1;
  long long d2h_copies = -1;
};

bool ReadField(const std::string& line, const char* name, long long* value) {
  const std::string key = std::string(" ") + name + "=";
  const size_t at = line.find(key);
  if (at == std::string::npos) return false;
  const char* digits = line.c_str() + at + key.size();
  if (*digits < '0' || *digits > '9') return false;
  *value = std::strtoll(digits, nullptr, 10);
  return true;
}

// The uploads of the last invocation of `function` that `log` profiles.
::testing::AssertionResult LastUploads(const std::string& log,
                                       const std::string& function,
                                       Uploads* uploads) {
  const std::string head =
      "NVIDIA dispatch profile function=" + function + " host_inputs=";
  const size_t at = log.rfind(head);
  if (at == std::string::npos) {
    return ::testing::AssertionFailure()
           << "no invocation profile of " << function;
  }
  const size_t end = log.find('\n', at);
  const std::string line =
      log.substr(at, end == std::string::npos ? std::string::npos : end - at);
  if (!ReadField(line, "h2d_bytes", &uploads->h2d_bytes) ||
      !ReadField(line, "h2d_copies", &uploads->h2d_copies) ||
      !ReadField(line, "zero_copy_bytes", &uploads->zero_copy_bytes) ||
      !ReadField(line, "zero_copy_entries", &uploads->zero_copy_entries) ||
      !ReadField(line, "zero_copy_launches", &uploads->zero_copy_launches) ||
      !ReadField(line, "host_outputs", &uploads->host_outputs) ||
      !ReadField(line, "d2h_copies", &uploads->d2h_copies)) {
    return ::testing::AssertionFailure()
           << "an invocation profile without its uploads: " << line;
  }
  return ::testing::AssertionSuccess();
}

void ExpectUploads(const Uploads& actual, long long h2d_bytes,
                   long long h2d_copies, long long zero_copy_bytes,
                   long long zero_copy_entries, long long zero_copy_launches) {
  EXPECT_EQ(actual.h2d_bytes, h2d_bytes);
  EXPECT_EQ(actual.h2d_copies, h2d_copies);
  EXPECT_EQ(actual.zero_copy_bytes, zero_copy_bytes);
  EXPECT_EQ(actual.zero_copy_entries, zero_copy_entries);
  EXPECT_EQ(actual.zero_copy_launches, zero_copy_launches);
}

// What the engine adds to every value of its input k.
float Bias(size_t k) { return static_cast<float>(k + 1); }

// The first maximum of each of `rows` rows of `vocab` logits: a greedy
// sampler's ids.
std::vector<int32_t> ArgMaxRows(const std::vector<float>& logits, size_t rows,
                                size_t vocab) {
  std::vector<int32_t> ids(rows, 0);
  for (size_t row = 0; row < rows; ++row) {
    const float* begin = logits.data() + row * vocab;
    ids[row] =
        static_cast<int32_t>(std::max_element(begin, begin + vocab) - begin);
  }
  return ids;
}

// The k largest logits of each row, logit descending then index ascending: a
// selector's candidates.
void TopKRows(const std::vector<float>& logits, size_t rows, size_t vocab,
              size_t k, std::vector<int32_t>* ids, std::vector<float>* values) {
  ids->assign(rows * k, -1);
  values->assign(rows * k, 0.0f);
  std::vector<int32_t> order(vocab);
  for (size_t row = 0; row < rows; ++row) {
    const float* row_logits = logits.data() + row * vocab;
    for (size_t i = 0; i < vocab; ++i) order[i] = static_cast<int32_t>(i);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [row_logits](int32_t a, int32_t b) {
                        return row_logits[a] > row_logits[b] ||
                               (row_logits[a] == row_logits[b] && a < b);
                      });
    for (size_t i = 0; i < k; ++i) {
      (*ids)[row * k + i] = order[i];
      (*values)[row * k + i] = row_logits[order[i]];
    }
  }
}

// Whole numbers below 100, of `seed`: with a bias they stay below 128, which
// an engine's activations hold exactly whatever their precision.
std::vector<float> Values(size_t count, uint32_t seed) {
  std::vector<float> values(count);
  uint32_t state = seed * 2654435761u + 97u;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>((state >> 8) % 100u);
  }
  return values;
}

template <typename T>
::testing::AssertionResult Same(const std::vector<T>& actual,
                                const std::vector<T>& expected) {
  if (actual.size() != expected.size()) {
    return ::testing::AssertionFailure()
           << actual.size() << " values for " << expected.size();
  }
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::memcmp(&actual[i], &expected[i], sizeof(T)) != 0 &&
        mismatches++ == 0) {
      first = i;
    }
  }
  if (mismatches == 0) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << mismatches << " of " << actual.size()
         << " values differ, the first at " << first << ": " << +actual[first]
         << " for " << +expected[first];
}

class ZeroCopyUploadDispatchTest : public ::testing::Test {
 protected:
  // A function of the dispatch and what it is bound to. The engine of a sum
  // model has FP32 vectors for inputs and gives input k plus Bias(k) as its
  // output k; `values` are what the host last wrote to each input.
  struct Model {
    std::string name;
    std::vector<size_t> input_bytes;
    std::vector<uint8_t> bytecode;
    LiteRtDispatchInvocationContext context = nullptr;
    std::vector<TestBuffer*> inputs;
    std::vector<TestBuffer*> outputs;
    std::vector<std::vector<float>> values;
  };

  void SetUp() override {
    if (!HasCapableGpu()) {
      GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
    }
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw_interface),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_interface);
    ASSERT_NE(interface_, nullptr);
    LiteRtInterface raw_handlers = nullptr;
    ASSERT_EQ(
        LiteRtDispatchQueryInterface(kLiteRtInterfaceCustomTensorBufferHandlers,
                                     {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                      LITERT_DISPATCH_ABI_VERSION_MINOR,
                                      LITERT_DISPATCH_ABI_VERSION_PATCH},
                                     &raw_handlers),
        kLiteRtStatusOk);
    handlers_ = static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(
        raw_handlers);
    ASSERT_NE(handlers_, nullptr);
    ASSERT_EQ(interface_->device_context_create(&runtime_, nullptr, &device_),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    if (interface_ == nullptr) return;
    for (Model& model : models_) {
      DestroyContext(&model);
    }
    for (TestBuffer& buffer : buffers_) {
      Release(&buffer);
    }
    if (device_ != nullptr) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    if (initialized_) {
      EXPECT_EQ(interface_->initialize(nullptr, nullptr, nullptr),
                kLiteRtStatusOk);
    }
    // Nothing the dispatch enqueued is left, and nothing went wrong on the
    // way.
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  }

  Model* NewModel() {
    models_.emplace_back();
    return &models_.back();
  }

  // A model of the same engine, with nothing bound yet.
  Model* NewModelLike(const Model& other) {
    Model* model = NewModel();
    model->name = other.name;
    model->input_bytes = other.input_bytes;
    model->bytecode = other.bytecode;
    return model;
  }

  // The engine of a sum model with an input of each of `input_bytes`.
  void BuildSum(Model* model, const std::string& name,
                const std::vector<size_t>& input_bytes) {
    model->name = name;
    model->input_bytes = input_bytes;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger_));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(network, nullptr);
    ASSERT_NE(config, nullptr);
    // The weights stay where they are until the engine is built.
    std::vector<std::vector<float>> biases(input_bytes.size());
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    for (size_t k = 0; k < input_bytes.size(); ++k) {
      const size_t elements = input_bytes[k] / sizeof(float);
      ASSERT_EQ(elements * sizeof(float), input_bytes[k]);
      biases[k].assign(elements, Bias(k));
      inputs.push_back("in" + std::to_string(k));
      outputs.push_back("out" + std::to_string(k));
      nvinfer1::Dims dims{};
      dims.nbDims = 1;
      dims.d[0] = static_cast<int32_t>(elements);
      nvinfer1::Weights weights{};
      weights.type = nvinfer1::DataType::kFLOAT;
      weights.values = biases[k].data();
      weights.count = static_cast<int64_t>(elements);
      auto* input = network->addInput(inputs[k].c_str(),
                                      nvinfer1::DataType::kFLOAT, dims);
      auto* constant = network->addConstant(dims, weights);
      ASSERT_NE(input, nullptr);
      ASSERT_NE(constant, nullptr);
      auto* sum = network->addElementWise(*input, *constant->getOutput(0),
                                          nvinfer1::ElementWiseOperation::kSUM);
      ASSERT_NE(sum, nullptr);
      sum->getOutput(0)->setName(outputs[k].c_str());
      network->markOutput(*sum->getOutput(0));
    }
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    ASSERT_NE(serialized, nullptr);
    auto bytecode = PackTensorRtBytecode(
        name, inputs, outputs, serialized->data(), serialized->size());
    ASSERT_TRUE(bytecode) << bytecode.Error().Message();
    model->bytecode = std::move(*bytecode);
  }

  // An engine whose input is the compact bounds [2, 2] of a BOOL attention
  // mask of one row of `cols` keys, which the dispatch makes from the host's
  // mask, and whose output is those bounds as the engine read them.
  void BuildBounds(Model* model, const std::string& name, int32_t cols) {
    model->name = name;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger_));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(network, nullptr);
    ASSERT_NE(config, nullptr);
    const std::string input_name = MaskBoundsInputName("mask", cols);
    const int32_t zeros[4] = {0, 0, 0, 0};
    nvinfer1::Dims dims{};
    dims.nbDims = 2;
    dims.d[0] = 2;
    dims.d[1] = 2;
    nvinfer1::Weights weights{};
    weights.type = nvinfer1::DataType::kINT32;
    weights.values = zeros;
    weights.count = 4;
    auto* input =
        network->addInput(input_name.c_str(), nvinfer1::DataType::kINT32, dims);
    auto* constant = network->addConstant(dims, weights);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(constant, nullptr);
    auto* sum = network->addElementWise(*input, *constant->getOutput(0),
                                        nvinfer1::ElementWiseOperation::kSUM);
    ASSERT_NE(sum, nullptr);
    sum->getOutput(0)->setName("bounds");
    network->markOutput(*sum->getOutput(0));
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    ASSERT_NE(serialized, nullptr);
    auto bytecode = PackTensorRtBytecode(
        name, {input_name}, {"bounds"}, serialized->data(), serialized->size());
    ASSERT_TRUE(bytecode) << bytecode.Error().Message();
    model->bytecode = std::move(*bytecode);
  }

  // A bounds model ready to step: its mask of one row of `cols` keys is in a
  // host buffer, its output on the device.
  void PrepareBounds(Model* model, int32_t cols) {
    model->inputs.push_back(AddHostBuffer(
        TensorType(kLiteRtElementTypeBool, {1, 1, 1, cols}), cols));
    model->outputs.push_back(AddDeviceBuffer(
        TensorType(kLiteRtElementTypeInt32, {2, 2}), 4 * sizeof(int32_t)));
    ASSERT_NE(model->inputs[0]->handle, 0u);
    ASSERT_NE(model->outputs[0]->device_ptr, nullptr);
    ASSERT_NE(model->outputs[0]->handle, 0u);
    ASSERT_NO_FATAL_FAILURE(CreateContext(model));
  }

  // Makes the keys [lo, hi) of a bounds model's mask readable, and no other.
  void SetBoundsMask(Model* model, int32_t lo, int32_t hi) {
    std::vector<uint8_t>& mask = model->inputs[0]->host;
    std::fill(mask.begin(), mask.end(), 0);
    std::fill(mask.begin() + lo, mask.begin() + hi, 1);
  }

  // Whether the engine of a bounds model read the bounds [lo, hi) last.
  bool ReadBounds(const Model& model, int32_t lo, int32_t hi) {
    return Same(Download<int32_t>(model.outputs[0]->device_ptr,
                                  4 * sizeof(int32_t)),
                std::vector<int32_t>{lo, hi, 0, 0});
  }

  // The samplers take the runtime the dispatch was initialized with:
  // TearDown takes it back.
  void InitializeForSamplers() {
    runtime_.get_environment_options = [](LiteRtEnvironment,
                                          LiteRtEnvironmentOptions*) {
      return kLiteRtStatusErrorNotFound;
    };
    ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    initialized_ = true;
  }

  // The engine of a logits model: FP32 [1, rows, vocab] in, and the same
  // plus Bias(0) out, as a decode step's logits are to its samplers.
  void BuildLogits(Model* model, const std::string& name, int32_t rows,
                   int32_t vocab) {
    model->name = name;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(vocab);
    model->input_bytes = {total * sizeof(float)};
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger_));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(network, nullptr);
    ASSERT_NE(config, nullptr);
    const std::vector<float> bias(total, Bias(0));
    nvinfer1::Dims dims{};
    dims.nbDims = 3;
    dims.d[0] = 1;
    dims.d[1] = rows;
    dims.d[2] = vocab;
    nvinfer1::Weights weights{};
    weights.type = nvinfer1::DataType::kFLOAT;
    weights.values = bias.data();
    weights.count = static_cast<int64_t>(total);
    auto* input = network->addInput("input", nvinfer1::DataType::kFLOAT, dims);
    auto* constant = network->addConstant(dims, weights);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(constant, nullptr);
    auto* sum = network->addElementWise(*input, *constant->getOutput(0),
                                        nvinfer1::ElementWiseOperation::kSUM);
    ASSERT_NE(sum, nullptr);
    sum->getOutput(0)->setName("output");
    network->markOutput(*sum->getOutput(0));
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    ASSERT_NE(serialized, nullptr);
    auto bytecode = PackTensorRtBytecode(
        name, {"input"}, {"output"}, serialized->data(), serialized->size());
    ASSERT_TRUE(bytecode) << bytecode.Error().Message();
    model->bytecode = std::move(*bytecode);
  }

  // A logits model ready to step: its input and its output are CUDA tensor
  // buffers of the dispatch, typed [1, rows, vocab] as a sampler takes them.
  void PrepareLogits(Model* model, int32_t rows, int32_t vocab) {
    const LiteRtRankedTensorType type =
        TensorType(kLiteRtElementTypeFloat32, {1, rows, vocab});
    const size_t bytes = model->input_bytes[0];
    for (std::vector<TestBuffer*>* buffers :
         {&model->inputs, &model->outputs}) {
      TestBuffer* buffer = CreateCudaTensorBuffer(type, bytes);
      ASSERT_NE(buffer->info, nullptr);
      Register(buffer);
      ASSERT_NE(buffer->handle, 0u);
      buffers->push_back(buffer);
    }
    model->values.assign(1, {});
    ASSERT_NO_FATAL_FAILURE(CreateContext(model));
  }

  // The logits of a logits model's last step, as the engine wrote them.
  std::vector<float> Logits(const Model& model) {
    std::vector<float> logits = model.values[0];
    for (float& value : logits) value += Bias(0);
    return logits;
  }

  void Register(TestBuffer* buffer) {
    EXPECT_EQ(interface_->register_tensor_buffer(device_, buffer->buffer(),
                                                 &buffer->handle),
              kLiteRtStatusOk);
  }

  // A CUDA tensor buffer of the dispatch, not registered: a host copy of its
  // own comes with its first lock.
  TestBuffer* CreateCudaTensorBuffer(const LiteRtRankedTensorType& type,
                                     size_t bytes) {
    buffers_.emplace_back();
    TestBuffer* buffer = &buffers_.back();
    buffer->type = type;
    buffer->bytes = bytes;
    EXPECT_EQ(handlers_->create_func(nullptr, nullptr, &buffer->type,
                                     kNvidiaCudaTensorBufferType, bytes, bytes,
                                     &buffer->info),
              kLiteRtStatusOk);
    if (buffer->info != nullptr) {
      buffer->device_ptr = buffer->info->memory_handle;
    }
    return buffer;
  }

  // A CUDA tensor buffer of the dispatch over `bytes` of device memory that
  // another one owns, not registered.
  TestBuffer* ImportCudaTensorBuffer(const LiteRtRankedTensorType& type,
                                     void* device_ptr, size_t bytes) {
    buffers_.emplace_back();
    TestBuffer* buffer = &buffers_.back();
    buffer->type = type;
    buffer->bytes = bytes;
    EXPECT_EQ(handlers_->import_func(nullptr, nullptr, &buffer->type,
                                     kNvidiaCudaTensorBufferType, device_ptr,
                                     bytes, bytes, &buffer->info),
              kLiteRtStatusOk);
    buffer->device_ptr = device_ptr;
    return buffer;
  }

  // A registered host buffer.
  TestBuffer* AddHostBuffer(const LiteRtRankedTensorType& type, size_t bytes) {
    buffers_.emplace_back();
    TestBuffer* buffer = &buffers_.back();
    buffer->is_host = true;
    buffer->type = type;
    buffer->bytes = bytes;
    buffer->host.assign(bytes, 0);
    Register(buffer);
    return buffer;
  }

  // Registered device memory of the test's own.
  TestBuffer* AddDeviceBuffer(const LiteRtRankedTensorType& type,
                              size_t bytes) {
    buffers_.emplace_back();
    TestBuffer* buffer = &buffers_.back();
    buffer->type = type;
    buffer->bytes = bytes;
    EXPECT_EQ(cudaMalloc(&buffer->device_ptr, bytes), cudaSuccess);
    buffer->owns_device_ptr = true;
    EXPECT_EQ(cudaMemset(buffer->device_ptr, 0, bytes), cudaSuccess);
    Register(buffer);
    return buffer;
  }

  // Frees a CUDA tensor buffer of the dispatch, its host copy with it.
  void DestroyCudaTensorBuffer(TestBuffer* buffer) {
    if (buffer->info == nullptr) return;
    EXPECT_EQ(handlers_->destroy_func(buffer->info), kLiteRtStatusOk);
    buffer->info = nullptr;
    buffer->device_ptr = nullptr;
  }

  // Unregisters the buffer and frees what it has.
  void Release(TestBuffer* buffer) {
    if (buffer->handle != 0) {
      EXPECT_EQ(interface_->unregister_tensor_buffer(device_, buffer->handle),
                kLiteRtStatusOk);
      buffer->handle = 0;
    }
    DestroyCudaTensorBuffer(buffer);
    if (buffer->owns_device_ptr && buffer->device_ptr != nullptr) {
      EXPECT_EQ(cudaFree(buffer->device_ptr), cudaSuccess);
    }
    buffer->owns_device_ptr = false;
    buffer->device_ptr = nullptr;
  }

  // The buffers of a sum model: its inputs as CUDA tensor buffers of the
  // dispatch, or as host buffers, and its outputs in device memory of the
  // test's own.
  void CreateBuffers(Model* model, bool host_inputs = false) {
    for (const size_t bytes : model->input_bytes) {
      const LiteRtRankedTensorType type =
          TensorType(kLiteRtElementTypeFloat32,
                     {static_cast<int32_t>(bytes / sizeof(float))});
      TestBuffer* input = nullptr;
      if (host_inputs) {
        input = AddHostBuffer(type, bytes);
      } else {
        input = CreateCudaTensorBuffer(type, bytes);
        ASSERT_NE(input->info, nullptr);
        Register(input);
      }
      model->inputs.push_back(input);
      ASSERT_NE(input->handle, 0u);
      TestBuffer* output = AddDeviceBuffer(type, bytes);
      model->outputs.push_back(output);
      ASSERT_NE(output->device_ptr, nullptr);
      ASSERT_NE(output->handle, 0u);
    }
    model->values.assign(model->inputs.size(), {});
  }

  // A context of the model's function, with its buffers attached.
  void CreateContext(Model* model) {
    LiteRtMemBuffer bytecode{};
    bytecode.fd = -1;
    bytecode.base_addr = model->bytecode.data();
    bytecode.size = model->bytecode.size();
    ASSERT_EQ(
        interface_->invocation_context_create(
            &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel, &bytecode,
            model->name.c_str(), static_cast<int>(model->inputs.size()),
            static_cast<int>(model->outputs.size()), &model->context),
        kLiteRtStatusOk);
    for (size_t k = 0; k < model->inputs.size(); ++k) {
      ASSERT_EQ(interface_->attach_input(model->context, static_cast<int>(k),
                                         model->inputs[k]->handle),
                kLiteRtStatusOk);
    }
    for (size_t k = 0; k < model->outputs.size(); ++k) {
      ASSERT_EQ(interface_->attach_output(model->context, static_cast<int>(k),
                                          model->outputs[k]->handle),
                kLiteRtStatusOk);
    }
  }

  void DestroyContext(Model* model) {
    if (model->context == nullptr) return;
    EXPECT_EQ(interface_->invocation_context_destroy(model->context),
              kLiteRtStatusOk);
    model->context = nullptr;
  }

  // A sum model ready to step.
  void Prepare(Model* model, bool host_inputs = false) {
    ASSERT_NO_FATAL_FAILURE(CreateBuffers(model, host_inputs));
    ASSERT_NO_FATAL_FAILURE(CreateContext(model));
  }

  // The host writes `bytes` to the buffer: through a write lock of a CUDA
  // tensor buffer, or in place into a host buffer.
  void WriteBytes(TestBuffer* buffer, const void* bytes, size_t count) {
    if (buffer->is_host) {
      std::memcpy(buffer->host.data(), bytes, count);
      return;
    }
    void* host = nullptr;
    ASSERT_EQ(handlers_->lock_func(buffer->info,
                                   kLiteRtTensorBufferLockModeWrite, &host),
              kLiteRtStatusOk);
    ASSERT_NE(host, nullptr);
    std::memcpy(host, bytes, count);
    ASSERT_EQ(handlers_->unlock_func(buffer->info), kLiteRtStatusOk);
  }

  // What the host reads of a CUDA tensor buffer through a read lock.
  std::vector<uint8_t> ReadLocked(TestBuffer* buffer) {
    std::vector<uint8_t> bytes(buffer->bytes, 0);
    void* host = nullptr;
    EXPECT_EQ(handlers_->lock_func(buffer->info,
                                   kLiteRtTensorBufferLockModeRead, &host),
              kLiteRtStatusOk);
    if (host == nullptr) {
      ADD_FAILURE() << "a read lock without host memory";
      return bytes;
    }
    std::memcpy(bytes.data(), host, bytes.size());
    EXPECT_EQ(handlers_->unlock_func(buffer->info), kLiteRtStatusOk);
    return bytes;
  }

  // What the device holds at `device_ptr`.
  template <typename T>
  std::vector<T> Download(const void* device_ptr, size_t bytes) {
    std::vector<T> values(bytes / sizeof(T));
    EXPECT_EQ(
        cudaMemcpy(values.data(), device_ptr, bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    return values;
  }

  // The host writes new values, of `seed`, to input k of a sum model.
  void Write(Model* model, size_t k, uint32_t seed) {
    TestBuffer* input = model->inputs[k];
    model->values[k] = Values(input->bytes / sizeof(float),
                              seed * 16u + static_cast<uint32_t>(k));
    ASSERT_NO_FATAL_FAILURE(
        WriteBytes(input, model->values[k].data(), input->bytes));
  }

  // An error that a runtime call of this thread left pending: an allocation
  // without a pointer for its result, whose status nobody clears.
  void LeaveAnErrorPending() {
    ASSERT_EQ(cudaMalloc(nullptr, 16), cudaErrorInvalidValue);
    ASSERT_EQ(cudaPeekAtLastError(), cudaErrorInvalidValue);
  }

  // Invokes the model's function: it succeeds, and `uploads` are what its
  // profile says. With `pending_error`, the thread has an error pending when
  // the function is invoked.
  void Invoke(Model* model, Uploads* uploads, bool pending_error = false) {
    if (pending_error) {
      ASSERT_NO_FATAL_FAILURE(LeaveAnErrorPending());
    }
    StderrCapture capture;
    const LiteRtStatus status = interface_->invoke(model->context);
    const std::string log = capture.Take();
    ASSERT_EQ(status, kLiteRtStatusOk);
    ASSERT_TRUE(LastUploads(log, model->name, uploads));
  }

  // Every output of a sum model is its input, as the host last wrote it,
  // plus the bias: exactly.
  void ExpectOutputs(Model* model) {
    for (size_t k = 0; k < model->outputs.size(); ++k) {
      SCOPED_TRACE(::testing::Message() << "output " << k);
      std::vector<float> expected = model->values[k];
      for (float& value : expected) value += Bias(k);
      EXPECT_TRUE(Same(Download<float>(model->outputs[k]->device_ptr,
                                       model->outputs[k]->bytes),
                       expected));
    }
  }

  // A step of a sum model: the host writes new values, of `seed`, to the
  // inputs `written`, the function is invoked, and every output is exact.
  void Step(Model* model, const std::vector<size_t>& written, uint32_t seed,
            Uploads* uploads, bool pending_error = false) {
    for (const size_t k : written) {
      ASSERT_NO_FATAL_FAILURE(Write(model, k, seed));
    }
    ASSERT_NO_FATAL_FAILURE(Invoke(model, uploads, pending_error));
    ExpectOutputs(model);
  }

  // A step that writes every input.
  void StepAll(Model* model, uint32_t seed, Uploads* uploads,
               bool pending_error = false) {
    std::vector<size_t> all(model->inputs.size());
    for (size_t k = 0; k < all.size(); ++k) all[k] = k;
    ASSERT_NO_FATAL_FAILURE(Step(model, all, seed, uploads, pending_error));
  }

  // What the tests do not vary is pinned: an engine per context, CUDA
  // buffers at the boundaries, host writes uploaded by the invocation that
  // reads them from page-locked host copies, no runtime cache on disk, and
  // the zero-copy upload as it is by default (unset).
  ScopedEnvironment lazy_{"LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0"};
  ScopedEnvironment host_io_{"LITERT_NVIDIA_DISPATCH_PREFER_HOST_IO", "0"};
  ScopedEnvironment deferred_{"LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1"};
  ScopedEnvironment pinned_{"LITERT_NVIDIA_DISPATCH_PINNED_HOST_STAGING", "1"};
  ScopedEnvironment cache_{"LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR", ""};
  ScopedEnvironment other_cache_{"LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR",
                                 ""};
  ScopedEnvironment profile_{"LITERT_NVIDIA_DISPATCH_PROFILE", "1"};
  ScopedEnvironment zero_copy_{kZeroCopyUpload, nullptr};
  // The host memory the device maps for it is page-locked: not turned off.
  ScopedEnvironment upload_buffers_{kPinnedUploadBuffers, nullptr};
  // And for the results that go back: outputs the host has read are
  // prefetched, and an invocation runs the argmax its sampler reads.
  ScopedEnvironment prefetch_{"LITERT_NVIDIA_DISPATCH_PREFETCH_OUTPUTS", "1"};
  ScopedEnvironment fused_sampling_{"LITERT_NVIDIA_DISPATCH_FUSED_SAMPLING",
                                    "1"};
  TestLogger logger_;
  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  const LiteRtCustomTensorBufferHandlersDef_V1* handlers_ = nullptr;
  LiteRtDispatchDeviceContext device_ = nullptr;
  // The test initialized the dispatch with runtime_ (InitializeForSamplers).
  bool initialized_ = false;
  // Stable addresses: the dispatch keeps the buffers' pointers, and a context
  // its bytecode.
  std::deque<TestBuffer> buffers_;
  std::deque<Model> models_;
};

// The inputs of the first tests: 4, 28, 8,192 and 65,536 bytes, 73,760 in
// all.
const std::vector<size_t>& SmallInputs() {
  static const auto* const inputs = new std::vector<size_t>{4, 28, 8192, 65536};
  return *inputs;
}

// D1.
TEST_F(ZeroCopyUploadDispatchTest, UploadsWhatTheHostWroteInOneLaunch) {
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(model, "written", SmallInputs()));
  ASSERT_NO_FATAL_FAILURE(Prepare(model));
  Uploads uploads;
  {
    SCOPED_TRACE("every input written");
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 1, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
  {
    SCOPED_TRACE("two inputs written");
    ASSERT_NO_FATAL_FAILURE(Step(model, {0, 2}, 2, &uploads));
    ExpectUploads(uploads, 8196, 0, 8196, 2, 1);
  }
  {
    SCOPED_TRACE("nothing written");
    ASSERT_NO_FATAL_FAILURE(Step(model, {}, 3, &uploads));
    ExpectUploads(uploads, 0, 0, 0, 0, 0);
  }
  for (uint32_t step = 0; step < 8; ++step) {
    SCOPED_TRACE(::testing::Message() << "rewriting step " << step);
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 10 + step, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
}

// D2: "0" makes every upload the copy it was, and a buffer keeps the host
// memory its first lock gave it.
TEST_F(ZeroCopyUploadDispatchTest,
       TheSwitchOffCopiesAndBuffersKeepTheirMemory) {
  Model* off = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(off, "switched", SmallInputs()));
  Uploads uploads;
  {
    ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
    ASSERT_NO_FATAL_FAILURE(Prepare(off));
    {
      SCOPED_TRACE("off from the first lock");
      ASSERT_NO_FATAL_FAILURE(StepAll(off, 1, &uploads));
      ExpectUploads(uploads, 73760, 4, 0, 0, 0);
    }
    {
      SCOPED_TRACE("off, a second step");
      ASSERT_NO_FATAL_FAILURE(Step(off, {1, 3}, 2, &uploads));
      ExpectUploads(uploads, 65564, 2, 0, 0, 0);
    }
  }
  {
    // Their host copies are not memory the device maps: still copies.
    SCOPED_TRACE("on, with buffers first locked while off");
    ASSERT_NO_FATAL_FAILURE(StepAll(off, 3, &uploads));
    ExpectUploads(uploads, 73760, 4, 0, 0, 0);
  }

  Model* on = NewModelLike(*off);
  ASSERT_NO_FATAL_FAILURE(Prepare(on));
  // The first locks, with the switch on.
  for (size_t k = 0; k < on->inputs.size(); ++k) {
    ASSERT_NO_FATAL_FAILURE(Write(on, k, 4));
  }
  {
    ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
    SCOPED_TRACE("off at the invocation, with buffers first locked while on");
    ASSERT_NO_FATAL_FAILURE(Step(on, {}, 4, &uploads));
    ExpectUploads(uploads, 73760, 4, 0, 0, 0);
    ASSERT_NO_FATAL_FAILURE(StepAll(on, 5, &uploads));
    ExpectUploads(uploads, 73760, 4, 0, 0, 0);
  }
  {
    SCOPED_TRACE("on again");
    ASSERT_NO_FATAL_FAILURE(StepAll(on, 6, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
}

// D3 (a): an input of one byte more than the kernel takes is copied, and
// one of exactly as many is not.
TEST_F(ZeroCopyUploadDispatchTest, AnInputOverTheEntryCapIsCopied) {
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(
      BuildSum(model, "entry_cap", {4, 28, 8192, 262144, 262148}));
  ASSERT_NO_FATAL_FAILURE(Prepare(model));
  Uploads uploads;
  for (uint32_t step = 0; step < 3; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 1 + step, &uploads));
    ExpectUploads(uploads, 532516, 1, 270368, 4, 1);
  }
}

// D3 (b): what would take an invocation over its budget is copied.
TEST_F(ZeroCopyUploadDispatchTest, AnInputOverTheInvocationBudgetIsCopied) {
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(model, "budget", {204800, 102400, 102400}));
  ASSERT_NO_FATAL_FAILURE(Prepare(model));
  Uploads uploads;
  for (uint32_t step = 0; step < 3; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 1 + step, &uploads));
    ExpectUploads(uploads, 409600, 1, 307200, 2, 1);
  }
  {
    // The budget is an invocation's: the last input alone fits it.
    SCOPED_TRACE("the last input alone");
    ASSERT_NO_FATAL_FAILURE(Step(model, {2}, 9, &uploads));
    ExpectUploads(uploads, 102400, 0, 102400, 1, 1);
  }
}

// D4: inputs in host buffers go through staging that the first invocation
// sizes.
TEST_F(ZeroCopyUploadDispatchTest,
       HostBuffersAreStagedFromTheSecondInvocation) {
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(model, "host", {4, 28, 8192}));
  ASSERT_NO_FATAL_FAILURE(Prepare(model, /*host_inputs=*/true));
  Uploads uploads;
  {
    SCOPED_TRACE("the first invocation");
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 1, &uploads));
    ExpectUploads(uploads, 8224, 3, 0, 0, 0);
  }
  for (uint32_t invocation = 2; invocation <= 5; ++invocation) {
    SCOPED_TRACE(::testing::Message() << "invocation " << invocation);
    ASSERT_NO_FATAL_FAILURE(StepAll(model, invocation, &uploads));
    ExpectUploads(uploads, 8224, 0, 8224, 3, 1);
  }
  {
    // A host buffer is uploaded whether or not the host wrote it.
    SCOPED_TRACE("nothing written");
    ASSERT_NO_FATAL_FAILURE(Step(model, {}, 6, &uploads));
    ExpectUploads(uploads, 8224, 0, 8224, 3, 1);
  }

  ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
  Model* off = NewModelLike(*model);
  ASSERT_NO_FATAL_FAILURE(Prepare(off, /*host_inputs=*/true));
  for (uint32_t invocation = 1; invocation <= 4; ++invocation) {
    SCOPED_TRACE(::testing::Message() << "off, invocation " << invocation);
    ASSERT_NO_FATAL_FAILURE(StepAll(off, 10 + invocation, &uploads));
    ExpectUploads(uploads, 8224, 3, 0, 0, 0);
  }
  {
    // The context that staged copies as well.
    SCOPED_TRACE("off, the context that staged");
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 20, &uploads));
    ExpectUploads(uploads, 8224, 3, 0, 0, 0);
  }
}

// D5: the compact bounds of a host mask, and the mask itself when it has no
// bounds.
TEST_F(ZeroCopyUploadDispatchTest, MaskBoundsAndTheirFallbackGoByTheKernel) {
  constexpr int32_t kCols = 4096;
  constexpr size_t kBoundsBytes = 4 * sizeof(int32_t);
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildBounds(model, "bounds", kCols));

  const auto prepare = [&](Model* bound) {
    bound->inputs.push_back(AddHostBuffer(
        TensorType(kLiteRtElementTypeBool, {1, 1, 1, kCols}), kCols));
    bound->outputs.push_back(AddDeviceBuffer(
        TensorType(kLiteRtElementTypeInt32, {2, 2}), kBoundsBytes));
    ASSERT_NE(bound->inputs[0]->handle, 0u);
    ASSERT_NE(bound->outputs[0]->device_ptr, nullptr);
    ASSERT_NE(bound->outputs[0]->handle, 0u);
    ASSERT_NO_FATAL_FAILURE(CreateContext(bound));
  };
  // Keys [lo, hi) of the mask's one row are readable.
  const auto contiguous = [&](Model* bound, int32_t lo, int32_t hi,
                              Uploads* uploads) {
    std::vector<uint8_t>& mask = bound->inputs[0]->host;
    std::fill(mask.begin(), mask.end(), 0);
    std::fill(mask.begin() + lo, mask.begin() + hi, 1);
    ASSERT_NO_FATAL_FAILURE(Invoke(bound, uploads));
    EXPECT_TRUE(
        Same(Download<int32_t>(bound->outputs[0]->device_ptr, kBoundsBytes),
             std::vector<int32_t>{lo, hi, 0, 0}));
  };
  // Two runs of readable keys have no bounds: the engine is given the device
  // address of the whole mask in the trailing pair.
  const auto disjoint = [&](Model* bound, int32_t gap, Uploads* uploads) {
    std::vector<uint8_t>& mask = bound->inputs[0]->host;
    std::fill(mask.begin(), mask.end(), 0);
    std::fill(mask.begin() + 3, mask.begin() + gap, 1);
    std::fill(mask.begin() + gap + 5, mask.begin() + kCols - 7, 1);
    ASSERT_NO_FATAL_FAILURE(Invoke(bound, uploads));
    const std::vector<int32_t> bounds =
        Download<int32_t>(bound->outputs[0]->device_ptr, kBoundsBytes);
    ASSERT_EQ(bounds.size(), 4u);
    const void* device_mask = reinterpret_cast<const void*>(
        static_cast<uintptr_t>(UnpackMaskBoundsFallbackPtr(&bounds[2])));
    ASSERT_NE(device_mask, nullptr);
    EXPECT_TRUE(Same(Download<uint8_t>(device_mask, kCols), mask));
  };

  ASSERT_NO_FATAL_FAILURE(prepare(model));
  Uploads uploads;
  {
    SCOPED_TRACE("contiguous, the first invocation");
    ASSERT_NO_FATAL_FAILURE(contiguous(model, 100, 1000, &uploads));
    ExpectUploads(uploads, 16, 0, 16, 1, 1);
  }
  {
    SCOPED_TRACE("contiguous, other bounds");
    ASSERT_NO_FATAL_FAILURE(contiguous(model, 5, 4000, &uploads));
    ExpectUploads(uploads, 16, 0, 16, 1, 1);
  }
  {
    // The mask is in a host buffer: staged once an invocation sized the
    // staging.
    SCOPED_TRACE("disjoint, the first such invocation");
    ASSERT_NO_FATAL_FAILURE(disjoint(model, 900, &uploads));
    ExpectUploads(uploads, 4112, 1, 16, 1, 1);
  }
  {
    SCOPED_TRACE("disjoint, the second such invocation");
    ASSERT_NO_FATAL_FAILURE(disjoint(model, 2000, &uploads));
    ExpectUploads(uploads, 4112, 0, 4112, 2, 1);
  }
  {
    SCOPED_TRACE("contiguous again");
    ASSERT_NO_FATAL_FAILURE(contiguous(model, 1, 2, &uploads));
    ExpectUploads(uploads, 16, 0, 16, 1, 1);
  }
  {
    SCOPED_TRACE("no readable key");
    ASSERT_NO_FATAL_FAILURE(contiguous(model, 0, 0, &uploads));
    ExpectUploads(uploads, 16, 0, 16, 1, 1);
  }

  ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
  Model* off = NewModelLike(*model);
  ASSERT_NO_FATAL_FAILURE(prepare(off));
  {
    SCOPED_TRACE("off, contiguous");
    ASSERT_NO_FATAL_FAILURE(contiguous(off, 100, 1000, &uploads));
    ExpectUploads(uploads, 16, 1, 0, 0, 0);
  }
  for (const int32_t gap : {900, 2000}) {
    SCOPED_TRACE(::testing::Message() << "off, disjoint at " << gap);
    ASSERT_NO_FATAL_FAILURE(disjoint(off, gap, &uploads));
    ExpectUploads(uploads, 4112, 2, 0, 0, 0);
  }
}

// D5 (b): the host's side of a bounds slot in pageable memory, as it is where
// the driver gives out no page-locked memory for it, memory the device maps
// included. No kernel reads pageable memory, so the bounds are copied with
// the switch on as off, and the engine reads the bounds that the host's mask
// has. The context says so when it lets go of the slot.
TEST_F(ZeroCopyUploadDispatchTest, APageableBoundsSlotIsCopied) {
  constexpr int32_t kCols = 4096;
  constexpr int32_t kBounds[][2] = {{100, 1000}, {5, 4000}, {1, 2}, {0, 0}};
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildBounds(built, "pageable_bounds", kCols));
  ScopedEnvironment pageable(kPinnedUploadBuffers, "0");
  for (const bool on : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "switch " << (on ? "on" : "off"));
    ScopedEnvironment zero_copy(kZeroCopyUpload, on ? "1" : "0");
    Model* model = NewModelLike(*built);
    ASSERT_NO_FATAL_FAILURE(PrepareBounds(model, kCols));
    for (const auto& bounds : kBounds) {
      SCOPED_TRACE(::testing::Message() << bounds[0] << " to " << bounds[1]);
      Uploads uploads;
      SetBoundsMask(model, bounds[0], bounds[1]);
      ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
      EXPECT_TRUE(ReadBounds(*model, bounds[0], bounds[1]));
      ExpectUploads(uploads, 16, 1, 0, 0, 0);
    }
    StderrCapture capture;
    DestroyContext(model);
    const std::string log = capture.Take();
    EXPECT_NE(log.find(kPageableBoundsSlots), std::string::npos) << log;
    Release(model->inputs[0]);
    Release(model->outputs[0]);
  }
}

// D5 (c): a driver that refuses page-locked memory for the host's side of a
// bounds slot, with either status a refusal comes with. The slot is pageable
// memory, the engine reads the right bounds, the error of the refusal is not
// left behind, and the driver is not asked again.
TEST_F(ZeroCopyUploadDispatchTest, APageLockRefusalLeavesABoundsSlotPageable) {
  constexpr int32_t kCols = 4096;
  constexpr int32_t kBounds[][2] = {{100, 1000}, {5, 4000}};
  // With the switch off the slot is page-locked memory that the device does
  // not map: the driver is asked for it through the call this test answers.
  ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
  ScopedEnvironment page_locked(kPinnedUploadBuffers, "1");
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildBounds(built, "refused_bounds", kCols));
  for (const int status :
       {kCudaErrorMemoryAllocation, kCudaErrorAlreadyMapped}) {
    SCOPED_TRACE(::testing::Message() << "status=" << status);
    Model* model = NewModelLike(*built);
    ASSERT_NO_FATAL_FAILURE(PrepareBounds(model, kCols));
    ScopedPageLockAnswers driver(status);
    for (const auto& bounds : kBounds) {
      SCOPED_TRACE(::testing::Message() << bounds[0] << " to " << bounds[1]);
      Uploads uploads;
      SetBoundsMask(model, bounds[0], bounds[1]);
      ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
      EXPECT_TRUE(ReadBounds(*model, bounds[0], bounds[1]));
      ExpectUploads(uploads, 16, 1, 0, 0, 0);
    }
    // The refusal left its error behind, and the invocation took it away.
    EXPECT_TRUE(driver.left_error());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    // Asked once: the slot is the invocations' only host buffer of the kind.
    EXPECT_EQ(driver.requests(), 1);
    EXPECT_TRUE(PinnedUploadBuffersRefused().load());
    StderrCapture capture;
    DestroyContext(model);
    const std::string log = capture.Take();
    EXPECT_NE(log.find(kPageableBoundsSlots), std::string::npos) << log;
    Release(model->inputs[0]);
    Release(model->outputs[0]);
  }
}

// D5 (d): any other error of cudaMallocHost for a bounds slot fails the
// invocation and is not taken for a refusal: nothing is remembered, and the
// invocation after it asks the driver, is given page-locked memory and
// succeeds.
TEST_F(ZeroCopyUploadDispatchTest,
       AnotherPageLockErrorFailsTheInvocationAndIsNotRemembered) {
  constexpr int32_t kCols = 4096;
  ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
  ScopedEnvironment page_locked(kPinnedUploadBuffers, "1");
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildBounds(model, "failed_bounds", kCols));
  ASSERT_NO_FATAL_FAILURE(PrepareBounds(model, kCols));
  ScopedPageLockAnswers driver(static_cast<int>(cudaErrorInvalidValue));
  SetBoundsMask(model, 100, 1000);
  {
    StderrCapture capture;
    EXPECT_EQ(interface_->invoke(model->context),
              kLiteRtStatusErrorRuntimeFailure);
    // Nothing was on the stream yet: there was nothing to wait for.
    const std::string log = capture.Take();
    EXPECT_EQ(log.find(kWaitedForItsStream), std::string::npos) << log;
  }
  EXPECT_EQ(driver.requests(), 1);
  EXPECT_FALSE(PinnedUploadBuffersRefused().load());
  // The error the failing call left behind is this test's to take away.
  static_cast<void>(cudaGetLastError());

  driver.AskTheDriver();
  Uploads uploads;
  ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
  EXPECT_TRUE(ReadBounds(*model, 100, 1000));
  ExpectUploads(uploads, 16, 1, 0, 0, 0);
  EXPECT_EQ(driver.requests(), 1);
  EXPECT_EQ(driver.driver_failures(), 0);
  EXPECT_FALSE(PinnedUploadBuffersRefused().load());
  StderrCapture capture;
  DestroyContext(model);
  const std::string log = capture.Take();
  EXPECT_EQ(log.find(kPageableBoundsSlots), std::string::npos) << log;
}

// D6: a buffer and a view into it, both written by the host. Their uploads
// write the same device bytes, so they go in two launches, in the order of
// the copies they replace: what the device, the engine and the host then see
// is what the copies leave.
TEST_F(ZeroCopyUploadDispatchTest,
       AliasedBuffersUploadInTheOrderOfTheirCopies) {
  constexpr size_t kParentBytes = 1024;
  constexpr size_t kViewOffset = 256;
  constexpr size_t kViewBytes = 256;
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(built, "aliased", {kParentBytes}));
  const std::vector<float> parent_values = Values(kParentBytes / 4, 61);
  const std::vector<float> view_values = Values(kViewBytes / 4, 62);

  struct Seen {
    std::vector<uint8_t> device;
    std::vector<float> output;
    std::vector<uint8_t> parent_lock;
    std::vector<uint8_t> view_lock;
  };
  const auto run = [&](Seen* seen, Uploads* uploads) {
    Model* model = NewModelLike(*built);
    ASSERT_NO_FATAL_FAILURE(Prepare(model));
    TestBuffer* parent = model->inputs[0];
    TestBuffer* view = ImportCudaTensorBuffer(
        TensorType(kLiteRtElementTypeFloat32,
                   {static_cast<int32_t>(kViewBytes / 4)}),
        static_cast<char*>(parent->device_ptr) + kViewOffset, kViewBytes);
    ASSERT_NE(view->info, nullptr);
    ASSERT_NO_FATAL_FAILURE(
        WriteBytes(parent, parent_values.data(), kParentBytes));
    ASSERT_NO_FATAL_FAILURE(WriteBytes(view, view_values.data(), kViewBytes));
    ASSERT_NO_FATAL_FAILURE(Invoke(model, uploads));
    seen->device = Download<uint8_t>(parent->device_ptr, kParentBytes);
    seen->output = Download<float>(model->outputs[0]->device_ptr, kParentBytes);
    seen->parent_lock = ReadLocked(parent);
    seen->view_lock = ReadLocked(view);
    // The view goes before the memory it views.
    DestroyContext(model);
    Release(view);
    Release(parent);
  };

  Seen copied;
  Uploads uploads;
  {
    ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
    SCOPED_TRACE("off");
    ASSERT_NO_FATAL_FAILURE(run(&copied, &uploads));
    ExpectUploads(uploads, 1280, 2, 0, 0, 0);
  }
  Seen launched;
  {
    SCOPED_TRACE("on");
    ASSERT_NO_FATAL_FAILURE(run(&launched, &uploads));
    ExpectUploads(uploads, 1280, 0, 1280, 2, 2);
  }
  EXPECT_TRUE(Same(launched.device, copied.device));
  EXPECT_TRUE(Same(launched.output, copied.output));
  EXPECT_TRUE(Same(launched.parent_lock, copied.parent_lock));
  EXPECT_TRUE(Same(launched.view_lock, copied.view_lock));

  // Outside the view the device holds what the host wrote to the parent,
  // inside it one of the two writes whole, and the engine read just that.
  ASSERT_EQ(launched.device.size(), kParentBytes);
  std::vector<uint8_t> parent_bytes(kParentBytes);
  std::memcpy(parent_bytes.data(), parent_values.data(), kParentBytes);
  std::vector<uint8_t> with_view = parent_bytes;
  std::memcpy(with_view.data() + kViewOffset, view_values.data(), kViewBytes);
  EXPECT_TRUE(launched.device == parent_bytes || launched.device == with_view);
  std::vector<float> expected(kParentBytes / 4);
  std::memcpy(expected.data(), launched.device.data(), kParentBytes);
  for (float& value : expected) value += Bias(0);
  EXPECT_TRUE(Same(launched.output, expected));
}

// D7: host copies that are not page-locked are copied, as they were.
TEST_F(ZeroCopyUploadDispatchTest, PageableHostCopiesAreCopied) {
  ScopedEnvironment pageable("LITERT_NVIDIA_DISPATCH_PINNED_HOST_STAGING", "0");
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(model, "pageable", SmallInputs()));
  ASSERT_NO_FATAL_FAILURE(Prepare(model));
  Uploads uploads;
  for (uint32_t step = 0; step < 2; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 1 + step, &uploads));
    ExpectUploads(uploads, 73760, 4, 0, 0, 0);
  }
}

// D8: an invocation that fails after it launched its uploads has waited for
// them when it returns: the host copies the kernel read can be freed at
// once.
TEST_F(ZeroCopyUploadDispatchTest, AFailedInvocationLeavesNoUploadBehind) {
  Model* failing = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(failing, "failing", SmallInputs()));
  ASSERT_NO_FATAL_FAILURE(Prepare(failing));
  Uploads uploads;
  {
    SCOPED_TRACE("before the failure");
    ASSERT_NO_FATAL_FAILURE(StepAll(failing, 1, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
  ASSERT_EQ(interface_->detach_output(failing->context, 0,
                                      failing->outputs[0]->handle),
            kLiteRtStatusOk);
  for (size_t k = 0; k < failing->inputs.size(); ++k) {
    ASSERT_NO_FATAL_FAILURE(Write(failing, k, 2));
  }
  {
    // Not captured for its profile: it has none.
    StderrCapture capture;
    EXPECT_NE(interface_->invoke(failing->context), kLiteRtStatusOk);
  }
  for (TestBuffer* input : failing->inputs) {
    DestroyCudaTensorBuffer(input);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  DestroyContext(failing);
  for (TestBuffer* input : failing->inputs) Release(input);
  for (TestBuffer* output : failing->outputs) Release(output);

  Model* fresh = NewModelLike(*failing);
  ASSERT_NO_FATAL_FAILURE(Prepare(fresh));
  {
    SCOPED_TRACE("a fresh context");
    ASSERT_NO_FATAL_FAILURE(StepAll(fresh, 3, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
}

// D8 (b): an invocation that fails after it queued the copy of a mask's
// bounds has waited for that copy when it returns: the host's side of the
// slot is the next invocation's to write. The slot is pageable memory with
// the switch on, and page-locked memory that the device does not map with
// the switch off. Nothing else is on the stream, no upload by the kernel and
// no work for a sampler, so the wait is the copy's.
TEST_F(ZeroCopyUploadDispatchTest, AFailedInvocationWaitsForItsBoundsCopy) {
  constexpr int32_t kCols = 4096;
  const std::string waited = std::string(kWaitedForItsStream) +
                             " (uploads 0, sampler buffers 0, bounds mask "
                             "copy 1): the stream is idle";
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildBounds(built, "failing_bounds", kCols));
  for (const bool on : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "switch " << (on ? "on" : "off"));
    ScopedEnvironment zero_copy(kZeroCopyUpload, on ? "1" : "0");
    ScopedEnvironment buffers(kPinnedUploadBuffers, on ? "0" : "1");
    Model* model = NewModelLike(*built);
    ASSERT_NO_FATAL_FAILURE(PrepareBounds(model, kCols));
    Uploads uploads;
    SetBoundsMask(model, 100, 1000);
    ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
    EXPECT_TRUE(ReadBounds(*model, 100, 1000));
    ExpectUploads(uploads, 16, 1, 0, 0, 0);

    // With no output to bind, the invocation fails after its input queued
    // the copy and before the engine is enqueued.
    ASSERT_EQ(interface_->detach_output(model->context, 0,
                                        model->outputs[0]->handle),
              kLiteRtStatusOk);
    SetBoundsMask(model, 7, 77);
    {
      StderrCapture capture;
      EXPECT_NE(interface_->invoke(model->context), kLiteRtStatusOk);
      const std::string log = capture.Take();
      EXPECT_NE(log.find(waited), std::string::npos) << log;
    }
    ASSERT_EQ(interface_->attach_output(model->context, 0,
                                        model->outputs[0]->handle),
              kLiteRtStatusOk);
    SetBoundsMask(model, 5, 4000);
    ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
    EXPECT_TRUE(ReadBounds(*model, 5, 4000));
    ExpectUploads(uploads, 16, 1, 0, 0, 0);
    DestroyContext(model);
    Release(model->inputs[0]);
    Release(model->outputs[0]);
  }
}

// D9: buffers and contexts come and go, their mapped host copies with them.
TEST_F(ZeroCopyUploadDispatchTest, BuffersAndContextsComeAndGo) {
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(built, "rounds", SmallInputs()));
  for (uint32_t round = 0; round < 32; ++round) {
    SCOPED_TRACE(::testing::Message() << "round " << round);
    Model* model = NewModelLike(*built);
    ASSERT_NO_FATAL_FAILURE(Prepare(model));
    Uploads uploads;
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 100 + round, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
    DestroyContext(model);
    for (TestBuffer* input : model->inputs) Release(input);
    for (TestBuffer* output : model->outputs) Release(output);
    ASSERT_FALSE(HasFailure());
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// D11: an invocation that fails before it launched its uploads leaves the
// buffers it had taken as the host wrote them and the device does not hold
// them: the next invocation uploads them.
TEST_F(ZeroCopyUploadDispatchTest, AFailureBeforeTheLaunchKeepsTheHostWrites) {
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(model, "unlaunched", SmallInputs()));
  ASSERT_NO_FATAL_FAILURE(Prepare(model));
  Uploads uploads;
  {
    SCOPED_TRACE("before the failure");
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 1, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
  // The host writes every input, and the invocation fails at the third one,
  // with the first two taken and not launched.
  for (size_t k = 0; k < model->inputs.size(); ++k) {
    ASSERT_NO_FATAL_FAILURE(Write(model, k, 2));
  }
  ASSERT_EQ(
      interface_->detach_input(model->context, 2, model->inputs[2]->handle),
      kLiteRtStatusOk);
  {
    StderrCapture capture;
    EXPECT_NE(interface_->invoke(model->context), kLiteRtStatusOk);
  }
  // The host still reads what it wrote, of the two that were taken as of the
  // two that were not reached.
  for (size_t k = 0; k < model->inputs.size(); ++k) {
    SCOPED_TRACE(::testing::Message() << "read lock of input " << k);
    TestBuffer* input = model->inputs[k];
    std::vector<uint8_t> written(input->bytes);
    std::memcpy(written.data(), model->values[k].data(), input->bytes);
    EXPECT_TRUE(Same(ReadLocked(input), written));
  }
  ASSERT_EQ(
      interface_->attach_input(model->context, 2, model->inputs[2]->handle),
      kLiteRtStatusOk);
  {
    // Nothing is rewritten: all four are still the host's to upload.
    SCOPED_TRACE("after the failure");
    ASSERT_NO_FATAL_FAILURE(Step(model, {}, 2, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
  for (size_t k = 0; k < model->inputs.size(); ++k) {
    SCOPED_TRACE(::testing::Message() << "input " << k);
    TestBuffer* input = model->inputs[k];
    std::vector<uint8_t> written(input->bytes);
    std::memcpy(written.data(), model->values[k].data(), input->bytes);
    EXPECT_TRUE(
        Same(Download<uint8_t>(input->device_ptr, input->bytes), written));
    EXPECT_TRUE(Same(ReadLocked(input), written));
  }
  {
    SCOPED_TRACE("a step after");
    ASSERT_NO_FATAL_FAILURE(Step(model, {1}, 3, &uploads));
    ExpectUploads(uploads, 28, 0, 28, 1, 1);
  }

  // The same with host copies that are copied: the failing invocation had
  // put the first two on the stream, so only the other two are left.
  ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
  Model* off = NewModelLike(*model);
  ASSERT_NO_FATAL_FAILURE(Prepare(off));
  {
    SCOPED_TRACE("off, before the failure");
    ASSERT_NO_FATAL_FAILURE(StepAll(off, 1, &uploads));
    ExpectUploads(uploads, 73760, 4, 0, 0, 0);
  }
  for (size_t k = 0; k < off->inputs.size(); ++k) {
    ASSERT_NO_FATAL_FAILURE(Write(off, k, 2));
  }
  ASSERT_EQ(interface_->detach_input(off->context, 2, off->inputs[2]->handle),
            kLiteRtStatusOk);
  {
    StderrCapture capture;
    EXPECT_NE(interface_->invoke(off->context), kLiteRtStatusOk);
  }
  ASSERT_EQ(interface_->attach_input(off->context, 2, off->inputs[2]->handle),
            kLiteRtStatusOk);
  {
    SCOPED_TRACE("off, after the failure");
    ASSERT_NO_FATAL_FAILURE(Step(off, {}, 2, &uploads));
    ExpectUploads(uploads, 73728, 2, 0, 0, 0);
  }
}

// D10: an error that an earlier runtime call of the thread left pending is
// not the launch's: the uploads go by the kernel, and the kernel stays on for
// the steps after.
TEST_F(ZeroCopyUploadDispatchTest,
       AnErrorPendingOnTheThreadDoesNotStopTheKernel) {
  Model* model = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(model, "pending", SmallInputs()));
  ASSERT_NO_FATAL_FAILURE(Prepare(model));
  Uploads uploads;
  for (uint32_t step = 0; step < 2; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    ASSERT_NO_FATAL_FAILURE(
        StepAll(model, 1 + step, &uploads, /*pending_error=*/true));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
  {
    SCOPED_TRACE("a step with none pending");
    ASSERT_NO_FATAL_FAILURE(StepAll(model, 3, &uploads));
    ExpectUploads(uploads, 73760, 0, 73760, 4, 1);
  }
}

// The vocabulary of the logits models: a row is 16,384 bytes.
constexpr int32_t kVocab = 4096;

// D12: a greedy sampler's ids. The sampler's first call runs the argmax
// itself; from then on the invocation that writes the logits runs it, and
// what brings the ids to the host is a kernel on its stream, not a copy.
TEST_F(ZeroCopyUploadDispatchTest, AGreedyStepNeedsNoCopy) {
  ASSERT_NO_FATAL_FAILURE(InitializeForSamplers());
  for (const int32_t rows : {1, 4}) {
    Model* built = NewModel();
    ASSERT_NO_FATAL_FAILURE(
        BuildLogits(built, "greedy" + std::to_string(rows), rows, kVocab));
    const long long input_bytes = static_cast<long long>(built->input_bytes[0]);
    for (const bool on : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << rows << " rows, switch " << (on ? "on" : "off"));
      ScopedEnvironment zero_copy(kZeroCopyUpload, on ? "1" : "0");
      Model* model = NewModelLike(*built);
      ASSERT_NO_FATAL_FAILURE(PrepareLogits(model, rows, kVocab));
      LiteRtDispatchNvidiaGreedySampler sampler = nullptr;
      ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerCreate(&sampler),
                kLiteRtStatusOk);
      for (uint32_t step = 1; step <= 5; ++step) {
        SCOPED_TRACE(::testing::Message() << "step " << step);
        Uploads uploads;
        ASSERT_NO_FATAL_FAILURE(Step(model, {0}, 100 * rows + step, &uploads));
        if (on) {
          ExpectUploads(uploads, input_bytes, 0, input_bytes, 1, 1);
        } else {
          ExpectUploads(uploads, input_bytes, 1, 0, 0, 0);
        }
        // The first step has no sampler to run an argmax for.
        EXPECT_EQ(uploads.d2h_copies, step == 1 || on ? 0 : 1);
        EXPECT_EQ(uploads.host_outputs, 0);
        std::vector<int32_t> ids(rows, -1);
        ASSERT_EQ(
            LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                sampler, model->outputs[0]->buffer(), rows, kVocab, ids.data()),
            kLiteRtStatusOk);
        EXPECT_TRUE(Same(ids, ArgMaxRows(Logits(*model), rows, kVocab)));
      }
      StderrCapture capture;
      LiteRtDispatchNvidiaGreedySamplerDestroy(sampler);
      const std::string log = capture.Take();
      EXPECT_NE(log.find(std::string("NVIDIA CUDA greedy sampler completed 5 "
                                     "calls (4 from the invocation's own "
                                     "argmax), ") +
                         (on ? "5" : "0") + " zero-copy"),
                std::string::npos);
      DestroyContext(model);
      Release(model->inputs[0]);
      Release(model->outputs[0]);
    }
  }
}

// D13: a selector's candidates. The invocation that writes the logits selects
// them from the selector's second call on, of several rows as of a decode
// step's one: the kernel writes the selector's host buffers in place, where
// three copies brought them.
TEST_F(ZeroCopyUploadDispatchTest, TopKCandidatesReachTheHostInPlace) {
  constexpr int32_t kK = 8;
  ASSERT_NO_FATAL_FAILURE(InitializeForSamplers());
  for (const int32_t rows : {5, 1}) {
    Model* built = NewModel();
    ASSERT_NO_FATAL_FAILURE(
        BuildLogits(built, "topk" + std::to_string(rows), rows, kVocab));
    const long long input_bytes = static_cast<long long>(built->input_bytes[0]);
    for (const bool on : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << rows << " rows, switch " << (on ? "on" : "off"));
      ScopedEnvironment zero_copy(kZeroCopyUpload, on ? "1" : "0");
      Model* model = NewModelLike(*built);
      ASSERT_NO_FATAL_FAILURE(PrepareLogits(model, rows, kVocab));
      LiteRtDispatchNvidiaTopKCandidates selector = nullptr;
      {
        ScopedEnvironment fused_topk("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "1");
        ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&selector),
                  kLiteRtStatusOk);
      }
      for (uint32_t step = 1; step <= 4; ++step) {
        SCOPED_TRACE(::testing::Message() << "step " << step);
        Uploads uploads;
        ASSERT_NO_FATAL_FAILURE(Step(model, {0}, 200 * rows + step, &uploads));
        if (on) {
          ExpectUploads(uploads, input_bytes, 0, input_bytes, 1, 1);
        } else {
          ExpectUploads(uploads, input_bytes, 1, 0, 0, 0);
        }
        // The selector's first call registers the logits: the invocations
        // after it select, and copy the three results when no kernel writes
        // them in place.
        EXPECT_EQ(uploads.d2h_copies, step > 1 && !on ? 3 : 0);
        const size_t slots = static_cast<size_t>(rows) * kK;
        std::vector<int32_t> ids(slots, -1);
        std::vector<float> values(slots, -1.0f);
        std::vector<int32_t> flags(rows, -1);
        ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                      selector, model->outputs[0]->buffer(), rows, kVocab, kK,
                      ids.data(), values.data(), flags.data()),
                  kLiteRtStatusOk);
        std::vector<int32_t> expected_ids;
        std::vector<float> expected_values;
        TopKRows(Logits(*model), rows, kVocab, kK, &expected_ids,
                 &expected_values);
        EXPECT_TRUE(Same(ids, expected_ids));
        EXPECT_TRUE(Same(values, expected_values));
        EXPECT_TRUE(Same(flags, std::vector<int32_t>(rows, 0)));
      }
      StderrCapture capture;
      LiteRtDispatchNvidiaTopKCandidatesDestroy(selector);
      const std::string log = capture.Take();
      EXPECT_NE(log.find(std::string("NVIDIA CUDA top-k candidate selection "
                                     "completed 4 calls (fused top-k: 3 taken, "
                                     "0 fallbacks), ") +
                         (on ? "4" : "0") + " zero-copy"),
                std::string::npos);
      DestroyContext(model);
      Release(model->inputs[0]);
      Release(model->outputs[0]);
    }
  }
}

// D13 (b): the same with host results in pageable memory
// (LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS=0), with the zero-copy upload on: no
// kernel writes pageable memory in place, so an invocation that selects the
// candidates copies the three results on its stream, and the selector takes
// them with no fallback. Which rows an invocation selects is the fused
// selection's rule (ShouldRegisterFusedTopK), not this test's: several rows
// always, and one row where it selects a decode step's too. The test reads
// what the invocation did from its copies, and the candidates are right
// either way.
TEST_F(ZeroCopyUploadDispatchTest,
       FusedTopKCandidatesCopyToPageableHostResults) {
  constexpr int32_t kK = 8;
  ASSERT_NO_FATAL_FAILURE(InitializeForSamplers());
  ScopedEnvironment pageable(kPinnedUploadBuffers, "0");
  ScopedEnvironment zero_copy(kZeroCopyUpload, "1");
  for (const int32_t rows : {5, 1}) {
    SCOPED_TRACE(::testing::Message() << rows << " rows");
    Model* built = NewModel();
    ASSERT_NO_FATAL_FAILURE(BuildLogits(
        built, "topk_pageable_" + std::to_string(rows), rows, kVocab));
    const long long input_bytes = static_cast<long long>(built->input_bytes[0]);
    Model* model = NewModelLike(*built);
    ASSERT_NO_FATAL_FAILURE(PrepareLogits(model, rows, kVocab));
    LiteRtDispatchNvidiaTopKCandidates selector = nullptr;
    {
      ScopedEnvironment fused_topk("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "1");
      ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&selector),
                kLiteRtStatusOk);
    }
    int taken = 0;
    for (uint32_t step = 1; step <= 4; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      Uploads uploads;
      ASSERT_NO_FATAL_FAILURE(Step(model, {0}, 250 * rows + step, &uploads));
      ExpectUploads(uploads, input_bytes, 0, input_bytes, 1, 1);
      // The selector's first call registers the logits. An invocation after
      // it that selects the candidates copies ids, values and flags.
      const bool selected = uploads.d2h_copies == 3;
      if (!selected) EXPECT_EQ(uploads.d2h_copies, 0);
      if (step == 1) EXPECT_FALSE(selected);
      if (rows > 1) EXPECT_EQ(selected, step > 1);
      if (selected) ++taken;
      const size_t slots = static_cast<size_t>(rows) * kK;
      std::vector<int32_t> ids(slots, -1);
      std::vector<float> values(slots, -1.0f);
      std::vector<int32_t> flags(rows, -1);
      ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                    selector, model->outputs[0]->buffer(), rows, kVocab, kK,
                    ids.data(), values.data(), flags.data()),
                kLiteRtStatusOk);
      std::vector<int32_t> expected_ids;
      std::vector<float> expected_values;
      TopKRows(Logits(*model), rows, kVocab, kK, &expected_ids,
               &expected_values);
      EXPECT_TRUE(Same(ids, expected_ids));
      EXPECT_TRUE(Same(values, expected_values));
      EXPECT_TRUE(Same(flags, std::vector<int32_t>(rows, 0)));
    }
    // An invocation selects from the second step on, or never.
    EXPECT_TRUE(taken == 3 || (rows == 1 && taken == 0)) << taken;
    StderrCapture capture;
    LiteRtDispatchNvidiaTopKCandidatesDestroy(selector);
    const std::string log = capture.Take();
    EXPECT_NE(log.find("NVIDIA CUDA top-k candidate selection completed 4 "
                       "calls (fused top-k: " +
                       std::to_string(taken) +
                       " taken, 0 fallbacks), 0 zero-copy; the host results "
                       "are pageable memory"),
              std::string::npos)
        << log;
    DestroyContext(model);
    Release(model->inputs[0]);
    Release(model->outputs[0]);
  }
}

// D13 (c): an invocation whose selection or argmax for a sampler fails has
// waited for its stream when it returns. The launch reports the error that
// is pending on the thread after it put its first kernel on the stream, so
// no result was copied yet. With the zero-copy upload off nothing else makes
// the invocation wait: no upload goes by the kernel, and no result is
// written in place. The sampler's own call right after it, on a stream of
// the sampler's, uses the same workspace and result buffers.
TEST_F(ZeroCopyUploadDispatchTest, AFailedFusedLaunchWaitsForTheStream) {
  constexpr int32_t kRows = 5;
  constexpr int32_t kK = 8;
  const std::string waited = std::string(kWaitedForItsStream) +
                             " (uploads 0, sampler buffers 1, bounds mask "
                             "copy 0): the stream is idle";
  ASSERT_NO_FATAL_FAILURE(InitializeForSamplers());
  ScopedEnvironment zero_copy(kZeroCopyUpload, "0");
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildLogits(built, "failed_fused", kRows, kVocab));
  // Host results in pageable and in page-locked memory, of a selector and of
  // a greedy sampler.
  for (const char* pinned : {"0", "1"}) {
    for (const bool topk : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "pinned=" << pinned << (topk ? " top-k" : " greedy"));
      ScopedEnvironment buffers(kPinnedUploadBuffers, pinned);
      Model* model = NewModelLike(*built);
      ASSERT_NO_FATAL_FAILURE(PrepareLogits(model, kRows, kVocab));
      LiteRtDispatchNvidiaTopKCandidates selector = nullptr;
      LiteRtDispatchNvidiaGreedySampler sampler = nullptr;
      if (topk) {
        ScopedEnvironment fused_topk("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "1");
        ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&selector),
                  kLiteRtStatusOk);
      } else {
        ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerCreate(&sampler),
                  kLiteRtStatusOk);
      }
      // The sampler's call on the logits of the last step: it succeeds, and
      // its results are those of the logits.
      const auto sample = [&] {
        const std::vector<float> logits = Logits(*model);
        if (!topk) {
          std::vector<int32_t> ids(kRows, -1);
          ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                        sampler, model->outputs[0]->buffer(), kRows, kVocab,
                        ids.data()),
                    kLiteRtStatusOk);
          EXPECT_TRUE(Same(ids, ArgMaxRows(logits, kRows, kVocab)));
          return;
        }
        const size_t slots = static_cast<size_t>(kRows) * kK;
        std::vector<int32_t> ids(slots, -1);
        std::vector<float> values(slots, -1.0f);
        std::vector<int32_t> flags(kRows, -1);
        ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                      selector, model->outputs[0]->buffer(), kRows, kVocab, kK,
                      ids.data(), values.data(), flags.data()),
                  kLiteRtStatusOk);
        std::vector<int32_t> expected_ids;
        std::vector<float> expected_values;
        TopKRows(logits, kRows, kVocab, kK, &expected_ids, &expected_values);
        EXPECT_TRUE(Same(ids, expected_ids));
        EXPECT_TRUE(Same(values, expected_values));
        EXPECT_TRUE(Same(flags, std::vector<int32_t>(kRows, 0)));
      };
      // What an invocation copies when it selects for the sampler.
      const long long copies = topk ? 3 : 1;
      Uploads uploads;
      {
        SCOPED_TRACE("the sampler's first call registers the logits");
        ASSERT_NO_FATAL_FAILURE(Step(model, {0}, 301, &uploads));
        EXPECT_EQ(uploads.d2h_copies, 0);
        ASSERT_NO_FATAL_FAILURE(sample());
      }
      {
        SCOPED_TRACE("the invocation selects");
        ASSERT_NO_FATAL_FAILURE(Step(model, {0}, 302, &uploads));
        EXPECT_EQ(uploads.d2h_copies, copies);
        ASSERT_NO_FATAL_FAILURE(sample());
      }
      {
        SCOPED_TRACE("the invocation's launch fails");
        ASSERT_NO_FATAL_FAILURE(Write(model, 0, 303));
        ASSERT_NO_FATAL_FAILURE(LeaveAnErrorPending());
        StderrCapture capture;
        const LiteRtStatus status = interface_->invoke(model->context);
        const std::string log = capture.Take();
        EXPECT_EQ(status, kLiteRtStatusErrorRuntimeFailure);
        EXPECT_NE(log.find(waited), std::string::npos) << log;
        // The pending error is the caller's to take away.
        EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidValue);
        ASSERT_NO_FATAL_FAILURE(sample());
      }
      {
        SCOPED_TRACE("the invocation selects again");
        ASSERT_NO_FATAL_FAILURE(Step(model, {0}, 304, &uploads));
        EXPECT_EQ(uploads.d2h_copies, copies);
        ASSERT_NO_FATAL_FAILURE(sample());
      }
      if (topk) {
        LiteRtDispatchNvidiaTopKCandidatesDestroy(selector);
      } else {
        LiteRtDispatchNvidiaGreedySamplerDestroy(sampler);
      }
      EXPECT_EQ(cudaGetLastError(), cudaSuccess);
      DestroyContext(model);
      Release(model->inputs[0]);
      Release(model->outputs[0]);
    }
  }
}

// D14 (a): an output in a host buffer is still a copy, and counted, with the
// switch on as off.
TEST_F(ZeroCopyUploadDispatchTest, AHostOutputIsACountedCopy) {
  constexpr size_t kBytes = 8192;
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(built, "host_output", {kBytes}));
  for (const bool on : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "switch " << (on ? "on" : "off"));
    ScopedEnvironment zero_copy(kZeroCopyUpload, on ? "1" : "0");
    Model* model = NewModelLike(*built);
    const LiteRtRankedTensorType type =
        TensorType(kLiteRtElementTypeFloat32,
                   {static_cast<int32_t>(kBytes / sizeof(float))});
    TestBuffer* input = CreateCudaTensorBuffer(type, kBytes);
    ASSERT_NE(input->info, nullptr);
    Register(input);
    model->inputs.push_back(input);
    model->outputs.push_back(AddHostBuffer(type, kBytes));
    model->values.assign(1, {});
    ASSERT_NO_FATAL_FAILURE(CreateContext(model));
    for (uint32_t step = 1; step <= 3; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      ASSERT_NO_FATAL_FAILURE(Write(model, 0, 300 + step));
      Uploads uploads;
      ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
      if (on) {
        ExpectUploads(uploads, kBytes, 0, kBytes, 1, 1);
      } else {
        ExpectUploads(uploads, kBytes, 1, 0, 0, 0);
      }
      EXPECT_EQ(uploads.host_outputs, 1);
      EXPECT_EQ(uploads.d2h_copies, 1);
      std::vector<float> expected = model->values[0];
      for (float& value : expected) value += Bias(0);
      std::vector<float> actual(expected.size());
      std::memcpy(actual.data(), model->outputs[0]->host.data(), kBytes);
      EXPECT_TRUE(Same(actual, expected));
    }
  }
}

// D14 (b): an output the host has read through its lock is prefetched by the
// invocations after: a copy, counted, with the switch on as off.
TEST_F(ZeroCopyUploadDispatchTest, AnOutputPrefetchIsACountedCopy) {
  constexpr size_t kBytes = 8192;
  Model* built = NewModel();
  ASSERT_NO_FATAL_FAILURE(BuildSum(built, "prefetched", {kBytes}));
  for (const bool on : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "switch " << (on ? "on" : "off"));
    ScopedEnvironment zero_copy(kZeroCopyUpload, on ? "1" : "0");
    Model* model = NewModelLike(*built);
    const LiteRtRankedTensorType type =
        TensorType(kLiteRtElementTypeFloat32,
                   {static_cast<int32_t>(kBytes / sizeof(float))});
    for (std::vector<TestBuffer*>* buffers :
         {&model->inputs, &model->outputs}) {
      TestBuffer* buffer = CreateCudaTensorBuffer(type, kBytes);
      ASSERT_NE(buffer->info, nullptr);
      Register(buffer);
      buffers->push_back(buffer);
    }
    model->values.assign(1, {});
    ASSERT_NO_FATAL_FAILURE(CreateContext(model));
    const auto expected_output = [&] {
      std::vector<float> expected = model->values[0];
      for (float& value : expected) value += Bias(0);
      std::vector<uint8_t> bytes(kBytes);
      std::memcpy(bytes.data(), expected.data(), kBytes);
      return bytes;
    };
    Uploads uploads;
    {
      // The host has not read the output yet: nothing to prefetch.
      SCOPED_TRACE("step 1");
      ASSERT_NO_FATAL_FAILURE(Write(model, 0, 401));
      ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
      EXPECT_EQ(uploads.d2h_copies, 0);
      EXPECT_EQ(uploads.host_outputs, 0);
      EXPECT_TRUE(Same(ReadLocked(model->outputs[0]), expected_output()));
    }
    for (uint32_t step = 2; step <= 4; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      ASSERT_NO_FATAL_FAILURE(Write(model, 0, 400 + step));
      ASSERT_NO_FATAL_FAILURE(Invoke(model, &uploads));
      if (on) {
        ExpectUploads(uploads, kBytes, 0, kBytes, 1, 1);
      } else {
        ExpectUploads(uploads, kBytes, 1, 0, 0, 0);
      }
      EXPECT_EQ(uploads.d2h_copies, 1);
      EXPECT_EQ(uploads.host_outputs, 0);
      // The step's own values, from the host copy the prefetch filled.
      EXPECT_TRUE(Same(ReadLocked(model->outputs[0]), expected_output()));
      EXPECT_TRUE(Same(Download<uint8_t>(model->outputs[0]->device_ptr, kBytes),
                       expected_output()));
    }
  }
}

}  // namespace
}  // namespace litert::nvidia
