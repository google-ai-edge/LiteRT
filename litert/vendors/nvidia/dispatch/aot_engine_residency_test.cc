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

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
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
#include "litert/vendors/nvidia/dispatch/token_table_c_api.h"
#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"
#include "NvInfer.h"

namespace litert::nvidia {
namespace {

constexpr int kElements = 32;
constexpr size_t kBytes = kElements * sizeof(float);
constexpr auto kCudaBufferType = static_cast<LiteRtTensorBufferType>(
    kLiteRtTensorBufferTypeUserCustomBuffer + 1);

class ScopedEnvironment {
 public:
  ScopedEnvironment(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      previous_ = previous;
    }
    setenv(name, value, 1);
  }
  ~ScopedEnvironment() {
    if (previous_) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

LiteRtRankedTensorType TensorType() {
  LiteRtRankedTensorType type{};
  type.element_type = kLiteRtElementTypeFloat32;
  type.layout.rank = 1;
  type.layout.dimensions[0] = kElements;
  return type;
}

// Only buffer metadata is mocked. TensorRT, CUDA allocations, engine lifetime,
// AOT parsing/validation and the public dispatch function table are real.
struct TestBuffer {
  void* device_ptr = nullptr;
  LiteRtRankedTensorType type = TensorType();
  size_t bytes = kBytes;
  LiteRtTensorBuffer handle() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.create_tensor_buffer_requirements =
      LiteRtCreateTensorBufferRequirements;
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer,
                                      LiteRtTensorBufferType* type) {
    *type = kCudaBufferType;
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
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        *handle = reinterpret_cast<TestBuffer*>(buffer)->device_ptr;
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

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      ADD_FAILURE() << "TensorRT-RTX: " << message;
    }
  }
};

class AotEngineResidencyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(
                  kLiteRtInterfaceBasic,
                  {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                   LITERT_DISPATCH_ABI_VERSION_MINOR,
                   LITERT_DISPATCH_ABI_VERSION_PATCH},
                  &raw_interface),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_interface);
    ASSERT_NE(interface_, nullptr);
    LiteRtInterface raw_handlers = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(
                  kLiteRtInterfaceCustomTensorBufferHandlers,
                  {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                   LITERT_DISPATCH_ABI_VERSION_MINOR,
                   LITERT_DISPATCH_ABI_VERSION_PATCH},
                  &raw_handlers),
              kLiteRtStatusOk);
    tensor_buffer_handlers_def_ =
        static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(
            raw_handlers);
    ASSERT_NE(tensor_buffer_handlers_def_, nullptr);
    char directory_template[] = "/tmp/litert_nvidia_residency_test_XXXXXX";
    char* directory = mkdtemp(directory_template);
    ASSERT_NE(directory, nullptr);
    directory_ = directory;
    ASSERT_EQ(cudaMalloc(&input_.device_ptr, kBytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&output_.device_ptr, kBytes), cudaSuccess);
  }

  void TearDown() override {
    for (auto context : contexts_) {
      EXPECT_EQ(interface_->invocation_context_destroy(context),
                kLiteRtStatusOk);
    }
    if (device_) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    if (initialized_) {
      EXPECT_EQ(interface_->initialize(nullptr, nullptr, nullptr),
                kLiteRtStatusOk);
    }
    if (output_.device_ptr) {
      cudaFree(output_.device_ptr);
    }
    if (input_.device_ptr) {
      cudaFree(input_.device_ptr);
    }
    if (update_.device_ptr) {
      cudaFree(update_.device_ptr);
    }
    if (position_.device_ptr) {
      cudaFree(position_.device_ptr);
    }
    for (const auto& path : paths_) {
      unlink(path.c_str());
    }
    if (!directory_.empty()) {
      rmdir(directory_.c_str());
    }
  }

  Expected<std::vector<uint8_t>> BuildBytecode(const std::string& name,
                                               float bias, bool stripped) {
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger_));
    if (!builder) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT builder");
    }
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    if (!network || !config) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT network/config");
    }
    std::array<float, kElements> biases;
    biases.fill(bias);
    nvinfer1::Weights weights{nvinfer1::DataType::kFLOAT, biases.data(),
                              kElements};
    auto* input = network->addInput("input", nvinfer1::DataType::kFLOAT,
                                    nvinfer1::Dims{1, {kElements}});
    auto* constant =
        network->addConstant(nvinfer1::Dims{1, {kElements}}, weights);
    if (!input || !constant) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT input/constant");
    }
    auto* sum = network->addElementWise(*input, *constant->getOutput(0),
                                        nvinfer1::ElementWiseOperation::kSUM);
    if (!sum) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT sum");
    }
    sum->getOutput(0)->setName("output");
    network->markOutput(*sum->getOutput(0));
    if (stripped) {
      if (!network->setWeightsName(weights, "bias") ||
          !network->markWeightsRefittable("bias") ||
          !config->setNbComputeCapabilities(1) ||
          !config->setComputeCapability(nvinfer1::ComputeCapability::kCURRENT,
                                        0)) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     "Cannot configure refit");
      }
      config->setFlag(nvinfer1::BuilderFlag::kREFIT_INDIVIDUAL);
      config->setFlag(nvinfer1::BuilderFlag::kSTRIP_PLAN);
    }
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    if (!serialized) {
      return Error(kLiteRtStatusErrorCompilation, "Build failed");
    }
    if (!stripped) {
      return PackTensorRtBytecode(name, {"input"}, {"output"},
                                  serialized->data(), serialized->size());
    }
    TensorRtSharedWeight shared_weight{TensorRtWeightDataType::kFloat,
                                       kElements, std::vector<uint8_t>(kBytes)};
    std::memcpy(shared_weight.data.data(), biases.data(), kBytes);
    TensorRtBundleEntry entry{name,
                              {"input"},
                              {"output"},
                              serialized->data(),
                              serialized->size(),
                              nullptr,
                              {{"bias", 0}}};
    return PackTensorRtSharedWeightShard({shared_weight}, entry);
  }

  bool Write(const std::string& path, const std::vector<uint8_t>& bytes) {
    paths_.push_back(path);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    file.close();
    return !file.fail() && chmod(path.c_str(), S_IRUSR) == 0;
  }

  Expected<std::vector<uint8_t>> Locator(const std::string& path,
                                         const std::vector<uint8_t>& bytes) {
    struct stat status{};
    if (stat(path.c_str(), &status) != 0) {
      return Error(kLiteRtStatusErrorFileIO, "Cannot stat test artifact");
    }
    TensorRtAotLocator locator;
    locator.path = path;
    locator.artifact_size = bytes.size();
    locator.fingerprint =
        FingerprintTensorRtAotArtifact(bytes.data(), bytes.size());
    locator.file_identity =
        TensorRtAotFileIdentity{static_cast<uint64_t>(status.st_dev),
                                static_cast<uint64_t>(status.st_ino),
                                status.st_mtim.tv_sec,
                                status.st_mtim.tv_nsec,
                                status.st_ctim.tv_sec,
                                status.st_ctim.tv_nsec};
    return PackTensorRtAotLocator(locator);
  }

  void CreateDevice() {
    ASSERT_EQ(interface_->device_context_create(&runtime_, nullptr, &device_),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->register_tensor_buffer(device_, input_.handle(),
                                                 &input_handle_),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->register_tensor_buffer(device_, output_.handle(),
                                                 &output_handle_),
              kLiteRtStatusOk);
  }

  LiteRtStatus CreateContext(const std::vector<uint8_t>& bytes,
                             const char* name,
                             LiteRtDispatchInvocationContext* context,
                             int num_inputs = 1) {
    LiteRtMemBuffer buffer{};
    buffer.fd = -1;
    buffer.base_addr = bytes.data();
    buffer.size = bytes.size();
    const auto status = interface_->invocation_context_create(
        &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel, &buffer, name,
        num_inputs, 1, context);
    if (status == kLiteRtStatusOk) {
      contexts_.push_back(*context);
    }
    return status;
  }

  void Bind(LiteRtDispatchInvocationContext context) {
    // These requirements must remain available while the engine is nonresident.
    auto type = TensorType();
    LiteRtTensorBufferRequirements requirements = nullptr;
    ASSERT_EQ(
        interface_->get_input_requirements(context, 0, &type, &requirements),
        kLiteRtStatusOk);
    LiteRtTensorBufferType first_type;
    ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                  requirements, 0, &first_type),
              kLiteRtStatusOk);
    EXPECT_EQ(first_type, kCudaBufferType);
    LiteRtDestroyTensorBufferRequirements(requirements);
    ASSERT_EQ(
        interface_->get_output_requirements(context, 0, &type, &requirements),
        kLiteRtStatusOk);
    LiteRtDestroyTensorBufferRequirements(requirements);
    ASSERT_EQ(interface_->attach_input(context, 0, input_handle_),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(context, 0, output_handle_),
              kLiteRtStatusOk);
  }

  void Run(LiteRtDispatchInvocationContext context, float input_base,
           float bias) {
    std::array<float, kElements> input;
    for (int i = 0; i < kElements; ++i) {
      input[i] = input_base + i;
    }
    ASSERT_EQ(cudaMemcpy(input_.device_ptr, input.data(), kBytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
    std::array<float, kElements> output;
    ASSERT_EQ(cudaMemcpy(output.data(), output_.device_ptr, kBytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int i = 0; i < kElements; ++i) {
      EXPECT_FLOAT_EQ(output[i], input[i] + bias);
    }
  }

  // The plain plan "a" as a decode step that feeds itself (bytecode.h,
  // TensorRtStepFeed) from a token table [kElements, dim] the runtime
  // registers: its input stands for the embeddings, its output for the
  // logits.
  Expected<std::vector<uint8_t>> BuildStepBytecode(uint32_t dim) {
    auto plain = BuildBytecode("a", 1.0f, false);
    if (!plain) {
      return plain.Error();
    }
    auto parsed = ParseTensorRtBytecode(plain->data(), plain->size(), "a");
    if (!parsed) {
      return parsed.Error();
    }
    TensorRtStepFeed feed;
    feed.embeddings_port = 0;
    feed.logits_output_port = 0;
    feed.vocab = kElements;
    feed.dim = dim;
    feed.table_offset = kTensorRtStepFeedNoTable;
    TensorRtBundleEntry entry{"a", parsed->input_names, parsed->output_names,
                              parsed->engine_data, parsed->engine_size};
    entry.step_feed = &feed;
    return PackTensorRtSharedWeightShard({}, entry);
  }

  // An eager context of the step with a token table [kElements, dim] of
  // `table` registered for it, as a runtime registers its model's: on the
  // thread that created the device context, after the step's context.
  void CreateStepAwaitingTable(uint32_t dim, const void* table,
                               const std::vector<float>& scales) {
    runtime_.get_environment_options = [](LiteRtEnvironment,
                                          LiteRtEnvironmentOptions*) {
      return kLiteRtStatusErrorNotFound;
    };
    ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    initialized_ = true;
    CreateDevice();
    ASSERT_FALSE(HasFatalFailure());
    auto bytes = BuildStepBytecode(dim);
    ASSERT_TRUE(bytes) << bytes.Error().Message();
    ASSERT_EQ(CreateContext(*bytes, "a", &a_), kLiteRtStatusOk);
    Bind(a_);
    ASSERT_FALSE(HasFatalFailure());
    LiteRtDispatchNvidiaTokenTable record{};
    record.vocab = kElements;
    record.dim = dim;
    record.bits = 4;
    record.table = table;
    record.table_bytes = static_cast<size_t>(kElements) * dim / 2;
    record.table_fd = -1;
    record.scales = scales.data();
    record.scales_bytes = scales.size() * sizeof(float);
    record.multiplier = 1.0f;
    ASSERT_EQ(LiteRtDispatchNvidiaRegisterTokenTable(&record), kLiteRtStatusOk);
  }

  // The device memory in use beyond `free_before` free bytes.
  int64_t DeviceBytesSince(size_t free_before) {
    size_t free_bytes = 0;
    size_t total = 0;
    EXPECT_EQ(cudaMemGetInfo(&free_bytes, &total), cudaSuccess);
    return static_cast<int64_t>(free_before) - static_cast<int64_t>(free_bytes);
  }

  void PreparePair() {
    CreateDevice();
    if (HasFatalFailure()) {
      return;
    }
    auto a = BuildBytecode("a", 1.0f, false);
    ASSERT_TRUE(a) << a.Error().Message();
    a_bytes_ = std::move(*a);
    auto b = BuildBytecode("b", 2.0f, true);
    ASSERT_TRUE(b) << b.Error().Message();
    const auto a_path = directory_ + "/a.bin";
    const auto b_path = directory_ + "/b.bin";
    ASSERT_TRUE(Write(a_path, a_bytes_));
    ASSERT_TRUE(Write(b_path, *b));
    auto a_locator = Locator(a_path, a_bytes_);
    auto b_locator = Locator(b_path, *b);
    ASSERT_TRUE(a_locator) << a_locator.Error().Message();
    ASSERT_TRUE(b_locator) << b_locator.Error().Message();
    ASSERT_EQ(CreateContext(*a_locator, "a", &a_), kLiteRtStatusOk);
    ASSERT_EQ(CreateContext(*b_locator, "b", &b_), kLiteRtStatusOk);
    Bind(a_);
    Bind(b_);
  }

  Expected<std::vector<uint8_t>> BuildValueCacheBytecode() {
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger_));
    if (!builder) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT builder");
    }
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    if (!network || !config) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT network/config");
    }
    const std::string input_name =
        std::string("cache") + kTransposedValueCacheSuffix;
    const std::string output_name =
        std::string("updated") + kTransposedValueCacheSuffix;
    // Physical [B,H,S,D]; LiteRT exposes logical [B,H,D,S] with SD strides.
    auto* cache =
        network->addInput(input_name.c_str(), nvinfer1::DataType::kFLOAT,
                          nvinfer1::Dims{4, {1, 2, 4, 4}});
    auto* update = network->addInput("update", nvinfer1::DataType::kFLOAT,
                                     nvinfer1::Dims{4, {1, 2, 1, 4}});
    auto* position = network->addInput("position", nvinfer1::DataType::kINT32,
                                       nvinfer1::Dims{1, {1}});
    if (!cache || !update || !position) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT cache inputs");
    }
    auto* layer = network->addKVCacheUpdate(*cache, *update, *position,
                                            nvinfer1::KVCacheMode::kLINEAR);
    if (!layer || !layer->getOutput(0)) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "No TRT KV cache update");
    }
    layer->getOutput(0)->setName(output_name.c_str());
    network->markOutput(*layer->getOutput(0));
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    if (!serialized) {
      return Error(kLiteRtStatusErrorCompilation, "Cache build failed");
    }
    return PackTensorRtBytecode("cache_a", {input_name, "update", "position"},
                                {output_name}, serialized->data(),
                                serialized->size());
  }

  void CheckValueCacheContract(bool lazy) {
    ScopedEnvironment mode("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES",
                           lazy ? "1" : "0");
    input_.type.layout = LiteRtLayout{4, true, {1, 2, 4, 4}, {32, 16, 1, 4}};
    output_.type = input_.type;
    update_.type.layout = LiteRtLayout{4, false, {1, 2, 1, 4}, {}};
    update_.bytes = 8 * sizeof(float);
    position_.type.element_type = kLiteRtElementTypeInt32;
    position_.type.layout = LiteRtLayout{1, false, {1}, {}};
    position_.bytes = sizeof(int32_t);
    ASSERT_EQ(cudaMalloc(&update_.device_ptr, update_.bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&position_.device_ptr, position_.bytes), cudaSuccess);
    CreateDevice();
    ASSERT_FALSE(HasFatalFailure());
    LiteRtTensorBufferHandle update_handle = 0, position_handle = 0;
    ASSERT_EQ(interface_->register_tensor_buffer(device_, update_.handle(),
                                                 &update_handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->register_tensor_buffer(device_, position_.handle(),
                                                 &position_handle),
              kLiteRtStatusOk);

    auto cache_bytes = BuildValueCacheBytecode();
    ASSERT_TRUE(cache_bytes) << cache_bytes.Error().Message();
    auto parsed = ParseTensorRtBytecode(cache_bytes->data(),
                                        cache_bytes->size(), "cache_a");
    ASSERT_TRUE(parsed) << parsed.Error().Message();
    auto other_bytes = PackTensorRtBytecode(
        "cache_b", parsed->input_names, parsed->output_names,
        parsed->engine_data, parsed->engine_size);
    ASSERT_TRUE(other_bytes) << other_bytes.Error().Message();
    const std::string a_path = directory_ + "/cache_a.bin";
    const std::string b_path = directory_ + "/cache_b.bin";
    ASSERT_TRUE(Write(a_path, *cache_bytes));
    ASSERT_TRUE(Write(b_path, *other_bytes));
    auto a_locator = Locator(a_path, *cache_bytes);
    auto b_locator = Locator(b_path, *other_bytes);
    ASSERT_TRUE(a_locator) << a_locator.Error().Message();
    ASSERT_TRUE(b_locator) << b_locator.Error().Message();
    ASSERT_EQ(CreateContext(*a_locator, "cache_a", &a_, 3), kLiteRtStatusOk);
    ASSERT_EQ(CreateContext(*b_locator, "cache_b", &b_, 3), kLiteRtStatusOk);

    TestBuffer unannotated = input_;
    unannotated.type.layout.has_strides = false;
    TestBuffer native = input_;
    native.type.layout = LiteRtLayout{4, true, {1, 2, 4, 4}, {32, 16, 4, 1}};
    TestBuffer invalid = input_;
    ++invalid.type.layout.strides[1];
    LiteRtTensorBufferHandle unannotated_handle = 0, native_handle = 0;
    LiteRtTensorBufferHandle invalid_handle = 0;
    ASSERT_EQ(interface_->register_tensor_buffer(device_, unannotated.handle(),
                                                 &unannotated_handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->register_tensor_buffer(device_, native.handle(),
                                                 &native_handle),
              kLiteRtStatusOk);
    EXPECT_EQ(interface_->register_tensor_buffer(device_, invalid.handle(),
                                                 &invalid_handle),
              kLiteRtStatusErrorUnsupported);
    for (auto context : {a_, b_}) {
      for (bool output : {false, true}) {
        const auto get_requirements = output
                                          ? interface_->get_output_requirements
                                          : interface_->get_input_requirements;
        LiteRtTensorBufferRequirements requirements = nullptr;
        ASSERT_EQ(
            get_requirements(context, 0, &unannotated.type, &requirements),
            kLiteRtStatusOk);
        int num_strides = 0;
        const uint32_t* strides = nullptr;
        ASSERT_EQ(LiteRtGetTensorBufferRequirementsStrides(
                      requirements, &num_strides, &strides),
                  kLiteRtStatusOk);
        ASSERT_EQ(num_strides, 4);
        for (int i = 0; i < 4; ++i) {
          EXPECT_EQ(strides[i], input_.type.layout.strides[i]);
        }
        size_t required_bytes = 0;
        ASSERT_EQ(LiteRtGetTensorBufferRequirementsBufferSize(requirements,
                                                              &required_bytes),
                  kLiteRtStatusOk);
        EXPECT_EQ(required_bytes, kBytes);
        LiteRtDestroyTensorBufferRequirements(requirements);
        requirements = nullptr;
        EXPECT_EQ(get_requirements(context, 0, &native.type, &requirements),
                  kLiteRtStatusErrorUnsupported);
        const auto attach =
            output ? interface_->attach_output : interface_->attach_input;
        EXPECT_EQ(attach(context, 0, unannotated_handle),
                  kLiteRtStatusErrorInvalidArgument);
        EXPECT_EQ(attach(context, 0, native_handle),
                  kLiteRtStatusErrorInvalidArgument);
        ASSERT_EQ(attach(context, 0, output ? output_handle_ : input_handle_),
                  kLiteRtStatusOk);
      }
      ASSERT_EQ(interface_->attach_input(context, 1, update_handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(context, 2, position_handle),
                kLiteRtStatusOk);
      // Conversely, a valid SD cache must not bind to a dense update port.
      EXPECT_EQ(interface_->attach_input(context, 1, input_handle_),
                kLiteRtStatusErrorInvalidArgument);
    }
    if (!lazy) {
      ASSERT_EQ(unlink(a_path.c_str()), 0);
      ASSERT_EQ(unlink(b_path.c_str()), 0);
    }
    for (int round = 0; round < 3; ++round) {
      auto context = round == 1 ? b_ : a_;
      std::array<float, kElements> cache;
      std::array<float, 8> update;
      for (int i = 0; i < kElements; ++i) cache[i] = round * 100.0f + i;
      for (int i = 0; i < 8; ++i) update[i] = -10.0f * (round + 1) - i;
      const int32_t position = round + 1;
      ASSERT_EQ(cudaMemcpy(input_.device_ptr, cache.data(), kBytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(update_.device_ptr, update.data(), update_.bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(position_.device_ptr, &position, position_.bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      // First exercise distinct buffers (dispatch seeds and rebinds the
      // aliased input), then exercise the same buffer on a reloaded engine.
      const bool same_buffer = round == 2;
      ASSERT_EQ(interface_->attach_output(
                    context, 0, same_buffer ? input_handle_ : output_handle_),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
      std::array<float, kElements> result;
      ASSERT_EQ(cudaMemcpy(result.data(),
                           same_buffer ? input_.device_ptr : output_.device_ptr,
                           kBytes, cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (int h = 0; h < 2; ++h) {
        for (int s = 0; s < 4; ++s) {
          for (int d = 0; d < 4; ++d) {
            const int offset = h * 16 + s * 4 + d;
            EXPECT_FLOAT_EQ(result[offset],
                            s == position ? update[h * 4 + d] : cache[offset]);
          }
        }
      }
    }
    EXPECT_EQ(interface_->unregister_tensor_buffer(device_, native_handle),
              kLiteRtStatusOk);
    EXPECT_EQ(interface_->unregister_tensor_buffer(device_, unannotated_handle),
              kLiteRtStatusOk);
  }

  ScopedEnvironment lazy_{"LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "1"};
  ScopedEnvironment cache_{"LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR", ""};
  ScopedEnvironment other_cache_{"LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR",
                                 ""};
  ScopedEnvironment host_io_{"LITERT_NVIDIA_DISPATCH_PREFER_HOST_IO", "0"};
  ScopedEnvironment graphs_{"LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "1"};
  ScopedEnvironment arena_{"LITERT_NVIDIA_DISPATCH_SHARED_ARENA", "1"};
  ScopedEnvironment layers_{"LITERT_NVIDIA_DISPATCH_LAYER_PROFILE", "0"};
  TestLogger logger_;
  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  const LiteRtCustomTensorBufferHandlersDef_V1* tensor_buffer_handlers_def_ =
      nullptr;
  LiteRtDispatchDeviceContext device_ = nullptr;
  TestBuffer input_, output_, update_, position_;
  LiteRtTensorBufferHandle input_handle_ = 0, output_handle_ = 0;
  LiteRtDispatchInvocationContext a_ = nullptr, b_ = nullptr;
  std::vector<LiteRtDispatchInvocationContext> contexts_;
  // The test initialized the dispatch with runtime_ (a token table's
  // registration needs it): TearDown takes that back.
  bool initialized_ = false;
  std::string directory_;
  std::vector<std::string> paths_;
  std::vector<uint8_t> a_bytes_;
};

TEST_F(AotEngineResidencyTest,
       ReloadsBothPlainAndStrippedPlansWithSameBuffers) {
  PreparePair();
  ASSERT_FALSE(HasFatalFailure());
  for (int round = 0; round < 3; ++round) {
    Run(a_, round * 10.0f, 1.0f);
    Run(a_, round * 10.0f + 1, 1.0f);
    Run(b_, round * 20.0f, 2.0f);
    Run(b_, round * 20.0f + 1, 2.0f);
  }
  Run(a_, 100.0f, 1.0f);
}

TEST_F(AotEngineResidencyTest,
       MissingAndChangedArtifactsFailClosedAndCanRetry) {
  PreparePair();
  ASSERT_FALSE(HasFatalFailure());
  Run(a_, 0.0f, 1.0f);
  Run(b_, 0.0f, 2.0f);
  const std::string original = directory_ + "/a.bin";
  const std::string saved = directory_ + "/a.saved";
  paths_.push_back(saved);
  ASSERT_EQ(rename(original.c_str(), saved.c_str()), 0);
  EXPECT_EQ(interface_->invoke(a_), kLiteRtStatusErrorFileIO);
  ASSERT_EQ(rename(saved.c_str(), original.c_str()), 0);
  Run(a_, 10.0f, 1.0f);
  Run(b_, 10.0f, 2.0f);
  ASSERT_EQ(rename(original.c_str(), saved.c_str()), 0);
  auto changed = a_bytes_;
  changed.back() ^= 1;
  ASSERT_TRUE(Write(original, changed));
  EXPECT_EQ(interface_->invoke(a_), kLiteRtStatusErrorInvalidArgument);
  ASSERT_EQ(unlink(original.c_str()), 0);
  ASSERT_EQ(rename(saved.c_str(), original.c_str()), 0);
  Run(a_, 20.0f, 1.0f);
}

TEST_F(AotEngineResidencyTest, UploadsHostWritesWhenAnInvocationReadsThem) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  const auto* handlers = tensor_buffer_handlers_def_;
  ASSERT_NE(handlers, nullptr);
  // Input and output are CUDA tensor buffers of the dispatch library.
  ASSERT_EQ(cudaFree(input_.device_ptr), cudaSuccess);
  ASSERT_EQ(cudaFree(output_.device_ptr), cudaSuccess);
  input_.device_ptr = output_.device_ptr = nullptr;
  auto type = TensorType();
  HwMemoryInfoPtr input_info = nullptr;
  HwMemoryInfoPtr output_info = nullptr;
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                  kBytes, kBytes, &input_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                  kBytes, kBytes, &output_info),
            kLiteRtStatusOk);
  input_.device_ptr = input_info->memory_handle;
  output_.device_ptr = output_info->memory_handle;
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());
  auto bytes = BuildBytecode("a", 1.0f, false);
  ASSERT_TRUE(bytes) << bytes.Error().Message();
  ASSERT_EQ(CreateContext(*bytes, "a", &a_), kLiteRtStatusOk);
  Bind(a_);
  ASSERT_FALSE(HasFatalFailure());

  const auto write = [&](HwMemoryInfoPtr info, float base) {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    ASSERT_NE(host, nullptr);
    for (int i = 0; i < kElements; ++i) {
      static_cast<float*>(host)[i] = base + i;
    }
    ASSERT_EQ(handlers->unlock_func(info), kLiteRtStatusOk);
  };
  const auto expect_host = [&](HwMemoryInfoPtr info, float base) {
    void* host = nullptr;
    ASSERT_EQ(handlers->lock_func(info, kLiteRtTensorBufferLockModeRead, &host),
              kLiteRtStatusOk);
    ASSERT_NE(host, nullptr);
    for (int i = 0; i < kElements; ++i) {
      EXPECT_FLOAT_EQ(static_cast<const float*>(host)[i], base + i) << i;
    }
    ASSERT_EQ(handlers->unlock_func(info), kLiteRtStatusOk);
  };
  const auto expect_device = [&](const void* device_ptr, float base,
                                 float step) {
    std::array<float, kElements> device;
    ASSERT_EQ(
        cudaMemcpy(device.data(), device_ptr, kBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (int i = 0; i < kElements; ++i) {
      EXPECT_FLOAT_EQ(device[i], base + step * i) << i;
    }
  };

  // Two host writes before the invocation: nothing reaches the device until
  // the invocation reads the buffer, and the host reads what it wrote.
  ASSERT_EQ(handlers->clear_func(input_info), kLiteRtStatusOk);
  write(input_info, 100.0f);
  write(input_info, 5.0f);
  ASSERT_FALSE(HasFatalFailure());
  expect_device(input_.device_ptr, 0.0f, 0.0f);
  expect_host(input_info, 5.0f);
  ASSERT_EQ(interface_->invoke(a_), kLiteRtStatusOk);
  expect_device(input_.device_ptr, 5.0f, 1.0f);
  expect_host(output_info, 6.0f);

  // The invocation overwrites what the host wrote to its output.
  write(output_info, 777.0f);
  write(input_info, 20.0f);
  ASSERT_EQ(interface_->invoke(a_), kLiteRtStatusOk);
  expect_host(output_info, 21.0f);
  expect_host(input_info, 20.0f);

  // Clearing the buffer discards what the host wrote.
  write(input_info, 50.0f);
  ASSERT_EQ(handlers->clear_func(input_info), kLiteRtStatusOk);
  ASSERT_EQ(interface_->invoke(a_), kLiteRtStatusOk);
  expect_device(output_.device_ptr, 1.0f, 0.0f);

  {
    ScopedEnvironment immediate("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "0");
    write(input_info, 9.0f);
    expect_device(input_.device_ptr, 9.0f, 1.0f);
    ASSERT_EQ(interface_->invoke(a_), kLiteRtStatusOk);
    expect_host(output_info, 10.0f);
  }

  EXPECT_EQ(interface_->invocation_context_destroy(a_), kLiteRtStatusOk);
  contexts_.clear();
  EXPECT_EQ(handlers->destroy_func(input_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(output_info), kLiteRtStatusOk);
  input_.device_ptr = output_.device_ptr = nullptr;
}

void CUDART_CB HoldTheStream(void*) {
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

// LiteRT-LM clears a CUDA tensor buffer and then writes it (the vision
// encoder's input patches). The clear must have landed when the next
// invocation uploads the write, whatever else the device is busy with: a
// blocking stream's work holds the default stream back here.
TEST_F(AotEngineResidencyTest, AClearLandsBeforeTheWriteThatFollowsIt) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  const auto* handlers = tensor_buffer_handlers_def_;
  ASSERT_NE(handlers, nullptr);
  ASSERT_EQ(cudaFree(input_.device_ptr), cudaSuccess);
  ASSERT_EQ(cudaFree(output_.device_ptr), cudaSuccess);
  input_.device_ptr = output_.device_ptr = nullptr;
  auto type = TensorType();
  HwMemoryInfoPtr input_info = nullptr;
  HwMemoryInfoPtr output_info = nullptr;
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                  kBytes, kBytes, &input_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                  kBytes, kBytes, &output_info),
            kLiteRtStatusOk);
  input_.device_ptr = input_info->memory_handle;
  output_.device_ptr = output_info->memory_handle;
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());
  auto bytes = BuildBytecode("a", 1.0f, false);
  ASSERT_TRUE(bytes) << bytes.Error().Message();
  ASSERT_EQ(CreateContext(*bytes, "a", &a_), kLiteRtStatusOk);
  Bind(a_);
  ASSERT_FALSE(HasFatalFailure());

  cudaStream_t busy = nullptr;
  ASSERT_EQ(cudaStreamCreate(&busy), cudaSuccess);
  ASSERT_EQ(cudaLaunchHostFunc(busy, HoldTheStream, nullptr), cudaSuccess);
  ASSERT_EQ(handlers->clear_func(input_info), kLiteRtStatusOk);
  void* host = nullptr;
  ASSERT_EQ(
      handlers->lock_func(input_info, kLiteRtTensorBufferLockModeWrite, &host),
      kLiteRtStatusOk);
  ASSERT_NE(host, nullptr);
  for (int i = 0; i < kElements; ++i) {
    static_cast<float*>(host)[i] = 5.0f + i;
  }
  ASSERT_EQ(handlers->unlock_func(input_info), kLiteRtStatusOk);
  ASSERT_EQ(interface_->invoke(a_), kLiteRtStatusOk);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(busy), cudaSuccess);
  std::array<float, kElements> device;
  ASSERT_EQ(cudaMemcpy(device.data(), input_.device_ptr, kBytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (int i = 0; i < kElements; ++i) {
    EXPECT_FLOAT_EQ(device[i], 5.0f + i) << i;
  }

  EXPECT_EQ(interface_->invocation_context_destroy(a_), kLiteRtStatusOk);
  contexts_.clear();
  EXPECT_EQ(handlers->destroy_func(input_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(output_info), kLiteRtStatusOk);
  input_.device_ptr = output_.device_ptr = nullptr;
}

TEST_F(AotEngineResidencyTest, DefaultEagerModeDoesNotReopenArtifacts) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  PreparePair();
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(unlink((directory_ + "/a.bin").c_str()), 0);
  ASSERT_EQ(unlink((directory_ + "/b.bin").c_str()), 0);
  Run(a_, 0.0f, 1.0f);
  Run(b_, 0.0f, 2.0f);
  Run(a_, 10.0f, 1.0f);
}

TEST_F(AotEngineResidencyTest, KeepsOneVariantOfAPlanResident) {
  // Two plans refitted with the same constants stand for a partition compiled
  // for two input sizes (a vision encoder's signatures). Creating the second
  // evicts the first (keeping its runtime cache); the first is reloaded from
  // its artifact when it runs, and both then stay resident.
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  ScopedEnvironment cache("LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR",
                          directory_.c_str());
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());
  std::array<std::string, 2> paths;
  std::array<std::string, 2> cache_paths;
  std::array<LiteRtDispatchInvocationContext, 2> variants = {nullptr, nullptr};
  for (int i = 0; i < 2; ++i) {
    const char* name = i == 0 ? "a" : "b";
    auto bytes = BuildBytecode(name, 3.0f, /*stripped=*/true);
    ASSERT_TRUE(bytes) << bytes.Error().Message();
    paths[i] = directory_ + "/" + name + ".bin";
    ASSERT_TRUE(Write(paths[i], *bytes));
    auto locator = Locator(paths[i], *bytes);
    ASSERT_TRUE(locator) << locator.Error().Message();
    const auto fingerprint =
        FingerprintTensorRtAotArtifact(bytes->data(), bytes->size());
    char key[33];
    std::snprintf(key, sizeof(key), "%016llx%016llx",
                  static_cast<unsigned long long>(fingerprint.low),
                  static_cast<unsigned long long>(fingerprint.high));
    cache_paths[i] =
        directory_ + "/" + name + "_" + key + ".trt_rtx_runtime_cache";
    paths_.push_back(cache_paths[i]);
    ASSERT_EQ(CreateContext(*locator, name, &variants[i]), kLiteRtStatusOk);
    Bind(variants[i]);
    ASSERT_FALSE(HasFatalFailure());
  }
  // The evicted variant kept the runtime cache of its execution context,
  // though it never ran, as an eager context does at its destruction.
  struct stat status{};
  EXPECT_EQ(stat(cache_paths[0].c_str(), &status), 0);
  // The last variant created is resident: it runs without its artifact.
  const std::string saved = directory_ + "/saved.bin";
  paths_.push_back(saved);
  ASSERT_EQ(rename(paths[1].c_str(), saved.c_str()), 0);
  Run(variants[1], 0.0f, 3.0f);
  ASSERT_EQ(rename(saved.c_str(), paths[1].c_str()), 0);
  // The first was evicted: it needs its artifact.
  ASSERT_EQ(rename(paths[0].c_str(), saved.c_str()), 0);
  EXPECT_EQ(interface_->invoke(variants[0]), kLiteRtStatusErrorFileIO);
  ASSERT_EQ(rename(saved.c_str(), paths[0].c_str()), 0);
  Run(variants[0], 10.0f, 3.0f);
  // Reloaded, it stays resident beside the other.
  ASSERT_EQ(unlink(paths[0].c_str()), 0);
  ASSERT_EQ(unlink(paths[1].c_str()), 0);
  Run(variants[1], 20.0f, 3.0f);
  Run(variants[0], 30.0f, 3.0f);
  Run(variants[1], 40.0f, 3.0f);
}

TEST_F(AotEngineResidencyTest, NamesTheRuntimeCacheByTheArtifactFingerprint) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  ScopedEnvironment cache("LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR",
                          directory_.c_str());
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());
  auto bytes = BuildBytecode("a", 1.0f, false);
  ASSERT_TRUE(bytes) << bytes.Error().Message();
  const std::string artifact = directory_ + "/a.bin";
  ASSERT_TRUE(Write(artifact, *bytes));
  auto locator = Locator(artifact, *bytes);
  ASSERT_TRUE(locator) << locator.Error().Message();
  // The cache is named as the artifact's writer names the artifact: by the
  // fingerprint of the artifact's bytes, which the locator carries.
  const auto fingerprint =
      FingerprintTensorRtAotArtifact(bytes->data(), bytes->size());
  char key[33];
  std::snprintf(key, sizeof(key), "%016llx%016llx",
                static_cast<unsigned long long>(fingerprint.low),
                static_cast<unsigned long long>(fingerprint.high));
  const std::string cache_path =
      directory_ + "/a_" + key + ".trt_rtx_runtime_cache";
  paths_.push_back(cache_path);
  ASSERT_EQ(CreateContext(*locator, "a", &a_), kLiteRtStatusOk);
  Bind(a_);
  ASSERT_FALSE(HasFatalFailure());
  Run(a_, 0.0f, 1.0f);
  struct stat status{};
  EXPECT_NE(stat(cache_path.c_str(), &status), 0);
  // The engine's cache is written when its context goes.
  ASSERT_EQ(interface_->invocation_context_destroy(a_), kLiteRtStatusOk);
  contexts_.clear();
  ASSERT_EQ(stat(cache_path.c_str(), &status), 0);
  EXPECT_GT(status.st_size, 0);
}

TEST_F(AotEngineResidencyTest, RejectsNonAotBacking) {
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());
  auto bytes = BuildBytecode("a", 1.0f, false);
  ASSERT_TRUE(bytes) << bytes.Error().Message();
  LiteRtDispatchInvocationContext context = nullptr;
  EXPECT_EQ(CreateContext(*bytes, "a", &context),
            kLiteRtStatusErrorUnsupported);
}

TEST_F(AotEngineResidencyTest, UnusedContextsCanOutliveDeviceContext) {
  PreparePair();
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
  device_ = nullptr;
  // TearDown destroys only metadata-probed, nonresident contexts. Their new
  // residency bookkeeping must not access the now-destroyed device context.
}

TEST_F(AotEngineResidencyTest, EnforcesValueCacheStridesAcrossReloads) {
  CheckValueCacheContract(/*lazy=*/true);
}

TEST_F(AotEngineResidencyTest, EnforcesValueCacheStridesInDefaultEagerMode) {
  CheckValueCacheContract(/*lazy=*/false);
}

TEST_F(AotEngineResidencyTest,
       RefitFailureReleasesEngineAndAllowsOtherInvocations) {
  PreparePair();
  ASSERT_FALSE(HasFatalFailure());
  auto bytes = BuildBytecode("bad", 3.0f, true);
  ASSERT_TRUE(bytes) << bytes.Error().Message();
  auto parsed = ParseTensorRtBytecode(bytes->data(), bytes->size(), "bad");
  ASSERT_TRUE(parsed) << parsed.Error().Message();
  // The serialized engine is valid, but the external refit weight has the
  // wrong count. Metadata probing succeeds; execution-time refit must fail.
  TensorRtSharedWeight wrong_weight{
      TensorRtWeightDataType::kFloat, kElements - 1,
      std::vector<uint8_t>((kElements - 1) * sizeof(float))};
  TensorRtBundleEntry entry{"bad",
                            parsed->input_names,
                            parsed->output_names,
                            parsed->engine_data,
                            parsed->engine_size,
                            nullptr,
                            {{"bias", 0}}};
  auto invalid_refit = PackTensorRtSharedWeightShard({wrong_weight}, entry);
  ASSERT_TRUE(invalid_refit) << invalid_refit.Error().Message();
  const std::string bad_path = directory_ + "/bad.bin";
  ASSERT_TRUE(Write(bad_path, *invalid_refit));
  auto locator = Locator(bad_path, *invalid_refit);
  ASSERT_TRUE(locator) << locator.Error().Message();
  LiteRtDispatchInvocationContext bad = nullptr;
  ASSERT_EQ(CreateContext(*locator, "bad", &bad), kLiteRtStatusOk);
  Bind(bad);
  ASSERT_FALSE(HasFatalFailure());
  Run(a_, 0.0f, 1.0f);
  EXPECT_EQ(interface_->invoke(bad), kLiteRtStatusErrorInvalidArgument);
  Run(b_, 10.0f, 2.0f);
  EXPECT_EQ(interface_->invoke(bad), kLiteRtStatusErrorInvalidArgument);
  Run(a_, 20.0f, 1.0f);
}

// A decode step that awaits the runtime's token table has it copied to the
// device once it runs in a long loop (32 invocations in a row), by a thread
// of the dispatch's: the steps go on meanwhile, one of them takes the table,
// and the table stays on the device when the step's context goes.
TEST_F(AotEngineResidencyTest, CopiesATokenTableBesideALongDecodeLoop) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  constexpr uint32_t kDim = 4 << 20;
  const std::vector<uint8_t> table(static_cast<size_t>(kElements) * kDim / 2,
                                   0x21);
  const std::vector<float> scales(kElements, 0.5f);
  size_t free_before = 0;
  size_t total = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_before, &total), cudaSuccess);
  CreateStepAwaitingTable(kDim, table.data(), scales);
  ASSERT_FALSE(HasFatalFailure());
  const int64_t registered = DeviceBytesSince(free_before);
  // Most of the table's bytes: the device rounds its allocations.
  const int64_t table_bytes = static_cast<int64_t>(table.size()) * 7 / 8;
  for (int step = 0; step < 31; ++step) {
    Run(a_, step, 1.0f);
    ASSERT_FALSE(HasFatalFailure());
  }
  const int64_t before_copy = DeviceBytesSince(free_before);
  EXPECT_LT(before_copy - registered, table_bytes / 2);
  // The step says when its feed is set up over the table.
  bool taken = false;
  for (int step = 31; step < 6000 && !taken; ++step) {
    testing::internal::CaptureStderr();
    Run(a_, step, 1.0f);
    const std::string log = testing::internal::GetCapturedStderr();
    std::fputs(log.c_str(), stderr);
    ASSERT_FALSE(HasFatalFailure());
    taken = log.find("step feed ready") != std::string::npos;
    if (!taken) usleep(10000);
  }
  EXPECT_TRUE(taken);
  EXPECT_GE(DeviceBytesSince(free_before) - before_copy, table_bytes);
  Run(a_, 0.0f, 1.0f);
  ASSERT_EQ(interface_->invocation_context_destroy(a_), kLiteRtStatusOk);
  contexts_.clear();
  EXPECT_GE(DeviceBytesSince(free_before), table_bytes);
}

// A copy in flight when the step's context goes is stopped there: the
// caller's table, which lives as long as its model, is not read afterwards,
// and nothing of it stays on the device.
TEST_F(AotEngineResidencyTest, StopsATokenTableCopyWhenItsContextGoes) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  // A gigabyte: its copy takes a tenth of a second at least.
  constexpr uint32_t kDim = 64 << 20;
  const size_t table_bytes = static_cast<size_t>(kElements) * kDim / 2;
  void* table = mmap(nullptr, table_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(table, MAP_FAILED);
  const std::vector<float> scales(kElements, 0.5f);
  size_t free_before = 0;
  size_t total = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_before, &total), cudaSuccess);
  CreateStepAwaitingTable(kDim, table, scales);
  ASSERT_FALSE(HasFatalFailure());
  // The 32nd step starts the copy, and the context goes while it runs.
  for (int step = 0; step < 32; ++step) {
    Run(a_, step, 1.0f);
    ASSERT_FALSE(HasFatalFailure());
  }
  ASSERT_EQ(interface_->invocation_context_destroy(a_), kLiteRtStatusOk);
  contexts_.clear();
  // A read of the table from here on faults.
  ASSERT_EQ(munmap(table, table_bytes), 0);
  EXPECT_LT(DeviceBytesSince(free_before),
            static_cast<int64_t>(table_bytes / 2));
}

// Multi-row verify top-k selection fused into Invoke(): matches direct
// selection (=0), takes fused candidates in steady state, and falls back on
// host writes to logits, k changes, or a greedy sampler uploading a host write.
TEST_F(AotEngineResidencyTest,
       FusedTopKMatchesDirectAndFallsBackOnHostWriteOrKChange) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  ScopedEnvironment deferred("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1");
  const auto* handlers = tensor_buffer_handlers_def_;
  ASSERT_NE(handlers, nullptr);

  constexpr int kRows = 5;
  constexpr int kVocab = 64;
  constexpr size_t kTotal = static_cast<size_t>(kRows) * kVocab;
  constexpr size_t kLogitsBytes = kTotal * sizeof(float);

  // Build a simple [1, 5, 64] FP32 engine: output = input + 1.0f.
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger_));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(network, nullptr);
  ASSERT_NE(config, nullptr);
  const nvinfer1::Dims dims{3, {1, kRows, kVocab}};
  std::vector<float> ones(kTotal, 1.0f);
  nvinfer1::Weights weights{nvinfer1::DataType::kFLOAT, ones.data(),
                            static_cast<int64_t>(ones.size())};
  auto* in_tensor =
      network->addInput("input", nvinfer1::DataType::kFLOAT, dims);
  auto* bias_tensor = network->addConstant(dims, weights);
  ASSERT_NE(in_tensor, nullptr);
  ASSERT_NE(bias_tensor, nullptr);
  auto* sum = network->addElementWise(*in_tensor, *bias_tensor->getOutput(0),
                                      nvinfer1::ElementWiseOperation::kSUM);
  ASSERT_NE(sum, nullptr);
  sum->getOutput(0)->setName("output");
  network->markOutput(*sum->getOutput(0));
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  auto bytecode = PackTensorRtBytecode("verify_topk", {"input"}, {"output"},
                                       serialized->data(), serialized->size());
  ASSERT_TRUE(bytecode) << bytecode.Error().Message();

  LiteRtRankedTensorType logits_type{};
  logits_type.element_type = kLiteRtElementTypeFloat32;
  logits_type.layout = LiteRtLayout{3, false, {1, kRows, kVocab}, {}};

  HwMemoryInfoPtr in_info = nullptr;
  HwMemoryInfoPtr out_info = nullptr;
  ASSERT_EQ(
      handlers->create_func(nullptr, nullptr, &logits_type, kCudaBufferType,
                            kLogitsBytes, kLogitsBytes, &in_info),
      kLiteRtStatusOk);
  ASSERT_EQ(
      handlers->create_func(nullptr, nullptr, &logits_type, kCudaBufferType,
                            kLogitsBytes, kLogitsBytes, &out_info),
      kLiteRtStatusOk);

  TestBuffer in_buf{in_info->memory_handle, logits_type, kLogitsBytes};
  TestBuffer out_buf{out_info->memory_handle, logits_type, kLogitsBytes};

  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());
  LiteRtDispatchInvocationContext ctx = nullptr;
  ASSERT_EQ(CreateContext(*bytecode, "verify_topk", &ctx), kLiteRtStatusOk);
  LiteRtTensorBufferHandle in_handle = 0;
  LiteRtTensorBufferHandle out_handle = 0;
  ASSERT_EQ(
      interface_->register_tensor_buffer(device_, in_buf.handle(), &in_handle),
      kLiteRtStatusOk);
  ASSERT_EQ(interface_->register_tensor_buffer(device_, out_buf.handle(),
                                               &out_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(ctx, 0, in_handle), kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(ctx, 0, out_handle), kLiteRtStatusOk);

  LiteRtDispatchNvidiaTopKCandidates fused_sel = nullptr;
  LiteRtDispatchNvidiaTopKCandidates direct_sel = nullptr;
  LiteRtDispatchNvidiaGreedySampler greedy = nullptr;
  {
    ScopedEnvironment on("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "1");
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&fused_sel),
              kLiteRtStatusOk);
  }
  {
    ScopedEnvironment off("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&direct_sel),
              kLiteRtStatusOk);
  }
  ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerCreate(&greedy), kLiteRtStatusOk);

  auto write_input = [&](int step) {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(in_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kVocab; ++c) {
        data[r * kVocab + c] =
            static_cast<float>((c * 17 + r * 7 + step * 11) % kVocab);
      }
    }
    ASSERT_EQ(handlers->unlock_func(in_info), kLiteRtStatusOk);
  };

  auto check_select = [&](int k) {
    const size_t slots = static_cast<size_t>(kRows) * k;
    std::vector<int32_t> f_ids(slots), d_ids(slots);
    std::vector<float> f_vals(slots), d_vals(slots);
    std::vector<int32_t> f_flags(kRows), d_flags(kRows);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  fused_sel, out_buf.handle(), kRows, kVocab, k, f_ids.data(),
                  f_vals.data(), f_flags.data()),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  direct_sel, out_buf.handle(), kRows, kVocab, k, d_ids.data(),
                  d_vals.data(), d_flags.data()),
              kLiteRtStatusOk);
    EXPECT_EQ(f_ids, d_ids) << "k=" << k;
    EXPECT_EQ(f_vals, d_vals) << "k=" << k;
    EXPECT_EQ(f_flags, d_flags) << "k=" << k;
  };

  // Round 1 (register), Round 2 (taken), Round 3 (taken).
  for (int step = 1; step <= 3; ++step) {
    write_input(step);
    ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
    check_select(8);
  }

  // Round 4: host write to logits falls back and sees written values.
  write_input(4);
  ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
  {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(out_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    std::fill_n(data, kTotal, -5.0f);
    for (int r = 0; r < kRows; ++r) {
      data[r * kVocab + (3 + r)] = 100.0f;
    }
    ASSERT_EQ(handlers->unlock_func(out_info), kLiteRtStatusOk);
  }
  check_select(8);

  // Round 5: k changes (8 -> 4), falls back and re-registers k=4.
  write_input(5);
  ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
  check_select(4);

  // Round 6: steady state at k=4 (taken).
  write_input(6);
  ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
  check_select(4);

  // Round 7: host write uploaded by SampleNvidiaGreedy invalidates fused top-k.
  write_input(7);
  ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
  {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(out_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    std::fill_n(data, kTotal, -2.0f);
    for (int r = 0; r < kRows; ++r) {
      data[r * kVocab + (20 + r)] = 200.0f;
    }
    ASSERT_EQ(handlers->unlock_func(out_info), kLiteRtStatusOk);
  }
  std::array<int32_t, kRows> greedy_ids{};
  ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                greedy, out_buf.handle(), kRows, kVocab, greedy_ids.data()),
            kLiteRtStatusOk);
  for (int r = 0; r < kRows; ++r) EXPECT_EQ(greedy_ids[r], 20 + r);
  check_select(4);

  // Round 8: host write uploaded by direct_sel (FUSED_TOPK=0) BEFORE fused_sel
  // runs must also forget fused_sel's pre-write entry so fused_sel sees the
  // written logits.
  write_input(8);
  ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
  {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(out_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    std::fill_n(data, kTotal, -3.0f);
    for (int r = 0; r < kRows; ++r) {
      data[r * kVocab + (10 + r)] = 300.0f;
    }
    ASSERT_EQ(handlers->unlock_func(out_info), kLiteRtStatusOk);
  }
  {
    const size_t slots = static_cast<size_t>(kRows) * 4;
    std::vector<int32_t> d_ids(slots), f_ids(slots);
    std::vector<float> d_vals(slots), f_vals(slots);
    std::vector<int32_t> d_flags(kRows), f_flags(kRows);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  direct_sel, out_buf.handle(), kRows, kVocab, 4, d_ids.data(),
                  d_vals.data(), d_flags.data()),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  fused_sel, out_buf.handle(), kRows, kVocab, 4, f_ids.data(),
                  f_vals.data(), f_flags.data()),
              kLiteRtStatusOk);
    EXPECT_EQ(f_ids, d_ids);
    EXPECT_EQ(f_vals, d_vals);
    EXPECT_EQ(f_flags, d_flags);
    for (int r = 0; r < kRows; ++r) EXPECT_EQ(f_ids[r * 4], 10 + r);
  }

  testing::internal::CaptureStderr();
  LiteRtDispatchNvidiaTopKCandidatesDestroy(fused_sel);
  const std::string log = testing::internal::GetCapturedStderr();
  std::fputs(log.c_str(), stderr);
  EXPECT_NE(log.find("fused top-k: 3 taken, 2 fallbacks"), std::string::npos);

  LiteRtDispatchNvidiaTopKCandidatesDestroy(direct_sel);
  LiteRtDispatchNvidiaGreedySamplerDestroy(greedy);
  EXPECT_EQ(interface_->invocation_context_destroy(ctx), kLiteRtStatusOk);
  contexts_.clear();
  EXPECT_EQ(handlers->destroy_func(in_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(out_info), kLiteRtStatusOk);
}

}  // namespace
}  // namespace litert::nvidia
