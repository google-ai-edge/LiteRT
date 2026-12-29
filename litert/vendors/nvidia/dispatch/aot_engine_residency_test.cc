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

  // The columns of a TopKStep's logits.
  static constexpr int kTopKVocab = 64;

  // A step whose logits a top-k selector reads: FP32 [1, rows, kTopKVocab],
  // its input + 1, between CUDA tensor buffers of the dispatch, with a
  // selector that fuses its selection into the step's invocations and one
  // that never does (LITERT_NVIDIA_DISPATCH_FUSED_TOPK=0). The dispatch knows
  // the buffers by their addresses: a TopKStep stays where it is created.
  struct TopKStep {
    int rows = 0;
    std::vector<uint8_t> bytecode;
    HwMemoryInfoPtr in_info = nullptr;
    HwMemoryInfoPtr out_info = nullptr;
    TestBuffer in_buf;
    TestBuffer out_buf;
    LiteRtDispatchInvocationContext context = nullptr;
    LiteRtDispatchNvidiaTopKCandidates fused_sel = nullptr;
    LiteRtDispatchNvidiaTopKCandidates direct_sel = nullptr;
  };

  // Builds the engine of `step`, named `name`, initializes the dispatch and
  // creates the step's buffers, context and selectors.
  void CreateTopKStep(const char* name, int rows, TopKStep* step) {
    const auto* handlers = tensor_buffer_handlers_def_;
    ASSERT_NE(handlers, nullptr);
    step->rows = rows;
    const size_t total = static_cast<size_t>(rows) * kTopKVocab;
    const size_t logits_bytes = total * sizeof(float);

    // A simple [1, rows, kTopKVocab] FP32 engine: output = input + 1.0f.
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger_));
    ASSERT_NE(builder, nullptr);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(network, nullptr);
    ASSERT_NE(config, nullptr);
    const nvinfer1::Dims dims{3, {1, rows, kTopKVocab}};
    std::vector<float> ones(total, 1.0f);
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
    auto bytecode = PackTensorRtBytecode(
        name, {"input"}, {"output"}, serialized->data(), serialized->size());
    ASSERT_TRUE(bytecode) << bytecode.Error().Message();
    step->bytecode = std::move(*bytecode);

    LiteRtRankedTensorType logits_type{};
    logits_type.element_type = kLiteRtElementTypeFloat32;
    logits_type.layout = LiteRtLayout{3, false, {1, rows, kTopKVocab}, {}};

    ASSERT_EQ(
        handlers->create_func(nullptr, nullptr, &logits_type, kCudaBufferType,
                              logits_bytes, logits_bytes, &step->in_info),
        kLiteRtStatusOk);
    ASSERT_EQ(
        handlers->create_func(nullptr, nullptr, &logits_type, kCudaBufferType,
                              logits_bytes, logits_bytes, &step->out_info),
        kLiteRtStatusOk);
    step->in_buf =
        TestBuffer{step->in_info->memory_handle, logits_type, logits_bytes};
    step->out_buf =
        TestBuffer{step->out_info->memory_handle, logits_type, logits_bytes};

    runtime_.get_environment_options = [](LiteRtEnvironment,
                                          LiteRtEnvironmentOptions*) {
      return kLiteRtStatusErrorNotFound;
    };
    ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    initialized_ = true;
    CreateDevice();
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(CreateContext(step->bytecode, name, &step->context),
              kLiteRtStatusOk);
    LiteRtTensorBufferHandle in_handle = 0;
    LiteRtTensorBufferHandle out_handle = 0;
    ASSERT_EQ(interface_->register_tensor_buffer(device_, step->in_buf.handle(),
                                                 &in_handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->register_tensor_buffer(
                  device_, step->out_buf.handle(), &out_handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_input(step->context, 0, in_handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(step->context, 0, out_handle),
              kLiteRtStatusOk);

    {
      ScopedEnvironment on("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "1");
      ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&step->fused_sel),
                kLiteRtStatusOk);
    }
    {
      ScopedEnvironment off("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
      ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&step->direct_sel),
                kLiteRtStatusOk);
    }
  }

  // Writes the input of `step` through a host lock: values that differ by
  // row, by column and by `seed`.
  void WriteTopKInput(const TopKStep& step, int seed) {
    const auto* handlers = tensor_buffer_handlers_def_;
    void* host = nullptr;
    ASSERT_EQ(handlers->lock_func(step.in_info,
                                  kLiteRtTensorBufferLockModeWrite, &host),
              kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    for (int r = 0; r < step.rows; ++r) {
      for (int c = 0; c < kTopKVocab; ++c) {
        data[r * kTopKVocab + c] =
            static_cast<float>((c * 17 + r * 7 + seed * 11) % kTopKVocab);
      }
    }
    ASSERT_EQ(handlers->unlock_func(step.in_info), kLiteRtStatusOk);
  }

  // Overwrites the logits of `step` through a host lock, as a constraint's
  // mask does: `fill` everywhere but `peak` at column `first_peak` + row.
  void WriteTopKLogits(const TopKStep& step, float fill, int first_peak,
                       float peak) {
    const auto* handlers = tensor_buffer_handlers_def_;
    void* host = nullptr;
    ASSERT_EQ(handlers->lock_func(step.out_info,
                                  kLiteRtTensorBufferLockModeWrite, &host),
              kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    std::fill_n(data, static_cast<size_t>(step.rows) * kTopKVocab, fill);
    for (int r = 0; r < step.rows; ++r) {
      data[r * kTopKVocab + (first_peak + r)] = peak;
    }
    ASSERT_EQ(handlers->unlock_func(step.out_info), kLiteRtStatusOk);
  }

  // Selects the top `k` of the logits of `step` with the selector that
  // fuses, then with the one that does not, and expects the same candidates
  // of both. `fused_ids` (null: not asked) receives the first one's ids.
  void ExpectFusedTopKMatchesDirect(TopKStep* step, int k,
                                    std::vector<int32_t>* fused_ids = nullptr) {
    if (fused_ids != nullptr) {
      fused_ids->clear();
    }
    const size_t slots = static_cast<size_t>(step->rows) * k;
    std::vector<int32_t> f_ids(slots), d_ids(slots);
    std::vector<float> f_vals(slots), d_vals(slots);
    std::vector<int32_t> f_flags(step->rows), d_flags(step->rows);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  step->fused_sel, step->out_buf.handle(), step->rows,
                  kTopKVocab, k, f_ids.data(), f_vals.data(), f_flags.data()),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  step->direct_sel, step->out_buf.handle(), step->rows,
                  kTopKVocab, k, d_ids.data(), d_vals.data(), d_flags.data()),
              kLiteRtStatusOk);
    EXPECT_EQ(f_ids, d_ids) << "k=" << k;
    EXPECT_EQ(f_vals, d_vals) << "k=" << k;
    EXPECT_EQ(f_flags, d_flags) << "k=" << k;
    if (fused_ids != nullptr) {
      *fused_ids = f_ids;
    }
  }

  // Destroys the selectors of `step`. Returns the log of the one that fuses,
  // which counts the calls that took an invocation's candidates and those
  // that fell back.
  std::string DestroyTopKSelectors(TopKStep* step) {
    testing::internal::CaptureStderr();
    LiteRtDispatchNvidiaTopKCandidatesDestroy(step->fused_sel);
    const std::string log = testing::internal::GetCapturedStderr();
    std::fputs(log.c_str(), stderr);
    LiteRtDispatchNvidiaTopKCandidatesDestroy(step->direct_sel);
    step->fused_sel = nullptr;
    step->direct_sel = nullptr;
    return log;
  }

  // Destroys the context and the buffers of `step`.
  void DestroyTopKStep(TopKStep* step) {
    const auto* handlers = tensor_buffer_handlers_def_;
    EXPECT_EQ(interface_->invocation_context_destroy(step->context),
              kLiteRtStatusOk);
    contexts_.clear();
    EXPECT_EQ(handlers->destroy_func(step->in_info), kLiteRtStatusOk);
    EXPECT_EQ(handlers->destroy_func(step->out_info), kLiteRtStatusOk);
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
  constexpr int kRows = 5;
  TopKStep verify;
  CreateTopKStep("verify_topk", kRows, &verify);
  ASSERT_FALSE(HasFatalFailure());
  LiteRtDispatchNvidiaGreedySampler greedy = nullptr;
  ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerCreate(&greedy), kLiteRtStatusOk);

  // Round 1 (register), Round 2 (taken), Round 3 (taken).
  for (int round = 1; round <= 3; ++round) {
    WriteTopKInput(verify, round);
    ASSERT_EQ(interface_->invoke(verify.context), kLiteRtStatusOk);
    ExpectFusedTopKMatchesDirect(&verify, 8);
  }

  // Round 4: host write to logits falls back and sees written values.
  WriteTopKInput(verify, 4);
  ASSERT_EQ(interface_->invoke(verify.context), kLiteRtStatusOk);
  WriteTopKLogits(verify, -5.0f, /*first_peak=*/3, 100.0f);
  ExpectFusedTopKMatchesDirect(&verify, 8);

  // Round 5: k changes (8 -> 4), falls back and re-registers k=4.
  WriteTopKInput(verify, 5);
  ASSERT_EQ(interface_->invoke(verify.context), kLiteRtStatusOk);
  ExpectFusedTopKMatchesDirect(&verify, 4);

  // Round 6: steady state at k=4 (taken).
  WriteTopKInput(verify, 6);
  ASSERT_EQ(interface_->invoke(verify.context), kLiteRtStatusOk);
  ExpectFusedTopKMatchesDirect(&verify, 4);

  // Round 7: host write uploaded by SampleNvidiaGreedy invalidates fused top-k.
  WriteTopKInput(verify, 7);
  ASSERT_EQ(interface_->invoke(verify.context), kLiteRtStatusOk);
  WriteTopKLogits(verify, -2.0f, /*first_peak=*/20, 200.0f);
  std::array<int32_t, kRows> greedy_ids{};
  ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                greedy, verify.out_buf.handle(), kRows, kTopKVocab,
                greedy_ids.data()),
            kLiteRtStatusOk);
  for (int r = 0; r < kRows; ++r) EXPECT_EQ(greedy_ids[r], 20 + r);
  ExpectFusedTopKMatchesDirect(&verify, 4);

  // Round 8: host write uploaded by direct_sel (FUSED_TOPK=0) BEFORE fused_sel
  // runs must also forget fused_sel's pre-write entry so fused_sel sees the
  // written logits.
  WriteTopKInput(verify, 8);
  ASSERT_EQ(interface_->invoke(verify.context), kLiteRtStatusOk);
  WriteTopKLogits(verify, -3.0f, /*first_peak=*/10, 300.0f);
  {
    const size_t slots = static_cast<size_t>(kRows) * 4;
    std::vector<int32_t> d_ids(slots), f_ids(slots);
    std::vector<float> d_vals(slots), f_vals(slots);
    std::vector<int32_t> d_flags(kRows), f_flags(kRows);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  verify.direct_sel, verify.out_buf.handle(), kRows, kTopKVocab,
                  4, d_ids.data(), d_vals.data(), d_flags.data()),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                  verify.fused_sel, verify.out_buf.handle(), kRows, kTopKVocab,
                  4, f_ids.data(), f_vals.data(), f_flags.data()),
              kLiteRtStatusOk);
    EXPECT_EQ(f_ids, d_ids);
    EXPECT_EQ(f_vals, d_vals);
    EXPECT_EQ(f_flags, d_flags);
    for (int r = 0; r < kRows; ++r) EXPECT_EQ(f_ids[r * 4], 10 + r);
  }

  const std::string log = DestroyTopKSelectors(&verify);
  EXPECT_NE(log.find("fused top-k: 3 taken, 2 fallbacks"), std::string::npos);

  LiteRtDispatchNvidiaGreedySamplerDestroy(greedy);
  DestroyTopKStep(&verify);
}

// Top-k selection of a decode step's single row, which no step feed serves,
// fused into Invoke(): matches direct selection (=0) at every step, takes
// fused candidates in steady state, falls back on a host write to the logits
// and stays out of the invocations while the writes go on, falls back on a k
// change, and stops once the selector no longer asks for the candidates.
TEST_F(AotEngineResidencyTest,
       SingleRowFusedTopKMatchesDirectAndStaysOffWhileTheHostWritesLogits) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  ScopedEnvironment deferred("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1");
  TopKStep decode;
  CreateTopKStep("decode_topk", /*rows=*/1, &decode);
  ASSERT_FALSE(HasFatalFailure());
  int round = 0;
  const auto invoke = [&] {
    WriteTopKInput(decode, ++round);
    ASSERT_EQ(interface_->invoke(decode.context), kLiteRtStatusOk);
  };

  // Round 1 (register), Round 2 (taken), Round 3 (taken).
  for (int i = 0; i < 3; ++i) {
    invoke();
    ExpectFusedTopKMatchesDirect(&decode, 8);
  }

  // Round 4: host write to logits (a constraint's mask) falls back, sees the
  // written values and forgets the logits.
  std::vector<int32_t> ids;
  invoke();
  WriteTopKLogits(decode, -5.0f, /*first_peak=*/3, 100.0f);
  ExpectFusedTopKMatchesDirect(&decode, 8, &ids);
  ASSERT_EQ(ids.size(), 8u);
  EXPECT_EQ(ids[0], 3);

  // Round 5: another host write finds the logits unregistered, which is no
  // fallback, and leaves them so.
  invoke();
  WriteTopKLogits(decode, -4.0f, /*first_peak=*/9, 50.0f);
  ExpectFusedTopKMatchesDirect(&decode, 8, &ids);
  ASSERT_EQ(ids.size(), 8u);
  EXPECT_EQ(ids[0], 9);

  // Round 6: a step without a host write registers again. Round 7 (taken).
  for (int i = 0; i < 2; ++i) {
    invoke();
    ExpectFusedTopKMatchesDirect(&decode, 8);
  }

  // Round 8: k changes (8 -> 4), falls back and re-registers k=4. Round 9
  // (taken).
  for (int i = 0; i < 2; ++i) {
    invoke();
    ExpectFusedTopKMatchesDirect(&decode, 4);
  }

  // Rounds 10 to 12: no selection call. Two invocations select candidates
  // that nobody asks for, and the third forgets the logits: the call after it
  // finds them unregistered (nothing taken, no fallback) and registers again.
  for (int i = 0; i < 3; ++i) {
    invoke();
  }
  ExpectFusedTopKMatchesDirect(&decode, 4);

  // Round 13 (taken).
  invoke();
  ExpectFusedTopKMatchesDirect(&decode, 4);

  const std::string log = DestroyTopKSelectors(&decode);
  EXPECT_NE(log.find("fused top-k: 5 taken, 2 fallbacks"), std::string::npos)
      << log;
  DestroyTopKStep(&decode);
}

// Lazy device-snapshot logits (LITERT_NVIDIA_DISPATCH_LAZY_LOGITS): skips per-
// step D2H logits downloads when the host uses the NVIDIA sampler, serves the
// held step's exact logits on host Read/ReadWrite locks and GPU fallback
// selection even with 2 steps ahead in flight, lets host writes win over the
// snapshot, and recovers cleanly from an embeddings miss.
TEST_F(AotEngineResidencyTest,
       LazyLogitsSnapshotsMatchLegacyPrefetchAndServeHostReads) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  ScopedEnvironment deferred("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1");
  ScopedEnvironment prefetch("LITERT_NVIDIA_DISPATCH_PREFETCH_OUTPUTS", "1");
  ScopedEnvironment step_feed_on("LITERT_NVIDIA_DISPATCH_STEP_FEED", "1");
  const auto* handlers = tensor_buffer_handlers_def_;
  ASSERT_NE(handlers, nullptr);

  constexpr int kDim = 64;
  constexpr size_t kVecBytes = static_cast<size_t>(kDim) * sizeof(float);

  // Build a tiny decode engine: logits[1, 1, 64] = embeddings[1, 1, 64] +
  // float(positions[1]), so every step produces distinct logits whose argmax
  // tracks the token table's peak column.
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger_));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(network, nullptr);
  ASSERT_NE(config, nullptr);
  auto* emb_in = network->addInput("embeddings", nvinfer1::DataType::kFLOAT,
                                   nvinfer1::Dims{3, {1, 1, kDim}});
  auto* pos_in = network->addInput("positions", nvinfer1::DataType::kINT32,
                                   nvinfer1::Dims{1, {1}});
  ASSERT_NE(emb_in, nullptr);
  ASSERT_NE(pos_in, nullptr);
  auto* pos_f32 = network->addCast(*pos_in, nvinfer1::DataType::kFLOAT);
  ASSERT_NE(pos_f32, nullptr);
  auto* pos_3d = network->addShuffle(*pos_f32->getOutput(0));
  ASSERT_NE(pos_3d, nullptr);
  pos_3d->setReshapeDimensions(nvinfer1::Dims{3, {1, 1, 1}});
  auto* sum = network->addElementWise(*emb_in, *pos_3d->getOutput(0),
                                      nvinfer1::ElementWiseOperation::kSUM);
  ASSERT_NE(sum, nullptr);
  sum->getOutput(0)->setName("logits");
  network->markOutput(*sum->getOutput(0));
  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);

  TensorRtStepFeed feed;
  feed.embeddings_port = 0;
  feed.positions_port = 1;
  feed.logits_output_port = 0;
  feed.vocab = kDim;
  feed.dim = kDim;
  feed.table_offset = kTensorRtStepFeedNoTable;
  TensorRtBundleEntry entry{"decode_lazy",
                            {"embeddings", "positions"},
                            {"logits"},
                            serialized->data(),
                            serialized->size()};
  entry.step_feed = &feed;
  auto bytecode = PackTensorRtSharedWeightShard({}, entry);
  ASSERT_TRUE(bytecode) << bytecode.Error().Message();

  // INT4 token table [64, 64]: row t has 7 at column (t + 1) % 64, 0 elsewhere.
  std::vector<uint8_t> table(static_cast<size_t>(kDim) * kDim / 2, 0);
  for (int t = 0; t < kDim; ++t) {
    const size_t idx =
        static_cast<size_t>(t) * kDim + static_cast<size_t>((t + 1) % kDim);
    table[idx / 2] |= static_cast<uint8_t>(7u << ((idx & 1u) * 4u));
  }
  const std::vector<float> scales(kDim, 1.0f);

  runtime_.get_environment_options = [](LiteRtEnvironment,
                                        LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
  };
  ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
            kLiteRtStatusOk);
  initialized_ = true;
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());

  LiteRtRankedTensorType vec_type{};
  vec_type.element_type = kLiteRtElementTypeFloat32;
  vec_type.layout = LiteRtLayout{3, false, {1, 1, kDim}, {}};
  LiteRtRankedTensorType pos_type{};
  pos_type.element_type = kLiteRtElementTypeInt32;
  pos_type.layout = LiteRtLayout{1, false, {1}, {}};

  HwMemoryInfoPtr emb_info = nullptr;
  HwMemoryInfoPtr pos_info = nullptr;
  HwMemoryInfoPtr logits_info = nullptr;
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &vec_type, kCudaBufferType,
                                  kVecBytes, kVecBytes, &emb_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &pos_type, kCudaBufferType,
                                  sizeof(int32_t), sizeof(int32_t), &pos_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &vec_type, kCudaBufferType,
                                  kVecBytes, kVecBytes, &logits_info),
            kLiteRtStatusOk);

  TestBuffer emb_buf{emb_info->memory_handle, vec_type, kVecBytes};
  TestBuffer pos_buf{pos_info->memory_handle, pos_type, sizeof(int32_t)};
  TestBuffer logits_buf{logits_info->memory_handle, vec_type, kVecBytes};

  LiteRtTensorBufferHandle emb_handle = 0;
  LiteRtTensorBufferHandle pos_handle = 0;
  LiteRtTensorBufferHandle logits_handle = 0;
  ASSERT_EQ(interface_->register_tensor_buffer(device_, emb_buf.handle(),
                                               &emb_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->register_tensor_buffer(device_, pos_buf.handle(),
                                               &pos_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->register_tensor_buffer(device_, logits_buf.handle(),
                                               &logits_handle),
            kLiteRtStatusOk);

  LiteRtDispatchNvidiaGreedySampler greedy = nullptr;
  LiteRtDispatchNvidiaTopKCandidates topk = nullptr;
  ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerCreate(&greedy), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&topk), kLiteRtStatusOk);

  auto write_inputs = [&](int token, int32_t position) {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(emb_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    auto* emb = static_cast<float*>(host);
    std::fill_n(emb, kDim, 0.0f);
    emb[(token + 1) % kDim] = 7.0f;
    ASSERT_EQ(handlers->unlock_func(emb_info), kLiteRtStatusOk);

    ASSERT_EQ(
        handlers->lock_func(pos_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    *static_cast<int32_t*>(host) = position;
    ASSERT_EQ(handlers->unlock_func(pos_info), kLiteRtStatusOk);
  };

  auto check_step_logits = [&](const float* host_logits, int expected_token,
                               int32_t position) {
    for (int c = 0; c < kDim; ++c) {
      const float expected =
          static_cast<float>(position) + (c == expected_token ? 7.0f : 0.0f);
      EXPECT_FLOAT_EQ(host_logits[c], expected)
          << "pos=" << position << " c=" << c;
    }
  };

  bool table_registered = false;
  auto run_scenario = [&](bool lazy_logits, bool exercise_host_locks,
                          std::vector<std::vector<float>>* captured_logits,
                          std::string* teardown_log) {
    ScopedEnvironment lazy_env("LITERT_NVIDIA_DISPATCH_LAZY_LOGITS",
                               lazy_logits ? "1" : "0");
    testing::internal::CaptureStderr();
    LiteRtDispatchInvocationContext ctx = nullptr;
    ASSERT_EQ(CreateContext(*bytecode, "decode_lazy", &ctx, /*num_inputs=*/2),
              kLiteRtStatusOk);
    std::string init_log = testing::internal::GetCapturedStderr();
    std::fputs(init_log.c_str(), stderr);
    ASSERT_EQ(interface_->attach_input(ctx, 0, emb_handle), kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_input(ctx, 1, pos_handle), kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(ctx, 0, logits_handle),
              kLiteRtStatusOk);
    if (!table_registered) {
      LiteRtDispatchNvidiaTokenTable record{};
      record.vocab = kDim;
      record.dim = kDim;
      record.bits = 4;
      record.table = table.data();
      record.table_bytes = table.size();
      record.table_fd = -1;
      record.scales = scales.data();
      record.scales_bytes = scales.size() * sizeof(float);
      record.multiplier = 1.0f;
      ASSERT_EQ(LiteRtDispatchNvidiaRegisterTokenTable(&record),
                kLiteRtStatusOk);
      table_registered = true;
    }

    bool ready = init_log.find("step feed ready") != std::string::npos;
    int prev_token = 0;
    int32_t pos = 0;
    for (; pos < 120 && !ready; ++pos) {
      write_inputs(prev_token, pos);
      testing::internal::CaptureStderr();
      ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
      const std::string step_log = testing::internal::GetCapturedStderr();
      std::fputs(step_log.c_str(), stderr);
      int32_t sampled = -1;
      ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                    greedy, logits_buf.handle(), 1, kDim, &sampled),
                kLiteRtStatusOk);
      ASSERT_EQ(sampled, (prev_token + 1) % kDim);
      prev_token = sampled;
      if (step_log.find("step feed ready") != std::string::npos) {
        ready = true;
      } else if (pos >= 32) {
        usleep(5000);
      }
    }
    ASSERT_TRUE(ready);

    // Run 10 steady-state steps so steps ahead are in flight.
    int miss_diag_expected_argmax = -1;
    std::string miss_diag_log;
    for (int s = 0; s < 10; ++s, ++pos) {
      int input_token = prev_token;
      if (exercise_host_locks && s == 9) {
        // Deliberate mismatch without touching logits: exercises
        // DiagnoseEmbeddingsMiss fetching the missed step's device snapshot.
        input_token = (prev_token + 3) % kDim;
      }
      write_inputs(input_token, pos);
      if (exercise_host_locks && s == 9) {
        testing::internal::CaptureStderr();
        ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
        miss_diag_log = testing::internal::GetCapturedStderr();
        std::fputs(miss_diag_log.c_str(), stderr);
      } else {
        ASSERT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
      }
      int32_t sampled = -1;
      ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                    greedy, logits_buf.handle(), 1, kDim, &sampled),
                kLiteRtStatusOk);
      const int expected = (input_token + 1) % kDim;
      ASSERT_EQ(sampled, expected);
      if (exercise_host_locks && s == 8) {
        miss_diag_expected_argmax = expected;
      }

      if (exercise_host_locks && s >= 3 && s < 6) {
        // Host Read lock with 2 steps ahead in flight must see this step's
        // logits, not a step ahead's overwritten live buffer.
        void* host = nullptr;
        ASSERT_EQ(handlers->lock_func(logits_info,
                                      kLiteRtTensorBufferLockModeRead, &host),
                  kLiteRtStatusOk);
        const auto* vals = static_cast<const float*>(host);
        check_step_logits(vals, expected, pos);
        if (captured_logits != nullptr) {
          captured_logits->emplace_back(vals, vals + kDim);
        }
        ASSERT_EQ(handlers->unlock_func(logits_info), kLiteRtStatusOk);
      }

      if (exercise_host_locks && s == 4) {
        // Non-matching k forces UploadHostCopy D2D restore from snapshot.
        std::array<int32_t, 4> ids{};
        std::array<float, 4> vals{};
        int32_t flag = 0;
        ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                      topk, logits_buf.handle(), 1, kDim, 4, ids.data(),
                      vals.data(), &flag),
                  kLiteRtStatusOk);
        EXPECT_EQ(ids[0], expected);
        EXPECT_FLOAT_EQ(vals[0], static_cast<float>(pos) + 7.0f);
        EXPECT_EQ(flag, 0);
      }

      if (exercise_host_locks && s == 6) {
        // ReadWrite lock + host write wins over snapshot and handoff, and the
        // resulting token change triggers an embeddings miss + recovery on the
        // next step.
        void* host = nullptr;
        ASSERT_EQ(handlers->lock_func(
                      logits_info, kLiteRtTensorBufferLockModeReadWrite, &host),
                  kLiteRtStatusOk);
        auto* vals = static_cast<float*>(host);
        check_step_logits(vals, expected, pos);
        const int override_token = (expected + 7) % kDim;
        vals[override_token] = 999.0f;
        ASSERT_EQ(handlers->unlock_func(logits_info), kLiteRtStatusOk);

        int32_t overridden = -1;
        ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                      greedy, logits_buf.handle(), 1, kDim, &overridden),
                  kLiteRtStatusOk);
        EXPECT_EQ(overridden, override_token);
        prev_token = overridden;
        continue;
      }

      prev_token = sampled;
    }
    if (exercise_host_locks) {
      ASSERT_GE(miss_diag_expected_argmax, 0);
      EXPECT_NE(miss_diag_log.find("has first-maximum argmax " +
                                   std::to_string(miss_diag_expected_argmax)),
                std::string::npos)
          << miss_diag_log;
    }

    testing::internal::CaptureStderr();
    ASSERT_EQ(interface_->invocation_context_destroy(ctx), kLiteRtStatusOk);
    *teardown_log = testing::internal::GetCapturedStderr();
    std::fputs(teardown_log->c_str(), stderr);
    contexts_.erase(std::remove(contexts_.begin(), contexts_.end(), ctx),
                    contexts_.end());
  };

  // 1. Steady-state NVIDIA sampler (no host lock of logits): 0 downloads.
  std::string steady_log;
  run_scenario(/*lazy_logits=*/true, /*exercise_host_locks=*/false, nullptr,
               &steady_log);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_NE(steady_log.find(
                "lazy logits on (0 logits downloads, 0 logits host reads)"),
            std::string::npos)
      << steady_log;

  // 2. Host Read / ReadWrite locks + D2D restore + miss recovery: lazy matches
  //    legacy prefetch (=0) bit-for-bit and downloads == host reads (4).
  std::vector<std::vector<float>> lazy_reads;
  std::vector<std::vector<float>> legacy_reads;
  std::string lazy_log;
  std::string legacy_log;
  run_scenario(/*lazy_logits=*/true, /*exercise_host_locks=*/true, &lazy_reads,
               &lazy_log);
  ASSERT_FALSE(HasFatalFailure());
  run_scenario(/*lazy_logits=*/false, /*exercise_host_locks=*/true,
               &legacy_reads, &legacy_log);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(lazy_reads, legacy_reads);
  EXPECT_NE(
      lazy_log.find("lazy logits on (4 logits downloads, 4 logits host reads)"),
      std::string::npos)
      << lazy_log;
  EXPECT_NE(legacy_log.find("lazy logits off ("), std::string::npos)
      << legacy_log;

  LiteRtDispatchNvidiaTopKCandidatesDestroy(topk);
  LiteRtDispatchNvidiaGreedySamplerDestroy(greedy);
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, emb_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, pos_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, logits_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(emb_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(pos_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(logits_info), kLiteRtStatusOk);
}

// Round-deep MTP draft chaining (LITERT_NVIDIA_DISPATCH_DRAFT_CHAIN_DEPTH):
// bursts the remaining steps of a learned round at step 1's Taken, matches
// depth 1 tokens identically, serves step 2's exact logits on a host Read lock
// while steps 3 and 4 are in flight, drops remaining slots on a step-3 input
// mismatch, and relearns after an early-stopped shorter round.
TEST_F(AotEngineResidencyTest,
       DraftChainMultiStepIsolationMissRecoveryAndRelearn) {
  ScopedEnvironment eager("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0");
  ScopedEnvironment deferred("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1");
  ScopedEnvironment prefetch("LITERT_NVIDIA_DISPATCH_PREFETCH_OUTPUTS", "1");
  ScopedEnvironment step_feed_on("LITERT_NVIDIA_DISPATCH_STEP_FEED", "1");
  ScopedEnvironment fused_sampling("LITERT_NVIDIA_DISPATCH_FUSED_SAMPLING",
                                   "1");
  const auto* handlers = tensor_buffer_handlers_def_;
  ASSERT_NE(handlers, nullptr);

  constexpr int kDim = 32;
  constexpr int kVocab = 48;
  constexpr size_t kInputBytes = static_cast<size_t>(2 * kDim) * sizeof(float);
  constexpr size_t kActBytes = static_cast<size_t>(kDim) * sizeof(float);
  constexpr size_t kLogitsBytes = static_cast<size_t>(kVocab) * sizeof(float);

  // Build a tiny drafter engine matching InitDraftFeed()'s signature:
  //   inputs:  input[1, 1, 2*dim] FP32 ([emb, prev_act]), position[1] INT32
  //   outputs: activations[1, 1, dim] = prev_act + 1.0f,
  //            logits[1, 1, vocab]    = concat(emb + prev_act, zeros[16]).
  std::unique_ptr<nvinfer1::IBuilder> builder(
      nvinfer1::createInferBuilder(logger_));
  ASSERT_NE(builder, nullptr);
  std::unique_ptr<nvinfer1::INetworkDefinition> network(
      builder->createNetworkV2(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(
      builder->createBuilderConfig());
  ASSERT_NE(network, nullptr);
  ASSERT_NE(config, nullptr);
  auto* draft_in = network->addInput("input", nvinfer1::DataType::kFLOAT,
                                     nvinfer1::Dims{3, {1, 1, 2 * kDim}});
  auto* draft_pos = network->addInput("position", nvinfer1::DataType::kINT32,
                                      nvinfer1::Dims{1, {1}});
  ASSERT_NE(draft_in, nullptr);
  ASSERT_NE(draft_pos, nullptr);
  auto* emb_slice = network->addSlice(*draft_in, nvinfer1::Dims{3, {0, 0, 0}},
                                      nvinfer1::Dims{3, {1, 1, kDim}},
                                      nvinfer1::Dims{3, {1, 1, 1}});
  auto* act_slice = network->addSlice(
      *draft_in, nvinfer1::Dims{3, {0, 0, kDim}},
      nvinfer1::Dims{3, {1, 1, kDim}}, nvinfer1::Dims{3, {1, 1, 1}});
  ASSERT_NE(emb_slice, nullptr);
  ASSERT_NE(act_slice, nullptr);
  std::array<float, kDim> ones{};
  ones.fill(1.0f);
  nvinfer1::Weights ones_w{nvinfer1::DataType::kFLOAT, ones.data(), kDim};
  auto* ones_const =
      network->addConstant(nvinfer1::Dims{3, {1, 1, kDim}}, ones_w);
  ASSERT_NE(ones_const, nullptr);
  auto* next_act = network->addElementWise(
      *act_slice->getOutput(0), *ones_const->getOutput(0),
      nvinfer1::ElementWiseOperation::kSUM);
  ASSERT_NE(next_act, nullptr);
  next_act->getOutput(0)->setName("activations");
  network->markOutput(*next_act->getOutput(0));

  auto* head_logits = network->addElementWise(
      *emb_slice->getOutput(0), *act_slice->getOutput(0),
      nvinfer1::ElementWiseOperation::kSUM);
  ASSERT_NE(head_logits, nullptr);
  std::array<float, kVocab - kDim> zeros{};
  nvinfer1::Weights zeros_w{nvinfer1::DataType::kFLOAT, zeros.data(),
                            kVocab - kDim};
  auto* zeros_const =
      network->addConstant(nvinfer1::Dims{3, {1, 1, kVocab - kDim}}, zeros_w);
  ASSERT_NE(zeros_const, nullptr);
  nvinfer1::ITensor* concat_inputs[2] = {head_logits->getOutput(0),
                                         zeros_const->getOutput(0)};
  auto* logits_out = network->addConcatenation(concat_inputs, 2);
  ASSERT_NE(logits_out, nullptr);
  logits_out->setAxis(2);
  // Reference draft_pos through a 0-scaled sum so TensorRT keeps the input.
  auto* pos_f32 = network->addCast(*draft_pos, nvinfer1::DataType::kFLOAT);
  ASSERT_NE(pos_f32, nullptr);
  float zero_scalar = 0.0f;
  nvinfer1::Weights zero_w{nvinfer1::DataType::kFLOAT, &zero_scalar, 1};
  auto* zero_const = network->addConstant(nvinfer1::Dims{1, {1}}, zero_w);
  ASSERT_NE(zero_const, nullptr);
  auto* pos_zero =
      network->addElementWise(*pos_f32->getOutput(0), *zero_const->getOutput(0),
                              nvinfer1::ElementWiseOperation::kPROD);
  ASSERT_NE(pos_zero, nullptr);
  auto* pos_zero_3d = network->addShuffle(*pos_zero->getOutput(0));
  ASSERT_NE(pos_zero_3d, nullptr);
  pos_zero_3d->setReshapeDimensions(nvinfer1::Dims{3, {1, 1, 1}});
  auto* final_logits = network->addElementWise(
      *logits_out->getOutput(0), *pos_zero_3d->getOutput(0),
      nvinfer1::ElementWiseOperation::kSUM);
  ASSERT_NE(final_logits, nullptr);
  final_logits->getOutput(0)->setName("logits");
  network->markOutput(*final_logits->getOutput(0));

  std::unique_ptr<nvinfer1::IHostMemory> serialized(
      builder->buildSerializedNetwork(*network, *config));
  ASSERT_NE(serialized, nullptr);
  auto draft_bytecode = PackTensorRtBytecode(
      "mtp_drafter", {"input", "position"}, {"activations", "logits"},
      serialized->data(), serialized->size());
  ASSERT_TRUE(draft_bytecode) << draft_bytecode.Error().Message();

  // Companion decode-step bytecode awaiting the [kVocab, kDim] token table so
  // LiteRtDispatchNvidiaRegisterTokenTable accepts it for this device context.
  auto stub_plain = BuildBytecode("base_decode_stub", 1.0f, false);
  ASSERT_TRUE(stub_plain) << stub_plain.Error().Message();
  auto stub_parsed = ParseTensorRtBytecode(
      stub_plain->data(), stub_plain->size(), "base_decode_stub");
  ASSERT_TRUE(stub_parsed) << stub_parsed.Error().Message();
  TensorRtStepFeed stub_feed;
  stub_feed.embeddings_port = 0;
  stub_feed.logits_output_port = 0;
  stub_feed.vocab = kVocab;
  stub_feed.dim = kDim;
  stub_feed.table_offset = kTensorRtStepFeedNoTable;
  TensorRtBundleEntry stub_entry{
      "base_decode_stub", stub_parsed->input_names, stub_parsed->output_names,
      stub_parsed->engine_data, stub_parsed->engine_size};
  stub_entry.step_feed = &stub_feed;
  auto stub_bytecode = PackTensorRtSharedWeightShard({}, stub_entry);
  ASSERT_TRUE(stub_bytecode) << stub_bytecode.Error().Message();

  // INT4 token table [48, 32]: row t has 7 at column (t + 1) % 32, 0 elsewhere.
  std::vector<uint8_t> table(static_cast<size_t>(kVocab) * kDim / 2, 0);
  for (int t = 0; t < kVocab; ++t) {
    const size_t idx =
        static_cast<size_t>(t) * kDim + static_cast<size_t>((t + 1) % kDim);
    table[idx / 2] |= static_cast<uint8_t>(7u << ((idx & 1u) * 4u));
  }
  const std::vector<float> scales(kVocab, 1.0f);

  runtime_.get_environment_options = [](LiteRtEnvironment,
                                        LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
  };
  ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
            kLiteRtStatusOk);
  initialized_ = true;
  CreateDevice();
  ASSERT_FALSE(HasFatalFailure());

  LiteRtDispatchInvocationContext stub_ctx = nullptr;
  ASSERT_EQ(CreateContext(*stub_bytecode, "base_decode_stub", &stub_ctx),
            kLiteRtStatusOk);
  LiteRtDispatchNvidiaTokenTable record{};
  record.vocab = kVocab;
  record.dim = kDim;
  record.bits = 4;
  record.table = table.data();
  record.table_bytes = table.size();
  record.table_fd = -1;
  record.scales = scales.data();
  record.scales_bytes = scales.size() * sizeof(float);
  record.multiplier = 1.0f;
  ASSERT_EQ(LiteRtDispatchNvidiaRegisterTokenTable(&record), kLiteRtStatusOk);

  LiteRtRankedTensorType in_type{};
  in_type.element_type = kLiteRtElementTypeFloat32;
  in_type.layout = LiteRtLayout{3, false, {1, 1, 2 * kDim}, {}};
  LiteRtRankedTensorType pos_type{};
  pos_type.element_type = kLiteRtElementTypeInt32;
  pos_type.layout = LiteRtLayout{1, false, {1}, {}};
  LiteRtRankedTensorType act_type{};
  act_type.element_type = kLiteRtElementTypeFloat32;
  act_type.layout = LiteRtLayout{3, false, {1, 1, kDim}, {}};
  LiteRtRankedTensorType logits_type{};
  logits_type.element_type = kLiteRtElementTypeFloat32;
  logits_type.layout = LiteRtLayout{3, false, {1, 1, kVocab}, {}};

  HwMemoryInfoPtr in_info = nullptr;
  HwMemoryInfoPtr pos_info = nullptr;
  HwMemoryInfoPtr act_info = nullptr;
  HwMemoryInfoPtr logits_info = nullptr;
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &in_type, kCudaBufferType,
                                  kInputBytes, kInputBytes, &in_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &pos_type, kCudaBufferType,
                                  sizeof(int32_t), sizeof(int32_t), &pos_info),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers->create_func(nullptr, nullptr, &act_type, kCudaBufferType,
                                  kActBytes, kActBytes, &act_info),
            kLiteRtStatusOk);
  ASSERT_EQ(
      handlers->create_func(nullptr, nullptr, &logits_type, kCudaBufferType,
                            kLogitsBytes, kLogitsBytes, &logits_info),
      kLiteRtStatusOk);

  TestBuffer in_buf{in_info->memory_handle, in_type, kInputBytes};
  TestBuffer pos_buf{pos_info->memory_handle, pos_type, sizeof(int32_t)};
  TestBuffer act_buf{act_info->memory_handle, act_type, kActBytes};
  TestBuffer logits_buf{logits_info->memory_handle, logits_type, kLogitsBytes};

  LiteRtTensorBufferHandle in_handle = 0;
  LiteRtTensorBufferHandle pos_handle = 0;
  LiteRtTensorBufferHandle act_handle = 0;
  LiteRtTensorBufferHandle logits_handle = 0;
  ASSERT_EQ(
      interface_->register_tensor_buffer(device_, in_buf.handle(), &in_handle),
      kLiteRtStatusOk);
  ASSERT_EQ(interface_->register_tensor_buffer(device_, pos_buf.handle(),
                                               &pos_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->register_tensor_buffer(device_, act_buf.handle(),
                                               &act_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->register_tensor_buffer(device_, logits_buf.handle(),
                                               &logits_handle),
            kLiteRtStatusOk);

  LiteRtDispatchNvidiaGreedySampler greedy = nullptr;
  ASSERT_EQ(LiteRtDispatchNvidiaGreedySamplerCreate(&greedy), kLiteRtStatusOk);

  auto write_draft_input = [&](int token, const std::vector<float>& act,
                               std::optional<int32_t> position) {
    if (position.has_value()) {
      void* host = nullptr;
      ASSERT_EQ(handlers->lock_func(pos_info, kLiteRtTensorBufferLockModeWrite,
                                    &host),
                kLiteRtStatusOk);
      *static_cast<int32_t*>(host) = *position;
      ASSERT_EQ(handlers->unlock_func(pos_info), kLiteRtStatusOk);
    }
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(in_info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    auto* data = static_cast<float*>(host);
    std::fill_n(data, kDim, 0.0f);
    data[(token + 1) % kDim] = 7.0f;
    std::copy_n(act.data(), kDim, data + kDim);
    ASSERT_EQ(handlers->unlock_func(in_info), kLiteRtStatusOk);
  };

  auto read_activations = [&]() -> std::vector<float> {
    void* host = nullptr;
    EXPECT_EQ(
        handlers->lock_func(act_info, kLiteRtTensorBufferLockModeRead, &host),
        kLiteRtStatusOk);
    std::vector<float> out(static_cast<const float*>(host),
                           static_cast<const float*>(host) + kDim);
    EXPECT_EQ(handlers->unlock_func(act_info), kLiteRtStatusOk);
    return out;
  };

  struct DraftRunOutput {
    std::vector<int32_t> tokens;
    std::vector<float> step2_logits;
    std::string teardown_log;
  };

  auto run_draft_session = [&](const char* depth_env) -> DraftRunOutput {
    DraftRunOutput out;
    std::optional<ScopedEnvironment> depth_guard;
    if (depth_env != nullptr) {
      depth_guard.emplace("LITERT_NVIDIA_DISPATCH_DRAFT_CHAIN_DEPTH",
                          depth_env);
    } else {
      depth_guard.emplace("LITERT_NVIDIA_DISPATCH_DRAFT_CHAIN_DEPTH", "");
    }
    LiteRtDispatchInvocationContext ctx = nullptr;
    LiteRtMemBuffer mem{};
    mem.fd = -1;
    mem.base_addr = draft_bytecode->data();
    mem.size = draft_bytecode->size();
    EXPECT_EQ(
        interface_->invocation_context_create(
            &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel, &mem,
            "mtp_drafter", /*num_inputs=*/2, /*num_outputs=*/2, &ctx),
        kLiteRtStatusOk);
    if (ctx == nullptr) return out;
    contexts_.push_back(ctx);
    EXPECT_EQ(interface_->attach_input(ctx, 0, in_handle), kLiteRtStatusOk);
    EXPECT_EQ(interface_->attach_input(ctx, 1, pos_handle), kLiteRtStatusOk);
    EXPECT_EQ(interface_->attach_output(ctx, 0, act_handle), kLiteRtStatusOk);
    EXPECT_EQ(interface_->attach_output(ctx, 1, logits_handle),
              kLiteRtStatusOk);

    auto run_round = [&](int round_id, int steps, bool read_step2_logits,
                         bool mismatch_step3) {
      int token = (round_id * 3) % kDim;
      std::vector<float> act(kDim, static_cast<float>((round_id + 1) * 100));
      for (int s = 1; s <= steps; ++s) {
        if (mismatch_step3 && s == 3) {
          token = (token + 5) % kDim;
        }
        write_draft_input(
            token, act,
            s == 1 ? std::optional<int32_t>(round_id * 10) : std::nullopt);
        EXPECT_EQ(interface_->invoke(ctx), kLiteRtStatusOk);
        int32_t sampled = -1;
        EXPECT_EQ(LiteRtDispatchNvidiaGreedySamplerSampleBatched(
                      greedy, logits_buf.handle(), 1, kVocab, &sampled),
                  kLiteRtStatusOk);
        const int expected = (token + 1) % kDim;
        EXPECT_EQ(sampled, expected) << "round=" << round_id << " step=" << s;
        out.tokens.push_back(sampled);

        if (read_step2_logits && s == 2) {
          void* host = nullptr;
          EXPECT_EQ(handlers->lock_func(logits_info,
                                        kLiteRtTensorBufferLockModeRead, &host),
                    kLiteRtStatusOk);
          const auto* vals = static_cast<const float*>(host);
          out.step2_logits.assign(vals, vals + kVocab);
          EXPECT_EQ(handlers->unlock_func(logits_info), kLiteRtStatusOk);
          // Step 2's activation input was (round_id + 1) * 100 + 1.
          const float base = static_cast<float>((round_id + 1) * 100 + 1);
          for (int c = 0; c < kDim; ++c) {
            EXPECT_FLOAT_EQ(out.step2_logits[c],
                            base + (c == expected ? 7.0f : 0.0f))
                << "c=" << c;
          }
          for (int c = kDim; c < kVocab; ++c) {
            EXPECT_FLOAT_EQ(out.step2_logits[c], 0.0f) << "c=" << c;
          }
        }

        act = read_activations();
        token = sampled;
      }
    };

    // Rounds 0, 1: teach round_length = 4.
    run_round(0, 4, false, false);
    run_round(1, 4, false, false);
    // Round 2: triggers async token table upload if not yet on device; allow
    // the background copy to finish before Round 3 (first-time CUDA context
    // setup can take ~60ms on RTX 4090).
    run_round(2, 4, false, false);
    usleep(200000);
    // Round 3: steady-state 4-step chained round with step-2 logits Read lock.
    run_round(3, 4, /*read_step2_logits=*/true, /*mismatch_step3=*/false);
    // Round 4: mid-round input mismatch at step 3 drops steps 3 & 4.
    run_round(4, 4, /*read_step2_logits=*/false, /*mismatch_step3=*/true);
    // Rounds 5, 6, 7: early stop / shorter 3-step rounds -> relearn length 3.
    run_round(5, 3, false, false);
    run_round(6, 3, false, false);
    run_round(7, 3, false, false);

    testing::internal::CaptureStderr();
    EXPECT_EQ(interface_->invocation_context_destroy(ctx), kLiteRtStatusOk);
    out.teardown_log = testing::internal::GetCapturedStderr();
    std::fputs(out.teardown_log.c_str(), stderr);
    contexts_.erase(std::remove(contexts_.begin(), contexts_.end(), ctx),
                    contexts_.end());
    return out;
  };

  DraftRunOutput multi = run_draft_session(nullptr);
  ASSERT_FALSE(HasFatalFailure());
  DraftRunOutput single = run_draft_session("1");
  ASSERT_FALSE(HasFatalFailure());

  EXPECT_EQ(multi.tokens, single.tokens);
  EXPECT_EQ(multi.step2_logits, single.step2_logits);
  EXPECT_NE(multi.teardown_log.find("(depth 7):"), std::string::npos)
      << multi.teardown_log;
  EXPECT_NE(
      multi.teardown_log.find("(1 logits downloads, 1 logits host reads)"),
      std::string::npos)
      << multi.teardown_log;
  EXPECT_NE(single.teardown_log.find("(depth 1):"), std::string::npos)
      << single.teardown_log;

  LiteRtDispatchNvidiaGreedySamplerDestroy(greedy);
  EXPECT_EQ(interface_->invocation_context_destroy(stub_ctx), kLiteRtStatusOk);
  contexts_.erase(std::remove(contexts_.begin(), contexts_.end(), stub_ctx),
                  contexts_.end());
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, in_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, pos_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, act_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->unregister_tensor_buffer(device_, logits_handle),
            kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(in_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(pos_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(act_info), kLiteRtStatusOk);
  EXPECT_EQ(handlers->destroy_func(logits_info), kLiteRtStatusOk);
}

}  // namespace
}  // namespace litert::nvidia
