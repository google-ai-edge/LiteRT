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

// The decode slots of decode_slots_c_api.h on a device: a small decode step
// (a TensorRT-RTX engine whose bytecode carries a step feed, as a decode
// engine's does), its batched engines of 2 to 4 slots built by the compiler's
// slot network beside its AOT artifact, and the public dispatch function
// table. Only the tensor buffers' metadata is mocked; the buffers are CUDA
// tensor buffers of the dispatch library, written and read through their
// locks.
//
// The step computes y = relu(x * z + bias) and w = x - z over small whole
// numbers, which every kernel computes exactly: what a slot gets from a step
// of 1, 2, 3 or 4 slots is compared bit for bit with what the decode engine's
// own invocation gives for the same inputs, and both with the values.
//
// Default-mode tests must pass on every device (a capture failure recovers and
// runs without graphs); strict-mode tests
// (LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=strict) also fail if any capture
// falls back or any launch logs an error, isolating whether TensorRT-RTX
// captures batched engines on the device.

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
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
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/compiler/slot_network.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "litert/vendors/nvidia/decode_slots.h"
#include "litert/vendors/nvidia/dispatch/decode_slots_c_api.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_copy_c_api.h"
#include "NvInfer.h"

namespace litert::nvidia {
namespace {

constexpr int kElements = 64;
constexpr size_t kBytes = kElements * sizeof(float);
// The slots the tests bind, the largest batched engine built, and
// LITERT_NVIDIA_DISPATCH_SLOTS.
constexpr int kSlots = 4;
constexpr auto kCudaBufferType = static_cast<LiteRtTensorBufferType>(
    kLiteRtTensorBufferTypeUserCustomBuffer + 1);

using Values = std::array<float, kElements>;

// A pass-through TensorRT plugin used only by the capture-failure recovery
// tests: when armed, it invalidates an active CUDA stream capture (just as a
// forbidden CUDA call inside a captured launch does) and fails enqueue; outside
// stream capture it copies the tensor cleanly.
constexpr char kCaptureTrapPluginName[] = "LiteRtNvidiaTestCaptureTrap";
constexpr char kCaptureTrapPluginVersion[] = "1";
std::atomic<bool> g_trap_fail_on_capture{false};
std::atomic<int> g_trap_capture_failures{0};

class CaptureTrapPlugin final : public nvinfer1::IPluginV3,
                                public nvinfer1::IPluginV3OneCore,
                                public nvinfer1::IPluginV3OneBuild,
                                public nvinfer1::IPluginV3OneRuntime {
 public:
  CaptureTrapPlugin() noexcept : fields_{0, nullptr} {}

  nvinfer1::IPluginCapability* getCapabilityInterface(
      nvinfer1::PluginCapabilityType type) noexcept override {
    switch (type) {
      case nvinfer1::PluginCapabilityType::kCORE:
        return static_cast<nvinfer1::IPluginV3OneCore*>(this);
      case nvinfer1::PluginCapabilityType::kBUILD:
        return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
      case nvinfer1::PluginCapabilityType::kRUNTIME:
        return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) CaptureTrapPlugin();
  }

  const char* getPluginName() const noexcept override {
    return kCaptureTrapPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kCaptureTrapPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override { return ""; }

  int32_t getNbOutputs() const noexcept override { return 1; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr || num_inputs != 1 ||
        num_outputs != 1 || input_types[0] != nvinfer1::DataType::kFLOAT) {
      return 1;
    }
    output_types[0] = nvinfer1::DataType::kFLOAT;
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != 1 || num_outputs != 1 ||
        position < 0 || position >= 2) {
      return false;
    }
    return in_out[position].desc.type == nvinfer1::DataType::kFLOAT &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != 1 ||
        num_shape_inputs != 0 || num_outputs != 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return (inputs != nullptr && outputs != nullptr && num_inputs == 1 &&
            num_outputs == 1)
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return (inputs != nullptr && outputs != nullptr && num_inputs == 1 &&
            num_outputs == 1)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return 0;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc*,
                  const nvinfer1::PluginTensorDesc*, const void* const* inputs,
                  void* const* outputs, void*,
                  cudaStream_t stream) noexcept override {
    if (inputs == nullptr || outputs == nullptr || inputs[0] == nullptr ||
        outputs[0] == nullptr) {
      return 1;
    }
    if (g_trap_fail_on_capture.load(std::memory_order_relaxed)) {
      cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
          status != cudaStreamCaptureStatusNone) {
        g_trap_capture_failures.fetch_add(1, std::memory_order_relaxed);
        static_cast<void>(cudaStreamSynchronize(stream));
        return 1;
      }
    }
    if (outputs[0] == inputs[0]) return 0;
    return cudaMemcpyAsync(outputs[0], inputs[0], kBytes,
                           cudaMemcpyDeviceToDevice, stream) == cudaSuccess
               ? 0
               : 1;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext*) noexcept override {
    return clone();
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &fields_;
  }

 private:
  nvinfer1::PluginFieldCollection fields_;
};

class CaptureTrapPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  CaptureTrapPluginCreator() noexcept : fields_{0, nullptr} {}

  nvinfer1::IPluginV3* createPlugin(const char*,
                                    const nvinfer1::PluginFieldCollection*,
                                    nvinfer1::TensorRTPhase) noexcept override {
    return new (std::nothrow) CaptureTrapPlugin();
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &fields_;
  }
  const char* getPluginName() const noexcept override {
    return kCaptureTrapPluginName;
  }
  const char* getPluginVersion() const noexcept override {
    return kCaptureTrapPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override { return ""; }

 private:
  nvinfer1::PluginFieldCollection fields_;
};

void RegisterCaptureTrapPluginOnce() {
  static CaptureTrapPluginCreator creator;
  static const bool registered = [] {
    if (nvinfer1::IPluginRegistry* registry = getPluginRegistry()) {
      return registry->registerCreator(creator, "");
    }
    return false;
  }();
  static_cast<void>(registered);
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name_)) {
      had_prev_ = true;
      prev_ = prev;
    }
    if (value != nullptr) {
      setenv(name_, value, 1);
    } else {
      unsetenv(name_);
    }
  }
  ~ScopedEnv() {
    if (had_prev_) {
      setenv(name_, prev_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const char* name_;
  bool had_prev_ = false;
  std::string prev_;
};

int CountOccurrences(const std::string& haystack, const std::string& needle) {
  int count = 0;
  for (size_t pos = haystack.find(needle); pos != std::string::npos;
       pos = haystack.find(needle, pos + needle.size())) {
    ++count;
  }
  return count;
}

LiteRtRankedTensorType TensorType() {
  LiteRtRankedTensorType type{};
  type.element_type = kLiteRtElementTypeFloat32;
  type.layout.rank = 2;
  type.layout.dimensions[0] = 1;
  type.layout.dimensions[1] = kElements;
  return type;
}

// A tensor buffer as the runtime would hand it to the dispatch: its metadata
// is this struct's, its memory a CUDA tensor buffer of the dispatch library
// (`info`), or host memory the dispatch would stage (`host`).
struct TestBuffer {
  void* device_ptr = nullptr;
  LiteRtRankedTensorType type = TensorType();
  size_t bytes = kBytes;
  bool host = false;
  HwMemoryInfoPtr info = nullptr;
  LiteRtTensorBufferHandle handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

// The buffers of one decode step: the inputs x and z, the outputs y and w.
struct StepBuffers {
  TestBuffer x, z, y, w;
};

LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer buffer,
                                      LiteRtTensorBufferType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->host
                ? kLiteRtTensorBufferTypeHostMemory
                : kCudaBufferType;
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
  // What the library asks of the runtime it is initialized with, and its
  // tensor buffer copies of a buffer: no environment options, and no producer
  // event on a buffer of these tests.
  context.get_environment_options = [](LiteRtEnvironment,
                                       LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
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

// The step's constant.
Values Bias() {
  Values bias;
  for (int i = 0; i < kElements; ++i) bias[i] = static_cast<float>(i % 5 - 2);
  return bias;
}

// The inputs of slot `slot`'s step number `set`: small whole numbers, another
// row for every slot and set.
Values InputX(int slot, int set) {
  Values x;
  for (int i = 0; i < kElements; ++i) {
    x[i] = static_cast<float>((i * 3 + slot * 5 + set * 7) % 13 - 6);
  }
  return x;
}

Values InputZ(int slot, int set) {
  Values z;
  for (int i = 0; i < kElements; ++i) {
    z[i] = static_cast<float>((i * 5 + slot * 3 + set * 11) % 9 - 4);
  }
  return z;
}

Values ExpectedY(const Values& x, const Values& z) {
  const Values bias = Bias();
  Values y;
  for (int i = 0; i < kElements; ++i) {
    y[i] = std::max(0.0f, x[i] * z[i] + bias[i]);
  }
  return y;
}

Values ExpectedW(const Values& x, const Values& z) {
  Values w;
  for (int i = 0; i < kElements; ++i) w[i] = x[i] - z[i];
  return w;
}

// What a step leaves in its outputs.
struct Outputs {
  Values y;
  Values w;
};

void ExpectSameBits(const Values& actual, const Values& expected,
                    const std::string& what) {
  if (std::memcmp(actual.data(), expected.data(), kBytes) == 0) return;
  for (int i = 0; i < kElements; ++i) {
    if (std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
      ADD_FAILURE() << what << ": element " << i << " is " << actual[i]
                    << ", not " << expected[i] << " bit for bit";
      return;
    }
  }
}

void ExpectValues(const Values& actual, const Values& expected,
                  const std::string& what) {
  for (int i = 0; i < kElements; ++i) {
    if (actual[i] != expected[i]) {
      ADD_FAILURE() << what << ": element " << i << " is " << actual[i]
                    << ", not " << expected[i];
      return;
    }
  }
}

void ExpectOutputs(const Outputs& actual, const Outputs& reference,
                   const Values& x, const Values& z, const std::string& what) {
  ExpectSameBits(actual.y, reference.y, what + " y against the decode engine");
  ExpectSameBits(actual.w, reference.w, what + " w against the decode engine");
  ExpectValues(actual.y, ExpectedY(x, z), what + " y");
  ExpectValues(actual.w, ExpectedW(x, z), what + " w");
}

class DecodeSlotsCApiTest : public ::testing::Test {
 protected:
  // The engines are built once: the decode step, its batched engines of 2 to
  // kSlots slots, and the same step without a step feed (another engine of
  // the model, as a prefill is). Two artifact sets: `full` with every batched
  // engine beside the decode engine's artifact, `sparse` with that of 2 slots
  // only.
  static void SetUpTestSuite() {
    // Before the dispatch library reads them (once).
    setenv("LITERT_NVIDIA_DISPATCH_SLOTS", std::to_string(kSlots).c_str(), 1);
    setenv("LITERT_NVIDIA_DISPATCH_LAZY_AOT_ENGINES", "0", 1);
    setenv("LITERT_NVIDIA_DISPATCH_RUNTIME_CACHE_DIR", "", 1);
    setenv("LITERT_NVIDIA_TENSORRT_RUNTIME_CACHE_DIR", "", 1);
    setenv("LITERT_NVIDIA_DISPATCH_PREFER_HOST_IO", "0", 1);
    setenv("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "1", 1);
    setenv("LITERT_NVIDIA_DISPATCH_SHARED_ARENA", "1", 1);
    setenv("LITERT_NVIDIA_DISPATCH_LAYER_PROFILE", "0", 1);
    unsetenv("LITERT_NVIDIA_DISPATCH_STEP_FEED");
    unsetenv("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH");

    char directory_template[] = "/tmp/litert_nvidia_decode_slots_test_XXXXXX";
    char* directory = mkdtemp(directory_template);
    ASSERT_NE(directory, nullptr);
    suite_ = new Suite;
    suite_->directory = directory;
    BuildEngines();
  }

  static void TearDownTestSuite() {
    if (suite_ == nullptr) return;
    for (const auto& path : suite_->paths) unlink(path.c_str());
    rmdir(suite_->directory.c_str());
    delete suite_;
    suite_ = nullptr;
  }

  void SetUp() override {
    ASSERT_NE(suite_, nullptr);
    ASSERT_TRUE(suite_->built) << "the engines were not built";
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
    for (StepBuffers& slot : slots_) {
      MakeBuffers(&slot);
      ASSERT_FALSE(HasFatalFailure());
    }
    MakeBuffers(&reference_);
    ASSERT_FALSE(HasFatalFailure());
    MakeBuffers(&extra_);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(CreateContext(suite_->full_locator, "decode", &decode_),
              kLiteRtStatusOk);
    // What the dispatch library and TensorRT-RTX log from here on, to the
    // last destructor (TearDown).
    testing::internal::CaptureStderr();
    capturing_ = true;
  }

  void TearDown() override {
    for (LiteRtDispatchNvidiaDecodeSlots handle : handles_) {
      LiteRtDispatchNvidiaDecodeSlotsDestroy(handle);
    }
    for (LiteRtDispatchInvocationContext context : contexts_) {
      EXPECT_EQ(interface_->invocation_context_destroy(context),
                kLiteRtStatusOk);
    }
    for (TestBuffer* buffer : buffers_) {
      if (buffer->handle != 0) {
        EXPECT_EQ(interface_->unregister_tensor_buffer(device_, buffer->handle),
                  kLiteRtStatusOk);
      }
      if (buffer->info != nullptr) {
        EXPECT_EQ(handlers_->destroy_func(buffer->info), kLiteRtStatusOk);
      }
    }
    if (device_ != nullptr) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    if (capturing_) {
      const std::string log = testing::internal::GetCapturedStderr();
      std::fputs(log.c_str(), stderr);
      if (forbid_capture_fallback_) {
        // Strict / graph-off modes: no launch failed and none fell back to
        // running without CUDA graphs.
        for (const char* line :
             {"enqueueV3", "Error Code", "cudaError",
              "failed with CUDA graph capture", "CUDA graph capture failed",
              "ran without CUDA graphs after a failed capture",
              "slots failed"}) {
          EXPECT_EQ(log.find(line), std::string::npos)
              << "the log has \"" << line << "\"";
        }
      } else if (!expect_step_error_) {
        // Default mode: recovery from a failed capture is allowed at most once
        // per batched engine; a failed fallback or failed Step is not.
        EXPECT_EQ(log.find("without CUDA graph capture as well"),
                  std::string::npos)
            << "batched fallback failed";
        EXPECT_EQ(log.find("NVIDIA dispatch decode slots: a step of"),
                  std::string::npos)
            << "a Step call logged a failure";
        const int recoveries =
            CountOccurrences(log, "failed with CUDA graph capture");
        EXPECT_LE(recoveries, kSlots - 1)
            << "capture recovery fired more than once per batched engine";
        if (recoveries > 0) {
          std::fprintf(stdout,
                       "DECODE_SLOTS_RECOVERY_NOTICE recovered_engines=%d\n",
                       recoveries);
          std::fflush(stdout);
        }
      }
      for (const std::string& line : expected_log_) {
        EXPECT_NE(log.find(line), std::string::npos)
            << "the log lacks \"" << line << "\"";
      }
      for (const std::string& line : forbidden_log_) {
        EXPECT_EQ(log.find(line), std::string::npos)
            << "the log has \"" << line << "\"";
      }
    }
  }

  // --- The engines ---------------------------------------------------------

  struct Suite {
    std::string directory;
    std::vector<std::string> paths;
    bool built = false;
    // The locators of the decode step's artifact with every batched engine
    // beside it, of the one with the batched engine of 2 slots only, of the
    // capture-trap step (with its 2-slot engine), and the bytecode of the step
    // without a step feed.
    std::vector<uint8_t> full_locator;
    std::vector<uint8_t> sparse_locator;
    std::vector<uint8_t> trap_locator;
    std::vector<uint8_t> plain;
  };

  static bool Write(const std::string& path,
                    const std::vector<uint8_t>& bytes) {
    suite_->paths.push_back(path);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    file.close();
    return !file.fail() && chmod(path.c_str(), S_IRUSR) == 0;
  }

  static Expected<std::vector<uint8_t>> Locator(
      const std::string& path, const std::vector<uint8_t>& bytes) {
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

  static void ReportAuxStreams(nvinfer1::ILogger& logger, const char* name,
                               int32_t slots, const void* engine_data,
                               size_t engine_size) {
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(engine_data, engine_size));
    ASSERT_NE(engine, nullptr);
    std::fprintf(stdout,
                 "DECODE_SLOTS_ENGINE name=%s slots=%d aux_streams=%d\n", name,
                 slots, engine->getNbAuxStreams());
    std::fflush(stdout);
  }

  static void BuildEngines() {
    g_trap_fail_on_capture.store(false, std::memory_order_relaxed);
    TestLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(logger));
    ASSERT_NE(builder, nullptr);
    RegisterCaptureTrapPluginOnce();
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    ASSERT_NE(network, nullptr);
    ASSERT_NE(config, nullptr);
    // Match the compiler's aux stream budget (aux_stream_policy.h: 2).
    config->setMaxAuxStreams(2);
    const Values bias = Bias();
    const nvinfer1::Dims dims{2, {1, kElements}};
    auto* x = network->addInput("x", nvinfer1::DataType::kFLOAT, dims);
    auto* z = network->addInput("z", nvinfer1::DataType::kFLOAT, dims);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(z, nullptr);
    auto* constant = network->addConstant(
        dims,
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, bias.data(), kElements});
    ASSERT_NE(constant, nullptr);
    auto* product =
        network->addElementWise(*x, *z, nvinfer1::ElementWiseOperation::kPROD);
    ASSERT_NE(product, nullptr);
    auto* sum =
        network->addElementWise(*product->getOutput(0), *constant->getOutput(0),
                                nvinfer1::ElementWiseOperation::kSUM);
    ASSERT_NE(sum, nullptr);
    auto* relu = network->addActivation(*sum->getOutput(0),
                                        nvinfer1::ActivationType::kRELU);
    ASSERT_NE(relu, nullptr);
    relu->getOutput(0)->setName("y");
    network->markOutput(*relu->getOutput(0));
    auto* difference =
        network->addElementWise(*x, *z, nvinfer1::ElementWiseOperation::kSUB);
    ASSERT_NE(difference, nullptr);
    difference->getOutput(0)->setName("w");
    network->markOutput(*difference->getOutput(0));

    const std::vector<std::string> inputs = {"x", "z"};
    const std::vector<std::string> outputs = {"y", "w"};
    std::unique_ptr<nvinfer1::IHostMemory> step(
        builder->buildSerializedNetwork(*network, *config));
    ASSERT_NE(step, nullptr);
    ReportAuxStreams(logger, "decode", 1, step->data(), step->size());
    ASSERT_FALSE(HasFatalFailure());

    // The decode step: a bytecode with a step feed, whose token table the
    // runtime would register (none is: the feed stays pending).
    TensorRtStepFeed feed;
    feed.embeddings_port = 0;
    feed.logits_output_port = 0;
    feed.vocab = kElements;
    feed.dim = kElements;
    feed.table_offset = kTensorRtStepFeedNoTable;
    TensorRtBundleEntry entry{"decode", inputs, outputs, step->data(),
                              step->size()};
    entry.step_feed = &feed;
    auto decode = PackTensorRtSharedWeightShard({}, entry);
    ASSERT_TRUE(decode) << decode.Error().Message();
    auto plain = PackTensorRtBytecode("plain", inputs, outputs, step->data(),
                                      step->size());
    ASSERT_TRUE(plain) << plain.Error().Message();
    suite_->plain = std::move(*plain);

    const std::string full_path = suite_->directory + "/full.bin";
    const std::string sparse_path = suite_->directory + "/sparse.bin";
    ASSERT_TRUE(Write(full_path, *decode));
    ASSERT_TRUE(Write(sparse_path, *decode));
    auto full_locator = Locator(full_path, *decode);
    ASSERT_TRUE(full_locator) << full_locator.Error().Message();
    suite_->full_locator = std::move(*full_locator);
    auto sparse_locator = Locator(sparse_path, *decode);
    ASSERT_TRUE(sparse_locator) << sparse_locator.Error().Message();
    suite_->sparse_locator = std::move(*sparse_locator);

    // The batched engines, as the compiler builds them from the step's
    // network, beside the decode engine's artifact.
    for (int32_t slots = 2; slots <= kSlots; ++slots) {
      int32_t merged = 0;
      std::vector<std::unique_ptr<nvinfer1::IPluginV3>> plugins;
      auto slot_network =
          BuildSlotDecodeNetwork(*builder, *network, slots, &merged, &plugins);
      ASSERT_TRUE(slot_network) << slot_network.Error().Message();
      std::unique_ptr<nvinfer1::INetworkDefinition> batched_network(
          *slot_network);
      std::unique_ptr<nvinfer1::IHostMemory> batched(
          builder->buildSerializedNetwork(*batched_network, *config));
      ASSERT_NE(batched, nullptr) << slots << " slots";
      const std::string engine_name = "decode_slots" + std::to_string(slots);
      ReportAuxStreams(logger, engine_name.c_str(), slots, batched->data(),
                       batched->size());
      ASSERT_FALSE(HasFatalFailure());
      std::vector<std::string> slot_inputs, slot_outputs;
      for (int32_t s = 0; s < slots; ++s) {
        for (const auto& name : inputs) {
          slot_inputs.push_back(SlotTensorName(name, s));
        }
        for (const auto& name : outputs) {
          slot_outputs.push_back(SlotTensorName(name, s));
        }
      }
      auto packed = PackTensorRtBytecode(engine_name, slot_inputs, slot_outputs,
                                         batched->data(), batched->size());
      ASSERT_TRUE(packed) << packed.Error().Message();
      ASSERT_TRUE(Write(SlotArtifactPath(full_path, slots), *packed));
      if (slots == 2) {
        ASSERT_TRUE(Write(SlotArtifactPath(sparse_path, slots), *packed));
      }
    }

    // Same step with CaptureTrapPlugin on y, for deterministic capture-failure
    // recovery and strict-mode tests.
    std::unique_ptr<nvinfer1::INetworkDefinition> trap_network(
        builder->createNetworkV2(0));
    ASSERT_NE(trap_network, nullptr);
    auto* tx = trap_network->addInput("x", nvinfer1::DataType::kFLOAT, dims);
    auto* tz = trap_network->addInput("z", nvinfer1::DataType::kFLOAT, dims);
    auto* tconst = trap_network->addConstant(
        dims,
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, bias.data(), kElements});
    auto* tprod = trap_network->addElementWise(
        *tx, *tz, nvinfer1::ElementWiseOperation::kPROD);
    auto* tsum = trap_network->addElementWise(
        *tprod->getOutput(0), *tconst->getOutput(0),
        nvinfer1::ElementWiseOperation::kSUM);
    auto* trelu = trap_network->addActivation(*tsum->getOutput(0),
                                              nvinfer1::ActivationType::kRELU);
    CaptureTrapPlugin trap_plugin;
    nvinfer1::ITensor* trap_in = trelu->getOutput(0);
    auto* trap_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *trap_network, &trap_in, 1, trap_plugin);
    ASSERT_NE(trap_layer, nullptr);
    trap_layer->setName("capture_trap");
    trap_layer->getOutput(0)->setName("y");
    trap_network->markOutput(*trap_layer->getOutput(0));
    auto* tdiff = trap_network->addElementWise(
        *tx, *tz, nvinfer1::ElementWiseOperation::kSUB);
    tdiff->getOutput(0)->setName("w");
    trap_network->markOutput(*tdiff->getOutput(0));

    std::unique_ptr<nvinfer1::IHostMemory> trap_step(
        builder->buildSerializedNetwork(*trap_network, *config));
    ASSERT_NE(trap_step, nullptr);
    TensorRtBundleEntry trap_entry{"decode", inputs, outputs, trap_step->data(),
                                   trap_step->size()};
    trap_entry.step_feed = &feed;
    auto trap_decode = PackTensorRtSharedWeightShard({}, trap_entry);
    ASSERT_TRUE(trap_decode) << trap_decode.Error().Message();
    const std::string trap_path = suite_->directory + "/trap.bin";
    ASSERT_TRUE(Write(trap_path, *trap_decode));
    auto trap_locator = Locator(trap_path, *trap_decode);
    ASSERT_TRUE(trap_locator) << trap_locator.Error().Message();
    suite_->trap_locator = std::move(*trap_locator);

    int32_t trap_merged = 0;
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> trap_plugins;
    auto trap_slot_net = BuildSlotDecodeNetwork(
        *builder, *trap_network, /*slots=*/2, &trap_merged, &trap_plugins);
    ASSERT_TRUE(trap_slot_net) << trap_slot_net.Error().Message();
    std::unique_ptr<nvinfer1::INetworkDefinition> trap_batched_net(
        *trap_slot_net);
    std::unique_ptr<nvinfer1::IHostMemory> trap_batched(
        builder->buildSerializedNetwork(*trap_batched_net, *config));
    ASSERT_NE(trap_batched, nullptr);
    std::vector<std::string> trap_in_names, trap_out_names;
    for (int32_t s = 0; s < 2; ++s) {
      for (const auto& name : inputs) {
        trap_in_names.push_back(SlotTensorName(name, s));
      }
      for (const auto& name : outputs) {
        trap_out_names.push_back(SlotTensorName(name, s));
      }
    }
    auto trap_packed =
        PackTensorRtBytecode("decode_slots2", trap_in_names, trap_out_names,
                             trap_batched->data(), trap_batched->size());
    ASSERT_TRUE(trap_packed) << trap_packed.Error().Message();
    ASSERT_TRUE(Write(SlotArtifactPath(trap_path, 2), *trap_packed));

    suite_->built = true;
  }

  // --- Contexts and buffers ------------------------------------------------

  LiteRtStatus CreateContext(const std::vector<uint8_t>& bytes,
                             const char* name,
                             LiteRtDispatchInvocationContext* context) {
    LiteRtMemBuffer buffer{};
    buffer.fd = -1;
    buffer.base_addr = bytes.data();
    buffer.size = bytes.size();
    const LiteRtStatus status = interface_->invocation_context_create(
        &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel, &buffer, name,
        2, 2, context);
    if (status == kLiteRtStatusOk) contexts_.push_back(*context);
    return status;
  }

  void DestroyContext(LiteRtDispatchInvocationContext context) {
    contexts_.erase(std::find(contexts_.begin(), contexts_.end(), context));
    EXPECT_EQ(interface_->invocation_context_destroy(context), kLiteRtStatusOk);
  }

  LiteRtDispatchNvidiaDecodeSlots CreateHandle() {
    LiteRtDispatchNvidiaDecodeSlots handle = nullptr;
    EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsCreate(&handle), kLiteRtStatusOk);
    EXPECT_NE(handle, nullptr);
    if (handle != nullptr) handles_.push_back(handle);
    return handle;
  }

  void DestroyHandle(LiteRtDispatchNvidiaDecodeSlots handle) {
    handles_.erase(std::find(handles_.begin(), handles_.end(), handle));
    LiteRtDispatchNvidiaDecodeSlotsDestroy(handle);
  }

  // A CUDA tensor buffer of the dispatch library, registered with the
  // device context.
  void MakeBuffer(TestBuffer* buffer) {
    auto type = TensorType();
    ASSERT_EQ(handlers_->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                     kBytes, kBytes, &buffer->info),
              kLiteRtStatusOk);
    buffers_.push_back(buffer);
    buffer->device_ptr = buffer->info->memory_handle;
    ASSERT_EQ(interface_->register_tensor_buffer(device_, buffer->buffer(),
                                                 &buffer->handle),
              kLiteRtStatusOk);
  }

  void MakeBuffers(StepBuffers* buffers) {
    for (TestBuffer* buffer :
         {&buffers->x, &buffers->z, &buffers->y, &buffers->w}) {
      MakeBuffer(buffer);
      ASSERT_FALSE(HasFatalFailure());
    }
  }

  void Attach(LiteRtDispatchInvocationContext context,
              const StepBuffers& buffers) {
    ASSERT_EQ(interface_->attach_input(context, 0, buffers.x.handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_input(context, 1, buffers.z.handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(context, 0, buffers.y.handle),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->attach_output(context, 1, buffers.w.handle),
              kLiteRtStatusOk);
  }

  // What the host writes through the buffer's lock (it reaches the device
  // when an invocation or a step reads the buffer).
  void Write(const TestBuffer& buffer, const Values& values) {
    void* host = nullptr;
    ASSERT_EQ(handlers_->lock_func(buffer.info,
                                   kLiteRtTensorBufferLockModeWrite, &host),
              kLiteRtStatusOk);
    ASSERT_NE(host, nullptr);
    std::memcpy(host, values.data(), kBytes);
    ASSERT_EQ(handlers_->unlock_func(buffer.info), kLiteRtStatusOk);
  }

  // What the host reads through the buffer's lock.
  Values Read(const TestBuffer& buffer) {
    Values values;
    values.fill(-12345.0f);
    void* host = nullptr;
    EXPECT_EQ(handlers_->lock_func(buffer.info, kLiteRtTensorBufferLockModeRead,
                                   &host),
              kLiteRtStatusOk);
    if (host == nullptr) return values;
    std::memcpy(values.data(), host, kBytes);
    EXPECT_EQ(handlers_->unlock_func(buffer.info), kLiteRtStatusOk);
    return values;
  }

  // The buffer's device memory itself, written and read behind the
  // dispatch's back.
  void FillDevice(const TestBuffer& buffer, float value) {
    Values values;
    values.fill(value);
    ASSERT_EQ(cudaMemcpy(buffer.device_ptr, values.data(), kBytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  }

  Values Device(const TestBuffer& buffer) {
    Values values;
    values.fill(-12345.0f);
    EXPECT_EQ(cudaMemcpy(values.data(), buffer.device_ptr, kBytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  void WriteInputs(const StepBuffers& buffers, int slot, int set) {
    Write(buffers.x, InputX(slot, set));
    Write(buffers.z, InputZ(slot, set));
  }

  Outputs ReadOutputs(const StepBuffers& buffers) {
    return Outputs{Read(buffers.y), Read(buffers.w)};
  }

  // The decode engine's own invocation on the inputs of (slot, set), in the
  // reference buffers.
  Outputs Reference(LiteRtDispatchInvocationContext context, int slot,
                    int set) {
    WriteInputs(reference_, slot, set);
    Attach(context, reference_);
    EXPECT_EQ(interface_->invoke(context), kLiteRtStatusOk);
    return ReadOutputs(reference_);
  }

  // Binds `buffers` as slot `slot`: the armed invocation and its outcome.
  void Bind(LiteRtDispatchNvidiaDecodeSlots handle,
            LiteRtDispatchInvocationContext context, int32_t slot,
            const StepBuffers& buffers) {
    Attach(context, buffers);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, slot),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, slot),
              kLiteRtStatusOk);
  }

  LiteRtStatus Step(LiteRtDispatchNvidiaDecodeSlots handle,
                    std::vector<int32_t> slots) {
    return LiteRtDispatchNvidiaDecodeSlotsStep(
        handle, slots.data(), static_cast<int32_t>(slots.size()));
  }

  // Slot `slot`'s outputs after a step on the inputs of (slot, set).
  void ExpectSlot(int slot, int set, const Outputs& reference,
                  const std::string& what) {
    ExpectOutputs(ReadOutputs(slots_[slot]), reference, InputX(slot, set),
                  InputZ(slot, set),
                  what + ", slot " + std::to_string(slot) + ", set " +
                      std::to_string(set));
  }

  static Suite* suite_;
  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  const LiteRtCustomTensorBufferHandlersDef_V1* handlers_ = nullptr;
  LiteRtDispatchDeviceContext device_ = nullptr;
  LiteRtDispatchInvocationContext decode_ = nullptr;
  std::array<StepBuffers, kSlots> slots_;
  // The buffers of the decode engine's own invocations, and a set for what a
  // test binds beyond the slots.
  StepBuffers reference_;
  StepBuffers extra_;
  // A buffer in host memory, for a test that registers it.
  TestBuffer host_;
  std::vector<TestBuffer*> buffers_;
  std::vector<LiteRtDispatchInvocationContext> contexts_;
  std::vector<LiteRtDispatchNvidiaDecodeSlots> handles_;
  // The library's log is captured (SetUp), and what a test checks in it.
  bool capturing_ = false;
  bool forbid_capture_fallback_ = false;
  bool expect_step_error_ = false;
  std::vector<std::string> expected_log_;
  std::vector<std::string> forbidden_log_;

  // Computes the decode engine's own reference outputs for every slot and both
  // input sets before any slot is bound.
  void ComputeReferences(LiteRtDispatchInvocationContext context,
                         Outputs (&reference)[kSlots][2]) {
    for (int slot = 0; slot < kSlots; ++slot) {
      for (int set = 0; set < 2; ++set) {
        reference[slot][set] = Reference(context, slot, set);
        ASSERT_FALSE(HasFatalFailure());
        ExpectValues(reference[slot][set].y,
                     ExpectedY(InputX(slot, set), InputZ(slot, set)),
                     "the decode engine's y");
        ExpectValues(reference[slot][set].w,
                     ExpectedW(InputX(slot, set), InputZ(slot, set)),
                     "the decode engine's w");
      }
    }
  }

  // Steps of 2 slots and of all kSlots slots, 300 times each on the same
  // bindings (the 2nd captures, the rest replay), bit-compared with the decode
  // engine's own invocation at every step (including 1, 2, 3, 50, 300); then
  // slot 1 rebound to other buffers and 300 more; then a step of one slot
  // fewer and back.
  void RepeatSteps(LiteRtDispatchNvidiaDecodeSlots handle,
                   const Outputs (&reference)[kSlots][2]) {
    constexpr int kRounds = 300;
    const StepBuffers* slot1 = &slots_[1];
    const auto buffers = [&](int slot) -> const StepBuffers& {
      return slot == 1 ? *slot1 : slots_[slot];
    };
    const auto run_steps = [&](const std::vector<int32_t>& slots, int rounds,
                               const std::string& phase) {
      for (int step_num = 1; step_num <= rounds; ++step_num) {
        const int set = (step_num - 1) % 2;
        for (int32_t slot : slots) WriteInputs(buffers(slot), slot, set);
        ASSERT_EQ(Step(handle, slots), kLiteRtStatusOk)
            << phase << " step " << step_num;
        for (int32_t slot : slots) {
          const Outputs outputs = ReadOutputs(buffers(slot));
          const Outputs& ref = reference[slot][set];
          const bool checkpoint = step_num == 1 || step_num == 2 ||
                                  step_num == 3 || step_num == 50 ||
                                  step_num == rounds;
          if (checkpoint ||
              std::memcmp(outputs.y.data(), ref.y.data(), kBytes) != 0 ||
              std::memcmp(outputs.w.data(), ref.w.data(), kBytes) != 0) {
            ExpectOutputs(outputs, ref, InputX(slot, set), InputZ(slot, set),
                          phase + " step " + std::to_string(step_num) +
                              " slot " + std::to_string(slot));
            ASSERT_FALSE(HasFatalFailure());
          }
        }
      }
    };
    const auto rebind_slot1 = [&](const StepBuffers& target) {
      slot1 = &target;
      Bind(handle, decode_, 1, *slot1);
    };

    // 2 slots x 300, rebind slot 1, 300 more, then 1 slot fewer ({0}) and back.
    run_steps({0, 1}, kRounds, "2-slot initial");
    ASSERT_FALSE(HasFatalFailure());
    rebind_slot1(extra_);
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0, 1}, kRounds, "2-slot rebound");
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0}, 5, "1-slot fewer");
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0, 1}, 5, "2-slot back");
    ASSERT_FALSE(HasFatalFailure());

    // Restore slot 1, then all kSlots slots x 300, rebind, 300 more, then one
    // slot fewer ({0, 1, 2}) and back.
    rebind_slot1(slots_[1]);
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0, 1, 2, 3}, kRounds, "4-slot initial");
    ASSERT_FALSE(HasFatalFailure());
    rebind_slot1(extra_);
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0, 1, 2, 3}, kRounds, "4-slot rebound");
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0, 1, 2}, 5, "3-slot fewer");
    ASSERT_FALSE(HasFatalFailure());
    run_steps({0, 1, 2, 3}, 5, "4-slot back");
    ASSERT_FALSE(HasFatalFailure());
    rebind_slot1(slots_[1]);
    ASSERT_FALSE(HasFatalFailure());
  }

  // Runs RepeatSteps beside a second thread doing what another slot's prefill
  // does: invoking another engine on its own device context while creating,
  // locking (write + read), unlocking, and destroying CUDA tensor buffers.
  void RunBesidePrefillAndBufferChurn(const char* graph_mode,
                                      bool forbid_fallback) {
    Outputs reference[kSlots][2];
    ComputeReferences(decode_, reference);
    ASSERT_FALSE(HasFatalFailure());

    ScopedEnv graph_env("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH", graph_mode);
    forbid_capture_fallback_ = forbid_fallback;

    LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
    ASSERT_NE(handle, nullptr);
    for (int slot = 0; slot < kSlots; ++slot) {
      Bind(handle, decode_, slot, slots_[slot]);
      ASSERT_FALSE(HasFatalFailure());
    }
    ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
              kLiteRtStatusOk);

    // Separate device context and buffers for the concurrent prefill thread.
    LiteRtDispatchDeviceContext other_device = nullptr;
    ASSERT_EQ(
        interface_->device_context_create(&runtime_, nullptr, &other_device),
        kLiteRtStatusOk);
    StepBuffers plain_bufs;
    const auto make_other_buffer = [&](TestBuffer* buf) {
      auto type = TensorType();
      ASSERT_EQ(handlers_->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                       kBytes, kBytes, &buf->info),
                kLiteRtStatusOk);
      buf->device_ptr = buf->info->memory_handle;
      ASSERT_EQ(interface_->register_tensor_buffer(other_device, buf->buffer(),
                                                   &buf->handle),
                kLiteRtStatusOk);
    };
    for (TestBuffer* buf :
         {&plain_bufs.x, &plain_bufs.z, &plain_bufs.y, &plain_bufs.w}) {
      make_other_buffer(buf);
      ASSERT_FALSE(HasFatalFailure());
    }
    LiteRtMemBuffer plain_mem{};
    plain_mem.fd = -1;
    plain_mem.base_addr = suite_->plain.data();
    plain_mem.size = suite_->plain.size();
    LiteRtDispatchInvocationContext plain = nullptr;
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, other_device, kLiteRtDispatchExecutableTypeMlModel,
                  &plain_mem, "plain", 2, 2, &plain),
              kLiteRtStatusOk);
    Attach(plain, plain_bufs);
    ASSERT_FALSE(HasFatalFailure());

    std::atomic<bool> stop{false};
    std::atomic<int> prefill_failures{0};
    std::atomic<int> prefill_rounds{0};
    std::thread prefill_thread([&] {
      int round = 0;
      auto type = TensorType();
      while (!stop.load(std::memory_order_relaxed) &&
             prefill_failures.load(std::memory_order_relaxed) == 0) {
        const int set = round % 2;
        const Values in_x = InputX(5, set);
        const Values in_z = InputZ(5, set);
        const auto write_buf = [&](const TestBuffer& b, const Values& vals) {
          void* host = nullptr;
          if (handlers_->lock_func(b.info, kLiteRtTensorBufferLockModeWrite,
                                   &host) != kLiteRtStatusOk ||
              host == nullptr) {
            return false;
          }
          std::memcpy(host, vals.data(), kBytes);
          return handlers_->unlock_func(b.info) == kLiteRtStatusOk;
        };
        const auto read_buf = [&](const TestBuffer& b, Values* vals) {
          void* host = nullptr;
          if (handlers_->lock_func(b.info, kLiteRtTensorBufferLockModeRead,
                                   &host) != kLiteRtStatusOk ||
              host == nullptr) {
            return false;
          }
          std::memcpy(vals->data(), host, kBytes);
          return handlers_->unlock_func(b.info) == kLiteRtStatusOk;
        };
        Values out_y, out_w;
        if (!write_buf(plain_bufs.x, in_x) || !write_buf(plain_bufs.z, in_z) ||
            interface_->invoke(plain) != kLiteRtStatusOk ||
            !read_buf(plain_bufs.y, &out_y) ||
            !read_buf(plain_bufs.w, &out_w) || out_y != ExpectedY(in_x, in_z) ||
            out_w != ExpectedW(in_x, in_z)) {
          ++prefill_failures;
          break;
        }
        // Create, lock (write + read), unlock, and destroy a CUDA tensor
        // buffer alongside the capturing batched engine.
        HwMemoryInfoPtr temp = nullptr;
        void* host = nullptr;
        if (handlers_->create_func(nullptr, nullptr, &type, kCudaBufferType,
                                   kBytes, kBytes, &temp) != kLiteRtStatusOk ||
            temp == nullptr) {
          ++prefill_failures;
          break;
        }
        bool buf_ok =
            handlers_->lock_func(temp, kLiteRtTensorBufferLockModeWrite,
                                 &host) == kLiteRtStatusOk &&
            host != nullptr;
        if (buf_ok) {
          std::memcpy(host, in_x.data(), kBytes);
          buf_ok = handlers_->unlock_func(temp) == kLiteRtStatusOk;
        }
        Values check_vals;
        if (buf_ok) {
          host = nullptr;
          buf_ok = handlers_->lock_func(temp, kLiteRtTensorBufferLockModeRead,
                                        &host) == kLiteRtStatusOk &&
                   host != nullptr;
          if (buf_ok) {
            std::memcpy(check_vals.data(), host, kBytes);
            buf_ok = handlers_->unlock_func(temp) == kLiteRtStatusOk &&
                     check_vals == in_x;
          }
        }
        if (handlers_->destroy_func(temp) != kLiteRtStatusOk || !buf_ok) {
          ++prefill_failures;
          break;
        }
        ++round;
        prefill_rounds.fetch_add(1, std::memory_order_relaxed);
      }
    });

    RepeatSteps(handle, reference);
    stop.store(true, std::memory_order_relaxed);
    prefill_thread.join();

    EXPECT_EQ(interface_->invocation_context_destroy(plain), kLiteRtStatusOk);
    for (TestBuffer* buf :
         {&plain_bufs.x, &plain_bufs.z, &plain_bufs.y, &plain_bufs.w}) {
      EXPECT_EQ(interface_->unregister_tensor_buffer(other_device, buf->handle),
                kLiteRtStatusOk);
      EXPECT_EQ(handlers_->destroy_func(buf->info), kLiteRtStatusOk);
    }
    EXPECT_EQ(interface_->device_context_destroy(other_device),
              kLiteRtStatusOk);

    EXPECT_EQ(prefill_failures.load(), 0);
    EXPECT_GT(prefill_rounds.load(), 0);
  }
};

DecodeSlotsCApiTest::Suite* DecodeSlotsCApiTest::suite_ = nullptr;

TEST_F(DecodeSlotsCApiTest, StepsOfOneToFourSlotsMatchTheDecodeEngine) {
  // The decode engine's own invocations first, as the engine runs without
  // slots: every slot's inputs of two steps.
  Outputs reference[kSlots][2];
  for (int slot = 0; slot < kSlots; ++slot) {
    for (int set = 0; set < 2; ++set) {
      reference[slot][set] = Reference(decode_, slot, set);
      ASSERT_FALSE(HasFatalFailure());
      ExpectValues(reference[slot][set].y,
                   ExpectedY(InputX(slot, set), InputZ(slot, set)),
                   "the decode engine's y");
      ExpectValues(reference[slot][set].w,
                   ExpectedW(InputX(slot, set), InputZ(slot, set)),
                   "the decode engine's w");
    }
  }

  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  for (int slot = 0; slot < kSlots; ++slot) {
    FillDevice(slots_[slot].y, 77.0f);
    FillDevice(slots_[slot].w, 78.0f);
    Bind(handle, decode_, slot, slots_[slot]);
    ASSERT_FALSE(HasFatalFailure()) << "slot " << slot;
  }
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
            kLiteRtStatusOk);
  for (int slot = 0; slot < kSlots; ++slot) {
    WriteInputs(slots_[slot], slot, /*set=*/0);
  }
  ASSERT_FALSE(HasFatalFailure());

  // One slot: the decode engine on the slot's buffers. What the host wrote to
  // the slot's outputs is not what it reads after the step.
  Values garbage;
  garbage.fill(-99.0f);
  Write(slots_[0].y, garbage);
  Write(slots_[0].w, garbage);
  ASSERT_EQ(Step(handle, {0}), kLiteRtStatusOk);
  ExpectSlot(0, 0, reference[0][0], "a step of slot 0");
  // No other slot ran.
  for (int slot = 1; slot < kSlots; ++slot) {
    Values untouched;
    untouched.fill(77.0f);
    ExpectValues(Device(slots_[slot].y), untouched,
                 "y of slot " + std::to_string(slot) + ", which did not step");
  }

  // Two slots, neither of them slot 0: the batched engine of 2 slots.
  ASSERT_EQ(Step(handle, {1, 2}), kLiteRtStatusOk);
  ExpectSlot(1, 0, reference[1][0], "a step of slots 1 and 2");
  ExpectSlot(2, 0, reference[2][0], "a step of slots 1 and 2");
  {
    Values untouched;
    untouched.fill(77.0f);
    ExpectValues(Device(slots_[3].y), untouched,
                 "y of slot 3, which did not step");
  }

  // Every slot.
  ASSERT_EQ(Step(handle, {0, 1, 2, 3}), kLiteRtStatusOk);
  for (int slot = 0; slot < kSlots; ++slot) {
    ExpectSlot(slot, 0, reference[slot][0], "a step of 4 slots");
  }

  // Slots 1 and 3 go on to their next inputs, in the batched engine of 2
  // slots with other buffers than before; slots 0 and 2 stay as they are.
  WriteInputs(slots_[1], 1, /*set=*/1);
  WriteInputs(slots_[3], 3, /*set=*/1);
  ASSERT_EQ(Step(handle, {1, 3}), kLiteRtStatusOk);
  ExpectSlot(1, 1, reference[1][1], "a step of slots 1 and 3");
  ExpectSlot(3, 1, reference[3][1], "a step of slots 1 and 3");
  ExpectSlot(0, 0, reference[0][0], "slot 0 beside a step of slots 1 and 3");
  ExpectSlot(2, 0, reference[2][0], "slot 2 beside a step of slots 1 and 3");

  // The same step again, with the addresses the engine has: the same result.
  ASSERT_EQ(Step(handle, {1, 3}), kLiteRtStatusOk);
  ExpectSlot(1, 1, reference[1][1], "the step of slots 1 and 3 again");
  ExpectSlot(3, 1, reference[3][1], "the step of slots 1 and 3 again");

  // One slot other than the first one that stepped alone, then three slots.
  WriteInputs(slots_[2], 2, /*set=*/1);
  ASSERT_EQ(Step(handle, {2}), kLiteRtStatusOk);
  ExpectSlot(2, 1, reference[2][1], "a step of slot 2");
  WriteInputs(slots_[0], 0, /*set=*/1);
  WriteInputs(slots_[2], 2, /*set=*/0);
  ASSERT_EQ(Step(handle, {0, 2, 3}), kLiteRtStatusOk);
  ExpectSlot(0, 1, reference[0][1], "a step of slots 0, 2 and 3");
  ExpectSlot(2, 0, reference[2][0], "a step of slots 0, 2 and 3");
  ExpectSlot(3, 1, reference[3][1], "a step of slots 0, 2 and 3");
  ExpectSlot(1, 1, reference[1][1], "slot 1 beside a step of slots 0, 2, 3");

  // The decode engine still runs an invocation of its own, in other buffers,
  // and leaves the slots alone.
  const Outputs again = Reference(decode_, 1, 0);
  ExpectSameBits(again.y, reference[1][0].y, "an invocation after the steps");
  ExpectSameBits(again.w, reference[1][0].w, "an invocation after the steps");
  ExpectSlot(1, 1, reference[1][1], "slot 1 after an invocation");
  // And the slots step again after it.
  ASSERT_EQ(Step(handle, {0, 1, 2, 3}), kLiteRtStatusOk);
  ExpectSlot(0, 1, reference[0][1], "a step after an invocation");
  ExpectSlot(1, 1, reference[1][1], "a step after an invocation");
  ExpectSlot(2, 0, reference[2][0], "a step after an invocation");
  ExpectSlot(3, 1, reference[3][1], "a step after an invocation");
  ASSERT_EQ(Step(handle, {3}), kLiteRtStatusOk);
  ExpectSlot(3, 1, reference[3][1], "a step of slot 3 after an invocation");
}

TEST_F(DecodeSlotsCApiTest, TheBindingInvocationRunsNothing) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  WriteInputs(slots_[0], 0, 0);
  FillDevice(slots_[0].y, 31.0f);
  FillDevice(slots_[0].w, 32.0f);
  Bind(handle, decode_, 0, slots_[0]);
  ASSERT_FALSE(HasFatalFailure());
  Values y, w;
  y.fill(31.0f);
  w.fill(32.0f);
  ExpectValues(Device(slots_[0].y), y, "y after the binding invocation");
  ExpectValues(Device(slots_[0].w), w, "w after the binding invocation");
  // What the host wrote before the slot was bound is the step's input.
  ASSERT_EQ(Step(handle, {0}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 0), InputZ(0, 0)),
               "y of the first step");
  ExpectValues(Read(slots_[0].w), ExpectedW(InputX(0, 0), InputZ(0, 0)),
               "w of the first step");
}

// A step is an entry point of the library as an invocation is: it waits for
// the tensor buffer copies that are queued and that nobody has waited for
// (LiteRtDispatchNvidiaCopyTensorBuffersAsync), also when they are copies of
// buffers that are not the step's.
TEST_F(DecodeSlotsCApiTest, AStepWaitsForTheQueuedTensorBufferCopies) {
  // The copies read the buffers through the runtime that the library is
  // initialized with.
  ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
            kLiteRtStatusOk);
  struct Uninitialize {
    ~Uninitialize() { interface->initialize(nullptr, nullptr, nullptr); }
    const LiteRtDispatchInterface_V1* interface;
  } uninitialize{interface_};
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  WriteInputs(slots_[0], 0, 0);
  Bind(handle, decode_, 0, slots_[0]);
  ASSERT_FALSE(HasFatalFailure());
  FillDevice(extra_.x, 41.0f);
  FillDevice(extra_.y, 42.0f);
  ASSERT_FALSE(HasFatalFailure());
  LiteRtDispatchNvidiaTensorBufferCopyStats before{};
  ASSERT_EQ(LiteRtDispatchNvidiaGetTensorBufferCopyStats(&before),
            kLiteRtStatusOk);
  const LiteRtDispatchNvidiaTensorBufferCopy copy{extra_.x.buffer(), 0,
                                                  extra_.y.buffer(), 0, kBytes};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  ASSERT_EQ(Step(handle, {0}), kLiteRtStatusOk);
  LiteRtDispatchNvidiaTensorBufferCopyStats after{};
  ASSERT_EQ(LiteRtDispatchNvidiaGetTensorBufferCopyStats(&after),
            kLiteRtStatusOk);
  // The copy was queued, and the step is who waited for it.
  EXPECT_EQ(after.queued_calls - before.queued_calls, 1u);
  EXPECT_EQ(after.joins - before.joins, 1u);
  Values copied;
  copied.fill(41.0f);
  ExpectValues(Device(extra_.y), copied, "the destination of the queued copy");
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 0), InputZ(0, 0)),
               "y of the step");
  ExpectValues(Read(slots_[0].w), ExpectedW(InputX(0, 0), InputZ(0, 0)),
               "w of the step");
}

TEST_F(DecodeSlotsCApiTest, ASlotCanBeBoundAgainToOtherBuffers) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, decode_, 0, slots_[0]);
  Bind(handle, decode_, 1, slots_[1]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2), kLiteRtStatusOk);
  WriteInputs(slots_[0], 0, 0);
  WriteInputs(slots_[1], 1, 0);
  ASSERT_EQ(Step(handle, {0, 1}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[1].y), ExpectedY(InputX(1, 0), InputZ(1, 0)),
               "y of slot 1");

  // Slot 1 moves to the extra buffers; its old ones are left alone.
  FillDevice(slots_[1].y, 55.0f);
  Bind(handle, decode_, 1, extra_);
  ASSERT_FALSE(HasFatalFailure());
  WriteInputs(extra_, 1, 1);
  ASSERT_EQ(Step(handle, {0, 1}), kLiteRtStatusOk);
  ExpectValues(Read(extra_.y), ExpectedY(InputX(1, 1), InputZ(1, 1)),
               "y of slot 1 in its new buffers");
  ExpectValues(Read(extra_.w), ExpectedW(InputX(1, 1), InputZ(1, 1)),
               "w of slot 1 in its new buffers");
  Values untouched;
  untouched.fill(55.0f);
  ExpectValues(Device(slots_[1].y), untouched, "y of slot 1's old buffers");
  ASSERT_EQ(Step(handle, {1}), kLiteRtStatusOk);
  ExpectValues(Read(extra_.y), ExpectedY(InputX(1, 1), InputZ(1, 1)),
               "y of slot 1 alone in its new buffers");
}

TEST_F(DecodeSlotsCApiTest, RefusesBuffersThatCannotBeASlot) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, decode_, 0, slots_[0]);
  ASSERT_FALSE(HasFatalFailure());
  WriteInputs(slots_[0], 0, 0);

  // A host buffer as an input: an invocation would stage it.
  host_.host = true;
  ASSERT_EQ(interface_->register_tensor_buffer(device_, host_.buffer(),
                                               &host_.handle),
            kLiteRtStatusOk);
  buffers_.push_back(&host_);
  Attach(decode_, extra_);
  ASSERT_EQ(interface_->attach_input(decode_, 0, host_.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(decode_), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 1),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(Step(handle, {1}), kLiteRtStatusErrorFailedPrecondition);

  // An output in an input's buffer: a state the step would rewrite in place.
  Attach(decode_, extra_);
  ASSERT_EQ(interface_->attach_output(decode_, 1, extra_.x.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(decode_), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 1),
            kLiteRtStatusErrorUnsupported);

  // An output that is another slot's.
  Attach(decode_, extra_);
  ASSERT_EQ(interface_->attach_output(decode_, 0, slots_[0].y.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(decode_), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 1),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(Step(handle, {1}), kLiteRtStatusErrorFailedPrecondition);

  // A bound slot keeps its buffers when binding it again is refused.
  Attach(decode_, extra_);
  ASSERT_EQ(interface_->attach_input(decode_, 0, host_.handle),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 0),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(decode_), kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 0),
            kLiteRtStatusErrorUnsupported);
  ASSERT_EQ(Step(handle, {0}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 0), InputZ(0, 0)),
               "y of slot 0 after a refused binding");

  // The buffers that were refused are a slot's once they are a step's own.
  Bind(handle, decode_, 1, extra_);
  ASSERT_FALSE(HasFatalFailure());
  WriteInputs(extra_, 1, 0);
  ASSERT_EQ(Step(handle, {1}), kLiteRtStatusOk);
  ExpectValues(Read(extra_.y), ExpectedY(InputX(1, 0), InputZ(1, 0)),
               "y of slot 1");
}

TEST_F(DecodeSlotsCApiTest, AHandleHasOneDecodeEngineAndAnEngineOneHandle) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, decode_, 0, slots_[0]);
  ASSERT_FALSE(HasFatalFailure());

  // Another decode context for the handle's slots.
  LiteRtDispatchInvocationContext other = nullptr;
  ASSERT_EQ(CreateContext(suite_->full_locator, "decode", &other),
            kLiteRtStatusOk);
  Attach(other, extra_);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(other), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 1),
            kLiteRtStatusErrorFailedPrecondition);

  // Another handle for the decode context's slots.
  LiteRtDispatchNvidiaDecodeSlots second = CreateHandle();
  ASSERT_NE(second, nullptr);
  Attach(decode_, extra_);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(second, 0),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(decode_), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(second, 0),
            kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(second, 1),
            kLiteRtStatusErrorFailedPrecondition);

  // The second handle takes the other context, and both step.
  Bind(second, other, 0, extra_);
  ASSERT_FALSE(HasFatalFailure());
  WriteInputs(slots_[0], 0, 0);
  WriteInputs(extra_, 1, 1);
  ASSERT_EQ(Step(handle, {0}), kLiteRtStatusOk);
  ASSERT_EQ(Step(second, {0}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 0), InputZ(0, 0)),
               "y of the first handle's slot");
  ExpectValues(Read(extra_.y), ExpectedY(InputX(1, 1), InputZ(1, 1)),
               "y of the second handle's slot");
}

TEST_F(DecodeSlotsCApiTest, OnlyADecodeStepsInvocationBindsASlot) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  // The same step without a step feed: another engine of the model.
  LiteRtDispatchInvocationContext plain = nullptr;
  ASSERT_EQ(CreateContext(suite_->plain, "plain", &plain), kLiteRtStatusOk);

  // The armed thread invokes the other engine: it runs as always, and the
  // thread stays armed.
  WriteInputs(extra_, 2, 1);
  Attach(plain, extra_);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->invoke(plain), kLiteRtStatusOk);
  ExpectValues(Read(extra_.y), ExpectedY(InputX(2, 1), InputZ(2, 1)),
               "y of the other engine");
  // The decode step's invocation then binds the slot.
  FillDevice(slots_[0].y, 41.0f);
  Attach(decode_, slots_[0]);
  ASSERT_EQ(interface_->invoke(decode_), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 0), kLiteRtStatusOk);
  Values untouched;
  untouched.fill(41.0f);
  ExpectValues(Device(slots_[0].y), untouched, "y after the binding");

  // Armed, and no decode step invoked: not bound, and disarmed, so that the
  // decode step's next invocation runs.
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 1),
            kLiteRtStatusErrorFailedPrecondition);
  const Outputs ran = Reference(decode_, 3, 0);
  ExpectValues(ran.y, ExpectedY(InputX(3, 0), InputZ(3, 0)),
               "y of the decode engine's invocation");
  EXPECT_EQ(Step(handle, {1}), kLiteRtStatusErrorFailedPrecondition);

  // A slot that was never armed.
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 2),
            kLiteRtStatusErrorFailedPrecondition);

  // Asking about another slot than the one the thread is armed for leaves it
  // armed: the decode step's invocation binds the slot.
  FillDevice(slots_[1].y, 43.0f);
  Attach(decode_, slots_[1]);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 2),
            kLiteRtStatusErrorFailedPrecondition);
  ASSERT_EQ(interface_->invoke(decode_), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 1), kLiteRtStatusOk);
  untouched.fill(43.0f);
  ExpectValues(Device(slots_[1].y), untouched, "y after binding slot 1");
  WriteInputs(slots_[1], 1, 1);
  ASSERT_EQ(Step(handle, {1}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[1].y), ExpectedY(InputX(1, 1), InputZ(1, 1)),
               "y of slot 1");

  // Armed on another thread: this thread's invocation runs.
  std::thread([&] {
    EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 3),
              kLiteRtStatusOk);
  }).join();
  const Outputs unarmed = Reference(decode_, 2, 0);
  ExpectValues(unarmed.y, ExpectedY(InputX(2, 0), InputZ(2, 0)),
               "y of an invocation another thread armed");
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 3),
            kLiteRtStatusErrorFailedPrecondition);
}

TEST_F(DecodeSlotsCApiTest, RefusesMalformedCalls) {
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsCreate(nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LiteRtDispatchNvidiaDecodeSlotsDestroy(nullptr);
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  const int32_t one[] = {0};
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(nullptr, 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, -1),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 8),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(nullptr, 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 8),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(nullptr, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 9),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsStep(nullptr, one, 1),
            kLiteRtStatusErrorInvalidArgument);

  // Nothing is bound: nothing to prepare or to step.
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2),
            kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(Step(handle, {0}), kLiteRtStatusErrorFailedPrecondition);

  Bind(handle, decode_, 0, slots_[0]);
  Bind(handle, decode_, 1, slots_[1]);
  Bind(handle, decode_, 3, slots_[3]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
            kLiteRtStatusOk);
  WriteInputs(slots_[0], 0, 0);
  WriteInputs(slots_[1], 1, 0);
  WriteInputs(slots_[3], 3, 0);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsStep(handle, nullptr, 1),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsStep(handle, one, 0),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsStep(handle, one, -1),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Step(handle, {1, 0}), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Step(handle, {1, 1}), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Step(handle, {0, 8}), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Step(handle, {-1, 0}), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Step(handle, {0, 1, 2, 3, 4, 5, 6, 7, 8}),
            kLiteRtStatusErrorInvalidArgument);
  // Slot 2 is not bound.
  EXPECT_EQ(Step(handle, {2}), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(Step(handle, {0, 1, 2}), kLiteRtStatusErrorFailedPrecondition);
  // None of that ran a step of the slots that are.
  ASSERT_EQ(Step(handle, {0, 1, 3}), kLiteRtStatusOk);
  for (int slot : {0, 1, 3}) {
    ExpectValues(Read(slots_[slot].y),
                 ExpectedY(InputX(slot, 0), InputZ(slot, 0)),
                 "y of slot " + std::to_string(slot));
  }
}

TEST_F(DecodeSlotsCApiTest, PrepareFailsForAMissingArtifactAndTheVariable) {
  expect_step_error_ = true;
  // The decode engine whose artifact has the batched engine of 2 slots only.
  LiteRtDispatchInvocationContext sparse = nullptr;
  ASSERT_EQ(CreateContext(suite_->sparse_locator, "decode", &sparse),
            kLiteRtStatusOk);
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  for (int slot = 0; slot < 3; ++slot) {
    Bind(handle, sparse, slot, slots_[slot]);
    ASSERT_FALSE(HasFatalFailure());
    WriteInputs(slots_[slot], slot, 0);
  }
  // No artifact of 3 slots.
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 3),
            kLiteRtStatusErrorNotFound);
  // More slots than LITERT_NVIDIA_DISPATCH_SLOTS.
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots + 1),
            kLiteRtStatusErrorNotFound);
  // What was loaded on the way steps; what was not does not.
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 1), kLiteRtStatusOk);
  ASSERT_EQ(Step(handle, {0, 2}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 0), InputZ(0, 0)),
               "y of slot 0");
  ExpectValues(Read(slots_[2].y), ExpectedY(InputX(2, 0), InputZ(2, 0)),
               "y of slot 2");
  FillDevice(slots_[1].y, 66.0f);
  EXPECT_EQ(Step(handle, {0, 1, 2}), kLiteRtStatusErrorFailedPrecondition);
  Values untouched;
  untouched.fill(66.0f);
  ExpectValues(Device(slots_[1].y), untouched,
               "y of slot 1 after a step that had no engine");
  ASSERT_EQ(Step(handle, {1}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[1].y), ExpectedY(InputX(1, 0), InputZ(1, 0)),
               "y of slot 1");
}

TEST_F(DecodeSlotsCApiTest, TheHandleMayGoBeforeTheDecodeEngine) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, decode_, 0, slots_[0]);
  Bind(handle, decode_, 1, slots_[1]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2), kLiteRtStatusOk);
  WriteInputs(slots_[0], 0, 0);
  WriteInputs(slots_[1], 1, 0);
  ASSERT_EQ(Step(handle, {0, 1}), kLiteRtStatusOk);
  DestroyHandle(handle);

  // The engine goes on without slots.
  const Outputs ran = Reference(decode_, 2, 1);
  ExpectValues(ran.y, ExpectedY(InputX(2, 1), InputZ(2, 1)),
               "y of an invocation after the handle");
  ExpectValues(ran.w, ExpectedW(InputX(2, 1), InputZ(2, 1)),
               "w of an invocation after the handle");

  // And takes the slots of a new handle.
  LiteRtDispatchNvidiaDecodeSlots next = CreateHandle();
  ASSERT_NE(next, nullptr);
  Bind(next, decode_, 0, slots_[1]);
  Bind(next, decode_, 1, slots_[0]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(next, 2), kLiteRtStatusOk);
  WriteInputs(slots_[0], 0, 1);
  WriteInputs(slots_[1], 1, 1);
  ASSERT_EQ(Step(next, {0, 1}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 1), InputZ(0, 1)),
               "y of the new handle's slot 1");
  ExpectValues(Read(slots_[1].y), ExpectedY(InputX(1, 1), InputZ(1, 1)),
               "y of the new handle's slot 0");
}

TEST_F(DecodeSlotsCApiTest, TheDecodeEngineMayGoBeforeTheHandle) {
  LiteRtDispatchInvocationContext context = nullptr;
  ASSERT_EQ(CreateContext(suite_->full_locator, "decode", &context),
            kLiteRtStatusOk);
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, context, 0, slots_[0]);
  Bind(handle, context, 1, slots_[1]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2), kLiteRtStatusOk);
  WriteInputs(slots_[0], 0, 0);
  WriteInputs(slots_[1], 1, 0);
  ASSERT_EQ(Step(handle, {0, 1}), kLiteRtStatusOk);
  DestroyContext(context);

  FillDevice(slots_[0].y, 21.0f);
  EXPECT_EQ(Step(handle, {0}), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(Step(handle, {0, 1}), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2),
            kLiteRtStatusErrorFailedPrecondition);
  Values untouched;
  untouched.fill(21.0f);
  ExpectValues(Device(slots_[0].y), untouched, "y after the engine went");

  // The handle's slots were that engine's: it takes no slot of another
  // decode engine, which would step beside slots bound to buffers the first
  // one ran on.
  Attach(decode_, extra_);
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsBindNext(handle, 2),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invoke(decode_), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsBound(handle, 2),
            kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(Step(handle, {2}), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(Step(handle, {0}), kLiteRtStatusErrorFailedPrecondition);
  EXPECT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 1),
            kLiteRtStatusErrorFailedPrecondition);
  // The other engine is no slots engine for it, and runs.
  const Outputs ran = Reference(decode_, 3, 1);
  ExpectValues(ran.y, ExpectedY(InputX(3, 1), InputZ(3, 1)),
               "y of the other decode engine");
  // It takes the slots of a handle of its own.
  LiteRtDispatchNvidiaDecodeSlots own = CreateHandle();
  ASSERT_NE(own, nullptr);
  Bind(own, decode_, 0, slots_[0]);
  ASSERT_FALSE(HasFatalFailure());
  WriteInputs(slots_[0], 0, 1);
  ASSERT_EQ(Step(own, {0}), kLiteRtStatusOk);
  ExpectValues(Read(slots_[0].y), ExpectedY(InputX(0, 1), InputZ(0, 1)),
               "y of the other decode engine's slot");
  // The first handle is destroyed with the test.
}

// Launch after launch in default mode (capture on with recovery on failure):
// must pass on every device.
TEST_F(DecodeSlotsCApiTest, StepsRepeatWithRebindsDefault) {
  Outputs reference[kSlots][2];
  ComputeReferences(decode_, reference);
  ASSERT_FALSE(HasFatalFailure());
  ScopedEnv graph_env("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH", nullptr);
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  for (int slot = 0; slot < kSlots; ++slot) {
    Bind(handle, decode_, slot, slots_[slot]);
    ASSERT_FALSE(HasFatalFailure());
  }
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
            kLiteRtStatusOk);
  RepeatSteps(handle, reference);
}

// The same in strict capture mode: passes iff TensorRT-RTX captures the
// batched engines without error or fallback on this device.
TEST_F(DecodeSlotsCApiTest, StepsRepeatWithRebindsStrict) {
  Outputs reference[kSlots][2];
  ComputeReferences(decode_, reference);
  ASSERT_FALSE(HasFatalFailure());
  ScopedEnv graph_env("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH", "strict");
  forbid_capture_fallback_ = true;
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  for (int slot = 0; slot < kSlots; ++slot) {
    Bind(handle, decode_, slot, slots_[slot]);
    ASSERT_FALSE(HasFatalFailure());
  }
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
            kLiteRtStatusOk);
  for (int slots = 2; slots <= kSlots; ++slots) {
    expected_log_.push_back("the batched decode engine of " +
                            std::to_string(slots) +
                            " slots runs with strict CUDA graph capture");
  }
  RepeatSteps(handle, reference);
}

// The same with the batched engines opened without capture
// (LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=0).
TEST_F(DecodeSlotsCApiTest, StepsRepeatWithRebindsWithoutGraphCapture) {
  Outputs reference[kSlots][2];
  ComputeReferences(decode_, reference);
  ASSERT_FALSE(HasFatalFailure());
  ScopedEnv graph_env("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH", "0");
  forbid_capture_fallback_ = true;
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  for (int slot = 0; slot < kSlots; ++slot) {
    Bind(handle, decode_, slot, slots_[slot]);
    ASSERT_FALSE(HasFatalFailure());
  }
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
            kLiteRtStatusOk);
  for (int slots = 2; slots <= kSlots; ++slots) {
    expected_log_.push_back("the batched decode engine of " +
                            std::to_string(slots) +
                            " slots runs without CUDA graph capture");
  }
  expected_log_.push_back("(without CUDA graph capture)");
  RepeatSteps(handle, reference);
}

// Repeated steps, rebinds, and slot-count changes beside a thread invoking
// another engine and creating/locking/destroying CUDA tensor buffers (default
// mode: must pass on every device).
TEST_F(DecodeSlotsCApiTest, StepsBesidePrefillAndBufferChurnDefault) {
  RunBesidePrefillAndBufferChurn(/*graph_mode=*/nullptr,
                                 /*forbid_fallback=*/false);
}

// The same beside concurrent prefill and buffer churn in strict capture mode.
TEST_F(DecodeSlotsCApiTest, StepsBesidePrefillAndBufferChurnStrict) {
  RunBesidePrefillAndBufferChurn(/*graph_mode=*/"strict",
                                 /*forbid_fallback=*/true);
}

// A capture failure inside a batched launch is recovered in default mode: the
// step succeeds with bit-exact outputs, the engine runs without graphs from
// then on (including after a rebind), and the end-of-life log says so.
TEST_F(DecodeSlotsCApiTest, CaptureFailureRecoversAndRunsWithoutGraphs) {
  LiteRtDispatchInvocationContext trap_decode = nullptr;
  ASSERT_EQ(CreateContext(suite_->trap_locator, "decode", &trap_decode),
            kLiteRtStatusOk);
  Outputs reference[kSlots][2];
  ComputeReferences(trap_decode, reference);
  ASSERT_FALSE(HasFatalFailure());

  ScopedEnv graph_env("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH", nullptr);
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, trap_decode, 0, slots_[0]);
  Bind(handle, trap_decode, 1, slots_[1]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2), kLiteRtStatusOk);

  struct TrapReset {
    ~TrapReset() {
      g_trap_fail_on_capture.store(false, std::memory_order_relaxed);
    }
  } reset;
  g_trap_capture_failures.store(0, std::memory_order_relaxed);
  g_trap_fail_on_capture.store(true, std::memory_order_relaxed);

  // First 10 steps on the same bindings: launch 1 is direct, launch 2 triggers
  // capture -> trap invalidates capture -> recovery runs without graphs and
  // succeeds; steps 3..10 run without graphs.
  for (int step_num = 1; step_num <= 10; ++step_num) {
    const int set = (step_num - 1) % 2;
    WriteInputs(slots_[0], 0, set);
    WriteInputs(slots_[1], 1, set);
    ASSERT_EQ(Step(handle, {0, 1}), kLiteRtStatusOk) << "step " << step_num;
    ExpectSlot(0, set, reference[0][set],
               "recovered step " + std::to_string(step_num));
    ExpectSlot(1, set, reference[1][set],
               "recovered step " + std::to_string(step_num));
  }
  const int failures_after_recovery =
      g_trap_capture_failures.load(std::memory_order_relaxed);
  EXPECT_GE(failures_after_recovery, 1);

  // After a rebind, the engine stays without graphs (no new capture attempt).
  Bind(handle, trap_decode, 1, extra_);
  ASSERT_FALSE(HasFatalFailure());
  for (int step_num = 1; step_num <= 10; ++step_num) {
    const int set = (step_num - 1) % 2;
    WriteInputs(slots_[0], 0, set);
    WriteInputs(extra_, 1, set);
    ASSERT_EQ(Step(handle, {0, 1}), kLiteRtStatusOk)
        << "rebound step " << step_num;
    ExpectSlot(0, set, reference[0][set],
               "rebound recovered step " + std::to_string(step_num));
    ExpectOutputs(
        ReadOutputs(extra_), reference[1][set], InputX(1, set), InputZ(1, set),
        "rebound recovered step " + std::to_string(step_num) + " slot 1");
  }
  EXPECT_EQ(g_trap_capture_failures.load(std::memory_order_relaxed),
            failures_after_recovery);

  expected_log_.push_back(
      "a launch of the batched decode engine of 2 slots failed with CUDA graph "
      "capture; the engine runs without it");
  expected_log_.push_back("(ran without CUDA graphs after a failed capture)");
}

// Under LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH=strict, a capture failure is a
// Step error (no recovery), and streams are drained before Step returns.
TEST_F(DecodeSlotsCApiTest, StrictModeFailsOnCaptureFailure) {
  expect_step_error_ = true;
  LiteRtDispatchInvocationContext trap_decode = nullptr;
  ASSERT_EQ(CreateContext(suite_->trap_locator, "decode", &trap_decode),
            kLiteRtStatusOk);
  Outputs reference[kSlots][2];
  ComputeReferences(trap_decode, reference);
  ASSERT_FALSE(HasFatalFailure());

  ScopedEnv graph_env("LITERT_NVIDIA_DISPATCH_SLOTS_CUDA_GRAPH", "strict");
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  Bind(handle, trap_decode, 0, slots_[0]);
  Bind(handle, trap_decode, 1, slots_[1]);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, 2), kLiteRtStatusOk);

  struct TrapReset {
    ~TrapReset() {
      g_trap_fail_on_capture.store(false, std::memory_order_relaxed);
    }
  } reset;
  g_trap_capture_failures.store(0, std::memory_order_relaxed);
  g_trap_fail_on_capture.store(true, std::memory_order_relaxed);

  // Step 1 runs directly; within the next few steps TensorRT-RTX attempts
  // capture and strict mode must return an error without recovering.
  LiteRtStatus last_status = kLiteRtStatusOk;
  for (int step_num = 1; step_num <= 5; ++step_num) {
    const int set = (step_num - 1) % 2;
    WriteInputs(slots_[0], 0, set);
    WriteInputs(slots_[1], 1, set);
    last_status = Step(handle, {0, 1});
    if (last_status != kLiteRtStatusOk) break;
    ExpectSlot(0, set, reference[0][set],
               "strict step " + std::to_string(step_num));
    ExpectSlot(1, set, reference[1][set],
               "strict step " + std::to_string(step_num));
  }
  EXPECT_NE(last_status, kLiteRtStatusOk);
  EXPECT_GE(g_trap_capture_failures.load(std::memory_order_relaxed), 1);

  // Device and streams are clean after the failed Step: another engine runs.
  LiteRtDispatchInvocationContext plain = nullptr;
  ASSERT_EQ(CreateContext(suite_->plain, "plain", &plain), kLiteRtStatusOk);
  const Outputs after = Reference(plain, 2, 1);
  ExpectValues(after.y, ExpectedY(InputX(2, 1), InputZ(2, 1)),
               "y after strict capture failure");

  forbidden_log_.push_back("the engine runs without it");
  forbidden_log_.push_back("(ran without CUDA graphs after a failed capture)");
}

// Steps from two threads (each sequence's own, as a runtime's engines call),
// beside another engine's invocations on a third (another sequence's
// prefill): every result is its inputs'.
TEST_F(DecodeSlotsCApiTest, StepsFromSeveralThreadsBesideAnotherEngine) {
  LiteRtDispatchNvidiaDecodeSlots handle = CreateHandle();
  ASSERT_NE(handle, nullptr);
  for (int slot = 0; slot < kSlots; ++slot) {
    Bind(handle, decode_, slot, slots_[slot]);
    ASSERT_FALSE(HasFatalFailure());
  }
  ASSERT_EQ(LiteRtDispatchNvidiaDecodeSlotsPrepare(handle, kSlots),
            kLiteRtStatusOk);
  LiteRtDispatchInvocationContext plain = nullptr;
  ASSERT_EQ(CreateContext(suite_->plain, "plain", &plain), kLiteRtStatusOk);
  Attach(plain, extra_);
  ASSERT_FALSE(HasFatalFailure());

  constexpr int kRounds = 200;
  std::atomic<int> failures{0};
  // Slots `first` and `first + 1`: together, and now and then one by one.
  const auto stepper = [&](int first) {
    for (int round = 0; round < kRounds && failures.load() == 0; ++round) {
      const int set = round % 2;
      WriteInputs(slots_[first], first, set);
      WriteInputs(slots_[first + 1], first + 1, set);
      if (round % 3 == 2) {
        if (Step(handle, {first}) != kLiteRtStatusOk ||
            Step(handle, {first + 1}) != kLiteRtStatusOk) {
          ++failures;
        }
      } else if (Step(handle, {first, first + 1}) != kLiteRtStatusOk) {
        ++failures;
      }
      for (int slot : {first, first + 1}) {
        if (Read(slots_[slot].y) !=
                ExpectedY(InputX(slot, set), InputZ(slot, set)) ||
            Read(slots_[slot].w) !=
                ExpectedW(InputX(slot, set), InputZ(slot, set))) {
          ++failures;
        }
      }
    }
  };
  const auto other_engine = [&] {
    for (int round = 0; round < kRounds && failures.load() == 0; ++round) {
      const int set = round % 2;
      WriteInputs(extra_, 5, set);
      if (interface_->invoke(plain) != kLiteRtStatusOk ||
          Read(extra_.y) != ExpectedY(InputX(5, set), InputZ(5, set)) ||
          Read(extra_.w) != ExpectedW(InputX(5, set), InputZ(5, set))) {
        ++failures;
      }
    }
  };
  std::thread first(stepper, 0);
  std::thread second(stepper, 2);
  std::thread third(other_engine);
  first.join();
  second.join();
  third.join();
  EXPECT_EQ(failures.load(), 0);

  // All four together afterwards, from this thread.
  for (int slot = 0; slot < kSlots; ++slot) WriteInputs(slots_[slot], slot, 1);
  ASSERT_EQ(Step(handle, {0, 1, 2, 3}), kLiteRtStatusOk);
  for (int slot = 0; slot < kSlots; ++slot) {
    ExpectValues(Read(slots_[slot].y),
                 ExpectedY(InputX(slot, 1), InputZ(slot, 1)),
                 "y of slot " + std::to_string(slot));
  }
}

}  // namespace
}  // namespace litert::nvidia
