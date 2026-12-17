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

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/litert_apple_coreai_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/options/litert_apple_coreai_options.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"
#include "litert/vendors/apple_coreai/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/apple_coreai/dispatch/testing/fake_coreai_runtime.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

namespace {

using ::litert::apple_coreai::AppleCoreAiOptions;
using ::litert::apple_coreai::kLcaiAlignment;
using ::litert::apple_coreai::kLcaiContainerVersion;
using ::litert::apple_coreai::fake_runtime::ResetRuntimeState;
using ::litert::apple_coreai::fake_runtime::RuntimeState;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::litert::IsOk;

// =============================================================================
// LCAI Container & Test Helpers
// =============================================================================

constexpr int32_t kTensorDimensions[] = {2, 2};
constexpr LiteRtRankedTensorType kTensorType = {
    /*.element_type=*/kLiteRtElementTypeFloat32,
    ::litert::BuildLayout(kTensorDimensions),
};

struct PortSpec {
  std::string name;
  std::vector<int64_t> shape = {2, 2};
  litert::apple_coreai::schema::LcaiElementType element_type =
      litert::apple_coreai::schema::LcaiElementType_FLOAT32;
};

struct FunctionSpec {
  std::string name;
  std::vector<PortSpec> inputs;
  std::vector<PortSpec> outputs;
};

uint64_t AlignUp(uint64_t value) {
  return (value + kLcaiAlignment - 1) / kLcaiAlignment * kLcaiAlignment;
}

std::vector<flatbuffers::Offset<litert::apple_coreai::schema::LcaiPort>>
BuildPorts(flatbuffers::FlatBufferBuilder& builder,
           const std::vector<PortSpec>& ports) {
  std::vector<flatbuffers::Offset<litert::apple_coreai::schema::LcaiPort>>
      offsets;
  offsets.reserve(ports.size());
  for (const PortSpec& port : ports) {
    offsets.push_back(litert::apple_coreai::schema::CreateLcaiPort(
        builder, builder.CreateString(port.name),
        builder.CreateVector(port.shape), port.element_type));
  }
  return offsets;
}

std::vector<uint8_t> BuildManifest(
    uint64_t data_offset,
    const std::optional<std::vector<FunctionSpec>>& functions) {
  namespace schema = ::litert::apple_coreai::schema;
  flatbuffers::FlatBufferBuilder builder;
  builder.ForceDefaults(true);
  std::vector<flatbuffers::Offset<schema::LcaiFileEntry>> file_offsets = {
      schema::CreateLcaiFileEntry(builder, builder.CreateString("main.mlirb"),
                                  /*offset=*/0, /*size=*/4),
  };
  flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<schema::LcaiFunction>>>
      function_vector = 0;
  if (functions.has_value()) {
    std::vector<flatbuffers::Offset<schema::LcaiFunction>> function_offsets;
    function_offsets.reserve(functions->size());
    for (const FunctionSpec& fn : *functions) {
      function_offsets.push_back(schema::CreateLcaiFunction(
          builder, builder.CreateString(fn.name),
          builder.CreateVector(BuildPorts(builder, fn.inputs)),
          builder.CreateVector(BuildPorts(builder, fn.outputs))));
    }
    function_vector = builder.CreateVector(function_offsets);
  }
  const auto root = schema::CreateLcaiManifest(
      builder, kLcaiContainerVersion, data_offset,
      builder.CreateVector(file_offsets), function_vector);
  schema::FinishSizePrefixedLcaiManifestBuffer(builder, root);
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

class AlignedPayload {
 public:
  explicit AlignedPayload(
      const std::optional<std::vector<FunctionSpec>>& functions) {
    const uint64_t data_offset = AlignUp(BuildManifest(0, functions).size());
    std::vector<uint8_t> bytes = BuildManifest(data_offset, functions);
    bytes.resize(data_offset + 8, 0);
    constexpr absl::string_view kMagic = "MLIR";
    absl::c_copy(kMagic, bytes.begin() + data_offset);
    size_ = bytes.size();
    void* mem = nullptr;
    if (posix_memalign(&mem, 16, size_) == 0 && mem != nullptr) {
      data_.reset(static_cast<uint8_t*>(mem));
      std::memcpy(data_.get(), bytes.data(), size_);
    }
  }

  LiteRtMemBuffer AsMemBuffer() const {
    return LiteRtMemBuffer{
        /*.fd=*/-1,
        /*.base_addr=*/data_.get(),
        /*.offset=*/0,
        /*.size=*/size_,
        /*.alloc_base_file_offset=*/0,
    };
  }

  const uint8_t* data() const { return data_.get(); }
  size_t size() const { return size_; }

 private:
  struct FreeDeleter {
    void operator()(uint8_t* ptr) const { std::free(ptr); }
  };
  std::unique_ptr<uint8_t, FreeDeleter> data_;
  size_t size_ = 0;
};

litert::Environment& DefaultEnvironment() {
  static auto* env = []() {
    auto created = litert::Environment::Create(litert::EnvironmentOptions({}));
    return new litert::Environment(std::move(*created));
  }();
  return *env;
}

// Returns new `LiteRtOptions` carrying `coreai_options`; the caller destroys
// them.
LiteRtOptions MakeLiteRtOptions(const AppleCoreAiOptions& coreai_options) {
  const char* identifier = nullptr;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_EXPECT_OK(coreai_options.GetOpaqueOptionsData(&identifier, &payload,
                                                       &payload_deleter));
  LiteRtOpaqueOptions opaque_options = nullptr;
  LITERT_EXPECT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_options));
  LiteRtOptions options = nullptr;
  LITERT_EXPECT_OK(LiteRtCreateOptions(&options));
  LITERT_EXPECT_OK(LiteRtAddOpaqueOptions(options, opaque_options));
  return options;
}

// Creates a device context configured with `coreai_options`.
LiteRtDispatchDeviceContext CreateDeviceContext(
    const AppleCoreAiOptions& coreai_options) {
  LiteRtOptions options = MakeLiteRtOptions(coreai_options);
  LiteRtDispatchDeviceContext device_context = nullptr;
  EXPECT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), options,
                                              &device_context),
            kLiteRtStatusOk);
  LiteRtDestroyOptions(options);
  return device_context;
}

LiteRtDispatchInvocationContext CreateInvocationContext(
    LiteRtDispatchDeviceContext device_context, const AlignedPayload& payload,
    const char* function_name, int num_inputs, int num_outputs) {
  const LiteRtMemBuffer mem_buffer = payload.AsMemBuffer();
  LiteRtDispatchInvocationContext invocation_context = nullptr;
  EXPECT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer,
                function_name, num_inputs, num_outputs, &invocation_context),
            kLiteRtStatusOk);
  return invocation_context;
}

// Waits until the fake runtime runs at least `count` model loads at once.
bool AwaitLoadsInProgress(int count) {
  auto& s = RuntimeState();
  struct Arg {
    litert::apple_coreai::fake_runtime::FakeRuntimeState* state;
    int count;
  } arg = {&s, count};
  const bool reached = s.mu.LockWhenWithTimeout(
      absl::Condition(
          +[](Arg* a) { return a->state->loads_in_progress >= a->count; },
          &arg),
      absl::Seconds(5));
  s.mu.unlock();
  return reached;
}

int LoadsInProgress() {
  auto& s = RuntimeState();
  absl::MutexLock lock(s.mu);
  return s.loads_in_progress;
}

void SetLoadGate(absl::Notification* gate) {
  auto& s = RuntimeState();
  absl::MutexLock lock(s.mu);
  s.load_gate = gate;
}

// =============================================================================
// Tests
// =============================================================================

TEST(AppleCoreAiDispatchTest, GetApiAndMetadata) {
  constexpr LiteRtApiVersion kRuntimeVersion = {
      LITERT_DISPATCH_ABI_VERSION_MAJOR, LITERT_DISPATCH_ABI_VERSION_MINOR,
      LITERT_DISPATCH_ABI_VERSION_PATCH};
  EXPECT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic, kRuntimeVersion,
                                         /*out_interface=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtInterface raw_basic = nullptr;
  EXPECT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                         /*litert_runtime_version=*/{0, 0, 0},
                                         &raw_basic),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceAsync, kRuntimeVersion,
                                         &raw_basic),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceGraph, kRuntimeVersion,
                                         &raw_basic),
            kLiteRtStatusErrorUnsupported);

  ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic, kRuntimeVersion,
                                         &raw_basic),
            kLiteRtStatusOk);
  ASSERT_NE(raw_basic, nullptr);
  const auto* basic =
      static_cast<const LiteRtDispatchInterface_V1*>(raw_basic);
  EXPECT_EQ(basic->abi_header.struct_size, sizeof(LiteRtDispatchInterface_V1));
  EXPECT_EQ(basic->abi_header.major_version, 1);

  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(
                kLiteRtInterfaceCustomTensorBufferHandlers, kRuntimeVersion,
                &raw_handlers),
            kLiteRtStatusOk);
  ASSERT_NE(raw_handlers, nullptr);
  const auto* handlers_def =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  EXPECT_EQ(handlers_def->abi_header.struct_size,
            sizeof(LiteRtCustomTensorBufferHandlersDef_V1));
  EXPECT_EQ(handlers_def->abi_header.major_version, 1);
  EXPECT_EQ(handlers_def->num_supported_buffer_types, 1u);
  EXPECT_EQ(handlers_def->supported_buffer_types[0],
            kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer);

  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);

  const char* vendor_id = nullptr;
  ASSERT_EQ(LiteRtDispatchGetVendorId(&vendor_id), kLiteRtStatusOk);
  EXPECT_STREQ(vendor_id, "Apple");

  const char* build_id = nullptr;
  ASSERT_EQ(LiteRtDispatchGetBuildId(&build_id), kLiteRtStatusOk);
  EXPECT_THAT(build_id, HasSubstr("Apple CoreAI"));

  LiteRtApiVersion api_version = {};
  ASSERT_EQ(LiteRtDispatchGetApiVersion(&api_version), kLiteRtStatusOk);
  EXPECT_EQ(api_version.major, 1);

  int capabilities = 0;
  ASSERT_EQ(LiteRtDispatchGetCapabilities(&capabilities), kLiteRtStatusOk);
  EXPECT_EQ(capabilities, kLiteRtDispatchCapabilitiesBasic);
}

TEST(AppleCoreAiDispatchTest, OwnedTensorBufferHandlersLifecycleAndValidation) {
  constexpr LiteRtApiVersion kRuntimeVersion = {
      LITERT_DISPATCH_ABI_VERSION_MAJOR, LITERT_DISPATCH_ABI_VERSION_MINOR,
      LITERT_DISPATCH_ABI_VERSION_PATCH};
  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(
                kLiteRtInterfaceCustomTensorBufferHandlers, kRuntimeVersion,
                &raw_handlers),
            kLiteRtStatusOk);
  ASSERT_NE(raw_handlers, nullptr);
  const auto& handlers =
      *static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  constexpr auto kOwnedType = kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer;

  HwMemoryInfoPtr info = nullptr;
  ASSERT_EQ(handlers.create_func(nullptr, nullptr, &kTensorType, kOwnedType, 64,
                                 64, &info),
            kLiteRtStatusOk);
  ASSERT_NE(info, nullptr);
  EXPECT_EQ(CoreAiOwnedBufferStorageKind(info->memory_handle), 1);

  void* pointer = nullptr;
  ASSERT_EQ(
      handlers.lock_func(info, kLiteRtTensorBufferLockModeReadWrite, &pointer),
      kLiteRtStatusOk);
  ASSERT_NE(pointer, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(pointer) % 64, 0u);
  std::memset(pointer, 0x5a, 64);

  // Nested lock returns the same pointer; clear while locked is rejected.
  void* second = nullptr;
  ASSERT_EQ(handlers.lock_func(info, kLiteRtTensorBufferLockModeRead, &second),
            kLiteRtStatusOk);
  EXPECT_EQ(pointer, second);
  EXPECT_NE(handlers.clear_func(info), kLiteRtStatusOk);

  ASSERT_EQ(handlers.unlock_func(info), kLiteRtStatusOk);
  ASSERT_EQ(handlers.unlock_func(info), kLiteRtStatusOk);
  EXPECT_NE(handlers.unlock_func(info), kLiteRtStatusOk);

  ASSERT_EQ(handlers.clear_func(info), kLiteRtStatusOk);
  ASSERT_EQ(handlers.lock_func(info, kLiteRtTensorBufferLockModeRead, &pointer),
            kLiteRtStatusOk);
  for (int i = 0; i < 64; ++i) {
    EXPECT_EQ(static_cast<const unsigned char*>(pointer)[i], 0u);
  }
  ASSERT_EQ(handlers.unlock_func(info), kLiteRtStatusOk);

  // View with a 16-byte offset independently retains storage after parent
  // destruction.
  const char* error = nullptr;
  const int shape[] = {2, 2};
  CoreAiBufferHandle slice = CoreAiOwnedBufferView(
      info->memory_handle, shape, 2, "float32", 16, 16, &error);
  ASSERT_NE(slice, nullptr) << (error != nullptr ? error : "");
  ASSERT_EQ(handlers.destroy_func(info), kLiteRtStatusOk);

  ASSERT_EQ(CoreAiOwnedBufferLock(slice, kLiteRtTensorBufferLockModeWrite,
                                  &second, &error),
            0);
  EXPECT_EQ(second, static_cast<char*>(pointer) + 16);
  ASSERT_EQ(CoreAiOwnedBufferUnlock(slice, &error), 0);

  // Misaligned and out-of-bounds views are rejected.
  EXPECT_EQ(CoreAiOwnedBufferView(slice, shape, 2, "float32", 1, 16, &error),
            nullptr);
  std::free(const_cast<char*>(error));
  error = nullptr;
  EXPECT_EQ(CoreAiOwnedBufferView(slice, shape, 2, "float32", 48, 16, &error),
            nullptr);
  std::free(const_cast<char*>(error));
  CoreAiBufferDestroy(slice);

  // Non-dense strides and insufficient capacity are rejected.
  LiteRtRankedTensorType strided = kTensorType;
  strided.layout.has_strides = true;
  strided.layout.strides[0] = 3;
  strided.layout.strides[1] = 1;
  EXPECT_NE(handlers.create_func(nullptr, nullptr, &strided, kOwnedType, 24, 24,
                                 &info),
            kLiteRtStatusOk);
  EXPECT_NE(handlers.create_func(nullptr, nullptr, &kTensorType, kOwnedType, 15,
                                 15, &info),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, OwnedTensorBufferImportCreatesRetainingView) {
  constexpr LiteRtApiVersion kRuntimeVersion = {
      LITERT_DISPATCH_ABI_VERSION_MAJOR, LITERT_DISPATCH_ABI_VERSION_MINOR,
      LITERT_DISPATCH_ABI_VERSION_PATCH};
  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(
                kLiteRtInterfaceCustomTensorBufferHandlers, kRuntimeVersion,
                &raw_handlers),
            kLiteRtStatusOk);
  const auto& handlers =
      *static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  ASSERT_NE(handlers.import_func, nullptr);
  constexpr auto kOwnedType = kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer;

  HwMemoryInfoPtr source = nullptr;
  ASSERT_EQ(handlers.create_func(nullptr, nullptr, &kTensorType, kOwnedType, 64,
                                 64, &source),
            kLiteRtStatusOk);
  void* source_ptr = nullptr;
  ASSERT_EQ(handlers.lock_func(source, kLiteRtTensorBufferLockModeWrite,
                               &source_ptr),
            kLiteRtStatusOk);
  const float values[] = {1.0f, 2.0f};
  std::memcpy(source_ptr, values, sizeof(values));
  ASSERT_EQ(handlers.unlock_func(source), kLiteRtStatusOk);

  // A smaller tensor type viewing the start of the source, as a smaller
  // context bucket's KV cache does.
  constexpr int32_t kViewDimensions[] = {1, 2};
  constexpr LiteRtRankedTensorType kViewType = {
      /*.element_type=*/kLiteRtElementTypeFloat32,
      ::litert::BuildLayout(kViewDimensions),
  };
  HwMemoryInfoPtr view = nullptr;
  ASSERT_EQ(handlers.import_func(nullptr, nullptr, &kViewType, kOwnedType,
                                 source->memory_handle, 8, 8, &view),
            kLiteRtStatusOk);
  ASSERT_NE(view, nullptr);
  EXPECT_NE(view->memory_handle, source->memory_handle);

  // The view retains the storage after the source is destroyed.
  ASSERT_EQ(handlers.destroy_func(source), kLiteRtStatusOk);
  void* view_ptr = nullptr;
  ASSERT_EQ(
      handlers.lock_func(view, kLiteRtTensorBufferLockModeRead, &view_ptr),
      kLiteRtStatusOk);
  EXPECT_EQ(view_ptr, source_ptr);
  EXPECT_EQ(std::memcmp(view_ptr, values, sizeof(values)), 0);
  ASSERT_EQ(handlers.unlock_func(view), kLiteRtStatusOk);

  // Wrong buffer types, null sources, byte counts smaller than the tensor and
  // views beyond the source's capacity (here the 8-byte view's) are rejected.
  HwMemoryInfoPtr rejected = nullptr;
  EXPECT_NE(handlers.import_func(nullptr, nullptr, &kViewType,
                                 kLiteRtTensorBufferTypeHostMemory,
                                 view->memory_handle, 8, 8, &rejected),
            kLiteRtStatusOk);
  EXPECT_NE(handlers.import_func(nullptr, nullptr, &kViewType, kOwnedType,
                                 nullptr, 8, 8, &rejected),
            kLiteRtStatusOk);
  EXPECT_NE(handlers.import_func(nullptr, nullptr, &kTensorType, kOwnedType,
                                 view->memory_handle, 8, 8, &rejected),
            kLiteRtStatusOk);
  EXPECT_NE(handlers.import_func(nullptr, nullptr, &kTensorType, kOwnedType,
                                 view->memory_handle, 16, 16, &rejected),
            kLiteRtStatusOk);
  EXPECT_EQ(rejected, nullptr);
  ASSERT_EQ(handlers.destroy_func(view), kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest,
     OptionsPlumbingAndDeviceContextModelCachingAcrossSubgraphs) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);

  const std::filesystem::path cache_dir =
      std::filesystem::path(::testing::TempDir()) / "custom_coreai_cache";
  std::filesystem::create_directories(cache_dir);

  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions coreai_opts,
                              AppleCoreAiOptions::Create());
  ASSERT_THAT(coreai_opts.SetComputeUnit(AppleCoreAiOptions::ComputeUnit::kGpu),
              IsOk());
  ASSERT_THAT(coreai_opts.SetModelCacheDirectory(cache_dir.string()), IsOk());
  const char* identifier = nullptr;
  void* raw_payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  ASSERT_THAT(coreai_opts.GetOpaqueOptionsData(&identifier, &raw_payload,
                                               &payload_deleter),
              IsOk());
  LiteRtOpaqueOptions opaque_opts = nullptr;
  ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, raw_payload, payload_deleter,
                                      &opaque_opts),
            kLiteRtStatusOk);
  LiteRtOptions c_options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&c_options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtAddOpaqueOptions(c_options, opaque_opts), kLiteRtStatusOk);

  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), c_options,
                                              &device_context),
            kLiteRtStatusOk);
  LiteRtDestroyOptions(c_options);
  ASSERT_NE(device_context, nullptr);

  // Build one multi-function LCAI container declaring both "main" and
  // "sub_ports".
  const AlignedPayload payload(std::vector<FunctionSpec>{
      FunctionSpec{"main", {{"x"}}, {{"y"}}},
      FunctionSpec{"sub_ports", {{"a_lhs"}, {"z_rhs"}}, {{"diff"}}},
  });
  const LiteRtMemBuffer mem_buffer = payload.AsMemBuffer();

  LiteRtDispatchInvocationContext main_ctx = nullptr;
  ASSERT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "main",
                /*num_inputs=*/1, /*num_outputs=*/1, &main_ctx),
            kLiteRtStatusOk);

  LiteRtDispatchInvocationContext sub_ctx = nullptr;
  ASSERT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "sub_ports",
                /*num_inputs=*/2, /*num_outputs=*/1, &sub_ctx),
            kLiteRtStatusOk);

  std::string extracted_path;
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    // Both InvocationContexts share one ExtractedAiModel and one
    // CoreAiModelLoad call!
    EXPECT_EQ(s.model_load_count, 1);
    EXPECT_EQ(s.last_compute_unit,
              static_cast<int>(kLiteRtAppleCoreAiComputeUnitGpu));
    EXPECT_EQ(s.last_keep_model_cache, 0);
    EXPECT_THAT(s.last_loaded_path, HasSubstr(cache_dir.string()));
    extracted_path = s.last_loaded_path;
  }
  EXPECT_TRUE(std::filesystem::exists(extracted_path));

  // Destroying one InvocationContext keeps the cached model alive; destroying
  // both and the DeviceContext releases the model and removes the extracted
  // directory.
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(main_ctx), kLiteRtStatusOk);
  EXPECT_TRUE(std::filesystem::exists(extracted_path));
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
  // `sub_ctx` still holds a shared_ptr to `LoadedModel` until destroyed!
  EXPECT_TRUE(std::filesystem::exists(extracted_path));
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(sub_ctx), kLiteRtStatusOk);
  EXPECT_FALSE(std::filesystem::exists(extracted_path));
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_EQ(s.model_destroy_count, 1);
  }
}

TEST(AppleCoreAiDispatchTest,
     KeepModelCacheRetainsExtractedDirectoryAndSubsequentRunEvictsIt) {
#if !defined(__APPLE__)
  GTEST_SKIP() << "the kept extraction cache is Apple-only";
#endif
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);

  const std::filesystem::path cache_dir =
      std::filesystem::path(::testing::TempDir()) / "keep_coreai_cache";
  std::filesystem::remove_all(cache_dir);
  std::filesystem::create_directories(cache_dir);

  const AlignedPayload payload(std::vector<FunctionSpec>{
      FunctionSpec{"main", {{"x"}}, {{"y"}}},
  });

  std::string retained_path;
  // Cold run with `keep_model_cache = true`: retains the extracted directory.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions cold_opts,
                                AppleCoreAiOptions::Create());
    ASSERT_THAT(cold_opts.SetComputeUnit(
                    AppleCoreAiOptions::ComputeUnit::kNeuralEngine),
                IsOk());
    ASSERT_THAT(cold_opts.SetModelCacheDirectory(cache_dir.string()), IsOk());
    ASSERT_THAT(cold_opts.SetKeepModelCache(true), IsOk());

    LiteRtDispatchDeviceContext cold_dev = CreateDeviceContext(cold_opts);
    ASSERT_NE(cold_dev, nullptr);
    LiteRtDispatchInvocationContext cold_ctx =
        CreateInvocationContext(cold_dev, payload, "main",
                                /*num_inputs=*/1, /*num_outputs=*/1);
    ASSERT_NE(cold_ctx, nullptr);
    {
      auto& s = RuntimeState();
      absl::MutexLock lock(s.mu);
      EXPECT_EQ(s.model_load_count, 1);
      EXPECT_EQ(s.last_keep_model_cache, 1);
      retained_path = s.last_loaded_path;
    }
    EXPECT_TRUE(std::filesystem::exists(retained_path));
    ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(cold_ctx),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(cold_dev), kLiteRtStatusOk);
  }
  EXPECT_TRUE(std::filesystem::exists(retained_path));

  // Warm run with `keep_model_cache = false`: adopts the exact same
  // `retained_path` and removes it on destruction.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions warm_opts,
                                AppleCoreAiOptions::Create());
    ASSERT_THAT(warm_opts.SetComputeUnit(
                    AppleCoreAiOptions::ComputeUnit::kNeuralEngine),
                IsOk());
    ASSERT_THAT(warm_opts.SetModelCacheDirectory(cache_dir.string()), IsOk());
    ASSERT_THAT(warm_opts.SetKeepModelCache(false), IsOk());

    LiteRtDispatchDeviceContext warm_dev = CreateDeviceContext(warm_opts);
    ASSERT_NE(warm_dev, nullptr);
    LiteRtDispatchInvocationContext warm_ctx =
        CreateInvocationContext(warm_dev, payload, "main",
                                /*num_inputs=*/1, /*num_outputs=*/1);
    ASSERT_NE(warm_ctx, nullptr);
    {
      auto& s = RuntimeState();
      absl::MutexLock lock(s.mu);
      EXPECT_EQ(s.model_load_count, 2);
      EXPECT_EQ(s.last_keep_model_cache, 0);
      EXPECT_EQ(s.last_loaded_path, retained_path);
    }
    ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(warm_ctx),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(warm_dev), kLiteRtStatusOk);
  }
  EXPECT_FALSE(std::filesystem::exists(retained_path));
}

TEST(AppleCoreAiDispatchTest,
     ManifestPortOrderEnforcedAndPortMismatchesRejected) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);

  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);

  const AlignedPayload payload(std::vector<FunctionSpec>{
      FunctionSpec{"sub_ports", {{"a_lhs"}, {"z_rhs"}}, {{"diff"}}},
  });
  const LiteRtMemBuffer mem_buffer = payload.AsMemBuffer();

  // Unknown function name is rejected.
  LiteRtDispatchInvocationContext bad_ctx = nullptr;
  EXPECT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "missing_fn",
                /*num_inputs=*/2, /*num_outputs=*/1, &bad_ctx),
            kLiteRtStatusErrorInvalidArgument);

  // Input count mismatch against manifest is rejected.
  EXPECT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "sub_ports",
                /*num_inputs=*/1, /*num_outputs=*/1, &bad_ctx),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtDispatchInvocationContext sub_ctx = nullptr;
  ASSERT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "sub_ports",
                /*num_inputs=*/2, /*num_outputs=*/1, &sub_ctx),
            kLiteRtStatusOk);

  // Port element type and shape mismatches are rejected by
  // GetInputRequirements / GetOutputRequirements.
  LiteRtTensorBufferRequirements reqs = nullptr;
  LiteRtRankedTensorType wrong_dtype = kTensorType;
  wrong_dtype.element_type = kLiteRtElementTypeInt32;
  EXPECT_EQ(LiteRtDispatchGetInputRequirements(sub_ctx, 0, &wrong_dtype, &reqs),
            kLiteRtStatusErrorInvalidArgument);

  const int32_t wrong_dims[] = {2, 3};
  LiteRtRankedTensorType wrong_shape = {
      kLiteRtElementTypeFloat32,
      ::litert::BuildLayout(wrong_dims),
  };
  EXPECT_EQ(
      LiteRtDispatchGetOutputRequirements(sub_ctx, 0, &wrong_shape, &reqs),
      kLiteRtStatusErrorInvalidArgument);

  // Valid tensor type succeeds. Without options the runtime-owned buffer type
  // is advertised ahead of host memory.
  ASSERT_EQ(LiteRtDispatchGetInputRequirements(sub_ctx, 0, &kTensorType, &reqs),
            kLiteRtStatusOk);
  int num_types = 0;
  ASSERT_EQ(LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(
                reqs, &num_types),
            kLiteRtStatusOk);
  EXPECT_EQ(num_types, 2);
  LiteRtDestroyTensorBufferRequirements(reqs);

  // Register buffers, verify handles are non-zero and strictly monotonic even
  // after UnregisterTensorBuffer.
  alignas(64) float lhs_data[] = {10.0f, 20.0f, 30.0f, 40.0f};
  alignas(64) float rhs_data[] = {1.0f, 2.0f, 3.0f, 4.0f};
  alignas(64) float out_data[] = {0.0f, 0.0f, 0.0f, 0.0f};

  LiteRtTensorBuffer lhs_tb = nullptr;
  LiteRtTensorBuffer rhs_tb = nullptr;
  LiteRtTensorBuffer out_tb = nullptr;
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &kTensorType, lhs_data, sizeof(lhs_data), nullptr, &lhs_tb),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &kTensorType, rhs_data, sizeof(rhs_data), nullptr, &rhs_tb),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &kTensorType, out_data, sizeof(out_data), nullptr, &out_tb),
            kLiteRtStatusOk);

  LiteRtTensorBufferHandle h1 = 0;
  ASSERT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context, lhs_tb, &h1),
            kLiteRtStatusOk);
  EXPECT_GT(h1, 0);
  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, h1),
            kLiteRtStatusOk);

  LiteRtTensorBufferHandle lhs_handle = 0;
  LiteRtTensorBufferHandle rhs_handle = 0;
  LiteRtTensorBufferHandle out_handle = 0;
  ASSERT_EQ(
      LiteRtDispatchRegisterTensorBuffer(device_context, lhs_tb, &lhs_handle),
      kLiteRtStatusOk);
  EXPECT_GT(lhs_handle, h1);  // Never reuses unregistered handle `h1`.
  ASSERT_EQ(
      LiteRtDispatchRegisterTensorBuffer(device_context, rhs_tb, &rhs_handle),
      kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtDispatchRegisterTensorBuffer(device_context, out_tb, &out_handle),
      kLiteRtStatusOk);

  ASSERT_EQ(LiteRtDispatchAttachInput(sub_ctx, 0, lhs_handle), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchAttachInput(sub_ctx, 1, rhs_handle), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchAttachOutput(sub_ctx, 0, out_handle),
            kLiteRtStatusOk);

  ASSERT_EQ(LiteRtDispatchInvoke(sub_ctx), kLiteRtStatusOk);
  // Because input 0 was bound to "a_lhs" and input 1 to "z_rhs" (manifest
  // order, despite descriptor listing {"z_rhs", "a_lhs"}), out = lhs - rhs.
  EXPECT_THAT(out_data, ElementsAreArray({9.0f, 18.0f, 27.0f, 36.0f}));
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_THAT(s.last_input_names, ElementsAreArray({"a_lhs", "z_rhs"}));
    EXPECT_THAT(s.last_output_names, ElementsAreArray({"diff"}));
    EXPECT_EQ(s.last_use_borrowed_io, 1);
  }

  // Detaching an input causes Invoke to fail until re-attached.
  ASSERT_EQ(LiteRtDispatchDetachInput(sub_ctx, 0, lhs_handle), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchInvoke(sub_ctx), kLiteRtStatusErrorInvalidArgument);
  ASSERT_EQ(LiteRtDispatchAttachInput(sub_ctx, 0, lhs_handle), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchInvoke(sub_ctx), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, lhs_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, rhs_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, out_handle),
            kLiteRtStatusOk);
  LiteRtDestroyTensorBuffer(lhs_tb);
  LiteRtDestroyTensorBuffer(rhs_tb);
  LiteRtDestroyTensorBuffer(out_tb);
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(sub_ctx), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, InvokeWithOwnedTensorBuffersAndLegacyContainer) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions coreai_opts,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(coreai_opts.SetUseRuntimeOwnedBuffers(true));
  LITERT_ASSERT_OK(coreai_opts.SetUseBorrowedIo(false));
  LiteRtDispatchDeviceContext device_context = CreateDeviceContext(coreai_opts);
  ASSERT_NE(device_context, nullptr);

  // Container without `functions` exercises the legacy manifest-less fallback.
  const AlignedPayload payload(std::nullopt);
  const LiteRtMemBuffer mem_buffer = payload.AsMemBuffer();

  LiteRtDispatchInvocationContext ctx = nullptr;
  ASSERT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, nullptr,
                /*num_inputs=*/1, /*num_outputs=*/1, &ctx),
            kLiteRtStatusOk);

  LiteRtTensorBufferRequirements reqs = nullptr;
  ASSERT_EQ(LiteRtDispatchGetInputRequirements(ctx, 0, &kTensorType, &reqs),
            kLiteRtStatusOk);
  int num_types = 0;
  ASSERT_EQ(LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(
                reqs, &num_types),
            kLiteRtStatusOk);
  EXPECT_EQ(num_types, 2);
  LiteRtTensorBufferType first_type = kLiteRtTensorBufferTypeUnknown;
  ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                reqs, 0, &first_type),
            kLiteRtStatusOk);
  EXPECT_EQ(first_type, kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer);
  LiteRtDestroyTensorBufferRequirements(reqs);

  LiteRtTensorBuffer in_tb = nullptr;
  LiteRtTensorBuffer out_tb = nullptr;
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(
                env.Get(), kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer,
                &kTensorType, 4 * sizeof(float), &in_tb),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(
                env.Get(), kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer,
                &kTensorType, 4 * sizeof(float), &out_tb),
            kLiteRtStatusOk);

  void* in_ptr = nullptr;
  ASSERT_EQ(
      LiteRtLockTensorBuffer(in_tb, &in_ptr, kLiteRtTensorBufferLockModeWrite),
      kLiteRtStatusOk);
  const float input_vals[] = {1.5f, 2.5f, 3.5f, 4.5f};
  std::memcpy(in_ptr, input_vals, sizeof(input_vals));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(in_tb), kLiteRtStatusOk);

  LiteRtTensorBufferHandle in_h = 0;
  LiteRtTensorBufferHandle out_h = 0;
  ASSERT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context, in_tb, &in_h),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context, out_tb, &out_h),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchAttachInput(ctx, 0, in_h), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchAttachOutput(ctx, 0, out_h), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchInvoke(ctx), kLiteRtStatusOk);

  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_EQ(s.last_use_borrowed_io, 0);
  }

  void* out_ptr = nullptr;
  ASSERT_EQ(
      LiteRtLockTensorBuffer(out_tb, &out_ptr, kLiteRtTensorBufferLockModeRead),
      kLiteRtStatusOk);
  float actual_out[4] = {};
  std::memcpy(actual_out, out_ptr, sizeof(actual_out));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(out_tb), kLiteRtStatusOk);
  EXPECT_THAT(actual_out, ElementsAreArray({3.0f, 5.0f, 7.0f, 9.0f}));

  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, in_h),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, out_h),
            kLiteRtStatusOk);
  LiteRtDestroyTensorBuffer(in_tb);
  LiteRtDestroyTensorBuffer(out_tb);
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(ctx), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest,
     EndToEndCompiledModelWithDispatchOpAndLcaiContainer) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();

  const std::string tfl_path =
      ::litert::testing::GetTestFilePath("simple_model_npu.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto model_ptr,
                              ::litert::internal::LoadModelFromFile(tfl_path));

  const AlignedPayload payload(std::vector<FunctionSpec>{
      FunctionSpec{
          "sub_ports",
          {PortSpec{"a_lhs", {2}}, PortSpec{"z_rhs", {2}}},
          {PortSpec{"diff", {2}}},
      },
  });

  for (const auto& subgraph : model_ptr->Subgraphs()) {
    for (auto* op : subgraph->Ops()) {
      if (op->OpCode() == kLiteRtOpCodeTflCustom) {
        ::litert::OwningBufferRef<uint8_t> byte_code(payload.data(),
                                                     payload.size());
        const auto buf_id =
            model_ptr->Buffers()->RegisterOwnedBuffer(std::move(byte_code));
        model_ptr->AttachAssetToOp(op, buf_id, "sub_ports");
      }
    }
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto serialized_model,
                              ::litert::internal::SerializeModel(
                                  std::move(*model_ptr), kLcaiAlignment));

  LiteRtModel litert_model = nullptr;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env.Get(), serialized_model.Data(),
                                        serialized_model.Size(), &litert_model),
            kLiteRtStatusOk);

  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions coreai_opts,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(coreai_opts.SetUseRuntimeOwnedBuffers(true));
  LiteRtOptions compilation_options = MakeLiteRtOptions(coreai_opts);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(compilation_options,
                                                 kLiteRtHwAcceleratorNpu),
            kLiteRtStatusOk);

  LiteRtCompiledModel compiled_model = nullptr;
  ASSERT_EQ(LiteRtCreateCompiledModel(env.Get(), litert_model,
                                      compilation_options, &compiled_model),
            kLiteRtStatusOk);

  LiteRtSubgraph subgraph = nullptr;
  ASSERT_EQ(LiteRtGetModelSubgraph(litert_model, 0, &subgraph),
            kLiteRtStatusOk);

  std::vector<LiteRtTensorBuffer> input_buffers;
  const float inputs_data[2][2] = {{10.0f, 20.0f}, {3.0f, 5.0f}};
  for (int i = 0; i < 2; ++i) {
    LiteRtTensor tensor = nullptr;
    ASSERT_EQ(LiteRtGetSubgraphInput(subgraph, i, &tensor), kLiteRtStatusOk);
    LiteRtRankedTensorType tensor_type;
    ASSERT_EQ(LiteRtGetRankedTensorType(tensor, &tensor_type), kLiteRtStatusOk);
    LiteRtTensorBufferRequirements reqs = nullptr;
    ASSERT_EQ(LiteRtGetCompiledModelInputBufferRequirements(
                  compiled_model, /*signature_index=*/0, i, &reqs),
              kLiteRtStatusOk);
    LiteRtTensorBufferType buffer_type = kLiteRtTensorBufferTypeUnknown;
    ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                  reqs, 0, &buffer_type),
              kLiteRtStatusOk);
    EXPECT_EQ(buffer_type, kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer);
    size_t buffer_size = 0;
    ASSERT_EQ(LiteRtGetTensorBufferRequirementsBufferSize(reqs, &buffer_size),
              kLiteRtStatusOk);
    LiteRtTensorBuffer buffer = nullptr;
    ASSERT_EQ(LiteRtCreateManagedTensorBuffer(
                  env.Get(), buffer_type, &tensor_type, buffer_size, &buffer),
              kLiteRtStatusOk);
    void* host_mem = nullptr;
    ASSERT_EQ(LiteRtLockTensorBuffer(buffer, &host_mem,
                                     kLiteRtTensorBufferLockModeWrite),
              kLiteRtStatusOk);
    std::memcpy(host_mem, inputs_data[i], sizeof(inputs_data[i]));
    ASSERT_EQ(LiteRtUnlockTensorBuffer(buffer), kLiteRtStatusOk);
    input_buffers.push_back(buffer);
  }

  LiteRtTensor out_tensor = nullptr;
  ASSERT_EQ(LiteRtGetSubgraphOutput(subgraph, 0, &out_tensor), kLiteRtStatusOk);
  LiteRtRankedTensorType out_tensor_type;
  ASSERT_EQ(LiteRtGetRankedTensorType(out_tensor, &out_tensor_type),
            kLiteRtStatusOk);
  LiteRtTensorBufferRequirements out_reqs = nullptr;
  ASSERT_EQ(LiteRtGetCompiledModelOutputBufferRequirements(
                compiled_model, /*signature_index=*/0, 0, &out_reqs),
            kLiteRtStatusOk);
  LiteRtTensorBufferType out_buffer_type = kLiteRtTensorBufferTypeUnknown;
  ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                out_reqs, 0, &out_buffer_type),
            kLiteRtStatusOk);
  EXPECT_EQ(out_buffer_type, kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer);
  size_t out_buffer_size = 0;
  ASSERT_EQ(
      LiteRtGetTensorBufferRequirementsBufferSize(out_reqs, &out_buffer_size),
      kLiteRtStatusOk);
  LiteRtTensorBuffer output_buffer = nullptr;
  ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env.Get(), out_buffer_type,
                                            &out_tensor_type, out_buffer_size,
                                            &output_buffer),
            kLiteRtStatusOk);

  ASSERT_EQ(LiteRtRunCompiledModel(compiled_model, /*signature_index=*/0,
                                   input_buffers.size(), input_buffers.data(),
                                   /*num_output_buffers=*/1, &output_buffer),
            kLiteRtStatusOk);

  void* out_mem = nullptr;
  ASSERT_EQ(LiteRtLockTensorBuffer(output_buffer, &out_mem,
                                   kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  float actual_out[2] = {};
  std::memcpy(actual_out, out_mem, sizeof(actual_out));
  ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffer), kLiteRtStatusOk);
  // a_lhs - z_rhs = {10 - 3, 20 - 5} = {7, 15}
  EXPECT_THAT(actual_out, ElementsAreArray({7.0f, 15.0f}));

  for (auto* b : input_buffers) {
    LiteRtDestroyTensorBuffer(b);
  }
  LiteRtDestroyTensorBuffer(output_buffer);
  LiteRtDestroyOptions(compilation_options);
  LiteRtDestroyCompiledModel(compiled_model);
  LiteRtDestroyModel(litert_model);
}

TEST(AppleCoreAiDispatchTest, LegacyContainerWithSeveralPortsIsRejected) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);

  // "sub_ports" has two inputs of the same type and shape; without a port
  // contract they cannot be told apart.
  const AlignedPayload payload(std::nullopt);
  const LiteRtMemBuffer mem_buffer = payload.AsMemBuffer();
  LiteRtDispatchInvocationContext ctx = nullptr;
  EXPECT_EQ(LiteRtDispatchInvocationContextCreate(
                LrtGetRuntimeContext(), device_context,
                kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "sub_ports",
                /*num_inputs=*/2, /*num_outputs=*/1, &ctx),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ctx, nullptr);

  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, UnbindablePortElementTypeIsRejectedAtCreation) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);

  const AlignedPayload payload(std::vector<FunctionSpec>{FunctionSpec{
      "main",
      {PortSpec{"x",
                {2, 2},
                litert::apple_coreai::schema::LcaiElementType_INT4}},
      {{"y"}}}});
  const LiteRtMemBuffer mem_buffer = payload.AsMemBuffer();
  auto ctx = LiteRtDispatchInvocationContextT::Create(
      LrtGetRuntimeContext(), device_context,
      kLiteRtDispatchExecutableTypeMlModel, &mem_buffer, "main",
      /*num_inputs=*/1, /*num_outputs=*/1);
  ASSERT_FALSE(ctx.HasValue());
  EXPECT_EQ(ctx.Error().Status(), kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(ctx.Error().Message(), HasSubstr("input port 'x'"));
  EXPECT_THAT(ctx.Error().Message(), HasSubstr("INT4"));

  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

constexpr size_t kHostBufferOffset = 4 * sizeof(float);

LiteRtStatus GetHostBufferOffset(LiteRtTensorBuffer /*tensor_buffer*/,
                                 size_t* offset) {
  *offset = kHostBufferOffset;
  return kLiteRtStatusOk;
}

LiteRtStatus GetOutOfRangeOffset(LiteRtTensorBuffer /*tensor_buffer*/,
                                 size_t* offset) {
  *offset = 1024;
  return kLiteRtStatusOk;
}

TEST(AppleCoreAiDispatchTest, HostBufferOffsetIsApplied) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  // No public API creates host memory buffers with an offset, so report one
  // through the runtime context.
  LiteRtRuntimeContext runtime_context = *LrtGetRuntimeContext();
  runtime_context.get_tensor_buffer_offset = GetHostBufferOffset;
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(&runtime_context, nullptr,
                                              &device_context),
            kLiteRtStatusOk);
  const AlignedPayload payload(
      std::vector<FunctionSpec>{FunctionSpec{"main", {{"x"}}, {{"y"}}}});
  LiteRtDispatchInvocationContext ctx = CreateInvocationContext(
      device_context, payload, "main", /*num_inputs=*/1, /*num_outputs=*/1);
  ASSERT_NE(ctx, nullptr);

  alignas(64) float in_data[] = {100, 100, 100, 100, 1, 2, 3, 4};
  alignas(64) float out_data[8] = {};
  LiteRtTensorBuffer in_tb = nullptr;
  LiteRtTensorBuffer out_tb = nullptr;
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &kTensorType, in_data, sizeof(in_data), nullptr, &in_tb),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &kTensorType, out_data, sizeof(out_data), nullptr, &out_tb),
            kLiteRtStatusOk);
  LiteRtTensorBufferHandle in_h = 0;
  LiteRtTensorBufferHandle out_h = 0;
  ASSERT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context, in_tb, &in_h),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context, out_tb, &out_h),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchAttachInput(ctx, 0, in_h), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchAttachOutput(ctx, 0, out_h), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchInvoke(ctx), kLiteRtStatusOk);
  EXPECT_THAT(out_data, ElementsAreArray({0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 4.0f,
                                          6.0f, 8.0f}));

  // An offset beyond the end of the buffer is rejected.
  LiteRtRuntimeContext bad_runtime_context = *LrtGetRuntimeContext();
  bad_runtime_context.get_tensor_buffer_offset = GetOutOfRangeOffset;
  LiteRtDispatchDeviceContext bad_device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(&bad_runtime_context, nullptr,
                                              &bad_device_context),
            kLiteRtStatusOk);
  LiteRtTensorBufferHandle bad_h = 0;
  EXPECT_EQ(
      LiteRtDispatchRegisterTensorBuffer(bad_device_context, in_tb, &bad_h),
      kLiteRtStatusErrorInvalidArgument);

  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, in_h),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, out_h),
            kLiteRtStatusOk);
  LiteRtDestroyTensorBuffer(in_tb);
  LiteRtDestroyTensorBuffer(out_tb);
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(ctx), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(bad_device_context),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, CachedModelIsReleasedWithItsLastContext) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);
  const AlignedPayload payload(
      std::vector<FunctionSpec>{FunctionSpec{"main", {{"x"}}, {{"y"}}}});

  LiteRtDispatchInvocationContext ctx = CreateInvocationContext(
      device_context, payload, "main", /*num_inputs=*/1, /*num_outputs=*/1);
  ASSERT_NE(ctx, nullptr);
  std::string extracted_path;
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    extracted_path = s.last_loaded_path;
  }
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(ctx), kLiteRtStatusOk);
  // The device context does not keep the model alive.
  EXPECT_FALSE(std::filesystem::exists(extracted_path));

  ctx = CreateInvocationContext(device_context, payload, "main",
                                /*num_inputs=*/1, /*num_outputs=*/1);
  ASSERT_NE(ctx, nullptr);
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_EQ(s.model_load_count, 2);
    EXPECT_EQ(s.model_destroy_count, 1);
  }
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(ctx), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, ConcurrentAcquiresOfOneModelShareOneLoad) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);
  const AlignedPayload payload(
      std::vector<FunctionSpec>{FunctionSpec{"main", {{"x"}}, {{"y"}}}});

  absl::Notification gate;
  SetLoadGate(&gate);
  constexpr int kNumThreads = 4;
  std::vector<LiteRtDispatchInvocationContext> contexts(kNumThreads, nullptr);
  std::vector<std::thread> threads;
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i] {
      contexts[i] = CreateInvocationContext(device_context, payload, "main",
                                            /*num_inputs=*/1,
                                            /*num_outputs=*/1);
    });
  }
  EXPECT_TRUE(AwaitLoadsInProgress(1));
  gate.Notify();
  for (auto& thread : threads) {
    thread.join();
  }
  SetLoadGate(nullptr);

  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_EQ(s.model_load_count, 1);
    EXPECT_EQ(s.max_concurrent_loads, 1);
  }
  for (LiteRtDispatchInvocationContext ctx : contexts) {
    ASSERT_NE(ctx, nullptr);
    ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(ctx), kLiteRtStatusOk);
  }
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, ModelLoadDoesNotBlockTheDeviceContext) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);
  const AlignedPayload first_payload(
      std::vector<FunctionSpec>{FunctionSpec{"main", {{"x"}}, {{"y"}}}});
  const AlignedPayload second_payload(std::vector<FunctionSpec>{
      FunctionSpec{"sub_ports", {{"a_lhs"}, {"z_rhs"}}, {{"diff"}}}});

  absl::Notification gate;
  SetLoadGate(&gate);
  LiteRtDispatchInvocationContext first_ctx = nullptr;
  std::thread first_load([&] {
    first_ctx = CreateInvocationContext(device_context, first_payload, "main",
                                        /*num_inputs=*/1, /*num_outputs=*/1);
  });
  EXPECT_TRUE(AwaitLoadsInProgress(1));

  // Buffer registration proceeds while the load is in progress.
  alignas(64) float data[4] = {};
  LiteRtTensorBuffer tensor_buffer = nullptr;
  EXPECT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                &kTensorType, data, sizeof(data), nullptr, &tensor_buffer),
            kLiteRtStatusOk);
  LiteRtTensorBufferHandle handle = 0;
  EXPECT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context, tensor_buffer,
                                               &handle),
            kLiteRtStatusOk);
  EXPECT_EQ(LoadsInProgress(), 1);

  // So does the load of another model.
  LiteRtDispatchInvocationContext second_ctx = nullptr;
  std::thread second_load([&] {
    second_ctx =
        CreateInvocationContext(device_context, second_payload, "sub_ports",
                                /*num_inputs=*/2, /*num_outputs=*/1);
  });
  EXPECT_TRUE(AwaitLoadsInProgress(2));

  gate.Notify();
  first_load.join();
  second_load.join();
  SetLoadGate(nullptr);
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_EQ(s.model_load_count, 2);
    EXPECT_EQ(s.max_concurrent_loads, 2);
  }

  ASSERT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, handle),
            kLiteRtStatusOk);
  LiteRtDestroyTensorBuffer(tensor_buffer);
  ASSERT_NE(first_ctx, nullptr);
  ASSERT_NE(second_ctx, nullptr);
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(first_ctx),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(second_ctx),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest, ConcurrentInvokesOnSeveralContexts) {
  ResetRuntimeState();
  auto& env = DefaultEnvironment();
  ASSERT_EQ(LiteRtDispatchInitialize(LrtGetRuntimeContext(), env.Get(),
                                     /*options=*/nullptr),
            kLiteRtStatusOk);
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(LiteRtDispatchDeviceContextCreate(LrtGetRuntimeContext(), nullptr,
                                              &device_context),
            kLiteRtStatusOk);
  const AlignedPayload payload(std::vector<FunctionSpec>{
      FunctionSpec{"main", {{"x"}}, {{"y"}}},
      FunctionSpec{"sub_ports", {{"a_lhs"}, {"z_rhs"}}, {{"diff"}}},
  });

  // Each thread owns one invocation context and its buffers; even threads run
  // "main" (y = x + x), odd threads "sub_ports" (diff = a_lhs - z_rhs). The
  // `keeper` context keeps the shared model loaded throughout.
  LiteRtDispatchInvocationContext keeper = CreateInvocationContext(
      device_context, payload, "main", /*num_inputs=*/1, /*num_outputs=*/1);
  ASSERT_NE(keeper, nullptr);
  constexpr int kNumThreads = 8;
  constexpr int kNumIterations = 50;
  std::vector<std::thread> threads;
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t] {
      const bool is_main = t % 2 == 0;
      const int num_inputs = is_main ? 1 : 2;
      LiteRtDispatchInvocationContext ctx = CreateInvocationContext(
          device_context, payload, is_main ? "main" : "sub_ports", num_inputs,
          /*num_outputs=*/1);
      ASSERT_NE(ctx, nullptr);
      // LiteRT host memory buffers must be 64-byte aligned.
      alignas(64) float lhs[4] = {};
      alignas(64) float rhs[4] = {};
      alignas(64) float output[4] = {};
      float* const inputs[] = {lhs, rhs};
      std::vector<LiteRtTensorBuffer> tensor_buffers;
      std::vector<LiteRtTensorBufferHandle> handles;
      absl::Cleanup release = [&] {
        for (LiteRtTensorBufferHandle h : handles) {
          EXPECT_EQ(LiteRtDispatchUnregisterTensorBuffer(device_context, h),
                    kLiteRtStatusOk);
        }
        absl::c_for_each(tensor_buffers, LiteRtDestroyTensorBuffer);
        EXPECT_EQ(LiteRtDispatchInvocationContextDestroy(ctx), kLiteRtStatusOk);
      };
      for (int i = 0; i <= num_inputs; ++i) {
        float* data = i < num_inputs ? inputs[i] : output;
        LiteRtTensorBuffer tensor_buffer = nullptr;
        ASSERT_EQ(LiteRtCreateTensorBufferFromHostMemory(
                      &kTensorType, data, 4 * sizeof(float), nullptr,
                      &tensor_buffer),
                  kLiteRtStatusOk);
        tensor_buffers.push_back(tensor_buffer);
        LiteRtTensorBufferHandle handle = 0;
        ASSERT_EQ(LiteRtDispatchRegisterTensorBuffer(device_context,
                                                     tensor_buffer, &handle),
                  kLiteRtStatusOk);
        handles.push_back(handle);
        if (i < num_inputs) {
          ASSERT_EQ(LiteRtDispatchAttachInput(ctx, i, handle),
                    kLiteRtStatusOk);
        } else {
          ASSERT_EQ(LiteRtDispatchAttachOutput(ctx, 0, handle),
                    kLiteRtStatusOk);
        }
      }
      for (int iteration = 0; iteration < kNumIterations; ++iteration) {
        const float value = static_cast<float>(t * kNumIterations + iteration);
        for (int j = 0; j < 4; ++j) {
          inputs[0][j] = value + j;
          inputs[1][j] = static_cast<float>(j);
        }
        ASSERT_EQ(LiteRtDispatchInvoke(ctx), kLiteRtStatusOk);
        for (int j = 0; j < 4; ++j) {
          const float expected = is_main ? 2 * (value + j) : value;
          ASSERT_EQ(output[j], expected)
              << "thread " << t << " iteration " << iteration;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    EXPECT_EQ(s.model_load_count, 1);
  }
  ASSERT_EQ(LiteRtDispatchInvocationContextDestroy(keeper), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchDeviceContextDestroy(device_context),
            kLiteRtStatusOk);
}

TEST(AppleCoreAiDispatchTest,
     OwnedBufferSharedViewDeduplicationAndRunReservation) {
  ResetRuntimeState();
  const AlignedPayload payload(
      std::vector<FunctionSpec>{{"main", {{"x"}}, {{"y"}}}});
  LITERT_ASSERT_OK_AND_ASSIGN(auto extracted,
                              litert::apple_coreai::ExtractedAiModel::Create(
                                  {payload.data(), payload.size()}));
  const char* error = nullptr;
  CoreAiModelHandle model =
      CoreAiModelLoad(extracted.aimodel_path().c_str(), /*compute_unit=*/0,
                      /*keep_model_cache=*/0, &error);
  ASSERT_NE(model, nullptr) << (error != nullptr ? error : "");
  CoreAiFunctionHandle fn = CoreAiModelLoadFunction(model, "main", &error);
  ASSERT_NE(fn, nullptr) << (error != nullptr ? error : "");

  const int parent_shape[] = {2, 4};
  const int slice_shape[] = {2, 2};
  CoreAiBufferHandle parent = CoreAiOwnedBufferCreate(
      parent_shape, 2, "float32", /*capacity=*/32, &error);
  ASSERT_NE(parent, nullptr);
  CoreAiBufferHandle input_view =
      CoreAiOwnedBufferView(parent, slice_shape, 2, "float32",
                            /*byte_offset=*/0, /*capacity=*/16, &error);
  ASSERT_NE(input_view, nullptr);
  CoreAiBufferHandle output_view =
      CoreAiOwnedBufferView(parent, slice_shape, 2, "float32",
                            /*byte_offset=*/16, /*capacity=*/16, &error);
  ASSERT_NE(output_view, nullptr);
  absl::Cleanup cleanup = [&] {
    CoreAiBufferDestroy(output_view);
    CoreAiBufferDestroy(input_view);
    CoreAiBufferDestroy(parent);
    CoreAiFunctionDestroy(fn);
    CoreAiModelDestroy(model);
    ResetRuntimeState();
  };

  void* ptr = nullptr;
  ASSERT_EQ(CoreAiOwnedBufferLock(input_view, kLiteRtTensorBufferLockModeWrite,
                                  &ptr, &error),
            0);
  const float values[4] = {1.5f, 2.5f, 3.5f, 4.5f};
  std::memcpy(ptr, values, sizeof(values));
  ASSERT_EQ(CoreAiOwnedBufferUnlock(input_view, &error), 0);

  // Two views of the same owned storage succeed in a single run (storage is
  // reserved once) and reject overlapping lock, clear, and run calls while the
  // reservation is held.
  absl::Notification run_entered;
  absl::Notification run_gate;
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    s.run_entered = &run_entered;
    s.run_gate = &run_gate;
  }
  const char* in_names[] = {"x"};
  const char* out_names[] = {"y"};
  const CoreAiBufferHandle ins[] = {input_view};
  const CoreAiBufferHandle outs[] = {output_view};
  int run_status = -1;
  const char* run_error = nullptr;
  std::thread runner([&] {
    run_status = CoreAiFunctionRunBuffers(fn, in_names, ins, 1, out_names, outs,
                                          1, /*use_borrowed_io=*/0, &run_error);
  });
  absl::Cleanup join_runner = [&] {
    if (!run_gate.HasBeenNotified()) run_gate.Notify();
    if (runner.joinable()) runner.join();
    std::free(const_cast<char*>(run_error));
  };
  ASSERT_TRUE(run_entered.WaitForNotificationWithTimeout(absl::Seconds(5)));

  const char* overlap_error = nullptr;
  void* overlap_ptr = nullptr;
  EXPECT_NE(CoreAiOwnedBufferLock(output_view, kLiteRtTensorBufferLockModeRead,
                                  &overlap_ptr, &overlap_error),
            0);
  std::free(const_cast<char*>(overlap_error));
  overlap_error = nullptr;

  EXPECT_NE(CoreAiOwnedBufferClear(parent, &overlap_error), 0);
  std::free(const_cast<char*>(overlap_error));
  overlap_error = nullptr;

  EXPECT_NE(CoreAiFunctionRunBuffers(fn, in_names, ins, 1, out_names, outs, 1,
                                     /*use_borrowed_io=*/0, &overlap_error),
            0);
  std::free(const_cast<char*>(overlap_error));

  run_gate.Notify();
  runner.join();
  ASSERT_EQ(run_status, 0) << (run_error != nullptr ? run_error : "");

  ASSERT_EQ(CoreAiOwnedBufferLock(output_view, kLiteRtTensorBufferLockModeRead,
                                  &ptr, &error),
            0);
  const auto* out = static_cast<const float*>(ptr);
  EXPECT_THAT(std::vector<float>(out, out + 4),
              ElementsAreArray({3.0f, 5.0f, 7.0f, 9.0f}));
  ASSERT_EQ(CoreAiOwnedBufferUnlock(output_view, &error), 0);
}

}  // namespace
