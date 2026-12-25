// Copyright 2026 Amlogic, Inc.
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

// x86-runnable unit tests for the NNSDK-free logic of the Amlogic dispatch:
// tensor-buffer Registry, call-info parsing, and the attach/detach boundary
// checks. No test here may load libnnsdk.so or libcompiler_adla.so.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/amlogic/core/adla_compiler_version.h"
#include "litert/vendors/amlogic/core/adla_version_generated.h"
#include "litert/vendors/amlogic/core/amlogic_dispatch_info.h"
#include "litert/vendors/amlogic/core/nnsdk_func.h"
#include "litert/vendors/amlogic/dispatch/amlogic_tensor_buffer.h"
#include "litert/vendors/amlogic/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/amlogic/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/amlogic/dispatch/registry.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

// Defined as friend of LiteRtDispatchInvocationContextT (test-only seam).
// Must live at global scope to match the friend declaration.
struct AmlogicDispatchLogicTestPeer {
  static litert::Expected<LiteRtDispatchInvocationContextT::Ptr> MakeBare(
      LiteRtDispatchDeviceContextT& device_context, int num_inputs,
      int num_outputs) {
    return litert::Expected<LiteRtDispatchInvocationContextT::Ptr>(
        LiteRtDispatchInvocationContextT::Ptr(
            new LiteRtDispatchInvocationContextT(device_context, num_inputs,
                                                 num_outputs)));
  }

  // Inject a fake AdlaRuntime so host tests can exercise DMA requirements
  // and bind/unbind without loading libnnsdk.so.
  static void SetRuntime(LiteRtDispatchInvocationContextT& context,
                         std::shared_ptr<AdlaRuntime> runtime) {
    context.runtime_ = std::move(runtime);
    context.subgraph_idx_ = 0;
    if (context.runtime_ != nullptr) {
      context.runtime_->subgraph_num = 1;
    }
  }

  static void SetIoAndHandles(
      LiteRtDispatchInvocationContextT& context,
      const std::vector<LiteRtTensorBufferHandle>& inputs,
      const std::vector<LiteRtTensorBufferHandle>& outputs) {
    context.v2_io_num_.n_input = static_cast<uint32_t>(inputs.size());
    context.v2_io_num_.n_output = static_cast<uint32_t>(outputs.size());
    context.input_buffer_handles_ = inputs;
    context.output_buffer_handles_ = outputs;
  }
};

namespace {

using litert::Expected;
using litert::Unexpected;

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

TEST(AmlRegistryTest, RegisterAssignsSequentialHandles) {
  litert::amlogic::Registry<int, std::string> registry;
  auto h0 = registry.Register("a");
  auto h1 = registry.Register("b");
  ASSERT_TRUE(h0.HasValue());
  ASSERT_TRUE(h1.HasValue());
  EXPECT_EQ(h0.Value(), 0);
  EXPECT_EQ(h1.Value(), 1);
}

TEST(AmlRegistryTest, SameValueReusesHandle) {
  litert::amlogic::Registry<int, int> registry;
  auto h0 = registry.Register(42);
  auto h1 = registry.Register(42);
  auto h2 = registry.Register(43);
  ASSERT_TRUE(h0.HasValue() && h1.HasValue() && h2.HasValue());
  EXPECT_EQ(h0.Value(), h1.Value());
  EXPECT_NE(h2.Value(), h0.Value());
}

TEST(AmlRegistryTest, SameValueRefCountRequiresMatchingUnregisters) {
  litert::amlogic::Registry<int, int> registry;
  auto h0 = registry.Register(42);
  auto h1 = registry.Register(42);
  ASSERT_TRUE(h0.HasValue() && h1.HasValue());
  EXPECT_EQ(h0.Value(), h1.Value());

  // Equal values share a slot. The first Unregister only drops one reference.
  ASSERT_TRUE(registry.Unregister(h0.Value()).HasValue());
  auto still_live = registry.Get(h1.Value());
  ASSERT_TRUE(still_live.HasValue());
  EXPECT_EQ(*still_live.Value(), 42);

  ASSERT_TRUE(registry.Unregister(h1.Value()).HasValue());
  auto gone = registry.Get(h0.Value());
  EXPECT_EQ(gone.Error().Status(), kLiteRtStatusErrorNotFound);

  auto again = registry.Register(42);
  ASSERT_TRUE(again.HasValue());
  EXPECT_EQ(again.Value(), h0.Value());
}

TEST(AmlRegistryTest, GetReturnsRegisteredValue) {
  litert::amlogic::Registry<int, std::string> registry;
  ASSERT_TRUE(registry.Register("payload").HasValue());
  auto value = registry.Get(0);
  ASSERT_TRUE(value.HasValue());
  EXPECT_EQ(*value.Value(), "payload");
}

TEST(AmlRegistryTest, GetUnknownHandleFails) {
  litert::amlogic::Registry<int, std::string> registry;
  ASSERT_TRUE(registry.Register("payload").HasValue());
  auto result_1 = registry.Get(1);
  ASSERT_FALSE(result_1.HasValue());
  EXPECT_EQ(result_1.Error().Status(), kLiteRtStatusErrorNotFound);
  auto result_2 = registry.Get(-1);
  ASSERT_FALSE(result_2.HasValue());
  EXPECT_EQ(result_2.Error().Status(), kLiteRtStatusErrorNotFound);
}

TEST(AmlRegistryTest, UnregisterFreesSlotForReuse) {
  litert::amlogic::Registry<int, int> registry;
  auto h0 = registry.Register(1);
  auto h1 = registry.Register(2);
  ASSERT_TRUE(h0.HasValue() && h1.HasValue());
  ASSERT_TRUE(registry.Unregister(h0.Value()).HasValue());

  auto got = registry.Get(h0.Value());
  EXPECT_EQ(got.Error().Status(), kLiteRtStatusErrorNotFound);

  // The freed slot must be reused instead of growing the table forever.
  auto reused = registry.Register(3);
  ASSERT_TRUE(reused.HasValue());
  EXPECT_EQ(reused.Value(), h0.Value());

  auto result_3 = registry.Unregister(5);
  ASSERT_FALSE(result_3.HasValue());
  EXPECT_EQ(result_3.Error().Status(), kLiteRtStatusErrorNotFound);
}

TEST(AmlRegistryTest, UnsignedHandlesWork) {
  // The dispatch registry is instantiated with uint64 handles.
  litert::amlogic::Registry<LiteRtTensorBufferHandle, int> registry;
  auto handle = registry.Register(7);
  ASSERT_TRUE(handle.HasValue());
  EXPECT_EQ(handle.Value(), 0u);
  ASSERT_TRUE(registry.Get(0u).HasValue());
  auto result_4 = registry.Get(1u);
  ASSERT_FALSE(result_4.HasValue());
  EXPECT_EQ(result_4.Error().Status(), kLiteRtStatusErrorNotFound);
  ASSERT_TRUE(registry.Unregister(0u).HasValue());
  auto result_5 = registry.Get(0u);
  ASSERT_FALSE(result_5.HasValue());
  EXPECT_EQ(result_5.Error().Status(), kLiteRtStatusErrorNotFound);
}

// ---------------------------------------------------------------------------
// ParseAmlogicPartitionCallInfo
// ---------------------------------------------------------------------------

TEST(AmlParsePartitionCallInfoTest, ParsesValidIndices) {
  int subgraph_idx = -7;
  ASSERT_TRUE(ParseAmlogicPartitionCallInfo("aml_partition_0", &subgraph_idx));
  EXPECT_EQ(subgraph_idx, 0);
  ASSERT_TRUE(ParseAmlogicPartitionCallInfo("aml_partition_42", &subgraph_idx));
  EXPECT_EQ(subgraph_idx, 42);
  ASSERT_TRUE(
      ParseAmlogicPartitionCallInfo("aml_partition_007", &subgraph_idx));
  EXPECT_EQ(subgraph_idx, 7);
}

TEST(AmlParseAdlaCompilerVersionTest, ReadsCompiler3Version) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto branch = fbb.CreateString("r3.6.x");
  const auto commit = fbb.CreateString("564b0d00");
  const auto options = adla::loadable::CreateCompilerOptions(
      fbb, branch, commit, /*compiler_version=*/0x00030600,
      /*target_version=*/0x00000400);
  adla::loadable::ModelBuilder model_builder(fbb);
  model_builder.add_compiler_options(options);
  adla::loadable::FinishModelBuffer(fbb, model_builder.Finish());

  AdlaCompilerVersion version;
  ASSERT_TRUE(ParseAdlaCompilerVersion(fbb.GetBufferPointer(), fbb.GetSize(),
                                       &version));
  EXPECT_EQ(version.major, 3);
  EXPECT_EQ(version.minor, 6);
  EXPECT_EQ(version.patch, 0);
  EXPECT_EQ(version.branch, "r3.6.x");
  EXPECT_EQ(version.commit, "564b0d00");
}

TEST(AmlParseAdlaCompilerVersionTest, ReadsCompiler361Version) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto options = adla::loadable::CreateCompilerOptionsDirect(
      fbb, "r3.6.1-dev-gcc", "94d63a25", /*compiler_version=*/0x00030601,
      /*target_version=*/0x00000400);
  adla::loadable::ModelBuilder model_builder(fbb);
  model_builder.add_compiler_options(options);
  adla::loadable::FinishModelBuffer(fbb, model_builder.Finish());

  AdlaCompilerVersion version;
  ASSERT_TRUE(ParseAdlaCompilerVersion(fbb.GetBufferPointer(), fbb.GetSize(),
                                       &version));
  EXPECT_EQ(version.major, 3);
  EXPECT_EQ(version.minor, 6);
  EXPECT_EQ(version.patch, 1);
  EXPECT_EQ(version.branch, "r3.6.1-dev-gcc");
  EXPECT_EQ(version.commit, "94d63a25");
}

TEST(AmlParseAdlaCompilerVersionTest, ReadsCompiler353Version) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto options = adla::loadable::CreateCompilerOptionsDirect(
      fbb, "r3.5.x", "deadbeef", /*compiler_version=*/0x00030503,
      /*target_version=*/0x00000400);
  adla::loadable::ModelBuilder model_builder(fbb);
  model_builder.add_compiler_options(options);
  adla::loadable::FinishModelBuffer(fbb, model_builder.Finish());

  AdlaCompilerVersion version;
  ASSERT_TRUE(ParseAdlaCompilerVersion(fbb.GetBufferPointer(), fbb.GetSize(),
                                       &version));
  EXPECT_EQ(version.major, 3);
  EXPECT_EQ(version.minor, 5);
  EXPECT_EQ(version.patch, 3);
  EXPECT_EQ(version.branch, "r3.5.x");
}

TEST(AmlParseAdlaCompilerVersionTest, RejectsMissingCompilerOptions) {
  flatbuffers::FlatBufferBuilder fbb;
  adla::loadable::ModelBuilder model_builder(fbb);
  adla::loadable::FinishModelBuffer(fbb, model_builder.Finish());

  AdlaCompilerVersion version;
  EXPECT_FALSE(ParseAdlaCompilerVersion(fbb.GetBufferPointer(), fbb.GetSize(),
                                        &version));
}

TEST(AmlParseAdlaCompilerVersionTest, RejectsInvalidBuffer) {
  AdlaCompilerVersion version;
  const uint8_t junk[] = {0, 1, 2, 3, 4, 5, 6, 7};
  EXPECT_FALSE(ParseAdlaCompilerVersion(junk, sizeof(junk), &version));
  EXPECT_FALSE(ParseAdlaCompilerVersion(nullptr, 8, &version));
}

TEST(AmlParseAdlaCompilerVersionTest, RejectsTinyAdlaIdentifier) {
  AdlaCompilerVersion version;
  const uint8_t tiny[] = {'T', 'I', 'N', 'Y', 'A', 'D', 'L', 'A',
                          2,   4,   1,   2,   0,   0,   4,   2};
  EXPECT_FALSE(ParseAdlaCompilerVersion(tiny, sizeof(tiny), &version));
}

TEST(AmlNnsdkVersionMatchTest, ParsesSdk2ApiVersionString) {
  Nnsdk2Version version;
  ASSERT_TRUE(
      ParseNnsdk2Version("NNSDK2 Version: v1.1.0, 2026.09", &version));
  EXPECT_EQ(version.major, 1);
  EXPECT_EQ(version.minor, 1);
  EXPECT_EQ(version.patch, 0);
}

TEST(AmlNnsdkVersionMatchTest, AcceptsAdla360OnNnsdk110) {
  Nnsdk2Version nnsdk{1, 1, 0};
  AdlaCompilerVersion adla;
  adla.major = 3;
  adla.minor = 6;
  adla.patch = 0;
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(nnsdk, adla),
            AdlaNnsdkMatchResult::kCompatible);
}

TEST(AmlNnsdkVersionMatchTest, AcceptsAdla361OnNnsdk110) {
  Nnsdk2Version nnsdk{1, 1, 0};
  AdlaCompilerVersion adla;
  adla.major = 3;
  adla.minor = 6;
  adla.patch = 1;
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(nnsdk, adla),
            AdlaNnsdkMatchResult::kCompatible);
}

TEST(AmlNnsdkVersionMatchTest, WarnsButAllowsAdla353OnNnsdk110) {
  Nnsdk2Version nnsdk{1, 1, 0};
  AdlaCompilerVersion adla;
  adla.major = 3;
  adla.minor = 5;
  adla.patch = 3;
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(nnsdk, adla),
            AdlaNnsdkMatchResult::kOldAdlaAllowed);
}

TEST(AmlNnsdkVersionMatchTest, WarnsButAllowsNewerNnsdk120And130) {
  AdlaCompilerVersion adla;
  adla.major = 3;
  adla.minor = 6;
  adla.patch = 0;
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(Nnsdk2Version{1, 2, 0}, adla),
            AdlaNnsdkMatchResult::kNewerNnsdkAllowed);
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(Nnsdk2Version{1, 3, 0}, adla),
            AdlaNnsdkMatchResult::kNewerNnsdkAllowed);
}

TEST(AmlNnsdkVersionMatchTest, RejectsNewerAdlaThan36x) {
  Nnsdk2Version nnsdk{1, 1, 0};
  AdlaCompilerVersion adla;
  adla.major = 3;
  adla.minor = 7;
  adla.patch = 0;
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(nnsdk, adla),
            AdlaNnsdkMatchResult::kIncompatibleAdla);
}

TEST(AmlNnsdkVersionMatchTest, RejectsOlderNnsdkThan110) {
  Nnsdk2Version nnsdk{1, 0, 0};
  AdlaCompilerVersion adla;
  adla.major = 3;
  adla.minor = 6;
  adla.patch = 0;
  EXPECT_EQ(CheckAdlaNnsdkCompatibility(nnsdk, adla),
            AdlaNnsdkMatchResult::kUnsupportedNnsdk);
}

TEST(AmlParsePartitionCallInfoTest, RejectsMalformedCallInfo) {
  int subgraph_idx = -7;
  EXPECT_FALSE(ParseAmlogicPartitionCallInfo(nullptr, &subgraph_idx));
  EXPECT_FALSE(ParseAmlogicPartitionCallInfo("aml_partition_0", nullptr));
  EXPECT_FALSE(ParseAmlogicPartitionCallInfo("aml_partition_", &subgraph_idx));
  EXPECT_FALSE(ParseAmlogicPartitionCallInfo("aml_partition", &subgraph_idx));
  EXPECT_FALSE(
      ParseAmlogicPartitionCallInfo("aml_partitionX_1", &subgraph_idx));
  EXPECT_FALSE(
      ParseAmlogicPartitionCallInfo("aml_partition_-1", &subgraph_idx));
  EXPECT_FALSE(
      ParseAmlogicPartitionCallInfo("aml_partition_1a", &subgraph_idx));
  EXPECT_FALSE(
      ParseAmlogicPartitionCallInfo("other_partition_1", &subgraph_idx));
  // Guard against int overflow in the index.
  EXPECT_FALSE(ParseAmlogicPartitionCallInfo("aml_partition_99999999999",
                                             &subgraph_idx));
}

// ---------------------------------------------------------------------------
// Device context (tensor-buffer registry)
// ---------------------------------------------------------------------------

// Fake LiteRtRuntimeContext function table. All entries not listed below stay
// null; the code paths under test only call the tensor-buffer queries.
LiteRtTensorBufferType g_fake_buffer_type = kLiteRtTensorBufferTypeHostMemory;
bool g_fake_has_strides = false;
void* g_fake_host_addr = reinterpret_cast<void*>(0x1000);
size_t g_fake_buffer_size = 16;
HwMemoryHandle g_fake_custom_handle = nullptr;

struct FakeTensorBufferRecord {
  LiteRtTensorBufferType type = kLiteRtTensorBufferTypeHostMemory;
  size_t size = 0;
  HwMemoryHandle custom_handle = nullptr;
};
std::unordered_map<LiteRtTensorBuffer, FakeTensorBufferRecord> g_fake_buffers;

LiteRtStatus FakeGetTensorBufferType(LiteRtTensorBuffer buffer,
                                     LiteRtTensorBufferType* type) {
  auto it = g_fake_buffers.find(buffer);
  *type = it != g_fake_buffers.end() ? it->second.type : g_fake_buffer_type;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetTensorBufferSize(LiteRtTensorBuffer buffer, size_t* size) {
  auto it = g_fake_buffers.find(buffer);
  *size = it != g_fake_buffers.end() ? it->second.size : g_fake_buffer_size;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetTensorBufferTensorType(LiteRtTensorBuffer,
                                           LiteRtRankedTensorType* type) {
  *type = LiteRtRankedTensorType{};
  type->element_type = kLiteRtElementTypeFloat32;
  type->layout.has_strides = g_fake_has_strides;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetTensorBufferHostMemory(LiteRtTensorBuffer, void** addr) {
  *addr = g_fake_host_addr;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetTensorBufferCustomHandle(LiteRtTensorBuffer buffer,
                                             HwMemoryHandle* handle) {
  if (handle == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto it = g_fake_buffers.find(buffer);
  HwMemoryHandle custom =
      it != g_fake_buffers.end() ? it->second.custom_handle
                                 : g_fake_custom_handle;
  if (custom == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *handle = custom;
  return kLiteRtStatusOk;
}

void ResetFakeTensorBuffer() {
  g_fake_buffer_type = kLiteRtTensorBufferTypeHostMemory;
  g_fake_has_strides = false;
  g_fake_host_addr = reinterpret_cast<void*>(0x1000);
  g_fake_buffer_size = 16;
  g_fake_custom_handle = nullptr;
  g_fake_buffers.clear();
}

// Records the arguments of the create_tensor_buffer_requirements callback.
int g_fake_requirements_num_types = -1;
std::vector<LiteRtTensorBufferType> g_fake_requirements_types;
size_t g_fake_requirements_buffer_size = 0;
int g_fake_requirements_num_strides = -1;
const uint32_t* g_fake_requirements_strides = nullptr;

void ResetFakeRequirements() {
  g_fake_requirements_num_types = -1;
  g_fake_requirements_types.clear();
  g_fake_requirements_buffer_size = 0;
  g_fake_requirements_num_strides = -1;
  g_fake_requirements_strides = nullptr;
}

LiteRtStatus FakeCreateTensorBufferRequirements(
    int num_supported_tensor_buffer_types,
    const LiteRtTensorBufferType* supported_tensor_buffer_types,
    size_t buffer_size, int num_strides, const uint32_t* strides,
    LiteRtTensorBufferRequirements* requirements) {
  g_fake_requirements_num_types = num_supported_tensor_buffer_types;
  g_fake_requirements_types.assign(
      supported_tensor_buffer_types,
      supported_tensor_buffer_types + num_supported_tensor_buffer_types);
  g_fake_requirements_buffer_size = buffer_size;
  g_fake_requirements_num_strides = num_strides;
  g_fake_requirements_strides = strides;
  static int dummy = 0;
  *requirements = reinterpret_cast<LiteRtTensorBufferRequirements>(&dummy);
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetEnvironmentOptions(LiteRtEnvironment,
                                       LiteRtEnvironmentOptions* options) {
  *options = nullptr;
  return kLiteRtStatusOk;
}

LiteRtStatus FakeGetEnvironmentOptionsValue(LiteRtEnvironmentOptions,
                                            LiteRtEnvOptionTag,
                                            LiteRtAny* option_value) {
  option_value->type = kLiteRtAnyTypeNone;
  return kLiteRtStatusErrorNotFound;
}

class AmlDeviceContextTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetFakeTensorBuffer();

    runtime_context_.get_tensor_buffer_type = FakeGetTensorBufferType;
    runtime_context_.get_tensor_buffer_size = FakeGetTensorBufferSize;
    runtime_context_.get_tensor_buffer_tensor_type =
        FakeGetTensorBufferTensorType;
    runtime_context_.get_tensor_buffer_host_memory =
        FakeGetTensorBufferHostMemory;
    runtime_context_.get_tensor_buffer_custom_tensor_buffer_handle =
        FakeGetTensorBufferCustomHandle;
  }

  LiteRtRuntimeContext runtime_context_{};
};

TEST_F(AmlDeviceContextTest, CreateRequiresRuntimeContext) {
  auto context = LiteRtDispatchDeviceContextT::Create(nullptr);
  ASSERT_FALSE(context.HasValue());
  EXPECT_EQ(context.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST_F(AmlDeviceContextTest, RegisterGetUnregisterCycle) {
  auto context = LiteRtDispatchDeviceContextT::Create(&runtime_context_);
  ASSERT_TRUE(context.HasValue());

  // LiteRtTensorBufferT is runtime-internal; the fake function table ignores
  // the pointer, so any non-null dummy works here.
  int buffer_a_dummy = 0;
  int buffer_b_dummy = 0;
  auto handle_a = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_a_dummy));
  auto handle_b = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_b_dummy));
  ASSERT_TRUE(handle_a.HasValue());
  ASSERT_TRUE(handle_b.HasValue());
  EXPECT_EQ(handle_a.Value(), 0u);
  EXPECT_EQ(handle_b.Value(), 1u);

  auto got = (*context)->GetTensorBuffer(handle_a.Value());
  ASSERT_TRUE(got.HasValue());
  EXPECT_EQ(got.Value(), reinterpret_cast<LiteRtTensorBuffer>(&buffer_a_dummy));

  // Re-registering the same buffer must not grow the registry. The second
  // Register raises the reference count, so the first Unregister leaves the
  // slot live and the second Unregister frees it.
  auto again = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_a_dummy));
  ASSERT_TRUE(again.HasValue());
  EXPECT_EQ(again.Value(), handle_a.Value());

  ASSERT_TRUE((*context)->UnregisterTensorBuffer(handle_a.Value()).HasValue());
  auto still_live = (*context)->GetTensorBuffer(handle_a.Value());
  ASSERT_TRUE(still_live.HasValue());
  EXPECT_EQ(still_live.Value(),
            reinterpret_cast<LiteRtTensorBuffer>(&buffer_a_dummy));

  ASSERT_TRUE((*context)->UnregisterTensorBuffer(handle_a.Value()).HasValue());
  auto result_6 = (*context)->GetTensorBuffer(handle_a.Value());
  ASSERT_FALSE(result_6.HasValue());
  EXPECT_EQ(result_6.Error().Status(), kLiteRtStatusErrorNotFound);
  auto result_7 = (*context)->UnregisterTensorBuffer(handle_a.Value());
  ASSERT_FALSE(result_7.HasValue());
  EXPECT_EQ(result_7.Error().Status(), kLiteRtStatusErrorNotFound);
  auto result_8 = (*context)->UnregisterTensorBuffer(99u);
  ASSERT_FALSE(result_8.HasValue());
  EXPECT_EQ(result_8.Error().Status(), kLiteRtStatusErrorNotFound);
}

TEST_F(AmlDeviceContextTest, RejectsStridedBuffers) {
  g_fake_has_strides = true;
  auto context = LiteRtDispatchDeviceContextT::Create(&runtime_context_);
  ASSERT_TRUE(context.HasValue());
  int buffer_dummy = 0;
  auto handle = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_dummy));
  ASSERT_FALSE(handle.HasValue());
  EXPECT_EQ(handle.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
}

TEST_F(AmlDeviceContextTest, RejectsNonHostMemoryBuffers) {
  auto context = LiteRtDispatchDeviceContextT::Create(&runtime_context_);
  ASSERT_TRUE(context.HasValue());
  int buffer_dummy = 0;

  g_fake_buffer_type = kLiteRtTensorBufferTypeFastRpc;
  auto fast_rpc = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_dummy));
  ASSERT_FALSE(fast_rpc.HasValue());
  EXPECT_EQ(fast_rpc.Error().Status(), kLiteRtStatusErrorRuntimeFailure);

  g_fake_buffer_type = kLiteRtTensorBufferTypeDmaBuf;
  auto dma_buf = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_dummy));
  ASSERT_FALSE(dma_buf.HasValue());
  EXPECT_EQ(dma_buf.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
}

TEST_F(AmlDeviceContextTest, RegistersAmlogicDmaCustomBuffer) {
  auto context = LiteRtDispatchDeviceContextT::Create(&runtime_context_);
  ASSERT_TRUE(context.HasValue());

  AmlogicDmaTensorBuffer fake_dma;
  fake_dma.fd = 7;
  fake_dma.mapped_addr = reinterpret_cast<void*>(0x2000);
  fake_dma.size = 4096;
  g_fake_custom_handle = &fake_dma;
  g_fake_buffer_type = kAmlogicDmaTensorBufferType;
  g_fake_buffer_size = 4096;

  int buffer_dummy = 0;
  auto handle = (*context)->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_dummy));
  ASSERT_TRUE(handle.HasValue());
}

// ---------------------------------------------------------------------------
// Invocation context: Create boundary checks (all fail before NNSDK)
// ---------------------------------------------------------------------------

class AmlInvocationCreateTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetFakeTensorBuffer();
    runtime_context_.get_tensor_buffer_type = FakeGetTensorBufferType;
    runtime_context_.get_tensor_buffer_size = FakeGetTensorBufferSize;
    runtime_context_.get_tensor_buffer_tensor_type =
        FakeGetTensorBufferTensorType;
    runtime_context_.get_tensor_buffer_host_memory =
        FakeGetTensorBufferHostMemory;
    runtime_context_.get_tensor_buffer_custom_tensor_buffer_handle =
        FakeGetTensorBufferCustomHandle;
    auto device_context =
        LiteRtDispatchDeviceContextT::Create(&runtime_context_);
    ASSERT_TRUE(device_context.HasValue());
    device_context_ = std::move(*device_context);
  }

  LiteRtRuntimeContext runtime_context_{};
  LiteRtDispatchDeviceContextT::Ptr device_context_;
};

TEST_F(AmlInvocationCreateTest, RejectsEmptyBytecode) {
  LiteRtMemBuffer buffer{};
  buffer.base_addr = nullptr;
  buffer.size = 16;
  auto context = LiteRtDispatchInvocationContextT::Create(
      *device_context_, &buffer, "aml_partition_0", 1, 1);
  ASSERT_FALSE(context.HasValue());
  EXPECT_EQ(context.Error().Status(), kLiteRtStatusErrorInvalidArgument);

  buffer.base_addr = &buffer;
  buffer.size = 0;
  auto empty = LiteRtDispatchInvocationContextT::Create(
      *device_context_, &buffer, "aml_partition_0", 1, 1);
  ASSERT_FALSE(empty.HasValue());
  EXPECT_EQ(empty.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST_F(AmlInvocationCreateTest, RejectsMalformedCallInfo) {
  static uint8_t bytecode[16];
  LiteRtMemBuffer buffer{};
  buffer.base_addr = bytecode;
  buffer.size = sizeof(bytecode);

  const char* bad_call_infos[] = {
      "bogus",
      "aml_partition",
      "aml_partition_",
      "aml_partition_-1",
      "aml_partition_1x",
  };
  for (const char* call_info : bad_call_infos) {
    auto context = LiteRtDispatchInvocationContextT::Create(
        *device_context_, &buffer, call_info, 1, 1);
    ASSERT_FALSE(context.HasValue());
    EXPECT_EQ(context.Error().Status(), kLiteRtStatusErrorInvalidArgument)
        << "call_info: " << call_info;
  }
}

// ---------------------------------------------------------------------------
// Invocation context: attach/detach boundary checks on a bare context
// ---------------------------------------------------------------------------

class AmlInvocationAttachTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetFakeTensorBuffer();
    runtime_context_.get_tensor_buffer_type = FakeGetTensorBufferType;
    runtime_context_.get_tensor_buffer_size = FakeGetTensorBufferSize;
    runtime_context_.get_tensor_buffer_tensor_type =
        FakeGetTensorBufferTensorType;
    runtime_context_.get_tensor_buffer_host_memory =
        FakeGetTensorBufferHostMemory;
    runtime_context_.get_tensor_buffer_custom_tensor_buffer_handle =
        FakeGetTensorBufferCustomHandle;
    auto device_context =
        LiteRtDispatchDeviceContextT::Create(&runtime_context_);
    ASSERT_TRUE(device_context.HasValue());
    device_context_ = std::move(*device_context);
    auto context = AmlogicDispatchLogicTestPeer::MakeBare(*device_context_,
                                                          /*num_inputs=*/2,
                                                          /*num_outputs=*/2);
    ASSERT_TRUE(context.HasValue());
    context_ = std::move(*context);
  }

  LiteRtRuntimeContext runtime_context_{};
  LiteRtDispatchDeviceContextT::Ptr device_context_;
  LiteRtDispatchInvocationContextT::Ptr context_;
};

TEST_F(AmlInvocationAttachTest, AttachRejectsOutOfRangeIndices) {
  constexpr LiteRtTensorBufferHandle kHandle = 7;
  auto result_9 = context_->AttachInput(-1, kHandle);
  ASSERT_FALSE(result_9.HasValue());
  EXPECT_EQ(result_9.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  auto result_10 = context_->AttachInput(2, kHandle);
  ASSERT_FALSE(result_10.HasValue());
  EXPECT_EQ(result_10.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  auto result_11 = context_->AttachOutput(-1, kHandle);
  ASSERT_FALSE(result_11.HasValue());
  EXPECT_EQ(result_11.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  auto result_12 = context_->AttachOutput(2, kHandle);
  ASSERT_FALSE(result_12.HasValue());
  EXPECT_EQ(result_12.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST_F(AmlInvocationAttachTest, DetachRejectsOutOfRangeIndices) {
  constexpr LiteRtTensorBufferHandle kHandle = 7;
  auto result_13 = context_->DetachInput(-1, kHandle);
  ASSERT_FALSE(result_13.HasValue());
  EXPECT_EQ(result_13.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  auto result_14 = context_->DetachInput(2, kHandle);
  ASSERT_FALSE(result_14.HasValue());
  EXPECT_EQ(result_14.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  auto result_15 = context_->DetachOutput(-1, kHandle);
  ASSERT_FALSE(result_15.HasValue());
  EXPECT_EQ(result_15.Error().Status(), kLiteRtStatusErrorInvalidArgument);
  auto result_16 = context_->DetachOutput(2, kHandle);
  ASSERT_FALSE(result_16.HasValue());
  EXPECT_EQ(result_16.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

TEST_F(AmlInvocationAttachTest,
       InRangeAttachWithRegisteredHandleHitsSizeGuard) {
  // Register a real handle first: without BindSubgraph (NNSDK) the NNSDK
  // attribute sizes are empty, so an in-range attach must fail loudly on the
  // size guard, not crash or pass.
  int buffer_dummy = 0;
  auto registered = device_context_->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_dummy));
  ASSERT_TRUE(registered.HasValue());
  const LiteRtTensorBufferHandle handle = registered.Value();

  auto input = context_->AttachInput(0, handle);
  ASSERT_FALSE(input.HasValue());
  EXPECT_EQ(input.Error().Status(), kLiteRtStatusErrorRuntimeFailure);

  auto output = context_->AttachOutput(1, handle);
  ASSERT_FALSE(output.HasValue());
  EXPECT_EQ(output.Error().Status(), kLiteRtStatusErrorRuntimeFailure);

  // Detach stays unconditional on a bare context.
  ASSERT_TRUE(context_->DetachInput(0, handle).HasValue());
  ASSERT_TRUE(context_->DetachOutput(1, handle).HasValue());
}

TEST_F(AmlInvocationAttachTest, AttachAmlogicDmaHitsSizeGuard) {
  AmlogicDmaTensorBuffer fake_dma;
  fake_dma.fd = 7;
  fake_dma.mapped_addr = reinterpret_cast<void*>(0x2000);
  fake_dma.size = 4096;
  g_fake_custom_handle = &fake_dma;
  g_fake_buffer_type = kAmlogicDmaTensorBufferType;
  g_fake_buffer_size = 4096;

  int buffer_dummy = 0;
  auto registered = device_context_->RegisterTensorBuffer(
      reinterpret_cast<LiteRtTensorBuffer>(&buffer_dummy));
  ASSERT_TRUE(registered.HasValue());

  auto input = context_->AttachInput(0, registered.Value());
  ASSERT_FALSE(input.HasValue());
  EXPECT_EQ(input.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
}

TEST_F(AmlInvocationAttachTest, AttachUnknownHandleFailsBeforeIndexWrite) {
  // Handle 99 is not in the device-context registry; the attach must fail on
  // the registry lookup (NotFound), not on the later NNSDK size guard.
  auto output = context_->AttachOutput(0, 99);
  ASSERT_FALSE(output.HasValue());
  EXPECT_EQ(output.Error().Status(), kLiteRtStatusErrorNotFound);
}

// ---------------------------------------------------------------------------
// Invocation context: GetInput/GetOutputRequirements (pure logic, no NNSDK)
// ---------------------------------------------------------------------------

class AmlInvocationRequirementsTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetFakeTensorBuffer();
    ResetFakeRequirements();
    runtime_context_.create_tensor_buffer_requirements =
        FakeCreateTensorBufferRequirements;
    runtime_context_.get_tensor_buffer_type = FakeGetTensorBufferType;
    runtime_context_.get_tensor_buffer_size = FakeGetTensorBufferSize;
    runtime_context_.get_tensor_buffer_tensor_type =
        FakeGetTensorBufferTensorType;
    runtime_context_.get_tensor_buffer_host_memory =
        FakeGetTensorBufferHostMemory;
    runtime_context_.get_tensor_buffer_custom_tensor_buffer_handle =
        FakeGetTensorBufferCustomHandle;
    auto device_context =
        LiteRtDispatchDeviceContextT::Create(&runtime_context_);
    ASSERT_TRUE(device_context.HasValue());
    device_context_ = std::move(*device_context);
    auto context = AmlogicDispatchLogicTestPeer::MakeBare(*device_context_,
                                                          /*num_inputs=*/2,
                                                          /*num_outputs=*/2);
    ASSERT_TRUE(context.HasValue());
    context_ = std::move(*context);
  }

  LiteRtRuntimeContext runtime_context_{};
  LiteRtDispatchDeviceContextT::Ptr device_context_;
  LiteRtDispatchInvocationContextT::Ptr context_;
};

LiteRtRankedTensorType MakeF32Dim4TensorType() {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 4;
  return tensor_type;
}

void ExpectHostMemoryRequirements(size_t tensor_bytes) {
  ASSERT_EQ(g_fake_requirements_types.size(), 1u);
  EXPECT_EQ(g_fake_requirements_types.front(), kLiteRtTensorBufferTypeHostMemory);
  EXPECT_EQ(g_fake_requirements_buffer_size, tensor_bytes);
  EXPECT_EQ(g_fake_requirements_num_types, 1);
  EXPECT_EQ(g_fake_requirements_num_strides, 0);
  EXPECT_EQ(g_fake_requirements_strides, nullptr);
}

TEST_F(AmlInvocationRequirementsTest, InputRequirementsExposeHostMemoryOnly) {
  // Bare contexts have no NNSDK runtime, so DMA bind symbols are unavailable
  // and requirements stay HostMemory-only.
  auto requirements = context_->GetInputRequirements(/*input_index=*/0,
                                                     MakeF32Dim4TensorType());
  ASSERT_TRUE(requirements.HasValue());
  ExpectHostMemoryRequirements(/*tensor_bytes=*/16);  // f32 x {4}
}

int FakeDmaBindOk(void*, amlnn_dma_memory*, amlnn_dma_config*) {
  return AMLNN_SUCCESS;
}

int FakeDmaUnbindOk(void*) { return AMLNN_SUCCESS; }

std::shared_ptr<AdlaRuntime> MakeFakeDmaRuntime() {
  auto runtime = std::make_shared<AdlaRuntime>();
  runtime->aml_nn.qcontext = reinterpret_cast<void*>(0x1);
  runtime->aml_nn.nnsdk2_func_ptr.bind_dma_mem = FakeDmaBindOk;
  runtime->aml_nn.nnsdk2_func_ptr.unbind_dma_mem = FakeDmaUnbindOk;
  runtime->subgraph_num = 1;
  return runtime;
}

void ExpectDmaThenHostMemoryRequirements(size_t tensor_bytes) {
  ASSERT_EQ(g_fake_requirements_types.size(), 2u);
  EXPECT_EQ(g_fake_requirements_types[0], kAmlogicDmaTensorBufferType);
  EXPECT_EQ(g_fake_requirements_types[1], kLiteRtTensorBufferTypeHostMemory);
  EXPECT_EQ(g_fake_requirements_buffer_size, AmlogicDmaPageAlign(tensor_bytes));
  EXPECT_EQ(g_fake_requirements_num_types, 2);
  EXPECT_EQ(g_fake_requirements_num_strides, 0);
  EXPECT_EQ(g_fake_requirements_strides, nullptr);
}

TEST_F(AmlInvocationRequirementsTest,
       InputRequirementsPutDmaFirstWhenBindSymbolsAvailable) {
  AmlogicDispatchLogicTestPeer::SetRuntime(*context_, MakeFakeDmaRuntime());
  auto requirements = context_->GetInputRequirements(/*input_index=*/0,
                                                     MakeF32Dim4TensorType());
  ASSERT_TRUE(requirements.HasValue());
  ExpectDmaThenHostMemoryRequirements(/*tensor_bytes=*/16);
}

TEST_F(AmlInvocationRequirementsTest,
       OutputRequirementsPutDmaFirstWhenBindSymbolsAvailable) {
  AmlogicDispatchLogicTestPeer::SetRuntime(*context_, MakeFakeDmaRuntime());
  auto requirements = context_->GetOutputRequirements(/*output_index=*/1,
                                                      MakeF32Dim4TensorType());
  ASSERT_TRUE(requirements.HasValue());
  ExpectDmaThenHostMemoryRequirements(/*tensor_bytes=*/16);
}

TEST(AmlDmaSymbolTest, BindSymbolsRequireBindAndUnbindOnly) {
  EXPECT_FALSE(aml_nnsdk::DmaBufBindSymbolsAvailable(nullptr));
  aml_nnsdk::AML_NN aml_nn;
  EXPECT_FALSE(aml_nnsdk::DmaBufBindSymbolsAvailable(&aml_nn));
  aml_nn.nnsdk2_func_ptr.bind_dma_mem =
      reinterpret_cast<aml_nnsdk::amlnn_bind_dma_mem_func>(0x1);
  EXPECT_FALSE(aml_nnsdk::DmaBufBindSymbolsAvailable(&aml_nn));
  aml_nn.nnsdk2_func_ptr.unbind_dma_mem =
      reinterpret_cast<aml_nnsdk::amlnn_unbind_dma_mem_func>(0x1);
  EXPECT_TRUE(aml_nnsdk::DmaBufBindSymbolsAvailable(&aml_nn));
  EXPECT_FALSE(aml_nnsdk::DmaSymbolsAvailable(&aml_nn));
}

TEST_F(AmlInvocationRequirementsTest, OutputRequirementsMatchInputShape) {
  auto requirements = context_->GetOutputRequirements(/*output_index=*/1,
                                                      MakeF32Dim4TensorType());
  ASSERT_TRUE(requirements.HasValue());
  ExpectHostMemoryRequirements(/*tensor_bytes=*/16);
}

TEST_F(AmlInvocationRequirementsTest, RejectsStridedTensorType) {
  LiteRtRankedTensorType strided = MakeF32Dim4TensorType();
  strided.layout.has_strides = 1;

  auto input = context_->GetInputRequirements(/*input_index=*/0, strided);
  ASSERT_FALSE(input.HasValue());
  EXPECT_EQ(input.Error().Status(), kLiteRtStatusErrorRuntimeFailure);

  auto output = context_->GetOutputRequirements(/*output_index=*/0, strided);
  ASSERT_FALSE(output.HasValue());
  EXPECT_EQ(output.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
}

TEST_F(AmlInvocationRequirementsTest, RequiresRequirementsFactory) {
  LiteRtRuntimeContext bare_context{};
  bare_context.get_tensor_buffer_type = FakeGetTensorBufferType;
  bare_context.get_tensor_buffer_size = FakeGetTensorBufferSize;
  bare_context.get_tensor_buffer_tensor_type = FakeGetTensorBufferTensorType;
  bare_context.get_tensor_buffer_host_memory = FakeGetTensorBufferHostMemory;
  // create_tensor_buffer_requirements stays null.
  auto device_context = LiteRtDispatchDeviceContextT::Create(&bare_context);
  ASSERT_TRUE(device_context.HasValue());
  LiteRtDispatchDeviceContextT::Ptr device_context_ptr =
      std::move(*device_context);
  auto context = AmlogicDispatchLogicTestPeer::MakeBare(*device_context_ptr,
                                                        /*num_inputs=*/1,
                                                        /*num_outputs=*/1);
  ASSERT_TRUE(context.HasValue());
  LiteRtDispatchInvocationContextT::Ptr context_ptr = std::move(*context);

  auto requirements = context_ptr->GetInputRequirements(
      /*input_index=*/0, MakeF32Dim4TensorType());
  ASSERT_FALSE(requirements.HasValue());
  EXPECT_EQ(requirements.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

// ---------------------------------------------------------------------------
// DMA execute: fake NNSDK bind/unbind/run, no libnnsdk.so
// ---------------------------------------------------------------------------

int g_fake_bind_calls = 0;
int g_fake_unbind_calls = 0;
int g_fake_run_calls = 0;
int g_fake_bind_fail_on_call = 0;
bool g_fake_unbind_fail = false;
bool g_fake_run_fail = false;

void ResetFakeDmaExecute() {
  g_fake_bind_calls = 0;
  g_fake_unbind_calls = 0;
  g_fake_run_calls = 0;
  g_fake_bind_fail_on_call = 0;
  g_fake_unbind_fail = false;
  g_fake_run_fail = false;
}

int FakeDmaBindTracked(void*, amlnn_dma_memory* dma_memory,
                       amlnn_dma_config* dma_config) {
  ++g_fake_bind_calls;
  if (dma_memory == nullptr || dma_config == nullptr || dma_memory->fd < 0) {
    return AMLNN_ERR_PARAM_INVALID;
  }
  if (g_fake_bind_fail_on_call > 0 &&
      g_fake_bind_calls == g_fake_bind_fail_on_call) {
    return AMLNN_ERR_FAIL;
  }
  return AMLNN_SUCCESS;
}

int FakeDmaUnbindTracked(void*) {
  ++g_fake_unbind_calls;
  return g_fake_unbind_fail ? AMLNN_ERR_FAIL : AMLNN_SUCCESS;
}

int FakeDmaRunTracked(void*, amlnn_run_config*) {
  ++g_fake_run_calls;
  return g_fake_run_fail ? AMLNN_ERR_FAIL : AMLNN_SUCCESS;
}

class AmlDmaExecuteTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetFakeTensorBuffer();
    ResetFakeDmaExecute();
    runtime_context_.get_tensor_buffer_type = FakeGetTensorBufferType;
    runtime_context_.get_tensor_buffer_size = FakeGetTensorBufferSize;
    runtime_context_.get_tensor_buffer_tensor_type =
        FakeGetTensorBufferTensorType;
    runtime_context_.get_tensor_buffer_host_memory =
        FakeGetTensorBufferHostMemory;
    runtime_context_.get_tensor_buffer_custom_tensor_buffer_handle =
        FakeGetTensorBufferCustomHandle;

    LiteRtInterface raw_handlers = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(
                  kLiteRtInterfaceCustomTensorBufferHandlers,
                  LiteRtApiVersion{1, 0, 0}, &raw_handlers),
              kLiteRtStatusOk);
    handlers_ =
        static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
    ASSERT_NE(handlers_, nullptr);

    LiteRtRankedTensorType tensor_type = MakeF32Dim4TensorType();
    if (handlers_->create_func(nullptr, nullptr, &tensor_type,
                               kAmlogicDmaTensorBufferType, /*bytes=*/16,
                               /*packed_bytes=*/16, &input_info_) !=
            kLiteRtStatusOk ||
        handlers_->create_func(nullptr, nullptr, &tensor_type,
                               kAmlogicDmaTensorBufferType, /*bytes=*/16,
                               /*packed_bytes=*/16, &output_info_) !=
            kLiteRtStatusOk) {
      DestroyCreatedBuffers();
      GTEST_SKIP() << "DMA heap allocation is unavailable on this host";
    }

    input_token_ = 1;
    output_token_ = 2;
    auto* input_dma =
        GetAmlogicDmaTensorBuffer(input_info_->memory_handle);
    auto* output_dma =
        GetAmlogicDmaTensorBuffer(output_info_->memory_handle);
    ASSERT_NE(input_dma, nullptr);
    ASSERT_NE(output_dma, nullptr);
    g_fake_buffers[reinterpret_cast<LiteRtTensorBuffer>(&input_token_)] = {
        kAmlogicDmaTensorBufferType, input_dma->size, input_dma};
    g_fake_buffers[reinterpret_cast<LiteRtTensorBuffer>(&output_token_)] = {
        kAmlogicDmaTensorBufferType, output_dma->size, output_dma};

    auto device_context =
        LiteRtDispatchDeviceContextT::Create(&runtime_context_);
    ASSERT_TRUE(device_context.HasValue());
    device_context_ = std::move(*device_context);

    auto input_handle = device_context_->RegisterTensorBuffer(
        reinterpret_cast<LiteRtTensorBuffer>(&input_token_));
    auto output_handle = device_context_->RegisterTensorBuffer(
        reinterpret_cast<LiteRtTensorBuffer>(&output_token_));
    ASSERT_TRUE(input_handle.HasValue());
    ASSERT_TRUE(output_handle.HasValue());

    auto context = AmlogicDispatchLogicTestPeer::MakeBare(*device_context_,
                                                          /*num_inputs=*/1,
                                                          /*num_outputs=*/1);
    ASSERT_TRUE(context.HasValue());
    context_ = std::move(*context);

    runtime_ = std::make_shared<AdlaRuntime>();
    runtime_->aml_nn.qcontext = reinterpret_cast<void*>(0x1);
    runtime_->aml_nn.nnsdk2_func_ptr.bind_dma_mem = FakeDmaBindTracked;
    runtime_->aml_nn.nnsdk2_func_ptr.unbind_dma_mem = FakeDmaUnbindTracked;
    runtime_->aml_nn.nnsdk2_func_ptr.run = FakeDmaRunTracked;
    AmlogicDispatchLogicTestPeer::SetRuntime(*context_, runtime_);
    AmlogicDispatchLogicTestPeer::SetIoAndHandles(
        *context_, {input_handle.Value()}, {output_handle.Value()});
  }

  void TearDown() override { DestroyCreatedBuffers(); }

  void DestroyCreatedBuffers() {
    if (handlers_ == nullptr) {
      return;
    }
    if (input_info_ != nullptr) {
      handlers_->destroy_func(input_info_);
      input_info_ = nullptr;
    }
    if (output_info_ != nullptr) {
      handlers_->destroy_func(output_info_);
      output_info_ = nullptr;
    }
  }

  LiteRtRuntimeContext runtime_context_{};
  const LiteRtCustomTensorBufferHandlersDef_V1* handlers_ = nullptr;
  HwMemoryInfoPtr input_info_ = nullptr;
  HwMemoryInfoPtr output_info_ = nullptr;
  int input_token_ = 0;
  int output_token_ = 0;
  LiteRtDispatchDeviceContextT::Ptr device_context_;
  LiteRtDispatchInvocationContextT::Ptr context_;
  std::shared_ptr<AdlaRuntime> runtime_;
};

TEST_F(AmlDmaExecuteTest, SuccessBindsRunsAndUnbinds) {
  auto status = context_->Execute();
  ASSERT_TRUE(status.HasValue());
  EXPECT_EQ(g_fake_bind_calls, 2);
  EXPECT_EQ(g_fake_run_calls, 1);
  EXPECT_EQ(g_fake_unbind_calls, 1);
}

TEST_F(AmlDmaExecuteTest, BindFailureReturnsErrorAndUnbinds) {
  g_fake_bind_fail_on_call = 1;
  auto status = context_->Execute();
  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_STREQ(status.Error().Message().c_str(), "amlnn_bind_dma_mem fail");
  EXPECT_EQ(g_fake_bind_calls, 1);
  EXPECT_EQ(g_fake_run_calls, 0);
  EXPECT_EQ(g_fake_unbind_calls, 1);
}

TEST_F(AmlDmaExecuteTest, UnbindFailureReturnsError) {
  g_fake_unbind_fail = true;
  auto status = context_->Execute();
  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_STREQ(status.Error().Message().c_str(), "amlnn_unbind_dma_mem fail");
  EXPECT_EQ(g_fake_bind_calls, 2);
  EXPECT_EQ(g_fake_run_calls, 1);
  EXPECT_EQ(g_fake_unbind_calls, 1);
}

TEST_F(AmlDmaExecuteTest, BindAndUnbindFailureReturnsUnbindError) {
  g_fake_bind_fail_on_call = 1;
  g_fake_unbind_fail = true;
  auto status = context_->Execute();
  ASSERT_FALSE(status.HasValue());
  EXPECT_EQ(status.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_STREQ(status.Error().Message().c_str(), "amlnn_unbind_dma_mem fail");
  EXPECT_EQ(g_fake_bind_calls, 1);
  EXPECT_EQ(g_fake_unbind_calls, 1);
}

// ---------------------------------------------------------------------------
// C-API smoke tests over the V1 dispatch interface (all exercised paths stay
// NNSDK-free)
// ---------------------------------------------------------------------------

class AmlogicDispatchApiSmokeTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetFakeTensorBuffer();
    ResetFakeRequirements();
    runtime_context_.create_tensor_buffer_requirements =
        FakeCreateTensorBufferRequirements;
    runtime_context_.get_tensor_buffer_type = FakeGetTensorBufferType;
    runtime_context_.get_tensor_buffer_size = FakeGetTensorBufferSize;
    runtime_context_.get_tensor_buffer_tensor_type =
        FakeGetTensorBufferTensorType;
    runtime_context_.get_tensor_buffer_host_memory =
        FakeGetTensorBufferHostMemory;
    runtime_context_.get_tensor_buffer_custom_tensor_buffer_handle =
        FakeGetTensorBufferCustomHandle;
    // initialize() requires these two to be present even when the caller
    // passes a null environment; they are not invoked in that case.
    runtime_context_.get_environment_options = FakeGetEnvironmentOptions;
    runtime_context_.get_environment_options_value =
        FakeGetEnvironmentOptionsValue;

    LiteRtInterface raw = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           LiteRtApiVersion{1, 0, 0}, &raw),
              kLiteRtStatusOk);
    api_ = reinterpret_cast<const LiteRtDispatchInterface_V1*>(raw);
    ASSERT_NE(api_, nullptr);
  }

  LiteRtRuntimeContext runtime_context_{};
  const LiteRtDispatchInterface_V1* api_ = nullptr;
};

TEST_F(AmlogicDispatchApiSmokeTest, QueryInterfaceGuards) {
  EXPECT_EQ(
      LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic, {1, 0, 0}, nullptr),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(api_, 1, 0));

  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(
                kLiteRtInterfaceCustomTensorBufferHandlers,
                LiteRtApiVersion{1, 0, 0}, &raw_handlers),
            kLiteRtStatusOk);
  const auto* handlers =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  ASSERT_NE(handlers, nullptr);
  EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(handlers, 1, 0));
  EXPECT_EQ(handlers->num_supported_buffer_types, 1u);
  EXPECT_EQ(handlers->supported_buffer_types[0], kAmlogicDmaTensorBufferType);
  EXPECT_NE(handlers->create_func, nullptr);
  EXPECT_NE(handlers->destroy_func, nullptr);
  EXPECT_NE(handlers->lock_func, nullptr);
  EXPECT_NE(handlers->unlock_func, nullptr);
  EXPECT_NE(handlers->clear_func, nullptr);
  EXPECT_EQ(handlers->import_func, nullptr);
}

TEST(AmlDmaHandlerTest, CreateLockUnlockDestroy) {
  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(LiteRtDispatchQueryInterface(
                kLiteRtInterfaceCustomTensorBufferHandlers,
                LiteRtApiVersion{1, 0, 0}, &raw_handlers),
            kLiteRtStatusOk);
  const auto* handlers =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  ASSERT_NE(handlers, nullptr);

  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 4;

  HwMemoryInfoPtr hw_memory_info = nullptr;
  const LiteRtStatus create_status = handlers->create_func(
      nullptr, nullptr, &tensor_type, kAmlogicDmaTensorBufferType,
      /*bytes=*/16, /*packed_bytes=*/16, &hw_memory_info);
  if (create_status != kLiteRtStatusOk) {
    GTEST_SKIP() << "DMA heap allocation is unavailable on this host";
  }
  ASSERT_NE(hw_memory_info, nullptr);

  void* host_ptr = nullptr;
  ASSERT_EQ(handlers->lock_func(hw_memory_info, kLiteRtTensorBufferLockModeWrite,
                                &host_ptr),
            kLiteRtStatusOk);
  ASSERT_NE(host_ptr, nullptr);
  static_cast<uint8_t*>(host_ptr)[0] = 0x5a;
  ASSERT_EQ(handlers->unlock_func(hw_memory_info), kLiteRtStatusOk);

  ASSERT_EQ(handlers->lock_func(hw_memory_info, kLiteRtTensorBufferLockModeRead,
                                &host_ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(static_cast<uint8_t*>(host_ptr)[0], 0x5a);
  ASSERT_EQ(handlers->unlock_func(hw_memory_info), kLiteRtStatusOk);

  ASSERT_EQ(handlers->clear_func(hw_memory_info), kLiteRtStatusOk);
  ASSERT_EQ(handlers->lock_func(hw_memory_info, kLiteRtTensorBufferLockModeRead,
                                &host_ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(static_cast<uint8_t*>(host_ptr)[0], 0);
  ASSERT_EQ(handlers->unlock_func(hw_memory_info), kLiteRtStatusOk);
  ASSERT_EQ(handlers->destroy_func(hw_memory_info), kLiteRtStatusOk);
}

TEST_F(AmlogicDispatchApiSmokeTest, InitializeRequiresRuntimeContext) {
  // The dispatch DSO receives all runtime services through
  // LiteRtRuntimeContext, so a null context is invalid. (The former
  // dispatch_api_amlogic_test.cc wrongly expected kLiteRtStatusOk here.)
  EXPECT_EQ(api_->initialize(nullptr, nullptr, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(AmlogicDispatchApiSmokeTest, InitializeSetsIdentity) {
  ASSERT_EQ(api_->initialize(&runtime_context_, nullptr, nullptr),
            kLiteRtStatusOk);

  const char* vendor_id = nullptr;
  ASSERT_EQ(api_->get_vendor_id(&vendor_id), kLiteRtStatusOk);
  EXPECT_STREQ(vendor_id, "amlogic");

  const char* build_id = nullptr;
  ASSERT_EQ(api_->get_build_id(&build_id), kLiteRtStatusOk);
  ASSERT_NE(build_id, nullptr);
  EXPECT_NE(build_id[0], '\0');

  int capabilities = 0;
  ASSERT_EQ(api_->get_capabilities(&capabilities), kLiteRtStatusOk);
  EXPECT_NE(capabilities & kLiteRtDispatchCapabilitiesBasic, 0);
}

TEST_F(AmlogicDispatchApiSmokeTest, RuntimeCompatibilityVersionMatrix) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  // Older LiteRT runtimes must stay compatible (backward compatibility).
  EXPECT_EQ(api_->check_runtime_compatibility(
                {kApiVersion.major, kApiVersion.minor, kApiVersion.patch - 1},
                nullptr, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(api_->check_runtime_compatibility(
                {kApiVersion.major, kApiVersion.minor - 1, kApiVersion.patch},
                nullptr, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(api_->check_runtime_compatibility(
                {kApiVersion.major - 1, kApiVersion.minor, kApiVersion.patch},
                nullptr, nullptr),
            kLiteRtStatusOk);

  // Forward versions must be rejected (no forward compatibility).
  EXPECT_EQ(api_->check_runtime_compatibility(
                {kApiVersion.major, kApiVersion.minor, kApiVersion.patch + 1},
                nullptr, nullptr),
            kLiteRtStatusErrorUnsupportedRuntimeVersion);
  EXPECT_EQ(api_->check_runtime_compatibility(
                {kApiVersion.major, kApiVersion.minor + 1, kApiVersion.patch},
                nullptr, nullptr),
            kLiteRtStatusErrorUnsupportedRuntimeVersion);
  EXPECT_EQ(api_->check_runtime_compatibility(
                {kApiVersion.major + 1, kApiVersion.minor, kApiVersion.patch},
                nullptr, nullptr),
            kLiteRtStatusErrorUnsupportedRuntimeVersion);
}

TEST_F(AmlogicDispatchApiSmokeTest,
       DeviceContextCreateAndEmptyBytecodeRejected) {
  LiteRtDispatchDeviceContext device_context = nullptr;
  ASSERT_EQ(
      api_->device_context_create(&runtime_context_, nullptr, &device_context),
      kLiteRtStatusOk);
  ASSERT_NE(device_context, nullptr);

  LiteRtMemBuffer bytecode{};
  LiteRtDispatchInvocationContext invocation = nullptr;
  EXPECT_EQ(
      api_->invocation_context_create(
          &runtime_context_, device_context,
          kLiteRtDispatchExecutableTypeMlModel, &bytecode, "aml_partition_0",
          /*num_inputs=*/1, /*num_outputs=*/1, &invocation),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(invocation, nullptr);

  EXPECT_EQ(api_->device_context_destroy(device_context), kLiteRtStatusOk);
}

}  // namespace
