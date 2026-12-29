// Copyright 2025 Google LLC.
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

#include "weight_loader/external_weight_loader_litert.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <algorithm>
#endif  // defined(__linux__)

#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#if defined(__linux__)
#include "absl/strings/numbers.h"  // from @com_google_absl
#endif  // defined(__linux__)
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers  // IWYU pragma: keep
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_tensor_buffer_registry.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/internal/scoped_file.h"
#include "litert/cc/internal/scoped_weight_source.h"
#include "weight_loader/weight_file_range.h"
#include "tflite/schema/schema_generated.h"

namespace weight_loader {
namespace {

using litert::ScopedFile;
using litert::ScopedWeightSection;
using litert::ScopedWeightSource;

constexpr uint32_t kExternalBufferId = 1;
constexpr uint32_t kDuplicateExternalBufferId = 2;
constexpr uint32_t kGroupId = 1;

// Vector tensor for testing.
constexpr uint32_t kTensorElementCount = 8;
constexpr uint64_t kSliceOffset = 0;
constexpr uint64_t kSliceLengthBytes = kTensorElementCount;

struct FakeMetalMemoryInfo : HwMemoryInfo {
  explicit FakeMetalMemoryInfo(size_t size) : storage(size) {
    memory_handle = storage.data();
    raw_handle = storage.data();
  }

  std::vector<uint8_t> storage;
};

LiteRtStatus CreateFakeMetalMemory(LiteRtGpuDeviceId device_id,
                                   LiteRtGpuQueueId queue_id,
                                   const LiteRtRankedTensorType* tensor_type,
                                   LiteRtTensorBufferType buffer_type,
                                   size_t bytes, size_t packed_bytes,
                                   HwMemoryInfoPtr* hw_memory_info) {
  (void)device_id;
  (void)queue_id;
  (void)bytes;
  if (tensor_type == nullptr || hw_memory_info == nullptr ||
      buffer_type != kLiteRtTensorBufferTypeMetalBufferPacked) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *hw_memory_info = new FakeMetalMemoryInfo(packed_bytes);
  return kLiteRtStatusOk;
}

LiteRtStatus DestroyFakeMetalMemory(HwMemoryInfoPtr hw_memory_info) {
  delete static_cast<FakeMetalMemoryInfo*>(hw_memory_info);
  return kLiteRtStatusOk;
}

LiteRtStatus LockFakeMetalMemory(HwMemoryInfoPtr hw_memory_info,
                                 LiteRtTensorBufferLockMode mode,
                                 void** host_memory_ptr) {
  (void)mode;
  if (hw_memory_info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *host_memory_ptr =
      static_cast<FakeMetalMemoryInfo*>(hw_memory_info)->storage.data();
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockFakeMetalMemory(HwMemoryInfoPtr hw_memory_info) {
  return hw_memory_info == nullptr ? kLiteRtStatusErrorInvalidArgument
                                   : kLiteRtStatusOk;
}

struct ModelBuffer {
  std::vector<uint8_t> data;

  const tflite::Model* model() const { return tflite::GetModel(data.data()); }
};

// Builds a TfLite model. The model contains a single subgraph with one UINT8
// tensor. This tensor is linked to an external buffer with `kExternalBufferId`
// and belongs to an external buffer group identified by `group_name` and
// `kGroupId`.
ModelBuffer BuildModel(absl::string_view group_name) {
  flatbuffers::FlatBufferBuilder builder;

  const std::vector<int32_t> tensor_shape = {
      static_cast<int32_t>(kTensorElementCount)};
  auto tensor = tflite::CreateTensor(
      builder, builder.CreateVector(tensor_shape), tflite::TensorType_UINT8,
      /*buffer=*/0, builder.CreateString("external_tensor"),
      /*quantization=*/0,
      /*is_variable=*/false,
      /*sparsity=*/0,
      /*shape_signature=*/0,
      /*has_rank=*/false,
      /*variant_tensors=*/0, kExternalBufferId);

  auto tensors_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Tensor>>{tensor});
  auto empty_int_vec = builder.CreateVector<int32_t>(std::vector<int32_t>{});
  auto empty_op_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Operator>>{});

  auto subgraph =
      tflite::CreateSubGraph(builder, tensors_vec, empty_int_vec, empty_int_vec,
                             empty_op_vec, builder.CreateString("main"));
  auto subgraphs_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::SubGraph>>{subgraph});

  auto buffer = tflite::CreateBuffer(builder);
  auto buffers_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Buffer>>{buffer});

  // Group id 0 is reserved by the runtime; insert a dummy entry at slot 0 so
  // the real external buffer (group 1) resolves correctly during parsing.
  auto placeholder_group = tflite::CreateExternalBufferGroupDirect(builder, "");
  auto group = tflite::CreateExternalBufferGroupDirect(
      builder, std::string(group_name).c_str());
  auto groups_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>>{
          placeholder_group, group});

  auto ext_buffer = tflite::CreateExternalBuffer(
      builder, kExternalBufferId, kGroupId, kSliceOffset, kSliceLengthBytes,
      builder.CreateString(""));
  auto ext_buffers_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::ExternalBuffer>>{ext_buffer});

  auto model =
      tflite::CreateModel(builder, /*version=*/3,
                          /*operator_codes=*/0, subgraphs_vec,
                          builder.CreateString("test_model"), buffers_vec,
                          /*metadata_buffer=*/0, /*metadata=*/0,
                          /*signature_defs=*/0, groups_vec, ext_buffers_vec);
  tflite::FinishModelBuffer(builder, model);

  ModelBuffer result;
  result.data.assign(builder.GetBufferPointer(),
                     builder.GetBufferPointer() + builder.GetSize());
  return result;
}

ModelBuffer BuildModelWithTwoExternalBuffers(absl::string_view group_name,
                                             uint64_t offset_0,
                                             uint64_t length_0,
                                             uint64_t offset_1,
                                             uint64_t length_1) {
  flatbuffers::FlatBufferBuilder builder;

  const std::vector<int32_t> shape_0 = {static_cast<int32_t>(length_0)};
  const std::vector<int32_t> shape_1 = {static_cast<int32_t>(length_1)};
  auto tensor_0 = tflite::CreateTensor(
      builder, builder.CreateVector(shape_0), tflite::TensorType_UINT8,
      /*buffer=*/0, builder.CreateString("external_tensor_0"),
      /*quantization=*/0,
      /*is_variable=*/false,
      /*sparsity=*/0,
      /*shape_signature=*/0,
      /*has_rank=*/false,
      /*variant_tensors=*/0, kExternalBufferId);
  auto tensor_1 = tflite::CreateTensor(
      builder, builder.CreateVector(shape_1), tflite::TensorType_UINT8,
      /*buffer=*/0, builder.CreateString("external_tensor_1"),
      /*quantization=*/0,
      /*is_variable=*/false,
      /*sparsity=*/0,
      /*shape_signature=*/0,
      /*has_rank=*/false,
      /*variant_tensors=*/0, kDuplicateExternalBufferId);

  auto tensors_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Tensor>>{tensor_0, tensor_1});
  auto empty_int_vec = builder.CreateVector<int32_t>(std::vector<int32_t>{});
  auto empty_op_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Operator>>{});

  auto subgraph =
      tflite::CreateSubGraph(builder, tensors_vec, empty_int_vec, empty_int_vec,
                             empty_op_vec, builder.CreateString("main"));
  auto subgraphs_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::SubGraph>>{subgraph});

  auto buffer = tflite::CreateBuffer(builder);
  auto buffers_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Buffer>>{buffer});

  auto placeholder_group = tflite::CreateExternalBufferGroupDirect(builder, "");
  auto group = tflite::CreateExternalBufferGroupDirect(
      builder, std::string(group_name).c_str());
  auto groups_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>>{
          placeholder_group, group});

  auto ext_buffer_0 = tflite::CreateExternalBuffer(builder, kExternalBufferId,
                                                   kGroupId, offset_0, length_0,
                                                   builder.CreateString(""));
  auto ext_buffer_1 = tflite::CreateExternalBuffer(
      builder, kDuplicateExternalBufferId, kGroupId, offset_1, length_1,
      builder.CreateString(""));
  auto ext_buffers_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::ExternalBuffer>>{ext_buffer_0,
                                                               ext_buffer_1});

  auto model =
      tflite::CreateModel(builder, /*version=*/3,
                          /*operator_codes=*/0, subgraphs_vec,
                          builder.CreateString("test_model"), buffers_vec,
                          /*metadata_buffer=*/0, /*metadata=*/0,
                          /*signature_defs=*/0, groups_vec, ext_buffers_vec);
  tflite::FinishModelBuffer(builder, model);

  ModelBuffer result;
  result.data.assign(builder.GetBufferPointer(),
                     builder.GetBufferPointer() + builder.GetSize());
  return result;
}

ModelBuffer BuildModelWithDuplicateExternalBuffers(
    absl::string_view group_name, uint64_t second_offset = kSliceOffset) {
  return BuildModelWithTwoExternalBuffers(group_name, kSliceOffset,
                                          kSliceLengthBytes, second_offset,
                                          kSliceLengthBytes);
}

ModelBuffer BuildModelWithoutExternalWeights() {
  flatbuffers::FlatBufferBuilder builder;

  const std::vector<int32_t> tensor_shape = {
      static_cast<int32_t>(kTensorElementCount)};
  auto tensor = tflite::CreateTensor(
      builder, builder.CreateVector(tensor_shape), tflite::TensorType_UINT8,
      /*buffer=*/0, builder.CreateString("inline_tensor"),
      /*quantization=*/0,
      /*is_variable=*/false,
      /*sparsity=*/0,
      /*shape_signature=*/0,
      /*has_rank=*/false,
      /*variant_tensors=*/0, /*external_buffer=*/0);

  auto tensors_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Tensor>>{tensor});
  auto empty_int_vec = builder.CreateVector<int32_t>(std::vector<int32_t>{});
  auto empty_op_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Operator>>{});

  auto subgraph =
      tflite::CreateSubGraph(builder, tensors_vec, empty_int_vec, empty_int_vec,
                             empty_op_vec, builder.CreateString("main"));
  auto subgraphs_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::SubGraph>>{subgraph});

  auto buffer = tflite::CreateBuffer(builder);
  auto buffers_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<tflite::Buffer>>{buffer});

  auto model = tflite::CreateModel(
      builder, /*version=*/3,
      /*operator_codes=*/0, subgraphs_vec, builder.CreateString("test_model"),
      buffers_vec, /*metadata_buffer=*/0, /*metadata=*/0,
      /*signature_defs=*/0, /*external_buffer_groups=*/0,
      /*external_buffers=*/0);
  tflite::FinishModelBuffer(builder, model);

  ModelBuffer result;
  result.data.assign(builder.GetBufferPointer(),
                     builder.GetBufferPointer() + builder.GetSize());
  return result;
}

std::string WriteWeightsFile(absl::string_view filename,
                             std::string_view payload) {
  std::string path =
      std::string(::testing::TempDir()) + "/" + std::string(filename);
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  EXPECT_TRUE(file.is_open());
  file.write(payload.data(), payload.size());
  file.close();
  return path;
}

std::vector<uint8_t> ExpectedSlice(std::string_view payload) {
  return std::vector<uint8_t>(
      payload.begin() + kSliceOffset,
      payload.begin() + kSliceOffset + kSliceLengthBytes);
}

void ExpectHostBufferEquals(const WeightAccess* access,
                            absl::Span<const uint8_t> expected) {
  ASSERT_NE(access, nullptr);
  const auto host_buffer = access->GetHostBuffer();
  void* host_mem_addr;
  ASSERT_EQ(LrtGetRuntimeContext()->lock_tensor_buffer(
                host_buffer, &host_mem_addr, kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  auto actual = absl::MakeSpan(static_cast<const uint8_t*>(host_mem_addr),
                               expected.size());
  EXPECT_EQ(actual, expected);
  ASSERT_EQ(LrtGetRuntimeContext()->unlock_tensor_buffer(host_buffer),
            kLiteRtStatusOk);
}

void ExpectDeviceBufferEquals(const WeightAccess* access,
                              LiteRtTensorBufferType expected_buffer_type,
                              absl::Span<const uint8_t> expected) {
  ASSERT_NE(access, nullptr);
  const auto device_buffer = access->GetDeviceBuffer();
  ASSERT_NE(device_buffer, nullptr);
  LiteRtTensorBufferType buffer_type;
  ASSERT_EQ(LrtGetRuntimeContext()->get_tensor_buffer_type(device_buffer,
                                                           &buffer_type),
            kLiteRtStatusOk);
  EXPECT_EQ(buffer_type, expected_buffer_type);

  void* device_mem_addr;
  ASSERT_EQ(
      LrtGetRuntimeContext()->lock_tensor_buffer(
          device_buffer, &device_mem_addr, kLiteRtTensorBufferLockModeRead),
      kLiteRtStatusOk);
  auto actual = absl::MakeSpan(static_cast<const uint8_t*>(device_mem_addr),
                               expected.size());
  EXPECT_EQ(actual, expected);
  ASSERT_EQ(LrtGetRuntimeContext()->unlock_tensor_buffer(device_buffer),
            kLiteRtStatusOk);
}

LiteRtEnvironment CreateEnvironmentWithFakeMetalBufferHandlers() {
  std::array<LiteRtEnvOption, 0> environment_options = {};
  LiteRtEnvironment env = nullptr;
  EXPECT_EQ(LiteRtCreateEnvironment(environment_options.size(),
                                    environment_options.data(), &env),
            kLiteRtStatusOk);
  EXPECT_EQ(
      LiteRtRegisterTensorBufferHandlers(
          env, kLiteRtTensorBufferTypeMetalBufferPacked, CreateFakeMetalMemory,
          DestroyFakeMetalMemory, LockFakeMetalMemory, UnlockFakeMetalMemory,
          /*clear_func=*/nullptr, /*import_func=*/nullptr,
          kLiteRtEnvOptionTagNull, kLiteRtEnvOptionTagNull),
      kLiteRtStatusOk);
  return env;
}

const WeightInfo& GetSingleWeightInfo(const WeightLoader& loader) {
  auto infos = loader.GetWeightInfo();
  EXPECT_EQ(infos.size(), 1);
  return infos[0];
}

void ExpectWeightInfo(const WeightInfo& info) {
  EXPECT_EQ(info.external_buffer_id, kExternalBufferId);
  ASSERT_NE(info.packing, nullptr);
  EXPECT_STREQ(info.packing, "");
}

void ExpectHostBufferMetadata(const WeightAccess* access) {
  ASSERT_NE(access, nullptr);
  LiteRtTensorBuffer host_buffer = access->GetHostBuffer();

  LiteRtRankedTensorType tensor_type;
  ASSERT_EQ(LrtGetRuntimeContext()->get_tensor_buffer_tensor_type(host_buffer,
                                                                  &tensor_type),
            kLiteRtStatusOk);

  ASSERT_EQ(tensor_type.element_type, kLiteRtElementTypeUInt8);

  LiteRtLayout layout = tensor_type.layout;
  ASSERT_EQ(layout.rank, 1);
  ASSERT_EQ(layout.dimensions[0], kTensorElementCount);

  size_t packed_size;
  ASSERT_EQ(LrtGetRuntimeContext()->get_tensor_buffer_packed_size(host_buffer,
                                                                  &packed_size),
            kLiteRtStatusOk);
  EXPECT_EQ(packed_size, kSliceLengthBytes);
}

TEST(ExternalWeightLoaderTest, LoadsWeightsFromFilesystemPath) {
  constexpr absl::string_view kGroupName = "weights.bin";
  const std::string payload = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ4545454545";
  auto model = BuildModel(kGroupName);
  WriteWeightsFile(kGroupName, payload);

  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);
  const auto& weight_info = GetSingleWeightInfo(*loader);
  ExpectWeightInfo(weight_info);
  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const auto* access =
      loader->GetExternalWeightByBuffer(weight_info.external_buffer_id);
  ExpectHostBufferMetadata(access);
  auto expected = ExpectedSlice(payload);
  ExpectHostBufferEquals(access, expected);
}

TEST(ExternalWeightLoaderTest, LoadsWeightsFromScopedFile) {
  constexpr absl::string_view kGroupName = "scoped_group";
  const std::string payload = "ZYXWVUTSRQPONMLKJIHGFEDCBA987654321045454545";
  auto model = BuildModel(kGroupName);
  const std::string weights_path = WriteWeightsFile("scoped.bin", payload);

  auto scoped_file_or = ScopedFile::Open(weights_path);
  ASSERT_TRUE(scoped_file_or.ok());

  ScopedWeightSource::SectionMap sections;
  sections.emplace(
      std::string(kGroupName),
      ScopedWeightSection{.offset = 0,
                          .length = static_cast<uint64_t>(payload.size())});
  auto scoped_source = std::make_unique<ScopedWeightSource>(
      std::move(*scoped_file_or), std::move(sections));

  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         /*model_directory=*/std::nullopt,
                                         std::move(scoped_source));
  ASSERT_NE(loader, nullptr);
  const auto& weight_info = GetSingleWeightInfo(*loader);
  ExpectWeightInfo(weight_info);
  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const auto* access =
      loader->GetExternalWeightByBuffer(weight_info.external_buffer_id);
  ExpectHostBufferMetadata(access);
  auto expected = ExpectedSlice(payload);
  ExpectHostBufferEquals(access, expected);
}

#if defined(_WIN32)
TEST(ExternalWeightLoaderTest, ScopedSlicesShareZeroOffsetViewOnWindows) {
  constexpr uint64_t kSectionOffset = 65536 + 128;
  constexpr uint64_t kSecondOffset = 65536;
  constexpr absl::string_view kGroupName = "mapped_group";
  std::string payload(3 * 65536, 'x');
  payload.replace(kSectionOffset, 8, "first123");
  payload.replace(kSectionOffset + kSecondOffset, 8, "second12");
  auto model =
      BuildModelWithDuplicateExternalBuffers(kGroupName, kSecondOffset);
  auto file = ScopedFile::Open(WriteWeightsFile("whole_mapping.bin", payload));
  ASSERT_TRUE(file.ok());
  ScopedWeightSource::SectionMap sections;
  sections.emplace(std::string(kGroupName),
                   ScopedWeightSection{.offset = kSectionOffset,
                                       .length = kSecondOffset + 8});
  auto source = std::make_unique<ScopedWeightSource>(std::move(*file),
                                                     std::move(sections));
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         std::nullopt, std::move(source));
  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, nullptr), kLiteRtStatusOk);
  void* allocation_base = nullptr;
  for (auto [id, offset] : {std::pair<uint32_t, uint64_t>{kExternalBufferId, 0},
                            {kDuplicateExternalBufferId, kSecondOffset}}) {
    const auto* access = loader->GetExternalWeightByBuffer(id);
    ASSERT_NE(access, nullptr);
    void* data = nullptr;
    ASSERT_EQ(
        LrtGetRuntimeContext()->lock_tensor_buffer(
            access->GetHostBuffer(), &data, kLiteRtTensorBufferLockModeRead),
        kLiteRtStatusOk);
    MEMORY_BASIC_INFORMATION region{};
    ASSERT_NE(VirtualQuery(data, &region, sizeof(region)), 0);
    EXPECT_EQ(region.Type, MEM_MAPPED);
    EXPECT_EQ(
        static_cast<char*>(data) - static_cast<char*>(region.AllocationBase),
        kSectionOffset + offset);
    MEMORY_BASIC_INFORMATION whole_view{};
    ASSERT_NE(
        VirtualQuery(region.AllocationBase, &whole_view, sizeof(whole_view)),
        0);
    EXPECT_GE(whole_view.RegionSize, payload.size());
    if (allocation_base) EXPECT_EQ(region.AllocationBase, allocation_base);
    allocation_base = region.AllocationBase;
    EXPECT_EQ(std::memcmp(data, payload.data() + kSectionOffset + offset, 8),
              0);
    ASSERT_EQ(
        LrtGetRuntimeContext()->unlock_tensor_buffer(access->GetHostBuffer()),
        kLiteRtStatusOk);
  }
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("second12"), 8));
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request, nullptr),
            kLiteRtStatusOk);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("first123"), 8));
  loader.reset();
  MEMORY_BASIC_INFORMATION released{};
  ASSERT_NE(VirtualQuery(allocation_base, &released, sizeof(released)), 0);
  EXPECT_EQ(released.State, MEM_FREE);
}

TEST(ExternalWeightLoaderTest, RejectsScopedSectionPastWindowsFileEnd) {
  constexpr absl::string_view kGroupName = "truncated_group";
  auto model = BuildModel(kGroupName);
  auto file =
      ScopedFile::Open(WriteWeightsFile("truncated_mapping.bin", "12345678"));
  ASSERT_TRUE(file.ok());
  ScopedWeightSource::SectionMap sections;
  sections.emplace(std::string(kGroupName),
                   ScopedWeightSection{.offset = 65536, .length = 8});
  auto source = std::make_unique<ScopedWeightSource>(std::move(*file),
                                                     std::move(sections));
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         std::nullopt, std::move(source));
  WeightAccessRequest request;
  request.cpu = true;
  EXPECT_EQ(loader->PrepareAccess(request, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}
#else
void* GetHostBufferAddress(const WeightAccess* access) {
  EXPECT_NE(access, nullptr);
  if (access == nullptr) {
    return nullptr;
  }
  void* host_mem_addr = nullptr;
  EXPECT_EQ(LrtGetRuntimeContext()->lock_tensor_buffer(
                access->GetHostBuffer(), &host_mem_addr,
                kLiteRtTensorBufferLockModeRead),
            kLiteRtStatusOk);
  EXPECT_EQ(
      LrtGetRuntimeContext()->unlock_tensor_buffer(access->GetHostBuffer()),
      kLiteRtStatusOk);
  return host_mem_addr;
}

uint64_t GetPosixPageSize() {
  const int64_t page_size = sysconf(_SC_PAGESIZE);
  EXPECT_GT(page_size, 0);
  return page_size > 0 ? static_cast<uint64_t>(page_size) : 0;
}

std::unique_ptr<ScopedWeightSource> CreateScopedWeightSource(
    absl::string_view filename, absl::string_view group_name,
    std::string_view payload, uint64_t section_offset,
    uint64_t section_length) {
  auto file = ScopedFile::Open(WriteWeightsFile(filename, payload));
  EXPECT_TRUE(file.ok());
  if (!file.ok()) {
    return nullptr;
  }
  ScopedWeightSource::SectionMap sections;
  sections.emplace(
      std::string(group_name),
      ScopedWeightSection{.offset = section_offset, .length = section_length});
  return std::make_unique<ScopedWeightSource>(std::move(*file),
                                              std::move(sections));
}

#if defined(__linux__)
std::optional<std::pair<uintptr_t, uintptr_t>> FindVmaRange(const void* addr) {
  const uintptr_t target = reinterpret_cast<uintptr_t>(addr);
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    const absl::string_view view(line);
    const size_t dash = view.find('-');
    const size_t space = view.find(' ');
    if (dash == absl::string_view::npos || space == absl::string_view::npos ||
        dash >= space) {
      continue;
    }
    uintptr_t start = 0;
    uintptr_t end = 0;
    if (!absl::SimpleHexAtoi(view.substr(0, dash), &start) ||
        !absl::SimpleHexAtoi(view.substr(dash + 1, space - dash - 1), &end)) {
      continue;
    }
    if (target >= start && target < end) {
      return std::pair<uintptr_t, uintptr_t>{start, end};
    }
  }
  return std::nullopt;
}

void ExpectDistinctPerTensorVmas(WeightLoader& loader, uint64_t max_vma_size) {
  const void* ptr_0 =
      GetHostBufferAddress(loader.GetExternalWeightByBuffer(kExternalBufferId));
  const void* ptr_1 = GetHostBufferAddress(
      loader.GetExternalWeightByBuffer(kDuplicateExternalBufferId));
  ASSERT_NE(ptr_0, nullptr);
  ASSERT_NE(ptr_1, nullptr);

  const auto vma_0 = FindVmaRange(ptr_0);
  const auto vma_1 = FindVmaRange(ptr_1);
  ASSERT_TRUE(vma_0.has_value());
  ASSERT_TRUE(vma_1.has_value());
  // Linux/Android must map each external tensor into its own VMA rather than
  // one monolithic per-group VMA (b/591079533).
  EXPECT_NE(*vma_0, *vma_1);
  EXPECT_LT(vma_0->second - vma_0->first, max_vma_size);
  EXPECT_LT(vma_1->second - vma_1->first, max_vma_size);
}

TEST(ExternalWeightLoaderTest,
     DefaultScopedLoaderUsesPerTensorMappingsOnLinux) {
  const uint64_t page_size = GetPosixPageSize();
  ASSERT_GT(page_size, 0);
  // Leave a multi-page gap between slices so the kernel never coalesces two
  // separate per-tensor mappings across 4 KB, 16 KB, or 64 KB page kernels.
  const uint64_t section_offset = page_size + 128;
  const uint64_t second_offset = std::max<uint64_t>(65536, 4 * page_size);
  constexpr absl::string_view kGroupName = "per_tensor_linux_scoped_group";
  std::string payload(
      static_cast<size_t>(section_offset + second_offset + page_size), 'x');
  payload.replace(section_offset, 8, "first123");
  payload.replace(section_offset + second_offset, 8, "second12");

  ModelBuffer model =
      BuildModelWithDuplicateExternalBuffers(kGroupName, second_offset);
  auto source =
      CreateScopedWeightSource("per_tensor_linux_scoped.bin", kGroupName,
                               payload, section_offset, second_offset + 8);
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         std::nullopt, std::move(source));
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("first123"), 8));
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("second12"), 8));
  ExpectDistinctPerTensorVmas(*loader, second_offset);

  const void* ptr_1 = GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId));
  const auto vma_1 = FindVmaRange(ptr_1);
  ASSERT_TRUE(vma_1.has_value());

  // Releasing one slice keeps sibling VMAs intact and allows reloading.
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  EXPECT_EQ(FindVmaRange(ptr_1), vma_1);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("second12"), 8));
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("first123"), 8));
}

TEST(ExternalWeightLoaderTest,
     DefaultFilePathLoaderUsesPerTensorMappingsOnLinux) {
  const uint64_t page_size = GetPosixPageSize();
  ASSERT_GT(page_size, 0);
  const uint64_t second_offset = std::max<uint64_t>(65536, 4 * page_size);
  constexpr absl::string_view kGroupName = "per_tensor_linux_file_group.bin";
  std::string payload(static_cast<size_t>(second_offset + page_size), 'z');
  payload.replace(0, 8, "alpha123");
  payload.replace(second_offset, 8, "beta5678");
  WriteWeightsFile(kGroupName, payload);

  ModelBuffer model =
      BuildModelWithDuplicateExternalBuffers(kGroupName, second_offset);
  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);
  ExpectDistinctPerTensorVmas(*loader, second_offset);
}
#endif  // defined(__linux__)

#if defined(__APPLE__)
TEST(ExternalWeightLoaderTest,
     DefaultScopedLoaderSharesContiguousMappingOnApple) {
  if constexpr (sizeof(void*) < 8) {
    GTEST_SKIP() << "Shared group mapping is only enabled on 64-bit Apple";
  }
  constexpr uint64_t kSectionOffset = 65536 + 128;
  constexpr uint64_t kSecondOffset = 65536;
  constexpr absl::string_view kGroupName = "default_apple_shared_group";
  std::string payload(3 * 65536, 'x');
  payload.replace(kSectionOffset, 8, "first123");
  payload.replace(kSectionOffset + kSecondOffset, 8, "second12");

  ModelBuffer model =
      BuildModelWithDuplicateExternalBuffers(kGroupName, kSecondOffset);
  auto source =
      CreateScopedWeightSource("default_apple_shared_group.bin", kGroupName,
                               payload, kSectionOffset, kSecondOffset + 8);
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         std::nullopt, std::move(source));
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const auto* ptr_0 = static_cast<const char*>(GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kExternalBufferId)));
  const auto* ptr_1 = static_cast<const char*>(GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId)));
  ASSERT_NE(ptr_0, nullptr);
  ASSERT_NE(ptr_1, nullptr);
  EXPECT_EQ(ptr_1 - ptr_0, static_cast<ptrdiff_t>(kSecondOffset));
}
#endif  // defined(__APPLE__)

TEST(ExternalWeightLoaderTest, ScopedSlicesShareContiguousMappingOnPosix) {
  if constexpr (sizeof(void*) < 8) {
    GTEST_SKIP() << "Shared group mapping is only supported on 64-bit POSIX";
  }
  constexpr uint64_t kSectionOffset = 65536 + 128;
  constexpr uint64_t kSecondOffset = 65536;
  constexpr absl::string_view kGroupName = "mapped_posix_group";
  std::string payload(3 * 65536, 'x');
  payload.replace(kSectionOffset, 8, "first123");
  payload.replace(kSectionOffset + kSecondOffset, 8, "second12");

  ModelBuffer model =
      BuildModelWithDuplicateExternalBuffers(kGroupName, kSecondOffset);
  auto source =
      CreateScopedWeightSource("whole_mapping_posix.bin", kGroupName, payload,
                               kSectionOffset, kSecondOffset + 8);
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoaderForTesting(
      LrtGetRuntimeContext(), model.model(), std::nullopt, std::move(source),
      /*use_shared_group_mmap=*/true);
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const WeightAccess* access_0 =
      loader->GetExternalWeightByBuffer(kExternalBufferId);
  const WeightAccess* access_1 =
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId);
  ExpectHostBufferEquals(
      access_0,
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("first123"), 8));
  ExpectHostBufferEquals(
      access_1,
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("second12"), 8));

  const auto* ptr_0 = static_cast<const char*>(GetHostBufferAddress(access_0));
  const auto* ptr_1 = static_cast<const char*>(GetHostBufferAddress(access_1));
  ASSERT_NE(ptr_0, nullptr);
  ASSERT_NE(ptr_1, nullptr);
  EXPECT_EQ(ptr_1 - ptr_0, static_cast<ptrdiff_t>(kSecondOffset));

  // Releasing one slice must keep the shared mapping alive for the sibling.
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("second12"), 8));

  // Re-preparing the released slice reuses the still-live group mapping.
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  const auto* reloaded_ptr_0 = static_cast<const char*>(GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kExternalBufferId)));
  EXPECT_EQ(reloaded_ptr_0, ptr_0);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("first123"), 8));

  // Releasing every slice unmaps the group, and a later prepare remaps cleanly.
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kDuplicateExternalBufferId),
            kLiteRtStatusOk);
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("first123"), 8));
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("second12"), 8));
}

TEST(ExternalWeightLoaderTest, FilePathSlicesShareContiguousMappingOnPosix) {
  if constexpr (sizeof(void*) < 8) {
    GTEST_SKIP() << "Shared group mapping is only supported on 64-bit POSIX";
  }
  constexpr uint64_t kSecondOffset = 65536;
  constexpr absl::string_view kGroupName = "shared_file_group.bin";
  std::string payload(2 * 65536, 'z');
  payload.replace(0, 8, "alpha123");
  payload.replace(kSecondOffset, 8, "beta5678");
  WriteWeightsFile(kGroupName, payload);

  ModelBuffer model =
      BuildModelWithDuplicateExternalBuffers(kGroupName, kSecondOffset);
  auto loader = CreateLiteRtWeightLoaderForTesting(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr, /*use_shared_group_mmap=*/true);
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const WeightAccess* access_0 =
      loader->GetExternalWeightByBuffer(kExternalBufferId);
  const WeightAccess* access_1 =
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId);
  const auto* ptr_0 = static_cast<const char*>(GetHostBufferAddress(access_0));
  const auto* ptr_1 = static_cast<const char*>(GetHostBufferAddress(access_1));
  ASSERT_NE(ptr_0, nullptr);
  ASSERT_NE(ptr_1, nullptr);
  EXPECT_EQ(ptr_1 - ptr_0, static_cast<ptrdiff_t>(kSecondOffset));
  ExpectHostBufferEquals(
      access_0,
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("alpha123"), 8));
  ExpectHostBufferEquals(
      access_1,
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("beta5678"), 8));
}

class ExternalWeightLoaderPosixMmapModeTest
    : public ::testing::TestWithParam<bool> {
 protected:
  bool UseSharedGroupMmap() const { return GetParam(); }
};

TEST_P(ExternalWeightLoaderPosixMmapModeTest,
       DiscardsMultiPageSliceWithoutAffectingNeighbor) {
  const uint64_t page_size = GetPosixPageSize();
  ASSERT_GT(page_size, 0);

  // Place buffer 0 across multiple pages with an unaligned start and end so
  // inward page alignment covers its interior page(s) while buffer 1 shares
  // its trailing boundary page in shared-group mode.
  const uint64_t offset_0 = 64;
  const uint64_t length_0 = 3 * page_size;
  const uint64_t offset_1 = offset_0 + length_0;
  const uint64_t length_1 = 64;

  std::string payload(static_cast<size_t>(offset_1 + length_1 + page_size),
                      '\0');
  for (size_t i = 0; i < length_0; ++i) {
    payload[offset_0 + i] = static_cast<char>((i * 31) & 0xFF);
  }
  for (size_t i = 0; i < length_1; ++i) {
    payload[offset_1 + i] = static_cast<char>(0xA0 + (i & 0x1F));
  }

  constexpr absl::string_view kGroupName = "discard_posix_group";
  ModelBuffer model = BuildModelWithTwoExternalBuffers(
      kGroupName, offset_0, length_0, offset_1, length_1);
  auto source = CreateScopedWeightSource(
      UseSharedGroupMmap() ? "discard_shared_group.bin"
                           : "discard_per_tensor.bin",
      kGroupName, payload, /*section_offset=*/0, payload.size());
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoaderForTesting(
      LrtGetRuntimeContext(), model.model(), std::nullopt, std::move(source),
      UseSharedGroupMmap());
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const absl::Span<const uint8_t> expected_0(
      reinterpret_cast<const uint8_t*>(payload.data() + offset_0), length_0);
  const absl::Span<const uint8_t> expected_1(
      reinterpret_cast<const uint8_t*>(payload.data() + offset_1), length_1);
  ExpectHostBufferEquals(loader->GetExternalWeightByBuffer(kExternalBufferId),
                         expected_0);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      expected_1);

#if defined(__linux__)
  // On Linux, MADV_DONTNEED on a MAP_PRIVATE file mapping discards COW writes
  // on advised pages and reverts them to file contents while leaving
  // unadvised pages untouched. Dirty buffer 0's leading boundary page, an
  // interior full page, and buffer 1's trailing boundary page.
  auto* mut_0 = static_cast<uint8_t*>(GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kExternalBufferId)));
  auto* mut_1 = static_cast<uint8_t*>(GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId)));
  ASSERT_NE(mut_0, nullptr);
  ASSERT_NE(mut_1, nullptr);
  const uint8_t orig_leading = mut_0[0];
  const uint8_t orig_interior = mut_0[page_size];
  const uint8_t orig_neighbor = mut_1[0];
  mut_0[0] ^= 0xFF;
  mut_0[page_size] ^= 0xFF;
  mut_1[0] ^= 0xFF;

  ASSERT_EQ(loader->DiscardExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  EXPECT_EQ(mut_0[page_size], orig_interior);
  EXPECT_EQ(mut_1[0], static_cast<uint8_t>(orig_neighbor ^ 0xFF));
  const bool uses_shared_group = UseSharedGroupMmap() && (sizeof(void*) >= 8);
  if (uses_shared_group) {
    // Shared-group discard aligns inward, leaving boundary pages untouched.
    EXPECT_EQ(mut_0[0], static_cast<uint8_t>(orig_leading ^ 0xFF));
    mut_0[0] = orig_leading;
  } else {
    // Per-tensor discard advises the tensor's own entire VMA.
    EXPECT_EQ(mut_0[0], orig_leading);
  }
  mut_1[0] = orig_neighbor;
#else
  ASSERT_EQ(loader->DiscardExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
#endif
  ASSERT_EQ(loader->DiscardExternalWeightByBuffer(kDuplicateExternalBufferId),
            kLiteRtStatusOk);

  // Both buffers remain readable after discard (file-backed pages re-fault).
  ExpectHostBufferEquals(loader->GetExternalWeightByBuffer(kExternalBufferId),
                         expected_0);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
      expected_1);
}

TEST_P(ExternalWeightLoaderPosixMmapModeTest,
       RollsBackMappingWhenHostBufferCreationFails) {
  if (UseSharedGroupMmap() && sizeof(void*) < 8) {
    GTEST_SKIP() << "Shared group mapping is only supported on 64-bit POSIX";
  }
  constexpr absl::string_view kGroupName = "rollback_posix_group";
  std::string payload(128, 'p');
  payload.replace(0, 8, "good1234");
  // Offset 8 violates LITERT_HOST_MEMORY_BUFFER_ALIGNMENT (64), causing
  // create_tensor_buffer_from_host_memory() to fail after MapCpuSlice().
  ModelBuffer model = BuildModelWithTwoExternalBuffers(
      kGroupName, /*offset_0=*/0, /*length_0=*/8,
      /*offset_1=*/8, /*length_1=*/8);
  auto source = CreateScopedWeightSource(
      UseSharedGroupMmap() ? "rollback_shared_group.bin"
                           : "rollback_per_tensor.bin",
      kGroupName, payload, /*section_offset=*/0, payload.size());
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoaderForTesting(
      LrtGetRuntimeContext(), model.model(), std::nullopt, std::move(source),
      UseSharedGroupMmap());
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  auto* mut_0 = static_cast<uint8_t*>(GetHostBufferAddress(
      loader->GetExternalWeightByBuffer(kExternalBufferId)));
  ASSERT_NE(mut_0, nullptr);
  mut_0[0] ^= 0xFF;

  EXPECT_NE(loader->PrepareAccessForBuffer(kDuplicateExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
            nullptr);
  // Rolling back buffer 1 must not discard or disturb buffer 0's live mapping.
  EXPECT_EQ(mut_0[0], static_cast<uint8_t>('g' ^ 0xFF));

  // Releasing buffer 0 must unmap its backing region (in shared mode,
  // active_slices dropped to 0 rather than staying pinned at 1 by failed
  // buffer 1). A fresh remap restores clean file bytes.
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("good1234"), 8));
}

TEST_P(ExternalWeightLoaderPosixMmapModeTest,
       RejectsScopedSectionPastPosixFileEnd) {
  constexpr absl::string_view kGroupName = "truncated_posix_group";
  ModelBuffer model = BuildModel(kGroupName);
  auto source = CreateScopedWeightSource(UseSharedGroupMmap()
                                             ? "truncated_shared_group.bin"
                                             : "truncated_per_tensor.bin",
                                         kGroupName, "12345678",
                                         /*section_offset=*/65536,
                                         /*section_length=*/8);
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoaderForTesting(
      LrtGetRuntimeContext(), model.model(), std::nullopt, std::move(source),
      UseSharedGroupMmap());
  WeightAccessRequest request;
  request.cpu = true;
  EXPECT_EQ(loader->PrepareAccess(request, /*env=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST_P(ExternalWeightLoaderPosixMmapModeTest,
       RejectsSlicePastScopedSectionEndOnPosix) {
  constexpr absl::string_view kGroupName = "slice_oob_posix_group";
  std::string payload(128, 'z');
  payload.replace(0, 8, "valid123");
  ModelBuffer model = BuildModelWithTwoExternalBuffers(
      kGroupName, /*offset_0=*/0, /*length_0=*/8,
      /*offset_1=*/64, /*length_1=*/8);
  auto source = CreateScopedWeightSource(
      UseSharedGroupMmap() ? "slice_oob_shared_group.bin"
                           : "slice_oob_per_tensor.bin",
      kGroupName, payload, /*section_offset=*/0,
      /*section_length=*/64);
  ASSERT_NE(source, nullptr);
  auto loader = CreateLiteRtWeightLoaderForTesting(
      LrtGetRuntimeContext(), model.model(), std::nullopt, std::move(source),
      UseSharedGroupMmap());
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  EXPECT_EQ(loader->PrepareAccessForBuffer(kDuplicateExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
            nullptr);

  // Valid sibling in the same group still prepares and stays readable if the
  // out-of-range slice is requested again afterwards.
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(loader->PrepareAccessForBuffer(kDuplicateExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
  ExpectHostBufferEquals(
      loader->GetExternalWeightByBuffer(kExternalBufferId),
      absl::MakeConstSpan(reinterpret_cast<const uint8_t*>("valid123"), 8));
}

INSTANTIATE_TEST_SUITE_P(MmapModes, ExternalWeightLoaderPosixMmapModeTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "SharedGroupMmap"
                                             : "PerTensorMmap";
                         });
#endif

TEST(ExternalWeightLoaderTest, ReleasesAndReloadsSingleBufferAccess) {
  constexpr absl::string_view kGroupName = "weights.bin";
  const std::string payload = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ4545454545";
  auto model = BuildModel(kGroupName);
  WriteWeightsFile(kGroupName, payload);

  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);
  const auto& weight_info = GetSingleWeightInfo(*loader);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccessForBuffer(weight_info.external_buffer_id,
                                           request, /*env=*/nullptr),
            kLiteRtStatusOk);

  const auto* access =
      loader->GetExternalWeightByBuffer(weight_info.external_buffer_id);
  auto expected = ExpectedSlice(payload);
  ExpectHostBufferEquals(access, expected);

  ASSERT_EQ(
      loader->ReleaseExternalWeightByBuffer(weight_info.external_buffer_id),
      kLiteRtStatusOk);
  EXPECT_EQ(loader->GetExternalWeightByBuffer(weight_info.external_buffer_id),
            nullptr);

  ASSERT_EQ(loader->PrepareAccessForBuffer(weight_info.external_buffer_id,
                                           request, /*env=*/nullptr),
            kLiteRtStatusOk);
  access = loader->GetExternalWeightByBuffer(weight_info.external_buffer_id);
  ExpectHostBufferEquals(access, expected);
}

TEST(ExternalWeightLoaderTest, CanonicalizesDuplicateExternalBufferSlices) {
  constexpr absl::string_view kGroupName = "deduped_weights.bin";
  const std::string payload = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ4545454545";
  auto model = BuildModelWithDuplicateExternalBuffers(kGroupName);
  WriteWeightsFile(kGroupName, payload);

  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);
  ASSERT_EQ(loader->GetWeightInfo().size(), 2);
  EXPECT_EQ(loader->GetCanonicalExternalBufferId(kExternalBufferId),
            kExternalBufferId);
  EXPECT_EQ(loader->GetCanonicalExternalBufferId(kDuplicateExternalBufferId),
            kExternalBufferId);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccessForBuffer(kDuplicateExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);

  const auto* canonical_access =
      loader->GetExternalWeightByBuffer(kExternalBufferId);
  const auto* duplicate_access =
      loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId);
  ASSERT_NE(canonical_access, nullptr);
  EXPECT_EQ(canonical_access, duplicate_access);
  ExpectHostBufferEquals(duplicate_access, ExpectedSlice(payload));

  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kDuplicateExternalBufferId),
            kLiteRtStatusOk);
  EXPECT_EQ(loader->GetExternalWeightByBuffer(kExternalBufferId), nullptr);
}

TEST(ExternalWeightLoaderTest, LoadsWeightsIntoMetalDeviceBuffer) {
  constexpr absl::string_view kGroupName = "metal_weights.bin";
  const std::string payload = "ABCDEFGH0123456789";
  auto model = BuildModel(kGroupName);
  WriteWeightsFile(kGroupName, payload);

#if LITERT_HAS_METAL_SUPPORT
  LiteRtEnvironment env = CreateEnvironmentWithFakeMetalBufferHandlers();
  {
    auto loader = CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), model.model(),
        /*model_directory=*/std::string(::testing::TempDir()),
        /*scoped_weight_source=*/nullptr);
    ASSERT_NE(loader, nullptr);
    const auto& weight_info = GetSingleWeightInfo(*loader);
    ExpectWeightInfo(weight_info);

    WeightAccessRequest request;
    request.cpu = false;
    request.metal = true;
    ASSERT_EQ(loader->PrepareAccess(request, env), kLiteRtStatusOk);

    const auto* access =
        loader->GetExternalWeightByBuffer(weight_info.external_buffer_id);
    auto expected = ExpectedSlice(payload);
    ExpectDeviceBufferEquals(access, kLiteRtTensorBufferTypeMetalBufferPacked,
                             expected);
    EXPECT_EQ(access->GetHostBuffer(), nullptr);
  }
  LiteRtDestroyEnvironment(env);
#else
  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);
  WeightAccessRequest request;
  request.cpu = false;
  request.metal = true;
  EXPECT_EQ(loader->PrepareAccess(request, /*env=*/nullptr),
            kLiteRtStatusErrorUnsupported);
#endif
}

TEST(ExternalWeightLoaderTest, NoExternalWeightsIsNoOp) {
  auto model = BuildModelWithoutExternalWeights();
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model());
  ASSERT_NE(loader, nullptr);
  EXPECT_TRUE(loader->GetWeightInfo().empty());

  WeightAccessRequest request;
  request.cpu = true;
  request.opencl = false;
  request.metal = true;
  EXPECT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);
}

TEST(ExternalWeightLoaderTest, LoadsWeightsFromMemory) {
  constexpr size_t kAlignment = 64;
  constexpr absl::string_view kGroupName = "memory_group";
  const std::string payload = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ4545454545";
  auto model = BuildModel(kGroupName);

  size_t aligned_size = (payload.size() + kAlignment - 1) & ~(kAlignment - 1);
#if defined(_WIN32)
  void* aligned_payload = _aligned_malloc(aligned_size, kAlignment);
  absl::Cleanup cleanup = [aligned_payload] { _aligned_free(aligned_payload); };
#else
  void* aligned_payload = std::aligned_alloc(kAlignment, aligned_size);
  absl::Cleanup cleanup = [aligned_payload] { std::free(aligned_payload); };
#endif
  memcpy(aligned_payload, payload.data(), payload.size());
  absl::Span<const std::byte> buffer(
      reinterpret_cast<const std::byte*>(aligned_payload), payload.size());

  WeightInMemoryMap group_map;
  group_map[std::string(kGroupName)] = buffer;

  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(), /*model_directory=*/std::nullopt,
      /*scoped_weight_source=*/nullptr, &group_map);
  ASSERT_NE(loader, nullptr);

  const auto& weight_info = GetSingleWeightInfo(*loader);
  ExpectWeightInfo(weight_info);

  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccess(request, /*env=*/nullptr), kLiteRtStatusOk);

  const auto* access =
      loader->GetExternalWeightByBuffer(weight_info.external_buffer_id);
  ExpectHostBufferMetadata(access);
  auto expected = ExpectedSlice(payload);
  ExpectHostBufferEquals(access, expected);

  // Releasing should succeed and NOT crash (proves the loader doesn't try to
  // munmap the heap memory).
  ASSERT_EQ(
      loader->ReleaseExternalWeightByBuffer(weight_info.external_buffer_id),
      kLiteRtStatusOk);
}

// Extracts the return type of a (possibly const) member function pointer.
template <typename T>
struct MemberFunctionReturnType;

template <typename R, typename C, typename... Args>
struct MemberFunctionReturnType<R (C::*)(Args...)> {
  using type = R;
};

template <typename R, typename C, typename... Args>
struct MemberFunctionReturnType<R (C::*)(Args...) const> {
  using type = R;
};

template <auto kMethod>
using ReturnTypeOf = typename MemberFunctionReturnType<decltype(kMethod)>::type;

template <auto kMethod>
constexpr bool kReturnsAbiStableType =
    std::is_trivially_copyable_v<ReturnTypeOf<kMethod>>;

TEST(WeightLoaderAbiTest, VirtualMethodsReturnAbiStableTypes) {
  static_assert(kReturnsAbiStableType<&WeightLoader::GetWeightInfo>);
  static_assert(kReturnsAbiStableType<&WeightLoader::PrepareAccess>);
  static_assert(kReturnsAbiStableType<&WeightLoader::PrepareAccessForBuffer>);
  static_assert(kReturnsAbiStableType<&WeightLoader::FindWeightInfoByBuffer>);
  static_assert(
      kReturnsAbiStableType<&WeightLoader::GetCanonicalExternalBufferId>);
  static_assert(
      kReturnsAbiStableType<&WeightLoader::SetExternalWeightByBuffer>);
  static_assert(
      kReturnsAbiStableType<&WeightLoader::GetExternalWeightByBuffer>);
  static_assert(
      kReturnsAbiStableType<&WeightLoader::DiscardExternalWeightByBuffer>);
  static_assert(
      kReturnsAbiStableType<&WeightLoader::ReleaseExternalWeightByBuffer>);
  static_assert(
      kReturnsAbiStableType<&WeightLoader::GetExternalWeightFileRange>);
#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
  static_assert(kReturnsAbiStableType<&WeightLoader::UploadWeightsOnWeb>);
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT

  // Status-returning methods must use the C `LiteRtStatus` enum, which is the
  // same status type used by the rest of the runtime <-> accelerator ABI
  // (`LiteRtRuntimeContext`).
  static_assert(
      std::is_same_v<ReturnTypeOf<&WeightLoader::PrepareAccess>, LiteRtStatus>);
  static_assert(
      std::is_same_v<ReturnTypeOf<&WeightLoader::PrepareAccessForBuffer>,
                     LiteRtStatus>);
  static_assert(
      std::is_same_v<ReturnTypeOf<&WeightLoader::SetExternalWeightByBuffer>,
                     LiteRtStatus>);
  static_assert(
      std::is_same_v<ReturnTypeOf<&WeightLoader::DiscardExternalWeightByBuffer>,
                     LiteRtStatus>);
  static_assert(
      std::is_same_v<ReturnTypeOf<&WeightLoader::ReleaseExternalWeightByBuffer>,
                     LiteRtStatus>);
  static_assert(
      std::is_same_v<ReturnTypeOf<&WeightLoader::GetExternalWeightFileRange>,
                     LiteRtStatus>);
#if defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
  static_assert(std::is_same_v<ReturnTypeOf<&WeightLoader::UploadWeightsOnWeb>,
                               LiteRtStatus>);
#endif  // defined(__EMSCRIPTEN__) && LITERT_HAS_WEBGPU_SUPPORT
}

TEST(WeightLoaderAbiTest, WeightInfoHasAbiStableLayout) {
  static_assert(std::is_standard_layout_v<WeightInfo>);
  static_assert(std::is_trivially_copyable_v<WeightInfo>);
  static_assert(
      std::is_same_v<decltype(WeightInfo::external_buffer_id), uint32_t>);
  static_assert(std::is_same_v<decltype(WeightInfo::packing), const char*>);

  // `packing` defaults to an empty string, never null.
  WeightInfo default_info;
  ASSERT_NE(default_info.packing, nullptr);
  EXPECT_STREQ(default_info.packing, "");
  WeightInfo aggregate_info{};
  ASSERT_NE(aggregate_info.packing, nullptr);
  EXPECT_STREQ(aggregate_info.packing, "");
}

TEST(WeightLoaderAbiTest, ReportsErrorsAsLiteRtStatusThroughInterface) {
  constexpr absl::string_view kGroupName = "abi_weights.bin";
  constexpr uint32_t kUnknownExternalBufferId = 1234;
  const std::string payload = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ4545454545";
  auto model = BuildModel(kGroupName);
  WriteWeightsFile(kGroupName, payload);

  std::unique_ptr<WeightLoader> loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);

  WeightAccessRequest request;
  request.cpu = true;
  EXPECT_EQ(loader->PrepareAccessForBuffer(kUnknownExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(loader->SetExternalWeightByBuffer(kUnknownExternalBufferId,
                                              WeightAccess()),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(loader->DiscardExternalWeightByBuffer(kUnknownExternalBufferId),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(loader->ReleaseExternalWeightByBuffer(kUnknownExternalBufferId),
            kLiteRtStatusErrorInvalidArgument);

  // Known buffers succeed with `kLiteRtStatusOk`.
  EXPECT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(loader->DiscardExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  EXPECT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
}

// --- GetExternalWeightFileRange ---------------------------------------------

// Offsets that are multiples of 64: a buffer that is mapped must be aligned.
constexpr uint64_t kRangeFirstOffset = 64;
constexpr uint64_t kRangeFirstLength = 8;
constexpr uint64_t kRangeSecondOffset = 192;
constexpr uint64_t kRangeSecondLength = 16;

// A model with two external buffers in one group: bytes [64, 72) and
// [192, 208).
ModelBuffer BuildFileRangeModel(absl::string_view group_name) {
  return BuildModelWithTwoExternalBuffers(group_name, kRangeFirstOffset,
                                          kRangeFirstLength, kRangeSecondOffset,
                                          kRangeSecondLength);
}

// The position of an open file, and a way to set it.
int64_t GetFilePosition(ScopedFile::PlatformFile file) {
#if defined(_WIN32)
  LARGE_INTEGER zero;
  zero.QuadPart = 0;
  LARGE_INTEGER position;
  position.QuadPart = -1;
  SetFilePointerEx(file, zero, &position, FILE_CURRENT);
  return position.QuadPart;
#else
  return lseek(file, 0, SEEK_CUR);
#endif
}

void SetFilePosition(ScopedFile::PlatformFile file, int64_t position) {
#if defined(_WIN32)
  LARGE_INTEGER target;
  target.QuadPart = position;
  ASSERT_TRUE(SetFilePointerEx(file, target, nullptr, FILE_BEGIN));
#else
  ASSERT_EQ(lseek(file, position, SEEK_SET), position);
#endif
}

// A loader whose group is the section [section_offset, section_offset +
// section_length) of a scoped file. `*platform_file` is the loader's
// descriptor or handle of that file.
std::unique_ptr<WeightLoader> CreateScopedFileRangeLoader(
    const ModelBuffer& model, absl::string_view group_name,
    const std::string& file_path, uint64_t section_offset,
    uint64_t section_length, ScopedFile::PlatformFile* platform_file) {
  auto scoped_file_or = ScopedFile::Open(file_path);
  EXPECT_TRUE(scoped_file_or.ok());
  if (!scoped_file_or.ok()) {
    return nullptr;
  }
  *platform_file = scoped_file_or->file();
  ScopedWeightSource::SectionMap sections;
  sections.emplace(
      std::string(group_name),
      ScopedWeightSection{.offset = section_offset, .length = section_length});
  return CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(), /*model_directory=*/std::nullopt,
      std::make_unique<ScopedWeightSource>(std::move(*scoped_file_or),
                                           std::move(sections)));
}

TEST(ExternalWeightLoaderTest, FileRangeForScopedSource) {
  constexpr absl::string_view kGroupName = "range_scoped_group";
  constexpr uint64_t kSectionOffset = 4096 + 128;
  std::string section(256, '\0');
  for (size_t i = 0; i < section.size(); ++i) {
    section[i] = static_cast<char>('!' + i % 90);
  }
  const std::string contents =
      std::string(kSectionOffset, '.') + section + "trailing bytes";
  const std::string path = WriteWeightsFile("range_scoped.bin", contents);
  auto model = BuildFileRangeModel(kGroupName);

  ScopedFile::PlatformFile platform_file = ScopedFile::kInvalidPlatformFile;
  auto loader = CreateScopedFileRangeLoader(
      model, kGroupName, path, kSectionOffset, section.size(), &platform_file);
  ASSERT_NE(loader, nullptr);
  // The loader's descriptor has a position of its own, which must survive.
  ASSERT_NO_FATAL_FAILURE(SetFilePosition(platform_file, 7));

  WeightFileRange first;
  ASSERT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &first),
            kLiteRtStatusOk);
  EXPECT_EQ(first.struct_size, sizeof(WeightFileRange));
  // offset == section offset + buffer offset.
  EXPECT_EQ(first.offset, kSectionOffset + kRangeFirstOffset);
  EXPECT_EQ(first.length, kRangeFirstLength);
  ASSERT_NE(first.path, nullptr);
  EXPECT_STREQ(first.path, "");

  WeightFileRange second;
  ASSERT_EQ(
      loader->GetExternalWeightFileRange(kDuplicateExternalBufferId, &second),
      kLiteRtStatusOk);
  EXPECT_EQ(second.offset, kSectionOffset + kRangeSecondOffset);
  EXPECT_EQ(second.length, kRangeSecondLength);

#if defined(_WIN32)
  // The loader's handle is returned.
  EXPECT_EQ(first.fd, -1);
  EXPECT_EQ(first.os_file_handle, platform_file);
  EXPECT_EQ(second.os_file_handle, platform_file);
#else
  // The loader's descriptor is returned, not a duplicate.
  EXPECT_EQ(first.fd, platform_file);
  EXPECT_EQ(first.os_file_handle, nullptr);
  EXPECT_EQ(second.fd, platform_file);
  // The bytes at the range are the buffer's.
  std::string bytes(kRangeFirstLength, '\0');
  ASSERT_EQ(pread(first.fd, bytes.data(), first.length, first.offset),
            static_cast<ssize_t>(first.length));
  EXPECT_EQ(bytes, section.substr(kRangeFirstOffset, kRangeFirstLength));
  bytes.assign(kRangeSecondLength, '\0');
  ASSERT_EQ(pread(second.fd, bytes.data(), second.length, second.offset),
            static_cast<ssize_t>(second.length));
  EXPECT_EQ(bytes, section.substr(kRangeSecondOffset, kRangeSecondLength));
#endif

  // The file position of the loader's descriptor is unchanged.
  EXPECT_EQ(GetFilePosition(platform_file), 7);
  // Nothing was mapped to answer.
  EXPECT_EQ(loader->GetExternalWeightByBuffer(kExternalBufferId), nullptr);
  EXPECT_EQ(loader->GetExternalWeightByBuffer(kDuplicateExternalBufferId),
            nullptr);

  // The answer is the same once the buffer is mapped, and after it is
  // released.
  WeightAccessRequest request;
  request.cpu = true;
  ASSERT_EQ(loader->PrepareAccessForBuffer(kExternalBufferId, request,
                                           /*env=*/nullptr),
            kLiteRtStatusOk);
  WeightFileRange again;
  ASSERT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &again),
            kLiteRtStatusOk);
  EXPECT_EQ(again.offset, first.offset);
  EXPECT_EQ(again.length, first.length);
  EXPECT_EQ(again.fd, first.fd);
  EXPECT_EQ(again.os_file_handle, first.os_file_handle);
  ASSERT_EQ(loader->ReleaseExternalWeightByBuffer(kExternalBufferId),
            kLiteRtStatusOk);
  ASSERT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &again),
            kLiteRtStatusOk);
  EXPECT_EQ(again.offset, first.offset);
}

TEST(ExternalWeightLoaderTest, FileRangeForGroupPath) {
  constexpr absl::string_view kGroupName = "range_weights.bin";
  auto model = BuildFileRangeModel(kGroupName);
  const std::string directory = ::testing::TempDir();
  const char last = directory.empty() ? '/' : directory.back();
  const std::string expected_path = directory +
                                    (last == '/' || last == '\\' ? "" : "/") +
                                    std::string(kGroupName);

  // The file does not have to exist: the loader neither opens nor reads it.
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         /*model_directory=*/directory,
                                         /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);
  WeightFileRange first;
  ASSERT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &first),
            kLiteRtStatusOk);
  EXPECT_EQ(first.struct_size, sizeof(WeightFileRange));
  EXPECT_EQ(first.fd, -1);
  EXPECT_EQ(first.os_file_handle, nullptr);
  ASSERT_NE(first.path, nullptr);
  EXPECT_EQ(std::string(first.path), expected_path);
  EXPECT_EQ(first.offset, kRangeFirstOffset);
  EXPECT_EQ(first.length, kRangeFirstLength);

  WeightFileRange second;
  ASSERT_EQ(
      loader->GetExternalWeightFileRange(kDuplicateExternalBufferId, &second),
      kLiteRtStatusOk);
  EXPECT_EQ(second.offset, kRangeSecondOffset);
  EXPECT_EQ(second.length, kRangeSecondLength);
  // One string per group, owned by the loader: the pointer is stable.
  EXPECT_EQ(second.path, first.path);
  WeightFileRange again;
  ASSERT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &again),
            kLiteRtStatusOk);
  EXPECT_EQ(again.path, first.path);
  EXPECT_EQ(loader->GetExternalWeightByBuffer(kExternalBufferId), nullptr);

  // Without a model directory the group name is the path.
  auto bare_loader =
      CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                               /*model_directory=*/std::nullopt,
                               /*scoped_weight_source=*/nullptr);
  ASSERT_NE(bare_loader, nullptr);
  WeightFileRange bare;
  ASSERT_EQ(bare_loader->GetExternalWeightFileRange(kExternalBufferId, &bare),
            kLiteRtStatusOk);
  EXPECT_STREQ(bare.path, "range_weights.bin");

  // An absolute group name is the path, whatever the model directory.
  auto absolute_model = BuildFileRangeModel(expected_path);
  auto absolute_loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), absolute_model.model(),
      /*model_directory=*/std::string("some/other/directory"),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(absolute_loader, nullptr);
  WeightFileRange absolute;
  ASSERT_EQ(
      absolute_loader->GetExternalWeightFileRange(kExternalBufferId, &absolute),
      kLiteRtStatusOk);
  EXPECT_EQ(std::string(absolute.path), expected_path);

  // A scoped source that does not have the group leaves it a file path.
  const std::string other_path = WriteWeightsFile("range_other.bin", "0123");
  ScopedFile::PlatformFile platform_file = ScopedFile::kInvalidPlatformFile;
  auto mixed_loader = CreateScopedFileRangeLoader(
      model, "some_other_group", other_path, 0, 4, &platform_file);
  ASSERT_NE(mixed_loader, nullptr);
  WeightFileRange mixed;
  ASSERT_EQ(mixed_loader->GetExternalWeightFileRange(kExternalBufferId, &mixed),
            kLiteRtStatusOk);
  EXPECT_EQ(mixed.fd, -1);
  EXPECT_EQ(mixed.os_file_handle, nullptr);
  EXPECT_STREQ(mixed.path, "range_weights.bin");
  EXPECT_EQ(mixed.offset, kRangeFirstOffset);
}

TEST(ExternalWeightLoaderTest, FileRangeUnsupportedForHostMemory) {
  constexpr absl::string_view kGroupName = "range_memory_group";
  const std::string payload(64, 'm');
  auto model = BuildFileRangeModel(kGroupName);
  WeightInMemoryMap group_map;
  group_map[std::string(kGroupName)] = absl::MakeConstSpan(
      reinterpret_cast<const std::byte*>(payload.data()), payload.size());

  // Also with a model directory: the group is in memory, not in that file.
  for (const bool with_directory : {false, true}) {
    auto loader = CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), model.model(),
        with_directory ? std::optional<std::string>(::testing::TempDir())
                       : std::nullopt,
        /*scoped_weight_source=*/nullptr, &group_map);
    ASSERT_NE(loader, nullptr);
    WeightFileRange range;
    range.fd = 123;
    range.offset = 456;
    range.length = 789;
    EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &range),
              kLiteRtStatusErrorUnsupported);
    EXPECT_EQ(
        loader->GetExternalWeightFileRange(kDuplicateExternalBufferId, &range),
        kLiteRtStatusErrorUnsupported);
    // A failed call leaves the range as it was.
    EXPECT_EQ(range.fd, 123);
    EXPECT_EQ(range.offset, 456);
    EXPECT_EQ(range.length, 789);
    EXPECT_STREQ(range.path, "");
  }

  // A memory map that does not have the group does not hide its file.
  WeightInMemoryMap other_map;
  other_map["some_other_group"] = absl::MakeConstSpan(
      reinterpret_cast<const std::byte*>(payload.data()), payload.size());
  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(), /*model_directory=*/std::nullopt,
      /*scoped_weight_source=*/nullptr, &other_map);
  ASSERT_NE(loader, nullptr);
  WeightFileRange range;
  EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &range),
            kLiteRtStatusOk);
  EXPECT_STREQ(range.path, "range_memory_group");
}

TEST(ExternalWeightLoaderTest, FileRangeUnknownIdIsNotFound) {
  constexpr absl::string_view kGroupName = "range_unknown.bin";
  constexpr uint32_t kUnknownExternalBufferId = 1234;
  auto model = BuildFileRangeModel(kGroupName);
  auto loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), model.model(),
      /*model_directory=*/std::string(::testing::TempDir()),
      /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);

  WeightFileRange range;
  range.offset = 456;
  EXPECT_EQ(
      loader->GetExternalWeightFileRange(kUnknownExternalBufferId, &range),
      kLiteRtStatusErrorNotFound);
  EXPECT_EQ(loader->GetExternalWeightFileRange(0, &range),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(loader->GetExternalWeightFileRange(0xFFFFFFFFu, &range),
            kLiteRtStatusErrorNotFound);
  EXPECT_EQ(range.offset, 456);

  // A null range is an invalid argument, for a known and for an unknown id.
  EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      loader->GetExternalWeightFileRange(kUnknownExternalBufferId, nullptr),
      kLiteRtStatusErrorInvalidArgument);
  // So is a range too small to hold even its own size.
  WeightFileRange empty;
  empty.struct_size = 0;
  EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &empty),
            kLiteRtStatusErrorInvalidArgument);

  // The known ids are found.
  EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &range),
            kLiteRtStatusOk);
  EXPECT_EQ(
      loader->GetExternalWeightFileRange(kDuplicateExternalBufferId, &range),
      kLiteRtStatusOk);

  // A model with no external buffer knows no id.
  auto plain_model = BuildModelWithoutExternalWeights();
  auto plain_loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), plain_model.model(),
      /*model_directory=*/std::nullopt, /*scoped_weight_source=*/nullptr);
  ASSERT_NE(plain_loader, nullptr);
  EXPECT_EQ(plain_loader->GetExternalWeightFileRange(kExternalBufferId, &range),
            kLiteRtStatusErrorNotFound);
}

TEST(ExternalWeightLoaderTest, FileRangeRejectsSliceBeyondSection) {
  constexpr absl::string_view kGroupName = "range_short_group";
  constexpr uint64_t kSectionOffset = 100;
  const std::string contents(1024, 's');
  const std::string path = WriteWeightsFile("range_short.bin", contents);
  auto model = BuildFileRangeModel(kGroupName);

  // The buffers end at bytes 72 and 208 of their section.
  struct Case {
    uint64_t section_length;
    LiteRtStatus first;
    LiteRtStatus second;
  };
  const LiteRtStatus kBad = kLiteRtStatusErrorInvalidArgument;
  const Case cases[] = {
      {0, kBad, kBad},
      {63, kBad, kBad},
      {64, kBad, kBad},
      {71, kBad, kBad},
      {72, kLiteRtStatusOk, kBad},
      {192, kLiteRtStatusOk, kBad},
      {207, kLiteRtStatusOk, kBad},
      {208, kLiteRtStatusOk, kLiteRtStatusOk},
      {209, kLiteRtStatusOk, kLiteRtStatusOk},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.section_length);
    ScopedFile::PlatformFile platform_file = ScopedFile::kInvalidPlatformFile;
    auto loader =
        CreateScopedFileRangeLoader(model, kGroupName, path, kSectionOffset,
                                    c.section_length, &platform_file);
    ASSERT_NE(loader, nullptr);
    WeightFileRange first;
    first.offset = 456;
    EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &first),
              c.first);
    EXPECT_EQ(first.offset, c.first == kLiteRtStatusOk
                                ? kSectionOffset + kRangeFirstOffset
                                : 456);
    WeightFileRange second;
    second.offset = 456;
    EXPECT_EQ(
        loader->GetExternalWeightFileRange(kDuplicateExternalBufferId, &second),
        c.second);
    EXPECT_EQ(second.offset, c.second == kLiteRtStatusOk
                                 ? kSectionOffset + kRangeSecondOffset
                                 : 456);
  }

  // Sections at the very end of the 64-bit offset range. Neither the offset
  // of a buffer in the file (section offset + buffer offset) nor its end
  // (that offset + its length) may wrap around.
  const uint64_t kMax = std::numeric_limits<uint64_t>::max();
  struct WrapCase {
    uint64_t section_offset;
    LiteRtStatus first;   // the buffer at [64, 72) of the section
    LiteRtStatus second;  // the buffer at [192, 208) of the section
  };
  const WrapCase wrap_cases[] = {
      // section offset + 64 wraps.
      {kMax - 4, kBad, kBad},
      {kMax - 63, kBad, kBad},
      // section offset + 64 fits, the end of the first buffer wraps.
      {kMax - 64, kBad, kBad},
      {kMax - 68, kBad, kBad},
      {kMax - 71, kBad, kBad},
      // The first buffer ends exactly at the last offset.
      {kMax - 72, kLiteRtStatusOk, kBad},
      // The second buffer: offset fits, end wraps; then ends at the last
      // offset.
      {kMax - 200, kLiteRtStatusOk, kBad},
      {kMax - 207, kLiteRtStatusOk, kBad},
      {kMax - 208, kLiteRtStatusOk, kLiteRtStatusOk},
  };
  for (const WrapCase& c : wrap_cases) {
    SCOPED_TRACE(kMax - c.section_offset);
    ScopedFile::PlatformFile platform_file = ScopedFile::kInvalidPlatformFile;
    auto loader = CreateScopedFileRangeLoader(
        model, kGroupName, path, c.section_offset, 256, &platform_file);
    ASSERT_NE(loader, nullptr);
    WeightFileRange first;
    EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &first),
              c.first);
    if (c.first == kLiteRtStatusOk) {
      EXPECT_EQ(first.offset, c.section_offset + kRangeFirstOffset);
      EXPECT_LE(first.offset, kMax - first.length);
    }
    WeightFileRange second;
    EXPECT_EQ(
        loader->GetExternalWeightFileRange(kDuplicateExternalBufferId, &second),
        c.second);
    if (c.second == kLiteRtStatusOk) {
      EXPECT_EQ(second.offset, c.section_offset + kRangeSecondOffset);
      EXPECT_LE(second.offset, kMax - second.length);
    }
  }

  // The same for a group that is a file of its own, where the offset and the
  // length of a buffer are whatever the model says: [2^64 - 5, +8) wraps,
  // [2^64 - 9, +8) ends at the last offset.
  auto wrapping_model = BuildModelWithTwoExternalBuffers(
      "range_wrap.bin", kMax - 4, 8, kMax - 8, 8);
  auto wrapping_loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), wrapping_model.model(),
      /*model_directory=*/std::nullopt, /*scoped_weight_source=*/nullptr);
  ASSERT_NE(wrapping_loader, nullptr);
  WeightFileRange range;
  range.offset = 456;
  EXPECT_EQ(
      wrapping_loader->GetExternalWeightFileRange(kExternalBufferId, &range),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(range.offset, 456);
  EXPECT_EQ(wrapping_loader->GetExternalWeightFileRange(
                kDuplicateExternalBufferId, &range),
            kLiteRtStatusOk);
  EXPECT_EQ(range.offset, kMax - 8);
  EXPECT_EQ(range.length, 8);
}

TEST(ExternalWeightLoaderTest, FileRangeUnsupportedForUnnamedGroup) {
  // A group with an empty name is not a file, with or without a model
  // directory: the range must not come back empty-handed with an OK.
  auto model = BuildFileRangeModel("");
  for (const bool with_directory : {false, true}) {
    auto loader = CreateLiteRtWeightLoader(
        LrtGetRuntimeContext(), model.model(),
        with_directory ? std::optional<std::string>(::testing::TempDir())
                       : std::nullopt,
        /*scoped_weight_source=*/nullptr);
    ASSERT_NE(loader, nullptr);
    WeightFileRange range;
    range.offset = 456;
    EXPECT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &range),
              kLiteRtStatusErrorUnsupported);
    EXPECT_EQ(range.offset, 456);
    EXPECT_STREQ(range.path, "");
  }
}

TEST(ExternalWeightLoaderTest, FileRangeHonorsCallerStructSize) {
  constexpr absl::string_view kGroupName = "range_sized.bin";
  auto model = BuildFileRangeModel(kGroupName);
  auto loader = CreateLiteRtWeightLoader(LrtGetRuntimeContext(), model.model(),
                                         /*model_directory=*/std::nullopt,
                                         /*scoped_weight_source=*/nullptr);
  ASSERT_NE(loader, nullptr);

  // A caller built with a smaller struct (here: without offset and length)
  // gets the fields that it has, and nothing is written past them.
  WeightFileRange smaller;
  smaller.struct_size = offsetof(WeightFileRange, offset);
  smaller.offset = 456;
  smaller.length = 789;
  ASSERT_EQ(loader->GetExternalWeightFileRange(kExternalBufferId, &smaller),
            kLiteRtStatusOk);
  EXPECT_EQ(smaller.struct_size, offsetof(WeightFileRange, offset));
  EXPECT_STREQ(smaller.path, "range_sized.bin");
  EXPECT_EQ(smaller.offset, 456);
  EXPECT_EQ(smaller.length, 789);

  // A caller built with a larger struct keeps its size and its extra fields.
  struct LargerRange {
    WeightFileRange range;
    uint64_t added_later = 0xABCDEF;
  };
  LargerRange larger;
  larger.range.struct_size = sizeof(LargerRange);
  ASSERT_EQ(
      loader->GetExternalWeightFileRange(kExternalBufferId, &larger.range),
      kLiteRtStatusOk);
  EXPECT_EQ(larger.range.struct_size, sizeof(LargerRange));
  EXPECT_EQ(larger.range.offset, kRangeFirstOffset);
  EXPECT_EQ(larger.range.length, kRangeFirstLength);
  EXPECT_EQ(larger.added_later, 0xABCDEF);
}

TEST(ExternalWeightLoaderTest, FileRangeFromManyThreads) {
  constexpr absl::string_view kScopedGroupName = "range_threads_group";
  constexpr absl::string_view kPathGroupName = "range_threads.bin";
  constexpr uint64_t kSectionOffset = 8192;
  constexpr int kThreads = 8;
  constexpr int kCallsPerThread = 10000;
  const std::string contents(kSectionOffset + 256, 't');
  const std::string path =
      WriteWeightsFile("range_threads_scoped.bin", contents);
  auto scoped_model = BuildFileRangeModel(kScopedGroupName);
  auto path_model = BuildFileRangeModel(kPathGroupName);

  ScopedFile::PlatformFile platform_file = ScopedFile::kInvalidPlatformFile;
  auto scoped_loader =
      CreateScopedFileRangeLoader(scoped_model, kScopedGroupName, path,
                                  kSectionOffset, 256, &platform_file);
  ASSERT_NE(scoped_loader, nullptr);
  auto path_loader = CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), path_model.model(),
      /*model_directory=*/std::nullopt, /*scoped_weight_source=*/nullptr);
  ASSERT_NE(path_loader, nullptr);

  std::vector<int> failures(kThreads, 0);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kCallsPerThread; ++i) {
        const bool first = (i + t) % 2 == 0;
        const uint32_t id =
            first ? kExternalBufferId : kDuplicateExternalBufferId;
        const uint64_t offset = first ? kRangeFirstOffset : kRangeSecondOffset;
        const uint64_t length = first ? kRangeFirstLength : kRangeSecondLength;
        WeightFileRange scoped;
        if (scoped_loader->GetExternalWeightFileRange(id, &scoped) !=
                kLiteRtStatusOk ||
            scoped.offset != kSectionOffset + offset ||
            scoped.length != length ||
#if defined(_WIN32)
            scoped.os_file_handle != platform_file
#else
            scoped.fd != platform_file
#endif
        ) {
          ++failures[t];
        }
        WeightFileRange by_path;
        if (path_loader->GetExternalWeightFileRange(id, &by_path) !=
                kLiteRtStatusOk ||
            by_path.offset != offset || by_path.length != length ||
            std::string_view(by_path.path) != kPathGroupName) {
          ++failures[t];
        }
        WeightFileRange unknown;
        if (path_loader->GetExternalWeightFileRange(1234, &unknown) !=
            kLiteRtStatusErrorNotFound) {
          ++failures[t];
        }
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(failures[t], 0) << "thread " << t;
  }
}

// A loader that implements only what the interface makes it implement, as one
// built before GetExternalWeightFileRange() was added.
class MinimalWeightLoader : public WeightLoader {
 public:
  absl::Span<const WeightInfo> GetWeightInfo() const override { return {}; }
  LiteRtStatus PrepareAccess(const WeightAccessRequest& request,
                             LiteRtEnvironmentT* env) override {
    return kLiteRtStatusOk;
  }
  LiteRtStatus PrepareAccessForBuffer(uint32_t external_buffer_id,
                                      const WeightAccessRequest& request,
                                      LiteRtEnvironmentT* env) override {
    return kLiteRtStatusOk;
  }
  const WeightInfo* FindWeightInfoByBuffer(
      uint32_t external_buffer_id) const override {
    return nullptr;
  }
  uint32_t GetCanonicalExternalBufferId(
      uint32_t external_buffer_id) const override {
    return external_buffer_id;
  }
  LiteRtStatus SetExternalWeightByBuffer(uint32_t external_buffer_id,
                                         WeightAccess access) override {
    return kLiteRtStatusOk;
  }
  const WeightAccess* GetExternalWeightByBuffer(
      uint32_t external_buffer_id) const override {
    return nullptr;
  }
  LiteRtStatus DiscardExternalWeightByBuffer(
      uint32_t external_buffer_id) override {
    return kLiteRtStatusOk;
  }
  LiteRtStatus ReleaseExternalWeightByBuffer(
      uint32_t external_buffer_id) override {
    return kLiteRtStatusOk;
  }
};

TEST(WeightLoaderAbiTest, DefaultImplementationIsUnsupported) {
  MinimalWeightLoader minimal;
  WeightLoader& loader = minimal;
  WeightFileRange range;
  range.fd = 123;
  range.offset = 456;
  EXPECT_EQ(loader.GetExternalWeightFileRange(kExternalBufferId, &range),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(loader.GetExternalWeightFileRange(0, nullptr),
            kLiteRtStatusErrorUnsupported);
  // The default touches nothing.
  EXPECT_EQ(range.fd, 123);
  EXPECT_EQ(range.offset, 456);
}

TEST(WeightLoaderAbiTest, WeightFileRangeHasAbiStableLayout) {
  static_assert(std::is_standard_layout_v<WeightFileRange>);
  static_assert(std::is_trivially_copyable_v<WeightFileRange>);
  static_assert(
      std::is_same_v<decltype(WeightFileRange::struct_size), uint32_t>);
  static_assert(std::is_same_v<decltype(WeightFileRange::fd), int>);
  static_assert(
      std::is_same_v<decltype(WeightFileRange::os_file_handle), void*>);
  static_assert(std::is_same_v<decltype(WeightFileRange::path), const char*>);
  static_assert(std::is_same_v<decltype(WeightFileRange::offset), uint64_t>);
  static_assert(std::is_same_v<decltype(WeightFileRange::length), uint64_t>);
  // The size comes first, and fields are only ever appended after `length`.
  static_assert(offsetof(WeightFileRange, struct_size) == 0);
  static_assert(offsetof(WeightFileRange, fd) == 4);
  static_assert(offsetof(WeightFileRange, os_file_handle) == 8);
  static_assert(offsetof(WeightFileRange, offset) <
                offsetof(WeightFileRange, length));
  static_assert(offsetof(WeightFileRange, length) + sizeof(uint64_t) ==
                sizeof(WeightFileRange));

  // A default range names no file, and its path is never null.
  WeightFileRange range;
  EXPECT_EQ(range.struct_size, sizeof(WeightFileRange));
  EXPECT_EQ(range.fd, -1);
  EXPECT_EQ(range.os_file_handle, nullptr);
  ASSERT_NE(range.path, nullptr);
  EXPECT_STREQ(range.path, "");
  EXPECT_EQ(range.offset, 0);
  EXPECT_EQ(range.length, 0);
}

}  // namespace
}  // namespace weight_loader
