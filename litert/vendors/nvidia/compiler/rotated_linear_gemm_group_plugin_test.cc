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

#include "litert/vendors/nvidia/compiler/rotated_linear_gemm_group_plugin.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"
#include "litert/vendors/nvidia/compiler/tensorrt_rtx_plugin_compat.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm_reference.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_reference.h"

namespace litert::nvidia {
namespace {

namespace gemm_ref = rotated_linear_gemm_reference;
namespace prologue_ref = rotated_linear_prologue_reference;

class TestLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) {
      ADD_FAILURE() << "TensorRT-RTX: " << message;
    }
  }
};

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

nvinfer1::PluginTensorDesc MakeTensorDesc(nvinfer1::DataType type,
                                          const nvinfer1::Dims& dims) {
  nvinfer1::PluginTensorDesc desc{};
  desc.dims = dims;
  desc.type = type;
  desc.format = nvinfer1::TensorFormat::kLINEAR;
  desc.scale = 1.0f;
  return desc;
}

nvinfer1::DynamicPluginTensorDesc MakeDynamicDesc(nvinfer1::DataType type,
                                                  const nvinfer1::Dims& dims,
                                                  const nvinfer1::Dims& max) {
  nvinfer1::DynamicPluginTensorDesc desc{};
  desc.desc = MakeTensorDesc(type, dims);
  desc.min = dims;
  desc.max = max;
  return desc;
}

// Valid 2-key, 3-member, 2-output spec for columns=128:
//   input 0: x BF16 [..., 128]
//   input 1: rot_d FP32 [16, 16]
//   input 2: rot_m FP32 [8, 8]
//   input 3: weights A INT8 (members 0 & 1, 2048 bytes >= max(512, 1536))
//   input 4: weights B INT8 (member 2, 2560 bytes)
//   input 5: FP32 [scales (60) | weight_sums (60)] = 120 floats
RotatedLinearGroupSpec MakeValidGemmGroupSpec() {
  RotatedLinearGroupSpec spec;
  spec.columns = 128;
  spec.num_inputs = 6;
  spec.keys = {
      {/*d=*/16, /*two_stage=*/true, /*rot_d_input=*/1, /*rot_m_input=*/2,
       /*tiles=*/4},  // tiles ignored by prefill GEMM group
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

TEST(RotatedLinearGemmGroupPluginTest, FieldRoundTripAndCreatorRejects) {
  EnsureRotatedLinearGemmGroupPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaRotatedLinearGemmGroup", "1",
                                      ""));
  ASSERT_NE(creator, nullptr);

  const RotatedLinearGroupSpec valid = MakeValidGemmGroupSpec();
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGemmGroupPlugin(valid));
  ASSERT_NE(plugin, nullptr);

  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(runtime, nullptr);
  const nvinfer1::PluginFieldCollection* fields =
      runtime->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  EXPECT_EQ(fields->nbFields, 20);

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

  // Verify data type inference.
  const nvinfer1::DataType in_types[6] = {
      nvinfer1::DataType::kBF16,  nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kINT8,
      nvinfer1::DataType::kINT8,  nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType out_types[2] = {nvinfer1::DataType::kINT32,
                                     nvinfer1::DataType::kINT32};
  EXPECT_EQ(build->getOutputDataTypes(out_types, 2, in_types, 6), 0);
  EXPECT_EQ(out_types[0], nvinfer1::DataType::kBF16);
  EXPECT_EQ(out_types[1], nvinfer1::DataType::kBF16);

  const nvinfer1::DataType bad_in_types[6] = {
      nvinfer1::DataType::kBF16,  nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kINT64,
      nvinfer1::DataType::kINT8,  nvinfer1::DataType::kFLOAT};
  EXPECT_NE(build->getOutputDataTypes(out_types, 2, bad_in_types, 6), 0);

  // Workspace size matches
  // LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys (only rotated
  // keys reserve BF16 integer staging) and rounds dynamic max rows down to a
  // multiple of 128 so smaller valid runtime shapes fit.
  EXPECT_EQ(build->getWorkspaceSize(nullptr, 0, nullptr, 0), 0u);
  const LiteRtNvidiaRotatedLinearPrefillKey mixed_keys[2] = {
      {16, 1, nullptr, nullptr},
      {0, 0, nullptr, nullptr},
  };
  const nvinfer1::Dims x_dims{3, {1, 256, 128}};
  const nvinfer1::DynamicPluginTensorDesc dyn_in[6] = {
      MakeDynamicDesc(nvinfer1::DataType::kBF16, x_dims, x_dims),
      MakeDynamicDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {16, 16}},
                      nvinfer1::Dims{2, {16, 16}}),
      MakeDynamicDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {8, 8}},
                      nvinfer1::Dims{2, {8, 8}}),
      MakeDynamicDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {2048}},
                      nvinfer1::Dims{1, {2048}}),
      MakeDynamicDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {2560}},
                      nvinfer1::Dims{1, {2560}}),
      MakeDynamicDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {120}},
                      nvinfer1::Dims{1, {120}}),
  };
  const nvinfer1::DynamicPluginTensorDesc dyn_out[2] = {
      MakeDynamicDesc(nvinfer1::DataType::kBF16,
                      nvinfer1::Dims{3, {1, 256, 40}},
                      nvinfer1::Dims{3, {1, 256, 40}}),
      MakeDynamicDesc(nvinfer1::DataType::kBF16,
                      nvinfer1::Dims{3, {1, 256, 20}},
                      nvinfer1::Dims{3, {1, 256, 20}}),
  };
  const size_t expected_mixed_ws =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(256, 128,
                                                                 mixed_keys, 2);
  EXPECT_EQ(build->getWorkspaceSize(dyn_in, 6, dyn_out, 2), expected_mixed_ws);
  EXPECT_LT(expected_mixed_ws,
            LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(256, 128, 2));
  {
    nvinfer1::DynamicPluginTensorDesc non_tile_max[6];
    std::copy(std::begin(dyn_in), std::end(dyn_in), std::begin(non_tile_max));
    non_tile_max[0] = MakeDynamicDesc(nvinfer1::DataType::kBF16,
                                      nvinfer1::Dims{3, {1, -1, 128}},
                                      nvinfer1::Dims{3, {1, 300, 128}});
    EXPECT_EQ(build->getWorkspaceSize(non_tile_max, 6, dyn_out, 2),
              expected_mixed_ws);
  }

  // Unrotated-only group skips BF16 integer staging and uses smaller workspace.
  RotatedLinearGroupSpec unrot;
  unrot.columns = 128;
  unrot.num_inputs = 3;
  unrot.keys = {{0, false, -1, -1, 0}};
  unrot.members = {{0, 4, 32, false, 1, 0, 0, 0, 0, 0}};
  unrot.output_widths = {32};
  std::unique_ptr<nvinfer1::IPluginV3> unrot_plugin(
      CreateRotatedLinearGemmGroupPlugin(unrot));
  ASSERT_NE(unrot_plugin, nullptr);
  auto* unrot_build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      unrot_plugin->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kBUILD));
  const nvinfer1::DynamicPluginTensorDesc unrot_in[3] = {
      MakeDynamicDesc(nvinfer1::DataType::kBF16, nvinfer1::Dims{2, {128, 128}},
                      nvinfer1::Dims{2, {128, 128}}),
      MakeDynamicDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {2048}},
                      nvinfer1::Dims{1, {2048}}),
      MakeDynamicDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {64}},
                      nvinfer1::Dims{1, {64}}),
  };
  const nvinfer1::DynamicPluginTensorDesc unrot_out[1] = {
      MakeDynamicDesc(nvinfer1::DataType::kBF16, nvinfer1::Dims{2, {128, 32}},
                      nvinfer1::Dims{2, {128, 32}}),
  };
  const LiteRtNvidiaRotatedLinearPrefillKey unrot_key = {0, 0, nullptr,
                                                         nullptr};
  const size_t expected_unrot_ws =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(128, 128,
                                                                 &unrot_key, 1);
  EXPECT_EQ(unrot_build->getWorkspaceSize(unrot_in, 3, unrot_out, 1),
            expected_unrot_ws);
  EXPECT_LT(expected_unrot_ws,
            LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(128, 128, 1));

  // Creator rejects: null, missing field, duplicate field, wrong type, wrong
  // array length.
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
    ASSERT_STREQ(bad_len[5].name, "key_d");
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
    bad.columns = 64;  // not a multiple of 128
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.columns = 8320;  // exceeds 8192
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.output_fp32 = {true, false};  // FP32 outputs unsupported in C2
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto ok = valid;
    ok.output_fp32 = {false, false};  // explicit all-BF16 accepted
    std::unique_ptr<nvinfer1::IPluginV3> p(
        CreateRotatedLinearGemmGroupPlugin(ok));
    EXPECT_NE(p, nullptr);
  }
  {
    auto bad = valid;
    bad.members[1].centered = true;  // INT4 cannot be centered
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.keys[1].two_stage = true;  // d == 0 cannot be two_stage
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.keys[0].d = 24;  // does not divide 128
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[0].output_offset = 4;  // overlap / gap
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.output_widths[0] = 44;  // uncovered trailing columns
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[0].weight_input = 1;  // collides with rot_d FP32 input
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[0].holder_granule = 16;  // conflicts with member 1's granule 0
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].holder_granule = 24;  // not a power of two
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].holder_granule = 16;
    bad.members[2].weight_offset = 8;  // not 16-byte aligned
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].weight_offset = 16;  // non-zero offset without holder
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.members[2].key = 0;  // key 1 becomes orphan
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
  {
    auto bad = valid;
    bad.num_inputs = 7;  // unused input index
    EXPECT_EQ(CreateRotatedLinearGemmGroupPlugin(bad), nullptr);
  }
}

TEST(RotatedLinearGemmGroupPluginTest, AliasingAndShapeGuards) {
  const RotatedLinearGroupSpec spec = MakeValidGemmGroupSpec();
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGemmGroupPlugin(spec));
  ASSERT_NE(plugin, nullptr);
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  auto* runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  ASSERT_NE(build, nullptr);
  ASSERT_NE(runtime, nullptr);

  const nvinfer1::PluginTensorDesc in_desc[6] = {
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 128, 128}}),
      MakeTensorDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {16, 16}}),
      MakeTensorDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {8, 8}}),
      MakeTensorDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {2048}}),
      MakeTensorDesc(nvinfer1::DataType::kINT8, nvinfer1::Dims{1, {2560}}),
      MakeTensorDesc(nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {120}}),
  };
  const nvinfer1::PluginTensorDesc out_desc[2] = {
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 128, 40}}),
      MakeTensorDesc(nvinfer1::DataType::kBF16,
                     nvinfer1::Dims{3, {1, 128, 20}}),
  };
  EXPECT_EQ(runtime->onShapeChange(in_desc, 6, out_desc, 2), 0);

  // configurePlugin checks concrete rows % 128 and scales+sums >= 2*C.
  nvinfer1::DynamicPluginTensorDesc dyn_in[6];
  for (int i = 0; i < 6; ++i) {
    dyn_in[i] =
        MakeDynamicDesc(in_desc[i].type, in_desc[i].dims, in_desc[i].dims);
  }
  nvinfer1::DynamicPluginTensorDesc dyn_out[2];
  for (int o = 0; o < 2; ++o) {
    dyn_out[o] =
        MakeDynamicDesc(out_desc[o].type, out_desc[o].dims, out_desc[o].dims);
  }
  EXPECT_EQ(build->configurePlugin(dyn_in, 6, dyn_out, 2), 0);
  {
    nvinfer1::DynamicPluginTensorDesc dyn_ok_in[6];
    nvinfer1::DynamicPluginTensorDesc dyn_ok_out[2];
    std::copy(std::begin(dyn_in), std::end(dyn_in), std::begin(dyn_ok_in));
    std::copy(std::begin(dyn_out), std::end(dyn_out), std::begin(dyn_ok_out));
    dyn_ok_in[0].desc.dims = nvinfer1::Dims{3, {1, -1, 128}};
    dyn_ok_out[0].desc.dims = nvinfer1::Dims{3, {1, -1, 40}};
    dyn_ok_out[1].desc.dims = nvinfer1::Dims{3, {1, -1, 20}};
    EXPECT_EQ(build->configurePlugin(dyn_ok_in, 6, dyn_ok_out, 2), 0);
  }
  {
    nvinfer1::DynamicPluginTensorDesc bad_in[6];
    std::copy(std::begin(dyn_in), std::end(dyn_in), std::begin(bad_in));
    bad_in[5].desc.dims = nvinfer1::Dims{1, {60}};  // missing weight_sums
    EXPECT_NE(build->configurePlugin(bad_in, 6, dyn_out, 2), 0);
  }
  {
    nvinfer1::DynamicPluginTensorDesc bad_in[6];
    nvinfer1::DynamicPluginTensorDesc bad_out[2];
    std::copy(std::begin(dyn_in), std::end(dyn_in), std::begin(bad_in));
    std::copy(std::begin(dyn_out), std::end(dyn_out), std::begin(bad_out));
    bad_in[0].desc.dims = nvinfer1::Dims{3, {1, 100, 128}};
    bad_out[0].desc.dims = nvinfer1::Dims{3, {1, 100, 40}};
    bad_out[1].desc.dims = nvinfer1::Dims{3, {1, 100, 20}};
    EXPECT_NE(build->configurePlugin(bad_in, 6, bad_out, 2), 0);
  }

  // Non-multiple-of-128 rows rejected by onShapeChange.
  for (const int32_t bad_rows : {1, 8, 130}) {
    nvinfer1::PluginTensorDesc bad_in[6];
    std::copy(std::begin(in_desc), std::end(in_desc), std::begin(bad_in));
    bad_in[0].dims = nvinfer1::Dims{3, {1, bad_rows, 128}};
    nvinfer1::PluginTensorDesc bad_out[2];
    std::copy(std::begin(out_desc), std::end(out_desc), std::begin(bad_out));
    bad_out[0].dims = nvinfer1::Dims{3, {1, bad_rows, 40}};
    bad_out[1].dims = nvinfer1::Dims{3, {1, bad_rows, 20}};
    EXPECT_NE(runtime->onShapeChange(bad_in, 6, bad_out, 2), 0);
  }
  // Scales-only (C instead of 2*C) rejected by onShapeChange.
  {
    nvinfer1::PluginTensorDesc short_scales[6];
    std::copy(std::begin(in_desc), std::end(in_desc), std::begin(short_scales));
    short_scales[5].dims = nvinfer1::Dims{1, {60}};
    EXPECT_NE(runtime->onShapeChange(short_scales, 6, out_desc, 2), 0);
  }

  // Distinct dummy host buffers spaced cleanly to test guards before launch.
  const size_t ws_bytes =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(128, 128, 2);
  ASSERT_GT(ws_bytes, 0u);
  constexpr size_t kSlotBytes = 65536;
  std::vector<uint8_t> slot_storage(8 * kSlotBytes + 256, 0);
  const uintptr_t slot_base =
      (reinterpret_cast<uintptr_t>(slot_storage.data()) + 255u) &
      ~uintptr_t{255};
  uint8_t* buf[8];
  for (int i = 0; i < 8; ++i) {
    buf[i] = reinterpret_cast<uint8_t*>(slot_base + i * kSlotBytes);
  }
  std::vector<uint8_t> ws_storage(ws_bytes + 256, 0);
  const uintptr_t ws_addr =
      (reinterpret_cast<uintptr_t>(ws_storage.data()) + 255u) & ~uintptr_t{255};
  void* ws = reinterpret_cast<void*>(ws_addr);

  const void* inputs[6] = {buf[0], buf[1], buf[2], buf[3], buf[4], buf[5]};
  void* outputs[2] = {buf[6], buf[7]};

  // Null workspace rejected.
  EXPECT_NE(
      runtime->enqueue(in_desc, out_desc, inputs, outputs, nullptr, nullptr),
      0);
  // Misaligned workspace rejected.
  EXPECT_NE(runtime->enqueue(in_desc, out_desc, inputs, outputs,
                             static_cast<uint8_t*>(ws) + 4, nullptr),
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
  // Misaligned constant weights rejected before kernel launch.
  {
    const void* unaligned_in[6] = {buf[0],     buf[1], buf[2],
                                   buf[3] + 1, buf[4], buf[5]};
    EXPECT_NE(
        runtime->enqueue(in_desc, out_desc, unaligned_in, outputs, ws, nullptr),
        0);
  }
}

TEST(RotatedLinearGemmGroupPluginTest,
     HolderAndConstantMembersMatchDirectKernelBitForBit) {
  if (!LiteRtNvidiaRotatedLinearGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 86 KB of "
                    "shared memory per block.";
  }
  EnsureRotatedLinearGemmGroupPluginRegistered();

  // Exercises:
  //   - rows = 128, columns = 256
  //   - 2 keys: key 0 two-stage rotated (d = 16, m = 16), key 1 unrotated
  //   - 4 members across 2 outputs, mixing INT64 holder-backed and INT8
  //     constant-backed weights and all three widths (2, 4, 8):
  //       m0: key 0, INT2 centered, holder A @ w0_off,  out 0 [0, 96)
  //       m1: key 0, INT4,          INT8 const,         out 0 [96, 226)
  //       m2: key 1, INT8,          holder A @ w2_off,  out 0 [226, 233)
  //       m3: key 0, INT2 plain,    INT8 const,         out 1 [0, 64)
  //   - Engine build, serialize, deserialize, plain & CUDA-graph replay, and
  //     bit-for-bit equality against
  //     LiteRtNvidiaLaunchRotatedLinearPrefillGroup called directly and against
  //     the host reference.
  constexpr int32_t kRows = 128;
  constexpr int32_t kColumns = 256;
  constexpr int32_t kD = 16;
  constexpr int32_t kM = kColumns / kD;  // 16
  constexpr int64_t kGranule = 16;
  constexpr int32_t kCh0 = 96;
  constexpr int32_t kCh1 = 130;
  constexpr int32_t kCh2 = 7;
  constexpr int32_t kCh3 = 64;
  constexpr int32_t kOut0 = kCh0 + kCh1 + kCh2;
  constexpr int32_t kOut1 = kCh3;
  constexpr int32_t kTotalChannels = kCh0 + kCh1 + kCh2 + kCh3;

  const int64_t w0_bytes = static_cast<int64_t>(kCh0) * kColumns * 2 / 8;
  const int64_t w1_bytes = static_cast<int64_t>(kCh1) * kColumns * 4 / 8;
  const int64_t w2_bytes = static_cast<int64_t>(kCh2) * kColumns * 8 / 8;
  const int64_t w3_bytes = static_cast<int64_t>(kCh3) * kColumns * 2 / 8;

  const int64_t w0_off = 128;
  const int64_t w2_off = (w0_off + w0_bytes + 127) / 128 * 128;
  const int64_t seg_a_bytes = (w2_off + w2_bytes + 127) / 128 * 128;

  std::vector<uint64_t> holder_a((seg_a_bytes + kGranule) / 8,
                                 0x5a5a5a5a5a5a5a5aull);
  auto* ha_bytes = reinterpret_cast<uint8_t*>(holder_a.data());
  std::vector<uint8_t> w1_const(static_cast<size_t>(w1_bytes));
  std::vector<uint8_t> w3_const(static_cast<size_t>(w3_bytes));

  uint32_t state = 20261210u;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (int64_t i = 0; i < w0_bytes; ++i) {
    ha_bytes[w0_off + i] = static_cast<uint8_t>(next());
  }
  for (uint8_t& b : w1_const) b = static_cast<uint8_t>(next());
  for (int64_t i = 0; i < w2_bytes; ++i) {
    ha_bytes[w2_off + i] = static_cast<uint8_t>(next());
  }
  for (uint8_t& b : w3_const) b = static_cast<uint8_t>(next());

  std::vector<float> rot_d(kD * kD);
  for (float& v : rot_d) {
    v = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }
  std::vector<float> rot_m(kM * kM);
  for (float& v : rot_m) {
    v = (static_cast<float>(next() % 1024) / 512.0f - 1.0f) * 0.25f;
  }

  std::vector<float> scales_and_sums(static_cast<size_t>(kTotalChannels) * 2);
  for (int32_t i = 0; i < kTotalChannels; ++i) {
    const float mag = 0.004f + static_cast<float>(next() % 64) / 2048.0f;
    scales_and_sums[i] = (i % 7 == 5) ? -mag : mag;
  }
  float* sums = scales_and_sums.data() + kTotalChannels;
  gemm_ref::RotatedLinearGemmWeightSums(ha_bytes + w0_off, 2, kCh0, kColumns,
                                        sums);
  gemm_ref::RotatedLinearGemmWeightSums(w1_const.data(), 4, kCh1, kColumns,
                                        sums + kCh0);
  gemm_ref::RotatedLinearGemmWeightSums(ha_bytes + w2_off, 8, kCh2, kColumns,
                                        sums + kCh0 + kCh1);
  gemm_ref::RotatedLinearGemmWeightSums(w3_const.data(), 2, kCh3, kColumns,
                                        sums + kCh0 + kCh1 + kCh2);

  std::vector<uint16_t> x_bf16(static_cast<size_t>(kRows) * kColumns);
  for (int32_t r = 0; r < kRows; ++r) {
    const float dc = (r % 8 == 3) ? 0.0f : 0.25f * static_cast<float>(r % 7);
    for (int32_t c = 0; c < kColumns; ++c) {
      float v = (r % 8 == 3)
                    ? 0.0f
                    : dc + static_cast<float>(next() % 1024) / 512.0f - 1.0f;
      if ((r * kColumns + c) % 131 == 0) v *= 16.0f;
      x_bf16[static_cast<size_t>(r) * kColumns + c] =
          gemm_ref::FloatToBf16Bits(v);
    }
  }

  // Inputs:
  //   0: x BF16 [1, 128, 256]
  //   1: rot_d FP32 [16, 16]
  //   2: rot_m FP32 [16, 16]
  //   3: holder_a INT64 (members 0 & 2)
  //   4: w1_const INT8 (member 1)
  //   5: w3_const INT8 (member 3)
  //   6: scales_and_sums FP32 [2 * kTotalChannels]
  RotatedLinearGroupSpec spec;
  spec.columns = kColumns;
  spec.num_inputs = 7;
  spec.keys = {
      {/*d=*/kD, /*two_stage=*/true, /*rot_d_input=*/1, /*rot_m_input=*/2,
       /*tiles=*/0},
      {/*d=*/0, /*two_stage=*/false, /*rot_d_input=*/-1, /*rot_m_input=*/-1,
       /*tiles=*/0},
  };
  spec.members = {
      {/*key=*/0, /*bit_width=*/2, /*channels=*/kCh0, /*centered=*/true,
       /*weight_input=*/3, /*weight_offset=*/w0_off,
       /*holder_granule=*/kGranule, /*scale_offset=*/0, /*output_index=*/0,
       /*output_offset=*/0},
      {/*key=*/0, /*bit_width=*/4, /*channels=*/kCh1, /*centered=*/false,
       /*weight_input=*/4, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/kCh0, /*output_index=*/0, /*output_offset=*/kCh0},
      {/*key=*/1, /*bit_width=*/8, /*channels=*/kCh2, /*centered=*/false,
       /*weight_input=*/3, /*weight_offset=*/w2_off,
       /*holder_granule=*/kGranule, /*scale_offset=*/kCh0 + kCh1,
       /*output_index=*/0, /*output_offset=*/kCh0 + kCh1},
      {/*key=*/0, /*bit_width=*/2, /*channels=*/kCh3, /*centered=*/false,
       /*weight_input=*/5, /*weight_offset=*/0, /*holder_granule=*/0,
       /*scale_offset=*/kCh0 + kCh1 + kCh2, /*output_index=*/1,
       /*output_offset=*/0},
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
  auto* w1_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(w1_const.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, w1_const.data(),
                        static_cast<int64_t>(w1_const.size())});
  auto* w3_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(w3_const.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kINT8, w3_const.data(),
                        static_cast<int64_t>(w3_const.size())});
  auto* sc_layer = network->addConstant(
      nvinfer1::Dims{1, {static_cast<int64_t>(scales_and_sums.size())}},
      nvinfer1::Weights{nvinfer1::DataType::kFLOAT, scales_and_sums.data(),
                        static_cast<int64_t>(scales_and_sums.size())});
  ASSERT_NE(x_in, nullptr);
  ASSERT_NE(rd_layer, nullptr);
  ASSERT_NE(rm_layer, nullptr);
  ASSERT_NE(ha_layer, nullptr);
  ASSERT_NE(w1_layer, nullptr);
  ASSERT_NE(w3_layer, nullptr);
  ASSERT_NE(sc_layer, nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateRotatedLinearGemmGroupPlugin(spec));
  ASSERT_NE(plugin, nullptr);
  nvinfer1::ITensor* inputs[] = {x_in,
                                 rd_layer->getOutput(0),
                                 rm_layer->getOutput(0),
                                 ha_layer->getOutput(0),
                                 w1_layer->getOutput(0),
                                 w3_layer->getOutput(0),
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

  const size_t out0_elems = static_cast<size_t>(kRows) * kOut0;
  const size_t out1_elems = static_cast<size_t>(kRows) * kOut1;
  auto d_x = Upload(x_bf16);
  auto d_out0 = AllocateCuda(out0_elems * sizeof(uint16_t));
  auto d_out1 = AllocateCuda(out1_elems * sizeof(uint16_t));
  ASSERT_TRUE(context->setTensorAddress("x", d_x.get()));
  ASSERT_TRUE(context->setTensorAddress("out0", d_out0.get()));
  ASSERT_TRUE(context->setTensorAddress("out1", d_out1.get()));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Uncaptured plugin execution.
  ASSERT_EQ(cudaMemsetAsync(d_out0.get(), 0xa5, out0_elems * sizeof(uint16_t),
                            stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(d_out1.get(), 0xa5, out1_elems * sizeof(uint16_t),
                            stream),
            cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> plugin_out0(out0_elems);
  std::vector<uint16_t> plugin_out1(out1_elems);
  ASSERT_EQ(cudaMemcpy(plugin_out0.data(), d_out0.get(),
                       out0_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(plugin_out1.data(), d_out1.get(),
                       out1_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);

  // CUDA graph capture & replay must match plain execution bit-for-bit.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  ASSERT_TRUE(context->enqueueV3(stream));
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(d_out0.get(), 0x5a, out0_elems * sizeof(uint16_t),
                            stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(d_out1.get(), 0x5a, out1_elems * sizeof(uint16_t),
                            stream),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> replay_out0(out0_elems);
  std::vector<uint16_t> replay_out1(out1_elems);
  ASSERT_EQ(cudaMemcpy(replay_out0.data(), d_out0.get(),
                       out0_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(replay_out1.data(), d_out1.get(),
                       out1_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(replay_out0, plugin_out0);
  EXPECT_EQ(replay_out1, plugin_out1);

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);

  // Direct call to LiteRtNvidiaLaunchRotatedLinearPrefillGroup must match
  // the plugin output bit-for-bit.
  auto d_rot_d = Upload(rot_d);
  auto d_rot_m = Upload(rot_m);
  std::vector<uint8_t> w0_vec(ha_bytes + w0_off, ha_bytes + w0_off + w0_bytes);
  std::vector<uint8_t> w2_vec(ha_bytes + w2_off, ha_bytes + w2_off + w2_bytes);
  auto d_w0 = Upload(w0_vec);
  auto d_w1 = Upload(w1_const);
  auto d_w2 = Upload(w2_vec);
  auto d_w3 = Upload(w3_const);
  auto d_scales_sums = Upload(scales_and_sums);
  auto d_direct0 = AllocateCuda(out0_elems * sizeof(uint16_t));
  auto d_direct1 = AllocateCuda(out1_elems * sizeof(uint16_t));
  const size_t ws_bytes =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(kRows, kColumns, 2);
  auto d_ws = AllocateCuda(ws_bytes);
  ASSERT_EQ(cudaMemset(d_ws.get(), 0xa5, ws_bytes), cudaSuccess);

  const LiteRtNvidiaRotatedLinearPrefillKey direct_keys[2] = {
      {kD, 1, static_cast<const float*>(d_rot_d.get()),
       static_cast<const float*>(d_rot_m.get())},
      {0, 0, nullptr, nullptr},
  };
  const float* d_sc = static_cast<const float*>(d_scales_sums.get());
  const float* d_ws_sums = d_sc + kTotalChannels;
  const LiteRtNvidiaRotatedLinearGemmMember direct_members[4] = {
      {0, 2, static_cast<const uint8_t*>(d_w0.get()), d_sc, d_ws_sums,
       d_direct0.get(), kCh0, kOut0, 0, 1, 0},
      {0, 4, static_cast<const uint8_t*>(d_w1.get()), d_sc + kCh0,
       d_ws_sums + kCh0, d_direct0.get(), kCh1, kOut0, kCh0, 0, 0},
      {1, 8, static_cast<const uint8_t*>(d_w2.get()), d_sc + kCh0 + kCh1,
       d_ws_sums + kCh0 + kCh1, d_direct0.get(), kCh2, kOut0, kCh0 + kCh1, 0,
       0},
      {0, 2, static_cast<const uint8_t*>(d_w3.get()), d_sc + kCh0 + kCh1 + kCh2,
       d_ws_sums + kCh0 + kCh1 + kCh2, d_direct1.get(), kCh3, kOut1, 0, 0, 0},
  };
  ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
                d_x.get(), direct_keys, 2, direct_members, 4, kRows, kColumns,
                d_ws.get(), stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint16_t> direct_out0(out0_elems);
  std::vector<uint16_t> direct_out1(out1_elems);
  ASSERT_EQ(cudaMemcpy(direct_out0.data(), d_direct0.get(),
                       out0_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(direct_out1.data(), d_direct1.get(),
                       out1_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(plugin_out0, direct_out0);
  EXPECT_EQ(plugin_out1, direct_out1);

  cudaStreamDestroy(stream);

  // Also verify against the exact host reference bit-for-bit.
  const prologue_ref::Output key0_out = prologue_ref::RunPrologue(
      {kRows, kColumns, kD, 1, prologue_ref::kQuantMain,
       prologue_ref::kEmitInteger},
      x_bf16.data(), rot_d.data(), rot_m.data());
  const prologue_ref::Output key1_out = prologue_ref::RunPrologue(
      {kRows, kColumns, 0, 0, prologue_ref::kQuantMain,
       prologue_ref::kEmitInteger},
      x_bf16.data(), nullptr, nullptr);
  auto to_ints = [](const std::vector<uint16_t>& bits) {
    std::vector<int32_t> ints(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) {
      ints[i] =
          static_cast<int32_t>(std::lrint(gemm_ref::Bf16BitsToFloat(bits[i])));
    }
    return ints;
  };
  const std::vector<int32_t> k0_ints = to_ints(key0_out.activation_bf16);
  const std::vector<int32_t> k1_ints = to_ints(key1_out.activation_bf16);

  std::vector<uint16_t> ref_out0(out0_elems, 0);
  std::vector<uint16_t> ref_out1(out1_elems, 0);
  auto eval_member = [&](const std::vector<int32_t>& ints,
                         const prologue_ref::Output& kout,
                         const uint8_t* packed, int32_t bits, int32_t channels,
                         int32_t scale_off, bool centered,
                         std::vector<uint16_t>* dst, int32_t stride,
                         int32_t col_off) {
    std::vector<float> row_vals(channels);
    for (int32_t r = 0; r < kRows; ++r) {
      gemm_ref::RotatedLinearGemmReferenceRow(
          ints.data() + static_cast<size_t>(r) * kColumns, kout.row_scale[r],
          kout.row_sum[r], packed, bits, scales_and_sums.data() + scale_off,
          channels, kColumns, centered, row_vals.data());
      for (int32_t n = 0; n < channels; ++n) {
        (*dst)[static_cast<size_t>(r) * stride + col_off + n] =
            gemm_ref::FloatToBf16Bits(row_vals[n]);
      }
    }
  };
  eval_member(k0_ints, key0_out, ha_bytes + w0_off, 2, kCh0, 0, true, &ref_out0,
              kOut0, 0);
  eval_member(k0_ints, key0_out, w1_const.data(), 4, kCh1, kCh0, false,
              &ref_out0, kOut0, kCh0);
  eval_member(k1_ints, key1_out, ha_bytes + w2_off, 8, kCh2, kCh0 + kCh1, false,
              &ref_out0, kOut0, kCh0 + kCh1);
  eval_member(k0_ints, key0_out, w3_const.data(), 2, kCh3, kCh0 + kCh1 + kCh2,
              false, &ref_out1, kOut1, 0);
  EXPECT_EQ(plugin_out0, ref_out0);
  EXPECT_EQ(plugin_out1, ref_out1);
}

}  // namespace
}  // namespace litert::nvidia
