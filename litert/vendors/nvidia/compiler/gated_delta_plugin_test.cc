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

// The descriptors of the short convolution and gated delta block plugins,
// before anything reaches a device: the tensors they take, the workspace the
// block asks for, and their fields through an engine, a short convolution's
// built before its state had two layouts included.

#include "litert/vendors/nvidia/compiler/gated_delta_plugin.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>

#include <gtest/gtest.h>
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

namespace litert::nvidia {
namespace {

constexpr float kEps = 1e-6f;
constexpr float kNormEps = 1e-5f;
// A block of 24 value heads of 128 on 8 key heads of 128.
constexpr int32_t kKeyHeads = 8;
constexpr int32_t kValueHeads = 24;
constexpr int32_t kDim = 128;
constexpr int32_t kKeys = kKeyHeads * kDim;
constexpr int32_t kValues = kValueHeads * kDim;

LiteRtNvidiaGatedDeltaBlockParams BlockParams(int32_t tokens) {
  LiteRtNvidiaGatedDeltaBlockParams p = {};
  p.tokens = tokens;
  p.key_heads = kKeyHeads;
  p.value_heads = kValueHeads;
  p.key_dim = kDim;
  p.value_dim = kDim;
  p.eps = kEps;
  p.norm_eps = kNormEps;
  return p;
}

using Descriptors = std::array<nvinfer1::DynamicPluginTensorDesc, 7>;

// The tensors of the block over `tokens` rows: conv_out, zba, the constants,
// the state and the mask, then the rows it outputs and the state.
Descriptors BlockDescriptors(int32_t tokens) {
  Descriptors d{};
  const auto set = [&d](int i, const nvinfer1::Dims& dims) {
    d[i].desc.type = nvinfer1::DataType::kFLOAT;
    d[i].desc.format = nvinfer1::TensorFormat::kLINEAR;
    d[i].desc.dims = dims;
    d[i].min = d[i].opt = d[i].max = dims;
  };
  nvinfer1::Dims constants{};
  constants.nbDims = 1;
  constants.d[0] = 2 * kValueHeads + kDim;
  set(0, nvinfer1::Dims3{1, tokens, 2 * kKeys + kValues});
  set(1, nvinfer1::Dims3{1, tokens, kValues + 2 * kValueHeads});
  set(2, constants);
  set(3, nvinfer1::Dims4{1, kValueHeads, kDim, kDim});
  set(4, nvinfer1::Dims2{1, tokens});
  set(5, nvinfer1::Dims3{1, tokens, kValues});
  set(6, nvinfer1::Dims4{1, kValueHeads, kDim, kDim});
  return d;
}

nvinfer1::IPluginV3OneBuild* Build(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
}

nvinfer1::IPluginV3OneRuntime* Runtime(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
}

const nvinfer1::PluginFieldCollection* Fields(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
             plugin->getCapabilityInterface(
                 nvinfer1::PluginCapabilityType::kRUNTIME))
      ->getFieldsToSerialize();
}

int32_t Field(const nvinfer1::PluginFieldCollection* fields, int i) {
  return *static_cast<const int32_t*>(fields->fields[i].data);
}

int32_t Bits(float value) {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

nvinfer1::IPluginCreatorV3One* Creator(const char* name) {
  return static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator(name, "1", ""));
}

TEST(GatedDeltaBlockPluginTest, TakesTheHeadsOfTheKernel) {
  EXPECT_NE(std::unique_ptr<nvinfer1::IPluginV3>(
                CreateGatedDeltaBlockPlugin(BlockParams(1), false)),
            nullptr);
  LiteRtNvidiaGatedDeltaBlockParams p = BlockParams(1);
  p.key_dim = 96;
  EXPECT_EQ(CreateGatedDeltaBlockPlugin(p, false), nullptr);
  p = BlockParams(1);
  p.value_heads = 20;  // not a multiple of the key heads
  EXPECT_EQ(CreateGatedDeltaBlockPlugin(p, false), nullptr);
  p = BlockParams(1);
  p.norm_eps = -1.0f;
  EXPECT_EQ(CreateGatedDeltaBlockPlugin(p, true), nullptr);
}

TEST(GatedDeltaBlockPluginTest, TakesFloat32WithOrWithoutAMask) {
  for (const bool has_mask : {false, true}) {
    const std::unique_ptr<nvinfer1::IPluginV3> plugin(
        CreateGatedDeltaBlockPlugin(BlockParams(1), has_mask));
    ASSERT_NE(plugin, nullptr);
    const int inputs = has_mask ? 5 : 4;
    Descriptors d = BlockDescriptors(1);
    // Without a mask the outputs follow the state.
    if (!has_mask) {
      d[4] = d[5];
      d[5] = d[6];
    }
    for (int i = 0; i < inputs + 2; ++i) {
      EXPECT_TRUE(Build(plugin.get())
                      ->supportsFormatCombination(i, d.data(), inputs, 2))
          << "mask " << has_mask << " tensor " << i;
    }
    // Not with the other count of inputs, and not conv_out in BF16.
    EXPECT_FALSE(Build(plugin.get())
                     ->supportsFormatCombination(0, d.data(), 9 - inputs, 2));
    d[0].desc.type = nvinfer1::DataType::kBF16;
    EXPECT_FALSE(
        Build(plugin.get())->supportsFormatCombination(0, d.data(), inputs, 2));
    const std::array<nvinfer1::DataType, 5> types = {
        nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kFLOAT,
        nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kFLOAT,
        nvinfer1::DataType::kFLOAT};
    std::array<nvinfer1::DataType, 2> outputs = {nvinfer1::DataType::kINT8,
                                                 nvinfer1::DataType::kINT8};
    EXPECT_EQ(Build(plugin.get())
                  ->getOutputDataTypes(outputs.data(), 2, types.data(), inputs),
              0);
    EXPECT_EQ(outputs[0], nvinfer1::DataType::kFLOAT);
    EXPECT_EQ(outputs[1], nvinfer1::DataType::kFLOAT);
  }
}

TEST(GatedDeltaBlockPluginTest, AsksForTheWorkspaceOfItsRows) {
  const std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateGatedDeltaBlockPlugin(BlockParams(1), /*has_mask=*/true));
  ASSERT_NE(plugin, nullptr);
  for (const int32_t tokens : {1, 16, 1024}) {
    const LiteRtNvidiaGatedDeltaBlockParams p = BlockParams(tokens);
    const size_t bytes = LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&p);
    ASSERT_GT(bytes, 0u);
    Descriptors d = BlockDescriptors(tokens);
    EXPECT_EQ(Build(plugin.get())->getWorkspaceSize(d.data(), 5, &d[5], 2),
              bytes)
        << tokens;
  }
}

TEST(GatedDeltaBlockPluginTest, AnEngineKeepsItsFields) {
  auto* creator = Creator("LiteRtNvidiaGatedDeltaBlock");
  ASSERT_NE(creator, nullptr);
  LiteRtNvidiaGatedDeltaBlockParams p = BlockParams(1);
  p.sigmoid_gate = 1;
  const std::unique_ptr<nvinfer1::IPluginV3> source(
      CreateGatedDeltaBlockPlugin(p, /*has_mask=*/true));
  ASSERT_NE(source, nullptr);
  const nvinfer1::PluginFieldCollection* fields = Fields(source.get());
  ASSERT_EQ(fields->nbFields, 8);
  const int32_t want[8] = {kKeyHeads,  kValueHeads,    kDim, kDim,
                           Bits(kEps), Bits(kNormEps), 1,    1};
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(Field(fields, i), want[i]) << fields->fields[i].name;
  }
  const std::unique_ptr<nvinfer1::IPluginV3> copy(
      creator->createPlugin("copy", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(copy, nullptr);
  const nvinfer1::PluginFieldCollection* copied = Fields(copy.get());
  ASSERT_EQ(copied->nbFields, 8);
  for (int i = 0; i < 8; ++i) {
    EXPECT_STREQ(copied->fields[i].name, fields->fields[i].name);
    EXPECT_EQ(Field(copied, i), want[i]) << fields->fields[i].name;
  }
}

// The short convolution keeps its layout in the field that held its SiLU
// alone: an engine built before has channels-first states.
TEST(ShortConvPluginTest, AnEngineKeepsTheLayoutAndOneBuiltBeforeHasTheFirst) {
  auto* creator = Creator("LiteRtNvidiaShortConv");
  ASSERT_NE(creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> last(CreateShortConvPlugin(
      /*channels=*/384, /*taps=*/4, /*silu=*/true, /*has_valid_len=*/true,
      /*channels_last=*/true));
  ASSERT_NE(last, nullptr);
  const nvinfer1::PluginFieldCollection* fields = Fields(last.get());
  ASSERT_EQ(fields->nbFields, 4);
  EXPECT_STREQ(fields->fields[2].name, "silu");
  EXPECT_EQ(Field(fields, 0), 384);
  EXPECT_EQ(Field(fields, 1), 4);
  EXPECT_EQ(Field(fields, 2), 3);  // SiLU and channels-last
  EXPECT_EQ(Field(fields, 3), 1);
  const std::unique_ptr<nvinfer1::IPluginV3> copy(
      creator->createPlugin("copy", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(copy, nullptr);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(Field(Fields(copy.get()), i), Field(fields, i))
        << fields->fields[i].name;
  }
  // A convolution without the SiLU keeps the layout's bit alone.
  const std::unique_ptr<nvinfer1::IPluginV3> delay(CreateShortConvPlugin(
      384, 4, /*silu=*/false, /*has_valid_len=*/false, /*channels_last=*/true));
  ASSERT_NE(delay, nullptr);
  EXPECT_EQ(Field(Fields(delay.get()), 2), 2);
  // What an engine built before the layouts holds: 1 for the SiLU.
  const std::unique_ptr<nvinfer1::IPluginV3> first(CreateShortConvPlugin(
      384, 4, /*silu=*/true, /*has_valid_len=*/false, /*channels_last=*/false));
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(Field(Fields(first.get()), 2), 1);
  const std::unique_ptr<nvinfer1::IPluginV3> old(creator->createPlugin(
      "old", Fields(first.get()), nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(old, nullptr);
  EXPECT_EQ(Field(Fields(old.get()), 2), 1);
}

TEST(ShortConvPluginTest, SerializesResidualScaleAndDynamicHeadsCompatibly) {
  auto* creator = Creator("LiteRtNvidiaShortConv");
  ASSERT_NE(creator, nullptr);

  // Static with residual_scale: 5 serialized fields, 3 or 4 inputs.
  const std::unique_ptr<nvinfer1::IPluginV3> stat(CreateShortConvPlugin(
      /*channels=*/1024, /*taps=*/4, /*silu=*/false, /*has_valid_len=*/false,
      /*channels_last=*/true, /*residual_scale=*/0.4472136f, /*num_heads=*/0));
  ASSERT_NE(stat, nullptr);
  const nvinfer1::PluginFieldCollection* stat_fields = Fields(stat.get());
  ASSERT_EQ(stat_fields->nbFields, 5);
  EXPECT_STREQ(stat_fields->fields[4].name, "residual_scale_bits");
  EXPECT_EQ(Field(stat_fields, 4), Bits(0.4472136f));
  const std::unique_ptr<nvinfer1::IPluginV3> stat_copy(creator->createPlugin(
      "stat_copy", stat_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(stat_copy, nullptr);
  ASSERT_EQ(Fields(stat_copy.get())->nbFields, 5);
  EXPECT_EQ(Field(Fields(stat_copy.get()), 4), Bits(0.4472136f));

  // Dynamic with residual_scale + num_heads + valid_len: 6 fields, 5 inputs.
  const std::unique_ptr<nvinfer1::IPluginV3> dyn(CreateShortConvPlugin(
      /*channels=*/1024, /*taps=*/4, /*silu=*/false, /*has_valid_len=*/true,
      /*channels_last=*/true, /*residual_scale=*/0.3333333f, /*num_heads=*/8));
  ASSERT_NE(dyn, nullptr);
  const nvinfer1::PluginFieldCollection* dyn_fields = Fields(dyn.get());
  ASSERT_EQ(dyn_fields->nbFields, 6);
  EXPECT_STREQ(dyn_fields->fields[4].name, "residual_scale_bits");
  EXPECT_STREQ(dyn_fields->fields[5].name, "num_heads");
  EXPECT_EQ(Field(dyn_fields, 4), Bits(0.3333333f));
  EXPECT_EQ(Field(dyn_fields, 5), 8);
  const std::unique_ptr<nvinfer1::IPluginV3> dyn_copy(creator->createPlugin(
      "dyn_copy", dyn_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(dyn_copy, nullptr);
  ASSERT_EQ(Fields(dyn_copy.get())->nbFields, 6);
  EXPECT_EQ(Field(Fields(dyn_copy.get()), 4), Bits(0.3333333f));
  EXPECT_EQ(Field(Fields(dyn_copy.get()), 5), 8);

  // Input types: 4 floats + trailing int32 valid_len.
  const std::array<nvinfer1::DataType, 5> types = {
      nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kFLOAT,
      nvinfer1::DataType::kINT32};
  std::array<nvinfer1::DataType, 2> outputs = {nvinfer1::DataType::kINT8,
                                               nvinfer1::DataType::kINT8};
  EXPECT_EQ(
      Build(dyn.get())->getOutputDataTypes(outputs.data(), 2, types.data(), 5),
      0);
  EXPECT_EQ(outputs[0], nvinfer1::DataType::kFLOAT);
  EXPECT_EQ(outputs[1], nvinfer1::DataType::kFLOAT);
  EXPECT_NE(
      Build(dyn.get())->getOutputDataTypes(outputs.data(), 2, types.data(), 4),
      0);

  // Invalid residual_scale or non-dividing num_heads rejected.
  EXPECT_EQ(CreateShortConvPlugin(1024, 4, false, false, true, -0.5f, 0),
            nullptr);
  EXPECT_EQ(CreateShortConvPlugin(1024, 4, false, false, true, 0.3333333f, 7),
            nullptr);
}

LiteRtNvidiaFusedGatedDeltaBlockParams FusedBlockParams(int32_t tokens) {
  LiteRtNvidiaFusedGatedDeltaBlockParams p = {};
  p.block = BlockParams(tokens);
  constexpr int32_t kChannels = 2 * kKeys + kValues;
  constexpr int32_t kZba = kValues + 2 * kValueHeads;
  p.taps = 4;
  p.silu = 1;
  p.channels_last = 1;
  p.proj_stride = kChannels + kZba + 64;
  p.conv_offset = 16;
  p.zba_offset = 16 + kChannels + 16;
  return p;
}

TEST(FusedGatedDeltaBlockPluginTest, ValidatesParamsAndFormats) {
  {
    auto bad = FusedBlockParams(1);
    bad.taps = 1;
    EXPECT_EQ(CreateFusedGatedDeltaBlockPlugin(bad, false, false), nullptr);
  }
  {
    auto bad = FusedBlockParams(1);
    bad.zba_offset = bad.proj_stride;
    EXPECT_EQ(CreateFusedGatedDeltaBlockPlugin(bad, false, false), nullptr);
  }
  constexpr int32_t kChannels = 2 * kKeys + kValues;
  for (const bool has_valid_len : {false, true}) {
    for (const bool has_mask : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "valid_len=" << has_valid_len << " mask=" << has_mask);
      const auto p = FusedBlockParams(1);
      const std::unique_ptr<nvinfer1::IPluginV3> plugin(
          CreateFusedGatedDeltaBlockPlugin(p, has_valid_len, has_mask));
      ASSERT_NE(plugin, nullptr);
      const int inputs = 5 + (has_valid_len ? 1 : 0) + (has_mask ? 1 : 0);
      std::array<nvinfer1::DynamicPluginTensorDesc, 10> d{};
      std::array<nvinfer1::DataType, 7> in_types{};
      const auto set = [&](int i, nvinfer1::DataType type,
                           const nvinfer1::Dims& dims) {
        d[i].desc.type = type;
        d[i].desc.format = nvinfer1::TensorFormat::kLINEAR;
        d[i].desc.dims = dims;
        d[i].min = d[i].opt = d[i].max = dims;
        if (i < inputs) in_types[i] = type;
      };
      nvinfer1::Dims constants{};
      constants.nbDims = 1;
      constants.d[0] = 2 * kValueHeads + kDim;
      nvinfer1::Dims valid_dims{};
      valid_dims.nbDims = 1;
      valid_dims.d[0] = 1;
      set(0, nvinfer1::DataType::kBF16, nvinfer1::Dims3{1, 1, p.proj_stride});
      set(1, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims3{1, p.taps - 1, kChannels});
      set(2, nvinfer1::DataType::kFLOAT, nvinfer1::Dims3{1, p.taps, kChannels});
      set(3, nvinfer1::DataType::kFLOAT, constants);
      set(4, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims4{1, kValueHeads, kDim, kDim});
      int idx = 5;
      if (has_valid_len) {
        set(idx++, nvinfer1::DataType::kINT32, valid_dims);
      }
      if (has_mask) {
        set(idx++, nvinfer1::DataType::kFLOAT, nvinfer1::Dims2{1, 1});
      }
      set(idx++, nvinfer1::DataType::kBF16, nvinfer1::Dims3{1, 1, kValues});
      set(idx++, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims3{1, p.taps - 1, kChannels});
      set(idx++, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims4{1, kValueHeads, kDim, kDim});
      for (int i = 0; i < inputs + 3; ++i) {
        EXPECT_TRUE(Build(plugin.get())
                        ->supportsFormatCombination(i, d.data(), inputs, 3))
            << "tensor " << i;
      }
      // Reject FP32 proj and FP32 output.
      d[0].desc.type = nvinfer1::DataType::kFLOAT;
      EXPECT_FALSE(Build(plugin.get())
                       ->supportsFormatCombination(0, d.data(), inputs, 3));
      d[0].desc.type = nvinfer1::DataType::kBF16;
      d[inputs].desc.type = nvinfer1::DataType::kFLOAT;
      EXPECT_FALSE(
          Build(plugin.get())
              ->supportsFormatCombination(inputs, d.data(), inputs, 3));
      std::array<nvinfer1::DataType, 3> out_types = {nvinfer1::DataType::kINT8,
                                                     nvinfer1::DataType::kINT8,
                                                     nvinfer1::DataType::kINT8};
      EXPECT_EQ(Build(plugin.get())
                    ->getOutputDataTypes(out_types.data(), 3, in_types.data(),
                                         inputs),
                0);
      EXPECT_EQ(out_types[0], nvinfer1::DataType::kBF16);
      EXPECT_EQ(out_types[1], nvinfer1::DataType::kFLOAT);
      EXPECT_EQ(out_types[2], nvinfer1::DataType::kFLOAT);
    }
  }
}

TEST(FusedGatedDeltaBlockPluginTest, WorkspaceAndSerializationRoundTrip) {
  auto* creator = Creator("LiteRtNvidiaFusedGatedDeltaBlock");
  ASSERT_NE(creator, nullptr);
  auto p = FusedBlockParams(1);
  p.block.sigmoid_gate = 1;
  const std::unique_ptr<nvinfer1::IPluginV3> source(
      CreateFusedGatedDeltaBlockPlugin(p, /*has_valid_len=*/true,
                                       /*has_mask=*/true));
  ASSERT_NE(source, nullptr);
  for (const int32_t tokens : {1, 16, 1024}) {
    const auto sized = FusedBlockParams(tokens);
    std::array<nvinfer1::DynamicPluginTensorDesc, 10> d{};
    const nvinfer1::Dims3 proj_dims{1, tokens, sized.proj_stride};
    d[0].desc.dims = d[0].min = d[0].opt = d[0].max = proj_dims;
    EXPECT_EQ(Build(source.get())->getWorkspaceSize(d.data(), 7, &d[7], 3),
              LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(&sized))
        << tokens;
  }
  const nvinfer1::PluginFieldCollection* fields = Fields(source.get());
  ASSERT_EQ(fields->nbFields, 15);
  const int32_t want[15] = {kKeyHeads,
                            kValueHeads,
                            kDim,
                            kDim,
                            Bits(kEps),
                            Bits(kNormEps),
                            1,
                            p.taps,
                            3,
                            p.proj_stride,
                            p.conv_offset,
                            p.zba_offset,
                            1,
                            1,
                            0};
  for (int i = 0; i < 15; ++i) {
    EXPECT_EQ(Field(fields, i), want[i]) << fields->fields[i].name;
  }
  const std::unique_ptr<nvinfer1::IPluginV3> copy(
      creator->createPlugin("copy", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(copy, nullptr);
  const nvinfer1::PluginFieldCollection* copied = Fields(copy.get());
  ASSERT_EQ(copied->nbFields, 15);
  for (int i = 0; i < 15; ++i) {
    EXPECT_STREQ(copied->fields[i].name, fields->fields[i].name);
    EXPECT_EQ(Field(copied, i), want[i]) << fields->fields[i].name;
  }

  // Legacy 14-field collections omitting split_proj must still deserialize
  // cleanly with split_proj defaulting to 0.
  const nvinfer1::PluginFieldCollection legacy_fields{14, fields->fields};
  const std::unique_ptr<nvinfer1::IPluginV3> legacy(creator->createPlugin(
      "legacy", &legacy_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(legacy, nullptr);
  const nvinfer1::PluginFieldCollection* legacy_out = Fields(legacy.get());
  ASSERT_EQ(legacy_out->nbFields, 15);
  EXPECT_EQ(Field(legacy_out, 14), 0);
}

TEST(FusedGatedDeltaBlockPluginTest,
     SplitProjFormatsWorkspaceRoundTripAndEnqueueChecks) {
  auto* creator = Creator("LiteRtNvidiaFusedGatedDeltaBlock");
  ASSERT_NE(creator, nullptr);
  constexpr int32_t kChannels = 2 * kKeys + kValues;
  constexpr int32_t kZbaWidth = kValues + 2 * kValueHeads;

  {
    auto bad = FusedBlockParams(1);
    bad.taps = 1;
    EXPECT_EQ(CreateFusedGatedDeltaBlockPlugin(bad, false, false, true),
              nullptr);
  }
  {
    auto bad = FusedBlockParams(1);
    bad.block.value_heads = 20;
    EXPECT_EQ(CreateFusedGatedDeltaBlockPlugin(bad, false, false, true),
              nullptr);
  }

  for (const bool has_valid_len : {false, true}) {
    for (const bool has_mask : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "valid_len=" << has_valid_len << " mask=" << has_mask);
      auto p = FusedBlockParams(1);
      p.proj_stride = kChannels;
      p.conv_offset = 0;
      p.zba_offset = 0;
      const std::unique_ptr<nvinfer1::IPluginV3> plugin(
          CreateFusedGatedDeltaBlockPlugin(p, has_valid_len, has_mask,
                                           /*split_proj=*/true));
      ASSERT_NE(plugin, nullptr);
      const int inputs = 6 + (has_valid_len ? 1 : 0) + (has_mask ? 1 : 0);
      std::array<nvinfer1::DynamicPluginTensorDesc, 11> d{};
      std::array<nvinfer1::DataType, 8> in_types{};
      const auto set = [&](int i, nvinfer1::DataType type,
                           const nvinfer1::Dims& dims) {
        d[i].desc.type = type;
        d[i].desc.format = nvinfer1::TensorFormat::kLINEAR;
        d[i].desc.dims = dims;
        d[i].min = d[i].opt = d[i].max = dims;
        if (i < inputs) in_types[i] = type;
      };
      nvinfer1::Dims constants{};
      constants.nbDims = 1;
      constants.d[0] = 2 * kValueHeads + kDim;
      nvinfer1::Dims valid_dims{};
      valid_dims.nbDims = 1;
      valid_dims.d[0] = 1;
      set(0, nvinfer1::DataType::kBF16, nvinfer1::Dims2{16, kChannels});
      set(1, nvinfer1::DataType::kBF16, nvinfer1::Dims2{16, kZbaWidth});
      set(2, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims3{1, p.taps - 1, kChannels});
      set(3, nvinfer1::DataType::kFLOAT, nvinfer1::Dims3{1, p.taps, kChannels});
      set(4, nvinfer1::DataType::kFLOAT, constants);
      set(5, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims4{1, kValueHeads, kDim, kDim});
      int idx = 6;
      if (has_valid_len) {
        set(idx++, nvinfer1::DataType::kINT32, valid_dims);
      }
      if (has_mask) {
        set(idx++, nvinfer1::DataType::kFLOAT, nvinfer1::Dims2{1, 16});
      }
      set(idx++, nvinfer1::DataType::kBF16, nvinfer1::Dims2{16, kValues});
      set(idx++, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims3{1, p.taps - 1, kChannels});
      set(idx++, nvinfer1::DataType::kFLOAT,
          nvinfer1::Dims4{1, kValueHeads, kDim, kDim});
      for (int i = 0; i < inputs + 3; ++i) {
        EXPECT_TRUE(Build(plugin.get())
                        ->supportsFormatCombination(i, d.data(), inputs, 3))
            << "tensor " << i;
      }
      // Reject FP32 on conv_proj, zba_proj, or output[0].
      d[0].desc.type = nvinfer1::DataType::kFLOAT;
      EXPECT_FALSE(Build(plugin.get())
                       ->supportsFormatCombination(0, d.data(), inputs, 3));
      d[0].desc.type = nvinfer1::DataType::kBF16;
      d[1].desc.type = nvinfer1::DataType::kFLOAT;
      EXPECT_FALSE(Build(plugin.get())
                       ->supportsFormatCombination(1, d.data(), inputs, 3));
      d[1].desc.type = nvinfer1::DataType::kBF16;
      d[inputs].desc.type = nvinfer1::DataType::kFLOAT;
      EXPECT_FALSE(
          Build(plugin.get())
              ->supportsFormatCombination(inputs, d.data(), inputs, 3));
      d[inputs].desc.type = nvinfer1::DataType::kBF16;

      // configurePlugin validates expected last dimensions on both projections.
      EXPECT_EQ(
          Build(plugin.get())->configurePlugin(d.data(), inputs, &d[inputs], 3),
          0);
      auto bad_conv = d;
      bad_conv[0].desc.dims.d[1] = kChannels + 1;
      EXPECT_NE(
          Build(plugin.get())
              ->configurePlugin(bad_conv.data(), inputs, &bad_conv[inputs], 3),
          0);
      auto bad_zba = d;
      bad_zba[1].desc.dims.d[1] = kZbaWidth + 1;
      EXPECT_NE(
          Build(plugin.get())
              ->configurePlugin(bad_zba.data(), inputs, &bad_zba[inputs], 3),
          0);

      std::array<nvinfer1::DataType, 3> out_types = {nvinfer1::DataType::kINT8,
                                                     nvinfer1::DataType::kINT8,
                                                     nvinfer1::DataType::kINT8};
      EXPECT_EQ(Build(plugin.get())
                    ->getOutputDataTypes(out_types.data(), 3, in_types.data(),
                                         inputs),
                0);
      EXPECT_EQ(out_types[0], nvinfer1::DataType::kBF16);
      EXPECT_EQ(out_types[1], nvinfer1::DataType::kFLOAT);
      EXPECT_EQ(out_types[2], nvinfer1::DataType::kFLOAT);
    }
  }

  // Workspace, serialization round-trip (15 fields with split_proj=1), and
  // enqueue pointer-aliasing / shape sanity rejections.
  auto p = FusedBlockParams(1);
  p.block.sigmoid_gate = 1;
  p.proj_stride = kChannels;
  p.conv_offset = 0;
  p.zba_offset = 0;
  const std::unique_ptr<nvinfer1::IPluginV3> source(
      CreateFusedGatedDeltaBlockPlugin(p, /*has_valid_len=*/true,
                                       /*has_mask=*/true,
                                       /*split_proj=*/true));
  ASSERT_NE(source, nullptr);
  for (const int32_t tokens : {1, 16, 1024}) {
    LiteRtNvidiaFusedGatedDeltaBlockSplitParams sp = {
        BlockParams(tokens), p.taps, p.silu,    p.channels_last,
        kChannels,           0,      kZbaWidth, 0};
    sp.block.sigmoid_gate = 1;
    std::array<nvinfer1::DynamicPluginTensorDesc, 11> d{};
    const nvinfer1::Dims2 conv_dims{tokens, kChannels};
    d[0].desc.dims = d[0].min = d[0].opt = d[0].max = conv_dims;
    EXPECT_EQ(Build(source.get())->getWorkspaceSize(d.data(), 8, &d[8], 3),
              LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&sp))
        << tokens;
  }

  const nvinfer1::PluginFieldCollection* fields = Fields(source.get());
  ASSERT_EQ(fields->nbFields, 15);
  EXPECT_STREQ(fields->fields[14].name, "split_proj");
  EXPECT_EQ(Field(fields, 14), 1);
  const std::unique_ptr<nvinfer1::IPluginV3> copy(creator->createPlugin(
      "split_copy", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(copy, nullptr);
  const nvinfer1::PluginFieldCollection* copied = Fields(copy.get());
  ASSERT_EQ(copied->nbFields, 15);
  EXPECT_EQ(Field(copied, 14), 1);

  std::array<nvinfer1::PluginTensorDesc, 8> in_desc{};
  std::array<nvinfer1::PluginTensorDesc, 3> out_desc{};
  in_desc[0].dims = nvinfer1::Dims2{16, kChannels};
  in_desc[1].dims = nvinfer1::Dims2{16, kZbaWidth};
  uint8_t dummy_in[8] = {};
  uint8_t dummy_out[3] = {};
  std::array<const void*, 8> in_ptrs = {
      &dummy_in[0], &dummy_in[1], &dummy_in[2], &dummy_in[3],
      &dummy_in[4], &dummy_in[5], &dummy_in[6], &dummy_in[7]};
  std::array<void*, 3> out_ptrs = {&dummy_out[0], &dummy_out[1], &dummy_out[2]};
  auto* rt = Runtime(copy.get());
  ASSERT_NE(rt, nullptr);

  // Reject null outputs and overlapping output buffers.
  {
    auto bad_out = out_ptrs;
    bad_out[0] = nullptr;
    EXPECT_NE(rt->enqueue(in_desc.data(), out_desc.data(), in_ptrs.data(),
                          bad_out.data(), nullptr, nullptr),
              0);
  }
  {
    auto bad_out = out_ptrs;
    bad_out[1] = bad_out[0];
    EXPECT_NE(rt->enqueue(in_desc.data(), out_desc.data(), in_ptrs.data(),
                          bad_out.data(), nullptr, nullptr),
              0);
  }
  // Reject outputs[0] aliasing conv_proj, zba_proj, conv_state, or state.
  for (int i : {0, 1, 2, 5}) {
    auto aliased_ptrs = in_ptrs;
    aliased_ptrs[i] = out_ptrs[0];
    EXPECT_NE(rt->enqueue(in_desc.data(), out_desc.data(), aliased_ptrs.data(),
                          out_ptrs.data(), nullptr, nullptr),
              0)
        << "input " << i << " aliasing outputs[0]";
  }
  // Reject outputs[1] aliasing non-conv_state input, and outputs[2] aliasing
  // non-state input.
  {
    auto aliased_ptrs = in_ptrs;
    aliased_ptrs[0] = out_ptrs[1];
    EXPECT_NE(rt->enqueue(in_desc.data(), out_desc.data(), aliased_ptrs.data(),
                          out_ptrs.data(), nullptr, nullptr),
              0);
  }
  {
    auto aliased_ptrs = in_ptrs;
    aliased_ptrs[1] = out_ptrs[2];
    EXPECT_NE(rt->enqueue(in_desc.data(), out_desc.data(), aliased_ptrs.data(),
                          out_ptrs.data(), nullptr, nullptr),
              0);
  }
  // Reject mismatched row count or projection width in enqueue.
  {
    auto bad_desc = in_desc;
    bad_desc[1].dims = nvinfer1::Dims2{8, kZbaWidth};
    EXPECT_NE(rt->enqueue(bad_desc.data(), out_desc.data(), in_ptrs.data(),
                          out_ptrs.data(), nullptr, nullptr),
              0);
  }
  {
    auto bad_desc = in_desc;
    bad_desc[0].dims = nvinfer1::Dims2{16, kChannels + 1};
    EXPECT_NE(rt->enqueue(bad_desc.data(), out_desc.data(), in_ptrs.data(),
                          out_ptrs.data(), nullptr, nullptr),
              0);
  }
}

}  // namespace
}  // namespace litert::nvidia
