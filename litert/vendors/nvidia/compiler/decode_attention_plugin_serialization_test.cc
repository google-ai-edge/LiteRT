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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/decode_attention_plugin.h"
#include "litert/vendors/nvidia/compiler/quant_attention_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"
#include "litert/vendors/nvidia/trtllm/decode_attention_tc128.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

namespace {

// Minimal in-process TensorRT plugin registry so REGISTER_TENSORRT_PLUGIN in
// decode_attention_plugin.cc registers DecodeAttentionPluginCreator without
// loading libtensorrt_rtx.so or requiring a GPU.
class FakePluginRegistry final : public nvinfer1::IPluginRegistry {
 public:
  void setErrorRecorder(
      nvinfer1::IErrorRecorder* const recorder) noexcept override {
    recorder_ = recorder;
  }
  nvinfer1::IErrorRecorder* getErrorRecorder() const noexcept override {
    return recorder_;
  }
  bool isParentSearchEnabled() const override { return parent_search_; }
  void setParentSearchEnabled(bool const enabled) override {
    parent_search_ = enabled;
  }
  PluginLibraryHandle loadLibrary(
      nvinfer1::AsciiChar const* pluginPath) noexcept override {
    static_cast<void>(pluginPath);
    return nullptr;
  }
  void deregisterLibrary(PluginLibraryHandle handle) noexcept override {
    static_cast<void>(handle);
  }
  bool registerCreator(
      nvinfer1::IPluginCreatorInterface& creator,
      nvinfer1::AsciiChar const* const pluginNamespace) noexcept override {
    static_cast<void>(pluginNamespace);
    creators_.push_back(&creator);
    return true;
  }
  nvinfer1::IPluginCreatorInterface* const* getAllCreators(
      int32_t* const numCreators) const noexcept override {
    if (numCreators != nullptr) {
      *numCreators = static_cast<int32_t>(creators_.size());
    }
    return creators_.empty() ? nullptr : creators_.data();
  }
  nvinfer1::IPluginCreatorInterface* getCreator(
      nvinfer1::AsciiChar const* const pluginName,
      nvinfer1::AsciiChar const* const pluginVersion,
      nvinfer1::AsciiChar const* const pluginNamespace) noexcept override {
    for (nvinfer1::IPluginCreatorInterface* iface : creators_) {
      auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(iface);
      if (creator != nullptr &&
          std::strcmp(creator->getPluginName(), pluginName) == 0 &&
          std::strcmp(creator->getPluginVersion(), pluginVersion) == 0 &&
          std::strcmp(creator->getPluginNamespace(),
                      pluginNamespace == nullptr ? "" : pluginNamespace) == 0) {
        return creator;
      }
    }
    return nullptr;
  }
  bool deregisterCreator(
      nvinfer1::IPluginCreatorInterface const& creator) noexcept override {
    static_cast<void>(creator);
    return false;
  }
  nvinfer1::IPluginResource* acquirePluginResource(
      nvinfer1::AsciiChar const* key,
      nvinfer1::IPluginResource* resource) noexcept override {
    static_cast<void>(key);
    static_cast<void>(resource);
    return nullptr;
  }
  int32_t releasePluginResource(
      nvinfer1::AsciiChar const* key) noexcept override {
    static_cast<void>(key);
    return 0;
  }
  nvinfer1::IPluginCreatorInterface* const* getAllCreatorsRecursive(
      int32_t* const numCreators) noexcept override {
    return getAllCreators(numCreators);
  }

 private:
  nvinfer1::IErrorRecorder* recorder_ = nullptr;
  bool parent_search_ = true;
  std::vector<nvinfer1::IPluginCreatorInterface*> creators_;
};

}  // namespace

extern "C" TENSORRTAPI nvinfer1::IPluginRegistry* getPluginRegistry() noexcept {
  static auto* const registry = new FakePluginRegistry();
  return registry;
}

namespace litert::nvidia {
namespace {

nvinfer1::IPluginV3OneRuntime* RuntimeOf(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
}

nvinfer1::IPluginV3OneBuild* BuildOf(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
}

bool FindInt32Field(const nvinfer1::PluginFieldCollection* fields,
                    const char* name, int32_t* out) {
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    if (std::strcmp(fields->fields[i].name, name) == 0) {
      EXPECT_EQ(fields->fields[i].type, nvinfer1::PluginFieldType::kINT32);
      EXPECT_EQ(fields->fields[i].length, 1);
      if (out != nullptr && fields->fields[i].data != nullptr) {
        *out = *static_cast<const int32_t*>(fields->fields[i].data);
      }
      return true;
    }
  }
  return false;
}

TEST(DecodeAttentionPluginSerializationTest,
     LegacyNineFieldCompatibilityAndBiasRoundTrip) {
  EnsureDecodeAttentionPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaDecodeAttention", "1", ""));
  ASSERT_NE(creator, nullptr);
  EXPECT_EQ(creator->getFieldNames()->nbFields, 13);

  // Legacy plugin without bias/sink/pos serializes exact legacy 9 fields.
  std::unique_ptr<nvinfer1::IPluginV3> legacy(
      CreateDecodeAttentionPlugin(-1.0e9f));
  ASSERT_NE(legacy, nullptr);
  const auto* legacy_fields = RuntimeOf(legacy.get())->getFieldsToSerialize();
  ASSERT_NE(legacy_fields, nullptr);
  EXPECT_EQ(legacy_fields->nbFields, 9);
  EXPECT_FALSE(FindInt32Field(legacy_fields, "has_rel_bias", nullptr));
  EXPECT_FALSE(FindInt32Field(legacy_fields, "has_sink", nullptr));
  EXPECT_FALSE(FindInt32Field(legacy_fields, "has_pos", nullptr));
  EXPECT_FALSE(FindInt32Field(legacy_fields, "bounds_mask", nullptr));

  // Legacy 9-field payload deserializes cleanly and accepts 4 inputs.
  std::unique_ptr<nvinfer1::IPluginV3> restored_legacy(creator->createPlugin(
      "legacy", legacy_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored_legacy, nullptr);
  EXPECT_EQ(RuntimeOf(restored_legacy.get())->getFieldsToSerialize()->nbFields,
            9);

  // Bias/sink/pos sliding-window plugin serializes all 12 fields and
  // round-trips through clone() and createPlugin().
  std::unique_ptr<nvinfer1::IPluginV3> sliding(CreateDecodeAttentionPlugin(
      -1.0e4f, /*new_keys=*/false, nullptr, /*window=*/1024, /*row_tokens=*/0,
      /*has_rel_bias=*/true, /*has_sink=*/true, /*has_pos=*/true));
  ASSERT_NE(sliding, nullptr);
  const auto* sliding_fields = RuntimeOf(sliding.get())->getFieldsToSerialize();
  ASSERT_NE(sliding_fields, nullptr);
  EXPECT_EQ(sliding_fields->nbFields, 12);
  int32_t window = -1, has_rel = -1, has_sink = -1, has_pos = -1;
  EXPECT_TRUE(FindInt32Field(sliding_fields, "window", &window));
  EXPECT_TRUE(FindInt32Field(sliding_fields, "has_rel_bias", &has_rel));
  EXPECT_TRUE(FindInt32Field(sliding_fields, "has_sink", &has_sink));
  EXPECT_TRUE(FindInt32Field(sliding_fields, "has_pos", &has_pos));
  EXPECT_EQ(window, 1024);
  EXPECT_EQ(has_rel, 1);
  EXPECT_EQ(has_sink, 1);
  EXPECT_EQ(has_pos, 1);

  // Non-bounds bias plugin keeps exact 12-field schema with no bounds_mask.
  EXPECT_FALSE(FindInt32Field(sliding_fields, "bounds_mask", nullptr));

  std::unique_ptr<nvinfer1::IPluginV3> cloned(sliding->clone());
  ASSERT_NE(cloned, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
      "sliding", RuntimeOf(cloned.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(RuntimeOf(restored.get())->getFieldsToSerialize()->nbFields, 12);

  // Validate descriptors, format negotiation, and workspace sizing (full seq,
  // not window) on the restored plugin without requiring a GPU.
  std::array<nvinfer1::PluginTensorDesc, 7> inputs{};
  inputs[0].dims = nvinfer1::Dims4{1, 8, 3, 128};
  inputs[0].type = nvinfer1::DataType::kBF16;
  inputs[1].dims = nvinfer1::Dims4{1, 8, 4096, 128};
  inputs[1].type = nvinfer1::DataType::kHALF;
  inputs[2] = inputs[1];
  inputs[3].dims = nvinfer1::Dims4{1, 1, 1, 4096};
  inputs[3].type = nvinfer1::DataType::kBOOL;
  inputs[4].dims = nvinfer1::Dims4{1, 8, 3, 1024};
  inputs[4].type = nvinfer1::DataType::kBF16;
  inputs[5].dims = nvinfer1::Dims4{1, 8, 3, 1};
  inputs[5].type = nvinfer1::DataType::kBF16;
  inputs[6].dims.nbDims = 1;
  inputs[6].dims.d[0] = 1;
  inputs[6].type = nvinfer1::DataType::kINT32;
  for (auto& input : inputs) input.format = nvinfer1::TensorFormat::kLINEAR;
  nvinfer1::PluginTensorDesc output = inputs[0];

  EXPECT_EQ(
      RuntimeOf(restored.get())->onShapeChange(inputs.data(), 7, &output, 1),
      0);
  std::array<nvinfer1::DynamicPluginTensorDesc, 8> io{};
  for (int i = 0; i < 7; ++i) {
    io[i].desc = inputs[i];
    io[i].min = io[i].opt = io[i].max = inputs[i].dims;
  }
  io[7].desc = output;
  io[7].min = io[7].opt = io[7].max = output.dims;
  auto* build = BuildOf(restored.get());
  ASSERT_NE(build, nullptr);
  for (int pos = 0; pos < 8; ++pos) {
    EXPECT_TRUE(build->supportsFormatCombination(pos, io.data(), 7, 1))
        << "pos=" << pos;
  }
  io[4].desc.type = nvinfer1::DataType::kHALF;
  EXPECT_FALSE(build->supportsFormatCombination(4, io.data(), 7, 1));
  io[4].desc.type = nvinfer1::DataType::kBF16;
  io[6].desc.type = nvinfer1::DataType::kBF16;
  EXPECT_FALSE(build->supportsFormatCombination(6, io.data(), 7, 1));
  io[6].desc.type = nvinfer1::DataType::kINT32;

  EXPECT_EQ(build->getWorkspaceSize(io.data(), 7, &io[7], 1),
            LiteRtNvidiaDecodeAttentionWorkspaceBytes(8, 3, 4096, 128));

  // Even at rows=16, depth=512 (which otherwise triggers GlobalAttention),
  // bias mode stays on DecodeAttentionWorkspaceBytes.
  std::unique_ptr<nvinfer1::IPluginV3> sink_only(CreateDecodeAttentionPlugin(
      -1.0e4f, false, nullptr, 0, 0, false, /*has_sink=*/true, false));
  ASSERT_NE(sink_only, nullptr);
  std::array<nvinfer1::DynamicPluginTensorDesc, 6> sink_io{};
  sink_io[0].desc.dims = nvinfer1::Dims4{1, 1, 16, 512};
  sink_io[0].desc.type = nvinfer1::DataType::kBF16;
  sink_io[1].desc.dims = nvinfer1::Dims4{1, 1, 2048, 512};
  sink_io[1].desc.type = nvinfer1::DataType::kHALF;
  sink_io[2] = sink_io[1];
  sink_io[3].desc.dims = nvinfer1::Dims4{1, 1, 1, 2048};
  sink_io[3].desc.type = nvinfer1::DataType::kBOOL;
  sink_io[4].desc.dims = nvinfer1::Dims4{1, 1, 16, 1};
  sink_io[4].desc.type = nvinfer1::DataType::kBF16;
  sink_io[5] = sink_io[0];
  for (auto& d : sink_io) {
    d.desc.format = nvinfer1::TensorFormat::kLINEAR;
    d.min = d.opt = d.max = d.desc.dims;
  }
  EXPECT_EQ(BuildOf(sink_only.get())
                ->getWorkspaceSize(sink_io.data(), 5, &sink_io[5], 1),
            LiteRtNvidiaDecodeAttentionWorkspaceBytes(1, 16, 2048, 512));
}

TEST(DecodeAttentionPluginSerializationTest,
     PrefillBiasDescriptorsAndZeroWorkspace) {
  EnsureDecodeAttentionPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaDecodeAttention", "1", ""));
  ASSERT_NE(creator, nullptr);

  // Sliding (window=1024) and global (window=0) prefill bias plugins reuse the
  // exact 12-field schema and require 0 bytes of workspace.
  for (const int32_t window : {1024, 0}) {
    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateDecodeAttentionPlugin(
        -1.0e4f, /*new_keys=*/false, nullptr, window, /*row_tokens=*/0,
        /*has_rel_bias=*/true, /*has_sink=*/true, /*has_pos=*/true));
    ASSERT_NE(plugin, nullptr);
    const auto* fields = RuntimeOf(plugin.get())->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(fields->nbFields, 12);
    std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
        "prefill_bias", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    auto* runtime = RuntimeOf(restored.get());
    auto* build = BuildOf(restored.get());
    ASSERT_NE(runtime, nullptr);
    ASSERT_NE(build, nullptr);

    for (const int32_t tokens : {512, 128}) {
      const int32_t heads = 8;
      const int32_t group = 3;
      const int32_t rows = group * tokens;
      std::array<nvinfer1::PluginTensorDesc, 7> inputs{};
      inputs[0].dims = nvinfer1::Dims4{1, heads, rows, 128};
      inputs[0].type = nvinfer1::DataType::kBF16;
      inputs[1].dims = nvinfer1::Dims4{1, heads, 4096, 128};
      inputs[1].type = nvinfer1::DataType::kHALF;
      inputs[2] = inputs[1];
      inputs[3].dims = nvinfer1::Dims4{1, 1, tokens, 4096};
      inputs[3].type = nvinfer1::DataType::kBOOL;
      inputs[4].dims = nvinfer1::Dims4{1, tokens, heads * group, 1024};
      inputs[4].type = nvinfer1::DataType::kBF16;
      inputs[5].dims = nvinfer1::Dims4{1, heads, rows, 1};
      inputs[5].type = nvinfer1::DataType::kBF16;
      inputs[6].dims.nbDims = 1;
      inputs[6].dims.d[0] = tokens;
      inputs[6].type = nvinfer1::DataType::kINT32;
      for (auto& input : inputs) {
        input.format = nvinfer1::TensorFormat::kLINEAR;
      }
      nvinfer1::PluginTensorDesc output = inputs[0];

      EXPECT_EQ(runtime->onShapeChange(inputs.data(), 7, &output, 1), 0)
          << "window=" << window << " tokens=" << tokens;

      std::array<nvinfer1::DynamicPluginTensorDesc, 8> io{};
      for (int i = 0; i < 7; ++i) {
        io[i].desc = inputs[i];
        io[i].min = io[i].opt = io[i].max = inputs[i].dims;
      }
      io[7].desc = output;
      io[7].min = io[7].opt = io[7].max = output.dims;
      for (int pos = 0; pos < 8; ++pos) {
        EXPECT_TRUE(build->supportsFormatCombination(pos, io.data(), 7, 1))
            << "pos=" << pos;
      }
      EXPECT_EQ(build->getWorkspaceSize(io.data(), 7, &io[7], 1), 0u);

      // Invalid prefill bias shapes must be rejected.
      inputs[6].dims.d[0] = 1;  // pos length != tokens
      EXPECT_NE(runtime->onShapeChange(inputs.data(), 7, &output, 1), 0);
      inputs[6].dims.d[0] = tokens;

      inputs[4].dims.d[2] = heads;  // rel_bias Q-head dim != heads * group
      EXPECT_NE(runtime->onShapeChange(inputs.data(), 7, &output, 1), 0);
      inputs[4].dims.d[2] = heads * group;

      inputs[0].dims.d[3] = 256;  // prefill bias kernel supports depth 128 only
      inputs[1].dims.d[3] = 256;
      inputs[2].dims.d[3] = 256;
      output.dims.d[3] = 256;
      EXPECT_NE(runtime->onShapeChange(inputs.data(), 7, &output, 1), 0);
      inputs[0].dims.d[3] = 128;
      inputs[1].dims.d[3] = 128;
      inputs[2].dims.d[3] = 128;
      output.dims.d[3] = 128;

      // With workspace==nullptr, missing input buffers are still rejected.
      uint16_t sentinel = 0;
      std::array<const void*, 7> in_ptrs;
      in_ptrs.fill(&sentinel);
      void* out_ptr = &sentinel;
      in_ptrs[4] = nullptr;
      EXPECT_NE(runtime->enqueue(inputs.data(), &output, in_ptrs.data(),
                                 &out_ptr, /*workspace=*/nullptr, nullptr),
                0);
    }
  }

  // Sink-only multi-token prefill with rows <= 16 and G > 1 routes to prefill
  // bias mode (0 B workspace).
  std::unique_ptr<nvinfer1::IPluginV3> sink_prefill(
      CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, 0, 0, false,
                                  /*has_sink=*/true, false));
  ASSERT_NE(sink_prefill, nullptr);
  std::array<nvinfer1::PluginTensorDesc, 5> sink_in{};
  sink_in[0].dims = nvinfer1::Dims4{1, 2, 8, 128};
  sink_in[0].type = nvinfer1::DataType::kHALF;
  sink_in[1].dims = nvinfer1::Dims4{1, 2, 256, 128};
  sink_in[1].type = nvinfer1::DataType::kHALF;
  sink_in[2] = sink_in[1];
  sink_in[3].dims = nvinfer1::Dims4{1, 1, 4, 256};
  sink_in[3].type = nvinfer1::DataType::kBOOL;
  sink_in[4].dims = nvinfer1::Dims4{1, 2, 8, 1};
  sink_in[4].type = nvinfer1::DataType::kHALF;
  for (auto& d : sink_in) d.format = nvinfer1::TensorFormat::kLINEAR;
  nvinfer1::PluginTensorDesc sink_out = sink_in[0];
  EXPECT_EQ(RuntimeOf(sink_prefill.get())
                ->onShapeChange(sink_in.data(), 5, &sink_out, 1),
            0);
  std::array<nvinfer1::DynamicPluginTensorDesc, 6> sink_dyn{};
  for (int i = 0; i < 5; ++i) {
    sink_dyn[i].desc = sink_in[i];
    sink_dyn[i].min = sink_dyn[i].opt = sink_dyn[i].max = sink_in[i].dims;
  }
  sink_dyn[5].desc = sink_out;
  sink_dyn[5].min = sink_dyn[5].opt = sink_dyn[5].max = sink_out.dims;
  EXPECT_EQ(BuildOf(sink_prefill.get())
                ->getWorkspaceSize(sink_dyn.data(), 5, &sink_dyn[5], 1),
            0u);
}

TEST(DecodeAttentionPluginSerializationTest,
     DecodeWorkspaceBoundedAndQuantWorkspacePreservedAtLongContext) {
  // Non-positive dimensions return 0 for both workspace helpers.
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(0, 16, 4096, 128), 0u);
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 0, 4096, 128), 0u);
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 16, 0, 128), 0u);
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 16, 4096, 0), 0u);
  EXPECT_EQ(LiteRtNvidiaQuantDecodeAttentionWorkspaceBytes(2, 16, -1, 256), 0u);

  // Short sequence scales with ceil(seq / 32) splits (128 / 32 = 4).
  constexpr size_t kShortExpected =
      size_t{2} * 4 * 16 * (128 + 2) * sizeof(float);
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 16, 128, 128),
            kShortExpected);

  // Guarded narrow-head, wide-group depth-128 decode workspace caps at
  // kHighMaxSplits=512 (8,519,680 B) across 64k..1M and scales with
  // ceil(seq / 32) at 8k (256 splits).
  constexpr int32_t kHeads = 2;
  constexpr int32_t kRows = 16;
  constexpr int32_t kDepth = 128;
  constexpr size_t kLegacyMaxSplits = 168;
  constexpr size_t kHighMaxSplits = 512;
  constexpr size_t kExpectedHighSplitBytes =
      static_cast<size_t>(kHeads) * kHighMaxSplits * kRows * (kDepth + 2) *
      sizeof(float);
  static_assert(kExpectedHighSplitBytes == 8519680u,
                "Expected 8,519,680 B for 512-split depth-128 workspace");
  EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(kHeads, kRows, 8192,
                                                      kDepth),
            static_cast<size_t>(kHeads) * 256 * kRows * (kDepth + 2) *
                sizeof(float));

  const LiteRtNvidiaInt8CacheParams int8_params = {
      0.05f, 0, 0.05f, 0, /*value_columns=*/true};
  std::unique_ptr<nvinfer1::IPluginV3> fp16_plugin(
      CreateDecodeAttentionPlugin(-1.0e9f));
  std::unique_ptr<nvinfer1::IPluginV3> bias_plugin(CreateDecodeAttentionPlugin(
      -1.0e4f, /*new_keys=*/false, nullptr, /*window=*/0, /*row_tokens=*/0,
      /*has_rel_bias=*/false, /*has_sink=*/true, /*has_pos=*/false));
  std::unique_ptr<nvinfer1::IPluginV3> int8_plugin(
      CreateDecodeAttentionPlugin(-1.0e9f, /*new_keys=*/false, &int8_params));
  ASSERT_NE(fp16_plugin, nullptr);
  ASSERT_NE(bias_plugin, nullptr);
  ASSERT_NE(int8_plugin, nullptr);

  for (const int32_t seq : {65536, 262144, 524288, 1048576}) {
    EXPECT_EQ(LiteRtNvidiaDecodeAttentionWorkspaceBytes(kHeads, kRows, seq,
                                                        kDepth),
              kExpectedHighSplitBytes)
        << "seq=" << seq;

    // Plain FP16 cache decode plugin.
    std::array<nvinfer1::DynamicPluginTensorDesc, 5> fp16_io{};
    fp16_io[0].desc.dims = nvinfer1::Dims4{1, kHeads, kRows, kDepth};
    fp16_io[0].desc.type = nvinfer1::DataType::kBF16;
    fp16_io[1].desc.dims = nvinfer1::Dims4{1, kHeads, seq, kDepth};
    fp16_io[1].desc.type = nvinfer1::DataType::kHALF;
    fp16_io[2] = fp16_io[1];
    fp16_io[3].desc.dims = nvinfer1::Dims4{1, 1, 1, seq};
    fp16_io[3].desc.type = nvinfer1::DataType::kBOOL;
    fp16_io[4] = fp16_io[0];
    for (auto& d : fp16_io) {
      d.desc.format = nvinfer1::TensorFormat::kLINEAR;
      d.min = d.opt = d.max = d.desc.dims;
    }
    EXPECT_EQ(
        BuildOf(fp16_plugin.get())
            ->getWorkspaceSize(fp16_io.data(), 4, &fp16_io[4], 1),
        std::max(kExpectedHighSplitBytes,
                 LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(
                     kHeads, kRows, /*mask_rows=*/1, seq, kDepth)))
        << "seq=" << seq;

    // Bias-mode FP16 cache decode plugin (with sink).
    std::array<nvinfer1::DynamicPluginTensorDesc, 6> bias_io{};
    for (int i = 0; i < 4; ++i) bias_io[i] = fp16_io[i];
    bias_io[4].desc.dims = nvinfer1::Dims4{1, kHeads, kRows, 1};
    bias_io[4].desc.type = nvinfer1::DataType::kBF16;
    bias_io[4].desc.format = nvinfer1::TensorFormat::kLINEAR;
    bias_io[4].min = bias_io[4].opt = bias_io[4].max = bias_io[4].desc.dims;
    bias_io[5] = fp16_io[4];
    EXPECT_EQ(BuildOf(bias_plugin.get())
                  ->getWorkspaceSize(bias_io.data(), 5, &bias_io[5], 1),
              kExpectedHighSplitBytes)
        << "seq=" << seq;

    // INT8-cache DecodeAttentionPlugin (split-K kernel, not QuantAttention).
    std::array<nvinfer1::DynamicPluginTensorDesc, 5> int8_io = fp16_io;
    int8_io[1].desc.type = nvinfer1::DataType::kINT8;
    int8_io[2].desc.dims = nvinfer1::Dims4{1, kHeads, kDepth, seq};
    int8_io[2].desc.type = nvinfer1::DataType::kINT8;
    int8_io[2].min = int8_io[2].opt = int8_io[2].max = int8_io[2].desc.dims;
    EXPECT_EQ(BuildOf(int8_plugin.get())
                  ->getWorkspaceSize(int8_io.data(), 4, &int8_io[4], 1),
              kExpectedHighSplitBytes)
        << "seq=" << seq;
  }

  // Non-matching shapes (depth 256/512, heads > 4, or rows < 12) remain pinned
  // at legacy kMaxSplits=168 so existing models keep identical workspaces.
  struct LegacyShape {
    int32_t heads;
    int32_t rows;
    int32_t depth;
    int32_t seq;
  };
  const LegacyShape legacy_shapes[] = {
      {2, 8, 512, 262144},   // depth 512 global
      {1, 8, 512, 65536},    // depth 512 single-head
      {8, 2, 256, 65536},    // depth 256 multi-head
      {2, 4, 256, 65536},    // depth 256 narrow-head
      {2, 16, 256, 65536},   // depth 256 wide-group
      {8, 16, 128, 65536},   // depth 128 heads > 4 near-miss
      {2, 11, 128, 65536},   // depth 128 rows < 12 near-miss
      {8, 3, 128, 65536},    // depth 128 narrow-group near-miss
  };
  for (const LegacyShape& s : legacy_shapes) {
    const size_t expected = static_cast<size_t>(s.heads) * kLegacyMaxSplits *
                            s.rows * (static_cast<size_t>(s.depth) + 2) *
                            sizeof(float);
    EXPECT_EQ(
        LiteRtNvidiaDecodeAttentionWorkspaceBytes(s.heads, s.rows, s.seq,
                                                  s.depth),
        expected)
        << "heads=" << s.heads << " rows=" << s.rows << " depth=" << s.depth
        << " seq=" << s.seq;
    std::array<nvinfer1::DynamicPluginTensorDesc, 5> io{};
    io[0].desc.dims = nvinfer1::Dims4{1, s.heads, s.rows, s.depth};
    io[0].desc.type = nvinfer1::DataType::kBF16;
    io[1].desc.dims = nvinfer1::Dims4{1, s.heads, s.seq, s.depth};
    io[1].desc.type = nvinfer1::DataType::kHALF;
    io[2] = io[1];
    io[3].desc.dims = nvinfer1::Dims4{1, 1, 1, s.seq};
    io[3].desc.type = nvinfer1::DataType::kBOOL;
    io[4] = io[0];
    for (auto& d : io) {
      d.desc.format = nvinfer1::TensorFormat::kLINEAR;
      d.min = d.opt = d.max = d.desc.dims;
    }
    EXPECT_EQ(BuildOf(fp16_plugin.get())->getWorkspaceSize(io.data(), 4, &io[4],
                                                           1),
              expected)
        << "heads=" << s.heads << " rows=" << s.rows << " depth=" << s.depth;
  }

  // QuantAttentionPlugin (quantized Q + quantized KV) still allocates the
  // score/weight/key workspace needed by LITERT_NVIDIA_QUANT_ATTENTION_EXACT.
  constexpr int32_t kQuantDepth = 256;
  for (const int32_t cache_bits : {8, 4}) {
    QuantAttentionOptions opts;
    opts.mode = QuantAttentionMode::kAttention;
    opts.quant = {0.01f, 0.05f, 0.05f, cache_bits};
    std::unique_ptr<nvinfer1::IPluginV3> quant_plugin(
        CreateQuantAttentionPlugin(opts));
    ASSERT_NE(quant_plugin, nullptr);

    for (const int32_t seq : {262144, 524288, 1048576}) {
      const size_t expected_quant_bytes =
          static_cast<size_t>(kHeads) * kRows * seq *
          (2 * sizeof(float) + sizeof(int32_t));
      const size_t expected_split_bytes =
          LiteRtNvidiaDecodeAttentionWorkspaceBytes(kHeads, kRows, seq,
                                                    kQuantDepth);
      ASSERT_GT(expected_quant_bytes, expected_split_bytes);
      EXPECT_EQ(LiteRtNvidiaQuantDecodeAttentionWorkspaceBytes(
                    kHeads, kRows, seq, kQuantDepth),
                expected_quant_bytes)
          << "bits=" << cache_bits << " seq=" << seq;

      const int32_t stored_depth =
          cache_bits == 4 ? kQuantDepth / 2 : kQuantDepth;
      std::array<nvinfer1::DynamicPluginTensorDesc, 5> q_io{};
      q_io[0].desc.dims = nvinfer1::Dims4{1, kHeads, kRows, kQuantDepth};
      q_io[0].desc.type = nvinfer1::DataType::kHALF;
      q_io[1].desc.dims = nvinfer1::Dims4{1, kHeads, seq, stored_depth};
      q_io[1].desc.type = nvinfer1::DataType::kINT8;
      q_io[2].desc.dims = nvinfer1::Dims4{1, kHeads, stored_depth, seq};
      q_io[2].desc.type = nvinfer1::DataType::kINT8;
      q_io[3].desc.dims = nvinfer1::Dims4{1, 1, 1, seq};
      q_io[3].desc.type = nvinfer1::DataType::kBOOL;
      q_io[4] = q_io[0];
      for (auto& d : q_io) {
        d.desc.format = nvinfer1::TensorFormat::kLINEAR;
        d.min = d.opt = d.max = d.desc.dims;
      }
      EXPECT_EQ(BuildOf(quant_plugin.get())
                    ->getWorkspaceSize(q_io.data(), 4, &q_io[4], 1),
                expected_quant_bytes)
          << "bits=" << cache_bits << " seq=" << seq;
    }
  }
}

TEST(DecodeAttentionPluginSerializationTest,
     BoundsMaskRoundTripAndDescriptorValidation) {
  EnsureDecodeAttentionPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaDecodeAttention", "1", ""));
  ASSERT_NE(creator, nullptr);

  // bounds_mask is only valid in bias/prefill mode.
  EXPECT_EQ(CreateDecodeAttentionPlugin(
                -1.0e9f, /*new_keys=*/false, nullptr, /*window=*/0,
                /*row_tokens=*/0, /*has_rel_bias=*/false, /*has_sink=*/false,
                /*has_pos=*/false, /*bounds_mask=*/true),
            nullptr);

  // Prefill plugin with pos + bounds_mask serializes 13 fields and round-trips.
  std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateDecodeAttentionPlugin(
      -1.0e9f, /*new_keys=*/false, nullptr, /*window=*/65536, /*row_tokens=*/0,
      /*has_rel_bias=*/false, /*has_sink=*/false, /*has_pos=*/true,
      /*bounds_mask=*/true));
  ASSERT_NE(plugin, nullptr);
  const auto* fields = RuntimeOf(plugin.get())->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  EXPECT_EQ(fields->nbFields, 13);
  int32_t bounds_flag = 0;
  EXPECT_TRUE(FindInt32Field(fields, "bounds_mask", &bounds_flag));
  EXPECT_EQ(bounds_flag, 1);

  std::unique_ptr<nvinfer1::IPluginV3> cloned(plugin->clone());
  ASSERT_NE(cloned, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
      "bounds_prefill", RuntimeOf(cloned.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(RuntimeOf(restored.get())->getFieldsToSerialize()->nbFields, 13);

  auto* runtime = RuntimeOf(restored.get());
  auto* build = BuildOf(restored.get());
  ASSERT_NE(runtime, nullptr);
  ASSERT_NE(build, nullptr);

  constexpr int32_t kHeads = 2;
  constexpr int32_t kGroup = 8;
  constexpr int32_t kTokens = 128;
  constexpr int32_t kRows = kGroup * kTokens;
  constexpr int32_t kSeq = 65536;

  std::array<nvinfer1::PluginTensorDesc, 5> inputs{};
  inputs[0].dims = nvinfer1::Dims4{1, kHeads, kRows, 128};
  inputs[0].type = nvinfer1::DataType::kBF16;
  inputs[1].dims = nvinfer1::Dims4{1, kHeads, kSeq, 128};
  inputs[1].type = nvinfer1::DataType::kHALF;
  inputs[2] = inputs[1];
  inputs[3].dims = nvinfer1::Dims2{kTokens + 1, 2};
  inputs[3].type = nvinfer1::DataType::kINT32;
  inputs[4].dims.nbDims = 1;
  inputs[4].dims.d[0] = kTokens;
  inputs[4].type = nvinfer1::DataType::kINT32;
  for (auto& input : inputs) {
    input.format = nvinfer1::TensorFormat::kLINEAR;
  }
  nvinfer1::PluginTensorDesc output = inputs[0];

  EXPECT_EQ(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);

  std::array<nvinfer1::DynamicPluginTensorDesc, 6> io{};
  for (int i = 0; i < 5; ++i) {
    io[i].desc = inputs[i];
    io[i].min = io[i].opt = io[i].max = inputs[i].dims;
  }
  io[5].desc = output;
  io[5].min = io[5].opt = io[5].max = output.dims;
  for (int pos = 0; pos < 6; ++pos) {
    EXPECT_TRUE(build->supportsFormatCombination(pos, io.data(), 5, 1))
        << "pos=" << pos;
  }
  // Input 3 must be INT32 when bounds_mask is set (BOOL is rejected).
  io[3].desc.type = nvinfer1::DataType::kBOOL;
  EXPECT_FALSE(build->supportsFormatCombination(3, io.data(), 5, 1));
  io[3].desc.type = nvinfer1::DataType::kINT32;

  // Few-row long-context prefill (rows=1024, heads=2, seq=65536) uses 4 splits.
  constexpr size_t kExpectedBoundsWs =
      size_t{4} * kHeads * kRows * (128 + 2) * sizeof(float);
  EXPECT_EQ(build->getWorkspaceSize(io.data(), 5, &io[5], 1),
            kExpectedBoundsWs);
  EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(kHeads, kRows,
                                                           kTokens, kSeq, 128),
            kExpectedBoundsWs);

  // Invalid bounds-mask shapes and types must be rejected.
  inputs[3].type = nvinfer1::DataType::kBOOL;
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);
  inputs[3].type = nvinfer1::DataType::kINT32;

  inputs[3].dims = nvinfer1::Dims4{1, 1, kTokens, kSeq};
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);
  inputs[3].dims = nvinfer1::Dims2{kTokens + 1, 3};
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);
  inputs[3].dims = nvinfer1::Dims2{1, 2};
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);
  inputs[3].dims = nvinfer1::Dims2{kTokens + 2, 2};
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);
  inputs[3].dims = nvinfer1::Dims2{kTokens + 1, 2};

  // Depth != 128 must be rejected.
  inputs[0].dims.d[3] = 256;
  inputs[1].dims.d[3] = 256;
  inputs[2].dims.d[3] = 256;
  output.dims.d[3] = 256;
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 5, &output, 1), 0);
}

TEST(DecodeAttentionPluginSerializationTest,
     PrefillSplitKWorkspacePolicyAndKillSwitchInvariance) {
  EnsureDecodeAttentionPluginRegistered();

  // Few-row prefill (tokens=128, group=16, rows=2048, heads=2): 32*2=64 CTAs
  // -> splits=4 at seq>=8192 -> 8,519,680 B (8.125 MiB); 0 B for seq<8192.
  constexpr size_t kExpectedSplit4Bytes =
      size_t{4} * 2 * 2048 * (128 + 2) * sizeof(float);
  static_assert(kExpectedSplit4Bytes == 8519680u,
                "Expected 8,519,680 B for 4-split prefill workspace");
  EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionSplits(2, 2048, 128, 4096, 128), 1);
  EXPECT_EQ(
      LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(2, 2048, 128, 4096, 128),
      0u);
  for (const int32_t seq : {8192, 65536, 262144, 393216}) {
    EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionSplits(2, 2048, 128, seq, 128), 4)
        << "seq=" << seq;
    EXPECT_EQ(
        LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(2, 2048, 128, seq, 128),
        kExpectedSplit4Bytes)
        << "seq=" << seq;
  }

  // Wide prefill (tokens=1024, group=16, rows=16384, heads=2): 256*2=512 CTAs
  // -> splits=1 -> 0 B workspace across all context lengths.
  for (const int32_t seq : {4096, 8192, 65536, 262144, 393216}) {
    EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionSplits(2, 16384, 1024, seq, 128),
              1)
        << "seq=" << seq;
    EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(2, 16384, 1024,
                                                             seq, 128),
              0u)
        << "seq=" << seq;
  }

  // Non-128 depths (depth 256/512) and invalid shapes return splits=1, 0 B.
  for (const int32_t depth : {64, 256, 512}) {
    EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionSplits(2, 2048, 128, 65536,
                                                     depth),
              1);
    EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(2, 2048, 128,
                                                             65536, depth),
              0u);
  }
  EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(0, 2048, 128, 65536,
                                                           128),
            0u);
  EXPECT_EQ(LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(2, 2000, 128, 65536,
                                                           128),
            0u);

  // Plugin getWorkspaceSize matches policy for both bool-mask and bounds-mask
  // prefill plugins and stays invariant across runtime kill-switch toggles.
  for (const bool bounds_mask : {false, true}) {
    std::unique_ptr<nvinfer1::IPluginV3> plugin(CreateDecodeAttentionPlugin(
        -1.0e9f, /*new_keys=*/false, nullptr, /*window=*/65536,
        /*row_tokens=*/0, /*has_rel_bias=*/false, /*has_sink=*/false,
        /*has_pos=*/true, bounds_mask));
    ASSERT_NE(plugin, nullptr);
    auto* build = BuildOf(plugin.get());
    ASSERT_NE(build, nullptr);

    auto make_io = [&](int32_t tokens, int32_t rows, int32_t seq) {
      std::array<nvinfer1::DynamicPluginTensorDesc, 6> io{};
      io[0].desc.dims = nvinfer1::Dims4{1, 2, rows, 128};
      io[0].desc.type = nvinfer1::DataType::kBF16;
      io[1].desc.dims = nvinfer1::Dims4{1, 2, seq, 128};
      io[1].desc.type = nvinfer1::DataType::kHALF;
      io[2] = io[1];
      if (bounds_mask) {
        io[3].desc.dims = nvinfer1::Dims2{tokens + 1, 2};
        io[3].desc.type = nvinfer1::DataType::kINT32;
      } else {
        io[3].desc.dims = nvinfer1::Dims4{1, 1, tokens, seq};
        io[3].desc.type = nvinfer1::DataType::kBOOL;
      }
      io[4].desc.dims.nbDims = 1;
      io[4].desc.dims.d[0] = tokens;
      io[4].desc.type = nvinfer1::DataType::kINT32;
      io[5] = io[0];
      for (auto& d : io) {
        d.desc.format = nvinfer1::TensorFormat::kLINEAR;
        d.min = d.opt = d.max = d.desc.dims;
      }
      return io;
    };

    auto io_128 = make_io(/*tokens=*/128, /*rows=*/2048, /*seq=*/65536);
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(1);
    EXPECT_EQ(build->getWorkspaceSize(io_128.data(), 5, &io_128[5], 1),
              kExpectedSplit4Bytes)
        << "bounds_mask=" << bounds_mask;
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(0);
    EXPECT_EQ(build->getWorkspaceSize(io_128.data(), 5, &io_128[5], 1),
              kExpectedSplit4Bytes)
        << "bounds_mask=" << bounds_mask;
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(-1);

    auto io_1024 = make_io(/*tokens=*/1024, /*rows=*/16384, /*seq=*/65536);
    EXPECT_EQ(build->getWorkspaceSize(io_1024.data(), 5, &io_1024[5], 1), 0u)
        << "bounds_mask=" << bounds_mask;
  }
}

}  // namespace
}  // namespace litert::nvidia
