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

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/decode_attention_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"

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
  EXPECT_EQ(creator->getFieldNames()->nbFields, 12);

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

}  // namespace
}  // namespace litert::nvidia
