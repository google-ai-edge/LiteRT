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
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"
#include "litert/vendors/nvidia/trtllm/decode_attention_tc128.h"
#include "litert/vendors/nvidia/trtllm/global_attention.h"

namespace {

// Minimal in-process plugin registry so REGISTER_TENSORRT_PLUGIN registers
// DecodeAttentionPluginCreator on CPU hosts without libtensorrt_rtx.so.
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

std::array<nvinfer1::DynamicPluginTensorDesc, 5> MakeDecodeIo(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq, int32_t depth,
    nvinfer1::DataType q_type = nvinfer1::DataType::kBF16,
    nvinfer1::DataType kv_type = nvinfer1::DataType::kHALF) {
  std::array<nvinfer1::DynamicPluginTensorDesc, 5> io{};
  io[0].desc.dims = nvinfer1::Dims4{1, heads, rows, depth};
  io[0].desc.type = q_type;
  io[1].desc.dims = nvinfer1::Dims4{1, heads, seq, depth};
  io[1].desc.type = kv_type;
  io[2] = io[1];
  io[3].desc.dims = nvinfer1::Dims4{1, 1, mask_rows, seq};
  io[3].desc.type = nvinfer1::DataType::kBOOL;
  io[4] = io[0];
  for (auto& d : io) {
    d.desc.format = nvinfer1::TensorFormat::kLINEAR;
    d.min = d.opt = d.max = d.desc.dims;
  }
  return io;
}

TEST(DecodeAttentionTc128SerializationTest,
     WideGqaDepth128WorkspaceCoversBothTc128AndScalarAcross1M) {
  EnsureDecodeAttentionPluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaDecodeAttention", "1", ""));
  ASSERT_NE(creator, nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateDecodeAttentionPlugin(-1.0e9f));
  ASSERT_NE(plugin, nullptr);
  const auto* fields = RuntimeOf(plugin.get())->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  EXPECT_EQ(fields->nbFields, 9);

  std::unique_ptr<nvinfer1::IPluginV3> restored(creator->createPlugin(
      "tc128_decode", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  auto* build = BuildOf(restored.get());
  ASSERT_NE(build, nullptr);

  for (const int32_t mask_rows : {1, 16}) {
    for (const int32_t seq : {64, 2048, 8192, 65536, 262144, 393216, 1048576}) {
      auto io = MakeDecodeIo(/*heads=*/2, /*rows=*/16, mask_rows, seq,
                             /*depth=*/128);
      const size_t tc128_ws = LiteRtNvidiaDecodeAttentionTc128WorkspaceBytes(
          2, 16, mask_rows, seq, 128);
      const size_t scalar_ws =
          LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 16, seq, 128);
      const size_t expected = std::max(tc128_ws, scalar_ws);

      // Workspace sizing is invariant across runtime toggle (0 vs 1) so one
      // compiled engine supports instant runtime fallback without recompile.
      LiteRtNvidiaSetDecodeAttentionTc128(1);
      const size_t ws_enabled =
          build->getWorkspaceSize(io.data(), 4, &io[4], 1);
      LiteRtNvidiaSetDecodeAttentionTc128(0);
      const size_t ws_disabled =
          build->getWorkspaceSize(io.data(), 4, &io[4], 1);
      LiteRtNvidiaSetDecodeAttentionTc128(-1);

      EXPECT_EQ(ws_enabled, expected)
          << "seq=" << seq << " mask_rows=" << mask_rows;
      EXPECT_EQ(ws_disabled, expected)
          << "seq=" << seq << " mask_rows=" << mask_rows;
      EXPECT_LE(ws_enabled, size_t{9} * 1024 * 1024)
          << "Workspace must stay bounded <= 9 MiB up to 1M";
    }
  }
}

TEST(DecodeAttentionTc128SerializationTest,
     NonMatchingGeometriesAndModesStayUntouched) {
  EnsureDecodeAttentionPluginRegistered();
  std::unique_ptr<nvinfer1::IPluginV3> fp16_plugin(
      CreateDecodeAttentionPlugin(-1.0e9f));
  ASSERT_NE(fp16_plugin, nullptr);
  auto* build = BuildOf(fp16_plugin.get());
  ASSERT_NE(build, nullptr);

  // Narrow-GQA depth-128 and depth-256 decode geometries must stay on the
  // existing scalar decode workspace (never inflated by tc128).
  struct ScalarCase {
    int32_t heads;
    int32_t rows;
    int32_t mask_rows;
    int32_t seq;
    int32_t depth;
  };
  const std::vector<ScalarCase> scalar_cases = {
      {2, 4, 1, 65536, 128},    // narrow GQA depth-128
      {2, 8, 1, 65536, 128},    // narrow GQA depth-128
      {4, 4, 1, 65536, 256},    // depth-256 local attention
      {4, 6, 1, 65536, 256},    // depth-256 full attention
      {4, 8, 1, 65536, 256},    // depth-256 local attention
      {2, 16, 1, 65536, 256},   // depth-256 wide GQA
  };
  for (const auto& c : scalar_cases) {
    EXPECT_FALSE(LiteRtNvidiaDecodeAttentionTc128Supports(
        c.heads, c.rows, c.mask_rows, c.depth));
    auto io = MakeDecodeIo(c.heads, c.rows, c.mask_rows, c.seq, c.depth);
    EXPECT_EQ(build->getWorkspaceSize(io.data(), 4, &io[4], 1),
              LiteRtNvidiaDecodeAttentionWorkspaceBytes(c.heads, c.rows, c.seq,
                                                        c.depth))
        << "heads=" << c.heads << " rows=" << c.rows << " depth=" << c.depth;
  }

  // Depth-512 global attention stays on GlobalAttentionWorkspaceBytes.
  {
    EXPECT_FALSE(LiteRtNvidiaDecodeAttentionTc128Supports(2, 16, 1, 512));
    auto io = MakeDecodeIo(2, 16, 1, 65536, 512);
    EXPECT_EQ(build->getWorkspaceSize(io.data(), 4, &io[4], 1),
              LiteRtNvidiaGlobalAttentionWorkspaceBytes(16, 1, 65536, 512));
  }

  // Bias mode and INT8 cache mode stay on scalar decode workspace even at
  // rows=16, depth=128.
  {
    std::unique_ptr<nvinfer1::IPluginV3> bias_plugin(
        CreateDecodeAttentionPlugin(-1.0e4f, false, nullptr, 0, 0, false,
                                    /*has_sink=*/true, false));
    ASSERT_NE(bias_plugin, nullptr);
    std::array<nvinfer1::DynamicPluginTensorDesc, 6> bio{};
    auto base = MakeDecodeIo(2, 16, 1, 65536, 128);
    for (int i = 0; i < 4; ++i) bio[i] = base[i];
    bio[4].desc.dims = nvinfer1::Dims4{1, 2, 16, 1};
    bio[4].desc.type = nvinfer1::DataType::kBF16;
    bio[4].desc.format = nvinfer1::TensorFormat::kLINEAR;
    bio[4].min = bio[4].opt = bio[4].max = bio[4].desc.dims;
    bio[5] = base[4];
    EXPECT_EQ(BuildOf(bias_plugin.get())
                  ->getWorkspaceSize(bio.data(), 5, &bio[5], 1),
              LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 16, 65536, 128));
  }
  {
    const LiteRtNvidiaInt8CacheParams int8 = {0.05f, 0, 0.05f, 0, false};
    std::unique_ptr<nvinfer1::IPluginV3> int8_plugin(
        CreateDecodeAttentionPlugin(-1.0e9f, false, &int8));
    ASSERT_NE(int8_plugin, nullptr);
    auto io = MakeDecodeIo(2, 16, 1, 65536, 128, nvinfer1::DataType::kBF16,
                           nvinfer1::DataType::kINT8);
    EXPECT_EQ(BuildOf(int8_plugin.get())
                  ->getWorkspaceSize(io.data(), 4, &io[4], 1),
              LiteRtNvidiaDecodeAttentionWorkspaceBytes(2, 16, 65536, 128));
  }
}

}  // namespace
}  // namespace litert::nvidia
