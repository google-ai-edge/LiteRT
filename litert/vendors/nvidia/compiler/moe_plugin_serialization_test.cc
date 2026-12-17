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
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"

namespace {

// Minimal in-process TensorRT plugin registry so REGISTER_TENSORRT_PLUGIN in
// moe_plugin.cc registers MoePluginCreator without loading libtensorrt_rtx.so
// or requiring a GPU.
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

MoeExpertSource MakeSource(int32_t experts, int32_t model_dim,
                           int32_t hidden_dim, bool with_router = false,
                           int32_t dense_hidden = 0) {
  MoeExpertSource source;
  source.model_path = "fake_model.litertlm";
  source.scale_type = 0;  // FP32
  source.router_scale_type = with_router ? 0 : -1;
  source.dense_scale_type = dense_hidden > 0 ? 0 : -1;
  source.dense_hidden = dense_hidden;
  const uint64_t gate_rows = static_cast<uint64_t>(hidden_dim) * experts;
  const uint64_t down_rows = static_cast<uint64_t>(model_dim) * experts;
  const uint64_t sizes[14] = {
      gate_rows * model_dim / 2,
      gate_rows * model_dim / 2,
      down_rows * hidden_dim / 2,
      gate_rows * (model_dim / 32) * 4,
      gate_rows * (model_dim / 32) * 4,
      down_rows * (hidden_dim / 32) * 4,
      with_router ? static_cast<uint64_t>(experts) * model_dim / 2 : 0,
      with_router ? static_cast<uint64_t>(experts) * (model_dim / 32) * 4 : 0,
      static_cast<uint64_t>(dense_hidden) * model_dim / 2,
      static_cast<uint64_t>(dense_hidden) * model_dim / 2,
      static_cast<uint64_t>(dense_hidden) * (model_dim / 32) * 4,
      static_cast<uint64_t>(dense_hidden) * (model_dim / 32) * 4,
      dense_hidden > 0 ? static_cast<uint64_t>(model_dim) * dense_hidden / 2
                       : 0,
      dense_hidden > 0
          ? static_cast<uint64_t>(model_dim) * (dense_hidden / 32) * 4
          : 0,
  };
  uint64_t offset = 0;
  for (int i = 0; i < 14; ++i) {
    source.offsets[i] = offset;
    source.sizes[i] = sizes[i];
    offset += sizes[i];
  }
  source.model_size = offset;
  return source;
}

nvinfer1::IPluginV3OneRuntime* RuntimeOf(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
}

bool FindFloatField(const nvinfer1::PluginFieldCollection* fields,
                    const char* name, float* out) {
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    if (std::strcmp(fields->fields[i].name, name) == 0) {
      EXPECT_EQ(fields->fields[i].type, nvinfer1::PluginFieldType::kFLOAT32);
      EXPECT_EQ(fields->fields[i].length, 1);
      if (out != nullptr && fields->fields[i].data != nullptr) {
        *out = *static_cast<const float*>(fields->fields[i].data);
      }
      return true;
    }
  }
  return false;
}

TEST(MoePluginSerializationTest, MoeSupportsValidatesSoftcaps) {
  const auto supports = [](LiteRtNvidiaMoeShape shape) {
    return LiteRtNvidiaMoeSupports(&shape);
  };
  // Decode row count (<= 8) validates purely on CPU without touching CUDA.
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 1, 1, 0.0f, 0.0f}));
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 2, 1, 0.0f, 0.0f}));
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 3, 1, 0.0f, 0.0f}));
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 3, 1, -0.0f, -0.0f}));
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 3, 1, 4.0f, 25.0f}));
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 3, 1, 4.0f, 0.0f}));
  EXPECT_TRUE(supports({1, 8, 128, 2304, 1152, 3, 1, 0.0f, 25.0f}));

  // Non-SiLU activations must reject positive softcaps.
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 1, 1, 4.0f, 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 1, 1, 0.0f, 25.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 2, 1, 4.0f, 25.0f}));

  // Negative, NaN, and infinite softcaps must be rejected.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 3, 1, -1.0f, 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 3, 1, 0.0f, -0.1f}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 3, 1, nan, 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 3, 1, 0.0f, nan}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 3, 1, inf, 0.0f}));
  EXPECT_FALSE(supports({1, 8, 128, 2304, 1152, 3, 1, 0.0f, -inf}));
}

TEST(MoePluginSerializationTest, SerializationCompatibilityAndRoundTrip) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;
  const MoeExpertSource source = MakeSource(kExperts, kDim, kHidden);

  // Invalid softcaps rejected at creation time.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/1, source, false,
                      -1.0f, 1.0f, false, 0, 1.0f, false, false, 0, true, false,
                      /*logits_fp32=*/false, /*gate_softcap=*/4.0f, 0.0f),
      nullptr);
  EXPECT_EQ(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/2, source, false,
                      -1.0f, 1.0f, false, 0, 1.0f, false, false, 0, true, false,
                      /*logits_fp32=*/false, 0.0f, /*up_softcap=*/25.0f),
      nullptr);
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                            false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                            true, false, /*logits_fp32=*/false, -4.0f, 25.0f),
            nullptr);
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                            false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                            true, false, /*logits_fp32=*/false, nan, 25.0f),
            nullptr);
  EXPECT_EQ(CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                            false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                            true, false, /*logits_fp32=*/false, 4.0f, inf),
            nullptr);

  // Uncapped plugins serialize the exact legacy 20 fields (byte-compatible).
  for (const float zero : {0.0f, -0.0f}) {
    const std::unique_ptr<nvinfer1::IPluginV3> uncapped(
        CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                        false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                        true, false, /*logits_fp32=*/false, zero, zero));
    ASSERT_NE(uncapped, nullptr);
    const auto* fields = RuntimeOf(uncapped.get())->getFieldsToSerialize();
    ASSERT_EQ(fields->nbFields, 20);
    EXPECT_FALSE(FindFloatField(fields, "gate_softcap", nullptr));
    EXPECT_FALSE(FindFloatField(fields, "up_softcap", nullptr));
  }

  // One-sided softcaps serialize only the active field.
  {
    const std::unique_ptr<nvinfer1::IPluginV3> gate_only(
        CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                        false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                        true, false, /*logits_fp32=*/false, 4.0f, 0.0f));
    ASSERT_NE(gate_only, nullptr);
    const auto* fields = RuntimeOf(gate_only.get())->getFieldsToSerialize();
    ASSERT_EQ(fields->nbFields, 21);
    float value = 0.0f;
    EXPECT_TRUE(FindFloatField(fields, "gate_softcap", &value));
    EXPECT_FLOAT_EQ(value, 4.0f);
    EXPECT_FALSE(FindFloatField(fields, "up_softcap", nullptr));
  }
  {
    const std::unique_ptr<nvinfer1::IPluginV3> up_only(
        CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source,
                        false, -1.0f, 1.0f, false, 0, 1.0f, false, false, 0,
                        true, false, /*logits_fp32=*/false, 0.0f, 25.0f));
    ASSERT_NE(up_only, nullptr);
    const auto* fields = RuntimeOf(up_only.get())->getFieldsToSerialize();
    ASSERT_EQ(fields->nbFields, 21);
    float value = 0.0f;
    EXPECT_FALSE(FindFloatField(fields, "gate_softcap", nullptr));
    EXPECT_TRUE(FindFloatField(fields, "up_softcap", &value));
    EXPECT_FLOAT_EQ(value, 25.0f);
  }

  // Both softcaps (Inkling-2-Mini values) serialize, clone, and round-trip.
  const std::unique_ptr<nvinfer1::IPluginV3> capped(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, source, false,
                      -1.0f, 1.0f, false, 0, 1.0f, false, false, 0, true, false,
                      /*logits_fp32=*/false, 4.0f, 25.0f));
  ASSERT_NE(capped, nullptr);
  const auto* fields = RuntimeOf(capped.get())->getFieldsToSerialize();
  ASSERT_EQ(fields->nbFields, 22);
  float gate_cap = 0.0f;
  float up_cap = 0.0f;
  EXPECT_TRUE(FindFloatField(fields, "gate_softcap", &gate_cap));
  EXPECT_TRUE(FindFloatField(fields, "up_softcap", &up_cap));
  EXPECT_FLOAT_EQ(gate_cap, 4.0f);
  EXPECT_FLOAT_EQ(up_cap, 25.0f);

  const std::unique_ptr<nvinfer1::IPluginV3> cloned(capped->clone());
  ASSERT_NE(cloned, nullptr);
  const auto* cloned_fields = RuntimeOf(cloned.get())->getFieldsToSerialize();
  ASSERT_EQ(cloned_fields->nbFields, 22);
  EXPECT_TRUE(FindFloatField(cloned_fields, "gate_softcap", &gate_cap));
  EXPECT_TRUE(FindFloatField(cloned_fields, "up_softcap", &up_cap));
  EXPECT_FLOAT_EQ(gate_cap, 4.0f);
  EXPECT_FLOAT_EQ(up_cap, 25.0f);

  EnsureMoePluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  const auto* creator_fields = creator->getFieldNames();
  ASSERT_NE(creator_fields, nullptr);
  EXPECT_EQ(creator_fields->nbFields, 33);
  EXPECT_TRUE(FindFloatField(creator_fields, "gate_softcap", nullptr));
  EXPECT_TRUE(FindFloatField(creator_fields, "up_softcap", nullptr));

  const std::unique_ptr<nvinfer1::IPluginV3> restored(
      creator->createPlugin("moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  const auto* restored_fields =
      RuntimeOf(restored.get())->getFieldsToSerialize();
  ASSERT_EQ(restored_fields->nbFields, 22);
  EXPECT_TRUE(FindFloatField(restored_fields, "gate_softcap", &gate_cap));
  EXPECT_TRUE(FindFloatField(restored_fields, "up_softcap", &up_cap));
  EXPECT_FLOAT_EQ(gate_cap, 4.0f);
  EXPECT_FLOAT_EQ(up_cap, 25.0f);

  // Backward compatibility: deserializing the 20 legacy fields succeeds with
  // softcaps defaulted to 0 and omitted on re-serialization.
  std::vector<nvinfer1::PluginField> legacy(fields->fields,
                                            fields->fields + 20);
  const nvinfer1::PluginFieldCollection legacy_col = {
      static_cast<int32_t>(legacy.size()), legacy.data()};
  const std::unique_ptr<nvinfer1::IPluginV3> legacy_restored(
      creator->createPlugin("moe", &legacy_col,
                            nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(legacy_restored, nullptr);
  EXPECT_EQ(RuntimeOf(legacy_restored.get())->getFieldsToSerialize()->nbFields,
            20);

  // Corrupted serialized fields are rejected by createPlugin.
  {
    std::vector<nvinfer1::PluginField> bad(fields->fields,
                                           fields->fields + fields->nbFields);
    const float bad_cap = -2.0f;
    bad[20].data = &bad_cap;
    const nvinfer1::PluginFieldCollection bad_col = {
        static_cast<int32_t>(bad.size()), bad.data()};
    EXPECT_EQ(creator->createPlugin("moe", &bad_col,
                                    nvinfer1::TensorRTPhase::kRUNTIME),
              nullptr);
  }
  {
    std::vector<nvinfer1::PluginField> bad(fields->fields,
                                           fields->fields + fields->nbFields);
    const int32_t gelu_gate = 2;
    bad[4].data = &gelu_gate;
    const nvinfer1::PluginFieldCollection bad_col = {
        static_cast<int32_t>(bad.size()), bad.data()};
    EXPECT_EQ(creator->createPlugin("moe", &bad_col,
                                    nvinfer1::TensorRTPhase::kRUNTIME),
              nullptr);
  }

  // Softcaps coexist with logits_routed (20 + 4 + 2 = 26 fields) and
  // block/slot_rows (20 + 1 + 2 = 23 fields).
  {
    const std::unique_ptr<nvinfer1::IPluginV3> logits_capped(CreateMoePlugin(
        kExperts, kTopK, kDim, kHidden, /*gate=*/3, source, false, -1.0f, 1.0f,
        false, 0, 1.0f, false, /*logits_routed=*/true, /*logits_offset=*/16,
        /*logits_renormalize=*/true, /*select_bf16_prob=*/true,
        /*logits_fp32=*/false, 4.0f, 25.0f));
    ASSERT_NE(logits_capped, nullptr);
    const auto* lf = RuntimeOf(logits_capped.get())->getFieldsToSerialize();
    ASSERT_EQ(lf->nbFields, 26);
    const std::unique_ptr<nvinfer1::IPluginV3> lf_restored(
        creator->createPlugin("moe", lf, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(lf_restored, nullptr);
    ASSERT_EQ(RuntimeOf(lf_restored.get())->getFieldsToSerialize()->nbFields,
              26);
    EXPECT_TRUE(
        FindFloatField(RuntimeOf(lf_restored.get())->getFieldsToSerialize(),
                       "gate_softcap", &gate_cap));
    EXPECT_TRUE(
        FindFloatField(RuntimeOf(lf_restored.get())->getFieldsToSerialize(),
                       "up_softcap", &up_cap));
    EXPECT_FLOAT_EQ(gate_cap, 4.0f);
    EXPECT_FLOAT_EQ(up_cap, 25.0f);
  }
  {
    const MoeExpertSource block_source =
        MakeSource(kExperts, kDim, kHidden, /*with_router=*/true,
                   /*dense_hidden=*/64);
    const std::unique_ptr<nvinfer1::IPluginV3> block_capped(CreateMoePlugin(
        kExperts, kTopK, kDim, kHidden, /*gate=*/3, block_source,
        /*routed=*/true, /*norm_eps=*/1e-6f, /*router_multiplier=*/1.0f,
        /*block=*/true, /*dense_gate=*/1, /*residual_multiplier=*/1.0f,
        /*slot_rows=*/false, /*logits_routed=*/false, 0, true, false,
        /*logits_fp32=*/false, 4.0f, 25.0f));
    ASSERT_NE(block_capped, nullptr);
    const std::unique_ptr<nvinfer1::IPluginV3> slot_rows(
        MoeSlotRowsPlugin(*block_capped));
    ASSERT_NE(slot_rows, nullptr);
    const auto* sf = RuntimeOf(slot_rows.get())->getFieldsToSerialize();
    ASSERT_EQ(sf->nbFields, 23);
    EXPECT_TRUE(FindFloatField(sf, "gate_softcap", &gate_cap));
    EXPECT_TRUE(FindFloatField(sf, "up_softcap", &up_cap));
    EXPECT_FLOAT_EQ(gate_cap, 4.0f);
    EXPECT_FLOAT_EQ(up_cap, 25.0f);
  }
}

TEST(MoePluginSerializationTest,
     OrderMoeArenaPlacementPrioritizesUseCountAndTieBreaksDeterministically) {
  // Empty and single-entry edge cases.
  EXPECT_TRUE(OrderMoeArenaPlacement({}).empty());
  EXPECT_EQ(OrderMoeArenaPlacement({{1000, 1, 0}}), std::vector<size_t>{0});

  // Looped model pattern with scrambled announcement order:
  // prelude (use=3), coda (use=3), and looped core (use=9). All 3x core layers
  // must precede single-visit layers, preserving announcement order within each
  // tier.
  const std::vector<MoeArenaPriorityEntry> entries = {
      {/*file_offset=*/500, /*use_count=*/3, /*announce_order=*/0},   // prelude
      {/*file_offset=*/9000, /*use_count=*/3, /*announce_order=*/1},  // coda
      {/*file_offset=*/3000, /*use_count=*/9, /*announce_order=*/2},  // core A
      {/*file_offset=*/1000, /*use_count=*/3, /*announce_order=*/3},  // prelude
      {/*file_offset=*/6000, /*use_count=*/9, /*announce_order=*/4},  // core B
      {/*file_offset=*/2000, /*use_count=*/9, /*announce_order=*/5},  // core C
      {/*file_offset=*/8000, /*use_count=*/3, /*announce_order=*/6},  // coda
  };
  const std::vector<size_t> order = OrderMoeArenaPlacement(entries);
  EXPECT_EQ(order, (std::vector<size_t>{2, 4, 5, 0, 1, 3, 6}));

  // When both use_count and announce_order tie, smaller file_offset comes
  // first deterministically.
  const std::vector<MoeArenaPriorityEntry> tied = {
      {/*file_offset=*/4096, /*use_count=*/3, /*announce_order=*/0},
      {/*file_offset=*/1024, /*use_count=*/3, /*announce_order=*/0},
      {/*file_offset=*/2048, /*use_count=*/3, /*announce_order=*/0},
  };
  EXPECT_EQ(OrderMoeArenaPlacement(tied), (std::vector<size_t>{1, 2, 0}));
}

TEST(MoePluginSerializationTest,
     RuntimeDeserializationCountsArenaUsesAcrossSharedLayersAndEngines) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;

  auto make_shifted_source = [&](uint64_t base_offset) {
    MoeExpertSource s = MakeSource(kExperts, kDim, kHidden);
    for (int i = 0; i < 14; ++i) {
      s.offsets[i] += base_offset;
    }
    s.model_size += base_offset;
    return s;
  };
  const uint64_t kPreludeOff = 0;
  const uint64_t kCoreOff = 1000000;
  const uint64_t kCodaOff = 2000000;
  const MoeExpertSource prelude_src = make_shifted_source(kPreludeOff);
  const MoeExpertSource core_src = make_shifted_source(kCoreOff);
  const MoeExpertSource coda_src = make_shifted_source(kCodaOff);

  const std::unique_ptr<nvinfer1::IPluginV3> prelude_p(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, prelude_src));
  const std::unique_ptr<nvinfer1::IPluginV3> core_p(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, core_src));
  const std::unique_ptr<nvinfer1::IPluginV3> coda_p(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, coda_src));
  ASSERT_NE(prelude_p, nullptr);
  ASSERT_NE(core_p, nullptr);
  ASSERT_NE(coda_p, nullptr);

  EnsureMoePluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);

  struct ScopedAnnounceGuard {
    bool prev_loading = MoeArenaLoadingEnabled();
    ScopedAnnounceGuard() {
      ClearAnnouncedMoeArenasForTest();
      SetMoeArenaLoadingEnabled(true);
    }
    ~ScopedAnnounceGuard() {
      ClearAnnouncedMoeArenasForTest();
      SetMoeArenaLoadingEnabled(prev_loading);
    }
  } guard;

  // Simulate 2 engines (e.g. decode + prefill) deserializing prelude (1x),
  // coda (1x), and a looped core layer (3x) in scrambled order.
  const auto deserialize = [&](nvinfer1::IPluginV3* proto) {
    const auto* fields = RuntimeOf(proto)->getFieldsToSerialize();
    std::unique_ptr<nvinfer1::IPluginV3> inst(creator->createPlugin(
        "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(inst, nullptr);
  };
  for (int engine = 0; engine < 2; ++engine) {
    deserialize(prelude_p.get());
    deserialize(coda_p.get());
    deserialize(core_p.get());
    deserialize(core_p.get());
    deserialize(core_p.get());
  }

  const std::vector<MoeArenaPriorityEntry> announced =
      AnnouncedMoeArenasForTest();
  ASSERT_EQ(announced.size(), 3u);
  EXPECT_EQ(announced[0].file_offset, kPreludeOff);
  EXPECT_EQ(announced[0].use_count, 2u);
  EXPECT_EQ(announced[0].announce_order, 0u);
  EXPECT_EQ(announced[1].file_offset, kCodaOff);
  EXPECT_EQ(announced[1].use_count, 2u);
  EXPECT_EQ(announced[1].announce_order, 1u);
  EXPECT_EQ(announced[2].file_offset, kCoreOff);
  EXPECT_EQ(announced[2].use_count, 6u);
  EXPECT_EQ(announced[2].announce_order, 2u);

  const std::vector<size_t> order = OrderMoeArenaPlacement(announced);
  ASSERT_EQ(order.size(), 3u);
  EXPECT_EQ(announced[order[0]].file_offset, kCoreOff);
  EXPECT_EQ(announced[order[1]].file_offset, kPreludeOff);
  EXPECT_EQ(announced[order[2]].file_offset, kCodaOff);
}

}  // namespace
}  // namespace litert::nvidia
