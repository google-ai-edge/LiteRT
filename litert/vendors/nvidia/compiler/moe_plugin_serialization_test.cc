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
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "weight_loader/streaming/stream_packing.h"
#include "tflite/schema/schema_generated.h"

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
  EXPECT_EQ(creator_fields->nbFields, 34);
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

TEST(MoePluginSerializationTest, RuntimeLocalCreatorFlagControlsAnnouncement) {
  constexpr int32_t kExperts = 8;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;
  constexpr uint64_t kOff = 1024;
  MoeExpertSource src = MakeSource(kExperts, kDim, kHidden);
  for (int i = 0; i < 14; ++i) src.offsets[i] += kOff;
  src.model_size += kOff;
  const std::unique_ptr<nvinfer1::IPluginV3> proto(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/3, src));
  ASSERT_NE(proto, nullptr);
  const auto* fields = RuntimeOf(proto.get())->getFieldsToSerialize();

  struct Guard {
    bool prev = MoeArenaLoadingEnabled();
    Guard() {
      ClearAnnouncedMoeArenasForTest();
      SetMoeArenaLoadingEnabled(false);
    }
    ~Guard() {
      ClearAnnouncedMoeArenasForTest();
      SetMoeArenaLoadingEnabled(prev);
    }
  } guard;

  // Unloaded creator does not announce when process flag is false.
  auto disabled_creator = NewMoePluginCreator(/*loading_enabled=*/false);
  ASSERT_NE(disabled_creator, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> p_off(disabled_creator->createPlugin(
      "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(p_off, nullptr);
  EXPECT_TRUE(AnnouncedMoeArenasForTest().empty());

  // Loading-enabled runtime-local creator announces without mutating any
  // process-wide flag or environment variable.
  auto enabled_creator = NewMoePluginCreator(/*loading_enabled=*/true);
  ASSERT_NE(enabled_creator, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> p_on(enabled_creator->createPlugin(
      "moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(p_on, nullptr);
  EXPECT_FALSE(MoeArenaLoadingEnabled());
  const auto announced = AnnouncedMoeArenasForTest();
  ASSERT_EQ(announced.size(), 1u);
  EXPECT_EQ(announced[0].file_offset, kOff);
  EXPECT_EQ(announced[0].use_count, 1u);
}

size_t FieldElementBytes(nvinfer1::PluginFieldType type) {
  switch (type) {
    case nvinfer1::PluginFieldType::kCHAR:
      return 1;
    case nvinfer1::PluginFieldType::kINT32:
    case nvinfer1::PluginFieldType::kFLOAT32:
      return 4;
    case nvinfer1::PluginFieldType::kINT64:
      return 8;
    default:
      return 1;
  }
}

TEST(MoePluginSerializationTest, ResidentModelSerializesAsBefore) {
  constexpr int32_t kExperts = 16;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kDim = 128;
  constexpr int32_t kHidden = 64;
  const MoeExpertSource resident = MakeSource(kExperts, kDim, kHidden);

  const std::unique_ptr<nvinfer1::IPluginV3> p(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/2, resident));
  ASSERT_NE(p, nullptr);
  const auto* fields = RuntimeOf(p.get())->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);

  // Exact 20 legacy field names, types, and lengths — no stream_block field.
  static constexpr const char* kExpectedNames[20] = {
      "experts",     "top_k",
      "model_dim",   "hidden_dim",
      "gate",        "scale_type",
      "model_size",  "offsets",
      "sizes",       "model_path",
      "router_scale_type", "routed",
      "norm_eps",    "router_multiplier",
      "dense_scale_type",  "dense_hidden",
      "block",       "dense_gate",
      "residual_multiplier", "unique_rows",
  };
  ASSERT_EQ(fields->nbFields, 20);
  for (int i = 0; i < 20; ++i) {
    EXPECT_STREQ(fields->fields[i].name, kExpectedNames[i]) << "field " << i;
    EXPECT_NE(std::strcmp(fields->fields[i].name, "stream_block"), 0);
  }

  // Round-trip through the runtime creator produces byte-identical fields.
  EnsureMoePluginRegistered();
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  const std::unique_ptr<nvinfer1::IPluginV3> restored(
      creator->createPlugin("moe", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  const auto* rfields = RuntimeOf(restored.get())->getFieldsToSerialize();
  ASSERT_EQ(rfields->nbFields, fields->nbFields);
  for (int i = 0; i < fields->nbFields; ++i) {
    EXPECT_STREQ(rfields->fields[i].name, fields->fields[i].name);
    EXPECT_EQ(rfields->fields[i].type, fields->fields[i].type);
    EXPECT_EQ(rfields->fields[i].length, fields->fields[i].length);
    const size_t nbytes = static_cast<size_t>(fields->fields[i].length) *
                          FieldElementBytes(fields->fields[i].type);
    if (nbytes > 0) {
      ASSERT_NE(fields->fields[i].data, nullptr);
      ASSERT_NE(rfields->fields[i].data, nullptr);
      EXPECT_EQ(
          std::memcmp(fields->fields[i].data, rfields->fields[i].data, nbytes),
          0)
          << "field " << fields->fields[i].name;
    }
  }

  // Streamed source appends the single optional trailing stream_block field
  // and round-trips cleanly without path or offsets.
  MoeExpertSource streamed;
  streamed.scale_type = 0;
  for (int i = 0; i < 6; ++i) streamed.sizes[i] = resident.sizes[i];
  streamed.stream_external_buffer_id = 42;
  streamed.stream_record_stride = 16384;
  const std::unique_ptr<nvinfer1::IPluginV3> sp(
      CreateMoePlugin(kExperts, kTopK, kDim, kHidden, /*gate=*/2, streamed));
  ASSERT_NE(sp, nullptr);
  const auto* sfields = RuntimeOf(sp.get())->getFieldsToSerialize();
  ASSERT_EQ(sfields->nbFields, 21);
  EXPECT_STREQ(sfields->fields[20].name, "stream_block");
  EXPECT_EQ(sfields->fields[20].type, nvinfer1::PluginFieldType::kINT64);
  EXPECT_EQ(sfields->fields[20].length, 2);
  const auto* sb = static_cast<const int64_t*>(sfields->fields[20].data);
  EXPECT_EQ(sb[0], 42);
  EXPECT_EQ(sb[1], 16384);

  const std::unique_ptr<nvinfer1::IPluginV3> sp_restored(
      creator->createPlugin("moe", sfields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(sp_restored, nullptr);
  const auto* srfields = RuntimeOf(sp_restored.get())->getFieldsToSerialize();
  ASSERT_EQ(srfields->nbFields, 21);
  EXPECT_STREQ(srfields->fields[20].name, "stream_block");
  const auto* srb = static_cast<const int64_t*>(srfields->fields[20].data);
  EXPECT_EQ(srb[0], 42);
  EXPECT_EQ(srb[1], 16384);
}

TEST(MoePluginSerializationTest, AllSixInputsMustNameOneBlock) {
  constexpr int32_t kExperts = 8;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kDim = 64;
  constexpr int32_t kHidden = 32;
  constexpr uint32_t kStride = 4096;
  constexpr uint64_t kBankLen = static_cast<uint64_t>(kExperts) * kStride;

  // Build a minimal 10-input CUSTOM "moe" op whose six expert inputs (3..8)
  // are unmapped (empty bytes) constants with distinct model buffer ids.
  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  const auto add_tensor = [&](LiteRtElementType dtype,
                              std::initializer_list<int32_t> dims,
                              bool with_empty_weights) -> LiteRtTensorT* {
    auto& t = sg.EmplaceTensor();
    t.SetType(MakeRankedTensorType(dtype, dims));
    if (with_empty_weights) {
      t.Weights().SetBufferManager(model.Buffers());
      t.Weights().SetBufferId(model.Buffers()->RegisterOwnedBuffer(
          ::litert::OwningBufferRef<uint8_t>()));
    }
    return &t;
  };

  LiteRtTensorT* x = add_tensor(kLiteRtElementTypeFloat32, {1, 1, kDim}, false);
  LiteRtTensorT* tw =
      add_tensor(kLiteRtElementTypeFloat32, {1, 1, kTopK}, false);
  LiteRtTensorT* ti = add_tensor(kLiteRtElementTypeInt32, {1, 1, kTopK}, false);
  LiteRtTensorT* expert_inputs[6] = {
      add_tensor(kLiteRtElementTypeInt4, {kHidden * kExperts, kDim}, true),
      add_tensor(kLiteRtElementTypeFloat32, {kHidden * kExperts, kDim / 32},
                 true),
      add_tensor(kLiteRtElementTypeInt4, {kHidden * kExperts, kDim}, true),
      add_tensor(kLiteRtElementTypeFloat32, {kHidden * kExperts, kDim / 32},
                 true),
      add_tensor(kLiteRtElementTypeInt4, {kDim * kExperts, kHidden}, true),
      add_tensor(kLiteRtElementTypeFloat32, {kDim * kExperts, kHidden / 32},
                 true),
  };
  LiteRtTensorT* per_scale = add_tensor(kLiteRtElementTypeFloat32, {kExperts},
                                        true);
  LiteRtTensorT* out =
      add_tensor(kLiteRtElementTypeFloat32, {1, 1, kDim}, false);

  auto& op_t = sg.EmplaceOp();
  op_t.SetOpCode(kLiteRtOpCodeTflCustom);
  op_t.SetCustomCode("moe");
  ::litert::internal::AttachInput(x, op_t);
  ::litert::internal::AttachInput(tw, op_t);
  ::litert::internal::AttachInput(ti, op_t);
  for (int i = 0; i < 6; ++i) {
    ::litert::internal::AttachInput(expert_inputs[i], op_t);
  }
  ::litert::internal::AttachInput(per_scale, op_t);
  ::litert::internal::AttachOutput(out, op_t);

  const LiteRtCompilerContext* ctx = LrtGetCompilerContext();
  const litert::compiler::Op op(ctx, &op_t);

  auto make_all_same_sources = [&](uint32_t ext_id) {
    WindowedMoeStreamSourceMap map;
    for (int i = 0; i < 6; ++i) {
      const int32_t buf_id = op.Inputs()[3 + i].Weights().BufferId();
      EXPECT_GE(buf_id, 0);
      WindowedMoeStreamSourceEntry entry;
      entry.external_buffer_id = ext_id;
      entry.model_buffer_id = buf_id;
      entry.length = kBankLen;
      entry.packing = weight_loader::streaming::kMoeExpertRecordsPackingV1;
      map[buf_id] = entry;
    }
    return map;
  };

  // Valid: all 6 inputs point to the same external block with valid packing.
  {
    const auto sources = make_all_same_sources(/*ext_id=*/7);
    ResolvedStreamedMoeBlock resolved;
    const char* reject = nullptr;
    EXPECT_EQ(ResolveStreamedMoeSixInputs(op, &sources, kExperts, kDim, kHidden,
                                          kMoeWeightsInt4, &resolved, &reject),
              StreamedMoeSixInputsStatus::kStreamedValid);
    EXPECT_EQ(reject, nullptr);
    EXPECT_EQ(resolved.external_buffer_id, 7u);
    EXPECT_EQ(resolved.record_stride, kStride);
    EXPECT_EQ(resolved.scale_type, 0);
  }

  // Reject: changing ANY single input among 3..8 to a different external block.
  for (int mismatch = 0; mismatch < 6; ++mismatch) {
    auto sources = make_all_same_sources(/*ext_id=*/7);
    const int32_t buf_id = op.Inputs()[3 + mismatch].Weights().BufferId();
    sources[buf_id].external_buffer_id = 8;
    const char* reject = nullptr;
    EXPECT_EQ(ResolveStreamedMoeSixInputs(op, &sources, kExperts, kDim, kHidden,
                                          kMoeWeightsInt4, nullptr, &reject),
              StreamedMoeSixInputsStatus::kStreamedInvalid)
        << "mismatch input=" << (3 + mismatch);
    EXPECT_STREQ(reject, "stream_block_mismatch");
  }

  // Reject: omitting ANY single input among 3..8 (only 5 of 6 streamed).
  for (int missing = 0; missing < 6; ++missing) {
    auto sources = make_all_same_sources(/*ext_id=*/7);
    const int32_t buf_id = op.Inputs()[3 + missing].Weights().BufferId();
    sources.erase(buf_id);
    const char* reject = nullptr;
    EXPECT_EQ(ResolveStreamedMoeSixInputs(op, &sources, kExperts, kDim, kHidden,
                                          kMoeWeightsInt4, nullptr, &reject),
              StreamedMoeSixInputsStatus::kStreamedInvalid)
        << "missing input=" << (3 + missing);
    EXPECT_STREQ(reject, "stream_block_mismatch");
  }

  // Reject: wrong packing on one input.
  {
    auto sources = make_all_same_sources(/*ext_id=*/7);
    const int32_t buf_id = op.Inputs()[5].Weights().BufferId();
    sources[buf_id].packing = weight_loader::streaming::kExpertRecordsPackingV1;
    const char* reject = nullptr;
    EXPECT_EQ(ResolveStreamedMoeSixInputs(op, &sources, kExperts, kDim, kHidden,
                                          kMoeWeightsInt4, nullptr, &reject),
              StreamedMoeSixInputsStatus::kStreamedInvalid);
    EXPECT_STREQ(reject, "stream_packing_mismatch");
  }

  // Reject: weight tensor element count mismatch.
  {
    const auto sources = make_all_same_sources(/*ext_id=*/7);
    expert_inputs[0]->SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt4, {kHidden * kExperts, 32}));
    const char* reject = nullptr;
    EXPECT_EQ(ResolveStreamedMoeSixInputs(op, &sources, kExperts, kDim, kHidden,
                                          kMoeWeightsInt4, nullptr, &reject),
              StreamedMoeSixInputsStatus::kStreamedInvalid);
    EXPECT_STREQ(reject, "weight_tensor");
    expert_inputs[0]->SetType(MakeRankedTensorType(
        kLiteRtElementTypeInt4, {kHidden * kExperts, kDim}));
  }

  // Resident (none of the 6 inputs in stream_sources) -> kNotStreamed.
  {
    const WindowedMoeStreamSourceMap empty;
    EXPECT_EQ(ResolveStreamedMoeSixInputs(op, &empty, kExperts, kDim, kHidden,
                                          kMoeWeightsInt4, nullptr, nullptr),
              StreamedMoeSixInputsStatus::kNotStreamed);
  }
}

}  // namespace
}  // namespace litert::nvidia
