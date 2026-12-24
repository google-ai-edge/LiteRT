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

// The creation checks, the serialized fields and the input descriptors of the
// subbyte GEMV plugin for wide scale blocks and zero points. Needs no GPU and
// no TensorRT-RTX shared library.

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/subbyte_gemv_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace {

// Minimal in-process TensorRT plugin registry so REGISTER_TENSORRT_PLUGIN in
// subbyte_gemv_plugin.cc registers its creators without loading
// libtensorrt_rtx.so or requiring a GPU.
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

using PluginPtr = std::unique_ptr<nvinfer1::IPluginV3>;

nvinfer1::IPluginV3OneRuntime* RuntimeOf(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
}

nvinfer1::IPluginV3OneBuild* BuildOf(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
}

nvinfer1::IPluginCreatorV3One* Creator() {
  EnsureSubbyteGemvPluginRegistered();
  return static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaSubbyteGemv", "1", ""));
}

// The arguments of CreateSubbyteGemvPlugin a case sets; the rest keep the
// defaults of a blockwise INT4 GEMV [128, 768].
struct Form {
  int32_t bit_width = 4;
  int32_t rows = 128;
  int32_t columns = 768;
  int32_t gate = 0;
  bool gemm = false;
  int64_t weight_offset = 0;
  int64_t holder_granule = 0;
  int32_t scale_block = 256;
  int64_t scale_offset = -1;
  float norm_eps = -1.0f;
  float norm_multiplier = 1.0f;
  bool row_positions = false;
  bool int8_blockwise = false;
  bool slot_rows = false;
  bool output_fp32 = false;
  bool scales_fp32 = false;
  int32_t gate_first = 0;
  int32_t gate_size = 0;
  bool has_zero_points = false;
  int64_t zero_point_offset = -1;
};

PluginPtr Create(const Form& f) {
  return PluginPtr(CreateSubbyteGemvPlugin(
      f.bit_width, f.rows, f.columns, f.gate, f.gemm, f.weight_offset,
      f.holder_granule, f.scale_block, f.scale_offset, f.norm_eps,
      f.norm_multiplier, f.row_positions, f.int8_blockwise, f.slot_rows,
      f.output_fp32, f.scales_fp32, f.gate_first, f.gate_size,
      f.has_zero_points, f.zero_point_offset));
}

const nvinfer1::PluginField* FindField(
    const nvinfer1::PluginFieldCollection* fields, const char* name) {
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    if (std::strcmp(fields->fields[i].name, name) == 0) {
      return &fields->fields[i];
    }
  }
  return nullptr;
}

// The INT32 or INT64 value of the field `name`, or `missing`.
int64_t FieldValue(const nvinfer1::PluginFieldCollection* fields,
                   const char* name, int64_t missing = -1000) {
  const nvinfer1::PluginField* field = FindField(fields, name);
  if (field == nullptr || field->data == nullptr || field->length != 1) {
    return missing;
  }
  if (field->type == nvinfer1::PluginFieldType::kINT32) {
    return *static_cast<const int32_t*>(field->data);
  }
  if (field->type == nvinfer1::PluginFieldType::kINT64) {
    return *static_cast<const int64_t*>(field->data);
  }
  return missing;
}

std::vector<std::string> FieldNames(
    const nvinfer1::PluginFieldCollection* fields) {
  std::vector<std::string> names;
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    names.push_back(fields->fields[i].name);
  }
  return names;
}

// The fields every plugin has serialized since before the zero points.
std::vector<std::string> LegacyFieldNames() {
  return {"bit_width",      "rows",         "columns",        "gate",
          "gemm",           "weight_offset", "holder_granule", "scale_block",
          "scale_offset",   "norm_eps",     "norm_multiplier", "row_positions",
          "int8_blockwise"};
}

// Whether the plugin's build capability takes `types` as its inputs, and then
// gives a BF16 output.
bool TakesInputTypes(nvinfer1::IPluginV3* plugin,
                     const std::vector<nvinfer1::DataType>& types) {
  nvinfer1::DataType output = nvinfer1::DataType::kINT8;
  if (BuildOf(plugin)->getOutputDataTypes(
          &output, 1, types.data(), static_cast<int32_t>(types.size())) != 0) {
    return false;
  }
  EXPECT_EQ(output, nvinfer1::DataType::kBF16);
  return true;
}

constexpr nvinfer1::DataType kBf16 = nvinfer1::DataType::kBF16;
constexpr nvinfer1::DataType kHalf = nvinfer1::DataType::kHALF;
constexpr nvinfer1::DataType kFloat = nvinfer1::DataType::kFLOAT;
constexpr nvinfer1::DataType kInt8 = nvinfer1::DataType::kINT8;
constexpr nvinfer1::DataType kInt32 = nvinfer1::DataType::kINT32;
constexpr nvinfer1::DataType kInt64 = nvinfer1::DataType::kINT64;

TEST(SubbyteGemvPluginSerializationTest,
     FormsWithoutZeroPointsKeepTheirFields) {
  ASSERT_NE(Creator(), nullptr);
  EXPECT_EQ(Creator()->getFieldNames()->nbFields, 21);
  // A scale per 32 input dims, per-channel scales, and a wide scale block
  // without zero points all serialize the thirteen fields they always did:
  // an engine of an existing model does not change.
  for (const int32_t scale_block : {32, 0, 256}) {
    SCOPED_TRACE(::testing::Message() << "scale_block=" << scale_block);
    Form form;
    form.scale_block = scale_block;
    const PluginPtr plugin = Create(form);
    ASSERT_NE(plugin, nullptr);
    const auto* fields = RuntimeOf(plugin.get())->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(FieldNames(fields), LegacyFieldNames());
    EXPECT_EQ(FieldValue(fields, "scale_block"), scale_block);
    EXPECT_EQ(FindField(fields, "has_zero_points"), nullptr);
    EXPECT_EQ(FindField(fields, "zero_point_offset"), nullptr);
    // The creator restores the same plugin from those fields.
    const PluginPtr restored(Creator()->createPlugin(
        "restored", fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    const auto* restored_fields =
        RuntimeOf(restored.get())->getFieldsToSerialize();
    EXPECT_EQ(FieldNames(restored_fields), LegacyFieldNames());
    EXPECT_EQ(FieldValue(restored_fields, "scale_block"), scale_block);
    // Activation, weights and scales: FP16 per block, BF16 per channel.
    EXPECT_TRUE(TakesInputTypes(
        restored.get(), {kBf16, kInt8, scale_block != 0 ? kHalf : kBf16}));
    EXPECT_FALSE(TakesInputTypes(
        restored.get(),
        {kBf16, kInt8, scale_block != 0 ? kHalf : kBf16, kFloat}));
  }
}

TEST(SubbyteGemvPluginSerializationTest, ScaleBlockIsAMultipleOf32) {
  const auto create = [](int32_t scale_block, int32_t columns,
                         int32_t bit_width = 4) {
    Form form;
    form.scale_block = scale_block;
    form.columns = columns;
    form.bit_width = bit_width;
    return Create(form);
  };
  // Any multiple of 32 that divides the columns.
  EXPECT_NE(create(32, 768), nullptr);
  EXPECT_NE(create(64, 768), nullptr);
  EXPECT_NE(create(96, 768), nullptr);
  EXPECT_NE(create(256, 768), nullptr);
  EXPECT_NE(create(768, 768), nullptr);
  EXPECT_NE(create(256, 6144), nullptr);
  EXPECT_NE(create(256, 18432), nullptr);
  // Not a multiple of 32, not positive, or not a divisor of the columns.
  EXPECT_EQ(create(16, 768), nullptr);
  EXPECT_EQ(create(48, 768), nullptr);
  EXPECT_EQ(create(100, 800), nullptr);
  EXPECT_EQ(create(-32, 768), nullptr);
  EXPECT_EQ(create(-256, 768), nullptr);
  EXPECT_EQ(create(512, 768), nullptr);
  EXPECT_EQ(create(1536, 768), nullptr);
  EXPECT_EQ(create(256, 6144 + 32), nullptr);
  // Blockwise scales are INT4 weights'.
  EXPECT_EQ(create(256, 768, /*bit_width=*/2), nullptr);
  EXPECT_EQ(create(256, 768, /*bit_width=*/8), nullptr);
  EXPECT_EQ(create(32, 768, /*bit_width=*/8), nullptr);
}

TEST(SubbyteGemvPluginSerializationTest, ZeroPointsAreTheBlockwiseGemvs) {
  Form form;
  form.has_zero_points = true;
  // With a wide scale block and with a scale per 32 input dims.
  EXPECT_NE(Create(form), nullptr);
  form.scale_block = 32;
  EXPECT_NE(Create(form), nullptr);
  // Not with per-channel scales, whatever the weights.
  form.scale_block = 0;
  EXPECT_EQ(Create(form), nullptr);
  form.bit_width = 8;
  EXPECT_EQ(Create(form), nullptr);
  form.bit_width = 2;
  EXPECT_EQ(Create(form), nullptr);

  // Every fused form of the blockwise GEMV takes them: the gates (rows are
  // the gate's and the up projection's), the fused norm, slot rows.
  for (const int32_t gate : {1, 2, 3}) {
    Form gated;
    gated.has_zero_points = true;
    gated.gate = gate;
    EXPECT_NE(Create(gated), nullptr) << "gate=" << gate;
    gated.norm_eps = 1e-6f;
    gated.slot_rows = true;
    EXPECT_NE(Create(gated), nullptr) << "gate=" << gate;
    gated.rows = 127;
    EXPECT_EQ(Create(gated), nullptr) << "gate=" << gate;
  }
  Form unknown_gate;
  unknown_gate.has_zero_points = true;
  unknown_gate.gate = 4;
  EXPECT_EQ(Create(unknown_gate), nullptr);

  // The GEMM takes both wide scale blocks and zero points (at block 32 and
  // wider), while rejecting row_positions (INT8 GEMM only) with either.
  Form gemm;
  gemm.gemm = true;
  gemm.columns = 256;
  gemm.scale_block = 32;
  EXPECT_NE(Create(gemm), nullptr);
  gemm.has_zero_points = true;
  EXPECT_NE(Create(gemm), nullptr);
  gemm.row_positions = true;
  EXPECT_EQ(Create(gemm), nullptr);
  gemm.has_zero_points = false;
  gemm.scale_block = 256;
  EXPECT_EQ(Create(gemm), nullptr);
  gemm.row_positions = false;
  EXPECT_NE(Create(gemm), nullptr);
  gemm.has_zero_points = true;
  EXPECT_NE(Create(gemm), nullptr);

  // FP32 outputs and FP32 per-channel scales stay the per-channel GEMV's,
  // and the ranged INT8 SwiGLU has no zero points.
  Form fp32;
  fp32.has_zero_points = true;
  fp32.output_fp32 = true;
  EXPECT_EQ(Create(fp32), nullptr);
  fp32.output_fp32 = false;
  fp32.scales_fp32 = true;
  EXPECT_EQ(Create(fp32), nullptr);
  Form ranged;
  ranged.bit_width = 8;
  ranged.scale_block = 0;
  ranged.rows = 4096;
  ranged.columns = 1024;
  ranged.gate = 3;
  ranged.gate_size = 2048;
  ranged.has_zero_points = true;
  EXPECT_EQ(Create(ranged), nullptr);
}

TEST(SubbyteGemvPluginSerializationTest, ZeroPointOffsetNeedsAHolder) {
  const auto create = [](bool has_zero_points, int64_t holder_granule,
                         int64_t zero_point_offset) {
    Form form;
    form.has_zero_points = has_zero_points;
    form.holder_granule = holder_granule;
    form.zero_point_offset = zero_point_offset;
    return Create(form);
  };
  constexpr int64_t kGranule = 2 << 20;
  // In the holder at an offset the FP32 loads are aligned at, or an input of
  // their own with or without a holder for the weights.
  EXPECT_NE(create(true, kGranule, 0), nullptr);
  EXPECT_NE(create(true, kGranule, 4), nullptr);
  EXPECT_NE(create(true, kGranule, 49164), nullptr);
  EXPECT_NE(create(true, kGranule, -1), nullptr);
  EXPECT_NE(create(true, 0, -1), nullptr);
  // An offset needs zero points and a holder, and is aligned to 4 bytes; -1
  // is the only value that names no offset.
  EXPECT_EQ(create(false, kGranule, 0), nullptr);
  EXPECT_EQ(create(false, kGranule, 4096), nullptr);
  EXPECT_EQ(create(true, 0, 0), nullptr);
  EXPECT_EQ(create(true, 0, 4096), nullptr);
  EXPECT_EQ(create(true, kGranule, 2), nullptr);
  EXPECT_EQ(create(true, kGranule, 4097), nullptr);
  EXPECT_EQ(create(true, kGranule, -2), nullptr);
  EXPECT_EQ(create(true, kGranule, -4), nullptr);
  EXPECT_EQ(create(false, 0, -2), nullptr);
}

TEST(SubbyteGemvPluginSerializationTest, ZeroPointFieldsRoundTrip) {
  ASSERT_NE(Creator(), nullptr);
  // Zero points as an input of their own: one more field.
  Form form;
  form.rows = 256;
  form.columns = 6144;
  form.gate = 3;
  form.norm_eps = 1e-6f;
  form.norm_multiplier = 0.5f;
  form.has_zero_points = true;
  const PluginPtr own_input = Create(form);
  ASSERT_NE(own_input, nullptr);
  const auto* own_fields = RuntimeOf(own_input.get())->getFieldsToSerialize();
  ASSERT_NE(own_fields, nullptr);
  std::vector<std::string> expected = LegacyFieldNames();
  expected.push_back("has_zero_points");
  EXPECT_EQ(FieldNames(own_fields), expected);
  EXPECT_EQ(FieldValue(own_fields, "has_zero_points"), 1);
  EXPECT_EQ(FieldValue(own_fields, "scale_block"), 256);

  // Zero points in the holder, with the scales, in a slot-rows plugin: every
  // optional field in its order.
  form.holder_granule = 2 << 20;
  form.weight_offset = 4096;
  form.scale_offset = 4096 + 256 * 6144 / 2;
  form.zero_point_offset = form.scale_offset + 256 * 24 * 2;
  form.slot_rows = true;
  const PluginPtr in_holder = Create(form);
  ASSERT_NE(in_holder, nullptr);
  expected = LegacyFieldNames();
  expected.push_back("slot_rows");
  expected.push_back("has_zero_points");
  expected.push_back("zero_point_offset");
  const auto check = [&](nvinfer1::IPluginV3* plugin) {
    const auto* fields = RuntimeOf(plugin)->getFieldsToSerialize();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(FieldNames(fields), expected);
    EXPECT_EQ(FieldValue(fields, "bit_width"), 4);
    EXPECT_EQ(FieldValue(fields, "rows"), 256);
    EXPECT_EQ(FieldValue(fields, "columns"), 6144);
    EXPECT_EQ(FieldValue(fields, "gate"), 3);
    EXPECT_EQ(FieldValue(fields, "gemm"), 0);
    EXPECT_EQ(FieldValue(fields, "weight_offset"), 4096);
    EXPECT_EQ(FieldValue(fields, "holder_granule"), 2 << 20);
    EXPECT_EQ(FieldValue(fields, "scale_block"), 256);
    EXPECT_EQ(FieldValue(fields, "scale_offset"), form.scale_offset);
    EXPECT_EQ(FieldValue(fields, "slot_rows"), 1);
    EXPECT_EQ(FieldValue(fields, "has_zero_points"), 1);
    EXPECT_EQ(FieldValue(fields, "zero_point_offset"), form.zero_point_offset);
    const nvinfer1::PluginField* eps = FindField(fields, "norm_eps");
    const nvinfer1::PluginField* multiplier =
        FindField(fields, "norm_multiplier");
    ASSERT_NE(eps, nullptr);
    ASSERT_NE(multiplier, nullptr);
    EXPECT_EQ(*static_cast<const float*>(eps->data), 1e-6f);
    EXPECT_EQ(*static_cast<const float*>(multiplier->data), 0.5f);
    const nvinfer1::PluginField* offset =
        FindField(fields, "zero_point_offset");
    ASSERT_NE(offset, nullptr);
    EXPECT_EQ(offset->type, nvinfer1::PluginFieldType::kINT64);
    EXPECT_EQ(FindField(fields, "has_zero_points")->type,
              nvinfer1::PluginFieldType::kINT32);
  };
  check(in_holder.get());
  const PluginPtr cloned(in_holder->clone());
  ASSERT_NE(cloned, nullptr);
  check(cloned.get());
  const PluginPtr restored(Creator()->createPlugin(
      "restored", RuntimeOf(cloned.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  check(restored.get());
  const PluginPtr attached(RuntimeOf(restored.get())->attachToContext(nullptr));
  ASSERT_NE(attached, nullptr);
  check(attached.get());

  // The slot-rows plugin of a one-sequence plugin keeps the zero points.
  form.slot_rows = false;
  const PluginPtr single = Create(form);
  ASSERT_NE(single, nullptr);
  EXPECT_EQ(FindField(RuntimeOf(single.get())->getFieldsToSerialize(),
                      "slot_rows"),
            nullptr);
  const PluginPtr twin(SubbyteGemvSlotRowsPlugin(*single));
  ASSERT_NE(twin, nullptr);
  check(twin.get());

  // The creator declines fields no creation takes.
  int32_t two = 2;
  int32_t one = 1;
  int32_t bit_width = 4;
  int32_t rows = 128;
  int32_t columns = 768;
  int32_t scale_block = 256;
  int64_t bad_offset = 4096;
  const auto restore = [&](int32_t* has_zero_points, int64_t* offset) {
    std::vector<nvinfer1::PluginField> fields = {
        {"bit_width", &bit_width, nvinfer1::PluginFieldType::kINT32, 1},
        {"rows", &rows, nvinfer1::PluginFieldType::kINT32, 1},
        {"columns", &columns, nvinfer1::PluginFieldType::kINT32, 1},
        {"scale_block", &scale_block, nvinfer1::PluginFieldType::kINT32, 1},
    };
    if (has_zero_points != nullptr) {
      fields.push_back({"has_zero_points", has_zero_points,
                        nvinfer1::PluginFieldType::kINT32, 1});
    }
    if (offset != nullptr) {
      fields.push_back({"zero_point_offset", offset,
                        nvinfer1::PluginFieldType::kINT64, 1});
    }
    const nvinfer1::PluginFieldCollection collection = {
        static_cast<int32_t>(fields.size()), fields.data()};
    return PluginPtr(Creator()->createPlugin(
        "fields", &collection, nvinfer1::TensorRTPhase::kRUNTIME));
  };
  EXPECT_NE(restore(nullptr, nullptr), nullptr);
  EXPECT_NE(restore(&one, nullptr), nullptr);
  EXPECT_EQ(restore(&two, nullptr), nullptr);
  // An offset without a holder, and an offset without zero points.
  EXPECT_EQ(restore(&one, &bad_offset), nullptr);
  EXPECT_EQ(restore(nullptr, &bad_offset), nullptr);
}

TEST(SubbyteGemvPluginSerializationTest, ZeroPointsAreTheInputAfterTheScales) {
  // Zero points as an FP32 input, with and without a fused norm.
  Form form;
  form.has_zero_points = true;
  PluginPtr plugin = Create(form);
  ASSERT_NE(plugin, nullptr);
  EXPECT_TRUE(TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kFloat}));
  EXPECT_FALSE(TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf}));
  EXPECT_FALSE(TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kHalf}));
  EXPECT_FALSE(TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kInt64}));
  EXPECT_FALSE(
      TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kFloat, kFloat}));
  form.norm_eps = 1e-6f;
  plugin = Create(form);
  ASSERT_NE(plugin, nullptr);
  EXPECT_TRUE(
      TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kFloat, kFloat}));
  EXPECT_FALSE(TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kFloat}));

  // Weights, scales and zero points in one holder: three INT64 inputs, then
  // the norm's FP32 scale vector.
  form.holder_granule = 2 << 20;
  form.scale_offset = 128 * 768 / 2;
  form.zero_point_offset = form.scale_offset + 128 * 3 * 2;
  plugin = Create(form);
  ASSERT_NE(plugin, nullptr);
  EXPECT_TRUE(
      TakesInputTypes(plugin.get(), {kBf16, kInt64, kInt64, kInt64, kFloat}));
  EXPECT_FALSE(
      TakesInputTypes(plugin.get(), {kBf16, kInt64, kInt64, kFloat, kFloat}));
  // Zero points of their own beside weights and scales in the holder.
  form.zero_point_offset = -1;
  plugin = Create(form);
  ASSERT_NE(plugin, nullptr);
  EXPECT_TRUE(
      TakesInputTypes(plugin.get(), {kBf16, kInt64, kInt64, kFloat, kFloat}));

  // The descriptors a build negotiates: five linear inputs and the output.
  std::array<nvinfer1::DynamicPluginTensorDesc, 6> io{};
  const nvinfer1::DataType types[] = {kBf16,  kInt64, kInt64,
                                      kFloat, kFloat, kBf16};
  for (int i = 0; i < 6; ++i) {
    io[i].desc.type = types[i];
    io[i].desc.format = nvinfer1::TensorFormat::kLINEAR;
    io[i].desc.dims.nbDims = 1;
    io[i].desc.dims.d[0] = 768;
    io[i].min = io[i].opt = io[i].max = io[i].desc.dims;
  }
  auto* build = BuildOf(plugin.get());
  for (int position = 0; position < 6; ++position) {
    EXPECT_TRUE(build->supportsFormatCombination(position, io.data(), 5, 1))
        << "position=" << position;
  }
  io[3].desc.type = kHalf;
  EXPECT_FALSE(build->supportsFormatCombination(3, io.data(), 5, 1));
  io[3].desc.type = kFloat;
  EXPECT_FALSE(build->supportsFormatCombination(0, io.data(), 4, 1));
  EXPECT_EQ(build->configurePlugin(io.data(), 5, &io[5], 1), 0);
  EXPECT_NE(build->configurePlugin(io.data(), 4, &io[5], 1), 0);
  // A GEMV asks for no workspace, with zero points too.
  EXPECT_EQ(build->getWorkspaceSize(io.data(), 5, &io[5], 1), 0u);

  // The rows' positions stay the GEMM's and the last input: a GEMM with a
  // scale per 32 input dims is created as before.
  Form gemm;
  gemm.gemm = true;
  gemm.columns = 256;
  gemm.scale_block = 32;
  gemm.row_positions = true;
  plugin = Create(gemm);
  ASSERT_NE(plugin, nullptr);
  EXPECT_TRUE(TakesInputTypes(plugin.get(), {kBf16, kInt8, kHalf, kInt32}));
}

TEST(SubbyteGemvPluginSerializationTest,
     EnqueueDeclinesZeroPointsOfAnotherSize) {
  // [128, 768] with a scale block of 256: three zero points a row. A zero
  // points input of another size, and one that is missing, fail the enqueue
  // before anything is launched.
  Form form;
  form.has_zero_points = true;
  const PluginPtr plugin = Create(form);
  ASSERT_NE(plugin, nullptr);
  std::array<nvinfer1::PluginTensorDesc, 4> inputs{};
  inputs[0].type = kBf16;
  inputs[0].dims.nbDims = 2;
  inputs[0].dims.d[0] = 1;
  inputs[0].dims.d[1] = 768;
  inputs[1].type = kInt8;
  inputs[1].dims.nbDims = 1;
  inputs[1].dims.d[0] = 128 * 768 / 2;
  inputs[2].type = kHalf;
  inputs[2].dims.nbDims = 1;
  inputs[2].dims.d[0] = 128 * 3;
  inputs[3].type = kFloat;
  inputs[3].dims.nbDims = 1;
  inputs[3].dims.d[0] = 128 * 24;  // a zero point per 32 input dims
  for (auto& input : inputs) input.format = nvinfer1::TensorFormat::kLINEAR;
  nvinfer1::PluginTensorDesc output = inputs[0];
  output.dims.d[1] = 128;
  uint64_t sentinel = 0;
  std::array<const void*, 4> pointers;
  pointers.fill(&sentinel);
  void* output_pointer = &sentinel;
  auto* runtime = RuntimeOf(plugin.get());
  EXPECT_EQ(runtime->onShapeChange(inputs.data(), 4, &output, 1), 0);
  EXPECT_NE(runtime->onShapeChange(inputs.data(), 3, &output, 1), 0);
  EXPECT_NE(runtime->enqueue(inputs.data(), &output, pointers.data(),
                             &output_pointer, /*workspace=*/nullptr,
                             /*stream=*/nullptr),
            0);
  inputs[3].dims.d[0] = 128 * 3;
  pointers[3] = nullptr;
  EXPECT_NE(runtime->enqueue(inputs.data(), &output, pointers.data(),
                             &output_pointer, /*workspace=*/nullptr,
                             /*stream=*/nullptr),
            0);
}

TEST(SubbyteGemvPluginSerializationTest,
     GemmZeroPointsAndWideBlocksWorkspaceAndSerialization) {
  auto* creator = Creator();
  ASSERT_NE(creator, nullptr);
  for (const int32_t block : {32, 256}) {
    for (const bool has_zp : {true, false}) {
      if (block == 32 && !has_zp) continue;
      Form form;
      form.gemm = true;
      form.rows = 256;
      form.columns = 512;
      form.scale_block = block;
      form.gate = 3;
      form.norm_eps = 1e-6f;
      form.int8_blockwise = true;  // Must be cleared for wide/ZP forms.
      form.has_zero_points = has_zp;
      form.holder_granule = 2 << 20;
      form.weight_offset = 4096;
      form.scale_offset = 4096 + 256 * 512 / 2;
      if (has_zp) {
        form.zero_point_offset =
            form.scale_offset + 256 * (512 / block) * 2;
      }
      const PluginPtr plugin = Create(form);
      ASSERT_NE(plugin, nullptr) << "block=" << block << " has_zp=" << has_zp;

      const auto* fields = RuntimeOf(plugin.get())->getFieldsToSerialize();
      ASSERT_NE(fields, nullptr);
      EXPECT_EQ(FieldValue(fields, "gemm"), 1);
      EXPECT_EQ(FieldValue(fields, "scale_block"), block);
      EXPECT_EQ(FieldValue(fields, "int8_blockwise"), 0);
      if (has_zp) {
        EXPECT_EQ(FieldValue(fields, "has_zero_points"), 1);
        EXPECT_EQ(FieldValue(fields, "zero_point_offset"),
                  form.zero_point_offset);
      } else {
        EXPECT_EQ(FindField(fields, "has_zero_points"), nullptr);
        EXPECT_EQ(FindField(fields, "zero_point_offset"), nullptr);
      }

      const PluginPtr restored(creator->createPlugin(
          "gemm_wide_zp", fields, nvinfer1::TensorRTPhase::kRUNTIME));
      ASSERT_NE(restored, nullptr);
      if (has_zp) {
        EXPECT_TRUE(
            TakesInputTypes(restored.get(), {kBf16, kInt64, kInt64, kInt64,
                                             kFloat}));
      } else {
        EXPECT_TRUE(
            TakesInputTypes(restored.get(), {kBf16, kInt64, kInt64, kFloat}));
      }

      auto* build = BuildOf(restored.get());
      ASSERT_NE(build, nullptr);
      const int32_t num_inputs = has_zp ? 5 : 4;
      for (const int32_t act_rows : {128, 1024}) {
        std::vector<nvinfer1::DynamicPluginTensorDesc> in(num_inputs);
        in[0].desc.type = kBf16;
        in[0].desc.dims = nvinfer1::Dims3{1, act_rows, form.columns};
        for (int32_t i = 1; i < num_inputs - 1; ++i) {
          in[i].desc.type = kInt64;
          in[i].desc.dims.nbDims = 1;
          in[i].desc.dims.d[0] = 1 << 20;
        }
        in[num_inputs - 1].desc.type = kFloat;
        in[num_inputs - 1].desc.dims.nbDims = 1;
        in[num_inputs - 1].desc.dims.d[0] = form.columns;
        for (auto& d : in) {
          d.desc.format = nvinfer1::TensorFormat::kLINEAR;
          d.min = d.opt = d.max = d.desc.dims;
        }
        nvinfer1::DynamicPluginTensorDesc out{};
        out.desc.type = kBf16;
        out.desc.format = nvinfer1::TensorFormat::kLINEAR;
        out.desc.dims = nvinfer1::Dims3{1, act_rows, form.rows / 2};
        out.min = out.opt = out.max = out.desc.dims;
        const LiteRtNvidiaGemmShape shape = {
            act_rows, form.columns, form.rows / 2, form.gate, block, 4};
        const size_t expected =
            has_zp ? LiteRtNvidiaSubbyteGemmZeroPointWorkspaceBytes(&shape)
                   : LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape);
        EXPECT_EQ(build->getWorkspaceSize(in.data(), num_inputs, &out, 1),
                  expected)
            << "block=" << block << " has_zp=" << has_zp
            << " act_rows=" << act_rows;
      }
    }
  }
}

TEST(SubbyteGemvPluginSerializationTest,
     Int8GemmStreamKWorkspaceSerializationAndDynamicProfile) {
  auto* creator = Creator();
  ASSERT_NE(creator, nullptr);

  // Newly created INT8 GEMM serializes int8_stream_k_workspace = 1.
  Form form;
  form.bit_width = 8;
  form.rows = 2048;
  form.columns = 512;
  form.gemm = true;
  form.scale_block = 0;
  const PluginPtr plugin = Create(form);
  ASSERT_NE(plugin, nullptr);
  const auto* fields = RuntimeOf(plugin.get())->getFieldsToSerialize();
  ASSERT_NE(fields, nullptr);
  std::vector<std::string> expected = LegacyFieldNames();
  expected.push_back("int8_stream_k_workspace");
  EXPECT_EQ(FieldNames(fields), expected);
  EXPECT_EQ(FieldValue(fields, "int8_stream_k_workspace"), 1);

  const PluginPtr cloned(plugin->clone());
  ASSERT_NE(cloned, nullptr);
  EXPECT_EQ(FieldValue(RuntimeOf(cloned.get())->getFieldsToSerialize(),
                       "int8_stream_k_workspace"),
            1);
  const PluginPtr restored(creator->createPlugin(
      "int8_gemm_new", fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(FieldValue(RuntimeOf(restored.get())->getFieldsToSerialize(),
                       "int8_stream_k_workspace"),
            1);

  // Legacy INT8 GEMM (serialized without int8_stream_k_workspace) deserializes
  // with splitting disabled and workspace excluding Stream-K parts.
  std::vector<nvinfer1::PluginField> legacy_fields;
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    if (std::strcmp(fields->fields[i].name, "int8_stream_k_workspace") != 0) {
      legacy_fields.push_back(fields->fields[i]);
    }
  }
  const nvinfer1::PluginFieldCollection legacy_collection = {
      static_cast<int32_t>(legacy_fields.size()), legacy_fields.data()};
  const PluginPtr legacy(creator->createPlugin(
      "int8_gemm_legacy", &legacy_collection,
      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(legacy, nullptr);
  EXPECT_EQ(FindField(RuntimeOf(legacy.get())->getFieldsToSerialize(),
                      "int8_stream_k_workspace"),
            nullptr);

  // Dynamic profile [128, 512, 1024] for K=512, N=2048: 512 and 896 rows need
  // Stream-K parts while 1024 rows does not.
  auto make_io = [&](int32_t min_rows, int32_t opt_rows, int32_t max_rows) {
    std::array<nvinfer1::DynamicPluginTensorDesc, 4> io{};
    io[0].desc.type = kBf16;
    io[0].desc.dims = nvinfer1::Dims3{1, -1, form.columns};
    io[0].min = nvinfer1::Dims3{1, min_rows, form.columns};
    io[0].opt = nvinfer1::Dims3{1, opt_rows, form.columns};
    io[0].max = nvinfer1::Dims3{1, max_rows, form.columns};
    io[1].desc.type = kInt8;
    io[1].desc.dims = nvinfer1::Dims{1, {form.rows * form.columns}};
    io[1].min = io[1].opt = io[1].max = io[1].desc.dims;
    io[2].desc.type = kBf16;
    io[2].desc.dims = nvinfer1::Dims{1, {form.rows}};
    io[2].min = io[2].opt = io[2].max = io[2].desc.dims;
    io[3].desc.type = kBf16;
    io[3].desc.dims = nvinfer1::Dims3{1, -1, form.rows};
    io[3].min = nvinfer1::Dims3{1, min_rows, form.rows};
    io[3].opt = nvinfer1::Dims3{1, opt_rows, form.rows};
    io[3].max = nvinfer1::Dims3{1, max_rows, form.rows};
    for (auto& d : io) d.desc.format = nvinfer1::TensorFormat::kLINEAR;
    return io;
  };

  auto dyn_io = make_io(128, 512, 1024);
  const LiteRtNvidiaGemmShape shape512 = {512, 512, 2048, 0, 0, 8};
  const LiteRtNvidiaGemmShape shape896 = {896, 512, 2048, 0, 0, 8};
  const LiteRtNvidiaGemmShape shape1024 = {1024, 512, 2048, 0, 0, 8};
  const size_t dyn_ws =
      BuildOf(restored.get())->getWorkspaceSize(dyn_io.data(), 3, &dyn_io[3], 1);
  EXPECT_EQ(dyn_ws, LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape896));
  EXPECT_GE(dyn_ws, LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape512));
  EXPECT_GE(dyn_ws, LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape1024));

  auto static_io = make_io(1024, 1024, 1024);
  EXPECT_EQ(BuildOf(restored.get())
                ->getWorkspaceSize(static_io.data(), 3, &static_io[3], 1),
            LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape1024));

  auto split_io = make_io(512, 512, 512);
  EXPECT_EQ(BuildOf(legacy.get())
                ->getWorkspaceSize(split_io.data(), 3, &split_io[3], 1),
            LiteRtNvidiaSubbyteGemmWorkspaceBytes(&shape512) -
                LiteRtNvidiaInt8WeightGemmPartBytes(&shape512));

  // Invalid int8_stream_k_workspace field values or non-INT8-GEMM targets fail.
  int32_t two = 2;
  int32_t one = 1;
  int32_t zero = 0;
  int32_t bits4 = 4;
  std::vector<nvinfer1::PluginField> bad_val = legacy_fields;
  bad_val.push_back({"int8_stream_k_workspace", &two,
                     nvinfer1::PluginFieldType::kINT32, 1});
  nvinfer1::PluginFieldCollection bad_col = {
      static_cast<int32_t>(bad_val.size()), bad_val.data()};
  EXPECT_EQ(creator->createPlugin("bad_val", &bad_col,
                                  nvinfer1::TensorRTPhase::kRUNTIME),
            nullptr);

  std::vector<nvinfer1::PluginField> bad_gemv = legacy_fields;
  for (auto& f : bad_gemv) {
    if (std::strcmp(f.name, "gemm") == 0) f.data = &zero;
  }
  bad_gemv.push_back({"int8_stream_k_workspace", &one,
                      nvinfer1::PluginFieldType::kINT32, 1});
  bad_col = {static_cast<int32_t>(bad_gemv.size()), bad_gemv.data()};
  EXPECT_EQ(creator->createPlugin("bad_gemv", &bad_col,
                                  nvinfer1::TensorRTPhase::kRUNTIME),
            nullptr);

  std::vector<nvinfer1::PluginField> bad_bits = legacy_fields;
  for (auto& f : bad_bits) {
    if (std::strcmp(f.name, "bit_width") == 0) f.data = &bits4;
  }
  bad_bits.push_back({"int8_stream_k_workspace", &one,
                      nvinfer1::PluginFieldType::kINT32, 1});
  bad_col = {static_cast<int32_t>(bad_bits.size()), bad_bits.data()};
  EXPECT_EQ(creator->createPlugin("bad_bits", &bad_col,
                                  nvinfer1::TensorRTPhase::kRUNTIME),
            nullptr);
}

}  // namespace
}  // namespace litert::nvidia
