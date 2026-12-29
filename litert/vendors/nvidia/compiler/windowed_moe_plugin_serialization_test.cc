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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/windowed_moe_plugin.h"
#include "NvInferRuntime.h"
#include "weight_loader/streaming/expert_record_layout.h"

namespace {

// Minimal in-process TensorRT plugin registry so REGISTER_TENSORRT_PLUGIN in
// windowed_moe_plugin.cc registers creators without loading libtensorrt_rtx.so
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

using ::weight_loader::streaming::ExpertRecordLayout;

nvinfer1::IPluginV3OneRuntime* RuntimeOf(nvinfer1::IPluginV3* plugin) {
  return static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
}

WindowedRouterSelectPluginParams MakeRouterParams(int32_t experts = 65536,
                                                  int32_t window = 8) {
  WindowedRouterSelectPluginParams p;
  p.experts = experts;
  p.window = window;
  p.rows = 4;
  p.combine = 1;      // softmax
  p.logits_type = 2;  // bf16
  p.initial_ids.resize(window);
  for (int32_t k = 0; k < window; ++k) p.initial_ids[k] = k * 7 + 3;
  p.bound = true;
  p.external_buffer_id = 19;
  p.lookahead_distance = 2;
  return p;
}

WindowedMoePluginParams MakeMoeParams(int32_t experts = 64, int32_t window = 8,
                                      uint32_t alignment = 16384) {
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      experts, /*ffw_dim=*/96, /*latent_dim=*/64, /*weight_bits=*/4,
      /*zero_point_offset=*/8.0f, alignment);
  WindowedMoePluginParams p;
  p.experts = experts;
  p.window = window;
  p.rows = 4;
  p.latent = static_cast<int32_t>(layout.latent_dim);
  p.ffw = static_cast<int32_t>(layout.ffw_dim);
  p.weight_bits = static_cast<int32_t>(layout.weight_bits);
  p.zero_point_offset = layout.weight_zero_point_offset;
  p.record_stride = static_cast<int32_t>(layout.record_stride);
  p.record_alignment = static_cast<int32_t>(layout.record_alignment);
  p.gate_offset = static_cast<int32_t>(layout.gate_packed_offset);
  p.down_offset = static_cast<int32_t>(layout.down_packed_offset);
  p.gate_scale_offset = static_cast<int32_t>(layout.gate_scale_offset);
  p.down_scale_offset = static_cast<int32_t>(layout.down_scale_offset);
  p.activation_type = 1;  // fp16
  p.external_buffer_id = 19;
  p.bank_length = layout.bank_bytes();
  p.router_bound = true;
  p.initial_ids.resize(window);
  for (int32_t k = 0; k < window; ++k) p.initial_ids[k] = k * 3 + 1;
  return p;
}

void ExpectFieldCollectionsEqual(const nvinfer1::PluginFieldCollection* a,
                                 const nvinfer1::PluginFieldCollection* b) {
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_EQ(a->nbFields, b->nbFields);
  for (int32_t i = 0; i < a->nbFields; ++i) {
    const auto& fa = a->fields[i];
    const auto& fb = b->fields[i];
    EXPECT_STREQ(fa.name, fb.name) << "field " << i;
    EXPECT_EQ(fa.type, fb.type) << "field " << fa.name;
    EXPECT_EQ(fa.length, fb.length) << "field " << fa.name;
    size_t elem_size = 4;
    if (fa.type == nvinfer1::PluginFieldType::kINT64) elem_size = 8;
    if (fa.type == nvinfer1::PluginFieldType::kCHAR) elem_size = 1;
    ASSERT_NE(fa.data, nullptr);
    ASSERT_NE(fb.data, nullptr);
    EXPECT_EQ(std::memcmp(fa.data, fb.data,
                          static_cast<size_t>(fa.length) * elem_size),
              0)
        << "field " << fa.name << " payload differs";
  }
}

TEST(WindowedMoePluginSerializationTest, SchemaIsTheFirstField) {
  EnsureWindowedMoePluginsRegistered();

  std::unique_ptr<nvinfer1::IPluginV3> router(
      CreateWindowedRouterSelectPlugin(MakeRouterParams()));
  ASSERT_NE(router, nullptr);
  const auto* rf = RuntimeOf(router.get())->getFieldsToSerialize();
  ASSERT_NE(rf, nullptr);
  ASSERT_GE(rf->nbFields, 1);
  EXPECT_STREQ(rf->fields[0].name, "schema");
  EXPECT_EQ(rf->fields[0].type, nvinfer1::PluginFieldType::kINT32);
  EXPECT_EQ(rf->fields[0].length, 1);
  ASSERT_NE(rf->fields[0].data, nullptr);
  EXPECT_EQ(*static_cast<const int32_t*>(rf->fields[0].data),
            kWindowedMoePluginSchemaVersion);

  std::unique_ptr<nvinfer1::IPluginV3> moe(
      CreateWindowedMoePlugin(MakeMoeParams()));
  ASSERT_NE(moe, nullptr);
  const auto* mf = RuntimeOf(moe.get())->getFieldsToSerialize();
  ASSERT_NE(mf, nullptr);
  ASSERT_GE(mf->nbFields, 1);
  EXPECT_STREQ(mf->fields[0].name, "schema");
  EXPECT_EQ(mf->fields[0].type, nvinfer1::PluginFieldType::kINT32);
  EXPECT_EQ(mf->fields[0].length, 1);
  ASSERT_NE(mf->fields[0].data, nullptr);
  EXPECT_EQ(*static_cast<const int32_t*>(mf->fields[0].data),
            kWindowedMoePluginSchemaVersion);
}

TEST(WindowedMoePluginSerializationTest, RoundTripsEveryField) {
  EnsureWindowedMoePluginsRegistered();
  auto* router_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator(kWindowedRouterSelectPluginName, "1",
                                      ""));
  auto* moe_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator(kWindowedMoePluginName, "1", ""));
  ASSERT_NE(router_creator, nullptr);
  ASSERT_NE(moe_creator, nullptr);

  // RouterSelect round-trip (including K = 256).
  {
    auto params = MakeRouterParams(/*experts=*/100000, /*window=*/256);
    std::iota(params.initial_ids.begin(), params.initial_ids.end(), 10);
    std::unique_ptr<nvinfer1::IPluginV3> orig(
        CreateWindowedRouterSelectPlugin(params));
    ASSERT_NE(orig, nullptr);
    const auto* orig_fields = RuntimeOf(orig.get())->getFieldsToSerialize();
    ASSERT_EQ(orig_fields->nbFields, 10);

    // Verify exact §6.7 field order.
    const std::vector<const char*> expected_order = {
        "schema",     "experts",     "window",     "rows",
        "combine",    "logits_type", "initial_ids", "bound",
        "external_buffer_id", "lookahead_distance",
    };
    for (size_t i = 0; i < expected_order.size(); ++i) {
      EXPECT_STREQ(orig_fields->fields[i].name, expected_order[i]);
    }

    std::unique_ptr<nvinfer1::IPluginV3> cloned(orig->clone());
    ASSERT_NE(cloned, nullptr);
    ExpectFieldCollectionsEqual(orig_fields,
                                RuntimeOf(cloned.get())->getFieldsToSerialize());

    std::unique_ptr<nvinfer1::IPluginV3> restored(router_creator->createPlugin(
        "router", orig_fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    ExpectFieldCollectionsEqual(
        orig_fields, RuntimeOf(restored.get())->getFieldsToSerialize());
  }

  // WindowedMoe round-trip (including K = 256 and 16 KiB alignment).
  {
    auto params = MakeMoeParams(/*experts=*/320, /*window=*/256,
                                /*alignment=*/16384);
    std::iota(params.initial_ids.begin(), params.initial_ids.end(), 5);
    std::unique_ptr<nvinfer1::IPluginV3> orig(CreateWindowedMoePlugin(params));
    ASSERT_NE(orig, nullptr);
    const auto* orig_fields = RuntimeOf(orig.get())->getFieldsToSerialize();
    ASSERT_EQ(orig_fields->nbFields, 19);

    const std::vector<const char*> expected_order = {
        "schema",           "experts",            "window",
        "rows",             "latent",             "ffw",
        "weight_bits",      "zero_point_offset",  "record_stride",
        "record_alignment", "gate_offset",        "down_offset",
        "gate_scale_offset","down_scale_offset",  "activation_type",
        "external_buffer_id","bank_length",       "router_bound",
        "initial_ids",
    };
    for (size_t i = 0; i < expected_order.size(); ++i) {
      EXPECT_STREQ(orig_fields->fields[i].name, expected_order[i]);
    }

    std::unique_ptr<nvinfer1::IPluginV3> cloned(orig->clone());
    ASSERT_NE(cloned, nullptr);
    ExpectFieldCollectionsEqual(orig_fields,
                                RuntimeOf(cloned.get())->getFieldsToSerialize());

    std::unique_ptr<nvinfer1::IPluginV3> restored(moe_creator->createPlugin(
        "moe", orig_fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    ExpectFieldCollectionsEqual(
        orig_fields, RuntimeOf(restored.get())->getFieldsToSerialize());
  }
}

TEST(WindowedMoePluginSerializationTest, RejectsUnknownSchema) {
  auto router_creator = NewWindowedRouterSelectCreator(nullptr);
  auto moe_creator = NewWindowedMoeCreator(nullptr);

  // RouterSelect with schema = 0, schema = 2, or schema not first.
  {
    std::unique_ptr<nvinfer1::IPluginV3> orig(
        CreateWindowedRouterSelectPlugin(MakeRouterParams()));
    ASSERT_NE(orig, nullptr);
    const auto* orig_fields = RuntimeOf(orig.get())->getFieldsToSerialize();
    for (int32_t bad_schema : {0, 2, -1, 99}) {
      std::vector<nvinfer1::PluginField> copy(
          orig_fields->fields, orig_fields->fields + orig_fields->nbFields);
      copy[0].data = &bad_schema;
      nvinfer1::PluginFieldCollection fc{static_cast<int32_t>(copy.size()),
                                         copy.data()};
      EXPECT_EQ(router_creator->createPlugin("router", &fc,
                                             nvinfer1::TensorRTPhase::kRUNTIME),
                nullptr)
          << "bad_schema=" << bad_schema;
    }
    // Missing schema at field 0 (swapped with field 1).
    std::vector<nvinfer1::PluginField> swapped(
        orig_fields->fields, orig_fields->fields + orig_fields->nbFields);
    std::swap(swapped[0], swapped[1]);
    nvinfer1::PluginFieldCollection fc{static_cast<int32_t>(swapped.size()),
                                       swapped.data()};
    EXPECT_EQ(router_creator->createPlugin("router", &fc,
                                           nvinfer1::TensorRTPhase::kRUNTIME),
              nullptr);
  }

  // WindowedMoe with schema = 0, schema = 2, or schema not first.
  {
    std::unique_ptr<nvinfer1::IPluginV3> orig(
        CreateWindowedMoePlugin(MakeMoeParams()));
    ASSERT_NE(orig, nullptr);
    const auto* orig_fields = RuntimeOf(orig.get())->getFieldsToSerialize();
    for (int32_t bad_schema : {0, 2, -1, 42}) {
      std::vector<nvinfer1::PluginField> copy(
          orig_fields->fields, orig_fields->fields + orig_fields->nbFields);
      copy[0].data = &bad_schema;
      nvinfer1::PluginFieldCollection fc{static_cast<int32_t>(copy.size()),
                                         copy.data()};
      EXPECT_EQ(moe_creator->createPlugin("moe", &fc,
                                          nvinfer1::TensorRTPhase::kRUNTIME),
                nullptr)
          << "bad_schema=" << bad_schema;
    }
    std::vector<nvinfer1::PluginField> swapped(
        orig_fields->fields, orig_fields->fields + orig_fields->nbFields);
    std::swap(swapped[0], swapped[1]);
    nvinfer1::PluginFieldCollection fc{static_cast<int32_t>(swapped.size()),
                                       swapped.data()};
    EXPECT_EQ(moe_creator->createPlugin("moe", &fc,
                                        nvinfer1::TensorRTPhase::kRUNTIME),
              nullptr);
  }
}

TEST(WindowedMoePluginSerializationTest, NoPathOrOffsetIsSerialized) {
  auto verify_no_path_or_file_offset =
      [](const nvinfer1::PluginFieldCollection* fc) {
        ASSERT_NE(fc, nullptr);
        for (int32_t i = 0; i < fc->nbFields; ++i) {
          const std::string name(fc->fields[i].name);
          // No string / char fields (paths, filenames, group names) and no
          // file/group offsets or raw bank bytes.
          EXPECT_NE(fc->fields[i].type, nvinfer1::PluginFieldType::kCHAR)
              << "unexpected kCHAR field: " << name;
          EXPECT_EQ(name.find("path"), std::string::npos) << name;
          EXPECT_EQ(name.find("file"), std::string::npos) << name;
          EXPECT_EQ(name.find("group_offset"), std::string::npos) << name;
          EXPECT_EQ(name.find("bank_bytes"), std::string::npos) << name;
          EXPECT_EQ(name.find("offsets"), std::string::npos) << name;
        }
      };

  std::unique_ptr<nvinfer1::IPluginV3> router(
      CreateWindowedRouterSelectPlugin(MakeRouterParams()));
  ASSERT_NE(router, nullptr);
  verify_no_path_or_file_offset(RuntimeOf(router.get())->getFieldsToSerialize());

  std::unique_ptr<nvinfer1::IPluginV3> moe(
      CreateWindowedMoePlugin(MakeMoeParams()));
  ASSERT_NE(moe, nullptr);
  verify_no_path_or_file_offset(RuntimeOf(moe.get())->getFieldsToSerialize());
}

TEST(WindowedMoePluginSerializationTest,
     LazyAttachDefersBindToAttachToContextAndReturnsNullOnFail) {
  class RecordingBinder final : public MoeStreamBinder {
   public:
    void RegisterGroupSpec(const GroupSpec& spec) noexcept override {
      ++register_calls;
      last_registered_id = spec.external_buffer_id;
    }
    std::shared_ptr<void> Bind(const GroupSpec& spec,
                               LiteRtNvidiaMoeStreamGroup* group,
                               std::string* error) noexcept override {
      ++bind_calls;
      last_bound_id = spec.external_buffer_id;
      if (fail_bind) {
        if (error != nullptr) *error = "injected bind failure";
        return nullptr;
      }
      group->mailbox = reinterpret_cast<LiteRtNvidiaMoeStreamMailbox*>(0x1000);
      group->shadow = reinterpret_cast<LiteRtNvidiaMoeStreamShadow*>(0x2000);
      group->host_ring = reinterpret_cast<const uint8_t*>(0x3000);
      return std::make_shared<int>(1);
    }

    int register_calls = 0;
    int bind_calls = 0;
    uint32_t last_registered_id = 0;
    uint32_t last_bound_id = 0;
    bool fail_bind = false;
  };

  RecordingBinder binder;
  auto router_creator = NewWindowedRouterSelectCreator(&binder);
  auto moe_creator = NewWindowedMoeCreator(&binder);

  const auto moe_params = MakeMoeParams();
  std::unique_ptr<nvinfer1::IPluginV3> orig_router(
      CreateWindowedRouterSelectPlugin(MakeRouterParams()));
  std::unique_ptr<nvinfer1::IPluginV3> orig_moe(
      CreateWindowedMoePlugin(moe_params));
  ASSERT_NE(orig_router, nullptr);
  ASSERT_NE(orig_moe, nullptr);

  // Runtime createPlugin must NOT invoke Bind(); only pure metadata
  // RegisterGroupSpec is allowed (§6.1 lazy attach).
  std::unique_ptr<nvinfer1::IPluginV3> rt_router(router_creator->createPlugin(
      "router", RuntimeOf(orig_router.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> rt_moe(moe_creator->createPlugin(
      "moe", RuntimeOf(orig_moe.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(rt_router, nullptr);
  ASSERT_NE(rt_moe, nullptr);
  EXPECT_EQ(binder.register_calls, 1);
  EXPECT_EQ(binder.last_registered_id, moe_params.external_buffer_id);
  EXPECT_EQ(binder.bind_calls, 0);

  // Failed Bind in attachToContext MUST return nullptr for both plugins.
  binder.fail_bind = true;
  EXPECT_EQ(RuntimeOf(rt_router.get())->attachToContext(nullptr), nullptr);
  EXPECT_EQ(RuntimeOf(rt_moe.get())->attachToContext(nullptr), nullptr);
  EXPECT_EQ(binder.bind_calls, 2);

  // Successful Bind in attachToContext returns attached copies (router first).
  binder.fail_bind = false;
  std::unique_ptr<nvinfer1::IPluginV3> attached_router(
      RuntimeOf(rt_router.get())->attachToContext(nullptr));
  std::unique_ptr<nvinfer1::IPluginV3> attached_moe(
      RuntimeOf(rt_moe.get())->attachToContext(nullptr));
  EXPECT_NE(attached_router, nullptr);
  EXPECT_NE(attached_moe, nullptr);
  EXPECT_EQ(binder.bind_calls, 4);
}

#if defined(_WIN32)
int setenv(const char* name, const char* value, int) {
  return _putenv_s(name, value);
}
int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif  // defined(_WIN32)

// Sets an environment variable, or removes it (null), until the end of the
// scope, and then puts back what was there.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      had_previous_ = true;
      previous_ = previous;
    }
    Set(value);
  }
  ~ScopedEnv() { Set(had_previous_ ? previous_.c_str() : nullptr); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void Set(const char* value) {
    if (value != nullptr) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  const std::string name_;
  bool had_previous_ = false;
  std::string previous_;
};

// The frozen-window control (LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW=1) is a
// property of a runtime plugin, read from the environment when the plugin is
// created and carried by its copies. It is not part of the engine.
TEST(WindowedMoePluginSerializationTest,
     FreezeWindowEnvIsRuntimeOnlyAndNeverSerialized) {
  constexpr char kFreezeWindow[] = "LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW";
  // A binder that binds anything, for the routers that are bound to a bank.
  class AnyBinder final : public MoeStreamBinder {
   public:
    std::shared_ptr<void> Bind(const GroupSpec& spec,
                               LiteRtNvidiaMoeStreamGroup* group,
                               std::string* error) noexcept override {
      static_cast<void>(spec);
      static_cast<void>(error);
      group->mailbox = reinterpret_cast<LiteRtNvidiaMoeStreamMailbox*>(0x1000);
      group->shadow = reinterpret_cast<LiteRtNvidiaMoeStreamShadow*>(0x2000);
      group->host_ring = reinterpret_cast<const uint8_t*>(0x3000);
      return std::make_shared<int>(1);
    }
  };
  AnyBinder binder;
  auto bound_creator = NewWindowedRouterSelectCreator(&binder);
  auto unbound_creator = NewWindowedRouterSelectCreator(nullptr);
  auto moe_creator = NewWindowedMoeCreator(&binder);

  // The fields of an engine: those of a plugin of the build phase, made
  // without the variable.
  std::unique_ptr<nvinfer1::IPluginV3> reference_router;
  std::unique_ptr<nvinfer1::IPluginV3> reference_moe;
  {
    ScopedEnv unset(kFreezeWindow, nullptr);
    reference_router.reset(
        CreateWindowedRouterSelectPlugin(MakeRouterParams()));
    reference_moe.reset(CreateWindowedMoePlugin(MakeMoeParams()));
  }
  ASSERT_NE(reference_router, nullptr);
  ASSERT_NE(reference_moe, nullptr);
  const auto* router_fields =
      RuntimeOf(reference_router.get())->getFieldsToSerialize();
  const auto* moe_fields =
      RuntimeOf(reference_moe.get())->getFieldsToSerialize();
  ASSERT_EQ(router_fields->nbFields, 10);
  ASSERT_EQ(moe_fields->nbFields, 19);
  EXPECT_FALSE(
      WindowedRouterSelectFreezesWindowForTest(reference_router.get()));

  const auto runtime_router = [&](nvinfer1::IPluginCreatorV3One* creator) {
    return std::unique_ptr<nvinfer1::IPluginV3>(creator->createPlugin(
        "router", router_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  };

  // Without the variable no plugin is frozen.
  {
    ScopedEnv unset(kFreezeWindow, nullptr);
    for (nvinfer1::IPluginCreatorV3One* creator :
         {bound_creator.get(), unbound_creator.get()}) {
      auto router = runtime_router(creator);
      ASSERT_NE(router, nullptr);
      EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(router.get()));
      std::unique_ptr<nvinfer1::IPluginV3> attached(
          RuntimeOf(router.get())->attachToContext(nullptr));
      ASSERT_NE(attached, nullptr);
      EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(attached.get()));
    }
  }

  // Only "1" turns it on.
  for (const char* off : {"", "0", "1 ", "01", "true"}) {
    ScopedEnv set(kFreezeWindow, off);
    auto router = runtime_router(unbound_creator.get());
    ASSERT_NE(router, nullptr);
    EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(router.get()))
        << "'" << off << "'";
  }

  std::unique_ptr<nvinfer1::IPluginV3> frozen_router;
  std::unique_ptr<nvinfer1::IPluginV3> frozen_attached;
  {
    ScopedEnv on(kFreezeWindow, "1");
    for (nvinfer1::IPluginCreatorV3One* creator :
         {bound_creator.get(), unbound_creator.get()}) {
      // A runtime plugin is frozen, and so is every copy of it: the plugin
      // that enqueues is the copy that attachToContext() returns.
      auto router = runtime_router(creator);
      ASSERT_NE(router, nullptr);
      EXPECT_TRUE(WindowedRouterSelectFreezesWindowForTest(router.get()));
      std::unique_ptr<nvinfer1::IPluginV3> clone(router->clone());
      ASSERT_NE(clone, nullptr);
      EXPECT_TRUE(WindowedRouterSelectFreezesWindowForTest(clone.get()));
      std::unique_ptr<nvinfer1::IPluginV3> clone_of_clone(clone->clone());
      ASSERT_NE(clone_of_clone, nullptr);
      EXPECT_TRUE(
          WindowedRouterSelectFreezesWindowForTest(clone_of_clone.get()));
      std::unique_ptr<nvinfer1::IPluginV3> attached(
          RuntimeOf(router.get())->attachToContext(nullptr));
      ASSERT_NE(attached, nullptr);
      EXPECT_TRUE(WindowedRouterSelectFreezesWindowForTest(attached.get()));
      std::unique_ptr<nvinfer1::IPluginV3> attached_again(
          RuntimeOf(attached.get())->attachToContext(nullptr));
      ASSERT_NE(attached_again, nullptr);
      EXPECT_TRUE(
          WindowedRouterSelectFreezesWindowForTest(attached_again.get()));

      // What it serializes is what the engine has: the control adds no field
      // and changes none.
      ExpectFieldCollectionsEqual(
          router_fields, RuntimeOf(router.get())->getFieldsToSerialize());
      ExpectFieldCollectionsEqual(
          router_fields, RuntimeOf(attached.get())->getFieldsToSerialize());
      frozen_router = std::move(router);
      frozen_attached = std::move(attached);
    }

    // A plugin of the build phase is never frozen, by either way of making
    // one, and its fields are those of a build without the variable: the
    // engine and its cache do not depend on the control.
    std::unique_ptr<nvinfer1::IPluginV3> built(
        CreateWindowedRouterSelectPlugin(MakeRouterParams()));
    ASSERT_NE(built, nullptr);
    EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(built.get()));
    ExpectFieldCollectionsEqual(router_fields,
                                RuntimeOf(built.get())->getFieldsToSerialize());
    std::unique_ptr<nvinfer1::IPluginV3> built_by_creator(
        unbound_creator->createPlugin("router", router_fields,
                                      nvinfer1::TensorRTPhase::kBUILD));
    ASSERT_NE(built_by_creator, nullptr);
    EXPECT_FALSE(
        WindowedRouterSelectFreezesWindowForTest(built_by_creator.get()));
    std::unique_ptr<nvinfer1::IPluginV3> built_clone(built->clone());
    ASSERT_NE(built_clone, nullptr);
    EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(built_clone.get()));
    ExpectFieldCollectionsEqual(
        router_fields,
        RuntimeOf(built_by_creator.get())->getFieldsToSerialize());

    // The control is the router's: a windowed MoE plugin has none, and its
    // fields are as without the variable.
    std::unique_ptr<nvinfer1::IPluginV3> moe(moe_creator->createPlugin(
        "moe", moe_fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(moe, nullptr);
    EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(moe.get()));
    ExpectFieldCollectionsEqual(moe_fields,
                                RuntimeOf(moe.get())->getFieldsToSerialize());
    EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(nullptr));
  }

  // The variable is read when a plugin is created: a plugin that was created
  // with it stays frozen, and so do the copies that are made of it now; one
  // that is created now is not.
  ScopedEnv unset(kFreezeWindow, nullptr);
  EXPECT_TRUE(WindowedRouterSelectFreezesWindowForTest(frozen_router.get()));
  EXPECT_TRUE(WindowedRouterSelectFreezesWindowForTest(frozen_attached.get()));
  std::unique_ptr<nvinfer1::IPluginV3> late_clone(frozen_router->clone());
  ASSERT_NE(late_clone, nullptr);
  EXPECT_TRUE(WindowedRouterSelectFreezesWindowForTest(late_clone.get()));
  auto fresh = runtime_router(unbound_creator.get());
  ASSERT_NE(fresh, nullptr);
  EXPECT_FALSE(WindowedRouterSelectFreezesWindowForTest(fresh.get()));
}

TEST(WindowedMoePluginSerializationTest, V2ParamsRoundTripAndInferFormat) {
  EnsureWindowedMoePluginsRegistered();
  auto* moe_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator(kWindowedMoePluginName, "1", ""));
  ASSERT_NE(moe_creator, nullptr);

  // Format-2 params with 16 KiB alignment: serialized fields stay the exact
  // same 19 fields in the same order, and format 2 is re-derived from
  // bank_length on createPlugin().
  const ExpertRecordLayout v2 = ExpertRecordLayout::CanonicalV2(
      /*num_experts=*/64, /*ffw_dim=*/96, /*latent_dim=*/64, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f, /*record_alignment=*/16384);
  WindowedMoePluginParams p;
  p.experts = static_cast<int32_t>(v2.num_experts);
  p.window = 8;
  p.rows = 2;
  p.latent = static_cast<int32_t>(v2.latent_dim);
  p.ffw = static_cast<int32_t>(v2.ffw_dim);
  p.weight_bits = static_cast<int32_t>(v2.weight_bits);
  p.zero_point_offset = v2.weight_zero_point_offset;
  p.record_stride = static_cast<int32_t>(v2.record_stride);
  p.record_alignment = static_cast<int32_t>(v2.record_alignment);
  p.gate_offset = static_cast<int32_t>(v2.gate_packed_offset);
  p.down_offset = static_cast<int32_t>(v2.down_packed_offset);
  p.gate_scale_offset = static_cast<int32_t>(v2.gate_scale_offset);
  p.down_scale_offset = static_cast<int32_t>(v2.down_scale_offset);
  p.activation_type = 1;
  p.external_buffer_id = 31;
  p.bank_length = v2.bank_bytes();
  p.router_bound = true;
  p.initial_ids = {0, 1, 2, 3, 4, 5, 6, 7};

  std::unique_ptr<nvinfer1::IPluginV3> orig(CreateWindowedMoePlugin(p));
  ASSERT_NE(orig, nullptr);
  const auto* orig_fields = RuntimeOf(orig.get())->getFieldsToSerialize();
  ASSERT_EQ(orig_fields->nbFields, 19);

  std::unique_ptr<nvinfer1::IPluginV3> cloned(orig->clone());
  ASSERT_NE(cloned, nullptr);
  ExpectFieldCollectionsEqual(orig_fields,
                              RuntimeOf(cloned.get())->getFieldsToSerialize());

  class FormatRecordingBinder final : public MoeStreamBinder {
   public:
    void RegisterGroupSpec(const GroupSpec& spec) noexcept override {
      registered_format = spec.layout.record_format;
      registered_bank_length = spec.bank_length;
    }
    std::shared_ptr<void> Bind(const GroupSpec& spec,
                               LiteRtNvidiaMoeStreamGroup* group,
                               std::string* /*error*/) noexcept override {
      bound_format = spec.layout.record_format;
      bound_bank_length = spec.bank_length;
      group->mailbox = reinterpret_cast<LiteRtNvidiaMoeStreamMailbox*>(0x1000);
      group->shadow = reinterpret_cast<LiteRtNvidiaMoeStreamShadow*>(0x2000);
      group->host_ring = reinterpret_cast<const uint8_t*>(0x3000);
      group->resident_scales = reinterpret_cast<const uint8_t*>(0x4000);
      group->scale_entry_bytes = spec.layout.scale_entry_bytes();
      return std::make_shared<int>(1);
    }
    uint32_t registered_format = 0;
    uint64_t registered_bank_length = 0;
    uint32_t bound_format = 0;
    uint64_t bound_bank_length = 0;
  };

  FormatRecordingBinder binder;
  auto rt_creator = NewWindowedMoeCreator(&binder);
  std::unique_ptr<nvinfer1::IPluginV3> restored(rt_creator->createPlugin(
      "moe_v2", orig_fields, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  ExpectFieldCollectionsEqual(
      orig_fields, RuntimeOf(restored.get())->getFieldsToSerialize());
  EXPECT_EQ(binder.registered_format,
            weight_loader::streaming::kExpertRecordFormatV2);
  EXPECT_EQ(binder.registered_bank_length, v2.bank_bytes());

  std::unique_ptr<nvinfer1::IPluginV3> attached(
      RuntimeOf(restored.get())->attachToContext(nullptr));
  ASSERT_NE(attached, nullptr);
  EXPECT_EQ(binder.bound_format,
            weight_loader::streaming::kExpertRecordFormatV2);
  EXPECT_EQ(binder.bound_bank_length, v2.bank_bytes());

  // Wrong bank_length (neither v1 nor v2) is rejected.
  {
    WindowedMoePluginParams bad_len = p;
    bad_len.bank_length = v2.bank_bytes() - 4096;
    EXPECT_EQ(CreateWindowedMoePlugin(bad_len), nullptr);
    bad_len.bank_length = v2.bank_bytes() + 4096;
    EXPECT_EQ(CreateWindowedMoePlugin(bad_len), nullptr);
  }
  // v2 bank_length with v1-style scale offsets outside scale_entry_bytes is
  // rejected.
  {
    WindowedMoePluginParams bad_scale = p;
    bad_scale.gate_scale_offset =
        static_cast<int32_t>(v2.scale_entry_bytes());
    EXPECT_EQ(CreateWindowedMoePlugin(bad_scale), nullptr);
  }
  // v1 bank_length with v2-style gate_scale_offset=0 overlapping gate_offset=0
  // is rejected.
  {
    WindowedMoePluginParams bad_v1 = p;
    bad_v1.bank_length = uint64_t{v2.num_experts} * v2.record_stride;
    EXPECT_EQ(CreateWindowedMoePlugin(bad_v1), nullptr);
  }
  // v1 golden stays unchanged and binds with record_format = 1.
  {
    FormatRecordingBinder v1_binder;
    auto v1_creator = NewWindowedMoeCreator(&v1_binder);
    const WindowedMoePluginParams v1_p = MakeMoeParams();
    std::unique_ptr<nvinfer1::IPluginV3> v1_orig(CreateWindowedMoePlugin(v1_p));
    ASSERT_NE(v1_orig, nullptr);
    const auto* v1_fields = RuntimeOf(v1_orig.get())->getFieldsToSerialize();
    ASSERT_EQ(v1_fields->nbFields, 19);
    std::unique_ptr<nvinfer1::IPluginV3> v1_rt(v1_creator->createPlugin(
        "moe_v1", v1_fields, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(v1_rt, nullptr);
    EXPECT_EQ(v1_binder.registered_format,
              weight_loader::streaming::kExpertRecordFormatV1);
    ExpectFieldCollectionsEqual(v1_fields,
                                RuntimeOf(v1_rt.get())->getFieldsToSerialize());
  }
}

}  // namespace
}  // namespace litert::nvidia
