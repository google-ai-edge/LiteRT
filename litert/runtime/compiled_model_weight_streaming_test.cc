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

// What a compiled model does with streamed external buffers (expert banks):
// it never maps them for a compiled model, it tells the compiler plugin and
// the dispatch library where they are in files, and it keeps all of that out
// of the compilation cache key.
//
// The compiler plugin and the dispatch library are the test libraries of
// runtime/testing, which report what they are given to the observer below.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/plugin/compiler_plugin.h"
#include "litert/core/cache/compilation_cache.h"
#include "litert/core/environment.h"
#include "litert/core/filesystem.h"
#include "litert/core/model/model.h"
#include "litert/core/options.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/runtime/compiled_model.h"
#include "litert/runtime/testing/weight_streaming_test_observer.h"
#include "litert/runtime/weight_stream_sources.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "weight_loader/external_weight_loader_litert.h"
#include "weight_loader/weight_file_range.h"
#include "tflite/schema/schema_generated.h"

namespace litert {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

constexpr char kStreamedPacking[] = "odml.expert_records.v1";
// The packing of a bank of lookup-table experts (stream_packing.h).
constexpr char kLutMoePacking[] = "odml.lut_moe_records.v1";

// The external buffers of the test model.
constexpr uint32_t kBankBufferId = 1;   // streamed; read by a compiled op
constexpr uint32_t kScaleBufferId = 2;  // plain; read by a compiled op
constexpr uint32_t kBiasBufferId = 3;   // plain; read by an op left on the CPU
constexpr uint64_t kBufferBytes = 16;   // four floats each

// Where they are in the group's file. Multiples of 4096, so that a buffer
// that is mapped is aligned.
constexpr uint64_t kBankOffset = 4096;
constexpr uint64_t kScaleOffset = 8192;
constexpr uint64_t kBiasOffset = 12288;
constexpr uint64_t kGroupFileBytes = 16384;

const float kBank[4] = {1.0f, 2.0f, 3.0f, 4.0f};
const float kScale[4] = {0.5f, 0.5f, 2.0f, 2.0f};
const float kBias[4] = {10.0f, 20.0f, 30.0f, 40.0f};

// ---------------------------------------------------------------------------
// Files.

std::string TempPath(const std::string& name) {
  return ::testing::TempDir() + "/" + name;
}

void WriteBytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  ASSERT_NE(file, nullptr) << path;
  ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), file), bytes.size());
  ASSERT_EQ(std::fclose(file), 0);
}

// The bytes of a group file: `shift` bytes of filler, then the group, with
// the three buffers at their offsets. The first `truncate_to` bytes only, if
// that is not zero.
std::vector<uint8_t> GroupFileBytes(uint64_t shift = 0,
                                    uint64_t truncate_to = 0) {
  std::vector<uint8_t> bytes(shift + kGroupFileBytes, 0xEE);
  std::memcpy(bytes.data() + shift + kBankOffset, kBank, sizeof(kBank));
  std::memcpy(bytes.data() + shift + kScaleOffset, kScale, sizeof(kScale));
  std::memcpy(bytes.data() + shift + kBiasOffset, kBias, sizeof(kBias));
  if (truncate_to != 0) {
    bytes.resize(truncate_to);
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// The model:
//
//   t = MUL(x, bank)      bank: external buffer 1 (`bank_packing`)
//   u = MUL(t, scale)     scale: external buffer 2, plain
//   y = ADD(u, bias)      bias: external buffer 3, plain
//
// The test compiler plugin takes the MUL ops and leaves the ADD on the CPU.
// With `bank_on_cpu` the bank is read by the ADD instead (and the bias by the
// first MUL), so that the op that reads the streamed buffer stays on the CPU.
std::vector<uint8_t> BuildModel(const std::string& group_name,
                                const char* bank_packing = kStreamedPacking,
                                bool bank_on_cpu = false) {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<int32_t> shape = {1, 4};
  const auto tensor = [&](const char* name, uint32_t external_buffer) {
    return tflite::CreateTensor(
        builder, builder.CreateVector(shape), tflite::TensorType_FLOAT32,
        /*buffer=*/0, builder.CreateString(name), /*quantization=*/0,
        /*is_variable=*/false, /*sparsity=*/0, /*shape_signature=*/0,
        /*has_rank=*/false, /*variant_tensors=*/0, external_buffer);
  };
  // Tensors: 0 x, 1 bank, 2 t, 3 scale, 4 u, 5 bias, 6 y.
  const std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
      tensor("x", 0), tensor("bank", kBankBufferId),
      tensor("t", 0), tensor("scale", kScaleBufferId),
      tensor("u", 0), tensor("bias", kBiasBufferId),
      tensor("y", 0),
  };
  const int first_mul_constant = bank_on_cpu ? 5 : 1;
  const int add_constant = bank_on_cpu ? 1 : 5;
  const auto op = [&](uint32_t opcode_index, std::vector<int32_t> inputs,
                      int32_t output, bool is_mul) {
    return tflite::CreateOperator(
        builder, opcode_index, builder.CreateVector(inputs),
        builder.CreateVector(std::vector<int32_t>{output}),
        is_mul ? tflite::BuiltinOptions_MulOptions
               : tflite::BuiltinOptions_AddOptions,
        is_mul ? tflite::CreateMulOptions(builder).Union()
               : tflite::CreateAddOptions(builder).Union());
  };
  const std::vector<flatbuffers::Offset<tflite::Operator>> operators = {
      op(0, {0, first_mul_constant}, 2, /*is_mul=*/true),
      op(0, {2, 3}, 4, /*is_mul=*/true),
      op(1, {4, add_constant}, 6, /*is_mul=*/false),
  };
  const auto subgraph = tflite::CreateSubGraph(
      builder, builder.CreateVector(tensors),
      builder.CreateVector(std::vector<int32_t>{0}),
      builder.CreateVector(std::vector<int32_t>{6}),
      builder.CreateVector(operators), builder.CreateString("main"));
  const std::vector<flatbuffers::Offset<tflite::OperatorCode>> operator_codes =
      {
          tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_MUL, 0, 1,
                                     tflite::BuiltinOperator_MUL),
          tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD, 0, 1,
                                     tflite::BuiltinOperator_ADD),
  };
  const std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>> groups = {
      tflite::CreateExternalBufferGroupDirect(builder, ""),
      tflite::CreateExternalBufferGroupDirect(builder, group_name.c_str()),
  };
  const std::vector<flatbuffers::Offset<tflite::ExternalBuffer>>
      external_buffers = {
          tflite::CreateExternalBuffer(builder, kBankBufferId, /*group=*/1,
                                       kBankOffset, kBufferBytes,
                                       builder.CreateString(bank_packing)),
          tflite::CreateExternalBuffer(builder, kScaleBufferId, /*group=*/1,
                                       kScaleOffset, kBufferBytes,
                                       builder.CreateString("")),
          tflite::CreateExternalBuffer(builder, kBiasBufferId, /*group=*/1,
                                       kBiasOffset, kBufferBytes,
                                       builder.CreateString("")),
  };
  const auto model = tflite::CreateModel(
      builder, /*version=*/3, builder.CreateVector(operator_codes),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<tflite::SubGraph>>{subgraph}),
      builder.CreateString("weight_streaming_test_model"),
      builder.CreateVector(std::vector<flatbuffers::Offset<tflite::Buffer>>{
          tflite::CreateBuffer(builder)}),
      /*metadata_buffer=*/0, /*metadata=*/0, /*signature_defs=*/0,
      builder.CreateVector(groups), builder.CreateVector(external_buffers));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// ---------------------------------------------------------------------------
// What the plugin and the dispatch library were given.

// A copy of a weight stream source, taken while the options had the table.
struct SourceCopy {
  uint16_t struct_size = 0;
  uint16_t major_version = 0;
  uint32_t external_buffer_id = 0;
  int32_t model_buffer_id = 0;
  std::string packing;
  std::string group_name;
  uint64_t group_offset = 0;
  uint64_t length = 0;
  int32_t fd = 0;
  uint32_t flags = 0;
  void* os_file_handle = nullptr;
  std::string path;
  uint64_t file_offset = 0;
};

// What an options list held when a callback ran.
struct OptionsSnapshot {
  bool taken = false;
  // Whether the list had the weight stream sources node, and what it hashes
  // to.
  bool has_table = false;
  uint64_t table_node_hash = 0;
  uint16_t table_major_version = 0;
  uint32_t source_struct_size = 0;
  std::vector<SourceCopy> sources;
};

OptionsSnapshot TakeSnapshot(LiteRtOptions options) {
  OptionsSnapshot snapshot;
  snapshot.taken = true;
  LiteRtOpaqueOptions node = nullptr;
  if (options == nullptr ||
      LiteRtGetOpaqueOptions(options, &node) != kLiteRtStatusOk) {
    return snapshot;
  }
  while (node != nullptr) {
    const char* identifier = nullptr;
    if (LiteRtGetOpaqueOptionsIdentifier(node, &identifier) ==
            kLiteRtStatusOk &&
        std::strcmp(identifier, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID) == 0) {
      void* payload = nullptr;
      EXPECT_EQ(LiteRtGetOpaqueOptionsData(node, &payload), kLiteRtStatusOk);
      EXPECT_EQ(LiteRtGetOpaqueOptionsHash(node, &snapshot.table_node_hash),
                kLiteRtStatusOk);
      const auto* table =
          static_cast<const LiteRtWeightStreamSources*>(payload);
      EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(
          table, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR, 0));
      snapshot.has_table = true;
      snapshot.table_major_version = table->abi_header.major_version;
      snapshot.source_struct_size = table->source_struct_size;
      for (uint32_t i = 0; i < table->num_sources; ++i) {
        const LiteRtWeightStreamSource* source =
            LiteRtGetWeightStreamSource(table, i);
        SourceCopy copy;
        copy.struct_size = source->abi_header.struct_size;
        copy.major_version = source->abi_header.major_version;
        copy.external_buffer_id = source->external_buffer_id;
        copy.model_buffer_id = source->model_buffer_id;
        copy.packing = source->packing;
        copy.group_name = source->group_name;
        copy.group_offset = source->group_offset;
        copy.length = source->length;
        copy.fd = source->fd;
        copy.flags = source->flags;
        copy.os_file_handle = source->os_file_handle;
        copy.path = source->path;
        copy.file_offset = source->file_offset;
        snapshot.sources.push_back(std::move(copy));
      }
    }
    if (LiteRtGetNextOpaqueOptions(&node) != kLiteRtStatusOk) {
      break;
    }
  }
  return snapshot;
}

// A constant that the plugin compiled: the buffer id of its weights and the
// bytes that the plugin could see.
struct CompiledConstant {
  int32_t buffer_id;
  size_t num_bytes;
};

// Receives the callbacks of the test plugin and the test dispatch library.
struct Observer {
  Observer() {
    callbacks.user_data = this;
    callbacks.on_plugin_create = [](void* self, LiteRtOptions options) {
      auto* observer = static_cast<Observer*>(self);
      ++observer->plugin_creates;
      observer->at_plugin_create = TakeSnapshot(options);
    };
    callbacks.on_compile_constant = [](void* self, int32_t buffer_id,
                                       size_t num_bytes) {
      static_cast<Observer*>(self)->constants.push_back({buffer_id, num_bytes});
    };
    callbacks.on_compile = [](void* self, int num_partitions) {
      ++static_cast<Observer*>(self)->compiles;
    };
    callbacks.on_device_context_create = [](void* self, LiteRtOptions options) {
      auto* observer = static_cast<Observer*>(self);
      ++observer->device_context_creates;
      observer->at_device_context_create = TakeSnapshot(options);
    };
  }

  // Attaches the observer to `options`. Its node hashes to a constant: the
  // payload is a pointer, which must not reach a cache key.
  void AttachTo(LiteRtOptions options) {
    LiteRtOpaqueOptions node = nullptr;
    ASSERT_EQ(LiteRtCreateOpaqueOptions(
                  LITERT_WEIGHT_STREAMING_TEST_OBSERVER_ID, &callbacks,
                  [](void*) {}, &node),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtSetOpaqueOptionsHash(
                  node, [](const void*) -> uint64_t { return 0x0B5E; }),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtAddOpaqueOptions(options, node), kLiteRtStatusOk);
  }

  LiteRtWeightStreamingTestObserver callbacks = {};
  int plugin_creates = 0;
  int compiles = 0;
  int device_context_creates = 0;
  OptionsSnapshot at_plugin_create;
  OptionsSnapshot at_device_context_create;
  std::vector<CompiledConstant> constants;
};

// ---------------------------------------------------------------------------
// A weight loader that records what is mapped through it.

class RecordingWeightLoader : public weight_loader::WeightLoader {
 public:
  explicit RecordingWeightLoader(std::unique_ptr<WeightLoader> loader)
      : loader_(std::move(loader)) {}

  absl::Span<const weight_loader::WeightInfo> GetWeightInfo() const override {
    return loader_->GetWeightInfo();
  }
  LiteRtStatus PrepareAccess(const weight_loader::WeightAccessRequest& request,
                             LiteRtEnvironmentT* env) override {
    ++prepare_all_calls;
    return loader_->PrepareAccess(request, env);
  }
  LiteRtStatus PrepareAccessForBuffer(
      uint32_t external_buffer_id,
      const weight_loader::WeightAccessRequest& request,
      LiteRtEnvironmentT* env) override {
    prepared_ids.push_back(external_buffer_id);
    return loader_->PrepareAccessForBuffer(external_buffer_id, request, env);
  }
  const weight_loader::WeightInfo* FindWeightInfoByBuffer(
      uint32_t external_buffer_id) const override {
    return loader_->FindWeightInfoByBuffer(external_buffer_id);
  }
  uint32_t GetCanonicalExternalBufferId(
      uint32_t external_buffer_id) const override {
    return loader_->GetCanonicalExternalBufferId(external_buffer_id);
  }
  LiteRtStatus SetExternalWeightByBuffer(
      uint32_t external_buffer_id,
      weight_loader::WeightAccess access) override {
    return loader_->SetExternalWeightByBuffer(external_buffer_id,
                                              std::move(access));
  }
  const weight_loader::WeightAccess* GetExternalWeightByBuffer(
      uint32_t external_buffer_id) const override {
    return loader_->GetExternalWeightByBuffer(external_buffer_id);
  }
  LiteRtStatus DiscardExternalWeightByBuffer(
      uint32_t external_buffer_id) override {
    return loader_->DiscardExternalWeightByBuffer(external_buffer_id);
  }
  LiteRtStatus ReleaseExternalWeightByBuffer(
      uint32_t external_buffer_id) override {
    return loader_->ReleaseExternalWeightByBuffer(external_buffer_id);
  }
  LiteRtStatus GetExternalWeightFileRange(
      uint32_t external_buffer_id,
      weight_loader::WeightFileRange* range) override {
    ++file_range_calls;
    return loader_->GetExternalWeightFileRange(external_buffer_id, range);
  }

  // The bytes of the mapping of an external buffer, empty if it is not
  // mapped.
  std::vector<uint8_t> MappedBytes(uint32_t external_buffer_id) const {
    const weight_loader::WeightAccess* access =
        loader_->GetExternalWeightByBuffer(external_buffer_id);
    void* address = nullptr;
    if (access == nullptr || access->GetHostBuffer() == nullptr ||
        LiteRtGetTensorBufferHostMemory(access->GetHostBuffer(), &address) !=
            kLiteRtStatusOk ||
        address == nullptr) {
      return {};
    }
    const auto* bytes = static_cast<const uint8_t*>(address);
    return std::vector<uint8_t>(bytes, bytes + kBufferBytes);
  }

  int prepare_all_calls = 0;
  int file_range_calls = 0;
  std::vector<uint32_t> prepared_ids;

 private:
  std::unique_ptr<WeightLoader> loader_;
};

std::vector<uint8_t> BytesOf(const float (&values)[4]) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(values);
  return std::vector<uint8_t>(bytes, bytes + sizeof(values));
}

// ---------------------------------------------------------------------------
// One creation of a compiled model, with everything that the tests look at.

struct Creation {
  // Inputs, set before Run().
  std::vector<uint8_t> model_bytes;
  LiteRtHwAcceleratorSet accelerators =
      kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorCpu;
  // Weight streaming options to attach, if any.
  LrtWeightStreamingOptions* streaming_options = nullptr;
  // The weights in host memory instead of in a file, if set.
  const weight_loader::WeightInMemoryMap* weight_in_memory_map = nullptr;
  // Whether the model gets a loader of the test's (to see what is mapped).
  bool use_recording_loader = true;
  // A compilation cache directory, if not empty.
  std::string cache_dir;
  // Called with the options before the model is created.
  std::function<void(LiteRtOptions)> configure;

  // Outputs.
  Observer observer;
  std::unique_ptr<RecordingWeightLoader> loader;
  LiteRtStatus status = kLiteRtStatusErrorUnknown;
  std::string error;
  LiteRtCompiledModelT::Ptr compiled_model;
  // The identifiers of the opaque nodes of the options, before and after.
  std::vector<std::string> nodes_before;
  std::vector<std::string> nodes_after;
  uint64_t streaming_options_node_hash = 0;

  LiteRtEnvironmentT::Ptr env;
  LiteRtModel model = nullptr;
  LiteRtOptions options = nullptr;

  ~Creation() {
    compiled_model.reset();
    if (options != nullptr) {
      LiteRtDestroyOptions(options);
    }
    if (model != nullptr) {
      LiteRtDestroyModel(model);
    }
    if (streaming_options != nullptr) {
      LrtDestroyWeightStreamingOptions(streaming_options);
    }
  }

  static std::vector<std::string> NodeIdentifiers(LiteRtOptions options) {
    std::vector<std::string> identifiers;
    LiteRtOpaqueOptions node = nullptr;
    if (LiteRtGetOpaqueOptions(options, &node) != kLiteRtStatusOk) {
      return identifiers;
    }
    while (node != nullptr) {
      const char* identifier = nullptr;
      if (LiteRtGetOpaqueOptionsIdentifier(node, &identifier) ==
          kLiteRtStatusOk) {
        identifiers.push_back(identifier);
      }
      if (LiteRtGetNextOpaqueOptions(&node) != kLiteRtStatusOk) {
        break;
      }
    }
    return identifiers;
  }

  void Run() {
    const std::string library_dir = testing::GetLiteRtPath("runtime/");
    std::vector<LiteRtEnvOption> env_options = {
        {kLiteRtEnvOptionTagCompilerPluginLibraryDir,
         LiteRtAny{.type = kLiteRtAnyTypeString,
                   .str_value = library_dir.c_str()}},
        {kLiteRtEnvOptionTagDispatchLibraryDir,
         LiteRtAny{.type = kLiteRtAnyTypeString,
                   .str_value = library_dir.c_str()}},
    };
    if (!cache_dir.empty()) {
      env_options.push_back({kLiteRtEnvOptionTagCompilerCacheDir,
                             LiteRtAny{.type = kLiteRtAnyTypeString,
                                       .str_value = cache_dir.c_str()}});
    }
    // Through the C API, which also registers the accelerators (the NPU
    // accelerator applies the dispatch delegate).
    LiteRtEnvironment created_env = nullptr;
    ASSERT_EQ(LiteRtCreateEnvironment(static_cast<int>(env_options.size()),
                                      env_options.data(), &created_env),
              kLiteRtStatusOk);
    env.reset(created_env);

    ASSERT_EQ(LiteRtCreateModelFromBuffer(env.get(), model_bytes.data(),
                                          model_bytes.size(), &model),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(options, accelerators),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(observer.AttachTo(options));
    if (streaming_options != nullptr) {
      const char* identifier = nullptr;
      void* payload = nullptr;
      void (*payload_deleter)(void*) = nullptr;
      ASSERT_EQ(LrtGetOpaqueWeightStreamingOptionsData(
                    streaming_options, &identifier, &payload, &payload_deleter),
                kLiteRtStatusOk);
      LiteRtOpaqueOptions node = nullptr;
      ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                          &node),
                kLiteRtStatusOk);
      ASSERT_EQ(LiteRtAddOpaqueOptions(options, node), kLiteRtStatusOk);
    }
    options->weight_in_memory_map = weight_in_memory_map;
    if (use_recording_loader) {
      const tflite::Model* packed_model =
          litert::internal::GetTflFlatbuffer(*model).PackedModel();
      ASSERT_NE(packed_model, nullptr);
      loader = std::make_unique<RecordingWeightLoader>(
          weight_loader::CreateLiteRtWeightLoader(
              LrtGetRuntimeContext(), packed_model,
              /*model_directory=*/std::nullopt,
              /*scoped_weight_source=*/nullptr, weight_in_memory_map));
      options->weight_loader = loader.get();
    }
    if (configure) {
      configure(options);
    }

    nodes_before = NodeIdentifiers(options);
    auto created = LiteRtCompiledModelT::Create(env.get(), model, options);
    nodes_after = NodeIdentifiers(options);
    if (created.HasValue()) {
      status = kLiteRtStatusOk;
      compiled_model = std::move(*created);
    } else {
      status = created.Error().Status();
      error = created.Error().Message();
    }
    // The hash of the weight streaming options node, as the model left it.
    LiteRtOpaqueOptions node = nullptr;
    if (LiteRtGetOpaqueOptions(options, &node) == kLiteRtStatusOk) {
      while (node != nullptr) {
        const char* identifier = nullptr;
        if (LiteRtGetOpaqueOptionsIdentifier(node, &identifier) ==
                kLiteRtStatusOk &&
            std::strcmp(identifier, LrtGetWeightStreamingOptionsIdentifier()) ==
                0) {
          LiteRtGetOpaqueOptionsHash(node, &streaming_options_node_hash);
        }
        if (LiteRtGetNextOpaqueOptions(&node) != kLiteRtStatusOk) {
          break;
        }
      }
    }
  }
};

// A group file with the buffers, and a model whose group is that file.
struct TestFiles {
  std::string group_path;
  std::vector<uint8_t> model_bytes;
};

TestFiles MakeFiles(const std::string& name,
                    const char* bank_packing = kStreamedPacking,
                    bool bank_on_cpu = false) {
  TestFiles files;
  files.group_path = TempPath(name);
  WriteBytes(files.group_path, GroupFileBytes());
  files.model_bytes = BuildModel(files.group_path, bank_packing, bank_on_cpu);
  return files;
}

// The buffer id that the plugin reported for the constant it saw `num_bytes`
// bytes of; -1 if there is not exactly one such constant.
int32_t BufferIdOfConstantWithBytes(const Observer& observer,
                                    size_t num_bytes) {
  int32_t buffer_id = -1;
  int count = 0;
  for (const CompiledConstant& constant : observer.constants) {
    if (constant.num_bytes == num_bytes) {
      buffer_id = constant.buffer_id;
      ++count;
    }
  }
  return count == 1 ? buffer_id : -1;
}

// ---------------------------------------------------------------------------

TEST(CompiledModelWeightStreamingTest, StreamedBufferIsNotMappedForNpu) {
  const TestFiles files = MakeFiles("not_mapped.bin");
  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The plugin compiled the two MUL ops, in one go.
  EXPECT_EQ(creation.observer.compiles, 1);
  ASSERT_THAT(creation.observer.constants, SizeIs(2));
  // It saw the plain external constant with its bytes, and the streamed one
  // with none: a compiler plugin cannot read an expert bank.
  EXPECT_NE(BufferIdOfConstantWithBytes(creation.observer, kBufferBytes), -1);
  EXPECT_NE(BufferIdOfConstantWithBytes(creation.observer, 0), -1);

  // No host mapping was prepared for the streamed buffer: not by a blanket
  // request, not for the buffer itself, and it has none now.
  EXPECT_EQ(creation.loader->prepare_all_calls, 0);
  EXPECT_THAT(creation.loader->prepared_ids, Not(Contains(kBankBufferId)));
  EXPECT_THAT(creation.loader->MappedBytes(kBankBufferId), IsEmpty());
  // The other external buffers are mapped as before: the one that the plugin
  // compiled was mapped for it, and the one of the op on the CPU still is.
  EXPECT_THAT(creation.loader->prepared_ids, Contains(kScaleBufferId));
  EXPECT_THAT(creation.loader->prepared_ids, Contains(kBiasBufferId));
  EXPECT_EQ(creation.loader->MappedBytes(kBiasBufferId), BytesOf(kBias));
  // The model asked the loader where the streamed buffer is instead.
  EXPECT_GE(creation.loader->file_range_calls, 1);
}

// A bank of lookup-table experts is streamed like the banks of the windowed
// MoE op: the model does not map it, and tells the plugin and the dispatch
// library where it is, with its packing.
TEST(CompiledModelWeightStreamingTest, LutMoeBankIsNotMappedAndIsPublished) {
  const TestFiles files = MakeFiles("lut_moe_bank.bin", kLutMoePacking);
  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The plugin saw the bank as a constant without bytes, and no host mapping
  // was prepared for it.
  EXPECT_EQ(creation.observer.compiles, 1);
  ASSERT_THAT(creation.observer.constants, SizeIs(2));
  const int32_t streamed_constant =
      BufferIdOfConstantWithBytes(creation.observer, 0);
  EXPECT_NE(streamed_constant, -1);
  EXPECT_EQ(creation.loader->prepare_all_calls, 0);
  EXPECT_THAT(creation.loader->prepared_ids, Not(Contains(kBankBufferId)));
  EXPECT_THAT(creation.loader->MappedBytes(kBankBufferId), IsEmpty());
  EXPECT_GE(creation.loader->file_range_calls, 1);

  // The source table that the plugin and the dispatch library received has
  // the bank, under the packing of the model.
  ASSERT_GE(creation.observer.plugin_creates, 1);
  ASSERT_EQ(creation.observer.device_context_creates, 1);
  for (const OptionsSnapshot* snapshot :
       {&creation.observer.at_plugin_create,
        &creation.observer.at_device_context_create}) {
    ASSERT_TRUE(snapshot->has_table);
    ASSERT_THAT(snapshot->sources, SizeIs(1));
    const SourceCopy& source = snapshot->sources[0];
    EXPECT_EQ(source.external_buffer_id, kBankBufferId);
    EXPECT_EQ(source.packing, kLutMoePacking);
    EXPECT_EQ(source.group_name, files.group_path);
    EXPECT_EQ(source.group_offset, kBankOffset);
    EXPECT_EQ(source.length, kBufferBytes);
    EXPECT_EQ(source.path, files.group_path);
    EXPECT_EQ(source.file_offset, kBankOffset);
  }
  // The plugin knows the bank operand by the id of the constant without
  // bytes.
  EXPECT_EQ(creation.observer.at_plugin_create.sources[0].model_buffer_id,
            streamed_constant);
}

TEST(CompiledModelWeightStreamingTest, PluginReceivesSourceTable) {
  const TestFiles files = MakeFiles("plugin_table.bin");
  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The table was in the options when the plugin was created (a plugin reads
  // its options then), with the one streamed buffer of the model.
  ASSERT_GE(creation.observer.plugin_creates, 1);
  const OptionsSnapshot& snapshot = creation.observer.at_plugin_create;
  ASSERT_TRUE(snapshot.has_table);
  EXPECT_EQ(snapshot.table_major_version, 1);
  EXPECT_EQ(snapshot.source_struct_size, sizeof(LiteRtWeightStreamSource));
  ASSERT_THAT(snapshot.sources, SizeIs(1));
  const SourceCopy& source = snapshot.sources[0];
  EXPECT_EQ(source.struct_size, sizeof(LiteRtWeightStreamSource));
  EXPECT_EQ(source.major_version, 1);
  EXPECT_EQ(source.external_buffer_id, kBankBufferId);
  EXPECT_EQ(source.packing, kStreamedPacking);
  EXPECT_EQ(source.group_name, files.group_path);
  EXPECT_EQ(source.group_offset, kBankOffset);
  EXPECT_EQ(source.length, kBufferBytes);
  // The loader knows the group as a file path.
  EXPECT_EQ(source.path, files.group_path);
  EXPECT_EQ(source.fd, -1);
  EXPECT_EQ(source.os_file_handle, nullptr);
  EXPECT_EQ(source.file_offset, kBankOffset);
  EXPECT_EQ(source.flags, LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED);

  // `model_buffer_id` is how the plugin recognizes the bank operand: it is
  // the LiteRtGetWeightsBufferId of the constant that it sees without bytes,
  // and of no other.
  const int32_t streamed_constant =
      BufferIdOfConstantWithBytes(creation.observer, 0);
  ASSERT_NE(streamed_constant, -1);
  EXPECT_EQ(source.model_buffer_id, streamed_constant);
  EXPECT_NE(source.model_buffer_id,
            BufferIdOfConstantWithBytes(creation.observer, kBufferBytes));
}

TEST(CompiledModelWeightStreamingTest, DispatchReceivesSourceTable) {
  const TestFiles files = MakeFiles("dispatch_table.bin");
  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The table is still in the options when the dispatch library creates its
  // device context, with the same source.
  ASSERT_EQ(creation.observer.device_context_creates, 1);
  const OptionsSnapshot& snapshot = creation.observer.at_device_context_create;
  ASSERT_TRUE(snapshot.has_table);
  ASSERT_THAT(snapshot.sources, SizeIs(1));
  const SourceCopy& source = snapshot.sources[0];
  EXPECT_EQ(source.external_buffer_id, kBankBufferId);
  EXPECT_EQ(source.packing, kStreamedPacking);
  EXPECT_EQ(source.group_name, files.group_path);
  EXPECT_EQ(source.group_offset, kBankOffset);
  EXPECT_EQ(source.length, kBufferBytes);
  EXPECT_EQ(source.path, files.group_path);
  EXPECT_EQ(source.file_offset, kBankOffset);
  // The model is compiled by now: the dispatch library knows a buffer by its
  // external id, and the id of the plugin's model is gone.
  EXPECT_EQ(source.model_buffer_id, -1);
  EXPECT_NE(creation.observer.at_plugin_create.sources[0].model_buffer_id, -1);
}

TEST(CompiledModelWeightStreamingTest, OptionsBankOverridesLoader) {
  const TestFiles files = MakeFiles("override_loader.bin");
  // The same group in another file, 8192 bytes further in.
  const std::string other_path = TempPath("override_options.bin");
  ASSERT_NO_FATAL_FAILURE(
      WriteBytes(other_path, GroupFileBytes(/*shift=*/8192)));

  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&creation.streaming_options),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtAddWeightStreamingOptionsBank(
                creation.streaming_options, files.group_path.c_str(),
                other_path.c_str(), /*offset=*/8192, /*length=*/0),
            kLiteRtStatusOk);
  // A descriptor of a group that the model does not have changes nothing.
  ASSERT_EQ(
      LrtAddWeightStreamingOptionsBank(creation.streaming_options,
                                       "some_other_group", "/nowhere", 0, 0),
      kLiteRtStatusOk);
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The options say where the group is: the loader is not asked, and the
  // source is the options' file at the options' offset plus the buffer's.
  for (const OptionsSnapshot* snapshot :
       {&creation.observer.at_plugin_create,
        &creation.observer.at_device_context_create}) {
    ASSERT_TRUE(snapshot->has_table);
    ASSERT_THAT(snapshot->sources, SizeIs(1));
    const SourceCopy& source = snapshot->sources[0];
    EXPECT_EQ(source.external_buffer_id, kBankBufferId);
    EXPECT_EQ(source.path, other_path);
    EXPECT_EQ(source.fd, -1);
    EXPECT_EQ(source.file_offset, 8192 + kBankOffset);
    EXPECT_EQ(source.group_offset, kBankOffset);
    EXPECT_EQ(source.length, kBufferBytes);
    EXPECT_EQ(source.group_name, files.group_path);
  }
  EXPECT_EQ(creation.loader->file_range_calls, 0);
}

TEST(CompiledModelWeightStreamingTest, UnresolvableBankFailsCreate) {
  // The group is in host memory only: there is no file to stream from.
  {
    const std::string group_name = TempPath("unresolvable_memory.bin");
    const std::vector<uint8_t> group = GroupFileBytes();
    weight_loader::WeightInMemoryMap memory;
    memory[group_name] = absl::MakeConstSpan(
        reinterpret_cast<const std::byte*>(group.data()), group.size());
    Creation creation;
    creation.model_bytes = BuildModel(group_name);
    creation.weight_in_memory_map = &memory;
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusErrorFileIO);
    EXPECT_THAT(creation.error, HasSubstr(group_name));
    // The creation stopped before a plugin was loaded.
    EXPECT_EQ(creation.observer.plugin_creates, 0);
    EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  }
  // The group's file does not exist.
  {
    const std::string group_name = TempPath("unresolvable_missing.bin");
    Creation creation;
    creation.model_bytes = BuildModel(group_name);
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusErrorFileIO);
    EXPECT_THAT(creation.error, HasSubstr(group_name));
    EXPECT_EQ(creation.observer.plugin_creates, 0);
    EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  }
  // The options point the group at a file that does not exist: they are not
  // second-guessed with the loader, which could find the group.
  {
    const TestFiles files = MakeFiles("unresolvable_options.bin");
    Creation creation;
    creation.model_bytes = files.model_bytes;
    ASSERT_EQ(LrtCreateWeightStreamingOptions(&creation.streaming_options),
              kLiteRtStatusOk);
    const std::string missing = TempPath("unresolvable_no_such_file.bin");
    ASSERT_EQ(LrtAddWeightStreamingOptionsBank(creation.streaming_options,
                                               files.group_path.c_str(),
                                               missing.c_str(), 0, 0),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusErrorFileIO);
    EXPECT_THAT(creation.error, HasSubstr(files.group_path));
    EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  }
  // The same model with its files in place is created.
  {
    const TestFiles files = MakeFiles("resolvable.bin");
    Creation creation;
    creation.model_bytes = files.model_bytes;
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusOk) << creation.error;
  }
}

TEST(CompiledModelWeightStreamingTest, TruncatedBankFailsCreate) {
  // The file ends in the middle of the streamed buffer, one byte before its
  // end, and right before it: the model is not created, and the error says
  // which group is truncated. (The buffers behind it are not looked at:
  // the streamed buffer is checked before anything is mapped.)
  for (const uint64_t file_bytes :
       {kBankOffset + 8, kBankOffset + kBufferBytes - 1, kBankOffset}) {
    SCOPED_TRACE(file_bytes);
    const std::string group_path = TempPath("truncated.bin");
    ASSERT_NO_FATAL_FAILURE(
        WriteBytes(group_path, GroupFileBytes(0, file_bytes)));
    Creation creation;
    creation.model_bytes = BuildModel(group_path);
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusErrorFileIO);
    EXPECT_THAT(creation.error, HasSubstr("truncated"));
    EXPECT_THAT(creation.error, HasSubstr(group_path));
    EXPECT_EQ(creation.observer.plugin_creates, 0);
    EXPECT_EQ(creation.observer.device_context_creates, 0);
    EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  }
  // Also when the options name the file, with a length that the streamed
  // buffer does not fit in, or a file that is too short.
  {
    const TestFiles files = MakeFiles("truncated_options_group.bin");
    Creation creation;
    creation.model_bytes = files.model_bytes;
    ASSERT_EQ(LrtCreateWeightStreamingOptions(&creation.streaming_options),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtAddWeightStreamingOptionsBank(
                  creation.streaming_options, files.group_path.c_str(),
                  files.group_path.c_str(), 0, kBankOffset + kBufferBytes - 1),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusErrorFileIO);
    EXPECT_THAT(creation.error, HasSubstr(files.group_path));
  }
  {
    const TestFiles files = MakeFiles("truncated_options_file.bin");
    Creation creation;
    creation.model_bytes = files.model_bytes;
    ASSERT_EQ(LrtCreateWeightStreamingOptions(&creation.streaming_options),
              kLiteRtStatusOk);
    // The group starts so far into the file that the bank ends beyond it.
    ASSERT_EQ(LrtAddWeightStreamingOptionsBank(
                  creation.streaming_options, files.group_path.c_str(),
                  files.group_path.c_str(), kGroupFileBytes - kBankOffset, 0),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    EXPECT_EQ(creation.status, kLiteRtStatusErrorFileIO);
    EXPECT_THAT(creation.error, HasSubstr("truncated"));
  }
}

TEST(CompiledModelWeightStreamingTest, NodeIsRemovedWhenCreateReturns) {
  const TestFiles files = MakeFiles("node_removed.bin");
  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&creation.streaming_options),
            kLiteRtStatusOk);
  ASSERT_EQ(
      LrtSetWeightStreamingOptionsIoThreads(creation.streaming_options, 2),
      kLiteRtStatusOk);
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The table was there for the plugin and for the dispatch library...
  EXPECT_TRUE(creation.observer.at_plugin_create.has_table);
  EXPECT_TRUE(creation.observer.at_device_context_create.has_table);
  // ... and is gone from the caller's options now. The caller's own nodes
  // are as they were, in their order.
  EXPECT_THAT(creation.nodes_after,
              Not(Contains(LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID)));
  EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  EXPECT_THAT(creation.nodes_after,
              ElementsAre(LITERT_WEIGHT_STREAMING_TEST_OBSERVER_ID,
                          LrtGetWeightStreamingOptionsIdentifier()));
  void* payload = nullptr;
  LiteRtOpaqueOptions nodes = nullptr;
  ASSERT_EQ(LiteRtGetOpaqueOptions(creation.options, &nodes), kLiteRtStatusOk);
  EXPECT_NE(LiteRtFindOpaqueOptionsData(
                nodes, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &payload),
            kLiteRtStatusOk);

  // Options with no node of their own are empty again afterwards.
  Creation bare;
  bare.model_bytes = files.model_bytes;
  bare.configure = [](LiteRtOptions options) {
    // Drop the observer: the options have no opaque node at all.
    LiteRtOpaqueOptions nodes = nullptr;
    ASSERT_EQ(LiteRtGetOpaqueOptions(options, &nodes), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtPopOpaqueOptions(&options->options), kLiteRtStatusOk);
  };
  ASSERT_NO_FATAL_FAILURE(bare.Run());
  EXPECT_EQ(bare.status, kLiteRtStatusOk) << bare.error;
  EXPECT_THAT(bare.nodes_before, IsEmpty());
  EXPECT_THAT(bare.nodes_after, IsEmpty());

  // A model without a streamed buffer never gets the node.
  const TestFiles plain = MakeFiles("node_plain.bin", /*bank_packing=*/"");
  Creation without;
  without.model_bytes = plain.model_bytes;
  ASSERT_NO_FATAL_FAILURE(without.Run());
  ASSERT_EQ(without.status, kLiteRtStatusOk) << without.error;
  EXPECT_FALSE(without.observer.at_plugin_create.has_table);
  EXPECT_FALSE(without.observer.at_device_context_create.has_table);
  EXPECT_EQ(without.nodes_after, without.nodes_before);
  // Its external constants are all mapped for the plugin, as before.
  EXPECT_EQ(BufferIdOfConstantWithBytes(without.observer, 0), -1);
  EXPECT_THAT(without.observer.constants, SizeIs(2));
}

TEST(CompiledModelWeightStreamingTest, CpuOnlyModelMapsBankAsBefore) {
  const TestFiles files = MakeFiles("cpu_only.bin");
  Creation creation;
  creation.model_bytes = files.model_bytes;
  creation.accelerators = kLiteRtHwAcceleratorCpu;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // No plugin, no dispatch library, no table.
  EXPECT_EQ(creation.observer.plugin_creates, 0);
  EXPECT_EQ(creation.observer.device_context_creates, 0);
  EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  EXPECT_EQ(creation.loader->file_range_calls, 0);
  // The streamed buffer is mapped like every other external buffer, and its
  // bytes are the file's.
  EXPECT_THAT(creation.loader->prepared_ids, Contains(kBankBufferId));
  EXPECT_EQ(creation.loader->MappedBytes(kBankBufferId), BytesOf(kBank));
  EXPECT_EQ(creation.loader->MappedBytes(kScaleBufferId), BytesOf(kScale));
  EXPECT_EQ(creation.loader->MappedBytes(kBiasBufferId), BytesOf(kBias));

  // The same with the loader that the model makes for itself: it prepares
  // every external buffer in one request, the streamed one included.
  Creation own_loader;
  own_loader.model_bytes = files.model_bytes;
  own_loader.accelerators = kLiteRtHwAcceleratorCpu;
  own_loader.use_recording_loader = false;
  ASSERT_NO_FATAL_FAILURE(own_loader.Run());
  EXPECT_EQ(own_loader.status, kLiteRtStatusOk) << own_loader.error;
  EXPECT_EQ(own_loader.nodes_after, own_loader.nodes_before);
}

// With a compiler plugin in play, a streamed buffer whose op the plugin does
// not take stays with the CPU: it is mapped then, on demand.
TEST(CompiledModelWeightStreamingTest, StreamedBufferOfACpuOpIsMappedOnDemand) {
  const TestFiles files =
      MakeFiles("cpu_fallback.bin", kStreamedPacking, /*bank_on_cpu=*/true);
  Creation creation;
  creation.model_bytes = files.model_bytes;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;

  // The plugin compiled the MUL ops, whose constants are plain: it saw both
  // with their bytes.
  ASSERT_THAT(creation.observer.constants, SizeIs(2));
  EXPECT_EQ(BufferIdOfConstantWithBytes(creation.observer, 0), -1);
  // The table still lists the streamed buffer.
  ASSERT_THAT(creation.observer.at_plugin_create.sources, SizeIs(1));
  // The ADD that reads the bank runs on the CPU: the bank is mapped for it.
  EXPECT_THAT(creation.loader->prepared_ids, Contains(kBankBufferId));
  EXPECT_EQ(creation.loader->MappedBytes(kBankBufferId), BytesOf(kBank));
  EXPECT_EQ(creation.loader->prepare_all_calls, 0);
}

// The model makes its own loader when the caller gives none.
TEST(CompiledModelWeightStreamingTest, WorksWithTheModelsOwnLoader) {
  const TestFiles files = MakeFiles("own_loader.bin");
  Creation creation;
  creation.model_bytes = files.model_bytes;
  creation.use_recording_loader = false;
  ASSERT_NO_FATAL_FAILURE(creation.Run());
  ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;
  ASSERT_THAT(creation.observer.at_plugin_create.sources, SizeIs(1));
  EXPECT_EQ(creation.observer.at_plugin_create.sources[0].path,
            files.group_path);
  ASSERT_THAT(creation.observer.at_device_context_create.sources, SizeIs(1));
  EXPECT_NE(BufferIdOfConstantWithBytes(creation.observer, 0), -1);
  EXPECT_NE(BufferIdOfConstantWithBytes(creation.observer, kBufferBytes), -1);
  EXPECT_EQ(creation.nodes_after, creation.nodes_before);
  EXPECT_EQ(creation.options->weight_loader, nullptr);
}

// Reusing the same LiteRtOptions after a failed Create() or after destroying
// a CompiledModel that created its own weight loader must not dereference a
// freed loader.
TEST(CompiledModelWeightStreamingTest,
     OptionsCanBeReusedAfterFailureOrDestruction) {
  const std::string truncated_path = TempPath("reuse_truncated.bin");
  WriteBytes(truncated_path,
             GroupFileBytes(/*shift=*/0, /*truncate_to=*/kBankOffset + 4));
  const std::vector<uint8_t> truncated_model_bytes = BuildModel(truncated_path);
  const TestFiles first_valid = MakeFiles("reuse_valid_1.bin");
  const TestFiles second_valid = MakeFiles("reuse_valid_2.bin");

  const std::string library_dir = testing::GetLiteRtPath("runtime/");
  const LiteRtEnvOption env_options[] = {
      {kLiteRtEnvOptionTagCompilerPluginLibraryDir,
       LiteRtAny{.type = kLiteRtAnyTypeString,
                 .str_value = library_dir.c_str()}},
      {kLiteRtEnvOptionTagDispatchLibraryDir,
       LiteRtAny{.type = kLiteRtAnyTypeString,
                 .str_value = library_dir.c_str()}},
  };
  LiteRtEnvironment raw_env = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(2, env_options, &raw_env), kLiteRtStatusOk);
  LiteRtEnvironmentT::Ptr env(raw_env);

  LiteRtOptions options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtSetOptionsHardwareAccelerators(
                options, kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorCpu),
            kLiteRtStatusOk);
  Observer observer;
  ASSERT_NO_FATAL_FAILURE(observer.AttachTo(options));
  const std::vector<std::string> nodes_before =
      Creation::NodeIdentifiers(options);

  const auto make_model = [&](const std::vector<uint8_t>& bytes) {
    LiteRtModel model = nullptr;
    EXPECT_EQ(LiteRtCreateModelFromBuffer(env.get(), bytes.data(), bytes.size(),
                                          &model),
              kLiteRtStatusOk);
    return model;
  };

  // 1. Failed Create() (truncated bank) leaves options->weight_loader null.
  LiteRtModel truncated_model = make_model(truncated_model_bytes);
  ASSERT_NE(truncated_model, nullptr);
  auto failed =
      LiteRtCompiledModelT::Create(env.get(), truncated_model, options);
  EXPECT_FALSE(failed.HasValue());
  EXPECT_EQ(failed.Error().Status(), kLiteRtStatusErrorFileIO);
  EXPECT_EQ(options->weight_loader, nullptr);
  EXPECT_EQ(Creation::NodeIdentifiers(options), nodes_before);
  LiteRtDestroyModel(truncated_model);

  // 2. Retrying with the exact same options on a valid model succeeds.
  LiteRtModel first_model = make_model(first_valid.model_bytes);
  ASSERT_NE(first_model, nullptr);
  auto first_compiled =
      LiteRtCompiledModelT::Create(env.get(), first_model, options);
  ASSERT_TRUE(first_compiled.HasValue()) << first_compiled.Error().Message();
  EXPECT_EQ(options->weight_loader, nullptr);
  EXPECT_EQ(Creation::NodeIdentifiers(options), nodes_before);
  ASSERT_THAT(observer.at_device_context_create.sources, SizeIs(1));
  EXPECT_EQ(observer.at_device_context_create.sources[0].path,
            first_valid.group_path);

  // 3. Destroying the first CompiledModel (and its weight_loader_owned_) and
  // reusing the exact same options for a second model succeeds and sees the
  // second model's bank.
  first_compiled->reset();
  LiteRtDestroyModel(first_model);

  LiteRtModel second_model = make_model(second_valid.model_bytes);
  ASSERT_NE(second_model, nullptr);
  auto second_compiled =
      LiteRtCompiledModelT::Create(env.get(), second_model, options);
  ASSERT_TRUE(second_compiled.HasValue()) << second_compiled.Error().Message();
  EXPECT_EQ(options->weight_loader, nullptr);
  EXPECT_EQ(Creation::NodeIdentifiers(options), nodes_before);
  ASSERT_THAT(observer.at_device_context_create.sources, SizeIs(1));
  EXPECT_EQ(observer.at_device_context_create.sources[0].path,
            second_valid.group_path);

  second_compiled->reset();
  LiteRtDestroyModel(second_model);

  // 4. A caller-provided weight_loader is preserved across failure and
  // success.
  LiteRtModel third_model = make_model(first_valid.model_bytes);
  ASSERT_NE(third_model, nullptr);
  const tflite::Model* packed_model =
      litert::internal::GetTflFlatbuffer(*third_model).PackedModel();
  ASSERT_NE(packed_model, nullptr);
  auto caller_loader = weight_loader::CreateLiteRtWeightLoader(
      LrtGetRuntimeContext(), packed_model, /*model_directory=*/std::nullopt,
      /*scoped_weight_source=*/nullptr, /*weight_in_memory_map=*/nullptr);
  options->weight_loader = caller_loader.get();
  auto third_compiled =
      LiteRtCompiledModelT::Create(env.get(), third_model, options);
  ASSERT_TRUE(third_compiled.HasValue()) << third_compiled.Error().Message();
  EXPECT_EQ(options->weight_loader, caller_loader.get());
  third_compiled->reset();
  LiteRtDestroyModel(third_model);

  LiteRtDestroyOptions(options);
}

// ---------------------------------------------------------------------------
// The compilation cache key.

// The entries of a compilation cache directory.
std::vector<internal::CompilationCache::CacheEntry> CacheEntries(
    const std::string& cache_dir) {
  auto cache = internal::CompilationCache::Create(cache_dir);
  EXPECT_TRUE(cache.HasValue());
  if (!cache.HasValue()) {
    return {};
  }
  auto inventory = cache->BuildInventory();
  EXPECT_TRUE(inventory.HasValue());
  return inventory.HasValue()
             ? *inventory
             : std::vector<internal::CompilationCache::CacheEntry>();
}

std::string MakeCacheDir(const std::string& name) {
  const std::string cache_dir = TempPath(name);
  EXPECT_TRUE(internal::MkDir(cache_dir).HasValue());
  return cache_dir;
}

// The hash of the test node of case (c) below.
uint64_t g_custom_node_hash = 0;

TEST(CompiledModelWeightStreamingTest,
     CompilationCacheKeyIgnoresStreamingNodes) {
  // (a) Two creations whose weight streaming options differ in every knob
  // and in the path and the offset of the bank (so their source tables
  // differ too) have the same key: the second one finds the first one's
  // compiled model in the cache.
  {
    const std::string cache_dir = MakeCacheDir("cache_key_a");
    const TestFiles files = MakeFiles("cache_key_a.bin");
    const std::string other_path = TempPath("cache_key_a_other.bin");
    ASSERT_NO_FATAL_FAILURE(
        WriteBytes(other_path, GroupFileBytes(/*shift=*/4096)));

    Creation first;
    first.model_bytes = files.model_bytes;
    first.cache_dir = cache_dir;
    ASSERT_EQ(LrtCreateWeightStreamingOptions(&first.streaming_options),
              kLiteRtStatusOk);
    LrtWeightStreamingOptions* a = first.streaming_options;
    ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(a, 1 << 20),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(a, 2 << 20),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(a, 1), kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsDirectIo(
                  a, kLrtWeightStreamingDirectIoAuto),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(a, 1000),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(a, 500),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsPrefetchInitialWindow(a, true),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(first.Run());
    ASSERT_EQ(first.status, kLiteRtStatusOk) << first.error;
    EXPECT_EQ(first.observer.compiles, 1);
    const auto entries_after_first = CacheEntries(cache_dir);
    ASSERT_THAT(entries_after_first, SizeIs(1));

    Creation second;
    second.model_bytes = files.model_bytes;
    second.cache_dir = cache_dir;
    ASSERT_EQ(LrtCreateWeightStreamingOptions(&second.streaming_options),
              kLiteRtStatusOk);
    LrtWeightStreamingOptions* b = second.streaming_options;
    ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(b, 0),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(b, 64 << 20),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(b, 8), kLiteRtStatusOk);
    ASSERT_EQ(
        LrtSetWeightStreamingOptionsDirectIo(b, kLrtWeightStreamingDirectIoOff),
        kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(b, 9000),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsHeartbeatPeriodUs(b, 2000),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsPrefetchInitialWindow(b, false),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtAddWeightStreamingOptionsBank(b, files.group_path.c_str(),
                                               other_path.c_str(), 4096, 0),
              kLiteRtStatusOk);
    ASSERT_NO_FATAL_FAILURE(second.Run());
    ASSERT_EQ(second.status, kLiteRtStatusOk) << second.error;

    // The tables were different...
    ASSERT_THAT(first.observer.at_device_context_create.sources, SizeIs(1));
    ASSERT_THAT(second.observer.at_device_context_create.sources, SizeIs(1));
    EXPECT_NE(first.observer.at_device_context_create.sources[0].path,
              second.observer.at_device_context_create.sources[0].path);
    EXPECT_NE(first.observer.at_device_context_create.sources[0].file_offset,
              second.observer.at_device_context_create.sources[0].file_offset);
    // ... and the key was the same: nothing was compiled the second time,
    // and the cache has the one entry it had.
    EXPECT_EQ(second.observer.compiles, 0);
    const auto entries_after_second = CacheEntries(cache_dir);
    ASSERT_THAT(entries_after_second, SizeIs(1));
    EXPECT_EQ(entries_after_second[0].config_hash,
              entries_after_first[0].config_hash);
    EXPECT_EQ(entries_after_second[0].content_hash,
              entries_after_first[0].content_hash);

    // (d) The source table node has a hash function: it hashes to the
    // constant, for both tables, at the plugin and at the dispatch library.
    // Its binary payload is never hashed as a string.
    for (const Creation* creation : {&first, &second}) {
      EXPECT_EQ(creation->observer.at_plugin_create.table_node_hash,
                internal::kWeightStreamSourcesNodeHash);
      EXPECT_EQ(creation->observer.at_device_context_create.table_node_hash,
                internal::kWeightStreamSourcesNodeHash);
      // The options node hashes to a constant too, whatever it says.
      EXPECT_EQ(creation->streaming_options_node_hash,
                internal::kWeightStreamingOptionsNodeHash);
    }
  }

  // (b) With no streaming node, the key is the one that the compilation
  // cache computes for the caller's options as they are.
  {
    const std::string cache_dir = MakeCacheDir("cache_key_b");
    const TestFiles files = MakeFiles("cache_key_b.bin", /*bank_packing=*/"");
    Creation creation;
    creation.model_bytes = files.model_bytes;
    creation.cache_dir = cache_dir;
    std::optional<internal::CompilationCache::CacheKey> expected_key;
    creation.configure = [&](LiteRtOptions options) {
      // The key of these options and this model, computed here the way the
      // compilation cache computes it, before the model is created.
      const std::string library_dir = testing::GetLiteRtPath("runtime/");
      const absl::string_view search_paths[] = {library_dir};
      auto plugins = internal::CompilerPlugin::LoadPlugins(
          search_paths, &creation.env->GetOptions(), options);
      ASSERT_TRUE(plugins.HasValue());
      auto key = internal::CompilationCache::TryGetModelHash(*creation.model,
                                                             options, plugins);
      ASSERT_TRUE(key.HasValue());
      expected_key = *key;
    };
    ASSERT_NO_FATAL_FAILURE(creation.Run());
    ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;
    ASSERT_TRUE(expected_key.has_value());
    EXPECT_FALSE(creation.observer.at_plugin_create.has_table);
    const auto entries = CacheEntries(cache_dir);
    ASSERT_THAT(entries, SizeIs(1));
    EXPECT_EQ(entries[0].config_hash, expected_key->config_hash);
    EXPECT_EQ(entries[0].content_hash, expected_key->content_hash);
  }

  // (c) Another opaque node with a hash function of its own still counts:
  // when its hash changes, so does the key.
  {
    const std::string cache_dir = MakeCacheDir("cache_key_c");
    const TestFiles files = MakeFiles("cache_key_c.bin");
    static int payload = 0;
    const auto add_custom_node = [](LiteRtOptions options) {
      LiteRtOpaqueOptions node = nullptr;
      ASSERT_EQ(LiteRtCreateOpaqueOptions(
                    "test.custom_hash_node", &payload, [](void*) {}, &node),
                kLiteRtStatusOk);
      ASSERT_EQ(
          LiteRtSetOpaqueOptionsHash(
              node, [](const void*) -> uint64_t { return g_custom_node_hash; }),
          kLiteRtStatusOk);
      ASSERT_EQ(LiteRtAddOpaqueOptions(options, node), kLiteRtStatusOk);
    };
    // The cache keeps one configuration per model, so each creation leaves
    // the one entry of its own key.
    struct Outcome {
      int compiles = 0;
      uint64_t config_hash = 0;
      uint64_t content_hash = 0;
    };
    const auto create_with_hash = [&](uint64_t hash, Outcome* outcome) {
      g_custom_node_hash = hash;
      Creation creation;
      creation.model_bytes = files.model_bytes;
      creation.cache_dir = cache_dir;
      creation.configure = add_custom_node;
      ASSERT_NO_FATAL_FAILURE(creation.Run());
      ASSERT_EQ(creation.status, kLiteRtStatusOk) << creation.error;
      const auto entries = CacheEntries(cache_dir);
      ASSERT_THAT(entries, SizeIs(1));
      outcome->compiles = creation.observer.compiles;
      outcome->config_hash = entries[0].config_hash;
      outcome->content_hash = entries[0].content_hash;
    };
    Outcome first;
    Outcome changed;
    Outcome changed_again;
    Outcome back;
    ASSERT_NO_FATAL_FAILURE(create_with_hash(111, &first));
    ASSERT_NO_FATAL_FAILURE(create_with_hash(222, &changed));
    ASSERT_NO_FATAL_FAILURE(create_with_hash(222, &changed_again));
    ASSERT_NO_FATAL_FAILURE(create_with_hash(111, &back));
    // 111 and 222 are two keys of the same model: 222 was compiled anew.
    EXPECT_EQ(first.compiles, 1);
    EXPECT_EQ(changed.compiles, 1);
    EXPECT_NE(changed.config_hash, first.config_hash);
    EXPECT_EQ(changed.content_hash, first.content_hash);
    // The same hash is the same key: a hit.
    EXPECT_EQ(changed_again.compiles, 0);
    EXPECT_EQ(changed_again.config_hash, changed.config_hash);
    // And 111 has the key it had.
    EXPECT_EQ(back.compiles, 1);
    EXPECT_EQ(back.config_hash, first.config_hash);
  }
}

}  // namespace
}  // namespace litert
