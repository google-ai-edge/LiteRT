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

// End-to-end NVIDIA TensorRT-RTX dispatch tests for framework-level streaming
// MoE (N6): metrics, steady-state prefetching, pure-reselect bypass, reset &
// rollback, truncated bank failure, read error propagation, watchdog timeout,
// and 20x create/run/destroy resource hygiene.

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_metrics.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_weight_streaming_options.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/test/common.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_budget.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_cache.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_options.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/lut_moe.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/lut_op_schema.h"
#include "weight_loader/streaming/stream_metrics.h"
#include "weight_loader/streaming/stream_packing.h"
#include "weight_loader/streaming/testing/direct_io_probe.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_moe_reference.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::kExpertRecordsPackingV1;
using ::weight_loader::streaming::kNumStreamMetrics;
using ::weight_loader::streaming::kStreamMetricNames;
using ::weight_loader::streaming::kWindowedMoeOp;
using ::weight_loader::streaming::kWindowedRouterSelectOp;
using ::weight_loader::streaming::SerializeWindowedMoe;
using ::weight_loader::streaming::SerializeWindowedRouterSelect;
using ::weight_loader::streaming::WindowedMoeParams;
using ::weight_loader::streaming::WindowedMoeReference;
using ::weight_loader::streaming::WindowedRouterParams;
using ::weight_loader::streaming::WindowedRouterSelect;
using ::weight_loader::streaming::stream_testing::MakeSyntheticExpertBank;
using ::weight_loader::streaming::stream_testing::SyntheticRandom;

constexpr auto kCudaBufferType = static_cast<LiteRtTensorBufferType>(
    kLiteRtTensorBufferTypeUserCustomBuffer + 1);

constexpr int32_t kDefaultExperts = 16;
constexpr int32_t kDefaultWindow = 4;
constexpr int32_t kDefaultLatent = 32;
constexpr int32_t kDefaultFfw = 64;
constexpr int32_t kDefaultWeightBits = 2;
constexpr float kDefaultZeroPoint = 1.5f;

struct TestBuffer {
  void* device_ptr = nullptr;
  LiteRtRankedTensorType type{};
  size_t bytes = 0;
  LiteRtTensorBufferHandle handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext MakeRuntimeContext() {
  LiteRtRuntimeContext ctx{};
  ctx.abi_header = {sizeof(LiteRtRuntimeContext), 1, 0, 0};
  ctx.create_tensor_buffer_requirements = LiteRtCreateTensorBufferRequirements;
  ctx.get_opaque_options = LiteRtGetOpaqueOptions;
  ctx.find_opaque_options_data = LiteRtFindOpaqueOptionsData;
  ctx.get_tensor_buffer_type = [](LiteRtTensorBuffer,
                                  LiteRtTensorBufferType* type) {
    *type = kCudaBufferType;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                         LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->type;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = reinterpret_cast<TestBuffer*>(buffer)->bytes;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_packed_size = ctx.get_tensor_buffer_size;
  ctx.get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  ctx.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        *handle = reinterpret_cast<TestBuffer*>(buffer)->device_ptr;
        return kLiteRtStatusOk;
      };
  return ctx;
}

bool WriteBytesToFile(const std::string& path, const uint8_t* data,
                      size_t size) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return false;
  const size_t written = size > 0 ? std::fwrite(data, 1, size, f) : 0;
  std::fclose(f);
  return written == size;
}

#ifndef _WIN32
int CountProcessThreads() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("Threads:", 0) == 0) {
      return std::atoi(line.c_str() + 8);
    }
  }
  return -1;
}

int CountOpenFds() {
  DIR* dir = opendir("/proc/self/fd");
  if (dir == nullptr) return -1;
  int count = 0;
  while (readdir(dir) != nullptr) ++count;
  closedir(dir);
  return count;
}
#endif

struct GroupModelSpec {
  uint32_t external_buffer_id = 100;
  int32_t model_buffer_id = 10;
  std::string group_name;
  std::string file_path;
  ExpertRecordLayout layout;
  std::vector<int32_t> initial_ids;
  std::vector<uint8_t> bank_bytes;
};

// Builds a monolithic single-engine TensorRT bytecode containing `num_groups`
// chained (WindowedRouterSelect, WindowedMoe) pairs:
//   inputs:  logits_0..logits_{G-1} [1, E], z_in [1, L],
//            state_in_0..state_in_{G-1} [K+1]
//   outputs: z_out [1, L], state_out_0..state_out_{G-1} [K+1]
struct BuiltWindowedEngine {
  std::vector<uint8_t> bytecode;
  int num_inputs = 0;
  int num_outputs = 0;
};

Expected<BuiltWindowedEngine> BuildMultiGroupEngine(
    const std::vector<GroupModelSpec>& groups, int32_t window) {
  LiteRtModelT model;
  LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
  auto make_tensor = [&](const std::string& name, LiteRtElementType type,
                         std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
    LiteRtTensorT& t = subgraph.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, dims));
    return t;
  };

  const int32_t G = static_cast<int32_t>(groups.size());
  const int32_t E = static_cast<int32_t>(groups[0].layout.num_experts);
  const int32_t L = static_cast<int32_t>(groups[0].layout.latent_dim);

  std::vector<LiteRtTensorT*> logits_tensors;
  logits_tensors.reserve(G);
  for (int32_t g = 0; g < G; ++g) {
    auto& t = make_tensor("logits_" + std::to_string(g),
                          kLiteRtElementTypeFloat32, {1, 1, E});
    subgraph.Inputs().push_back(&t);
    logits_tensors.push_back(&t);
  }

  auto& z_in = make_tensor("z_in", kLiteRtElementTypeFloat32, {1, 1, L});
  subgraph.Inputs().push_back(&z_in);

  std::vector<LiteRtTensorT*> state_in_tensors;
  state_in_tensors.reserve(G);
  for (int32_t g = 0; g < G; ++g) {
    auto& t = make_tensor("kv_cache_r_window_state_" + std::to_string(g),
                          kLiteRtElementTypeInt32, {1, window + 1});
    subgraph.Inputs().push_back(&t);
    state_in_tensors.push_back(&t);
  }

  WindowedMoeStreamSourceMap stream_sources;
  LiteRtTensorT* cur_z = &z_in;
  std::vector<LiteRtTensorT*> state_out_tensors;
  state_out_tensors.reserve(G);

  for (int32_t g = 0; g < G; ++g) {
    const GroupModelSpec& spec = groups[g];
    auto& state_out =
        make_tensor("kv_cache_r_window_state_" + std::to_string(g) + "_out",
                    kLiteRtElementTypeInt32, {1, window + 1});
    auto& trace = make_tensor("trace_" + std::to_string(g),
                              kLiteRtElementTypeInt32, {1, window + 1});
    auto& weights = make_tensor("weights_" + std::to_string(g),
                                kLiteRtElementTypeFloat32, {1, window});

    WindowedRouterParams rp;
    rp.num_experts = E;
    rp.window_size = window;
    rp.rows = 1;
    rp.lookahead_distance = 1;
    rp.combine = WindowedRouterParams::kSqrtSoftmax;
    rp.initial_window_ids = spec.initial_ids;
    const std::vector<uint8_t> router_attrs = SerializeWindowedRouterSelect(rp);

    LiteRtOpT& router_op = subgraph.EmplaceOp();
    router_op.SetOpCode(kLiteRtOpCodeTflCustom);
    router_op.SetCustomCode(kWindowedRouterSelectOp);
    router_op.SetCustomOptions(router_attrs.data(), router_attrs.size());
    ::litert::internal::AttachInput(logits_tensors[g], router_op);
    ::litert::internal::AttachInput(state_in_tensors[g], router_op);
    ::litert::internal::AttachOutput(&state_out, router_op);
    ::litert::internal::AttachOutput(&trace, router_op);
    ::litert::internal::AttachOutput(&weights, router_op);

    // Streamed bank constant (size-0 bytes, identified by GetBufferId()).
    auto& bank = make_tensor(
        "bank_" + std::to_string(g), kLiteRtElementTypeUInt8,
        {E, static_cast<int32_t>(spec.layout.record_stride)});
    SetWeightsFromUnownedBuffer(bank.Weights(), ::litert::BufferRef<uint8_t>());
    const int32_t model_buf_id =
        static_cast<int32_t>(bank.Weights().GetBufferId());
    WindowedMoeStreamSourceEntry entry;
    entry.external_buffer_id = spec.external_buffer_id;
    entry.model_buffer_id = model_buf_id;
    entry.length = spec.layout.bank_bytes();
    entry.packing = spec.layout.resident_scales()
                        ? ::weight_loader::streaming::kExpertRecordsPackingV2
                        : kExpertRecordsPackingV1;
    stream_sources[model_buf_id] = entry;

    auto& z_next =
        make_tensor(g + 1 == G ? "z_out" : ("z_mid_" + std::to_string(g)),
                    kLiteRtElementTypeFloat32, {1, 1, L});

    WindowedMoeParams mp;
    mp.layout = spec.layout;
    mp.window_size = window;
    mp.rows = 1;
    const std::vector<uint8_t> moe_attrs = SerializeWindowedMoe(mp);

    LiteRtOpT& moe_op = subgraph.EmplaceOp();
    moe_op.SetOpCode(kLiteRtOpCodeTflCustom);
    moe_op.SetCustomCode(kWindowedMoeOp);
    moe_op.SetCustomOptions(moe_attrs.data(), moe_attrs.size());
    ::litert::internal::AttachInput(cur_z, moe_op);
    ::litert::internal::AttachInput(&trace, moe_op);
    ::litert::internal::AttachInput(&weights, moe_op);
    ::litert::internal::AttachInput(&bank, moe_op);
    ::litert::internal::AttachOutput(&z_next, moe_op);

    cur_z = &z_next;
    state_out_tensors.push_back(&state_out);
  }

  subgraph.Outputs().push_back(cur_z);
  for (LiteRtTensorT* st : state_out_tensors) {
    subgraph.Outputs().push_back(st);
  }

  ScopedTensorRtWeightStreamSources scoped_sources(&stream_sources);
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &subgraph));
  if (!built) return built.Error();

  auto packed = PackTensorRtBytecode("decode", built->input_names,
                                     built->output_names, built->engine.data(),
                                     built->engine.size());
  if (!packed) return packed.Error();

  BuiltWindowedEngine out;
  out.bytecode = std::move(*packed);
  out.num_inputs = static_cast<int>(built->input_names.size());
  out.num_outputs = static_cast<int>(built->output_names.size());
  return out;
}

// Reference execution of the G-group chain for one single-row decode step.
void RunChainReference(const std::vector<GroupModelSpec>& groups,
                       int32_t window,
                       const std::vector<std::vector<float>>& logits_per_group,
                       const std::vector<float>& z_in,
                       std::vector<std::vector<int32_t>>* states_io,
                       std::vector<float>* z_out) {
  const int32_t G = static_cast<int32_t>(groups.size());
  std::vector<float> cur_z = z_in;
  std::vector<float> next_z(z_in.size(), 0.0f);
  for (int32_t g = 0; g < G; ++g) {
    WindowedRouterParams rp;
    rp.num_experts = static_cast<int32_t>(groups[g].layout.num_experts);
    rp.window_size = window;
    rp.rows = 1;
    rp.lookahead_distance = 1;
    rp.combine = WindowedRouterParams::kSqrtSoftmax;
    rp.initial_window_ids = groups[g].initial_ids;

    std::vector<int32_t> state_out(window + 1, 0);
    std::vector<int32_t> trace(window + 1, 0);
    std::vector<float> weights(window, 0.0f);
    WindowedRouterSelect(rp, logits_per_group[g].data(),
                         groups[g].layout.num_experts, (*states_io)[g].data(),
                         state_out.data(), trace.data(), weights.data());
    (*states_io)[g] = state_out;

    WindowedMoeParams mp;
    mp.layout = groups[g].layout;
    mp.window_size = window;
    mp.rows = 1;
    std::fill(next_z.begin(), next_z.end(), 0.0f);
    const uint8_t* bank_ptr = groups[g].bank_bytes.data();
    const size_t stride = groups[g].layout.record_stride;
    WindowedMoeReference(
        mp,
        [bank_ptr, stride](uint32_t e) -> const uint8_t* {
          return bank_ptr + size_t{e} * stride;
        },
        cur_z.data(), trace.data(), weights.data(), next_z.data());
    cur_z.swap(next_z);
  }
  *z_out = std::move(cur_z);
}

bool IsFp32Activations() {
  const char* v = std::getenv("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS");
  return v != nullptr && std::strcmp(v, "0") == 0;
}

void ExpectClose(const std::vector<float>& actual,
                 const std::vector<float>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  float max_ref = 1.0f;
  for (float v : expected) max_ref = std::max(max_ref, std::fabs(v));
  // TensorRtActivationMode() defaults to BF16 unless
  // LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=0 forces FP32 (§12.0).
  const float tol = (IsFp32Activations() ? 1e-3f : 3e-2f) * max_ref;
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], tol) << "index " << i;
  }
}

struct MetricsMap {
  std::unordered_map<std::string, int64_t> values;
  int count = 0;
};

MetricsMap StopAndReadMetrics(const LiteRtDispatchInterface_V1* iface,
                              LiteRtDispatchInvocationContext inv) {
  MetricsMap out;
  LiteRtDispatchMetrics handle = nullptr;
  EXPECT_EQ(iface->stop_metrics_collection(inv, &handle), kLiteRtStatusOk);
  if (handle == nullptr) return out;
  EXPECT_EQ(iface->get_num_metrics(handle, &out.count), kLiteRtStatusOk);
  for (int i = 0; i < out.count; ++i) {
    LiteRtMetric m{};
    EXPECT_EQ(iface->get_metric(handle, i, &m), kLiteRtStatusOk);
    EXPECT_NE(m.name, nullptr);
    EXPECT_EQ(m.value.type, kLiteRtAnyTypeInt);
    if (m.name != nullptr) {
      out.values[m.name] = m.value.int_value;
    }
  }
  EXPECT_EQ(iface->destroy_metrics(handle), kLiteRtStatusOk);
  return out;
}

class MoeStreamDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      GTEST_SKIP() << "No CUDA device available";
    }
    LiteRtInterface raw = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw);
    ASSERT_NE(interface_, nullptr);
    ASSERT_NE(interface_->start_metrics_collection, nullptr);
    ASSERT_NE(interface_->stop_metrics_collection, nullptr);
    ASSERT_NE(interface_->get_num_metrics, nullptr);
    ASSERT_NE(interface_->get_metric, nullptr);
    ASSERT_NE(interface_->destroy_metrics, nullptr);
  }

  void TearDown() override {
    for (const std::string& p : temp_files_) {
      std::remove(p.c_str());
    }
  }

  std::vector<GroupModelSpec> CreateBanksOnDisk(
      const std::string& tag, int32_t num_groups, int32_t experts,
      int32_t window, int32_t latent, int32_t ffw, uint64_t seed_base,
      int32_t corrupt_expert = -1, size_t truncate_bytes = 0,
      uint32_t record_alignment = 4096,
      uint32_t record_format =
          ::weight_loader::streaming::kExpertRecordFormatV1) {
    const ExpertRecordLayout layout =
        record_format == ::weight_loader::streaming::kExpertRecordFormatV2
            ? ExpertRecordLayout::CanonicalV2(experts, ffw, latent,
                                              kDefaultWeightBits,
                                              kDefaultZeroPoint,
                                              record_alignment)
            : ExpertRecordLayout::Canonical(experts, ffw, latent,
                                            kDefaultWeightBits,
                                            kDefaultZeroPoint,
                                            record_alignment);
    std::vector<GroupModelSpec> groups;
    groups.reserve(num_groups);
    for (int32_t g = 0; g < num_groups; ++g) {
      GroupModelSpec spec;
      spec.external_buffer_id = 100u + static_cast<uint32_t>(g);
      spec.model_buffer_id = 10 + g;
      spec.group_name = "bank_" + tag + "_g" + std::to_string(g);
      spec.file_path =
          ::testing::TempDir() + "/moe_dispatch_" + spec.group_name + ".bin";
      temp_files_.push_back(spec.file_path);
      spec.layout = layout;
      spec.initial_ids.resize(window);
      std::iota(spec.initial_ids.begin(), spec.initial_ids.end(), 0);

      spec.bank_bytes = MakeSyntheticExpertBank(
          layout, seed_base + static_cast<uint64_t>(g));
      if (corrupt_expert >= 0 && g == 0) {
        // Poison the first fp16 gate scale of `corrupt_expert` with NaN (0x7e00)
        // so OpenFileExpertRecordSource's scale validation fails on read.
        const size_t scale_off =
            layout.resident_scales()
                ? static_cast<size_t>(corrupt_expert) *
                          layout.scale_entry_bytes() +
                      layout.gate_scale_offset
                : static_cast<size_t>(corrupt_expert) * layout.record_stride +
                      layout.gate_scale_offset;
        const uint16_t fp16_nan = 0x7e00u;
        std::memcpy(spec.bank_bytes.data() + scale_off, &fp16_nan,
                    sizeof(fp16_nan));
      }
      const size_t write_size =
          truncate_bytes > 0 ? std::min(truncate_bytes, spec.bank_bytes.size())
                             : spec.bank_bytes.size();
      EXPECT_TRUE(
          WriteBytesToFile(spec.file_path, spec.bank_bytes.data(), write_size));
      groups.push_back(std::move(spec));
    }
    return groups;
  }

  // Builds a LiteRtOptions carrying `sources` and optional streaming options.
  struct DispatchOptionsHolder {
    LiteRtOptions options = nullptr;
    std::vector<LiteRtWeightStreamSource> source_entries;
    LiteRtWeightStreamSources table{};

    ~DispatchOptionsHolder() {
      if (options != nullptr) LiteRtDestroyOptions(options);
    }
  };

  std::unique_ptr<DispatchOptionsHolder> MakeDispatchOptions(
      const std::vector<GroupModelSpec>& groups,
      const LrtWeightStreamingOptions* ws_opts = nullptr) {
    auto holder = std::make_unique<DispatchOptionsHolder>();
    EXPECT_EQ(LiteRtCreateOptions(&holder->options), kLiteRtStatusOk);

    if (ws_opts != nullptr) {
      const char* id = nullptr;
      void* payload = nullptr;
      void (*deleter)(void*) = nullptr;
      EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(ws_opts, &id, &payload,
                                                       &deleter),
                kLiteRtStatusOk);
      LiteRtOpaqueOptions node = nullptr;
      EXPECT_EQ(LiteRtCreateOpaqueOptions(id, payload, deleter, &node),
                kLiteRtStatusOk);
      EXPECT_EQ(LiteRtAddOpaqueOptions(holder->options, node), kLiteRtStatusOk);
    }

    holder->source_entries.resize(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) {
      LiteRtWeightStreamSource& s = holder->source_entries[g];
      s.abi_header = {sizeof(LiteRtWeightStreamSource),
                      LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                      LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
      s.external_buffer_id = groups[g].external_buffer_id;
      s.model_buffer_id = -1;
      s.packing = groups[g].layout.resident_scales()
                      ? ::weight_loader::streaming::kExpertRecordsPackingV2
                      : kExpertRecordsPackingV1;
      s.group_name = groups[g].group_name.c_str();
      s.group_offset = 0;
      s.length = groups[g].layout.bank_bytes();
      s.fd = -1;
      s.flags = LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED;
      s.os_file_handle = nullptr;
      s.path = groups[g].file_path.c_str();
      s.file_offset = 0;
    }
    holder->table.abi_header = {sizeof(LiteRtWeightStreamSources),
                                LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
    holder->table.num_sources =
        static_cast<uint32_t>(holder->source_entries.size());
    holder->table.source_struct_size = sizeof(LiteRtWeightStreamSource);
    holder->table.sources = holder->source_entries.data();

    LiteRtOpaqueOptions src_node = nullptr;
    EXPECT_EQ(LiteRtCreateOpaqueOptions(LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID,
                                        &holder->table, [](void*) {},
                                        &src_node),
              kLiteRtStatusOk);
    EXPECT_EQ(LiteRtAddOpaqueOptions(holder->options, src_node),
              kLiteRtStatusOk);
    return holder;
  }

  struct DispatchRig {
    const LiteRtDispatchInterface_V1* iface = nullptr;
    LiteRtRuntimeContext* runtime = nullptr;
    LiteRtDispatchDeviceContext device = nullptr;
    LiteRtDispatchInvocationContext inv = nullptr;
    std::deque<TestBuffer> buffers;
    std::vector<TestBuffer*> logits;
    TestBuffer* z_in = nullptr;
    std::vector<TestBuffer*> state;
    TestBuffer* z_out = nullptr;

    ~DispatchRig() { Destroy(); }

    void Destroy() {
      if (inv != nullptr) {
        EXPECT_EQ(iface->invocation_context_destroy(inv), kLiteRtStatusOk);
        inv = nullptr;
      }
      for (auto& b : buffers) {
        if (b.handle != 0 && device != nullptr) {
          EXPECT_EQ(iface->unregister_tensor_buffer(device, b.handle),
                    kLiteRtStatusOk);
          b.handle = 0;
        }
      }
      if (device != nullptr) {
        EXPECT_EQ(iface->device_context_destroy(device), kLiteRtStatusOk);
        device = nullptr;
      }
      for (auto& b : buffers) {
        if (b.device_ptr != nullptr) {
          cudaFree(b.device_ptr);
          b.device_ptr = nullptr;
        }
      }
      buffers.clear();
    }

    TestBuffer* AddBuffer(LiteRtElementType type,
                          std::initializer_list<int32_t> dims) {
      TestBuffer b;
      b.type.element_type = type;
      b.type.layout.rank = dims.size();
      std::copy(dims.begin(), dims.end(), b.type.layout.dimensions);
      auto bytes_or = litert::internal::GetNumPackedBytes(b.type);
      EXPECT_TRUE(bytes_or.HasValue());
      b.bytes = bytes_or ? *bytes_or : 0;
      EXPECT_EQ(cudaMalloc(&b.device_ptr, std::max<size_t>(b.bytes, 1)),
                cudaSuccess);
      buffers.push_back(b);
      TestBuffer* ptr = &buffers.back();
      EXPECT_EQ(
          iface->register_tensor_buffer(device, ptr->buffer(), &ptr->handle),
          kLiteRtStatusOk);
      return ptr;
    }

    template <typename T>
    void Upload(TestBuffer* b, const std::vector<T>& host) {
      ASSERT_EQ(host.size() * sizeof(T), b->bytes);
      ASSERT_EQ(cudaMemcpy(b->device_ptr, host.data(), b->bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    template <typename T>
    std::vector<T> Download(const TestBuffer* b) const {
      std::vector<T> host(b->bytes / sizeof(T));
      EXPECT_EQ(cudaMemcpy(host.data(), b->device_ptr, b->bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      return host;
    }
  };

  LiteRtStatus InitRig(DispatchRig* rig, const BuiltWindowedEngine& engine,
                       const std::vector<GroupModelSpec>& groups,
                       int32_t window, LiteRtOptions options) {
    rig->iface = interface_;
    rig->runtime = &runtime_;
    LiteRtStatus st =
        interface_->device_context_create(&runtime_, options, &rig->device);
    if (st != kLiteRtStatusOk) return st;

    LiteRtMemBuffer buf{};
    buf.fd = -1;
    buf.base_addr = engine.bytecode.data();
    buf.size = engine.bytecode.size();
    st = interface_->invocation_context_create(
        &runtime_, rig->device, kLiteRtDispatchExecutableTypeMlModel, &buf,
        "decode", engine.num_inputs, engine.num_outputs, &rig->inv);
    if (st != kLiteRtStatusOk) return st;

    const int32_t G = static_cast<int32_t>(groups.size());
    const int32_t E = static_cast<int32_t>(groups[0].layout.num_experts);
    const int32_t L = static_cast<int32_t>(groups[0].layout.latent_dim);

    int in_idx = 0;
    for (int32_t g = 0; g < G; ++g) {
      auto* b = rig->AddBuffer(kLiteRtElementTypeFloat32, {1, 1, E});
      rig->logits.push_back(b);
      st = interface_->attach_input(rig->inv, in_idx++, b->handle);
      if (st != kLiteRtStatusOk) return st;
    }
    rig->z_in = rig->AddBuffer(kLiteRtElementTypeFloat32, {1, 1, L});
    st = interface_->attach_input(rig->inv, in_idx++, rig->z_in->handle);
    if (st != kLiteRtStatusOk) return st;

    rig->z_out = rig->AddBuffer(kLiteRtElementTypeFloat32, {1, 1, L});
    st = interface_->attach_output(rig->inv, 0, rig->z_out->handle);
    if (st != kLiteRtStatusOk) return st;

    // Bind window state in place (same buffer as input and output).
    for (int32_t g = 0; g < G; ++g) {
      auto* s = rig->AddBuffer(kLiteRtElementTypeInt32, {1, window + 1});
      rig->state.push_back(s);
      st = interface_->attach_input(rig->inv, in_idx++, s->handle);
      if (st != kLiteRtStatusOk) return st;
      st = interface_->attach_output(rig->inv, 1 + g, s->handle);
      if (st != kLiteRtStatusOk) return st;
    }
    return kLiteRtStatusOk;
  }

  LiteRtRuntimeContext runtime_ = MakeRuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  std::vector<std::string> temp_files_;
};

TEST_F(MoeStreamDispatchTest, MetricsReportThroughDispatch) {
  constexpr int32_t kG = 2;
  auto groups = CreateBanksOnDisk("metrics", kG, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/101);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  auto opts = MakeDispatchOptions(groups);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  // Create a second invocation context sharing the same device context to
  // verify metrics are reported ONCE per window per session (§6.8).
  LiteRtMemBuffer buf{};
  buf.fd = -1;
  buf.base_addr = engine_or->bytecode.data();
  buf.size = engine_or->bytecode.size();
  LiteRtDispatchInvocationContext inv2 = nullptr;
  ASSERT_EQ(interface_->invocation_context_create(
                &runtime_, rig.device, kLiteRtDispatchExecutableTypeMlModel,
                &buf, "decode", engine_or->num_inputs, engine_or->num_outputs,
                &inv2),
            kLiteRtStatusOk);

  const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
  for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], zero_state);

  ASSERT_EQ(interface_->start_metrics_collection(rig.inv, /*detail_level=*/1),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->start_metrics_collection(inv2, /*detail_level=*/1),
            kLiteRtStatusOk);

  SyntheticRandom rng(42);
  for (int step = 0; step < 6; ++step) {
    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    rig.Upload(rig.z_in, z);
    for (int g = 0; g < kG; ++g) {
      std::vector<float> logits(kDefaultExperts, -5.0f);
      logits[(step + kDefaultWindow) % kDefaultExperts] = 10.0f;
      rig.Upload(rig.logits[g], logits);
    }
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
  }

  const MetricsMap m1 = StopAndReadMetrics(interface_, rig.inv);
  const MetricsMap m2 = StopAndReadMetrics(interface_, inv2);
  ASSERT_EQ(interface_->invocation_context_destroy(inv2), kLiteRtStatusOk);

  EXPECT_EQ(m1.count, kNumStreamMetrics);
  for (int i = 0; i < kNumStreamMetrics; ++i) {
    EXPECT_TRUE(m1.values.count(kStreamMetricNames[i]) == 1)
        << "Missing metric: " << kStreamMetricNames[i];
  }
  // Second invocation context in the same session window reports 0 metrics.
  EXPECT_EQ(m2.count, 0);
  EXPECT_EQ(m1.values.at("moe_stream_errors"), 0);
  EXPECT_GT(m1.values.at("moe_stream_pinned_host_bytes"), 0);
}

TEST_F(MoeStreamDispatchTest, SteadyStatePrefetchesOnePerGroupPerStep) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 12;
  auto groups = CreateBanksOnDisk("steady", kG, kDefaultExperts, kDefaultWindow,
                                  kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/202);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  auto opts = MakeDispatchOptions(groups);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  std::vector<std::vector<int32_t>> ref_states(
      kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
  for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);

  SyntheticRandom rng(2026);
  // Warm up step 0 (re-selects slot 0 = initial_ids[0]) so initial window
  // prefetch completes before measurement starts.
  {
    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    rig.Upload(rig.z_in, z);
    std::vector<std::vector<float>> logits(kG,
                                           std::vector<float>(kDefaultExperts, -5.0f));
    for (int g = 0; g < kG; ++g) {
      logits[g][0] = 10.0f;
      rig.Upload(rig.logits[g], logits[g]);
    }
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
    std::vector<float> ref_z;
    RunChainReference(groups, kDefaultWindow, logits, z, &ref_states, &ref_z);
    ExpectClose(rig.Download<float>(rig.z_out), ref_z);
  }

  ASSERT_EQ(interface_->start_metrics_collection(rig.inv, 1), kLiteRtStatusOk);
  // Steps 1..kSteps: never re-select. At step t >= 1, current window holds
  // {t-1, t, ..., t+K-2} mod E -> (t - 1 + K) % E is always outside the window
  // (after warm-up step 0 kept {0,1,2,3}, slot = step % K).
  for (int s = 0; s < kSteps; ++s) {
    const int32_t step = s + 1;
    const int32_t slot = step % kDefaultWindow;
    // Choose an expert strictly outside every slot currently in ref_states[0].
    int32_t target = (kDefaultWindow + s) % kDefaultExperts;
    auto in_window = [&](int32_t cand) {
      for (int k = 0; k < kDefaultWindow; ++k) {
        if (ref_states[0][k] == cand) return true;
      }
      return false;
    };
    while (in_window(target)) target = (target + 1) % kDefaultExperts;
    ASSERT_NE(target, ref_states[0][slot]);

    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    rig.Upload(rig.z_in, z);

    std::vector<std::vector<float>> logits(
        kG, std::vector<float>(kDefaultExperts, -5.0f));
    for (int g = 0; g < kG; ++g) {
      logits[g][target] = 10.0f;
      rig.Upload(rig.logits[g], logits[g]);
    }
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

    std::vector<float> ref_z;
    RunChainReference(groups, kDefaultWindow, logits, z, &ref_states, &ref_z);
    ExpectClose(rig.Download<float>(rig.z_out), ref_z);
    for (int g = 0; g < kG; ++g) {
      EXPECT_EQ(rig.Download<int32_t>(rig.state[g]), ref_states[g]);
    }
  }

  const MetricsMap m = StopAndReadMetrics(interface_, rig.inv);
  EXPECT_EQ(m.values.at("moe_stream_prefetches"), int64_t{kSteps} * kG);
  EXPECT_EQ(m.values.at("moe_stream_errors"), 0);
  EXPECT_EQ(m.values.at("moe_stream_doorbells"), int64_t{kSteps} * kG);
  EXPECT_EQ(m.values.at("moe_stream_reads"), int64_t{kSteps} * kG);

  std::fprintf(
      stderr,
      "[SteadyStateReport] steps=%d groups=%d prefetches=%lld "
      "reselect_hits=%lld stalls=%lld stall_us=%lld host_reads=%lld "
      "bytes_read=%lld direct_io=%lld\n",
      kSteps, kG, static_cast<long long>(m.values.at("moe_stream_prefetches")),
      static_cast<long long>(m.values.at("moe_stream_reselect_hits")),
      static_cast<long long>(m.values.at("moe_stream_stalls")),
      static_cast<long long>(m.values.at("moe_stream_stall_us")),
      static_cast<long long>(m.values.at("moe_stream_host_reads")),
      static_cast<long long>(m.values.at("moe_stream_bytes_read")),
      static_cast<long long>(m.values.at("moe_stream_direct_io")));
}

TEST_F(MoeStreamDispatchTest, PureReselectRingsNoDoorbell) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 10;
  auto groups = CreateBanksOnDisk("reselect", kG, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/303);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  auto opts = MakeDispatchOptions(groups);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
  for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], zero_state);

  // Constant logits favoring the initial window [0..K-1]: on every step,
  // slot = step % K re-selects its own occupant, so the window never changes.
  std::vector<float> const_logits(kDefaultExperts, -5.0f);
  for (int k = 0; k < kDefaultWindow; ++k) const_logits[k] = 10.0f;
  for (int g = 0; g < kG; ++g) rig.Upload(rig.logits[g], const_logits);

  std::vector<float> z(kDefaultLatent, 0.25f);
  rig.Upload(rig.z_in, z);

  // Warm-up step ensures initial window prefetch has completed.
  ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

  ASSERT_EQ(interface_->start_metrics_collection(rig.inv, 1), kLiteRtStatusOk);
  for (int s = 0; s < kSteps; ++s) {
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
  }
  const MetricsMap m = StopAndReadMetrics(interface_, rig.inv);

  EXPECT_EQ(m.values.at("moe_stream_reads"), 0);
  EXPECT_EQ(m.values.at("moe_stream_doorbells"), 0);
  EXPECT_EQ(m.values.at("moe_stream_reselect_hits"), int64_t{kSteps} * kG);
  EXPECT_EQ(m.values.at("moe_stream_bypassed_doorbells"), int64_t{kSteps} * kG);
  EXPECT_EQ(m.values.at("moe_stream_errors"), 0);
}

TEST_F(MoeStreamDispatchTest, ResetBetweenConversations) {
  constexpr int32_t kG = 2;
  auto groups = CreateBanksOnDisk("reset", kG, kDefaultExperts, kDefaultWindow,
                                  kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/404);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  auto opts = MakeDispatchOptions(groups);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  SyntheticRandom rng(4040);
  for (int conv = 0; conv < 2; ++conv) {
    std::vector<std::vector<int32_t>> ref_states(
        kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
    for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);

    for (int step = 0; step < 8; ++step) {
      std::vector<float> z(kDefaultLatent);
      for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
      rig.Upload(rig.z_in, z);
      std::vector<std::vector<float>> logits(
          kG, std::vector<float>(kDefaultExperts));
      for (int g = 0; g < kG; ++g) {
        for (float& v : logits[g]) v = rng.NextFloat(-2.0f, 2.0f);
        rig.Upload(rig.logits[g], logits[g]);
      }
      ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

      std::vector<float> ref_z;
      RunChainReference(groups, kDefaultWindow, logits, z, &ref_states, &ref_z);
      ExpectClose(rig.Download<float>(rig.z_out), ref_z);
      for (int g = 0; g < kG; ++g) {
        EXPECT_EQ(rig.Download<int32_t>(rig.state[g]), ref_states[g]);
      }
    }
  }
}

TEST_F(MoeStreamDispatchTest, RollbackReplaysIdentically) {
  constexpr int32_t kG = 2;
  auto groups = CreateBanksOnDisk("rollback", kG, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/505);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  auto opts = MakeDispatchOptions(groups);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
  for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], zero_state);

  SyntheticRandom rng(5050);
  auto run_step = [&](const std::vector<float>& z,
                      const std::vector<std::vector<float>>& logits) {
    rig.Upload(rig.z_in, z);
    for (int g = 0; g < kG; ++g) rig.Upload(rig.logits[g], logits[g]);
    EXPECT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
    return rig.Download<float>(rig.z_out);
  };

  // Run prefix steps 0..5.
  for (int s = 0; s < 6; ++s) {
    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    std::vector<std::vector<float>> logits(kG,
                                           std::vector<float>(kDefaultExperts));
    for (int g = 0; g < kG; ++g) {
      for (float& v : logits[g]) v = rng.NextFloat(-2.0f, 2.0f);
    }
    run_step(z, logits);
  }

  // Snapshot window state at step 6.
  std::vector<std::vector<int32_t>> snapshot(kG);
  for (int g = 0; g < kG; ++g) {
    snapshot[g] = rig.Download<int32_t>(rig.state[g]);
  }

  // Run suffix steps (j = 5) and record inputs & outputs.
  constexpr int kSuffix = 5;
  std::vector<std::vector<float>> suffix_z(kSuffix);
  std::vector<std::vector<std::vector<float>>> suffix_logits(kSuffix);
  std::vector<std::vector<float>> first_outputs(kSuffix);
  std::vector<std::vector<int32_t>> first_final_states(kG);
  for (int j = 0; j < kSuffix; ++j) {
    suffix_z[j].resize(kDefaultLatent);
    for (float& v : suffix_z[j]) v = rng.NextFloat(-0.5f, 0.5f);
    suffix_logits[j].assign(kG, std::vector<float>(kDefaultExperts));
    for (int g = 0; g < kG; ++g) {
      for (float& v : suffix_logits[j][g]) v = rng.NextFloat(-2.0f, 2.0f);
    }
    first_outputs[j] = run_step(suffix_z[j], suffix_logits[j]);
  }
  for (int g = 0; g < kG; ++g) {
    first_final_states[g] = rig.Download<int32_t>(rig.state[g]);
  }

  // Roll back to snapshot and replay the exact same suffix inputs.
  for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], snapshot[g]);
  for (int j = 0; j < kSuffix; ++j) {
    const std::vector<float> replay_out =
        run_step(suffix_z[j], suffix_logits[j]);
    EXPECT_EQ(replay_out, first_outputs[j]) << "suffix step " << j;
  }
  for (int g = 0; g < kG; ++g) {
    EXPECT_EQ(rig.Download<int32_t>(rig.state[g]), first_final_states[g]);
  }
}

TEST_F(MoeStreamDispatchTest, TruncatedBankFailsDeviceContextOrEngineCreation) {
  auto valid_groups = CreateBanksOnDisk("trunc_build", /*num_groups=*/1,
                                        kDefaultExperts, kDefaultWindow,
                                        kDefaultLatent, kDefaultFfw, 606);
  auto engine_or = BuildMultiGroupEngine(valid_groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  const size_t half_size = valid_groups[0].layout.bank_bytes() / 2;
  auto trunc_groups = CreateBanksOnDisk(
      "trunc_run", /*num_groups=*/1, kDefaultExperts, kDefaultWindow,
      kDefaultLatent, kDefaultFfw, 606, /*corrupt_expert=*/-1,
      /*truncate_bytes=*/half_size);
  auto opts = MakeDispatchOptions(trunc_groups);

  DispatchRig rig;
  const LiteRtStatus st =
      InitRig(&rig, *engine_or, trunc_groups, kDefaultWindow, opts->options);
  EXPECT_NE(st, kLiteRtStatusOk);
}

TEST_F(MoeStreamDispatchTest, ReadErrorFailsInvoke) {
  constexpr int32_t kCorruptExpert = 11;
  auto groups = CreateBanksOnDisk("read_err", /*num_groups=*/1, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/707,
                                  /*corrupt_expert=*/kCorruptExpert);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  auto opts = MakeDispatchOptions(groups);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
  rig.Upload(rig.state[0], zero_state);
  const std::vector<float> z(kDefaultLatent, 0.25f);
  rig.Upload(rig.z_in, z);

  // Step 0 selects a healthy expert (0) -> succeeds.
  std::vector<float> good_logits(kDefaultExperts, -5.0f);
  good_logits[0] = 10.0f;
  rig.Upload(rig.logits[0], good_logits);
  ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

  // Step 1 selects the corrupt expert (11) -> scale validation fails read ->
  // Invoke returns non-OK with message naming group, slot, and expert.
  std::vector<float> bad_logits(kDefaultExperts, -5.0f);
  bad_logits[kCorruptExpert] = 10.0f;
  rig.Upload(rig.logits[0], bad_logits);

  ::testing::internal::CaptureStderr();
  const LiteRtStatus fail_status = interface_->invoke(rig.inv);
  const std::string err_log = ::testing::internal::GetCapturedStderr();
  EXPECT_NE(fail_status, kLiteRtStatusOk);
  EXPECT_NE(err_log.find("group=100"), std::string::npos) << err_log;
  EXPECT_NE(err_log.find("slot=1"), std::string::npos) << err_log;
  EXPECT_NE(err_log.find("expert=11"), std::string::npos) << err_log;

  // Later invokes also fail immediately without launching (sticky error, I9).
  rig.Upload(rig.logits[0], good_logits);
  EXPECT_NE(interface_->invoke(rig.inv), kLiteRtStatusOk);
}

TEST_F(MoeStreamDispatchTest, StoppedHostFailsInvokeWithinWatchdog) {
  auto groups = CreateBanksOnDisk("watchdog", /*num_groups=*/1, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/808);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  LrtWeightStreamingOptions* ws = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsWatchdogTimeoutMs(ws, 500),
            kLiteRtStatusOk);
  auto opts = MakeDispatchOptions(groups, ws);
  LrtDestroyWeightStreamingOptions(ws);

  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
  rig.Upload(rig.state[0], zero_state);
  const std::vector<float> z(kDefaultLatent, 0.25f);
  rig.Upload(rig.z_in, z);

  // Warm-up step completes cleanly while server is running.
  std::vector<float> logits(kDefaultExperts, -5.0f);
  logits[0] = 10.0f;
  rig.Upload(rig.logits[0], logits);
  ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

  // Wait for one-time stale_poll_limit calibration so a paused host is
  // detected quickly (~200 ms) rather than waiting for the uncalibrated bound.
  if (auto session = GetMoeStreamSessionForTest(rig.device)) {
    session->WaitForCalibrationForTest(std::chrono::seconds(5));
  }

  // Pause host server thread and request an uncached expert (expert 9).
  SetMoeStreamServerPausedForTest(rig.device, true);
  std::fill(logits.begin(), logits.end(), -5.0f);
  logits[9] = 10.0f;
  rig.Upload(rig.logits[0], logits);

  const auto t0 = std::chrono::steady_clock::now();
  const LiteRtStatus status = interface_->invoke(rig.inv);
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
  SetMoeStreamServerPausedForTest(rig.device, false);

  EXPECT_NE(status, kLiteRtStatusOk);
  EXPECT_LE(elapsed_ms, 2500) << "Watchdog exceeded 2.5s: " << elapsed_ms;
}

TEST_F(MoeStreamDispatchTest, CreateRunDestroy20Times) {
  auto groups = CreateBanksOnDisk("lifecycle20", /*num_groups=*/1,
                                  kDefaultExperts, kDefaultWindow,
                                  kDefaultLatent, kDefaultFfw, /*seed_base=*/909);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  auto run_once = [&]() {
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
    rig.Upload(rig.state[0], zero_state);
    const std::vector<float> z(kDefaultLatent, 0.1f);
    rig.Upload(rig.z_in, z);
    std::vector<float> logits(kDefaultExperts, -5.0f);
    logits[5] = 10.0f;
    rig.Upload(rig.logits[0], logits);
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
  };

  // Warm up once so one-time CUDA/TensorRT runtime init settles before taking
  // the baseline.
  run_once();

  size_t free_before = 0, total_before = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_before, &total_before), cudaSuccess);
#ifndef _WIN32
  const int threads_before = CountProcessThreads();
  const int fds_before = CountOpenFds();
#endif

  for (int iter = 0; iter < 20; ++iter) {
    SCOPED_TRACE(::testing::Message() << "iteration " << iter);
    run_once();
    if (::testing::Test::HasFatalFailure()) return;
  }

  size_t free_after = 0, total_after = 0;
  ASSERT_EQ(cudaMemGetInfo(&free_after, &total_after), cudaSuccess);
  const size_t diff =
      free_before > free_after ? free_before - free_after : 0;
  EXPECT_LE(diff, size_t{32} << 20)
      << "Device memory leaked: before=" << free_before
      << " after=" << free_after;
#ifndef _WIN32
  EXPECT_EQ(CountProcessThreads(), threads_before);
  EXPECT_EQ(CountOpenFds(), fds_before);
#endif
}

// ===========================================================================
// Debug switches of the streaming MoE (trtllm/moe_stream_instrumentation.h)
// ===========================================================================

// Sets an environment variable, or removes it (null), until the end of the
// scope, and then puts back what was there. The dispatch reads the switches
// when a device context and its engines are created.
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
#ifdef _WIN32
    _putenv_s(name_.c_str(), value != nullptr ? value : "");
#else
    if (value != nullptr) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
  }

  const std::string name_;
  bool had_previous_ = false;
  std::string previous_;
};

// Waits until the device ring of every group holds the window of `states`
// (group g: states[g][0..window)). Groups without a device ring are skipped.
bool WaitForDeviceWindows(MoeStreamSession* session,
                          const std::vector<GroupModelSpec>& groups,
                          const std::vector<std::vector<int32_t>>& states,
                          int32_t window) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  for (;;) {
    bool ready = true;
    for (size_t g = 0; g < groups.size() && ready; ++g) {
      auto handle = session->FindGroup(groups[g].external_buffer_id);
      if (!handle.HasValue()) return false;
      if (!handle->has_device_ring()) continue;
      const LiteRtNvidiaMoeStreamMailbox* mb = handle->host_mailbox();
      for (int32_t k = 0; k < window; ++k) {
        if (MoeStreamLoadAcquireI32(&mb->device_id[k]) != states[g][k]) {
          ready = false;
          break;
        }
      }
    }
    if (ready) return true;
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Reading and copying the aligned payload of a record instead of the record
// changes no output: the same run with the switch off, at its default (on),
// and on. The records are 16 KiB with one block of payload, so that there is
// something to leave out.
TEST_F(MoeStreamDispatchTest, H2dPayloadOnlyIsBitIdentical) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 12;
  auto groups = CreateBanksOnDisk("payload_only", kG, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/1313, /*corrupt_expert=*/-1,
                                  /*truncate_bytes=*/0,
                                  /*record_alignment=*/16384);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  const ExpertRecordLayout& layout = groups[0].layout;
  const uint32_t aligned = layout.aligned_payload_bytes();
  ASSERT_EQ(layout.record_stride, 16384);
  ASSERT_EQ(aligned, 4096);

  struct Run {
    std::vector<std::vector<float>> z_out;                  // of each step
    std::vector<std::vector<std::vector<int32_t>>> states;  // after each step
    bool payload_only = false;
    bool device_ring = false;
    uint32_t bytes_per_copy = 0;
    uint32_t bytes_per_read = 0;
    MoeStreamMetricsSnapshot totals;
  };
  // Every copy that a run makes when its groups have device rings: the
  // initial windows and the expert of every step, in every group.
  constexpr int64_t kCopies = int64_t{kG} * (kDefaultWindow + kSteps);
  // One run of kSteps steps, each bringing an expert that no window held,
  // with the switch set to `value` (null: not set) while the session and the
  // engine are created.
  const auto run_steps = [&](const char* value, Run* run) {
    ScopedEnv env(kMoeStreamEnvH2dPayloadOnly, value);
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    auto session = GetMoeStreamSessionForTest(rig.device);
    ASSERT_NE(session, nullptr);
    run->payload_only = session->debug_options().h2d_payload_only;

    // The initial windows reach the device rings before the first step. The
    // first step replaces an expert of them: a copy of that expert that is
    // still on its way then is dropped as stale, and not counted.
    std::vector<std::vector<int32_t>> initial_states;
    for (const GroupModelSpec& group : groups) {
      initial_states.push_back(group.initial_ids);
    }
    ASSERT_TRUE(WaitForDeviceWindows(session.get(), groups, initial_states,
                                     kDefaultWindow));

    std::vector<std::vector<int32_t>> ref_states(
        kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
    for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);
    SyntheticRandom rng(1313);
    for (int step = 0; step < kSteps; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      std::vector<float> z(kDefaultLatent);
      for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
      rig.Upload(rig.z_in, z);
      std::vector<std::vector<float>> logits(
          kG, std::vector<float>(kDefaultExperts, -5.0f));
      for (int g = 0; g < kG; ++g) {
        logits[g][kDefaultWindow + step] = 10.0f;
        rig.Upload(rig.logits[g], logits[g]);
      }
      ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

      std::vector<float> ref_z;
      RunChainReference(groups, kDefaultWindow, logits, z, &ref_states, &ref_z);
      run->z_out.push_back(rig.Download<float>(rig.z_out));
      ExpectClose(run->z_out.back(), ref_z);
      run->states.emplace_back();
      for (int g = 0; g < kG; ++g) {
        run->states.back().push_back(rig.Download<int32_t>(rig.state[g]));
        ASSERT_EQ(run->states.back().back(), ref_states[g]);
      }
      // The new records reach the device rings before the next step, which
      // then reads them there.
      ASSERT_TRUE(WaitForDeviceWindows(session.get(), groups, ref_states,
                                       kDefaultWindow));
    }
    auto handle = session->FindGroup(groups[0].external_buffer_id);
    ASSERT_TRUE(handle.HasValue());
    run->device_ring = handle->has_device_ring();
    run->bytes_per_copy = handle->h2d_bytes_per_copy();
    run->bytes_per_read = handle->read_bytes_per_record();
    // The counters of the session follow the publication of the last copy.
    const int64_t min_copies = run->device_ring ? kCopies : 0;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
      run->totals = session->SnapshotMetrics();
      if ((run->totals.h2d_copies >= min_copies &&
           run->totals.h2d_bytes ==
               run->totals.h2d_copies * int64_t{run->bytes_per_copy}) ||
          std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(run->totals.errors, 0);
  };
  ASSERT_LE(kDefaultWindow + kSteps, kDefaultExperts);

  Run whole;
  Run by_default;
  Run payload;
  ASSERT_NO_FATAL_FAILURE(run_steps("0", &whole));
  ASSERT_NO_FATAL_FAILURE(run_steps(nullptr, &by_default));
  ASSERT_NO_FATAL_FAILURE(run_steps("1", &payload));

  // Each run read and copied records of the bytes of its mode.
  EXPECT_FALSE(whole.payload_only);
  EXPECT_TRUE(by_default.payload_only);
  EXPECT_TRUE(payload.payload_only);
  struct ModeBytes {
    const char* name;
    const Run* run;
    uint32_t bytes;
  };
  for (const ModeBytes& e : {ModeBytes{"0", &whole, layout.record_stride},
                             ModeBytes{"unset", &by_default, aligned},
                             ModeBytes{"1", &payload, aligned}}) {
    SCOPED_TRACE(e.name);
    const Run& run = *e.run;
    EXPECT_EQ(run.bytes_per_read, e.bytes);
    EXPECT_EQ(run.bytes_per_copy, e.bytes);
    // Every record was read once, and nothing was read but records.
    EXPECT_EQ(run.totals.reads, kCopies);
    EXPECT_EQ(run.totals.bytes_read, kCopies * int64_t{e.bytes});
    EXPECT_EQ(run.totals.h2d_bytes, run.totals.h2d_copies * int64_t{e.bytes});
    if (run.device_ring) {
      EXPECT_EQ(run.totals.h2d_copies, kCopies);
    }
  }

  // The outputs and the states are the same, byte for byte.
  ASSERT_EQ(whole.z_out.size(), static_cast<size_t>(kSteps));
  for (const Run* run : {&by_default, &payload}) {
    SCOPED_TRACE(run == &payload ? "1" : "unset");
    ASSERT_EQ(run->z_out.size(), whole.z_out.size());
    for (size_t step = 0; step < whole.z_out.size(); ++step) {
      ASSERT_EQ(whole.z_out[step].size(), run->z_out[step].size());
      EXPECT_EQ(std::memcmp(whole.z_out[step].data(), run->z_out[step].data(),
                            whole.z_out[step].size() * sizeof(float)),
                0)
          << "step " << step;
      EXPECT_EQ(whole.states[step], run->states[step]) << "step " << step;
    }
  }
}

// With LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK=1 the source does not check
// the scales of a record: the bank that fails ReadErrorFailsInvoke loads.
TEST_F(MoeStreamDispatchTest, SkipScaleCheckLoadsUnvalidatedRecords) {
  constexpr int32_t kCorruptExpert = 11;
  auto groups =
      CreateBanksOnDisk("skip_scale", /*num_groups=*/1, kDefaultExperts,
                        kDefaultWindow, kDefaultLatent, kDefaultFfw,
                        /*seed_base=*/1414,
                        /*corrupt_expert=*/kCorruptExpert);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  // Runs a step that keeps the window and then one that brings the record
  // with the scale that is not finite, with the switch set to `value` (null:
  // not set) while the device context is created. Returns the status of the
  // second step in `status`.
  const auto run_steps = [&](const char* value, LiteRtStatus* status) {
    ScopedEnv env(kMoeStreamEnvSkipScaleCheck, value);
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    auto session = GetMoeStreamSessionForTest(rig.device);
    ASSERT_NE(session, nullptr);

    const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
    rig.Upload(rig.state[0], zero_state);
    const std::vector<float> z(kDefaultLatent, 0.25f);
    rig.Upload(rig.z_in, z);
    std::vector<float> good_logits(kDefaultExperts, -5.0f);
    good_logits[0] = 10.0f;
    rig.Upload(rig.logits[0], good_logits);
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

    std::vector<float> bad_logits(kDefaultExperts, -5.0f);
    bad_logits[kCorruptExpert] = 10.0f;
    rig.Upload(rig.logits[0], bad_logits);
    ::testing::internal::CaptureStderr();
    *status = interface_->invoke(rig.inv);
    const std::string log = ::testing::internal::GetCapturedStderr();
    if (*status != kLiteRtStatusOk) {
      return;
    }
    // The record was read and published as it is: it holds its slot, no
    // error was counted, and the steps after it run.
    SCOPED_TRACE(log);
    const std::vector<int32_t> state = rig.Download<int32_t>(rig.state[0]);
    EXPECT_EQ(state[1], kCorruptExpert);
    EXPECT_EQ(state[kDefaultWindow], 2);
    EXPECT_TRUE(session->CheckStatus().HasValue());
    EXPECT_EQ(session->SnapshotMetrics().errors, 0);
    rig.Upload(rig.logits[0], good_logits);
    EXPECT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
    EXPECT_TRUE(session->CheckStatus().HasValue());
  };

  LiteRtStatus skipped = kLiteRtStatusErrorUnknown;
  ASSERT_NO_FATAL_FAILURE(run_steps("1", &skipped));
  EXPECT_EQ(skipped, kLiteRtStatusOk);
  // Without the switch, and with it at "0", the read of the record fails.
  for (const char* value : {static_cast<const char*>(nullptr), "0"}) {
    LiteRtStatus checked = kLiteRtStatusOk;
    ASSERT_NO_FATAL_FAILURE(run_steps(value, &checked));
    EXPECT_NE(checked, kLiteRtStatusOk);
  }
}

// RunChainReference() with the window of every router frozen.
void RunFrozenChainReference(
    const std::vector<GroupModelSpec>& groups, int32_t window,
    const std::vector<std::vector<float>>& logits_per_group,
    const std::vector<float>& z_in,
    std::vector<std::vector<int32_t>>* states_io, std::vector<float>* z_out) {
  const int32_t G = static_cast<int32_t>(groups.size());
  std::vector<float> cur_z = z_in;
  std::vector<float> next_z(z_in.size(), 0.0f);
  for (int32_t g = 0; g < G; ++g) {
    WindowedRouterParams rp;
    rp.num_experts = static_cast<int32_t>(groups[g].layout.num_experts);
    rp.window_size = window;
    rp.rows = 1;
    rp.lookahead_distance = 1;
    rp.combine = WindowedRouterParams::kSqrtSoftmax;
    rp.initial_window_ids = groups[g].initial_ids;

    std::vector<int32_t> state_out(window + 1, 0);
    std::vector<int32_t> trace(window + 1, 0);
    std::vector<float> weights(window, 0.0f);
    WindowedRouterSelect(rp, logits_per_group[g].data(),
                         groups[g].layout.num_experts, (*states_io)[g].data(),
                         state_out.data(), trace.data(), weights.data(),
                         /*freeze_window=*/true);
    (*states_io)[g] = state_out;

    WindowedMoeParams mp;
    mp.layout = groups[g].layout;
    mp.window_size = window;
    mp.rows = 1;
    std::fill(next_z.begin(), next_z.end(), 0.0f);
    const uint8_t* bank_ptr = groups[g].bank_bytes.data();
    const size_t stride = groups[g].layout.record_stride;
    WindowedMoeReference(
        mp,
        [bank_ptr, stride](uint32_t e) -> const uint8_t* {
          return bank_ptr + size_t{e} * stride;
        },
        cur_z.data(), trace.data(), weights.data(), next_z.data());
    cur_z.swap(next_z);
  }
  *z_out = std::move(cur_z);
}

// The frozen-window control, end to end: with
// LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW=1 when the engine is loaded, the
// routers keep their windows under logits that would move them at every
// step, the outputs are those of the reference with the same windows, and
// after the initial windows nothing is streamed.
TEST_F(MoeStreamDispatchTest, FreezeWindowRunsWithoutStreaming) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 12;
  auto groups = CreateBanksOnDisk("freeze", kG, kDefaultExperts, kDefaultWindow,
                                  kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/1515);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  // The runtime plugins read the variable when the engine is deserialized,
  // and their copies keep it.
  ScopedEnv env(kMoeStreamEnvFreezeWindow, "1");
  auto opts = MakeDispatchOptions(groups);
  DispatchRig rig;
  ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
            kLiteRtStatusOk);

  std::vector<std::vector<int32_t>> ref_states(
      kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
  for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);

  SyntheticRandom rng(1515);
  // Runs one step whose best candidate is `target` in every group, and
  // compares it with the frozen reference.
  const auto run_step = [&](int32_t target) {
    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    rig.Upload(rig.z_in, z);
    std::vector<std::vector<float>> logits(
        kG, std::vector<float>(kDefaultExperts, -5.0f));
    for (int g = 0; g < kG; ++g) {
      logits[g][target] = 10.0f;
      rig.Upload(rig.logits[g], logits[g]);
    }
    ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
    std::vector<float> ref_z;
    RunFrozenChainReference(groups, kDefaultWindow, logits, z, &ref_states,
                            &ref_z);
    ExpectClose(rig.Download<float>(rig.z_out), ref_z);
    for (int g = 0; g < kG; ++g) {
      ASSERT_EQ(rig.Download<int32_t>(rig.state[g]), ref_states[g]);
    }
  };

  // A warm-up step, so that the initial windows are loaded before the
  // measurement starts.
  ASSERT_NO_FATAL_FAILURE(run_step(/*target=*/0));
  // The copies of the initial windows to the device rings are counted before
  // the measurement too.
  auto session = GetMoeStreamSessionForTest(rig.device);
  ASSERT_NE(session, nullptr);
  ASSERT_TRUE(
      WaitForDeviceWindows(session.get(), groups, ref_states, kDefaultWindow));
  {
    int64_t device_slots = 0;
    for (int g = 0; g < kG; ++g) {
      auto handle = session->FindGroup(groups[g].external_buffer_id);
      ASSERT_TRUE(handle.HasValue());
      device_slots += handle->has_device_ring() ? kDefaultWindow : 0;
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (session->SnapshotMetrics().h2d_copies < device_slots &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(session->SnapshotMetrics().h2d_copies, device_slots);
  }
  ASSERT_EQ(interface_->start_metrics_collection(rig.inv, 1), kLiteRtStatusOk);
  for (int s = 0; s < kSteps; ++s) {
    SCOPED_TRACE(::testing::Message() << "step " << s);
    // An expert outside the window of every group: the initial one, always.
    const int32_t target =
        kDefaultWindow + s % (kDefaultExperts - kDefaultWindow);
    ASSERT_NO_FATAL_FAILURE(run_step(target));
  }
  const MetricsMap m = StopAndReadMetrics(interface_, rig.inv);

  // The windows are the initial ones, and the steps were counted.
  for (int g = 0; g < kG; ++g) {
    const std::vector<int32_t> state = rig.Download<int32_t>(rig.state[g]);
    for (int k = 0; k < kDefaultWindow; ++k) {
      EXPECT_EQ(state[k], groups[g].initial_ids[k]) << "group " << g;
    }
    EXPECT_EQ(state[kDefaultWindow], kSteps + 1) << "group " << g;
  }
  // No streaming activity: every step of every group was a bypass.
  EXPECT_EQ(m.values.at("moe_stream_reads"), 0);
  EXPECT_EQ(m.values.at("moe_stream_h2d_copies"), 0);
  EXPECT_EQ(m.values.at("moe_stream_doorbells"), 0);
  EXPECT_EQ(m.values.at("moe_stream_prefetches"), 0);
  EXPECT_EQ(m.values.at("moe_stream_cache_misses"), 0);
  EXPECT_EQ(m.values.at("moe_stream_errors"), 0);
  EXPECT_EQ(m.values.at("moe_stream_bypassed_doorbells"), int64_t{kSteps} * kG);
  EXPECT_EQ(m.values.at("moe_stream_reselect_hits"), int64_t{kSteps} * kG);
}

// The bytes of the file at `path`, empty if it cannot be read.
std::string ReadTextFile(const std::string& path) {
  std::string text;
  if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
    char chunk[4096];
    size_t read = 0;
    while ((read = std::fread(chunk, 1, sizeof(chunk), f)) > 0) {
      text.append(chunk, read);
    }
    std::fclose(f);
  }
  return text;
}

// How many times `needle` is in `text`.
int64_t CountOccurrences(const std::string& text, const std::string& needle) {
  int64_t count = 0;
  for (size_t at = text.find(needle); at != std::string::npos;
       at = text.find(needle, at + needle.size())) {
    ++count;
  }
  return count;
}

// With LITERT_NVIDIA_MOE_STREAM_TRACE_PATH the session writes its trace when
// the device context goes, and the plugins of the engine report their
// enqueues to it. Without a graph capture of the whole engine every invoke
// enqueues every plugin.
TEST_F(MoeStreamDispatchTest, TraceHasPluginEnqueueEvents) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 6;
  auto groups = CreateBanksOnDisk("trace_enqueue", kG, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/1616);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  const std::string trace_base =
      ::testing::TempDir() + "/moe_dispatch_trace_enqueue.json";
  ScopedEnv trace_env(kMoeStreamEnvTracePath, trace_base.c_str());
  ScopedEnv no_graph("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "0");
  std::string trace_path;
  {
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    {
      auto session = GetMoeStreamSessionForTest(rig.device);
      ASSERT_NE(session, nullptr);
      trace_path = session->trace_output_path();
    }
    ASSERT_FALSE(trace_path.empty());
    temp_files_.push_back(trace_path);
    std::remove(trace_path.c_str());

    const std::vector<int32_t> zero_state(kDefaultWindow + 1, 0);
    for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], zero_state);
    const std::vector<float> z(kDefaultLatent, 0.25f);
    rig.Upload(rig.z_in, z);
    for (int s = 0; s < kSteps; ++s) {
      std::vector<float> logits(kDefaultExperts, -5.0f);
      logits[kDefaultWindow + s] = 10.0f;
      for (int g = 0; g < kG; ++g) rig.Upload(rig.logits[g], logits);
      ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
    }
    // Nothing is written while the session serves; the trace is written when
    // the device context, and with it the session, is destroyed.
    EXPECT_TRUE(ReadTextFile(trace_path).empty());
  }

  const std::string text = ReadTextFile(trace_path);
  ASSERT_FALSE(text.empty()) << trace_path;
  EXPECT_EQ(CountOccurrences(text, "\"traceEvents\""), 1);
  EXPECT_EQ(
      CountOccurrences(text, "\"LITERT_NVIDIA_MOE_STREAM_TRACE_PATH\": 1"), 1);
  // An enqueue of each plugin of each group at every step.
  EXPECT_GE(CountOccurrences(text, "\"name\": \"router_enqueue\""),
            int64_t{kSteps} * kG);
  EXPECT_GE(CountOccurrences(text, "\"name\": \"moe_enqueue\""),
            int64_t{kSteps} * kG);
  // The initial window of each group and the expert of each step were read
  // and published.
  EXPECT_GE(CountOccurrences(text, "\"name\": \"io_read\""),
            int64_t{kG} * (kDefaultWindow + kSteps));
  EXPECT_GE(CountOccurrences(text, "\"name\": \"doorbell_seen\""),
            int64_t{kG} * kSteps);
  EXPECT_GE(CountOccurrences(text, "\"name\": \"host_publish\""),
            int64_t{kG} * (kDefaultWindow + kSteps));
}

// ===========================================================================
// N8: Full-stack public CompiledModel API end-to-end tests
// ===========================================================================

constexpr char kCompiledModelDecodeSig[] = "decode";
constexpr char kCompiledModelBankGroup[] = "moe_banks";

bool HasCudaDeviceForCompiledModel() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::vector<uint8_t> BuildSyntheticCompiledModelFlatBuffer(
    const std::vector<GroupModelSpec>& groups, int32_t window,
    const std::string& group_name) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};

  // Consecutive external buffers inside `group_name`; each bank size is a
  // multiple of record_alignment (>= 4096) so every offset is 4096-aligned.
  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> external_buffers;
  uint64_t group_offset = 0;
  for (size_t g = 0; g < groups.size(); ++g) {
    external_buffers.push_back(tflite::CreateExternalBuffer(
        builder, groups[g].external_buffer_id, /*group=*/1, group_offset,
        groups[g].bank_bytes.size(),
        builder.CreateString(kExpertRecordsPackingV1)));
    group_offset += groups[g].bank_bytes.size();
  }

  const int32_t latent = static_cast<int32_t>(groups[0].layout.latent_dim);
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  const auto add_tensor = [&](const std::string& name, tflite::TensorType type,
                              const std::vector<int32_t>& shape,
                              uint32_t external_buffer = 0) {
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(shape), type, /*buffer=*/0,
        builder.CreateString(name), /*quantization=*/0,
        /*is_variable=*/false, /*sparsity=*/0, /*shape_signature=*/0,
        /*has_rank=*/false, /*variant_tensors=*/0, external_buffer));
    return static_cast<int32_t>(tensors.size() - 1);
  };

  std::vector<flatbuffers::Offset<tflite::Operator>> operators;
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
  std::vector<flatbuffers::Offset<tflite::TensorMap>> input_map;
  std::vector<flatbuffers::Offset<tflite::TensorMap>> output_map;
  const auto add_input = [&](const std::string& name, int32_t tensor) {
    inputs.push_back(tensor);
    input_map.push_back(
        tflite::CreateTensorMap(builder, builder.CreateString(name), tensor));
  };
  const auto add_output = [&](const std::string& name, int32_t tensor) {
    outputs.push_back(tensor);
    output_map.push_back(
        tflite::CreateTensorMap(builder, builder.CreateString(name), tensor));
  };

  int32_t z = add_tensor("z", tflite::TensorType_FLOAT32, {1, 1, latent});
  add_input("z", z);

  std::vector<int32_t> traces(groups.size());
  std::vector<int32_t> weights(groups.size());
  std::vector<int32_t> states_out(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) {
    const std::string suffix = std::to_string(g);
    const int32_t experts = static_cast<int32_t>(groups[g].layout.num_experts);
    const int32_t logits = add_tensor(
        "router_logits_" + suffix, tflite::TensorType_FLOAT32, {1, 1, experts});
    const int32_t state_in = add_tensor(
        "window_state_" + suffix, tflite::TensorType_INT32, {1, window + 1});
    add_input("router_logits_" + suffix, logits);
    add_input("window_state_" + suffix, state_in);

    states_out[g] = add_tensor("window_state_out_" + suffix,
                               tflite::TensorType_INT32, {1, window + 1});
    traces[g] = add_tensor("window_trace_" + suffix, tflite::TensorType_INT32,
                           {1, window + 1});
    weights[g] = add_tensor("combine_weights_" + suffix,
                            tflite::TensorType_FLOAT32, {1, window});

    WindowedRouterParams rparams;
    rparams.num_experts = experts;
    rparams.window_size = window;
    rparams.combine = WindowedRouterParams::kSqrtSoftmax;
    rparams.lookahead_distance = 1;
    rparams.initial_window_ids = groups[g].initial_ids;
    const std::vector<uint8_t> rattrs = SerializeWindowedRouterSelect(rparams);
    operators.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/0,
        builder.CreateVector(std::vector<int32_t>{logits, state_in}),
        builder.CreateVector(
            std::vector<int32_t>{states_out[g], traces[g], weights[g]}),
        tflite::BuiltinOptions_NONE, 0, builder.CreateVector(rattrs),
        tflite::CustomOptionsFormat_FLEXBUFFERS));
  }

  for (size_t g = 0; g < groups.size(); ++g) {
    const std::string suffix = std::to_string(g);
    const int32_t experts = static_cast<int32_t>(groups[g].layout.num_experts);
    const int32_t bank = add_tensor(
        "expert_bank_" + suffix, tflite::TensorType_UINT8,
        {experts, static_cast<int32_t>(groups[g].layout.record_stride)},
        groups[g].external_buffer_id);
    const int32_t moe_out = add_tensor(
        "moe_out_" + suffix, tflite::TensorType_FLOAT32, {1, 1, latent});

    WindowedMoeParams mparams;
    mparams.layout = groups[g].layout;
    mparams.window_size = window;
    const std::vector<uint8_t> mattrs = SerializeWindowedMoe(mparams);
    operators.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/1,
        builder.CreateVector(
            std::vector<int32_t>{z, traces[g], weights[g], bank}),
        builder.CreateVector(std::vector<int32_t>{moe_out}),
        tflite::BuiltinOptions_NONE, 0, builder.CreateVector(mattrs),
        tflite::CustomOptionsFormat_FLEXBUFFERS));

    const int32_t z_next = add_tensor(
        "z_next_" + suffix, tflite::TensorType_FLOAT32, {1, 1, latent});
    operators.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/2,
        builder.CreateVector(std::vector<int32_t>{z, moe_out}),
        builder.CreateVector(std::vector<int32_t>{z_next}),
        tflite::BuiltinOptions_AddOptions,
        tflite::CreateAddOptions(builder).Union()));
    z = z_next;
  }

  add_output("z_out", z);
  for (size_t g = 0; g < groups.size(); ++g) {
    add_output("window_state_out_" + std::to_string(g), states_out[g]);
  }

  const std::vector<flatbuffers::Offset<tflite::OperatorCode>> operator_codes =
      {
          tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CUSTOM,
                                     builder.CreateString(
                                         kWindowedRouterSelectOp),
                                     /*version=*/1,
                                     tflite::BuiltinOperator_CUSTOM),
          tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CUSTOM,
                                     builder.CreateString(kWindowedMoeOp),
                                     /*version=*/1,
                                     tflite::BuiltinOperator_CUSTOM),
          tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD, 0, 1,
                                     tflite::BuiltinOperator_ADD),
      };
  const std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {
      tflite::CreateSubGraph(
          builder, builder.CreateVector(tensors), builder.CreateVector(inputs),
          builder.CreateVector(outputs), builder.CreateVector(operators),
          builder.CreateString(kCompiledModelDecodeSig)),
  };
  const std::vector<flatbuffers::Offset<tflite::SignatureDef>> signatures = {
      tflite::CreateSignatureDef(builder, builder.CreateVector(input_map),
                                 builder.CreateVector(output_map),
                                 builder.CreateString(kCompiledModelDecodeSig),
                                 /*subgraph_index=*/0),
  };
  const std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>>
      ext_groups = {
          tflite::CreateExternalBufferGroupDirect(builder, ""),
          tflite::CreateExternalBufferGroupDirect(builder, group_name.c_str()),
      };
  const auto model = tflite::CreateModel(
      builder, /*version=*/3, builder.CreateVector(operator_codes),
      builder.CreateVector(subgraphs),
      builder.CreateString("nvidia_streaming_moe_e2e_test"),
      builder.CreateVector(buffers), /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signatures), builder.CreateVector(ext_groups),
      builder.CreateVector(external_buffers));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

struct CompiledModelTestBundle {
  std::vector<GroupModelSpec> groups;
  std::string bank_path;
  std::string model_path;

  ~CompiledModelTestBundle() {
    if (!bank_path.empty()) std::remove(bank_path.c_str());
    if (!model_path.empty()) std::remove(model_path.c_str());
  }
  CompiledModelTestBundle() = default;
  CompiledModelTestBundle(const CompiledModelTestBundle&) = delete;
  CompiledModelTestBundle& operator=(const CompiledModelTestBundle&) = delete;
  CompiledModelTestBundle(CompiledModelTestBundle&&) noexcept = default;
  CompiledModelTestBundle& operator=(CompiledModelTestBundle&&) noexcept =
      default;
};

void RunResidualChainReference(
    const std::vector<GroupModelSpec>& groups, int32_t window,
    const std::vector<std::vector<float>>& logits_per_group,
    const std::vector<float>& z_in,
    std::vector<std::vector<int32_t>>* states_io, std::vector<float>* z_out) {
  const int32_t G = static_cast<int32_t>(groups.size());
  std::vector<float> cur_z = z_in;
  std::vector<float> moe_out(z_in.size(), 0.0f);
  for (int32_t g = 0; g < G; ++g) {
    WindowedRouterParams rp;
    rp.num_experts = static_cast<int32_t>(groups[g].layout.num_experts);
    rp.window_size = window;
    rp.rows = 1;
    rp.lookahead_distance = 1;
    rp.combine = WindowedRouterParams::kSqrtSoftmax;
    rp.initial_window_ids = groups[g].initial_ids;

    std::vector<int32_t> state_out(window + 1, 0);
    std::vector<int32_t> trace(window + 1, 0);
    std::vector<float> weights(window, 0.0f);
    WindowedRouterSelect(rp, logits_per_group[g].data(),
                         groups[g].layout.num_experts, (*states_io)[g].data(),
                         state_out.data(), trace.data(), weights.data());
    (*states_io)[g] = state_out;

    WindowedMoeParams mp;
    mp.layout = groups[g].layout;
    mp.window_size = window;
    mp.rows = 1;
    std::fill(moe_out.begin(), moe_out.end(), 0.0f);
    const uint8_t* bank_ptr = groups[g].bank_bytes.data();
    const size_t stride = groups[g].layout.record_stride;
    WindowedMoeReference(
        mp,
        [bank_ptr, stride](uint32_t e) -> const uint8_t* {
          return bank_ptr + size_t{e} * stride;
        },
        cur_z.data(), trace.data(), weights.data(), moe_out.data());
    for (size_t i = 0; i < cur_z.size(); ++i) {
      cur_z[i] += moe_out[i];
    }
  }
  *z_out = std::move(cur_z);
}

CompiledModelTestBundle CreateCompiledModelBundle(const std::string& tag,
                                                  int num_groups,
                                                  int32_t experts,
                                                  int32_t window,
                                                  int32_t latent, int32_t ffw,
                                                  uint64_t seed_base) {
  CompiledModelTestBundle bundle;
  bundle.bank_path =
      ::testing::TempDir() + "/smoe_cm_" + tag + "_banks.bin";
  bundle.model_path =
      ::testing::TempDir() + "/smoe_cm_" + tag + "_model.tflite";

  const ExpertRecordLayout layout =
      ExpertRecordLayout::Canonical(experts, ffw, latent, /*weight_bits=*/2,
                                    /*weight_zero_point_offset=*/1.5f);
  std::ofstream bank_ofs(bundle.bank_path, std::ios::binary | std::ios::trunc);
  EXPECT_TRUE(bank_ofs.good()) << bundle.bank_path;
  for (int g = 0; g < num_groups; ++g) {
    GroupModelSpec f;
    f.external_buffer_id = static_cast<uint32_t>(100 + g);
    f.group_name = kCompiledModelBankGroup;
    f.file_path = bundle.bank_path;
    f.layout = layout;
    f.initial_ids.resize(static_cast<size_t>(window));
    std::iota(f.initial_ids.begin(), f.initial_ids.end(), 0);
    f.bank_bytes = MakeSyntheticExpertBank(layout, seed_base + g * 17);
    bank_ofs.write(reinterpret_cast<const char*>(f.bank_bytes.data()),
                   static_cast<std::streamsize>(f.bank_bytes.size()));
    EXPECT_TRUE(bank_ofs.good());
    bundle.groups.push_back(std::move(f));
  }
  bank_ofs.close();

  const std::vector<uint8_t> model_bytes = BuildSyntheticCompiledModelFlatBuffer(
      bundle.groups, window, kCompiledModelBankGroup);
  std::ofstream model_ofs(bundle.model_path,
                          std::ios::binary | std::ios::trunc);
  EXPECT_TRUE(model_ofs.good()) << bundle.model_path;
  model_ofs.write(reinterpret_cast<const char*>(model_bytes.data()),
                  static_cast<std::streamsize>(model_bytes.size()));
  EXPECT_TRUE(model_ofs.good());
  model_ofs.close();
  return bundle;
}

bool RegularFileExists(const std::string& path) {
#ifdef _WIN32
  const DWORD attrs = GetFileAttributesA(path.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES &&
         (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
#else
  struct stat st{};
  return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

std::string CurrentExecutablePath() {
#ifdef _WIN32
  std::string buf(MAX_PATH, '\0');
  const DWORD n = GetModuleFileNameA(nullptr, buf.data(),
                                     static_cast<DWORD>(buf.size()));
  if (n == 0 || n >= buf.size()) return {};
  buf.resize(n);
  return buf;
#else
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return {};
  buf[n] = '\0';
  return std::string(buf);
#endif
}

std::string DirName(const std::string& path) {
  const size_t pos = path.find_last_of("/\\");
  return pos == std::string::npos ? std::string(".") : path.substr(0, pos);
}

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  const char last = dir.back();
  if (last == '/' || last == '\\') return dir + name;
  return dir + "/" + name;
}

// Searches for a NVIDIA shared library directory across bazel test runfiles,
// direct `bazel-bin/.../moe_stream_dispatch_test` execution, standalone RTX
// 4090 deployments, and explicit env overrides.
std::string ResolveNvidiaLibraryDir(const char* env_var,
                                    const char* litert_rel_dir,
                                    const char* sibling_rel_dir,
                                    const char* lib_stem) {
  std::vector<std::string> candidates;
  if (const char* v = std::getenv(env_var); v != nullptr && v[0] != '\0') {
    candidates.emplace_back(v);
  }
  if (const char* v = std::getenv("LITERT_NVIDIA_LIBRARY_DIR");
      v != nullptr && v[0] != '\0') {
    candidates.emplace_back(v);
  }
  const std::string litert_dir = litert::testing::GetLiteRtPath(litert_rel_dir);
  if (!litert_dir.empty()) {
    candidates.push_back(litert_dir);
  }
  const std::string exe_path = CurrentExecutablePath();
  if (!exe_path.empty()) {
    const std::string exe_dir = DirName(exe_path);
    candidates.push_back(JoinPath(exe_dir, sibling_rel_dir));
    candidates.push_back(exe_dir);
  }
  candidates.emplace_back(".");

  std::vector<std::string> lib_names;
#ifdef _WIN32
  lib_names.push_back(std::string(lib_stem) + ".dll");
#endif
  lib_names.push_back(std::string(lib_stem) + ".so");

  for (const std::string& dir : candidates) {
    for (const std::string& name : lib_names) {
      if (RegularFileExists(JoinPath(dir, name))) {
        return dir;
      }
    }
  }
  return litert_dir;
}

Expected<litert::Environment> CreateNvidiaStreamingEnv() {
  const std::string compiler_dir = ResolveNvidiaLibraryDir(
      "LITERT_NVIDIA_COMPILER_PLUGIN_DIR", "vendors/nvidia/compiler",
      "../compiler", "libLiteRtCompilerPlugin_Nvidia");
  const std::string dispatch_dir = ResolveNvidiaLibraryDir(
      "LITERT_NVIDIA_DISPATCH_LIBRARY_DIR", "vendors/nvidia/dispatch", ".",
      "libLiteRtDispatch_Nvidia");
  const std::vector<litert::EnvironmentOptions::Option> env_options = {
      {litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
       compiler_dir.c_str()},
      {litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
       dispatch_dir.c_str()},
  };
  return litert::Environment::Create(litert::EnvironmentOptions(env_options));
}

Expected<litert::Options> CreateNvidiaStreamingOptions(
    const std::string& bank_path) {
  LITERT_ASSIGN_OR_RETURN(auto options, litert::Options::Create());
  LITERT_RETURN_IF_ERROR(options.SetHardwareAccelerators(
      litert::HwAccelerators::kNpu | litert::HwAccelerators::kCpu));
  LITERT_ASSIGN_OR_RETURN(
      auto& streaming, options.GetOptions<litert::WeightStreamingOptions>());
  LITERT_RETURN_IF_ERROR(streaming.SetIoThreads(2));
  LITERT_RETURN_IF_ERROR(streaming.SetWatchdogTimeoutMs(5000));
  LITERT_RETURN_IF_ERROR(
      streaming.AddBank(kCompiledModelBankGroup, bank_path));
  return options;
}

// Writes z, logits[0..G-1], states[0..G-1], runs the CompiledModel decode
// signature, and reads back z_out and updated states[0..G-1].
Expected<void> RunCompiledModelDecodeStep(
    const litert::CompiledModel& compiled_model,
    const std::vector<absl::string_view>& input_names,
    const std::vector<absl::string_view>& output_names,
    std::vector<litert::TensorBuffer>& input_buffers,
    std::vector<litert::TensorBuffer>& output_buffers,
    const std::vector<float>& z,
    const std::vector<std::vector<float>>& logits,
    const std::vector<std::vector<int32_t>>& states_in,
    std::vector<float>* z_out,
    std::vector<std::vector<int32_t>>* states_out) {
  const size_t num_groups = logits.size();
  for (size_t i = 0; i < input_names.size(); ++i) {
    const std::string name(input_names[i]);
    if (name == "z") {
      LITERT_RETURN_IF_ERROR(input_buffers[i].Write<float>(
          absl::MakeConstSpan(z)));
      continue;
    }
    for (size_t g = 0; g < num_groups; ++g) {
      const std::string suffix = std::to_string(g);
      if (name == "router_logits_" + suffix) {
        LITERT_RETURN_IF_ERROR(input_buffers[i].Write<float>(
            absl::MakeConstSpan(logits[g])));
      } else if (name == "window_state_" + suffix) {
        LITERT_RETURN_IF_ERROR(input_buffers[i].Write<int32_t>(
            absl::MakeConstSpan(states_in[g])));
      }
    }
  }

  LITERT_RETURN_IF_ERROR(compiled_model.Run(kCompiledModelDecodeSig,
                                            input_buffers, output_buffers));

  z_out->assign(z.size(), 0.0f);
  states_out->assign(num_groups, std::vector<int32_t>(states_in[0].size(), 0));
  for (size_t i = 0; i < output_names.size(); ++i) {
    const std::string name(output_names[i]);
    if (name == "z_out") {
      LITERT_RETURN_IF_ERROR(
          output_buffers[i].Read<float>(absl::MakeSpan(*z_out)));
      continue;
    }
    for (size_t g = 0; g < num_groups; ++g) {
      if (name == "window_state_out_" + std::to_string(g)) {
        LITERT_RETURN_IF_ERROR(output_buffers[i].Read<int32_t>(
            absl::MakeSpan((*states_out)[g])));
      }
    }
  }
  return {};
}

std::unordered_map<std::string, int64_t> StopAndCollectCompiledModelMetrics(
    const litert::CompiledModel& compiled_model) {
  LiteRtMetrics metrics = nullptr;
  EXPECT_EQ(LiteRtCreateMetrics(&metrics), kLiteRtStatusOk);
  EXPECT_EQ(
      LiteRtCompiledModelStopMetricsCollection(compiled_model.Get(), metrics),
      kLiteRtStatusOk);
  int num_metrics = 0;
  EXPECT_EQ(LiteRtGetNumMetrics(metrics, &num_metrics), kLiteRtStatusOk);
  std::unordered_map<std::string, int64_t> out;
  for (int i = 0; i < num_metrics; ++i) {
    LiteRtMetric m{};
    EXPECT_EQ(LiteRtGetMetric(metrics, i, &m), kLiteRtStatusOk);
    if (m.name != nullptr && m.value.type == kLiteRtAnyTypeInt) {
      out[m.name] = m.value.int_value;
    }
  }
  LiteRtDestroyMetrics(metrics);
  return out;
}

void PrintCompiledModelMetricsLine(
    const char* window_name, int steps, int groups, int window_k,
    uint32_t record_stride,
    const std::unordered_map<std::string, int64_t>& metrics) {
  std::fprintf(stderr,
               "[MOE_STREAM_METRICS] window=%s steps=%d groups=%d K=%d "
               "record_stride=%u",
               window_name, steps, groups, window_k, record_stride);
  for (int i = 0; i < kNumStreamMetrics; ++i) {
    const auto it = metrics.find(kStreamMetricNames[i]);
    const long long val =
        it == metrics.end() ? -1ll : static_cast<long long>(it->second);
    std::fprintf(stderr, " %s=%lld", kStreamMetricNames[i], val);
  }
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
}

TEST(MoeStreamCompiledModelTest, CompiledModelRunsMonolithicDecode) {
  if (!HasCudaDeviceForCompiledModel()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr int kG = 2;
  constexpr int kSteps = 64;
  auto bundle = CreateCompiledModelBundle("monolithic64", kG, kDefaultExperts,
                                          kDefaultWindow, kDefaultLatent,
                                          kDefaultFfw, /*seed_base=*/1010);

  auto env_or = CreateNvidiaStreamingEnv();
  ASSERT_TRUE(env_or.HasValue()) << env_or.Error().Message();
  auto options_or = CreateNvidiaStreamingOptions(bundle.bank_path);
  ASSERT_TRUE(options_or.HasValue()) << options_or.Error().Message();

  auto model_or =
      litert::CompiledModel::Create(*env_or, bundle.model_path, *options_or);
  ASSERT_TRUE(model_or.HasValue()) << model_or.Error().Message();
  litert::CompiledModel compiled_model = std::move(*model_or);

  // Verify the entire decode graph compiled into one monolithic NPU partition.
  auto delegation_or = compiled_model.GetDelegationMetrics();
  ASSERT_TRUE(delegation_or.HasValue()) << delegation_or.Error().Message();
  EXPECT_GT(delegation_or->total_node_count, 0);
  int npu_nodes = 0;
  int npu_partitions = 0;
  for (const auto& acc : delegation_or->accelerators) {
    if (acc.hardware_type & kLiteRtHwAcceleratorNpu) {
      npu_nodes += acc.delegated_node_count;
      npu_partitions += acc.partition_count;
    }
  }
  EXPECT_EQ(npu_nodes, delegation_or->total_node_count);
  EXPECT_EQ(npu_partitions, 1);

  auto in_names_or =
      compiled_model.GetSignatureInputNames(kCompiledModelDecodeSig);
  auto out_names_or =
      compiled_model.GetSignatureOutputNames(kCompiledModelDecodeSig);
  auto in_bufs_or = compiled_model.CreateInputBuffers(kCompiledModelDecodeSig);
  auto out_bufs_or =
      compiled_model.CreateOutputBuffers(kCompiledModelDecodeSig);
  ASSERT_TRUE(in_names_or.HasValue()) << in_names_or.Error().Message();
  ASSERT_TRUE(out_names_or.HasValue()) << out_names_or.Error().Message();
  ASSERT_TRUE(in_bufs_or.HasValue()) << in_bufs_or.Error().Message();
  ASSERT_TRUE(out_bufs_or.HasValue()) << out_bufs_or.Error().Message();

  SyntheticRandom rng(424242);
  std::vector<std::vector<int32_t>> cur_states(
      kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
  std::vector<std::vector<int32_t>> ref_states = cur_states;

  for (int step = 0; step < kSteps; ++step) {
    SCOPED_TRACE(::testing::Message() << "decode step " << step);
    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    std::vector<std::vector<float>> logits(kG,
                                           std::vector<float>(kDefaultExperts));
    for (int g = 0; g < kG; ++g) {
      for (float& v : logits[g]) v = rng.NextFloat(-3.0f, 3.0f);
      if (step == 0) {
        // Ensure the very first Run after Create is a window miss on every
        // group (outside initial window {0..K-1}).
        logits[g][kDefaultWindow + 3 + g] = 10.0f;
      }
    }

    std::vector<float> got_z;
    std::vector<std::vector<int32_t>> next_states;
    auto run_res = RunCompiledModelDecodeStep(
        compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or,
        z, logits, cur_states, &got_z, &next_states);
    ASSERT_TRUE(run_res.HasValue()) << run_res.Error().Message();

    std::vector<float> ref_z;
    RunResidualChainReference(bundle.groups, kDefaultWindow, logits, z,
                              &ref_states, &ref_z);
    ExpectClose(got_z, ref_z);
    for (int g = 0; g < kG; ++g) {
      EXPECT_EQ(next_states[g], ref_states[g]);
      if (step == 0) {
        // Assert step 0 evicted slot 0 with an expert outside {0..K-1}.
        ASSERT_GE(next_states[g][0], kDefaultWindow) << "group=" << g;
      }
    }
    cur_states = std::move(next_states);
  }
}

TEST(MoeStreamCompiledModelTest, CompiledModelMetrics) {
  if (!HasCudaDeviceForCompiledModel()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr int kG = 2;
  constexpr int kWarmupSteps = kDefaultWindow;
  constexpr int kSteadySteps = 64;
  constexpr int kReselectSteps = 16;
  auto bundle = CreateCompiledModelBundle("metrics", kG, kDefaultExperts,
                                          kDefaultWindow, kDefaultLatent,
                                          kDefaultFfw, /*seed_base=*/2020);

  auto env_or = CreateNvidiaStreamingEnv();
  ASSERT_TRUE(env_or.HasValue()) << env_or.Error().Message();
  auto options_or = CreateNvidiaStreamingOptions(bundle.bank_path);
  ASSERT_TRUE(options_or.HasValue()) << options_or.Error().Message();

  auto model_or =
      litert::CompiledModel::Create(*env_or, bundle.model_path, *options_or);
  ASSERT_TRUE(model_or.HasValue()) << model_or.Error().Message();
  litert::CompiledModel compiled_model = std::move(*model_or);

  auto in_names_or =
      compiled_model.GetSignatureInputNames(kCompiledModelDecodeSig);
  auto out_names_or =
      compiled_model.GetSignatureOutputNames(kCompiledModelDecodeSig);
  auto in_bufs_or = compiled_model.CreateInputBuffers(kCompiledModelDecodeSig);
  auto out_bufs_or =
      compiled_model.CreateOutputBuffers(kCompiledModelDecodeSig);
  ASSERT_TRUE(in_names_or.HasValue()) << in_names_or.Error().Message();
  ASSERT_TRUE(out_names_or.HasValue()) << out_names_or.Error().Message();
  ASSERT_TRUE(in_bufs_or.HasValue()) << in_bufs_or.Error().Message();
  ASSERT_TRUE(out_bufs_or.HasValue()) << out_bufs_or.Error().Message();

  SyntheticRandom rng(515151);
  std::vector<std::vector<int32_t>> cur_states(
      kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
  std::vector<std::vector<int32_t>> ref_states = cur_states;

  // Warm-up (>= K steps): rotate through K misses so graph capture,
  // calibration, and initial promotions settle before the steady window.
  for (int w = 0; w < kWarmupSteps; ++w) {
    int32_t target = (kDefaultWindow + w) % kDefaultExperts;
    auto in_window = [&](int32_t cand) {
      for (int k = 0; k < kDefaultWindow; ++k) {
        if (ref_states[0][k] == cand) return true;
      }
      return false;
    };
    while (in_window(target)) target = (target + 1) % kDefaultExperts;

    std::vector<float> z(kDefaultLatent, 0.25f);
    std::vector<std::vector<float>> logits(
        kG, std::vector<float>(kDefaultExperts, -5.0f));
    for (int g = 0; g < kG; ++g) logits[g][target] = 10.0f;
    std::vector<float> got_z;
    std::vector<std::vector<int32_t>> next_states;
    auto run_res = RunCompiledModelDecodeStep(
        compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or,
        z, logits, cur_states, &got_z, &next_states);
    ASSERT_TRUE(run_res.HasValue()) << run_res.Error().Message();
    std::vector<float> ref_z;
    RunResidualChainReference(bundle.groups, kDefaultWindow, logits, z,
                              &ref_states, &ref_z);
    ExpectClose(got_z, ref_z);
    cur_states = std::move(next_states);
  }
  // Allow any asynchronous H2D promotion from the last warm-up step to land
  // before the steady metrics window opens.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Window 1: steady-state non-reselect steps (S >= 64) -> 1 prefetch &
  // doorbell per group per step, all 17 §4.6 metrics present.
  ASSERT_EQ(
      LiteRtCompiledModelStartMetricsCollection(compiled_model.Get(), 1),
      kLiteRtStatusOk);
  for (int s = 0; s < kSteadySteps; ++s) {
    int32_t target = (kDefaultWindow + kWarmupSteps + s) % kDefaultExperts;
    auto in_window = [&](int32_t cand) {
      for (int k = 0; k < kDefaultWindow; ++k) {
        if (ref_states[0][k] == cand) return true;
      }
      return false;
    };
    while (in_window(target)) target = (target + 1) % kDefaultExperts;

    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    std::vector<std::vector<float>> logits(
        kG, std::vector<float>(kDefaultExperts, -5.0f));
    for (int g = 0; g < kG; ++g) logits[g][target] = 10.0f;

    std::vector<float> got_z;
    std::vector<std::vector<int32_t>> next_states;
    auto run_res = RunCompiledModelDecodeStep(
        compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or,
        z, logits, cur_states, &got_z, &next_states);
    ASSERT_TRUE(run_res.HasValue()) << run_res.Error().Message();
    std::vector<float> ref_z;
    RunResidualChainReference(bundle.groups, kDefaultWindow, logits, z,
                              &ref_states, &ref_z);
    ExpectClose(got_z, ref_z);
    cur_states = std::move(next_states);
  }
  const auto m1 = StopAndCollectCompiledModelMetrics(compiled_model);
  PrintCompiledModelMetricsLine("steady", kSteadySteps, kG, kDefaultWindow,
                                bundle.groups[0].layout.record_stride, m1);
  for (int i = 0; i < kNumStreamMetrics; ++i) {
    EXPECT_NE(m1.find(kStreamMetricNames[i]), m1.end())
        << "Missing §4.6 metric: " << kStreamMetricNames[i];
  }
  EXPECT_EQ(m1.at(weight_loader::streaming::kMetricErrors), 0);
  EXPECT_EQ(m1.at(weight_loader::streaming::kMetricPrefetches),
            kSteadySteps * kG);
  EXPECT_EQ(m1.at(weight_loader::streaming::kMetricDoorbells),
            kSteadySteps * kG);
  EXPECT_EQ(m1.at(weight_loader::streaming::kMetricReselectHits), 0);
  EXPECT_GE(m1.at(weight_loader::streaming::kMetricReads), kSteadySteps * kG);
  EXPECT_GE(m1.at(weight_loader::streaming::kMetricBytesRead),
            static_cast<int64_t>(kSteadySteps * kG) *
                bundle.groups[0].layout.record_stride);
  EXPECT_LE(m1.at(weight_loader::streaming::kMetricH2dCopies),
            m1.at(weight_loader::streaming::kMetricPrefetches));
  EXPECT_GT(m1.at(weight_loader::streaming::kMetricPinnedHostBytes), 0);

  // Window 2: pure re-select steps -> boost all current window occupants so
  // every group re-selects without depending on tie-breaking; asserts zero
  // doorbells, zero reads, and exact reselect hits.
  ASSERT_EQ(
      LiteRtCompiledModelStartMetricsCollection(compiled_model.Get(), 1),
      kLiteRtStatusOk);
  for (int s = 0; s < kReselectSteps; ++s) {
    std::vector<float> z(kDefaultLatent);
    for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
    std::vector<std::vector<float>> logits(
        kG, std::vector<float>(kDefaultExperts, -5.0f));
    for (int g = 0; g < kG; ++g) {
      for (int k = 0; k < kDefaultWindow; ++k) {
        logits[g][ref_states[g][k]] = 10.0f;
      }
    }

    std::vector<float> got_z;
    std::vector<std::vector<int32_t>> next_states;
    auto run_res = RunCompiledModelDecodeStep(
        compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or,
        z, logits, cur_states, &got_z, &next_states);
    ASSERT_TRUE(run_res.HasValue()) << run_res.Error().Message();
    std::vector<float> ref_z;
    RunResidualChainReference(bundle.groups, kDefaultWindow, logits, z,
                              &ref_states, &ref_z);
    ExpectClose(got_z, ref_z);
    cur_states = std::move(next_states);
  }
  const auto m2 = StopAndCollectCompiledModelMetrics(compiled_model);
  PrintCompiledModelMetricsLine("reselect", kReselectSteps, kG, kDefaultWindow,
                                bundle.groups[0].layout.record_stride, m2);
  for (int i = 0; i < kNumStreamMetrics; ++i) {
    EXPECT_NE(m2.find(kStreamMetricNames[i]), m2.end())
        << "Missing §4.6 metric: " << kStreamMetricNames[i];
  }
  EXPECT_EQ(m2.at(weight_loader::streaming::kMetricDoorbells), 0);
  EXPECT_EQ(m2.at(weight_loader::streaming::kMetricReads), 0);
  EXPECT_EQ(m2.at(weight_loader::streaming::kMetricReselectHits),
            kReselectSteps * kG);
  EXPECT_EQ(m2.at(weight_loader::streaming::kMetricErrors), 0);
}

TEST(MoeStreamCompiledModelTest, CompiledModelRunFailsOnCorruptBank) {
  if (!HasCudaDeviceForCompiledModel()) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr int kG = 1;
  constexpr int32_t kCorruptExpert = 11;
  auto bundle = CreateCompiledModelBundle("corrupt", kG, kDefaultExperts,
                                          kDefaultWindow, kDefaultLatent,
                                          kDefaultFfw, /*seed_base=*/3030);

  // Corrupt expert 11's FP16 gate scale on disk to NaN (0x7E00) while leaving
  // the initial window {0,1,2,3} valid so model creation succeeds.
  {
    const size_t corrupt_off =
        static_cast<size_t>(kCorruptExpert) *
            bundle.groups[0].layout.record_stride +
        bundle.groups[0].layout.gate_scale_offset;
    const uint16_t nan_bits = 0x7E00u;
    std::fstream fs(bundle.bank_path,
                    std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(fs.good());
    fs.seekp(static_cast<std::streamoff>(corrupt_off));
    fs.write(reinterpret_cast<const char*>(&nan_bits), sizeof(nan_bits));
    ASSERT_TRUE(fs.good());
    fs.close();
  }

  auto env_or = CreateNvidiaStreamingEnv();
  ASSERT_TRUE(env_or.HasValue()) << env_or.Error().Message();
  auto options_or = CreateNvidiaStreamingOptions(bundle.bank_path);
  ASSERT_TRUE(options_or.HasValue()) << options_or.Error().Message();

  auto model_or =
      litert::CompiledModel::Create(*env_or, bundle.model_path, *options_or);
  ASSERT_TRUE(model_or.HasValue()) << model_or.Error().Message();
  litert::CompiledModel compiled_model = std::move(*model_or);

  auto in_names_or =
      compiled_model.GetSignatureInputNames(kCompiledModelDecodeSig);
  auto out_names_or =
      compiled_model.GetSignatureOutputNames(kCompiledModelDecodeSig);
  auto in_bufs_or = compiled_model.CreateInputBuffers(kCompiledModelDecodeSig);
  auto out_bufs_or =
      compiled_model.CreateOutputBuffers(kCompiledModelDecodeSig);
  ASSERT_TRUE(in_names_or.HasValue()) << in_names_or.Error().Message();
  ASSERT_TRUE(out_names_or.HasValue()) << out_names_or.Error().Message();
  ASSERT_TRUE(in_bufs_or.HasValue()) << in_bufs_or.Error().Message();
  ASSERT_TRUE(out_bufs_or.HasValue()) << out_bufs_or.Error().Message();

  std::vector<std::vector<int32_t>> cur_states(
      kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
  std::vector<std::vector<int32_t>> ref_states = cur_states;
  const std::vector<float> z(kDefaultLatent, 0.25f);

  // Step 0: healthy expert 0 succeeds and matches reference.
  std::vector<std::vector<float>> good_logits(
      kG, std::vector<float>(kDefaultExperts, -5.0f));
  good_logits[0][0] = 10.0f;
  std::vector<float> got_z;
  std::vector<std::vector<int32_t>> next_states;
  auto ok_res = RunCompiledModelDecodeStep(
      compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or, z,
      good_logits, cur_states, &got_z, &next_states);
  ASSERT_TRUE(ok_res.HasValue()) << ok_res.Error().Message();
  std::vector<float> ref_z;
  RunResidualChainReference(bundle.groups, kDefaultWindow, good_logits, z,
                            &ref_states, &ref_z);
  ExpectClose(got_z, ref_z);
  cur_states = std::move(next_states);

  // Step 1: selecting corrupt expert 11 fails CompiledModel::Run.
  std::vector<std::vector<float>> bad_logits(
      kG, std::vector<float>(kDefaultExperts, -5.0f));
  bad_logits[0][kCorruptExpert] = 10.0f;
  auto fail_res = RunCompiledModelDecodeStep(
      compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or, z,
      bad_logits, cur_states, &got_z, &next_states);
  EXPECT_FALSE(fail_res.HasValue());

  // Step 2: later runs stay failed without launching (sticky error, I9).
  auto sticky_res = RunCompiledModelDecodeStep(
      compiled_model, *in_names_or, *out_names_or, *in_bufs_or, *out_bufs_or, z,
      good_logits, cur_states, &got_z, &next_states);
  EXPECT_FALSE(sticky_res.HasValue());
}

// The device ready table changes no output: the same run with the switch
// off, at its default (on), and on. Every other step brings an expert that
// no window held; the steps between keep the windows, and find the record of
// the step before on the device ring.
TEST_F(MoeStreamDispatchTest, VramReadyTableIsBitIdentical) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 16;
  auto groups = CreateBanksOnDisk("ready_table", kG, kDefaultExperts,
                                  kDefaultWindow, kDefaultLatent, kDefaultFfw,
                                  /*seed_base=*/1717);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();
  ASSERT_LE(kDefaultWindow + kSteps / 2, kDefaultExperts);

  struct Run {
    std::vector<std::vector<float>> z_out;                  // of each step
    std::vector<std::vector<std::vector<int32_t>>> states;  // after each step
    bool switch_on = false;
    bool device_ring = false;
    bool has_table = false;
    MoeStreamMetricsSnapshot totals;
  };
  // One run of kSteps steps with the switch set to `value` (null: not set)
  // while the session and the engine are created.
  const auto run_steps = [&](const char* value, Run* run) {
    ScopedEnv env(kMoeStreamEnvVramReadyTable, value);
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    auto session = GetMoeStreamSessionForTest(rig.device);
    ASSERT_NE(session, nullptr);
    run->switch_on = session->debug_options().vram_ready_table;

    // The initial windows reach the device rings before the first step.
    std::vector<std::vector<int32_t>> initial_states;
    for (const GroupModelSpec& group : groups) {
      initial_states.push_back(group.initial_ids);
    }
    ASSERT_TRUE(WaitForDeviceWindows(session.get(), groups, initial_states,
                                     kDefaultWindow));

    std::vector<std::vector<int32_t>> ref_states(
        kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
    for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);
    SyntheticRandom rng(1717);
    for (int step = 0; step < kSteps; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      std::vector<float> z(kDefaultLatent);
      for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
      rig.Upload(rig.z_in, z);
      std::vector<std::vector<float>> logits(
          kG, std::vector<float>(kDefaultExperts, -5.0f));
      for (int g = 0; g < kG; ++g) {
        if (step % 2 == 0) {
          // An expert that no window held.
          logits[g][kDefaultWindow + step / 2] = 10.0f;
        } else {
          // The expert that the slot of this step holds: the window stays.
          logits[g][ref_states[g][step % kDefaultWindow]] = 10.0f;
        }
        rig.Upload(rig.logits[g], logits[g]);
      }
      const std::vector<std::vector<int32_t>> states_before = ref_states;
      ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);

      std::vector<float> ref_z;
      RunChainReference(groups, kDefaultWindow, logits, z, &ref_states, &ref_z);
      run->z_out.push_back(rig.Download<float>(rig.z_out));
      ExpectClose(run->z_out.back(), ref_z);
      run->states.emplace_back();
      for (int g = 0; g < kG; ++g) {
        run->states.back().push_back(rig.Download<int32_t>(rig.state[g]));
        ASSERT_EQ(run->states.back().back(), ref_states[g]);
        if (step % 2 == 1) {
          // The window stayed.
          for (int32_t k = 0; k < kDefaultWindow; ++k) {
            ASSERT_EQ(ref_states[g][k], states_before[g][k]);
          }
        }
      }
      // The new records reach the device rings before the next step.
      ASSERT_TRUE(WaitForDeviceWindows(session.get(), groups, ref_states,
                                       kDefaultWindow));
    }
    auto handle = session->FindGroup(groups[0].external_buffer_id);
    ASSERT_TRUE(handle.HasValue());
    run->device_ring = handle->has_device_ring();
    run->has_table = handle->device_ready() != nullptr;
    run->totals = session->SnapshotMetrics();
    EXPECT_EQ(run->totals.errors, 0);
    EXPECT_TRUE(session->CheckStatus().HasValue());
  };

  Run off;
  Run by_default;
  Run on;
  ASSERT_NO_FATAL_FAILURE(run_steps("0", &off));
  ASSERT_NO_FATAL_FAILURE(run_steps(nullptr, &by_default));
  ASSERT_NO_FATAL_FAILURE(run_steps("1", &on));

  // The switch is on unless the environment says 0, and the groups of a run
  // have the table if it is on and they have device rings.
  EXPECT_FALSE(off.switch_on);
  EXPECT_TRUE(by_default.switch_on);
  EXPECT_TRUE(on.switch_on);
  EXPECT_FALSE(off.has_table);
  EXPECT_EQ(by_default.has_table, by_default.device_ring);
  EXPECT_EQ(on.has_table, on.device_ring);
  // The same reads and the same doorbells: one per group for every step
  // that brought an expert.
  constexpr int64_t kNewExperts = int64_t{kG} * (kSteps / 2);
  for (const Run* run : {&off, &by_default, &on}) {
    SCOPED_TRACE(run == &off ? "0" : run == &on ? "1" : "unset");
    EXPECT_EQ(run->totals.reads,
              int64_t{kG} * kDefaultWindow + kNewExperts);
    EXPECT_EQ(run->totals.doorbells, kNewExperts);
  }

  // The outputs and the states are the same, byte for byte.
  ASSERT_EQ(off.z_out.size(), static_cast<size_t>(kSteps));
  for (const Run* run : {&by_default, &on}) {
    SCOPED_TRACE(run == &on ? "1" : "unset");
    ASSERT_EQ(run->z_out.size(), off.z_out.size());
    for (size_t step = 0; step < off.z_out.size(); ++step) {
      ASSERT_EQ(off.z_out[step].size(), run->z_out[step].size());
      EXPECT_EQ(std::memcmp(off.z_out[step].data(), run->z_out[step].data(),
                            off.z_out[step].size() * sizeof(float)),
                0)
          << "step " << step;
      EXPECT_EQ(off.states[step], run->states[step]) << "step " << step;
    }
  }
}

// End-to-end compiled engine with format-2 ("odml.expert_records.v2") banks
// produces byte-identical outputs to format-1 banks of the exact same experts,
// both with device rings and under host_ring_only.
TEST_F(MoeStreamDispatchTest, ExpertRecordsV2IsBitIdenticalToV1) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 12;
  auto v1_groups = CreateBanksOnDisk(
      "v1_cmp", kG, kDefaultExperts, kDefaultWindow, kDefaultLatent,
      kDefaultFfw, /*seed_base=*/2026);
  auto v2_groups = CreateBanksOnDisk(
      "v2_cmp", kG, kDefaultExperts, kDefaultWindow, kDefaultLatent,
      kDefaultFfw, /*seed_base=*/2026, /*corrupt_expert=*/-1,
      /*truncate_bytes=*/0, /*record_alignment=*/4096,
      ::weight_loader::streaming::kExpertRecordFormatV2);
  ASSERT_TRUE(v2_groups[0].layout.resident_scales());

  auto v1_engine = BuildMultiGroupEngine(v1_groups, kDefaultWindow);
  ASSERT_TRUE(v1_engine.HasValue()) << v1_engine.Error().Message();
  auto v2_engine = BuildMultiGroupEngine(v2_groups, kDefaultWindow);
  ASSERT_TRUE(v2_engine.HasValue()) << v2_engine.Error().Message();

  auto run_engine = [&](const BuiltWindowedEngine& engine,
                        const std::vector<GroupModelSpec>& groups,
                        bool host_ring_only,
                        std::vector<std::vector<float>>* z_outs,
                        std::vector<std::vector<std::vector<int32_t>>>* st) {
    ScopedEnv hro("LITERT_NVIDIA_MOE_STREAM_HOST_RING_ONLY",
                  host_ring_only ? "1" : "0");
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, engine, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    auto session = GetMoeStreamSessionForTest(rig.device);
    ASSERT_NE(session, nullptr);
    auto handle = session->FindGroup(groups[0].external_buffer_id);
    ASSERT_TRUE(handle.HasValue());
    EXPECT_EQ(handle->has_device_ring(), !host_ring_only);
    if (groups[0].layout.resident_scales()) {
      ASSERT_NE(handle->resident_scales(), nullptr);
      EXPECT_EQ(handle->scale_entry_bytes(),
                groups[0].layout.scale_entry_bytes());
    } else {
      EXPECT_EQ(handle->resident_scales(), nullptr);
    }

    std::vector<std::vector<int32_t>> ref_states(
        kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
    for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);
    SyntheticRandom rng(2026);
    for (int step = 0; step < kSteps; ++step) {
      std::vector<float> z(kDefaultLatent);
      for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
      rig.Upload(rig.z_in, z);
      std::vector<std::vector<float>> logits(
          kG, std::vector<float>(kDefaultExperts, -5.0f));
      for (int g = 0; g < kG; ++g) {
        logits[g][kDefaultWindow + step] = 10.0f;
        rig.Upload(rig.logits[g], logits[g]);
      }
      ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
      std::vector<float> ref_z;
      RunChainReference(v1_groups, kDefaultWindow, logits, z, &ref_states,
                        &ref_z);
      z_outs->push_back(rig.Download<float>(rig.z_out));
      ExpectClose(z_outs->back(), ref_z);
      st->emplace_back();
      for (int g = 0; g < kG; ++g) {
        st->back().push_back(rig.Download<int32_t>(rig.state[g]));
        ASSERT_EQ(st->back().back(), ref_states[g]);
      }
    }
    EXPECT_TRUE(session->CheckStatus().HasValue());
  };

  for (bool host_ring_only : {false, true}) {
    SCOPED_TRACE(host_ring_only ? "host_ring_only" : "device_ring");
    std::vector<std::vector<float>> v1_z, v2_z;
    std::vector<std::vector<std::vector<int32_t>>> v1_st, v2_st;
    ASSERT_NO_FATAL_FAILURE(
        run_engine(*v1_engine, v1_groups, host_ring_only, &v1_z, &v1_st));
    ASSERT_NO_FATAL_FAILURE(
        run_engine(*v2_engine, v2_groups, host_ring_only, &v2_z, &v2_st));
    ASSERT_EQ(v1_z.size(), static_cast<size_t>(kSteps));
    ASSERT_EQ(v2_z.size(), v1_z.size());
    for (size_t step = 0; step < v1_z.size(); ++step) {
      EXPECT_EQ(std::memcmp(v1_z[step].data(), v2_z[step].data(),
                            v1_z[step].size() * sizeof(float)),
                0)
          << "step " << step;
      EXPECT_EQ(v1_st[step], v2_st[step]) << "step " << step;
    }
  }

  // A corrupted binary16 scale in region 0 of a v2 bank fails during engine
  // creation/bind (before any invoke) unless SKIP_SCALE_CHECK=1.
  auto bad_v2 = CreateBanksOnDisk(
      "v2_bad_scale", /*num_groups=*/1, kDefaultExperts, kDefaultWindow,
      kDefaultLatent, kDefaultFfw, /*seed_base=*/2027, /*corrupt_expert=*/5,
      /*truncate_bytes=*/0, /*record_alignment=*/4096,
      ::weight_loader::streaming::kExpertRecordFormatV2);
  auto bad_engine = BuildMultiGroupEngine(bad_v2, kDefaultWindow);
  ASSERT_TRUE(bad_engine.HasValue()) << bad_engine.Error().Message();
  {
    ScopedEnv skip(kMoeStreamEnvSkipScaleCheck, "0");
    auto opts = MakeDispatchOptions(bad_v2);
    DispatchRig rig;
    EXPECT_NE(InitRig(&rig, *bad_engine, bad_v2, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
  }
  {
    ScopedEnv skip(kMoeStreamEnvSkipScaleCheck, "1");
    auto opts = MakeDispatchOptions(bad_v2);
    DispatchRig rig;
    EXPECT_EQ(InitRig(&rig, *bad_engine, bad_v2, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
  }
}

// Host-RAM and GPU-VRAM LRU victim caches produce byte-identical outputs to
// the floor (0/0), report all 19 metrics, and record both host and VRAM victim
// hits on a reselecting sequence.
TEST_F(MoeStreamDispatchTest, VictimCachesAreBitIdenticalAndReportMetrics) {
  constexpr int32_t kG = 2;
  constexpr int32_t kSteps = 12;
  auto groups = CreateBanksOnDisk(
      "victim_cmp", kG, kDefaultExperts, kDefaultWindow, kDefaultLatent,
      kDefaultFfw, /*seed_base=*/2042);
  auto engine_or = BuildMultiGroupEngine(groups, kDefaultWindow);
  ASSERT_TRUE(engine_or.HasValue()) << engine_or.Error().Message();

  struct Run {
    std::vector<std::vector<float>> z_out;
    std::vector<std::vector<std::vector<int32_t>>> states;
    MetricsMap metrics;
    bool has_device_ring = false;
  };
  const auto run_seq = [&](const char* victim_val, Run* run) {
    ScopedEnv env_host(kMoeStreamEnvHostVictimSlots, victim_val);
    ScopedEnv env_dev(kMoeStreamEnvDeviceVictimSlots, victim_val);
    auto opts = MakeDispatchOptions(groups);
    DispatchRig rig;
    ASSERT_EQ(InitRig(&rig, *engine_or, groups, kDefaultWindow, opts->options),
              kLiteRtStatusOk);
    auto session = GetMoeStreamSessionForTest(rig.device);
    ASSERT_NE(session, nullptr);
    auto handle0 = session->FindGroup(groups[0].external_buffer_id);
    ASSERT_TRUE(handle0.HasValue());
    run->has_device_ring = handle0->has_device_ring();

    // Wait for initial windows to finish promoting to VRAM before starting
    // metrics collection.
    const auto wait_promotions = [&](int64_t expected_total) {
      if (!run->has_device_ring) return true;
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (std::chrono::steady_clock::now() < deadline) {
        const MoeStreamMetricsSnapshot s = session->SnapshotMetrics();
        if (s.h2d_copies + s.victim_vram_hits >= expected_total) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      return false;
    };
    int64_t expected_promos = int64_t{kG} * kDefaultWindow;
    ASSERT_TRUE(wait_promotions(expected_promos));

    std::vector<std::vector<int32_t>> ref_states(
        kG, std::vector<int32_t>(kDefaultWindow + 1, 0));
    for (int g = 0; g < kG; ++g) rig.Upload(rig.state[g], ref_states[g]);

    ASSERT_EQ(interface_->start_metrics_collection(rig.inv, 1),
              kLiteRtStatusOk);
    SyntheticRandom rng(2042);
    // Cycle {4,5,6,7} -> {0,1,2,3} -> {4,5,6,7}: the last 8 steps reselect
    // recently evicted experts that fit inside 4-slot victim caches.
    const int32_t targets[kSteps] = {4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    for (int step = 0; step < kSteps; ++step) {
      std::vector<float> z(kDefaultLatent);
      for (float& v : z) v = rng.NextFloat(-0.5f, 0.5f);
      rig.Upload(rig.z_in, z);
      std::vector<std::vector<float>> logits(
          kG, std::vector<float>(kDefaultExperts, -5.0f));
      for (int g = 0; g < kG; ++g) {
        logits[g][targets[step]] = 10.0f;
        rig.Upload(rig.logits[g], logits[g]);
      }
      ASSERT_EQ(interface_->invoke(rig.inv), kLiteRtStatusOk);
      expected_promos += kG;
      ASSERT_TRUE(wait_promotions(expected_promos)) << "step " << step;

      std::vector<float> ref_z;
      RunChainReference(groups, kDefaultWindow, logits, z, &ref_states, &ref_z);
      run->z_out.push_back(rig.Download<float>(rig.z_out));
      ExpectClose(run->z_out.back(), ref_z);
      run->states.emplace_back();
      for (int g = 0; g < kG; ++g) {
        run->states.back().push_back(rig.Download<int32_t>(rig.state[g]));
        ASSERT_EQ(run->states.back().back(), ref_states[g]);
      }
    }
    run->metrics = StopAndReadMetrics(interface_, rig.inv);
    EXPECT_TRUE(session->CheckStatus().HasValue());
  };

  Run floor_run;
  Run victim_run;
  ASSERT_NO_FATAL_FAILURE(run_seq("0", &floor_run));
  ASSERT_NO_FATAL_FAILURE(run_seq("4", &victim_run));

  // All 19 metrics reported in both runs.
  EXPECT_EQ(kNumStreamMetrics, 19);
  for (const Run* run : {&floor_run, &victim_run}) {
    EXPECT_EQ(run->metrics.count, kNumStreamMetrics);
    for (int i = 0; i < kNumStreamMetrics; ++i) {
      EXPECT_EQ(run->metrics.values.count(kStreamMetricNames[i]), 1u)
          << "Missing metric: " << kStreamMetricNames[i];
    }
    EXPECT_EQ(run->metrics.values.at("moe_stream_errors"), 0);
  }
  EXPECT_EQ(floor_run.metrics.values.at("moe_stream_victim_host_hits"), 0);
  EXPECT_EQ(floor_run.metrics.values.at("moe_stream_victim_vram_hits"), 0);
  EXPECT_GT(victim_run.metrics.values.at("moe_stream_victim_host_hits"), 0);
  if (victim_run.has_device_ring) {
    EXPECT_GT(victim_run.metrics.values.at("moe_stream_victim_vram_hits"), 0);
    EXPECT_LT(victim_run.metrics.values.at("moe_stream_h2d_copies"),
              floor_run.metrics.values.at("moe_stream_h2d_copies"));
  }
  EXPECT_LT(victim_run.metrics.values.at("moe_stream_reads"),
            floor_run.metrics.values.at("moe_stream_reads"));

  // Byte-identical outputs and states across all 12 steps.
  ASSERT_EQ(floor_run.z_out.size(), static_cast<size_t>(kSteps));
  ASSERT_EQ(victim_run.z_out.size(), floor_run.z_out.size());
  for (size_t step = 0; step < floor_run.z_out.size(); ++step) {
    ASSERT_EQ(floor_run.z_out[step].size(), victim_run.z_out[step].size());
    EXPECT_EQ(std::memcmp(floor_run.z_out[step].data(),
                          victim_run.z_out[step].data(),
                          floor_run.z_out[step].size() * sizeof(float)),
              0)
        << "step " << step;
    EXPECT_EQ(floor_run.states[step], victim_run.states[step])
        << "step " << step;
  }
}

// --- Streamed LUT MoE end-to-end dispatch tests (Phase C6 / G-C6) ------------

namespace ws = ::weight_loader::streaming;

uint64_t SplitMix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Fills one synthetic LUT MoE bank with valid block scales and optional
// per-tensor scales. Uses 64-bit word fills so multi-GiB banks build quickly.
void FillLutBankBuffer(const ws::LutMoeRecordLayout& layout, uint64_t seed,
                       std::vector<uint8_t>* out) {
  out->assign(layout.bank_bytes(), 0);
  uint8_t* bank = out->data();
  ws::SerializeLutMoeBankHeader(layout, bank);
  uint64_t rng = seed ^ 0x243f6a8885a308d3ull;
  if (layout.has_tensor_scales()) {
    std::vector<float> scales(2 * layout.num_experts);
    for (uint32_t i = 0; i < scales.size(); ++i) {
      scales[i] = 0.25f + static_cast<float>(SplitMix64(&rng) & 15u) * 0.0625f;
    }
    std::memcpy(bank + layout.tensor_scales_offset, scales.data(),
                scales.size() * sizeof(float));
  }
  const bool ue8m0 = layout.scale_format == ws::kLutMoeScaleFormatUe8m0;
  auto fill_codes = [&](uint8_t* dst, uint64_t bytes, uint64_t* s) {
    uint64_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
      const uint64_t v = SplitMix64(s);
      std::memcpy(dst + i, &v, 8);
    }
    for (; i < bytes; ++i) {
      dst[i] = static_cast<uint8_t>(SplitMix64(s) & 0xffu);
    }
  };
  auto fill_scales = [&](uint8_t* dst, uint64_t bytes, uint64_t* s) {
    // UE8M0: bytes in [120, 127] (0x78..0x7f, valid powers of two in BF16).
    // E4M3: bytes in [0x20, 0x3f] (valid positive normals, never NaN 0x7f).
    const uint64_t mask = ue8m0 ? 0x0707070707070707ull : 0x1f1f1f1f1f1f1f1full;
    const uint64_t base = ue8m0 ? 0x7878787878787878ull : 0x2020202020202020ull;
    uint64_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
      const uint64_t v = base + (SplitMix64(s) & mask);
      std::memcpy(dst + i, &v, 8);
    }
    for (; i < bytes; ++i) {
      dst[i] = static_cast<uint8_t>((base & 0xffu) +
                                    (SplitMix64(s) & (mask & 0xffu)));
    }
  };
  for (uint32_t e = 0; e < layout.num_experts; ++e) {
    uint8_t* rec = bank + layout.record_offset(e);
    uint64_t erng = seed ^ (uint64_t{e + 1} * 0x9e3779b97f4a7c15ull);
    fill_codes(rec + layout.up_codes_offset, layout.up_codes_bytes(), &erng);
    fill_codes(rec + layout.down_codes_offset, layout.down_codes_bytes(),
               &erng);
    fill_scales(rec + layout.up_scales_offset, layout.up_scales_bytes(), &erng);
    fill_scales(rec + layout.down_scales_offset, layout.down_scales_bytes(),
                &erng);
  }
}

struct LutBankSpec {
  uint32_t external_buffer_id = 0;
  std::string group_name;
  std::string file_path;
  ws::LutMoeRecordLayout layout;
  // Populated for resident engine builds or small banks; empty for multi-GiB
  // scale-test banks that stream strictly from disk.
  std::vector<uint8_t> bytes;
};

struct BuiltLutEngine {
  std::vector<uint8_t> bytecode;
  int num_inputs = 0;
  int num_outputs = 0;
};

// Builds an L-layer chained odml.lut_moe TensorRT-RTX engine:
//   inputs:  x [rows, D], ids_0 [rows, K], w_0 [rows, K], ...,
//            ids_{L-1} [rows, K], w_{L-1} [rows, K]
//   outputs: y [rows, D]
// `streamed == true` leaves the bank tensors unmapped and registers them in
// ScopedTensorRtWeightStreamSources; `streamed == false` binds inline bytes.
Expected<BuiltLutEngine> BuildLutMoeChainEngine(
    const std::vector<LutBankSpec>& layers, int32_t rows, int32_t top_k,
    bool streamed, const char* fn_name = "decode") {
  ScopedEnv fp32("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
  ScopedEnv lut_on("LITERT_NVIDIA_TENSORRT_LUT_MOE", "1");

  LiteRtModelT model;
  LiteRtSubgraphT& sg = model.EmplaceSubgraph();
  auto make_tensor = [&](const std::string& name, LiteRtElementType type,
                         std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
    LiteRtTensorT& t = sg.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, dims));
    return t;
  };

  const int32_t D = static_cast<int32_t>(layers[0].layout.model_dim);
  auto& x_in = make_tensor("x_in", kLiteRtElementTypeFloat32, {rows, D});
  sg.Inputs().push_back(&x_in);

  WindowedMoeStreamSourceMap sources;
  LiteRtTensorT* cur = &x_in;
  for (size_t l = 0; l < layers.size(); ++l) {
    const auto& spec = layers[l];
    auto& ids = make_tensor("ids_" + std::to_string(l),
                            kLiteRtElementTypeInt32, {rows, top_k});
    auto& w = make_tensor("w_" + std::to_string(l), kLiteRtElementTypeFloat32,
                          {rows, top_k});
    sg.Inputs().push_back(&ids);
    sg.Inputs().push_back(&w);

    auto& bank = make_tensor(
        "lut_bank_" + std::to_string(l), kLiteRtElementTypeUInt8,
        {static_cast<int32_t>(spec.layout.num_experts),
         static_cast<int32_t>(spec.layout.record_stride)});
    if (streamed) {
      SetWeightsFromUnownedBuffer(bank.Weights(), ::litert::BufferRef<uint8_t>());
      const int32_t buf_id = static_cast<int32_t>(bank.Weights().GetBufferId());
      sources[buf_id] = WindowedMoeStreamSourceEntry{
          spec.external_buffer_id, buf_id, spec.layout.bank_bytes(),
          ws::kLutMoeRecordsPackingV1};
    } else {
      SetWeightsFromUnownedBuffer(
          bank.Weights(),
          ::litert::BufferRef<uint8_t>(spec.bytes.data(), spec.bytes.size()));
    }

    auto& out = make_tensor(
        l + 1 == layers.size() ? "y_out" : ("h_" + std::to_string(l)),
        kLiteRtElementTypeFloat32, {rows, D});
    LiteRtOpT& op = sg.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflCustom);
    op.SetCustomCode(ws::kLutMoeOp);
    const std::vector<uint8_t> attrs = ws::SerializeLutMoe({spec.layout, top_k});
    op.SetCustomOptions(attrs.data(), attrs.size());
    ::litert::internal::AttachInput(cur, op);
    ::litert::internal::AttachInput(&ids, op);
    ::litert::internal::AttachInput(&w, op);
    ::litert::internal::AttachInput(&bank, op);
    ::litert::internal::AttachOutput(&out, op);
    cur = &out;
  }
  sg.Outputs().push_back(cur);

  ScopedTensorRtWeightStreamSources scope(streamed ? &sources : nullptr);
  const LiteRtCompilerContext* compiler_ctx = LrtGetCompilerContext();
  litert::compiler::Subgraph subgraph_view(compiler_ctx, &sg);
  LITERT_ASSIGN_OR_RETURN(auto built, BuildTensorRtEngine(subgraph_view));
  LITERT_ASSIGN_OR_RETURN(
      auto packed,
      PackTensorRtBytecode(fn_name, built.input_names, built.output_names,
                           built.engine.data(), built.engine.size()));
  BuiltLutEngine result;
  result.bytecode = std::move(packed);
  result.num_inputs = static_cast<int>(built.input_names.size());
  result.num_outputs = static_cast<int>(built.output_names.size());
  return result;
}

struct LutStepInput {
  std::vector<float> x;
  std::vector<std::vector<int32_t>> ids;    // [layers][rows * top_k]
  std::vector<std::vector<float>> weights;  // [layers][rows * top_k]
};

std::vector<float> MakeActivationVec(int rows, int dim, uint64_t seed) {
  std::vector<float> x(static_cast<size_t>(rows) * dim);
  uint64_t s = seed;
  for (float& v : x) {
    v = static_cast<float>(static_cast<int32_t>(SplitMix64(&s) % 33u) - 16) *
        0.0625f;
  }
  return x;
}

// Generates `top_k` distinct experts in [0, experts) for each row.
void MakeDistinctRoutes(int rows, int top_k, int experts, uint64_t seed,
                        std::vector<int32_t>* ids,
                        std::vector<float>* weights) {
  ids->resize(static_cast<size_t>(rows) * top_k);
  weights->resize(static_cast<size_t>(rows) * top_k);
  uint64_t s = seed;
  for (int r = 0; r < rows; ++r) {
    std::vector<int32_t> picked;
    picked.reserve(top_k);
    while (static_cast<int>(picked.size()) < top_k) {
      const int32_t cand = static_cast<int32_t>(SplitMix64(&s) % experts);
      if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
        picked.push_back(cand);
      }
    }
    for (int j = 0; j < top_k; ++j) {
      (*ids)[r * top_k + j] = picked[j];
      (*weights)[r * top_k + j] =
          (0.125f + 0.0625f * static_cast<float>(j % 4)) /
          static_cast<float>(top_k);
    }
  }
}

class LutMoeStreamDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
    ASSERT_GT(count, 0);
    LiteRtInterface raw = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw);
    ASSERT_NE(interface_, nullptr);
    runtime_ = MakeRuntimeContext();
  }

  void TearDown() override {
    for (const std::string& p : temp_files_) {
      std::remove(p.c_str());
    }
  }

  // Warms a write-once pinned host tier, then runs 32 decode steps that miss
  // the device tier and compares each with the resident engine, bit for bit.
  // `metrics` gets the counters of those 32 steps. `name` names the banks.
  void RunSteadyStatePinnedDecode(const char* name, MetricsMap* metrics);

  std::vector<LutBankSpec> CreateLutBanksOnDisk(
      const std::string& tag, int layers, const ws::LutMoeRecordLayout& layout,
      uint64_t seed_base, int corrupt_layer = -1, int corrupt_expert = -1) {
    std::vector<LutBankSpec> out;
    out.reserve(layers);
    for (int l = 0; l < layers; ++l) {
      LutBankSpec spec;
      spec.external_buffer_id = 300u + static_cast<uint32_t>(l);
      spec.group_name = "lut_" + tag + "_l" + std::to_string(l);
      spec.file_path =
          ::testing::TempDir() + "/lut_dispatch_" + spec.group_name + ".bin";
      temp_files_.push_back(spec.file_path);
      spec.layout = layout;
      FillLutBankBuffer(layout, seed_base + static_cast<uint64_t>(l) * 1009u,
                        &spec.bytes);
      if (l == corrupt_layer && corrupt_expert >= 0) {
        // Inject invalid block scale code (E4M3 NaN 0x7f or UE8M0 0xff).
        const uint8_t bad_code =
            layout.scale_format == ws::kLutMoeScaleFormatUe8m0 ? 0xffu : 0x7fu;
        spec.bytes[layout.record_offset(corrupt_expert) +
                   layout.up_scales_offset] = bad_code;
      }
      EXPECT_TRUE(
          WriteBytesToFile(spec.file_path, spec.bytes.data(), spec.bytes.size()));
      out.push_back(std::move(spec));
    }
    return out;
  }

  struct OptionsHolder {
    LiteRtOptions options = nullptr;
    std::vector<LiteRtWeightStreamSource> entries;
    std::vector<std::string> owned_packings;
    std::vector<std::string> owned_names;
    std::vector<std::string> owned_paths;
    LiteRtWeightStreamSources table{};
    ~OptionsHolder() {
      if (options != nullptr) LiteRtDestroyOptions(options);
    }
  };

  struct RawSourceEntry {
    uint32_t external_buffer_id = 0;
    std::string packing;
    std::string group_name;
    std::string file_path;
    uint64_t length = 0;
  };

  std::unique_ptr<OptionsHolder> MakeOptions(
      const std::vector<RawSourceEntry>& sources,
      const LrtWeightStreamingOptions* ws_opts = nullptr) {
    auto holder = std::make_unique<OptionsHolder>();
    EXPECT_EQ(LiteRtCreateOptions(&holder->options), kLiteRtStatusOk);
    if (ws_opts != nullptr) {
      const char* id = nullptr;
      void* payload = nullptr;
      void (*deleter)(void*) = nullptr;
      EXPECT_EQ(LrtGetOpaqueWeightStreamingOptionsData(ws_opts, &id, &payload,
                                                       &deleter),
                kLiteRtStatusOk);
      LiteRtOpaqueOptions node = nullptr;
      EXPECT_EQ(LiteRtCreateOpaqueOptions(id, payload, deleter, &node),
                kLiteRtStatusOk);
      EXPECT_EQ(LiteRtAddOpaqueOptions(holder->options, node), kLiteRtStatusOk);
    }
    if (!sources.empty()) {
      holder->entries.resize(sources.size());
      holder->owned_packings.reserve(sources.size());
      holder->owned_names.reserve(sources.size());
      holder->owned_paths.reserve(sources.size());
      for (size_t i = 0; i < sources.size(); ++i) {
        holder->owned_packings.push_back(sources[i].packing);
        holder->owned_names.push_back(sources[i].group_name);
        holder->owned_paths.push_back(sources[i].file_path);
        LiteRtWeightStreamSource& s = holder->entries[i];
        s.abi_header = {sizeof(LiteRtWeightStreamSource),
                        LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                        LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
        s.external_buffer_id = sources[i].external_buffer_id;
        s.model_buffer_id = -1;
        s.packing = holder->owned_packings[i].c_str();
        s.group_name = holder->owned_names[i].c_str();
        s.group_offset = 0;
        s.length = sources[i].length;
        s.fd = -1;
        s.flags = LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED;
        s.os_file_handle = nullptr;
        s.path = holder->owned_paths[i].c_str();
        s.file_offset = 0;
      }
      holder->table.abi_header = {sizeof(LiteRtWeightStreamSources),
                                  LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR,
                                  LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR, 0};
      holder->table.num_sources = static_cast<uint32_t>(holder->entries.size());
      holder->table.source_struct_size = sizeof(LiteRtWeightStreamSource);
      holder->table.sources = holder->entries.data();
      LiteRtOpaqueOptions node = nullptr;
      EXPECT_EQ(LiteRtCreateOpaqueOptions(
                    LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID, &holder->table,
                    [](void*) {}, &node),
                kLiteRtStatusOk);
      EXPECT_EQ(LiteRtAddOpaqueOptions(holder->options, node), kLiteRtStatusOk);
    }
    return holder;
  }

  std::unique_ptr<OptionsHolder> MakeLutOptions(
      const std::vector<LutBankSpec>& layers,
      const LrtWeightStreamingOptions* ws_opts = nullptr) {
    std::vector<RawSourceEntry> raw;
    raw.reserve(layers.size());
    for (const auto& l : layers) {
      raw.push_back({l.external_buffer_id, ws::kLutMoeRecordsPackingV1,
                     l.group_name, l.file_path, l.layout.bank_bytes()});
    }
    return MakeOptions(raw, ws_opts);
  }

  struct LutContext {
    const LiteRtDispatchInterface_V1* iface = nullptr;
    LiteRtDispatchDeviceContext device = nullptr;
    LiteRtDispatchInvocationContext inv = nullptr;
    int layers = 0;
    int rows = 0;
    int top_k = 0;
    int model_dim = 0;
    TestBuffer* x_buf = nullptr;
    std::vector<TestBuffer*> ids_bufs;
    std::vector<TestBuffer*> w_bufs;
    TestBuffer* y_buf = nullptr;
    std::deque<TestBuffer> owned_bufs;

    ~LutContext() { Destroy(); }

    void Destroy() {
      if (inv != nullptr) {
        EXPECT_EQ(iface->invocation_context_destroy(inv), kLiteRtStatusOk);
        inv = nullptr;
      }
      for (auto& b : owned_bufs) {
        if (b.handle != 0 && device != nullptr) {
          EXPECT_EQ(iface->unregister_tensor_buffer(device, b.handle),
                    kLiteRtStatusOk);
          b.handle = 0;
        }
        if (b.device_ptr != nullptr) {
          static_cast<void>(cudaFree(b.device_ptr));
          b.device_ptr = nullptr;
        }
      }
      owned_bufs.clear();
    }

    TestBuffer* AddBuf(LiteRtElementType type,
                       std::initializer_list<int32_t> dims) {
      TestBuffer b;
      b.type.element_type = type;
      b.type.layout.rank = dims.size();
      std::copy(dims.begin(), dims.end(), b.type.layout.dimensions);
      auto bytes_or = litert::internal::GetNumPackedBytes(b.type);
      EXPECT_TRUE(bytes_or.HasValue());
      b.bytes = bytes_or ? *bytes_or : 0;
      EXPECT_EQ(cudaMalloc(&b.device_ptr, std::max<size_t>(b.bytes, 1)),
                cudaSuccess);
      owned_bufs.push_back(b);
      TestBuffer* ptr = &owned_bufs.back();
      EXPECT_EQ(
          iface->register_tensor_buffer(device, ptr->buffer(), &ptr->handle),
          kLiteRtStatusOk);
      return ptr;
    }

    LiteRtStatus Attach(LiteRtRuntimeContext* rt,
                        const LiteRtDispatchInterface_V1* dispatch_iface,
                        LiteRtDispatchDeviceContext dev,
                        const BuiltLutEngine& eng, const char* fn_name,
                        int num_layers, int num_rows, int k, int dim) {
      iface = dispatch_iface;
      device = dev;
      layers = num_layers;
      rows = num_rows;
      top_k = k;
      model_dim = dim;
      LiteRtMemBuffer mem{};
      mem.fd = -1;
      mem.base_addr = eng.bytecode.data();
      mem.size = eng.bytecode.size();
      LiteRtStatus st = iface->invocation_context_create(
          rt, dev, kLiteRtDispatchExecutableTypeMlModel, &mem, fn_name,
          eng.num_inputs, eng.num_outputs, &inv);
      if (st != kLiteRtStatusOk) return st;
      int idx = 0;
      x_buf = AddBuf(kLiteRtElementTypeFloat32, {rows, model_dim});
      st = iface->attach_input(inv, idx++, x_buf->handle);
      if (st != kLiteRtStatusOk) return st;
      ids_bufs.resize(layers);
      w_bufs.resize(layers);
      for (int l = 0; l < layers; ++l) {
        ids_bufs[l] = AddBuf(kLiteRtElementTypeInt32, {rows, top_k});
        st = iface->attach_input(inv, idx++, ids_bufs[l]->handle);
        if (st != kLiteRtStatusOk) return st;
        w_bufs[l] = AddBuf(kLiteRtElementTypeFloat32, {rows, top_k});
        st = iface->attach_input(inv, idx++, w_bufs[l]->handle);
        if (st != kLiteRtStatusOk) return st;
      }
      y_buf = AddBuf(kLiteRtElementTypeFloat32, {rows, model_dim});
      return iface->attach_output(inv, 0, y_buf->handle);
    }

    LiteRtStatus Run(const LutStepInput& in, std::vector<float>* out) {
      EXPECT_EQ(cudaMemcpy(x_buf->device_ptr, in.x.data(), x_buf->bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      for (int l = 0; l < layers; ++l) {
        EXPECT_EQ(cudaMemcpy(ids_bufs[l]->device_ptr, in.ids[l].data(),
                             ids_bufs[l]->bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
        EXPECT_EQ(cudaMemcpy(w_bufs[l]->device_ptr, in.weights[l].data(),
                             w_bufs[l]->bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      const LiteRtStatus st = iface->invoke(inv);
      if (st != kLiteRtStatusOk) return st;
      if (out != nullptr) {
        out->resize(static_cast<size_t>(rows) * model_dim);
        EXPECT_EQ(cudaMemcpy(out->data(), y_buf->device_ptr, y_buf->bytes,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      return kLiteRtStatusOk;
    }
  };

  struct ScopedDevice {
    const LiteRtDispatchInterface_V1* iface = nullptr;
    LiteRtDispatchDeviceContext dev = nullptr;
    ~ScopedDevice() {
      if (dev != nullptr) {
        EXPECT_EQ(iface->device_context_destroy(dev), kLiteRtStatusOk);
      }
    }
  };

  static void DumpLutDispatchDiagnostics(const char* label,
                                         LiteRtDispatchDeviceContext dev,
                                         uint32_t first_ext_id,
                                         const char* phase = nullptr,
                                         int step = -1) {
    if (phase != nullptr) {
      std::fprintf(stderr, "=== [LUT_DISPATCH_DIAG:%s phase=%s step=%d] ===\n",
                   label, phase, step);
    } else if (step >= 0) {
      std::fprintf(stderr, "=== [LUT_DISPATCH_DIAG:%s step=%d] ===\n", label,
                   step);
    } else {
      std::fprintf(stderr, "=== [LUT_DISPATCH_DIAG:%s] ===\n", label);
    }
    if (dev == nullptr) {
      std::fprintf(stderr, "  device_context=nullptr\n");
      std::fflush(stderr);
      return;
    }
    auto session = GetMoeStreamSessionForTest(dev);
    if (session == nullptr) {
      std::fprintf(stderr, "  session=nullptr\n");
      std::fflush(stderr);
      return;
    }
    const auto status = session->CheckStatus();
    std::fprintf(stderr, "  CheckStatus: ok=%d msg=%s\n",
                 status.HasValue() ? 1 : 0,
                 status.HasValue() ? "OK" : status.Error().Message().c_str());

    auto handle_or = session->FindCacheGroup(first_ext_id);
    if (handle_or.HasValue()) {
      const moe_cache::Mailbox* mb = handle_or->host_mailbox();
      const moe_cache::View v = handle_or->view();
      uint32_t mb_count = 0;
      if (mb != nullptr) {
        const uint32_t mb_req = MoeStreamLoadAcquireU32(&mb->request_seq);
        const uint32_t mb_served = MoeStreamLoadAcquireU32(&mb->served_seq);
        mb_count = MoeStreamLoadAcquireU32(&mb->count);
        const uint32_t mb_dev_st = MoeStreamLoadAcquireU32(&mb->device_status);
        const uint32_t mb_host_st = MoeStreamLoadAcquireU32(&mb->host_status);
        const uint32_t mb_hb = MoeStreamLoadAcquireU32(&mb->heartbeat);
        std::fprintf(stderr,
                     "  mailbox: request_seq=%u served_seq=%u count=%u "
                     "device_status=0x%08x(err=%u,slot=%u) "
                     "host_status=0x%08x(err=%u) heartbeat=%u\n",
                     mb_req, mb_served, mb_count, mb_dev_st, mb_dev_st & 0xffu,
                     mb_dev_st >> 8, mb_host_st, mb_host_st & 0xffu, mb_hb);
      }
      moe_cache::Control ctrl{};
      const cudaError_t ctrl_err =
          cudaMemcpy(&ctrl, v.control, sizeof(ctrl), cudaMemcpyDeviceToHost);
      if (ctrl_err == cudaSuccess) {
        std::fprintf(
            stderr,
            "  control: request_seq=%u seq=%u "
            "device_status=0x%08x(err=%u,slot=%u) doorbells=%" PRIu64
            " stalls=%" PRIu64 " stall_ticks=%" PRIu64
            " fill_count=%d inline_count=%d n_filled=%d bank_active=%d\n",
            ctrl.request_seq, ctrl.seq, ctrl.device_status,
            ctrl.device_status & 0xffu, ctrl.device_status >> 8, ctrl.doorbells,
            ctrl.stalls, ctrl.stall_ticks, ctrl.fill_count, ctrl.inline_count,
            ctrl.n_filled, ctrl.bank_active);
      } else {
        std::fprintf(stderr, "  control: cudaMemcpy failed: %s\n",
                     cudaGetErrorString(ctrl_err));
        static_cast<void>(cudaGetLastError());
      }
      std::vector<uint64_t> ready_words(static_cast<size_t>(v.num_slots), 0u);
      const cudaError_t ready_err = cudaMemcpy(
          ready_words.data(), v.ready, ready_words.size() * sizeof(uint64_t),
          cudaMemcpyDeviceToHost);
      if (ready_err != cudaSuccess) {
        std::fprintf(stderr, "  ready: cudaMemcpy failed: %s\n",
                     cudaGetErrorString(ready_err));
        static_cast<void>(cudaGetLastError());
      }
      if (mb != nullptr && mb_count > 0u) {
        const uint32_t show = std::min<uint32_t>(mb_count, 8u);
        for (uint32_t i = 0; i < show; ++i) {
          const moe_cache::Fill f = mb->fills[i];
          uint64_t rw = 0;
          if (ready_err == cudaSuccess && f.slot >= 0 && f.slot < v.num_slots) {
            rw = ready_words[static_cast<size_t>(f.slot)];
          }
          std::fprintf(
              stderr,
              "  mailbox.fill[%u]: key=%d slot=%d expected_ready=0x%016" PRIx64
              " dev_ready=0x%016" PRIx64 "(seq=%u,key=%d,state=%u)\n",
              i, f.key, f.slot, f.ready_word, rw,
              static_cast<unsigned>(rw >> 32), moe_cache::Key(rw),
              static_cast<unsigned>(moe_cache::GetState(rw)));
        }
      } else if (ctrl_err == cudaSuccess && ctrl.fill_count > 0) {
        const int show = std::min<int>(ctrl.fill_count, 8);
        std::vector<moe_cache::Fill> dev_fills(static_cast<size_t>(show));
        if (cudaMemcpy(dev_fills.data(), v.fills,
                       dev_fills.size() * sizeof(moe_cache::Fill),
                       cudaMemcpyDeviceToHost) == cudaSuccess) {
          for (int i = 0; i < show; ++i) {
            const moe_cache::Fill f = dev_fills[static_cast<size_t>(i)];
            uint64_t rw = 0;
            if (ready_err == cudaSuccess && f.slot >= 0 &&
                f.slot < v.num_slots) {
              rw = ready_words[static_cast<size_t>(f.slot)];
            }
            std::fprintf(
                stderr,
                "  dev.fill[%d]: key=%d slot=%d expected_ready=0x%016" PRIx64
                " dev_ready=0x%016" PRIx64 "(seq=%u,key=%d,state=%u)\n",
                i, f.key, f.slot, f.ready_word, rw,
                static_cast<unsigned>(rw >> 32), moe_cache::Key(rw),
                static_cast<unsigned>(moe_cache::GetState(rw)));
          }
        } else {
          static_cast<void>(cudaGetLastError());
        }
      }
    } else {
      std::fprintf(stderr, "  cache_group(ext=%u): not attached (%s)\n",
                   first_ext_id, handle_or.Error().Message().c_str());
    }

    const MoeStreamMetricsSnapshot m = session->SnapshotMetrics();
    std::fprintf(
        stderr,
        "  metrics: hits=%" PRId64 " misses=%" PRId64 " evictions=%" PRId64
        " reads=%" PRId64 " io_wait_us=%" PRId64 " h2d_copies=%" PRId64
        " inline_fills=%" PRId64 " bank_fills=%" PRId64 " doorbells=%" PRId64
        " bypassed=%" PRId64 " stalls=%" PRId64 " stall_us=%" PRId64
        " errors=%" PRId64 " direct_io=%" PRId64 "\n",
        m.cache_hits, m.cache_misses, m.evictions, m.reads, m.io_wait_us,
        m.h2d_copies, m.inline_fills, m.bank_fills, m.doorbells,
        m.bypassed_doorbells, m.stalls, m.stall_us, m.errors, m.direct_io);

    const MoeStreamDeviceBackendStats b = session->backend_stats_for_test();
    std::fprintf(
        stderr,
        "  backend: copies_started=%" PRIu64 " copies_completed=%" PRIu64
        " peak_in_flight=%" PRIu64 " ready_publishes=%" PRIu64
        " max_start_publish_us=%" PRIu64 " max_poll_copy_us=%" PRIu64
        " max_alloc_mapped_us=%" PRIu64 " preloaded=%d self_tested=%d\n",
        b.copies_started, b.copies_completed, b.peak_copies_in_flight,
        b.ready_publishes, b.max_start_publish_us, b.max_poll_copy_us,
        b.max_alloc_mapped_us, b.kernels_preloaded ? 1 : 0,
        b.publish_self_tested ? 1 : 0);

    const auto print_fill = [](const char* tag,
                               const SlowestCacheFillTiming& t) {
      std::fprintf(
          stderr,
          "  %s: seq=%u key=%d slot=%d done=%d total_us=%" PRIu64
          " seen=(hb=%u,us=%" PRIu64 ")"
          " read_done=(ok=%d,hb=%u,us=%" PRIu64 ")"
          " pub_call=(ok=%d,hb=%u,us=%" PRIu64 ")"
          " copy_done=(ok=%d,hb=%u,us=%" PRIu64 ")\n",
          tag, t.request_seq, t.key, t.slot, t.completed ? 1 : 0, t.total_us,
          t.seen_hb, t.seen_us, t.has_read_done ? 1 : 0, t.read_done_hb,
          t.read_done_us, t.has_publish_call ? 1 : 0, t.publish_call_hb,
          t.publish_call_us, t.completed ? 1 : 0, t.copy_done_hb,
          t.copy_done_us);
    };
    print_fill("slowest_fill", session->slowest_cache_fill_for_test());
    print_fill("latest_fill", session->latest_cache_fill_for_test());

    const auto r = session->cache_ring_stats_for_test();
    std::fprintf(
        stderr,
        "  ring: capacity=%" PRIu64 " in_flight=%" PRIu64 " peak=%" PRIu64
        " acquisitions=%" PRIu64 " failed_acq=%" PRIu64 " releases=%" PRIu64
        "\n",
        r.capacity_bytes, r.bytes_in_flight, r.peak_bytes_in_flight,
        r.acquisitions, r.failed_acquisitions, r.releases);
    std::fflush(stderr);
  }

  struct LutDispatchFailureDumpGuard {
    const char* label = nullptr;
    LiteRtDispatchDeviceContext* dev_ptr = nullptr;
    uint32_t first_ext_id = 0;
    const char* phase = nullptr;
    int step = -1;
    bool dumped = false;

    LutDispatchFailureDumpGuard(const char* label_in,
                                LiteRtDispatchDeviceContext* dev_ptr_in,
                                uint32_t ext_id)
        : label(label_in), dev_ptr(dev_ptr_in), first_ext_id(ext_id) {}

    ~LutDispatchFailureDumpGuard() {
      if (!dumped && ::testing::Test::HasFailure() && dev_ptr != nullptr &&
          *dev_ptr != nullptr) {
        dumped = true;
        DumpLutDispatchDiagnostics(label, *dev_ptr, first_ext_id, phase, step);
      }
    }
  };

  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  LiteRtRuntimeContext runtime_{};
  std::vector<std::string> temp_files_;
};

// 1. Logits of 64 decode steps and one prefill are bit-identical (memcmp == 0)
// to the resident engine across all 6 configurations required by G-C6.
TEST_F(LutMoeStreamDispatchTest, StreamedIsBitIdenticalToResident) {
  const std::string temp_dir = ::testing::TempDir();
  const bool direct_io_supported =
      ws::stream_testing::DirectorySupportsDirectIo(temp_dir);
  if (!direct_io_supported && ws::stream_testing::RequireDirectIoEnv()) {
    FAIL() << "LITERT_WEIGHT_STREAMING_TEST_REQUIRE_DIRECT_IO=1 set, but "
              "directory does not support O_DIRECT: "
           << temp_dir;
  }

  constexpr int kLayers = 2;
  constexpr uint32_t kExperts = 96;
  constexpr int kTopK = 4;
  constexpr int kDim = 64;
  constexpr int kHidden = 128;
  constexpr int kDecodeSteps = 64;
  constexpr int kPrefillRows = 32;

  ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatE4m3, 16);
  layout.activation = ws::kLutMoeActivationReluSquare;
  layout.activation_limit = 16.0f;

  auto layers = CreateLutBanksOnDisk("bit_exact", kLayers, layout, 10001u);

  auto res_decode_eng = BuildLutMoeChainEngine(layers, /*rows=*/1, kTopK,
                                               /*streamed=*/false, "decode");
  ASSERT_TRUE(res_decode_eng.HasValue()) << res_decode_eng.Error().Message();
  auto res_prefill_eng = BuildLutMoeChainEngine(layers, kPrefillRows, kTopK,
                                                /*streamed=*/false, "prefill");
  ASSERT_TRUE(res_prefill_eng.HasValue()) << res_prefill_eng.Error().Message();

  auto str_decode_eng = BuildLutMoeChainEngine(layers, /*rows=*/1, kTopK,
                                               /*streamed=*/true, "decode");
  ASSERT_TRUE(str_decode_eng.HasValue()) << str_decode_eng.Error().Message();
  auto str_prefill_eng = BuildLutMoeChainEngine(layers, kPrefillRows, kTopK,
                                                /*streamed=*/true, "prefill");
  ASSERT_TRUE(str_prefill_eng.HasValue()) << str_prefill_eng.Error().Message();

  // Prepare deterministic decode & prefill inputs.
  std::vector<LutStepInput> decode_inputs(kDecodeSteps);
  for (int s = 0; s < kDecodeSteps; ++s) {
    decode_inputs[s].x = MakeActivationVec(1, kDim, 2000u + s);
    decode_inputs[s].ids.resize(kLayers);
    decode_inputs[s].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      MakeDistinctRoutes(1, kTopK, kExperts, 3000u + s * 31u + l * 7u,
                         &decode_inputs[s].ids[l],
                         &decode_inputs[s].weights[l]);
    }
  }
  LutStepInput prefill_input;
  prefill_input.x = MakeActivationVec(kPrefillRows, kDim, 9001u);
  prefill_input.ids.resize(kLayers);
  prefill_input.weights.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    MakeDistinctRoutes(kPrefillRows, kTopK, kExperts, 9100u + l * 13u,
                       &prefill_input.ids[l], &prefill_input.weights[l]);
  }

  // Compute resident reference outputs.
  std::vector<std::vector<float>> ref_decode(kDecodeSteps);
  std::vector<float> ref_prefill;
  {
    auto opts = MakeOptions({});
    ScopedDevice dev{interface_};
    ASSERT_EQ(
        interface_->device_context_create(&runtime_, opts->options, &dev.dev),
        kLiteRtStatusOk);
    LutContext dec_ctx, pre_ctx;
    ASSERT_EQ(dec_ctx.Attach(&runtime_, interface_, dev.dev, *res_decode_eng,
                             "decode", kLayers, 1, kTopK, kDim),
              kLiteRtStatusOk);
    ASSERT_EQ(pre_ctx.Attach(&runtime_, interface_, dev.dev, *res_prefill_eng,
                             "prefill", kLayers, kPrefillRows, kTopK, kDim),
              kLiteRtStatusOk);
    ASSERT_EQ(pre_ctx.Run(prefill_input, &ref_prefill), kLiteRtStatusOk);
    for (int s = 0; s < kDecodeSteps; ++s) {
      ASSERT_EQ(dec_ctx.Run(decode_inputs[s], &ref_decode[s]), kLiteRtStatusOk);
    }
  }

  struct RunConfig {
    const char* name;
    int64_t device_cache_bytes;  // -1 unset, 0 minimum
    int64_t host_staging_bytes;  // -1 unset, 0 ring only
    LrtWeightStreamingDirectIo direct_io;
    bool check_direct_io;
    const char* two_pass;
    const char* borrow;
  };
  const int64_t half_bank_bytes =
      static_cast<int64_t>(kExperts) * layout.record_stride;
  const LrtWeightStreamingDirectIo probed_dio =
      direct_io_supported ? kLrtWeightStreamingDirectIoRequired
                          : kLrtWeightStreamingDirectIoAuto;
  const RunConfig configs[] = {
      {"write_once_pinned", -1, -1, kLrtWeightStreamingDirectIoAuto, false, "1",
       "1"},
      {"lru_direct_io", 0, half_bank_bytes, probed_dio, true, "1", "1"},
      {"ring_only", 0, 0, kLrtWeightStreamingDirectIoAuto, false, "1", "1"},
      {"min_device_cache", 0, -1, kLrtWeightStreamingDirectIoAuto, false, "1",
       "1"},
      {"two_pass_off", 0, -1, kLrtWeightStreamingDirectIoAuto, false, "0", "1"},
      {"borrow_off", 0, -1, kLrtWeightStreamingDirectIoAuto, false, "1", "0"},
  };

  for (const RunConfig& cfg : configs) {
    SCOPED_TRACE(cfg.name);
    ScopedEnv env_tp(kMoeStreamEnvTwoPass, cfg.two_pass);
    ScopedEnv env_br(kMoeStreamEnvBorrow, cfg.borrow);

    LrtWeightStreamingOptions* ws_opts = nullptr;
    ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
    if (cfg.device_cache_bytes >= 0) {
      ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(
                    ws_opts, cfg.device_cache_bytes),
                kLiteRtStatusOk);
    }
    if (cfg.host_staging_bytes >= 0) {
      ASSERT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(
                    ws_opts, cfg.host_staging_bytes),
                kLiteRtStatusOk);
    }
    ASSERT_EQ(LrtSetWeightStreamingOptionsDirectIo(ws_opts, cfg.direct_io),
              kLiteRtStatusOk);
    ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2),
              kLiteRtStatusOk);
    auto opts = MakeLutOptions(layers, ws_opts);
    LrtDestroyWeightStreamingOptions(ws_opts);

    ScopedDevice dev{interface_};
    LutDispatchFailureDumpGuard diag(cfg.name, &dev.dev,
                                     layers[0].external_buffer_id);
    ASSERT_EQ(
        interface_->device_context_create(&runtime_, opts->options, &dev.dev),
        kLiteRtStatusOk);
    LutContext dec_ctx, pre_ctx;
    ASSERT_EQ(dec_ctx.Attach(&runtime_, interface_, dev.dev, *str_decode_eng,
                             "decode", kLayers, 1, kTopK, kDim),
              kLiteRtStatusOk);
    ASSERT_EQ(pre_ctx.Attach(&runtime_, interface_, dev.dev, *str_prefill_eng,
                             "prefill", kLayers, kPrefillRows, kTopK, kDim),
              kLiteRtStatusOk);

    ASSERT_EQ(interface_->start_metrics_collection(dec_ctx.inv, 1),
              kLiteRtStatusOk);
    std::vector<float> got_prefill;
    ASSERT_EQ(pre_ctx.Run(prefill_input, &got_prefill), kLiteRtStatusOk);
    ASSERT_EQ(std::memcmp(got_prefill.data(), ref_prefill.data(),
                          ref_prefill.size() * sizeof(float)),
              0)
        << "prefill mismatch for " << cfg.name;
    for (int s = 0; s < kDecodeSteps; ++s) {
      std::vector<float> got;
      ASSERT_EQ(dec_ctx.Run(decode_inputs[s], &got), kLiteRtStatusOk);
      ASSERT_EQ(std::memcmp(got.data(), ref_decode[s].data(),
                            ref_decode[s].size() * sizeof(float)),
                0)
          << "decode step=" << s << " config=" << cfg.name;
    }
    const MetricsMap m = StopAndReadMetrics(interface_, dec_ctx.inv);
    EXPECT_EQ(m.values.at(ws::kMetricErrors), 0);
    if (cfg.check_direct_io) {
      EXPECT_EQ(m.values.at(ws::kMetricDirectIo), direct_io_supported ? 1 : 0);
    }
  }
}

void LutMoeStreamDispatchTest::RunSteadyStatePinnedDecode(
    const char* name, MetricsMap* metrics) {
  constexpr int kLayers = 2;
  constexpr uint32_t kExperts = 80;
  constexpr int kTopK = 4;
  constexpr int kDim = 64;
  constexpr int kHidden = 64;

  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatUe8m0, 32);
  auto layers = CreateLutBanksOnDisk(name, kLayers, layout, 20001u);
  auto res_eng =
      BuildLutMoeChainEngine(layers, 1, kTopK, /*streamed=*/false, "decode");
  ASSERT_TRUE(res_eng.HasValue()) << res_eng.Error().Message();
  auto str_eng =
      BuildLutMoeChainEngine(layers, 1, kTopK, /*streamed=*/true, "decode");
  ASSERT_TRUE(str_eng.HasValue()) << str_eng.Error().Message();

  ScopedEnv env_borrow(kMoeStreamEnvBorrow, "0");
  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  // Minimum T0 (64 slots < 160 keys) forces T0 misses on every steady step.
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice dev{interface_};
  LutDispatchFailureDumpGuard diag(name, &dev.dev,
                                   layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &dev.dev),
      kLiteRtStatusOk);
  LutContext str_ctx;
  ASSERT_EQ(str_ctx.Attach(&runtime_, interface_, dev.dev, *str_eng, "decode",
                           kLayers, 1, kTopK, kDim),
            kLiteRtStatusOk);

  // Warm-up: touch all 80 experts on both layers so every t1_dir entry lands.
  for (uint32_t e = 0; e < kExperts; e += kTopK) {
    LutStepInput in;
    in.x = MakeActivationVec(1, kDim, 21000u + e);
    in.ids.assign(kLayers, {static_cast<int32_t>(e),
                            static_cast<int32_t>(e + 1),
                            static_cast<int32_t>(e + 2),
                            static_cast<int32_t>(e + 3)});
    in.weights.assign(kLayers, {0.4f, 0.3f, 0.2f, 0.1f});
    std::vector<float> out;
    ASSERT_EQ(str_ctx.Run(in, &out), kLiteRtStatusOk);
  }

  auto session = GetMoeStreamSessionForTest(dev.dev);
  ASSERT_NE(session, nullptr);
  auto handle = session->FindCacheGroup(layers[0].external_buffer_id);
  ASSERT_TRUE(handle.HasValue());
  const moe_cache::View v = handle->view();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool settled = false;
  while (std::chrono::steady_clock::now() < deadline) {
    const MoeStreamMetricsSnapshot snap = session->SnapshotMetrics();
    if (snap.reads >= kLayers * kExperts &&
        snap.h2d_copies + snap.inline_fills == snap.cache_misses) {
      std::vector<uint64_t> dir(kLayers * kExperts, 0);
      if (cudaMemcpy(dir.data(), v.t1_dir, dir.size() * sizeof(uint64_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess &&
          std::all_of(dir.begin(), dir.end(),
                      [](uint64_t p) { return p != 0; })) {
        settled = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_TRUE(settled);

  // Resident reference for the 32 steady-state steps.
  std::vector<LutStepInput> steady_in(32);
  std::vector<std::vector<float>> steady_ref(32);
  for (int s = 0; s < 32; ++s) {
    steady_in[s].x = MakeActivationVec(1, kDim, 22000u + s);
    steady_in[s].ids.resize(kLayers);
    steady_in[s].weights.assign(kLayers, {0.4f, 0.3f, 0.2f, 0.1f});
    for (int l = 0; l < kLayers; ++l) {
      const int base = (s * kTopK + l * 40) % static_cast<int>(kExperts);
      steady_in[s].ids[l] = {base, (base + 1) % static_cast<int>(kExperts),
                             (base + 2) % static_cast<int>(kExperts),
                             (base + 3) % static_cast<int>(kExperts)};
    }
  }
  {
    auto res_opts = MakeOptions({});
    ScopedDevice rdev{interface_};
    ASSERT_EQ(interface_->device_context_create(&runtime_, res_opts->options,
                                                &rdev.dev),
              kLiteRtStatusOk);
    LutContext rctx;
    ASSERT_EQ(rctx.Attach(&runtime_, interface_, rdev.dev, *res_eng, "decode",
                          kLayers, 1, kTopK, kDim),
              kLiteRtStatusOk);
    for (int s = 0; s < 32; ++s) {
      ASSERT_EQ(rctx.Run(steady_in[s], &steady_ref[s]), kLiteRtStatusOk);
    }
  }

  ASSERT_EQ(interface_->start_metrics_collection(str_ctx.inv, 1),
            kLiteRtStatusOk);
  for (int s = 0; s < 32; ++s) {
    std::vector<float> got;
    ASSERT_EQ(str_ctx.Run(steady_in[s], &got), kLiteRtStatusOk);
    ASSERT_EQ(std::memcmp(got.data(), steady_ref[s].data(),
                          got.size() * sizeof(float)),
              0)
        << "step=" << s;
  }
  *metrics = StopAndReadMetrics(interface_, str_ctx.inv);
}

// 2. After warm-up with a write-once pinned host tier, 32 steady-state decode
// steps miss T0 and, with inline fills on, fill via F1 inline fills with zero
// doorbells/stalls/H2D/reads.
TEST_F(LutMoeStreamDispatchTest, SteadyStatePinnedDecodeRingsNoDoorbells) {
  ScopedEnv env_inline(kMoeStreamEnvInlineFills, "8");
  MetricsMap m;
  ASSERT_NO_FATAL_FAILURE(RunSteadyStatePinnedDecode("steady_pin", &m));
  EXPECT_EQ(m.values.at(ws::kMetricDoorbells), 0);
  EXPECT_EQ(m.values.at(ws::kMetricStalls), 0);
  EXPECT_EQ(m.values.at(ws::kMetricH2dCopies), 0);
  EXPECT_EQ(m.values.at(ws::kMetricReads), 0);
  EXPECT_GT(m.values.at(ws::kMetricInlineFills), 0);
  EXPECT_EQ(m.values.at(ws::kMetricErrors), 0);
}

// The same steps by default, with inline fills off: the host serves every
// miss from its pinned tier, with a doorbell and a copy and without a read,
// and the output is the same.
TEST_F(LutMoeStreamDispatchTest, SteadyStatePinnedDecodeAsksTheHostByDefault) {
  ScopedEnv env_inline(kMoeStreamEnvInlineFills, nullptr);
  MetricsMap m;
  ASSERT_NO_FATAL_FAILURE(RunSteadyStatePinnedDecode("steady_host", &m));
  EXPECT_EQ(m.values.at(ws::kMetricInlineFills), 0);
  EXPECT_GT(m.values.at(ws::kMetricDoorbells), 0);
  EXPECT_GT(m.values.at(ws::kMetricH2dCopies), 0);
  EXPECT_EQ(m.values.at(ws::kMetricReads), 0);
  EXPECT_EQ(m.values.at(ws::kMetricErrors), 0);
}

// 3. cache_hits, cache_misses, and evictions match host moe_cache::Plan replay.
TEST_F(LutMoeStreamDispatchTest, CountersMatchHostReplay) {
  constexpr int kLayers = 2;
  constexpr uint32_t kExperts = 96;
  constexpr int kTopK = 4;
  constexpr int kDim = 64;
  constexpr int kHidden = 64;
  constexpr int kSteps = 48;

  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatUe8m0, 32);
  auto layers = CreateLutBanksOnDisk("host_replay", kLayers, layout, 30001u);
  auto str_eng =
      BuildLutMoeChainEngine(layers, 1, kTopK, /*streamed=*/true, "decode");
  ASSERT_TRUE(str_eng.HasValue()) << str_eng.Error().Message();

  ScopedEnv env_borrow(kMoeStreamEnvBorrow, "0");
  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice dev{interface_};
  LutDispatchFailureDumpGuard diag("CountersMatchHostReplay", &dev.dev,
                                   layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &dev.dev),
      kLiteRtStatusOk);
  LutContext ctx;
  ASSERT_EQ(ctx.Attach(&runtime_, interface_, dev.dev, *str_eng, "decode",
                       kLayers, 1, kTopK, kDim),
            kLiteRtStatusOk);

  ASSERT_EQ(interface_->start_metrics_collection(ctx.inv, 1), kLiteRtStatusOk);
  std::vector<LutStepInput> recorded(kSteps);
  for (int s = 0; s < kSteps; ++s) {
    recorded[s].x = MakeActivationVec(1, kDim, 31000u + s);
    recorded[s].ids.resize(kLayers);
    recorded[s].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      MakeDistinctRoutes(1, kTopK, kExperts, 32000u + s * 47u + l * 19u,
                         &recorded[s].ids[l], &recorded[s].weights[l]);
    }
    std::vector<float> out;
    ASSERT_EQ(ctx.Run(recorded[s], &out), kLiteRtStatusOk);
  }
  const MetricsMap m = StopAndReadMetrics(interface_, ctx.inv);

  auto session = GetMoeStreamSessionForTest(dev.dev);
  ASSERT_NE(session, nullptr);
  auto handle = session->FindCacheGroup(layers[0].external_buffer_id);
  ASSERT_TRUE(handle.HasValue());
  const int n0 = handle->n0();
  const int bank_width = handle->bank_width();

  // Replay exact ClassLRU planner on host over the recorded routes.
  std::vector<float> decay(moe_cache::kDecaySize);
  moe_cache::InitDecay(decay.data());
  const size_t storage_bytes =
      moe_cache::StorageBytes(kLayers, kExperts, n0, bank_width);
  std::vector<moe_cache::Control> host_mem(
      (storage_bytes + sizeof(moe_cache::Control) - 1) /
      sizeof(moe_cache::Control));
  moe_cache::View hv = moe_cache::MakeView(
      host_mem.data(), kLayers, kExperts, n0, bank_width, layout.record_stride,
      decay.data(), nullptr);
  moe_cache::Init(hv);
  std::vector<int32_t> plan(2 * kExperts, -1);
  for (int s = 0; s < kSteps; ++s) {
    for (int l = 0; l < kLayers; ++l) {
      moe_cache::Plan(hv, l, recorded[s].ids[l].data(), 1, kTopK, plan.data());
      for (int i = 0; i < hv.control->fill_count; ++i) {
        const moe_cache::Fill& f = hv.fills[i];
        hv.ready[f.slot] = moe_cache::Published(f.ready_word);
      }
      hv.control->fill_count = 0;
    }
  }

  EXPECT_EQ(m.values.at(ws::kMetricCacheHits),
            static_cast<int64_t>(hv.control->cache_hits));
  EXPECT_EQ(m.values.at(ws::kMetricCacheMisses),
            static_cast<int64_t>(hv.control->cache_misses));
  EXPECT_EQ(m.values.at(ws::kMetricEvictions),
            static_cast<int64_t>(hv.control->evictions));
  EXPECT_GT(hv.control->cache_hits, 0u);
  EXPECT_GT(hv.control->cache_misses, 0u);
  EXPECT_GT(hv.control->evictions, 0u);
  EXPECT_EQ(m.values.at(ws::kMetricErrors), 0);
}

// 4. Prefill with a device cache forcing >= 2 waves is bit-identical to resident.
TEST_F(LutMoeStreamDispatchTest, PrefillWavesAreBitIdentical) {
  // No mover is selected: the session divides the records between the two.
  ScopedEnv no_push(kMoeStreamEnvPush, nullptr);
  constexpr int kLayers = 2;
  constexpr uint32_t kExperts = 96;
  constexpr int kTopK = 4;
  constexpr int kDim = 64;
  constexpr int kHidden = 128;
  constexpr int kRows = 32;

  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatE4m3, 16);
  auto layers = CreateLutBanksOnDisk("prefill_waves", kLayers, layout, 40001u);
  auto res_eng = BuildLutMoeChainEngine(layers, kRows, kTopK,
                                        /*streamed=*/false, "prefill");
  ASSERT_TRUE(res_eng.HasValue()) << res_eng.Error().Message();
  auto str_eng = BuildLutMoeChainEngine(layers, kRows, kTopK,
                                        /*streamed=*/true, "prefill");
  ASSERT_TRUE(str_eng.HasValue()) << str_eng.Error().Message();

  // n0 = 96 -> bank_width = 96 - 64 = 32: a batch that misses more than 32
  // of the 96 experts takes them in waves of 16.
  constexpr int kN0 = 96;
  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(
                ws_opts, static_cast<int64_t>(kN0) * layout.record_stride),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  std::vector<LutStepInput> batches(3);
  for (int b = 0; b < 3; ++b) {
    batches[b].x = MakeActivationVec(kRows, kDim, 41000u + b);
    batches[b].ids.resize(kLayers);
    batches[b].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      MakeDistinctRoutes(kRows, kTopK, kExperts, 42000u + b * 73u + l * 11u,
                         &batches[b].ids[l], &batches[b].weights[l]);
    }
  }

  std::vector<std::vector<float>> refs(3);
  {
    auto res_opts = MakeOptions({});
    ScopedDevice rdev{interface_};
    ASSERT_EQ(interface_->device_context_create(&runtime_, res_opts->options,
                                                &rdev.dev),
              kLiteRtStatusOk);
    LutContext rctx;
    ASSERT_EQ(rctx.Attach(&runtime_, interface_, rdev.dev, *res_eng, "prefill",
                          kLayers, kRows, kTopK, kDim),
              kLiteRtStatusOk);
    for (int b = 0; b < 3; ++b) {
      ASSERT_EQ(rctx.Run(batches[b], &refs[b]), kLiteRtStatusOk);
    }
  }

  ScopedDevice sdev{interface_};
  LutDispatchFailureDumpGuard diag("PrefillWavesAreBitIdentical", &sdev.dev,
                                   layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &sdev.dev),
      kLiteRtStatusOk);
  LutContext sctx;
  ASSERT_EQ(sctx.Attach(&runtime_, interface_, sdev.dev, *str_eng, "prefill",
                        kLayers, kRows, kTopK, kDim),
            kLiteRtStatusOk);

  ASSERT_EQ(interface_->start_metrics_collection(sctx.inv, 1), kLiteRtStatusOk);
  for (int b = 0; b < 3; ++b) {
    std::vector<float> got;
    ASSERT_EQ(sctx.Run(batches[b], &got), kLiteRtStatusOk);
    ASSERT_EQ(std::memcmp(got.data(), refs[b].data(),
                          got.size() * sizeof(float)),
              0)
        << "batch=" << b;
  }
  const MetricsMap m = StopAndReadMetrics(interface_, sctx.inv);
  auto session = GetMoeStreamSessionForTest(sdev.dev);
  ASSERT_NE(session, nullptr);
  auto handle = session->FindCacheGroup(layers[0].external_buffer_id);
  ASSERT_TRUE(handle.HasValue());
  EXPECT_EQ(handle->bank_width(), 32);
  EXPECT_GE(moe_cache::Waves(static_cast<int>(kExperts), handle->bank_width()),
            2);
  EXPECT_GT(m.values.at(ws::kMetricBankFills), 0);
  EXPECT_EQ(m.values.at(ws::kMetricErrors), 0);
  // The waves of the batches went through the copy engine.
  const MoeStreamDeviceBackendStats moved = session->backend_stats_for_test();
  EXPECT_EQ(moved.push_mode, MoeStreamPushMode::kAuto);
  EXPECT_GE(moved.copy_engine_pushes,
            static_cast<uint64_t>(m.values.at(ws::kMetricBankFills)));
}

// 5. Decode borrows the idle tail of prefill's shared activation arena, prefill
// detaches and overwrites it, and subsequent decode re-attaches and refills.
TEST_F(LutMoeStreamDispatchTest, BorrowedSlotsAreDetachedByPrefillAndRefilled) {
  constexpr int kLayers = 2;
  constexpr uint32_t kExperts = 96;
  constexpr int kTopK = 4;
  constexpr int kDim = 256;
  constexpr int kHidden = 256;
  constexpr int kPrefillRows = 256;

  // Record stride is 69,632 B while 256-row prefill workspace is ~2 MiB,
  // leaving >= 16 borrowed tail slots for 1-row decode (~10 KiB workspace).
  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatUe8m0, 32);
  auto layers = CreateLutBanksOnDisk("borrow_detach", kLayers, layout, 50001u);

  auto res_dec_eng = BuildLutMoeChainEngine(layers, 1, kTopK, false, "decode");
  ASSERT_TRUE(res_dec_eng.HasValue()) << res_dec_eng.Error().Message();
  auto res_pre_eng =
      BuildLutMoeChainEngine(layers, kPrefillRows, kTopK, false, "prefill");
  ASSERT_TRUE(res_pre_eng.HasValue()) << res_pre_eng.Error().Message();
  auto str_dec_eng = BuildLutMoeChainEngine(layers, 1, kTopK, true, "decode");
  ASSERT_TRUE(str_dec_eng.HasValue()) << str_dec_eng.Error().Message();
  auto str_pre_eng =
      BuildLutMoeChainEngine(layers, kPrefillRows, kTopK, true, "prefill");
  ASSERT_TRUE(str_pre_eng.HasValue()) << str_pre_eng.Error().Message();

  LutStepInput pre_in[2];
  for (int p = 0; p < 2; ++p) {
    pre_in[p].x = MakeActivationVec(kPrefillRows, kDim, 51000u + p);
    pre_in[p].ids.resize(kLayers);
    pre_in[p].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      MakeDistinctRoutes(kPrefillRows, kTopK, kExperts,
                         52000u + p * 97u + l * 13u, &pre_in[p].ids[l],
                         &pre_in[p].weights[l]);
    }
  }
  constexpr int kDecSteps = 48;
  std::vector<LutStepInput> dec_in(kDecSteps);
  for (int s = 0; s < kDecSteps; ++s) {
    dec_in[s].x = MakeActivationVec(1, kDim, 53000u + s);
    dec_in[s].ids.resize(kLayers);
    dec_in[s].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      MakeDistinctRoutes(1, kTopK, kExperts, 54000u + s * 41u + l * 17u,
                         &dec_in[s].ids[l], &dec_in[s].weights[l]);
    }
  }

  std::vector<float> ref_pre[2];
  std::vector<std::vector<float>> ref_dec(kDecSteps);
  {
    auto res_opts = MakeOptions({});
    ScopedDevice rdev{interface_};
    ASSERT_EQ(interface_->device_context_create(&runtime_, res_opts->options,
                                                &rdev.dev),
              kLiteRtStatusOk);
    LutContext rdec, rpre;
    ASSERT_EQ(rdec.Attach(&runtime_, interface_, rdev.dev, *res_dec_eng,
                          "decode", kLayers, 1, kTopK, kDim),
              kLiteRtStatusOk);
    ASSERT_EQ(rpre.Attach(&runtime_, interface_, rdev.dev, *res_pre_eng,
                          "prefill", kLayers, kPrefillRows, kTopK, kDim),
              kLiteRtStatusOk);
    for (int p = 0; p < 2; ++p) {
      ASSERT_EQ(rpre.Run(pre_in[p], &ref_pre[p]), kLiteRtStatusOk);
    }
    for (int s = 0; s < kDecSteps; ++s) {
      ASSERT_EQ(rdec.Run(dec_in[s], &ref_dec[s]), kLiteRtStatusOk);
    }
  }

  ScopedEnv env_borrow(kMoeStreamEnvBorrow, "1");
  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice sdev{interface_};
  LutDispatchFailureDumpGuard diag(
      "BorrowedSlotsAreDetachedByPrefillAndRefilled", &sdev.dev,
      layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &sdev.dev),
      kLiteRtStatusOk);
  LutContext sdec, spre;
  ASSERT_EQ(sdec.Attach(&runtime_, interface_, sdev.dev, *str_dec_eng, "decode",
                        kLayers, 1, kTopK, kDim),
            kLiteRtStatusOk);
  ASSERT_EQ(spre.Attach(&runtime_, interface_, sdev.dev, *str_pre_eng,
                        "prefill", kLayers, kPrefillRows, kTopK, kDim),
            kLiteRtStatusOk);

  // Phase A: prefill grows the shared activation arena; borrow is off.
  ASSERT_EQ(interface_->start_metrics_collection(spre.inv, 1), kLiteRtStatusOk);
  std::vector<float> got_pre0;
  ASSERT_EQ(spre.Run(pre_in[0], &got_pre0), kLiteRtStatusOk);
  EXPECT_EQ(std::memcmp(got_pre0.data(), ref_pre[0].data(),
                        got_pre0.size() * sizeof(float)),
            0);
  const MetricsMap m_pre0 = StopAndReadMetrics(interface_, spre.inv);
  EXPECT_EQ(m_pre0.values.at(ws::kMetricBorrowedDeviceBytes), 0);

  // Phase B: decode borrows the idle tail of prefill's arena.
  ASSERT_EQ(interface_->start_metrics_collection(sdec.inv, 1), kLiteRtStatusOk);
  for (int s = 0; s < kDecSteps / 2; ++s) {
    std::vector<float> got;
    ASSERT_EQ(sdec.Run(dec_in[s], &got), kLiteRtStatusOk);
    ASSERT_EQ(std::memcmp(got.data(), ref_dec[s].data(),
                          got.size() * sizeof(float)),
              0)
        << "phase B step=" << s;
  }
  const MetricsMap m_dec0 = StopAndReadMetrics(interface_, sdec.inv);
  EXPECT_GT(m_dec0.values.at(ws::kMetricBorrowedDeviceBytes), 0);

  // Phase C: second prefill detaches borrowed slots and overwrites the arena.
  ASSERT_EQ(interface_->start_metrics_collection(spre.inv, 1), kLiteRtStatusOk);
  std::vector<float> got_pre1;
  ASSERT_EQ(spre.Run(pre_in[1], &got_pre1), kLiteRtStatusOk);
  EXPECT_EQ(std::memcmp(got_pre1.data(), ref_pre[1].data(),
                        got_pre1.size() * sizeof(float)),
            0);
  const MetricsMap m_pre1 = StopAndReadMetrics(interface_, spre.inv);
  EXPECT_EQ(m_pre1.values.at(ws::kMetricBorrowedDeviceBytes), 0);

  // Phase D: decode re-attaches the borrowed tail empty and refills cleanly.
  ASSERT_EQ(interface_->start_metrics_collection(sdec.inv, 1), kLiteRtStatusOk);
  for (int s = kDecSteps / 2; s < kDecSteps; ++s) {
    std::vector<float> got;
    ASSERT_EQ(sdec.Run(dec_in[s], &got), kLiteRtStatusOk);
    ASSERT_EQ(std::memcmp(got.data(), ref_dec[s].data(),
                          got.size() * sizeof(float)),
              0)
        << "phase D step=" << s;
  }
  const MetricsMap m_dec1 = StopAndReadMetrics(interface_, sdec.inv);
  EXPECT_GT(m_dec1.values.at(ws::kMetricBorrowedDeviceBytes), 0);
  EXPECT_EQ(m_dec1.values.at(ws::kMetricErrors), 0);
}

// 6. Windowed, pool, and LUT cache groups share one device context / session.
TEST_F(LutMoeStreamDispatchTest, MixedGroupsShareOneSession) {
  // (a) Windowed bank + engine.
  const ExpertRecordLayout win_layout = ExpertRecordLayout::Canonical(
      kDefaultExperts, kDefaultFfw, kDefaultLatent, kDefaultWeightBits,
      kDefaultZeroPoint);
  GroupModelSpec win_spec;
  win_spec.external_buffer_id = 100;
  win_spec.model_buffer_id = 10;
  win_spec.group_name = "mixed_win";
  win_spec.file_path = ::testing::TempDir() + "/mixed_win.bin";
  temp_files_.push_back(win_spec.file_path);
  win_spec.layout = win_layout;
  win_spec.initial_ids = {0, 1, 2, 3};
  win_spec.bank_bytes = MakeSyntheticExpertBank(win_layout, 60001u);
  ASSERT_TRUE(WriteBytesToFile(win_spec.file_path, win_spec.bank_bytes.data(),
                               win_spec.bank_bytes.size()));
  std::vector<GroupModelSpec> win_groups = {win_spec};
  auto win_eng = BuildMultiGroupEngine(win_groups, kDefaultWindow);
  ASSERT_TRUE(win_eng.HasValue()) << win_eng.Error().Message();

  // (b) Pool ("odml.moe_expert_records.v1") bank + engine.
  constexpr int32_t kPoolExperts = 8;
  constexpr int32_t kPoolTopK = 2;
  constexpr int32_t kPoolDim = 64;
  constexpr int32_t kPoolHidden = 32;
  constexpr uint32_t kPoolStride = 4096;
  constexpr uint64_t kPoolBankLen =
      static_cast<uint64_t>(kPoolExperts) * kPoolStride;
  std::vector<uint8_t> pool_bank(kPoolBankLen, 0);
  for (int e = 0; e < kPoolExperts; ++e) {
    uint8_t* rec = pool_bank.data() + static_cast<size_t>(e) * kPoolStride;
    // INT4 weights (offsets 0, 1280, 2560; 1024 B each) and FP32 scales
    // (offsets 1024, 2304, 3584; 256 B = 64 floats each).
    std::memset(rec + 0, 0x11 + (e & 3), 1024);
    std::memset(rec + 1280, 0x22 + (e & 3), 1024);
    std::memset(rec + 2560, 0x12 + (e & 3), 1024);
    std::vector<float> s(64, 0.0625f * static_cast<float>(1 + (e % 4)));
    std::memcpy(rec + 1024, s.data(), 256);
    std::memcpy(rec + 2304, s.data(), 256);
    std::memcpy(rec + 3584, s.data(), 256);
  }
  const std::string pool_path = ::testing::TempDir() + "/mixed_pool.bin";
  temp_files_.push_back(pool_path);
  ASSERT_TRUE(WriteBytesToFile(pool_path, pool_bank.data(), pool_bank.size()));

  BuiltLutEngine pool_eng;
  {
    ScopedEnv bf16("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "bf16");
    LiteRtModelT model;
    LiteRtSubgraphT& sg = model.EmplaceSubgraph();
    auto add_t = [&](const char* name, LiteRtElementType dtype,
                     std::initializer_list<int32_t> dims,
                     bool empty_weights) -> LiteRtTensorT* {
      auto& t = sg.EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(dtype, dims));
      if (empty_weights) {
        t.Weights().SetBufferManager(model.Buffers());
        t.Weights().SetBufferId(model.Buffers()->RegisterOwnedBuffer(
            ::litert::OwningBufferRef<uint8_t>()));
      }
      return &t;
    };
    auto* px = add_t("px", kLiteRtElementTypeFloat32, {1, 1, kPoolDim}, false);
    auto* pw = add_t("pw", kLiteRtElementTypeFloat32, {1, 1, kPoolTopK}, false);
    auto* pi = add_t("pi", kLiteRtElementTypeInt32, {1, 1, kPoolTopK}, false);
    sg.Inputs().push_back(px);
    sg.Inputs().push_back(pw);
    sg.Inputs().push_back(pi);
    LiteRtTensorT* ex[6] = {
        add_t("gw", kLiteRtElementTypeInt4,
              {kPoolHidden * kPoolExperts, kPoolDim}, true),
        add_t("gs", kLiteRtElementTypeFloat32,
              {kPoolHidden * kPoolExperts, kPoolDim / 32}, true),
        add_t("uw", kLiteRtElementTypeInt4,
              {kPoolHidden * kPoolExperts, kPoolDim}, true),
        add_t("us", kLiteRtElementTypeFloat32,
              {kPoolHidden * kPoolExperts, kPoolDim / 32}, true),
        add_t("dw", kLiteRtElementTypeInt4,
              {kPoolDim * kPoolExperts, kPoolHidden}, true),
        add_t("ds", kLiteRtElementTypeFloat32,
              {kPoolDim * kPoolExperts, kPoolHidden / 32}, true),
    };
    std::vector<float> per_scale_vals(kPoolExperts, 1.0f);
    auto* pscale =
        add_t("per_scale", kLiteRtElementTypeFloat32, {kPoolExperts}, false);
    SetWeightsFromUnownedBuffer(
        pscale->Weights(),
        ::litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(per_scale_vals.data()),
            per_scale_vals.size() * sizeof(float)));
    auto* py = add_t("py", kLiteRtElementTypeFloat32, {1, 1, kPoolDim}, false);
    sg.Outputs().push_back(py);

    flexbuffers::Builder fb;
    const size_t map = fb.StartMap();
    fb.Int("num_experts", kPoolExperts);
    fb.Int("num_active_experts", kPoolTopK);
    fb.Int("model_dim", kPoolDim);
    fb.Int("hidden_dim", kPoolHidden);
    fb.String("activation", "gelu");
    fb.String("weight_type", "int4");
    fb.EndMap(map);
    fb.Finish();
    const std::vector<uint8_t> fb_buf = fb.GetBuffer();

    auto& op = sg.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflCustom);
    op.SetCustomCode("moe");
    op.SetCustomOptions(fb_buf.data(), fb_buf.size());
    ::litert::internal::AttachInput(px, op);
    ::litert::internal::AttachInput(pw, op);
    ::litert::internal::AttachInput(pi, op);
    for (int i = 0; i < 6; ++i) ::litert::internal::AttachInput(ex[i], op);
    ::litert::internal::AttachInput(pscale, op);
    ::litert::internal::AttachOutput(py, op);

    WindowedMoeStreamSourceMap pmap;
    for (int i = 0; i < 6; ++i) {
      const int32_t bid = static_cast<int32_t>(ex[i]->Weights().GetBufferId());
      pmap[bid] = WindowedMoeStreamSourceEntry{200u, bid, kPoolBankLen,
                                               ws::kMoeExpertRecordsPackingV1};
    }
    ScopedTensorRtWeightStreamSources pscope(&pmap);
    litert::compiler::Subgraph view(LrtGetCompilerContext(), &sg);
    auto built = BuildTensorRtEngine(view);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    auto packed =
        PackTensorRtBytecode("pool_moe", built->input_names,
                             built->output_names, built->engine.data(),
                             built->engine.size());
    ASSERT_TRUE(packed.HasValue()) << packed.Error().Message();
    pool_eng.bytecode = std::move(*packed);
    pool_eng.num_inputs = static_cast<int>(built->input_names.size());
    pool_eng.num_outputs = static_cast<int>(built->output_names.size());
  }

  // (c) LUT cache bank + engines (resident + streamed).
  const ws::LutMoeRecordLayout lut_layout = ws::LutMoeRecordLayout::Canonical(
      64, 64, 64, ws::kLutMoeCodeFormatE2m1, ws::kLutMoeScaleFormatUe8m0, 32);
  auto lut_layers = CreateLutBanksOnDisk("mixed_lut", 1, lut_layout, 60002u);
  auto lut_res_eng = BuildLutMoeChainEngine(lut_layers, 1, 2, false, "lut");
  ASSERT_TRUE(lut_res_eng.HasValue()) << lut_res_eng.Error().Message();
  auto lut_str_eng = BuildLutMoeChainEngine(lut_layers, 1, 2, true, "lut");
  ASSERT_TRUE(lut_str_eng.HasValue()) << lut_str_eng.Error().Message();

  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2), kLiteRtStatusOk);
  auto opts = MakeOptions(
      {
          {100u, kExpertRecordsPackingV1, win_spec.group_name,
           win_spec.file_path, win_layout.bank_bytes()},
          {200u, ws::kMoeExpertRecordsPackingV1, "mixed_pool", pool_path,
           kPoolBankLen},
          {lut_layers[0].external_buffer_id, ws::kLutMoeRecordsPackingV1,
           lut_layers[0].group_name, lut_layers[0].file_path,
           lut_layout.bank_bytes()},
      },
      ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice dev{interface_};
  LutDispatchFailureDumpGuard diag("MixedGroupsShareOneSession", &dev.dev,
                                   lut_layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &dev.dev),
      kLiteRtStatusOk);

  // Attach windowed, pool, and LUT engines to the SAME device context.
  LiteRtDispatchInvocationContext win_inv = nullptr;
  LiteRtDispatchInvocationContext pool_inv = nullptr;
  std::deque<TestBuffer> extra_bufs;
  auto add_buf = [&](LiteRtElementType type,
                     std::initializer_list<int32_t> dims) -> TestBuffer* {
    TestBuffer b;
    b.type.element_type = type;
    b.type.layout.rank = dims.size();
    std::copy(dims.begin(), dims.end(), b.type.layout.dimensions);
    auto bytes_or = litert::internal::GetNumPackedBytes(b.type);
    EXPECT_TRUE(bytes_or.HasValue());
    b.bytes = bytes_or ? *bytes_or : 0;
    EXPECT_EQ(cudaMalloc(&b.device_ptr, std::max<size_t>(b.bytes, 1)),
              cudaSuccess);
    extra_bufs.push_back(b);
    TestBuffer* ptr = &extra_bufs.back();
    EXPECT_EQ(
        interface_->register_tensor_buffer(dev.dev, ptr->buffer(), &ptr->handle),
        kLiteRtStatusOk);
    return ptr;
  };
  struct ExtraGuard {
    std::function<void()> fn;
    ~ExtraGuard() {
      if (fn) fn();
    }
  };
  ExtraGuard extra_guard{[&]() {
    if (win_inv != nullptr) {
      EXPECT_EQ(interface_->invocation_context_destroy(win_inv),
                kLiteRtStatusOk);
      win_inv = nullptr;
    }
    if (pool_inv != nullptr) {
      EXPECT_EQ(interface_->invocation_context_destroy(pool_inv),
                kLiteRtStatusOk);
      pool_inv = nullptr;
    }
    for (auto& b : extra_bufs) {
      if (b.handle != 0) {
        EXPECT_EQ(interface_->unregister_tensor_buffer(dev.dev, b.handle),
                  kLiteRtStatusOk);
      }
      if (b.device_ptr != nullptr) static_cast<void>(cudaFree(b.device_ptr));
    }
    extra_bufs.clear();
  }};

  {
    LiteRtMemBuffer wmem{};
    wmem.fd = -1;
    wmem.base_addr = win_eng->bytecode.data();
    wmem.size = win_eng->bytecode.size();
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, dev.dev, kLiteRtDispatchExecutableTypeMlModel,
                  &wmem, "decode", win_eng->num_inputs, win_eng->num_outputs,
                  &win_inv),
              kLiteRtStatusOk);
    LiteRtMemBuffer pmem{};
    pmem.fd = -1;
    pmem.base_addr = pool_eng.bytecode.data();
    pmem.size = pool_eng.bytecode.size();
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, dev.dev, kLiteRtDispatchExecutableTypeMlModel,
                  &pmem, "pool_moe", pool_eng.num_inputs, pool_eng.num_outputs,
                  &pool_inv),
              kLiteRtStatusOk);
  }
  TestBuffer* win_logits =
      add_buf(kLiteRtElementTypeFloat32, {1, 1, kDefaultExperts});
  TestBuffer* win_z_in =
      add_buf(kLiteRtElementTypeFloat32, {1, 1, kDefaultLatent});
  TestBuffer* win_state_in =
      add_buf(kLiteRtElementTypeInt32, {kDefaultWindow + 1});
  TestBuffer* win_z_out =
      add_buf(kLiteRtElementTypeFloat32, {1, 1, kDefaultLatent});
  TestBuffer* win_state_out =
      add_buf(kLiteRtElementTypeInt32, {kDefaultWindow + 1});
  ASSERT_EQ(interface_->attach_input(win_inv, 0, win_logits->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(win_inv, 1, win_z_in->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(win_inv, 2, win_state_in->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(win_inv, 0, win_z_out->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(win_inv, 1, win_state_out->handle),
            kLiteRtStatusOk);

  TestBuffer* pool_x = add_buf(kLiteRtElementTypeFloat32, {1, 1, kPoolDim});
  TestBuffer* pool_w = add_buf(kLiteRtElementTypeFloat32, {1, 1, kPoolTopK});
  TestBuffer* pool_i = add_buf(kLiteRtElementTypeInt32, {1, 1, kPoolTopK});
  TestBuffer* pool_y = add_buf(kLiteRtElementTypeFloat32, {1, 1, kPoolDim});
  ASSERT_EQ(interface_->attach_input(pool_inv, 0, pool_x->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(pool_inv, 1, pool_w->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(pool_inv, 2, pool_i->handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(pool_inv, 0, pool_y->handle),
            kLiteRtStatusOk);

  LutContext lut_ctx;
  ASSERT_EQ(lut_ctx.Attach(&runtime_, interface_, dev.dev, *lut_str_eng, "lut",
                           1, 1, 2, 64),
            kLiteRtStatusOk);

  // Resident LUT reference.
  std::vector<LutStepInput> lut_inputs(8);
  std::vector<std::vector<float>> lut_refs(8);
  {
    auto ropts = MakeOptions({});
    ScopedDevice rdev{interface_};
    ASSERT_EQ(interface_->device_context_create(&runtime_, ropts->options,
                                                &rdev.dev),
              kLiteRtStatusOk);
    LutContext rctx;
    ASSERT_EQ(rctx.Attach(&runtime_, interface_, rdev.dev, *lut_res_eng, "lut",
                          1, 1, 2, 64),
              kLiteRtStatusOk);
    for (int s = 0; s < 8; ++s) {
      lut_inputs[s].x = MakeActivationVec(1, 64, 61000u + s);
      lut_inputs[s].ids.resize(1);
      lut_inputs[s].weights.resize(1);
      MakeDistinctRoutes(1, 2, 64, 62000u + s * 13u, &lut_inputs[s].ids[0],
                         &lut_inputs[s].weights[0]);
      ASSERT_EQ(rctx.Run(lut_inputs[s], &lut_refs[s]), kLiteRtStatusOk);
    }
  }

  ASSERT_EQ(interface_->start_metrics_collection(lut_ctx.inv, 1),
            kLiteRtStatusOk);
  std::vector<std::vector<int32_t>> win_states(
      1, std::vector<int32_t>(kDefaultWindow + 1, 0));
  for (int s = 0; s < 8; ++s) {
    // Windowed step.
    std::vector<float> wz = MakeActivationVec(1, kDefaultLatent, 63000u + s);
    std::vector<std::vector<float>> wlogits(
        1, std::vector<float>(kDefaultExperts, -5.0f));
    wlogits[0][(kDefaultWindow + s) % kDefaultExperts] = 10.0f;
    ASSERT_EQ(cudaMemcpy(win_logits->device_ptr, wlogits[0].data(),
                         win_logits->bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(win_z_in->device_ptr, wz.data(), win_z_in->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(win_state_in->device_ptr, win_states[0].data(),
                         win_state_in->bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(interface_->invoke(win_inv), kLiteRtStatusOk);
    std::vector<float> wz_got(kDefaultLatent);
    ASSERT_EQ(cudaMemcpy(wz_got.data(), win_z_out->device_ptr, win_z_out->bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<int32_t> wstate_got(kDefaultWindow + 1);
    ASSERT_EQ(cudaMemcpy(wstate_got.data(), win_state_out->device_ptr,
                         win_state_out->bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<float> wz_ref;
    RunChainReference(win_groups, kDefaultWindow, wlogits, wz, &win_states,
                      &wz_ref);
    ExpectClose(wz_got, wz_ref);
    EXPECT_EQ(wstate_got, win_states[0]);

    // Pool step.
    std::vector<float> px_v = MakeActivationVec(1, kPoolDim, 64000u + s);
    std::vector<float> pw_v = {0.6f, 0.4f};
    std::vector<int32_t> pi_v = {s % kPoolExperts, (s + 3) % kPoolExperts};
    ASSERT_EQ(cudaMemcpy(pool_x->device_ptr, px_v.data(), pool_x->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(pool_w->device_ptr, pw_v.data(), pool_w->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(pool_i->device_ptr, pi_v.data(), pool_i->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(interface_->invoke(pool_inv), kLiteRtStatusOk);
    std::vector<float> py_got(kPoolDim);
    ASSERT_EQ(cudaMemcpy(py_got.data(), pool_y->device_ptr, pool_y->bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (float val : py_got) EXPECT_TRUE(std::isfinite(val));

    // LUT cache step.
    std::vector<float> ly_got;
    ASSERT_EQ(lut_ctx.Run(lut_inputs[s], &ly_got), kLiteRtStatusOk);
    ASSERT_EQ(std::memcmp(ly_got.data(), lut_refs[s].data(),
                          ly_got.size() * sizeof(float)),
              0)
        << "lut step=" << s;
  }

  const MetricsMap m = StopAndReadMetrics(interface_, lut_ctx.inv);
  for (int i = 0; i < kNumStreamMetrics; ++i) {
    EXPECT_EQ(m.values.count(kStreamMetricNames[i]), 1u)
        << "Missing metric: " << kStreamMetricNames[i];
  }
  for (int i = 0; i < ws::kNumCacheStreamMetrics; ++i) {
    EXPECT_EQ(m.values.count(ws::kCacheStreamMetricNames[i]), 1u)
        << "Missing cache metric: " << ws::kCacheStreamMetricNames[i];
  }
  EXPECT_EQ(m.values.at(ws::kMetricErrors), 0);

  // Confirm all 3 group kinds live on the single MoeStreamSession.
  auto session = GetMoeStreamSessionForTest(dev.dev);
  ASSERT_NE(session, nullptr);
  EXPECT_TRUE(session->FindGroup(100u).HasValue());
  EXPECT_TRUE(session->FindPoolGroup(200u).HasValue());
  EXPECT_TRUE(
      session->FindCacheGroup(lut_layers[0].external_buffer_id).HasValue());
  EXPECT_TRUE(session->CheckStatus().HasValue());

  lut_ctx.Destroy();
}

// 7. A corrupt block scale code fails the invocation and stays sticky.
TEST_F(LutMoeStreamDispatchTest, ErrorIsStickyAndReported) {
  constexpr uint32_t kExperts = 72;
  constexpr int kTopK = 2;
  constexpr int kDim = 64;
  constexpr int kHidden = 64;
  constexpr int kCorruptExpert = 5;

  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatE4m3, 16);
  auto layers = CreateLutBanksOnDisk("sticky_err", 1, layout, 70001u,
                                     /*corrupt_layer=*/0, kCorruptExpert);
  auto str_eng =
      BuildLutMoeChainEngine(layers, 1, kTopK, /*streamed=*/true, "decode");
  ASSERT_TRUE(str_eng.HasValue()) << str_eng.Error().Message();

  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 2), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice dev{interface_};
  LutDispatchFailureDumpGuard diag("ErrorIsStickyAndReported", &dev.dev,
                                   layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &dev.dev),
      kLiteRtStatusOk);
  LutContext ctx;
  ASSERT_EQ(ctx.Attach(&runtime_, interface_, dev.dev, *str_eng, "decode", 1, 1,
                       kTopK, kDim),
            kLiteRtStatusOk);

  ASSERT_EQ(interface_->start_metrics_collection(ctx.inv, 1), kLiteRtStatusOk);
  LutStepInput good_in;
  good_in.x = MakeActivationVec(1, kDim, 71001u);
  good_in.ids = {{0, 1}};
  good_in.weights = {{0.5f, 0.5f}};
  std::vector<float> out;
  ASSERT_EQ(ctx.Run(good_in, &out), kLiteRtStatusOk);

  LutStepInput bad_in = good_in;
  bad_in.ids = {{0, kCorruptExpert}};
  EXPECT_NE(ctx.Run(bad_in, &out), kLiteRtStatusOk);

  // Subsequent valid step must still fail (sticky error).
  EXPECT_NE(ctx.Run(good_in, &out), kLiteRtStatusOk);
  const MetricsMap m = StopAndReadMetrics(interface_, ctx.inv);
  EXPECT_GT(m.values.at(ws::kMetricErrors), 0);
}

// 8. Scaled bank (12.75 GiB on disk when LITERT_NVIDIA_MOE_STREAM_SCALE_TEST=1;
// compact non-skipping variant otherwise) exercises T0, LRU T1, and direct I/O
// T2, checks bit-exactness against resident GPU execution, and reports perf.
TEST_F(LutMoeStreamDispatchTest, ScaledBankExercisesAllTiers) {
  const std::string temp_dir = ::testing::TempDir();
  const bool direct_io_supported =
      ws::stream_testing::DirectorySupportsDirectIo(temp_dir);
  if (!direct_io_supported && ws::stream_testing::RequireDirectIoEnv()) {
    FAIL() << "LITERT_WEIGHT_STREAMING_TEST_REQUIRE_DIRECT_IO=1 set, but "
              "directory does not support O_DIRECT: "
           << temp_dir;
  }

  const char* scale_env = std::getenv("LITERT_NVIDIA_MOE_STREAM_SCALE_TEST");
  const bool full_scale = scale_env != nullptr && std::strcmp(scale_env, "1") == 0;

  // Full scale uses Shape A (E=512, D=768, H=4096, E2M1/UE8M0, block 32 ->
  // 3,342,336 B/record x 512 x 8 layers = 12.75 GiB on disk), 3 GiB T0,
  // 4 GiB T1, direct I/O, 256 decode steps + 512-row prefill.
  const int kLayers = full_scale ? 8 : 4;
  const uint32_t kExperts = full_scale ? 512u : 128u;
  const int kTopK = full_scale ? 8 : 4;
  const int kDim = full_scale ? 768 : 64;
  const int kHidden = full_scale ? 4096 : 128;
  const int kDecodeSteps = full_scale ? 256 : 32;
  const int kPrefillRows = full_scale ? 512 : 32;

  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatUe8m0, 32);
  const int64_t kDevBytes =
      full_scale ? (int64_t{3} << 30)
                 : static_cast<int64_t>(64) * layout.record_stride;
  const int64_t kHostBytes =
      full_scale ? (int64_t{4} << 30)
                 : static_cast<int64_t>(192) * layout.record_stride;

  // Build deterministic decode and prefill routes whose hot working set sits
  // strictly between T0 and T1 capacity (guaranteeing T0 evictions + T1 hits)
  // alongside a cold tail across all experts (guaranteeing T2 direct reads).
  const int hot_experts_per_layer = full_scale ? 140 : 32;
  std::vector<LutStepInput> decode_in(kDecodeSteps);
  for (int s = 0; s < kDecodeSteps; ++s) {
    decode_in[s].x = MakeActivationVec(1, kDim, 80000u + s);
    decode_in[s].ids.resize(kLayers);
    decode_in[s].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      decode_in[s].ids[l].resize(kTopK);
      decode_in[s].weights[l].assign(kTopK, 1.0f / static_cast<float>(kTopK));
      if (s % 4 == 3) {
        MakeDistinctRoutes(1, kTopK, static_cast<int>(kExperts),
                           81000u + s * 53u + l * 19u, &decode_in[s].ids[l],
                           &decode_in[s].weights[l]);
      } else {
        const int base = (s * kTopK + l * 7) % hot_experts_per_layer;
        for (int j = 0; j < kTopK; ++j) {
          decode_in[s].ids[l][j] = (base + j) % hot_experts_per_layer;
        }
      }
    }
  }
  LutStepInput prefill_in;
  prefill_in.x = MakeActivationVec(kPrefillRows, kDim, 89000u);
  prefill_in.ids.resize(kLayers);
  prefill_in.weights.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    MakeDistinctRoutes(kPrefillRows, kTopK, static_cast<int>(kExperts),
                       89500u + l * 29u, &prefill_in.ids[l],
                       &prefill_in.weights[l]);
  }

  // Generate each layer's bank on disk one at a time and immediately compute its
  // exact resident GPU output (peak 1 layer in RAM/VRAM = 1.6 GiB at full scale).
  std::vector<LutBankSpec> layers(kLayers);
  std::vector<std::vector<float>> ref_decode_cur(kDecodeSteps);
  for (int s = 0; s < kDecodeSteps; ++s) ref_decode_cur[s] = decode_in[s].x;
  std::vector<float> ref_prefill_cur = prefill_in.x;
  {
    std::vector<uint8_t> bank_buf;
    const uint64_t records_bytes =
        uint64_t{layout.num_experts} * layout.record_stride;
    void* dev_records = nullptr;
    ASSERT_EQ(cudaMalloc(&dev_records, records_bytes), cudaSuccess);
    void* dev_x = nullptr;
    void* dev_ids = nullptr;
    void* dev_w = nullptr;
    void* dev_out = nullptr;
    void* dev_ws = nullptr;
    const LiteRtNvidiaLutMoeShape pre_shape{
        kPrefillRows, kTopK, static_cast<int32_t>(kExperts), kDim, kHidden,
        static_cast<int32_t>(layout.activation), layout.activation_limit};
    const LiteRtNvidiaLutMoeShape dec_shape{
        1, kTopK, static_cast<int32_t>(kExperts), kDim, kHidden,
        static_cast<int32_t>(layout.activation), layout.activation_limit};
    ASSERT_EQ(cudaMalloc(&dev_x, static_cast<size_t>(kPrefillRows) * kDim *
                                     sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_ids, static_cast<size_t>(kPrefillRows) * kTopK *
                                       sizeof(int32_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_w, static_cast<size_t>(kPrefillRows) * kTopK *
                                     sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_out, static_cast<size_t>(kPrefillRows) * kDim *
                                       sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_ws, LiteRtNvidiaLutMoeWorkspaceBytes(&pre_shape)),
              cudaSuccess);
    const LiteRtNvidiaLutTables tables = lut::MakeLutTables(
        static_cast<lut::LutCodeFormat>(layout.code_format),
        static_cast<lut::LutScaleFormat>(layout.scale_format));
    cudaStream_t ref_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&ref_stream, cudaStreamNonBlocking),
              cudaSuccess);

    for (int l = 0; l < kLayers; ++l) {
      layers[l].external_buffer_id = 900u + static_cast<uint32_t>(l);
      layers[l].group_name = "scale_l" + std::to_string(l);
      layers[l].file_path = ::testing::TempDir() + "/lut_scale_l" +
                            std::to_string(l) + ".bin";
      temp_files_.push_back(layers[l].file_path);
      layers[l].layout = layout;
      FillLutBankBuffer(layout, 90001u + static_cast<uint64_t>(l) * 10007u,
                        &bank_buf);
      ASSERT_TRUE(WriteBytesToFile(layers[l].file_path, bank_buf.data(),
                                   bank_buf.size()));

      ASSERT_EQ(cudaMemcpyAsync(dev_records,
                                bank_buf.data() + layout.header_bytes,
                                records_bytes, cudaMemcpyHostToDevice,
                                ref_stream),
                cudaSuccess);
      const auto* base = static_cast<const uint8_t*>(dev_records);
      LiteRtNvidiaLutMoeWeights wdesc{};
      wdesc.up_codes = base + layout.up_codes_offset;
      wdesc.up_scales = base + layout.up_scales_offset;
      wdesc.down_codes = base + layout.down_codes_offset;
      wdesc.down_scales = base + layout.down_scales_offset;
      wdesc.expert_stride = layout.record_stride;
      wdesc.code_bits = static_cast<int32_t>(layout.code_bits());
      wdesc.block = static_cast<int32_t>(layout.block);

      for (int s = 0; s < kDecodeSteps; ++s) {
        ASSERT_EQ(cudaMemcpyAsync(dev_x, ref_decode_cur[s].data(),
                                  static_cast<size_t>(kDim) * sizeof(float),
                                  cudaMemcpyHostToDevice, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dev_ids, decode_in[s].ids[l].data(),
                                  static_cast<size_t>(kTopK) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dev_w, decode_in[s].weights[l].data(),
                                  static_cast<size_t>(kTopK) * sizeof(float),
                                  cudaMemcpyHostToDevice, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchLutMoe(
                      &dec_shape, &wdesc, &tables, dev_x,
                      kLiteRtNvidiaLutFloat32,
                      static_cast<const int32_t*>(dev_ids),
                      static_cast<const float*>(dev_w), dev_out,
                      kLiteRtNvidiaLutFloat32, dev_ws, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(ref_decode_cur[s].data(), dev_out,
                                  static_cast<size_t>(kDim) * sizeof(float),
                                  cudaMemcpyDeviceToHost, ref_stream),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaMemcpyAsync(dev_x, ref_prefill_cur.data(),
                                ref_prefill_cur.size() * sizeof(float),
                                cudaMemcpyHostToDevice, ref_stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpyAsync(dev_ids, prefill_in.ids[l].data(),
                                prefill_in.ids[l].size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, ref_stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpyAsync(dev_w, prefill_in.weights[l].data(),
                                prefill_in.weights[l].size() * sizeof(float),
                                cudaMemcpyHostToDevice, ref_stream),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchLutMoe(
                    &pre_shape, &wdesc, &tables, dev_x, kLiteRtNvidiaLutFloat32,
                    static_cast<const int32_t*>(dev_ids),
                    static_cast<const float*>(dev_w), dev_out,
                    kLiteRtNvidiaLutFloat32, dev_ws, ref_stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpyAsync(ref_prefill_cur.data(), dev_out,
                                ref_prefill_cur.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, ref_stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(ref_stream), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamDestroy(ref_stream), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_ws), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_out), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_w), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_ids), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_x), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_records), cudaSuccess);
  }

  auto str_dec_eng = BuildLutMoeChainEngine(layers, 1, kTopK, true, "decode");
  ASSERT_TRUE(str_dec_eng.HasValue()) << str_dec_eng.Error().Message();
  auto str_pre_eng =
      BuildLutMoeChainEngine(layers, kPrefillRows, kTopK, true, "prefill");
  ASSERT_TRUE(str_pre_eng.HasValue()) << str_pre_eng.Error().Message();

  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws_opts, kDevBytes),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(ws_opts, kHostBytes),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDirectIo(
                ws_opts, direct_io_supported
                             ? kLrtWeightStreamingDirectIoRequired
                             : kLrtWeightStreamingDirectIoAuto),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 4), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice sdev{interface_};
  LutDispatchFailureDumpGuard diag("ScaledBankExercisesAllTiers", &sdev.dev,
                                   layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &sdev.dev),
      kLiteRtStatusOk);
  LutContext dec_ctx, pre_ctx;
  ASSERT_EQ(dec_ctx.Attach(&runtime_, interface_, sdev.dev, *str_dec_eng,
                           "decode", kLayers, 1, kTopK, kDim),
            kLiteRtStatusOk);
  ASSERT_EQ(pre_ctx.Attach(&runtime_, interface_, sdev.dev, *str_pre_eng,
                           "prefill", kLayers, kPrefillRows, kTopK, kDim),
            kLiteRtStatusOk);

  ASSERT_EQ(interface_->start_metrics_collection(dec_ctx.inv, 1),
            kLiteRtStatusOk);
  const auto t_dec_start = std::chrono::steady_clock::now();
  for (int s = 0; s < kDecodeSteps; ++s) {
    diag.phase = "decode";
    diag.step = s;
    std::vector<float> got;
    ASSERT_EQ(dec_ctx.Run(decode_in[s], &got), kLiteRtStatusOk)
        << "decode step=" << s;
    ASSERT_EQ(std::memcmp(got.data(), ref_decode_cur[s].data(),
                          got.size() * sizeof(float)),
              0)
        << "decode step=" << s;
  }
  const double dec_sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    t_dec_start)
          .count();
  const MetricsMap dec_m = StopAndReadMetrics(interface_, dec_ctx.inv);

  ASSERT_EQ(interface_->start_metrics_collection(pre_ctx.inv, 1),
            kLiteRtStatusOk);
  diag.phase = "prefill";
  diag.step = 0;
  std::vector<float> got_pre;
  ASSERT_EQ(pre_ctx.Run(prefill_in, &got_pre), kLiteRtStatusOk)
      << "prefill failed";
  ASSERT_EQ(std::memcmp(got_pre.data(), ref_prefill_cur.data(),
                        got_pre.size() * sizeof(float)),
            0)
      << "prefill mismatch";
  const MetricsMap pre_m = StopAndReadMetrics(interface_, pre_ctx.inv);

  const int64_t total_reads =
      dec_m.values.at(ws::kMetricReads) + pre_m.values.at(ws::kMetricReads);
  const int64_t total_host_hits =
      dec_m.values.at(ws::kMetricVictimHostHits) +
      pre_m.values.at(ws::kMetricVictimHostHits);
  const int64_t total_evictions =
      dec_m.values.at(ws::kMetricEvictions) +
      pre_m.values.at(ws::kMetricEvictions);
  const int64_t total_errors =
      dec_m.values.at(ws::kMetricErrors) + pre_m.values.at(ws::kMetricErrors);

  EXPECT_GT(total_reads, 0);
  EXPECT_GT(total_host_hits, 0);
  EXPECT_GT(total_evictions, 0);
  EXPECT_EQ(total_errors, 0);
  EXPECT_EQ(dec_m.values.at(ws::kMetricDirectIo), direct_io_supported ? 1 : 0);

  // Measure micro-benchmarked plan latency, F1 inline-fill kernel throughput,
  // and F2 host-push throughput for both movers (default push kernel vs
  // copy-engine cudaMemcpyAsync) for the non-gating G-C6 report lines.
  double plan_us_per_layer = 0.0;
  double inline_mib_per_s = 0.0;
  double push_kernel_mib_per_s = 0.0;
  double push_copy_mib_per_s = 0.0;
  auto session = GetMoeStreamSessionForTest(sdev.dev);
  if (session != nullptr) {
    auto handle = session->FindCacheGroup(layers[0].external_buffer_id);
    if (handle.HasValue()) {
      const int bench_n0 = handle->n0();
      const int bench_bw = handle->bank_width();
      cudaStream_t bench_s = nullptr;
      cudaEvent_t ev0 = nullptr;
      cudaEvent_t ev1 = nullptr;
      void* bench_plan = nullptr;
      void* bench_ids = nullptr;
      void* d_plan_meta = nullptr;
      void* d_plan_decay = nullptr;
      void* d_plan_mbox = nullptr;
      const size_t plan_meta_bytes =
          moe_cache::StorageBytes(kLayers, kExperts, bench_n0, bench_bw);
      if (cudaStreamCreateWithFlags(&bench_s, cudaStreamNonBlocking) ==
              cudaSuccess &&
          cudaEventCreate(&ev0) == cudaSuccess &&
          cudaEventCreate(&ev1) == cudaSuccess &&
          cudaMalloc(&bench_plan, 2 * kExperts * sizeof(int32_t)) ==
              cudaSuccess &&
          cudaMalloc(&bench_ids, kTopK * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&d_plan_meta, plan_meta_bytes) == cudaSuccess &&
          cudaMalloc(&d_plan_decay, moe_cache::kDecaySize * sizeof(float)) ==
              cudaSuccess &&
          cudaMalloc(&d_plan_mbox, sizeof(moe_cache::Mailbox)) == cudaSuccess) {
        std::vector<int32_t> hit_ids(kTopK);
        std::iota(hit_ids.begin(), hit_ids.end(), 0);
        std::vector<float> decay_host(moe_cache::kDecaySize);
        moe_cache::InitDecay(decay_host.data());
        std::vector<moe_cache::Control> plan_img(
            (plan_meta_bytes + sizeof(moe_cache::Control) - 1) /
            sizeof(moe_cache::Control));
        moe_cache::Mailbox host_mbox{};
        moe_cache::View pv_host = moe_cache::MakeView(
            plan_img.data(), kLayers, kExperts, bench_n0, bench_bw,
            layout.record_stride, decay_host.data(), &host_mbox);
        moe_cache::Init(pv_host);
        pv_host.control->slots[0] = bench_n0;
        std::vector<int32_t> scratch_plan(2 * kExperts, -1);
        moe_cache::Plan(pv_host, 0, hit_ids.data(), 1, kTopK,
                        scratch_plan.data());
        for (int i = 0; i < pv_host.control->fill_count; ++i) {
          const moe_cache::Fill f = pv_host.fills[i];
          pv_host.ready[f.slot] = moe_cache::Published(f.ready_word);
        }
        pv_host.control->fill_count = 0;
        static_cast<void>(cudaMemsetAsync(d_plan_mbox, 0,
                                          sizeof(moe_cache::Mailbox), bench_s));
        static_cast<void>(cudaMemcpyAsync(
            d_plan_decay, decay_host.data(),
            moe_cache::kDecaySize * sizeof(float), cudaMemcpyHostToDevice,
            bench_s));
        static_cast<void>(cudaMemcpyAsync(d_plan_meta, plan_img.data(),
                                          plan_meta_bytes,
                                          cudaMemcpyHostToDevice, bench_s));
        static_cast<void>(cudaMemcpyAsync(bench_ids, hit_ids.data(),
                                          kTopK * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, bench_s));
        const moe_cache::View pv_dev = moe_cache::MakeView(
            d_plan_meta, kLayers, kExperts, bench_n0, bench_bw,
            layout.record_stride, static_cast<float*>(d_plan_decay),
            static_cast<moe_cache::Mailbox*>(d_plan_mbox));
        // Warm up once on the isolated scratch view, then time 100 hit plans.
        static_cast<void>(moe_cache::LaunchPlan(
            pv_dev, 0, static_cast<const int32_t*>(bench_ids), 1, kTopK,
            static_cast<int32_t*>(bench_plan), bench_s));
        static_cast<void>(cudaStreamSynchronize(bench_s));

        constexpr int kPlanIters = 100;
        static_cast<void>(cudaEventRecord(ev0, bench_s));
        for (int it = 0; it < kPlanIters; ++it) {
          static_cast<void>(moe_cache::LaunchPlan(
              pv_dev, 0, static_cast<const int32_t*>(bench_ids), 1, kTopK,
              static_cast<int32_t*>(bench_plan), bench_s));
        }
        static_cast<void>(cudaEventRecord(ev1, bench_s));
        static_cast<void>(cudaEventSynchronize(ev1));
        float plan_ms = 0.0f;
        static_cast<void>(cudaEventElapsedTime(&plan_ms, ev0, ev1));
        plan_us_per_layer = (plan_ms * 1000.0) / kPlanIters;

        // Compare F1 inline fill kernel against copy-engine cudaMemcpyAsync
        // over 8 records of `layout.record_stride` bytes.
        constexpr int kBenchFills = 8;
        const size_t copy_bytes =
            static_cast<size_t>(kBenchFills) * layout.record_stride;
        void* h_pinned = nullptr;
        void* d_dst = nullptr;
        void* d_meta = nullptr;
        void* h_mapped_dev = nullptr;
        const size_t meta_bytes =
            moe_cache::StorageBytes(1, kBenchFills, kBenchFills, kBenchFills);
        if (cudaHostAlloc(&h_pinned, copy_bytes, cudaHostAllocMapped) ==
                cudaSuccess &&
            cudaHostGetDevicePointer(&h_mapped_dev, h_pinned, 0) ==
                cudaSuccess &&
            cudaMalloc(&d_dst, copy_bytes) == cudaSuccess &&
            cudaMalloc(&d_meta, meta_bytes) == cudaSuccess) {
          std::memset(h_pinned, 0x5a, copy_bytes);
          constexpr int kCopyIters = 16;
          const double total_mib =
              (static_cast<double>(copy_bytes) * kCopyIters) /
              (1024.0 * 1024.0);
          static_cast<void>(cudaEventRecord(ev0, bench_s));
          for (int it = 0; it < kCopyIters; ++it) {
            static_cast<void>(cudaMemcpyAsync(
                d_dst, h_pinned, copy_bytes, cudaMemcpyHostToDevice, bench_s));
          }
          static_cast<void>(cudaEventRecord(ev1, bench_s));
          static_cast<void>(cudaEventSynchronize(ev1));
          float push_ms = 0.0f;
          static_cast<void>(cudaEventElapsedTime(&push_ms, ev0, ev1));
          if (push_ms > 0.0f) {
            push_copy_mib_per_s = total_mib / (push_ms / 1000.0);
          }

          // Build a minimal scratch cache image with kBenchFills fills.
          std::vector<moe_cache::Control> img(
              (meta_bytes + sizeof(moe_cache::Control) - 1) /
              sizeof(moe_cache::Control));
          moe_cache::View sv =
              moe_cache::MakeView(img.data(), 1, kBenchFills, kBenchFills,
                                  kBenchFills, layout.record_stride, nullptr,
                                  nullptr);
          moe_cache::Init(sv);
          sv.control->base[0] = static_cast<uint8_t*>(d_dst);
          sv.control->slots[0] = kBenchFills;
          sv.control->inline_count = kBenchFills;
          for (int i = 0; i < kBenchFills; ++i) {
            sv.t1_dir[i] = reinterpret_cast<uintptr_t>(
                static_cast<uint8_t*>(h_mapped_dev) +
                static_cast<size_t>(i) * layout.record_stride);
            sv.fills[i] = {i, i,
                           moe_cache::ReadyWord(1u, i, moe_cache::kPending)};
            sv.ready[i] = sv.fills[i].ready_word;
          }
          static_cast<void>(cudaMemcpyAsync(d_meta, img.data(), meta_bytes,
                                            cudaMemcpyHostToDevice, bench_s));
          const moe_cache::View dv =
              moe_cache::MakeView(d_meta, 1, kBenchFills, kBenchFills,
                                  kBenchFills, layout.record_stride, nullptr,
                                  nullptr);
          static_cast<void>(cudaEventRecord(ev0, bench_s));
          for (int it = 0; it < kCopyIters; ++it) {
            static_cast<void>(moe_cache::LaunchFill(dv, bench_s));
          }
          static_cast<void>(cudaEventRecord(ev1, bench_s));
          static_cast<void>(cudaEventSynchronize(ev1));
          float fill_ms = 0.0f;
          static_cast<void>(cudaEventElapsedTime(&fill_ms, ev0, ev1));
          if (fill_ms > 0.0f) {
            inline_mib_per_s = total_mib / (fill_ms / 1000.0);
          }

          // Benchmark the default M17 F2 push kernel (LaunchPush), resetting
          // ready words to kPending outside each timed batch so every record
          // is copied and published.
          float push_kernel_total_ms = 0.0f;
          for (int it = 0; it < kCopyIters; ++it) {
            static_cast<void>(cudaMemcpyAsync(d_meta, img.data(), meta_bytes,
                                              cudaMemcpyHostToDevice, bench_s));
            static_cast<void>(cudaEventRecord(ev0, bench_s));
            for (int i = 0; i < kBenchFills; ++i) {
              const void* src_i = static_cast<const uint8_t*>(h_mapped_dev) +
                                  static_cast<size_t>(i) * layout.record_stride;
              static_cast<void>(
                  moe_cache::LaunchPush(dv, sv.fills[i], src_i, bench_s));
            }
            static_cast<void>(cudaEventRecord(ev1, bench_s));
            static_cast<void>(cudaEventSynchronize(ev1));
            float iter_ms = 0.0f;
            static_cast<void>(cudaEventElapsedTime(&iter_ms, ev0, ev1));
            push_kernel_total_ms += iter_ms;
          }
          if (push_kernel_total_ms > 0.0f) {
            push_kernel_mib_per_s = total_mib / (push_kernel_total_ms / 1000.0);
          }
        }
        if (d_meta != nullptr) static_cast<void>(cudaFree(d_meta));
        if (d_dst != nullptr) static_cast<void>(cudaFree(d_dst));
        if (h_pinned != nullptr) static_cast<void>(cudaFreeHost(h_pinned));
      }
      if (d_plan_mbox != nullptr) static_cast<void>(cudaFree(d_plan_mbox));
      if (d_plan_decay != nullptr) static_cast<void>(cudaFree(d_plan_decay));
      if (d_plan_meta != nullptr) static_cast<void>(cudaFree(d_plan_meta));
      if (bench_ids != nullptr) static_cast<void>(cudaFree(bench_ids));
      if (bench_plan != nullptr) static_cast<void>(cudaFree(bench_plan));
      if (ev1 != nullptr) static_cast<void>(cudaEventDestroy(ev1));
      if (ev0 != nullptr) static_cast<void>(cudaEventDestroy(ev0));
      if (bench_s != nullptr) static_cast<void>(cudaStreamDestroy(bench_s));
    }
  }

  const int64_t dec_hits = dec_m.values.at(ws::kMetricCacheHits);
  const int64_t dec_misses = dec_m.values.at(ws::kMetricCacheMisses);
  const double hit_rate =
      (dec_hits + dec_misses) > 0
          ? static_cast<double>(dec_hits) /
                static_cast<double>(dec_hits + dec_misses)
          : 0.0;
  const double tok_per_s =
      dec_sec > 0.0 ? static_cast<double>(kDecodeSteps) / dec_sec : 0.0;
  const double stall_us_per_tok =
      static_cast<double>(dec_m.values.at(ws::kMetricStallUs)) /
      static_cast<double>(kDecodeSteps);
  const double copied_mib_per_tok =
      (static_cast<double>(dec_m.values.at(ws::kMetricH2dCopies)) *
       static_cast<double>(layout.record_stride)) /
      (1024.0 * 1024.0 * static_cast<double>(kDecodeSteps));
  const double read_mib_per_tok =
      static_cast<double>(dec_m.values.at(ws::kMetricBytesRead)) /
      (1024.0 * 1024.0 * static_cast<double>(kDecodeSteps));

  std::fprintf(stderr, "scaled_bank_tokens_per_second=%.2f\n", tok_per_s);
  std::fprintf(stderr, "scaled_bank_hit_rate=%.4f\n", hit_rate);
  std::fprintf(stderr, "scaled_bank_stall_us_per_token=%.2f\n",
               stall_us_per_tok);
  std::fprintf(stderr, "scaled_bank_copied_mib_per_token=%.3f\n",
               copied_mib_per_tok);
  std::fprintf(stderr, "scaled_bank_read_mib_per_token=%.3f\n",
               read_mib_per_tok);
  std::fprintf(stderr, "scaled_bank_plan_kernel_us_per_layer=%.2f\n",
               plan_us_per_layer);
  std::fprintf(stderr,
               "scaled_bank_inline_fill_mib_per_s=%.1f "
               "push_kernel_mib_per_s=%.1f push_copy_mib_per_s=%.1f\n",
               inline_mib_per_s, push_kernel_mib_per_s, push_copy_mib_per_s);
  std::fflush(stderr);
}

// 9. M17 regression: 4 chained layers with >= 2 MiB records and minimum device
// cache so every layer misses in every step across 8 decode steps (>= 6 from
// TensorRT-RTX whole-graph capture/replay); no scale env var required.
TEST_F(LutMoeStreamDispatchTest, MissesInsideCapturedGraphWithLargeRecords) {
  // TensorRT-RTX's whole-graph capture is the subject here. Unset, a context
  // captures its own step graph instead.
  ScopedEnv capture_graph("LITERT_NVIDIA_DISPATCH_CUDA_GRAPH", "1");
  constexpr int kLayers = 4;
  constexpr uint32_t kExperts = 36;
  constexpr int kTopK = 4;
  constexpr int kDim = 512;
  constexpr int kHidden = 4096;
  constexpr int kDecodeSteps = 8;

  const ws::LutMoeRecordLayout layout = ws::LutMoeRecordLayout::Canonical(
      kExperts, kDim, kHidden, ws::kLutMoeCodeFormatE2m1,
      ws::kLutMoeScaleFormatUe8m0, 32);
  ASSERT_GE(layout.record_stride, uint32_t{2} << 20);

  // Distinct expert routes per step and layer so all 4 * 4 misses occur on
  // every decode step (including capture and every graph replay).
  std::vector<LutStepInput> decode_in(kDecodeSteps);
  for (int s = 0; s < kDecodeSteps; ++s) {
    decode_in[s].x = MakeActivationVec(1, kDim, 94000u + s);
    decode_in[s].ids.resize(kLayers);
    decode_in[s].weights.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      decode_in[s].ids[l].resize(kTopK);
      decode_in[s].weights[l].assign(kTopK, 1.0f / static_cast<float>(kTopK));
      for (int j = 0; j < kTopK; ++j) {
        decode_in[s].ids[l][j] = s * kTopK + j;
      }
    }
  }

  // Write each layer's bank and compute the exact resident GPU reference one
  // layer at a time to keep peak VRAM small (~76 MiB).
  std::vector<LutBankSpec> layers(kLayers);
  std::vector<std::vector<float>> ref_decode_cur(kDecodeSteps);
  for (int s = 0; s < kDecodeSteps; ++s) ref_decode_cur[s] = decode_in[s].x;
  {
    std::vector<uint8_t> bank_buf;
    const uint64_t records_bytes =
        uint64_t{layout.num_experts} * layout.record_stride;
    const LiteRtNvidiaLutMoeShape dec_shape{
        1, kTopK, static_cast<int32_t>(kExperts), kDim, kHidden,
        static_cast<int32_t>(layout.activation), layout.activation_limit};
    void* dev_records = nullptr;
    void* dev_x = nullptr;
    void* dev_ids = nullptr;
    void* dev_w = nullptr;
    void* dev_out = nullptr;
    void* dev_ws = nullptr;
    ASSERT_EQ(cudaMalloc(&dev_records, records_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_x, static_cast<size_t>(kDim) * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_ids, static_cast<size_t>(kTopK) * sizeof(int32_t)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_w, static_cast<size_t>(kTopK) * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_out, static_cast<size_t>(kDim) * sizeof(float)),
              cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_ws, LiteRtNvidiaLutMoeWorkspaceBytes(&dec_shape)),
              cudaSuccess);
    const LiteRtNvidiaLutTables tables = lut::MakeLutTables(
        static_cast<lut::LutCodeFormat>(layout.code_format),
        static_cast<lut::LutScaleFormat>(layout.scale_format));
    cudaStream_t ref_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&ref_stream, cudaStreamNonBlocking),
              cudaSuccess);

    for (int l = 0; l < kLayers; ++l) {
      layers[l].external_buffer_id = 950u + static_cast<uint32_t>(l);
      layers[l].group_name = "graph_large_l" + std::to_string(l);
      layers[l].file_path = ::testing::TempDir() + "/lut_graph_large_l" +
                            std::to_string(l) + ".bin";
      temp_files_.push_back(layers[l].file_path);
      layers[l].layout = layout;
      FillLutBankBuffer(layout, 95001u + static_cast<uint64_t>(l) * 10007u,
                        &bank_buf);
      ASSERT_TRUE(WriteBytesToFile(layers[l].file_path, bank_buf.data(),
                                   bank_buf.size()));

      ASSERT_EQ(cudaMemcpyAsync(dev_records,
                                bank_buf.data() + layout.header_bytes,
                                records_bytes, cudaMemcpyHostToDevice,
                                ref_stream),
                cudaSuccess);
      const auto* base = static_cast<const uint8_t*>(dev_records);
      LiteRtNvidiaLutMoeWeights wdesc{};
      wdesc.up_codes = base + layout.up_codes_offset;
      wdesc.up_scales = base + layout.up_scales_offset;
      wdesc.down_codes = base + layout.down_codes_offset;
      wdesc.down_scales = base + layout.down_scales_offset;
      wdesc.expert_stride = layout.record_stride;
      wdesc.code_bits = static_cast<int32_t>(layout.code_bits());
      wdesc.block = static_cast<int32_t>(layout.block);

      for (int s = 0; s < kDecodeSteps; ++s) {
        ASSERT_EQ(cudaMemcpyAsync(dev_x, ref_decode_cur[s].data(),
                                  static_cast<size_t>(kDim) * sizeof(float),
                                  cudaMemcpyHostToDevice, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dev_ids, decode_in[s].ids[l].data(),
                                  static_cast<size_t>(kTopK) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dev_w, decode_in[s].weights[l].data(),
                                  static_cast<size_t>(kTopK) * sizeof(float),
                                  cudaMemcpyHostToDevice, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchLutMoe(
                      &dec_shape, &wdesc, &tables, dev_x,
                      kLiteRtNvidiaLutFloat32,
                      static_cast<const int32_t*>(dev_ids),
                      static_cast<const float*>(dev_w), dev_out,
                      kLiteRtNvidiaLutFloat32, dev_ws, ref_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(ref_decode_cur[s].data(), dev_out,
                                  static_cast<size_t>(kDim) * sizeof(float),
                                  cudaMemcpyDeviceToHost, ref_stream),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaStreamSynchronize(ref_stream), cudaSuccess);
    }
    EXPECT_EQ(cudaStreamDestroy(ref_stream), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_ws), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_out), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_w), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_ids), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_x), cudaSuccess);
    EXPECT_EQ(cudaFree(dev_records), cudaSuccess);
  }

  auto str_dec_eng = BuildLutMoeChainEngine(layers, 1, kTopK, true, "decode");
  ASSERT_TRUE(str_dec_eng.HasValue()) << str_dec_eng.Error().Message();

  LrtWeightStreamingOptions* ws_opts = nullptr;
  ASSERT_EQ(LrtCreateWeightStreamingOptions(&ws_opts), kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsDeviceCacheBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsHostStagingBytes(ws_opts, 0),
            kLiteRtStatusOk);
  ASSERT_EQ(LrtSetWeightStreamingOptionsIoThreads(ws_opts, 4), kLiteRtStatusOk);
  auto opts = MakeLutOptions(layers, ws_opts);
  LrtDestroyWeightStreamingOptions(ws_opts);

  ScopedDevice sdev{interface_};
  LutDispatchFailureDumpGuard diag("MissesInsideCapturedGraphWithLargeRecords",
                                   &sdev.dev, layers[0].external_buffer_id);
  ASSERT_EQ(
      interface_->device_context_create(&runtime_, opts->options, &sdev.dev),
      kLiteRtStatusOk);
  LutContext dec_ctx;
  ASSERT_EQ(dec_ctx.Attach(&runtime_, interface_, sdev.dev, *str_dec_eng,
                           "decode", kLayers, 1, kTopK, kDim),
            kLiteRtStatusOk);

  ASSERT_EQ(interface_->start_metrics_collection(dec_ctx.inv, 1),
            kLiteRtStatusOk);
  for (int s = 0; s < kDecodeSteps; ++s) {
    diag.phase = "decode";
    diag.step = s;
    std::vector<float> got;
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_EQ(dec_ctx.Run(decode_in[s], &got), kLiteRtStatusOk)
        << "decode step=" << s;
    const double step_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    std::fprintf(stderr, "[M17_DISPATCH_GRAPH] step=%d elapsed_ms=%.2f\n", s,
                 step_ms);
    EXPECT_LT(step_ms, 1000.0) << "decode step=" << s;
    ASSERT_EQ(std::memcmp(got.data(), ref_decode_cur[s].data(),
                          got.size() * sizeof(float)),
              0)
        << "decode step=" << s;
  }
  std::fflush(stderr);

  const MetricsMap dec_m = StopAndReadMetrics(interface_, dec_ctx.inv);
  EXPECT_EQ(dec_m.values.at(ws::kMetricCacheMisses),
            kDecodeSteps * kLayers * kTopK);
  EXPECT_EQ(dec_m.values.at(ws::kMetricDoorbells), kDecodeSteps * kLayers);
  EXPECT_EQ(dec_m.values.at(ws::kMetricErrors), 0);
}

}  // namespace
}  // namespace litert::nvidia
