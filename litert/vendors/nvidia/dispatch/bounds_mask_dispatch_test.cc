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

// End-to-end compiler -> TensorRT-RTX engine -> dispatch verification for
// compact INT32 [rows + 1, 2] bounds-mask encoding of large 4D BOOL prefill
// attention masks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace litert::nvidia {
namespace {

constexpr int32_t kKvHeads = 2;
constexpr int32_t kQueryHeads = 8;
constexpr int32_t kTokens = 128;
constexpr int32_t kDepth = 128;
constexpr int32_t kSeq = 32768;  // 128 * 32768 = 4 MiB exact threshold.

// Largest |bounds - BOOL| difference of an FP16 attention output accepted
// while Split-K is on.
//
// Both engines attend to the same keys, but the bounds-mask kernel also clips
// each block's key-tile range to the union of its rows' [lo, hi) bounds before
// Split-K partitions that range. Its partitions therefore start at different
// tiles than the BOOL engine's, every partition restarts the online softmax,
// and the FP16-rounded probabilities accumulate in a different order. The two
// results are equally valid roundings that differ by the order of 1e-4. The
// bound is absolute because an output near zero turns such a difference into
// hundreds of FP16 ULPs, and 2.5e-3 is the FP16 bound that
// prefill_bounded_attention_test uses between Split-K and single-pass launches.
// With Split-K off both engines walk the same tiles in the same order and must
// stay bit-identical.
constexpr float kSplitKMaxAbsDiff = 2.5e-3f;

// Forces prefill Split-K on or off, and restores the
// LITERT_NVIDIA_PREFILL_SPLIT_K setting on destruction. The kernel caches the
// environment variable, so it cannot be toggled through the environment.
class ScopedPrefillSplitK {
 public:
  explicit ScopedPrefillSplitK(bool enabled) {
    LiteRtNvidiaSetPrefillBiasAttentionSplitK(enabled ? 1 : 0);
  }
  ~ScopedPrefillSplitK() { LiteRtNvidiaSetPrefillBiasAttentionSplitK(-1); }

  ScopedPrefillSplitK(const ScopedPrefillSplitK&) = delete;
  ScopedPrefillSplitK& operator=(const ScopedPrefillSplitK&) = delete;
};

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name); prev != nullptr) {
      prev_ = prev;
    }
    if (value != nullptr) {
      setenv(name_.c_str(), value, /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ~ScopedEnvVar() {
    if (prev_.has_value()) {
      setenv(name_.c_str(), prev_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

bool HasCapableGpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    return false;
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return false;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    return false;
  }
  return prop.major >= 8;
}

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffu) - 112;
  const uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0 || exponent >= 31) {
    return static_cast<uint16_t>(sign);
  }
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rem = mantissa & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
    ++half;
  }
  return static_cast<uint16_t>(sign | half);
}

float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  const uint32_t exponent = (half >> 10) & 0x1fu;
  const uint32_t mantissa = half & 0x3ffu;
  if (exponent == 0) {
    const float mag = std::ldexp(static_cast<float>(mantissa), -24);
    return (half & 0x8000u) ? -mag : mag;
  }
  const uint32_t bits =
      exponent == 31 ? sign | 0x7f800000u | (mantissa << 13)
                     : sign | ((exponent + 112) << 23) | (mantissa << 13);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// How two FP16 outputs of the same size differ.
struct OutputDiff {
  size_t n_diff = 0;          // Elements whose bits differ.
  int64_t first_diff = -1;    // Flat index of the first of them, or -1.
  size_t nonfinite = 0;       // Elements that are Inf or NaN in either output.
  float max_abs_diff = 0.0f;  // Over the elements finite in both outputs.
};

std::ostream& operator<<(std::ostream& os, const OutputDiff& diff) {
  return os << "max_abs_diff=" << ::testing::PrintToString(diff.max_abs_diff)
            << " n_diff=" << diff.n_diff << " first_diff=" << diff.first_diff
            << " nonfinite=" << diff.nonfinite;
}

OutputDiff DiffHalfOutputs(const std::vector<uint16_t>& a,
                           const std::vector<uint16_t>& b) {
  OutputDiff diff;
  const size_t count = std::min(a.size(), b.size());
  for (size_t i = 0; i < count; ++i) {
    if (a[i] != b[i]) {
      if (diff.n_diff == 0) {
        diff.first_diff = static_cast<int64_t>(i);
      }
      ++diff.n_diff;
    }
    const float a_value = HalfBitsToFloat(a[i]);
    const float b_value = HalfBitsToFloat(b[i]);
    if (!std::isfinite(a_value) || !std::isfinite(b_value)) {
      ++diff.nonfinite;
      continue;
    }
    diff.max_abs_diff =
        std::max(diff.max_abs_diff, std::fabs(a_value - b_value));
  }
  return diff;
}

struct TestBuffer {
  bool is_host = false;
  void* device_ptr = nullptr;
  std::vector<uint8_t> host_storage;
  LiteRtRankedTensorType type{};
  size_t bytes = 0;
  LiteRtTensorBufferHandle handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext MakeRuntimeContext() {
  LiteRtRuntimeContext context{};
  context.create_tensor_buffer_requirements =
      LiteRtCreateTensorBufferRequirements;
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer buffer,
                                      LiteRtTensorBufferType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->is_host
                ? kLiteRtTensorBufferTypeHostMemory
                : kNvidiaCudaTensorBufferType;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                             LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = reinterpret_cast<TestBuffer*>(buffer)->bytes;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_packed_size = context.get_tensor_buffer_size;
  context.get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_host_memory = [](LiteRtTensorBuffer buffer,
                                             void** host_addr) {
    auto* tb = reinterpret_cast<TestBuffer*>(buffer);
    if (!tb->is_host) {
      return kLiteRtStatusErrorUnsupported;
    }
    *host_addr = tb->host_storage.data();
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        auto* tb = reinterpret_cast<TestBuffer*>(buffer);
        if (tb->is_host) {
          return kLiteRtStatusErrorUnsupported;
        }
        *handle = tb->device_ptr;
        return kLiteRtStatusOk;
      };
  return context;
}

// Grouped depth-128 prefill attention graph:
//   inputs:  0=q, 1=k, 2=v, 3=params, 4=k_cache, 5=v_cache, 6=k_start,
//            7=v_start, 8=mask
//   outputs: 0=attention, 1=k_out, 2=v_out (plus optional 3=mask_cast)
struct PrefillAttentionGraph {
  quant_test::Graph graph;

  explicit PrefillAttentionGraph(int32_t seq,
                                 bool extra_mask_consumer = false) {
    const auto f16 = kLiteRtElementTypeFloat16;
    const auto i32 = kLiteRtElementTypeInt32;
    const auto b = kLiteRtElementTypeBool;
    auto& q = graph.Input("q", f16, {1, kQueryHeads, kTokens, kDepth});
    auto& k = graph.Input("k", f16, {1, kKvHeads, kTokens, kDepth});
    auto& v = graph.Input("v", f16, {1, kKvHeads, kTokens, kDepth});
    auto& params = graph.Input("param_tensor", i32, {1, 1, 1, 7});
    auto& k_cache =
        graph.Input("kv_cache_k_0", f16, {1, kKvHeads, seq, kDepth});
    auto& v_cache =
        graph.Input("kv_cache_v_0", f16, {1, kKvHeads, kDepth, seq});
    auto& k_start = graph.Input("k_start", i32, {4});
    auto& v_start = graph.Input("v_start", i32, {4});
    auto& mask = graph.Input("mask", b, {1, 1, kTokens, seq});

    auto& k_out =
        graph.Tensor("kv_cache_k_0_out", f16, {1, kKvHeads, seq, kDepth});
    auto& v_out =
        graph.Tensor("kv_cache_v_0_out", f16, {1, kKvHeads, kDepth, seq});
    graph.Composite("odml.cache_update",
                    [seq](flexbuffers::Builder* attributes) {
                      attributes->Bool("is_ring_buffer", false);
                      attributes->Int("cache_size", seq);
                      attributes->Int("head_size", kDepth);
                    },
                    {&k, &v, &params, &k_cache, &v_cache, &k_start, &v_start},
                    {&k_out, &v_out});

    auto& attention =
        graph.Tensor("attention", f16, {1, kQueryHeads, kTokens, kDepth});
    graph.Composite("odml.sdpa_transposed",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Bool("from_cache_update", true);
                      attributes->Bool("is_causal", false);
                      attributes->Int("k_ts_idx", 2);
                      attributes->Int("v_ts_idx", 3);
                    },
                    {&q, &k_out, &v_out, &mask, &params}, {&attention});
    graph.Output(attention);
    graph.Output(k_out);
    graph.Output(v_out);

    if (extra_mask_consumer) {
      auto& cast_out = graph.Tensor("mask_as_i32", i32, {1, 1, kTokens, seq});
      graph.Op(kLiteRtOpCodeTflCast, {&mask}, {&cast_out});
      graph.Output(cast_out);
    }
  }
};

class BoundsMaskDispatchTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!HasCapableGpu()) {
      GTEST_SKIP() << "Requires compute capability 8.0 or newer.";
    }
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw_interface),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_interface);
    ASSERT_NE(interface_, nullptr);
    ASSERT_EQ(interface_->device_context_create(&runtime_, nullptr, &device_),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    for (auto& buffer : buffers_) {
      if (buffer.handle != 0) {
        EXPECT_EQ(interface_->unregister_tensor_buffer(device_, buffer.handle),
                  kLiteRtStatusOk);
      }
    }
    if (device_ != nullptr) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    for (auto& buffer : buffers_) {
      if (buffer.device_ptr != nullptr) {
        cudaFree(buffer.device_ptr);
      }
    }
  }

  TestBuffer* AddCudaBuffer(LiteRtElementType element_type,
                            std::initializer_list<int32_t> dims,
                            bool transposed_strides = false) {
    TestBuffer buffer;
    buffer.is_host = false;
    buffer.type.element_type = element_type;
    buffer.type.layout.rank = dims.size();
    std::copy(dims.begin(), dims.end(), buffer.type.layout.dimensions);
    const auto bytes = litert::internal::GetNumPackedBytes(buffer.type);
    EXPECT_TRUE(bytes.HasValue());
    buffer.bytes = bytes ? *bytes : 0;
    if (transposed_strides) {
      EXPECT_TRUE(GetTransposedValueCacheStrides(buffer.type.layout,
                                                 buffer.type.layout.strides));
      buffer.type.layout.has_strides = true;
    }
    EXPECT_EQ(cudaMalloc(&buffer.device_ptr, std::max<size_t>(buffer.bytes, 1)),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(buffer.device_ptr, 0, buffer.bytes), cudaSuccess);
    buffers_.push_back(std::move(buffer));
    TestBuffer* added = &buffers_.back();
    EXPECT_EQ(interface_->register_tensor_buffer(device_, added->buffer(),
                                                 &added->handle),
              kLiteRtStatusOk);
    return added;
  }

  TestBuffer* AddHostBuffer(LiteRtElementType element_type,
                            std::initializer_list<int32_t> dims,
                            size_t override_bytes = 0) {
    TestBuffer buffer;
    buffer.is_host = true;
    buffer.type.element_type = element_type;
    buffer.type.layout.rank = dims.size();
    std::copy(dims.begin(), dims.end(), buffer.type.layout.dimensions);
    const auto bytes = litert::internal::GetNumPackedBytes(buffer.type);
    EXPECT_TRUE(bytes.HasValue());
    buffer.bytes = override_bytes != 0 ? override_bytes : (bytes ? *bytes : 0);
    buffer.host_storage.assign(std::max<size_t>(buffer.bytes, 1), 0u);
    buffers_.push_back(std::move(buffer));
    TestBuffer* added = &buffers_.back();
    EXPECT_EQ(interface_->register_tensor_buffer(device_, added->buffer(),
                                                 &added->handle),
              kLiteRtStatusOk);
    return added;
  }

  template <typename T>
  void UploadCuda(TestBuffer* buffer, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), buffer->bytes);
    ASSERT_EQ(cudaMemcpy(buffer->device_ptr, host.data(), buffer->bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  template <typename T>
  std::vector<T> DownloadCuda(TestBuffer* buffer) {
    std::vector<T> host(buffer->bytes / sizeof(T));
    EXPECT_EQ(cudaMemcpy(host.data(), buffer->device_ptr, buffer->bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  LiteRtRuntimeContext runtime_ = MakeRuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  LiteRtDispatchDeviceContext device_ = nullptr;
  std::deque<TestBuffer> buffers_;
};

TEST_F(BoundsMaskDispatchTest,
       HostMaskFastPathAndDisjointFallbackMatchBoolBaseline) {
  PrefillAttentionGraph bounds_graph(kSeq);
  std::optional<TensorRtBuildResult> bounds_built;
  {
    ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_BOUNDS_MASK", "1");
    auto res = BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &bounds_graph.graph.Get()));
    ASSERT_TRUE(res.HasValue()) << res.Error().Message();
    bounds_built = std::move(*res);
  }
  ASSERT_EQ(bounds_built->input_names.size(), 9u);
  EXPECT_TRUE(IsMaskBoundsInput(bounds_built->input_names[8]))
      << bounds_built->input_names[8];
  EXPECT_EQ(MaskBoundsCols(bounds_built->input_names[8]), kSeq);

  PrefillAttentionGraph bool_graph(kSeq);
  std::optional<TensorRtBuildResult> bool_built;
  {
    ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_BOUNDS_MASK", "0");
    auto res = BuildTensorRtEngine(litert::compiler::Subgraph(
        LrtGetCompilerContext(), &bool_graph.graph.Get()));
    ASSERT_TRUE(res.HasValue()) << res.Error().Message();
    bool_built = std::move(*res);
  }
  ASSERT_EQ(bool_built->input_names.size(), 9u);
  EXPECT_FALSE(IsMaskBoundsInput(bool_built->input_names[8]))
      << bool_built->input_names[8];

  auto bounds_bc = PackTensorRtBytecode(
      "prefill_bounds", bounds_built->input_names, bounds_built->output_names,
      bounds_built->engine.data(), bounds_built->engine.size());
  ASSERT_TRUE(bounds_bc.HasValue()) << bounds_bc.Error().Message();
  auto bool_bc = PackTensorRtBytecode(
      "prefill_bool", bool_built->input_names, bool_built->output_names,
      bool_built->engine.data(), bool_built->engine.size());
  ASSERT_TRUE(bool_bc.HasValue()) << bool_bc.Error().Message();

  // The shape must select Split-K, or the Split-K pass below would only repeat
  // the single-pass comparison.
  ASSERT_GT(
      LiteRtNvidiaPrefillBiasAttentionSplits(
          kKvHeads, (kQueryHeads / kKvHeads) * kTokens, kTokens, kSeq, kDepth),
      1);

  for (const bool split_k : {false, true}) {
    SCOPED_TRACE(split_k ? "split_k=on" : "split_k=off");
    // TensorRT-RTX can capture a CUDA graph at a context's second invoke, which
    // fixes the Split-K launch configuration. Each mode therefore gets its own
    // contexts, created and destroyed while the override is in place.
    const ScopedPrefillSplitK scoped_split_k(split_k);

    LiteRtMemBuffer bounds_mem{};
    bounds_mem.fd = -1;
    bounds_mem.base_addr = bounds_bc->data();
    bounds_mem.size = bounds_bc->size();
    LiteRtMemBuffer bool_mem{};
    bool_mem.fd = -1;
    bool_mem.base_addr = bool_bc->data();
    bool_mem.size = bool_bc->size();
    LiteRtDispatchInvocationContext bounds_ctx = nullptr;
    LiteRtDispatchInvocationContext bool_ctx = nullptr;
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                  &bounds_mem, "prefill_bounds", 9, 3, &bounds_ctx),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->invocation_context_create(
                  &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                  &bool_mem, "prefill_bool", 9, 3, &bool_ctx),
              kLiteRtStatusOk);

    // Bounds-mask input must request HostMemory only (0 B GPU VRAM), while the
    // baseline BOOL input prefers CUDA.
    LiteRtRankedTensorType mask_type{};
    mask_type.element_type = kLiteRtElementTypeBool;
    mask_type.layout.rank = 4;
    mask_type.layout.dimensions[0] = 1;
    mask_type.layout.dimensions[1] = 1;
    mask_type.layout.dimensions[2] = kTokens;
    mask_type.layout.dimensions[3] = kSeq;

    LiteRtTensorBufferRequirements bounds_req = nullptr;
    ASSERT_EQ(interface_->get_input_requirements(bounds_ctx, 8, &mask_type,
                                                 &bounds_req),
              kLiteRtStatusOk);
    int num_types = 0;
    LiteRtTensorBufferType first_type = kLiteRtTensorBufferTypeUnknown;
    ASSERT_EQ(LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(
                  bounds_req, &num_types),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                  bounds_req, 0, &first_type),
              kLiteRtStatusOk);
    EXPECT_EQ(num_types, 1);
    EXPECT_EQ(first_type, kLiteRtTensorBufferTypeHostMemory);
    LiteRtDestroyTensorBufferRequirements(bounds_req);

    LiteRtTensorBufferRequirements bool_req = nullptr;
    ASSERT_EQ(
        interface_->get_input_requirements(bool_ctx, 8, &mask_type, &bool_req),
        kLiteRtStatusOk);
    ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                  bool_req, 0, &first_type),
              kLiteRtStatusOk);
    EXPECT_EQ(first_type, kNvidiaCudaTensorBufferType);
    LiteRtDestroyTensorBufferRequirements(bool_req);

    // Undersized host mask buffer must be rejected at attach_input.
    TestBuffer* undersized_mask =
        AddHostBuffer(kLiteRtElementTypeBool, {1, 1, kTokens, kSeq},
                      static_cast<size_t>(kTokens) * kSeq - 1);
    EXPECT_NE(interface_->attach_input(bounds_ctx, 8, undersized_mask->handle),
              kLiteRtStatusOk);

    // Allocate shared inputs and per-context caches/outputs.
    TestBuffer* q = AddCudaBuffer(kLiteRtElementTypeFloat16,
                                  {1, kQueryHeads, kTokens, kDepth});
    TestBuffer* k = AddCudaBuffer(kLiteRtElementTypeFloat16,
                                  {1, kKvHeads, kTokens, kDepth});
    TestBuffer* v = AddCudaBuffer(kLiteRtElementTypeFloat16,
                                  {1, kKvHeads, kTokens, kDepth});
    TestBuffer* params = AddCudaBuffer(kLiteRtElementTypeInt32, {1, 1, 1, 7});
    TestBuffer* k_start = AddCudaBuffer(kLiteRtElementTypeInt32, {4});
    TestBuffer* v_start = AddCudaBuffer(kLiteRtElementTypeInt32, {4});
    TestBuffer* host_mask =
        AddHostBuffer(kLiteRtElementTypeBool, {1, 1, kTokens, kSeq});

    TestBuffer* k_cache_a =
        AddCudaBuffer(kLiteRtElementTypeFloat16, {1, kKvHeads, kSeq, kDepth});
    TestBuffer* v_cache_a =
        AddCudaBuffer(kLiteRtElementTypeFloat16, {1, kKvHeads, kDepth, kSeq},
                      /*transposed_strides=*/true);
    TestBuffer* out_a = AddCudaBuffer(kLiteRtElementTypeFloat16,
                                      {1, kQueryHeads, kTokens, kDepth});

    TestBuffer* k_cache_b =
        AddCudaBuffer(kLiteRtElementTypeFloat16, {1, kKvHeads, kSeq, kDepth});
    TestBuffer* v_cache_b =
        AddCudaBuffer(kLiteRtElementTypeFloat16, {1, kKvHeads, kDepth, kSeq},
                      /*transposed_strides=*/true);
    TestBuffer* out_b = AddCudaBuffer(kLiteRtElementTypeFloat16,
                                      {1, kQueryHeads, kTokens, kDepth});

    auto attach_all = [&](LiteRtDispatchInvocationContext ctx, TestBuffer* kc,
                          TestBuffer* vc, TestBuffer* out) {
      ASSERT_EQ(interface_->attach_input(ctx, 0, q->handle), kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 1, k->handle), kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 2, v->handle), kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 3, params->handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 4, kc->handle), kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 5, vc->handle), kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 6, k_start->handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 7, v_start->handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_input(ctx, 8, host_mask->handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_output(ctx, 0, out->handle),
                kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_output(ctx, 1, kc->handle), kLiteRtStatusOk);
      ASSERT_EQ(interface_->attach_output(ctx, 2, vc->handle), kLiteRtStatusOk);
    };
    attach_all(bounds_ctx, k_cache_a, v_cache_a, out_a);
    attach_all(bool_ctx, k_cache_b, v_cache_b, out_b);

    // Seed deterministic FP16 Q/K/V values.
    uint32_t state = 0x13579bdfu;
    auto make_fp16 = [&](size_t count, float scale) {
      std::vector<uint16_t> vals(count);
      for (uint16_t& x : vals) {
        state = state * 1664525u + 1013904223u;
        const float raw =
            static_cast<float>((state >> 8) & 0xffffu) / 32768.0f - 1.0f;
        x = FloatToHalfBits(raw * scale);
      }
      return vals;
    };
    UploadCuda(q, make_fp16(q->bytes / 2, 0.35f));
    UploadCuda(k, make_fp16(k->bytes / 2, 0.35f));
    UploadCuda(v, make_fp16(v->bytes / 2, 0.75f));

    // Split-K off: every step must be bit-identical. Split-K on: every step
    // must be finite and within kSplitKMaxAbsDiff, and `bit_exact` steps must
    // still be bit-identical.
    auto run_step = [&](int32_t start, int32_t valid, int32_t active,
                        const char* label, bool bit_exact) {
      UploadCuda(params, std::vector<int32_t>{start, start + valid, active,
                                              valid, 0, 0, 0});
      UploadCuda(k_start, std::vector<int32_t>{0, 0, start, 0});
      UploadCuda(v_start, std::vector<int32_t>{0, 0, 0, start});
      ASSERT_EQ(interface_->invoke(bounds_ctx), kLiteRtStatusOk) << label;
      ASSERT_EQ(interface_->invoke(bool_ctx), kLiteRtStatusOk) << label;
      const std::vector<uint16_t> bounds_out = DownloadCuda<uint16_t>(out_a);
      const std::vector<uint16_t> bool_out = DownloadCuda<uint16_t>(out_b);
      if (bit_exact) {
        EXPECT_EQ(bounds_out, bool_out) << label;
      }
      if (split_k) {
        ASSERT_EQ(bounds_out.size(), bool_out.size()) << label;
        const OutputDiff diff = DiffHalfOutputs(bounds_out, bool_out);
        EXPECT_EQ(diff.nonfinite, 0u) << label << " " << diff;
        EXPECT_LE(diff.max_abs_diff, kSplitKMaxAbsDiff) << label << " " << diff;
      }
    };

    // Step 0: Contiguous causal chunk at [0, 128).
    std::fill(host_mask->host_storage.begin(), host_mask->host_storage.end(),
              0u);
    for (int32_t t = 0; t < kTokens; ++t) {
      for (int32_t j = 0; j <= t; ++j) {
        host_mask->host_storage[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    run_step(/*start=*/0, /*valid=*/128, /*active=*/128, "contiguous_chunk_0",
             /*bit_exact=*/!split_k);

    // Step 1: Contiguous partial chunk (37 valid rows, 91 padded zero rows).
    std::fill(host_mask->host_storage.begin(), host_mask->host_storage.end(),
              0u);
    for (int32_t t = 0; t < 37; ++t) {
      for (int32_t j = 0; j <= 128 + t; ++j) {
        host_mask->host_storage[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    run_step(/*start=*/128, /*valid=*/37, /*active=*/165, "contiguous_partial",
             /*bit_exact=*/!split_k);

    // Step 2: Disjoint non-contiguous mask (triggers transient fallback path).
    // The fallback skips the bounds clip, so both engines partition the same
    // tile range and stay bit-identical in either mode.
    std::fill(host_mask->host_storage.begin(), host_mask->host_storage.end(),
              0u);
    for (int32_t t = 0; t < kTokens; ++t) {
      for (int32_t j = 0; j < 19; ++j) {
        host_mask->host_storage[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
      for (int32_t j = 100; j < 150; ++j) {
        host_mask->host_storage[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    run_step(/*start=*/165, /*valid=*/128, /*active=*/293, "disjoint_fallback",
             /*bit_exact=*/true);

    // Step 3: Return to contiguous fast path on the same context/graph.
    std::fill(host_mask->host_storage.begin(), host_mask->host_storage.end(),
              0u);
    for (int32_t t = 0; t < kTokens; ++t) {
      for (int32_t j = 64; j <= 293 + t; ++j) {
        host_mask->host_storage[static_cast<size_t>(t) * kSeq + j] = 1u;
      }
    }
    run_step(/*start=*/293, /*valid=*/128, /*active=*/421,
             "contiguous_after_fb",
             /*bit_exact=*/!split_k);

    EXPECT_EQ(interface_->invocation_context_destroy(bounds_ctx),
              kLiteRtStatusOk);
    EXPECT_EQ(interface_->invocation_context_destroy(bool_ctx),
              kLiteRtStatusOk);
  }
}

TEST_F(BoundsMaskDispatchTest, SmallMaskAndMixedConsumersStayBool) {
  ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_BOUNDS_MASK", "1");

  // Sliding-window local mask size (cols < 4096 and < 4 MiB) stays BOOL.
  PrefillAttentionGraph local_graph(/*seq=*/3072);
  auto local_built = BuildTensorRtEngine(litert::compiler::Subgraph(
      LrtGetCompilerContext(), &local_graph.graph.Get()));
  ASSERT_TRUE(local_built.HasValue()) << local_built.Error().Message();
  ASSERT_EQ(local_built->input_names.size(), 9u);
  EXPECT_FALSE(IsMaskBoundsInput(local_built->input_names[8]))
      << local_built->input_names[8];

  // A large mask with any non-prefill live consumer (CAST) stays BOOL.
  PrefillAttentionGraph mixed_graph(kSeq, /*extra_mask_consumer=*/true);
  auto mixed_built = BuildTensorRtEngine(litert::compiler::Subgraph(
      LrtGetCompilerContext(), &mixed_graph.graph.Get()));
  ASSERT_TRUE(mixed_built.HasValue()) << mixed_built.Error().Message();
  ASSERT_EQ(mixed_built->input_names.size(), 9u);
  EXPECT_FALSE(IsMaskBoundsInput(mixed_built->input_names[8]))
      << mixed_built->input_names[8];
}

}  // namespace
}  // namespace litert::nvidia
