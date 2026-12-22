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

#include "litert/vendors/nvidia/dispatch/tensor_buffer_copy_c_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace litert::nvidia {
namespace {

constexpr int kChannels = 48;
constexpr int kTaps = 4;
constexpr int kTokens = kTaps - 1;

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name)) {
      previous_ = prev;
    }
    setenv(name, value, 1);
  }
  ~ScopedEnvVar() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

struct TestEvent {
  cudaEvent_t cuda_event = nullptr;
  LiteRtStatus wait_status = kLiteRtStatusOk;
  int waits = 0;
};

struct TestBuffer {
  LiteRtTensorBufferType buffer_type = kNvidiaCudaTensorBufferType;
  LiteRtRankedTensorType tensor_type{};
  HwMemoryInfoPtr hw_info = nullptr;
  void* device_ptr = nullptr;
  size_t allocation_size = 0;
  size_t packed_size = 0;
  size_t offset = 0;
  std::vector<uint8_t> host_bytes;
  TestEvent* event = nullptr;
  LiteRtTensorBufferHandle registered_handle = 0;

  LiteRtTensorBuffer buffer() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.create_tensor_buffer_requirements =
      LiteRtCreateTensorBufferRequirements;
  context.get_environment_options = [](LiteRtEnvironment,
                                       LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
  };
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer buffer,
                                      LiteRtTensorBufferType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->buffer_type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                             LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<TestBuffer*>(buffer)->tensor_type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = reinterpret_cast<TestBuffer*>(buffer)->allocation_size;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_packed_size = [](LiteRtTensorBuffer buffer,
                                             size_t* size) {
    *size = reinterpret_cast<TestBuffer*>(buffer)->packed_size;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_offset = [](LiteRtTensorBuffer buffer,
                                        size_t* offset) {
    *offset = reinterpret_cast<TestBuffer*>(buffer)->offset;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        auto* buf = reinterpret_cast<TestBuffer*>(buffer);
        if (buf->buffer_type != kNvidiaCudaTensorBufferType) {
          return kLiteRtStatusErrorInvalidArgument;
        }
        *handle = buf->device_ptr;
        return kLiteRtStatusOk;
      };
  context.has_tensor_buffer_event = [](LiteRtTensorBuffer buffer, bool* has) {
    *has = reinterpret_cast<TestBuffer*>(buffer)->event != nullptr;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_event = [](LiteRtTensorBuffer buffer,
                                       LiteRtEvent* event) {
    *event = reinterpret_cast<LiteRtEvent>(
        reinterpret_cast<TestBuffer*>(buffer)->event);
    return kLiteRtStatusOk;
  };
  context.wait_event = [](LiteRtEvent event, int64_t timeout) {
    auto* test_event = reinterpret_cast<TestEvent*>(event);
    EXPECT_EQ(timeout, -1);
    ++test_event->waits;
    if (test_event->wait_status != kLiteRtStatusOk) {
      return test_event->wait_status;
    }
    return cudaEventSynchronize(test_event->cuda_event) == cudaSuccess
               ? kLiteRtStatusOk
               : kLiteRtStatusErrorRuntimeFailure;
  };
  return context;
}

struct DelayGraph {
  quant_test::Graph graph;
  std::vector<float> weight;

  DelayGraph() {
    weight.assign(static_cast<size_t>(kTaps) * kChannels, 0.0f);
    std::fill(weight.begin(), weight.begin() + kChannels, 1.0f);
    const auto f32 = kLiteRtElementTypeFloat32;
    auto& x = graph.Input("x", f32, {1, kTokens, kChannels});
    auto& state = graph.Input("kv_cache_c_0", f32, {1, kTaps - 1, kChannels});
    auto& w = graph.Tensor("weight", f32, {1, kTaps, kChannels});
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(weight.data(), weight.size() * 4));
    auto& y = graph.Tensor("y", f32, {1, kTokens, kChannels});
    auto& state_out =
        graph.Tensor("kv_cache_c_0_out", f32, {1, kTaps - 1, kChannels});
    graph.Composite("odml.short_conv_step",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                    },
                    {&x, &state, &w}, {&y, &state_out});
    graph.Output(y);
    graph.Output(state_out);
  }
};

class TensorBufferCopyCApiTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const LiteRtApiVersion version{LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                   LITERT_DISPATCH_ABI_VERSION_MINOR,
                                   LITERT_DISPATCH_ABI_VERSION_PATCH};
    LiteRtInterface raw_basic = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic, version,
                                           &raw_basic),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_basic);
    ASSERT_NE(interface_, nullptr);

    LiteRtInterface raw_handlers = nullptr;
    ASSERT_EQ(
        LiteRtDispatchQueryInterface(kLiteRtInterfaceCustomTensorBufferHandlers,
                                     version, &raw_handlers),
        kLiteRtStatusOk);
    handlers_ = static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(
        raw_handlers);
    ASSERT_NE(handlers_, nullptr);

    ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    ASSERT_EQ(interface_->device_context_create(&runtime_, nullptr, &device_),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    for (auto& buf : buffers_) {
      if (buf.registered_handle != 0) {
        EXPECT_EQ(
            interface_->unregister_tensor_buffer(device_, buf.registered_handle),
            kLiteRtStatusOk);
      }
    }
    if (device_ != nullptr) {
      EXPECT_EQ(interface_->device_context_destroy(device_), kLiteRtStatusOk);
    }
    for (auto& buf : buffers_) {
      if (buf.hw_info != nullptr) {
        EXPECT_EQ(handlers_->destroy_func(buf.hw_info), kLiteRtStatusOk);
      }
    }
    EXPECT_EQ(interface_->initialize(nullptr, nullptr, nullptr),
              kLiteRtStatusOk);
  }

  TestBuffer* AddCudaBuffer(LiteRtElementType element_type,
                            std::initializer_list<int32_t> dims,
                            bool register_on_device = false,
                            bool transposed_strides = false,
                            size_t override_alloc_bytes = 0) {
    TestBuffer buf;
    buf.buffer_type = kNvidiaCudaTensorBufferType;
    buf.tensor_type.element_type = element_type;
    buf.tensor_type.layout.rank = static_cast<uint32_t>(dims.size());
    std::copy(dims.begin(), dims.end(), buf.tensor_type.layout.dimensions);
    const auto packed = litert::internal::GetNumPackedBytes(buf.tensor_type);
    EXPECT_TRUE(packed.HasValue());
    buf.packed_size = packed.HasValue() ? *packed : 0;
    buf.allocation_size =
        override_alloc_bytes != 0 ? override_alloc_bytes : buf.packed_size;
    if (transposed_strides) {
      EXPECT_TRUE(GetTransposedValueCacheStrides(buf.tensor_type.layout,
                                                 buf.tensor_type.layout.strides));
      buf.tensor_type.layout.has_strides = true;
    }
    EXPECT_EQ(handlers_->create_func(
                  /*device_id=*/0, /*queue_id=*/0, &buf.tensor_type,
                  kNvidiaCudaTensorBufferType, buf.allocation_size,
                  buf.packed_size, &buf.hw_info),
              kLiteRtStatusOk);
    if (buf.hw_info != nullptr) {
      buf.device_ptr = buf.hw_info->memory_handle;
    }
    buffers_.push_back(std::move(buf));
    TestBuffer* added = &buffers_.back();
    if (register_on_device) {
      EXPECT_EQ(interface_->register_tensor_buffer(device_, added->buffer(),
                                                   &added->registered_handle),
                kLiteRtStatusOk);
    }
    return added;
  }

  TestBuffer* AddHostBuffer(LiteRtElementType element_type,
                            std::initializer_list<int32_t> dims) {
    TestBuffer buf;
    buf.buffer_type = kLiteRtTensorBufferTypeHostMemory;
    buf.tensor_type.element_type = element_type;
    buf.tensor_type.layout.rank = static_cast<uint32_t>(dims.size());
    std::copy(dims.begin(), dims.end(), buf.tensor_type.layout.dimensions);
    const auto packed = litert::internal::GetNumPackedBytes(buf.tensor_type);
    EXPECT_TRUE(packed.HasValue());
    buf.packed_size = packed.HasValue() ? *packed : 0;
    buf.allocation_size = buf.packed_size;
    buf.host_bytes.resize(buf.packed_size, 0);
    buffers_.push_back(std::move(buf));
    return &buffers_.back();
  }

  void WriteDeviceBytes(TestBuffer* buf, const std::vector<uint8_t>& bytes) {
    ASSERT_EQ(bytes.size(), buf->packed_size);
    ASSERT_EQ(cudaMemcpy(buf->device_ptr, bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  std::vector<uint8_t> ReadDeviceBytes(TestBuffer* buf) {
    std::vector<uint8_t> out(buf->packed_size);
    EXPECT_EQ(cudaMemcpy(out.data(), buf->device_ptr, out.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  }

  void WriteLockedBytes(TestBuffer* buf, const std::vector<uint8_t>& bytes) {
    ASSERT_EQ(bytes.size(), buf->packed_size);
    void* host = nullptr;
    ASSERT_EQ(handlers_->lock_func(buf->hw_info,
                                   kLiteRtTensorBufferLockModeWrite, &host),
              kLiteRtStatusOk);
    std::memcpy(host, bytes.data(), bytes.size());
    ASSERT_EQ(handlers_->unlock_func(buf->hw_info), kLiteRtStatusOk);
  }

  std::vector<uint8_t> ReadLockedBytes(TestBuffer* buf) {
    void* host = nullptr;
    EXPECT_EQ(handlers_->lock_func(buf->hw_info,
                                   kLiteRtTensorBufferLockModeRead, &host),
              kLiteRtStatusOk);
    std::vector<uint8_t> out(buf->packed_size);
    if (host != nullptr) {
      std::memcpy(out.data(), host, buf->packed_size);
    }
    EXPECT_EQ(handlers_->unlock_func(buf->hw_info), kLiteRtStatusOk);
    return out;
  }

  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  const LiteRtCustomTensorBufferHandlersDef_V1* handlers_ = nullptr;
  LiteRtDispatchDeviceContext device_ = nullptr;
  std::deque<TestBuffer> buffers_;
};

std::vector<uint8_t> Pattern(size_t bytes, uint8_t seed) {
  std::vector<uint8_t> out(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<uint8_t>((seed + i * 37) & 0xff);
  }
  return out;
}

TEST_F(TensorBufferCopyCApiTest, WholeBufferRangedAndSameBufferCopies) {
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(nullptr, 0), kLiteRtStatusOk);

  // Whole-buffer FP32 copy.
  TestBuffer* f32_src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 3, 48});
  TestBuffer* f32_dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 3, 48});
  const auto f32_data = Pattern(f32_src->packed_size, 11);
  WriteDeviceBytes(f32_src, f32_data);
  WriteDeviceBytes(f32_dst, Pattern(f32_dst->packed_size, 99));

  // Unaligned-to-16B ranged FP16 copy (offset 2B, size 30B).
  TestBuffer* f16_src = AddCudaBuffer(kLiteRtElementTypeFloat16, {1, 32});
  TestBuffer* f16_dst = AddCudaBuffer(kLiteRtElementTypeFloat16, {1, 32});
  const auto f16_src_data = Pattern(f16_src->packed_size, 23);
  const auto f16_dst_init = Pattern(f16_dst->packed_size, 101);
  WriteDeviceBytes(f16_src, f16_src_data);
  WriteDeviceBytes(f16_dst, f16_dst_init);

  // Odd-offset INT8 ranged copy (offset 3B -> 5B, size 19B).
  TestBuffer* i8_src = AddCudaBuffer(kLiteRtElementTypeInt8, {1, 37});
  TestBuffer* i8_dst = AddCudaBuffer(kLiteRtElementTypeInt8, {1, 37});
  const auto i8_src_data = Pattern(i8_src->packed_size, 41);
  const auto i8_dst_init = Pattern(i8_dst->packed_size, 173);
  WriteDeviceBytes(i8_src, i8_src_data);
  WriteDeviceBytes(i8_dst, i8_dst_init);

  // Same-buffer disjoint slice copy.
  TestBuffer* self_buf = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  const auto self_init = Pattern(self_buf->packed_size, 67);
  WriteDeviceBytes(self_buf, self_init);

  const LiteRtDispatchNvidiaTensorBufferCopy copies[] = {
      {f32_src->buffer(), 0, f32_dst->buffer(), 0, f32_src->packed_size},
      {f16_src->buffer(), 2, f16_dst->buffer(), 6, 30},
      {i8_src->buffer(), 3, i8_dst->buffer(), 5, 19},
      {self_buf->buffer(), 4, self_buf->buffer(), 36, 20},
  };
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(copies, 4), kLiteRtStatusOk);

  EXPECT_EQ(ReadDeviceBytes(f32_dst), f32_data);

  auto want_f16 = f16_dst_init;
  std::copy_n(f16_src_data.begin() + 2, 30, want_f16.begin() + 6);
  EXPECT_EQ(ReadDeviceBytes(f16_dst), want_f16);

  auto want_i8 = i8_dst_init;
  std::copy_n(i8_src_data.begin() + 3, 19, want_i8.begin() + 5);
  EXPECT_EQ(ReadDeviceBytes(i8_dst), want_i8);

  auto want_self = self_init;
  std::copy_n(self_init.begin() + 4, 20, want_self.begin() + 36);
  EXPECT_EQ(ReadDeviceBytes(self_buf), want_self);
}

TEST_F(TensorBufferCopyCApiTest, MultiBatchAndOverlappingArrayOrder) {
  // 70 disjoint copies (> kLiteRtNvidiaMaxCopies = 64).
  constexpr size_t kNumDisjoint = 70;
  std::vector<TestBuffer*> srcs;
  std::vector<TestBuffer*> dsts;
  std::vector<std::vector<uint8_t>> expected;
  std::vector<LiteRtDispatchNvidiaTensorBufferCopy> disjoint_copies;
  for (size_t i = 0; i < kNumDisjoint; ++i) {
    TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
    TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
    const auto data = Pattern(src->packed_size, static_cast<uint8_t>(i * 3));
    WriteDeviceBytes(src, data);
    WriteDeviceBytes(dst, Pattern(dst->packed_size, 0xaa));
    srcs.push_back(src);
    dsts.push_back(dst);
    expected.push_back(data);
    disjoint_copies.push_back(
        {src->buffer(), 0, dst->buffer(), 0, src->packed_size});
  }
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(disjoint_copies.data(),
                                                  disjoint_copies.size()),
            kLiteRtStatusOk);
  for (size_t i = 0; i < kNumDisjoint; ++i) {
    EXPECT_EQ(ReadDeviceBytes(dsts[i]), expected[i]) << "entry " << i;
  }

  // Overlapping RAW + WAR + WAW sequence and RAR broadcast in one call.
  TestBuffer* a = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* b = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* c = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* d = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* e = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  const auto data_a = Pattern(32, 10);
  const auto data_d = Pattern(32, 80);
  WriteDeviceBytes(a, data_a);
  WriteDeviceBytes(b, Pattern(32, 20));
  WriteDeviceBytes(c, Pattern(32, 30));
  WriteDeviceBytes(d, data_d);
  WriteDeviceBytes(e, Pattern(32, 40));

  const LiteRtDispatchNvidiaTensorBufferCopy ordered[] = {
      {a->buffer(), 0, b->buffer(), 0, 32},   // b = a
      {b->buffer(), 0, c->buffer(), 0, 32},   // c = b (= a) [RAW]
      {d->buffer(), 0, b->buffer(), 0, 16},   // b[0..16) = d[0..16) [WAR/WAW]
      {d->buffer(), 0, e->buffer(), 0, 32},   // e = d [RAR with entry 2]
  };
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(ordered, 4), kLiteRtStatusOk);
  EXPECT_EQ(ReadDeviceBytes(c), data_a);
  EXPECT_EQ(ReadDeviceBytes(e), data_d);
  auto want_b = data_a;
  std::copy_n(data_d.begin(), 16, want_b.begin());
  EXPECT_EQ(ReadDeviceBytes(b), want_b);
}

TEST_F(TensorBufferCopyCApiTest, PendingHostWritesOnSourceAndPartialDst) {
  ScopedEnvVar deferred("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1");
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* src2 = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});

  WriteDeviceBytes(src, Pattern(64, 1));
  WriteDeviceBytes(dst, Pattern(64, 2));
  const auto src2_bytes = Pattern(64, 77);
  WriteDeviceBytes(src2, src2_bytes);

  const auto src_host = Pattern(64, 33);
  const auto dst_host = Pattern(64, 55);
  WriteLockedBytes(src, src_host);
  WriteLockedBytes(dst, dst_host);

  const LiteRtDispatchNvidiaTensorBufferCopy partial{
      src->buffer(), 16, dst->buffer(), 16, 32};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(&partial, 1),
            kLiteRtStatusOk);

  auto want_dst = dst_host;
  std::copy_n(src_host.begin() + 16, 32, want_dst.begin() + 16);
  EXPECT_EQ(ReadDeviceBytes(dst), want_dst);
  EXPECT_EQ(ReadLockedBytes(dst), want_dst);

  // Subsequent device copy supersedes dst's existing host copy cleanly.
  const LiteRtDispatchNvidiaTensorBufferCopy full{
      src2->buffer(), 0, dst->buffer(), 0, 64};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(&full, 1), kLiteRtStatusOk);
  EXPECT_EQ(ReadDeviceBytes(dst), src2_bytes);
  EXPECT_EQ(ReadLockedBytes(dst), src2_bytes);
}

TEST_F(TensorBufferCopyCApiTest, WaitsForProducerEvent) {
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  WriteDeviceBytes(src, Pattern(64, 5));
  WriteDeviceBytes(dst, Pattern(64, 9));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  TestEvent event;
  ASSERT_EQ(cudaEventCreateWithFlags(&event.cuda_event, cudaEventDisableTiming),
            cudaSuccess);
  const auto src_updated = Pattern(64, 123);
  ASSERT_EQ(cudaMemcpyAsync(src->device_ptr, src_updated.data(), 64,
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaEventRecord(event.cuda_event, stream), cudaSuccess);
  src->event = &event;

  const LiteRtDispatchNvidiaTensorBufferCopy copy{
      src->buffer(), 0, dst->buffer(), 0, 64};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(&copy, 1), kLiteRtStatusOk);
  EXPECT_EQ(event.waits, 1);
  EXPECT_EQ(ReadDeviceBytes(dst), src_updated);

  src->event = nullptr;
  EXPECT_EQ(cudaEventDestroy(event.cuda_event), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(TensorBufferCopyCApiTest, InPlaceStateRollbackAndNoHostCopyPrefetch) {
  DelayGraph delay;
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &delay.graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  auto bytecode =
      PackTensorRtBytecode("delay", built->input_names, built->output_names,
                           built->engine.data(), built->engine.size());
  ASSERT_TRUE(bytecode.HasValue()) << bytecode.Error().Message();
  LiteRtMemBuffer bytecode_buffer{};
  bytecode_buffer.fd = -1;
  bytecode_buffer.base_addr = bytecode->data();
  bytecode_buffer.size = bytecode->size();

  TestBuffer* x = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTokens, kChannels},
                                /*register_on_device=*/true);
  TestBuffer* state =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTaps - 1, kChannels},
                    /*register_on_device=*/true);
  TestBuffer* y = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTokens, kChannels},
                                /*register_on_device=*/true);
  TestBuffer* saved_state =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTaps - 1, kChannels});
  TestBuffer* y_copy =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTokens, kChannels});

  LiteRtDispatchInvocationContext context = nullptr;
  ASSERT_EQ(interface_->invocation_context_create(
                &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                &bytecode_buffer, "delay", 2, 2, &context),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 0, x->registered_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 1, state->registered_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 0, y->registered_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 1, state->registered_handle),
            kLiteRtStatusOk);

  const size_t n = x->packed_size / sizeof(float);
  auto make_floats = [n](int base) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
      v[i] = static_cast<float>(base + static_cast<int>(i % 19) - 9);
    }
    return v;
  };
  auto to_bytes = [](const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
  };
  auto from_bytes = [](const std::vector<uint8_t>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  };

  const LiteRtNvidiaShortConvParams conv = {kChannels, kTokens, kTaps,
                                            /*silu=*/0, /*channels_last=*/1};
  const std::vector<float> state0 = make_floats(10);
  const std::vector<float> x1 = make_floats(20);
  const std::vector<float> x2 = make_floats(40);
  const std::vector<float> x3 = make_floats(60);

  std::vector<float> want_y1, want_state1, want_y2, want_state2, want_y3,
      want_state3;
  gated_delta_reference::ShortConv(conv, x1, state0, delay.weight, std::nullopt,
                                   want_y1, want_state1);
  gated_delta_reference::ShortConv(conv, x2, want_state1, delay.weight,
                                   std::nullopt, want_y2, want_state2);
  gated_delta_reference::ShortConv(conv, x3, want_state2, delay.weight,
                                   std::nullopt, want_y3, want_state3);

  // Step 1: advance state0 -> state1, then snapshot state1 and copy y1 on
  // device without ever host-locking y or state.
  WriteDeviceBytes(state, to_bytes(state0));
  WriteDeviceBytes(x, to_bytes(x1));
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaTensorBufferCopy snapshot_copies[] = {
      {state->buffer(), 0, saved_state->buffer(), 0, state->packed_size},
      {y->buffer(), 0, y_copy->buffer(), 0, y->packed_size},
  };
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(snapshot_copies, 2),
            kLiteRtStatusOk);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(y_copy)), want_y1);

  // Step 2: advance state1 -> state2. Because CopyTensorBuffers created no
  // host copy of y, output prefetch must still be off for y.
  WriteDeviceBytes(x, to_bytes(x2));
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(y)), want_y2);

  const std::vector<uint8_t> sentinel = Pattern(y->packed_size, 0x5a);
  WriteDeviceBytes(y, sentinel);
  // First host read lock on y must download live device memory (sentinel), not
  // a prefetched copy of want_y2.
  EXPECT_EQ(ReadLockedBytes(y), sentinel);

  // Control: y now has a pinned host copy, so Step 3 prefetches want_y3 into
  // that host copy and a read lock returns want_y3 even after device overwrite.
  WriteDeviceBytes(x, to_bytes(x3));
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  WriteDeviceBytes(y, Pattern(y->packed_size, 0xa5));
  EXPECT_EQ(from_bytes(ReadLockedBytes(y)), want_y3);

  // Roll back the in-place state with fixed bindings and replay Step 2.
  const LiteRtDispatchNvidiaTensorBufferCopy rollback{
      saved_state->buffer(), 0, state->buffer(), 0, state->packed_size};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(&rollback, 1),
            kLiteRtStatusOk);
  WriteDeviceBytes(x, to_bytes(x2));
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(y)), want_y2);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(state)), want_state2);

  EXPECT_EQ(interface_->invocation_context_destroy(context), kLiteRtStatusOk);
}

TEST_F(TensorBufferCopyCApiTest, ErrorsWriteNothing) {
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  TestBuffer* host = AddHostBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  TestBuffer* strided = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8},
                                      /*register_on_device=*/false,
                                      /*transposed_strides=*/true);
  TestBuffer* half_storage = AddCudaBuffer(
      kLiteRtElementTypeFloat32, {1, 2, 4, 8}, /*register_on_device=*/false,
      /*transposed_strides=*/false, /*override_alloc_bytes=*/128);
  TestBuffer* f16_buf = AddCudaBuffer(kLiteRtElementTypeFloat16, {1, 2, 4, 16});

  const auto src_bytes = Pattern(src->packed_size, 17);
  const auto dst_sentinel = Pattern(dst->packed_size, 211);
  WriteDeviceBytes(src, src_bytes);
  WriteDeviceBytes(dst, dst_sentinel);

  // Host buffer in a mixed batch: Unsupported, valid entry 0 not written.
  const LiteRtDispatchNvidiaTensorBufferCopy with_host[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {host->buffer(), 0, dst->buffer(), 64, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(with_host, 2),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  // Sequence-major strided buffer: Unsupported, nothing written.
  const LiteRtDispatchNvidiaTensorBufferCopy with_strided[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {strided->buffer(), 0, dst->buffer(), 64, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(with_strided, 2),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  // Half-storage FP32-as-FP16 buffer: Unsupported, nothing written.
  const LiteRtDispatchNvidiaTensorBufferCopy with_half[] = {
      {half_storage->buffer(), 0, dst->buffer(), 0, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(with_half, 1),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  // InvalidArgument cases leave entry 0's dst unmodified.
  const LiteRtDispatchNvidiaTensorBufferCopy with_mismatch[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {f16_buf->buffer(), 0, dst->buffer(), 64, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(with_mismatch, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  const LiteRtDispatchNvidiaTensorBufferCopy with_overlap[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {dst->buffer(), 0, dst->buffer(), 32, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(with_overlap, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(nullptr, 1),
            kLiteRtStatusErrorInvalidArgument);
}

// The copies that the caller does not wait for
// (LiteRtDispatchNvidiaCopyTensorBuffersAsync). The counters are the process's:
// the tests compare them before and after.

LiteRtDispatchNvidiaTensorBufferCopyStats CopyStats() {
  LiteRtDispatchNvidiaTensorBufferCopyStats stats{};
  EXPECT_EQ(LiteRtDispatchNvidiaGetTensorBufferCopyStats(&stats),
            kLiteRtStatusOk);
  return stats;
}

TEST_F(TensorBufferCopyCApiTest, AsyncWholeBufferRangedAndSameBufferCopies) {
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(nullptr, 0),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);

  TestBuffer* f32_src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 3, 48});
  TestBuffer* f32_dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 3, 48});
  const auto f32_data = Pattern(f32_src->packed_size, 11);
  WriteDeviceBytes(f32_src, f32_data);
  WriteDeviceBytes(f32_dst, Pattern(f32_dst->packed_size, 99));

  TestBuffer* f16_src = AddCudaBuffer(kLiteRtElementTypeFloat16, {1, 32});
  TestBuffer* f16_dst = AddCudaBuffer(kLiteRtElementTypeFloat16, {1, 32});
  const auto f16_src_data = Pattern(f16_src->packed_size, 23);
  const auto f16_dst_init = Pattern(f16_dst->packed_size, 101);
  WriteDeviceBytes(f16_src, f16_src_data);
  WriteDeviceBytes(f16_dst, f16_dst_init);

  TestBuffer* i8_src = AddCudaBuffer(kLiteRtElementTypeInt8, {1, 37});
  TestBuffer* i8_dst = AddCudaBuffer(kLiteRtElementTypeInt8, {1, 37});
  const auto i8_src_data = Pattern(i8_src->packed_size, 41);
  const auto i8_dst_init = Pattern(i8_dst->packed_size, 173);
  WriteDeviceBytes(i8_src, i8_src_data);
  WriteDeviceBytes(i8_dst, i8_dst_init);

  TestBuffer* self_buf = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  const auto self_init = Pattern(self_buf->packed_size, 67);
  WriteDeviceBytes(self_buf, self_init);

  const LiteRtDispatchNvidiaTensorBufferCopyStats before = CopyStats();
  const LiteRtDispatchNvidiaTensorBufferCopy copies[] = {
      {f32_src->buffer(), 0, f32_dst->buffer(), 0, f32_src->packed_size},
      {f16_src->buffer(), 2, f16_dst->buffer(), 6, 30},
      {i8_src->buffer(), 3, i8_dst->buffer(), 5, 19},
      {self_buf->buffer(), 4, self_buf->buffer(), 36, 20},
  };
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(copies, 4),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);

  const LiteRtDispatchNvidiaTensorBufferCopyStats after = CopyStats();
  EXPECT_EQ(after.queued_calls - before.queued_calls, 1u);
  EXPECT_EQ(after.queued_copies - before.queued_copies, 4u);
  EXPECT_EQ(after.queued_bytes - before.queued_bytes,
            f32_src->packed_size + 30 + 19 + 20);
  EXPECT_EQ(after.joins - before.joins, 1u);
  EXPECT_EQ(after.blocking_fallbacks - before.blocking_fallbacks, 0u);

  EXPECT_EQ(ReadDeviceBytes(f32_dst), f32_data);

  auto want_f16 = f16_dst_init;
  std::copy_n(f16_src_data.begin() + 2, 30, want_f16.begin() + 6);
  EXPECT_EQ(ReadDeviceBytes(f16_dst), want_f16);

  auto want_i8 = i8_dst_init;
  std::copy_n(i8_src_data.begin() + 3, 19, want_i8.begin() + 5);
  EXPECT_EQ(ReadDeviceBytes(i8_dst), want_i8);

  auto want_self = self_init;
  std::copy_n(self_init.begin() + 4, 20, want_self.begin() + 36);
  EXPECT_EQ(ReadDeviceBytes(self_buf), want_self);

  // Nothing is queued any more: a join has nothing to wait for.
  EXPECT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);
  EXPECT_EQ(CopyStats().joins, after.joins);
  EXPECT_EQ(LiteRtDispatchNvidiaGetTensorBufferCopyStats(nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(TensorBufferCopyCApiTest, AsyncMultiBatchAndOverlappingArrayOrder) {
  // 70 disjoint copies (> kLiteRtNvidiaMaxCopies = 64).
  constexpr size_t kNumDisjoint = 70;
  std::vector<TestBuffer*> dsts;
  std::vector<std::vector<uint8_t>> expected;
  std::vector<LiteRtDispatchNvidiaTensorBufferCopy> disjoint_copies;
  for (size_t i = 0; i < kNumDisjoint; ++i) {
    TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
    TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
    const auto data = Pattern(src->packed_size, static_cast<uint8_t>(i * 3));
    WriteDeviceBytes(src, data);
    WriteDeviceBytes(dst, Pattern(dst->packed_size, 0xaa));
    dsts.push_back(dst);
    expected.push_back(data);
    disjoint_copies.push_back(
        {src->buffer(), 0, dst->buffer(), 0, src->packed_size});
  }
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(disjoint_copies.data(),
                                                       disjoint_copies.size()),
            kLiteRtStatusOk);

  // A second call is queued behind the first one, without a join in between:
  // overlapping RAW + WAR + WAW sequence and RAR broadcast.
  TestBuffer* a = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* b = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* c = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* d = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  TestBuffer* e = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  const auto data_a = Pattern(32, 10);
  const auto data_d = Pattern(32, 80);
  WriteDeviceBytes(a, data_a);
  WriteDeviceBytes(b, Pattern(32, 20));
  WriteDeviceBytes(c, Pattern(32, 30));
  WriteDeviceBytes(d, data_d);
  WriteDeviceBytes(e, Pattern(32, 40));

  const LiteRtDispatchNvidiaTensorBufferCopy ordered[] = {
      {a->buffer(), 0, b->buffer(), 0, 32},  // b = a
      {b->buffer(), 0, c->buffer(), 0, 32},  // c = b (= a) [RAW]
      {d->buffer(), 0, b->buffer(), 0, 16},  // b[0..16) = d[0..16) [WAR/WAW]
      {d->buffer(), 0, e->buffer(), 0, 32},  // e = d [RAR with entry 2]
  };
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(ordered, 4),
            kLiteRtStatusOk);
  // A third one reads what the second one writes.
  TestBuffer* f = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 8});
  WriteDeviceBytes(f, Pattern(32, 50));
  const LiteRtDispatchNvidiaTensorBufferCopy chained{c->buffer(), 0,
                                                     f->buffer(), 0, 32};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&chained, 1),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);

  for (size_t i = 0; i < kNumDisjoint; ++i) {
    EXPECT_EQ(ReadDeviceBytes(dsts[i]), expected[i]) << "entry " << i;
  }
  EXPECT_EQ(ReadDeviceBytes(c), data_a);
  EXPECT_EQ(ReadDeviceBytes(e), data_d);
  EXPECT_EQ(ReadDeviceBytes(f), data_a);
  auto want_b = data_a;
  std::copy_n(data_d.begin(), 16, want_b.begin());
  EXPECT_EQ(ReadDeviceBytes(b), want_b);
}

TEST_F(TensorBufferCopyCApiTest, AsyncCopyIsDoneWhereItCanBeSeen) {
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* other = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  const auto data = Pattern(64, 5);
  const auto other_data = Pattern(64, 7);
  WriteDeviceBytes(src, data);
  WriteDeviceBytes(dst, Pattern(64, 9));
  WriteDeviceBytes(other, other_data);
  const LiteRtDispatchNvidiaTensorBufferCopy copy{src->buffer(), 0,
                                                  dst->buffer(), 0, 64};

  // A lock of a buffer that the copy neither reads nor writes does not wait
  // for it; a lock of its destination does, and reads what was copied.
  LiteRtDispatchNvidiaTensorBufferCopyStats before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(ReadLockedBytes(other), other_data);
  EXPECT_EQ(CopyStats().joins, before.joins);
  EXPECT_EQ(ReadLockedBytes(dst), data);
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);

  // So does a lock of its source.
  WriteDeviceBytes(dst, Pattern(64, 9));
  before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(ReadLockedBytes(src), data);
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);
  EXPECT_EQ(ReadDeviceBytes(dst), data);

  // A clear after the copy wins.
  before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers_->clear_func(dst->hw_info), kLiteRtStatusOk);
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);
  EXPECT_EQ(ReadDeviceBytes(dst), std::vector<uint8_t>(64, 0));

  // The blocking copy comes after the queued one.
  const LiteRtDispatchNvidiaTensorBufferCopy other_copy{other->buffer(), 0,
                                                        dst->buffer(), 0, 64};
  before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffers(&other_copy, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);
  EXPECT_EQ(ReadDeviceBytes(dst), other_data);

  // Destroying a buffer of a queued copy is safe, and leaves the others.
  before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  ASSERT_EQ(handlers_->destroy_func(dst->hw_info), kLiteRtStatusOk);
  dst->hw_info = nullptr;
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);
  EXPECT_EQ(ReadDeviceBytes(src), data);
  EXPECT_EQ(ReadDeviceBytes(other), other_data);
}

TEST_F(TensorBufferCopyCApiTest, AsyncPendingHostWriteTakesTheBlockingPath) {
  ScopedEnvVar deferred("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1");
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  WriteDeviceBytes(src, Pattern(64, 1));
  WriteDeviceBytes(dst, Pattern(64, 2));
  const auto src_host = Pattern(64, 33);
  const auto dst_host = Pattern(64, 55);
  WriteLockedBytes(src, src_host);
  WriteLockedBytes(dst, dst_host);

  const LiteRtDispatchNvidiaTensorBufferCopyStats before = CopyStats();
  const LiteRtDispatchNvidiaTensorBufferCopy partial{src->buffer(), 16,
                                                     dst->buffer(), 16, 32};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&partial, 1),
            kLiteRtStatusOk);
  LiteRtDispatchNvidiaTensorBufferCopyStats after = CopyStats();
  EXPECT_EQ(after.blocking_fallbacks - before.blocking_fallbacks, 1u);
  EXPECT_EQ(after.queued_calls, before.queued_calls);

  auto want_dst = dst_host;
  std::copy_n(src_host.begin() + 16, 32, want_dst.begin() + 16);
  EXPECT_EQ(ReadDeviceBytes(dst), want_dst);
  EXPECT_EQ(ReadLockedBytes(dst), want_dst);

  // With the host writes on the device, the next copy is queued.
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&partial, 1),
            kLiteRtStatusOk);
  after = CopyStats();
  EXPECT_EQ(after.blocking_fallbacks - before.blocking_fallbacks, 1u);
  EXPECT_EQ(after.queued_calls - before.queued_calls, 1u);
  EXPECT_EQ(ReadLockedBytes(dst), want_dst);
}

TEST_F(TensorBufferCopyCApiTest, AsyncWaitsForProducerEvent) {
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 16});
  WriteDeviceBytes(src, Pattern(64, 5));
  WriteDeviceBytes(dst, Pattern(64, 9));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  TestEvent event;
  ASSERT_EQ(cudaEventCreateWithFlags(&event.cuda_event, cudaEventDisableTiming),
            cudaSuccess);
  const auto src_updated = Pattern(64, 123);
  ASSERT_EQ(cudaMemcpyAsync(src->device_ptr, src_updated.data(), 64,
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(cudaEventRecord(event.cuda_event, stream), cudaSuccess);
  src->event = &event;

  const LiteRtDispatchNvidiaTensorBufferCopy copy{src->buffer(), 0,
                                                  dst->buffer(), 0, 64};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&copy, 1),
            kLiteRtStatusOk);
  EXPECT_EQ(event.waits, 1);
  ASSERT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);
  EXPECT_EQ(ReadDeviceBytes(dst), src_updated);

  src->event = nullptr;
  EXPECT_EQ(cudaEventDestroy(event.cuda_event), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(TensorBufferCopyCApiTest, AsyncInPlaceStateRollbackIsSeenByTheNextRun) {
  DelayGraph delay;
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &delay.graph.Get()));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  auto bytecode =
      PackTensorRtBytecode("delay", built->input_names, built->output_names,
                           built->engine.data(), built->engine.size());
  ASSERT_TRUE(bytecode.HasValue()) << bytecode.Error().Message();
  LiteRtMemBuffer bytecode_buffer{};
  bytecode_buffer.fd = -1;
  bytecode_buffer.base_addr = bytecode->data();
  bytecode_buffer.size = bytecode->size();

  TestBuffer* x =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTokens, kChannels},
                    /*register_on_device=*/true);
  TestBuffer* state =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTaps - 1, kChannels},
                    /*register_on_device=*/true);
  TestBuffer* y =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTokens, kChannels},
                    /*register_on_device=*/true);
  TestBuffer* saved_state =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTaps - 1, kChannels});
  TestBuffer* next_x =
      AddCudaBuffer(kLiteRtElementTypeFloat32, {1, kTokens, kChannels});

  LiteRtDispatchInvocationContext context = nullptr;
  ASSERT_EQ(interface_->invocation_context_create(
                &runtime_, device_, kLiteRtDispatchExecutableTypeMlModel,
                &bytecode_buffer, "delay", 2, 2, &context),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 0, x->registered_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_input(context, 1, state->registered_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 0, y->registered_handle),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->attach_output(context, 1, state->registered_handle),
            kLiteRtStatusOk);

  const size_t n = x->packed_size / sizeof(float);
  auto make_floats = [n](int base) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
      v[i] = static_cast<float>(base + static_cast<int>(i % 19) - 9);
    }
    return v;
  };
  auto to_bytes = [](const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
  };
  auto from_bytes = [](const std::vector<uint8_t>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), b.size());
    return v;
  };

  const LiteRtNvidiaShortConvParams conv = {kChannels, kTokens, kTaps,
                                            /*silu=*/0, /*channels_last=*/1};
  const std::vector<float> state0 = make_floats(10);
  const std::vector<float> x1 = make_floats(20);
  const std::vector<float> x2 = make_floats(40);
  const std::vector<float> x3 = make_floats(60);

  std::vector<float> want_y1, want_state1, want_y2, want_state2, want_y3,
      want_state3;
  gated_delta_reference::ShortConv(conv, x1, state0, delay.weight, std::nullopt,
                                   want_y1, want_state1);
  gated_delta_reference::ShortConv(conv, x2, want_state1, delay.weight,
                                   std::nullopt, want_y2, want_state2);
  gated_delta_reference::ShortConv(conv, x3, want_state2, delay.weight,
                                   std::nullopt, want_y3, want_state3);

  // Step 1: state0 -> state1; the state is saved without a wait.
  WriteDeviceBytes(state, to_bytes(state0));
  WriteDeviceBytes(x, to_bytes(x1));
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaTensorBufferCopy save{
      state->buffer(), 0, saved_state->buffer(), 0, state->packed_size};
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(&save, 1),
            kLiteRtStatusOk);

  // Step 2: state1 -> state2. The run, on a stream of its own, overwrites the
  // state that the queued copy reads: it comes after the copy.
  WriteDeviceBytes(x, to_bytes(x2));
  LiteRtDispatchNvidiaTensorBufferCopyStats before = CopyStats();
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(y)), want_y2);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(saved_state)), want_state1);

  // Step 3: state2 -> state3.
  WriteDeviceBytes(x, to_bytes(x3));
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(y)), want_y3);

  // Rolls the state back to state1 and feeds x2 again, both without a wait:
  // the next run reads the copied state and the copied input.
  WriteDeviceBytes(next_x, to_bytes(x2));
  const LiteRtDispatchNvidiaTensorBufferCopy rollback[] = {
      {saved_state->buffer(), 0, state->buffer(), 0, state->packed_size},
      {next_x->buffer(), 0, x->buffer(), 0, x->packed_size},
  };
  before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(rollback, 2),
            kLiteRtStatusOk);
  ASSERT_EQ(interface_->invoke(context), kLiteRtStatusOk);
  const LiteRtDispatchNvidiaTensorBufferCopyStats after = CopyStats();
  EXPECT_EQ(after.queued_calls - before.queued_calls, 1u);
  EXPECT_EQ(after.joins - before.joins, 1u);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(y)), want_y2);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(state)), want_state2);

  // A queued copy is waited for before the context it feeds goes away.
  before = CopyStats();
  ASSERT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(rollback, 2),
            kLiteRtStatusOk);
  EXPECT_EQ(interface_->invocation_context_destroy(context), kLiteRtStatusOk);
  EXPECT_EQ(CopyStats().joins - before.joins, 1u);
  EXPECT_EQ(from_bytes(ReadDeviceBytes(state)), want_state1);
}

TEST_F(TensorBufferCopyCApiTest, AsyncErrorsWriteNothingAndQueueNothing) {
  TestBuffer* src = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  TestBuffer* dst = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  TestBuffer* host = AddHostBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  TestBuffer* strided = AddCudaBuffer(kLiteRtElementTypeFloat32, {1, 2, 4, 8},
                                      /*register_on_device=*/false,
                                      /*transposed_strides=*/true);
  TestBuffer* half_storage = AddCudaBuffer(
      kLiteRtElementTypeFloat32, {1, 2, 4, 8}, /*register_on_device=*/false,
      /*transposed_strides=*/false, /*override_alloc_bytes=*/128);
  TestBuffer* f16_buf = AddCudaBuffer(kLiteRtElementTypeFloat16, {1, 2, 4, 16});

  const auto src_bytes = Pattern(src->packed_size, 17);
  const auto dst_sentinel = Pattern(dst->packed_size, 211);
  WriteDeviceBytes(src, src_bytes);
  WriteDeviceBytes(dst, dst_sentinel);
  const LiteRtDispatchNvidiaTensorBufferCopyStats before = CopyStats();

  // Host buffer in a mixed batch: Unsupported, valid entry 0 not written.
  const LiteRtDispatchNvidiaTensorBufferCopy with_host[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {host->buffer(), 0, dst->buffer(), 64, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(with_host, 2),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  // Sequence-major strided buffer: Unsupported, nothing written.
  const LiteRtDispatchNvidiaTensorBufferCopy with_strided[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {strided->buffer(), 0, dst->buffer(), 64, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(with_strided, 2),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  // Half-storage FP32-as-FP16 buffer: Unsupported, nothing written.
  const LiteRtDispatchNvidiaTensorBufferCopy with_half[] = {
      {half_storage->buffer(), 0, dst->buffer(), 0, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(with_half, 1),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  // InvalidArgument cases leave entry 0's dst unmodified.
  const LiteRtDispatchNvidiaTensorBufferCopy with_mismatch[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {f16_buf->buffer(), 0, dst->buffer(), 64, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(with_mismatch, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  const LiteRtDispatchNvidiaTensorBufferCopy with_overlap[] = {
      {src->buffer(), 0, dst->buffer(), 0, 64},
      {dst->buffer(), 0, dst->buffer(), 32, 64},
  };
  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(with_overlap, 2),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ReadDeviceBytes(dst), dst_sentinel);

  EXPECT_EQ(LiteRtDispatchNvidiaCopyTensorBuffersAsync(nullptr, 1),
            kLiteRtStatusErrorInvalidArgument);

  // None of these was queued, counted as a fallback, or left to wait for.
  const LiteRtDispatchNvidiaTensorBufferCopyStats after = CopyStats();
  EXPECT_EQ(after.queued_calls, before.queued_calls);
  EXPECT_EQ(after.queued_copies, before.queued_copies);
  EXPECT_EQ(after.blocking_fallbacks, before.blocking_fallbacks);
  EXPECT_EQ(LiteRtDispatchNvidiaJoinTensorBufferCopies(), kLiteRtStatusOk);
  EXPECT_EQ(CopyStats().joins, before.joins);
}

}  // namespace
}  // namespace litert::nvidia
