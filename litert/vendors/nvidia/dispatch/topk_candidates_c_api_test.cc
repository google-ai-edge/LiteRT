// Copyright 2026 The ODML Authors. Licensed under the Apache License,
// Version 2.0.

#include "litert/vendors/nvidia/dispatch/topk_candidates_c_api.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ratio>
#include <string>
#include <vector>

#include "cuda_fp16.h"
#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/dispatch/page_lock_test_answers.h"
#include "litert/vendors/nvidia/upload_buffer.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace litert::nvidia {
namespace {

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

struct TestLogits {
  LiteRtTensorBufferType buffer_type = kNvidiaCudaTensorBufferType;
  LiteRtRankedTensorType tensor_type{};
  void* allocation = nullptr;
  size_t allocation_size = 0;
  size_t offset = 0;
  size_t packed_size = 0;
  TestEvent* event = nullptr;
  LiteRtTensorBuffer handle() {
    return reinterpret_cast<LiteRtTensorBuffer>(this);
  }
};

LiteRtRuntimeContext RuntimeContext() {
  LiteRtRuntimeContext context{};
  context.get_environment_options = [](LiteRtEnvironment,
                                       LiteRtEnvironmentOptions*) {
    return kLiteRtStatusErrorNotFound;
  };
  context.get_tensor_buffer_type = [](LiteRtTensorBuffer buffer,
                                      LiteRtTensorBufferType* type) {
    *type = reinterpret_cast<TestLogits*>(buffer)->buffer_type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer buffer,
                                             LiteRtRankedTensorType* type) {
    *type = reinterpret_cast<TestLogits*>(buffer)->tensor_type;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_size = [](LiteRtTensorBuffer buffer, size_t* size) {
    *size = reinterpret_cast<TestLogits*>(buffer)->allocation_size;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_packed_size = [](LiteRtTensorBuffer buffer,
                                             size_t* size) {
    *size = reinterpret_cast<TestLogits*>(buffer)->packed_size;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_offset = [](LiteRtTensorBuffer buffer,
                                        size_t* offset) {
    *offset = reinterpret_cast<TestLogits*>(buffer)->offset;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_custom_tensor_buffer_handle =
      [](LiteRtTensorBuffer buffer, HwMemoryHandle* handle) {
        *handle = reinterpret_cast<TestLogits*>(buffer)->allocation;
        return kLiteRtStatusOk;
      };
  context.has_tensor_buffer_event = [](LiteRtTensorBuffer buffer, bool* has) {
    *has = reinterpret_cast<TestLogits*>(buffer)->event != nullptr;
    return kLiteRtStatusOk;
  };
  context.get_tensor_buffer_event = [](LiteRtTensorBuffer buffer,
                                       LiteRtEvent* event) {
    *event = reinterpret_cast<LiteRtEvent>(
        reinterpret_cast<TestLogits*>(buffer)->event);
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

struct Candidate {
  int32_t id;
  float value;
  bool operator==(const Candidate& other) const {
    return id == other.id && value == other.value;
  }
};

// The k largest by logit then index.
std::vector<Candidate> OrderedTopK(const float* values, int count, int k) {
  std::vector<int32_t> order(count);
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + k, order.end(),
                    [&](int32_t a, int32_t b) {
                      if (values[a] != values[b]) return values[a] > values[b];
                      return a < b;
                    });
  std::vector<Candidate> out;
  for (int i = 0; i < k; ++i) out.push_back({order[i], values[order[i]]});
  return out;
}

class TopKCandidatesCApiTest : public testing::Test {
 protected:
  void SetUp() override {
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtDispatchQueryInterface(kLiteRtInterfaceBasic,
                                           {LITERT_DISPATCH_ABI_VERSION_MAJOR,
                                            LITERT_DISPATCH_ABI_VERSION_MINOR,
                                            LITERT_DISPATCH_ABI_VERSION_PATCH},
                                           &raw_interface),
              kLiteRtStatusOk);
    interface_ = static_cast<const LiteRtDispatchInterface_V1*>(raw_interface);
    ASSERT_NE(interface_, nullptr);
    ASSERT_EQ(interface_->initialize(&runtime_, nullptr, nullptr),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&selector_),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    LiteRtDispatchNvidiaTopKCandidatesDestroy(selector_);
    if (logits_.allocation) cudaFree(logits_.allocation);
    // Do not leave the module pointing to this fixture's runtime function
    // table.
    EXPECT_EQ(interface_->initialize(nullptr, nullptr, nullptr),
              kLiteRtStatusOk);
  }

  void SetLogits(const std::vector<float>& values, int rows, bool fp16,
                 size_t offset = 0) {
    ASSERT_EQ(values.size() % rows, 0);
    if (logits_.allocation) {
      ASSERT_EQ(cudaFree(logits_.allocation), cudaSuccess);
    }
    logits_ = {};
    logits_.tensor_type.element_type =
        fp16 ? kLiteRtElementTypeFloat16 : kLiteRtElementTypeFloat32;
    logits_.tensor_type.layout = LiteRtLayout{
        3, false, {1, rows, static_cast<int32_t>(values.size() / rows)}, {}};
    logits_.packed_size =
        values.size() * (fp16 ? sizeof(__half) : sizeof(float));
    logits_.offset = offset;
    logits_.allocation_size = offset + logits_.packed_size;
    ASSERT_EQ(cudaMalloc(&logits_.allocation, logits_.allocation_size),
              cudaSuccess);
    std::vector<__half> half_values;
    if (fp16) {
      for (float value : values) half_values.push_back(__float2half_rn(value));
    }
    const void* data = fp16 ? static_cast<const void*>(half_values.data())
                            : static_cast<const void*>(values.data());
    ASSERT_EQ(cudaMemcpy(static_cast<uint8_t*>(logits_.allocation) + offset,
                         data, logits_.packed_size, cudaMemcpyHostToDevice),
              cudaSuccess);
    // A copy from pageable memory returns once staged, before the DMA lands;
    // the selector's non-blocking stream must not read the allocation first.
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  LiteRtStatus Select(int rows, int vocab, int k, std::vector<int32_t>& ids,
                      std::vector<float>& values, std::vector<int32_t>& flags) {
    ids.assign(static_cast<size_t>(rows) * k, -7);
    values.assign(static_cast<size_t>(rows) * k, -7.0f);
    flags.assign(rows, -7);
    return LiteRtDispatchNvidiaTopKCandidatesSelect(
        selector_, logits_.handle(), rows, vocab, k, ids.data(), values.data(),
        flags.data());
  }

  std::vector<Candidate> Row(const std::vector<int32_t>& ids,
                             const std::vector<float>& values, int row, int k) {
    std::vector<Candidate> out;
    for (int i = 0; i < k; ++i)
      out.push_back({ids[row * k + i], values[row * k + i]});
    return out;
  }

  LiteRtRuntimeContext runtime_ = RuntimeContext();
  const LiteRtDispatchInterface_V1* interface_ = nullptr;
  LiteRtDispatchNvidiaTopKCandidates selector_ = nullptr;
  TestLogits logits_;
};

std::vector<float> RandomLogits(size_t n, std::mt19937& gen) {
  std::normal_distribution<float> dist(0.0f, 4.0f);
  std::vector<float> values(n);
  for (float& value : values) value = dist(gen);
  return values;
}

constexpr int kVocab = 262144;

TEST_F(TopKCandidatesCApiTest, SelectsEveryRowOfFp32AndFp16Logits) {
  std::mt19937 gen(20261027);
  for (bool fp16 : {false, true}) {
    for (int rows : {1, 4}) {
      std::vector<float> values =
          RandomLogits(static_cast<size_t>(rows) * kVocab, gen);
      if (fp16) {
        for (float& value : values)
          value = __half2float(__float2half_rn(value));
      }
      SetLogits(values, rows, fp16);
      ASSERT_FALSE(HasFatalFailure());
      for (int k : {1, 64, 1024}) {
        std::vector<int32_t> ids;
        std::vector<float> out;
        std::vector<int32_t> flags;
        ASSERT_EQ(Select(rows, kVocab, k, ids, out, flags), kLiteRtStatusOk)
            << "fp16=" << fp16 << " rows=" << rows << " k=" << k;
        for (int row = 0; row < rows; ++row) {
          EXPECT_EQ(flags[row], 0);
          EXPECT_EQ(
              Row(ids, out, row, k),
              OrderedTopK(values.data() + static_cast<size_t>(row) * kVocab,
                          kVocab, k))
              << "fp16=" << fp16 << " rows=" << rows << " k=" << k
              << " row=" << row;
        }
      }
    }
  }
  EXPECT_EQ(LiteRtDispatchNvidiaTopKCandidatesMaxK(), 1024);
}

TEST_F(TopKCandidatesCApiTest, AcceptsAnOffsetViewAndIsDeterministic) {
  std::mt19937 gen(7);
  const std::vector<float> values = RandomLogits(2 * 50000, gen);
  SetLogits(values, 2, /*fp16=*/false, /*offset=*/256);
  ASSERT_FALSE(HasFatalFailure());
  std::vector<int32_t> ids, flags;
  std::vector<float> out;
  ASSERT_EQ(Select(2, 50000, 32, ids, out, flags), kLiteRtStatusOk);
  std::vector<int32_t> again_ids, again_flags;
  std::vector<float> again_out;
  ASSERT_EQ(Select(2, 50000, 32, again_ids, again_out, again_flags),
            kLiteRtStatusOk);
  EXPECT_EQ(ids, again_ids);
  EXPECT_EQ(out, again_out);
  for (int row = 0; row < 2; ++row) {
    EXPECT_EQ(Row(ids, out, row, 32),
              OrderedTopK(values.data() + row * 50000, 50000, 32));
  }
}

TEST_F(TopKCandidatesCApiTest, FlagsARowWithANaN) {
  std::mt19937 gen(11);
  std::vector<float> values = RandomLogits(2 * 4096, gen);
  values[4096 + 9] = std::numeric_limits<float>::quiet_NaN();
  SetLogits(values, 2, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  std::vector<int32_t> ids, flags;
  std::vector<float> out;
  ASSERT_EQ(Select(2, 4096, 8, ids, out, flags), kLiteRtStatusOk);
  EXPECT_EQ(flags[0], 0);
  EXPECT_EQ(flags[1], LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN);
  EXPECT_EQ(Row(ids, out, 0, 8), OrderedTopK(values.data(), 4096, 8));
}

// A constraint's mask reaches CUDA logits through a host lock, and the
// dispatch uploads such a write only when an invocation next reads the
// buffer: the selector has to upload it itself before its kernel reads.
TEST_F(TopKCandidatesCApiTest, SeesHostWritesMadeThroughTheBufferHandlers) {
  LiteRtInterface raw_handlers = nullptr;
  ASSERT_EQ(
      LiteRtDispatchQueryInterface(
          kLiteRtInterfaceCustomTensorBufferHandlers,
          {LITERT_DISPATCH_ABI_VERSION_MAJOR, LITERT_DISPATCH_ABI_VERSION_MINOR,
           LITERT_DISPATCH_ABI_VERSION_PATCH},
          &raw_handlers),
      kLiteRtStatusOk);
  const auto* handlers =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(raw_handlers);
  ASSERT_NE(handlers, nullptr);
  // The default; set so that an environment uploading at unlock still tests
  // the deferred upload.
  ASSERT_EQ(setenv("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1", 1), 0);
  constexpr int kSmallVocab = 4096;
  const size_t bytes = kSmallVocab * sizeof(float);
  LiteRtRankedTensorType type{};
  type.element_type = kLiteRtElementTypeFloat32;
  type.layout = LiteRtLayout{3, false, {1, 1, kSmallVocab}, {}};
  HwMemoryInfoPtr info = nullptr;
  ASSERT_EQ(
      handlers->create_func(nullptr, nullptr, &type,
                            kNvidiaCudaTensorBufferType, bytes, bytes, &info),
      kLiteRtStatusOk);
  ASSERT_NE(info, nullptr);
  ASSERT_EQ(handlers->clear_func(info), kLiteRtStatusOk);
  logits_ = {};
  logits_.tensor_type = type;
  logits_.allocation = info->memory_handle;
  logits_.allocation_size = bytes;
  logits_.packed_size = bytes;
  const auto write_favorites = [&](int first, int second) {
    void* host = nullptr;
    ASSERT_EQ(
        handlers->lock_func(info, kLiteRtTensorBufferLockModeWrite, &host),
        kLiteRtStatusOk);
    std::vector<float> values(kSmallVocab, 0.0f);
    values[first] = 5.0f;
    values[second] = 4.0f;
    std::memcpy(host, values.data(), bytes);
    ASSERT_EQ(handlers->unlock_func(info), kLiteRtStatusOk);
  };
  std::vector<int32_t> ids, flags;
  std::vector<float> out;
  write_favorites(300, 2000);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(Select(1, kSmallVocab, 2, ids, out, flags), kLiteRtStatusOk);
  EXPECT_EQ(ids, (std::vector<int32_t>{300, 2000}));
  EXPECT_EQ(out, (std::vector<float>{5.0f, 4.0f}));
  write_favorites(7, 1);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(Select(1, kSmallVocab, 2, ids, out, flags), kLiteRtStatusOk);
  EXPECT_EQ(ids, (std::vector<int32_t>{7, 1}));
  // The other mode uploads at unlock; the selector sees that write too.
  ASSERT_EQ(setenv("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "0", 1), 0);
  write_favorites(1234, 4000);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(Select(1, kSmallVocab, 2, ids, out, flags), kLiteRtStatusOk);
  EXPECT_EQ(ids, (std::vector<int32_t>{1234, 4000}));
  ASSERT_EQ(setenv("LITERT_NVIDIA_DISPATCH_DEFERRED_UPLOAD", "1", 1), 0);
  // The handlers own the allocation; the fixture must not free it.
  logits_.allocation = nullptr;
  ASSERT_EQ(handlers->destroy_func(info), kLiteRtStatusOk);
}

TEST_F(TopKCandidatesCApiTest, WaitsForProducerEventAndPropagatesWaitFailure) {
  std::mt19937 gen(5);
  const std::vector<float> values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  TestEvent event;
  ASSERT_EQ(cudaEventCreate(&event.cuda_event), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(event.cuda_event, nullptr), cudaSuccess);
  logits_.event = &event;
  std::vector<int32_t> ids, flags;
  std::vector<float> out;
  ASSERT_EQ(Select(1, 4096, 4, ids, out, flags), kLiteRtStatusOk);
  EXPECT_EQ(event.waits, 1);
  EXPECT_EQ(Row(ids, out, 0, 4), OrderedTopK(values.data(), 4096, 4));
  event.wait_status = kLiteRtStatusErrorTimeoutExpired;
  EXPECT_EQ(Select(1, 4096, 4, ids, out, flags),
            kLiteRtStatusErrorTimeoutExpired);
  EXPECT_EQ(event.waits, 2);
  EXPECT_EQ(ids[0], -7) << "nothing written after a failed wait";
  logits_.event = nullptr;
  cudaEventDestroy(event.cuda_event);
}

TEST_F(TopKCandidatesCApiTest, RejectsBadArgumentsAndHostBuffers) {
  std::mt19937 gen(9);
  const std::vector<float> values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  std::vector<int32_t> ids, flags;
  std::vector<float> out;
  EXPECT_EQ(Select(1, 4096, 0, ids, out, flags),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Select(1, 4096, LiteRtDispatchNvidiaTopKCandidatesMaxK() + 1, ids,
                   out, flags),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(Select(2, 2048, 8, ids, out, flags), kLiteRtStatusErrorUnsupported)
      << "the buffer's shape is [1, 1, 4096]";
  EXPECT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                selector_, logits_.handle(), 1, 4096, 8, nullptr, out.data(),
                flags.data()),
            kLiteRtStatusErrorInvalidArgument);
  logits_.buffer_type = kLiteRtTensorBufferTypeHostMemory;
  EXPECT_EQ(Select(1, 4096, 8, ids, out, flags), kLiteRtStatusErrorUnsupported);
  logits_.buffer_type = kNvidiaCudaTensorBufferType;
  logits_.tensor_type.element_type = kLiteRtElementTypeInt8;
  EXPECT_EQ(Select(1, 4096, 8, ids, out, flags), kLiteRtStatusErrorUnsupported);
  logits_.tensor_type.element_type = kLiteRtElementTypeFloat32;
  EXPECT_EQ(Select(1, 4096, 8, ids, out, flags), kLiteRtStatusOk);
  EXPECT_EQ(Row(ids, out, 0, 8), OrderedTopK(values.data(), 4096, 8));
  EXPECT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(TopKCandidatesCApiTest, TiledSwitchMatchesSingleBlockSelection) {
  std::mt19937 gen(20261211);
  LiteRtDispatchNvidiaTopKCandidates single_selector = nullptr;
  LiteRtDispatchNvidiaTopKCandidates tiled_selector = nullptr;
  {
    ScopedEnvVar off("LITERT_NVIDIA_DISPATCH_TILED_TOPK", "0");
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&single_selector),
              kLiteRtStatusOk);
  }
  {
    ScopedEnvVar on("LITERT_NVIDIA_DISPATCH_TILED_TOPK", "1");
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&tiled_selector),
              kLiteRtStatusOk);
  }

  for (bool fp16 : {false, true}) {
    for (int rows : {1, 5}) {
      std::vector<float> values =
          RandomLogits(static_cast<size_t>(rows) * kVocab, gen);
      SetLogits(values, rows, fp16);
      ASSERT_FALSE(HasFatalFailure());
      constexpr int kK = 64;
      const size_t slots = static_cast<size_t>(rows) * kK;
      std::vector<int32_t> single_ids(slots), tiled_ids(slots);
      std::vector<float> single_vals(slots), tiled_vals(slots);
      std::vector<int32_t> single_flags(rows), tiled_flags(rows);
      ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                    single_selector, logits_.handle(), rows, kVocab, kK,
                    single_ids.data(), single_vals.data(), single_flags.data()),
                kLiteRtStatusOk);
      ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                    tiled_selector, logits_.handle(), rows, kVocab, kK,
                    tiled_ids.data(), tiled_vals.data(), tiled_flags.data()),
                kLiteRtStatusOk);
      EXPECT_EQ(single_ids, tiled_ids) << "fp16=" << fp16 << " rows=" << rows;
      EXPECT_EQ(single_vals, tiled_vals) << "fp16=" << fp16 << " rows=" << rows;
      EXPECT_EQ(single_flags, tiled_flags)
          << "fp16=" << fp16 << " rows=" << rows;
    }
  }

  LiteRtDispatchNvidiaTopKCandidatesDestroy(tiled_selector);
  LiteRtDispatchNvidiaTopKCandidatesDestroy(single_selector);
}

TEST_F(TopKCandidatesCApiTest, FusedTopKSwitchMatchesDirectAcrossShapes) {
  std::mt19937 gen(20261212);
  LiteRtDispatchNvidiaTopKCandidates direct_selector = nullptr;
  LiteRtDispatchNvidiaTopKCandidates fused_selector = nullptr;
  {
    ScopedEnvVar off("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&direct_selector),
              kLiteRtStatusOk);
  }
  {
    ScopedEnvVar on("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "1");
    ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&fused_selector),
              kLiteRtStatusOk);
  }

  for (bool fp16 : {false, true}) {
    for (int rows : {1, 5}) {
      constexpr int kCount = 4096;
      const std::vector<float> values =
          RandomLogits(static_cast<size_t>(rows) * kCount, gen);
      SetLogits(values, rows, fp16);
      ASSERT_FALSE(HasFatalFailure());
      for (int k : {1, 8, 64}) {
        const size_t slots = static_cast<size_t>(rows) * k;
        std::vector<int32_t> direct_ids(slots), fused_ids(slots);
        std::vector<float> direct_vals(slots), fused_vals(slots);
        std::vector<int32_t> direct_flags(rows), fused_flags(rows);
        ASSERT_EQ(
            LiteRtDispatchNvidiaTopKCandidatesSelect(
                direct_selector, logits_.handle(), rows, kCount, k,
                direct_ids.data(), direct_vals.data(), direct_flags.data()),
            kLiteRtStatusOk);
        ASSERT_EQ(LiteRtDispatchNvidiaTopKCandidatesSelect(
                      fused_selector, logits_.handle(), rows, kCount, k,
                      fused_ids.data(), fused_vals.data(), fused_flags.data()),
                  kLiteRtStatusOk);
        EXPECT_EQ(direct_ids, fused_ids)
            << "fp16=" << fp16 << " rows=" << rows << " k=" << k;
        EXPECT_EQ(direct_vals, fused_vals)
            << "fp16=" << fp16 << " rows=" << rows << " k=" << k;
        EXPECT_EQ(direct_flags, fused_flags)
            << "fp16=" << fp16 << " rows=" << rows << " k=" << k;
      }
    }
  }

  LiteRtDispatchNvidiaTopKCandidatesDestroy(fused_selector);
  LiteRtDispatchNvidiaTopKCandidatesDestroy(direct_selector);
}

constexpr char kZeroCopyUpload[] = "LITERT_NVIDIA_DISPATCH_ZEROCOPY_UPLOAD";
// "0" makes the host results pageable memory, as they are where the driver
// gives out no page-locked memory for them, memory the device maps included.
constexpr char kPinnedUploadBuffers[] = "LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS";

using Selector =
    std::unique_ptr<void, decltype(&LiteRtDispatchNvidiaTopKCandidatesDestroy)>;

Selector NewSelector(const char* mode) {
  ScopedEnvVar upload(kZeroCopyUpload, mode);
  LiteRtDispatchNvidiaTopKCandidates selector = nullptr;
  EXPECT_EQ(LiteRtDispatchNvidiaTopKCandidatesCreate(&selector),
            kLiteRtStatusOk);
  return {selector, LiteRtDispatchNvidiaTopKCandidatesDestroy};
}

// These selectors only see direct calls: there is no producing invocation.
// Their tests create them with LITERT_NVIDIA_DISPATCH_FUSED_TOPK=0: a selector
// that fuses registers the logits it reads, and counts each later call that
// finds no invocation's candidates as a fallback.
void DestroyAndCheckCounts(Selector& selector, unsigned long long calls,
                           unsigned long long zero_copy) {
  testing::internal::CaptureStderr();
  selector.reset();
  const std::string log = testing::internal::GetCapturedStderr();
  std::fputs(log.c_str(), stderr);
  constexpr char kPrefix[] = "NVIDIA CUDA top-k candidate selection completed ";
  const size_t pos = log.find(kPrefix);
  ASSERT_NE(pos, std::string::npos) << log;
  unsigned long long actual_calls, actual_zero_copy;
  const int parsed = std::sscanf(
      log.c_str() + pos + sizeof(kPrefix) - 1,
      "%llu calls (fused top-k: 0 taken, 0 fallbacks), %llu zero-copy",
      &actual_calls, &actual_zero_copy);
  ASSERT_EQ(parsed, 2) << log;
  EXPECT_EQ(actual_calls, calls);
  EXPECT_EQ(actual_zero_copy, zero_copy);
}

struct Selection {
  LiteRtStatus status;
  std::vector<int32_t> ids;
  std::vector<float> values;
  std::vector<int32_t> flags;
};

Selection SelectWithMode(const Selector& selector, const char* mode,
                         LiteRtTensorBuffer logits, int rows, int vocab,
                         int k) {
  ScopedEnvVar upload(kZeroCopyUpload, mode);
  Selection result;
  result.ids.assign(rows * k, -7);
  result.values.assign(rows * k, -7.0f);
  result.flags.assign(rows, -7);
  result.status = LiteRtDispatchNvidiaTopKCandidatesSelect(
      selector.get(), logits, rows, vocab, k, result.ids.data(),
      result.values.data(), result.flags.data());
  return result;
}

TEST_F(TopKCandidatesCApiTest, ZeroCopyMatchesCopiesAcrossResultBufferGrowth) {
  constexpr struct {
    int rows;
    int k;
  } kShapes[] = {{1, 1}, {1, 64}, {5, 64}, {5, 819}, {5, 820}, {1, 64}};
  // The mapped results below are page-locked memory.
  ScopedEnvVar page_locked(kPinnedUploadBuffers, "1");
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  for (const char* tiled : {"0", "1"}) {
    ScopedEnvVar tiling("LITERT_NVIDIA_DISPATCH_TILED_TOPK", tiled);
    for (bool fp16 : {false, true}) {
      SCOPED_TRACE(testing::Message() << "tiled=" << tiled << " fp16=" << fp16);
      std::mt19937 gen(51);
      auto mapped = NewSelector("1");
      auto copied = NewSelector("0");
      for (auto [rows, k] : kShapes) {
        SCOPED_TRACE(testing::Message() << "rows=" << rows << " k=" << k);
        auto values = RandomLogits(rows * kVocab, gen);
        if (fp16) {
          for (float& value : values) {
            value = __half2float(__float2half_rn(value));
          }
        }
        SetLogits(values, rows, fp16);
        ASSERT_FALSE(HasFatalFailure());

        const auto a =
            SelectWithMode(mapped, "1", logits_.handle(), rows, kVocab, k);
        const auto b =
            SelectWithMode(copied, "0", logits_.handle(), rows, kVocab, k);
        ASSERT_EQ(a.status, kLiteRtStatusOk);
        ASSERT_EQ(b.status, kLiteRtStatusOk);
        EXPECT_EQ(a.ids, b.ids);
        EXPECT_EQ(a.values, b.values);
        EXPECT_EQ(a.flags, b.flags);
        EXPECT_EQ(a.flags, std::vector<int32_t>(rows, 0));
        for (int row = 0; row < rows; ++row) {
          EXPECT_EQ(Row(a.ids, a.values, row, k),
                    OrderedTopK(values.data() + row * kVocab, kVocab, k))
              << "row=" << row;
        }
      }
      // 5 * 819 * 4 = 16,380 bytes fits; 5 * 820 * 4 = 16,400 does not.
      // The last call reuses the larger, unmapped buffers.
      DestroyAndCheckCounts(mapped, /*calls=*/6, /*zero_copy=*/4);
      DestroyAndCheckCounts(copied, /*calls=*/6, /*zero_copy=*/0);
    }
  }
}

TEST_F(TopKCandidatesCApiTest, ZeroCopyMatchesCopiesWithANanRow) {
  // The mapped results below are page-locked memory.
  ScopedEnvVar page_locked(kPinnedUploadBuffers, "1");
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  auto mapped = NewSelector("1");
  auto copied = NewSelector("0");
  std::mt19937 gen(52);
  auto values = RandomLogits(2 * 4096, gen);
  values[4096 + 9] = std::numeric_limits<float>::quiet_NaN();
  SetLogits(values, 2, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());

  const auto a = SelectWithMode(mapped, "1", logits_.handle(), 2, 4096, 8);
  const auto b = SelectWithMode(copied, "0", logits_.handle(), 2, 4096, 8);
  ASSERT_EQ(a.status, kLiteRtStatusOk);
  ASSERT_EQ(b.status, kLiteRtStatusOk);
  EXPECT_EQ(a.flags, (std::vector<int32_t>{
                         0, LITERT_DISPATCH_NVIDIA_TOPK_CANDIDATES_NAN}));
  EXPECT_EQ(a.flags, b.flags);
  EXPECT_EQ(Row(a.ids, a.values, 0, 8), OrderedTopK(values.data(), 4096, 8));
  EXPECT_EQ(a.ids, b.ids);
  // The flagged row can include the NaN itself, so compare the bits.
  EXPECT_EQ(std::memcmp(a.values.data(), b.values.data(),
                        a.values.size() * sizeof(float)),
            0);
  DestroyAndCheckCounts(mapped, /*calls=*/1, /*zero_copy=*/1);
  DestroyAndCheckCounts(copied, /*calls=*/1, /*zero_copy=*/0);
}

TEST_F(TopKCandidatesCApiTest, ZeroCopySwitchRespectsExistingResultBuffers) {
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  std::mt19937 gen(53);
  const auto values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  // The mapped results below are page-locked memory.
  ScopedEnvVar page_locked(kPinnedUploadBuffers, "1");
  const auto expected = OrderedTopK(values.data(), 4096, 64);
  const auto check = [&](const Selector& selector, const char* mode) {
    const auto result =
        SelectWithMode(selector, mode, logits_.handle(), 1, 4096, 64);
    EXPECT_EQ(result.status, kLiteRtStatusOk);
    EXPECT_EQ(result.flags, std::vector<int32_t>{0});
    EXPECT_EQ(Row(result.ids, result.values, 0, 64), expected);
  };

  auto mapped = NewSelector("1");
  check(mapped, "1");
  check(mapped, "0");
  check(mapped, "1");
  DestroyAndCheckCounts(mapped, /*calls=*/3, /*zero_copy=*/2);

  auto copied = NewSelector("0");
  check(copied, "0");
  check(copied, "1");
  DestroyAndCheckCounts(copied, /*calls=*/2, /*zero_copy=*/0);
}

TEST_F(TopKCandidatesCApiTest, RepeatedlyCreatesAndDestroysZeroCopySelectors) {
  ScopedEnvVar upload(kZeroCopyUpload, "1");
  std::mt19937 gen(54);
  const auto values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  const auto expected = OrderedTopK(values.data(), 4096, 64);
  for (int round = 0; round < 32; ++round) {
    SCOPED_TRACE(round);
    auto selector = NewSelector("1");
    const auto result =
        SelectWithMode(selector, "1", logits_.handle(), 1, 4096, 64);
    ASSERT_EQ(result.status, kLiteRtStatusOk);
    EXPECT_EQ(result.flags, std::vector<int32_t>{0});
    EXPECT_EQ(Row(result.ids, result.values, 0, 64), expected);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Selects with the zero-copy upload as `mode` says and host buffers that are
// allocated, when the call allocates them, as page-locked memory or, with
// `pageable`, as pageable memory: what they are where the driver gives out no
// page-locked memory for them.
Selection SelectWith(const Selector& selector, const char* mode, bool pageable,
                     LiteRtTensorBuffer logits, int rows, int vocab, int k) {
  ScopedEnvVar buffers(kPinnedUploadBuffers, pageable ? "0" : "1");
  return SelectWithMode(selector, mode, logits, rows, vocab, k);
}

// DestroyAndCheckCounts, and whether the selector said that its host results
// were pageable memory with no device addresses.
void DestroyAndCheckKind(Selector& selector, unsigned long long calls,
                         unsigned long long zero_copy, bool pageable) {
  testing::internal::CaptureStderr();
  selector.reset();
  const std::string log = testing::internal::GetCapturedStderr();
  std::fputs(log.c_str(), stderr);
  constexpr char kPrefix[] = "NVIDIA CUDA top-k candidate selection completed ";
  const size_t pos = log.find(kPrefix);
  ASSERT_NE(pos, std::string::npos) << log;
  unsigned long long actual_calls, actual_zero_copy;
  const int parsed = std::sscanf(
      log.c_str() + pos + sizeof(kPrefix) - 1,
      "%llu calls (fused top-k: 0 taken, 0 fallbacks), %llu zero-copy",
      &actual_calls, &actual_zero_copy);
  ASSERT_EQ(parsed, 2) << log;
  EXPECT_EQ(actual_calls, calls);
  EXPECT_EQ(actual_zero_copy, zero_copy);
  EXPECT_EQ(log.find("the host results are pageable memory", pos) !=
                std::string::npos,
            pageable)
      << log;
}

// Host results in pageable memory hold the candidates page-locked ones hold,
// across the growth of the result buffers. They are pageable also where the
// zero-copy upload would have them be host memory the device maps, which is
// page-locked as well: the candidates are then copied to them.
TEST_F(TopKCandidatesCApiTest, PageableResultsMatchPageLockedAcrossGrowth) {
  constexpr struct {
    int rows;
    int k;
  } kShapes[] = {{1, 1}, {1, 64}, {5, 64}, {5, 820}, {1, 64}};
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  for (const char* tiled : {"0", "1"}) {
    ScopedEnvVar tiling("LITERT_NVIDIA_DISPATCH_TILED_TOPK", tiled);
    for (bool fp16 : {false, true}) {
      SCOPED_TRACE(testing::Message() << "tiled=" << tiled << " fp16=" << fp16);
      std::mt19937 gen(56);
      auto locked = NewSelector("0");
      auto pageable = NewSelector("1");
      for (auto [rows, k] : kShapes) {
        SCOPED_TRACE(testing::Message() << "rows=" << rows << " k=" << k);
        auto values = RandomLogits(rows * kVocab, gen);
        if (fp16) {
          for (float& value : values) {
            value = __half2float(__float2half_rn(value));
          }
        }
        SetLogits(values, rows, fp16);
        ASSERT_FALSE(HasFatalFailure());

        const auto a = SelectWith(locked, "0", /*pageable=*/false,
                                  logits_.handle(), rows, kVocab, k);
        const auto b = SelectWith(pageable, "1", /*pageable=*/true,
                                  logits_.handle(), rows, kVocab, k);
        ASSERT_EQ(a.status, kLiteRtStatusOk);
        ASSERT_EQ(b.status, kLiteRtStatusOk);
        EXPECT_EQ(b.ids, a.ids);
        EXPECT_EQ(b.values, a.values);
        EXPECT_EQ(b.flags, a.flags);
        EXPECT_EQ(b.flags, std::vector<int32_t>(rows, 0));
        for (int row = 0; row < rows; ++row) {
          EXPECT_EQ(Row(b.ids, b.values, row, k),
                    OrderedTopK(values.data() + row * kVocab, kVocab, k))
              << "row=" << row;
        }
      }
      DestroyAndCheckKind(locked, /*calls=*/5, /*zero_copy=*/0,
                          /*pageable=*/false);
      DestroyAndCheckKind(pageable, /*calls=*/5, /*zero_copy=*/0,
                          /*pageable=*/true);
    }
  }
}

// Result buffers that grow are replaced by ones of the kind the driver gives
// then, and each set is freed as the kind it is: host memory the device maps,
// pageable memory, mapped memory again, and the other way around.
TEST_F(TopKCandidatesCApiTest, ResultsChangeKindOfHostMemoryAsTheyGrow) {
  constexpr int kCandidates[] = {1, 8, 64};
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  std::mt19937 gen(57);
  const auto values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  for (const bool pageable_first : {false, true}) {
    SCOPED_TRACE(testing::Message() << "pageable_first=" << pageable_first);
    auto selector = NewSelector("1");
    bool pageable = pageable_first;
    for (const int k : kCandidates) {
      SCOPED_TRACE(testing::Message() << "k=" << k);
      const auto result = SelectWith(selector, "1", pageable, logits_.handle(),
                                     1, 4096, k);
      ASSERT_EQ(result.status, kLiteRtStatusOk);
      EXPECT_EQ(result.flags, std::vector<int32_t>{0});
      EXPECT_EQ(Row(result.ids, result.values, 0, k),
                OrderedTopK(values.data(), 4096, k));
      pageable = !pageable;
    }
    // The mapped results were written in place; the last ones tell the kind.
    DestroyAndCheckKind(selector, /*calls=*/3,
                        /*zero_copy=*/pageable_first ? 1 : 2,
                        /*pageable=*/pageable_first);
  }
}

// A driver that refuses page-locked memory for one of the three host
// results, the first, the second or the third, with either status a refusal
// comes with: all three are pageable memory and hold the right candidates,
// the error of the refusal is not left behind, and the driver is not asked
// again, not for larger results and not for another selector's, which would
// have been host memory the device maps.
TEST_F(TopKCandidatesCApiTest, PageLockRefusalLeavesTheHostResultsPageable) {
  ScopedEnvVar page_locked(kPinnedUploadBuffers, "1");
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  std::mt19937 gen(58);
  const auto values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  for (const int status :
       {kCudaErrorMemoryAllocation, kCudaErrorAlreadyMapped}) {
    for (const int refused : {0, 1, 2}) {
      SCOPED_TRACE(testing::Message()
                   << "status=" << status << " refused=" << refused);
      ScopedPageLockAnswers driver(status, /*first_answered=*/refused);
      auto selector = NewSelector("0");
      for (const int k : {8, 64}) {
        SCOPED_TRACE(testing::Message() << "k=" << k);
        const auto result =
            SelectWithMode(selector, "0", logits_.handle(), 1, 4096, k);
        ASSERT_EQ(result.status, kLiteRtStatusOk);
        EXPECT_EQ(result.flags, std::vector<int32_t>{0});
        EXPECT_EQ(Row(result.ids, result.values, 0, k),
                  OrderedTopK(values.data(), 4096, k));
      }
      // The refusal left its error behind, and the selector took it away.
      EXPECT_TRUE(driver.left_error());
      EXPECT_EQ(cudaGetLastError(), cudaSuccess);
      // Asked for the results up to the one that was refused: the ones after
      // it and the larger ones are pageable unasked.
      EXPECT_EQ(driver.requests(), refused + 1);
      EXPECT_EQ(driver.driver_failures(), 0);
      EXPECT_TRUE(PinnedUploadBuffersRefused().load());

      auto mapped = NewSelector("1");
      const auto result =
          SelectWithMode(mapped, "1", logits_.handle(), 1, 4096, 8);
      ASSERT_EQ(result.status, kLiteRtStatusOk);
      EXPECT_EQ(Row(result.ids, result.values, 0, 8),
                OrderedTopK(values.data(), 4096, 8));
      EXPECT_EQ(driver.requests(), refused + 1);
      DestroyAndCheckKind(selector, /*calls=*/2, /*zero_copy=*/0,
                          /*pageable=*/true);
      DestroyAndCheckKind(mapped, /*calls=*/1, /*zero_copy=*/0,
                          /*pageable=*/true);
    }
  }
}

// Any other error of cudaMallocHost, for the first, the second or the third
// host result, fails the call and is not taken for a refusal: the results
// that were page-locked before it are released, nothing is remembered, and
// the call after it asks the driver, is given page-locked memory and
// succeeds.
TEST_F(TopKCandidatesCApiTest,
       AnotherPageLockErrorFailsTheCallAndIsNotRemembered) {
  ScopedEnvVar page_locked(kPinnedUploadBuffers, "1");
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  std::mt19937 gen(59);
  const auto values = RandomLogits(4096, gen);
  SetLogits(values, 1, /*fp16=*/false);
  ASSERT_FALSE(HasFatalFailure());
  for (const int failed : {0, 1, 2}) {
    SCOPED_TRACE(testing::Message() << "failed=" << failed);
    ScopedPageLockAnswers driver(static_cast<int>(cudaErrorInvalidValue),
                                 /*first_answered=*/failed);
    auto selector = NewSelector("0");
    const auto refused =
        SelectWithMode(selector, "0", logits_.handle(), 1, 4096, 8);
    EXPECT_EQ(refused.status, kLiteRtStatusErrorRuntimeFailure);
    EXPECT_EQ(driver.requests(), failed + 1);
    EXPECT_EQ(driver.driver_failures(), 0);
    EXPECT_FALSE(PinnedUploadBuffersRefused().load());
    // The error the failing call left behind is this test's to take away.
    static_cast<void>(cudaGetLastError());

    driver.AskTheDriver();
    const auto result =
        SelectWithMode(selector, "0", logits_.handle(), 1, 4096, 8);
    ASSERT_EQ(result.status, kLiteRtStatusOk);
    EXPECT_EQ(result.flags, std::vector<int32_t>{0});
    EXPECT_EQ(Row(result.ids, result.values, 0, 8),
              OrderedTopK(values.data(), 4096, 8));
    EXPECT_EQ(driver.requests(), 3);
    EXPECT_EQ(driver.driver_failures(), 0);
    EXPECT_FALSE(PinnedUploadBuffersRefused().load());
    DestroyAndCheckKind(selector, /*calls=*/1, /*zero_copy=*/0,
                        /*pageable=*/false);
  }
}

TEST_F(TopKCandidatesCApiTest, ReportsTopKResultTimingWhenRequested) {
  if (std::getenv("LITERT_NVIDIA_TOPK_RESULT_TIMING") == nullptr) return;
  ScopedEnvVar direct("LITERT_NVIDIA_DISPATCH_FUSED_TOPK", "0");
  std::mt19937 gen(55);
  constexpr struct {
    int rows;
    int k;
  } kShapes[] = {{1, 64}, {4, 1024}};
  for (const auto& shape : kShapes) {
    const int rows = shape.rows;
    const int k = shape.k;
    SetLogits(RandomLogits(rows * kVocab, gen), rows, /*fp16=*/false);
    if (HasFatalFailure()) return;
    std::vector<int32_t> ids(rows * k), flags(rows);
    std::vector<float> values(rows * k);
    const auto mean_us = [&](const char* mode) {
      ScopedEnvVar upload(kZeroCopyUpload, mode);
      auto selector = NewSelector(mode);
      const auto select = [&] {
        return LiteRtDispatchNvidiaTopKCandidatesSelect(
            selector.get(), logits_.handle(), rows, kVocab, k, ids.data(),
            values.data(), flags.data());
      };
      // Allocate and warm up outside the measured interval.
      if (select() != kLiteRtStatusOk) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      constexpr int kIterations = 2000;
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < kIterations; ++i) {
        if (select() != kLiteRtStatusOk) {
          return std::numeric_limits<double>::quiet_NaN();
        }
      }
      const std::chrono::duration<double, std::micro> elapsed =
          std::chrono::steady_clock::now() - start;
      return elapsed.count() / kIterations;
    };
    const double copied_us = mean_us("0");
    const double zero_copy_us = mean_us("1");
    std::fprintf(
        stderr,
        "TOPK_RESULT_BENCH rows=%d k=%d copied_us=%.3f zero_copy_us=%.3f\n",
        rows, k, copied_us, zero_copy_us);
  }
}

}  // namespace
}  // namespace litert::nvidia
