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

#include "litert/vendors/nvidia/trtllm/hc_inject_norm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/hc_inject_norm_reference.h"

namespace {

namespace ref = litert::nvidia::hc_inject_norm_reference;

struct CudaDeleter {
  void operator()(void* ptr) const { cudaFree(ptr); }
};
using CudaPtr = std::unique_ptr<void, CudaDeleter>;

CudaPtr AllocateCuda(size_t bytes) {
  void* ptr = nullptr;
  const cudaError_t status = cudaMalloc(&ptr, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaPtr(ptr);
}

// A launch: its shape and what it computes. The inject logits are a slice of
// a tensor with `logits_extra` more values before and after them in a row.
struct Case {
  int32_t rows;
  int32_t streams;
  int32_t width;
  int32_t inject;  // LiteRtNvidiaHcInject
  int32_t norm;
  int32_t logits_extra;
  int32_t gate_logit_fp32;
};

std::string Describe(const Case& c) {
  return "rows=" + std::to_string(c.rows) +
         " streams=" + std::to_string(c.streams) +
         " width=" + std::to_string(c.width) +
         " inject=" + std::to_string(c.inject) +
         " norm=" + std::to_string(c.norm) +
         " logits_extra=" + std::to_string(c.logits_extra) +
         " gate_logit_fp32=" + std::to_string(c.gate_logit_fp32);
}

constexpr float kEps = 1e-6f;

LiteRtNvidiaHcInjectNormParams MakeParams(const Case& c) {
  LiteRtNvidiaHcInjectNormParams p = {};
  p.rows = c.rows;
  p.streams = c.streams;
  p.width = c.width;
  p.inject = c.inject;
  p.norm = c.norm;
  p.logits_stride = c.streams + 2 * c.logits_extra;
  p.logits_offset = c.logits_extra;
  p.gate_logit_fp32 = c.gate_logit_fp32;
  p.eps = kEps;
  return p;
}

std::vector<uint16_t> RandomBf16(size_t count, float lo, float hi,
                                 std::mt19937* rng) {
  std::uniform_real_distribution<float> value(lo, hi);
  std::vector<uint16_t> bits(count);
  for (uint16_t& b : bits) b = ref::FloatToBf16Bits(value(*rng));
  return bits;
}

// The host inputs of a case, all of them whatever the case uses.
struct Data {
  Data(const Case& c, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t row_values = static_cast<size_t>(c.rows) * c.width;
    streams = RandomBf16(row_values * c.streams, -4.0f, 4.0f, &rng);
    sub = RandomBf16(row_values, -2.0f, 2.0f, &rng);
    shared = RandomBf16(row_values, -2.0f, 2.0f, &rng);
    inject_logits = RandomBf16(
        static_cast<size_t>(c.rows) * (c.streams + 2 * c.logits_extra), -3.0f,
        3.0f, &rng);
    // The grouped norm's (1 + weight).
    scale =
        RandomBf16(static_cast<size_t>(c.streams) * c.width, 0.5f, 1.5f, &rng);
    std::uniform_real_distribution<float> logit(-4.0f, 4.0f);
    gate_logit.resize(c.rows);
    gate_logit_bf16.resize(c.rows);
    for (int32_t r = 0; r < c.rows; ++r) {
      gate_logit[r] = logit(rng);
      gate_logit_bf16[r] = ref::FloatToBf16Bits(logit(rng));
    }
  }

  std::vector<uint16_t> streams;
  std::vector<uint16_t> sub;
  std::vector<uint16_t> shared;
  std::vector<uint16_t> inject_logits;
  std::vector<uint16_t> scale;
  std::vector<float> gate_logit;          // read with gate_logit_fp32
  std::vector<uint16_t> gate_logit_bf16;  // read without
};

// What a launch writes: the new streams (with an injection) and the normed
// streams (with a norm), empty otherwise.
struct Outputs {
  std::vector<uint16_t> streams_out;
  std::vector<uint16_t> normed_out;
};

Outputs RunReference(const Case& c, const Data& d) {
  const size_t count = static_cast<size_t>(c.rows) * c.streams * c.width;
  ref::Params p;
  p.rows = c.rows;
  p.streams = c.streams;
  p.width = c.width;
  p.inject = c.inject;
  p.norm = c.norm != 0;
  p.logits_stride = c.streams + 2 * c.logits_extra;
  p.logits_offset = c.logits_extra;
  p.eps = kEps;
  std::vector<float> gate_logit = d.gate_logit;
  if (c.gate_logit_fp32 == 0) {
    for (int32_t r = 0; r < c.rows; ++r) {
      gate_logit[r] = ref::Bf16BitsToFloat(d.gate_logit_bf16[r]);
    }
  }
  Outputs out;
  if (c.inject != kLiteRtNvidiaHcInjectNone) out.streams_out.resize(count);
  if (c.norm != 0) out.normed_out.resize(count);
  ref::Eval(p, d.streams.data(), d.sub.data(), d.shared.data(),
            gate_logit.data(), d.inject_logits.data(), d.scale.data(),
            out.streams_out.empty() ? nullptr : out.streams_out.data(),
            out.normed_out.empty() ? nullptr : out.normed_out.data());
  return out;
}

// The device buffers of a case: the inputs it uses (the others are null, so
// a launch that read one would fault) and its outputs between guard values.
class Device {
 public:
  explicit Device(const Case& c)
      : c_(c),
        count_(static_cast<size_t>(c.rows) * c.streams * c.width),
        inject_(c.inject != kLiteRtNvidiaHcInjectNone),
        moe_(c.inject == kLiteRtNvidiaHcInjectMoe) {
    const size_t row_values = static_cast<size_t>(c.rows) * c.width;
    streams_ = AllocateCuda(count_ * sizeof(uint16_t));
    if (inject_) {
      sub_ = AllocateCuda(row_values * sizeof(uint16_t));
      inject_logits_ =
          AllocateCuda(static_cast<size_t>(c.rows) *
                       (c.streams + 2 * c.logits_extra) * sizeof(uint16_t));
      streams_out_ = AllocateCuda((count_ + 2 * kGuard) * sizeof(uint16_t));
    }
    if (moe_) {
      shared_ = AllocateCuda(row_values * sizeof(uint16_t));
      gate_logit_ = AllocateCuda(c.rows * sizeof(float));
    }
    if (c.norm != 0) {
      scale_ = AllocateCuda(static_cast<size_t>(c.streams) * c.width *
                            sizeof(uint16_t));
      normed_out_ = AllocateCuda((count_ + 2 * kGuard) * sizeof(uint16_t));
    }
  }

  // Copies the inputs the case uses and fills the outputs with guard values.
  void Upload(const Data& d) {
    Copy(streams_, d.streams);
    if (inject_) {
      Copy(sub_, d.sub);
      Copy(inject_logits_, d.inject_logits);
      Copy(streams_out_,
           std::vector<uint16_t>(count_ + 2 * kGuard, kGuardBits));
    }
    if (moe_) {
      Copy(shared_, d.shared);
      if (c_.gate_logit_fp32 != 0) {
        Copy(gate_logit_, d.gate_logit);
      } else {
        Copy(gate_logit_, d.gate_logit_bf16);
      }
    }
    if (c_.norm != 0) {
      Copy(scale_, d.scale);
      Copy(normed_out_, std::vector<uint16_t>(count_ + 2 * kGuard, kGuardBits));
    }
  }

  // Enqueues the launch on `stream`; with `in_place` the new streams go over
  // the streams, and with `no_new_streams` (a launch with a norm) they are
  // not written.
  cudaError_t Launch(cudaStream_t stream, bool in_place = false,
                     bool no_new_streams = false) const {
    const LiteRtNvidiaHcInjectNormParams p = MakeParams(c_);
    LiteRtNvidiaHcInjectNormBuffers b = {};
    b.streams = streams_.get();
    b.sub = sub_.get();
    b.shared = shared_.get();
    b.gate_logit = gate_logit_.get();
    b.inject_logits = inject_logits_.get();
    b.scale = scale_.get();
    if (inject_ && !no_new_streams) {
      b.streams_out = in_place ? streams_.get() : Guarded(streams_out_);
    }
    if (c_.norm != 0) b.normed_out = Guarded(normed_out_);
    return LiteRtNvidiaLaunchHcInjectNorm(&p, &b, stream);
  }

  // Checks that a launch without new streams, after Upload(d), wrote neither
  // the streams nor the buffer of the new streams.
  void ExpectNoNewStreams(const Data& d) const {
    std::vector<uint16_t> streams(count_);
    EXPECT_EQ(cudaMemcpy(streams.data(), streams_.get(),
                         count_ * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_TRUE(streams == d.streams) << "streams written";
    const std::vector<uint16_t> unwritten = DownloadGuarded(streams_out_);
    EXPECT_EQ(static_cast<size_t>(
                  std::count(unwritten.begin(), unwritten.end(), kGuardBits)),
              count_)
        << "new streams written";
  }

  // The outputs after the launches on the device have finished, having
  // checked their guard values.
  Outputs Download(bool in_place = false) const {
    Outputs out;
    if (inject_) {
      if (in_place) {
        out.streams_out.resize(count_);
        EXPECT_EQ(cudaMemcpy(out.streams_out.data(), streams_.get(),
                             count_ * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
      } else {
        out.streams_out = DownloadGuarded(streams_out_);
      }
    }
    if (c_.norm != 0) out.normed_out = DownloadGuarded(normed_out_);
    return out;
  }

 private:
  static constexpr size_t kGuard = 64;
  static constexpr uint16_t kGuardBits = 0x5a3c;

  template <typename T>
  static void Copy(const CudaPtr& target, const std::vector<T>& host) {
    EXPECT_EQ(cudaMemcpy(target.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  static void* Guarded(const CudaPtr& buffer) {
    return static_cast<uint16_t*>(buffer.get()) + kGuard;
  }

  std::vector<uint16_t> DownloadGuarded(const CudaPtr& buffer) const {
    std::vector<uint16_t> all(count_ + 2 * kGuard);
    EXPECT_EQ(cudaMemcpy(all.data(), buffer.get(),
                         all.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    size_t touched = 0;
    for (size_t i = 0; i < kGuard; ++i) {
      touched += all[i] != kGuardBits;
      touched += all[kGuard + count_ + i] != kGuardBits;
    }
    EXPECT_EQ(touched, 0u) << "guard values written";
    return std::vector<uint16_t>(all.begin() + kGuard,
                                 all.begin() + kGuard + count_);
  }

  const Case c_;
  const size_t count_;
  const bool inject_;
  const bool moe_;
  CudaPtr streams_;
  CudaPtr sub_;
  CudaPtr shared_;
  CudaPtr gate_logit_;
  CudaPtr inject_logits_;
  CudaPtr scale_;
  CudaPtr streams_out_;
  CudaPtr normed_out_;
};

// The outputs of one launch of the case on the device.
Outputs RunOnDevice(const Case& c, const Data& d, bool in_place = false) {
  Device device(c);
  device.Upload(d);
  EXPECT_EQ(device.Launch(/*stream=*/nullptr, in_place), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return device.Download(in_place);
}

// The first of the values that differ, or -1.
int64_t FirstDifference(const std::vector<uint16_t>& a,
                        const std::vector<uint16_t>& b) {
  if (a.size() != b.size()) return 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) return static_cast<int64_t>(i);
  }
  return -1;
}

void ExpectSameBits(const Outputs& got, const Outputs& expected) {
  EXPECT_EQ(got.streams_out.size(), expected.streams_out.size());
  EXPECT_EQ(got.normed_out.size(), expected.normed_out.size());
  EXPECT_EQ(FirstDifference(got.streams_out, expected.streams_out), -1)
      << "new streams";
  EXPECT_EQ(FirstDifference(got.normed_out, expected.normed_out), -1)
      << "normed streams";
}

// Restores the default block of 256 threads at scope exit.
struct RestoreThreads {
  ~RestoreThreads() { LiteRtNvidiaSetHcInjectNormThreadsForTest(0); }
};

// LiteRtNvidiaSetHcInjectNormGeometryForTest's values.
constexpr int32_t kGeometryAuto = 0;
constexpr int32_t kGeometryStream = 1;
constexpr int32_t kGeometryRow = 2;

// Restores the launch's own choice of its blocks at scope exit.
struct RestoreGeometry {
  ~RestoreGeometry() {
    LiteRtNvidiaSetHcInjectNormGeometryForTest(kGeometryAuto);
  }
};

// The nodes of a captured graph.
size_t NodeCount(cudaGraph_t graph) {
  size_t count = 0;
  EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &count), cudaSuccess);
  return count;
}

constexpr int32_t kNone = kLiteRtNvidiaHcInjectNone;
constexpr int32_t kSub = kLiteRtNvidiaHcInjectSub;
constexpr int32_t kMoe = kLiteRtNvidiaHcInjectMoe;

TEST(HcInjectNormTest, SupportsBoundaries) {
  const Case base = {1, 4, 512, kSub, 1, 0, 0};
  LiteRtNvidiaHcInjectNormParams p = MakeParams(base);
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(nullptr));

  p = MakeParams(base);
  p.rows = 0;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p = MakeParams(base);
  p.streams = 0;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.streams = kLiteRtNvidiaHcInjectNormMaxStreams;
  p.logits_stride = p.streams;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.streams = kLiteRtNvidiaHcInjectNormMaxStreams + 1;
  p.logits_stride = p.streams;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p = MakeParams(base);
  p.width = 0;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.width = 1;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.width = kLiteRtNvidiaHcInjectNormMaxWidth;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.width = kLiteRtNvidiaHcInjectNormMaxWidth + 1;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));

  // An injection, a norm or both; nothing is no launch.
  p = MakeParams(base);
  p.inject = 3;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.inject = -1;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.inject = kMoe;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.norm = 0;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.inject = kNone;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.norm = 1;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));

  // The logits' slice lies within a row of them; without an injection it is
  // not read.
  p = MakeParams(base);
  p.logits_stride = p.streams - 1;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.logits_stride = p.streams + 3;
  p.logits_offset = 3;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.logits_offset = 4;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.logits_offset = -1;
  EXPECT_FALSE(LiteRtNvidiaHcInjectNormSupports(&p));
  p.inject = kNone;
  EXPECT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p));
}

TEST(HcInjectNormTest, RejectsInvalidLaunchArguments) {
  const Case c = {1, 2, 64, kMoe, 1, 0, 0};
  const LiteRtNvidiaHcInjectNormParams p = MakeParams(c);
  auto buffer = AllocateCuda(1024);
  auto other = AllocateCuda(1024);
  auto third = AllocateCuda(1024);
  LiteRtNvidiaHcInjectNormBuffers valid = {};
  valid.streams = buffer.get();
  valid.sub = buffer.get();
  valid.shared = buffer.get();
  valid.gate_logit = buffer.get();
  valid.inject_logits = buffer.get();
  valid.scale = buffer.get();
  valid.streams_out = other.get();
  valid.normed_out = third.get();

  EXPECT_EQ(LiteRtNvidiaLaunchHcInjectNorm(nullptr, &valid, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchHcInjectNorm(&p, nullptr, nullptr),
            cudaErrorInvalidValue);
  LiteRtNvidiaHcInjectNormParams unsupported = p;
  unsupported.width = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchHcInjectNorm(&unsupported, &valid, nullptr),
            cudaErrorInvalidValue);

  // Every buffer the launch uses.
  const auto rejects = [&](void (*clear)(LiteRtNvidiaHcInjectNormBuffers*)) {
    LiteRtNvidiaHcInjectNormBuffers b = valid;
    clear(&b);
    return LiteRtNvidiaLaunchHcInjectNorm(&p, &b, nullptr) ==
           cudaErrorInvalidValue;
  };
  EXPECT_TRUE(rejects(
      [](LiteRtNvidiaHcInjectNormBuffers* b) { b->streams = nullptr; }));
  EXPECT_TRUE(
      rejects([](LiteRtNvidiaHcInjectNormBuffers* b) { b->sub = nullptr; }));
  EXPECT_TRUE(
      rejects([](LiteRtNvidiaHcInjectNormBuffers* b) { b->shared = nullptr; }));
  EXPECT_TRUE(rejects(
      [](LiteRtNvidiaHcInjectNormBuffers* b) { b->gate_logit = nullptr; }));
  EXPECT_TRUE(rejects(
      [](LiteRtNvidiaHcInjectNormBuffers* b) { b->inject_logits = nullptr; }));
  EXPECT_TRUE(
      rejects([](LiteRtNvidiaHcInjectNormBuffers* b) { b->scale = nullptr; }));
  EXPECT_TRUE(rejects(
      [](LiteRtNvidiaHcInjectNormBuffers* b) { b->normed_out = nullptr; }));
  // The normed streams over an input or over the new streams, or new streams
  // over another input (only `streams_out == streams` is allowed).
  EXPECT_TRUE(rejects([](LiteRtNvidiaHcInjectNormBuffers* b) {
    b->normed_out = const_cast<void*>(b->streams);
  }));
  EXPECT_TRUE(rejects([](LiteRtNvidiaHcInjectNormBuffers* b) {
    b->normed_out = b->streams_out;
  }));
  EXPECT_TRUE(rejects([](LiteRtNvidiaHcInjectNormBuffers* b) {
    b->streams_out = const_cast<void*>(b->sub);
  }));
  EXPECT_TRUE(rejects([](LiteRtNvidiaHcInjectNormBuffers* b) {
    b->streams_out = const_cast<void*>(b->scale);
  }));

  // An injection alone with nowhere to write the new streams.
  LiteRtNvidiaHcInjectNormParams inject_only = p;
  inject_only.norm = 0;
  LiteRtNvidiaHcInjectNormBuffers no_output = valid;
  no_output.streams_out = nullptr;
  EXPECT_EQ(LiteRtNvidiaLaunchHcInjectNorm(&inject_only, &no_output, nullptr),
            cudaErrorInvalidValue);
}

// Runs before any other launch, so a fresh process takes its first launch of
// the kernel while a stream captures under cudaStreamCaptureModeGlobal. Every
// replay of the captured launch gives the bits of the host reference for the
// inputs the buffers hold at that replay.
TEST(HcInjectNormTest, CapturedLaunchesReplayBitExact) {
  const std::vector<Case> cases = {
      {1, 4, 2048, kMoe, 1, 3, 1},
      {8, 4, 1000, kSub, 1, 0, 0},
      {3, 2, 384, kNone, 1, 0, 0},
      {2, 8, 96, kSub, 0, 1, 0},
  };
  constexpr int kReplays = 3;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (const Case& c : cases) {
    SCOPED_TRACE(Describe(c));
    Device device(c);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    const cudaError_t launch_status = device.Launch(stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(launch_status, cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    for (int replay = 0; replay < kReplays; ++replay) {
      SCOPED_TRACE(testing::Message() << "replay=" << replay);
      const Data d(c, 100 + 7 * replay + c.width);
      device.Upload(d);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ExpectSameBits(device.Download(), RunReference(c, d));
    }
    EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A launch of a block per row, like one of a block per stream of a row, is
// one node of a graph captured under either mode, and every replay gives the
// bits of the same launch enqueued on the stream and of the host reference
// for the inputs the buffers hold at that replay. Runs before any other
// launch of a block per row, so the first launch of each of those kernels is
// one a stream captures under cudaStreamCaptureModeThreadLocal.
TEST(HcInjectNormTest, CapturedLaunchesOfEitherGeometryReplayBitExact) {
  const RestoreGeometry restore;
  const std::vector<Case> cases = {
      {64, 4, 2048, kMoe, 1, 3, 1}, {16, 4, 1000, kSub, 1, 0, 0},
      {5, 4, 2048, kNone, 1, 0, 0}, {9, 4, 96, kSub, 0, 1, 0},
      {3, 4, 1540, kMoe, 0, 0, 0},
  };
  constexpr int kReplays = 3;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (const int32_t geometry : {kGeometryRow, kGeometryStream}) {
    LiteRtNvidiaSetHcInjectNormGeometryForTest(geometry);
    for (const cudaStreamCaptureMode mode :
         {cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeGlobal}) {
      for (const Case& c : cases) {
        SCOPED_TRACE(Describe(c) + " geometry=" + std::to_string(geometry) +
                     " mode=" + std::to_string(static_cast<int>(mode)));
        Device device(c);
        ASSERT_EQ(cudaStreamBeginCapture(stream, mode), cudaSuccess);
        const cudaError_t launch_status = device.Launch(stream);
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        ASSERT_EQ(launch_status, cudaSuccess);
        EXPECT_EQ(NodeCount(graph), 1u);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        for (int replay = 0; replay < kReplays; ++replay) {
          SCOPED_TRACE(testing::Message() << "replay=" << replay);
          const Data d(c, 500 + 11 * replay + c.width);
          device.Upload(d);
          ASSERT_EQ(device.Launch(stream), cudaSuccess);
          ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
          const Outputs enqueued = device.Download();
          device.Upload(d);
          ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
          ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
          const Outputs replayed = device.Download();
          ExpectSameBits(replayed, enqueued);
          ExpectSameBits(replayed, RunReference(c, d));
        }
        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      }
    }
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// One row, a decode step's and a prefill chunk's; 1, 2, 4 and 8 streams;
// widths under a lane each, a multiple of the lanes, not one, odd, and the
// widest; no injection, a sublayer's, a mixture of experts'; with and without
// the norm; the logits a slice of a wider tensor; the gate logit in either
// type.
const std::vector<Case>& Cases() {
  static const std::vector<Case>* const cases = new std::vector<Case>({
      {1, 1, 1, kSub, 1, 0, 0},
      {1, 1, 37, kNone, 1, 0, 0},
      {1, 2, 255, kSub, 1, 0, 0},
      {1, 4, 256, kSub, 1, 2, 0},
      {1, 4, 257, kMoe, 1, 0, 1},
      {1, 8, 1000, kMoe, 1, 5, 0},
      {1, 4, 2048, kSub, 1, 0, 0},
      {1, 4, 2816, kMoe, 1, 4, 1},
      {1, 4, 2048, kNone, 1, 0, 0},
      {1, 4, 2048, kSub, 0, 0, 0},
      {1, 4, 2048, kMoe, 0, 3, 1},
      {1, 2, kLiteRtNvidiaHcInjectNormMaxWidth, kMoe, 1, 0, 1},
      {8, 4, 2048, kMoe, 1, 0, 1},
      {8, 1, 513, kSub, 1, 1, 0},
      {8, 8, 640, kNone, 1, 0, 0},
      {3, 2, 4095, kMoe, 1, 0, 0},
      {1024, 4, 512, kMoe, 1, 2, 1},
      {1024, 2, 384, kSub, 1, 0, 0},
      {1024, 1, 300, kNone, 1, 0, 0},
  });
  return *cases;
}

TEST(HcInjectNormTest, MatchesHostReferenceBitForBit) {
  uint32_t seed = 1;
  for (const Case& c : Cases()) {
    SCOPED_TRACE(Describe(c));
    const Data d(c, seed++);
    const Outputs expected = RunReference(c, d);
    const Outputs got = RunOnDevice(c, d);
    ExpectSameBits(got, expected);
    // A launch that computes something: its outputs are not their inputs.
    if (c.inject != kNone) {
      EXPECT_NE(FirstDifference(expected.streams_out, d.streams), -1);
    }
    if (c.norm != 0) {
      EXPECT_NE(FirstDifference(expected.normed_out, d.streams), -1);
    }
  }
}

// The order of a stream's sum of squares is a function of its width, not of
// the threads of the block that adds it: 128 threads, two lanes each, give
// the bits of 256.
TEST(HcInjectNormTest, BlockOf128ThreadsGivesTheSameBits) {
  const RestoreThreads restore;
  uint32_t seed = 50;
  for (const Case& c : Cases()) {
    if (c.rows > 8) continue;
    SCOPED_TRACE(Describe(c));
    const Data d(c, seed++);
    LiteRtNvidiaSetHcInjectNormThreadsForTest(128);
    const Outputs narrow = RunOnDevice(c, d);
    LiteRtNvidiaSetHcInjectNormThreadsForTest(0);
    const Outputs wide = RunOnDevice(c, d);
    ExpectSameBits(narrow, wide);
    ExpectSameBits(narrow, RunReference(c, d));
  }
}

// Nor is it a function of the blocks of the launch: a block for each row
// gives the bits of a block for each stream of a row, of the launch's own
// choice and of the host reference, with the new streams in a buffer of
// their own, over the streams, and not written. Every case, also those a
// launch has no block per row for (they keep a block per stream), and more of
// four streams: the fewest rows a launch chooses a block per row for, a
// prefill chunk's, rows and widths that are no multiple of a warp's or the
// lanes', one group of four values, and a second load of only some lanes.
TEST(HcInjectNormTest, RowGeometryGivesTheSameBits) {
  const RestoreGeometry restore;
  std::vector<Case> cases = Cases();
  const std::vector<Case> more = {
      {64, 4, 2048, kMoe, 1, 0, 1},    {1024, 4, 1024, kSub, 1, 0, 0},
      {1024, 4, 2048, kNone, 1, 0, 0}, {130, 4, 516, kMoe, 1, 2, 0},
      {67, 4, 1540, kSub, 1, 1, 0},    {5, 4, 1028, kMoe, 0, 0, 1},
      {3, 4, 4, kMoe, 1, 0, 0},        {70, 4, 2048, kSub, 0, 3, 0},
      {2, 4, 1280, kNone, 1, 0, 0},
  };
  cases.insert(cases.end(), more.begin(), more.end());
  uint32_t seed = 400;
  for (const Case& c : cases) {
    SCOPED_TRACE(Describe(c));
    const Data d(c, seed++);
    const Outputs expected = RunReference(c, d);
    LiteRtNvidiaSetHcInjectNormGeometryForTest(kGeometryStream);
    const Outputs per_stream = RunOnDevice(c, d);
    LiteRtNvidiaSetHcInjectNormGeometryForTest(kGeometryAuto);
    const Outputs chosen = RunOnDevice(c, d);
    LiteRtNvidiaSetHcInjectNormGeometryForTest(kGeometryRow);
    const Outputs per_row = RunOnDevice(c, d);
    ExpectSameBits(per_row, per_stream);
    ExpectSameBits(per_row, chosen);
    ExpectSameBits(per_row, expected);
    if (c.inject == kNone) continue;
    ExpectSameBits(RunOnDevice(c, d, /*in_place=*/true), expected);
    if (c.norm == 0) continue;
    Device device(c);
    device.Upload(d);
    ASSERT_EQ(device.Launch(/*stream=*/nullptr, /*in_place=*/false,
                            /*no_new_streams=*/true),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    device.ExpectNoNewStreams(d);
    EXPECT_EQ(
        FirstDifference(device.Download().normed_out, expected.normed_out), -1)
        << "normed streams without new streams";
  }
}

// The new streams may be written over the streams they come from.
TEST(HcInjectNormTest, InjectsInPlace) {
  const RestoreThreads restore;
  const std::vector<Case> cases = {
      {1, 4, 2048, kSub, 1, 0, 0},
      {8, 4, 1000, kMoe, 1, 2, 1},
      {2, 8, 300, kSub, 0, 0, 0},
      {1, 2, 4096, kMoe, 1, 0, 1},
  };
  uint32_t seed = 80;
  for (const Case& c : cases) {
    for (int32_t threads : {0, 128}) {
      SCOPED_TRACE(Describe(c) + " threads=" + std::to_string(threads));
      LiteRtNvidiaSetHcInjectNormThreadsForTest(threads);
      const Data d(c, seed++);
      ExpectSameBits(RunOnDevice(c, d, /*in_place=*/true), RunReference(c, d));
    }
  }
}

// Buffers not aligned to 8 bytes fall back from the vectorized path to the
// scalar kernel and give the same bits as both the vectorized path and the
// host reference.
TEST(HcInjectNormTest, UnalignedBuffersMatchVectorizedPathBitForBit) {
  const RestoreThreads restore;
  const std::vector<Case> cases = {
      {2, 4, 2048, kMoe, 1, 2, 1},
      {1, 4, 1024, kSub, 1, 0, 0},
      {3, 2, 512, kNone, 1, 0, 0},
  };
  uint32_t seed = 95;
  for (const Case& c : cases) {
    const Data d(c, seed++);
    const Outputs expected = RunReference(c, d);
    const size_t count = static_cast<size_t>(c.rows) * c.streams * c.width;
    const auto upload_shifted = [](const std::vector<uint16_t>& v,
                                   size_t shift) {
      std::vector<uint16_t> padded(v.size() + shift, 0);
      std::copy(v.begin(), v.end(), padded.begin() + shift);
      auto ptr = AllocateCuda(padded.size() * sizeof(uint16_t));
      EXPECT_EQ(
          cudaMemcpy(ptr.get(), padded.data(), padded.size() * sizeof(uint16_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      return ptr;
    };
    const auto d_streams = upload_shifted(d.streams, 1);
    const auto d_sub = upload_shifted(d.sub, 1);
    const auto d_shared = upload_shifted(d.shared, 1);
    const auto d_logits = upload_shifted(d.inject_logits, 0);
    const auto d_scale = upload_shifted(d.scale, 1);
    auto d_gate = AllocateCuda(d.gate_logit.size() * sizeof(float));
    ASSERT_EQ(
        cudaMemcpy(d_gate.get(), d.gate_logit.data(),
                   d.gate_logit.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    auto d_streams_out = AllocateCuda((count + 1) * sizeof(uint16_t));
    auto d_normed_out = AllocateCuda((count + 1) * sizeof(uint16_t));
    for (int32_t threads : {0, 128}) {
      SCOPED_TRACE(Describe(c) + " threads=" + std::to_string(threads));
      LiteRtNvidiaSetHcInjectNormThreadsForTest(threads);
      const LiteRtNvidiaHcInjectNormParams p = MakeParams(c);
      LiteRtNvidiaHcInjectNormBuffers b = {};
      b.streams = static_cast<const uint16_t*>(d_streams.get()) + 1;
      b.sub = static_cast<const uint16_t*>(d_sub.get()) + 1;
      b.shared = static_cast<const uint16_t*>(d_shared.get()) + 1;
      b.gate_logit = d_gate.get();
      b.inject_logits = d_logits.get();
      b.scale = static_cast<const uint16_t*>(d_scale.get()) + 1;
      b.streams_out = c.inject != kNone
                          ? static_cast<uint16_t*>(d_streams_out.get()) + 1
                          : nullptr;
      b.normed_out = c.norm != 0
                         ? static_cast<uint16_t*>(d_normed_out.get()) + 1
                         : nullptr;
      ASSERT_EQ(LiteRtNvidiaLaunchHcInjectNorm(&p, &b, /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Outputs got;
      if (c.inject != kNone) {
        got.streams_out.resize(count);
        ASSERT_EQ(cudaMemcpy(got.streams_out.data(), b.streams_out,
                             count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      if (c.norm != 0) {
        got.normed_out.resize(count);
        ASSERT_EQ(cudaMemcpy(got.normed_out.data(), b.normed_out,
                             count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
      }
      ExpectSameBits(got, expected);
    }
  }
}

// When nothing consumes the updated residual streams, `streams_out` may be
// null while `normed_out` still gets the exact bits of the fused launch.
TEST(HcInjectNormTest, InjectNormAllowsNullStreamsOut) {
  const RestoreThreads restore;
  for (const Case& c : std::vector<Case>{{1, 4, 2048, kSub, 1, 0, 0},
                                         {2, 4, 1024, kMoe, 1, 2, 1},
                                         {1, 2, 257, kSub, 1, 0, 0}}) {
    const Data d(c, 111 + c.width);
    const Outputs expected = RunReference(c, d);
    const size_t count = static_cast<size_t>(c.rows) * c.streams * c.width;
    const auto upload = [](const auto& v) {
      auto ptr = AllocateCuda(v.size() * sizeof(v[0]));
      EXPECT_EQ(cudaMemcpy(ptr.get(), v.data(), v.size() * sizeof(v[0]),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      return ptr;
    };
    const auto d_streams = upload(d.streams);
    const auto d_sub = upload(d.sub);
    const auto d_shared = upload(d.shared);
    const auto d_gate = upload(d.gate_logit);
    const auto d_logits = upload(d.inject_logits);
    const auto d_scale = upload(d.scale);
    auto d_normed_out = AllocateCuda(count * sizeof(uint16_t));
    for (int32_t threads : {0, 128}) {
      SCOPED_TRACE(Describe(c) + " threads=" + std::to_string(threads));
      LiteRtNvidiaSetHcInjectNormThreadsForTest(threads);
      const LiteRtNvidiaHcInjectNormParams p = MakeParams(c);
      LiteRtNvidiaHcInjectNormBuffers b = {};
      b.streams = d_streams.get();
      b.sub = d_sub.get();
      b.shared = c.inject == kMoe ? d_shared.get() : nullptr;
      b.gate_logit = c.inject == kMoe ? d_gate.get() : nullptr;
      b.inject_logits = d_logits.get();
      b.scale = d_scale.get();
      b.streams_out = nullptr;
      b.normed_out = d_normed_out.get();
      ASSERT_EQ(LiteRtNvidiaLaunchHcInjectNorm(&p, &b, /*stream=*/nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> got_normed(count);
      ASSERT_EQ(cudaMemcpy(got_normed.data(), d_normed_out.get(),
                           count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(FirstDifference(got_normed, expected.normed_out), -1);
      // Verify `streams` was not modified.
      std::vector<uint16_t> streams_after(count);
      ASSERT_EQ(cudaMemcpy(streams_after.data(), d_streams.get(),
                           count * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(FirstDifference(streams_after, d.streams), -1);
    }
  }
}

// Whether BF16 bits are a NaN's.
bool IsNanBf16(uint16_t bits) {
  return (bits & 0x7f80) == 0x7f80 && (bits & 0x007f) != 0;
}

// A gate's sigmoid is the double precision one rounded once for every BF16
// value there is, whichever precision the kernel computes it in: 65,536 rows,
// the logit of row r and stream c the BF16 value of bits r + c * 2^14 (every
// stream takes all of them). For the injection's gate, with streams of 0 and
// a sublayer of 1, the new streams are 2 * fl16(sigmoid(logit)); for the
// shared expert's, with experts of 0, a shared expert of 1 and inject logits
// of 0 (gates of 1), they are fl16(sigmoid(logit)) of the row's gate logit, a
// BF16 one and an FP32 one. One stream of a width of 4 takes the vectorized
// kernel of a block per stream, one of a width of 3 the scalar kernel, and
// four streams the kernel of a block per row. A NaN's bits are not compared
// (the reference is of finite values); the infinities' are.
TEST(HcInjectNormTest, SigmoidGatesMatchDoublePrecisionForEveryBf16Input) {
  const RestoreGeometry restore;
  constexpr int32_t kRows = 1 << 16;
  struct Gate {
    const char* label;
    int32_t inject;
    int32_t gate_logit_fp32;
  };
  const Gate gates[] = {
      {"inject", kSub, 0},
      {"moe, a BF16 gate logit", kMoe, 0},
      {"moe, an FP32 gate logit", kMoe, 1},
  };
  struct Blocks {
    int32_t streams;
    int32_t width;
    int32_t geometry;
  };
  const Blocks blocks[] = {
      {1, 4, kGeometryStream},
      {1, 3, kGeometryStream},
      {4, 4, kGeometryRow},
  };
  const uint16_t zero = ref::FloatToBf16Bits(0.0f);
  const uint16_t one = ref::FloatToBf16Bits(1.0f);
  for (const Gate& gate : gates) {
    for (const Blocks& b : blocks) {
      SCOPED_TRACE(testing::Message()
                   << gate.label << ", streams=" << b.streams
                   << " width=" << b.width << " geometry=" << b.geometry);
      LiteRtNvidiaSetHcInjectNormGeometryForTest(b.geometry);
      const bool moe = gate.inject == kMoe;
      const Case c = {kRows,
                      b.streams,
                      b.width,
                      gate.inject,
                      /*norm=*/0,
                      /*logits_extra=*/0,
                      gate.gate_logit_fp32};
      // The bits of the logit whose gate stream `s` of row `r` shows.
      const auto logit_bits = [moe](int32_t r, int32_t s) {
        return static_cast<uint16_t>(moe ? r : r + s * (1 << 14));
      };
      Data d(c, 300);
      std::fill(d.streams.begin(), d.streams.end(), zero);
      std::fill(d.sub.begin(), d.sub.end(), moe ? zero : one);
      std::fill(d.shared.begin(), d.shared.end(), one);
      for (int32_t r = 0; r < kRows; ++r) {
        const auto bits = static_cast<uint16_t>(r);
        for (int32_t s = 0; s < b.streams; ++s) {
          d.inject_logits[static_cast<size_t>(r) * b.streams + s] =
              moe ? zero : logit_bits(r, s);
        }
        d.gate_logit_bf16[r] = bits;
        d.gate_logit[r] = ref::Bf16BitsToFloat(bits);
      }
      const Outputs expected = RunReference(c, d);
      const Outputs got = RunOnDevice(c, d);
      const size_t count = static_cast<size_t>(kRows) * b.streams * b.width;
      ASSERT_EQ(expected.streams_out.size(), count);
      ASSERT_EQ(got.streams_out.size(), count);
      size_t compared = 0;
      size_t differing = 0;
      size_t not_the_gate = 0;
      int32_t first_differing = -1;
      for (int32_t r = 0; r < kRows; ++r) {
        for (int32_t s = 0; s < b.streams; ++s) {
          const uint16_t bits = logit_bits(r, s);
          if (IsNanBf16(bits)) continue;
          ++compared;
          // The value the new streams hold is the gate itself.
          const float sigmoid = ref::SigmoidBf16(ref::Bf16BitsToFloat(bits));
          const uint16_t gate_bits =
              ref::FloatToBf16Bits(moe ? sigmoid : 2.0f * sigmoid);
          bool same = true;
          for (int32_t j = 0; j < b.width; ++j) {
            const size_t index =
                (static_cast<size_t>(r) * b.streams + s) * b.width + j;
            not_the_gate += expected.streams_out[index] != gate_bits;
            same =
                same && got.streams_out[index] == expected.streams_out[index];
          }
          if (!same) {
            ++differing;
            if (first_differing < 0) first_differing = bits;
          }
        }
      }
      // Every BF16 value but the NaNs, 2 * 127 of the 2^16, in every stream.
      EXPECT_EQ(compared, static_cast<size_t>(b.streams) * (65536u - 254u));
      EXPECT_EQ(not_the_gate, 0u);
      EXPECT_EQ(differing, 0u)
          << "first differing logit bits: " << first_differing;
    }
  }
}

// A BF16 value as an integer that orders the values: the distance of two is
// their difference in units in the last place.
int32_t Bf16Order(uint16_t bits) {
  const int32_t magnitude = bits & 0x7fff;
  return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

// The norm's FP32 sum of squares and factor against double precision: with a
// scale of one the normed values are within one BF16 unit in the last place
// of those of a sum and a factor computed in double, and all but a few of
// them are the same.
TEST(HcInjectNormTest, NormIsWithinOneUlpOfDoublePrecision) {
  const std::vector<Case> cases = {
      {8, 4, 2048, kNone, 1, 0, 0},
      {8, 4, 2816, kNone, 1, 0, 0},
      {8, 8, 1000, kNone, 1, 0, 0},
      {64, 2, 384, kNone, 1, 0, 0},
  };
  size_t values = 0;
  size_t differing = 0;
  uint32_t seed = 120;
  for (const Case& c : cases) {
    SCOPED_TRACE(Describe(c));
    Data d(c, seed++);
    std::fill(d.scale.begin(), d.scale.end(), ref::FloatToBf16Bits(1.0f));
    const Outputs got = RunOnDevice(c, d);
    ASSERT_EQ(got.normed_out.size(), d.streams.size());
    int32_t worst = 0;
    for (int32_t group = 0; group < c.rows * c.streams; ++group) {
      const size_t base = static_cast<size_t>(group) * c.width;
      double sum = 0.0;
      for (int32_t j = 0; j < c.width; ++j) {
        const double x = ref::Bf16BitsToFloat(d.streams[base + j]);
        sum += x * x;
      }
      const double factor =
          1.0 / std::sqrt(sum / c.width + static_cast<double>(kEps));
      for (int32_t j = 0; j < c.width; ++j) {
        const double x = ref::Bf16BitsToFloat(d.streams[base + j]);
        const uint16_t exact =
            ref::FloatToBf16Bits(static_cast<float>(x * factor));
        const int32_t distance =
            std::abs(Bf16Order(got.normed_out[base + j]) - Bf16Order(exact));
        worst = std::max(worst, distance);
        differing += distance != 0;
        ++values;
      }
    }
    EXPECT_LE(worst, 1);
  }
  RecordProperty("values", std::to_string(values));
  RecordProperty("differing", std::to_string(differing));
  std::printf(
      "hc_inject_norm: %zu of %zu normed values differ from double "
      "precision by one unit in the last place\n",
      differing, values);
  EXPECT_LE(differing * 1000, values);
}

// Microseconds per launch, enqueued back to back on a stream and replayed
// from a CUDA graph, for a decode step's row and a prefill chunk's rows of
// four streams. HC_INJECT_NORM_BENCH_SHAPE=rows,streams,width adds a shape.
// HC_INJECT_NORM_BENCH_GEOMETRY=stream|row times a block per stream of a row,
// or a block per row wherever a launch has one, rather than the launch's own
// choice.
TEST(HcInjectNormTest, TimesLaunches) {
  if (std::getenv("HC_INJECT_NORM_TIMING") == nullptr) {
    GTEST_SKIP() << "Set HC_INJECT_NORM_TIMING=1.";
  }
  const RestoreGeometry restore;
  std::string geometry = "auto";
  if (const char* text = std::getenv("HC_INJECT_NORM_BENCH_GEOMETRY")) {
    geometry = text;
    ASSERT_TRUE(geometry == "stream" || geometry == "row")
        << "HC_INJECT_NORM_BENCH_GEOMETRY=stream|row";
    LiteRtNvidiaSetHcInjectNormGeometryForTest(
        geometry == "row" ? kGeometryRow : kGeometryStream);
  }
  struct Shape {
    int32_t rows;
    int32_t streams;
    int32_t width;
  };
  std::vector<Shape> shapes = {
      {1, 4, 2048}, {1, 4, 4096}, {8, 4, 2048}, {1024, 4, 2048}};
  if (const char* text = std::getenv("HC_INJECT_NORM_BENCH_SHAPE")) {
    Shape custom = {};
    ASSERT_EQ(std::sscanf(text, "%d,%d,%d", &custom.rows, &custom.streams,
                          &custom.width),
              3)
        << "HC_INJECT_NORM_BENCH_SHAPE=rows,streams,width";
    shapes.push_back(custom);
  }
  struct Kind {
    const char* label;
    int32_t inject;
    int32_t norm;
  };
  const Kind kinds[] = {
      {"norm", kNone, 1},
      {"inject", kSub, 0},
      {"inject_norm", kSub, 1},
      {"moe_inject_norm", kMoe, 1},
  };
  constexpr int kPasses = 3;
  constexpr int kGraphLaunches = 10;
  int device_index = 0;
  cudaDeviceProp properties = {};
  ASSERT_EQ(cudaGetDevice(&device_index), cudaSuccess);
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_index), cudaSuccess);
  std::printf("hc_inject_norm device: %s, sm_%d%d, %d multiprocessors\n",
              properties.name, properties.major, properties.minor,
              properties.multiProcessorCount);
  std::printf("hc_inject_norm geometry: %s\n", geometry.c_str());
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaEvent_t start;
  cudaEvent_t stop;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (const Shape& s : shapes) {
    for (const Kind& k : kinds) {
      const Case c = {s.rows, s.streams, s.width, k.inject, k.norm, 0, 1};
      const LiteRtNvidiaHcInjectNormParams p = MakeParams(c);
      ASSERT_TRUE(LiteRtNvidiaHcInjectNormSupports(&p)) << Describe(c);
      Device device(c);
      device.Upload(Data(c, 200));
      const int launches = s.rows >= 256 ? 20 : 200;
      const int replays = launches / kGraphLaunches;
      float direct_ms = 0.0f;
      for (int pass = 0; pass < kPasses; ++pass) {
        ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < launches; ++i) {
          ASSERT_EQ(device.Launch(stream), cudaSuccess);
        }
        ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        if (pass == 0 || ms < direct_ms) direct_ms = ms;
      }
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                cudaSuccess);
      cudaError_t capture_status = cudaSuccess;
      for (int i = 0; i < kGraphLaunches && capture_status == cudaSuccess;
           ++i) {
        capture_status = device.Launch(stream);
      }
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(capture_status, cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);  // warm-up
      float graph_ms = 0.0f;
      for (int pass = 0; pass < kPasses; ++pass) {
        ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < replays; ++i) {
          ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        }
        ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        if (pass == 0 || ms < graph_ms) graph_ms = ms;
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      std::printf(
          "hc_inject_norm rows=%d streams=%d width=%d %s: %.2f us per launch, "
          "%.2f us in a graph\n",
          s.rows, s.streams, s.width, k.label, 1000.0f * direct_ms / launches,
          1000.0f * graph_ms / (replays * kGraphLaunches));
    }
  }
  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

}  // namespace
