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

#include "litert/vendors/nvidia/trtllm/wide_residual.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <ratio>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/wide_residual_reference.h"

namespace {

namespace ref = litert::nvidia::wide_residual_reference;
using Params = LiteRtNvidiaWideResidualParams;

constexpr int kFloat32 = kLiteRtNvidiaWideResidualFloat32;
constexpr int kFloat16 = kLiteRtNvidiaWideResidualFloat16;
constexpr int kBFloat16 = kLiteRtNvidiaWideResidualBFloat16;

enum class Op { kRead, kWrite };

const char* Name(Op op) {
  return op == Op::kRead ? "wide_residual_read" : "wide_residual_write";
}

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation Allocate(size_t bytes) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
  return CudaAllocation(pointer);
}

size_t ElementBytes(int act_type) { return act_type == kFloat32 ? 4 : 2; }

std::vector<uint8_t> Pack(int act_type, const std::vector<float>& values) {
  std::vector<uint8_t> bytes(values.size() * ElementBytes(act_type));
  if (act_type == kFloat32) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  } else {
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t bits = act_type == kFloat16
                                ? ref::FloatToHalfBits(values[i])
                                : ref::FloatToBf16Bits(values[i]);
      std::memcpy(&bytes[2 * i], &bits, 2);
    }
  }
  return bytes;
}

std::vector<float> Unpack(int act_type, const std::vector<uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / ElementBytes(act_type));
  if (act_type == kFloat32) {
    std::memcpy(values.data(), bytes.data(), bytes.size());
  } else {
    for (size_t i = 0; i < values.size(); ++i) {
      uint16_t bits;
      std::memcpy(&bits, &bytes[2 * i], 2);
      values[i] = act_type == kFloat16 ? ref::HalfBitsToFloat(bits)
                                       : ref::Bf16BitsToFloat(bits);
    }
  }
  return values;
}

void Copy(const CudaAllocation& device, const std::vector<uint8_t>& bytes) {
  ASSERT_EQ(cudaMemcpy(device.get(), bytes.data(), bytes.size(),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
}

std::vector<uint8_t> CopyBack(const CudaAllocation& device, size_t size) {
  std::vector<uint8_t> bytes(size);
  EXPECT_EQ(
      cudaMemcpy(bytes.data(), device.get(), size, cudaMemcpyDeviceToHost),
      cudaSuccess);
  return bytes;
}

// Deterministic values in [lo, hi).
std::vector<float> Fill(size_t count, uint32_t seed, float lo, float hi) {
  std::vector<float> values(count);
  uint32_t x = seed * 2654435761u + 1;
  for (auto& value : values) {
    x = x * 1664525u + 1013904223u;
    value = lo + (hi - lo) * static_cast<float>(x >> 8) / 16777216.0f;
  }
  return values;
}

Params Shape(int rows, int streams, int dim, int act_type) {
  Params p{};
  p.rows = rows;
  p.streams = streams;
  p.dim = dim;
  p.act_type = act_type;
  p.eps = 1e-5f;
  for (int s = 0; s < streams; ++s) {
    p.w0[s] = (s % 2 == 0 ? 1 : -1) * (0.71f - 0.05f * s);
    p.w1[s] = (s % 3 == 0 ? -1 : 1) * (0.23f + 0.05f * s);
  }
  return p;
}

struct Operands {
  std::vector<float> streams;
  std::vector<float> norm_w;
  std::vector<float> update;
};

Operands RandomOperands(const Params& p, uint32_t seed) {
  const size_t values = static_cast<size_t>(p.rows) * p.dim;
  Operands in;
  in.streams = Fill(values * p.streams, seed, -1.0f, 1.0f);
  in.update = Fill(values, seed + 1, -1.0f, 1.0f);
  for (float& x : in.streams) x = ref::Rounded(p.act_type, x);
  for (float& x : in.update) x = ref::Rounded(p.act_type, x);
  in.norm_w = Fill(p.dim, seed + 2, 0.5f, 1.5f);
  return in;
}

// Fixed addresses for both direct launches and graph replays.
struct Device {
  explicit Device(const Params& params)
      : p(params),
        values_bytes(static_cast<size_t>(p.rows) * p.dim *
                     ElementBytes(p.act_type)),
        streams_bytes(values_bytes * p.streams),
        streams(Allocate(streams_bytes)),
        norm_w(Allocate(p.dim * sizeof(float))),
        update(Allocate(values_bytes)),
        out(Allocate(values_bytes)),
        streams_out(Allocate(streams_bytes)) {}

  void Upload(const Operands& in) const {
    Copy(streams, Pack(p.act_type, in.streams));
    Copy(norm_w, Pack(kFloat32, in.norm_w));
    Copy(update, Pack(p.act_type, in.update));
    ASSERT_EQ(cudaMemset(out.get(), 0x5a, values_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(streams_out.get(), 0x5a, streams_bytes), cudaSuccess);
    // Graphs replay on a non-blocking stream, independent of these fills.
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  }

  cudaError_t Launch(Op op, cudaStream_t stream) const {
    if (op == Op::kRead) {
      return LiteRtNvidiaLaunchWideResidualRead(
          &p, streams.get(), static_cast<const float*>(norm_w.get()), out.get(),
          stream);
    }
    return LiteRtNvidiaLaunchWideResidualWrite(&p, streams.get(), update.get(),
                                               streams_out.get(), stream);
  }

  std::vector<float> Download(Op op) const {
    return Unpack(p.act_type, op == Op::kRead
                                  ? CopyBack(out, values_bytes)
                                  : CopyBack(streams_out, streams_bytes));
  }

  Params p;
  size_t values_bytes;
  size_t streams_bytes;
  CudaAllocation streams, norm_w, update, out, streams_out;
};

std::vector<double> Reference(Op op, const Params& p, const Operands& in) {
  std::vector<double> exact;
  if (op == Op::kRead) {
    ref::Read(p, in.streams, in.norm_w, exact);
  } else {
    ref::Write(p, in.streams, in.update, exact);
  }
  return exact;
}

// |got - want| <= tolerance * max(1, |want|), element by element.
void ExpectClose(const std::vector<float>& got,
                 const std::vector<double>& exact, int act_type,
                 const char* what) {
  ASSERT_EQ(got.size(), exact.size()) << what;
  const double tolerance = act_type == kFloat32 ? 1e-4 : 5e-3;
  int failures = 0;
  for (size_t i = 0; i < got.size() && failures < 8; ++i) {
    const double w = ref::Expected(act_type, exact[i]);
    const bool close =
        std::isfinite(got[i]) &&
        std::fabs(got[i] - w) <= tolerance * std::max(1.0, std::fabs(w));
    if (!close) {
      ++failures;
      ADD_FAILURE() << what << "[" << i << "]: got " << got[i] << ", want "
                    << w;
    }
  }
}

void Check(const Params& p, uint32_t seed) {
  SCOPED_TRACE(::testing::Message()
               << "rows=" << p.rows << " streams=" << p.streams
               << " dim=" << p.dim << " act=" << p.act_type);
  ASSERT_TRUE(LiteRtNvidiaWideResidualSupports(&p));
  const Operands in = RandomOperands(p, seed);
  Device device(p);
  ASSERT_NO_FATAL_FAILURE(device.Upload(in));
  for (const Op op : {Op::kRead, Op::kWrite}) {
    ASSERT_EQ(device.Launch(op, nullptr), cudaSuccess) << Name(op);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << Name(op);
    ExpectClose(device.Download(op), Reference(op, p, in), p.act_type,
                Name(op));
  }
}

class WideResidualTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      GTEST_SKIP() << "No CUDA device available.";
    }
  }
};

TEST_F(WideResidualTest, DecodeAndPrefillMatchReference) {
  for (const int act : {kFloat32, kFloat16, kBFloat16}) {
    for (const int rows : {1, 128, 1024}) {
      Check(Shape(rows, 3, 3072, act), 100 + rows);
    }
  }
}

TEST_F(WideResidualTest, EveryStreamCountMatchesReference) {
  for (int streams = 1; streams <= 8; ++streams) {
    for (const int act : {kFloat32, kFloat16, kBFloat16}) {
      Check(Shape(3, streams, 256, act), 200 + streams);
    }
  }
}

TEST_F(WideResidualTest, RegisterAndTwoPassWidthsMatchReference) {
  for (const int dim : {4, 8, 64, 4096, 8192, 8196, 65536}) {
    for (const int act : {kFloat32, kBFloat16}) {
      Check(Shape(3, 3, dim, act), 300 + dim);
    }
  }
}

TEST_F(WideResidualTest, ReadAddsEpsilonToTheMeanSquare) {
  for (const int act : {kFloat32, kFloat16, kBFloat16}) {
    SCOPED_TRACE(act);
    Params p = Shape(1, 2, 4, act);
    p.w0[0] = 0.75f;
    p.w0[1] = -0.25f;
    p.eps = 0.75f;
    const Operands in{{1, -1, 1, -1, 1, -1, 1, -1}, {8, 6, 4, 2}, {0, 0, 0, 0}};
    Device device(p);
    ASSERT_NO_FATAL_FAILURE(device.Upload(in));

    ASSERT_EQ(device.Launch(Op::kRead, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    // The sum is +/-0.5, so the denominator is sqrt(0.25 + 0.75) = 1.
    ExpectClose(device.Download(Op::kRead), {4, -3, 2, -1}, act, "read");
  }
}

TEST_F(WideResidualTest, ZeroStreamsReadZeroAndWriteOnlyTheScaledUpdate) {
  for (const int act : {kFloat32, kFloat16, kBFloat16}) {
    SCOPED_TRACE(act);
    Params p = Shape(1, 3, 4, act);
    p.w1[0] = 0.5f;
    p.w1[1] = -1.0f;
    p.w1[2] = 2.0f;
    const Operands in{
        std::vector<float>(12, 0.0f), {1, 2, 3, 4}, {2, -1, 4, -2}};
    Device device(p);
    ASSERT_NO_FATAL_FAILURE(device.Upload(in));

    ASSERT_EQ(device.Launch(Op::kRead, nullptr), cudaSuccess);
    ASSERT_EQ(device.Launch(Op::kWrite, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(device.Download(Op::kRead), std::vector<float>(4, 0.0f));
    const std::vector<float> want = {1,  -0.5f, 2, -1, -2, 1,
                                     -4, 2,     4, -2, 8,  -4};
    EXPECT_EQ(device.Download(Op::kWrite), want);
  }
}

TEST_F(WideResidualTest, ZeroUpdateOnlyScalesTheStreams) {
  for (const int act : {kFloat32, kFloat16, kBFloat16}) {
    SCOPED_TRACE(act);
    Params p = Shape(1, 2, 4, act);
    p.w0[0] = 0.25f;
    p.w0[1] = -0.5f;
    const Operands in{{4, 2, -8, 1, 2, -6, 0, 8}, {1, 2, 3, 4}, {0, 0, 0, 0}};
    Device device(p);
    ASSERT_NO_FATAL_FAILURE(device.Upload(in));

    ASSERT_EQ(device.Launch(Op::kWrite, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(device.Download(Op::kWrite),
              (std::vector<float>{1, 0.5f, -2, 0.25f, -1, 3, 0, -4}));
  }
}

TEST_F(WideResidualTest, Float16SaturatesPositiveAndNegativeOutputs) {
  Params p = Shape(3, 3, 256, kFloat16);
  p.w1[0] = 5e5f;
  p.w1[1] = -1e6f;
  p.w1[2] = 1e6f;
  Operands in = RandomOperands(p, 400);
  in.norm_w = Fill(p.dim, 401, 5e5f, 1e6f);
  // Both signs of overflow and a zero in each group of eight values.
  for (auto* values : {&in.streams, &in.update}) {
    for (size_t i = 0; i < values->size(); ++i) {
      (*values)[i] = i % 8 == 0 ? 0.0f : (i % 2 == 0 ? 1.0f : -1.0f);
    }
  }
  Device device(p);
  ASSERT_NO_FATAL_FAILURE(device.Upload(in));

  for (const Op op : {Op::kRead, Op::kWrite}) {
    SCOPED_TRACE(Name(op));
    ASSERT_EQ(device.Launch(op, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> got = device.Download(op);
    ExpectClose(got, Reference(op, p, in), p.act_type, Name(op));
    size_t saturated = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got[i])) << i;
      ASSERT_LE(std::fabs(got[i]), 65504.0f) << i;
      if (std::fabs(got[i]) == 65504.0f) ++saturated;
    }
    EXPECT_EQ(saturated, 7 * got.size() / 8);
  }
}

TEST_F(WideResidualTest, PreservesInputsAndWritesIdenticalBytesInPlace) {
  for (const int act : {kFloat32, kFloat16, kBFloat16}) {
    SCOPED_TRACE(act);
    const Params p = Shape(7, 3, 3072, act);
    const Operands in = RandomOperands(p, 500);
    Device device(p);
    ASSERT_NO_FATAL_FAILURE(device.Upload(in));
    const auto streams = Pack(act, in.streams);
    const auto norm_w = Pack(kFloat32, in.norm_w);
    const auto update = Pack(act, in.update);

    ASSERT_EQ(device.Launch(Op::kRead, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(CopyBack(device.streams, streams.size()), streams);
    EXPECT_EQ(CopyBack(device.norm_w, norm_w.size()), norm_w);

    ASSERT_EQ(device.Launch(Op::kWrite, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(CopyBack(device.streams, streams.size()), streams);
    EXPECT_EQ(CopyBack(device.update, update.size()), update);
    const auto apart = CopyBack(device.streams_out, streams.size());
    ExpectClose(Unpack(act, apart), Reference(Op::kWrite, p, in), act, "write");

    ASSERT_EQ(LiteRtNvidiaLaunchWideResidualWrite(
                  &p, device.streams.get(), device.update.get(),
                  device.streams.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(CopyBack(device.streams, streams.size()), apart);
    EXPECT_EQ(CopyBack(device.update, update.size()), update);
  }
}

TEST_F(WideResidualTest, RefusesUnsupportedParamsAndNullPointers) {
  const Params p = Shape(1, 3, 256, kFloat32);
  Device device(p);
  ASSERT_NO_FATAL_FAILURE(device.Upload(RandomOperands(p, 600)));
  // For one FP32 row, norm_w and update have the same size and type.
  const void* x = device.streams.get();
  const float* y = static_cast<const float*>(device.norm_w.get());
  void* out = device.streams_out.get();
  const auto reject = [](const char* what, const Params* params,
                         const void* streams, const float* operand,
                         void* result) {
    SCOPED_TRACE(what);
    EXPECT_EQ(LiteRtNvidiaLaunchWideResidualRead(params, streams, operand,
                                                 result, nullptr),
              cudaErrorInvalidValue);
    EXPECT_EQ(LiteRtNvidiaLaunchWideResidualWrite(params, streams, operand,
                                                  result, nullptr),
              cudaErrorInvalidValue);
  };
  Params bad = p;
  bad.streams = 0;
  reject("no streams", &bad, x, y, out);
  bad.streams = 9;
  reject("too many streams", &bad, x, y, out);
  bad = p;
  bad.dim = 6;
  reject("unaligned width", &bad, x, y, out);
  bad.dim = 65540;
  reject("oversized width", &bad, x, y, out);
  bad = p;
  bad.act_type = 3;
  reject("unknown type", &bad, x, y, out);
  bad = p;
  bad.eps = std::numeric_limits<float>::quiet_NaN();
  reject("NaN epsilon", &bad, x, y, out);
  bad = p;
  bad.w0[2] = std::numeric_limits<float>::quiet_NaN();
  reject("NaN w0", &bad, x, y, out);
  bad = p;
  bad.w1[2] = std::numeric_limits<float>::quiet_NaN();
  reject("NaN w1", &bad, x, y, out);
  reject("null params", nullptr, x, y, out);
  reject("null streams", &p, nullptr, y, out);
  reject("null norm or update", &p, x, nullptr, out);
  reject("null output", &p, x, y, nullptr);

  EXPECT_EQ(device.Launch(Op::kRead, nullptr), cudaSuccess);
  EXPECT_EQ(device.Launch(Op::kWrite, nullptr), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

class CapturedLaunch {
 public:
  CapturedLaunch() = default;
  CapturedLaunch(const CapturedLaunch&) = delete;
  CapturedLaunch& operator=(const CapturedLaunch&) = delete;
  ~CapturedLaunch() {
    if (exec_ != nullptr) {
      EXPECT_EQ(cudaGraphExecDestroy(exec_), cudaSuccess);
    }
    if (graph_ != nullptr) {
      EXPECT_EQ(cudaGraphDestroy(graph_), cudaSuccess);
    }
    if (stream_ != nullptr) {
      EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
    }
  }

  void Capture(const Device& device, Op op) {
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t launched = device.Launch(op, stream_);
    ASSERT_EQ(cudaStreamEndCapture(stream_, &graph_), cudaSuccess);
    ASSERT_EQ(launched, cudaSuccess);
    size_t nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph_, nullptr, &nodes), cudaSuccess);
    ASSERT_EQ(nodes, 1u);
    ASSERT_EQ(cudaGraphInstantiate(&exec_, graph_, 0), cudaSuccess);
  }

  cudaError_t Replay() const {
    const cudaError_t launched = cudaGraphLaunch(exec_, stream_);
    return launched == cudaSuccess ? cudaStreamSynchronize(stream_) : launched;
  }

 private:
  cudaStream_t stream_ = nullptr;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
};

TEST_F(WideResidualTest, CapturesAsOneNodeAndReplaysWithNewInputs) {
  for (const int act : {kFloat32, kFloat16, kBFloat16}) {
    SCOPED_TRACE(act);
    const Params p = Shape(3, 3, 3072, act);
    for (const Op op : {Op::kRead, Op::kWrite}) {
      SCOPED_TRACE(Name(op));
      Device device(p);
      ASSERT_NO_FATAL_FAILURE(device.Upload(RandomOperands(p, 700)));
      CapturedLaunch graph;
      ASSERT_NO_FATAL_FAILURE(graph.Capture(device, op));

      for (int replay = 0; replay < 4; ++replay) {
        SCOPED_TRACE(replay);
        const Operands in = RandomOperands(p, 710 + replay);
        ASSERT_NO_FATAL_FAILURE(device.Upload(in));
        ASSERT_EQ(graph.Replay(), cudaSuccess);
        ExpectClose(device.Download(op), Reference(op, p, in), act, Name(op));
      }
    }
  }
}

// One launch in a CUDA graph. Each replay includes the stream sync.
TEST_F(WideResidualTest, Timing) {
  if (std::getenv("WIDE_RESIDUAL_TIMING") == nullptr) {
    GTEST_SKIP() << "Set WIDE_RESIDUAL_TIMING=1.";
  }
  constexpr int kWarmUp = 10;
  constexpr int kTimed = 200;
  for (const int act : {kFloat32, kBFloat16}) {
    for (const int rows : {1, 128, 1024}) {
      const Params p = Shape(rows, 3, 3072, act);
      Device device(p);
      ASSERT_NO_FATAL_FAILURE(device.Upload(RandomOperands(p, 800)));
      for (const Op op : {Op::kRead, Op::kWrite}) {
        SCOPED_TRACE(::testing::Message()
                     << Name(op) << " rows=" << rows << " act=" << act);
        CapturedLaunch graph;
        ASSERT_NO_FATAL_FAILURE(graph.Capture(device, op));
        for (int i = 0; i < kWarmUp; ++i) {
          ASSERT_EQ(graph.Replay(), cudaSuccess);
        }
        std::vector<double> micros(kTimed);
        for (int i = 0; i < kTimed; ++i) {
          const auto start = std::chrono::steady_clock::now();
          ASSERT_EQ(graph.Replay(), cudaSuccess);
          micros[i] = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - start)
                          .count();
        }
        std::sort(micros.begin(), micros.end());
        std::printf(
            "[TIMING] %s rows=%d streams=%d dim=%d act=%s "
            "median_us=%.2f p90_us=%.2f n=%d\n",
            Name(op), rows, p.streams, p.dim, act == kFloat32 ? "fp32" : "bf16",
            micros[kTimed / 2], micros[kTimed * 9 / 10], kTimed);
      }
    }
  }
}

}  // namespace
