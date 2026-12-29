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

#include "litert/vendors/nvidia/trtllm/gdp3_block.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/gdp3_reference.h"

namespace {

namespace ref = litert::nvidia::gdp3_reference;
using Params = LiteRtNvidiaGdp3Params;

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation Allocate(size_t bytes) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, std::max<size_t>(bytes, 1)), cudaSuccess);
  return CudaAllocation(pointer);
}

void Copy(void* device, const void* host, size_t bytes) {
  ASSERT_EQ(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
}

size_t ElementBytes(int act_type) {
  return act_type == kLiteRtNvidiaGdp3Float32 ? 4 : 2;
}

// `values` as the bytes of a tensor of `act_type`.
std::vector<uint8_t> Pack(int act_type, const std::vector<float>& values) {
  std::vector<uint8_t> bytes(values.size() * ElementBytes(act_type));
  for (size_t i = 0; i < values.size(); ++i) {
    if (act_type == kLiteRtNvidiaGdp3Float32) {
      std::memcpy(&bytes[4 * i], &values[i], 4);
    } else {
      const uint16_t bits = act_type == kLiteRtNvidiaGdp3Float16
                                ? ref::FloatToHalfBits(values[i])
                                : ref::FloatToBf16Bits(values[i]);
      std::memcpy(&bytes[2 * i], &bits, 2);
    }
  }
  return bytes;
}

std::vector<float> Unpack(int act_type, const std::vector<uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / ElementBytes(act_type));
  for (size_t i = 0; i < values.size(); ++i) {
    if (act_type == kLiteRtNvidiaGdp3Float32) {
      std::memcpy(&values[i], &bytes[4 * i], 4);
    } else {
      uint16_t bits;
      std::memcpy(&bits, &bytes[2 * i], 2);
      values[i] = act_type == kLiteRtNvidiaGdp3Float16
                      ? ref::HalfBitsToFloat(bits)
                      : ref::Bf16BitsToFloat(bits);
    }
  }
  return values;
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

Params Shape(int batch, int tokens, int heads, int key_dim, int value_dim,
             int householder, int act_type = kLiteRtNvidiaGdp3Float32) {
  Params p{};
  p.batch = batch;
  p.tokens = tokens;
  p.heads = heads;
  p.key_dim = key_dim;
  p.value_dim = value_dim;
  p.householder = householder;
  p.act_type = act_type;
  p.l2_eps = 1e-6f;
  p.rms_eps = 1e-5f;
  p.decay_min = 0.0f;
  return p;
}

size_t Width(const Params& p) {
  return static_cast<size_t>(p.heads) *
         (p.key_dim + p.householder * (p.key_dim + p.value_dim));
}

void RoundTo(int act_type, std::vector<float>& values) {
  for (auto& value : values) value = ref::Rounded(act_type, value);
}

// Random operands, the activations as their type holds them.
ref::Operands RandomOperands(const Params& p, uint32_t seed) {
  const size_t rows = static_cast<size_t>(p.batch) * p.tokens;
  const size_t values = static_cast<size_t>(p.heads) * p.value_dim;
  ref::Operands in;
  in.conv_out = Fill(rows * Width(p), seed, -1.0f, 1.0f);
  in.alpha = Fill(rows * p.heads, seed + 1, -2.0f, 2.0f);
  in.beta = Fill(rows * p.householder * p.heads, seed + 2, -2.0f, 2.0f);
  in.z_gate = Fill(rows * values, seed + 3, -2.0f, 2.0f);
  in.a_neg_exp = Fill(p.heads, seed + 4, -1.5f, -0.1f);
  in.dt_bias = Fill(p.heads, seed + 5, -1.0f, 1.0f);
  in.o_norm = Fill(values, seed + 6, 0.5f, 1.5f);
  in.state = Fill(static_cast<size_t>(p.batch) * values * p.key_dim, seed + 7,
                  -0.5f, 0.5f);
  RoundTo(p.act_type, in.conv_out);
  RoundTo(p.act_type, in.alpha);
  RoundTo(p.act_type, in.beta);
  RoundTo(p.act_type, in.z_gate);
  return in;
}

struct Results {
  std::vector<uint8_t> out_bytes;
  std::vector<float> out;
  std::vector<float> state;
  std::vector<float> old_state;  // the input's buffer after the launch
};

// The operands of a launch on the device.
class Device {
 public:
  Device(const Params& p, const ref::Operands& in, bool in_place)
      : p_(p), in_place_(in_place) {
    const size_t rows = static_cast<size_t>(p.batch) * p.tokens;
    const size_t values = static_cast<size_t>(p.heads) * p.value_dim;
    const size_t element = ElementBytes(p.act_type);
    out_bytes_ = rows * values * element;
    state_floats_ = static_cast<size_t>(p.batch) * values * p.key_dim;
    conv_ = Allocate(rows * Width(p) * element);
    alpha_ = Allocate(rows * p.heads * element);
    beta_ = Allocate(rows * p.householder * p.heads * element);
    z_ = Allocate(rows * values * element);
    a_ = Allocate(p.heads * sizeof(float));
    dt_ = Allocate(p.heads * sizeof(float));
    o_ = Allocate(values * sizeof(float));
    state_ = Allocate(state_floats_ * sizeof(float));
    new_state_ = Allocate(state_floats_ * sizeof(float));
    valid_ = Allocate(sizeof(int32_t));
    out_ = Allocate(out_bytes_);
    Upload(in);
  }

  void Upload(const ref::Operands& in) {
    const auto pack = [&](const CudaAllocation& to,
                          const std::vector<float>& values) {
      const std::vector<uint8_t> bytes = Pack(p_.act_type, values);
      Copy(to.get(), bytes.data(), bytes.size());
    };
    pack(conv_, in.conv_out);
    pack(alpha_, in.alpha);
    pack(beta_, in.beta);
    pack(z_, in.z_gate);
    Copy(a_.get(), in.a_neg_exp.data(), in.a_neg_exp.size() * sizeof(float));
    Copy(dt_.get(), in.dt_bias.data(), in.dt_bias.size() * sizeof(float));
    Copy(o_.get(), in.o_norm.data(), in.o_norm.size() * sizeof(float));
    UploadState(in.state);
    has_valid_ = in.valid_len.has_value();
    SetValidLen(in.valid_len.value_or(0));
    // Garbage where the output and an out-of-place state go.
    ASSERT_EQ(cudaMemset(out_.get(), 0x5a, out_bytes_), cudaSuccess);
    ASSERT_EQ(cudaMemset(new_state_.get(), 0x5a, state_floats_ * sizeof(float)),
              cudaSuccess);
  }

  void UploadState(const std::vector<float>& state) {
    ASSERT_EQ(state.size(), state_floats_);
    Copy(state_.get(), state.data(), state.size() * sizeof(float));
  }

  void SetValidLen(int32_t valid_len) {
    Copy(valid_.get(), &valid_len, sizeof(valid_len));
  }

  cudaError_t Launch(cudaStream_t stream) { return LaunchWith(p_, stream); }

  // A launch of other params over the same buffers.
  cudaError_t LaunchWith(const Params& p, cudaStream_t stream,
                         size_t row_offset = 0) {
    const size_t element = ElementBytes(p.act_type);
    const size_t values = static_cast<size_t>(p.heads) * p.value_dim;
    const auto at = [&](const CudaAllocation& base, size_t per_row) {
      return static_cast<const char*>(base.get()) +
             row_offset * per_row * element;
    };
    return LiteRtNvidiaLaunchGdp3Block(
        &p, at(conv_, Width(p)), at(alpha_, p.heads),
        at(beta_, static_cast<size_t>(p.householder) * p.heads), at(z_, values),
        static_cast<const float*>(a_.get()),
        static_cast<const float*>(dt_.get()),
        static_cast<const float*>(o_.get()),
        static_cast<const float*>(state_.get()),
        has_valid_ ? static_cast<const int32_t*>(valid_.get()) : nullptr,
        static_cast<char*>(out_.get()) + row_offset * values * element,
        static_cast<float*>(in_place_ ? state_.get() : new_state_.get()),
        stream);
  }

  Results Download() {
    Results results;
    results.out_bytes.resize(out_bytes_);
    EXPECT_EQ(cudaMemcpy(results.out_bytes.data(), out_.get(), out_bytes_,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    results.out = Unpack(p_.act_type, results.out_bytes);
    results.state.resize(state_floats_);
    EXPECT_EQ(cudaMemcpy(results.state.data(),
                         in_place_ ? state_.get() : new_state_.get(),
                         state_floats_ * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    results.old_state.resize(state_floats_);
    EXPECT_EQ(cudaMemcpy(results.old_state.data(), state_.get(),
                         state_floats_ * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return results;
  }

 private:
  Params p_;
  bool in_place_;
  bool has_valid_ = false;
  size_t out_bytes_ = 0;
  size_t state_floats_ = 0;
  CudaAllocation conv_, alpha_, beta_, z_, a_, dt_, o_, state_, new_state_;
  CudaAllocation valid_, out_;
};

double Tolerance(int act_type) {
  return act_type == kLiteRtNvidiaGdp3Float32 ? 1e-4 : 5e-3;
}

// |got - want| <= tolerance * max(1, |want|), element by element.
template <class Want>
void ExpectClose(const std::vector<float>& got, const std::vector<Want>& want,
                 double tolerance, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  int failures = 0;
  for (size_t i = 0; i < got.size() && failures < 8; ++i) {
    const double w = want[i];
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

void ExpectBitsEqual(const std::vector<float>& got,
                     const std::vector<float>& want, const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  EXPECT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)), 0)
      << what;
}

// The reference's output as a comparison expects it: exact, not rounded.
void Reference(const Params& p, const ref::Operands& in,
               std::vector<double>& out, std::vector<float>& state) {
  ref::Block(p, in, out, state);
  for (auto& value : out) value = ref::Expected(p.act_type, value);
}

void ExpectMatchesReference(const Params& p, const ref::Operands& in,
                            const Results& got) {
  std::vector<double> want_out;
  std::vector<float> want_state;
  Reference(p, in, want_out, want_state);
  ExpectClose(got.out, want_out, Tolerance(p.act_type), "out");
  ExpectClose(got.state, want_state, Tolerance(p.act_type), "state");
}

Results RunOnDevice(const Params& p, const ref::Operands& in, bool in_place) {
  Device device(p, in, in_place);
  EXPECT_EQ(device.Launch(nullptr), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return device.Download();
}

void Check(const Params& p, uint32_t seed) {
  SCOPED_TRACE(::testing::Message()
               << "batch=" << p.batch << " tokens=" << p.tokens << " heads="
               << p.heads << " dk=" << p.key_dim << " dv=" << p.value_dim
               << " updates=" << p.householder << " act=" << p.act_type);
  ASSERT_TRUE(LiteRtNvidiaGdp3Supports(&p));
  const ref::Operands in = RandomOperands(p, seed);
  const Results got = RunOnDevice(p, in, /*in_place=*/false);
  ExpectMatchesReference(p, in, got);
  // Out of place, the input state stays.
  ExpectBitsEqual(got.old_state, in.state, "input state");
}

class Gdp3BlockTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      GTEST_SKIP() << "No CUDA device available.";
    }
  }
};

TEST_F(Gdp3BlockTest, DecodeAndPrefillMatchReference) {
  for (const int tokens : {1, 2, 128, 512, 1024}) {
    Check(Shape(1, tokens, 24, 128, 64, 3), 100 + tokens);
  }
}

TEST_F(Gdp3BlockTest, Float16AndBFloat16MatchReference) {
  for (const int act : {kLiteRtNvidiaGdp3Float16, kLiteRtNvidiaGdp3BFloat16}) {
    for (const int tokens : {1, 128}) {
      Check(Shape(1, tokens, 24, 128, 64, 3, act), 200 + tokens);
    }
  }
}

TEST_F(Gdp3BlockTest, UpdatesOfAToken) {
  for (const int householder : {1, 2, 3, 8}) {
    Check(Shape(1, 7, 5, 128, 64, householder), 300 + householder);
    Check(Shape(2, 3, 2, 128, 64, householder, kLiteRtNvidiaGdp3BFloat16),
          310 + householder);
  }
}

TEST_F(Gdp3BlockTest, EveryKeyAndValueSizeInABatchOfTwo) {
  for (const int key_dim : {64, 128, 256}) {
    for (const int value_dim : {32, 64, 128}) {
      for (const int heads : {1, 3}) {
        for (const int act :
             {kLiteRtNvidiaGdp3Float32, kLiteRtNvidiaGdp3Float16,
              kLiteRtNvidiaGdp3BFloat16}) {
          Check(Shape(2, 5, heads, key_dim, value_dim, 3, act),
                400 + key_dim + value_dim + heads);
        }
      }
    }
  }
}

TEST_F(Gdp3BlockTest, DecayTable) {
  for (const float decay_min : {0.0f, 0.001f, -0.5f}) {
    SCOPED_TRACE(decay_min);
    Params p = Shape(1, 6, 8, 128, 64, 3);
    p.decay_min = decay_min;
    ref::Operands in = RandomOperands(p, 500);
    // Heads of every regime: a strong decay (g far below any bound), g below
    // -80, no decay (a_neg_exp = 0) and a positive a_neg_exp (g > 0).
    in.a_neg_exp = {-0.3f, -4.0f, -60.0f, 0.0f, 1.0f, -0.01f, -1.0f, 3.0f};
    in.dt_bias = {0.0f, 2.0f, 25.0f, 0.0f, 1.0f, -3.0f, 21.0f, 30.0f};
    ExpectMatchesReference(p, in, RunOnDevice(p, in, /*in_place=*/false));
  }
}

TEST_F(Gdp3BlockTest, SoftplusOnBothSidesOfTwenty) {
  Params p = Shape(1, 4, 4, 128, 64, 2);
  ref::Operands in = RandomOperands(p, 510);
  in.a_neg_exp = {-0.05f, -0.05f, -0.05f, -0.05f};
  in.dt_bias = {19.0f, 20.0f, 21.0f, -30.0f};
  in.alpha = Fill(in.alpha.size(), 511, -0.5f, 0.5f);
  ExpectMatchesReference(p, in, RunOnDevice(p, in, /*in_place=*/false));
}

TEST_F(Gdp3BlockTest, ZeroVectors) {
  const Params p = Shape(1, 3, 3, 128, 64, 3);
  const size_t width = Width(p);
  const size_t keys = static_cast<size_t>(p.heads) * p.key_dim;
  // Zero q: zero output.
  {
    ref::Operands in = RandomOperands(p, 600);
    for (int t = 0; t < p.tokens; ++t) {
      std::fill_n(in.conv_out.begin() + t * width, keys, 0.0f);
    }
    const Results got = RunOnDevice(p, in, /*in_place=*/false);
    ExpectMatchesReference(p, in, got);
    for (const float value : got.out) EXPECT_EQ(value, 0.0f);
  }
  // Zero k: the state only decays.
  {
    ref::Operands in = RandomOperands(p, 601);
    for (int t = 0; t < p.tokens; ++t) {
      std::fill_n(in.conv_out.begin() + t * width + keys, p.householder * keys,
                  0.0f);
    }
    ExpectMatchesReference(p, in, RunOnDevice(p, in, /*in_place=*/false));
  }
  // Zero z: zero output.
  {
    ref::Operands in = RandomOperands(p, 602);
    in.z_gate.assign(in.z_gate.size(), 0.0f);
    const Results got = RunOnDevice(p, in, /*in_place=*/false);
    ExpectMatchesReference(p, in, got);
    for (const float value : got.out) EXPECT_EQ(value, 0.0f);
  }
  // Everything zero, the state included.
  {
    ref::Operands in = RandomOperands(p, 603);
    in.conv_out.assign(in.conv_out.size(), 0.0f);
    in.state.assign(in.state.size(), 0.0f);
    const Results got = RunOnDevice(p, in, /*in_place=*/false);
    for (const float value : got.out) EXPECT_EQ(value, 0.0f);
    for (const float value : got.state) EXPECT_EQ(value, 0.0f);
  }
}

TEST_F(Gdp3BlockTest, Float16SaturatesAHugeOutput) {
  const Params p = Shape(1, 4, 3, 128, 64, 3, kLiteRtNvidiaGdp3Float16);
  ref::Operands in = RandomOperands(p, 700);
  in.o_norm = Fill(in.o_norm.size(), 701, 5e5f, 1e6f);
  const Results got = RunOnDevice(p, in, /*in_place=*/false);
  ExpectMatchesReference(p, in, got);
  size_t saturated = 0;
  for (const float value : got.out) {
    ASSERT_TRUE(std::isfinite(value));
    EXPECT_LE(std::fabs(value), 65504.0f);
    if (std::fabs(value) == 65504.0f) ++saturated;
  }
  EXPECT_GT(saturated, got.out.size() / 2);
}

TEST_F(Gdp3BlockTest, InPlaceStateIsBitEqualToOutOfPlace) {
  for (const int act : {kLiteRtNvidiaGdp3Float32, kLiteRtNvidiaGdp3BFloat16}) {
    for (const int tokens : {1, 33}) {
      const Params p = Shape(2, tokens, 24, 128, 64, 3, act);
      const ref::Operands in = RandomOperands(p, 800 + tokens);
      const Results apart = RunOnDevice(p, in, /*in_place=*/false);
      const Results in_place = RunOnDevice(p, in, /*in_place=*/true);
      EXPECT_EQ(in_place.out_bytes, apart.out_bytes);
      ExpectBitsEqual(in_place.state, apart.state, "state");
      ExpectMatchesReference(p, in, in_place);
    }
  }
}

TEST_F(Gdp3BlockTest, OneTokenLaunchesAreBitEqualToOneLaunch) {
  const Params p = Shape(1, 64, 24, 128, 64, 3);
  const ref::Operands in = RandomOperands(p, 900);
  const Results whole = RunOnDevice(p, in, /*in_place=*/true);

  Device device(p, in, /*in_place=*/true);
  Params step = p;
  step.tokens = 1;
  for (int t = 0; t < p.tokens; ++t) {
    ASSERT_EQ(device.LaunchWith(step, nullptr, t), cudaSuccess);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const Results steps = device.Download();
  EXPECT_EQ(steps.out_bytes, whole.out_bytes);
  ExpectBitsEqual(steps.state, whole.state, "state");
  ExpectMatchesReference(p, in, steps);
}

TEST_F(Gdp3BlockTest, ValidLengthZeroesTheRestAndKeepsTheState) {
  for (const int act : {kLiteRtNvidiaGdp3Float32, kLiteRtNvidiaGdp3Float16}) {
    const Params p = Shape(2, 5, 6, 128, 64, 3, act);
    const size_t row_values = static_cast<size_t>(p.heads) * p.value_dim;
    for (const int32_t valid_len : {-3, 0, 1, 5, 10}) {
      SCOPED_TRACE(::testing::Message()
                   << "act=" << act << " valid_len=" << valid_len);
      ref::Operands in = RandomOperands(p, 1000);
      in.valid_len = valid_len;
      const int active = std::clamp(valid_len, 0, p.tokens);
      for (const bool in_place : {false, true}) {
        const Results got = RunOnDevice(p, in, in_place);
        ExpectMatchesReference(p, in, got);
        for (int b = 0; b < p.batch; ++b) {
          for (int t = active; t < p.tokens; ++t) {
            for (size_t i = 0; i < row_values; ++i) {
              ASSERT_EQ(
                  got.out[(static_cast<size_t>(b) * p.tokens + t) * row_values +
                          i],
                  0.0f);
            }
          }
        }
        if (active == 0) ExpectBitsEqual(got.state, in.state, "state");
      }
    }
  }
}

TEST_F(Gdp3BlockTest, RefusesUnsupportedParamsAndNullPointers) {
  const Params p = Shape(1, 2, 2, 128, 64, 3);
  const ref::Operands in = RandomOperands(p, 1100);
  Device device(p, in, /*in_place=*/false);
  Params bad = p;
  bad.key_dim = 96;
  EXPECT_EQ(device.LaunchWith(bad, nullptr), cudaErrorInvalidValue);
  bad = p;
  bad.householder = 9;
  EXPECT_EQ(device.LaunchWith(bad, nullptr), cudaErrorInvalidValue);
  float value = 0.0f;
  EXPECT_EQ(LiteRtNvidiaLaunchGdp3Block(&p, nullptr, &value, &value, &value,
                                        &value, &value, &value, &value, nullptr,
                                        &value, &value, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchGdp3Block(&p, &value, &value, &value, &value,
                                        &value, &value, &value, &value, nullptr,
                                        &value, nullptr, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchGdp3Block(nullptr, &value, &value, &value, &value,
                                        &value, &value, &value, &value, nullptr,
                                        &value, &value, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(device.Launch(nullptr), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(Gdp3BlockTest, CapturesAsOneNodeAndReplaysWithNewInputs) {
  for (const int act : {kLiteRtNvidiaGdp3Float32, kLiteRtNvidiaGdp3BFloat16}) {
    for (const int tokens : {1, 16}) {
      SCOPED_TRACE(::testing::Message()
                   << "act=" << act << " tokens=" << tokens);
      const Params p = Shape(1, tokens, 24, 128, 64, 3, act);
      ref::Operands in = RandomOperands(p, 1200);
      in.valid_len = tokens;
      Device device(p, in, /*in_place=*/true);

      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t launched = device.Launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(launched, cudaSuccess);
      size_t nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
      EXPECT_EQ(nodes, 1u);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

      // New operands and a new valid length in the same buffers: the graph
      // holds nothing of the launch it was captured from.
      const int32_t valid_lens[4] = {tokens, 0, tokens / 2, tokens + 3};
      for (int replay = 0; replay < 4; ++replay) {
        SCOPED_TRACE(replay);
        ref::Operands next = RandomOperands(p, 1210 + replay);
        next.valid_len = valid_lens[replay];
        device.Upload(next);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ExpectMatchesReference(p, next, device.Download());
      }
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

// GDP3_BLOCK_TIMING=1: one launch in a CUDA graph, 10 warm-up replays, then
// 200 timed ones, each synchronized.
TEST_F(Gdp3BlockTest, Timing) {
  if (std::getenv("GDP3_BLOCK_TIMING") == nullptr) {
    GTEST_SKIP() << "Set GDP3_BLOCK_TIMING=1.";
  }
  constexpr int kWarmUp = 10;
  constexpr int kTimed = 200;
  for (const int act : {kLiteRtNvidiaGdp3Float32, kLiteRtNvidiaGdp3BFloat16}) {
    for (const int tokens : {1, 128, 512, 1024}) {
      const Params p = Shape(1, tokens, 24, 128, 64, 3, act);
      const ref::Operands in = RandomOperands(p, 1300);
      Device device(p, in, /*in_place=*/true);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t launched = device.Launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(launched, cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (int i = 0; i < kWarmUp; ++i) {
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      }
      std::vector<double> micros(kTimed);
      for (int i = 0; i < kTimed; ++i) {
        const auto start = std::chrono::steady_clock::now();
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        micros[i] = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - start)
                        .count();
      }
      std::sort(micros.begin(), micros.end());
      std::printf(
          "[TIMING] gdp3_block heads=%d key_dim=%d value_dim=%d updates=%d "
          "tokens=%d act=%s median_us=%.2f p90_us=%.2f n=%d\n",
          p.heads, p.key_dim, p.value_dim, p.householder, tokens,
          act == kLiteRtNvidiaGdp3Float32 ? "fp32" : "bf16", micros[kTimed / 2],
          micros[kTimed * 9 / 10], kTimed);
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

}  // namespace
