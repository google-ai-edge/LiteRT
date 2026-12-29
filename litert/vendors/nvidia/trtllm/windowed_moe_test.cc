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

#include "litert/vendors/nvidia/trtllm/windowed_moe.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/packed_expert_codec.h"
#include "weight_loader/streaming/testing/fake_expert_record_source.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_moe_reference.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"

namespace litert::nvidia {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::ExpertRecordSource;
using ::weight_loader::streaming::FloatToFp16;
using ::weight_loader::streaming::Fp16ToFloat;
using ::weight_loader::streaming::IoExecutor;
using ::weight_loader::streaming::WindowedMoeParams;
using ::weight_loader::streaming::WindowedMoeReference;
using ::weight_loader::streaming::WindowedRouterParams;
using ::weight_loader::streaming::WindowedRouterSelect;
using ::weight_loader::streaming::stream_testing::FakeExpertRecordSource;
using ::weight_loader::streaming::stream_testing::SyntheticRandom;

bool HasCudaDevice() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename T>
T Must(Expected<T> value) {
  EXPECT_TRUE(value.HasValue()) << value.Error().Message();
  return std::move(value.Value());
}

uint16_t FloatToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t bf16) {
  const uint32_t bits = static_cast<uint32_t>(bf16) << 16;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t count) { Reset(count); }
  ~DeviceBuffer() { Free(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Reset(size_t count) {
    Free();
    count_ = count;
    if (count_ > 0) {
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)),
                cudaSuccess);
    }
  }

  void CopyFromHost(const T* src, size_t count, cudaStream_t stream) {
    ASSERT_LE(count, count_);
    ASSERT_EQ(cudaMemcpyAsync(ptr_, src, count * sizeof(T),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
  }

  void CopyToHost(T* dst, size_t count, cudaStream_t stream) const {
    ASSERT_LE(count, count_);
    ASSERT_EQ(cudaMemcpyAsync(dst, ptr_, count * sizeof(T),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
  }

  T* data() const { return ptr_; }
  size_t size() const { return count_; }

 private:
  void Free() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      count_ = 0;
    }
  }

  T* ptr_ = nullptr;
  size_t count_ = 0;
};

struct CudaStreamGuard {
  cudaStream_t stream = nullptr;
  CudaStreamGuard() {
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
  }
  ~CudaStreamGuard() {
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
  }
};

LiteRtNvidiaWindowedMoeShape MakeShape(const ExpertRecordLayout& layout,
                                       int32_t rows, int32_t window,
                                       int32_t combine = 0,
                                       int32_t logits_type = 0,
                                       int32_t activation_type = 0,
                                       const std::vector<int32_t>& init = {}) {
  LiteRtNvidiaWindowedMoeShape s{};
  s.rows = rows;
  s.experts = static_cast<int32_t>(layout.num_experts);
  s.window = window;
  s.latent = static_cast<int32_t>(layout.latent_dim);
  s.ffw = static_cast<int32_t>(layout.ffw_dim);
  s.weight_bits = static_cast<int32_t>(layout.weight_bits);
  s.zero_point_offset = layout.weight_zero_point_offset;
  s.record_stride = static_cast<int32_t>(layout.record_stride);
  s.gate_offset = static_cast<int32_t>(layout.gate_packed_offset);
  s.down_offset = static_cast<int32_t>(layout.down_packed_offset);
  s.gate_scale_offset = static_cast<int32_t>(layout.gate_scale_offset);
  s.down_scale_offset = static_cast<int32_t>(layout.down_scale_offset);
  s.combine = combine;
  s.logits_type = logits_type;
  s.activation_type = activation_type;
  for (int32_t k = 0; k < window; ++k) {
    s.initial_ids[k] =
        static_cast<size_t>(k) < init.size() ? init[k] : k;
  }
  s.resident_scales = layout.resident_scales() ? 1 : 0;
  return s;
}

LiteRtNvidiaMoeStreamGroup MakeGroupStruct(
    const MoeStreamSession::GroupHandle& handle) {
  LiteRtNvidiaMoeStreamGroup g{};
  g.mailbox = handle.device_mailbox();
  g.shadow = handle.device_shadow();
  g.host_ring = handle.device_host_ring();
  g.device_ring = handle.device_ring();
  g.device_ready = handle.device_ready();
  g.host_ready = handle.device_host_ready();
  g.resident_scales = handle.resident_scales();
  g.scale_entry_bytes = handle.scale_entry_bytes();
  return g;
}

bool WaitUntilHostAndDeviceReady(const MoeStreamSession::GroupHandle& handle,
                                 const std::vector<int32_t>& ids,
                                 bool require_device,
                                 std::chrono::milliseconds timeout =
                                     std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const LiteRtNvidiaMoeStreamMailbox* mb = handle.host_mailbox();
  while (std::chrono::steady_clock::now() < deadline) {
    bool all_ok = true;
    for (size_t k = 0; k < ids.size(); ++k) {
      const int32_t hid = MoeStreamLoadAcquireI32(&mb->host_id[k]);
      const int32_t did = MoeStreamLoadAcquireI32(&mb->device_id[k]);
      if (require_device) {
        if (did != ids[k]) {
          all_ok = false;
          break;
        }
      } else {
        if (hid != ids[k] && did != ids[k]) {
          all_ok = false;
          break;
        }
      }
    }
    if (all_ok) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

void ExpectWithinTolerance(const std::vector<float>& got,
                           const std::vector<float>& ref, float rel_tol) {
  ASSERT_EQ(got.size(), ref.size());
  float max_ref = 0.0f;
  for (float v : ref) {
    max_ref = std::max(max_ref, std::fabs(v));
  }
  const float bound = rel_tol * std::max(1.0f, max_ref);
  float max_err = 0.0f;
  size_t worst_idx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i])) << "non-finite output at index " << i;
    const float err = std::fabs(got[i] - ref[i]);
    if (err > max_err) {
      max_err = err;
      worst_idx = i;
    }
  }
  EXPECT_LE(max_err, bound)
      << "max_err=" << max_err << " bound=" << bound << " at index "
      << worst_idx << " got=" << got[worst_idx] << " ref=" << ref[worst_idx];
}

struct SessionFixture {
  std::shared_ptr<MoeStreamSession> session;
  FakeExpertRecordSource* raw_source = nullptr;
  MoeStreamSession::GroupHandle handle;
  std::vector<uint8_t> bank_cache;
};

SessionFixture CreateSessionWithBank(
    const ExpertRecordLayout& layout, int32_t window, uint64_t seed,
    const MoeStreamSessionConfig& config,
    const std::vector<int32_t>& initial_ids = {}) {
  SessionFixture f;
  MoeStreamSession::SourceFactory factory =
      [&f, seed](uint32_t /*id*/, const ExpertRecordLayout& l,
                 uint64_t /*bank_len*/, IoExecutor* exec)
          -> Expected<std::unique_ptr<ExpertRecordSource>> {
    auto src = std::make_unique<FakeExpertRecordSource>(l, seed, exec);
    f.raw_source = src.get();
    return std::unique_ptr<ExpertRecordSource>(std::move(src));
  };
  f.session = Must(MoeStreamSession::Create(
      config, std::move(factory), CreateCudaMoeStreamDeviceBackend()));

  MoeStreamSession::GroupSpec spec;
  spec.external_buffer_id = 1;
  spec.bank_length = layout.bank_bytes();
  spec.window = window;
  spec.layout = layout;
  spec.initial_ids = initial_ids;
  f.handle = Must(f.session->AttachGroup(spec));
  return f;
}

void RunSingleMoeAccuracyCheck(uint32_t weight_bits, float zp,
                               int32_t activation_type,
                               bool non_canonical_offsets) {
  ExpertRecordLayout layout;
  if (non_canonical_offsets) {
    layout.num_experts = 24;
    layout.latent_dim = 64;
    layout.ffw_dim = 96;
    layout.weight_bits = weight_bits;
    layout.weight_zero_point_offset = zp;
    layout.record_alignment = 4096;
    const uint32_t packed =
        layout.ffw_dim * layout.latent_dim * weight_bits / 8u;
    const uint32_t g_scale = layout.ffw_dim * 2u;
    const uint32_t d_scale = layout.latent_dim * 2u;
    // Place scales first, then down, then gate (non-canonical order, padded).
    layout.down_scale_offset = 64;
    layout.gate_scale_offset = layout.down_scale_offset + d_scale + 32;
    layout.down_packed_offset =
        ((layout.gate_scale_offset + g_scale + 63) / 64) * 64;
    layout.gate_packed_offset =
        ((layout.down_packed_offset + packed + 63) / 64) * 64;
    layout.record_stride =
        ((layout.gate_packed_offset + packed + 4095) / 4096) * 4096;
    ASSERT_EQ(::weight_loader::streaming::ValidateExpertRecordLayout(
                  layout, layout.bank_bytes(), nullptr),
              kLiteRtStatusOk);
  } else {
    layout = ExpertRecordLayout::Canonical(
        /*num_experts=*/24, /*ffw_dim=*/96, /*latent_dim=*/64, weight_bits, zp);
  }

  constexpr int32_t kWindow = 8;
  constexpr uint64_t kSeed = 0x51a7beef1234ULL;
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 4;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, activation_type, init_ids);
  ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  const size_t act_elem_bytes = activation_type == 0 ? 4u : 2u;
  DeviceBuffer<uint8_t> d_z_in(layout.latent_dim * act_elem_bytes);
  DeviceBuffer<uint8_t> d_z_out(layout.latent_dim * act_elem_bytes);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.combine = WindowedRouterParams::kSqrtSoftmax;
  rparams.initial_window_ids = init_ids;

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;
  mparams.activation_quant = WindowedMoeParams::kNone;

  SyntheticRandom rng(kSeed ^ 0x9999ULL);
  std::vector<float> logits(layout.num_experts);
  std::vector<float> z_in_f32(layout.latent_dim);
  std::vector<uint16_t> z_in_16(layout.latent_dim);
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<float> z_out_got(layout.latent_dim);
  std::vector<uint16_t> z_out_16(layout.latent_dim);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);

  std::vector<uint8_t> rec_scratch(layout.record_stride);
  auto record_fn = [&](uint32_t expert) -> const uint8_t* {
    rec_scratch = fix.raw_source->ExpectedRecord(expert);
    return rec_scratch.data();
  };

  for (int step = 0; step < 12; ++step) {
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in_f32) v = rng.NextFloat(-1.5f, 1.5f);

    std::vector<float> z_in_for_ref = z_in_f32;
    if (activation_type == 0) {
      d_z_in.CopyFromHost(reinterpret_cast<const uint8_t*>(z_in_f32.data()),
                          z_in_f32.size() * sizeof(float), stream.stream);
    } else if (activation_type == 1) {
      for (size_t i = 0; i < layout.latent_dim; ++i) {
        z_in_16[i] = FloatToFp16(z_in_f32[i]);
        z_in_for_ref[i] = Fp16ToFloat(z_in_16[i]);
      }
      d_z_in.CopyFromHost(reinterpret_cast<const uint8_t*>(z_in_16.data()),
                          z_in_16.size() * sizeof(uint16_t), stream.stream);
    } else {
      for (size_t i = 0; i < layout.latent_dim; ++i) {
        z_in_16[i] = FloatToBf16(z_in_f32[i]);
        z_in_for_ref[i] = Bf16ToFloat(z_in_16[i]);
      }
      d_z_in.CopyFromHost(reinterpret_cast<const uint8_t*>(z_in_16.data()),
                          z_in_16.size() * sizeof(uint16_t), stream.stream);
    }

    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                  &shape, &group, d_logits.data(), d_state.data(),
                  d_state.data(), d_trace.data(), d_weights.data(),
                  stream.stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape, &group, d_z_in.data(), d_trace.data(),
                  d_weights.data(), d_ws.data(), d_z_out.data(), stream.stream),
              cudaSuccess);

    if (activation_type == 0) {
      d_z_out.CopyToHost(reinterpret_cast<uint8_t*>(z_out_got.data()),
                         z_out_got.size() * sizeof(float), stream.stream);
    } else {
      d_z_out.CopyToHost(reinterpret_cast<uint8_t*>(z_out_16.data()),
                         z_out_16.size() * sizeof(uint16_t), stream.stream);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    if (activation_type == 1) {
      for (size_t i = 0; i < layout.latent_dim; ++i) {
        z_out_got[i] = Fp16ToFloat(z_out_16[i]);
      }
    } else if (activation_type == 2) {
      for (size_t i = 0; i < layout.latent_dim; ++i) {
        z_out_got[i] = Bf16ToFloat(z_out_16[i]);
      }
    }

    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    WindowedMoeReference(mparams, record_fn, z_in_for_ref.data(),
                         trace_ref.data(), weights_ref.data(),
                         z_out_ref.data());

    ExpectWithinTolerance(z_out_got, z_out_ref,
                          activation_type == 0 ? 1e-3f : 3e-2f);
  }
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

// ---------------------------------------------------------------------------
// Required N3 test cases (§12.2)
// ---------------------------------------------------------------------------

TEST(WindowedMoeTest, RouterMatchesReferenceBitExact) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  CudaStreamGuard stream;
  constexpr int32_t kE = 128;
  constexpr int32_t kK = 8;
  constexpr int32_t kSteps = 1024;
  SyntheticRandom rng(42);

  for (int32_t combine : {0, 1, 2}) {
    for (int32_t logits_type : {0, 1, 2}) {
      LiteRtNvidiaWindowedMoeShape shape{};
      shape.rows = 1;
      shape.experts = kE;
      shape.window = kK;
      shape.combine = combine;
      shape.logits_type = logits_type;
      std::vector<int32_t> init_ids = {7, 3, 19, 0, 55, 12, 100, 42};
      for (int32_t k = 0; k < kK; ++k) shape.initial_ids[k] = init_ids[k];
      ASSERT_TRUE(LiteRtNvidiaWindowedRouterSupports(&shape));

      WindowedRouterParams ref_params;
      ref_params.num_experts = kE;
      ref_params.window_size = kK;
      ref_params.rows = 1;
      ref_params.combine = static_cast<WindowedRouterParams::Combine>(combine);
      ref_params.initial_window_ids = init_ids;

      const size_t logit_bytes = logits_type == 0 ? 4u : 2u;
      DeviceBuffer<uint8_t> d_logits(kE * logit_bytes);
      DeviceBuffer<int32_t> d_state_in(kK + 1);
      DeviceBuffer<int32_t> d_state_out(kK + 1);
      DeviceBuffer<int32_t> d_trace(kK + 1);
      DeviceBuffer<float> d_weights(kK);

      std::vector<int32_t> state_ref(kK + 1, 0);
      std::vector<int32_t> state_gpu(kK + 1, 0);
      std::vector<int32_t> trace_ref(kK + 1, 0);
      std::vector<int32_t> trace_gpu(kK + 1, 0);
      std::vector<float> weights_ref(kK, 0.0f);
      std::vector<float> weights_gpu(kK, 0.0f);
      std::vector<float> logits_f32(kE);
      std::vector<uint16_t> logits_16(kE);

      const int num_steps = (combine == 0 && logits_type == 0) ? kSteps : 64;
      for (int s = 0; s < num_steps; ++s) {
        for (int32_t e = 0; e < kE; ++e) {
          logits_f32[e] = rng.NextFloat(-4.0f, 4.0f);
        }
        // Inject forced ties and forced re-selects periodically.
        if (s % 13 == 0) {
          logits_f32[5] = 10.0f;
          logits_f32[17] = 10.0f;
          logits_f32[99] = 10.0f;
        }
        if (s % 17 == 0 && s > 0) {
          const int32_t slot = static_cast<int32_t>(
              static_cast<uint32_t>(state_ref[kK]) % static_cast<uint32_t>(kK));
          logits_f32[state_ref[slot]] = 20.0f;
        }

        std::vector<float> logits_for_ref = logits_f32;
        if (logits_type == 0) {
          d_logits.CopyFromHost(
              reinterpret_cast<const uint8_t*>(logits_f32.data()),
              kE * sizeof(float), stream.stream);
        } else if (logits_type == 1) {
          for (int32_t e = 0; e < kE; ++e) {
            logits_16[e] = FloatToFp16(logits_f32[e]);
            logits_for_ref[e] = Fp16ToFloat(logits_16[e]);
          }
          d_logits.CopyFromHost(
              reinterpret_cast<const uint8_t*>(logits_16.data()),
              kE * sizeof(uint16_t), stream.stream);
        } else {
          for (int32_t e = 0; e < kE; ++e) {
            logits_16[e] = FloatToBf16(logits_f32[e]);
            logits_for_ref[e] = Bf16ToFloat(logits_16[e]);
          }
          d_logits.CopyFromHost(
              reinterpret_cast<const uint8_t*>(logits_16.data()),
              kE * sizeof(uint16_t), stream.stream);
        }

        d_state_in.CopyFromHost(state_gpu.data(), state_gpu.size(),
                                stream.stream);
        ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                      &shape, /*group=*/nullptr, d_logits.data(),
                      d_state_in.data(), d_state_out.data(), d_trace.data(),
                      d_weights.data(), stream.stream),
                  cudaSuccess);
        d_state_out.CopyToHost(state_gpu.data(), state_gpu.size(),
                               stream.stream);
        d_trace.CopyToHost(trace_gpu.data(), trace_gpu.size(), stream.stream);
        d_weights.CopyToHost(weights_gpu.data(), weights_gpu.size(),
                             stream.stream);
        ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

        WindowedRouterSelect(ref_params, logits_for_ref.data(), kE,
                             state_ref.data(), state_ref.data(),
                             trace_ref.data(), weights_ref.data());

        ASSERT_EQ(state_gpu, state_ref)
            << "combine=" << combine << " logits_type=" << logits_type
            << " step=" << s;
        ASSERT_EQ(trace_gpu, trace_ref);
        for (int32_t k = 0; k < kK; ++k) {
          EXPECT_NEAR(weights_gpu[k], weights_ref[k], 1e-5f);
        }
      }
    }
  }
}

TEST(WindowedMoeTest, RouterHandlesLargeExpertCounts) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  CudaStreamGuard stream;
  SyntheticRandom rng(1337);
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  for (int32_t E : {65536, 65537, 100000}) {
    DeviceBuffer<float> d_logits(E);
    std::vector<float> logits(E);

    for (int32_t K : {1, 8, 256}) {
      LiteRtNvidiaWindowedMoeShape shape{};
      shape.rows = 1;
      shape.experts = E;
      shape.window = K;
      shape.combine = 0;
      shape.logits_type = 0;

      // Initial ids including pairs that share a 512-thread scan stride.
      std::vector<int32_t> init_ids(K);
      for (int32_t k = 0; k < K; ++k) {
        init_ids[k] = (k % 2 == 0) ? (k * 3) : (k * 3 + 512);
        if (init_ids[k] >= E) init_ids[k] = k;
        shape.initial_ids[k] = init_ids[k];
      }
      // Ensure distinctness.
      for (int32_t k = 0; k < K; ++k) {
        for (int32_t j = 0; j < k; ++j) {
          if (init_ids[k] == init_ids[j]) {
            init_ids[k] = E - 1 - k;
            shape.initial_ids[k] = init_ids[k];
          }
        }
      }
      ASSERT_TRUE(LiteRtNvidiaWindowedRouterSupports(&shape));

      WindowedRouterParams ref_params;
      ref_params.num_experts = E;
      ref_params.window_size = K;
      ref_params.rows = 1;
      ref_params.combine = WindowedRouterParams::kSqrtSoftmax;
      ref_params.initial_window_ids = init_ids;

      DeviceBuffer<int32_t> d_state(K + 1);
      DeviceBuffer<int32_t> d_trace(K + 1);
      DeviceBuffer<float> d_weights(K);

      std::vector<int32_t> state_ref(K + 1, 0);
      std::vector<int32_t> state_gpu(K + 1, 0);
      std::vector<int32_t> trace_ref(K + 1, 0);
      std::vector<int32_t> trace_gpu(K + 1, 0);
      std::vector<float> weights_ref(K, 0.0f);
      std::vector<float> weights_gpu(K, 0.0f);

      // 4 targeted steps:
      // 0: best expert at E - 1, NaNs scattered (incl. e = 0)
      // 1: cross-thread ties across distant 512-strides
      // 2: protected ids have highest logits -> must be skipped
      // 3: random logits
      for (int step = 0; step < 4; ++step) {
        for (int32_t e = 0; e < E; ++e) {
          logits[e] = rng.NextFloat(-3.0f, 3.0f);
        }
        if (step == 0) {
          logits[0] = qnan;
          logits[512] = qnan;
          logits[E - 2] = qnan;
          logits[E - 1] = 50.0f;
          // Ensure E-1 is not protected on step 0 if K==256.
          if (K > 1) {
            for (int32_t k = 1; k < K; ++k) {
              if (init_ids[k] == E - 1) logits[E - 1] = 2.0f;
            }
          }
        } else if (step == 1) {
          // Cross-thread ties (different threads mod 512): lowest id wins.
          logits[1024 + 7] = 42.0f;
          logits[4096 + 300] = 42.0f;
          logits[E - 1] = 42.0f;
          logits[512 + 7] = qnan;
        } else if (step == 2) {
          // Give every protected slot a huge logit so skipping is tested.
          const uint32_t slot = static_cast<uint32_t>(state_ref[K]) %
                                static_cast<uint32_t>(K);
          for (int32_t k = 0; k < K; ++k) {
            if (static_cast<uint32_t>(k) != slot) {
              logits[state_ref[k]] = 100.0f;
            }
          }
        }

        d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
        d_state.CopyFromHost(state_gpu.data(), state_gpu.size(), stream.stream);
        ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                      &shape, /*group=*/nullptr, d_logits.data(),
                      d_state.data(), d_state.data(), d_trace.data(),
                      d_weights.data(), stream.stream),
                  cudaSuccess);
        d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
        d_trace.CopyToHost(trace_gpu.data(), trace_gpu.size(), stream.stream);
        d_weights.CopyToHost(weights_gpu.data(), weights_gpu.size(),
                             stream.stream);
        ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

        WindowedRouterSelect(ref_params, logits.data(), E, state_ref.data(),
                             state_ref.data(), trace_ref.data(),
                             weights_ref.data());

        ASSERT_EQ(state_gpu, state_ref)
            << "E=" << E << " K=" << K << " step=" << step;
        ASSERT_EQ(trace_gpu, trace_ref);
        for (int32_t k = 0; k < K; ++k) {
          if (std::isfinite(weights_ref[k])) {
            EXPECT_NEAR(weights_gpu[k], weights_ref[k], 1e-4f);
          }
        }
      }
    }
  }
}

TEST(WindowedMoeTest, RouterSharedMemoryIsIndependentOfE) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  for (int32_t logits_type : {0, 1, 2}) {
    cudaFuncAttributes baseline{};
    int32_t grid_blocks = 0;
    int32_t block_threads = 0;
    ASSERT_EQ(LiteRtNvidiaWindowedRouterKernelInfo(logits_type, &baseline,
                                                   &grid_blocks,
                                                   &block_threads),
              cudaSuccess);
    EXPECT_EQ(grid_blocks, 1);
    EXPECT_EQ(block_threads, 512);
    EXPECT_GT(baseline.sharedSizeBytes, 0u);
    EXPECT_LE(baseline.sharedSizeBytes, 16384u);

    // The same single-block kernel handles every E without dynamic smem.
    for (int32_t E : {16, 4096, 65536, 100000}) {
      LiteRtNvidiaWindowedMoeShape shape{};
      shape.rows = 1;
      shape.experts = E;
      shape.window = std::min(E - 1, 256);
      shape.combine = 0;
      shape.logits_type = logits_type;
      EXPECT_TRUE(LiteRtNvidiaWindowedRouterSupports(&shape));

      cudaFuncAttributes attrs{};
      int32_t gb = 0;
      int32_t bt = 0;
      ASSERT_EQ(LiteRtNvidiaWindowedRouterKernelInfo(logits_type, &attrs, &gb,
                                                     &bt),
                cudaSuccess);
      EXPECT_EQ(attrs.sharedSizeBytes, baseline.sharedSizeBytes);
      EXPECT_EQ(gb, 1);
      EXPECT_EQ(bt, 512);
    }
  }
}

TEST(WindowedMoeTest, RouterUpdatesStateInPlace) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  CudaStreamGuard stream;
  constexpr int32_t kE = 64;
  constexpr int32_t kK = 16;
  LiteRtNvidiaWindowedMoeShape shape{};
  shape.rows = 4;
  shape.experts = kE;
  shape.window = kK;
  shape.combine = 0;
  shape.logits_type = 0;
  std::vector<int32_t> init_ids(kK);
  for (int32_t k = 0; k < kK; ++k) {
    init_ids[k] = (k * 3) % kE;
    shape.initial_ids[k] = init_ids[k];
  }

  WindowedRouterParams ref_params;
  ref_params.num_experts = kE;
  ref_params.window_size = kK;
  ref_params.rows = shape.rows;
  ref_params.combine = WindowedRouterParams::kSqrtSoftmax;
  ref_params.initial_window_ids = init_ids;

  DeviceBuffer<float> d_logits(shape.rows * kE);
  DeviceBuffer<int32_t> d_state(kK + 1);
  DeviceBuffer<int32_t> d_trace(shape.rows * (kK + 1));
  DeviceBuffer<float> d_weights(shape.rows * kK);

  std::vector<int32_t> state_ref(kK + 1, 0);
  std::vector<int32_t> state_gpu(kK + 1, 0);
  d_state.CopyFromHost(state_gpu.data(), state_gpu.size(), stream.stream);

  SyntheticRandom rng(777);
  std::vector<float> logits(shape.rows * kE);
  std::vector<int32_t> trace_ref(shape.rows * (kK + 1));
  std::vector<int32_t> trace_gpu(shape.rows * (kK + 1));
  std::vector<float> weights_ref(shape.rows * kK);
  std::vector<float> weights_gpu(shape.rows * kK);

  for (int iter = 0; iter < 16; ++iter) {
    for (float& v : logits) v = rng.NextFloat(-3.0f, 3.0f);
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    // Deliberately pass d_state.data() for BOTH state_in and state_out.
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                  &shape, /*group=*/nullptr, d_logits.data(), d_state.data(),
                  d_state.data(), d_trace.data(), d_weights.data(),
                  stream.stream),
              cudaSuccess);
    d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
    d_trace.CopyToHost(trace_gpu.data(), trace_gpu.size(), stream.stream);
    d_weights.CopyToHost(weights_gpu.data(), weights_gpu.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(ref_params, logits.data(), kE, state_ref.data(),
                         state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    ASSERT_EQ(state_gpu, state_ref) << "iter=" << iter;
    ASSERT_EQ(trace_gpu, trace_ref);
    for (size_t i = 0; i < weights_ref.size(); ++i) {
      EXPECT_NEAR(weights_gpu[i], weights_ref[i], 1e-5f);
    }
  }
}

TEST(WindowedMoeTest, MoeWindow256MatchesReference) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/320, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 256;
  constexpr uint64_t kSeed = 0x256256ULL;

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 8;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.combine = WindowedRouterParams::kSqrtSoftmax;
  rparams.initial_window_ids = init_ids;

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;

  SyntheticRandom rng(kSeed + 1);
  std::vector<float> logits(layout.num_experts);
  std::vector<float> z_in(layout.latent_dim);
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<float> z_out_got(layout.latent_dim);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  std::vector<uint8_t> rec_scratch;

  for (int step = 0; step < 6; ++step) {
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

    ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                  &shape, &group, d_logits.data(), d_state.data(),
                  d_state.data(), d_trace.data(), d_weights.data(),
                  stream.stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape, &group, d_z_in.data(), d_trace.data(),
                  d_weights.data(), d_ws.data(), d_z_out.data(), stream.stream),
              cudaSuccess);
    d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    WindowedMoeReference(
        mparams,
        [&](uint32_t expert) -> const uint8_t* {
          rec_scratch = fix.raw_source->ExpectedRecord(expert);
          return rec_scratch.data();
        },
        z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());
    ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
  }
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

TEST(WindowedMoeTest, ColdWindowAcquiresInParallel) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/520, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 256;
  constexpr int32_t kIoThreads = 16;
  constexpr uint64_t kSeed = 0xc01d256ULL;

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = kIoThreads;
  cfg.watchdog_timeout_ms = 10000;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  // Block reads so we can prove all reader threads receive work concurrently
  // from a single cold-window doorbell before releasing them.
  fix.raw_source->BlockReads();

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  // Reset to a completely disjoint 256-expert window [256..511].
  std::vector<int32_t> cold_trace(kWindow + 1);
  for (int32_t k = 0; k < kWindow; ++k) cold_trace[k] = 256 + k;
  cold_trace[kWindow] = 1;  // slot_t = 0
  std::vector<float> weights(kWindow, 1.0f / static_cast<float>(kWindow));
  std::vector<float> z_in(layout.latent_dim);
  SyntheticRandom rng(kSeed + 9);
  for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);

  d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
  d_trace.CopyFromHost(cold_trace.data(), cold_trace.size(), stream.stream);
  d_weights.CopyFromHost(weights.data(), weights.size(), stream.stream);

  const uint32_t doorbells_before =
      MoeStreamLoadAcquireU32(&fix.handle.host_mailbox()->stat_doorbells);

  // Launch MoE directly as primary poster (`router_bound = 0`) so Launch 1
  // rings one doorbell and acquires all 255 resident slots in parallel.
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoeEx(
                &shape, &group, /*router_bound=*/0, d_z_in.data(),
                d_trace.data(), d_weights.data(), d_ws.data(), d_z_out.data(),
                stream.stream),
            cudaSuccess);

  // Wait until all kIoThreads reader threads are simultaneously blocked on
  // reads triggered by that single doorbell, then release them together.
  ASSERT_TRUE(fix.raw_source->WaitForBlockedReads(kIoThreads,
                                                  std::chrono::seconds(5)));
  fix.raw_source->ReleaseReads();

  std::vector<float> z_out_got(layout.latent_dim);
  d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  const uint32_t doorbells_after =
      MoeStreamLoadAcquireU32(&fix.handle.host_mailbox()->stat_doorbells);
  EXPECT_EQ(doorbells_after - doorbells_before, 1u);

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<uint8_t> rec_scratch;
  WindowedMoeReference(
      mparams,
      [&](uint32_t expert) -> const uint8_t* {
        rec_scratch = fix.raw_source->ExpectedRecord(expert);
        return rec_scratch.data();
      },
      z_in.data(), cold_trace.data(), weights.data(), z_out_ref.data());

  ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

TEST(WindowedMoeTest, MoeMatchesReferenceCint2) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  for (int32_t act_type : {0, 1, 2}) {
    RunSingleMoeAccuracyCheck(/*weight_bits=*/2, /*zp=*/1.5f, act_type,
                              /*non_canonical_offsets=*/false);
  }
  // Also verify non-canonical record field offsets.
  RunSingleMoeAccuracyCheck(/*weight_bits=*/2, /*zp=*/1.5f,
                            /*activation_type=*/0,
                            /*non_canonical_offsets=*/true);
}

TEST(WindowedMoeTest, MoeMatchesReferenceInt2OffsetTwo) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  for (int32_t act_type : {0, 1, 2}) {
    RunSingleMoeAccuracyCheck(/*weight_bits=*/2, /*zp=*/2.0f, act_type,
                              /*non_canonical_offsets=*/false);
  }
}

TEST(WindowedMoeTest, MoeMatchesReferenceInt4) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  for (int32_t act_type : {0, 1, 2}) {
    RunSingleMoeAccuracyCheck(/*weight_bits=*/4, /*zp=*/8.0f, act_type,
                              /*non_canonical_offsets=*/false);
  }
  RunSingleMoeAccuracyCheck(/*weight_bits=*/4, /*zp=*/8.0f,
                            /*activation_type=*/0,
                            /*non_canonical_offsets=*/true);
}

TEST(WindowedMoeTest, ReadsHostRingBeforePromotion) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 4;

  // Disable device ring so every slot is served straight from pinned host ring.
  MoeStreamSessionConfig cfg;
  cfg.device_cache_bytes = 0;
  cfg.host_ring_only = true;
  cfg.enable_calibration = false;
  cfg.io_threads = 2;
  auto fix = CreateSessionWithBank(layout, kWindow, /*seed=*/0x1057ULL, cfg);
  ASSERT_FALSE(fix.handle.has_device_ring());
  ASSERT_EQ(fix.handle.device_ring(), nullptr);

  std::vector<int32_t> init_ids = {0, 1, 2, 3};
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/false));

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.initial_window_ids = init_ids;

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;

  SyntheticRandom rng(0x1058ULL);
  std::vector<float> logits(layout.num_experts);
  std::vector<float> z_in(layout.latent_dim);
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<float> z_out_got(layout.latent_dim);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  std::vector<uint8_t> rec_scratch;

  for (int step = 0; step < 8; ++step) {
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

    ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                  &shape, &group, d_logits.data(), d_state.data(),
                  d_state.data(), d_trace.data(), d_weights.data(),
                  stream.stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape, &group, d_z_in.data(), d_trace.data(),
                  d_weights.data(), d_ws.data(), d_z_out.data(), stream.stream),
              cudaSuccess);
    d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    WindowedMoeReference(
        mparams,
        [&](uint32_t expert) -> const uint8_t* {
          rec_scratch = fix.raw_source->ExpectedRecord(expert);
          return rec_scratch.data();
        },
        z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());
    ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
  }

  const uint32_t host_reads =
      MoeStreamLoadAcquireU32(&fix.handle.host_mailbox()->stat_host_reads);
  EXPECT_GT(host_reads, 0u);
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

TEST(WindowedMoeTest, OnlyTheArrivingSlotStalls) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 8;

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 2;
  auto fix = CreateSessionWithBank(layout, kWindow, /*seed=*/0xaaaaULL, cfg);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  // Add a substantial delay so any slot read by the host forces a GPU stall.
  fix.raw_source->SetDelay(std::chrono::milliseconds(30));

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  // Force slot 0 to replace expert 0 with expert 12 (all other 7 slots stay
  // resident on the device ring).
  std::vector<float> logits(layout.num_experts, -1.0f);
  logits[12] = 10.0f;
  std::vector<float> z_in(layout.latent_dim, 0.25f);
  d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
  d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

  const uint32_t stalls_before =
      MoeStreamLoadAcquireU32(&fix.handle.host_mailbox()->stat_stalls);

  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);

  std::vector<float> z_out_got(layout.latent_dim);
  d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  const uint32_t stalls_after =
      MoeStreamLoadAcquireU32(&fix.handle.host_mailbox()->stat_stalls);
  // Exactly 1 stall: the arriving slot 0. None of the 7 resident slots stalled.
  EXPECT_EQ(stalls_after - stalls_before, 1u);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.initial_window_ids = init_ids;
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                       state_ref.data(), state_ref.data(), trace_ref.data(),
                       weights_ref.data());

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<uint8_t> rec_scratch;
  WindowedMoeReference(
      mparams,
      [&](uint32_t expert) -> const uint8_t* {
        rec_scratch = fix.raw_source->ExpectedRecord(expert);
        return rec_scratch.data();
      },
      z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());
  ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

TEST(WindowedMoeTest, FailedReadYieldsZerosAndLatchedStatus) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 4;

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 2;
  auto fix = CreateSessionWithBank(layout, kWindow, /*seed=*/0xdeadULL, cfg);
  std::vector<int32_t> init_ids = {0, 1, 2, 3};
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  // Poison slot 0 of the host ring with NaN-producing bytes and fail expert 9.
  auto* host_slot0 =
      const_cast<uint8_t*>(fix.handle.host_ring());
  std::memset(host_slot0, 0xff, layout.record_stride);
  fix.raw_source->FailExpert(9);

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_init(kWindow + 1, 0);
  d_state.CopyFromHost(state_init.data(), state_init.size(), stream.stream);

  // Fill z_out with non-zero sentinel values before launch to prove Launch 4
  // overwrites every element with 0.0f on failure.
  std::vector<float> sentinel(layout.latent_dim, 123.45f);
  d_z_out.CopyFromHost(sentinel.data(), sentinel.size(), stream.stream);

  std::vector<float> logits(layout.num_experts, -1.0f);
  logits[9] = 10.0f;  // slot 0 will request failing expert 9
  std::vector<float> z_in(layout.latent_dim, 1.0f);
  d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
  d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);

  std::vector<float> z_out_got(layout.latent_dim, -1.0f);
  d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  for (size_t i = 0; i < z_out_got.size(); ++i) {
    EXPECT_EQ(z_out_got[i], 0.0f) << "index=" << i;
  }

  const uint32_t dev_status =
      MoeStreamHostLoadDeviceStatus(fix.handle.host_mailbox());
  EXPECT_NE(dev_status, 0u);
  EXPECT_EQ(MoeStreamStatusError(dev_status),
            kLiteRtNvidiaMoeStreamHostFailed);
  EXPECT_FALSE(fix.session->CheckStatus().HasValue());

  // A subsequent launch also fails fast and writes zeros without reading ring.
  d_z_out.CopyFromHost(sentinel.data(), sentinel.size(), stream.stream);
  logits[9] = -1.0f;
  logits[10] = 10.0f;
  d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);
  d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  for (size_t i = 0; i < z_out_got.size(); ++i) {
    EXPECT_EQ(z_out_got[i], 0.0f) << "second launch index=" << i;
  }

  fix.session->Stop();
}

TEST(WindowedMoeTest, TimeoutWhenHostNeverAnswers) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/16, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 4;
  constexpr int32_t kWatchdogMs = 200;

  MoeStreamSessionConfig cfg;
  cfg.watchdog_timeout_ms = kWatchdogMs;
  cfg.heartbeat_period_us = 1000;
  cfg.enable_calibration = false;
  cfg.io_threads = 2;
  auto fix = CreateSessionWithBank(layout, kWindow, /*seed=*/0x71aeULL, cfg);
  std::vector<int32_t> init_ids = {0, 1, 2, 3};
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  // Block reads so the server heartbeat keeps ticking while the requested
  // expert is never published, triggering the bounded watchdog timeout.
  fix.raw_source->BlockReads();

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_init(kWindow + 1, 0);
  d_state.CopyFromHost(state_init.data(), state_init.size(), stream.stream);
  std::vector<float> sentinel(layout.latent_dim, 9.0f);
  d_z_out.CopyFromHost(sentinel.data(), sentinel.size(), stream.stream);

  std::vector<float> logits(layout.num_experts, -1.0f);
  logits[11] = 10.0f;
  std::vector<float> z_in(layout.latent_dim, 0.5f);
  d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
  d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);

  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);

  std::vector<float> z_out_got(layout.latent_dim, -1.0f);
  d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();

  EXPECT_LE(elapsed_ms, kWatchdogMs + 2000);
  for (size_t i = 0; i < z_out_got.size(); ++i) {
    EXPECT_EQ(z_out_got[i], 0.0f) << "index=" << i;
  }
  const uint32_t dev_status =
      MoeStreamHostLoadDeviceStatus(fix.handle.host_mailbox());
  EXPECT_EQ(MoeStreamStatusError(dev_status), kLiteRtNvidiaMoeStreamTimeout);
  EXPECT_FALSE(fix.session->CheckStatus().HasValue());

  fix.raw_source->ReleaseReads();
  fix.session->Stop();
}

TEST(WindowedMoeTest, ReplaysUnderGlobalCaptureMode) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/32, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 8;
  constexpr uint64_t kSeed = 0x6a9f00dULL;

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = true;
  cfg.io_threads = 4;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));
  ASSERT_TRUE(fix.session->WaitForCalibrationForTest());

  const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  // Capture [router -> MoE] under cudaStreamCaptureModeGlobal while the
  // session's server and transfer threads are live.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream.stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, 0), cudaSuccess);

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.initial_window_ids = init_ids;

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;

  SyntheticRandom rng(kSeed + 123);
  std::vector<float> logits(layout.num_experts);
  std::vector<float> z_in(layout.latent_dim);
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<float> z_out_got(layout.latent_dim);
  std::vector<int32_t> state_gpu(kWindow + 1);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  std::vector<uint8_t> rec_scratch;

  constexpr int kReplays = 120;
  for (int step = 0; step < kReplays; ++step) {
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);
    // Mix in periodic re-selects to exercise doorbell bypass inside graph.
    if (step % 7 == 0 && step > 0) {
      const uint32_t slot = static_cast<uint32_t>(state_ref[kWindow]) %
                            static_cast<uint32_t>(kWindow);
      logits[state_ref[slot]] = 15.0f;
    }

    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, stream.stream), cudaSuccess);
    d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
    d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    WindowedMoeReference(
        mparams,
        [&](uint32_t expert) -> const uint8_t* {
          rec_scratch = fix.raw_source->ExpectedRecord(expert);
          return rec_scratch.data();
        },
        z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());

    ASSERT_EQ(state_gpu, state_ref) << "replay=" << step;
    ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
  }

  EXPECT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

class WindowedMoeRingModeTest : public ::testing::TestWithParam<bool> {};

TEST_P(WindowedMoeRingModeTest, MultiRowEqualsSingleRows) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const bool host_ring_only = GetParam();
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/24, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/4, /*zero_point_offset=*/8.0f);
  constexpr int32_t kWindow = 6;
  constexpr int32_t kRows = 8;
  constexpr uint64_t kSeed = 0x7007ULL;

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.host_ring_only = host_ring_only;
  cfg.io_threads = 4;
  auto fix_multi = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  auto fix_single = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  EXPECT_EQ(fix_multi.handle.has_device_ring(), !host_ring_only);
  EXPECT_EQ(fix_single.handle.has_device_ring(), !host_ring_only);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(
      fix_multi.handle, init_ids, /*require_device=*/!host_ring_only));
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(
      fix_single.handle, init_ids, /*require_device=*/!host_ring_only));

  const auto shape_multi = MakeShape(layout, kRows, kWindow, /*combine=*/0,
                                     /*logits_type=*/0, /*activation_type=*/0,
                                     init_ids);
  const auto shape_single = MakeShape(layout, /*rows=*/1, kWindow,
                                      /*combine=*/0, /*logits_type=*/0,
                                      /*activation_type=*/0, init_ids);
  const LiteRtNvidiaMoeStreamGroup group_multi =
      MakeGroupStruct(fix_multi.handle);
  const LiteRtNvidiaMoeStreamGroup group_single =
      MakeGroupStruct(fix_single.handle);

  SyntheticRandom rng(kSeed + 55);
  std::vector<float> logits(kRows * layout.num_experts);
  std::vector<float> z_in(kRows * layout.latent_dim);
  for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
  for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);

  CudaStreamGuard stream;
  // Multi-row run.
  DeviceBuffer<float> d_logits_m(logits.size());
  DeviceBuffer<int32_t> d_state_m(kWindow + 1);
  DeviceBuffer<int32_t> d_trace_m(kRows * (kWindow + 1));
  DeviceBuffer<float> d_weights_m(kRows * kWindow);
  DeviceBuffer<float> d_z_in_m(z_in.size());
  DeviceBuffer<float> d_z_out_m(z_in.size());
  DeviceBuffer<uint8_t> d_ws_m(
      LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape_multi));

  std::vector<int32_t> zero_state(kWindow + 1, 0);
  d_logits_m.CopyFromHost(logits.data(), logits.size(), stream.stream);
  d_z_in_m.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
  d_state_m.CopyFromHost(zero_state.data(), zero_state.size(), stream.stream);

  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape_multi, &group_multi, d_logits_m.data(), d_state_m.data(),
                d_state_m.data(), d_trace_m.data(), d_weights_m.data(),
                stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape_multi, &group_multi, d_z_in_m.data(), d_trace_m.data(),
                d_weights_m.data(), d_ws_m.data(), d_z_out_m.data(),
                stream.stream),
            cudaSuccess);

  std::vector<int32_t> state_multi_out(kWindow + 1);
  std::vector<int32_t> trace_multi_out(kRows * (kWindow + 1));
  std::vector<float> z_out_multi(z_in.size());
  d_state_m.CopyToHost(state_multi_out.data(), state_multi_out.size(),
                       stream.stream);
  d_trace_m.CopyToHost(trace_multi_out.data(), trace_multi_out.size(),
                       stream.stream);
  d_z_out_m.CopyToHost(z_out_multi.data(), z_out_multi.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  // Repeated single-row runs.
  DeviceBuffer<float> d_logits_s(layout.num_experts);
  DeviceBuffer<int32_t> d_state_s(kWindow + 1);
  DeviceBuffer<int32_t> d_trace_s(kWindow + 1);
  DeviceBuffer<float> d_weights_s(kWindow);
  DeviceBuffer<float> d_z_in_s(layout.latent_dim);
  DeviceBuffer<float> d_z_out_s(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws_s(
      LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape_single));
  d_state_s.CopyFromHost(zero_state.data(), zero_state.size(), stream.stream);

  std::vector<int32_t> trace_single_all(kRows * (kWindow + 1));
  std::vector<float> z_out_single_all(z_in.size());
  for (int32_t r = 0; r < kRows; ++r) {
    d_logits_s.CopyFromHost(logits.data() + r * layout.num_experts,
                            layout.num_experts, stream.stream);
    d_z_in_s.CopyFromHost(z_in.data() + r * layout.latent_dim,
                          layout.latent_dim, stream.stream);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                  &shape_single, &group_single, d_logits_s.data(),
                  d_state_s.data(), d_state_s.data(), d_trace_s.data(),
                  d_weights_s.data(), stream.stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape_single, &group_single, d_z_in_s.data(),
                  d_trace_s.data(), d_weights_s.data(), d_ws_s.data(),
                  d_z_out_s.data(), stream.stream),
              cudaSuccess);
    d_trace_s.CopyToHost(trace_single_all.data() + r * (kWindow + 1),
                         kWindow + 1, stream.stream);
    d_z_out_s.CopyToHost(z_out_single_all.data() + r * layout.latent_dim,
                         layout.latent_dim, stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  }
  std::vector<int32_t> state_single_out(kWindow + 1);
  d_state_s.CopyToHost(state_single_out.data(), state_single_out.size(),
                       stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  EXPECT_EQ(state_multi_out, state_single_out);
  EXPECT_EQ(trace_multi_out, trace_single_all);
  ExpectWithinTolerance(z_out_multi, z_out_single_all, 1e-5f);

  // Also compare against CPU reference.
  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = kRows;
  rparams.initial_window_ids = init_ids;
  std::vector<int32_t> state_ref(kWindow + 1, 0);
  std::vector<int32_t> trace_ref(kRows * (kWindow + 1));
  std::vector<float> weights_ref(kRows * kWindow);
  WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                       state_ref.data(), state_ref.data(), trace_ref.data(),
                       weights_ref.data());
  EXPECT_EQ(state_multi_out, state_ref);
  EXPECT_EQ(trace_multi_out, trace_ref);

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = kRows;
  std::vector<float> z_out_ref(z_in.size());
  std::vector<uint8_t> rec_scratch;
  WindowedMoeReference(
      mparams,
      [&](uint32_t expert) -> const uint8_t* {
        rec_scratch = fix_multi.raw_source->ExpectedRecord(expert);
        return rec_scratch.data();
      },
      z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());
  ExpectWithinTolerance(z_out_multi, z_out_ref, 1e-3f);

  EXPECT_TRUE(fix_multi.session->CheckStatus().HasValue());
  EXPECT_TRUE(fix_single.session->CheckStatus().HasValue());
  fix_multi.session->Stop();
  fix_single.session->Stop();
}

INSTANTIATE_TEST_SUITE_P(
    WindowedMoeTest, WindowedMoeRingModeTest, ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
      return info.param ? "HostRingOnly" : "DeviceRing";
    });

TEST(WindowedMoeTest, RetargetWhilePromotionPending) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/48, /*latent_dim=*/64, /*ffw_dim=*/64,
      /*weight_bits=*/2, /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 6;
  constexpr int32_t kRows = 24;  // 4 * K >= 3 * K: re-targets every slot 4x.
  constexpr int32_t kWatchdogMs = 2000;
  constexpr uint64_t kSeed = 0x91a7ULL;

  MoeStreamSessionConfig cfg;
  cfg.host_ring_only = false;
  cfg.enable_calibration = true;
  cfg.watchdog_timeout_ms = kWatchdogMs;
  cfg.io_threads = 4;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  ASSERT_TRUE(fix.handle.has_device_ring());
  ASSERT_NE(fix.handle.device_ring(), nullptr);

  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  // Do not wait for device-ring promotion or calibration before launching:
  // Invariant I10 guarantees reads never wait for pending promotions.
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/false));

  const auto shape = MakeShape(layout, kRows, kWindow, /*combine=*/0,
                               /*logits_type=*/0, /*activation_type=*/0,
                               init_ids);
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  // Force every row r to pick a brand-new expert (kWindow + r), so every slot
  // is re-targeted 4 times inside a single launch while earlier promotions may
  // still be in flight on the transfer stream.
  SyntheticRandom rng(kSeed + 77);
  std::vector<float> logits(kRows * layout.num_experts);
  std::vector<float> z_in(kRows * layout.latent_dim);
  for (float& v : logits) v = rng.NextFloat(-1.0f, 1.0f);
  for (float& v : z_in) v = rng.NextFloat(-1.0f, 1.0f);
  for (int32_t r = 0; r < kRows; ++r) {
    logits[static_cast<size_t>(r) * layout.num_experts + (kWindow + r)] = 10.0f;
  }

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(logits.size());
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kRows * (kWindow + 1));
  DeviceBuffer<float> d_weights(kRows * kWindow);
  DeviceBuffer<float> d_z_in(z_in.size());
  DeviceBuffer<float> d_z_out(z_in.size());
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> zero_state(kWindow + 1, 0);
  d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
  d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
  d_state.CopyFromHost(zero_state.data(), zero_state.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);

  std::vector<int32_t> state_gpu(kWindow + 1);
  std::vector<int32_t> trace_gpu(kRows * (kWindow + 1));
  std::vector<float> z_out_gpu(z_in.size());
  d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
  d_trace.CopyToHost(trace_gpu.data(), trace_gpu.size(), stream.stream);
  d_z_out.CopyToHost(z_out_gpu.data(), z_out_gpu.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - t0)
          .count();

  EXPECT_LT(elapsed_ms, kWatchdogMs);
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = kRows;
  rparams.initial_window_ids = init_ids;
  std::vector<int32_t> state_ref(kWindow + 1, 0);
  std::vector<int32_t> trace_ref(kRows * (kWindow + 1));
  std::vector<float> weights_ref(kRows * kWindow);
  WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                       state_ref.data(), state_ref.data(), trace_ref.data(),
                       weights_ref.data());
  EXPECT_EQ(state_gpu, state_ref);
  EXPECT_EQ(trace_gpu, trace_ref);

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = kRows;
  std::vector<float> z_out_ref(z_in.size());
  std::vector<uint8_t> rec_scratch;
  WindowedMoeReference(
      mparams,
      [&](uint32_t expert) -> const uint8_t* {
        rec_scratch = fix.raw_source->ExpectedRecord(expert);
        return rec_scratch.data();
      },
      z_in.data(), trace_ref.data(), weights_ref.data(), z_out_ref.data());
  ExpectWithinTolerance(z_out_gpu, z_out_ref, 1e-3f);

  fix.session->Stop();
}

// ---------------------------------------------------------------------------
// Payload-only host-to-device copies (MoeStreamDebugOptions)
// ---------------------------------------------------------------------------

// A layout with the fields out of the canonical order and gaps between them:
// the scales first, then the down codes, then the gate codes.
ExpertRecordLayout ReorderedLayout(uint32_t weight_bits, float zp,
                                   uint32_t record_alignment = 4096) {
  ExpertRecordLayout layout;
  layout.num_experts = 24;
  layout.latent_dim = 64;
  layout.ffw_dim = 96;
  layout.weight_bits = weight_bits;
  layout.weight_zero_point_offset = zp;
  layout.record_alignment = record_alignment;
  const uint32_t packed = layout.ffw_dim * layout.latent_dim * weight_bits / 8u;
  const uint32_t g_scale = layout.ffw_dim * 2u;
  const uint32_t d_scale = layout.latent_dim * 2u;
  layout.down_scale_offset = 64;
  layout.gate_scale_offset = layout.down_scale_offset + d_scale + 32;
  layout.down_packed_offset =
      ((layout.gate_scale_offset + g_scale + 63) / 64) * 64;
  layout.gate_packed_offset =
      ((layout.down_packed_offset + packed + 63) / 64) * 64;
  layout.record_stride = ((layout.gate_packed_offset + packed +
                           record_alignment - 1) /
                          record_alignment) *
                         record_alignment;
  return layout;
}

// What a run of single-row steps over a streamed bank gave.
struct StreamedRun {
  std::vector<std::vector<float>> z_out;    // of each step
  std::vector<std::vector<int32_t>> state;  // after each step
  bool h2d_payload_only = false;            // as the session has it
  uint32_t h2d_bytes_per_copy = 0;
  uint32_t read_bytes_per_record = 0;
  MoeStreamMetricsSnapshot totals;
};

constexpr int32_t kStreamedRunWindow = 8;
constexpr int kStreamedRunSteps = 16;

// Runs kStreamedRunSteps router and MoE steps (FP32, one row) on a session
// with `h2d_payload_only`. Every step brings an expert that was never in the
// window, and the run waits after each step until the device ring holds the
// window: the steps that follow read records that were copied to the device.
// Each step is compared with the reference. The inputs depend on nothing but
// the layout, so two runs of one layout get the same.
void RunStreamedSteps(const ExpertRecordLayout& layout, bool h2d_payload_only,
                      StreamedRun* run) {
  constexpr int32_t kWindow = kStreamedRunWindow;
  constexpr uint64_t kSeed = 0x7a11ad0ULL;
  ASSERT_EQ(::weight_loader::streaming::ValidateExpertRecordLayout(
                layout, layout.bank_bytes(), nullptr),
            kLiteRtStatusOk);
  ASSERT_GE(layout.num_experts,
            static_cast<uint32_t>(kWindow + kStreamedRunSteps));

  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 4;
  cfg.debug.h2d_payload_only = h2d_payload_only;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  ASSERT_TRUE(fix.handle.has_device_ring());
  run->h2d_payload_only = fix.session->debug_options().h2d_payload_only;
  run->h2d_bytes_per_copy = fix.handle.h2d_bytes_per_copy();
  run->read_bytes_per_record = fix.handle.read_bytes_per_record();
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));

  const auto shape =
      MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                /*logits_type=*/0, /*activation_type=*/0, init_ids);
  ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.combine = WindowedRouterParams::kSqrtSoftmax;
  rparams.initial_window_ids = init_ids;

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;
  mparams.activation_quant = WindowedMoeParams::kNone;

  SyntheticRandom rng(kSeed ^ 0x5151ULL);
  std::vector<float> logits(layout.num_experts);
  std::vector<float> z_in(layout.latent_dim);
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<float> z_out_got(layout.latent_dim);
  std::vector<int32_t> state_got(kWindow + 1);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  std::vector<uint8_t> rec_scratch(layout.record_stride);
  auto record_fn = [&](uint32_t expert) -> const uint8_t* {
    rec_scratch = fix.raw_source->ExpectedRecord(expert);
    return rec_scratch.data();
  };

  for (int step = 0; step < kStreamedRunSteps; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in) v = rng.NextFloat(-1.5f, 1.5f);
    // The best candidate is an expert that the window never held.
    logits[kWindow + step] = 10.0f;

    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    ASSERT_EQ(
        LiteRtNvidiaLaunchWindowedRouterSelect(
            &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
            d_trace.data(), d_weights.data(), stream.stream),
        cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape, &group, d_z_in.data(), d_trace.data(),
                  d_weights.data(), d_ws.data(), d_z_out.data(), stream.stream),
              cudaSuccess);
    d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
    d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    WindowedMoeReference(mparams, record_fn, z_in.data(), trace_ref.data(),
                         weights_ref.data(), z_out_ref.data());
    ASSERT_EQ(state_got, state_ref);
    ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
    run->z_out.push_back(z_out_got);
    run->state.push_back(state_got);

    // The new expert reaches the device ring before the next step.
    const std::vector<int32_t> window_ids(state_ref.begin(),
                                          state_ref.begin() + kWindow);
    ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, window_ids,
                                            /*require_device=*/true));
  }
  // The counters of the session follow the publication of the last copy.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  for (;;) {
    run->totals = fix.session->SnapshotMetrics();
    if ((run->totals.h2d_copies >= kWindow + kStreamedRunSteps &&
         run->totals.h2d_bytes ==
             run->totals.h2d_copies * int64_t{run->h2d_bytes_per_copy}) ||
        std::chrono::steady_clock::now() >= deadline) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

// Reading and copying the aligned payload of a record instead of the record
// changes no result: the kernels read the fields of a record and nothing of
// its padding.
TEST(WindowedMoeTest, PayloadOnlyH2dMatchesReference) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  struct Case {
    const char* name;
    ExpertRecordLayout layout;
    // Whether the aligned payload is less than the record: there is padding
    // not to read and not to copy.
    bool trims;
  };
  const Case cases[] = {
      // Records of one block: the aligned payload is the record.
      {"canonical, 2 bits",
       ExpertRecordLayout::Canonical(/*num_experts=*/24, /*ffw_dim=*/96,
                                     /*latent_dim=*/64, /*weight_bits=*/2,
                                     /*zero_point_offset=*/1.5f),
       false},
      {"reordered, 2 bits", ReorderedLayout(/*weight_bits=*/2, /*zp=*/1.5f),
       false},
      // Records of 16 KiB: one block of payload with 2 bits, two with 4.
      {"canonical, 2 bits, 16 KiB",
       ExpertRecordLayout::Canonical(/*num_experts=*/24, /*ffw_dim=*/96,
                                     /*latent_dim=*/64, /*weight_bits=*/2,
                                     /*zero_point_offset=*/1.5f,
                                     /*record_alignment=*/16384),
       true},
      {"canonical, 4 bits, 16 KiB",
       ExpertRecordLayout::Canonical(/*num_experts=*/24, /*ffw_dim=*/96,
                                     /*latent_dim=*/64, /*weight_bits=*/4,
                                     /*zero_point_offset=*/8.0f,
                                     /*record_alignment=*/16384),
       true},
      {"reordered, 2 bits, 16 KiB",
       ReorderedLayout(/*weight_bits=*/2, /*zp=*/1.5f,
                       /*record_alignment=*/16384),
       true},
  };
  // What the environment says of the switch decides for both runs.
  const int env = MoeStreamEnvTristate(kMoeStreamEnvH2dPayloadOnly);
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const ExpertRecordLayout& layout = c.layout;
    const uint32_t aligned = layout.aligned_payload_bytes();
    ASSERT_EQ(aligned < layout.record_stride, c.trims);
    ASSERT_EQ(aligned % 4096, 0);

    StreamedRun whole;
    StreamedRun payload;
    ASSERT_NO_FATAL_FAILURE(
        RunStreamedSteps(layout, /*h2d_payload_only=*/false, &whole));
    ASSERT_NO_FATAL_FAILURE(
        RunStreamedSteps(layout, /*h2d_payload_only=*/true, &payload));

    EXPECT_EQ(whole.h2d_payload_only, env == 1);
    EXPECT_EQ(payload.h2d_payload_only, env != 0);
    for (const StreamedRun* run : {&whole, &payload}) {
      // The reads and the copies of a run are of the bytes of its mode.
      const uint32_t bytes =
          run->h2d_payload_only ? aligned : layout.record_stride;
      EXPECT_EQ(run->read_bytes_per_record, bytes);
      EXPECT_EQ(run->h2d_bytes_per_copy, bytes);
      // The initial window and the expert of every step were read and
      // copied, once each.
      EXPECT_EQ(run->totals.reads, kStreamedRunWindow + kStreamedRunSteps);
      EXPECT_EQ(run->totals.bytes_read, run->totals.reads * int64_t{bytes});
      EXPECT_EQ(run->totals.h2d_copies, kStreamedRunWindow + kStreamedRunSteps);
      EXPECT_EQ(run->totals.h2d_bytes,
                run->totals.h2d_copies * int64_t{bytes});
      EXPECT_EQ(run->totals.errors, 0);
    }

    // The two runs agree bit for bit, step by step.
    ASSERT_EQ(whole.z_out.size(), static_cast<size_t>(kStreamedRunSteps));
    ASSERT_EQ(payload.z_out.size(), whole.z_out.size());
    for (size_t step = 0; step < whole.z_out.size(); ++step) {
      ASSERT_EQ(whole.z_out[step].size(), payload.z_out[step].size());
      EXPECT_EQ(
          std::memcmp(whole.z_out[step].data(), payload.z_out[step].data(),
                      whole.z_out[step].size() * sizeof(float)),
          0)
          << "step " << step;
      EXPECT_EQ(whole.state[step], payload.state[step]) << "step " << step;
    }
  }
}

// ---------------------------------------------------------------------------
// Frozen window (LiteRtNvidiaLaunchWindowedRouterSelectEx)
// ---------------------------------------------------------------------------

// The router with the window frozen is the reference router with the window
// frozen: the ids never change, the weights are those of the experts that
// stay, the step counts. No stream group here.
TEST(WindowedMoeTest, FreezeWindowRouterMatchesFrozenReference) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  CudaStreamGuard stream;
  constexpr int32_t kE = 96;
  constexpr int32_t kK = 8;
  const std::vector<int32_t> init_ids = {7, 3, 19, 0, 55, 12, 90, 42};
  SyntheticRandom rng(4242);
  for (const int32_t rows : {1, 5}) {
    for (const int32_t combine : {0, 1, 2}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " combine=" << combine);
      LiteRtNvidiaWindowedMoeShape shape{};
      shape.rows = rows;
      shape.experts = kE;
      shape.window = kK;
      shape.combine = combine;
      shape.logits_type = 0;
      for (int32_t k = 0; k < kK; ++k) shape.initial_ids[k] = init_ids[k];
      ASSERT_TRUE(LiteRtNvidiaWindowedRouterSupports(&shape));

      WindowedRouterParams ref_params;
      ref_params.num_experts = kE;
      ref_params.window_size = kK;
      ref_params.rows = rows;
      ref_params.combine = static_cast<WindowedRouterParams::Combine>(combine);
      ref_params.initial_window_ids = init_ids;

      DeviceBuffer<float> d_logits(static_cast<size_t>(rows) * kE);
      DeviceBuffer<int32_t> d_state(kK + 1);
      DeviceBuffer<int32_t> d_trace(static_cast<size_t>(rows) * (kK + 1));
      DeviceBuffer<float> d_weights(static_cast<size_t>(rows) * kK);
      std::vector<int32_t> state_ref(kK + 1, 0);
      std::vector<int32_t> state_gpu(kK + 1, 0);
      std::vector<int32_t> trace_ref(static_cast<size_t>(rows) * (kK + 1));
      std::vector<int32_t> trace_gpu(trace_ref.size());
      std::vector<float> weights_ref(static_cast<size_t>(rows) * kK);
      std::vector<float> weights_gpu(weights_ref.size());
      std::vector<float> logits(static_cast<size_t>(rows) * kE);
      d_state.CopyFromHost(state_gpu.data(), state_gpu.size(), stream.stream);

      for (int step = 0; step < 32; ++step) {
        for (float& v : logits) v = rng.NextFloat(-4.0f, 4.0f);
        // In every row the best candidate is an expert outside the window.
        for (int32_t r = 0; r < rows; ++r) {
          int32_t outside = (step * 5 + r * 11 + 1) % kE;
          while (std::find(init_ids.begin(), init_ids.end(), outside) !=
                 init_ids.end()) {
            outside = (outside + 1) % kE;
          }
          logits[static_cast<size_t>(r) * kE + outside] = 9.0f;
        }
        d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
        // In place, as a state tensor is bound.
        ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelectEx(
                      &shape, /*group=*/nullptr, /*freeze_window=*/1,
                      d_logits.data(), d_state.data(), d_state.data(),
                      d_trace.data(), d_weights.data(), stream.stream),
                  cudaSuccess);
        d_state.CopyToHost(state_gpu.data(), state_gpu.size(), stream.stream);
        d_trace.CopyToHost(trace_gpu.data(), trace_gpu.size(), stream.stream);
        d_weights.CopyToHost(weights_gpu.data(), weights_gpu.size(),
                             stream.stream);
        ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

        WindowedRouterSelect(ref_params, logits.data(), kE, state_ref.data(),
                             state_ref.data(), trace_ref.data(),
                             weights_ref.data(), /*freeze_window=*/true);
        ASSERT_EQ(state_gpu, state_ref) << "step " << step;
        ASSERT_EQ(trace_gpu, trace_ref) << "step " << step;
        for (size_t i = 0; i < weights_ref.size(); ++i) {
          ASSERT_NEAR(weights_gpu[i], weights_ref[i], 1e-5f) << i;
        }
        // The window is the initial one, and the step counted every row.
        for (int32_t k = 0; k < kK; ++k) {
          ASSERT_EQ(state_gpu[k], init_ids[k]) << k;
        }
        ASSERT_EQ(state_gpu[kK], (step + 1) * rows);
      }
    }
  }

  // freeze_window == 0 is the router as it is: the entry point without the
  // argument forwards it.
  LiteRtNvidiaWindowedMoeShape shape{};
  shape.rows = 1;
  shape.experts = kE;
  shape.window = kK;
  for (int32_t k = 0; k < kK; ++k) shape.initial_ids[k] = init_ids[k];
  std::vector<float> logits(kE);
  for (float& v : logits) v = rng.NextFloat(-4.0f, 4.0f);
  logits[77] = 9.0f;
  const std::vector<int32_t> zero_state(kK + 1, 0);
  DeviceBuffer<float> d_logits(kE);
  DeviceBuffer<int32_t> d_state_in(kK + 1);
  DeviceBuffer<int32_t> d_state_plain(kK + 1);
  DeviceBuffer<int32_t> d_state_ex(kK + 1);
  DeviceBuffer<int32_t> d_trace(kK + 1);
  DeviceBuffer<float> d_weights(kK);
  d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
  d_state_in.CopyFromHost(zero_state.data(), zero_state.size(), stream.stream);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, /*group=*/nullptr, d_logits.data(), d_state_in.data(),
                d_state_plain.data(), d_trace.data(), d_weights.data(),
                stream.stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelectEx(
                &shape, /*group=*/nullptr, /*freeze_window=*/0, d_logits.data(),
                d_state_in.data(), d_state_ex.data(), d_trace.data(),
                d_weights.data(), stream.stream),
            cudaSuccess);
  std::vector<int32_t> state_plain(kK + 1);
  std::vector<int32_t> state_ex(kK + 1);
  d_state_plain.CopyToHost(state_plain.data(), state_plain.size(),
                           stream.stream);
  d_state_ex.CopyToHost(state_ex.data(), state_ex.size(), stream.stream);
  ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  EXPECT_EQ(state_plain, state_ex);
  // The window moved: expert 77 is in slot 0.
  EXPECT_EQ(state_ex[0], 77);
}

// The frozen window with a streamed bank: the outputs are those of the
// reference with the same window, and the session has nothing to do after the
// initial window.
TEST(WindowedMoeTest, FreezeWindowMatchesFrozenReferenceWithoutStreaming) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/48, /*ffw_dim=*/96, /*latent_dim=*/64, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);
  constexpr int32_t kWindow = 8;
  constexpr int kSteps = 24;
  constexpr int32_t kRows = 6;
  constexpr uint64_t kSeed = 0xf0e17ULL;
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 4;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  const bool device_ring = fix.handle.has_device_ring();
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/device_ring));
  // The counters of the initial window settle before the measurement.
  const int64_t initial_copies = device_ring ? kWindow : 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  MoeStreamMetricsSnapshot before = fix.session->SnapshotMetrics();
  while ((before.reads < kWindow || before.h2d_copies < initial_copies) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    before = fix.session->SnapshotMetrics();
  }
  ASSERT_EQ(before.reads, kWindow);
  ASSERT_EQ(before.h2d_copies, initial_copies);
  const LiteRtNvidiaMoeStreamMailbox* mb = fix.handle.host_mailbox();
  const uint32_t request_seq_before = MoeStreamLoadAcquireU32(&mb->request_seq);

  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);
  CudaStreamGuard stream;
  SyntheticRandom rng(kSeed ^ 0x77ULL);
  std::vector<uint8_t> rec_scratch(layout.record_stride);
  auto record_fn = [&](uint32_t expert) -> const uint8_t* {
    rec_scratch = fix.raw_source->ExpectedRecord(expert);
    return rec_scratch.data();
  };
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  std::vector<int32_t> state_ref(kWindow + 1, 0);
  std::vector<int32_t> state_got(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  // One row at a time: the router posts the window, which never changes.
  {
    const auto shape =
        MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                  /*logits_type=*/0, /*activation_type=*/0, init_ids);
    ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
    WindowedRouterParams rparams;
    rparams.num_experts = static_cast<int32_t>(layout.num_experts);
    rparams.window_size = kWindow;
    rparams.rows = 1;
    rparams.combine = WindowedRouterParams::kSqrtSoftmax;
    rparams.initial_window_ids = init_ids;
    WindowedMoeParams mparams;
    mparams.layout = layout;
    mparams.window_size = kWindow;
    mparams.rows = 1;
    mparams.activation_quant = WindowedMoeParams::kNone;

    DeviceBuffer<float> d_logits(layout.num_experts);
    DeviceBuffer<int32_t> d_trace(kWindow + 1);
    DeviceBuffer<float> d_weights(kWindow);
    DeviceBuffer<float> d_z_in(layout.latent_dim);
    DeviceBuffer<float> d_z_out(layout.latent_dim);
    DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));
    std::vector<float> logits(layout.num_experts);
    std::vector<float> z_in(layout.latent_dim);
    std::vector<float> z_out_got(layout.latent_dim);
    std::vector<float> z_out_ref(layout.latent_dim);
    std::vector<int32_t> trace_ref(kWindow + 1);
    std::vector<int32_t> trace_got(kWindow + 1);
    std::vector<float> weights_ref(kWindow);
    std::vector<float> weights_got(kWindow);
    for (int step = 0; step < kSteps; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
      for (float& v : z_in) v = rng.NextFloat(-1.5f, 1.5f);
      // A router that is not frozen would bring this expert.
      logits[kWindow + step] = 10.0f;
      d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
      d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
      ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelectEx(
                    &shape, &group, /*freeze_window=*/1, d_logits.data(),
                    d_state.data(), d_state.data(), d_trace.data(),
                    d_weights.data(), stream.stream),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(&shape, &group, d_z_in.data(),
                                              d_trace.data(), d_weights.data(),
                                              d_ws.data(), d_z_out.data(),
                                              stream.stream),
                cudaSuccess);
      d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
      d_trace.CopyToHost(trace_got.data(), trace_got.size(), stream.stream);
      d_weights.CopyToHost(weights_got.data(), weights_got.size(),
                           stream.stream);
      d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

      WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                           state_ref.data(), state_ref.data(), trace_ref.data(),
                           weights_ref.data(),
                           /*freeze_window=*/true);
      WindowedMoeReference(mparams, record_fn, z_in.data(), trace_ref.data(),
                           weights_ref.data(), z_out_ref.data());
      ASSERT_EQ(state_got, state_ref);
      ASSERT_EQ(trace_got, trace_ref);
      for (int32_t k = 0; k < kWindow; ++k) {
        ASSERT_EQ(state_got[k], init_ids[k]) << k;
        ASSERT_NEAR(weights_got[k], weights_ref[k], 1e-5f) << k;
      }
      ASSERT_EQ(state_got[kWindow], step + 1);
      ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
    }
  }

  // Several rows in one launch: the gate of the MoE posts the window of each
  // row, the same every time.
  {
    const auto shape =
        MakeShape(layout, kRows, kWindow, /*combine=*/0,
                  /*logits_type=*/0, /*activation_type=*/0, init_ids);
    ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
    WindowedRouterParams rparams;
    rparams.num_experts = static_cast<int32_t>(layout.num_experts);
    rparams.window_size = kWindow;
    rparams.rows = kRows;
    rparams.combine = WindowedRouterParams::kSqrtSoftmax;
    rparams.initial_window_ids = init_ids;
    WindowedMoeParams mparams;
    mparams.layout = layout;
    mparams.window_size = kWindow;
    mparams.rows = kRows;
    mparams.activation_quant = WindowedMoeParams::kNone;

    std::vector<float> logits(static_cast<size_t>(kRows) * layout.num_experts);
    std::vector<float> z_in(static_cast<size_t>(kRows) * layout.latent_dim);
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in) v = rng.NextFloat(-1.5f, 1.5f);
    for (int32_t r = 0; r < kRows; ++r) {
      logits[static_cast<size_t>(r) * layout.num_experts + kWindow + kSteps +
             r] = 10.0f;
    }
    DeviceBuffer<float> d_logits(logits.size());
    DeviceBuffer<int32_t> d_trace(static_cast<size_t>(kRows) * (kWindow + 1));
    DeviceBuffer<float> d_weights(static_cast<size_t>(kRows) * kWindow);
    DeviceBuffer<float> d_z_in(z_in.size());
    DeviceBuffer<float> d_z_out(z_in.size());
    DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedRouterSelectEx(
                  &shape, &group, /*freeze_window=*/1, d_logits.data(),
                  d_state.data(), d_state.data(), d_trace.data(),
                  d_weights.data(), stream.stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape, &group, d_z_in.data(), d_trace.data(),
                  d_weights.data(), d_ws.data(), d_z_out.data(), stream.stream),
              cudaSuccess);
    std::vector<int32_t> trace_got(static_cast<size_t>(kRows) * (kWindow + 1));
    std::vector<float> z_out_got(z_in.size());
    d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
    d_trace.CopyToHost(trace_got.data(), trace_got.size(), stream.stream);
    d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    std::vector<int32_t> trace_ref(trace_got.size());
    std::vector<float> weights_ref(static_cast<size_t>(kRows) * kWindow);
    std::vector<float> z_out_ref(z_in.size());
    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data(), /*freeze_window=*/true);
    WindowedMoeReference(mparams, record_fn, z_in.data(), trace_ref.data(),
                         weights_ref.data(), z_out_ref.data());
    EXPECT_EQ(state_got, state_ref);
    EXPECT_EQ(trace_got, trace_ref);
    EXPECT_EQ(state_got[kWindow], kSteps + kRows);
    for (int32_t k = 0; k < kWindow; ++k) {
      EXPECT_EQ(state_got[k], init_ids[k]) << k;
    }
    ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
  }

  // Nothing was asked of the host and nothing was streamed: every step and
  // every row was a bypass.
  const MoeStreamMetricsSnapshot after = fix.session->SnapshotMetrics();
  EXPECT_EQ(after.reads - before.reads, 0);
  EXPECT_EQ(after.h2d_copies - before.h2d_copies, 0);
  EXPECT_EQ(after.doorbells - before.doorbells, 0);
  EXPECT_EQ(after.prefetches - before.prefetches, 0);
  EXPECT_EQ(after.cache_misses - before.cache_misses, 0);
  EXPECT_EQ(after.bypassed_doorbells - before.bypassed_doorbells,
            kSteps + kRows);
  EXPECT_EQ(after.errors, 0);
  EXPECT_EQ(MoeStreamLoadAcquireU32(&mb->request_seq), request_seq_before);
  for (int32_t k = 0; k < kWindow; ++k) {
    EXPECT_EQ(MoeStreamLoadAcquireI32(&mb->host_id[k]), init_ids[k]) << k;
  }
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

// ---------------------------------------------------------------------------
// Device ready table
// ---------------------------------------------------------------------------

// What a run of steps over a window that is on the device ring gave.
struct ReadyTableRun {
  bool has_table = false;
  std::vector<std::vector<float>> z_out;  // of each step
  uint32_t host_reads = 0;                // of the steps that kept the window
  uint32_t stalls = 0;
  uint32_t doorbells = 0;
};

constexpr int32_t kReadyTableWindow = 8;
constexpr int kReadyTableSteps = 2 * kReadyTableWindow;

// Runs kReadyTableSteps router and MoE steps (FP32, one row) that keep the
// window that the group is attached with, then one that brings an expert, on
// a session with `vram_ready_table`. Before the first step the records are
// on the device ring. If the group has a ready table, the mailbox is then
// made to say of no slot where its record is: a kernel that learned it from
// the mailbox would wait until the watchdog ends the wait.
void RunReadyTableSteps(const ExpertRecordLayout& layout,
                        bool vram_ready_table, ReadyTableRun* run) {
  constexpr int32_t kWindow = kReadyTableWindow;
  constexpr uint64_t kSeed = 0x7ab1e5ULL;
  MoeStreamSessionConfig cfg;
  cfg.enable_calibration = false;
  cfg.io_threads = 4;
  cfg.debug.vram_ready_table = vram_ready_table;
  auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
  ASSERT_TRUE(fix.handle.has_device_ring());
  run->has_table = fix.handle.device_ready() != nullptr;
  EXPECT_EQ(run->has_table,
            fix.session->debug_options().vram_ready_table);
  std::vector<int32_t> init_ids(kWindow);
  std::iota(init_ids.begin(), init_ids.end(), 0);
  // The mailbox is told that a record is on the device ring after its
  // publication in the table ran.
  ASSERT_TRUE(WaitUntilHostAndDeviceReady(fix.handle, init_ids,
                                          /*require_device=*/true));
  LiteRtNvidiaMoeStreamMailbox* mb = fix.handle.host_mailbox();
  if (run->has_table) {
    for (uint32_t k = 0; k < kWindow; ++k) {
      MoeStreamHostInvalidateSlot(mb, k);
    }
  }

  const auto shape =
      MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                /*logits_type=*/0, /*activation_type=*/0, init_ids);
  ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
  const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);
  ASSERT_EQ(group.device_ready, fix.handle.device_ready());

  CudaStreamGuard stream;
  DeviceBuffer<float> d_logits(layout.num_experts);
  DeviceBuffer<int32_t> d_state(kWindow + 1);
  DeviceBuffer<int32_t> d_trace(kWindow + 1);
  DeviceBuffer<float> d_weights(kWindow);
  DeviceBuffer<float> d_z_in(layout.latent_dim);
  DeviceBuffer<float> d_z_out(layout.latent_dim);
  DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

  std::vector<int32_t> state_ref(kWindow + 1, 0);
  d_state.CopyFromHost(state_ref.data(), state_ref.size(), stream.stream);

  WindowedRouterParams rparams;
  rparams.num_experts = static_cast<int32_t>(layout.num_experts);
  rparams.window_size = kWindow;
  rparams.rows = 1;
  rparams.combine = WindowedRouterParams::kSqrtSoftmax;
  rparams.initial_window_ids = init_ids;

  WindowedMoeParams mparams;
  mparams.layout = layout;
  mparams.window_size = kWindow;
  mparams.rows = 1;
  mparams.activation_quant = WindowedMoeParams::kNone;

  SyntheticRandom rng(kSeed ^ 0x5151ULL);
  std::vector<float> logits(layout.num_experts);
  std::vector<float> z_in(layout.latent_dim);
  std::vector<float> z_out_ref(layout.latent_dim);
  std::vector<float> z_out_got(layout.latent_dim);
  std::vector<int32_t> state_got(kWindow + 1);
  std::vector<int32_t> trace_ref(kWindow + 1);
  std::vector<float> weights_ref(kWindow);
  std::vector<uint8_t> rec_scratch(layout.record_stride);
  auto record_fn = [&](uint32_t expert) -> const uint8_t* {
    rec_scratch = fix.raw_source->ExpectedRecord(expert);
    return rec_scratch.data();
  };

  for (int step = 0; step <= kReadyTableSteps; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    const bool keeps_window = step < kReadyTableSteps;
    for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
    for (float& v : z_in) v = rng.NextFloat(-1.5f, 1.5f);
    if (keeps_window) {
      // The best candidate is the expert that the slot of this step holds:
      // the window stays (the ids are those of the start, each in the slot
      // of its index).
      logits[step % kWindow] = 10.0f;
    } else {
      // The last step brings an expert that the window never held.
      logits[kWindow] = 10.0f;
    }

    d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
    d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
    ASSERT_EQ(
        LiteRtNvidiaLaunchWindowedRouterSelect(
            &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
            d_trace.data(), d_weights.data(), stream.stream),
        cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                  &shape, &group, d_z_in.data(), d_trace.data(),
                  d_weights.data(), d_ws.data(), d_z_out.data(), stream.stream),
              cudaSuccess);
    d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
    d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);

    WindowedRouterSelect(rparams, logits.data(), layout.num_experts,
                         state_ref.data(), state_ref.data(), trace_ref.data(),
                         weights_ref.data());
    WindowedMoeReference(mparams, record_fn, z_in.data(), trace_ref.data(),
                         weights_ref.data(), z_out_ref.data());
    ASSERT_EQ(state_got, state_ref);
    ExpectWithinTolerance(z_out_got, z_out_ref, 1e-3f);
    run->z_out.push_back(z_out_got);
    ASSERT_EQ(MoeStreamLoadRelaxedU32(&mb->device_status), 0u);

    if (keeps_window) {
      for (int k = 0; k < kWindow; ++k) {
        ASSERT_EQ(state_ref[k], init_ids[k]);
      }
    }
    if (step == kReadyTableSteps - 1) {
      // What the steps that kept the window cost.
      run->host_reads = MoeStreamLoadRelaxedU32(&mb->stat_host_reads);
      run->stalls = MoeStreamLoadRelaxedU32(&mb->stat_stalls);
      run->doorbells = MoeStreamLoadRelaxedU32(&mb->stat_doorbells);
    }
  }
  // The record that the last step asked for was served as ever.
  EXPECT_EQ(state_ref[kReadyTableSteps % kWindow], kWindow);
  EXPECT_EQ(MoeStreamLoadRelaxedU32(&mb->stat_doorbells), 1u);
  EXPECT_TRUE(fix.session->CheckStatus().HasValue());
  fix.session->Stop();
}

// A kernel learns from the device ready table that a record is on the device
// ring: without a look at the mailbox, which here says nothing of the kind,
// without a stall and without reading the host ring. The outputs are those
// of a run without the table, bit for bit.
TEST(WindowedMoeTest, ReadyTableAvoidsHostReads) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";
  const ExpertRecordLayout layout = ExpertRecordLayout::Canonical(
      /*num_experts=*/24, /*ffw_dim=*/96, /*latent_dim=*/64, /*weight_bits=*/2,
      /*zero_point_offset=*/1.5f);
  // What the environment says of the switch decides for both runs.
  const int env = MoeStreamEnvTristate(kMoeStreamEnvVramReadyTable);

  ReadyTableRun with_table;
  ReadyTableRun without_table;
  ASSERT_NO_FATAL_FAILURE(
      RunReadyTableSteps(layout, /*vram_ready_table=*/true, &with_table));
  ASSERT_NO_FATAL_FAILURE(
      RunReadyTableSteps(layout, /*vram_ready_table=*/false, &without_table));
  EXPECT_EQ(with_table.has_table, env != 0);
  EXPECT_EQ(without_table.has_table, env == 1);

  for (const ReadyTableRun* run : {&with_table, &without_table}) {
    SCOPED_TRACE(run->has_table ? "with the table" : "without the table");
    // The window was on the device ring: nothing was read from the host
    // ring, nothing was waited for, no doorbell was rung.
    EXPECT_EQ(run->host_reads, 0u);
    EXPECT_EQ(run->stalls, 0u);
    EXPECT_EQ(run->doorbells, 0u);
  }
  ASSERT_EQ(with_table.z_out.size(),
            static_cast<size_t>(kReadyTableSteps + 1));
  ASSERT_EQ(without_table.z_out.size(), with_table.z_out.size());
  for (size_t step = 0; step < with_table.z_out.size(); ++step) {
    ASSERT_EQ(with_table.z_out[step].size(), without_table.z_out[step].size());
    EXPECT_EQ(std::memcmp(with_table.z_out[step].data(),
                          without_table.z_out[step].data(),
                          with_table.z_out[step].size() * sizeof(float)),
              0)
        << "step " << step;
  }
}

// ---------------------------------------------------------------------------
// Resident scale table ("odml.expert_records.v2")
// ---------------------------------------------------------------------------

// Running a format-2 bank produces outputs bit-identical to the format-1 bank
// of the exact same experts, in both device-ring and host-ring-only modes.
// Launching a format-2 shape with a legacy group (resident_scales == nullptr)
// returns cudaErrorInvalidValue before launching any kernel.
TEST(WindowedMoeTest, ResidentScalesV2IsBitIdenticalToV1) {
  if (!HasCudaDevice()) GTEST_SKIP() << "No CUDA device available";

  constexpr int32_t kWindow = 8;
  constexpr int kSteps = 12;
  constexpr uint64_t kSeed = 0x5ca1e52ULL;

  struct Case {
    const char* name;
    uint32_t weight_bits;
    float zp;
    bool host_ring_only;
  };
  const Case cases[] = {
      {"2-bit device ring", 2, 1.5f, false},
      {"2-bit host ring only", 2, 1.5f, true},
      {"4-bit device ring", 4, 8.0f, false},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const ExpertRecordLayout v1 = ExpertRecordLayout::Canonical(
        /*num_experts=*/24, /*ffw_dim=*/96, /*latent_dim=*/64, c.weight_bits,
        c.zp);
    const ExpertRecordLayout v2 = ExpertRecordLayout::CanonicalV2(
        /*num_experts=*/24, /*ffw_dim=*/96, /*latent_dim=*/64, c.weight_bits,
        c.zp);

    auto run_format = [&](const ExpertRecordLayout& layout,
                          std::vector<std::vector<float>>* z_outs,
                          std::vector<std::vector<int32_t>>* states) {
      MoeStreamSessionConfig cfg;
      cfg.enable_calibration = false;
      cfg.io_threads = 4;
      cfg.host_ring_only = c.host_ring_only;
      auto fix = CreateSessionWithBank(layout, kWindow, kSeed, cfg);
      EXPECT_EQ(fix.handle.has_device_ring(), !c.host_ring_only);
      if (layout.resident_scales()) {
        ASSERT_NE(fix.handle.resident_scales(), nullptr);
        EXPECT_EQ(fix.handle.scale_entry_bytes(), layout.scale_entry_bytes());
      } else {
        EXPECT_EQ(fix.handle.resident_scales(), nullptr);
      }
      std::vector<int32_t> init_ids(kWindow);
      std::iota(init_ids.begin(), init_ids.end(), 0);
      ASSERT_TRUE(WaitUntilHostAndDeviceReady(
          fix.handle, init_ids, /*require_device=*/!c.host_ring_only));

      const auto shape = MakeShape(layout, /*rows=*/1, kWindow, /*combine=*/0,
                                   /*logits_type=*/0, /*activation_type=*/0,
                                   init_ids);
      ASSERT_TRUE(LiteRtNvidiaWindowedMoeSupports(&shape));
      const LiteRtNvidiaMoeStreamGroup group = MakeGroupStruct(fix.handle);

      CudaStreamGuard stream;
      DeviceBuffer<float> d_logits(layout.num_experts);
      DeviceBuffer<int32_t> d_state(kWindow + 1);
      DeviceBuffer<int32_t> d_trace(kWindow + 1);
      DeviceBuffer<float> d_weights(kWindow);
      DeviceBuffer<float> d_z_in(layout.latent_dim);
      DeviceBuffer<float> d_z_out(layout.latent_dim);
      DeviceBuffer<uint8_t> d_ws(LiteRtNvidiaWindowedMoeWorkspaceBytes(&shape));

      // Verify legacy binder guard on v2 shape.
      if (layout.resident_scales()) {
        LiteRtNvidiaMoeStreamGroup legacy = group;
        legacy.resident_scales = nullptr;
        legacy.scale_entry_bytes = 0;
        EXPECT_EQ(LiteRtNvidiaLaunchWindowedMoe(
                      &shape, &legacy, d_z_in.data(), d_trace.data(),
                      d_weights.data(), d_ws.data(), d_z_out.data(),
                      stream.stream),
                  cudaErrorInvalidValue);
      }

      std::vector<int32_t> state_init(kWindow + 1, 0);
      d_state.CopyFromHost(state_init.data(), state_init.size(), stream.stream);

      SyntheticRandom rng(kSeed ^ 0x12345ULL);
      std::vector<float> logits(layout.num_experts);
      std::vector<float> z_in(layout.latent_dim);
      std::vector<float> z_out_got(layout.latent_dim);
      std::vector<int32_t> state_got(kWindow + 1);

      for (int step = 0; step < kSteps; ++step) {
        for (float& v : logits) v = rng.NextFloat(-2.0f, 2.0f);
        for (float& v : z_in) v = rng.NextFloat(-1.5f, 1.5f);
        logits[kWindow + step] = 10.0f;
        d_z_in.CopyFromHost(z_in.data(), z_in.size(), stream.stream);
        d_logits.CopyFromHost(logits.data(), logits.size(), stream.stream);
        ASSERT_EQ(
            LiteRtNvidiaLaunchWindowedRouterSelect(
                &shape, &group, d_logits.data(), d_state.data(), d_state.data(),
                d_trace.data(), d_weights.data(), stream.stream),
            cudaSuccess);
        ASSERT_EQ(
            LiteRtNvidiaLaunchWindowedMoe(
                &shape, &group, d_z_in.data(), d_trace.data(), d_weights.data(),
                d_ws.data(), d_z_out.data(), stream.stream),
            cudaSuccess);
        d_z_out.CopyToHost(z_out_got.data(), z_out_got.size(), stream.stream);
        d_state.CopyToHost(state_got.data(), state_got.size(), stream.stream);
        ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
        z_outs->push_back(z_out_got);
        states->push_back(state_got);
        const std::vector<int32_t> cur_window(state_got.begin(),
                                              state_got.begin() + kWindow);
        ASSERT_TRUE(WaitUntilHostAndDeviceReady(
            fix.handle, cur_window, /*require_device=*/!c.host_ring_only));
      }
      EXPECT_TRUE(fix.session->CheckStatus().HasValue());
      fix.session->Stop();
    };

    std::vector<std::vector<float>> v1_z, v2_z;
    std::vector<std::vector<int32_t>> v1_st, v2_st;
    ASSERT_NO_FATAL_FAILURE(run_format(v1, &v1_z, &v1_st));
    ASSERT_NO_FATAL_FAILURE(run_format(v2, &v2_z, &v2_st));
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
}

}  // namespace
}  // namespace litert::nvidia
