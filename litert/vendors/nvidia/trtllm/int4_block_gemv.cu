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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.cuh"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_hidden_rotation.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace litert::nvidia::int4_block {
namespace {

// One CTA computes kTileRows output channels of every activation row (and
// with a gate, the gate and the up rows of those channels).
// With `norm_scale` the product includes an RMS norm of the activation
// row: y = (x * rsqrt(mean(x^2) + norm_eps) * norm_scale * norm_multiplier)
// . w.
// TileRows output channels per CTA: eight for wide projections, fewer for
// narrow ones so that enough CTAs are in flight to cover memory latency.
// Launched, when LITERT_NVIDIA_GEMV_DEPENDENT_LAUNCH asks for it, as a
// programmatic dependent of the kernel before it (LaunchDense): a CTA lets
// the next kernel launch as soon as it has started (trigger 0) or once its
// output is written (1), so the next kernel's blocks fill the multiprocessors
// this one's last wave leaves idle, and it asks for its first weights before
// it waits for the activations. The early trigger is for a stream run
// eagerly: in a captured CUDA graph the kernel after this one starts at the
// trigger and its own wait does not hold it until this one completes (the
// RTX Spark, CUDA 13.4), so a capture gets the late one. Off by default: in
// TensorRT-RTX's captured steps the launch measured no faster with the early
// trigger and 1.5% slower with the late one (Qwen 3.5 27B, 2026-11-04).
template <int Rows, int Threads, bool kGated, int TileRows>
__global__ void __launch_bounds__(Threads)
    DenseKernel(const __nv_bfloat16* __restrict__ activation,
                const uint8_t* __restrict__ weights,
                const __half* __restrict__ scales,
                const float* __restrict__ norm_scale, float norm_eps,
                float norm_multiplier, __nv_bfloat16* __restrict__ output,
                int input_size, int output_size, int gate, int trigger) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float warp_sums[Rows * TileRows * kWarps];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (trigger == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
  const int n0 = blockIdx.x * TileRows;
  if (n0 >= output_size) {
    return;  // an exited block counts as triggered
  }
  const int blocks = input_size / kBlock;
  const size_t row_bytes = static_cast<size_t>(input_size) / 2;
  const int valid = min(TileRows, output_size - n0);
  const ActivationRows<__nv_bfloat16> act{
      activation, static_cast<size_t>(input_size), nullptr};
  float acc[Rows][TileRows] = {};
  float squares[Rows] = {};
  const WeightTile tile{weights + n0 * row_bytes, row_bytes,
                        scales + static_cast<size_t>(n0) * blocks,
                        static_cast<size_t>(blocks), valid};
  AccumulateTile<__nv_bfloat16, Rows, Threads, TileRows, /*kCompact=*/false,
                 /*kDependentLaunch=*/true>(tile, act, input_size, acc,
                                            norm_scale, squares);
  ReduceTile<Rows, Threads, TileRows>(acc, warp_sums);
  float up[Rows][TileRows] = {};
  if constexpr (kGated) {
    const size_t up_row = static_cast<size_t>(output_size) + n0;
    const WeightTile up_tile{weights + up_row * row_bytes, row_bytes,
                             scales + up_row * blocks,
                             static_cast<size_t>(blocks), valid};
    __syncthreads();  // warp_sums is reused
    // The up projection reads the same normalized activations; its sums of
    // squares are the gate's over again and are dropped.
    float up_squares[Rows] = {};
    AccumulateTile<__nv_bfloat16, Rows, Threads, TileRows>(
        up_tile, act, input_size, up, norm_scale, up_squares);
    ReduceTile<Rows, Threads, TileRows>(up, warp_sums);
  }
  float row_factor[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) row_factor[r] = 1.0f;
  if (norm_scale != nullptr) {
    if constexpr (kWarps > 1) __syncthreads();  // warp_sums is reused
    ReduceRows<Rows, Threads>(squares, warp_sums);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      row_factor[r] =
          rsqrtf(squares[r] / static_cast<float>(input_size) + norm_eps) *
          norm_multiplier;
    }
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        if (i < valid) {
          float value = acc[r][i] * row_factor[r];
          if constexpr (kGated) {
            value = Gelu(value, gate) * up[r][i] * row_factor[r];
          }
          output[static_cast<size_t>(r) * output_size + n0 + i] =
              __float2bfloat16_rn(value);
        }
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (trigger != 0) {
    // The block's output is in before the next kernel may launch.
    if (threadIdx.x == 0) __threadfence();
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
}

struct DenseNorm {
  const float* scale = nullptr;
  float eps = 0.0f;
  float multiplier = 1.0f;
};

// Enough CTAs to keep the device's memory system busy.
constexpr int kDenseMinCtas = 1024;

// LITERT_NVIDIA_GEMV_DEPENDENT_LAUNCH: unset or 0, the dense kernels are
// launched in plain stream order (the default: in TensorRT-RTX's captured
// steps the dependent launch measured no faster with the early trigger and
// 1.5% slower with the late one, Qwen 3.5 27B, 2026-11-04); 1 or `auto`,
// they are launched as programmatic dependents of the kernel before them,
// and a block lets the kernel after it launch as soon as it has started when
// the stream runs eagerly, or once its output is written when the stream is
// being captured into a CUDA graph (where the next kernel starts at the
// trigger and its wait does not hold it: Gemma 4 26B's decode went
// non-finite under TensorRT-RTX's whole-graph capture with the early
// trigger); `early` and `late` force one trigger (diagnostics).
enum class DependentLaunch { kOff, kAuto, kEarly, kLate };

DependentLaunch DependentLaunchMode() {
  static const DependentLaunch mode = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMV_DEPENDENT_LAUNCH");
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
      return DependentLaunch::kOff;
    }
    if (std::strcmp(value, "early") == 0) return DependentLaunch::kEarly;
    if (std::strcmp(value, "late") == 0) return DependentLaunch::kLate;
    return DependentLaunch::kAuto;
  }();
  return mode;
}

// Whether the stream is being captured into a CUDA graph (a stream joined to
// a capture through an event counts).
bool StreamCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
         status != cudaStreamCaptureStatusNone;
}

// The paths for Qwen 4's narrow projections (long rows into few outputs,
// short rows into many); LITERT_NVIDIA_GEMV_NARROW_PATHS=0 turns them off,
// to time them against the general ones.
bool NarrowPathsEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMV_NARROW_PATHS");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Valid-row-group gating and 64-row device-resident tiling in prefill MoE;
// LITERT_NVIDIA_MOE_PREFILL_ROW_GATING=0 disables both.
bool PrefillRowGatingEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_PREFILL_ROW_GATING");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Runtime toggle for MoE decode/verify kernel optimizations (default ON;
// LITERT_NVIDIA_MOE_DECODE_OPT=0 disables). Read once at init.
std::atomic<int32_t> g_moe_decode_opt_override{-1};

bool MoeDecodeOptEnabled() {
  const int32_t override_value =
      g_moe_decode_opt_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_DECODE_OPT");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Test-only override for the 64-thread (two-warp) decode hidden tier for
// 33..64 input blocks (default enabled; 0 forces the 96-thread tier).
std::atomic<int32_t> g_moe_two_warp_tier_override{-1};

bool MoeTwoWarpTierEnabled() {
  return g_moe_two_warp_tier_override.load(std::memory_order_relaxed) != 0;
}

// Runtime toggle for single-pass gate+up INT2 hidden kernel (default ON;
// LITERT_NVIDIA_MOE_INT2_DUAL=0 restores the two-pass kernel). Read once at
// init unless overridden for tests.
std::atomic<int32_t> g_moe_int2_dual_override{-1};

bool MoeInt2DualEnabled() {
  const int32_t override_value =
      g_moe_int2_dual_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_INT2_DUAL");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// The single-pass gate+up hidden kernel over INT4 experts, where no norm is
// fused into the projection (LITERT_NVIDIA_MOE_INT4_DUAL): 1, the default,
// the 32- and 64-thread tiers (up to 64 input blocks, a model_dim of up to
// 2048), whose wider siblings keep the two-pass kernel they were measured
// with; 2, every tier; 0, the two-pass kernel. Read once at init unless
// overridden for tests.
std::atomic<int32_t> g_moe_int4_dual_override{-1};

int32_t MoeInt4DualMode() {
  const int32_t override_value =
      g_moe_int4_dual_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return std::min<int32_t>(override_value, 2);
  static const int32_t mode = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_INT4_DUAL");
    if (value == nullptr) return 1;
    if (std::strcmp(value, "0") == 0) return 0;
    if (std::strcmp(value, "2") == 0) return 2;
    return 1;
  }();
  return mode;
}

// The tiles of four hidden channels a block of the single-pass hidden kernel
// takes one after the other (LITERT_NVIDIA_MOE_DUAL_SUB_TILES): 0, the
// default, as many as bring the grid within the blocks the device holds at
// once (DualSubTiles); 1 to kDualMaxSubTiles, that many on every device.
// Read once at init unless overridden for tests.
constexpr int32_t kDualMaxSubTiles = 4;
std::atomic<int32_t> g_moe_dual_sub_tiles_override{-1};

int32_t MoeDualSubTilesSetting() {
  const int32_t override_value =
      g_moe_dual_sub_tiles_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return std::min(override_value, kDualMaxSubTiles);
  static const int32_t setting = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_DUAL_SUB_TILES");
    if (value == nullptr || value[0] < '1' ||
        value[0] > '0' + kDualMaxSubTiles || value[1] != '\0') {
      return 0;
    }
    return value[0] - '0';
  }();
  return setting;
}

// Bumped by LiteRtNvidiaResetMoeDualOccupancyForTest: what
// DualBlocksPerMultiProcessor holds from an epoch before is asked for again.
std::atomic<uint32_t> g_moe_dual_occupancy_epoch{0};

// One routing and tiling kernel for a prefill (MoeRouteTileKernel) in place
// of a memset and five kernels (default ON;
// LITERT_NVIDIA_MOE_PREFILL_FUSED_ROUTE=0 keeps them). Read once at init
// unless overridden for tests.
std::atomic<int32_t> g_moe_prefill_fused_route_override{-1};

bool MoePrefillFusedRouteEnabled() {
  const int32_t override_value =
      g_moe_prefill_fused_route_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_PREFILL_FUSED_ROUTE");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// The prefill's hidden rotation and the down GEMM's scaling of the rotated
// rows in one launch (LiteRtNvidiaLaunchMoeHiddenRotationScaled) where that
// launch takes the rows (default ON; LITERT_NVIDIA_MOE_ROTATION_SCALE_FUSED=0
// keeps the rotation and the scaling as two launches). Read once at init
// unless overridden for tests.
std::atomic<int32_t> g_moe_rotation_scale_fused_override{-1};

bool MoeRotationScaleFusedEnabled() {
  const int32_t override_value =
      g_moe_rotation_scale_fused_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_SCALE_FUSED");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// The prefill's gather-combine eight columns a thread
// (MoeGatherCombineVecKernel) where its buffers are aligned for it (default
// ON; LITERT_NVIDIA_MOE_COMBINE_VECTOR=0 keeps the kernel of a column a
// thread). Read once at init unless overridden for tests.
std::atomic<int32_t> g_moe_combine_vector_override{-1};

bool MoeCombineVectorEnabled() {
  const int32_t override_value =
      g_moe_combine_vector_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_COMBINE_VECTOR");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Adaptive CTA TileRows for single-row decode projections (default ON;
// LITERT_NVIDIA_GEMV_ADAPTIVE_TILES=0 reverts to baseline TileRows). Read once
// at init.
std::atomic<int32_t> g_gemv_adaptive_tiles_override{-1};
std::atomic<int32_t> g_dense_tile_rows_override{-1};

bool GemvAdaptiveTilesEnabled() {
  const int32_t override_value =
      g_gemv_adaptive_tiles_override.load(std::memory_order_relaxed);
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMV_ADAPTIVE_TILES");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

int32_t DenseTileRowsOverride() {
  return g_dense_tile_rows_override.load(std::memory_order_relaxed);
}

// Rows per CTA for narrow ungated projections (128..256 outputs, tiers up to
// 96 threads, e.g. MoE router logits): LITERT_NVIDIA_GEMV_NARROW_TILE_ROWS
// 1, 2 or 4; default 4 for rows <= 5 and 2 for rows 6..8 (`1` reverts to
// Drop 1). Read once at init unless overridden for tests.
std::atomic<int32_t> g_gemv_narrow_tile_rows_override{-1};

int32_t NarrowTileRows(int rows) {
  const int32_t override_value =
      g_gemv_narrow_tile_rows_override.load(std::memory_order_relaxed);
  if (override_value >= 0) {
    if (override_value == 1 || override_value == 2 || override_value == 4) {
      return override_value;
    }
    return rows <= 5 ? 4 : 2;
  }
  static const int32_t setting = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMV_NARROW_TILE_ROWS");
    if (value == nullptr) return 0;
    if (std::strcmp(value, "1") == 0) return 1;
    if (std::strcmp(value, "2") == 0) return 2;
    if (std::strcmp(value, "4") == 0) return 4;
    return 0;
  }();
  if (setting == 1 || setting == 2 || setting == 4) return setting;
  return rows <= 5 ? 4 : 2;
}

// Preferred tile rows for the one-row dense branch inside
// LaunchMoeLayerBlockImpl (LITERT_NVIDIA_MOE_BLOCK_DENSE_TILE_ROWS: 0, 2, 4,
// 8; default 4; 0 restores tier rules). Scoped via a thread-local guard so
// standalone GEMV launches keep their own tile rules.
std::atomic<int32_t> g_moe_block_dense_tile_rows_override{-1};
thread_local int32_t t_block_dense_tile_rows = 0;

int32_t MoeBlockDenseTileRowsSetting() {
  const int32_t override_value =
      g_moe_block_dense_tile_rows_override.load(std::memory_order_relaxed);
  if (override_value >= 0) {
    if (override_value == 0 || override_value == 2 || override_value == 4 ||
        override_value == kTileRows) {
      return override_value;
    }
    return 4;
  }
  static const int32_t setting = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_MOE_BLOCK_DENSE_TILE_ROWS");
    if (value == nullptr) return 4;
    if (std::strcmp(value, "0") == 0) return 0;
    if (std::strcmp(value, "2") == 0) return 2;
    if (std::strcmp(value, "4") == 0) return 4;
    if (std::strcmp(value, "8") == 0) return kTileRows;
    return 4;
  }();
  return setting;
}

class ScopedBlockDenseTileRows {
 public:
  explicit ScopedBlockDenseTileRows(int32_t tile_rows)
      : previous_(t_block_dense_tile_rows) {
    t_block_dense_tile_rows = tile_rows;
  }
  ~ScopedBlockDenseTileRows() { t_block_dense_tile_rows = previous_; }
  ScopedBlockDenseTileRows(const ScopedBlockDenseTileRows&) = delete;
  ScopedBlockDenseTileRows& operator=(const ScopedBlockDenseTileRows&) = delete;

 private:
  int32_t previous_;
};

// Launch order for LaunchMoeLayerBlockImpl
// (rows <= kLiteRtNvidiaInt4BlockGemvMaxRows):
// LITERT_NVIDIA_MOE_BLOCK_ROUTER_FIRST=N (0..8, default 1) enqueues
// LaunchFusedRouting before recording block->fork in launches of up to N rows
// so the dense side stream waits for the router (`0` restores Drop 1's
// fork-first order for every launch). Never applies to prefill rows. Read once
// at init unless overridden for tests.
std::atomic<int32_t> g_moe_block_router_first_override{-1};

int32_t MoeBlockRouterFirstMaxRows() {
  const int32_t override_value =
      g_moe_block_router_first_override.load(std::memory_order_relaxed);
  if (override_value >= 0) {
    return std::min(override_value, kLiteRtNvidiaInt4BlockGemvMaxRows);
  }
  static const int32_t setting = []() -> int32_t {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_BLOCK_ROUTER_FIRST");
    if (value == nullptr || value[0] < '0' ||
        value[0] > '0' + kLiteRtNvidiaInt4BlockGemvMaxRows ||
        value[1] != '\0') {
      return 1;
    }
    return value[0] - '0';
  }();
  return setting;
}

int QueryDeviceMultiProcessors() {
  static constexpr int kMaxDevices = 64;
  static std::atomic<int> device_sm_count[kMaxDevices]{};
  int device = -1;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 &&
      device < kMaxDevices) {
    const int cached = device_sm_count[device].load(std::memory_order_acquire);
    if (cached > 0) return cached;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int sms = 0;
  cudaError_t status = device >= 0 ? cudaSuccess : cudaGetDevice(&device);
  if (status == cudaSuccess && device >= 0) {
    int count = 0;
    status =
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess && count > 0) {
      if (device < kMaxDevices) {
        device_sm_count[device].store(count, std::memory_order_release);
      }
      sms = count;
    }
  }
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (sms <= 0 && status != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
  }
  return sms;
}

template <int Rows, int Threads, bool kGated>
cudaError_t LaunchDense(const __nv_bfloat16* activation, const uint8_t* weights,
                        const __half* scales, const DenseNorm& norm,
                        __nv_bfloat16* output, int input_size, int output_size,
                        int gate, cudaStream_t stream) {
  const auto launch = [&](auto tile_rows) {
    constexpr int kRows = decltype(tile_rows)::value;
    const int grid = (output_size + kRows - 1) / kRows;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(grid);
    config.blockDim = dim3(Threads);
    config.stream = stream;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    const DependentLaunch mode = DependentLaunchMode();
    if (mode != DependentLaunch::kOff) {
      config.attrs = &attribute;
      config.numAttrs = 1;
    }
    const int trigger =
        mode == DependentLaunch::kLate ||
                (mode == DependentLaunch::kAuto && StreamCapturing(stream))
            ? 1
            : 0;
    return cudaLaunchKernelEx(
        &config, DenseKernel<Rows, Threads, kGated, kRows>, activation, weights,
        scales, norm.scale, norm.eps, norm.multiplier, output, input_size,
        output_size, gate, trigger);
  };
  if constexpr (Threads >= 512) {
    // The long narrow rows' CTAs (LaunchDenseRowsAnyThreads): one row each.
    return launch(std::integral_constant<int, 1>());
  }
  const int32_t forced_tile = DenseTileRowsOverride();
  if (forced_tile == 2) return launch(std::integral_constant<int, 2>());
  if (forced_tile == 4) return launch(std::integral_constant<int, 4>());
  if (forced_tile == kTileRows) {
    return launch(std::integral_constant<int, kTileRows>());
  }
  if constexpr (Rows == 1) {
    const int32_t block_tile = t_block_dense_tile_rows;
    if (block_tile == 2) return launch(std::integral_constant<int, 2>());
    if (block_tile == 4) return launch(std::integral_constant<int, 4>());
    if (block_tile == kTileRows) {
      return launch(std::integral_constant<int, kTileRows>());
    }
  }
  if constexpr (Threads == 32) {
    // Short rows into many outputs (Qwen 4's hyper-connection up projection,
    // [10240 x 320], 10 blocks a row): eight rows a CTA left a warp a third
    // busy over 1280 CTAs; 32 rows a CTA give each busy lane 32 loads in
    // flight. Only one row of at most 512 inputs into 8192 outputs and more
    // (a decode step), which no other model's projections are (their sums
    // keep their order).
    if constexpr (Rows == 1 && !kGated) {
      if (input_size <= 512 && output_size >= 8192 && NarrowPathsEnabled()) {
        return launch(std::integral_constant<int, 32>());
      }
    }
    // Single-warp decode into medium/wide projections (e.g. [8192 x 1024]):
    // four rows per CTA doubles active warps per SM while keeping warp_sums
    // unused and preserving the exact K-loop reduction order.
    if constexpr (Rows == 1) {
      if (output_size >= 4096 && output_size <= 32768 &&
          GemvAdaptiveTilesEnabled()) {
        return launch(std::integral_constant<int, 4>());
      }
    }
    if (output_size >= kDenseMinCtas * kTileRows) {
      return launch(std::integral_constant<int, kTileRows>());
    }
    if (output_size >= kDenseMinCtas * 4) {
      return launch(std::integral_constant<int, 4>());
    }
    return launch(std::integral_constant<int, 2>());
  } else {
    if constexpr (Rows <= kLiteRtNvidiaInt4BlockGemvMaxRows && Threads <= 96 &&
                  !kGated) {
      // Narrow decode/verify projections (e.g. [128..256] MoE router logits):
      // default 4 rows/CTA for rows <= 5 (2 for rows 6..8) cuts redundant
      // per-block norm work without changing sums.
      if (output_size >= 128 && output_size <= 256 && MoeDecodeOptEnabled()) {
        const int32_t tile_rows = NarrowTileRows(Rows);
        if (tile_rows == 1) return launch(std::integral_constant<int, 1>());
        if (tile_rows == 2) return launch(std::integral_constant<int, 2>());
        return launch(std::integral_constant<int, 4>());
      }
    }
    // Single-wave 2-warp decode (e.g. [12352|9216 x 2048]): four rows per CTA
    // cuts per-thread registers from 128 to 64/72, nearly doubling SM occupancy
    // and eliminating wave-2 tails while preserving exact reduction order.
    if constexpr (Rows == 1 && Threads == 64 && !kGated) {
      if (output_size >= 4096 && output_size <= 32768 &&
          GemvAdaptiveTilesEnabled()) {
        return launch(std::integral_constant<int, 4>());
      }
    }
    // Wide non-gated 4-warp reductions (e.g. [2048|2816 x 4096|8192]): use
    // four rows per CTA when doing so avoids creating a partial-wave tail
    // against an exact wave multiple of the device's SMs (`1408` = 11x128
    // exact waves beats `704` = 5.5x128 on 128-SM GPUs, while `512` = 4x128
    // and 82-SM GPUs keep four rows without tail regression or norm spills).
    if constexpr (Rows == 1 && Threads == 128 && !kGated) {
      const int blocks = input_size / kBlock;
      constexpr int kMinOutputs = 2048;
      if (blocks >= 128 && output_size >= kMinOutputs &&
          output_size < kDenseMinCtas * 4 && GemvAdaptiveTilesEnabled()) {
        const int sms = QueryDeviceMultiProcessors();
        const int grid_4 = (output_size + 3) / 4;
        const int grid_2 = (output_size + 1) / 2;
        if (sms <= 0 || grid_4 % sms == 0 || grid_2 % sms != 0) {
          return launch(std::integral_constant<int, 4>());
        }
      }
    }
    if (output_size >= kDenseMinCtas * kTileRows) {
      return launch(std::integral_constant<int, kTileRows>());
    }
    if (output_size >= kDenseMinCtas * 4) {
      return launch(std::integral_constant<int, 4>());
    }
    return launch(std::integral_constant<int, 2>());
  }
}

template <int Rows, int Threads>
cudaError_t LaunchDenseGate(const __nv_bfloat16* activation,
                            const uint8_t* weights, const __half* scales,
                            const DenseNorm& norm, __nv_bfloat16* output,
                            int input_size, int output_size, int gate,
                            cudaStream_t stream) {
  if (gate == 0) {
    return LaunchDense<Rows, Threads, false>(activation, weights, scales, norm,
                                             output, input_size, output_size,
                                             gate, stream);
  }
  if (gate >= 1 && gate <= 3) {
    return LaunchDense<Rows, Threads, true>(activation, weights, scales, norm,
                                            output, input_size, output_size,
                                            gate, stream);
  }
  return cudaErrorInvalidValue;
}

// Rows 2 to kLiteRtNvidiaInt4BlockGemvMaxRows (a verify step) on the tensor
// cores (AccumulateMma): a CTA computes kMmaTile output channels of every
// row (with a gate, those of the gate and of the up projection), its
// kMmaWarps warps taking every kMmaWarps-th input block, and sums the warps'
// results in a fixed order. With a gated feed-forward or the fused norm the
// epilogue is DenseKernel's.
constexpr int kMmaWarps = 4;
constexpr int kMmaThreads = kMmaWarps * kWarpSize;
static_assert(kMmaThreads == kMmaTile * kMmaRows,
              "a thread of the epilogue per output of a tile");
static_assert(kLiteRtNvidiaInt4BlockGemvMaxRows <= kMmaRows,
              "a verify step's rows fit the MMA's columns");

// Stores a warp's accumulators of kTiles tiles (AccumulateMma's layout) to
// sums[warp][t][channel][row] and, with `norm`, the warp's sums of squares of
// its rows to squares_s[warp][row].
template <int kTiles>
__device__ __forceinline__ void StoreWarpSums(
    const float acc[kTiles][4], float squares, bool norm,
    float (*sums)[kTiles][kMmaTile][kMmaRows], float (*squares_s)[kMmaRows]) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int g = lane / 4;
  const int c = lane % 4;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    sums[warp][t][g][2 * c] = acc[t][0];
    sums[warp][t][g][2 * c + 1] = acc[t][1];
    sums[warp][t][g + 8][2 * c] = acc[t][2];
    sums[warp][t][g + 8][2 * c + 1] = acc[t][3];
  }
  if (norm) {
    squares += __shfl_xor_sync(kFullWarpMask, squares, 1);
    squares += __shfl_xor_sync(kFullWarpMask, squares, 2);
    if (c == 0) squares_s[warp][g] = squares;
  }
}

template <int Gate, bool kNorm>
__global__ void __launch_bounds__(kMmaThreads)
    DenseMmaKernel(const __nv_bfloat16* __restrict__ activation,
                   const uint8_t* __restrict__ weights,
                   const __half* __restrict__ scales,
                   const float* __restrict__ norm_scale, float norm_eps,
                   float norm_multiplier, __nv_bfloat16* __restrict__ output,
                   int rows, int input_size, int output_size) {
  constexpr int kTiles = Gate != 0 ? 2 : 1;
  __shared__ MmaStage<kTiles> stages[kMmaWarps];
  __shared__ float sums[kMmaWarps][kTiles][kMmaTile][kMmaRows];
  __shared__ float squares_s[kMmaWarps][kMmaRows];
  const int n0 = blockIdx.x * kMmaTile;
  const int blocks = input_size / kBlock;
  const size_t row_bytes = static_cast<size_t>(input_size) / 2;
  const int valid = min(kMmaTile, output_size - n0);
  WeightTile tiles[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    // The up projection's rows follow the gate's.
    const size_t first = static_cast<size_t>(t) * output_size + n0;
    tiles[t] =
        WeightTile{weights + first * row_bytes, row_bytes,
                   scales + first * blocks, static_cast<size_t>(blocks), valid};
  }
  const ActivationRows<__nv_bfloat16> act{
      activation, static_cast<size_t>(input_size), nullptr};
  float acc[kTiles][4] = {};
  float squares = 0.0f;
  const int warp = threadIdx.x / kWarpSize;
  AccumulateMma<__nv_bfloat16, kTiles, /*kCompact=*/false, kNorm>(
      tiles, act, rows, input_size, warp, kMmaWarps, stages[warp], acc,
      norm_scale, &squares);
  StoreWarpSums<kTiles>(acc, squares, kNorm, sums, squares_s);
  __syncthreads();
  const int channel = threadIdx.x / kMmaRows;
  const int r = threadIdx.x % kMmaRows;
  if (r >= rows || channel >= valid) return;
  float value = 0.0f;
  float up = 0.0f;
  float row_squares = 0.0f;
#pragma unroll
  for (int w = 0; w < kMmaWarps; ++w) {
    value += sums[w][0][channel][r];
    if constexpr (Gate != 0) up += sums[w][1][channel][r];
    if constexpr (kNorm) row_squares += squares_s[w][r];
  }
  float row_factor = 1.0f;
  if constexpr (kNorm) {
    row_factor =
        rsqrtf(row_squares / static_cast<float>(input_size) + norm_eps) *
        norm_multiplier;
  }
  value *= row_factor;
  if constexpr (Gate != 0) {
    value = Gelu(value, Gate) * up * row_factor;
  }
  output[static_cast<size_t>(r) * output_size + n0 + channel] =
      __float2bfloat16_rn(value);
}

// Pre-normalizes `[rows, input_size]` BF16 activations once into `(hi, lo)`
// BF16 pairs plus RMS scale `factors[rows]` so Split-K MMA projections avoid
// redundant per-CTA norm/split work across output tiles.
__global__ void __launch_bounds__(kMmaThreads)
    DensePreNormSplitKernel(const __nv_bfloat16* __restrict__ activation,
                            const float* __restrict__ norm_scale,
                            float norm_eps, float norm_multiplier,
                            __nv_bfloat16* __restrict__ hi,
                            __nv_bfloat16* __restrict__ lo,
                            float* __restrict__ factors, int rows,
                            int input_size) {
  __shared__ float warp_squares[kMmaWarps];
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int words = input_size / 8;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < words; i += blockDim.x) {
    float2 raw[4];
    LoadPairs<__nv_bfloat16>(
        activation + static_cast<size_t>(r) * input_size + 8 * i, raw);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      squares = fmaf(raw[n].x, raw[n].x, squares);
      squares = fmaf(raw[n].y, raw[n].y, squares);
    }
    float2 scale[4];
    LoadPairs<float>(norm_scale + 8 * i, scale);
    uint32_t high[4];
    uint32_t low[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      SplitPair(raw[n].x * scale[n].x, raw[n].y * scale[n].y, high[n],
                low[n]);
    }
    const size_t at = static_cast<size_t>(r) * words + i;
    reinterpret_cast<uint4*>(hi)[at] =
        make_uint4(high[0], high[1], high[2], high[3]);
    reinterpret_cast<uint4*>(lo)[at] =
        make_uint4(low[0], low[1], low[2], low[3]);
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    squares += __shfl_down_sync(kFullWarpMask, squares, offset);
  }
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) warp_squares[warp] = squares;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kMmaWarps; ++w) total += warp_squares[w];
    factors[r] =
        rsqrtf(total / static_cast<float>(input_size) + norm_eps) *
        norm_multiplier;
  }
}

// Test-only variant supporting 2-warp / 4-warp and deterministic split-K
// without altering production DenseMmaKernel's register pressure.
template <int kWarps, bool kPreSplit = false>
__global__ void __launch_bounds__(kWarps* kWarpSize)
    DenseMmaEvalKernel(const __nv_bfloat16* __restrict__ activation,
                       const __nv_bfloat16* __restrict__ act_lo,
                       const float* __restrict__ row_factors,
                       const uint8_t* __restrict__ weights,
                       const __half* __restrict__ scales,
                       __nv_bfloat16* __restrict__ output,
                       float* __restrict__ partial, int rows, int input_size,
                       int output_size, int splits) {
  __shared__ MmaStage<1> stages[kWarps];
  __shared__ float sums[kWarps][1][kMmaTile][kMmaRows];
  const int n0 = blockIdx.x * kMmaTile;
  const int split = partial != nullptr ? blockIdx.y : 0;
  const int active_splits = partial != nullptr ? splits : 1;
  const int blocks = input_size / kBlock;
  const size_t row_bytes = static_cast<size_t>(input_size) / 2;
  const int valid = min(kMmaTile, output_size - n0);
  const WeightTile tiles[1] = {
      WeightTile{weights + n0 * row_bytes, row_bytes,
                 scales + static_cast<size_t>(n0) * blocks,
                 static_cast<size_t>(blocks), valid}};
  const ActivationRows<__nv_bfloat16> act{
      activation, static_cast<size_t>(input_size), nullptr, act_lo};
  float acc[1][4] = {};
  const int warp = threadIdx.x / kWarpSize;
  AccumulateMma<__nv_bfloat16, 1, /*kCompact=*/false, /*kNorm=*/false,
                kPreSplit>(tiles, act, rows, input_size,
                           split * kWarps + warp, active_splits * kWarps,
                           stages[warp], acc, nullptr, nullptr);
  StoreWarpSums<1>(acc, 0.0f, /*norm=*/false, sums, nullptr);
  __syncthreads();
  const size_t plane = static_cast<size_t>(rows) * output_size;
  for (int idx = threadIdx.x; idx < kMmaTile * kMmaRows;
       idx += kWarps * kWarpSize) {
    const int channel = idx / kMmaRows;
    const int r = idx % kMmaRows;
    if (r >= rows || channel >= valid) continue;
    float value = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      value += sums[w][0][channel][r];
    }
    if (partial != nullptr) {
      partial[static_cast<size_t>(split) * plane +
              static_cast<size_t>(r) * output_size + n0 + channel] = value;
    } else {
      if (row_factors != nullptr) value *= row_factors[r];
      output[static_cast<size_t>(r) * output_size + n0 + channel] =
          __float2bfloat16_rn(value);
    }
  }
}

__global__ void __launch_bounds__(256)
    DenseMmaSplitKReduceKernel(const float* __restrict__ partial,
                               const float* __restrict__ row_factors,
                               __nv_bfloat16* __restrict__ output,
                               int output_size, size_t elements, int splits) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= elements) return;
  float sum = 0.0f;
  for (int s = 0; s < splits; ++s) {
    sum += partial[static_cast<size_t>(s) * elements + idx];
  }
  if (row_factors != nullptr) {
    sum *= row_factors[idx / static_cast<size_t>(output_size)];
  }
  output[idx] = __float2bfloat16_rn(sum);
}

template <int Gate>
cudaError_t LaunchDenseMmaGate(const __nv_bfloat16* activation,
                               const uint8_t* weights, const __half* scales,
                               const DenseNorm& norm, __nv_bfloat16* output,
                               int rows, int input_size, int output_size,
                               cudaStream_t stream) {
  const int grid = (output_size + kMmaTile - 1) / kMmaTile;
  if (norm.scale != nullptr) {
    DenseMmaKernel<Gate, true><<<grid, kMmaThreads, 0, stream>>>(
        activation, weights, scales, norm.scale, norm.eps, norm.multiplier,
        output, rows, input_size, output_size);
  } else {
    DenseMmaKernel<Gate, false><<<grid, kMmaThreads, 0, stream>>>(
        activation, weights, scales, nullptr, 0.0f, 1.0f, output, rows,
        input_size, output_size);
  }
  return cudaPeekAtLastError();
}

cudaError_t LaunchDenseMma(const __nv_bfloat16* activation,
                           const uint8_t* weights, const __half* scales,
                           const DenseNorm& norm, __nv_bfloat16* output,
                           int rows, int input_size, int output_size, int gate,
                           cudaStream_t stream) {
  switch (gate) {
    case 0:
      return LaunchDenseMmaGate<0>(activation, weights, scales, norm, output,
                                   rows, input_size, output_size, stream);
    case 1:
      return LaunchDenseMmaGate<1>(activation, weights, scales, norm, output,
                                   rows, input_size, output_size, stream);
    case 2:
      return LaunchDenseMmaGate<2>(activation, weights, scales, norm, output,
                                   rows, input_size, output_size, stream);
    case 3:
      return LaunchDenseMmaGate<3>(activation, weights, scales, norm, output,
                                   rows, input_size, output_size, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

template <int Threads>
cudaError_t LaunchDenseRows(const __nv_bfloat16* activation,
                            const uint8_t* weights, const __half* scales,
                            const DenseNorm& norm, __nv_bfloat16* output,
                            int rows, int input_size, int output_size, int gate,
                            cudaStream_t stream) {
  switch (rows) {
#define LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(n)                                 \
  case n:                                                                     \
    return LaunchDenseGate<n, Threads>(activation, weights, scales, norm,     \
                                       output, input_size, output_size, gate, \
                                       stream);
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(1)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(2)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(3)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(4)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(5)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(6)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(7)
    LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE(8)
#undef LITERT_NVIDIA_INT4_BLOCK_ROWS_CASE
    default:
      return cudaErrorInvalidValue;
  }
}
static_assert(kLiteRtNvidiaInt4BlockGemvMaxRows == 8,
              "LaunchDenseRows instantiates rows 1 to 8");

// The FP32 kernels (DenseKernel) at any row count: every row's sums are the
// ones the row would get alone. The router's logits take them in a verify
// step too, so that its rows choose their experts as decode would.
cudaError_t LaunchDenseFp32(const __nv_bfloat16* activation,
                            const uint8_t* weights, const __half* scales,
                            const DenseNorm& norm, __nv_bfloat16* output,
                            int rows, int input_size, int output_size, int gate,
                            cudaStream_t stream) {
  // As many warps as the input blocks fill, up to four: 22 blocks (an
  // expert's down projection) one warp, 66 (the dense down projection)
  // three, 88 and more four.
  const int blocks = input_size / kBlock;
  // Few outputs of long rows (Qwen 4's hyper-connection down projection,
  // [320 x 10240]): their 2 rows per CTA leave most of the GPU idle at four
  // warps (93 GB/s); sixteen warps per CTA read the row at once. Only rows of
  // 10240 inputs and more into at most 512 outputs, which no other model's
  // projections are (Gemma 4 26B's drafter has [1024 x 8192]: their sums keep
  // their order).
  if (blocks >= 320 && output_size <= 512 && NarrowPathsEnabled()) {
    return LaunchDenseRows<512>(activation, weights, scales, norm, output, rows,
                                input_size, output_size, gate, stream);
  }
  if (blocks <= 32) {
    return LaunchDenseRows<32>(activation, weights, scales, norm, output, rows,
                               input_size, output_size, gate, stream);
  }
  if (blocks <= 64) {
    return LaunchDenseRows<64>(activation, weights, scales, norm, output, rows,
                               input_size, output_size, gate, stream);
  }
  if (blocks <= 96) {
    return LaunchDenseRows<96>(activation, weights, scales, norm, output, rows,
                               input_size, output_size, gate, stream);
  }
  return LaunchDenseRows<128>(activation, weights, scales, norm, output, rows,
                              input_size, output_size, gate, stream);
}

// --- Mixture of experts -----------------------------------------------------

constexpr int kMaxTopK = 32;
constexpr int kMaxExperts = 1024;
constexpr int kPairRows = kTileRows;  // routed (row, slot) pairs per chunk

// The weight tile of expert `expert`'s output rows [o0, o0 + tile_rows) of a
// projection whose rows interleave the experts (the model's order) or follow
// each other expert by expert (`expert_major`). A weight takes `bits` bits:
// 4, or 2 for INT2 experts (LiteRtNvidiaMoeArena::weight_bits).
__device__ __forceinline__ WeightTile
ExpertTile(const uint8_t* weights, const void* scales, const void* scale_max,
           int compact, int expert_major, int experts, int expert, int o0,
           int out_rows, int input_size, int tile_rows = kTileRows,
           int bits = 4) {
  const size_t row_bytes = static_cast<size_t>(input_size) * bits / 8;
  const size_t blocks = static_cast<size_t>(input_size) / kBlock;
  // The expert's first row of the tile, and the rows from one to the next.
  const size_t first = expert_major != 0
                           ? static_cast<size_t>(expert) * out_rows + o0
                           : static_cast<size_t>(o0) * experts + expert;
  const size_t step = expert_major != 0 ? 1 : experts;
  WeightTile tile{weights + first * row_bytes, row_bytes * step, nullptr,
                  blocks * step, min(tile_rows, out_rows - o0)};
  if (compact != 0) {
    tile.fractions = static_cast<const uint8_t*>(scales) + first * blocks;
    tile.scale_max = static_cast<const __half*>(scale_max) + first;
    tile.max_stride = step;
  } else {
    tile.scales = static_cast<const __half*>(scales) + first * blocks;
  }
  return tile;
}

// Routing from the router's logits (BF16 [rows, experts], one launch of the
// normed GEMV or GEMM over the arena's router rows): one warp per row takes
// the softmax, the top_k largest by repeated argmax (ties to the lower
// index) and, with `renormalize`, divides their probabilities by their sum.
constexpr int kMaxRouteDim = 4096;

__device__ __forceinline__ const void* LogitsRow(const void* logits,
                                                 int logits_fp32, int row,
                                                 int logits_stride,
                                                 int logits_offset) {
  const size_t idx = static_cast<size_t>(row) * logits_stride + logits_offset;
  return logits_fp32 != 0
             ? static_cast<const void*>(static_cast<const float*>(logits) + idx)
             : static_cast<const void*>(
                   static_cast<const __nv_bfloat16*>(logits) + idx);
}

// A row's routing from its logits (BF16 or FP32 [experts]), by one warp:
// softmax, then the top_k largest by repeated argmax (ties to the lower index).
// Slot `slot`'s expert is returned after slot + 1 rounds; with `write` all
// top_k rounds run and the row's indices and weights (divided by their sum with
// `renormalize`) go to `indices` / `weights`. When `select_bf16_prob != 0`,
// softmax probabilities are rounded to BF16 before top-k selection, and with
// `renormalize != 0` the FP32 sum of the selected BF16 probabilities and each
// normalized weight are rounded to BF16. kPerLane logits per lane: 4 for up
// to 128 experts, 8 for up to 256, 32 for up to 1024.
template <int kPerLane>
__device__ __forceinline__ int RouteRow(const void* __restrict__ src,
                                        int logits_fp32, int experts, int top_k,
                                        int slot, int renormalize,
                                        int select_bf16_prob, bool write,
                                        int lane, int32_t* __restrict__ indices,
                                        float* __restrict__ weights) {
  float values[kPerLane];
  float largest = -INFINITY;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int e = lane + i * kWarpSize;
    values[i] = e < experts
                    ? (logits_fp32 != 0
                           ? static_cast<const float*>(src)[e]
                           : __bfloat162float(
                                 static_cast<const __nv_bfloat16*>(src)[e]))
                    : -INFINITY;
    largest = fmaxf(largest, values[i]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    largest = fmaxf(largest, __shfl_xor_sync(kFullWarpMask, largest, offset));
  }
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    values[i] =
        lane + i * kWarpSize < experts ? expf(values[i] - largest) : 0.0f;
    sum += values[i];
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(kFullWarpMask, sum, offset);
  }
  float inv_sum = 1.0f;
  if (select_bf16_prob != 0) {
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      values[i] =
          lane + i * kWarpSize < experts
              ? __bfloat162float(__float2bfloat16_rn(__fdiv_rn(values[i], sum)))
              : -1.0f;
    }
  } else {
    inv_sum = 1.0f / sum;
  }
  float chosen_sum = 0.0f;
  int chosen = experts;
  const int rounds = write ? top_k : slot + 1;
  for (int j = 0; j < rounds; ++j) {
    float best = -1.0f;
    int best_e = experts;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int e = lane + i * kWarpSize;
      if (e < experts &&
          (values[i] > best || (values[i] == best && e < best_e))) {
        best = values[i];
        best_e = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      const float other = __shfl_xor_sync(kFullWarpMask, best, offset);
      const int other_e = __shfl_xor_sync(kFullWarpMask, best_e, offset);
      if (other > best || (other == best && other_e < best_e)) {
        best = other;
        best_e = other_e;
      }
    }
    const float probability = select_bf16_prob != 0 ? best : best * inv_sum;
    chosen_sum += probability;
    if (j == slot) chosen = best_e;
    if (write && lane == 0) {
      indices[j] = best_e;
      weights[j] = probability;
    }
    if (best_e % kWarpSize == lane) {
      const int best_i = best_e / kWarpSize;
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        if (i == best_i) values[i] = -1.0f;
      }
    }
  }
  if (write && lane == 0 && renormalize != 0) {
    if (select_bf16_prob != 0) {
      const float denom = __bfloat162float(__float2bfloat16_rn(chosen_sum));
      for (int j = 0; j < top_k; ++j) {
        weights[j] = denom > 0.0f ? __bfloat162float(__float2bfloat16_rn(
                                        __fdiv_rn(weights[j], denom)))
                                  : 0.0f;
      }
    } else {
      const float inv = chosen_sum > 0.0f ? 1.0f / chosen_sum : 0.0f;
      for (int j = 0; j < top_k; ++j) {
        weights[j] *= inv;
      }
    }
  }
  return chosen;
}

__device__ __forceinline__ int DispatchRouteRow(
    const void* __restrict__ src, int logits_fp32, int experts, int top_k,
    int slot, int renormalize, int select_bf16_prob, bool write, int lane,
    int32_t* __restrict__ indices, float* __restrict__ weights) {
  if (experts <= 4 * kWarpSize) {
    return RouteRow<4>(src, logits_fp32, experts, top_k, slot, renormalize,
                       select_bf16_prob, write, lane, indices, weights);
  }
  if (experts <= 8 * kWarpSize) {
    return RouteRow<8>(src, logits_fp32, experts, top_k, slot, renormalize,
                       select_bf16_prob, write, lane, indices, weights);
  }
  return RouteRow<kMaxExperts / kWarpSize>(src, logits_fp32, experts, top_k,
                                           slot, renormalize, select_bf16_prob,
                                           write, lane, indices, weights);
}

// The routing as its own kernel (prefill: the grouped GEMMs need every
// row's experts before anything else), one warp per row.
template <int kPerLane>
__global__ void MoeRouteKernel(const void* __restrict__ logits, int logits_fp32,
                               int rows, int experts, int top_k,
                               int renormalize, int logits_offset,
                               int logits_stride, int select_bf16_prob,
                               int32_t* __restrict__ top_indices,
                               float* __restrict__ top_weights) {
  const int row =
      blockIdx.x * (blockDim.x / kWarpSize) + threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  if (row >= rows) return;
  RouteRow<kPerLane>(
      LogitsRow(logits, logits_fp32, row, logits_stride, logits_offset),
      logits_fp32, experts, top_k, /*slot=*/0, renormalize, select_bf16_prob,
      /*write=*/true, lane, top_indices + static_cast<size_t>(row) * top_k,
      top_weights + static_cast<size_t>(row) * top_k);
}

// Decoupled decode routing (`!GroupsRows && logits != nullptr`): one warp per
// row selects top-k indices and weights once rather than repeating routing
// inside every MoeHiddenKernel CTA.
template <int kPerLane>
__global__ void __launch_bounds__(kWarpSize)
    MoeRouteSelectKernel(const void* __restrict__ logits, int logits_fp32,
                         int experts, int top_k, int renormalize,
                         int logits_offset, int logits_stride,
                         int select_bf16_prob,
                         int32_t* __restrict__ route_indices,
                         float* __restrict__ route_weights) {
  const int row = blockIdx.x;
  const void* src =
      LogitsRow(logits, logits_fp32, row, logits_stride, logits_offset);
  RouteRow<kPerLane>(src, logits_fp32, experts, top_k, /*slot=*/0, renormalize,
                     select_bf16_prob, /*write=*/true, threadIdx.x,
                     route_indices + static_cast<size_t>(row) * top_k,
                     route_weights + static_cast<size_t>(row) * top_k);
}

inline void LaunchRouteSelectKernel(const void* logits, int logits_fp32,
                                    int rows, int experts, int top_k,
                                    int renormalize, int logits_offset,
                                    int logits_stride, int select_bf16_prob,
                                    int32_t* route_indices,
                                    float* route_weights, cudaStream_t stream) {
  if (experts <= 4 * kWarpSize) {
    MoeRouteSelectKernel<4><<<rows, kWarpSize, 0, stream>>>(
        logits, logits_fp32, experts, top_k, renormalize, logits_offset,
        logits_stride, select_bf16_prob, route_indices, route_weights);
  } else if (experts <= 8 * kWarpSize) {
    MoeRouteSelectKernel<8><<<rows, kWarpSize, 0, stream>>>(
        logits, logits_fp32, experts, top_k, renormalize, logits_offset,
        logits_stride, select_bf16_prob, route_indices, route_weights);
  } else {
    MoeRouteSelectKernel<kMaxExperts / kWarpSize>
        <<<rows, kWarpSize, 0, stream>>>(
            logits, logits_fp32, experts, top_k, renormalize, logits_offset,
            logits_stride, select_bf16_prob, route_indices, route_weights);
  }
}

// Decode: grid (hidden_dim / kTileRows, rows * top_k). hidden[pair][o] =
// gelu(x . gate_e) * (x . up_e) for the pair's row and expert. With
// `norm_scale` the row is RMS-normalized on the way in (the pre-expert norm).
// kBits 2: INT2 experts (compact scales, no norm).
template <int Threads, bool kCompact, int kBits = 4>
__global__ void __launch_bounds__(Threads)
    MoeHiddenKernel(const __nv_bfloat16* __restrict__ activation,
                    const int32_t* __restrict__ top_indices,
                    const void* __restrict__ logits, int logits_fp32,
                    int renormalize, int logits_offset, int logits_stride,
                    int select_bf16_prob, int32_t* __restrict__ route_indices,
                    float* __restrict__ route_weights,
                    const float* __restrict__ norm_scale, float norm_eps,
                    LiteRtNvidiaMoeArena arena, LiteRtNvidiaMoeShape shape,
                    float* __restrict__ hidden) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float warp_sums[kTileRows * kWarps];
  __shared__ int routed_expert;
  const int pair = blockIdx.y;
  const int row = pair / shape.top_k;
  const int slot = pair - row * shape.top_k;
  int expert;
  if (logits != nullptr) {
    // The routing folded in (decode): warp 0 takes this slot's expert from
    // the row's logits, and the first block of slot 0 writes the row's whole
    // top-k for the down kernel; the other warps wait.
    if (threadIdx.x < kWarpSize) {
      const bool write = blockIdx.x == 0 && slot == 0;
      const void* src =
          LogitsRow(logits, logits_fp32, row, logits_stride, logits_offset);
      int32_t* indices = route_indices + static_cast<size_t>(row) * shape.top_k;
      float* weights = route_weights + static_cast<size_t>(row) * shape.top_k;
      const int chosen = DispatchRouteRow(src, logits_fp32, shape.experts,
                                          shape.top_k, slot, renormalize,
                                          select_bf16_prob, write, threadIdx.x,
                                          indices, weights);
      if (threadIdx.x == 0) routed_expert = chosen;
    }
    __syncthreads();
    expert = routed_expert;
  } else {
    expert = top_indices[pair];
  }
  const int o0 = blockIdx.x * kTileRows;
  if (expert < 0 || expert >= shape.experts) return;
  const ActivationRows<__nv_bfloat16> act{
      activation + static_cast<size_t>(row) * shape.model_dim,
      static_cast<size_t>(shape.model_dim), nullptr};
  float gate[1][kTileRows] = {};
  float up[1][kTileRows] = {};
  float squares[1] = {};
  float up_squares[1] = {};
  AccumulateTile<__nv_bfloat16, 1, Threads, kTileRows, kCompact,
                 /*kDependentLaunch=*/false, kBits>(
      ExpertTile(arena.gate, arena.gate_scales, arena.gate_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 expert, o0, shape.hidden_dim, shape.model_dim, kTileRows,
                 kBits),
      act, shape.model_dim, gate, norm_scale, squares, arena.centered);
  ReduceTile<1, Threads>(gate, warp_sums);
  __syncthreads();
  AccumulateTile<__nv_bfloat16, 1, Threads, kTileRows, kCompact,
                 /*kDependentLaunch=*/false, kBits>(
      ExpertTile(arena.up, arena.up_scales, arena.up_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 expert, o0, shape.hidden_dim, shape.model_dim, kTileRows,
                 kBits),
      act, shape.model_dim, up, norm_scale, up_squares, arena.centered);
  ReduceTile<1, Threads>(up, warp_sums);
  float factor = 1.0f;
  if (norm_scale != nullptr) {
    if constexpr (kWarps > 1) __syncthreads();
    ReduceRows<1, Threads>(squares, warp_sums);
    factor =
        rsqrtf(squares[0] / static_cast<float>(shape.model_dim) + norm_eps);
  }
  if (threadIdx.x == 0) {
    float* out = hidden + static_cast<size_t>(pair) * shape.hidden_dim + o0;
    const int valid = min(kTileRows, shape.hidden_dim - o0);
#pragma unroll
    for (int i = 0; i < kTileRows; ++i) {
      if (i < valid) {
        out[i] = (shape.gate_softcap == 0.0f && shape.up_softcap == 0.0f)
                     ? Gelu(gate[0][i] * factor, shape.gate) * up[0][i] * factor
                     : ActivateGateUp(gate[0][i] * factor, up[0][i] * factor,
                                      shape.gate, shape.gate_softcap,
                                      shape.up_softcap);
      }
    }
  }
}

constexpr int kDualTileRows = 4;

template <int TileRows>
__device__ __forceinline__ void LoadInt2Block(const WeightTile& tile,
                                              const __half (&row_max)[TileRows],
                                              int b, int centered,
                                              uint2 (&words)[TileRows],
                                              float (&mul)[TileRows],
                                              float (&add)[TileRows]) {
#pragma unroll
  for (int i = 0; i < TileRows; ++i) {
    words[i] = make_uint2(0, 0);
    float scale = 0.0f;
    if (i < tile.valid_rows) {
      words[i] = __ldg(reinterpret_cast<const uint2*>(
          tile.weights + i * tile.weight_stride + b * (kBlock / 4)));
      scale = __half2float(row_max[i]) * (1.0f / 255.0f) *
              static_cast<float>(
                  __ldg(tile.fractions + i * tile.scale_stride + b));
    }
    mul[i] = CrumbMul(scale, centered);
    add[i] = CrumbAdd(scale, centered);
  }
}

template <int TileRows>
__device__ __forceinline__ void AccumulateInt2Word(
    const uint2 (&words)[TileRows], const float (&mul)[TileRows],
    const float (&add)[TileRows], const float2 (&pairs)[4], int w,
    float (&acc)[1][TileRows]) {
#pragma unroll
  for (int i = 0; i < TileRows; ++i) {
    const uint32_t crumbs =
        (w < 2 ? words[i].x : words[i].y) >> (16 * (w & 1));
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const float w0 = fmaf(Crumb(crumbs, 2 * n), mul[i], add[i]);
      const float w1 = fmaf(Crumb(crumbs, 2 * n + 1), mul[i], add[i]);
      acc[0][i] = fmaf(pairs[n].x, w0, acc[0][i]);
      acc[0][i] = fmaf(pairs[n].y, w1, acc[0][i]);
    }
  }
}

// A block's INT4 words and scales of a tile's rows, as AccumulateTile loads
// them (compact scales take the rows' maxima, row_max): a row past the tile
// has zero words and a zero scale.
template <int TileRows, bool kCompact>
__device__ __forceinline__ void LoadInt4Block(const WeightTile& tile,
                                              const __half (&row_max)[TileRows],
                                              int b, uint4 (&words)[TileRows],
                                              float (&scales)[TileRows]) {
#pragma unroll
  for (int i = 0; i < TileRows; ++i) {
    if (i < tile.valid_rows) {
      words[i] = __ldg(reinterpret_cast<const uint4*>(
          tile.weights + i * tile.weight_stride + b * (kBlock / 2)));
      if constexpr (kCompact) {
        scales[i] = __half2float(row_max[i]) * (1.0f / 255.0f) *
                    static_cast<float>(
                        __ldg(tile.fractions + i * tile.scale_stride + b));
      } else {
        scales[i] = __half2float(tile.scales[i * tile.scale_stride + b]);
      }
    } else {
      words[i] = make_uint4(0, 0, 0, 0);
      scales[i] = 0.0f;
    }
  }
}

// Word `w` of a row's block (columns 8w to 8w + 7) times the activations'
// pairs of those columns into `acc`: AccumulateTile's products in its order.
__device__ __forceinline__ void AccumulateInt4Word(const uint4& words,
                                                   float scale,
                                                   const float2 (&pairs)[4],
                                                   int w, float& acc) {
  const uint32_t word = w == 0   ? words.x
                        : w == 1 ? words.y
                        : w == 2 ? words.z
                                 : words.w;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const float w0 = Nibble(word, 2 * n) * scale;
    const float w1 = Nibble(word, 2 * n + 1) * scale;
    acc = fmaf(pairs[n].x, w0, acc);
    acc = fmaf(pairs[n].y, w1, acc);
  }
}

// Single-pass TileRows=4 hidden projection: loads 4 gate and 4 up rows (8
// weight rows total, matching MoeHiddenKernel's register footprint with zero
// spills while doubling CTA concurrency), reads the activation row once per
// 4 output channels, accumulates in the exact FP32 fmaf order of
// AccumulateTile, and reduces both tiles with one ReduceTile2 barrier, so
// each output has the two-pass kernel's bits. Routing stays folded in as in
// MoeHiddenKernel. kBits 2: INT2 experts (compact scales); 4: INT4 experts,
// compact or FP16 scales. No norm is fused.
//
// Grid (ceil(hidden_dim / (kDualTileRows * sub_tiles)), rows * top_k): a
// block takes `sub_tiles` tiles of kDualTileRows channels one after the
// other, routing once and carrying nothing from one tile to the next, so
// that a device with fewer multiprocessors runs the grid in one wave
// (DualSubTiles) with the same bits.
template <int Threads, bool kCompact, int kBits>
__global__ void __launch_bounds__(Threads)
    MoeHiddenDualKernel(const __nv_bfloat16* __restrict__ activation,
                        const int32_t* __restrict__ top_indices,
                        const void* __restrict__ logits, int logits_fp32,
                        int renormalize, int logits_offset, int logits_stride,
                        int select_bf16_prob,
                        int32_t* __restrict__ route_indices,
                        float* __restrict__ route_weights,
                        LiteRtNvidiaMoeArena arena, LiteRtNvidiaMoeShape shape,
                        float* __restrict__ hidden, int sub_tiles) {
  static_assert(kBits == 4 || (kBits == 2 && kCompact),
                "INT2 experts carry compact scales");
  static_assert(kBlock % kDualTileRows == 0,
                "kDualTileRows must divide hidden_dim");
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float warp_sums[2 * kDualTileRows * kWarps];
  __shared__ int routed_expert;
  const int pair = blockIdx.y;
  const int row = pair / shape.top_k;
  const int slot = pair - row * shape.top_k;
  int expert;
  if (logits != nullptr) {
    if (threadIdx.x < kWarpSize) {
      const bool write = blockIdx.x == 0 && slot == 0;
      const void* src =
          LogitsRow(logits, logits_fp32, row, logits_stride, logits_offset);
      int32_t* indices = route_indices + static_cast<size_t>(row) * shape.top_k;
      float* weights = route_weights + static_cast<size_t>(row) * shape.top_k;
      const int chosen = DispatchRouteRow(src, logits_fp32, shape.experts,
                                          shape.top_k, slot, renormalize,
                                          select_bf16_prob, write, threadIdx.x,
                                          indices, weights);
      if (threadIdx.x == 0) routed_expert = chosen;
    }
    __syncthreads();
    expert = routed_expert;
  } else {
    expert = top_indices[pair];
  }
  if (expert < 0 || expert >= shape.experts) return;

  const __nv_bfloat16* act_row =
      activation + static_cast<size_t>(row) * shape.model_dim;
  const int blocks = shape.model_dim / kBlock;
  for (int t = 0; t < sub_tiles; ++t) {
    const int o0 = (blockIdx.x * sub_tiles + t) * kDualTileRows;
    if (o0 >= shape.hidden_dim) break;
    const WeightTile gate_tile = ExpertTile(
        arena.gate, arena.gate_scales, arena.gate_scale_max,
        arena.compact_scales, arena.expert_major, shape.experts, expert, o0,
        shape.hidden_dim, shape.model_dim, kDualTileRows, kBits);
    const WeightTile up_tile = ExpertTile(
        arena.up, arena.up_scales, arena.up_scale_max, arena.compact_scales,
        arena.expert_major, shape.experts, expert, o0, shape.hidden_dim,
        shape.model_dim, kDualTileRows, kBits);
    const int valid = gate_tile.valid_rows;

    __half gate_max[kDualTileRows];
    __half up_max[kDualTileRows];
    if constexpr (kCompact) {
#pragma unroll
      for (int i = 0; i < kDualTileRows; ++i) {
        gate_max[i] =
            i < valid ? __ldg(gate_tile.scale_max + i * gate_tile.max_stride)
                      : __float2half(0.0f);
        up_max[i] = i < valid
                        ? __ldg(up_tile.scale_max + i * up_tile.max_stride)
                        : __float2half(0.0f);
      }
    }

    float gate[1][kDualTileRows] = {};
    float up[1][kDualTileRows] = {};
    for (int b = threadIdx.x; b < blocks; b += Threads) {
      if constexpr (kBits == 2) {
        uint2 gate_words[kDualTileRows];
        float gate_mul[kDualTileRows];
        float gate_add[kDualTileRows];
        uint2 up_words[kDualTileRows];
        float up_mul[kDualTileRows];
        float up_add[kDualTileRows];
        LoadInt2Block<kDualTileRows>(gate_tile, gate_max, b, arena.centered,
                                     gate_words, gate_mul, gate_add);
        LoadInt2Block<kDualTileRows>(up_tile, up_max, b, arena.centered,
                                     up_words, up_mul, up_add);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          float2 pairs[4];
          LoadPairs<__nv_bfloat16>(act_row + b * kBlock + w * 8, pairs);
          AccumulateInt2Word<kDualTileRows>(gate_words, gate_mul, gate_add,
                                            pairs, w, gate);
          AccumulateInt2Word<kDualTileRows>(up_words, up_mul, up_add, pairs, w,
                                            up);
        }
      } else {
        uint4 gate_words[kDualTileRows];
        float gate_scales[kDualTileRows];
        uint4 up_words[kDualTileRows];
        float up_scales[kDualTileRows];
        LoadInt4Block<kDualTileRows, kCompact>(gate_tile, gate_max, b,
                                               gate_words, gate_scales);
        LoadInt4Block<kDualTileRows, kCompact>(up_tile, up_max, b, up_words,
                                               up_scales);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          float2 pairs[4];
          LoadPairs<__nv_bfloat16>(act_row + b * kBlock + w * 8, pairs);
#pragma unroll
          for (int i = 0; i < kDualTileRows; ++i) {
            AccumulateInt4Word(gate_words[i], gate_scales[i], pairs, w,
                               gate[0][i]);
            AccumulateInt4Word(up_words[i], up_scales[i], pairs, w, up[0][i]);
          }
        }
      }
    }
    ReduceTile2<1, Threads, kDualTileRows>(gate, up, warp_sums);
    if (threadIdx.x == 0) {
      float* out = hidden + static_cast<size_t>(pair) * shape.hidden_dim + o0;
#pragma unroll
      for (int i = 0; i < kDualTileRows; ++i) {
        if (i < valid) {
          out[i] = (shape.gate_softcap == 0.0f && shape.up_softcap == 0.0f)
                       ? Gelu(gate[0][i], shape.gate) * up[0][i]
                       : ActivateGateUp(gate[0][i], up[0][i], shape.gate,
                                        shape.gate_softcap, shape.up_softcap);
        }
      }
    }
    // Thread 0 has read the warps' sums before the next tile's are written.
    if constexpr (kWarps > 1) {
      if (t + 1 < sub_tiles) __syncthreads();
    }
  }
}

// The blocks of MoeHiddenDualKernel<Threads, kCompact, kBits> a
// multiprocessor of the current device holds at once: asked once per device
// and instantiation, under the relaxed capture mode that makes the queries
// legal while the calling thread captures a stream (QueryDeviceMultiProcessors
// likewise); 512 / Threads where the device does not say.
template <int Threads, bool kCompact, int kBits>
int DualBlocksPerMultiProcessor() {
  static constexpr int kMaxDevices = 64;
  // The epoch of the answer plus one in the high half, the answer in the low.
  static std::atomic<uint64_t> cached_blocks[kMaxDevices]{};
  const uint64_t epoch =
      static_cast<uint64_t>(
          g_moe_dual_occupancy_epoch.load(std::memory_order_acquire)) +
      1;
  int device = -1;
  const bool indexed = cudaGetDevice(&device) == cudaSuccess && device >= 0 &&
                       device < kMaxDevices;
  if (indexed) {
    const uint64_t entry =
        cached_blocks[device].load(std::memory_order_acquire);
    if ((entry >> 32) == epoch) {
      return static_cast<int>(entry & 0xffffffffu);
    }
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int blocks = 0;
  const cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, MoeHiddenDualKernel<Threads, kCompact, kBits>, Threads,
      /*dynamicSMemSize=*/0);
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (status != cudaSuccess || blocks <= 0) {
    static_cast<void>(cudaGetLastError());
    blocks = 512 / Threads;
  }
  if (indexed) {
    cached_blocks[device].store((epoch << 32) | static_cast<uint64_t>(blocks),
                                std::memory_order_release);
  }
  return blocks;
}

// The sub-tiles of a block of MoeHiddenDualKernel<Threads, kCompact, kBits>
// for the shape: the setting's, or as many (1 to kDualMaxSubTiles) as bring
// the grid of one tile a block within the blocks the device holds at once,
// so that the launch is one wave of blocks instead of several. One on a
// device that does not tell its multiprocessors. A function of the shape and
// of constants of the device only: a launch captured into a graph and the
// same launch run eagerly take the same grid.
template <int Threads, bool kCompact, int kBits>
int DualSubTiles(const LiteRtNvidiaMoeShape& shape) {
  const int32_t forced = MoeDualSubTilesSetting();
  if (forced > 0) return forced;
  const int multiprocessors = QueryDeviceMultiProcessors();
  if (multiprocessors <= 0) return 1;
  const int64_t slots =
      static_cast<int64_t>(multiprocessors) *
      DualBlocksPerMultiProcessor<Threads, kCompact, kBits>();
  const int64_t blocks =
      static_cast<int64_t>(shape.hidden_dim / kDualTileRows) * shape.rows *
      shape.top_k;
  return static_cast<int>(
      std::clamp<int64_t>((blocks + slots - 1) / slots, 1, kDualMaxSubTiles));
}

// Single-pass TileRows=4 hidden projection for large routed workloads: loads
// `activation` and `norm_scale` once per K-block and accumulates both gate and
// up in the exact FP32 fmaf order of AccumulateTile while halving tile live
// registers and doubling CTA concurrency.
constexpr int kSinglePassTileRows = 4;

template <int Threads, bool kCompact>
__global__ void __launch_bounds__(Threads)
    MoeHiddenSinglePassKernel(const __nv_bfloat16* __restrict__ activation,
                              const int32_t* __restrict__ top_indices,
                              const float* __restrict__ norm_scale,
                              float norm_eps, LiteRtNvidiaMoeArena arena,
                              LiteRtNvidiaMoeShape shape,
                              float* __restrict__ hidden) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float warp_sums[2 * kSinglePassTileRows * kWarps];
  __shared__ float row_sums[kWarps];
  const int pair = blockIdx.y;
  const int row = pair / shape.top_k;
  const int o0 = blockIdx.x * kSinglePassTileRows;
  const int expert = top_indices[pair];
  if (expert < 0 || expert >= shape.experts) return;

  const WeightTile gate_tile = ExpertTile(
      arena.gate, arena.gate_scales, arena.gate_scale_max, arena.compact_scales,
      arena.expert_major, shape.experts, expert, o0, shape.hidden_dim,
      shape.model_dim, kSinglePassTileRows);
  const WeightTile up_tile = ExpertTile(
      arena.up, arena.up_scales, arena.up_scale_max, arena.compact_scales,
      arena.expert_major, shape.experts, expert, o0, shape.hidden_dim,
      shape.model_dim, kSinglePassTileRows);
  const int valid = gate_tile.valid_rows;

  __half gate_max[kSinglePassTileRows];
  __half up_max[kSinglePassTileRows];
  if constexpr (kCompact) {
#pragma unroll
    for (int i = 0; i < kSinglePassTileRows; ++i) {
      gate_max[i] = i < valid
                        ? __ldg(gate_tile.scale_max + i * gate_tile.max_stride)
                        : __float2half(0.0f);
      up_max[i] = i < valid ? __ldg(up_tile.scale_max + i * up_tile.max_stride)
                            : __float2half(0.0f);
    }
  }

  const __nv_bfloat16* act_row =
      activation + static_cast<size_t>(row) * shape.model_dim;
  const int blocks = shape.model_dim / kBlock;
  float gate[1][kSinglePassTileRows] = {};
  float up[1][kSinglePassTileRows] = {};
  float squares[1] = {};
  for (int b = threadIdx.x; b < blocks; b += Threads) {
    uint4 gate_words[kSinglePassTileRows];
    float gate_scales[kSinglePassTileRows];
    uint4 up_words[kSinglePassTileRows];
    float up_scales[kSinglePassTileRows];
    LoadInt4Block<kSinglePassTileRows, kCompact>(gate_tile, gate_max, b,
                                                 gate_words, gate_scales);
    LoadInt4Block<kSinglePassTileRows, kCompact>(up_tile, up_max, b, up_words,
                                                 up_scales);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float2 pairs[4];
      LoadPairs<__nv_bfloat16>(act_row + b * kBlock + w * 8, pairs);
      if (norm_scale != nullptr) {
        float2 scales2[4];
        LoadPairs<float>(norm_scale + b * kBlock + w * 8, scales2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          squares[0] = fmaf(pairs[n].x, pairs[n].x, squares[0]);
          squares[0] = fmaf(pairs[n].y, pairs[n].y, squares[0]);
          pairs[n].x *= scales2[n].x;
          pairs[n].y *= scales2[n].y;
        }
      }
#pragma unroll
      for (int i = 0; i < kSinglePassTileRows; ++i) {
        AccumulateInt4Word(gate_words[i], gate_scales[i], pairs, w, gate[0][i]);
        AccumulateInt4Word(up_words[i], up_scales[i], pairs, w, up[0][i]);
      }
    }
  }
  ReduceTile2<1, Threads, kSinglePassTileRows>(gate, up, warp_sums);
  float factor = 1.0f;
  if (norm_scale != nullptr) {
    ReduceRows<1, Threads>(squares, row_sums);
    factor =
        rsqrtf(squares[0] / static_cast<float>(shape.model_dim) + norm_eps);
  }
  if (threadIdx.x == 0) {
    float* out = hidden + static_cast<size_t>(pair) * shape.hidden_dim + o0;
#pragma unroll
    for (int i = 0; i < kSinglePassTileRows; ++i) {
      if (i < valid) {
        out[i] = (shape.gate_softcap == 0.0f && shape.up_softcap == 0.0f)
                     ? Gelu(gate[0][i] * factor, shape.gate) * up[0][i] * factor
                     : ActivateGateUp(gate[0][i] * factor, up[0][i] * factor,
                                      shape.gate, shape.gate_softcap,
                                      shape.up_softcap);
      }
    }
  }
}

// A few rows (a verify step: 2 to kLiteRtNvidiaInt4BlockGemvMaxRows) grouped
// by expert (LiteRtNvidiaMoeArena::group_rows): a group holds up to
// kGroupMaxRows routed (row, slot) pairs of one expert, in pair order, and
// the groups come in the order of their first pair, empty slots after them.
// The table takes the place of the router's logits in the workspace, which
// nothing reads once the rows are routed. The grouped kernels multiply on the
// tensor cores (a group's rows are the MMA's columns) and read compact scales
// only, the format the plugin loads.
constexpr int kGroupMaxRows = kLiteRtNvidiaInt4BlockGemvMaxRows;
static_assert(kGroupMaxRows <= kMmaRows, "a group's rows fit the MMA");
constexpr int kGroupMaxPairs = kGroupMaxRows * kMaxTopK;
constexpr int kNoExpert = 0xffff;

struct MoeGroup {
  uint16_t expert;  // kNoExpert: a pair routed to no expert
  uint8_t count;    // 0: an empty slot
  uint8_t pairs[kGroupMaxRows];
};

// Eight BF16 values (one 16-byte word) as four float pairs.
__device__ __forceinline__ void WordPairs(uint4 bits, float2 pairs[4]) {
  const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pairs[i] =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
  }
}

// The grouped launch's prologue. Block 0, a thread per pair: with `logits`
// (the fused launches), warp r routes row r as MoeRouteKernel does into
// route_indices and route_weights, which top_indices then is, and the pairs
// of top_indices are grouped by expert into `groups`. With `norm_scale` (the
// expert norm), block 1 + r splits row r's values times the scale into hi and
// lo [rows, model_dim] (SplitPair) and puts its RMS factor in factors[r], the
// sum of squares taken in the order the grouped hidden kernel took it in
// every group before (AccumulateMma's per lane, then StoreWarpSums' and the
// epilogue's): the kernel then reads the products' operands and factors it
// computed. One launch where the routing, the grouping and the norm took
// three before, and the split done once instead of in every group.
template <int kPerLane>
__global__ void __launch_bounds__(kGroupMaxPairs)
    MoeRouteGroupKernel(const void* __restrict__ logits, int logits_fp32,
                        int renormalize, int logits_offset, int logits_stride,
                        int select_bf16_prob, int32_t* route_indices,
                        float* route_weights, const int32_t* top_indices,
                        const __nv_bfloat16* __restrict__ activation,
                        const float* __restrict__ norm_scale, float norm_eps,
                        LiteRtNvidiaMoeShape shape, MoeGroup* groups,
                        __nv_bfloat16* __restrict__ hi,
                        __nv_bfloat16* __restrict__ lo,
                        float* __restrict__ factors, int fast_group) {
  if (blockIdx.x > 0) {
    // The norm comes with the fused launches only: model_dim <= kMaxRouteDim.
    __shared__ uint4 row_s[kMaxRouteDim / 8];
    __shared__ float squares_s[kMmaWarps][4];
    const int r = blockIdx.x - 1;
    const int words = shape.model_dim / 8;
    const uint4* row = reinterpret_cast<const uint4*>(activation) +
                       static_cast<size_t>(r) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
      row_s[i] = __ldg(row + i);
    }
    __syncthreads();
    if (threadIdx.x < kMmaWarps * 4) {
      // Lane c of warp w of the grouped kernel: elements 8c to 8c + 7 of the
      // blocks of its groups of kMmaUnroll, in order.
      const int w = threadIdx.x / 4;
      const int c = threadIdx.x % 4;
      const int blocks = shape.model_dim / kBlock;
      float squares = 0.0f;
      for (int b0 = w * kMmaUnroll; b0 < blocks; b0 += kMmaWarps * kMmaUnroll) {
#pragma unroll
        for (int u = 0; u < kMmaUnroll; ++u) {
          if (b0 + u >= blocks) break;
          float2 raw[4];
          WordPairs(row_s[(b0 + u) * (kBlock / 8) + c], raw);
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            squares = fmaf(raw[n].x, raw[n].x, squares);
            squares = fmaf(raw[n].y, raw[n].y, squares);
          }
        }
      }
      squares_s[w][c] = squares;
    }
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
      float2 raw[4];
      float2 scale[4];
      WordPairs(row_s[i], raw);
      LoadPairs<float>(norm_scale + 8 * i, scale);
      uint32_t high[4];
      uint32_t low[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        SplitPair(__fmul_rn(raw[n].x, scale[n].x),
                  __fmul_rn(raw[n].y, scale[n].y), high[n], low[n]);
      }
      const size_t at = static_cast<size_t>(r) * words + i;
      reinterpret_cast<uint4*>(hi)[at] =
          make_uint4(high[0], high[1], high[2], high[3]);
      reinterpret_cast<uint4*>(lo)[at] =
          make_uint4(low[0], low[1], low[2], low[3]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kMmaWarps; ++w) {
        total += (squares_s[w][0] + squares_s[w][1]) +
                 (squares_s[w][2] + squares_s[w][3]);
      }
      factors[r] =
          rsqrtf(total / static_cast<float>(shape.model_dim) + norm_eps);
    }
    return;
  }
  __shared__ int32_t expert_s[kGroupMaxPairs];
  __shared__ int32_t rank_s[kGroupMaxPairs];
  __shared__ int32_t leader_s[kGroupMaxPairs];
  __shared__ int32_t slot_s[kGroupMaxPairs];
  __shared__ uint32_t leader_masks[2];
  const int pairs = shape.rows * shape.top_k;
  const int experts = shape.experts;
  const int warp = threadIdx.x / kWarpSize;
  if (logits != nullptr && warp < shape.rows) {
    const void* src =
        LogitsRow(logits, logits_fp32, warp, logits_stride, logits_offset);
    int32_t* indices = route_indices + static_cast<size_t>(warp) * shape.top_k;
    float* weights = route_weights + static_cast<size_t>(warp) * shape.top_k;
    RouteRow<kPerLane>(src, logits_fp32, shape.experts, shape.top_k, /*slot=*/0,
                       renormalize, select_bf16_prob, /*write=*/true,
                       threadIdx.x % kWarpSize, indices, weights);
  }
  __syncthreads();  // the routing's indices
  const int p = threadIdx.x;
  if (p < pairs) {
    const int expert = top_indices[p];
    expert_s[p] = expert >= 0 && expert < experts ? expert : kNoExpert;
  }
  __syncthreads();
  if (fast_group != 0 && pairs <= 64) {
    // 2-warp ballot compaction: skips rank_s/leader_s barriers and the serial
    // slot loop while emitting the identical MoeGroup order.
    const bool valid = p < pairs;
    const int my_expert = valid ? expert_s[p] : kNoExpert;
    bool is_leader = false;
    if (valid) {
      int rank = 0;
      if (my_expert != kNoExpert) {
        for (int q = 0; q < p; ++q) {
          rank += expert_s[q] == my_expert ? 1 : 0;
        }
      }
      is_leader = (rank % kGroupMaxRows) == 0;
    }
    if (p < 64) {
      const uint32_t mask = __ballot_sync(kFullWarpMask, is_leader);
      if ((p & 31) == 0) leader_masks[p >> 5] = mask;
    }
    __syncthreads();
    const unsigned long long leader_mask =
        (static_cast<unsigned long long>(leader_masks[1]) << 32) |
        static_cast<unsigned long long>(leader_masks[0]);
    const int total_slots = __popcll(leader_mask);
    if (is_leader) {
      const unsigned long long prior =
          p == 0 ? 0ULL : leader_mask & ((1ULL << p) - 1ULL);
      const int slot = __popcll(prior);
      MoeGroup group;
      group.expert = static_cast<uint16_t>(my_expert);
      int count = 0;
      if (my_expert == kNoExpert) {
        group.pairs[count++] = static_cast<uint8_t>(p);
      } else {
        for (int q = p; q < pairs && count < kGroupMaxRows; ++q) {
          if (expert_s[q] == my_expert) {
            group.pairs[count++] = static_cast<uint8_t>(q);
          }
        }
      }
      for (int i = count; i < kGroupMaxRows; ++i) group.pairs[i] = 0;
      group.count = static_cast<uint8_t>(count);
      groups[slot] = group;
    }
    if (p >= total_slots && p < pairs) groups[p].count = 0;
    return;
  }
  // The pair's rank among the pairs of its expert: every kGroupMaxRows of
  // them are a group (one row routes to an expert once, so the routing's own
  // groups never split). A pair without an expert is a group of its own.
  if (p < pairs) {
    int rank = 0;
    if (expert_s[p] != kNoExpert) {
      for (int q = 0; q < p; ++q) rank += expert_s[q] == expert_s[p] ? 1 : 0;
    }
    rank_s[p] = rank;
  }
  __syncthreads();
  if (p < pairs) {
    int leader = p;
    if (expert_s[p] != kNoExpert) {
      const int first = rank_s[p] - rank_s[p] % kGroupMaxRows;
      for (int q = 0; q < p; ++q) {
        if (expert_s[q] == expert_s[p] && rank_s[q] == first) {
          leader = q;
          break;
        }
      }
    }
    leader_s[p] = leader;
  }
  __syncthreads();
  if (p == 0) {
    int slot = 0;
    for (int q = 0; q < pairs; ++q) {
      if (leader_s[q] == q) slot_s[q] = slot++;
    }
    for (; slot < pairs; ++slot) groups[slot].count = 0;
  }
  __syncthreads();
  if (p < pairs && leader_s[p] == p) {
    MoeGroup group;
    group.expert = static_cast<uint16_t>(expert_s[p]);
    int count = 0;
    for (int q = p; q < pairs && count < kGroupMaxRows; ++q) {
      if (leader_s[q] == p) group.pairs[count++] = static_cast<uint8_t>(q);
    }
    for (int i = count; i < kGroupMaxRows; ++i) group.pairs[i] = 0;
    group.count = static_cast<uint8_t>(count);
    groups[slot_s[p]] = group;
  }
}

inline void LaunchRouteGroupKernel(
    int prologue_blocks, const void* logits, int logits_fp32, int renormalize,
    int logits_offset, int logits_stride, int select_bf16_prob,
    int32_t* route_indices, float* route_weights, const int32_t* top_indices,
    const __nv_bfloat16* activation, const float* norm_scale, float norm_eps,
    const LiteRtNvidiaMoeShape& shape, MoeGroup* groups, __nv_bfloat16* hi,
    __nv_bfloat16* lo, float* factors, int fast_group, cudaStream_t stream) {
  if (shape.experts <= 4 * kWarpSize) {
    MoeRouteGroupKernel<4><<<prologue_blocks, kGroupMaxPairs, 0, stream>>>(
        logits, logits_fp32, renormalize, logits_offset, logits_stride,
        select_bf16_prob, route_indices, route_weights, top_indices, activation,
        norm_scale, norm_eps, shape, groups, hi, lo, factors, fast_group);
  } else if (shape.experts <= 8 * kWarpSize) {
    MoeRouteGroupKernel<8><<<prologue_blocks, kGroupMaxPairs, 0, stream>>>(
        logits, logits_fp32, renormalize, logits_offset, logits_stride,
        select_bf16_prob, route_indices, route_weights, top_indices, activation,
        norm_scale, norm_eps, shape, groups, hi, lo, factors, fast_group);
  } else {
    MoeRouteGroupKernel<kMaxExperts / kWarpSize>
        <<<prologue_blocks, kGroupMaxPairs, 0, stream>>>(
            logits, logits_fp32, renormalize, logits_offset, logits_stride,
            select_bf16_prob, route_indices, route_weights, top_indices,
            activation, norm_scale, norm_eps, shape, groups, hi, lo, factors,
            fast_group);
  }
}

// A group's rows on the tensor cores (AccumulateMma): the expert's tile of
// kMmaTile rows is read once for all of them. Grid (hidden_dim / kMmaTile,
// rows * top_k): block (tile, group slot).
//   hidden[pair][o] = gelu(x_r . gate_e) * (x_r . up_e)
// With kNorm the rows are the prologue's split ones (norm_hi, norm_lo and
// factors, MoeRouteGroupKernel); the hidden values go out as the high and
// low parts the down projection multiplies (hidden_hi, hidden_lo).
template <bool kNorm, int kBits = 4>
__global__ void __launch_bounds__(kMmaThreads)
    MoeHiddenGroupedKernel(const __nv_bfloat16* __restrict__ activation,
                           const MoeGroup* __restrict__ groups,
                           const __nv_bfloat16* __restrict__ norm_hi,
                           const __nv_bfloat16* __restrict__ norm_lo,
                           const float* __restrict__ factors,
                           LiteRtNvidiaMoeArena arena,
                           LiteRtNvidiaMoeShape shape,
                           __nv_bfloat16* __restrict__ hidden_hi,
                           __nv_bfloat16* __restrict__ hidden_lo) {
  __shared__ MmaStage<2> stages[kMmaWarps];
  __shared__ float sums[kMmaWarps][2][kMmaTile][kMmaRows];
  __shared__ int32_t rows_s[kMmaRows];
  const MoeGroup group = groups[blockIdx.y];
  if (group.count == 0 || group.expert == kNoExpert) return;
  if (threadIdx.x < kMmaRows) {
    rows_s[threadIdx.x] =
        group.pairs[threadIdx.x < group.count ? threadIdx.x : 0] / shape.top_k;
  }
  __syncthreads();
  const int o0 = blockIdx.x * kMmaTile;
  const WeightTile tiles[2] = {
      ExpertTile(arena.gate, arena.gate_scales, arena.gate_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 group.expert, o0, shape.hidden_dim, shape.model_dim, kMmaTile,
                 kBits),
      ExpertTile(arena.up, arena.up_scales, arena.up_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 group.expert, o0, shape.hidden_dim, shape.model_dim, kMmaTile,
                 kBits)};
  float acc[2][4] = {};
  const int warp = threadIdx.x / kWarpSize;
  if constexpr (kNorm) {
    const ActivationRows<__nv_bfloat16> act{
        norm_hi, static_cast<size_t>(shape.model_dim), rows_s, norm_lo};
    AccumulateMma<__nv_bfloat16, 2, /*kCompact=*/true, /*kNorm=*/false,
                  /*kPreSplit=*/true>(tiles, act, group.count, shape.model_dim,
                                      warp, kMmaWarps, stages[warp], acc,
                                      nullptr, nullptr);
  } else {
    const ActivationRows<__nv_bfloat16> act{
        activation, static_cast<size_t>(shape.model_dim), rows_s};
    AccumulateMma<__nv_bfloat16, 2, /*kCompact=*/true, /*kNorm=*/false,
                  /*kPreSplit=*/false, kBits>(
        tiles, act, group.count, shape.model_dim, warp, kMmaWarps, stages[warp],
        acc, nullptr, nullptr, arena.centered);
  }
  StoreWarpSums<2>(acc, 0.0f, false, sums, nullptr);
  __syncthreads();
  const int channel = threadIdx.x / kMmaRows;
  const int r = threadIdx.x % kMmaRows;
  if (r >= group.count || channel >= tiles[0].valid_rows) return;
  float gate = 0.0f;
  float up = 0.0f;
#pragma unroll
  for (int w = 0; w < kMmaWarps; ++w) {
    gate += sums[w][0][channel][r];
    up += sums[w][1][channel][r];
  }
  const float factor = kNorm ? factors[rows_s[r]] : 1.0f;
  // Rounded before its low part is taken, as the FP32 value it was.
  const float value =
      (shape.gate_softcap == 0.0f && shape.up_softcap == 0.0f)
          ? __fmul_rn(Gelu(gate * factor, shape.gate) * up, factor)
          : ActivateGateUp(gate * factor, up * factor, shape.gate,
                           shape.gate_softcap, shape.up_softcap);
  const __nv_bfloat16 high = __float2bfloat16_rn(value);
  const size_t at =
      static_cast<size_t>(group.pairs[r]) * shape.hidden_dim + o0 + channel;
  hidden_hi[at] = high;
  hidden_lo[at] = __float2bfloat16_rn(value - __bfloat162float(high));
}

// MoeHiddenGroupedKernel<true> computing the pre-expert RMS norm and BF16
// hi/lo split inline instead of reading norm_hi/norm_lo/factors from `partial`.
// Used by multi-wave staged layer-block launches where wave 0's down kernel
// writes `partial` before later waves' hidden kernels run. Uses the same
// __fmul_rn product, SplitPair, and warp/lane sum-of-squares order as
// MoeRouteGroupKernel so outputs are bit-identical.
__global__ void __launch_bounds__(kMmaThreads)
    MoeHiddenGroupedInlineNormKernel(
        const __nv_bfloat16* __restrict__ activation,
        const MoeGroup* __restrict__ groups,
        const float* __restrict__ norm_scale, float norm_eps,
        LiteRtNvidiaMoeArena arena, LiteRtNvidiaMoeShape shape,
        __nv_bfloat16* __restrict__ hidden_hi,
        __nv_bfloat16* __restrict__ hidden_lo) {
  __shared__ MmaStage<2> stages[kMmaWarps];
  __shared__ float sums[kMmaWarps][2][kMmaTile][kMmaRows];
  __shared__ float squares_s[kMmaWarps][kMmaRows];
  __shared__ int32_t rows_s[kMmaRows];
  const MoeGroup group = groups[blockIdx.y];
  if (group.count == 0 || group.expert == kNoExpert) return;
  if (threadIdx.x < kMmaRows) {
    rows_s[threadIdx.x] =
        group.pairs[threadIdx.x < group.count ? threadIdx.x : 0] / shape.top_k;
  }
  __syncthreads();
  const int o0 = blockIdx.x * kMmaTile;
  const WeightTile tiles[2] = {
      ExpertTile(arena.gate, arena.gate_scales, arena.gate_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 group.expert, o0, shape.hidden_dim, shape.model_dim, kMmaTile,
                 4),
      ExpertTile(arena.up, arena.up_scales, arena.up_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 group.expert, o0, shape.hidden_dim, shape.model_dim, kMmaTile,
                 4)};
  float acc[2][4] = {};
  float squares = 0.0f;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int g = lane / 4;
  const int c = lane % 4;
  const int blocks = shape.model_dim / kBlock;
  const __nv_bfloat16* row =
      g < group.count
          ? activation + static_cast<size_t>(rows_s[g]) * shape.model_dim
          : nullptr;
  float row_max[2][2] = {};
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (g + 8 * h < tiles[t].valid_rows) {
        row_max[t][h] = __half2float(
            __ldg(tiles[t].scale_max + (g + 8 * h) * tiles[t].max_stride));
      }
    }
  }
  int b0 = warp * kMmaUnroll;
  uint4 chunk[2][2];
  float scale[2][2];
  if (b0 < blocks) {
    LoadMmaChunk<2, /*kCompact=*/true, /*kBits=*/4>(tiles, row_max, blocks, b0,
                                                    g, c, chunk, scale);
  }
  for (; b0 < blocks; b0 += kMmaWarps * kMmaUnroll) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        stages[warp].chunks[t][h][g][SwizzledBlock(g, c)] = chunk[t][h];
      }
    }
    float scales[kMmaUnroll][2][2];
#pragma unroll
    for (int u = 0; u < kMmaUnroll; ++u) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          scales[u][t][h] =
              __shfl_sync(kFullWarpMask, scale[t][h], (lane & ~3) | u);
        }
      }
    }
    const int next = b0 + kMmaWarps * kMmaUnroll;
    if (next < blocks) {
      LoadMmaChunk<2, /*kCompact=*/true, /*kBits=*/4>(tiles, row_max, blocks,
                                                      next, g, c, chunk, scale);
    }
    __syncwarp();
    uint32_t words[2][2][kMmaUnroll];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = lane % 8;
        LoadMatrixX4(words[t][h],
                     &stages[warp].chunks[t][h][m][SwizzledBlock(m, lane / 8)]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < kMmaUnroll; ++u) {
      const int b = b0 + u;
      if (b >= blocks) break;
      ActivationFragment x = {};
      if (row != nullptr) {
        float2 raw[4];
        float2 norm[4];
        LoadPairs<__nv_bfloat16>(row + b * kBlock + 8 * c, raw);
        LoadPairs<float>(norm_scale + b * kBlock + 8 * c, norm);
        float v[8];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          squares = fmaf(raw[n].x, raw[n].x, squares);
          squares = fmaf(raw[n].y, raw[n].y, squares);
          v[2 * n] = __fmul_rn(raw[n].x, norm[n].x);
          v[2 * n + 1] = __fmul_rn(raw[n].y, norm[n].y);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          SplitPair(v[j], v[j + 4], x.hi[j], x.lo[j]);
        }
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        uint32_t lo[4];
        uint32_t hi[4];
        NibblePairs(words[t][0][u], lo);
        NibblePairs(words[t][1][u], hi);
        const uint32_t a0[4] = {lo[0], hi[0], lo[1], hi[1]};
        const uint32_t a1[4] = {lo[2], hi[2], lo[3], hi[3]};
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        MmaBf16(d, a0, x.hi[0], x.hi[1]);
        MmaBf16(d, a1, x.hi[2], x.hi[3]);
        MmaBf16(d, a0, x.lo[0], x.lo[1]);
        MmaBf16(d, a1, x.lo[2], x.lo[3]);
        acc[t][0] = fmaf(d[0], scales[u][t][0], acc[t][0]);
        acc[t][1] = fmaf(d[1], scales[u][t][0], acc[t][1]);
        acc[t][2] = fmaf(d[2], scales[u][t][1], acc[t][2]);
        acc[t][3] = fmaf(d[3], scales[u][t][1], acc[t][3]);
      }
    }
  }
  StoreWarpSums<2>(acc, squares, /*norm=*/true, sums, squares_s);
  __syncthreads();
  const int channel = threadIdx.x / kMmaRows;
  const int r = threadIdx.x % kMmaRows;
  if (r >= group.count || channel >= tiles[0].valid_rows) return;
  float gate = 0.0f;
  float up = 0.0f;
  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < kMmaWarps; ++w) {
    gate += sums[w][0][channel][r];
    up += sums[w][1][channel][r];
    total_sq += squares_s[w][r];
  }
  const float factor =
      rsqrtf(total_sq / static_cast<float>(shape.model_dim) + norm_eps);
  const float value =
      (shape.gate_softcap == 0.0f && shape.up_softcap == 0.0f)
          ? __fmul_rn(Gelu(gate * factor, shape.gate) * up, factor)
          : ActivateGateUp(gate * factor, up * factor, shape.gate,
                           shape.gate_softcap, shape.up_softcap);
  const __nv_bfloat16 high = __float2bfloat16_rn(value);
  const size_t at =
      static_cast<size_t>(group.pairs[r]) * shape.hidden_dim + o0 + channel;
  hidden_hi[at] = high;
  hidden_lo[at] = __float2bfloat16_rn(value - __bfloat162float(high));
}

// partial[pair][o] = w_pair * (hidden[pair] . down_e[o]) for the pairs of a
// group, on the tensor cores, from the hidden rows as the hidden kernel split
// them. Grid (model_dim / kMmaTile, rows * top_k): block (tile, group slot).
template <int kBits = 4>
__global__ void __launch_bounds__(kMmaThreads)
    MoeDownGroupedKernel(const __nv_bfloat16* __restrict__ hidden_hi,
                         const __nv_bfloat16* __restrict__ hidden_lo,
                         const MoeGroup* __restrict__ groups,
                         const float* __restrict__ top_weights,
                         const float* __restrict__ per_expert_scale,
                         LiteRtNvidiaMoeArena arena, LiteRtNvidiaMoeShape shape,
                         float* __restrict__ partial) {
  __shared__ MmaStage<1> stages[kMmaWarps];
  __shared__ float sums[kMmaWarps][1][kMmaTile][kMmaRows];
  __shared__ int32_t pairs_s[kMmaRows];
  const MoeGroup group = groups[blockIdx.y];
  if (group.count == 0) return;
  const int o0 = blockIdx.x * kMmaTile;
  const int valid = min(kMmaTile, shape.model_dim - o0);
  if (group.expert == kNoExpert) {
    // Every pair in the group gets zero partial (covers both invalid experts
    // and failed streamed pool loads without reading unpopulated weights).
    if (threadIdx.x < valid) {
      for (int r = 0; r < group.count; ++r) {
        partial[static_cast<size_t>(group.pairs[r]) * shape.model_dim + o0 +
                threadIdx.x] = 0.0f;
      }
    }
    return;
  }
  if (threadIdx.x < kMmaRows) {
    pairs_s[threadIdx.x] =
        group.pairs[threadIdx.x < group.count ? threadIdx.x : 0];
  }
  __syncthreads();
  const WeightTile tiles[1] = {ExpertTile(
      arena.down, arena.down_scales, arena.down_scale_max, arena.compact_scales,
      arena.expert_major, shape.experts, group.expert, o0, shape.model_dim,
      shape.hidden_dim, kMmaTile, kBits)};
  const ActivationRows<__nv_bfloat16> act{
      hidden_hi, static_cast<size_t>(shape.hidden_dim), pairs_s, hidden_lo};
  float acc[1][4] = {};
  const int warp = threadIdx.x / kWarpSize;
  AccumulateMma<__nv_bfloat16, 1, /*kCompact=*/true, /*kNorm=*/false,
                /*kPreSplit=*/true, kBits>(
      tiles, act, group.count, shape.hidden_dim, warp, kMmaWarps, stages[warp],
      acc, nullptr, nullptr, arena.centered);
  StoreWarpSums<1>(acc, 0.0f, false, sums, nullptr);
  __syncthreads();
  const int channel = threadIdx.x / kMmaRows;
  const int r = threadIdx.x % kMmaRows;
  if (r >= group.count || channel >= valid) return;
  float value = 0.0f;
#pragma unroll
  for (int w = 0; w < kMmaWarps; ++w) value += sums[w][0][channel][r];
  const int pair = pairs_s[r];
  partial[static_cast<size_t>(pair) * shape.model_dim + o0 + channel] =
      top_weights[pair] * per_expert_scale[group.expert] * value;
}

// Fused decode down projection (`top_k <= 8`): one CTA per (o-tile, row)
// with one warp per slot computes partial sums via explicit `lane`, then sums
// slots `0..top_k-1` in ascending order into `partial[row][o]` (block != null)
// or directly into `output[row][o]` as BF16 (block == null, skipping combine).
template <bool kCompact, int kBits = 4>
__global__ void __launch_bounds__(256)
    MoeDownFusedKernel(const float* __restrict__ hidden,
                       const int32_t* __restrict__ top_indices,
                       const float* __restrict__ top_weights,
                       const float* __restrict__ per_expert_scale,
                       LiteRtNvidiaMoeArena arena, LiteRtNvidiaMoeShape shape,
                       float* __restrict__ partial,
                       __nv_bfloat16* __restrict__ output) {
  __shared__ float slot_partial[8][kTileRows];
  const int w = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int row = blockIdx.y;
  const int o0 = blockIdx.x * kTileRows;
  const int valid = min(kTileRows, shape.model_dim - o0);
  const int pair = row * shape.top_k + w;
  const int expert = top_indices[pair];
  if (expert >= 0 && expert < shape.experts) {
    const ActivationRows<float> act{
        hidden + static_cast<size_t>(pair) * shape.hidden_dim,
        static_cast<size_t>(shape.hidden_dim), nullptr};
    float acc[1][kTileRows] = {};
    AccumulateTileWithTid<float, 1, kWarpSize, kTileRows, kCompact,
                          /*kDependentLaunch=*/false, kBits>(
        ExpertTile(arena.down, arena.down_scales, arena.down_scale_max,
                   arena.compact_scales, arena.expert_major, shape.experts,
                   expert, o0, shape.model_dim, shape.hidden_dim, kTileRows,
                   kBits),
        act, shape.hidden_dim, lane, acc, /*norm_scale=*/nullptr,
        /*squares=*/nullptr, arena.centered);
    ReduceTileWithTid<1, kWarpSize>(acc, /*warp_sums=*/nullptr, lane);
    if (lane == 0) {
      const float weight = top_weights[pair] * per_expert_scale[expert];
#pragma unroll
      for (int i = 0; i < kTileRows; ++i) {
        slot_partial[w][i] = i < valid ? weight * acc[0][i] : 0.0f;
      }
    }
  } else if (lane == 0) {
#pragma unroll
    for (int i = 0; i < kTileRows; ++i) {
      slot_partial[w][i] = 0.0f;
    }
  }
  __syncthreads();
  if (threadIdx.x < valid) {
    const int i = threadIdx.x;
    float m = 0.0f;
    for (int j = 0; j < shape.top_k; ++j) {
      m += slot_partial[j][i];
    }
    const size_t at = static_cast<size_t>(row) * shape.model_dim + o0 + i;
    if (output != nullptr) {
      output[at] = __float2bfloat16_rn(m);
    } else {
      partial[at] = m;
    }
  }
}

// The routed slots a warp of MoeDownFusedSlotsKernel takes, and the output
// channels a block of it.
constexpr int kDownSlotsPerWarp = 2;
constexpr int kDownSlotRows = 4;

// The fused decode down projection of hidden dims of up to 16 input blocks,
// with two routed slots a warp: a slot takes half a warp's lanes, a lane one
// input block of the slot's expert, a CTA kDownSlotRows output channels. A
// slot's sums are the lanes' added pairwise, the lanes of the upper half
// first, as MoeDownFusedKernel's warp adds them: the first of that kernel's
// five additions is missing, which there adds lanes without a block (+0.0f),
// so only the sign of a zero sum can differ, and the row's sum, which starts
// at +0.0f, takes either zero the same. The slots' sums are then added in
// ascending order, as that kernel adds them. With an odd top_k the last
// warp's upper half has no slot and reads no routing.
//
// The launches' grids have one layer, so blockIdx.z is 0: it is the mask of
// no bits that ties the rows of a block's walk to each other
// (AccumulateDownBlock). The kernel must not test it: a compiler that knows
// it to be zero folds the tie away.
template <bool kCompact, int kBits>
__global__ void __launch_bounds__(4 * kWarpSize, 4)
    MoeDownFusedSlotsKernel(const float* __restrict__ hidden,
                            const int32_t* __restrict__ top_indices,
                            const float* __restrict__ top_weights,
                            const float* __restrict__ per_expert_scale,
                            LiteRtNvidiaMoeArena arena,
                            LiteRtNvidiaMoeShape shape,
                            float* __restrict__ partial,
                            __nv_bfloat16* __restrict__ output) {
  constexpr int kRows = kDownSlotRows;
  constexpr int kSlots = kDownSlotsPerWarp;
  constexpr int kLanes = kWarpSize / kSlots;
  __shared__ float slot_partial[8][kRows];
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int sub = lane % kLanes;
  const int slot = warp * kSlots + lane / kLanes;
  const int row = blockIdx.y;
  const int o0 = blockIdx.x * kRows;
  const int valid = min(kRows, shape.model_dim - o0);
  const int blocks = shape.hidden_dim / kBlock;
  const bool has_slot = slot < shape.top_k;
  const int pair = row * shape.top_k + slot;
  const int expert = has_slot ? top_indices[pair] : -1;
  const bool routed = expert >= 0 && expert < shape.experts;
  float acc[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) acc[i] = 0.0f;
  if (routed && sub < blocks) {
    AccumulateDownBlock<kRows, kCompact, kBits>(
        ExpertTile(arena.down, arena.down_scales, arena.down_scale_max,
                   arena.compact_scales, arena.expert_major, shape.experts,
                   expert, o0, shape.model_dim, shape.hidden_dim, kRows, kBits),
        hidden + static_cast<size_t>(pair) * shape.hidden_dim + sub * kBlock,
        sub, arena.centered, /*no_bits=*/blockIdx.z, acc);
  }
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      acc[i] += __shfl_down_sync(kFullWarpMask, acc[i], offset);
    }
  }
  if (sub == 0 && has_slot) {
    const float weight =
        routed ? top_weights[pair] * per_expert_scale[expert] : 0.0f;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      slot_partial[slot][i] = routed && i < valid ? weight * acc[i] : 0.0f;
    }
  }
  __syncthreads();
  if (threadIdx.x < valid) {
    const int i = threadIdx.x;
    float m = 0.0f;
    for (int j = 0; j < shape.top_k; ++j) {
      m += slot_partial[j][i];
    }
    const size_t at = static_cast<size_t>(row) * shape.model_dim + o0 + i;
    if (output != nullptr) {
      output[at] = __float2bfloat16_rn(m);
    } else {
      partial[at] = m;
    }
  }
}

// The arguments of the fused down projection's kernels.
struct MoeDownArguments {
  const float* hidden;
  const int32_t* top_indices;
  const float* top_weights;
  const float* per_expert_scale;
  LiteRtNvidiaMoeArena arena;
  LiteRtNvidiaMoeShape shape;
  float* partial;
  __nv_bfloat16* output;
};

// A launch of MoeDownFusedSlotsKernel over the rows of `a.shape`: a block per
// kDownSlotRows output channels and row, a warp per two slots. These are the
// only grids the kernel runs on, and they have one layer: the kernel takes
// blockIdx.z for a zero that the compiler cannot fold.
template <bool kCompact, int kBits>
void LaunchMoeDownSlots(const MoeDownArguments& a, cudaStream_t stream) {
  const dim3 grid((a.shape.model_dim + kDownSlotRows - 1) / kDownSlotRows,
                  a.shape.rows);
  const int warps = (a.shape.top_k >> 1) + (a.shape.top_k & 1);
  MoeDownFusedSlotsKernel<kCompact, kBits>
      <<<grid, warps * kWarpSize, 0, stream>>>(
          a.hidden, a.top_indices, a.top_weights, a.per_expert_scale, a.arena,
          a.shape, a.partial, a.output);
}

// The fused decode down projection of rows of at most 8 slots, on
// MoeDownFusedSlotsKernel where a slot's input blocks fit half a warp's lanes
// (hidden dims of up to 16 blocks). There the kernel was measured ahead of
// MoeDownFusedKernel (RTX 4090, the launches of a replayed graph over experts
// out of the L2: 1.27x to 1.38x). False, with nothing launched, for the
// hidden dims of more input blocks, which MoeDownFusedKernel keeps: a kernel
// of this walk with a slot a warp was ahead of it at 22 input blocks on an
// RTX 4090 and behind it on an RTX 5090.
bool TryLaunchMoeDownSlots(const MoeDownArguments& a, cudaStream_t stream) {
  if (a.shape.hidden_dim / kBlock > kWarpSize / kDownSlotsPerWarp) return false;
  if (a.arena.weight_bits == 2) {
    LaunchMoeDownSlots<true, 2>(a, stream);
  } else if (a.arena.compact_scales != 0) {
    LaunchMoeDownSlots<true, 4>(a, stream);
  } else {
    LaunchMoeDownSlots<false, 4>(a, stream);
  }
  return true;
}

// Decode: grid (model_dim / kTileRows, rows * top_k). partial[pair][o] =
// w_pair * (hidden[pair] . down_e[o]) for the pair's expert e, so every
// routed expert's tiles run in parallel; MoeCombineKernel sums the pairs.
template <int Threads, bool kCompact, int kBits = 4>
__global__ void __launch_bounds__(Threads)
    MoeDownKernel(const float* __restrict__ hidden,
                  const int32_t* __restrict__ top_indices,
                  const float* __restrict__ top_weights,
                  const float* __restrict__ per_expert_scale,
                  LiteRtNvidiaMoeArena arena, LiteRtNvidiaMoeShape shape,
                  float* __restrict__ partial) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float warp_sums[kTileRows * kWarps];
  const int pair = blockIdx.y;
  const int o0 = blockIdx.x * kTileRows;
  const int expert = top_indices[pair];
  float* dst = partial + static_cast<size_t>(pair) * shape.model_dim + o0;
  const int valid = min(kTileRows, shape.model_dim - o0);
  if (expert < 0 || expert >= shape.experts) {
    if (threadIdx.x == 0) {
      for (int i = 0; i < valid; ++i) dst[i] = 0.0f;
    }
    return;
  }
  const ActivationRows<float> act{
      hidden + static_cast<size_t>(pair) * shape.hidden_dim,
      static_cast<size_t>(shape.hidden_dim), nullptr};
  float acc[1][kTileRows] = {};
  AccumulateTile<float, 1, Threads, kTileRows, kCompact,
                 /*kDependentLaunch=*/false, kBits>(
      ExpertTile(arena.down, arena.down_scales, arena.down_scale_max,
                 arena.compact_scales, arena.expert_major, shape.experts,
                 expert, o0, shape.model_dim, shape.hidden_dim, kTileRows,
                 kBits),
      act, shape.hidden_dim, acc, /*norm_scale=*/nullptr, /*squares=*/nullptr,
      arena.centered);
  ReduceTile<1, Threads>(acc, warp_sums);
  if (threadIdx.x == 0) {
    const float weight = top_weights[pair] * per_expert_scale[expert];
#pragma unroll
    for (int i = 0; i < kTileRows; ++i) {
      if (i < valid) dst[i] = weight * acc[0][i];
    }
  }
}

// The layer block's epilogue, one block per row (model_dim <= kBlockMaxDim):
//   dense' = rms(dense) * dense_post, moe' = rms(moe) * moe_post,
//   out = (x + rms(dense' + moe') * sum_post) * multiplier,
// moe being the row's expert partials summed (decode) or pre-summed in
// `partial`
// (`kPreSummed`), or its gathered down rows times their weights (prefill,
// `kGather`).
constexpr int kBlockThreads = 1024;
constexpr int kBlockMaxDim = 4096;

__device__ __forceinline__ float BlockSum(float value, float* scratch) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(kFullWarpMask, value, offset);
  }
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  __syncthreads();  // the previous sum's reads of scratch are done
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  float total = lane < kBlockThreads / kWarpSize ? scratch[lane] : 0.0f;
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    total += __shfl_xor_sync(kFullWarpMask, total, offset);
  }
  return total;
}

__device__ __forceinline__ void BlockSum2(float a, float b,
                                          float (*scratch)[kWarpSize],
                                          float* out_a, float* out_b) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    a += __shfl_xor_sync(kFullWarpMask, a, offset);
    b += __shfl_xor_sync(kFullWarpMask, b, offset);
  }
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  if (lane == 0) {
    scratch[0][warp] = a;
    scratch[1][warp] = b;
  }
  __syncthreads();
  float total_a = lane < kBlockThreads / kWarpSize ? scratch[0][lane] : 0.0f;
  float total_b = lane < kBlockThreads / kWarpSize ? scratch[1][lane] : 0.0f;
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    total_a += __shfl_xor_sync(kFullWarpMask, total_a, offset);
    total_b += __shfl_xor_sync(kFullWarpMask, total_b, offset);
  }
  *out_a = total_a;
  *out_b = total_b;
}

template <bool kGather, bool kPreSummed = false, bool kDualSum = false>
__global__ void __launch_bounds__(kBlockThreads)
    MoeBlockCombineKernel(const __nv_bfloat16* __restrict__ x,
                          const float* __restrict__ partial,
                          const __nv_bfloat16* __restrict__ down,
                          const int32_t* __restrict__ pair_row,
                          const int32_t* __restrict__ top_indices,
                          const float* __restrict__ top_weights,
                          const float* __restrict__ per_expert_scale,
                          const __nv_bfloat16* __restrict__ dense,
                          const float* __restrict__ dense_post,
                          const float* __restrict__ moe_post,
                          const float* __restrict__ sum_post, float eps,
                          float multiplier, int top_k, int experts,
                          int model_dim, __nv_bfloat16* __restrict__ output) {
  constexpr int kPerThread = kBlockMaxDim / kBlockThreads;
  __shared__ float scratch[2][kWarpSize];
  const int row = blockIdx.x;
  const size_t base = static_cast<size_t>(row) * model_dim;
  float xv[kPerThread], dv[kPerThread], mv[kPerThread];
  float dense_sq = 0.0f;
  float moe_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int o = threadIdx.x + i * kBlockThreads;
    xv[i] = dv[i] = mv[i] = 0.0f;
    if (o >= model_dim) continue;
    xv[i] = __bfloat162float(x[base + o]);
    dv[i] = __bfloat162float(dense[base + o]);
    float m = 0.0f;
    if constexpr (kPreSummed) {
      m = partial[base + o];
    } else {
      for (int j = 0; j < top_k; ++j) {
        const int pair = row * top_k + j;
        if constexpr (kGather) {
          const int expert = top_indices[pair];
          if (expert < 0 || expert >= experts) continue;
          m = fmaf(
              top_weights[pair] * per_expert_scale[expert],
              __bfloat162float(
                  down[static_cast<size_t>(pair_row[pair]) * model_dim + o]),
              m);
        } else {
          m += partial[static_cast<size_t>(pair) * model_dim + o];
        }
      }
    }
    mv[i] = m;
    dense_sq = fmaf(dv[i], dv[i], dense_sq);
    moe_sq = fmaf(mv[i], mv[i], moe_sq);
  }
  const float inv_dim = 1.0f / static_cast<float>(model_dim);
  float dense_total = 0.0f;
  float moe_total = 0.0f;
  if constexpr (kDualSum) {
    BlockSum2(dense_sq, moe_sq, scratch, &dense_total, &moe_total);
  } else {
    dense_total = BlockSum(dense_sq, scratch[0]);
    moe_total = BlockSum(moe_sq, scratch[0]);
  }
  const float dense_factor = rsqrtf(dense_total * inv_dim + eps);
  const float moe_factor = rsqrtf(moe_total * inv_dim + eps);
  float cv[kPerThread];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int o = threadIdx.x + i * kBlockThreads;
    cv[i] = 0.0f;
    if (o >= model_dim) continue;
    cv[i] =
        dv[i] * dense_factor * dense_post[o] + mv[i] * moe_factor * moe_post[o];
    sum_sq = fmaf(cv[i], cv[i], sum_sq);
  }
  const float sum_factor = rsqrtf(BlockSum(sum_sq, scratch[0]) * inv_dim + eps);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int o = threadIdx.x + i * kBlockThreads;
    if (o >= model_dim) continue;
    output[base + o] = __float2bfloat16_rn(
        (xv[i] + cv[i] * sum_factor * sum_post[o]) * multiplier);
  }
}

// What LaunchMoe needs to end a layer block instead of a plain combine.
struct BlockEpilogue {
  const LiteRtNvidiaMoeBlockParams* params;
  const __nv_bfloat16* x;
  const __nv_bfloat16* dense_out;
  float eps;
};

template <bool kGather, bool kPreSummed = false, bool kDualSum = false>
cudaError_t LaunchBlockEpilogue(
    const LiteRtNvidiaMoeShape& shape, const BlockEpilogue& block,
    const float* partial, const __nv_bfloat16* down, const int32_t* pair_row,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, __nv_bfloat16* output, cudaStream_t stream) {
  // The dense side has to be in before the epilogue reads it.
  cudaError_t status = cudaStreamWaitEvent(stream, block.params->join, 0);
  if (status != cudaSuccess) return status;
  MoeBlockCombineKernel<kGather, kPreSummed, kDualSum>
      <<<shape.rows, kBlockThreads, 0, stream>>>(
          block.x, partial, down, pair_row, top_indices, top_weights,
          per_expert_scale, block.dense_out, block.params->dense_post_scale,
          block.params->moe_post_scale, block.params->sum_post_scale, block.eps,
          block.params->residual_multiplier, shape.top_k, shape.experts,
          shape.model_dim, output);
  return cudaPeekAtLastError();
}

// Decode: out[r][o] = sum_j partial[r * top_k + j][o], as BF16.
__global__ void MoeCombineKernel(const float* __restrict__ partial, int top_k,
                                 int model_dim,
                                 __nv_bfloat16* __restrict__ output) {
  const int row = blockIdx.y;
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= model_dim) return;
  const float* src = partial + static_cast<size_t>(row) * top_k * model_dim + o;
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    sum += src[static_cast<size_t>(j) * model_dim];
  }
  output[static_cast<size_t>(row) * model_dim + o] = __float2bfloat16_rn(sum);
}

// The rows of some output channels of a projection from the model's order
// to their places in an expert-major one (LiteRtNvidiaLaunchMoeExpertRows),
// a thread per 16 bytes.
__global__ void MoeExpertRowsKernel(const uint4* __restrict__ model_rows,
                                    uint4* __restrict__ expert_rows,
                                    int first_channel, int experts,
                                    int expert_channels, int row_words,
                                    size_t words) {
  const size_t word =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (word >= words) return;
  const size_t row = word / row_words;
  const size_t channel = first_channel + row / experts;
  const size_t expert = row % experts;
  expert_rows[(expert * expert_channels + channel) * row_words +
              word % row_words] = model_rows[word];
}

// Prefill routing: the (row, slot) pairs grouped by expert.
//   counts[e]      pairs routed to e
//   offsets[e]     exclusive prefix sum of counts (offsets[experts] = total)
//   pairs[offsets[e] + i]  the i-th pair of e, as row * top_k + slot
__global__ void MoeCountKernel(const int32_t* __restrict__ top_indices,
                               int pairs, int experts,
                               int32_t* __restrict__ counts) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= pairs) return;
  const int expert = top_indices[pair];
  if (expert >= 0 && expert < experts) atomicAdd(counts + expert, 1);
}

__global__ void __launch_bounds__(kMaxExperts)
    MoeScanKernel(const int32_t* __restrict__ counts, int experts,
                  int32_t* __restrict__ offsets,
                  int32_t* __restrict__ cursors) {
  __shared__ int32_t partial[kMaxExperts];
  const int e = threadIdx.x;
  partial[e] = e < experts ? counts[e] : 0;
  __syncthreads();
  // Hillis-Steele inclusive scan over kMaxExperts entries.
  for (int stride = 1; stride < kMaxExperts; stride *= 2) {
    const int32_t add = e >= stride ? partial[e - stride] : 0;
    __syncthreads();
    partial[e] += add;
    __syncthreads();
  }
  if (e < experts) {
    const int32_t exclusive = partial[e] - counts[e];
    offsets[e] = exclusive;
    cursors[e] = exclusive;
  }
  if (e == 0) offsets[experts] = partial[kMaxExperts - 1];
}

__global__ void MoeFillKernel(const int32_t* __restrict__ top_indices,
                              int pairs, int experts,
                              int32_t* __restrict__ cursors,
                              int32_t* __restrict__ grouped) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= pairs) return;
  const int expert = top_indices[pair];
  if (expert < 0 || expert >= experts) return;
  grouped[atomicAdd(cursors + expert, 1)] = pair;
}

// Prefill groups the routed pairs by expert into tiles of kTile rows (64 for
// device-resident weights, 128 for host-memory weights or when row gating is
// disabled) for the tensor-core GEMM (subbyte_gemm.h): expert e owns
// ceil(count_e / kTile) tiles, its pairs' rows first and zero rows after.
// Tiles past the last expert's are unused. Device-side counts decide the
// tiling, so the launches cover the largest possible tiling and the unused
// tiles exit at once.
constexpr int kGemmTile = 128;

__device__ __forceinline__ int TilesOf(int count, int tile_shift) {
  const int tile_rows = 1 << tile_shift;
  return (count + tile_rows - 1) >> tile_shift;
}

// tile_offsets[e] = tiles of the experts before e; tile_offsets[experts] =
// the tiles in use.
__global__ void __launch_bounds__(kMaxExperts)
    MoeTileScanKernel(const int32_t* __restrict__ counts, int experts,
                      int tile_shift, int32_t* __restrict__ tile_offsets) {
  __shared__ int32_t partial[kMaxExperts];
  const int e = threadIdx.x;
  const int tiles = e < experts ? TilesOf(counts[e], tile_shift) : 0;
  partial[e] = tiles;
  __syncthreads();
  for (int stride = 1; stride < kMaxExperts; stride *= 2) {
    const int32_t add = e >= stride ? partial[e - stride] : 0;
    __syncthreads();
    partial[e] += add;
    __syncthreads();
  }
  if (e < experts) tile_offsets[e] = partial[e] - tiles;
  if (e == 0) tile_offsets[experts] = partial[kMaxExperts - 1];
}

// grid (experts + 1): block e fills expert e's tiles; the last block marks
// the unused tiles.
//   tile_experts[t]   the expert of tile t, or -1
//   row_source[r]     the token of padded row r, -1 for a zero row, -2 unused
//                     (also the rows of a GEMM block with none of the
//                     expert's rows, which the GEMMs skip)
//   row_self[r]       r for a row in use, -2 otherwise (the hidden pre-pass)
//   pair_row[pair]    the padded row of a routed pair
// With `compact` the GEMMs' outputs are held by pair, not by padded row:
//   row_self[r]       the pair of padded row r, -1 for a zero row, -2 unused
//   pair_row[pair]    pair (where the epilogue finds the pair's output)
__global__ void MoeTileFillKernel(
    const int32_t* __restrict__ counts, const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ grouped,
    const int32_t* __restrict__ tile_offsets, int experts, int top_k,
    int max_tiles, int tile_shift, int compact,
    int32_t* __restrict__ tile_experts, int32_t* __restrict__ row_source,
    int32_t* __restrict__ row_self, int32_t* __restrict__ pair_row) {
  const int tile_rows = 1 << tile_shift;
  const int e = blockIdx.x;
  if (e == experts) {
    const int used = tile_offsets[experts];
    for (int t = used + threadIdx.x; t < max_tiles; t += blockDim.x) {
      tile_experts[t] = -1;
      const int base = t << tile_shift;
      for (int i = 0; i < tile_rows; ++i) {
        row_source[base + i] = -2;
        row_self[base + i] = -2;
      }
    }
    return;
  }
  const int count = counts[e];
  const int first_tile = tile_offsets[e];
  const int tiles = TilesOf(count, tile_shift);
  for (int t = threadIdx.x; t < tiles; t += blockDim.x) {
    tile_experts[first_tile + t] = e;
  }
  const int first_row = first_tile << tile_shift;
  const int total_rows = tiles << tile_shift;
  for (int i = threadIdx.x; i < total_rows; i += blockDim.x) {
    const int row = first_row + i;
    if (i < count) {
      const int pair = grouped[offsets[e] + i];
      row_source[row] = pair / top_k;
      pair_row[pair] = compact != 0 ? pair : row;
      row_self[row] = compact != 0 ? pair : row;
    } else if (i / kLiteRtNvidiaGroupedGemmBlockRows *
                   kLiteRtNvidiaGroupedGemmBlockRows <
               count) {
      row_source[row] = -1;
      row_self[row] = compact != 0 ? -1 : row;
    } else {
      row_source[row] = -2;
      row_self[row] = -2;
    }
  }
}

// The most routed pairs MoeRouteTileKernel takes: its one block walks them,
// 64 a thread.
constexpr int kFusedRouteMaxPairs = 65536;

// The prefill's routing tables from one block of kMaxExperts threads, in
// place of a memset and MoeCountKernel, MoeScanKernel, MoeFillKernel,
// MoeTileScanKernel and MoeTileFillKernel: tile_experts, row_source, row_self
// and pair_row as MoeTileFillKernel documents them and as those kernels
// leave them, to the order of an expert's pairs within its rows, which is the
// order of atomic increments there as here and which no output depends on
// (a row of a GEMM is its own accumulation). counts, offsets, cursors,
// grouped and tile_offsets keep their places in the workspace, unwritten.
//
// Thread e is expert e. (1) The experts' pair counts, by atomic increments in
// shared memory. (2) The inclusive scan of the experts' tiles: by shuffles
// within a warp, then the totals of the warps before. (3) Every pair to the
// next row of its expert. (4) Every other row of the tiling to its mark: a
// row finds its tile's expert by a binary search of the scan and is a zero
// row (up to the end of the last block of
// kLiteRtNvidiaGroupedGemmBlockRows rows that holds a pair) or unused, as
// are the rows of the tiles past the last expert's; a tile's first row writes
// the tile's expert. (3) and (4) write disjoint rows.
__global__ void __launch_bounds__(kMaxExperts)
    MoeRouteTileKernel(const int32_t* __restrict__ top_indices, int pairs,
                       int experts, int top_k, int max_tiles, int tile_shift,
                       int compact, int32_t* __restrict__ tile_experts,
                       int32_t* __restrict__ row_source,
                       int32_t* __restrict__ row_self,
                       int32_t* __restrict__ pair_row) {
  static_assert(kMaxExperts == kWarpSize * kWarpSize,
                "a warp of warp totals; the search halves 1024 entries");
  __shared__ int count_s[kMaxExperts];
  __shared__ int tile_end_s[kMaxExperts];
  __shared__ int cursor_s[kMaxExperts];
  __shared__ int warp_total_s[kWarpSize];
  const int thread = threadIdx.x;
  const int lane = thread % kWarpSize;
  const int warp = thread / kWarpSize;
  // (1)
  count_s[thread] = 0;
  __syncthreads();
  for (int pair = thread; pair < pairs; pair += kMaxExperts) {
    const int expert = top_indices[pair];
    if (expert >= 0 && expert < experts) atomicAdd(&count_s[expert], 1);
  }
  __syncthreads();
  // (2)
  const int tiles = thread < experts ? TilesOf(count_s[thread], tile_shift) : 0;
  int tile_end = tiles;
#pragma unroll
  for (int offset = 1; offset < kWarpSize; offset *= 2) {
    const int before = __shfl_up_sync(kFullWarpMask, tile_end, offset);
    if (lane >= offset) tile_end += before;
  }
  if (lane == kWarpSize - 1) warp_total_s[warp] = tile_end;
  __syncthreads();
  for (int w = 0; w < warp; ++w) tile_end += warp_total_s[w];
  tile_end_s[thread] = tile_end;
  cursor_s[thread] = (tile_end - tiles) << tile_shift;
  __syncthreads();
  const int used = tile_end_s[kMaxExperts - 1];
  // (3)
  for (int pair = thread; pair < pairs; pair += kMaxExperts) {
    const int expert = top_indices[pair];
    if (expert < 0 || expert >= experts) continue;
    const int row = atomicAdd(&cursor_s[expert], 1);
    row_source[row] = pair / top_k;
    row_self[row] = compact != 0 ? pair : row;
    pair_row[pair] = compact != 0 ? pair : row;
  }
  // (4)
  const int tile_rows = 1 << tile_shift;
  const int padded = max_tiles << tile_shift;
  for (int row = thread; row < padded; row += kMaxExperts) {
    const int tile = row >> tile_shift;
    const bool first_of_tile = (row & (tile_rows - 1)) == 0;
    if (tile >= used) {
      row_source[row] = -2;
      row_self[row] = -2;
      if (first_of_tile) tile_experts[tile] = -1;
      continue;
    }
    // The first expert whose tiles end past the tile: the experts before it
    // end at or before it (tile < used, so there is one).
    int expert = 0;
#pragma unroll
    for (int step = kMaxExperts / 2; step > 0; step /= 2) {
      if (tile_end_s[expert + step - 1] <= tile) expert += step;
    }
    const int count = count_s[expert];
    const int i =
        row - ((tile_end_s[expert] - TilesOf(count, tile_shift)) << tile_shift);
    if (first_of_tile) tile_experts[tile] = expert;
    if (i < count) continue;  // a pair's row
    if (i / kLiteRtNvidiaGroupedGemmBlockRows *
            kLiteRtNvidiaGroupedGemmBlockRows <
        count) {
      row_source[row] = -1;
      row_self[row] = compact != 0 ? -1 : row;
    } else {
      row_source[row] = -2;
      row_self[row] = -2;
    }
  }
}

// out[r][o] = sum_j top_weights[r][j] * per_expert_scale[e_j] *
// down[pair_row[r * top_k + j]][o], as BF16.
__global__ void MoeGatherCombineKernel(
    const __nv_bfloat16* __restrict__ down,
    const int32_t* __restrict__ pair_row,
    const int32_t* __restrict__ top_indices,
    const float* __restrict__ top_weights,
    const float* __restrict__ per_expert_scale, int top_k, int experts,
    int model_dim, __nv_bfloat16* __restrict__ output) {
  const int row = blockIdx.y;
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= model_dim) return;
  float sum = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const int pair = row * top_k + j;
    const int expert = top_indices[pair];
    if (expert < 0 || expert >= experts) continue;
    const float weight = top_weights[pair] * per_expert_scale[expert];
    sum = fmaf(weight,
               __bfloat162float(
                   down[static_cast<size_t>(pair_row[pair]) * model_dim + o]),
               sum);
  }
  output[static_cast<size_t>(row) * model_dim + o] = __float2bfloat16_rn(sum);
}

// MoeGatherCombineKernel a token a block (grid (rows)) and eight columns a
// thread. The block's first top_k threads stage the token's slots once: the
// slot's weight times its expert's scale, rounded as that kernel's product,
// and its row of `down`, or -1 for a pair of no expert. A thread then takes
// eight columns of each slot's row in one 16-byte load and stores its eight
// sums in one: each sum starts at 0.0f and takes the slots in ascending order
// by fmaf, so the bits are that kernel's from an eighth of the blocks and
// loads. `down` and `output` are aligned to 16 bytes, which the launch
// checks; their rows then are (model_dim is a multiple of 32).
constexpr int kCombineVecThreads = 256;

__global__ void __launch_bounds__(kCombineVecThreads)
    MoeGatherCombineVecKernel(const __nv_bfloat16* __restrict__ down,
                              const int32_t* __restrict__ pair_row,
                              const int32_t* __restrict__ top_indices,
                              const float* __restrict__ top_weights,
                              const float* __restrict__ per_expert_scale,
                              int top_k, int experts, int model_dim,
                              __nv_bfloat16* __restrict__ output) {
  __shared__ float weight_s[kMaxTopK];
  __shared__ int32_t row_s[kMaxTopK];
  const int row = blockIdx.x;
  if (threadIdx.x < top_k) {
    const int pair = row * top_k + threadIdx.x;
    const int expert = top_indices[pair];
    const bool routed = expert >= 0 && expert < experts;
    weight_s[threadIdx.x] =
        routed ? __fmul_rn(top_weights[pair], per_expert_scale[expert]) : 0.0f;
    row_s[threadIdx.x] = routed ? pair_row[pair] : -1;
  }
  __syncthreads();
  __nv_bfloat16* out = output + static_cast<size_t>(row) * model_dim;
  for (int o = 8 * threadIdx.x; o < model_dim; o += 8 * kCombineVecThreads) {
    float sums[8] = {};
    for (int j = 0; j < top_k; ++j) {
      const int source = row_s[j];
      if (source < 0) continue;
      const float weight = weight_s[j];
      float2 pairs[4];
      LoadPairs<__nv_bfloat16>(
          down + static_cast<size_t>(source) * model_dim + o, pairs);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        sums[2 * n] = fmaf(weight, pairs[n].x, sums[2 * n]);
        sums[2 * n + 1] = fmaf(weight, pairs[n].y, sums[2 * n + 1]);
      }
    }
    uint32_t words[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const uint32_t low =
          __bfloat16_as_ushort(__float2bfloat16_rn(sums[2 * n]));
      const uint32_t high =
          __bfloat16_as_ushort(__float2bfloat16_rn(sums[2 * n + 1]));
      words[n] = low | (high << 16);
    }
    *reinterpret_cast<uint4*>(out + o) =
        make_uint4(words[0], words[1], words[2], words[3]);
  }
}

// The most padded rows a tiling can take: every pair plus up to kGemmTile - 1
// padding rows per expert, in whole tiles.
int MaxPaddedRows(const LiteRtNvidiaMoeShape& shape) {
  const int64_t pairs = static_cast<int64_t>(shape.rows) * shape.top_k;
  const int64_t tiles = (pairs + kGemmTile - 1) / kGemmTile + shape.experts;
  return static_cast<int>(tiles * kGemmTile);
}

// A prefill launch's tiling of the routed pairs, and how it routes them.
struct PrefillPlan {
  // log2 of the rows of an expert's tile: 6 for device-resident weights with
  // row gating, 7 otherwise (kGemmTile).
  int tile_shift = 7;
  // The tiles the launches cover: the largest tiling.
  int max_tiles = 0;
  // MoeRouteTileKernel instead of the memset and the five routing kernels.
  bool fused_route = false;
};

PrefillPlan PlanPrefill(const LiteRtNvidiaMoeShape& shape,
                        const LiteRtNvidiaMoeArena& arena) {
  PrefillPlan plan;
  const int pairs = shape.rows * shape.top_k;
  const bool tile_64 = arena.host_memory == 0 && PrefillRowGatingEnabled();
  const int tile_rows = tile_64 ? kLiteRtNvidiaGroupedGemmBlockRows : kGemmTile;
  int raw_tiles = (pairs + tile_rows - 1) / tile_rows + shape.experts;
  if (tile_64 && (raw_tiles & 1)) {
    ++raw_tiles;  // keeps padded a multiple of kGemmTile (128) for Supports()
  }
  plan.tile_shift = tile_64 ? 6 : 7;
  plan.max_tiles = raw_tiles;
  plan.fused_route =
      MoePrefillFusedRouteEnabled() && pairs <= kFusedRouteMaxPairs;
  return plan;
}

// Whether the prefill's combine takes MoeGatherCombineVecKernel: its 16-byte
// loads of `down` and stores to `output` are aligned.
bool VectorCombines(const void* down, const void* output) {
  const uintptr_t addresses = reinterpret_cast<uintptr_t>(down) |
                              reinterpret_cast<uintptr_t>(output);
  return MoeCombineVectorEnabled() && addresses % 16 == 0;
}

size_t RoundUp256(size_t bytes) { return (bytes + 255) / 256 * 256; }

struct MoeWorkspace {
  // Routing done in the launch (LiteRtNvidiaLaunchMoeInt4BlockFused).
  size_t top_indices = 0;  // i32 [rows * top_k]
  size_t top_weights = 0;  // f32 [rows * top_k]
  size_t logits = 0;       // bf16 [rows, experts]
  size_t router_gemm = 0;  // the router GEMM's workspace (prefill)
  // Decode.
  size_t hidden = 0;   // f32 [rows * top_k, hidden_dim]
  size_t partial = 0;  // f32 [rows * top_k, model_dim]
  // Prefill: the routing tables, then the GEMM buffers over the padded rows
  // P = MaxPaddedRows. The down GEMM's output reuses the scaled activations.
  // With the shape's unique_rows the buffers hold no padded rows: the scaled
  // activations are the tokens' (in whole tiles of 128), the GEMMs' outputs
  // and the scaled hidden rows the routed pairs'.
  size_t counts = 0;        // i32 [experts]
  size_t offsets = 0;       // i32 [experts + 1]
  size_t cursors = 0;       // i32 [experts]
  size_t grouped = 0;       // i32 [rows * top_k]
  size_t tile_offsets = 0;  // i32 [experts + 1]
  size_t tile_experts = 0;  // i32 [max(P / 128, max_tiles_64)]
  size_t row_source = 0;    // i32 [P]
  size_t row_self = 0;      // i32 [P]
  size_t pair_row = 0;      // i32 [rows * top_k]
  size_t row_scale = 0;     // f32 [P]
  size_t scaled_x = 0;     // f16 [P, model_dim]; later bf16 down [P, model_dim]
  size_t gemm_hidden = 0;  // bf16 [P, hidden_dim]
  size_t scaled_hidden = 0;  // f16 [P, hidden_dim]
  // unique_rows:           // f32 [pairs]; f16 [tokens in tiles, model_dim],
  //                        // later bf16 down [pairs, model_dim]; bf16 [pairs,
  //                        // hidden_dim]; f16 [pairs in tiles, hidden_dim]
  // A layer block's dense feed-forward (dense_hidden > 0).
  size_t dense_hidden = 0;  // bf16 [rows, dense_hidden]
  size_t dense_out = 0;     // bf16 [rows, model_dim]
  size_t dense_gemm = 0;    // the dense GEMMs' workspace (prefill)
  size_t total = 0;
};

// The expert pieces first, in the same places with or without the dense
// feed-forward's, which follow.
MoeWorkspace LayoutWorkspace(const LiteRtNvidiaMoeShape& shape,
                             int dense_hidden, int dense_gate);

MoeWorkspace LayoutWorkspace(const LiteRtNvidiaMoeShape& shape) {
  return LayoutWorkspace(shape, 0, 0);
}

MoeWorkspace LayoutWorkspace(const LiteRtNvidiaMoeShape& shape,
                             int dense_hidden, int dense_gate) {
  MoeWorkspace w;
  const size_t pairs = static_cast<size_t>(shape.rows) * shape.top_k;
  auto take = [&w](size_t bytes) {
    const size_t at = w.total;
    w.total += RoundUp256(bytes);
    return at;
  };
  auto take_dense = [&] {
    if (dense_hidden <= 0) return;
    w.dense_hidden =
        take(static_cast<size_t>(shape.rows) * dense_hidden * sizeof(uint16_t));
    w.dense_out = take(static_cast<size_t>(shape.rows) * shape.model_dim *
                       sizeof(uint16_t));
    if (shape.rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
      const LiteRtNvidiaGemmShape gate_shape = {shape.rows, shape.model_dim,
                                                dense_hidden, dense_gate, 32};
      const LiteRtNvidiaGemmShape down_shape = {shape.rows, dense_hidden,
                                                shape.model_dim,
                                                kLiteRtNvidiaGemmGateNone, 32};
      w.dense_gemm =
          take(std::max(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&gate_shape),
                        LiteRtNvidiaSubbyteGemmWorkspaceBytes(&down_shape)));
    }
  };
  w.top_indices = take(pairs * sizeof(int32_t));
  w.top_weights = take(pairs * sizeof(float));
  w.logits =
      take(static_cast<size_t>(shape.rows) * shape.experts * sizeof(uint16_t));
  if (shape.rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
    const LiteRtNvidiaGemmShape router = {shape.rows, shape.model_dim,
                                          shape.experts,
                                          kLiteRtNvidiaGemmGateNone, 32};
    w.router_gemm = take(LiteRtNvidiaSubbyteGemmWorkspaceBytes(&router));
  }
  if (shape.rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    w.hidden = take(pairs * shape.hidden_dim * sizeof(float));
    w.partial = take(pairs * shape.model_dim * sizeof(float));
    take_dense();
    return w;
  }
  const size_t padded = static_cast<size_t>(MaxPaddedRows(shape));
  const size_t max_tiles_64 = ((pairs + kLiteRtNvidiaGroupedGemmBlockRows - 1) /
                                   kLiteRtNvidiaGroupedGemmBlockRows +
                               static_cast<size_t>(shape.experts) + 1) /
                              2 * 2;
  w.counts = take(static_cast<size_t>(shape.experts) * sizeof(int32_t));
  w.offsets = take(static_cast<size_t>(shape.experts + 1) * sizeof(int32_t));
  w.cursors = take(static_cast<size_t>(shape.experts) * sizeof(int32_t));
  w.grouped = take(pairs * sizeof(int32_t));
  w.tile_offsets =
      take(static_cast<size_t>(shape.experts + 1) * sizeof(int32_t));
  w.tile_experts =
      take(std::max(padded / kGemmTile, max_tiles_64) * sizeof(int32_t));
  w.row_source = take(padded * sizeof(int32_t));
  w.row_self = take(padded * sizeof(int32_t));
  w.pair_row = take(pairs * sizeof(int32_t));
  if (shape.unique_rows != 0) {
    // The pre-pass lays rows out in whole tiles of kGemmTile.
    const auto in_tiles = [](size_t rows) {
      return (rows + kGemmTile - 1) / kGemmTile * kGemmTile;
    };
    w.row_scale = take(pairs * sizeof(float));
    w.scaled_x =
        take(std::max(in_tiles(static_cast<size_t>(shape.rows)), pairs) *
             shape.model_dim * sizeof(uint16_t));
    w.gemm_hidden = take(pairs * shape.hidden_dim * sizeof(uint16_t));
    w.scaled_hidden =
        take(in_tiles(pairs) * shape.hidden_dim * sizeof(uint16_t));
    take_dense();
    return w;
  }
  w.row_scale = take(padded * sizeof(float));
  w.scaled_x = take(padded * shape.model_dim * sizeof(uint16_t));
  w.gemm_hidden = take(padded * shape.hidden_dim * sizeof(uint16_t));
  w.scaled_hidden = take(padded * shape.hidden_dim * sizeof(uint16_t));
  take_dense();
  return w;
}

// Whether the launch groups the rows by expert: the arena asks for it and
// holds compact scales, the rows are a verify step's, and the groups fit
// where the logits were.
bool GroupsRows(const LiteRtNvidiaMoeShape& shape,
                const LiteRtNvidiaMoeArena& arena) {
  return arena.group_rows != 0 && arena.compact_scales != 0 &&
         arena.hidden_rot_q2 == nullptr && shape.rows >= 2 &&
         shape.rows <= kLiteRtNvidiaInt4BlockGemvMaxRows &&
         static_cast<size_t>(shape.rows) * shape.top_k * sizeof(MoeGroup) <=
             RoundUp256(static_cast<size_t>(shape.rows) * shape.experts *
                        sizeof(uint16_t));
}

// Whether the arena's experts are INT4 (LiteRtNvidiaMoeArena::weight_bits).
bool Int4Experts(const LiteRtNvidiaMoeArena& arena) {
  return (arena.weight_bits == 0 || arena.weight_bits == 4) &&
         arena.centered == 0;
}

// Whether a launch takes the arena's weight codes: INT4, or INT2 crumbs with
// compact scales in device memory, with neither a fused norm (`normed`) nor a
// layer block (`block`).
bool WeightCodesValid(const LiteRtNvidiaMoeArena& arena, bool normed,
                      bool block) {
  if (arena.weight_bits != 2) return Int4Experts(arena);
  return (arena.centered == 0 || arena.centered == 1) &&
         arena.compact_scales != 0 && arena.host_memory == 0 && !normed &&
         !block;
}

// The threads of a decode hidden block, a thread per input block of 32 dims
// where they reach: a warp up to 32 input blocks, and above that as
// LaunchMoeChecked says.
int MoeHiddenThreads(int model_dim) {
  const int blocks = model_dim / kBlock;
  if (blocks <= kWarpSize) return kWarpSize;
  if (MoeTwoWarpTierEnabled() && blocks <= 2 * kWarpSize) return 2 * kWarpSize;
  if (blocks <= 3 * kWarpSize) return 3 * kWarpSize;
  return 4 * kWarpSize;
}

// The hidden kernel of a decode launch that does not group its rows by
// expert (LaunchMoe<Threads>).
struct DecodeHiddenPlan {
  // MoeHiddenSinglePassKernel over a routing of its own launch: splitting
  // route selection from a 4-row-tiled single-pass hidden kernel eliminates
  // a second norm_scale/RMS pass when a norm is fused; without one it adds a
  // serial launch and doubles hidden waves.
  bool single_pass = false;
  // Otherwise MoeHiddenDualKernel with this many tiles a block, or with 0
  // the two-pass MoeHiddenKernel. INT2 experts take the dual kernel unless
  // LITERT_NVIDIA_MOE_INT2_DUAL is off; INT4 experts where no norm is fused
  // and LITERT_NVIDIA_MOE_INT4_DUAL allows the tier.
  int dual_sub_tiles = 0;
};

template <int Threads>
DecodeHiddenPlan PlanDecodeHidden(const LiteRtNvidiaMoeShape& shape,
                                  const LiteRtNvidiaMoeArena& arena,
                                  bool normed) {
  DecodeHiddenPlan plan;
  plan.single_pass = MoeDecodeOptEnabled() && normed &&
                     shape.top_k * shape.hidden_dim >= 2048 &&
                     shape.hidden_dim % kSinglePassTileRows == 0;
  if (plan.single_pass) return plan;
  if (arena.weight_bits == 2) {
    if (MoeInt2DualEnabled()) {
      plan.dual_sub_tiles = DualSubTiles<Threads, true, 2>(shape);
    }
    return plan;
  }
  const int32_t mode = MoeInt4DualMode();
  if (normed || mode == 0 || (mode == 1 && Threads > 2 * kWarpSize)) {
    return plan;
  }
  plan.dual_sub_tiles = arena.compact_scales != 0
                            ? DualSubTiles<Threads, true, 4>(shape)
                            : DualSubTiles<Threads, false, 4>(shape);
  return plan;
}

template <int Threads>
cudaError_t LaunchMoe(const LiteRtNvidiaMoeShape& shape,
                      const LiteRtNvidiaMoeArena& arena,
                      const __nv_bfloat16* activation,
                      const int32_t* top_indices, const float* top_weights,
                      const float* per_expert_scale, const float* norm_scale,
                      float norm_eps, char* workspace, __nv_bfloat16* output,
                      cudaStream_t stream, const BlockEpilogue* block = nullptr,
                      const void* logits = nullptr, int renormalize = 1,
                      int logits_offset = 0, int logits_stride = 0,
                      int select_bf16_prob = 0, int logits_fp32 = 0) {
  const MoeWorkspace w = LayoutWorkspace(shape);
  float* hidden = reinterpret_cast<float*>(workspace + w.hidden);
  const int hidden_tiles = (shape.hidden_dim + kTileRows - 1) / kTileRows;
  const int model_tiles = (shape.model_dim + kTileRows - 1) / kTileRows;
  // The down projection's input is the short hidden dim.
  constexpr int kDownThreads = 32;
  if (shape.rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    float* partial = reinterpret_cast<float*>(workspace + w.partial);
    const dim3 hidden_grid(hidden_tiles, shape.rows * shape.top_k);
    const dim3 down_grid(model_tiles, shape.rows * shape.top_k);
    auto* route_indices = reinterpret_cast<int32_t*>(workspace + w.top_indices);
    auto* route_weights = reinterpret_cast<float*>(workspace + w.top_weights);
    const int effective_stride =
        logits_stride > 0 ? logits_stride : shape.experts;
    const bool moe_opt = MoeDecodeOptEnabled();
    cudaError_t status;
    bool down_fused_wrote_output = false;
    bool block_pre_summed = false;
    if (GroupsRows(shape, arena)) {
      // An expert's tile rows are read once for the rows that route to it.
      // The prologue routes the rows (fused launches: from the logits, which
      // the groups then replace) and splits the normed ones.
      auto* groups = reinterpret_cast<MoeGroup*>(workspace + w.logits);
      const int pairs = shape.rows * shape.top_k;
      auto* norm_hi = reinterpret_cast<__nv_bfloat16*>(partial);
      __nv_bfloat16* norm_lo =
          norm_hi + static_cast<size_t>(shape.rows) * shape.model_dim;
      auto* factors = reinterpret_cast<float*>(
          norm_lo + static_cast<size_t>(shape.rows) * shape.model_dim);
      auto* hidden_hi = reinterpret_cast<__nv_bfloat16*>(hidden);
      __nv_bfloat16* hidden_lo =
          hidden_hi + static_cast<size_t>(pairs) * shape.hidden_dim;
      const int prologue_blocks = norm_scale != nullptr ? 1 + shape.rows : 1;
      LaunchRouteGroupKernel(
          prologue_blocks, logits, logits_fp32, renormalize, logits_offset,
          effective_stride, select_bf16_prob, route_indices, route_weights,
          top_indices, activation, norm_scale, norm_eps, shape, groups, norm_hi,
          norm_lo, factors, moe_opt ? 1 : 0, stream);
      const dim3 hidden_mma_grid((shape.hidden_dim + kMmaTile - 1) / kMmaTile,
                                 pairs);
      const dim3 down_mma_grid((shape.model_dim + kMmaTile - 1) / kMmaTile,
                               pairs);
      if (arena.weight_bits == 2) {
        MoeHiddenGroupedKernel<false, 2>
            <<<hidden_mma_grid, kMmaThreads, 0, stream>>>(
                activation, groups, nullptr, nullptr, nullptr, arena, shape,
                hidden_hi, hidden_lo);
        MoeDownGroupedKernel<2><<<down_mma_grid, kMmaThreads, 0, stream>>>(
            hidden_hi, hidden_lo, groups, top_weights, per_expert_scale, arena,
            shape, partial);
      } else {
        if (norm_scale != nullptr) {
          MoeHiddenGroupedKernel<true>
              <<<hidden_mma_grid, kMmaThreads, 0, stream>>>(
                  activation, groups, norm_hi, norm_lo, factors, arena, shape,
                  hidden_hi, hidden_lo);
        } else {
          MoeHiddenGroupedKernel<false>
              <<<hidden_mma_grid, kMmaThreads, 0, stream>>>(
                  activation, groups, nullptr, nullptr, nullptr, arena, shape,
                  hidden_hi, hidden_lo);
        }
        MoeDownGroupedKernel<4><<<down_mma_grid, kMmaThreads, 0, stream>>>(
            hidden_hi, hidden_lo, groups, top_weights, per_expert_scale, arena,
            shape, partial);
      }
      status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;
    } else {
      const void* hidden_logits = logits;
      const DecodeHiddenPlan plan =
          PlanDecodeHidden<Threads>(shape, arena, norm_scale != nullptr);
      if (logits != nullptr && plan.single_pass) {
        // Callers passing logits != nullptr also pass top_indices ==
        // route_indices and top_weights == route_weights.
        LaunchRouteSelectKernel(logits, logits_fp32, shape.rows, shape.experts,
                                shape.top_k, renormalize, logits_offset,
                                effective_stride, select_bf16_prob,
                                route_indices, route_weights, stream);
        status = cudaPeekAtLastError();
        if (status != cudaSuccess) return status;
        hidden_logits = nullptr;
      }
      if (plan.single_pass) {
        const dim3 single_grid(shape.hidden_dim / kSinglePassTileRows,
                               shape.rows * shape.top_k);
        if (arena.compact_scales != 0) {
          MoeHiddenSinglePassKernel<Threads, true>
              <<<single_grid, Threads, 0, stream>>>(activation, top_indices,
                                                    norm_scale, norm_eps, arena,
                                                    shape, hidden);
        } else {
          MoeHiddenSinglePassKernel<Threads, false>
              <<<single_grid, Threads, 0, stream>>>(activation, top_indices,
                                                    norm_scale, norm_eps, arena,
                                                    shape, hidden);
        }
      } else if (plan.dual_sub_tiles > 0) {
        const int sub_tiles = plan.dual_sub_tiles;
        const dim3 dual_grid(
            (shape.hidden_dim / kDualTileRows + sub_tiles - 1) / sub_tiles,
            shape.rows * shape.top_k);
        if (arena.weight_bits == 2) {
          MoeHiddenDualKernel<Threads, true, 2>
              <<<dual_grid, Threads, 0, stream>>>(
                  activation, top_indices, hidden_logits, logits_fp32,
                  renormalize, logits_offset, effective_stride,
                  select_bf16_prob, route_indices, route_weights, arena, shape,
                  hidden, sub_tiles);
        } else if (arena.compact_scales != 0) {
          MoeHiddenDualKernel<Threads, true, 4>
              <<<dual_grid, Threads, 0, stream>>>(
                  activation, top_indices, hidden_logits, logits_fp32,
                  renormalize, logits_offset, effective_stride,
                  select_bf16_prob, route_indices, route_weights, arena, shape,
                  hidden, sub_tiles);
        } else {
          MoeHiddenDualKernel<Threads, false, 4>
              <<<dual_grid, Threads, 0, stream>>>(
                  activation, top_indices, hidden_logits, logits_fp32,
                  renormalize, logits_offset, effective_stride,
                  select_bf16_prob, route_indices, route_weights, arena, shape,
                  hidden, sub_tiles);
        }
      } else if (arena.weight_bits == 2) {
        MoeHiddenKernel<Threads, true, 2><<<hidden_grid, Threads, 0, stream>>>(
            activation, top_indices, hidden_logits, logits_fp32, renormalize,
            logits_offset, effective_stride, select_bf16_prob, route_indices,
            route_weights, norm_scale, norm_eps, arena, shape, hidden);
      } else if (arena.compact_scales != 0) {
        MoeHiddenKernel<Threads, true><<<hidden_grid, Threads, 0, stream>>>(
            activation, top_indices, hidden_logits, logits_fp32, renormalize,
            logits_offset, effective_stride, select_bf16_prob, route_indices,
            route_weights, norm_scale, norm_eps, arena, shape, hidden);
      } else {
        MoeHiddenKernel<Threads, false><<<hidden_grid, Threads, 0, stream>>>(
            activation, top_indices, hidden_logits, logits_fp32, renormalize,
            logits_offset, effective_stride, select_bf16_prob, route_indices,
            route_weights, norm_scale, norm_eps, arena, shape, hidden);
      }
      status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;
      if (arena.hidden_rot_q2 != nullptr) {
        status = LiteRtNvidiaLaunchMoeHiddenRotation(
            hidden, kLiteRtNvidiaMoeHiddenFp32, shape.rows * shape.top_k,
            shape.hidden_dim, arena.hidden_rot_d, arena.hidden_rot_q2,
            arena.hidden_rot_q1, stream);
        if (status != cudaSuccess) return status;
      }
      if (moe_opt && shape.top_k <= 8) {
        const dim3 fused_down_grid(model_tiles, shape.rows);
        const int fused_threads = shape.top_k * kWarpSize;
        float* down_partial = block != nullptr ? partial : nullptr;
        __nv_bfloat16* down_output = block == nullptr ? output : nullptr;
        if (!TryLaunchMoeDownSlots(
                {hidden, top_indices, top_weights, per_expert_scale, arena,
                 shape, down_partial, down_output},
                stream)) {
          if (arena.weight_bits == 2) {
            MoeDownFusedKernel<true, 2>
                <<<fused_down_grid, fused_threads, 0, stream>>>(
                    hidden, top_indices, top_weights, per_expert_scale, arena,
                    shape, down_partial, down_output);
          } else if (arena.compact_scales != 0) {
            MoeDownFusedKernel<true>
                <<<fused_down_grid, fused_threads, 0, stream>>>(
                    hidden, top_indices, top_weights, per_expert_scale, arena,
                    shape, down_partial, down_output);
          } else {
            MoeDownFusedKernel<false>
                <<<fused_down_grid, fused_threads, 0, stream>>>(
                    hidden, top_indices, top_weights, per_expert_scale, arena,
                    shape, down_partial, down_output);
          }
        }
        down_fused_wrote_output = block == nullptr;
        block_pre_summed = block != nullptr;
      } else if (arena.weight_bits == 2) {
        MoeDownKernel<kDownThreads, true, 2>
            <<<down_grid, kDownThreads, 0, stream>>>(
                hidden, top_indices, top_weights, per_expert_scale, arena,
                shape, partial);
      } else if (arena.compact_scales != 0) {
        MoeDownKernel<kDownThreads, true>
            <<<down_grid, kDownThreads, 0, stream>>>(
                hidden, top_indices, top_weights, per_expert_scale, arena,
                shape, partial);
      } else {
        MoeDownKernel<kDownThreads, false>
            <<<down_grid, kDownThreads, 0, stream>>>(
                hidden, top_indices, top_weights, per_expert_scale, arena,
                shape, partial);
      }
      status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;
    }
    if (block != nullptr) {
      if (block_pre_summed) {
        return LaunchBlockEpilogue<false, /*kPreSummed=*/true,
                                   /*kDualSum=*/true>(
            shape, *block, partial, nullptr, nullptr, top_indices, top_weights,
            per_expert_scale, output, stream);
      }
      if (moe_opt) {
        return LaunchBlockEpilogue<false, /*kPreSummed=*/false,
                                   /*kDualSum=*/true>(
            shape, *block, partial, nullptr, nullptr, top_indices, top_weights,
            per_expert_scale, output, stream);
      }
      return LaunchBlockEpilogue<false>(shape, *block, partial, nullptr,
                                        nullptr, top_indices, top_weights,
                                        per_expert_scale, output, stream);
    }
    if (down_fused_wrote_output) return cudaSuccess;
    constexpr int kCombineThreads = 256;
    MoeCombineKernel<<<dim3((shape.model_dim + kCombineThreads - 1) /
                                kCombineThreads,
                            shape.rows),
                       kCombineThreads, 0, stream>>>(partial, shape.top_k,
                                                     shape.model_dim, output);
    return cudaPeekAtLastError();
  }
  const int pairs = shape.rows * shape.top_k;
  const PrefillPlan prefill = PlanPrefill(shape, arena);
  const int tile_shift = prefill.tile_shift;
  const int tile_rows = 1 << tile_shift;
  const int max_tiles = prefill.max_tiles;
  const int padded = max_tiles * tile_rows;
  int32_t* counts = reinterpret_cast<int32_t*>(workspace + w.counts);
  int32_t* offsets = reinterpret_cast<int32_t*>(workspace + w.offsets);
  int32_t* cursors = reinterpret_cast<int32_t*>(workspace + w.cursors);
  int32_t* grouped = reinterpret_cast<int32_t*>(workspace + w.grouped);
  int32_t* tile_offsets =
      reinterpret_cast<int32_t*>(workspace + w.tile_offsets);
  int32_t* tile_experts =
      reinterpret_cast<int32_t*>(workspace + w.tile_experts);
  int32_t* row_source = reinterpret_cast<int32_t*>(workspace + w.row_source);
  int32_t* row_self = reinterpret_cast<int32_t*>(workspace + w.row_self);
  int32_t* pair_row = reinterpret_cast<int32_t*>(workspace + w.pair_row);
  float* row_scale = reinterpret_cast<float*>(workspace + w.row_scale);
  void* scaled_x = workspace + w.scaled_x;
  auto* gemm_hidden =
      reinterpret_cast<__nv_bfloat16*>(workspace + w.gemm_hidden);
  void* scaled_hidden = workspace + w.scaled_hidden;
  auto* down = reinterpret_cast<__nv_bfloat16*>(scaled_x);  // after GEMM 1
  // With shape.unique_rows nothing is held by padded row but the routing
  // tables: each token's row is normed and scaled once and the gate and up
  // GEMM gathers it for each expert the token routes to; that GEMM's output,
  // the scaled hidden rows and the down GEMM's output are the routed pairs'
  // (the GEMMs gather their rows and store only the rows of pairs,
  // LiteRtNvidiaGroupedGemmWeights::gather_rows and row_target), where the
  // epilogue reads them in order. Otherwise the rows are gathered ahead of
  // the GEMMs: each token's normed and scaled once per routed expert and
  // written, with the zero rows that pad the experts' blocks, where the GEMM
  // reads them back, and every buffer holds the padded rows. The same bytes
  // reach the same products either way, so the output is the same bit for
  // bit.
  const bool unique_rows = shape.unique_rows != 0;
  cudaError_t status = cudaSuccess;
  if (prefill.fused_route) {
    // The routing tables from one kernel.
    MoeRouteTileKernel<<<1, kMaxExperts, 0, stream>>>(
        top_indices, pairs, shape.experts, shape.top_k, max_tiles, tile_shift,
        unique_rows ? 1 : 0, tile_experts, row_source, row_self, pair_row);
  } else {
    status =
        cudaMemsetAsync(counts, 0, shape.experts * sizeof(int32_t), stream);
    if (status != cudaSuccess) return status;
    constexpr int kRouteThreads = 256;
    const int route_blocks = (pairs + kRouteThreads - 1) / kRouteThreads;
    MoeCountKernel<<<route_blocks, kRouteThreads, 0, stream>>>(
        top_indices, pairs, shape.experts, counts);
    MoeScanKernel<<<1, kMaxExperts, 0, stream>>>(counts, shape.experts,
                                                 offsets, cursors);
    MoeFillKernel<<<route_blocks, kRouteThreads, 0, stream>>>(
        top_indices, pairs, shape.experts, cursors, grouped);
    MoeTileScanKernel<<<1, kMaxExperts, 0, stream>>>(counts, shape.experts,
                                                     tile_shift, tile_offsets);
    MoeTileFillKernel<<<shape.experts + 1, tile_rows, 0, stream>>>(
        counts, offsets, grouped, tile_offsets, shape.experts, shape.top_k,
        max_tiles, tile_shift, unique_rows ? 1 : 0, tile_experts, row_source,
        row_self, pair_row);
  }
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;
  // Gate and up as one gated GEMM over the gathered, scaled (and normed)
  // rows.
  status = unique_rows
               ? LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                     activation, shape.rows, shape.model_dim, norm_scale,
                     norm_eps, 1.0f, row_scale, scaled_x, stream)
               : LiteRtNvidiaLaunchGemmScaleRowsNormed(
                     activation, row_source, padded, shape.model_dim,
                     norm_scale, norm_eps, 1.0f, row_scale, scaled_x, stream);
  if (status != cudaSuccess) return status;
  // The rows from a channel of an expert to its next channel, and from an
  // expert to the next: the model's order interleaves the experts.
  const uint64_t channel_rows = arena.expert_major != 0 ? 1 : shape.experts;
  const uint64_t gate_expert_rows =
      arena.expert_major != 0 ? shape.hidden_dim : 1;
  const uint64_t down_expert_rows =
      arena.expert_major != 0 ? shape.model_dim : 1;
  const uint64_t weight_bits = arena.weight_bits == 2 ? 2 : 4;
  const uint64_t model_row_bytes =
      static_cast<uint64_t>(shape.model_dim) * weight_bits / 8;
  const uint64_t model_scales = static_cast<uint64_t>(shape.model_dim) / kBlock;
  const LiteRtNvidiaGroupedGemmWeights gate_up = {
      arena.gate,
      arena.up,
      arena.gate_scales,
      arena.up_scales,
      model_row_bytes * channel_rows,
      model_scales * channel_rows,
      model_row_bytes * gate_expert_rows,
      model_scales * gate_expert_rows,
      tile_experts,
      arena.gate_scale_max,
      arena.up_scale_max,
      channel_rows,
      gate_expert_rows,
      arena.compact_scales,
      row_source,
      arena.host_memory,
      unique_rows ? 1 : 0,
      unique_rows ? row_self : nullptr,
      tile_rows,
      arena.weight_bits,
      arena.centered,
      shape.gate_softcap,
      shape.up_softcap};
  const LiteRtNvidiaGemmShape gate_shape = {padded, shape.model_dim,
                                            shape.hidden_dim, shape.gate, 32};
  status = LiteRtNvidiaLaunchBf16Int4GroupedGemm(
      &gate_shape, &gate_up, scaled_x, row_scale, gemm_hidden, stream);
  if (status != cudaSuccess) return status;
  // The pairs' rows rotated through both stages and scaled for the down GEMM
  // by one launch, which leaves in row_scale and scaled_hidden the bits of
  // the rotation in place followed by the scaling below, and gemm_hidden as
  // it was (nothing else reads it). It declines (cudaErrorNotSupported, with
  // nothing launched) the shapes, alignments and switches it does not take:
  // the two launches then run.
  bool hidden_scaled = false;
  if (unique_rows && arena.hidden_rot_q2 != nullptr &&
      arena.hidden_rot_q1 != nullptr && MoeRotationScaleFusedEnabled()) {
    status = LiteRtNvidiaLaunchMoeHiddenRotationScaled(
        gemm_hidden, pairs, shape.hidden_dim, arena.hidden_rot_d,
        arena.hidden_rot_q2, arena.hidden_rot_q1, row_scale, scaled_hidden,
        stream);
    if (status == cudaSuccess) {
      hidden_scaled = true;
    } else if (status != cudaErrorNotSupported) {
      return status;
    }
  }
  if (!hidden_scaled) {
    if (arena.hidden_rot_q2 != nullptr) {
      status = LiteRtNvidiaLaunchMoeHiddenRotation(
          gemm_hidden, kLiteRtNvidiaMoeHiddenBf16,
          unique_rows ? pairs : padded, shape.hidden_dim, arena.hidden_rot_d,
          arena.hidden_rot_q2, arena.hidden_rot_q1, stream);
      if (status != cudaSuccess) return status;
    }
    // The down projection over the hidden rows (zero rows stay zero): the
    // pairs' rows, each scaled where the GEMM gathers it by its pair (a pair
    // without an expert has no hidden row: what its place holds is scaled
    // and never gathered), or the padded rows.
    status = unique_rows ? LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                               gemm_hidden, pairs, shape.hidden_dim, nullptr,
                               0.0f, 1.0f, row_scale, scaled_hidden, stream)
                         : LiteRtNvidiaLaunchGemmScaleRows(
                               gemm_hidden, row_self, padded, shape.hidden_dim,
                               row_scale, scaled_hidden, stream);
    if (status != cudaSuccess) return status;
  }
  const uint64_t hidden_row_bytes =
      static_cast<uint64_t>(shape.hidden_dim) * weight_bits / 8;
  const uint64_t hidden_scales =
      static_cast<uint64_t>(shape.hidden_dim) / kBlock;
  const LiteRtNvidiaGroupedGemmWeights down_weights = {
      arena.down,
      nullptr,
      arena.down_scales,
      nullptr,
      hidden_row_bytes * channel_rows,
      hidden_scales * channel_rows,
      hidden_row_bytes * down_expert_rows,
      hidden_scales * down_expert_rows,
      tile_experts,
      arena.down_scale_max,
      nullptr,
      channel_rows,
      down_expert_rows,
      arena.compact_scales,
      unique_rows ? row_self : row_source,
      arena.host_memory,
      unique_rows ? 1 : 0,
      unique_rows ? row_self : nullptr,
      tile_rows,
      arena.weight_bits,
      arena.centered};
  const LiteRtNvidiaGemmShape down_shape = {
      padded, shape.hidden_dim, shape.model_dim, kLiteRtNvidiaGemmGateNone, 32};
  status = LiteRtNvidiaLaunchBf16Int4GroupedGemm(
      &down_shape, &down_weights, scaled_hidden, row_scale, down, stream);
  if (status != cudaSuccess) return status;
  if (block != nullptr) {
    return LaunchBlockEpilogue<true>(shape, *block, nullptr, down, pair_row,
                                     top_indices, top_weights, per_expert_scale,
                                     output, stream);
  }
  if (VectorCombines(down, output)) {
    MoeGatherCombineVecKernel<<<shape.rows, kCombineVecThreads, 0, stream>>>(
        down, pair_row, top_indices, top_weights, per_expert_scale,
        shape.top_k, shape.experts, shape.model_dim, output);
    return cudaPeekAtLastError();
  }
  constexpr int kCombineThreads = 256;
  MoeGatherCombineKernel<<<dim3((shape.model_dim + kCombineThreads - 1) /
                                    kCombineThreads,
                                shape.rows),
                           kCombineThreads, 0, stream>>>(
      down, pair_row, top_indices, top_weights, per_expert_scale, shape.top_k,
      shape.experts, shape.model_dim, output);
  return cudaPeekAtLastError();
}

// --- Staged decode: a host-resident arena's routed experts in device slots ---
//
// A decode step routes top_k of an arena's experts, and an arena that did not
// fit the device lies in mapped host memory, where every weight a kernel reads
// crosses the bus. A stage is a small arena in device memory for `slots`
// experts, expert-major (LiteRtNvidiaMoeStage): a launch plans which slot
// holds each routed expert (MoeStagePlanKernel), copies the experts no slot
// holds from the source arena in 16-byte words (MoeStageGatherKernel), and
// runs the ordinary decode launch over the stage with the slots as its
// experts. The kernels of that launch only ever read device memory, so the
// source may hold what they do not read from host memory (INT2 codes).
//
// The stage's buffer starts with this header, kStageHeaderBytes of it, then
// holds the pieces of LayoutStage. What a slot holds outlives a launch (a
// sticky stage skips the copy of an expert routed again); no output depends
// on it, a slot's bytes being the source's whichever launch copied them.
constexpr size_t kStageHeaderBytes = 4096;
constexpr int kStagePieces = 9;
constexpr int kStageThreads = 256;
constexpr int kStageWordsPerThread = 4;
constexpr int kStageBlockWords = kStageThreads * kStageWordsPerThread;

struct StageHeader {
  uint64_t epoch;      // plans since the buffer was zero-filled
  uint64_t copy_mask;  // bit s: the last plan asks for slot s to be copied
  uint64_t hits;       // routed pairs whose expert a slot held
  uint64_t copies;     // slots copied
  uint64_t age[kLiteRtNvidiaMoeStageMaxSlots];  // epoch of a slot's last use
  int32_t tag[kLiteRtNvidiaMoeStageMaxSlots];   // its expert + 1; 0: empty
  // The last plan's row: its pairs' slots (-1: a pair of no expert) and the
  // slots' experts' scales, the launch's top_indices and per_expert_scale.
  float slot_scale[kLiteRtNvidiaMoeStageMaxSlots];
  int32_t slot_of[kMaxTopK];
  // The row's routing from its logits (the logits launch).
  int32_t route_index[kMaxTopK];
  float route_weight[kMaxTopK];
  // Dynamic pool streaming (§7): host pool slot for each stage slot to gather.
  int32_t pool_slot_of[kLiteRtNvidiaMoeStageMaxSlots];
};
static_assert(std::is_standard_layout_v<StageHeader> &&
                  std::is_trivially_copyable_v<StageHeader>,
              "zero bytes are an empty stage");
static_assert(sizeof(StageHeader) <= kStageHeaderBytes,
              "the header fits its place in the buffer");
static_assert(kLiteRtNvidiaMoeStageMaxSlots <= 64,
              "copy_mask holds a bit a slot");
static_assert(offsetof(StageHeader, copies) ==
                  offsetof(StageHeader, hits) + sizeof(uint64_t),
              "LiteRtNvidiaMoeStageCounters reads both at once");

// One of an expert's pieces (its gate, up and down weights, their scales,
// and with compact scales their maxima): where the source arena holds it and
// where the stage does.
struct StagePiece {
  const uint8_t* source;  // the arena's piece
  uint64_t dest;          // bytes from the buffer to the piece of slot 0
  uint64_t expert_bytes;  // of an expert's rows of the piece; 0: no piece
  uint32_t first_word;    // the piece's first of an expert's 16-byte words
  uint32_t row_bytes;     // of one of its rows
  // Nonzero: the source's words are read 16 bytes at a time, their addresses
  // being aligned to 16 bytes and a word lying within a row. Otherwise byte
  // by byte.
  uint32_t wordwise;
  uint32_t unused;
};

struct StagePieces {
  StagePiece piece[kStagePieces];
  uint32_t words;        // 16-byte words of an expert, over its pieces
  int32_t experts;       // of the source arena
  int32_t expert_major;  // the source's row order
  int32_t unused;
};

// Thread 0 plans a row's slots: `indices` are its top_k experts. A pair of no
// expert gets no slot. A pair whose expert a slot holds (tag) takes that
// slot, all of them before any slot is given away, so that no expert of the
// row is evicted for another. Every other expert takes the slot used longest
// ago that the row does not use (the lowest such slot among equals; an empty
// slot was never used), which is then to be copied; an expert the row routes
// twice finds the slot just taken. A stage that is not sticky forgets what
// its slots hold first, so every slot the row uses is copied.
__global__ void __launch_bounds__(kWarpSize)
    MoeStagePlanKernel(const int32_t* indices, const float* per_expert_scale,
                       int top_k, int experts, int slots, int sticky,
                       StageHeader* header) {
  if (threadIdx.x != 0) return;
  const uint64_t epoch = header->epoch + 1;
  header->epoch = epoch;
  uint64_t hits = header->hits;
  uint64_t copies = header->copies;
  uint64_t copy_mask = 0;
  if (sticky == 0) {
    for (int s = 0; s < slots; ++s) header->tag[s] = 0;
  }
  for (int j = 0; j < top_k; ++j) {
    const int expert = indices[j];
    int slot = -1;
    if (expert >= 0 && expert < experts) {
      for (int s = 0; s < slots; ++s) {
        if (header->tag[s] == expert + 1) slot = s;
      }
    }
    if (slot >= 0) header->age[slot] = epoch;
    header->slot_of[j] = slot;
  }
  for (int j = 0; j < top_k; ++j) {
    const int expert = indices[j];
    if (expert < 0 || expert >= experts) continue;
    int slot = header->slot_of[j];
    if (slot < 0) {
      for (int s = 0; s < slots; ++s) {
        if (header->tag[s] == expert + 1) slot = s;
      }
    }
    if (slot >= 0) {
      ++hits;
    } else {
      uint64_t least = ~0ULL;
      for (int s = 0; s < slots; ++s) {
        if (header->age[s] != epoch && header->age[s] < least) {
          least = header->age[s];
          slot = s;
        }
      }
      // top_k <= slots (the launch checks): the row's other experts leave a
      // slot. Without one the pair is dropped rather than a slot overwritten.
      if (slot < 0) continue;
      header->tag[slot] = expert + 1;
      copy_mask |= 1ULL << slot;
      ++copies;
    }
    header->age[slot] = epoch;
    header->slot_of[j] = slot;
    header->slot_scale[slot] = per_expert_scale[expert];
  }
  header->copy_mask = copy_mask;
  header->hits = hits;
  header->copies = copies;
}

__device__ __forceinline__ uint64_t ShflXorU64(uint64_t value, int offset) {
  const uint32_t lo =
      __shfl_xor_sync(kFullWarpMask, static_cast<uint32_t>(value), offset);
  const uint32_t hi = __shfl_xor_sync(
      kFullWarpMask, static_cast<uint32_t>(value >> 32), offset);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

// One-warp multi-item stage plan step matching LiteRtNvidiaMoeStagePlanReference
// for every input: hits before evictions, duplicate experts share one slot,
// victims in least (age, slot) order with age != epoch.
__device__ __forceinline__ void StagePlanStep(
    const int32_t* item_expert, int32_t* item_slot, int count,
    const float* per_expert_scale, int experts, int slots, int sticky,
    StageHeader* header) {
  static_assert(kLiteRtNvidiaMoeStageMaxSlots == 2 * kWarpSize,
                "each warp lane holds two stage slots");
  const int lane = threadIdx.x;
  const int s0 = lane;
  const int s1 = lane + kWarpSize;
  const uint64_t epoch = header->epoch + 1;
  uint64_t hits = header->hits;
  uint64_t copies = header->copies;
  uint64_t copy_mask = 0;
  int32_t tag0 = (sticky != 0 && s0 < slots) ? header->tag[s0] : 0;
  int32_t tag1 = (sticky != 0 && s1 < slots) ? header->tag[s1] : 0;
  uint64_t age0 = s0 < slots ? header->age[s0] : 0;
  uint64_t age1 = s1 < slots ? header->age[s1] : 0;

  // Pass A: preserve all hits before evicting any slot.
  for (int i = 0; i < count; ++i) {
    const int expert = item_expert[i];
    int slot = -1;
    if (expert >= 0 && expert < experts) {
      const int32_t want = expert + 1;
      const uint32_t m0 =
          __ballot_sync(kFullWarpMask, s0 < slots && tag0 == want);
      const uint32_t m1 =
          __ballot_sync(kFullWarpMask, s1 < slots && tag1 == want);
      if (m0 != 0) {
        slot = __ffs(static_cast<int>(m0)) - 1;
      } else if (m1 != 0) {
        slot = kWarpSize + __ffs(static_cast<int>(m1)) - 1;
      }
    }
    if (slot == s0) age0 = epoch;
    if (slot == s1) age1 = epoch;
    if (lane == 0) item_slot[i] = slot;
  }
  __syncwarp();

  // Pass B: assign slots for remaining valid items.
  for (int i = 0; i < count; ++i) {
    const int expert = item_expert[i];
    if (expert < 0 || expert >= experts) continue;
    int slot = item_slot[i];
    if (slot < 0) {
      const int32_t want = expert + 1;
      const uint32_t m0 =
          __ballot_sync(kFullWarpMask, s0 < slots && tag0 == want);
      const uint32_t m1 =
          __ballot_sync(kFullWarpMask, s1 < slots && tag1 == want);
      if (m0 != 0) {
        slot = __ffs(static_cast<int>(m0)) - 1;
      } else if (m1 != 0) {
        slot = kWarpSize + __ffs(static_cast<int>(m1)) - 1;
      }
    }
    if (slot >= 0) {
      ++hits;
    } else {
      uint64_t best_age = ~uint64_t{0};
      int best_slot = -1;
      if (s0 < slots && age0 != epoch) {
        best_age = age0;
        best_slot = s0;
      }
      if (s1 < slots && age1 != epoch && (best_slot < 0 || age1 < best_age)) {
        best_age = age1;
        best_slot = s1;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        const uint64_t other_age = ShflXorU64(best_age, offset);
        const int other_slot =
            __shfl_xor_sync(kFullWarpMask, best_slot, offset);
        if (other_slot >= 0 &&
            (best_slot < 0 || other_age < best_age ||
             (other_age == best_age && other_slot < best_slot))) {
          best_age = other_age;
          best_slot = other_slot;
        }
      }
      slot = best_slot;
      if (slot < 0) {
        if (lane == 0) item_slot[i] = -1;
        continue;
      }
      if (slot == s0) tag0 = expert + 1;
      if (slot == s1) tag1 = expert + 1;
      copy_mask |= uint64_t{1} << slot;
      ++copies;
    }
    if (slot == s0) age0 = epoch;
    if (slot == s1) age1 = epoch;
    if (lane == 0) {
      item_slot[i] = slot;
      if (per_expert_scale != nullptr) {
        header->slot_scale[slot] = per_expert_scale[expert];
      }
    }
  }
  __syncwarp();
  if (s0 < slots) {
    header->tag[s0] = tag0;
    header->age[s0] = age0;
  }
  if (s1 < slots) {
    header->tag[s1] = tag1;
    header->age[s1] = age1;
  }
  if (lane == 0) {
    header->epoch = epoch;
    header->copy_mask = copy_mask;
    header->hits = hits;
    header->copies = copies;
  }
}

// Plans `count` (<= kGroupMaxPairs) routed pairs in place: reads every pair's
// expert before writing any slot (-1 for invalid experts).
__global__ void __launch_bounds__(kWarpSize)
    MoeStagePlanPairsKernel(int32_t* indices, int count,
                            const float* per_expert_scale, int experts,
                            int slots, int sticky, StageHeader* header) {
  __shared__ int32_t item_expert[kGroupMaxPairs];
  __shared__ int32_t item_slot[kGroupMaxPairs];
  const int lane = threadIdx.x;
  for (int i = lane; i < count; i += kWarpSize) {
    item_expert[i] = indices[i];
  }
  __syncwarp();
  StagePlanStep(item_expert, item_slot, count, per_expert_scale, experts, slots,
                sticky, header);
  for (int i = lane; i < count; i += kWarpSize) {
    indices[i] = item_slot[i];
  }
}

// Plans `count` (<= kGroupMaxPairs) MoeGroup entries in place: reads every
// group's expert before replacing valid groups' `expert` with their slot.
// Empty groups and kNoExpert groups are left unchanged.
__global__ void __launch_bounds__(kWarpSize)
    MoeStagePlanGroupsKernel(MoeGroup* groups, int count,
                             const float* per_expert_scale, int experts,
                             int slots, int sticky, StageHeader* header) {
  __shared__ int32_t item_expert[kGroupMaxPairs];
  __shared__ int32_t item_slot[kGroupMaxPairs];
  const int lane = threadIdx.x;
  for (int i = lane; i < count; i += kWarpSize) {
    const MoeGroup g = groups[i];
    item_expert[i] = (g.count > 0 && g.expert != kNoExpert)
                         ? static_cast<int32_t>(g.expert)
                         : -1;
  }
  __syncwarp();
  StagePlanStep(item_expert, item_slot, count, per_expert_scale, experts, slots,
                sticky, header);
  for (int i = lane; i < count; i += kWarpSize) {
    if (item_expert[i] >= 0 && item_expert[i] < experts) {
      const int32_t s = item_slot[i];
      groups[i].expert =
          s >= 0 ? static_cast<uint16_t>(s) : static_cast<uint16_t>(kNoExpert);
    }
  }
}

// The address in the source arena of byte `at` of expert `expert`'s rows of a
// piece: the rows follow each other (expert-major) or lie `experts` rows
// apart, each among the rows of the other experts (the model's order).
__device__ __forceinline__ const uint8_t* StageSource(const StagePieces& pieces,
                                                     const StagePiece& piece,
                                                     int expert, uint64_t at) {
  if (pieces.expert_major != 0) {
    return piece.source + static_cast<uint64_t>(expert) * piece.expert_bytes +
           at;
  }
  const uint64_t row = at / piece.row_bytes;
  return piece.source +
         (row * static_cast<uint64_t>(pieces.experts) + expert) *
             piece.row_bytes +
         (at - row * piece.row_bytes);
}

// Grid (ceil(pieces.words / kStageBlockWords), slots): block (x, s) copies
// kStageBlockWords of the 16-byte words of the expert the plan gave slot s,
// or returns at once where the plan asks for no copy of the slot. A thread
// loads its four words, then stores them.
__global__ void __launch_bounds__(kStageThreads)
    MoeStageGatherKernel(StagePieces pieces, uint8_t* buffer) {
  const StageHeader* header = reinterpret_cast<const StageHeader*>(buffer);
  const int slot = blockIdx.y;
  if (((header->copy_mask >> slot) & 1ULL) == 0) return;
  const int expert = header->tag[slot] - 1;
  uint4 words[kStageWordsPerThread];
  uint8_t* targets[kStageWordsPerThread];
#pragma unroll
  for (int k = 0; k < kStageWordsPerThread; ++k) {
    targets[k] = nullptr;
    const uint32_t word =
        blockIdx.x * kStageBlockWords + k * kStageThreads + threadIdx.x;
    if (word >= pieces.words) continue;
    int p = 0;
#pragma unroll
    for (int i = 1; i < kStagePieces; ++i) {
      if (pieces.piece[i].expert_bytes != 0 &&
          word >= pieces.piece[i].first_word) {
        p = i;
      }
    }
    const StagePiece& piece = pieces.piece[p];
    const uint64_t at = static_cast<uint64_t>(word - piece.first_word) * 16;
    if (piece.wordwise != 0) {
      words[k] = *reinterpret_cast<const uint4*>(
          StageSource(pieces, piece, expert, at));
    } else {
      uint32_t parts[4] = {0, 0, 0, 0};
      for (int i = 0; i < 16; ++i) {
        parts[i / 4] |= static_cast<uint32_t>(
                            *StageSource(pieces, piece, expert, at + i))
                        << (8 * (i % 4));
      }
      words[k] = make_uint4(parts[0], parts[1], parts[2], parts[3]);
    }
    targets[k] = buffer + piece.dest +
                 static_cast<uint64_t>(slot) * piece.expert_bytes + at;
  }
#pragma unroll
  for (int k = 0; k < kStageWordsPerThread; ++k) {
    if (targets[k] != nullptr) *reinterpret_cast<uint4*>(targets[k]) = words[k];
  }
}

// The pieces of a stage of `slots` slots for the shape's experts in the
// arena's codes and scales, and in *bytes the buffer's size: the header, then
// each piece expert by expert for the slots, aligned to 256 bytes. Zero bytes
// where no stage holds them: a shape or codes no decode launch takes, or
// slots that are not top_k to the lesser of the experts and
// kLiteRtNvidiaMoeStageMaxSlots. The rows of the shape do not enter.
StagePieces LayoutStage(const LiteRtNvidiaMoeShape& shape,
                        const LiteRtNvidiaMoeArena& arena, int32_t slots,
                        size_t* bytes) {
  StagePieces pieces = {};
  *bytes = 0;
  const bool int2 = arena.weight_bits == 2;
  const bool codes = int2 ? (arena.centered == 0 || arena.centered == 1) &&
                                arena.compact_scales != 0
                          : Int4Experts(arena);
  if (shape.top_k < 1 || shape.top_k > kMaxTopK || shape.experts < 1 ||
      shape.experts > kMaxExperts || shape.model_dim < kBlock ||
      shape.model_dim % kBlock != 0 || shape.hidden_dim < kBlock ||
      shape.hidden_dim % kBlock != 0 || slots < shape.top_k ||
      slots > std::min(shape.experts, kLiteRtNvidiaMoeStageMaxSlots) ||
      !codes) {
    return pieces;
  }
  const bool compact = arena.compact_scales != 0;
  const uint64_t weight_bits = int2 ? 2 : 4;
  const uint64_t scale_bytes = compact ? 1 : 2;
  // The gate, up and down projections: their rows of an expert and the
  // columns of a row.
  const uint64_t rows[3] = {static_cast<uint64_t>(shape.hidden_dim),
                            static_cast<uint64_t>(shape.hidden_dim),
                            static_cast<uint64_t>(shape.model_dim)};
  const uint64_t columns[3] = {static_cast<uint64_t>(shape.model_dim),
                               static_cast<uint64_t>(shape.model_dim),
                               static_cast<uint64_t>(shape.hidden_dim)};
  const void* const weights[3] = {arena.gate, arena.up, arena.down};
  const void* const scales[3] = {arena.gate_scales, arena.up_scales,
                                 arena.down_scales};
  const void* const maxima[3] = {arena.gate_scale_max, arena.up_scale_max,
                                 arena.down_scale_max};
  uint64_t row_bytes[kStagePieces] = {};
  for (int i = 0; i < 3; ++i) {
    pieces.piece[i].source = static_cast<const uint8_t*>(weights[i]);
    row_bytes[i] = columns[i] * weight_bits / 8;
    pieces.piece[i].expert_bytes = rows[i] * row_bytes[i];
    pieces.piece[3 + i].source = static_cast<const uint8_t*>(scales[i]);
    row_bytes[3 + i] = columns[i] / kBlock * scale_bytes;
    pieces.piece[3 + i].expert_bytes = rows[i] * row_bytes[3 + i];
    if (compact) {
      pieces.piece[6 + i].source = static_cast<const uint8_t*>(maxima[i]);
      row_bytes[6 + i] = sizeof(uint16_t);
      pieces.piece[6 + i].expert_bytes = rows[i] * row_bytes[6 + i];
    }
  }
  uint64_t offset = kStageHeaderBytes;
  uint64_t words = 0;
  for (int p = 0; p < kStagePieces; ++p) {
    StagePiece& piece = pieces.piece[p];
    // The dims are multiples of 32: an expert's bytes of a piece are whole
    // words.
    if (piece.expert_bytes % 16 != 0 ||
        row_bytes[p] > std::numeric_limits<uint32_t>::max()) {
      return pieces;
    }
    piece.dest = offset;
    piece.first_word = static_cast<uint32_t>(words);
    piece.row_bytes = static_cast<uint32_t>(row_bytes[p]);
    words += piece.expert_bytes / 16;
    offset += RoundUp256(static_cast<size_t>(slots) * piece.expert_bytes);
    if (words > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      return pieces;
    }
  }
  pieces.words = static_cast<uint32_t>(words);
  pieces.experts = shape.experts;
  pieces.expert_major = arena.expert_major != 0 ? 1 : 0;
  *bytes = static_cast<size_t>(offset);
  return pieces;
}

// --- Dynamic storage-tier streaming kernels (§7) ----------------------------

struct StreamedWorkspace {
  MoeWorkspace base;
  size_t wave_tile_experts = 0;      // i32 [max_tiles_128]
  size_t wave_down = 0;              // bf16 [down_rows, model_dim]
  size_t wave_hidden_row_scale = 0;  // f32 [down_rows]
  size_t total = 0;
};

StreamedWorkspace LayoutStreamedWorkspace(const LiteRtNvidiaMoeShape& shape) {
  StreamedWorkspace sw;
  sw.base = LayoutWorkspace(shape);
  sw.total = sw.base.total;
  if (shape.rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    return sw;
  }
  const size_t pairs = static_cast<size_t>(shape.rows) * shape.top_k;
  const size_t padded = static_cast<size_t>(MaxPaddedRows(shape));
  const size_t max_tiles = padded / kGemmTile;
  const size_t down_rows = shape.unique_rows != 0 ? pairs : padded;
  auto take = [&sw](size_t bytes) {
    const size_t at = sw.total;
    sw.total += RoundUp256(bytes);
    return at;
  };
  sw.wave_tile_experts = take(max_tiles * sizeof(int32_t));
  sw.wave_down =
      take(down_rows * static_cast<size_t>(shape.model_dim) * sizeof(uint16_t));
  sw.wave_hidden_row_scale = take(down_rows * sizeof(float));
  return sw;
}

struct PoolStagePieces {
  StagePieces stage;
  const uint8_t* pool_records;
  uint64_t pool_slot_stride;
  uint64_t piece_offsets[kStagePieces];
  int32_t pool_slots;
  int32_t unused;
};

// Plans a single row into the T0 device stage, then resolves any stage misses
// against the T1 host pool / T2 storage session (§7). Pure T0 stage hits touch
// neither host memory nor the mailbox; pure T1 pool hits record stat_bypassed
// and ring no doorbell; misses list every pool-gathered expert (present or
// missing) in mailbox->ids[], ring, and wait with the §6.3 bounded wait.
__global__ void __launch_bounds__(kWarpSize)
    MoePoolStagePlanRowKernel(const int32_t* indices,
                              const float* per_expert_scale, int top_k,
                              int experts, int stage_slots, int sticky,
                              int pool_slots,
                              const volatile int32_t* pool_slot,
                              volatile LiteRtNvidiaMoePoolMailbox* mailbox,
                              StageHeader* header) {
  if (threadIdx.x != 0) return;
  const uint64_t epoch = header->epoch + 1;
  header->epoch = epoch;
  uint64_t hits = header->hits;
  uint64_t copies = header->copies;
  uint64_t copy_mask = 0;
  if (sticky == 0) {
    for (int s = 0; s < stage_slots; ++s) header->tag[s] = 0;
  }
  for (int j = 0; j < top_k; ++j) {
    const int expert = indices[j];
    int slot = -1;
    if (expert >= 0 && expert < experts) {
      for (int s = 0; s < stage_slots; ++s) {
        if (header->tag[s] == expert + 1) slot = s;
      }
    }
    if (slot >= 0) header->age[slot] = epoch;
    header->slot_of[j] = slot;
  }
  for (int j = 0; j < top_k; ++j) {
    const int expert = indices[j];
    if (expert < 0 || expert >= experts) continue;
    int slot = header->slot_of[j];
    if (slot < 0) {
      for (int s = 0; s < stage_slots; ++s) {
        if (header->tag[s] == expert + 1) slot = s;
      }
    }
    if (slot >= 0) {
      ++hits;
    } else {
      uint64_t least = ~0ULL;
      for (int s = 0; s < stage_slots; ++s) {
        if (header->age[s] != epoch && header->age[s] < least) {
          least = header->age[s];
          slot = s;
        }
      }
      if (slot < 0) continue;
      header->tag[slot] = expert + 1;
      copy_mask |= 1ULL << slot;
      ++copies;
    }
    header->age[slot] = epoch;
    header->slot_of[j] = slot;
    header->slot_scale[slot] = per_expert_scale[expert];
  }

  // Pure T0 stage hit: touch no host memory and no mailbox (§7).
  if (copy_mask != 0ULL) {
    int32_t need_ids[kMaxTopK];
    uint32_t need_count = 0;
    uint32_t missing_count = 0;
    for (int s = 0; s < stage_slots; ++s) {
      if (((copy_mask >> s) & 1ULL) == 0) continue;
      const int32_t e = header->tag[s] - 1;
      need_ids[need_count++] = e;
      const int32_t ps = MoePoolLoadSlot(pool_slot, e);
      if (ps < 0 || ps >= pool_slots) {
        ++missing_count;
      }
    }
    uint32_t err = kLiteRtNvidiaMoeStreamOk;
    if (missing_count == 0u) {
      // Check sticky errors before using pool bytes; bypass when healthy.
      const uint32_t dev_stat =
          MoeStreamLoadAcquireU32(&mailbox->device_status);
      const uint32_t host_stat =
          MoeStreamLoadAcquireU32(&mailbox->host_status);
      if (dev_stat != 0u) {
        err = MoeStreamStatusError(dev_stat);
        if (err == 0u) err = kLiteRtNvidiaMoeStreamProtocol;
      } else if (host_stat != 0u) {
        err = kLiteRtNvidiaMoeStreamHostFailed;
        MoePoolLatchDeviceError(mailbox, err, MoeStreamStatusSlot(host_stat));
      } else {
        MoePoolRecordBypass(mailbox);
      }
    } else {
      err = MoePoolRingAndWait(mailbox, need_ids, need_count);
    }
    for (int s = 0; s < stage_slots; ++s) {
      if (((copy_mask >> s) & 1ULL) == 0) continue;
      const int32_t e = header->tag[s] - 1;
      const int32_t ps = (err == kLiteRtNvidiaMoeStreamOk)
                             ? MoePoolLoadSlot(pool_slot, e)
                             : -1;
      if (ps >= 0 && ps < pool_slots) {
        header->pool_slot_of[s] = ps;
      } else {
        // Invariant I6: never fall back to slot 0; drop expert to contribute
        // zeros and latch device_status.
        copy_mask &= ~(1ULL << s);
        header->tag[s] = 0;
        header->pool_slot_of[s] = -1;
        for (int j = 0; j < top_k; ++j) {
          if (header->slot_of[j] == s) header->slot_of[j] = -1;
        }
        MoePoolLatchDeviceError(
            mailbox,
            err != kLiteRtNvidiaMoeStreamOk ? err
                                            : kLiteRtNvidiaMoeStreamProtocol,
            static_cast<uint32_t>(e));
      }
    }
  }

  header->copy_mask = copy_mask;
  header->hits = hits;
  header->copies = copies;
}

// Plans a verify wave of `count` (<= min(stage_slots, pool_slots)) MoeGroups
// into T0 stage and resolves stage misses against T1 host pool / T2 storage.
__global__ void __launch_bounds__(kWarpSize)
    MoePoolStagePlanGroupsKernel(MoeGroup* groups, int count,
                                 const float* per_expert_scale, int experts,
                                 int stage_slots, int sticky, int pool_slots,
                                 const volatile int32_t* pool_slot,
                                 volatile LiteRtNvidiaMoePoolMailbox* mailbox,
                                 StageHeader* header) {
  __shared__ int32_t item_expert[kGroupMaxPairs];
  __shared__ int32_t item_slot[kGroupMaxPairs];
  const int lane = threadIdx.x;
  for (int i = lane; i < count; i += kWarpSize) {
    const MoeGroup g = groups[i];
    item_expert[i] = (g.count > 0 && g.expert != kNoExpert)
                         ? static_cast<int32_t>(g.expert)
                         : -1;
  }
  __syncwarp();
  StagePlanStep(item_expert, item_slot, count, per_expert_scale, experts,
                stage_slots, sticky, header);
  if (lane == 0) {
    uint64_t copy_mask = header->copy_mask;
    if (copy_mask != 0ULL) {
      int32_t need_ids[kLiteRtNvidiaMoeStageMaxSlots];
      uint32_t need_count = 0;
      uint32_t missing_count = 0;
      for (int s = 0; s < stage_slots; ++s) {
        if (((copy_mask >> s) & 1ULL) == 0) continue;
        const int32_t e = header->tag[s] - 1;
        need_ids[need_count++] = e;
        const int32_t ps = MoePoolLoadSlot(pool_slot, e);
        if (ps < 0 || ps >= pool_slots) {
          ++missing_count;
        }
      }
      uint32_t err = kLiteRtNvidiaMoeStreamOk;
      if (missing_count == 0u) {
        const uint32_t dev_stat =
            MoeStreamLoadAcquireU32(&mailbox->device_status);
        const uint32_t host_stat =
            MoeStreamLoadAcquireU32(&mailbox->host_status);
        if (dev_stat != 0u) {
          err = MoeStreamStatusError(dev_stat);
          if (err == 0u) err = kLiteRtNvidiaMoeStreamProtocol;
        } else if (host_stat != 0u) {
          err = kLiteRtNvidiaMoeStreamHostFailed;
          MoePoolLatchDeviceError(mailbox, err, MoeStreamStatusSlot(host_stat));
        } else {
          MoePoolRecordBypass(mailbox);
        }
      } else {
        err = MoePoolRingAndWait(mailbox, need_ids, need_count);
      }
      for (int s = 0; s < stage_slots; ++s) {
        if (((copy_mask >> s) & 1ULL) == 0) continue;
        const int32_t e = header->tag[s] - 1;
        const int32_t ps = (err == kLiteRtNvidiaMoeStreamOk)
                               ? MoePoolLoadSlot(pool_slot, e)
                               : -1;
        if (ps >= 0 && ps < pool_slots) {
          header->pool_slot_of[s] = ps;
        } else {
          copy_mask &= ~(1ULL << s);
          header->tag[s] = 0;
          header->pool_slot_of[s] = -1;
          for (int i = 0; i < count; ++i) {
            if (item_slot[i] == s) item_slot[i] = -1;
          }
          MoePoolLatchDeviceError(
              mailbox,
              err != kLiteRtNvidiaMoeStreamOk ? err
                                              : kLiteRtNvidiaMoeStreamProtocol,
              static_cast<uint32_t>(e));
        }
      }
      header->copy_mask = copy_mask;
    }
  }
  __syncwarp();
  for (int i = lane; i < count; i += kWarpSize) {
    if (item_expert[i] >= 0 && item_expert[i] < experts) {
      const int32_t s = item_slot[i];
      groups[i].expert =
          s >= 0 ? static_cast<uint16_t>(s) : static_cast<uint16_t>(kNoExpert);
    }
  }
}

// Gathers each stage slot marked in `header->copy_mask` from its mapped host
// pool slot `header->pool_slot_of[slot]` into the device stage buffer.
__global__ void __launch_bounds__(kStageThreads)
    MoePoolStageGatherKernel(PoolStagePieces pieces, uint8_t* buffer) {
  const StageHeader* header = reinterpret_cast<const StageHeader*>(buffer);
  const int slot = blockIdx.y;
  if (((header->copy_mask >> slot) & 1ULL) == 0) return;
  const int ps = header->pool_slot_of[slot];
  if (ps < 0 || ps >= pieces.pool_slots) return;
  const uint8_t* slot_base =
      pieces.pool_records + static_cast<uint64_t>(ps) * pieces.pool_slot_stride;
  uint4 words[kStageWordsPerThread];
  uint8_t* targets[kStageWordsPerThread];
#pragma unroll
  for (int k = 0; k < kStageWordsPerThread; ++k) {
    targets[k] = nullptr;
    const uint32_t word =
        blockIdx.x * kStageBlockWords + k * kStageThreads + threadIdx.x;
    if (word >= pieces.stage.words) continue;
    int p = 0;
#pragma unroll
    for (int i = 1; i < kStagePieces; ++i) {
      if (pieces.stage.piece[i].expert_bytes != 0 &&
          word >= pieces.stage.piece[i].first_word) {
        p = i;
      }
    }
    const StagePiece& piece = pieces.stage.piece[p];
    const uint64_t at = static_cast<uint64_t>(word - piece.first_word) * 16;
    const uint8_t* src = slot_base + pieces.piece_offsets[p] + at;
    words[k] = *reinterpret_cast<const uint4*>(src);
    targets[k] = buffer + piece.dest +
                 static_cast<uint64_t>(slot) * piece.expert_bytes + at;
  }
#pragma unroll
  for (int k = 0; k < kStageWordsPerThread; ++k) {
    if (targets[k] != nullptr) *reinterpret_cast<uint4*>(targets[k]) = words[k];
  }
}

// Plans one prefill wave covering experts [wave_start, wave_end) (at most
// `pool_slots` experts): rings one doorbell if any active expert in the wave
// is absent from T1 pool (listing every active expert in the wave so the host
// never evicts one), bypasses if all are resident, and writes `pool_slot[e]`
// into `wave_tile_experts[t]` for tiles in this wave and `-1` for tiles
// outside the wave or failed (so blocks outside the wave return at entry).
__global__ void __launch_bounds__(kMaxExperts)
    MoePoolWavePlanKernel(const int32_t* tile_experts, int max_tiles,
                          int wave_start, int wave_end, int pool_slots,
                          const volatile int32_t* pool_slot,
                          volatile LiteRtNvidiaMoePoolMailbox* mailbox,
                          int32_t* wave_tile_experts) {
  __shared__ uint8_t active_s[kMaxExperts];
  __shared__ int32_t need_ids_s[kMaxExperts];
  __shared__ uint32_t err_s;
  const int tid = threadIdx.x;
  active_s[tid] = 0;
  __syncthreads();
  for (int t = tid; t < max_tiles; t += kMaxExperts) {
    const int e = tile_experts[t];
    if (e >= wave_start && e < wave_end) {
      active_s[e] = 1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t need_count = 0;
    uint32_t missing_count = 0;
    for (int e = wave_start; e < wave_end; ++e) {
      if (active_s[e] == 0) continue;
      need_ids_s[need_count++] = e;
      const int32_t ps = MoePoolLoadSlot(pool_slot, e);
      if (ps < 0 || ps >= pool_slots) {
        ++missing_count;
      }
    }
    uint32_t err = kLiteRtNvidiaMoeStreamOk;
    if (need_count > 0u) {
      if (missing_count == 0u) {
        const uint32_t dev_stat =
            MoeStreamLoadAcquireU32(&mailbox->device_status);
        const uint32_t host_stat =
            MoeStreamLoadAcquireU32(&mailbox->host_status);
        if (dev_stat != 0u) {
          err = MoeStreamStatusError(dev_stat);
          if (err == 0u) err = kLiteRtNvidiaMoeStreamProtocol;
        } else if (host_stat != 0u) {
          err = kLiteRtNvidiaMoeStreamHostFailed;
          MoePoolLatchDeviceError(mailbox, err, MoeStreamStatusSlot(host_stat));
        } else {
          MoePoolRecordBypass(mailbox);
        }
      } else {
        err = MoePoolRingAndWait(mailbox, need_ids_s, need_count);
      }
      if (err == kLiteRtNvidiaMoeStreamOk) {
        for (uint32_t i = 0; i < need_count; ++i) {
          const int32_t e = need_ids_s[i];
          const int32_t ps = MoePoolLoadSlot(pool_slot, e);
          if (ps < 0 || ps >= pool_slots) {
            err = kLiteRtNvidiaMoeStreamProtocol;
            MoePoolLatchDeviceError(mailbox, err, static_cast<uint32_t>(e));
            break;
          }
        }
      }
    }
    err_s = err;
  }
  __syncthreads();
  const uint32_t err = err_s;
  for (int t = tid; t < max_tiles; t += kMaxExperts) {
    const int e = tile_experts[t];
    if (err == kLiteRtNvidiaMoeStreamOk && e >= wave_start && e < wave_end) {
      const int32_t ps = MoePoolLoadSlot(pool_slot, e);
      wave_tile_experts[t] = (ps >= 0 && ps < pool_slots) ? ps : -1;
    } else {
      wave_tile_experts[t] = -1;
    }
  }
}

}  // namespace
}  // namespace litert::nvidia::int4_block

extern "C" void LiteRtNvidiaCompactScaleRow(const float* scales, int32_t blocks,
                                            uint8_t* fractions,
                                            uint16_t* max_half) {
  float largest = 0.0f;
  for (int32_t b = 0; b < blocks; ++b) {
    largest = fmaxf(largest, scales[b]);
  }
  // The maximum as stored (FP16), so the fractions are of the value the
  // kernels multiply by.
  const __half half = __float2half_rn(largest);
  const __half_raw raw = half;
  *max_half = raw.x;
  const float stored = __half2float(half);
  for (int32_t b = 0; b < blocks; ++b) {
    const float fraction =
        stored > 0.0f ? scales[b] / stored * 255.0f + 0.5f : 0.0f;
    const int value = static_cast<int>(fraction);
    fractions[b] = static_cast<uint8_t>(value < 0     ? 0
                                        : value > 255 ? 255
                                                      : value);
  }
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeExpertRows(
    const void* model_rows, void* expert_rows, int32_t first_channel,
    int32_t channels, int32_t experts, int32_t expert_channels,
    int32_t row_bytes, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (model_rows == nullptr || expert_rows == nullptr || first_channel < 0 ||
      channels < 1 || experts < 1 || channels > expert_channels ||
      first_channel > expert_channels - channels || row_bytes < 16 ||
      row_bytes % 16 != 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int kThreads = 256;
  const size_t words =
      static_cast<size_t>(channels) * experts * (row_bytes / 16);
  const size_t blocks = (words + kThreads - 1) / kThreads;
  if (blocks > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return cudaErrorInvalidValue;
  }
  MoeExpertRowsKernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      static_cast<const uint4*>(model_rows), static_cast<uint4*>(expert_rows),
      first_channel, experts, expert_channels, row_bytes / 16, words);
  return cudaPeekAtLastError();
}

extern "C" bool LiteRtNvidiaMoeSupports(const LiteRtNvidiaMoeShape* shape) {
  using namespace litert::nvidia::int4_block;
  if (shape == nullptr || shape->rows < 1 || shape->top_k < 1 ||
      shape->top_k > kMaxTopK || shape->experts < 1 ||
      shape->experts > kMaxExperts || shape->model_dim < kBlock ||
      shape->model_dim % kBlock != 0 || shape->hidden_dim < kBlock ||
      shape->hidden_dim % kBlock != 0 ||
      (shape->gate != 1 && shape->gate != 2 && shape->gate != 3) ||
      !std::isfinite(shape->gate_softcap) || shape->gate_softcap < 0.0f ||
      !std::isfinite(shape->up_softcap) || shape->up_softcap < 0.0f ||
      ((shape->gate_softcap > 0.0f || shape->up_softcap > 0.0f) &&
       shape->gate != 3) ||
      static_cast<int64_t>(shape->rows) * shape->top_k >
          std::numeric_limits<int32_t>::max() / 4) {
    return false;
  }
  if (shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    return true;
  }
  // Prefill runs the tensor-core GEMM: its input sizes are multiples of 64
  // and its outputs even.
  const int padded = MaxPaddedRows(*shape);
  const LiteRtNvidiaGemmShape gate_shape = {padded, shape->model_dim,
                                            shape->hidden_dim, shape->gate, 32};
  const LiteRtNvidiaGemmShape down_shape = {padded, shape->hidden_dim,
                                            shape->model_dim,
                                            kLiteRtNvidiaGemmGateNone, 32};
  return LiteRtNvidiaSubbyteGemmSupports(&gate_shape) &&
         LiteRtNvidiaSubbyteGemmSupports(&down_shape) &&
         LiteRtNvidiaSubbyteGemmAvailable();
}

extern "C" size_t LiteRtNvidiaMoeWorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape) {
  if (!LiteRtNvidiaMoeSupports(shape)) return 0;
  return litert::nvidia::int4_block::LayoutWorkspace(*shape).total;
}

extern "C" size_t LiteRtNvidiaMoeBlockWorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape, int32_t dense_hidden,
    int32_t dense_gate) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeSupports(shape) || dense_hidden < kBlock ||
      dense_hidden % kBlock != 0 || (dense_gate != 1 && dense_gate != 2) ||
      shape->model_dim > kBlockMaxDim) {
    return 0;
  }
  if (shape->rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
    const LiteRtNvidiaGemmShape gate_shape = {shape->rows, shape->model_dim,
                                              dense_hidden, dense_gate, 32};
    const LiteRtNvidiaGemmShape down_shape = {shape->rows, dense_hidden,
                                              shape->model_dim,
                                              kLiteRtNvidiaGemmGateNone, 32};
    if (!LiteRtNvidiaSubbyteGemmSupports(&gate_shape) ||
        !LiteRtNvidiaSubbyteGemmSupports(&down_shape)) {
      return 0;
    }
  }
  return LayoutWorkspace(*shape, dense_hidden, dense_gate).total;
}

namespace {

cudaError_t LaunchRouteKernel(const void* logits, int logits_fp32, int rows,
                              int experts, int top_k, int renormalize,
                              int logits_offset, int logits_stride,
                              int select_bf16_prob, int32_t* top_indices,
                              float* top_weights, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  constexpr int kRouteWarps = 4;
  const int route_blocks = (rows + kRouteWarps - 1) / kRouteWarps;
  if (experts <= 4 * kWarpSize) {
    MoeRouteKernel<4><<<route_blocks, kRouteWarps * kWarpSize, 0, stream>>>(
        logits, logits_fp32, rows, experts, top_k, renormalize, logits_offset,
        logits_stride, select_bf16_prob, top_indices, top_weights);
  } else if (experts <= 8 * kWarpSize) {
    MoeRouteKernel<8><<<route_blocks, kRouteWarps * kWarpSize, 0, stream>>>(
        logits, logits_fp32, rows, experts, top_k, renormalize, logits_offset,
        logits_stride, select_bf16_prob, top_indices, top_weights);
  } else {
    MoeRouteKernel<kMaxExperts / kWarpSize>
        <<<route_blocks, kRouteWarps * kWarpSize, 0, stream>>>(
            logits, logits_fp32, rows, experts, top_k, renormalize,
            logits_offset, logits_stride, select_bf16_prob, top_indices,
            top_weights);
  }
  return cudaPeekAtLastError();
}

cudaError_t LaunchMoeChecked(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const int32_t* top_indices,
    const float* top_weights, const float* per_expert_scale,
    const float* norm_scale, float norm_eps, void* workspace, void* output,
    cudaStream_t stream,
    const litert::nvidia::int4_block::BlockEpilogue* block = nullptr,
    const void* logits = nullptr, int renormalize = 1, int logits_offset = 0,
    int logits_stride = 0, int select_bf16_prob = 0, int logits_fp32 = 0) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeSupports(shape) || arena == nullptr ||
      arena->gate == nullptr || arena->up == nullptr ||
      arena->down == nullptr || arena->gate_scales == nullptr ||
      arena->up_scales == nullptr || arena->down_scales == nullptr ||
      activation == nullptr || top_indices == nullptr ||
      top_weights == nullptr || per_expert_scale == nullptr ||
      workspace == nullptr || output == nullptr ||
      (norm_scale != nullptr && norm_eps < 0.0f) ||
      (arena->hidden_rot_q1 != nullptr && arena->hidden_rot_q2 == nullptr) ||
      (arena->hidden_rot_q2 != nullptr &&
       !LiteRtNvidiaMoeHiddenRotationSupports(shape->hidden_dim,
                                              arena->hidden_rot_d)) ||
      !WeightCodesValid(*arena, norm_scale != nullptr, block != nullptr)) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_activation = static_cast<const __nv_bfloat16*>(activation);
  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  const int hidden_threads = MoeHiddenThreads(shape->model_dim);
  if (hidden_threads == kWarpSize) {
    return LaunchMoe<32>(*shape, *arena, typed_activation, top_indices,
                         top_weights, per_expert_scale, norm_scale, norm_eps,
                         static_cast<char*>(workspace), typed_output, stream,
                         block, logits, renormalize, logits_offset,
                         logits_stride, select_bf16_prob, logits_fp32);
  }
  // Up to 64 input blocks: 64-thread (two-warp) hidden blocks. Threads without
  // a block stay at +0.0f and warp reductions start at +0.0f, so the third
  // warp of the 96-thread tier adds +0.0f and the output bits are identical,
  // while up to 8 CTAs fit a multiprocessor instead of 5.
  if (hidden_threads == 2 * kWarpSize) {
    return LaunchMoe<64>(*shape, *arena, typed_activation, top_indices,
                         top_weights, per_expert_scale, norm_scale, norm_eps,
                         static_cast<char*>(workspace), typed_output, stream,
                         block, logits, renormalize, logits_offset,
                         logits_stride, select_bf16_prob, logits_fp32);
  }
  // Up to 96 input blocks (the 26B's 88): 96-thread hidden blocks. A thread
  // still takes one input block as with 128, and the fourth warp would only
  // add zeros after the others to sums that start at +0, so the bits are the
  // same. The kernel holds 128 registers a thread: five 96-thread blocks fit
  // a multiprocessor where four of 128 did, and the 26B's 704 blocks of a
  // decode step take 1.7 waves on the 5080 instead of 2.1 (expert launch
  // 39.0 to 37.2 us).
  if (hidden_threads == 3 * kWarpSize) {
    return LaunchMoe<96>(*shape, *arena, typed_activation, top_indices,
                         top_weights, per_expert_scale, norm_scale, norm_eps,
                         static_cast<char*>(workspace), typed_output, stream,
                         block, logits, renormalize, logits_offset,
                         logits_stride, select_bf16_prob, logits_fp32);
  }
  return LaunchMoe<128>(*shape, *arena, typed_activation, top_indices,
                        top_weights, per_expert_scale, norm_scale, norm_eps,
                        static_cast<char*>(workspace), typed_output, stream,
                        block, logits, renormalize, logits_offset,
                        logits_stride, select_bf16_prob, logits_fp32);
}

cudaError_t LaunchMoeLogits(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const void* logits, int32_t logits_offset,
    int32_t logits_stride, int renormalize, int select_bf16_prob,
    int logits_fp32, const float* per_expert_scale, void* workspace,
    void* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeSupports(shape) || arena == nullptr ||
      arena->gate == nullptr || arena->up == nullptr ||
      arena->down == nullptr || arena->gate_scales == nullptr ||
      arena->up_scales == nullptr || arena->down_scales == nullptr ||
      activation == nullptr || logits == nullptr ||
      per_expert_scale == nullptr || workspace == nullptr ||
      output == nullptr || logits_offset < 0 ||
      logits_stride < shape->experts ||
      logits_offset > logits_stride - shape->experts ||
      !WeightCodesValid(*arena, /*normed=*/false, /*block=*/false)) {
    return cudaErrorInvalidValue;
  }
  const MoeWorkspace w = LayoutWorkspace(*shape);
  auto* bytes = static_cast<char*>(workspace);
  auto* top_indices = reinterpret_cast<int32_t*>(bytes + w.top_indices);
  auto* top_weights = reinterpret_cast<float*>(bytes + w.top_weights);
  if (shape->rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
    const cudaError_t status = LaunchRouteKernel(
        logits, logits_fp32, shape->rows, shape->experts, shape->top_k,
        renormalize, logits_offset, logits_stride, select_bf16_prob,
        top_indices, top_weights, stream);
    if (status != cudaSuccess) return status;
  }
  const void* decode_logits =
      shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows ? logits : nullptr;
  return LaunchMoeChecked(shape, arena, activation, top_indices, top_weights,
                          per_expert_scale, nullptr, 0.0f, workspace, output,
                          stream, /*block=*/nullptr, decode_logits, renormalize,
                          logits_offset, logits_stride, select_bf16_prob,
                          logits_fp32);
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4Block(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const int32_t* top_indices,
    const float* top_weights, const float* per_expert_scale, void* workspace,
    void* output, cudaStream_t stream) {
  return LaunchMoeChecked(shape, arena, activation, top_indices, top_weights,
                          per_expert_scale, nullptr, 0.0f, workspace, output,
                          stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogits(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const void* logits, int32_t logits_offset,
    int32_t logits_stride, int renormalize, int select_bf16_prob,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream) {
  return LaunchMoeLogits(shape, arena, activation, logits, logits_offset,
                         logits_stride, renormalize, select_bf16_prob,
                         /*logits_fp32=*/0, per_expert_scale, workspace, output,
                         stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* logits, int32_t logits_offset,
    int32_t logits_stride, int renormalize, int select_bf16_prob,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream) {
  return LaunchMoeLogits(shape, arena, activation, logits, logits_offset,
                         logits_stride, renormalize, select_bf16_prob,
                         /*logits_fp32=*/1, per_expert_scale, workspace, output,
                         stream);
}

extern "C" size_t LiteRtNvidiaMoeStageBytes(const LiteRtNvidiaMoeShape* shape,
                                            const LiteRtNvidiaMoeArena* arena,
                                            int32_t slots) {
  if (shape == nullptr || arena == nullptr) return 0;
  size_t bytes = 0;
  litert::nvidia::int4_block::LayoutStage(*shape, *arena, slots, &bytes);
  return bytes;
}

extern "C" bool LiteRtNvidiaMoeStagedSupports(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage) {
  using namespace litert::nvidia::int4_block;
  if (arena == nullptr || stage == nullptr || stage->buffer == nullptr ||
      reinterpret_cast<uintptr_t>(stage->buffer) % 256 != 0 ||
      !LiteRtNvidiaMoeSupports(shape) ||
      shape->rows > kLiteRtNvidiaInt4BlockGemvMaxRows) {
    return false;
  }
  if (LiteRtNvidiaMoeStageBytes(shape, arena, stage->slots) == 0) return false;
  // The pieces a stage copies, and none of the launches' that take more than
  // the experts.
  if (arena->gate == nullptr || arena->up == nullptr ||
      arena->down == nullptr || arena->gate_scales == nullptr ||
      arena->up_scales == nullptr || arena->down_scales == nullptr ||
      (arena->compact_scales != 0 &&
       (arena->gate_scale_max == nullptr || arena->up_scale_max == nullptr ||
        arena->down_scale_max == nullptr)) ||
      arena->router != nullptr || arena->router_scales != nullptr ||
      arena->dense_gate_up != nullptr ||
      arena->dense_gate_up_scales != nullptr ||
      arena->dense_down != nullptr || arena->dense_down_scales != nullptr) {
    return false;
  }
  if ((arena->hidden_rot_q1 != nullptr && arena->hidden_rot_q2 == nullptr) ||
      (arena->hidden_rot_q2 != nullptr &&
       !LiteRtNvidiaMoeHiddenRotationSupports(shape->hidden_dim,
                                              arena->hidden_rot_d))) {
    return false;
  }
  // INT4 rows grouped by expert multiply on the tensor cores, which a row
  // alone does not: that launch keeps its kernels.
  return !(Int4Experts(*arena) && GroupsRows(*shape, *arena));
}

namespace {

// The staged launch of both forms: `logits` null, the rows routed by
// top_indices and top_weights; otherwise by the logits.
cudaError_t LaunchMoeStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const int32_t* top_indices, const float* top_weights, const void* logits,
    int32_t logits_offset, int32_t logits_stride, int renormalize,
    int select_bf16_prob, int logits_fp32, const float* per_expert_scale,
    void* workspace, void* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeStagedSupports(shape, arena, stage) ||
      activation == nullptr || per_expert_scale == nullptr ||
      workspace == nullptr || output == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (logits == nullptr) {
    if (top_indices == nullptr || top_weights == nullptr) {
      return cudaErrorInvalidValue;
    }
  } else if (logits_offset < 0 || logits_stride < shape->experts ||
             logits_offset > logits_stride - shape->experts) {
    return cudaErrorInvalidValue;
  }
  size_t stage_bytes = 0;
  StagePieces pieces = LayoutStage(*shape, *arena, stage->slots, &stage_bytes);
  if (stage_bytes == 0) return cudaErrorInvalidValue;
  for (int p = 0; p < kStagePieces; ++p) {
    StagePiece& piece = pieces.piece[p];
    piece.wordwise =
        piece.expert_bytes != 0 &&
                reinterpret_cast<uintptr_t>(piece.source) % 16 == 0 &&
                (pieces.expert_major != 0 || piece.row_bytes % 16 == 0)
            ? 1
            : 0;
  }
  char* const buffer = static_cast<char*>(stage->buffer);
  auto* const header = reinterpret_cast<StageHeader*>(buffer);
  const auto* const slot_of = reinterpret_cast<const int32_t*>(
      buffer + offsetof(StageHeader, slot_of));
  const auto* const slot_scale = reinterpret_cast<const float*>(
      buffer + offsetof(StageHeader, slot_scale));
  auto* const route_index =
      reinterpret_cast<int32_t*>(buffer + offsetof(StageHeader, route_index));
  auto* const route_weight =
      reinterpret_cast<float*>(buffer + offsetof(StageHeader, route_weight));
  // The stage as the arena of a row's launch: its slots are the experts.
  LiteRtNvidiaMoeArena view = {};
  const auto piece_at = [&](int p) {
    return pieces.piece[p].expert_bytes != 0
               ? static_cast<const void*>(buffer + pieces.piece[p].dest)
               : nullptr;
  };
  view.gate = static_cast<const uint8_t*>(piece_at(0));
  view.up = static_cast<const uint8_t*>(piece_at(1));
  view.down = static_cast<const uint8_t*>(piece_at(2));
  view.gate_scales = piece_at(3);
  view.up_scales = piece_at(4);
  view.down_scales = piece_at(5);
  view.gate_scale_max = piece_at(6);
  view.up_scale_max = piece_at(7);
  view.down_scale_max = piece_at(8);
  view.compact_scales = arena->compact_scales;
  view.expert_major = 1;
  view.hidden_rot_q2 = arena->hidden_rot_q2;
  view.hidden_rot_q1 = arena->hidden_rot_q1;
  view.hidden_rot_d = arena->hidden_rot_d;
  view.weight_bits = arena->weight_bits;
  view.centered = arena->centered;
  LiteRtNvidiaMoeShape row_shape = *shape;
  row_shape.rows = 1;
  row_shape.experts = stage->slots;
  // A row's launch fits the workspace of the rows' (fewer rows and experts).
  if (LayoutWorkspace(row_shape).total > LayoutWorkspace(*shape).total) {
    return cudaErrorInvalidValue;
  }
  const dim3 gather_grid((pieces.words + kStageBlockWords - 1) /
                             kStageBlockWords,
                         stage->slots);
  const size_t row_bytes =
      static_cast<size_t>(shape->model_dim) * sizeof(uint16_t);
  // Each row is its own launch over what its plan staged, so its bits are
  // the ones the row gets alone; the next row's plan may give its slots away.
  for (int r = 0; r < shape->rows; ++r) {
    const int32_t* indices = nullptr;
    const float* weights = nullptr;
    if (logits != nullptr) {
      // The row's routing as the folded routing of the hidden kernels takes
      // it (RouteRow), into the header.
      const size_t first = static_cast<size_t>(r) * logits_stride;
      const void* row_logits =
          logits_fp32 != 0
              ? static_cast<const void*>(static_cast<const float*>(logits) +
                                         first)
              : static_cast<const void*>(
                    static_cast<const uint16_t*>(logits) + first);
      LaunchRouteSelectKernel(row_logits, logits_fp32, /*rows=*/1,
                              shape->experts, shape->top_k, renormalize,
                              logits_offset, logits_stride, select_bf16_prob,
                              route_index, route_weight, stream);
      indices = route_index;
      weights = route_weight;
    } else {
      indices = top_indices + static_cast<size_t>(r) * shape->top_k;
      weights = top_weights + static_cast<size_t>(r) * shape->top_k;
    }
    MoeStagePlanKernel<<<1, kWarpSize, 0, stream>>>(
        indices, per_expert_scale, shape->top_k, shape->experts, stage->slots,
        stage->sticky, header);
    MoeStageGatherKernel<<<gather_grid, kStageThreads, 0, stream>>>(
        pieces, static_cast<uint8_t*>(stage->buffer));
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    status = LaunchMoeChecked(
        &row_shape, &view, static_cast<const char*>(activation) + r * row_bytes,
        slot_of, weights, slot_scale, /*norm_scale=*/nullptr, 0.0f, workspace,
        static_cast<char*>(output) + r * row_bytes, stream);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream) {
  if (top_indices == nullptr || top_weights == nullptr) {
    return cudaErrorInvalidValue;
  }
  return LaunchMoeStaged(shape, arena, stage, activation, top_indices,
                         top_weights, /*logits=*/nullptr, 0, 0, 0, 0, 0,
                         per_expert_scale, workspace, output, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogitsStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const void* logits, int32_t logits_offset, int32_t logits_stride,
    int renormalize, int select_bf16_prob, int logits_fp32,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream) {
  if (logits == nullptr) return cudaErrorInvalidValue;
  return LaunchMoeStaged(shape, arena, stage, activation, nullptr, nullptr,
                         logits, logits_offset, logits_stride, renormalize,
                         select_bf16_prob, logits_fp32, per_expert_scale,
                         workspace, output, stream);
}

namespace {

LiteRtNvidiaMoeArena PoolProbeArena(const LiteRtNvidiaMoePool& pool) {
  LiteRtNvidiaMoeArena arena = {};
  arena.gate = pool.pool_records + pool.piece_offsets[0];
  arena.up = pool.pool_records + pool.piece_offsets[1];
  arena.down = pool.pool_records + pool.piece_offsets[2];
  arena.gate_scales = pool.pool_records + pool.piece_offsets[3];
  arena.up_scales = pool.pool_records + pool.piece_offsets[4];
  arena.down_scales = pool.pool_records + pool.piece_offsets[5];
  if (pool.compact_scales != 0) {
    arena.gate_scale_max = pool.pool_records + pool.piece_offsets[6];
    arena.up_scale_max = pool.pool_records + pool.piece_offsets[7];
    arena.down_scale_max = pool.pool_records + pool.piece_offsets[8];
  }
  arena.compact_scales = pool.compact_scales;
  arena.expert_major = 1;
  arena.group_rows = pool.group_rows;
  arena.host_memory = 1;
  arena.hidden_rot_q2 = pool.hidden_rot_q2;
  arena.hidden_rot_q1 = pool.hidden_rot_q1;
  arena.hidden_rot_d = pool.hidden_rot_d;
  arena.weight_bits = pool.weight_bits == 0 ? 4 : pool.weight_bits;
  arena.centered = pool.centered;
  return arena;
}

cudaError_t LaunchMoeStreamed(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const int32_t* top_indices, const float* top_weights, const void* logits,
    int32_t logits_offset, int32_t logits_stride, int renormalize,
    int select_bf16_prob, int logits_fp32, const float* per_expert_scale,
    void* workspace, void* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeStreamedSupports(shape, pool, stage) ||
      activation == nullptr || per_expert_scale == nullptr ||
      workspace == nullptr || output == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (logits == nullptr) {
    if (top_indices == nullptr || top_weights == nullptr) {
      return cudaErrorInvalidValue;
    }
  } else if (logits_offset < 0 || logits_stride < shape->experts ||
             logits_offset > logits_stride - shape->experts) {
    return cudaErrorInvalidValue;
  }

  auto* const mb = static_cast<volatile LiteRtNvidiaMoePoolMailbox*>(
      pool->mailbox);
  const LiteRtNvidiaMoeArena probe_arena = PoolProbeArena(*pool);
  char* const ws_bytes = static_cast<char*>(workspace);

  if (shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    size_t stage_bytes = 0;
    StagePieces stage_pieces =
        LayoutStage(*shape, probe_arena, stage->slots, &stage_bytes);
    if (stage_bytes == 0) return cudaErrorInvalidValue;

    PoolStagePieces pool_pieces = {};
    pool_pieces.stage = stage_pieces;
    pool_pieces.pool_records = pool->pool_records;
    pool_pieces.pool_slot_stride = pool->pool_slot_stride;
    for (int p = 0; p < kStagePieces; ++p) {
      pool_pieces.piece_offsets[p] = pool->piece_offsets[p];
    }
    pool_pieces.pool_slots = pool->pool_slots;

    char* const buffer = static_cast<char*>(stage->buffer);
    auto* const header = reinterpret_cast<StageHeader*>(buffer);
    const auto* const slot_of = reinterpret_cast<const int32_t*>(
        buffer + offsetof(StageHeader, slot_of));
    const auto* const slot_scale = reinterpret_cast<const float*>(
        buffer + offsetof(StageHeader, slot_scale));
    auto* const route_index = reinterpret_cast<int32_t*>(
        buffer + offsetof(StageHeader, route_index));
    auto* const route_weight = reinterpret_cast<float*>(
        buffer + offsetof(StageHeader, route_weight));

    LiteRtNvidiaMoeArena view = {};
    const auto piece_at = [&](int p) {
      return stage_pieces.piece[p].expert_bytes != 0
                 ? static_cast<const void*>(buffer + stage_pieces.piece[p].dest)
                 : nullptr;
    };
    view.gate = static_cast<const uint8_t*>(piece_at(0));
    view.up = static_cast<const uint8_t*>(piece_at(1));
    view.down = static_cast<const uint8_t*>(piece_at(2));
    view.gate_scales = piece_at(3);
    view.up_scales = piece_at(4);
    view.down_scales = piece_at(5);
    view.gate_scale_max = piece_at(6);
    view.up_scale_max = piece_at(7);
    view.down_scale_max = piece_at(8);
    view.compact_scales = probe_arena.compact_scales;
    view.expert_major = 1;
    view.hidden_rot_q2 = pool->hidden_rot_q2;
    view.hidden_rot_q1 = pool->hidden_rot_q1;
    view.hidden_rot_d = pool->hidden_rot_d;
    view.weight_bits = probe_arena.weight_bits;
    view.centered = probe_arena.centered;

    const dim3 gather_grid(
        (stage_pieces.words + kStageBlockWords - 1) / kStageBlockWords,
        stage->slots);

    // Verify (2..8 rows) with group_rows enabled: runs the exact grouped MMA
    // kernels over the stage in waves of at most min(stage->slots, pool_slots)
    // unique experts so output matches resident device MoePlugin bit-for-bit.
    if (GroupsRows(*shape, probe_arena)) {
      const MoeWorkspace w = LayoutWorkspace(*shape);
      auto* route_indices = reinterpret_cast<int32_t*>(ws_bytes + w.top_indices);
      auto* route_weights = reinterpret_cast<float*>(ws_bytes + w.top_weights);
      auto* groups = reinterpret_cast<MoeGroup*>(ws_bytes + w.logits);
      auto* hidden_hi = reinterpret_cast<__nv_bfloat16*>(ws_bytes + w.hidden);
      const int pairs = shape->rows * shape->top_k;
      __nv_bfloat16* hidden_lo =
          hidden_hi + static_cast<size_t>(pairs) * shape->hidden_dim;
      auto* partial = reinterpret_cast<float*>(ws_bytes + w.partial);
      const auto* typed_act = static_cast<const __nv_bfloat16*>(activation);
      auto* typed_out = static_cast<__nv_bfloat16*>(output);

      const int effective_stride =
          logits_stride > 0 ? logits_stride : shape->experts;
      const int32_t* eff_indices =
          logits != nullptr ? route_indices : top_indices;
      const float* eff_weights =
          logits != nullptr ? route_weights : top_weights;

      LaunchRouteGroupKernel(
          /*prologue_blocks=*/1, logits, logits_fp32, renormalize,
          logits_offset, effective_stride, select_bf16_prob, route_indices,
          route_weights, eff_indices, typed_act, /*norm_scale=*/nullptr, 0.0f,
          *shape, groups, /*hi=*/nullptr, /*lo=*/nullptr, /*factors=*/nullptr,
          MoeDecodeOptEnabled() ? 1 : 0, stream);
      cudaError_t status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;

      LiteRtNvidiaMoeShape view_shape = *shape;
      view_shape.experts = stage->slots;
      const int hidden_mma_tiles = (shape->hidden_dim + kMmaTile - 1) / kMmaTile;
      const int model_mma_tiles = (shape->model_dim + kMmaTile - 1) / kMmaTile;
      const int step = std::min(stage->slots, pool->pool_slots);
      for (int g0 = 0; g0 < pairs; g0 += step) {
        const int n = std::min(step, pairs - g0);
        MoePoolStagePlanGroupsKernel<<<1, kWarpSize, 0, stream>>>(
            groups + g0, n, per_expert_scale, shape->experts, stage->slots,
            stage->sticky, pool->pool_slots, pool->pool_slot, mb, header);
        MoePoolStageGatherKernel<<<gather_grid, kStageThreads, 0, stream>>>(
            pool_pieces, static_cast<uint8_t*>(stage->buffer));
        const dim3 hidden_mma_grid(hidden_mma_tiles, n);
        const dim3 down_mma_grid(model_mma_tiles, n);
        MoeHiddenGroupedKernel<false>
            <<<hidden_mma_grid, kMmaThreads, 0, stream>>>(
                typed_act, groups + g0, nullptr, nullptr, nullptr, view,
                view_shape, hidden_hi, hidden_lo);
        MoeDownGroupedKernel<4><<<down_mma_grid, kMmaThreads, 0, stream>>>(
            hidden_hi, hidden_lo, groups + g0, eff_weights, slot_scale, view,
            view_shape, partial);
        status = cudaPeekAtLastError();
        if (status != cudaSuccess) return status;
      }
      constexpr int kCombineThreads = 256;
      MoeCombineKernel<<<dim3((shape->model_dim + kCombineThreads - 1) /
                                  kCombineThreads,
                              shape->rows),
                         kCombineThreads, 0, stream>>>(
          partial, shape->top_k, shape->model_dim, typed_out);
      return cudaPeekAtLastError();
    }

    // Decode (rows == 1) or non-grouped verify: row-by-row over the stage.
    LiteRtNvidiaMoeShape row_shape = *shape;
    row_shape.rows = 1;
    row_shape.experts = stage->slots;
    if (LayoutWorkspace(row_shape).total > LayoutWorkspace(*shape).total) {
      return cudaErrorInvalidValue;
    }
    const size_t row_bytes =
        static_cast<size_t>(shape->model_dim) * sizeof(uint16_t);
    for (int r = 0; r < shape->rows; ++r) {
      const int32_t* indices = nullptr;
      const float* weights = nullptr;
      if (logits != nullptr) {
        const size_t first = static_cast<size_t>(r) * logits_stride;
        const void* row_logits =
            logits_fp32 != 0
                ? static_cast<const void*>(static_cast<const float*>(logits) +
                                           first)
                : static_cast<const void*>(
                      static_cast<const uint16_t*>(logits) + first);
        LaunchRouteSelectKernel(row_logits, logits_fp32, /*rows=*/1,
                                shape->experts, shape->top_k, renormalize,
                                logits_offset, logits_stride, select_bf16_prob,
                                route_index, route_weight, stream);
        indices = route_index;
        weights = route_weight;
      } else {
        indices = top_indices + static_cast<size_t>(r) * shape->top_k;
        weights = top_weights + static_cast<size_t>(r) * shape->top_k;
      }
      MoePoolStagePlanRowKernel<<<1, kWarpSize, 0, stream>>>(
          indices, per_expert_scale, shape->top_k, shape->experts, stage->slots,
          stage->sticky, pool->pool_slots, pool->pool_slot, mb, header);
      MoePoolStageGatherKernel<<<gather_grid, kStageThreads, 0, stream>>>(
          pool_pieces, static_cast<uint8_t*>(stage->buffer));
      cudaError_t status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;
      status = LaunchMoeChecked(
          &row_shape, &view,
          static_cast<const char*>(activation) + r * row_bytes, slot_of,
          weights, slot_scale, /*norm_scale=*/nullptr, 0.0f, workspace,
          static_cast<char*>(output) + r * row_bytes, stream);
      if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
  }

  // Prefill (rows > 8): waves of at most `pool->pool_slots` experts per wave;
  // blocks outside the wave return at entry (wave_tile_experts[t] == -1).
  const StreamedWorkspace sw = LayoutStreamedWorkspace(*shape);
  const MoeWorkspace& w = sw.base;
  auto* route_indices = reinterpret_cast<int32_t*>(ws_bytes + w.top_indices);
  auto* route_weights = reinterpret_cast<float*>(ws_bytes + w.top_weights);
  const int32_t* eff_indices = top_indices;
  const float* eff_weights = top_weights;
  if (logits != nullptr) {
    cudaError_t status = LaunchRouteKernel(
        logits, logits_fp32, shape->rows, shape->experts, shape->top_k,
        renormalize, logits_offset, logits_stride, select_bf16_prob,
        route_indices, route_weights, stream);
    if (status != cudaSuccess) return status;
    eff_indices = route_indices;
    eff_weights = route_weights;
  }

  const int pairs = shape->rows * shape->top_k;
  const PrefillPlan prefill = PlanPrefill(*shape, probe_arena);
  const int tile_shift = prefill.tile_shift;
  const int tile_rows = 1 << tile_shift;
  const int max_tiles = prefill.max_tiles;
  const int padded = max_tiles * tile_rows;
  int32_t* counts = reinterpret_cast<int32_t*>(ws_bytes + w.counts);
  int32_t* offsets = reinterpret_cast<int32_t*>(ws_bytes + w.offsets);
  int32_t* cursors = reinterpret_cast<int32_t*>(ws_bytes + w.cursors);
  int32_t* grouped = reinterpret_cast<int32_t*>(ws_bytes + w.grouped);
  int32_t* tile_offsets = reinterpret_cast<int32_t*>(ws_bytes + w.tile_offsets);
  int32_t* tile_experts = reinterpret_cast<int32_t*>(ws_bytes + w.tile_experts);
  int32_t* row_source = reinterpret_cast<int32_t*>(ws_bytes + w.row_source);
  int32_t* row_self = reinterpret_cast<int32_t*>(ws_bytes + w.row_self);
  int32_t* pair_row = reinterpret_cast<int32_t*>(ws_bytes + w.pair_row);
  float* x_row_scale = reinterpret_cast<float*>(ws_bytes + w.row_scale);
  void* scaled_x = ws_bytes + w.scaled_x;
  auto* gemm_hidden =
      reinterpret_cast<__nv_bfloat16*>(ws_bytes + w.gemm_hidden);
  void* scaled_hidden = ws_bytes + w.scaled_hidden;
  int32_t* wave_tile_experts =
      reinterpret_cast<int32_t*>(ws_bytes + sw.wave_tile_experts);
  auto* wave_down =
      reinterpret_cast<__nv_bfloat16*>(ws_bytes + sw.wave_down);
  float* hidden_row_scale =
      reinterpret_cast<float*>(ws_bytes + sw.wave_hidden_row_scale);

  const bool unique_rows = shape->unique_rows != 0;
  cudaError_t status = cudaSuccess;
  if (prefill.fused_route) {
    MoeRouteTileKernel<<<1, kMaxExperts, 0, stream>>>(
        eff_indices, pairs, shape->experts, shape->top_k, max_tiles, tile_shift,
        unique_rows ? 1 : 0, tile_experts, row_source, row_self, pair_row);
  } else {
    status =
        cudaMemsetAsync(counts, 0, shape->experts * sizeof(int32_t), stream);
    if (status != cudaSuccess) return status;
    constexpr int kRouteThreads = 256;
    const int route_blocks = (pairs + kRouteThreads - 1) / kRouteThreads;
    MoeCountKernel<<<route_blocks, kRouteThreads, 0, stream>>>(
        eff_indices, pairs, shape->experts, counts);
    MoeScanKernel<<<1, kMaxExperts, 0, stream>>>(counts, shape->experts,
                                                 offsets, cursors);
    MoeFillKernel<<<route_blocks, kRouteThreads, 0, stream>>>(
        eff_indices, pairs, shape->experts, cursors, grouped);
    MoeTileScanKernel<<<1, kMaxExperts, 0, stream>>>(counts, shape->experts,
                                                     tile_shift, tile_offsets);
    MoeTileFillKernel<<<shape->experts + 1, tile_rows, 0, stream>>>(
        counts, offsets, grouped, tile_offsets, shape->experts, shape->top_k,
        max_tiles, tile_shift, unique_rows ? 1 : 0, tile_experts, row_source,
        row_self, pair_row);
  }
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;

  // Zero gemm_hidden and wave_down once so non-wave rows stay finite and
  // failed/missing experts contribute exact zeros (Invariant I6).
  const size_t down_rows =
      static_cast<size_t>(unique_rows ? pairs : padded);
  status = cudaMemsetAsync(
      gemm_hidden, 0,
      down_rows * static_cast<size_t>(shape->hidden_dim) * sizeof(uint16_t),
      stream);
  if (status != cudaSuccess) return status;
  status = cudaMemsetAsync(
      wave_down, 0,
      down_rows * static_cast<size_t>(shape->model_dim) * sizeof(uint16_t),
      stream);
  if (status != cudaSuccess) return status;

  // Scale input activations once; kept intact across all waves.
  status = unique_rows
               ? LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                     activation, shape->rows, shape->model_dim, nullptr, 0.0f,
                     1.0f, x_row_scale, scaled_x, stream)
               : LiteRtNvidiaLaunchGemmScaleRowsNormed(
                     activation, row_source, padded, shape->model_dim, nullptr,
                     0.0f, 1.0f, x_row_scale, scaled_x, stream);
  if (status != cudaSuccess) return status;

  const uint64_t model_row_bytes = static_cast<uint64_t>(shape->model_dim) / 2;
  const uint64_t model_scales = static_cast<uint64_t>(shape->model_dim) / kBlock;
  const uint64_t hidden_row_bytes =
      static_cast<uint64_t>(shape->hidden_dim) / 2;
  const uint64_t hidden_scales =
      static_cast<uint64_t>(shape->hidden_dim) / kBlock;
  const uint64_t scale_expert_stride =
      pool->compact_scales != 0 ? pool->pool_slot_stride
                                : pool->pool_slot_stride / 2;
  const uint64_t max_expert_stride = pool->pool_slot_stride / 2;

  const LiteRtNvidiaGroupedGemmWeights gate_up = {
      probe_arena.gate,
      probe_arena.up,
      probe_arena.gate_scales,
      probe_arena.up_scales,
      model_row_bytes,
      model_scales,
      pool->pool_slot_stride,
      scale_expert_stride,
      wave_tile_experts,
      probe_arena.gate_scale_max,
      probe_arena.up_scale_max,
      /*max_channel_stride=*/1,
      max_expert_stride,
      pool->compact_scales,
      row_source,
      /*host_memory=*/1,
      unique_rows ? 1 : 0,
      unique_rows ? row_self : nullptr,
      tile_rows,
      /*weight_bits=*/4,
      /*centered=*/0,
      shape->gate_softcap,
      shape->up_softcap};
  const LiteRtNvidiaGemmShape gate_shape = {padded, shape->model_dim,
                                            shape->hidden_dim, shape->gate, 32};

  const LiteRtNvidiaGroupedGemmWeights down_weights = {
      probe_arena.down,
      nullptr,
      probe_arena.down_scales,
      nullptr,
      hidden_row_bytes,
      hidden_scales,
      pool->pool_slot_stride,
      scale_expert_stride,
      wave_tile_experts,
      probe_arena.down_scale_max,
      nullptr,
      /*max_channel_stride=*/1,
      max_expert_stride,
      pool->compact_scales,
      unique_rows ? row_self : row_source,
      /*host_memory=*/1,
      unique_rows ? 1 : 0,
      unique_rows ? row_self : nullptr,
      tile_rows,
      /*weight_bits=*/4,
      /*centered=*/0};
  const LiteRtNvidiaGemmShape down_shape = {
      padded, shape->hidden_dim, shape->model_dim, kLiteRtNvidiaGemmGateNone,
      32};

  for (int wave_start = 0; wave_start < shape->experts;
       wave_start += pool->pool_slots) {
    const int wave_end = std::min(shape->experts, wave_start + pool->pool_slots);
    MoePoolWavePlanKernel<<<1, kMaxExperts, 0, stream>>>(
        tile_experts, max_tiles, wave_start, wave_end, pool->pool_slots,
        pool->pool_slot, mb, wave_tile_experts);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;

    status = LiteRtNvidiaLaunchBf16Int4GroupedGemm(
        &gate_shape, &gate_up, scaled_x, x_row_scale, gemm_hidden, stream);
    if (status != cudaSuccess) return status;

    bool hidden_scaled = false;
    if (unique_rows && pool->hidden_rot_q2 != nullptr &&
        pool->hidden_rot_q1 != nullptr && MoeRotationScaleFusedEnabled()) {
      status = LiteRtNvidiaLaunchMoeHiddenRotationScaled(
          gemm_hidden, pairs, shape->hidden_dim, pool->hidden_rot_d,
          pool->hidden_rot_q2, pool->hidden_rot_q1, hidden_row_scale,
          scaled_hidden, stream);
      if (status == cudaSuccess) {
        hidden_scaled = true;
      } else if (status != cudaErrorNotSupported) {
        return status;
      }
    }
    if (!hidden_scaled) {
      if (pool->hidden_rot_q2 != nullptr) {
        status = LiteRtNvidiaLaunchMoeHiddenRotation(
            gemm_hidden, kLiteRtNvidiaMoeHiddenBf16,
            unique_rows ? pairs : padded, shape->hidden_dim, pool->hidden_rot_d,
            pool->hidden_rot_q2, pool->hidden_rot_q1, stream);
        if (status != cudaSuccess) return status;
      }
      status = unique_rows
                   ? LiteRtNvidiaLaunchGemmScaleSourceRowsNormed(
                         gemm_hidden, pairs, shape->hidden_dim, nullptr, 0.0f,
                         1.0f, hidden_row_scale, scaled_hidden, stream)
                   : LiteRtNvidiaLaunchGemmScaleRows(
                         gemm_hidden, row_self, padded, shape->hidden_dim,
                         hidden_row_scale, scaled_hidden, stream);
      if (status != cudaSuccess) return status;
    }

    status = LiteRtNvidiaLaunchBf16Int4GroupedGemm(
        &down_shape, &down_weights, scaled_hidden, hidden_row_scale, wave_down,
        stream);
    if (status != cudaSuccess) return status;
  }

  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  if (VectorCombines(wave_down, typed_output)) {
    MoeGatherCombineVecKernel<<<shape->rows, kCombineVecThreads, 0, stream>>>(
        wave_down, pair_row, eff_indices, eff_weights, per_expert_scale,
        shape->top_k, shape->experts, shape->model_dim, typed_output);
    return cudaPeekAtLastError();
  }
  constexpr int kCombineThreads = 256;
  MoeGatherCombineKernel<<<dim3((shape->model_dim + kCombineThreads - 1) /
                                    kCombineThreads,
                                shape->rows),
                           kCombineThreads, 0, stream>>>(
      wave_down, pair_row, eff_indices, eff_weights, per_expert_scale,
      shape->top_k, shape->experts, shape->model_dim, typed_output);
  return cudaPeekAtLastError();
}

}  // namespace

extern "C" bool LiteRtNvidiaMoeStreamedSupports(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeSupports(shape) || pool == nullptr ||
      pool->mailbox == nullptr || pool->pool_slot == nullptr ||
      pool->pool_records == nullptr || pool->pool_slots < shape->top_k ||
      pool->pool_slots > shape->experts || pool->pool_slot_stride < 4096 ||
      (pool->pool_slot_stride % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(pool->pool_records) % 16) != 0 ||
      (pool->weight_bits != 0 && pool->weight_bits != 4) ||
      pool->centered != 0) {
    return false;
  }
  const int piece_count = pool->compact_scales != 0 ? 9 : 6;
  for (int p = 0; p < piece_count; ++p) {
    if ((pool->piece_offsets[p] % 16) != 0 ||
        pool->piece_offsets[p] >= pool->pool_slot_stride) {
      return false;
    }
  }
  if ((pool->hidden_rot_q1 != nullptr && pool->hidden_rot_q2 == nullptr) ||
      (pool->hidden_rot_q2 != nullptr &&
       !LiteRtNvidiaMoeHiddenRotationSupports(shape->hidden_dim,
                                              pool->hidden_rot_d))) {
    return false;
  }
  if (shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    if (stage == nullptr || stage->buffer == nullptr ||
        (reinterpret_cast<uintptr_t>(stage->buffer) % 256) != 0) {
      return false;
    }
    const LiteRtNvidiaMoeArena probe_arena = PoolProbeArena(*pool);
    if (LiteRtNvidiaMoeStageBytes(shape, &probe_arena, stage->slots) == 0) {
      return false;
    }
  }
  return true;
}

extern "C" size_t LiteRtNvidiaMoeStreamedWorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape) {
  if (!LiteRtNvidiaMoeSupports(shape)) return 0;
  return litert::nvidia::int4_block::LayoutStreamedWorkspace(*shape).total;
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockStreamed(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream) {
  if (top_indices == nullptr || top_weights == nullptr) {
    return cudaErrorInvalidValue;
  }
  return LaunchMoeStreamed(shape, pool, stage, activation, top_indices,
                           top_weights, /*logits=*/nullptr, 0, 0, 0, 0, 0,
                           per_expert_scale, workspace, output, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockLogitsStreamed(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoePool* pool,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const void* logits, int32_t logits_offset, int32_t logits_stride,
    int renormalize, int select_bf16_prob, int logits_fp32,
    const float* per_expert_scale, void* workspace, void* output,
    cudaStream_t stream) {
  if (logits == nullptr) return cudaErrorInvalidValue;
  return LaunchMoeStreamed(shape, pool, stage, activation, nullptr, nullptr,
                           logits, logits_offset, logits_stride, renormalize,
                           select_bf16_prob, logits_fp32, per_expert_scale,
                           workspace, output, stream);
}

extern "C" cudaError_t LiteRtNvidiaMoeStageCounters(
    const LiteRtNvidiaMoeStage* stage, uint64_t* hits, uint64_t* copies) {
  using namespace litert::nvidia::int4_block;
  if (stage == nullptr || stage->buffer == nullptr || hits == nullptr ||
      copies == nullptr) {
    return cudaErrorInvalidValue;
  }
  cudaError_t status = cudaDeviceSynchronize();
  if (status != cudaSuccess) return status;
  uint64_t counters[2] = {0, 0};
  status = cudaMemcpy(
      counters,
      static_cast<const char*>(stage->buffer) + offsetof(StageHeader, hits),
      sizeof(counters), cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) return status;
  *hits = counters[0];
  *copies = counters[1];
  return cudaSuccess;
}

extern "C" int32_t LiteRtNvidiaMoeBlockStageWaves(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    int32_t slots, int32_t slot_rows) {
  using namespace litert::nvidia::int4_block;
  if (shape == nullptr || arena == nullptr) return 0;
  const int32_t rows = shape->rows;
  const int32_t top_k = shape->top_k;
  const int32_t experts = shape->experts;
  if (rows < 1 || rows > kLiteRtNvidiaInt4BlockGemvMaxRows || top_k < 1 ||
      experts < 1 || slots < top_k ||
      slots > std::min(experts, kLiteRtNvidiaMoeStageMaxSlots)) {
    return 0;
  }
  const int32_t pairs = rows * top_k;
  if (slots >= std::min(pairs, experts)) return 1;
  const bool grouped = slot_rows == 0 && GroupsRows(*shape, *arena);
  if (grouped) return (pairs + slots - 1) / slots;
  const int32_t rows_per_wave = slots / top_k;
  return (rows + rows_per_wave - 1) / rows_per_wave;
}

extern "C" bool LiteRtNvidiaMoeBlockStagedSupports(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage) {
  using namespace litert::nvidia::int4_block;
  if (arena == nullptr || stage == nullptr || stage->buffer == nullptr ||
      reinterpret_cast<uintptr_t>(stage->buffer) % 256 != 0 ||
      !LiteRtNvidiaMoeSupports(shape) ||
      shape->rows > kLiteRtNvidiaInt4BlockGemvMaxRows ||
      shape->model_dim > kMaxRouteDim || shape->experts % 2 != 0 ||
      !Int4Experts(*arena)) {
    return false;
  }
  if (LiteRtNvidiaMoeStageBytes(shape, arena, stage->slots) == 0) return false;
  if (arena->gate == nullptr || arena->up == nullptr ||
      arena->down == nullptr || arena->gate_scales == nullptr ||
      arena->up_scales == nullptr || arena->down_scales == nullptr ||
      (arena->compact_scales != 0 &&
       (arena->gate_scale_max == nullptr || arena->up_scale_max == nullptr ||
        arena->down_scale_max == nullptr)) ||
      arena->router == nullptr || arena->router_scales == nullptr ||
      arena->dense_gate_up == nullptr ||
      arena->dense_gate_up_scales == nullptr || arena->dense_down == nullptr ||
      arena->dense_down_scales == nullptr || arena->hidden_rot_q2 != nullptr ||
      arena->hidden_rot_q1 != nullptr) {
    return false;
  }
  return true;
}

extern "C" void LiteRtNvidiaMoeStagePlanReference(
    LiteRtNvidiaMoeStagePlanState* state, const int32_t* experts_in,
    int32_t count, int32_t experts, int32_t slots, int32_t sticky,
    int32_t* slots_out) {
  using namespace litert::nvidia::int4_block;
  if (state == nullptr || slots < 1 || slots > kLiteRtNvidiaMoeStageMaxSlots ||
      count < 0 ||
      (count > 0 && (experts_in == nullptr || slots_out == nullptr))) {
    return;
  }
  int32_t copied_experts[kGroupMaxPairs];
  const int32_t* src = experts_in;
  if (count > 0 && experts_in == slots_out) {
    if (count > kGroupMaxPairs) return;
    std::memcpy(copied_experts, experts_in,
                static_cast<size_t>(count) * sizeof(int32_t));
    src = copied_experts;
  }
  const uint64_t epoch = state->epoch + 1;
  state->epoch = epoch;
  state->copy_mask = 0;
  if (sticky == 0) {
    for (int32_t s = 0; s < slots; ++s) state->tag[s] = 0;
  }
  for (int32_t i = 0; i < count; ++i) {
    const int32_t e = src[i];
    int32_t slot = -1;
    if (e >= 0 && e < experts) {
      for (int32_t s = 0; s < slots; ++s) {
        if (state->tag[s] == e + 1) {
          slot = s;
          break;
        }
      }
    }
    if (slot >= 0) state->age[slot] = epoch;
    slots_out[i] = slot;
  }
  for (int32_t i = 0; i < count; ++i) {
    const int32_t e = src[i];
    if (e < 0 || e >= experts) continue;
    int32_t slot = slots_out[i];
    if (slot < 0) {
      for (int32_t s = 0; s < slots; ++s) {
        if (state->tag[s] == e + 1) {
          slot = s;
          break;
        }
      }
    }
    if (slot >= 0) {
      ++state->hits;
    } else {
      for (int32_t s = 0; s < slots; ++s) {
        if (state->age[s] != epoch &&
            (slot < 0 || state->age[s] < state->age[slot])) {
          slot = s;
        }
      }
      if (slot < 0) {
        slots_out[i] = -1;
        continue;
      }
      state->tag[slot] = e + 1;
      state->copy_mask |= uint64_t{1} << slot;
      ++state->copies;
    }
    state->age[slot] = epoch;
    slots_out[i] = slot;
  }
}

extern "C" cudaError_t LiteRtNvidiaMoeStagePlanForTest(
    const LiteRtNvidiaMoeStage* stage, const int32_t* experts_in,
    int32_t count, int32_t experts, int32_t* slots_out,
    LiteRtNvidiaMoeStagePlanState* state_out) {
  using namespace litert::nvidia::int4_block;
  if (stage == nullptr || stage->buffer == nullptr ||
      reinterpret_cast<uintptr_t>(stage->buffer) % 256 != 0 ||
      stage->slots < 1 || stage->slots > kLiteRtNvidiaMoeStageMaxSlots ||
      count < 0 || count > kGroupMaxPairs || experts < 1 ||
      state_out == nullptr ||
      (count > 0 && (experts_in == nullptr || slots_out == nullptr))) {
    return cudaErrorInvalidValue;
  }
  int32_t* d_indices = nullptr;
  cudaError_t status = cudaSuccess;
  if (count > 0) {
    status = cudaMalloc(&d_indices, static_cast<size_t>(count) * sizeof(int32_t));
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(d_indices, experts_in,
                        static_cast<size_t>(count) * sizeof(int32_t),
                        cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      static_cast<void>(cudaFree(d_indices));
      return status;
    }
  }
  auto* const header = static_cast<StageHeader*>(stage->buffer);
  MoeStagePlanPairsKernel<<<1, kWarpSize, 0, nullptr>>>(
      d_indices, count, /*per_expert_scale=*/nullptr, experts, stage->slots,
      stage->sticky, header);
  status = cudaPeekAtLastError();
  if (status == cudaSuccess) status = cudaDeviceSynchronize();
  if (status == cudaSuccess && count > 0) {
    status = cudaMemcpy(slots_out, d_indices,
                        static_cast<size_t>(count) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost);
  }
  if (d_indices != nullptr) {
    const cudaError_t free_status = cudaFree(d_indices);
    if (status == cudaSuccess) status = free_status;
  }
  if (status != cudaSuccess) return status;
  StageHeader host_header = {};
  status = cudaMemcpy(&host_header, stage->buffer, sizeof(StageHeader),
                      cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) return status;
  state_out->epoch = host_header.epoch;
  state_out->hits = host_header.hits;
  state_out->copies = host_header.copies;
  state_out->copy_mask = host_header.copy_mask;
  std::memcpy(state_out->age, host_header.age, sizeof(state_out->age));
  std::memcpy(state_out->tag, host_header.tag, sizeof(state_out->tag));
  return cudaSuccess;
}

namespace {

// The routing of the fused launches: the router's logits into the
// workspace, then (prefill) top_indices/top_weights at its front; in decode
// the hidden kernel routes from the logits and writes them itself.
cudaError_t LaunchFusedRouting(const LiteRtNvidiaMoeShape* shape,
                               const LiteRtNvidiaMoeArena* arena,
                               const void* activation,
                               const float* router_norm_scale,
                               float router_multiplier, float norm_eps,
                               int renormalize, void* workspace,
                               cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  const MoeWorkspace w = LayoutWorkspace(*shape);
  auto* bytes = static_cast<char*>(workspace);
  auto* top_indices = reinterpret_cast<int32_t*>(bytes + w.top_indices);
  auto* top_weights = reinterpret_cast<float*>(bytes + w.top_weights);
  auto* logits = reinterpret_cast<__nv_bfloat16*>(bytes + w.logits);
  // The router's logits: the normed GEMV over a few rows, the normed GEMM
  // over many (prefill rows are a multiple of 128).
  cudaError_t status;
  if (shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    status = LaunchDenseFp32(
        static_cast<const __nv_bfloat16*>(activation), arena->router,
        static_cast<const __half*>(arena->router_scales),
        DenseNorm{router_norm_scale, norm_eps, router_multiplier}, logits,
        shape->rows, shape->model_dim, shape->experts, /*gate=*/0, stream);
  } else {
    const LiteRtNvidiaGemmShape router = {shape->rows, shape->model_dim,
                                          shape->experts,
                                          kLiteRtNvidiaGemmGateNone, 32};
    if (!LiteRtNvidiaSubbyteGemmSupports(&router)) {
      return cudaErrorInvalidValue;
    }
    status = LiteRtNvidiaLaunchBf16Int4GemmNormed(
        &router, activation, router_norm_scale, norm_eps, router_multiplier,
        arena->router, arena->router_scales, logits, bytes + w.router_gemm,
        stream);
  }
  if (status != cudaSuccess) return status;
  if (shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    // Decode: the hidden kernel routes from the logits itself; rows grouped
    // by expert, the grouped launch's prologue.
    return cudaSuccess;
  }
  return LaunchRouteKernel(logits, /*logits_fp32=*/0, shape->rows,
                           shape->experts, shape->top_k, renormalize,
                           /*logits_offset=*/0,
                           /*logits_stride=*/shape->experts,
                           /*select_bf16_prob=*/0, top_indices, top_weights,
                           stream);
}

// The logits a few rows' launch routes from (the hidden kernel in decode,
// the prologue of rows grouped by expert); prefill rows are routed already.
const __nv_bfloat16* DecodeRoutingLogits(const LiteRtNvidiaMoeShape& shape,
                                         const char* logits) {
  using namespace litert::nvidia::int4_block;
  return shape.rows <= kLiteRtNvidiaInt4BlockGemvMaxRows
             ? reinterpret_cast<const __nv_bfloat16*>(logits)
             : nullptr;
}

bool FusedArgumentsValid(const LiteRtNvidiaMoeShape* shape,
                         const LiteRtNvidiaMoeArena* arena,
                         const void* activation, const float* router_norm_scale,
                         const float* expert_norm_scale, float norm_eps,
                         void* workspace) {
  using namespace litert::nvidia::int4_block;
  // The fused launches norm the experts' input: INT4 experts only.
  return LiteRtNvidiaMoeSupports(shape) && arena != nullptr &&
         Int4Experts(*arena) && arena->router != nullptr &&
         arena->router_scales != nullptr &&
         activation != nullptr && router_norm_scale != nullptr &&
         expert_norm_scale != nullptr && norm_eps >= 0.0f &&
         workspace != nullptr && shape->model_dim <= kMaxRouteDim &&
         shape->experts % 2 == 0;
}

template <int Threads>
cudaError_t LaunchMoeBlockStaged(
    const LiteRtNvidiaMoeShape& shape, const LiteRtNvidiaMoeArena& arena,
    const LiteRtNvidiaMoeStage& stage, const __nv_bfloat16* activation,
    const float* per_expert_scale, const float* norm_scale, float norm_eps,
    int renormalize, bool slot_rows,
    const litert::nvidia::int4_block::BlockEpilogue& block, char* workspace,
    __nv_bfloat16* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  const MoeWorkspace w = LayoutWorkspace(shape);
  auto* route_indices = reinterpret_cast<int32_t*>(workspace + w.top_indices);
  auto* route_weights = reinterpret_cast<float*>(workspace + w.top_weights);
  auto* logits = reinterpret_cast<const __nv_bfloat16*>(workspace + w.logits);
  float* hidden = reinterpret_cast<float*>(workspace + w.hidden);
  float* partial = reinterpret_cast<float*>(workspace + w.partial);

  size_t stage_bytes = 0;
  StagePieces pieces = LayoutStage(shape, arena, stage.slots, &stage_bytes);
  if (stage_bytes == 0) return cudaErrorInvalidValue;
  for (int p = 0; p < kStagePieces; ++p) {
    StagePiece& piece = pieces.piece[p];
    piece.wordwise =
        piece.expert_bytes != 0 &&
                reinterpret_cast<uintptr_t>(piece.source) % 16 == 0 &&
                (pieces.expert_major != 0 || piece.row_bytes % 16 == 0)
            ? 1
            : 0;
  }
  char* const buffer = static_cast<char*>(stage.buffer);
  auto* const header = reinterpret_cast<StageHeader*>(buffer);
  const auto* const slot_scale = reinterpret_cast<const float*>(
      buffer + offsetof(StageHeader, slot_scale));
  LiteRtNvidiaMoeArena view = {};
  const auto piece_at = [&](int p) {
    return pieces.piece[p].expert_bytes != 0
               ? static_cast<const void*>(buffer + pieces.piece[p].dest)
               : nullptr;
  };
  view.gate = static_cast<const uint8_t*>(piece_at(0));
  view.up = static_cast<const uint8_t*>(piece_at(1));
  view.down = static_cast<const uint8_t*>(piece_at(2));
  view.gate_scales = piece_at(3);
  view.up_scales = piece_at(4);
  view.down_scales = piece_at(5);
  view.gate_scale_max = piece_at(6);
  view.up_scale_max = piece_at(7);
  view.down_scale_max = piece_at(8);
  view.compact_scales = arena.compact_scales;
  view.expert_major = 1;
  view.weight_bits = arena.weight_bits;
  view.centered = arena.centered;

  LiteRtNvidiaMoeShape view_shape = shape;
  view_shape.experts = stage.slots;

  const dim3 gather_grid(
      (pieces.words + kStageBlockWords - 1) / kStageBlockWords, stage.slots);
  const int hidden_tiles = (shape.hidden_dim + kTileRows - 1) / kTileRows;
  const int model_tiles = (shape.model_dim + kTileRows - 1) / kTileRows;
  constexpr int kDownThreads = 32;
  const bool moe_opt = MoeDecodeOptEnabled();
  const bool grouped = !slot_rows && GroupsRows(shape, arena);
  const int32_t waves = LiteRtNvidiaMoeBlockStageWaves(
      &shape, &arena, stage.slots, slot_rows ? 1 : 0);
  if (waves <= 0) return cudaErrorInvalidValue;

  bool block_pre_summed = false;
  if (grouped) {
    auto* groups = reinterpret_cast<MoeGroup*>(workspace + w.logits);
    const int pairs = shape.rows * shape.top_k;
    auto* norm_hi = reinterpret_cast<__nv_bfloat16*>(partial);
    __nv_bfloat16* norm_lo =
        norm_hi + static_cast<size_t>(shape.rows) * shape.model_dim;
    auto* factors = reinterpret_cast<float*>(
        norm_lo + static_cast<size_t>(shape.rows) * shape.model_dim);
    auto* hidden_hi = reinterpret_cast<__nv_bfloat16*>(hidden);
    __nv_bfloat16* hidden_lo =
        hidden_hi + static_cast<size_t>(pairs) * shape.hidden_dim;
    const bool pre_split_norm = waves == 1 && shape.top_k >= 2;
    const int prologue_blocks = pre_split_norm ? 1 + shape.rows : 1;
    LaunchRouteGroupKernel(
        prologue_blocks, logits, /*logits_fp32=*/0, renormalize,
        /*logits_offset=*/0, /*logits_stride=*/shape.experts,
        /*select_bf16_prob=*/0, route_indices, route_weights, route_indices,
        activation, norm_scale, norm_eps, shape, groups, norm_hi, norm_lo,
        factors, moe_opt ? 1 : 0, stream);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    const int hidden_mma_tiles = (shape.hidden_dim + kMmaTile - 1) / kMmaTile;
    const int model_mma_tiles = (shape.model_dim + kMmaTile - 1) / kMmaTile;
    const int step = waves == 1 ? pairs : stage.slots;
    for (int g0 = 0; g0 < pairs; g0 += step) {
      const int n = std::min(step, pairs - g0);
      MoeStagePlanGroupsKernel<<<1, kWarpSize, 0, stream>>>(
          groups + g0, n, per_expert_scale, shape.experts, stage.slots,
          stage.sticky, header);
      MoeStageGatherKernel<<<gather_grid, kStageThreads, 0, stream>>>(
          pieces, static_cast<uint8_t*>(stage.buffer));
      const dim3 hidden_mma_grid(hidden_mma_tiles, n);
      const dim3 down_mma_grid(model_mma_tiles, n);
      if (pre_split_norm) {
        MoeHiddenGroupedKernel<true>
            <<<hidden_mma_grid, kMmaThreads, 0, stream>>>(
                activation, groups + g0, norm_hi, norm_lo, factors, view,
                view_shape, hidden_hi, hidden_lo);
      } else {
        MoeHiddenGroupedInlineNormKernel
            <<<hidden_mma_grid, kMmaThreads, 0, stream>>>(
                activation, groups + g0, norm_scale, norm_eps, view, view_shape,
                hidden_hi, hidden_lo);
      }
      MoeDownGroupedKernel<4><<<down_mma_grid, kMmaThreads, 0, stream>>>(
          hidden_hi, hidden_lo, groups + g0, route_weights, slot_scale, view,
          view_shape, partial);
      status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;
    }
  } else {
    const DecodeHiddenPlan plan =
        PlanDecodeHidden<Threads>(shape, arena, /*normed=*/true);
    LaunchRouteSelectKernel(logits, /*logits_fp32=*/0, shape.rows,
                            shape.experts, shape.top_k, renormalize,
                            /*logits_offset=*/0,
                            /*logits_stride=*/shape.experts,
                            /*select_bf16_prob=*/0, route_indices,
                            route_weights, stream);
    cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
    const int rows_per_wave =
        waves == 1 ? shape.rows : (stage.slots / shape.top_k);
    for (int r0 = 0; r0 < shape.rows; r0 += rows_per_wave) {
      const int n = std::min(rows_per_wave, shape.rows - r0);
      int32_t* wave_indices =
          route_indices + static_cast<size_t>(r0) * shape.top_k;
      const float* wave_weights =
          route_weights + static_cast<size_t>(r0) * shape.top_k;
      const __nv_bfloat16* wave_act =
          activation + static_cast<size_t>(r0) * shape.model_dim;
      float* wave_hidden =
          hidden + static_cast<size_t>(r0) * shape.top_k * shape.hidden_dim;
      LiteRtNvidiaMoeShape wave_shape = view_shape;
      wave_shape.rows = n;
      MoeStagePlanPairsKernel<<<1, kWarpSize, 0, stream>>>(
          wave_indices, n * shape.top_k, per_expert_scale, shape.experts,
          stage.slots, stage.sticky, header);
      MoeStageGatherKernel<<<gather_grid, kStageThreads, 0, stream>>>(
          pieces, static_cast<uint8_t*>(stage.buffer));
      if (plan.single_pass) {
        const dim3 single_grid(shape.hidden_dim / kSinglePassTileRows,
                               n * shape.top_k);
        if (arena.compact_scales != 0) {
          MoeHiddenSinglePassKernel<Threads, true>
              <<<single_grid, Threads, 0, stream>>>(wave_act, wave_indices,
                                                    norm_scale, norm_eps, view,
                                                    wave_shape, wave_hidden);
        } else {
          MoeHiddenSinglePassKernel<Threads, false>
              <<<single_grid, Threads, 0, stream>>>(wave_act, wave_indices,
                                                    norm_scale, norm_eps, view,
                                                    wave_shape, wave_hidden);
        }
      } else {
        const dim3 hidden_grid(hidden_tiles, n * shape.top_k);
        if (arena.compact_scales != 0) {
          MoeHiddenKernel<Threads, true><<<hidden_grid, Threads, 0, stream>>>(
              wave_act, wave_indices, /*logits=*/nullptr, 0, renormalize, 0,
              shape.experts, 0, wave_indices, nullptr, norm_scale, norm_eps,
              view, wave_shape, wave_hidden);
        } else {
          MoeHiddenKernel<Threads, false><<<hidden_grid, Threads, 0, stream>>>(
              wave_act, wave_indices, /*logits=*/nullptr, 0, renormalize, 0,
              shape.experts, 0, wave_indices, nullptr, norm_scale, norm_eps,
              view, wave_shape, wave_hidden);
        }
      }
      if (moe_opt && shape.top_k <= 8) {
        const dim3 fused_down_grid(model_tiles, n);
        const int fused_threads = shape.top_k * kWarpSize;
        float* wave_partial =
            partial + static_cast<size_t>(r0) * shape.model_dim;
        // The stage's view: its codes and scales are the arena's.
        if (!TryLaunchMoeDownSlots({wave_hidden, wave_indices, wave_weights,
                                    slot_scale, view, wave_shape, wave_partial,
                                    /*output=*/nullptr},
                                   stream)) {
          if (arena.compact_scales != 0) {
            MoeDownFusedKernel<true>
                <<<fused_down_grid, fused_threads, 0, stream>>>(
                    wave_hidden, wave_indices, wave_weights, slot_scale, view,
                    wave_shape, wave_partial, /*output=*/nullptr);
          } else {
            MoeDownFusedKernel<false>
                <<<fused_down_grid, fused_threads, 0, stream>>>(
                    wave_hidden, wave_indices, wave_weights, slot_scale, view,
                    wave_shape, wave_partial, /*output=*/nullptr);
          }
        }
        block_pre_summed = true;
      } else {
        const dim3 down_grid(model_tiles, n * shape.top_k);
        float* wave_partial =
            partial + static_cast<size_t>(r0) * shape.top_k * shape.model_dim;
        if (arena.compact_scales != 0) {
          MoeDownKernel<kDownThreads, true>
              <<<down_grid, kDownThreads, 0, stream>>>(
                  wave_hidden, wave_indices, wave_weights, slot_scale, view,
                  wave_shape, wave_partial);
        } else {
          MoeDownKernel<kDownThreads, false>
              <<<down_grid, kDownThreads, 0, stream>>>(
                  wave_hidden, wave_indices, wave_weights, slot_scale, view,
                  wave_shape, wave_partial);
        }
      }
      status = cudaPeekAtLastError();
      if (status != cudaSuccess) return status;
    }
  }
  if (block_pre_summed) {
    return LaunchBlockEpilogue<false, /*kPreSummed=*/true, /*kDualSum=*/true>(
        shape, block, partial, nullptr, nullptr, route_indices, route_weights,
        per_expert_scale, output, stream);
  }
  if (moe_opt) {
    return LaunchBlockEpilogue<false, /*kPreSummed=*/false, /*kDualSum=*/true>(
        shape, block, partial, nullptr, nullptr, route_indices, route_weights,
        per_expert_scale, output, stream);
  }
  return LaunchBlockEpilogue<false>(shape, block, partial, nullptr, nullptr,
                                    route_indices, route_weights,
                                    per_expert_scale, output, stream);
}

cudaError_t LaunchMoeBlockStagedChecked(
    const LiteRtNvidiaMoeShape& shape, const LiteRtNvidiaMoeArena& arena,
    const LiteRtNvidiaMoeStage& stage, const void* activation,
    const float* per_expert_scale, const float* expert_norm_scale,
    float norm_eps, int renormalize, bool slot_rows,
    const litert::nvidia::int4_block::BlockEpilogue& epilogue, void* workspace,
    void* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  const auto* typed_activation = static_cast<const __nv_bfloat16*>(activation);
  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  auto* ws = static_cast<char*>(workspace);
  const int hidden_threads = MoeHiddenThreads(shape.model_dim);
  if (hidden_threads == kWarpSize) {
    return LaunchMoeBlockStaged<32>(shape, arena, stage, typed_activation,
                                    per_expert_scale, expert_norm_scale,
                                    norm_eps, renormalize, slot_rows, epilogue,
                                    ws, typed_output, stream);
  }
  if (hidden_threads == 2 * kWarpSize) {
    return LaunchMoeBlockStaged<64>(shape, arena, stage, typed_activation,
                                    per_expert_scale, expert_norm_scale,
                                    norm_eps, renormalize, slot_rows, epilogue,
                                    ws, typed_output, stream);
  }
  if (hidden_threads == 3 * kWarpSize) {
    return LaunchMoeBlockStaged<96>(shape, arena, stage, typed_activation,
                                    per_expert_scale, expert_norm_scale,
                                    norm_eps, renormalize, slot_rows, epilogue,
                                    ws, typed_output, stream);
  }
  return LaunchMoeBlockStaged<128>(shape, arena, stage, typed_activation,
                                   per_expert_scale, expert_norm_scale,
                                   norm_eps, renormalize, slot_rows, epilogue,
                                   ws, typed_output, stream);
}

cudaError_t LaunchMoeLayerBlockImpl(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const float* per_expert_scale, const float* router_norm_scale,
    float router_multiplier, const float* expert_norm_scale, float norm_eps,
    int renormalize, const LiteRtNvidiaMoeBlockParams* block, int slot_rows,
    void* workspace, void* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (!FusedArgumentsValid(shape, arena, activation, router_norm_scale,
                           expert_norm_scale, norm_eps, workspace) ||
      ((slot_rows != 0 || stage != nullptr) &&
       shape->rows > kLiteRtNvidiaInt4BlockGemvMaxRows) ||
      block == nullptr || block->dense_norm_scale == nullptr ||
      block->dense_post_scale == nullptr || block->moe_post_scale == nullptr ||
      block->sum_post_scale == nullptr || block->side_stream == nullptr ||
      block->fork == nullptr || block->join == nullptr ||
      arena->dense_gate_up == nullptr ||
      arena->dense_gate_up_scales == nullptr || arena->dense_down == nullptr ||
      arena->dense_down_scales == nullptr ||
      LiteRtNvidiaMoeBlockWorkspaceBytes(shape, block->dense_hidden,
                                         block->dense_gate) == 0) {
    return cudaErrorInvalidValue;
  }
  if (stage != nullptr &&
      (!LiteRtNvidiaMoeBlockStagedSupports(shape, arena, stage) ||
       per_expert_scale == nullptr || output == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const MoeWorkspace w =
      LayoutWorkspace(*shape, block->dense_hidden, block->dense_gate);
  auto* bytes = static_cast<char*>(workspace);
  auto* dense_hidden = reinterpret_cast<__nv_bfloat16*>(bytes + w.dense_hidden);
  auto* dense_out = reinterpret_cast<__nv_bfloat16*>(bytes + w.dense_out);
  const int32_t router_first_max = MoeBlockRouterFirstMaxRows();
  const bool router_first =
      shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows &&
      shape->rows <= router_first_max;
  cudaError_t status = cudaSuccess;
  if (router_first) {
    status = LaunchFusedRouting(shape, arena, activation, router_norm_scale,
                                router_multiplier, norm_eps, renormalize,
                                workspace, stream);
    if (status != cudaSuccess) return status;
  }
  // The dense feed-forward on the side stream, from the fork.
  status = cudaEventRecord(block->fork, stream);
  if (status != cudaSuccess) return status;
  status = cudaStreamWaitEvent(block->side_stream, block->fork, 0);
  if (status != cudaSuccess) return status;
  {
    const ScopedBlockDenseTileRows dense_tile_guard(
        shape->rows == 1 ? MoeBlockDenseTileRowsSetting() : 0);
    if (slot_rows != 0) {
      status = LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
          activation, arena->dense_gate_up, arena->dense_gate_up_scales,
          block->dense_norm_scale, norm_eps, 1.0f, dense_hidden, shape->rows,
          shape->model_dim, block->dense_hidden, block->dense_gate,
          block->side_stream);
      if (status == cudaSuccess) {
        status = LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
            dense_hidden, arena->dense_down, arena->dense_down_scales, nullptr,
            0.0f, 1.0f, dense_out, shape->rows, block->dense_hidden,
            shape->model_dim, 0, block->side_stream);
      }
    } else if (shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
      status = LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
          activation, arena->dense_gate_up, arena->dense_gate_up_scales,
          block->dense_norm_scale, norm_eps, 1.0f, dense_hidden, shape->rows,
          shape->model_dim, block->dense_hidden, block->dense_gate,
          block->side_stream);
      if (status == cudaSuccess) {
        status = LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
            dense_hidden, arena->dense_down, arena->dense_down_scales,
            dense_out, shape->rows, block->dense_hidden, shape->model_dim, 0,
            block->side_stream);
      }
    } else {
      const LiteRtNvidiaGemmShape gate_shape = {shape->rows, shape->model_dim,
                                                block->dense_hidden,
                                                block->dense_gate, 32};
      const LiteRtNvidiaGemmShape down_shape = {shape->rows, block->dense_hidden,
                                                shape->model_dim,
                                                kLiteRtNvidiaGemmGateNone, 32};
      status = LiteRtNvidiaLaunchBf16Int4GemmNormed(
          &gate_shape, activation, block->dense_norm_scale, norm_eps, 1.0f,
          arena->dense_gate_up, arena->dense_gate_up_scales, dense_hidden,
          bytes + w.dense_gemm, block->side_stream);
      if (status == cudaSuccess) {
        status = LiteRtNvidiaLaunchBf16Int4Gemm(
            &down_shape, dense_hidden, arena->dense_down,
            arena->dense_down_scales, dense_out, bytes + w.dense_gemm,
            block->side_stream);
      }
    }
  }
  if (status != cudaSuccess) return status;
  status = cudaEventRecord(block->join, block->side_stream);
  if (status != cudaSuccess) return status;
  // The routing and the experts here; the epilogue waits for the join.
  if (!router_first) {
    status = LaunchFusedRouting(shape, arena, activation, router_norm_scale,
                                router_multiplier, norm_eps, renormalize,
                                workspace, stream);
    if (status != cudaSuccess) return status;
  }
  const BlockEpilogue epilogue{block,
                               static_cast<const __nv_bfloat16*>(activation),
                               dense_out, norm_eps};
  if (stage != nullptr) {
    return LaunchMoeBlockStagedChecked(
        *shape, *arena, *stage, activation, per_expert_scale, expert_norm_scale,
        norm_eps, renormalize, slot_rows != 0, epilogue, workspace, output,
        stream);
  }
  if (slot_rows != 0) {
    LiteRtNvidiaMoeArena row_arena = *arena;
    row_arena.group_rows = 0;
    return LaunchMoeChecked(
        shape, &row_arena, activation,
        reinterpret_cast<const int32_t*>(bytes + w.top_indices),
        reinterpret_cast<const float*>(bytes + w.top_weights), per_expert_scale,
        expert_norm_scale, norm_eps, workspace, output, stream, &epilogue,
        DecodeRoutingLogits(*shape, bytes + w.logits), renormalize);
  }
  return LaunchMoeChecked(
      shape, arena, activation,
      reinterpret_cast<const int32_t*>(bytes + w.top_indices),
      reinterpret_cast<const float*>(bytes + w.top_weights), per_expert_scale,
      expert_norm_scale, norm_eps, workspace, output, stream, &epilogue,
      DecodeRoutingLogits(*shape, bytes + w.logits), renormalize);
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt4BlockFused(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* per_expert_scale,
    const float* router_norm_scale, float router_multiplier,
    const float* expert_norm_scale, float norm_eps, int renormalize,
    void* workspace, void* output, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (!FusedArgumentsValid(shape, arena, activation, router_norm_scale,
                           expert_norm_scale, norm_eps, workspace)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t status = LaunchFusedRouting(
      shape, arena, activation, router_norm_scale, router_multiplier, norm_eps,
      renormalize, workspace, stream);
  if (status != cudaSuccess) return status;
  const MoeWorkspace w = LayoutWorkspace(*shape);
  auto* bytes = static_cast<char*>(workspace);
  return LaunchMoeChecked(
      shape, arena, activation,
      reinterpret_cast<const int32_t*>(bytes + w.top_indices),
      reinterpret_cast<const float*>(bytes + w.top_weights), per_expert_scale,
      expert_norm_scale, norm_eps, workspace, output, stream,
      /*block=*/nullptr, DecodeRoutingLogits(*shape, bytes + w.logits),
      renormalize);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeLayerBlock(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* per_expert_scale,
    const float* router_norm_scale, float router_multiplier,
    const float* expert_norm_scale, float norm_eps, int renormalize,
    const LiteRtNvidiaMoeBlockParams* block, void* workspace, void* output,
    cudaStream_t stream) {
  return LaunchMoeLayerBlockImpl(
      shape, arena, /*stage=*/nullptr, activation, per_expert_scale,
      router_norm_scale, router_multiplier, expert_norm_scale, norm_eps,
      renormalize, block, /*slot_rows=*/0, workspace, output, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeLayerBlockSlotRows(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* activation, const float* per_expert_scale,
    const float* router_norm_scale, float router_multiplier,
    const float* expert_norm_scale, float norm_eps, int renormalize,
    const LiteRtNvidiaMoeBlockParams* block, void* workspace, void* output,
    cudaStream_t stream) {
  return LaunchMoeLayerBlockImpl(
      shape, arena, /*stage=*/nullptr, activation, per_expert_scale,
      router_norm_scale, router_multiplier, expert_norm_scale, norm_eps,
      renormalize, block, /*slot_rows=*/1, workspace, output, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeLayerBlockStaged(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const LiteRtNvidiaMoeStage* stage, const void* activation,
    const float* per_expert_scale, const float* router_norm_scale,
    float router_multiplier, const float* expert_norm_scale, float norm_eps,
    int renormalize, const LiteRtNvidiaMoeBlockParams* block, int slot_rows,
    void* workspace, void* output, cudaStream_t stream) {
  if (stage == nullptr) return cudaErrorInvalidValue;
  return LaunchMoeLayerBlockImpl(
      shape, arena, stage, activation, per_expert_scale, router_norm_scale,
      router_multiplier, expert_norm_scale, norm_eps, renormalize, block,
      slot_rows, workspace, output, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4BlockGemvRows(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int rows, int input_size, int output_size, int gate,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
      activation, packed_weights, scales, nullptr, 0.0f, 1.0f, output, rows,
      input_size, output_size, gate, stream);
}

namespace {

bool ValidRowsLaunch(const void* activation, const uint8_t* packed_weights,
                     const void* scales, const float* norm_scale,
                     float norm_eps, const void* output, int rows,
                     int input_size, int output_size, int gate) {
  using namespace litert::nvidia::int4_block;
  return !(activation == nullptr || packed_weights == nullptr ||
           scales == nullptr || output == nullptr || rows <= 0 ||
           rows > kLiteRtNvidiaInt4BlockGemvMaxRows || input_size <= 0 ||
           input_size % kBlock != 0 || output_size <= 0 || gate < 0 ||
           gate > 3 || (norm_scale != nullptr && norm_eps < 0.0f));
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int rows, int input_size, int output_size, int gate,
    cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (!ValidRowsLaunch(activation, packed_weights, scales, norm_scale, norm_eps,
                       output, rows, input_size, output_size, gate)) {
    return cudaErrorInvalidValue;
  }
  // DenseKernel keeps each row's accumulation in the order of a row alone.
  const DenseNorm norm = {norm_scale, norm_eps, norm_multiplier};
  return LaunchDenseFp32(static_cast<const __nv_bfloat16*>(activation),
                         packed_weights, static_cast<const __half*>(scales),
                         norm, static_cast<__nv_bfloat16*>(output), rows,
                         input_size, output_size, gate, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int rows, int input_size, int output_size, int gate,
    cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (activation == nullptr || packed_weights == nullptr || scales == nullptr ||
      output == nullptr || rows <= 0 ||
      rows > kLiteRtNvidiaInt4BlockGemvMaxRows || input_size <= 0 ||
      input_size % kBlock != 0 || output_size <= 0 || gate < 0 || gate > 3 ||
      (norm_scale != nullptr && norm_eps < 0.0f)) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_activation = static_cast<const __nv_bfloat16*>(activation);
  const auto* typed_scales = static_cast<const __half*>(scales);
  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  const DenseNorm norm = {norm_scale, norm_eps, norm_multiplier};
  if (rows >= 2) {
    return LaunchDenseMma(typed_activation, packed_weights, typed_scales, norm,
                          typed_output, rows, input_size, output_size, gate,
                          stream);
  }
  return LaunchDenseFp32(typed_activation, packed_weights, typed_scales, norm,
                         typed_output, rows, input_size, output_size, gate,
                         stream);
}

// Test-only runtime override (`mode < 0` clears to the init env setting).
extern "C" void LiteRtNvidiaSetMoeDecodeOptOverrideForTest(int32_t mode) {
  litert::nvidia::int4_block::g_moe_decode_opt_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeTwoWarpTierOverrideForTest(int32_t mode) {
  litert::nvidia::int4_block::g_moe_two_warp_tier_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeInt2DualOverrideForTest(int32_t mode) {
  litert::nvidia::int4_block::g_moe_int2_dual_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeInt4DualOverrideForTest(int32_t mode) {
  litert::nvidia::int4_block::g_moe_int4_dual_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeDualSubTilesOverrideForTest(
    int32_t sub_tiles) {
  litert::nvidia::int4_block::g_moe_dual_sub_tiles_override.store(
      sub_tiles, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoePrefillFusedRouteOverrideForTest(
    int32_t mode) {
  litert::nvidia::int4_block::g_moe_prefill_fused_route_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeRotationScaleFusedOverrideForTest(
    int32_t mode) {
  litert::nvidia::int4_block::g_moe_rotation_scale_fused_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeCombineVectorOverrideForTest(int32_t mode) {
  litert::nvidia::int4_block::g_moe_combine_vector_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" bool LiteRtNvidiaMoePrefillPlanForTest(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    const void* workspace, const void* output,
    LiteRtNvidiaMoePrefillPlan* plan) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeSupports(shape) || arena == nullptr ||
      workspace == nullptr || output == nullptr || plan == nullptr ||
      shape->rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
    return false;
  }
  const MoeWorkspace w = LayoutWorkspace(*shape);
  const PrefillPlan prefill = PlanPrefill(*shape, *arena);
  plan->fused_route = prefill.fused_route ? 1 : 0;
  plan->vector_combine =
      VectorCombines(static_cast<const char*>(workspace) + w.scaled_x, output)
          ? 1
          : 0;
  plan->tile_rows = 1 << prefill.tile_shift;
  plan->max_tiles = prefill.max_tiles;
  plan->tile_experts = w.tile_experts;
  plan->row_source = w.row_source;
  plan->row_self = w.row_self;
  plan->pair_row = w.pair_row;
  return true;
}

extern "C" void LiteRtNvidiaResetMoeDualOccupancyForTest(void) {
  litert::nvidia::int4_block::g_moe_dual_occupancy_epoch.fetch_add(
      1, std::memory_order_acq_rel);
}

extern "C" int32_t LiteRtNvidiaMoeDualHiddenSubTilesForTest(
    const LiteRtNvidiaMoeShape* shape, const LiteRtNvidiaMoeArena* arena,
    int32_t normed) {
  using namespace litert::nvidia::int4_block;
  if (!LiteRtNvidiaMoeSupports(shape) || arena == nullptr ||
      shape->rows > kLiteRtNvidiaInt4BlockGemvMaxRows ||
      GroupsRows(*shape, *arena)) {
    return 0;
  }
  switch (MoeHiddenThreads(shape->model_dim)) {
    case 32:
      return PlanDecodeHidden<32>(*shape, *arena, normed != 0).dual_sub_tiles;
    case 64:
      return PlanDecodeHidden<64>(*shape, *arena, normed != 0).dual_sub_tiles;
    case 96:
      return PlanDecodeHidden<96>(*shape, *arena, normed != 0).dual_sub_tiles;
    default:
      return PlanDecodeHidden<128>(*shape, *arena, normed != 0).dual_sub_tiles;
  }
}

extern "C" void LiteRtNvidiaSetGemvAdaptiveTilesOverrideForTest(int32_t mode) {
  litert::nvidia::int4_block::g_gemv_adaptive_tiles_override.store(
      mode, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetDenseTileRowsOverrideForTest(int32_t tile_rows) {
  litert::nvidia::int4_block::g_dense_tile_rows_override.store(
      tile_rows, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetGemvNarrowTileRowsOverrideForTest(
    int32_t tile_rows) {
  litert::nvidia::int4_block::g_gemv_narrow_tile_rows_override.store(
      tile_rows, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeBlockDenseTileRowsOverrideForTest(
    int32_t tile_rows) {
  litert::nvidia::int4_block::g_moe_block_dense_tile_rows_override.store(
      tile_rows, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetMoeBlockRouterFirstOverrideForTest(
    int32_t max_rows) {
  litert::nvidia::int4_block::g_moe_block_router_first_override.store(
      max_rows, std::memory_order_relaxed);
}

// Test-only MMA variant launcher for evaluating kWarps in {2, 4} and
// deterministic splits in {1, 2, 4} on non-normed non-gated dense GEMV.
extern "C" cudaError_t LiteRtNvidiaLaunchDenseMmaVariantForTest(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, void* workspace, int rows, int input_size, int output_size,
    int warps, int splits, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (activation == nullptr || packed_weights == nullptr || scales == nullptr ||
      output == nullptr || rows <= 0 ||
      rows > kLiteRtNvidiaInt4BlockGemvMaxRows || input_size <= 0 ||
      input_size % kBlock != 0 || output_size <= 0 ||
      (warps != 2 && warps != 4) ||
      (splits != 1 && splits != 2 && splits != 4) ||
      (splits > 1 && workspace == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_act = static_cast<const __nv_bfloat16*>(activation);
  const auto* typed_scales = static_cast<const __half*>(scales);
  auto* typed_out = static_cast<__nv_bfloat16*>(output);
  const int n_tiles = (output_size + kMmaTile - 1) / kMmaTile;
  if (splits == 1 && warps == 4) {
    DenseMmaKernel<0, false><<<n_tiles, kMmaThreads, 0, stream>>>(
        typed_act, packed_weights, typed_scales, nullptr, 0.0f, 1.0f, typed_out,
        rows, input_size, output_size);
    return cudaPeekAtLastError();
  }
  auto* partial = splits > 1 ? static_cast<float*>(workspace) : nullptr;
  const dim3 grid = splits > 1 ? dim3(n_tiles, splits) : dim3(n_tiles);
  if (warps == 2) {
    DenseMmaEvalKernel<2, false><<<grid, 2 * kWarpSize, 0, stream>>>(
        typed_act, nullptr, nullptr, packed_weights, typed_scales, typed_out,
        partial, rows, input_size, output_size, splits);
  } else {
    DenseMmaEvalKernel<4, false><<<grid, 4 * kWarpSize, 0, stream>>>(
        typed_act, nullptr, nullptr, packed_weights, typed_scales, typed_out,
        partial, rows, input_size, output_size, splits);
  }
  const cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess || splits == 1) return status;
  const size_t elements = static_cast<size_t>(rows) * output_size;
  const int reduce_grid = static_cast<int>((elements + 255) / 256);
  DenseMmaSplitKReduceKernel<<<reduce_grid, 256, 0, stream>>>(
      partial, nullptr, typed_out, output_size, elements, splits);
  return cudaPeekAtLastError();
}

extern "C" size_t LiteRtNvidiaDenseMmaPreNormVariantWorkspaceBytesForTest(
    int rows, int input_size, int output_size, int splits) {
  if (rows <= 0 || input_size <= 0 || output_size <= 0) {
    return 0;
  }
  const size_t act_bytes =
      ((static_cast<size_t>(rows) * input_size * sizeof(uint16_t) + 15) / 16) *
      16;
  const size_t factor_bytes =
      ((static_cast<size_t>(rows) * sizeof(float) + 15) / 16) * 16;
  const size_t partial_bytes =
      splits > 1
          ? static_cast<size_t>(splits) * rows * output_size * sizeof(float)
          : 0;
  return 2 * act_bytes + factor_bytes + partial_bytes;
}

extern "C" cudaError_t LiteRtNvidiaLaunchDenseMmaPreNormVariantForTest(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, void* workspace, int rows, int input_size, int output_size,
    int warps, int splits, cudaStream_t stream) {
  using namespace litert::nvidia::int4_block;
  if (activation == nullptr || packed_weights == nullptr || scales == nullptr ||
      norm_scale == nullptr || norm_eps < 0.0f || output == nullptr ||
      workspace == nullptr || rows <= 0 ||
      rows > kLiteRtNvidiaInt4BlockGemvMaxRows || input_size <= 0 ||
      input_size % kBlock != 0 || output_size <= 0 ||
      (warps != 2 && warps != 4) ||
      (splits != 1 && splits != 2 && splits != 4)) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_act = static_cast<const __nv_bfloat16*>(activation);
  const auto* typed_scales = static_cast<const __half*>(scales);
  auto* typed_out = static_cast<__nv_bfloat16*>(output);
  auto* ws_bytes = static_cast<char*>(workspace);
  const size_t act_bytes =
      ((static_cast<size_t>(rows) * input_size * sizeof(uint16_t) + 15) / 16) *
      16;
  const size_t factor_bytes =
      ((static_cast<size_t>(rows) * sizeof(float) + 15) / 16) * 16;
  auto* act_hi = reinterpret_cast<__nv_bfloat16*>(ws_bytes);
  auto* act_lo = reinterpret_cast<__nv_bfloat16*>(ws_bytes + act_bytes);
  auto* factors = reinterpret_cast<float*>(ws_bytes + 2 * act_bytes);
  auto* partial =
      splits > 1
          ? reinterpret_cast<float*>(ws_bytes + 2 * act_bytes + factor_bytes)
          : nullptr;
  DensePreNormSplitKernel<<<rows, kMmaThreads, 0, stream>>>(
      typed_act, norm_scale, norm_eps, norm_multiplier, act_hi, act_lo, factors,
      rows, input_size);
  cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;
  const int n_tiles = (output_size + kMmaTile - 1) / kMmaTile;
  const dim3 grid = splits > 1 ? dim3(n_tiles, splits) : dim3(n_tiles);
  if (warps == 2) {
    DenseMmaEvalKernel<2, true><<<grid, 2 * kWarpSize, 0, stream>>>(
        act_hi, act_lo, factors, packed_weights, typed_scales, typed_out,
        partial, rows, input_size, output_size, splits);
  } else {
    DenseMmaEvalKernel<4, true><<<grid, 4 * kWarpSize, 0, stream>>>(
        act_hi, act_lo, factors, packed_weights, typed_scales, typed_out,
        partial, rows, input_size, output_size, splits);
  }
  status = cudaPeekAtLastError();
  if (status != cudaSuccess || splits == 1) return status;
  const size_t elements = static_cast<size_t>(rows) * output_size;
  const int reduce_grid = static_cast<int>((elements + 255) / 256);
  DenseMmaSplitKReduceKernel<<<reduce_grid, 256, 0, stream>>>(
      partial, factors, typed_out, output_size, elements, splits);
  return cudaPeekAtLastError();
}
