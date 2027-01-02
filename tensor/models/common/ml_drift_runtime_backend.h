/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_RUNTIME_BACKEND_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_RUNTIME_BACKEND_H_

// Generic ML Drift (GPU) implementation of `RuntimeBackend<Config>`, over the
// platform's native GPU API (OpenCL; Metal on Apple platforms) or WebGPU
// (`MlDriftBackendOptions::gpu_api`).
//
// Parameterized by the same `ModelTraits` type as `XnnpackRuntimeBackend`:
//
//   struct MyModelTraits {
//     using Config = my_model::Config;
//     static DecoderLayout Layout(const Config& config);
//     template <class Tag>
//     static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
//         const Config& config, TensorMapping& weights,
//         int seq_len, int cache_len);
//   };
//
// Allocates GPU-resident state tensors (`key_caches`, `value_caches`,
// `conv_states`, `recurrent_states`) driven by `DecoderLayout` (supporting
// `kKvCache`, `kConvRecurrent`, and `kShortConv` layers), binds them zero-copy
// via `ExternalTensorsInfo::immutable_tensors`, and executes prefill and decode
// on the GPU command queue without host <-> device state copies.
//
// The attention masks and RoPE tables are generated on device on Metal
// (`SupportsDeviceMaskAndRope()` is true on Metal and false on OpenCL/Vulkan).
// When false, every pass uploads the host-generated head inputs of
// `FlattenInputs`, including the local mask and RoPE tables of layouts with
// `DecoderLayout::HasLocalAttentionInputs()`.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {

struct MlDriftBackendOptions {
  // GPU API that ML Drift runs on.
  enum class GpuApi {
    // The platform's native API (Metal on Apple platforms, OpenCL elsewhere),
    // unless `LRT_GPU_API=webgpu` selects WebGPU.
    kAuto,
    // The platform's native API: Metal on Apple platforms, OpenCL elsewhere.
    kNative,
    // WebGPU (Dawn: D3D12 on Windows, Vulkan on Linux), where it is compiled
    // in (`internal::MlDriftWebGpuCompiledIn()`).
    kWebGpu,
  };
  GpuApi gpu_api = GpuApi::kAuto;
  // When true, uses FP16 activations and state tensors with FP32 accumulation
  // (`CalculationsPrecision::kF32F16`), halving activation, KV-cache, and
  // recurrent/short-conv state memory bandwidth. When false, uses full FP32
  // (`CalculationsPrecision::kF32`).
  bool use_fp16 = false;
  // When true, ML Drift may run large quantized FullyConnected layers (e.g.
  // the long-prefill per-block INT8 FullyConnecteds) with dynamically
  // INT8-quantized activations and INT8 dot products (also enabled by
  // `LRT_ALLOW_8BIT_CONVS=1`).
  bool allow_8bit_convs = false;
  // Optional filesystem path for persisting compiled OpenCL program binaries
  // across process invocations (`ml_drift::cl::ProgramCache` serialization),
  // or, on WebGPU, the Dawn blob cache of compiled pipelines.
  // When empty, falls back to the `LRT_GPU_PROGRAM_CACHE_PATH` environment
  // variable if set.
  std::string program_cache_path;
  // When true, ML Drift rearranges the constant INT4 / INT8 / INT2
  // FullyConnected weights into their kernel layouts on the GPU instead of on
  // the CPU, where ML Drift supports it (OpenCL on GPUs other than Mali,
  // PowerVR and Broadcom; see `CompiledMlDriftModelRunner::
  // SetConvertWeightsOnGpu`). Same packed bytes as the CPU path; faster
  // compilation and lower peak host memory. Off by default.
  bool convert_weights_on_gpu = false;
  // Optional file for persisting the packed (GPU layout) constant weights
  // across process invocations (OpenCL; empty = disabled, the default): the
  // first run writes the weights it packed (or converted on the GPU, see
  // `convert_weights_on_gpu`) after its first compiled pass, later runs load
  // them instead of packing / converting. Rebuilt when missing, corrupt, or
  // written for another model token, GPU, driver or option set. Costs disk
  // space of about the packed weights.
  std::string weight_cache_path;
  // Identifies the model weights for `weight_cache_path`; must change whenever
  // the weights do (e.g. a fingerprint of the checkpoint files).
  std::string weight_cache_model_token;
  // On Windows hybrid CPUs (P-core + E-core), disables EcoQoS execution-speed
  // throttling and softly prefers P-cores (`SetThreadSelectedCpuSets`) while
  // enqueuing OpenCL passes, restoring the caller's CPU-set selection on exit.
  // Overridable via `LRT_PREFER_PERF_CORES=0` / `=1`.
  bool prefer_performance_cores = true;
};

// The `MlDriftBackendOptions::GpuApi` of `DecoderOptions::gpu_api`, for the
// model decoders that create an `MlDriftRuntimeBackend`.
inline MlDriftBackendOptions::GpuApi ToMlDriftGpuApi(DecoderGpuApi gpu_api) {
  switch (gpu_api) {
    case DecoderGpuApi::kNative:
      return MlDriftBackendOptions::GpuApi::kNative;
    case DecoderGpuApi::kWebGpu:
      return MlDriftBackendOptions::GpuApi::kWebGpu;
    case DecoderGpuApi::kAuto:
      break;
  }
  return MlDriftBackendOptions::GpuApi::kAuto;
}

struct MlDriftDeviceState;
struct MlDriftWebGpuDeviceState;

namespace internal {

std::shared_ptr<MlDriftDeviceState> CreateMlDriftDeviceState(
    const MlDriftBackendOptions& options);

void SetMlDriftPerformanceReporting(MlDriftDeviceState& state, bool enabled);

absl::Status CheckMlDriftAvailable();

absl::Status ResetMlDriftDeviceState(const DecoderLayout& layout,
                                     int max_seq_len,
                                     MlDriftDeviceState* state);
absl::StatusOr<bool> TryCopyMlDriftDeviceConvRecurrentStates(
    MlDriftDeviceState* state,
    absl::Span<const std::pair<int, int>> src_to_dst_layers);

absl::Status PrepareMlDriftDeviceStateForCompile(const DecoderLayout& layout,
                                                 int cache_len,
                                                 MlDriftDeviceState* state);

// True when a pass of `seq_len` tokens over `cache_len` cached ones should
// write its keys / values into the device KV caches in the graph
// (`ForwardGraphOptions::kv_cache_writes`): cached passes (`seq_len >= 1`) that
// run on the device state, unless `LRT_FUSED_KV_WRITE=0` (`=1` forces it where
// supported). Individual decode-only models may still gate on `seq_len == 1`.
bool UseMlDriftKvCacheWrites(const DecoderLayout& layout, int seq_len,
                             int cache_len, const MlDriftDeviceState* state);

absl::StatusOr<std::unique_ptr<ForwardPass>> CompileMlDriftLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftDeviceState> state);

// Opaque handle to a pass whose graph lowering and weight preparation ran on
// the main thread and whose GPU model build / shader compilation can be
// finalized concurrently across passes by `FinalizeMlDriftLayoutPasses`.
struct PreparedMlDriftPass {
  virtual ~PreparedMlDriftPass() = default;
};

// True when the backend supports two-phase parallel compilation via
// `PrepareMlDriftLayoutPass` + `FinalizeMlDriftLayoutPasses` (Metal unless
// disabled by `LRT_METAL_PARALLEL_COMPILE=0`; false on OpenCL).
bool SupportsParallelMlDriftCompile();

absl::StatusOr<std::unique_ptr<PreparedMlDriftPass>> PrepareMlDriftLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftDeviceState> state);

absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>>
FinalizeMlDriftLayoutPasses(
    std::vector<std::unique_ptr<PreparedMlDriftPass>> prepared,
    std::shared_ptr<MlDriftDeviceState> state);

// Aborts any in-progress persistent weight cache build/append on `state` after
// a batch compilation failure.
void AbortMlDriftWeightCache(MlDriftDeviceState* state);

// Brackets the sequential compilation of a `CompileBatch` on `state`: the
// persistent weight cache is written once at the end of the batch instead of
// after each pass, so weights that only a later pass uploads don't need a
// (full file rewriting) `PersistentWeightCache::Append`. No-ops on Metal,
// which compiles batches in parallel unless `LRT_METAL_PARALLEL_COMPILE=0`.
void BeginMlDriftCompileBatch(MlDriftDeviceState* state);
void EndMlDriftCompileBatch(MlDriftDeviceState* state);

// RAII session wrapping a pass's `TensorMapping` during `BuildForwardGraph`:
// - disables `Scope::BindTensor` strong leaf retention and `LazyTensorMapping`
//   caching so dead unfused `q/k/v/gate/up` host buffers free layer-by-layer;
// - serves bufferless stubs for weights already resident in
//   `MlDriftDeviceState::shared_weights` (plus tiny <= 64 KB constants such as
//   norm weights) on subsequent passes, avoiding multi-GB checkpoint
//   re-unpacking and re-concatenation;
// - promotes newly uploaded GPU weights into stubs once `Commit()` is called.
class MlDriftCompileWeightSession {
 public:
  MlDriftCompileWeightSession(
      MlDriftDeviceState* state,
      ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix);
  ~MlDriftCompileWeightSession();

  MlDriftCompileWeightSession(const MlDriftCompileWeightSession&) = delete;
  MlDriftCompileWeightSession& operator=(const MlDriftCompileWeightSession&) =
      delete;

  ::litert::tensor::examples::TensorMapping& mapping();
  void Commit();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

size_t MlDriftWeightsCacheHits(const MlDriftDeviceState* state);
size_t MlDriftWeightsCacheInserts(const MlDriftDeviceState* state);
void MlDriftPreloadWeightCache(MlDriftDeviceState* state);
bool MlDriftHasPreloadedWeight(const MlDriftDeviceState* state,
                               absl::string_view name);
void MlDriftSharePreloadedWeights(const MlDriftDeviceState* src,
                                  MlDriftDeviceState* dst,
                                  absl::string_view weight_name);
bool MlDriftSupportsDeviceMaskAndRope();
// True when `state` has a `weight_cache_path` configured, has not yet opened
// its persistent weight cache, and still needs a `weight_cache_model_token`.
bool MlDriftNeedsWeightCacheModelToken(const MlDriftDeviceState* state);
// Derives and latches a deterministic content-based `weight_cache_model_token`
// from `layout` and `output_handles` (without materializing lazy buffers) when
// `MlDriftNeedsWeightCacheModelToken(state)` is true.
void EnsureMlDriftWeightCacheModelToken(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles,
    MlDriftDeviceState* state);

#if !defined(__APPLE__)
// Test helpers exposing the OpenCL program cache file reader/writer without
// requiring an OpenCL device.
absl::StatusOr<std::vector<uint8_t>> ReadProgramCacheFileForTesting(
    const std::string& path);
absl::Status WriteProgramCacheFileForTesting(const std::string& path,
                                             absl::Span<const uint8_t> data);

// Test helper that uploads `[1, 1, rows, channels]` row-major `logits` into an
// OpenCL tensor (`kTexture2D` when `texture2d` is true, else `kBuffer`) with
// the requested CC4 layout and FP16 precision, then runs GPU argmax on `state`.
absl::StatusOr<ForwardOutputs> RunGpuArgMaxForTesting(
    MlDriftDeviceState* state, absl::Span<const float> logits, int rows,
    int channels, bool texture2d, bool cc4_layout, bool fp16,
    bool last_token_logits_only);

// Test helper that uploads `[1, 1, 1, logits.size()]` `logits` into an OpenCL
// buffer tensor (FP16 when `fp16` is true, else FP32) and runs GPU top-`k`.
absl::Status RunGpuTopKForTesting(MlDriftDeviceState* state,
                                  absl::Span<const float> logits, int k,
                                  bool fp16, std::vector<float>* top_values,
                                  std::vector<int>* top_tokens);

// Test helper that allocates `src` (`[1, src_h, src_w, src_c]`) and `dst`
// (`[1, dst_h, dst_w, dst_c]`) OpenCL tensors (`kTexture2D` or `kBuffer`),
// uploads `src_values` to `src`, calls `CopyGpuTensorFull`, and downloads `dst`
// as row-major floats.
absl::StatusOr<std::vector<float>> CopyGpuTensorFullForTesting(
    MlDriftDeviceState* state, absl::Span<const float> src_values, int src_h,
    int src_w, int src_c, bool src_texture2d, int dst_h, int dst_w, int dst_c,
    bool dst_texture2d);

// Test helper that allocates a `kTexture2D` (`[1, image_h, image_w, image_c]`)
// and a `kBuffer` (`[1, buffer_h, buffer_w, buffer_c]`) OpenCL tensor and calls
// `CopyImageBufferColumns`.
absl::Status CopyImageBufferColumnsForTesting(MlDriftDeviceState* state,
                                              int image_h, int image_w,
                                              int image_c, int buffer_h,
                                              int buffer_w, int buffer_c,
                                              bool image_to_buffer, int image_x,
                                              int buffer_x, int width);

// Test helper that allocates a `[b, h, w, c]` OpenCL tensor (`kFloat16` or
// `kFloat32`, `kTexture2D` or `kBuffer`), uploads `src` via `UploadFloatInput`,
// and downloads the tensor back as row-major floats.
absl::StatusOr<std::vector<float>> UploadFloatInputForTesting(
    MlDriftDeviceState* state, absl::Span<const float> src, int b, int h, int w,
    int c, bool fp16, bool texture2d);
#else
// Test helpers exposing Metal host row packing
// (`[w, c]` -> `[ceil(c/4), w, 4]`) for FP32 and FP16 (returning raw IEEE 754
// binary16 bits).
void PackMetalRowFloat32ForTesting(absl::Span<const float> src, int w, int c,
                                   absl::Span<float> dst);
void PackMetalRowFloat16ForTesting(absl::Span<const float> src, int w, int c,
                                   absl::Span<uint16_t> dst);
#endif  // !defined(__APPLE__)

// ML Drift over WebGPU (`MlDriftBackendOptions::GpuApi::kWebGpu`), in
// ml_drift_runtime_backend_webgpu.cc where Dawn is compiled in (Windows and
// Linux; the stub elsewhere returns kUnimplemented). Same contract as the
// native functions above.
bool MlDriftWebGpuCompiledIn();
std::shared_ptr<MlDriftWebGpuDeviceState> CreateMlDriftWebGpuDeviceState(
    const MlDriftBackendOptions& options);
void SetMlDriftWebGpuPerformanceReporting(MlDriftWebGpuDeviceState& state,
                                         bool enabled);
absl::Status CheckMlDriftWebGpuAvailable();
absl::Status ResetMlDriftWebGpuDeviceState(const DecoderLayout& layout,
                                           int max_seq_len,
                                           MlDriftWebGpuDeviceState* state);
absl::Status PrepareMlDriftWebGpuDeviceStateForCompile(
    const DecoderLayout& layout, int cache_len,
    MlDriftWebGpuDeviceState* state);
bool UseMlDriftWebGpuKvCacheWrites(const DecoderLayout& layout, int seq_len,
                                   int cache_len,
                                   const MlDriftWebGpuDeviceState* state);
absl::StatusOr<std::unique_ptr<ForwardPass>> CompileMlDriftWebGpuLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftWebGpuDeviceState> state);
void AbortMlDriftWebGpuWeightCache(MlDriftWebGpuDeviceState* state);
// Brackets the sequential compilation of a `CompileBatch`: the persistent
// weight cache is written once at the end of the batch instead of after each
// pass, so weights that only a later pass uploads don't need a (full file
// rewriting) `PersistentWeightCache::Append`.
void BeginMlDriftWebGpuCompileBatch(MlDriftWebGpuDeviceState* state);
void EndMlDriftWebGpuCompileBatch(MlDriftWebGpuDeviceState* state);
size_t MlDriftWebGpuWeightsCacheHits(const MlDriftWebGpuDeviceState* state);
size_t MlDriftWebGpuWeightsCacheInserts(const MlDriftWebGpuDeviceState* state);
void MlDriftWebGpuPreloadWeightCache(MlDriftWebGpuDeviceState* state);
bool MlDriftWebGpuHasPreloadedWeight(const MlDriftWebGpuDeviceState* state,
                                     absl::string_view name);
// Same as `MlDriftNeedsWeightCacheModelToken` /
// `EnsureMlDriftWeightCacheModelToken` for a `MlDriftWebGpuDeviceState`.
bool MlDriftWebGpuNeedsWeightCacheModelToken(
    const MlDriftWebGpuDeviceState* state);
void EnsureMlDriftWebGpuWeightCacheModelToken(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles,
    MlDriftWebGpuDeviceState* state);

// `MlDriftCompileWeightSession` over a `MlDriftWebGpuDeviceState`.
class MlDriftWebGpuCompileWeightSession {
 public:
  MlDriftWebGpuCompileWeightSession(
      MlDriftWebGpuDeviceState* state,
      ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix);
  ~MlDriftWebGpuCompileWeightSession();

  MlDriftWebGpuCompileWeightSession(const MlDriftWebGpuCompileWeightSession&) =
      delete;
  MlDriftWebGpuCompileWeightSession& operator=(
      const MlDriftWebGpuCompileWeightSession&) = delete;

  ::litert::tensor::examples::TensorMapping& mapping();
  void Commit();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// True when `options` (and `LRT_GPU_API` for `GpuApi::kAuto`) select WebGPU.
bool UseMlDriftWebGpu(const MlDriftBackendOptions& options);

// The per-API entry points of `MlDriftRuntimeBackend`.
struct MlDriftNativeApi {
  using State = MlDriftDeviceState;
  using WeightSession = MlDriftCompileWeightSession;
  static absl::Status CheckAvailable() { return CheckMlDriftAvailable(); }
  static absl::Status Reset(const DecoderLayout& layout, int max_seq_len,
                            State* state) {
    return ResetMlDriftDeviceState(layout, max_seq_len, state);
  }
  static absl::Status PrepareForCompile(const DecoderLayout& layout,
                                        int cache_len, State* state) {
    return PrepareMlDriftDeviceStateForCompile(layout, cache_len, state);
  }
  static bool UseKvCacheWrites(const DecoderLayout& layout, int seq_len,
                               int cache_len, const State* state) {
    return UseMlDriftKvCacheWrites(layout, seq_len, cache_len, state);
  }
  static absl::StatusOr<std::unique_ptr<ForwardPass>> CompilePass(
      const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
      std::shared_ptr<State> state) {
    return CompileMlDriftLayoutPass(layout, std::move(graph),
                                    std::move(state));
  }
  static bool SupportsParallelCompile() {
    return SupportsParallelMlDriftCompile();
  }
  static absl::StatusOr<std::unique_ptr<PreparedMlDriftPass>> PreparePass(
      const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
      std::shared_ptr<State> state) {
    return PrepareMlDriftLayoutPass(layout, std::move(graph),
                                    std::move(state));
  }
  static absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>>
  FinalizePasses(std::vector<std::unique_ptr<PreparedMlDriftPass>> prepared,
                 std::shared_ptr<State> state) {
    return FinalizeMlDriftLayoutPasses(std::move(prepared), std::move(state));
  }
  static void AbortWeightCache(State* state) { AbortMlDriftWeightCache(state); }
  static bool NeedsWeightCacheModelToken(const State* state) {
    return MlDriftNeedsWeightCacheModelToken(state);
  }
  static void EnsureWeightCacheModelToken(
      const DecoderLayout& layout,
      absl::Span<const TensorHandle> output_handles, State* state) {
    EnsureMlDriftWeightCacheModelToken(layout, output_handles, state);
  }
  static void BeginSequentialCompileBatch(State* state) {
    BeginMlDriftCompileBatch(state);
  }
  static void EndSequentialCompileBatch(State* state) {
    EndMlDriftCompileBatch(state);
  }
};

struct MlDriftWebGpuApi {
  using State = MlDriftWebGpuDeviceState;
  using WeightSession = MlDriftWebGpuCompileWeightSession;
  static absl::Status CheckAvailable() { return CheckMlDriftWebGpuAvailable(); }
  static absl::Status Reset(const DecoderLayout& layout, int max_seq_len,
                            State* state) {
    return ResetMlDriftWebGpuDeviceState(layout, max_seq_len, state);
  }
  static absl::Status PrepareForCompile(const DecoderLayout& layout,
                                        int cache_len, State* state) {
    return PrepareMlDriftWebGpuDeviceStateForCompile(layout, cache_len, state);
  }
  static bool UseKvCacheWrites(const DecoderLayout& layout, int seq_len,
                               int cache_len, const State* state) {
    return UseMlDriftWebGpuKvCacheWrites(layout, seq_len, cache_len, state);
  }
  static absl::StatusOr<std::unique_ptr<ForwardPass>> CompilePass(
      const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
      std::shared_ptr<State> state) {
    return CompileMlDriftWebGpuLayoutPass(layout, std::move(graph),
                                          std::move(state));
  }
  static bool SupportsParallelCompile() { return false; }
  static absl::StatusOr<std::unique_ptr<PreparedMlDriftPass>> PreparePass(
      const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
      std::shared_ptr<State> state) {
    return absl::UnimplementedError("No parallel WebGPU compilation");
  }
  static absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>>
  FinalizePasses(std::vector<std::unique_ptr<PreparedMlDriftPass>> prepared,
                 std::shared_ptr<State> state) {
    return absl::UnimplementedError("No parallel WebGPU compilation");
  }
  static void AbortWeightCache(State* state) {
    AbortMlDriftWebGpuWeightCache(state);
  }
  static bool NeedsWeightCacheModelToken(const State* state) {
    return MlDriftWebGpuNeedsWeightCacheModelToken(state);
  }
  static void EnsureWeightCacheModelToken(
      const DecoderLayout& layout,
      absl::Span<const TensorHandle> output_handles, State* state) {
    EnsureMlDriftWebGpuWeightCacheModelToken(layout, output_handles, state);
  }
  static void BeginSequentialCompileBatch(State* state) {
    BeginMlDriftWebGpuCompileBatch(state);
  }
  static void EndSequentialCompileBatch(State* state) {
    EndMlDriftWebGpuCompileBatch(state);
  }
};

template <class T, class = void>
struct HasBuildForwardGraphOptions : std::false_type {};
template <class T>
struct HasBuildForwardGraphOptions<
    T, std::void_t<decltype(T::template BuildForwardGraph<MlDriftMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, std::declval<ForwardGraphOptions>()))>> : std::true_type {};

template <class T, class = void>
struct HasBuildForwardGraph6 : std::false_type {};
template <class T>
struct HasBuildForwardGraph6<
    T, std::void_t<decltype(T::template BuildForwardGraph<MlDriftMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, bool{}, bool{}))>> : std::true_type {};

template <class T, class = void>
struct HasBuildForwardGraph5 : std::false_type {};
template <class T>
struct HasBuildForwardGraph5<
    T, std::void_t<decltype(T::template BuildForwardGraph<MlDriftMixinTag>(
           std::declval<const typename T::Config&>(),
           std::declval<::litert::tensor::examples::TensorMapping&>(), int{},
           int{}, bool{}))>> : std::true_type {};

}  // namespace internal

template <class ModelTraits>
class MlDriftRuntimeBackend
    : public RuntimeBackend<typename ModelTraits::Config> {
 public:
  using Config = typename ModelTraits::Config;

  explicit MlDriftRuntimeBackend(const MlDriftBackendOptions& options = {}) {
    if (internal::UseMlDriftWebGpu(options)) {
      webgpu_state_ = internal::CreateMlDriftWebGpuDeviceState(options);
    } else {
      state_ = internal::CreateMlDriftDeviceState(options);
    }
  }
  ~MlDriftRuntimeBackend() override = default;

  // OK when this machine can run the GPU API that `options` selects (e.g.
  // load OpenCL: a GPU with a driver); otherwise a kFailedPrecondition
  // explaining how to run on a GPU instead.
  static absl::Status CheckAvailable(const MlDriftBackendOptions& options) {
    return internal::UseMlDriftWebGpu(options)
               ? internal::CheckMlDriftWebGpuAvailable()
               : internal::CheckMlDriftAvailable();
  }
  static absl::Status CheckAvailable() {
    return CheckAvailable(MlDriftBackendOptions{});
  }

  absl::string_view Name() const override {
    return webgpu_state_ != nullptr ? "ml_drift_webgpu" : "ml_drift";
  }

  void SetPerformanceReporting(bool enabled) override {
    if (webgpu_state_ != nullptr) {
      internal::SetMlDriftWebGpuPerformanceReporting(*webgpu_state_, enabled);
    } else if (state_ != nullptr) {
      internal::SetMlDriftPerformanceReporting(*state_, enabled);
    }
  }

  bool SupportsDeviceState() const override { return true; }
  bool SupportsDeviceMaskAndRope() const override {
    return internal::MlDriftSupportsDeviceMaskAndRope();
  }
  bool SupportsBlockwiseInt2() const override { return true; }
  bool SupportsNativeSubblockQuantization() const override { return true; }
  bool SupportsNativeSubblockStackedExperts() const override { return false; }

  bool PrefersFixedPrefillShapes() const override { return true; }

  void PreloadWeightCache() override {
    if (webgpu_state_ != nullptr) {
      internal::MlDriftWebGpuPreloadWeightCache(webgpu_state_.get());
      return;
    }
    internal::MlDriftPreloadWeightCache(state_.get());
  }
  bool HasPreloadedWeight(absl::string_view name) const override {
    if (webgpu_state_ != nullptr) {
      return internal::MlDriftWebGpuHasPreloadedWeight(webgpu_state_.get(),
                                                       name);
    }
    return internal::MlDriftHasPreloadedWeight(state_.get(), name);
  }
  static constexpr absl::string_view kSharedWeightStoreKind = "ml_drift";
  SharedWeightStoreRef SharedWeightStore() const override {
    return {.kind = kSharedWeightStoreKind, .handle = state_.get()};
  }
  void SharePreloadedWeightsFrom(SharedWeightStoreRef src_store,
                                 absl::string_view weight_name) override {
    if (src_store.kind != kSharedWeightStoreKind) return;
    internal::MlDriftSharePreloadedWeights(
        static_cast<const MlDriftDeviceState*>(src_store.handle), state_.get(),
        weight_name);
  }

  size_t weights_cache_look_up_hits() const override {
    if (webgpu_state_ != nullptr) {
      return internal::MlDriftWebGpuWeightsCacheHits(webgpu_state_.get());
    }
    return internal::MlDriftWeightsCacheHits(state_.get());
  }
  size_t weights_cache_inserts() const override {
    if (webgpu_state_ != nullptr) {
      return internal::MlDriftWebGpuWeightsCacheInserts(webgpu_state_.get());
    }
    return internal::MlDriftWeightsCacheInserts(state_.get());
  }

  absl::Status ResetState(const Config& config, int max_seq_len) override {
    if (webgpu_state_ != nullptr) {
      return ResetStateImpl<internal::MlDriftWebGpuApi>(config, max_seq_len,
                                                        webgpu_state_.get());
    }
    return ResetStateImpl<internal::MlDriftNativeApi>(config, max_seq_len,
                                                      state_.get());
  }
  absl::StatusOr<bool> TryCopyDeviceConvRecurrentStates(
      absl::Span<const std::pair<int, int>> src_to_dst_layers) override {
    return internal::TryCopyMlDriftDeviceConvRecurrentStates(state_.get(),
                                                             src_to_dst_layers);
  }

  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only) override {
    return CompileInternal(config, weights, seq_len, cache_len,
                           last_token_logits_only, /*kv_only_prefix=*/false);
  }
  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileKvOnlyPrefix(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) override {
    return CompileInternal(config, weights, seq_len, cache_len,
                           /*last_token_logits_only=*/true,
                           /*kv_only_prefix=*/true);
  }
  absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> CompileBatch(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      absl::Span<const typename RuntimeBackend<Config>::CompilePassSpec> specs)
      override {
    if (webgpu_state_ != nullptr) {
      return CompileBatchImpl<internal::MlDriftWebGpuApi>(config, weights,
                                                          specs, webgpu_state_);
    }
    return CompileBatchImpl<internal::MlDriftNativeApi>(config, weights, specs,
                                                        state_);
  }
  using RuntimeBackend<typename ModelTraits::Config>::Compile;

 private:
  template <class Api>
  absl::Status ResetStateImpl(const Config& config, int max_seq_len,
                              typename Api::State* state) {
    LRT_TENSOR_RETURN_IF_ERROR(Api::CheckAvailable());
    return Api::Reset(ModelTraits::Layout(config), max_seq_len, state);
  }

  template <class Api>
  absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> CompileBatchImpl(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      absl::Span<const typename RuntimeBackend<Config>::CompilePassSpec> specs,
      const std::shared_ptr<typename Api::State>& state) {
    if (specs.size() <= 1) {
      return RuntimeBackend<Config>::CompileBatch(config, weights, specs);
    }
    if (!Api::SupportsParallelCompile()) {
      Api::BeginSequentialCompileBatch(state.get());
      absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> passes =
          RuntimeBackend<Config>::CompileBatch(config, weights, specs);
      if (passes.ok()) {
        Api::EndSequentialCompileBatch(state.get());
      } else {
        Api::AbortWeightCache(state.get());
      }
      return passes;
    }
    LRT_TENSOR_RETURN_IF_ERROR(Api::CheckAvailable());
    const DecoderLayout layout = ModelTraits::Layout(config);
    absl::Cleanup abort_on_error = [&state] {
      Api::AbortWeightCache(state.get());
    };
    std::vector<std::unique_ptr<internal::PreparedMlDriftPass>> prepared;
    prepared.reserve(specs.size());
    for (const auto& spec : specs) {
      const absl::Time start = absl::Now();
      LRT_TENSOR_RETURN_IF_ERROR(
          Api::PrepareForCompile(layout, spec.cache_len, state.get()));
      const absl::Time graph_start = absl::Now();
      typename Api::WeightSession weight_session(state.get(), &weights,
                                                 spec.kv_only_prefix);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          ForwardGraph<MlDriftMixinTag> graph,
          BuildForwardGraphForSpec<Api>(
              config, weight_session.mapping(), layout, spec.seq_len,
              spec.cache_len, spec.last_token_logits_only, spec.kv_only_prefix,
              state.get()));
      ABSL_LOG(INFO) << "LRT_INIT_TIMING seq_len=" << spec.seq_len
                     << " cache_len=" << spec.cache_len << " device_state_ms="
                     << absl::ToDoubleMilliseconds(graph_start - start)
                     << " build_graph_ms="
                     << absl::ToDoubleMilliseconds(absl::Now() - graph_start);
      if (Api::NeedsWeightCacheModelToken(state.get())) {
        LRT_TENSOR_RETURN_IF_ERROR(EnsureWeightCacheModelToken<Api>(
            config, weights, layout, spec.cache_len, spec.kv_only_prefix,
            graph.output_handles, state.get()));
      }
      if (auto* lazy =
              dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(
                  &weights);
          lazy != nullptr) {
        lazy->EvictReloadableCache();
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          std::unique_ptr<internal::PreparedMlDriftPass> prep,
          Api::PreparePass(layout, std::move(graph), state));
      weight_session.Commit();
      prepared.push_back(std::move(prep));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<ForwardPass>> passes,
        Api::FinalizePasses(std::move(prepared), state));
    std::move(abort_on_error).Cancel();
    return passes;
  }

  template <class Api>
  absl::StatusOr<ForwardGraph<MlDriftMixinTag>> BuildForwardGraphForSpec(
      const Config& config,
      ::litert::tensor::examples::TensorMapping& compile_weights,
      const DecoderLayout& layout, int seq_len, int cache_len,
      bool last_token_logits_only, bool kv_only_prefix,
      const typename Api::State* state) {
    if constexpr (internal::HasBuildForwardGraphOptions<ModelTraits>::value) {
      const ForwardGraphOptions options{
          .last_token_logits_only = last_token_logits_only,
          .kv_only_prefix = kv_only_prefix,
          .kv_cache_writes =
              !kv_only_prefix &&
              Api::UseKvCacheWrites(layout, seq_len, cache_len, state),
      };
      return ModelTraits::template BuildForwardGraph<MlDriftMixinTag>(
          config, compile_weights, seq_len, cache_len, options);
    } else if constexpr (internal::HasBuildForwardGraph6<ModelTraits>::value) {
      return ModelTraits::template BuildForwardGraph<MlDriftMixinTag>(
          config, compile_weights, seq_len, cache_len, last_token_logits_only,
          kv_only_prefix);
    } else if constexpr (internal::HasBuildForwardGraph5<ModelTraits>::value) {
      // ModelTraits that don't take `ForwardGraphOptions` yet
      // (e.g. qwen3, gemma4, qwen3_5, lfm2).
      (void)kv_only_prefix;
      return ModelTraits::template BuildForwardGraph<MlDriftMixinTag>(
          config, compile_weights, seq_len, cache_len, last_token_logits_only);
    } else {
      (void)last_token_logits_only;
      (void)kv_only_prefix;
      return ModelTraits::template BuildForwardGraph<MlDriftMixinTag>(
          config, compile_weights, seq_len, cache_len);
    }
  }

  // Derives the fallback `weight_cache_model_token` of `state` (when the
  // options set a `weight_cache_path` but no token) before the pass opens the
  // persistent weight cache.
  template <class Api>
  absl::Status EnsureWeightCacheModelToken(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      const DecoderLayout& layout, int cache_len, bool kv_only_prefix,
      absl::Span<const TensorHandle> pass_outputs,
      typename Api::State* state) {
    if (!Api::NeedsWeightCacheModelToken(state)) {
      return absl::OkStatus();
    }
    if (kv_only_prefix) {
      // Hash a full (non-KV-only) graph so the fallback model token is
      // invariant to whether a KV-only prefix pass compiles first.
      LRT_TENSOR_ASSIGN_OR_RETURN(
          ForwardGraph<MlDriftMixinTag> full_graph,
          BuildForwardGraphForSpec<Api>(
              config, weights, layout, /*seq_len=*/1, cache_len,
              /*last_token_logits_only=*/false, /*kv_only_prefix=*/false,
              state));
      Api::EnsureWeightCacheModelToken(layout, full_graph.output_handles,
                                       state);
      return absl::OkStatus();
    }
    Api::EnsureWeightCacheModelToken(layout, pass_outputs, state);
    return absl::OkStatus();
  }

  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileInternal(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only,
      bool kv_only_prefix) {
    if (webgpu_state_ != nullptr) {
      return CompileInternalImpl<internal::MlDriftWebGpuApi>(
          config, weights, seq_len, cache_len, last_token_logits_only,
          kv_only_prefix, webgpu_state_);
    }
    return CompileInternalImpl<internal::MlDriftNativeApi>(
        config, weights, seq_len, cache_len, last_token_logits_only,
        kv_only_prefix, state_);
  }

  template <class Api>
  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileInternalImpl(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only,
      bool kv_only_prefix, const std::shared_ptr<typename Api::State>& state) {
    LRT_TENSOR_RETURN_IF_ERROR(Api::CheckAvailable());
    const absl::Time start = absl::Now();
    const DecoderLayout layout = ModelTraits::Layout(config);
    LRT_TENSOR_RETURN_IF_ERROR(
        Api::PrepareForCompile(layout, cache_len, state.get()));
    const absl::Time graph_start = absl::Now();
    typename Api::WeightSession weight_session(state.get(), &weights,
                                               kv_only_prefix);
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ForwardGraph<MlDriftMixinTag> graph,
        BuildForwardGraphForSpec<Api>(config, weight_session.mapping(), layout,
                                      seq_len, cache_len,
                                      last_token_logits_only, kv_only_prefix,
                                      state.get()));
    ABSL_LOG(INFO) << "LRT_INIT_TIMING seq_len=" << seq_len
                   << " cache_len=" << cache_len << " device_state_ms="
                   << absl::ToDoubleMilliseconds(graph_start - start)
                   << " build_graph_ms="
                   << absl::ToDoubleMilliseconds(absl::Now() - graph_start);
    if (Api::NeedsWeightCacheModelToken(state.get())) {
      LRT_TENSOR_RETURN_IF_ERROR(EnsureWeightCacheModelToken<Api>(
          config, weights, layout, cache_len, kv_only_prefix,
          graph.output_handles, state.get()));
    }
    // Evict reloadable checkpoint weights now that `graph` holds its own
    // references, immediately freeing any previously cached checkpoint buffers
    // before ML Drift allocates rearranged host copies and GPU memory.
    if (auto* lazy =
            dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(
                &weights);
        lazy != nullptr) {
      lazy->EvictReloadableCache();
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::unique_ptr<ForwardPass> pass,
        Api::CompilePass(layout, std::move(graph), state));
    weight_session.Commit();
    return pass;
  }

  // Exactly one is set, by the GPU API of the options.
  std::shared_ptr<MlDriftDeviceState> state_;
  std::shared_ptr<MlDriftWebGpuDeviceState> webgpu_state_;
};

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_RUNTIME_BACKEND_H_
