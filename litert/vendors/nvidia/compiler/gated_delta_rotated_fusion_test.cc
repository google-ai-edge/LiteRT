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

// GPU fusion and whole-graph CUDA graph capture tests for
// odml.short_conv_step -> odml.gated_delta_block fed by odml.rotated_linear
// composites (both single-composite and last-axis mixed-bitwidth CONCATENATION
// projections), comparing the fused path against
// LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK=0 across decode and prefill.

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/vendors/nvidia/compiler/decomposition_source.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/tools/tflite_builder.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using artifact::Builder;
using artifact::Shape;

// Reduced synthetic mixer geometry: 4 value heads of 32 on 2 key heads of 64,
// 4-tap depthwise conv over 384 channels, zba width 136 = 128 + 4 + 4, fed by
// a 128-dim input rotated with asymmetric Kronecker factors (d = 16, m = 8).
constexpr int32_t kKeyHeads = 2;
constexpr int32_t kValueHeads = 4;
constexpr int32_t kKeyDim = 64;
constexpr int32_t kValueDim = 32;
constexpr int32_t kKeys = kKeyHeads * kKeyDim;
constexpr int32_t kValues = kValueHeads * kValueDim;
constexpr int32_t kChannels = 2 * kKeys + kValues;
constexpr int32_t kGates = kValues + 2 * kValueHeads;
constexpr int32_t kTaps = 4;
constexpr int32_t kInDim = 128;
constexpr int32_t kRotD = 16;
constexpr int32_t kRotM = 8;
constexpr float kEps = 1e-6f;
constexpr float kNormEps = 1e-5f;

class Random {
 public:
  explicit Random(uint32_t seed) : state_(seed * 2654435761u + 7u) {}
  float Next() {  // [-1, 1)
    state_ = state_ * 1664525u + 1013904223u;
    return static_cast<float>(state_ >> 8) / 8388608.0f - 1.0f;
  }
  int Int(int lo, int hi) {
    state_ = state_ * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((state_ >> 8) % span);
  }
  std::vector<float> Values(size_t count, float scale = 1.0f) {
    std::vector<float> out(count);
    for (float& v : out) v = Next() * scale;
    return out;
  }

 private:
  uint32_t state_;
};

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* cur = std::getenv(name); cur != nullptr) {
      had_prev_ = true;
      prev_ = cur;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (had_prev_) {
      setenv(name_.c_str(), prev_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_prev_ = false;
  std::string prev_;
};

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  bool Allocate(size_t bytes) { return cudaMalloc(&ptr, bytes) == cudaSuccess; }
};

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ~ScopedStream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    (void)cudaGetLastError();
  }
  bool Create() {
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
};

struct MappedDummyFile {
  std::string path;
  void* mapping = nullptr;
  size_t size = 0;

  bool Create(const std::string& prefix) {
    constexpr size_t kSize = 4096;
    const std::vector<uint8_t> zeros(kSize, 0);
    path = ::testing::TempDir() + "/" + prefix + ".XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) return false;
#ifdef _WIN32
    const ssize_t wrote =
        _write(fd, zeros.data(), static_cast<unsigned>(zeros.size()));
#else
    const ssize_t wrote = write(fd, zeros.data(), zeros.size());
#endif
    if (wrote != static_cast<ssize_t>(zeros.size())) {
#ifdef _WIN32
      _close(fd);
#else
      close(fd);
#endif
      return false;
    }
    void* mapped =
        mmap(nullptr, zeros.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
#ifdef _WIN32
    _close(fd);
#else
    close(fd);
#endif
    if (mapped == MAP_FAILED) return false;
    mapping = mapped;
    size = zeros.size();
    return true;
  }

  ~MappedDummyFile() {
    if (mapping != nullptr) munmap(mapping, size);
    if (!path.empty()) {
#ifdef _WIN32
      NvidiaUnlink(path.c_str());
#else
      unlink(path.c_str());
#endif
    }
  }
};

// Explicitly non-symmetric dense orthogonal matrix [n, n] (even n >= 4):
// starts from a 90-degree skew block on (0, 1) and general Givens blocks on
// the remaining pairs, conjugates coordinates [2..n-1] by 4 Householder
// reflections, then mixes (0, 2) and (1, 3) by a 0.35 rad Givens conjugation.
// Guarantees exact orthogonality, general non-symmetry (R^T != +-R), and
// |R[0, 1] - R[1, 0]| >= 2*(cos^2(0.35) - sin^2(0.35)) > 1.52 for every seed.
std::vector<float> MakeNonSymmetricOrthogonal(int n, uint32_t seed) {
  std::vector<double> q(static_cast<size_t>(n) * n, 0.0);
  q[1] = -1.0;
  q[static_cast<size_t>(n)] = 1.0;
  for (int k = 1; k < n / 2; ++k) {
    const double theta = 0.5 + 0.37 * k;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const size_t i = static_cast<size_t>(2 * k);
    q[i * n + i] = c;
    q[i * n + i + 1] = -s;
    q[(i + 1) * n + i] = s;
    q[(i + 1) * n + i + 1] = c;
  }
  Random rng(seed);
  if (n > 2) {
    for (int step = 0; step < 4; ++step) {
      std::vector<double> v(n - 2);
      double norm2 = 0.0;
      for (int i = 0; i < n - 2; ++i) {
        v[i] = static_cast<double>(rng.Next());
        norm2 += v[i] * v[i];
      }
      if (norm2 < 1e-12) continue;
      // q = H * q * H^T on coordinates [2..n-1].
      for (int col = 0; col < n; ++col) {
        double dot = 0.0;
        for (int r = 0; r < n - 2; ++r) {
          dot += v[r] * q[static_cast<size_t>(r + 2) * n + col];
        }
        const double scale = 2.0 * dot / norm2;
        for (int r = 0; r < n - 2; ++r) {
          q[static_cast<size_t>(r + 2) * n + col] -= scale * v[r];
        }
      }
      for (int row = 0; row < n; ++row) {
        double dot = 0.0;
        for (int c = 0; c < n - 2; ++c) {
          dot += q[static_cast<size_t>(row) * n + (c + 2)] * v[c];
        }
        const double scale = 2.0 * dot / norm2;
        for (int c = 0; c < n - 2; ++c) {
          q[static_cast<size_t>(row) * n + (c + 2)] -= scale * v[c];
        }
      }
    }
  }
  if (n >= 4) {
    const double c = std::cos(0.35);
    const double s = std::sin(0.35);
    constexpr int kPairs[2][2] = {{0, 2}, {1, 3}};
    for (int p = 0; p < 2; ++p) {
      const int a = kPairs[p][0];
      const int b = kPairs[p][1];
      for (int col = 0; col < n; ++col) {
        const double qa = q[static_cast<size_t>(a) * n + col];
        const double qb = q[static_cast<size_t>(b) * n + col];
        q[static_cast<size_t>(a) * n + col] = c * qa - s * qb;
        q[static_cast<size_t>(b) * n + col] = s * qa + c * qb;
      }
      for (int row = 0; row < n; ++row) {
        const double qa = q[static_cast<size_t>(row) * n + a];
        const double qb = q[static_cast<size_t>(row) * n + b];
        q[static_cast<size_t>(row) * n + a] = c * qa - s * qb;
        q[static_cast<size_t>(row) * n + b] = s * qa + c * qb;
      }
    }
  }
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

std::vector<float> TransposeSquare(const std::vector<float>& m, int n) {
  std::vector<float> t(m.size());
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      t[static_cast<size_t>(c) * n + r] = m[static_cast<size_t>(r) * n + c];
    }
  }
  return t;
}

float MaxAsymmetry(const std::vector<float>& m, int n) {
  float best = 0.0f;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      best = std::max(best, std::fabs(m[static_cast<size_t>(r) * n + c] -
                                      m[static_cast<size_t>(c) * n + r]));
    }
  }
  return best;
}

std::vector<uint8_t> PackCodes(const std::vector<int>& codes, int bits) {
  const int per_byte = 8 / bits;
  std::vector<uint8_t> bytes((codes.size() + per_byte - 1) / per_byte, 0);
  for (size_t i = 0; i < codes.size(); ++i) {
    bytes[i / per_byte] |= static_cast<uint8_t>((codes[i] & ((1 << bits) - 1))
                                                << ((i % per_byte) * bits));
  }
  return bytes;
}

int BitsOf(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_INT2:
      return 2;
    case tflite::TensorType_INT4:
      return 4;
    default:
      return 8;
  }
}

std::unique_ptr<tflite::QuantizationParametersT> PerRowRecord(
    const std::vector<float>& scales) {
  auto q = std::make_unique<tflite::QuantizationParametersT>();
  q->scale = scales;
  q->zero_point.assign(scales.size(), 0);
  q->quantized_dimension = 0;
  return q;
}

struct QuantizedMatrix {
  std::vector<uint8_t> bytes;
  std::vector<float> scales;
};

QuantizedMatrix QuantizeInt8PerRow(const std::vector<float>& values, int rows,
                                   int cols) {
  QuantizedMatrix qm;
  qm.scales.resize(rows);
  std::vector<int> codes(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int c = 0; c < cols; ++c) {
      max_abs = std::max(max_abs,
                         std::fabs(values[static_cast<size_t>(r) * cols + c]));
    }
    qm.scales[r] = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    for (int c = 0; c < cols; ++c) {
      const size_t idx = static_cast<size_t>(r) * cols + c;
      const int code = std::clamp(
          static_cast<int>(std::lround(values[idx] / qm.scales[r])), -127, 127);
      codes[idx] = code;
    }
  }
  qm.bytes = PackCodes(codes, 8);
  return qm;
}

QuantizedMatrix MakeRandomWeight(tflite::TensorType type, int rows, int cols,
                                 Random* rng) {
  QuantizedMatrix qm;
  qm.scales.resize(rows);
  std::vector<int> codes(static_cast<size_t>(rows) * cols);
  const int bits = BitsOf(type);
  const int lo = type == tflite::TensorType_INT2
                     ? -2
                     : (type == tflite::TensorType_INT4 ? -7 : -64);
  const int hi = type == tflite::TensorType_INT2
                     ? 1
                     : (type == tflite::TensorType_INT4 ? 7 : 64);
  const float base_scale =
      type == tflite::TensorType_INT2
          ? 0.03125f
          : (type == tflite::TensorType_INT4 ? 0.015625f : 0.001953125f);
  for (int r = 0; r < rows; ++r) {
    qm.scales[r] = base_scale * static_cast<float>(1 + (r % 3));
    for (int c = 0; c < cols; ++c) {
      codes[static_cast<size_t>(r) * cols + c] = rng->Int(lo, hi);
    }
  }
  qm.bytes = PackCodes(codes, bits);
  return qm;
}

int32_t AddFullyConnected(Builder& b, int32_t x, int32_t weight,
                          const Shape& out_shape) {
  const int32_t out =
      b.F32("fc_" + std::to_string(b.graph().tensors.size()), out_shape);
  auto& op =
      b.Op(tflite::BuiltinOperator_FULLY_CONNECTED, {x, weight, -1}, {out});
  tflite::FullyConnectedOptionsT opts;
  opts.keep_num_dims = true;
  opts.asymmetric_quantize_inputs = true;
  op.builtin_options.Set(opts);
  return out;
}

int32_t AddRotatedLinearComposite(
    Builder& b, int32_t main_graph, int32_t main_x, int32_t main_rot_d,
    int32_t main_rot_m, const std::string& prefix, tflite::TensorType w_type,
    int32_t tokens, int32_t out_dim, const std::vector<float>& rot_d_scales,
    const std::vector<float>& rot_m_scales, Random* rng) {
  const QuantizedMatrix w_data = MakeRandomWeight(w_type, out_dim, kInDim, rng);

  // Decomposition subgraph matching the dynamic_int8 2-stage rotation form
  // (plus centered INT2 tail when w_type == INT2).
  const int32_t body_graph = b.NewSubgraph(prefix + "_body");
  const int32_t bx = b.Input(b.F32("x", {1, tokens, kInDim}));
  const int32_t bw = b.Input(b.Tensor("w", w_type, {out_dim, kInDim}));
  b.graph().tensors[bw]->quantization = PerRowRecord(w_data.scales);
  const int32_t brot_d =
      b.Input(b.Tensor("rot_d", tflite::TensorType_INT8, {kRotD, kRotD}));
  b.graph().tensors[brot_d]->quantization = PerRowRecord(rot_d_scales);
  const int32_t brot_m =
      b.Input(b.Tensor("rot_m", tflite::TensorType_INT8, {kRotM, kRotM}));
  b.graph().tensors[brot_m]->quantization = PerRowRecord(rot_m_scales);

  int32_t v = b.Reshape(bx, {tokens * kRotM, kRotD});
  v = AddFullyConnected(b, v, brot_d, {tokens * kRotM, kRotD});
  v = b.Reshape(v, {1, tokens, kRotM, kRotD});
  v = b.Transpose(v, {0, 1, 3, 2}, {1, tokens, kRotD, kRotM});
  v = b.Reshape(v, {tokens * kRotD, kRotM});
  v = AddFullyConnected(b, v, brot_m, {tokens * kRotD, kRotM});
  v = b.Reshape(v, {1, tokens, kRotD, kRotM});
  v = b.Transpose(v, {0, 1, 3, 2}, {1, tokens, kRotM, kRotD});
  v = b.Reshape(v, {1, tokens, kInDim});
  const int32_t prod_in = v;
  v = AddFullyConnected(b, prod_in, bw, {1, tokens, out_dim});
  if (w_type == tflite::TensorType_INT2) {
    std::vector<float> half_scales(out_dim);
    for (int32_t r = 0; r < out_dim; ++r)
      half_scales[r] = 0.5f * w_data.scales[r];
    const int32_t half =
        b.ConstF32("half_scales", {1, 1, out_dim}, half_scales);
    const int32_t row_sum = b.Reduce(tflite::BuiltinOperator_SUM, prod_in, {2},
                                     /*keep_dims=*/true, {1, tokens, 1});
    const int32_t term = b.MulF(row_sum, half, {1, tokens, out_dim});
    v = b.AddF(v, term, {1, tokens, out_dim});
  }
  b.Output(v);

  // Main graph composite op.
  b.Select(main_graph);
  const int32_t main_w =
      b.Constant(prefix + "_w", w_type, {out_dim, kInDim}, w_data.bytes);
  b.graph().tensors[main_w]->quantization = PerRowRecord(w_data.scales);
  const int32_t main_y = b.F32(prefix + "_y", {1, tokens, out_dim});
  b.Composite("odml.rotated_linear", body_graph,
              [](flexbuffers::Builder* f) {
                f->String("act_quant", "dynamic_int8");
                f->Int("rot_d_idx", 2);
                f->Int("rot_m_idx", 3);
              },
              {main_x, main_w, main_rot_d, main_rot_m}, {main_y});
  return main_y;
}

struct FusionModelConfig {
  int32_t tokens = 1;
  bool runtime_mask = false;
  bool three_way_zba = false;
  bool three_way_non_centered = false;
  bool sigmoid_gate = false;
  bool transpose_rot_d = false;
  uint32_t seed = 101;
};

struct LoadedModel {
  std::string bytes;
  std::unique_ptr<LiteRtModelT> model;
};

LoadedModel BuildFusionModel(const FusionModelConfig& cfg) {
  Random rng(cfg.seed);
  std::vector<float> rot_d_vals =
      MakeNonSymmetricOrthogonal(kRotD, cfg.seed + 1);
  const std::vector<float> rot_m_vals =
      MakeNonSymmetricOrthogonal(kRotM, cfg.seed + 2);
  EXPECT_GT(MaxAsymmetry(rot_d_vals, kRotD), 1.2f);
  EXPECT_GT(MaxAsymmetry(rot_m_vals, kRotM), 1.2f);
  if (cfg.transpose_rot_d) {
    rot_d_vals = TransposeSquare(rot_d_vals, kRotD);
  }
  const QuantizedMatrix rot_d_q = QuantizeInt8PerRow(rot_d_vals, kRotD, kRotD);
  const QuantizedMatrix rot_m_q = QuantizeInt8PerRow(rot_m_vals, kRotM, kRotM);

  Builder b;
  const int32_t main_graph = b.NewSubgraph("main");
  const int32_t x = b.Input(b.F32("x", {1, cfg.tokens, kInDim}));
  const int32_t conv_state =
      b.Input(b.F32("kv_cache_c_0", {1, kTaps - 1, kChannels}));
  const int32_t state =
      b.Input(b.F32("kv_cache_r_0", {1, kValueHeads, kKeyDim, kValueDim}));
  int32_t mask_tensor = -1;
  int32_t valid_len = -1;
  if (cfg.runtime_mask) {
    mask_tensor = b.Input(b.F32("valid_mask", {1, cfg.tokens}));
    valid_len = b.Input(b.I32("num_valid", {1}));
  } else {
    mask_tensor = b.ConstF32("valid_mask", {1, cfg.tokens},
                             std::vector<float>(cfg.tokens, 1.0f));
  }

  const int32_t rot_d = b.Constant("rot_d", tflite::TensorType_INT8,
                                   {kRotD, kRotD}, rot_d_q.bytes);
  b.graph().tensors[rot_d]->quantization = PerRowRecord(rot_d_q.scales);
  const int32_t rot_m = b.Constant("rot_m", tflite::TensorType_INT8,
                                   {kRotM, kRotM}, rot_m_q.bytes);
  b.graph().tensors[rot_m]->quantization = PerRowRecord(rot_m_q.scales);

  const tflite::TensorType conv_w_type =
      (cfg.three_way_zba && !cfg.three_way_non_centered)
          ? tflite::TensorType_INT8
          : tflite::TensorType_INT4;
  const int32_t conv_in = AddRotatedLinearComposite(
      b, main_graph, x, rot_d, rot_m, "conv_proj", conv_w_type, cfg.tokens,
      kChannels, rot_d_q.scales, rot_m_q.scales, &rng);

  int32_t zba = -1;
  if (cfg.three_way_zba) {
    const tflite::TensorType z_w_type = cfg.three_way_non_centered
                                            ? tflite::TensorType_INT4
                                            : tflite::TensorType_INT2;
    const int32_t z_part = AddRotatedLinearComposite(
        b, main_graph, x, rot_d, rot_m, "z_proj", z_w_type, cfg.tokens, kValues,
        rot_d_q.scales, rot_m_q.scales, &rng);
    const int32_t b_part = AddRotatedLinearComposite(
        b, main_graph, x, rot_d, rot_m, "b_proj", tflite::TensorType_INT4,
        cfg.tokens, kValueHeads, rot_d_q.scales, rot_m_q.scales, &rng);
    const int32_t a_part = AddRotatedLinearComposite(
        b, main_graph, x, rot_d, rot_m, "a_proj", tflite::TensorType_INT8,
        cfg.tokens, kValueHeads, rot_d_q.scales, rot_m_q.scales, &rng);
    zba =
        b.Concat({z_part, b_part, a_part}, /*axis=*/2, {1, cfg.tokens, kGates});
  } else {
    zba = AddRotatedLinearComposite(b, main_graph, x, rot_d, rot_m, "zba_proj",
                                    tflite::TensorType_INT8, cfg.tokens, kGates,
                                    rot_d_q.scales, rot_m_q.scales, &rng);
  }

  const std::vector<float> conv_w_vals =
      rng.Values(static_cast<size_t>(kTaps) * kChannels, 0.5f);
  const int32_t conv_w =
      b.ConstF32("conv_weight", {1, kTaps, kChannels}, conv_w_vals);
  const int32_t conv_out = b.F32("conv_out", {1, cfg.tokens, kChannels});
  const int32_t conv_state_out =
      b.F32("kv_cache_c_0_out", {1, kTaps - 1, kChannels});
  std::vector<int32_t> conv_inputs = {conv_in, conv_state, conv_w};
  if (valid_len >= 0) conv_inputs.push_back(valid_len);
  b.Composite("odml.short_conv_step", /*decomposition=*/-1,
              [](flexbuffers::Builder* attrs) {
                attrs->Int("conv_L_cache", kTaps);
                attrs->Bool("is_gated", false);
                attrs->Bool("use_silu", true);
              },
              conv_inputs, {conv_out, conv_state_out});

  std::vector<float> a_log_vals = rng.Values(kValueHeads, 1.0f);
  for (float& v : a_log_vals) v -= 0.75f;
  const std::vector<float> dt_bias_vals = rng.Values(kValueHeads, 0.5f);
  std::vector<float> norm_vals = rng.Values(kValueDim, 0.25f);
  for (float& v : norm_vals) v += 1.0f;
  const int32_t a_log = b.ConstF32("a_log", {kValueHeads}, a_log_vals);
  const int32_t dt_bias = b.ConstF32("dt_bias", {kValueHeads}, dt_bias_vals);
  const int32_t norm_w = b.ConstF32("norm_weight", {kValueDim}, norm_vals);
  const int32_t out = b.F32("out", {1, cfg.tokens, kValues});
  const int32_t state_out =
      b.F32("kv_cache_r_0_out", {1, kValueHeads, kKeyDim, kValueDim});
  b.Composite("odml.gated_delta_block", /*decomposition=*/-1,
              [sigmoid = cfg.sigmoid_gate](flexbuffers::Builder* attrs) {
                attrs->Float("eps", kEps);
                attrs->Int("mode", 0);
                attrs->Float("norm_eps", kNormEps);
                if (sigmoid) attrs->String("output_gate_type", "sigmoid");
              },
              {conv_out, zba, a_log, dt_bias, norm_w, state, mask_tensor},
              {out, state_out});

  // Export only the block output and the two updated states (not conv_out,
  // matching production graphs so FindFusedGatedDeltaBlocks fuses the pair).
  b.Output(out);
  b.Output(conv_state_out);
  b.Output(state_out);

  LoadedModel loaded;
  loaded.bytes = b.Pack();
  auto parsed = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(loaded.bytes.data(), loaded.bytes.size()));
  EXPECT_TRUE(parsed.HasValue());
  if (parsed.HasValue()) {
    loaded.model = std::move(*parsed);
  }
  return loaded;
}

struct RunInputs {
  std::vector<float> x;
  std::vector<float> conv_state;
  std::vector<float> state;
  std::vector<float> valid_mask;
  int32_t num_valid = 0;
};

struct RunOutputs {
  std::vector<float> out;
  std::vector<float> conv_state_out;
  std::vector<float> state_out;
  std::string layers;
};

RunInputs MakeRunInputs(int32_t tokens, bool runtime_mask, int32_t num_valid,
                        uint32_t seed) {
  Random rng(seed);
  RunInputs in;
  in.x = rng.Values(static_cast<size_t>(tokens) * kInDim, 0.35f);
  in.conv_state = rng.Values(static_cast<size_t>(kTaps - 1) * kChannels, 0.25f);
  in.state =
      rng.Values(static_cast<size_t>(kValueHeads) * kKeyDim * kValueDim, 0.1f);
  if (runtime_mask) {
    in.num_valid = num_valid;
    in.valid_mask.assign(tokens, 0.0f);
    for (int32_t i = 0; i < num_valid && i < tokens; ++i) {
      in.valid_mask[i] = 1.0f;
    }
  }
  return in;
}

size_t ElementBytes(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
      return 4u;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
      return 2u;
    default:
      return 1u;
  }
}

void RunEngine(const LoadedModel& loaded, const RunInputs& in,
               bool runtime_mask, bool test_capture, RunOutputs* result) {
  ASSERT_NE(loaded.model, nullptr);
  const auto* ctx = LrtGetCompilerContext();
  const litert::compiler::Subgraph subgraph(ctx, &loaded.model->Subgraph(0));
  {
    ScopedDecompositionSource source(loaded.model.get());
    for (const auto& op : subgraph.Ops()) {
      ASSERT_TRUE(IsTensorRtOpSupported(op)) << "unsupported op " << op.Code();
    }
  }
  // Supply a mapped weight-store builder so CudaGemmTakesSmallProducts() stays
  // enabled for synthetic prefill widths (matching production compilation where
  // product_tensorrt == 0), while keeping packed weights embedded in the plan
  // (model buffers live outside the dummy file, so weight_holders is empty).
  MappedDummyFile dummy_store_file;
  ASSERT_TRUE(dummy_store_file.Create("gated_delta_rotated_store"));
  auto weight_store = TensorRtWeightStoreBuilder::Create(
      dummy_store_file.path, /*granule=*/4096, /*segment_bytes=*/1u << 20);
  ASSERT_TRUE(weight_store.HasValue()) << weight_store.Error().Message();

  auto built = BuildTensorRtEngine(
      subgraph, /*read_only_value_cache_inputs=*/{}, weight_store->get());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  EXPECT_TRUE(built->weight_holders.empty());
  const size_t expected_inputs = runtime_mask ? 5u : 3u;
  ASSERT_EQ(built->input_names.size(), expected_inputs);
  ASSERT_EQ(built->output_names.size(), 3u);

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);

  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  result->layers =
      inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
  const size_t tokens = in.x.size() / kInDim;
  const char* groups_env =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS");
  const bool groups_on =
      groups_env == nullptr || std::strcmp(groups_env, "0") != 0;
  const char* gemm_groups_env =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS");
  const bool gemm_groups_on =
      (gemm_groups_env == nullptr || std::strcmp(gemm_groups_env, "0") != 0) &&
      LiteRtNvidiaRotatedLinearGemmAvailable();
  if (tokens <= 8 && groups_on) {
    EXPECT_NE(result->layers.find("LiteRtNvidiaRotatedLinearGroup"),
              std::string::npos)
        << result->layers;
    EXPECT_EQ(result->layers.find("LiteRtNvidiaRotatedLinearPrologue"),
              std::string::npos)
        << result->layers;
    EXPECT_EQ(result->layers.find("MatrixMultiply"), std::string::npos);
    EXPECT_EQ(result->layers.find("[Matrix Multiply]"), std::string::npos);
  } else if (tokens > 8 && tokens % 128 == 0 && gemm_groups_on) {
    EXPECT_NE(result->layers.find("LiteRtNvidiaRotatedLinearGemmGroup"),
              std::string::npos)
        << result->layers;
    EXPECT_EQ(result->layers.find("LiteRtNvidiaRotatedLinearPrologue"),
              std::string::npos)
        << result->layers;
    EXPECT_EQ(result->layers.find("MatrixMultiply"), std::string::npos);
    EXPECT_EQ(result->layers.find("[Matrix Multiply]"), std::string::npos);
  } else {
    EXPECT_NE(result->layers.find("cuda_subbyte_gemv"), std::string::npos);
  }
  EXPECT_EQ(result->layers.find("Dequantize"), std::string::npos);
  if (result->layers.find("LiteRtNvidiaRotatedLinearPrologue") !=
      std::string::npos) {
    EXPECT_EQ(result->layers.find("MatrixMultiply"), std::string::npos);
    EXPECT_EQ(result->layers.find("[Matrix Multiply]"), std::string::npos);
  }

  const auto tensor_bytes = [&](const std::string& name) -> size_t {
    const auto dims = engine->getTensorShape(name.c_str());
    size_t elems = 1;
    for (int i = 0; i < dims.nbDims; ++i) elems *= dims.d[i];
    return elems * ElementBytes(engine->getTensorDataType(name.c_str()));
  };

  std::vector<ScopedDeviceBuffer> d_inputs(expected_inputs);
  std::vector<size_t> in_bytes(expected_inputs);
  for (size_t i = 0; i < expected_inputs; ++i) {
    in_bytes[i] = tensor_bytes(built->input_names[i]);
    ASSERT_GT(in_bytes[i], 0u);
    ASSERT_TRUE(d_inputs[i].Allocate(in_bytes[i]));
  }
  ASSERT_EQ(in_bytes[0], in.x.size() * sizeof(float));
  ASSERT_EQ(in_bytes[1], in.conv_state.size() * sizeof(float));
  ASSERT_EQ(in_bytes[2], in.state.size() * sizeof(float));
  if (runtime_mask) {
    ASSERT_EQ(in_bytes[3], in.valid_mask.size() * sizeof(float));
    ASSERT_EQ(in_bytes[4], sizeof(int32_t));
  }

  // Bind state outputs in place to their input buffers (as LiteRT-LM does).
  ScopedDeviceBuffer d_out0;
  const size_t out0_bytes = tensor_bytes(built->output_names[0]);
  ASSERT_EQ(out0_bytes, (in.x.size() / kInDim) * static_cast<size_t>(kValues) *
                            sizeof(float));
  ASSERT_TRUE(d_out0.Allocate(out0_bytes));
  void* d_outputs[3] = {d_out0.ptr, d_inputs[1].ptr, d_inputs[2].ptr};
  const size_t out_bytes[3] = {out0_bytes, in_bytes[1], in_bytes[2]};

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  const auto reset_inputs = [&]() {
    ASSERT_EQ(cudaMemcpyAsync(d_inputs[0].ptr, in.x.data(), in_bytes[0],
                              cudaMemcpyHostToDevice, stream.stream),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(d_inputs[1].ptr, in.conv_state.data(), in_bytes[1],
                        cudaMemcpyHostToDevice, stream.stream),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(d_inputs[2].ptr, in.state.data(), in_bytes[2],
                              cudaMemcpyHostToDevice, stream.stream),
              cudaSuccess);
    if (runtime_mask) {
      ASSERT_EQ(
          cudaMemcpyAsync(d_inputs[3].ptr, in.valid_mask.data(), in_bytes[3],
                          cudaMemcpyHostToDevice, stream.stream),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpyAsync(d_inputs[4].ptr, &in.num_valid, in_bytes[4],
                                cudaMemcpyHostToDevice, stream.stream),
                cudaSuccess);
    }
    ASSERT_EQ(cudaMemsetAsync(d_out0.ptr, 0, out0_bytes, stream.stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
  };

  // 1. Uncaptured execution.
  std::vector<uint8_t> uncaptured_raw[3];
  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    for (size_t i = 0; i < expected_inputs; ++i) {
      ASSERT_TRUE(plain->setTensorAddress(built->input_names[i].c_str(),
                                          d_inputs[i].ptr));
    }
    for (int o = 0; o < 3; ++o) {
      ASSERT_TRUE(plain->setTensorAddress(built->output_names[o].c_str(),
                                          d_outputs[o]));
    }
    reset_inputs();
    ASSERT_TRUE(plain->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    for (int o = 0; o < 3; ++o) {
      uncaptured_raw[o].resize(out_bytes[o]);
      ASSERT_EQ(cudaMemcpy(uncaptured_raw[o].data(), d_outputs[o], out_bytes[o],
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
  }

  result->out.resize(out_bytes[0] / sizeof(float));
  result->conv_state_out.resize(out_bytes[1] / sizeof(float));
  result->state_out.resize(out_bytes[2] / sizeof(float));
  std::memcpy(result->out.data(), uncaptured_raw[0].data(), out_bytes[0]);
  std::memcpy(result->conv_state_out.data(), uncaptured_raw[1].data(),
              out_bytes[1]);
  std::memcpy(result->state_out.data(), uncaptured_raw[2].data(), out_bytes[2]);

  for (const auto* vec :
       {&result->out, &result->conv_state_out, &result->state_out}) {
    for (size_t i = 0; i < vec->size(); ++i) {
      ASSERT_TRUE(std::isfinite((*vec)[i])) << "non-finite output at " << i;
    }
  }

  if (!test_capture) return;

  // 2. Whole-graph CUDA graph capture (call 0 = plain, call 1 = capture,
  // call 2 = replay): replay must equal uncaptured byte-for-byte on all 3
  // outputs when starting from identical state buffers.
  {
    absl::LeakCheckDisabler leak_disabler;
    std::unique_ptr<nvinfer1::IRuntimeConfig> runtime_config(
        engine->createRuntimeConfig());
    ASSERT_NE(runtime_config, nullptr);
    ASSERT_TRUE(runtime_config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    std::unique_ptr<nvinfer1::IExecutionContext> captured(
        engine->createExecutionContext(runtime_config.get()));
    ASSERT_NE(captured, nullptr);
    for (size_t i = 0; i < expected_inputs; ++i) {
      ASSERT_TRUE(captured->setTensorAddress(built->input_names[i].c_str(),
                                             d_inputs[i].ptr));
    }
    for (int o = 0; o < 3; ++o) {
      ASSERT_TRUE(captured->setTensorAddress(built->output_names[o].c_str(),
                                             d_outputs[o]));
    }
    for (int call = 0; call < 3; ++call) {
      reset_inputs();
      ASSERT_TRUE(captured->enqueueV3(stream.stream))
          << "enqueueV3 failed on capture call " << call;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "cudaStreamSynchronize failed on capture call " << call;
    }
    for (int o = 0; o < 3; ++o) {
      std::vector<uint8_t> captured_raw(out_bytes[o]);
      ASSERT_EQ(cudaMemcpy(captured_raw.data(), d_outputs[o], out_bytes[o],
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(captured_raw, uncaptured_raw[o])
          << "captured replay differs from uncaptured on output " << o;
    }
  }
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float best = 0.0f;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    best = std::max(best, std::fabs(a[i] - b[i]));
  }
  return best;
}

float MaxAbs(const std::vector<float>& v) {
  float best = 0.0f;
  for (float x : v) best = std::max(best, std::fabs(x));
  return best;
}

void VerifyFusedVsUnfused(const FusionModelConfig& cfg, int32_t num_valid) {
  ScopedEnv bf16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "bf16");
  ScopedEnv shared_env("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0");
  const LoadedModel loaded = BuildFusionModel(cfg);
  ASSERT_NE(loaded.model, nullptr);
  const RunInputs inputs =
      MakeRunInputs(cfg.tokens, cfg.runtime_mask, num_valid, cfg.seed + 99);

  RunOutputs fused;
  {
    ScopedEnv fuse_on("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK", "1");
    RunEngine(loaded, inputs, cfg.runtime_mask, /*test_capture=*/true, &fused);
  }
  EXPECT_NE(fused.layers.find("cuda_fused_gated_delta_block_"),
            std::string::npos);
  EXPECT_EQ(fused.layers.find("cuda_short_conv_"), std::string::npos);
  EXPECT_EQ(fused.layers.find("fused_gdb_proj_concat_"), std::string::npos);
  const char* groups_env =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS");
  const bool groups_on =
      groups_env == nullptr || std::strcmp(groups_env, "0") != 0;
  const char* gemm_groups_env =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS");
  const bool gemm_group_active =
      cfg.tokens > 8 && cfg.tokens % 128 == 0 &&
      (gemm_groups_env == nullptr || std::strcmp(gemm_groups_env, "0") != 0) &&
      LiteRtNvidiaRotatedLinearGemmAvailable();
  if (!cfg.three_way_zba || (cfg.tokens <= 8 && groups_on) ||
      gemm_group_active) {
    EXPECT_EQ(fused.layers.find("Concatenation"), std::string::npos)
        << fused.layers;
    EXPECT_EQ(fused.layers.find("Conc"), std::string::npos) << fused.layers;
    EXPECT_EQ(fused.layers.find("LiteRtNvidiaConcatLastAxis"),
              std::string::npos)
        << fused.layers;
  }
  if (cfg.three_way_zba && !cfg.three_way_non_centered && cfg.tokens > 8) {
    if (gemm_group_active) {
      EXPECT_NE(fused.layers.find("LiteRtNvidiaRotatedLinearGemmGroup"),
                std::string::npos)
          << fused.layers;
      EXPECT_EQ(fused.layers.find("cuda_subbyte_gemv_int2_as_int4_"),
                std::string::npos)
          << fused.layers;
    } else {
      EXPECT_NE(fused.layers.find("cuda_subbyte_gemv_int2_as_int4_"),
                std::string::npos);
    }
  }
  if (cfg.three_way_non_centered) {
    EXPECT_EQ(fused.layers.find("cuda_subbyte_gemv_int2_as_int4_"),
              std::string::npos);
  }

  // Confirm states actually updated from their initial values.
  EXPECT_GT(MaxAbsDiff(fused.conv_state_out, inputs.conv_state), 1e-4f);
  EXPECT_GT(MaxAbsDiff(fused.state_out, inputs.state), 1e-4f);

  RunOutputs unfused;
  {
    ScopedEnv fuse_off("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK", "0");
    RunEngine(loaded, inputs, cfg.runtime_mask, /*test_capture=*/false,
              &unfused);
  }
  EXPECT_EQ(unfused.layers.find("cuda_fused_gated_delta_block_"),
            std::string::npos);
  EXPECT_NE(unfused.layers.find("cuda_short_conv_"), std::string::npos);

  // Fused keeps conv_out in FP32 inside workspace while unfused round-trips
  // conv_out through BF16, so both paths must agree within BF16 carrier error.
  const auto check_close = [](const char* label, const std::vector<float>& f,
                              const std::vector<float>& u) {
    ASSERT_EQ(f.size(), u.size()) << label;
    const float diff = MaxAbsDiff(f, u);
    const float scale = std::max(MaxAbs(f), MaxAbs(u));
    EXPECT_LE(diff, 1.5e-2f + 3e-2f * scale)
        << label << " max_diff=" << diff << " max_abs=" << scale;
  };
  check_close("out", fused.out, unfused.out);
  check_close("conv_state_out", fused.conv_state_out, unfused.conv_state_out);
  check_close("state_out", fused.state_out, unfused.state_out);
}

TEST(GatedDeltaRotatedFusionTest, TwoRotatedLinearCompositesDecode) {
  FusionModelConfig cfg;
  cfg.tokens = 1;
  cfg.runtime_mask = false;
  cfg.three_way_zba = false;
  cfg.sigmoid_gate = false;
  cfg.seed = 101;
  VerifyFusedVsUnfused(cfg, /*num_valid=*/1);

  // Non-symmetric rotation transpose control: transposing rot_d must change
  // the fused block output materially.
  ScopedEnv bf16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "bf16");
  ScopedEnv shared_env("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "0");
  ScopedEnv fuse_on("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK", "1");
  const RunInputs inputs = MakeRunInputs(1, false, 1, cfg.seed + 99);
  RunOutputs normal_out;
  RunEngine(BuildFusionModel(cfg), inputs, false, false, &normal_out);
  FusionModelConfig transposed_cfg = cfg;
  transposed_cfg.transpose_rot_d = true;
  RunOutputs transposed_out;
  RunEngine(BuildFusionModel(transposed_cfg), inputs, false, false,
            &transposed_out);
  EXPECT_GT(MaxAbsDiff(normal_out.out, transposed_out.out), 1e-2f);
}

TEST(GatedDeltaRotatedFusionTest, TwoRotatedLinearCompositesPrefill) {
  FusionModelConfig cfg;
  cfg.tokens = 128;
  cfg.runtime_mask = true;
  cfg.three_way_zba = false;
  cfg.sigmoid_gate = true;
  cfg.seed = 202;
  VerifyFusedVsUnfused(cfg, /*num_valid=*/96);
}

TEST(GatedDeltaRotatedFusionTest, ThreeWayMixedBitwidthConcatDecode) {
  FusionModelConfig cfg;
  cfg.tokens = 1;
  cfg.runtime_mask = false;
  cfg.three_way_zba = true;
  cfg.sigmoid_gate = true;
  cfg.seed = 303;
  VerifyFusedVsUnfused(cfg, /*num_valid=*/1);
}

TEST(GatedDeltaRotatedFusionTest, ThreeWayMixedBitwidthConcatPrefill) {
  FusionModelConfig cfg;
  cfg.tokens = 128;
  cfg.runtime_mask = true;
  cfg.three_way_zba = true;
  cfg.sigmoid_gate = false;
  cfg.seed = 404;
  VerifyFusedVsUnfused(cfg, /*num_valid=*/80);
}

TEST(GatedDeltaRotatedFusionTest, ThreeWayAllNonCenteredConcatPrefill) {
  FusionModelConfig cfg;
  cfg.tokens = 128;
  cfg.runtime_mask = true;
  cfg.three_way_zba = true;
  cfg.three_way_non_centered = true;
  cfg.sigmoid_gate = false;
  cfg.seed = 505;
  VerifyFusedVsUnfused(cfg, /*num_valid=*/96);
}

}  // namespace
}  // namespace litert::nvidia
