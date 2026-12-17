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

// Whole-graph CUDA graph capture tests
// (CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE) for plain-routed INT8 MoE (behind
// TensorRT SOFTMAX -> TOPK_V2 -> SUM -> DIV) and top-level Kronecker input
// rotation chains lowered to LiteRtNvidiaKroneckerRotation.

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_limits.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::moe_ext_reference;

// Whether LiteRtNvidiaLaunchMoeHiddenRotation runs two stages in one launch
// (LITERT_NVIDIA_MOE_ROTATION_FUSED is not 0): which rounding the plugin's
// output has (ref::RotateHiddenBf16AsLaunched).
bool RotationFusedFromEnvironment() {
  const char* value = std::getenv("LITERT_NVIDIA_MOE_ROTATION_FUSED");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

int32_t EnvPositiveInt(const char* name, int32_t fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return fallback;
  char* end = nullptr;
  const long long parsed = std::strtoll(value, &end, 10);
  if (end == value || *end != '\0' || parsed <= 0 ||
      parsed > std::numeric_limits<int32_t>::max()) {
    return fallback;
  }
  return static_cast<int32_t>(parsed);
}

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

struct MappedModelFile {
  std::string path;
  const uint8_t* mapping = nullptr;
  size_t size = 0;

  bool Create(const std::string& prefix, const std::vector<uint8_t>& bytes) {
    path = ::testing::TempDir() + "/" + prefix + ".XXXXXX";
    const int fd = mkstemp(path.data());
    if (fd < 0) return false;
#ifdef _WIN32
    const ssize_t wrote =
        _write(fd, bytes.data(), static_cast<unsigned>(bytes.size()));
#else
    const ssize_t wrote = write(fd, bytes.data(), bytes.size());
#endif
    if (wrote != static_cast<ssize_t>(bytes.size())) {
#ifdef _WIN32
      _close(fd);
#else
      close(fd);
#endif
      return false;
    }
    void* mapped =
        mmap(nullptr, bytes.size(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
#ifdef _WIN32
    _close(fd);
#else
    close(fd);
#endif
    if (mapped == MAP_FAILED) return false;
    mapping = static_cast<const uint8_t*>(mapped);
    size = bytes.size();
    return true;
  }

  ~MappedModelFile() {
    if (mapping != nullptr) {
      munmap(const_cast<uint8_t*>(mapping), size);
    }
    if (!path.empty()) {
#ifdef _WIN32
      NvidiaUnlink(path.c_str());
#else
      unlink(path.c_str());
#endif
    }
  }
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

bool ContainsIgnoreCase(const std::string& haystack,
                        const std::string& needle) {
  if (needle.empty()) return true;
  auto to_lower = [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  };
  std::string h(haystack.size(), '\0');
  std::string n(needle.size(), '\0');
  std::transform(haystack.begin(), haystack.end(), h.begin(), to_lower);
  std::transform(needle.begin(), needle.end(), n.begin(), to_lower);
  return h.find(n) != std::string::npos;
}

std::vector<float> MakeOrthogonal(int32_t n, uint32_t seed) {
  if (n <= 1) return std::vector<float>(static_cast<size_t>(n) * n, 1.0f);
  if (n == 2) {
    const double th = 0.6 + 0.1 * static_cast<double>(seed % 7u);
    const float c = static_cast<float>(std::cos(th));
    const float s = static_cast<float>(std::sin(th));
    return {c, -s, s, c};
  }
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  const size_t sn = static_cast<size_t>(n);
  std::vector<double> q(sn * sn, 0.0);
  for (size_t r = 0; r < sn; ++r) q[r * sn + ((r + 1) % sn)] = 1.0;
  for (int step = 0; step < 4; ++step) {
    std::vector<double> v(sn);
    double norm_sq = 0.0;
    for (size_t i = 0; i < sn; ++i) {
      v[i] = dist(rng);
      norm_sq += v[i] * v[i];
    }
    if (norm_sq < 1e-12) continue;
    const double scale = 2.0 / norm_sq;
    std::vector<double> next(q.size(), 0.0);
    for (size_t r = 0; r < sn; ++r) {
      double dot = 0.0;
      for (size_t k = 0; k < sn; ++k) dot += q[r * sn + k] * v[k];
      for (size_t c = 0; c < sn; ++c) {
        next[r * sn + c] = q[r * sn + c] - scale * dot * v[c];
      }
    }
    q = std::move(next);
  }
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

std::vector<float> TransposeMatrix(const std::vector<float>& mat, int32_t n) {
  std::vector<float> out(mat.size());
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      out[static_cast<size_t>(c) * n + r] = mat[static_cast<size_t>(r) * n + c];
    }
  }
  return out;
}

void ExpectNonSymmetric(const std::vector<float>& mat, int32_t n) {
  if (n <= 1) return;
  float max_asym = 0.0f;
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = r + 1; c < n; ++c) {
      max_asym =
          std::max(max_asym, std::fabs(mat[static_cast<size_t>(r) * n + c] -
                                       mat[static_cast<size_t>(c) * n + r]));
    }
  }
  EXPECT_GT(max_asym, 1e-2f);
}

// Quantizes a [n, n] FP32 matrix to per-axis (dim 0) signed INT8 with zero
// point 0, returning packed INT8 bytes, per-row scales, and dequantized FP32.
struct QuantInt8Square {
  std::vector<uint8_t> bytes;
  std::vector<float> scales;
  std::vector<int64_t> zps;
  std::vector<float> decoded;
};

QuantInt8Square QuantizeSquareInt8(const std::vector<float>& mat, int32_t n) {
  QuantInt8Square q;
  q.bytes.resize(static_cast<size_t>(n) * n);
  q.scales.resize(n);
  q.zps.assign(n, 0);
  q.decoded.resize(static_cast<size_t>(n) * n);
  for (int32_t r = 0; r < n; ++r) {
    float max_abs = 0.0f;
    for (int32_t c = 0; c < n; ++c) {
      max_abs =
          std::max(max_abs, std::fabs(mat[static_cast<size_t>(r) * n + c]));
    }
    const float scale = std::max(max_abs / 127.0f, 1e-5f);
    q.scales[r] = scale;
    for (int32_t c = 0; c < n; ++c) {
      const size_t idx = static_cast<size_t>(r) * n + c;
      int qi = static_cast<int>(std::lround(mat[idx] / scale));
      qi = std::clamp(qi, -127, 127);
      q.bytes[idx] = static_cast<uint8_t>(static_cast<int8_t>(qi));
      q.decoded[idx] = static_cast<float>(qi) * scale;
    }
  }
  return q;
}

// Appends a 1-stage (rank-2 FC) or 2-stage (rank-4 FC + TRANSPOSE) Kronecker
// input rotation chain onto `x` [1, rows, m * d].
LiteRtTensorT& AddKroneckerInputRotationChain(
    LiteRtSubgraphT& graph, LiteRtTensorT& x, int32_t rows, int32_t d,
    int32_t m, bool two_stage, const QuantInt8Square& q_d,
    const QuantInt8Square* q_m,
    std::vector<std::vector<uint8_t>>* owned_storage) {
  auto make_t = [&](const std::string& name, LiteRtElementType ty,
                    std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = graph.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(ty, std::move(dims)));
    return t;
  };
  auto make_const = [&](const std::string& name, LiteRtElementType ty,
                        std::vector<int32_t> dims, const void* data,
                        size_t sz) -> LiteRtTensorT& {
    owned_storage->emplace_back(static_cast<const uint8_t*>(data),
                                static_cast<const uint8_t*>(data) + sz);
    auto& t = make_t(name, ty, std::move(dims));
    SetWeightsFromUnownedBuffer(
        t.Weights(),
        litert::BufferRef<uint8_t>(owned_storage->back().data(), sz));
    return t;
  };
  auto add_reshape = [&](LiteRtTensorT& in, std::vector<int32_t> dims,
                         const std::string& name) -> LiteRtTensorT& {
    auto& sh = make_const(name + "_shape", kLiteRtElementTypeInt32,
                          {static_cast<int32_t>(dims.size())}, dims.data(),
                          dims.size() * sizeof(int32_t));
    auto& out = make_t(name + "_out", kLiteRtElementTypeFloat32, dims);
    auto& op = graph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&sh, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  };
  auto add_fc = [&](LiteRtTensorT& in, const QuantInt8Square& q, int32_t n,
                    std::vector<int32_t> out_dims,
                    const std::string& name) -> LiteRtTensorT& {
    auto& w = make_const(name + "_w", kLiteRtElementTypeInt8, {n, n},
                         q.bytes.data(), q.bytes.size());
    w.SetQarams(MakePerChannelQuantization(
        q.scales, q.zps, /*quantized_dimension=*/0, [&](size_t sz) -> uint8_t* {
          owned_storage->emplace_back(sz, 0);
          return owned_storage->back().data();
        }));
    auto& out =
        make_t(name + "_out", kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = graph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&w, op);
    litert::internal::AttachOutput(&out, op);
    tflite::FullyConnectedOptionsT opts;
    opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    opts.weights_format = tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
    opts.keep_num_dims = true;
    opts.asymmetric_quantize_inputs = false;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    return out;
  };
  auto add_transpose = [&](LiteRtTensorT& in, std::vector<int32_t> perm,
                           std::vector<int32_t> out_dims,
                           const std::string& name) -> LiteRtTensorT& {
    auto& pt = make_const(name + "_perm", kLiteRtElementTypeInt32,
                          {static_cast<int32_t>(perm.size())}, perm.data(),
                          perm.size() * sizeof(int32_t));
    auto& out =
        make_t(name + "_out", kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = graph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflTranspose);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&pt, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  };

  const int32_t dim = m * d;
  if (!two_stage) {
    auto& r1 = add_reshape(x, {rows * m, d}, "krot_r1");
    auto& fc1 = add_fc(r1, q_d, d, {rows * m, d}, "krot_fc1");
    return add_reshape(fc1, {1, rows, dim}, "krot_r2");
  }
  auto& r1 = add_reshape(x, {1, rows, m, d}, "krot_r1");
  auto& fc1 = add_fc(r1, q_d, d, {1, rows, m, d}, "krot_fc1");
  auto& tr1 = add_transpose(fc1, {0, 1, 3, 2}, {1, rows, d, m}, "krot_tr1");
  auto& fc2 = add_fc(tr1, *q_m, m, {1, rows, d, m}, "krot_fc2");
  auto& tr2 = add_transpose(fc2, {0, 1, 3, 2}, {1, rows, m, d}, "krot_tr2");
  return add_reshape(tr2, {1, rows, dim}, "krot_r2");
}

// Builds `graph`, runs once uncaptured, then runs 3x under
// CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE (plain, capture, replay) and asserts
// every call succeeds and replay output matches uncaptured output byte-exact.
void BuildAndRunWholeGraphCapture(
    LiteRtSubgraphT& graph, const std::string* model_path,
    const std::vector<std::vector<float>>& float_inputs,
    std::vector<float>* uncaptured_out, std::string* layers_out) {
  std::unique_ptr<TensorRtWeightStoreBuilder> store_ptr;
  if (model_path != nullptr) {
    constexpr size_t kGranule = 4096;
    auto store = TensorRtWeightStoreBuilder::Create(*model_path, kGranule,
                                                    /*segment_bytes=*/kGranule);
    ASSERT_TRUE(store.HasValue()) << store.Error().Message();
    store_ptr = std::move(*store);
  }
  ScopedEnv env_fc("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                   "cuda_gemv");
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph), {},
      store_ptr.get());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), float_inputs.size());
  ASSERT_EQ(built->output_names.size(), 1u);

  SetMoeArenaLoadingEnabled(true);
  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);

  if (layers_out != nullptr) {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    *layers_out = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
  }

  std::vector<ScopedDeviceBuffer> d_ins(float_inputs.size());
  for (size_t i = 0; i < float_inputs.size(); ++i) {
    const size_t bytes = float_inputs[i].size() * sizeof(float);
    ASSERT_TRUE(d_ins[i].Allocate(bytes));
    ASSERT_EQ(cudaMemcpy(d_ins[i].ptr, float_inputs[i].data(), bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  const size_t out_elems = float_inputs[0].size();
  const size_t out_bytes = out_elems * sizeof(float);
  ScopedDeviceBuffer d_out;
  ASSERT_TRUE(d_out.Allocate(out_bytes));

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  // 1. Uncaptured execution.
  std::vector<uint8_t> uncaptured_raw(out_bytes, 0);
  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    for (size_t i = 0; i < float_inputs.size(); ++i) {
      ASSERT_TRUE(
          plain->setTensorAddress(built->input_names[i].c_str(), d_ins[i].ptr));
    }
    ASSERT_TRUE(
        plain->setTensorAddress(built->output_names[0].c_str(), d_out.ptr));
    ASSERT_EQ(cudaMemsetAsync(d_out.ptr, 0, out_bytes, stream.stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_TRUE(plain->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(uncaptured_raw.data(), d_out.ptr, out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  uncaptured_out->resize(out_elems);
  std::memcpy(uncaptured_out->data(), uncaptured_raw.data(), out_bytes);
  for (size_t i = 0; i < out_elems; ++i) {
    ASSERT_TRUE(std::isfinite((*uncaptured_out)[i])) << "at " << i;
  }

  // 2. Whole-graph CUDA graph capture (call 0 plain, call 1 capture, call 2
  // replay), matching dispatch_api.cc.
  std::vector<uint8_t> captured_raw(out_bytes, 0);
  {
    // Scope HeapLeakChecker disable strictly to TensorRT-RTX's internal
    // kWHOLE_GRAPH_CAPTURE host allocations.
    absl::LeakCheckDisabler leak_disabler;
    std::unique_ptr<nvinfer1::IRuntimeConfig> runtime_config(
        engine->createRuntimeConfig());
    ASSERT_NE(runtime_config, nullptr);
    ASSERT_TRUE(runtime_config->setCudaGraphStrategy(
        nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
    std::unique_ptr<nvinfer1::IExecutionContext> captured(
        engine->createExecutionContext(runtime_config.get()));
    ASSERT_NE(captured, nullptr);
    for (size_t i = 0; i < float_inputs.size(); ++i) {
      ASSERT_TRUE(captured->setTensorAddress(built->input_names[i].c_str(),
                                             d_ins[i].ptr));
    }
    ASSERT_TRUE(
        captured->setTensorAddress(built->output_names[0].c_str(), d_out.ptr));
    for (int step = 0; step < 3; ++step) {
      ASSERT_EQ(cudaMemsetAsync(d_out.ptr, 0, out_bytes, stream.stream),
                cudaSuccess)
          << "step " << step;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "step " << step;
      ASSERT_TRUE(captured->enqueueV3(stream.stream)) << "step " << step;
      ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess)
          << "step " << step;
    }
    ASSERT_EQ(cudaMemcpy(captured_raw.data(), d_out.ptr, out_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
  EXPECT_EQ(captured_raw, uncaptured_raw);
}

// Helper: adds SOFTMAX -> TOPK_V2 -> SUM -> DIV -> 12-input plain-routed INT8
// moe (with non-symmetric hidden rotation) into `graph`, reading `x` and
// `logits_in`.
struct Int8MoeGraphData {
  int32_t experts = 4;
  int32_t top_k = 2;
  int32_t model_dim = 64;
  int32_t hidden_dim = 128;
  int32_t rot_d = 32;
  std::vector<uint8_t> gate_w, up_w, down_w;
  std::vector<float> gate_s, up_s, down_s;
  std::vector<float> per_expert_scale;
  std::vector<float> q2, q1;
  size_t off[6] = {};
  size_t sz[6] = {};
};

Int8MoeGraphData MakeInt8MoeData(uint32_t seed, int32_t model_dim = 64) {
  Int8MoeGraphData d;
  d.model_dim = model_dim;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.02f);
  const size_t gate_rows = static_cast<size_t>(d.hidden_dim) * d.experts;
  const size_t down_rows = static_cast<size_t>(d.model_dim) * d.experts;
  d.gate_w.resize(gate_rows * d.model_dim);
  d.up_w.resize(gate_rows * d.model_dim);
  d.down_w.resize(down_rows * d.hidden_dim);
  for (uint8_t& b : d.gate_w) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : d.up_w) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : d.down_w) b = static_cast<uint8_t>(byte_dist(rng));
  d.gate_s.resize(gate_rows);
  d.up_s.resize(gate_rows);
  d.down_s.resize(down_rows);
  for (float& s : d.gate_s) s = scale_dist(rng);
  for (float& s : d.up_s) s = scale_dist(rng);
  for (float& s : d.down_s) s = scale_dist(rng);
  d.per_expert_scale = {1.0f, 0.75f, 1.25f, 0.6f};
  d.q2 = MakeOrthogonal(d.rot_d, seed + 11);
  d.q1 = MakeOrthogonal(d.hidden_dim / d.rot_d, seed + 23);
  ExpectNonSymmetric(d.q2, d.rot_d);
  ExpectNonSymmetric(d.q1, d.hidden_dim / d.rot_d);
  return d;
}

LiteRtTensorT& AddPlainRoutedInt8Moe(LiteRtSubgraphT& graph,
                                     const MappedModelFile& mapped,
                                     const Int8MoeGraphData& d,
                                     LiteRtTensorT& x, LiteRtTensorT& logits_in,
                                     int32_t rows,
                                     std::vector<std::vector<uint8_t>>* owned) {
  auto make_t = [&](const std::string& name, LiteRtElementType ty,
                    std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = graph.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(ty, std::move(dims)));
    return t;
  };
  auto make_const = [&](const std::string& name, LiteRtElementType ty,
                        std::vector<int32_t> dims, const void* data,
                        size_t sz) -> LiteRtTensorT& {
    owned->emplace_back(static_cast<const uint8_t*>(data),
                        static_cast<const uint8_t*>(data) + sz);
    auto& t = make_t(name, ty, std::move(dims));
    SetWeightsFromUnownedBuffer(
        t.Weights(), litert::BufferRef<uint8_t>(owned->back().data(), sz));
    return t;
  };
  auto make_op = [&](LiteRtOpCode code,
                     std::initializer_list<LiteRtTensorT*> ins,
                     std::initializer_list<LiteRtTensorT*> outs) -> LiteRtOpT& {
    auto& o = graph.EmplaceOp();
    o.SetOpCode(code);
    for (auto* in : ins) litert::internal::AttachInput(in, o);
    for (auto* out : outs) litert::internal::AttachOutput(out, o);
    return o;
  };

  auto& probs =
      make_t("probs", kLiteRtElementTypeFloat32, {1, rows, d.experts});
  auto& sm = make_op(kLiteRtOpCodeTflSoftmax, {&logits_in}, {&probs});
  {
    tflite::SoftmaxOptionsT opts;
    opts.beta = 1.0f;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(sm, std::move(u));
  }
  const int32_t k_val = d.top_k;
  auto& k_t =
      make_const("k", kLiteRtElementTypeInt32, {}, &k_val, sizeof(k_val));
  auto& top_vals =
      make_t("top_vals", kLiteRtElementTypeFloat32, {1, rows, d.top_k});
  auto& top_idx_t =
      make_t("top_idx", kLiteRtElementTypeInt32, {1, rows, d.top_k});
  auto& topk =
      make_op(kLiteRtOpCodeTflTopkV2, {&probs, &k_t}, {&top_vals, &top_idx_t});
  {
    tflite::BuiltinOptionsUnion u;
    u.Set(tflite::TopKV2OptionsT{});
    litert::internal::SetTflOptions(topk, std::move(u));
  }
  const int32_t sum_axis = 2;
  auto& axis_t = make_const("axis", kLiteRtElementTypeInt32, {1}, &sum_axis,
                            sizeof(sum_axis));
  auto& total = make_t("total", kLiteRtElementTypeFloat32, {1, rows, 1});
  auto& sum = make_op(kLiteRtOpCodeTflSum, {&top_vals, &axis_t}, {&total});
  {
    tflite::ReducerOptionsT opts;
    opts.keep_dims = true;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(sum, std::move(u));
  }
  auto& top_w_t =
      make_t("top_w", kLiteRtElementTypeFloat32, {1, rows, d.top_k});
  auto& div = make_op(kLiteRtOpCodeTflDiv, {&top_vals, &total}, {&top_w_t});
  {
    tflite::BuiltinOptionsUnion u;
    u.Set(tflite::DivOptionsT{});
    litert::internal::SetTflOptions(div, std::move(u));
  }

  std::vector<LiteRtTensorT*> inputs = {&x, &top_w_t, &top_idx_t};
  for (int p = 0; p < 3; ++p) {
    const int32_t od = p == 2 ? d.model_dim : d.hidden_dim;
    const int32_t id = p == 2 ? d.hidden_dim : d.model_dim;
    auto& w = make_t("w" + std::to_string(p), kLiteRtElementTypeInt8,
                     {od, d.experts, 1, id});
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(mapped.mapping + d.off[p], d.sz[p]));
    auto& s = make_t("s" + std::to_string(p), kLiteRtElementTypeFloat32,
                     {od, d.experts, 1, 1});
    SetWeightsFromUnownedBuffer(
        s.Weights(),
        litert::BufferRef<uint8_t>(mapped.mapping + d.off[p + 3], d.sz[p + 3]));
    inputs.push_back(&w);
    inputs.push_back(&s);
  }
  auto& pes = make_const("pes", kLiteRtElementTypeFloat32, {1, 1, 1, d.experts},
                         d.per_expert_scale.data(),
                         d.per_expert_scale.size() * sizeof(float));
  auto& q2 = make_const("q2", kLiteRtElementTypeFloat32, {d.rot_d, d.rot_d},
                        d.q2.data(), d.q2.size() * sizeof(float));
  const int32_t hm = d.hidden_dim / d.rot_d;
  auto& q1 = make_const("q1", kLiteRtElementTypeFloat32, {hm, hm}, d.q1.data(),
                        d.q1.size() * sizeof(float));
  inputs.push_back(&pes);
  inputs.push_back(&q2);
  inputs.push_back(&q1);

  auto& out =
      make_t("moe_out", kLiteRtElementTypeFloat32, {1, rows, d.model_dim});
  auto& moe_op = graph.EmplaceOp();
  moe_op.SetOpCode(kLiteRtOpCodeTflCustom);
  moe_op.SetCustomCode("moe");
  for (auto* in : inputs) litert::internal::AttachInput(in, moe_op);
  litert::internal::AttachOutput(&out, moe_op);
  flexbuffers::Builder fb;
  const auto m = fb.StartMap();
  fb.Int("num_experts", d.experts);
  fb.Int("num_active_experts", d.top_k);
  fb.Int("model_dim", d.model_dim);
  fb.Int("hidden_dim", d.hidden_dim);
  fb.String("activation", "silu");
  fb.String("weight_type", "int8");
  fb.Int("hidden_rot_q2_input_index", 10);
  fb.Int("hidden_rot_q1_input_index", 11);
  fb.EndMap(m);
  fb.Finish();
  moe_op.SetCustomOptions(fb.GetBuffer().data(), fb.GetBuffer().size());
  return out;
}

TEST(MoeExtGraphCaptureTest, PlainRoutedInt8MoeWholeGraphCapture) {
  for (int32_t rows : {1, 128}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    Int8MoeGraphData d = MakeInt8MoeData(1100 + rows);
    std::vector<uint8_t> file_bytes;
    auto append = [&](int idx, const void* ptr, size_t n) {
      while (file_bytes.size() % 16 != 0) file_bytes.push_back(0);
      d.off[idx] = file_bytes.size();
      d.sz[idx] = n;
      const auto* p = static_cast<const uint8_t*>(ptr);
      file_bytes.insert(file_bytes.end(), p, p + n);
    };
    append(0, d.gate_w.data(), d.gate_w.size());
    append(1, d.up_w.data(), d.up_w.size());
    append(2, d.down_w.data(), d.down_w.size());
    append(3, d.gate_s.data(), d.gate_s.size() * sizeof(float));
    append(4, d.up_s.data(), d.up_s.size() * sizeof(float));
    append(5, d.down_s.data(), d.down_s.size() * sizeof(float));

    MappedModelFile mapped;
    ASSERT_TRUE(mapped.Create("moe_int8_cap", file_bytes));
    ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                       mapped.path.c_str());

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& x = graph.EmplaceTensor();
    x.SetName("x");
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {1, rows, d.model_dim}));
    auto& logits = graph.EmplaceTensor();
    logits.SetName("logits");
    logits.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, rows, d.experts}));
    graph.Inputs() = {&x, &logits};

    std::vector<std::vector<uint8_t>> owned;
    auto& out =
        AddPlainRoutedInt8Moe(graph, mapped, d, x, logits, rows, &owned);
    graph.Outputs() = {&out};

    std::mt19937 rng(1200 + rows);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<float> act(static_cast<size_t>(rows) * d.model_dim);
    for (float& v : act) v = ref::RoundToBf16(dist(rng));
    std::vector<float> logits_vals(static_cast<size_t>(rows) * d.experts);
    for (int32_t r = 0; r < rows; ++r) {
      logits_vals[r * d.experts + 0] = ref::RoundToBf16(1.25f - 0.1f * (r % 5));
      logits_vals[r * d.experts + 1] = ref::RoundToBf16(-0.5f + 0.1f * (r % 3));
      logits_vals[r * d.experts + 2] = ref::RoundToBf16(2.0f - 0.2f * (r % 4));
      logits_vals[r * d.experts + 3] =
          ref::RoundToBf16(0.25f + 0.15f * (r % 4));
    }

    std::vector<float> got;
    std::string layers;
    BuildAndRunWholeGraphCapture(graph, &mapped.path, {act, logits_vals}, &got,
                                 &layers);
    EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;
    EXPECT_TRUE(ContainsIgnoreCase(layers, "topk")) << layers;

    std::vector<int32_t> top_idx;
    std::vector<float> top_w;
    ref::RouteFromLogits(logits_vals, rows, d.experts, d.top_k,
                         /*renormalize=*/true, /*select_bf16_prob=*/false,
                         top_idx, top_w);
    ref::MoeRefParams rp;
    rp.rows = rows;
    rp.top_k = d.top_k;
    rp.experts = d.experts;
    rp.model_dim = d.model_dim;
    rp.hidden_dim = d.hidden_dim;
    rp.gate_mode = 3;
    rp.weight_encoding = ref::WeightEncoding::kInt8;
    rp.hidden_rot_d = d.rot_d;
    rp.hidden_rot_q2 = d.q2.data();
    rp.hidden_rot_q1 = d.q1.data();
    const std::vector<float> expected = ref::EvalMoeOp(
        rp, act, top_idx, top_w, d.gate_w.data(), d.gate_s.data(),
        d.up_w.data(), d.up_s.data(), d.down_w.data(), d.down_s.data(),
        d.per_expert_scale.data());
    float max_abs = 0.0f;
    for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
    const float tol = std::max(0.02f, 0.02f * max_abs);
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
    }

    // Transpose controls on non-symmetric q2 and q1.
    const std::vector<float> q2_t = TransposeMatrix(d.q2, d.rot_d);
    ref::MoeRefParams rp_q2_t = rp;
    rp_q2_t.hidden_rot_q2 = q2_t.data();
    const std::vector<float> exp_q2_t = ref::EvalMoeOp(
        rp_q2_t, act, top_idx, top_w, d.gate_w.data(), d.gate_s.data(),
        d.up_w.data(), d.up_s.data(), d.down_w.data(), d.down_s.data(),
        d.per_expert_scale.data());
    float diff_q2 = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
      diff_q2 = std::max(diff_q2, std::fabs(got[i] - exp_q2_t[i]));
    }
    EXPECT_GT(diff_q2, tol);

    const int32_t hm = d.hidden_dim / d.rot_d;
    const std::vector<float> q1_t = TransposeMatrix(d.q1, hm);
    ref::MoeRefParams rp_q1_t = rp;
    rp_q1_t.hidden_rot_q1 = q1_t.data();
    const std::vector<float> exp_q1_t = ref::EvalMoeOp(
        rp_q1_t, act, top_idx, top_w, d.gate_w.data(), d.gate_s.data(),
        d.up_w.data(), d.up_s.data(), d.down_w.data(), d.down_s.data(),
        d.per_expert_scale.data());
    float diff_q1 = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
      diff_q1 = std::max(diff_q1, std::fabs(got[i] - exp_q1_t[i]));
    }
    EXPECT_GT(diff_q1, tol);
  }
}

TEST(MoeExtGraphCaptureTest, MoeInputKroneckerChainWholeGraphCapture) {
  const int32_t d = EnvPositiveInt("LITERT_TEST_ROT_D", 16);
  const int32_t m = EnvPositiveInt("LITERT_TEST_ROT_M", 8);
  const int32_t rows = EnvPositiveInt("LITERT_TEST_ROT_ROWS", 1);
  const int32_t dim = d * m;

  const std::vector<float> q2_raw = MakeOrthogonal(d, 2101);
  const std::vector<float> q1_raw = MakeOrthogonal(m, 2102);
  ExpectNonSymmetric(q2_raw, d);
  ExpectNonSymmetric(q1_raw, m);
  const QuantInt8Square q_d = QuantizeSquareInt8(q2_raw, d);
  const QuantInt8Square q_m = QuantizeSquareInt8(q1_raw, m);

  std::mt19937 rng(2103);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> act(static_cast<size_t>(rows) * dim);
  std::vector<uint16_t> act_bf16(act.size());
  for (size_t i = 0; i < act.size(); ++i) {
    act_bf16[i] = ref::FloatToBf16Bits(dist(rng));
    act[i] = ref::Bf16BitsToFloat(act_bf16[i]);
  }

  for (bool two_stage : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "two_stage=" << two_stage << " d=" << d
                                      << " m=" << m << " rows=" << rows);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& x = graph.EmplaceTensor();
    x.SetName("x");
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, rows, dim}));
    graph.Inputs() = {&x};
    std::vector<std::vector<uint8_t>> owned;
    auto& out =
        AddKroneckerInputRotationChain(graph, x, rows, d, m, two_stage, q_d,
                                       two_stage ? &q_m : nullptr, &owned);
    graph.Outputs() = {&out};

    std::vector<float> got;
    std::string layers;
    BuildAndRunWholeGraphCapture(graph, /*model_path=*/nullptr, {act}, &got,
                                 &layers);
    const char* sw = std::getenv("LITERT_NVIDIA_TENSORRT_MOE_INPUT_ROTATION");
    const bool fused_expected = sw == nullptr || std::strcmp(sw, "0") != 0;
    if (fused_expected) {
      EXPECT_NE(layers.find("cuda_kronecker_rotation_"), std::string::npos)
          << layers;
      EXPECT_EQ(layers.find("Fc"), std::string::npos) << layers;
      EXPECT_EQ(layers.find("Matrix Multiply"), std::string::npos) << layers;
    } else {
      EXPECT_EQ(layers.find("cuda_kronecker_rotation_"), std::string::npos)
          << layers;
    }

    // Reference + non-symmetric transpose controls for synthetic sizes.
    const int64_t work = static_cast<int64_t>(rows) * dim * (d + m);
    if (work <= 4'000'000) {
      std::vector<uint16_t> exp_bf16 = act_bf16;
      ref::RotateHiddenBf16AsLaunched(exp_bf16.data(), rows, dim, d,
                                      q_d.decoded.data(),
                                      two_stage ? q_m.decoded.data() : nullptr,
                                      RotationFusedFromEnvironment());
      ASSERT_EQ(got.size(), exp_bf16.size());
      // Up to this width every way the plugin rotates a row rounds it as
      // the reference does; a wider row's rounding depends on the kernel
      // that takes its shape.
      const bool bitwise =
          fused_expected && dim <= ref::kHiddenRotationFusedMaxDim;
      for (size_t i = 0; i < got.size(); ++i) {
        if (bitwise) {
          EXPECT_EQ(ref::FloatToBf16Bits(got[i]), exp_bf16[i]) << "idx=" << i;
        } else {
          EXPECT_NEAR(got[i], ref::Bf16BitsToFloat(exp_bf16[i]), 0.05f)
              << "idx=" << i;
        }
      }

      const std::vector<float> q2_t = TransposeMatrix(q_d.decoded, d);
      std::vector<uint16_t> exp_q2_t = act_bf16;
      ref::RotateHiddenBf16AsLaunched(exp_q2_t.data(), rows, dim, d,
                                      q2_t.data(),
                                      two_stage ? q_m.decoded.data() : nullptr,
                                      RotationFusedFromEnvironment());
      EXPECT_NE(exp_bf16, exp_q2_t);
      if (two_stage && m > 1) {
        const std::vector<float> q1_t = TransposeMatrix(q_m.decoded, m);
        std::vector<uint16_t> exp_q1_t = act_bf16;
        ref::RotateHiddenBf16AsLaunched(exp_q1_t.data(), rows, dim, d,
                                        q_d.decoded.data(), q1_t.data(),
                                        RotationFusedFromEnvironment());
        EXPECT_NE(exp_bf16, exp_q1_t);
      }
    }
  }
}

TEST(MoeExtGraphCaptureTest,
     MoeInputKroneckerChainFeedingInt8MoeWholeGraphCapture) {
  constexpr int32_t kRows = 1;
  constexpr int32_t kInD = 16;
  constexpr int32_t kInM = 4;
  constexpr int32_t kModelDim = kInD * kInM;  // 64

  const std::vector<float> in_q2_raw = MakeOrthogonal(kInD, 3101);
  const std::vector<float> in_q1_raw = MakeOrthogonal(kInM, 3102);
  ExpectNonSymmetric(in_q2_raw, kInD);
  ExpectNonSymmetric(in_q1_raw, kInM);
  const QuantInt8Square in_q_d = QuantizeSquareInt8(in_q2_raw, kInD);
  const QuantInt8Square in_q_m = QuantizeSquareInt8(in_q1_raw, kInM);

  Int8MoeGraphData d = MakeInt8MoeData(3103, kModelDim);
  std::vector<uint8_t> file_bytes;
  auto append = [&](int idx, const void* ptr, size_t n) {
    while (file_bytes.size() % 16 != 0) file_bytes.push_back(0);
    d.off[idx] = file_bytes.size();
    d.sz[idx] = n;
    const auto* p = static_cast<const uint8_t*>(ptr);
    file_bytes.insert(file_bytes.end(), p, p + n);
  };
  append(0, d.gate_w.data(), d.gate_w.size());
  append(1, d.up_w.data(), d.up_w.size());
  append(2, d.down_w.data(), d.down_w.size());
  append(3, d.gate_s.data(), d.gate_s.size() * sizeof(float));
  append(4, d.up_s.data(), d.up_s.size() * sizeof(float));
  append(5, d.down_s.data(), d.down_s.size() * sizeof(float));

  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_inrot_int8_cap", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& x = graph.EmplaceTensor();
  x.SetName("x");
  x.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kRows, kModelDim}));
  auto& logits = graph.EmplaceTensor();
  logits.SetName("logits");
  logits.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kRows, d.experts}));
  graph.Inputs() = {&x, &logits};

  std::vector<std::vector<uint8_t>> owned;
  auto& x_rot = AddKroneckerInputRotationChain(
      graph, x, kRows, kInD, kInM, /*two_stage=*/true, in_q_d, &in_q_m, &owned);
  auto& out =
      AddPlainRoutedInt8Moe(graph, mapped, d, x_rot, logits, kRows, &owned);
  graph.Outputs() = {&out};

  std::mt19937 rng(3104);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<float> act(kModelDim);
  std::vector<uint16_t> act_bf16(kModelDim);
  for (int i = 0; i < kModelDim; ++i) {
    act_bf16[i] = ref::FloatToBf16Bits(dist(rng));
    act[i] = ref::Bf16BitsToFloat(act_bf16[i]);
  }
  const std::vector<float> logits_vals = {
      ref::RoundToBf16(1.25f), ref::RoundToBf16(-0.5f), ref::RoundToBf16(2.0f),
      ref::RoundToBf16(0.25f)};

  std::vector<float> got;
  std::string layers;
  BuildAndRunWholeGraphCapture(graph, &mapped.path, {act, logits_vals}, &got,
                               &layers);
  const char* sw = std::getenv("LITERT_NVIDIA_TENSORRT_MOE_INPUT_ROTATION");
  const bool fused_expected = sw == nullptr || std::strcmp(sw, "0") != 0;
  if (fused_expected) {
    EXPECT_NE(layers.find("cuda_kronecker_rotation_"), std::string::npos)
        << layers;
    EXPECT_EQ(layers.find("Fc"), std::string::npos) << layers;
  } else {
    EXPECT_EQ(layers.find("cuda_kronecker_rotation_"), std::string::npos)
        << layers;
  }
  EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;

  std::vector<uint16_t> rot_bf16 = act_bf16;
  ref::RotateHiddenBf16AsLaunched(rot_bf16.data(), kRows, kModelDim, kInD,
                                  in_q_d.decoded.data(), in_q_m.decoded.data(),
                                  RotationFusedFromEnvironment());
  std::vector<float> rot_f32(kModelDim);
  for (int i = 0; i < kModelDim; ++i) {
    rot_f32[i] = ref::Bf16BitsToFloat(rot_bf16[i]);
  }
  std::vector<int32_t> top_idx;
  std::vector<float> top_w;
  ref::RouteFromLogits(logits_vals, kRows, d.experts, d.top_k,
                       /*renormalize=*/true, /*select_bf16_prob=*/false,
                       top_idx, top_w);
  ref::MoeRefParams rp;
  rp.rows = kRows;
  rp.top_k = d.top_k;
  rp.experts = d.experts;
  rp.model_dim = d.model_dim;
  rp.hidden_dim = d.hidden_dim;
  rp.gate_mode = 3;
  rp.weight_encoding = ref::WeightEncoding::kInt8;
  rp.hidden_rot_d = d.rot_d;
  rp.hidden_rot_q2 = d.q2.data();
  rp.hidden_rot_q1 = d.q1.data();
  const std::vector<float> expected = ref::EvalMoeOp(
      rp, rot_f32, top_idx, top_w, d.gate_w.data(), d.gate_s.data(),
      d.up_w.data(), d.up_s.data(), d.down_w.data(), d.down_s.data(),
      d.per_expert_scale.data());
  float max_abs = 0.0f;
  for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.02f, 0.02f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }

  // Transpose control on input rotation q2.
  const std::vector<float> in_q2_t = TransposeMatrix(in_q_d.decoded, kInD);
  std::vector<uint16_t> rot_t_bf16 = act_bf16;
  ref::RotateHiddenBf16AsLaunched(rot_t_bf16.data(), kRows, kModelDim, kInD,
                                  in_q2_t.data(), in_q_m.decoded.data(),
                                  RotationFusedFromEnvironment());
  std::vector<float> rot_t_f32(kModelDim);
  for (int i = 0; i < kModelDim; ++i) {
    rot_t_f32[i] = ref::Bf16BitsToFloat(rot_t_bf16[i]);
  }
  const std::vector<float> exp_in_t = ref::EvalMoeOp(
      rp, rot_t_f32, top_idx, top_w, d.gate_w.data(), d.gate_s.data(),
      d.up_w.data(), d.up_s.data(), d.down_w.data(), d.down_s.data(),
      d.per_expert_scale.data());
  float max_diff = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(got[i] - exp_in_t[i]));
  }
  EXPECT_GT(max_diff, tol);
}

TEST(MoeExtGraphCaptureTest, NonOrthogonalLargeSquareProjectionUsesSubbyteGemv) {
  constexpr int32_t kRows = 1;
  constexpr int32_t kD = kLiteRtNvidiaRotatedLinearPrologueMaxFactor + 128;
  static_assert(kD % 16 == 0, "cuda_subbyte_gemv requires K % 16 == 0");
  constexpr int32_t kM = 2;
  constexpr int32_t kDim = kM * kD;

  std::mt19937 rng(4101);
  std::uniform_real_distribution<float> w_dist(-0.25f, 0.25f);
  std::vector<float> w_raw(static_cast<size_t>(kD) * kD);
  for (float& v : w_raw) v = w_dist(rng);
  ExpectNonSymmetric(w_raw, kD);
  const QuantInt8Square q_w = QuantizeSquareInt8(w_raw, kD);

  std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
  std::vector<float> act(static_cast<size_t>(kRows) * kDim);
  for (float& v : act) v = ref::RoundToBf16(x_dist(rng));

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& x = graph.EmplaceTensor();
  x.SetName("x");
  x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kRows, kDim}));
  graph.Inputs() = {&x};
  std::vector<std::vector<uint8_t>> owned;
  auto& out = AddKroneckerInputRotationChain(
      graph, x, kRows, kD, kM, /*two_stage=*/false, q_w, nullptr, &owned);
  graph.Outputs() = {&out};

  std::vector<float> got;
  std::string layers;
  BuildAndRunWholeGraphCapture(graph, /*model_path=*/nullptr, {act}, &got,
                               &layers);
  EXPECT_NE(layers.find("cuda_subbyte_gemv"), std::string::npos) << layers;
  EXPECT_EQ(layers.find("cuda_kronecker_rotation_"), std::string::npos)
      << layers;

  ASSERT_EQ(got.size(), act.size());
  std::vector<float> expected(act.size(), 0.0f);
  float max_abs = 0.0f;
  for (int32_t b = 0; b < kRows * kM; ++b) {
    for (int32_t o = 0; o < kD; ++o) {
      double acc = 0.0;
      for (int32_t i = 0; i < kD; ++i) {
        acc += static_cast<double>(act[static_cast<size_t>(b) * kD + i]) *
               static_cast<double>(q_w.decoded[static_cast<size_t>(o) * kD + i]);
      }
      const float val = static_cast<float>(acc);
      expected[static_cast<size_t>(b) * kD + o] = val;
      max_abs = std::max(max_abs, std::fabs(val));
    }
  }
  const float tol = std::max(0.02f, 0.02f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }

  // Transpose control on the non-symmetric weight matrix.
  const std::vector<float> w_t = TransposeMatrix(q_w.decoded, kD);
  float max_diff_t = 0.0f;
  for (int32_t b = 0; b < kRows * kM; ++b) {
    for (int32_t o = 0; o < kD; ++o) {
      double acc = 0.0;
      for (int32_t i = 0; i < kD; ++i) {
        acc += static_cast<double>(act[static_cast<size_t>(b) * kD + i]) *
               static_cast<double>(w_t[static_cast<size_t>(o) * kD + i]);
      }
      max_diff_t =
          std::max(max_diff_t,
                   std::fabs(got[static_cast<size_t>(b) * kD + o] -
                             static_cast<float>(acc)));
    }
  }
  EXPECT_GT(max_diff_t, tol);
}

}  // namespace
}  // namespace litert::nvidia
