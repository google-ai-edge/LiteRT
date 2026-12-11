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

// Graph-level lowering tests for LiteRtNvidiaRotatedLinearGemmGroup:
//   - Prefill (rows=128) GEMM group vs rotated_linear_reference (with rotation
//     transpose controls) and vs the decode (rows=8) group engine on the exact
//     same rows and weights (plain members bit-identical; centered INT2 within
//     1 BF16 ulp from row_sum order).
//   - Per-x key merging across rotated and unrotated keys, elided last-axis
//     concat, and whole-graph CUDA capture replay byte equality.
//   - Default OFF and LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS=0 keep
//     the R1 prefill graph layer-for-layer identical.
//   - Native INT2 weight-store sharing between decode and prefill engines (no
//     private widened-INT4 copies).
//   - Coexistence with fused gated-delta block lowering.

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
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_gemm_group_plugin.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_graph_cases.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_prologue_plugin.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_reference.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_test_model.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace reference = rotated_linear_reference;

using rotated_linear_cases::LargestDifference;
using rotated_linear_cases::LargestMagnitude;
using rotated_linear_cases::RoundToBf16;
using rotated_linear_cases::Transposed;
using rotated_linear_test::Factor;
using rotated_linear_test::Int2PerRow;
using rotated_linear_test::Int4PerRow;
using rotated_linear_test::Int8PerRow;
using rotated_linear_test::Model;

struct ScopedEnvVar {
  std::string name;
  bool had_value = false;
  std::string old_value;

  ScopedEnvVar(const char* var_name, const char* new_value) : name(var_name) {
    if (const char* existing = std::getenv(var_name); existing != nullptr) {
      had_value = true;
      old_value = existing;
    }
    Set(new_value);
  }
  ~ScopedEnvVar() { Set(had_value ? old_value.c_str() : nullptr); }

 private:
  void Set(const char* value) {
    if (value != nullptr) {
#ifdef _WIN32
      _putenv_s(name.c_str(), value);
#else
      setenv(name.c_str(), value, /*overwrite=*/1);
#endif
    } else {
#ifdef _WIN32
      _putenv_s(name.c_str(), "");
#else
      unsetenv(name.c_str());
#endif
    }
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

struct ScopedDeviceBuffer {
  void* ptr = nullptr;
  ~ScopedDeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  bool Allocate(size_t bytes) {
    return cudaMalloc(&ptr, std::max<size_t>(bytes, 1)) == cudaSuccess;
  }
};

struct ScopedStream {
  cudaStream_t stream = nullptr;
  ~ScopedStream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    static_cast<void>(cudaGetLastError());
  }
  bool Create() {
    return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
           cudaSuccess;
  }
};

size_t CountSubstring(const std::string& haystack, const std::string& needle) {
  if (needle.empty()) return 0;
  size_t count = 0;
  size_t pos = 0;
  while ((pos = haystack.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

uint16_t FloatToBf16Bits(float value) {
  const float rounded = RoundToBf16(value);
  uint32_t bits = 0;
  std::memcpy(&bits, &rounded, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

int32_t Bf16Ordinal(uint16_t bits) {
  const int32_t mag = bits & 0x7fff;
  return (bits & 0x8000) != 0 ? -mag : mag;
}

std::vector<uint8_t> ToEngineBytes(const std::vector<float>& values,
                                   nvinfer1::DataType type) {
  std::vector<uint8_t> bytes;
  if (type == nvinfer1::DataType::kFLOAT) {
    bytes.resize(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
  } else if (type == nvinfer1::DataType::kBF16) {
    bytes.resize(values.size() * 2);
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t high = FloatToBf16Bits(values[i]);
      std::memcpy(bytes.data() + 2 * i, &high, sizeof(high));
    }
  }
  return bytes;
}

std::vector<float> FromEngineBytes(const std::vector<uint8_t>& bytes,
                                   nvinfer1::DataType type) {
  std::vector<float> values;
  if (type == nvinfer1::DataType::kFLOAT) {
    values.resize(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  } else if (type == nvinfer1::DataType::kBF16) {
    values.resize(bytes.size() / 2);
    for (size_t i = 0; i < values.size(); ++i) {
      uint16_t high = 0;
      std::memcpy(&high, bytes.data() + 2 * i, sizeof(high));
      const uint32_t bits = static_cast<uint32_t>(high) << 16;
      std::memcpy(&values[i], &bits, sizeof(float));
    }
  }
  return values;
}

// Explicitly non-symmetric dense orthogonal matrix [n, n] (even n >= 4).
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
  uint32_t state = seed;
  auto next_unit = [&]() -> double {
    state = state * 1664525u + 1013904223u;
    return (static_cast<double>(state >> 8) / static_cast<double>(1u << 24)) *
               2.0 -
           1.0;
  };
  for (int step = 0; step < 4; ++step) {
    std::vector<double> v(n - 2);
    double norm2 = 0.0;
    for (int i = 0; i < n - 2; ++i) {
      v[i] = next_unit();
      norm2 += v[i] * v[i];
    }
    if (norm2 < 1e-12) continue;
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
  const double c = std::cos(0.35);
  const double s = std::sin(0.35);
  const int pairs[2][2] = {{0, 2}, {1, 3}};
  for (const auto& pair : pairs) {
    const int a = pair[0];
    const int b = pair[1];
    if (b >= n) continue;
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
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

Factor QuantizePerRowInt8Factor(const std::vector<float>& values, int rows,
                                int cols, std::vector<float>* dequantized) {
  Factor f = Int8PerRow();
  f.bytes.resize(static_cast<size_t>(rows) * cols);
  f.scales.resize(rows);
  dequantized->resize(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int c = 0; c < cols; ++c) {
      max_abs = std::max(max_abs,
                         std::abs(values[static_cast<size_t>(r) * cols + c]));
    }
    const float scale = std::max(max_abs, 1e-6f) / 127.0f;
    f.scales[r] = scale;
    for (int c = 0; c < cols; ++c) {
      const float v = values[static_cast<size_t>(r) * cols + c];
      const int q = std::max(
          -127, std::min(127, static_cast<int>(std::round(v / scale))));
      f.bytes[static_cast<size_t>(r) * cols + c] =
          static_cast<uint8_t>(static_cast<int8_t>(q));
      (*dequantized)[static_cast<size_t>(r) * cols + c] =
          static_cast<float>(q) * scale;
    }
  }
  return f;
}

// Compiles subgraph 0 of `model` with a mapped weight-store builder and runs
// all inputs/outputs; when `verify_capture` is true also verifies 3x
// whole-graph CUDA capture replay byte equality.
void RunMultiOutputEngine(const Model& model,
                          const std::vector<std::vector<float>>& inputs,
                          bool verify_capture,
                          std::vector<std::vector<float>>* outputs_out,
                          std::string* layers_out) {
  EnsureRotatedLinearGemmGroupPluginRegistered();
  const auto* context = LrtGetCompilerContext();
  const litert::compiler::Subgraph subgraph(context, &model.model->Subgraph(0));

  MappedDummyFile dummy_store_file;
  ASSERT_TRUE(dummy_store_file.Create("rotated_linear_gemm_group_store"));
  auto weight_store = TensorRtWeightStoreBuilder::Create(
      dummy_store_file.path, /*granule=*/4096, /*segment_bytes=*/1u << 20);
  ASSERT_TRUE(weight_store.HasValue()) << weight_store.Error().Message();

  auto built = BuildTensorRtEngine(
      subgraph, /*read_only_value_cache_inputs=*/{}, weight_store->get());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), inputs.size());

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

  const auto count_of = [&](const std::string& name) {
    const auto dims = engine->getTensorShape(name.c_str());
    size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) count *= dims.d[i];
    return count;
  };

  std::vector<ScopedDeviceBuffer> d_in(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string& name = built->input_names[i];
    const nvinfer1::DataType dtype = engine->getTensorDataType(name.c_str());
    const std::vector<uint8_t> bytes = ToEngineBytes(inputs[i], dtype);
    ASSERT_FALSE(bytes.empty());
    ASSERT_EQ(count_of(name), inputs[i].size());
    ASSERT_TRUE(d_in[i].Allocate(bytes.size()));
    ASSERT_EQ(cudaMemcpy(d_in[i].ptr, bytes.data(), bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  const size_t num_out = built->output_names.size();
  std::vector<ScopedDeviceBuffer> d_out(num_out);
  std::vector<size_t> out_bytes(num_out);
  std::vector<nvinfer1::DataType> out_types(num_out);
  for (size_t o = 0; o < num_out; ++o) {
    const std::string& name = built->output_names[o];
    out_types[o] = engine->getTensorDataType(name.c_str());
    ASSERT_TRUE(out_types[o] == nvinfer1::DataType::kFLOAT ||
                out_types[o] == nvinfer1::DataType::kBF16);
    out_bytes[o] =
        count_of(name) * (out_types[o] == nvinfer1::DataType::kFLOAT ? 4u : 2u);
    ASSERT_TRUE(d_out[o].Allocate(out_bytes[o]));
  }

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  std::vector<std::vector<uint8_t>> plain_bytes(num_out);
  {
    std::unique_ptr<nvinfer1::IExecutionContext> plain(
        engine->createExecutionContext());
    ASSERT_NE(plain, nullptr);
    for (size_t i = 0; i < inputs.size(); ++i) {
      ASSERT_TRUE(
          plain->setTensorAddress(built->input_names[i].c_str(), d_in[i].ptr));
    }
    for (size_t o = 0; o < num_out; ++o) {
      ASSERT_TRUE(plain->setTensorAddress(built->output_names[o].c_str(),
                                          d_out[o].ptr));
      ASSERT_EQ(cudaMemsetAsync(d_out[o].ptr, 0, out_bytes[o], stream.stream),
                cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    ASSERT_TRUE(plain->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    outputs_out->resize(num_out);
    for (size_t o = 0; o < num_out; ++o) {
      plain_bytes[o].resize(out_bytes[o]);
      ASSERT_EQ(cudaMemcpy(plain_bytes[o].data(), d_out[o].ptr, out_bytes[o],
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      (*outputs_out)[o] = FromEngineBytes(plain_bytes[o], out_types[o]);
    }
  }

  if (!verify_capture) return;

  absl::LeakCheckDisabler leak_disabler;
  std::unique_ptr<nvinfer1::IRuntimeConfig> runtime_config(
      engine->createRuntimeConfig());
  ASSERT_NE(runtime_config, nullptr);
  ASSERT_TRUE(runtime_config->setCudaGraphStrategy(
      nvinfer1::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE));
  std::unique_ptr<nvinfer1::IExecutionContext> captured(
      engine->createExecutionContext(runtime_config.get()));
  ASSERT_NE(captured, nullptr);
  for (size_t i = 0; i < inputs.size(); ++i) {
    ASSERT_TRUE(
        captured->setTensorAddress(built->input_names[i].c_str(), d_in[i].ptr));
  }
  for (size_t o = 0; o < num_out; ++o) {
    ASSERT_TRUE(captured->setTensorAddress(built->output_names[o].c_str(),
                                           d_out[o].ptr));
  }
  for (int call = 0; call < 3; ++call) {
    for (size_t o = 0; o < num_out; ++o) {
      ASSERT_EQ(
          cudaMemsetAsync(d_out[o].ptr, 0xa5, out_bytes[o], stream.stream),
          cudaSuccess);
    }
    ASSERT_TRUE(captured->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    for (size_t o = 0; o < num_out; ++o) {
      std::vector<uint8_t> replay(out_bytes[o]);
      ASSERT_EQ(cudaMemcpy(replay.data(), d_out[o].ptr, out_bytes[o],
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(replay, plain_bytes[o]) << "call=" << call << " out=" << o;
    }
  }
}

struct SharedLinearModelData {
  static constexpr int kInDim = 256;
  static constexpr int kD = 16;
  static constexpr int kM = kInDim / kD;
  static constexpr int kOut0 = 96;   // INT2 centered, rotated
  static constexpr int kOut1 = 130;  // INT4, rotated (non-%128 tail)
  static constexpr int kOut2 = 7;    // INT8, unrotated (tiny tail)
  static constexpr int kCatOut = kOut0 + kOut1 + kOut2;
  static constexpr int kOut3 = 64;  // INT4, unrotated, standalone output

  Factor rd;
  Factor rm;
  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  Factor w0;
  Factor w1;
  Factor w2;
  Factor w3;
};

SharedLinearModelData MakeSharedLinearData() {
  SharedLinearModelData d;
  uint32_t rng = 20261210u;
  auto next_int = [&](int lo, int hi) {
    rng = rng * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng >> 16) % span);
  };
  d.rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(SharedLinearModelData::kD, 9101u),
      SharedLinearModelData::kD, SharedLinearModelData::kD, &d.rd_deq);
  d.rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(SharedLinearModelData::kM, 9102u),
      SharedLinearModelData::kM, SharedLinearModelData::kM, &d.rm_deq);

  auto fill_scales = [&](Factor* f, int out_ch, float base) {
    f->scales.resize(out_ch);
    for (int r = 0; r < out_ch; ++r) {
      // Deliberately non-BF16-exact per-row scales to verify prefill matches
      // decode's exact FP32 per-channel scales.
      f->scales[r] = base * (1.0f + 0.0137f * static_cast<float>(r % 19));
    }
  };

  d.w0 = Int2PerRow();
  fill_scales(&d.w0, SharedLinearModelData::kOut0, 0.0123f);
  d.w0.bytes.assign(static_cast<size_t>(SharedLinearModelData::kOut0) *
                        SharedLinearModelData::kInDim / 4,
                    0);
  for (size_t i = 0; i < static_cast<size_t>(SharedLinearModelData::kOut0) *
                             SharedLinearModelData::kInDim;
       ++i) {
    const int code = next_int(-2, 1);
    d.w0.bytes[i / 4] |= static_cast<uint8_t>((code & 0x3) << ((i & 3) * 2));
  }

  d.w1 = Int4PerRow();
  fill_scales(&d.w1, SharedLinearModelData::kOut1, 0.0073f);
  d.w1.bytes.assign(static_cast<size_t>(SharedLinearModelData::kOut1) *
                        SharedLinearModelData::kInDim / 2,
                    0);
  for (size_t i = 0; i < static_cast<size_t>(SharedLinearModelData::kOut1) *
                             SharedLinearModelData::kInDim;
       ++i) {
    const int code = next_int(-7, 7);
    d.w1.bytes[i / 2] |= static_cast<uint8_t>((code & 0xf) << ((i & 1) * 4));
  }

  d.w2 = Int8PerRow();
  fill_scales(&d.w2, SharedLinearModelData::kOut2, 0.00091f);
  d.w2.bytes.resize(static_cast<size_t>(SharedLinearModelData::kOut2) *
                    SharedLinearModelData::kInDim);
  for (uint8_t& byte : d.w2.bytes) {
    byte = static_cast<uint8_t>(static_cast<int8_t>(next_int(-127, 127)));
  }

  d.w3 = Int4PerRow();
  fill_scales(&d.w3, SharedLinearModelData::kOut3, 0.0089f);
  d.w3.bytes.assign(static_cast<size_t>(SharedLinearModelData::kOut3) *
                        SharedLinearModelData::kInDim / 2,
                    0);
  for (size_t i = 0; i < static_cast<size_t>(SharedLinearModelData::kOut3) *
                             SharedLinearModelData::kInDim;
       ++i) {
    const int code = next_int(-7, 7);
    d.w3.bytes[i / 2] |= static_cast<uint8_t>((code & 0xf) << ((i & 1) * 4));
  }
  return d;
}

Model BuildSharedLinearModel(const SharedLinearModelData& d, int rows) {
  artifact::Builder b;
  const int32_t main_graph = b.NewSubgraph("main");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  b.Output(b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32,
                            {1, rows, SharedLinearModelData::kInDim})));

  b.Select(main_graph);
  const int32_t x_t =
      b.Input(b.Tensor("x", tflite::TensorType_FLOAT32,
                       {1, rows, SharedLinearModelData::kInDim}));
  const int32_t rd_t = rotated_linear_test::internal::AddFactor(
      b, "rd", d.rd, SharedLinearModelData::kD, SharedLinearModelData::kD);
  const int32_t rm_t = rotated_linear_test::internal::AddFactor(
      b, "rm", d.rm, SharedLinearModelData::kM, SharedLinearModelData::kM);
  const int32_t w0_t = rotated_linear_test::internal::AddFactor(
      b, "w0", d.w0, SharedLinearModelData::kOut0,
      SharedLinearModelData::kInDim);
  const int32_t w1_t = rotated_linear_test::internal::AddFactor(
      b, "w1", d.w1, SharedLinearModelData::kOut1,
      SharedLinearModelData::kInDim);
  const int32_t w2_t = rotated_linear_test::internal::AddFactor(
      b, "w2", d.w2, SharedLinearModelData::kOut2,
      SharedLinearModelData::kInDim);
  const int32_t w3_t = rotated_linear_test::internal::AddFactor(
      b, "w3", d.w3, SharedLinearModelData::kOut3,
      SharedLinearModelData::kInDim);

  const int32_t y0_t = b.Tensor("y0", tflite::TensorType_FLOAT32,
                                {1, rows, SharedLinearModelData::kOut0});
  const int32_t y1_t = b.Tensor("y1", tflite::TensorType_FLOAT32,
                                {1, rows, SharedLinearModelData::kOut1});
  const int32_t y2_t = b.Tensor("y2", tflite::TensorType_FLOAT32,
                                {1, rows, SharedLinearModelData::kOut2});
  const int32_t y3_t = b.Tensor("y3", tflite::TensorType_FLOAT32,
                                {1, rows, SharedLinearModelData::kOut3});
  b.Composite("odml.rotated_linear", dummy_body,
              [](flexbuffers::Builder* f) {
                f->String("act_quant", "dynamic_int8");
                f->Int("rot_d_idx", 2);
                f->Int("rot_m_idx", 3);
              },
              {x_t, w0_t, rd_t, rm_t}, {y0_t});
  b.Composite("odml.rotated_linear", dummy_body,
              [](flexbuffers::Builder* f) {
                f->String("act_quant", "dynamic_int8");
                f->Int("rot_d_idx", 2);
                f->Int("rot_m_idx", 3);
              },
              {x_t, w1_t, rd_t, rm_t}, {y1_t});
  b.Composite(
      "odml.rotated_linear", dummy_body,
      [](flexbuffers::Builder* f) { f->String("act_quant", "dynamic_int8"); },
      {x_t, w2_t}, {y2_t});
  b.Composite(
      "odml.rotated_linear", dummy_body,
      [](flexbuffers::Builder* f) { f->String("act_quant", "dynamic_int8"); },
      {x_t, w3_t}, {y3_t});
  const int32_t cat_t = b.Concat({y0_t, y1_t, y2_t}, /*axis=*/2,
                                 {1, rows, SharedLinearModelData::kCatOut});
  b.Output(cat_t);
  b.Output(y3_t);

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  EXPECT_TRUE(loaded.HasValue());
  if (loaded.HasValue()) model.model = std::move(*loaded);
  return model;
}

TEST(RotatedLinearGemmGroupGraphTest,
     PrefillGemmGroupMatchesReferenceAndDecodeEngine) {
  if (!LiteRtNvidiaRotatedLinearGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 86 KB of "
                    "shared memory per block.";
  }
  const SharedLinearModelData d = MakeSharedLinearData();
  constexpr int kPrefillRows = 128;
  constexpr int kDecodeRows = 8;

  std::vector<float> x(static_cast<size_t>(kPrefillRows) * d.kInDim);
  uint32_t rng = 424242u;
  for (int r = 0; r < kPrefillRows; ++r) {
    const float dc = (r % 16 == 5) ? 0.0f : 0.35f * static_cast<float>(r % 5);
    for (int c = 0; c < d.kInDim; ++c) {
      rng = rng * 1664525u + 1013904223u;
      const float v = (r % 16 == 5)
                          ? 0.0f
                          : dc + static_cast<float>(
                                     static_cast<int>((rng >> 16) % 129) - 64) /
                                     64.0f;
      x[static_cast<size_t>(r) * d.kInDim + c] = RoundToBf16(v);
    }
  }

  const Model prefill_model = BuildSharedLinearModel(d, kPrefillRows);
  ASSERT_NE(prefill_model.model, nullptr);

  std::vector<std::vector<float>> prefill_out;
  std::string prefill_layers;
  {
    ScopedEnvVar gemm_on("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS",
                         "1");
    RunMultiOutputEngine(prefill_model, {x}, /*verify_capture=*/true,
                         &prefill_out, &prefill_layers);
  }
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  ASSERT_EQ(prefill_out.size(), 2u);
  EXPECT_EQ(
      CountSubstring(prefill_layers, "LiteRtNvidiaRotatedLinearGemmGroup"), 1u)
      << prefill_layers;
  EXPECT_EQ(CountSubstring(prefill_layers, "LiteRtNvidiaRotatedLinearPrologue"),
            0u)
      << prefill_layers;
  EXPECT_EQ(CountSubstring(prefill_layers, "cuda_subbyte_gemv"), 0u)
      << prefill_layers;
  EXPECT_EQ(prefill_layers.find("LiteRtNvidiaConcatLastAxis"),
            std::string::npos)
      << prefill_layers;
  EXPECT_EQ(prefill_layers.find("Concatenation"), std::string::npos)
      << prefill_layers;
  EXPECT_EQ(prefill_layers.find("Conc"), std::string::npos) << prefill_layers;

  // Compare against rotated_linear_reference (and transpose controls).
  auto make_linear = [&](const Factor& w, int bits, bool centered, int out_ch,
                         bool rotated, const std::vector<float>& rd_vals,
                         const std::vector<float>& rm_vals) {
    reference::Linear lin;
    lin.in_features = d.kInDim;
    lin.out_features = out_ch;
    lin.d = rotated ? d.kD : 0;
    lin.act_quant = reference::ActQuant::kDynamicInt8;
    lin.centered = centered;
    lin.weight = reference::UnpackCodes(
        w.bytes.data(), static_cast<size_t>(out_ch) * d.kInDim, bits);
    lin.scales = w.scales;
    if (rotated) {
      lin.rot_d = rd_vals;
      lin.rot_m = rm_vals;
    }
    return lin;
  };
  auto eval_cat = [&](const std::vector<float>& rd_vals,
                      const std::vector<float>& rm_vals) {
    const std::vector<float> r0 = reference::Evaluate(
        make_linear(d.w0, 2, true, d.kOut0, true, rd_vals, rm_vals), x,
        kPrefillRows, reference::Form::kSpec);
    const std::vector<float> r1 = reference::Evaluate(
        make_linear(d.w1, 4, false, d.kOut1, true, rd_vals, rm_vals), x,
        kPrefillRows, reference::Form::kSpec);
    const std::vector<float> r2 =
        reference::Evaluate(make_linear(d.w2, 8, false, d.kOut2, false, {}, {}),
                            x, kPrefillRows, reference::Form::kSpec);
    std::vector<float> cat(static_cast<size_t>(kPrefillRows) * d.kCatOut);
    for (int r = 0; r < kPrefillRows; ++r) {
      float* dst = cat.data() + static_cast<size_t>(r) * d.kCatOut;
      std::copy_n(r0.data() + static_cast<size_t>(r) * d.kOut0, d.kOut0, dst);
      std::copy_n(r1.data() + static_cast<size_t>(r) * d.kOut1, d.kOut1,
                  dst + d.kOut0);
      std::copy_n(r2.data() + static_cast<size_t>(r) * d.kOut2, d.kOut2,
                  dst + d.kOut0 + d.kOut1);
    }
    return cat;
  };
  const std::vector<float> ref_cat = eval_cat(d.rd_deq, d.rm_deq);
  const float scale_mag = LargestMagnitude(ref_cat);
  ASSERT_GT(scale_mag, 0.25f);
  const float tol = 0.02f * scale_mag;
  ASSERT_EQ(prefill_out[0].size(), ref_cat.size());
  for (size_t i = 0; i < ref_cat.size(); ++i) {
    ASSERT_NEAR(prefill_out[0][i], ref_cat[i], tol) << "idx=" << i;
  }
  EXPECT_GT(LargestDifference(prefill_out[0],
                              eval_cat(Transposed(d.rd_deq, d.kD), d.rm_deq)),
            4.0f * tol);
  EXPECT_GT(LargestDifference(prefill_out[0],
                              eval_cat(d.rd_deq, Transposed(d.rm_deq, d.kM))),
            4.0f * tol);

  // Build and run the decode group engine (rows=8) on the exact same rows
  // (16 batches of 8) and verify prefill == decode parity.
  const Model decode_model = BuildSharedLinearModel(d, kDecodeRows);
  ASSERT_NE(decode_model.model, nullptr);
  const auto* context = LrtGetCompilerContext();
  const litert::compiler::Subgraph dec_sub(context,
                                           &decode_model.model->Subgraph(0));
  MappedDummyFile dec_store_file;
  ASSERT_TRUE(dec_store_file.Create("rotated_linear_dec_parity_store"));
  auto dec_store = TensorRtWeightStoreBuilder::Create(
      dec_store_file.path, /*granule=*/4096, /*segment_bytes=*/1u << 20);
  ASSERT_TRUE(dec_store.HasValue());
  std::unique_ptr<nvinfer1::ICudaEngine> dec_engine;
  std::vector<std::string> dec_in_names;
  std::vector<std::string> dec_out_names;
  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> dec_runtime(
      nvinfer1::createInferRuntime(logger));
  {
    ScopedEnvVar grp_on("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
    auto built = BuildTensorRtEngine(
        dec_sub, /*read_only_value_cache_inputs=*/{}, dec_store->get());
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    dec_in_names = built->input_names;
    dec_out_names = built->output_names;
    dec_engine.reset(dec_runtime->deserializeCudaEngine(built->engine.data(),
                                                        built->engine.size()));
  }
  ASSERT_NE(dec_engine, nullptr);
  std::unique_ptr<nvinfer1::IExecutionContext> dec_ctx(
      dec_engine->createExecutionContext());
  ASSERT_NE(dec_ctx, nullptr);

  const nvinfer1::DataType in_type =
      dec_engine->getTensorDataType(dec_in_names[0].c_str());
  const nvinfer1::DataType out0_type =
      dec_engine->getTensorDataType(dec_out_names[0].c_str());
  const nvinfer1::DataType out1_type =
      dec_engine->getTensorDataType(dec_out_names[1].c_str());
  const size_t batch_in_bytes =
      static_cast<size_t>(kDecodeRows) * d.kInDim *
      (in_type == nvinfer1::DataType::kFLOAT ? 4u : 2u);
  const size_t batch_out0_bytes =
      static_cast<size_t>(kDecodeRows) * d.kCatOut *
      (out0_type == nvinfer1::DataType::kFLOAT ? 4u : 2u);
  const size_t batch_out1_bytes =
      static_cast<size_t>(kDecodeRows) * d.kOut3 *
      (out1_type == nvinfer1::DataType::kFLOAT ? 4u : 2u);
  ScopedDeviceBuffer d_dec_in;
  ScopedDeviceBuffer d_dec_out0;
  ScopedDeviceBuffer d_dec_out1;
  ASSERT_TRUE(d_dec_in.Allocate(batch_in_bytes));
  ASSERT_TRUE(d_dec_out0.Allocate(batch_out0_bytes));
  ASSERT_TRUE(d_dec_out1.Allocate(batch_out1_bytes));
  ASSERT_TRUE(dec_ctx->setTensorAddress(dec_in_names[0].c_str(), d_dec_in.ptr));
  ASSERT_TRUE(
      dec_ctx->setTensorAddress(dec_out_names[0].c_str(), d_dec_out0.ptr));
  ASSERT_TRUE(
      dec_ctx->setTensorAddress(dec_out_names[1].c_str(), d_dec_out1.ptr));

  ScopedStream stream;
  ASSERT_TRUE(stream.Create());

  for (int first = 0; first < kPrefillRows; first += kDecodeRows) {
    std::vector<float> slice(
        x.begin() + static_cast<size_t>(first) * d.kInDim,
        x.begin() + static_cast<size_t>(first + kDecodeRows) * d.kInDim);
    const std::vector<uint8_t> in_bytes = ToEngineBytes(slice, in_type);
    ASSERT_EQ(cudaMemcpy(d_dec_in.ptr, in_bytes.data(), in_bytes.size(),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(dec_ctx->enqueueV3(stream.stream));
    ASSERT_EQ(cudaStreamSynchronize(stream.stream), cudaSuccess);
    std::vector<uint8_t> b0(batch_out0_bytes);
    std::vector<uint8_t> b1(batch_out1_bytes);
    ASSERT_EQ(cudaMemcpy(b0.data(), d_dec_out0.ptr, batch_out0_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(b1.data(), d_dec_out1.ptr, batch_out1_bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    const std::vector<float> dec_out0 = FromEngineBytes(b0, out0_type);
    const std::vector<float> dec_out1 = FromEngineBytes(b1, out1_type);

    for (int r = 0; r < kDecodeRows; ++r) {
      const int row = first + r;
      for (int c = 0; c < d.kCatOut; ++c) {
        const uint16_t p_bits = FloatToBf16Bits(
            prefill_out[0][static_cast<size_t>(row) * d.kCatOut + c]);
        const uint16_t d_bits =
            FloatToBf16Bits(dec_out0[static_cast<size_t>(r) * d.kCatOut + c]);
        if (c < d.kOut0) {
          // Centered INT2: row_sum reduction order can shift by at most 1 ulp.
          EXPECT_LE(std::abs(Bf16Ordinal(p_bits) - Bf16Ordinal(d_bits)), 1)
              << "centered row=" << row << " col=" << c;
        } else {
          // Plain INT4 & INT8: bit-identical between prefill and decode!
          EXPECT_EQ(p_bits, d_bits) << "plain row=" << row << " col=" << c;
        }
      }
      for (int c = 0; c < d.kOut3; ++c) {
        const uint16_t p_bits = FloatToBf16Bits(
            prefill_out[1][static_cast<size_t>(row) * d.kOut3 + c]);
        const uint16_t d_bits =
            FloatToBf16Bits(dec_out1[static_cast<size_t>(r) * d.kOut3 + c]);
        EXPECT_EQ(p_bits, d_bits)
            << "standalone unrotated row=" << row << " col=" << c;
      }
    }
  }
}

TEST(RotatedLinearGemmGroupGraphTest,
     SwitchOffMatchesDefaultEngineLayerForLayer) {
  if (!LiteRtNvidiaRotatedLinearGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 86 KB of "
                    "shared memory per block.";
  }
  const SharedLinearModelData d = MakeSharedLinearData();
  const Model model = BuildSharedLinearModel(d, /*rows=*/128);
  ASSERT_NE(model.model, nullptr);

  auto build_layers = [&](const char* flag_value) -> std::string {
    ScopedEnvVar env("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS",
                     flag_value);
    const auto* context = LrtGetCompilerContext();
    const litert::compiler::Subgraph subgraph(context,
                                              &model.model->Subgraph(0));
    MappedDummyFile store_file;
    EXPECT_TRUE(store_file.Create("rotated_linear_gemm_switch_store"));
    auto store = TensorRtWeightStoreBuilder::Create(
        store_file.path, /*granule=*/4096, /*segment_bytes=*/1u << 20);
    EXPECT_TRUE(store.HasValue());
    auto built = BuildTensorRtEngine(
        subgraph, /*read_only_value_cache_inputs=*/{}, store->get());
    EXPECT_TRUE(built.HasValue());
    if (!built.HasValue()) return "";
    TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    return inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
  };

  const std::string unset_layers = build_layers(nullptr);
  const std::string off_layers = build_layers("0");
  const std::string on_layers = build_layers("1");
  ASSERT_FALSE(unset_layers.empty());
  EXPECT_EQ(unset_layers, off_layers);
  EXPECT_EQ(CountSubstring(off_layers, "LiteRtNvidiaRotatedLinearGemmGroup"),
            0u)
      << off_layers;
  EXPECT_EQ(CountSubstring(off_layers, "LiteRtNvidiaRotatedLinearPrologue"), 2u)
      << off_layers;
  EXPECT_EQ(CountSubstring(on_layers, "LiteRtNvidiaRotatedLinearGemmGroup"), 1u)
      << on_layers;
  EXPECT_EQ(CountSubstring(on_layers, "LiteRtNvidiaRotatedLinearPrologue"), 0u)
      << on_layers;
}

TEST(RotatedLinearGemmGroupGraphTest,
     PrefillAndDecodeShareNativeInt2WeightStore) {
  if (!LiteRtNvidiaRotatedLinearGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 86 KB of "
                    "shared memory per block.";
  }
  const SharedLinearModelData d = MakeSharedLinearData();
  artifact::Builder b;
  const int32_t decode_sg = b.NewSubgraph("decode");
  const int32_t prefill_sg = b.NewSubgraph("prefill");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  b.Output(
      b.Input(b.Tensor("bx", tflite::TensorType_FLOAT32, {1, 1, d.kInDim})));

  uint32_t w0_buf = 0;
  uint32_t w1_buf = 0;
  uint32_t w2_buf = 0;
  auto populate = [&](int32_t sg, int rows, bool reuse) {
    b.Select(sg);
    const int32_t x_t =
        b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, rows, d.kInDim}));
    const int32_t rd_t =
        rotated_linear_test::internal::AddFactor(b, "rd", d.rd, d.kD, d.kD);
    const int32_t rm_t =
        rotated_linear_test::internal::AddFactor(b, "rm", d.rm, d.kM, d.kM);
    const int32_t w0_t = rotated_linear_test::internal::AddFactor(
        b, "w0", d.w0, d.kOut0, d.kInDim);
    const int32_t w1_t = rotated_linear_test::internal::AddFactor(
        b, "w1", d.w1, d.kOut1, d.kInDim);
    const int32_t w2_t = rotated_linear_test::internal::AddFactor(
        b, "w2", d.w2, d.kOut2, d.kInDim);
    if (!reuse) {
      w0_buf = b.graph().tensors[w0_t]->buffer;
      w1_buf = b.graph().tensors[w1_t]->buffer;
      w2_buf = b.graph().tensors[w2_t]->buffer;
    } else {
      b.graph().tensors[w0_t]->buffer = w0_buf;
      b.graph().tensors[w1_t]->buffer = w1_buf;
      b.graph().tensors[w2_t]->buffer = w2_buf;
    }
    const int32_t y0_t =
        b.Tensor("y0", tflite::TensorType_FLOAT32, {1, rows, d.kOut0});
    const int32_t y1_t =
        b.Tensor("y1", tflite::TensorType_FLOAT32, {1, rows, d.kOut1});
    const int32_t y2_t =
        b.Tensor("y2", tflite::TensorType_FLOAT32, {1, rows, d.kOut2});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w0_t, rd_t, rm_t}, {y0_t});
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w1_t, rd_t, rm_t}, {y1_t});
    b.Composite(
        "odml.rotated_linear", dummy_body,
        [](flexbuffers::Builder* f) { f->String("act_quant", "dynamic_int8"); },
        {x_t, w2_t}, {y2_t});
    b.Output(b.Concat({y0_t, y1_t, y2_t}, /*axis=*/2, {1, rows, d.kCatOut}));
  };
  populate(decode_sg, /*rows=*/1, /*reuse=*/false);
  populate(prefill_sg, /*rows=*/128, /*reuse=*/true);

  const std::string flatbuffer = b.Pack();
  std::string model_path =
      ::testing::TempDir() + "/rotated_linear_gemm_store.XXXXXX";
  const int fd = mkstemp(model_path.data());
  ASSERT_GE(fd, 0);
#ifdef _WIN32
  const ssize_t wrote =
      _write(fd, flatbuffer.data(), static_cast<unsigned>(flatbuffer.size()));
#else
  const ssize_t wrote = write(fd, flatbuffer.data(), flatbuffer.size());
#endif
  ASSERT_EQ(wrote, static_cast<ssize_t>(flatbuffer.size()));
  void* mapped = mmap(nullptr, flatbuffer.size(), PROT_READ | PROT_WRITE,
                      MAP_PRIVATE, fd, 0);
#ifdef _WIN32
  _close(fd);
#else
  close(fd);
#endif
  ASSERT_NE(mapped, MAP_FAILED);
  struct UnmapGuard {
    void* ptr;
    size_t sz;
    std::string path;
    ~UnmapGuard() {
      if (ptr != nullptr) munmap(ptr, sz);
      if (!path.empty()) {
#ifdef _WIN32
        NvidiaUnlink(path.c_str());
#else
        unlink(path.c_str());
#endif
      }
    }
  } guard{mapped, flatbuffer.size(), model_path};

  auto loaded =
      litert::internal::LoadModelFromBuffer(litert::BufferRef<uint8_t>(
          static_cast<const uint8_t*>(mapped), flatbuffer.size()));
  ASSERT_TRUE(loaded.HasValue());
  const auto* ctx = LrtGetCompilerContext();
  const litert::compiler::Subgraph dec_sub(ctx, &(*loaded)->Subgraph(0));
  const litert::compiler::Subgraph pre_sub(ctx, &(*loaded)->Subgraph(1));

  ScopedEnvVar dec_grp("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
  ScopedEnvVar pre_grp("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS",
                       "1");
  auto store = TensorRtWeightStoreBuilder::Create(model_path, /*granule=*/4096,
                                                  /*segment_bytes=*/1u << 20);
  ASSERT_TRUE(store.HasValue());

  auto dec_built = BuildTensorRtEngine(
      dec_sub, /*read_only_value_cache_inputs=*/{}, store->get());
  ASSERT_TRUE(dec_built.HasValue()) << dec_built.Error().Message();
  uint64_t dec_bytes = 0;
  for (const auto& seg : (*store)->segments()) dec_bytes += seg.size;

  auto pre_built = BuildTensorRtEngine(
      pre_sub, /*read_only_value_cache_inputs=*/{}, store->get());
  ASSERT_TRUE(pre_built.HasValue()) << pre_built.Error().Message();
  uint64_t total_bytes = 0;
  for (const auto& seg : (*store)->segments()) total_bytes += seg.size;

  EXPECT_GT(dec_built->weight_holders.size(), 0u);
  EXPECT_GT(pre_built->weight_holders.size(), 0u);
  EXPECT_EQ(total_bytes, dec_bytes);

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  std::unique_ptr<nvinfer1::ICudaEngine> pre_engine(
      runtime->deserializeCudaEngine(pre_built->engine.data(),
                                     pre_built->engine.size()));
  ASSERT_NE(pre_engine, nullptr);
  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      pre_engine->createEngineInspector());
  const std::string pre_layers = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  EXPECT_EQ(CountSubstring(pre_layers, "LiteRtNvidiaRotatedLinearGemmGroup"),
            1u)
      << pre_layers;
  EXPECT_EQ(pre_layers.find("cuda_subbyte_gemv_int2_as_int4_"),
            std::string::npos)
      << pre_layers;
}

TEST(RotatedLinearGemmGroupGraphTest, FusedGatedDeltaBlockLowersWithGemmGroup) {
  if (!LiteRtNvidiaRotatedLinearGemmAvailable()) {
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 86 KB of "
                    "shared memory per block.";
  }
  constexpr int kTokens = 128;
  constexpr int kInDim = 128;
  constexpr int kD = 16;
  constexpr int kM = kInDim / kD;
  constexpr int kKeyHeads = 2;
  constexpr int kValueHeads = 4;
  constexpr int kKeyDim = 64;
  constexpr int kValueDim = 32;
  constexpr int kTaps = 4;
  constexpr int kChannels = 2 * kKeyHeads * kKeyDim + kValueHeads * kValueDim;
  constexpr int kValues = kValueHeads * kValueDim;
  constexpr int kGates = kValueHeads * (kValueDim + 2);

  uint32_t rng = 998877u;
  auto next_int = [&](int lo, int hi) {
    rng = rng * 1664525u + 1013904223u;
    const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
    return lo + static_cast<int>((rng >> 16) % span);
  };
  auto next_f = [&](float scale) {
    return static_cast<float>(next_int(-64, 64)) / 64.0f * scale;
  };
  std::vector<float> rd_deq;
  std::vector<float> rm_deq;
  const Factor rd = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kD, 501u), kD, kD, &rd_deq);
  const Factor rm = QuantizePerRowInt8Factor(
      MakeNonSymmetricOrthogonal(kM, 502u), kM, kM, &rm_deq);

  auto make_w = [&](int bits, int out_ch, float s) {
    Factor f =
        bits == 2 ? Int2PerRow() : (bits == 4 ? Int4PerRow() : Int8PerRow());
    f.scale = s;
    const int per_byte = 8 / bits;
    f.bytes.assign(static_cast<size_t>(out_ch) * kInDim / per_byte, 0);
    const int lo = bits == 2 ? -2 : (bits == 4 ? -7 : -64);
    const int hi = bits == 2 ? 1 : (bits == 4 ? 7 : 64);
    const int mask = (1 << bits) - 1;
    for (size_t i = 0; i < static_cast<size_t>(out_ch) * kInDim; ++i) {
      f.bytes[i / per_byte] |= static_cast<uint8_t>((next_int(lo, hi) & mask)
                                                    << ((i % per_byte) * bits));
    }
    return f;
  };

  artifact::Builder b;
  const int32_t main_graph = b.NewSubgraph("main");
  const int32_t dummy_body = b.NewSubgraph("dummy_body");
  b.Select(dummy_body);
  b.Output(b.Input(
      b.Tensor("bx", tflite::TensorType_FLOAT32, {1, kTokens, kInDim})));

  b.Select(main_graph);
  const int32_t x_t =
      b.Input(b.Tensor("x", tflite::TensorType_FLOAT32, {1, kTokens, kInDim}));
  const int32_t conv_state_t = b.Input(b.Tensor(
      "kv_cache_c_0", tflite::TensorType_FLOAT32, {1, kTaps - 1, kChannels}));
  const int32_t state_t =
      b.Input(b.Tensor("kv_cache_r_0", tflite::TensorType_FLOAT32,
                       {1, kValueHeads, kKeyDim, kValueDim}));
  const int32_t mask_t =
      b.ConstF32("valid_mask", {1, kTokens}, std::vector<float>(kTokens, 1.0f));

  const int32_t rd_t =
      rotated_linear_test::internal::AddFactor(b, "rd", rd, kD, kD);
  const int32_t rm_t =
      rotated_linear_test::internal::AddFactor(b, "rm", rm, kM, kM);
  const int32_t w_conv_t = rotated_linear_test::internal::AddFactor(
      b, "w_conv", make_w(8, kChannels, 0.002f), kChannels, kInDim);
  const int32_t w_z_t = rotated_linear_test::internal::AddFactor(
      b, "w_z", make_w(2, kValues, 0.03f), kValues, kInDim);
  const int32_t w_b_t = rotated_linear_test::internal::AddFactor(
      b, "w_b", make_w(4, kValueHeads, 0.015f), kValueHeads, kInDim);
  const int32_t w_a_t = rotated_linear_test::internal::AddFactor(
      b, "w_a", make_w(8, kValueHeads, 0.002f), kValueHeads, kInDim);

  const int32_t conv_in_t =
      b.Tensor("conv_in", tflite::TensorType_FLOAT32, {1, kTokens, kChannels});
  const int32_t z_t =
      b.Tensor("z", tflite::TensorType_FLOAT32, {1, kTokens, kValues});
  const int32_t b_t =
      b.Tensor("b", tflite::TensorType_FLOAT32, {1, kTokens, kValueHeads});
  const int32_t a_t =
      b.Tensor("a", tflite::TensorType_FLOAT32, {1, kTokens, kValueHeads});
  auto add_rot_lin = [&](int32_t w_t, int32_t out_t) {
    b.Composite("odml.rotated_linear", dummy_body,
                [](flexbuffers::Builder* f) {
                  f->String("act_quant", "dynamic_int8");
                  f->Int("rot_d_idx", 2);
                  f->Int("rot_m_idx", 3);
                },
                {x_t, w_t, rd_t, rm_t}, {out_t});
  };
  add_rot_lin(w_conv_t, conv_in_t);
  add_rot_lin(w_z_t, z_t);
  add_rot_lin(w_b_t, b_t);
  add_rot_lin(w_a_t, a_t);
  const int32_t zba_t =
      b.Concat({z_t, b_t, a_t}, /*axis=*/2, {1, kTokens, kGates});

  std::vector<float> conv_w_vals(kTaps * kChannels);
  for (float& v : conv_w_vals) v = next_f(0.5f);
  const int32_t conv_w_t =
      b.ConstF32("conv_weight", {1, kTaps, kChannels}, conv_w_vals);
  const int32_t conv_out_t =
      b.Tensor("conv_out", tflite::TensorType_FLOAT32, {1, kTokens, kChannels});
  const int32_t conv_state_out_t =
      b.Tensor("kv_cache_c_0_out", tflite::TensorType_FLOAT32,
               {1, kTaps - 1, kChannels});
  b.Composite("odml.short_conv_step", /*decomposition=*/-1,
              [](flexbuffers::Builder* attrs) {
                attrs->Int("conv_L_cache", kTaps);
                attrs->Bool("is_gated", false);
                attrs->Bool("use_silu", true);
              },
              {conv_in_t, conv_state_t, conv_w_t},
              {conv_out_t, conv_state_out_t});

  std::vector<float> a_log_vals(kValueHeads, -0.5f);
  std::vector<float> dt_bias_vals(kValueHeads, 0.2f);
  std::vector<float> norm_vals(kValueDim, 1.0f);
  const int32_t a_log_t = b.ConstF32("a_log", {kValueHeads}, a_log_vals);
  const int32_t dt_bias_t = b.ConstF32("dt_bias", {kValueHeads}, dt_bias_vals);
  const int32_t norm_w_t = b.ConstF32("norm_weight", {kValueDim}, norm_vals);
  const int32_t out_t =
      b.Tensor("out", tflite::TensorType_FLOAT32, {1, kTokens, kValues});
  const int32_t state_out_t =
      b.Tensor("kv_cache_r_0_out", tflite::TensorType_FLOAT32,
               {1, kValueHeads, kKeyDim, kValueDim});
  b.Composite(
      "odml.gated_delta_block", /*decomposition=*/-1,
      [](flexbuffers::Builder* attrs) {
        attrs->Float("eps", 1e-6f);
        attrs->Int("mode", 0);
        attrs->Float("norm_eps", 1e-6f);
      },
      {conv_out_t, zba_t, a_log_t, dt_bias_t, norm_w_t, state_t, mask_t},
      {out_t, state_out_t});
  b.Output(out_t);
  b.Output(conv_state_out_t);
  b.Output(state_out_t);

  Model model;
  model.bytes = b.Pack();
  auto loaded = litert::internal::LoadModelFromBuffer(
      litert::BufferRef<uint8_t>(model.bytes.data(), model.bytes.size()));
  ASSERT_TRUE(loaded.HasValue());
  model.model = std::move(*loaded);

  std::vector<float> x(static_cast<size_t>(kTokens) * kInDim);
  for (float& v : x) v = RoundToBf16(next_f(1.5f));
  std::vector<float> conv_state((kTaps - 1) * kChannels, 0.1f);
  std::vector<float> state(kValueHeads * kKeyDim * kValueDim, 0.05f);

  std::vector<std::vector<float>> gemm_group_out;
  std::string gemm_group_layers;
  {
    ScopedEnvVar fuse_on("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK", "1");
    ScopedEnvVar gemm_on("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS",
                         "1");
    RunMultiOutputEngine(model, {x, conv_state, state}, /*verify_capture=*/true,
                         &gemm_group_out, &gemm_group_layers);
  }
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  EXPECT_EQ(
      CountSubstring(gemm_group_layers, "LiteRtNvidiaRotatedLinearGemmGroup"),
      1u)
      << gemm_group_layers;
  EXPECT_NE(gemm_group_layers.find("cuda_fused_gated_delta_block_"),
            std::string::npos)
      << gemm_group_layers;
  EXPECT_EQ(gemm_group_layers.find("cuda_short_conv_"), std::string::npos)
      << gemm_group_layers;
  EXPECT_EQ(gemm_group_layers.find("LiteRtNvidiaConcatLastAxis"),
            std::string::npos)
      << gemm_group_layers;
  EXPECT_EQ(gemm_group_layers.find("cuda_subbyte_gemv_int2_as_int4_"),
            std::string::npos)
      << gemm_group_layers;
  EXPECT_EQ(
      CountSubstring(gemm_group_layers, "LiteRtNvidiaRotatedLinearPrologue"),
      0u)
      << gemm_group_layers;

  std::vector<std::vector<float>> legacy_out;
  std::string legacy_layers;
  {
    ScopedEnvVar fuse_on("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK", "1");
    ScopedEnvVar gemm_off("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GEMM_GROUPS",
                          "0");
    RunMultiOutputEngine(model, {x, conv_state, state},
                         /*verify_capture=*/false, &legacy_out, &legacy_layers);
  }
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  ASSERT_EQ(gemm_group_out.size(), legacy_out.size());
  for (size_t o = 0; o < gemm_group_out.size(); ++o) {
    const float mag = std::max(LargestMagnitude(legacy_out[o]), 1.0f);
    const float diff = LargestDifference(gemm_group_out[o], legacy_out[o]);
    EXPECT_LT(diff, 0.05f * mag) << "output=" << o << " diff=" << diff;
  }
}

}  // namespace
}  // namespace litert::nvidia
