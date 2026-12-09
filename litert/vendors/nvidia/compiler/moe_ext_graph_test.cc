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
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/moe_ext_encoding.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/compiler/weight_store_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::moe_ext_reference;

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

// Temporary file mapped into memory so weight_store_->SourceOffset(bytes)
// resolves constant views back to file offsets just as LiteRT's loader does.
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

std::vector<float> MakeOrthogonal(int32_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> q(static_cast<size_t>(n) * n, 0.0);
  for (int32_t i = 0; i < n; ++i) q[static_cast<size_t>(i) * n + i] = 1.0;
  for (int step = 0; step < 3; ++step) {
    std::vector<double> v(n);
    double norm_sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      v[i] = dist(rng);
      norm_sq += v[i] * v[i];
    }
    if (norm_sq < 1e-12) continue;
    const double scale = 2.0 / norm_sq;
    std::vector<double> next(q.size(), 0.0);
    for (int32_t r = 0; r < n; ++r) {
      double dot = 0.0;
      for (int32_t k = 0; k < n; ++k) dot += q[r * n + k] * v[k];
      for (int32_t c = 0; c < n; ++c) {
        next[r * n + c] = q[r * n + c] - scale * dot * v[c];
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

struct LayerData {
  int32_t experts = 4;
  int32_t top_k = 2;
  int32_t model_dim = 64;
  int32_t hidden_dim = 128;
  int32_t weight_encoding = kMoeWeightsCenteredInt2;
  bool has_q2 = false;
  bool has_q1 = false;
  bool swap_q1_q2 = false;
  bool fp16_rot = false;
  int32_t rot_d = 32;
  std::vector<uint8_t> gate_w, up_w, down_w;
  std::vector<float> gate_s, up_s, down_s;
  std::vector<float> per_expert_scale;
  std::vector<float> q2, q1;
  size_t off[6] = {};
  size_t sz[6] = {};
};

LayerData MakeLayerWithEncoding(uint32_t seed, int32_t weight_encoding,
                                bool has_q2, bool has_q1,
                                bool swap_q1_q2 = false,
                                bool fp16_rot = false) {
  LayerData l;
  l.weight_encoding = weight_encoding;
  l.has_q2 = has_q2;
  l.has_q1 = has_q1;
  l.swap_q1_q2 = swap_q1_q2;
  l.fp16_rot = fp16_rot;

  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(
      weight_encoding == kMoeWeightsInt8 ? 0.005f : 0.05f,
      weight_encoding == kMoeWeightsInt8 ? 0.02f : 0.25f);

  const size_t gate_rows = static_cast<size_t>(l.hidden_dim) * l.experts;
  const size_t down_rows = static_cast<size_t>(l.model_dim) * l.experts;
  const size_t div = IsMoeInt2Encoding(weight_encoding)
                         ? 4
                         : (weight_encoding == kMoeWeightsInt8 ? 1 : 2);
  l.gate_w.resize(gate_rows * l.model_dim / div);
  l.up_w.resize(gate_rows * l.model_dim / div);
  l.down_w.resize(down_rows * l.hidden_dim / div);
  for (uint8_t& b : l.gate_w) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : l.up_w) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : l.down_w) b = static_cast<uint8_t>(byte_dist(rng));

  l.gate_s.resize(gate_rows);
  l.up_s.resize(gate_rows);
  l.down_s.resize(down_rows);
  for (float& s : l.gate_s) s = scale_dist(rng);
  for (float& s : l.up_s) s = scale_dist(rng);
  for (float& s : l.down_s) s = scale_dist(rng);
  l.per_expert_scale = {1.0f, 0.75f, 1.25f, 0.6f};

  if (has_q2) {
    l.q2 = MakeOrthogonal(l.rot_d, seed + 17);
    ExpectNonSymmetric(l.q2, l.rot_d);
    if (fp16_rot) {
      for (float& v : l.q2) v = ref::HalfBitsToFloat(ref::FloatToHalfBits(v));
    }
  }
  if (has_q1) {
    const int32_t m = l.hidden_dim / l.rot_d;
    l.q1 = MakeOrthogonal(m, seed + 29);
    ExpectNonSymmetric(l.q1, m);
    if (fp16_rot) {
      for (float& v : l.q1) v = ref::HalfBitsToFloat(ref::FloatToHalfBits(v));
    }
  }
  return l;
}

LayerData MakeLayer(uint32_t seed, bool is_int2, bool has_q2, bool has_q1,
                    bool swap_q1_q2 = false, bool fp16_rot = false) {
  return MakeLayerWithEncoding(
      seed, is_int2 ? kMoeWeightsCenteredInt2 : kMoeWeightsInt4, has_q2, has_q1,
      swap_q1_q2, fp16_rot);
}

void AppendLayerToFile(LayerData* l, std::vector<uint8_t>* file_bytes) {
  auto append = [&](int idx, const void* ptr, size_t n) {
    while (file_bytes->size() % 16 != 0) file_bytes->push_back(0);
    l->off[idx] = file_bytes->size();
    l->sz[idx] = n;
    const auto* p = static_cast<const uint8_t*>(ptr);
    file_bytes->insert(file_bytes->end(), p, p + n);
  };
  append(0, l->gate_w.data(), l->gate_w.size());
  append(1, l->up_w.data(), l->up_w.size());
  append(2, l->down_w.data(), l->down_w.size());
  append(3, l->gate_s.data(), l->gate_s.size() * sizeof(float));
  append(4, l->up_s.data(), l->up_s.size() * sizeof(float));
  append(5, l->down_s.data(), l->down_s.size() * sizeof(float));
}

LiteRtTensorT& AddMoeLayerToSubgraph(
    LiteRtSubgraphT& graph, const MappedModelFile& mapped, const LayerData& l,
    const std::string& tag, LiteRtTensorT& x, LiteRtTensorT& top_w,
    LiteRtTensorT& top_idx, int32_t rows,
    std::vector<std::vector<uint8_t>>* owned_storage,
    LiteRtOpT** out_op = nullptr) {
  auto make_tensor = [&](const std::string& name, LiteRtElementType type,
                         std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = graph.EmplaceTensor();
    t.SetName(tag + "_" + name);
    t.SetType(MakeRankedTensorType(type, std::move(dims)));
    return t;
  };
  auto make_view = [&](const std::string& name, LiteRtElementType type,
                       std::vector<int32_t> dims, size_t off,
                       size_t sz) -> LiteRtTensorT& {
    auto& t = make_tensor(name, type, std::move(dims));
    SetWeightsFromUnownedBuffer(
        t.Weights(), litert::BufferRef<uint8_t>(mapped.mapping + off, sz));
    return t;
  };
  auto make_const = [&](const std::string& name, LiteRtElementType type,
                        std::vector<int32_t> dims, const void* data,
                        size_t sz) -> LiteRtTensorT& {
    owned_storage->emplace_back(static_cast<const uint8_t*>(data),
                                static_cast<const uint8_t*>(data) + sz);
    auto& t = make_tensor(name, type, std::move(dims));
    SetWeightsFromUnownedBuffer(
        t.Weights(),
        litert::BufferRef<uint8_t>(owned_storage->back().data(), sz));
    return t;
  };

  std::vector<LiteRtTensorT*> inputs = {&x, &top_w, &top_idx};
  const LiteRtElementType w_dtype =
      IsMoeInt2Encoding(l.weight_encoding)
          ? kLiteRtElementTypeInt2
          : (l.weight_encoding == kMoeWeightsInt8 ? kLiteRtElementTypeInt8
                                                  : kLiteRtElementTypeInt4);
  for (int p = 0; p < 3; ++p) {
    const int32_t out_dim = p == 2 ? l.model_dim : l.hidden_dim;
    const int32_t in_dim = p == 2 ? l.hidden_dim : l.model_dim;
    auto& w = make_view("w" + std::to_string(p), w_dtype,
                        {out_dim, l.experts, 1, in_dim}, l.off[p], l.sz[p]);
    auto& s = make_view("s" + std::to_string(p), kLiteRtElementTypeFloat32,
                        {out_dim, l.experts, 1, 1}, l.off[p + 3], l.sz[p + 3]);
    if (l.weight_encoding == kMoeWeightsCenteredInt2) {
      // One-block BlockwiseQuantizationV2 record: [1,1,1,1] scale=1.0,
      // [1,1,1,1] zp=-0.5, block_size=0.
      const float one = 1.0f;
      const float neg_half = -0.5f;
      auto& rs = make_const("rs" + std::to_string(p), kLiteRtElementTypeFloat32,
                            {1, 1, 1, 1}, &one, sizeof(one));
      auto& zp = make_const("zp" + std::to_string(p), kLiteRtElementTypeFloat32,
                            {1, 1, 1, 1}, &neg_half, sizeof(neg_half));
      w.SetQarams(MakeBlockWiseQuantization(&rs, &zp, /*block_size=*/0));
    } else if (l.weight_encoding == kMoeWeightsInt4) {
      w.SetQarams(MakePerTensorQuantization(1.0f, 0));
    }
    inputs.push_back(&w);
    inputs.push_back(&s);
  }
  auto& pes = make_const("pes", kLiteRtElementTypeFloat32, {1, 1, 1, l.experts},
                         l.per_expert_scale.data(),
                         l.per_expert_scale.size() * sizeof(float));
  inputs.push_back(&pes);

  auto add_rot_const = [&](const std::string& name, const std::vector<float>& m,
                           int32_t dim) -> LiteRtTensorT* {
    if (!l.fp16_rot) {
      return &make_const(name, kLiteRtElementTypeFloat32, {dim, dim}, m.data(),
                         m.size() * sizeof(float));
    }
    std::vector<uint16_t> h(m.size());
    for (size_t i = 0; i < m.size(); ++i) h[i] = ref::FloatToHalfBits(m[i]);
    return &make_const(name, kLiteRtElementTypeFloat16, {dim, dim}, h.data(),
                       h.size() * sizeof(uint16_t));
  };

  int32_t q2_idx = -1;
  int32_t q1_idx = -1;
  if (l.has_q2 && l.has_q1 && l.swap_q1_q2) {
    q1_idx = static_cast<int32_t>(inputs.size());
    inputs.push_back(add_rot_const("q1", l.q1, l.hidden_dim / l.rot_d));
    q2_idx = static_cast<int32_t>(inputs.size());
    inputs.push_back(add_rot_const("q2", l.q2, l.rot_d));
  } else {
    if (l.has_q2) {
      q2_idx = static_cast<int32_t>(inputs.size());
      inputs.push_back(add_rot_const("q2", l.q2, l.rot_d));
    }
    if (l.has_q1) {
      q1_idx = static_cast<int32_t>(inputs.size());
      inputs.push_back(add_rot_const("q1", l.q1, l.hidden_dim / l.rot_d));
    }
  }

  auto& out =
      make_tensor("out", kLiteRtElementTypeFloat32, {1, rows, l.model_dim});
  auto& op = graph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflCustom);
  op.SetCustomCode("moe");
  for (auto* in : inputs) litert::internal::AttachInput(in, op);
  litert::internal::AttachOutput(&out, op);

  flexbuffers::Builder fb;
  const auto map = fb.StartMap();
  fb.Int("num_experts", l.experts);
  fb.Int("num_active_experts", l.top_k);
  fb.Int("model_dim", l.model_dim);
  fb.Int("hidden_dim", l.hidden_dim);
  fb.String("activation", "silu");
  fb.String("weight_type",
            IsMoeInt2Encoding(l.weight_encoding)
                ? "int2"
                : (l.weight_encoding == kMoeWeightsInt8 ? "int8" : "int4"));
  if (q2_idx >= 0) fb.Int("hidden_rot_q2_input_index", q2_idx);
  if (q1_idx >= 0) fb.Int("hidden_rot_q1_input_index", q1_idx);
  fb.EndMap(map);
  fb.Finish();
  op.SetCustomOptions(fb.GetBuffer().data(), fb.GetBuffer().size());
  if (out_op != nullptr) *out_op = &op;
  return out;
}

std::vector<float> BuildAndExecuteGraph(LiteRtSubgraphT& graph,
                                        const std::string& model_path,
                                        const std::vector<float>& x,
                                        const std::vector<float>& top_w,
                                        const std::vector<int32_t>& top_idx,
                                        std::string* layers_out = nullptr) {
  constexpr size_t kGranule = 4096;
  auto store = TensorRtWeightStoreBuilder::Create(model_path, kGranule,
                                                  /*segment_bytes=*/kGranule);
  EXPECT_TRUE(store.HasValue()) << store.Error().Message();

  ScopedEnv env_fc("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                   "cuda_gemv");
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph), {},
      store->get());
  EXPECT_TRUE(built.HasValue()) << built.Error().Message();
  if (!built.HasValue()) return {};

  SetMoeArenaLoadingEnabled(true);
  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  EXPECT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  EXPECT_NE(engine, nullptr);
  if (layers_out != nullptr) {
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    EXPECT_NE(inspector, nullptr);
    *layers_out = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
  }

  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      engine->createExecutionContext());
  EXPECT_NE(ctx, nullptr);

  void* d_x = nullptr;
  void* d_w = nullptr;
  void* d_i = nullptr;
  void* d_out = nullptr;
  EXPECT_EQ(cudaMalloc(&d_x, x.size() * sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_w, top_w.size() * sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_i, top_idx.size() * sizeof(int32_t)), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_out, x.size() * sizeof(float)), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_w, top_w.data(), top_w.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  EXPECT_EQ(cudaMemcpy(d_i, top_idx.data(), top_idx.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  EXPECT_EQ(built->input_names.size(), 3u);
  EXPECT_TRUE(ctx->setTensorAddress(built->input_names[0].c_str(), d_x));
  EXPECT_TRUE(ctx->setTensorAddress(built->input_names[1].c_str(), d_w));
  EXPECT_TRUE(ctx->setTensorAddress(built->input_names[2].c_str(), d_i));
  EXPECT_TRUE(ctx->setTensorAddress(built->output_names[0].c_str(), d_out));

  cudaStream_t stream = nullptr;
  EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  EXPECT_TRUE(ctx->enqueueV3(stream));
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<float> out(x.size());
  EXPECT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  EXPECT_EQ(cudaFree(d_i), cudaSuccess);
  EXPECT_EQ(cudaFree(d_w), cudaSuccess);
  EXPECT_EQ(cudaFree(d_x), cudaSuccess);
  return out;
}

#ifndef MOE_EXT_SWITCHES_OFF

TEST(MoeExtGraphTest, Lowers10_11_12InputCenteredInt2AndRotatedForms) {
  struct Case {
    const char* name;
    int32_t rows;
    bool has_q2;
    bool has_q1;
    bool swap_q1_q2;
    bool fp16_rot;
  };
  const std::vector<Case> cases = {
      {"10in_cint2_decode", 1, false, false, false, false},
      {"11in_cint2_q2_decode", 1, true, false, false, false},
      {"12in_cint2_q2q1_decode", 1, true, true, false, false},
      {"12in_cint2_q1q2_swapped_fp16", 1, true, true, true, true},
      {"12in_cint2_q2q1_prefill", 128, true, true, false, false},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    SCOPED_TRACE(c.name);
    LayerData l = MakeLayer(100 + static_cast<uint32_t>(ci) * 13,
                            /*is_int2=*/true, c.has_q2, c.has_q1, c.swap_q1_q2,
                            c.fp16_rot);
    std::vector<uint8_t> file_bytes;
    AppendLayerToFile(&l, &file_bytes);
    MappedModelFile mapped;
    ASSERT_TRUE(mapped.Create(std::string("moe_ext_") + c.name, file_bytes));
    ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                       mapped.path.c_str());

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& x = graph.EmplaceTensor();
    x.SetName("x");
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {1, c.rows, l.model_dim}));
    auto& tw = graph.EmplaceTensor();
    tw.SetName("top_weights");
    tw.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, c.rows, l.top_k}));
    auto& ti = graph.EmplaceTensor();
    ti.SetName("top_indices");
    ti.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt32, {1, c.rows, l.top_k}));
    graph.Inputs() = {&x, &tw, &ti};

    std::vector<std::vector<uint8_t>> owned;
    LiteRtOpT* moe_op = nullptr;
    auto& out = AddMoeLayerToSubgraph(graph, mapped, l, "layer0", x, tw, ti,
                                      c.rows, &owned, &moe_op);
    graph.Outputs() = {&out};

    // Builder accepts the op and tracked-ops reports null reject_reason.
    const litert::compiler::Op op_view(LrtGetCompilerContext(), moe_op);
    EXPECT_TRUE(IsTensorRtOpSupported(op_view));
    const TensorRtTrackedOp tracked = DescribeTrackedTensorRtOp(op_view);
    EXPECT_STREQ(tracked.kind, "moe");
    EXPECT_EQ(tracked.reject_reason, nullptr);

    std::mt19937 rng(700 + static_cast<uint32_t>(ci));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> act(static_cast<size_t>(c.rows) * l.model_dim);
    for (float& v : act) v = ref::RoundToBf16(dist(rng));
    std::vector<int32_t> top_idx(static_cast<size_t>(c.rows) * l.top_k);
    std::vector<float> top_w(static_cast<size_t>(c.rows) * l.top_k);
    for (int32_t r = 0; r < c.rows; ++r) {
      top_idx[r * l.top_k + 0] = r % l.experts;
      top_idx[r * l.top_k + 1] = (r + 1) % l.experts;
      top_w[r * l.top_k + 0] = 0.65f;
      top_w[r * l.top_k + 1] = 0.35f;
    }

    std::string layers;
    const std::vector<float> got =
        BuildAndExecuteGraph(graph, mapped.path, act, top_w, top_idx, &layers);
    ASSERT_EQ(got.size(), act.size());
    EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;

    ref::MoeRefParams rp;
    rp.rows = c.rows;
    rp.top_k = l.top_k;
    rp.experts = l.experts;
    rp.model_dim = l.model_dim;
    rp.hidden_dim = l.hidden_dim;
    rp.gate_mode = 3;
    rp.weight_encoding = ref::WeightEncoding::kCenteredInt2;
    rp.hidden_rot_d = c.has_q2 ? l.rot_d : 0;
    rp.hidden_rot_q2 = c.has_q2 ? l.q2.data() : nullptr;
    rp.hidden_rot_q1 = c.has_q1 ? l.q1.data() : nullptr;

    const std::vector<float> expected = ref::EvalMoeOp(
        rp, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
        l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
        l.per_expert_scale.data());
    float max_abs = 0.0f;
    for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
    const float tol = std::max(0.05f, 0.05f * max_abs);
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
    }

    // Transpose controls for rotated cases.
    if (c.has_q2) {
      const std::vector<float> q2_t = TransposeMatrix(l.q2, l.rot_d);
      ref::MoeRefParams rp_t = rp;
      rp_t.hidden_rot_q2 = q2_t.data();
      const std::vector<float> exp_t = ref::EvalMoeOp(
          rp_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
          l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
          l.per_expert_scale.data());
      float max_diff = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got[i] - exp_t[i]));
      }
      EXPECT_GT(max_diff, tol);
    }
    if (c.has_q1) {
      const int32_t m = l.hidden_dim / l.rot_d;
      const std::vector<float> q1_t = TransposeMatrix(l.q1, m);
      ref::MoeRefParams rp_t = rp;
      rp_t.hidden_rot_q1 = q1_t.data();
      const std::vector<float> exp_t = ref::EvalMoeOp(
          rp_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
          l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
          l.per_expert_scale.data());
      float max_diff = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got[i] - exp_t[i]));
      }
      EXPECT_GT(max_diff, tol);
    }
  }
}

TEST(MoeExtGraphTest, MixedInt4AndCenteredInt2RotatedLayersInOneGraph) {
  constexpr int32_t kRows = 1;
  LayerData l0 = MakeLayer(301, /*is_int2=*/false, /*has_q2=*/false,
                           /*has_q1=*/false);
  LayerData l1 = MakeLayer(302, /*is_int2=*/true, /*has_q2=*/true,
                           /*has_q1=*/true);
  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l0, &file_bytes);
  AppendLayerToFile(&l1, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_mixed", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& x = graph.EmplaceTensor();
  x.SetName("x");
  x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                 {1, kRows, l0.model_dim}));
  auto& tw = graph.EmplaceTensor();
  tw.SetName("top_weights");
  tw.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kRows, l0.top_k}));
  auto& ti = graph.EmplaceTensor();
  ti.SetName("top_indices");
  ti.SetType(
      MakeRankedTensorType(kLiteRtElementTypeInt32, {1, kRows, l0.top_k}));
  graph.Inputs() = {&x, &tw, &ti};

  std::vector<std::vector<uint8_t>> owned;
  auto& mid = AddMoeLayerToSubgraph(graph, mapped, l0, "int4", x, tw, ti, kRows,
                                    &owned);
  auto& out = AddMoeLayerToSubgraph(graph, mapped, l1, "cint2_r2", mid, tw, ti,
                                    kRows, &owned);
  graph.Outputs() = {&out};

  std::mt19937 rng(888);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<float> act(l0.model_dim);
  for (float& v : act) v = ref::RoundToBf16(dist(rng));
  const std::vector<int32_t> top_idx = {0, 3};
  const std::vector<float> top_w = {0.55f, 0.45f};

  std::string layers;
  const std::vector<float> got =
      BuildAndExecuteGraph(graph, mapped.path, act, top_w, top_idx, &layers);
  ASSERT_EQ(got.size(), act.size());

  ref::MoeRefParams rp0;
  rp0.rows = kRows;
  rp0.top_k = l0.top_k;
  rp0.experts = l0.experts;
  rp0.model_dim = l0.model_dim;
  rp0.hidden_dim = l0.hidden_dim;
  rp0.gate_mode = 3;
  rp0.weight_encoding = ref::WeightEncoding::kInt4;
  std::vector<float> mid_ref = ref::EvalMoeOp(
      rp0, act, top_idx, top_w, l0.gate_w.data(), l0.gate_s.data(),
      l0.up_w.data(), l0.up_s.data(), l0.down_w.data(), l0.down_s.data(),
      l0.per_expert_scale.data());
  for (float& v : mid_ref) v = ref::RoundToBf16(v);

  ref::MoeRefParams rp1 = rp0;
  rp1.weight_encoding = ref::WeightEncoding::kCenteredInt2;
  rp1.hidden_rot_d = l1.rot_d;
  rp1.hidden_rot_q2 = l1.q2.data();
  rp1.hidden_rot_q1 = l1.q1.data();
  const std::vector<float> expected = ref::EvalMoeOp(
      rp1, mid_ref, top_idx, top_w, l1.gate_w.data(), l1.gate_s.data(),
      l1.up_w.data(), l1.up_s.data(), l1.down_w.data(), l1.down_s.data(),
      l1.per_expert_scale.data());

  float max_abs = 0.0f;
  for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.08f, 0.08f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }

  // Transpose controls for layer 1's non-symmetric q2 and q1.
  const std::vector<float> q2_t = TransposeMatrix(l1.q2, l1.rot_d);
  ref::MoeRefParams rp1_q2_t = rp1;
  rp1_q2_t.hidden_rot_q2 = q2_t.data();
  const std::vector<float> exp_q2_t = ref::EvalMoeOp(
      rp1_q2_t, mid_ref, top_idx, top_w, l1.gate_w.data(), l1.gate_s.data(),
      l1.up_w.data(), l1.up_s.data(), l1.down_w.data(), l1.down_s.data(),
      l1.per_expert_scale.data());
  float max_diff_q2 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q2 = std::max(max_diff_q2, std::fabs(got[i] - exp_q2_t[i]));
  }
  EXPECT_GT(max_diff_q2, tol);

  const int32_t m1 = l1.hidden_dim / l1.rot_d;
  const std::vector<float> q1_t = TransposeMatrix(l1.q1, m1);
  ref::MoeRefParams rp1_q1_t = rp1;
  rp1_q1_t.hidden_rot_q1 = q1_t.data();
  const std::vector<float> exp_q1_t = ref::EvalMoeOp(
      rp1_q1_t, mid_ref, top_idx, top_w, l1.gate_w.data(), l1.gate_s.data(),
      l1.up_w.data(), l1.up_s.data(), l1.down_w.data(), l1.down_s.data(),
      l1.per_expert_scale.data());
  float max_diff_q1 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q1 = std::max(max_diff_q1, std::fabs(got[i] - exp_q1_t[i]));
  }
  EXPECT_GT(max_diff_q1, tol);
}

// Plain 10-input spec-form INT4 moe with FP16 blockwise-32 scales through
// partition -> MakeClone outlining -> BuildTensorRtEngine + execution.
TEST(MoeExtGraphTest,
     SpecFormPlainInt4BlockwiseFp16ThroughMakeCloneAndCompile) {
  constexpr int32_t kRows = 1;
  constexpr int32_t kExperts = 4;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kModelDim = 64;
  constexpr int32_t kHiddenDim = 128;
  constexpr int32_t kModelBlocks = kModelDim / 32;
  constexpr int32_t kHiddenBlocks = kHiddenDim / 32;

  std::mt19937 rng(404);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.05f, 0.25f);
  const size_t gate_rows = static_cast<size_t>(kHiddenDim) * kExperts;
  const size_t down_rows = static_cast<size_t>(kModelDim) * kExperts;

  std::vector<uint8_t> gw(gate_rows * kModelDim / 2);
  std::vector<uint8_t> uw(gate_rows * kModelDim / 2);
  std::vector<uint8_t> dw(down_rows * kHiddenDim / 2);
  for (uint8_t& b : gw) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : uw) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : dw) b = static_cast<uint8_t>(byte_dist(rng));

  auto make_fp16_scales = [&](size_t count) {
    std::vector<uint16_t> h(count);
    std::vector<float> f(count);
    for (size_t i = 0; i < count; ++i) {
      h[i] = ref::FloatToHalfBits(scale_dist(rng));
      f[i] = ref::HalfBitsToFloat(h[i]);
    }
    return std::make_pair(std::move(h), std::move(f));
  };
  auto [gs16, gs32] = make_fp16_scales(gate_rows * kModelBlocks);
  auto [us16, us32] = make_fp16_scales(gate_rows * kModelBlocks);
  auto [ds16, ds32] = make_fp16_scales(down_rows * kHiddenBlocks);
  const std::vector<float> pes = {1.0f, 0.8f, 1.2f, 0.6f};

  std::vector<uint8_t> file_bytes;
  size_t off[6] = {}, sz[6] = {};
  auto append = [&](int idx, const void* ptr, size_t n) {
    while (file_bytes.size() % 16 != 0) file_bytes.push_back(0);
    off[idx] = file_bytes.size();
    sz[idx] = n;
    const auto* p = static_cast<const uint8_t*>(ptr);
    file_bytes.insert(file_bytes.end(), p, p + n);
  };
  append(0, gw.data(), gw.size());
  append(1, uw.data(), uw.size());
  append(2, dw.data(), dw.size());
  append(3, gs16.data(), gs16.size() * sizeof(uint16_t));
  append(4, us16.data(), us16.size() * sizeof(uint16_t));
  append(5, ds16.data(), ds16.size() * sizeof(uint16_t));

  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_pub_clone", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& orig_sg = model.EmplaceSubgraph();
  auto make_t = [&](LiteRtSubgraphT& sg, const std::string& name,
                    LiteRtElementType ty,
                    std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = sg.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(ty, std::move(dims)));
    return t;
  };
  auto& x =
      make_t(orig_sg, "x", kLiteRtElementTypeFloat32, {1, kRows, kModelDim});
  auto& tw =
      make_t(orig_sg, "tw", kLiteRtElementTypeFloat32, {1, kRows, kTopK});
  auto& ti = make_t(orig_sg, "ti", kLiteRtElementTypeInt32, {1, kRows, kTopK});
  orig_sg.Inputs() = {&x, &tw, &ti};

  std::vector<LiteRtTensorT*> inputs = {&x, &tw, &ti};
  for (int p = 0; p < 3; ++p) {
    const int32_t od = p == 2 ? kModelDim : kHiddenDim;
    const int32_t id = p == 2 ? kHiddenDim : kModelDim;
    auto& w = make_t(orig_sg, "w" + std::to_string(p), kLiteRtElementTypeInt4,
                     {od, kExperts, 1, id});
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(mapped.mapping + off[p], sz[p]));
    auto& s = make_t(orig_sg, "s" + std::to_string(p),
                     kLiteRtElementTypeFloat16, {od, kExperts, 1, id / 32});
    SetWeightsFromUnownedBuffer(
        s.Weights(),
        litert::BufferRef<uint8_t>(mapped.mapping + off[p + 3], sz[p + 3]));
    w.SetQarams(MakeBlockWiseQuantization(&s, nullptr, 32));
    inputs.push_back(&w);
    inputs.push_back(&s);
  }
  auto& pes_t =
      make_t(orig_sg, "pes", kLiteRtElementTypeFloat32, {1, 1, 1, kExperts});
  SetWeightsFromUnownedBuffer(
      pes_t.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(pes.data()),
                                 pes.size() * sizeof(float)));
  inputs.push_back(&pes_t);

  auto& out =
      make_t(orig_sg, "out", kLiteRtElementTypeFloat32, {1, kRows, kModelDim});
  auto& orig_op = orig_sg.EmplaceOp();
  orig_op.SetOpCode(kLiteRtOpCodeTflCustom);
  orig_op.SetCustomCode("moe");
  for (auto* in : inputs) litert::internal::AttachInput(in, orig_op);
  litert::internal::AttachOutput(&out, orig_op);
  flexbuffers::Builder fb;
  const auto m = fb.StartMap();
  fb.Int("num_experts", kExperts);
  fb.Int("num_active_experts", kTopK);
  fb.Int("model_dim", kModelDim);
  fb.Int("hidden_dim", kHiddenDim);
  fb.String("activation", "silu");
  fb.String("weight_type", "int4");
  fb.EndMap(m);
  fb.Finish();
  orig_op.SetCustomOptions(fb.GetBuffer().data(), fb.GetBuffer().size());
  orig_sg.Outputs() = {&out};

  // Partition-time check on original graph.
  const litert::compiler::Op orig_view(LrtGetCompilerContext(), &orig_op);
  ASSERT_TRUE(IsTensorRtOpSupported(orig_view));
  EXPECT_EQ(DescribeTrackedTensorRtOp(orig_view).reject_reason, nullptr);

  // Outline via MakeClone (reproduces GraphSlicer::CloneInto).
  auto& outlined_sg = model.EmplaceSubgraph();
  auto& cloned_op = litert::internal::MakeClone(outlined_sg, orig_op);
  for (size_t idx = 0; idx < orig_op.Inputs().size(); ++idx) {
    auto cloned_in =
        litert::internal::MakeClone(outlined_sg, *orig_op.Inputs()[idx]);
    ASSERT_TRUE(cloned_in.HasValue());
    litert::internal::AttachInput(*cloned_in, cloned_op);
    if (idx < 3) outlined_sg.Inputs().push_back(*cloned_in);
  }
  auto cloned_out = litert::internal::MakeClone(outlined_sg, out);
  ASSERT_TRUE(cloned_out.HasValue());
  litert::internal::AttachOutput(*cloned_out, cloned_op);
  outlined_sg.Outputs() = {*cloned_out};

  // Confirm MakeClone created a distinct handle for the blockwise scale record.
  ASSERT_NE(cloned_op.Inputs()[3]->Qparams().second.block_wise.scales,
            cloned_op.Inputs()[4]);

  std::vector<float> act(kModelDim);
  for (int i = 0; i < kModelDim; ++i) {
    act[i] = ref::RoundToBf16(0.25f * static_cast<float>((i * 5) % 9 - 4));
  }
  const std::vector<int32_t> top_idx = {1, 3};
  const std::vector<float> top_w = {0.6f, 0.4f};
  std::string layers;
  const std::vector<float> got = BuildAndExecuteGraph(
      outlined_sg, mapped.path, act, top_w, top_idx, &layers);
  ASSERT_EQ(got.size(), act.size());
  EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;

  ref::MoeRefParams rp;
  rp.rows = kRows;
  rp.top_k = kTopK;
  rp.experts = kExperts;
  rp.model_dim = kModelDim;
  rp.hidden_dim = kHiddenDim;
  rp.gate_mode = 3;
  rp.weight_encoding = ref::WeightEncoding::kInt4;
  rp.gate_scale_cols = kModelBlocks;
  rp.up_scale_cols = kModelBlocks;
  rp.down_scale_cols = kHiddenBlocks;
  const std::vector<float> expected =
      ref::EvalMoeOp(rp, act, top_idx, top_w, gw.data(), gs32.data(), uw.data(),
                     us32.data(), dw.data(), ds32.data(), pes.data());
  float max_abs = 0.0f;
  for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.05f, 0.05f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }
}

// Builder-level test of logits-routed lowering combined with centered INT2 and
// 12-input hidden Kronecker rotation.
TEST(MoeExtGraphTest, LowersLogitsRoutedCenteredInt2WithHiddenRotation) {
  constexpr int32_t kRows = 1;
  LayerData l = MakeLayer(707, /*is_int2=*/true, /*has_q2=*/true,
                          /*has_q1=*/true);
  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_logits_rot", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto make_t = [&](const std::string& name, LiteRtElementType ty,
                    std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = graph.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(ty, std::move(dims)));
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

  auto& x = make_t("x", kLiteRtElementTypeFloat32, {1, kRows, l.model_dim});
  auto& logits_in =
      make_t("logits_in", kLiteRtElementTypeFloat32, {1, kRows, l.experts});
  graph.Inputs() = {&x, &logits_in};

  auto& probs =
      make_t("probs", kLiteRtElementTypeFloat32, {1, kRows, l.experts});
  auto& sm = make_op(kLiteRtOpCodeTflSoftmax, {&logits_in}, {&probs});
  {
    tflite::SoftmaxOptionsT opts;
    opts.beta = 1.0f;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(sm, std::move(u));
  }
  const int32_t k_val = l.top_k;
  auto& k_t = make_t("k", kLiteRtElementTypeInt32, {});
  SetWeightsFromUnownedBuffer(
      k_t.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&k_val),
                                 sizeof(k_val)));
  auto& top_vals =
      make_t("top_vals", kLiteRtElementTypeFloat32, {1, kRows, l.top_k});
  auto& top_idx_t =
      make_t("top_idx", kLiteRtElementTypeInt32, {1, kRows, l.top_k});
  auto& topk =
      make_op(kLiteRtOpCodeTflTopkV2, {&probs, &k_t}, {&top_vals, &top_idx_t});
  {
    tflite::BuiltinOptionsUnion u;
    u.Set(tflite::TopKV2OptionsT{});
    litert::internal::SetTflOptions(topk, std::move(u));
  }
  const int32_t sum_axis = 2;
  auto& axis_t = make_t("axis", kLiteRtElementTypeInt32, {1});
  SetWeightsFromUnownedBuffer(
      axis_t.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&sum_axis),
                                 sizeof(sum_axis)));
  auto& total = make_t("total", kLiteRtElementTypeFloat32, {1, kRows, 1});
  auto& sum = make_op(kLiteRtOpCodeTflSum, {&top_vals, &axis_t}, {&total});
  {
    tflite::ReducerOptionsT opts;
    opts.keep_dims = true;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(sum, std::move(u));
  }
  auto& top_w_t =
      make_t("top_w", kLiteRtElementTypeFloat32, {1, kRows, l.top_k});
  auto& div = make_op(kLiteRtOpCodeTflDiv, {&top_vals, &total}, {&top_w_t});
  {
    tflite::BuiltinOptionsUnion u;
    u.Set(tflite::DivOptionsT{});
    litert::internal::SetTflOptions(div, std::move(u));
  }

  std::vector<std::vector<uint8_t>> owned;
  auto& out = AddMoeLayerToSubgraph(graph, mapped, l, "lr", x, top_w_t,
                                    top_idx_t, kRows, &owned);
  graph.Outputs() = {&out};

  constexpr size_t kGranule = 4096;
  auto store = TensorRtWeightStoreBuilder::Create(mapped.path, kGranule,
                                                  /*segment_bytes=*/kGranule);
  ASSERT_TRUE(store.HasValue()) << store.Error().Message();
  ScopedEnv env_fc("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                   "cuda_gemv");
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph), {},
      store->get());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  SetMoeArenaLoadingEnabled(true);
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
  const std::string layers = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;
  EXPECT_FALSE(ContainsIgnoreCase(layers, "topk")) << layers;

  std::vector<float> act(l.model_dim);
  for (int i = 0; i < l.model_dim; ++i) {
    act[i] = ref::RoundToBf16(0.2f * static_cast<float>((i * 7) % 11 - 5));
  }
  const std::vector<float> logits_vals = {
      ref::RoundToBf16(1.25f), ref::RoundToBf16(-0.5f), ref::RoundToBf16(2.0f),
      ref::RoundToBf16(0.25f)};

  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      engine->createExecutionContext());
  ASSERT_NE(ctx, nullptr);
  void* d_x = nullptr;
  void* d_l = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_x, act.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_l, logits_vals.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, act.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, act.data(), act.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_l, logits_vals.data(), logits_vals.size() * sizeof(float),
                 cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(built->input_names.size(), 2u);
  ASSERT_TRUE(ctx->setTensorAddress(built->input_names[0].c_str(), d_x));
  ASSERT_TRUE(ctx->setTensorAddress(built->input_names[1].c_str(), d_l));
  ASSERT_TRUE(ctx->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(ctx->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<float> got(act.size());
  ASSERT_EQ(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  EXPECT_EQ(cudaFree(d_l), cudaSuccess);
  EXPECT_EQ(cudaFree(d_x), cudaSuccess);

  std::vector<int32_t> top_idx;
  std::vector<float> top_w;
  ref::RouteFromLogits(logits_vals, kRows, l.experts, l.top_k,
                       /*renormalize=*/true, /*select_bf16_prob=*/false,
                       top_idx, top_w);
  ref::MoeRefParams rp;
  rp.rows = kRows;
  rp.top_k = l.top_k;
  rp.experts = l.experts;
  rp.model_dim = l.model_dim;
  rp.hidden_dim = l.hidden_dim;
  rp.gate_mode = 3;
  rp.weight_encoding = ref::WeightEncoding::kCenteredInt2;
  rp.hidden_rot_d = l.rot_d;
  rp.hidden_rot_q2 = l.q2.data();
  rp.hidden_rot_q1 = l.q1.data();
  const std::vector<float> expected =
      ref::EvalMoeOp(rp, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
                     l.up_w.data(), l.up_s.data(), l.down_w.data(),
                     l.down_s.data(), l.per_expert_scale.data());
  float max_abs = 0.0f;
  for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.05f, 0.05f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }

  // Transpose controls for both q2 and q1.
  const std::vector<float> q2_t = TransposeMatrix(l.q2, l.rot_d);
  ref::MoeRefParams rp_q2_t = rp;
  rp_q2_t.hidden_rot_q2 = q2_t.data();
  const std::vector<float> exp_q2_t = ref::EvalMoeOp(
      rp_q2_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
      l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
      l.per_expert_scale.data());
  float max_diff_q2 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q2 = std::max(max_diff_q2, std::fabs(got[i] - exp_q2_t[i]));
  }
  EXPECT_GT(max_diff_q2, tol);

  const int32_t m = l.hidden_dim / l.rot_d;
  const std::vector<float> q1_t = TransposeMatrix(l.q1, m);
  ref::MoeRefParams rp_q1_t = rp;
  rp_q1_t.hidden_rot_q1 = q1_t.data();
  const std::vector<float> exp_q1_t = ref::EvalMoeOp(
      rp_q1_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
      l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
      l.per_expert_scale.data());
  float max_diff_q1 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q1 = std::max(max_diff_q1, std::fabs(got[i] - exp_q1_t[i]));
  }
  EXPECT_GT(max_diff_q1, tol);
}

TEST(MoeExtGraphTest, LowersInt8PlainAndRotatedForms) {
  struct Case {
    const char* name;
    int32_t rows;
    bool has_q2;
    bool has_q1;
    bool swap_q1_q2;
    bool fp16_rot;
  };
  const std::vector<Case> cases = {
      {"10in_int8_decode", 1, false, false, false, false},
      {"10in_int8_prefill", 128, false, false, false, false},
      {"11in_int8_q2_decode", 1, true, false, false, false},
      {"12in_int8_q2q1_decode", 1, true, true, false, false},
      {"12in_int8_q1q2_swapped_fp16", 1, true, true, true, true},
      {"12in_int8_q2q1_prefill", 128, true, true, false, false},
  };

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    SCOPED_TRACE(c.name);
    LayerData l = MakeLayerWithEncoding(200 + static_cast<uint32_t>(ci) * 13,
                                        kMoeWeightsInt8, c.has_q2, c.has_q1,
                                        c.swap_q1_q2, c.fp16_rot);
    std::vector<uint8_t> file_bytes;
    AppendLayerToFile(&l, &file_bytes);
    MappedModelFile mapped;
    ASSERT_TRUE(mapped.Create(std::string("moe_ext_") + c.name, file_bytes));
    ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                       mapped.path.c_str());

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& x = graph.EmplaceTensor();
    x.SetName("x");
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {1, c.rows, l.model_dim}));
    auto& tw = graph.EmplaceTensor();
    tw.SetName("top_weights");
    tw.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, c.rows, l.top_k}));
    auto& ti = graph.EmplaceTensor();
    ti.SetName("top_indices");
    ti.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt32, {1, c.rows, l.top_k}));
    graph.Inputs() = {&x, &tw, &ti};

    std::vector<std::vector<uint8_t>> owned;
    LiteRtOpT* moe_op = nullptr;
    auto& out = AddMoeLayerToSubgraph(graph, mapped, l, "int8", x, tw, ti,
                                      c.rows, &owned, &moe_op);
    graph.Outputs() = {&out};

    const litert::compiler::Op op_view(LrtGetCompilerContext(), moe_op);
    EXPECT_TRUE(IsTensorRtOpSupported(op_view));
    const TensorRtTrackedOp tracked = DescribeTrackedTensorRtOp(op_view);
    EXPECT_STREQ(tracked.kind, "moe");
    EXPECT_EQ(tracked.reject_reason, nullptr);

    std::mt19937 rng(900 + static_cast<uint32_t>(ci));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> act(static_cast<size_t>(c.rows) * l.model_dim);
    for (float& v : act) v = ref::RoundToBf16(dist(rng));
    std::vector<int32_t> top_idx(static_cast<size_t>(c.rows) * l.top_k);
    std::vector<float> top_w(static_cast<size_t>(c.rows) * l.top_k);
    for (int32_t r = 0; r < c.rows; ++r) {
      top_idx[r * l.top_k + 0] = r % l.experts;
      top_idx[r * l.top_k + 1] = (r + 1) % l.experts;
      top_w[r * l.top_k + 0] = 0.65f;
      top_w[r * l.top_k + 1] = 0.35f;
    }

    std::string layers;
    const std::vector<float> got =
        BuildAndExecuteGraph(graph, mapped.path, act, top_w, top_idx, &layers);
    ASSERT_EQ(got.size(), act.size());
    EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;

    ref::MoeRefParams rp;
    rp.rows = c.rows;
    rp.top_k = l.top_k;
    rp.experts = l.experts;
    rp.model_dim = l.model_dim;
    rp.hidden_dim = l.hidden_dim;
    rp.gate_mode = 3;
    rp.weight_encoding = ref::WeightEncoding::kInt8;
    rp.hidden_rot_d = c.has_q2 ? l.rot_d : 0;
    rp.hidden_rot_q2 = c.has_q2 ? l.q2.data() : nullptr;
    rp.hidden_rot_q1 = c.has_q1 ? l.q1.data() : nullptr;

    const std::vector<float> expected = ref::EvalMoeOp(
        rp, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
        l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
        l.per_expert_scale.data());
    float max_abs = 0.0f;
    for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
    const float tol = std::max(0.02f, 0.02f * max_abs);
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
    }

    if (c.has_q2) {
      const std::vector<float> q2_t = TransposeMatrix(l.q2, l.rot_d);
      ref::MoeRefParams rp_t = rp;
      rp_t.hidden_rot_q2 = q2_t.data();
      const std::vector<float> exp_t = ref::EvalMoeOp(
          rp_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
          l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
          l.per_expert_scale.data());
      float max_diff = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got[i] - exp_t[i]));
      }
      EXPECT_GT(max_diff, tol);
    }
    if (c.has_q1) {
      const int32_t m = l.hidden_dim / l.rot_d;
      const std::vector<float> q1_t = TransposeMatrix(l.q1, m);
      ref::MoeRefParams rp_t = rp;
      rp_t.hidden_rot_q1 = q1_t.data();
      const std::vector<float> exp_t = ref::EvalMoeOp(
          rp_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
          l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
          l.per_expert_scale.data());
      float max_diff = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got[i] - exp_t[i]));
      }
      EXPECT_GT(max_diff, tol);
    }
  }
}

TEST(MoeExtGraphTest, MixedInt4CenteredInt2AndInt8RotatedLayersInOneGraph) {
  constexpr int32_t kRows = 1;
  LayerData l0 = MakeLayerWithEncoding(311, kMoeWeightsInt4, false, false);
  LayerData l1 =
      MakeLayerWithEncoding(312, kMoeWeightsCenteredInt2, true, true);
  LayerData l2 = MakeLayerWithEncoding(313, kMoeWeightsInt8, true, true);
  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l0, &file_bytes);
  AppendLayerToFile(&l1, &file_bytes);
  AppendLayerToFile(&l2, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_mixed3", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& x = graph.EmplaceTensor();
  x.SetName("x");
  x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                 {1, kRows, l0.model_dim}));
  auto& tw = graph.EmplaceTensor();
  tw.SetName("top_weights");
  tw.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, kRows, l0.top_k}));
  auto& ti = graph.EmplaceTensor();
  ti.SetName("top_indices");
  ti.SetType(
      MakeRankedTensorType(kLiteRtElementTypeInt32, {1, kRows, l0.top_k}));
  graph.Inputs() = {&x, &tw, &ti};

  std::vector<std::vector<uint8_t>> owned;
  auto& mid1 = AddMoeLayerToSubgraph(graph, mapped, l0, "int4", x, tw, ti,
                                     kRows, &owned);
  auto& mid2 = AddMoeLayerToSubgraph(graph, mapped, l1, "cint2_r2", mid1, tw,
                                     ti, kRows, &owned);
  auto& out = AddMoeLayerToSubgraph(graph, mapped, l2, "int8_r2", mid2, tw, ti,
                                    kRows, &owned);
  graph.Outputs() = {&out};

  std::mt19937 rng(889);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<float> act(l0.model_dim);
  for (float& v : act) v = ref::RoundToBf16(dist(rng));
  const std::vector<int32_t> top_idx = {0, 3};
  const std::vector<float> top_w = {0.55f, 0.45f};

  std::string layers;
  const std::vector<float> got =
      BuildAndExecuteGraph(graph, mapped.path, act, top_w, top_idx, &layers);
  ASSERT_EQ(got.size(), act.size());

  ref::MoeRefParams rp0;
  rp0.rows = kRows;
  rp0.top_k = l0.top_k;
  rp0.experts = l0.experts;
  rp0.model_dim = l0.model_dim;
  rp0.hidden_dim = l0.hidden_dim;
  rp0.gate_mode = 3;
  rp0.weight_encoding = ref::WeightEncoding::kInt4;
  std::vector<float> mid1_ref = ref::EvalMoeOp(
      rp0, act, top_idx, top_w, l0.gate_w.data(), l0.gate_s.data(),
      l0.up_w.data(), l0.up_s.data(), l0.down_w.data(), l0.down_s.data(),
      l0.per_expert_scale.data());
  for (float& v : mid1_ref) v = ref::RoundToBf16(v);

  ref::MoeRefParams rp1 = rp0;
  rp1.weight_encoding = ref::WeightEncoding::kCenteredInt2;
  rp1.hidden_rot_d = l1.rot_d;
  rp1.hidden_rot_q2 = l1.q2.data();
  rp1.hidden_rot_q1 = l1.q1.data();
  std::vector<float> mid2_ref = ref::EvalMoeOp(
      rp1, mid1_ref, top_idx, top_w, l1.gate_w.data(), l1.gate_s.data(),
      l1.up_w.data(), l1.up_s.data(), l1.down_w.data(), l1.down_s.data(),
      l1.per_expert_scale.data());
  for (float& v : mid2_ref) v = ref::RoundToBf16(v);

  ref::MoeRefParams rp2 = rp0;
  rp2.weight_encoding = ref::WeightEncoding::kInt8;
  rp2.hidden_rot_d = l2.rot_d;
  rp2.hidden_rot_q2 = l2.q2.data();
  rp2.hidden_rot_q1 = l2.q1.data();
  const std::vector<float> expected = ref::EvalMoeOp(
      rp2, mid2_ref, top_idx, top_w, l2.gate_w.data(), l2.gate_s.data(),
      l2.up_w.data(), l2.up_s.data(), l2.down_w.data(), l2.down_s.data(),
      l2.per_expert_scale.data());

  float max_abs = 0.0f;
  for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.1f, 0.1f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }

  // Transpose controls for layer 1's centered INT2 non-symmetric q2 and q1.
  {
    const std::vector<float> q2_t = TransposeMatrix(l1.q2, l1.rot_d);
    ref::MoeRefParams rp1_t = rp1;
    rp1_t.hidden_rot_q2 = q2_t.data();
    std::vector<float> mid2_t = ref::EvalMoeOp(
        rp1_t, mid1_ref, top_idx, top_w, l1.gate_w.data(), l1.gate_s.data(),
        l1.up_w.data(), l1.up_s.data(), l1.down_w.data(), l1.down_s.data(),
        l1.per_expert_scale.data());
    for (float& v : mid2_t) v = ref::RoundToBf16(v);
    const std::vector<float> exp_t = ref::EvalMoeOp(
        rp2, mid2_t, top_idx, top_w, l2.gate_w.data(), l2.gate_s.data(),
        l2.up_w.data(), l2.up_s.data(), l2.down_w.data(), l2.down_s.data(),
        l2.per_expert_scale.data());
    float max_diff = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(got[i] - exp_t[i]));
    }
    EXPECT_GT(max_diff, tol);

    const int32_t m1 = l1.hidden_dim / l1.rot_d;
    const std::vector<float> q1_t = TransposeMatrix(l1.q1, m1);
    ref::MoeRefParams rp1_q1_t = rp1;
    rp1_q1_t.hidden_rot_q1 = q1_t.data();
    std::vector<float> mid2_q1_t = ref::EvalMoeOp(
        rp1_q1_t, mid1_ref, top_idx, top_w, l1.gate_w.data(), l1.gate_s.data(),
        l1.up_w.data(), l1.up_s.data(), l1.down_w.data(), l1.down_s.data(),
        l1.per_expert_scale.data());
    for (float& v : mid2_q1_t) v = ref::RoundToBf16(v);
    const std::vector<float> exp_q1_t = ref::EvalMoeOp(
        rp2, mid2_q1_t, top_idx, top_w, l2.gate_w.data(), l2.gate_s.data(),
        l2.up_w.data(), l2.up_s.data(), l2.down_w.data(), l2.down_s.data(),
        l2.per_expert_scale.data());
    float max_diff_q1 = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
      max_diff_q1 = std::max(max_diff_q1, std::fabs(got[i] - exp_q1_t[i]));
    }
    EXPECT_GT(max_diff_q1, tol);
  }

  // Transpose controls for layer 2's INT8 non-symmetric q2 and q1.
  const std::vector<float> q2_t = TransposeMatrix(l2.q2, l2.rot_d);
  ref::MoeRefParams rp2_q2_t = rp2;
  rp2_q2_t.hidden_rot_q2 = q2_t.data();
  const std::vector<float> exp_q2_t = ref::EvalMoeOp(
      rp2_q2_t, mid2_ref, top_idx, top_w, l2.gate_w.data(), l2.gate_s.data(),
      l2.up_w.data(), l2.up_s.data(), l2.down_w.data(), l2.down_s.data(),
      l2.per_expert_scale.data());
  float max_diff_q2 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q2 = std::max(max_diff_q2, std::fabs(got[i] - exp_q2_t[i]));
  }
  EXPECT_GT(max_diff_q2, tol);

  const int32_t m2 = l2.hidden_dim / l2.rot_d;
  const std::vector<float> q1_t = TransposeMatrix(l2.q1, m2);
  ref::MoeRefParams rp2_q1_t = rp2;
  rp2_q1_t.hidden_rot_q1 = q1_t.data();
  const std::vector<float> exp_q1_t = ref::EvalMoeOp(
      rp2_q1_t, mid2_ref, top_idx, top_w, l2.gate_w.data(), l2.gate_s.data(),
      l2.up_w.data(), l2.up_s.data(), l2.down_w.data(), l2.down_s.data(),
      l2.per_expert_scale.data());
  float max_diff_q1 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q1 = std::max(max_diff_q1, std::fabs(got[i] - exp_q1_t[i]));
  }
  EXPECT_GT(max_diff_q1, tol);
}

// An INT8 moe op behind SOFTMAX -> TOPK_V2 -> SUM -> DIV stays in plain form:
// FindMoeBlocks skips INT8 so routing remains in TensorRT layers (TopK stays).
TEST(MoeExtGraphTest, Int8BehindLogitsChainStaysPlainNeverLogitsRouted) {
  constexpr int32_t kRows = 1;
  LayerData l = MakeLayerWithEncoding(708, kMoeWeightsInt8, /*has_q2=*/true,
                                      /*has_q1=*/true);
  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_int8_plain_route", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto make_t = [&](const std::string& name, LiteRtElementType ty,
                    std::vector<int32_t> dims) -> LiteRtTensorT& {
    auto& t = graph.EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(ty, std::move(dims)));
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

  auto& x = make_t("x", kLiteRtElementTypeFloat32, {1, kRows, l.model_dim});
  auto& logits_in =
      make_t("logits_in", kLiteRtElementTypeFloat32, {1, kRows, l.experts});
  graph.Inputs() = {&x, &logits_in};

  auto& probs =
      make_t("probs", kLiteRtElementTypeFloat32, {1, kRows, l.experts});
  auto& sm = make_op(kLiteRtOpCodeTflSoftmax, {&logits_in}, {&probs});
  {
    tflite::SoftmaxOptionsT opts;
    opts.beta = 1.0f;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(sm, std::move(u));
  }
  const int32_t k_val = l.top_k;
  auto& k_t = make_t("k", kLiteRtElementTypeInt32, {});
  SetWeightsFromUnownedBuffer(
      k_t.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&k_val),
                                 sizeof(k_val)));
  auto& top_vals =
      make_t("top_vals", kLiteRtElementTypeFloat32, {1, kRows, l.top_k});
  auto& top_idx_t =
      make_t("top_idx", kLiteRtElementTypeInt32, {1, kRows, l.top_k});
  auto& topk =
      make_op(kLiteRtOpCodeTflTopkV2, {&probs, &k_t}, {&top_vals, &top_idx_t});
  {
    tflite::BuiltinOptionsUnion u;
    u.Set(tflite::TopKV2OptionsT{});
    litert::internal::SetTflOptions(topk, std::move(u));
  }
  const int32_t sum_axis = 2;
  auto& axis_t = make_t("axis", kLiteRtElementTypeInt32, {1});
  SetWeightsFromUnownedBuffer(
      axis_t.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&sum_axis),
                                 sizeof(sum_axis)));
  auto& total = make_t("total", kLiteRtElementTypeFloat32, {1, kRows, 1});
  auto& sum = make_op(kLiteRtOpCodeTflSum, {&top_vals, &axis_t}, {&total});
  {
    tflite::ReducerOptionsT opts;
    opts.keep_dims = true;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(sum, std::move(u));
  }
  auto& top_w_t =
      make_t("top_w", kLiteRtElementTypeFloat32, {1, kRows, l.top_k});
  auto& div = make_op(kLiteRtOpCodeTflDiv, {&top_vals, &total}, {&top_w_t});
  {
    tflite::BuiltinOptionsUnion u;
    u.Set(tflite::DivOptionsT{});
    litert::internal::SetTflOptions(div, std::move(u));
  }

  std::vector<std::vector<uint8_t>> owned;
  auto& out = AddMoeLayerToSubgraph(graph, mapped, l, "int8_plain", x, top_w_t,
                                    top_idx_t, kRows, &owned);
  graph.Outputs() = {&out};

  constexpr size_t kGranule = 4096;
  auto store = TensorRtWeightStoreBuilder::Create(mapped.path, kGranule,
                                                  /*segment_bytes=*/kGranule);
  ASSERT_TRUE(store.HasValue()) << store.Error().Message();
  ScopedEnv env_fc("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                   "cuda_gemv");
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph), {},
      store->get());
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  SetMoeArenaLoadingEnabled(true);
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
  const std::string layers = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;
  EXPECT_TRUE(ContainsIgnoreCase(layers, "topk")) << layers;

  std::vector<float> act(l.model_dim);
  for (int i = 0; i < l.model_dim; ++i) {
    act[i] = ref::RoundToBf16(0.2f * static_cast<float>((i * 7) % 11 - 5));
  }
  const std::vector<float> logits_vals = {
      ref::RoundToBf16(1.25f), ref::RoundToBf16(-0.5f), ref::RoundToBf16(2.0f),
      ref::RoundToBf16(0.25f)};

  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      engine->createExecutionContext());
  ASSERT_NE(ctx, nullptr);
  void* d_x = nullptr;
  void* d_l = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_x, act.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_l, logits_vals.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, act.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_x, act.data(), act.size() * sizeof(float),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(d_l, logits_vals.data(), logits_vals.size() * sizeof(float),
                 cudaMemcpyHostToDevice),
      cudaSuccess);
  ASSERT_EQ(built->input_names.size(), 2u);
  ASSERT_TRUE(ctx->setTensorAddress(built->input_names[0].c_str(), d_x));
  ASSERT_TRUE(ctx->setTensorAddress(built->input_names[1].c_str(), d_l));
  ASSERT_TRUE(ctx->setTensorAddress(built->output_names[0].c_str(), d_out));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(ctx->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<float> got(act.size());
  ASSERT_EQ(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(d_out), cudaSuccess);
  EXPECT_EQ(cudaFree(d_l), cudaSuccess);
  EXPECT_EQ(cudaFree(d_x), cudaSuccess);

  std::vector<int32_t> top_idx;
  std::vector<float> top_w;
  ref::RouteFromLogits(logits_vals, kRows, l.experts, l.top_k,
                       /*renormalize=*/true, /*select_bf16_prob=*/false,
                       top_idx, top_w);
  ref::MoeRefParams rp;
  rp.rows = kRows;
  rp.top_k = l.top_k;
  rp.experts = l.experts;
  rp.model_dim = l.model_dim;
  rp.hidden_dim = l.hidden_dim;
  rp.gate_mode = 3;
  rp.weight_encoding = ref::WeightEncoding::kInt8;
  rp.hidden_rot_d = l.rot_d;
  rp.hidden_rot_q2 = l.q2.data();
  rp.hidden_rot_q1 = l.q1.data();
  const std::vector<float> expected =
      ref::EvalMoeOp(rp, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
                     l.up_w.data(), l.up_s.data(), l.down_w.data(),
                     l.down_s.data(), l.per_expert_scale.data());
  float max_abs = 0.0f;
  for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.02f, 0.02f * max_abs);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tol) << "idx=" << i;
  }

  const std::vector<float> q2_t = TransposeMatrix(l.q2, l.rot_d);
  ref::MoeRefParams rp_q2_t = rp;
  rp_q2_t.hidden_rot_q2 = q2_t.data();
  const std::vector<float> exp_q2_t = ref::EvalMoeOp(
      rp_q2_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
      l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
      l.per_expert_scale.data());
  float max_diff_q2 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q2 = std::max(max_diff_q2, std::fabs(got[i] - exp_q2_t[i]));
  }
  EXPECT_GT(max_diff_q2, tol);

  const int32_t m = l.hidden_dim / l.rot_d;
  const std::vector<float> q1_t = TransposeMatrix(l.q1, m);
  ref::MoeRefParams rp_q1_t = rp;
  rp_q1_t.hidden_rot_q1 = q1_t.data();
  const std::vector<float> exp_q1_t = ref::EvalMoeOp(
      rp_q1_t, act, top_idx, top_w, l.gate_w.data(), l.gate_s.data(),
      l.up_w.data(), l.up_s.data(), l.down_w.data(), l.down_s.data(),
      l.per_expert_scale.data());
  float max_diff_q1 = 0.0f;
  for (size_t i = 0; i < got.size(); ++i) {
    max_diff_q1 = std::max(max_diff_q1, std::fabs(got[i] - exp_q1_t[i]));
  }
  EXPECT_GT(max_diff_q1, tol);
}

TEST(MoeExtGraphTest, BuilderLevelRejectionsReportStableTokens) {
  LayerData l = MakeLayer(505, /*is_int2=*/true, /*has_q2=*/true,
                          /*has_q1=*/true);
  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_rej", file_bytes));

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& x = graph.EmplaceTensor();
  x.SetType(
      MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, l.model_dim}));
  auto& tw = graph.EmplaceTensor();
  tw.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, l.top_k}));
  auto& ti = graph.EmplaceTensor();
  ti.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1, 1, l.top_k}));
  std::vector<std::vector<uint8_t>> owned;
  LiteRtOpT* moe_op = nullptr;
  AddMoeLayerToSubgraph(graph, mapped, l, "l", x, tw, ti, 1, &owned, &moe_op);
  const litert::compiler::Op op_view(LrtGetCompilerContext(), moe_op);

  {
    ScopedEnv unset_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH", nullptr);
    EXPECT_FALSE(IsTensorRtOpSupported(op_view));
    const TensorRtTrackedOp tracked = DescribeTrackedTensorRtOp(op_view);
    EXPECT_STREQ(tracked.kind, "moe");
    EXPECT_STREQ(tracked.reject_reason, "model_path_unset");
  }
  {
    ScopedEnv set_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                       mapped.path.c_str());
    EXPECT_TRUE(IsTensorRtOpSupported(op_view));
    EXPECT_EQ(DescribeTrackedTensorRtOp(op_view).reject_reason, nullptr);
  }
}

// End-to-end test of D7b FP32 router logits for both plain FULLY_CONNECTED and
// odml.rotated_linear routers: sub-BF16 router logits (16.00 vs 16.055, both
// rounding to 16.0 in BF16) select distinct top-k experts under FP32 vs BF16,
// LITERT_NVIDIA_TENSORRT_FP32_LOGITS=0 rolls back to BF16 routing, and
// multi-consumer or graph-output router logits stay BF16.
TEST(MoeExtGraphTest, Fp32RouterLogitsDiscriminatesAndRollsBack) {
  constexpr int32_t kRows = 1;
  LayerData l = MakeLayer(709, /*is_int2=*/true, /*has_q2=*/true,
                          /*has_q1=*/true);
  // Strongly opposite scales on expert 0 vs expert 2 so choosing {1, 2} (FP32)
  // vs {1, 0} (BF16 tie-break) produces a large output separation.
  l.per_expert_scale = {4.0f, 1.0f, -4.0f, 1.0f};

  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_fp32_router", file_bytes));
  ScopedEnv env_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  // Half 1.0, half 0.0: exact in BF16 and exact in asymmetric dynamic_int8
  // (rmin=0, rmax=1, scale=1/255, zp=-128 -> q in {-128, +127}).
  std::vector<float> act(l.model_dim, 0.0f);
  for (int32_t k = 0; k < l.model_dim; k += 2) {
    act[k] = 1.0f;
  }

  // Weight codes are +2 (experts 0..2) and -2 (expert 3) so the unscaled dot
  // product with `act` (32 ones) is exact +/-64.0f.
  // Scales give FP32 logits {16.000, 16.500, 16.055, -8.000}:
  //   - FP32: 16.500 > 16.055 > 16.000 -> selects experts {1, 2}.
  //   - BF16: RoundToBf16(16.055) == 16.000 ties expert 0 -> selects {1, 0}.
  const std::vector<float> router_scales = {
      16.000f / 64.0f,
      16.500f / 64.0f,
      16.055f / 64.0f,
      8.000f / 64.0f,
  };
  const std::vector<float> fp32_logits_ref = {16.000f, 16.500f, 16.055f,
                                              -8.000f};
  const std::vector<float> bf16_logits_ref = {
      ref::RoundToBf16(16.000f), ref::RoundToBf16(16.500f),
      ref::RoundToBf16(16.055f), ref::RoundToBf16(-8.000f)};
  ASSERT_EQ(bf16_logits_ref[0], bf16_logits_ref[2]);

  auto eval_expected = [&](const std::vector<float>& logits_vals) {
    std::vector<int32_t> top_idx;
    std::vector<float> top_w;
    ref::RouteFromLogits(logits_vals, kRows, l.experts, l.top_k,
                         /*renormalize=*/true, /*select_bf16_prob=*/true,
                         top_idx, top_w);
    ref::MoeRefParams rp;
    rp.rows = kRows;
    rp.top_k = l.top_k;
    rp.experts = l.experts;
    rp.model_dim = l.model_dim;
    rp.hidden_dim = l.hidden_dim;
    rp.gate_mode = 3;
    rp.weight_encoding = ref::WeightEncoding::kCenteredInt2;
    rp.hidden_rot_d = l.rot_d;
    rp.hidden_rot_q2 = l.q2.data();
    rp.hidden_rot_q1 = l.q1.data();
    return ref::EvalMoeOp(rp, act, top_idx, top_w, l.gate_w.data(),
                          l.gate_s.data(), l.up_w.data(), l.up_s.data(),
                          l.down_w.data(), l.down_s.data(),
                          l.per_expert_scale.data());
  };

  const std::vector<float> expected_fp32 = eval_expected(fp32_logits_ref);
  const std::vector<float> expected_bf16 = eval_expected(bf16_logits_ref);
  float max_abs = 0.0f;
  for (float v : expected_fp32) max_abs = std::max(max_abs, std::fabs(v));
  for (float v : expected_bf16) max_abs = std::max(max_abs, std::fabs(v));
  const float tol = std::max(0.05f, 0.05f * max_abs);
  float ref_sep = 0.0f;
  for (size_t i = 0; i < expected_fp32.size(); ++i) {
    ref_sep = std::max(ref_sep, std::fabs(expected_fp32[i] - expected_bf16[i]));
  }
  ASSERT_GT(ref_sep, 4.0f * tol);

  enum class GuardMode { kNone, kGraphOutput, kExtraConsumer };
  struct Case {
    const char* name;
    bool rotated_linear;
    bool fp32_switch;
    GuardMode guard;
    bool expect_fp32;
  };
  const std::vector<Case> cases = {
      {"plain_fc_fp32_on", false, true, GuardMode::kNone, true},
      {"plain_fc_fp32_off", false, false, GuardMode::kNone, false},
      {"rotated_linear_fp32_on", true, true, GuardMode::kNone, true},
      {"rotated_linear_fp32_off", true, false, GuardMode::kNone, false},
      {"rotated_linear_graph_output_guard", true, true, GuardMode::kGraphOutput,
       false},
      {"plain_fc_extra_consumer_guard", false, true, GuardMode::kExtraConsumer,
       false},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto make_t = [&](const std::string& name, LiteRtElementType ty,
                      std::vector<int32_t> dims) -> LiteRtTensorT& {
      auto& t = graph.EmplaceTensor();
      t.SetName(name);
      t.SetType(MakeRankedTensorType(ty, std::move(dims)));
      return t;
    };
    auto make_op =
        [&](LiteRtOpCode code, std::initializer_list<LiteRtTensorT*> ins,
            std::initializer_list<LiteRtTensorT*> outs) -> LiteRtOpT& {
      auto& o = graph.EmplaceOp();
      o.SetOpCode(code);
      for (auto* in : ins) litert::internal::AttachInput(in, o);
      for (auto* out : outs) litert::internal::AttachOutput(out, o);
      return o;
    };

    auto& x = make_t("x", kLiteRtElementTypeFloat32, {1, kRows, l.model_dim});
    graph.Inputs() = {&x};

    std::vector<std::vector<uint8_t>> owned;
    auto& logits = make_t("router_logits", kLiteRtElementTypeFloat32,
                          {1, kRows, l.experts});
    const std::vector<int64_t> zero_points(l.experts, 0);
    if (c.rotated_linear) {
      std::vector<uint8_t> w_bytes(static_cast<size_t>(l.experts) * l.model_dim,
                                   0);
      for (int32_t e = 0; e < l.experts; ++e) {
        const int8_t code = (e == 3) ? -2 : 2;
        for (int32_t k = 0; k < l.model_dim; ++k) {
          w_bytes[static_cast<size_t>(e) * l.model_dim + k] =
              static_cast<uint8_t>(code);
        }
      }
      owned.push_back(std::move(w_bytes));
      auto& rw =
          make_t("router_w", kLiteRtElementTypeInt8, {l.experts, l.model_dim});
      SetWeightsFromUnownedBuffer(
          rw.Weights(),
          litert::BufferRef<uint8_t>(owned.back().data(), owned.back().size()));
      rw.SetQarams(MakePerChannelQuantization(router_scales, zero_points,
                                              /*quantized_dimension=*/0, rw));
      auto& router_op =
          make_op(kLiteRtOpCodeShloComposite, {&x, &rw}, {&logits});
      tflite::StableHLOCompositeOptionsT comp;
      comp.name = "odml.rotated_linear";
      flexbuffers::Builder attrs;
      const auto attr_map = attrs.StartMap();
      attrs.String("act_quant", "dynamic_int8");
      attrs.EndMap(attr_map);
      attrs.Finish();
      comp.composite_attributes = attrs.GetBuffer();
      tflite::BuiltinOptions2Union opts2;
      opts2.Set(std::move(comp));
      litert::internal::SetTflOptions2(router_op, std::move(opts2));
    } else {
      std::vector<uint8_t> w_bytes(
          static_cast<size_t>(l.experts) * l.model_dim / 2, 0);
      for (int32_t e = 0; e < l.experts; ++e) {
        const int8_t code = (e == 3) ? -2 : 2;
        const uint8_t nib = static_cast<uint8_t>(code) & 0x0f;
        for (int32_t k = 0; k < l.model_dim; k += 2) {
          w_bytes[static_cast<size_t>(e) * (l.model_dim / 2) + (k / 2)] =
              static_cast<uint8_t>(nib | (nib << 4));
        }
      }
      owned.push_back(std::move(w_bytes));
      auto& rw =
          make_t("router_w", kLiteRtElementTypeInt4, {l.experts, l.model_dim});
      SetWeightsFromUnownedBuffer(
          rw.Weights(),
          litert::BufferRef<uint8_t>(owned.back().data(), owned.back().size()));
      rw.SetQarams(MakePerChannelQuantization(router_scales, zero_points,
                                              /*quantized_dimension=*/0, rw));
      auto& fc_op =
          make_op(kLiteRtOpCodeTflFullyConnected, {&x, &rw}, {&logits});
      tflite::FullyConnectedOptionsT fc_opts;
      fc_opts.keep_num_dims = true;
      tflite::BuiltinOptionsUnion u;
      u.Set(std::move(fc_opts));
      litert::internal::SetTflOptions(fc_op, std::move(u));
    }

    auto& probs =
        make_t("probs", kLiteRtElementTypeFloat32, {1, kRows, l.experts});
    auto& sm = make_op(kLiteRtOpCodeTflSoftmax, {&logits}, {&probs});
    {
      tflite::SoftmaxOptionsT opts;
      opts.beta = 1.0f;
      tflite::BuiltinOptionsUnion u;
      u.Set(std::move(opts));
      litert::internal::SetTflOptions(sm, std::move(u));
    }
    const int32_t k_val = l.top_k;
    auto& k_t = make_t("k", kLiteRtElementTypeInt32, {});
    SetWeightsFromUnownedBuffer(
        k_t.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&k_val),
                                   sizeof(k_val)));
    auto& top_vals =
        make_t("top_vals", kLiteRtElementTypeFloat32, {1, kRows, l.top_k});
    auto& top_idx_t =
        make_t("top_idx", kLiteRtElementTypeInt32, {1, kRows, l.top_k});
    auto& topk = make_op(kLiteRtOpCodeTflTopkV2, {&probs, &k_t},
                         {&top_vals, &top_idx_t});
    {
      tflite::BuiltinOptionsUnion u;
      u.Set(tflite::TopKV2OptionsT{});
      litert::internal::SetTflOptions(topk, std::move(u));
    }
    const int32_t sum_axis = 2;
    auto& axis_t = make_t("axis", kLiteRtElementTypeInt32, {1});
    SetWeightsFromUnownedBuffer(
        axis_t.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&sum_axis),
                                   sizeof(sum_axis)));
    auto& total = make_t("total", kLiteRtElementTypeFloat32, {1, kRows, 1});
    auto& sum = make_op(kLiteRtOpCodeTflSum, {&top_vals, &axis_t}, {&total});
    {
      tflite::ReducerOptionsT opts;
      opts.keep_dims = true;
      tflite::BuiltinOptionsUnion u;
      u.Set(std::move(opts));
      litert::internal::SetTflOptions(sum, std::move(u));
    }
    auto& top_w_t =
        make_t("top_w", kLiteRtElementTypeFloat32, {1, kRows, l.top_k});
    auto& div = make_op(kLiteRtOpCodeTflDiv, {&top_vals, &total}, {&top_w_t});
    {
      tflite::BuiltinOptionsUnion u;
      u.Set(tflite::DivOptionsT{});
      litert::internal::SetTflOptions(div, std::move(u));
    }

    auto& out = AddMoeLayerToSubgraph(graph, mapped, l, "fp32r", x, top_w_t,
                                      top_idx_t, kRows, &owned);
    if (c.guard == GuardMode::kGraphOutput) {
      graph.Outputs() = {&out, &logits};
    } else if (c.guard == GuardMode::kExtraConsumer) {
      auto& aux = make_t("aux_logits", kLiteRtElementTypeFloat32,
                         {1, kRows, l.experts});
      make_op(kLiteRtOpCodeTflAbs, {&logits}, {&aux});
      graph.Outputs() = {&out, &aux};
    } else {
      graph.Outputs() = {&out};
    }

    constexpr size_t kGranule = 4096;
    auto store = TensorRtWeightStoreBuilder::Create(mapped.path, kGranule,
                                                    /*segment_bytes=*/kGranule);
    ASSERT_TRUE(store.HasValue()) << store.Error().Message();
    ScopedEnv env_fc("LITERT_NVIDIA_TENSORRT_PREDEQUANTIZE_FC_WEIGHTS",
                     "cuda_gemv");
    ScopedEnv env_grp("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_GROUPS", "1");
    ScopedEnv env_fp32("LITERT_NVIDIA_TENSORRT_FP32_LOGITS",
                       c.fp32_switch ? "1" : "0");
    auto built = BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), &graph), {},
        store->get());
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();

    SetMoeArenaLoadingEnabled(true);
    TensorRtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(
        nvinfer1::createInferRuntime(logger));
    ASSERT_NE(runtime, nullptr);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(built->engine.data(),
                                       built->engine.size()));
    ASSERT_NE(engine, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine->createEngineInspector());
    ASSERT_NE(inspector, nullptr);
    const std::string layers = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kONELINE);
    EXPECT_NE(layers.find("cuda_moe_"), std::string::npos) << layers;
    EXPECT_FALSE(ContainsIgnoreCase(layers, "topk")) << layers;
    if (c.rotated_linear) {
      EXPECT_NE(layers.find("LiteRtNvidiaRotatedLinearGroup"),
                std::string::npos)
          << layers;
    } else {
      EXPECT_NE(layers.find("cuda_subbyte_gemv_"), std::string::npos) << layers;
    }

    std::unique_ptr<nvinfer1::IExecutionContext> ctx(
        engine->createExecutionContext());
    ASSERT_NE(ctx, nullptr);
    void* d_x = nullptr;
    void* d_out = nullptr;
    void* d_extra = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, act.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, act.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x, act.data(), act.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(built->input_names.size(), 1u);
    ASSERT_TRUE(ctx->setTensorAddress(built->input_names[0].c_str(), d_x));
    ASSERT_TRUE(ctx->setTensorAddress(built->output_names[0].c_str(), d_out));
    if (built->output_names.size() == 2u) {
      ASSERT_EQ(cudaMalloc(&d_extra, static_cast<size_t>(kRows) * l.experts *
                                         sizeof(float)),
                cudaSuccess);
      ASSERT_TRUE(
          ctx->setTensorAddress(built->output_names[1].c_str(), d_extra));
    }
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_TRUE(ctx->enqueueV3(stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> got(act.size());
    ASSERT_EQ(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    if (d_extra != nullptr) EXPECT_EQ(cudaFree(d_extra), cudaSuccess);
    EXPECT_EQ(cudaFree(d_out), cudaSuccess);
    EXPECT_EQ(cudaFree(d_x), cudaSuccess);

    const std::vector<float>& expected =
        c.expect_fp32 ? expected_fp32 : expected_bf16;
    const std::vector<float>& opposite =
        c.expect_fp32 ? expected_bf16 : expected_fp32;
    float max_err = 0.0f;
    float max_diff_opposite = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
      max_err = std::max(max_err, std::fabs(got[i] - expected[i]));
      max_diff_opposite =
          std::max(max_diff_opposite, std::fabs(got[i] - opposite[i]));
    }
    EXPECT_LT(max_err, tol);
    EXPECT_GT(max_diff_opposite, 2.0f * tol);
  }
}

#else

TEST(MoeExtGraphSwitchesOffTest, SwitchesDeclineExtensionsWithTokens) {
  LayerData l_int4 = MakeLayer(601, /*is_int2=*/false, false, false);
  LayerData l_cint2 = MakeLayer(602, /*is_int2=*/true, false, false);
  LayerData l_rot = MakeLayer(603, /*is_int2=*/false, true, false);
  LayerData l_int8 = MakeLayerWithEncoding(604, kMoeWeightsInt8, false, false);
  std::vector<uint8_t> file_bytes;
  AppendLayerToFile(&l_int4, &file_bytes);
  AppendLayerToFile(&l_cint2, &file_bytes);
  AppendLayerToFile(&l_rot, &file_bytes);
  AppendLayerToFile(&l_int8, &file_bytes);
  MappedModelFile mapped;
  ASSERT_TRUE(mapped.Create("moe_ext_off", file_bytes));
  ScopedEnv set_path("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     mapped.path.c_str());

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& x = graph.EmplaceTensor();
  x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 64}));
  auto& tw = graph.EmplaceTensor();
  tw.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 2}));
  auto& ti = graph.EmplaceTensor();
  ti.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {1, 1, 2}));
  std::vector<std::vector<uint8_t>> owned;

  LiteRtOpT* op_int4 = nullptr;
  LiteRtOpT* op_cint2 = nullptr;
  LiteRtOpT* op_rot = nullptr;
  LiteRtOpT* op_int8 = nullptr;
  AddMoeLayerToSubgraph(graph, mapped, l_int4, "i4", x, tw, ti, 1, &owned,
                        &op_int4);
  AddMoeLayerToSubgraph(graph, mapped, l_cint2, "c2", x, tw, ti, 1, &owned,
                        &op_cint2);
  AddMoeLayerToSubgraph(graph, mapped, l_rot, "rot", x, tw, ti, 1, &owned,
                        &op_rot);
  AddMoeLayerToSubgraph(graph, mapped, l_int8, "i8", x, tw, ti, 1, &owned,
                        &op_int8);

  const litert::compiler::Op v_int4(LrtGetCompilerContext(), op_int4);
  const litert::compiler::Op v_cint2(LrtGetCompilerContext(), op_cint2);
  const litert::compiler::Op v_rot(LrtGetCompilerContext(), op_rot);
  const litert::compiler::Op v_int8(LrtGetCompilerContext(), op_int8);
  EXPECT_TRUE(IsTensorRtOpSupported(v_int4));
  EXPECT_EQ(DescribeTrackedTensorRtOp(v_int4).reject_reason, nullptr);
  EXPECT_FALSE(IsTensorRtOpSupported(v_cint2));
  EXPECT_STREQ(DescribeTrackedTensorRtOp(v_cint2).reject_reason,
               "switch_off_cint2");
  EXPECT_FALSE(IsTensorRtOpSupported(v_rot));
  EXPECT_STREQ(DescribeTrackedTensorRtOp(v_rot).reject_reason,
               "switch_off_hidden_rotation");
  EXPECT_FALSE(IsTensorRtOpSupported(v_int8));
  EXPECT_STREQ(DescribeTrackedTensorRtOp(v_int8).reject_reason,
               "switch_off_int8");
}

#endif  // MOE_EXT_SWITCHES_OFF

}  // namespace
}  // namespace litert::nvidia
