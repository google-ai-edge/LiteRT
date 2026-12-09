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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "litert/vendors/nvidia/compiler/moe_sbr_encoding.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_sbr_reference.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::moe_sbr_reference;

struct CudaFree {
  void operator()(void* p) const { cudaFree(p); }
};
using DeviceBytes = std::unique_ptr<void, CudaFree>;

DeviceBytes ToDevice(const void* data, size_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  if (data != nullptr) {
    EXPECT_EQ(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice), cudaSuccess);
  }
  return DeviceBytes(p);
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

std::vector<float> MakeIdentity(int32_t n) {
  std::vector<float> mat(static_cast<size_t>(n) * n, 0.0f);
  for (int32_t i = 0; i < n; ++i) mat[static_cast<size_t>(i) * n + i] = 1.0f;
  return mat;
}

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

struct SyntheticExperts {
  int32_t experts = 4;
  int32_t top_k = 2;
  int32_t model_dim = 64;
  int32_t hidden_dim = 128;
  int32_t gate = 3;  // SiLU
  bool per_row_scales = true;
  std::vector<uint8_t> gate_w2, up_w2, down_w2;
  std::vector<float> gate_s, up_s, down_s;
};

SyntheticExperts MakeExperts(uint32_t seed, bool per_row_scales = true) {
  SyntheticExperts e;
  e.per_row_scales = per_row_scales;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.05f, 0.25f);

  const size_t gate_rows = static_cast<size_t>(e.hidden_dim) * e.experts;
  const size_t down_rows = static_cast<size_t>(e.model_dim) * e.experts;
  e.gate_w2.resize(gate_rows * e.model_dim / 4);
  e.up_w2.resize(gate_rows * e.model_dim / 4);
  e.down_w2.resize(down_rows * e.hidden_dim / 4);
  for (uint8_t& b : e.gate_w2) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : e.up_w2) b = static_cast<uint8_t>(byte_dist(rng));
  for (uint8_t& b : e.down_w2) b = static_cast<uint8_t>(byte_dist(rng));

  const size_t model_s_cols = per_row_scales ? 1 : e.model_dim / 32;
  const size_t hidden_s_cols = per_row_scales ? 1 : e.hidden_dim / 32;
  e.gate_s.resize(gate_rows * model_s_cols);
  e.up_s.resize(gate_rows * model_s_cols);
  e.down_s.resize(down_rows * hidden_s_cols);
  for (float& s : e.gate_s) s = scale_dist(rng);
  for (float& s : e.up_s) s = scale_dist(rng);
  for (float& s : e.down_s) s = scale_dist(rng);
  return e;
}

MoeExpertSource WriteExpertFile(
    const std::string& path, const std::vector<uint8_t>& gate_w,
    const std::vector<uint8_t>& up_w, const std::vector<uint8_t>& down_w,
    const std::vector<float>& gate_s, const std::vector<float>& up_s,
    const std::vector<float>& down_s, int32_t weight_encoding) {
  MoeExpertSource src;
  src.model_path = path;
  src.scale_type = 0;  // FP32
  src.weight_encoding = weight_encoding;

  std::FILE* f = std::fopen(path.c_str(), "wb");
  EXPECT_NE(f, nullptr);
  uint64_t off = 0;
  auto write_piece = [&](int idx, const void* data, size_t bytes) {
    const uint8_t pad[19] = {};
    EXPECT_EQ(std::fwrite(pad, 1, sizeof(pad), f), sizeof(pad));
    off += sizeof(pad);
    src.offsets[idx] = off;
    src.sizes[idx] = bytes;
    EXPECT_EQ(std::fwrite(data, 1, bytes, f), bytes);
    off += bytes;
  };
  write_piece(0, gate_w.data(), gate_w.size());
  write_piece(1, up_w.data(), up_w.size());
  write_piece(2, down_w.data(), down_w.size());
  write_piece(3, gate_s.data(), gate_s.size() * sizeof(float));
  write_piece(4, up_s.data(), up_s.size() * sizeof(float));
  write_piece(5, down_s.data(), down_s.size() * sizeof(float));
  std::fclose(f);
  src.model_size = off;
  return src;
}

std::vector<uint8_t> ReadArenaPiece(const void* ptr, size_t bytes,
                                    bool on_device) {
  std::vector<uint8_t> out(bytes);
  if (on_device) {
    EXPECT_EQ(cudaMemcpy(out.data(), ptr, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
  } else {
    std::memcpy(out.data(), ptr, bytes);
  }
  return out;
}

uint64_t Fnv1a(const std::vector<uint8_t>& data) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (uint8_t b : data) {
    h ^= b;
    h *= 0x100000001b3ull;
  }
  return h;
}

uint64_t ArenaPiecesChecksum(const LiteRtNvidiaMoeArena& a, bool on_device,
                             int32_t experts, int32_t model_dim,
                             int32_t hidden_dim) {
  const size_t gate_rows = static_cast<size_t>(hidden_dim) * experts;
  const size_t down_rows = static_cast<size_t>(model_dim) * experts;
  uint64_t h = 0;
  h ^= Fnv1a(ReadArenaPiece(a.gate, gate_rows * model_dim / 2, on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.up, gate_rows * model_dim / 2, on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.down, down_rows * hidden_dim / 2, on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.gate_scales, gate_rows * (model_dim / 32),
                           on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(
          ReadArenaPiece(a.up_scales, gate_rows * (model_dim / 32), on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.down_scales, down_rows * (hidden_dim / 32),
                           on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.gate_scale_max, gate_rows * 2, on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.up_scale_max, gate_rows * 2, on_device));
  h = h * 0x100000001b3ull ^
      Fnv1a(ReadArenaPiece(a.down_scale_max, down_rows * 2, on_device));
  return h;
}

std::vector<uint16_t> RunPlainPlugin(
    nvinfer1::IPluginV3* plugin, int32_t rows, int32_t model_dim, int32_t top_k,
    int32_t experts, int32_t hidden_dim, const std::vector<uint16_t>& x_bf16,
    const std::vector<float>& top_w, const std::vector<int32_t>& top_idx,
    const std::vector<float>& per_expert_scale, int32_t rot_d = 0,
    const std::vector<float>* q2 = nullptr,
    const std::vector<float>* q1 = nullptr) {
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> attached(rt->attachToContext(nullptr));
  EXPECT_NE(attached, nullptr);
  auto* art = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      attached->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));

  const int num_in = 4 + (q2 != nullptr ? 1 : 0) + (q1 != nullptr ? 1 : 0);
  std::vector<nvinfer1::DynamicPluginTensorDesc> dyn_in(num_in);
  dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, model_dim};
  dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
  dyn_in[0].max = dyn_in[0].desc.dims;
  dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, top_k};
  dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
  dyn_in[1].max = dyn_in[1].desc.dims;
  dyn_in[2].desc.dims = nvinfer1::Dims3{1, rows, top_k};
  dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
  dyn_in[2].max = dyn_in[2].desc.dims;
  dyn_in[3].desc.dims = nvinfer1::Dims{1, {experts}};
  dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
  dyn_in[3].max = dyn_in[3].desc.dims;
  if (q2 != nullptr) {
    dyn_in[4].desc.dims = nvinfer1::Dims2{rot_d, rot_d};
    dyn_in[4].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[4].max = dyn_in[4].desc.dims;
  }
  if (q1 != nullptr) {
    const int32_t m = hidden_dim / rot_d;
    dyn_in[5].desc.dims = nvinfer1::Dims2{m, m};
    dyn_in[5].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[5].max = dyn_in[5].desc.dims;
  }
  nvinfer1::DynamicPluginTensorDesc dyn_out{};
  dyn_out.desc = dyn_in[0].desc;
  dyn_out.max = dyn_in[0].max;
  EXPECT_EQ(build->configurePlugin(dyn_in.data(), num_in, &dyn_out, 1), 0);

  std::vector<nvinfer1::PluginTensorDesc> descs(num_in);
  for (int i = 0; i < num_in; ++i) descs[i] = dyn_in[i].desc;
  EXPECT_EQ(art->onShapeChange(descs.data(), num_in, &dyn_out.desc, 1), 0);

  const size_t ws_bytes =
      build->getWorkspaceSize(dyn_in.data(), num_in, &dyn_out, 1);
  EXPECT_GT(ws_bytes, 0u);

  auto d_x = ToDevice(x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
  auto d_w = ToDevice(top_w.data(), top_w.size() * sizeof(float));
  auto d_i = ToDevice(top_idx.data(), top_idx.size() * sizeof(int32_t));
  auto d_pes = ToDevice(per_expert_scale.data(),
                        per_expert_scale.size() * sizeof(float));
  DeviceBytes d_q2 = q2 != nullptr
                         ? ToDevice(q2->data(), q2->size() * sizeof(float))
                         : nullptr;
  DeviceBytes d_q1 = q1 != nullptr
                         ? ToDevice(q1->data(), q1->size() * sizeof(float))
                         : nullptr;
  auto d_ws = ToDevice(nullptr, ws_bytes);
  auto d_out = ToDevice(nullptr, x_bf16.size() * sizeof(uint16_t));

  std::vector<const void*> ptrs = {d_x.get(), d_w.get(), d_i.get(),
                                   d_pes.get()};
  if (q2 != nullptr) ptrs.push_back(d_q2.get());
  if (q1 != nullptr) ptrs.push_back(d_q1.get());
  void* outs[1] = {d_out.get()};

  EXPECT_EQ(art->enqueue(descs.data(), &dyn_out.desc, ptrs.data(), outs,
                         d_ws.get(), nullptr),
            0);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> out(x_bf16.size());
  EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

std::vector<uint16_t> RunLogitsPlugin(
    nvinfer1::IPluginV3* plugin, int32_t rows, int32_t model_dim,
    int32_t experts, int32_t hidden_dim, const std::vector<uint16_t>& x_bf16,
    const std::vector<uint16_t>& logits_bf16,
    const std::vector<float>& per_expert_scale, int32_t rot_d = 0,
    const std::vector<float>* q2 = nullptr,
    const std::vector<float>* q1 = nullptr) {
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> attached(rt->attachToContext(nullptr));
  EXPECT_NE(attached, nullptr);
  auto* art = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      attached->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));

  const int num_in = 3 + (q2 != nullptr ? 1 : 0) + (q1 != nullptr ? 1 : 0);
  std::vector<nvinfer1::DynamicPluginTensorDesc> dyn_in(num_in);
  dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, model_dim};
  dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
  dyn_in[0].max = dyn_in[0].desc.dims;
  dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, experts};
  dyn_in[1].desc.type = nvinfer1::DataType::kBF16;
  dyn_in[1].max = dyn_in[1].desc.dims;
  dyn_in[2].desc.dims = nvinfer1::Dims{1, {experts}};
  dyn_in[2].desc.type = nvinfer1::DataType::kFLOAT;
  dyn_in[2].max = dyn_in[2].desc.dims;
  if (q2 != nullptr) {
    dyn_in[3].desc.dims = nvinfer1::Dims2{rot_d, rot_d};
    dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[3].max = dyn_in[3].desc.dims;
  }
  if (q1 != nullptr) {
    const int32_t m = hidden_dim / rot_d;
    dyn_in[4].desc.dims = nvinfer1::Dims2{m, m};
    dyn_in[4].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[4].max = dyn_in[4].desc.dims;
  }
  nvinfer1::DynamicPluginTensorDesc dyn_out{};
  dyn_out.desc = dyn_in[0].desc;
  dyn_out.max = dyn_in[0].max;
  EXPECT_EQ(build->configurePlugin(dyn_in.data(), num_in, &dyn_out, 1), 0);

  std::vector<nvinfer1::PluginTensorDesc> descs(num_in);
  for (int i = 0; i < num_in; ++i) descs[i] = dyn_in[i].desc;
  EXPECT_EQ(art->onShapeChange(descs.data(), num_in, &dyn_out.desc, 1), 0);

  const size_t ws_bytes =
      build->getWorkspaceSize(dyn_in.data(), num_in, &dyn_out, 1);
  EXPECT_GT(ws_bytes, 0u);

  auto d_x = ToDevice(x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
  auto d_l =
      ToDevice(logits_bf16.data(), logits_bf16.size() * sizeof(uint16_t));
  auto d_pes = ToDevice(per_expert_scale.data(),
                        per_expert_scale.size() * sizeof(float));
  DeviceBytes d_q2 = q2 != nullptr
                         ? ToDevice(q2->data(), q2->size() * sizeof(float))
                         : nullptr;
  DeviceBytes d_q1 = q1 != nullptr
                         ? ToDevice(q1->data(), q1->size() * sizeof(float))
                         : nullptr;
  auto d_ws = ToDevice(nullptr, ws_bytes);
  auto d_out = ToDevice(nullptr, x_bf16.size() * sizeof(uint16_t));

  std::vector<const void*> ptrs = {d_x.get(), d_l.get(), d_pes.get()};
  if (q2 != nullptr) ptrs.push_back(d_q2.get());
  if (q1 != nullptr) ptrs.push_back(d_q1.get());
  void* outs[1] = {d_out.get()};

  EXPECT_EQ(art->enqueue(descs.data(), &dyn_out.desc, ptrs.data(), outs,
                         d_ws.get(), nullptr),
            0);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> out(x_bf16.size());
  EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

TEST(MoeSbrPluginTest, CenteredAndSymmetricInt2BitIdenticalToEquivalentInt4) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  for (bool centered : {true, false}) {
    const SyntheticExperts e = MakeExperts(centered ? 101 : 202,
                                           /*per_row_scales=*/true);
    const std::vector<uint8_t> gate_w4 =
        ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), centered);
    const std::vector<uint8_t> up_w4 =
        ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), centered);
    const std::vector<uint8_t> down_w4 =
        ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), centered);
    std::vector<float> gate_s4 = e.gate_s;
    std::vector<float> up_s4 = e.up_s;
    std::vector<float> down_s4 = e.down_s;
    if (centered) {
      MoeHalveScales(gate_s4.data(), gate_s4.size());
      MoeHalveScales(up_s4.data(), up_s4.size());
      MoeHalveScales(down_s4.data(), down_s4.size());
    }

    const int32_t int2_enc =
        centered ? kMoeWeightsCenteredInt2 : kMoeWeightsInt2;
    const std::vector<float> per_expert_scale = {1.0f, 0.75f, 1.25f, 0.5f};

    for (const char* placement : {"device", "host"}) {
      for (const char* expert_major : {"1", "0"}) {
        ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", placement);
        ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", expert_major);

        const std::string tag = std::string(centered ? "cen_" : "sym_") +
                                placement + "_em" + expert_major;
        const std::string path_i2 =
            ::testing::TempDir() + "/moe_sbr_i2_" + tag + ".bin";
        const std::string path_i4 =
            ::testing::TempDir() + "/moe_sbr_i4_" + tag + ".bin";

        const MoeExpertSource src_i2 =
            WriteExpertFile(path_i2, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                            e.up_s, e.down_s, int2_enc);
        const MoeExpertSource src_i4 =
            WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, gate_s4, up_s4,
                            down_s4, kMoeWeightsInt4);

        // Verify loaded arenas have identical checksums and placement.
        LiteRtNvidiaMoeArena arena_i2{}, arena_i4{};
        bool dev_i2 = false, dev_i4 = false;
        ASSERT_TRUE(LoadMoeArena(src_i2, e.experts, e.model_dim, e.hidden_dim,
                                 &arena_i2, &dev_i2));
        ASSERT_TRUE(LoadMoeArena(src_i4, e.experts, e.model_dim, e.hidden_dim,
                                 &arena_i4, &dev_i4));
        EXPECT_EQ(dev_i2, std::strcmp(placement, "device") == 0);
        EXPECT_EQ(dev_i4, dev_i2);
        EXPECT_EQ(ArenaPiecesChecksum(arena_i2, dev_i2, e.experts, e.model_dim,
                                      e.hidden_dim),
                  ArenaPiecesChecksum(arena_i4, dev_i4, e.experts, e.model_dim,
                                      e.hidden_dim))
            << tag;

        std::unique_ptr<nvinfer1::IPluginV3> p_i2(CreateMoePlugin(
            e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2));
        std::unique_ptr<nvinfer1::IPluginV3> p_i4(CreateMoePlugin(
            e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i4));
        ASSERT_NE(p_i2, nullptr);
        ASSERT_NE(p_i4, nullptr);

        for (int32_t rows : {1, 4, 128}) {
          const LiteRtNvidiaMoeShape shape = {
              rows, e.top_k, e.experts, e.model_dim, e.hidden_dim, e.gate};
          ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));

          std::mt19937 rng(500 + rows);
          std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
          std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * e.model_dim);
          for (uint16_t& v : x_bf16) v = ref::FloatToBf16Bits(dist(rng));
          std::vector<int32_t> top_idx(static_cast<size_t>(rows) * e.top_k);
          std::vector<float> top_w(static_cast<size_t>(rows) * e.top_k);
          for (int32_t r = 0; r < rows; ++r) {
            top_idx[r * e.top_k + 0] = r % e.experts;
            top_idx[r * e.top_k + 1] = (r + 1) % e.experts;
            top_w[r * e.top_k + 0] = 0.6f;
            top_w[r * e.top_k + 1] = 0.4f;
          }

          const std::vector<uint16_t> out_i2 = RunPlainPlugin(
              p_i2.get(), rows, e.model_dim, e.top_k, e.experts, e.hidden_dim,
              x_bf16, top_w, top_idx, per_expert_scale);
          const std::vector<uint16_t> out_i4 = RunPlainPlugin(
              p_i4.get(), rows, e.model_dim, e.top_k, e.experts, e.hidden_dim,
              x_bf16, top_w, top_idx, per_expert_scale);
          EXPECT_EQ(out_i2, out_i4) << tag << " rows=" << rows;
        }
      }
    }
  }
}

TEST(MoeSbrPluginTest, HiddenRotationIdentityAndNonSymmetricOrthogonal) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  const SyntheticExperts e = MakeExperts(777, /*per_row_scales=*/true);
  const std::vector<uint8_t> gate_w4 =
      ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), true);
  const std::vector<uint8_t> up_w4 =
      ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), true);
  const std::vector<uint8_t> down_w4 =
      ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), true);
  std::vector<float> gate_s4 = e.gate_s;
  std::vector<float> up_s4 = e.up_s;
  std::vector<float> down_s4 = e.down_s;
  MoeHalveScales(gate_s4.data(), gate_s4.size());
  MoeHalveScales(up_s4.data(), up_s4.size());
  MoeHalveScales(down_s4.data(), down_s4.size());

  const std::string path_i2 = ::testing::TempDir() + "/moe_sbr_rot_i2.bin";
  const std::string path_i4 = ::testing::TempDir() + "/moe_sbr_rot_i4.bin";
  const MoeExpertSource base_i2 =
      WriteExpertFile(path_i2, e.gate_w2, e.up_w2, e.down_w2, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource base_i4 =
      WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, gate_s4, up_s4, down_s4,
                      kMoeWeightsInt4);

  constexpr int32_t kD = 32;
  const int32_t kM = e.hidden_dim / kD;  // 4
  const std::vector<float> id_q2 = MakeIdentity(kD);
  const std::vector<float> id_q1 = MakeIdentity(kM);
  const std::vector<float> rot_q2 = MakeOrthogonal(kD, 901);
  const std::vector<float> rot_q1 = MakeOrthogonal(kM, 902);
  ExpectNonSymmetric(rot_q2, kD);
  ExpectNonSymmetric(rot_q1, kM);
  const std::vector<float> rot_q2_t = TransposeMatrix(rot_q2, kD);
  const std::vector<float> rot_q1_t = TransposeMatrix(rot_q1, kM);
  const std::vector<float> per_expert_scale = {1.0f, 0.8f, 1.15f, 0.6f};

  for (int32_t rows : {1, 4, 8, 128}) {
    const LiteRtNvidiaMoeShape shape = {rows,        e.top_k,      e.experts,
                                        e.model_dim, e.hidden_dim, e.gate};
    ASSERT_TRUE(LiteRtNvidiaMoeSupports(&shape));

    std::mt19937 rng(1200 + rows);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * e.model_dim);
    std::vector<float> x_f32(x_bf16.size());
    for (size_t i = 0; i < x_bf16.size(); ++i) {
      x_bf16[i] = ref::FloatToBf16Bits(dist(rng));
      x_f32[i] = ref::Bf16BitsToFloat(x_bf16[i]);
    }
    std::vector<uint16_t> logits_bf16(static_cast<size_t>(rows) * e.experts);
    std::vector<float> logits_f32(logits_bf16.size());
    for (size_t i = 0; i < logits_bf16.size(); ++i) {
      logits_bf16[i] = ref::FloatToBf16Bits(dist(rng) * 2.0f);
      logits_f32[i] = ref::Bf16BitsToFloat(logits_bf16[i]);
    }
    std::vector<int32_t> top_idx;
    std::vector<float> top_w;
    ref::RouteFromLogits(logits_f32, rows, e.experts, e.top_k,
                         /*renormalize=*/true, /*select_bf16_prob=*/false,
                         top_idx, top_w);

    for (bool use_int2 : {false, true}) {
      const MoeExpertSource& base_src = use_int2 ? base_i2 : base_i4;

      // Identity rotation == unrotated bit-for-bit (plain form).
      MoeExpertSource id_src = base_src;
      id_src.hidden_rot_d = kD;
      id_src.hidden_rot_q1 = 1;
      std::unique_ptr<nvinfer1::IPluginV3> p_unrot(CreateMoePlugin(
          e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, base_src));
      std::unique_ptr<nvinfer1::IPluginV3> p_id(CreateMoePlugin(
          e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, id_src));
      ASSERT_NE(p_unrot, nullptr);
      ASSERT_NE(p_id, nullptr);
      EXPECT_EQ(RunPlainPlugin(p_id.get(), rows, e.model_dim, e.top_k,
                               e.experts, e.hidden_dim, x_bf16, top_w, top_idx,
                               per_expert_scale, kD, &id_q2, &id_q1),
                RunPlainPlugin(p_unrot.get(), rows, e.model_dim, e.top_k,
                               e.experts, e.hidden_dim, x_bf16, top_w, top_idx,
                               per_expert_scale));

      // Non-symmetric orthogonal rotation: q2-only and q2+q1, plain and
      // logits-routed, against host reference + transpose controls.
      for (bool with_q1 : {false, true}) {
        MoeExpertSource rot_src = base_src;
        rot_src.hidden_rot_d = kD;
        rot_src.hidden_rot_q1 = with_q1 ? 1 : 0;

        ref::MoeRefParams rp;
        rp.rows = rows;
        rp.top_k = e.top_k;
        rp.experts = e.experts;
        rp.model_dim = e.model_dim;
        rp.hidden_dim = e.hidden_dim;
        rp.gate_mode = e.gate;
        rp.weight_encoding = ref::WeightEncoding::kCenteredInt2;
        rp.gate_scale_cols = 1;
        rp.up_scale_cols = 1;
        rp.down_scale_cols = 1;
        rp.hidden_rot_d = kD;
        rp.hidden_rot_q2 = rot_q2.data();
        rp.hidden_rot_q1 = with_q1 ? rot_q1.data() : nullptr;

        const std::vector<float> expected = ref::EvalMoeOp(
            rp, x_f32, top_idx, top_w, e.gate_w2.data(), e.gate_s.data(),
            e.up_w2.data(), e.up_s.data(), e.down_w2.data(), e.down_s.data(),
            per_expert_scale.data());
        ref::MoeRefParams rp_q2_t = rp;
        rp_q2_t.hidden_rot_q2 = rot_q2_t.data();
        const std::vector<float> expected_q2_t = ref::EvalMoeOp(
            rp_q2_t, x_f32, top_idx, top_w, e.gate_w2.data(), e.gate_s.data(),
            e.up_w2.data(), e.up_s.data(), e.down_w2.data(), e.down_s.data(),
            per_expert_scale.data());
        std::vector<float> expected_q1_t;
        if (with_q1) {
          ref::MoeRefParams rp_q1_t = rp;
          rp_q1_t.hidden_rot_q1 = rot_q1_t.data();
          expected_q1_t = ref::EvalMoeOp(
              rp_q1_t, x_f32, top_idx, top_w, e.gate_w2.data(), e.gate_s.data(),
              e.up_w2.data(), e.up_s.data(), e.down_w2.data(), e.down_s.data(),
              per_expert_scale.data());
        }

        float max_abs = 0.0f;
        for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
        const float tol = std::max(0.05f, 0.05f * max_abs);

        for (bool logits_routed : {false, true}) {
          std::unique_ptr<nvinfer1::IPluginV3> p(CreateMoePlugin(
              e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, rot_src,
              /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
              /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
              /*slot_rows=*/false, logits_routed));
          ASSERT_NE(p, nullptr);
          const std::vector<uint16_t> got =
              logits_routed
                  ? RunLogitsPlugin(p.get(), rows, e.model_dim, e.experts,
                                    e.hidden_dim, x_bf16, logits_bf16,
                                    per_expert_scale, kD, &rot_q2,
                                    with_q1 ? &rot_q1 : nullptr)
                  : RunPlainPlugin(p.get(), rows, e.model_dim, e.top_k,
                                   e.experts, e.hidden_dim, x_bf16, top_w,
                                   top_idx, per_expert_scale, kD, &rot_q2,
                                   with_q1 ? &rot_q1 : nullptr);

          float max_diff_q2_t = 0.0f;
          float max_diff_q1_t = 0.0f;
          for (size_t i = 0; i < expected.size(); ++i) {
            const float v = ref::Bf16BitsToFloat(got[i]);
            EXPECT_NEAR(v, expected[i], tol)
                << "rows=" << rows << " int2=" << use_int2 << " q1=" << with_q1
                << " logits=" << logits_routed << " idx=" << i;
            max_diff_q2_t =
                std::max(max_diff_q2_t, std::fabs(v - expected_q2_t[i]));
            if (with_q1) {
              max_diff_q1_t =
                  std::max(max_diff_q1_t, std::fabs(v - expected_q1_t[i]));
            }
          }
          EXPECT_GT(max_diff_q2_t, tol);
          if (with_q1) EXPECT_GT(max_diff_q1_t, tol);
        }
      }
    }
  }
}

TEST(MoeSbrPluginTest, SerializationInvariantsAndCreatorRoundTrip) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  const SyntheticExperts e = MakeExperts(321, /*per_row_scales=*/true);
  const std::vector<uint8_t> gate_w4 =
      ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), true);
  const std::vector<uint8_t> up_w4 =
      ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), true);
  const std::vector<uint8_t> down_w4 =
      ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), true);
  const std::string path_i4 = ::testing::TempDir() + "/moe_sbr_ser_i4.bin";
  const std::string path_i2 = ::testing::TempDir() + "/moe_sbr_ser_i2.bin";
  const MoeExpertSource src_i4 =
      WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsInt4);
  MoeExpertSource src_i2_rot =
      WriteExpertFile(path_i2, e.gate_w2, e.up_w2, e.down_w2, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsCenteredInt2);
  src_i2_rot.hidden_rot_d = 32;
  src_i2_rot.hidden_rot_q1 = 1;

  auto fields_of = [](nvinfer1::IPluginV3* p) {
    auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
    return rt->getFieldsToSerialize();
  };

  // Plain INT4 without extensions: exact 20 base fields (Invariant I-2).
  {
    std::unique_ptr<nvinfer1::IPluginV3> p(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i4));
    ASSERT_NE(p, nullptr);
    const auto* fc = fields_of(p.get());
    ASSERT_EQ(fc->nbFields, 20);
    for (int i = 0; i < fc->nbFields; ++i) {
      EXPECT_STRNE(fc->fields[i].name, "weight_encoding");
      EXPECT_STRNE(fc->fields[i].name, "hidden_rot_d");
      EXPECT_STRNE(fc->fields[i].name, "hidden_rot_q1");
    }
  }

  // Logits-routed INT4 without extensions: exact 24 fields (Invariant I-2).
  {
    std::unique_ptr<nvinfer1::IPluginV3> p(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i4,
        /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false,
        /*logits_routed=*/true));
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(fields_of(p.get())->nbFields, 24);
  }

  // Centered INT2 + q2 + q1 + logits_routed: 27 fields, round-trips cleanly.
  {
    std::unique_ptr<nvinfer1::IPluginV3> orig(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2_rot,
        /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false,
        /*logits_routed=*/true));
    ASSERT_NE(orig, nullptr);
    const auto* fc = fields_of(orig.get());
    ASSERT_EQ(fc->nbFields, 27);

    auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
        getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
    ASSERT_NE(creator, nullptr);
    std::unique_ptr<nvinfer1::IPluginV3> restored(
        creator->createPlugin("moe", fc, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(fields_of(restored.get())->nbFields, 27);

    const std::vector<uint16_t> x(e.model_dim, ref::FloatToBf16Bits(0.25f));
    const std::vector<uint16_t> logits = {
        ref::FloatToBf16Bits(1.0f), ref::FloatToBf16Bits(0.5f),
        ref::FloatToBf16Bits(-0.5f), ref::FloatToBf16Bits(2.0f)};
    const std::vector<float> pes = {1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> q2 = MakeOrthogonal(32, 41);
    const std::vector<float> q1 = MakeOrthogonal(4, 42);
    ExpectNonSymmetric(q2, 32);
    ExpectNonSymmetric(q1, 4);
    const std::vector<float> q2_t = TransposeMatrix(q2, 32);
    const std::vector<float> q1_t = TransposeMatrix(q1, 4);
    const std::vector<uint16_t> orig_out =
        RunLogitsPlugin(orig.get(), 1, e.model_dim, e.experts, e.hidden_dim, x,
                        logits, pes, 32, &q2, &q1);
    const std::vector<uint16_t> restored_out =
        RunLogitsPlugin(restored.get(), 1, e.model_dim, e.experts, e.hidden_dim,
                        x, logits, pes, 32, &q2, &q1);
    EXPECT_EQ(orig_out, restored_out);
    // Transpose controls on the restored plugin.
    EXPECT_NE(restored_out,
              RunLogitsPlugin(restored.get(), 1, e.model_dim, e.experts,
                              e.hidden_dim, x, logits, pes, 32, &q2_t, &q1));
    EXPECT_NE(restored_out,
              RunLogitsPlugin(restored.get(), 1, e.model_dim, e.experts,
                              e.hidden_dim, x, logits, pes, 32, &q2, &q1_t));
  }

  // Invalid configurations are rejected.
  {
    MoeExpertSource bad = src_i4;
    bad.weight_encoding = 99;
    EXPECT_EQ(CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                              e.gate, bad),
              nullptr);
  }
  {
    MoeExpertSource bad = src_i4;
    bad.hidden_rot_q1 = 1;  // q1 without q2
    EXPECT_EQ(CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                              e.gate, bad),
              nullptr);
  }
  {
    MoeExpertSource bad = src_i4;
    bad.hidden_rot_d = 7;  // does not divide 128
    EXPECT_EQ(CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                              e.gate, bad),
              nullptr);
  }
  {
    // Extensions cannot be combined with fused-router / block forms.
    MoeExpertSource bad = src_i2_rot;
    bad.router_scale_type = 0;
    EXPECT_EQ(CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                              e.gate, bad, /*routed=*/true, /*norm_eps=*/1e-6f),
              nullptr);
  }
}

}  // namespace
}  // namespace litert::nvidia
