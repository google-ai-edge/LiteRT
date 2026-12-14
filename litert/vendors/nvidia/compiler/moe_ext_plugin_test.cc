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
#include "litert/vendors/nvidia/compiler/moe_ext_encoding.h"
#include "litert/vendors/nvidia/compiler/moe_plugin.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"
#include "litert/vendors/nvidia/trtllm/moe_int8.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::moe_ext_reference;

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

SyntheticExperts MakeExperts(uint32_t seed, bool per_row_scales = true,
                             int32_t model_dim = 64, int32_t hidden_dim = 128) {
  SyntheticExperts e;
  e.model_dim = model_dim;
  e.hidden_dim = hidden_dim;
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

std::vector<uint8_t> OrderPieceRows(const std::vector<uint8_t>& model_order,
                                    int32_t experts, int32_t channels,
                                    bool expert_major) {
  if (!expert_major) return model_order;
  const size_t total_rows = static_cast<size_t>(channels) * experts;
  const size_t row_bytes = model_order.size() / total_rows;
  std::vector<uint8_t> out(model_order.size());
  for (int32_t ch = 0; ch < channels; ++ch) {
    for (int32_t ex = 0; ex < experts; ++ex) {
      const size_t src_row = static_cast<size_t>(ch) * experts + ex;
      const size_t dst_row = static_cast<size_t>(ex) * channels + ch;
      std::memcpy(out.data() + dst_row * row_bytes,
                  model_order.data() + src_row * row_bytes, row_bytes);
    }
  }
  return out;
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

std::vector<uint16_t> RunLogitsFp32Plugin(
    nvinfer1::IPluginV3* plugin, int32_t rows, int32_t model_dim,
    int32_t experts, int32_t hidden_dim, const std::vector<uint16_t>& x_bf16,
    const std::vector<float>& logits_fp32,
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
  dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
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
  auto d_l = ToDevice(logits_fp32.data(), logits_fp32.size() * sizeof(float));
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

TEST(MoeExtPluginTest, CenteredAndSymmetricInt2BitIdenticalToEquivalentInt4) {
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
            ::testing::TempDir() + "/moe_ext_i2_" + tag + ".bin";
        const std::string path_i4 =
            ::testing::TempDir() + "/moe_ext_i4_" + tag + ".bin";

        const MoeExpertSource src_i2 =
            WriteExpertFile(path_i2, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                            e.up_s, e.down_s, int2_enc);
        const MoeExpertSource src_i4 =
            WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, gate_s4, up_s4,
                            down_s4, kMoeWeightsInt4);

        // Verify loaded arenas: native INT2 on device (raw file bytes in arena
        // order and matching scale pieces), widened INT4 on host (matching
        // checksums).
        LiteRtNvidiaMoeArena arena_i2{}, arena_i4{};
        bool dev_i2 = false, dev_i4 = false;
        ASSERT_TRUE(LoadMoeArena(src_i2, e.experts, e.model_dim, e.hidden_dim,
                                 &arena_i2, &dev_i2));
        ASSERT_TRUE(LoadMoeArena(src_i4, e.experts, e.model_dim, e.hidden_dim,
                                 &arena_i4, &dev_i4));
        EXPECT_EQ(dev_i2, std::strcmp(placement, "device") == 0);
        EXPECT_EQ(dev_i4, dev_i2);
        EXPECT_EQ(arena_i4.weight_bits, 4) << tag;
        EXPECT_EQ(arena_i4.centered, 0) << tag;
        if (dev_i2) {
          const bool em = std::strcmp(expert_major, "1") == 0;
          const size_t gate_rows =
              static_cast<size_t>(e.hidden_dim) * e.experts;
          const size_t down_rows = static_cast<size_t>(e.model_dim) * e.experts;
          EXPECT_EQ(arena_i2.weight_bits, 2) << tag;
          EXPECT_EQ(arena_i2.centered, centered ? 1 : 0) << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.gate, e.gate_w2.size(), true),
                    OrderPieceRows(e.gate_w2, e.experts, e.hidden_dim, em))
              << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.up, e.up_w2.size(), true),
                    OrderPieceRows(e.up_w2, e.experts, e.hidden_dim, em))
              << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.down, e.down_w2.size(), true),
                    OrderPieceRows(e.down_w2, e.experts, e.model_dim, em))
              << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.gate_scales,
                                   gate_rows * (e.model_dim / 32), true),
                    ReadArenaPiece(arena_i4.gate_scales,
                                   gate_rows * (e.model_dim / 32), true))
              << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.up_scales,
                                   gate_rows * (e.model_dim / 32), true),
                    ReadArenaPiece(arena_i4.up_scales,
                                   gate_rows * (e.model_dim / 32), true))
              << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.down_scales,
                                   down_rows * (e.hidden_dim / 32), true),
                    ReadArenaPiece(arena_i4.down_scales,
                                   down_rows * (e.hidden_dim / 32), true))
              << tag;
          EXPECT_EQ(
              ReadArenaPiece(arena_i2.gate_scale_max, gate_rows * 2, true),
              ReadArenaPiece(arena_i4.gate_scale_max, gate_rows * 2, true))
              << tag;
          EXPECT_EQ(ReadArenaPiece(arena_i2.up_scale_max, gate_rows * 2, true),
                    ReadArenaPiece(arena_i4.up_scale_max, gate_rows * 2, true))
              << tag;
          EXPECT_EQ(
              ReadArenaPiece(arena_i2.down_scale_max, down_rows * 2, true),
              ReadArenaPiece(arena_i4.down_scale_max, down_rows * 2, true))
              << tag;
        } else {
          EXPECT_EQ(arena_i2.weight_bits, 4) << tag;
          EXPECT_EQ(arena_i2.centered, 0) << tag;
          EXPECT_EQ(ArenaPiecesChecksum(arena_i2, dev_i2, e.experts,
                                        e.model_dim, e.hidden_dim),
                    ArenaPiecesChecksum(arena_i4, dev_i4, e.experts,
                                        e.model_dim, e.hidden_dim))
              << tag;
        }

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

TEST(MoeExtPluginTest, HiddenRotationIdentityAndNonSymmetricOrthogonal) {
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

  const std::string path_i2 = ::testing::TempDir() + "/moe_ext_rot_i2.bin";
  const std::string path_i4 = ::testing::TempDir() + "/moe_ext_rot_i4.bin";
  const MoeExpertSource base_i2 =
      WriteExpertFile(path_i2, e.gate_w2, e.up_w2, e.down_w2, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource base_i4 =
      WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, gate_s4, up_s4, down_s4,
                      kMoeWeightsInt4);

  // Separate ungrouped (`group_rows == 0`) arenas so rows in [2, 8] can verify
  // both that identity rotation bypasses GroupsRows identically to group_rows=0
  // and that identity rotation is bit-exact against unrotated on the same path.
  const std::string path_i2_nogrp =
      ::testing::TempDir() + "/moe_ext_rot_i2_nogrp.bin";
  const std::string path_i4_nogrp =
      ::testing::TempDir() + "/moe_ext_rot_i4_nogrp.bin";
  const MoeExpertSource base_i2_nogrp =
      WriteExpertFile(path_i2_nogrp, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                      e.up_s, e.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource base_i4_nogrp =
      WriteExpertFile(path_i4_nogrp, gate_w4, up_w4, down_w4, gate_s4, up_s4,
                      down_s4, kMoeWeightsInt4);
  {
    LiteRtNvidiaMoeArena arena_grp{};
    ASSERT_TRUE(LoadMoeArena(base_i4, e.experts, e.model_dim, e.hidden_dim,
                             &arena_grp, nullptr));
    EXPECT_EQ(arena_grp.group_rows, 1);
    ASSERT_TRUE(LoadMoeArena(base_i2, e.experts, e.model_dim, e.hidden_dim,
                             &arena_grp, nullptr));
    EXPECT_EQ(arena_grp.group_rows, 1);
  }
  {
    ScopedEnv no_group("LITERT_NVIDIA_MOE_GROUP_ROWS", "0");
    LiteRtNvidiaMoeArena arena_nogrp{};
    ASSERT_TRUE(LoadMoeArena(base_i4_nogrp, e.experts, e.model_dim,
                             e.hidden_dim, &arena_nogrp, nullptr));
    EXPECT_EQ(arena_nogrp.group_rows, 0);
    ASSERT_TRUE(LoadMoeArena(base_i2_nogrp, e.experts, e.model_dim,
                             e.hidden_dim, &arena_nogrp, nullptr));
    EXPECT_EQ(arena_nogrp.group_rows, 0);
  }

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
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " use_int2=" << use_int2);
      const MoeExpertSource& base_src = use_int2 ? base_i2 : base_i4;
      const MoeExpertSource& nogrp_src =
          use_int2 ? base_i2_nogrp : base_i4_nogrp;

      // Identity rotation vs unrotated (plain form). For decode (rows == 1) and
      // prefill (rows > kLiteRtNvidiaInt4BlockGemvMaxRows), both plugins take
      // the same kernel path and must match bit-for-bit. For verify-step rows
      // in [2, kLiteRtNvidiaInt4BlockGemvMaxRows], unrotated takes the grouped
      // BF16-split verify path (`GroupsRows == true`) while rotated bypasses
      // `GroupsRows`: verify tight agreement with the grouped unrotated output
      // and bit-exact equality against ungrouped (`group_rows == 0`) plugins.
      MoeExpertSource id_src = base_src;
      id_src.hidden_rot_d = kD;
      id_src.hidden_rot_q1 = 1;
      std::unique_ptr<nvinfer1::IPluginV3> p_unrot(CreateMoePlugin(
          e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, base_src));
      std::unique_ptr<nvinfer1::IPluginV3> p_id(CreateMoePlugin(
          e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, id_src));
      ASSERT_NE(p_unrot, nullptr);
      ASSERT_NE(p_id, nullptr);
      const std::vector<uint16_t> out_id = RunPlainPlugin(
          p_id.get(), rows, e.model_dim, e.top_k, e.experts, e.hidden_dim,
          x_bf16, top_w, top_idx, per_expert_scale, kD, &id_q2, &id_q1);
      const std::vector<uint16_t> out_unrot = RunPlainPlugin(
          p_unrot.get(), rows, e.model_dim, e.top_k, e.experts, e.hidden_dim,
          x_bf16, top_w, top_idx, per_expert_scale);
      if (rows >= 2 && rows <= kLiteRtNvidiaInt4BlockGemvMaxRows) {
        MoeExpertSource id_nogrp_src = nogrp_src;
        id_nogrp_src.hidden_rot_d = kD;
        id_nogrp_src.hidden_rot_q1 = 1;
        std::unique_ptr<nvinfer1::IPluginV3> p_unrot_nogrp(CreateMoePlugin(
            e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, nogrp_src));
        std::unique_ptr<nvinfer1::IPluginV3> p_id_nogrp(
            CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                            e.gate, id_nogrp_src));
        ASSERT_NE(p_unrot_nogrp, nullptr);
        ASSERT_NE(p_id_nogrp, nullptr);
        const std::vector<uint16_t> out_id_nogrp =
            RunPlainPlugin(p_id_nogrp.get(), rows, e.model_dim, e.top_k,
                           e.experts, e.hidden_dim, x_bf16, top_w, top_idx,
                           per_expert_scale, kD, &id_q2, &id_q1);
        const std::vector<uint16_t> out_unrot_nogrp = RunPlainPlugin(
            p_unrot_nogrp.get(), rows, e.model_dim, e.top_k, e.experts,
            e.hidden_dim, x_bf16, top_w, top_idx, per_expert_scale);
        EXPECT_EQ(out_id, out_id_nogrp);
        EXPECT_EQ(out_id_nogrp, out_unrot_nogrp);

        float max_abs_unrot = 0.0f;
        for (uint16_t bits : out_unrot) {
          max_abs_unrot =
              std::max(max_abs_unrot, std::fabs(ref::Bf16BitsToFloat(bits)));
        }
        const float grp_tol = std::max(0.02f, 0.02f * max_abs_unrot);
        ASSERT_EQ(out_id.size(), out_unrot.size());
        for (size_t i = 0; i < out_id.size(); ++i) {
          EXPECT_NEAR(ref::Bf16BitsToFloat(out_id[i]),
                      ref::Bf16BitsToFloat(out_unrot[i]), grp_tol)
              << "idx=" << i;
        }
      } else {
        EXPECT_EQ(out_id, out_unrot);
      }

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

struct SyntheticInt8Experts {
  int32_t experts = 4;
  int32_t top_k = 2;
  int32_t model_dim = 64;
  int32_t hidden_dim = 128;
  int32_t gate = 3;  // SiLU
  std::vector<uint8_t> gate_w, up_w, down_w;
  std::vector<float> gate_s, up_s, down_s;
};

SyntheticInt8Experts MakeInt8Experts(uint32_t seed, int32_t gate = 3) {
  SyntheticInt8Experts e;
  e.gate = gate;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> int8_dist(-128, 127);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.02f);

  const size_t gate_rows = static_cast<size_t>(e.hidden_dim) * e.experts;
  const size_t down_rows = static_cast<size_t>(e.model_dim) * e.experts;
  e.gate_w.resize(gate_rows * e.model_dim);
  e.up_w.resize(gate_rows * e.model_dim);
  e.down_w.resize(down_rows * e.hidden_dim);
  for (uint8_t& b : e.gate_w) {
    b = static_cast<uint8_t>(static_cast<int8_t>(int8_dist(rng)));
  }
  for (uint8_t& b : e.up_w) {
    b = static_cast<uint8_t>(static_cast<int8_t>(int8_dist(rng)));
  }
  for (uint8_t& b : e.down_w) {
    b = static_cast<uint8_t>(static_cast<int8_t>(int8_dist(rng)));
  }
  // Pin extreme codes -128 and 127 so signed unpacking is exercised directly.
  e.gate_w[0] = static_cast<uint8_t>(static_cast<int8_t>(-128));
  e.gate_w[1] = static_cast<uint8_t>(static_cast<int8_t>(127));
  e.up_w[0] = static_cast<uint8_t>(static_cast<int8_t>(127));
  e.up_w[1] = static_cast<uint8_t>(static_cast<int8_t>(-128));
  e.down_w[0] = static_cast<uint8_t>(static_cast<int8_t>(-128));
  e.down_w[1] = static_cast<uint8_t>(static_cast<int8_t>(127));

  e.gate_s.resize(gate_rows);
  e.up_s.resize(gate_rows);
  e.down_s.resize(down_rows);
  for (float& s : e.gate_s) s = scale_dist(rng);
  for (float& s : e.up_s) s = scale_dist(rng);
  for (float& s : e.down_s) s = scale_dist(rng);
  return e;
}

TEST(MoeExtPluginTest, Int8ExpertsAndHiddenRotationDeviceAndHost) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  const SyntheticInt8Experts e = MakeInt8Experts(910, /*gate=*/3);
  constexpr int32_t kD = 32;
  const int32_t kM = e.hidden_dim / kD;  // 4
  const std::vector<float> id_q2 = MakeIdentity(kD);
  const std::vector<float> id_q1 = MakeIdentity(kM);
  const std::vector<float> rot_q2 = MakeOrthogonal(kD, 911);
  const std::vector<float> rot_q1 = MakeOrthogonal(kM, 912);
  ExpectNonSymmetric(rot_q2, kD);
  ExpectNonSymmetric(rot_q1, kM);
  const std::vector<float> rot_q2_t = TransposeMatrix(rot_q2, kD);
  const std::vector<float> rot_q1_t = TransposeMatrix(rot_q1, kM);
  const std::vector<float> per_expert_scale = {1.0f, 0.8f, 1.15f, 0.65f};

  for (const char* placement : {"device", "host"}) {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", placement);
    ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");

    const std::string path =
        ::testing::TempDir() + "/moe_ext_int8_" + placement + ".bin";
    const MoeExpertSource base_src =
        WriteExpertFile(path, e.gate_w, e.up_w, e.down_w, e.gate_s, e.up_s,
                        e.down_s, kMoeWeightsInt8);

    // INT8 arenas stay uncompacted in model row order regardless of env.
    LiteRtNvidiaMoeArena arena{};
    bool on_device = false;
    ASSERT_TRUE(LoadMoeArena(base_src, e.experts, e.model_dim, e.hidden_dim,
                             &arena, &on_device));
    EXPECT_EQ(on_device, std::strcmp(placement, "device") == 0);
    EXPECT_EQ(arena.compact_scales, 0);
    EXPECT_EQ(arena.expert_major, 0);
    EXPECT_EQ(arena.group_rows, 0);
    EXPECT_EQ(arena.gate_scale_max, nullptr);
    EXPECT_EQ(arena.up_scale_max, nullptr);
    EXPECT_EQ(arena.down_scale_max, nullptr);

    std::unique_ptr<nvinfer1::IPluginV3> p_unrot(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, base_src));
    ASSERT_NE(p_unrot, nullptr);

    MoeExpertSource rot_q2_src = base_src;
    rot_q2_src.hidden_rot_d = kD;
    rot_q2_src.hidden_rot_q1 = 0;
    std::unique_ptr<nvinfer1::IPluginV3> p_q2(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, rot_q2_src));
    ASSERT_NE(p_q2, nullptr);

    MoeExpertSource rot_both_src = base_src;
    rot_both_src.hidden_rot_d = kD;
    rot_both_src.hidden_rot_q1 = 1;
    std::unique_ptr<nvinfer1::IPluginV3> p_both(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, rot_both_src));
    ASSERT_NE(p_both, nullptr);

    for (int32_t rows : {1, 4, 128}) {
      const LiteRtNvidiaMoeShape shape = {rows,        e.top_k,      e.experts,
                                          e.model_dim, e.hidden_dim, e.gate};
      ASSERT_TRUE(LiteRtNvidiaMoeInt8Supports(&shape));

      std::mt19937 rng(1400 + rows);
      std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
      std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * e.model_dim);
      std::vector<float> x_f32(x_bf16.size());
      for (size_t i = 0; i < x_bf16.size(); ++i) {
        x_bf16[i] = ref::FloatToBf16Bits(dist(rng));
        x_f32[i] = ref::Bf16BitsToFloat(x_bf16[i]);
      }
      std::vector<int32_t> top_idx(static_cast<size_t>(rows) * e.top_k);
      std::vector<float> top_w(static_cast<size_t>(rows) * e.top_k);
      for (int32_t r = 0; r < rows; ++r) {
        top_idx[r * e.top_k + 0] = r % e.experts;
        top_idx[r * e.top_k + 1] = (r + 1) % e.experts;
        top_w[r * e.top_k + 0] = 0.65f;
        top_w[r * e.top_k + 1] = 0.35f;
      }

      // Unrotated INT8 matches host reference and identity rotation bit-exact.
      const std::vector<uint16_t> out_unrot = RunPlainPlugin(
          p_unrot.get(), rows, e.model_dim, e.top_k, e.experts, e.hidden_dim,
          x_bf16, top_w, top_idx, per_expert_scale);
      const std::vector<uint16_t> out_id = RunPlainPlugin(
          p_both.get(), rows, e.model_dim, e.top_k, e.experts, e.hidden_dim,
          x_bf16, top_w, top_idx, per_expert_scale, kD, &id_q2, &id_q1);
      EXPECT_EQ(out_id, out_unrot) << placement << " rows=" << rows;

      ref::MoeRefParams rp;
      rp.rows = rows;
      rp.top_k = e.top_k;
      rp.experts = e.experts;
      rp.model_dim = e.model_dim;
      rp.hidden_dim = e.hidden_dim;
      rp.gate_mode = e.gate;
      rp.weight_encoding = ref::WeightEncoding::kInt8;
      const std::vector<float> exp_unrot = ref::EvalMoeOp(
          rp, x_f32, top_idx, top_w, e.gate_w.data(), e.gate_s.data(),
          e.up_w.data(), e.up_s.data(), e.down_w.data(), e.down_s.data(),
          per_expert_scale.data());
      float max_abs = 0.0f;
      for (float v : exp_unrot) max_abs = std::max(max_abs, std::fabs(v));
      const float tol = std::max(0.02f, 0.02f * max_abs);
      for (size_t i = 0; i < exp_unrot.size(); ++i) {
        EXPECT_NEAR(ref::Bf16BitsToFloat(out_unrot[i]), exp_unrot[i], tol)
            << placement << " unrot rows=" << rows << " idx=" << i;
      }

      // Non-symmetric orthogonal rotation: q2-only and q2+q1 with transpose
      // controls.
      for (bool with_q1 : {false, true}) {
        nvinfer1::IPluginV3* plugin = with_q1 ? p_both.get() : p_q2.get();
        const std::vector<uint16_t> got = RunPlainPlugin(
            plugin, rows, e.model_dim, e.top_k, e.experts, e.hidden_dim, x_bf16,
            top_w, top_idx, per_expert_scale, kD, &rot_q2,
            with_q1 ? &rot_q1 : nullptr);

        ref::MoeRefParams rp_rot = rp;
        rp_rot.hidden_rot_d = kD;
        rp_rot.hidden_rot_q2 = rot_q2.data();
        rp_rot.hidden_rot_q1 = with_q1 ? rot_q1.data() : nullptr;
        const std::vector<float> exp_rot = ref::EvalMoeOp(
            rp_rot, x_f32, top_idx, top_w, e.gate_w.data(), e.gate_s.data(),
            e.up_w.data(), e.up_s.data(), e.down_w.data(), e.down_s.data(),
            per_expert_scale.data());

        ref::MoeRefParams rp_q2_t = rp_rot;
        rp_q2_t.hidden_rot_q2 = rot_q2_t.data();
        const std::vector<float> exp_q2_t = ref::EvalMoeOp(
            rp_q2_t, x_f32, top_idx, top_w, e.gate_w.data(), e.gate_s.data(),
            e.up_w.data(), e.up_s.data(), e.down_w.data(), e.down_s.data(),
            per_expert_scale.data());
        std::vector<float> exp_q1_t;
        if (with_q1) {
          ref::MoeRefParams rp_q1_t = rp_rot;
          rp_q1_t.hidden_rot_q1 = rot_q1_t.data();
          exp_q1_t = ref::EvalMoeOp(
              rp_q1_t, x_f32, top_idx, top_w, e.gate_w.data(), e.gate_s.data(),
              e.up_w.data(), e.up_s.data(), e.down_w.data(), e.down_s.data(),
              per_expert_scale.data());
        }

        float rot_max_abs = 0.0f;
        for (float v : exp_rot)
          rot_max_abs = std::max(rot_max_abs, std::fabs(v));
        const float rot_tol = std::max(0.02f, 0.02f * rot_max_abs);
        float max_diff_q2_t = 0.0f;
        float max_diff_q1_t = 0.0f;
        for (size_t i = 0; i < exp_rot.size(); ++i) {
          const float v = ref::Bf16BitsToFloat(got[i]);
          EXPECT_NEAR(v, exp_rot[i], rot_tol)
              << placement << " rot rows=" << rows << " q1=" << with_q1
              << " idx=" << i;
          max_diff_q2_t = std::max(max_diff_q2_t, std::fabs(v - exp_q2_t[i]));
          if (with_q1) {
            max_diff_q1_t = std::max(max_diff_q1_t, std::fabs(v - exp_q1_t[i]));
          }
        }
        EXPECT_GT(max_diff_q2_t, rot_tol);
        if (with_q1) EXPECT_GT(max_diff_q1_t, rot_tol);
      }
    }
  }
}

TEST(MoeExtPluginTest, MixedInt4Int2AndInt8LayersInOneProcess) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  const SyntheticExperts e4 = MakeExperts(1501, /*per_row_scales=*/true);
  const std::vector<uint8_t> g4 =
      ref::ReencodeInt2ToInt4(e4.gate_w2.data(), e4.gate_w2.size(), false);
  const std::vector<uint8_t> u4 =
      ref::ReencodeInt2ToInt4(e4.up_w2.data(), e4.up_w2.size(), false);
  const std::vector<uint8_t> d4 =
      ref::ReencodeInt2ToInt4(e4.down_w2.data(), e4.down_w2.size(), false);
  const SyntheticExperts e2 = MakeExperts(1502, /*per_row_scales=*/true);
  const SyntheticInt8Experts e8 = MakeInt8Experts(1503, /*gate=*/2);

  const std::string p4_path = ::testing::TempDir() + "/moe_ext_mix_i4.bin";
  const std::string p2_path = ::testing::TempDir() + "/moe_ext_mix_i2.bin";
  const std::string p8_path = ::testing::TempDir() + "/moe_ext_mix_i8.bin";
  const MoeExpertSource src4 = WriteExpertFile(
      p4_path, g4, u4, d4, e4.gate_s, e4.up_s, e4.down_s, kMoeWeightsInt4);
  const MoeExpertSource src2 =
      WriteExpertFile(p2_path, e2.gate_w2, e2.up_w2, e2.down_w2, e2.gate_s,
                      e2.up_s, e2.down_s, kMoeWeightsCenteredInt2);
  MoeExpertSource src8 =
      WriteExpertFile(p8_path, e8.gate_w, e8.up_w, e8.down_w, e8.gate_s,
                      e8.up_s, e8.down_s, kMoeWeightsInt8);
  constexpr int32_t kD = 32;
  const int32_t kM = e8.hidden_dim / kD;
  src8.hidden_rot_d = kD;
  src8.hidden_rot_q1 = 1;

  std::unique_ptr<nvinfer1::IPluginV3> p4(CreateMoePlugin(
      e4.experts, e4.top_k, e4.model_dim, e4.hidden_dim, e4.gate, src4));
  std::unique_ptr<nvinfer1::IPluginV3> p2(CreateMoePlugin(
      e2.experts, e2.top_k, e2.model_dim, e2.hidden_dim, e2.gate, src2));
  std::unique_ptr<nvinfer1::IPluginV3> p8(CreateMoePlugin(
      e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim, e8.gate, src8));
  ASSERT_NE(p4, nullptr);
  ASSERT_NE(p2, nullptr);
  ASSERT_NE(p8, nullptr);

  constexpr int32_t kRows = 2;
  std::mt19937 rng(1504);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  std::vector<uint16_t> x_bf16(static_cast<size_t>(kRows) * e4.model_dim);
  std::vector<float> x_f32(x_bf16.size());
  for (size_t i = 0; i < x_bf16.size(); ++i) {
    x_bf16[i] = ref::FloatToBf16Bits(dist(rng));
    x_f32[i] = ref::Bf16BitsToFloat(x_bf16[i]);
  }
  const std::vector<int32_t> top_idx = {0, 2, 1, 3};
  const std::vector<float> top_w = {0.6f, 0.4f, 0.7f, 0.3f};
  const std::vector<float> pes = {1.0f, 0.9f, 1.1f, 0.7f};
  const std::vector<float> q2 = MakeOrthogonal(kD, 1505);
  const std::vector<float> q1 = MakeOrthogonal(kM, 1506);
  ExpectNonSymmetric(q2, kD);
  ExpectNonSymmetric(q1, kM);
  const std::vector<float> q2_t = TransposeMatrix(q2, kD);
  const std::vector<float> q1_t = TransposeMatrix(q1, kM);

  const std::vector<uint16_t> out4 =
      RunPlainPlugin(p4.get(), kRows, e4.model_dim, e4.top_k, e4.experts,
                     e4.hidden_dim, x_bf16, top_w, top_idx, pes);
  const std::vector<uint16_t> out2 =
      RunPlainPlugin(p2.get(), kRows, e2.model_dim, e2.top_k, e2.experts,
                     e2.hidden_dim, x_bf16, top_w, top_idx, pes);
  const std::vector<uint16_t> out8 =
      RunPlainPlugin(p8.get(), kRows, e8.model_dim, e8.top_k, e8.experts,
                     e8.hidden_dim, x_bf16, top_w, top_idx, pes, kD, &q2, &q1);

  ref::MoeRefParams rp;
  rp.rows = kRows;
  rp.top_k = e4.top_k;
  rp.experts = e4.experts;
  rp.model_dim = e4.model_dim;
  rp.hidden_dim = e4.hidden_dim;
  rp.gate_mode = e4.gate;
  rp.weight_encoding = ref::WeightEncoding::kInt4;
  const std::vector<float> exp4 = ref::EvalMoeOp(
      rp, x_f32, top_idx, top_w, g4.data(), e4.gate_s.data(), u4.data(),
      e4.up_s.data(), d4.data(), e4.down_s.data(), pes.data());

  rp.weight_encoding = ref::WeightEncoding::kCenteredInt2;
  const std::vector<float> exp2 =
      ref::EvalMoeOp(rp, x_f32, top_idx, top_w, e2.gate_w2.data(),
                     e2.gate_s.data(), e2.up_w2.data(), e2.up_s.data(),
                     e2.down_w2.data(), e2.down_s.data(), pes.data());

  rp.gate_mode = e8.gate;
  rp.weight_encoding = ref::WeightEncoding::kInt8;
  rp.hidden_rot_d = kD;
  rp.hidden_rot_q2 = q2.data();
  rp.hidden_rot_q1 = q1.data();
  const std::vector<float> exp8 =
      ref::EvalMoeOp(rp, x_f32, top_idx, top_w, e8.gate_w.data(),
                     e8.gate_s.data(), e8.up_w.data(), e8.up_s.data(),
                     e8.down_w.data(), e8.down_s.data(), pes.data());

  auto check_close = [](const std::vector<uint16_t>& got,
                        const std::vector<float>& exp, float rel) {
    float max_abs = 0.0f;
    for (float v : exp) max_abs = std::max(max_abs, std::fabs(v));
    const float tol = std::max(rel, rel * max_abs);
    for (size_t i = 0; i < exp.size(); ++i) {
      EXPECT_NEAR(ref::Bf16BitsToFloat(got[i]), exp[i], tol) << "idx=" << i;
    }
  };
  check_close(out4, exp4, 0.05f);
  check_close(out2, exp2, 0.05f);
  check_close(out8, exp8, 0.02f);

  EXPECT_NE(out8, RunPlainPlugin(p8.get(), kRows, e8.model_dim, e8.top_k,
                                 e8.experts, e8.hidden_dim, x_bf16, top_w,
                                 top_idx, pes, kD, &q2_t, &q1));
  EXPECT_NE(out8, RunPlainPlugin(p8.get(), kRows, e8.model_dim, e8.top_k,
                                 e8.experts, e8.hidden_dim, x_bf16, top_w,
                                 top_idx, pes, kD, &q2, &q1_t));

  size_t dev_bytes = 0, host_bytes = 0;
  MoeArenaBytes(&dev_bytes, &host_bytes);
  EXPECT_GT(dev_bytes + host_bytes, 0u);
}

TEST(MoeExtPluginTest, SerializationInvariantsAndCreatorRoundTrip) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  const SyntheticExperts e = MakeExperts(321, /*per_row_scales=*/true);
  const std::vector<uint8_t> gate_w4 =
      ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), true);
  const std::vector<uint8_t> up_w4 =
      ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), true);
  const std::vector<uint8_t> down_w4 =
      ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), true);
  const std::string path_i4 = ::testing::TempDir() + "/moe_ext_ser_i4.bin";
  const std::string path_i2 = ::testing::TempDir() + "/moe_ext_ser_i2.bin";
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

  // INT8 + q2 + q1 (plain form only): 23 fields, round-trips cleanly.
  {
    const SyntheticInt8Experts e8 = MakeInt8Experts(322, /*gate=*/1);
    const std::string path_i8 = ::testing::TempDir() + "/moe_ext_ser_i8.bin";
    MoeExpertSource src_i8_rot =
        WriteExpertFile(path_i8, e8.gate_w, e8.up_w, e8.down_w, e8.gate_s,
                        e8.up_s, e8.down_s, kMoeWeightsInt8);
    src_i8_rot.hidden_rot_d = 32;
    src_i8_rot.hidden_rot_q1 = 1;

    std::unique_ptr<nvinfer1::IPluginV3> orig(
        CreateMoePlugin(e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim,
                        e8.gate, src_i8_rot));
    ASSERT_NE(orig, nullptr);
    const auto* fc = fields_of(orig.get());
    ASSERT_EQ(fc->nbFields, 23);

    auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
        getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
    ASSERT_NE(creator, nullptr);
    std::unique_ptr<nvinfer1::IPluginV3> restored(
        creator->createPlugin("moe", fc, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(fields_of(restored.get())->nbFields, 23);

    const std::vector<uint16_t> x(e8.model_dim, ref::FloatToBf16Bits(0.25f));
    const std::vector<int32_t> top_idx = {0, 2};
    const std::vector<float> top_w = {0.6f, 0.4f};
    const std::vector<float> pes = {1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> q2 = MakeOrthogonal(32, 43);
    const std::vector<float> q1 = MakeOrthogonal(4, 44);
    ExpectNonSymmetric(q2, 32);
    ExpectNonSymmetric(q1, 4);
    const std::vector<float> q2_t = TransposeMatrix(q2, 32);
    const std::vector<float> q1_t = TransposeMatrix(q1, 4);
    const std::vector<uint16_t> orig_out =
        RunPlainPlugin(orig.get(), 1, e8.model_dim, e8.top_k, e8.experts,
                       e8.hidden_dim, x, top_w, top_idx, pes, 32, &q2, &q1);
    const std::vector<uint16_t> restored_out =
        RunPlainPlugin(restored.get(), 1, e8.model_dim, e8.top_k, e8.experts,
                       e8.hidden_dim, x, top_w, top_idx, pes, 32, &q2, &q1);
    EXPECT_EQ(orig_out, restored_out);
    EXPECT_NE(
        restored_out,
        RunPlainPlugin(restored.get(), 1, e8.model_dim, e8.top_k, e8.experts,
                       e8.hidden_dim, x, top_w, top_idx, pes, 32, &q2_t, &q1));
    EXPECT_NE(
        restored_out,
        RunPlainPlugin(restored.get(), 1, e8.model_dim, e8.top_k, e8.experts,
                       e8.hidden_dim, x, top_w, top_idx, pes, 32, &q2, &q1_t));

    // INT8 rejects logits_routed, fused router, FP16 scales, and wrong sizes.
    EXPECT_EQ(CreateMoePlugin(e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim,
                              e8.gate, src_i8_rot, /*routed=*/false, -1.0f,
                              1.0f, false, 0, 1.0f, false,
                              /*logits_routed=*/true),
              nullptr);
    MoeExpertSource bad_routed = src_i8_rot;
    bad_routed.router_scale_type = 0;
    EXPECT_EQ(CreateMoePlugin(e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim,
                              e8.gate, bad_routed, /*routed=*/true, 1e-6f),
              nullptr);
    MoeExpertSource bad_scale = src_i8_rot;
    bad_scale.scale_type = 1;
    EXPECT_EQ(CreateMoePlugin(e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim,
                              e8.gate, bad_scale),
              nullptr);
    MoeExpertSource bad_size = src_i4;
    bad_size.weight_encoding = kMoeWeightsInt8;
    EXPECT_EQ(CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                              e.gate, bad_size),
              nullptr);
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

TEST(MoeExtPluginTest, NativeInt2ArenaBytes) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "device");
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");

  const SyntheticExperts e =
      MakeExperts(881, /*per_row_scales=*/false, /*model_dim=*/128,
                  /*hidden_dim=*/256);
  const std::string path =
      ::testing::TempDir() + "/moe_ext_native_bytes_i2.bin";
  const MoeExpertSource src =
      WriteExpertFile(path, e.gate_w2, e.up_w2, e.down_w2, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsCenteredInt2);

  size_t dev_before = 0;
  size_t host_before = 0;
  MoeArenaBytes(&dev_before, &host_before);

  LiteRtNvidiaMoeArena arena{};
  bool on_device = false;
  ASSERT_TRUE(LoadMoeArena(src, e.experts, e.model_dim, e.hidden_dim, &arena,
                           &on_device));
  ASSERT_TRUE(on_device);
  EXPECT_EQ(arena.weight_bits, 2);
  EXPECT_EQ(arena.centered, 1);

  size_t dev_after = 0;
  size_t host_after = 0;
  MoeArenaBytes(&dev_after, &host_after);

  constexpr size_t kAlign = 256;
  const auto round_up = [](size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
  };
  const auto expected_total = [&](bool native_int2) {
    size_t total = 0;
    for (int p = 0; p < 3; ++p) {
      total = round_up(total);
      total += static_cast<size_t>(
          MoeArenaWeightBytes(p, e.experts, e.model_dim, e.hidden_dim,
                              kMoeWeightsCenteredInt2, native_int2));
    }
    const size_t gate_rows = static_cast<size_t>(e.hidden_dim) * e.experts;
    const size_t down_rows = static_cast<size_t>(e.model_dim) * e.experts;
    for (int p = 3; p < 6; ++p) {
      const size_t rows = p < 5 ? gate_rows : down_rows;
      const size_t blocks =
          static_cast<size_t>(p < 5 ? e.model_dim : e.hidden_dim) / 32;
      total = round_up(total);
      total += round_up(rows * blocks) + rows * sizeof(uint16_t);
    }
    return round_up(total);
  };

  EXPECT_EQ(host_after, host_before);
  EXPECT_EQ(dev_after - dev_before, expected_total(/*native_int2=*/true));
  EXPECT_LT(dev_after - dev_before, expected_total(/*native_int2=*/false));
}

TEST(MoeExtPluginTest, NativeInt2SwitchOff) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "device");

  const SyntheticExperts e =
      MakeExperts(882, /*per_row_scales=*/false, /*model_dim=*/64,
                  /*hidden_dim=*/128);
  const std::string path_native =
      ::testing::TempDir() + "/moe_ext_switch_native_i2.bin";
  const std::string path_wide =
      ::testing::TempDir() + "/moe_ext_switch_wide_i2.bin";
  MoeExpertSource src_native =
      WriteExpertFile(path_native, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                      e.up_s, e.down_s, kMoeWeightsCenteredInt2);
  MoeExpertSource src_wide =
      WriteExpertFile(path_wide, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                      e.up_s, e.down_s, kMoeWeightsCenteredInt2);
  src_native.hidden_rot_d = 32;
  src_native.hidden_rot_q1 = 1;
  src_wide.hidden_rot_d = 32;
  src_wide.hidden_rot_q1 = 1;

  LiteRtNvidiaMoeArena arena_native{};
  bool dev_native = false;
  {
    ScopedEnv env_on("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
    ASSERT_TRUE(LoadMoeArena(src_native, e.experts, e.model_dim, e.hidden_dim,
                             &arena_native, &dev_native));
  }
  ASSERT_TRUE(dev_native);
  EXPECT_EQ(arena_native.weight_bits, 2);
  EXPECT_EQ(arena_native.centered, 1);

  LiteRtNvidiaMoeArena arena_wide{};
  bool dev_wide = false;
  {
    ScopedEnv env_off("LITERT_NVIDIA_MOE_NATIVE_INT2", "0");
    ASSERT_TRUE(LoadMoeArena(src_wide, e.experts, e.model_dim, e.hidden_dim,
                             &arena_wide, &dev_wide));
  }
  ASSERT_TRUE(dev_wide);
  EXPECT_EQ(arena_wide.weight_bits, 4);
  EXPECT_EQ(arena_wide.centered, 0);

  std::unique_ptr<nvinfer1::IPluginV3> p_native(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_native,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true));
  std::unique_ptr<nvinfer1::IPluginV3> p_wide(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_wide,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true));
  ASSERT_NE(p_native, nullptr);
  ASSERT_NE(p_wide, nullptr);

  const std::vector<float> pes = {1.0f, 0.85f, 1.15f, 0.65f};
  const std::vector<float> q2 = MakeOrthogonal(32, 81);
  const std::vector<float> q1 = MakeOrthogonal(4, 82);
  for (int32_t rows : {1, 3, 128}) {
    std::mt19937 rng(900 + rows);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * e.model_dim);
    for (uint16_t& v : x_bf16) v = ref::FloatToBf16Bits(dist(rng));
    std::vector<uint16_t> logits_bf16(static_cast<size_t>(rows) * e.experts);
    for (uint16_t& v : logits_bf16) v = ref::FloatToBf16Bits(3.0f * dist(rng));

    const std::vector<uint16_t> out_native =
        RunLogitsPlugin(p_native.get(), rows, e.model_dim, e.experts,
                        e.hidden_dim, x_bf16, logits_bf16, pes, 32, &q2, &q1);
    const std::vector<uint16_t> out_wide =
        RunLogitsPlugin(p_wide.get(), rows, e.model_dim, e.experts,
                        e.hidden_dim, x_bf16, logits_bf16, pes, 32, &q2, &q1);
    EXPECT_EQ(out_native, out_wide) << "rows=" << rows;
  }
}

TEST(MoeExtPluginTest, Int2NonMultipleOf64DimLoadsWidened) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "device");
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");

  const std::pair<int32_t, int32_t> shapes[] = {{96, 64}, {64, 96}};
  for (const auto& [model_dim, hidden_dim] : shapes) {
    const SyntheticExperts e = MakeExperts(
        883 + model_dim, /*per_row_scales=*/false, model_dim, hidden_dim);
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

    const std::string tag =
        std::to_string(model_dim) + "x" + std::to_string(hidden_dim);
    const MoeExpertSource src_i2 = WriteExpertFile(
        ::testing::TempDir() + "/moe_ext_mod32_i2_" + tag + ".bin", e.gate_w2,
        e.up_w2, e.down_w2, e.gate_s, e.up_s, e.down_s,
        kMoeWeightsCenteredInt2);
    const MoeExpertSource src_i4 = WriteExpertFile(
        ::testing::TempDir() + "/moe_ext_mod32_i4_" + tag + ".bin", gate_w4,
        up_w4, down_w4, gate_s4, up_s4, down_s4, kMoeWeightsInt4);

    LiteRtNvidiaMoeArena arena_i2{};
    bool dev_i2 = false;
    ASSERT_TRUE(LoadMoeArena(src_i2, e.experts, e.model_dim, e.hidden_dim,
                             &arena_i2, &dev_i2))
        << tag;
    ASSERT_TRUE(dev_i2) << tag;
    EXPECT_EQ(arena_i2.weight_bits, 4) << tag;
    EXPECT_EQ(arena_i2.centered, 0) << tag;

    std::unique_ptr<nvinfer1::IPluginV3> p_i2(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2));
    std::unique_ptr<nvinfer1::IPluginV3> p_i4(CreateMoePlugin(
        e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i4));
    ASSERT_NE(p_i2, nullptr) << tag;
    ASSERT_NE(p_i4, nullptr) << tag;

    const std::vector<float> pes = {1.0f, 0.75f, 1.25f, 0.5f};
    for (int32_t rows : {1, 4}) {
      std::mt19937 rng(950 + rows + model_dim);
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
      const std::vector<uint16_t> out_i2 =
          RunPlainPlugin(p_i2.get(), rows, e.model_dim, e.top_k, e.experts,
                         e.hidden_dim, x_bf16, top_w, top_idx, pes);
      const std::vector<uint16_t> out_i4 =
          RunPlainPlugin(p_i4.get(), rows, e.model_dim, e.top_k, e.experts,
                         e.hidden_dim, x_bf16, top_w, top_idx, pes);
      EXPECT_EQ(out_i2, out_i4) << tag << " rows=" << rows;
    }
  }
}

TEST(MoeExtPluginTest, Fp32RouterLogitsSerializationAndExecution) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();

  const SyntheticExperts e =
      MakeExperts(885, /*per_row_scales=*/false, /*model_dim=*/64,
                  /*hidden_dim=*/128);
  const std::string path = ::testing::TempDir() + "/moe_ext_fp32_logits.bin";
  MoeExpertSource src =
      WriteExpertFile(path, e.gate_w2, e.up_w2, e.down_w2, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsCenteredInt2);
  src.hidden_rot_d = 32;
  src.hidden_rot_q1 = 1;

  // logits_fp32 without logits_routed must be rejected.
  EXPECT_EQ(CreateMoePlugin(e.experts, e.top_k, e.model_dim, e.hidden_dim,
                            e.gate, src, /*routed=*/false, /*norm_eps=*/-1.0f,
                            /*router_multiplier=*/1.0f, /*block=*/false,
                            /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
                            /*slot_rows=*/false, /*logits_routed=*/false,
                            /*logits_offset=*/0, /*logits_renormalize=*/true,
                            /*select_bf16_prob=*/false, /*logits_fp32=*/true),
            nullptr);

  std::unique_ptr<nvinfer1::IPluginV3> p_bf16(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true, /*logits_offset=*/0,
      /*logits_renormalize=*/true, /*select_bf16_prob=*/true,
      /*logits_fp32=*/false));
  std::unique_ptr<nvinfer1::IPluginV3> p_fp32(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true, /*logits_offset=*/0,
      /*logits_renormalize=*/true, /*select_bf16_prob=*/true,
      /*logits_fp32=*/true));
  std::unique_ptr<nvinfer1::IPluginV3> p_plain(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src));
  ASSERT_NE(p_bf16, nullptr);
  ASSERT_NE(p_fp32, nullptr);
  ASSERT_NE(p_plain, nullptr);

  auto fields_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
               p->getCapabilityInterface(
                   nvinfer1::PluginCapabilityType::kRUNTIME))
        ->getFieldsToSerialize();
  };
  // BF16 omits logits_fp32 (27 fields); FP32 writes it (28 fields) and
  // round-trips cleanly through the creator.
  EXPECT_EQ(fields_of(p_bf16.get())->nbFields, 27);
  const auto* fc_fp32 = fields_of(p_fp32.get());
  ASSERT_EQ(fc_fp32->nbFields, 28);
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  std::unique_ptr<nvinfer1::IPluginV3> restored(
      creator->createPlugin("moe", fc_fp32, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(fields_of(restored.get())->nbFields, 28);

  // Format check: input 1 accepts kFLOAT and rejects kBF16.
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      restored->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  nvinfer1::DynamicPluginTensorDesc io[6]{};
  for (auto& d : io) d.desc.format = nvinfer1::TensorFormat::kLINEAR;
  io[0].desc.type = nvinfer1::DataType::kBF16;
  io[1].desc.type = nvinfer1::DataType::kFLOAT;
  io[2].desc.type = nvinfer1::DataType::kFLOAT;
  io[3].desc.type = nvinfer1::DataType::kFLOAT;
  io[4].desc.type = nvinfer1::DataType::kFLOAT;
  io[5].desc.type = nvinfer1::DataType::kBF16;
  EXPECT_TRUE(build->supportsFormatCombination(1, io, 5, 1));
  io[1].desc.type = nvinfer1::DataType::kBF16;
  EXPECT_FALSE(build->supportsFormatCombination(1, io, 5, 1));

  const std::vector<float> pes = {1.0f, 0.85f, 1.15f, 0.65f};
  const std::vector<float> q2 = MakeOrthogonal(32, 85);
  const std::vector<float> q1 = MakeOrthogonal(4, 86);
  // Exact-BF16 FP32 logits match BF16 plugin bit-for-bit across decode/verify/
  // prefill.
  for (int32_t rows : {1, 4, 128}) {
    std::mt19937 rng(980 + rows);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * e.model_dim);
    for (uint16_t& v : x_bf16) v = ref::FloatToBf16Bits(dist(rng));
    std::vector<uint16_t> logits_bf16(static_cast<size_t>(rows) * e.experts);
    std::vector<float> logits_fp32(logits_bf16.size());
    for (size_t i = 0; i < logits_bf16.size(); ++i) {
      logits_bf16[i] = ref::FloatToBf16Bits(3.0f * dist(rng));
      logits_fp32[i] = ref::Bf16BitsToFloat(logits_bf16[i]);
    }
    const std::vector<uint16_t> out_bf16 =
        RunLogitsPlugin(p_bf16.get(), rows, e.model_dim, e.experts,
                        e.hidden_dim, x_bf16, logits_bf16, pes, 32, &q2, &q1);
    const std::vector<uint16_t> out_fp32 = RunLogitsFp32Plugin(
        restored.get(), rows, e.model_dim, e.experts, e.hidden_dim, x_bf16,
        logits_fp32, pes, 32, &q2, &q1);
    EXPECT_EQ(out_fp32, out_bf16) << "rows=" << rows;
  }

  // Sub-BF16 FP32 logits route according to FP32 precision, not BF16 ties.
  {
    const std::vector<uint16_t> x_bf16(e.model_dim,
                                       ref::FloatToBf16Bits(0.35f));
    const std::vector<float> fp32_logits = {16.00f, 16.01f, 16.05f, 16.03f};
    std::vector<uint16_t> bf16_logits(e.experts);
    for (int i = 0; i < e.experts; ++i) {
      bf16_logits[i] = ref::FloatToBf16Bits(fp32_logits[i]);
    }
    std::vector<int32_t> ref_idx;
    std::vector<float> ref_w;
    ref::RouteFromLogits(fp32_logits, /*rows=*/1, e.experts, e.top_k,
                         /*renormalize=*/true, /*select_bf16_prob=*/true,
                         ref_idx, ref_w);
    const std::vector<uint16_t> out_fp32 = RunLogitsFp32Plugin(
        restored.get(), /*rows=*/1, e.model_dim, e.experts, e.hidden_dim,
        x_bf16, fp32_logits, pes, 32, &q2, &q1);
    const std::vector<uint16_t> out_bf16 =
        RunLogitsPlugin(p_bf16.get(), /*rows=*/1, e.model_dim, e.experts,
                        e.hidden_dim, x_bf16, bf16_logits, pes, 32, &q2, &q1);
    const std::vector<uint16_t> out_plain = RunPlainPlugin(
        p_plain.get(), /*rows=*/1, e.model_dim, e.top_k, e.experts,
        e.hidden_dim, x_bf16, ref_w, ref_idx, pes, 32, &q2, &q1);
    EXPECT_NE(out_fp32, out_bf16);
    EXPECT_EQ(out_fp32, out_plain);
  }
}

TEST(MoeExtPluginTest, Int2AutomaticReserveAndAllocFallbackReencodeToHost) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");

  const SyntheticExperts e =
      MakeExperts(889, /*per_row_scales=*/false, /*model_dim=*/64,
                  /*hidden_dim=*/128);
  const MoeExpertSource src_dev = WriteExpertFile(
      ::testing::TempDir() + "/moe_ext_int2_auto_dev.bin", e.gate_w2, e.up_w2,
      e.down_w2, e.gate_s, e.up_s, e.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource src_host = WriteExpertFile(
      ::testing::TempDir() + "/moe_ext_int2_auto_host_ref.bin", e.gate_w2,
      e.up_w2, e.down_w2, e.gate_s, e.up_s, e.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource src_reserve = WriteExpertFile(
      ::testing::TempDir() + "/moe_ext_int2_auto_reserve.bin", e.gate_w2,
      e.up_w2, e.down_w2, e.gate_s, e.up_s, e.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource src_fallback = WriteExpertFile(
      ::testing::TempDir() + "/moe_ext_int2_alloc_fallback.bin", e.gate_w2,
      e.up_w2, e.down_w2, e.gate_s, e.up_s, e.down_s, kMoeWeightsCenteredInt2);

  LiteRtNvidiaMoeArena arena_dev{};
  bool on_device = false;
  {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "device");
    ASSERT_TRUE(LoadMoeArena(src_dev, e.experts, e.model_dim, e.hidden_dim,
                             &arena_dev, &on_device));
  }
  ASSERT_TRUE(on_device);
  EXPECT_EQ(arena_dev.weight_bits, 2);
  EXPECT_EQ(arena_dev.centered, 1);

  LiteRtNvidiaMoeArena arena_host{};
  {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "host");
    ASSERT_TRUE(LoadMoeArena(src_host, e.experts, e.model_dim, e.hidden_dim,
                             &arena_host, &on_device));
  }
  ASSERT_FALSE(on_device);
  const uint64_t host_checksum = ArenaPiecesChecksum(
      arena_host, /*on_device=*/false, e.experts, e.model_dim, e.hidden_dim);

  // Automatic placement with a 1 TiB reserve re-lays out a native-eligible
  // INT2 arena as widened INT4 in pinned host memory.
  LiteRtNvidiaMoeArena arena_reserve{};
  {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
    ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "1048576");
    ASSERT_TRUE(LoadMoeArena(src_reserve, e.experts, e.model_dim, e.hidden_dim,
                             &arena_reserve, &on_device));
  }
  EXPECT_FALSE(on_device);
  EXPECT_EQ(arena_reserve.host_memory, 1);
  EXPECT_EQ(arena_reserve.weight_bits, 4);
  EXPECT_EQ(arena_reserve.centered, 0);
  EXPECT_EQ(ArenaPiecesChecksum(arena_reserve, /*on_device=*/false, e.experts,
                                e.model_dim, e.hidden_dim),
            host_checksum);

  // A failed device cudaMalloc falls back to host memory and widens INT2->INT4.
  LiteRtNvidiaMoeArena arena_fallback{};
  {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
    ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "0");
    struct ScopedFailDeviceAlloc {
      ScopedFailDeviceAlloc() { SetMoeFailDeviceAllocForTest(true); }
      ~ScopedFailDeviceAlloc() { SetMoeFailDeviceAllocForTest(false); }
    } fail_alloc;
    ASSERT_TRUE(LoadMoeArena(src_fallback, e.experts, e.model_dim, e.hidden_dim,
                             &arena_fallback, &on_device));
  }
  EXPECT_FALSE(on_device);
  EXPECT_EQ(arena_fallback.host_memory, 1);
  EXPECT_EQ(arena_fallback.weight_bits, 4);
  EXPECT_EQ(arena_fallback.centered, 0);
  EXPECT_EQ(ArenaPiecesChecksum(arena_fallback, /*on_device=*/false, e.experts,
                                e.model_dim, e.hidden_dim),
            host_checksum);

  std::unique_ptr<nvinfer1::IPluginV3> p_dev(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_dev,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true));
  std::unique_ptr<nvinfer1::IPluginV3> p_reserve(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_reserve,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true));
  std::unique_ptr<nvinfer1::IPluginV3> p_fallback(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_fallback,
      /*routed=*/false, /*norm_eps=*/-1.0f, /*router_multiplier=*/1.0f,
      /*block=*/false, /*dense_gate=*/0, /*residual_multiplier=*/1.0f,
      /*slot_rows=*/false, /*logits_routed=*/true));
  ASSERT_NE(p_dev, nullptr);
  ASSERT_NE(p_reserve, nullptr);
  ASSERT_NE(p_fallback, nullptr);

  const std::vector<float> pes = {1.0f, 0.85f, 1.15f, 0.65f};
  std::mt19937 rng(991);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<uint16_t> x_bf16(e.model_dim);
  for (uint16_t& v : x_bf16) v = ref::FloatToBf16Bits(dist(rng));
  std::vector<uint16_t> logits_bf16(e.experts);
  for (uint16_t& v : logits_bf16) v = ref::FloatToBf16Bits(3.0f * dist(rng));

  const std::vector<uint16_t> out_dev =
      RunLogitsPlugin(p_dev.get(), /*rows=*/1, e.model_dim, e.experts,
                      e.hidden_dim, x_bf16, logits_bf16, pes);
  const std::vector<uint16_t> out_reserve =
      RunLogitsPlugin(p_reserve.get(), /*rows=*/1, e.model_dim, e.experts,
                      e.hidden_dim, x_bf16, logits_bf16, pes);
  const std::vector<uint16_t> out_fallback =
      RunLogitsPlugin(p_fallback.get(), /*rows=*/1, e.model_dim, e.experts,
                      e.hidden_dim, x_bf16, logits_bf16, pes);
  EXPECT_EQ(out_reserve, out_dev);
  EXPECT_EQ(out_fallback, out_dev);
}

struct ScopedC4ExtOverrides {
  ScopedC4ExtOverrides() {
    SetMoePostArenaHintForBuild(0);
    SetMoeDeviceFreeBytesForTest(-1);
    SetMoePromoteOverrideForTest(-1);
    SetMoeFinalFreeMbOverrideForTest(false, 0);
    SetMoePostAllocMbOverrideForTest(-1);
    SetMoeFailDeviceAllocForTest(false);
  }
  ~ScopedC4ExtOverrides() {
    SetMoePostArenaHintForBuild(0);
    SetMoeDeviceFreeBytesForTest(-1);
    SetMoePromoteOverrideForTest(-1);
    SetMoeFinalFreeMbOverrideForTest(false, 0);
    SetMoePostAllocMbOverrideForTest(-1);
    SetMoeFailDeviceAllocForTest(false);
  }
};

struct ScopedExtArenaLoading {
  explicit ScopedExtArenaLoading(bool enabled)
      : prev_(MoeArenaLoadingEnabled()) {
    SetMoeArenaLoadingEnabled(enabled);
  }
  ~ScopedExtArenaLoading() { SetMoeArenaLoadingEnabled(prev_); }
  bool prev_;
};

SyntheticExperts MakeExpertsWithCount(uint32_t seed, int32_t experts,
                                      int32_t model_dim, int32_t hidden_dim) {
  SyntheticExperts e;
  e.experts = experts;
  e.top_k = 2;
  e.model_dim = model_dim;
  e.hidden_dim = hidden_dim;
  e.gate = 3;
  e.per_row_scales = false;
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

  const size_t model_s_cols = static_cast<size_t>(e.model_dim) / 32;
  const size_t hidden_s_cols = static_cast<size_t>(e.hidden_dim) / 32;
  e.gate_s.resize(gate_rows * model_s_cols);
  e.up_s.resize(gate_rows * model_s_cols);
  e.down_s.resize(down_rows * hidden_s_cols);
  for (float& s : e.gate_s) s = scale_dist(rng);
  for (float& s : e.up_s) s = scale_dist(rng);
  for (float& s : e.down_s) s = scale_dist(rng);
  return e;
}

TEST(MoeExtPluginTest, PostAllocHintRoundTripAndZeroOmission) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;

  const SyntheticExperts e = MakeExperts(1901, /*per_row_scales=*/true);
  const std::vector<uint8_t> gate_w4 =
      ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), true);
  const std::vector<uint8_t> up_w4 =
      ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), true);
  const std::vector<uint8_t> down_w4 =
      ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), true);
  const SyntheticInt8Experts e8 = MakeInt8Experts(1902, /*gate=*/1);

  const std::string path_i4 = ::testing::TempDir() + "/moe_ext_hint_i4.bin";
  const std::string path_i2 = ::testing::TempDir() + "/moe_ext_hint_i2.bin";
  const std::string path_i8 = ::testing::TempDir() + "/moe_ext_hint_i8.bin";
  const MoeExpertSource src_i4 =
      WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsInt4);
  MoeExpertSource src_i2_rot =
      WriteExpertFile(path_i2, e.gate_w2, e.up_w2, e.down_w2, e.gate_s, e.up_s,
                      e.down_s, kMoeWeightsCenteredInt2);
  src_i2_rot.hidden_rot_d = 32;
  src_i2_rot.hidden_rot_q1 = 1;
  MoeExpertSource src_i8_rot =
      WriteExpertFile(path_i8, e8.gate_w, e8.up_w, e8.down_w, e8.gate_s,
                      e8.up_s, e8.down_s, kMoeWeightsInt8);
  src_i8_rot.hidden_rot_d = 32;
  src_i8_rot.hidden_rot_q1 = 1;

  auto fields_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
               p->getCapabilityInterface(
                   nvinfer1::PluginCapabilityType::kRUNTIME))
        ->getFieldsToSerialize();
  };
  auto find_hint = [&](nvinfer1::IPluginV3* p) -> const nvinfer1::PluginField* {
    const auto* fc = fields_of(p);
    for (int32_t i = 0; i < fc->nbFields; ++i) {
      if (std::strcmp(fc->fields[i].name, "post_alloc_bytes") == 0) {
        return &fc->fields[i];
      }
    }
    return nullptr;
  };
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);

  // Disable arena announcements during pure serialization round-trips so no
  // unattached plugins linger in the registry's announced queue.
  ScopedExtArenaLoading no_load(false);

  constexpr uint64_t kHint = (uint64_t{256} << 20) + 12345u;
  auto check_round_trip = [&](const char* label, nvinfer1::IPluginV3* p_zero,
                              nvinfer1::IPluginV3* p_hint, int32_t base_count) {
    SCOPED_TRACE(label);
    ASSERT_NE(p_zero, nullptr);
    ASSERT_NE(p_hint, nullptr);
    EXPECT_EQ(fields_of(p_zero)->nbFields, base_count);
    EXPECT_EQ(find_hint(p_zero), nullptr);

    const auto* fc = fields_of(p_hint);
    ASSERT_EQ(fc->nbFields, base_count + 1);
    const auto* hf = find_hint(p_hint);
    ASSERT_NE(hf, nullptr);
    EXPECT_EQ(hf->type, nvinfer1::PluginFieldType::kINT64);
    EXPECT_EQ(hf->length, 1);
    EXPECT_EQ(*static_cast<const int64_t*>(hf->data),
              static_cast<int64_t>(kHint));

    std::unique_ptr<nvinfer1::IPluginV3> cloned(p_hint->clone());
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(fields_of(cloned.get())->nbFields, base_count + 1);
    const auto* cf = find_hint(cloned.get());
    ASSERT_NE(cf, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(cf->data),
              static_cast<int64_t>(kHint));

    std::unique_ptr<nvinfer1::IPluginV3> restored(
        creator->createPlugin("moe", fc, nvinfer1::TensorRTPhase::kRUNTIME));
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(fields_of(restored.get())->nbFields, base_count + 1);
    const auto* rf = find_hint(restored.get());
    ASSERT_NE(rf, nullptr);
    EXPECT_EQ(*static_cast<const int64_t*>(rf->data),
              static_cast<int64_t>(kHint));
  };

  // Plain INT4: 20 vs 21.
  SetMoePostArenaHintForBuild(0);
  std::unique_ptr<nvinfer1::IPluginV3> p4_zero(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i4));
  SetMoePostArenaHintForBuild(kHint);
  std::unique_ptr<nvinfer1::IPluginV3> p4_hint(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i4));
  check_round_trip("plain_int4", p4_zero.get(), p4_hint.get(), 20);

  // Centered INT2 + q2 + q1 + logits_routed: 27 vs 28.
  SetMoePostArenaHintForBuild(0);
  std::unique_ptr<nvinfer1::IPluginV3> p2_zero(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2_rot,
      /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false,
      /*logits_routed=*/true));
  SetMoePostArenaHintForBuild(kHint);
  std::unique_ptr<nvinfer1::IPluginV3> p2_hint(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2_rot,
      /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false,
      /*logits_routed=*/true));
  check_round_trip("cint2_rot_logits", p2_zero.get(), p2_hint.get(), 27);

  // Centered INT2 + q2 + q1 + logits_routed + logits_fp32 (max extras):
  // 28 vs 29.
  SetMoePostArenaHintForBuild(0);
  std::unique_ptr<nvinfer1::IPluginV3> p2_fp32_zero(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2_rot,
      /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false,
      /*logits_routed=*/true, 0, true, false, /*logits_fp32=*/true));
  SetMoePostArenaHintForBuild(kHint);
  std::unique_ptr<nvinfer1::IPluginV3> p2_fp32_hint(CreateMoePlugin(
      e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src_i2_rot,
      /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false,
      /*logits_routed=*/true, 0, true, false, /*logits_fp32=*/true));
  check_round_trip("cint2_rot_logits_fp32", p2_fp32_zero.get(),
                   p2_fp32_hint.get(), 28);

  // INT8 + q2 + q1: 23 vs 24.
  SetMoePostArenaHintForBuild(0);
  std::unique_ptr<nvinfer1::IPluginV3> p8_zero(CreateMoePlugin(
      e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim, e8.gate, src_i8_rot));
  SetMoePostArenaHintForBuild(kHint);
  std::unique_ptr<nvinfer1::IPluginV3> p8_hint(CreateMoePlugin(
      e8.experts, e8.top_k, e8.model_dim, e8.hidden_dim, e8.gate, src_i8_rot));
  check_round_trip("int8_rot", p8_zero.get(), p8_hint.get(), 23);

  // Negative post_alloc_bytes fed to creator is clamped to 0 and omitted.
  const auto* base_fc = fields_of(p4_zero.get());
  std::vector<nvinfer1::PluginField> with_neg(
      base_fc->fields, base_fc->fields + base_fc->nbFields);
  const int64_t neg_val = -4096;
  with_neg.push_back(
      {"post_alloc_bytes", &neg_val, nvinfer1::PluginFieldType::kINT64, 1});
  const nvinfer1::PluginFieldCollection neg_col = {
      static_cast<int32_t>(with_neg.size()), with_neg.data()};
  std::unique_ptr<nvinfer1::IPluginV3> neg_restored(creator->createPlugin(
      "moe", &neg_col, nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(neg_restored, nullptr);
  EXPECT_EQ(fields_of(neg_restored.get())->nbFields, 20);
  EXPECT_EQ(find_hint(neg_restored.get()), nullptr);

  std::remove(path_i4.c_str());
  std::remove(path_i2.c_str());
  std::remove(path_i8.c_str());
}

TEST(MoeExtPluginTest, CostAwarePlacementAndFirstRunPromotionBitExact) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");

  // experts=16, model_dim=256, hidden_dim=512, compact scales:
  //   INT4 arena = 3,383,296 B (~3.23 MiB) -> 4 MiB granule
  //   Native INT2 arena = 1,810,432 B (~1.73 MiB) -> 2 MiB granule
  //   Widened INT2 host_cost = 3,383,296 B
  // With load capacity 4 MiB on [INT4, INT2_a, INT2_b], V2 keeps BOTH INT2
  // arenas on device (2 + 2 = 4 MiB, host_cost 3.23 MiB) and hosts INT4 even
  // though INT4 is announced first.
  const SyntheticExperts e4 = MakeExpertsWithCount(1910, 16, 256, 512);
  const SyntheticExperts e2a = MakeExpertsWithCount(1911, 16, 256, 512);
  const SyntheticExperts e2b = MakeExpertsWithCount(1912, 16, 256, 512);
  const std::vector<uint8_t> gate_w4 =
      ref::ReencodeInt2ToInt4(e4.gate_w2.data(), e4.gate_w2.size(), true);
  const std::vector<uint8_t> up_w4 =
      ref::ReencodeInt2ToInt4(e4.up_w2.data(), e4.up_w2.size(), true);
  const std::vector<uint8_t> down_w4 =
      ref::ReencodeInt2ToInt4(e4.down_w2.data(), e4.down_w2.size(), true);
  std::vector<float> gate_s4 = e4.gate_s;
  std::vector<float> up_s4 = e4.up_s;
  std::vector<float> down_s4 = e4.down_s;
  MoeHalveScales(gate_s4.data(), gate_s4.size());
  MoeHalveScales(up_s4.data(), up_s4.size());
  MoeHalveScales(down_s4.data(), down_s4.size());

  const std::string path_ref = ::testing::TempDir() + "/moe_ext_c4_i4_ref.bin";
  const std::string path_i4 = ::testing::TempDir() + "/moe_ext_c4_i4.bin";
  const std::string path_i2a = ::testing::TempDir() + "/moe_ext_c4_i2a.bin";
  const std::string path_i2b = ::testing::TempDir() + "/moe_ext_c4_i2b.bin";
  const MoeExpertSource src_ref =
      WriteExpertFile(path_ref, gate_w4, up_w4, down_w4, gate_s4, up_s4,
                      down_s4, kMoeWeightsInt4);
  const MoeExpertSource src_i4 =
      WriteExpertFile(path_i4, gate_w4, up_w4, down_w4, gate_s4, up_s4, down_s4,
                      kMoeWeightsInt4);
  const MoeExpertSource src_i2a =
      WriteExpertFile(path_i2a, e2a.gate_w2, e2a.up_w2, e2a.down_w2, e2a.gate_s,
                      e2a.up_s, e2a.down_s, kMoeWeightsCenteredInt2);
  const MoeExpertSource src_i2b =
      WriteExpertFile(path_i2b, e2b.gate_w2, e2b.up_w2, e2b.down_w2, e2b.gate_s,
                      e2b.up_s, e2b.down_s, kMoeWeightsCenteredInt2);

  std::vector<float> pes(e4.experts);
  for (int i = 0; i < e4.experts; ++i) pes[i] = 0.8f + 0.02f * i;

  auto make_inputs = [&](int32_t rows, std::vector<uint16_t>* x_bf16,
                         std::vector<int32_t>* top_idx,
                         std::vector<float>* top_w) {
    std::mt19937 rng(1920 + rows);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
    x_bf16->resize(static_cast<size_t>(rows) * e4.model_dim);
    for (uint16_t& v : *x_bf16) v = ref::FloatToBf16Bits(dist(rng));
    top_idx->resize(static_cast<size_t>(rows) * e4.top_k);
    top_w->resize(static_cast<size_t>(rows) * e4.top_k);
    for (int32_t r = 0; r < rows; ++r) {
      (*top_idx)[r * e4.top_k + 0] = r % e4.experts;
      (*top_idx)[r * e4.top_k + 1] = (r * 3 + 5) % e4.experts;
      (*top_w)[r * e4.top_k + 0] = 0.6f;
      (*top_w)[r * e4.top_k + 1] = 0.4f;
    }
  };
  std::vector<uint16_t> x_1, x_128;
  std::vector<int32_t> idx_1, idx_128;
  std::vector<float> w_1, w_128;
  make_inputs(1, &x_1, &idx_1, &w_1);
  make_inputs(128, &x_128, &idx_128, &w_128);

  // Forced-host reference baseline: warms CUDA modules and verifies forced host
  // arenas are never promoted on uncaptured enqueue.
  std::vector<uint16_t> out_ref_1, out_ref_128;
  size_t ref_int4_bytes = 0;
  {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "host");
    size_t d0 = 0, h0 = 0, d1 = 0, h1 = 0;
    MoeArenaBytes(&d0, &h0);
    std::unique_ptr<nvinfer1::IPluginV3> p_ref(CreateMoePlugin(
        e4.experts, e4.top_k, e4.model_dim, e4.hidden_dim, e4.gate, src_ref));
    ASSERT_NE(p_ref, nullptr);
    out_ref_1 = RunPlainPlugin(p_ref.get(), 1, e4.model_dim, e4.top_k,
                               e4.experts, e4.hidden_dim, x_1, w_1, idx_1, pes);
    out_ref_128 =
        RunPlainPlugin(p_ref.get(), 128, e4.model_dim, e4.top_k, e4.experts,
                       e4.hidden_dim, x_128, w_128, idx_128, pes);
    MoeArenaBytes(&d1, &h1);
    ref_int4_bytes = h1 - h0;
    ASSERT_GT(ref_int4_bytes, 0u);
    LiteRtNvidiaMoeArena ref_arena{};
    bool ref_dev = true;
    ASSERT_TRUE(LoadMoeArena(src_ref, e4.experts, e4.model_dim, e4.hidden_dim,
                             &ref_arena, &ref_dev));
    EXPECT_FALSE(ref_dev);
    EXPECT_EQ(ref_arena.host_memory, 1);
  }

  // Cost-aware V2 batch: hint 512 MiB -> post_alloc = 512 + 64 + 256 = 832 MiB
  // (above default 512 MiB headroom); injected free = 836 MiB -> capacity =
  // 4 MiB. Leave LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB unset so promotion stays
  // enabled per Amendment A1.2.
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
  ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  ASSERT_NE(creator, nullptr);
  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };

  constexpr uint64_t kHint = uint64_t{512} << 20;
  SetMoePostArenaHintForBuild(kHint);
  std::unique_ptr<nvinfer1::IPluginV3> b_i4(CreateMoePlugin(
      e4.experts, e4.top_k, e4.model_dim, e4.hidden_dim, e4.gate, src_i4));
  std::unique_ptr<nvinfer1::IPluginV3> b_i2a(
      CreateMoePlugin(e2a.experts, e2a.top_k, e2a.model_dim, e2a.hidden_dim,
                      e2a.gate, src_i2a));
  std::unique_ptr<nvinfer1::IPluginV3> b_i2b(
      CreateMoePlugin(e2b.experts, e2b.top_k, e2b.model_dim, e2b.hidden_dim,
                      e2b.gate, src_i2b));
  SetMoePostArenaHintForBuild(0);
  ASSERT_NE(b_i4, nullptr);
  ASSERT_NE(b_i2a, nullptr);
  ASSERT_NE(b_i2b, nullptr);

  // Announce in order [INT4, INT2_a, INT2_b].
  std::unique_ptr<nvinfer1::IPluginV3> rt_i4(creator->createPlugin(
      "moe", runtime_of(b_i4.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> rt_i2a(creator->createPlugin(
      "moe", runtime_of(b_i2a.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  std::unique_ptr<nvinfer1::IPluginV3> rt_i2b(creator->createPlugin(
      "moe", runtime_of(b_i2b.get())->getFieldsToSerialize(),
      nvinfer1::TensorRTPhase::kRUNTIME));
  ASSERT_NE(rt_i4, nullptr);
  ASSERT_NE(rt_i2a, nullptr);
  ASSERT_NE(rt_i2b, nullptr);

  size_t dev_before_load = 0, host_before_load = 0;
  MoeArenaBytes(&dev_before_load, &host_before_load);
  SetMoeDeviceFreeBytesForTest(int64_t{836} << 20);
  std::unique_ptr<nvinfer1::IPluginV3> attached_i4(
      runtime_of(rt_i4.get())->attachToContext(nullptr));
  ASSERT_NE(attached_i4, nullptr);

  // Inspect pre-promotion placement via MoeArenaBytes (LoadMoeArena would close
  // the batch unpromoted).
  size_t dev_bytes_before = 0, host_bytes_before = 0;
  MoeArenaBytes(&dev_bytes_before, &host_bytes_before);
  EXPECT_EQ(host_bytes_before - host_before_load, ref_int4_bytes);
  EXPECT_GT(dev_bytes_before, dev_before_load);
  EXPECT_LT(dev_bytes_before - dev_before_load, 2 * ref_int4_bytes);

  auto run_attached = [&](nvinfer1::IPluginV3* attached, int32_t rows,
                          const std::vector<uint16_t>& x_bf16,
                          const std::vector<float>& top_w,
                          const std::vector<int32_t>& top_idx, bool capture) {
    auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        attached->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kBUILD));
    auto* art = runtime_of(attached);
    nvinfer1::DynamicPluginTensorDesc dyn_in[4] = {};
    dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, e4.model_dim};
    dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
    dyn_in[0].max = dyn_in[0].desc.dims;
    dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, e4.top_k};
    dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[1].max = dyn_in[1].desc.dims;
    dyn_in[2].desc.dims = nvinfer1::Dims3{1, rows, e4.top_k};
    dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
    dyn_in[2].max = dyn_in[2].desc.dims;
    dyn_in[3].desc.dims = nvinfer1::Dims{1, {e4.experts}};
    dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[3].max = dyn_in[3].desc.dims;
    nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
    nvinfer1::PluginTensorDesc descs[4] = {dyn_in[0].desc, dyn_in[1].desc,
                                           dyn_in[2].desc, dyn_in[3].desc};
    EXPECT_EQ(art->onShapeChange(descs, 4, &dyn_out.desc, 1), 0);
    const size_t ws_bytes = build->getWorkspaceSize(dyn_in, 4, &dyn_out, 1);
    EXPECT_GT(ws_bytes, 0u);

    auto d_x = ToDevice(x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
    auto d_w = ToDevice(top_w.data(), top_w.size() * sizeof(float));
    auto d_i = ToDevice(top_idx.data(), top_idx.size() * sizeof(int32_t));
    auto d_pes = ToDevice(pes.data(), pes.size() * sizeof(float));
    auto d_ws = ToDevice(nullptr, ws_bytes);
    auto d_out = ToDevice(nullptr, x_bf16.size() * sizeof(uint16_t));
    const void* ptrs[4] = {d_x.get(), d_w.get(), d_i.get(), d_pes.get()};
    void* outs[1] = {d_out.get()};

    if (capture) {
      cudaStream_t stream = nullptr;
      EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      EXPECT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      EXPECT_EQ(
          art->enqueue(descs, &dyn_out.desc, ptrs, outs, d_ws.get(), stream),
          0);
      cudaGraph_t graph = nullptr;
      EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      if (graph != nullptr) {
        EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        if (exec != nullptr) {
          EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
          EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
          cudaGraphExecDestroy(exec);
        }
        cudaGraphDestroy(graph);
      }
      cudaStreamDestroy(stream);
    } else {
      EXPECT_EQ(
          art->enqueue(descs, &dyn_out.desc, ptrs, outs, d_ws.get(), nullptr),
          0);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }

    std::vector<uint16_t> out(x_bf16.size());
    EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  };

  // Signed negative final_free_mb = -128 allows promotion even when injected
  // free (1 MiB) is smaller than the 4 MiB arena. First uncaptured enqueue
  // promotes INT4 to device with bit-identical output.
  SetMoePromoteOverrideForTest(1);
  SetMoeFinalFreeMbOverrideForTest(true, -128);
  SetMoeDeviceFreeBytesForTest(int64_t{1} << 20);

  const std::vector<uint16_t> out_after_1 =
      run_attached(attached_i4.get(), 1, x_1, w_1, idx_1, /*capture=*/false);
  const std::vector<uint16_t> out_after_128 = run_attached(
      attached_i4.get(), 128, x_128, w_128, idx_128, /*capture=*/false);
  const std::vector<uint16_t> out_cap_1 =
      run_attached(attached_i4.get(), 1, x_1, w_1, idx_1, /*capture=*/true);
  size_t dev_bytes_after = 0, host_bytes_after = 0;
  MoeArenaBytes(&dev_bytes_after, &host_bytes_after);

  LiteRtNvidiaMoeArena a_i4{}, a_i2a{}, a_i2b{};
  bool dev_i4 = false, dev_i2a = false, dev_i2b = false;
  ASSERT_TRUE(LoadMoeArena(src_i4, e4.experts, e4.model_dim, e4.hidden_dim,
                           &a_i4, &dev_i4));
  ASSERT_TRUE(LoadMoeArena(src_i2a, e2a.experts, e2a.model_dim, e2a.hidden_dim,
                           &a_i2a, &dev_i2a));
  ASSERT_TRUE(LoadMoeArena(src_i2b, e2b.experts, e2b.model_dim, e2b.hidden_dim,
                           &a_i2b, &dev_i2b));
  EXPECT_TRUE(dev_i4);
  EXPECT_EQ(a_i4.host_memory, 0);
  EXPECT_EQ(a_i4.weight_bits, 4);
  EXPECT_TRUE(dev_i2a);
  EXPECT_EQ(a_i2a.weight_bits, 2);
  EXPECT_TRUE(dev_i2b);
  EXPECT_EQ(a_i2b.weight_bits, 2);
  EXPECT_EQ(dev_bytes_after - dev_bytes_before, ref_int4_bytes);
  EXPECT_EQ(host_bytes_before - host_bytes_after, ref_int4_bytes);
  EXPECT_EQ(out_after_1, out_ref_1);
  EXPECT_EQ(out_after_128, out_ref_128);
  EXPECT_EQ(out_cap_1, out_ref_1);

  double energy = 0.0;
  for (uint16_t bits : out_after_128) {
    const float v = ref::Bf16BitsToFloat(bits);
    ASSERT_TRUE(std::isfinite(v));
    energy += std::fabs(v);
  }
  EXPECT_GT(energy, 1e-2);

  std::remove(path_ref.c_str());
  std::remove(path_i4.c_str());
  std::remove(path_i2a.c_str());
  std::remove(path_i2b.c_str());
}

// Helper for Amendment A1.5 promotion-rule tests: writes an INT4 arena file for
// experts=16, model_dim=256, hidden_dim=512 (~3.23 MiB, 4 MiB granule).
MoeExpertSource WriteInt4TestArena(const std::string& path, uint32_t seed) {
  const SyntheticExperts e = MakeExpertsWithCount(seed, 16, 256, 512);
  const std::vector<uint8_t> g4 =
      ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), true);
  const std::vector<uint8_t> u4 =
      ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), true);
  const std::vector<uint8_t> d4 =
      ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), true);
  std::vector<float> gs = e.gate_s;
  std::vector<float> us = e.up_s;
  std::vector<float> ds = e.down_s;
  MoeHalveScales(gs.data(), gs.size());
  MoeHalveScales(us.data(), us.size());
  MoeHalveScales(ds.data(), ds.size());
  return WriteExpertFile(path, g4, u4, d4, gs, us, ds, kMoeWeightsInt4);
}

std::unique_ptr<nvinfer1::IPluginV3> DeserializeInt4PlainPlugin(
    const MoeExpertSource& src, uint64_t post_alloc_hint) {
  auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
      getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
  EXPECT_NE(creator, nullptr);
  if (creator == nullptr) return nullptr;
  SetMoePostArenaHintForBuild(post_alloc_hint);
  std::unique_ptr<nvinfer1::IPluginV3> built(
      CreateMoePlugin(/*experts=*/16, /*top_k=*/2, /*model_dim=*/256,
                      /*hidden_dim=*/512, /*gate=*/3, src));
  SetMoePostArenaHintForBuild(0);
  EXPECT_NE(built, nullptr);
  if (built == nullptr) return nullptr;
  auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      built->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  return std::unique_ptr<nvinfer1::IPluginV3>(creator->createPlugin(
      "moe", rt->getFieldsToSerialize(), nvinfer1::TensorRTPhase::kRUNTIME));
}

struct PromoDecodeBuffers {
  static constexpr int32_t kExperts = 16;
  static constexpr int32_t kTopK = 2;
  static constexpr int32_t kDim = 256;
  static constexpr int32_t kHidden = 512;
  static constexpr int32_t kRows = 1;

  std::vector<uint16_t> x;
  std::vector<float> top_w;
  std::vector<int32_t> top_idx;
  std::vector<float> pes;
  DeviceBytes d_x, d_w, d_i, d_pes, d_ws, d_out;
  nvinfer1::PluginTensorDesc descs[4]{};
  nvinfer1::PluginTensorDesc out_desc{};
  const void* in_ptrs[4]{};
  void* out_ptrs[1]{};
  size_t out_bytes = 0;

  void Init(nvinfer1::IPluginV3* attached, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
    x.resize(kRows * kDim);
    for (uint16_t& v : x) v = ref::FloatToBf16Bits(dist(rng));
    top_w = {0.6f, 0.4f};
    top_idx = {3, 11};
    pes.resize(kExperts);
    for (int i = 0; i < kExperts; ++i) pes[i] = 0.8f + 0.02f * i;

    auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        attached->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kBUILD));
    auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        attached->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kRUNTIME));
    nvinfer1::DynamicPluginTensorDesc dyn_in[4] = {};
    dyn_in[0].desc.dims = nvinfer1::Dims3{1, kRows, kDim};
    dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
    dyn_in[0].max = dyn_in[0].desc.dims;
    dyn_in[1].desc.dims = nvinfer1::Dims3{1, kRows, kTopK};
    dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[1].max = dyn_in[1].desc.dims;
    dyn_in[2].desc.dims = nvinfer1::Dims3{1, kRows, kTopK};
    dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
    dyn_in[2].max = dyn_in[2].desc.dims;
    dyn_in[3].desc.dims = nvinfer1::Dims{1, {kExperts}};
    dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[3].max = dyn_in[3].desc.dims;
    nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
    for (int i = 0; i < 4; ++i) descs[i] = dyn_in[i].desc;
    out_desc = dyn_out.desc;
    EXPECT_EQ(rt->onShapeChange(descs, 4, &out_desc, 1), 0);
    const size_t ws_bytes = build->getWorkspaceSize(dyn_in, 4, &dyn_out, 1);
    EXPECT_GT(ws_bytes, 0u);

    out_bytes = x.size() * sizeof(uint16_t);
    d_x = ToDevice(x.data(), out_bytes);
    d_w = ToDevice(top_w.data(), top_w.size() * sizeof(float));
    d_i = ToDevice(top_idx.data(), top_idx.size() * sizeof(int32_t));
    d_pes = ToDevice(pes.data(), pes.size() * sizeof(float));
    d_ws = ToDevice(nullptr, ws_bytes);
    d_out = ToDevice(nullptr, out_bytes);
    in_ptrs[0] = d_x.get();
    in_ptrs[1] = d_w.get();
    in_ptrs[2] = d_i.get();
    in_ptrs[3] = d_pes.get();
    out_ptrs[0] = d_out.get();
  }

  std::vector<uint16_t> ReadOut() const {
    std::vector<uint16_t> out(x.size());
    EXPECT_EQ(
        cudaMemcpy(out.data(), d_out.get(), out_bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    return out;
  }
};

TEST(MoeExtPluginTest, PromotionSkippedWhenFirstEnqueueIsCaptured) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
  ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);

  const std::string p0 = ::testing::TempDir() + "/moe_ext_a1_cap_first_0.bin";
  const std::string p1 = ::testing::TempDir() + "/moe_ext_a1_cap_first_1.bin";
  const MoeExpertSource s0 = WriteInt4TestArena(p0, 2001);
  const MoeExpertSource s1 = WriteInt4TestArena(p1, 2002);

  // Hint 512 MiB -> biased post_alloc 832 MiB; load free 836 MiB -> capacity
  // 4 MiB -> arena 0 on device (4 MiB granule), arena 1 on host.
  constexpr uint64_t kHint = uint64_t{512} << 20;
  auto rt0 = DeserializeInt4PlainPlugin(s0, kHint);
  auto rt1 = DeserializeInt4PlainPlugin(s1, kHint);
  ASSERT_NE(rt0, nullptr);
  ASSERT_NE(rt1, nullptr);

  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };

  size_t dev_before = 0, host_before = 0;
  MoeArenaBytes(&dev_before, &host_before);
  SetMoeDeviceFreeBytesForTest(int64_t{836} << 20);
  std::unique_ptr<nvinfer1::IPluginV3> a0(
      runtime_of(rt0.get())->attachToContext(nullptr));
  std::unique_ptr<nvinfer1::IPluginV3> a1(
      runtime_of(rt1.get())->attachToContext(nullptr));
  ASSERT_NE(a0, nullptr);
  ASSERT_NE(a1, nullptr);

  size_t dev_loaded = 0, host_loaded = 0;
  MoeArenaBytes(&dev_loaded, &host_loaded);
  EXPECT_GT(dev_loaded, dev_before);
  EXPECT_GT(host_loaded, host_before);
  EXPECT_EQ(dev_loaded - dev_before, host_loaded - host_before);

  PromoDecodeBuffers bufs;
  bufs.Init(a1.get(), 2003);

  // First enqueue is inside a ThreadLocal capture: must close batch unpromoted.
  SetMoePromoteOverrideForTest(1);
  SetMoeFinalFreeMbOverrideForTest(true, 0);
  SetMoeDeviceFreeBytesForTest(int64_t{512} << 20);
  cudaStream_t cap_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(
      cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  EXPECT_EQ(
      runtime_of(a1.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                    bufs.out_ptrs, bufs.d_ws.get(), cap_stream),
      0);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  ASSERT_NE(exec, nullptr);

  // Launch the captured graph once before any uncaptured enqueue.
  ASSERT_EQ(cudaMemsetAsync(bufs.d_out.get(), 0xff, bufs.out_bytes, cap_stream),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, cap_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
  const std::vector<uint16_t> y_cap_first = bufs.ReadOut();

  // Subsequent uncaptured enqueue with plentiful injected free memory must NOT
  // promote or free the host pointers the kept graph references.
  ASSERT_EQ(cudaMemset(bufs.d_out.get(), 0xaa, bufs.out_bytes), cudaSuccess);
  EXPECT_EQ(
      runtime_of(a1.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                    bufs.out_ptrs, bufs.d_ws.get(), nullptr),
      0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const std::vector<uint16_t> y_eager = bufs.ReadOut();

  size_t dev_after = 0, host_after = 0;
  MoeArenaBytes(&dev_after, &host_after);
  EXPECT_EQ(dev_after, dev_loaded);
  EXPECT_EQ(host_after, host_loaded);

  // Replay the kept cudaGraphExec_t AFTER the uncaptured enqueue: must still
  // read valid host memory and match eager output bit-for-bit.
  ASSERT_EQ(cudaMemsetAsync(bufs.d_out.get(), 0x55, bufs.out_bytes, cap_stream),
            cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, cap_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
  const std::vector<uint16_t> y_cap_replay = bufs.ReadOut();

  EXPECT_EQ(y_cap_first, y_eager);
  EXPECT_EQ(y_cap_replay, y_eager);

  LiteRtNvidiaMoeArena info1{};
  bool dev1 = true;
  ASSERT_TRUE(LoadMoeArena(s1, 16, 256, 512, &info1, &dev1));
  EXPECT_FALSE(dev1);
  EXPECT_EQ(info1.host_memory, 1);

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(cap_stream);
  std::remove(p0.c_str());
  std::remove(p1.c_str());
}

TEST(MoeExtPluginTest, PromotionOnUncapturedFirstEnqueueThenCapture) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
  ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);

  const std::string p0 = ::testing::TempDir() + "/moe_ext_a1_uncap_first_0.bin";
  const std::string p1 = ::testing::TempDir() + "/moe_ext_a1_uncap_first_1.bin";
  const MoeExpertSource s0 = WriteInt4TestArena(p0, 2011);
  const MoeExpertSource s1 = WriteInt4TestArena(p1, 2012);

  constexpr uint64_t kHint = uint64_t{512} << 20;
  auto rt0 = DeserializeInt4PlainPlugin(s0, kHint);
  auto rt1 = DeserializeInt4PlainPlugin(s1, kHint);
  ASSERT_NE(rt0, nullptr);
  ASSERT_NE(rt1, nullptr);

  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };

  size_t dev_before = 0, host_before = 0;
  MoeArenaBytes(&dev_before, &host_before);
  SetMoeDeviceFreeBytesForTest(int64_t{836} << 20);
  std::unique_ptr<nvinfer1::IPluginV3> a0(
      runtime_of(rt0.get())->attachToContext(nullptr));
  std::unique_ptr<nvinfer1::IPluginV3> a1(
      runtime_of(rt1.get())->attachToContext(nullptr));
  ASSERT_NE(a0, nullptr);
  ASSERT_NE(a1, nullptr);

  size_t dev_loaded = 0, host_loaded = 0;
  MoeArenaBytes(&dev_loaded, &host_loaded);
  EXPECT_GT(dev_loaded, dev_before);
  EXPECT_GT(host_loaded, host_before);
  EXPECT_EQ(dev_loaded - dev_before, host_loaded - host_before);

  PromoDecodeBuffers bufs;
  bufs.Init(a1.get(), 2013);

  // First enqueue is uncaptured: promotes arena 1 to device.
  SetMoePromoteOverrideForTest(1);
  SetMoeFinalFreeMbOverrideForTest(true, 64);
  SetMoeDeviceFreeBytesForTest(int64_t{512} << 20);
  ASSERT_EQ(cudaMemset(bufs.d_out.get(), 0xff, bufs.out_bytes), cudaSuccess);
  EXPECT_EQ(
      runtime_of(a1.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                    bufs.out_ptrs, bufs.d_ws.get(), nullptr),
      0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const std::vector<uint16_t> y_eager = bufs.ReadOut();

  size_t dev_promoted = 0, host_promoted = 0;
  MoeArenaBytes(&dev_promoted, &host_promoted);
  EXPECT_EQ(dev_promoted - dev_loaded, host_loaded - host_before);
  EXPECT_EQ(host_promoted, host_before);

  LiteRtNvidiaMoeArena info1{};
  bool dev1 = false;
  ASSERT_TRUE(LoadMoeArena(s1, 16, 256, 512, &info1, &dev1));
  EXPECT_TRUE(dev1);
  EXPECT_EQ(info1.host_memory, 0);

  // Capture a graph after promotion and replay twice; placement does not
  // change.
  cudaStream_t cap_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(
      cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal),
      cudaSuccess);
  EXPECT_EQ(
      runtime_of(a1.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                    bufs.out_ptrs, bufs.d_ws.get(), cap_stream),
      0);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int rep = 0; rep < 2; ++rep) {
    ASSERT_EQ(cudaMemsetAsync(bufs.d_out.get(), 0x33 + rep, bufs.out_bytes,
                              cap_stream),
              cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, cap_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
    EXPECT_EQ(bufs.ReadOut(), y_eager) << "rep=" << rep;
  }

  size_t dev_final = 0, host_final = 0;
  MoeArenaBytes(&dev_final, &host_final);
  EXPECT_EQ(dev_final, dev_promoted);
  EXPECT_EQ(host_final, host_promoted);

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(cap_stream);
  std::remove(p0.c_str());
  std::remove(p1.c_str());
}

TEST(MoeExtPluginTest, ExplicitReserveIsFinalAndIgnoresHint) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
  ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", "16");

  const std::string p0 = ::testing::TempDir() + "/moe_ext_a1_res_0.bin";
  const std::string p1 = ::testing::TempDir() + "/moe_ext_a1_res_1.bin";
  const std::string p2 = ::testing::TempDir() + "/moe_ext_a1_res_2.bin";
  const MoeExpertSource s0 = WriteInt4TestArena(p0, 2021);
  const MoeExpertSource s1 = WriteInt4TestArena(p1, 2022);
  const MoeExpertSource s2 = WriteInt4TestArena(p2, 2023);

  // Huge 512 MiB hint (biased 832 MiB) must be ignored under explicit 16 MiB
  // reserve: injected free 24 MiB -> capacity 8 MiB -> 2 arenas on device
  // (4 MiB granule each) and 1 arena on host.
  constexpr uint64_t kHugeHint = uint64_t{512} << 20;
  auto rt0 = DeserializeInt4PlainPlugin(s0, kHugeHint);
  auto rt1 = DeserializeInt4PlainPlugin(s1, kHugeHint);
  auto rt2 = DeserializeInt4PlainPlugin(s2, kHugeHint);
  ASSERT_NE(rt0, nullptr);
  ASSERT_NE(rt1, nullptr);
  ASSERT_NE(rt2, nullptr);

  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };

  size_t dev_before = 0, host_before = 0;
  MoeArenaBytes(&dev_before, &host_before);
  SetMoeDeviceFreeBytesForTest(int64_t{24} << 20);
  std::unique_ptr<nvinfer1::IPluginV3> a0(
      runtime_of(rt0.get())->attachToContext(nullptr));
  std::unique_ptr<nvinfer1::IPluginV3> a2(
      runtime_of(rt2.get())->attachToContext(nullptr));
  ASSERT_NE(a0, nullptr);
  ASSERT_NE(a2, nullptr);

  size_t dev_loaded = 0, host_loaded = 0;
  MoeArenaBytes(&dev_loaded, &host_loaded);
  const size_t one_arena = host_loaded - host_before;
  EXPECT_GT(one_arena, 0u);
  EXPECT_EQ(dev_loaded - dev_before, 2 * one_arena);

  // Uncaptured first enqueue with plentiful free memory must NOT promote even
  // after LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB is unset.
  PromoDecodeBuffers bufs;
  bufs.Init(a2.get(), 2024);
  SetMoePromoteOverrideForTest(1);
  SetMoeFinalFreeMbOverrideForTest(true, 0);
  SetMoeDeviceFreeBytesForTest(int64_t{512} << 20);
  {
    ScopedEnv unset_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);
    EXPECT_EQ(
        runtime_of(a2.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                      bufs.out_ptrs, bufs.d_ws.get(), nullptr),
        0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  size_t dev_after = 0, host_after = 0;
  MoeArenaBytes(&dev_after, &host_after);
  EXPECT_EQ(dev_after, dev_loaded);
  EXPECT_EQ(host_after, host_loaded);

  LiteRtNvidiaMoeArena i0{}, i1{}, i2{};
  bool d0 = false, d1 = false, d2 = true;
  ASSERT_TRUE(LoadMoeArena(s0, 16, 256, 512, &i0, &d0));
  ASSERT_TRUE(LoadMoeArena(s1, 16, 256, 512, &i1, &d1));
  ASSERT_TRUE(LoadMoeArena(s2, 16, 256, 512, &i2, &d2));
  EXPECT_TRUE(d0);
  EXPECT_TRUE(d1);
  EXPECT_FALSE(d2);
  EXPECT_EQ(i2.host_memory, 1);

  std::remove(p0.c_str());
  std::remove(p1.c_str());
  std::remove(p2.c_str());
}

TEST(MoeExtPluginTest, LoadMoeArenaFreezesPlacement) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
  ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);

  const std::string p0 = ::testing::TempDir() + "/moe_ext_a1_freeze_0.bin";
  const std::string p1 = ::testing::TempDir() + "/moe_ext_a1_freeze_1.bin";
  const MoeExpertSource s0 = WriteInt4TestArena(p0, 2031);
  const MoeExpertSource s1 = WriteInt4TestArena(p1, 2032);

  constexpr uint64_t kHint = uint64_t{512} << 20;
  auto rt0 = DeserializeInt4PlainPlugin(s0, kHint);
  auto rt1 = DeserializeInt4PlainPlugin(s1, kHint);
  ASSERT_NE(rt0, nullptr);
  ASSERT_NE(rt1, nullptr);

  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };

  SetMoeDeviceFreeBytesForTest(int64_t{836} << 20);
  std::unique_ptr<nvinfer1::IPluginV3> a0(
      runtime_of(rt0.get())->attachToContext(nullptr));
  std::unique_ptr<nvinfer1::IPluginV3> a1(
      runtime_of(rt1.get())->attachToContext(nullptr));
  ASSERT_NE(a0, nullptr);
  ASSERT_NE(a1, nullptr);

  // Calling LoadMoeArena before any enqueue freezes the batch unpromoted.
  LiteRtNvidiaMoeArena saved_pieces{};
  bool saved_on_device = true;
  ASSERT_TRUE(LoadMoeArena(s1, 16, 256, 512, &saved_pieces, &saved_on_device));
  ASSERT_FALSE(saved_on_device);
  ASSERT_EQ(saved_pieces.host_memory, 1);
  const uint64_t checksum_before =
      ArenaPiecesChecksum(saved_pieces, /*on_device=*/false, 16, 256, 512);

  size_t dev_loaded = 0, host_loaded = 0;
  MoeArenaBytes(&dev_loaded, &host_loaded);

  PromoDecodeBuffers bufs;
  bufs.Init(a1.get(), 2033);
  SetMoePromoteOverrideForTest(1);
  SetMoeFinalFreeMbOverrideForTest(true, 0);
  SetMoeDeviceFreeBytesForTest(int64_t{512} << 20);
  EXPECT_EQ(
      runtime_of(a1.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                    bufs.out_ptrs, bufs.d_ws.get(), nullptr),
      0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  size_t dev_after = 0, host_after = 0;
  MoeArenaBytes(&dev_after, &host_after);
  EXPECT_EQ(dev_after, dev_loaded);
  EXPECT_EQ(host_after, host_loaded);

  // The previously returned pointers must still read back identical bytes.
  EXPECT_EQ(
      ArenaPiecesChecksum(saved_pieces, /*on_device=*/false, 16, 256, 512),
      checksum_before);

  LiteRtNvidiaMoeArena after_pieces{};
  bool after_on_device = true;
  ASSERT_TRUE(LoadMoeArena(s1, 16, 256, 512, &after_pieces, &after_on_device));
  EXPECT_FALSE(after_on_device);
  EXPECT_EQ(after_pieces.host_memory, 1);

  std::remove(p0.c_str());
  std::remove(p1.c_str());
}

TEST(MoeExtPluginTest, FallbackArenaIsNotPromoted) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC4ExtOverrides overrides;
  ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
  ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);

  const std::string p0 = ::testing::TempDir() + "/moe_ext_a1_fallback_0.bin";
  const MoeExpertSource s0 = WriteInt4TestArena(p0, 2041);

  // Automatic placement with a hint and plenty of free memory so the planner
  // selects device, while SetMoeFailDeviceAllocForTest forces host fallback.
  constexpr uint64_t kHint = uint64_t{64} << 20;
  auto rt0 = DeserializeInt4PlainPlugin(s0, kHint);
  ASSERT_NE(rt0, nullptr);

  auto runtime_of = [](nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  };

  size_t dev_before = 0, host_before = 0;
  MoeArenaBytes(&dev_before, &host_before);
  SetMoeDeviceFreeBytesForTest(int64_t{1024} << 20);
  SetMoeFailDeviceAllocForTest(true);
  std::unique_ptr<nvinfer1::IPluginV3> a0(
      runtime_of(rt0.get())->attachToContext(nullptr));
  SetMoeFailDeviceAllocForTest(false);
  ASSERT_NE(a0, nullptr);

  size_t dev_loaded = 0, host_loaded = 0;
  MoeArenaBytes(&dev_loaded, &host_loaded);
  EXPECT_EQ(dev_loaded, dev_before);
  EXPECT_GT(host_loaded, host_before);

  // With device allocation working again, the fallen-back arena must stay on
  // host at first uncaptured enqueue.
  PromoDecodeBuffers bufs;
  bufs.Init(a0.get(), 2042);
  SetMoePromoteOverrideForTest(1);
  SetMoeFinalFreeMbOverrideForTest(true, 0);
  SetMoeDeviceFreeBytesForTest(int64_t{1024} << 20);
  EXPECT_EQ(
      runtime_of(a0.get())->enqueue(bufs.descs, &bufs.out_desc, bufs.in_ptrs,
                                    bufs.out_ptrs, bufs.d_ws.get(), nullptr),
      0);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  size_t dev_after = 0, host_after = 0;
  MoeArenaBytes(&dev_after, &host_after);
  EXPECT_EQ(dev_after, dev_loaded);
  EXPECT_EQ(host_after, host_loaded);

  LiteRtNvidiaMoeArena info0{};
  bool dev0 = true;
  ASSERT_TRUE(LoadMoeArena(s0, 16, 256, 512, &info0, &dev0));
  EXPECT_FALSE(dev0);
  EXPECT_EQ(info0.host_memory, 1);

  std::remove(p0.c_str());
}

struct ScopedC8ExtOverrides {
  ScopedC8ExtOverrides() { Reset(); }
  ~ScopedC8ExtOverrides() { Reset(); }
  static void Reset() {
    SetMoePostArenaHintForBuild(0);
    SetMoeDeviceFreeBytesForTest(-1);
    SetMoePromoteOverrideForTest(-1);
    SetMoeFinalFreeMbOverrideForTest(false, 0);
    SetMoePostAllocMbOverrideForTest(-1);
    SetMoeHostStagingOverrideForTest(-1);
    SetMoeStageSlotsOverrideForTest(-1);
    SetMoeStageStickyOverrideForTest(-1);
    SetMoeFailDeviceAllocForTest(false);
  }
};

std::vector<uint16_t> RunAttachedPluginWithOptionalCapture(
    nvinfer1::IPluginV3* attached, bool logits_routed, int32_t rows,
    int32_t model_dim, int32_t top_k, int32_t experts, int32_t hidden_dim,
    const std::vector<uint16_t>& x_bf16, const std::vector<float>* top_w,
    const std::vector<int32_t>* top_idx,
    const std::vector<uint16_t>* logits_bf16,
    const std::vector<float>& per_expert_scale, int32_t rot_d,
    const std::vector<float>* q2, const std::vector<float>* q1, bool capture) {
  auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
      attached->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  auto* art = static_cast<nvinfer1::IPluginV3OneRuntime*>(
      attached->getCapabilityInterface(
          nvinfer1::PluginCapabilityType::kRUNTIME));
  const int base_in = logits_routed ? 3 : 4;
  const int num_in =
      base_in + (q2 != nullptr ? 1 : 0) + (q1 != nullptr ? 1 : 0);
  std::vector<nvinfer1::DynamicPluginTensorDesc> dyn_in(num_in);
  dyn_in[0].desc.dims = nvinfer1::Dims3{1, rows, model_dim};
  dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
  dyn_in[0].max = dyn_in[0].desc.dims;
  if (logits_routed) {
    dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, experts};
    dyn_in[1].desc.type = nvinfer1::DataType::kBF16;
    dyn_in[1].max = dyn_in[1].desc.dims;
    dyn_in[2].desc.dims = nvinfer1::Dims{1, {experts}};
    dyn_in[2].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[2].max = dyn_in[2].desc.dims;
  } else {
    dyn_in[1].desc.dims = nvinfer1::Dims3{1, rows, top_k};
    dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[1].max = dyn_in[1].desc.dims;
    dyn_in[2].desc.dims = nvinfer1::Dims3{1, rows, top_k};
    dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
    dyn_in[2].max = dyn_in[2].desc.dims;
    dyn_in[3].desc.dims = nvinfer1::Dims{1, {experts}};
    dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[3].max = dyn_in[3].desc.dims;
  }
  if (q2 != nullptr) {
    dyn_in[base_in].desc.dims = nvinfer1::Dims2{rot_d, rot_d};
    dyn_in[base_in].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[base_in].max = dyn_in[base_in].desc.dims;
  }
  if (q1 != nullptr) {
    const int32_t m = hidden_dim / rot_d;
    dyn_in[base_in + 1].desc.dims = nvinfer1::Dims2{m, m};
    dyn_in[base_in + 1].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[base_in + 1].max = dyn_in[base_in + 1].desc.dims;
  }
  nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
  std::vector<nvinfer1::PluginTensorDesc> descs(num_in);
  for (int i = 0; i < num_in; ++i) descs[i] = dyn_in[i].desc;
  EXPECT_EQ(art->onShapeChange(descs.data(), num_in, &dyn_out.desc, 1), 0);
  const size_t ws_bytes =
      build->getWorkspaceSize(dyn_in.data(), num_in, &dyn_out, 1);
  EXPECT_GT(ws_bytes, 0u);

  auto d_x = ToDevice(x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
  DeviceBytes d_w = top_w != nullptr
                        ? ToDevice(top_w->data(), top_w->size() * sizeof(float))
                        : nullptr;
  DeviceBytes d_i =
      top_idx != nullptr
          ? ToDevice(top_idx->data(), top_idx->size() * sizeof(int32_t))
          : nullptr;
  DeviceBytes d_l = logits_bf16 != nullptr
                        ? ToDevice(logits_bf16->data(),
                                   logits_bf16->size() * sizeof(uint16_t))
                        : nullptr;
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

  std::vector<const void*> ptrs;
  ptrs.push_back(d_x.get());
  if (logits_routed) {
    ptrs.push_back(d_l.get());
    ptrs.push_back(d_pes.get());
  } else {
    ptrs.push_back(d_w.get());
    ptrs.push_back(d_i.get());
    ptrs.push_back(d_pes.get());
  }
  if (q2 != nullptr) ptrs.push_back(d_q2.get());
  if (q1 != nullptr) ptrs.push_back(d_q1.get());
  void* outs[1] = {d_out.get()};

  if (capture) {
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_EQ(art->enqueue(descs.data(), &dyn_out.desc, ptrs.data(), outs,
                           d_ws.get(), stream),
              0);
    cudaGraph_t graph = nullptr;
    EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    cudaGraphExec_t exec = nullptr;
    if (graph != nullptr) {
      EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      if (exec != nullptr) {
        EXPECT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        cudaGraphExecDestroy(exec);
      }
      cudaGraphDestroy(graph);
    }
    cudaStreamDestroy(stream);
  } else {
    EXPECT_EQ(art->enqueue(descs.data(), &dyn_out.desc, ptrs.data(), outs,
                           d_ws.get(), nullptr),
              0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  std::vector<uint16_t> out(x_bf16.size());
  EXPECT_EQ(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

TEST(MoeExtPluginTest, HostStagedInt4AndInt2MatchDeviceBitForBit) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC8ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");

  const SyntheticExperts e =
      MakeExpertsWithCount(2101, /*experts=*/8, /*model_dim=*/128,
                           /*hidden_dim=*/128);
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

  constexpr int32_t kD = 32;
  const int32_t kM = e.hidden_dim / kD;
  const std::vector<float> q2 = MakeOrthogonal(kD, 2102);
  const std::vector<float> q1 = MakeOrthogonal(kM, 2103);
  ExpectNonSymmetric(q2, kD);
  ExpectNonSymmetric(q1, kM);

  std::vector<float> pes(e.experts);
  for (int i = 0; i < e.experts; ++i) pes[i] = 0.75f + 0.05f * i;

  struct EncCase {
    const char* name;
    int32_t encoding;
    int32_t expect_bits;
    int32_t expect_centered;
  };
  const EncCase enc_cases[] = {
      {"int4", kMoeWeightsInt4, 4, 0},
      {"cint2", kMoeWeightsCenteredInt2, 2, 1},
      {"sint2", kMoeWeightsInt2, 2, 0},
  };

  SetMoeHostStagingOverrideForTest(1);
  SetMoeStageSlotsOverrideForTest(4);
  SetMoeStageStickyOverrideForTest(1);

  for (const EncCase& ec : enc_cases) {
    SCOPED_TRACE(ec.name);
    const std::string path_dev =
        ::testing::TempDir() + "/moe_ext_c8_dev_" + ec.name + ".bin";
    const std::string path_stg =
        ::testing::TempDir() + "/moe_ext_c8_stg_" + ec.name + ".bin";
    const bool is_int4 = ec.encoding == kMoeWeightsInt4;
    const auto& gw = is_int4 ? gate_w4 : e.gate_w2;
    const auto& uw = is_int4 ? up_w4 : e.up_w2;
    const auto& dw = is_int4 ? down_w4 : e.down_w2;
    const auto& gs = is_int4 ? gate_s4 : e.gate_s;
    const auto& us = is_int4 ? up_s4 : e.up_s;
    const auto& ds = is_int4 ? down_s4 : e.down_s;

    MoeExpertSource src_dev =
        WriteExpertFile(path_dev, gw, uw, dw, gs, us, ds, ec.encoding);
    MoeExpertSource src_stg =
        WriteExpertFile(path_stg, gw, uw, dw, gs, us, ds, ec.encoding);
    src_dev.hidden_rot_d = kD;
    src_dev.hidden_rot_q1 = 1;
    src_stg.hidden_rot_d = kD;
    src_stg.hidden_rot_q1 = 1;

    auto make_attached = [&](const MoeExpertSource& src, const char* place,
                             bool logits_routed) {
      ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", place);
      std::unique_ptr<nvinfer1::IPluginV3> p(CreateMoePlugin(
          e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src,
          /*routed=*/false, -1.0f, 1.0f, false, 0, 1.0f, false, logits_routed));
      EXPECT_NE(p, nullptr);
      auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
          p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
      return std::unique_ptr<nvinfer1::IPluginV3>(rt->attachToContext(nullptr));
    };

    auto a_dev_plain =
        make_attached(src_dev, "device", /*logits_routed=*/false);
    auto a_stg_plain =
        make_attached(src_stg, "host_staged", /*logits_routed=*/false);
    auto a_dev_logits =
        make_attached(src_dev, "device", /*logits_routed=*/true);
    auto a_stg_logits =
        make_attached(src_stg, "host_staged", /*logits_routed=*/true);
    ASSERT_NE(a_dev_plain, nullptr);
    ASSERT_NE(a_stg_plain, nullptr);
    ASSERT_NE(a_dev_logits, nullptr);
    ASSERT_NE(a_stg_logits, nullptr);

    LiteRtNvidiaMoeArena info_dev{}, info_stg{};
    bool dev_flag = false, stg_flag = true;
    ASSERT_TRUE(LoadMoeArena(src_dev, e.experts, e.model_dim, e.hidden_dim,
                             &info_dev, &dev_flag));
    ASSERT_TRUE(LoadMoeArena(src_stg, e.experts, e.model_dim, e.hidden_dim,
                             &info_stg, &stg_flag));
    EXPECT_TRUE(dev_flag);
    EXPECT_EQ(info_dev.host_memory, 0);
    EXPECT_FALSE(stg_flag);
    EXPECT_EQ(info_stg.host_memory, 1);
    EXPECT_EQ(info_stg.weight_bits, ec.expect_bits);
    EXPECT_EQ(info_stg.centered, ec.expect_centered);

    LiteRtNvidiaMoeStage stage{};
    size_t stage_bytes = 0, prefetch_bytes = 0;
    ASSERT_TRUE(GetMoeArenaOffloadForTest(src_stg, &stage, &stage_bytes,
                                          &prefetch_bytes));
    EXPECT_NE(stage.buffer, nullptr);
    EXPECT_EQ(stage.slots, 4);
    EXPECT_EQ(stage.sticky, 1);
    EXPECT_GT(stage_bytes, 0u);
    EXPECT_GT(prefetch_bytes, 0u);

    for (int32_t rows : {1, 4, 128}) {
      SCOPED_TRACE(::testing::Message() << "rows=" << rows);
      std::mt19937 rng(2110 + rows);
      std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
      std::vector<uint16_t> x(static_cast<size_t>(rows) * e.model_dim);
      for (uint16_t& v : x) v = ref::FloatToBf16Bits(dist(rng));
      std::vector<uint16_t> logits(static_cast<size_t>(rows) * e.experts);
      std::vector<float> logits_f32(logits.size());
      for (size_t i = 0; i < logits.size(); ++i) {
        logits[i] = ref::FloatToBf16Bits(dist(rng) * 3.0f);
        logits_f32[i] = ref::Bf16BitsToFloat(logits[i]);
      }
      std::vector<int32_t> top_idx;
      std::vector<float> top_w;
      ref::RouteFromLogits(logits_f32, rows, e.experts, e.top_k,
                           /*renormalize=*/true, /*select_bf16_prob=*/false,
                           top_idx, top_w);

      // Plain form: eager staged vs device bit-for-bit.
      const std::vector<uint16_t> out_dev_p =
          RunAttachedPluginWithOptionalCapture(
              a_dev_plain.get(), false, rows, e.model_dim, e.top_k, e.experts,
              e.hidden_dim, x, &top_w, &top_idx, nullptr, pes, kD, &q2, &q1,
              false);
      const std::vector<uint16_t> out_stg_p =
          RunAttachedPluginWithOptionalCapture(
              a_stg_plain.get(), false, rows, e.model_dim, e.top_k, e.experts,
              e.hidden_dim, x, &top_w, &top_idx, nullptr, pes, kD, &q2, &q1,
              false);
      EXPECT_EQ(out_stg_p, out_dev_p);

      // Logits form: eager staged vs device bit-for-bit.
      const std::vector<uint16_t> out_dev_l =
          RunAttachedPluginWithOptionalCapture(
              a_dev_logits.get(), true, rows, e.model_dim, e.top_k, e.experts,
              e.hidden_dim, x, nullptr, nullptr, &logits, pes, kD, &q2, &q1,
              false);
      const std::vector<uint16_t> out_stg_l =
          RunAttachedPluginWithOptionalCapture(
              a_stg_logits.get(), true, rows, e.model_dim, e.top_k, e.experts,
              e.hidden_dim, x, nullptr, nullptr, &logits, pes, kD, &q2, &q1,
              false);
      EXPECT_EQ(out_stg_l, out_dev_l);

      // Sticky slot counter check on repeated decode step (rows == 1) and
      // ThreadLocal graph capture check on decode (1) and prefill (128).
      if (rows == 1) {
        uint64_t hits_before = 0, copies_before = 0;
        ASSERT_EQ(
            LiteRtNvidiaMoeStageCounters(&stage, &hits_before, &copies_before),
            cudaSuccess);
        EXPECT_GT(copies_before, 0u);
        const std::vector<uint16_t> out_stg_repeat =
            RunAttachedPluginWithOptionalCapture(
                a_stg_plain.get(), false, rows, e.model_dim, e.top_k, e.experts,
                e.hidden_dim, x, &top_w, &top_idx, nullptr, pes, kD, &q2, &q1,
                false);
        EXPECT_EQ(out_stg_repeat, out_dev_p);
        uint64_t hits_after = 0, copies_after = 0;
        ASSERT_EQ(
            LiteRtNvidiaMoeStageCounters(&stage, &hits_after, &copies_after),
            cudaSuccess);
        EXPECT_GT(hits_after, hits_before);
        EXPECT_EQ(copies_after, copies_before);
      }
      if (rows == 1 || rows == 128) {
        const std::vector<uint16_t> out_stg_cap =
            RunAttachedPluginWithOptionalCapture(
                a_stg_logits.get(), true, rows, e.model_dim, e.top_k, e.experts,
                e.hidden_dim, x, nullptr, nullptr, &logits, pes, kD, &q2, &q1,
                /*capture=*/true);
        EXPECT_EQ(out_stg_cap, out_dev_l);
      }
    }

    // For unrotated INT4 with rows == 4, LiteRtNvidiaMoeStagedSupports declines
    // grouped-row verify steps; verify fallback matches device bit-exact.
    if (is_int4) {
      MoeExpertSource unrot_dev = src_dev;
      MoeExpertSource unrot_stg = src_stg;
      unrot_dev.hidden_rot_d = 0;
      unrot_dev.hidden_rot_q1 = 0;
      unrot_stg.hidden_rot_d = 0;
      unrot_stg.hidden_rot_q1 = 0;
      auto a_unrot_dev = make_attached(unrot_dev, "device", false);
      auto a_unrot_stg = make_attached(unrot_stg, "host_staged", false);
      ASSERT_NE(a_unrot_dev, nullptr);
      ASSERT_NE(a_unrot_stg, nullptr);
      std::vector<uint16_t> x4(4 * e.model_dim, ref::FloatToBf16Bits(0.25f));
      std::vector<int32_t> idx4 = {0, 2, 1, 3, 2, 4, 0, 5};
      std::vector<float> w4 = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f};
      const std::vector<uint16_t> y_dev4 = RunAttachedPluginWithOptionalCapture(
          a_unrot_dev.get(), false, 4, e.model_dim, e.top_k, e.experts,
          e.hidden_dim, x4, &w4, &idx4, nullptr, pes, 0, nullptr, nullptr,
          false);
      const std::vector<uint16_t> y_stg4 = RunAttachedPluginWithOptionalCapture(
          a_unrot_stg.get(), false, 4, e.model_dim, e.top_k, e.experts,
          e.hidden_dim, x4, &w4, &idx4, nullptr, pes, 0, nullptr, nullptr,
          false);
      EXPECT_EQ(y_stg4, y_dev4);
    }

    std::remove(path_dev.c_str());
    std::remove(path_stg.c_str());
  }
}

TEST(MoeExtPluginTest, HostStagedMatchesReference) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC8ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoeStageSlotsOverrideForTest(4);
  SetMoeStageStickyOverrideForTest(1);

  const SyntheticExperts e =
      MakeExpertsWithCount(2201, /*experts=*/4, /*model_dim=*/64,
                           /*hidden_dim=*/128);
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

  constexpr int32_t kD = 32;
  const int32_t kM = e.hidden_dim / kD;
  const std::vector<float> q2 = MakeOrthogonal(kD, 2202);
  const std::vector<float> q1 = MakeOrthogonal(kM, 2203);
  ExpectNonSymmetric(q2, kD);
  ExpectNonSymmetric(q1, kM);
  const std::vector<float> q2_t = TransposeMatrix(q2, kD);
  const std::vector<float> q1_t = TransposeMatrix(q1, kM);
  const std::vector<float> pes = {1.0f, 0.85f, 1.15f, 0.65f};

  for (bool use_int2 : {false, true}) {
    SCOPED_TRACE(use_int2 ? "cint2" : "int4");
    const std::string tag = use_int2 ? "cint2" : "int4";
    const std::string path_dev =
        ::testing::TempDir() + "/moe_ext_c8_ref_dev_" + tag + ".bin";
    const std::string path_stg =
        ::testing::TempDir() + "/moe_ext_c8_ref_stg_" + tag + ".bin";
    MoeExpertSource src_dev =
        use_int2
            ? WriteExpertFile(path_dev, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                              e.up_s, e.down_s, kMoeWeightsCenteredInt2)
            : WriteExpertFile(path_dev, gate_w4, up_w4, down_w4, gate_s4, up_s4,
                              down_s4, kMoeWeightsInt4);
    MoeExpertSource src_stg =
        use_int2
            ? WriteExpertFile(path_stg, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                              e.up_s, e.down_s, kMoeWeightsCenteredInt2)
            : WriteExpertFile(path_stg, gate_w4, up_w4, down_w4, gate_s4, up_s4,
                              down_s4, kMoeWeightsInt4);
    src_dev.hidden_rot_d = kD;
    src_dev.hidden_rot_q1 = 1;
    src_stg.hidden_rot_d = kD;
    src_stg.hidden_rot_q1 = 1;

    auto attach_with_place = [&](const MoeExpertSource& src,
                                 const char* place) {
      ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", place);
      std::unique_ptr<nvinfer1::IPluginV3> p(CreateMoePlugin(
          e.experts, e.top_k, e.model_dim, e.hidden_dim, e.gate, src));
      EXPECT_NE(p, nullptr);
      auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
          p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
      return std::unique_ptr<nvinfer1::IPluginV3>(rt->attachToContext(nullptr));
    };
    auto a_dev = attach_with_place(src_dev, "device");
    auto a_stg = attach_with_place(src_stg, "host_staged");
    ASSERT_NE(a_dev, nullptr);
    ASSERT_NE(a_stg, nullptr);

    LiteRtNvidiaMoeArena stg_info{};
    bool stg_dev = true;
    ASSERT_TRUE(LoadMoeArena(src_stg, e.experts, e.model_dim, e.hidden_dim,
                             &stg_info, &stg_dev));
    EXPECT_FALSE(stg_dev);
    EXPECT_EQ(stg_info.weight_bits, use_int2 ? 2 : 4);

    // Spec 1.3: decode rows 1 & 4 (tol 0.02), prefill rows 128 & 1024 (tol
    // 0.05).
    for (int32_t rows : {1, 4, 128, 1024}) {
      SCOPED_TRACE(::testing::Message() << "rows=" << rows);
      std::mt19937 rng(2210 + rows);
      std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
      std::vector<uint16_t> x_bf16(static_cast<size_t>(rows) * e.model_dim);
      std::vector<float> x_f32(x_bf16.size());
      for (size_t i = 0; i < x_bf16.size(); ++i) {
        x_bf16[i] = ref::FloatToBf16Bits(dist(rng));
        x_f32[i] = ref::Bf16BitsToFloat(x_bf16[i]);
      }
      std::vector<int32_t> top_idx(static_cast<size_t>(rows) * e.top_k);
      std::vector<float> top_w(static_cast<size_t>(rows) * e.top_k);
      for (int32_t r = 0; r < rows; ++r) {
        top_idx[r * e.top_k + 0] = r % e.experts;
        top_idx[r * e.top_k + 1] = (r + 1) % e.experts;
        top_w[r * e.top_k + 0] = 0.6f;
        top_w[r * e.top_k + 1] = 0.4f;
      }

      ref::MoeRefParams rp;
      rp.rows = rows;
      rp.top_k = e.top_k;
      rp.experts = e.experts;
      rp.model_dim = e.model_dim;
      rp.hidden_dim = e.hidden_dim;
      rp.gate_mode = e.gate;
      rp.weight_encoding = use_int2 ? ref::WeightEncoding::kCenteredInt2
                                    : ref::WeightEncoding::kInt4;
      rp.gate_scale_cols = e.model_dim / 32;
      rp.up_scale_cols = e.model_dim / 32;
      rp.down_scale_cols = e.hidden_dim / 32;
      rp.hidden_rot_d = kD;
      rp.hidden_rot_q2 = q2.data();
      rp.hidden_rot_q1 = q1.data();

      const uint8_t* gw_ptr = use_int2 ? e.gate_w2.data() : gate_w4.data();
      const uint8_t* uw_ptr = use_int2 ? e.up_w2.data() : up_w4.data();
      const uint8_t* dw_ptr = use_int2 ? e.down_w2.data() : down_w4.data();
      const float* gs_ptr = use_int2 ? e.gate_s.data() : gate_s4.data();
      const float* us_ptr = use_int2 ? e.up_s.data() : up_s4.data();
      const float* ds_ptr = use_int2 ? e.down_s.data() : down_s4.data();

      const std::vector<float> expected =
          ref::EvalMoeOp(rp, x_f32, top_idx, top_w, gw_ptr, gs_ptr, uw_ptr,
                         us_ptr, dw_ptr, ds_ptr, pes.data());
      ref::MoeRefParams rp_q2_t = rp;
      rp_q2_t.hidden_rot_q2 = q2_t.data();
      const std::vector<float> expected_q2_t =
          ref::EvalMoeOp(rp_q2_t, x_f32, top_idx, top_w, gw_ptr, gs_ptr, uw_ptr,
                         us_ptr, dw_ptr, ds_ptr, pes.data());
      ref::MoeRefParams rp_q1_t = rp;
      rp_q1_t.hidden_rot_q1 = q1_t.data();
      const std::vector<float> expected_q1_t =
          ref::EvalMoeOp(rp_q1_t, x_f32, top_idx, top_w, gw_ptr, gs_ptr, uw_ptr,
                         us_ptr, dw_ptr, ds_ptr, pes.data());

      float max_abs = 0.0f;
      for (float v : expected) max_abs = std::max(max_abs, std::fabs(v));
      const float rel = rows <= 8 ? 0.02f : 0.05f;
      const float tol = std::max(rel, rel * max_abs);

      const std::vector<uint16_t> got_dev =
          RunAttachedPluginWithOptionalCapture(
              a_dev.get(), false, rows, e.model_dim, e.top_k, e.experts,
              e.hidden_dim, x_bf16, &top_w, &top_idx, nullptr, pes, kD, &q2,
              &q1, false);
      const std::vector<uint16_t> got_stg =
          RunAttachedPluginWithOptionalCapture(
              a_stg.get(), false, rows, e.model_dim, e.top_k, e.experts,
              e.hidden_dim, x_bf16, &top_w, &top_idx, nullptr, pes, kD, &q2,
              &q1, false);
      EXPECT_EQ(got_stg, got_dev);

      float max_diff_q2_t = 0.0f;
      float max_diff_q1_t = 0.0f;
      for (size_t i = 0; i < expected.size(); ++i) {
        const float v = ref::Bf16BitsToFloat(got_stg[i]);
        EXPECT_NEAR(v, expected[i], tol) << "idx=" << i;
        max_diff_q2_t =
            std::max(max_diff_q2_t, std::fabs(v - expected_q2_t[i]));
        max_diff_q1_t =
            std::max(max_diff_q1_t, std::fabs(v - expected_q1_t[i]));
      }
      EXPECT_GT(max_diff_q2_t, tol);
      EXPECT_GT(max_diff_q1_t, tol);
    }

    std::remove(path_dev.c_str());
    std::remove(path_stg.c_str());
  }
}

TEST(MoeExtPluginTest, NativeInt2StaysNativeOnHostWhenStaged) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC8ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");

  // Case A: Automatic hint-biased placement with staging budget keeps hosted
  // INT2 arenas native (6.91 MiB -> 8 MiB granule; stage ~0.23 MiB -> 2 MiB
  // granule; prefetch 8 MiB). With reserve unset (default 512 MiB headroom),
  // post_alloc = 600 MiB, and injected free = 620 MiB -> capacity = 20 MiB:
  //   3 dev = 24 MiB (infeasible), 2 dev + 1 host = 26 MiB (infeasible),
  //   1 dev + 2 host = 8 + 4 + 8 = 20 MiB (exact fit!).
  {
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "");
    ScopedEnv env_reserve("LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB", nullptr);
    ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
    SetMoePostAllocMbOverrideForTest(600);
    SetMoeHostStagingOverrideForTest(1);
    SetMoeStageSlotsOverrideForTest(0);
    SetMoeStageStickyOverrideForTest(1);

    const SyntheticExperts e0 = MakeExpertsWithCount(2301, 64, 256, 512);
    const SyntheticExperts e1 = MakeExpertsWithCount(2302, 64, 256, 512);
    const SyntheticExperts e2 = MakeExpertsWithCount(2303, 64, 256, 512);
    const std::string p0 = ::testing::TempDir() + "/moe_ext_c8_nat_0.bin";
    const std::string p1 = ::testing::TempDir() + "/moe_ext_c8_nat_1.bin";
    const std::string p2 = ::testing::TempDir() + "/moe_ext_c8_nat_2.bin";
    const MoeExpertSource s0 =
        WriteExpertFile(p0, e0.gate_w2, e0.up_w2, e0.down_w2, e0.gate_s,
                        e0.up_s, e0.down_s, kMoeWeightsCenteredInt2);
    const MoeExpertSource s1 =
        WriteExpertFile(p1, e1.gate_w2, e1.up_w2, e1.down_w2, e1.gate_s,
                        e1.up_s, e1.down_s, kMoeWeightsCenteredInt2);
    const MoeExpertSource s2 =
        WriteExpertFile(p2, e2.gate_w2, e2.up_w2, e2.down_w2, e2.gate_s,
                        e2.up_s, e2.down_s, kMoeWeightsCenteredInt2);

    auto* creator = static_cast<nvinfer1::IPluginCreatorV3One*>(
        getPluginRegistry()->getCreator("LiteRtNvidiaMoe", "1", ""));
    ASSERT_NE(creator, nullptr);
    auto runtime_of = [](nvinfer1::IPluginV3* p) {
      return static_cast<nvinfer1::IPluginV3OneRuntime*>(
          p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
    };
    auto make_rt = [&](const MoeExpertSource& s) {
      std::unique_ptr<nvinfer1::IPluginV3> b(CreateMoePlugin(
          e0.experts, e0.top_k, e0.model_dim, e0.hidden_dim, e0.gate, s));
      EXPECT_NE(b, nullptr);
      return std::unique_ptr<nvinfer1::IPluginV3>(creator->createPlugin(
          "moe", runtime_of(b.get())->getFieldsToSerialize(),
          nvinfer1::TensorRTPhase::kRUNTIME));
    };
    auto r0 = make_rt(s0);
    auto r1 = make_rt(s1);
    auto r2 = make_rt(s2);
    ASSERT_NE(r0, nullptr);
    ASSERT_NE(r1, nullptr);
    ASSERT_NE(r2, nullptr);

    size_t dev_before = 0, host_before = 0;
    MoeArenaBytes(&dev_before, &host_before);
    SetMoeDeviceFreeBytesForTest(int64_t{620} << 20);
    std::unique_ptr<nvinfer1::IPluginV3> a0(
        runtime_of(r0.get())->attachToContext(nullptr));
    std::unique_ptr<nvinfer1::IPluginV3> a1(
        runtime_of(r1.get())->attachToContext(nullptr));
    ASSERT_NE(a0, nullptr);
    ASSERT_NE(a1, nullptr);

    size_t dev_after = 0, host_after = 0;
    MoeArenaBytes(&dev_after, &host_after);

    // 1 native INT2 arena on device (~6.91 MiB), 2 native INT2 arenas on host
    // (same per-arena byte size proves they stayed native rather than widening
    // to ~12.9 MiB). Do not call LoadMoeArena yet so the batch stays open for
    // first-run promotion.
    const size_t one_dev = dev_after - dev_before;
    EXPECT_GT(one_dev, 0u);
    EXPECT_LT(one_dev, size_t{10} << 20);
    EXPECT_EQ(host_after - host_before, 2 * one_dev);

    LiteRtNvidiaMoeStage st0{}, st1{}, st2{};
    size_t sb0 = 0, pb0 = 0, sb1 = 0, pb1 = 0, sb2 = 0, pb2 = 0;
    ASSERT_TRUE(GetMoeArenaOffloadForTest(s0, &st0, &sb0, &pb0));
    ASSERT_TRUE(GetMoeArenaOffloadForTest(s1, &st1, &sb1, &pb1));
    ASSERT_TRUE(GetMoeArenaOffloadForTest(s2, &st2, &sb2, &pb2));
    EXPECT_EQ(st0.buffer, nullptr);
    EXPECT_EQ(sb0, 0u);
    EXPECT_EQ(pb0, 0u);
    EXPECT_NE(st1.buffer, nullptr);
    EXPECT_GE(st1.slots, e1.top_k);
    EXPECT_GT(sb1, 0u);
    EXPECT_GE(pb1, one_dev);
    EXPECT_NE(st2.buffer, nullptr);
    EXPECT_GE(st2.slots, e2.top_k);
    EXPECT_GT(sb2, 0u);
    EXPECT_GE(pb2, one_dev);

    // First-run promotion moves both hosted native INT2 arenas to device and
    // releases their stage buffers and prefetch reference.
    SetMoePromoteOverrideForTest(1);
    SetMoeFinalFreeMbOverrideForTest(true, 0);
    SetMoeDeviceFreeBytesForTest(int64_t{32} << 20);
    const std::vector<uint16_t> x(e1.model_dim, ref::FloatToBf16Bits(0.25f));
    const std::vector<int32_t> idx = {0, 5};
    const std::vector<float> w = {0.6f, 0.4f};
    const std::vector<float> pes(e1.experts, 1.0f);
    static_cast<void>(RunAttachedPluginWithOptionalCapture(
        a1.get(), false, 1, e1.model_dim, e1.top_k, e1.experts, e1.hidden_dim,
        x, &w, &idx, nullptr, pes, 0, nullptr, nullptr, false));

    LiteRtNvidiaMoeArena i0{}, i1{}, i2{};
    bool d0 = false, d1 = false, d2 = false;
    ASSERT_TRUE(
        LoadMoeArena(s0, e0.experts, e0.model_dim, e0.hidden_dim, &i0, &d0));
    ASSERT_TRUE(
        LoadMoeArena(s1, e1.experts, e1.model_dim, e1.hidden_dim, &i1, &d1));
    ASSERT_TRUE(
        LoadMoeArena(s2, e2.experts, e2.model_dim, e2.hidden_dim, &i2, &d2));
    EXPECT_TRUE(d0);
    EXPECT_EQ(i0.weight_bits, 2);
    EXPECT_TRUE(d1);
    EXPECT_EQ(i1.host_memory, 0);
    EXPECT_EQ(i1.weight_bits, 2);
    EXPECT_EQ(i1.centered, 1);
    EXPECT_TRUE(d2);
    EXPECT_EQ(i2.host_memory, 0);
    EXPECT_EQ(i2.weight_bits, 2);
    EXPECT_EQ(i2.centered, 1);
    ASSERT_TRUE(GetMoeArenaOffloadForTest(s1, &st1, &sb1, &pb1));
    ASSERT_TRUE(GetMoeArenaOffloadForTest(s2, &st2, &sb2, &pb2));
    EXPECT_EQ(st1.buffer, nullptr);
    EXPECT_EQ(sb1, 0u);
    EXPECT_EQ(pb1, 0u);
    EXPECT_EQ(st2.buffer, nullptr);
    EXPECT_EQ(sb2, 0u);
    EXPECT_EQ(pb2, 0u);

    std::remove(p0.c_str());
    std::remove(p1.c_str());
    std::remove(p2.c_str());
  }

  // Cases B-E: Spec 3.5 fallbacks widen INT2 to INT4 on host.
  const SyntheticExperts es = MakeExpertsWithCount(2310, 4, 64, 128);
  auto check_widens = [&](const char* tag, const char* place, const char* em,
                          int32_t host_staging, bool fail_alloc) {
    SCOPED_TRACE(tag);
    ScopedC8ExtOverrides local_reset;
    ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", place);
    ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", em);
    SetMoeHostStagingOverrideForTest(host_staging);
    SetMoeFailDeviceAllocForTest(fail_alloc);
    const std::string path =
        ::testing::TempDir() + "/moe_ext_c8_widen_" + tag + ".bin";
    const MoeExpertSource src =
        WriteExpertFile(path, es.gate_w2, es.up_w2, es.down_w2, es.gate_s,
                        es.up_s, es.down_s, kMoeWeightsCenteredInt2);
    std::unique_ptr<nvinfer1::IPluginV3> p(CreateMoePlugin(
        es.experts, es.top_k, es.model_dim, es.hidden_dim, es.gate, src));
    ASSERT_NE(p, nullptr);
    auto* rt = static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
    std::unique_ptr<nvinfer1::IPluginV3> attached(rt->attachToContext(nullptr));
    ASSERT_NE(attached, nullptr);
    LiteRtNvidiaMoeArena info{};
    bool on_device = true;
    ASSERT_TRUE(LoadMoeArena(src, es.experts, es.model_dim, es.hidden_dim,
                             &info, &on_device));
    EXPECT_FALSE(on_device);
    EXPECT_EQ(info.host_memory, 1);
    EXPECT_EQ(info.weight_bits, 4);
    EXPECT_EQ(info.centered, 0);
    if (host_staging == 0 || fail_alloc || std::strcmp(place, "host") == 0) {
      LiteRtNvidiaMoeStage st{};
      size_t sb = 0, pb = 0;
      ASSERT_TRUE(GetMoeArenaOffloadForTest(src, &st, &sb, &pb));
      EXPECT_EQ(st.buffer, nullptr);
      EXPECT_EQ(sb, 0u);
      EXPECT_EQ(pb, 0u);
    }
    std::remove(path.c_str());
  };

  check_widens("staging_off", "host_staged", "1", /*host_staging=*/0, false);
  check_widens("model_order", "host_staged", "0", /*host_staging=*/1, false);
  check_widens("alloc_fail", "host_staged", "1", /*host_staging=*/1, true);
  check_widens("forced_host", "host", "1", /*host_staging=*/1, false);
}

struct ScopedC9ExtOverrides {
  ScopedC9ExtOverrides() { Reset(); }
  ~ScopedC9ExtOverrides() { Reset(); }
  static void Reset() {
    ScopedC8ExtOverrides::Reset();
    SetMoePrefillPrefetchOverrideForTest(-1);
  }
};

nvinfer1::IPluginResourceContext* FakeResourceContext(uintptr_t tag) {
  return reinterpret_cast<nvinfer1::IPluginResourceContext*>(tag << 4);
}

struct GraphPrefetchTopology {
  size_t total_memcpy_nodes = 0;
  size_t side_stream_memcpy_nodes = 0;
};

GraphPrefetchTopology InspectGraphPrefetchTopology(cudaGraph_t graph) {
  GraphPrefetchTopology topo;
  size_t count = 0;
  EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &count), cudaSuccess);
  if (count == 0) return topo;
  std::vector<cudaGraphNode_t> nodes(count, nullptr);
  EXPECT_EQ(cudaGraphGetNodes(graph, nodes.data(), &count), cudaSuccess);

#if CUDART_VERSION >= 13000
  constexpr auto get_dependencies = cudaGraphNodeGetDependencies;
  constexpr auto get_dependents = cudaGraphNodeGetDependentNodes;
#else
  constexpr auto get_dependencies = cudaGraphNodeGetDependencies_v2;
  constexpr auto get_dependents = cudaGraphNodeGetDependentNodes_v2;
#endif

  auto out_degree = [&](cudaGraphNode_t n) -> size_t {
    size_t deg = 0;
    EXPECT_EQ(get_dependents(n, nullptr, nullptr, &deg), cudaSuccess);
    return deg;
  };
  auto in_degree = [&](cudaGraphNode_t n) -> size_t {
    size_t deg = 0;
    EXPECT_EQ(get_dependencies(n, nullptr, nullptr, &deg), cudaSuccess);
    return deg;
  };

  for (cudaGraphNode_t n : nodes) {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    EXPECT_EQ(cudaGraphNodeGetType(n, &type), cudaSuccess);
    if (type != cudaGraphNodeTypeMemcpy) continue;
    ++topo.total_memcpy_nodes;
    size_t deps_n = 0;
    EXPECT_EQ(get_dependencies(n, nullptr, nullptr, &deps_n), cudaSuccess);
    std::vector<cudaGraphNode_t> deps(deps_n, nullptr);
    std::vector<cudaGraphEdgeData> dep_edges(deps_n);
    if (deps_n > 0) {
      EXPECT_EQ(get_dependencies(n, deps.data(), dep_edges.data(), &deps_n),
                cudaSuccess);
    }
    size_t next_n = 0;
    EXPECT_EQ(get_dependents(n, nullptr, nullptr, &next_n), cudaSuccess);
    std::vector<cudaGraphNode_t> next(next_n, nullptr);
    std::vector<cudaGraphEdgeData> next_edges(next_n);
    if (next_n > 0) {
      EXPECT_EQ(get_dependents(n, next.data(), next_edges.data(), &next_n),
                cudaSuccess);
    }
    bool forked = false;
    for (cudaGraphNode_t d : deps) {
      if (out_degree(d) >= 2) forked = true;
    }
    bool joined = false;
    for (cudaGraphNode_t nx : next) {
      if (in_degree(nx) >= 2) joined = true;
    }
    if (forked || joined) {
      ++topo.side_stream_memcpy_nodes;
    }
  }
  return topo;
}

// Five-layer mixed INT4 / native-INT2 prefill test fixture with 3 hosted layers
// (indices 0, 2, 4) interleaved with 2 device layers (indices 1, 3), plus an
// all-device reference copy of every layer.
struct PrefillPrefetchHarness {
  static constexpr int32_t kLayers = 5;
  static constexpr int32_t kExperts = 8;
  static constexpr int32_t kTopK = 2;
  static constexpr int32_t kDim = 128;
  static constexpr int32_t kHidden = 128;
  static constexpr int32_t kGate = 3;
  static constexpr int32_t kRows = 128;

  std::string tag;
  std::vector<std::string> temp_paths;
  std::vector<MoeExpertSource> mixed_sources;
  std::vector<MoeExpertSource> dev_sources;
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> mixed_templates;
  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> dev_attached;

  std::vector<float> pes;
  DeviceBytes d_pes;
  DeviceBytes d_ws;
  std::vector<DeviceBytes> d_x;
  std::vector<DeviceBytes> d_w;
  std::vector<DeviceBytes> d_i;
  std::vector<DeviceBytes> d_out;
  std::vector<DeviceBytes> d_ref_out;
  nvinfer1::PluginTensorDesc descs[4]{};
  nvinfer1::PluginTensorDesc out_desc{};
  size_t x_bytes = 0;

  explicit PrefillPrefetchHarness(std::string prefix)
      : tag(std::move(prefix)) {}

  ~PrefillPrefetchHarness() {
    for (const std::string& p : temp_paths) {
      std::remove(p.c_str());
    }
  }

  static nvinfer1::IPluginV3OneRuntime* RuntimeOf(nvinfer1::IPluginV3* p) {
    return static_cast<nvinfer1::IPluginV3OneRuntime*>(
        p->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
  }

  void Init(uint32_t seed_base) {
    // Layers 0, 2, 4 hosted (INT4, centered INT2, INT4); layers 1, 3 device
    // (INT4, centered INT2).
    const bool is_hosted[kLayers] = {true, false, true, false, true};
    const bool is_int2[kLayers] = {false, false, true, true, false};

    pes.resize(kExperts);
    for (int i = 0; i < kExperts; ++i) pes[i] = 0.75f + 0.04f * i;
    d_pes = ToDevice(pes.data(), pes.size() * sizeof(float));
    ASSERT_TRUE(d_pes);

    for (int32_t l = 0; l < kLayers; ++l) {
      const SyntheticExperts e =
          MakeExpertsWithCount(seed_base + l, kExperts, kDim, kHidden);
      const std::string p_mix = ::testing::TempDir() + "/moe_ext_c9_" + tag +
                                "_mix_" + std::to_string(l) + ".bin";
      const std::string p_dev = ::testing::TempDir() + "/moe_ext_c9_" + tag +
                                "_dev_" + std::to_string(l) + ".bin";
      temp_paths.push_back(p_mix);
      temp_paths.push_back(p_dev);
      MoeExpertSource s_mix;
      MoeExpertSource s_dev;
      if (is_int2[l]) {
        s_mix = WriteExpertFile(p_mix, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                                e.up_s, e.down_s, kMoeWeightsCenteredInt2);
        s_dev = WriteExpertFile(p_dev, e.gate_w2, e.up_w2, e.down_w2, e.gate_s,
                                e.up_s, e.down_s, kMoeWeightsCenteredInt2);
      } else {
        const std::vector<uint8_t> g4 =
            ref::ReencodeInt2ToInt4(e.gate_w2.data(), e.gate_w2.size(), true);
        const std::vector<uint8_t> u4 =
            ref::ReencodeInt2ToInt4(e.up_w2.data(), e.up_w2.size(), true);
        const std::vector<uint8_t> d4 =
            ref::ReencodeInt2ToInt4(e.down_w2.data(), e.down_w2.size(), true);
        std::vector<float> gs = e.gate_s;
        std::vector<float> us = e.up_s;
        std::vector<float> ds = e.down_s;
        MoeHalveScales(gs.data(), gs.size());
        MoeHalveScales(us.data(), us.size());
        MoeHalveScales(ds.data(), ds.size());
        s_mix = WriteExpertFile(p_mix, g4, u4, d4, gs, us, ds, kMoeWeightsInt4);
        s_dev = WriteExpertFile(p_dev, g4, u4, d4, gs, us, ds, kMoeWeightsInt4);
      }
      mixed_sources.push_back(s_mix);
      dev_sources.push_back(s_dev);

      // Load each arena immediately via a temporary attach under the desired
      // placement so templates share those loaded arenas regardless of which
      // execution context attaches later.
      {
        ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT",
                            is_hosted[l] ? "host_staged" : "device");
        std::unique_ptr<nvinfer1::IPluginV3> p(
            CreateMoePlugin(kExperts, kTopK, kDim, kHidden, kGate, s_mix));
        ASSERT_NE(p, nullptr);
        std::unique_ptr<nvinfer1::IPluginV3> init_attached(
            RuntimeOf(p.get())->attachToContext(nullptr));
        ASSERT_NE(init_attached, nullptr);
        mixed_templates.push_back(std::move(p));
      }
      {
        ScopedEnv env_place("LITERT_NVIDIA_MOE_PLACEMENT", "device");
        std::unique_ptr<nvinfer1::IPluginV3> p(
            CreateMoePlugin(kExperts, kTopK, kDim, kHidden, kGate, s_dev));
        ASSERT_NE(p, nullptr);
        std::unique_ptr<nvinfer1::IPluginV3> attached(
            RuntimeOf(p.get())->attachToContext(nullptr));
        ASSERT_NE(attached, nullptr);
        dev_attached.push_back(std::move(attached));
      }

      LiteRtNvidiaMoeArena info{};
      bool on_dev = false;
      ASSERT_TRUE(LoadMoeArena(s_mix, kExperts, kDim, kHidden, &info, &on_dev));
      EXPECT_EQ(on_dev, !is_hosted[l]) << "layer=" << l;
      EXPECT_EQ(info.weight_bits, is_int2[l] ? 2 : 4) << "layer=" << l;
    }

    nvinfer1::DynamicPluginTensorDesc dyn_in[4] = {};
    dyn_in[0].desc.dims = nvinfer1::Dims3{1, kRows, kDim};
    dyn_in[0].desc.type = nvinfer1::DataType::kBF16;
    dyn_in[0].max = dyn_in[0].desc.dims;
    dyn_in[1].desc.dims = nvinfer1::Dims3{1, kRows, kTopK};
    dyn_in[1].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[1].max = dyn_in[1].desc.dims;
    dyn_in[2].desc.dims = nvinfer1::Dims3{1, kRows, kTopK};
    dyn_in[2].desc.type = nvinfer1::DataType::kINT32;
    dyn_in[2].max = dyn_in[2].desc.dims;
    dyn_in[3].desc.dims = nvinfer1::Dims{1, {kExperts}};
    dyn_in[3].desc.type = nvinfer1::DataType::kFLOAT;
    dyn_in[3].max = dyn_in[3].desc.dims;
    nvinfer1::DynamicPluginTensorDesc dyn_out = dyn_in[0];
    for (int i = 0; i < 4; ++i) descs[i] = dyn_in[i].desc;
    out_desc = dyn_out.desc;

    auto* build = static_cast<nvinfer1::IPluginV3OneBuild*>(
        dev_attached[0]->getCapabilityInterface(
            nvinfer1::PluginCapabilityType::kBUILD));
    const size_t ws_bytes = build->getWorkspaceSize(dyn_in, 4, &dyn_out, 1);
    ASSERT_GT(ws_bytes, 0u);
    d_ws = ToDevice(nullptr, ws_bytes);
    ASSERT_TRUE(d_ws);

    x_bytes = static_cast<size_t>(kRows) * kDim * sizeof(uint16_t);
    for (int32_t l = 0; l < kLayers; ++l) {
      EXPECT_EQ(RuntimeOf(dev_attached[l].get())
                    ->onShapeChange(descs, 4, &out_desc, 1),
                0);
      d_x.push_back(ToDevice(nullptr, x_bytes));
      d_w.push_back(ToDevice(
          nullptr, static_cast<size_t>(kRows) * kTopK * sizeof(float)));
      d_i.push_back(ToDevice(
          nullptr, static_cast<size_t>(kRows) * kTopK * sizeof(int32_t)));
      d_out.push_back(ToDevice(nullptr, x_bytes));
      d_ref_out.push_back(ToDevice(nullptr, x_bytes));
      ASSERT_TRUE(d_x.back() && d_w.back() && d_i.back() && d_out.back() &&
                  d_ref_out.back());
    }
    FillInputs(seed_base + 100);
  }

  std::vector<std::unique_ptr<nvinfer1::IPluginV3>> AttachGroup(
      nvinfer1::IPluginResourceContext* ctx) {
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> group;
    group.reserve(kLayers);
    for (int32_t l = 0; l < kLayers; ++l) {
      std::unique_ptr<nvinfer1::IPluginV3> attached(
          RuntimeOf(mixed_templates[l].get())->attachToContext(ctx));
      EXPECT_NE(attached, nullptr);
      if (attached != nullptr) {
        EXPECT_EQ(
            RuntimeOf(attached.get())->onShapeChange(descs, 4, &out_desc, 1),
            0);
      }
      group.push_back(std::move(attached));
    }
    return group;
  }

  void FillInputs(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
    std::vector<uint16_t> x(static_cast<size_t>(kRows) * kDim);
    std::vector<float> w(static_cast<size_t>(kRows) * kTopK);
    std::vector<int32_t> idx(static_cast<size_t>(kRows) * kTopK);
    for (int32_t l = 0; l < kLayers; ++l) {
      for (uint16_t& v : x) v = ref::FloatToBf16Bits(dist(rng));
      for (int32_t r = 0; r < kRows; ++r) {
        idx[r * kTopK + 0] = (r + l) % kExperts;
        idx[r * kTopK + 1] = (r * 3 + l + 1) % kExperts;
        if (idx[r * kTopK + 1] == idx[r * kTopK + 0]) {
          idx[r * kTopK + 1] = (idx[r * kTopK + 0] + 1) % kExperts;
        }
        w[r * kTopK + 0] = 0.6f;
        w[r * kTopK + 1] = 0.4f;
      }
      ASSERT_EQ(
          cudaMemcpy(d_x[l].get(), x.data(), x_bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaMemcpy(d_w[l].get(), w.data(), w.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(d_i[l].get(), idx.data(), idx.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
    }
  }

  void EnqueueLayers(
      const std::vector<std::unique_ptr<nvinfer1::IPluginV3>>& plugins,
      const std::vector<int32_t>& order, bool to_ref_out, cudaStream_t stream) {
    for (int32_t l : order) {
      const void* in_ptrs[4] = {d_x[l].get(), d_w[l].get(), d_i[l].get(),
                                d_pes.get()};
      void* out_ptrs[1] = {to_ref_out ? d_ref_out[l].get() : d_out[l].get()};
      EXPECT_EQ(RuntimeOf(plugins[l].get())
                    ->enqueue(descs, &out_desc, in_ptrs, out_ptrs, d_ws.get(),
                              stream),
                0)
          << "layer=" << l;
    }
  }

  void ClearOutputs(const std::vector<int32_t>& order, uint8_t pattern,
                    cudaStream_t stream) {
    for (int32_t l : order) {
      ASSERT_EQ(cudaMemsetAsync(d_out[l].get(), pattern, x_bytes, stream),
                cudaSuccess);
    }
  }

  void VerifyMatchesDevice(const std::vector<int32_t>& order,
                           cudaStream_t stream) {
    EnqueueLayers(dev_attached, order, /*to_ref_out=*/true, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<uint16_t> got(static_cast<size_t>(kRows) * kDim);
    std::vector<uint16_t> ref_out(static_cast<size_t>(kRows) * kDim);
    for (int32_t l : order) {
      ASSERT_EQ(cudaMemcpy(got.data(), d_out[l].get(), x_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ref_out.data(), d_ref_out[l].get(), x_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(got, ref_out) << "layer=" << l;
    }
  }
};

TEST(MoeExtPluginTest, PrefillPrefetchCapturedPassMatchesDevice) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoePrefillPrefetchOverrideForTest(1);

  PrefillPrefetchHarness h("cap_match");
  h.Init(2401);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  auto group = h.AttachGroup(FakeResourceContext(101));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  // Pass 1 (direct): learns pass order, copies inline.
  h.ClearOutputs(kFullOrder, 0xaa, stream);
  h.EnqueueLayers(group, kFullOrder, /*to_ref_out=*/false, stream);
  h.VerifyMatchesDevice(kFullOrder, stream);

  // Pass 2 (captured): forks side-stream copies for hosted layers 2 and 4 in
  // parallel with device layers 1 and 3, joins before each consumer.
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  h.EnqueueLayers(group, kFullOrder, /*to_ref_out=*/false, stream);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);

  const GraphPrefetchTopology topo = InspectGraphPrefetchTopology(graph);
  EXPECT_EQ(topo.total_memcpy_nodes, 3u);
  EXPECT_EQ(topo.side_stream_memcpy_nodes, 2u);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int rep = 0; rep < 3; ++rep) {
    SCOPED_TRACE(::testing::Message() << "rep=" << rep);
    h.FillInputs(2450 + rep);
    h.ClearOutputs(kFullOrder, static_cast<uint8_t>(0x30 + rep), stream);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    h.VerifyMatchesDevice(kFullOrder, stream);
  }

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

TEST(MoeExtPluginTest, PrefillPrefetchTwoContextsOnOneStream) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoePrefillPrefetchOverrideForTest(1);

  PrefillPrefetchHarness h("two_ctx");
  h.Init(2501);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  auto capture_and_verify =
      [&](const std::vector<std::unique_ptr<nvinfer1::IPluginV3>>& g,
          uint32_t seed) {
        ASSERT_EQ(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
        h.EnqueueLayers(g, kFullOrder, /*to_ref_out=*/false, stream);
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        ASSERT_NE(graph, nullptr);
        const GraphPrefetchTopology topo = InspectGraphPrefetchTopology(graph);
        EXPECT_EQ(topo.total_memcpy_nodes, 3u);
        EXPECT_EQ(topo.side_stream_memcpy_nodes, 2u);
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        h.FillInputs(seed);
        h.ClearOutputs(kFullOrder, 0x77, stream);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        h.VerifyMatchesDevice(kFullOrder, stream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
      };

  // Order 1: direct A, direct B, capture A, capture B.
  {
    SCOPED_TRACE("directA_directB_capA_capB");
    auto ctx_a = h.AttachGroup(FakeResourceContext(201));
    auto ctx_b = h.AttachGroup(FakeResourceContext(202));
    h.EnqueueLayers(ctx_a, kFullOrder, false, stream);
    h.VerifyMatchesDevice(kFullOrder, stream);
    h.FillInputs(2520);
    h.EnqueueLayers(ctx_b, kFullOrder, false, stream);
    h.VerifyMatchesDevice(kFullOrder, stream);
    capture_and_verify(ctx_a, 2521);
    capture_and_verify(ctx_b, 2522);
  }

  // Order 2: direct A, capture A, direct B, capture B.
  {
    SCOPED_TRACE("directA_capA_directB_capB");
    auto ctx_a = h.AttachGroup(FakeResourceContext(203));
    auto ctx_b = h.AttachGroup(FakeResourceContext(204));
    h.FillInputs(2530);
    h.EnqueueLayers(ctx_a, kFullOrder, false, stream);
    h.VerifyMatchesDevice(kFullOrder, stream);
    capture_and_verify(ctx_a, 2531);
    h.FillInputs(2532);
    h.EnqueueLayers(ctx_b, kFullOrder, false, stream);
    h.VerifyMatchesDevice(kFullOrder, stream);
    capture_and_verify(ctx_b, 2533);
  }

  cudaStreamDestroy(stream);
}

TEST(MoeExtPluginTest, PrefillPrefetchMergedContextsStayInline) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoePrefillPrefetchOverrideForTest(1);

  PrefillPrefetchHarness h("merged_ctx");
  h.Init(2601);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  // Two contexts attached under the same key share arenas -> prefetch disabled.
  auto* shared_ctx = FakeResourceContext(301);
  auto ctx_1 = h.AttachGroup(shared_ctx);
  auto ctx_2 = h.AttachGroup(shared_ctx);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  h.EnqueueLayers(ctx_1, kFullOrder, false, stream);
  h.VerifyMatchesDevice(kFullOrder, stream);

  for (int which = 0; which < 2; ++which) {
    SCOPED_TRACE(::testing::Message() << "ctx=" << which);
    const auto& grp = which == 0 ? ctx_1 : ctx_2;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    h.EnqueueLayers(grp, kFullOrder, false, stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    const GraphPrefetchTopology topo = InspectGraphPrefetchTopology(graph);
    EXPECT_EQ(topo.total_memcpy_nodes, 3u);
    EXPECT_EQ(topo.side_stream_memcpy_nodes, 0u);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    h.FillInputs(2620 + which);
    h.ClearOutputs(kFullOrder, static_cast<uint8_t>(0x41 + which), stream);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    h.VerifyMatchesDevice(kFullOrder, stream);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  cudaStreamDestroy(stream);
}

TEST(MoeExtPluginTest, PrefillPrefetchOrderViolationStaysCorrect) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoePrefillPrefetchOverrideForTest(1);

  PrefillPrefetchHarness h("order_viol");
  h.Init(2701);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  const std::vector<int32_t> kViolatedOrder = {0, 1, 4, 2, 3};
  auto group = h.AttachGroup(FakeResourceContext(401));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  // Pass 1 (direct): learns [0, 1, 2, 3, 4].
  h.EnqueueLayers(group, kFullOrder, false, stream);
  h.VerifyMatchesDevice(kFullOrder, stream);

  // Pass 2 (captured, out of order): layer 0 forks layer 2, layer 1 runs, then
  // layer 4 arrives out of order, joins the stale layer 2 copy, and runs
  // inline.
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  h.EnqueueLayers(group, kViolatedOrder, false, stream);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  h.FillInputs(2720);
  h.ClearOutputs(kFullOrder, 0x55, stream);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  h.VerifyMatchesDevice(kFullOrder, stream);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);

  // Recovery: subsequent full direct + captured passes stay bit-exact.
  h.FillInputs(2730);
  h.ClearOutputs(kFullOrder, 0x66, stream);
  h.EnqueueLayers(group, kFullOrder, false, stream);
  h.VerifyMatchesDevice(kFullOrder, stream);

  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  h.EnqueueLayers(group, kFullOrder, false, stream);
  cudaGraph_t rec_graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &rec_graph), cudaSuccess);
  ASSERT_NE(rec_graph, nullptr);
  const GraphPrefetchTopology rec_topo =
      InspectGraphPrefetchTopology(rec_graph);
  EXPECT_EQ(rec_topo.total_memcpy_nodes, 3u);
  EXPECT_EQ(rec_topo.side_stream_memcpy_nodes, 2u);
  cudaGraphExec_t rec_exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&rec_exec, rec_graph, 0), cudaSuccess);
  h.FillInputs(2740);
  h.ClearOutputs(kFullOrder, 0x77, stream);
  ASSERT_EQ(cudaGraphLaunch(rec_exec, stream), cudaSuccess);
  h.VerifyMatchesDevice(kFullOrder, stream);

  cudaGraphExecDestroy(rec_exec);
  cudaGraphDestroy(rec_graph);
  cudaStreamDestroy(stream);
}

TEST(MoeExtPluginTest, PrefillPrefetchCaptureStartingMidPassTurnsOff) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoePrefillPrefetchOverrideForTest(1);

  PrefillPrefetchHarness h("mid_cap");
  h.Init(2801);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  const std::vector<int32_t> kFirstHalf = {0, 1};
  const std::vector<int32_t> kSecondHalf = {2, 3, 4};
  auto group = h.AttachGroup(FakeResourceContext(501));

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  // Pass 1 (direct): anchors on layer 0.
  h.EnqueueLayers(group, kFullOrder, false, stream);
  h.VerifyMatchesDevice(kFullOrder, stream);

  // Pass 2: direct layers 0..1, then capture starts mid-pass at layer 2
  // (not the anchor) -> permanently disables async prefetch for this group.
  h.FillInputs(2820);
  h.ClearOutputs(kFullOrder, 0x11, stream);
  h.EnqueueLayers(group, kFirstHalf, false, stream);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  h.EnqueueLayers(group, kSecondHalf, false, stream);
  cudaGraph_t mid_graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &mid_graph), cudaSuccess);
  ASSERT_NE(mid_graph, nullptr);
  const GraphPrefetchTopology mid_topo =
      InspectGraphPrefetchTopology(mid_graph);
  EXPECT_EQ(mid_topo.side_stream_memcpy_nodes, 0u);
  cudaGraphExec_t mid_exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&mid_exec, mid_graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(mid_exec, stream), cudaSuccess);
  h.VerifyMatchesDevice(kFullOrder, stream);
  cudaGraphExecDestroy(mid_exec);
  cudaGraphDestroy(mid_graph);

  // Pass 3: full captured pass stays permanently inline (0 side-stream copies)
  // and replays bit-equal to device.
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  h.EnqueueLayers(group, kFullOrder, false, stream);
  cudaGraph_t full_graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &full_graph), cudaSuccess);
  ASSERT_NE(full_graph, nullptr);
  const GraphPrefetchTopology full_topo =
      InspectGraphPrefetchTopology(full_graph);
  EXPECT_EQ(full_topo.total_memcpy_nodes, 3u);
  EXPECT_EQ(full_topo.side_stream_memcpy_nodes, 0u);
  cudaGraphExec_t full_exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&full_exec, full_graph, 0), cudaSuccess);
  h.FillInputs(2830);
  h.ClearOutputs(kFullOrder, 0x22, stream);
  ASSERT_EQ(cudaGraphLaunch(full_exec, stream), cudaSuccess);
  h.VerifyMatchesDevice(kFullOrder, stream);

  cudaGraphExecDestroy(full_exec);
  cudaGraphDestroy(full_graph);
  cudaStreamDestroy(stream);
}

TEST(MoeExtPluginTest, PrefillPrefetchNullContextCopiesInline) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);
  SetMoePrefillPrefetchOverrideForTest(1);

  PrefillPrefetchHarness h("null_ctx");
  h.Init(2901);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  auto group = h.AttachGroup(nullptr);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  h.EnqueueLayers(group, kFullOrder, false, stream);
  h.VerifyMatchesDevice(kFullOrder, stream);

  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  h.EnqueueLayers(group, kFullOrder, false, stream);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_NE(graph, nullptr);
  const GraphPrefetchTopology topo = InspectGraphPrefetchTopology(graph);
  EXPECT_EQ(topo.total_memcpy_nodes, 3u);
  EXPECT_EQ(topo.side_stream_memcpy_nodes, 0u);

  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  h.FillInputs(2920);
  h.ClearOutputs(kFullOrder, 0x88, stream);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  h.VerifyMatchesDevice(kFullOrder, stream);

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

TEST(MoeExtPluginTest, PrefillPrefetchDefaultOnAndKillSwitch) {
  SetMoeArenaLoadingEnabled(true);
  EnsureMoePluginRegistered();
  ScopedC9ExtOverrides overrides;
  ScopedEnv env_native("LITERT_NVIDIA_MOE_NATIVE_INT2", "1");
  ScopedEnv env_em("LITERT_NVIDIA_MOE_EXPERT_MAJOR", "1");
  SetMoeHostStagingOverrideForTest(1);

  PrefillPrefetchHarness h("default_on");
  h.Init(2951);
  if (::testing::Test::HasFatalFailure()) return;

  const std::vector<int32_t> kFullOrder = {0, 1, 2, 3, 4};
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  // Default state (override -1, env unset): asynchronous prefill prefetch is ON
  // and forks 2 side-stream copies in Pass 2.
  {
    SCOPED_TRACE("default_on");
    SetMoePrefillPrefetchOverrideForTest(-1);
    auto group = h.AttachGroup(FakeResourceContext(601));
    h.ClearOutputs(kFullOrder, 0xaa, stream);
    h.EnqueueLayers(group, kFullOrder, /*to_ref_out=*/false, stream);
    h.VerifyMatchesDevice(kFullOrder, stream);

    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    h.EnqueueLayers(group, kFullOrder, /*to_ref_out=*/false, stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);

    const GraphPrefetchTopology topo = InspectGraphPrefetchTopology(graph);
    EXPECT_EQ(topo.total_memcpy_nodes, 3u);
    if (std::getenv("LITERT_NVIDIA_MOE_PREFILL_PREFETCH") == nullptr) {
      EXPECT_EQ(topo.side_stream_memcpy_nodes, 2u);
    }

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    h.FillInputs(2960);
    h.ClearOutputs(kFullOrder, 0x33, stream);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    h.VerifyMatchesDevice(kFullOrder, stream);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  // Kill-switch (0): keeps all copies inline (0 side-stream copies) with
  // bit-exact outputs.
  {
    SCOPED_TRACE("kill_switch_off");
    SetMoePrefillPrefetchOverrideForTest(0);
    auto group = h.AttachGroup(FakeResourceContext(602));
    h.FillInputs(2970);
    h.ClearOutputs(kFullOrder, 0xbb, stream);
    h.EnqueueLayers(group, kFullOrder, /*to_ref_out=*/false, stream);
    h.VerifyMatchesDevice(kFullOrder, stream);

    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    h.EnqueueLayers(group, kFullOrder, /*to_ref_out=*/false, stream);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);

    const GraphPrefetchTopology topo = InspectGraphPrefetchTopology(graph);
    EXPECT_EQ(topo.total_memcpy_nodes, 3u);
    EXPECT_EQ(topo.side_stream_memcpy_nodes, 0u);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    h.FillInputs(2980);
    h.ClearOutputs(kFullOrder, 0x44, stream);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    h.VerifyMatchesDevice(kFullOrder, stream);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  cudaStreamDestroy(stream);
}

}  // namespace
}  // namespace litert::nvidia
