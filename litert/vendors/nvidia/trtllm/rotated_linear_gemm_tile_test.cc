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
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm_reference.h"

namespace {

namespace gemm_ref = litert::nvidia::rotated_linear_gemm_reference;

struct CudaDeleter {
  void operator()(void* p) const { cudaFree(p); }
};
using CudaAlloc = std::unique_ptr<void, CudaDeleter>;

CudaAlloc AllocCuda(size_t bytes) {
  void* p = nullptr;
  const cudaError_t status = cudaMalloc(&p, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAlloc(p);
}

template <typename T>
CudaAlloc Upload(const std::vector<T>& host) {
  CudaAlloc dev = AllocCuda(host.size() * sizeof(T));
  if (dev != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(dev.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return dev;
}

bool Available() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 &&
         LiteRtNvidiaRotatedLinearGemmAvailable();
}

#define SKIP_WITHOUT_DEVICE()                                             \
  if (!Available()) {                                                     \
    GTEST_SKIP() << "Requires compute capability 8.0+ with >=86 KB smem"; \
  }

class ScopedGeometry {
 public:
  explicit ScopedGeometry(int32_t mode) {
    LiteRtNvidiaSetRotatedLinearGemmGeometryForTest(mode);
  }
  ~ScopedGeometry() { LiteRtNvidiaSetRotatedLinearGemmGeometryForTest(-1); }
  ScopedGeometry(const ScopedGeometry&) = delete;
  ScopedGeometry& operator=(const ScopedGeometry&) = delete;
};

class ScopedSmCount {
 public:
  explicit ScopedSmCount(int32_t sm_count) {
    LiteRtNvidiaSetRotatedLinearGemmSmCountForTest(sm_count);
  }
  ~ScopedSmCount() { LiteRtNvidiaSetRotatedLinearGemmSmCountForTest(0); }
  ScopedSmCount(const ScopedSmCount&) = delete;
  ScopedSmCount& operator=(const ScopedSmCount&) = delete;
};

class ScopedMaxBlocksPerSm {
 public:
  explicit ScopedMaxBlocksPerSm(int32_t blocks) {
    LiteRtNvidiaSetRotatedLinearGemmMaxBlocksPerSmForTest(blocks);
  }
  ~ScopedMaxBlocksPerSm() {
    LiteRtNvidiaSetRotatedLinearGemmMaxBlocksPerSmForTest(0);
  }
  ScopedMaxBlocksPerSm(const ScopedMaxBlocksPerSm&) = delete;
  ScopedMaxBlocksPerSm& operator=(const ScopedMaxBlocksPerSm&) = delete;
};

class ScopedStages {
 public:
  explicit ScopedStages(int32_t mode) {
    LiteRtNvidiaSetRotatedLinearGemmStagesForTest(mode);
  }
  ~ScopedStages() { LiteRtNvidiaSetRotatedLinearGemmStagesForTest(-1); }
  ScopedStages(const ScopedStages&) = delete;
  ScopedStages& operator=(const ScopedStages&) = delete;
};

class ScopedSplitK {
 public:
  explicit ScopedSplitK(int32_t mode) {
    LiteRtNvidiaSetRotatedLinearGemmSplitKForTest(mode);
  }
  ~ScopedSplitK() { LiteRtNvidiaSetRotatedLinearGemmSplitKForTest(-1); }
  ScopedSplitK(const ScopedSplitK&) = delete;
  ScopedSplitK& operator=(const ScopedSplitK&) = delete;
};

class Rng {
 public:
  explicit Rng(uint32_t seed) : state_(seed * 2654435761u + 0x9e3779b9u) {
    if (state_ == 0) state_ = 1;
  }
  uint32_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 17;
    state_ ^= state_ << 5;
    return state_;
  }
  int32_t Int(int32_t low, int32_t high) {
    const uint32_t span = static_cast<uint32_t>(high - low + 1);
    return low + static_cast<int32_t>(Next() % span);
  }
  float Unit() { return static_cast<float>(Next() >> 8) / 16777216.0f; }

 private:
  uint32_t state_;
};

constexpr uint8_t kCanary = 0xA5;

struct HostKey {
  std::vector<int32_t> integers;
  std::vector<uint16_t> bits;
  std::vector<float> row_scale;
  std::vector<float> row_sum;
};

struct HostMember {
  int32_t key = 0;
  int32_t bit_width = 4;
  int32_t output_size = 1;
  bool centered = false;
  int32_t output = 0;
  int32_t offset = 0;
  size_t weight_lead_bytes = 0;  // 16-byte-aligned offset from 128-byte base
  size_t weight_tail_canary = 0;
  std::vector<uint8_t> packed;
  std::vector<float> scales;
  std::vector<float> weight_sums;
};

struct OutputSpec {
  int32_t stride = 0;
  bool fp32 = false;
};

struct GroupCase {
  int32_t rows = 0;
  int32_t input_size = 0;
  std::vector<HostKey> keys;
  std::vector<HostMember> members;
  std::vector<OutputSpec> outputs;
};

HostKey MakeKey(int32_t rows, int32_t input_size, Rng* rng) {
  HostKey key;
  key.integers.resize(static_cast<size_t>(rows) * input_size);
  key.bits.resize(key.integers.size());
  key.row_scale.resize(static_cast<size_t>(rows));
  key.row_sum.resize(static_cast<size_t>(rows));
  for (int32_t r = 0; r < rows; ++r) {
    const int32_t kind = r % 6;
    const int32_t low = kind == 0 ? 0 : (kind == 1 ? -255 : rng->Int(-255, 0));
    const int32_t high = kind == 0 ? 0 : std::min<int32_t>(255, low + 255);
    for (int32_t k = 0; k < input_size; ++k) {
      int32_t v = rng->Int(low, high);
      if (kind == 2) v = k == 0 ? low : (k == 1 ? high : 0);
      const size_t at = static_cast<size_t>(r) * input_size + k;
      key.integers[at] = v;
      key.bits[at] = gemm_ref::FloatToBf16Bits(static_cast<float>(v));
    }
    key.row_scale[static_cast<size_t>(r)] =
        kind == 0 ? 0.0f : (0.002f + 0.015f * rng->Unit());
    key.row_sum[static_cast<size_t>(r)] = (rng->Unit() - 0.5f) * 30.0f;
  }
  return key;
}

HostMember MakeMember(int32_t key, int32_t bit_width, int32_t output_size,
                      int32_t input_size, bool centered, int32_t output,
                      int32_t offset, Rng* rng) {
  HostMember m;
  m.key = key;
  m.bit_width = bit_width;
  m.output_size = output_size;
  m.centered = centered;
  m.output = output;
  m.offset = offset;
  const size_t bytes = static_cast<size_t>(output_size) * input_size *
                       static_cast<size_t>(bit_width) / 8;
  m.packed.resize(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    m.packed[i] = static_cast<uint8_t>(rng->Next() >> 24);
  }
  m.scales.resize(static_cast<size_t>(output_size));
  for (int32_t n = 0; n < output_size; ++n) {
    m.scales[static_cast<size_t>(n)] = 0.003f + 0.02f * rng->Unit();
  }
  m.weight_sums.resize(static_cast<size_t>(output_size));
  gemm_ref::RotatedLinearGemmWeightSums(m.packed.data(), bit_width, output_size,
                                        input_size, m.weight_sums.data());
  return m;
}

struct DeviceGroup {
  std::vector<CudaAlloc> keep;
  std::vector<LiteRtNvidiaRotatedLinearGemmKey> keys;
  std::vector<LiteRtNvidiaRotatedLinearGemmMember> members;
  std::vector<void*> outputs;
  std::vector<size_t> output_bytes;
  CudaAlloc workspace;
  size_t workspace_bytes = 0;
};

void UploadGroup(const GroupCase& g, DeviceGroup* dev) {
  dev->keep.clear();
  dev->keys.clear();
  dev->members.clear();
  dev->outputs.clear();
  dev->output_bytes.clear();
  for (const OutputSpec& out : g.outputs) {
    const size_t elem = out.fp32 ? sizeof(float) : sizeof(uint16_t);
    const size_t bytes =
        static_cast<size_t>(g.rows) * static_cast<size_t>(out.stride) * elem;
    dev->keep.push_back(AllocCuda(bytes));
    dev->outputs.push_back(dev->keep.back().get());
    dev->output_bytes.push_back(bytes);
  }
  for (const HostKey& k : g.keys) {
    LiteRtNvidiaRotatedLinearGemmKey dk = {};
    dev->keep.push_back(Upload(k.bits));
    dk.integers = dev->keep.back().get();
    dev->keep.push_back(Upload(k.row_scale));
    dk.row_scale = static_cast<const float*>(dev->keep.back().get());
    dev->keep.push_back(Upload(k.row_sum));
    dk.row_sum = static_cast<const float*>(dev->keep.back().get());
    dev->keys.push_back(dk);
  }
  for (const HostMember& m : g.members) {
    LiteRtNvidiaRotatedLinearGemmMember dm = {};
    dm.key = m.key;
    dm.bit_width = m.bit_width;
    if (m.weight_lead_bytes > 0 || m.weight_tail_canary > 0) {
      std::vector<uint8_t> padded(
          m.weight_lead_bytes + m.packed.size() + m.weight_tail_canary,
          kCanary);
      std::memcpy(padded.data() + m.weight_lead_bytes, m.packed.data(),
                  m.packed.size());
      dev->keep.push_back(Upload(padded));
      dm.packed_weights = static_cast<const uint8_t*>(dev->keep.back().get()) +
                          m.weight_lead_bytes;
    } else {
      dev->keep.push_back(Upload(m.packed));
      dm.packed_weights = static_cast<const uint8_t*>(dev->keep.back().get());
    }
    dev->keep.push_back(Upload(m.scales));
    dm.scales = static_cast<const float*>(dev->keep.back().get());
    dev->keep.push_back(Upload(m.weight_sums));
    dm.weight_sums = static_cast<const float*>(dev->keep.back().get());
    dm.output = dev->outputs[static_cast<size_t>(m.output)];
    dm.output_size = m.output_size;
    dm.output_stride = g.outputs[static_cast<size_t>(m.output)].stride;
    dm.output_offset = m.offset;
    dm.centered = m.centered ? 1 : 0;
    dm.output_fp32 = g.outputs[static_cast<size_t>(m.output)].fp32 ? 1 : 0;
    dev->members.push_back(dm);
  }
  dev->workspace_bytes = LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(
      g.rows, g.input_size, static_cast<int32_t>(g.keys.size()));
  ASSERT_GT(dev->workspace_bytes, 0u);
  dev->workspace = AllocCuda(dev->workspace_bytes);
}

using Buffers = std::vector<std::vector<uint8_t>>;

void ResetOutputs(const DeviceGroup& dev) {
  for (size_t i = 0; i < dev.outputs.size(); ++i) {
    ASSERT_EQ(cudaMemset(dev.outputs[i], kCanary, dev.output_bytes[i]),
              cudaSuccess);
  }
  ASSERT_EQ(cudaMemset(dev.workspace.get(), kCanary, dev.workspace_bytes),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

void DownloadOutputs(const DeviceGroup& dev, Buffers* out) {
  out->resize(dev.outputs.size());
  for (size_t i = 0; i < dev.outputs.size(); ++i) {
    (*out)[i].resize(dev.output_bytes[i]);
    ASSERT_EQ(cudaMemcpy((*out)[i].data(), dev.outputs[i], dev.output_bytes[i],
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
}

Buffers ExpectedOutputs(const GroupCase& g) {
  Buffers out(g.outputs.size());
  for (size_t i = 0; i < g.outputs.size(); ++i) {
    const size_t elem = g.outputs[i].fp32 ? sizeof(float) : sizeof(uint16_t);
    out[i].assign(static_cast<size_t>(g.rows) *
                      static_cast<size_t>(g.outputs[i].stride) * elem,
                  kCanary);
  }
  for (const HostMember& m : g.members) {
    const HostKey& k = g.keys[static_cast<size_t>(m.key)];
    const OutputSpec& spec = g.outputs[static_cast<size_t>(m.output)];
    const size_t elem = spec.fp32 ? sizeof(float) : sizeof(uint16_t);
    std::vector<float> row_out(static_cast<size_t>(m.output_size));
    for (int32_t r = 0; r < g.rows; ++r) {
      gemm_ref::RotatedLinearGemmReferenceRow(
          k.integers.data() + static_cast<size_t>(r) * g.input_size,
          k.row_scale[static_cast<size_t>(r)],
          k.row_sum[static_cast<size_t>(r)], m.packed.data(), m.bit_width,
          m.scales.data(), m.output_size, g.input_size, m.centered,
          row_out.data());
      for (int32_t n = 0; n < m.output_size; ++n) {
        const size_t byte_at =
            (static_cast<size_t>(r) * spec.stride + m.offset + n) * elem;
        if (spec.fp32) {
          std::memcpy(out[static_cast<size_t>(m.output)].data() + byte_at,
                      &row_out[static_cast<size_t>(n)], sizeof(float));
        } else {
          const uint16_t bf =
              gemm_ref::FloatToBf16Bits(row_out[static_cast<size_t>(n)]);
          std::memcpy(out[static_cast<size_t>(m.output)].data() + byte_at, &bf,
                      sizeof(uint16_t));
        }
      }
    }
  }
  return out;
}

void ExpectSameBuffers(const Buffers& expected, const Buffers& actual) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(actual[i].size(), expected[i].size()) << "output " << i;
    if (std::memcmp(actual[i].data(), expected[i].data(), expected[i].size()) !=
        0) {
      for (size_t b = 0; b < expected[i].size(); ++b) {
        ASSERT_EQ(actual[i][b], expected[i][b])
            << "output " << i << " byte " << b;
      }
    }
  }
}

void RunGroup(const GroupCase& g, const DeviceGroup& dev, int32_t geometry,
              Buffers* out) {
  const ScopedGeometry scoped(geometry);
  ASSERT_NO_FATAL_FAILURE(ResetOutputs(dev));
  ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
                dev.members.data(), static_cast<int32_t>(dev.members.size()),
                g.rows, g.input_size, dev.workspace.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(DownloadOutputs(dev, out));
}

// Captures one LiteRtNvidiaLaunchRotatedLinearGemmGroup call under thread-local
// capture and returns the kernel function pointers of its GEMM nodes (skipping
// the leading prep node(s)).
void CaptureGemmKernelFuncs(const GroupCase& g, const DeviceGroup& dev,
                            int32_t geometry, std::vector<void*>* gemm_funcs) {
  const ScopedGeometry scoped(geometry);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearGemmGroup(
      dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
      dev.members.data(), static_cast<int32_t>(dev.members.size()), g.rows,
      g.input_size, dev.workspace.get(), stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(status, cudaSuccess);
  size_t n = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &n), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(n);
  ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &n), cudaSuccess);
  const size_t prep_nodes = (g.keys.size() + 7) / 8;
  ASSERT_GT(n, prep_nodes);
  gemm_funcs->clear();
  for (size_t i = prep_nodes; i < n; ++i) {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    ASSERT_EQ(cudaGraphNodeGetType(nodes[i], &type), cudaSuccess);
    ASSERT_EQ(type, cudaGraphNodeTypeKernel);
    cudaKernelNodeParams params = {};
    ASSERT_EQ(cudaGraphKernelNodeGetParams(nodes[i], &params), cudaSuccess);
    gemm_funcs->push_back(params.func);
  }
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

struct HostPrefillKey {
  int32_t d = 0;
  int32_t two_stage = 0;
  std::vector<float> rot_d;
  std::vector<float> rot_m;
};

struct PrefillCase {
  int32_t rows = 0;
  int32_t input_size = 0;
  std::vector<uint16_t> x;
  std::vector<HostPrefillKey> keys;
  std::vector<HostMember> members;
  std::vector<OutputSpec> outputs;
};

struct DevicePrefill {
  std::vector<CudaAlloc> keep;
  CudaAlloc x;
  std::vector<LiteRtNvidiaRotatedLinearPrefillKey> keys;
  std::vector<LiteRtNvidiaRotatedLinearGemmMember> members;
  std::vector<void*> outputs;
  std::vector<size_t> output_bytes;
  CudaAlloc workspace;
  size_t workspace_bytes = 0;
};

std::vector<uint16_t> MakeBf16Input(int32_t rows, int32_t input_size,
                                    Rng* rng) {
  std::vector<uint16_t> x(static_cast<size_t>(rows) * input_size);
  for (size_t i = 0; i < x.size(); ++i) {
    const float v = (rng->Unit() - 0.5f) * 4.0f;
    x[i] = gemm_ref::FloatToBf16Bits(v);
  }
  return x;
}

HostPrefillKey MakePrefillKey(int32_t input_size, int32_t d, int32_t two_stage,
                              bool identity, Rng* rng) {
  HostPrefillKey k;
  k.d = d;
  k.two_stage = two_stage;
  if (d > 0) {
    k.rot_d.assign(static_cast<size_t>(d) * d, 0.0f);
    if (identity) {
      for (int32_t i = 0; i < d; ++i) {
        k.rot_d[static_cast<size_t>(i) * d + i] = 1.0f;
      }
    } else {
      const float inv = 1.0f / std::sqrt(static_cast<float>(d));
      for (float& v : k.rot_d) v = (rng->Unit() - 0.5f) * 2.0f * inv;
    }
    if (two_stage != 0) {
      const int32_t m = input_size / d;
      k.rot_m.assign(static_cast<size_t>(m) * m, 0.0f);
      if (identity) {
        for (int32_t i = 0; i < m; ++i) {
          k.rot_m[static_cast<size_t>(i) * m + i] = 1.0f;
        }
      } else {
        const float inv = 1.0f / std::sqrt(static_cast<float>(m));
        for (float& v : k.rot_m) v = (rng->Unit() - 0.5f) * 2.0f * inv;
      }
    }
  }
  return k;
}

void UploadPrefill(const PrefillCase& pc, DevicePrefill* dev) {
  dev->keep.clear();
  dev->keys.clear();
  dev->members.clear();
  dev->outputs.clear();
  dev->output_bytes.clear();
  dev->x = Upload(pc.x);
  for (const OutputSpec& out : pc.outputs) {
    const size_t elem = out.fp32 ? sizeof(float) : sizeof(uint16_t);
    const size_t bytes =
        static_cast<size_t>(pc.rows) * static_cast<size_t>(out.stride) * elem;
    dev->keep.push_back(AllocCuda(bytes));
    dev->outputs.push_back(dev->keep.back().get());
    dev->output_bytes.push_back(bytes);
  }
  for (const HostPrefillKey& k : pc.keys) {
    LiteRtNvidiaRotatedLinearPrefillKey dk = {};
    dk.d = k.d;
    dk.two_stage = k.two_stage;
    if (!k.rot_d.empty()) {
      dev->keep.push_back(Upload(k.rot_d));
      dk.rot_d = static_cast<const float*>(dev->keep.back().get());
    }
    if (!k.rot_m.empty()) {
      dev->keep.push_back(Upload(k.rot_m));
      dk.rot_m = static_cast<const float*>(dev->keep.back().get());
    }
    dev->keys.push_back(dk);
  }
  for (const HostMember& m : pc.members) {
    LiteRtNvidiaRotatedLinearGemmMember dm = {};
    dm.key = m.key;
    dm.bit_width = m.bit_width;
    dev->keep.push_back(Upload(m.packed));
    dm.packed_weights = static_cast<const uint8_t*>(dev->keep.back().get());
    dev->keep.push_back(Upload(m.scales));
    dm.scales = static_cast<const float*>(dev->keep.back().get());
    dev->keep.push_back(Upload(m.weight_sums));
    dm.weight_sums = static_cast<const float*>(dev->keep.back().get());
    dm.output = dev->outputs[static_cast<size_t>(m.output)];
    dm.output_size = m.output_size;
    dm.output_stride = pc.outputs[static_cast<size_t>(m.output)].stride;
    dm.output_offset = m.offset;
    dm.centered = m.centered ? 1 : 0;
    dm.output_fp32 = pc.outputs[static_cast<size_t>(m.output)].fp32 ? 1 : 0;
    dev->members.push_back(dm);
  }
  dev->workspace_bytes =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
          pc.rows, pc.input_size, dev->keys.data(),
          static_cast<int32_t>(dev->keys.size()));
  ASSERT_GT(dev->workspace_bytes, 0u);
  dev->workspace = AllocCuda(dev->workspace_bytes);
}

void ResetPrefillOutputs(const DevicePrefill& dev) {
  for (size_t i = 0; i < dev.outputs.size(); ++i) {
    ASSERT_EQ(cudaMemset(dev.outputs[i], kCanary, dev.output_bytes[i]),
              cudaSuccess);
  }
  // Fill the entire workspace (including the split-K scratch region) with
  // non-zero garbage before every call.
  ASSERT_EQ(cudaMemset(dev.workspace.get(), kCanary, dev.workspace_bytes),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

void DownloadPrefillOutputs(const DevicePrefill& dev, Buffers* out) {
  out->resize(dev.outputs.size());
  for (size_t i = 0; i < dev.outputs.size(); ++i) {
    (*out)[i].resize(dev.output_bytes[i]);
    ASSERT_EQ(cudaMemcpy((*out)[i].data(), dev.outputs[i], dev.output_bytes[i],
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
}

void RunPrefill(const PrefillCase& pc, const DevicePrefill& dev,
                int32_t stages_mode, int32_t split_k_mode, Buffers* out) {
  const ScopedGeometry scoped_geom(
      stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean
          ? kLiteRtNvidiaRotatedLinearGemmGeometryUniform
          : kLiteRtNvidiaRotatedLinearGemmGeometryLegacy);
  const ScopedStages scoped_stages(stages_mode);
  const ScopedSplitK scoped_split(split_k_mode);
  ASSERT_NO_FATAL_FAILURE(ResetPrefillOutputs(dev));
  ASSERT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
          dev.x.get(), dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
          dev.members.data(), static_cast<int32_t>(dev.members.size()), pc.rows,
          pc.input_size, dev.workspace.get(), /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(DownloadPrefillOutputs(dev, out));
}

void CountPrefillNodes(const PrefillCase& pc, const DevicePrefill& dev,
                       int32_t stages_mode, int32_t split_k_mode,
                       size_t* num_nodes) {
  const ScopedGeometry scoped_geom(
      stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean
          ? kLiteRtNvidiaRotatedLinearGemmGeometryUniform
          : kLiteRtNvidiaRotatedLinearGemmGeometryLegacy);
  const ScopedStages scoped_stages(stages_mode);
  const ScopedSplitK scoped_split(split_k_mode);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
      dev.x.get(), dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
      dev.members.data(), static_cast<int32_t>(dev.members.size()), pc.rows,
      pc.input_size, dev.workspace.get(), stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(status, cudaSuccess);
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, num_nodes), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

constexpr int32_t kGeometries[] = {
    kLiteRtNvidiaRotatedLinearGemmGeometryLegacy,
    kLiteRtNvidiaRotatedLinearGemmGeometryUniform,
    kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm,
};

TEST(RotatedLinearGemmTileTest, GeometryGraphCaptureFirstLaunch) {
  SKIP_WITHOUT_DEVICE();
  // First launch of every geometry and every bit width under thread-local CUDA
  // graph capture (which opts in to dynamic shared memory via relaxed capture
  // mode), replayed three times on fresh activation data against the host
  // reference.
  constexpr int32_t kRows = 128;
  constexpr int32_t kInput = 256;
  for (const int32_t geometry : kGeometries) {
    for (const int32_t bits : {2, 4, 8}) {
      SCOPED_TRACE(::testing::Message()
                   << "geometry=" << geometry << " bits=" << bits);
      Rng rng(1000u + static_cast<uint32_t>(geometry * 100 + bits));
      GroupCase g;
      g.rows = kRows;
      g.input_size = kInput;
      g.keys.push_back(MakeKey(kRows, kInput, &rng));
      g.members.push_back(
          MakeMember(0, bits, 130, kInput, bits == 2, 0, 1, &rng));
      g.members.push_back(MakeMember(0, bits, 17, kInput, false, 1, 2, &rng));
      g.outputs.push_back({133, false});
      g.outputs.push_back({21, true});
      DeviceGroup dev;
      ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));
      ASSERT_NO_FATAL_FAILURE(ResetOutputs(dev));

      const ScopedGeometry scoped(geometry);
      const ScopedStages stages_off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearGemmGroup(
          dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
          dev.members.data(), static_cast<int32_t>(dev.members.size()), g.rows,
          g.input_size, dev.workspace.get(), stream);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(status, cudaSuccess);
      size_t num_nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
      EXPECT_EQ(num_nodes, 2u);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (int replay = 0; replay < 3; ++replay) {
        SCOPED_TRACE(::testing::Message() << "replay=" << replay);
        if (replay > 0) {
          g.keys[0] = MakeKey(kRows, kInput, &rng);
          ASSERT_EQ(cudaMemcpy(const_cast<void*>(dev.keys[0].integers),
                               g.keys[0].bits.data(),
                               g.keys[0].bits.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(const_cast<float*>(dev.keys[0].row_scale),
                               g.keys[0].row_scale.data(),
                               g.keys[0].row_scale.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(const_cast<float*>(dev.keys[0].row_sum),
                               g.keys[0].row_sum.data(),
                               g.keys[0].row_sum.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
        }
        ASSERT_NO_FATAL_FAILURE(ResetOutputs(dev));
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        Buffers actual;
        ASSERT_NO_FATAL_FAILURE(DownloadOutputs(dev, &actual));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(ExpectedOutputs(g), actual));
      }
      ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
  // Lean stages (G1.5a / G1.5b) first launch under thread-local capture.
  for (const int32_t stages_mode :
       {kLiteRtNvidiaRotatedLinearGemmStagesLean,
        kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
    for (const int32_t bits : {2, 4, 8}) {
      SCOPED_TRACE(::testing::Message()
                   << "stages=" << stages_mode << " bits=" << bits);
      Rng rng(1500u + static_cast<uint32_t>(stages_mode * 31 + bits));
      GroupCase g;
      g.rows = kRows;
      g.input_size = kInput;
      g.keys.push_back(MakeKey(kRows, kInput, &rng));
      g.members.push_back(
          MakeMember(0, bits, 130, kInput, bits == 2, 0, 1, &rng));
      g.members.push_back(MakeMember(0, bits, 4, kInput, false, 1, 2, &rng));
      g.outputs.push_back({133, false});
      g.outputs.push_back({9, true});
      DeviceGroup dev;
      ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));
      ASSERT_NO_FATAL_FAILURE(ResetOutputs(dev));

      const ScopedStages scoped(stages_mode);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearGemmGroup(
          dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
          dev.members.data(), static_cast<int32_t>(dev.members.size()), g.rows,
          g.input_size, dev.workspace.get(), stream);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(status, cudaSuccess);
      size_t num_nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
      EXPECT_EQ(num_nodes, 2u);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      for (int replay = 0; replay < 3; ++replay) {
        if (replay > 0) {
          g.keys[0] = MakeKey(kRows, kInput, &rng);
          ASSERT_EQ(cudaMemcpy(const_cast<void*>(dev.keys[0].integers),
                               g.keys[0].bits.data(),
                               g.keys[0].bits.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(const_cast<float*>(dev.keys[0].row_scale),
                               g.keys[0].row_scale.data(),
                               g.keys[0].row_scale.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaMemcpy(const_cast<float*>(dev.keys[0].row_sum),
                               g.keys[0].row_sum.data(),
                               g.keys[0].row_sum.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
        }
        ASSERT_NO_FATAL_FAILURE(ResetOutputs(dev));
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        Buffers actual;
        ASSERT_NO_FATAL_FAILURE(DownloadOutputs(dev, &actual));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(ExpectedOutputs(g), actual));
      }
      ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

TEST(RotatedLinearGemmTileTest, SplitKGraphCaptureFirstLaunch) {
  SKIP_WITHOUT_DEVICE();
  // First launch of split-K parts + finish kernels (under both legacy stages=0
  // and lean stages=1, mixed-width) under thread-local CUDA graph capture,
  // replayed three times on fresh data against unsplit output.
  constexpr int32_t kRows = 128;
  constexpr int32_t kInput = 2048;
  for (const int32_t stages_mode :
       {kLiteRtNvidiaRotatedLinearGemmStagesOff,
        kLiteRtNvidiaRotatedLinearGemmStagesLean,
        kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
    SCOPED_TRACE(::testing::Message() << "stages=" << stages_mode);
    Rng rng(1900u + static_cast<uint32_t>(stages_mode * 17));
    PrefillCase pc;
    pc.rows = kRows;
    pc.input_size = kInput;
    pc.x = MakeBf16Input(kRows, kInput, &rng);
    pc.keys.push_back(MakePrefillKey(kInput, 64, 1, false, &rng));
    pc.keys.push_back(MakePrefillKey(kInput, 0, 0, false, &rng));
    pc.members.push_back(MakeMember(0, 4, 130, kInput, false, 0, 1, &rng));
    pc.members.push_back(MakeMember(1, 8, 4, kInput, false, 1, 2, &rng));
    pc.members.push_back(MakeMember(0, 2, 17, kInput, true, 1, 8, &rng));
    pc.outputs.push_back({135, false});
    pc.outputs.push_back({30, true});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));

    size_t unsplit_nodes = 0;
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
        kLiteRtNvidiaRotatedLinearGemmSplitKOff, &unsplit_nodes));

    const ScopedGeometry scoped_geom(
        kLiteRtNvidiaRotatedLinearGemmGeometryLegacy);
    const ScopedStages scoped_stages(stages_mode);
    const ScopedSplitK scoped_split(2);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
        dev.x.get(), dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
        dev.members.data(), static_cast<int32_t>(dev.members.size()), pc.rows,
        pc.input_size, dev.workspace.get(), stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    size_t split_nodes = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &split_nodes), cudaSuccess);
    // Combined mixed-width split-K parts + 1 shared finish = +1 GEMM node vs 1.
    EXPECT_EQ(split_nodes, unsplit_nodes + 1u);
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

    for (int replay = 0; replay < 3; ++replay) {
      SCOPED_TRACE(::testing::Message() << "replay=" << replay);
      if (replay > 0) {
        pc.x = MakeBf16Input(kRows, kInput, &rng);
        ASSERT_EQ(
            cudaMemcpy(dev.x.get(), pc.x.data(), pc.x.size() * sizeof(uint16_t),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
      }
      Buffers expected;
      ASSERT_NO_FATAL_FAILURE(
          RunPrefill(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                     kLiteRtNvidiaRotatedLinearGemmSplitKOff, &expected));
      ASSERT_NO_FATAL_FAILURE(ResetPrefillOutputs(dev));
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      Buffers actual;
      ASSERT_NO_FATAL_FAILURE(DownloadPrefillOutputs(dev, &actual));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(expected, actual));
    }
    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  }
}

TEST(RotatedLinearGemmTileTest, GeometriesMatchLegacyBitForBit) {
  SKIP_WITHOUT_DEVICE();
  const ScopedStages stages_off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
  // 1. Uniform-width matrix of shapes anchored on Legacy (mode 0) and on the
  // host reference for small shapes.
  struct ShapeCase {
    int32_t rows;
    int32_t input_size;
    int32_t output_size;
    int32_t bits;
    bool centered;
    bool fp32;
    bool check_host;
  };
  const ShapeCase uniform_cases[] = {
      {128, 128, 1, 2, true, false, true},
      {128, 128, 4, 4, false, true, true},
      {128, 128, 127, 8, false, false, true},
      {128, 384, 128, 2, true, true, true},
      {128, 384, 129, 4, false, false, true},
      {384, 384, 256, 8, false, true, false},
      {384, 2048, 257, 4, false, false, false},
      {1024, 2048, 1000, 2, true, false, false},
      {1024, 8192, 257, 4, false, true, false},
      {1024, 8192, 129, 8, false, false, false},
  };
  uint32_t seed = 2100u;
  for (const ShapeCase& sc : uniform_cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << sc.rows << " I=" << sc.input_size
                 << " O=" << sc.output_size << " bits=" << sc.bits
                 << " centered=" << sc.centered << " fp32=" << sc.fp32);
    Rng rng(++seed);
    GroupCase g;
    g.rows = sc.rows;
    g.input_size = sc.input_size;
    g.keys.push_back(MakeKey(sc.rows, sc.input_size, &rng));
    g.members.push_back(MakeMember(0, sc.bits, sc.output_size, sc.input_size,
                                   sc.centered, 0, 3, &rng));
    g.outputs.push_back({sc.output_size + 7, sc.fp32});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));
    Buffers legacy;
    ASSERT_NO_FATAL_FAILURE(RunGroup(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &legacy));
    if (sc.check_host) {
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(ExpectedOutputs(g), legacy));
    }
    for (const int32_t geometry : kGeometries) {
      if (geometry == kLiteRtNvidiaRotatedLinearGemmGeometryLegacy) continue;
      SCOPED_TRACE(::testing::Message() << "geometry=" << geometry);
      Buffers got;
      ASSERT_NO_FATAL_FAILURE(RunGroup(g, dev, geometry, &got));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy, got));
    }
  }

  // 2. Multi-member (1..17 members) and mixed-width batches both below and
  // above the SM-count split threshold (forced via hook), verifying both exact
  // output bits and dispatch kernel selection.
  const int32_t member_counts[] = {1, 3, 8, 9, 17};
  const int32_t widths[3] = {2, 4, 8};
  const int32_t out_sizes[8] = {1, 4, 127, 128, 129, 256, 257, 64};
  for (const int32_t num_members : member_counts) {
    for (const int32_t forced_sms : {1, 10000}) {
      SCOPED_TRACE(::testing::Message() << "members=" << num_members
                                        << " forced_sms=" << forced_sms);
      Rng rng(++seed);
      const int32_t rows = num_members == 17 ? 128 : 384;
      const int32_t input_size = num_members == 17 ? 384 : 2048;
      const int32_t num_keys = std::min<int32_t>(num_members, 3);
      GroupCase g;
      g.rows = rows;
      g.input_size = input_size;
      for (int32_t k = 0; k < num_keys; ++k) {
        g.keys.push_back(MakeKey(rows, input_size, &rng));
      }
      int32_t cols[2] = {1, 2};
      for (int32_t i = 0; i < num_members; ++i) {
        const int32_t out_idx = i % 3 == 2 ? 1 : 0;
        const int32_t o = out_sizes[i % 8];
        const int32_t bw = widths[i % 3];
        g.members.push_back(MakeMember(i % num_keys, bw, o, input_size,
                                       bw == 2 && (i % 2 == 0), out_idx,
                                       cols[out_idx], &rng));
        cols[out_idx] += o;
      }
      g.outputs.push_back({cols[0] + 3, false});
      g.outputs.push_back({cols[1] + 5, true});
      DeviceGroup dev;
      ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));
      const ScopedSmCount sms(forced_sms);
      Buffers legacy;
      ASSERT_NO_FATAL_FAILURE(RunGroup(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &legacy));
      for (const int32_t geometry : kGeometries) {
        if (geometry == kLiteRtNvidiaRotatedLinearGemmGeometryLegacy) continue;
        Buffers got;
        ASSERT_NO_FATAL_FAILURE(RunGroup(g, dev, geometry, &got));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy, got));
      }
      if (num_members == 3) {
        // 3 members with distinct widths {2, 4, 8} in one non-split-K batch:
        // always stays on 1 combined launch regardless of SM count (G2).
        std::vector<void*> funcs0;
        std::vector<void*> funcs1;
        ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
            g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &funcs0));
        ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
            g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryUniform, &funcs1));
        ASSERT_EQ(funcs0.size(), 1u);
        ASSERT_EQ(funcs1.size(), 1u);
        EXPECT_EQ(funcs1[0], funcs0[0]);
      }
    }
  }
}

TEST(RotatedLinearGemmTileTest, GeometryFallsBackWhenOccupancyIsOne) {
  SKIP_WITHOUT_DEVICE();
  const ScopedStages stages_off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
  constexpr int32_t kRows = 128;
  constexpr int32_t kInput = 256;
  for (const int32_t bits : {2, 4, 8}) {
    SCOPED_TRACE(::testing::Message() << "bits=" << bits);
    Rng rng(3100u + static_cast<uint32_t>(bits));
    GroupCase g;
    g.rows = kRows;
    g.input_size = kInput;
    g.keys.push_back(MakeKey(kRows, kInput, &rng));
    g.members.push_back(
        MakeMember(0, bits, 130, kInput, bits == 2, 0, 1, &rng));
    g.members.push_back(MakeMember(0, bits, 17, kInput, false, 1, 2, &rng));
    g.outputs.push_back({133, false});
    g.outputs.push_back({21, true});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));

    Buffers legacy;
    ASSERT_NO_FATAL_FAILURE(RunGroup(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &legacy));

    std::vector<void*> funcs_uniform;
    std::vector<void*> funcs_two_block;
    ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryUniform, &funcs_uniform));
    ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm,
        &funcs_two_block));
    ASSERT_EQ(funcs_uniform.size(), 1u);
    ASSERT_EQ(funcs_two_block.size(), 1u);
    EXPECT_NE(funcs_two_block[0], funcs_uniform[0]);

    {
      const ScopedMaxBlocksPerSm force_one(1);
      std::vector<void*> funcs_fallback;
      ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm,
          &funcs_fallback));
      ASSERT_EQ(funcs_fallback.size(), 1u);
      EXPECT_EQ(funcs_fallback[0], funcs_uniform[0]);

      Buffers got;
      ASSERT_NO_FATAL_FAILURE(RunGroup(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm, &got));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy, got));
    }

    std::vector<void*> funcs_restored;
    ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm,
        &funcs_restored));
    ASSERT_EQ(funcs_restored.size(), 1u);
    EXPECT_EQ(funcs_restored[0], funcs_two_block[0]);
  }
}

TEST(RotatedLinearGemmTileTest, LeanStagesMatchLegacyBitForBit) {
  SKIP_WITHOUT_DEVICE();
  // §5.5 matrix: widths {2,4,8}, I {128,384,640,2048,8192}, O {1,4,127,128,
  // 129,256,1000}, unaligned-to-128 weight bases (every 16-byte offset),
  // 1..9 members (incl. small mixed-width batches), and tail canary after the
  // weight buffer.
  struct CaseSpec {
    int32_t rows;
    int32_t input_size;
    int32_t output_size;
    int32_t bits;
    bool centered;
    bool fp32;
    size_t lead_bytes;
  };
  const CaseSpec cases[] = {
      {128, 128, 1, 2, true, false, 0},
      {128, 128, 4, 8, false, true, 16},
      {128, 384, 127, 4, false, false, 32},
      {128, 384, 128, 8, false, true, 48},
      {128, 640, 129, 2, true, false, 64},
      {128, 640, 256, 4, false, true, 80},
      {128, 640, 4, 8, false, false, 96},
      {384, 2048, 256, 8, false, false, 112},
      {384, 2048, 1000, 4, false, false, 48},
      {384, 2048, 129, 2, true, true, 16},
      {1024, 8192, 4, 8, false, false, 32},
      {1024, 8192, 256, 4, false, true, 64},
  };
  uint32_t seed = 4100u;
  for (const CaseSpec& cs : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << cs.rows << " I=" << cs.input_size
                 << " O=" << cs.output_size << " bits=" << cs.bits
                 << " lead=" << cs.lead_bytes);
    Rng rng(++seed);
    GroupCase g;
    g.rows = cs.rows;
    g.input_size = cs.input_size;
    g.keys.push_back(MakeKey(cs.rows, cs.input_size, &rng));
    HostMember m = MakeMember(0, cs.bits, cs.output_size, cs.input_size,
                              cs.centered, 0, 3, &rng);
    m.weight_lead_bytes = cs.lead_bytes;
    m.weight_tail_canary = 256;
    g.members.push_back(std::move(m));
    g.outputs.push_back({cs.output_size + 7, cs.fp32});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));

    Buffers legacy;
    {
      const ScopedStages stages_off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
      ASSERT_NO_FATAL_FAILURE(RunGroup(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &legacy));
    }
    for (const int32_t stages_mode :
         {kLiteRtNvidiaRotatedLinearGemmStagesLean,
          kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
      SCOPED_TRACE(::testing::Message() << "stages=" << stages_mode);
      Buffers got;
      const ScopedStages scoped_stages(stages_mode);
      ASSERT_NO_FATAL_FAILURE(
          RunGroup(g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &got));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy, got));
    }
  }

  // Multi-member (1..9) mixed-width batches (including small-grid {8,3}-like
  // O=256 INT4 + O=4 INT8): lean stages must split per width even when
  // total_blocks <= SM count, and match Legacy bit-for-bit.
  const int32_t member_counts[] = {1, 2, 3, 8, 9};
  const int32_t widths[3] = {4, 8, 2};
  const int32_t outs[6] = {256, 4, 1, 127, 129, 64};
  for (const int32_t num_members : member_counts) {
    SCOPED_TRACE(::testing::Message() << "members=" << num_members);
    Rng rng(++seed);
    const int32_t rows = 128;
    const int32_t input_size = 640;
    const int32_t num_keys = std::min<int32_t>(num_members, 2);
    GroupCase g;
    g.rows = rows;
    g.input_size = input_size;
    for (int32_t k = 0; k < num_keys; ++k) {
      g.keys.push_back(MakeKey(rows, input_size, &rng));
    }
    int32_t cols[2] = {1, 2};
    for (int32_t i = 0; i < num_members; ++i) {
      const int32_t out_idx = i % 3 == 2 ? 1 : 0;
      const int32_t bw = widths[i % 3];
      const int32_t o = outs[i % 6];
      HostMember m =
          MakeMember(i % num_keys, bw, o, input_size, bw == 2 && (i % 2 == 0),
                     out_idx, cols[out_idx], &rng);
      m.weight_lead_bytes = static_cast<size_t>((i % 8) * 16);
      m.weight_tail_canary = 128;
      g.members.push_back(std::move(m));
      cols[out_idx] += o;
    }
    g.outputs.push_back({cols[0] + 3, false});
    g.outputs.push_back({cols[1] + 5, true});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));

    const ScopedSmCount huge_sms(10000);
    Buffers legacy;
    {
      const ScopedStages stages_off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
      ASSERT_NO_FATAL_FAILURE(RunGroup(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &legacy));
    }
    for (const int32_t stages_mode :
         {kLiteRtNvidiaRotatedLinearGemmStagesLean,
          kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
      SCOPED_TRACE(::testing::Message() << "stages=" << stages_mode);
      Buffers got;
      const ScopedStages scoped_stages(stages_mode);
      ASSERT_NO_FATAL_FAILURE(
          RunGroup(g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &got));
      if (num_members == 2) {
        // Mixed-width non-split-K batch stays on 1 combined launch (G2).
        std::vector<void*> funcs;
        ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
            g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &funcs));
        EXPECT_EQ(funcs.size(), 1u);
      }
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy, got));
    }
  }
}

TEST(RotatedLinearGemmTileTest, SplitKMatchesUnsplitBitForBit) {
  SKIP_WITHOUT_DEVICE();
  // §5.5: forced s in {2, 3, 4, 5, 8} and automatic against off; I in
  // {2048, 2176, 4096, 8192}; uniform and mixed widths; O in
  // {1, 4, 127, 256, 384}; 1..9 members; stages 0, 1, and 2 (whole-line);
  // extreme sums; garbage in scratch before every call.
  struct SplitCase {
    int32_t rows;
    int32_t input_size;
    int32_t d;
    int32_t two_stage;
    std::vector<int32_t> widths;
    std::vector<int32_t> outs;
    bool check_auto;
  };
  const SplitCase cases[] = {
      {128, 2048, 64, 1, {2}, {127}, true},
      {128, 2048, 64, 1, {4}, {256}, true},
      {128, 2048, 64, 1, {8}, {1}, true},
      {128, 2176, 128, 0, {2}, {127}, true},
      {128, 2176, 128, 0, {4}, {127}, true},
      {128, 2176, 128, 0, {4, 8}, {127, 4}, true},
      {128, 4096, 64, 1, {2, 4, 8}, {1, 127, 4}, true},
      {256, 8192, 128, 1, {4, 8}, {256, 4}, true},
      {128, 4096, 64, 1, {4}, {384}, false},
  };
  uint32_t seed = 6100u;
  for (const SplitCase& sc : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << sc.rows << " I=" << sc.input_size
                 << " n_members=" << sc.widths.size());
    Rng rng(++seed);
    PrefillCase pc;
    pc.rows = sc.rows;
    pc.input_size = sc.input_size;
    pc.x = MakeBf16Input(sc.rows, sc.input_size, &rng);
    pc.keys.push_back(
        MakePrefillKey(sc.input_size, sc.d, sc.two_stage, false, &rng));
    if (sc.widths.size() > 1) {
      pc.keys.push_back(MakePrefillKey(sc.input_size, 0, 0, false, &rng));
    }
    int32_t cols[2] = {1, 2};
    for (size_t i = 0; i < sc.widths.size(); ++i) {
      const int32_t out_idx = (i % 2 == 1) ? 1 : 0;
      const int32_t bw = sc.widths[i];
      const int32_t o = sc.outs[i];
      const int32_t key_idx = static_cast<int32_t>(i % pc.keys.size());
      pc.members.push_back(MakeMember(key_idx, bw, o, sc.input_size, bw == 2,
                                      out_idx, cols[out_idx], &rng));
      cols[out_idx] += o;
    }
    pc.outputs.push_back({cols[0] + 3, false});
    pc.outputs.push_back({cols[1] + 5, true});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));

    Buffers baseline;
    ASSERT_NO_FATAL_FAILURE(
        RunPrefill(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                   kLiteRtNvidiaRotatedLinearGemmSplitKOff, &baseline));
    for (const int32_t stages_mode :
         {kLiteRtNvidiaRotatedLinearGemmStagesOff,
          kLiteRtNvidiaRotatedLinearGemmStagesLean,
          kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
      for (const int32_t s : {2, 3, 4, 5, 6, 7, 8}) {
        SCOPED_TRACE(::testing::Message()
                     << "stages=" << stages_mode << " s=" << s);
        Buffers got;
        ASSERT_NO_FATAL_FAILURE(RunPrefill(pc, dev, stages_mode, s, &got));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(baseline, got));
      }
      if (sc.check_auto) {
        const ScopedSmCount sms(128);
        Buffers got;
        ASSERT_NO_FATAL_FAILURE(
            RunPrefill(pc, dev, stages_mode,
                       kLiteRtNvidiaRotatedLinearGemmSplitKAuto, &got));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(baseline, got));
      }
    }
  }

  // Multi-member batch (9 members spanning 2 GEMM batches).
  {
    Rng rng(++seed);
    constexpr int32_t kRows = 128;
    constexpr int32_t kInput = 4096;
    PrefillCase pc;
    pc.rows = kRows;
    pc.input_size = kInput;
    pc.x = MakeBf16Input(kRows, kInput, &rng);
    pc.keys.push_back(MakePrefillKey(kInput, 64, 1, false, &rng));
    pc.keys.push_back(MakePrefillKey(kInput, 0, 0, false, &rng));
    const int32_t widths[3] = {2, 4, 8};
    const int32_t outs[5] = {1, 4, 127, 64, 32};
    int32_t col = 1;
    for (int i = 0; i < 9; ++i) {
      const int32_t bw = widths[i % 3];
      const int32_t o = outs[i % 5];
      pc.members.push_back(
          MakeMember(i % 2, bw, o, kInput, bw == 2, 0, col, &rng));
      col += o;
    }
    pc.outputs.push_back({col + 3, false});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    Buffers baseline;
    ASSERT_NO_FATAL_FAILURE(
        RunPrefill(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                   kLiteRtNvidiaRotatedLinearGemmSplitKOff, &baseline));
    for (const int32_t stages_mode :
         {kLiteRtNvidiaRotatedLinearGemmStagesOff,
          kLiteRtNvidiaRotatedLinearGemmStagesLean,
          kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
      Buffers got;
      ASSERT_NO_FATAL_FAILURE(RunPrefill(pc, dev, stages_mode, 3, &got));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(baseline, got));
    }
  }

  // Extreme-sum inputs at I = 8192 (raw INT4 sums up to +-2^27 across splits).
  {
    Rng rng(++seed);
    constexpr int32_t kRows = 128;
    constexpr int32_t kInput = 8192;
    PrefillCase pc;
    pc.rows = kRows;
    pc.input_size = kInput;
    pc.x.resize(static_cast<size_t>(kRows) * kInput);
    for (int32_t r = 0; r < kRows; ++r) {
      const float lo = (r % 3 == 0) ? -2.0f : ((r % 3 == 1) ? 0.0f : -1.0f);
      const float hi = (r % 3 == 0) ? 0.0f : ((r % 3 == 1) ? 2.0f : 1.0f);
      const uint16_t b_lo = gemm_ref::FloatToBf16Bits(lo);
      const uint16_t b_hi = gemm_ref::FloatToBf16Bits(hi);
      for (int32_t k = 0; k < kInput; ++k) {
        const size_t at = static_cast<size_t>(r) * kInput + k;
        const uint16_t rest = (r % 2 == 0) ? b_lo : b_hi;
        pc.x[at] = (k == 0) ? b_lo : ((k == 1) ? b_hi : rest);
      }
    }
    pc.keys.push_back(MakePrefillKey(kInput, 128, 1, /*identity=*/true, &rng));
    const uint8_t extreme_byte[3] = {0xAA, 0x88, 0x80};
    const int32_t widths[3] = {2, 4, 8};
    int32_t col = 0;
    for (int w = 0; w < 3; ++w) {
      HostMember m = MakeMember(0, widths[w], 16, kInput, w == 0, 0, col, &rng);
      std::fill(m.packed.begin(), m.packed.end(), extreme_byte[w]);
      gemm_ref::RotatedLinearGemmWeightSums(m.packed.data(), widths[w], 16,
                                            kInput, m.weight_sums.data());
      pc.members.push_back(std::move(m));
      col += 16;
    }
    pc.outputs.push_back({col, true});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    Buffers baseline;
    ASSERT_NO_FATAL_FAILURE(
        RunPrefill(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                   kLiteRtNvidiaRotatedLinearGemmSplitKOff, &baseline));
    for (const int32_t stages_mode :
         {kLiteRtNvidiaRotatedLinearGemmStagesOff,
          kLiteRtNvidiaRotatedLinearGemmStagesLean,
          kLiteRtNvidiaRotatedLinearGemmStagesWholeLine}) {
      for (const int32_t s : {2, 5, 8}) {
        Buffers got;
        ASSERT_NO_FATAL_FAILURE(RunPrefill(pc, dev, stages_mode, s, &got));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(baseline, got));
      }
    }
  }

  // Finish-kernel alignment & tail matrix: odd/even output_size {1, 3, 5, 7,
  // 127, 129, 255}, offsets {0, 1, 2, 3}, BF16 & FP32, centered & non-centered,
  // across all splits 2..8.
  {
    Rng rng(++seed);
    constexpr int32_t kRows = 128;
    constexpr int32_t kInput = 2048;
    const int32_t tail_outs[] = {1, 3, 5, 7, 127, 129, 255};
    for (const int32_t off : {0, 1, 2, 3}) {
      for (const bool fp32 : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "off=" << off << " fp32=" << fp32);
        PrefillCase pc;
        pc.rows = kRows;
        pc.input_size = kInput;
        pc.x = MakeBf16Input(kRows, kInput, &rng);
        pc.keys.push_back(MakePrefillKey(kInput, 64, 1, false, &rng));
        int32_t col = off;
        for (size_t i = 0; i < sizeof(tail_outs) / sizeof(tail_outs[0]); ++i) {
          const int32_t bw = i % 3 == 0 ? 2 : (i % 3 == 1 ? 4 : 8);
          pc.members.push_back(MakeMember(0, bw, tail_outs[i], kInput,
                                          bw == 2 && (i % 2 == 0), 0, col,
                                          &rng));
          col += tail_outs[i] + 1;  // 1-element canary gap between members
        }
        pc.outputs.push_back({col + 3, fp32});
        DevicePrefill dev;
        ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
        Buffers baseline;
        ASSERT_NO_FATAL_FAILURE(
            RunPrefill(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                       kLiteRtNvidiaRotatedLinearGemmSplitKOff, &baseline));
        for (const int32_t s : {2, 3, 4, 5, 6, 7, 8}) {
          Buffers got;
          ASSERT_NO_FATAL_FAILURE(RunPrefill(
              pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesLean, s, &got));
          ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(baseline, got));
        }
      }
    }
  }
}

TEST(RotatedLinearGemmTileTest, DefaultsAreOnAndKillSwitchesRestoreLegacy) {
  SKIP_WITHOUT_DEVICE();
  if (std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_GEMM_GEOMETRY") != nullptr ||
      std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_GEMM_STAGES") != nullptr ||
      std::getenv("LITERT_NVIDIA_ROTATED_LINEAR_GEMM_SPLIT_K") != nullptr) {
    GTEST_SKIP() << "GEMM env overrides set externally.";
  }
  Rng rng(7900u);

  // 1. Large pure-INT2 batch (tiles >= 8) uses TwoBlock<2> by default and
  // matches Legacy bit-for-bit.
  {
    GroupCase g;
    g.rows = 128;
    g.input_size = 256;
    g.keys.push_back(MakeKey(g.rows, g.input_size, &rng));
    g.members.push_back(MakeMember(0, 2, 1024, g.input_size, true, 0, 0, &rng));
    g.outputs.push_back({1024, false});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));

    Buffers def_out;
    ASSERT_NO_FATAL_FAILURE(ResetOutputs(dev));
    ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                  dev.keys.data(), 1, dev.members.data(), 1, g.rows,
                  g.input_size, dev.workspace.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(DownloadOutputs(dev, &def_out));

    Buffers legacy_out;
    {
      const ScopedStages off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
      ASSERT_NO_FATAL_FAILURE(RunGroup(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &legacy_out));
    }
    ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy_out, def_out));

    std::vector<void*> funcs_def, funcs_two, funcs_leg;
    {
      const ScopedStages off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
      ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &funcs_leg));
      ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
          g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm,
          &funcs_two));
    }
    // Capture with defaults untouched (-1).
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                  dev.keys.data(), 1, dev.members.data(), 1, g.rows,
                  g.input_size, dev.workspace.get(), stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    size_t n = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &n), cudaSuccess);
    std::vector<cudaGraphNode_t> nodes(n);
    ASSERT_EQ(cudaGraphGetNodes(graph, nodes.data(), &n), cudaSuccess);
    ASSERT_EQ(n, 2u);
    cudaKernelNodeParams params = {};
    ASSERT_EQ(cudaGraphKernelNodeGetParams(nodes[1], &params), cudaSuccess);
    funcs_def.push_back(params.func);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(funcs_def[0], funcs_two[0]);
    EXPECT_NE(funcs_def[0], funcs_leg[0]);
  }

  // 2. Small-grid mixed-width prefill group splits by default (1 combined
  // parts + 1 finish = +1 node vs SplitK=0) and matches legacy bit-for-bit.
  {
    PrefillCase pc;
    pc.rows = 128;
    pc.input_size = 4096;
    pc.x = MakeBf16Input(pc.rows, pc.input_size, &rng);
    pc.keys.push_back(MakePrefillKey(pc.input_size, 64, 1, false, &rng));
    pc.keys.push_back(MakePrefillKey(pc.input_size, 0, 0, false, &rng));
    pc.members.push_back(
        MakeMember(0, 4, 256, pc.input_size, false, 0, 0, &rng));
    pc.members.push_back(MakeMember(1, 8, 4, pc.input_size, false, 1, 0, &rng));
    pc.outputs.push_back({256, false});
    pc.outputs.push_back({4, false});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    const ScopedSmCount sms(128);

    size_t n_off = 0;
    ASSERT_NO_FATAL_FAILURE(
        CountPrefillNodes(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                          kLiteRtNvidiaRotatedLinearGemmSplitKOff, &n_off));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
                  dev.x.get(), dev.keys.data(), 2, dev.members.data(), 2,
                  pc.rows, pc.input_size, dev.workspace.get(), stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    size_t n_def = 0;
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &n_def), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    EXPECT_EQ(n_def, n_off + 1u);

    Buffers legacy_out;
    ASSERT_NO_FATAL_FAILURE(
        RunPrefill(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                   kLiteRtNvidiaRotatedLinearGemmSplitKOff, &legacy_out));
    ASSERT_NO_FATAL_FAILURE(ResetPrefillOutputs(dev));
    ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
                  dev.x.get(), dev.keys.data(), 2, dev.members.data(), 2,
                  pc.rows, pc.input_size, dev.workspace.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Buffers def_out;
    ASSERT_NO_FATAL_FAILURE(DownloadPrefillOutputs(dev, &def_out));
    ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(legacy_out, def_out));
  }
}

TEST(RotatedLinearGemmTileTest, SplitKDeclines) {
  SKIP_WITHOUT_DEVICE();
  Rng rng(7100u);

  // 1. No rotated key -> scratch_bytes == 0 -> declines (node count unchanged).
  {
    PrefillCase pc;
    pc.rows = 128;
    pc.input_size = 2048;
    pc.x = MakeBf16Input(pc.rows, pc.input_size, &rng);
    pc.keys.push_back(MakePrefillKey(pc.input_size, 0, 0, false, &rng));
    pc.members.push_back(
        MakeMember(0, 4, 128, pc.input_size, false, 0, 0, &rng));
    pc.outputs.push_back({128, false});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    const ScopedSmCount sms(128);
    size_t n_off = 0, n_auto = 0, n_forced = 0;
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKOff, &n_off));
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKAuto, &n_auto));
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(pc, dev, 0, 4, &n_forced));
    EXPECT_EQ(n_auto, n_off);
    EXPECT_EQ(n_forced, n_off);
  }

  // 2. Scratch too small (1 rotated key at I=2048 -> 524,288 B; 5 tiles x 128
  // rows x 128 cols x 4 B = 327,680 B/split -> s=2 needs 655,360 B > 524,288).
  {
    PrefillCase pc;
    pc.rows = 128;
    pc.input_size = 2048;
    pc.x = MakeBf16Input(pc.rows, pc.input_size, &rng);
    pc.keys.push_back(MakePrefillKey(pc.input_size, 64, 1, false, &rng));
    pc.members.push_back(
        MakeMember(0, 4, 640, pc.input_size, false, 0, 0, &rng));
    pc.outputs.push_back({640, false});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    const ScopedSmCount sms(128);
    size_t n_off = 0, n_auto = 0, n_forced = 0;
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKOff, &n_off));
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKAuto, &n_auto));
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(pc, dev, 0, 2, &n_forced));
    EXPECT_EQ(n_auto, n_off);
    EXPECT_EQ(n_forced, n_off);
  }

  // 3. B > SMs / 2 declines in Auto mode, while B == SMs / 2 splits (+1 node).
  {
    PrefillCase pc;
    pc.rows = 256;  // 2 row tiles
    pc.input_size = 2048;
    pc.x = MakeBf16Input(pc.rows, pc.input_size, &rng);
    pc.keys.push_back(MakePrefillKey(pc.input_size, 64, 1, false, &rng));
    pc.members.push_back(
        MakeMember(0, 4, 256, pc.input_size, false, 0, 0, &rng));
    pc.outputs.push_back({256, false});  // 2 col tiles -> B = 4 blocks
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    size_t n_off = 0, n_decline = 0, n_split = 0;
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKOff, &n_off));
    {
      const ScopedSmCount sms(7);  // B = 4 > 7 / 2
      ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
          pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKAuto, &n_decline));
    }
    {
      const ScopedSmCount sms(8);  // B = 4 <= 8 / 2 -> s = 2
      ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
          pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKAuto, &n_split));
    }
    EXPECT_EQ(n_decline, n_off);
    EXPECT_EQ(n_split, n_off + 1u);
  }

  // 4. I < 2048 declines in both Auto and forced modes.
  {
    PrefillCase pc;
    pc.rows = 128;
    pc.input_size = 1024;
    pc.x = MakeBf16Input(pc.rows, pc.input_size, &rng);
    pc.keys.push_back(MakePrefillKey(pc.input_size, 32, 1, false, &rng));
    pc.members.push_back(
        MakeMember(0, 4, 128, pc.input_size, false, 0, 0, &rng));
    pc.outputs.push_back({128, false});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    const ScopedSmCount sms(128);
    size_t n_off = 0, n_auto = 0, n_forced = 0;
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKOff, &n_off));
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(
        pc, dev, 0, kLiteRtNvidiaRotatedLinearGemmSplitKAuto, &n_auto));
    ASSERT_NO_FATAL_FAILURE(CountPrefillNodes(pc, dev, 0, 2, &n_forced));
    EXPECT_EQ(n_auto, n_off);
    EXPECT_EQ(n_forced, n_off);
  }

  // 5. LiteRtNvidiaLaunchRotatedLinearGemmGroup never splits (no staging).
  {
    GroupCase g;
    g.rows = 128;
    g.input_size = 2048;
    g.keys.push_back(MakeKey(g.rows, g.input_size, &rng));
    g.members.push_back(MakeMember(0, 4, 128, g.input_size, false, 0, 0, &rng));
    g.outputs.push_back({128, false});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));
    const ScopedSmCount sms(128);
    const ScopedStages stages_off(kLiteRtNvidiaRotatedLinearGemmStagesOff);
    const ScopedSplitK split_on(4);
    std::vector<void*> funcs;
    ASSERT_NO_FATAL_FAILURE(CaptureGemmKernelFuncs(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy, &funcs));
    EXPECT_EQ(funcs.size(), 1u);
  }
}

// Extracts only the GEMM kernel node(s) of a group launch into a standalone
// CUDA graph (codes prepared once ahead of timing) and reports average us per
// launch over `iterations` replays.
void TimeGemmOnly(const GroupCase& g, const DeviceGroup& dev, int32_t geometry,
                  int32_t stages_mode, int iterations, float* microseconds) {
  const ScopedGeometry scoped(geometry);
  const ScopedStages scoped_stages(stages_mode);
  // Populate workspace codes/offsets once.
  ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
                dev.members.data(), static_cast<int32_t>(dev.members.size()),
                g.rows, g.input_size, dev.workspace.get(), /*stream=*/nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t full_graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearGemmGroup(
      dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
      dev.members.data(), static_cast<int32_t>(dev.members.size()), g.rows,
      g.input_size, dev.workspace.get(), stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &full_graph), cudaSuccess);
  ASSERT_EQ(status, cudaSuccess);

  size_t n = 0;
  ASSERT_EQ(cudaGraphGetNodes(full_graph, nullptr, &n), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(n);
  ASSERT_EQ(cudaGraphGetNodes(full_graph, nodes.data(), &n), cudaSuccess);
  const size_t prep_nodes = (g.keys.size() + 7) / 8;
  ASSERT_GT(n, prep_nodes);

  cudaGraph_t gemm_graph = nullptr;
  ASSERT_EQ(cudaGraphCreate(&gemm_graph, 0), cudaSuccess);
  cudaGraphNode_t prev = nullptr;
  for (size_t i = prep_nodes; i < n; ++i) {
    cudaKernelNodeParams params = {};
    ASSERT_EQ(cudaGraphKernelNodeGetParams(nodes[i], &params), cudaSuccess);
    cudaGraphNode_t added = nullptr;
    ASSERT_EQ(cudaGraphAddKernelNode(&added, gemm_graph,
                                     prev == nullptr ? nullptr : &prev,
                                     prev == nullptr ? 0 : 1, &params),
              cudaSuccess);
    prev = added;
  }
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, gemm_graph, 0), cudaSuccess);

  // Warmup.
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
  for (int i = 0; i < iterations; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
  *microseconds = ms * 1000.0f / static_cast<float>(iterations);

  ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(gemm_graph), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(full_graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

void TimePrefillGemmOnly(const PrefillCase& pc, const DevicePrefill& dev,
                         int32_t stages_mode, int32_t split_k_mode,
                         int iterations, float* microseconds) {
  const size_t base_batches = (pc.members.size() + 7) / 8;
  size_t base_nodes = 0;
  ASSERT_NO_FATAL_FAILURE(
      CountPrefillNodes(pc, dev, kLiteRtNvidiaRotatedLinearGemmStagesOff,
                        kLiteRtNvidiaRotatedLinearGemmSplitKOff, &base_nodes));
  ASSERT_GT(base_nodes, base_batches);
  const size_t prefix_nodes = base_nodes - base_batches;

  const ScopedGeometry scoped_geom(
      stages_mode >= kLiteRtNvidiaRotatedLinearGemmStagesLean
          ? kLiteRtNvidiaRotatedLinearGemmGeometryUniform
          : kLiteRtNvidiaRotatedLinearGemmGeometryLegacy);
  const ScopedStages scoped_stages(stages_mode);
  const ScopedSplitK scoped_split(split_k_mode);
  // Populate codes/scales/offsets once.
  ASSERT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
          dev.x.get(), dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
          dev.members.data(), static_cast<int32_t>(dev.members.size()), pc.rows,
          pc.input_size, dev.workspace.get(), /*stream=*/nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  cudaGraph_t full_graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
      dev.x.get(), dev.keys.data(), static_cast<int32_t>(dev.keys.size()),
      dev.members.data(), static_cast<int32_t>(dev.members.size()), pc.rows,
      pc.input_size, dev.workspace.get(), stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &full_graph), cudaSuccess);
  ASSERT_EQ(status, cudaSuccess);

  size_t n = 0;
  ASSERT_EQ(cudaGraphGetNodes(full_graph, nullptr, &n), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(n);
  ASSERT_EQ(cudaGraphGetNodes(full_graph, nodes.data(), &n), cudaSuccess);
  ASSERT_GT(n, prefix_nodes);

  cudaGraph_t gemm_graph = nullptr;
  ASSERT_EQ(cudaGraphCreate(&gemm_graph, 0), cudaSuccess);
  cudaGraphNode_t prev = nullptr;
  for (size_t i = prefix_nodes; i < n; ++i) {
    cudaKernelNodeParams params = {};
    ASSERT_EQ(cudaGraphKernelNodeGetParams(nodes[i], &params), cudaSuccess);
    cudaGraphNode_t added = nullptr;
    ASSERT_EQ(cudaGraphAddKernelNode(&added, gemm_graph,
                                     prev == nullptr ? nullptr : &prev,
                                     prev == nullptr ? 0 : 1, &params),
              cudaSuccess);
    prev = added;
  }
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, gemm_graph, 0), cudaSuccess);
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
  for (int i = 0; i < iterations; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
  *microseconds = ms * 1000.0f / static_cast<float>(iterations);

  ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(gemm_graph), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(full_graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(RotatedLinearGemmTileTest, TimesGemmShapes) {
  if ((std::getenv("ROTATED_LINEAR_GEMM_TIMING") == nullptr &&
       std::getenv("ROTATED_LINEAR_GEMM_TILE_TIMING") == nullptr) ||
      !Available()) {
    GTEST_SKIP() << "Set ROTATED_LINEAR_GEMM_TIMING=1 or "
                    "ROTATED_LINEAR_GEMM_TILE_TIMING=1 on a capable GPU.";
  }
  constexpr int32_t kRows = 1024;
  constexpr int kIterations = 50;
  struct MemberSpec {
    int32_t key;
    int32_t bits;
    int32_t output_size;
  };
  struct BenchCase {
    const char* name;
    int32_t input_size;
    int32_t num_keys;
    std::vector<MemberSpec> members;
  };
  const BenchCase benches[] = {
      {"{8,3}  I=8192 O=256 INT4 + O=4 INT8 (2k)",
       8192,
       2,
       {{0, 4, 256}, {1, 8, 4}}},
      {"{8,2}  I=8192 O=256 INT4", 8192, 1, {{0, 4, 256}}},
      {"{8,10} I=2048 O=1280 INT4", 2048, 1, {{0, 4, 1280}}},
      {"{8,64} I=512  O=8192 INT8", 512, 1, {{0, 8, 8192}}},
      {"{8,97} I=2048 O=12352 (3x) INT4",
       2048,
       1,
       {{0, 4, 4096}, {0, 4, 4096}, {0, 4, 4160}}},
      {"I=2048 O=8192 INT4", 2048, 1, {{0, 4, 8192}}},
      {"I=4096 O=2048 INT4", 4096, 1, {{0, 4, 2048}}},
      {"I=4096 O=2048 INT8", 4096, 1, {{0, 8, 2048}}},
      {"I=2048 O=8192 INT4 + O=256 INT8 (2k)",
       2048,
       2,
       {{0, 4, 8192}, {1, 8, 256}}},
      {"I=512  O=2048 INT8", 512, 1, {{0, 8, 2048}}},
      {"I=2048 O=8192 INT2", 2048, 1, {{0, 2, 8192}}},
  };
  int device = 0;
  cudaDeviceProp prop = {};
  if (cudaGetDevice(&device) == cudaSuccess) {
    static_cast<void>(cudaGetDeviceProperties(&prop, device));
  }
  std::printf(
      "\n[RotatedLinearGemmTile] GEMM-only (codes prepared once), device=%s "
      "(sm_%d%d, %d SMs, %zu KB smem/SM), rows=%d, us per launch (%d "
      "launches):\n",
      prop.name, prop.major, prop.minor, prop.multiProcessorCount,
      prop.sharedMemPerMultiprocessor / 1024, kRows, kIterations);
  uint32_t seed = 5100u;
  for (const BenchCase& b : benches) {
    Rng rng(++seed);
    GroupCase g;
    g.rows = kRows;
    g.input_size = b.input_size;
    for (int32_t k = 0; k < b.num_keys; ++k) {
      g.keys.push_back(MakeKey(kRows, b.input_size, &rng));
    }
    int32_t total_out = 0;
    for (const MemberSpec& ms : b.members) {
      g.members.push_back(MakeMember(ms.key, ms.bits, ms.output_size,
                                     b.input_size, ms.bits == 2, 0, total_out,
                                     &rng));
      total_out += ms.output_size;
    }
    g.outputs.push_back({total_out, false});
    DeviceGroup dev;
    ASSERT_NO_FATAL_FAILURE(UploadGroup(g, &dev));
    float us_legacy = 0.0f;
    float us_uniform = 0.0f;
    float us_two_cta = 0.0f;
    float us_stages1 = 0.0f;
    float us_stages2 = 0.0f;
    ASSERT_NO_FATAL_FAILURE(TimeGemmOnly(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy,
        kLiteRtNvidiaRotatedLinearGemmStagesOff, kIterations, &us_legacy));
    ASSERT_NO_FATAL_FAILURE(TimeGemmOnly(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryUniform,
        kLiteRtNvidiaRotatedLinearGemmStagesOff, kIterations, &us_uniform));
    ASSERT_NO_FATAL_FAILURE(TimeGemmOnly(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryTwoBlocksPerSm,
        kLiteRtNvidiaRotatedLinearGemmStagesOff, kIterations, &us_two_cta));
    ASSERT_NO_FATAL_FAILURE(TimeGemmOnly(
        g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryUniform,
        kLiteRtNvidiaRotatedLinearGemmStagesLean, kIterations, &us_stages1));
    ASSERT_NO_FATAL_FAILURE(
        TimeGemmOnly(g, dev, kLiteRtNvidiaRotatedLinearGemmGeometryLegacy,
                     kLiteRtNvidiaRotatedLinearGemmStagesWholeLine, kIterations,
                     &us_stages2));
    std::printf(
        "%-40s  leg=%6.1f  uni=%6.1f(%.2f)  2cta=%6.1f(%.2f)  "
        "stg1=%6.1f(%.2f)  stg2=%6.1f(%.2f)\n",
        b.name, us_legacy, us_uniform, us_uniform / us_legacy, us_two_cta,
        us_two_cta / us_legacy, us_stages1, us_stages1 / us_legacy, us_stages2,
        us_stages2 / us_legacy);
  }

  // PrefillGroup GEMM-only timing for §5.5 classes under STAGES 0/1/2 x
  // SPLIT_K 0/1 (native device SM count).
  std::printf(
      "\n[RotatedLinearGemmTile] PrefillGroup GEMM-only (STAGES x SPLIT_K), "
      "rows=%d, us per launch (%d launches):\n",
      kRows, kIterations);
  for (size_t bi = 0; bi < 5; ++bi) {
    const BenchCase& b = benches[bi];
    Rng rng(++seed);
    PrefillCase pc;
    pc.rows = kRows;
    pc.input_size = b.input_size;
    pc.x = MakeBf16Input(kRows, b.input_size, &rng);
    const int32_t d =
        b.input_size == 8192 ? 128 : (b.input_size >= 2048 ? 64 : 32);
    const int32_t two_stage = b.input_size >= 2048 ? 1 : 0;
    pc.keys.push_back(MakePrefillKey(b.input_size, d, two_stage, false, &rng));
    for (int32_t k = 1; k < b.num_keys; ++k) {
      pc.keys.push_back(MakePrefillKey(b.input_size, 0, 0, false, &rng));
    }
    int32_t total_out = 0;
    for (const MemberSpec& ms : b.members) {
      pc.members.push_back(MakeMember(ms.key, ms.bits, ms.output_size,
                                      b.input_size, ms.bits == 2, 0, total_out,
                                      &rng));
      total_out += ms.output_size;
    }
    pc.outputs.push_back({total_out, false});
    DevicePrefill dev;
    ASSERT_NO_FATAL_FAILURE(UploadPrefill(pc, &dev));
    float s0k0 = 0.0f, s0k1 = 0.0f, s1k0 = 0.0f, s1k1 = 0.0f;
    float s2k0 = 0.0f, s2k1 = 0.0f;
    ASSERT_NO_FATAL_FAILURE(
        TimePrefillGemmOnly(pc, dev, 0, 0, kIterations, &s0k0));
    ASSERT_NO_FATAL_FAILURE(
        TimePrefillGemmOnly(pc, dev, 0, 1, kIterations, &s0k1));
    ASSERT_NO_FATAL_FAILURE(
        TimePrefillGemmOnly(pc, dev, 1, 0, kIterations, &s1k0));
    ASSERT_NO_FATAL_FAILURE(
        TimePrefillGemmOnly(pc, dev, 1, 1, kIterations, &s1k1));
    ASSERT_NO_FATAL_FAILURE(
        TimePrefillGemmOnly(pc, dev, 2, 0, kIterations, &s2k0));
    ASSERT_NO_FATAL_FAILURE(
        TimePrefillGemmOnly(pc, dev, 2, 1, kIterations, &s2k1));
    std::printf(
        "%-40s  s0k0=%6.1f  s0k1=%6.1f(%.2f)  s1k0=%6.1f(%.2f)  "
        "s1k1=%6.1f(%.2f)  s2k0=%6.1f(%.2f)  s2k1=%6.1f(%.2f)\n",
        b.name, s0k0, s0k1, s0k1 / s0k0, s1k0, s1k0 / s0k0, s1k1, s1k1 / s0k0,
        s2k0, s2k0 / s0k0, s2k1, s2k1 / s0k0);
  }
}

}  // namespace
