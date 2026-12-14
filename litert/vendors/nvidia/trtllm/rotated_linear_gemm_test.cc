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

#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"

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
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm_reference.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_reference.h"
#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

namespace {

namespace gemm_reference = litert::nvidia::rotated_linear_gemm_reference;
namespace prologue_reference =
    litert::nvidia::rotated_linear_prologue_reference;

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* pointer = nullptr;
  const cudaError_t status = cudaMalloc(&pointer, std::max<size_t>(bytes, 1));
  if (status != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes
                  << ") failed: " << cudaGetErrorString(status);
  }
  return CudaAllocation(pointer);
}

template <typename T>
CudaAllocation Upload(const std::vector<T>& host) {
  auto device = AllocateCuda(host.size() * sizeof(T));
  if (device != nullptr && !host.empty()) {
    EXPECT_EQ(cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  return device;
}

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
  // Uniform in [low, high].
  int Int(int low, int high) {
    const uint32_t span = static_cast<uint32_t>(high - low + 1);
    return low + static_cast<int>(Next() % span);
  }
  // Uniform in [0, 1).
  float Unit() { return static_cast<float>(Next() >> 8) / 16777216.0f; }

 private:
  uint32_t state_;
};

// A key on the host: what the prologue emits for it.
struct HostKey {
  std::vector<int32_t> integers;  // [rows, input_size], a = q - zp
  std::vector<uint16_t> bits;     // the same as BF16
  std::vector<float> row_scale;   // [rows]
  std::vector<float> row_sum;     // [rows]
};

struct HostMember {
  int key = 0;
  int bit_width = 4;
  int output_size = 0;
  bool centered = false;
  int output = 0;  // index of its output buffer
  int offset = 0;  // its first column there
  std::vector<uint8_t> packed;
  std::vector<float> scales;
  std::vector<float> sums;
};

struct OutputSpec {
  int stride = 0;  // elements per row
  bool fp32 = false;
};

struct GroupCase {
  int rows = 0;
  int input_size = 0;
  std::vector<HostKey> keys;
  std::vector<HostMember> members;
  std::vector<OutputSpec> outputs;
};

using Buffers = std::vector<std::vector<uint8_t>>;

constexpr uint8_t kCanary = 0xA5;

// The launches of a prefill group's keys
// (LiteRtNvidiaSetRotatedLinearPrefillCodesForTest), by what the tests call
// them.
constexpr int32_t kCodesOff = kLiteRtNvidiaRotatedLinearPrefillCodesOff;
constexpr int32_t kCodesOn = kLiteRtNvidiaRotatedLinearPrefillCodesOn;
constexpr int32_t kCodesRotatedOnly =
    kLiteRtNvidiaRotatedLinearPrefillCodesRotatedOnly;
constexpr int32_t kCodesAlwaysCarry =
    kLiteRtNvidiaRotatedLinearPrefillCodesAlwaysCarry;

// Rows of integers as the dynamic INT8 quantizer leaves them: random codes
// and zero points, and the rows at the edges of what it can emit.
HostKey MakeKey(int rows, int input_size, Rng* rng) {
  HostKey key;
  key.integers.resize(static_cast<size_t>(rows) * input_size);
  key.bits.resize(key.integers.size());
  key.row_scale.resize(rows);
  key.row_sum.resize(rows);
  for (int r = 0; r < rows; ++r) {
    const int kind = r % 8;
    int zero_point = rng->Int(-128, 127);
    if (kind == 3) zero_point = -128;  // nothing below zero
    if (kind == 4) zero_point = 127;   // nothing above zero
    const int constant = rng->Int(-128, 127);
    int32_t* row = key.integers.data() + static_cast<size_t>(r) * input_size;
    for (int k = 0; k < input_size; ++k) {
      int q = rng->Int(-128, 127);
      if (kind == 1) q = zero_point;  // a row of zeros
      if (kind == 2) q = constant;    // every value the same
      row[k] = q - zero_point;
    }
    if (kind >= 3 && kind <= 5) {
      // Both ends of the int8 range: 0 and 255, -255 and 0, a span of 255.
      row[(r * 7) % input_size] = -128 - zero_point;
      row[(r * 7 + 1) % input_size] = 127 - zero_point;
    }
    key.row_scale[r] = kind == 1 ? 0.0f : (0.5f + rng->Unit()) * 0.01f;
    key.row_sum[r] = (rng->Unit() - 0.5f) * 100.0f;
  }
  for (size_t i = 0; i < key.integers.size(); ++i) {
    key.bits[i] =
        gemm_reference::FloatToBf16Bits(static_cast<float>(key.integers[i]));
  }
  return key;
}

HostMember MakeMember(int key, int bit_width, int output_size, int input_size,
                      bool centered, int output, int offset, Rng* rng) {
  HostMember member;
  member.key = key;
  member.bit_width = bit_width;
  member.output_size = output_size;
  member.centered = centered;
  member.output = output;
  member.offset = offset;
  member.packed.resize(static_cast<size_t>(output_size) * input_size *
                       bit_width / 8);
  for (uint8_t& byte : member.packed) {
    byte = static_cast<uint8_t>(rng->Next() >> 11);
  }
  member.scales.resize(output_size);
  for (int n = 0; n < output_size; ++n) {
    const float magnitude = std::ldexp(0.5f + rng->Unit(), -rng->Int(0, 10));
    member.scales[n] = n % 5 == 4 ? -magnitude : magnitude;
  }
  member.sums.resize(output_size);
  gemm_reference::RotatedLinearGemmWeightSums(member.packed.data(), bit_width,
                                              output_size, input_size,
                                              member.sums.data());
  return member;
}

size_t ElementBytes(const OutputSpec& output) {
  return output.fp32 ? sizeof(float) : sizeof(uint16_t);
}

size_t OutputBytes(const GroupCase& c, const OutputSpec& output) {
  return static_cast<size_t>(c.rows) * output.stride * ElementBytes(output);
}

// What the launch must leave in the output buffers, canaries included.
Buffers ExpectedOutputs(const GroupCase& c) {
  Buffers buffers(c.outputs.size());
  for (size_t o = 0; o < c.outputs.size(); ++o) {
    buffers[o].assign(OutputBytes(c, c.outputs[o]), kCanary);
  }
  std::vector<float> values;
  for (const HostMember& member : c.members) {
    const HostKey& key = c.keys[member.key];
    const OutputSpec& output = c.outputs[member.output];
    values.resize(member.output_size);
    for (int r = 0; r < c.rows; ++r) {
      gemm_reference::RotatedLinearGemmReferenceRow(
          key.integers.data() + static_cast<size_t>(r) * c.input_size,
          key.row_scale[r], key.row_sum[r], member.packed.data(),
          member.bit_width, member.scales.data(), member.output_size,
          c.input_size, member.centered, values.data());
      uint8_t* row = buffers[member.output].data() +
                     (static_cast<size_t>(r) * output.stride + member.offset) *
                         ElementBytes(output);
      for (int n = 0; n < member.output_size; ++n) {
        if (output.fp32) {
          std::memcpy(row + n * sizeof(float), &values[n], sizeof(float));
        } else {
          const uint16_t bits = gemm_reference::FloatToBf16Bits(values[n]);
          std::memcpy(row + n * sizeof(uint16_t), &bits, sizeof(bits));
        }
      }
    }
  }
  return buffers;
}

// The device side of a case's members and outputs (and, for the group
// launch, its keys).
struct DeviceGroup {
  std::vector<CudaAllocation> owned;
  std::vector<LiteRtNvidiaRotatedLinearGemmKey> keys;
  std::vector<LiteRtNvidiaRotatedLinearGemmMember> members;
  std::vector<void*> outputs;
};

void ResetOutputs(const GroupCase& c, const DeviceGroup& device) {
  for (size_t o = 0; o < c.outputs.size(); ++o) {
    ASSERT_EQ(
        cudaMemset(device.outputs[o], kCanary, OutputBytes(c, c.outputs[o])),
        cudaSuccess);
  }
}

void UploadMembers(const GroupCase& c, DeviceGroup* device) {
  for (const OutputSpec& output : c.outputs) {
    device->owned.push_back(AllocateCuda(OutputBytes(c, output)));
    device->outputs.push_back(device->owned.back().get());
  }
  ASSERT_NO_FATAL_FAILURE(ResetOutputs(c, *device));
  for (const HostMember& host : c.members) {
    LiteRtNvidiaRotatedLinearGemmMember member{};
    member.key = host.key;
    member.bit_width = host.bit_width;
    device->owned.push_back(Upload(host.packed));
    member.packed_weights =
        static_cast<const uint8_t*>(device->owned.back().get());
    device->owned.push_back(Upload(host.scales));
    member.scales = static_cast<const float*>(device->owned.back().get());
    device->owned.push_back(Upload(host.sums));
    member.weight_sums = static_cast<const float*>(device->owned.back().get());
    member.output = device->outputs[host.output];
    member.output_size = host.output_size;
    member.output_stride = c.outputs[host.output].stride;
    member.output_offset = host.offset;
    member.centered = host.centered ? 1 : 0;
    member.output_fp32 = c.outputs[host.output].fp32 ? 1 : 0;
    device->members.push_back(member);
  }
}

void UploadKeys(const GroupCase& c, DeviceGroup* device) {
  for (const HostKey& host : c.keys) {
    LiteRtNvidiaRotatedLinearGemmKey key{};
    device->owned.push_back(Upload(host.bits));
    key.integers = device->owned.back().get();
    device->owned.push_back(Upload(host.row_scale));
    key.row_scale = static_cast<const float*>(device->owned.back().get());
    device->owned.push_back(Upload(host.row_sum));
    key.row_sum = static_cast<const float*>(device->owned.back().get());
    device->keys.push_back(key);
  }
}

void DownloadOutputs(const GroupCase& c, const DeviceGroup& device,
                     Buffers* buffers) {
  buffers->resize(c.outputs.size());
  for (size_t o = 0; o < c.outputs.size(); ++o) {
    (*buffers)[o].resize(OutputBytes(c, c.outputs[o]));
    ASSERT_EQ(cudaMemcpy((*buffers)[o].data(), device.outputs[o],
                         (*buffers)[o].size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
  }
}

cudaError_t LaunchGroup(const GroupCase& c, const DeviceGroup& device,
                        void* workspace, cudaStream_t stream) {
  return LiteRtNvidiaLaunchRotatedLinearGemmGroup(
      device.keys.data(), static_cast<int32_t>(device.keys.size()),
      device.members.data(), static_cast<int32_t>(device.members.size()),
      c.rows, c.input_size, workspace, stream);
}

// The group launch over a workspace of `fill` bytes.
void RunGroup(const GroupCase& c, uint8_t fill, Buffers* actual) {
  DeviceGroup device;
  ASSERT_NO_FATAL_FAILURE(UploadKeys(c, &device));
  ASSERT_NO_FATAL_FAILURE(UploadMembers(c, &device));
  const size_t workspace_bytes = LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(
      c.rows, c.input_size, static_cast<int32_t>(c.keys.size()));
  ASSERT_GT(workspace_bytes, 0u);
  auto workspace = AllocateCuda(workspace_bytes);
  ASSERT_EQ(cudaMemset(workspace.get(), fill, workspace_bytes), cudaSuccess);
  ASSERT_EQ(LaunchGroup(c, device, workspace.get(), nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(DownloadOutputs(c, device, actual));
}

// Byte equality of the buffers, naming the first elements that differ.
void ExpectSameBuffers(const GroupCase& c, const Buffers& expected,
                       const Buffers& actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t o = 0; o < expected.size(); ++o) {
    ASSERT_EQ(expected[o].size(), actual[o].size());
    if (std::memcmp(expected[o].data(), actual[o].data(), expected[o].size()) ==
        0) {
      continue;
    }
    const size_t element_bytes = ElementBytes(c.outputs[o]);
    int reported = 0;
    size_t mismatches = 0;
    for (size_t e = 0; e < expected[o].size() / element_bytes; ++e) {
      if (std::memcmp(expected[o].data() + e * element_bytes,
                      actual[o].data() + e * element_bytes,
                      element_bytes) == 0) {
        continue;
      }
      ++mismatches;
      if (reported++ < 8) {
        uint32_t want = 0;
        uint32_t got = 0;
        std::memcpy(&want, expected[o].data() + e * element_bytes,
                    element_bytes);
        std::memcpy(&got, actual[o].data() + e * element_bytes, element_bytes);
        ADD_FAILURE() << "output " << o << " row " << e / c.outputs[o].stride
                      << " column " << e % c.outputs[o].stride
                      << ": expected bits 0x" << std::hex << want << ", got 0x"
                      << got;
      }
    }
    ADD_FAILURE() << "output " << o << ": " << mismatches << " elements differ";
  }
}

// One key, one member in a wider output (canaries on both sides).
GroupCase SingleMemberCase(int rows, int input_size, int bit_width,
                           int output_size, bool centered, bool fp32,
                           uint32_t seed) {
  Rng rng(seed);
  GroupCase c;
  c.rows = rows;
  c.input_size = input_size;
  c.keys.push_back(MakeKey(rows, input_size, &rng));
  const int offset = 3;
  c.outputs.push_back({output_size + offset + 2, fp32});
  c.members.push_back(MakeMember(0, bit_width, output_size, input_size,
                                 centered, 0, offset, &rng));
  return c;
}

bool Available() { return LiteRtNvidiaRotatedLinearGemmAvailable(); }

#define SKIP_WITHOUT_DEVICE()                                             \
  if (!Available()) {                                                     \
    GTEST_SKIP() << "Requires compute capability 8.0 or newer and 86 KB " \
                    "of shared memory per block.";                        \
  }

// `num_members` members of mixed widths over `num_keys` keys, their columns
// side by side in two outputs of different strides, one BF16 and one FP32.
GroupCase MixedCase(int rows, int input_size, int num_keys, int num_members,
                    uint32_t seed) {
  Rng rng(seed);
  GroupCase c;
  c.rows = rows;
  c.input_size = input_size;
  for (int k = 0; k < num_keys; ++k) {
    c.keys.push_back(MakeKey(rows, input_size, &rng));
  }
  const int bit_widths[3] = {2, 4, 8};
  const int sizes[6] = {1, 37, 128, 130, 64, 7};
  int columns[2] = {1, 0};  // a canary column ahead of the first output's
  for (int i = 0; i < num_members; ++i) {
    const int output = i % 3 == 2 ? 1 : 0;
    const int output_size = sizes[i % 6];
    c.members.push_back(MakeMember(i % num_keys, bit_widths[(i / 2) % 3],
                                   output_size, input_size, i % 2 == 0, output,
                                   columns[output], &rng));
    columns[output] += output_size;
  }
  c.outputs.push_back({columns[0] + 1, false});
  c.outputs.push_back({std::max(columns[1], 1) + 3, true});
  return c;
}

// The pipeline: a shared input, the keys' rotations, and the group the
// prologue's host reference says they give.
struct KeyRotation {
  int d = 0;
  int two_stage = 0;
  std::vector<float> rot_d;
  std::vector<float> rot_m;
};

struct PipelineCase {
  GroupCase group;
  std::vector<uint16_t> x;  // BF16 [rows, input_size]
  std::vector<KeyRotation> rotations;
  // Per key and row: sum |rotated value|, bounding what the order of the
  // row sum's additions can change.
  std::vector<std::vector<float>> abs_sum;
};

std::vector<uint16_t> MakeInput(int rows, int input_size, Rng* rng) {
  std::vector<uint16_t> x(static_cast<size_t>(rows) * input_size);
  for (size_t i = 0; i < x.size(); ++i) {
    float value = (rng->Unit() - 0.5f) * 6.0f;
    if (i % 173 == 0) value *= 24.0f;              // an outlier
    if ((i / input_size) % 16 == 5) value = 0.0f;  // a row of zeros
    if ((i / input_size) % 16 == 9) value = std::fabs(value);
    if ((i / input_size) % 16 == 11) value = -std::fabs(value);
    x[i] = gemm_reference::FloatToBf16Bits(value);
  }
  return x;
}

// Matches RotatedLinearGemmPrepKernel's deterministic 256-thread quad row_sum
// order for unrotated (d == 0) keys.
float UnrotatedPrepRowSum(const uint16_t* x_row, int input_size) {
  constexpr int kThreads = 256;
  constexpr int kWarp = 32;
  constexpr int kWarps = kThreads / kWarp;
  const int total4 = input_size / 4;
  float per_thread[kThreads] = {};
  for (int tid = 0; tid < kThreads; ++tid) {
    float acc = 0.0f;
    for (int idx4 = tid; idx4 < total4; idx4 += kThreads) {
      const int k = 4 * idx4;
      acc += gemm_reference::Bf16BitsToFloat(x_row[k]);
      acc += gemm_reference::Bf16BitsToFloat(x_row[k + 1]);
      acc += gemm_reference::Bf16BitsToFloat(x_row[k + 2]);
      acc += gemm_reference::Bf16BitsToFloat(x_row[k + 3]);
    }
    per_thread[tid] = acc;
  }
  float total = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    float lanes[kWarp];
    for (int lane = 0; lane < kWarp; ++lane) {
      lanes[lane] = per_thread[w * kWarp + lane];
    }
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
      for (int lane = 0; lane < offset; ++lane) {
        lanes[lane] += lanes[lane + offset];
      }
    }
    total += lanes[0];
  }
  return total;
}

// Fills the keys of `pc->group` from x and the rotations.
void QuantizeKeys(PipelineCase* pc) {
  const int rows = pc->group.rows;
  const int input_size = pc->group.input_size;
  pc->group.keys.clear();
  pc->abs_sum.clear();
  for (const KeyRotation& rotation : pc->rotations) {
    const prologue_reference::Shape shape = {rows,
                                             input_size,
                                             rotation.d,
                                             rotation.two_stage,
                                             prologue_reference::kQuantMain,
                                             prologue_reference::kEmitInteger};
    const prologue_reference::Output out = prologue_reference::RunPrologue(
        shape, pc->x.data(),
        rotation.rot_d.empty() ? nullptr : rotation.rot_d.data(),
        rotation.rot_m.empty() ? nullptr : rotation.rot_m.data());
    HostKey key;
    key.bits = out.activation_bf16;
    key.row_scale = out.row_scale;
    key.row_sum = out.row_sum;
    if (rotation.d == 0) {
      for (int r = 0; r < rows; ++r) {
        key.row_sum[r] = UnrotatedPrepRowSum(
            pc->x.data() + static_cast<size_t>(r) * input_size, input_size);
      }
    }
    key.integers.resize(key.bits.size());
    for (size_t i = 0; i < key.bits.size(); ++i) {
      key.integers[i] = static_cast<int32_t>(
          std::lrint(gemm_reference::Bf16BitsToFloat(key.bits[i])));
    }
    pc->group.keys.push_back(std::move(key));
    std::vector<float> abs_sum(rows);
    for (int r = 0; r < rows; ++r) {
      const std::vector<float> rotated =
          prologue_reference::RotateRowInKernelOrder(
              pc->x.data() + static_cast<size_t>(r) * input_size,
              rotation.rot_d.empty() ? nullptr : rotation.rot_d.data(),
              rotation.rot_m.empty() ? nullptr : rotation.rot_m.data(), shape);
      double total = 0.0;
      for (const float value : rotated) total += std::fabs(value);
      abs_sum[r] = static_cast<float>(total);
    }
    pc->abs_sum.push_back(std::move(abs_sum));
  }
}

KeyRotation MakeRotation(int input_size, int d, int two_stage, Rng* rng) {
  KeyRotation rotation;
  rotation.d = d;
  rotation.two_stage = two_stage;
  if (d > 0) {
    rotation.rot_d.resize(static_cast<size_t>(d) * d);
    const float spread = 2.0f / std::sqrt(static_cast<float>(d));
    for (float& value : rotation.rot_d) {
      value = (rng->Unit() - 0.5f) * spread;
    }
  }
  if (two_stage != 0) {
    const int m = input_size / d;
    rotation.rot_m.resize(static_cast<size_t>(m) * m);
    const float spread = 2.0f / std::sqrt(static_cast<float>(m));
    for (float& value : rotation.rot_m) {
      value = (rng->Unit() - 0.5f) * spread;
    }
  }
  return rotation;
}

// Three keys (one-stage, two-stage, unrotated), each with an INT2 centered,
// an INT4, an INT8 and an INT2 plain member side by side in its own output.
PipelineCase MakePipelineCase(int rows, int input_size, uint32_t seed) {
  Rng rng(seed);
  PipelineCase pc;
  pc.group.rows = rows;
  pc.group.input_size = input_size;
  pc.x = MakeInput(rows, input_size, &rng);
  pc.rotations.push_back(MakeRotation(input_size, 16, 0, &rng));
  pc.rotations.push_back(MakeRotation(input_size, 16, 1, &rng));
  pc.rotations.push_back(MakeRotation(input_size, 0, 0, &rng));
  QuantizeKeys(&pc);
  struct Spec {
    int bit_width;
    int output_size;
    bool centered;
  };
  const Spec specs[4] = {
      {2, 96, true}, {4, 130, false}, {8, 7, false}, {2, 64, false}};
  for (int k = 0; k < 3; ++k) {
    int column = 0;
    for (const Spec& spec : specs) {
      pc.group.members.push_back(MakeMember(k, spec.bit_width, spec.output_size,
                                            input_size, spec.centered, k,
                                            column, &rng));
      column += spec.output_size;
    }
    pc.group.outputs.push_back({column, false});
  }
  return pc;
}

struct DevicePipeline {
  DeviceGroup group;
  CudaAllocation x;
  std::vector<CudaAllocation> rotations;
  std::vector<LiteRtNvidiaRotatedLinearPrefillKey> keys;
  CudaAllocation workspace;
  size_t workspace_bytes = 0;
};

void UploadPipeline(const PipelineCase& pc, DevicePipeline* device) {
  ASSERT_NO_FATAL_FAILURE(UploadMembers(pc.group, &device->group));
  device->x = Upload(pc.x);
  for (const KeyRotation& rotation : pc.rotations) {
    LiteRtNvidiaRotatedLinearPrefillKey key{};
    key.d = rotation.d;
    key.two_stage = rotation.two_stage;
    if (!rotation.rot_d.empty()) {
      device->rotations.push_back(Upload(rotation.rot_d));
      key.rot_d = static_cast<const float*>(device->rotations.back().get());
    }
    if (!rotation.rot_m.empty()) {
      device->rotations.push_back(Upload(rotation.rot_m));
      key.rot_m = static_cast<const float*>(device->rotations.back().get());
    }
    device->keys.push_back(key);
  }
  ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrefillGroupSupports(
      pc.group.rows, pc.group.input_size, device->keys.data(),
      static_cast<int32_t>(device->keys.size())));
  device->workspace_bytes =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
          pc.group.rows, pc.group.input_size, device->keys.data(),
          static_cast<int32_t>(device->keys.size()));
  ASSERT_GT(device->workspace_bytes, 0u);
  device->workspace = AllocateCuda(device->workspace_bytes);
  ASSERT_EQ(
      cudaMemset(device->workspace.get(), kCanary, device->workspace_bytes),
      cudaSuccess);
}

cudaError_t LaunchPipeline(const PipelineCase& pc, const DevicePipeline& device,
                           cudaStream_t stream) {
  return LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
      device.x.get(), device.keys.data(),
      static_cast<int32_t>(device.keys.size()), device.group.members.data(),
      static_cast<int32_t>(device.group.members.size()), pc.group.rows,
      pc.group.input_size, device.workspace.get(), stream);
}

TEST(RotatedLinearGemmTest, SupportsShapes) {
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearGemmSupports(128, 128, 2));
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearGemmSupports(1024, 8192, 4));
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearGemmSupports(256, 2048, 8));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(0, 128, 4));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(8, 128, 4));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(130, 128, 4));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(128, 64, 4));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(128, 192, 4));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(128, 8320, 4));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(128, 128, 3));
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearGemmSupports(128, 128, 16));

  EXPECT_EQ(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(8, 128, 1), 0u);
  EXPECT_EQ(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(128, 128, 0), 0u);
  const size_t one = LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(128, 256, 1);
  EXPECT_GE(one, static_cast<size_t>(128) * 256 + 128 * sizeof(int32_t));
  EXPECT_EQ(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(128, 256, 3), 3 * one);
  EXPECT_GT(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(128, 256, 3),
            3 * one + static_cast<size_t>(3) * 128 * 256 * sizeof(uint16_t));

  const LiteRtNvidiaRotatedLinearPrefillKey unrotated = {0, 0, nullptr,
                                                         nullptr};
  const LiteRtNvidiaRotatedLinearPrefillKey two_stage = {16, 1, nullptr,
                                                         nullptr};
  const LiteRtNvidiaRotatedLinearPrefillKey bad_factor = {24, 0, nullptr,
                                                          nullptr};
  EXPECT_TRUE(
      LiteRtNvidiaRotatedLinearPrefillGroupSupports(128, 256, &unrotated, 1));
  EXPECT_TRUE(
      LiteRtNvidiaRotatedLinearPrefillGroupSupports(128, 256, &two_stage, 1));
  EXPECT_FALSE(
      LiteRtNvidiaRotatedLinearPrefillGroupSupports(128, 256, &bad_factor, 1));
  EXPECT_FALSE(
      LiteRtNvidiaRotatedLinearPrefillGroupSupports(8, 256, &unrotated, 1));
  EXPECT_FALSE(
      LiteRtNvidiaRotatedLinearPrefillGroupSupports(128, 256, nullptr, 1));
  EXPECT_FALSE(
      LiteRtNvidiaRotatedLinearPrefillGroupSupports(128, 256, &unrotated, 0));

  // kLiteRtNvidiaRotatedLinearPrefillMaxKeys (64) boundary.
  std::vector<LiteRtNvidiaRotatedLinearPrefillKey> max_keys(
      kLiteRtNvidiaRotatedLinearPrefillMaxKeys, unrotated);
  EXPECT_TRUE(LiteRtNvidiaRotatedLinearPrefillGroupSupports(
      128, 256, max_keys.data(), kLiteRtNvidiaRotatedLinearPrefillMaxKeys));
  EXPECT_GT(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(
                128, 256, kLiteRtNvidiaRotatedLinearPrefillMaxKeys),
            0u);
  EXPECT_GT(
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
          128, 256, max_keys.data(), kLiteRtNvidiaRotatedLinearPrefillMaxKeys),
      0u);
  max_keys.push_back(unrotated);
  EXPECT_FALSE(LiteRtNvidiaRotatedLinearPrefillGroupSupports(
      128, 256, max_keys.data(), kLiteRtNvidiaRotatedLinearPrefillMaxKeys + 1));
  EXPECT_EQ(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(
                128, 256, kLiteRtNvidiaRotatedLinearPrefillMaxKeys + 1),
            0u);
  EXPECT_EQ(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
                128, 256, max_keys.data(),
                kLiteRtNvidiaRotatedLinearPrefillMaxKeys + 1),
            0u);

  // Unrotated keys skip BF16 integer staging in WorkspaceBytesForKeys.
  const size_t ws_unrot =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(128, 256,
                                                                 &unrotated, 1);
  const size_t ws_rot =
      LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(128, 256,
                                                                 &two_stage, 1);
  EXPECT_EQ(ws_rot,
            LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(128, 256, 1));
  EXPECT_EQ(ws_rot - ws_unrot,
            static_cast<size_t>(128) * 256 * sizeof(uint16_t));
  EXPECT_EQ(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
                128, 256, &bad_factor, 1),
            0u);
}

TEST(RotatedLinearGemmTest, GraphCaptureReplay) {
  SKIP_WITHOUT_DEVICE();
  // Captured ahead of the tests that launch the kernels uncaptured (run alone,
  // this is the first launch of the process), and replayed over other data:
  // the outputs follow the data.
  PipelineCase pc = MakePipelineCase(128, 384, 1100);
  DevicePipeline device;
  ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(LaunchPipeline(pc, device, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
  // 2 rotated prologues, which store their keys' codes and the first of them
  // the unrotated key's too (no prep launch is left) + 2 GEMM batches (12
  // members) = 4 nodes.
  EXPECT_EQ(num_nodes, 4u);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int replay = 0; replay < 3; ++replay) {
    SCOPED_TRACE(::testing::Message() << "replay=" << replay);
    if (replay > 0) {
      Rng rng(1200 + replay);
      pc.x = MakeInput(pc.group.rows, pc.group.input_size, &rng);
      QuantizeKeys(&pc);
      ASSERT_EQ(
          cudaMemcpy(device.x.get(), pc.x.data(),
                     pc.x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
          cudaSuccess);
    }
    ASSERT_NO_FATAL_FAILURE(ResetOutputs(pc.group, device.group));
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    Buffers actual;
    ASSERT_NO_FATAL_FAILURE(DownloadOutputs(pc.group, device.group, &actual));
    ASSERT_NO_FATAL_FAILURE(
        ExpectSameBuffers(pc.group, ExpectedOutputs(pc.group), actual));
  }
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(RotatedLinearGemmTest, RejectsInvalidArguments) {
  SKIP_WITHOUT_DEVICE();
  const GroupCase c = SingleMemberCase(128, 128, 4, 8, true, false, 1);
  DeviceGroup device;
  ASSERT_NO_FATAL_FAILURE(UploadKeys(c, &device));
  ASSERT_NO_FATAL_FAILURE(UploadMembers(c, &device));
  auto workspace =
      AllocateCuda(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(128, 128, 1));
  const auto launch = [&](const LiteRtNvidiaRotatedLinearGemmKey& key,
                          const LiteRtNvidiaRotatedLinearGemmMember& member,
                          int rows, int input_size, void* ws) {
    return LiteRtNvidiaLaunchRotatedLinearGemmGroup(&key, 1, &member, 1, rows,
                                                    input_size, ws, nullptr);
  };
  const LiteRtNvidiaRotatedLinearGemmKey key = device.keys[0];
  const LiteRtNvidiaRotatedLinearGemmMember member = device.members[0];
  EXPECT_EQ(launch(key, member, 128, 128, workspace.get()), cudaSuccess);
  EXPECT_EQ(launch(key, member, 64, 128, workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(key, member, 128, 96, workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch(key, member, 128, 128, nullptr), cudaErrorInvalidValue);
  EXPECT_EQ(
      launch(key, member, 128, 128, static_cast<uint8_t*>(workspace.get()) + 4),
      cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                nullptr, 1, &member, 1, 128, 128, workspace.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                &key, 0, &member, 1, 128, 128, workspace.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                &key, 1, nullptr, 1, 128, 128, workspace.get(), nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                &key, 1, &member, 0, 128, 128, workspace.get(), nullptr),
            cudaErrorInvalidValue);
  {
    LiteRtNvidiaRotatedLinearGemmKey bad = key;
    bad.integers = nullptr;
    EXPECT_EQ(launch(bad, member, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = key;
    bad.row_scale = nullptr;
    EXPECT_EQ(launch(bad, member, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = key;
    bad.row_sum = nullptr;  // a centered member reads it
    EXPECT_EQ(launch(bad, member, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    // An uncentered member accepts row_sum == nullptr.
    LiteRtNvidiaRotatedLinearGemmMember uncentered = member;
    uncentered.centered = 0;
    EXPECT_EQ(launch(bad, uncentered, 128, 128, workspace.get()), cudaSuccess);
  }
  {
    LiteRtNvidiaRotatedLinearGemmMember bad = member;
    bad.key = -1;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.key = 1;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.bit_width = 3;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.packed_weights = nullptr;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.packed_weights += 1;  // not 16-byte aligned
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.scales = nullptr;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.output = nullptr;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.output_offset = -1;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.output_stride = bad.output_offset + bad.output_size - 1;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.output_size = 0;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.centered = 2;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.output_fp32 = 2;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.weight_sums = nullptr;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
  }

  // PrefillGroup argument rejections, including zero partial launches on error.
  const PipelineCase pc = MakePipelineCase(128, 256, 1500);
  DevicePipeline pdev;
  ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &pdev));
  const auto launch_prefill = [&](const void* x_ptr,
                                  const LiteRtNvidiaRotatedLinearPrefillKey* ks,
                                  int32_t nk,
                                  const LiteRtNvidiaRotatedLinearGemmMember* ms,
                                  int32_t nm, void* ws) {
    return LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
        x_ptr, ks, nk, ms, nm, pc.group.rows, pc.group.input_size, ws, nullptr);
  };
  const int32_t nk = static_cast<int32_t>(pdev.keys.size());
  const int32_t nm = static_cast<int32_t>(pdev.group.members.size());
  EXPECT_EQ(launch_prefill(nullptr, pdev.keys.data(), nk,
                           pdev.group.members.data(), nm, pdev.workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch_prefill(pdev.x.get(), nullptr, nk, pdev.group.members.data(),
                           nm, pdev.workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch_prefill(pdev.x.get(), pdev.keys.data(), 0,
                           pdev.group.members.data(), nm, pdev.workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch_prefill(pdev.x.get(), pdev.keys.data(), nk, nullptr, nm,
                           pdev.workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch_prefill(pdev.x.get(), pdev.keys.data(), nk,
                           pdev.group.members.data(), 0, pdev.workspace.get()),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch_prefill(pdev.x.get(), pdev.keys.data(), nk,
                           pdev.group.members.data(), nm, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(launch_prefill(pdev.x.get(), pdev.keys.data(), nk,
                           pdev.group.members.data(), nm,
                           static_cast<uint8_t*>(pdev.workspace.get()) + 4),
            cudaErrorInvalidValue);
  {
    std::vector<LiteRtNvidiaRotatedLinearPrefillKey> too_many(
        kLiteRtNvidiaRotatedLinearPrefillMaxKeys + 1, pdev.keys[2]);
    EXPECT_EQ(
        launch_prefill(pdev.x.get(), too_many.data(),
                       kLiteRtNvidiaRotatedLinearPrefillMaxKeys + 1,
                       pdev.group.members.data(), nm, pdev.workspace.get()),
        cudaErrorInvalidValue);
  }
  {
    auto bad_keys = pdev.keys;
    bad_keys[0].rot_d = nullptr;
    EXPECT_EQ(
        launch_prefill(pdev.x.get(), bad_keys.data(), nk,
                       pdev.group.members.data(), nm, pdev.workspace.get()),
        cudaErrorInvalidValue);
    bad_keys = pdev.keys;
    bad_keys[1].rot_m = nullptr;
    EXPECT_EQ(
        launch_prefill(pdev.x.get(), bad_keys.data(), nk,
                       pdev.group.members.data(), nm, pdev.workspace.get()),
        cudaErrorInvalidValue);
  }
  {
    // An invalid member must fail BEFORE any rotated prologue writes workspace.
    ASSERT_EQ(cudaMemset(pdev.workspace.get(), kCanary, pdev.workspace_bytes),
              cudaSuccess);
    auto bad_members = pdev.group.members;
    bad_members.back().packed_weights += 1;
    EXPECT_EQ(launch_prefill(pdev.x.get(), pdev.keys.data(), nk,
                             bad_members.data(), nm, pdev.workspace.get()),
              cudaErrorInvalidValue);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> ws_after(pdev.workspace_bytes, 0);
    ASSERT_EQ(cudaMemcpy(ws_after.data(), pdev.workspace.get(),
                         pdev.workspace_bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(ws_after, std::vector<uint8_t>(pdev.workspace_bytes, kCanary));
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST(RotatedLinearGemmTest, ReferenceWeightCodesAndSums) {
  // INT2 codes 0, 1, 2, 3 -> 0, 1, -2, -1, the least significant first.
  const uint8_t crumbs[2] = {0xE4, 0x1B};  // 0,1,2,3 then 3,2,1,0
  const int want_crumbs[8] = {0, 1, -2, -1, -1, -2, 1, 0};
  for (int k = 0; k < 8; ++k) {
    EXPECT_EQ(gemm_reference::WeightCode(crumbs, 2, k), want_crumbs[k]) << k;
  }
  const uint8_t nibbles[2] = {0x87, 0xF1};  // 7, -8, 1, -1
  const int want_nibbles[4] = {7, -8, 1, -1};
  for (int k = 0; k < 4; ++k) {
    EXPECT_EQ(gemm_reference::WeightCode(nibbles, 4, k), want_nibbles[k]) << k;
  }
  const uint8_t bytes[3] = {0x80, 0x7F, 0xFF};
  EXPECT_EQ(gemm_reference::WeightCode(bytes, 8, 0), -128);
  EXPECT_EQ(gemm_reference::WeightCode(bytes, 8, 1), 127);
  EXPECT_EQ(gemm_reference::WeightCode(bytes, 8, 2), -1);

  float sums[2] = {};
  gemm_reference::RotatedLinearGemmWeightSums(crumbs, 2, 2, 4, sums);
  EXPECT_EQ(sums[0], -2.0f);
  EXPECT_EQ(sums[1], -2.0f);
  gemm_reference::RotatedLinearGemmWeightSums(nibbles, 4, 1, 4, sums);
  EXPECT_EQ(sums[0], -1.0f);

  // One row by hand: a = {3, -2, 0, 5}, nibbles {7, -8, 1, -1}: acc = 32.
  const int32_t integers[4] = {3, -2, 0, 5};
  const float scale = 0.75f;
  float out = 0.0f;
  gemm_reference::RotatedLinearGemmReferenceRow(integers, 0.5f, 10.0f, nibbles,
                                                4, &scale, 1, 4, false, &out);
  EXPECT_EQ(out, 32.0f * 0.5f * 0.75f);
  gemm_reference::RotatedLinearGemmReferenceRow(integers, 0.5f, 10.0f, nibbles,
                                                4, &scale, 1, 4, true, &out);
  EXPECT_EQ(out, 32.0f * 0.5f * 0.75f + 0.5f * 0.75f * 10.0f);
}

TEST(RotatedLinearGemmTest, CoreMatchesHostBitForBit) {
  SKIP_WITHOUT_DEVICE();
  struct Shape {
    int rows;
    int input_size;
    int output_size;
  };
  // Every row count, input size and output size of interest at least once;
  // the host reference bounds the products that can be crossed.
  std::vector<Shape> shapes;
  for (const int input_size : {128, 256}) {
    for (const int output_size : {1, 2, 7, 126, 127, 128, 129, 130}) {
      shapes.push_back({128, input_size, output_size});
    }
  }
  shapes.push_back({256, 384, 257});
  shapes.push_back({256, 2048, 130});
  shapes.push_back({128, 8192, 71});
  shapes.push_back({1024, 256, 300});
  shapes.push_back({1024, 2048, 7});
  shapes.push_back({128, 128, 1000});
  uint32_t seed = 100;
  for (const Shape& shape : shapes) {
    const bool small = shape.rows == 128 && shape.input_size <= 256 &&
                       shape.output_size <= 130;
    for (const int bit_width : {2, 4, 8}) {
      for (int variant = 0; variant < 4; ++variant) {
        const bool centered = (variant & 1) != 0;
        const bool fp32 = (variant & 2) != 0;
        // The large shapes take one variant per weight width, rotating.
        if (!small && variant != (bit_width / 2 + shape.output_size) % 4) {
          continue;
        }
        SCOPED_TRACE(::testing::Message()
                     << "rows=" << shape.rows << " input_size="
                     << shape.input_size << " output_size=" << shape.output_size
                     << " bit_width=" << bit_width << " centered=" << centered
                     << " fp32=" << fp32);
        const GroupCase c =
            SingleMemberCase(shape.rows, shape.input_size, bit_width,
                             shape.output_size, centered, fp32, ++seed);
        Buffers actual;
        ASSERT_NO_FATAL_FAILURE(RunGroup(c, kCanary, &actual));
        ASSERT_NO_FATAL_FAILURE(
            ExpectSameBuffers(c, ExpectedOutputs(c), actual));
      }
    }
  }
}

TEST(RotatedLinearGemmTest, ExtremeSumsStayExact) {
  SKIP_WITHOUT_DEVICE();
  // The largest sums the integers allow over the widest input: every value
  // at an end of its range against every code at an end of its. The int32
  // sums, the offset's product with the code sum and their difference (up to
  // 255 * 128 * 8192, past what FP32 holds exactly) must come out as the
  // host's int64 gives them.
  constexpr int kRows = 128;
  constexpr int kInput = 8192;
  constexpr int kOutput = 6;
  for (const int bit_width : {2, 4, 8}) {
    SCOPED_TRACE(::testing::Message() << "bit_width=" << bit_width);
    Rng rng(300 + bit_width);
    GroupCase c;
    c.rows = kRows;
    c.input_size = kInput;
    c.keys.push_back(MakeKey(kRows, kInput, &rng));
    HostKey& key = c.keys[0];
    for (int r = 0; r < kRows; ++r) {
      int32_t* row = key.integers.data() + static_cast<size_t>(r) * kInput;
      for (int k = 0; k < kInput; ++k) {
        switch (r % 6) {
          case 0:
            row[k] = 255;
            break;
          case 1:
            row[k] = -255;
            break;
          case 2:
            row[k] = k % 2 == 0 ? 255 : 0;
            break;
          case 3:
            row[k] = k % 2 == 0 ? -255 : 0;
            break;
          case 4:
            row[k] = k % 2 == 0 ? 127 : -128;
            break;
          default:
            break;  // the random row
        }
      }
      key.row_scale[r] = 1.0f + rng.Unit();
    }
    for (size_t i = 0; i < key.integers.size(); ++i) {
      key.bits[i] =
          gemm_reference::FloatToBf16Bits(static_cast<float>(key.integers[i]));
    }
    c.outputs.push_back({kOutput, false});
    c.outputs.push_back({kOutput, true});
    for (int output = 0; output < 2; ++output) {
      HostMember member =
          MakeMember(0, bit_width, kOutput, kInput, false, output, 0, &rng);
      // Channels of the lowest code, the highest, the two alternating, and
      // two random ones.
      const uint8_t lowest = bit_width == 2   ? 0xAA
                             : bit_width == 4 ? 0x88
                                              : 0x80;
      const uint8_t highest = bit_width == 2   ? 0x55
                              : bit_width == 4 ? 0x77
                                               : 0x7F;
      const uint8_t mixed = bit_width == 2 ? 0x66 : bit_width == 4 ? 0x78 : 0;
      const size_t row_bytes = static_cast<size_t>(kInput) * bit_width / 8;
      for (size_t b = 0; b < row_bytes; ++b) {
        member.packed[b] = lowest;
        member.packed[row_bytes + b] = highest;
        member.packed[2 * row_bytes + b] =
            bit_width == 8 ? (b % 2 == 0 ? lowest : highest) : mixed;
        member.packed[3 * row_bytes + b] = bit_width == 8
                                               ? (b % 2 == 0 ? highest : lowest)
                                               : static_cast<uint8_t>(~mixed);
      }
      for (float& scale : member.scales) scale = 0.5f + rng.Unit();
      gemm_reference::RotatedLinearGemmWeightSums(
          member.packed.data(), bit_width, kOutput, kInput, member.sums.data());
      c.members.push_back(std::move(member));
    }
    Buffers actual;
    ASSERT_NO_FATAL_FAILURE(RunGroup(c, kCanary, &actual));
    ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(c, ExpectedOutputs(c), actual));
  }
}

TEST(RotatedLinearGemmTest, GroupsMembersAndKeys) {
  SKIP_WITHOUT_DEVICE();
  struct Counts {
    int keys;
    int members;
  };
  // Past eight members the GEMM splits, past eight keys the prep does.
  const Counts counts[] = {{1, 1}, {1, 3}, {2, 8}, {3, 9}, {8, 16}, {9, 17}};
  uint32_t seed = 500;
  for (const Counts& count : counts) {
    SCOPED_TRACE(::testing::Message()
                 << "keys=" << count.keys << " members=" << count.members);
    const GroupCase c = MixedCase(128, 256, count.keys, count.members, ++seed);
    Buffers actual;
    ASSERT_NO_FATAL_FAILURE(RunGroup(c, kCanary, &actual));
    ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(c, ExpectedOutputs(c), actual));
  }
}

TEST(RotatedLinearGemmTest, GarbageWorkspace) {
  SKIP_WITHOUT_DEVICE();
  const GroupCase c = MixedCase(256, 384, 3, 9, 700);
  const Buffers expected = ExpectedOutputs(c);
  for (const uint8_t fill : {uint8_t{0x00}, uint8_t{0xA5}, uint8_t{0xFF}}) {
    SCOPED_TRACE(::testing::Message() << "fill=" << static_cast<int>(fill));
    Buffers actual;
    ASSERT_NO_FATAL_FAILURE(RunGroup(c, fill, &actual));
    ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(c, expected, actual));
  }
  // The workspace another shape's launch left behind.
  const GroupCase other = MixedCase(128, 512, 4, 5, 701);
  const size_t bytes =
      std::max(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(256, 384, 3),
               LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(128, 512, 4));
  auto workspace = AllocateCuda(bytes);
  DeviceGroup other_device;
  ASSERT_NO_FATAL_FAILURE(UploadKeys(other, &other_device));
  ASSERT_NO_FATAL_FAILURE(UploadMembers(other, &other_device));
  ASSERT_EQ(LaunchGroup(other, other_device, workspace.get(), nullptr),
            cudaSuccess);
  DeviceGroup device;
  ASSERT_NO_FATAL_FAILURE(UploadKeys(c, &device));
  ASSERT_NO_FATAL_FAILURE(UploadMembers(c, &device));
  ASSERT_EQ(LaunchGroup(c, device, workspace.get(), nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  Buffers actual;
  ASSERT_NO_FATAL_FAILURE(DownloadOutputs(c, device, &actual));
  ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(c, expected, actual));
  Buffers other_actual;
  ASSERT_NO_FATAL_FAILURE(DownloadOutputs(other, other_device, &other_actual));
  ASSERT_NO_FATAL_FAILURE(
      ExpectSameBuffers(other, ExpectedOutputs(other), other_actual));
}

TEST(RotatedLinearGemmTest, PipelineMatchesHostBitForBit) {
  SKIP_WITHOUT_DEVICE();
  // The prologue's host reference gives the keys' integers, scales and sums
  // bit for bit, so the whole pipeline has one right answer.
  for (const int rows : {128, 256}) {
    for (const int input_size : {256, 512}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " input_size=" << input_size);
      const PipelineCase pc = MakePipelineCase(rows, input_size, 900 + rows);
      DevicePipeline device;
      ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
      ASSERT_EQ(LaunchPipeline(pc, device, nullptr), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Buffers actual;
      ASSERT_NO_FATAL_FAILURE(DownloadOutputs(pc.group, device.group, &actual));
      ASSERT_NO_FATAL_FAILURE(
          ExpectSameBuffers(pc.group, ExpectedOutputs(pc.group), actual));
    }
  }
}

TEST(RotatedLinearGemmTest, UnrotatedKeysFusedInPrepMatchesPrologueBitForBit) {
  SKIP_WITHOUT_DEVICE();
  // Pure unrotated keys (d == 0) skip LiteRtNvidiaLaunchRotatedLinearPrologue
  // and quantize BF16 x directly inside RotatedLinearGemmPrepKernel. Verify
  // bit-for-bit parity against both the host reference and an explicit GPU
  // UnrotatedPrologue + GemmGroup launch across both prep specializations
  // (<= 4096 and > 4096), uncentered (row_sum == nullptr) & centered members,
  // BF16 & FP32 outputs, and a 2-byte-aligned x pointer.
  for (const int input_size : {128, 256, 2048, 4096, 8192}) {
    for (const bool centered_only_off : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "input_size=" << input_size
                   << " uncentered_only=" << centered_only_off);
      constexpr int kRows = 128;
      Rng rng(1600 + input_size + (centered_only_off ? 1 : 0));
      PipelineCase pc;
      pc.group.rows = kRows;
      pc.group.input_size = input_size;
      pc.x = MakeInput(kRows, input_size, &rng);
      pc.rotations.push_back(MakeRotation(input_size, 0, 0, &rng));
      QuantizeKeys(&pc);
      if (centered_only_off) {
        pc.group.members.push_back(
            MakeMember(0, 4, 130, input_size, false, 0, 0, &rng));
        pc.group.members.push_back(
            MakeMember(0, 8, 7, input_size, false, 0, 130, &rng));
        pc.group.outputs.push_back({137, false});
      } else {
        pc.group.members.push_back(
            MakeMember(0, 2, 96, input_size, true, 0, 0, &rng));
        pc.group.members.push_back(
            MakeMember(0, 4, 129, input_size, false, 0, 96, &rng));
        pc.group.members.push_back(
            MakeMember(0, 8, 17, input_size, false, 1, 0, &rng));
        pc.group.outputs.push_back({225, false});
        pc.group.outputs.push_back({17, true});
      }
      DevicePipeline device;
      ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));

      // Verify fused pipeline matches host reference bit-for-bit.
      ASSERT_EQ(LaunchPipeline(pc, device, nullptr), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Buffers fused_out;
      ASSERT_NO_FATAL_FAILURE(
          DownloadOutputs(pc.group, device.group, &fused_out));
      ASSERT_NO_FATAL_FAILURE(
          ExpectSameBuffers(pc.group, ExpectedOutputs(pc.group), fused_out));

      // Verify bit-for-bit parity against explicit GPU UnrotatedPrologue +
      // LiteRtNvidiaLaunchRotatedLinearGemmGroup.
      auto d_int = AllocateCuda(static_cast<size_t>(kRows) * input_size *
                                sizeof(uint16_t));
      auto d_scale = AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
      auto d_sum = AllocateCuda(static_cast<size_t>(kRows) * sizeof(float));
      const LiteRtNvidiaRotatedLinearPrologueShape shape = {
          kRows,
          input_size,
          0,
          0,
          kLiteRtNvidiaRotatedLinearQuantMain,
          kLiteRtNvidiaRotatedLinearEmitInteger};
      ASSERT_EQ(
          LiteRtNvidiaLaunchRotatedLinearPrologue(
              &shape, device.x.get(), nullptr, nullptr, d_int.get(),
              static_cast<float*>(d_scale.get()),
              centered_only_off ? nullptr : static_cast<float*>(d_sum.get()),
              nullptr),
          cudaSuccess);
      LiteRtNvidiaRotatedLinearGemmKey explicit_key = {
          d_int.get(), static_cast<const float*>(d_scale.get()),
          centered_only_off ? nullptr : static_cast<const float*>(d_sum.get())};
      auto explicit_ws = AllocateCuda(
          LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(kRows, input_size, 1));
      ASSERT_NO_FATAL_FAILURE(ResetOutputs(pc.group, device.group));
      ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearGemmGroup(
                    &explicit_key, 1, device.group.members.data(),
                    static_cast<int32_t>(device.group.members.size()), kRows,
                    input_size, explicit_ws.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Buffers explicit_out;
      ASSERT_NO_FATAL_FAILURE(
          DownloadOutputs(pc.group, device.group, &explicit_out));
      // Plain members match explicit GPU UnrotatedPrologue + GemmGroup
      // bit-for-bit; centered INT2 matches within the row_sum reordering bound.
      for (const HostMember& m : pc.group.members) {
        const OutputSpec& os = pc.group.outputs[m.output];
        const size_t elem_bytes = os.fp32 ? sizeof(float) : sizeof(uint16_t);
        for (int r = 0; r < kRows; ++r) {
          for (int n = 0; n < m.output_size; ++n) {
            const size_t at =
                (static_cast<size_t>(r) * os.stride + m.offset + n) *
                elem_bytes;
            if (!m.centered) {
              ASSERT_EQ(
                  std::memcmp(explicit_out[m.output].data() + at,
                              fused_out[m.output].data() + at, elem_bytes),
                  0)
                  << "plain mismatch input_size=" << input_size << " r=" << r
                  << " n=" << n;
            } else {
              uint16_t fb = 0;
              uint16_t eb = 0;
              std::memcpy(&fb, fused_out[m.output].data() + at, 2);
              std::memcpy(&eb, explicit_out[m.output].data() + at, 2);
              if (fb != eb) {
                const float fa = gemm_reference::Bf16BitsToFloat(fb);
                const float ea = gemm_reference::Bf16BitsToFloat(eb);
                ASSERT_TRUE(std::isfinite(fa) && std::isfinite(ea));
                const float slack = std::fabs(0.5f * m.scales[n]) * input_size *
                                    1.2e-7f * pc.abs_sum[0][r];
                const float step =
                    std::max(std::fabs(fa), std::fabs(ea)) / 128.0f;
                ASSERT_LE(std::fabs(fa - ea), slack + step);
              }
            }
          }
        }
      }

      // Verify 2-byte-aligned x pointer (not 4-byte aligned) also matches.
      if (input_size == 256 && !centered_only_off) {
        std::vector<uint16_t> shifted_x(pc.x.size() + 1, 0x3C00);
        std::copy(pc.x.begin(), pc.x.end(), shifted_x.begin() + 1);
        auto d_shifted = Upload(shifted_x);
        ASSERT_NO_FATAL_FAILURE(ResetOutputs(pc.group, device.group));
        ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
                      static_cast<const uint16_t*>(d_shifted.get()) + 1,
                      device.keys.data(), 1, device.group.members.data(),
                      static_cast<int32_t>(device.group.members.size()), kRows,
                      input_size, device.workspace.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        Buffers unaligned_out;
        ASSERT_NO_FATAL_FAILURE(
            DownloadOutputs(pc.group, device.group, &unaligned_out));
        ASSERT_NO_FATAL_FAILURE(
            ExpectSameBuffers(pc.group, fused_out, unaligned_out));
      }

      // Verify CUDA graph capture of pure unrotated group emits exactly 2 nodes
      // (1 prep + 1 GEMM; 0 prologue nodes).
      if (input_size == 2048 && !centered_only_off) {
        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                  cudaSuccess);
        ASSERT_EQ(LaunchPipeline(pc, device, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        size_t num_nodes = 0;
        ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
        EXPECT_EQ(num_nodes, 2u);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
      }
    }
  }

  // Multi-batch prep (> 8 keys): 5 unrotated + 4 rotated keys in one pipeline.
  {
    constexpr int kRows = 128;
    constexpr int kInput = 256;
    Rng rng(1777);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = kInput;
    pc.x = MakeInput(kRows, kInput, &rng);
    for (int k = 0; k < 9; ++k) {
      if (k % 2 == 0) {
        pc.rotations.push_back(MakeRotation(kInput, 0, 0, &rng));
      } else {
        pc.rotations.push_back(MakeRotation(kInput, 16, k == 3 ? 1 : 0, &rng));
      }
    }
    QuantizeKeys(&pc);
    for (int k = 0; k < 9; ++k) {
      pc.group.members.push_back(
          MakeMember(k, k % 3 == 0 ? 2 : (k % 3 == 1 ? 4 : 8), 32, kInput,
                     k % 3 == 0, 0, k * 32, &rng));
    }
    pc.group.outputs.push_back({9 * 32, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    ASSERT_EQ(LaunchPipeline(pc, device, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Buffers actual;
    ASSERT_NO_FATAL_FAILURE(DownloadOutputs(pc.group, device.group, &actual));
    ASSERT_NO_FATAL_FAILURE(
        ExpectSameBuffers(pc.group, ExpectedOutputs(pc.group), actual));
  }
}

// BF16 bits on a line: adjacent values differ by one.
int32_t Bf16Ordinal(uint16_t bits) {
  const int32_t magnitude = bits & 0x7fff;
  return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

TEST(RotatedLinearGemmTest, PipelineMatchesDecodeGroup) {
  SKIP_WITHOUT_DEVICE();
  // What this kernel is for: a row of a prefill chunk gets the value the
  // same row gets in a decode step (the batched GEMV group over at most
  // eight rows). The integers, the scales and the epilogue are the same; only
  // the order in which the two sum the float row of a centered member can
  // differ (and for INT8 weights once decode's FP32 accumulator exceeds 2^24).
  constexpr int kRows = 128;
  constexpr int kBatch = kLiteRtNvidiaSubbyteGemvMaxRows;
  for (const int kInput : {256, 4096}) {
    SCOPED_TRACE(::testing::Message() << "input_size=" << kInput);
    const PipelineCase pc = MakePipelineCase(kRows, kInput, 1300 + kInput);
    const GroupCase& c = pc.group;
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    ASSERT_EQ(LaunchPipeline(pc, device, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Buffers prefill;
    ASSERT_NO_FATAL_FAILURE(DownloadOutputs(c, device.group, &prefill));

    // The decode path into outputs of its own, eight rows at a time.
    std::vector<CudaAllocation> decode_outputs;
    for (const OutputSpec& output : c.outputs) {
      decode_outputs.push_back(AllocateCuda(OutputBytes(c, output)));
      ASSERT_EQ(cudaMemset(decode_outputs.back().get(), kCanary,
                           OutputBytes(c, output)),
                cudaSuccess);
    }
    auto rotated =
        AllocateCuda(static_cast<size_t>(kBatch) * kInput * sizeof(float));
    for (size_t k = 0; k < pc.rotations.size(); ++k) {
      const KeyRotation& rotation = pc.rotations[k];
      const LiteRtNvidiaRotatedLinearRotationShape shape = {
          kBatch, kInput, rotation.d, rotation.two_stage,
          kLiteRtNvidiaRotatedLinearRotationOutFp32};
      int32_t tiles = 0;
      CudaAllocation ranges;
      if (rotation.d > 0) {
        ASSERT_TRUE(LiteRtNvidiaRotatedLinearRotationSupports(&shape));
        tiles = LiteRtNvidiaRotatedLinearRotationTiles(&shape);
        ASSERT_GT(tiles, 0);
        const int padded =
            (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) /
            kLiteRtNvidiaRotatedLinearTileRangePad *
            kLiteRtNvidiaRotatedLinearTileRangePad;
        ranges = AllocateCuda(static_cast<size_t>(kBatch) * padded * 2 *
                              sizeof(float));
      }
      for (int first = 0; first < kRows; first += kBatch) {
        const uint16_t* x_rows = static_cast<const uint16_t*>(device.x.get()) +
                                 static_cast<size_t>(first) * kInput;
        if (rotation.d > 0) {
          ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearRotation(
                        &shape, x_rows, device.keys[k].rot_d,
                        device.keys[k].rot_m, rotated.get(),
                        static_cast<float*>(ranges.get()), tiles, nullptr),
                    cudaSuccess);
        }
        std::vector<LiteRtNvidiaSubbyteGemvGroupMember> members;
        for (size_t i = 0; i < c.members.size(); ++i) {
          const HostMember& host = c.members[i];
          if (host.key != static_cast<int>(k)) continue;
          const LiteRtNvidiaRotatedLinearGemmMember& prefill_member =
              device.group.members[i];
          LiteRtNvidiaSubbyteGemvGroupMember member{};
          if (rotation.d > 0) {
            member.activation = rotated.get();
            member.tile_ranges = static_cast<const float*>(ranges.get());
            member.num_tiles = tiles;
            member.act_mode = kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8;
          } else {
            member.activation = x_rows;
            member.tile_ranges = nullptr;
            member.num_tiles = 0;
            member.act_mode = kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
          }
          member.packed_weights = prefill_member.packed_weights;
          member.scales = prefill_member.scales;
          member.output =
              static_cast<uint16_t*>(decode_outputs[host.output].get()) +
              static_cast<size_t>(first) * c.outputs[host.output].stride;
          member.bit_width = host.bit_width;
          member.output_size = host.output_size;
          member.output_stride = c.outputs[host.output].stride;
          member.output_offset = host.offset;
          member.centered = host.centered ? 1 : 0;
          member.output_fp32 = 0;
          members.push_back(member);
        }
        ASSERT_EQ(LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
                      members.data(), static_cast<int>(members.size()), kBatch,
                      kInput, nullptr),
                  cudaSuccess);
        // The next batch reuses the rotated rows and ranges.
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      }
    }
    Buffers decode(c.outputs.size());
    for (size_t o = 0; o < c.outputs.size(); ++o) {
      decode[o].resize(OutputBytes(c, c.outputs[o]));
      ASSERT_EQ(cudaMemcpy(decode[o].data(), decode_outputs[o].get(),
                           decode[o].size(), cudaMemcpyDeviceToHost),
                cudaSuccess);
    }

    for (const HostMember& member : c.members) {
      SCOPED_TRACE(::testing::Message()
                   << "key=" << member.key << " bit_width=" << member.bit_width
                   << " centered=" << member.centered);
      const int stride = c.outputs[member.output].stride;
      int64_t differing = 0;
      int64_t beyond = 0;
      for (int r = 0; r < kRows; ++r) {
        for (int n = 0; n < member.output_size; ++n) {
          const size_t at =
              (static_cast<size_t>(r) * stride + member.offset + n) *
              sizeof(uint16_t);
          uint16_t prefill_bits = 0;
          uint16_t decode_bits = 0;
          std::memcpy(&prefill_bits, prefill[member.output].data() + at,
                      sizeof(uint16_t));
          std::memcpy(&decode_bits, decode[member.output].data() + at,
                      sizeof(uint16_t));
          const float a = gemm_reference::Bf16BitsToFloat(prefill_bits);
          const float b = gemm_reference::Bf16BitsToFloat(decode_bits);
          if (!std::isfinite(a) || !std::isfinite(b)) {
            ++differing;
            ++beyond;
            if (beyond <= 8) {
              ADD_FAILURE() << "non-finite row " << r << " channel " << n
                            << ": prefill " << a << " decode " << b;
            }
            continue;
          }
          if (prefill_bits == decode_bits) continue;
          ++differing;
          if (!member.centered) continue;
          // One BF16 step of rounding, on top of what reordering the row sum's
          // additions can move the centered term by.
          const float slack = std::fabs(0.5f * member.scales[n]) * kInput *
                              1.2e-7f * pc.abs_sum[member.key][r];
          const float step = std::max(std::fabs(a), std::fabs(b)) / 128.0f;
          if (std::abs(Bf16Ordinal(prefill_bits) - Bf16Ordinal(decode_bits)) >
                  1 &&
              std::fabs(a - b) > slack + step) {
            ++beyond;
            if (beyond <= 8) {
              ADD_FAILURE() << "row " << r << " channel " << n << ": prefill "
                            << a << " decode " << b;
            }
          }
        }
      }
      if (member.centered) {
        std::printf(
            "prefill vs decode (%d), centered INT%d of key %d: %lld of %lld "
            "elements differ (by the row sum's order)\n",
            kInput, member.bit_width, member.key,
            static_cast<long long>(differing),
            static_cast<long long>(kRows) * member.output_size);
        EXPECT_EQ(beyond, 0);
      } else {
        EXPECT_EQ(differing, 0) << "of " << kRows * member.output_size;
      }
    }
  }
}

TEST(RotatedLinearGemmTest, TimesModelShapes) {
  if (std::getenv("ROTATED_LINEAR_GEMM_TIMING") == nullptr || !Available()) {
    GTEST_SKIP() << "Set ROTATED_LINEAR_GEMM_TIMING=1 on a capable GPU.";
  }
  // A prefill chunk's rows through one logical linear: keys (rotations of
  // the shared input) and members, as the chain it replaces runs them (per
  // key a prologue emitting dequantized BF16, per member the int8 GEMM with
  // its four prep launches, or for INT8 weights the fp16 GEMM with its
  // pre-pass) and as the group pipeline does (per key a prologue emitting
  // integers, one prep, one GEMM). The chain here leaves out the TensorRT
  // layers after each member and the concatenation of the members' outputs.
  struct Bench {
    const char* name;
    int input_size;
    int d;  // of the rotated key
    int keys;
    int members;
    int output_size;
    int bit_width;  // of the group's members
  };
  const Bench benches[] = {
      {"1 key, 1 member, 2048 -> 2048, INT4", 2048, 32, 1, 1, 2048, 4},
      {"1 key, 3 members, 2048 -> 2048, INT4", 2048, 32, 1, 3, 2048, 4},
      {"1 key, 3 members, 2048 -> 2048, INT2", 2048, 32, 1, 3, 2048, 2},
      {"2 keys, 4 members, 2048 -> 512, INT2", 2048, 32, 2, 4, 512, 2},
      {"1 key, 2 members, 4096 -> 1024, INT4", 4096, 64, 1, 2, 1024, 4},
      {"1 key, 2 members, 4096 -> 1024, INT8", 4096, 64, 1, 2, 1024, 8},
      {"1 key, 1 member, 1024 -> 4096, INT2", 1024, 32, 1, 1, 4096, 2},
      {"1 unrot key, 1 mem, 2048->2048, INT4", 2048, 0, 1, 1, 2048, 4},
      {"1 unrot key, 2 mem, 4096->1024, INT4", 4096, 0, 1, 2, 1024, 4},
      {"1 unrot key, 2 mem, 2048->512, INT2", 2048, 0, 1, 2, 512, 2},
  };
  constexpr int kRows = 1024;
  constexpr int kIterations = 20;
  for (const Bench& bench : benches) {
    Rng rng(2000 + bench.input_size + bench.members);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = bench.input_size;
    pc.x = MakeInput(kRows, bench.input_size, &rng);
    for (int k = 0; k < bench.keys; ++k) {
      pc.rotations.push_back(
          MakeRotation(bench.input_size, k == 0 ? bench.d : 0, 0, &rng));
      // The timing does not read the keys' host values.
      pc.group.keys.emplace_back();
    }
    for (int i = 0; i < bench.members; ++i) {
      pc.group.members.push_back(MakeMember(
          i % bench.keys, bench.bit_width, bench.output_size, bench.input_size,
          bench.bit_width == 2, 0, i * bench.output_size, &rng));
    }
    pc.group.outputs.push_back({bench.members * bench.output_size, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));

    // The chain: for INT2 and INT4 members, INT4 weights of the same shape
    // (the widened copy an INT2 member has there) on the int8 GEMM; for INT8
    // members, the fp16 GEMM over INT8 weights behind its ScaleRows pre-pass.
    // BF16 scales, one output.
    const bool chain_w8 = bench.bit_width == 8;
    const LiteRtNvidiaGemmShape gemm_shape = {
        kRows, bench.input_size, bench.output_size, kLiteRtNvidiaGemmGateNone,
        0,     chain_w8 ? 8 : 4};
    if (chain_w8) {
      ASSERT_TRUE(LiteRtNvidiaSubbyteGemmSupports(&gemm_shape));
      ASSERT_TRUE(LiteRtNvidiaInt8WeightGemmAvailable());
    } else {
      ASSERT_TRUE(LiteRtNvidiaInt8GemmSupports(&gemm_shape));
    }
    std::vector<uint8_t> chain_weights(static_cast<size_t>(bench.output_size) *
                                       bench.input_size / (chain_w8 ? 1 : 2));
    for (uint8_t& byte : chain_weights) {
      byte = static_cast<uint8_t>(rng.Next() >> 11);
    }
    std::vector<uint16_t> chain_scales(bench.output_size);
    for (uint16_t& scale : chain_scales) {
      scale = gemm_reference::FloatToBf16Bits(0.01f + 0.01f * rng.Unit());
    }
    auto d_chain_weights = Upload(chain_weights);
    auto d_chain_scales = Upload(chain_scales);
    auto d_chain_output = AllocateCuda(static_cast<size_t>(kRows) *
                                       bench.output_size * sizeof(uint16_t));
    auto d_chain_workspace = AllocateCuda(
        chain_w8 ? LiteRtNvidiaSubbyteGemmWorkspaceBytes(&gemm_shape)
                 : LiteRtNvidiaInt8GemmWorkspaceBytes(&gemm_shape));
    auto d_activation = AllocateCuda(static_cast<size_t>(kRows) *
                                     bench.input_size * sizeof(uint16_t));
    const auto chain = [&]() -> cudaError_t {
      // A prologue per key (the keys' members share its activation), then a
      // GEMM per member.
      for (int k = 0; k < bench.keys; ++k) {
        const LiteRtNvidiaRotatedLinearPrologueShape shape = {
            kRows,
            bench.input_size,
            device.keys[k].d,
            0,
            kLiteRtNvidiaRotatedLinearQuantMain,
            kLiteRtNvidiaRotatedLinearEmitDequantized};
        const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrologue(
            &shape, device.x.get(), device.keys[k].rot_d, nullptr,
            d_activation.get(), nullptr, nullptr, nullptr);
        if (status != cudaSuccess) return status;
      }
      for (int i = 0; i < bench.members; ++i) {
        const cudaError_t status =
            chain_w8
                ? LiteRtNvidiaLaunchBf16Int8GemmNormed(
                      &gemm_shape, d_activation.get(), nullptr, 0.0f, 1.0f,
                      static_cast<const uint8_t*>(d_chain_weights.get()),
                      d_chain_scales.get(), d_chain_output.get(),
                      d_chain_workspace.get(), nullptr)
                : LiteRtNvidiaLaunchBf16Int4GemmInt8Normed(
                      &gemm_shape, d_activation.get(), nullptr, nullptr, 0.0f,
                      1.0f, static_cast<const uint8_t*>(d_chain_weights.get()),
                      d_chain_scales.get(), d_chain_output.get(),
                      d_chain_workspace.get(), nullptr);
        if (status != cudaSuccess) return status;
      }
      return cudaSuccess;
    };
    const auto group = [&]() -> cudaError_t {
      return LaunchPipeline(pc, device, nullptr);
    };
    // The pipeline's two parts on their own: the keys' prologues into buffers
    // of this test, and the group launch over them.
    std::vector<CudaAllocation> key_buffers;
    std::vector<LiteRtNvidiaRotatedLinearGemmKey> group_keys;
    std::vector<bool> key_centered(bench.keys, false);
    for (const HostMember& member : pc.group.members) {
      if (member.centered) key_centered[member.key] = true;
    }
    for (int k = 0; k < bench.keys; ++k) {
      LiteRtNvidiaRotatedLinearGemmKey key{};
      key_buffers.push_back(AllocateCuda(static_cast<size_t>(kRows) *
                                         bench.input_size * sizeof(uint16_t)));
      key.integers = key_buffers.back().get();
      key_buffers.push_back(AllocateCuda(kRows * sizeof(float)));
      key.row_scale = static_cast<const float*>(key_buffers.back().get());
      key_buffers.push_back(AllocateCuda(kRows * sizeof(float)));
      key.row_sum = static_cast<const float*>(key_buffers.back().get());
      group_keys.push_back(key);
    }
    const auto prologues = [&]() -> cudaError_t {
      for (int k = 0; k < bench.keys; ++k) {
        const LiteRtNvidiaRotatedLinearPrologueShape shape = {
            kRows,
            bench.input_size,
            device.keys[k].d,
            0,
            kLiteRtNvidiaRotatedLinearQuantMain,
            kLiteRtNvidiaRotatedLinearEmitInteger};
        const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrologue(
            &shape, device.x.get(), device.keys[k].rot_d, nullptr,
            const_cast<void*>(group_keys[k].integers),
            const_cast<float*>(group_keys[k].row_scale),
            key_centered[k] ? const_cast<float*>(group_keys[k].row_sum)
                            : nullptr,
            nullptr);
        if (status != cudaSuccess) return status;
      }
      return cudaSuccess;
    };
    auto core_workspace =
        AllocateCuda(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(
            kRows, bench.input_size, bench.keys));
    const auto core = [&]() -> cudaError_t {
      return LiteRtNvidiaLaunchRotatedLinearGemmGroup(
          group_keys.data(), bench.keys, device.group.members.data(),
          bench.members, kRows, bench.input_size, core_workspace.get(),
          nullptr);
    };
    ASSERT_EQ(prologues(), cudaSuccess);
    float microseconds[4] = {};
    for (int which = 0; which < 4; ++which) {
      const auto launch = [&]() -> cudaError_t {
        return which == 0   ? chain()
               : which == 1 ? group()
               : which == 2 ? prologues()
                            : core();
      };
      ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t start = nullptr;
      cudaEvent_t stop = nullptr;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
      for (int i = 0; i < kIterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      microseconds[which] = ms * 1000.0f / kIterations;
      ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
      ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
    }
    const int rotated_keys = bench.d > 0 ? 1 : 0;
    const int chain_launches = bench.keys + (chain_w8 ? 2 : 5) * bench.members;
    // The rotated key's prologue (it stores the key's codes and the first
    // unrotated key's), a prep launch for the unrotated keys that are left,
    // the GEMM.
    const int group_launches =
        rotated_keys + (bench.keys > 2 * rotated_keys ? 1 : 0) + 1;
    std::printf(
        "%-40s chain %7.1f us (%2d launches)  group %7.1f us (%2d launches: "
        "prologues %6.1f + prep and GEMM %6.1f)  %.2fx\n",
        bench.name, microseconds[0], chain_launches, microseconds[1],
        group_launches, microseconds[2], microseconds[3],
        microseconds[0] / microseconds[1]);
  }
}

// The prologue storing a rotated key's GEMM codes
// (LiteRtNvidiaLaunchRotatedLinearPrologueCodes) against the path it
// replaces, a prologue storing BF16 integers and the prep kernel.

// Sets LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest for a scope.
class ScopedTensorCores {
 public:
  explicit ScopedTensorCores(int32_t enabled) {
    LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(enabled);
  }
  ~ScopedTensorCores() {
    LiteRtNvidiaSetRotatedLinearPrologueTensorCoresForTest(-1);
  }
  ScopedTensorCores(const ScopedTensorCores&) = delete;
  ScopedTensorCores& operator=(const ScopedTensorCores&) = delete;
};

// Sets LiteRtNvidiaSetRotatedLinearPrefillCodesForTest (a
// LiteRtNvidiaRotatedLinearPrefillCodes) for a scope.
class ScopedPrefillCodes {
 public:
  explicit ScopedPrefillCodes(int32_t mode) {
    LiteRtNvidiaSetRotatedLinearPrefillCodesForTest(mode);
  }
  ~ScopedPrefillCodes() { LiteRtNvidiaSetRotatedLinearPrefillCodesForTest(-1); }
  ScopedPrefillCodes(const ScopedPrefillCodes&) = delete;
  ScopedPrefillCodes& operator=(const ScopedPrefillCodes&) = delete;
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

// A pipeline case whose keys are not computed on the host, for comparing
// launches with each other: keys two-stage, unrotated, one-stage and so on
// (`d` the rotated keys' factor), members of mixed widths side by side in a
// BF16 and an FP32 output.
PipelineCase MakeDeviceOnlyCase(int rows, int input_size, int d, int num_keys,
                                int num_members, uint32_t seed) {
  Rng rng(seed);
  PipelineCase pc;
  pc.group.rows = rows;
  pc.group.input_size = input_size;
  pc.x = MakeInput(rows, input_size, &rng);
  for (int k = 0; k < num_keys; ++k) {
    const int kind = k % 3;
    pc.rotations.push_back(
        MakeRotation(input_size, kind == 1 ? 0 : d, kind == 0 ? 1 : 0, &rng));
    pc.group.keys.emplace_back();
  }
  const int bit_widths[3] = {2, 4, 8};
  const int sizes[6] = {1, 37, 128, 130, 64, 7};
  int columns[2] = {1, 0};
  for (int i = 0; i < num_members; ++i) {
    const int output = i % 3 == 2 ? 1 : 0;
    const int output_size = sizes[i % 6];
    pc.group.members.push_back(MakeMember(i % num_keys, bit_widths[(i / 2) % 3],
                                          output_size, input_size, i % 2 == 0,
                                          output, columns[output], &rng));
    columns[output] += output_size;
  }
  pc.group.outputs.push_back({columns[0] + 1, false});
  pc.group.outputs.push_back({std::max(columns[1], 1) + 3, true});
  return pc;
}

// The pipeline over a workspace of canaries, the codes path on or off, and
// the outputs it left (canaries where it must not write).
void RunPipeline(const PipelineCase& pc, const DevicePipeline& device,
                 const void* x, int32_t codes, Buffers* actual) {
  const ScopedPrefillCodes scoped(codes);
  ASSERT_NO_FATAL_FAILURE(ResetOutputs(pc.group, device.group));
  ASSERT_EQ(cudaMemset(device.workspace.get(), kCanary, device.workspace_bytes),
            cudaSuccess);
  ASSERT_EQ(
      LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
          x, device.keys.data(), static_cast<int32_t>(device.keys.size()),
          device.group.members.data(),
          static_cast<int32_t>(device.group.members.size()), pc.group.rows,
          pc.group.input_size, device.workspace.get(), nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(DownloadOutputs(pc.group, device.group, actual));
}

// The graph nodes (kernel launches) of the pipeline, the codes path on or
// off (with split-K disabled so prologue/prep node counts do not depend on SM
// count).
void CountPipelineNodes(const PipelineCase& pc, const DevicePipeline& device,
                        const void* x, int32_t codes, size_t* num_nodes) {
  const ScopedPrefillCodes scoped(codes);
  const ScopedSplitK split_off(kLiteRtNvidiaRotatedLinearGemmSplitKOff);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
      x, device.keys.data(), static_cast<int32_t>(device.keys.size()),
      device.group.members.data(),
      static_cast<int32_t>(device.group.members.size()), pc.group.rows,
      pc.group.input_size, device.workspace.get(), stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(status, cudaSuccess);
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, num_nodes), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(RotatedLinearGemmTest, PrefillWorkspaceBytesAreFrozen) {
  // TensorRT records a plugin's workspace size when it builds an engine, and
  // an engine built by one version of this library is run by another: the
  // sizes are part of the interface. These are the byte counts of the layout
  // as it was when the prologue first stored a key's codes (per key two
  // row-value arrays, a BF16 staging slot per rotated key, the int8 codes and
  // the row offsets, each rounded up to 256 bytes), written out rather than
  // computed so that a change of the layout fails here.
  struct Golden {
    int32_t rows;
    int32_t input_size;
    int32_t keys;
    int32_t rotated;  // the first `rotated` keys are rotated
    size_t gemm;
    size_t prefill;
    size_t prefill_for_keys;
  };
  const Golden goldens[] = {
      {128, 128, 1, 1, 16896u, 50688u, 50688u},
      {128, 256, 3, 3, 99840u, 299520u, 299520u},
      {128, 256, 3, 2, 99840u, 299520u, 233984u},
      {128, 384, 2, 0, 99328u, 297984u, 101376u},
      {256, 2048, 2, 1, 1050624u, 3151872u, 2103296u},
      {1024, 2048, 2, 2, 4202496u, 12607488u, 12607488u},
      {1024, 8192, 8, 8, 67141632u, 201424896u, 201424896u},
      {1024, 8192, 8, 4, 67141632u, 201424896u, 134316032u},
      {384, 8192, 64, 64, 201424896u, 604274688u, 604274688u},
      {1024, 4096, 9, 5, 37785600u, 113356800u, 79802368u},
  };
  for (const Golden& golden : goldens) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << golden.rows
                 << " input_size=" << golden.input_size
                 << " keys=" << golden.keys << " rotated=" << golden.rotated);
    std::vector<LiteRtNvidiaRotatedLinearPrefillKey> keys(golden.keys);
    for (int32_t k = 0; k < golden.keys; ++k) {
      keys[k] = {k < golden.rotated ? 64 : 0, k < golden.rotated ? k % 2 : 0,
                 nullptr, nullptr};
    }
    EXPECT_EQ(LiteRtNvidiaRotatedLinearGemmWorkspaceBytes(
                  golden.rows, golden.input_size, golden.keys),
              golden.gemm);
    EXPECT_EQ(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(
                  golden.rows, golden.input_size, golden.keys),
              golden.prefill);
    EXPECT_EQ(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
                  golden.rows, golden.input_size, keys.data(), golden.keys),
              golden.prefill_for_keys);
    // Neither the codes path nor its switch is part of the sizes.
    for (const int32_t codes :
         {kCodesOff, kCodesOn, kCodesRotatedOnly, kCodesAlwaysCarry}) {
      const ScopedPrefillCodes scoped(codes);
      EXPECT_EQ(LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
                    golden.rows, golden.input_size, keys.data(), golden.keys),
                golden.prefill_for_keys);
    }
  }
}

TEST(RotatedLinearGemmTest, PrefillCodesPathMatchesLegacyPathBitForBit) {
  SKIP_WITHOUT_DEVICE();
  // Anchored on the host: both paths give the host reference's bytes.
  for (const int input_size : {256, 384}) {
    SCOPED_TRACE(::testing::Message() << "host input_size=" << input_size);
    const PipelineCase pc =
        MakePipelineCase(128, input_size, 3100 + input_size);
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    const Buffers expected = ExpectedOutputs(pc.group);
    for (const int32_t codes :
         {kCodesOn, kCodesRotatedOnly, kCodesAlwaysCarry, kCodesOff}) {
      SCOPED_TRACE(::testing::Message() << "codes=" << codes);
      Buffers actual;
      ASSERT_NO_FATAL_FAILURE(
          RunPipeline(pc, device, device.x.get(), codes, &actual));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(pc.group, expected, actual));
    }
  }
  // Against each other on the FP32 path, over the shapes and group sizes of
  // prefill: past eight members the GEMM splits, past eight keys the prep does.
  // (The tensor-core path's output contract is checked in TcPipelineOutputs.)
  const ScopedTensorCores fp32_codes(0);
  struct Dims {
    int input_size;
    int d;
  };
  const Dims dims[] = {
      {256, 16}, {512, 32}, {2048, 64}, {4096, 64}, {8192, 128}};
  struct Counts {
    int keys;
    int members;
  };
  const Counts counts[] = {{1, 1}, {2, 3}, {3, 8}, {4, 9}, {8, 16}, {9, 17}};
  uint32_t seed = 3200;
  for (const Dims& dim : dims) {
    for (const Counts& count : counts) {
      // The largest groups over the widest inputs once each.
      if (dim.input_size >= 4096 && count.keys > 4 &&
          (dim.input_size == 4096) != (count.keys == 8)) {
        continue;
      }
      const int rows = (count.keys == 3 && dim.input_size <= 2048)
                           ? 1024
                           : (count.keys == 2 ? 256 : 128);
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " input_size=" << dim.input_size
                   << " d=" << dim.d << " keys=" << count.keys
                   << " members=" << count.members);
      const PipelineCase pc = MakeDeviceOnlyCase(
          rows, dim.input_size, dim.d, count.keys, count.members, ++seed);
      DevicePipeline device;
      ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
      Buffers legacy;
      ASSERT_NO_FATAL_FAILURE(
          RunPipeline(pc, device, device.x.get(), kCodesOff, &legacy));
      for (const int32_t codes :
           {kCodesOn, kCodesRotatedOnly, kCodesAlwaysCarry}) {
        SCOPED_TRACE(::testing::Message() << "codes=" << codes);
        Buffers fused;
        ASSERT_NO_FATAL_FAILURE(
            RunPipeline(pc, device, device.x.get(), codes, &fused));
        ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(pc.group, legacy, fused));
      }
    }
  }
}

TEST(RotatedLinearGemmTest, PrefillCodesPathFallsBackCleanly) {
  SKIP_WITHOUT_DEVICE();
  // Keys whose prologue cannot store the codes (the launch declines them
  // before launching anything) take the prologue of BF16 integers and the
  // prep kernel: the legacy path's launches and the host reference's bytes.
  enum class Why { kUnalignedX, kUnalignedRotD, kOddD, kOddM };
  struct Fallback {
    const char* name;
    Why why;
    int input_size;
    int d;
  };
  const Fallback fallbacks[] = {
      {"x aligned to 2 bytes", Why::kUnalignedX, 256, 16},
      {"rot_d aligned to 4 bytes", Why::kUnalignedRotD, 256, 16},
      {"d % 4 != 0", Why::kOddD, 384, 6},
      {"m % 4 != 0", Why::kOddM, 384, 128},
  };
  constexpr int kRows = 128;
  for (const Fallback& fallback : fallbacks) {
    SCOPED_TRACE(fallback.name);
    Rng rng(3500 + fallback.d);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = fallback.input_size;
    pc.x = MakeInput(kRows, fallback.input_size, &rng);
    pc.rotations.push_back(
        MakeRotation(fallback.input_size, fallback.d, 1, &rng));
    QuantizeKeys(&pc);
    pc.group.members.push_back(
        MakeMember(0, 2, 96, fallback.input_size, true, 0, 0, &rng));
    pc.group.members.push_back(
        MakeMember(0, 4, 130, fallback.input_size, false, 0, 96, &rng));
    pc.group.members.push_back(
        MakeMember(0, 8, 7, fallback.input_size, false, 1, 0, &rng));
    pc.group.outputs.push_back({226, false});
    pc.group.outputs.push_back({7, true});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    const void* x = device.x.get();
    CudaAllocation shifted;
    if (fallback.why == Why::kUnalignedX) {
      std::vector<uint16_t> shifted_x(pc.x.size() + 1, 0x3C00);
      std::copy(pc.x.begin(), pc.x.end(), shifted_x.begin() + 1);
      shifted = Upload(shifted_x);
      x = static_cast<const uint16_t*>(shifted.get()) + 1;
    } else if (fallback.why == Why::kUnalignedRotD) {
      std::vector<float> shifted_rot(pc.rotations[0].rot_d.size() + 1, 0.0f);
      std::copy(pc.rotations[0].rot_d.begin(), pc.rotations[0].rot_d.end(),
                shifted_rot.begin() + 1);
      shifted = Upload(shifted_rot);
      device.keys[0].rot_d = static_cast<const float*>(shifted.get()) + 1;
    }
    const Buffers expected = ExpectedOutputs(pc.group);
    for (const int32_t codes :
         {kCodesOn, kCodesRotatedOnly, kCodesAlwaysCarry, kCodesOff}) {
      SCOPED_TRACE(::testing::Message() << "codes=" << codes);
      Buffers actual;
      ASSERT_NO_FATAL_FAILURE(RunPipeline(pc, device, x, codes, &actual));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(pc.group, expected, actual));
      // A prologue, the prep, one GEMM: the declined launch added nothing.
      size_t num_nodes = 0;
      ASSERT_NO_FATAL_FAILURE(
          CountPipelineNodes(pc, device, x, codes, &num_nodes));
      EXPECT_EQ(num_nodes, 3u);
    }
  }
  // A declined key beside an unrotated key and a key that is not declined:
  // the declined key's prologue and the prep kernel after it (for the
  // unrotated key too unless a prologue stores it), the other rotated key's
  // prologue, one GEMM.
  {
    constexpr int kInput = 384;
    Rng rng(3600);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = kInput;
    pc.x = MakeInput(kRows, kInput, &rng);
    pc.rotations.push_back(MakeRotation(kInput, 0, 0, &rng));
    pc.rotations.push_back(MakeRotation(kInput, 6, 1, &rng));   // declined
    pc.rotations.push_back(MakeRotation(kInput, 16, 1, &rng));  // taken
    QuantizeKeys(&pc);
    for (int k = 0; k < 3; ++k) {
      pc.group.members.push_back(
          MakeMember(k, 2, 40, kInput, true, 0, 2 * k * 40, &rng));
      pc.group.members.push_back(
          MakeMember(k, 4, 40, kInput, false, 0, (2 * k + 1) * 40, &rng));
    }
    pc.group.outputs.push_back({240, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    const Buffers expected = ExpectedOutputs(pc.group);
    for (const int32_t codes :
         {kCodesOn, kCodesRotatedOnly, kCodesAlwaysCarry, kCodesOff}) {
      SCOPED_TRACE(::testing::Message() << "mixed group, codes=" << codes);
      Buffers actual;
      ASSERT_NO_FATAL_FAILURE(
          RunPipeline(pc, device, device.x.get(), codes, &actual));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(pc.group, expected, actual));
      size_t num_nodes = 0;
      ASSERT_NO_FATAL_FAILURE(
          CountPipelineNodes(pc, device, device.x.get(), codes, &num_nodes));
      EXPECT_EQ(num_nodes, 4u);
    }
  }
}

TEST(RotatedLinearGemmTest, PrefillGraphNodeCounts) {
  SKIP_WITHOUT_DEVICE();
  // The launches of a prefill group. A rotated key whose prologue stores its
  // codes needs no prep launch, nor does the first unrotated key, which the
  // first such prologue stores too; the other unrotated keys share one.
  struct Group {
    const char* name;
    int rotated;
    int unrotated;
    int members;
    size_t nodes;               // the codes path on
    size_t rotated_only_nodes;  // on for the rotated keys alone
    size_t legacy_nodes;        // off
  };
  const Group groups[] = {
      {"1 rotated key", 1, 0, 3, 2, 2, 3},
      {"1 rotated and 1 unrotated key", 1, 1, 8, 2, 3, 3},
      {"2 rotated and 1 unrotated key, 2 GEMM launches", 2, 1, 12, 4, 5, 5},
      {"1 rotated and 2 unrotated keys", 1, 2, 6, 3, 3, 3},
      {"2 rotated and 2 unrotated keys", 2, 2, 8, 4, 4, 4},
      {"1 unrotated key", 0, 1, 3, 2, 2, 2},
  };
  constexpr int kRows = 128;
  constexpr int kInput = 384;
  for (const Group& group : groups) {
    SCOPED_TRACE(group.name);
    Rng rng(3700 + group.members);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = kInput;
    pc.x = MakeInput(kRows, kInput, &rng);
    const int num_keys = group.rotated + group.unrotated;
    for (int k = 0; k < num_keys; ++k) {
      const bool rotated = k < group.rotated;
      pc.rotations.push_back(
          MakeRotation(kInput, rotated ? 16 : 0, rotated ? k % 2 : 0, &rng));
    }
    QuantizeKeys(&pc);
    for (int i = 0; i < group.members; ++i) {
      pc.group.members.push_back(MakeMember(i % num_keys, i % 2 == 0 ? 2 : 4,
                                            16, kInput, i % 2 == 0, 0, i * 16,
                                            &rng));
    }
    pc.group.outputs.push_back({group.members * 16, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    size_t num_nodes = 0;
    ASSERT_NO_FATAL_FAILURE(
        CountPipelineNodes(pc, device, device.x.get(), kCodesOn, &num_nodes));
    EXPECT_EQ(num_nodes, group.nodes);
    ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(pc, device, device.x.get(),
                                               kCodesRotatedOnly, &num_nodes));
    EXPECT_EQ(num_nodes, group.rotated_only_nodes);
    ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(pc, device, device.x.get(),
                                               kCodesAlwaysCarry, &num_nodes));
    EXPECT_EQ(num_nodes, group.nodes);
    ASSERT_NO_FATAL_FAILURE(
        CountPipelineNodes(pc, device, device.x.get(), kCodesOff, &num_nodes));
    EXPECT_EQ(num_nodes, group.legacy_nodes);
    // The launches counted give the host reference's bytes.
    const Buffers expected = ExpectedOutputs(pc.group);
    for (const int32_t codes :
         {kCodesOn, kCodesRotatedOnly, kCodesAlwaysCarry, kCodesOff}) {
      Buffers actual;
      ASSERT_NO_FATAL_FAILURE(
          RunPipeline(pc, device, device.x.get(), codes, &actual));
      ASSERT_NO_FATAL_FAILURE(ExpectSameBuffers(pc.group, expected, actual));
    }
  }
  // Above input_size 4096 on the FP32 path, default mode 1 leaves unrotated
  // keys to the prep kernel (+1 node vs mode 3 AlwaysCarry), while mode 3
  // still carries the first unrotated key inside the first rotated key's
  // prologue launch. When the rotated key runs on the tensor cores, default
  // mode 1 keeps carrying the first unrotated key even at I = 8192.
  struct WideGroup {
    const char* name;
    int rotated;
    int unrotated;
    int members;
    size_t fp32_on_nodes;       // mode 1 on FP32 (no carry at I > 4096)
    size_t rotated_only_nodes;  // mode 2
    size_t always_carry_nodes;  // mode 3 (and mode 1 on TC)
    size_t legacy_nodes;        // mode 0
  };
  const WideGroup wide_groups[] = {
      {"I=8192: 1 rotated key", 1, 0, 3, 2, 2, 2, 3},
      {"I=8192: 1 rotated and 1 unrotated key", 1, 1, 8, 3, 3, 2, 3},
      {"I=8192: 2 rotated and 1 unrotated key, 2 GEMMs", 2, 1, 12, 5, 5, 4, 5},
  };
  constexpr int kWideInput = 8192;
  const LiteRtNvidiaRotatedLinearPrologueShape wide_tc_shape = {
      kRows,
      kWideInput,
      128,
      1,
      kLiteRtNvidiaRotatedLinearQuantMain,
      kLiteRtNvidiaRotatedLinearEmitInteger};
  for (const WideGroup& group : wide_groups) {
    SCOPED_TRACE(group.name);
    Rng rng(3750 + group.members);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = kWideInput;
    pc.x = MakeInput(kRows, kWideInput, &rng);
    const int num_keys = group.rotated + group.unrotated;
    for (int k = 0; k < num_keys; ++k) {
      const bool rotated = k < group.rotated;
      pc.rotations.push_back(
          MakeRotation(kWideInput, rotated ? 128 : 0, rotated ? 1 : 0, &rng));
      pc.group.keys.emplace_back();
    }
    for (int i = 0; i < group.members; ++i) {
      pc.group.members.push_back(MakeMember(i % num_keys, i % 2 == 0 ? 2 : 4,
                                            16, kWideInput, i % 2 == 0, 0,
                                            i * 16, &rng));
    }
    pc.group.outputs.push_back({group.members * 16, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    size_t num_nodes = 0;
    {
      const ScopedTensorCores fp32(0);
      ASSERT_NO_FATAL_FAILURE(
          CountPipelineNodes(pc, device, device.x.get(), kCodesOn, &num_nodes));
      EXPECT_EQ(num_nodes, group.fp32_on_nodes);
      ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(
          pc, device, device.x.get(), kCodesRotatedOnly, &num_nodes));
      EXPECT_EQ(num_nodes, group.rotated_only_nodes);
      ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(
          pc, device, device.x.get(), kCodesAlwaysCarry, &num_nodes));
      EXPECT_EQ(num_nodes, group.always_carry_nodes);
      ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(pc, device, device.x.get(),
                                                 kCodesOff, &num_nodes));
      EXPECT_EQ(num_nodes, group.legacy_nodes);
    }
    {
      const ScopedTensorCores tc(1);
      if (LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&wide_tc_shape)) {
        ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(pc, device, device.x.get(),
                                                   kCodesOn, &num_nodes));
        EXPECT_EQ(num_nodes, group.always_carry_nodes);
        ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(
            pc, device, device.x.get(), kCodesRotatedOnly, &num_nodes));
        EXPECT_EQ(num_nodes, group.rotated_only_nodes);
        ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(
            pc, device, device.x.get(), kCodesAlwaysCarry, &num_nodes));
        EXPECT_EQ(num_nodes, group.always_carry_nodes);
        ASSERT_NO_FATAL_FAILURE(CountPipelineNodes(pc, device, device.x.get(),
                                                   kCodesOff, &num_nodes));
        EXPECT_EQ(num_nodes, group.legacy_nodes);
      }
    }
  }
}

// The average microseconds of `iterations` launches after one that is not
// timed.
template <typename Launch>
void TimeLaunches(const Launch& launch, int iterations, float* microseconds) {
  ASSERT_EQ(launch(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
  for (int i = 0; i < iterations; ++i) ASSERT_EQ(launch(), cudaSuccess);
  ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
  ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
  float ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
  *microseconds = ms * 1000.0f / iterations;
  ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
}

TEST(RotatedLinearGemmTest, TimesPrefillPrologueShapes) {
  if (std::getenv("ROTATED_LINEAR_PROLOGUE_TIMING") == nullptr ||
      !Available()) {
    GTEST_SKIP() << "Set ROTATED_LINEAR_PROLOGUE_TIMING=1 on a capable GPU.";
  }
  // A prefill chunk's rows through a rotated key's part of the pipeline
  // ahead of the GEMM: the prologue of BF16 integers and the prep kernel
  // (legacy), against the prologue that stores the codes, in FP32 and on the
  // tensor cores. The prep kernel has no launch of its own, so the group is
  // timed both ways with one centered INT2 member of one channel, whose GEMM
  // launch (the group with the FP32 codes path less the FP32 codes prologue
  // alone) comes off both.
  struct Bench {
    int input_size;
    int d;
  };
  const Bench benches[] = {
      {8192, 128}, {4096, 64}, {2048, 64}, {512, 32}, {256, 16}};
  constexpr int kRows = 1024;
  constexpr int kIterations = 50;
  std::printf(
      "\n[RotatedLinearPrefillPrologue] rows=%d, two-stage, row sums on, "
      "us per launch (%d launches):\n",
      kRows, kIterations);
  for (const Bench& bench : benches) {
    Rng rng(3900 + bench.input_size);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = bench.input_size;
    pc.x = MakeInput(kRows, bench.input_size, &rng);
    pc.rotations.push_back(MakeRotation(bench.input_size, bench.d, 1, &rng));
    pc.group.keys.emplace_back();
    pc.group.members.push_back(
        MakeMember(0, 2, 1, bench.input_size, true, 0, 0, &rng));
    pc.group.outputs.push_back({1, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    const size_t total = static_cast<size_t>(kRows) * bench.input_size;
    auto d_integers = AllocateCuda(total * sizeof(uint16_t));
    auto d_codes = AllocateCuda(total);
    auto d_offsets = AllocateCuda(kRows * sizeof(int32_t));
    auto d_scale = AllocateCuda(kRows * sizeof(float));
    auto d_sum = AllocateCuda(kRows * sizeof(float));
    const LiteRtNvidiaRotatedLinearPrologueShape shape = {
        kRows,
        bench.input_size,
        bench.d,
        1,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitInteger};
    const LiteRtNvidiaRotatedLinearCodesOutput codes_output = {
        static_cast<int8_t*>(d_codes.get()),
        static_cast<int32_t*>(d_offsets.get()),
        static_cast<float*>(d_scale.get()), static_cast<float*>(d_sum.get()),
        nullptr};
    const auto legacy_prologue = [&]() -> cudaError_t {
      return LiteRtNvidiaLaunchRotatedLinearPrologue(
          &shape, device.x.get(), device.keys[0].rot_d, device.keys[0].rot_m,
          d_integers.get(), static_cast<float*>(d_scale.get()),
          static_cast<float*>(d_sum.get()), nullptr);
    };
    const auto codes_prologue = [&]() -> cudaError_t {
      return LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &shape, device.x.get(), device.keys[0].rot_d, device.keys[0].rot_m,
          &codes_output, nullptr, kLiteRtNvidiaRotatedLinearCodesMathFp32,
          nullptr);
    };
    const auto group = [&]() -> cudaError_t {
      return LaunchPipeline(pc, device, nullptr);
    };
    // The codes prologue with the launch choosing its arithmetic: the tensor
    // cores where the switch is on and they take the shape.
    const auto auto_prologue = [&]() -> cudaError_t {
      return LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
          &shape, device.x.get(), device.keys[0].rot_d, device.keys[0].rot_m,
          &codes_output, nullptr, kLiteRtNvidiaRotatedLinearCodesMathAuto,
          nullptr);
    };
    float legacy_alone = 0.0f;
    float codes_alone = 0.0f;
    float legacy_group = 0.0f;
    float codes_group = 0.0f;
    ASSERT_NO_FATAL_FAILURE(
        TimeLaunches(legacy_prologue, kIterations, &legacy_alone));
    ASSERT_NO_FATAL_FAILURE(
        TimeLaunches(codes_prologue, kIterations, &codes_alone));
    {
      const ScopedPrefillCodes scoped(kCodesOff);
      ASSERT_NO_FATAL_FAILURE(TimeLaunches(group, kIterations, &legacy_group));
    }
    {
      const ScopedPrefillCodes scoped(kCodesOn);
      const ScopedTensorCores fp32(0);
      ASSERT_NO_FATAL_FAILURE(TimeLaunches(group, kIterations, &codes_group));
    }
    const float gemm = codes_group - codes_alone;
    const float legacy = legacy_group - gemm;
    std::printf(
        "I=%4d d=%3d m=%2d  legacy %7.1f (prologue %7.1f + prep %6.1f)  "
        "codes FP32 %7.1f  %.2fx",
        bench.input_size, bench.d, bench.input_size / bench.d, legacy,
        legacy_alone, legacy - legacy_alone, codes_alone, codes_alone / legacy);
    float tc_group = 0.0f;
    {
      const ScopedPrefillCodes scoped(kCodesOn);
      const ScopedTensorCores on(1);
      if (LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape)) {
        float tc_alone = 0.0f;
        ASSERT_NO_FATAL_FAILURE(
            TimeLaunches(auto_prologue, kIterations, &tc_alone));
        ASSERT_NO_FATAL_FAILURE(TimeLaunches(group, kIterations, &tc_group));
        std::printf("  codes TC %7.1f  %.2fx", tc_alone, tc_alone / legacy);
      } else {
        std::printf("  codes TC       -      ");
      }
    }
    std::printf(
        "   [groups: legacy %7.1f, codes FP32 %7.1f, codes TC %7.1f, GEMM of "
        "1 channel %5.1f]\n",
        legacy_group, codes_group, tc_group, gemm);
  }

  // A group of one rotated and one unrotated key, each with one centered INT2
  // member of one channel: the launches that store its two keys, in FP32 and
  // on the tensor cores. Legacy is a prologue and a prep launch of both keys;
  // with the rotated key's codes from its prologue the prep launch has the
  // unrotated key alone; with the unrotated key in the prologue too there is
  // no prep launch. Whole groups, the same GEMM launch in each.
  std::printf(
      "\n[RotatedLinearPrefillPrologue] 1 rotated + 1 unrotated key, rows=%d, "
      "us per group (%d launches):\n",
      kRows, kIterations);
  const Bench mixed[] = {{8192, 128}, {2048, 64}};
  for (const Bench& bench : mixed) {
    Rng rng(3950 + bench.input_size);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = bench.input_size;
    pc.x = MakeInput(kRows, bench.input_size, &rng);
    pc.rotations.push_back(MakeRotation(bench.input_size, bench.d, 1, &rng));
    pc.rotations.push_back(MakeRotation(bench.input_size, 0, 0, &rng));
    for (int k = 0; k < 2; ++k) {
      pc.group.keys.emplace_back();
      pc.group.members.push_back(
          MakeMember(k, 2, 1, bench.input_size, true, 0, k, &rng));
    }
    pc.group.outputs.push_back({2, false});
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));
    const auto group = [&]() -> cudaError_t {
      return LaunchPipeline(pc, device, nullptr);
    };
    float microseconds[3] = {};
    const int32_t modes[3] = {kCodesOff, kCodesRotatedOnly, kCodesAlwaysCarry};
    {
      const ScopedTensorCores fp32(0);
      for (int which = 0; which < 3; ++which) {
        const ScopedPrefillCodes scoped(modes[which]);
        ASSERT_NO_FATAL_FAILURE(
            TimeLaunches(group, kIterations, &microseconds[which]));
      }
    }
    std::printf(
        "I=%4d d=%3d m=%2d  legacy (prologue, prep of 2 keys, GEMM) %7.1f  "
        "FP32 + prep %7.1f  %.2fx  FP32 + piggyback %7.1f  %.2fx",
        bench.input_size, bench.d, bench.input_size / bench.d, microseconds[0],
        microseconds[1], microseconds[1] / microseconds[0], microseconds[2],
        microseconds[2] / microseconds[0]);
    const LiteRtNvidiaRotatedLinearPrologueShape shape = {
        kRows,
        bench.input_size,
        bench.d,
        1,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitInteger};
    {
      const ScopedTensorCores on(1);
      if (LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape)) {
        float tc_us[2] = {};
        for (int which = 0; which < 2; ++which) {
          const ScopedPrefillCodes scoped(modes[which + 1]);
          ASSERT_NO_FATAL_FAILURE(
              TimeLaunches(group, kIterations, &tc_us[which]));
        }
        std::printf("  TC + prep %7.1f  %.2fx  TC + piggyback %7.1f  %.2fx",
                    tc_us[0], tc_us[0] / microseconds[0], tc_us[1],
                    tc_us[1] / microseconds[0]);
      }
    }
    std::printf("\n");
  }
}

// A key as the host GEMM reference takes it, from what a codes launch stored
// for it on the device: the integers q - zp, the scales, the sums.
void DownloadKey(const void* d_codes, const void* d_offsets,
                 const void* d_scale, const void* d_sum, int rows,
                 int input_size, HostKey* key) {
  const size_t total = static_cast<size_t>(rows) * input_size;
  std::vector<int8_t> codes(total);
  std::vector<int32_t> offsets(rows);
  key->row_scale.resize(rows);
  key->row_sum.resize(rows);
  ASSERT_EQ(cudaMemcpy(codes.data(), d_codes, total, cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(offsets.data(), d_offsets, rows * sizeof(int32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(key->row_scale.data(), d_scale, rows * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(key->row_sum.data(), d_sum, rows * sizeof(float),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  key->integers.resize(total);
  key->bits.clear();
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < input_size; ++k) {
      key->integers[static_cast<size_t>(r) * input_size + k] =
          static_cast<int32_t>(
              codes[LiteRtNvidiaRotatedLinearCodesOffset(r, k, input_size)]) -
          offsets[r];
    }
  }
}

TEST(RotatedLinearGemmTest, TcPipelineOutputs) {
  SKIP_WITHOUT_DEVICE();
  // The prefill group with its rotated keys on the tensor cores. Given the
  // codes, offsets, scales and sums the tensor-core launch stores for a key,
  // the group's outputs are the host GEMM reference's on them, byte for
  // byte: only the rotation is not the FP32 chains'. Against the group with
  // the FP32 rotation every member's outputs are close: to 1e-3 (FP32) or
  // 1.5e-3 (BF16) of their rms, cosine at least 0.999998.
  struct Dims {
    int input_size;
    int d;
  };
  const Dims dims[] = {{2048, 64}, {4096, 64}, {8192, 128}};
  constexpr int kRows = 256;
  for (const Dims& dim : dims) {
    SCOPED_TRACE(::testing::Message()
                 << "input_size=" << dim.input_size << " d=" << dim.d);
    const LiteRtNvidiaRotatedLinearPrologueShape two_stage = {
        kRows,
        dim.input_size,
        dim.d,
        1,
        kLiteRtNvidiaRotatedLinearQuantMain,
        kLiteRtNvidiaRotatedLinearEmitInteger};
    {
      const ScopedTensorCores on(1);
      if (!LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&two_stage)) {
        GTEST_SKIP() << "The device does not run the tensor-core prologue.";
      }
    }
    Rng rng(4100 + dim.input_size);
    PipelineCase pc;
    pc.group.rows = kRows;
    pc.group.input_size = dim.input_size;
    pc.x = MakeInput(kRows, dim.input_size, &rng);
    // An unrotated key first (the first rotated key's launch stores it), a
    // two-stage key (TC + piggyback), and a second two-stage key (TC alone).
    pc.rotations.push_back(MakeRotation(dim.input_size, 0, 0, &rng));
    pc.rotations.push_back(MakeRotation(dim.input_size, dim.d, 1, &rng));
    pc.rotations.push_back(MakeRotation(dim.input_size, dim.d, 1, &rng));
    // Per key a BF16 output (INT2 centered and plain) and an FP32 output
    // (INT4 and INT8).
    for (int k = 0; k < 3; ++k) {
      pc.group.members.push_back(
          MakeMember(k, 2, 96, dim.input_size, true, 2 * k, 0, &rng));
      pc.group.members.push_back(
          MakeMember(k, 2, 64, dim.input_size, false, 2 * k, 96, &rng));
      pc.group.members.push_back(
          MakeMember(k, 4, 130, dim.input_size, false, 2 * k + 1, 0, &rng));
      pc.group.members.push_back(
          MakeMember(k, 8, 7, dim.input_size, false, 2 * k + 1, 130, &rng));
      pc.group.outputs.push_back({160, false});
      pc.group.outputs.push_back({137, true});
    }
    DevicePipeline device;
    ASSERT_NO_FATAL_FAILURE(UploadPipeline(pc, &device));

    // The keys as the tensor-core launches store them (the unrotated key
    // beside the first rotated key's, as the group has it).
    const size_t total = static_cast<size_t>(kRows) * dim.input_size;
    pc.group.keys.assign(3, HostKey());
    {
      const ScopedTensorCores on(1);
      std::vector<CudaAllocation> buffers;
      LiteRtNvidiaRotatedLinearCodesOutput outputs[3] = {};
      for (int k = 0; k < 3; ++k) {
        buffers.push_back(AllocateCuda(total));
        outputs[k].codes = static_cast<int8_t*>(buffers.back().get());
        buffers.push_back(AllocateCuda(kRows * sizeof(int32_t)));
        outputs[k].row_offset = static_cast<int32_t*>(buffers.back().get());
        buffers.push_back(AllocateCuda(kRows * sizeof(float)));
        outputs[k].row_scale = static_cast<float*>(buffers.back().get());
        buffers.push_back(AllocateCuda(kRows * sizeof(float)));
        outputs[k].row_sum = static_cast<float*>(buffers.back().get());
      }
      for (int k = 1; k < 3; ++k) {
        LiteRtNvidiaRotatedLinearPrologueShape shape = two_stage;
        shape.two_stage = device.keys[k].two_stage;
        ASSERT_TRUE(LiteRtNvidiaRotatedLinearPrologueUsesTensorCores(&shape));
        ASSERT_EQ(LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
                      &shape, device.x.get(), device.keys[k].rot_d,
                      device.keys[k].rot_m, &outputs[k],
                      k == 1 ? &outputs[0] : nullptr,
                      kLiteRtNvidiaRotatedLinearCodesMathAuto, nullptr),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (int k = 0; k < 3; ++k) {
        ASSERT_NO_FATAL_FAILURE(DownloadKey(
            outputs[k].codes, outputs[k].row_offset, outputs[k].row_scale,
            outputs[k].row_sum, kRows, dim.input_size, &pc.group.keys[k]));
      }
    }
    // The unrotated key does not depend on the rotation: it is the host's.
    for (int r = 0; r < kRows; r += 37) {
      const prologue_reference::DynamicInt8 q = [&] {
        std::vector<float> row(dim.input_size);
        for (int k = 0; k < dim.input_size; ++k) {
          row[k] = gemm_reference::Bf16BitsToFloat(
              pc.x[static_cast<size_t>(r) * dim.input_size + k]);
        }
        return prologue_reference::QuantizeDynamicInt8(row.data(),
                                                       dim.input_size);
      }();
      ASSERT_EQ(pc.group.keys[0].row_scale[r], q.scale) << "row " << r;
      ASSERT_EQ(pc.group.keys[0].row_sum[r],
                UnrotatedPrepRowSum(
                    pc.x.data() + static_cast<size_t>(r) * dim.input_size,
                    dim.input_size))
          << "row " << r;
      for (int k = 0; k < dim.input_size; ++k) {
        ASSERT_EQ(
            static_cast<float>(
                pc.group.keys[0]
                    .integers[static_cast<size_t>(r) * dim.input_size + k]),
            q.integers[k])
            << "row " << r << " k " << k;
      }
    }

    Buffers tensor_cores;
    {
      const ScopedTensorCores on(1);
      ASSERT_NO_FATAL_FAILURE(
          RunPipeline(pc, device, device.x.get(), kCodesOn, &tensor_cores));
    }
    ASSERT_NO_FATAL_FAILURE(
        ExpectSameBuffers(pc.group, ExpectedOutputs(pc.group), tensor_cores));

    Buffers fp32;
    {
      const ScopedTensorCores off(0);
      ASSERT_NO_FATAL_FAILURE(
          RunPipeline(pc, device, device.x.get(), kCodesOn, &fp32));
    }
    for (const HostMember& member : pc.group.members) {
      const OutputSpec& output = pc.group.outputs[member.output];
      SCOPED_TRACE(::testing::Message()
                   << "key=" << member.key << " bit_width=" << member.bit_width
                   << " fp32=" << output.fp32);
      const size_t element_bytes = ElementBytes(output);
      double error2 = 0.0;
      double reference2 = 0.0;
      double value2 = 0.0;
      double dot = 0.0;
      size_t differ = 0;
      for (int r = 0; r < kRows; ++r) {
        for (int n = 0; n < member.output_size; ++n) {
          const size_t at =
              (static_cast<size_t>(r) * output.stride + member.offset + n) *
              element_bytes;
          differ +=
              std::memcmp(tensor_cores[member.output].data() + at,
                          fp32[member.output].data() + at, element_bytes) != 0
                  ? 1
                  : 0;
          float value = 0.0f;
          float reference = 0.0f;
          if (output.fp32) {
            std::memcpy(&value, tensor_cores[member.output].data() + at, 4);
            std::memcpy(&reference, fp32[member.output].data() + at, 4);
          } else {
            uint16_t value_bits = 0;
            uint16_t reference_bits = 0;
            std::memcpy(&value_bits, tensor_cores[member.output].data() + at,
                        2);
            std::memcpy(&reference_bits, fp32[member.output].data() + at, 2);
            value = gemm_reference::Bf16BitsToFloat(value_bits);
            reference = gemm_reference::Bf16BitsToFloat(reference_bits);
          }
          ASSERT_TRUE(std::isfinite(value) && std::isfinite(reference));
          const double e = static_cast<double>(value) - reference;
          error2 += e * e;
          reference2 += static_cast<double>(reference) * reference;
          value2 += static_cast<double>(value) * value;
          dot += static_cast<double>(value) * reference;
        }
      }
      ASSERT_GT(reference2, 0.0);
      const double relative_rms = std::sqrt(error2 / reference2);
      const double cosine = dot / std::sqrt(value2 * reference2);
      std::printf(
          "[TcPipelineOutputs] I=%d key=%d INT%d %s: %zu of %d outputs "
          "differ, relative rms %.3e, 1 - cosine %.3e\n",
          dim.input_size, member.key, member.bit_width,
          output.fp32 ? "FP32" : "BF16", differ, kRows * member.output_size,
          relative_rms, 1.0 - cosine);
      if (member.key == 0) {
        // The unrotated key's members are the same bytes.
        EXPECT_EQ(differ, 0u);
      } else {
        EXPECT_LE(relative_rms, output.fp32 ? 1e-3 : 1.5e-3);
        EXPECT_GE(cosine, 0.999998);
      }
    }
  }
}

}  // namespace
