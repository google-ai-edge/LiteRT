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
  device->workspace_bytes = LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytes(
      pc.group.rows, pc.group.input_size,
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
  {
    LiteRtNvidiaRotatedLinearGemmKey bad = key;
    bad.integers = nullptr;
    EXPECT_EQ(launch(bad, member, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = key;
    bad.row_sum = nullptr;  // a centered member reads it
    EXPECT_EQ(launch(bad, member, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
  }
  {
    LiteRtNvidiaRotatedLinearGemmMember bad = member;
    bad.key = 1;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.bit_width = 3;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
    bad = member;
    bad.packed_weights += 1;  // not 16-byte aligned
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
    bad.weight_sums = nullptr;
    EXPECT_EQ(launch(key, bad, 128, 128, workspace.get()),
              cudaErrorInvalidValue);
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
    for (const int output_size : {1, 2, 7, 126, 128, 130}) {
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
  // differ.
  constexpr int kRows = 128;
  constexpr int kInput = 256;
  constexpr int kBatch = kLiteRtNvidiaSubbyteGemvMaxRows;
  const PipelineCase pc = MakePipelineCase(kRows, kInput, 1300);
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
      const int padded = (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) /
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
        if (prefill_bits == decode_bits) continue;
        ++differing;
        if (!member.centered) continue;
        // One BF16 step of rounding, on top of what reordering the row sum's
        // additions can move the centered term by.
        const float a = gemm_reference::Bf16BitsToFloat(prefill_bits);
        const float b = gemm_reference::Bf16BitsToFloat(decode_bits);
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
          "prefill vs decode, centered INT%d of key %d: %lld of %lld "
          "elements differ (by the row sum's order)\n",
          member.bit_width, member.key, static_cast<long long>(differing),
          static_cast<long long>(kRows) * member.output_size);
      EXPECT_EQ(beyond, 0);
    } else {
      EXPECT_EQ(differing, 0) << "of " << kRows * member.output_size;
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
    const int chain_launches = bench.keys + (chain_w8 ? 2 : 5) * bench.members;
    const int group_launches = bench.keys + 2;
    std::printf(
        "%-40s chain %7.1f us (%2d launches)  group %7.1f us (%2d launches: "
        "prologues %6.1f + prep and GEMM %6.1f)  %.2fx\n",
        bench.name, microseconds[0], chain_launches, microseconds[1],
        group_launches, microseconds[2], microseconds[3],
        microseconds[0] / microseconds[1]);
  }
}

}  // namespace
