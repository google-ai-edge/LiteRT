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

// The two launches of a group of odml.rotated_linear composites on a decode
// or verify step, end to end: the tiled rotation
// (LiteRtNvidiaLaunchRotatedLinearRotation: FP32 rotated rows and their
// per-tile ranges) into the quantizing group GEMV
// (LiteRtNvidiaLaunchBf16SubbyteGemvGroup).
//
// A row's result is defined by the row alone: its rotation, its own dynamic
// INT8 range, the exact integer product and the FP32 epilogue. So whatever
// only changes how the work is laid out on the device must leave every bit
// of it in place: the other rows of the step, the outputs a block computes,
// the column tiles of the rotation, whether the range comes from the tiles
// or from a scan of the row, the alignment of the buffers, what the
// workspace held before, how many members share a launch, and a replay of
// the captured launches on other data. The tests hold the kernels to that,
// and the results themselves to the double-precision reference.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_reference.h"

namespace litert::nvidia {
namespace {

namespace ref = rotated_linear_prologue_reference;

// Elements of padding on each side of a member's output row, which no launch
// may write.
constexpr int kPad = 3;
constexpr uint8_t kSentinel = 0xa5;

bool HaveGpu() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }

  bool Allocate(size_t bytes) {
    bytes_ = bytes;
    return cudaMalloc(&ptr_, bytes == 0 ? 1 : bytes) == cudaSuccess;
  }
  bool Upload(const void* host, size_t bytes, size_t offset = 0) const {
    return offset + bytes <= bytes_ &&
           cudaMemcpy(at(offset), host, bytes, cudaMemcpyHostToDevice) ==
               cudaSuccess;
  }
  bool Download(void* host, size_t bytes, size_t offset = 0) const {
    return offset + bytes <= bytes_ &&
           cudaMemcpy(host, at(offset), bytes, cudaMemcpyDeviceToHost) ==
               cudaSuccess;
  }
  void* at(size_t offset) const { return static_cast<uint8_t*>(ptr_) + offset; }
  size_t bytes() const { return bytes_; }

 private:
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

class Lcg {
 public:
  explicit Lcg(uint32_t seed) : state_(seed) {}
  uint32_t NextBits() {
    state_ = state_ * 1664525u + 1013904223u;
    return state_;
  }
  uint8_t NextByte() { return static_cast<uint8_t>(NextBits() >> 24); }
  // Uniform in [-1, 1).
  float NextSigned() {
    const int32_t value = static_cast<int32_t>((NextBits() >> 8) & 0xffffu);
    return static_cast<float>(value - 32768) / 32768.0f;
  }

 private:
  uint32_t state_;
};

// One projection of the group.
struct MemberSpec {
  int bit_width;
  int output_size;
  int centered;
  int output_fp32;
};

// A group and the rows of a step: what a result is a function of.
struct Problem {
  std::string name;
  int rows = 0;
  int input_size = 0;
  // 0: no rotation, the group reads the BF16 rows.
  int d = 0;
  int two_stage = 0;
  std::vector<uint16_t> x;  // BF16 [rows, input_size]
  std::vector<float> rot_d;
  std::vector<float> rot_m;
  std::vector<MemberSpec> members;
  std::vector<std::vector<uint8_t>> weights;
  std::vector<std::vector<float>> scales;
};

std::vector<float> MixingMatrix(int n, uint32_t seed) {
  Lcg rng(seed);
  std::vector<float> matrix(static_cast<size_t>(n) * n);
  const float norm = 1.0f / std::sqrt(static_cast<float>(n));
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      const float skew = r < c ? 0.65f : (r > c ? -0.45f : 0.25f);
      matrix[static_cast<size_t>(r) * n + c] =
          (rng.NextSigned() * 0.5f + skew) * norm;
    }
  }
  return matrix;
}

// Rows of the kinds a quantizer has to get right: with and without a mean,
// of one sign, zero, constant, with outliers that take the range, tiny.
void FillRow(int kind, int input_size, Lcg* rng, uint16_t* row) {
  for (int k = 0; k < input_size; ++k) {
    float value = 0.0f;
    switch (kind % 8) {
      case 0:
        value = 0.8f + 2.5f * rng->NextSigned();
        break;
      case 1:
        value = -0.6f + 1.7f * rng->NextSigned();
        break;
      case 2:
        value = k == 1 ? -0.0f : 0.0f;
        break;
      case 3:
        value = 0.37f;
        break;
      case 4:
        value = -1.505f + 1.495f * rng->NextSigned();
        break;
      case 5:
        value = rng->NextSigned();
        if (k == input_size / 3) value = 97.0f;
        if (k == (2 * input_size) / 3) value = -211.0f;
        break;
      case 6:
        value = 1e-20f * rng->NextSigned();
        break;
      default:
        value = 3.1f + 0.25f * rng->NextSigned();
        break;
    }
    row[k] = ref::FloatToBf16Bits(value);
  }
}

Problem MakeProblem(const std::string& name, int input_size, int d,
                    int two_stage, uint32_t seed) {
  Problem problem;
  problem.name = name;
  problem.rows = kLiteRtNvidiaSubbyteGemvMaxRows;
  problem.input_size = input_size;
  problem.d = d;
  problem.two_stage = two_stage;
  Lcg rng(seed);
  problem.x.resize(static_cast<size_t>(problem.rows) * input_size);
  for (int r = 0; r < problem.rows; ++r) {
    FillRow(r, input_size, &rng,
            problem.x.data() + static_cast<size_t>(r) * input_size);
  }
  if (d > 0) {
    problem.rot_d = MixingMatrix(d, seed + 101u);
    if (two_stage != 0) {
      problem.rot_m = MixingMatrix(input_size / d, seed + 202u);
    }
  }
  // The first member makes the group wide enough for a single row's launch
  // to choose eight outputs to a block by itself on a device of up to 150
  // multiprocessors, as the launches of a model do.
  problem.members = {
      {2, 1100, 1, 0}, {2, 37, 1, 1}, {4, 19, 0, 0},
      {8, 9, 0, 0},    {4, 23, 0, 1}, {2, 16, 0, 0},
  };
  for (const MemberSpec& member : problem.members) {
    std::vector<uint8_t> weights(static_cast<size_t>(member.output_size) *
                                 input_size * member.bit_width / 8);
    for (uint8_t& byte : weights) {
      byte = rng.NextByte();
    }
    problem.weights.push_back(std::move(weights));
    std::vector<float> scales(member.output_size);
    for (float& scale : scales) {
      // Not values a BF16 holds.
      scale = 0.00317f + 0.00211f * std::fabs(rng.NextSigned());
    }
    problem.scales.push_back(std::move(scales));
  }
  return problem;
}

const std::vector<Problem>& Problems() {
  static const std::vector<Problem>* const kProblems = new std::vector<Problem>{
      MakeProblem("two stages, 2048 = 32 x 64", 2048, 64, 1, 7001u),
      MakeProblem("two stages, 4096 = 64 x 64, 256 threads", 4096, 64, 1,
                  7002u),
      MakeProblem("one stage, 1024 in blocks of 32", 1024, 32, 0, 7003u),
      MakeProblem("two stages, 720 = 16 x 45, d not a multiple of 4", 720, 45,
                  1, 7004u),
      MakeProblem("two stages, 8192 = 64 x 128", 8192, 128, 1, 7005u),
      MakeProblem("no rotation, 2048", 2048, 0, 0, 7006u),
      MakeProblem("no rotation, 4096, 256 threads", 4096, 0, 0, 7007u),
  };
  return *kProblems;
}

int MaxTiles(const Problem& problem) {
  return (problem.d % 4) == 0 ? problem.d / 4 : problem.d;
}

int PaddedTiles(int tiles) {
  return (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
         ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);
}

size_t ElementBytes(const MemberSpec& member) {
  return member.output_fp32 != 0 ? sizeof(float) : sizeof(uint16_t);
}

// How a launch is laid out: nothing a result is a function of.
struct Layout {
  // > 0: this many column tiles; 0: the rotation's own choice; < 0: no tile
  // ranges, the group scans the rotated rows.
  int tiles = 0;
  // 1, 2, 4 or 8 outputs to a block of a single row's launch; 0: the group's
  // own choice.
  int outputs_per_block = 0;
  // Bits: 1, x two bytes off (rotated groups only); 2, the rotated rows four
  // bytes off; 4, the tile ranges eight bytes off.
  int misalign = 0;
  // The workspace holds large values of both signs before the launches.
  bool poison = false;
  // Each member this many times in the one group call.
  int replicas = 1;
};

// The weights and factors of a problem on the device.
class DeviceProblem {
 public:
  bool Init(const Problem& problem) {
    weights_.resize(problem.members.size());
    scales_.resize(problem.members.size());
    for (size_t i = 0; i < problem.members.size(); ++i) {
      if (!weights_[i].Allocate(problem.weights[i].size()) ||
          !weights_[i].Upload(problem.weights[i].data(),
                              problem.weights[i].size()) ||
          !scales_[i].Allocate(problem.scales[i].size() * sizeof(float)) ||
          !scales_[i].Upload(problem.scales[i].data(),
                             problem.scales[i].size() * sizeof(float))) {
        return false;
      }
    }
    if (!problem.rot_d.empty() &&
        (!rot_d_.Allocate(problem.rot_d.size() * sizeof(float)) ||
         !rot_d_.Upload(problem.rot_d.data(),
                        problem.rot_d.size() * sizeof(float)))) {
      return false;
    }
    if (!problem.rot_m.empty() &&
        (!rot_m_.Allocate(problem.rot_m.size() * sizeof(float)) ||
         !rot_m_.Upload(problem.rot_m.data(),
                        problem.rot_m.size() * sizeof(float)))) {
      return false;
    }
    return true;
  }
  const uint8_t* weights(size_t i) const {
    return static_cast<const uint8_t*>(weights_[i].at(0));
  }
  const void* scales(size_t i) const { return scales_[i].at(0); }
  const float* rot_d() const { return static_cast<const float*>(rot_d_.at(0)); }
  const float* rot_m() const { return static_cast<const float*>(rot_m_.at(0)); }

 private:
  std::vector<DeviceBuffer> weights_;
  std::vector<DeviceBuffer> scales_;
  DeviceBuffer rot_d_;
  DeviceBuffer rot_m_;
};

// The buffers of one layout of `rows` rows of a problem, and its launches.
class Pipeline {
 public:
  Pipeline(const Problem& problem, const DeviceProblem& device, int rows,
           const Layout& layout)
      : problem_(problem), device_(device), rows_(rows), layout_(layout) {}

  bool Init() {
    const size_t row_floats = static_cast<size_t>(problem_.input_size);
    if (!x_.Allocate(rows_ * row_floats * sizeof(uint16_t) + 16)) {
      return false;
    }
    if (problem_.d > 0) {
      if (!rotated_.Allocate(rows_ * row_floats * sizeof(float) + 16) ||
          !ranges_.Allocate(static_cast<size_t>(rows_) *
                                PaddedTiles(MaxTiles(problem_)) * 2 *
                                sizeof(float) +
                            16)) {
        return false;
      }
    }
    outputs_.resize(problem_.members.size() * layout_.replicas);
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const MemberSpec& member = problem_.members[i % problem_.members.size()];
      if (!outputs_[i].Allocate(static_cast<size_t>(rows_) *
                                (member.output_size + 2 * kPad) *
                                ElementBytes(member))) {
        return false;
      }
    }
    return true;
  }

  // Row t of the step is row `row_indices[t]` of the problem. Also puts the
  // output buffers and the workspace back to their state before a launch.
  bool SetInput(const std::vector<int>& row_indices) {
    if (static_cast<int>(row_indices.size()) != rows_) {
      return false;
    }
    const size_t row_bytes =
        static_cast<size_t>(problem_.input_size) * sizeof(uint16_t);
    for (int t = 0; t < rows_; ++t) {
      if (!x_.Upload(problem_.x.data() + static_cast<size_t>(row_indices[t]) *
                                             problem_.input_size,
                     row_bytes, x_offset() + t * row_bytes)) {
        return false;
      }
    }
    for (DeviceBuffer& output : outputs_) {
      const std::vector<uint8_t> sentinels(output.bytes(), kSentinel);
      if (!output.Upload(sentinels.data(), sentinels.size())) {
        return false;
      }
    }
    if (problem_.d > 0 && layout_.poison) {
      std::vector<float> poison(rotated_.bytes() / sizeof(float));
      for (size_t i = 0; i < poison.size(); ++i) {
        poison[i] = (i & 1) != 0 ? 3.0e30f : -3.0e30f;
      }
      if (!rotated_.Upload(poison.data(), poison.size() * sizeof(float))) {
        return false;
      }
      poison.resize(ranges_.bytes() / sizeof(float));
      for (size_t i = 0; i < poison.size(); ++i) {
        poison[i] = (i & 1) != 0 ? 3.0e30f : -3.0e30f;
      }
      if (!ranges_.Upload(poison.data(), poison.size() * sizeof(float))) {
        return false;
      }
    }
    return true;
  }

  // The rotation and then the group, as a step launches them.
  cudaError_t Launch(cudaStream_t stream) {
    const cudaError_t status = LaunchRotation(stream);
    return status != cudaSuccess ? status : LaunchGroup(stream);
  }

  // Nothing for a group without a rotation.
  cudaError_t LaunchRotation(cudaStream_t stream) {
    if (problem_.d == 0) {
      return cudaSuccess;
    }
    const int tiles = Tiles();
    if (tiles < 0) {
      return cudaErrorInvalidValue;
    }
    const LiteRtNvidiaRotatedLinearRotationShape shape = RotationShape();
    return LiteRtNvidiaLaunchRotatedLinearRotation(
        &shape, x_.at(x_offset()), device_.rot_d(),
        problem_.two_stage != 0 ? device_.rot_m() : nullptr,
        rotated_.at(rotated_offset()), tiles > 0 ? Ranges() : nullptr, tiles,
        stream);
  }

  cudaError_t LaunchGroup(cudaStream_t stream) {
    const bool rotated = problem_.d > 0;
    const int tiles = rotated ? Tiles() : 0;
    if (tiles < 0) {
      return cudaErrorInvalidValue;
    }
    const float* tile_ranges = tiles > 0 ? Ranges() : nullptr;
    std::vector<LiteRtNvidiaSubbyteGemvGroupMember> members(outputs_.size());
    for (size_t i = 0; i < members.size(); ++i) {
      const size_t m = i % problem_.members.size();
      const MemberSpec& spec = problem_.members[m];
      LiteRtNvidiaSubbyteGemvGroupMember& member = members[i];
      member.activation =
          rotated ? rotated_.at(rotated_offset()) : x_.at(x_offset());
      member.tile_ranges = tile_ranges;
      member.num_tiles = tiles;
      member.act_mode = rotated ? kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8
                                : kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8;
      member.packed_weights = device_.weights(m);
      member.scales = device_.scales(m);
      member.output = outputs_[i].at(0);
      member.bit_width = spec.bit_width;
      member.output_size = spec.output_size;
      member.output_stride = spec.output_size + 2 * kPad;
      member.output_offset = kPad;
      member.centered = spec.centered;
      member.output_fp32 = spec.output_fp32;
    }
    LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(layout_.outputs_per_block);
    const cudaError_t status = LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
        members.data(), static_cast<int>(members.size()), rows_,
        problem_.input_size, stream);
    LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(0);
    return status;
  }

  // The bytes [rows, output_size] of each member (of each replica in turn),
  // without the padding, which has to be as SetInput left it.
  bool Collect(std::vector<std::vector<uint8_t>>* results,
               std::string* error) const {
    results->clear();
    for (size_t i = 0; i < outputs_.size(); ++i) {
      const MemberSpec& member = problem_.members[i % problem_.members.size()];
      const size_t element = ElementBytes(member);
      const size_t stride = (member.output_size + 2 * kPad) * element;
      std::vector<uint8_t> raw(outputs_[i].bytes());
      if (!outputs_[i].Download(raw.data(), raw.size())) {
        *error = "download failed";
        return false;
      }
      std::vector<uint8_t> payload(static_cast<size_t>(rows_) *
                                   member.output_size * element);
      for (int t = 0; t < rows_; ++t) {
        const uint8_t* row = raw.data() + t * stride;
        for (size_t b = 0; b < kPad * element; ++b) {
          if (row[b] != kSentinel || row[stride - 1 - b] != kSentinel) {
            *error = "member " + std::to_string(i) + " row " +
                     std::to_string(t) + " wrote outside its columns";
            return false;
          }
        }
        std::memcpy(payload.data() + t * member.output_size * element,
                    row + kPad * element, member.output_size * element);
      }
      results->push_back(std::move(payload));
    }
    return true;
  }

  // Overwrites the padding of every row of ranges, which a rotation has
  // written, with a range the rows do not have. False if the layout has
  // none.
  bool PoisonRangePadding() const {
    const int tiles = problem_.d > 0 ? Tiles() : 0;
    const int padded = PaddedTiles(tiles);
    if (tiles <= 0 || padded == tiles) {
      return false;
    }
    std::vector<float> poison(static_cast<size_t>(padded - tiles) * 2);
    for (size_t i = 0; i < poison.size(); ++i) {
      poison[i] = (i & 1) != 0 ? 3.0e30f : -3.0e30f;
    }
    for (int t = 0; t < rows_; ++t) {
      const size_t offset =
          ((layout_.misalign & 4) != 0 ? 8 : 0) +
          (static_cast<size_t>(t) * padded + tiles) * 2 * sizeof(float);
      if (!ranges_.Upload(poison.data(), poison.size() * sizeof(float),
                          offset)) {
        return false;
      }
    }
    return true;
  }

 private:
  LiteRtNvidiaRotatedLinearRotationShape RotationShape() const {
    return {rows_, problem_.input_size, problem_.d, problem_.two_stage,
            kLiteRtNvidiaRotatedLinearRotationOutFp32};
  }
  // The column tiles of the rotation, whose ranges the group reads; 0 when
  // the group scans the rotated rows; negative for none that can be.
  int Tiles() const {
    if (layout_.tiles < 0) {
      return 0;
    }
    if (layout_.tiles > 0) {
      return std::min(layout_.tiles, MaxTiles(problem_));
    }
    const LiteRtNvidiaRotatedLinearRotationShape shape = RotationShape();
    const int tiles = LiteRtNvidiaRotatedLinearRotationTiles(&shape);
    return tiles > 0 ? tiles : -1;
  }
  float* Ranges() const {
    return static_cast<float*>(ranges_.at((layout_.misalign & 4) != 0 ? 8 : 0));
  }
  size_t x_offset() const {
    return problem_.d > 0 && (layout_.misalign & 1) != 0 ? 2 : 0;
  }
  size_t rotated_offset() const { return (layout_.misalign & 2) != 0 ? 4 : 0; }

  const Problem& problem_;
  const DeviceProblem& device_;
  const int rows_;
  const Layout layout_;
  DeviceBuffer x_;
  DeviceBuffer rotated_;
  DeviceBuffer ranges_;
  std::vector<DeviceBuffer> outputs_;
};

std::vector<int> AllRows(const Problem& problem) {
  std::vector<int> rows(problem.rows);
  for (int r = 0; r < problem.rows; ++r) {
    rows[r] = r;
  }
  return rows;
}

// The results of rows `row_indices` of `problem` in `layout`, or nothing with
// a failure recorded.
std::vector<std::vector<uint8_t>> RunRows(const Problem& problem,
                                          const DeviceProblem& device,
                                          const std::vector<int>& row_indices,
                                          const Layout& layout) {
  std::vector<std::vector<uint8_t>> results;
  Pipeline pipeline(problem, device, static_cast<int>(row_indices.size()),
                    layout);
  if (!pipeline.Init() || !pipeline.SetInput(row_indices)) {
    ADD_FAILURE() << "could not set up the buffers";
    return results;
  }
  const cudaError_t status = pipeline.Launch(/*stream=*/nullptr);
  if (status != cudaSuccess) {
    ADD_FAILURE() << "launch failed: " << cudaGetErrorString(status);
    return results;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    ADD_FAILURE() << "synchronize failed";
    return results;
  }
  std::string error;
  if (!pipeline.Collect(&results, &error)) {
    ADD_FAILURE() << error;
    results.clear();
  }
  return results;
}

double ElementValue(const MemberSpec& member, const uint8_t* bytes) {
  if (member.output_fp32 != 0) {
    float value = 0.0f;
    std::memcpy(&value, bytes, sizeof(value));
    return static_cast<double>(value);
  }
  uint16_t bits = 0;
  std::memcpy(&bits, bytes, sizeof(bits));
  return static_cast<double>(ref::Bf16BitsToFloat(bits));
}

// Whether `got`, the results of the step whose row t is row `row_indices[t]`
// of the problem (of each member `replicas` times), has the bits of
// `expected`, the results of every row of the problem. `why` gets the first
// difference of each member's row.
bool SameBits(const Problem& problem,
              const std::vector<std::vector<uint8_t>>& expected,
              const std::vector<std::vector<uint8_t>>& got,
              const std::vector<int>& row_indices, int replicas,
              std::string* why) {
  if (expected.size() != problem.members.size() ||
      got.size() != problem.members.size() * replicas) {
    *why += "the results are not of every member\n";
    return false;
  }
  bool same = true;
  for (size_t i = 0; i < got.size(); ++i) {
    const size_t m = i % problem.members.size();
    const MemberSpec& member = problem.members[m];
    const size_t element = ElementBytes(member);
    const size_t row_bytes = member.output_size * element;
    if (got[i].size() != row_indices.size() * row_bytes) {
      *why += "the results are not of every row\n";
      return false;
    }
    for (size_t t = 0; t < row_indices.size(); ++t) {
      const uint8_t* got_row = got[i].data() + t * row_bytes;
      const uint8_t* expected_row =
          expected[m].data() + row_indices[t] * row_bytes;
      if (std::memcmp(got_row, expected_row, row_bytes) == 0) {
        continue;
      }
      same = false;
      int differing = 0;
      int first = -1;
      for (int o = 0; o < member.output_size; ++o) {
        if (std::memcmp(got_row + o * element, expected_row + o * element,
                        element) != 0) {
          ++differing;
          if (first < 0) first = o;
        }
      }
      *why +=
          "member " + std::to_string(i) + " (bits " +
          std::to_string(member.bit_width) + ", centered " +
          std::to_string(member.centered) + ", fp32 " +
          std::to_string(member.output_fp32) + ") row " +
          std::to_string(row_indices[t]) + ": " + std::to_string(differing) +
          " of " + std::to_string(member.output_size) +
          " outputs differ, the first at " + std::to_string(first) + ": " +
          std::to_string(ElementValue(member, got_row + first * element)) +
          " for " +
          std::to_string(ElementValue(member, expected_row + first * element)) +
          "\n";
    }
  }
  return same;
}

void ExpectSameBits(const Problem& problem,
                    const std::vector<std::vector<uint8_t>>& expected,
                    const std::vector<std::vector<uint8_t>>& got,
                    const std::vector<int>& row_indices, int replicas = 1) {
  std::string why;
  EXPECT_TRUE(SameBits(problem, expected, got, row_indices, replicas, &why))
      << why;
}

int DecodeWeight(const std::vector<uint8_t>& packed, size_t index, int bits) {
  const int per_byte = 8 / bits;
  const int mask = (1 << bits) - 1;
  const int sign = 1 << (bits - 1);
  const int raw =
      (packed[index / per_byte] >> ((index % per_byte) * bits)) & mask;
  return (raw ^ sign) - sign;
}

// A BF16's unit in the last place at `value`.
double Bf16Ulp(double value) {
  const double magnitude = std::fabs(value);
  if (magnitude < 1e-37) {
    return 1e-37;
  }
  return std::ldexp(1.0,
                    static_cast<int>(std::floor(std::log2(magnitude))) - 7);
}

// A definition other than the composite's, which results that follow the
// composite's must not pass for: the tests' own controls.
struct WrongDefinition {
  // Every channel's scale times this.
  double scale_gain = 1.0;
  // A centered weight without its term.
  bool drop_centered_term = false;
};

// By member, how many results of every row of `problem` are not the
// composite's in double precision, as far as FP32 arithmetic (and for a BF16
// output its rounding) can tell: the row rotated (in the kernel's order,
// which is the definition's up to FP32 rounding), its dynamic INT8 integers
// times the weight codes, the row's scale and the channel's, and for a
// centered weight half the channel's scale times the sum of the rotated row.
// `first` gets the first few.
std::vector<int> CountOffReference(const Problem& problem,
                                   const std::vector<std::vector<uint8_t>>& got,
                                   const WrongDefinition& wrong,
                                   std::string* first) {
  std::vector<int> off(problem.members.size(), 0);
  if (got.size() != problem.members.size()) {
    *first += "the results are not of every member\n";
    return std::vector<int>(problem.members.size(), -1);
  }
  const ref::Shape shape = {problem.rows,    problem.input_size,
                            problem.d,       problem.two_stage,
                            ref::kQuantNone, ref::kEmitDequantized};
  std::vector<int8_t> codes(problem.input_size);
  int reported = 0;
  for (int r = 0; r < problem.rows; ++r) {
    const std::vector<float> rotated = ref::RotateRowInKernelOrder(
        problem.x.data() + static_cast<size_t>(r) * problem.input_size,
        problem.rot_d.empty() ? nullptr : problem.rot_d.data(),
        problem.rot_m.empty() ? nullptr : problem.rot_m.data(), shape);
    const ref::DynamicInt8 quantized =
        ref::QuantizeDynamicInt8(rotated.data(), problem.input_size);
    double row_sum = 0.0;
    double row_abs = 0.0;
    for (const float value : rotated) {
      row_sum += static_cast<double>(value);
      row_abs += std::fabs(static_cast<double>(value));
    }
    for (size_t m = 0; m < problem.members.size(); ++m) {
      const MemberSpec& member = problem.members[m];
      const size_t element = ElementBytes(member);
      for (int o = 0; o < member.output_size; ++o) {
        for (int k = 0; k < problem.input_size; ++k) {
          codes[k] = static_cast<int8_t>(
              DecodeWeight(problem.weights[m],
                           static_cast<size_t>(o) * problem.input_size + k,
                           member.bit_width));
        }
        double sum = 0.0;
        double sum_abs = 0.0;
        for (int k = 0; k < problem.input_size; ++k) {
          const double product =
              static_cast<double>(quantized.integers[k]) * codes[k];
          sum += product;
          sum_abs += std::fabs(product);
        }
        const double channel_scale =
            static_cast<double>(problem.scales[m][o]) * wrong.scale_gain;
        const double scale =
            channel_scale * static_cast<double>(quantized.scale);
        double expected = sum * scale;
        // What FP32 may lose: two roundings of the product, the summation
        // of the row for the centered term, one of the sum of the two.
        double tolerance = std::ldexp(sum_abs * scale, -21) + 1e-37;
        if (member.centered != 0) {
          if (!wrong.drop_centered_term) {
            expected += 0.5 * channel_scale * row_sum;
          }
          tolerance += 0.5 * channel_scale * std::ldexp(row_abs, -17);
        }
        if (member.output_fp32 == 0) {
          tolerance += Bf16Ulp(std::fabs(expected) + tolerance);
        }
        const double value = ElementValue(
            member,
            got[m].data() +
                (static_cast<size_t>(r) * member.output_size + o) * element);
        if (std::fabs(value - expected) <= tolerance) {
          continue;
        }
        ++off[m];
        if (reported++ < 8) {
          *first += "member " + std::to_string(m) + " (bits " +
                    std::to_string(member.bit_width) + ", centered " +
                    std::to_string(member.centered) + ", fp32 " +
                    std::to_string(member.output_fp32) + ") row " +
                    std::to_string(r) + " output " + std::to_string(o) + ": " +
                    std::to_string(value) + " for " + std::to_string(expected) +
                    " within " + std::to_string(tolerance) + "\n";
        }
      }
    }
  }
  return off;
}

// Every row of `problem` in one step, laid out as the launches choose.
std::vector<std::vector<uint8_t>> Whole(const Problem& problem,
                                        const DeviceProblem& device) {
  return RunRows(problem, device, AllRows(problem), Layout());
}

TEST(RotatedLinearGroupParityTest, MatchesTheDoublePrecisionReference) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    std::string first;
    const std::vector<int> off =
        CountOffReference(problem, whole, WrongDefinition(), &first);
    for (size_t m = 0; m < off.size(); ++m) {
      EXPECT_EQ(off[m], 0) << "member " << m << "\n" << first;
    }

    // The controls: the comparison tells the composite from a channel scale
    // one part in 512 off, which is what rounding the scale to BF16 does
    // (in the FP32 outputs, which no BF16 rounding of their own hides), and
    // from a centered weight without its term.
    WrongDefinition gain;
    gain.scale_gain = 1.0 + std::ldexp(1.0, -9);
    std::string ignored;
    const std::vector<int> off_gain =
        CountOffReference(problem, whole, gain, &ignored);
    WrongDefinition uncentered;
    uncentered.drop_centered_term = true;
    const std::vector<int> off_uncentered =
        CountOffReference(problem, whole, uncentered, &ignored);
    for (size_t m = 0; m < problem.members.size(); ++m) {
      const MemberSpec& member = problem.members[m];
      const int quarter = problem.rows * member.output_size / 4;
      if (member.output_fp32 != 0) {
        EXPECT_GT(off_gain[m], quarter) << "member " << m;
      }
      if (member.centered != 0) {
        EXPECT_GT(off_uncentered[m], quarter) << "member " << m;
      } else {
        EXPECT_EQ(off_uncentered[m], 0) << "member " << m;
      }
    }
  }
}

// A decode step computes the row a verify step computes among others.
TEST(RotatedLinearGroupParityTest, ARowAloneHasTheBitsItHasAmongOthers) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    for (int r = 0; r < problem.rows; ++r) {
      SCOPED_TRACE(::testing::Message() << "row " << r << " alone");
      const std::vector<int> rows = {r};
      const auto got = RunRows(problem, device, rows, Layout());
      ASSERT_FALSE(got.empty());
      ExpectSameBits(problem, whole, got, rows);
      // The control: they are not the bits of another row.
      std::string ignored;
      EXPECT_FALSE(SameBits(problem, whole, got, {(r + 1) % problem.rows},
                            /*replicas=*/1, &ignored));
    }
    // Steps of two to seven rows, taken from the end so that every row is
    // at another place of its step than in the whole.
    for (int count = 2; count < problem.rows; ++count) {
      SCOPED_TRACE(::testing::Message() << count << " rows");
      std::vector<int> rows;
      for (int t = 0; t < count; ++t) {
        rows.push_back(problem.rows - 1 - t);
      }
      const auto got = RunRows(problem, device, rows, Layout());
      ASSERT_FALSE(got.empty());
      ExpectSameBits(problem, whole, got, rows);
    }
  }
}

TEST(RotatedLinearGroupParityTest, OutputsPerBlockDoNotChangeTheBits) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    for (const int outputs_per_block : {1, 2, 4, 8}) {
      for (const int r : {0, 5, 7}) {
        SCOPED_TRACE(::testing::Message()
                     << outputs_per_block << " outputs per block, row " << r);
        Layout layout;
        layout.outputs_per_block = outputs_per_block;
        const std::vector<int> rows = {r};
        const auto got = RunRows(problem, device, rows, layout);
        ASSERT_FALSE(got.empty());
        ExpectSameBits(problem, whole, got, rows);
      }
    }
  }
}

TEST(RotatedLinearGroupParityTest, TilesAndTheScanDoNotChangeTheBits) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    if (problem.d == 0) continue;
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    // Counts below, at and above a row of 16 ranges, and the most there are;
    // -1 is the group scanning the rows itself.
    for (const int tiles : {-1, 1, 2, 3, 7, 15, 16, 17, 31, 33, 256}) {
      for (const int count : {1, problem.rows}) {
        SCOPED_TRACE(::testing::Message()
                     << tiles << " tiles, " << count << " rows");
        Layout layout;
        layout.tiles = tiles;
        std::vector<int> rows;
        for (int t = 0; t < count; ++t) {
          rows.push_back(count == 1 ? 5 : t);
        }
        const auto got = RunRows(problem, device, rows, layout);
        ASSERT_FALSE(got.empty());
        ExpectSameBits(problem, whole, got, rows);
      }
    }
  }
}

TEST(RotatedLinearGroupParityTest, UnalignedBuffersDoNotChangeTheBits) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    if (problem.d == 0) continue;
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    for (const int misalign : {1, 2, 4, 7}) {
      for (const int count : {1, problem.rows}) {
        SCOPED_TRACE(::testing::Message()
                     << "misalign " << misalign << ", " << count << " rows");
        Layout layout;
        layout.misalign = misalign;
        std::vector<int> rows;
        for (int t = 0; t < count; ++t) {
          rows.push_back(count == 1 ? 0 : t);
        }
        const auto got = RunRows(problem, device, rows, layout);
        ASSERT_FALSE(got.empty());
        ExpectSameBits(problem, whole, got, rows);
      }
    }
  }
}

// Every range the group reads, the padding of a row of ranges included, is
// one this step's rotation wrote.
TEST(RotatedLinearGroupParityTest, TheWorkspaceBeforeDoesNotChangeTheBits) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    if (problem.d == 0) continue;
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    for (const int tiles : {0, 1, 3, 17}) {
      for (const int count : {1, 3, problem.rows}) {
        SCOPED_TRACE(::testing::Message()
                     << tiles << " tiles, " << count << " rows");
        Layout layout;
        layout.tiles = tiles;
        layout.poison = true;
        std::vector<int> rows;
        for (int t = 0; t < count; ++t) {
          rows.push_back(t);
        }
        const auto got = RunRows(problem, device, rows, layout);
        ASSERT_FALSE(got.empty());
        ExpectSameBits(problem, whole, got, rows);
      }
    }

    // The controls: what the workspace is filled with would show. The group
    // alone, on a workspace no rotation wrote; and the group after the
    // rotation, on ranges whose padding alone was written over since.
    for (const bool padding_only : {false, true}) {
      SCOPED_TRACE(padding_only ? "padding written over" : "no rotation");
      Layout layout;
      layout.tiles = 3;
      layout.poison = true;
      const std::vector<int> rows = AllRows(problem);
      Pipeline pipeline(problem, device, problem.rows, layout);
      ASSERT_TRUE(pipeline.Init());
      ASSERT_TRUE(pipeline.SetInput(rows));
      if (padding_only) {
        ASSERT_EQ(pipeline.LaunchRotation(/*stream=*/nullptr), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_TRUE(pipeline.PoisonRangePadding());
      }
      ASSERT_EQ(pipeline.LaunchGroup(/*stream=*/nullptr), cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<std::vector<uint8_t>> got;
      std::string error;
      ASSERT_TRUE(pipeline.Collect(&got, &error)) << error;
      std::string ignored;
      EXPECT_FALSE(
          SameBits(problem, whole, got, rows, /*replicas=*/1, &ignored));
    }
  }
}

// Eighteen members: launches of eight, eight and two.
TEST(RotatedLinearGroupParityTest, MembersOfLaterLaunchesHaveTheSameBits) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    for (const int count : {1, problem.rows}) {
      SCOPED_TRACE(::testing::Message() << count << " rows");
      Layout layout;
      layout.replicas = 3;
      std::vector<int> rows;
      for (int t = 0; t < count; ++t) {
        rows.push_back(count == 1 ? 7 : t);
      }
      const auto got = RunRows(problem, device, rows, layout);
      ASSERT_FALSE(got.empty());
      ExpectSameBits(problem, whole, got, rows, layout.replicas);
    }
  }
}

// The launches captured in a CUDA graph compute, replayed, the rows that
// are in the buffers then: nothing of the rows they were captured on stays.
TEST(RotatedLinearGroupParityTest, ACapturedGraphReplaysOnOtherRows) {
  if (!HaveGpu()) GTEST_SKIP() << "No CUDA device available.";
  for (const Problem& problem : Problems()) {
    SCOPED_TRACE(problem.name);
    DeviceProblem device;
    ASSERT_TRUE(device.Init(problem));
    const auto whole = Whole(problem, device);
    ASSERT_FALSE(whole.empty());
    for (const int count : {1, problem.rows}) {
      SCOPED_TRACE(::testing::Message() << count << " rows");
      std::vector<int> captured_rows;
      std::vector<int> replayed_rows;
      for (int t = 0; t < count; ++t) {
        // Captured on the zero and the constant row first; replayed on rows
        // with a range of their own.
        captured_rows.push_back((2 + t) % problem.rows);
        replayed_rows.push_back((5 + 3 * t) % problem.rows);
      }
      Pipeline pipeline(problem, device, count, Layout());
      ASSERT_TRUE(pipeline.Init());
      ASSERT_TRUE(pipeline.SetInput(captured_rows));

      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      ASSERT_EQ(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          cudaSuccess);
      const cudaError_t launched = pipeline.Launch(stream);
      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(launched, cudaSuccess) << cudaGetErrorString(launched);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);

      std::string error;
      std::vector<std::vector<uint8_t>> got;
      // Capturing ran nothing.
      ASSERT_TRUE(pipeline.Collect(&got, &error)) << error;
      std::string ignored;
      EXPECT_FALSE(SameBits(problem, whole, got, captured_rows,
                            /*replicas=*/1, &ignored));

      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_TRUE(pipeline.Collect(&got, &error)) << error;
      ExpectSameBits(problem, whole, got, captured_rows);

      for (int replay = 0; replay < 2; ++replay) {
        SCOPED_TRACE(::testing::Message() << "replay " << replay);
        const std::vector<int>& rows =
            replay == 0 ? replayed_rows : captured_rows;
        ASSERT_TRUE(pipeline.SetInput(rows));
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_TRUE(pipeline.Collect(&got, &error)) << error;
        ExpectSameBits(problem, whole, got, rows);
      }

      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

}  // namespace
}  // namespace litert::nvidia
