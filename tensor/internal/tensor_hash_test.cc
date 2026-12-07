/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/internal/tensor_hash.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/statusor.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"

namespace litert::tensor::graph::hash_internal {
namespace {

class FakeLazyRawHashBuffer final : public Buffer {
 public:
  FakeLazyRawHashBuffer(std::vector<std::byte> raw_bytes,
                        bool deterministic_raw_hash, bool materialized)
      : raw_bytes_(std::move(raw_bytes)),
        deterministic_raw_hash_(deterministic_raw_hash),
        materialized_(materialized) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<FakeLazyRawHashBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override { return raw_bytes_.size(); }
  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }
  bool HasDeterministicRawHash() const override {
    return deterministic_raw_hash_;
  }
  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn != nullptr && state != nullptr) {
      mix_fn(state, raw_bytes_.data(), raw_bytes_.size());
    }
  }
  LockedBufferSpan<const std::byte> Lock() override {
    lock_calls_.fetch_add(1, std::memory_order_relaxed);
    materialized_.store(true, std::memory_order_release);
    return {raw_bytes_.data(), [](const std::byte*) {}, raw_bytes_.size()};
  }

  int lock_calls() const { return lock_calls_.load(std::memory_order_relaxed); }

 private:
  std::vector<std::byte> raw_bytes_;
  bool deterministic_raw_hash_ = false;
  std::atomic<bool> materialized_{false};
  std::atomic<int> lock_calls_{0};
};

TEST(TensorHashTest, SampledBytesDistinguishesSmallAndLargeBufferBoundaries) {
  std::vector<std::byte> small_a(4096, std::byte{0x11});
  std::vector<std::byte> small_b = small_a;
  small_b[2047] = std::byte{0x22};

  uint64_t hash_small_a = kFnvOffsetBasis;
  uint64_t hash_small_b = kFnvOffsetBasis;
  FnvMixSampledBytes(&hash_small_a, small_a.data(), small_a.size());
  FnvMixSampledBytes(&hash_small_b, small_b.data(), small_b.size());
  EXPECT_NE(hash_small_a, hash_small_b);

  // `> 4096` bytes switches to head/middle/tail + 32 strided 8-byte samples.
  std::vector<std::byte> large_a(8192, std::byte{0x33});
  std::vector<std::byte> large_head = large_a;
  large_head[0] = std::byte{0x44};
  std::vector<std::byte> large_mid = large_a;
  large_mid[large_mid.size() / 2] = std::byte{0x55};
  std::vector<std::byte> large_tail = large_a;
  large_tail.back() = std::byte{0x66};

  auto hash_vec = [](const std::vector<std::byte>& buf) {
    uint64_t s = kFnvOffsetBasis;
    FnvMixSampledBytes(&s, buf.data(), buf.size());
    return s;
  };
  const uint64_t base_large = hash_vec(large_a);
  EXPECT_EQ(hash_vec(large_a), base_large);
  EXPECT_NE(hash_vec(large_head), base_large);
  EXPECT_NE(hash_vec(large_mid), base_large);
  EXPECT_NE(hash_vec(large_tail), base_large);
}

TEST(TensorHashTest, DeterministicRawHashSkipsLockAndDistinguishesMetadata) {
  auto buf_a = std::make_shared<FakeLazyRawHashBuffer>(
      std::vector<std::byte>{std::byte{1}, std::byte{2}},
      /*deterministic_raw_hash=*/true, /*materialized=*/false);
  auto buf_b = std::make_shared<FakeLazyRawHashBuffer>(
      std::vector<std::byte>{std::byte{1}, std::byte{3}},
      /*deterministic_raw_hash=*/true, /*materialized=*/false);

  TensorInformation info_a;
  info_a.name = "w";
  info_a.type = Type::kI4;
  info_a.shape = {4, 32};
  info_a.buffer = buf_a;
  info_a.quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(4, 0.5f), std::vector<int64_t>{}, /*block_size=*/32,
      /*quantized_dimension=*/0);

  TensorInformation info_b = info_a;
  info_b.buffer = buf_b;

  const uint64_t h_a = ComputeConstantTensorHash(info_a, nullptr, 0);
  const uint64_t h_b = ComputeConstantTensorHash(info_b, nullptr, 0);
  TensorInformation info_renamed = info_a;
  info_renamed.name = "w_other";
  const uint64_t h_renamed =
      ComputeConstantTensorHash(info_renamed, nullptr, 0);
  TensorInformation info_diff_eager_scale = info_a;
  info_diff_eager_scale.quantization = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(4, 0.75f), std::vector<int64_t>{}, /*block_size=*/32,
      /*quantized_dimension=*/0);
  const uint64_t h_diff_eager_scale =
      ComputeConstantTensorHash(info_diff_eager_scale, nullptr, 0);
  EXPECT_NE(h_a, 0u);
  EXPECT_EQ(ComputeConstantTensorHash(info_a, nullptr, 0), h_a);
  EXPECT_NE(h_a, h_b);
  EXPECT_NE(h_a, h_renamed);
  EXPECT_NE(h_a, h_diff_eager_scale);
  EXPECT_EQ(buf_a->lock_calls(), 0);
  EXPECT_EQ(buf_b->lock_calls(), 0);

  // Eager per-channel quantization paired with a deterministic raw-hash buffer
  // must also distinguish modified scales/zero-points.
  TensorInformation pc_a;
  pc_a.name = "w_pc_raw";
  pc_a.type = Type::kI8;
  pc_a.shape = {2, 8};
  pc_a.buffer = buf_a;
  pc_a.quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.25f, 0.5f}, std::vector<int64_t>{0, 0},
      /*quantized_dimension=*/0);
  TensorInformation pc_b = pc_a;
  pc_b.quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.75f, 0.5f}, std::vector<int64_t>{0, 0},
      /*quantized_dimension=*/0);
  EXPECT_NE(ComputeConstantTensorHash(pc_a, nullptr, 0),
            ComputeConstantTensorHash(pc_b, nullptr, 0));
  EXPECT_EQ(buf_a->lock_calls(), 0);
}

TEST(TensorHashTest, HandlesMaterializationAndQuantizationSchemes) {
  auto unmat = std::make_shared<FakeLazyRawHashBuffer>(
      std::vector<std::byte>(16, std::byte{7}),
      /*deterministic_raw_hash=*/false, /*materialized=*/false);

  TensorInformation info;
  info.name = "w_pc";
  info.type = Type::kI8;
  info.shape = {2, 8};
  info.buffer = unmat;
  info.quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.25f, 0.5f}, ZeroPoints::Float({-0.1f, 0.2f}),
      /*quantized_dimension=*/0);

  // Without `HasDeterministicRawHash()`, `HashConstantTensorInfo` locks the
  // buffer when `raw_data == nullptr` and differentiates quantization params.
  uint64_t mat_hash_1 = kFnvOffsetBasis;
  HashConstantTensorInfo(info, nullptr, 0, /*include_name=*/true, &mat_hash_1);
  EXPECT_EQ(unmat->lock_calls(), 1);

  TensorInformation info_diff_scale = info;
  info_diff_scale.quantization = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{0.75f, 0.5f}, ZeroPoints::Float({-0.1f, 0.2f}),
      /*quantized_dimension=*/0);
  uint64_t mat_hash_2 = kFnvOffsetBasis;
  HashConstantTensorInfo(info_diff_scale, nullptr, 0, /*include_name=*/true,
                         &mat_hash_2);
  EXPECT_NE(mat_hash_1, mat_hash_2);
}

TEST(TensorHashTest, LazyBlockwiseQuantizationAndUniformFloatZeroPoints) {
  auto make_lazy_bwq = [](std::atomic<int>* mat_calls, float zp) {
    return BlockwiseQuantization::CreateLazily(
        /*block_size=*/32, /*quantized_dimension=*/0, /*num_blocks=*/4,
        [mat_calls,
         zp]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
          mat_calls->fetch_add(1, std::memory_order_relaxed);
          return {.scales = {0.25f, 0.5f, 0.75f, 1.0f},
                  .float_zero_points = {zp, zp, zp, zp}};
        },
        BlockwiseQuantization::LazyOptions{
            .zero_points =
                BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat,
        });
  };

  // Lazy blockwise quantization paired with a deterministic raw-hash buffer
  // hashes without materializing the quantization or locking the buffer.
  std::atomic<int> raw_mat_calls{0};
  auto det_buf = std::make_shared<FakeLazyRawHashBuffer>(
      std::vector<std::byte>(16, std::byte{3}),
      /*deterministic_raw_hash=*/true, /*materialized=*/false);
  TensorInformation det_info;
  det_info.name = "w_lazy_det";
  det_info.type = Type::kI4;
  det_info.shape = {4, 32};
  det_info.buffer = det_buf;
  det_info.quantization = make_lazy_bwq(&raw_mat_calls, 8.0f);
  EXPECT_NE(ComputeConstantTensorHash(det_info, nullptr, 0), 0u);
  EXPECT_EQ(raw_mat_calls.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(det_buf->lock_calls(), 0);

  // Under `!HasDeterministicRawHash()`, `HashConstantTensorInfo` materializes
  // lazy params and distinguishes uniform float zero points (`8.0f` vs `4.0f`).
  std::atomic<int> non_det_mat_calls{0};
  auto mat_buf = std::make_shared<FakeLazyRawHashBuffer>(
      std::vector<std::byte>(16, std::byte{5}),
      /*deterministic_raw_hash=*/false, /*materialized=*/true);
  TensorInformation non_det_info;
  non_det_info.name = "w_lazy_non_det";
  non_det_info.type = Type::kI4;
  non_det_info.shape = {4, 32};
  non_det_info.buffer = mat_buf;
  non_det_info.quantization = make_lazy_bwq(&non_det_mat_calls, 8.0f);
  uint64_t h_zp8 = kFnvOffsetBasis;
  HashConstantTensorInfo(non_det_info, nullptr, 0, /*include_name=*/true,
                         &h_zp8);
  EXPECT_EQ(non_det_mat_calls.load(std::memory_order_relaxed), 1);

  std::atomic<int> zp4_mat_calls{0};
  TensorInformation zp4_info = non_det_info;
  zp4_info.quantization = make_lazy_bwq(&zp4_mat_calls, 4.0f);
  uint64_t h_zp4 = kFnvOffsetBasis;
  HashConstantTensorInfo(zp4_info, nullptr, 0, /*include_name=*/true, &h_zp4);
  EXPECT_EQ(zp4_mat_calls.load(std::memory_order_relaxed), 1);
  EXPECT_NE(h_zp8, h_zp4);
}

}  // namespace
}  // namespace litert::tensor::graph::hash_internal
