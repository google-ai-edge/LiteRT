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

#include "tensor/examples/gguf/gguf_loader.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ggml.h"  // from @llama_cpp
#include "tensor/arithmetic.h"
#include "tensor/backends/ynnpack/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/runners/ynnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatNear;

struct RawTensorSpec {
  std::string name;
  std::vector<uint64_t> gguf_dims;
  uint32_t type;
  std::vector<uint8_t> payload;
};

template <typename T>
void Append(std::vector<uint8_t>& data, const T& value) {
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&value);
  data.insert(data.end(), bytes, bytes + sizeof(T));
}

void AppendString(std::vector<uint8_t>& data, const std::string& s) {
  const uint64_t len = s.length();
  Append(data, len);
  data.insert(data.end(), s.begin(), s.end());
}

void WriteTestGguf(const std::string& path,
                   absl::Span<const RawTensorSpec> specs) {
  std::vector<uint8_t> data;
  Append(data, static_cast<uint32_t>(0x46554747));  // "GGUF"
  Append(data, static_cast<uint32_t>(3));           // Version 3
  Append(data, static_cast<uint64_t>(specs.size()));
  Append(data, static_cast<uint64_t>(0));  // 0 metadata KVs

  uint64_t offset = 0;
  for (const RawTensorSpec& spec : specs) {
    AppendString(data, spec.name);
    Append(data, static_cast<uint32_t>(spec.gguf_dims.size()));
    for (uint64_t d : spec.gguf_dims) Append(data, d);
    Append(data, spec.type);
    Append(data, offset);
    offset += (spec.payload.size() + 31) & ~static_cast<size_t>(31);
  }

  const size_t alignment = 32;
  const size_t padding = (alignment - (data.size() % alignment)) % alignment;
  data.insert(data.end(), padding, 0);

  for (const RawTensorSpec& spec : specs) {
    data.insert(data.end(), spec.payload.begin(), spec.payload.end());
    const size_t spec_pad =
        (alignment - (spec.payload.size() % alignment)) % alignment;
    data.insert(data.end(), spec_pad, 0);
  }

  FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(std::fwrite(data.data(), 1, data.size(), f), data.size());
  std::fclose(f);
}

std::vector<float> DequantizeI2Tensor(const TensorHandle& tensor) {
  const Shape shape = tensor.GetShape();
  const int rows = shape[0];
  const int cols = shape[1];
  absl::StatusOr<std::reference_wrapper<Buffer>> buf = tensor.GetBuffer();
  ABSL_CHECK_OK(buf.status());
  auto locked = buf->get().Lock();
  const absl::StatusOr<const BlockwiseQuantization&> bq =
      tensor.GetQuantization()->As<BlockwiseQuantization>();
  ABSL_CHECK_OK(bq.status());
  const BlockwiseQuantization& bq_ref = *bq;
  bq_ref.EnsureMaterialized();
  const int blocks_per_row = cols / bq_ref.block_size;
  const absl::Span<const int2_t> packed = locked.As<const int2_t>();
  std::vector<float> out(static_cast<size_t>(rows) * cols);
  ABSL_CHECK_OK(
      bq_ref.zero_points.Visit(bq_ref.scales.size(), [&](auto zp_view) {
        for (int r = 0; r < rows; ++r) {
          for (int b = 0; b < blocks_per_row; ++b) {
            const size_t blk_idx = static_cast<size_t>(r) * blocks_per_row + b;
            const float d = bq_ref.scales[blk_idx];
            const float zp = static_cast<float>(zp_view[blk_idx]);
            for (int j = 0; j < bq_ref.block_size; j += 4) {
              const size_t idx =
                  static_cast<size_t>(r) * cols + b * bq_ref.block_size + j;
              const int2_t p = packed[idx / 4];
              out[idx] = (static_cast<float>(static_cast<int>(p.a)) - zp) * d;
              out[idx + 1] =
                  (static_cast<float>(static_cast<int>(p.b)) - zp) * d;
              out[idx + 2] =
                  (static_cast<float>(static_cast<int>(p.c)) - zp) * d;
              out[idx + 3] =
                  (static_cast<float>(static_cast<int>(p.d)) - zp) * d;
            }
          }
        }
      }));
  return out;
}

std::vector<float> DequantizeI4Tensor(const TensorHandle& tensor) {
  const Shape shape = tensor.GetShape();
  const int rows = shape[0];
  const int cols = shape[1];
  absl::StatusOr<std::reference_wrapper<Buffer>> buf = tensor.GetBuffer();
  ABSL_CHECK_OK(buf.status());
  auto locked = buf->get().Lock();
  const absl::StatusOr<const BlockwiseQuantization&> bq =
      tensor.GetQuantization()->As<BlockwiseQuantization>();
  ABSL_CHECK_OK(bq.status());
  const BlockwiseQuantization& bq_ref = *bq;
  bq_ref.EnsureMaterialized();
  const int blocks_per_row = cols / bq_ref.block_size;
  const absl::Span<const int4_t> packed = locked.As<const int4_t>();
  std::vector<float> out(static_cast<size_t>(rows) * cols);
  ABSL_CHECK_OK(
      bq_ref.zero_points.Visit(bq_ref.scales.size(), [&](auto zp_view) {
        for (int r = 0; r < rows; ++r) {
          for (int b = 0; b < blocks_per_row; ++b) {
            const size_t blk_idx = static_cast<size_t>(r) * blocks_per_row + b;
            const float d = bq_ref.scales[blk_idx];
            const float zp = static_cast<float>(zp_view[blk_idx]);
            for (int j = 0; j < bq_ref.block_size; j += 2) {
              const size_t idx =
                  static_cast<size_t>(r) * cols + b * bq_ref.block_size + j;
              const int4_t p = packed[idx / 2];
              out[idx] = (static_cast<float>(static_cast<int>(p.a)) - zp) * d;
              out[idx + 1] =
                  (static_cast<float>(static_cast<int>(p.b)) - zp) * d;
            }
          }
        }
      }));
  return out;
}

std::vector<float> DequantizeI8Tensor(const TensorHandle& tensor) {
  const Shape shape = tensor.GetShape();
  const int rows = shape[0];
  const int cols = shape[1];
  absl::StatusOr<std::reference_wrapper<Buffer>> buf = tensor.GetBuffer();
  ABSL_CHECK_OK(buf.status());
  auto locked = buf->get().Lock();
  const absl::Span<const int8_t> data = locked.As<const int8_t>();
  std::vector<float> out(static_cast<size_t>(rows) * cols);
  if (auto bq = tensor.GetQuantization()->As<BlockwiseQuantization>();
      bq.ok()) {
    const BlockwiseQuantization& bq_ref = *bq;
    bq_ref.EnsureMaterialized();
    const int blocks_per_row = cols / bq_ref.block_size;
    ABSL_CHECK_OK(
        bq_ref.zero_points.Visit(bq_ref.scales.size(), [&](auto zp_view) {
          for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < blocks_per_row; ++b) {
              const size_t blk_idx =
                  static_cast<size_t>(r) * blocks_per_row + b;
              const float d = bq_ref.scales[blk_idx];
              const float zp = static_cast<float>(zp_view[blk_idx]);
              for (int j = 0; j < bq_ref.block_size; ++j) {
                const size_t idx =
                    static_cast<size_t>(r) * cols + b * bq_ref.block_size + j;
                out[idx] = (static_cast<float>(data[idx]) - zp) * d;
              }
            }
          }
        }));
    return out;
  }
  const absl::StatusOr<PerChannelAffineQuantization> pcq =
      tensor.GetQuantization()->As<PerChannelAffineQuantization>();
  ABSL_CHECK_OK(pcq.status());
  const PerChannelAffineQuantization& pcq_ref = *pcq;
  ABSL_CHECK_OK(pcq_ref.zero_points.Visit(rows, [&](auto zp_view) {
    for (int r = 0; r < rows; ++r) {
      const float s = pcq_ref.scales[r];
      const float zp = static_cast<float>(zp_view[r]);
      for (int c = 0; c < cols; ++c) {
        out[r * cols + c] = (static_cast<float>(data[r * cols + c]) - zp) * s;
      }
    }
  }));
  return out;
}

TEST(GgufLoaderTest, LoadsFloatFormatsAndReversesShape) {
  const std::string path = testing::TempDir() + "/float_formats.gguf";

  std::vector<uint8_t> f32_bytes;
  for (float v : {1.0f, -2.5f, 3.25f, 4.0f}) Append(f32_bytes, v);

  std::vector<uint8_t> f16_bytes;
  for (float v : {0.5f, -1.5f, 2.0f, -0.25f, 4.0f, 8.0f}) {
    Append(f16_bytes, fp16_t(v));
  }

  std::vector<uint8_t> bf16_bytes;
  for (float v : {-3.0f, 0.25f, 6.0f, -0.5f}) {
    Append(bf16_bytes, bf16_t(v));
  }

  WriteTestGguf(path, {
                          {"norm.weight", {4}, kGgmlTypeF32, f32_bytes},
                          // GGUF [3, 2] -> Tensor API [2, 3]
                          {"f16.weight", {3, 2}, kGgmlTypeF16, f16_bytes},
                          {"bf16.weight", {2, 2}, kGgmlTypeBF16, bf16_bytes},
                      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  EXPECT_THAT(loader->GetTensorNames(),
              ElementsAre("norm.weight", "f16.weight", "bf16.weight"));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle norm,
                                  loader->LoadTensor("norm.weight"));
  EXPECT_EQ(norm.GetType(), Type::kFP32);
  EXPECT_EQ(norm.GetShape(), (Shape{4}));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & norm_buf, norm.GetBuffer());
    auto locked = norm_buf.Lock();
    EXPECT_THAT(locked.As<const float>(),
                ElementsAre(1.0f, -2.5f, 3.25f, 4.0f));
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle f16,
                                  loader->LoadTensor("f16.weight"));
  EXPECT_EQ(f16.GetType(), Type::kFP32);
  EXPECT_EQ(f16.GetShape(), (Shape{2, 3}));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & f16_buf, f16.GetBuffer());
    auto locked = f16_buf.Lock();
    EXPECT_THAT(locked.As<const float>(),
                ElementsAre(0.5f, -1.5f, 2.0f, -0.25f, 4.0f, 8.0f));
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle bf16,
                                  loader->LoadTensor("bf16.weight"));
  EXPECT_EQ(bf16.GetType(), Type::kFP32);
  EXPECT_EQ(bf16.GetShape(), (Shape{2, 2}));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & bf16_buf, bf16.GetBuffer());
    auto locked = bf16_buf.Lock();
    EXPECT_THAT(locked.As<const float>(),
                ElementsAre(-3.0f, 0.25f, 6.0f, -0.5f));
  }
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, UnpacksQ4_0Losslessly) {
  const std::string path = testing::TempDir() + "/q4_0.gguf";
  // 2 rows x 32 cols => GGUF dims [32, 2], 2 blocks of 18 bytes.
  std::vector<uint8_t> payload;
  const float d0 = 0.25f;
  const float d1 = 0.5f;
  Append(payload, fp16_t(d0));
  for (int j = 0; j < 16; ++j) {
    const uint8_t low = static_cast<uint8_t>((j - 8) + 8);   // q in [-8..7]
    const uint8_t high = static_cast<uint8_t>((7 - j) + 8);  // q in [-8..7]
    payload.push_back(static_cast<uint8_t>(low | (high << 4)));
  }
  Append(payload, fp16_t(d1));
  for (int j = 0; j < 16; ++j) {
    const uint8_t low = static_cast<uint8_t>((j % 8) + 8);
    const uint8_t high = static_cast<uint8_t>(-(j % 8) + 8);
    payload.push_back(static_cast<uint8_t>(low | (high << 4)));
  }

  WriteTestGguf(path, {{"w_q4_0", {32, 2}, kGgmlTypeQ4_0, payload}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle q4,
                                  loader->LoadTensor("w_q4_0"));
  EXPECT_EQ(q4.GetType(), Type::kI4);
  EXPECT_EQ(q4.GetShape(), (Shape{2, 32}));
  ASSERT_NE(q4.GetQuantization(), nullptr);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization & bq,
      q4.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq.block_size, 32);
  EXPECT_EQ(bq.quantized_dimension, 0);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle fp32_ref,
                                  loader->LoadTensorAsFp32("w_q4_0"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & fp32_ref_buf, fp32_ref.GetBuffer());
  auto locked_ref = fp32_ref_buf.Lock();
  const absl::Span<const float> ref = locked_ref.As<const float>();
  const std::vector<float> deq = DequantizeI4Tensor(q4);
  ASSERT_EQ(deq.size(), ref.size());
  for (size_t i = 0; i < ref.size(); ++i) {
    EXPECT_FLOAT_EQ(deq[i], ref[i]) << "at index " << i;
  }
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, UnpacksNegativeScaleQ4_0PreservingDynamicRange) {
  const std::string path = testing::TempDir() + "/q4_0_neg_scale.gguf";
  // Upstream ggml `quantize_row_q4_0_ref` sets a negative scale `d = max / -8`
  // when `max > -min` so the largest positive value is stored at `q = -8`
  // (`v = -8 * d > 0`). Verify that `UnpackQ4_0Matrix` re-quantizes negative
  // scale blocks with positive scale `d_pos = fp16(max(|min|/8, |max|/7))`
  // instead of clipping `-(-8)` to `7` (which would lose 12.5% dynamic range).
  std::vector<uint8_t> payload;
  const float d_neg = -0.25f;
  Append(payload, fp16_t(d_neg));
  for (int j = 0; j < 16; ++j) {
    // Low nibble j=0 has q = -8 (raw nibble 0), representing -8 * -0.25 = +2.0.
    const uint8_t low = (j == 0) ? 0u : 8u;
    // High nibble j=0 has q = +7 (raw nibble 15), representing 7 * -0.25 =
    // -1.75.
    const uint8_t high = (j == 0) ? 15u : 8u;
    payload.push_back(static_cast<uint8_t>(low | (high << 4)));
  }

  WriteTestGguf(path, {{"w_q4_0_neg", {32, 1}, kGgmlTypeQ4_0, payload}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle q4,
                                  loader->LoadTensor("w_q4_0_neg"));
  EXPECT_EQ(q4.GetType(), Type::kI4);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization & bq,
      q4.GetQuantization()->As<BlockwiseQuantization>());
  ASSERT_EQ(bq.scales.size(), 1u);
  EXPECT_GT(bq.scales[0], 0.0f);

  const std::vector<float> deq = DequantizeI4Tensor(q4);
  ASSERT_EQ(deq.size(), 32u);
  // Dynamic range is preserved: index 0 is ~+2.0 (7 * fp16(2.0 / 7)), NOT
  // clipped to +1.75 (7 * 0.25).
  EXPECT_NEAR(deq[0], 2.0f, 1e-2f);
  EXPECT_GT(deq[0], 1.95f);
  EXPECT_NEAR(deq[16], -1.75f, 0.15f);
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, DecodesKQuantsAndHighBitFormats) {
  const std::string path = testing::TempDir() + "/kquants.gguf";

  // 1. Q8_0: 2 rows x 32 cols (GGUF [32, 2]), 2 blocks of 34 bytes.
  std::vector<uint8_t> q8_0;
  for (int r = 0; r < 2; ++r) {
    Append(q8_0, fp16_t(0.125f * (r + 1)));
    for (int j = 0; j < 32; ++j) {
      q8_0.push_back(static_cast<uint8_t>(static_cast<int8_t>(j - 16)));
    }
  }

  // 2. Q4_K: 1 row x 256 cols (GGUF [256, 1]), 1 super-block of 144 bytes:
  //    d (fp16), dmin (fp16), scales[12], qs[128].
  std::vector<uint8_t> q4_k;
  Append(q4_k, fp16_t(0.25f));  // d
  Append(q4_k, fp16_t(0.0f));   // dmin = 0 -> symmetric around 0..15
  for (int i = 0; i < 12; ++i) q4_k.push_back(1);  // scale=1, min=0
  for (int i = 0; i < 128; ++i) {
    const uint8_t lo = static_cast<uint8_t>(i % 8);
    const uint8_t hi = static_cast<uint8_t>((i + 3) % 8);
    q4_k.push_back(static_cast<uint8_t>(lo | (hi << 4)));
  }

  // 3. Q6_K: 1 row x 256 cols (GGUF [256, 1]), 1 super-block of 210 bytes:
  //    ql[128], qh[64], scales[16], d (fp16).
  std::vector<uint8_t> q6_k(208, 0);
  for (int i = 0; i < 128; ++i) {
    const uint8_t lo = static_cast<uint8_t>((i % 16));
    const uint8_t hi = static_cast<uint8_t>(((i + 5) % 16));
    q6_k[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
  for (int i = 0; i < 64; ++i) q6_k[128 + i] = 0x55;  // qh bits = 1
  for (int i = 0; i < 16; ++i) {
    q6_k[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(2));
  }
  Append(q6_k, fp16_t(0.0625f));

  // 4. IQ4_NL: 1 row x 32 cols (GGUF [32, 1]), 1 block of 18 bytes.
  std::vector<uint8_t> iq4_nl;
  Append(iq4_nl, fp16_t(0.03125f));
  for (int j = 0; j < 16; ++j) {
    iq4_nl.push_back(static_cast<uint8_t>(j | ((15 - j) << 4)));
  }

  WriteTestGguf(path, {
                          {"w_q8_0", {32, 2}, kGgmlTypeQ8_0, q8_0},
                          {"w_q4_k", {256, 1}, kGgmlTypeQ4_K, q4_k},
                          {"w_q6_k", {256, 1}, kGgmlTypeQ6_K, q6_k},
                          {"w_iq4_nl", {32, 1}, kGgmlTypeIQ4_NL, iq4_nl},
                      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));

  // Q8_0 -> Type::kI8 BlockwiseQuantization(32) (lossless)
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q8,
                                  loader->LoadTensor("w_q8_0"));
  EXPECT_EQ(t_q8.GetType(), Type::kI8);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq_q8,
      t_q8.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq_q8.block_size, 32);
  EXPECT_TRUE(bq_q8.zero_points.IsSymmetric());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q8,
                                  loader->LoadTensorAsFp32("w_q8_0"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_q8_buf, ref_q8.GetBuffer());
    auto locked = ref_q8_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_q8);
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]);
    }
  }

  // Q4_K -> Type::kI4 BlockwiseQuantization(32)
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q4k,
                                  loader->LoadTensor("w_q4_k"));
  EXPECT_EQ(t_q4k.GetType(), Type::kI4);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q4k,
                                  loader->LoadTensorAsFp32("w_q4_k"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_q4k_buf, ref_q4k.GetBuffer());
    auto locked = ref_q4k_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI4Tensor(t_q4k);
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]);
    }
  }

  // Q6_K -> Type::kI8 BlockwiseQuantization(32) & GgufRowReader exact match.
  std::shared_ptr<const GgufLoader> shared_loader =
      std::shared_ptr<GgufLoader>(std::move(loader));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q6k,
                                  shared_loader->LoadTensor("w_q6_k"));
  EXPECT_EQ(t_q6k.GetType(), Type::kI8);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq_q6k,
      t_q6k.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq_q6k.block_size, 32);
  EXPECT_EQ(bq_q6k.scales.size(), 8u);
  EXPECT_TRUE(bq_q6k.zero_points.IsSymmetric());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q6k,
                                  shared_loader->LoadTensorAsFp32("w_q6_k"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_q6k_buf, ref_q6k.GetBuffer());
    auto locked = ref_q6k_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_q6k);
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]) << "i=" << i;
    }
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        GgufRowReader row_reader,
        GgufLoader::CreateRowReader(shared_loader, "w_q6_k"));
    ASSERT_TRUE(row_reader.valid());
    EXPECT_EQ(row_reader.rows(), ref_q6k.GetShape()[0]);
    EXPECT_EQ(row_reader.cols(), ref_q6k.GetShape()[1]);
    EXPECT_EQ(row_reader.row_bytes(), q6_k.size());
    std::vector<float> row_out(row_reader.cols());
    for (int r = 0; r < row_reader.rows(); ++r) {
      ASSERT_THAT(row_reader.ReadRow(r, absl::MakeSpan(row_out)), IsOk());
      for (int c = 0; c < row_reader.cols(); ++c) {
        EXPECT_FLOAT_EQ(row_out[c],
                        ref[static_cast<size_t>(r) * row_reader.cols() + c]);
      }
    }
    EXPECT_THAT(row_reader.ReadRow(-1, absl::MakeSpan(row_out)),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(row_reader.ReadRow(row_reader.rows(), absl::MakeSpan(row_out)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // IQ4_NL -> Type::kI4 BlockwiseQuantization(32)
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_iq4,
                                  shared_loader->LoadTensor("w_iq4_nl"));
  EXPECT_EQ(t_iq4.GetType(), Type::kI4);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_iq4,
                                  shared_loader->LoadTensorAsFp32("w_iq4_nl"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_iq4_buf, ref_iq4.GetBuffer());
    auto locked = ref_iq4_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI4Tensor(t_iq4);
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_THAT(deq[i], FloatNear(ref[i], 0.5f));
    }
  }

  std::remove(path.c_str());
}

TEST(GgufLoaderTest, Unpacks3dExpertMatrixAsStacked2d) {
  const std::string path = testing::TempDir() + "/experts_3d.gguf";
  // 2 experts x 2 rows x 32 cols => GGUF dims [32, 2, 2], 4 blocks of 18B.
  std::vector<uint8_t> q4_payload;
  for (int blk = 0; blk < 4; ++blk) {
    const float d = 0.25f * (blk + 1);
    Append(q4_payload, fp16_t(d));
    for (int j = 0; j < 16; ++j) {
      const uint8_t low = static_cast<uint8_t>(((j + blk) % 16));
      const uint8_t high = static_cast<uint8_t>(((15 - j + blk) % 16));
      q4_payload.push_back(static_cast<uint8_t>(low | (high << 4)));
    }
  }

  std::vector<uint8_t> f16_payload;
  for (int i = 0; i < 2 * 2 * 4; ++i) {
    Append(f16_payload, fp16_t(static_cast<float>(i - 8) * 0.5f));
  }

  WriteTestGguf(
      path,
      {
          {"blk.2.ffn_gate_exps.weight", {32, 2, 2}, kGgmlTypeQ4_0, q4_payload},
          {"blk.2.ffn_up_exps.weight", {4, 2, 2}, kGgmlTypeF16, f16_payload},
      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle q4_exps, loader->LoadTensor("blk.2.ffn_gate_exps.weight"));
  EXPECT_EQ(q4_exps.GetType(), Type::kI4);
  EXPECT_EQ(q4_exps.GetShape(), (Shape{4, 32}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle q4_ref,
      loader->LoadTensorAsFp32("blk.2.ffn_gate_exps.weight"));
  EXPECT_EQ(q4_ref.GetShape(), (Shape{2, 2, 32}));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, q4_ref.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI4Tensor(q4_exps);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]);
    }
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle f16_exps, loader->LoadTensor("blk.2.ffn_up_exps.weight"));
  EXPECT_EQ(f16_exps.GetType(), Type::kFP32);
  EXPECT_EQ(f16_exps.GetShape(), (Shape{4, 4}));
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, UnpacksQ8_0NearLosslesslyMultiBlockAndEdgeScales) {
  const std::string path = testing::TempDir() + "/q8_0_edge.gguf";
  const absl::Cleanup remove_file = [&path]() { std::remove(path.c_str()); };
  // 2 rows x 64 cols (GGUF dims [64, 2]) => 4 blocks of 34 bytes:
  //   blk 0: d = +0.125f, qs in [-128, 127] (exact memcpy)
  //   blk 1: d =  0.0f,   non-zero qs (zero-scale block -> all zeros)
  //   blk 2: d = -0.25f,  qs in [-127, 127] (exact sign flip, no -128)
  //   blk 3: d = -0.5f,   qs[0] = -128 (safe positive-scale fallback without
  //          overflowing int8_t)
  std::vector<uint8_t> q8_0;
  const float scales[4] = {0.125f, 0.0f, -0.25f, -0.5f};
  for (int blk = 0; blk < 4; ++blk) {
    Append(q8_0, fp16_t(scales[blk]));
    for (int j = 0; j < 32; ++j) {
      int8_t q = 0;
      if (blk == 0) {
        q = (j == 0) ? int8_t{-128} : static_cast<int8_t>(j * 7 - 100);
      } else if (blk == 1) {
        q = static_cast<int8_t>(j + 1);
      } else if (blk == 2) {
        q = static_cast<int8_t>((j * 9) % 253 - 126);
      } else {
        q = (j == 0) ? int8_t{-128} : static_cast<int8_t>(j * 3 - 48);
      }
      q8_0.push_back(static_cast<uint8_t>(q));
    }
  }

  // Also test 3D MoE expert stack [32, 2, 2] -> [4, 32] in Q8_0.
  std::vector<uint8_t> q8_exps;
  for (int blk = 0; blk < 4; ++blk) {
    Append(q8_exps, fp16_t(0.0625f * static_cast<float>(blk + 1)));
    for (int j = 0; j < 32; ++j) {
      q8_exps.push_back(
          static_cast<uint8_t>(static_cast<int8_t>((j * 5 + blk) % 200 - 100)));
    }
  }

  WriteTestGguf(
      path,
      {
          {"w_q8_edge", {64, 2}, kGgmlTypeQ8_0, q8_0},
          {"blk.0.ffn_down_exps.weight", {32, 2, 2}, kGgmlTypeQ8_0, q8_exps},
      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q8,
                                  loader->LoadTensor("w_q8_edge"));
  EXPECT_EQ(t_q8.GetType(), Type::kI8);
  EXPECT_EQ(t_q8.GetShape(), (Shape{2, 64}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q8,
                                  loader->LoadTensorAsFp32("w_q8_edge"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q8.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_q8);
    ASSERT_EQ(deq.size(), ref.size());
    // Blocks 0, 1, and 2 are 100% bit-exact.
    for (size_t i = 0; i < 3 * 32; ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]) << "i=" << i;
    }
    // Block 3 (`d < 0` with `qs[0] = -128`) preserves +64.0 within 1 INT8 step.
    for (size_t i = 3 * 32; i < 4 * 32; ++i) {
      EXPECT_NEAR(deq[i], ref[i], 0.5f) << "i=" << i;
    }
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle t_exps, loader->LoadTensor("blk.0.ffn_down_exps.weight"));
  EXPECT_EQ(t_exps.GetType(), Type::kI8);
  EXPECT_EQ(t_exps.GetShape(), (Shape{4, 32}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle ref_exps,
      loader->LoadTensorAsFp32("blk.0.ffn_down_exps.weight"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_exps.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_exps);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]);
    }
  }
  std::remove(path.c_str());
}

TEST(GgufLoaderTest,
     UnpacksQ4_1NearLosslesslyWithPositiveNegativeAndZeroScales) {
  const std::string path = testing::TempDir() + "/q4_1_lossless.gguf";
  const absl::Cleanup remove_file = [&path]() { std::remove(path.c_str()); };
  // 2 rows x 64 cols => 4 blocks of 20 bytes (`fp16 d`, `fp16 m`, `qs[16]`):
  //   blk 0: d = +0.3f,  m = +1.7f  (positive non-dyadic affine offset)
  //   blk 1: d = +0.15f, m = -2.35f (negative affine offset)
  //   blk 2: d =  0.0f,  m = -1.25f (constant non-zero block)
  //   blk 3: d = -0.25f, m = +2.0f  (negative scale block)
  std::vector<uint8_t> q4_1;
  const float d_vals[4] = {0.3f, 0.15f, 0.0f, -0.25f};
  const float m_vals[4] = {1.7f, -2.35f, -1.25f, 2.0f};
  for (int blk = 0; blk < 4; ++blk) {
    Append(q4_1, fp16_t(d_vals[blk]));
    Append(q4_1, fp16_t(m_vals[blk]));
    for (int j = 0; j < 16; ++j) {
      const uint8_t low = static_cast<uint8_t>((j * 3 + blk) & 0x0F);
      const uint8_t high = static_cast<uint8_t>((15 - ((j * 5 + blk) & 0x0F)));
      q4_1.push_back(static_cast<uint8_t>(low | (high << 4)));
    }
  }

  WriteTestGguf(path, {{"w_q4_1", {64, 2}, kGgmlTypeQ4_1, q4_1}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q4_1,
                                  loader->LoadTensor("w_q4_1"));
  EXPECT_EQ(t_q4_1.GetType(), Type::kI4);
  EXPECT_EQ(t_q4_1.GetShape(), (Shape{2, 64}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq,
      t_q4_1.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq.block_size, 32);
  EXPECT_FALSE(bq.zero_points.IsSymmetric());
  EXPECT_TRUE(bq.zero_points.Data<float>().ok());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q4_1,
                                  loader->LoadTensorAsFp32("w_q4_1"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q4_1.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI4Tensor(t_q4_1);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_NEAR(deq[i], ref[i], 1e-6f) << "i=" << i;
    }
  }
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, UnpacksQ4_KSuperBlockNearLosslessly) {
  const std::string path = testing::TempDir() + "/q4_k_lossless.gguf";
  const absl::Cleanup remove_file = [&path]() { std::remove(path.c_str()); };
  auto pack_q4k_scales = [](const uint8_t sc[8], const uint8_t m[8],
                            uint8_t out[12]) {
    for (int j = 0; j < 4; ++j) {
      out[j] = static_cast<uint8_t>((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
      out[j + 4] = static_cast<uint8_t>((m[j] & 63) | ((m[j + 4] >> 4) << 6));
      out[j + 8] =
          static_cast<uint8_t>((sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4));
    }
  };

  // 2 rows x 256 cols => 2 super-blocks of 144 bytes, exercising high 2 bits
  // (`sc_j >= 32`, `m_j >= 32`) across both `j < 4` and `j >= 4`, plus a
  // `sc_j == 0 && m_j > 0` constant sub-block.
  const uint8_t sc0[8] = {37, 0, 51, 12, 45, 63, 19, 34};
  const uint8_t m0[8] = {29, 41, 0, 58, 33, 17, 62, 49};
  const uint8_t sc1[8] = {15, 48, 33, 60, 7, 39, 52, 21};
  const uint8_t m1[8] = {44, 11, 55, 3, 47, 36, 9, 63};

  std::vector<uint8_t> q4_k;
  for (int sb = 0; sb < 2; ++sb) {
    Append(q4_k, fp16_t(sb == 0 ? 0.035f : 0.02f));   // d
    Append(q4_k, fp16_t(sb == 0 ? 0.015f : 0.045f));  // dmin
    uint8_t packed_scales[12];
    pack_q4k_scales(sb == 0 ? sc0 : sc1, sb == 0 ? m0 : m1, packed_scales);
    q4_k.insert(q4_k.end(), packed_scales, packed_scales + 12);
    for (int i = 0; i < 128; ++i) {
      const uint8_t low = static_cast<uint8_t>((i * 7 + sb * 3) & 0x0F);
      const uint8_t high = static_cast<uint8_t>((i * 11 + sb * 5 + 1) & 0x0F);
      q4_k.push_back(static_cast<uint8_t>(low | (high << 4)));
    }
  }

  // Also verify 3D MoE expert stack [256, 2, 1] -> [2, 256] in Q4_K.
  WriteTestGguf(
      path,
      {
          {"w_q4_k_full", {256, 2}, kGgmlTypeQ4_K, q4_k},
          {"blk.1.ffn_gate_exps.weight", {256, 1, 2}, kGgmlTypeQ4_K, q4_k},
      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q4k,
                                  loader->LoadTensor("w_q4_k_full"));
  EXPECT_EQ(t_q4k.GetType(), Type::kI4);
  EXPECT_EQ(t_q4k.GetShape(), (Shape{2, 256}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq,
      t_q4k.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq.block_size, 32);
  EXPECT_EQ(bq.scales.size(), 16u);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<float>& fzps,
                                  bq.zero_points.Data<float>());
  EXPECT_EQ(fzps.size(), 16u);
  EXPECT_FALSE(bq.zero_points.IsSymmetric());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q4k,
                                  loader->LoadTensorAsFp32("w_q4_k_full"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q4k.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI4Tensor(t_q4k);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_NEAR(deq[i], ref[i], 2e-6f) << "i=" << i;
    }
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle t_exps, loader->LoadTensor("blk.1.ffn_gate_exps.weight"));
  EXPECT_EQ(t_exps.GetType(), Type::kI4);
  EXPECT_EQ(t_exps.GetShape(), (Shape{2, 256}));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q4k.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI4Tensor(t_exps);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_NEAR(deq[i], ref[i], 2e-6f) << "i=" << i;
    }
  }
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, UnpacksQ5_KSuperBlockLosslessly) {
  const std::string path = testing::TempDir() + "/q5_k_lossless.gguf";
  auto pack_q4k_scales = [](const uint8_t sc[8], const uint8_t m[8],
                            uint8_t out[12]) {
    for (int j = 0; j < 4; ++j) {
      out[j] = static_cast<uint8_t>((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
      out[j + 4] = static_cast<uint8_t>((m[j] & 63) | ((m[j + 4] >> 4) << 6));
      out[j + 8] =
          static_cast<uint8_t>((sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4));
    }
  };

  // 2 rows x 256 cols => 2 super-blocks of 176 bytes (`d`, `dmin`,
  // `scales[12]`, `qh[32]`, `qs[128]`), exercising all 8 `qh` bit planes,
  // 6-bit high scale/min bits, and a `sc_j == 0 && m_j > 0` constant sub-block.
  const uint8_t sc0[8] = {41, 0, 58, 17, 36, 63, 12, 49};
  const uint8_t m0[8] = {25, 39, 0, 52, 44, 19, 61, 33};
  const uint8_t sc1[8] = {22, 53, 35, 62, 9, 47, 57, 28};
  const uint8_t m1[8] = {38, 14, 59, 5, 42, 31, 16, 63};

  std::vector<uint8_t> q5_k;
  for (int sb = 0; sb < 2; ++sb) {
    Append(q5_k, fp16_t(sb == 0 ? 0.025f : 0.0175f));  // d
    Append(q5_k, fp16_t(sb == 0 ? 0.012f : 0.032f));   // dmin
    uint8_t packed_scales[12];
    pack_q4k_scales(sb == 0 ? sc0 : sc1, sb == 0 ? m0 : m1, packed_scales);
    q5_k.insert(q5_k.end(), packed_scales, packed_scales + 12);
    for (int l = 0; l < 32; ++l) {
      q5_k.push_back(static_cast<uint8_t>((l * 73 + sb * 41 + 0x5A) & 0xFF));
    }
    for (int i = 0; i < 128; ++i) {
      const uint8_t low = static_cast<uint8_t>((i * 5 + sb * 7) & 0x0F);
      const uint8_t high = static_cast<uint8_t>((i * 13 + sb * 3 + 2) & 0x0F);
      q5_k.push_back(static_cast<uint8_t>(low | (high << 4)));
    }
  }

  WriteTestGguf(
      path,
      {
          {"w_q5_k_full", {256, 2}, kGgmlTypeQ5_K, q5_k},
          {"blk.0.ffn_down_exps.weight", {256, 1, 2}, kGgmlTypeQ5_K, q5_k},
      });
  absl::Cleanup cleanup = [&] { std::remove(path.c_str()); };

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q5k,
                                  loader->LoadTensor("w_q5_k_full"));
  EXPECT_EQ(t_q5k.GetType(), Type::kI8);
  EXPECT_EQ(t_q5k.GetShape(), (Shape{2, 256}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq,
      t_q5k.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq.block_size, 32);
  EXPECT_EQ(bq.scales.size(), 16u);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<float>& fzps,
                                  bq.zero_points.Data<float>());
  EXPECT_EQ(fzps.size(), 16u);
  EXPECT_FALSE(bq.zero_points.IsSymmetric());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q5k,
                                  loader->LoadTensorAsFp32("w_q5_k_full"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q5k.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_q5k);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_NEAR(deq[i], ref[i], 2e-6f) << "i=" << i;
    }
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle t_exps, loader->LoadTensor("blk.0.ffn_down_exps.weight"));
  EXPECT_EQ(t_exps.GetType(), Type::kI8);
  EXPECT_EQ(t_exps.GetShape(), (Shape{2, 256}));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q5k.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_exps);
    ASSERT_EQ(deq.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_NEAR(deq[i], ref[i], 2e-6f) << "i=" << i;
    }
  }
}

TEST(GgufLoaderTest, Q5_KNegativeZeroAndExtremeScaleFallbacks) {
  const std::string path = testing::TempDir() + "/q5_k_edge_scales.gguf";
  absl::Cleanup cleanup = [&] { std::remove(path.c_str()); };
  auto pack_q4k_scales = [](const uint8_t sc[8], const uint8_t m[8],
                            uint8_t out[12]) {
    for (int j = 0; j < 4; ++j) {
      out[j] = static_cast<uint8_t>((sc[j] & 0x3F) | ((sc[j + 4] >> 4) << 6));
      out[j + 4] = static_cast<uint8_t>((m[j] & 0x3F) | ((m[j + 4] >> 4) << 6));
      out[j + 8] =
          static_cast<uint8_t>((sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4));
    }
  };
  // 3 super-blocks exercising negative `d`, zero `d` / zero sub-block scales,
  // and extreme scale magnitudes that trigger FP16 clamping/re-quantization.
  const float d_vals[3] = {-0.05f, 0.0f, 5000.0f};
  const float dmin_vals[3] = {-0.02f, 0.0f, 1000.0f};
  const uint8_t sc_all[8] = {10, 0, 31, 63, 1, 20, 40, 60};
  const uint8_t m_all[8] = {5, 12, 0, 63, 2, 18, 33, 50};
  std::vector<uint8_t> q5_k;
  for (int sb = 0; sb < 3; ++sb) {
    Append(q5_k, fp16_t(d_vals[sb]));
    Append(q5_k, fp16_t(dmin_vals[sb]));
    uint8_t packed_scales[12];
    pack_q4k_scales(sc_all, m_all, packed_scales);
    q5_k.insert(q5_k.end(), packed_scales, packed_scales + 12);
    for (int l = 0; l < 32; ++l) {
      q5_k.push_back(static_cast<uint8_t>((l * 19 + sb * 7) & 0xFF));
    }
    for (int i = 0; i < 128; ++i) {
      q5_k.push_back(static_cast<uint8_t>((i * 23 + sb * 11) & 0xFF));
    }
  }
  WriteTestGguf(path, {{"w_q5_k_edge", {256, 3}, kGgmlTypeQ5_K, q5_k}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q5k,
                                  loader->LoadTensor("w_q5_k_edge"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q5k,
                                  loader->LoadTensorAsFp32("w_q5_k_edge"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& bq,
      t_q5k.GetQuantization()->As<BlockwiseQuantization>());
  for (float s : bq.scales) {
    EXPECT_TRUE(std::isfinite(s));
    EXPECT_GE(s, 6.103515625e-5f);
    EXPECT_LE(s, 65504.0f);
  }
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q5k.GetBuffer());
  auto locked = ref_buf.Lock();
  const absl::Span<const float> ref = locked.As<const float>();
  const std::vector<float> deq = DequantizeI8Tensor(t_q5k);
  ASSERT_EQ(deq.size(), ref.size());
  // Super-block 0 (negative scale) is lossless; super-block 1 (zero) is
  // exact 0.
  for (size_t i = 0; i < 256; ++i) {
    EXPECT_NEAR(deq[i], ref[i], 2e-5f) << "neg i=" << i;
  }
  for (size_t i = 256; i < 512; ++i) {
    EXPECT_FLOAT_EQ(deq[i], 0.0f) << "zero i=" << i;
  }
  // Super-block 2 (extreme scale) stays finite and bounded.
  for (size_t i = 512; i < 768; ++i) {
    EXPECT_TRUE(std::isfinite(deq[i])) << "extreme i=" << i;
  }
}

TEST(GgufLoaderTest, UnpacksQ6_KSuperBlockToBlockwiseI8) {
  const std::string path = testing::TempDir() + "/q6_k_blockwise.gguf";
  absl::Cleanup cleanup = [&] { std::remove(path.c_str()); };
  // 2 rows x 256 cols => 2 super-blocks of 210 bytes (`ql[128]`, `qh[64]`,
  // `int8_t scales[16]`, `fp16 d`):
  //   - Super-block 0 exercises equal-scale pairs (`sc_a == sc_b`, positive &
  //     negative -> 100% bit-exact), a zero-scale pair (`sc_a == sc_b == 0`),
  //     and mixed-sign / unequal-scale 16-element pairs (`sc_a != sc_b`).
  //   - Super-block 1 exercises distinct positive/negative scales across all 16
  //     sub-blocks.
  const int8_t sc_sb0[16] = {
      5,   5,    // block 0: equal positive -> bit-exact
      -7,  -7,   // block 1: equal negative -> bit-exact
      0,   0,    // block 2: zero scale -> exact zero
      3,   6,    // block 3: unequal positive
      -4,  8,    // block 4: opposite signs
      12,  -3,   // block 5: opposite signs
      9,   11,   // block 6: close positive
      -10, -12,  // block 7: close negative
  };
  const int8_t sc_sb1[16] = {4,  -5, 7, -3, 11, 9,  -8, 6,
                             -2, 10, 3, -9, 14, -7, 5,  -4};

  std::vector<uint8_t> q6_k;
  for (int sb = 0; sb < 2; ++sb) {
    for (int i = 0; i < 128; ++i) {
      const uint8_t lo = static_cast<uint8_t>((i * 7 + sb * 5) & 0x0F);
      const uint8_t hi = static_cast<uint8_t>((i * 11 + sb * 3 + 1) & 0x0F);
      q6_k.push_back(static_cast<uint8_t>(lo | (hi << 4)));
    }
    for (int i = 0; i < 64; ++i) {
      q6_k.push_back(static_cast<uint8_t>((i * 37 + sb * 91 + 0xA3) & 0xFF));
    }
    const int8_t* sc = (sb == 0) ? sc_sb0 : sc_sb1;
    for (int i = 0; i < 16; ++i) {
      q6_k.push_back(static_cast<uint8_t>(sc[i]));
    }
    Append(q6_k, fp16_t(sb == 0 ? 0.03125f : 0.015625f));
  }

  WriteTestGguf(
      path,
      {
          {"w_q6_k_full", {256, 2}, kGgmlTypeQ6_K, q6_k},
          {"blk.2.ffn_down_exps.weight", {256, 1, 2}, kGgmlTypeQ6_K, q6_k},
      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t_q6k,
                                  loader->LoadTensor("w_q6_k_full"));
  EXPECT_EQ(t_q6k.GetType(), Type::kI8);
  EXPECT_EQ(t_q6k.GetShape(), (Shape{2, 256}));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq,
      t_q6k.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq.block_size, 32);
  EXPECT_EQ(bq.scales.size(), 16u);
  EXPECT_TRUE(bq.zero_points.IsSymmetric());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_q6k,
                                  loader->LoadTensorAsFp32("w_q6_k_full"));
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_q6k.GetBuffer());
    auto locked = ref_buf.Lock();
    const absl::Span<const float> ref = locked.As<const float>();
    const std::vector<float> deq = DequantizeI8Tensor(t_q6k);
    ASSERT_EQ(deq.size(), ref.size());
    // Blocks 0, 1, and 2 of row 0 (`sc_a == sc_b`) are 100% bit-exact.
    for (size_t i = 0; i < 3 * 32; ++i) {
      EXPECT_FLOAT_EQ(deq[i], ref[i]) << "i=" << i;
    }
    // Paired unequal-scale blocks re-quantize within <= 0.5 * block_scale.
    for (size_t i = 3 * 32; i < ref.size(); ++i) {
      const float block_scale = bq.scales[i / 32];
      EXPECT_LT(block_scale, 0.10f) << "i=" << i;
      EXPECT_LE(std::abs(deq[i] - ref[i]), 0.5f * block_scale + 1e-4f)
          << "i=" << i << " deq=" << deq[i] << " ref=" << ref[i];
    }
  }

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle t_exps, loader->LoadTensor("blk.2.ffn_down_exps.weight"));
  EXPECT_EQ(t_exps.GetType(), Type::kI8);
  EXPECT_EQ(t_exps.GetShape(), (Shape{2, 256}));
  {
    const std::vector<float> deq_full = DequantizeI8Tensor(t_q6k);
    const std::vector<float> deq_exps = DequantizeI8Tensor(t_exps);
    ASSERT_EQ(deq_exps.size(), deq_full.size());
    for (size_t i = 0; i < deq_full.size(); ++i) {
      EXPECT_FLOAT_EQ(deq_exps[i], deq_full[i]) << "exps i=" << i;
    }
  }
}

TEST(GgufLoaderTest, LazyQuantizedMatricesParityRowReadDirectUnpackAndRelease) {
  const std::string path = testing::TempDir() + "/lazy_matrices.gguf";
  absl::Cleanup cleanup = [&] { std::remove(path.c_str()); };
  // Build Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, and Q8_0 matrices.
  std::vector<uint8_t> q4_0;
  for (int blk = 0; blk < 6; ++blk) {
    const float d = (blk == 2) ? -0.25f : 0.125f * static_cast<float>(blk + 1);
    Append(q4_0, fp16_t(d));
    for (int j = 0; j < 16; ++j) {
      const uint8_t lo = static_cast<uint8_t>((j * 3 + blk) & 0x0F);
      const uint8_t hi = static_cast<uint8_t>((15 - ((j * 5 + blk) & 0x0F)));
      q4_0.push_back(static_cast<uint8_t>(lo | (hi << 4)));
    }
  }

  std::vector<uint8_t> q4_1;
  for (int blk = 0; blk < 4; ++blk) {
    Append(q4_1, fp16_t(0.0625f * static_cast<float>(blk + 1)));  // d
    Append(q4_1, fp16_t(-0.25f + 0.125f * blk));                  // m
    for (int j = 0; j < 16; ++j) {
      const uint8_t lo = static_cast<uint8_t>((j * 5 + blk) & 0x0F);
      const uint8_t hi = static_cast<uint8_t>((j * 7 + blk + 1) & 0x0F);
      q4_1.push_back(static_cast<uint8_t>(lo | (hi << 4)));
    }
  }

  std::vector<uint8_t> q4_k;
  for (int sb = 0; sb < 2; ++sb) {
    Append(q4_k, fp16_t(0.03f + 0.01f * sb));
    Append(q4_k, fp16_t(0.015f));
    for (int j = 0; j < 12; ++j) {
      q4_k.push_back(static_cast<uint8_t>((j * 9 + sb * 7 + 5) & 0x3F));
    }
    for (int i = 0; i < 128; ++i) {
      q4_k.push_back(static_cast<uint8_t>((i * 29 + sb * 13) & 0xFF));
    }
  }

  std::vector<uint8_t> q5_k;
  for (int sb = 0; sb < 2; ++sb) {
    Append(q5_k, fp16_t(0.02f + 0.005f * sb));
    Append(q5_k, fp16_t(0.012f));
    for (int j = 0; j < 12; ++j) {
      q5_k.push_back(static_cast<uint8_t>((j * 11 + sb * 5 + 3) & 0x3F));
    }
    for (int l = 0; l < 32; ++l) {
      q5_k.push_back(static_cast<uint8_t>((l * 53 + sb * 17) & 0xFF));
    }
    for (int i = 0; i < 128; ++i) {
      q5_k.push_back(static_cast<uint8_t>((i * 19 + sb * 7) & 0xFF));
    }
  }

  std::vector<uint8_t> q6_k;
  for (int sb = 0; sb < 2; ++sb) {
    for (int i = 0; i < 128; ++i) {
      q6_k.push_back(static_cast<uint8_t>((i * 7 + sb * 5) & 0xFF));
    }
    for (int i = 0; i < 64; ++i) {
      q6_k.push_back(static_cast<uint8_t>((i * 29 + sb * 13) & 0xFF));
    }
    for (int i = 0; i < 16; ++i) {
      q6_k.push_back(static_cast<uint8_t>(static_cast<int8_t>((i % 9) - 4)));
    }
    Append(q6_k, fp16_t(0.03125f));
  }

  std::vector<uint8_t> q8_0;
  for (int blk = 0; blk < 4; ++blk) {
    Append(q8_0, fp16_t(0.0625f * static_cast<float>(blk + 1)));
    for (int j = 0; j < 32; ++j) {
      q8_0.push_back(static_cast<uint8_t>(static_cast<int8_t>(j * 3 - 48)));
    }
  }

  WriteTestGguf(path, {{"embd_q4_0", {64, 3}, kGgmlTypeQ4_0, q4_0},
                       {"proj_q4_1", {64, 2}, kGgmlTypeQ4_1, q4_1},
                       {"proj_q4_k", {256, 2}, kGgmlTypeQ4_K, q4_k},
                       {"proj_q5_k", {256, 2}, kGgmlTypeQ5_K, q5_k},
                       {"proj_q6_k", {256, 2}, kGgmlTypeQ6_K, q6_k},
                       {"proj_q8_0", {64, 2}, kGgmlTypeQ8_0, q8_0}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> eager_loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy_loader,
                                  GgufLoader::Load(path));
  lazy_loader->SetLazyQuantizedMatrices(true);

  const std::vector<std::pair<absl::string_view, uint64_t>> cases = {
      {"embd_q4_0", q4_0.size() / 3}, {"proj_q4_1", q4_1.size() / 2},
      {"proj_q4_k", q4_k.size() / 2}, {"proj_q5_k", q5_k.size() / 2},
      {"proj_q6_k", q6_k.size() / 2}, {"proj_q8_0", q8_0.size() / 2},
  };
  for (const auto& [name, expected_row_bytes] : cases) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle eager_t,
                                    eager_loader->LoadTensor(name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lazy_t,
                                    lazy_loader->LoadTensor(name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & eager_buf, eager_t.GetBuffer());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, lazy_t.GetBuffer());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const size_t lazy_byte_size,
                                    lazy_buf.ByteSize());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const size_t eager_byte_size,
                                    eager_buf.ByteSize());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& eager_bq,
        eager_t.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_FALSE(lazy_buf.IsMaterialized()) << name;
    EXPECT_TRUE(lazy_buf.HasDeterministicRawHash()) << name;
    EXPECT_EQ(lazy_byte_size, eager_byte_size) << name;

    const int rows = lazy_t.GetShape()[0];
    const int cols = lazy_t.GetShape()[1];
    const size_t nblocks = static_cast<size_t>(rows) * (cols / 32);
    const std::vector<float> eager_deq = (lazy_t.GetType() == Type::kI4)
                                             ? DequantizeI4Tensor(eager_t)
                                             : DequantizeI8Tensor(eager_t);
    const std::vector<float> eager_fzps =
        eager_bq.zero_points.CopyAs<float>(nblocks).value_or(
            std::vector<float>(nblocks, 0.0f));

    auto verify_row_reads = [&](bool expect_materialized) {
      EXPECT_EQ(TryGetGgufSourceRowBytes(eager_buf), std::nullopt) << name;
      if (expect_materialized) {
        EXPECT_EQ(TryGetGgufSourceRowBytes(lazy_buf), std::nullopt) << name;
      } else {
        EXPECT_EQ(TryGetGgufSourceRowBytes(lazy_buf), expected_row_bytes)
            << name;
      }
      for (int r = 0; r < rows; ++r) {
        std::vector<float> row_out(cols, -999.0f);
        ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(r, absl::MakeSpan(row_out)));
        EXPECT_EQ(lazy_buf.IsMaterialized(), expect_materialized) << name;
        for (int c = 0; c < cols; ++c) {
          EXPECT_FLOAT_EQ(row_out[c], eager_deq[r * cols + c])
              << name << " r=" << r << " c=" << c;
        }
      }
    };

    auto verify_direct_unpack = [&](bool expect_materialized) {
      std::vector<std::byte> direct_bytes(lazy_byte_size);
      std::vector<float> direct_scales(nblocks, -1.0f);
      std::vector<float> direct_fzps(nblocks, -999.0f);
      ASSERT_TRUE(lazy_buf.TryUnpackQuantizedInto(absl::MakeSpan(direct_bytes),
                                                  absl::MakeSpan(direct_scales),
                                                  absl::MakeSpan(direct_fzps)));
      EXPECT_EQ(lazy_buf.IsMaterialized(), expect_materialized) << name;
      {
        auto eager_lock = eager_buf.Lock();
        ASSERT_EQ(direct_bytes.size(), eager_lock.size());
        EXPECT_EQ(std::memcmp(direct_bytes.data(), eager_lock.data(),
                              eager_lock.size()),
                  0)
            << name;
      }
      EXPECT_EQ(direct_scales, eager_bq.scales) << name;
      EXPECT_EQ(direct_fzps, eager_fzps) << name;
    };

    // 1. Pre-materialization row reads & direct unpack.
    verify_row_reads(/*expect_materialized=*/false);
    verify_direct_unpack(/*expect_materialized=*/false);

    // 2. Full Lock() materializes bit-identically, and post-materialization
    // row reads & direct unpack match eager.
    const std::vector<float> lazy_deq = (lazy_t.GetType() == Type::kI4)
                                            ? DequantizeI4Tensor(lazy_t)
                                            : DequantizeI8Tensor(lazy_t);
    EXPECT_TRUE(lazy_buf.IsMaterialized()) << name;
    ASSERT_EQ(lazy_deq.size(), eager_deq.size());
    for (size_t i = 0; i < eager_deq.size(); ++i) {
      EXPECT_FLOAT_EQ(lazy_deq[i], eager_deq[i]) << name << " i=" << i;
    }
    verify_row_reads(/*expect_materialized=*/true);
    verify_direct_unpack(/*expect_materialized=*/true);

    // 3. ReleaseMaterializedData drops host pages, and concurrent
    // re-materialization produces identical results across threads.
    lazy_buf.ReleaseMaterializedData();
    EXPECT_FALSE(lazy_buf.IsMaterialized()) << name;
    ParallelFor(
        /*count=*/8, /*min_grain=*/1,
        [&](size_t begin, size_t end) {
          for (size_t t = begin; t < end; ++t) {
            auto l = lazy_buf.Lock();
            ASSERT_EQ(l.size(), eager_byte_size);
            std::vector<float> r0(cols);
            ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(0, absl::MakeSpan(r0)));
            for (int c = 0; c < cols; ++c) {
              EXPECT_FLOAT_EQ(r0[c], eager_deq[c]);
            }
          }
        },
        /*max_threads=*/8);
    EXPECT_TRUE(lazy_buf.IsMaterialized()) << name;
    const std::vector<float> remat_deq = (lazy_t.GetType() == Type::kI4)
                                             ? DequantizeI4Tensor(lazy_t)
                                             : DequantizeI8Tensor(lazy_t);
    for (size_t i = 0; i < eager_deq.size(); ++i) {
      EXPECT_FLOAT_EQ(remat_deq[i], eager_deq[i]) << name << " i=" << i;
    }
  }
}

TEST(GgufLoaderTest, LoadTensorMetadataOnlyMatchesMetadataWithoutBuffer) {
  const std::string path = testing::TempDir() + "/metadata_only.gguf";
  std::vector<uint8_t> q4_payload;
  for (int blk = 0; blk < 2; ++blk) {
    Append(q4_payload, fp16_t(0.5f));
    for (int j = 0; j < 16; ++j) q4_payload.push_back(0x88);
  }
  std::vector<uint8_t> q8_payload;
  for (int blk = 0; blk < 2; ++blk) {
    Append(q8_payload, fp16_t(0.25f));
    for (int j = 0; j < 32; ++j) q8_payload.push_back(0x01);
  }
  std::vector<uint8_t> f32_payload(4 * sizeof(float), 0);

  WriteTestGguf(path, {
                          {"w_q4", {32, 2}, kGgmlTypeQ4_0, q4_payload},
                          {"w_q8", {32, 2}, kGgmlTypeQ8_0, q8_payload},
                          {"norm", {4}, kGgmlTypeF32, f32_payload},
                      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));

  for (absl::string_view name : {"w_q4", "w_q8", "norm"}) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle full,
                                    loader->LoadTensor(name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle meta,
                                    loader->LoadTensorMetadataOnly(name));
    EXPECT_EQ(meta.GetBufferPtr(), nullptr);
    EXPECT_EQ(meta.GetType(), full.GetType());
    EXPECT_EQ(meta.GetShape(), full.GetShape());
    EXPECT_EQ(meta.GetQuantization() != nullptr,
              full.GetQuantization() != nullptr);
  }
  std::remove(path.c_str());
}

TEST(GgufLoaderTest, LoadTensorMetadataOnlyKeepsAffineStubsAsymmetric) {
  const std::string path = testing::TempDir() + "/metadata_only_affine.gguf";
  const absl::Cleanup remove_file = [&path]() { std::remove(path.c_str()); };
  // 2 rows x 64 cols Q4_1 => 4 blocks of 20 bytes (`fp16 d`, `fp16 m`,
  // `qs[16]`) with non-zero affine offsets.
  std::vector<uint8_t> q4_1;
  for (int blk = 0; blk < 4; ++blk) {
    Append(q4_1, fp16_t(0.5f));
    Append(q4_1, fp16_t(-1.0f));
    for (int j = 0; j < 16; ++j) q4_1.push_back(0x5A);
  }
  WriteTestGguf(path, {{"w_q4_1", {64, 2}, kGgmlTypeQ4_1, q4_1}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle meta,
                                  loader->LoadTensorMetadataOnly("w_q4_1"));
  EXPECT_EQ(meta.GetBufferPtr(), nullptr);
  EXPECT_EQ(meta.GetType(), Type::kI4);
  EXPECT_EQ(meta.GetShape(), (Shape{2, 64}));
  ASSERT_NE(meta.GetQuantization(), nullptr);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization bq,
      meta.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(bq.block_size, 32);
  // Warm-cache stubs must stay asymmetric so ML Drift binds the cached `:zp:`
  // tensors instead of compiling a symmetric FC kernel.
  EXPECT_FALSE(bq.zero_points.IsSymmetric());
  EXPECT_TRUE(bq.zero_points.Data<float>().ok());
}

TEST(GgufLoaderTest, LoadTensorMetadataOnlyRejectsTruncatedPayload) {
  const std::string path = testing::TempDir() + "/metadata_only_trunc.gguf";
  const absl::Cleanup remove_file = [&path]() { std::remove(path.c_str()); };
  // The header claims a 4096 x 32 Q4_0 matrix (73728 bytes) but the file only
  // holds 2 blocks of payload.
  std::vector<uint8_t> q4_payload;
  for (int blk = 0; blk < 2; ++blk) {
    Append(q4_payload, fp16_t(0.5f));
    for (int j = 0; j < 16; ++j) q4_payload.push_back(0x88);
  }
  WriteTestGguf(path, {{"w_q4", {32, 4096}, kGgmlTypeQ4_0, q4_payload}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));

  EXPECT_FALSE(loader->LoadTensor("w_q4").ok());
  EXPECT_FALSE(loader->LoadTensorMetadataOnly("w_q4").ok());
}

TEST(GgufLoaderTest,
     NativeSubblockQuantizationUnpacksQ2kQ6kIq4nlIq4xsLosslesslyOnYnnpack) {
  const std::string path = testing::TempDir() + "/native_subblock_ynnpack.gguf";
  const absl::Cleanup cleanup_file = [&] { std::remove(path.c_str()); };

  // 1. Q2_K: 4 rows x 256 cols => 4 super-blocks of 84 bytes (`scales[16]`,
  //    `qs[64]`, `fp16 d`, `fp16 dmin`). Include `sc_lo == 0 && sc_hi > 0`
  //    constant sub-block, `sc_lo == 0 && sc_hi == 0` zero sub-block, and a
  //    negative `d` super-block (`sb == 3`).
  std::vector<uint8_t> q2_k;
  for (int sb = 0; sb < 4; ++sb) {
    for (int is = 0; is < 16; ++is) {
      uint8_t sc_lo = static_cast<uint8_t>(((is * 3 + sb * 5) % 15) + 1);
      uint8_t sc_hi = static_cast<uint8_t>((is * 7 + sb * 2) % 16);
      if (sb == 0 && is == 2) {
        sc_lo = 0;
        sc_hi = 9;
      } else if (sb == 1 && is == 5) {
        sc_lo = 0;
        sc_hi = 0;
      }
      q2_k.push_back(static_cast<uint8_t>(sc_lo | (sc_hi << 4)));
    }
    for (int i = 0; i < 64; ++i) {
      q2_k.push_back(static_cast<uint8_t>((i * 43 + sb * 71 + 0x2D) & 0xFF));
    }
    const float d_val = (sb == 3 ? -1.0f : 1.0f) *
                        (0.03125f + 0.015625f * static_cast<float>(sb));
    Append(q2_k, fp16_t(d_val));
    Append(q2_k, fp16_t(0.0234375f));
  }

  // 2. Q6_K: 4 rows x 256 cols => 4 super-blocks of 210 bytes with unequal &
  //    opposite-sign adjacent 16-element sub-block scales (lossless at
  //    `block_size = 16`).
  std::vector<uint8_t> q6_k;
  for (int sb = 0; sb < 4; ++sb) {
    for (int i = 0; i < 128; ++i) {
      q6_k.push_back(static_cast<uint8_t>((i * 53 + sb * 19 + 0x17) & 0xFF));
    }
    for (int i = 0; i < 64; ++i) {
      q6_k.push_back(static_cast<uint8_t>((i * 37 + sb * 91 + 0xA3) & 0xFF));
    }
    for (int is = 0; is < 16; ++is) {
      int8_t sc = static_cast<int8_t>(((is * 5 + sb * 3) % 21) - 10);
      if (sb == 2 && is == 4) sc = 0;
      q6_k.push_back(static_cast<uint8_t>(sc));
    }
    Append(q6_k, fp16_t(0.015625f * static_cast<float>(sb + 1)));
  }

  // 3. IQ4_NL: 4 rows x 256 cols => 32 blocks of 18 bytes (`fp16 d`, `qs[16]`),
  //    covering positive, negative, and zero `d` across all 16 LUT entries.
  std::vector<uint8_t> iq4_nl;
  for (int blk = 0; blk < 32; ++blk) {
    float d = 0.0078125f * static_cast<float>((blk % 7) + 1);
    if (blk % 5 == 1) d = -d;
    if (blk == 9) d = 0.0f;
    Append(iq4_nl, fp16_t(d));
    for (int j = 0; j < 16; ++j) {
      const uint8_t lo = static_cast<uint8_t>((j + blk) & 0x0F);
      const uint8_t hi = static_cast<uint8_t>((15 - j + blk * 3) & 0x0F);
      iq4_nl.push_back(static_cast<uint8_t>(lo | (hi << 4)));
    }
  }

  // 4. IQ4_XS: 4 rows x 256 cols => 4 super-blocks of 136 bytes (`fp16 d`,
  //    `uint16_t scales_h`, `scales_l[4]`, `qs[128]`), covering negative and
  //    positive 6-bit `(ls - 32)` sub-block scales as well as `ls == 32` (0).
  std::vector<uint8_t> iq4_xs;
  for (int sb = 0; sb < 4; ++sb) {
    const float d = (sb == 2) ? -0.015625f : 0.015625f * (sb + 1);
    Append(iq4_xs, fp16_t(d));
    uint16_t scales_h = 0;
    uint8_t scales_l[4] = {};
    for (int ib = 0; ib < 8; ++ib) {
      uint8_t ls = static_cast<uint8_t>((ib * 9 + sb * 11 + 5) & 0x3F);
      if (sb == 0 && ib == 3) ls = 32;  // exact zero scale
      if ((ib & 1) == 0) {
        scales_l[ib / 2] |= (ls & 0x0F);
      } else {
        scales_l[ib / 2] |= static_cast<uint8_t>((ls & 0x0F) << 4);
      }
      scales_h |= static_cast<uint16_t>(((ls >> 4) & 0x03) << (2 * ib));
    }
    Append(iq4_xs, scales_h);
    iq4_xs.insert(iq4_xs.end(), scales_l, scales_l + 4);
    for (int i = 0; i < 128; ++i) {
      iq4_xs.push_back(static_cast<uint8_t>((i * 29 + sb * 67 + 0x51) & 0xFF));
    }
  }

  // 5. Q3_K: 4 rows x 256 cols => 4 super-blocks of 110 bytes (`hmask[32]`,
  //    `qs[64]`, `scales[12]`, `fp16 d`), covering all 8 `hmask` bit planes,
  //    positive/negative/zero `(sc - 32)` 6-bit sub-block scales, and negative
  //    super-block `d`.
  std::vector<uint8_t> q3_k;
  for (int sb = 0; sb < 4; ++sb) {
    for (int i = 0; i < 32; ++i) {
      q3_k.push_back(static_cast<uint8_t>((i * 59 + sb * 83 + 0x96) & 0xFF));
    }
    for (int i = 0; i < 64; ++i) {
      q3_k.push_back(static_cast<uint8_t>((i * 41 + sb * 23 + 0x3C) & 0xFF));
    }
    uint8_t sc_raw[16];
    for (int is = 0; is < 16; ++is) {
      sc_raw[is] = static_cast<uint8_t>((is * 11 + sb * 7 + 3) & 0x3F);
      if (sb == 1 && is == 6) sc_raw[is] = 32;  // exact zero scale
    }
    uint8_t packed_sc[12] = {};
    for (int k = 0; k < 4; ++k) {
      packed_sc[k] = static_cast<uint8_t>((sc_raw[k] & 0x0F) |
                                          ((sc_raw[8 + k] & 0x0F) << 4));
      packed_sc[4 + k] = static_cast<uint8_t>((sc_raw[4 + k] & 0x0F) |
                                              ((sc_raw[12 + k] & 0x0F) << 4));
      packed_sc[8 + k] =
          static_cast<uint8_t>((((sc_raw[k] >> 4) & 0x03) << 0) |
                               (((sc_raw[4 + k] >> 4) & 0x03) << 2) |
                               (((sc_raw[8 + k] >> 4) & 0x03) << 4) |
                               (((sc_raw[12 + k] >> 4) & 0x03) << 6));
    }
    q3_k.insert(q3_k.end(), packed_sc, packed_sc + 12);
    const float d = (sb == 3) ? -0.0234375f : 0.015625f * (sb + 1);
    Append(q3_k, fp16_t(d));
  }

  // 6. Q5_0: 4 rows x 256 cols => 32 blocks of 22 bytes (`fp16 d`, `qh[4]`,
  //    `qs[16]`), covering positive, negative, and zero `d` and all 32 `qh`
  //    bits.
  std::vector<uint8_t> q5_0;
  for (int blk = 0; blk < 32; ++blk) {
    float d = 0.015625f * static_cast<float>((blk % 6) + 1);
    if (blk % 5 == 2) d = -d;
    if (blk == 11) d = 0.0f;
    Append(q5_0, fp16_t(d));
    const uint32_t qh =
        0xA55A3CC3u ^ (static_cast<uint32_t>(blk) * 0x09131D27u);
    Append(q5_0, qh);
    for (int j = 0; j < 16; ++j) {
      q5_0.push_back(static_cast<uint8_t>((j * 31 + blk * 17 + 0x4B) & 0xFF));
    }
  }

  // 7. Q5_1: 4 rows x 256 cols => 32 blocks of 24 bytes (`fp16 d`, `fp16 m`,
  //    `qh[4]`, `qs[16]`), covering positive/negative `d`, constant block
  //    (`d == 0, m != 0`), and zero block (`d == 0, m == 0`).
  std::vector<uint8_t> q5_1;
  for (int blk = 0; blk < 32; ++blk) {
    float d = 0.015625f * static_cast<float>((blk % 5) + 1);
    float m = -0.25f + 0.03125f * static_cast<float>(blk % 13);
    if (blk % 7 == 3) d = -d;
    if (blk == 5) {
      d = 0.0f;
      m = -0.375f;
    } else if (blk == 14) {
      d = 0.0f;
      m = 0.0f;
    }
    Append(q5_1, fp16_t(d));
    Append(q5_1, fp16_t(m));
    const uint32_t qh =
        0x5AA5C33Cu ^ (static_cast<uint32_t>(blk) * 0x13273B4Fu);
    Append(q5_1, qh);
    for (int j = 0; j < 16; ++j) {
      q5_1.push_back(static_cast<uint8_t>((j * 29 + blk * 19 + 0x6E) & 0xFF));
    }
  }

  WriteTestGguf(path, {{"w_q2_k", {256, 4}, kGgmlTypeQ2_K, q2_k},
                       {"w_q3_k", {256, 4}, kGgmlTypeQ3_K, q3_k},
                       {"w_q5_0", {256, 4}, kGgmlTypeQ5_0, q5_0},
                       {"w_q5_1", {256, 4}, kGgmlTypeQ5_1, q5_1},
                       {"w_q6_k", {256, 4}, kGgmlTypeQ6_K, q6_k},
                       {"w_iq4_nl", {256, 4}, kGgmlTypeIQ4_NL, iq4_nl},
                       {"w_iq4_xs", {256, 4}, kGgmlTypeIQ4_XS, iq4_xs}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> default_lazy,
                                  GgufLoader::Load(path));
  default_lazy->SetLazyQuantizedMatrices(true);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> native_eager,
                                  GgufLoader::Load(path));
  native_eager->SetNativeSubblockQuantization(true);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> native_lazy,
                                  GgufLoader::Load(path));
  native_lazy->SetLazyQuantizedMatrices(true);
  native_lazy->SetNativeSubblockQuantization(true);

  struct ExpectedFormat {
    const char* name;
    Type expected_type;
    int expected_block_size;
    bool expect_fzp;
  };
  const ExpectedFormat kCases[] = {
      {"w_q2_k", Type::kI2, 16, true},    {"w_q3_k", Type::kI4, 16, false},
      {"w_q5_0", Type::kI8, 32, false},   {"w_q5_1", Type::kI8, 32, true},
      {"w_q6_k", Type::kI8, 16, false},   {"w_iq4_nl", Type::kI8, 32, false},
      {"w_iq4_xs", Type::kI8, 32, false},
  };

  using YnnTensor = Tensor<YnnpackMixinTag>;
  std::vector<float> x_data(2 * 256);
  for (size_t i = 0; i < x_data.size(); ++i) {
    x_data[i] = 0.25f * std::sin(0.11f * static_cast<float>(i)) - 0.05f;
  }
  const std::vector<int32_t> tok_ids = {3, 0, 2};

  for (const ExpectedFormat& tc : kCases) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle eager_t,
                                    native_eager->LoadTensor(tc.name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lazy_t,
                                    native_lazy->LoadTensor(tc.name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle def_lazy_t,
                                    default_lazy->LoadTensor(tc.name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_fp32,
                                    native_eager->LoadTensorAsFp32(tc.name));

    EXPECT_EQ(eager_t.GetType(), tc.expected_type) << tc.name;
    EXPECT_EQ(lazy_t.GetType(), tc.expected_type) << tc.name;
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& bq,
        eager_t.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(bq.block_size, tc.expected_block_size) << tc.name;
    EXPECT_EQ(bq.MayHaveFloatZeroPoints(), tc.expect_fzp) << tc.name;

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, lazy_t.GetBuffer());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & def_buf, def_lazy_t.GetBuffer());
    EXPECT_FALSE(lazy_buf.IsMaterialized()) << tc.name;
    EXPECT_TRUE(lazy_buf.HasDeterministicRawHash()) << tc.name;
    // Deterministic weight cache hash must distinguish native vs default mode!
    if (def_buf.HasDeterministicRawHash()) {
      auto mix_fn = [](uint64_t* h, const std::byte* bytes, size_t n) {
        for (size_t k = 0; k < n; ++k) {
          *h = (*h ^ static_cast<uint8_t>(bytes[k])) * 1099511628211ULL;
        }
      };
      uint64_t h_native = 14695981039346656037ULL;
      uint64_t h_default = 14695981039346656037ULL;
      lazy_buf.HashDeterministicContent(mix_fn, &h_native);
      def_buf.HashDeterministicContent(mix_fn, &h_default);
      EXPECT_NE(h_native, h_default) << tc.name;
    }

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_fp32.GetBuffer());
    auto ref_lock = ref_buf.Lock();
    const absl::Span<const float> ref = ref_lock.As<const float>();
    const std::vector<float> eager_deq =
        (tc.expected_type == Type::kI2)
            ? DequantizeI2Tensor(eager_t)
            : (tc.expected_type == Type::kI4 ? DequantizeI4Tensor(eager_t)
                                             : DequantizeI8Tensor(eager_t));
    ASSERT_EQ(eager_deq.size(), ref.size()) << tc.name;
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_NEAR(eager_deq[i], ref[i], 2e-6f) << tc.name << " i=" << i;
    }

    // Verify unmaterialized TryReadRowAsFp32 matches FP32 reference!
    for (int r = 0; r < 4; ++r) {
      std::vector<float> row_out(256, -999.0f);
      ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(r, absl::MakeSpan(row_out)));
      EXPECT_FALSE(lazy_buf.IsMaterialized()) << tc.name;
      for (int c = 0; c < 256; ++c) {
        EXPECT_NEAR(row_out[c], ref[r * 256 + c], 2e-6f)
            << tc.name << " r=" << r << " c=" << c;
      }
    }

    // Verify end-to-end YnnpackRunner Dequantize, EmbeddingLookup &
    // FullyConnected on the lazy native tensor against the FP32 reference!
    YnnTensor x({.type = Type::kFP32, .shape = {2, 256}});
    YnnTensor ids({.type = Type::kI32, .shape = {3}});
    YnnTensor w_native(lazy_t);
    YnnTensor w_fp32(ref_fp32);

    YnnTensor deq_native = Dequantize(w_native);
    YnnTensor emb_native = EmbeddingLookup(ids, w_native);
    YnnTensor emb_ref = EmbeddingLookup(ids, w_fp32);
    YnnTensor fc_native = FullyConnected(x, w_native);
    YnnTensor fc_ref = FullyConnected(x, w_fp32);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        YnnpackRunner runner,
        YnnpackRunner::Create(
            {deq_native, emb_native, emb_ref, fc_native, fc_ref}));
    ASSERT_OK(runner.SetInput(x, x_data));
    ASSERT_OK(runner.SetInput(ids, tok_ids));
    ASSERT_OK(runner.Run());

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> deq_got,
                                    runner.ReadOutputAs<float>(deq_native));
    ASSERT_EQ(deq_got.size(), ref.size());
    for (size_t i = 0; i < deq_got.size(); ++i) {
      EXPECT_NEAR(deq_got.data()[i], ref[i], 2e-6f)
          << tc.name << " deq i=" << i;
    }

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> emb_got,
                                    runner.ReadOutputAs<float>(emb_native));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> emb_exp,
                                    runner.ReadOutputAs<float>(emb_ref));
    ASSERT_EQ(emb_got.size(), emb_exp.size());
    for (size_t i = 0; i < emb_got.size(); ++i) {
      EXPECT_NEAR(emb_got.data()[i], emb_exp.data()[i], 2e-6f)
          << tc.name << " emb i=" << i;
    }

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> fc_got,
                                    runner.ReadOutputAs<float>(fc_native));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> fc_exp,
                                    runner.ReadOutputAs<float>(fc_ref));
    ASSERT_EQ(fc_got.size(), fc_exp.size());
    for (size_t i = 0; i < fc_got.size(); ++i) {
      // YNNPACK `FullyConnected` dynamically quantizes FP32 activations (`qd8`)
      // per row while `fc_ref` runs in FP32 (`K = 256`).
      const float tol = std::max(0.15f, 0.02f * std::abs(fc_exp.data()[i]));
      EXPECT_NEAR(fc_got.data()[i], fc_exp.data()[i], tol)
          << tc.name << " fc i=" << i;
    }

    // Verify post-materialization `TryReadRowAsFp32`, `TryUnpackQuantizedInto`,
    // and `ReleaseMaterializedData()`.
    EXPECT_TRUE(lazy_buf.IsMaterialized()) << tc.name;
    std::vector<float> post_row(256, -999.0f);
    ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(3, absl::MakeSpan(post_row)));
    for (int c = 0; c < 256; ++c) {
      EXPECT_NEAR(post_row[c], ref[3 * 256 + c], 2e-6f)
          << tc.name << " post-mat c=" << c;
    }
    const size_t expected_bytes =
        BufferSize(tc.expected_type, static_cast<size_t>(4 * 256));
    const size_t expected_blocks =
        static_cast<size_t>(4 * (256 / tc.expected_block_size));
    std::vector<std::byte> direct_bytes(expected_bytes);
    std::vector<float> direct_scales(expected_blocks);
    std::vector<float> direct_zps(tc.expect_fzp ? expected_blocks : 0);
    ASSERT_TRUE(lazy_buf.TryUnpackQuantizedInto(
        absl::MakeSpan(direct_bytes), absl::MakeSpan(direct_scales),
        tc.expect_fzp ? absl::MakeSpan(direct_zps) : absl::Span<float>()));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & eager_buf, eager_t.GetBuffer());
    auto eager_lock = eager_buf.Lock();
    const absl::Span<const std::byte> eager_bytes =
        eager_lock.As<const std::byte>();
    EXPECT_EQ(absl::MakeConstSpan(direct_bytes), eager_bytes) << tc.name;
    EXPECT_EQ(direct_scales, bq.scales) << tc.name;
    if (tc.expect_fzp) {
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<float>& eager_zps,
                                      bq.zero_points.Data<float>());
      EXPECT_EQ(direct_zps, eager_zps) << tc.name;
    }
    lazy_buf.ReleaseMaterializedData();
    EXPECT_FALSE(lazy_buf.IsMaterialized()) << tc.name;
  }
}

TEST(GgufLoaderTest, LoadsMultiShardGgufAndRowReaderAcrossShards) {
  const std::string base =
      ::testing::TempDir() + "/multi_shard_gguf_test";
  const std::string shard1 = base + "-00001-of-00002.gguf";
  const std::string shard2 = base + "-00002-of-00002.gguf";
  absl::Cleanup remove_shards = [&] {
    std::remove(shard1.c_str());
    std::remove(shard2.c_str());
  };

  // Write shard 1 with split metadata + a 16-entry uint64 array (verifying
  // exact retrieval beyond FormatMetadataValue's 10-element truncation) + one
  // F32 weight tensor.
  {
    std::vector<float> w1(64);
    for (int i = 0; i < 64; ++i) w1[i] = 0.25f * static_cast<float>(i - 32);
    std::vector<uint8_t> w1_bytes;
    w1_bytes.reserve(w1.size() * sizeof(float));
    for (float v : w1) Append(w1_bytes, v);

    std::vector<uint8_t> data;
    Append(data, static_cast<uint32_t>(0x46554747));
    Append(data, static_cast<uint32_t>(3));
    Append(data, static_cast<uint64_t>(1));  // 1 tensor
    Append(data, static_cast<uint64_t>(3));  // 3 metadata KVs
    // KV 1: split.no = 0 (u32 = 4)
    AppendString(data, "split.no");
    Append(data, static_cast<uint32_t>(4));
    Append(data, static_cast<uint32_t>(0));
    // KV 2: split.count = 2 (u32 = 4)
    AppendString(data, "split.count");
    Append(data, static_cast<uint32_t>(4));
    Append(data, static_cast<uint32_t>(2));
    // KV 3: test.offsets (array=9 of uint64=10, length 16)
    AppendString(data, "test.offsets");
    Append(data, static_cast<uint32_t>(9));
    Append(data, static_cast<uint32_t>(10));
    Append(data, static_cast<uint64_t>(16));
    for (uint64_t i = 0; i < 16; ++i) Append(data, i * 1000u);

    AppendString(data, "blk.0.attn_q.weight");
    Append(data, static_cast<uint32_t>(2));
    Append(data, static_cast<uint64_t>(32));
    Append(data, static_cast<uint64_t>(2));
    Append(data, static_cast<uint32_t>(kGgmlTypeF32));
    Append(data, static_cast<uint64_t>(0));

    const size_t pad = (32 - (data.size() % 32)) % 32;
    data.insert(data.end(), pad, 0);
    data.insert(data.end(), w1_bytes.begin(), w1_bytes.end());
    FILE* f = std::fopen(shard1.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    ASSERT_EQ(std::fwrite(data.data(), 1, data.size(), f), data.size());
    std::fclose(f);
  }

  // Write shard 2 with host-only `per_layer_token_embd.weight` ([32, 4] GGML).
  std::vector<float> ple_ref(4 * 32);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 32; ++c) {
      ple_ref[r * 32 + c] = static_cast<float>(r * 100 + c) * 0.01f;
    }
  }
  std::vector<uint8_t> ple_bytes;
  ple_bytes.reserve(ple_ref.size() * sizeof(float));
  for (float v : ple_ref) Append(ple_bytes, v);
  WriteTestGguf(shard2, {RawTensorSpec{
                            .name = "per_layer_token_embd.weight",
                            .gguf_dims = {32, 4},
                            .type = kGgmlTypeF32,
                            .payload = ple_bytes,
                        }});

  // Opening either shard 1 or shard 2 discovers both shards and reads metadata
  // from shard 1.
  for (const std::string& entry_path : {shard1, shard2}) {
    SCOPED_TRACE(entry_path);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> unique_loader,
                                    GgufLoader::Load(entry_path));
    std::shared_ptr<const GgufLoader> loader = std::move(unique_loader);
    EXPECT_EQ(loader->GetShardCount(), 2u);
    EXPECT_THAT(loader->GetTensorNames(),
                ElementsAre("blk.0.attn_q.weight",
                            "per_layer_token_embd.weight"));

    const std::optional<std::vector<int64_t>> offsets =
        loader->parser().GetMetadataInt64Array("test.offsets");
    ASSERT_TRUE(offsets.has_value());
    ASSERT_EQ(offsets->size(), 16u);
    EXPECT_EQ((*offsets)[15], 15000);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t1,
                                    loader->LoadTensor("blk.0.attn_q.weight"));
    EXPECT_EQ(t1.GetShape(), (Shape{2, 32}));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle t2_meta,
        loader->LoadTensorMetadataOnly("per_layer_token_embd.weight"));
    EXPECT_EQ(t2_meta.GetShape(), (Shape{4, 32}));

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        GgufRowReader reader,
        GgufLoader::CreateRowReader(loader, "per_layer_token_embd.weight"));
    loader->AdviseRandom("per_layer_token_embd.weight");
    EXPECT_EQ(reader.rows(), 4);
    EXPECT_EQ(reader.cols(), 32);
    std::vector<float> row2(32, 0.0f);
    ASSERT_OK(reader.ReadRow(2, absl::MakeSpan(row2)));
    for (int c = 0; c < 32; ++c) {
      EXPECT_FLOAT_EQ(row2[c], ple_ref[2 * 32 + c]);
    }
  }

  // Removing shard 2 must fail loudly because shard 1 declares split.count = 2.
  std::remove(shard2.c_str());
  EXPECT_THAT(GgufLoader::Load(shard1), StatusIs(absl::StatusCode::kNotFound));
}

// Split shards without `split.count`: opening a non-primary shard requires the
// primary shard, and a tensor may live in only one shard.
TEST(GgufLoaderTest, MultiShardRejectsMissingPrimaryAndDuplicateTensors) {
  const std::string base = ::testing::TempDir() + "/multi_shard_errors_test";
  const std::string shard1 = base + "-00001-of-00002.gguf";
  const std::string shard2 = base + "-00002-of-00002.gguf";
  absl::Cleanup remove_shards = [&] {
    std::remove(shard1.c_str());
    std::remove(shard2.c_str());
  };
  std::vector<uint8_t> payload;
  for (int i = 0; i < 32; ++i) Append(payload, static_cast<float>(i));
  const RawTensorSpec tensor{
      .name = "blk.0.attn_q.weight",
      .gguf_dims = {32, 1},
      .type = kGgmlTypeF32,
      .payload = payload,
  };

  WriteTestGguf(shard2, {tensor});
  EXPECT_THAT(GgufLoader::Load(shard2), StatusIs(absl::StatusCode::kNotFound));

  WriteTestGguf(shard1, {tensor});
  EXPECT_THAT(GgufLoader::Load(shard1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GgufLoaderTest, LowBitBlockSize64And128TranscodeAndLazyMetadata) {
  const std::string path =
      ::testing::TempDir() + "/low_bit_block_sizes.gguf";
  absl::Cleanup remove_file = [&] { std::remove(path.c_str()); };
  // Build a deterministic IQ4_XS tensor: 4 rows x 256 cols (4 super-blocks,
  // 136 bytes each: fp16 d, uint16 scales_h, uint8 scales_l[4], uint8 qs[128]).
  std::vector<uint8_t> iq4_xs;
  for (int sb = 0; sb < 4; ++sb) {
    const float d = 0.015625f * static_cast<float>(sb + 1);
    Append(iq4_xs, fp16_t(d));
    const uint16_t scales_h = static_cast<uint16_t>(0x5A3Cu ^ (sb * 0x1111u));
    Append(iq4_xs, scales_h);
    for (int i = 0; i < 4; ++i) {
      iq4_xs.push_back(static_cast<uint8_t>((i * 37 + sb * 19 + 0x25) & 0xFF));
    }
    for (int j = 0; j < 128; ++j) {
      iq4_xs.push_back(static_cast<uint8_t>((j * 29 + sb * 13 + 0x71) & 0xFF));
    }
  }
  WriteTestGguf(path, {{"w_iq4_xs", {256, 4}, kGgmlTypeIQ4_XS, iq4_xs}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> ref_loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_fp32,
                                  ref_loader->LoadTensorAsFp32("w_iq4_xs"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_fp32.GetBuffer());
  auto ref_lock = ref_buf.Lock();
  const absl::Span<const float> ref = ref_lock.As<const float>();

  auto hash_buf = [](const Buffer& buf) {
    uint64_t h = 14695981039346656037ULL;
    buf.HashDeterministicContent(
        [](uint64_t* state, const std::byte* bytes, size_t n) {
          for (size_t k = 0; k < n; ++k) {
            *state =
                (*state ^ static_cast<uint8_t>(bytes[k])) * 1099511628211ULL;
          }
        },
        &h);
    return h;
  };

  std::vector<uint64_t> hashes;
  for (int bs : {32, 64, 128, 256}) {
    SCOPED_TRACE(bs);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> eager_loader,
                                    GgufLoader::Load(path));
    eager_loader->SetLowBitBlockSize(bs);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy_loader,
                                    GgufLoader::Load(path));
    lazy_loader->SetLazyQuantizedMatrices(true);
    lazy_loader->SetLowBitBlockSize(bs);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle eager_t,
                                    eager_loader->LoadTensor("w_iq4_xs"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lazy_t,
                                    lazy_loader->LoadTensor("w_iq4_xs"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle meta_t, lazy_loader->LoadTensorMetadataOnly("w_iq4_xs"));

    EXPECT_EQ(eager_t.GetType(), Type::kI4);
    EXPECT_EQ(lazy_t.GetType(), Type::kI4);
    EXPECT_EQ(meta_t.GetType(), Type::kI4);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& eager_bq,
        eager_t.GetQuantization()->As<BlockwiseQuantization>());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& lazy_bq,
        lazy_t.GetQuantization()->As<BlockwiseQuantization>());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& meta_bq,
        meta_t.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(eager_bq.block_size, bs);
    EXPECT_EQ(lazy_bq.block_size, bs);
    EXPECT_EQ(meta_bq.block_size, bs);
    EXPECT_EQ(eager_bq.scales.size(), static_cast<size_t>(4 * (256 / bs)));

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, lazy_t.GetBuffer());
    EXPECT_FALSE(lazy_buf.IsMaterialized());
    EXPECT_TRUE(lazy_buf.HasDeterministicRawHash());
    hashes.push_back(hash_buf(lazy_buf));

    const std::vector<float> eager_deq = DequantizeI4Tensor(eager_t);
    ASSERT_EQ(eager_deq.size(), ref.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      dot += static_cast<double>(eager_deq[i]) * static_cast<double>(ref[i]);
      const double d_eager = static_cast<double>(eager_deq[i]);
      na += d_eager * d_eager;
      nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double cosine = dot / (std::sqrt(na) * std::sqrt(nb));
    EXPECT_GT(cosine, bs == 256 ? 0.985 : 0.99);

    for (int r = 0; r < 4; ++r) {
      std::vector<float> row_out(256, 0.0f);
      ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(r, absl::MakeSpan(row_out)));
      EXPECT_FALSE(lazy_buf.IsMaterialized());
      for (int c = 0; c < 256; ++c) {
        EXPECT_NEAR(row_out[c], eager_deq[r * 256 + c], 1e-6f);
      }
    }
    const std::vector<float> lazy_deq = DequantizeI4Tensor(lazy_t);
    ASSERT_EQ(lazy_deq.size(), eager_deq.size());
    for (size_t i = 0; i < eager_deq.size(); ++i) {
      EXPECT_NEAR(lazy_deq[i], eager_deq[i], 1e-6f);
    }
  }
  ASSERT_EQ(hashes.size(), 4u);
  for (size_t i = 0; i < hashes.size(); ++i) {
    for (size_t j = i + 1; j < hashes.size(); ++j) {
      EXPECT_NE(hashes[i], hashes[j]);
    }
  }

  // When `cols % low_bit_block_size != 0` (e.g. cols=96 with block_size=64),
  // low-bit transcoding falls back to block size 32.
  {
    const std::string odd_path =
        ::testing::TempDir() + "/low_bit_bs_fallback.gguf";
    absl::Cleanup remove_odd = [&] { std::remove(odd_path.c_str()); };
    // 2 rows x 96 cols MXFP4 (3 blocks of 32 per row) -> low-bit type whose
    // width is not a multiple of 64.
    const size_t mxfp4_bsize = ggml_type_size(GGML_TYPE_MXFP4);
    std::vector<uint8_t> mxfp4(2 * 3 * mxfp4_bsize, 0x22);
    WriteTestGguf(odd_path, {{"w_mxfp4_96", {96, 2}, kGgmlTypeMXFP4, mxfp4}});
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> fb_loader,
                                    GgufLoader::Load(odd_path));
    fb_loader->SetLowBitBlockSize(64);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle fb_t,
                                    fb_loader->LoadTensor("w_mxfp4_96"));
    EXPECT_EQ(fb_t.GetType(), Type::kI4);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& fb_bq,
        fb_t.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(fb_bq.block_size, 32);
  }
}

TEST(GgufLoaderTest, CompactQ4ExpertsBlockSizeRequantizesOnlyExperts) {
  const std::string path =
      ::testing::TempDir() + "/compact_q4_experts.gguf";
  absl::Cleanup remove_file = [&] { std::remove(path.c_str()); };
  auto pack_q4k_scales = [](const uint8_t sc[8], const uint8_t m[8],
                            uint8_t out[12]) {
    for (int j = 0; j < 4; ++j) {
      out[j] = static_cast<uint8_t>((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
      out[j + 4] = static_cast<uint8_t>((m[j] & 63) | ((m[j + 4] >> 4) << 6));
      out[j + 8] =
          static_cast<uint8_t>((sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4));
    }
  };
  // 4 rows x 256 cols Q4_K (4 super-blocks), realistic small centered weights.
  std::vector<uint8_t> q4_k;
  for (int sb = 0; sb < 4; ++sb) {
    Append(q4_k, fp16_t(0.002f + 0.0005f * sb));  // d
    Append(q4_k, fp16_t(0.0015f + 0.0003f * sb));  // dmin
    uint8_t sc[8];
    uint8_t m[8];
    for (int j = 0; j < 8; ++j) {
      sc[j] = static_cast<uint8_t>(20 + ((j * 7 + sb * 5) % 40));
      m[j] = static_cast<uint8_t>(30 + ((j * 11 + sb * 3) % 30));
    }
    uint8_t packed_scales[12];
    pack_q4k_scales(sc, m, packed_scales);
    q4_k.insert(q4_k.end(), packed_scales, packed_scales + 12);
    for (int i = 0; i < 128; ++i) {
      const uint8_t lo = static_cast<uint8_t>((i * 7 + sb * 3) & 0x0F);
      const uint8_t hi = static_cast<uint8_t>((i * 11 + sb * 5 + 1) & 0x0F);
      q4_k.push_back(static_cast<uint8_t>(lo | (hi << 4)));
    }
  }
  // Also include a stacked 3-D Q8_0 expert tensor to verify non-4-bit experts
  // stay uncompacted when `SetCompactQ4ExpertsBlockSize` is enabled.
  const size_t q8_0_bsize = ggml_type_size(GGML_TYPE_Q8_0);
  std::vector<uint8_t> q8_0(4 * (256 / 32) * q8_0_bsize, 0);
  for (size_t b = 0; b < 4u * 8u; ++b) {
    const fp16_t d(0.05f);
    std::memcpy(q8_0.data() + b * q8_0_bsize, &d, sizeof(d));
  }
  WriteTestGguf(path,
                {{"blk.0.ffn_gate_exps.weight", {256, 2, 2}, kGgmlTypeQ4_K,
                  q4_k},
                 {"blk.0.ffn_down_exps.weight", {256, 2, 2}, kGgmlTypeQ8_0,
                  q8_0},
                 {"blk.0.attn_q.weight", {256, 4}, kGgmlTypeQ4_K, q4_k}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> ref_loader,
                                  GgufLoader::Load(path));
  EXPECT_EQ(ref_loader->compact_q4_experts_block_size(), 0);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle ref_fp32,
      ref_loader->LoadTensorAsFp32("blk.0.ffn_gate_exps.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_fp32.GetBuffer());
  auto ref_lock = ref_buf.Lock();
  const absl::Span<const float> ref = ref_lock.As<const float>();
  ASSERT_EQ(ref.size(), 4u * 256u);

  // Default: lossless block-32 affine unpack for experts.
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle t, ref_loader->LoadTensor("blk.0.ffn_gate_exps.weight"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& bq,
        t.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(bq.block_size, 32);
    EXPECT_FALSE(bq.zero_points.IsSymmetric());
  }

  for (int bs : {64, 128, 256}) {
    SCOPED_TRACE(bs);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> eager,
                                    GgufLoader::Load(path));
    eager->SetCompactQ4ExpertsBlockSize(bs);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy,
                                    GgufLoader::Load(path));
    lazy->SetLazyQuantizedMatrices(true);
    lazy->SetCompactQ4ExpertsBlockSize(bs);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle e, eager->LoadTensor("blk.0.ffn_gate_exps.weight"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle l, lazy->LoadTensor("blk.0.ffn_gate_exps.weight"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle meta,
        lazy->LoadTensorMetadataOnly("blk.0.ffn_gate_exps.weight"));
    for (const TensorHandle* t : {&e, &l, &meta}) {
      EXPECT_EQ(t->GetType(), Type::kI4);
      EXPECT_EQ(t->GetShape(), (Shape{4, 256}));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          const BlockwiseQuantization& bq,
          t->GetQuantization()->As<BlockwiseQuantization>());
      EXPECT_EQ(bq.block_size, bs);
      EXPECT_TRUE(bq.zero_points.IsSymmetric());
      EXPECT_FALSE(bq.MayHaveFloatZeroPoints());
    }
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& ebq,
        e.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(ebq.scales.size(), static_cast<size_t>(4 * (256 / bs)));

    const std::vector<float> e_deq = DequantizeI4Tensor(e);
    ASSERT_EQ(e_deq.size(), ref.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      dot += static_cast<double>(e_deq[i]) * ref[i];
      na += static_cast<double>(e_deq[i]) * e_deq[i];
      nb += static_cast<double>(ref[i]) * ref[i];
    }
    EXPECT_GT(dot / (std::sqrt(na) * std::sqrt(nb)), bs == 256 ? 0.985 : 0.99);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, l.GetBuffer());
    EXPECT_FALSE(lazy_buf.IsMaterialized());
    for (int r = 0; r < 4; ++r) {
      std::vector<float> row(256, 0.0f);
      ASSERT_TRUE(lazy_buf.TryReadRowAsFp32(r, absl::MakeSpan(row)));
      for (int c = 0; c < 256; ++c) {
        EXPECT_NEAR(row[c], e_deq[r * 256 + c], 1e-6f);
      }
    }
    const std::vector<float> l_deq = DequantizeI4Tensor(l);
    ASSERT_EQ(l_deq.size(), e_deq.size());
    for (size_t i = 0; i < e_deq.size(); ++i) {
      EXPECT_NEAR(l_deq[i], e_deq[i], 1e-6f);
    }

    // Dense (non-expert) Q4_K tensors stay lossless block-32 affine.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle dense,
                                    eager->LoadTensor("blk.0.attn_q.weight"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& dbq,
        dense.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(dbq.block_size, 32);
    EXPECT_FALSE(dbq.zero_points.IsSymmetric());

    // Stacked non-4-bit (Q8_0) expert tensors stay Type::kI8 block-32.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle q8_exps,
        eager->LoadTensor("blk.0.ffn_down_exps.weight"));
    EXPECT_EQ(q8_exps.GetType(), Type::kI8);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& q8_bq,
        q8_exps.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(q8_bq.block_size, 32);
  }

  // Asymmetric `down_exps` block-64 override while `gate_exps` stays block-256.
  const std::string asym_path = testing::TempDir() + "/compact_q4_asym.gguf";
  absl::Cleanup asym_cleanup = [&] { std::remove(asym_path.c_str()); };
  WriteTestGguf(
      asym_path,
      {{"blk.0.ffn_gate_exps.weight", {256, 2, 2}, kGgmlTypeQ4_K, q4_k},
       {"blk.0.ffn_down_exps.weight", {256, 2, 2}, kGgmlTypeQ4_K, q4_k}});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> asym_loader,
                                  GgufLoader::Load(asym_path));
  asym_loader->SetCompactQ4ExpertsBlockSize(256);
  asym_loader->SetCompactQ4DownExpertsBlockSize(64);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle gate_t,
      asym_loader->LoadTensor("blk.0.ffn_gate_exps.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle down_t,
      asym_loader->LoadTensor("blk.0.ffn_down_exps.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& gate_bq,
      gate_t.GetQuantization()->As<BlockwiseQuantization>());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& down_bq,
      down_t.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(gate_bq.block_size, 256);
  EXPECT_EQ(down_bq.block_size, 64);
}

TEST(GgufLoaderTest, DynamicIQuantsAndMxfp4AndFp8NeverFallBackToFp32) {
  const std::string path = testing::TempDir() + "/dynamic_iquants.gguf";
  absl::Cleanup cleanup = [&] { std::remove(path.c_str()); };

  constexpr int kRows = 4;
  constexpr int kCols = 256;
  std::vector<float> src(kRows * kCols);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const float x = std::sin(static_cast<float>(r * 37 + c * 13) * 0.07f) *
                          0.5f +
                      std::cos(static_cast<float>(r * 11 + c * 5) * 0.03f) *
                          0.25f;
      src[r * kCols + c] = x;
    }
  }

  auto encode_ggml = [&](uint32_t type) -> std::vector<uint8_t> {
    const ggml_type gtype = static_cast<ggml_type>(type);
    const ggml_type_traits* traits = ggml_get_type_traits(gtype);
    ABSL_CHECK(traits != nullptr);
    const size_t blck = static_cast<size_t>(ggml_blck_size(gtype));
    const size_t bsize = ggml_type_size(gtype);
    const size_t num_blocks = (static_cast<size_t>(kRows) * kCols) / blck;
    std::vector<uint8_t> buf(num_blocks * bsize, 0);
    if (traits->from_float_ref != nullptr) {
      ggml_quantize_init(gtype);
      for (int r = 0; r < kRows; ++r) {
        const size_t row_bytes = (static_cast<size_t>(kCols) / blck) * bsize;
        traits->from_float_ref(src.data() + r * kCols,
                               buf.data() + r * row_bytes, kCols);
      }
    } else {
      // Types without a reference encoder (`IQ2_XXS`, `IQ2_XS`, `IQ1_S`,
      // `IQ1_M`) store an FP16 super-block scale `d` at byte offset 0 of each
      // 256-element block (except `IQ1_M`, whose `scales` bytes sit at the end
      // and non-zero payload bytes produce finite non-zero floats).
      for (size_t b = 0; b < num_blocks; ++b) {
        uint8_t* blk = buf.data() + b * bsize;
        for (size_t i = 0; i < bsize; ++i) {
          blk[i] = static_cast<uint8_t>((i * 29 + b * 7 + 3) & 0x7F);
        }
        if (type != kGgmlTypeIQ1_M) {
          const fp16_t d(0.02f);
          std::memcpy(blk, &d, sizeof(d));
        }
      }
    }
    return buf;
  };

  const uint32_t low_bit_types[] = {
      kGgmlTypeIQ3_XXS, kGgmlTypeIQ3_S, kGgmlTypeIQ2_S, kGgmlTypeIQ2_XXS,
      kGgmlTypeIQ2_XS,  kGgmlTypeIQ1_S, kGgmlTypeIQ1_M, kGgmlTypeTQ1_0,
      kGgmlTypeTQ2_0,   kGgmlTypeMXFP4, kGgmlTypeNVFP4, kGgmlTypeQ1_0,
      kGgmlTypeQ2_0,
  };
  std::vector<RawTensorSpec> specs;
  for (uint32_t t : low_bit_types) {
    specs.push_back(
        {std::string("w_") + std::string(GgmlTypeName(t)), {kCols, kRows}, t,
         encode_ggml(t)});
  }
  // Stacked 3-D MoE expert tensor in IQ3_XXS (Unsloth UD-Q3_K_XL layout).
  specs.push_back({"blk.0.ffn_gate_exps.weight", {kCols, 2, 2},
                   kGgmlTypeIQ3_XXS, encode_ggml(kGgmlTypeIQ3_XXS)});
  // 8-bit FP8 weight tensor (`F8_E4M3` -> per-channel INT8, not FP32).
  specs.push_back({"w_f8_e4m3", {kCols, kRows}, kGgmlTypeF8_E4M3,
                   encode_ggml(kGgmlTypeF8_E4M3)});
  WriteTestGguf(path, specs);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> eager,
                                  GgufLoader::Load(path));
  eager->SetLowBitBlockSize(128);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy,
                                  GgufLoader::Load(path));
  lazy->SetLazyQuantizedMatrices(true);
  lazy->SetLowBitBlockSize(128);

  for (uint32_t t : low_bit_types) {
    const std::string name = std::string("w_") + std::string(GgmlTypeName(t));
    SCOPED_TRACE(name);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle e, eager->LoadTensor(name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle l, lazy->LoadTensor(name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle m,
                                    lazy->LoadTensorMetadataOnly(name));
    for (const TensorHandle* h : {&e, &l, &m}) {
      EXPECT_EQ(h->GetType(), Type::kI4);
      EXPECT_EQ(h->GetShape(), (Shape{kRows, kCols}));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          const BlockwiseQuantization& bq,
          h->GetQuantization()->As<BlockwiseQuantization>());
      EXPECT_EQ(bq.block_size, 128);
      EXPECT_TRUE(bq.zero_points.IsSymmetric());
    }
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_h,
                                    eager->LoadTensorAsFp32(name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_h.GetBuffer());
    auto ref_lock = ref_buf.Lock();
    const absl::Span<const float> ref = ref_lock.As<const float>();
    const std::vector<float> e_deq = DequantizeI4Tensor(e);
    const std::vector<float> l_deq = DequantizeI4Tensor(l);
    ASSERT_EQ(e_deq.size(), ref.size());
    ASSERT_EQ(l_deq.size(), ref.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      ASSERT_TRUE(std::isfinite(e_deq[i]));
      EXPECT_NEAR(l_deq[i], e_deq[i], 1e-6f);
      dot += static_cast<double>(e_deq[i]) * ref[i];
      na += static_cast<double>(e_deq[i]) * e_deq[i];
      nb += static_cast<double>(ref[i]) * ref[i];
    }
    if (na > 0.0 && nb > 0.0) {
      const bool has_ref_encoder =
          ggml_get_type_traits(static_cast<ggml_type>(t))->from_float_ref !=
          nullptr;
      // Real encoder-produced matrices stay >0.99 cosine even at block 128;
      // raw pseudo-random bytes for encoderless IQ2/IQ1 blocks can span wide
      // sub-block scale jumps across 128 elements, still staying >0.98.
      EXPECT_GT(dot / (std::sqrt(na) * std::sqrt(nb)),
                has_ref_encoder ? 0.99 : 0.98);
    }
  }

  // Stacked 3-D IQ3_XXS experts flatten to 2-D compact Type::kI4 block 128.
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle exps, lazy->LoadTensor("blk.0.ffn_gate_exps.weight"));
    EXPECT_EQ(exps.GetType(), Type::kI4);
    EXPECT_EQ(exps.GetShape(), (Shape{4, kCols}));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& bq,
        exps.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(bq.block_size, 128);
  }

  // F8_E4M3 loads as per-channel INT8 (not FP32) with >0.999 cosine vs FP32.
  {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle f8,
                                    eager->LoadTensor("w_f8_e4m3"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle f8_meta,
                                    lazy->LoadTensorMetadataOnly("w_f8_e4m3"));
    EXPECT_EQ(f8.GetType(), Type::kI8);
    EXPECT_EQ(f8_meta.GetType(), Type::kI8);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const PerChannelAffineQuantization& pcq,
        f8.GetQuantization()->As<PerChannelAffineQuantization>());
    EXPECT_EQ(pcq.scales.size(), static_cast<size_t>(kRows));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle ref_h,
                                    eager->LoadTensorAsFp32("w_f8_e4m3"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & ref_buf, ref_h.GetBuffer());
    auto ref_lock = ref_buf.Lock();
    const absl::Span<const float> ref = ref_lock.As<const float>();
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & q_buf, f8.GetBuffer());
    auto q_lock = q_buf.Lock();
    const absl::Span<const int8_t> qs = q_lock.As<const int8_t>();
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kCols; ++c) {
        const float v = static_cast<float>(qs[r * kCols + c]) * pcq.scales[r];
        const float rv = ref[r * kCols + c];
        dot += static_cast<double>(v) * rv;
        na += static_cast<double>(v) * v;
        nb += static_cast<double>(rv) * rv;
      }
    }
    EXPECT_GT(dot / (std::sqrt(na) * std::sqrt(nb)), 0.999);
  }
}

TEST(GgufLoaderTest, SanitizesNonFiniteF8E4M3ValuesWithoutUb) {
  const std::string path =
      ::testing::TempDir() + "/f8_e4m3_nan_sanitize_test.gguf";
  absl::Cleanup remove_file = [&] { std::remove(path.c_str()); };
  // 2 rows x 32 cols of F8_E4M3 (1 byte/elem). Include 0x7F and 0xFF (NaN)
  // alongside finite values (0x38 = 1.0f, 0xB8 = -1.0f).
  std::vector<uint8_t> payload(64, 0x38);
  payload[0] = 0x7F;
  payload[1] = 0xFF;
  payload[32] = 0x7F;
  payload[33] = 0xB8;
  WriteTestGguf(path, {{"w_f8_nan", {32, 2}, kGgmlTypeF8_E4M3, payload}});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle t,
                                  loader->LoadTensor("w_f8_nan"));
  EXPECT_EQ(t.GetType(), Type::kI8);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& pcq,
      t.GetQuantization()->As<PerChannelAffineQuantization>());
  ASSERT_EQ(pcq.scales.size(), 2u);
  EXPECT_TRUE(std::isfinite(pcq.scales[0]));
  EXPECT_TRUE(std::isfinite(pcq.scales[1]));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & buf, t.GetBuffer());
  auto lock = buf.Lock();
  const absl::Span<const int8_t> qs = lock.As<const int8_t>();
  ASSERT_EQ(qs.size(), 64u);
  EXPECT_EQ(qs[0], 0);
  EXPECT_EQ(qs[1], 0);
  EXPECT_EQ(qs[32], 0);
  EXPECT_NE(qs[2], 0);
  EXPECT_LT(qs[33], 0);
}

TEST(GgufLoaderTest, WillNeedChunkedUnpackMatchesEagerAcross16MbBoundary) {
  // 1800 x 18432 Q4_0 => 1800 * (18432 / 32) * 18 = 18,662,400 bytes (> 16
  // MiB), exercising the multi-chunk `MADV_WILLNEED` lookahead +
  // `MADV_DONTNEED` streaming path in `UnpackBlockwiseMatrixWithLookahead`.
  constexpr int kRows = 1800;
  constexpr int kCols = 18432;
  constexpr int kBlocksPerRow = kCols / 32;
  constexpr size_t kRowBytes = static_cast<size_t>(kBlocksPerRow) * 18;
  std::vector<uint8_t> raw(static_cast<size_t>(kRows) * kRowBytes);
  for (int r = 0; r < kRows; ++r) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      uint8_t* dst = raw.data() + static_cast<size_t>(r) * kRowBytes + b * 18;
      const fp16_t d(0.03125f * static_cast<float>((r + b) % 7 + 1));
      std::memcpy(dst, &d, sizeof(d));
      for (int j = 0; j < 16; ++j) {
        dst[2 + j] = static_cast<uint8_t>(((r * 17 + b * 13 + j * 7) & 0xFF));
      }
    }
  }
  const std::string path =
      ::testing::TempDir() + "/willneed_chunked_16mb_test.gguf";
  absl::Cleanup remove_file = [&] { std::remove(path.c_str()); };
  WriteTestGguf(path, {RawTensorSpec{
                          .name = "big_q4.weight",
                          .gguf_dims = {kCols, kRows},
                          .type = kGgmlTypeQ4_0,
                          .payload = std::move(raw),
                      }});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy,
                                  GgufLoader::Load(path));
  lazy->SetLazyQuantizedMatrices(true);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> eager,
                                  GgufLoader::Load(path));
  eager->SetLazyQuantizedMatrices(false);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lazy_h,
                                  lazy->LoadTensor("big_q4.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle eager_h,
                                  eager->LoadTensor("big_q4.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, lazy_h.GetBuffer());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & eager_buf, eager_h.GetBuffer());

  const size_t total_elems = static_cast<size_t>(kRows) * kCols;
  const size_t total_blocks = static_cast<size_t>(kRows) * kBlocksPerRow;
  std::vector<std::byte> unpacked(total_elems / 2);
  std::vector<float> scales(total_blocks);
  ASSERT_TRUE(lazy_buf.TryUnpackQuantizedInto(
      absl::MakeSpan(unpacked), absl::MakeSpan(scales), absl::Span<float>()));

  auto eager_lock = eager_buf.Lock();
  ASSERT_EQ(eager_lock.size(), unpacked.size());
  EXPECT_EQ(std::memcmp(unpacked.data(), eager_lock.data(), unpacked.size()),
            0);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& eager_bq,
      eager_h.GetQuantization()->As<BlockwiseQuantization>());
  ASSERT_EQ(scales.size(), eager_bq.scales.size());
  EXPECT_EQ(scales, eager_bq.scales);

  // Also cover `AdviseWillNeedRange` + `EnsureMaterialized` path directly.
  const auto info_or = lazy->parser().GetTensorInfo("big_q4.weight");
  ASSERT_OK(info_or.status());
  lazy->parser().AdviseWillNeedRange(*info_or, 0, 16ULL << 20);
  lazy_buf.ReleaseMaterializedData();
  auto lazy_lock = lazy_buf.Lock();
  EXPECT_EQ(lazy_lock.size(), eager_lock.size());
  EXPECT_EQ(std::memcmp(lazy_lock.data(), eager_lock.data(), lazy_lock.size()),
            0);
}

TEST(GgufLoaderTest,
     WillNeedChunkedAffineQ4_1AccumulatesZeroPointsAcrossChunks) {
  // 1600 x 18432 Q4_1 => 1600 * (18432 / 32) * 20 = 18,432,000 bytes (> 16
  // MiB), crossing the chunk boundary (`chunk_rows = 1456`). Chunk 0 rows use
  // `m = 0` (`chunk_fzp = false`) while chunk 1 rows use non-zero `m`,
  // exercising both `float_zps + scale_off` and `any_fzp` accumulation across
  // chunks.
  constexpr int kRows = 1600;
  constexpr int kCols = 18432;
  constexpr int kBlocksPerRow = kCols / 32;
  constexpr size_t kRowBytes = static_cast<size_t>(kBlocksPerRow) * 20;
  std::vector<uint8_t> raw(static_cast<size_t>(kRows) * kRowBytes);
  for (int r = 0; r < kRows; ++r) {
    const bool second_chunk = r >= 1456;
    for (int b = 0; b < kBlocksPerRow; ++b) {
      uint8_t* dst = raw.data() + static_cast<size_t>(r) * kRowBytes + b * 20;
      const fp16_t d(0.03125f * static_cast<float>((r + b) % 5 + 1));
      const fp16_t m(
          second_chunk ? (-0.25f * static_cast<float>((r + b) % 3 + 1)) : 0.0f);
      std::memcpy(dst, &d, sizeof(d));
      std::memcpy(dst + 2, &m, sizeof(m));
      for (int j = 0; j < 16; ++j) {
        dst[4 + j] = static_cast<uint8_t>(((r * 11 + b * 7 + j * 5) & 0xFF));
      }
    }
  }
  const std::string path =
      ::testing::TempDir() + "/willneed_chunked_q4_1_16mb_test.gguf";
  absl::Cleanup remove_file = [&] { std::remove(path.c_str()); };
  WriteTestGguf(path, {RawTensorSpec{
                          .name = "big_q4_1.weight",
                          .gguf_dims = {kCols, kRows},
                          .type = kGgmlTypeQ4_1,
                          .payload = std::move(raw),
                      }});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy,
                                  GgufLoader::Load(path));
  lazy->SetLazyQuantizedMatrices(true);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> eager,
                                  GgufLoader::Load(path));
  eager->SetLazyQuantizedMatrices(false);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lazy_h,
                                  lazy->LoadTensor("big_q4_1.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle eager_h,
                                  eager->LoadTensor("big_q4_1.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & lazy_buf, lazy_h.GetBuffer());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(Buffer & eager_buf, eager_h.GetBuffer());

  const size_t total_elems = static_cast<size_t>(kRows) * kCols;
  const size_t total_blocks = static_cast<size_t>(kRows) * kBlocksPerRow;
  std::vector<std::byte> unpacked(total_elems / 2);
  std::vector<float> scales(total_blocks);
  std::vector<float> fzps(total_blocks);
  ASSERT_TRUE(lazy_buf.TryUnpackQuantizedInto(
      absl::MakeSpan(unpacked), absl::MakeSpan(scales), absl::MakeSpan(fzps)));

  auto eager_lock = eager_buf.Lock();
  ASSERT_EQ(eager_lock.size(), unpacked.size());
  EXPECT_EQ(std::memcmp(unpacked.data(), eager_lock.data(), unpacked.size()),
            0);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& eager_bq,
      eager_h.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(scales, eager_bq.scales);
  ASSERT_FALSE(eager_bq.zero_points.IsSymmetric());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(absl::Span<const float> eager_fzps,
                                  eager_bq.zero_points.Data<float>());
  EXPECT_EQ(absl::MakeConstSpan(fzps), eager_fzps);

  // Also verify `EnsureMaterialized` (`Lock()`) preserves non-zero `any_fzp`
  // accumulated in chunk 1.
  lazy_buf.ReleaseMaterializedData();
  auto lazy_lock = lazy_buf.Lock();
  EXPECT_EQ(std::memcmp(lazy_lock.data(), eager_lock.data(), lazy_lock.size()),
            0);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& lazy_bq,
      lazy_h.GetQuantization()->As<BlockwiseQuantization>());
  ASSERT_FALSE(lazy_bq.zero_points.IsSymmetric());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(absl::Span<const float> lazy_fzps,
                                  lazy_bq.zero_points.Data<float>());
  EXPECT_EQ(lazy_fzps, eager_fzps);
}

TEST(GgufLoaderTest, DownExpertsBlockSizeOverrideAndAdviseHelpers) {
  constexpr int kCols = 256;
  constexpr int kRowsPerExpert = 2;
  constexpr int kNumExperts = 2;
  constexpr int kTotalRows = kRowsPerExpert * kNumExperts;
  constexpr int kBlocks = kTotalRows * (kCols / 32);
  std::vector<uint8_t> q4_0(kBlocks * 18, 0);
  for (int b = 0; b < kBlocks; ++b) {
    const fp16_t d(0.125f);
    std::memcpy(q4_0.data() + b * 18, &d, sizeof(d));
    for (int j = 0; j < 16; ++j) {
      q4_0[b * 18 + 2 + j] = static_cast<uint8_t>((b + j) & 0xFF);
    }
  }
  const std::string path =
      ::testing::TempDir() + "/down_exps_override_and_advise_test.gguf";
  absl::Cleanup remove_file = [&] { std::remove(path.c_str()); };
  WriteTestGguf(path, {
                          RawTensorSpec{
                              .name = "blk.0.ffn_gate_exps.weight",
                              .gguf_dims = {kCols, kRowsPerExpert, kNumExperts},
                              .type = kGgmlTypeQ4_0,
                              .payload = q4_0,
                          },
                          RawTensorSpec{
                              .name = "blk.0.ffn_down_exps.weight",
                              .gguf_dims = {kCols, kRowsPerExpert, kNumExperts},
                              .type = kGgmlTypeQ4_0,
                              .payload = q4_0,
                          },
                          RawTensorSpec{
                              .name = "token_embd.weight",
                              .gguf_dims = {kCols, kTotalRows},
                              .type = kGgmlTypeQ4_0,
                              .payload = q4_0,
                          },
                      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::shared_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  loader->SetCompactQ4ExpertsBlockSize(128);
  loader->SetCompactQ4DownExpertsBlockSize(32);
  EXPECT_EQ(loader->compact_q4_down_experts_block_size(), 32);

  // Gate experts compact to block 128; down experts stay at lossless block 32
  // in both `LoadTensor` and `LoadTensorMetadataOnly`.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle gate_t, loader->LoadTensor("blk.0.ffn_gate_exps.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle gate_meta,
      loader->LoadTensorMetadataOnly("blk.0.ffn_gate_exps.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle down_t, loader->LoadTensor("blk.0.ffn_down_exps.weight"));
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle down_meta,
      loader->LoadTensorMetadataOnly("blk.0.ffn_down_exps.weight"));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& gate_bq,
      gate_t.GetQuantization()->As<BlockwiseQuantization>());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& gate_meta_bq,
      gate_meta.GetQuantization()->As<BlockwiseQuantization>());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& down_bq,
      down_t.GetQuantization()->As<BlockwiseQuantization>());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& down_meta_bq,
      down_meta.GetQuantization()->As<BlockwiseQuantization>());

  EXPECT_EQ(gate_bq.block_size, 128);
  EXPECT_EQ(gate_meta_bq.block_size, 128);
  EXPECT_EQ(down_bq.block_size, 32);
  EXPECT_EQ(down_meta_bq.block_size, 32);

  // Verify `GetShardPathForTensor`, `GgufLoader::AdviseDontNeed`, and
  // `GgufRowReader::AdviseDontNeed`.
  EXPECT_EQ(loader->GetShardPathForTensor("blk.0.ffn_down_exps.weight"), path);
  EXPECT_EQ(loader->GetShardPathForTensor("missing.tensor"), "");
  loader->AdviseDontNeed("blk.0.ffn_down_exps.weight");
  loader->AdviseDontNeed("missing.tensor");

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      GgufRowReader reader,
      GgufLoader::CreateRowReader(loader, "token_embd.weight"));
  reader.AdviseDontNeed();
  std::vector<float> row(kCols, 0.0f);
  EXPECT_OK(reader.ReadRow(0, absl::MakeSpan(row)));
}

TEST(GgufLoaderTest,
     NativeSubblockStackedExpertsFallbackPreservesDenseAndBlock32Experts) {
  const std::string path =
      testing::TempDir() + "/native_subblock_stacked_experts.gguf";
  const absl::Cleanup cleanup_file = [&] { std::remove(path.c_str()); };

  // 4 rows (= 2 experts x 2 rows) x 256 cols for K/IQ4_XS, and 4 x 32 for Q5_0.
  std::vector<uint8_t> q2_k;
  for (int sb = 0; sb < 4; ++sb) {
    for (int is = 0; is < 16; ++is) {
      q2_k.push_back(static_cast<uint8_t>(((is + sb) % 15 + 1) |
                                          (((is * 3 + sb) % 16) << 4)));
    }
    for (int i = 0; i < 64; ++i) {
      q2_k.push_back(static_cast<uint8_t>((i * 19 + sb * 7 + 0x15) & 0xFF));
    }
    Append(q2_k, fp16_t(0.03125f));
    Append(q2_k, fp16_t(0.015625f));
  }

  std::vector<uint8_t> q3_k(4 * 110, 0x2A);
  for (int sb = 0; sb < 4; ++sb) {
    fp16_t d(0.03125f);
    std::memcpy(&q3_k[sb * 110 + 108], &d, sizeof(d));
  }

  std::vector<uint8_t> q6_k(4 * 210, 0x33);
  for (int sb = 0; sb < 4; ++sb) {
    fp16_t d(0.015625f);
    std::memcpy(&q6_k[sb * 210 + 208], &d, sizeof(d));
  }

  std::vector<uint8_t> q5_0(4 * 22, 0x4C);
  for (int blk = 0; blk < 4; ++blk) {
    fp16_t d(0.0625f);
    std::memcpy(&q5_0[blk * 22], &d, sizeof(d));
  }

  std::vector<uint8_t> iq4_nl(4 * 18, 0x3A);
  for (int blk = 0; blk < 4; ++blk) {
    fp16_t d(0.0625f);
    std::memcpy(&iq4_nl[blk * 18], &d, sizeof(d));
  }

  std::vector<uint8_t> iq4_xs(4 * 136, 0x5E);
  for (int sb = 0; sb < 4; ++sb) {
    fp16_t d(0.03125f);
    std::memcpy(&iq4_xs[sb * 136], &d, sizeof(d));
  }

  WriteTestGguf(
      path,
      {
          {"blk.0.ffn_gate.weight", {256, 4}, kGgmlTypeQ2_K, q2_k},
          {"blk.0.ffn_up.weight", {256, 4}, kGgmlTypeQ3_K, q3_k},
          {"blk.0.ffn_down.weight", {256, 4}, kGgmlTypeQ6_K, q6_k},
          {"blk.1.ffn_gate.weight", {32, 4}, kGgmlTypeQ5_0, q5_0},
          {"blk.1.ffn_up.weight", {256, 4}, kGgmlTypeIQ4_XS, iq4_xs},
          {"blk.0.ffn_gate_exps.weight", {256, 2, 2}, kGgmlTypeQ2_K, q2_k},
          {"blk.0.ffn_up_exps.weight", {256, 2, 2}, kGgmlTypeQ3_K, q3_k},
          {"blk.0.ffn_down_exps.weight", {256, 2, 2}, kGgmlTypeQ6_K, q6_k},
          {"blk.1.ffn_gate_exps.weight", {32, 2, 2}, kGgmlTypeQ5_0, q5_0},
          {"blk.1.ffn_up_exps.weight", {256, 2, 2}, kGgmlTypeIQ4_XS, iq4_xs},
          {"blk.1.ffn_down_exps.weight", {32, 2, 2}, kGgmlTypeIQ4_NL, iq4_nl},
      });

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> loader,
                                  GgufLoader::Load(path));
  loader->SetNativeSubblockQuantization(true);
  loader->SetNativeSubblockStackedExperts(false);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GgufLoader> lazy_loader,
                                  GgufLoader::Load(path));
  lazy_loader->SetLazyQuantizedMatrices(true);
  lazy_loader->SetNativeSubblockQuantization(true);
  lazy_loader->SetNativeSubblockStackedExperts(false);

  struct Expectation {
    absl::string_view name;
    Type expected_type;
    int expected_block_size;
  };
  const Expectation cases[] = {
      {"blk.0.ffn_gate.weight", Type::kI2, 16},
      {"blk.0.ffn_up.weight", Type::kI4, 16},
      {"blk.0.ffn_down.weight", Type::kI8, 16},
      {"blk.1.ffn_gate.weight", Type::kI8, 32},
      {"blk.1.ffn_up.weight", Type::kI8, 32},
      {"blk.0.ffn_gate_exps.weight", Type::kI4, 32},
      {"blk.0.ffn_up_exps.weight", Type::kI4, 32},
      {"blk.0.ffn_down_exps.weight", Type::kI8, 32},
      {"blk.1.ffn_up_exps.weight", Type::kI4, 32},
      {"blk.1.ffn_down_exps.weight", Type::kI4, 32},
  };

  for (const auto& c : cases) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle meta,
                                    loader->LoadTensorMetadataOnly(c.name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle eager,
                                    loader->LoadTensor(c.name));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle lazy,
                                    lazy_loader->LoadTensor(c.name));
    EXPECT_EQ(meta.GetType(), c.expected_type) << c.name;
    EXPECT_EQ(eager.GetType(), c.expected_type) << c.name;
    EXPECT_EQ(lazy.GetType(), c.expected_type) << c.name;
    ASSERT_NE(meta.GetQuantization(), nullptr) << c.name;
    ASSERT_NE(eager.GetQuantization(), nullptr) << c.name;
    ASSERT_NE(lazy.GetQuantization(), nullptr) << c.name;
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        BlockwiseQuantization meta_bq,
        meta.GetQuantization()->As<BlockwiseQuantization>());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        BlockwiseQuantization eager_bq,
        eager.GetQuantization()->As<BlockwiseQuantization>());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        BlockwiseQuantization lazy_bq,
        lazy.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(meta_bq.block_size, c.expected_block_size) << c.name;
    EXPECT_EQ(eager_bq.block_size, c.expected_block_size) << c.name;
    EXPECT_EQ(lazy_bq.block_size, c.expected_block_size) << c.name;
    EXPECT_EQ(meta_bq.quantized_dimension, eager_bq.quantized_dimension)
        << c.name;
    EXPECT_EQ(lazy_bq.quantized_dimension, eager_bq.quantized_dimension)
        << c.name;
    EXPECT_EQ(meta_bq.zero_points.IsSymmetric(),
              eager_bq.zero_points.IsSymmetric())
        << c.name;
    EXPECT_EQ(lazy_bq.MayHaveFloatZeroPoints(),
              !eager_bq.zero_points.IsSymmetric())
        << c.name;
    EXPECT_EQ(lazy_bq.NumBlocks(), eager_bq.NumBlocks()) << c.name;
  }

  // Q5_0 stacked experts fall back to per-channel kI8 (avoiding unclamped
  // block-32 FP32 scales on MoE upload until FP32 MoE scale promotion exists).
  for (GgufLoader* cur : {loader.get(), lazy_loader.get()}) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle meta,
        cur->LoadTensorMetadataOnly("blk.1.ffn_gate_exps.weight"));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        TensorHandle loaded, cur->LoadTensor("blk.1.ffn_gate_exps.weight"));
    EXPECT_EQ(meta.GetType(), Type::kI8);
    EXPECT_EQ(loaded.GetType(), Type::kI8);
    ASSERT_NE(meta.GetQuantization(), nullptr);
    ASSERT_NE(loaded.GetQuantization(), nullptr);
    EXPECT_TRUE(
        meta.GetQuantization()->As<PerChannelAffineQuantization>().ok());
    EXPECT_TRUE(
        loaded.GetQuantization()->As<PerChannelAffineQuantization>().ok());
  }

  // With stacked-expert subblock enabled, all 3-D expert matrices use
  // native subblock format too.
  loader->SetNativeSubblockStackedExperts(true);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      TensorHandle q2_exp_native,
      loader->LoadTensorMetadataOnly("blk.0.ffn_gate_exps.weight"));
  EXPECT_EQ(q2_exp_native.GetType(), Type::kI2);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      BlockwiseQuantization q2_exp_bq,
      q2_exp_native.GetQuantization()->As<BlockwiseQuantization>());
  EXPECT_EQ(q2_exp_bq.block_size, 16);
  for (absl::string_view name :
       {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight"}) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(TensorHandle exp_native,
                                    loader->LoadTensorMetadataOnly(name));
    EXPECT_EQ(exp_native.GetType(), Type::kI8) << name;
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        BlockwiseQuantization exp_bq,
        exp_native.GetQuantization()->As<BlockwiseQuantization>());
    EXPECT_EQ(exp_bq.block_size, 32) << name;
  }
}

}  // namespace
}  // namespace litert::tensor
