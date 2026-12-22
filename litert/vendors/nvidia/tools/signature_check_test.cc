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

#include "litert/vendors/nvidia/tools/signature_check.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "litert/vendors/nvidia/windows_compat.h"
// Include windows_compat.h above before the test headers so Win32's DELETE
// macro stays defined when windows_compat.h uses it.
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_types.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/tools/tflite_builder.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::signature_check {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

std::string ReadAll(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void WriteAll(const std::string& path, const std::string& bytes) {
  std::ofstream(path, std::ios::binary) << bytes;
}

// The lines of `text` that have `part`.
int Lines(const std::string& text, const std::string& part) {
  int count = 0;
  for (const auto line : absl::StrSplit(text, '\n')) {
    count += line.find(part) != line.npos;
  }
  return count;
}

std::string Floats(const std::vector<float>& values) {
  return std::string(reinterpret_cast<const char*>(values.data()),
                     values.size() * sizeof(float));
}

// A run's directory with one tensor of one call.
std::string OneTensor(const std::string& name, const std::string& tensor,
                      const std::string& dtype, const std::string& shape,
                      int next_pos, const std::string& bytes) {
  const std::string dir = ::testing::TempDir() + "/" + name;
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/t.raw", bytes);
  WriteAll(dir + "/index.jsonl",
           absl::StrCat("{\"call\":0,\"signature\":\"decode\",\"tensor\":\"",
                        tensor, "\",\"kind\":\"state\",\"state\":\"", tensor,
                        "\",\"dtype\":\"", dtype, "\",\"shape\":", shape,
                        ",\"pos\":", next_pos - 1,
                        ",\"rows\":1,\"width\":1,\"next_pos\":", next_pos,
                        ",\"stale\":false,\"file\":\"t.raw\"}\n"));
  return dir;
}

// A value cache [1, heads, depth, length] that its buffer holds
// sequence-major, as [1, heads, length, depth]: the strides by which the
// dispatch library says so.
constexpr int kCacheHeads = 2;
constexpr int kCacheDepth = 3;
constexpr int kCacheLength = 4;
constexpr int kCacheCount = kCacheHeads * kCacheDepth * kCacheLength;
const std::vector<int32_t> kCacheDims = {1, kCacheHeads, kCacheDepth,
                                         kCacheLength};
const std::vector<uint32_t> kCacheStrides = {
    kCacheCount, kCacheDepth * kCacheLength, 1, kCacheDepth};

TEST(SignatureCheckBufferTest, StridesGiveEveryElementItsPlace) {
  const auto places = ElementPlaces(kCacheDims, kCacheStrides);
  ASSERT_TRUE(places);
  ASSERT_EQ(places->size(), kCacheCount);
  for (int head = 0; head < kCacheHeads; ++head) {
    for (int depth = 0; depth < kCacheDepth; ++depth) {
      for (int at = 0; at < kCacheLength; ++at) {
        EXPECT_EQ((*places)[(head * kCacheDepth + depth) * kCacheLength + at],
                  (head * kCacheLength + at) * kCacheDepth + depth);
      }
    }
  }
  // The strides of the tensor's own order are none.
  const auto dense = ElementPlaces(
      kCacheDims, {kCacheCount, kCacheDepth * kCacheLength, kCacheLength, 1});
  ASSERT_TRUE(dense);
  EXPECT_TRUE(dense->empty());
  // Strides that leave the buffer, that put two elements in one place, that
  // are not one per dimension, and a shape that is not static.
  EXPECT_FALSE(ElementPlaces(kCacheDims, {kCacheCount, 12, 4, 2}));
  EXPECT_FALSE(ElementPlaces(kCacheDims, {kCacheCount, 12, 1, 1}));
  EXPECT_FALSE(ElementPlaces(kCacheDims, {12, 4, 1}));
  EXPECT_FALSE(
      ElementPlaces({1, kCacheHeads, -1, kCacheLength}, kCacheStrides));
}

TEST(SignatureCheckBufferTest, ABufferWithStridesReadsInItsTensorsOrder) {
  auto env = Environment::Create(EnvironmentOptions({}));
  ASSERT_TRUE(env);
  std::vector<float> values(kCacheCount);
  for (int i = 0; i < kCacheCount; ++i) values[i] = 1.0f + i;
  const size_t size = values.size() * sizeof(float);
  const std::string logical(reinterpret_cast<const char*>(values.data()), size);
  for (bool strided : {true, false}) {
    const litert::Dimensions dims(kCacheDims.begin(), kCacheDims.end());
    const litert::Strides strides(kCacheStrides.begin(), kCacheStrides.end());
    const RankedTensorType type(ElementType::Float32,
                                strided ? Layout(dims, strides) : Layout(dims));
    auto buffer = TensorBuffer::CreateManaged(
        *env, TensorBufferType::kHostMemory, type, size);
    ASSERT_TRUE(buffer);
    ASSERT_TRUE(WriteBuffer(*buffer, values.data(), size));
    {
      // What the buffer holds: the cache's rows by position, then by depth.
      auto lock = TensorBufferScopedLock::Create<const float>(
          *buffer, TensorBuffer::LockMode::kRead);
      ASSERT_TRUE(lock);
      for (int head = 0; head < kCacheHeads; ++head) {
        for (int depth = 0; depth < kCacheDepth; ++depth) {
          for (int at = 0; at < kCacheLength; ++at) {
            const int element =
                (head * kCacheDepth + depth) * kCacheLength + at;
            const int place =
                strided ? (head * kCacheLength + at) * kCacheDepth + depth
                        : element;
            EXPECT_EQ(lock->second[place], values[element]) << strided;
          }
        }
      }
    }
    auto read = ReadBuffer(*buffer);
    ASSERT_TRUE(read);
    EXPECT_EQ(*read, logical) << strided;
    // Bytes of another size are not the tensor's.
    EXPECT_FALSE(WriteBuffer(*buffer, values.data(), size - sizeof(float)));
  }
}

TEST(SignatureCheckBufferTest, ConvertsFloat32AndHalfBitsPortably) {
  const auto float_bits = [](float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
  };
  const auto from_bits = [](uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  };

  // Exhaustive round-trip over all 65,536 IEEE binary16 bit patterns.
  for (uint32_t raw = 0; raw <= 0xFFFFu; ++raw) {
    const uint16_t half = static_cast<uint16_t>(raw);
    const uint16_t exp = (half >> 10) & 0x1Fu;
    const uint16_t frac = half & 0x3FFu;
    const float f = HalfBitsToFloat(half);
    if (exp == 31u && frac != 0u) {
      EXPECT_TRUE(std::isnan(f)) << "half=" << half;
      const uint16_t back = FloatToHalfBits(f);
      EXPECT_EQ((back & 0x7C00u), 0x7C00u);
      EXPECT_NE((back & 0x03FFu), 0u);
      EXPECT_EQ((back & 0x8000u), (half & 0x8000u));
    } else {
      EXPECT_EQ(FloatToHalfBits(f), half) << "half=" << half;
      if (exp == 31u) {
        EXPECT_TRUE(std::isinf(f));
        EXPECT_EQ(std::signbit(f), (half & 0x8000u) != 0u);
      } else if (exp == 0u && frac == 0u) {
        EXPECT_EQ(f, 0.0f);
        EXPECT_EQ(std::signbit(f), (half & 0x8000u) != 0u);
      } else if (exp == 0u) {
        const float expected = std::ldexp(static_cast<float>(frac), -24);
        EXPECT_EQ(f, (half & 0x8000u) != 0u ? -expected : expected);
      }
    }
  }

  // Signed zeros, subnormals, round-to-nearest-even ties, overflow, and NaN.
  EXPECT_EQ(FloatToHalfBits(0.0f), 0x0000u);
  EXPECT_EQ(FloatToHalfBits(-0.0f), 0x8000u);
  EXPECT_EQ(float_bits(HalfBitsToFloat(0x0000u)), 0x00000000u);
  EXPECT_EQ(float_bits(HalfBitsToFloat(0x8000u)), 0x80000000u);
  EXPECT_EQ(FloatToHalfBits(-1.0f), 0xBC00u);
  EXPECT_EQ(HalfBitsToFloat(0xBC00u), -1.0f);

  // Underflow and subnormal boundary (2^-25 is exact halfway to 0x0001).
  EXPECT_EQ(FloatToHalfBits(std::ldexp(1.0f, -25)), 0x0000u);  // tie to even 0
  EXPECT_EQ(FloatToHalfBits(-std::ldexp(1.0f, -25)), 0x8000u);
  EXPECT_EQ(FloatToHalfBits(std::nextafter(std::ldexp(1.0f, -25), 1.0f)),
            0x0001u);
  EXPECT_EQ(FloatToHalfBits(-std::nextafter(std::ldexp(1.0f, -25), 1.0f)),
            0x8001u);
  EXPECT_EQ(FloatToHalfBits(std::ldexp(3.0f, -25)), 0x0002u);  // tie to even 2
  EXPECT_EQ(FloatToHalfBits(std::ldexp(1.0f, -130)), 0x0000u);  // f32 subnormal
  EXPECT_EQ(FloatToHalfBits(-std::ldexp(1.0f, -130)), 0x8000u);
  // Largest subnormal rounding up into smallest normal (0x0400 = 2^-14).
  EXPECT_EQ(FloatToHalfBits(std::ldexp(1023.5f, -24)), 0x0400u);
  EXPECT_EQ(FloatToHalfBits(-std::ldexp(1023.5f, -24)), 0x8400u);

  // Normal ties-to-even (1.0 + 0.5 ULP -> 1.0; 1.0 + 1.5 ULP -> 1.0 + 2 ULP).
  EXPECT_EQ(FloatToHalfBits(1.0f + std::ldexp(1.0f, -11)), 0x3C00u);
  EXPECT_EQ(FloatToHalfBits(1.0f + std::ldexp(3.0f, -11)), 0x3C02u);

  // Max finite and overflow to signed infinity.
  EXPECT_EQ(FloatToHalfBits(65504.0f), 0x7BFFu);
  EXPECT_EQ(FloatToHalfBits(-65504.0f), 0xFBFFu);
  EXPECT_EQ(FloatToHalfBits(65519.0f), 0x7BFFu);
  EXPECT_EQ(FloatToHalfBits(65520.0f), 0x7C00u);
  EXPECT_EQ(FloatToHalfBits(-65520.0f), 0xFC00u);
  EXPECT_EQ(FloatToHalfBits(1.0e20f), 0x7C00u);
  EXPECT_EQ(FloatToHalfBits(-1.0e20f), 0xFC00u);
  EXPECT_EQ(FloatToHalfBits(std::numeric_limits<float>::infinity()), 0x7C00u);
  EXPECT_EQ(FloatToHalfBits(-std::numeric_limits<float>::infinity()), 0xFC00u);

  // NaN whose top payload bits are zero must still stay NaN (not infinity).
  const uint16_t low_payload_nan = FloatToHalfBits(from_bits(0x7F800001u));
  EXPECT_EQ(low_payload_nan & 0x7C00u, 0x7C00u);
  EXPECT_NE(low_payload_nan & 0x03FFu, 0u);
  const uint16_t neg_nan = FloatToHalfBits(from_bits(0xFF800001u));
  EXPECT_EQ(neg_nan & 0xFC00u, 0xFC00u);
  EXPECT_NE(neg_nan & 0x03FFu, 0u);
}

TEST(SignatureCheckBufferTest, PacksAndUnpacksHalfStoredFloat32DenseAndStrided) {
  const auto strided_places = ElementPlaces(kCacheDims, kCacheStrides);
  ASSERT_TRUE(strided_places);
  ASSERT_EQ(strided_places->size(), static_cast<size_t>(kCacheCount));

  std::vector<float> values(kCacheCount);
  for (int i = 0; i < kCacheCount; ++i) {
    // Mix negatives, zero, subnormal, and normals representable in FP16.
    if (i == 0) {
      values[i] = -0.0f;
    } else if (i == 1) {
      values[i] = std::ldexp(3.0f, -24);
    } else if (i == 2) {
      values[i] = -std::ldexp(7.0f, -24);
    } else {
      values[i] =
          (i % 2 == 0 ? 1.0f : -1.0f) * (0.25f * static_cast<float>(i));
    }
  }
  const std::string logical = Floats(values);

  for (const bool strided : {false, true}) {
    const std::vector<size_t>& places =
        strided ? *strided_places : std::vector<size_t>();
    std::vector<uint16_t> half_buf(kCacheCount, 0xDEADu);
    ASSERT_TRUE(PackFloat32ToHalf(logical.data(), logical.size(), places,
                                  half_buf.data(),
                                  half_buf.size() * sizeof(uint16_t)))
        << strided;
    for (int head = 0; head < kCacheHeads; ++head) {
      for (int depth = 0; depth < kCacheDepth; ++depth) {
        for (int at = 0; at < kCacheLength; ++at) {
          const size_t element =
              static_cast<size_t>((head * kCacheDepth + depth) * kCacheLength +
                                  at);
          const size_t place =
              strided
                  ? static_cast<size_t>(
                        (head * kCacheLength + at) * kCacheDepth + depth)
                  : element;
          EXPECT_EQ(half_buf[place], FloatToHalfBits(values[element]))
              << strided;
        }
      }
    }
    auto unpacked = UnpackHalfToFloat32(
        half_buf.data(), half_buf.size() * sizeof(uint16_t), places);
    ASSERT_TRUE(unpacked) << strided;
    EXPECT_EQ(*unpacked, logical) << strided;
  }

  // Invalid sizes, mismatched place counts, and out-of-range places fail.
  std::vector<uint16_t> half_buf(kCacheCount, 0);
  EXPECT_FALSE(PackFloat32ToHalf(logical.data(), logical.size() - 1, {},
                                 half_buf.data(),
                                 half_buf.size() * sizeof(uint16_t)));
  EXPECT_FALSE(PackFloat32ToHalf(logical.data(), logical.size(), {},
                                 half_buf.data(),
                                 (half_buf.size() - 1) * sizeof(uint16_t)));
  EXPECT_FALSE(PackFloat32ToHalf(logical.data(), logical.size(), {0, 1},
                                 half_buf.data(),
                                 half_buf.size() * sizeof(uint16_t)));
  EXPECT_FALSE(UnpackHalfToFloat32(half_buf.data(), 3, {}));
  EXPECT_FALSE(UnpackHalfToFloat32(half_buf.data(), 4, {0, 5}));
}

TEST(SignatureCheckCompareTest, FloatsCompareToTheTolerance) {
  const std::string ref = OneTensor("f_ref", "kv_cache_r_0", "float32", "[1,4]",
                                    1, Floats({1, -2, 4, 0}));
  const std::string near_run =
      OneTensor("f_near", "kv_cache_r_0", "float32", "[1,4]", 1,
                Floats({1, -2, 4.002f, 0}));
  auto same = Compare(ref, ref, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok);
  EXPECT_EQ(same->compared, 1);
  EXPECT_THAT(same->report,
              HasSubstr("call 0 decode kv_cache_r_0: relative 0 (0 of 4) "
                        "equal bits\n"));
  // 0.002 of 4 is 5e-4.
  auto loose = Compare(ref, near_run, 1e-3, "");
  ASSERT_TRUE(loose);
  EXPECT_TRUE(loose->ok) << loose->report;
  EXPECT_THAT(loose->report, Not(HasSubstr("equal bits")));
  auto tight = Compare(ref, near_run, 1e-4, "");
  ASSERT_TRUE(tight);
  EXPECT_FALSE(tight->ok);
  EXPECT_THAT(tight->report, HasSubstr("call 0 decode kv_cache_r_0"));
  EXPECT_THAT(tight->report, HasSubstr("(!)"));
}

TEST(SignatureCheckCompareTest, IntegersCompareExactly) {
  const std::string a(8, '\1');
  std::string b = a;
  b[5] = '\2';
  const std::string ref =
      OneTensor("i_ref", "draft_ids", "int32", "[1,2]", 1, a);
  const std::string test =
      OneTensor("i_test", "draft_ids", "int32", "[1,2]", 1, b);
  auto same = Compare(ref, ref, 1.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok);
  auto differ = Compare(ref, test, 1.0, "");
  ASSERT_TRUE(differ);
  EXPECT_FALSE(differ->ok);
  EXPECT_THAT(differ->report, HasSubstr("draft_ids: 1 of 2 differ (!)"));

  // int64 and bool stay exact even when tolerance > 0 and values differ by 1.
  std::string i64_a(8, '\0'), i64_b(8, '\0');
  i64_b[0] = '\1';
  auto i64_diff = Compare(
      OneTensor("i64_ref", "ids", "int64", "[1,1]", 1, i64_a),
      OneTensor("i64_test", "ids", "int64", "[1,1]", 1, i64_b), 1.0, "");
  ASSERT_TRUE(i64_diff);
  EXPECT_FALSE(i64_diff->ok);
  EXPECT_THAT(i64_diff->report, HasSubstr("ids: 1 of 1 differ (!)"));

  auto bool_diff = Compare(
      OneTensor("b_ref_exact", "mask", "bool", "[1,2]", 1, std::string("\0\1", 2)),
      OneTensor("b_test_exact", "mask", "bool", "[1,2]", 1, std::string("\1\1", 2)),
      1.0, "");
  ASSERT_TRUE(bool_diff);
  EXPECT_FALSE(bool_diff->ok);
  EXPECT_THAT(bool_diff->report, HasSubstr("mask: 1 of 2 differ (!)"));
}

TEST(SignatureCheckCompareTest, Int8ScalesAllowedDeltaWithTolerance) {
  auto bytes_of = [](std::initializer_list<int8_t> values) {
    std::string out;
    out.reserve(values.size());
    for (int8_t v : values) out.push_back(static_cast<char>(v));
    return out;
  };
  const std::string full_ref = OneTensor("i8_ref", "kv_cache_k_3", "int8",
                                         "[1,4]", 1, bytes_of({-128, -1, 0, 126}));
  const std::string plus_minus_one =
      OneTensor("i8_pm1", "kv_cache_k_3", "int8", "[1,4]", 1,
                bytes_of({-127, -1, 0, 125}));
  const std::string delta_four =
      OneTensor("i8_d4", "kv_cache_k_3", "int8", "[1,4]", 1,
                bytes_of({-128, 3, 0, 126}));
  const std::string delta_five =
      OneTensor("i8_d5", "kv_cache_k_3", "int8", "[1,4]", 1,
                bytes_of({-128, 4, 0, 126}));
  const std::string extreme =
      OneTensor("i8_ext", "kv_cache_k_3", "int8", "[1,4]", 1,
                bytes_of({127, -1, 0, 126}));

  // Exact match passes at tolerance 0 with allowed 0.
  const std::string exact_json = ::testing::TempDir() + "/i8_exact.json";
  auto exact = Compare(full_ref, full_ref, 0.0, exact_json);
  ASSERT_TRUE(exact);
  EXPECT_TRUE(exact->ok) << exact->report;
  EXPECT_THAT(exact->report,
              HasSubstr("kv_cache_k_3: 0 of 4 differ, max delta 0 (allowed 0)\n"));
  EXPECT_THAT(
      ReadAll(exact_json),
      HasSubstr("\"ok\":true,\"differing\":0,\"max_delta\":0,\"allowed\":0"));

  // At tolerance 0, even +/-1 fails in both Compare and Consistency.
  auto pm1_strict = Compare(full_ref, plus_minus_one, 0.0, "");
  ASSERT_TRUE(pm1_strict);
  EXPECT_FALSE(pm1_strict->ok);
  EXPECT_THAT(
      pm1_strict->report,
      HasSubstr("kv_cache_k_3: 2 of 4 differ, max delta 1 (allowed 0) (!)"));

  auto cons_strict = Consistency(full_ref, plus_minus_one, 0.0);
  ASSERT_TRUE(cons_strict);
  EXPECT_FALSE(cons_strict->ok);

  // With max|ref| = 128 and tolerance = 3e-2, allowed = 1 + floor(3.84) = 4.
  const std::string d4_json = ::testing::TempDir() + "/i8_d4.json";
  auto d4 = Compare(full_ref, delta_four, 3e-2, d4_json);
  ASSERT_TRUE(d4);
  EXPECT_TRUE(d4->ok) << d4->report;
  EXPECT_THAT(d4->report,
              HasSubstr("kv_cache_k_3: 1 of 4 differ, max delta 4 (allowed 4)\n"));
  EXPECT_THAT(
      ReadAll(d4_json),
      HasSubstr("\"ok\":true,\"differing\":1,\"max_delta\":4,\"allowed\":4"));

  const std::string d5_json = ::testing::TempDir() + "/i8_d5.json";
  auto d5 = Compare(full_ref, delta_five, 3e-2, d5_json);
  ASSERT_TRUE(d5);
  EXPECT_FALSE(d5->ok);
  EXPECT_THAT(
      d5->report,
      HasSubstr("kv_cache_k_3: 1 of 4 differ, max delta 5 (allowed 4) (!)"));
  EXPECT_THAT(
      ReadAll(d5_json),
      HasSubstr("\"ok\":false,\"differing\":1,\"max_delta\":5,\"allowed\":4"));

  // Small-range ref (max|ref| = 20) at tolerance = 3e-2: allowed = 1 + 0 = 1.
  const std::string small_ref = OneTensor("i8_sref", "kv_cache_k_3", "int8",
                                          "[1,4]", 1, bytes_of({-20, 0, 5, 19}));
  const std::string small_d1 = OneTensor("i8_sd1", "kv_cache_k_3", "int8",
                                         "[1,4]", 1, bytes_of({-19, 0, 5, 18}));
  const std::string small_d2 = OneTensor("i8_sd2", "kv_cache_k_3", "int8",
                                         "[1,4]", 1, bytes_of({-18, 0, 5, 19}));
  auto small_ok = Compare(small_ref, small_d1, 3e-2, "");
  ASSERT_TRUE(small_ok);
  EXPECT_TRUE(small_ok->ok) << small_ok->report;
  EXPECT_THAT(small_ok->report,
              HasSubstr("kv_cache_k_3: 2 of 4 differ, max delta 1 (allowed 1)\n"));
  auto small_fail = Compare(small_ref, small_d2, 3e-2, "");
  ASSERT_TRUE(small_fail);
  EXPECT_FALSE(small_fail->ok);
  EXPECT_THAT(
      small_fail->report,
      HasSubstr("kv_cache_k_3: 1 of 4 differ, max delta 2 (allowed 1) (!)"));

  // All-zero ref at positive tolerance allows +/-1, fails at 2.
  const std::string zero_ref = OneTensor("i8_zref", "kv_cache_k_3", "int8",
                                         "[1,2]", 1, bytes_of({0, 0}));
  const std::string zero_d1 = OneTensor("i8_zd1", "kv_cache_k_3", "int8",
                                        "[1,2]", 1, bytes_of({1, -1}));
  const std::string zero_d2 = OneTensor("i8_zd2", "kv_cache_k_3", "int8",
                                        "[1,2]", 1, bytes_of({2, 0}));
  auto zero_ok = Compare(zero_ref, zero_d1, 3e-2, "");
  ASSERT_TRUE(zero_ok);
  EXPECT_TRUE(zero_ok->ok) << zero_ok->report;
  EXPECT_THAT(zero_ok->report,
              HasSubstr("kv_cache_k_3: 2 of 2 differ, max delta 1 (allowed 1)\n"));
  auto zero_fail = Compare(zero_ref, zero_d2, 3e-2, "");
  ASSERT_TRUE(zero_fail);
  EXPECT_FALSE(zero_fail->ok);

  // Signed extremes (-128 vs 127 -> delta 255) exceed allowed = 129 at tol 1.0.
  const std::string ext_json = ::testing::TempDir() + "/i8_ext.json";
  auto ext = Compare(full_ref, extreme, 1.0, ext_json);
  ASSERT_TRUE(ext);
  EXPECT_FALSE(ext->ok);
  EXPECT_THAT(
      ext->report,
      HasSubstr("kv_cache_k_3: 1 of 4 differ, max delta 255 (allowed 129) (!)"));
  EXPECT_THAT(
      ReadAll(ext_json),
      HasSubstr("\"ok\":false,\"differing\":1,\"max_delta\":255,\"allowed\":129"));
}

TEST(SignatureCheckCompareTest, AnOpenBlockComparesItsLiveSlotsOnly) {
  // A ring of 4 slots, 2 wide, before position 6: slots 0 and 1 are live.
  const std::vector<float> ring = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<float> dead = ring, live = ring;
  dead[4] = dead[7] = 100;
  live[3] = 100;
  const char* name = "kv_cache_idx_ring_k_1";
  const std::string ref =
      OneTensor("r_ref", name, "float32", "[1,4,2]", 6, Floats(ring));
  auto fine = Compare(
      ref, OneTensor("r_dead", name, "float32", "[1,4,2]", 6, Floats(dead)),
      0.0, "");
  ASSERT_TRUE(fine);
  EXPECT_TRUE(fine->ok) << fine->report;
  auto wrong = Compare(
      ref, OneTensor("r_live", name, "float32", "[1,4,2]", 6, Floats(live)),
      0.0, "");
  ASSERT_TRUE(wrong);
  EXPECT_FALSE(wrong->ok);
  // The same bytes under another name are compared whole.
  auto whole = Compare(
      OneTensor("w_ref", "kv_cache_r_0", "float32", "[1,4,2]", 6, Floats(ring)),
      OneTensor("w_dead", "kv_cache_r_0", "float32", "[1,4,2]", 6,
                Floats(dead)),
      0.0, "");
  ASSERT_TRUE(whole);
  EXPECT_FALSE(whole->ok);
  // And a per-row copy of the ring under the ring's rule.
  const char* copy = "kv_cache_vstep0_idx_ring_k_1";
  auto step =
      Compare(OneTensor("s_ref", copy, "float32", "[1,4,2]", 6, Floats(ring)),
              OneTensor("s_dead", copy, "float32", "[1,4,2]", 6, Floats(dead)),
              0.0, "");
  ASSERT_TRUE(step);
  EXPECT_TRUE(step->ok) << step->report;
}

TEST(SignatureCheckCompareTest, AMissingTensorOrRunFails) {
  const std::string ref =
      OneTensor("m_ref", "kv_cache_r_0", "float32", "[1,1]", 1, Floats({1}));
  const std::string other =
      OneTensor("m_other", "kv_cache_r_1", "float32", "[1,1]", 1, Floats({1}));
  auto missing = Compare(ref, other, 1.0, "");
  ASSERT_TRUE(missing);
  EXPECT_FALSE(missing->ok);
  EXPECT_THAT(missing->report,
              HasSubstr("kv_cache_r_0: the test has no such tensor"));
  EXPECT_FALSE(Compare(ref, ::testing::TempDir() + "/no_such_run", 1.0, ""));
  const std::string failed = ::testing::TempDir() + "/m_failed";
  std::filesystem::create_directories(failed);
  WriteAll(
      failed + "/index.jsonl",
      "{\"call\":0,\"signature\":\"decode\",\"error\":\"it \\\"broke\\\"\"}\n");
  auto broken = Compare(ref, failed, 1.0, "");
  ASSERT_TRUE(broken);
  EXPECT_FALSE(broken->ok);
  EXPECT_THAT(broken->report, HasSubstr("the test failed: it \"broke\""));
  auto empty = Compare(failed, failed, 1.0, "");
  ASSERT_TRUE(empty);
  EXPECT_FALSE(empty->ok);
}

// An index line of a float32 tensor of a call of `width` rows from `pos`.
std::string Line(int call, const std::string& signature,
                 const std::string& tensor, const std::string& state,
                 const std::string& shape, int pos, int width, int next_pos,
                 bool stale, const std::string& file,
                 const std::string& dtype = "float32") {
  return absl::StrCat(
      "{\"call\":", call, ",\"signature\":\"", signature, "\",\"tensor\":\"",
      tensor, "\",\"kind\":\"", state.empty() ? "output" : "state",
      "\",\"state\":\"", state, "\",\"dtype\":\"", dtype,
      "\",\"shape\":", shape, ",\"pos\":", pos, ",\"rows\":", width,
      ",\"width\":", width, ",\"next_pos\":", next_pos,
      ",\"stale\":", stale ? "true" : "false", ",\"file\":\"", file, "\"}\n");
}

TEST(SignatureCheckConsistencyTest, RowsAndStatesMatchByPosition) {
  const std::string narrow = ::testing::TempDir() + "/c_narrow";
  const std::string wide = ::testing::TempDir() + "/c_wide";
  std::filesystem::create_directories(narrow);
  std::filesystem::create_directories(wide);
  // Two one-row calls from position 4, and one call of two rows.
  WriteAll(narrow + "/l4", Floats({1, 2}));
  WriteAll(narrow + "/l5", Floats({3, 4}));
  WriteAll(narrow + "/s5", Floats({5}));
  WriteAll(narrow + "/s6", Floats({6}));
  const char* state = "kv_cache_c_0";
  WriteAll(
      narrow + "/index.jsonl",
      Line(0, "decode", "logits", "", "[1,1,2]", 4, 1, 5, false, "l4") +
          Line(0, "decode", state, state, "[1,1]", 4, 1, 5, false, "s5") +
          Line(1, "decode", "logits", "", "[1,1,2]", 5, 1, 6, false, "l5") +
          Line(1, "decode", state, state, "[1,1]", 5, 1, 6, false, "s6"));
  WriteAll(wide + "/l", Floats({1, 2, 3, 4}));
  WriteAll(wide + "/s5", Floats({5}));
  WriteAll(wide + "/s6", Floats({6}));
  WriteAll(wide + "/old", Floats({7}));
  // The last line is a state that a rollback left alone: not compared.
  const std::string index =
      Line(0, "verify_2", "logits", "", "[1,2,2]", 4, 2, 6, false, "l") +
      Line(0, "verify_2", "kv_cache_vstep0_c_0", state, "[1,1]", 4, 2, 5, false,
           "s5") +
      Line(0, "verify_2", state, state, "[1,1]", 4, 2, 6, false, "s6") +
      Line(1, "decode", "kv_cache_k_1", "kv_cache_k_1", "[1,1]", 5, 1, 6, true,
           "old");
  WriteAll(wide + "/index.jsonl", index);
  auto verdict = Consistency(narrow, wide, 0.0);
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;
  EXPECT_EQ(verdict->compared, 4);
  EXPECT_THAT(verdict->report,
              HasSubstr("call 0 verify_2 logits row 1 (position 5): relative 0 "
                        "(0 of 4) equal bits"));
  EXPECT_THAT(verdict->report,
              HasSubstr("call 0 verify_2 kv_cache_vstep0_c_0 (kv_cache_c_0 "
                        "before position 5): relative 0 (0 of 5)"));
  // The second row's values in the first row's place.
  WriteAll(wide + "/l", Floats({3, 4, 3, 4}));
  auto rows = Consistency(narrow, wide, 0.1);
  ASSERT_TRUE(rows);
  EXPECT_FALSE(rows->ok);
  EXPECT_THAT(rows->report,
              HasSubstr("logits row 0 (position 4): relative 1 (2 of 2) (!)"));
  EXPECT_THAT(
      rows->report,
      HasSubstr("logits row 1 (position 5): relative 0 (0 of 4) equal"));
  WriteAll(wide + "/l", Floats({1, 2, 3, 4}));
  // A state after a position the other run did not reach has no counterpart.
  WriteAll(wide + "/index.jsonl", index + Line(1, "decode", state, state,
                                               "[1,1]", 6, 1, 7, false, "s6"));
  auto later = Consistency(narrow, wide, 0.1);
  ASSERT_TRUE(later);
  EXPECT_FALSE(later->ok);
  EXPECT_THAT(later->report,
              HasSubstr(absl::StrCat("call 1 decode kv_cache_c_0 (kv_cache_c_0 "
                                     "before position 7): ",
                                     narrow, " has no such state (!)")));
}

TEST(SignatureCheckCompareTest, ANaNMatchesNothingAndAnInfinityItself) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const auto run = [](const std::string& name,
                      const std::vector<float>& values) {
    return OneTensor(name, "logits", "float32", "[1,2]", 1, Floats(values));
  };
  const std::string nans = run("n_nan", {1, nan});
  for (const auto& [ref, test] :
       std::vector<std::pair<std::string, std::string>>{
           {nans, nans},
           {run("n_ref", {1, 2}), nans},
           {nans, run("n_test", {1, 2})},
           {run("n_all", {nan, nan}), run("n_all_too", {nan, nan})},
           {run("n_inf", {1, inf}), run("n_minus_inf", {1, -inf})}}) {
    auto verdict = Compare(ref, test, 1.0, "");
    ASSERT_TRUE(verdict);
    EXPECT_FALSE(verdict->ok) << verdict->report;
    EXPECT_THAT(verdict->report, HasSubstr("not finite (!)"));
    auto consistent = Consistency(ref, test, 1.0);
    ASSERT_TRUE(consistent);
    EXPECT_FALSE(consistent->ok) << consistent->report;
  }
  const std::string infinite = run("n_inf_too", {1, inf});
  auto same = Compare(infinite, infinite, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
}

TEST(SignatureCheckCompareTest, AnotherSignatureOrShapeIsNotTheTensor) {
  const std::string values = Floats({1, 2, 3, 4, 5, 6, 7, 8});
  const auto run = [&](const std::string& name, const std::string& signature,
                       const std::string& shape, int width) {
    const std::string dir = ::testing::TempDir() + "/" + name;
    std::filesystem::create_directories(dir);
    WriteAll(dir + "/t", values);
    WriteAll(dir + "/index.jsonl", Line(0, signature, "logits", "", shape, 0,
                                        width, width, false, "t"));
    return dir;
  };
  const std::string ref = run("t_ref", "decode", "[1,2,4]", 2);
  auto same = Compare(ref, ref, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  auto shape = Compare(ref, run("t_shape", "decode", "[1,4,2]", 4), 1.0, "");
  ASSERT_TRUE(shape);
  EXPECT_FALSE(shape->ok);
  EXPECT_THAT(shape->report,
              HasSubstr("call 0 decode logits: float32 [1,2,4], the test's is "
                        "of decode: float32 [1,4,2] (!)"));
  auto signature =
      Compare(ref, run("t_signature", "verify_2", "[1,2,4]", 2), 1.0, "");
  ASSERT_TRUE(signature);
  EXPECT_FALSE(signature->ok);
  // Rows of four values do not match rows of two that hold the same bytes.
  auto rows = Consistency(ref, run("t_rows", "decode", "[1,4,2]", 4), 1.0);
  ASSERT_TRUE(rows);
  EXPECT_FALSE(rows->ok);
  EXPECT_THAT(rows->report, HasSubstr("has no such row (!)"));
}

TEST(SignatureCheckCompareTest, AFileThatIsNotTheTensorFails) {
  const std::string ref = OneTensor("b_ref", "kv_cache_r_0", "float32", "[1,4]",
                                    1, Floats({1, 2, 3, 4}));
  // Fewer bytes than the shape says, none, and no file at all, on both sides.
  const std::string cut = OneTensor("b_cut", "kv_cache_r_0", "float32", "[1,4]",
                                    1, Floats({1, 2, 3}));
  const std::string empty =
      OneTensor("b_empty", "kv_cache_r_0", "float32", "[1,4]", 1, "");
  const std::string none =
      OneTensor("b_none", "kv_cache_r_0", "float32", "[0,4]", 1, "");
  const std::string directory =
      OneTensor("b_directory", "kv_cache_r_0", "float32", "[1,4]", 1, "");
  std::filesystem::remove(directory + "/t.raw");
  std::filesystem::create_directories(directory + "/t.raw");
  for (const std::string& broken : {cut, empty, none, directory}) {
    for (const auto& [a, b] : std::vector<std::pair<std::string, std::string>>{
             {ref, broken}, {broken, ref}, {broken, broken}}) {
      auto verdict = Compare(a, b, 1.0, "");
      ASSERT_TRUE(verdict);
      EXPECT_FALSE(verdict->ok) << broken << ": " << verdict->report;
      EXPECT_EQ(verdict->compared, 0);
      auto consistent = Consistency(a, b, 1.0);
      ASSERT_TRUE(consistent);
      EXPECT_FALSE(consistent->ok) << broken << ": " << consistent->report;
    }
  }
  auto bytes = Compare(ref, cut, 1.0, "");
  ASSERT_TRUE(bytes);
  EXPECT_THAT(bytes->report,
              HasSubstr("b_cut/t.raw holds 12 bytes, the tensor 16 (!)"));
}

TEST(SignatureCheckCompareTest, AnIndexLineWithoutItsFieldsIsMalformed) {
  const std::string dir = ::testing::TempDir() + "/x_malformed";
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/t", Floats({1, 2}));
  const std::string good =
      Line(0, "decode", "logits", "", "[1,1,2]", 0, 1, 1, false, "t");
  for (const auto& [from, to] :
       std::vector<std::pair<std::string, std::string>>{
           {"\"width\":1", "\"width\":0"},
           {"\"rows\":1", "\"rows\":0"},
           {"\"rows\":1", "\"rows\":2"},
           {"[1,1,2]", "[1,-1,2]"},
           {"\"file\":\"t\"", "\"file\":\"\""},
           {"\"kind\":\"output\"", "\"kind\":\"\""},
           {"\"dtype\":\"float32\"", "\"dtype\":\"\""},
           {"{\"call\"", "\"call\""},
           {"\"file\":\"t\"}", "\"file\":\"t"}}) {
    std::string line = good;
    line.replace(line.find(from), from.size(), to);
    WriteAll(dir + "/index.jsonl", line);
    auto compared = Compare(dir, dir, 1.0, "");
    ASSERT_FALSE(compared) << line;
    EXPECT_THAT(compared.Error().Message(), HasSubstr("Malformed index line"));
    EXPECT_FALSE(Consistency(dir, dir, 1.0)) << line;
  }
  WriteAll(dir + "/index.jsonl", good);
  auto fine = Consistency(dir, dir, 0.0);
  ASSERT_TRUE(fine);
  EXPECT_TRUE(fine->ok) << fine->report;
}

TEST(SignatureCheckCompareTest, TheRecordsAreJsonWhateverTheNames) {
  const std::string dir = ::testing::TempDir() + "/j_names";
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/t", Floats({1, 2}));
  // A quote (escaped in the index) and a tab in the tensor's name.
  WriteAll(dir + "/index.jsonl",
           Line(0, "decode", "a\\\"b\tc", "", "[1,1,2]", 0, 1, 1, false, "t"));
  const std::string json = dir + "/compare.json";
  auto verdict = Compare(dir, dir, 0.0, json);
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;
  std::ifstream in(json);
  std::string line;
  std::getline(in, line);
  EXPECT_EQ(line,
            "{\"call\":0,\"signature\":\"decode\",\"tensor\":\"a\\\"b c\","
            "\"ok\":true,\"relative\":0,\"error\":0,\"largest\":2,"
            "\"equal_bits\":true}");
}

TEST(SignatureCheckCompareTest, LogitsReportTheirTopAndExcuseIdsAtNearTies) {
  // Two rows of three logits and the index of each row's largest. The second
  // row's two largest are 0.001 apart.
  const auto run = [](const std::string& name, const std::vector<float>& logits,
                      const std::vector<int32_t>& ids, bool with_logits) {
    const std::string dir = ::testing::TempDir() + "/" + name;
    std::filesystem::create_directories(dir);
    WriteAll(dir + "/l", Floats(logits));
    WriteAll(dir + "/i",
             std::string(reinterpret_cast<const char*>(ids.data()), 8));
    WriteAll(dir + "/index.jsonl",
             (with_logits ? Line(0, "mtp_prime", "logits", "", "[1,2,3]", 0, 2,
                                 2, false, "l")
                          : std::string()) +
                 Line(0, "mtp_prime", "draft_ids", "", "[1,2]", 0, 2, 2, false,
                      "i", "int32"));
    return dir;
  };
  const std::vector<float> logits = {1, 5, 2, 3, 3.001f, 0};
  const std::string ref = run("k_ref", logits, {1, 1}, true);
  auto same = Compare(ref, ref, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  EXPECT_THAT(same->report,
              HasSubstr("equal bits; top-1 differs in 0 of 2 rows, smallest "
                        "margin 0.00099"));
  // The test's logits are off by 0.002 in one value: the other index wins.
  const std::string json = ::testing::TempDir() + "/k.json";
  auto tie =
      Compare(ref, run("k_tie", {1, 5, 2, 3.002f, 3.001f, 0}, {1, 0}, true),
              1e-3, json);
  ASSERT_TRUE(tie);
  EXPECT_TRUE(tie->ok) << tie->report;
  EXPECT_THAT(tie->report, HasSubstr("top-1 differs in 1 of 2 rows"));
  EXPECT_THAT(tie->report,
              HasSubstr("draft_ids: 1 of 2 differ, at near ties of the "
                        "logits\n"));
  std::ifstream in(json);
  const std::string records{std::istreambuf_iterator<char>(in), {}};
  EXPECT_THAT(records,
              HasSubstr("\"rows\":2,\"top1_differing\":1,\"margin\":"));
  EXPECT_THAT(records, HasSubstr("\"differing\":1,\"near_ties\":true}"));
  // Not excused: the same logits, so no error to blame; a row whose two
  // largest are 3 apart; no logits to look at.
  for (const std::string& test :
       {run("k_exact", logits, {1, 0}, true),
        run("k_clear", {1.002f, 5, 2, 3.002f, 3.001f, 0}, {0, 0}, true),
        run("k_blind", logits, {1, 0}, false)}) {
    auto verdict = Compare(ref, test, 1e-3, "");
    ASSERT_TRUE(verdict);
    EXPECT_FALSE(verdict->ok) << test << ": " << verdict->report;
    EXPECT_THAT(verdict->report, HasSubstr("draft_ids: "));
    EXPECT_THAT(verdict->report, HasSubstr(" differ (!)"));
  }
}

TEST(SignatureCheckCompareTest, IdsThatAreNotTheirLogitsLargestAreNotTies) {
  // A row of three logits and the index of its largest.
  const auto run = [](const std::string& name, const std::vector<float>& logits,
                      int32_t id) {
    const std::string dir = ::testing::TempDir() + "/" + name;
    std::filesystem::create_directories(dir);
    WriteAll(dir + "/l", Floats(logits));
    WriteAll(dir + "/i", std::string(reinterpret_cast<const char*>(&id), 4));
    WriteAll(dir + "/index.jsonl",
             Line(0, "mtp_step", "logits", "", "[1,1,3]", 0, 1, 1, false, "l") +
                 Line(0, "mtp_step", "draft_ids", "", "[1,1]", 0, 1, 1, false,
                      "i", "int32"));
    return dir;
  };
  const auto ok = [](const std::string& ref, const std::string& test) {
    const std::string json = test + "/compare.json";
    auto verdict = Compare(ref, test, 1e-3, json);
    EXPECT_TRUE(verdict);
    std::ifstream in(json);
    const std::string records{std::istreambuf_iterator<char>(in), {}};
    EXPECT_EQ(records.find("\"near_ties\":true") != records.npos,
              verdict && verdict->ok &&
                  records.find("\"differing\":1") != records.npos)
        << records;
    return verdict && verdict->ok;
  };
  // Two equal largest, the same in both runs: the lowest index is the one,
  // and no error excuses another.
  const std::vector<float> tie = {3, 3, -100};
  const std::string exact = run("y_exact", tie, 0);
  EXPECT_TRUE(ok(exact, run("y_exact_same", tie, 0)));
  EXPECT_FALSE(ok(exact, run("y_exact_second", tie, 1)));
  EXPECT_FALSE(ok(exact, run("y_exact_third", tie, 2)));
  // A near tie that the test's error turns: the test's index is excused if
  // it is the largest of the test's logits, and no other.
  const std::string near_run = run("y_near", {3, 3.001f, -100}, 1);
  const std::vector<float> turned = {3.002f, 3.001f, -100};
  EXPECT_TRUE(ok(near_run, run("y_turned", turned, 0)));
  EXPECT_FALSE(ok(near_run, run("y_smallest", turned, 2)));
  EXPECT_FALSE(ok(near_run, run("y_outside", turned, -999)));
  // Nor is the reference's, if it is not its own logits' largest.
  EXPECT_FALSE(ok(run("y_wrong_ref", {3, 3.001f, -100}, 0),
                  run("y_turned_too", turned, 1)));
  // Logits that do not compare excuse nothing.
  EXPECT_FALSE(ok(near_run, run("y_far", {103.002f, 3.001f, -100}, 0)));
  EXPECT_FALSE(ok(near_run, run("y_nan", {std::nanf(""), 3.001f, -100}, 0)));
}

TEST(SignatureCheckCompareTest, TheRecordsOfLogitsWithoutAMarginAreJson) {
  // A row of one logit has no second largest; a NaN has no order.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  int cases = 0;
  for (const auto& [shape, values] :
       std::vector<std::pair<std::string, std::vector<float>>>{
           {"[1,1,1]", {1}},
           {"[1,3,1]", {1, 2, 3}},
           {"[1,1,3]", {nan, 1, 2}},
           {"[1,1,3]", {nan, nan, nan}}}) {
    const std::string dir =
        absl::StrCat(::testing::TempDir(), "/z_margin", cases++);
    std::filesystem::create_directories(dir);
    WriteAll(dir + "/l", Floats(values));
    WriteAll(dir + "/index.jsonl",
             Line(0, "decode", "logits", "", shape, 0, 1, 1, false, "l"));
    const std::string json = dir + "/compare.json";
    ASSERT_TRUE(Compare(dir, dir, 1.0, json));
    std::ifstream in(json);
    const std::string records{std::istreambuf_iterator<char>(in), {}};
    EXPECT_THAT(records, HasSubstr(",\"margin\":null}"));
    for (const char* word : {"inf", "nan", "Inf", "NaN"}) {
      EXPECT_THAT(records, Not(HasSubstr(word))) << shape;
    }
  }
}

// ---------------------------------------------------------------------------
// Runs of a toy model: a row's activations are the sum of its embedding and
// of the three before it (the state, a shift register), plus terms of its
// position and of what its mask row hides; the logits are a projection.
// `decode` has one row, `verify_2` two and the state after its first.
// ---------------------------------------------------------------------------

constexpr int kWidth = 8;
constexpr int kTaps = 3;
constexpr int kContext = 16;
constexpr int kVocab = 12;

void AddSignature(artifact::Builder& b, const std::string& key, int rows,
                  bool unknown_input,
                  const std::string& state_name = "kv_cache_c_0") {
  const int32_t graph = b.NewSubgraph(key);
  const int32_t x = b.Input(b.F32("embeddings", {1, rows, kWidth}));
  const int32_t positions = b.Input(b.I32("input_pos", {rows}));
  const int32_t mask = b.Input(b.F32("mask", {1, 1, rows, kContext}));
  const int32_t state = b.Input(b.F32("state", {1, kTaps, kWidth}));
  std::vector<std::pair<std::string, int32_t>> inputs = {
      {"embeddings", x},
      {"input_pos", positions},
      {"mask", mask},
      {state_name, state}};
  const int32_t all = b.Concat({state, x}, 1, {1, kTaps + rows, kWidth});
  std::vector<int32_t> sums;
  for (int r = 0; r < rows; ++r) {
    sums.push_back(b.Reduce(tflite::BuiltinOperator_SUM,
                            b.Slice(all, {0, r, 0}, {1, kTaps + 1, kWidth}),
                            {1}, true, {1, 1, kWidth}));
  }
  int32_t hidden = rows == 1 ? sums[0] : b.Concat(sums, 1, {1, rows, kWidth});
  const int32_t eighth = b.ScalarF32("eighth", 0.125f);
  hidden =
      b.AddF(hidden,
             b.MulF(b.Reshape(b.Cast(positions, tflite::TensorType_FLOAT32),
                              {1, rows, 1}),
                    eighth, {1, rows, 1}),
             {1, rows, kWidth});
  // -1 per hidden position of the row: the mask is 0 or far below -1.
  const int32_t hides =
      b.Reduce(tflite::BuiltinOperator_SUM,
               b.Binary(tflite::BuiltinOperator_MAXIMUM, mask,
                        b.ScalarF32("minus_one", -1.0f),
                        tflite::TensorType_FLOAT32, {1, 1, rows, kContext}),
               {3}, false, {1, 1, rows});
  hidden = b.AddF(hidden,
                  b.MulF(b.Reshape(hides, {1, rows, 1}), eighth, {1, rows, 1}),
                  {1, rows, kWidth});
  if (unknown_input) {
    const int32_t extra = b.Input(b.F32("extra", {1, rows, kWidth}));
    inputs.emplace_back("temperature", extra);
    hidden = b.AddF(hidden, extra, {1, rows, kWidth});
  }
  const int32_t logits = b.BatchMatMul(
      hidden,
      b.ConstF32("head", {1, kWidth, kVocab},
                 artifact::Random(5).Values(kWidth * kVocab, 0.5f)),
      false, {1, rows, kVocab});
  std::vector<std::pair<std::string, int32_t>> outputs = {
      {"logits", logits},
      {"mtp_hidden", hidden},
      {state_name, b.Slice(all, {0, rows, 0}, {1, kTaps, kWidth})}};
  for (int t = 0; t + 1 < rows; ++t) {
    outputs.emplace_back(absl::StrCat("kv_cache_vstep", t, "_c_0"),
                         b.Slice(all, {0, t + 1, 0}, {1, kTaps, kWidth}));
  }
  for (const auto& [name, tensor] : outputs) b.Output(tensor);
  b.Signature(key, graph, inputs, outputs);
}

class SignatureCheckRunTest : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = absl::StrCat(
        ::testing::TempDir(), "/",
        ::testing::UnitTest::GetInstance()->current_test_info()->name());
    std::filesystem::create_directories(root_);
  }

  void WriteModel(bool unknown_input) {
    artifact::Builder b;
    AddSignature(b, "decode", 1, unknown_input);
    AddSignature(b, "verify_2", 2, false);
    WriteAll(root_ + "/toy.tflite", b.Pack());
  }

  RunOptions Options(const std::string& trajectory, const std::string& name) {
    RunOptions options;
    options.model = root_ + "/toy.tflite";
    options.out_dir = root_ + "/" + name;
    options.trajectory = trajectory;
    options.steps = 6;
    options.start = 3;
    return options;
  }

  std::string RunTo(const std::string& trajectory, const std::string& name) {
    const RunOptions options = Options(trajectory, name);
    auto run = signature_check::Run(options);
    EXPECT_TRUE(run) << trajectory << ": " << run.Error();
    return options.out_dir;
  }

  std::string root_;
};

TEST_F(SignatureCheckRunTest, AWideCallIsItsRowsOneAtATime) {
  WriteModel(false);
  const std::string decode = RunTo("decode", "decode");
  // Six calls, each its logits, its activations and the state.
  EXPECT_EQ(Lines(ReadAll(decode + "/index.jsonl"), "\"call\""), 18);
  // With one kept row the calls after the wide one read the state after its
  // first row: they match the one-row calls only if the rollback restored it.
  for (const int kept : {1, 2}) {
    const std::string verify =
        RunTo(absl::StrCat("verify:2:", kept), absl::StrCat("kept_", kept));
    auto verdict = Consistency(decode, verify, 1e-6);
    ASSERT_TRUE(verdict);
    EXPECT_TRUE(verdict->ok) << verdict->report;
    // Three one-row calls (a row of each output and the state), and the two
    // rows of each output, the state and its copy after the first row.
    EXPECT_EQ(verdict->compared, 9 + 6) << verdict->report;
    EXPECT_THAT(verdict->report,
                HasSubstr("call 1 verify_2 kv_cache_vstep0_c_0 (kv_cache_c_0 "
                          "before position 5)"));
    EXPECT_THAT(verdict->report,
                HasSubstr("call 1 verify_2 logits row 1 (position 5)"));
    EXPECT_EQ(Lines(verdict->report, "(!)"), 0);
    // The calls after it are at the positions after the kept rows.
    EXPECT_THAT(ReadAll(verify + "/index.jsonl"),
                HasSubstr(absl::StrCat(
                    "{\"call\":2,\"signature\":\"decode\",\"tensor\":"
                    "\"logits\",\"kind\":\"output\",\"state\":\"\","
                    "\"dtype\":\"float32\",\"shape\":[1,1,12],\"pos\":",
                    4 + kept, ",")));
  }
}

TEST_F(SignatureCheckRunTest, AWrongPerRowStateOrRowIsNamed) {
  WriteModel(false);
  const std::string decode = RunTo("decode", "decode");
  const std::string verify = RunTo("verify:2:1", "verify");
  for (const char* file : {"c001.kv_cache_vstep0_c_0.raw", "c001.logits.raw"}) {
    const std::string original = ReadAll(verify + "/" + file);
    ASSERT_FALSE(original.empty()) << file;
    std::string flipped = original;
    flipped[flipped.size() - 1] ^= 0x40;  // the last value's exponent
    WriteAll(verify + "/" + file, flipped);
    auto verdict = Consistency(decode, verify, 1e-6);
    ASSERT_TRUE(verdict);
    EXPECT_FALSE(verdict->ok) << file;
    EXPECT_EQ(Lines(verdict->report, "(!)"), 1) << verdict->report;
    WriteAll(verify + "/" + file, original);
  }
  auto restored = Consistency(decode, verify, 1e-6);
  ASSERT_TRUE(restored);
  EXPECT_TRUE(restored->ok);
}

TEST_F(SignatureCheckRunTest,
       ARunComparesWithItselfExactlyAndNamesAFlippedByte) {
  WriteModel(false);
  const std::string run = RunTo("verify:2:1", "run");
  const std::string json = root_ + "/compare.json";
  auto same = Compare(run, run, 0.0, json);
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  EXPECT_EQ(same->compared, 13);
  EXPECT_EQ(Lines(same->report, "relative 0 (0 of "), 13);
  EXPECT_EQ(Lines(same->report, "equal bits"), 13);
  EXPECT_EQ(Lines(ReadAll(json), "\"ok\":true"), 13);
  const std::string copy = root_ + "/copy";
  std::filesystem::copy(run, copy);
  std::string bytes = ReadAll(copy + "/c001.mtp_hidden.raw");
  ASSERT_FALSE(bytes.empty());
  bytes[0] ^= 1;  // the lowest bit of the first value
  WriteAll(copy + "/c001.mtp_hidden.raw", bytes);
  auto differ = Compare(run, copy, 0.0, "");
  ASSERT_TRUE(differ);
  EXPECT_FALSE(differ->ok);
  EXPECT_EQ(Lines(differ->report, "(!)"), 1);
  EXPECT_THAT(differ->report,
              HasSubstr("call 1 verify_2 mtp_hidden: relative"));
  // Within a tolerance.
  auto close = Compare(run, copy, 1e-3, "");
  ASSERT_TRUE(close);
  EXPECT_TRUE(close->ok) << close->report;
}

TEST_F(SignatureCheckRunTest, ADecodeRunThatIsTooShortFailsTheCheck) {
  WriteModel(false);
  RunOptions options = Options("decode", "short");
  options.steps = 2;
  ASSERT_TRUE(signature_check::Run(options));
  const std::string verify = RunTo("verify:2:1", "verify");
  auto verdict = Consistency(options.out_dir, verify, 1e-6);
  ASSERT_TRUE(verdict);
  EXPECT_FALSE(verdict->ok);
  EXPECT_THAT(verdict->report, HasSubstr("has no such row (!)"));
  EXPECT_THAT(verdict->report, HasSubstr("has no such state (!)"));
}

TEST_F(SignatureCheckRunTest, RunsDependOnTheSeedAndTheStartOnly) {
  WriteModel(false);
  const std::string a = RunTo("decode", "a");
  const std::string b = RunTo("decode", "b");
  auto same = Compare(a, b, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
  RunOptions seeded = Options("decode", "seeded");
  seeded.seed = 2;
  ASSERT_TRUE(signature_check::Run(seeded));
  auto other = Compare(a, seeded.out_dir, 1e-3, "");
  ASSERT_TRUE(other);
  EXPECT_FALSE(other->ok);
  // The masked value is not in the result: a row's mask hides whole
  // positions, whatever stands for hidden.
  RunOptions masked = Options("decode", "masked");
  masked.masked_value = -1e4f;
  ASSERT_TRUE(signature_check::Run(masked));
  auto hidden = Compare(a, masked.out_dir, 0.0, "");
  ASSERT_TRUE(hidden);
  EXPECT_TRUE(hidden->ok) << hidden->report;
}

TEST_F(SignatureCheckRunTest, AnInputWithoutARuleFailsTheCallAndIsNamed) {
  WriteModel(true);
  const RunOptions options = Options("verify:2:1", "unknown");
  auto run = signature_check::Run(options);
  EXPECT_FALSE(run);
  const std::string index = ReadAll(options.out_dir + "/index.jsonl");
  // The three decode calls fail, the wide call between them is written.
  EXPECT_EQ(Lines(index, "there is no rule to fill input temperature"), 3);
  EXPECT_EQ(Lines(index, "\"signature\":\"verify_2\",\"tensor\""), 4);
  auto verdict = Compare(options.out_dir, options.out_dir, 1.0, "");
  ASSERT_TRUE(verdict);
  EXPECT_FALSE(verdict->ok);
}

TEST_F(SignatureCheckRunTest, ASignatureThatCannotRunDoesNotStopTheOthers) {
  // A third signature with an op that no kernel knows, and no positions: not
  // a `verify*` of any width. (LiteRT's CPU prepares a signature when it
  // first runs, so this passes without the selection of signatures too; what
  // the selection spares is the plugin's engines.)
  artifact::Builder b;
  AddSignature(b, "decode", 1, false);
  AddSignature(b, "verify_2", 2, false);
  const int32_t graph = b.NewSubgraph("verify_3");
  const int32_t x = b.Input(b.F32("x", {1, 4}));
  const int32_t y = b.F32("y", {1, 4});
  b.Custom("no_such_kernel", {x}, {y});
  b.Output(y);
  b.Signature("verify_3", graph, {{"x", x}}, {{"y", y}});
  WriteAll(root_ + "/toy.tflite", b.Pack());
  const std::string decode = RunTo("decode", "decode");
  const std::string verify = RunTo("verify:2:1", "verify");
  auto verdict = Consistency(decode, verify, 1e-6);
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;
}

TEST_F(SignatureCheckRunTest, ReplaysRecordedCalls) {
  WriteModel(false);
  // Three calls of `decode` at position 0 with a mask that hides nothing:
  // embeddings of ones, of twos and of threes. The activations are then the
  // sum of the row and of the state's rows.
  const std::string dir = root_ + "/recorded";
  std::filesystem::create_directories(dir);
  for (int call = 0; call < 3; ++call) {
    WriteAll(absl::StrCat(dir, "/e", call),
             Floats(std::vector<float>(kWidth, call + 1.0f)));
  }
  WriteAll(dir + "/p", std::string(4, '\0'));
  WriteAll(dir + "/m", Floats(std::vector<float>(kContext, 0.0f)));
  WriteAll(dir + "/zeros", Floats(std::vector<float>(kTaps * kWidth, 0.0f)));
  // The state on the first line only; a file by its name in the directory,
  // and one by its whole path.
  WriteAll(dir + "/manifest.txt",
           absl::StrCat(
               "step0 embeddings=e0 input_pos=p mask=m kv_cache_c_0=zeros\n",
               "\n", "step1 embeddings=e1 input_pos=p mask=m\n",
               "step2 embeddings=", dir, "/e2 input_pos=p\tmask=m\r\n"));
  RunOptions chained = Options("", "chained");
  chained.signature = "decode";
  chained.recorded_inputs = dir;
  chained.carry = {"kv_cache_*"};
  auto run = signature_check::Run(chained);
  ASSERT_TRUE(run) << run.Error();
  const float sums[] = {1.0f, 3.0f, 6.0f};
  for (int call = 0; call < 3; ++call) {
    const std::string bytes =
        ReadAll(absl::StrCat(chained.out_dir, "/c00", call, ".mtp_hidden.raw"));
    ASSERT_EQ(bytes, Floats(std::vector<float>(kWidth, sums[call]))) << call;
  }
  EXPECT_EQ(Lines(ReadAll(chained.out_dir + "/index.jsonl"), "\"call\""), 9);
  // The same calls, each with the state that the call before wrote, from
  // its file.
  const std::string each = root_ + "/each";
  std::filesystem::create_directories(each);
  WriteAll(each + "/manifest.txt",
           absl::StrCat("a embeddings=", dir, "/e0 input_pos=", dir,
                        "/p mask=", dir, "/m kv_cache_c_0=", dir, "/zeros\n",
                        "b embeddings=", dir, "/e1 input_pos=", dir,
                        "/p mask=", dir, "/m kv_cache_c_0=", chained.out_dir,
                        "/c000.kv_cache_c_0.raw\n", "c embeddings=", dir,
                        "/e2 input_pos=", dir, "/p mask=", dir,
                        "/m kv_cache_c_0=", chained.out_dir,
                        "/c001.kv_cache_c_0.raw\n"));
  RunOptions isolated = Options("", "isolated");
  isolated.signature = "decode";
  isolated.recorded_inputs = each;
  ASSERT_TRUE(signature_check::Run(isolated));
  auto verdict = Compare(chained.out_dir, isolated.out_dir, 0.0, "");
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;
  EXPECT_EQ(verdict->compared, 9);
}

TEST_F(SignatureCheckRunTest, ARecordedCallWithoutItsInputsFails) {
  WriteModel(false);
  const std::string dir = root_ + "/recorded";
  std::filesystem::create_directories(dir);
  WriteAll(dir + "/e", Floats(std::vector<float>(kWidth, 1.0f)));
  WriteAll(dir + "/short", Floats(std::vector<float>(kWidth - 1, 1.0f)));
  WriteAll(dir + "/p", std::string(4, '\0'));
  WriteAll(dir + "/m", Floats(std::vector<float>(kContext, 0.0f)));
  WriteAll(dir + "/zeros", Floats(std::vector<float>(kTaps * kWidth, 0.0f)));
  const std::string whole =
      "x embeddings=e input_pos=p mask=m kv_cache_c_0=zeros\n";
  struct Case {
    std::string manifest;
    std::vector<std::string> carry;
    std::string error;
  };
  const std::vector<Case> cases = {
      // A state that no pattern carries, or only patterns of other names.
      {whole + "x embeddings=e input_pos=p mask=m\n",
       {},
       "no file for input kv_cache_c_0"},
      {whole + "x embeddings=e input_pos=p mask=m\n",
       {"kv_cache_r_*"},
       "no file for input kv_cache_c_0"},
      // An input that is no state cannot be carried.
      {whole + "x embeddings=e input_pos=p kv_cache_c_0=zeros\n",
       {"*"},
       "no file for input mask, which is no state to carry"},
      // A file of another size, one that is not there, a line that is none.
      {"x embeddings=short input_pos=p mask=m kv_cache_c_0=zeros\n",
       {},
       "input embeddings from "},
      {"x embeddings=none input_pos=p mask=m kv_cache_c_0=zeros\n",
       {},
       "/none is not a file"},
      {"x embeddings input_pos=p mask=m kv_cache_c_0=zeros\n",
       {},
       "Malformed manifest line"}};
  for (size_t i = 0; i < cases.size(); ++i) {
    WriteAll(dir + "/manifest.txt", cases[i].manifest);
    RunOptions options = Options("", absl::StrCat("case", i));
    options.signature = "decode";
    options.recorded_inputs = dir;
    options.carry = cases[i].carry;
    EXPECT_FALSE(signature_check::Run(options)) << i;
    EXPECT_THAT(ReadAll(options.out_dir + "/index.jsonl"),
                HasSubstr(cases[i].error))
        << i;
  }
  // A whole line still runs after a line that failed; no manifest, and a
  // signature the model has not.
  WriteAll(dir + "/manifest.txt",
           "x embeddings=e input_pos=p mask=m\n" + whole);
  RunOptions options = Options("", "after");
  options.signature = "decode";
  options.recorded_inputs = dir;
  EXPECT_FALSE(signature_check::Run(options));
  const std::string index = ReadAll(options.out_dir + "/index.jsonl");
  EXPECT_EQ(Lines(index, "\"error\""), 1);
  EXPECT_EQ(Lines(index, "{\"call\":1,\"signature\":\"decode\",\"tensor\""), 3);
  options.signature = "prefill";
  EXPECT_FALSE(signature_check::Run(options));
  // No signature named, a manifest without a call, no manifest: each is a
  // line of the index.
  const std::vector<std::pair<std::string, std::string>> failures = {
      {"no_name", "Recorded inputs are of a signature"},
      {"no_call", "manifest.txt has no call"},
      {"no_manifest", "Cannot open "}};
  for (const auto& [name, error] : failures) {
    RunOptions none = Options("", name);
    none.signature = name == "no_name" ? "" : "decode";
    none.recorded_inputs = name == "no_manifest" ? root_ + "/nowhere" : dir;
    WriteAll(dir + "/manifest.txt", name == "no_call" ? "\n \n" : whole);
    EXPECT_FALSE(signature_check::Run(none)) << name;
    EXPECT_THAT(ReadAll(none.out_dir + "/index.jsonl"), HasSubstr(error))
        << name;
  }
}

TEST_F(SignatureCheckRunTest, ARecordedCallIsAtItsRecordedPosition) {
  // The toy model with its state under the name of an indexer's open block:
  // three slots, of which those below the position after the call modulo 3
  // are compared.
  artifact::Builder b;
  AddSignature(b, "decode", 1, false, "kv_cache_idx_ring_k_0");
  AddSignature(b, "verify_2", 2, false, "kv_cache_idx_ring_k_0");
  WriteAll(root_ + "/toy.tflite", b.Pack());
  const std::string dir = root_ + "/recorded";
  std::filesystem::create_directories(dir);
  const auto ints = [](const std::vector<int32_t>& values) {
    return std::string(reinterpret_cast<const char*>(values.data()),
                       values.size() * sizeof(int32_t));
  };
  WriteAll(dir + "/e", Floats(std::vector<float>(kWidth, 1.0f)));
  WriteAll(dir + "/e2", Floats(std::vector<float>(2 * kWidth, 1.0f)));
  WriteAll(dir + "/m", Floats(std::vector<float>(kContext, 0.0f)));
  WriteAll(dir + "/m2", Floats(std::vector<float>(2 * kContext, 0.0f)));
  WriteAll(dir + "/s", Floats(std::vector<float>(kTaps * kWidth, 2.0f)));
  WriteAll(dir + "/p4", ints({4}));
  WriteAll(dir + "/p45", ints({4, 5}));
  WriteAll(dir + "/p44", ints({4, 4}));
  const auto replay = [&](const std::string& name, const std::string& signature,
                          const std::string& line) {
    WriteAll(dir + "/manifest.txt", line + "\n");
    RunOptions options = Options("", name);
    options.signature = signature;
    options.recorded_inputs = dir;
    auto run = signature_check::Run(options);
    EXPECT_TRUE(run) << name << ": " << run.Error();
    return options.out_dir;
  };
  const std::string state = " kv_cache_idx_ring_k_0=s";
  // One row at position 4: the state is the one before position 5, two of
  // its three slots live.
  const std::string one =
      replay("one", "decode", "x embeddings=e input_pos=p4 mask=m" + state);
  EXPECT_THAT(ReadAll(one + "/index.jsonl"),
              HasSubstr("\"tensor\":\"kv_cache_idx_ring_k_0\",\"kind\":"
                        "\"state\",\"state\":\"kv_cache_idx_ring_k_0\","
                        "\"dtype\":\"float32\",\"shape\":[1,3,8],\"pos\":4,"
                        "\"rows\":1,\"width\":1,\"next_pos\":5,"));
  const std::string other =
      replay("other", "decode", "x embeddings=e input_pos=p4 mask=m" + state);
  const std::string file = other + "/c000.kv_cache_idx_ring_k_0.raw";
  const std::string bytes = ReadAll(file);
  ASSERT_EQ(bytes.size(), kTaps * kWidth * sizeof(float));
  for (const size_t slot : {2, 0}) {
    std::string changed = bytes;
    changed[(slot * kWidth + 1) * sizeof(float) - 1] ^= 0x40;
    WriteAll(file, changed);
    auto verdict = Compare(one, other, 0.0, "");
    ASSERT_TRUE(verdict);
    EXPECT_EQ(verdict->ok, slot == 2) << slot << ": " << verdict->report;
  }
  // Two rows at positions 4 and 5; and one row with a padding row, which
  // repeats the position.
  EXPECT_THAT(ReadAll(replay("two", "verify_2",
                             "x embeddings=e2 input_pos=p45 mask=m2" + state) +
                      "/index.jsonl"),
              HasSubstr("\"tensor\":\"logits\",\"kind\":\"output\","
                        "\"state\":\"\",\"dtype\":\"float32\",\"shape\":"
                        "[1,2,12],\"pos\":4,\"rows\":2,\"width\":2,"
                        "\"next_pos\":6,"));
  EXPECT_THAT(ReadAll(replay("padded", "verify_2",
                             "x embeddings=e2 input_pos=p44 mask=m2" + state) +
                      "/index.jsonl"),
              HasSubstr("\"pos\":4,\"rows\":1,\"width\":2,\"next_pos\":5,"));
}

TEST_F(SignatureCheckRunTest, AManifestsFileIsInItsDirectoryFirst) {
  WriteModel(false);
  // A file of the manifest's name where the test runs must not be the one
  // that is read: this one is too short for the input.
  const std::string dir = root_ + "/recorded";
  std::filesystem::create_directories(dir);
  const std::string name =
      absl::StrCat("signature_check_test_",
                   ::testing::UnitTest::GetInstance()->random_seed(), ".raw");
  WriteAll(dir + "/" + name, Floats(std::vector<float>(kWidth, 1.0f)));
  WriteAll(dir + "/p", std::string(4, '\0'));
  WriteAll(dir + "/m", Floats(std::vector<float>(kContext, 0.0f)));
  WriteAll(dir + "/zeros", Floats(std::vector<float>(kTaps * kWidth, 0.0f)));
  WriteAll(dir + "/manifest.txt",
           "x embeddings=" + name + " input_pos=p mask=m kv_cache_c_0=zeros\n");
  std::error_code error;
  const std::string here =
      (std::filesystem::current_path(error) / name).string();
  WriteAll(here, "abc");
  RunOptions options = Options("", "run");
  options.signature = "decode";
  options.recorded_inputs = dir;
  auto run = signature_check::Run(options);
  std::filesystem::remove(here, error);
  EXPECT_TRUE(run) << run.Error();
}

TEST_F(SignatureCheckRunTest, TrajectoriesTheModelCannotRunAreErrors) {
  WriteModel(false);
  EXPECT_FALSE(signature_check::Run(Options("verify:3:1", "no_width")));
  EXPECT_FALSE(signature_check::Run(Options("verify:2:3", "kept_too_many")));
  EXPECT_FALSE(signature_check::Run(Options("prefill", "unknown")));
  for (int field = 0; field < 3; ++field) {
    RunOptions options = Options("decode", "out_of_range");
    (field == 0   ? options.start
     : field == 1 ? options.steps
                  : options.max_dump_mb) = -1;
    auto run = signature_check::Run(options);
    ASSERT_FALSE(run) << field;
    EXPECT_THAT(run.Error().Message(), HasSubstr("The start is 0 or more"));
  }
  RunOptions none = Options("decode", "no_steps");
  none.steps = 0;
  EXPECT_FALSE(signature_check::Run(none));
  // A run through a plugin that is not there is no run: LiteRT would run it
  // on the CPU and it would compare as if it were the plugin's.
  RunOptions unplugged = Options("decode", "unplugged");
  unplugged.npu = true;
  unplugged.runtime_libs = root_ + "/no_libraries";
  unsetenv(kAotModelPathVariable);
  unsetenv(kAotCacheDirVariable);
  auto no_plugin = signature_check::Run(unplugged);
  ASSERT_FALSE(no_plugin);
  EXPECT_THAT(no_plugin.Error().Message(),
              HasSubstr("No op of the model went to the plugin"));
  EXPECT_EQ(Lines(ReadAll(unplugged.out_dir + "/index.jsonl"), "\"tensor\""),
            0);
  // A run through the plugin names the model's file and a directory of its
  // own to the plugin's weight store, unless the environment has.
  const auto variable = [](const char* name) {
    const char* value = std::getenv(name);
    return std::string(value == nullptr ? "(none)" : value);
  };
  EXPECT_EQ(variable(kAotModelPathVariable), unplugged.model);
  EXPECT_EQ(variable(kAotCacheDirVariable), unplugged.out_dir + "/aot_cache");
  EXPECT_TRUE(std::filesystem::is_directory(unplugged.out_dir + "/aot_cache"));
  setenv(kAotModelPathVariable, "elsewhere.tflite", /*overwrite=*/1);
  setenv(kAotCacheDirVariable, "elsewhere", /*overwrite=*/1);
  unplugged.out_dir = root_ + "/unplugged_again";
  EXPECT_FALSE(signature_check::Run(unplugged));
  EXPECT_EQ(variable(kAotModelPathVariable), "elsewhere.tflite");
  EXPECT_EQ(variable(kAotCacheDirVariable), "elsewhere");
  EXPECT_FALSE(std::filesystem::exists(unplugged.out_dir + "/aot_cache"));
  // An empty value is none: the plugin reads it as unset.
  setenv(kAotModelPathVariable, "", /*overwrite=*/1);
  setenv(kAotCacheDirVariable, "", /*overwrite=*/1);
  EXPECT_FALSE(signature_check::Run(unplugged));
  EXPECT_EQ(variable(kAotModelPathVariable), unplugged.model);
  EXPECT_EQ(variable(kAotCacheDirVariable), unplugged.out_dir + "/aot_cache");
  EXPECT_TRUE(std::filesystem::is_directory(unplugged.out_dir + "/aot_cache"));
  unsetenv(kAotModelPathVariable);
  unsetenv(kAotCacheDirVariable);
  // The CPU's run names neither.
  ASSERT_TRUE(signature_check::Run(Options("decode", "cpu_names_none")));
  EXPECT_EQ(variable(kAotModelPathVariable), "(none)");
  EXPECT_EQ(variable(kAotCacheDirVariable), "(none)");
  RunOptions missing = Options("decode", "missing");
  missing.model = root_ + "/none.tflite";
  EXPECT_FALSE(signature_check::Run(missing));
  EXPECT_THAT(ReadAll(missing.out_dir + "/index.jsonl"),
              HasSubstr("\"signature\":\"the model\",\"error\":"));
}

// ---------------------------------------------------------------------------
// A toy drafter over the toy model's activations: a row writes its `hidden`
// into its slot of a ring, and its `projected` is twice its `hidden`, plus
// the slots its mask row attends (after the call's writes), plus its
// position / 8; `draft_ids` is the index of the largest of its embedding.
// `mtp_step` has one row, `mtp_prime` four.
// ---------------------------------------------------------------------------

constexpr int kRing = 16;
constexpr int kEmbedding = 4;

void AddDrafterSignature(artifact::Builder& b, const std::string& key,
                         int rows) {
  const auto f32 = tflite::TensorType_FLOAT32;
  const int32_t graph = b.NewSubgraph(key);
  const int32_t embeddings =
      b.Input(b.F32("embeddings", {1, rows, kEmbedding}));
  const int32_t hidden = b.Input(b.F32("hidden", {1, rows, kWidth}));
  const int32_t positions = b.Input(b.I32("input_pos", {rows}));
  const int32_t slots = b.Input(b.I32("cache_slot", {rows}));
  const int32_t mask = b.Input(b.F32("mask", {1, 1, rows, kRing}));
  const int32_t ring = b.Input(b.F32("ring", {1, 1, kRing, kWidth}));
  // Slot s takes row r where cache_slot[r] is s, and keeps its own otherwise.
  const int32_t takes =
      b.Cast(b.Compare(tflite::BuiltinOperator_EQUAL,
                       b.Reshape(b.Iota("slot", kRing), {1, kRing, 1}),
                       b.Reshape(slots, {1, 1, rows}), {1, kRing, rows}),
             f32);
  const int32_t keeps = b.Binary(
      tflite::BuiltinOperator_SUB, b.ScalarF32("one", 1.0f),
      b.Reduce(tflite::BuiltinOperator_SUM, takes, {2}, true, {1, kRing, 1}),
      f32, {1, kRing, 1});
  const int32_t next = b.AddF(
      b.MulF(b.Reshape(ring, {1, kRing, kWidth}), keeps, {1, kRing, kWidth}),
      b.BatchMatMul(takes, hidden, false, {1, kRing, kWidth}),
      {1, kRing, kWidth});
  // 1 for a slot the mask attends (0), 0 for one it hides (far below -1).
  const int32_t attends =
      b.AddF(b.Binary(tflite::BuiltinOperator_MAXIMUM,
                      b.Reshape(mask, {1, rows, kRing}),
                      b.ScalarF32("minus_one", -1.0f), f32, {1, rows, kRing}),
             b.ScalarF32("one_more", 1.0f), {1, rows, kRing});
  int32_t projected =
      b.AddF(b.MulF(hidden, b.ScalarF32("two", 2.0f), {1, rows, kWidth}),
             b.BatchMatMul(attends, next, false, {1, rows, kWidth}),
             {1, rows, kWidth});
  projected = b.AddF(projected,
                     b.MulF(b.Reshape(b.Cast(positions, f32), {1, rows, 1}),
                            b.ScalarF32("eighth", 0.125f), {1, rows, 1}),
                     {1, rows, kWidth});
  const int32_t ids = b.I32("ids", {1, rows});
  tflite::ArgMaxOptionsT arg_max;
  arg_max.output_type = tflite::TensorType_INT32;
  b.Op(tflite::BuiltinOperator_ARG_MAX, {embeddings, b.ScalarI32("last", 2)},
       {ids})
      .builtin_options.Set(arg_max);
  const std::vector<std::pair<std::string, int32_t>> outputs = {
      {"draft_ids", ids},
      {"projected", projected},
      {"mtp_kv_k", b.Reshape(next, {1, 1, kRing, kWidth})}};
  for (const auto& [name, tensor] : outputs) b.Output(tensor);
  b.Signature(key, graph,
              {{"embeddings", embeddings},
               {"hidden", hidden},
               {"input_pos", positions},
               {"cache_slot", slots},
               {"mask", mask},
               {"mtp_kv_k", ring}},
              outputs);
}

class SignatureCheckDrafterTest : public SignatureCheckRunTest {
 protected:
  void SetUp() override {
    SignatureCheckRunTest::SetUp();
    WriteModel(false);
    decode_ = RunTo("decode", "decode");  // positions 3 to 8
    artifact::Builder b;
    AddDrafterSignature(b, "mtp_step", 1);
    AddDrafterSignature(b, "mtp_prime", 4);
    WriteAll(root_ + "/drafter.tflite", b.Pack());
  }

  RunOptions Drafter(const std::string& trajectory, const std::string& name) {
    RunOptions options = Options(trajectory, name);
    options.model = root_ + "/drafter.tflite";
    options.hidden_from = decode_;
    return options;
  }

  std::string RunDrafter(const std::string& trajectory,
                         const std::string& name) {
    const RunOptions options = Drafter(trajectory, name);
    auto run = signature_check::Run(options);
    EXPECT_TRUE(run) << trajectory << ": " << run.Error();
    return options.out_dir;
  }

  static std::vector<float> Values(const std::string& path) {
    const std::string bytes = ReadAll(path);
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    return values;
  }

  std::string decode_;
};

TEST_F(SignatureCheckDrafterTest, ARowReadsWhatAHostFeedsIt) {
  const std::string prime = RunDrafter("mtp:prime", "prime");
  // The streams of positions 3 to 6, the rows of the priming call.
  std::vector<std::vector<float>> hidden;
  for (int call = 0; call < 4; ++call) {
    hidden.push_back(
        Values(absl::StrCat(decode_, "/c00", call, ".mtp_hidden.raw")));
    ASSERT_EQ(hidden.back().size(), kWidth);
  }
  // Row r: twice its streams, the slots of the rows up to it (the rows after
  // it have written theirs, and its mask row hides them), its position / 8.
  const std::vector<float> projected = Values(prime + "/c000.projected.raw");
  ASSERT_EQ(projected.size(), 4 * kWidth);
  std::vector<float> ring(kWidth, 0.0f);  // the sum of the slots
  for (int r = 0; r < 4; ++r) {
    for (int i = 0; i < kWidth; ++i) {
      ring[i] += hidden[r][i];
      EXPECT_NEAR(projected[r * kWidth + i],
                  2 * hidden[r][i] + ring[i] + (3 + r) / 8.0f, 1e-5)
          << r << " " << i;
    }
  }
  // The two chained calls, at positions 7 and 8: the streams are the last
  // row of `projected` of the call before, and they too go into the ring.
  std::vector<float> streams(projected.end() - kWidth, projected.end());
  for (int call = 1; call <= 2; ++call) {
    const std::vector<float> next =
        Values(absl::StrCat(prime, "/c00", call, ".projected.raw"));
    ASSERT_EQ(next.size(), kWidth);
    for (int i = 0; i < kWidth; ++i) {
      ring[i] += streams[i];
      EXPECT_NEAR(next[i], 2 * streams[i] + ring[i] + (6 + call) / 8.0f,
                  1e-4 * (1 + std::abs(next[i])))
          << call << " " << i;
    }
    streams = next;
  }
  // The ring after the priming call: slot p has the streams of position p.
  const std::vector<float> slots = Values(prime + "/c000.mtp_kv_k.raw");
  ASSERT_EQ(slots.size(), kRing * kWidth);
  for (int slot = 0; slot < kRing; ++slot) {
    for (int i = 0; i < kWidth; ++i) {
      EXPECT_EQ(slots[slot * kWidth + i],
                slot >= 3 && slot <= 6 ? hidden[slot - 3][i] : 0.0f)
          << slot;
    }
  }
}

TEST_F(SignatureCheckDrafterTest, PrimingInOneCallIsPrimingRowByRow) {
  // All four rows, and two with two rows of padding; one row is `mtp_step`.
  for (const char* rows : {"", ":2", ":3:0", ":1:1"}) {
    const std::string name =
        absl::StrCat("rows", rows[0] ? rows + 1 : "").substr(0, 5);
    const std::string prime =
        RunDrafter(absl::StrCat("mtp:prime", rows), name + "_prime");
    const std::string steps =
        RunDrafter(absl::StrCat("mtp:steps", rows), name + "_steps");
    auto verdict = Consistency(steps, prime, 1e-6);
    ASSERT_TRUE(verdict);
    EXPECT_TRUE(verdict->ok) << rows << ": " << verdict->report;
    EXPECT_EQ(Lines(verdict->report, "(!)"), 0);
  }
  EXPECT_THAT(ReadAll(root_ + "/rows2_prime/index.jsonl"),
              HasSubstr("\"signature\":\"mtp_prime\",\"tensor\":\"projected\","
                        "\"kind\":\"output\",\"state\":\"\",\"dtype\":"
                        "\"float32\",\"shape\":[1,4,8],\"pos\":3,\"rows\":2,"
                        "\"width\":4,\"next_pos\":5,"));
  EXPECT_THAT(ReadAll(root_ + "/rows1_prime/index.jsonl"),
              Not(HasSubstr("mtp_prime")));
  // Four real rows and two chained calls: the four rows of both outputs and
  // the ring, then a row of each and the ring twice.
  auto all = Consistency(root_ + "/rows_steps", root_ + "/rows_prime", 1e-6);
  ASSERT_TRUE(all);
  EXPECT_EQ(all->compared, 9 + 6) << all->report;
  // A padding row writes no slot: the ring of two real rows has two.
  const std::vector<float> slots =
      Values(root_ + "/rows2_prime/c000.mtp_kv_k.raw");
  for (int slot = 0; slot < kRing; ++slot) {
    EXPECT_EQ(slots[slot * kWidth] != 0.0f, slot == 3 || slot == 4) << slot;
  }
}

TEST_F(SignatureCheckDrafterTest, RowsThatAreNotThereAreErrors) {
  // No run to take the streams from; one that stops before the rows; more
  // rows than the signature has; trajectories that are none.
  RunOptions blind = Drafter("mtp:prime", "blind");
  blind.hidden_from = "";
  EXPECT_FALSE(signature_check::Run(blind));
  EXPECT_THAT(ReadAll(blind.out_dir + "/index.jsonl"),
              HasSubstr("no mtp_hidden row for position 3 in --hidden_from "
                        "(not given)"));
  RunOptions late = Drafter("mtp:prime", "late");
  late.start = 6;
  EXPECT_FALSE(signature_check::Run(late));
  EXPECT_THAT(ReadAll(late.out_dir + "/index.jsonl"),
              HasSubstr("no mtp_hidden row for position 9 in --hidden_from"));
  EXPECT_FALSE(signature_check::Run(Drafter("mtp:prime:5", "five")));
  EXPECT_THAT(ReadAll(root_ + "/five/index.jsonl"),
              HasSubstr("mtp_prime has 4 rows, not 5"));
  for (const char* trajectory :
       {"mtp", "mtp:prime:0", "mtp:prime:2:-1", "mtp:prime:x", "mtp:other",
        "mtp:prime:1:1:1"}) {
    EXPECT_FALSE(signature_check::Run(Drafter(trajectory, "none")))
        << trajectory;
  }
  // The target model has no drafter, the drafter no `decode`.
  EXPECT_FALSE(signature_check::Run(Options("mtp:prime", "target")));
  EXPECT_FALSE(signature_check::Run(Drafter("decode", "drafter")));
}

TEST_F(SignatureCheckDrafterTest, UsesActivationsWhenMtpHiddenIsAbsent) {
  // Build a target model whose `decode` outputs `activations` instead of
  // `mtp_hidden`, and verify `--hidden_from` falls back to `activations`.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t x = b.Input(b.F32("embeddings", {1, 1, kWidth}));
    const int32_t pos = b.Input(b.I32("input_pos", {1}));
    const int32_t act = b.AddF(
        x, b.Reshape(b.Cast(pos, tflite::TensorType_FLOAT32), {1, 1, 1}),
        {1, 1, kWidth});
    const int32_t logits = b.BatchMatMul(
        act,
        b.ConstF32("head", {1, kWidth, kVocab},
                   artifact::Random(9).Values(kWidth * kVocab, 0.5f)),
        false, {1, 1, kVocab});
    b.Output(logits);
    b.Output(act);
    b.Signature("decode", g, {{"embeddings", x}, {"input_pos", pos}},
                {{"logits", logits}, {"activations", act}});
    WriteAll(root_ + "/act_target.tflite", b.Pack());
  }
  RunOptions decode_opt = Options("decode", "decode_act");
  decode_opt.model = root_ + "/act_target.tflite";
  ASSERT_TRUE(signature_check::Run(decode_opt));

  RunOptions prime_opt = Drafter("mtp:prime", "prime_from_act");
  prime_opt.hidden_from = decode_opt.out_dir;
  ASSERT_TRUE(signature_check::Run(prime_opt));
  RunOptions steps_opt = Drafter("mtp:steps", "steps_from_act");
  steps_opt.hidden_from = decode_opt.out_dir;
  ASSERT_TRUE(signature_check::Run(steps_opt));
  auto verdict = Consistency(steps_opt.out_dir, prime_opt.out_dir, 1e-6);
  ASSERT_TRUE(verdict);
  EXPECT_TRUE(verdict->ok) << verdict->report;

  // Verify the drafter actually consumed `activations` from call 0..3.
  const std::vector<float> act0 = Values(decode_opt.out_dir + "/c000.activations.raw");
  const std::vector<float> proj = Values(prime_opt.out_dir + "/c000.projected.raw");
  ASSERT_EQ(act0.size(), static_cast<size_t>(kWidth));
  ASSERT_EQ(proj.size(), static_cast<size_t>(4 * kWidth));
  for (int i = 0; i < kWidth; ++i) {
    EXPECT_NEAR(proj[i], 3.0f * act0[i] + 3.0f / 8.0f, 1e-5f) << i;
  }

  // When both `activations` (listed first) and `mtp_hidden` exist, `mtp_hidden`
  // takes precedence so existing runs stay byte-identical.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t x = b.Input(b.F32("embeddings", {1, 1, kWidth}));
    const int32_t pos = b.Input(b.I32("input_pos", {1}));
    const int32_t act = b.MulF(x, b.ScalarF32("zero", 0.0f), {1, 1, kWidth});
    const int32_t mtp_h = b.AddF(
        x, b.Reshape(b.Cast(pos, tflite::TensorType_FLOAT32), {1, 1, 1}),
        {1, 1, kWidth});
    const int32_t logits = b.BatchMatMul(
        mtp_h,
        b.ConstF32("head", {1, kWidth, kVocab},
                   artifact::Random(9).Values(kWidth * kVocab, 0.5f)),
        false, {1, 1, kVocab});
    b.Output(act);
    b.Output(mtp_h);
    b.Output(logits);
    b.Signature("decode", g, {{"embeddings", x}, {"input_pos", pos}},
                {{"activations", act},
                 {"mtp_hidden", mtp_h},
                 {"logits", logits}});
    WriteAll(root_ + "/both_target.tflite", b.Pack());
  }
  RunOptions both_decode = Options("decode", "decode_both");
  both_decode.model = root_ + "/both_target.tflite";
  ASSERT_TRUE(signature_check::Run(both_decode));
  RunOptions from_both = Drafter("mtp:prime", "prime_from_both");
  from_both.hidden_from = both_decode.out_dir;
  ASSERT_TRUE(signature_check::Run(from_both));
  auto same = Compare(prime_opt.out_dir, from_both.out_dir, 0.0, "");
  ASSERT_TRUE(same);
  EXPECT_TRUE(same->ok) << same->report;
}

TEST_F(SignatureCheckRunTest, FillsBoolAndFloatLocalMaskRingCausally) {
  constexpr int kLocalRing = 6;
  for (const bool is_bool : {true, false}) {
    artifact::Builder b;
    const auto add_sig = [&](const std::string& key, int rows) {
      const int32_t g = b.NewSubgraph(key);
      const int32_t x = b.Input(b.F32("embeddings", {1, rows, kWidth}));
      const int32_t pos = b.Input(b.I32("input_pos", {rows}));
      const int32_t lmask = b.Input(
          is_bool ? b.Bool("local_mask", {1, 1, rows, kLocalRing})
                  : b.F32("local_mask", {1, 1, rows, kLocalRing}));
      const int32_t mask_f32 =
          is_bool ? b.Cast(lmask, tflite::TensorType_FLOAT32)
                  : b.AddF(lmask, b.ScalarF32("z", 0.0f),
                           {1, 1, rows, kLocalRing});
      const int32_t y = b.AddF(
          x, b.Reshape(b.Cast(pos, tflite::TensorType_FLOAT32), {1, rows, 1}),
          {1, rows, kWidth});
      b.Output(y);
      b.Output(mask_f32);
      b.Signature(key, g,
                  {{"embeddings", x}, {"input_pos", pos}, {"local_mask", lmask}},
                  {{"activations", y}, {"echo_local_mask", mask_f32}});
    };
    add_sig("decode", 1);
    add_sig("verify_2", 2);
    const std::string path =
        absl::StrCat(root_, "/local_mask_", is_bool ? "bool" : "f32", ".tflite");
    WriteAll(path, b.Pack());

    // Decode across ring wrap (positions 4, 5, 6, 7 with ring = 6).
    RunOptions dec = Options("decode", is_bool ? "dec_bool" : "dec_f32");
    dec.model = path;
    dec.start = 4;
    dec.steps = 4;
    dec.masked_value = -100.0f;
    ASSERT_TRUE(signature_check::Run(dec)) << is_bool;

    const auto read_floats = [](const std::string& file) {
      const std::string bytes = ReadAll(file);
      const size_t n = bytes.size() / sizeof(float);
      std::vector<float> vals(n);
      for (size_t i = 0; i < n; ++i) {
        std::memcpy(&vals[i], bytes.data() + i * sizeof(float), sizeof(float));
      }
      return vals;
    };
    const float on = is_bool ? 1.0f : 0.0f;
    const float off = is_bool ? 0.0f : -100.0f;
    // pos=4 -> slots 0..4 visible, slot 5 masked.
    EXPECT_EQ(read_floats(dec.out_dir + "/c000.echo_local_mask.raw"),
              (std::vector<float>{on, on, on, on, on, off}))
        << is_bool;
    // pos=5,6,7 -> ring is full, all 6 slots visible for single-row decode.
    for (int call : {1, 2, 3}) {
      EXPECT_EQ(read_floats(absl::StrCat(dec.out_dir, "/c00", call,
                                         ".echo_local_mask.raw")),
                std::vector<float>(kLocalRing, on))
          << is_bool << " call=" << call;
    }

    // Verify with 2 rows across wrap: call 1 has positions 5 and 6 (ring = 6,
    // valid = 2 -> distance <= ring - 2 = 4).
    // Row 0 (pos=5): slot 0 has distance 5 (> 4, overwritten by pos 6) -> off.
    // Row 1 (pos=6): slot 1 has distance 5 (> 4) -> off.
    RunOptions ver = Options("verify:2:2", is_bool ? "ver_bool" : "ver_f32");
    ver.model = path;
    ver.start = 4;
    ver.masked_value = -100.0f;
    ASSERT_TRUE(signature_check::Run(ver)) << is_bool;
    EXPECT_EQ(read_floats(ver.out_dir + "/c001.echo_local_mask.raw"),
              (std::vector<float>{off, on, on, on, on, on, on, off, on, on, on,
                                  on}))
        << is_bool;
  }

  // Unsupported local_mask element type fails cleanly.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t pos = b.Input(b.I32("input_pos", {1}));
    const int32_t bad_mask = b.Input(b.I32("local_mask", {1, 1, 1, 6}));
    b.Output(bad_mask);
    b.Signature("decode", g, {{"input_pos", pos}, {"local_mask", bad_mask}},
                {{"out", bad_mask}});
    const std::string path = root_ + "/bad_local_mask.tflite";
    WriteAll(path, b.Pack());
    RunOptions bad = Options("decode", "bad_local_mask");
    bad.model = path;
    bad.steps = 1;
    EXPECT_FALSE(signature_check::Run(bad));
    EXPECT_THAT(ReadAll(bad.out_dir + "/index.jsonl"),
                HasSubstr("input local_mask has a type or shape"));
  }
}

// ---------------------------------------------------------------------------
// The model in a container
// ---------------------------------------------------------------------------

struct Section {
  uint8_t data_type = 0;  // 3 a model, 7 weights
  std::string model_type;
  std::string bytes;
};

// A LiteRT-LM container of `sections`: the magic, the version, the end of
// the header, the header (by the field numbers of LiteRT-LM's header schema,
// as carve_container.cc reads it), and the sections on 16 KiB boundaries.
std::string Container(const std::vector<Section>& sections) {
  using Table = flatbuffers::Offset<flatbuffers::Table>;
  const auto header =
      [&](const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
        flatbuffers::FlatBufferBuilder builder;
        std::vector<Table> objects;
        for (size_t i = 0; i < sections.size(); ++i) {
          std::vector<Table> items;
          if (!sections[i].model_type.empty()) {
            const auto key = builder.CreateString("model_type");
            const auto text = builder.CreateString(sections[i].model_type);
            auto start = builder.StartTable();
            builder.AddOffset(4, text);
            const Table value(builder.EndTable(start));
            start = builder.StartTable();
            builder.AddOffset(4, key);
            builder.AddElement<uint8_t>(6, 9, 0);  // a string value
            builder.AddOffset(8, value);
            items.push_back(Table(builder.EndTable(start)));
          }
          const auto items_vector = builder.CreateVector(items);
          const auto start = builder.StartTable();
          builder.AddOffset(4, items_vector);
          builder.AddElement<uint64_t>(6, ranges[i].first, 0);
          builder.AddElement<uint64_t>(8, ranges[i].second, 0);
          builder.AddElement<uint8_t>(10, sections[i].data_type, 0);
          objects.push_back(Table(builder.EndTable(start)));
        }
        const auto objects_vector = builder.CreateVector(objects);
        auto start = builder.StartTable();
        builder.AddOffset(4, objects_vector);
        const Table section_metadata(builder.EndTable(start));
        start = builder.StartTable();
        builder.AddOffset(6, section_metadata);
        builder.Finish(Table(builder.EndTable(start)));
        return std::string(
            reinterpret_cast<const char*>(builder.GetBufferPointer()),
            builder.GetSize());
      };
  // The offsets are fields of fixed width: the header's size does not depend
  // on them.
  constexpr uint64_t kBlock = 16 * 1024;
  std::vector<std::pair<uint64_t, uint64_t>> ranges(sections.size(), {1, 1});
  const uint64_t header_end = 32 + header(ranges).size();
  uint64_t position = header_end;
  for (size_t i = 0; i < sections.size(); ++i) {
    position = (position + kBlock - 1) / kBlock * kBlock;
    ranges[i] = {position, position + sections[i].bytes.size()};
    position = ranges[i].second;
  }
  std::string file = "LITERTLM";
  const uint32_t version[] = {1, 9, 0, 0};
  file.append(reinterpret_cast<const char*>(version), sizeof(version));
  file.append(reinterpret_cast<const char*>(&header_end), sizeof(header_end));
  file += header(ranges);
  for (size_t i = 0; i < sections.size(); ++i) {
    file.resize(ranges[i].first);
    file += sections[i].bytes;
  }
  return file;
}

// The toy model with the projection's weights in the external buffer group
// `group` instead of the flatbuffer, and those weights' bytes.
std::string Externalized(const std::string& model, const std::string& group,
                         std::string* weights) {
  std::unique_ptr<tflite::ModelT> unpacked(
      tflite::GetModel(model.data())->UnPack());
  for (auto& graph : unpacked->subgraphs) {
    for (auto& tensor : graph->tensors) {
      if (tensor->name != "head") continue;
      const auto& data = unpacked->buffers[tensor->buffer]->data;
      weights->assign(data.begin(), data.end());
      unpacked->buffers[tensor->buffer]->data.clear();
      tensor->buffer = 0;
      tensor->external_buffer = 1;
    }
  }
  auto buffer_group = std::make_unique<tflite::ExternalBufferGroupT>();
  buffer_group->name = group;
  unpacked->external_buffer_groups.push_back(std::move(buffer_group));
  auto buffer = std::make_unique<tflite::ExternalBufferT>();
  buffer->id = 1;
  buffer->group = 0;
  buffer->offset = 0;
  buffer->length = weights->size();
  unpacked->external_buffers.push_back(std::move(buffer));
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder,
                            tflite::Model::Pack(builder, unpacked.get()));
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

class SignatureCheckContainerTest : public SignatureCheckRunTest {
 protected:
  // The run of `trajectory` on the file `bytes`, against the .tflite's.
  Verdict RunAgainstTheModelFile(const std::string& bytes,
                                 const std::string& name,
                                 const std::string& section) {
    WriteAll(root_ + "/" + name + ".litertlm", bytes);
    RunOptions options = Options("verify:2:1", name);
    options.model = root_ + "/" + name + ".litertlm";
    options.section = section;
    auto run = signature_check::Run(options);
    EXPECT_TRUE(run) << name << ": " << run.Error();
    auto verdict = Compare(reference_, options.out_dir, 0.0, "");
    EXPECT_TRUE(verdict);
    return verdict ? *verdict : Verdict{false, 0, ""};
  }

  void SetUp() override {
    SignatureCheckRunTest::SetUp();
    WriteModel(false);
    model_ = ReadAll(root_ + "/toy.tflite");
    reference_ = RunTo("verify:2:1", "reference");
    // A model without the trajectory's signatures.
    artifact::Builder b;
    const int32_t graph = b.NewSubgraph("embedder");
    const int32_t x = b.Input(b.F32("x", {1, 4}));
    const int32_t y = b.AddF(x, x, {1, 4});
    b.Output(y);
    b.Signature("embedder", graph, {{"x", x}}, {{"y", y}});
    other_ = b.Pack();
  }

  std::string model_, other_, reference_;
};

TEST_F(SignatureCheckContainerTest, RunsTheSectionThatHasTheSignature) {
  const std::string file = Container({{5, "", "metadata"},
                                      {3, "tf_lite_embedder", other_},
                                      {3, "tf_lite_prefill_decode", model_}});
  const Verdict first = RunAgainstTheModelFile(file, "by_signature", "");
  EXPECT_TRUE(first.ok) << first.report;
  EXPECT_EQ(first.compared, 13);
  const Verdict named =
      RunAgainstTheModelFile(file, "by_type", "tf_lite_prefill_decode");
  EXPECT_TRUE(named.ok) << named.report;
  // A section that is not there, one that has no `decode`, a file that is no
  // container.
  RunOptions options = Options("decode", "no_section");
  options.model = root_ + "/by_type.litertlm";
  options.section = "tf_lite_vision";
  auto missing = signature_check::Run(options);
  ASSERT_FALSE(missing);
  EXPECT_THAT(missing.Error().Message(),
              HasSubstr("has no model section tf_lite_vision; its model "
                        "sections: tf_lite_embedder tf_lite_prefill_decode"));
  options.section = "tf_lite_embedder";
  EXPECT_FALSE(signature_check::Run(options));
  options.model = root_ + "/toy.tflite";
  EXPECT_FALSE(signature_check::Run(options));
  WriteAll(root_ + "/only_other.litertlm",
           Container({{3, "tf_lite_embedder", other_}}));
  options.model = root_ + "/only_other.litertlm";
  options.section = "";
  auto none = signature_check::Run(options);
  ASSERT_FALSE(none);
  EXPECT_THAT(none.Error().Message(),
              HasSubstr("has no model section with the signature decode"));
}

TEST_F(SignatureCheckContainerTest, ReadsTheWeightSectionsTheModelNames) {
  std::string weights;
  const std::string own = Externalized(model_, "tflite_weights", &weights);
  ASSERT_EQ(weights.size(), kWidth * kVocab * sizeof(float));
  const Verdict verdict = RunAgainstTheModelFile(
      Container({{7, "tf_lite_embedder", std::string(weights.size(), '\0')},
                 {3, "tf_lite_prefill_decode", own},
                 {7, "tf_lite_prefill_decode", weights}}),
      "own_weights", "");
  EXPECT_TRUE(verdict.ok) << verdict.report;
  EXPECT_EQ(verdict.compared, 13);
  // Another model type's weights, by the group's name.
  const std::string borrowed =
      Externalized(model_, "tflite_weights:tf_lite_embedder", &weights);
  const Verdict shared = RunAgainstTheModelFile(
      Container({{3, "tf_lite_prefill_decode", borrowed},
                 {7, "tf_lite_prefill_decode", std::string(weights.size(), 1)},
                 {7, "tf_lite_embedder", weights}}),
      "borrowed_weights", "");
  EXPECT_TRUE(shared.ok) << shared.report;
  // The values are the section's: other values give other logits (the
  // activations do not read the projection).
  std::string changed = weights;
  for (size_t i = 3; i < changed.size(); i += 4) changed[i] ^= 0x80;  // signs
  const Verdict negated = RunAgainstTheModelFile(
      Container({{3, "tf_lite_prefill_decode", own},
                 {7, "tf_lite_prefill_decode", changed}}),
      "negated_weights", "");
  EXPECT_FALSE(negated.ok);
  EXPECT_EQ(Lines(negated.report, "(!)"), 4) << negated.report;
  EXPECT_EQ(Lines(negated.report, " logits: relative 2 "), 4);
}

TEST_F(SignatureCheckContainerTest, DescribesTheFile) {
  std::string weights;
  const std::string path = root_ + "/described.litertlm";
  WriteAll(path, Container({{3, "tf_lite_embedder", other_},
                            {3, "tf_lite_prefill_decode",
                             Externalized(model_, "tflite_weights", &weights)},
                            {7, "tf_lite_prefill_decode", weights}}));
  auto all = Describe(path, "");
  ASSERT_TRUE(all);
  EXPECT_THAT(*all, HasSubstr("{\"index\":2,\"data_type\":7,\"model_type\":"
                              "\"tf_lite_prefill_decode\",\"begin\":49152,"));
  EXPECT_THAT(*all, HasSubstr("{\"model_type\":\"tf_lite_embedder\","
                              "\"external_weights\":[],\"quantized\":false,"
                              "\"signatures\":[\n"
                              "  {\"key\":\"embedder\",\"inputs\":[\n"
                              "    {\"name\":\"x\",\"type\":\"FLOAT32\","
                              "\"shape\":[1,4]}],"));
  EXPECT_THAT(*all, HasSubstr("{\"model_type\":\"tf_lite_prefill_decode\","
                              "\"external_weights\":[\"tflite_weights\"],"));
  EXPECT_THAT(*all, HasSubstr("{\"name\":\"kv_cache_vstep0_c_0\",\"type\":"
                              "\"FLOAT32\",\"shape\":[1,3,8]}"));
  auto one = Describe(path, "tf_lite_prefill_decode");
  ASSERT_TRUE(one);
  EXPECT_THAT(*one, Not(HasSubstr("\"key\":\"embedder\"")));
  EXPECT_THAT(*one, HasSubstr("{\"key\":\"verify_2\",\"inputs\":[\n"
                              "    {\"name\":\"embeddings\",\"type\":"
                              "\"FLOAT32\",\"shape\":[1,2,8]},"));
  auto model = Describe(root_ + "/toy.tflite", "");
  ASSERT_TRUE(model);
  EXPECT_THAT(*model, HasSubstr("\"sections\":[],\n\"models\":[\n "
                                "{\"model_type\":\"\",\"external_weights\":[],"
                                "\"quantized\":false,\"signatures\":[\n"
                                "  {\"key\":\"decode\","));
  // A model with a tensor quantized per tensor, and one with weights
  // quantized in blocks.
  for (bool blocks : {false, true}) {
    artifact::Builder b;
    const int32_t graph = b.NewSubgraph("quantized");
    const int32_t x = b.Input(
        blocks ? b.F32("x", {1, 32})
               : b.Quantized("x", tflite::TensorType_INT8, {1, 4}, 0.5f, 0));
    if (blocks) {
      b.ConstInt4Blockwise("weights", 1, 32, std::vector<float>(32, 0.25f));
    }
    b.Output(x);
    b.Signature("quantized", graph, {{"x", x}}, {{"y", x}});
    WriteAll(root_ + "/quantized.tflite", b.Pack());
    auto quantized = Describe(root_ + "/quantized.tflite", "");
    ASSERT_TRUE(quantized) << blocks;
    EXPECT_THAT(*quantized,
                HasSubstr("\"external_weights\":[],\"quantized\":true,"
                          "\"signatures\":[\n  {\"key\":\"quantized\","))
        << blocks;
  }
  EXPECT_FALSE(Describe(path, "tf_lite_vision"));
  EXPECT_FALSE(Describe(root_ + "/none.litertlm", ""));
}

TEST_F(SignatureCheckContainerTest, AFileThatHoldsNoModelIsAnError) {
  // A model cut short, bytes that only start as a model, a section that is
  // no model, a container cut in its header, an empty file, a directory.
  std::string scrambled = model_;
  for (size_t i = 8; i < scrambled.size(); ++i) scrambled[i] ^= 0x5a;
  const std::vector<std::pair<std::string, std::string>> files = {
      {"cut.tflite", model_.substr(0, model_.size() / 2)},
      {"scrambled.tflite", scrambled},
      {"scrambled.litertlm",
       Container({{3, "tf_lite_prefill_decode", scrambled}})},
      {"header.litertlm",
       Container({{3, "tf_lite_prefill_decode", model_}}).substr(0, 100)},
      {"empty.tflite", ""}};
  for (const auto& [name, bytes] : files) {
    WriteAll(root_ + "/" + name, bytes);
    RunOptions options = Options("decode", name + "_run");
    options.model = root_ + "/" + name;
    EXPECT_FALSE(signature_check::Run(options)) << name;
    EXPECT_FALSE(Describe(options.model, "")) << name;
    EXPECT_THAT(ReadAll(options.out_dir + "/index.jsonl"),
                HasSubstr("\"signature\":\"the model\",\"error\":"))
        << name;
  }
  EXPECT_FALSE(Describe(root_, ""));
}

TEST(SignatureCheckMagicNumbersTest,
     PlansContextIdxBlockPrefillAndOutputCandidates) {
  const std::string root = ::testing::TempDir() + "/magic_plan";
  std::filesystem::create_directories(root);

  // Power-of-two model: no magic numbers.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t mask = b.Input(b.F32("mask", {1, 1, 1, 16}));
    const int32_t logits = b.F32("logits", {1, 1, 8});
    b.Output(logits);
    b.Signature("decode", g, {{"mask", mask}}, {{"logits", logits}});
    const std::string path = root + "/plain.tflite";
    WriteAll(path, b.Pack());
    auto planned = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(planned) << planned.Error();
    EXPECT_TRUE(planned->empty());
  }

  // Prime context_length=31, prime prefill_length=13, prime candidates=11.
  {
    artifact::Builder b;
    {
      const int32_t g = b.NewSubgraph("decode");
      const int32_t mask = b.Input(b.F32("mask", {1, 1, 1, 31}));
      const int32_t logits = b.F32("logits", {11, 1, 8});
      b.Output(logits);
      b.Signature("decode", g, {{"mask", mask}}, {{"logits", logits}});
    }
    {
      const int32_t g = b.NewSubgraph("prefill_13");
      const int32_t pos = b.Input(b.I32("input_pos", {13}));
      const int32_t mask = b.Input(b.F32("mask", {1, 1, 13, 31}));
      const int32_t logits = b.F32("logits", {1, 13, 8});
      b.Output(logits);
      b.Signature("prefill_13", g, {{"input_pos", pos}, {"mask", mask}},
                  {{"logits", logits}});
    }
    const std::string path = root + "/direct.tflite";
    WriteAll(path, b.Pack());

    EXPECT_FALSE(PlanMagicNumbers(path, "", -1));
    auto off = PlanMagicNumbers(path, "", 0);
    ASSERT_TRUE(off);
    EXPECT_TRUE(off->empty());

    auto at16 = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(at16) << at16.Error();
    ASSERT_EQ(at16->size(), 3u);
    EXPECT_EQ((*at16)[0].magic_number, 31);
    EXPECT_EQ((*at16)[0].target_number, 16);
    EXPECT_EQ((*at16)[0].signature_prefix, "");
    EXPECT_EQ((*at16)[1].magic_number, 11);
    EXPECT_EQ((*at16)[1].target_number, 8);
    EXPECT_EQ((*at16)[1].signature_prefix, "decode");
    EXPECT_EQ((*at16)[2].magic_number, 13);
    EXPECT_EQ((*at16)[2].target_number, 8);
    EXPECT_EQ((*at16)[2].signature_prefix, "prefill");

    // Context smaller than default prefill target clamps prefill to context.
    auto at4 = PlanMagicNumbers(path, "", 4);
    ASSERT_TRUE(at4) << at4.Error();
    ASSERT_EQ(at4->size(), 3u);
    EXPECT_EQ((*at4)[0].target_number, 4);
    EXPECT_EQ((*at4)[2].target_number, 4);

    // Hint larger than exported magic falls back to default power-of-2 target.
    auto over = PlanMagicNumbers(path, "", 64);
    ASSERT_TRUE(over) << over.Error();
    ASSERT_EQ(over->size(), 3u);
    EXPECT_EQ((*over)[0].target_number, 16);
  }

  // Composite idx_block {P=17, R=4} with mask last dim = 68 = 4 * 17, including
  // standalone verify-only fallback.
  for (const std::string sig_key : {"decode", "verify_2"}) {
    artifact::Builder b;
    const int rows = sig_key == "decode" ? 1 : 2;
    const int32_t g = b.NewSubgraph(sig_key);
    const int32_t mask = b.Input(b.F32("mask", {1, 1, rows, 68}));
    const int32_t idx_block =
        b.Input(b.F32("kv_cache_idx_block_k_0", {1, 17, 4}));
    const int32_t logits = b.F32("logits", {1, rows, 8});
    b.Output(logits);
    b.Signature(sig_key, g,
                {{"mask", mask}, {"kv_cache_idx_block_k_0", idx_block}},
                {{"logits", logits}});
    const std::string path = root + "/idx_" + sig_key + ".tflite";
    WriteAll(path, b.Pack());

    auto at16 = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(at16) << sig_key << ": " << at16.Error();
    ASSERT_EQ(at16->size(), 1u);
    EXPECT_EQ((*at16)[0].magic_number, 17);
    EXPECT_EQ((*at16)[0].target_number, 4);
    EXPECT_EQ((*at16)[0].signature_prefix, "");

    auto at17 = PlanMagicNumbers(path, "", 17);
    ASSERT_TRUE(at17) << sig_key << ": " << at17.Error();
    ASSERT_EQ(at17->size(), 1u);
    EXPECT_EQ((*at17)[0].magic_number, 17);
    EXPECT_EQ((*at17)[0].target_number, 5);
  }
}

TEST(SignatureCheckMagicNumbersTest,
     RunsEndToEndWithSpecializedMagicNumberContextAndIdxBlock) {
  constexpr int kMagicBlocks = 17;
  constexpr int kBlockMultiple = 4;
  constexpr int kMagicContext = kMagicBlocks * kBlockMultiple;  // 68
  const std::string root = ::testing::TempDir() + "/magic_run";
  std::filesystem::create_directories(root);

  artifact::Builder b;
  const auto add_sig = [&](const std::string& key, int rows) {
    const int32_t g = b.NewSubgraph(key);
    const int32_t x = b.Input(b.F32("embeddings", {1, rows, kWidth}));
    const int32_t pos = b.Input(b.I32("input_pos", {rows}));
    const int32_t mask = b.Input(b.F32("mask", {1, 1, rows, kMagicContext}));
    const int32_t state = b.Input(b.F32("state", {1, kTaps, kWidth}));
    const int32_t idx_block =
        b.Input(b.F32("idx_block", {1, kMagicBlocks, 4}));
    const int32_t kv_k = b.Input(b.F32("kv_k", {1, 2, kMagicContext, 4}));

    const int32_t all = b.Concat({state, x}, 1, {1, kTaps + rows, kWidth});
    std::vector<int32_t> sums;
    for (int r = 0; r < rows; ++r) {
      sums.push_back(b.Reduce(tflite::BuiltinOperator_SUM,
                              b.Slice(all, {0, r, 0}, {1, kTaps + 1, kWidth}),
                              {1}, true, {1, 1, kWidth}));
    }
    int32_t hidden = rows == 1 ? sums[0] : b.Concat(sums, 1, {1, rows, kWidth});
    const int32_t hides = b.Reduce(
        tflite::BuiltinOperator_SUM,
        b.Binary(tflite::BuiltinOperator_MAXIMUM, mask,
                 b.ScalarF32("minus_one", -1.0f), tflite::TensorType_FLOAT32,
                 {1, 1, rows, kMagicContext}),
        {3}, false, {1, 1, rows});
    hidden = b.AddF(
        hidden,
        b.MulF(b.Reshape(hides, {1, rows, 1}), b.ScalarF32("s", 0.0625f),
               {1, rows, 1}),
        {1, rows, kWidth});
    const int32_t logits = b.BatchMatMul(
        hidden,
        b.ConstF32("head", {1, kWidth, kVocab},
                   artifact::Random(7).Values(kWidth * kVocab, 0.5f)),
        false, {1, rows, kVocab});
    const int32_t idx_out = b.AddF(idx_block, b.ScalarF32("z_idx", 0.0f),
                                   {1, kMagicBlocks, 4});
    const int32_t kv_out =
        b.AddF(kv_k, b.ScalarF32("z_kv", 0.0f), {1, 2, kMagicContext, 4});
    std::vector<std::pair<std::string, int32_t>> outputs = {
        {"logits", logits},
        {"kv_cache_c_0", b.Slice(all, {0, rows, 0}, {1, kTaps, kWidth})},
        {"kv_cache_idx_block_k_0", idx_out},
        {"kv_cache_k_0", kv_out}};
    for (int t = 0; t + 1 < rows; ++t) {
      outputs.emplace_back(absl::StrCat("kv_cache_vstep", t, "_c_0"),
                           b.Slice(all, {0, t + 1, 0}, {1, kTaps, kWidth}));
    }
    for (const auto& [name, tensor] : outputs) b.Output(tensor);
    b.Signature(key, g,
                {{"embeddings", x},
                 {"input_pos", pos},
                 {"mask", mask},
                 {"kv_cache_c_0", state},
                 {"kv_cache_idx_block_k_0", idx_block},
                 {"kv_cache_k_0", kv_k}},
                outputs);
  };
  add_sig("decode", 1);
  add_sig("verify_2", 2);
  const std::string model_path = root + "/magic.tflite";
  WriteAll(model_path, b.Pack());

  RunOptions decode;
  decode.model = model_path;
  decode.out_dir = root + "/decode";
  decode.trajectory = "decode";
  decode.steps = 4;
  decode.max_num_tokens = 16;
  ASSERT_TRUE(signature_check::Run(decode)) << ReadAll(decode.out_dir + "/index.jsonl");
  const std::string index = ReadAll(decode.out_dir + "/index.jsonl");
  EXPECT_THAT(index, HasSubstr("\"tensor\":\"kv_cache_idx_block_k_0\""));
  EXPECT_THAT(index, HasSubstr("\"shape\":[1,4,4]"));
  EXPECT_THAT(index, HasSubstr("\"tensor\":\"kv_cache_k_0\""));
  EXPECT_THAT(index, HasSubstr("\"shape\":[1,2,16,4]"));
  EXPECT_THAT(index, Not(HasSubstr("17")));
  EXPECT_THAT(index, Not(HasSubstr("68")));

  RunOptions verify = decode;
  verify.out_dir = root + "/verify";
  verify.trajectory = "verify:2:1";
  ASSERT_TRUE(signature_check::Run(verify)) << ReadAll(verify.out_dir + "/index.jsonl");
  auto verdict = Consistency(decode.out_dir, verify.out_dir, 1e-5);
  ASSERT_TRUE(verdict) << verdict.Error();
  EXPECT_TRUE(verdict->ok) << verdict->report;

  RunOptions bad = decode;
  bad.out_dir = root + "/bad";
  bad.max_num_tokens = -1;
  EXPECT_FALSE(signature_check::Run(bad));
}

TEST(SignatureCheckMagicNumbersTest, IgnoresLocalMaskInMagicNumberScan) {
  const std::string root = ::testing::TempDir() + "/magic_local_mask";
  std::filesystem::create_directories(root);

  // Decode with prime local_mask (13) and distinct prime global mask (31):
  // local_mask must be ignored so no conflict occurs.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t local_mask = b.Input(b.Bool("local_mask", {1, 1, 1, 13}));
    const int32_t mask = b.Input(b.Bool("mask", {1, 1, 1, 31}));
    const int32_t logits = b.F32("logits", {1, 1, 8});
    b.Output(logits);
    b.Signature("decode", g, {{"local_mask", local_mask}, {"mask", mask}},
                {{"logits", logits}});
    const std::string path = root + "/decode_local.tflite";
    WriteAll(path, b.Pack());
    auto planned = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(planned) << planned.Error();
    ASSERT_EQ(planned->size(), 1u);
    EXPECT_EQ((*planned)[0].magic_number, 31);
    EXPECT_EQ((*planned)[0].target_number, 16);
    EXPECT_EQ((*planned)[0].signature_prefix, "");
  }

  // Decode with local_mask placed before global mask and idx_block: idx_block
  // must match global mask (68 = 4 * 17), not short-circuit on local_mask (13).
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t local_mask = b.Input(b.Bool("local_mask", {1, 1, 1, 13}));
    const int32_t mask = b.Input(b.Bool("mask", {1, 1, 1, 68}));
    const int32_t idx_block =
        b.Input(b.F32("kv_cache_idx_block_k_0", {1, 17, 4}));
    const int32_t logits = b.F32("logits", {1, 1, 8});
    b.Output(logits);
    b.Signature("decode", g,
                {{"local_mask", local_mask},
                 {"mask", mask},
                 {"kv_cache_idx_block_k_0", idx_block}},
                {{"logits", logits}});
    const std::string path = root + "/decode_idx_local.tflite";
    WriteAll(path, b.Pack());
    auto planned = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(planned) << planned.Error();
    ASSERT_EQ(planned->size(), 1u);
    EXPECT_EQ((*planned)[0].magic_number, 17);
    EXPECT_EQ((*planned)[0].target_number, 4);
  }

  // Decode with only `local_mask` (13) has no global context magic number.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t local_mask = b.Input(b.Bool("local_mask", {1, 1, 1, 13}));
    const int32_t logits = b.F32("logits", {1, 1, 8});
    b.Output(logits);
    b.Signature("decode", g, {{"local_mask", local_mask}},
                {{"logits", logits}});
    const std::string path = root + "/decode_only_local.tflite";
    WriteAll(path, b.Pack());
    auto planned = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(planned) << planned.Error();
    EXPECT_TRUE(planned->empty());
  }

  // Only the exact name `local_mask` is excluded; another mask name containing
  // "local" is still scanned.
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("decode");
    const int32_t mask = b.Input(b.Bool("other_local_mask", {1, 1, 1, 31}));
    const int32_t logits = b.F32("logits", {1, 1, 8});
    b.Output(logits);
    b.Signature("decode", g, {{"other_local_mask", mask}},
                {{"logits", logits}});
    const std::string path = root + "/decode_other_local.tflite";
    WriteAll(path, b.Pack());
    auto planned = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(planned) << planned.Error();
    ASSERT_EQ(planned->size(), 1u);
    EXPECT_EQ((*planned)[0].magic_number, 31);
    EXPECT_EQ((*planned)[0].target_number, 16);
  }

  // Standalone drafter without prefill/decode/verify is not scanned (a
  // drafter's mask last dim is context + rows, whose primality is incidental).
  {
    artifact::Builder b;
    const int32_t g = b.NewSubgraph("mtp_drafter");
    const int32_t local_mask = b.Input(b.Bool("local_mask", {1, 1, 4, 13}));
    const int32_t mask = b.Input(b.Bool("mask", {1, 1, 4, 31}));
    const int32_t logits = b.F32("logits", {1, 4, 8});
    b.Output(logits);
    b.Signature("mtp_drafter", g, {{"local_mask", local_mask}, {"mask", mask}},
                {{"logits", logits}});
    const std::string path = root + "/standalone_drafter.tflite";
    WriteAll(path, b.Pack());
    auto planned = PlanMagicNumbers(path, "", 16);
    ASSERT_TRUE(planned) << planned.Error();
    EXPECT_TRUE(planned->empty());
  }
}

TEST(SignatureCheckSharedReadOnlyCachesTest,
     PlansUnderlyingTensorNamesForSelectedSignatures) {
  const std::string root = ::testing::TempDir() + "/shared_ro_plan";
  std::filesystem::create_directories(root);

  artifact::Builder b;
  // Signature 1: drafter with read-only rank-4 caches (underlying names differ
  // from signature aliases), a read-write rank-4 cache, a rank-3 cache, and
  // non-cache rank-4 masks.
  {
    const int32_t g = b.NewSubgraph("mtp_drafter");
    const int32_t act = b.Input(b.F32("args_act", {1, 2, 4}));
    const int32_t k0 = b.Input(b.F32("args_k0", {1, 2, 8, 4}));
    const int32_t v0 = b.Input(b.F32("args_v0", {1, 2, 4, 8}));
    const int32_t lk1 = b.Input(b.F32("args_local_k1", {1, 2, 6, 4}));
    const int32_t lv1 = b.Input(b.F32("args_local_v1", {1, 2, 4, 6}));
    const int32_t rw = b.Input(b.F32("args_rw", {1, 2, 8, 4}));
    const int32_t idx3 = b.Input(b.F32("args_idx3", {1, 4, 4}));
    const int32_t mask = b.Input(b.Bool("args_mask", {1, 1, 2, 8}));
    const int32_t lmask = b.Input(b.Bool("args_lmask", {1, 1, 2, 6}));
    const int32_t k_sum = b.Reduce(tflite::BuiltinOperator_SUM, k0, {1, 2},
                                   false, {1, 4});
    const int32_t v_sum = b.Reduce(tflite::BuiltinOperator_SUM, v0, {1, 3},
                                   false, {1, 4});
    const int32_t lk_sum = b.Reduce(tflite::BuiltinOperator_SUM, lk1, {1, 2},
                                    false, {1, 4});
    const int32_t lv_sum = b.Reduce(tflite::BuiltinOperator_SUM, lv1, {1, 3},
                                    false, {1, 4});
    const int32_t kv_bias =
        b.AddF(b.AddF(k_sum, v_sum, {1, 4}), b.AddF(lk_sum, lv_sum, {1, 4}),
               {1, 4});
    const int32_t logits =
        b.AddF(act, b.Reshape(kv_bias, {1, 1, 4}), {1, 2, 4});
    const int32_t rw_out = b.AddF(rw, b.ScalarF32("z", 0.0f), {1, 2, 8, 4});
    b.Output(logits);
    b.Output(rw_out);
    b.Signature("mtp_drafter", g,
                {{"activations", act},
                 {"kv_cache_k_0", k0},
                 {"kv_cache_v_0", v0},
                 {"kv_cache_local_k_1", lk1},
                 {"kv_cache_local_v_1", lv1},
                 {"kv_cache_k_rw", rw},
                 {"kv_cache_idx_block_k_0", idx3},
                 {"mask", mask},
                 {"local_mask", lmask}},
                {{"logits", logits}, {"kv_cache_k_rw", rw_out}});
  }
  // Signature 2: small CPU head with no KV caches.
  {
    const int32_t g = b.NewSubgraph("cpu_head");
    const int32_t x = b.Input(b.F32("head_in", {1, 4}));
    const int32_t y = b.AddF(x, x, {1, 4});
    b.Output(y);
    b.Signature("cpu_head", g, {{"logits", x}}, {{"head_out", y}});
  }
  // Signature 3: another signature with its own read-only caches.
  {
    const int32_t g = b.NewSubgraph("other_sig");
    const int32_t k9 = b.Input(b.F32("args_other_k9", {1, 1, 4, 4}));
    const int32_t v9 = b.Input(b.F32("args_other_v9", {1, 1, 4, 4}));
    const int32_t out = b.AddF(k9, v9, {1, 1, 4, 4});
    b.Output(out);
    b.Signature("other_sig", g, {{"kv_cache_k_9", k9}, {"kv_cache_v_9", v9}},
                {{"out", out}});
  }
  const std::string model_bytes = b.Pack();
  const std::string tflite_path = root + "/drafter_multi.tflite";
  WriteAll(tflite_path, model_bytes);

  auto drafter_only =
      PlanReadOnlyCacheNames(tflite_path, "", {"mtp_drafter"});
  ASSERT_TRUE(drafter_only) << drafter_only.Error();
  EXPECT_EQ(drafter_only->shared,
            (std::vector<std::string>{"args_k0", "args_local_k1",
                                      "args_local_v1", "args_v0"}));
  EXPECT_EQ(drafter_only->transposed_values,
            (std::vector<std::string>{"args_local_v1", "args_v0"}));

  auto head_only = PlanReadOnlyCacheNames(tflite_path, "", {"cpu_head"});
  ASSERT_TRUE(head_only) << head_only.Error();
  EXPECT_TRUE(head_only->shared.empty());
  EXPECT_TRUE(head_only->transposed_values.empty());

  auto both_sigs =
      PlanReadOnlyCacheNames(tflite_path, "", {"mtp_drafter", "other_sig"});
  ASSERT_TRUE(both_sigs) << both_sigs.Error();
  EXPECT_EQ(both_sigs->shared,
            (std::vector<std::string>{"args_k0", "args_local_k1",
                                      "args_local_v1", "args_other_k9",
                                      "args_other_v9", "args_v0"}));
  EXPECT_EQ(both_sigs->transposed_values,
            (std::vector<std::string>{"args_local_v1", "args_other_v9",
                                      "args_v0"}));

  // Container auto-selection picks the section containing `mtp_drafter`.
  const std::string container_path = root + "/drafter.litertlm";
  WriteAll(container_path,
           Container({{3, "tf_lite_mtp_drafter", model_bytes}}));
  auto from_container =
      PlanReadOnlyCacheNames(container_path, "", {"mtp_drafter"});
  ASSERT_TRUE(from_container) << from_container.Error();
  EXPECT_EQ(from_container->shared, drafter_only->shared);
  EXPECT_EQ(from_container->transposed_values, drafter_only->transposed_values);
}

TEST(SignatureCheckSharedReadOnlyCachesTest,
     CreatesHashedOpaqueOptionsWithSortedUniqueNames) {
  auto shared = CreateSharedCacheInputsOption(
      {"args_v0", "args_k0", "args_v0", "args_local_k1"});
  ASSERT_TRUE(shared) << shared.Error();
  auto shared_id = shared->GetIdentifier();
  ASSERT_TRUE(shared_id) << shared_id.Error();
  EXPECT_EQ(*shared_id, LITERT_NVIDIA_SHARED_CACHE_INPUTS_ID);
  auto shared_data = shared->GetData<LiteRtNvidiaSharedCacheInputs>();
  ASSERT_TRUE(shared_data) << shared_data.Error();
  ASSERT_EQ((*shared_data)->num_inputs, 3u);
  EXPECT_EQ(std::string((*shared_data)->input_names[0]), "args_k0");
  EXPECT_EQ(std::string((*shared_data)->input_names[1]), "args_local_k1");
  EXPECT_EQ(std::string((*shared_data)->input_names[2]), "args_v0");
  auto shared_hash = shared->Hash();
  ASSERT_TRUE(shared_hash) << shared_hash.Error();
  EXPECT_NE(*shared_hash, 0u);
  EXPECT_EQ(*shared_hash, HashSharedCacheInputs(*shared_data));

  // Same names in already-sorted order produce the identical hash.
  auto shared_sorted =
      CreateSharedCacheInputsOption({"args_k0", "args_local_k1", "args_v0"});
  ASSERT_TRUE(shared_sorted) << shared_sorted.Error();
  auto shared_sorted_hash = shared_sorted->Hash();
  ASSERT_TRUE(shared_sorted_hash) << shared_sorted_hash.Error();
  EXPECT_EQ(*shared_sorted_hash, *shared_hash);

  auto values =
      CreateReadOnlyValueCacheOption({"args_v1", "args_v0", "args_v1"});
  ASSERT_TRUE(values) << values.Error();
  auto values_id = values->GetIdentifier();
  ASSERT_TRUE(values_id) << values_id.Error();
  EXPECT_EQ(*values_id, LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID);
  auto values_data =
      values->GetData<LiteRtNvidiaReadOnlyValueCacheOptions>();
  ASSERT_TRUE(values_data) << values_data.Error();
  ASSERT_EQ((*values_data)->num_inputs, 2u);
  EXPECT_EQ(std::string((*values_data)->input_names[0]), "args_v0");
  EXPECT_EQ(std::string((*values_data)->input_names[1]), "args_v1");
  auto values_hash = values->Hash();
  ASSERT_TRUE(values_hash) << values_hash.Error();
  EXPECT_NE(*values_hash, 0u);
  EXPECT_EQ(*values_hash, HashReadOnlyValueCacheOptions(*values_data));

  // Empty name is rejected for both option builders.
  EXPECT_FALSE(CreateSharedCacheInputsOption({"args_k0", ""}));
  EXPECT_FALSE(CreateReadOnlyValueCacheOption({""}));
}

TEST(SignatureCheckSharedReadOnlyCachesTest,
     CpuRecordedReplayMatchesWithFlagEnabledOrDisabled) {
  const std::string root = ::testing::TempDir() + "/shared_ro_replay";
  std::filesystem::create_directories(root);

  artifact::Builder b;
  const int32_t g = b.NewSubgraph("mtp_drafter");
  const int32_t act = b.Input(b.F32("args_act", {1, 2, 4}));
  const int32_t k0 = b.Input(b.F32("args_k0", {1, 1, 4, 4}));
  const int32_t v0 = b.Input(b.F32("args_v0", {1, 1, 4, 4}));
  const int32_t k_sum =
      b.Reduce(tflite::BuiltinOperator_SUM, k0, {1, 2}, false, {1, 4});
  const int32_t v_sum =
      b.Reduce(tflite::BuiltinOperator_SUM, v0, {1, 3}, false, {1, 4});
  const int32_t logits = b.AddF(
      act, b.Reshape(b.AddF(k_sum, v_sum, {1, 4}), {1, 1, 4}), {1, 2, 4});
  b.Output(logits);
  b.Signature("mtp_drafter", g,
              {{"activations", act}, {"kv_cache_k_0", k0}, {"kv_cache_v_0", v0}},
              {{"logits", logits}});
  const std::string model_path = root + "/drafter.tflite";
  WriteAll(model_path, b.Pack());

  const std::string external_dir = root + "/main_outputs";
  const std::string manifest_dir = root + "/manifest";
  std::filesystem::create_directories(external_dir);
  std::filesystem::create_directories(manifest_dir);
  WriteAll(external_dir + "/k0.raw", Floats(std::vector<float>(16, 0.25f)));
  WriteAll(external_dir + "/v0.raw", Floats(std::vector<float>(16, 0.5f)));
  WriteAll(manifest_dir + "/act.raw", Floats(std::vector<float>(8, 1.0f)));
  WriteAll(manifest_dir + "/manifest.txt",
           absl::StrCat("step0 activations=act.raw kv_cache_k_0=", external_dir,
                        "/k0.raw kv_cache_v_0=", external_dir, "/v0.raw\n"));

  RunOptions off;
  off.model = model_path;
  off.out_dir = root + "/cpu_off";
  off.signature = "mtp_drafter";
  off.recorded_inputs = manifest_dir;
  off.shared_read_only_caches = false;
  ASSERT_TRUE(signature_check::Run(off))
      << ReadAll(off.out_dir + "/index.jsonl");

  RunOptions on = off;
  on.out_dir = root + "/cpu_on";
  on.shared_read_only_caches = true;
  ASSERT_TRUE(signature_check::Run(on)) << ReadAll(on.out_dir + "/index.jsonl");

  auto verdict = Compare(off.out_dir, on.out_dir, 0.0, "");
  ASSERT_TRUE(verdict) << verdict.Error();
  EXPECT_TRUE(verdict->ok) << verdict->report;
  EXPECT_EQ(verdict->compared, 1);
  // Each output element is 1.0 + 4*0.25 + 4*0.5 = 4.0.
  EXPECT_EQ(ReadAll(on.out_dir + "/c000.logits.raw"),
            Floats(std::vector<float>(8, 4.0f)));
}

TEST(SignatureCheckExpectNpuOpsTest, ParsesValidAndRejectsInvalidValues) {
  auto any = ParseExpectNpuOps("any");
  ASSERT_TRUE(any) << any.Error();
  EXPECT_EQ(*any, ExpectNpuOps::kAny);

  auto none = ParseExpectNpuOps("none");
  ASSERT_TRUE(none) << none.Error();
  EXPECT_EQ(*none, ExpectNpuOps::kNone);

  auto some = ParseExpectNpuOps("some");
  ASSERT_TRUE(some) << some.Error();
  EXPECT_EQ(*some, ExpectNpuOps::kSome);

  for (const std::string& bad : {"", "all", "ANY", "zero"}) {
    auto parsed = ParseExpectNpuOps(bad);
    EXPECT_FALSE(parsed) << bad;
  }
}

TEST(SignatureCheckExpectNpuOpsTest, EnforcesDelegationExpectations) {
  // CPU runs never fail regardless of expectation mode.
  for (const ExpectNpuOps mode :
       {ExpectNpuOps::kAny, ExpectNpuOps::kNone, ExpectNpuOps::kSome}) {
    EXPECT_TRUE(CheckNpuDelegation(/*npu=*/false, mode, false, 0, 10));
    EXPECT_TRUE(CheckNpuDelegation(/*npu=*/false, mode, true, 0, 10));
    EXPECT_TRUE(CheckNpuDelegation(/*npu=*/false, mode, true, 5, 10));
  }

  // `any`: existing behavior — requires plugin present, allows 0 or >0 ops.
  auto any_no_plugin =
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kAny, false, 0, 10);
  ASSERT_FALSE(any_no_plugin);
  EXPECT_THAT(any_no_plugin.Error().Message(),
              HasSubstr("No op of the model went to the plugin"));
  EXPECT_TRUE(
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kAny, true, 0, 10));
  EXPECT_TRUE(
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kAny, true, 5, 10));

  // `some`: requires plugin present AND >0 ops delegated.
  auto some_no_plugin =
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kSome, false, 0, 10);
  ASSERT_FALSE(some_no_plugin);
  EXPECT_THAT(some_no_plugin.Error().Message(),
              HasSubstr("No op of the model went to the plugin"));
  auto some_zero =
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kSome, true, 0, 10);
  ASSERT_FALSE(some_zero);
  EXPECT_THAT(some_zero.Error().Message(),
              HasSubstr("Expected NPU ops (--expect_npu_ops=some), but 0 of 10"));
  EXPECT_TRUE(
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kSome, true, 5, 10));

  // `none`: succeeds for 0 delegated ops (both JIT 0-partition and AOT 0-op),
  // fails when any op was delegated to NPU.
  EXPECT_TRUE(
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kNone, false, 0, 10));
  EXPECT_TRUE(
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kNone, true, 0, 10));
  auto none_nonzero =
      CheckNpuDelegation(/*npu=*/true, ExpectNpuOps::kNone, true, 5, 10);
  ASSERT_FALSE(none_nonzero);
  EXPECT_THAT(
      none_nonzero.Error().Message(),
      HasSubstr("Expected no NPU ops (--expect_npu_ops=none), but 5 of 10"));
}

TEST_F(SignatureCheckRunTest, ExpectNpuOpsControlsUnpluggedNpuRun) {
  WriteModel(false);
  const std::string cpu_dir = RunTo("decode", "cpu_ref");

  RunOptions none_opt = Options("decode", "unplugged_none");
  none_opt.npu = true;
  none_opt.runtime_libs = root_ + "/no_libraries";
  none_opt.expect_npu_ops = ExpectNpuOps::kNone;
  unsetenv(kAotModelPathVariable);
  unsetenv(kAotCacheDirVariable);
  auto none_run = signature_check::Run(none_opt);
  ASSERT_TRUE(none_run) << none_run.Error();
  auto verdict = Compare(cpu_dir, none_opt.out_dir, 1e-5, "");
  ASSERT_TRUE(verdict) << verdict.Error();
  EXPECT_TRUE(verdict->ok) << verdict->report;

  RunOptions some_opt = none_opt;
  some_opt.out_dir = root_ + "/unplugged_some";
  some_opt.expect_npu_ops = ExpectNpuOps::kSome;
  auto some_run = signature_check::Run(some_opt);
  ASSERT_FALSE(some_run);
  EXPECT_THAT(some_run.Error().Message(),
              HasSubstr("No op of the model went to the plugin"));

  unsetenv(kAotModelPathVariable);
  unsetenv(kAotCacheDirVariable);
}

TEST(SignatureCheckTop1OutputsTest,
     ReportsTop1AndMarginForConfiguredOutputsAndHandlesOobLookup) {
  const std::string root = ::testing::TempDir() + "/top1_outputs_compare";
  std::filesystem::create_directories(root);

  constexpr int kTestVocab = 6;
  constexpr int kTableRows = 4;
  const auto ints = [](const std::vector<int32_t>& values) {
    return std::string(reinterpret_cast<const char*>(values.data()),
                       values.size() * sizeof(int32_t));
  };

  artifact::Builder b;
  // Signature 1: drafter emitting `aux_logits`, `logits`, and `activations`.
  {
    const int32_t g = b.NewSubgraph("mtp_drafter");
    const int32_t act = b.Input(b.F32("act_in", {1, 2, 4}));
    const int32_t aux_in = b.Input(b.F32("aux_in", {1, 2, kTestVocab}));
    const int32_t act_out = b.AddF(act, b.ScalarF32("za", 0.0f), {1, 2, 4});
    const int32_t aux_logits =
        b.AddF(aux_in, b.ScalarF32("zb", 0.0f), {1, 2, kTestVocab});
    const int32_t logits =
        b.AddF(aux_in, b.ScalarF32("zl", 1.0f), {1, 2, kTestVocab});
    b.Output(act_out);
    b.Output(aux_logits);
    b.Output(logits);
    b.Signature("mtp_drafter", g, {{"activations", act}, {"aux_in", aux_in}},
                {{"activations", act_out},
                 {"aux_logits", aux_logits},
                 {"logits", logits}});
  }
  // Signature 2: CPU head using EMBEDDING_LOOKUP -> `head_logits`.
  {
    const int32_t g = b.NewSubgraph("cpu_head");
    const int32_t in_logits = b.Input(b.F32("in_logits", {1, kTestVocab}));
    const int32_t row_index = b.Input(b.I32("row_index", {1}));
    const int32_t extra = b.Input(b.I32("extra_indices", {1, 2}));
    std::vector<float> table_vals(kTableRows * kTestVocab, 0.0f);
    for (int r = 0; r < kTableRows; ++r) {
      for (int c = 0; c < kTestVocab; ++c) {
        table_vals[static_cast<size_t>(r) * kTestVocab + c] =
            0.1f * static_cast<float>(r + 1) + 0.01f * static_cast<float>(c);
      }
    }
    const int32_t table =
        b.ConstF32("lookup_table", {kTableRows, kTestVocab}, table_vals);
    const int32_t delta = b.F32("delta", {1, kTestVocab});
    b.Op(tflite::BuiltinOperator_EMBEDDING_LOOKUP, {row_index, table}, {delta});
    const int32_t extra_bias = b.MulF(
        b.Reduce(tflite::BuiltinOperator_SUM,
                 b.Cast(extra, tflite::TensorType_FLOAT32), {1}, true, {1, 1}),
        b.ScalarF32("tiny", 0.001f), {1, 1});
    const int32_t head_out = b.AddF(b.AddF(in_logits, delta, {1, kTestVocab}),
                                    extra_bias, {1, kTestVocab});
    b.Output(head_out);
    b.Signature("cpu_head", g,
                {{"logits", in_logits},
                 {"row_index", row_index},
                 {"extra_indices", extra}},
                {{"head_logits", head_out}});
  }
  const std::string model_path = root + "/drafter_and_head.tflite";
  WriteAll(model_path, b.Pack());

  // Run `mtp_drafter` twice and perturb row 1 top-1 of `aux_logits`.
  const std::string drafter_in = root + "/drafter_in";
  std::filesystem::create_directories(drafter_in);
  WriteAll(drafter_in + "/act.raw", Floats(std::vector<float>(8, 1.0f)));
  const std::vector<float> ref_aux = {
      1.0f, 5.0f, 2.0f, 0.0f, -1.0f, 0.5f,  // top-1 = 1, margin = 3.0
      0.0f, 1.0f, 4.0f, 3.5f, 0.5f, -1.0f,  // top-1 = 2, margin = 0.5
  };
  WriteAll(drafter_in + "/aux_in.raw", Floats(ref_aux));
  WriteAll(drafter_in + "/manifest.txt",
           "step0 activations=act.raw aux_in=aux_in.raw\n");

  RunOptions drafter_ref;
  drafter_ref.model = model_path;
  drafter_ref.out_dir = root + "/drafter_ref";
  drafter_ref.signature = "mtp_drafter";
  drafter_ref.recorded_inputs = drafter_in;
  ASSERT_TRUE(signature_check::Run(drafter_ref));

  RunOptions drafter_test = drafter_ref;
  drafter_test.out_dir = root + "/drafter_test";
  ASSERT_TRUE(signature_check::Run(drafter_test));

  // Flip row 1 top-1 of `aux_logits` from index 2 to index 3.
  std::vector<float> test_aux = ref_aux;
  test_aux[kTestVocab + 3] = 4.2f;
  WriteAll(drafter_test.out_dir + "/c000.aux_logits.raw", Floats(test_aux));

  // Default (empty `top1_outputs`): only `logits` gets top-1/margin lines.
  const std::string default_json = root + "/drafter_default.jsonl";
  auto default_verdict =
      Compare(drafter_ref.out_dir, drafter_test.out_dir, 0.5, default_json);
  ASSERT_TRUE(default_verdict) << default_verdict.Error();
  EXPECT_TRUE(default_verdict->ok) << default_verdict->report;
  EXPECT_THAT(default_verdict->report,
              HasSubstr("; top-1 differs in 0 of 2 rows, smallest margin 0.5"));
  EXPECT_THAT(default_verdict->report,
              Not(HasSubstr("top-1 differs in 1 of 2")));
  const std::vector<std::string> default_json_lines =
      absl::StrSplit(ReadAll(default_json), '\n', absl::SkipEmpty());
  for (const std::string& line : default_json_lines) {
    if (absl::StrContains(line, "\"tensor\":\"aux_logits\"") ||
        absl::StrContains(line, "\"tensor\":\"activations\"")) {
      EXPECT_THAT(line, Not(HasSubstr("top1_differing")));
    }
  }

  // Opt-in `--top1_outputs=aux_logits`: both `logits` and `aux_logits` get
  // top-1/margin lines; `activations` still does not.
  const std::string drafter_json = root + "/drafter_compare.jsonl";
  auto drafter_verdict = Compare(drafter_ref.out_dir, drafter_test.out_dir, 0.5,
                                 drafter_json, {"aux_logits"});
  ASSERT_TRUE(drafter_verdict) << drafter_verdict.Error();
  EXPECT_TRUE(drafter_verdict->ok) << drafter_verdict->report;
  EXPECT_THAT(drafter_verdict->report, HasSubstr("aux_logits: relative "));
  EXPECT_THAT(drafter_verdict->report,
              HasSubstr("; top-1 differs in 1 of 2 rows, smallest margin 0.5"));
  EXPECT_THAT(drafter_verdict->report,
              HasSubstr("; top-1 differs in 0 of 2 rows, smallest margin 0.5"));
  const std::string drafter_json_text = ReadAll(drafter_json);
  EXPECT_THAT(drafter_json_text, HasSubstr("\"tensor\":\"aux_logits\""));
  EXPECT_THAT(drafter_json_text,
              HasSubstr("\"rows\":2,\"top1_differing\":1,\"margin\":0.5"));
  const std::vector<std::string> json_lines =
      absl::StrSplit(drafter_json_text, '\n', absl::SkipEmpty());
  for (const std::string& line : json_lines) {
    if (absl::StrContains(line, "\"tensor\":\"activations\"")) {
      EXPECT_THAT(line, Not(HasSubstr("top1_differing")));
    }
  }

  // Consistency also respects `top1_outputs` (default omits `aux_logits`,
  // opt-in includes it).
  auto consist_default =
      Consistency(drafter_ref.out_dir, drafter_test.out_dir, 0.5);
  ASSERT_TRUE(consist_default) << consist_default.Error();
  EXPECT_THAT(consist_default->report,
              Not(HasSubstr("top-1 differs in 1 of 2")));
  auto consist_opt =
      Consistency(drafter_ref.out_dir, drafter_test.out_dir, 0.5,
                  {"aux_logits"});
  ASSERT_TRUE(consist_opt) << consist_opt.Error();
  EXPECT_THAT(consist_opt->report,
              HasSubstr("aux_logits (position 0): relative "));
  EXPECT_THAT(consist_opt->report,
              HasSubstr("; top-1 differs in 1 of 2 rows, smallest margin 0.5"));

  // Run `cpu_head` twice and verify opt-in `head_logits` top-1/margin.
  const std::string head_in = root + "/head_in";
  std::filesystem::create_directories(head_in);
  WriteAll(head_in + "/logits.raw",
           Floats({0.0f, 1.0f, 3.0f, 2.5f, -1.0f, 0.5f}));
  WriteAll(head_in + "/row.raw", ints({1}));
  WriteAll(head_in + "/extra.raw", ints({2, 3}));
  WriteAll(head_in + "/manifest.txt",
           "step0 logits=logits.raw row_index=row.raw "
           "extra_indices=extra.raw\n");

  RunOptions head_ref;
  head_ref.model = model_path;
  head_ref.out_dir = root + "/head_ref";
  head_ref.signature = "cpu_head";
  head_ref.recorded_inputs = head_in;
  ASSERT_TRUE(signature_check::Run(head_ref));

  RunOptions head_test = head_ref;
  head_test.out_dir = root + "/head_test";
  ASSERT_TRUE(signature_check::Run(head_test));

  // Perturb `head_logits` so index 3 overtakes index 2.
  const std::string ref_head_bytes =
      ReadAll(head_ref.out_dir + "/c000.head_logits.raw");
  ASSERT_EQ(ref_head_bytes.size(), kTestVocab * sizeof(float));
  std::vector<float> test_head(kTestVocab);
  for (int i = 0; i < kTestVocab; ++i) {
    std::memcpy(&test_head[i], ref_head_bytes.data() + i * sizeof(float),
                sizeof(float));
  }
  test_head[3] = test_head[2] + 0.25f;
  WriteAll(head_test.out_dir + "/c000.head_logits.raw", Floats(test_head));

  auto head_default = Compare(head_ref.out_dir, head_test.out_dir, 0.5, "");
  ASSERT_TRUE(head_default) << head_default.Error();
  EXPECT_THAT(head_default->report, Not(HasSubstr("top-1 differs")));

  const std::string head_json = root + "/head_compare.jsonl";
  auto head_verdict = Compare(head_ref.out_dir, head_test.out_dir, 0.5,
                              head_json, {"head_logits"});
  ASSERT_TRUE(head_verdict) << head_verdict.Error();
  EXPECT_TRUE(head_verdict->ok) << head_verdict->report;
  EXPECT_THAT(head_verdict->report, HasSubstr("head_logits: relative "));
  EXPECT_THAT(head_verdict->report,
              HasSubstr("; top-1 differs in 1 of 1 rows, smallest margin "));
  EXPECT_THAT(ReadAll(head_json),
              HasSubstr("\"rows\":1,\"top1_differing\":1,\"margin\":"));

  // Out-of-bounds EMBEDDING_LOOKUP index fails cleanly with an index error.
  WriteAll(head_in + "/row_oob.raw", ints({99}));
  WriteAll(head_in + "/manifest.txt",
           "step0 logits=logits.raw row_index=row_oob.raw "
           "extra_indices=extra.raw\n");
  RunOptions head_oob = head_ref;
  head_oob.out_dir = root + "/head_oob";
  EXPECT_FALSE(signature_check::Run(head_oob));
  EXPECT_THAT(ReadAll(head_oob.out_dir + "/index.jsonl"),
              HasSubstr("\"error\":"));
}

}  // namespace
}  // namespace litert::nvidia::signature_check
