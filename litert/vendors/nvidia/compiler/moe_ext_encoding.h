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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_EXT_ENCODING_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_EXT_ENCODING_H_

// Pure C++ constants and INT2->INT4 re-encoding helpers shared between the
// "moe" op parser (moe_ext_op.h) and the runtime plugin loader (moe_plugin.cc)
// without pulling FlatBuffers or LiteRT compiler headers into the dispatch
// shared library.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace litert::nvidia {

// Encoding of the expert weight pieces in the model file:
//   0: signed INT4 (2 values/byte, even in low nibble), zero point 0.
//   1: signed INT2 (4 values/byte, LSB-first), zero point 0 -> INT4 code q,
//      scale s.
//   2: centered INT2 (zero point -0.5) -> INT4 code 2q + 1 in {-3,-1,1,3},
//      arena scale s / 2 (exact).
//   3: signed INT8 (1 value/byte), per-row FP32 scales.
inline constexpr int32_t kMoeWeightsInt4 = 0;
inline constexpr int32_t kMoeWeightsInt2 = 1;
inline constexpr int32_t kMoeWeightsCenteredInt2 = 2;
inline constexpr int32_t kMoeWeightsInt8 = 3;

// Matches kLiteRtNvidiaMoeHiddenRotationMaxDim in trtllm/moe_hidden_rotation.h.
inline constexpr int32_t kMoeHiddenRotationMaxDim = 4096;

inline bool IsMoeInt2Encoding(int32_t weight_encoding) {
  return weight_encoding == kMoeWeightsInt2 ||
         weight_encoding == kMoeWeightsCenteredInt2;
}

// Whether the arena of INT2 experts keeps the model file's bytes instead of
// widening to INT4: enabled, on the device, INT2 encoding, and both dims
// multiples of 64 (so native row bytes are multiples of 16 for the transpose
// and prefill kernels).
inline bool MoeNativeInt2Arena(int32_t weight_encoding, int32_t model_dim,
                               int32_t hidden_dim, bool on_device,
                               bool enabled) {
  return enabled && on_device && IsMoeInt2Encoding(weight_encoding) &&
         model_dim > 0 && hidden_dim > 0 && model_dim % 64 == 0 &&
         hidden_dim % 64 == 0;
}

// The arena bytes of weight piece `piece` (0 gate, 1 up, 2 down). When
// `native_int2` is true and `weight_encoding` is INT2, returns the native 2-bit
// byte count (matching the model file); otherwise INT4 (or INT8 for INT8).
inline uint64_t MoeArenaWeightBytes(int piece, int32_t experts,
                                    int32_t model_dim, int32_t hidden_dim,
                                    int32_t weight_encoding, bool native_int2) {
  if (piece < 0 || piece > 2 || experts <= 0 || model_dim <= 0 ||
      hidden_dim <= 0) {
    return 0;
  }
  const uint64_t rows =
      static_cast<uint64_t>(piece == 2 ? model_dim : hidden_dim) *
      static_cast<uint64_t>(experts);
  const uint64_t cols =
      static_cast<uint64_t>(piece == 2 ? hidden_dim : model_dim);
  const uint64_t bits =
      weight_encoding == kMoeWeightsInt8
          ? 8
          : (native_int2 && IsMoeInt2Encoding(weight_encoding) ? 2 : 4);
  return rows * cols * bits / 8;
}

// Re-encodes one packed INT2 byte (4 signed 2-bit values, LSB-first) into two
// packed INT4 bytes stored little-endian in a uint16_t (even element in low
// nibble). When `centered` is true, maps q in {-2,-1,0,1} to 2q + 1 in
// {-3,-1,1,3}; otherwise preserves q in {-2,-1,0,1}.
inline constexpr uint16_t MoeReencodeInt2ByteScalar(uint8_t byte,
                                                    bool centered) {
  uint16_t out = 0;
  for (int i = 0; i < 4; ++i) {
    const int raw = (byte >> (2 * i)) & 0x3;
    const int q = (raw & 0x2) ? (raw - 4) : raw;
    const int c = centered ? (2 * q + 1) : q;
    const uint16_t nib = static_cast<uint16_t>(c & 0xf);
    out |= static_cast<uint16_t>(nib << (4 * i));
  }
  return out;
}

inline constexpr std::array<uint16_t, 256> MakeMoeInt2ToInt4Table(
    bool centered) {
  std::array<uint16_t, 256> table{};
  for (int b = 0; b < 256; ++b) {
    table[b] = MoeReencodeInt2ByteScalar(static_cast<uint8_t>(b), centered);
  }
  return table;
}

inline const std::array<uint16_t, 256>& MoeInt2ToInt4Table(bool centered) {
  static constexpr std::array<uint16_t, 256> kSymTable =
      MakeMoeInt2ToInt4Table(/*centered=*/false);
  static constexpr std::array<uint16_t, 256> kCenteredTable =
      MakeMoeInt2ToInt4Table(/*centered=*/true);
  return centered ? kCenteredTable : kSymTable;
}

// Expands `src_bytes` of packed INT2 weights into `2 * src_bytes` of packed
// INT4 weights in `dst` (assumes little-endian host, matching the INT4 nibble
// loader). `dst` must not alias `src`.
inline void MoeExpandInt2ToInt4(const uint8_t* src, size_t src_bytes,
                                bool centered, uint8_t* dst) {
  const auto& table = MoeInt2ToInt4Table(centered);
  for (size_t i = 0; i < src_bytes; ++i) {
    const uint16_t pair = table[src[i]];
    std::memcpy(dst + i * 2, &pair, sizeof(pair));
  }
}

// Halves `count` FP32 scales in place (exact in IEEE-754 FP32 for normal
// values), pairing with the `2q + 1` code expansion of centered INT2.
inline void MoeHalveScales(float* scales, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    scales[i] *= 0.5f;
  }
}

// IEEE-754 binary16 bits to FP32 (used for FLOAT16 rotation matrices and
// FLOAT16 unit record scale checks).
inline float MoeHalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1fu;
  uint32_t mant = static_cast<uint32_t>(bits) & 0x3ffu;
  uint32_t word = 0;
  if (exp == 0) {
    if (mant == 0) {
      word = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3ffu;
      word = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    word = sign | 0x7f800000u | (mant << 13);
  } else {
    word = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_EXT_ENCODING_H_
