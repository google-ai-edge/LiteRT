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

#include "weight_loader/streaming/scale_validation.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace weight_loader::streaming {
namespace {

inline void WriteLe16(uint8_t* dst, uint16_t value) {
  dst[0] = static_cast<uint8_t>(value & 0xFFu);
  dst[1] = static_cast<uint8_t>(value >> 8);
}

inline bool IsFiniteHalf(uint16_t bits) { return (bits & 0x7C00u) != 0x7C00u; }

void ExpectAllImplementationsMatch(const uint8_t* scales, size_t count,
                                   bool expected) {
  ASSERT_EQ(ScalesAreFiniteScalar(scales, count), expected);
  ASSERT_EQ(ScalesAreFiniteSwar(scales, count), expected);
#if defined(__AVX2__)
  ASSERT_EQ(ScalesAreFiniteAvx2(scales, count), expected);
#endif
  ASSERT_EQ(ScalesAreFinite(scales, count), expected);
}

class SplitMix64 {
 public:
  explicit SplitMix64(uint64_t seed) : state_(seed) {}

  uint64_t Next() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

 private:
  uint64_t state_;
};

TEST(ScaleValidationTest, EmptyAndNullBuffersAreFinite) {
  ExpectAllImplementationsMatch(nullptr, 0, true);
  uint8_t non_finite_guard[4] = {0x00, 0x7C, 0xFF, 0xFF};
  ExpectAllImplementationsMatch(non_finite_guard, 0, true);
}

TEST(ScaleValidationTest, EveryPatternInEveryLane) {
  // 1. Exhaustively check all 65,536 binary16 patterns in every SWAR lane (0..3)
  //    against 7 distinct finite neighbor fillers.
  constexpr std::array<uint16_t, 7> kFiniteFillers = {
      0x0000u, 0x0001u, 0x3C00u, 0x7BFFu, 0x8000u, 0x8001u, 0xFBFFu,
  };
  alignas(32) uint8_t swar_buf[8];
  for (const uint16_t filler : kFiniteFillers) {
    for (size_t lane = 0; lane < 4; ++lane) {
      for (size_t k = 0; k < 4; ++k) {
        WriteLe16(swar_buf + 2 * k, filler);
      }
      for (uint32_t pat = 0; pat < 65536u; ++pat) {
        const uint16_t value = static_cast<uint16_t>(pat);
        WriteLe16(swar_buf + 2 * lane, value);
        const bool expected = IsFiniteHalf(value);
        ASSERT_EQ(ScalesAreFiniteScalar(swar_buf, 4), expected)
            << "filler=" << filler << " lane=" << lane << " pat=" << pat;
        ASSERT_EQ(ScalesAreFiniteSwar(swar_buf, 4), expected)
            << "filler=" << filler << " lane=" << lane << " pat=" << pat;
#if defined(__AVX2__)
        ASSERT_EQ(ScalesAreFiniteAvx2(swar_buf, 4), expected)
            << "filler=" << filler << " lane=" << lane << " pat=" << pat;
#endif
        ASSERT_EQ(ScalesAreFinite(swar_buf, 4), expected)
            << "filler=" << filler << " lane=" << lane << " pat=" << pat;
      }
    }
  }

  // 2. Exhaustively check all 65,536 binary16 patterns in every 16-lane AVX2
  //    position (0..15) with varying buffer offsets 0..7.
  alignas(32) uint8_t wide_buf[64];
  for (size_t lane = 0; lane < 16; ++lane) {
    const size_t offset = lane & 7u;
    // Place non-finite canaries around the active slice to catch over-reads.
    for (size_t b = 0; b < sizeof(wide_buf); ++b) {
      wide_buf[b] = 0xFFu;
    }
    uint8_t* const slice = wide_buf + offset;
    for (size_t k = 0; k < 16; ++k) {
      WriteLe16(slice + 2 * k, kFiniteFillers[(k + lane) % kFiniteFillers.size()]);
    }
    for (uint32_t pat = 0; pat < 65536u; ++pat) {
      const uint16_t value = static_cast<uint16_t>(pat);
      WriteLe16(slice + 2 * lane, value);
      const bool expected = IsFiniteHalf(value);
      ASSERT_EQ(ScalesAreFiniteScalar(slice, 16), expected)
          << "lane=" << lane << " pat=" << pat;
      ASSERT_EQ(ScalesAreFiniteSwar(slice, 16), expected)
          << "lane=" << lane << " pat=" << pat;
#if defined(__AVX2__)
      ASSERT_EQ(ScalesAreFiniteAvx2(slice, 16), expected)
          << "lane=" << lane << " pat=" << pat;
#endif
      ASSERT_EQ(ScalesAreFinite(slice, 16), expected)
          << "lane=" << lane << " pat=" << pat;
    }
  }

  // 3. Exhaustively check all buffer alignments (0..7) x all lengths (0..67)
  //    x every element index with canary guard bytes on both sides.
  constexpr std::array<uint16_t, 10> kProbeValues = {
      0x0000u,  // +0.0 (finite)
      0x8000u,  // -0.0 (finite)
      0x03FFu,  // max subnormal (finite)
      0x7BFFu,  // max finite +65504
      0xFBFFu,  // min finite -65504
      0x7C00u,  // +inf (non-finite)
      0xFC00u,  // -inf (non-finite)
      0x7C01u,  // smallest +NaN (non-finite)
      0x7E00u,  // quiet +NaN (non-finite)
      0xFFFFu,  // -NaN all ones (non-finite)
  };
  constexpr size_t kMaxLen = 67;
  // Extra 32 bytes before and after filled with 0xFF (non-finite if read).
  std::vector<uint8_t> guarded(32 + 8 + 2 * kMaxLen + 32, 0xFFu);
  for (size_t offset = 0; offset < 8; ++offset) {
    uint8_t* const base = guarded.data() + 32 + offset;
    for (size_t len = 0; len <= kMaxLen; ++len) {
      std::fill(guarded.begin(), guarded.end(), 0xFFu);
      for (size_t i = 0; i < len; ++i) {
        WriteLe16(base + 2 * i, kFiniteFillers[(i + offset) % kFiniteFillers.size()]);
      }
      ASSERT_NO_FATAL_FAILURE(ExpectAllImplementationsMatch(base, len, true));

      for (size_t pos = 0; pos < len; ++pos) {
        const uint16_t saved =
            kFiniteFillers[(pos + offset) % kFiniteFillers.size()];
        for (const uint16_t probe : kProbeValues) {
          WriteLe16(base + 2 * pos, probe);
          const bool expected = IsFiniteHalf(probe);
          ASSERT_NO_FATAL_FAILURE(
              ExpectAllImplementationsMatch(base, len, expected));
        }
        WriteLe16(base + 2 * pos, saved);
      }
    }
  }
}

TEST(ScaleValidationTest, RandomBuffers) {
  SplitMix64 rng(0x5CA1E5123456789Aull);

  // 1. General random lengths 0..67 and offsets 0..7 across three regimes:
  //    all-finite, sparse non-finite, and uniform random bits.
  std::vector<uint8_t> storage(32 + 8 + 2 * 128 + 32);
  for (int iter = 0; iter < 12000; ++iter) {
    std::fill(storage.begin(), storage.end(), 0xFFu);
    const size_t offset = static_cast<size_t>(rng.Next() & 7u);
    const size_t len = static_cast<size_t>(rng.Next() % 68u);
    uint8_t* const base = storage.data() + 32 + offset;

    const int mode = iter % 3;
    for (size_t i = 0; i < len; ++i) {
      uint16_t bits = static_cast<uint16_t>(rng.Next() & 0xFFFFu);
      if (mode == 0 || mode == 1) {
        // Force finite by clearing one exponent bit if all 5 were set.
        if ((bits & 0x7C00u) == 0x7C00u) {
          bits &= ~0x0400u;
        }
      }
      WriteLe16(base + 2 * i, bits);
    }
    if (mode == 1 && len > 0) {
      // Inject 1 non-finite value at a random index (including tail indices).
      const size_t bad_pos = static_cast<size_t>(rng.Next() % len);
      const uint16_t bad_val =
          static_cast<uint16_t>(0x7C00u | (rng.Next() & 0x83FFu));
      WriteLe16(base + 2 * bad_pos, bad_val);
    }

    const bool expected = ScalesAreFiniteScalar(base, len);
    ASSERT_NO_FATAL_FAILURE(ExpectAllImplementationsMatch(base, len, expected));
  }

  // 2. Realistic MoE scale table sizes (e.g., F=256, L=1024, S/2=1280).
  for (const size_t len : {size_t{256}, size_t{1024}, size_t{1280}}) {
    for (size_t offset = 0; offset < 8; ++offset) {
      std::vector<uint8_t> buf(32 + 8 + 2 * len + 32, 0xFFu);
      uint8_t* const base = buf.data() + 32 + offset;
      for (size_t i = 0; i < len; ++i) {
        uint16_t bits = static_cast<uint16_t>(rng.Next() & 0xFFFFu);
        if ((bits & 0x7C00u) == 0x7C00u) {
          bits &= ~0x0400u;
        }
        WriteLe16(base + 2 * i, bits);
      }
      ASSERT_NO_FATAL_FAILURE(ExpectAllImplementationsMatch(base, len, true));
      for (const size_t bad_pos : {size_t{0}, len / 2, len - 1}) {
        const uint8_t b0 = base[2 * bad_pos];
        const uint8_t b1 = base[2 * bad_pos + 1];
        WriteLe16(base + 2 * bad_pos, 0xFC00u);
        ASSERT_NO_FATAL_FAILURE(
            ExpectAllImplementationsMatch(base, len, false));
        base[2 * bad_pos] = b0;
        base[2 * bad_pos + 1] = b1;
      }
    }
  }
}

}  // namespace
}  // namespace weight_loader::streaming
