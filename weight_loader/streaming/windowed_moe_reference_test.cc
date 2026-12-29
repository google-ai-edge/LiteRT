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

#include "weight_loader/streaming/windowed_moe_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/packed_expert_codec.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_op_schema.h"

namespace weight_loader::streaming {
namespace {

using stream_testing::DecodeDenseExpert;
using stream_testing::DenseExpert;
using stream_testing::MakeSyntheticExpertBank;
using stream_testing::SyntheticRandom;

double Silu(double x) { return x / (1.0 + std::exp(-x)); }

// A bank in memory and the reference over it.
struct Bank {
  WindowedMoeParams params;
  std::vector<uint8_t> bytes;

  Bank(const ExpertRecordLayout& layout, int window, int rows = 1) {
    params.layout = layout;
    params.window_size = window;
    params.rows = rows;
    bytes.assign(layout.bank_bytes(), 0);
  }

  uint8_t* record(uint32_t expert) {
    return bytes.data() + size_t{expert} * params.layout.record_stride;
  }

  // Sets every code of both matrices of `expert`.
  void FillCodes(uint32_t expert, uint32_t code) {
    const ExpertRecordLayout& layout = params.layout;
    for (size_t f = 0; f < layout.ffw_dim; ++f) {
      for (size_t l = 0; l < layout.latent_dim; ++l) {
        SetGate(expert, f, l, code);
        SetDown(expert, l, f, code);
      }
    }
  }
  void SetGate(uint32_t expert, size_t f, size_t l, uint32_t code) {
    const ExpertRecordLayout& layout = params.layout;
    PackCode(record(expert) + layout.gate_packed_offset +
                 f * layout.gate_row_bytes(),
             l, layout.weight_bits, code);
  }
  void SetDown(uint32_t expert, size_t l, size_t f, uint32_t code) {
    const ExpertRecordLayout& layout = params.layout;
    PackCode(record(expert) + layout.down_packed_offset +
                 l * layout.down_row_bytes(),
             f, layout.weight_bits, code);
  }
  // Sets every scale of `expert`.
  void FillScales(uint32_t expert, float gate_scale, float down_scale) {
    const ExpertRecordLayout& layout = params.layout;
    for (size_t f = 0; f < layout.ffw_dim; ++f) {
      StoreLittleEndian16(record(expert) + layout.gate_scale_offset + 2 * f,
                          FloatToFp16(gate_scale));
    }
    for (size_t l = 0; l < layout.latent_dim; ++l) {
      StoreLittleEndian16(record(expert) + layout.down_scale_offset + 2 * l,
                          FloatToFp16(down_scale));
    }
  }

  std::vector<float> Run(const std::vector<float>& z,
                         const std::vector<int32_t>& trace,
                         const std::vector<float>& weights) {
    std::vector<float> out(z.size(), -777.0f);
    WindowedMoeReference(
        params, [this](uint32_t expert) { return record(expert); }, z.data(),
        trace.data(), weights.data(), out.data());
    return out;
  }
};

// E = 4, F = 4, L = 4, K = 1: small enough to work out by hand.
ExpertRecordLayout TinyLayout(uint32_t bits, float zero_point) {
  return ExpertRecordLayout::Canonical(4, 4, 4, bits, zero_point);
}

// The hand-worked case of the three zero-point tests: z = (1, 0, 0, 0), every
// code `code`, every scale 1. Then every gate product is (code - zp), every
// hidden value is h = SiLU(code - zp), and every output is
// 4 * h * (code - zp).
std::vector<float> RunUniformExpert(uint32_t bits, float zero_point,
                                    uint32_t code) {
  Bank bank(TinyLayout(bits, zero_point), /*window=*/1);
  bank.FillCodes(2, code);
  bank.FillScales(2, 1.0f, 1.0f);
  return bank.Run({1.0f, 0.0f, 0.0f, 0.0f}, {2, 1}, {1.0f});
}

TEST(WindowedMoeReferenceTest, Cint2OffsetOnePointFive) {
  // Code 3 is the weight 1.5: h = SiLU(1.5) = 1.2263617, and each output is
  // 4 * h * 1.5 = 7.3581703.
  for (const float value : RunUniformExpert(2, 1.5f, 3)) {
    EXPECT_NEAR(value, 7.3581703, 1e-5);
  }
  // Code 0 is -1.5: h = SiLU(-1.5) = -0.2736383; 4 * h * -1.5 = 1.6418297.
  for (const float value : RunUniformExpert(2, 1.5f, 0)) {
    EXPECT_NEAR(value, 1.6418297, 1e-5);
  }
  // Codes 1 and 2 are -0.5 and 0.5.
  for (const float value : RunUniformExpert(2, 1.5f, 1)) {
    EXPECT_NEAR(value, 4 * Silu(-0.5) * -0.5, 1e-5);
  }
  for (const float value : RunUniformExpert(2, 1.5f, 2)) {
    EXPECT_NEAR(value, 4 * Silu(0.5) * 0.5, 1e-5);
  }
}

TEST(WindowedMoeReferenceTest, Int2OffsetTwo) {
  // With zero point 2 the same codes are -2, -1, 0, 1. Code 3 is the weight
  // 1: h = SiLU(1) = 0.7310586; 4 * h * 1 = 2.9242343.
  for (const float value : RunUniformExpert(2, 2.0f, 3)) {
    EXPECT_NEAR(value, 2.9242343, 1e-5);
  }
  // Code 2 is the weight 0: the expert contributes nothing.
  for (const float value : RunUniformExpert(2, 2.0f, 2)) {
    EXPECT_EQ(value, 0.0f);
  }
  // Code 0 is -2: h = SiLU(-2) = -0.2384058; 4 * h * -2 = 1.9072465.
  for (const float value : RunUniformExpert(2, 2.0f, 0)) {
    EXPECT_NEAR(value, 1.9072465, 1e-5);
  }
  for (const float value : RunUniformExpert(2, 2.0f, 1)) {
    EXPECT_NEAR(value, 4 * Silu(-1.0) * -1.0, 1e-5);
  }
}

TEST(WindowedMoeReferenceTest, Int4OffsetEight) {
  // Code 15 is the weight 7: h = SiLU(7) = 6.9936225; 4 * h * 7 = 195.82143.
  for (const float value : RunUniformExpert(4, 8.0f, 15)) {
    EXPECT_NEAR(value, 195.82143, 1e-3);
  }
  // Code 8 is the weight 0.
  for (const float value : RunUniformExpert(4, 8.0f, 8)) {
    EXPECT_EQ(value, 0.0f);
  }
  // Code 0 is -8: h = SiLU(-8) = -0.0026828; 4 * h * -8 = 0.0858496.
  for (const float value : RunUniformExpert(4, 8.0f, 0)) {
    EXPECT_NEAR(value, 0.0858496, 1e-5);
  }
  // Code 9 is 1.
  for (const float value : RunUniformExpert(4, 8.0f, 9)) {
    EXPECT_NEAR(value, 2.9242343, 1e-5);
  }
}

// Writes into `expert` a down matrix that is the identity under zero point 2
// (2 bits) or 8 (4 bits): then z_out = weight * SiLU(z @ Wg^T) * down_scale.
void SetIdentityDown(Bank* bank, uint32_t expert) {
  const ExpertRecordLayout& layout = bank->params.layout;
  const uint32_t zero = layout.weight_bits == 2 ? 2 : 8;
  for (size_t l = 0; l < layout.latent_dim; ++l) {
    for (size_t f = 0; f < layout.ffw_dim; ++f) {
      bank->SetDown(expert, l, f, f == l ? zero + 1 : zero);
    }
  }
}

TEST(WindowedMoeReferenceTest, LsbFirstPacking) {
  // 2 bits. Every gate row is the one byte 0xE4 = 0b11'10'01'00, written
  // directly: columns 0, 1, 2, 3 hold the codes 0, 1, 2, 3, which are the
  // weights -2, -1, 0, 1 under zero point 2.
  {
    Bank bank(TinyLayout(2, 2.0f), 1);
    const ExpertRecordLayout& layout = bank.params.layout;
    ASSERT_EQ(layout.gate_row_bytes(), 1);
    for (size_t f = 0; f < 4; ++f) {
      bank.record(1)[layout.gate_packed_offset + f] = 0xE4;
    }
    SetIdentityDown(&bank, 1);
    bank.FillScales(1, 1.0f, 1.0f);
    const double weights[] = {-2.0, -1.0, 0.0, 1.0};
    for (int column = 0; column < 4; ++column) {
      std::vector<float> z(4, 0.0f);
      z[column] = 1.0f;
      // z picks one column: every hidden value is SiLU(weight of the column).
      for (const float value : bank.Run(z, {1, 1}, {1.0f})) {
        EXPECT_NEAR(value, Silu(weights[column]), 1e-6) << column;
      }
    }
    // The down matrix is read the same way: row l is the byte that holds code
    // 3 in column l and code 2 elsewhere.
    EXPECT_EQ(bank.record(1)[layout.down_packed_offset + 0], 0xAB);
    EXPECT_EQ(bank.record(1)[layout.down_packed_offset + 1], 0xAE);
    EXPECT_EQ(bank.record(1)[layout.down_packed_offset + 2], 0xBA);
    EXPECT_EQ(bank.record(1)[layout.down_packed_offset + 3], 0xEA);
  }
  // 4 bits. Every gate row is the bytes 0x21, 0x43: columns 0, 1, 2, 3 hold
  // 1, 2, 3, 4, which are -7, -6, -5, -4 under zero point 8.
  {
    Bank bank(TinyLayout(4, 8.0f), 1);
    const ExpertRecordLayout& layout = bank.params.layout;
    ASSERT_EQ(layout.gate_row_bytes(), 2);
    for (size_t f = 0; f < 4; ++f) {
      bank.record(3)[layout.gate_packed_offset + 2 * f] = 0x21;
      bank.record(3)[layout.gate_packed_offset + 2 * f + 1] = 0x43;
    }
    SetIdentityDown(&bank, 3);
    bank.FillScales(3, 1.0f, 1.0f);
    const double weights[] = {-7.0, -6.0, -5.0, -4.0};
    for (int column = 0; column < 4; ++column) {
      std::vector<float> z(4, 0.0f);
      z[column] = 1.0f;
      for (const float value : bank.Run(z, {3, 1}, {1.0f})) {
        EXPECT_NEAR(value, Silu(weights[column]), 1e-6) << column;
      }
    }
  }
  // Rows are whole bytes: with L = 8 and 2 bits, row f of the gate matrix is
  // bytes 2f and 2f + 1, and column 5 of a row is bits 2..3 of its second
  // byte.
  {
    Bank bank(ExpertRecordLayout::Canonical(2, 4, 8, 2, 2.0f), 1);
    const ExpertRecordLayout& layout = bank.params.layout;
    ASSERT_EQ(layout.gate_row_bytes(), 2);
    std::memset(bank.record(0) + layout.gate_packed_offset, 0xAA, 8);  // 0s
    // Row 2, column 5: code 3 (weight 1).
    bank.record(0)[layout.gate_packed_offset + 2 * 2 + 1] = 0xAE;
    for (size_t l = 0; l < 8; ++l) {
      for (size_t f = 0; f < 4; ++f) {
        bank.SetDown(0, l, f, l == f ? 3 : 2);  // out[l] = hidden[l], l < 4
      }
    }
    bank.FillScales(0, 1.0f, 1.0f);
    std::vector<float> z(8, 0.0f);
    z[5] = 1.0f;
    const std::vector<float> out = bank.Run(z, {0, 1}, {1.0f});
    for (size_t l = 0; l < 8; ++l) {
      EXPECT_NEAR(out[l], l == 2 ? Silu(1.0) : 0.0, 1e-6) << l;
    }
  }
}

TEST(WindowedMoeReferenceTest, Fp16ScalesLittleEndian) {
  Bank bank(TinyLayout(2, 2.0f), 1);
  const ExpertRecordLayout& layout = bank.params.layout;
  // Gate: code 3 (weight 1) in column 0 of every row.
  for (size_t f = 0; f < 4; ++f) {
    for (size_t l = 0; l < 4; ++l) {
      bank.SetGate(0, f, l, l == 0 ? 3 : 2);
    }
  }
  SetIdentityDown(&bank, 0);
  // Scales as bytes: 2.0 is 0x4000, stored 0x00 0x40; 0.5 is 0x3800, stored
  // 0x00 0x38. Read in the wrong byte order they would be 0x0040 and 0x0038,
  // tiny subnormals.
  uint8_t* record = bank.record(0);
  for (size_t f = 0; f < 4; ++f) {
    record[layout.gate_scale_offset + 2 * f] = 0x00;
    record[layout.gate_scale_offset + 2 * f + 1] = 0x40;
  }
  for (size_t l = 0; l < 4; ++l) {
    record[layout.down_scale_offset + 2 * l] = 0x00;
    record[layout.down_scale_offset + 2 * l + 1] = 0x38;
  }
  // out[l] = SiLU(1 * 2.0) * 0.5 = 0.8807971.
  for (const float value : bank.Run({1.0f, 0.0f, 0.0f, 0.0f}, {0, 1}, {1.0f})) {
    EXPECT_NEAR(value, 0.8807971, 1e-6);
  }
  // One scale per row: gate row 1 scaled by 1.5 (0x3E00), down row 2 by -1
  // (0xBC00), down row 3 by 0.333251953125 (0x3555, both bytes nonzero).
  record[layout.gate_scale_offset + 2 * 1] = 0x00;
  record[layout.gate_scale_offset + 2 * 1 + 1] = 0x3E;
  record[layout.down_scale_offset + 2 * 2] = 0x00;
  record[layout.down_scale_offset + 2 * 2 + 1] = 0xBC;
  record[layout.down_scale_offset + 2 * 3] = 0x55;
  record[layout.down_scale_offset + 2 * 3 + 1] = 0x35;
  const std::vector<float> out =
      bank.Run({1.0f, 0.0f, 0.0f, 0.0f}, {0, 1}, {1.0f});
  EXPECT_NEAR(out[0], Silu(2.0) * 0.5, 1e-6);
  EXPECT_NEAR(out[1], Silu(1.5) * 0.5, 1e-6);
  EXPECT_NEAR(out[2], Silu(2.0) * -1.0, 1e-6);
  EXPECT_NEAR(out[3], Silu(2.0) * 0.333251953125, 1e-6);
}

TEST(WindowedMoeReferenceTest, NonCanonicalFieldOffsets) {
  const uint32_t experts = 6;
  const uint32_t ffw = 16;
  const uint32_t latent = 8;
  for (const uint32_t bits : {2u, 4u}) {
    SCOPED_TRACE(bits);
    const ExpertRecordLayout canonical = ExpertRecordLayout::Canonical(
        experts, ffw, latent, bits, DefaultWeightZeroPointOffset(bits));
    const std::vector<uint8_t> canonical_bank =
        MakeSyntheticExpertBank(canonical, /*seed=*/7);

    // The same fields in another order, with gaps, at odd offsets, and in
    // records twice as long.
    ExpertRecordLayout moved = canonical;
    moved.record_stride = 2 * canonical.record_stride;
    moved.down_scale_offset = 3;
    moved.gate_scale_offset = 101;
    moved.down_packed_offset = 1001;
    moved.gate_packed_offset = 4096 + 77;
    std::string error;
    ASSERT_EQ(ValidateExpertRecordLayout(moved, 0, &error), kLiteRtStatusOk)
        << error;
    std::vector<uint8_t> moved_bank(moved.bank_bytes(), 0xEE);
    for (uint32_t e = 0; e < experts; ++e) {
      const uint8_t* from =
          canonical_bank.data() + size_t{e} * canonical.record_stride;
      uint8_t* to = moved_bank.data() + size_t{e} * moved.record_stride;
      std::memcpy(to + moved.gate_packed_offset,
                  from + canonical.gate_packed_offset,
                  canonical.gate_packed_bytes());
      std::memcpy(to + moved.down_packed_offset,
                  from + canonical.down_packed_offset,
                  canonical.down_packed_bytes());
      std::memcpy(to + moved.gate_scale_offset,
                  from + canonical.gate_scale_offset,
                  canonical.gate_scale_bytes());
      std::memcpy(to + moved.down_scale_offset,
                  from + canonical.down_scale_offset,
                  canonical.down_scale_bytes());
    }

    const int window = 3;
    const int rows = 4;
    WindowedMoeParams params;
    params.layout = canonical;
    params.window_size = window;
    params.rows = rows;
    WindowedMoeParams moved_params = params;
    moved_params.layout = moved;

    SyntheticRandom random(17);
    std::vector<float> z(rows * latent);
    for (float& value : z) value = random.NextFloat(-1.0f, 1.0f);
    const std::vector<int32_t> trace = {0, 1, 2, 1, 3, 1, 2, 2,
                                        3, 4, 2, 3, 3, 5, 4, 4};
    std::vector<float> weights(rows * window);
    for (float& value : weights) value = random.NextFloat(0.1f, 0.9f);

    std::vector<float> expected(z.size());
    WindowedMoeReference(
        params,
        [&](uint32_t e) {
          return canonical_bank.data() + size_t{e} * canonical.record_stride;
        },
        z.data(), trace.data(), weights.data(), expected.data());
    std::vector<float> actual(z.size());
    WindowedMoeReference(
        moved_params,
        [&](uint32_t e) {
          return moved_bank.data() + size_t{e} * moved.record_stride;
        },
        z.data(), trace.data(), weights.data(), actual.data());
    // The same weights from different places: the same bits out.
    EXPECT_EQ(0, std::memcmp(expected.data(), actual.data(),
                             expected.size() * sizeof(float)));
    double magnitude = 0;
    for (const float value : expected) magnitude += std::fabs(value);
    EXPECT_GT(magnitude, 0.01);
  }
}

// z_out from dense float matrices, in double.
std::vector<double> DenseMoe(const WindowedMoeParams& params,
                             const std::vector<uint8_t>& bank,
                             const std::vector<float>& z,
                             const std::vector<int32_t>& trace,
                             const std::vector<float>& weights) {
  const ExpertRecordLayout& layout = params.layout;
  const size_t latent = layout.latent_dim;
  const size_t ffw = layout.ffw_dim;
  const size_t window = params.window_size;
  std::vector<double> out(z.size(), 0.0);
  for (size_t r = 0; r < static_cast<size_t>(params.rows); ++r) {
    for (size_t k = 0; k < window; ++k) {
      const int32_t expert = trace[r * (window + 1) + k];
      const DenseExpert dense = DecodeDenseExpert(
          layout, bank.data() + size_t{1} * expert * layout.record_stride);
      std::vector<double> hidden(ffw);
      for (size_t f = 0; f < ffw; ++f) {
        double sum = 0;
        for (size_t l = 0; l < latent; ++l) {
          sum += static_cast<double>(z[r * latent + l]) *
                 dense.gate[f * latent + l];
        }
        hidden[f] = Silu(sum);
      }
      for (size_t l = 0; l < latent; ++l) {
        double sum = 0;
        for (size_t f = 0; f < ffw; ++f) {
          sum += hidden[f] * dense.down[l * ffw + f];
        }
        out[r * latent + l] += weights[r * window + k] * sum;
      }
    }
  }
  return out;
}

TEST(WindowedMoeReferenceTest, MatchesDenseFloatMath) {
  struct Case {
    uint32_t experts, ffw, latent, bits;
    float zero_point;
    int window, rows;
  };
  const Case cases[] = {
      {16, 64, 32, 2, 1.5f, 4, 3}, {16, 64, 32, 2, 2.0f, 4, 3},
      {16, 64, 32, 4, 8.0f, 4, 3}, {40, 24, 100, 2, 1.5f, 7, 5},
      {9, 130, 6, 4, 7.5f, 8, 2},  {300, 8, 8, 2, 1.5f, 256, 1},
      {5, 4, 4, 2, 1.5f, 1, 6},
  };
  uint64_t seed = 1000;
  for (const Case& c : cases) {
    SCOPED_TRACE(testing::Message()
                 << "E=" << c.experts << " F=" << c.ffw << " L=" << c.latent
                 << " bits=" << c.bits << " K=" << c.window);
    WindowedMoeParams params;
    params.layout = ExpertRecordLayout::Canonical(c.experts, c.ffw, c.latent,
                                                  c.bits, c.zero_point);
    std::string error;
    ASSERT_EQ(ValidateExpertRecordLayout(params.layout, 0, &error),
              kLiteRtStatusOk)
        << error;
    params.window_size = c.window;
    params.rows = c.rows;
    const std::vector<uint8_t> bank =
        MakeSyntheticExpertBank(params.layout, ++seed);
    SyntheticRandom random(seed);
    std::vector<float> z(size_t{1} * c.rows * c.latent);
    for (float& value : z) value = random.NextFloat(-2.0f, 2.0f);
    std::vector<int32_t> trace(size_t{1} * c.rows * (c.window + 1));
    std::vector<float> weights(size_t{1} * c.rows * c.window);
    for (int r = 0; r < c.rows; ++r) {
      for (int k = 0; k < c.window; ++k) {
        trace[r * (c.window + 1) + k] =
            static_cast<int32_t>(random.Next() % c.experts);
        weights[r * c.window + k] = random.NextFloat(0.05f, 1.0f);
      }
      trace[r * (c.window + 1) + c.window] = r + 1;
    }
    std::vector<float> out(z.size());
    WindowedMoeReference(
        params,
        [&](uint32_t e) {
          return bank.data() + size_t{e} * params.layout.record_stride;
        },
        z.data(), trace.data(), weights.data(), out.data());
    const std::vector<double> expected =
        DenseMoe(params, bank, z, trace, weights);
    double max_abs = 0;
    for (const double value : expected) {
      max_abs = std::max(max_abs, std::fabs(value));
    }
    ASSERT_GT(max_abs, 1e-3);  // The case is not trivially zero.
    for (size_t i = 0; i < out.size(); ++i) {
      ASSERT_NEAR(out[i], expected[i], 1e-4 * std::max(1.0, max_abs)) << i;
    }
  }
}

TEST(WindowedMoeReferenceTest, ZeroWeightSlotsAreSkipped) {
  WindowedMoeParams params;
  params.layout = ExpertRecordLayout::Canonical(8, 16, 8, 2, 1.5f);
  params.window_size = 4;
  params.rows = 1;
  const std::vector<uint8_t> bank = MakeSyntheticExpertBank(params.layout, 3);
  std::vector<uint32_t> asked;
  const auto record = [&](uint32_t e) {
    asked.push_back(e);
    return bank.data() + size_t{e} * params.layout.record_stride;
  };
  const std::vector<float> z = {0.5f,  -1.0f, 0.25f, 2.0f,
                                -0.5f, 1.0f,  0.75f, -2.0f};
  const std::vector<int32_t> trace = {5, 6, 7, 1, 9};
  std::vector<float> out(8);
  WindowedMoeReference(params, record, z.data(), trace.data(),
                       std::vector<float>{0.5f, 0.0f, 0.25f, 0.0f}.data(),
                       out.data());
  EXPECT_THAT(asked, testing::ElementsAre(5, 7));
  // The result is that of the two active experts alone.
  WindowedMoeParams two = params;
  two.window_size = 2;
  std::vector<float> out_two(8);
  WindowedMoeReference(two, record, z.data(),
                       std::vector<int32_t>{5, 7, 9}.data(),
                       std::vector<float>{0.5f, 0.25f}.data(), out_two.data());
  EXPECT_EQ(out, out_two);
  // No active expert at all: zeros.
  WindowedMoeReference(params, record, z.data(), trace.data(),
                       std::vector<float>(4, 0.0f).data(), out.data());
  EXPECT_THAT(out, testing::Each(0.0f));
}

TEST(WindowedMoeReferenceTest, RowsAreIndependentAndOutputMayBeInput) {
  WindowedMoeParams params;
  params.layout = ExpertRecordLayout::Canonical(8, 16, 8, 4, 8.0f);
  params.window_size = 2;
  params.rows = 3;
  const std::vector<uint8_t> bank = MakeSyntheticExpertBank(params.layout, 4);
  const auto record = [&](uint32_t e) {
    return bank.data() + size_t{e} * params.layout.record_stride;
  };
  SyntheticRandom random(9);
  std::vector<float> z(3 * 8);
  for (float& value : z) value = random.NextFloat(-1.0f, 1.0f);
  const std::vector<int32_t> trace = {0, 1, 1, 2, 1, 2, 2, 3, 3};
  const std::vector<float> weights = {0.6f, 0.8f, 0.3f, 0.7f, 1.0f, 0.1f};
  std::vector<float> all(z.size());
  WindowedMoeReference(params, record, z.data(), trace.data(), weights.data(),
                       all.data());
  // Row by row.
  WindowedMoeParams one = params;
  one.rows = 1;
  for (int r = 0; r < 3; ++r) {
    std::vector<float> out(8);
    WindowedMoeReference(one, record, z.data() + r * 8, trace.data() + r * 3,
                         weights.data() + r * 2, out.data());
    EXPECT_EQ(0, std::memcmp(out.data(), all.data() + r * 8, 8 * sizeof(float)))
        << r;
  }
  // In place.
  std::vector<float> in_place = z;
  WindowedMoeReference(params, record, in_place.data(), trace.data(),
                       weights.data(), in_place.data());
  EXPECT_EQ(in_place, all);
  // Expert ids out of [0, E) are clamped, not read out of bounds.
  const std::vector<int32_t> wild = {-3, 100, 1, 0, 7, 1};
  const std::vector<int32_t> clamped = {0, 7, 1, 0, 7, 1};
  WindowedMoeParams two_rows = params;
  two_rows.rows = 2;
  std::vector<float> out_wild(16), out_clamped(16);
  WindowedMoeReference(two_rows, record, z.data(), wild.data(), weights.data(),
                       out_wild.data());
  WindowedMoeReference(two_rows, record, z.data(), clamped.data(),
                       weights.data(), out_clamped.data());
  EXPECT_EQ(out_wild, out_clamped);
}

TEST(WindowedMoeReferenceTest, DynamicInt8QuantizesActivations) {
  // An identity-like expert under zero point 2: gate picks z[f] for row f,
  // down picks hidden[l] for row l. So z_out[l] = q(SiLU(q(z)[l])), where q
  // rounds a row to 127 steps of its largest magnitude.
  Bank bank(TinyLayout(2, 2.0f), 1);
  for (size_t f = 0; f < 4; ++f) {
    for (size_t l = 0; l < 4; ++l) {
      bank.SetGate(0, f, l, f == l ? 3 : 2);
    }
  }
  SetIdentityDown(&bank, 0);
  bank.FillScales(0, 1.0f, 1.0f);
  const std::vector<float> z = {1.27f, 0.014f, -0.636f, 0.3f};
  const auto quantize = [](std::vector<double> row) {
    double max_abs = 0;
    for (const double value : row)
      max_abs = std::max(max_abs, std::fabs(value));
    const double scale = max_abs / 127.0;
    for (double& value : row) value = std::round(value / scale) * scale;
    return row;
  };
  std::vector<double> expected = quantize({1.27, 0.014, -0.636, 0.3});
  // Steps of 0.01: 0.014 rounds to 0.01 and -0.636 to -0.64.
  EXPECT_NEAR(expected[1], 0.01, 1e-12);
  EXPECT_NEAR(expected[2], -0.64, 1e-12);
  for (double& value : expected) value = Silu(value);
  expected = quantize(expected);

  bank.params.activation_quant = WindowedMoeParams::kDynamicInt8;
  const std::vector<float> quantized = bank.Run(z, {0, 1}, {1.0f});
  for (size_t l = 0; l < 4; ++l) {
    EXPECT_NEAR(quantized[l], expected[l], 1e-5) << l;
  }
  // Without it the activations are exact.
  bank.params.activation_quant = WindowedMoeParams::kNone;
  const std::vector<float> exact = bank.Run(z, {0, 1}, {1.0f});
  for (size_t l = 0; l < 4; ++l) {
    EXPECT_NEAR(exact[l], Silu(z[l]), 1e-6) << l;
  }
  EXPECT_NE(exact, quantized);
  // A row of zeros stays zeros.
  bank.params.activation_quant = WindowedMoeParams::kDynamicInt8;
  EXPECT_THAT(bank.Run({0.0f, 0.0f, 0.0f, 0.0f}, {0, 1}, {1.0f}),
              testing::Each(0.0f));

  // A row whose largest magnitude is so small that the quantization step,
  // max / 127, underflows to zero is left as it is: no division by zero, no
  // NaN in any channel.
  const float denorm_min = std::numeric_limits<float>::denorm_min();
  for (const float tiny :
       {denorm_min, -denorm_min, 60 * denorm_min, 63 * denorm_min}) {
    SCOPED_TRACE(tiny);
    ASSERT_EQ(tiny / 127.0f, 0.0f);  // The step underflows.
    const std::vector<float> out =
        bank.Run({tiny, 0.0f, 0.0f, 0.0f}, {0, 1}, {1.0f});
    for (size_t l = 0; l < 4; ++l) {
      EXPECT_TRUE(std::isfinite(out[l])) << l << ": " << out[l];
    }
    // out[0] = SiLU(tiny) = tiny / 2, rounded to a subnormal.
    EXPECT_NEAR(out[0], tiny / 2, denorm_min);
    EXPECT_EQ(out[1], 0.0f);
    EXPECT_EQ(out[2], 0.0f);
    EXPECT_EQ(out[3], 0.0f);
  }
  // Subnormal rows whose step does not underflow are quantized as any other:
  // 1270 * denorm_min has the step 10 * denorm_min.
  {
    const std::vector<float> out =
        bank.Run({1270 * denorm_min, 14 * denorm_min, -636 * denorm_min, 0.0f},
                 {0, 1}, {1.0f});
    for (size_t l = 0; l < 4; ++l) {
      EXPECT_TRUE(std::isfinite(out[l])) << l;
    }
    // q(z) = (1270, 10, -640, 0) * denorm_min, halved by SiLU, and quantized
    // again in steps of 5 * denorm_min.
    EXPECT_EQ(out[0], 635 * denorm_min);
    EXPECT_EQ(out[1], 5 * denorm_min);
    EXPECT_EQ(out[2], -320 * denorm_min);
    EXPECT_EQ(out[3], 0.0f);
  }
  // Large finite rows quantize without overflow.
  {
    const float huge = std::numeric_limits<float>::max();
    const std::vector<float> out =
        bank.Run({huge / 4, -huge / 8, 0.0f, 1.0f}, {0, 1}, {1.0f});
    for (size_t l = 0; l < 4; ++l) {
      EXPECT_TRUE(std::isfinite(out[l])) << l << ": " << out[l];
    }
    EXPECT_GT(out[0], huge / 8);
  }
  // The largest float is its own 127th step, although 127 * (max / 127)
  // rounds to infinity: the row stays finite, as it is without quantization.
  {
    const float largest = std::numeric_limits<float>::max();
    ASSERT_TRUE(std::isinf(127.0f * (largest / 127.0f)));
    EXPECT_THAT(bank.Run({largest, 0.0f, 0.0f, 0.0f}, {0, 1}, {1.0f}),
                testing::ElementsAre(largest, 0.0f, 0.0f, 0.0f));
    // SiLU(-max) is -0.
    EXPECT_THAT(bank.Run({-largest, 0.0f, 0.0f, 1.0f}, {0, 1}, {1.0f}),
                testing::Each(testing::ResultOf(
                    [](float value) { return std::isfinite(value); }, true)));
    std::vector<float> row = {-largest, largest / 2, 0.0f, 1.0f};
    reference_internal::QuantizeRowDynamicInt8(row.data(), row.size());
    EXPECT_EQ(row[0], -largest);
    EXPECT_TRUE(std::isfinite(row[1]));
    EXPECT_EQ(row[2], 0.0f);
    EXPECT_EQ(row[3], 0.0f);  // Far below half a step.
    const float below = std::nextafter(largest, 0.0f);
    EXPECT_THAT(bank.Run({below, 0.0f, 0.0f, 0.0f}, {0, 1}, {1.0f}),
                testing::Each(testing::ResultOf(
                    [](float value) { return std::isfinite(value); }, true)));
  }
  // A NaN stays a NaN and does not spread to the row.
  {
    std::vector<float> row = {std::numeric_limits<float>::quiet_NaN(), 1.0f,
                              -0.5f};
    reference_internal::QuantizeRowDynamicInt8(row.data(), row.size());
    EXPECT_TRUE(std::isnan(row[0]));
    EXPECT_NEAR(row[1], 1.0f, 1e-6f);
    EXPECT_NEAR(row[2], -0.5f, 1.0f / 127.0f);
  }
}

}  // namespace
}  // namespace weight_loader::streaming
