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

#include "litert/vendors/nvidia/compiler/diffusion_conv_weights.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/compiler/diffusion_tensor_ops.h"

namespace litert::nvidia {
namespace {

// A FLOAT32 tensor of `dims` computed at run time.
DiffusionOpTensor Runtime(std::vector<int64_t> dims) {
  DiffusionOpTensor tensor;
  tensor.runtime = true;
  tensor.float32_unquantized = true;
  tensor.is_static = true;
  tensor.dims = std::move(dims);
  return tensor;
}

// The ways a tensor is not FLOAT32 data of a static shape, each applied to a
// copy of `tensor`.
std::vector<DiffusionOpTensor> NotStaticFloat32(
    const DiffusionOpTensor& tensor) {
  std::vector<DiffusionOpTensor> out;
  DiffusionOpTensor other_type = tensor;
  other_type.float32_unquantized = false;
  out.push_back(other_type);
  DiffusionOpTensor dynamic = tensor;
  dynamic.is_static = false;
  out.push_back(dynamic);
  DiffusionOpTensor empty = tensor;
  empty.dims[0] = 0;
  out.push_back(empty);
  return out;
}

ConvFilterFacts FloatConstant(ConvFilterElement element,
                              std::vector<int64_t> dims) {
  ConvFilterFacts facts;
  facts.constant = true;
  facts.element = element;
  facts.dims = std::move(dims);
  int64_t elements = 1;
  for (const int64_t dim : facts.dims) elements *= dim;
  facts.bytes = elements * (element == ConvFilterElement::kFloat16 ? 2 : 4);
  return facts;
}

// An INT8 constant [4, 1, 3, 2] with a scale per output channel.
ConvFilterFacts Int8PerChannel() {
  ConvFilterFacts facts;
  facts.constant = true;
  facts.element = ConvFilterElement::kInt8;
  facts.dims = {4, 1, 3, 2};
  facts.bytes = 24;
  facts.per_channel_quantized = true;
  facts.quantized_dimension = 0;
  facts.scales = {0.5f, 0.25f, 0.0f, 2.0f};
  facts.zero_points = {0, 0, 0, 0};
  return facts;
}

// The result of a DEQUANTIZE of a FLOAT16 constant [4, 1, 3, 2].
ConvFilterFacts Float16Dequantize() {
  ConvFilterFacts facts;
  facts.dims = {4, 1, 3, 2};
  facts.float16_dequantize = true;
  facts.dequantize_bytes = 48;
  return facts;
}

TEST(ConvFilterSourceTest, AFloatConstantIsASourceUnderEveryPolicy) {
  for (const bool diffusion : {false, true}) {
    EXPECT_EQ(
        ClassifyConvFilter(diffusion, FloatConstant(ConvFilterElement::kFloat32,
                                                    {8, 3, 3, 4})),
        ConvFilterSource::kFloatConstant);
    EXPECT_EQ(
        ClassifyConvFilter(diffusion, FloatConstant(ConvFilterElement::kFloat16,
                                                    {8, 3, 3, 4})),
        ConvFilterSource::kFloatConstant);
  }
}

TEST(ConvFilterSourceTest, Int8PerChannelIsASourceUnderDiffusionOnly) {
  EXPECT_EQ(ClassifyConvFilter(true, Int8PerChannel()),
            ConvFilterSource::kInt8PerChannelConstant);
  EXPECT_EQ(ClassifyConvFilter(false, Int8PerChannel()),
            ConvFilterSource::kNone);
}

// A float constant that does not store the elements of four positive
// dimensions is no source under any policy: the builder could not read it.
TEST(ConvFilterSourceTest, AFloatConstantStoresEveryElementOfItsShape) {
  const std::vector<std::function<void(ConvFilterFacts&)>> changes = {
      // Fewer bytes than the elements, more, and none.
      [](ConvFilterFacts& f) { f.bytes -= 1; },
      [](ConvFilterFacts& f) { f.bytes /= 2; },
      [](ConvFilterFacts& f) { f.bytes *= 2; },
      [](ConvFilterFacts& f) { f.bytes = 0; },
      [](ConvFilterFacts& f) { f.bytes = -f.bytes; },
      // Not four positive static dimensions.
      [](ConvFilterFacts& f) { f.dims = {8, 3, 12}; },
      [](ConvFilterFacts& f) { f.dims = {8, 3, 3, 4, 1}; },
      [](ConvFilterFacts& f) { f.dims = {}; },
      [](ConvFilterFacts& f) {
        f.dims = {8, 0, 3, 4};
        f.bytes = 0;
      },
  };
  for (const bool diffusion : {false, true}) {
    for (const ConvFilterElement element :
         {ConvFilterElement::kFloat32, ConvFilterElement::kFloat16}) {
      for (size_t i = 0; i < changes.size(); ++i) {
        ConvFilterFacts facts = FloatConstant(element, {8, 3, 3, 4});
        changes[i](facts);
        EXPECT_EQ(ClassifyConvFilter(diffusion, facts), ConvFilterSource::kNone)
            << "change " << i;
      }
    }
  }
}

// The elements of a shape and their bytes are counted without a product that
// overflows: a shape of more elements than an int64_t holds is not taken for
// one whose few bytes a constant stores.
TEST(ConvFilterSourceTest, SizesThatOverflowAreNoSource) {
  // (2^31 - 2^16 + 1) * (2^31 + 2^16 + 1) = 2^62 + 1: with the 4, 2^64 + 4
  // elements, which is 4 in 64 bits.
  const std::vector<int64_t> four_in_64_bits = {
      1, 4, (int64_t{1} << 31) - (int64_t{1} << 16) + 1,
      (int64_t{1} << 31) + (int64_t{1} << 16) + 1};
  ConvFilterFacts int8 = Int8PerChannel();
  int8.dims = four_in_64_bits;
  int8.bytes = 4;
  int8.scales = {0.5f};
  int8.zero_points = {0};
  EXPECT_EQ(ClassifyConvFilter(true, int8), ConvFilterSource::kNone);
  ConvFilterFacts dequantize = Float16Dequantize();
  dequantize.dims = four_in_64_bits;
  dequantize.dequantize_bytes = 8;
  EXPECT_EQ(ClassifyConvFilter(true, dequantize), ConvFilterSource::kNone);
  for (const bool diffusion : {false, true}) {
    ConvFilterFacts float32;
    float32.constant = true;
    float32.element = ConvFilterElement::kFloat32;
    float32.dims = four_in_64_bits;
    float32.bytes = 16;
    EXPECT_EQ(ClassifyConvFilter(diffusion, float32), ConvFilterSource::kNone);
    ConvFilterFacts float16 = float32;
    float16.element = ConvFilterElement::kFloat16;
    float16.bytes = 8;
    EXPECT_EQ(ClassifyConvFilter(diffusion, float16), ConvFilterSource::kNone);
  }

  // 2^62 elements, which an int64_t holds: their bytes are 2^63 or 2^64,
  // which it does not.
  const std::vector<int64_t> two_to_62 = {1, 1, int64_t{1} << 31,
                                          int64_t{1} << 31};
  dequantize.dims = two_to_62;
  for (const int64_t bytes : {std::numeric_limits<int64_t>::min(), int64_t{0},
                              std::numeric_limits<int64_t>::max()}) {
    dequantize.dequantize_bytes = bytes;
    EXPECT_EQ(ClassifyConvFilter(true, dequantize), ConvFilterSource::kNone);
    ConvFilterFacts float32;
    float32.constant = true;
    float32.element = ConvFilterElement::kFloat32;
    float32.dims = two_to_62;
    float32.bytes = bytes;
    EXPECT_EQ(ClassifyConvFilter(true, float32), ConvFilterSource::kNone);
  }
}

ConvBiasFacts ConstantBias(ConvFilterElement element, int64_t bytes) {
  ConvBiasFacts facts;
  facts.constant = true;
  facts.element = element;
  facts.bytes = bytes;
  return facts;
}

TEST(ConvBiasTest, AFloatConstantOfOneElementPerChannelIsReadable) {
  EXPECT_TRUE(
      IsConvBiasReadable(ConstantBias(ConvFilterElement::kFloat32, 32), 8));
  EXPECT_TRUE(
      IsConvBiasReadable(ConstantBias(ConvFilterElement::kFloat16, 16), 8));
}

TEST(ConvBiasTest, DeclinedOutsideTheRule) {
  // Computed at run time.
  ConvBiasFacts runtime = ConstantBias(ConvFilterElement::kFloat32, 32);
  runtime.constant = false;
  EXPECT_FALSE(IsConvBiasReadable(runtime, 8));
  // A constant of another type: the INT32 bias of a quantized convolution has
  // the bytes of a FLOAT32 one.
  EXPECT_FALSE(
      IsConvBiasReadable(ConstantBias(ConvFilterElement::kOther, 32), 8));
  EXPECT_FALSE(
      IsConvBiasReadable(ConstantBias(ConvFilterElement::kInt8, 8), 8));
  // Not one element per output channel.
  for (const int64_t bytes : {0, 16, 28, 31, 33, 36, 64, -32}) {
    EXPECT_FALSE(
        IsConvBiasReadable(ConstantBias(ConvFilterElement::kFloat32, bytes), 8))
        << bytes;
  }
  for (const int64_t bytes : {0, 8, 15, 17, 32}) {
    EXPECT_FALSE(
        IsConvBiasReadable(ConstantBias(ConvFilterElement::kFloat16, bytes), 8))
        << bytes;
  }
  // No output channels.
  EXPECT_FALSE(
      IsConvBiasReadable(ConstantBias(ConvFilterElement::kFloat32, 0), 0));
  EXPECT_FALSE(
      IsConvBiasReadable(ConstantBias(ConvFilterElement::kFloat32, 32), -8));
}

// A channel whose scale is 0 has a filter of zeros, which the host can write.
TEST(ConvFilterSourceTest, AZeroScaleIsTaken) {
  ConvFilterFacts facts = Int8PerChannel();
  facts.scales = {0.0f, 0.0f, 0.0f, 0.0f};
  EXPECT_EQ(ClassifyConvFilter(true, facts),
            ConvFilterSource::kInt8PerChannelConstant);
}

TEST(ConvFilterSourceTest, Int8DeclinedOutsideTheRule) {
  const std::vector<std::function<void(ConvFilterFacts&)>> changes = {
      // Per tensor, or along another axis.
      [](ConvFilterFacts& f) { f.per_channel_quantized = false; },
      [](ConvFilterFacts& f) { f.quantized_dimension = 3; },
      // A scale that is negative or not finite; a zero point that is not 0.
      [](ConvFilterFacts& f) { f.scales[1] = -0.25f; },
      [](ConvFilterFacts& f) {
        f.scales[2] = std::numeric_limits<float>::infinity();
      },
      [](ConvFilterFacts& f) {
        f.scales[3] = std::numeric_limits<float>::quiet_NaN();
      },
      [](ConvFilterFacts& f) { f.zero_points[0] = 1; },
      [](ConvFilterFacts& f) { f.zero_points[3] = -128; },
      // Not a scale and a zero point for every output channel.
      [](ConvFilterFacts& f) { f.scales.pop_back(); },
      [](ConvFilterFacts& f) { f.zero_points.pop_back(); },
      // Not four positive static dimensions, or not their bytes.
      [](ConvFilterFacts& f) { f.dims = {4, 3, 2}; },
      [](ConvFilterFacts& f) { f.dims = {}; },
      [](ConvFilterFacts& f) { f.dims = {4, 0, 3, 2}; },
      [](ConvFilterFacts& f) { f.bytes = 23; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    ConvFilterFacts facts = Int8PerChannel();
    changes[i](facts);
    EXPECT_EQ(ClassifyConvFilter(true, facts), ConvFilterSource::kNone)
        << "change " << i;
  }
}

TEST(ConvFilterSourceTest, Float16DequantizeIsASourceUnderDiffusionOnly) {
  EXPECT_EQ(ClassifyConvFilter(true, Float16Dequantize()),
            ConvFilterSource::kFloat16Dequantize);
  EXPECT_EQ(ClassifyConvFilter(false, Float16Dequantize()),
            ConvFilterSource::kNone);
}

TEST(ConvFilterSourceTest, Float16DequantizeDeclinedOutsideTheRule) {
  const std::vector<std::function<void(ConvFilterFacts&)>> changes = {
      // Another op gives the filter.
      [](ConvFilterFacts& f) { f.float16_dequantize = false; },
      // Not four positive static dimensions, or not their bytes.
      [](ConvFilterFacts& f) { f.dims = {4, 3, 2}; },
      [](ConvFilterFacts& f) { f.dims = {4, 1, 3, -1}; },
      [](ConvFilterFacts& f) { f.dequantize_bytes = 24; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    ConvFilterFacts facts = Float16Dequantize();
    changes[i](facts);
    EXPECT_EQ(ClassifyConvFilter(true, facts), ConvFilterSource::kNone)
        << "change " << i;
  }
}

TEST(ConvFilterSourceTest, OtherFiltersAreNoSource) {
  for (const bool diffusion : {false, true}) {
    // A filter computed at run time by an op that is not such a DEQUANTIZE.
    ConvFilterFacts runtime;
    runtime.dims = {4, 1, 3, 2};
    EXPECT_EQ(ClassifyConvFilter(diffusion, runtime), ConvFilterSource::kNone);
    // A constant of another type.
    ConvFilterFacts other =
        FloatConstant(ConvFilterElement::kOther, {4, 1, 3, 2});
    EXPECT_EQ(ClassifyConvFilter(diffusion, other), ConvFilterSource::kNone);
  }
}

constexpr ConvWeightType kStoredTypes[] = {ConvWeightType::kFloat32,
                                           ConvWeightType::kFloat16};

// Under the diffusion policy the kernel and the bias get one type, whatever
// each is stored in.
TEST(ConvWeightTypeTest, DiffusionGivesKernelAndBiasOneType) {
  for (const ConvWeightType stored : kStoredTypes) {
    EXPECT_EQ(DiffusionConvWeightType(/*diffusion_policy=*/true,
                                      /*fp16_conv=*/true, stored),
              ConvWeightType::kFloat16);
    EXPECT_EQ(DiffusionConvWeightType(/*diffusion_policy=*/true,
                                      /*fp16_conv=*/false, stored),
              ConvWeightType::kFloat32);
  }
}

// Under every other policy a weight keeps the type it is stored in, in every
// activation mode and whatever the FP16-convolution switch says.
TEST(ConvWeightTypeTest, OtherPoliciesKeepTheStoredType) {
  for (const char* policy : {static_cast<const char*>(nullptr), "", "all",
                             "safe", "gemma4", "qwen3_5", "compute"}) {
    ASSERT_FALSE(IsDiffusionPartitionPolicy(policy));
    for (const DiffusionActivations activations :
         {DiffusionActivations::kFloat32, DiffusionActivations::kFp16,
          DiffusionActivations::kBf16}) {
      for (const char* fp16_conv_env :
           {static_cast<const char*>(nullptr), "", "0", "1"}) {
        for (const ConvWeightType stored : kStoredTypes) {
          EXPECT_EQ(
              DiffusionConvWeightType(
                  IsDiffusionPartitionPolicy(policy),
                  UseDiffusionFp16Conv(policy, activations, fp16_conv_env),
                  stored),
              stored)
              << (policy != nullptr ? policy : "<unset>");
        }
      }
    }
  }
  // The policy decides, not the switch.
  for (const ConvWeightType stored : kStoredTypes) {
    EXPECT_EQ(DiffusionConvWeightType(/*diffusion_policy=*/false,
                                      /*fp16_conv=*/true, stored),
              stored);
  }
}

// Under the diffusion policy the type follows the activations and the
// switch: FLOAT16 with FP32 or BF16 activations unless the switch is "0",
// FLOAT32 with FP16 activations.
TEST(ConvWeightTypeTest, DiffusionFollowsTheActivationsAndTheSwitch) {
  const auto type = [](DiffusionActivations activations,
                       const char* fp16_conv_env, ConvWeightType stored) {
    return DiffusionConvWeightType(
        IsDiffusionPartitionPolicy("diffusion"),
        UseDiffusionFp16Conv("diffusion", activations, fp16_conv_env), stored);
  };
  for (const ConvWeightType stored : kStoredTypes) {
    for (const DiffusionActivations activations :
         {DiffusionActivations::kFloat32, DiffusionActivations::kBf16}) {
      for (const char* on : {static_cast<const char*>(nullptr), "", "1"}) {
        EXPECT_EQ(type(activations, on, stored), ConvWeightType::kFloat16);
      }
      EXPECT_EQ(type(activations, "0", stored), ConvWeightType::kFloat32);
    }
    for (const char* any : {static_cast<const char*>(nullptr), "", "0", "1"}) {
      EXPECT_EQ(type(DiffusionActivations::kFp16, any, stored),
                ConvWeightType::kFloat32);
    }
  }
}

// A filter whose element [a, b, c, d] holds 1000 a + 100 b + 10 c + d.
std::vector<int32_t> NumberedFilter(int64_t d0, int64_t d1, int64_t d2,
                                    int64_t d3) {
  std::vector<int32_t> filter;
  for (int64_t a = 0; a < d0; ++a) {
    for (int64_t b = 0; b < d1; ++b) {
      for (int64_t c = 0; c < d2; ++c) {
        for (int64_t d = 0; d < d3; ++d) {
          filter.push_back(
              static_cast<int32_t>(1000 * a + 100 * b + 10 * c + d));
        }
      }
    }
  }
  return filter;
}

TEST(ConvFilterLayoutTest, Conv2dFilterToOihw) {
  constexpr int64_t kOut = 3, kH = 2, kW = 4, kIn = 5;
  const std::vector<int32_t> src = NumberedFilter(kOut, kH, kW, kIn);
  std::vector<int32_t> dst(src.size(), -1);
  ConvFilterToOihw(reinterpret_cast<const uint8_t*>(src.data()), kOut, kH, kW,
                   kIn, sizeof(int32_t),
                   reinterpret_cast<uint8_t*>(dst.data()));
  for (int64_t o = 0; o < kOut; ++o) {
    for (int64_t i = 0; i < kIn; ++i) {
      for (int64_t h = 0; h < kH; ++h) {
        for (int64_t w = 0; w < kW; ++w) {
          // dst[o, i, h, w] is src[o, h, w, i].
          EXPECT_EQ(dst[((o * kIn + i) * kH + h) * kW + w],
                    1000 * o + 100 * h + 10 * w + i);
        }
      }
    }
  }
}

TEST(ConvFilterLayoutTest, TransposeConvFilterToIohw) {
  constexpr int64_t kOut = 3, kH = 2, kW = 4, kIn = 5;
  const std::vector<int32_t> src = NumberedFilter(kOut, kH, kW, kIn);
  std::vector<int32_t> dst(src.size(), -1);
  TransposeConvFilterToIohw(reinterpret_cast<const uint8_t*>(src.data()), kOut,
                            kH, kW, kIn, sizeof(int32_t),
                            reinterpret_cast<uint8_t*>(dst.data()));
  for (int64_t i = 0; i < kIn; ++i) {
    for (int64_t o = 0; o < kOut; ++o) {
      for (int64_t h = 0; h < kH; ++h) {
        for (int64_t w = 0; w < kW; ++w) {
          // dst[i, o, h, w] is src[o, h, w, i]: no tap changes place.
          EXPECT_EQ(dst[((i * kOut + o) * kH + h) * kW + w],
                    1000 * o + 100 * h + 10 * w + i);
        }
      }
    }
  }
}

TEST(ConvFilterLayoutTest, DepthwiseFilterToOihw) {
  constexpr int64_t kH = 2, kW = 4, kOut = 6;
  const std::vector<int32_t> src = NumberedFilter(1, kH, kW, kOut);
  std::vector<int32_t> dst(src.size(), -1);
  DepthwiseFilterToOihw(reinterpret_cast<const uint8_t*>(src.data()), kH, kW,
                        kOut, sizeof(int32_t),
                        reinterpret_cast<uint8_t*>(dst.data()));
  for (int64_t o = 0; o < kOut; ++o) {
    for (int64_t h = 0; h < kH; ++h) {
      for (int64_t w = 0; w < kW; ++w) {
        // dst[o, 0, h, w] is src[0, h, w, o].
        EXPECT_EQ(dst[(o * kH + h) * kW + w], 100 * h + 10 * w + o);
      }
    }
  }
}

// Elements of two bytes move whole.
TEST(ConvFilterLayoutTest, TwoByteElementsKeepTheirBytes) {
  constexpr int64_t kOut = 2, kH = 1, kW = 3, kIn = 2;
  std::vector<uint16_t> src;
  for (int64_t n = 0; n < kOut * kH * kW * kIn; ++n) {
    src.push_back(static_cast<uint16_t>(0xA500 + n));
  }
  std::vector<uint16_t> dst(src.size(), 0);
  ConvFilterToOihw(reinterpret_cast<const uint8_t*>(src.data()), kOut, kH, kW,
                   kIn, sizeof(uint16_t),
                   reinterpret_cast<uint8_t*>(dst.data()));
  for (int64_t o = 0; o < kOut; ++o) {
    for (int64_t i = 0; i < kIn; ++i) {
      for (int64_t w = 0; w < kW; ++w) {
        EXPECT_EQ(dst[(o * kIn + i) * kW + w], src[(o * kW + w) * kIn + i]);
      }
    }
  }
}

TEST(ConvFilterLayoutTest, Int8FilterDequantizesPerOutputChannel) {
  constexpr int64_t kOut = 3, kH = 2, kW = 2, kIn = 2;
  std::vector<int8_t> src;
  for (int64_t n = 0; n < kOut * kH * kW * kIn; ++n) {
    // Every value of the type's range ends, and the values between.
    src.push_back(static_cast<int8_t>(-128 + 11 * n));
  }
  src[1] = 127;
  const std::vector<float> scales = {0.03125f, 0.0f, 1.7f};
  std::vector<float> dst(src.size(), -1.0f);
  DequantizeInt8ConvFilterToOihw(src.data(), kOut, kH, kW, kIn, scales.data(),
                                 dst.data());
  for (int64_t o = 0; o < kOut; ++o) {
    for (int64_t i = 0; i < kIn; ++i) {
      for (int64_t h = 0; h < kH; ++h) {
        for (int64_t w = 0; w < kW; ++w) {
          const float expected =
              scales[o] *
              static_cast<float>(src[((o * kH + h) * kW + w) * kIn + i]);
          EXPECT_EQ(dst[((o * kIn + i) * kH + h) * kW + w], expected);
        }
      }
    }
  }
}

// The bits of `value`.
uint32_t BitsOf(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

TEST(WidenHalfTest, EveryHalfWidensToItsValue) {
  const std::vector<uint16_t> halves = {
      0x0000,  // 0
      0x8000,  // -0
      0x3C00,  // 1
      0xC000,  // -2
      0x3555,  // about 1/3
      0x7BFF,  // 65504, the largest
      0xFBFF,  // -65504
      0x0400,  // 2^-14, the smallest normal
      0x0001,  // 2^-24, the smallest subnormal
      0x03FF,  // the largest subnormal
      0x8200,  // a negative subnormal
      0x7C00,  // infinity
      0xFC00,  // -infinity
  };
  std::vector<float> floats(halves.size(), -1.0f);
  WidenHalfBitsToFloat32(halves.data(), halves.size(), floats.data());
  EXPECT_EQ(BitsOf(floats[0]), 0x00000000u);
  EXPECT_EQ(BitsOf(floats[1]), 0x80000000u);
  EXPECT_EQ(floats[2], 1.0f);
  EXPECT_EQ(floats[3], -2.0f);
  EXPECT_EQ(floats[4], 0x1.554p-2f);
  EXPECT_EQ(floats[5], 65504.0f);
  EXPECT_EQ(floats[6], -65504.0f);
  EXPECT_EQ(floats[7], 0x1p-14f);
  EXPECT_EQ(floats[8], 0x1p-24f);
  EXPECT_EQ(floats[9], 0x1.ff8p-15f);
  EXPECT_EQ(floats[10], -0x1p-15f);
  EXPECT_EQ(floats[11], std::numeric_limits<float>::infinity());
  EXPECT_EQ(floats[12], -std::numeric_limits<float>::infinity());
}

TEST(WidenHalfTest, NaNStaysNaN) {
  const uint16_t half = 0x7E00;
  float value = 0.0f;
  WidenHalfBitsToFloat32(&half, 1, &value);
  EXPECT_TRUE(std::isnan(value));
}

// Every FLOAT16 that is a number widens to the FLOAT32 that narrows back to
// it.
TEST(WidenHalfTest, WideningIsExactForEveryNumber) {
  std::vector<uint16_t> halves;
  for (uint32_t bits = 0; bits < 0x10000u; ++bits) {
    if ((bits & 0x7C00u) != 0x7C00u) {
      halves.push_back(static_cast<uint16_t>(bits));
    }
  }
  std::vector<float> floats(halves.size());
  WidenHalfBitsToFloat32(halves.data(), halves.size(), floats.data());
  for (size_t i = 0; i < halves.size(); ++i) {
    ASSERT_EQ(FloatToHalfBits(floats[i]), halves[i]) << halves[i];
  }
}

DiffusionTransposeConvFacts TransposeConvFacts() {
  DiffusionTransposeConvFacts facts;
  // [1, 1, 20, 16] by [8, 1, 6, 16] with stride (1, 3).
  facts.input = Runtime({1, 1, 20, 16});
  facts.output = Runtime({1, 1, 63, 8});
  facts.filter_source = ConvFilterSource::kFloat16Dequantize;
  facts.filter_dims = {8, 1, 6, 16};
  facts.output_shape_constant_int32 = true;
  facts.output_shape = {1, 1, 63, 8};
  facts.options_read = true;
  facts.padding = ConvPadding::kValid;
  facts.stride_h = 1;
  facts.stride_w = 3;
  facts.has_bias = true;
  facts.bias_constant_float32 = true;
  facts.bias_elements = 8;
  return facts;
}

TEST(DiffusionTransposeConvTest, TheWholeDeconvolutionIsTaken) {
  const auto plan = PlanDiffusionTransposeConv(true, TransposeConvFacts());
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->in_channels, 16);
  EXPECT_EQ(plan->out_channels, 8);
  EXPECT_EQ(plan->kernel_h, 1);
  EXPECT_EQ(plan->kernel_w, 6);
  EXPECT_EQ(plan->stride_h, 1);
  EXPECT_EQ(plan->stride_w, 3);
}

TEST(DiffusionTransposeConvTest, AFloatConstantFilterAndNoBiasAreTaken) {
  DiffusionTransposeConvFacts facts = TransposeConvFacts();
  facts.filter_source = ConvFilterSource::kFloatConstant;
  facts.has_bias = false;
  facts.bias_constant_float32 = false;
  facts.bias_elements = 0;
  EXPECT_TRUE(PlanDiffusionTransposeConv(true, facts).has_value());
}

TEST(DiffusionTransposeConvTest, BothSpatialAxesGrow) {
  DiffusionTransposeConvFacts facts = TransposeConvFacts();
  facts.input = Runtime({2, 5, 7, 16});
  facts.filter_dims = {8, 3, 4, 16};
  facts.stride_h = 2;
  facts.stride_w = 3;
  // (5 - 1) * 2 + 3 = 11, (7 - 1) * 3 + 4 = 22.
  facts.output = Runtime({2, 11, 22, 8});
  facts.output_shape = {2, 11, 22, 8};
  EXPECT_TRUE(PlanDiffusionTransposeConv(true, facts).has_value());
}

// The size of the deconvolution is compared without a product that
// overflows.
TEST(DiffusionTransposeConvTest, ASizeThatOverflowsIsNotTheOutput) {
  DiffusionTransposeConvFacts facts = TransposeConvFacts();
  // (2^62 + 1 - 1) * 4 + 5 is 5 in 64 bits.
  facts.input = Runtime({1, (int64_t{1} << 62) + 1, 1, 16});
  facts.filter_dims = {8, 5, 1, 16};
  facts.stride_h = 4;
  facts.stride_w = 1;
  facts.output = Runtime({1, 5, 1, 8});
  facts.output_shape = {1, 5, 1, 8};
  EXPECT_FALSE(PlanDiffusionTransposeConv(true, facts).has_value());
}

TEST(DiffusionTransposeConvTest, DeclinedOutsideTheRule) {
  const DiffusionTransposeConvFacts base = TransposeConvFacts();
  ASSERT_TRUE(PlanDiffusionTransposeConv(true, base).has_value());
  EXPECT_FALSE(PlanDiffusionTransposeConv(false, base).has_value());

  const std::vector<std::function<void(DiffusionTransposeConvFacts&)>> changes =
      {
          // A filter that is no source, or an INT8 one.
          [](DiffusionTransposeConvFacts& f) {
            f.filter_source = ConvFilterSource::kNone;
          },
          [](DiffusionTransposeConvFacts& f) {
            f.filter_source = ConvFilterSource::kInt8PerChannelConstant;
          },
          [](DiffusionTransposeConvFacts& f) { f.filter_dims = {8, 6, 16}; },
          [](DiffusionTransposeConvFacts& f) { f.filter_dims = {8, 1, 0, 16}; },
          // Filter channels that are not the input's, or the output's.
          [](DiffusionTransposeConvFacts& f) { f.filter_dims = {8, 1, 6, 4}; },
          [](DiffusionTransposeConvFacts& f) { f.filter_dims = {4, 1, 6, 16}; },
          [](DiffusionTransposeConvFacts& f) { f.options_read = false; },
          // SAME padding, which crops the deconvolution.
          [](DiffusionTransposeConvFacts& f) {
            f.padding = ConvPadding::kSame;
          },
          [](DiffusionTransposeConvFacts& f) {
            f.padding = ConvPadding::kOther;
          },
          [](DiffusionTransposeConvFacts& f) { f.has_fused_activation = true; },
          [](DiffusionTransposeConvFacts& f) { f.stride_w = 0; },
          [](DiffusionTransposeConvFacts& f) { f.stride_h = 0; },
          // An output that is not the whole deconvolution.
          [](DiffusionTransposeConvFacts& f) {
            f.output.dims = {1, 1, 60, 8};
            f.output_shape = {1, 1, 60, 8};
          },
          [](DiffusionTransposeConvFacts& f) {
            f.output.dims = {2, 1, 63, 8};
            f.output_shape = {2, 1, 63, 8};
          },
          // An output shape operand that is not a constant, or says otherwise.
          [](DiffusionTransposeConvFacts& f) {
            f.output_shape_constant_int32 = false;
          },
          [](DiffusionTransposeConvFacts& f) {
            f.output_shape = {1, 1, 60, 8};
          },
          [](DiffusionTransposeConvFacts& f) { f.output_shape = {1, 63, 8}; },
          // A bias that is not a FLOAT32 constant of the output channels.
          [](DiffusionTransposeConvFacts& f) {
            f.bias_constant_float32 = false;
          },
          [](DiffusionTransposeConvFacts& f) { f.bias_elements = 1; },
          // Tensors that are not NHWC, and a constant input.
          [](DiffusionTransposeConvFacts& f) { f.input.dims = {1, 20, 16}; },
          [](DiffusionTransposeConvFacts& f) { f.output.dims = {1, 63, 8}; },
          [](DiffusionTransposeConvFacts& f) { f.input.runtime = false; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    DiffusionTransposeConvFacts facts = base;
    changes[i](facts);
    EXPECT_FALSE(PlanDiffusionTransposeConv(true, facts).has_value())
        << "change " << i;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(base.input)) {
    DiffusionTransposeConvFacts facts = base;
    facts.input = bad;
    EXPECT_FALSE(PlanDiffusionTransposeConv(true, facts).has_value());
    facts = base;
    facts.output = bad;
    EXPECT_FALSE(PlanDiffusionTransposeConv(true, facts).has_value());
  }
}

DiffusionDepthwiseConvFacts DepthwiseConvFacts() {
  DiffusionDepthwiseConvFacts facts;
  // One channel [1, 1, 200, 1] into 5 by a [1, 1, 10, 5] filter, stride 3.
  facts.input = Runtime({1, 1, 200, 1});
  facts.output = Runtime({1, 1, 64, 5});
  facts.filter_source = ConvFilterSource::kFloat16Dequantize;
  facts.filter_dims = {1, 1, 10, 5};
  facts.options_read = true;
  facts.padding = ConvPadding::kValid;
  facts.stride_h = 1;
  facts.stride_w = 3;
  facts.dilation_h = 1;
  facts.dilation_w = 1;
  facts.depth_multiplier = 5;
  facts.activation_supported = true;
  facts.has_bias = true;
  facts.bias_constant_float32 = true;
  facts.bias_elements = 5;
  return facts;
}

TEST(DiffusionDepthwiseConvTest, OneChannelIntoSeveralIsTaken) {
  const auto plan = PlanDiffusionDepthwiseConv(true, DepthwiseConvFacts());
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->out_channels, 5);
  EXPECT_EQ(plan->kernel_h, 1);
  EXPECT_EQ(plan->kernel_w, 10);
}

TEST(DiffusionDepthwiseConvTest, SamePaddingDilationAndNoBiasAreTaken) {
  DiffusionDepthwiseConvFacts facts = DepthwiseConvFacts();
  facts.filter_source = ConvFilterSource::kFloatConstant;
  facts.padding = ConvPadding::kSame;
  // SAME: ceil(200 / 3).
  facts.output = Runtime({1, 1, 67, 5});
  facts.dilation_w = 3;
  facts.has_bias = false;
  EXPECT_TRUE(PlanDiffusionDepthwiseConv(true, facts).has_value());

  // VALID with a dilation: taps span (10 - 1) * 3 + 1 = 28.
  facts.padding = ConvPadding::kValid;
  facts.output = Runtime({1, 1, (200 - 28) / 3 + 1, 5});
  EXPECT_TRUE(PlanDiffusionDepthwiseConv(true, facts).has_value());
}

// The size of the output is computed without a sum or a product that
// overflows.
TEST(DiffusionDepthwiseConvTest, SizesNearTheLargestAreComputedExactly) {
  const int64_t max = std::numeric_limits<int64_t>::max();
  DiffusionDepthwiseConvFacts facts = DepthwiseConvFacts();
  facts.has_bias = false;
  // SAME over the longest axis: ceil(max / 2).
  facts.padding = ConvPadding::kSame;
  facts.stride_w = 2;
  facts.input = Runtime({1, 1, max, 1});
  facts.output = Runtime({1, 1, (max - 1) / 2 + 1, 5});
  EXPECT_TRUE(PlanDiffusionDepthwiseConv(true, facts).has_value());
  facts.output = Runtime({1, 1, (max - 1) / 2, 5});
  EXPECT_FALSE(PlanDiffusionDepthwiseConv(true, facts).has_value());

  // VALID with 2^40 taps 2^31 - 1 apart, which span more than any axis: in
  // 64 bits the span is 2 - 2^40 - 2^31, and the output would have a size.
  facts = DepthwiseConvFacts();
  facts.has_bias = false;
  facts.filter_dims = {1, 1, int64_t{1} << 40, 5};
  facts.dilation_w = std::numeric_limits<int32_t>::max();
  facts.output = Runtime(
      {1, 1, (200 + (int64_t{1} << 40) + (int64_t{1} << 31) - 2) / 3 + 1, 5});
  EXPECT_FALSE(PlanDiffusionDepthwiseConv(true, facts).has_value());
}

TEST(DiffusionDepthwiseConvTest, DeclinedOutsideTheRule) {
  const DiffusionDepthwiseConvFacts base = DepthwiseConvFacts();
  ASSERT_TRUE(PlanDiffusionDepthwiseConv(true, base).has_value());
  EXPECT_FALSE(PlanDiffusionDepthwiseConv(false, base).has_value());

  const std::vector<std::function<void(DiffusionDepthwiseConvFacts&)>> changes =
      {
          // A filter that is no source, or an INT8 one.
          [](DiffusionDepthwiseConvFacts& f) {
            f.filter_source = ConvFilterSource::kNone;
          },
          [](DiffusionDepthwiseConvFacts& f) {
            f.filter_source = ConvFilterSource::kInt8PerChannelConstant;
          },
          [](DiffusionDepthwiseConvFacts& f) { f.filter_dims = {1, 10, 5}; },
          [](DiffusionDepthwiseConvFacts& f) { f.filter_dims = {2, 1, 10, 5}; },
          // Several input channels: a grouped convolution.
          [](DiffusionDepthwiseConvFacts& f) {
            f.input.dims = {1, 1, 200, 2};
            f.filter_dims = {1, 1, 10, 10};
            f.output.dims = {1, 1, 64, 10};
            f.bias_elements = 10;
          },
          // A depth multiplier that is not the output channels.
          [](DiffusionDepthwiseConvFacts& f) { f.depth_multiplier = 1; },
          [](DiffusionDepthwiseConvFacts& f) { f.options_read = false; },
          [](DiffusionDepthwiseConvFacts& f) {
            f.padding = ConvPadding::kOther;
          },
          [](DiffusionDepthwiseConvFacts& f) {
            f.activation_supported = false;
          },
          [](DiffusionDepthwiseConvFacts& f) { f.stride_w = 0; },
          [](DiffusionDepthwiseConvFacts& f) { f.stride_h = 0; },
          [](DiffusionDepthwiseConvFacts& f) { f.dilation_w = 0; },
          [](DiffusionDepthwiseConvFacts& f) { f.dilation_h = 0; },
          // An output of another shape.
          [](DiffusionDepthwiseConvFacts& f) { f.output.dims = {1, 1, 67, 5}; },
          [](DiffusionDepthwiseConvFacts& f) { f.output.dims = {1, 1, 64, 1}; },
          [](DiffusionDepthwiseConvFacts& f) { f.output.dims = {2, 1, 64, 5}; },
          // An input shorter than the taps.
          [](DiffusionDepthwiseConvFacts& f) {
            f.input.dims = {1, 1, 8, 1};
            f.output.dims = {1, 1, 1, 5};
          },
          // A bias that is not a FLOAT32 constant of the output channels.
          [](DiffusionDepthwiseConvFacts& f) {
            f.bias_constant_float32 = false;
          },
          [](DiffusionDepthwiseConvFacts& f) { f.bias_elements = 1; },
          // Tensors that are not NHWC, and a constant input.
          [](DiffusionDepthwiseConvFacts& f) { f.input.dims = {1, 200, 1}; },
          [](DiffusionDepthwiseConvFacts& f) { f.input.runtime = false; },
  };
  for (size_t i = 0; i < changes.size(); ++i) {
    DiffusionDepthwiseConvFacts facts = base;
    changes[i](facts);
    EXPECT_FALSE(PlanDiffusionDepthwiseConv(true, facts).has_value())
        << "change " << i;
  }
  for (const DiffusionOpTensor& bad : NotStaticFloat32(base.input)) {
    DiffusionDepthwiseConvFacts facts = base;
    facts.input = bad;
    EXPECT_FALSE(PlanDiffusionDepthwiseConv(true, facts).has_value());
    facts = base;
    facts.output = bad;
    EXPECT_FALSE(PlanDiffusionDepthwiseConv(true, facts).has_value());
  }
}

}  // namespace
}  // namespace litert::nvidia
