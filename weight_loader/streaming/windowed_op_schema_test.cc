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

#include "weight_loader/streaming/windowed_op_schema.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"

namespace weight_loader::streaming {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

// A FlexBuffer map written by `fill`.
std::vector<uint8_t> Attributes(
    const std::function<void(flexbuffers::Builder&)>& fill) {
  flexbuffers::Builder builder;
  builder.Map([&]() { fill(builder); });
  builder.Finish();
  return builder.GetBuffer();
}

LiteRtStatus ParseRouter(const std::vector<uint8_t>& attrs,
                         WindowedRouterParams* params,
                         std::string* error = nullptr) {
  std::string local;
  return ParseWindowedRouterSelect(attrs.data(), attrs.size(), params,
                                   error == nullptr ? &local : error);
}

LiteRtStatus ParseMoe(const std::vector<uint8_t>& attrs,
                      WindowedMoeParams* params, std::string* error = nullptr) {
  std::string local;
  return ParseWindowedMoe(attrs.data(), attrs.size(), params,
                          error == nullptr ? &local : error);
}

// The required attributes of odml.windowed_moe.
struct Required {
  int64_t experts = 64;
  int64_t window = 4;
  int64_t latent = 32;
  int64_t ffw = 64;
  int64_t stride = 4096;
};

void WriteRequired(flexbuffers::Builder& b, const Required& required) {
  b.Int("num_experts", required.experts);
  b.Int("window_size", required.window);
  b.Int("latent_dim", required.latent);
  b.Int("expert_ffw_dim", required.ffw);
  b.Int("record_stride", required.stride);
}

// E = 64, K = 4, L = 32, F = 64, one 4096-byte record per expert.
void RequiredMoe(flexbuffers::Builder& b) { WriteRequired(b, Required()); }

TEST(WindowedOpSchemaTest, OpNames) {
  EXPECT_STREQ(kWindowedRouterSelectOp, "odml.windowed_router_select");
  EXPECT_STREQ(kWindowedMoeOp, "odml.windowed_moe");
}

TEST(WindowedOpSchemaTest, ParsesBothOps) {
  WindowedRouterParams router;
  std::string error;
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 1024);
                          b.Int("window_size", 8);
                          b.String("combine", "softmax");
                          b.Vector("initial_window_ids", [&]() {
                            for (int id : {7, 0, 1, 2, 3, 4, 5, 6}) b.Int(id);
                          });
                          b.Int("lookahead_distance", 3);
                          b.Int("max_active_experts", 2);
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(router.num_experts, 1024);
  EXPECT_EQ(router.window_size, 8);
  EXPECT_EQ(router.rows, 1);
  EXPECT_EQ(router.combine, WindowedRouterParams::kSoftmax);
  EXPECT_THAT(router.initial_window_ids, ElementsAre(7, 0, 1, 2, 3, 4, 5, 6));
  EXPECT_EQ(router.lookahead_distance, 3);
  EXPECT_EQ(router.max_active_experts, 2);

  WindowedMoeParams moe;
  ASSERT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       b.Int("num_experts", 1024);
                       b.Int("window_size", 8);
                       b.Int("latent_dim", 64);
                       b.Int("expert_ffw_dim", 128);
                       b.Int("weight_bits", 4);
                       b.Float("weight_zero_point_offset", 7.5f);
                       b.Int("record_stride", 32768);
                       b.Int("record_alignment", 16384);
                       b.Int("gate_scale_offset", 0);
                       b.Int("down_scale_offset", 256);
                       b.Int("gate_packed_offset", 4096);
                       b.Int("down_packed_offset", 8192);
                       b.String("activation", "silu");
                       b.String("activation_quant", "dynamic_int8");
                     }),
                     &moe, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe.layout.num_experts, 1024);
  EXPECT_EQ(moe.window_size, 8);
  EXPECT_EQ(moe.rows, 1);
  EXPECT_EQ(moe.layout.latent_dim, 64);
  EXPECT_EQ(moe.layout.ffw_dim, 128);
  EXPECT_EQ(moe.layout.weight_bits, 4);
  EXPECT_EQ(moe.layout.weight_zero_point_offset, 7.5f);
  EXPECT_EQ(moe.layout.record_stride, 32768);
  EXPECT_EQ(moe.layout.record_alignment, 16384);
  EXPECT_EQ(moe.layout.gate_scale_offset, 0);
  EXPECT_EQ(moe.layout.down_scale_offset, 256);
  EXPECT_EQ(moe.layout.gate_packed_offset, 4096);
  EXPECT_EQ(moe.layout.down_packed_offset, 8192);
  EXPECT_EQ(moe.activation_quant, WindowedMoeParams::kDynamicInt8);
}

TEST(WindowedOpSchemaTest, DefaultsMatchTheContract) {
  WindowedRouterParams router;
  std::string error;
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(router.combine, WindowedRouterParams::kSqrtSoftmax);
  EXPECT_THAT(router.initial_window_ids, ElementsAre(0, 1, 2, 3));
  EXPECT_EQ(router.lookahead_distance, 0);
  EXPECT_EQ(router.max_active_experts, 0);
  EXPECT_EQ(router.rows, 1);

  // 2-bit weights by default, with zero point 1.5, 4096-byte alignment, the
  // canonical field order, SiLU and float activations.
  WindowedMoeParams moe;
  ASSERT_EQ(ParseMoe(Attributes(RequiredMoe), &moe, &error), kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe.layout.weight_bits, 2);
  EXPECT_EQ(moe.layout.weight_zero_point_offset, 1.5f);
  EXPECT_EQ(moe.layout.record_alignment, 4096);
  EXPECT_EQ(moe.layout.gate_packed_offset, 0);
  EXPECT_EQ(moe.layout.down_packed_offset, 512);
  EXPECT_EQ(moe.layout.gate_scale_offset, 1024);
  EXPECT_EQ(moe.layout.down_scale_offset, 1152);
  EXPECT_EQ(moe.activation_quant, WindowedMoeParams::kNone);
  EXPECT_EQ(moe.rows, 1);
  const ExpertRecordLayout canonical =
      ExpertRecordLayout::Canonical(64, 64, 32, 2, 1.5f);
  EXPECT_EQ(moe.layout.record_stride, canonical.record_stride);

  // 4-bit weights default to zero point 8.
  ASSERT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Int("weight_bits", 4);
                     }),
                     &moe, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe.layout.weight_bits, 4);
  EXPECT_EQ(moe.layout.weight_zero_point_offset, 8.0f);
  EXPECT_EQ(moe.layout.down_packed_offset, 1024);

  // A zero point that the model gives wins over the default of its bits.
  ASSERT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Float("weight_zero_point_offset", 2.0f);
                     }),
                     &moe, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe.layout.weight_zero_point_offset, 2.0f);
  // ... also as an integer.
  ASSERT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Int("weight_zero_point_offset", 2);
                     }),
                     &moe, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe.layout.weight_zero_point_offset, 2.0f);

  // An offset that the model gives moves only that field.
  ASSERT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Int("down_scale_offset", 2048);
                     }),
                     &moe, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe.layout.gate_packed_offset, 0);
  EXPECT_EQ(moe.layout.down_packed_offset, 512);
  EXPECT_EQ(moe.layout.gate_scale_offset, 1024);
  EXPECT_EQ(moe.layout.down_scale_offset, 2048);
}

TEST(WindowedOpSchemaTest, AcceptsAnyWindowBelowExperts) {
  struct Case {
    int64_t experts;
    int64_t window;
  };
  const Case cases[] = {
      {2, 1},
      {3, 2},
      {64, 4},
      {64, 63},
      {65, 64},
      {257, 256},
      {1024, 256},
      {1024, 1023},
      {65536, 256},
      {65537, 300},
      {100000, 256},
      {100000, 99999},
      {std::numeric_limits<int32_t>::max(), 1},
      {std::numeric_limits<int32_t>::max(), 100000},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(testing::Message() << "E=" << c.experts << " K=" << c.window);
    std::string error;
    WindowedRouterParams router;
    ASSERT_EQ(ParseRouter(Attributes([&](flexbuffers::Builder& b) {
                            b.Int("num_experts", c.experts);
                            b.Int("window_size", c.window);
                          }),
                          &router, &error),
              kLiteRtStatusOk)
        << error;
    EXPECT_EQ(router.num_experts, c.experts);
    EXPECT_EQ(router.window_size, c.window);
    ASSERT_EQ(router.initial_window_ids.size(), c.window);
    EXPECT_EQ(router.initial_window_ids.front(), 0);
    EXPECT_EQ(router.initial_window_ids.back(), c.window - 1);

    WindowedMoeParams moe;
    ASSERT_EQ(ParseMoe(Attributes([&](flexbuffers::Builder& b) {
                         Required required;
                         required.experts = c.experts;
                         required.window = c.window;
                         WriteRequired(b, required);
                       }),
                       &moe, &error),
              kLiteRtStatusOk)
        << error;
    EXPECT_EQ(moe.layout.num_experts, c.experts);
    EXPECT_EQ(moe.window_size, c.window);
  }
}

TEST(WindowedOpSchemaTest, RejectsWindowNotBelowExperts) {
  struct Case {
    int64_t experts;
    int64_t window;
  };
  const Case cases[] = {
      {1, 1},
      {4, 4},
      {4, 5},
      {64, 64},
      {256, 256},
      {256, 1000},
      {64, 0},
      {64, -1},
      {0, 0},
      {-8, 2},
      {0, 1},
      {int64_t{1} << 31, 4},
      {int64_t{1} << 40, 4},
      {100, int64_t{1} << 31},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(testing::Message() << "E=" << c.experts << " K=" << c.window);
    std::string error;
    WindowedRouterParams router;
    EXPECT_EQ(ParseRouter(Attributes([&](flexbuffers::Builder& b) {
                            b.Int("num_experts", c.experts);
                            b.Int("window_size", c.window);
                          }),
                          &router, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_THAT(error, HasSubstr("odml.windowed_router_select"));
    WindowedMoeParams moe;
    EXPECT_EQ(ParseMoe(Attributes([&](flexbuffers::Builder& b) {
                         Required required;
                         required.experts = c.experts;
                         required.window = c.window;
                         WriteRequired(b, required);
                       }),
                       &moe, &error),
              kLiteRtStatusErrorInvalidArgument);
    EXPECT_THAT(error, HasSubstr("odml.windowed_moe"));
  }
  std::string error;
  WindowedRouterParams router;
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 8);
                          b.Int("window_size", 8);
                        }),
                        &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("must be below num_experts"));
}

TEST(WindowedOpSchemaTest, RequiredAttributesAreRequired) {
  WindowedRouterParams router;
  std::string error;
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("window_size", 4);
                        }),
                        &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("num_experts"));
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                        }),
                        &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("window_size"));

  for (const char* missing : {"num_experts", "window_size", "latent_dim",
                              "expert_ffw_dim", "record_stride"}) {
    WindowedMoeParams moe;
    EXPECT_EQ(ParseMoe(Attributes([&](flexbuffers::Builder& b) {
                         for (const char* key :
                              {"num_experts", "window_size", "latent_dim",
                               "expert_ffw_dim", "record_stride"}) {
                           if (std::string(key) != missing) {
                             b.Int(key, std::string(key) == "window_size" ? 4
                                        : std::string(key) == "record_stride"
                                            ? 4096
                                            : 64);
                           }
                         }
                       }),
                       &moe, &error),
              kLiteRtStatusErrorInvalidArgument)
        << missing;
    EXPECT_THAT(error, HasSubstr(missing));
  }
}

TEST(WindowedOpSchemaTest, RejectsMalformedBuffers) {
  WindowedRouterParams router;
  WindowedMoeParams moe;
  std::string error;
  // No attributes at all.
  EXPECT_EQ(ParseWindowedRouterSelect(nullptr, 0, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseWindowedMoe(nullptr, 0, &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  const uint8_t one = 0;
  EXPECT_EQ(ParseWindowedRouterSelect(&one, 0, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  // Bytes that are not a FlexBuffer.
  const std::vector<uint8_t> garbage = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
  EXPECT_EQ(ParseRouter(garbage, &router), kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseMoe(garbage, &moe), kLiteRtStatusErrorInvalidArgument);
  // A valid FlexBuffer cut short.
  std::vector<uint8_t> truncated = Attributes(RequiredMoe);
  truncated.resize(truncated.size() / 2);
  EXPECT_EQ(ParseMoe(truncated, &moe), kLiteRtStatusErrorInvalidArgument);
  // A FlexBuffer whose root is not a map.
  flexbuffers::Builder vector_root;
  vector_root.Vector([&]() { vector_root.Int(64); });
  vector_root.Finish();
  EXPECT_EQ(ParseRouter(vector_root.GetBuffer(), &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("map"));
  flexbuffers::Builder int_root;
  int_root.Int(64);
  int_root.Finish();
  EXPECT_EQ(ParseMoe(int_root.GetBuffer(), &moe),
            kLiteRtStatusErrorInvalidArgument);
  // An empty map.
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder&) {}), &router),
            kLiteRtStatusErrorInvalidArgument);
  // Null output.
  const std::vector<uint8_t> valid = Attributes(RequiredMoe);
  EXPECT_EQ(ParseWindowedMoe(valid.data(), valid.size(), nullptr, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      ParseWindowedRouterSelect(valid.data(), valid.size(), nullptr, &error),
      kLiteRtStatusErrorInvalidArgument);
  // A null error string is allowed.
  EXPECT_EQ(ParseWindowedMoe(valid.data(), valid.size(), &moe, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(ParseWindowedMoe(garbage.data(), garbage.size(), &moe, nullptr),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(WindowedOpSchemaTest, RejectsWrongAttributeTypes) {
  WindowedRouterParams router;
  std::string error;
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.String("num_experts", "64");
                          b.Int("window_size", 4);
                        }),
                        &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("must be an integer"));
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Float("num_experts", 64.5f);
                          b.Int("window_size", 4);
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Bool("window_size", true);
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.Int("combine", 1);
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.String("combine", "top1");
                        }),
                        &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("top1"));
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.Int("lookahead_distance", -1);
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  // max_active_experts is at most K.
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.Int("max_active_experts", 5);
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.Int("max_active_experts", 4);
                        }),
                        &router),
            kLiteRtStatusOk);
  // A number that an exporter wrote as a float is an integer if it is whole.
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Float("num_experts", 64.0f);
                          b.Double("window_size", 4.0);
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(router.num_experts, 64);
  EXPECT_EQ(router.window_size, 4);
  // Unsigned integers are integers.
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.UInt("num_experts", 64);
                          b.UInt("window_size", 4);
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.UInt("num_experts", ~uint64_t{0});
                          b.UInt("window_size", 4);
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  // Keys that the parser does not know are ignored.
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.String("some_future_attribute", "x");
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;

  WindowedMoeParams moe;
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.String("weight_zero_point_offset", "1.5");
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Double("weight_zero_point_offset",
                                std::numeric_limits<double>::infinity());
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Double("weight_zero_point_offset", 1e300);
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
  for (const int bits : {0, 1, 3, 8}) {
    EXPECT_EQ(ParseMoe(Attributes([&](flexbuffers::Builder& b) {
                         RequiredMoe(b);
                         b.Int("weight_bits", bits);
                       }),
                       &moe, &error),
              kLiteRtStatusErrorInvalidArgument)
        << bits;
    EXPECT_THAT(error, HasSubstr("weight_bits"));
  }
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.String("activation", "relu");
                     }),
                     &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("relu"));
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.String("activation_quant", "static_int8");
                     }),
                     &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("static_int8"));
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       Required required;
                       required.latent = 0;
                       WriteRequired(b, required);
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Int("gate_packed_offset", -1);
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(WindowedOpSchemaTest, InitialWindowIds) {
  const auto with_ids = [](std::vector<int64_t> ids) {
    return Attributes([ids](flexbuffers::Builder& b) {
      b.Int("num_experts", 16);
      b.Int("window_size", 4);
      b.Vector("initial_window_ids", [&]() {
        for (const int64_t id : ids) b.Int(id);
      });
    });
  };
  WindowedRouterParams router;
  std::string error;
  ASSERT_EQ(ParseRouter(with_ids({3, 0, 1, 2}), &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_THAT(router.initial_window_ids, ElementsAre(3, 0, 1, 2));
  ASSERT_EQ(ParseRouter(with_ids({15, 9, 0, 4}), &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_THAT(router.initial_window_ids, ElementsAre(15, 9, 0, 4));

  // Wrong count.
  EXPECT_EQ(ParseRouter(with_ids({0, 1, 2}), &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("window_size"));
  EXPECT_EQ(ParseRouter(with_ids({0, 1, 2, 3, 4}), &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(with_ids({}), &router),
            kLiteRtStatusErrorInvalidArgument);
  // Out of [0, E).
  EXPECT_EQ(ParseRouter(with_ids({0, 1, 2, 16}), &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("[0, num_experts)"));
  EXPECT_EQ(ParseRouter(with_ids({0, -1, 2, 3}), &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(with_ids({0, 1, 2, int64_t{1} << 40}), &router),
            kLiteRtStatusErrorInvalidArgument);
  // Not distinct.
  EXPECT_EQ(ParseRouter(with_ids({0, 1, 2, 1}), &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("distinct"));
  // Not a vector of integers.
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 16);
                          b.Int("window_size", 4);
                          b.Int("initial_window_ids", 3);
                        }),
                        &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("vector of integers"));
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 16);
                          b.Int("window_size", 4);
                          b.String("initial_window_ids", "0123");
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 16);
                          b.Int("window_size", 4);
                          b.Vector("initial_window_ids", [&]() {
                            b.Int(0);
                            b.String("one");
                            b.Int(2);
                            b.Int(3);
                          });
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 16);
                          b.Int("window_size", 4);
                          b.Map("initial_window_ids", [&]() { b.Int("a", 0); });
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  // Typed and fixed-size typed vectors are vectors too.
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 16);
                          b.Int("window_size", 4);
                          b.TypedVector("initial_window_ids", [&]() {
                            for (int id : {5, 6, 7, 8}) b.Int(id);
                          });
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_THAT(router.initial_window_ids, ElementsAre(5, 6, 7, 8));
  const int32_t fixed[] = {9, 8, 7, 6};
  ASSERT_EQ(ParseRouter(Attributes([&](flexbuffers::Builder& b) {
                          b.Int("num_experts", 16);
                          b.Int("window_size", 4);
                          b.Key("initial_window_ids");
                          b.FixedTypedVector(fixed, 4);
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_THAT(router.initial_window_ids, ElementsAre(9, 8, 7, 6));
  // A large window with its own order.
  ASSERT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 100000);
                          b.Int("window_size", 256);
                          b.Vector("initial_window_ids", [&]() {
                            b.Int(255);
                            for (int id = 0; id < 255; ++id) b.Int(id);
                          });
                        }),
                        &router, &error),
            kLiteRtStatusOk)
      << error;
  ASSERT_EQ(router.initial_window_ids.size(), 256);
  EXPECT_EQ(router.initial_window_ids[0], 255);
  EXPECT_EQ(router.initial_window_ids[1], 0);
  EXPECT_EQ(router.initial_window_ids[255], 254);
}

TEST(WindowedOpSchemaTest, RecordAlignment) {
  WindowedMoeParams moe;
  std::string error;
  for (const int alignment : {4096, 8192, 16384, 65536}) {
    ASSERT_EQ(ParseMoe(Attributes([&](flexbuffers::Builder& b) {
                         Required required;
                         required.stride = 2 * alignment;
                         WriteRequired(b, required);
                         b.Int("record_alignment", alignment);
                       }),
                       &moe, &error),
              kLiteRtStatusOk)
        << alignment << ": " << error;
    EXPECT_EQ(moe.layout.record_alignment, alignment);
    EXPECT_EQ(moe.layout.record_stride, 2 * alignment);
  }
  for (const int alignment : {512, 2048, 6144, 12288, 20480}) {
    EXPECT_EQ(ParseMoe(Attributes([&](flexbuffers::Builder& b) {
                         Required required;
                         required.stride = 8 * alignment;
                         WriteRequired(b, required);
                         b.Int("record_alignment", alignment);
                       }),
                       &moe, &error),
              kLiteRtStatusErrorInvalidArgument)
        << alignment;
    EXPECT_THAT(error, HasSubstr("record_alignment"));
  }
  // A stride that is not a multiple of the alignment.
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       Required required;
                       required.stride = 16384 + 4096;
                       WriteRequired(b, required);
                       b.Int("record_alignment", 16384);
                     }),
                     &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("record_stride"));
  // A record too small for its fields.
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       Required required;
                       required.latent = 256;
                       required.ffw = 256;
                       WriteRequired(b, required);
                     }),
                     &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("does not fit"));
  // Overlapping fields.
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       RequiredMoe(b);
                       b.Int("down_packed_offset", 100);
                     }),
                     &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("overlaps"));
  // Dimensions that do not fill whole bytes.
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       Required required;
                       required.latent = 30;
                       WriteRequired(b, required);
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(WindowedOpSchemaTest, AFailedParseLeavesParamsUntouched) {
  WindowedRouterParams router;
  router.num_experts = 77;
  router.initial_window_ids = {1, 2, 3};
  EXPECT_EQ(ParseRouter(Attributes([](flexbuffers::Builder& b) {
                          b.Int("num_experts", 64);
                          b.Int("window_size", 4);
                          b.String("combine", "bogus");
                        }),
                        &router),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(router.num_experts, 77);
  EXPECT_THAT(router.initial_window_ids, ElementsAre(1, 2, 3));
  WindowedMoeParams moe;
  moe.window_size = 9;
  EXPECT_EQ(ParseMoe(Attributes([](flexbuffers::Builder& b) {
                       Required required;
                       required.stride = 4000;
                       WriteRequired(b, required);
                     }),
                     &moe),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(moe.window_size, 9);
}

TEST(WindowedOpSchemaTest, RowsFromOperandShapes) {
  WindowedRouterParams router;
  router.num_experts = 64;
  router.window_size = 4;
  std::string error;
  const int32_t vector_shape[] = {64};
  ASSERT_EQ(SetRouterRowsFromShape(vector_shape, 1, &router, &error),
            kLiteRtStatusOk);
  EXPECT_EQ(router.rows, 1);
  const int32_t decode_shape[] = {1, 1, 64};
  ASSERT_EQ(SetRouterRowsFromShape(decode_shape, 3, &router, &error),
            kLiteRtStatusOk);
  EXPECT_EQ(router.rows, 1);
  const int32_t prefill_shape[] = {1, 128, 64};
  ASSERT_EQ(SetRouterRowsFromShape(prefill_shape, 3, &router, &error),
            kLiteRtStatusOk);
  EXPECT_EQ(router.rows, 128);
  const int32_t batch_shape[] = {2, 3, 5, 64};
  ASSERT_EQ(SetRouterRowsFromShape(batch_shape, 4, &router, &error),
            kLiteRtStatusOk);
  EXPECT_EQ(router.rows, 30);
  // The last dimension is E.
  const int32_t wrong_last[] = {1, 1, 63};
  EXPECT_EQ(SetRouterRowsFromShape(wrong_last, 3, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("router_logits"));
  // Dynamic and empty shapes are not rows.
  const int32_t dynamic[] = {1, -1, 64};
  EXPECT_EQ(SetRouterRowsFromShape(dynamic, 3, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  const int32_t zero[] = {0, 64};
  EXPECT_EQ(SetRouterRowsFromShape(zero, 2, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(SetRouterRowsFromShape(nullptr, 0, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  const int32_t too_many[] = {1 << 16, 1 << 16, 64};
  EXPECT_EQ(SetRouterRowsFromShape(too_many, 3, &router, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(router.rows, 30);

  WindowedMoeParams moe;
  moe.layout = ExpertRecordLayout::Canonical(64, 64, 32, 2, 1.5f);
  moe.window_size = 4;
  const int32_t z_shape[] = {1, 7, 32};
  ASSERT_EQ(SetMoeRowsFromShape(z_shape, 3, &moe, &error), kLiteRtStatusOk);
  EXPECT_EQ(moe.rows, 7);
  const int32_t wrong_latent[] = {1, 7, 64};
  EXPECT_EQ(SetMoeRowsFromShape(wrong_latent, 3, &moe, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("z_in"));
}

TEST(WindowedOpSchemaTest, SerializedParamsParseBack) {
  WindowedRouterParams router;
  router.num_experts = 100000;
  router.window_size = 5;
  router.combine = WindowedRouterParams::kSigmoid;
  router.initial_window_ids = {4, 0, 1, 2, 3};
  router.lookahead_distance = 2;
  router.max_active_experts = 3;
  WindowedRouterParams router_back;
  std::string error;
  ASSERT_EQ(
      ParseRouter(SerializeWindowedRouterSelect(router), &router_back, &error),
      kLiteRtStatusOk)
      << error;
  EXPECT_EQ(router_back.num_experts, 100000);
  EXPECT_EQ(router_back.window_size, 5);
  EXPECT_EQ(router_back.combine, WindowedRouterParams::kSigmoid);
  EXPECT_THAT(router_back.initial_window_ids, ElementsAre(4, 0, 1, 2, 3));
  EXPECT_EQ(router_back.lookahead_distance, 2);
  EXPECT_EQ(router_back.max_active_experts, 3);
  // Empty initial ids stand for 0..K-1.
  router.initial_window_ids.clear();
  router.combine = WindowedRouterParams::kSqrtSoftmax;
  ASSERT_EQ(
      ParseRouter(SerializeWindowedRouterSelect(router), &router_back, &error),
      kLiteRtStatusOk)
      << error;
  EXPECT_THAT(router_back.initial_window_ids, ElementsAre(0, 1, 2, 3, 4));
  EXPECT_EQ(router_back.combine, WindowedRouterParams::kSqrtSoftmax);

  WindowedMoeParams moe;
  moe.layout = ExpertRecordLayout::Canonical(4096, 128, 64, 4, 7.0f, 65536);
  moe.layout.gate_scale_offset = 60000;
  moe.layout.down_scale_offset = 61000;
  moe.window_size = 256;
  moe.activation_quant = WindowedMoeParams::kDynamicInt8;
  WindowedMoeParams moe_back;
  ASSERT_EQ(ParseMoe(SerializeWindowedMoe(moe), &moe_back, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(moe_back.window_size, 256);
  EXPECT_EQ(moe_back.activation_quant, WindowedMoeParams::kDynamicInt8);
  EXPECT_EQ(moe_back.layout.num_experts, 4096);
  EXPECT_EQ(moe_back.layout.ffw_dim, 128);
  EXPECT_EQ(moe_back.layout.latent_dim, 64);
  EXPECT_EQ(moe_back.layout.weight_bits, 4);
  EXPECT_EQ(moe_back.layout.weight_zero_point_offset, 7.0f);
  EXPECT_EQ(moe_back.layout.record_stride, 65536);
  EXPECT_EQ(moe_back.layout.record_alignment, 65536);
  EXPECT_EQ(moe_back.layout.gate_packed_offset, 0);
  EXPECT_EQ(moe_back.layout.down_packed_offset, 4096);
  EXPECT_EQ(moe_back.layout.gate_scale_offset, 60000);
  EXPECT_EQ(moe_back.layout.down_scale_offset, 61000);
  EXPECT_EQ(moe_back.layout.record_format, kExpertRecordFormatV1);
}

// ParseWindowedMoe() of a consumer that reads a bank with the scales in a
// table of the bank.
LiteRtStatus ParseMoeWithScaleTable(const std::vector<uint8_t>& attrs,
                                    WindowedMoeParams* params,
                                    std::string* error = nullptr) {
  std::string local;
  WindowedMoeParseOptions options;
  options.accept_resident_scales = true;
  return ParseWindowedMoe(attrs.data(), attrs.size(), options, params,
                          error == nullptr ? &local : error);
}

TEST(WindowedOpSchemaTest, RecordFormat) {
  EXPECT_STREQ(kAttrRecordFormat, "record_format");
  EXPECT_FALSE(WindowedMoeParseOptions().accept_resident_scales);
  std::string error;

  // Without the attribute, and with 1, the scales are in the records: for
  // every consumer, with the layout that there always was.
  for (const bool with_attribute : {false, true}) {
    const std::vector<uint8_t> attrs =
        Attributes([with_attribute](flexbuffers::Builder& b) {
          RequiredMoe(b);
          if (with_attribute) b.Int("record_format", 1);
        });
    for (const bool accepts : {false, true}) {
      WindowedMoeParams moe;
      ASSERT_EQ(accepts ? ParseMoeWithScaleTable(attrs, &moe, &error)
                        : ParseMoe(attrs, &moe, &error),
                kLiteRtStatusOk)
          << error;
      EXPECT_EQ(moe.layout.record_format, kExpertRecordFormatV1);
      EXPECT_FALSE(moe.layout.resident_scales());
      EXPECT_EQ(moe.layout.gate_packed_offset, 0);
      EXPECT_EQ(moe.layout.down_packed_offset, 512);
      EXPECT_EQ(moe.layout.gate_scale_offset, 1024);
      EXPECT_EQ(moe.layout.down_scale_offset, 1152);
      EXPECT_EQ(moe.layout.bank_bytes(), uint64_t{64} * 4096);
    }
  }

  // 2: the scales are in a table of the bank. The offsets that the model
  // does not give are the canonical ones of that format: the codes in the
  // record, the scales in the scale entry.
  const std::vector<uint8_t> v2_attrs =
      Attributes([](flexbuffers::Builder& b) {
        RequiredMoe(b);
        b.Int("record_format", 2);
      });
  WindowedMoeParams v2;
  ASSERT_EQ(ParseMoeWithScaleTable(v2_attrs, &v2, &error), kLiteRtStatusOk)
      << error;
  EXPECT_EQ(v2.layout.record_format, kExpertRecordFormatV2);
  EXPECT_TRUE(v2.layout.resident_scales());
  EXPECT_EQ(v2.layout.record_stride, 4096);
  EXPECT_EQ(v2.layout.gate_packed_offset, 0);
  EXPECT_EQ(v2.layout.down_packed_offset, 512);
  EXPECT_EQ(v2.layout.gate_scale_offset, 0);
  EXPECT_EQ(v2.layout.down_scale_offset, 128);
  EXPECT_EQ(v2.layout.scale_entry_bytes(), 192);
  // 64 entries of 192 bytes, then the 64 records.
  EXPECT_EQ(v2.layout.weights_base_offset(), 12288);
  EXPECT_EQ(v2.layout.bank_bytes(), 12288 + uint64_t{64} * 4096);
  // Some exporters write every number as a float.
  WindowedMoeParams v2_float;
  ASSERT_EQ(ParseMoeWithScaleTable(Attributes([](flexbuffers::Builder& b) {
                                     RequiredMoe(b);
                                     b.Double("record_format", 2.0);
                                   }),
                                   &v2_float, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(v2_float.layout.record_format, kExpertRecordFormatV2);

  // Offsets that the model gives are those of the record and of the entry.
  WindowedMoeParams v2_moved;
  ASSERT_EQ(ParseMoeWithScaleTable(Attributes([](flexbuffers::Builder& b) {
                                     RequiredMoe(b);
                                     b.Int("record_format", 2);
                                     b.Int("gate_packed_offset", 2048);
                                     b.Int("down_packed_offset", 64);
                                     b.Int("gate_scale_offset", 64);
                                     b.Int("down_scale_offset", 0);
                                   }),
                                   &v2_moved, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(v2_moved.layout.gate_packed_offset, 2048);
  EXPECT_EQ(v2_moved.layout.down_packed_offset, 64);
  EXPECT_EQ(v2_moved.layout.gate_scale_offset, 64);
  EXPECT_EQ(v2_moved.layout.down_scale_offset, 0);
  // And they are checked as such: a scale offset that is fine in a record
  // of format 1 is outside the scale entry.
  WindowedMoeParams untouched;
  untouched.window_size = 77;
  EXPECT_EQ(ParseMoeWithScaleTable(Attributes([](flexbuffers::Builder& b) {
                                     RequiredMoe(b);
                                     b.Int("record_format", 2);
                                     b.Int("gate_scale_offset", 1024);
                                   }),
                                   &untouched, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("gate_scale does not fit inside the scale "
                               "entry"));
  EXPECT_EQ(untouched.window_size, 77);

  // A consumer that did not say that it reads the table must not get such a
  // layout: the parse fails, and says why.
  EXPECT_EQ(ParseMoe(v2_attrs, &untouched, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(error,
            "odml.windowed_moe: record_format 2 (resident scale table) is not "
            "supported by this consumer");
  EXPECT_EQ(untouched.window_size, 77);
  EXPECT_EQ(untouched.layout.record_format, kExpertRecordFormatV1);
  EXPECT_EQ(ParseWindowedMoe(v2_attrs.data(), v2_attrs.size(),
                             WindowedMoeParseOptions(), &untouched, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("is not supported by this consumer"));

  // Only 1 and 2 are formats, for either consumer.
  for (const int64_t format : {int64_t{0}, int64_t{3}, int64_t{-1},
                               int64_t{1} << 32}) {
    const std::vector<uint8_t> attrs =
        Attributes([format](flexbuffers::Builder& b) {
          RequiredMoe(b);
          b.Int("record_format", format);
        });
    EXPECT_EQ(ParseMoe(attrs, &untouched, &error),
              kLiteRtStatusErrorInvalidArgument)
        << format;
    EXPECT_THAT(error, HasSubstr("'record_format'"));
    EXPECT_THAT(error, HasSubstr("[1, 2]"));
    EXPECT_EQ(ParseMoeWithScaleTable(attrs, &untouched, &error),
              kLiteRtStatusErrorInvalidArgument)
        << format;
    EXPECT_THAT(error, HasSubstr("[1, 2]"));
  }
  EXPECT_EQ(ParseMoeWithScaleTable(Attributes([](flexbuffers::Builder& b) {
                                     RequiredMoe(b);
                                     b.String("record_format", "2");
                                   }),
                                   &untouched, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("'record_format' must be an integer"));
  EXPECT_EQ(untouched.window_size, 77);
}

// The attributes of a layout with the scales in a table carry its format,
// and parse back to it.
TEST(WindowedOpSchemaTest, SerializedFormat2ParsesBack) {
  WindowedMoeParams moe;
  moe.layout = ExpertRecordLayout::CanonicalV2(4096, 256, 1024, 2, 1.5f, 16384);
  moe.window_size = 16;
  std::string error;
  WindowedMoeParams back;
  ASSERT_EQ(ParseMoeWithScaleTable(SerializeWindowedMoe(moe), &back, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(back.window_size, 16);
  EXPECT_EQ(back.layout.record_format, kExpertRecordFormatV2);
  EXPECT_EQ(back.layout.num_experts, 4096);
  EXPECT_EQ(back.layout.ffw_dim, 256);
  EXPECT_EQ(back.layout.latent_dim, 1024);
  EXPECT_EQ(back.layout.weight_bits, 2);
  EXPECT_EQ(back.layout.record_stride, 131072);
  EXPECT_EQ(back.layout.record_alignment, 16384);
  EXPECT_EQ(back.layout.gate_packed_offset, 0);
  EXPECT_EQ(back.layout.down_packed_offset, 65536);
  EXPECT_EQ(back.layout.gate_scale_offset, 0);
  EXPECT_EQ(back.layout.down_scale_offset, 512);
  EXPECT_EQ(back.layout.bank_bytes(), moe.layout.bank_bytes());
  // Offsets that are not the canonical ones travel too.
  moe.layout.gate_scale_offset = 2048;
  moe.layout.down_scale_offset = 0;
  ASSERT_EQ(ParseMoeWithScaleTable(SerializeWindowedMoe(moe), &back, &error),
            kLiteRtStatusOk)
      << error;
  EXPECT_EQ(back.layout.gate_scale_offset, 2048);
  EXPECT_EQ(back.layout.down_scale_offset, 0);

  // A consumer that reads the scales in the records fails on them.
  EXPECT_EQ(ParseMoe(SerializeWindowedMoe(moe), &back, &error),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(error, HasSubstr("record_format 2"));
}

// The attributes of a layout with the scales in the records are, byte for
// byte, what they were before there was another format: the map of the
// fourteen attributes, with no record_format.
TEST(WindowedOpSchemaTest, SerializationOfFormat1IsUnchanged) {
  WindowedMoeParams moe;
  moe.layout = ExpertRecordLayout::Canonical(4096, 128, 64, 4, 7.0f, 65536);
  moe.layout.gate_scale_offset = 60000;
  moe.layout.down_scale_offset = 61000;
  moe.window_size = 256;
  moe.activation_quant = WindowedMoeParams::kDynamicInt8;
  ASSERT_EQ(moe.layout.record_format, kExpertRecordFormatV1);

  const std::vector<uint8_t> expected =
      Attributes([&moe](flexbuffers::Builder& b) {
        b.Int("num_experts", moe.layout.num_experts);
        b.Int("window_size", moe.window_size);
        b.Int("latent_dim", moe.layout.latent_dim);
        b.Int("expert_ffw_dim", moe.layout.ffw_dim);
        b.Int("weight_bits", moe.layout.weight_bits);
        b.Float("weight_zero_point_offset",
                moe.layout.weight_zero_point_offset);
        b.Int("record_stride", moe.layout.record_stride);
        b.Int("record_alignment", moe.layout.record_alignment);
        b.Int("gate_packed_offset", moe.layout.gate_packed_offset);
        b.Int("down_packed_offset", moe.layout.down_packed_offset);
        b.Int("gate_scale_offset", moe.layout.gate_scale_offset);
        b.Int("down_scale_offset", moe.layout.down_scale_offset);
        b.String("activation", "silu");
        b.String("activation_quant", "dynamic_int8");
      });
  const std::vector<uint8_t> actual = SerializeWindowedMoe(moe);
  EXPECT_EQ(actual, expected);

  const flexbuffers::Map map =
      flexbuffers::GetRoot(actual.data(), actual.size()).AsMap();
  EXPECT_EQ(map.size(), 14);
  EXPECT_TRUE(map["record_format"].IsNull());

  // With the other format there is one attribute more.
  moe.layout = ExpertRecordLayout::CanonicalV2(4096, 128, 64, 4, 7.0f, 65536);
  const std::vector<uint8_t> v2 = SerializeWindowedMoe(moe);
  const flexbuffers::Map v2_map =
      flexbuffers::GetRoot(v2.data(), v2.size()).AsMap();
  EXPECT_EQ(v2_map.size(), 15);
  EXPECT_EQ(v2_map["record_format"].AsInt64(), 2);
}

}  // namespace
}  // namespace weight_loader::streaming
