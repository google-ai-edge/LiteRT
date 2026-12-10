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

#include "litert/vendors/nvidia/compiler/moe_ext_op.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"

namespace litert::nvidia {
namespace {

enum class RecordKind {
  kNone,
  kPerTensorUnit,
  kPerTensorBadScale,
  kPerTensorBadZp,
  kPerChannel,
  kBlockWiseSpec,     // record scale == inputs[i+1]
  kBlockWiseOneUnit,  // record scale == [1,1,1,1] FP32 1.0f
  kBlockWiseOneHalf,  // record scale == [1,1,1,1] FP16 1.0f
  kBlockWiseOneBad,   // record scale == [1,1,1,1] FP32 2.0f
  kBlockWiseNullScale,
  kBlockWiseTwoElemScale,
};

struct ZpSpec {
  bool present = false;
  LiteRtElementType dtype = kLiteRtElementTypeFloat32;
  std::vector<int32_t> dims = {1, 1, 1, 1};
  std::vector<uint8_t> bytes;
  bool non_constant = false;
};

ZpSpec FloatZp(const std::vector<float>& vals,
               std::vector<int32_t> dims = {1, 1, 1, 1}) {
  ZpSpec spec;
  spec.present = true;
  spec.dtype = kLiteRtElementTypeFloat32;
  spec.dims = std::move(dims);
  spec.bytes.resize(vals.size() * sizeof(float));
  std::memcpy(spec.bytes.data(), vals.data(), spec.bytes.size());
  return spec;
}

ZpSpec Int8Zp(const std::vector<int8_t>& vals,
              std::vector<int32_t> dims = {1, 1, 1, 1}) {
  ZpSpec spec;
  spec.present = true;
  spec.dtype = kLiteRtElementTypeInt8;
  spec.dims = std::move(dims);
  spec.bytes.resize(vals.size());
  std::memcpy(spec.bytes.data(), vals.data(), spec.bytes.size());
  return spec;
}

ZpSpec Int32Zp(const std::vector<int32_t>& vals,
               std::vector<int32_t> dims = {1, 1, 1, 1}) {
  ZpSpec spec;
  spec.present = true;
  spec.dtype = kLiteRtElementTypeInt32;
  spec.dims = std::move(dims);
  spec.bytes.resize(vals.size() * sizeof(int32_t));
  std::memcpy(spec.bytes.data(), vals.data(), spec.bytes.size());
  return spec;
}

struct MoeFixture {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  LiteRtOpT* op = nullptr;
  std::vector<std::vector<uint8_t>> scratch_bufs;

  int32_t rows = 2;
  int32_t experts = 4;
  int32_t top_k = 2;
  int32_t model_dim = 64;
  int32_t hidden_dim = 96;
  std::string activation = "silu";
  std::string weight_type = "int4";
  LiteRtElementType piece_dtype[3] = {
      kLiteRtElementTypeInt4, kLiteRtElementTypeInt4, kLiteRtElementTypeInt4};
  LiteRtElementType scale_dtype[3] = {kLiteRtElementTypeFloat32,
                                      kLiteRtElementTypeFloat32,
                                      kLiteRtElementTypeFloat32};
  bool per_row_scales = true;  // true: 1 scale per row; false: 1 per 32 cols
  RecordKind record[3] = {RecordKind::kNone, RecordKind::kNone,
                          RecordKind::kNone};
  ZpSpec zp[3];
  std::optional<float> gate_softcap;
  std::optional<float> up_softcap;
  std::optional<int32_t> q2_index;
  std::optional<int32_t> q1_index;
  int32_t extra_inputs = 0;  // 0, 1, 2, 3
  int32_t q2_rows = 32;
  int32_t q2_cols = 32;
  int32_t q1_rows = 3;
  int32_t q1_cols = 3;
  bool q2_in_slot1 = false;  // when extra_inputs==2, place q2 at 11, q1 at 10
  LiteRtElementType rot_dtype = kLiteRtElementTypeFloat32;
  bool rot_rank3 = false;
  bool rot_non_constant = false;
  bool bad_weight_bytes = false;
  bool bad_expert_scale = false;
  bool empty_options = false;
  bool corrupt_options = false;

  LiteRtTensorT& MakeTensor(const std::string& name, LiteRtElementType type,
                            std::vector<int32_t> dims) {
    auto& t = sg->EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, std::move(dims)));
    return t;
  }

  LiteRtTensorT& MakeConst(const std::string& name, LiteRtElementType type,
                           std::vector<int32_t> dims,
                           const std::vector<uint8_t>& bytes) {
    auto& t = MakeTensor(name, type, std::move(dims));
    SetWeightsFromOwnedBuffer(t.Weights(), litert::OwningBufferRef<uint8_t>(
                                               bytes.data(), bytes.size()));
    return t;
  }

  void SetInt2Defaults(RecordKind rec = RecordKind::kBlockWiseOneUnit,
                       std::optional<float> zp_val = -0.5f) {
    weight_type = "int2";
    for (int p = 0; p < 3; ++p) {
      piece_dtype[p] = kLiteRtElementTypeInt2;
      record[p] = rec;
      if (zp_val.has_value()) zp[p] = FloatZp({*zp_val});
    }
  }

  void SetInt8Defaults(RecordKind rec = RecordKind::kNone) {
    weight_type = "int8";
    per_row_scales = true;
    for (int p = 0; p < 3; ++p) {
      piece_dtype[p] = kLiteRtElementTypeInt8;
      record[p] = rec;
    }
  }

  litert::compiler::Op Build() {
    sg = &model.EmplaceSubgraph();
    auto& x = MakeTensor("x", kLiteRtElementTypeFloat32, {1, rows, model_dim});
    auto& tw =
        MakeTensor("top_weights", kLiteRtElementTypeFloat32, {1, rows, top_k});
    auto& ti =
        MakeTensor("top_indices", kLiteRtElementTypeInt32, {1, rows, top_k});
    auto& out =
        MakeTensor("out", kLiteRtElementTypeFloat32, {1, rows, model_dim});

    std::vector<LiteRtTensorT*> inputs = {&x, &tw, &ti};
    for (int p = 0; p < 3; ++p) {
      const int32_t out_dim = p == 2 ? model_dim : hidden_dim;
      const int32_t in_dim = p == 2 ? hidden_dim : model_dim;
      const size_t piece_rows =
          static_cast<size_t>(out_dim) * static_cast<size_t>(experts);
      const size_t values = piece_rows * static_cast<size_t>(in_dim);
      size_t w_bytes = values / 2;
      if (piece_dtype[p] == kLiteRtElementTypeInt2) w_bytes = values / 4;
      if (piece_dtype[p] == kLiteRtElementTypeInt8) w_bytes = values;
      if (bad_weight_bytes && p == 0) w_bytes -= 4;

      const size_t scale_cols =
          per_row_scales ? 1 : static_cast<size_t>(in_dim) / 32;
      const size_t s_elem = scale_dtype[p] == kLiteRtElementTypeFloat32 ? 4 : 2;
      std::vector<uint8_t> s_buf(piece_rows * scale_cols * s_elem, 0);
      auto& s = MakeConst(
          "s_" + std::to_string(p), scale_dtype[p],
          {out_dim, experts, 1, static_cast<int32_t>(scale_cols)}, s_buf);
      std::vector<uint8_t> w_buf(w_bytes, 0);
      auto& w = MakeConst("w_" + std::to_string(p), piece_dtype[p],
                          {out_dim, experts, 1, in_dim}, w_buf);

      LiteRtTensorT* zp_tensor = nullptr;
      if (zp[p].present) {
        if (zp[p].non_constant) {
          zp_tensor =
              &MakeTensor("zp_" + std::to_string(p), zp[p].dtype, zp[p].dims);
        } else {
          zp_tensor = &MakeConst("zp_" + std::to_string(p), zp[p].dtype,
                                 zp[p].dims, zp[p].bytes);
        }
      }

      switch (record[p]) {
        case RecordKind::kNone:
          break;
        case RecordKind::kPerTensorUnit:
          w.SetQarams(MakePerTensorQuantization(1.0f, 0));
          break;
        case RecordKind::kPerTensorBadScale:
          w.SetQarams(MakePerTensorQuantization(2.0f, 0));
          break;
        case RecordKind::kPerTensorBadZp:
          w.SetQarams(MakePerTensorQuantization(1.0f, 1));
          break;
        case RecordKind::kPerChannel: {
          const std::vector<float> scales_vec = {1.0f};
          const std::vector<int64_t> zps_vec = {0};
          w.SetQarams(MakePerChannelQuantization(
              scales_vec, zps_vec, 0, [&](size_t n) -> uint8_t* {
                scratch_bufs.emplace_back(n, 0);
                return scratch_bufs.back().data();
              }));
          break;
        }
        case RecordKind::kBlockWiseSpec:
          w.SetQarams(MakeBlockWiseQuantization(&s, zp_tensor, 32));
          break;
        case RecordKind::kBlockWiseOneUnit: {
          float one = 1.0f;
          std::vector<uint8_t> b(sizeof(one));
          std::memcpy(b.data(), &one, sizeof(one));
          auto& rs = MakeConst("rs_" + std::to_string(p),
                               kLiteRtElementTypeFloat32, {1, 1, 1, 1}, b);
          w.SetQarams(MakeBlockWiseQuantization(&rs, zp_tensor, 0));
          break;
        }
        case RecordKind::kBlockWiseOneHalf: {
          uint16_t one_h = 0x3c00u;
          std::vector<uint8_t> b(sizeof(one_h));
          std::memcpy(b.data(), &one_h, sizeof(one_h));
          auto& rs = MakeConst("rs_" + std::to_string(p),
                               kLiteRtElementTypeFloat16, {1, 1, 1, 1}, b);
          w.SetQarams(MakeBlockWiseQuantization(&rs, zp_tensor, 0));
          break;
        }
        case RecordKind::kBlockWiseOneBad: {
          float two = 2.0f;
          std::vector<uint8_t> b(sizeof(two));
          std::memcpy(b.data(), &two, sizeof(two));
          auto& rs = MakeConst("rs_" + std::to_string(p),
                               kLiteRtElementTypeFloat32, {1, 1, 1, 1}, b);
          w.SetQarams(MakeBlockWiseQuantization(&rs, zp_tensor, 0));
          break;
        }
        case RecordKind::kBlockWiseNullScale:
          w.SetQarams(MakeBlockWiseQuantization(nullptr, zp_tensor, 0));
          break;
        case RecordKind::kBlockWiseTwoElemScale: {
          float ones[2] = {1.0f, 1.0f};
          std::vector<uint8_t> b(sizeof(ones));
          std::memcpy(b.data(), ones, sizeof(ones));
          auto& rs = MakeConst("rs_" + std::to_string(p),
                               kLiteRtElementTypeFloat32, {2}, b);
          w.SetQarams(MakeBlockWiseQuantization(&rs, zp_tensor, 0));
          break;
        }
      }
      inputs.push_back(&w);
      inputs.push_back(&s);
    }

    const size_t es_bytes = bad_expert_scale
                                ? static_cast<size_t>(experts - 1) * 4
                                : static_cast<size_t>(experts) * 4;
    std::vector<uint8_t> es_buf(es_bytes, 0);
    auto& es = MakeConst("per_expert_scale", kLiteRtElementTypeFloat32,
                         {1, 1, 1, experts}, es_buf);
    inputs.push_back(&es);

    const auto make_rot = [&](const std::string& name, int32_t r,
                              int32_t c) -> LiteRtTensorT* {
      std::vector<int32_t> dims = rot_rank3 ? std::vector<int32_t>{1, r, c}
                                            : std::vector<int32_t>{r, c};
      if (rot_non_constant) {
        return &MakeTensor(name, rot_dtype, dims);
      }
      const size_t elem_size = rot_dtype == kLiteRtElementTypeFloat32 ? 4 : 2;
      std::vector<uint8_t> buf(static_cast<size_t>(r) * c * elem_size, 0);
      return &MakeConst(name, rot_dtype, dims, buf);
    };

    for (int e = 0; e < extra_inputs; ++e) {
      if (extra_inputs == 2 && q2_in_slot1) {
        if (e == 0) {
          inputs.push_back(make_rot("rot_q1", q1_rows, q1_cols));
        } else {
          inputs.push_back(make_rot("rot_q2", q2_rows, q2_cols));
        }
      } else if (e == 0) {
        inputs.push_back(make_rot("rot_q2", q2_rows, q2_cols));
      } else if (e == 1) {
        inputs.push_back(make_rot("rot_q1", q1_rows, q1_cols));
      } else {
        inputs.push_back(make_rot("rot_extra", 4, 4));
      }
    }

    op = &sg->EmplaceOp();
    op->SetOpCode(kLiteRtOpCodeTflCustom);
    op->SetCustomCode("moe");
    for (auto* in : inputs) litert::internal::AttachInput(in, *op);
    litert::internal::AttachOutput(&out, *op);

    if (corrupt_options) {
      const uint8_t junk[4] = {0xff, 0xff, 0xff, 0xff};
      op->SetCustomOptions(junk, sizeof(junk));
    } else if (!empty_options) {
      flexbuffers::Builder fb;
      const auto m = fb.StartMap();
      fb.Int("num_experts", experts);
      fb.Int("num_active_experts", top_k);
      fb.Int("model_dim", model_dim);
      fb.Int("hidden_dim", hidden_dim);
      fb.String("activation", activation);
      fb.String("weight_type", weight_type);
      if (gate_softcap.has_value()) fb.Float("gate_softcap", *gate_softcap);
      if (up_softcap.has_value()) fb.Float("up_softcap", *up_softcap);
      if (q2_index.has_value()) fb.Int("hidden_rot_q2_input_index", *q2_index);
      if (q1_index.has_value()) fb.Int("hidden_rot_q1_input_index", *q1_index);
      fb.EndMap(m);
      fb.Finish();
      op->SetCustomOptions(fb.GetBuffer().data(), fb.GetBuffer().size());
    }
    return litert::compiler::Op(LrtGetCompilerContext(), op);
  }
};

TEST(MoeExtOpTest, AcceptsPlainInt4WithNoExtensions) {
  for (RecordKind rec :
       {RecordKind::kNone, RecordKind::kPerTensorUnit,
        RecordKind::kBlockWiseSpec, RecordKind::kBlockWiseOneUnit}) {
    MoeFixture f;
    for (int p = 0; p < 3; ++p) f.record[p] = rec;
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt4);
    EXPECT_FALSE(parsed.HasHiddenRotation());
    EXPECT_FALSE(parsed.HasExtensions());
    EXPECT_EQ(parsed.experts, 4);
    EXPECT_EQ(parsed.top_k, 2);
    EXPECT_EQ(parsed.model_dim, 64);
    EXPECT_EQ(parsed.hidden_dim, 96);
    EXPECT_EQ(parsed.gate, 3);
    EXPECT_EQ(parsed.rows, 2);
  }
}

TEST(MoeExtOpTest, AcceptsCenteredAndSymmetricInt2RecordForms) {
  // One-block [1,1,1,1] FP32 1.0f scale + -0.5f zp.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseOneUnit, -0.5f);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsCenteredInt2);
    EXPECT_TRUE(parsed.HasExtensions());
  }
  // Spec form (record scale == inputs[i+1]) + -0.5f zp.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, -0.5f);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsCenteredInt2);
  }
  // One-block FP16 1.0f scale + -0.5f zp.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseOneHalf, -0.5f);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsCenteredInt2);
  }
  // Symmetric INT2: no zero-point tensor.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, std::nullopt);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt2);
  }
  // Symmetric INT2: all-zero FLOAT32 and INT8 and INT32 zero-point tensors.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, 0.0f);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt2);
  }
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, std::nullopt);
    for (int p = 0; p < 3; ++p) f.zp[p] = Int8Zp({0, 0}, {2});
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt2);
  }
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, std::nullopt);
    for (int p = 0; p < 3; ++p) f.zp[p] = Int32Zp({0, 0}, {2});
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt2);
  }
  // Explicit zero softcaps are allowed.
  {
    MoeFixture f;
    f.SetInt2Defaults();
    f.gate_softcap = 0.0f;
    f.up_softcap = 0.0f;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr), nullptr);
  }
}

TEST(MoeExtOpTest, AcceptsHiddenRotationFormsAndInt2PlusRotation) {
  // 11 inputs: q2 at 10.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_TRUE(parsed.HasHiddenRotation());
    EXPECT_EQ(parsed.hidden_rot_q2_index, 10);
    EXPECT_EQ(parsed.hidden_rot_q1_index, -1);
    EXPECT_EQ(parsed.hidden_rot_d, 32);
    EXPECT_EQ(parsed.hidden_rot_m, 3);
  }
  // 12 inputs: (q2, q1) = (10, 11).
  {
    MoeFixture f;
    f.extra_inputs = 2;
    f.q2_index = 10;
    f.q1_index = 11;
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.hidden_rot_q2_index, 10);
    EXPECT_EQ(parsed.hidden_rot_q1_index, 11);
    EXPECT_EQ(parsed.hidden_rot_d, 32);
    EXPECT_EQ(parsed.hidden_rot_m, 3);
  }
  // 12 inputs swapped: (q2, q1) = (11, 10).
  {
    MoeFixture f;
    f.extra_inputs = 2;
    f.q2_in_slot1 = true;
    f.q2_index = 11;
    f.q1_index = 10;
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.hidden_rot_q2_index, 11);
    EXPECT_EQ(parsed.hidden_rot_q1_index, 10);
  }
  // FLOAT16 rotation tensors + centered INT2.
  {
    MoeFixture f;
    f.SetInt2Defaults();
    f.extra_inputs = 2;
    f.q2_index = 10;
    f.q1_index = 11;
    f.rot_dtype = kLiteRtElementTypeFloat16;
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsCenteredInt2);
    EXPECT_EQ(parsed.hidden_rot_d, 32);
    EXPECT_EQ(parsed.hidden_rot_m, 3);
  }
}

TEST(MoeExtOpTest, AcceptsAndRejectsInt8Forms) {
  for (RecordKind rec : {RecordKind::kNone, RecordKind::kPerTensorUnit}) {
    MoeFixture f;
    f.SetInt8Defaults(rec);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt8);
    EXPECT_TRUE(parsed.HasExtensions());
  }
  // INT8 with hidden rotation.
  {
    MoeFixture f;
    f.SetInt8Defaults();
    f.extra_inputs = 2;
    f.q2_index = 10;
    f.q1_index = 11;
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt8);
    EXPECT_TRUE(parsed.HasHiddenRotation());
  }
  // INT8 switch off.
  {
    MoeFixture f;
    f.SetInt8Defaults();
    MoeExtSwitches sw;
    sw.int8 = false;
    EXPECT_STREQ(ParseMoeExt(f.Build(), sw, nullptr), "switch_off_int8");
  }
  // INT8 rejects blockwise non-zero zero points.
  {
    MoeFixture f;
    f.SetInt8Defaults(RecordKind::kBlockWiseSpec);
    for (int p = 0; p < 3; ++p) f.zp[p] = FloatZp({-0.5f});
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_value");
  }
}

TEST(MoeExtOpTest, RejectsInvalidRotationOptionsAndTensors) {
  // q1 without q2.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q1_index = 10;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_q1_without_q2");
  }
  // Index below 10.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 9;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_index_range");
  }
  // Index at or past input count.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 11;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_index_range");
  }
  // Duplicate q1 == q2.
  {
    MoeFixture f;
    f.extra_inputs = 2;
    f.q2_index = 10;
    f.q1_index = 10;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_index_duplicate");
  }
  // 11 inputs without an index.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "input_count");
  }
  // 12 inputs with one index.
  {
    MoeFixture f;
    f.extra_inputs = 2;
    f.q2_index = 10;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "input_count");
  }
  // 13 inputs with two indices.
  {
    MoeFixture f;
    f.extra_inputs = 3;
    f.q2_index = 10;
    f.q1_index = 11;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "input_count");
  }
  // Rotation tensor not constant.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    f.rot_non_constant = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_tensor");
  }
  // Rotation tensor integer dtype.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    f.rot_dtype = kLiteRtElementTypeInt8;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_tensor");
  }
  // Rotation tensor not rank 2.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    f.rot_rank3 = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_dims");
  }
  // Rotation tensor not square.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    f.q2_rows = 32;
    f.q2_cols = 16;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_dims");
  }
  // d does not divide hidden_dim (96 % 20 != 0).
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    f.q2_rows = 20;
    f.q2_cols = 20;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_dims");
  }
  // q1 not [m, m] (m = 96 / 32 = 3, give 4).
  {
    MoeFixture f;
    f.extra_inputs = 2;
    f.q2_index = 10;
    f.q1_index = 11;
    f.q1_rows = 4;
    f.q1_cols = 4;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "rotation_dims");
  }
  // Switch off hidden rotation.
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    MoeExtSwitches sw;
    sw.hidden_rotation = false;
    EXPECT_STREQ(ParseMoeExt(f.Build(), sw, nullptr),
                 "switch_off_hidden_rotation");
  }
}

TEST(MoeExtOpTest, RejectsInvalidZeroPointsRecordsDtypesAndOptions) {
  // Invalid INT2 zero-point values: +0.5, -0.25, non-uniform, NaN, non-zero
  // INT8.
  for (float bad_zp : {0.5f, -0.25f, std::numeric_limits<float>::quiet_NaN()}) {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, bad_zp);
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_value");
  }
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, std::nullopt);
    for (int p = 0; p < 3; ++p) f.zp[p] = FloatZp({-0.5f, 0.0f}, {2});
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_value");
  }
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, std::nullopt);
    for (int p = 0; p < 3; ++p) f.zp[p] = Int8Zp({0, 1}, {2});
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_value");
  }
  // Non-zero zero point on INT4 rejects.
  {
    MoeFixture f;
    for (int p = 0; p < 3; ++p) {
      f.record[p] = RecordKind::kBlockWiseSpec;
      f.zp[p] = FloatZp({-0.5f});
    }
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_value");
  }
  // Non-constant and FLOAT16 zero-point tensors reject.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, -0.5f);
    f.zp[0].non_constant = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_tensor");
  }
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, std::nullopt);
    for (int p = 0; p < 3; ++p) {
      f.zp[p].present = true;
      f.zp[p].dtype = kLiteRtElementTypeFloat16;
      f.zp[p].dims = {1};
      f.zp[p].bytes = {0, 0};
    }
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_tensor");
  }
  // Pieces disagreeing on zero point.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, -0.5f);
    f.zp[2] = FloatZp({0.0f});
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "zero_point_mismatch");
  }
  // Record scales are ignored (real scales come from inputs[4,6,8]); even
  // non-unit or separate record scale tensors are accepted when zp is valid.
  for (RecordKind rec :
       {RecordKind::kPerTensorBadScale, RecordKind::kPerTensorBadZp,
        RecordKind::kPerChannel, RecordKind::kBlockWiseOneBad,
        RecordKind::kBlockWiseNullScale, RecordKind::kBlockWiseTwoElemScale}) {
    MoeFixture f;
    f.SetInt2Defaults(rec, -0.5f);
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, &parsed), nullptr);
    const bool is_blockwise = rec == RecordKind::kBlockWiseOneBad ||
                              rec == RecordKind::kBlockWiseNullScale ||
                              rec == RecordKind::kBlockWiseTwoElemScale;
    EXPECT_EQ(parsed.weight_encoding,
              is_blockwise ? kMoeWeightsCenteredInt2 : kMoeWeightsInt2);
  }
  // weight_type and tensor dtype disagree; mixed piece dtypes.
  {
    MoeFixture f;
    f.weight_type = "int2";  // tensors are INT4
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "weight_dtype_mismatch");
  }
  {
    MoeFixture f;
    f.SetInt2Defaults();
    f.piece_dtype[2] = kLiteRtElementTypeInt4;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "weight_dtype_mismatch");
  }
  // weight_type fp32 and unknown.
  {
    MoeFixture f;
    f.weight_type = "fp32";
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "weight_type_fp32");
  }
  {
    MoeFixture f;
    f.weight_type = "fp8";
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "weight_type_unknown");
  }
  // INT2 switch off.
  {
    MoeFixture f;
    f.SetInt2Defaults();
    MoeExtSwitches sw;
    sw.cint2 = false;
    EXPECT_STREQ(ParseMoeExt(f.Build(), sw, nullptr), "switch_off_cint2");
  }
  // Bad INT2 byte count.
  {
    MoeFixture f;
    f.SetInt2Defaults();
    f.bad_weight_bytes = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "weight_bytes");
  }
  // Non-zero softcap.
  {
    MoeFixture f;
    f.gate_softcap = 30.0f;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "softcap_unsupported");
  }
  // Unsupported activation.
  {
    MoeFixture f;
    f.activation = "relu";
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "activation_unsupported");
  }
  // Missing / corrupt options.
  {
    MoeFixture f;
    f.empty_options = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "options_missing");
  }
  {
    MoeFixture f;
    f.corrupt_options = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "options_missing");
  }
  // Bad per_expert_scale and mixed scale dtypes.
  {
    MoeFixture f;
    f.bad_expert_scale = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "expert_scale_tensor");
  }
  {
    MoeFixture f;
    f.scale_dtype[1] = kLiteRtElementTypeFloat16;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "scale_tensor");
  }
  // Kernel shape limit (model_dim not multiple of 32).
  {
    MoeFixture f;
    f.model_dim = 48;
    f.per_row_scales = true;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "scale_tensor");
  }
  {
    MoeFixture f;
    f.experts = 1025;
    EXPECT_STREQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr),
                 "kernel_shape");
  }
}

TEST(MoeExtOpTest, Int2ReencodingLutGoldenVectorRandomAndScaleHalving) {
  // Golden vector: 0xE4 (0, 1, -2, -1) centered -> 0x31, 0xFD.
  const uint8_t golden = 0xE4;
  uint8_t out[2] = {};
  MoeExpandInt2ToInt4(&golden, 1, /*centered=*/true, out);
  EXPECT_EQ(out[0], 0x31u);
  EXPECT_EQ(out[1], 0xFDu);

  // All 256 bytes for both centered and symmetric tables derived independently
  // per 2-bit input and 4-bit output nibble from the spec definition.
  for (bool centered : {false, true}) {
    const auto& table = MoeInt2ToInt4Table(centered);
    for (int b = 0; b < 256; ++b) {
      const uint16_t word = table[b];
      for (int lane = 0; lane < 4; ++lane) {
        const int bits2 = (b >> (2 * lane)) & 0x3;
        const int q = bits2 >= 2 ? bits2 - 4 : bits2;
        const int expected_code = centered ? (2 * q + 1) : q;
        const int nib = (word >> (4 * lane)) & 0xf;
        const int decoded = nib >= 8 ? nib - 16 : nib;
        EXPECT_EQ(decoded, expected_code)
            << "centered=" << centered << " byte=" << b << " lane=" << lane;
      }
    }
  }

  // Random buffer expansion check.
  std::mt19937 rng(2026);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::vector<uint8_t> src(513);
  for (uint8_t& b : src) b = static_cast<uint8_t>(byte_dist(rng));
  for (bool centered : {false, true}) {
    std::vector<uint8_t> dst(src.size() * 2);
    MoeExpandInt2ToInt4(src.data(), src.size(), centered, dst.data());
    for (size_t i = 0; i < src.size(); ++i) {
      const uint16_t expected = MoeReencodeInt2ByteScalar(src[i], centered);
      EXPECT_EQ(dst[2 * i], static_cast<uint8_t>(expected & 0xffu));
      EXPECT_EQ(dst[2 * i + 1], static_cast<uint8_t>((expected >> 8) & 0xffu));
    }
  }

  // Exact FP32 scale halving.
  std::vector<float> scales = {0.0f, 1.0f, 0.25f, 3.75f, 1e-6f};
  std::vector<float> halved = scales;
  MoeHalveScales(halved.data(), halved.size());
  for (size_t i = 0; i < scales.size(); ++i) {
    EXPECT_EQ(halved[i], scales[i] * 0.5f);
  }
}

TEST(MoeExtOpTest, ReadMoeRotationMatrixFloat32AndFloat16) {
  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  // Float32 [2, 2]
  const float f32_vals[4] = {1.0f, -0.5f, 0.25f, 2.0f};
  auto& t32 = sg.EmplaceTensor();
  t32.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {2, 2}));
  SetWeightsFromOwnedBuffer(
      t32.Weights(),
      litert::OwningBufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(f32_vals), sizeof(f32_vals)));
  std::vector<float> got32;
  ASSERT_TRUE(ReadMoeRotationMatrix(
      litert::compiler::Tensor(LrtGetCompilerContext(), &t32), &got32));
  ASSERT_EQ(got32.size(), 4u);
  for (int i = 0; i < 4; ++i) EXPECT_EQ(got32[i], f32_vals[i]);

  // Float16 [2, 2]: 1.0 (0x3c00), -0.5 (0xb800), 0.25 (0x3400), 2.0 (0x4000).
  const uint16_t f16_bits[4] = {0x3c00u, 0xb800u, 0x3400u, 0x4000u};
  auto& t16 = sg.EmplaceTensor();
  t16.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {2, 2}));
  SetWeightsFromOwnedBuffer(
      t16.Weights(),
      litert::OwningBufferRef<uint8_t>(
          reinterpret_cast<const uint8_t*>(f16_bits), sizeof(f16_bits)));
  std::vector<float> got16;
  ASSERT_TRUE(ReadMoeRotationMatrix(
      litert::compiler::Tensor(LrtGetCompilerContext(), &t16), &got16));
  ASSERT_EQ(got16.size(), 4u);
  for (int i = 0; i < 4; ++i) EXPECT_EQ(got16[i], f32_vals[i]);
}

TEST(MoeExtOpTest,
     AcceptsClonedOpsAcrossAllRecordFormsAndRejectsModifiedScale) {
  auto clone_op_into_new_subgraph = [](MoeFixture& f) -> litert::compiler::Op {
    auto& cloned_sg = f.model.EmplaceSubgraph();
    auto& cloned_op = litert::internal::MakeClone(cloned_sg, *f.op);
    for (LiteRtTensorT* in : f.op->Inputs()) {
      auto cloned_in = litert::internal::MakeClone(cloned_sg, *in);
      EXPECT_TRUE(cloned_in.HasValue());
      litert::internal::AttachInput(*cloned_in, cloned_op);
    }
    for (LiteRtTensorT* out : f.op->Outputs()) {
      auto cloned_out = litert::internal::MakeClone(cloned_sg, *out);
      EXPECT_TRUE(cloned_out.HasValue());
      litert::internal::AttachOutput(*cloned_out, cloned_op);
    }
    return litert::compiler::Op(LrtGetCompilerContext(), &cloned_op);
  };

  // Spec-form INT4 with FP16 blockwise-32 scales (the public-file form):
  // MakeClone creates distinct scale tensor handles for bw.scales vs op inputs.
  {
    MoeFixture f;
    f.per_row_scales = false;
    for (int p = 0; p < 3; ++p) {
      f.scale_dtype[p] = kLiteRtElementTypeFloat16;
      f.record[p] = RecordKind::kBlockWiseSpec;
    }
    const litert::compiler::Op orig = f.Build();
    EXPECT_EQ(ParseMoeExt(orig, MoeExtSwitches{}, nullptr), nullptr);
    const litert::compiler::Op cloned = clone_op_into_new_subgraph(f);
    ASSERT_NE(cloned.Inputs()[3].BlockWiseQuantization().scales,
              cloned.Inputs()[4].Get());
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(cloned, MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsInt4);
    EXPECT_EQ(parsed.scale_type, 1);
  }

  // Spec-form centered INT2 survives MakeClone.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, -0.5f);
    const litert::compiler::Op orig = f.Build();
    EXPECT_EQ(ParseMoeExt(orig, MoeExtSwitches{}, nullptr), nullptr);
    const litert::compiler::Op cloned = clone_op_into_new_subgraph(f);
    ASSERT_NE(cloned.Inputs()[3].BlockWiseQuantization().scales,
              cloned.Inputs()[4].Get());
    ParsedMoeOp parsed;
    EXPECT_EQ(ParseMoeExt(cloned, MoeExtSwitches{}, &parsed), nullptr);
    EXPECT_EQ(parsed.weight_encoding, kMoeWeightsCenteredInt2);
  }

  // One-block unit record, per-tensor unit, and none survive MakeClone.
  for (RecordKind rec : {RecordKind::kNone, RecordKind::kPerTensorUnit,
                         RecordKind::kBlockWiseOneUnit}) {
    MoeFixture f;
    if (rec == RecordKind::kBlockWiseOneUnit) {
      f.SetInt2Defaults(rec, -0.5f);
    } else {
      for (int p = 0; p < 3; ++p) f.record[p] = rec;
    }
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr), nullptr);
    EXPECT_EQ(
        ParseMoeExt(clone_op_into_new_subgraph(f), MoeExtSwitches{}, nullptr),
        nullptr);
  }

  // Cloned blockwise record whose zero point is invalid still rejects.
  {
    MoeFixture f;
    f.SetInt2Defaults(RecordKind::kBlockWiseSpec, -0.5f);
    EXPECT_EQ(ParseMoeExt(f.Build(), MoeExtSwitches{}, nullptr), nullptr);
    auto& cloned_sg = f.model.EmplaceSubgraph();
    auto& cloned_op = litert::internal::MakeClone(cloned_sg, *f.op);
    for (LiteRtTensorT* in : f.op->Inputs()) {
      auto cloned_in = litert::internal::MakeClone(cloned_sg, *in);
      ASSERT_TRUE(cloned_in.HasValue());
      litert::internal::AttachInput(*cloned_in, cloned_op);
    }
    for (LiteRtTensorT* out : f.op->Outputs()) {
      auto cloned_out = litert::internal::MakeClone(cloned_sg, *out);
      ASSERT_TRUE(cloned_out.HasValue());
      litert::internal::AttachOutput(*cloned_out, cloned_op);
    }
    LiteRtTensorT* cloned_zp =
        cloned_op.Inputs()[3]->Qparams().second.block_wise.zero_points;
    const float bad_zp = 0.5f;
    SetWeightsFromOwnedBuffer(
        cloned_zp->Weights(),
        litert::OwningBufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(&bad_zp), sizeof(bad_zp)));
    const litert::compiler::Op cloned(LrtGetCompilerContext(), &cloned_op);
    EXPECT_STREQ(ParseMoeExt(cloned, MoeExtSwitches{}, nullptr),
                 "zero_point_value");
  }
}

TEST(MoeExtOpTest, MoeOpHasNewFormDistinguishesPlainInt4FromExtensions) {
  // Plain 10-input INT4 (and corrupt options) stay on HEAD's parse path.
  {
    MoeFixture f;
    EXPECT_FALSE(MoeOpHasNewForm(f.Build()));
  }
  {
    MoeFixture f;
    f.corrupt_options = true;
    EXPECT_FALSE(MoeOpHasNewForm(f.Build()));
  }
  {
    MoeFixture f;
    f.empty_options = true;
    EXPECT_FALSE(MoeOpHasNewForm(f.Build()));
  }
  // INT2, INT8, 11-/12-input rotation, and unindexed extra inputs take new
  // path.
  {
    MoeFixture f;
    f.SetInt2Defaults();
    EXPECT_TRUE(MoeOpHasNewForm(f.Build()));
  }
  {
    MoeFixture f;
    f.SetInt8Defaults();
    EXPECT_TRUE(MoeOpHasNewForm(f.Build()));
  }
  {
    MoeFixture f;
    f.extra_inputs = 1;
    f.q2_index = 10;
    EXPECT_TRUE(MoeOpHasNewForm(f.Build()));
  }
  {
    MoeFixture f;
    f.extra_inputs = 1;  // 11 inputs without index
    EXPECT_TRUE(MoeOpHasNewForm(f.Build()));
  }
  {
    MoeFixture f;
    f.q1_index = 10;  // rotation key present on 10-input op
    EXPECT_TRUE(MoeOpHasNewForm(f.Build()));
  }
}

TEST(MoeExtOpTest, NativeInt2ArenaHelpersTruthTableAndWeightBytes) {
  const int32_t encodings[] = {kMoeWeightsInt4, kMoeWeightsInt2,
                               kMoeWeightsCenteredInt2, kMoeWeightsInt8, 99};
  const std::pair<int32_t, int32_t> dims[] = {
      {64, 64}, {256, 128}, {96, 64}, {64, 96},  {96, 96},  {32, 64},
      {64, 32}, {0, 64},    {64, 0},  {-64, 64}, {64, -64},
  };
  for (int32_t enc : encodings) {
    const bool is_int2 =
        enc == kMoeWeightsInt2 || enc == kMoeWeightsCenteredInt2;
    for (const auto& [m, h] : dims) {
      const bool dims_ok = m > 0 && h > 0 && (m % 64 == 0) && (h % 64 == 0);
      for (bool on_device : {false, true}) {
        for (bool enabled : {false, true}) {
          const bool want = is_int2 && dims_ok && on_device && enabled;
          EXPECT_EQ(MoeNativeInt2Arena(enc, m, h, on_device, enabled), want)
              << "enc=" << enc << " m=" << m << " h=" << h
              << " on_device=" << on_device << " enabled=" << enabled;
        }
      }
    }
  }

  constexpr int32_t kExperts = 32;
  constexpr int32_t kModel = 256;
  constexpr int32_t kHidden = 128;
  for (int piece : {0, 1, 2}) {
    const uint64_t rows =
        static_cast<uint64_t>(piece == 2 ? kModel : kHidden) * kExperts;
    const uint64_t cols = static_cast<uint64_t>(piece == 2 ? kHidden : kModel);
    const uint64_t file_int2 = rows * cols / 4;
    const uint64_t int4_bytes = rows * cols / 2;
    const uint64_t int8_bytes = rows * cols;
    for (int32_t enc : {kMoeWeightsInt2, kMoeWeightsCenteredInt2}) {
      const uint64_t native =
          MoeArenaWeightBytes(piece, kExperts, kModel, kHidden, enc, true);
      const uint64_t widened =
          MoeArenaWeightBytes(piece, kExperts, kModel, kHidden, enc, false);
      EXPECT_EQ(native, file_int2);
      EXPECT_EQ(widened, int4_bytes);
      EXPECT_EQ(native * 2, widened);
    }
    EXPECT_EQ(MoeArenaWeightBytes(piece, kExperts, kModel, kHidden,
                                  kMoeWeightsInt4, false),
              int4_bytes);
    EXPECT_EQ(MoeArenaWeightBytes(piece, kExperts, kModel, kHidden,
                                  kMoeWeightsInt4, true),
              int4_bytes);
    EXPECT_EQ(MoeArenaWeightBytes(piece, kExperts, kModel, kHidden,
                                  kMoeWeightsInt8, false),
              int8_bytes);
    EXPECT_EQ(MoeArenaWeightBytes(piece, kExperts, kModel, kHidden,
                                  kMoeWeightsInt8, true),
              int8_bytes);
  }
  EXPECT_EQ(
      MoeArenaWeightBytes(-1, kExperts, kModel, kHidden, kMoeWeightsInt2, true),
      0u);
  EXPECT_EQ(
      MoeArenaWeightBytes(3, kExperts, kModel, kHidden, kMoeWeightsInt2, true),
      0u);
  EXPECT_EQ(MoeArenaWeightBytes(0, 0, kModel, kHidden, kMoeWeightsInt2, true),
            0u);
}

}  // namespace
}  // namespace litert::nvidia
