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

#include "litert/vendors/nvidia/compiler/moe_input_rotation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/trtllm/moe_ext_reference.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_limits.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::moe_ext_reference;

std::vector<float> MakeOrthogonal(int32_t n, uint32_t seed) {
  if (n <= 1) return std::vector<float>(static_cast<size_t>(n) * n, 1.0f);
  if (n == 2) {
    const double th = 0.6 + 0.1 * static_cast<double>(seed % 7u);
    const float c = static_cast<float>(std::cos(th));
    const float s = static_cast<float>(std::sin(th));
    return {c, -s, s, c};
  }
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  const size_t sn = static_cast<size_t>(n);
  std::vector<double> q(sn * sn, 0.0);
  // Start from a cyclic shift permutation (exact orthogonal, strongly
  // non-symmetric at every n >= 3) and apply 4 random Householder reflections.
  for (size_t r = 0; r < sn; ++r) q[r * sn + ((r + 1) % sn)] = 1.0;
  for (int step = 0; step < 4; ++step) {
    std::vector<double> v(sn);
    double norm_sq = 0.0;
    for (size_t i = 0; i < sn; ++i) {
      v[i] = dist(rng);
      norm_sq += v[i] * v[i];
    }
    if (norm_sq < 1e-12) continue;
    const double scale = 2.0 / norm_sq;
    std::vector<double> next(q.size(), 0.0);
    for (size_t r = 0; r < sn; ++r) {
      double dot = 0.0;
      for (size_t k = 0; k < sn; ++k) dot += q[r * sn + k] * v[k];
      for (size_t c = 0; c < sn; ++c) {
        next[r * sn + c] = q[r * sn + c] - scale * dot * v[c];
      }
    }
    q = std::move(next);
  }
  std::vector<float> out(q.size());
  for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
  return out;
}

std::vector<float> TransposeMatrix(const std::vector<float>& mat, int32_t n) {
  std::vector<float> out(mat.size());
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = 0; c < n; ++c) {
      out[static_cast<size_t>(c) * n + r] = mat[static_cast<size_t>(r) * n + c];
    }
  }
  return out;
}

void ExpectNonSymmetric(const std::vector<float>& mat, int32_t n) {
  if (n <= 1) return;
  float max_asym = 0.0f;
  for (int32_t r = 0; r < n; ++r) {
    for (int32_t c = r + 1; c < n; ++c) {
      max_asym =
          std::max(max_asym, std::fabs(mat[static_cast<size_t>(r) * n + c] -
                                       mat[static_cast<size_t>(c) * n + r]));
    }
  }
  EXPECT_GT(max_asym, 1e-2f)
      << "n=" << n << " size=" << mat.size() << " m00=" << mat[0]
      << " m01=" << mat[1] << " m10=" << mat[n];
}

enum class WeightKind {
  kFloat32,
  kFloat16,
  kInt8PerAxisDim0,
  kInt8PerAxisDim1,
  kInt8PerTensor,
  kInt4PerAxisDim0,
  kInt4PerTensor,
  kInt2PerAxis,
  kInt8Blockwise,
};

enum class MatrixPattern {
  kOrthogonal,
  kRandom,
  kUnitNormNonOrthogonal,
  kOrthogonalWithDuplicateRow,
};

std::vector<float> MakeFactorValues(int32_t n, MatrixPattern pattern,
                                    uint32_t seed) {
  if (pattern == MatrixPattern::kOrthogonal) {
    return MakeOrthogonal(n, seed);
  }
  const size_t sn = static_cast<size_t>(n);
  if (pattern == MatrixPattern::kOrthogonalWithDuplicateRow) {
    std::vector<float> mat = MakeOrthogonal(n, seed);
    if (n >= 2) {
      // Overwrite row 1 (outside the 8 evenly spaced sampled rows for n >= 16)
      // with row 0 so ||q_0|| = 1 and all 8 sampled rows stay pairwise
      // orthogonal, while |q_0 . q_1| == 1 violates orthogonality.
      std::copy(mat.begin(), mat.begin() + sn, mat.begin() + sn);
    }
    return mat;
  }
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> mat(sn * sn);
  for (float& v : mat) v = dist(rng);
  if (pattern == MatrixPattern::kUnitNormNonOrthogonal) {
    for (size_t r = 0; r < sn; ++r) {
      double norm_sq = 0.0;
      for (size_t c = 0; c < sn; ++c) {
        mat[r * sn + c] += 0.2f;
        const double v = mat[r * sn + c];
        norm_sq += v * v;
      }
      const double inv = 1.0 / std::sqrt(norm_sq);
      for (size_t c = 0; c < sn; ++c) {
        mat[r * sn + c] = static_cast<float>(mat[r * sn + c] * inv);
      }
    }
  }
  return mat;
}

struct ChainFixture {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  std::vector<std::vector<uint8_t>> scratch_bufs;

  int32_t rows = 2;
  int32_t d = 16;
  int32_t m = 8;
  bool two_stage = true;
  bool one_stage_rank2 = true;
  LiteRtElementType act_type = kLiteRtElementTypeFloat32;
  WeightKind w1_kind = WeightKind::kInt8PerAxisDim0;
  WeightKind w2_kind = WeightKind::kInt8PerAxisDim0;
  MatrixPattern w1_pattern = MatrixPattern::kOrthogonal;
  MatrixPattern w2_pattern = MatrixPattern::kOrthogonal;
  int64_t zp_offset = 0;
  bool bad_scale = false;
  bool non_const_weight = false;
  bool fc1_bias = false;
  bool fc1_relu = false;
  bool fc1_asymmetric = false;
  bool fc1_keep_num_dims = true;
  bool bad_perm1 = false;
  bool bad_perm2 = false;
  bool int64_perm = false;
  bool bad_out_shape = false;
  bool identity_reshape = false;
  bool non_const_shape = false;
  bool extra_consumer_on_fc1 = false;
  bool internal_in_graph_outputs = false;

  LiteRtOpT* first_reshape = nullptr;
  LiteRtTensorT* internal_fc1_out = nullptr;
  std::vector<float> q2_expected;
  std::vector<float> q1_expected;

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

  LiteRtTensorT& MakeFactorWeight(const std::string& name, int32_t n,
                                  WeightKind kind, MatrixPattern pattern,
                                  uint32_t seed,
                                  std::vector<float>* decoded_out) {
    const std::vector<float> raw = MakeFactorValues(n, pattern, seed);
    if (pattern == MatrixPattern::kOrthogonal) {
      ExpectNonSymmetric(raw, n);
    }
    const size_t count = static_cast<size_t>(n) * n;

    if (non_const_weight) {
      return MakeTensor(name, kLiteRtElementTypeFloat32, {n, n});
    }
    if (kind == WeightKind::kFloat32) {
      std::vector<uint8_t> bytes(count * sizeof(float));
      std::memcpy(bytes.data(), raw.data(), bytes.size());
      *decoded_out = raw;
      return MakeConst(name, kLiteRtElementTypeFloat32, {n, n}, bytes);
    }
    if (kind == WeightKind::kFloat16) {
      std::vector<uint8_t> bytes(count * sizeof(uint16_t));
      decoded_out->resize(count);
      for (size_t i = 0; i < count; ++i) {
        const uint16_t h = ref::FloatToHalfBits(raw[i]);
        std::memcpy(bytes.data() + i * 2, &h, sizeof(h));
        (*decoded_out)[i] = ref::HalfBitsToFloat(h);
      }
      return MakeConst(name, kLiteRtElementTypeFloat16, {n, n}, bytes);
    }

    const bool is_int4 = kind == WeightKind::kInt4PerAxisDim0 ||
                         kind == WeightKind::kInt4PerTensor;
    const bool is_int2 = kind == WeightKind::kInt2PerAxis;
    const int q_min = is_int4 ? -8 : (is_int2 ? -2 : -127);
    const int q_max = is_int4 ? 7 : (is_int2 ? 1 : 127);
    const float max_q = is_int4 ? 7.0f : (is_int2 ? 1.0f : 127.0f);

    std::vector<int32_t> qvals(count, 0);
    std::vector<float> scales(n, 0.0f);
    std::vector<int64_t> zps(n, 0);
    float tensor_scale = 0.0f;
    int64_t tensor_zp = zp_offset;

    const bool per_tensor = kind == WeightKind::kInt8PerTensor ||
                            kind == WeightKind::kInt4PerTensor;
    const int32_t qdim = kind == WeightKind::kInt8PerAxisDim1 ? 1 : 0;

    if (per_tensor) {
      float max_abs = 0.0f;
      for (float v : raw) max_abs = std::max(max_abs, std::fabs(v));
      tensor_scale = bad_scale ? 0.0f : std::max(max_abs / max_q, 1e-4f);
      decoded_out->resize(count);
      for (size_t i = 0; i < count; ++i) {
        int q = static_cast<int>(
                    std::lround(raw[i] / std::max(tensor_scale, 1e-4f))) +
                static_cast<int>(tensor_zp);
        q = std::clamp(q, q_min, q_max);
        qvals[i] = q;
        (*decoded_out)[i] = static_cast<float>(
            (static_cast<double>(q) - static_cast<double>(tensor_zp)) *
            static_cast<double>(tensor_scale));
      }
    } else {
      for (int32_t ch = 0; ch < n; ++ch) {
        float max_abs = 0.0f;
        for (int32_t k = 0; k < n; ++k) {
          const size_t idx = qdim == 0 ? static_cast<size_t>(ch) * n + k
                                       : static_cast<size_t>(k) * n + ch;
          max_abs = std::max(max_abs, std::fabs(raw[idx]));
        }
        scales[ch] =
            bad_scale && ch == 0 ? 0.0f : std::max(max_abs / max_q, 1e-4f);
        zps[ch] = zp_offset != 0 ? (zp_offset + (ch % 3) - 1) : 0;
      }
      decoded_out->resize(count);
      for (int32_t r = 0; r < n; ++r) {
        for (int32_t c = 0; c < n; ++c) {
          const size_t idx = static_cast<size_t>(r) * n + c;
          const int32_t ch = qdim == 0 ? r : c;
          int q = static_cast<int>(
                      std::lround(raw[idx] / std::max(scales[ch], 1e-4f))) +
                  static_cast<int>(zps[ch]);
          q = std::clamp(q, q_min, q_max);
          qvals[idx] = q;
          (*decoded_out)[idx] = static_cast<float>(
              (static_cast<double>(q) - static_cast<double>(zps[ch])) *
              static_cast<double>(scales[ch]));
        }
      }
    }

    std::vector<uint8_t> bytes;
    LiteRtElementType elem_type = kLiteRtElementTypeInt8;
    if (is_int4) {
      elem_type = kLiteRtElementTypeInt4;
      bytes.assign((count + 1) / 2, 0);
      for (size_t i = 0; i < count; ++i) {
        const uint8_t nib = static_cast<uint8_t>(qvals[i] & 0xf);
        bytes[i / 2] |= static_cast<uint8_t>(nib << ((i & 1u) * 4u));
      }
    } else if (is_int2) {
      elem_type = kLiteRtElementTypeInt2;
      bytes.assign((count + 3) / 4, 0);
      for (size_t i = 0; i < count; ++i) {
        const uint8_t code = static_cast<uint8_t>(qvals[i] & 0x3);
        bytes[i / 4] |= static_cast<uint8_t>(code << ((i & 3u) * 2u));
      }
    } else {
      bytes.resize(count);
      for (size_t i = 0; i < count; ++i) {
        bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(qvals[i]));
      }
    }

    auto& w = MakeConst(name, elem_type, {n, n}, bytes);
    if (kind == WeightKind::kInt8Blockwise) {
      std::vector<uint8_t> sb(n * sizeof(float), 0);
      auto& st = MakeConst(name + "_bs", kLiteRtElementTypeFloat32, {n, 1}, sb);
      w.SetQarams(MakeBlockWiseQuantization(&st, nullptr, 32));
    } else if (per_tensor) {
      w.SetQarams(MakePerTensorQuantization(tensor_scale, tensor_zp));
    } else {
      w.SetQarams(MakePerChannelQuantization(
          scales, zps, qdim, [&](size_t sz) -> uint8_t* {
            scratch_bufs.emplace_back(sz, 0);
            return scratch_bufs.back().data();
          }));
    }
    return w;
  }

  LiteRtOpT& AddReshape(LiteRtTensorT& in, std::vector<int32_t> out_dims,
                        const std::string& name, bool dynamic_shape = false) {
    auto& out = MakeTensor(name + "_out", act_type, out_dims);
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&in, op);
    if (dynamic_shape) {
      auto& sh = MakeTensor(name + "_shape", kLiteRtElementTypeInt32,
                            {static_cast<int32_t>(out_dims.size())});
      litert::internal::AttachInput(&sh, op);
    } else {
      std::vector<uint8_t> sb(out_dims.size() * sizeof(int32_t));
      std::memcpy(sb.data(), out_dims.data(), sb.size());
      auto& sh = MakeConst(name + "_shape", kLiteRtElementTypeInt32,
                           {static_cast<int32_t>(out_dims.size())}, sb);
      litert::internal::AttachInput(&sh, op);
    }
    litert::internal::AttachOutput(&out, op);
    return op;
  }

  LiteRtOpT& AddFc(LiteRtTensorT& in, LiteRtTensorT& w,
                   std::vector<int32_t> out_dims, const std::string& name,
                   bool with_bias, bool with_relu, bool asymmetric,
                   bool keep_num_dims) {
    auto& out = MakeTensor(name + "_out", act_type, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&w, op);
    if (with_bias) {
      std::vector<uint8_t> bb(d * sizeof(float), 0);
      auto& b = MakeConst(name + "_bias", kLiteRtElementTypeFloat32, {d}, bb);
      litert::internal::AttachInput(&b, op);
    }
    litert::internal::AttachOutput(&out, op);
    tflite::FullyConnectedOptionsT opts;
    opts.fused_activation_function = with_relu
                                         ? tflite::ActivationFunctionType_RELU
                                         : tflite::ActivationFunctionType_NONE;
    opts.weights_format = tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
    opts.keep_num_dims = keep_num_dims;
    opts.asymmetric_quantize_inputs = asymmetric;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    return op;
  }

  LiteRtOpT& AddTranspose(LiteRtTensorT& in, std::vector<int32_t> perm,
                          std::vector<int32_t> out_dims,
                          const std::string& name) {
    auto& out = MakeTensor(name + "_out", act_type, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflTranspose);
    litert::internal::AttachInput(&in, op);
    if (int64_perm) {
      std::vector<int64_t> p64(perm.begin(), perm.end());
      std::vector<uint8_t> pb(p64.size() * sizeof(int64_t));
      std::memcpy(pb.data(), p64.data(), pb.size());
      auto& pt = MakeConst(name + "_perm", kLiteRtElementTypeInt64,
                           {static_cast<int32_t>(p64.size())}, pb);
      litert::internal::AttachInput(&pt, op);
    } else {
      std::vector<uint8_t> pb(perm.size() * sizeof(int32_t));
      std::memcpy(pb.data(), perm.data(), pb.size());
      auto& pt = MakeConst(name + "_perm", kLiteRtElementTypeInt32,
                           {static_cast<int32_t>(perm.size())}, pb);
      litert::internal::AttachInput(&pt, op);
    }
    litert::internal::AttachOutput(&out, op);
    return op;
  }

  litert::compiler::Op Build(std::unordered_set<LiteRtTensor>* graph_outputs) {
    sg = &model.EmplaceSubgraph();
    const int32_t dim = m * d;
    auto& x = MakeTensor("x", act_type, {1, rows, dim});
    sg->Inputs().push_back(&x);

    std::vector<int32_t> r1_dims;
    if (identity_reshape) {
      r1_dims = {1, rows, dim};
    } else if (!two_stage && one_stage_rank2) {
      r1_dims = {rows * m, d};
    } else {
      r1_dims = {1, rows, m, d};
    }

    auto& r1 = AddReshape(x, r1_dims, "r1", non_const_shape);
    first_reshape = &r1;
    auto& w1 = MakeFactorWeight("w1", identity_reshape ? dim : d, w1_kind,
                                w1_pattern, 101, &q2_expected);
    auto& fc1 = AddFc(*r1.Outputs()[0], w1, r1_dims, "fc1", fc1_bias, fc1_relu,
                      fc1_asymmetric, fc1_keep_num_dims);
    internal_fc1_out = fc1.Outputs()[0];

    if (extra_consumer_on_fc1) {
      auto& extra_out = MakeTensor("extra_out", act_type, r1_dims);
      auto& extra = sg->EmplaceOp();
      extra.SetOpCode(kLiteRtOpCodeTflRelu);
      litert::internal::AttachInput(fc1.Outputs()[0], extra);
      litert::internal::AttachOutput(&extra_out, extra);
    }

    LiteRtTensorT* pre_final = fc1.Outputs()[0];
    if (two_stage) {
      const std::vector<int32_t> perm1 = bad_perm1
                                             ? std::vector<int32_t>{0, 2, 1, 3}
                                             : std::vector<int32_t>{0, 1, 3, 2};
      const std::vector<int32_t> tr1_dims =
          bad_perm1 ? std::vector<int32_t>{1, m, rows, d}
                    : std::vector<int32_t>{1, rows, d, m};
      auto& tr1 = AddTranspose(*fc1.Outputs()[0], perm1, tr1_dims, "tr1");
      auto& w2 =
          MakeFactorWeight("w2", m, w2_kind, w2_pattern, 202, &q1_expected);
      auto& fc2 = AddFc(*tr1.Outputs()[0], w2, tr1_dims, "fc2", false, false,
                        false, true);
      const std::vector<int32_t> perm2 = bad_perm2
                                             ? std::vector<int32_t>{0, 1, 2, 3}
                                             : std::vector<int32_t>{0, 1, 3, 2};
      auto& tr2 = AddTranspose(*fc2.Outputs()[0], perm2, r1_dims, "tr2");
      pre_final = tr2.Outputs()[0];
    }

    const std::vector<int32_t> final_dims =
        bad_out_shape ? std::vector<int32_t>{rows, dim}
                      : std::vector<int32_t>{1, rows, dim};
    auto& r2 = AddReshape(*pre_final, final_dims, "r2");
    sg->Outputs().push_back(r2.Outputs()[0]);
    if (graph_outputs != nullptr) {
      graph_outputs->insert(r2.Outputs()[0]);
      if (internal_in_graph_outputs) {
        graph_outputs->insert(internal_fc1_out);
      }
    }
    return litert::compiler::Op(LrtGetCompilerContext(), first_reshape);
  }
};

TEST(MoeInputRotationTest, AcceptsTwoStageAcrossAllWeightTypesAndZeroPoints) {
  const std::vector<WeightKind> kinds = {
      WeightKind::kFloat32,         WeightKind::kFloat16,
      WeightKind::kInt8PerAxisDim0, WeightKind::kInt8PerAxisDim1,
      WeightKind::kInt8PerTensor,   WeightKind::kInt4PerAxisDim0,
      WeightKind::kInt4PerTensor,
  };
  for (WeightKind kind : kinds) {
    for (int64_t zp : {int64_t{0}, int64_t{2}}) {
      ChainFixture f;
      f.w1_kind = kind;
      f.w2_kind = kind;
      f.zp_offset = zp;
      std::unordered_set<LiteRtTensor> outs;
      const auto op = f.Build(&outs);
      const auto chain = MatchKroneckerRotationChain(op, &outs);
      ASSERT_TRUE(chain.has_value());
      EXPECT_EQ(chain->ops.size(), 6u);
      EXPECT_TRUE(chain->two_stage);
      EXPECT_EQ(chain->rows, 2);
      EXPECT_EQ(chain->dim, 128);
      EXPECT_EQ(chain->d, 16);
      EXPECT_EQ(chain->m, 8);
      EXPECT_NE(chain->q2, nullptr);
      EXPECT_NE(chain->q1, nullptr);

      int32_t d_read = 0, m_read = 0;
      std::vector<float> q2_read, q1_read;
      ASSERT_TRUE(ReadKroneckerFactorMatrix(
          litert::compiler::Tensor(LrtGetCompilerContext(), chain->q2), &d_read,
          &q2_read));
      ASSERT_TRUE(ReadKroneckerFactorMatrix(
          litert::compiler::Tensor(LrtGetCompilerContext(), chain->q1), &m_read,
          &q1_read));
      EXPECT_EQ(d_read, 16);
      EXPECT_EQ(m_read, 8);
      ASSERT_EQ(q2_read.size(), f.q2_expected.size());
      ASSERT_EQ(q1_read.size(), f.q1_expected.size());
      for (size_t i = 0; i < q2_read.size(); ++i) {
        EXPECT_FLOAT_EQ(q2_read[i], f.q2_expected[i]);
      }
      for (size_t i = 0; i < q1_read.size(); ++i) {
        EXPECT_FLOAT_EQ(q1_read[i], f.q1_expected[i]);
      }
    }
  }
}

TEST(MoeInputRotationTest, AcceptsOneStageRank2AndRank4AndInt64PermAndFp16Act) {
  for (bool rank2 : {true, false}) {
    ChainFixture f;
    f.two_stage = false;
    f.one_stage_rank2 = rank2;
    f.fc1_keep_num_dims = !rank2;  // rank-2 allows keep_num_dims=false
    f.rows = 4;
    f.d = 32;
    f.m = 4;
    std::unordered_set<LiteRtTensor> outs;
    const auto chain = MatchKroneckerRotationChain(f.Build(&outs), &outs);
    ASSERT_TRUE(chain.has_value());
    EXPECT_EQ(chain->ops.size(), 3u);
    EXPECT_FALSE(chain->two_stage);
    EXPECT_EQ(chain->rows, 4);
    EXPECT_EQ(chain->dim, 128);
    EXPECT_EQ(chain->d, 32);
    EXPECT_EQ(chain->m, 4);
    EXPECT_NE(chain->q2, nullptr);
    EXPECT_EQ(chain->q1, nullptr);
  }
  {
    ChainFixture f;
    f.int64_perm = true;
    f.act_type = kLiteRtElementTypeFloat16;
    f.rows = 128;
    std::unordered_set<LiteRtTensor> outs;
    const auto chain = MatchKroneckerRotationChain(f.Build(&outs), &outs);
    ASSERT_TRUE(chain.has_value());
    EXPECT_TRUE(chain->two_stage);
    EXPECT_EQ(chain->rows, 128);
  }
}

TEST(MoeInputRotationTest, NonSymmetricFactorsAndTransposeControl) {
  ChainFixture f;
  f.rows = 2;
  f.d = 16;
  f.m = 8;
  f.w1_kind = WeightKind::kInt8PerAxisDim0;
  f.w2_kind = WeightKind::kInt8PerAxisDim0;
  f.zp_offset = 3;
  std::unordered_set<LiteRtTensor> outs;
  const auto chain = MatchKroneckerRotationChain(f.Build(&outs), &outs);
  ASSERT_TRUE(chain.has_value());

  std::vector<float> q2, q1;
  ASSERT_TRUE(ReadKroneckerFactorMatrix(
      litert::compiler::Tensor(LrtGetCompilerContext(), chain->q2), nullptr,
      &q2));
  ASSERT_TRUE(ReadKroneckerFactorMatrix(
      litert::compiler::Tensor(LrtGetCompilerContext(), chain->q1), nullptr,
      &q1));
  ExpectNonSymmetric(q2, f.d);
  ExpectNonSymmetric(q1, f.m);

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(f.rows) * f.m * f.d);
  for (float& v : x) v = dist(rng);

  std::vector<float> y = x;
  ref::RotateHiddenFp32(y.data(), f.rows, f.m * f.d, f.d, q2.data(), q1.data());

  const std::vector<float> q2_t = TransposeMatrix(q2, f.d);
  std::vector<float> y_q2_t = x;
  ref::RotateHiddenFp32(y_q2_t.data(), f.rows, f.m * f.d, f.d, q2_t.data(),
                        q1.data());
  float max_diff_q2 = 0.0f;
  for (size_t i = 0; i < y.size(); ++i) {
    max_diff_q2 = std::max(max_diff_q2, std::fabs(y[i] - y_q2_t[i]));
  }
  EXPECT_GT(max_diff_q2, 0.1f);

  const std::vector<float> q1_t = TransposeMatrix(q1, f.m);
  std::vector<float> y_q1_t = x;
  ref::RotateHiddenFp32(y_q1_t.data(), f.rows, f.m * f.d, f.d, q2.data(),
                        q1_t.data());
  float max_diff_q1 = 0.0f;
  for (size_t i = 0; i < y.size(); ++i) {
    max_diff_q1 = std::max(max_diff_q1, std::fabs(y[i] - y_q1_t[i]));
  }
  EXPECT_GT(max_diff_q1, 0.1f);
}

TEST(MoeInputRotationTest, RejectsInvalidChainsAndNonSquarePublicFormFcs) {
  // Reject non-square rank-3 public-model FC ([O, I] with O != I).
  {
    LiteRtModelT model;
    auto& sg = model.EmplaceSubgraph();
    auto& x = sg.EmplaceTensor();
    x.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 64}));
    auto& r1_out = sg.EmplaceTensor();
    r1_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 64}));
    auto& r1 = sg.EmplaceOp();
    r1.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&x, r1);
    litert::internal::AttachOutput(&r1_out, r1);

    const std::vector<uint8_t> wbuf(32 * 64, 1);
    auto& w = sg.EmplaceTensor();
    w.SetType(MakeRankedTensorType(kLiteRtElementTypeInt8, {32, 64}));
    SetWeightsFromOwnedBuffer(
        w.Weights(),
        litert::OwningBufferRef<uint8_t>(
            static_cast<const uint8_t*>(wbuf.data()), wbuf.size()));
    w.SetQarams(MakePerTensorQuantization(0.1f, 0));
    auto& fc_out = sg.EmplaceTensor();
    fc_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 32}));
    auto& fc = sg.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    litert::internal::AttachInput(&r1_out, fc);
    litert::internal::AttachInput(&w, fc);
    litert::internal::AttachOutput(&fc_out, fc);
    tflite::FullyConnectedOptionsT opts;
    opts.keep_num_dims = true;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(fc, std::move(u));

    auto& r2_out = sg.EmplaceTensor();
    r2_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 32}));
    auto& r2 = sg.EmplaceOp();
    r2.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&fc_out, r2);
    litert::internal::AttachOutput(&r2_out, r2);

    EXPECT_FALSE(MatchKroneckerRotationChain(
                     litert::compiler::Op(LrtGetCompilerContext(), &r1))
                     .has_value());
  }

  auto expect_rejected = [](const char* label, auto mutate) {
    SCOPED_TRACE(label);
    ChainFixture f;
    mutate(f);
    std::unordered_set<LiteRtTensor> outs;
    EXPECT_FALSE(
        MatchKroneckerRotationChain(f.Build(&outs), &outs).has_value());
  };

  expect_rejected("fc1_bias", [](ChainFixture& f) { f.fc1_bias = true; });
  expect_rejected("fc1_relu", [](ChainFixture& f) { f.fc1_relu = true; });
  expect_rejected("fc1_asymmetric",
                  [](ChainFixture& f) { f.fc1_asymmetric = true; });
  expect_rejected("fc1_keep_num_dims",
                  [](ChainFixture& f) { f.fc1_keep_num_dims = false; });
  expect_rejected("bad_perm1", [](ChainFixture& f) { f.bad_perm1 = true; });
  expect_rejected("bad_perm2", [](ChainFixture& f) { f.bad_perm2 = true; });
  expect_rejected("bad_out_shape",
                  [](ChainFixture& f) { f.bad_out_shape = true; });
  expect_rejected("identity_reshape", [](ChainFixture& f) {
    f.two_stage = false;
    f.identity_reshape = true;
  });
  // Squeezed batch without splitting last dim ([1, rows, D] -> [rows, D]) must
  // also be rejected so plain square linear projections never match.
  expect_rejected("squeezed_no_split", [](ChainFixture& f) {
    f.two_stage = false;
    f.one_stage_rank2 = true;
    f.d = 128;
    f.m = 1;
  });
  expect_rejected("non_const_shape",
                  [](ChainFixture& f) { f.non_const_shape = true; });
  expect_rejected("non_const_weight",
                  [](ChainFixture& f) { f.non_const_weight = true; });
  expect_rejected("bad_scale", [](ChainFixture& f) { f.bad_scale = true; });
  expect_rejected("kInt2PerAxis", [](ChainFixture& f) {
    f.w1_kind = WeightKind::kInt2PerAxis;
  });
  expect_rejected("kInt8Blockwise", [](ChainFixture& f) {
    f.w1_kind = WeightKind::kInt8Blockwise;
  });
  expect_rejected("extra_consumer_on_fc1",
                  [](ChainFixture& f) { f.extra_consumer_on_fc1 = true; });
  expect_rejected("internal_in_graph_outputs",
                  [](ChainFixture& f) { f.internal_in_graph_outputs = true; });
  expect_rejected("act_int32", [](ChainFixture& f) {
    f.act_type = kLiteRtElementTypeInt32;
  });
}

TEST(MoeInputRotationTest, RejectsLargeNonOrthogonalFactorsAbovePrologueLimit) {
  // Random INT8 per-channel 2048x2048 projection with m=4 (1-stage): above the
  // fused prologue limit and not orthogonal, so it must lower as ordinary FC.
  {
    ChainFixture f;
    f.two_stage = false;
    f.one_stage_rank2 = false;
    f.rows = 1;
    f.d = 2048;
    f.m = 4;
    f.w1_kind = WeightKind::kInt8PerAxisDim0;
    f.w1_pattern = MatrixPattern::kRandom;
    std::unordered_set<LiteRtTensor> outs;
    EXPECT_FALSE(
        MatchKroneckerRotationChain(f.Build(&outs), &outs).has_value());
  }

  constexpr int32_t kLargeFactor =
      kLiteRtNvidiaRotatedLinearPrologueMaxFactor + 64;

  // Unit-norm rows that are not mutually orthogonal must be rejected.
  {
    ChainFixture f;
    f.two_stage = false;
    f.one_stage_rank2 = true;
    f.fc1_keep_num_dims = false;
    f.rows = 1;
    f.d = kLargeFactor;
    f.m = 2;
    f.w1_kind = WeightKind::kFloat32;
    f.w1_pattern = MatrixPattern::kUnitNormNonOrthogonal;
    std::unordered_set<LiteRtTensor> outs;
    EXPECT_FALSE(
        MatchKroneckerRotationChain(f.Build(&outs), &outs).has_value());
  }

  // Orthogonal sampled rows with one non-orthogonal non-sampled row must fail.
  {
    ChainFixture f;
    f.two_stage = false;
    f.one_stage_rank2 = true;
    f.fc1_keep_num_dims = false;
    f.rows = 1;
    f.d = kLargeFactor;
    f.m = 2;
    f.w1_kind = WeightKind::kFloat32;
    f.w1_pattern = MatrixPattern::kOrthogonalWithDuplicateRow;
    std::unordered_set<LiteRtTensor> outs;
    EXPECT_FALSE(
        MatchKroneckerRotationChain(f.Build(&outs), &outs).has_value());
  }

  // Two-stage chain with d <= limit and non-orthogonal m > limit must fail.
  {
    ChainFixture f;
    f.two_stage = true;
    f.rows = 1;
    f.d = 16;
    f.m = kLargeFactor;
    f.w1_kind = WeightKind::kInt8PerAxisDim0;
    f.w2_kind = WeightKind::kInt8PerAxisDim0;
    f.w2_pattern = MatrixPattern::kRandom;
    std::unordered_set<LiteRtTensor> outs;
    EXPECT_FALSE(
        MatchKroneckerRotationChain(f.Build(&outs), &outs).has_value());
  }
}

TEST(MoeInputRotationTest,
     AcceptsLargeOrthogonalFactorsAndAllFactorsAtPrologueLimit) {
  constexpr int32_t kLargeFactor =
      kLiteRtNvidiaRotatedLinearPrologueMaxFactor + 64;

  // Factors above the prologue limit still match when orthogonal (FP32 & INT8).
  for (WeightKind kind : {WeightKind::kFloat32, WeightKind::kInt8PerAxisDim0}) {
    SCOPED_TRACE(static_cast<int>(kind));
    {
      ChainFixture f;
      f.two_stage = false;
      f.one_stage_rank2 = true;
      f.fc1_keep_num_dims = false;
      f.rows = 1;
      f.d = kLargeFactor;
      f.m = 2;
      f.w1_kind = kind;
      f.w1_pattern = MatrixPattern::kOrthogonal;
      std::unordered_set<LiteRtTensor> outs;
      const auto chain = MatchKroneckerRotationChain(f.Build(&outs), &outs);
      ASSERT_TRUE(chain.has_value());
      EXPECT_FALSE(chain->two_stage);
      EXPECT_EQ(chain->d, kLargeFactor);
      EXPECT_EQ(chain->m, 2);
    }
    {
      ChainFixture f;
      f.two_stage = true;
      f.rows = 1;
      f.d = 16;
      f.m = kLargeFactor;
      f.w1_kind = kind;
      f.w2_kind = kind;
      f.w2_pattern = MatrixPattern::kOrthogonal;
      std::unordered_set<LiteRtTensor> outs;
      const auto chain = MatchKroneckerRotationChain(f.Build(&outs), &outs);
      ASSERT_TRUE(chain.has_value());
      EXPECT_TRUE(chain->two_stage);
      EXPECT_EQ(chain->d, 16);
      EXPECT_EQ(chain->m, kLargeFactor);
    }
  }

  // At or below the fused prologue limit, matching is unchanged from base.
  {
    ChainFixture f;
    f.two_stage = false;
    f.one_stage_rank2 = true;
    f.fc1_keep_num_dims = false;
    f.rows = 1;
    f.d = kLiteRtNvidiaRotatedLinearPrologueMaxFactor;
    f.m = 2;
    f.w1_kind = WeightKind::kInt8PerAxisDim0;
    f.w1_pattern = MatrixPattern::kRandom;
    std::unordered_set<LiteRtTensor> outs;
    const auto chain = MatchKroneckerRotationChain(f.Build(&outs), &outs);
    ASSERT_TRUE(chain.has_value());
    EXPECT_EQ(chain->d, kLiteRtNvidiaRotatedLinearPrologueMaxFactor);
  }
}

}  // namespace
}  // namespace litert::nvidia
