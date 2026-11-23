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

#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"

#include <cmath>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"

namespace litert::ml_drift {
namespace {

using ::testing::Combine;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

MATCHER_P2(FloatNearWithRelativeTolerance, abs_tolerance, rel_tolerance,
           absl::StrCat("is within ", abs_tolerance, " + ", rel_tolerance,
                        " * |expected| of expected")) {
  const float actual = std::get<0>(arg);
  const float expected = std::get<1>(arg);
  const float diff = std::abs(actual - expected);
  *result_listener << "which is " << diff << " from " << expected;
  return diff <= abs_tolerance + rel_tolerance * std::abs(expected);
}

float ApplyMoeGatedActivation(float gate, float up,
                              ir::MoeExpertsAttributes::Activation activation,
                              float gate_softcap, float up_softcap) {
  float act = 0.0f;
  if (activation == ir::MoeExpertsAttributes::Activation::kSilu) {
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    if (gate_softcap > 0.0f) {
      act = (std::tanh(gate / gate_softcap) * gate_softcap) * sig;
    } else {
      act = gate * sig;
    }
  } else {
    const float inner = 0.7978845608f * (gate + 0.044715f * gate * gate * gate);
    act = 0.5f * gate * (1.0f + std::tanh(inner));
  }
  if (up_softcap > 0.0f) {
    up = std::tanh(up / up_softcap) * up_softcap;
  }
  return act * up;
}

// Computes exact CPU reference for packed-groups MoE.
// Matches `CreateExpertsRemapOp` + `CreateScaleWithBatchIdsFromPacked`
// semantics: out-of-range expert IDs (`< 0` or `>= num_experts`) and duplicate
// expert IDs within the same token (beyond the first occurrence) are skipped.
std::vector<float> ComputeMoeReference(
    const std::vector<float>& src, const std::vector<float>& top_weights,
    const std::vector<int>& top_indices, const std::vector<float>& gate_w,
    const std::vector<float>& ff1_w, const std::vector<float>& linear_w,
    const std::vector<float>& per_expert_scale, int sequence_size,
    int num_experts, int num_active_experts, int model_dim, int hidden_dim,
    ir::MoeExpertsAttributes::Activation activation =
        ir::MoeExpertsAttributes::Activation::kSilu,
    float gate_softcap = 0.0f, float up_softcap = 0.0f) {
  std::vector<float> out(sequence_size * model_dim, 0.0f);
  for (int t = 0; t < sequence_size; ++t) {
    std::vector<bool> seen_expert(num_experts, false);
    for (int ae = 0; ae < num_active_experts; ++ae) {
      const int expert_id = top_indices[t * num_active_experts + ae];
      if (expert_id < 0 || expert_id >= num_experts) {
        continue;
      }
      if (seen_expert[expert_id]) {
        continue;
      }
      seen_expert[expert_id] = true;

      std::vector<float> hidden(hidden_dim, 0.0f);
      for (int h = 0; h < hidden_dim; ++h) {
        float gate_acc = 0.0f;
        float ff1_acc = 0.0f;
        for (int d = 0; d < model_dim; ++d) {
          const float x = src[t * model_dim + d];
          const int w_idx =
              (h * num_experts + expert_id) * model_dim + d;
          gate_acc += x * gate_w[w_idx];
          ff1_acc += x * ff1_w[w_idx];
        }
        hidden[h] = ApplyMoeGatedActivation(gate_acc, ff1_acc, activation,
                                            gate_softcap, up_softcap);
      }

      const float combined_scale = per_expert_scale[expert_id] *
                                   top_weights[t * num_active_experts + ae];
      for (int d = 0; d < model_dim; ++d) {
        float lin_acc = 0.0f;
        for (int h = 0; h < hidden_dim; ++h) {
          const int w_idx =
              (d * num_experts + expert_id) * hidden_dim + h;
          lin_acc += hidden[h] * linear_w[w_idx];
        }
        out[t * model_dim + d] += lin_acc * combined_scale;
      }
    }
  }
  return out;
}

class MoeExpertsKernelGpuTest
    : public ::testing::Test,
      public ::testing::WithParamInterface<
          std::tuple<::ml_drift::CalculationsPrecision,
                     ::ml_drift::TensorStorageType>> {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type)) {
      GTEST_SKIP() << "Unsupported data type: "
                   << ::ml_drift::ToString(data_type)
                   << " storage type: " << ::ml_drift::ToString(storage());
    }
  }

 protected:
  ::ml_drift::CalculationsPrecision precision() const {
    return std::get<0>(GetParam());
  }
  ::ml_drift::TensorStorageType storage() const {
    return std::get<1>(GetParam());
  }
};

absl::Status RunMoeKernelGpuTest(
    ::ml_drift::TestExecutionEnvironment& env,
    ::ml_drift::CalculationsPrecision precision,
    ::ml_drift::TensorStorageType storage, int sequence_size, int num_experts,
    int num_active_experts, int model_dim, int hidden_dim,
    const std::vector<int>& top_indices_data, bool expect_packed_reduction,
    ir::MoeExpertsAttributes::Activation activation =
        ir::MoeExpertsAttributes::Activation::kSilu,
    float gate_softcap = 0.0f, float up_softcap = 0.0f,
    float src_amplitude = 0.5f, float gate_bias_offset = 0.0f) {
  const ::ml_drift::GpuInfo& gpu_info = env.GetGpuInfo();
  ::ml_drift::GpuModelBuilder builder(gpu_info, {}, precision, storage);
  const ::ml_drift::DataType data_type =
      ::ml_drift::DeduceDataTypeFromPrecision(precision);

  const ::ml_drift::BHWC src_shape(1, 1, sequence_size, model_dim);
  const ::ml_drift::BHWC route_shape(1, 1, sequence_size, num_active_experts);
  const ::ml_drift::BHWC gate_shape(hidden_dim, num_experts, 1, model_dim);
  const ::ml_drift::BHWC linear_shape(model_dim, num_experts, 1, hidden_dim);
  const ::ml_drift::BHWC scale_shape(1, 1, 1, num_experts);

  auto src = builder.AddTensor(src_shape, data_type);
  auto top_weights = builder.AddTensor(route_shape, data_type);
  auto top_indices_float = builder.AddTensor(route_shape, data_type);
  auto top_indices =
      builder.Cast(top_indices_float, ::ml_drift::DataType::kInt32);
  auto gate_w = builder.AddTensor(gate_shape, data_type);
  auto ff1_w = builder.AddTensor(gate_shape, data_type);
  auto linear_w = builder.AddTensor(linear_shape, data_type);
  auto per_expert_scale = builder.AddTensor(scale_shape, data_type);
  auto dst = builder.AddTensor(src_shape, data_type);

  ir::MoeExpertsAttributes attr;
  attr.num_experts = num_experts;
  attr.num_active_experts = num_active_experts;
  attr.model_dim = model_dim;
  attr.hidden_dim = hidden_dim;
  attr.weight_type = ir::MoeExpertsAttributes::WeightType::kFp32;
  attr.activation = activation;
  attr.gate_softcap = gate_softcap;
  attr.up_softcap = up_softcap;

  auto make_ir_tensor =
      [](const ::ml_drift::GpuModelBuilder::TensorHandle& handle) {
        ::ml_drift::ir::IrTensor tensor(handle.id);
        tensor.desc = handle.tensor_desc;
        return tensor;
      };
  ::ml_drift::ir::IrTensor t_src = make_ir_tensor(src);
  ::ml_drift::ir::IrTensor t_top_weights = make_ir_tensor(top_weights);
  ::ml_drift::ir::IrTensor t_top_indices = make_ir_tensor(top_indices);
  ::ml_drift::ir::IrTensor t_gate = make_ir_tensor(gate_w);
  ::ml_drift::ir::IrTensor t_ff1 = make_ir_tensor(ff1_w);
  ::ml_drift::ir::IrTensor t_linear = make_ir_tensor(linear_w);
  ::ml_drift::ir::IrTensor t_expert_scale = make_ir_tensor(per_expert_scale);
  ::ml_drift::ir::IrTensor t_dst = make_ir_tensor(dst);

  ::ml_drift::ir::IrOp node(0);
  node.attr = std::move(attr);
  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = precision;
  ABSL_RETURN_IF_ERROR(CreateMoeExpertsFromIrOp(
      create_info,
      {&t_src, &t_top_weights, &t_top_indices, &t_gate, &t_ff1, &t_linear,
       &t_expert_scale},
      {&t_dst}, node, &builder));

  ::ml_drift::GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel(
      {{src.id, 0},
       {top_weights.id, 1},
       {top_indices_float.id, 2},
       {gate_w.id, 3},
       {ff1_w.id, 4},
       {linear_w.id, 5},
       {per_expert_scale.id, 6}},
      {{dst.id, 0}}, &gpu_model));

  bool saw_packed_reduction = false;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (absl::StrContains(gpu_node.name,
                          "moe_scale_with_batch_ids_from_packed")) {
      saw_packed_reduction = true;
    }
  }
  EXPECT_EQ(saw_packed_reduction, expect_packed_reduction);

  auto fill_sin = [](int size, float scale, float freq) {
    std::vector<float> data(size);
    for (int i = 0; i < size; ++i) {
      data[i] = scale * std::sin(freq * static_cast<float>(i + 1));
    }
    return data;
  };

  std::vector<float> src_data =
      fill_sin(src_shape.DimensionsProduct(), src_amplitude, 0.13f);
  if (gate_bias_offset != 0.0f) {
    // Force positive `src` so a negative `gate_bias_offset` drives large
    // negative pre-activation gate values (e.g. < -20.0f) cleanly.
    for (float& v : src_data) {
      v = std::abs(v) + 0.5f * src_amplitude;
    }
  }
  std::vector<float> top_weights_data(route_shape.DimensionsProduct());
  for (int i = 0; i < static_cast<int>(top_weights_data.size()); ++i) {
    top_weights_data[i] = 0.25f + 0.1f * static_cast<float>(i % 5);
  }
  std::vector<float> top_indices_float_data(top_indices_data.size());
  for (int i = 0; i < static_cast<int>(top_indices_data.size()); ++i) {
    top_indices_float_data[i] = static_cast<float>(top_indices_data[i]);
  }
  std::vector<float> gate_data =
      fill_sin(gate_shape.DimensionsProduct(), 0.25f, 0.07f);
  if (gate_bias_offset != 0.0f) {
    for (int i = 0; i < static_cast<int>(gate_data.size()); ++i) {
      // Alternate half the hidden channels strongly negative (< -20) and half
      // moderate positive so both clamped and active GELU regions are checked.
      const int h = i / (num_experts * model_dim);
      gate_data[i] += (h % 2 == 0) ? gate_bias_offset : 0.2f;
    }
  }
  std::vector<float> ff1_data =
      fill_sin(gate_shape.DimensionsProduct(), 0.25f, 0.11f);
  std::vector<float> linear_data =
      fill_sin(linear_shape.DimensionsProduct(), 0.25f, 0.17f);
  std::vector<float> scale_data(num_experts);
  for (int e = 0; e < num_experts; ++e) {
    scale_data[e] = 0.75f + 0.15f * static_cast<float>(e);
  }

  const std::vector<float> expected_out = ComputeMoeReference(
      src_data, top_weights_data, top_indices_data, gate_data, ff1_data,
      linear_data, scale_data, sequence_size, num_experts, num_active_experts,
      model_dim, hidden_dim, activation, gate_softcap, up_softcap);

  auto make_tensor = [](const ::ml_drift::BHWC& shape,
                        std::vector<float> data) {
    ::ml_drift::TensorFloat32 t;
    t.shape = shape;
    t.data = std::move(data);
    return t;
  };

  std::vector<::ml_drift::TensorFloat32> src_cpu = {
      make_tensor(src_shape, std::move(src_data)),
      make_tensor(route_shape, std::move(top_weights_data)),
      make_tensor(route_shape, std::move(top_indices_float_data)),
      make_tensor(gate_shape, std::move(gate_data)),
      make_tensor(gate_shape, std::move(ff1_data)),
      make_tensor(linear_shape, std::move(linear_data)),
      make_tensor(scale_shape, std::move(scale_data)),
  };

  ::ml_drift::TensorFloat32 out_cpu;
  out_cpu.shape = src_shape;
  out_cpu.data.resize(src_shape.DimensionsProduct(), 0.0f);

  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_cpu};
  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model));

  const float tol =
      precision == ::ml_drift::CalculationsPrecision::kF16 ? 2e-2f : 1e-3f;
  EXPECT_THAT(out_cpu.data,
              ::testing::Pointwise(FloatNearWithRelativeTolerance(tol, tol),
                                   expected_out));
  for (float v : out_cpu.data) {
    EXPECT_TRUE(std::isfinite(v)) << "Non-finite MoE output value: " << v;
  }
  return absl::OkStatus();
}

TEST_P(MoeExpertsKernelGpuTest, PackedGroupsFusedReductionMatchesCpuReference) {
  // 8 tokens * 2 active experts = 16 > 4 experts -> packed-groups fused path.
  const std::vector<int> top_indices = {
      0, 2, 1, 3, 2, 0, 3, 1, 0, 1, 2, 3, 3, 0, 1, 2,
  };
  ASSERT_OK(RunMoeKernelGpuTest(*exec_env, precision(), storage(),
                                /*sequence_size=*/8, /*num_experts=*/4,
                                /*num_active_experts=*/2, /*model_dim=*/16,
                                /*hidden_dim=*/32, top_indices,
                                /*expect_packed_reduction=*/true));
}

TEST_P(MoeExpertsKernelGpuTest,
       PackedGroupsHandlesDuplicateAndOutOfRangeIndicesSafely) {
  // Token 0 has a NaN-emitted -1 index alongside a valid expert.
  // Token 1 has duplicate expert IDs (second slot is left unwritten in
  // inv_remap and must be rejected by the packed-map back-check).
  // Token 2 has both out-of-range (>= num_experts) and -1 IDs (zero output).
  const std::vector<int> top_indices = {
      -1, 2, 1, 1, 4, -1, 0, 3, 2, 1, 3, 0, 1, 2, 0, 1,
  };
  ASSERT_OK(RunMoeKernelGpuTest(*exec_env, precision(), storage(),
                                /*sequence_size=*/8, /*num_experts=*/4,
                                /*num_active_experts=*/2, /*model_dim=*/16,
                                /*hidden_dim=*/32, top_indices,
                                /*expect_packed_reduction=*/true));
}

TEST_P(MoeExpertsKernelGpuTest, DecodeSingleTokenMatchesCpuReference) {
  // 1 token * 2 active experts = 2 <= 4 experts -> non-packed decode path.
  const std::vector<int> top_indices = {1, 3};
  ASSERT_OK(RunMoeKernelGpuTest(*exec_env, precision(), storage(),
                                /*sequence_size=*/1, /*num_experts=*/4,
                                /*num_active_experts=*/2, /*model_dim=*/16,
                                /*hidden_dim=*/32, top_indices,
                                /*expect_packed_reduction=*/false));
}

TEST_P(MoeExpertsKernelGpuTest, GeluTanhLargeNegativeGateProducesFiniteMatch) {
  // Exercises kGeluTanh with pre-activation gate values < -20.0f so an
  // unclamped `exp(-inner)` would overflow FP32 and trigger NaN/WGSL UB.
  const std::vector<int> top_indices = {0, 2};
  ASSERT_OK(RunMoeKernelGpuTest(
      *exec_env, precision(), storage(), /*sequence_size=*/1,
      /*num_experts=*/4, /*num_active_experts=*/2, /*model_dim=*/16,
      /*hidden_dim=*/32, top_indices, /*expect_packed_reduction=*/false,
      ir::MoeExpertsAttributes::Activation::kGeluTanh,
      /*gate_softcap=*/0.0f, /*up_softcap=*/0.0f, /*src_amplitude=*/2.0f,
      /*gate_bias_offset=*/-1.5f));
}

TEST_P(MoeExpertsKernelGpuTest, SoftcappedSiluMatchesCpuReference) {
  // Larger `src_amplitude` ensures both gate and up projections reach the
  // softcap saturation regime.
  const std::vector<int> top_indices = {1, 3};
  ASSERT_OK(RunMoeKernelGpuTest(
      *exec_env, precision(), storage(), /*sequence_size=*/1,
      /*num_experts=*/4, /*num_active_experts=*/2, /*model_dim=*/16,
      /*hidden_dim=*/32, top_indices, /*expect_packed_reduction=*/false,
      ir::MoeExpertsAttributes::Activation::kSilu,
      /*gate_softcap=*/2.5f, /*up_softcap=*/1.5f, /*src_amplitude=*/3.0f));
}

INSTANTIATE_TEST_SUITE_P(
    MoeExpertsKernelGpuTestSuite, MoeExpertsKernelGpuTest,
    Combine(ValuesIn({::ml_drift::CalculationsPrecision::kF32,
                      ::ml_drift::CalculationsPrecision::kF16}),
            ValuesIn({::ml_drift::TensorStorageType::kBuffer,
                      ::ml_drift::TensorStorageType::kTexture2D})),
    [](const TestParamInfo<MoeExpertsKernelGpuTest::ParamType>& info) {
      std::string name =
          absl::StrCat(::ml_drift::ToString(std::get<0>(info.param)), "_",
                       ::ml_drift::ToString(std::get<1>(info.param)));
      return absl::StrReplaceAll(name, {{":", ""}});
    });

}  // namespace
}  // namespace litert::ml_drift
