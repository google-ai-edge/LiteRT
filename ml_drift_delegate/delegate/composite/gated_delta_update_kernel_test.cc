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

#include "ml_drift_delegate/delegate/composite/gated_delta_update_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernels/elementwise.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/gated_delta_update_parser.h"

namespace litert::ml_drift {
namespace {

using ::testing::Combine;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

constexpr int kNumKHeads = 2;
constexpr int kHeadKDim = 128;

class GatedDeltaNetTest : public ::ml_drift::FloatTest {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type) ||
        !exec_env->IsStorageSupported(::ml_drift::TensorStorageType::kBuffer,
                                      ::ml_drift::DataType::kFloat32)) {
      GTEST_SKIP() << "Unsupported data type: "
                   << ::ml_drift::ToString(data_type)
                   << " storage type: " << ::ml_drift::ToString(storage());
    }
  }
};

// The kernels that run `gated_delta_update` in GatedDeltaNet block mode.
enum class GdnKernels {
  // One token in one kernel (32-lane wave shuffles).
  kWaveDecode,
  // One token in one kernel (workgroup-memory reductions).
  kSharedMemoryDecode,
  // Parallel prep + subgroup recurrence (32-lane wave shuffles) + norm.
  kWaveRecurrence,
  // Parallel prep + workgroup-memory recurrence + norm.
  kSharedMemoryRecurrence,
};

struct GdnTestCase {
  int num_k_heads = kNumKHeads;
  int num_v_heads = 4;
  int head_v_dim = 128;
  int seq_len = 1;
  // Valid mask of the tokens, or empty for no mask input.
  std::vector<float> mask;
  std::string output_gate_type = "silu";
};

std::string Describe(const GdnTestCase& test_case) {
  return absl::StrCat("H_v=", test_case.num_v_heads,
                      " D_v=", test_case.head_v_dim, " T=", test_case.seq_len,
                      " gate=", test_case.output_gate_type, " mask=[",
                      absl::StrJoin(test_case.mask, ","), "]");
}

// Deterministic value in [lo, hi) for element `i` of stream `stream`.
float PseudoRandom(int stream, int i, float lo, float hi) {
  uint32_t x = (static_cast<uint32_t>(i) * 2654435761u) ^
               ((static_cast<uint32_t>(stream) + 1u) * 2246822519u);
  x ^= x >> 15;
  x *= 0x2c1b3c6du;
  x ^= x >> 12;
  x *= 0x297a2d39u;
  x ^= x >> 15;
  return lo + (hi - lo) * static_cast<float>(x >> 8) / 16777216.0f;
}

// Rounds to the nearest float16 value (ties to even), like the float16 upload.
// Ignores float16 subnormals, whose error is far below the test tolerances.
float RoundToHalf(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  bits += 0xFFFu + ((bits >> 13) & 1u);
  bits &= ~0x1FFFu;
  float rounded;
  std::memcpy(&rounded, &bits, sizeof(rounded));
  return rounded;
}

struct GdnInputs {
  std::vector<float> conv_out;     // [T, 2 * H_k * D_k + H_v * D_v]
  std::vector<float> zba;          // [T, H_v * D_v + 2 * H_v]
  std::vector<float> state;        // [H_v, D_k, D_v]
  std::vector<float> a_log;        // [H_v]
  std::vector<float> dt_bias;      // [H_v]
  std::vector<float> norm_weight;  // [D_v]
  std::vector<float> mask;         // [T] or empty
};

struct GdnOutputs {
  std::vector<float> raw;     // Before gated normalization.
  std::vector<float> output;  // [T, H_v * D_v]
  std::vector<float> state;   // [H_v, D_k, D_v]
};

// Double-precision reference of the composite decomposition: masked q, beta
// and g, L2-normalized q (scaled by 1 / sqrt(D_k)) and k, the gated delta rule
// and the gated RMSNorm x SiLU(z).
GdnOutputs ComputeReference(const GatedDeltaNetAttributes& attr, int seq_len,
                            const GdnInputs& in) {
  const int hk = attr.num_k_heads;
  const int hv = attr.num_v_heads;
  const int dk = attr.head_k_dim;
  const int dv = attr.head_v_dim;
  const int key_dim = hk * dk;
  const int value_dim = hv * dv;
  const int conv_dim = 2 * key_dim + value_dim;
  const int zba_dim = value_dim + 2 * hv;
  std::vector<double> s(in.state.begin(), in.state.end());
  GdnOutputs ref;
  ref.output.assign(seq_len * value_dim, 0.0f);
  ref.raw.resize(ref.output.size());
  std::vector<double> delta(dv);
  std::vector<double> o(dv);
  for (int t = 0; t < seq_len; ++t) {
    const float* x = &in.conv_out[t * conv_dim];
    const float* zba = &in.zba[t * zba_dim];
    const double m = in.mask.empty() ? 1.0 : in.mask[t];
    for (int h = 0; h < hv; ++h) {
      const int h_k = h / (hv / hk);
      const float* q = x + h_k * dk;
      const float* k = x + key_dim + h_k * dk;
      const float* v = x + 2 * key_dim + h * dv;
      double qq = 0.0;
      double kk = 0.0;
      for (int i = 0; i < dk; ++i) {
        qq += m * q[i] * m * q[i];
        kk += static_cast<double>(k[i]) * k[i];
      }
      const double q_scale = m / std::sqrt(qq + attr.eps) / std::sqrt(dk);
      const double k_scale = 1.0 / std::sqrt(kk + attr.eps);
      const double beta = m / (1.0 + std::exp(-zba[value_dim + h]));
      const double gate_in =
          static_cast<double>(zba[value_dim + hv + h]) + in.dt_bias[h];
      const double softplus = std::log1p(std::exp(gate_in));
      const double decay =
          std::exp(-std::exp(static_cast<double>(in.a_log[h])) * softplus * m);
      double* sh = &s[h * dk * dv];
      for (int i = 0; i < dk * dv; ++i) {
        sh[i] *= decay;
      }
      for (int j = 0; j < dv; ++j) {
        double kv = 0.0;
        for (int i = 0; i < dk; ++i) {
          kv += sh[i * dv + j] * k[i] * k_scale;
        }
        delta[j] = (v[j] - kv) * beta;
      }
      for (int i = 0; i < dk; ++i) {
        for (int j = 0; j < dv; ++j) {
          sh[i * dv + j] += k[i] * k_scale * delta[j];
        }
      }
      double sumsq = 0.0;
      for (int j = 0; j < dv; ++j) {
        double acc = 0.0;
        for (int i = 0; i < dk; ++i) {
          acc += sh[i * dv + j] * q[i] * q_scale;
        }
        o[j] = acc;
        ref.raw[t * value_dim + h * dv + j] = static_cast<float>(acc);
        sumsq += acc * acc;
      }
      const double inv_rms = 1.0 / std::sqrt(sumsq / dv + attr.norm_eps);
      for (int j = 0; j < dv; ++j) {
        const double z = zba[h * dv + j];
        const double z_gate = (attr.output_gate_type == "sigmoid")
                                  ? (1.0 / (1.0 + std::exp(-z)))
                                  : (z / (1.0 + std::exp(-z)));
        ref.output[t * value_dim + h * dv + j] =
            static_cast<float>(o[j] * inv_rms * in.norm_weight[j] * z_gate);
      }
    }
  }
  ref.state.assign(s.begin(), s.end());
  return ref;
}

::ml_drift::TensorDescriptor MakeDesc(::ml_drift::DataType data_type,
                                      ::ml_drift::TensorStorageType storage,
                                      const ::ml_drift::BHWC& shape) {
  ::ml_drift::TensorDescriptor desc(data_type, storage,
                                    ::ml_drift::Layout::kBHWC);
  desc.SetBHWCShape(shape);
  return desc;
}

absl::Status CheckAllNear(absl::string_view name,
                          const std::vector<float>& expected,
                          const std::vector<float>& actual, float tol) {
  if (expected.size() != actual.size()) {
    return absl::InternalError(absl::StrCat(name, ": expected ",
                                            expected.size(), " elements, got ",
                                            actual.size()));
  }
  int num_mismatches = 0;
  float max_diff = 0.0f;
  std::string first_mismatches;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float diff = std::abs(actual[i] - expected[i]);
    if (!(diff <= tol * std::max(1.0f, std::abs(expected[i])))) {
      if (num_mismatches < 4) {
        absl::StrAppend(&first_mismatches, " [", i, "] expected ", expected[i],
                        " got ", actual[i], ";");
      }
      ++num_mismatches;
      max_diff = std::isnan(diff) ? diff : std::max(max_diff, diff);
    }
  }
  if (num_mismatches > 0) {
    return absl::InternalError(absl::StrCat(
        name, ": ", num_mismatches, " of ", expected.size(),
        " elements mismatch, max diff ", max_diff, ":", first_mismatches));
  }
  return absl::OkStatus();
}

GatedDeltaNetAttributes MakeAttributes(const GdnTestCase& test_case) {
  GatedDeltaNetAttributes attr;
  attr.num_k_heads = test_case.num_k_heads;
  attr.num_v_heads = test_case.num_v_heads;
  attr.head_k_dim = kHeadKDim;
  attr.head_v_dim = test_case.head_v_dim;
  attr.eps = 1e-6f;
  attr.norm_eps = 1e-6f;
  attr.output_gate_type = test_case.output_gate_type;
  return attr;
}

GdnInputs MakeInputs(const GdnTestCase& test_case,
                     ::ml_drift::DataType data_type) {
  const auto attr = MakeAttributes(test_case);
  const int seq_len = test_case.seq_len;
  const int hv = attr.num_v_heads;
  const int dk = attr.head_k_dim;
  const int dv = attr.head_v_dim;
  const int value_dim = hv * dv;
  const int conv_dim = 2 * attr.num_k_heads * dk + value_dim;
  const int zba_dim = value_dim + 2 * hv;
  const bool is_f16 = data_type == ::ml_drift::DataType::kFloat16;

  // float16 runs compare with the reference of the float16-rounded inputs. The
  // recurrent state is float32 in all runs.
  auto make_data = [&](int stream, int size, float lo, float hi,
                       bool round_to_half) {
    std::vector<float> data(size);
    for (int i = 0; i < size; ++i) {
      data[i] = PseudoRandom(stream, i, lo, hi);
      if (round_to_half) {
        data[i] = RoundToHalf(data[i]);
      }
    }
    return data;
  };
  GdnInputs in;
  in.conv_out = make_data(0, seq_len * conv_dim, -1.0f, 1.0f, is_f16);
  in.zba = make_data(1, seq_len * zba_dim, -2.0f, 2.0f, is_f16);
  in.a_log = make_data(2, hv, -1.0f, 1.0f, is_f16);
  in.dt_bias = make_data(3, hv, -1.0f, 1.0f, is_f16);
  in.norm_weight = make_data(4, dv, 0.5f, 1.5f, is_f16);
  in.state = make_data(5, hv * dk * dv, -0.5f, 0.5f, /*round_to_half=*/false);
  in.mask = test_case.mask;
  return in;
}

absl::Status ExecuteGatedDeltaNet(
    ::ml_drift::TestExecutionEnvironment& env,
    ::ml_drift::CalculationsPrecision precision,
    ::ml_drift::TensorStorageType storage, GdnKernels kernels,
    const GdnTestCase& test_case, const GdnInputs& in, GdnOutputs* gpu,
    GdnPrefillWaveKernel wave_kernel = GdnPrefillWaveKernel::kAuto) {
  const auto attr = MakeAttributes(test_case);
  const int seq_len = test_case.seq_len;
  const int hv = attr.num_v_heads;
  const int dk = attr.head_k_dim;
  const int dv = attr.head_v_dim;
  const int value_dim = hv * dv;
  const int conv_dim = 2 * attr.num_k_heads * dk + value_dim;
  const int zba_dim = value_dim + 2 * hv;
  const bool has_mask = !in.mask.empty();
  const bool is_decode = kernels == GdnKernels::kWaveDecode ||
                         kernels == GdnKernels::kSharedMemoryDecode;
  const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision);

  // The shapes follow how the delegate maps the composite operands to BHWC:
  // [1, T, C] -> (1, 1, T, C), [1, T] -> (1, 1, 1, T), [N] -> (N, 1, 1, 1) and
  // the state [1, H_v, D_k, D_v] -> (1, H_v, D_k, D_v).
  ::ml_drift::TensorDescriptor conv_out_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, seq_len, conv_dim));
  ::ml_drift::TensorDescriptor zba_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, seq_len, zba_dim));
  ::ml_drift::TensorDescriptor a_log_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(hv, 1, 1, 1));
  ::ml_drift::TensorDescriptor dt_bias_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(hv, 1, 1, 1));
  ::ml_drift::TensorDescriptor norm_weight_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(dv, 1, 1, 1));
  ::ml_drift::TensorDescriptor mask_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 1, seq_len));
  ::ml_drift::TensorDescriptor output_desc =
      MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, seq_len, value_dim));
  ::ml_drift::TensorDescriptor state_desc = MakeDesc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, hv, dk, dv));
  const int key_dim = attr.num_k_heads * dk;
  ::ml_drift::TensorDescriptor qk_norm_desc = MakeDesc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, 1, seq_len, 2 * key_dim));
  ::ml_drift::TensorDescriptor gates_desc = MakeDesc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, 1, seq_len, 4 * hv));
  ::ml_drift::TensorDescriptor raw_desc = MakeDesc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, 1, seq_len, value_dim));

  // Create the operations before uploading the data, so that the operation
  // definitions do not copy it.
  std::vector<::ml_drift::TensorDescriptor*> srcs = {
      &conv_out_desc, &zba_desc, &a_log_desc, &dt_bias_desc};
  if (is_decode) {
    srcs.push_back(&norm_weight_desc);
  }
  if (has_mask) {
    srcs.push_back(&mask_desc);
  }
  ::ml_drift::OperationDef def;
  for (const ::ml_drift::TensorDescriptor* src : srcs) {
    def.src_tensors.push_back(*src);
  }
  std::unique_ptr<::ml_drift::GPUOperation> prep_op;
  std::unique_ptr<::ml_drift::GPUOperation> op;
  std::unique_ptr<::ml_drift::GPUOperation> norm_op;
  if (is_decode) {
    def.dst_tensors = {output_desc, state_desc};
    ABSL_ASSIGN_OR_RETURN(
        op, CreateGatedDeltaNetDecode(
                def, attr, env.GetGpuInfo(),
                /*use_wave_ops=*/kernels == GdnKernels::kWaveDecode));
  } else {
    def.dst_tensors = {qk_norm_desc, gates_desc};
    ABSL_ASSIGN_OR_RETURN(prep_op, CreateGatedDeltaNetPrep(def, attr));
    ::ml_drift::OperationDef rec_def;
    rec_def.src_tensors = {conv_out_desc, qk_norm_desc, gates_desc};
    rec_def.dst_tensors = {raw_desc, state_desc};
    ABSL_ASSIGN_OR_RETURN(
        op, CreateGatedDeltaNetRecurrence(
                rec_def, attr, env.GetGpuInfo(),
                /*use_wave_ops=*/kernels == GdnKernels::kWaveRecurrence,
                wave_kernel));
    ::ml_drift::OperationDef norm_def;
    norm_def.src_tensors = {raw_desc, zba_desc, norm_weight_desc};
    norm_def.dst_tensors = {output_desc};
    ABSL_ASSIGN_OR_RETURN(norm_op, CreateGatedDeltaNetNorm(norm_def, attr));
  }

  conv_out_desc.UploadData(in.conv_out.data());
  zba_desc.UploadData(in.zba.data());
  a_log_desc.UploadData(in.a_log.data());
  dt_bias_desc.UploadData(in.dt_bias.data());
  norm_weight_desc.UploadData(in.norm_weight.data());
  if (has_mask) {
    mask_desc.UploadData(in.mask.data());
  }
  // Sentinels make elements that the kernels do not write fail the check. The
  // state is read and updated in place.
  const std::vector<float> qk_sentinel(seq_len * 2 * key_dim, -100.0f);
  const std::vector<float> gates_sentinel(seq_len * 4 * hv, -100.0f);
  const std::vector<float> sentinel(seq_len * value_dim, -100.0f);
  qk_norm_desc.UploadData(qk_sentinel.data());
  gates_desc.UploadData(gates_sentinel.data());
  output_desc.UploadData(sentinel.data());
  raw_desc.UploadData(sentinel.data());
  state_desc.UploadData(in.state.data());

  if (is_decode) {
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        srcs, {&output_desc, &state_desc}, std::move(op)));
  } else {
    ABSL_RETURN_IF_ERROR(env.ExecuteGPUOperation(
        srcs, {&qk_norm_desc, &gates_desc}, std::move(prep_op)));
    ABSL_RETURN_IF_ERROR(
        env.ExecuteGPUOperation({&conv_out_desc, &qk_norm_desc, &gates_desc},
                                {&raw_desc, &state_desc}, std::move(op)));
    ABSL_RETURN_IF_ERROR(
        env.ExecuteGPUOperation({&raw_desc, &zba_desc, &norm_weight_desc},
                                {&output_desc}, std::move(norm_op)));
  }

  if (!is_decode) {
    gpu->raw.resize(seq_len * value_dim);
    raw_desc.DownloadData(gpu->raw.data());
  }
  gpu->output.resize(seq_len * value_dim);
  output_desc.DownloadData(gpu->output.data());
  gpu->state.resize(hv * dk * dv);
  state_desc.DownloadData(gpu->state.data());
  return absl::OkStatus();
}

// Compare every observable tensor. Fused decode only exposes output and state.
absl::Status CheckOutputs(const GdnOutputs& expected, const GdnOutputs& actual,
                          bool check_raw, float output_tol) {
  if (check_raw) {
    ABSL_RETURN_IF_ERROR(CheckAllNear("raw", expected.raw, actual.raw, 1e-3f));
  }
  ABSL_RETURN_IF_ERROR(
      CheckAllNear("recurrent_state", expected.state, actual.state, 1e-3f));
  return CheckAllNear("output", expected.output, actual.output, output_tol);
}

absl::Status RunGatedDeltaNetTest(::ml_drift::TestExecutionEnvironment& env,
                                  ::ml_drift::CalculationsPrecision precision,
                                  ::ml_drift::TensorStorageType storage,
                                  GdnKernels kernels,
                                  const GdnTestCase& test_case) {
  const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision);
  const auto in = MakeInputs(test_case, data_type);
  const auto ref =
      ComputeReference(MakeAttributes(test_case), test_case.seq_len, in);
  GdnOutputs gpu;
  ABSL_RETURN_IF_ERROR(ExecuteGatedDeltaNet(env, precision, storage, kernels,
                                            test_case, in, &gpu));
  const float output_tol =
      data_type == ::ml_drift::DataType::kFloat16 ? 5e-3f : 1e-3f;
  return CheckOutputs(ref, gpu, /*check_raw=*/false, output_tol);
}

// Runs all test cases; the first failure names its case.
absl::Status RunTestCases(::ml_drift::CalculationsPrecision precision,
                          ::ml_drift::TensorStorageType storage,
                          GdnKernels kernels,
                          const std::vector<GdnTestCase>& test_cases) {
  for (const GdnTestCase& test_case : test_cases) {
    const absl::Status status =
        RunGatedDeltaNetTest(*exec_env, precision, storage, kernels, test_case);
    if (!status.ok()) {
      return absl::Status(status.code(), absl::StrCat(Describe(test_case), ": ",
                                                      status.message()));
    }
  }
  return absl::OkStatus();
}

std::vector<GdnTestCase> DecodeTestCases() {
  return {
      {.seq_len = 1},
      {.seq_len = 1, .output_gate_type = "sigmoid"},
      {.seq_len = 1, .mask = {1.0f}},
      {.seq_len = 1, .mask = {0.0f}},
      {.head_v_dim = 64,
       .seq_len = 1,
       .mask = {1.0f},
       .output_gate_type = "sigmoid"},
      {.num_v_heads = 2, .head_v_dim = 16, .seq_len = 1},
  };
}

// Cases of the recurrence kernels: one or several tokens, with and without a
// mask, padded tails, D_v = 64 and 16, GQA ratios 2 and 1, and SiLU/sigmoid
// output gates.
std::vector<GdnTestCase> RecurrenceTestCases() {
  return {
      {.seq_len = 1},
      {.seq_len = 1, .mask = {1.0f}},
      {.seq_len = 1, .mask = {0.0f}},
      {.seq_len = 8},
      {.seq_len = 8, .output_gate_type = "sigmoid"},
      {.seq_len = 8, .mask = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f}},
      {.seq_len = 6, .mask = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
      {.head_v_dim = 64,
       .seq_len = 7,
       .mask = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f},
       .output_gate_type = "sigmoid"},
      {.num_v_heads = 2, .head_v_dim = 16, .seq_len = 5},
  };
}

TEST_P(GatedDeltaNetTest, WaveDecodeKernel) {
  const absl::Status status = RunTestCases(
      precision(), storage(), GdnKernels::kWaveDecode, DecodeTestCases());
  if (absl::IsUnimplemented(status)) {
    GTEST_SKIP() << status.message();
  }
  ASSERT_OK(status);
}

TEST_P(GatedDeltaNetTest, SharedMemoryDecodeKernel) {
  ASSERT_OK(RunTestCases(precision(), storage(),
                         GdnKernels::kSharedMemoryDecode, DecodeTestCases()));
}

TEST_P(GatedDeltaNetTest, WaveRecurrenceAndNorm) {
  const absl::Status status =
      RunTestCases(precision(), storage(), GdnKernels::kWaveRecurrence,
                   RecurrenceTestCases());
  if (absl::IsUnimplemented(status)) {
    GTEST_SKIP() << status.message();
  }
  ASSERT_OK(status);
}

TEST_P(GatedDeltaNetTest, PackedPrefillAndFollowingDecode) {
  const auto& info = exec_env->GetGpuInfo();
  if (!info.IsApiMetal() || !info.IsWaveSizeEqualTo32()) {
    GTEST_SKIP() << "Requires 32-lane Metal SIMD-groups.";
  }

  const auto type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
  // The reference uses half-rounded inputs; only the gated output rounds again.
  const float output_tol =
      type == ::ml_drift::DataType::kFloat16 ? 5e-3f : 1e-3f;
  std::vector<float> mask(1024, 1.0f);
  mask[0] = mask[511] = mask.back() = 0.0f;
  const std::vector<GdnTestCase> cases = {
      {.seq_len = 8},
      {.seq_len = 4, .mask = {0, 0, 0, 0}},
      {.num_k_heads = 16, .num_v_heads = 32, .seq_len = 1024, .mask = mask},
  };
  for (const auto& prefill : cases) {
    SCOPED_TRACE(Describe(prefill));
    const auto attr = MakeAttributes(prefill);
    const auto in = MakeInputs(prefill, type);
    const auto ref = ComputeReference(attr, prefill.seq_len, in);

    GdnTestCase decode = prefill;
    decode.seq_len = 1;
    decode.mask.clear();
    auto next = MakeInputs(decode, type);
    next.state = ref.state;
    const auto decode_ref = ComputeReference(attr, 1, next);

    GdnOutputs generic, generic_decode;
    for (auto kernel :
         {GdnPrefillWaveKernel::kGeneric, GdnPrefillWaveKernel::kPacked}) {
      SCOPED_TRACE(kernel == GdnPrefillWaveKernel::kGeneric ? "generic"
                                                            : "packed");
      GdnOutputs gpu, gpu_decode;
      ASSERT_OK(ExecuteGatedDeltaNet(*exec_env, precision(), storage(),
                                     GdnKernels::kWaveRecurrence, prefill, in,
                                     &gpu, kernel));
      ASSERT_OK(CheckOutputs(ref, gpu, /*check_raw=*/true, output_tol));
      const int channels = attr.num_v_heads * attr.head_v_dim;
      for (size_t t = 0; t < prefill.mask.size(); ++t) {
        if (prefill.mask[t] != 0.0f) continue;
        for (const auto* tensor : {&gpu.raw, &gpu.output}) {
          const auto first = tensor->begin() + t * channels;
          ASSERT_TRUE(std::all_of(first, first + channels,
                                  [](float x) { return x == 0.0f; }))
              << "masked token " << t;
        }
      }
      if (!prefill.mask.empty() &&
          std::all_of(prefill.mask.begin(), prefill.mask.end(),
                      [](float m) { return m == 0.0f; })) {
        ASSERT_OK(CheckAllNear("masked state", in.state, gpu.state, 0.0f));
      }
      next.state = gpu.state;
      ASSERT_OK(ExecuteGatedDeltaNet(*exec_env, precision(), storage(),
                                     GdnKernels::kWaveDecode, decode, next,
                                     &gpu_decode));
      ASSERT_OK(CheckOutputs(decode_ref, gpu_decode, /*check_raw=*/false,
                             output_tol));
      if (kernel == GdnPrefillWaveKernel::kGeneric) {
        generic = std::move(gpu);
        generic_decode = std::move(gpu_decode);
      } else {
        ASSERT_OK(CheckOutputs(generic, gpu, /*check_raw=*/true, output_tol));
        ASSERT_OK(CheckOutputs(generic_decode, gpu_decode, /*check_raw=*/false,
                               output_tol));
      }
    }
  }
}

TEST_P(GatedDeltaNetTest, SharedMemoryRecurrenceAndNorm) {
  ASSERT_OK(RunTestCases(precision(), storage(),
                         GdnKernels::kSharedMemoryRecurrence,
                         RecurrenceTestCases()));
}

absl::Status LinkReluAndAssemble(
    const ::ml_drift::GpuInfo& gpu_info,
    const ::ml_drift::TensorDescriptor& output_desc, bool expect_zero_pad_tail,
    ::ml_drift::GPUOperation* op) {
  ::ml_drift::GPUOperation relu_op = ::ml_drift::CreateElementwiseOneInput(
      gpu_info, output_desc, output_desc, ::ml_drift::OperationType::kRelu);
  ABSL_RETURN_IF_ERROR(op->AddOperation(gpu_info, &relu_op));
  ABSL_RETURN_IF_ERROR(op->AssembleCode(gpu_info));
  if (absl::StrContains(op->code_, ")_final")) {
    return absl::InternalError(
        "Linked shader still contains malformed ')_final' identifier.");
  }
  if (!absl::StrContains(op->code_, "_act_final")) {
    return absl::InternalError(
        "Linked shader is missing expected '_act_final' variable.");
  }
  if (expect_zero_pad_tail && !absl::StrContains(op->code_, "zero_act_final")) {
    return absl::InternalError(
        "Linked shader is missing expected 'zero_act_final' variable.");
  }
  return absl::OkStatus();
}

absl::Status CheckNonBlockLinkedCodegen(const ::ml_drift::GpuInfo& gpu_info,
                                        ::ml_drift::DataType data_type,
                                        int head_k_dim, int mode) {
  constexpr int kSeqLen = 4;
  constexpr int kNumVHeads = 4;
  constexpr int kHeadVDim = 128;
  ::ml_drift::OperationDef op_def;
  op_def.src_tensors = {
      MakeDesc(data_type, ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, kNumKHeads, kSeqLen, head_k_dim)),
      MakeDesc(data_type, ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, kNumKHeads, kSeqLen, head_k_dim)),
      MakeDesc(data_type, ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, kNumVHeads, kSeqLen, kHeadVDim)),
      MakeDesc(data_type, ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, 1, kNumVHeads, kSeqLen)),
      MakeDesc(data_type, ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, 1, kNumVHeads, kSeqLen)),
      MakeDesc(::ml_drift::DataType::kInt32,
               ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, 1, 1, 1)),
  };
  const ::ml_drift::TensorDescriptor output_desc =
      MakeDesc(data_type, ::ml_drift::TensorStorageType::kBuffer,
               ::ml_drift::BHWC(1, kNumVHeads, kSeqLen, kHeadVDim));
  const ::ml_drift::TensorDescriptor state_desc = MakeDesc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::BHWC(1, kNumVHeads, head_k_dim, kHeadVDim));
  op_def.dst_tensors = {output_desc, state_desc};

  ::ml_drift::GpuModelBuilder builder(gpu_info,
                                      ::ml_drift::GpuModelBuilderOptions());
  std::vector<::ml_drift::ir::IrTensor> ir_inputs;
  ir_inputs.reserve(op_def.src_tensors.size());
  std::vector<const ::ml_drift::ir::IrTensor*> ir_input_ptrs;
  for (const auto& src_desc : op_def.src_tensors) {
    const auto handle = builder.AddTensor(src_desc);
    ir_inputs.emplace_back(handle.id);
    ir_inputs.back().desc = src_desc;
    ir_input_ptrs.push_back(&ir_inputs.back());
  }
  std::vector<::ml_drift::ir::IrTensor> ir_outputs;
  ir_outputs.reserve(op_def.dst_tensors.size());
  std::vector<const ::ml_drift::ir::IrTensor*> ir_output_ptrs;
  for (const auto& dst_desc : op_def.dst_tensors) {
    const auto handle = builder.AddTensor(dst_desc);
    ir_outputs.emplace_back(handle.id);
    ir_outputs.back().desc = dst_desc;
    ir_output_ptrs.push_back(&ir_outputs.back());
  }

  ::ml_drift::ir::IrOp ir_op(0);
  GatedDeltaUpdateAttributes attr;
  attr.mode = mode;
  ir_op.attr = attr;
  ABSL_RETURN_IF_ERROR(CreateGatedDeltaUpdateFromIrOp(
      op_def, ir_input_ptrs, ir_output_ptrs, ir_op, &gpu_info, &builder));
  return LinkReluAndAssemble(gpu_info, output_desc,
                             /*expect_zero_pad_tail=*/true,
                             builder.GetLastGpuOperation().get());
}

std::vector<::ml_drift::GpuInfo> MakeAllBackendWave32GpuInfos() {
  std::vector<::ml_drift::GpuInfo> infos;

  ::ml_drift::GpuInfo metal;
  metal.gpu_api = ::ml_drift::GpuApi::kMetal;
  metal.supported_wave_sizes = {32};
  infos.push_back(metal);

  ::ml_drift::GpuInfo opencl;
  opencl.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  opencl.supported_wave_sizes = {32};
  opencl.opencl_info.cl_version = ::ml_drift::OpenClVersion::kCl2_0;
  opencl.opencl_info.supports_fp16 = true;
  opencl.opencl_info.extensions = {"cl_khr_subgroups",
                                   "cl_khr_subgroup_shuffle",
                                   "cl_khr_subgroup_extended_types"};
  infos.push_back(opencl);

  ::ml_drift::GpuInfo vulkan;
  vulkan.gpu_api = ::ml_drift::GpuApi::kVulkan;
  vulkan.supported_wave_sizes = {32};
  vulkan.vulkan_info.extensions = {"VK_KHR_shader_float16_int8",
                                   "GL_KHR_shader_subgroup_shuffle"};
  infos.push_back(vulkan);

  ::ml_drift::GpuInfo opengl;
  opengl.gpu_api = ::ml_drift::GpuApi::kOpenGl;
  opengl.supported_wave_sizes = {32};
  opengl.opengl_info.extensions = {"GL_KHR_shader_subgroup_shuffle"};
  infos.push_back(opengl);

  ::ml_drift::GpuInfo webgpu;
  webgpu.gpu_api = ::ml_drift::GpuApi::kWebGpu;
  webgpu.supported_wave_sizes = {32};
  webgpu.webgpu_info.supports_subgroups = true;
  webgpu.webgpu_info.supports_fp16 = true;
  infos.push_back(webgpu);

  return infos;
}

// The old Metal wave kernel also accepts an unspecified wave width. The
// packed kernel requires an explicitly supported width of 32.
TEST(GatedDeltaNetCodegenTest, PrefillWaveSelection) {
  auto infos = MakeAllBackendWave32GpuInfos();
  auto unspecified = infos.front();
  unspecified.supported_wave_sizes.clear();
  infos.push_back(unspecified);
  for (const auto& info : infos) {
    for (const auto type :
         {::ml_drift::DataType::kFloat32, ::ml_drift::DataType::kFloat16}) {
      for (int tokens : {1, 2}) {
        for (int dv : {64, 128}) {
          const GdnTestCase test_case{.head_v_dim = dv, .seq_len = tokens};
          const auto attr = MakeAttributes(test_case);
          const int key_dim = attr.num_k_heads * attr.head_k_dim;
          const int value_dim = attr.num_v_heads * dv;
          const auto storage = ::ml_drift::TensorStorageType::kBuffer;
          const auto f32 = ::ml_drift::DataType::kFloat32;
          auto tensor = [&](::ml_drift::DataType dtype, int channels) {
            return MakeDesc(dtype, storage,
                            ::ml_drift::BHWC(1, 1, tokens, channels));
          };
          ::ml_drift::OperationDef def;
          def.src_tensors = {tensor(type, 2 * key_dim + value_dim),
                             tensor(f32, 2 * key_dim),
                             tensor(f32, 4 * attr.num_v_heads)};
          def.dst_tensors = {tensor(f32, value_dim),
                             MakeDesc(f32, storage,
                                      ::ml_drift::BHWC(1, attr.num_v_heads,
                                                       attr.head_k_dim, dv))};
          ASSERT_OK_AND_ASSIGN(auto automatic, CreateGatedDeltaNetRecurrence(
                                                   def, attr, info, true));
          ASSERT_OK_AND_ASSIGN(
              auto generic,
              CreateGatedDeltaNetRecurrence(def, attr, info, true,
                                            GdnPrefillWaveKernel::kGeneric));
          const auto packed = CreateGatedDeltaNetRecurrence(
              def, attr, info, true, GdnPrefillWaveKernel::kPacked);
          if (info.IsApiMetal() && info.IsWaveSizeEqualTo32() && tokens > 1 &&
              dv == 128) {
            ASSERT_OK(packed.status());
            EXPECT_EQ(automatic->code_, (*packed)->code_);
            EXPECT_NE((*packed)->code_, generic->code_);
            // Only the packed shader has this helper; empty code passes the
            // two comparisons above and AssembleCode.
            EXPECT_TRUE(
                absl::StrContains((*packed)->code_, "TransposeStateTile"));
            ASSERT_OK((*packed)->AssembleCode(info));
            EXPECT_EQ(automatic->work_group_size_.x, 64);
          } else {
            EXPECT_TRUE(absl::IsUnimplemented(packed.status()));
            EXPECT_EQ(automatic->code_, generic->code_);
            EXPECT_EQ(automatic->work_group_size_.x, 32);
          }
        }
      }
    }
  }
}

TEST(GatedDeltaNetCodegenTest, LinkedElementwiseOutput) {
  GatedDeltaNetAttributes block_attr;
  block_attr.num_k_heads = kNumKHeads;
  block_attr.num_v_heads = 4;
  block_attr.head_k_dim = kHeadKDim;
  block_attr.head_v_dim = 128;
  const int value_dim = block_attr.num_v_heads * block_attr.head_v_dim;
  const int conv_dim =
      2 * block_attr.num_k_heads * block_attr.head_k_dim + value_dim;
  const int zba_dim = value_dim + 2 * block_attr.num_v_heads;

  for (const ::ml_drift::GpuInfo& gpu_info : MakeAllBackendWave32GpuInfos()) {
    for (::ml_drift::DataType data_type :
         {::ml_drift::DataType::kFloat16, ::ml_drift::DataType::kFloat32}) {
      const auto storage = ::ml_drift::TensorStorageType::kBuffer;
      const auto output_1 =
          MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 1, value_dim));
      const auto state_desc = MakeDesc(
          ::ml_drift::DataType::kFloat32, storage,
          ::ml_drift::BHWC(1, block_attr.num_v_heads, block_attr.head_k_dim,
                           block_attr.head_v_dim));

      ::ml_drift::OperationDef decode_def;
      decode_def.src_tensors = {
          MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 1, conv_dim)),
          MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 1, zba_dim)),
          MakeDesc(data_type, storage,
                   ::ml_drift::BHWC(block_attr.num_v_heads, 1, 1, 1)),
          MakeDesc(data_type, storage,
                   ::ml_drift::BHWC(block_attr.num_v_heads, 1, 1, 1)),
          MakeDesc(data_type, storage,
                   ::ml_drift::BHWC(block_attr.head_v_dim, 1, 1, 1)),
      };
      decode_def.dst_tensors = {output_1, state_desc};

      for (bool use_wave_ops : {true, false}) {
        ASSERT_OK_AND_ASSIGN(auto decode_op,
                             CreateGatedDeltaNetDecode(decode_def, block_attr,
                                                       gpu_info, use_wave_ops));
        ASSERT_OK(LinkReluAndAssemble(gpu_info, output_1,
                                      /*expect_zero_pad_tail=*/false,
                                      decode_op.get()));
      }

      const auto output_4 =
          MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 4, value_dim));
      ::ml_drift::OperationDef norm_def;
      norm_def.src_tensors = {
          MakeDesc(::ml_drift::DataType::kFloat32, storage,
                   ::ml_drift::BHWC(1, 1, 4, value_dim)),
          MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 4, zba_dim)),
          MakeDesc(data_type, storage,
                   ::ml_drift::BHWC(block_attr.head_v_dim, 1, 1, 1)),
      };
      norm_def.dst_tensors = {output_4};
      ASSERT_OK_AND_ASSIGN(auto norm_op,
                           CreateGatedDeltaNetNorm(norm_def, block_attr));
      ASSERT_OK(LinkReluAndAssemble(gpu_info, output_4,
                                    /*expect_zero_pad_tail=*/false,
                                    norm_op.get()));

      // Non-block recurrence kernel: wave shuffle (mode=0) and shared-memory
      // reductions (mode=2) for both q_slices == 32 (D_k = 128) and
      // q_slices == 16 (D_k = 64), including zero_pad_tail_step.
      ASSERT_OK(CheckNonBlockLinkedCodegen(gpu_info, data_type,
                                           /*head_k_dim=*/128, /*mode=*/0));
      ASSERT_OK(CheckNonBlockLinkedCodegen(gpu_info, data_type,
                                           /*head_k_dim=*/128, /*mode=*/2));
      ASSERT_OK(CheckNonBlockLinkedCodegen(gpu_info, data_type,
                                           /*head_k_dim=*/64, /*mode=*/2));
    }
  }
}

TEST(GatedDeltaNetCodegenTest, SharedMemLoopEndBarrier) {
  constexpr absl::string_view kBarrier = "ucl::SyncThreads<WorkGroup, Local>();";
  const GdnTestCase test_case{.head_v_dim = 128, .seq_len = 8};
  const auto attr = MakeAttributes(test_case);
  const int key_dim = attr.num_k_heads * attr.head_k_dim;
  const int value_dim = attr.num_v_heads * attr.head_v_dim;
  const auto storage = ::ml_drift::TensorStorageType::kBuffer;
  const auto f32 = ::ml_drift::DataType::kFloat32;

  for (const ::ml_drift::GpuInfo& gpu_info : MakeAllBackendWave32GpuInfos()) {
    for (::ml_drift::DataType data_type :
         {::ml_drift::DataType::kFloat16, ::ml_drift::DataType::kFloat32}) {
      // Block-mode shared-memory prefill recurrence must use single-buffered
      // workgroup scratch arrays and synchronize after raw_out.Write before the
      // next token iteration begins.
      ::ml_drift::OperationDef rec_def;
      rec_def.src_tensors = {
          MakeDesc(data_type, storage,
                   ::ml_drift::BHWC(1, 1, test_case.seq_len,
                                    2 * key_dim + value_dim)),
          MakeDesc(f32, storage,
                   ::ml_drift::BHWC(1, 1, test_case.seq_len, 2 * key_dim)),
          MakeDesc(f32, storage,
                   ::ml_drift::BHWC(1, 1, test_case.seq_len,
                                    4 * attr.num_v_heads)),
      };
      rec_def.dst_tensors = {
          MakeDesc(f32, storage,
                   ::ml_drift::BHWC(1, 1, test_case.seq_len, value_dim)),
          MakeDesc(f32, storage,
                   ::ml_drift::BHWC(1, attr.num_v_heads, attr.head_k_dim,
                                    attr.head_v_dim)),
      };
      ASSERT_OK_AND_ASSIGN(
          auto rec_op, CreateGatedDeltaNetRecurrence(rec_def, attr, gpu_info,
                                                     /*use_wave_ops=*/false));
      EXPECT_TRUE(absl::StrContains(rec_op->code_, "scratch_kv[64]"));
      EXPECT_TRUE(absl::StrContains(rec_op->code_, "scratch_sq[64]"));
      EXPECT_TRUE(absl::StrContains(rec_op->code_, "scratch_kq[32]"));
      EXPECT_FALSE(absl::StrContains(rec_op->code_, "t % 2"));
      const size_t raw_write_pos = rec_op->code_.find("args.raw_out.Write(");
      ASSERT_NE(raw_write_pos, std::string::npos);
      const size_t if_close_pos = rec_op->code_.find('}', raw_write_pos);
      ASSERT_NE(if_close_pos, std::string::npos);
      const size_t loop_close_pos = rec_op->code_.find('}', if_close_pos + 1);
      ASSERT_NE(loop_close_pos, std::string::npos);
      const size_t loop_end_barrier_pos =
          rec_op->code_.find(kBarrier, if_close_pos + 1);
      EXPECT_NE(loop_end_barrier_pos, std::string::npos);
      EXPECT_LT(loop_end_barrier_pos, loop_close_pos);
      ASSERT_OK(rec_op->AssembleCode(gpu_info));

      // Standalone gated_delta_update shared-memory shader (mode=2) must also
      // synchronize after output.Write before reusing scratch memory on the
      // next token iteration, for both D_k = 128 (q_slices == 32) and D_k = 64.
      for (int head_k_dim : {128, 64}) {
        ::ml_drift::OperationDef op_def;
        op_def.src_tensors = {
            MakeDesc(data_type, storage,
                     ::ml_drift::BHWC(1, kNumKHeads, 4, head_k_dim)),
            MakeDesc(data_type, storage,
                     ::ml_drift::BHWC(1, kNumKHeads, 4, head_k_dim)),
            MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 4, 4, 128)),
            MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 4, 4)),
            MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 1, 4, 4)),
        };
        op_def.dst_tensors = {
            MakeDesc(data_type, storage, ::ml_drift::BHWC(1, 4, 4, 128)),
            MakeDesc(f32, storage, ::ml_drift::BHWC(1, 4, head_k_dim, 128)),
        };
        ::ml_drift::GpuModelBuilder builder(
            gpu_info, ::ml_drift::GpuModelBuilderOptions());
        std::vector<::ml_drift::ir::IrTensor> ir_inputs;
        ir_inputs.reserve(op_def.src_tensors.size());
        std::vector<const ::ml_drift::ir::IrTensor*> ir_input_ptrs;
        for (const auto& src_desc : op_def.src_tensors) {
          const auto handle = builder.AddTensor(src_desc);
          ir_inputs.emplace_back(handle.id);
          ir_inputs.back().desc = src_desc;
          ir_input_ptrs.push_back(&ir_inputs.back());
        }
        std::vector<::ml_drift::ir::IrTensor> ir_outputs;
        ir_outputs.reserve(op_def.dst_tensors.size());
        std::vector<const ::ml_drift::ir::IrTensor*> ir_output_ptrs;
        for (const auto& dst_desc : op_def.dst_tensors) {
          const auto handle = builder.AddTensor(dst_desc);
          ir_outputs.emplace_back(handle.id);
          ir_outputs.back().desc = dst_desc;
          ir_output_ptrs.push_back(&ir_outputs.back());
        }
        ::ml_drift::ir::IrOp ir_op(0);
        GatedDeltaUpdateAttributes non_block_attr;
        non_block_attr.mode = 2;
        ir_op.attr = non_block_attr;
        ASSERT_OK(CreateGatedDeltaUpdateFromIrOp(op_def, ir_input_ptrs,
                                                 ir_output_ptrs, ir_op,
                                                 &gpu_info, &builder));
        ::ml_drift::GPUOperation* non_block_op =
            builder.GetLastGpuOperation().get();
        const size_t out_write_pos =
            non_block_op->code_.find("args.output.Write(");
        ASSERT_NE(out_write_pos, std::string::npos);
        const size_t non_block_if_close_pos =
            non_block_op->code_.find('}', out_write_pos);
        ASSERT_NE(non_block_if_close_pos, std::string::npos);
        const size_t non_block_loop_close_pos =
            non_block_op->code_.find('}', non_block_if_close_pos + 1);
        ASSERT_NE(non_block_loop_close_pos, std::string::npos);
        const size_t non_block_barrier_pos =
            non_block_op->code_.find(kBarrier, non_block_if_close_pos + 1);
        EXPECT_NE(non_block_barrier_pos, std::string::npos);
        EXPECT_LT(non_block_barrier_pos, non_block_loop_close_pos);
        ASSERT_OK(non_block_op->AssembleCode(gpu_info));
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    GatedDeltaNetTestSuite, GatedDeltaNetTest,
    Combine(ValuesIn({::ml_drift::CalculationsPrecision::kF32,
                      ::ml_drift::CalculationsPrecision::kF16}),
            ValuesIn({::ml_drift::TensorStorageType::kBuffer})),
    [](const TestParamInfo<GatedDeltaNetTest::ParamType>& info) {
      return ::ml_drift::ToString(info.param);
    });

}  // namespace
}  // namespace litert::ml_drift
