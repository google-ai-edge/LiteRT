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

#include "ml_drift_delegate/delegate/composite/short_conv_step_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::testing::Combine;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

class ShortConvStepFloatTest : public ::ml_drift::FloatTest {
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
};

absl::Status RunShortConvStepTest(::ml_drift::TestExecutionEnvironment& env,
                                  ::ml_drift::CalculationsPrecision precision,
                                  ::ml_drift::TensorStorageType storage,
                                  int hidden_size, bool with_bias,
                                  int conv_L_cache = 3, bool is_gated = true,
                                  bool use_silu = false) {
  const int state_len = conv_L_cache - 1;
  const int in_channels = is_gated ? (3 * hidden_size) : hidden_size;
  const int num_slices = (hidden_size + 3) / 4;
  ::ml_drift::DataType data_type =
      ::ml_drift::DeduceDataTypeFromPrecision(precision);

  // 1. in_proj [1, 1, 1, in_channels]
  ::ml_drift::TensorDescriptor in_proj_desc(data_type, storage,
                                            ::ml_drift::Layout::kBHWC);
  in_proj_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, in_channels));

  // 2. conv_weight (channels-last) [1, 1, conv_L_cache, hidden_size]
  ::ml_drift::TensorDescriptor conv_weight_desc(data_type, storage,
                                                ::ml_drift::Layout::kBHWC);
  conv_weight_desc.SetBHWCShape(
      ::ml_drift::BHWC(1, 1, conv_L_cache, hidden_size));

  // 3. conv_bias (optional) [1, 1, 1, hidden_size]
  std::unique_ptr<::ml_drift::TensorDescriptor> conv_bias_desc = nullptr;
  if (with_bias) {
    conv_bias_desc = std::make_unique<::ml_drift::TensorDescriptor>(
        data_type, storage, ::ml_drift::Layout::kBHWC);
    conv_bias_desc->SetBHWCShape(::ml_drift::BHWC(1, 1, 1, hidden_size));
  }

  // 4. dst [1, 1, 1, hidden_size]
  ::ml_drift::TensorDescriptor dst_desc(data_type, storage,
                                        ::ml_drift::Layout::kBHWC);
  dst_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, hidden_size));

  // 5. next_state (channels-last, read and updated in-place)
  // [1, 1, state_len, hidden_size]
  ::ml_drift::TensorDescriptor next_state_desc(data_type, storage,
                                               ::ml_drift::Layout::kBHWC);
  next_state_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, state_len, hidden_size));

  // Create Op
  auto op = CreateFusedShortConvStep(in_proj_desc, conv_weight_desc,
                                     conv_bias_desc.get(), dst_desc,
                                     next_state_desc, num_slices, hidden_size,
                                     conv_L_cache, is_gated, use_silu);

  // Synthesize input data
  std::vector<float> in_proj_data(in_channels);
  if (is_gated) {
    for (int i = 0; i < hidden_size; ++i) {
      in_proj_data[i] = 0.5f + 0.1f * (i % 7);                     // b
      in_proj_data[hidden_size + i] = 1.2f - 0.05f * (i % 5);      // c
      in_proj_data[2 * hidden_size + i] = 0.8f + 0.15f * (i % 9);  // x
    }
  } else {
    for (int i = 0; i < hidden_size; ++i) {
      in_proj_data[i] = -0.4f + 0.15f * (i % 9);
    }
  }

  auto state_val = [](int i, int t) -> float {
    return 0.1f * (t + 2) * ((i % 11) + 1);
  };
  std::vector<float> conv_state_data(hidden_size * state_len);
  for (int i = 0; i < hidden_size; ++i) {
    for (int t = 0; t < state_len; ++t) {
      conv_state_data[t * hidden_size + i] = state_val(i, t);
    }
  }

  auto weight_val = [](int i, int k) -> float {
    return 0.1f * (k + 1) + 0.01f * (k + 1) * (i % 13);
  };
  std::vector<float> conv_weight_data(hidden_size * conv_L_cache);
  for (int i = 0; i < hidden_size; ++i) {
    for (int k = 0; k < conv_L_cache; ++k) {
      conv_weight_data[k * hidden_size + i] = weight_val(i, k);
    }
  }

  std::vector<float> conv_bias_data;
  if (with_bias) {
    conv_bias_data.resize(hidden_size);
    for (int i = 0; i < hidden_size; ++i) {
      conv_bias_data[i] = 0.05f * (i % 3);
    }
  }

  // Upload data (conv_state is uploaded into next_state_desc for in-place
  // read/modify/write).
  in_proj_desc.UploadData(in_proj_data.data());
  conv_weight_desc.UploadData(conv_weight_data.data());
  if (with_bias) {
    conv_bias_desc->UploadData(conv_bias_data.data());
  }

  // Initialize output buffers
  std::vector<float> zero_out(hidden_size, 0.0f);
  dst_desc.UploadData(zero_out.data());
  next_state_desc.UploadData(conv_state_data.data());

  std::vector<::ml_drift::TensorDescriptor*> src_cpu = {&in_proj_desc,
                                                        &conv_weight_desc};
  if (with_bias) {
    src_cpu.push_back(conv_bias_desc.get());
  }
  std::vector<::ml_drift::TensorDescriptor*> dst_cpu = {
      &dst_desc, &next_state_desc};

  ABSL_RETURN_IF_ERROR(
      env.ExecuteGPUOperation(src_cpu, dst_cpu, std::move(op)));

  std::vector<float> dst_result(hidden_size);
  dst_desc.DownloadData(dst_result.data());

  std::vector<float> next_state_result(hidden_size * state_len);
  next_state_desc.DownloadData(next_state_result.data());

  // Compute reference results
  const float tol =
      (precision == ::ml_drift::CalculationsPrecision::kF16) ? 1e-2f : 1e-4f;
  for (int i = 0; i < hidden_size; ++i) {
    // Gated mode splits in_proj into [B, C, x] (3 * hidden_size channels) and
    // computes y = C * act(conv1d(B * x)); ungated mode takes x directly
    // (hidden_size channels, equivalent to B = 1, C = 1).
    float p = 0.0f;
    float c = 1.0f;
    if (is_gated) {
      float b = in_proj_data[i];
      c = in_proj_data[hidden_size + i];
      float x = in_proj_data[2 * hidden_size + i];
      p = b * x;
    } else {
      p = in_proj_data[i];
    }

    float conv_val = 0.0f;
    for (int t = 0; t < state_len; ++t) {
      conv_val += state_val(i, t) * weight_val(i, t);
    }
    conv_val += p * weight_val(i, state_len);
    if (with_bias) {
      conv_val += conv_bias_data[i];
    }
    if (use_silu) {
      conv_val = conv_val / (1.0f + std::exp(-conv_val));
    }
    float expected_y = c * conv_val;

    float actual_y = dst_result[i];
    float max_err_y = std::max(tol, tol * std::abs(expected_y));
    if (std::abs(actual_y - expected_y) > max_err_y) {
      return absl::InternalError(absl::StrCat(
          "dst_result mismatch at channel ", i, ": expected ", expected_y,
          ", got ", actual_y,
          " (diff = ", std::abs(actual_y - expected_y), ")"));
    }

    for (int t = 0; t < state_len; ++t) {
      float expected_next_s = (t + 1 < state_len) ? state_val(i, t + 1) : p;
      float actual_next_s = next_state_result[t * hidden_size + i];
      float max_err_s = std::max(tol, tol * std::abs(expected_next_s));
      if (std::abs(actual_next_s - expected_next_s) > max_err_s) {
        return absl::InternalError(absl::StrCat(
            "next_state[", t, "] mismatch at channel ", i, ": expected ",
            expected_next_s, ", got ", actual_next_s));
      }
    }
  }

  return absl::OkStatus();
}

struct ShortConvPrefillTestCase {
  int hidden_size;
  int seq_len;
  std::optional<int> num_valid_tokens;
  int conv_l_cache;
  bool with_bias;
  bool is_gated = true;
  bool use_silu = false;
};

::ml_drift::TensorDescriptor MakeTensorDesc(
    ::ml_drift::DataType data_type, ::ml_drift::TensorStorageType storage,
    const ::ml_drift::BHWC& shape) {
  ::ml_drift::TensorDescriptor desc(data_type, storage,
                                    ::ml_drift::Layout::kBHWC);
  desc.SetBHWCShape(shape);
  return desc;
}

absl::Status CheckNear(absl::string_view name, int i, int j, float expected,
                       float actual, float tol) {
  const float max_err = std::max(tol, tol * std::abs(expected));
  if (std::abs(actual - expected) > max_err) {
    return absl::InternalError(absl::StrCat(name, " mismatch at [", i, ", ", j,
                                            "]: expected ", expected, ", got ",
                                            actual));
  }
  return absl::OkStatus();
}

absl::Status RunShortConvPrefillTest(
    ::ml_drift::TestExecutionEnvironment& env,
    ::ml_drift::CalculationsPrecision precision,
    ::ml_drift::TensorStorageType storage,
    const ShortConvPrefillTestCase& test_case) {
  const int hidden_size = test_case.hidden_size;
  const int seq_len = test_case.seq_len;
  const int conv_L_cache = test_case.conv_l_cache;
  const int num_state_taps = conv_L_cache - 1;
  const int num_slices = (hidden_size + 3) / 4;
  const int in_channels = test_case.is_gated ? (3 * hidden_size) : hidden_size;
  const ::ml_drift::DataType data_type =
      ::ml_drift::DeduceDataTypeFromPrecision(precision);

  // The shapes follow how the delegate maps the composite operands to BHWC:
  // in_proj [1, S, C_in] -> (1, 1, S, C_in), channels-last next_state
  // [1, L - 1, H] -> (1, 1, L - 1, H), channels-last conv_weight [1, L, H] ->
  // (1, 1, L, H), and 1D num_valid_tokens [1] and conv_bias [H] ->
  // (N, 1, 1, 1).
  ::ml_drift::TensorDescriptor in_proj_desc = MakeTensorDesc(
      data_type, storage, ::ml_drift::BHWC(1, 1, seq_len, in_channels));
  ::ml_drift::TensorDescriptor conv_weight_desc = MakeTensorDesc(
      data_type, storage, ::ml_drift::BHWC(1, 1, conv_L_cache, hidden_size));
  std::unique_ptr<::ml_drift::TensorDescriptor> conv_bias_desc;
  if (test_case.with_bias) {
    conv_bias_desc =
        std::make_unique<::ml_drift::TensorDescriptor>(MakeTensorDesc(
            data_type, storage, ::ml_drift::BHWC(hidden_size, 1, 1, 1)));
  }
  std::unique_ptr<::ml_drift::TensorDescriptor> num_valid_tokens_desc;
  if (test_case.num_valid_tokens.has_value()) {
    num_valid_tokens_desc = std::make_unique<::ml_drift::TensorDescriptor>(
        MakeTensorDesc(::ml_drift::DataType::kInt32, storage,
                       ::ml_drift::BHWC(1, 1, 1, 1)));
  }
  ::ml_drift::TensorDescriptor dst_desc = MakeTensorDesc(
      data_type, storage, ::ml_drift::BHWC(1, 1, seq_len, hidden_size));
  ::ml_drift::TensorDescriptor next_state_desc = MakeTensorDesc(
      data_type, storage, ::ml_drift::BHWC(1, 1, num_state_taps, hidden_size));

  auto op = CreateFusedShortConvStep(
      in_proj_desc, conv_weight_desc, conv_bias_desc.get(), dst_desc,
      next_state_desc, num_slices, hidden_size, conv_L_cache,
      test_case.is_gated, test_case.use_silu, num_valid_tokens_desc.get());

  // The inputs vary with both the token and the channel, so that reading the
  // wrong token, channel or tap changes the result.
  std::vector<float> in_proj_data(seq_len * in_channels);
  for (int t = 0; t < seq_len; ++t) {
    float* row = &in_proj_data[t * in_channels];
    if (test_case.is_gated) {
      for (int i = 0; i < hidden_size; ++i) {
        row[i] = 0.2f + 0.1f * ((i + 3 * t) % 7);                      // B
        row[hidden_size + i] = 1.2f - 0.15f * ((2 * i + t) % 5);       // C
        row[2 * hidden_size + i] = -0.6f + 0.15f * ((i + 5 * t) % 9);  // x
      }
    } else {
      for (int i = 0; i < hidden_size; ++i) {
        row[i] = -0.6f + 0.15f * ((i + 5 * t) % 9);
      }
    }
  }
  auto state_val = [](int i, int j) -> float {
    return -0.5f + 0.1f * ((i + 4 * j) % 11);
  };
  std::vector<float> conv_state_data(hidden_size * num_state_taps);
  for (int i = 0; i < hidden_size; ++i) {
    for (int j = 0; j < num_state_taps; ++j) {
      conv_state_data[j * hidden_size + i] = state_val(i, j);
    }
  }
  auto weight_val = [](int i, int k) -> float {
    return (k % 2 == 0 ? 1.0f : -1.0f) * (0.1f + 0.03f * ((i + k) % 13));
  };
  std::vector<float> conv_weight_data(hidden_size * conv_L_cache);
  for (int i = 0; i < hidden_size; ++i) {
    for (int k = 0; k < conv_L_cache; ++k) {
      conv_weight_data[k * hidden_size + i] = weight_val(i, k);
    }
  }
  std::vector<float> conv_bias_data;
  if (test_case.with_bias) {
    conv_bias_data.resize(hidden_size);
    for (int i = 0; i < hidden_size; ++i) {
      conv_bias_data[i] = -0.05f + 0.05f * (i % 3);
    }
  }
  std::vector<int32_t> num_valid_tokens_data;
  if (test_case.num_valid_tokens.has_value()) {
    num_valid_tokens_data = {*test_case.num_valid_tokens};
  }

  in_proj_desc.UploadData(in_proj_data.data());
  conv_weight_desc.UploadData(conv_weight_data.data());
  if (test_case.with_bias) {
    conv_bias_desc->UploadData(conv_bias_data.data());
  }
  if (test_case.num_valid_tokens.has_value()) {
    num_valid_tokens_desc->UploadData(num_valid_tokens_data.data());
  }
  // Fill dst with a sentinel so that elements the kernel does not write fail
  // the comparison; upload initial conv_state into next_state_desc for in-place
  // update.
  const std::vector<float> dst_init(seq_len * hidden_size, -100.0f);
  dst_desc.UploadData(dst_init.data());
  next_state_desc.UploadData(conv_state_data.data());

  std::vector<::ml_drift::TensorDescriptor*> src_cpu = {&in_proj_desc,
                                                        &conv_weight_desc};
  if (test_case.with_bias) {
    src_cpu.push_back(conv_bias_desc.get());
  }
  if (test_case.num_valid_tokens.has_value()) {
    src_cpu.push_back(num_valid_tokens_desc.get());
  }
  std::vector<::ml_drift::TensorDescriptor*> dst_cpu = {&dst_desc,
                                                        &next_state_desc};
  ABSL_RETURN_IF_ERROR(
      env.ExecuteGPUOperation(src_cpu, dst_cpu, std::move(op)));

  std::vector<float> dst_result(seq_len * hidden_size);
  dst_desc.DownloadData(dst_result.data());
  std::vector<float> next_state_result(hidden_size * num_state_taps);
  next_state_desc.DownloadData(next_state_result.data());

  // padded = concat(conv_state, B * x) along the sequence: padded[p] is
  // conv_state tap p for p < L - 1 and B * x of token p - (L - 1) otherwise.
  auto padded = [&](int i, int p) {
    if (p < num_state_taps) {
      return state_val(i, p);
    }
    const float* row = &in_proj_data[(p - num_state_taps) * in_channels];
    return test_case.is_gated ? (row[i] * row[2 * hidden_size + i]) : row[i];
  };
  const float tol =
      (precision == ::ml_drift::CalculationsPrecision::kF16) ? 1e-2f : 1e-4f;
  for (int t = 0; t < seq_len; ++t) {
    for (int i = 0; i < hidden_size; ++i) {
      float conv = test_case.with_bias ? conv_bias_data[i] : 0.0f;
      for (int k = 0; k < conv_L_cache; ++k) {
        conv += weight_val(i, k) * padded(i, t + k);
      }
      if (test_case.use_silu) {
        conv = conv / (1.0f + std::exp(-conv));
      }
      const float expected =
          test_case.is_gated
              ? (in_proj_data[t * in_channels + hidden_size + i] * conv)
              : conv;
      ABSL_RETURN_IF_ERROR(
          CheckNear("y", t, i, expected, dst_result[t * hidden_size + i], tol));
    }
  }
  const int n =
      std::clamp(test_case.num_valid_tokens.value_or(seq_len), 0, seq_len);
  for (int i = 0; i < hidden_size; ++i) {
    for (int j = 0; j < num_state_taps; ++j) {
      ABSL_RETURN_IF_ERROR(CheckNear("next_state", i, j, padded(i, n + j),
                                     next_state_result[j * hidden_size + i],
                                     tol));
    }
  }
  return absl::OkStatus();
}

TEST_P(ShortConvStepFloatTest, SmallSize) {
  ASSERT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                /*hidden_size=*/4, /*with_bias=*/false));
}

TEST_P(ShortConvStepFloatTest, FullSizeHidden2048) {
  ASSERT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                /*hidden_size=*/2048, /*with_bias=*/false));
}

TEST_P(ShortConvStepFloatTest, WithBias) {
  ASSERT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                /*hidden_size=*/2048, /*with_bias=*/true));
}

TEST_P(ShortConvStepFloatTest, PrefillAllTokensValid) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 4,
                                     .seq_len = 5,
                                     .num_valid_tokens = 5,
                                     .conv_l_cache = 3,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillWithoutNumValidTokens) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 6,
                                     .num_valid_tokens = std::nullopt,
                                     .conv_l_cache = 3,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillPaddedSequenceHidden2048) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 2048,
                                     .seq_len = 16,
                                     .num_valid_tokens = 11,
                                     .conv_l_cache = 3,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillFewerValidTokensThanStateTaps) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 6,
                                     .num_valid_tokens = 1,
                                     .conv_l_cache = 3,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillNoValidTokens) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 6,
                                     .num_valid_tokens = 0,
                                     .conv_l_cache = 3,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillSingleTokenWithNumValidTokens) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 1,
                                     .num_valid_tokens = 1,
                                     .conv_l_cache = 3,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillWithBias) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 2048,
                                     .seq_len = 16,
                                     .num_valid_tokens = 16,
                                     .conv_l_cache = 3,
                                     .with_bias = true}));
}

TEST_P(ShortConvStepFloatTest, PrefillConvLCache2) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 7,
                                     .num_valid_tokens = 4,
                                     .conv_l_cache = 2,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillConvLCache4WithBias) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 9,
                                     .num_valid_tokens = 2,
                                     .conv_l_cache = 4,
                                     .with_bias = true}));
}

TEST_P(ShortConvStepFloatTest, SingleTokenConvLCache4WithBias) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 1,
                                     .num_valid_tokens = std::nullopt,
                                     .conv_l_cache = 4,
                                     .with_bias = true}));
}

TEST_P(ShortConvStepFloatTest, PrefillShorterThanStateTaps) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 2,
                                     .num_valid_tokens = std::nullopt,
                                     .conv_l_cache = 4,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillShorterThanStateTapsWithNumValidTokens) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 2,
                                     .num_valid_tokens = 1,
                                     .conv_l_cache = 4,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, PrefillWithoutNumValidTokensConvLCache2) {
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 8,
                                     .seq_len = 5,
                                     .num_valid_tokens = std::nullopt,
                                     .conv_l_cache = 2,
                                     .with_bias = false}));
}

TEST_P(ShortConvStepFloatTest, DecodeAllOptionCombinationsAndConvLengths) {
  for (int conv_l_cache : {2, 3, 4, 7, 8}) {
    for (bool is_gated : {false, true}) {
      for (bool use_silu : {false, true}) {
        for (bool with_bias : {false, true}) {
          ASSERT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                         /*hidden_size=*/16, with_bias,
                                         conv_l_cache, is_gated, use_silu));
        }
      }
    }
  }
}

TEST_P(ShortConvStepFloatTest, DecodeConvLCache7Hidden2048) {
  EXPECT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                 /*hidden_size=*/2048, /*with_bias=*/false,
                                 /*conv_L_cache=*/7, /*is_gated=*/true,
                                 /*use_silu=*/false));
}

TEST_P(ShortConvStepFloatTest, PrefillConvLCache7Hidden2048PaddedAndShort) {
  EXPECT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 2048,
                                     .seq_len = 16,
                                     .num_valid_tokens = 11,
                                     .conv_l_cache = 7,
                                     .with_bias = false,
                                     .is_gated = true,
                                     .use_silu = false}));
  EXPECT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 16,
                                     .seq_len = 10,
                                     .num_valid_tokens = 3,
                                     .conv_l_cache = 7,
                                     .with_bias = false,
                                     .is_gated = true,
                                     .use_silu = false}));
  EXPECT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 16,
                                     .seq_len = 4,
                                     .num_valid_tokens = 2,
                                     .conv_l_cache = 7,
                                     .with_bias = true,
                                     .is_gated = true,
                                     .use_silu = false}));
}

TEST_P(ShortConvStepFloatTest, DecodeHiddenSizeCornerCases) {
  // Covers single channel (1), sub-slice (3), exact single slice (4),
  // non-multiple-of-4 multi-slice (7, 13), and large model dimension (6144).
  for (int hidden_size : {1, 3, 4, 7, 13}) {
    for (int conv_l_cache : {2, 3, 4}) {
      for (bool is_gated : {false, true}) {
        for (bool use_silu : {false, true}) {
          ASSERT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                         hidden_size, /*with_bias=*/true,
                                         conv_l_cache, is_gated, use_silu));
        }
      }
    }
  }
  ASSERT_OK(RunShortConvStepTest(*exec_env, precision(), storage(),
                                 /*hidden_size=*/6144, /*with_bias=*/false,
                                 /*conv_L_cache=*/4, /*is_gated=*/false,
                                 /*use_silu=*/true));
}

TEST_P(ShortConvStepFloatTest, PrefillAllOptionCombinationsAndConvLengths) {
  for (int conv_l_cache : {2, 3, 4, 7, 8}) {
    for (bool is_gated : {false, true}) {
      for (bool use_silu : {false, true}) {
        for (bool with_bias : {false, true}) {
          ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                            {.hidden_size = 16,
                                             .seq_len = 8,
                                             .num_valid_tokens = 5,
                                             .conv_l_cache = conv_l_cache,
                                             .with_bias = with_bias,
                                             .is_gated = is_gated,
                                             .use_silu = use_silu}));
        }
      }
    }
  }
}

TEST_P(ShortConvStepFloatTest, PrefillHiddenSizeAndConvLengthCornerCases) {
  for (int hidden_size : {1, 3, 4, 7, 64}) {
    for (int conv_l_cache : {2, 3, 4}) {
      for (bool is_gated : {false, true}) {
        for (bool use_silu : {false, true}) {
          ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                            {.hidden_size = hidden_size,
                                             .seq_len = 6,
                                             .num_valid_tokens = 4,
                                             .conv_l_cache = conv_l_cache,
                                             .with_bias = true,
                                             .is_gated = is_gated,
                                             .use_silu = use_silu}));
        }
      }
    }
  }
}

TEST_P(ShortConvStepFloatTest, PrefillNumValidTokensVariants) {
  for (int hidden_size : {1, 3, 4, 7, 64}) {
    for (int conv_l_cache : {2, 3, 4}) {
      for (std::optional<int> num_valid :
           {std::optional<int>(0), std::optional<int>(1), std::optional<int>(4),
            std::optional<int>()}) {
        ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                          {.hidden_size = hidden_size,
                                           .seq_len = 6,
                                           .num_valid_tokens = num_valid,
                                           .conv_l_cache = conv_l_cache,
                                           .with_bias = true,
                                           .is_gated = false,
                                           .use_silu = true}));
      }
    }
  }
  ASSERT_OK(RunShortConvPrefillTest(*exec_env, precision(), storage(),
                                    {.hidden_size = 6144,
                                     .seq_len = 6,
                                     .num_valid_tokens = 4,
                                     .conv_l_cache = 4,
                                     .with_bias = false,
                                     .is_gated = false,
                                     .use_silu = true}));
}

TEST_P(ShortConvStepFloatTest, DynamicHeadsAndResidualScaleDecodeAndPrefill) {
  constexpr int kHiddenSize = 64;
  constexpr int kNumHeads = 4;
  constexpr int kHeadDim = kHiddenSize / kNumHeads;
  constexpr int kTaps = 4;
  constexpr int kStateTaps = kTaps - 1;
  constexpr float kResidualScale = 0.33333334f;
  const ::ml_drift::DataType data_type =
      ::ml_drift::DeduceDataTypeFromPrecision(precision());
  const float tol =
      (precision() == ::ml_drift::CalculationsPrecision::kF16) ? 2e-2f : 1e-4f;

  for (int seq_len : {1, 6}) {
    for (bool with_dyn : {false, true}) {
      std::optional<int> num_valid =
          seq_len > 1 ? std::optional<int>(4) : std::nullopt;
      ::ml_drift::TensorDescriptor in_proj_desc = MakeTensorDesc(
          data_type, storage(), ::ml_drift::BHWC(1, 1, seq_len, kHiddenSize));
      ::ml_drift::TensorDescriptor conv_weight_desc = MakeTensorDesc(
          data_type, storage(), ::ml_drift::BHWC(1, 1, kTaps, kHiddenSize));
      std::unique_ptr<::ml_drift::TensorDescriptor> dyn_weight_desc;
      if (with_dyn) {
        dyn_weight_desc = std::make_unique<::ml_drift::TensorDescriptor>(
            MakeTensorDesc(data_type, storage(),
                           ::ml_drift::BHWC(1, 1, seq_len, kNumHeads * kTaps)));
      }
      std::unique_ptr<::ml_drift::TensorDescriptor> num_valid_desc;
      if (num_valid.has_value()) {
        num_valid_desc = std::make_unique<::ml_drift::TensorDescriptor>(
            MakeTensorDesc(::ml_drift::DataType::kInt32, storage(),
                           ::ml_drift::BHWC(1, 1, 1, 1)));
      }
      ::ml_drift::TensorDescriptor dst_desc = MakeTensorDesc(
          data_type, storage(), ::ml_drift::BHWC(1, 1, seq_len, kHiddenSize));
      ::ml_drift::TensorDescriptor next_state_desc =
          MakeTensorDesc(data_type, storage(),
                         ::ml_drift::BHWC(1, 1, kStateTaps, kHiddenSize));

      auto op = CreateFusedShortConvStep(
          in_proj_desc, conv_weight_desc, /*conv_bias_desc=*/nullptr, dst_desc,
          next_state_desc, /*num_slices=*/kHiddenSize / 4, kHiddenSize, kTaps,
          /*is_gated=*/false, /*use_silu=*/false, num_valid_desc.get(),
          with_dyn ? kNumHeads : 0, kResidualScale, dyn_weight_desc.get());

      std::vector<float> in_data(seq_len * kHiddenSize);
      for (int t = 0; t < seq_len; ++t) {
        for (int c = 0; c < kHiddenSize; ++c) {
          in_data[t * kHiddenSize + c] = -0.5f + 0.1f * ((c + 3 * t) % 9);
        }
      }
      std::vector<float> state_data(kStateTaps * kHiddenSize);
      for (int j = 0; j < kStateTaps; ++j) {
        for (int c = 0; c < kHiddenSize; ++c) {
          state_data[j * kHiddenSize + c] = -0.3f + 0.08f * ((c + 5 * j) % 7);
        }
      }
      std::vector<float> weight_data(kTaps * kHiddenSize);
      for (int k = 0; k < kTaps; ++k) {
        for (int c = 0; c < kHiddenSize; ++c) {
          weight_data[k * kHiddenSize + c] =
              (k % 2 == 0 ? 0.2f : -0.15f) + 0.02f * ((c + k) % 5);
        }
      }
      std::vector<float> dyn_data(seq_len * kNumHeads * kTaps, 0.0f);
      if (with_dyn) {
        for (int t = 0; t < seq_len; ++t) {
          for (int h = 0; h < kNumHeads; ++h) {
            for (int lag = 0; lag < kTaps; ++lag) {
              dyn_data[(t * kNumHeads + h) * kTaps + lag] =
                  -0.25f + 0.09f * ((t + 2 * h + 3 * lag) % 7);
            }
          }
        }
        dyn_weight_desc->UploadData(dyn_data.data());
      }
      std::vector<int32_t> valid_data;
      if (num_valid.has_value()) {
        valid_data = {*num_valid};
        num_valid_desc->UploadData(valid_data.data());
      }
      in_proj_desc.UploadData(in_data.data());
      conv_weight_desc.UploadData(weight_data.data());
      const std::vector<float> dst_init(seq_len * kHiddenSize, -99.0f);
      dst_desc.UploadData(dst_init.data());
      next_state_desc.UploadData(state_data.data());

      std::vector<::ml_drift::TensorDescriptor*> src_cpu = {&in_proj_desc,
                                                            &conv_weight_desc};
      if (with_dyn) src_cpu.push_back(dyn_weight_desc.get());
      if (num_valid.has_value()) src_cpu.push_back(num_valid_desc.get());
      std::vector<::ml_drift::TensorDescriptor*> dst_cpu = {&dst_desc,
                                                            &next_state_desc};
      ASSERT_OK(exec_env->ExecuteGPUOperation(src_cpu, dst_cpu, std::move(op)));

      std::vector<float> dst_out(seq_len * kHiddenSize);
      dst_desc.DownloadData(dst_out.data());
      std::vector<float> state_out(kStateTaps * kHiddenSize);
      next_state_desc.DownloadData(state_out.data());

      auto padded = [&](int c, int p) {
        return p < kStateTaps ? state_data[p * kHiddenSize + c]
                              : in_data[(p - kStateTaps) * kHiddenSize + c];
      };
      for (int t = 0; t < seq_len; ++t) {
        for (int c = 0; c < kHiddenSize; ++c) {
          const int h = c / kHeadDim;
          float acc = 0.0f;
          for (int k = 0; k < kTaps; ++k) {
            float w = weight_data[k * kHiddenSize + c];
            if (with_dyn) {
              const int lag = kStateTaps - k;
              w += dyn_data[(t * kNumHeads + h) * kTaps + lag];
            }
            acc += w * padded(c, t + k);
          }
          const float expected =
              (acc + in_data[t * kHiddenSize + c]) * kResidualScale;
          ASSERT_OK(CheckNear("y", t, c, expected, dst_out[t * kHiddenSize + c],
                              tol));
        }
      }
      const int n = num_valid.value_or(seq_len);
      for (int c = 0; c < kHiddenSize; ++c) {
        for (int j = 0; j < kStateTaps; ++j) {
          ASSERT_OK(CheckNear("next_state", c, j, padded(c, n + j),
                              state_out[j * kHiddenSize + c], tol));
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    ShortConvStepFloatTestSuite, ShortConvStepFloatTest,
    Combine(ValuesIn({::ml_drift::CalculationsPrecision::kF32,
                      ::ml_drift::CalculationsPrecision::kF16}),
            ValuesIn({::ml_drift::TensorStorageType::kBuffer})),
    [](const TestParamInfo<ShortConvStepFloatTest::ParamType>& info) {
      return ::ml_drift::ToString(info.param);
    });

}  // namespace
}  // namespace litert::ml_drift
