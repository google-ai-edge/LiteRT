// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/composite/sdpa_transposed_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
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
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_kernel.h"
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_support.h"

namespace litert::ml_drift {
namespace {

using ::testing::Combine;
using ::testing::HasSubstr;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

// Rearranges logical K data [BK, S, H] into the CPU memory order required by
// TensorDescriptor::UploadData to produce the kOSpatialIOGroupO4I4 GPU layout.
absl::Status RearrangeK(const std::vector<float>& data,
                        std::vector<float>& rearranged_data,
                        const ::ml_drift::OHWI weights_shape) {
  if (data.size() != weights_shape.DimensionsProduct()) {
    return absl::InvalidArgumentError(
        "Raw data size does not match weights shape.");
  }
  const int S = weights_shape.o;
  const int BK = weights_shape.h;
  const int H = weights_shape.i;

  if (H % 4 != 0) {
    return absl::InvalidArgumentError(
        "Head dimension H must be a multiple of 4.");
  }
  if (S % 4 != 0) {
    return absl::InvalidArgumentError(
        "Sequence length S must be a multiple of 4.");
  }

  rearranged_data.assign(data.size(), 0.0f);

  for (int bk = 0; bk < BK; ++bk) {
    for (int s = 0; s < S; ++s) {
      for (int h = 0; h < H; ++h) {
        int orig_idx = (bk * S + s) * H + h;
        // Invert UploadData's DSHWBC4 packing for K layout:
        int linear_head_batch = bk * (H / 4) + (h / 4);
        int bk_src = linear_head_batch % BK;
        int h_src_slice = linear_head_batch / BK;
        int h_src = h_src_slice * 4 + (h % 4);
        int rearranged_idx = (bk_src * S + s) * H + h_src;
        rearranged_data[rearranged_idx] = data[orig_idx];
      }
    }
  }
  return absl::OkStatus();
}

// Rearranges logical V data [BK, H, S] into the CPU memory order required by
// TensorDescriptor::UploadData to produce the kOSpatialIOGroupI4O4 GPU layout.
absl::Status RearrangeV(const std::vector<float>& data,
                        std::vector<float>& rearranged_data,
                        const ::ml_drift::OHWI weights_shape) {
  if (data.size() != weights_shape.DimensionsProduct()) {
    return absl::InvalidArgumentError(
        "Raw data size does not match weights shape.");
  }
  const int H = weights_shape.o;
  const int BK = weights_shape.h;
  const int S = weights_shape.i;

  if (H % 4 != 0) {
    return absl::InvalidArgumentError(
        "Head dimension H must be a multiple of 4.");
  }
  if (S % 4 != 0) {
    return absl::InvalidArgumentError(
        "Sequence length S must be a multiple of 4.");
  }

  rearranged_data.assign(data.size(), 0.0f);

  for (int bk = 0; bk < BK; ++bk) {
    for (int h = 0; h < H; ++h) {
      for (int s = 0; s < S; ++s) {
        int orig_idx = (bk * H + h) * S + s;
        // Invert UploadData's DSHWBC4 packing for V layout.
        int rhs = ((bk * (S / 4) + (s / 4)) * (H / 4) + (h / 4)) * 4 + (s % 4);
        int h_src = rhs % H;
        int temp = rhs / H;
        int bk_src = temp % BK;
        int s_src_slice = temp / BK;
        int s_src = s_src_slice * 4 + (h % 4);
        int rearranged_idx = (bk_src * H + h_src) * S + s_src;
        rearranged_data[rearranged_idx] = data[orig_idx];
      }
    }
  }
  return absl::OkStatus();
}

enum class MaskMode { kBool, kFloatAdditive, kNone };

inline std::string ToString(MaskMode mask_mode) {
  switch (mask_mode) {
    case MaskMode::kBool:
      return "BoolMask";
    case MaskMode::kFloatAdditive:
      return "FloatAdditiveMask";
    case MaskMode::kNone:
      return "NoMask";
  }
}

// Computes reference SDPA output on CPU given raw Q, K, V, and mask data.
// `KV` is the number of key/value heads; when it is smaller than the number of
// query heads `BK`, query head `bk` reads KV head `bk / (BK / KV)`, matching
// grouped-query attention. `q_start` is the absolute position of the first
// query token inside the KV cache, which is non-zero when a prompt is
// prefilled in several chunks.
// The fused prefill kernel derives the causal bound from the token positions
// and therefore applies it even when no mask tensor is supplied, whereas the
// decomposed fallback graph attends to every key in that case.
// `implicit_causal` selects which of the two the reference should model;
// it only matters for `MaskMode::kNone`, since the other modes carry causality
// in the mask data.
// Keys at or past `active_tokens` (all `S` keys when it is 0) are not attended,
// matching the active token count the kernels read from the param tensor.
// With the implicit causal bound, prefill query tokens at or past
// `active_tokens` are the padding of a fixed-width prefill signature that
// processes a partial chunk; the fused prefill kernels write zeros for them.
std::vector<float> ComputeSdpaReferenceOutput(
    const std::vector<float>& q_data, const std::vector<float>& k_data,
    const std::vector<float>& v_data, const std::vector<float>& mask_data,
    int BK, int T, int S, int H, MaskMode mask_mode = MaskMode::kBool,
    int KV = 0, int q_start = 0, bool implicit_causal = true,
    int active_tokens = 0, std::optional<float> softcap = std::nullopt,
    bool broadcast_mask = false) {
  if (KV <= 0) KV = BK;
  if (active_tokens <= 0) active_tokens = S;
  const int gqa_ratio = BK / KV;
  const bool enforce_causal =
      broadcast_mask ? (implicit_causal && T > 1) : (T > 1);
  std::vector<float> out_data(BK * T * H, 0.0f);
  for (int bk = 0; bk < BK; ++bk) {
    const int kvh = bk / gqa_ratio;
    for (int t = 0; t < T; ++t) {
      // Absolute position of this query token inside the KV cache.
      const int pos = t + q_start;
      if (mask_mode == MaskMode::kNone && implicit_causal && T > 1 &&
          pos >= active_tokens) {
        continue;  // Padding: the output stays zero.
      }
      std::vector<float> scores(S, -10000.0f);
      for (int s = 0; s < active_tokens; ++s) {
        float score = 0.0f;
        for (int h = 0; h < H; ++h) {
          int q_idx = (bk * T + t) * H + h;
          int k_idx = (kvh * S + s) * H + h;
          score += q_data[q_idx] * k_data[k_idx];
        }
        if (softcap.has_value() && *softcap > 0.0f) {
          score = *softcap * std::tanh(score / *softcap);
        }

        const int mask_idx = (broadcast_mask ? 0 : t) * S + s;
        if (mask_mode == MaskMode::kNone) {
          scores[s] =
              (implicit_causal && T > 1 && s > pos) ? -10000.0f : score;
        } else if (mask_mode == MaskMode::kBool) {
          if (mask_data[mask_idx] != 0.0f && (!enforce_causal || s <= pos)) {
            scores[s] = score;
          }
        } else if (mask_mode == MaskMode::kFloatAdditive) {
          if (enforce_causal && s > pos) {
            scores[s] = -10000.0f;
          } else {
            scores[s] = score + mask_data[mask_idx];
          }
        }
      }

      float max_score = -1e9f;
      for (int s = 0; s < S; ++s) {
        if (scores[s] > max_score) {
          max_score = scores[s];
        }
      }

      float sum_exp = 0.0f;
      std::vector<float> probs(S, 0.0f);
      for (int s = 0; s < S; ++s) {
        probs[s] = std::exp(scores[s] - max_score);
        sum_exp += probs[s];
      }
      for (int s = 0; s < S; ++s) {
        probs[s] /= sum_exp;
      }

      for (int h = 0; h < H; ++h) {
        float val = 0.0f;
        for (int s = 0; s < S; ++s) {
          int v_idx = (kvh * H + h) * S + s;
          val += probs[s] * v_data[v_idx];
        }
        int out_idx = (bk * T + t) * H + h;
        out_data[out_idx] = val;
      }
    }
  }
  return out_data;
}

class SdpaTransposedKernelExecuteTest
    : public ::testing::Test,
      public ::testing::WithParamInterface<
          std::tuple<::ml_drift::CalculationsPrecision,
                     ::ml_drift::TensorStorageType, MaskMode>> {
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
  MaskMode mask_mode() const { return std::get<2>(GetParam()); }
};

bool IsAppleMetal(const ::ml_drift::GpuInfo& gpu_info) {
  return gpu_info.IsApple() && gpu_info.IsApiMetal();
}

// Matches an (actual, expected) pair whose difference is at most
// `abs_tolerance + rel_tolerance * |expected|`.
MATCHER_P2(FloatNearWithRelativeTolerance, abs_tolerance, rel_tolerance,
           absl::StrCat("is within ", abs_tolerance, " + ", rel_tolerance,
                        " * |expected| of expected")) {
  const float actual = std::get<0>(arg);
  const float expected = std::get<1>(arg);
  const float diff = std::abs(actual - expected);
  *result_listener << "which is " << diff << " from " << expected;
  return diff <= abs_tolerance + rel_tolerance * std::abs(expected);
}

// Checks that the decomposed graph in `gpu_model` splits the query rows into
// `expected_score_chunks` chunks (one `strided_slice` per chunk when there is
// more than one). Does nothing when `expected_score_chunks` is not positive.
absl::Status CheckDecomposedSdpaScoreChunks(
    const ::ml_drift::GpuModel& gpu_model, int expected_score_chunks) {
  if (expected_score_chunks <= 0) return absl::OkStatus();
  int num_slices = 0;
  for (const ::ml_drift::GpuNode& node : gpu_model.nodes) {
    if (node.name == "strided_slice") ++num_slices;
  }
  const int num_chunks = num_slices > 0 ? num_slices : 1;
  if (num_chunks != expected_score_chunks) {
    return absl::FailedPreconditionError(
        absl::StrCat("The decomposed graph has ", num_chunks,
                     " score chunks, expected ", expected_score_chunks, "."));
  }
  return absl::OkStatus();
}

// Whether the decomposed graph on `gpu_info` splits score tensors within
// `kMaxDecomposedSdpaScoreBytes`: not on OpenCL and WebGPU, which keep them on
// one GEMM (`DecomposedSdpaScoreChunkBudget`), except for WebGPU on Apple GPUs
// (`PrefersChunkedDecomposedPrefill`).
bool SplitsScoresWithinPrefillBudget(const ::ml_drift::GpuInfo& gpu_info) {
  return DecomposedSdpaScoreChunkBudget(gpu_info, kMaxDecomposedSdpaScoreBytes,
                                        /*max_chunk_bytes=*/0) == 0;
}

// `KV` is the number of key/value heads (defaults to `BK`, i.e. plain MHA) and
// `q_start` is the absolute position of the first query token inside the KV
// cache (non-zero when a prompt is prefilled in several chunks).
// `from_cache_update` selects the packed 4D K/V layout produced by
// `odml.cache_update`; when false the test feeds plain tensors, which routes
// the graph through the decomposed BMM fallback.
// `flatten_output` writes a single-token result as [1, 1, 1, BK * H] instead
// of [1, BK, 1, H], the layout `FuseSdpaTransposedReshape` produces for decode.
// `active_tokens` is the number of filled cache entries written to the param
// tensor (all `S` entries when it is 0).
// For a single-token decode, the mask also hides every key at or past
// `decode_mask_keys` (`active_tokens` when it is 0), as the runtime mask hides
// the unfilled cache entries.
// `param_active_tokens`, when set, is written to the param tensor instead of
// `active_tokens` (e.g. an out-of-range count), while the reference output
// still attends to `active_tokens` keys.
// `force_work_group_flash_prefill` sets the score tensor budget of the
// decomposed prefill graph to 0, so multi-token prefill on backends without the
// MMA prefill kernel (OpenCL, WebGPU) runs on the work-group Flash kernel, and
// checks that the built graph does. Plain K/V tensors, which the Flash kernel
// does not take, keep the decomposed graph with that budget.
// `max_decomposed_score_chunk_bytes` is the chunk budget of the score tensor of
// the decomposed graph. When `expected_score_chunks` is positive, the test also
// checks that the built graph splits the query rows into that many chunks (one
// `strided_slice` per chunk when there is more than one).
// With `select_as_apple_m4_pro`, Metal kernel configs are selected as on a
// 20-core M4 Pro (e.g. GQA head groups and key splits of the wave-SIMD flash
// decode), while the graph still runs on the test device.
absl::Status RunSdpaTransposedTest(
    ::ml_drift::TestExecutionEnvironment& env,
    ::ml_drift::CalculationsPrecision precision,
    ::ml_drift::TensorStorageType storage, int BK = 2, int T = 2, int S = 4,
    int H = 8, MaskMode mask_mode = MaskMode::kBool, int KV = 0,
    int q_start = 0, bool from_cache_update = true, bool is_causal = false,
    bool flatten_output = false, int active_tokens = 0,
    int decode_mask_keys = 0,
    std::optional<int> param_active_tokens = std::nullopt,
    bool force_work_group_flash_prefill = false,
    uint64_t max_decomposed_score_chunk_bytes =
        kMaxDecomposedSdpaScoreChunkBytes,
    int expected_score_chunks = 0,
    std::optional<bool> is_prefill_override = std::nullopt,
    float q_multiplier = 1.0f, bool select_as_apple_m4_pro = false,
    std::optional<float> softcap = std::nullopt, bool broadcast_mask = false) {
  if (KV <= 0) KV = BK;
  if (active_tokens <= 0) active_tokens = S;
  if (decode_mask_keys <= 0) decode_mask_keys = active_tokens;
  if (KV > BK || BK % KV != 0) {
    return absl::InvalidArgumentError(
        "The number of query heads must be a multiple of the number of KV "
        "heads.");
  }
  if (flatten_output && T != 1) {
    return absl::InvalidArgumentError(
        "Only single-token outputs can be flattened.");
  }
  ::ml_drift::GpuInfo builder_gpu_info = env.GetGpuInfo();
  if (select_as_apple_m4_pro && IsAppleMetal(builder_gpu_info)) {
    builder_gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  }
  ::ml_drift::GpuModelBuilder builder(builder_gpu_info, {}, precision, storage);

  ::ml_drift::DataType datatype;
  switch (precision) {
    case ::ml_drift::CalculationsPrecision::kF16:
      datatype = ::ml_drift::DataType::kFloat16;
      break;
    case ::ml_drift::CalculationsPrecision::kF32:
      datatype = ::ml_drift::DataType::kFloat32;
      break;
    default:
      return absl::InvalidArgumentError("Unsupported precision.");
  }

  ::ml_drift::TensorStorageType kv_storage_type =
      from_cache_update ? ::ml_drift::TensorStorageType::kBuffer : storage;

  auto q = builder.AddTensor(::ml_drift::BHWC(1, BK, T, H), datatype);
  auto q_shape = q.tensor_desc.GetBHWCShape();
  auto k = builder.AddTensor(1, KV, S, H, kv_storage_type, datatype);
  auto k_activation_shape = k.tensor_desc.GetBHWCShape();
  auto v = builder.AddTensor(1, KV, H, S, kv_storage_type, datatype);
  auto v_activation_shape = v.tensor_desc.GetBHWCShape();

  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> mask_handle;
  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> mask_feed_handle;
  ::ml_drift::BHWC mask_shape(1, 1, broadcast_mask ? 1 : T, S);

  if (mask_mode == MaskMode::kBool) {
    auto mask_float = builder.AddTensor(mask_shape, datatype);
    mask_feed_handle = mask_float;
    mask_handle = builder.Cast(mask_float, ::ml_drift::DataType::kBool);
  } else if (mask_mode == MaskMode::kFloatAdditive) {
    auto mask_float = builder.AddTensor(mask_shape, datatype);
    mask_feed_handle = mask_float;
    mask_handle = mask_float;
  }

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      param_tensor_cpu;
  param_tensor_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 7);
  // {cache update start index, cache update end index, active tokens}.
  param_tensor_cpu.data = {
      q_start, S, param_active_tokens.value_or(active_tokens), 0, 0, 0, 0};

  ::ml_drift::TensorDescriptor param_desc(
      ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kBHWC);
  param_desc.UploadData(param_tensor_cpu);
  auto param_tensor = builder.AddConstantTensor(std::move(param_desc));

  const ::ml_drift::BHWC out_shape = flatten_output
                                         ? ::ml_drift::BHWC(1, 1, 1, BK * H)
                                         : ::ml_drift::BHWC(1, BK, T, H);
  auto out_tensor = builder.AddTensor(out_shape, datatype);

  SdpaTransposedAttributes attr;
  attr.runtime_check.src_end_ch_index = 2;
  attr.from_cache_update = from_cache_update;
  attr.is_prefill = is_prefill_override.value_or(T > 1);
  attr.is_causal = is_causal;
  attr.softcap = softcap;

  auto k_weights_shape = ::ml_drift::OHWI(
      k_activation_shape.w, k_activation_shape.h, 1, k_activation_shape.c);
  attr.bmm1_weights.weights_shape = k_weights_shape;
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout =
      ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;

  auto v_weights_shape = ::ml_drift::OHWI(
      v_activation_shape.w, v_activation_shape.h, 1, v_activation_shape.c);
  attr.bmm2_weights.weights_shape = v_weights_shape;
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm2_weights.weights_shape);

  std::vector<uint32_t> graph_input_ids = {q.id, k.id, v.id};
  if (mask_handle.has_value()) {
    graph_input_ids.push_back(mask_handle->id);
  }
  graph_input_ids.push_back(param_tensor.id);

  const uint64_t max_decomposed_score_bytes =
      force_work_group_flash_prefill ? 0 : kMaxDecomposedSdpaScoreBytes;
  ABSL_RETURN_IF_ERROR(BuildSdpaTransposedGpuGraph(
      graph_input_ids, out_tensor.id, attr, &builder,
      max_decomposed_score_bytes, max_decomposed_score_chunk_bytes));

  std::vector<std::pair<uint32_t, uint32_t>> model_inputs = {
      {q.id, 0}, {k.id, 1}, {v.id, 2}};
  if (mask_feed_handle.has_value()) {
    model_inputs.push_back({mask_feed_handle->id, 3});
  }

  ::ml_drift::GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel(
      model_inputs,
      std::vector<std::pair<uint32_t, uint32_t>>{{out_tensor.id, 0}},
      &gpu_model));

  if (force_work_group_flash_prefill && from_cache_update && T > 1 &&
      SupportsFusedSdpaKernels(env.GetGpuInfo()) &&
      !SupportsWaveMatrixPrefill(env.GetGpuInfo())) {
    bool uses_work_group_kernel = false;
    for (const ::ml_drift::GpuNode& node : gpu_model.nodes) {
      if (absl::StrContains(node.name, "flash_prefill_sdpa_wg")) {
        uses_work_group_kernel = true;
      }
    }
    if (!uses_work_group_kernel) {
      return absl::FailedPreconditionError(
          "Prefill did not run on the work-group Flash kernel.");
    }
  }

  ABSL_RETURN_IF_ERROR(
      CheckDecomposedSdpaScoreChunks(gpu_model, expected_score_chunks));

  const float q_scale = q_multiplier / std::sqrt(static_cast<float>(H));
  const float inv_q_multiplier = 1.0f / q_multiplier;

  std::vector<float> q_data(BK * T * H, 0.0f);
  for (int bk = 0; bk < BK; ++bk) {
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H; ++h) {
        int idx = (bk * T + t) * H + h;
        q_data[idx] = q_scale * (0.05f * (bk + 1) + 0.02f * (t + 1) +
                                 0.01f * ((h % 8) + 1));
      }
    }
  }

  std::vector<float> k_data(KV * S * H, 0.0f);
  for (int kvh = 0; kvh < KV; ++kvh) {
    for (int s = 0; s < S; ++s) {
      for (int h = 0; h < H; ++h) {
        int idx = (kvh * S + s) * H + h;
        k_data[idx] = inv_q_multiplier * (0.05f * (kvh + 1) + 0.02f * (s + 1) -
                                          0.01f * ((h % 8) + 1));
      }
    }
  }

  std::vector<float> v_data(KV * H * S, 0.0f);
  for (int kvh = 0; kvh < KV; ++kvh) {
    for (int h = 0; h < H; ++h) {
      for (int s = 0; s < S; ++s) {
        int idx = (kvh * H + h) * S + s;
        v_data[idx] = ((h % 8) + 1) * 0.01f + (s + 1) * 0.02f + kvh * 0.05f;
      }
    }
  }

  const int mask_rows = broadcast_mask ? 1 : T;
  std::vector<float> mask_data(mask_rows * S, 0.0f);
  if (mask_mode == MaskMode::kBool) {
    for (int t = 0; t < mask_rows; ++t) {
      for (int s = 0; s < S; ++s) {
        const bool unmasked =
            (broadcast_mask || T == 1)
                ? (s < decode_mask_keys && (s == 0 || s % 4 != 3))
                : (s <= t + q_start);
        mask_data[t * S + s] = unmasked ? 1.0f : 0.0f;
      }
    }
  } else if (mask_mode == MaskMode::kFloatAdditive) {
    for (int t = 0; t < mask_rows; ++t) {
      for (int s = 0; s < S; ++s) {
        const bool unmasked =
            (broadcast_mask || T == 1)
                ? (s < decode_mask_keys && (s == 0 || s % 4 != 3))
                : (s <= t + q_start);
        mask_data[t * S + s] =
            unmasked ? -0.25f * static_cast<float>((t + s) % 4) : -10000.0f;
      }
    }
  }

  // Without a mask tensor (`MaskMode::kNone`), SDPA attends to all active keys
  // unless `attr.is_causal` is set (e.g., when the parser prunes a BOOL causal
  // mask for Flash SDPA).
  std::vector<float> expected_out_data = ComputeSdpaReferenceOutput(
      q_data, k_data, v_data, mask_data, BK, T, S, H, mask_mode, KV, q_start,
      /*implicit_causal=*/is_causal, active_tokens, softcap, broadcast_mask);

  std::vector<float> rearranged_k_data;
  std::vector<float> rearranged_v_data;
  if (from_cache_update) {
    ABSL_RETURN_IF_ERROR(
        RearrangeK(k_data, rearranged_k_data, k_weights_shape));
    ABSL_RETURN_IF_ERROR(
        RearrangeV(v_data, rearranged_v_data, v_weights_shape));
  }

  ::ml_drift::TensorFloat32 q_tensor;
  q_tensor.shape = q_shape;
  q_tensor.data = q_data;

  ::ml_drift::TensorFloat32 k_tensor;
  k_tensor.shape = k_activation_shape;
  k_tensor.data = from_cache_update ? rearranged_k_data : k_data;

  ::ml_drift::TensorFloat32 v_tensor;
  v_tensor.shape = v_activation_shape;
  v_tensor.data = from_cache_update ? rearranged_v_data : v_data;

  std::vector<::ml_drift::TensorFloat32> src_cpu = {q_tensor, k_tensor,
                                                    v_tensor};

  if (mask_mode != MaskMode::kNone) {
    ::ml_drift::TensorFloat32 mask_tensor;
    mask_tensor.shape = mask_shape;
    mask_tensor.data = mask_data;
    src_cpu.push_back(mask_tensor);
  }

  ::ml_drift::TensorFloat32 out_tensor_cpu;
  out_tensor_cpu.shape = out_shape;
  out_tensor_cpu.data.resize(BK * T * H);
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_tensor_cpu};

  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model));

  // At 512 keys the test data produces logits near 100, so half-precision
  // math errs by up to a few hundredths on results near 10. The fused Apple
  // kernels compute in half precision even when F32 is requested. Head dim 512
  // sums four times as many channels per logit as head dim 128, with the same
  // effect on the logit magnitude.
  const bool half_precision_math =
      precision == ::ml_drift::CalculationsPrecision::kF16 ||
      IsAppleMetal(env.GetGpuInfo());
  float tolerance = (half_precision_math && (S >= 512 || H >= 512))
                        ? 6e-2f
                        : ((H > 16) ? 1.5e-2f : 2e-3f);
  // The half-precision error also grows with the magnitude of the result,
  // which reaches about 32 at 1600 keys.
  constexpr float kRelativeTolerance = 4e-3f;
  EXPECT_THAT(out_tensor_cpu.data,
              testing::Pointwise(FloatNearWithRelativeTolerance(
                                     tolerance, kRelativeTolerance),
                                 expected_out_data));

  return absl::OkStatus();
}

TEST_P(SdpaTransposedKernelExecuteTest, BuildAndExecute) {
  auto status =
      RunSdpaTransposedTest(*exec_env, precision(), storage(),
                            /*BK=*/2, /*T=*/2, /*S=*/4, /*H=*/8, mask_mode());
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, BuildAndExecuteLargerDimensions) {
  auto status =
      RunSdpaTransposedTest(*exec_env, precision(), storage(),
                            /*BK=*/4, /*T=*/2, /*S=*/16, /*H=*/64, mask_mode());
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecode) {
  auto status =
      RunSdpaTransposedTest(*exec_env, precision(), storage(),
                            /*BK=*/2, /*T=*/1, /*S=*/4, /*H=*/8, mask_mode());
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeLargerDimensions) {
  auto status =
      RunSdpaTransposedTest(*exec_env, precision(), storage(),
                            /*BK=*/4, /*T=*/1, /*S=*/16, /*H=*/64, mask_mode());
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeHeadDim128) {
  auto status =
      RunSdpaTransposedTest(*exec_env, precision(), storage(),
                            /*BK=*/2, /*T=*/1, /*S=*/32, /*H=*/128,
                            mask_mode());
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeHeadDim128StandardTensors) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/2, /*T=*/1, /*S=*/32, /*H=*/128,
      mask_mode(), /*KV=*/0, /*q_start=*/0, /*from_cache_update=*/false);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiToken) {
  auto status =
      RunSdpaTransposedTest(*exec_env, precision(), storage(),
                            /*BK=*/2, /*T=*/4, /*S=*/8, /*H=*/8, mask_mode());
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, StandardTensorsFallback) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/2, /*T=*/2, /*S=*/4, /*H=*/8,
      mask_mode(), /*KV=*/0, /*q_start=*/0, /*from_cache_update=*/false);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Grouped-query attention: 8 query heads share 2 KV heads. Every query head
// must apply the causal mask against its own token index, which regressed when
// the exporter packed query heads into the sequence dimension.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiTokenGroupedQuery) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/4, /*S=*/8, /*H=*/8,
                                      mask_mode(), /*KV=*/2);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest,
       PrefillMultiTokenGroupedQueryHeadDim128) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/8, /*S=*/16, /*H=*/128,
                                      mask_mode(), /*KV=*/2);
  EXPECT_TRUE(status.ok()) << status.message();
}

// The prefill kernel walks 4 query columns per SIMD group and 8 keys per loop
// iteration, with a separate tail loop once the causal bound is no longer a
// multiple of that step. The cases below exercise that tiling at the head dims
// the Qwen3 models use: several query tiles, several key tiles, and edges that
// do not divide evenly.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim128MultipleQueryTiles) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/24, /*S=*/32, /*H=*/128,
                                      mask_mode(), /*KV=*/2);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim128MultipleKeyTiles) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/64, /*S=*/96, /*H=*/128,
                                      mask_mode(), /*KV=*/2);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Query and key counts that are not multiples of the 8x32 tiling.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim128RaggedTiles) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/13, /*S=*/44, /*H=*/128,
                                      mask_mode(), /*KV=*/2);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim128ChunkedStartOffset) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/16, /*S=*/64, /*H=*/128,
                                      mask_mode(), /*KV=*/2, /*q_start=*/40);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Head dim 64 (two channels per lane instead of four) exercises the same
// tiling with a different per-lane channel split.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim64MultipleTiles) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/20, /*S=*/48, /*H=*/64,
                                      mask_mode(), /*KV=*/4);
  EXPECT_TRUE(status.ok()) << status.message();
}

// LFM2.5-1.2B head geometry (32 query heads, 8 KV heads, head_dim=64) across
// multiple 64-row query tiles, multiple 32-key blocks, and a chunked offset.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillLfm25HeadGeometry) {
  const bool is_causal = (mask_mode() == MaskMode::kNone);
  if (is_causal && !SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/32, /*T=*/64, /*S=*/512,
      /*H=*/64, mask_mode(), /*KV=*/8, /*q_start=*/256,
      /*from_cache_update=*/true, /*is_causal=*/is_causal);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Ragged head_dim=64 prefill where neither T nor active_tokens aligns to the
// 32-key or 8-key V-load boundaries, plus padded query tail columns. With
// `q_start=12` and `active_tokens=41` (`valid_w=29`), MPP query tiles span a
// full tile (`X0=0`), partial-tile epilogue zero-fill (`X0=16`), and prologue
// padded-tile early exit (`X0=32`).
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim64RaggedAndPadded) {
  const bool is_causal = (mask_mode() == MaskMode::kNone);
  if (is_causal && !SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/32, /*T=*/37, /*S=*/52,
      /*H=*/64, mask_mode(), /*KV=*/8, /*q_start=*/12,
      /*from_cache_update=*/true, /*is_causal=*/is_causal,
      /*flatten_output=*/false, /*active_tokens=*/is_causal ? 41 : 52);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Exercises logit softcapping (`softcap * tanh(score / softcap)`) across
// multiple 32-key blocks on head_dim=64 prefill.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim64Softcap) {
  const bool is_causal = (mask_mode() == MaskMode::kNone);
  if (is_causal && !SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/32, /*T=*/32, /*S=*/64,
      /*H=*/64, mask_mode(), /*KV=*/8, /*q_start=*/16,
      /*from_cache_update=*/true, /*is_causal=*/is_causal,
      /*flatten_output=*/false, /*active_tokens=*/0, /*decode_mask_keys=*/0,
      /*param_active_tokens=*/std::nullopt,
      /*force_work_group_flash_prefill=*/false,
      /*max_decomposed_score_chunk_bytes=*/kMaxDecomposedSdpaScoreChunkBytes,
      /*expected_score_chunks=*/0, /*is_prefill_override=*/std::nullopt,
      /*q_multiplier=*/1.0f, /*select_as_apple_m4_pro=*/false,
      /*softcap=*/2.0f);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Plain MHA (`BK == KV`, so `heads_per_tg == 1` and `q_per_head == 64` in the
// MPP prefill kernel) with `T > 64` and `S >= 32`.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim64MultiHeadAttention) {
  const bool is_causal = (mask_mode() == MaskMode::kNone);
  if (is_causal && !SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/70, /*S=*/96,
      /*H=*/64, mask_mode(), /*KV=*/8, /*q_start=*/16,
      /*from_cache_update=*/true, /*is_causal=*/is_causal);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Numerical execution of a row-broadcast `[1, 1, 1, S]` mask with `T > 1`.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillHeadDim64BroadcastMask) {
  if (mask_mode() == MaskMode::kNone) {
    GTEST_SKIP() << "Broadcast mask execution requires a mask tensor.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/32, /*S=*/64,
      /*H=*/64, mask_mode(), /*KV=*/4, /*q_start=*/0,
      /*from_cache_update=*/true, /*is_causal=*/false,
      /*flatten_output=*/false, /*active_tokens=*/0, /*decode_mask_keys=*/0,
      /*param_active_tokens=*/std::nullopt,
      /*force_work_group_flash_prefill=*/false,
      /*max_decomposed_score_chunk_bytes=*/kMaxDecomposedSdpaScoreChunkBytes,
      /*expected_score_chunks=*/0, /*is_prefill_override=*/std::nullopt,
      /*q_multiplier=*/1.0f, /*select_as_apple_m4_pro=*/false,
      /*softcap=*/std::nullopt, /*broadcast_mask=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Verifies that Metal 4 MPP prefill outputs zero on fully-masked query rows and
// ignores fully-masked 32-key blocks (e.g. sliding-window BOOL masks).
TEST_P(SdpaTransposedKernelExecuteTest,
       PrefillMetal4MppFullyMaskedBlockAndRow) {
  constexpr int kQHeads = 8;
  constexpr int kKvHeads = 2;
  constexpr int kTokens = 32;
  constexpr int kCacheSize = 64;
  constexpr int kHeadDim = 64;
  if (mask_mode() != MaskMode::kBool ||
      !SupportsMetal4MppFlashPrefill(
          exec_env->GetGpuInfo(),
          ::ml_drift::BHWC(1, kQHeads, kTokens, kHeadDim))) {
    GTEST_SKIP() << "Requires BOOL mask and Apple10+ Metal 4 MPP prefill.";
  }

  const ::ml_drift::DataType dtype =
      ::ml_drift::DeduceDataTypeFromPrecision(precision());
  ::ml_drift::GpuModelBuilder builder(exec_env->GetGpuInfo(), {}, precision(),
                                      storage());
  auto q = builder.AddTensor(::ml_drift::BHWC(1, kQHeads, kTokens, kHeadDim),
                             dtype);
  auto k = builder.AddTensor(1, kKvHeads, kCacheSize, kHeadDim,
                             ::ml_drift::TensorStorageType::kBuffer, dtype);
  auto v = builder.AddTensor(1, kKvHeads, kHeadDim, kCacheSize,
                             ::ml_drift::TensorStorageType::kBuffer, dtype);
  auto mask_float =
      builder.AddTensor(::ml_drift::BHWC(1, 1, kTokens, kCacheSize), dtype);
  auto mask = builder.Cast(mask_float, ::ml_drift::DataType::kBool);
  auto out = builder.AddTensor(::ml_drift::BHWC(1, kQHeads, kTokens, kHeadDim),
                               dtype);

  SdpaTransposedAttributes attr;
  attr.from_cache_update = true;
  attr.is_prefill = true;
  attr.is_causal = false;
  attr.bmm1_weights.weights_shape =
      ::ml_drift::OHWI(kCacheSize, kKvHeads, 1, kHeadDim);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout =
      ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
  attr.bmm2_weights.weights_shape =
      ::ml_drift::OHWI(kHeadDim, kKvHeads, 1, kCacheSize);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm2_weights.weights_shape);

  ASSERT_TRUE(
      BuildSdpaTransposedGpuGraph({q.id, k.id, v.id, mask.id}, out.id, attr,
                                  &builder)
          .ok());
  ::ml_drift::GpuModel gpu_model;
  ASSERT_TRUE(builder
                  .GetGpuModel({{q.id, 0},
                                {k.id, 1},
                                {v.id, 2},
                                {mask_float.id, 3}},
                               {{out.id, 0}}, &gpu_model)
                  .ok());
  bool has_mpp_node = false;
  for (const ::ml_drift::GpuNode& node : gpu_model.nodes) {
    if (node.name == "flash_prefill_sdpa_mpp") {
      has_mpp_node = true;
    }
  }
  ASSERT_TRUE(has_mpp_node);

  std::vector<float> q_data(kQHeads * kTokens * kHeadDim, 0.0f);
  for (int bk = 0; bk < kQHeads; ++bk) {
    for (int t = 0; t < kTokens; ++t) {
      for (int h = 0; h < kHeadDim; ++h) {
        q_data[(bk * kTokens + t) * kHeadDim + h] =
            0.05f * (bk + 1) + 0.01f * (t + 1) + 0.005f * ((h % 8) + 1);
      }
    }
  }
  std::vector<float> k_data(kKvHeads * kCacheSize * kHeadDim, 0.0f);
  for (int kvh = 0; kvh < kKvHeads; ++kvh) {
    for (int s = 0; s < kCacheSize; ++s) {
      for (int h = 0; h < kHeadDim; ++h) {
        k_data[(kvh * kCacheSize + s) * kHeadDim + h] =
            0.05f * (kvh + 1) + 0.01f * (s + 1) - 0.005f * ((h % 8) + 1);
      }
    }
  }
  std::vector<float> v_data(kKvHeads * kHeadDim * kCacheSize, 0.0f);
  for (int kvh = 0; kvh < kKvHeads; ++kvh) {
    for (int h = 0; h < kHeadDim; ++h) {
      for (int s = 0; s < kCacheSize; ++s) {
        v_data[(kvh * kHeadDim + h) * kCacheSize + s] =
            0.1f + 0.01f * ((h % 8) + 1) + 0.02f * (s + 1);
      }
    }
  }
  // Rows 0..15: completely masked (must output 0).
  // Rows 16..31: entire first 32-key block masked, second 32-key block active.
  std::vector<float> mask_data(kTokens * kCacheSize, 0.0f);
  for (int t = 16; t < kTokens; ++t) {
    for (int s = 32; s < kCacheSize; ++s) {
      mask_data[t * kCacheSize + s] = 1.0f;
    }
  }

  std::vector<float> expected_out(kQHeads * kTokens * kHeadDim, 0.0f);
  const int gqa_ratio = kQHeads / kKvHeads;
  for (int bk = 0; bk < kQHeads; ++bk) {
    const int kvh = bk / gqa_ratio;
    for (int t = 16; t < kTokens; ++t) {
      std::vector<float> scores(32, 0.0f);
      float max_score = -1e9f;
      for (int s = 32; s < kCacheSize; ++s) {
        float score = 0.0f;
        for (int h = 0; h < kHeadDim; ++h) {
          score += q_data[(bk * kTokens + t) * kHeadDim + h] *
                   k_data[(kvh * kCacheSize + s) * kHeadDim + h];
        }
        scores[s - 32] = score;
        max_score = std::max(max_score, score);
      }
      float sum_exp = 0.0f;
      for (float& sc : scores) {
        sc = std::exp(sc - max_score);
        sum_exp += sc;
      }
      for (int h = 0; h < kHeadDim; ++h) {
        float val = 0.0f;
        for (int s = 32; s < kCacheSize; ++s) {
          val += (scores[s - 32] / sum_exp) *
                 v_data[(kvh * kHeadDim + h) * kCacheSize + s];
        }
        expected_out[(bk * kTokens + t) * kHeadDim + h] = val;
      }
    }
  }

  std::vector<float> rearranged_k;
  std::vector<float> rearranged_v;
  ASSERT_TRUE(
      RearrangeK(k_data, rearranged_k, attr.bmm1_weights.weights_shape).ok());
  ASSERT_TRUE(
      RearrangeV(v_data, rearranged_v, attr.bmm2_weights.weights_shape).ok());

  ::ml_drift::TensorFloat32 q_tensor;
  q_tensor.shape = q.tensor_desc.GetBHWCShape();
  q_tensor.data = std::move(q_data);
  ::ml_drift::TensorFloat32 k_tensor;
  k_tensor.shape = k.tensor_desc.GetBHWCShape();
  k_tensor.data = std::move(rearranged_k);
  ::ml_drift::TensorFloat32 v_tensor;
  v_tensor.shape = v.tensor_desc.GetBHWCShape();
  v_tensor.data = std::move(rearranged_v);
  ::ml_drift::TensorFloat32 mask_tensor;
  mask_tensor.shape = mask_float.tensor_desc.GetBHWCShape();
  mask_tensor.data = std::move(mask_data);
  ::ml_drift::TensorFloat32 out_tensor;
  out_tensor.shape = out.tensor_desc.GetBHWCShape();
  out_tensor.data.resize(kQHeads * kTokens * kHeadDim);

  std::vector<::ml_drift::TensorFloat32> src_cpu = {q_tensor, k_tensor,
                                                    v_tensor, mask_tensor};
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_tensor};
  ASSERT_TRUE(exec_env->ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model).ok());
  EXPECT_THAT(out_tensor.data,
              testing::Pointwise(FloatNearWithRelativeTolerance(1.5e-2f, 4e-3f),
                                 expected_out));
}

// Second chunk of a chunked prefill: the four query tokens sit at absolute
// positions 4..7 of the KV cache and may attend to everything before them.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiTokenChunkedStartOffset) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/2, /*T=*/4, /*S=*/8, /*H=*/8,
                                      mask_mode(), /*KV=*/2, /*q_start=*/4);
  EXPECT_TRUE(status.ok()) << status.message();
}

// The two tests below mirror the real Qwen3 head geometries at a key count
// large enough to exercise both the safe 8-key main loop and the masked tail,
// with a chunk offset. They differ only in the query head count (and therefore
// the GQA ratio), which is the only attention-shape difference between the
// 0.6B model, which retrieves correctly at long context, and the 4B model,
// which does not.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillQwen3_0_6BHeadGeometry) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/16, /*T=*/32, /*S=*/512, /*H=*/128,
                                      mask_mode(), /*KV=*/8, /*q_start=*/256);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillQwen3_4BHeadGeometry) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/32, /*T=*/32, /*S=*/512, /*H=*/128,
                                      mask_mode(), /*KV=*/8, /*q_start=*/256);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Grouped-query decode. On the Metal backend, head dim 128 selects the fused
// flash-decode kernel and OpenCL selects the portable flash-decode kernel;
// elsewhere the decomposed graph folds each group of query heads into the
// token axis.
TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeGroupedQuery) {
  auto status = RunSdpaTransposedTest(*exec_env, precision(), storage(),
                                      /*BK=*/8, /*T=*/1, /*S=*/32, /*H=*/128,
                                      mask_mode(), /*KV=*/2);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Qwen3 0.6B decode as it reaches the delegate: 16 query heads share 8 KV
// heads, the output is flattened to [1, 1, 1, 16 * 128], and the token being
// decoded is the last of a full 512-entry cache, so every key is visible.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeQwen3_0_6BHeadGeometryFlattenedOutput) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/512,
      /*H=*/128, mask_mode(), /*KV=*/8, /*q_start=*/511,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

// The number of filled cache entries for a decode test. The decomposed graph
// ignores the active token count and relies on the mask to hide the unfilled
// entries, so without a mask the whole cache counts as filled.
int FilledCacheEntries(MaskMode mask_mode, int filled, int cache_size) {
  return mask_mode == MaskMode::kNone ? cache_size : filled;
}

// Qwen3 0.6B decode in a partly filled 1280-entry cache: 1101 entries are
// filled. The portable flash-decode kernel splits the keys of each K/V head
// across 5 work groups, so the last split is shorter than the others and ends
// one key into a block of 4 keys.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeQwen3_0_6BHeadGeometryPartlyFilledCache) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/1280,
      /*H=*/128, mask_mode(), /*KV=*/8, /*q_start=*/1100,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 1101, 1280));
  EXPECT_TRUE(status.ok()) << status.message();
}

// The param tensor marks the whole 1280-entry cache as filled, but the mask
// hides every key after position 700. Of the 5 key splits of the portable
// flash-decode kernel, the third is partly visible and the last two have no
// visible key.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeQwen3_0_6BHeadGeometryMaskHidesTrailingSplits) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/1280,
      /*H=*/128, mask_mode(), /*KV=*/8, /*q_start=*/700,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/0, /*decode_mask_keys=*/701);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Four query heads per KV head: the portable flash-decode kernel splits the
// keys of each K/V head in two, and each work item scores two keys.
TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeGroupSizeFour) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/600,
      /*H=*/64, mask_mode(), /*KV=*/2, /*q_start=*/560,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/false,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 561, 600));
  EXPECT_TRUE(status.ok()) << status.message();
}

// Eight query heads per KV head: the work-group Flash-Decode kernel keeps the
// keys of the K/V head in one work group, which walks them in two chunks and
// rescales the running softmax between them.
TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeGroupSizeEight) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/300,
      /*H=*/128, mask_mode(), /*KV=*/1, /*q_start=*/280,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 281, 300));
  EXPECT_TRUE(status.ok()) << status.message();
}

// Sixteen query heads per KV head: exceeds the per-work-group head cap (8), so
// the work-group Flash-Decode kernel partitions the 16 query heads across 2
// work groups of 8 heads each per key split.
TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeGroupSizeSixteen) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/300,
      /*H=*/64, mask_mode(), /*KV=*/1, /*q_start=*/280,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 281, 300));
  EXPECT_TRUE(status.ok()) << status.message();
}

// Eight query heads per KV head for 8 KV heads in a 1600-entry cache with 1501
// filled entries: the work-group Flash-Decode kernel splits the keys of each
// K/V head across 5 work groups, each of which walks its keys in two chunks.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeSplitKeysWithSeveralChunks) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/64, /*T=*/1, /*S=*/1600,
      /*H=*/64, mask_mode(), /*KV=*/8, /*q_start=*/1500,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/false,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 1501, 1600));
  EXPECT_TRUE(status.ok()) << status.message();
}

// Gemma 4 sliding-window decode: head dim 256 (64 channel slices) with 4 query
// heads per KV head and a flattened output.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGemma4SlidingHeadDim256FlattenedOutput) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/64,
      /*H=*/256, mask_mode(), /*KV=*/2, /*q_start=*/63,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Qwen3.5 full-attention decode: head dim 256, 8 query heads sharing 2 KV
// heads, flattened [1, 1, 1, 2048] output.
TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeQwen35HeadDim256) {
  for (bool from_cache_update : {true, false}) {
    const int s = from_cache_update ? 600 : 64;
    const int q_start = from_cache_update ? 560 : 0;
    const int active_tokens =
        from_cache_update ? FilledCacheEntries(mask_mode(), 561, 600) : 0;
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/s,
        /*H=*/256, mask_mode(), /*KV=*/2, q_start, from_cache_update,
        /*is_causal=*/false, /*flatten_output=*/true, active_tokens);
    EXPECT_TRUE(status.ok()) << "from_cache_update=" << from_cache_update
                             << ": " << status.message();
  }
}

// Non-power-of-two head dims whose channel slices do not fill the 32 lanes of
// a wave: on Metal, the wave-SIMD decode kernel walks the slices in passes of
// 32 lanes and leaves the lanes past the last slice idle. Head dim 80 has 20
// slices (1 pass), 192 has 48 (2 passes) and 320 has 80 (3 passes; above 256,
// it takes this kernel since 80 slices do not divide the work-group kernel's
// 256 work items).
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeNonPowerOfTwoHeadDims) {
  for (int head_dim : {80, 192, 320}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/600,
        /*H=*/head_dim, mask_mode(), /*KV=*/2, /*q_start=*/560,
        /*from_cache_update=*/true, /*is_causal=*/false,
        /*flatten_output=*/true,
        /*active_tokens=*/FilledCacheEntries(mask_mode(), 561, 600));
    EXPECT_TRUE(status.ok())
        << "head_dim=" << head_dim << ": " << status.message();
  }
}

// The wave-SIMD flash decode is generated for one fixed work group size. When
// the compiled pipeline allows fewer threads (paravirtualized Apple GPUs), it
// must offer no dispatch: every GPU backend then fails tuning with "No dispatch
// parameters to launch kernel" instead of launching a work group that the
// pipeline rejects and that silently writes nothing.
TEST(SdpaTransposedKernelTest,
     WaveSimdFlashDecodeHasNoDispatchAbovePipelineLimit) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.supported_wave_sizes = {32};
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_0;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;

  // Qwen3.5 full-attention decode: 8 query heads share 2 KV heads of head dim
  // 256, with a flattened output.
  constexpr int kQHeads = 8;
  constexpr int kKvHeads = 2;
  constexpr int kHeadDim = 256;
  constexpr int kCacheSize = 600;
  const ::ml_drift::BHWC q_shape(1, kQHeads, 1, kHeadDim);
  ASSERT_TRUE(
      GetFlashDecodeConfig(gpu_info, q_shape,
                           ::ml_drift::BHWC(1, kKvHeads, kCacheSize, kHeadDim))
          .use_wave_simd);

  const ::ml_drift::DataType dtype = ::ml_drift::DataType::kFloat16;
  ::ml_drift::GpuModelBuilder builder(gpu_info, {},
                                      ::ml_drift::CalculationsPrecision::kF16,
                                      ::ml_drift::TensorStorageType::kBuffer);
  auto q = builder.AddTensor(q_shape, dtype);
  auto k = builder.AddTensor(1, kKvHeads, kCacheSize, kHeadDim,
                             ::ml_drift::TensorStorageType::kBuffer, dtype);
  auto v = builder.AddTensor(1, kKvHeads, kHeadDim, kCacheSize,
                             ::ml_drift::TensorStorageType::kBuffer, dtype);
  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      param_cpu;
  param_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 7);
  param_cpu.data = {kCacheSize - 1, kCacheSize, kCacheSize, 0, 0, 0, 0};
  ::ml_drift::TensorDescriptor param_desc(
      ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kBHWC);
  param_desc.UploadData(param_cpu);
  auto param = builder.AddConstantTensor(std::move(param_desc));
  auto out =
      builder.AddTensor(::ml_drift::BHWC(1, 1, 1, kQHeads * kHeadDim), dtype);

  SdpaTransposedAttributes attr;
  attr.runtime_check.src_end_ch_index = 2;
  attr.from_cache_update = true;
  attr.is_prefill = false;
  const ::ml_drift::BHWC k_shape = k.tensor_desc.GetBHWCShape();
  attr.bmm1_weights.weights_shape =
      ::ml_drift::OHWI(k_shape.w, k_shape.h, 1, k_shape.c);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout =
      ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
  const ::ml_drift::BHWC v_shape = v.tensor_desc.GetBHWCShape();
  attr.bmm2_weights.weights_shape =
      ::ml_drift::OHWI(v_shape.w, v_shape.h, 1, v_shape.c);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm2_weights.weights_shape);
  const absl::Status build_status = BuildSdpaTransposedGpuGraph(
      {q.id, k.id, v.id, param.id}, out.id, attr, &builder);
  ASSERT_TRUE(build_status.ok()) << build_status.message();
  ::ml_drift::GpuModel gpu_model;
  const absl::Status model_status = builder.GetGpuModel(
      {{q.id, 0}, {k.id, 1}, {v.id, 2}}, {{out.id, 0}}, &gpu_model);
  ASSERT_TRUE(model_status.ok()) << model_status.message();

  const ::ml_drift::GPUOperation* flash_decode = nullptr;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == "flash_decode_sdpa" ||
        node.name == "flash_decode_sdpa_split") {
      flash_decode = node.gpu_operation.get();
    }
  }
  ASSERT_NE(flash_decode, nullptr);
  const ::ml_drift::int3 work_group = flash_decode->work_group_size_;
  const int launch_size = work_group.x * work_group.y * work_group.z;

  std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
  // The pipeline allows fewer threads than the launch: no dispatch.
  flash_decode->GetPossibleDispatches(
      ::ml_drift::TuningType::kFast, gpu_info,
      ::ml_drift::KernelInfo{/*private_memory_size=*/0,
                             /*max_work_group_size=*/launch_size - 32},
      &dispatches);
  EXPECT_TRUE(dispatches.empty());
  // A limit equal to the launch size, or no reported limit (0): the fixed
  // work group.
  for (const int max_work_group_size : {launch_size, 0}) {
    flash_decode->GetPossibleDispatches(
        ::ml_drift::TuningType::kFast, gpu_info,
        ::ml_drift::KernelInfo{/*private_memory_size=*/0, max_work_group_size},
        &dispatches);
    ASSERT_EQ(dispatches.size(), 1u) << max_work_group_size;
    EXPECT_EQ(dispatches[0].work_group_size.x, work_group.x);
    EXPECT_EQ(dispatches[0].work_group_size.y, work_group.y);
    EXPECT_EQ(dispatches[0].work_group_size.z, work_group.z);
  }
}

// Shape of a destination tensor, so that an operation computes its dispatch
// grid without a GPU device.
class ShapeOnlyTensor : public ::ml_drift::GpuSpatialTensor {
 public:
  explicit ShapeOnlyTensor(const ::ml_drift::BHWC& shape) : shape_(shape) {}
  int Width() const override { return shape_.w; }
  int Height() const override { return shape_.h; }
  int Depth() const override { return 1; }
  int Channels() const override { return shape_.c; }
  int Slices() const override { return (shape_.c + 3) / 4; }
  int Batch() const override { return shape_.b; }
  ::ml_drift::TensorDescriptor GetDescriptor() const override { return {}; }

 private:
  ::ml_drift::BHWC shape_;
};

// An Apple Metal GPU with a 1024-thread work group limit.
::ml_drift::GpuInfo AppleMetalGpuInfo(
    const std::string& device, ::ml_drift::MetalLanguageVersion version) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.supported_wave_sizes = {32};
  gpu_info.apple_info = ::ml_drift::AppleInfo(device);
  gpu_info.metal_info.language_version = version;
  gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs =
      version == ::ml_drift::MetalLanguageVersion::kMetal4_0;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  return gpu_info;
}

// Builds a BOOL-masked F16 prefill of `q_heads` query heads sharing `kv_heads`
// K/V heads for `tokens` query tokens over a `tokens`-entry cache, and returns
// the dispatches of its fused Flash-Attention prefill operation `node_name`
// for a pipeline that allows `max_work_group_size` threads (0 for no limit).
// If `code` is not null, it receives the generated kernel code.
void GetFlashPrefillDispatches(
    const ::ml_drift::GpuInfo& gpu_info, int q_heads, int kv_heads, int tokens,
    int head_dim, const std::string& node_name, int max_work_group_size,
    std::vector<::ml_drift::GPUOperation::DispatchInfo>* dispatches,
    std::string* code = nullptr) {
  const ::ml_drift::DataType dtype = ::ml_drift::DataType::kFloat16;
  ::ml_drift::GpuModelBuilder builder(gpu_info, {},
                                      ::ml_drift::CalculationsPrecision::kF16,
                                      ::ml_drift::TensorStorageType::kBuffer);
  const ::ml_drift::BHWC q_shape(1, q_heads, tokens, head_dim);
  auto q = builder.AddTensor(q_shape, dtype);
  auto k = builder.AddTensor(1, kv_heads, tokens, head_dim,
                             ::ml_drift::TensorStorageType::kBuffer, dtype);
  auto v = builder.AddTensor(1, kv_heads, head_dim, tokens,
                             ::ml_drift::TensorStorageType::kBuffer, dtype);
  auto mask_float =
      builder.AddTensor(::ml_drift::BHWC(1, 1, tokens, tokens), dtype);
  auto mask = builder.Cast(mask_float, ::ml_drift::DataType::kBool);
  auto out = builder.AddTensor(q_shape, dtype);

  SdpaTransposedAttributes attr;
  attr.from_cache_update = true;
  attr.is_prefill = true;
  attr.is_causal = false;
  attr.bmm1_weights.weights_shape =
      ::ml_drift::OHWI(tokens, kv_heads, 1, head_dim);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout =
      ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
  attr.bmm2_weights.weights_shape =
      ::ml_drift::OHWI(head_dim, kv_heads, 1, tokens);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kFloat32, attr.bmm2_weights.weights_shape);
  const absl::Status build_status = BuildSdpaTransposedGpuGraph(
      {q.id, k.id, v.id, mask.id}, out.id, attr, &builder);
  ASSERT_TRUE(build_status.ok()) << build_status.message();
  ::ml_drift::GpuModel gpu_model;
  const absl::Status model_status =
      builder.GetGpuModel({{q.id, 0}, {k.id, 1}, {v.id, 2}, {mask_float.id, 3}},
                          {{out.id, 0}}, &gpu_model);
  ASSERT_TRUE(model_status.ok()) << model_status.message();

  ::ml_drift::GPUOperation* prefill = nullptr;
  for (auto& node : gpu_model.nodes) {
    if (node.name == node_name) {
      prefill = node.gpu_operation.get();
    }
  }
  ASSERT_NE(prefill, nullptr) << node_name;
  if (code != nullptr) {
    *code = prefill->code_;
  }
  ShapeOnlyTensor dst(q_shape);
  prefill->SetDst(&dst);
  prefill->RecalculateGridSize();
  prefill->GetPossibleDispatches(
      ::ml_drift::TuningType::kFast, gpu_info,
      ::ml_drift::KernelInfo{/*private_memory_size=*/0, max_work_group_size},
      dispatches);
  // The kernel is generated for one work group size, which is also the
  // operation's default work group.
  for (const auto& dispatch : *dispatches) {
    EXPECT_EQ(dispatch.work_group_size, prefill->work_group_size_);
  }
}

// Muse-Glimmer-1.5-30B attention (32 query heads share 2 K/V heads of head dim
// 128) on an M5 Max: 1024 query rows leave enough work groups for 16 heads per
// work group, each with one 16-row SIMD group, so 512-thread work groups cover
// 64 query tiles of 2 head groups. The kernel is generated for exactly 512
// threads, so a pipeline that allows fewer offers no dispatch.
TEST(SdpaTransposedKernelTest, Metal4MppPrefillGroupsSixteenGqaHeads) {
  const ::ml_drift::GpuInfo m5_max = AppleMetalGpuInfo(
      "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);
  ASSERT_TRUE(SupportsMetal4MppFlashPrefill(
      m5_max, ::ml_drift::BHWC(1, 32, 1024, 128)));

  for (const int max_work_group_size : {512, 0}) {
    std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
    std::string code;
    GetFlashPrefillDispatches(m5_max, /*q_heads=*/32, /*kv_heads=*/2,
                              /*tokens=*/1024, /*head_dim=*/128,
                              "flash_prefill_sdpa_mpp", max_work_group_size,
                              &dispatches, &code);
    ASSERT_EQ(dispatches.size(), 1u) << max_work_group_size;
    EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(1, 512, 1));
    EXPECT_EQ(dispatches[0].work_groups_count, ::ml_drift::int3(64, 2, 1));
    // 16 SIMD groups load the 32 K slices of a key in 2 passes, and 4 blocks
    // of 128 threads load the 32 V keys in 2 passes of 4 keys each.
    EXPECT_THAT(code, HasSubstr("for (int r = 0; r < 2; ++r) {\n"
                                "      int c_sl = r * 16 + k_cg;\n"));
    EXPECT_THAT(code, HasSubstr("for (int g0 = 0; g0 < 2; ++g0) {\n"
                                "        int g = g0 * 4 + v_sub;\n"
                                "        int lk = g * 4 + v_k_sub;\n"));
  }

  std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
  GetFlashPrefillDispatches(m5_max, /*q_heads=*/32, /*kv_heads=*/2,
                            /*tokens=*/1024, /*head_dim=*/128,
                            "flash_prefill_sdpa_mpp",
                            /*max_work_group_size=*/480, &dispatches);
  EXPECT_TRUE(dispatches.empty());
}

// A GQA ratio of 8 (32 query heads share 4 K/V heads of head dim 128) on an M5
// Max groups 8 heads per work group: 256-thread work groups cover 64 query
// tiles of 4 head groups, and a pipeline that allows fewer threads offers no
// dispatch.
TEST(SdpaTransposedKernelTest, Metal4MppPrefillGroupsEightGqaHeads) {
  const ::ml_drift::GpuInfo m5_max = AppleMetalGpuInfo(
      "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);
  for (const int max_work_group_size : {256, 0}) {
    std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
    std::string code;
    GetFlashPrefillDispatches(m5_max, /*q_heads=*/32, /*kv_heads=*/4,
                              /*tokens=*/1024, /*head_dim=*/128,
                              "flash_prefill_sdpa_mpp", max_work_group_size,
                              &dispatches, &code);
    ASSERT_EQ(dispatches.size(), 1u) << max_work_group_size;
    EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(1, 256, 1));
    EXPECT_EQ(dispatches[0].work_groups_count, ::ml_drift::int3(64, 4, 1));
    // 8 SIMD groups load the 32 K slices of a key in 4 passes, and 2 blocks
    // of 128 threads load the 32 V keys in 4 passes of 4 keys each.
    EXPECT_THAT(code, HasSubstr("for (int r = 0; r < 4; ++r) {\n"
                                "      int c_sl = r * 8 + k_cg;\n"));
    EXPECT_THAT(code, HasSubstr("for (int g0 = 0; g0 < 4; ++g0) {\n"
                                "        int g = g0 * 2 + v_sub;\n"
                                "        int lk = g * 4 + v_k_sub;\n"));
  }

  std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
  GetFlashPrefillDispatches(m5_max, /*q_heads=*/32, /*kv_heads=*/4,
                            /*tokens=*/1024, /*head_dim=*/128,
                            "flash_prefill_sdpa_mpp",
                            /*max_work_group_size=*/224, &dispatches);
  EXPECT_TRUE(dispatches.empty());
}

// A GQA ratio of 2 at head dim 64 on an M5 Max keeps the 128-thread geometry
// of 1 or 2 heads: 2 heads of 32 query rows each, so 64 query rows of 8 query
// heads take 2 query tiles of 4 head groups. 4 SIMD groups load the 16 K
// slices of a key in 4 passes, and the 128 threads load the 32 V keys in 4
// passes of 8 keys each (2 blocks of 4 keys).
TEST(SdpaTransposedKernelTest, Metal4MppPrefillHeadDim64GroupsTwoGqaHeads) {
  const ::ml_drift::GpuInfo m5_max = AppleMetalGpuInfo(
      "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);
  std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
  std::string code;
  GetFlashPrefillDispatches(m5_max, /*q_heads=*/8, /*kv_heads=*/4,
                            /*tokens=*/64, /*head_dim=*/64,
                            "flash_prefill_sdpa_mpp", /*max_work_group_size=*/0,
                            &dispatches, &code);
  ASSERT_EQ(dispatches.size(), 1u);
  EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(1, 128, 1));
  EXPECT_EQ(dispatches[0].work_groups_count, ::ml_drift::int3(2, 4, 1));
  EXPECT_THAT(code, HasSubstr("for (int r = 0; r < 4; ++r) {\n"
                              "      int c_sl = r * 4 + k_cg;\n"));
  EXPECT_THAT(code,
              HasSubstr("for (int g0 = 0; g0 < 4; ++g0) {\n"
                        "        int g = g0 * 1 + v_sub;\n"
                        "        int lk = g * 8 + v_blk2 * 4 + v_k_sub;\n"));
}

// Without Metal 4 MPP (M4 Pro), the prefill kernel keeps 128-thread work
// groups of 32 query rows: a GQA ratio of 2 gives 2 heads of 16 rows each, so
// 64 query rows of 8 query heads take 4 query tiles of 4 head groups.
TEST(SdpaTransposedKernelTest, WaveMatrixPrefillGroupsTwoGqaHeads) {
  const ::ml_drift::GpuInfo m4_pro = AppleMetalGpuInfo(
      "apple m4 pro", ::ml_drift::MetalLanguageVersion::kMetal3_0);
  std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
  GetFlashPrefillDispatches(m4_pro, /*q_heads=*/8, /*kv_heads=*/4,
                            /*tokens=*/64, /*head_dim=*/128,
                            "flash_prefill_sdpa", /*max_work_group_size=*/0,
                            &dispatches);
  ASSERT_EQ(dispatches.size(), 1u);
  EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(1, 128, 1));
  EXPECT_EQ(dispatches[0].work_groups_count, ::ml_drift::int3(4, 4, 1));
}

// GQA head groups and key splits of the wave-SIMD flash decode. Kernel configs
// are selected as on a 20-core M4 Pro: test devices with fewer compute units
// (e.g. the paravirtualized Apple GPUs on Forge report 4) keep one head per
// work group and one split. Each case also checks the selected config, so a
// routing change cannot silently drop the coverage:
// - head dims 256 (Qwen3.5-0.8B), 128 and 80 (20 slices, so idle lanes) group
//   2, 4 and 4 query heads per work group and split the keys;
// - head dim 192 (48 slices) groups 2 heads with a partial last slice pass;
// - GQA group 3 cannot form 2-head groups and keeps one head per work group.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGqaHeadGroupsAndSplitKeys) {
  if (!IsAppleMetal(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "GQA head groups and key splits are configs of the "
                    "wave-SIMD (Metal) flash decode.";
  }
  ::ml_drift::GpuInfo m4_pro = exec_env->GetGpuInfo();
  m4_pro.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
  struct Case {
    int q_heads;
    int kv_heads;
    int head_dim;
    int cache_size;
    int expected_heads;
    int expected_splits;
  };
  const Case cases[] = {
      {8, 2, 256, 1280, 2, 5}, {8, 2, 128, 1280, 4, 5}, {8, 2, 80, 600, 4, 2},
      {4, 2, 192, 1024, 2, 4}, {6, 2, 192, 400, 1, 1},
  };
  for (const Case& c : cases) {
    const FlashDecodeConfig config = GetFlashDecodeConfig(
        m4_pro, ::ml_drift::BHWC(1, c.q_heads, 1, c.head_dim),
        ::ml_drift::BHWC(1, c.kv_heads, c.cache_size, c.head_dim));
    ASSERT_TRUE(config.use_wave_simd) << "head_dim=" << c.head_dim;
    EXPECT_EQ(config.heads, c.expected_heads) << "head_dim=" << c.head_dim;
    EXPECT_EQ(config.splits, c.expected_splits) << "head_dim=" << c.head_dim;
    const int q_start = c.cache_size - 40;
    const int active_tokens =
        FilledCacheEntries(mask_mode(), q_start + 1, c.cache_size);
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), c.q_heads, /*T=*/1, c.cache_size,
        c.head_dim, mask_mode(), c.kv_heads, q_start,
        /*from_cache_update=*/true, /*is_causal=*/false,
        /*flatten_output=*/true, active_tokens, /*decode_mask_keys=*/0,
        /*param_active_tokens=*/std::nullopt,
        /*force_work_group_flash_prefill=*/false,
        kMaxDecomposedSdpaScoreChunkBytes, /*expected_score_chunks=*/0,
        /*is_prefill_override=*/std::nullopt, /*q_multiplier=*/1.0f,
        /*select_as_apple_m4_pro=*/true);
    EXPECT_TRUE(status.ok())
        << "head_dim=" << c.head_dim << ": " << status.message();
  }
}

// Gemma 4 global-attention decode: head dim 512 (128 channel slices) with 4
// query heads per KV head and a flattened output.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGemma4GlobalHeadDim512FlattenedOutput) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/64,
      /*H=*/512, mask_mode(), /*KV=*/2, /*q_start=*/63,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Gemma 4 26B global-attention decode: head dim 512 with 8 query heads per KV
// head. The work-group Flash-Decode kernels process 4 heads per work group:
// the portable kernel because 8 heads would need 37,888 B of local memory, more
// than the 32 KB Apple GPUs allow, and its SIMD-group variant on Apple GPUs by
// tuning.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGemma4GlobalHeadDim512GroupSizeEight) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/600,
      /*H=*/512, mask_mode(), /*KV=*/2, /*q_start=*/560,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 561, 600));
  EXPECT_TRUE(status.ok()) << status.message();
}

// Gemma 4 26B decode deep into a long cache: 3,001 of 4,096 entries are filled,
// so the global (head dim 512, 8 query heads per KV head) and sliding (head dim
// 256, 2 query heads per KV head) attention split the keys across up to 10 work
// groups of several chunks each, which exercises the online softmax rescaling
// across chunks and the combine kernel.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGemma4LongCacheManySplits) {
  for (const auto& [head_dim, kv_heads] :
       {std::pair{512, 2}, std::pair{256, 8}}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/4096,
        /*H=*/head_dim, mask_mode(), /*KV=*/kv_heads, /*q_start=*/3000,
        /*from_cache_update=*/true, /*is_causal=*/false,
        /*flatten_output=*/true,
        /*active_tokens=*/FilledCacheEntries(mask_mode(), 3001, 4096));
    EXPECT_TRUE(status.ok())
        << "head_dim=" << head_dim << ": " << status.message();
  }
}

// Gemma 4 26B global-attention decode at an 8K cache (32 MiB of K and V), where
// the Apple Metal SIMD-group work-group kernel processes all 8 GQA query heads
// in one work group with one SIMD lane per key (`kSimdWorkGroupFullGqaKvBytes`)
// and 5,201 active entries split into one full 256-key chunk plus an 8-key
// cooperative tail chunk per split.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGemma4GlobalFullGqaEightHeads) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/8192,
      /*H=*/512, mask_mode(), /*KV=*/2, /*q_start=*/5200,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 5201, 8192));
  EXPECT_TRUE(status.ok()) << status.message();
}

// Speculative-decoding MTP verifier (`T = 2`, `attr.is_prefill = false` as set
// by `sdpa_transposed_parser.cc` for `q_shape.w <= 2`) on Gemma 4 26B global
// (head dim 512, 8 query heads per KV head) and sliding (head dim 256, 2 query
// heads per KV head) attention across multiple key splits.
TEST_P(SdpaTransposedKernelExecuteTest, TwoTokenVerifierDecodeGemma4HeadDims) {
  for (const auto& [head_dim, kv_heads] :
       {std::pair{512, 2}, std::pair{256, 8}}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/16, /*T=*/2, /*S=*/1024,
        /*H=*/head_dim, mask_mode(), /*KV=*/kv_heads, /*q_start=*/600,
        /*from_cache_update=*/true, /*is_causal=*/false,
        /*flatten_output=*/false,
        /*active_tokens=*/FilledCacheEntries(mask_mode(), 602, 1024),
        /*decode_mask_keys=*/0, /*param_active_tokens=*/std::nullopt,
        /*force_work_group_flash_prefill=*/false,
        /*max_decomposed_score_chunk_bytes=*/kMaxDecomposedSdpaScoreChunkBytes,
        /*expected_score_chunks=*/0, /*is_prefill_override=*/false);
    EXPECT_TRUE(status.ok())
        << "head_dim=" << head_dim << ": " << status.message();
  }
}

// F32 query channels exceeding the F16 maximum (65,504): downcasting `q_local`
// to `half4` overflows to +/-Inf and produces NaNs, whereas keeping `q_local`
// in `float4` preserves the F32 dynamic range.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeFloat32QueryExceedingFp16Max) {
  if (precision() != ::ml_drift::CalculationsPrecision::kF32) {
    GTEST_SKIP() << "Requires F32 input tensors.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/1, /*S=*/600,
      /*H=*/512, mask_mode(), /*KV=*/2, /*q_start=*/560,
      /*from_cache_update=*/true, /*is_causal=*/false, /*flatten_output=*/true,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), 561, 600),
      /*decode_mask_keys=*/0, /*param_active_tokens=*/std::nullopt,
      /*force_work_group_flash_prefill=*/false,
      /*max_decomposed_score_chunk_bytes=*/kMaxDecomposedSdpaScoreChunkBytes,
      /*expected_score_chunks=*/0, /*is_prefill_override=*/std::nullopt,
      /*q_multiplier=*/2.0e7f);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Gemma 4 chunked prefill at head dims 256 (sliding window) and 512 (global
// attention), which exceed the fused prefill kernel's head dim limit and take
// the decomposed graph on every backend. With 8 query heads per KV head the
// logits are folded to [1, KV, 8 * T, S], and the [1, 1, T, S] mask is applied
// to them directly (folded row `w` reads mask row `w % T`) in the epilogue of
// the QK^T GEMM.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillGemma4HeadDimsGroupedQuery) {
  for (int head_dim : {256, 512}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/16, /*T=*/8, /*S=*/64,
        /*H=*/head_dim, mask_mode(), /*KV=*/2, /*q_start=*/40,
        /*from_cache_update=*/true, /*is_causal=*/false,
        /*flatten_output=*/false,
        /*active_tokens=*/FilledCacheEntries(mask_mode(), 48, 64));
    EXPECT_TRUE(status.ok())
        << "head_dim=" << head_dim << ": " << status.message();
  }
}

// The Gemma 4 global attention prefill above with the score tensor
// [1, 2, 8 * 8, 64] (16 KiB in F16, 32 KiB in F32) over a lowered chunk
// budget: the decomposed graph runs on 2, 4 or 8 chunks of whole query heads
// per K/V head, each reading the [1, 1, T, S] mask with the same `w % T`
// broadcast as the folded rows. OpenCL and WebGPU keep these scores, which fit
// `kMaxDecomposedSdpaScoreBytes`, on one GEMM.
TEST_P(SdpaTransposedKernelExecuteTest,
       PrefillGemma4GlobalAttentionScoreChunks) {
  const uint64_t score_bytes =
      16 * 8 * 64 *
      DecomposedSdpaBytesPerScore(
          ::ml_drift::DeduceDataTypeFromPrecision(precision()),
          /*from_cache_update=*/true);
  const bool splits = SplitsScoresWithinPrefillBudget(exec_env->GetGpuInfo());
  for (const auto& [chunk_bytes, chunks] :
       std::vector<std::pair<uint64_t, int>>{{score_bytes, 1},
                                             {score_bytes / 2, 2},
                                             {score_bytes / 3, 4},
                                             {0, 8}}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/16, /*T=*/8, /*S=*/64,
        /*H=*/512, mask_mode(), /*KV=*/2, /*q_start=*/40,
        /*from_cache_update=*/true, /*is_causal=*/false,
        /*flatten_output=*/false,
        /*active_tokens=*/FilledCacheEntries(mask_mode(), 48, 64),
        /*decode_mask_keys=*/0, /*param_active_tokens=*/std::nullopt,
        /*force_work_group_flash_prefill=*/false,
        /*max_decomposed_score_chunk_bytes=*/chunk_bytes,
        /*expected_score_chunks=*/splits ? chunks : 1);
    EXPECT_TRUE(status.ok())
        << "chunk_bytes=" << chunk_bytes << ": " << status.message();
  }
}

// Single-token decode with a pruned BOOL causal mask (`MaskMode::kNone`,
// `attr.is_causal = true`) for the head dims whose BOOL mask the parsers prune
// (`UsesFusedSdpaKernel`), using a partially filled cache.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeImplicitCausalPrunedMaskHeadDims) {
  if (!SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  int tested_head_dims = 0;
  for (int head_dim : {4, 64, 128, 256, 512, 1024}) {
    if (!UsesFusedSdpaKernel(exec_env->GetGpuInfo(),
                             ::ml_drift::BHWC(1, 8, 1, head_dim),
                             ::ml_drift::BHWC(1, 2, 64, head_dim),
                             /*is_prefill=*/false,
                             /*from_cache_update=*/true)) {
      continue;
    }
    ++tested_head_dims;
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/64,
        /*H=*/head_dim, MaskMode::kNone, /*KV=*/2, /*q_start=*/49,
        /*from_cache_update=*/true, /*is_causal=*/true, /*flatten_output=*/true,
        /*active_tokens=*/50);
    EXPECT_TRUE(status.ok())
        << "head_dim=" << head_dim << ": " << status.message();
  }
  EXPECT_GT(tested_head_dims, 0);
}

// Grouped-query attention on plain K/V tensors, which always takes the
// decomposed BatchedMatMul graph.
TEST_P(SdpaTransposedKernelExecuteTest, StandardTensorsFallbackGroupedQuery) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/8, /*H=*/8,
      mask_mode(), /*KV=*/2, /*q_start=*/0, /*from_cache_update=*/false);
  EXPECT_TRUE(status.ok()) << status.message();
}

// The BatchedMatMul + Softmax graph on plain K/V tensors with score and chunk
// budgets of 0: one chunk per query head of each K/V head, on every backend
// (the work-group Flash kernel does not take plain K/V tensors).
TEST_P(SdpaTransposedKernelExecuteTest,
       StandardTensorsFallbackGroupedQueryScoreChunks) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/8, /*H=*/8,
      mask_mode(), /*KV=*/2, /*q_start=*/0, /*from_cache_update=*/false,
      /*is_causal=*/false, /*flatten_output=*/false, /*active_tokens=*/0,
      /*decode_mask_keys=*/0, /*param_active_tokens=*/std::nullopt,
      /*force_work_group_flash_prefill=*/true,
      /*max_decomposed_score_chunk_bytes=*/0, /*expected_score_chunks=*/4);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeGroupedQueryStandardTensors) {
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/32, /*H=*/128,
      mask_mode(), /*KV=*/2, /*q_start=*/0, /*from_cache_update=*/false);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Verifies that when the parser prunes a BOOL causal mask (`MaskMode::kNone`
// with `attr.is_causal = true`), the fused prefill kernel (MMA on Apple Metal,
// work-group on OpenCL / WebGPU) still enforces causal masking
// (`key <= q_start + X`) in registers.
TEST_P(SdpaTransposedKernelExecuteTest,
       PrefillImplicitCausalWhenBoolMaskPruned) {
  if (!SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  auto status = RunSdpaTransposedTest(
      *exec_env, precision(), storage(), /*BK=*/16, /*T=*/32, /*S=*/512,
      /*H=*/128, MaskMode::kNone, /*KV=*/8, /*q_start=*/256,
      /*from_cache_update=*/true, /*is_causal=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Verifies multi-token prefill with a 2D explicit mask `[1, 1, T, S]` and with
// a pruned BOOL causal mask (`MaskMode::kNone`, `attr.is_causal = true`) when
// `q_start > 0`. The score tensor of this shape is far below the budget of the
// decomposed graph, which therefore runs the explicit masks by default; with
// `force_work_group_flash_prefill`, OpenCL and WebGPU run them on the
// work-group Flash kernel, which reads mask row `X` for query `X`. Metal runs
// the MMA prefill kernel either way.
TEST_P(SdpaTransposedKernelExecuteTest, PrefillNonZeroQStartAndTwoDimMask) {
  const bool is_causal = (mask_mode() == MaskMode::kNone);
  if (is_causal && !SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  for (bool force_work_group_flash_prefill : {false, true}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/4, /*T=*/7, /*S=*/64,
        /*H=*/128, mask_mode(), /*KV=*/2, /*q_start=*/20,
        /*from_cache_update=*/true, /*is_causal=*/is_causal,
        /*flatten_output=*/false,
        /*active_tokens=*/FilledCacheEntries(mask_mode(), 27, 64),
        /*decode_mask_keys=*/0, /*param_active_tokens=*/std::nullopt,
        force_work_group_flash_prefill);
    EXPECT_TRUE(status.ok())
        << "force_work_group_flash_prefill=" << force_work_group_flash_prefill
        << ": " << status.message();
  }
}

// A fixed-width prefill signature (16 query columns) processing a partial
// chunk with a pruned BOOL causal mask: the query columns at or past
// `active_tokens - q_start` are padding, and the fused prefill kernels write
// zeros for them (the work-group kernel gives them no keys, so it reads no K/V
// for them). The cases cover a later chunk, a first chunk (`q_start = 0`)
// whose active token count is not a multiple of 4, and a 512-entry cache, for
// which the work-group kernel splits the keys of each query in two and the
// combine kernel merges the empty splits of the padded columns.
TEST_P(SdpaTransposedKernelExecuteTest,
       PrefillImplicitCausalZeroFillsPaddedQueryColumns) {
  if (!SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  struct Case {
    int cache_size;
    int q_start;
    int active_tokens;
  };
  const Case cases[] = {
      {/*cache_size=*/64, /*q_start=*/20, /*active_tokens=*/24},
      {/*cache_size=*/64, /*q_start=*/0, /*active_tokens=*/5},
      {/*cache_size=*/512, /*q_start=*/500, /*active_tokens=*/504},
  };
  for (const Case& c : cases) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/4, /*T=*/16, c.cache_size,
        /*H=*/128, MaskMode::kNone, /*KV=*/2, c.q_start,
        /*from_cache_update=*/true, /*is_causal=*/true,
        /*flatten_output=*/false, c.active_tokens);
    EXPECT_TRUE(status.ok())
        << "cache_size=" << c.cache_size << ", q_start=" << c.q_start
        << ", active_tokens=" << c.active_tokens << ": " << status.message();
  }
}

// Verifies that for single-token decode (`T = 1`) with a pruned BOOL causal
// mask (`MaskMode::kNone`, `attr.is_causal = true`) on a sliding-window ring
// buffer that has wrapped around (`q_start = step % S < S - 1`, while
// `active_tokens = S`), the fused Flash-Decode kernel attends to all `S` active
// keys rather than clamping `active_tokens` to `q_start + 1`. Head dims 128
// and 256 take the wave-SIMD variant on Metal and head dim 512 the work-group
// variant.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeRingBufferWrapAroundImplicitCausal) {
  if (!SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  for (int head_dim : {128, 256, 512}) {
    auto status = RunSdpaTransposedTest(
        *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/64,
        /*H=*/head_dim, MaskMode::kNone, /*KV=*/2, /*q_start=*/4,
        /*from_cache_update=*/true, /*is_causal=*/true, /*flatten_output=*/true,
        /*active_tokens=*/64);
    EXPECT_TRUE(status.ok()) << "head_dim=" << head_dim << ": "
                             << status.message();
  }
}

// Verifies how single-token decode with a pruned BOOL causal mask range-checks
// the params:
// - An out-of-range `param[0]` is ignored when the active token count is valid.
// - A missing or out-of-range active token count falls back to bounding the
//   keys by an in-range `param[0]` (`param[0] + 1` keys).
// - With both out of range (or `param[0]` unset), all `S` cache entries are
//   attended.
TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeImplicitCausalOutOfRangeParams) {
  if (!SupportsFusedSdpaKernels(exec_env->GetGpuInfo())) {
    GTEST_SKIP() << "BOOL causal mask pruning only applies to the fused "
                    "SDPA kernels.";
  }
  constexpr int kS = 64;
  struct Case {
    int q_start;
    std::optional<int> param_active_tokens;
    int expected_active_tokens;
  };
  const Case cases[] = {
      {/*q_start=*/-3, std::nullopt, /*expected_active_tokens=*/40},
      {/*q_start=*/kS, std::nullopt, /*expected_active_tokens=*/40},
      {/*q_start=*/1000, std::nullopt, /*expected_active_tokens=*/40},
      {/*q_start=*/40, /*param_active_tokens=*/0,
       /*expected_active_tokens=*/41},
      {/*q_start=*/40, /*param_active_tokens=*/-1,
       /*expected_active_tokens=*/41},
      {/*q_start=*/40, /*param_active_tokens=*/kS + 1,
       /*expected_active_tokens=*/41},
      {/*q_start=*/0, /*param_active_tokens=*/-1,
       /*expected_active_tokens=*/kS},
      {/*q_start=*/-3, /*param_active_tokens=*/-1,
       /*expected_active_tokens=*/kS},
      {/*q_start=*/kS, /*param_active_tokens=*/kS + 1,
       /*expected_active_tokens=*/kS},
  };
  for (int head_dim : {128, 256, 512}) {
    for (const Case& c : cases) {
      auto status = RunSdpaTransposedTest(
          *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/kS,
          /*H=*/head_dim, MaskMode::kNone, /*KV=*/2, c.q_start,
          /*from_cache_update=*/true, /*is_causal=*/true,
          /*flatten_output=*/true,
          /*active_tokens=*/c.expected_active_tokens,
          /*decode_mask_keys=*/0, c.param_active_tokens);
      EXPECT_TRUE(status.ok())
          << "head_dim=" << head_dim << ", q_start=" << c.q_start
          << ", param_active_tokens="
          << c.param_active_tokens.value_or(c.expected_active_tokens) << ": "
          << status.message();
    }
  }
}

// End-to-end INT8 KV cache test. An `AddValuesToCache` op quantizes the float
// K/V updates of all `S` tokens into `kUint8` caches (`int8 + 128` bytes with
// static `scale_k` / `scale_v`), which `BuildSdpaTransposedGpuGraph` reads as
// int8 FullyConnected external weights dequantized with the broadcast scales.
// `T == 1` decodes the last cache slot, otherwise the whole cache is prefilled.
// `max_decomposed_score_bytes` and `max_decomposed_score_chunk_bytes` are the
// score and chunk budgets of `BuildSdpaTransposedGpuGraph`. INT8 K/V caches
// never run on the work-group Flash kernel, so the score budget only bounds
// the chunk budget of OpenCL and WebGPU (`DecomposedSdpaScoreChunkBudget`).
// `expected_score_chunks` is as in `RunSdpaTransposedTest`.
absl::Status RunSdpaTransposedInt8KvTest(
    ::ml_drift::TestExecutionEnvironment& env,
    ::ml_drift::CalculationsPrecision precision,
    ::ml_drift::TensorStorageType storage, int BK, int T, int S, int H,
    MaskMode mask_mode, int KV, bool flatten_output,
    uint64_t max_decomposed_score_bytes = kMaxDecomposedSdpaScoreBytes,
    uint64_t max_decomposed_score_chunk_bytes =
        kMaxDecomposedSdpaScoreChunkBytes,
    int expected_score_chunks = 0, bool float16_output = false) {
  constexpr float kScaleK = 0.01f;
  constexpr float kScaleV = 0.02f;
  if (flatten_output && T != 1) {
    return absl::InvalidArgumentError(
        "Only single-token outputs can be flattened.");
  }
  ::ml_drift::GpuModelBuilder builder(env.GetGpuInfo(), {}, precision, storage);
  const ::ml_drift::DataType datatype =
      ::ml_drift::DeduceDataTypeFromPrecision(precision);

  auto q = builder.AddTensor(::ml_drift::BHWC(1, BK, T, H), datatype);
  // Float K/V updates in the `[B, H, T, D]` layout of `odml.cache_update`.
  auto src_k = builder.AddTensor(::ml_drift::BHWC(1, KV, S, H), datatype);
  auto src_v = builder.AddTensor(::ml_drift::BHWC(1, KV, S, H), datatype);
  // INT8 caches in the packed layout written by AddValuesToCache.
  auto k = builder.AddTensor(1, KV, S, H,
                             ::ml_drift::TensorStorageType::kBuffer,
                             ::ml_drift::DataType::kUint8);
  auto v = builder.AddTensor(1, KV, H, S,
                             ::ml_drift::TensorStorageType::kBuffer,
                             ::ml_drift::DataType::kUint8);

  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> mask_handle;
  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> mask_feed_handle;
  ::ml_drift::BHWC mask_shape(1, 1, T, S);
  if (mask_mode == MaskMode::kBool) {
    auto mask_float = builder.AddTensor(mask_shape, datatype);
    mask_feed_handle = mask_float;
    mask_handle = builder.Cast(mask_float, ::ml_drift::DataType::kBool);
  } else if (mask_mode == MaskMode::kFloatAdditive) {
    auto mask_float = builder.AddTensor(mask_shape, datatype);
    mask_feed_handle = mask_float;
    mask_handle = float16_output
                      ? builder.Cast(mask_float, ::ml_drift::DataType::kFloat16)
                      : mask_float;
  }

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      param_tensor_cpu;
  param_tensor_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 7);
  // {cache update start index, cache update end index, active tokens}: the
  // update fills the whole cache and SDPA attends to all of it.
  param_tensor_cpu.data = {0, S, S, 0, 0, 0, 0};

  ::ml_drift::TensorDescriptor param_desc(
      ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kBHWC);
  param_desc.UploadData(param_tensor_cpu);
  auto param_tensor = builder.AddConstantTensor(std::move(param_desc));

  // The AddValuesToCache op quantizing the K/V updates into the caches.
  ::ml_drift::OperationDef cache_op_def;
  cache_op_def.src_tensors = {src_k.tensor_desc, src_v.tensor_desc,
                              param_tensor.tensor_desc};
  cache_op_def.dst_tensors = {k.tensor_desc, v.tensor_desc};
  AddValuesToCacheAttributes cache_attr;
  cache_attr.kv_cache_batch_size = KV;
  cache_attr.cache_size = S;
  cache_attr.head_size = H;
  cache_attr.kv_cache_dtype = ::ml_drift::DataType::kInt8;
  cache_attr.scale_k = kScaleK;
  cache_attr.scale_v = kScaleV;
  ::ml_drift::ir::IrOp cache_ir_op(::ml_drift::ir::IrOpId{0});
  cache_ir_op.name = kAddValuesToCacheType;
  cache_ir_op.attr = cache_attr;
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<::ml_drift::GPUOperation> cache_op,
      CreateAddValuesToCacheFromNode(cache_op_def, cache_ir_op));
  builder.AddGpuOperation({src_k, src_v, param_tensor}, {k, v},
                          std::move(cache_op), kAddValuesToCacheType);

  const ::ml_drift::BHWC out_shape = flatten_output
                                         ? ::ml_drift::BHWC(1, 1, 1, BK * H)
                                         : ::ml_drift::BHWC(1, BK, T, H);
  auto out_tensor = builder.AddTensor(
      out_shape, float16_output ? ::ml_drift::DataType::kFloat16 : datatype);

  // The attributes the parsers build for int8 K/V caches.
  SdpaTransposedAttributes attr;
  attr.runtime_check.src_end_ch_index = 2;
  attr.from_cache_update = true;
  attr.is_prefill = (T > 1);
  attr.kv_cache_dtype = ::ml_drift::DataType::kInt8;
  attr.bmm1_weights.weights_shape = ::ml_drift::OHWI(S, KV, 1, H);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kUint8, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout =
      ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
  attr.bmm2_weights.weights_shape = ::ml_drift::OHWI(H, KV, 1, S);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kUint8, attr.bmm2_weights.weights_shape);
  attr.scale_k = kScaleK;
  attr.scale_v = kScaleV;

  std::vector<uint32_t> graph_input_ids = {q.id, k.id, v.id};
  if (mask_handle.has_value()) {
    graph_input_ids.push_back(mask_handle->id);
  }
  graph_input_ids.push_back(param_tensor.id);

  ABSL_RETURN_IF_ERROR(BuildSdpaTransposedGpuGraph(
      graph_input_ids, out_tensor.id, attr, &builder,
      max_decomposed_score_bytes, max_decomposed_score_chunk_bytes));

  std::vector<std::pair<uint32_t, uint32_t>> model_inputs = {
      {q.id, 0}, {src_k.id, 1}, {src_v.id, 2}};
  if (mask_feed_handle.has_value()) {
    model_inputs.push_back({mask_feed_handle->id, 3});
  }

  ::ml_drift::GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel(
      model_inputs,
      std::vector<std::pair<uint32_t, uint32_t>>{{out_tensor.id, 0}},
      &gpu_model));
  ABSL_RETURN_IF_ERROR(
      CheckDecomposedSdpaScoreChunks(gpu_model, expected_score_chunks));

  const float q_scale = 1.0f / std::sqrt(static_cast<float>(H));
  std::vector<float> q_data(BK * T * H, 0.0f);
  for (int bk = 0; bk < BK; ++bk) {
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H; ++h) {
        int idx = (bk * T + t) * H + h;
        q_data[idx] = q_scale * (0.05f * (bk + 1) + 0.02f * (t + 1) +
                                 0.01f * ((h % 8) + 1));
      }
    }
  }

  // K and V values are int8-range multiples of `kScaleK` / `kScaleV`, so the
  // cache quantization is exact. `k_data` and `src_v_data` are in the update
  // layout [KV, S, H]; `v_data` is the transposed [KV, H, S] reference layout.
  std::vector<float> k_data(KV * S * H, 0.0f);
  std::vector<float> src_v_data(KV * S * H, 0.0f);
  std::vector<float> v_data(KV * H * S, 0.0f);
  for (int kvh = 0; kvh < KV; ++kvh) {
    for (int s = 0; s < S; ++s) {
      for (int h = 0; h < H; ++h) {
        const int k_idx = (kvh * S + s) * H + h;
        const int v_idx = (kvh * H + h) * S + s;
        k_data[k_idx] =
            kScaleK * static_cast<float>(5 * (kvh + 1) + 2 * (s + 1) -
                                         ((h % 8) + 1));
        const float v_value =
            kScaleV * static_cast<float>(((h % 8) + 1) + 2 * (s + 1) + 5 * kvh);
        src_v_data[k_idx] = v_value;
        v_data[v_idx] = v_value;
      }
    }
  }

  const int q_start = (T == 1) ? (S - 1) : 0;
  std::vector<float> mask_data(T * S, 0.0f);
  if (mask_mode == MaskMode::kBool) {
    for (int t = 0; t < T; ++t) {
      for (int s = 0; s < S; ++s) {
        const bool unmasked =
            (T == 1) ? (s == 0 || s % 4 != 3) : (s <= t + q_start);
        mask_data[t * S + s] = unmasked ? 1.0f : 0.0f;
      }
    }
  } else if (mask_mode == MaskMode::kFloatAdditive) {
    for (int t = 0; t < T; ++t) {
      for (int s = 0; s < S; ++s) {
        const bool unmasked =
            (T == 1) ? (s == 0 || s % 4 != 3) : (s <= t + q_start);
        mask_data[t * S + s] =
            unmasked ? -0.25f * static_cast<float>((t + s) % 4) : -10000.0f;
      }
    }
  }

  std::vector<float> expected_out_data = ComputeSdpaReferenceOutput(
      q_data, k_data, v_data, mask_data, BK, T, S, H, mask_mode, KV, q_start,
      /*implicit_causal=*/false, S);

  ::ml_drift::TensorFloat32 q_tensor;
  q_tensor.shape = q.tensor_desc.GetBHWCShape();
  q_tensor.data = q_data;

  ::ml_drift::TensorFloat32 src_k_tensor;
  src_k_tensor.shape = src_k.tensor_desc.GetBHWCShape();
  src_k_tensor.data = k_data;

  ::ml_drift::TensorFloat32 src_v_tensor;
  src_v_tensor.shape = src_v.tensor_desc.GetBHWCShape();
  src_v_tensor.data = src_v_data;

  std::vector<::ml_drift::TensorFloat32> src_cpu = {q_tensor, src_k_tensor,
                                                    src_v_tensor};
  if (mask_mode != MaskMode::kNone) {
    ::ml_drift::TensorFloat32 mask_tensor;
    mask_tensor.shape = mask_shape;
    mask_tensor.data = mask_data;
    src_cpu.push_back(mask_tensor);
  }

  ::ml_drift::TensorFloat32 out_tensor_cpu;
  out_tensor_cpu.shape = out_shape;
  out_tensor_cpu.data.resize(BK * T * H);
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_tensor_cpu};

  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model));

  const float tolerance = (H > 16) ? 1.5e-2f : 2e-3f;
  constexpr float kRelativeTolerance = 4e-3f;
  EXPECT_THAT(out_tensor_cpu.data,
              testing::Pointwise(FloatNearWithRelativeTolerance(
                                     tolerance, kRelativeTolerance),
                                 expected_out_data));
  return absl::OkStatus();
}

TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeInt8KvGqa) {
  auto status = RunSdpaTransposedInt8KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/16,
      /*H=*/64, mask_mode(), /*KV=*/2, /*flatten_output=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiTokenInt8KvGqa) {
  auto status = RunSdpaTransposedInt8KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/16,
      /*H=*/64, mask_mode(), /*KV=*/2, /*flatten_output=*/false);
  EXPECT_TRUE(status.ok()) << status.message();
}

// INT8 K/V caches through the chunked decomposed graph: zero score and chunk
// budgets split the 4 query heads of each GQA group into 4 chunks on every
// backend, which share the dequantization scales.
TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeInt8KvGqaScoreChunks) {
  auto status = RunSdpaTransposedInt8KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/16,
      /*H=*/64, mask_mode(), /*KV=*/2, /*flatten_output=*/true,
      /*max_decomposed_score_bytes=*/0,
      /*max_decomposed_score_chunk_bytes=*/0, /*expected_score_chunks=*/4);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiTokenInt8KvGqaScoreChunks) {
  auto status = RunSdpaTransposedInt8KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/16,
      /*H=*/64, mask_mode(), /*KV=*/2, /*flatten_output=*/false,
      /*max_decomposed_score_bytes=*/0,
      /*max_decomposed_score_chunk_bytes=*/0, /*expected_score_chunks=*/4);
  EXPECT_TRUE(status.ok()) << status.message();
}

// Runs `CreateAddValuesToCacheFromNode` with packed INT4 K/V caches into
// `BuildSdpaTransposedGpuGraph`, optionally feeding a symmetric per-tensor INT8
// query (`int8_query = true`) and bounding `active_tokens < S`.
absl::Status RunSdpaTransposedInt4KvTest(
    ::ml_drift::TestExecutionEnvironment& env,
    ::ml_drift::CalculationsPrecision precision,
    ::ml_drift::TensorStorageType storage, int BK, int T, int S, int H,
    MaskMode mask_mode, int KV, bool flatten_output = false,
    bool int8_query = false, int active_tokens = 0,
    uint64_t max_decomposed_score_bytes = kMaxDecomposedSdpaScoreBytes,
    uint64_t max_decomposed_score_chunk_bytes =
        kMaxDecomposedSdpaScoreChunkBytes,
    int expected_score_chunks = 0, bool float16_output = false) {
  if (active_tokens <= 0) active_tokens = S;
  const ::ml_drift::DataType datatype =
      ::ml_drift::DeduceDataTypeFromPrecision(precision);
  ::ml_drift::GpuModelBuilder builder(env.GetGpuInfo(), {}, precision, storage);

  constexpr float kScaleK = 0.125f;
  constexpr float kScaleV = 0.125f;
  const float scale_q =
      0.0625f / std::sqrt(static_cast<float>(H));

  auto q_feed = builder.AddTensor(::ml_drift::BHWC(1, BK, T, H), datatype);
  auto q = q_feed;
  if (int8_query) {
    auto q_int8 = builder.AddTensor(
        1, BK, T, H, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::DataType::kInt8);
    auto q_cast = builder.Cast(q_feed, ::ml_drift::DataType::kInt8);
    ABSL_RETURN_IF_ERROR(builder.UpdateOutputTensor(q_cast, q_int8.id));
    q = q_int8;
  }

  auto src_k = builder.AddTensor(::ml_drift::BHWC(1, KV, S, H), datatype);
  auto src_v = builder.AddTensor(::ml_drift::BHWC(1, KV, S, H), datatype);
  // Packed INT4 caches store 2 nibbles per byte -> half head_dim in kUint8.
  auto k = builder.AddTensor(1, KV, S, H / 2,
                             ::ml_drift::TensorStorageType::kBuffer,
                             ::ml_drift::DataType::kUint8);
  auto v = builder.AddTensor(1, KV, H / 2, S,
                             ::ml_drift::TensorStorageType::kBuffer,
                             ::ml_drift::DataType::kUint8);

  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> mask_handle;
  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> mask_feed_handle;
  ::ml_drift::BHWC mask_shape(1, 1, T, S);
  if (mask_mode == MaskMode::kBool) {
    auto mask_float = builder.AddTensor(mask_shape, datatype);
    mask_feed_handle = mask_float;
    mask_handle = builder.Cast(mask_float, ::ml_drift::DataType::kBool);
  } else if (mask_mode == MaskMode::kFloatAdditive) {
    auto mask_float = builder.AddTensor(mask_shape, datatype);
    mask_feed_handle = mask_float;
    mask_handle = float16_output
                      ? builder.Cast(mask_float, ::ml_drift::DataType::kFloat16)
                      : mask_float;
  }

  ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                     ::ml_drift::DataType::kInt32>
      param_tensor_cpu;
  param_tensor_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 7);
  param_tensor_cpu.data = {0, S, active_tokens, 0, 0, 0, 0};

  ::ml_drift::TensorDescriptor param_desc(
      ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kBHWC);
  param_desc.UploadData(param_tensor_cpu);
  auto param_tensor = builder.AddConstantTensor(std::move(param_desc));

  ::ml_drift::OperationDef cache_op_def;
  cache_op_def.src_tensors = {src_k.tensor_desc, src_v.tensor_desc,
                              param_tensor.tensor_desc};
  cache_op_def.dst_tensors = {k.tensor_desc, v.tensor_desc};
  AddValuesToCacheAttributes cache_attr;
  cache_attr.kv_cache_batch_size = KV;
  cache_attr.cache_size = S;
  cache_attr.head_size = H;
  cache_attr.kv_cache_dtype = ::ml_drift::DataType::kInt4;
  cache_attr.scale_k = kScaleK;
  cache_attr.scale_v = kScaleV;
  ::ml_drift::ir::IrOp cache_ir_op(::ml_drift::ir::IrOpId{0});
  cache_ir_op.name = kAddValuesToCacheType;
  cache_ir_op.attr = cache_attr;
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<::ml_drift::GPUOperation> cache_op,
      CreateAddValuesToCacheFromNode(cache_op_def, cache_ir_op));
  builder.AddGpuOperation({src_k, src_v, param_tensor}, {k, v},
                          std::move(cache_op), kAddValuesToCacheType);

  const ::ml_drift::BHWC out_shape = flatten_output
                                         ? ::ml_drift::BHWC(1, 1, 1, BK * H)
                                         : ::ml_drift::BHWC(1, BK, T, H);
  auto out_tensor = builder.AddTensor(
      out_shape, float16_output ? ::ml_drift::DataType::kFloat16 : datatype);

  SdpaTransposedAttributes attr;
  attr.runtime_check.src_end_ch_index = 2;
  attr.from_cache_update = true;
  attr.is_prefill = (T > 1);
  attr.kv_cache_dtype = ::ml_drift::DataType::kInt4;
  if (int8_query) {
    attr.scale_q = scale_q;
  }
  attr.bmm1_weights.weights_shape = ::ml_drift::OHWI(S, KV, 1, H);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kUint8, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout =
      ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
  attr.bmm2_weights.weights_shape = ::ml_drift::OHWI(H, KV, 1, S);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      ::ml_drift::DataType::kUint8, attr.bmm2_weights.weights_shape);
  attr.scale_k = kScaleK;
  attr.scale_v = kScaleV;

  std::vector<uint32_t> graph_input_ids = {q.id, k.id, v.id};
  if (mask_handle.has_value()) {
    graph_input_ids.push_back(mask_handle->id);
  }
  graph_input_ids.push_back(param_tensor.id);

  ABSL_RETURN_IF_ERROR(BuildSdpaTransposedGpuGraph(
      graph_input_ids, out_tensor.id, attr, &builder,
      max_decomposed_score_bytes, max_decomposed_score_chunk_bytes));

  std::vector<std::pair<uint32_t, uint32_t>> model_inputs = {
      {q_feed.id, 0}, {src_k.id, 1}, {src_v.id, 2}};
  if (mask_feed_handle.has_value()) {
    model_inputs.push_back({mask_feed_handle->id, 3});
  }

  ::ml_drift::GpuModel gpu_model;
  ABSL_RETURN_IF_ERROR(builder.GetGpuModel(
      model_inputs,
      std::vector<std::pair<uint32_t, uint32_t>>{{out_tensor.id, 0}},
      &gpu_model));
  ABSL_RETURN_IF_ERROR(
      CheckDecomposedSdpaScoreChunks(gpu_model, expected_score_chunks));

  // Query values: when `int8_query` is true, feed exact integer values in
  // [-64, 63] to `q_feed` and compare against `q_int * scale_q`.
  std::vector<float> q_feed_data(BK * T * H, 0.0f);
  std::vector<float> q_ref_data(BK * T * H, 0.0f);
  for (int bk = 0; bk < BK; ++bk) {
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H; ++h) {
        const int idx = (bk * T + t) * H + h;
        const int q_int = ((bk * 7 + t * 5 + h * 3) % 41) - 20;
        if (int8_query) {
          q_feed_data[idx] = static_cast<float>(q_int);
          q_ref_data[idx] = static_cast<float>(q_int) * scale_q;
        } else {
          const float val = static_cast<float>(q_int) * scale_q;
          q_feed_data[idx] = val;
          q_ref_data[idx] = val;
        }
      }
    }
  }

  // K and V values are exact signed INT4 multiples in [-8, 7] * scale so the
  // INT4 cache quantization + unpack to INT8 is bit-exact.
  std::vector<float> k_data(KV * S * H, 0.0f);
  std::vector<float> src_v_data(KV * S * H, 0.0f);
  std::vector<float> v_data(KV * H * S, 0.0f);
  for (int kvh = 0; kvh < KV; ++kvh) {
    for (int s = 0; s < S; ++s) {
      for (int h = 0; h < H; ++h) {
        const int k_idx = (kvh * S + s) * H + h;
        const int v_idx = (kvh * H + h) * S + s;
        const int k_int4 = ((kvh * 5 + s * 3 + h) % 16) - 8;
        const int v_int4 = ((kvh * 3 + s * 7 + h * 2) % 16) - 8;
        k_data[k_idx] = kScaleK * static_cast<float>(k_int4);
        const float v_value = kScaleV * static_cast<float>(v_int4);
        src_v_data[k_idx] = v_value;
        v_data[v_idx] = v_value;
      }
    }
  }

  const int q_start = (T == 1) ? (active_tokens - 1) : 0;
  std::vector<float> mask_data(T * S, 0.0f);
  if (mask_mode == MaskMode::kBool) {
    for (int t = 0; t < T; ++t) {
      for (int s = 0; s < S; ++s) {
        const bool unmasked =
            (s < active_tokens) &&
            ((T == 1) ? (s == 0 || s % 4 != 3) : (s <= t + q_start));
        mask_data[t * S + s] = unmasked ? 1.0f : 0.0f;
      }
    }
  } else if (mask_mode == MaskMode::kFloatAdditive) {
    for (int t = 0; t < T; ++t) {
      for (int s = 0; s < S; ++s) {
        const bool unmasked =
            (s < active_tokens) &&
            ((T == 1) ? (s == 0 || s % 4 != 3) : (s <= t + q_start));
        mask_data[t * S + s] =
            unmasked ? -0.25f * static_cast<float>((t + s) % 4) : -10000.0f;
      }
    }
  }

  std::vector<float> expected_out_data = ComputeSdpaReferenceOutput(
      q_ref_data, k_data, v_data, mask_data, BK, T, S, H, mask_mode, KV,
      q_start, /*implicit_causal=*/false, active_tokens);

  ::ml_drift::TensorFloat32 q_tensor;
  q_tensor.shape = q_feed.tensor_desc.GetBHWCShape();
  q_tensor.data = q_feed_data;

  ::ml_drift::TensorFloat32 src_k_tensor;
  src_k_tensor.shape = src_k.tensor_desc.GetBHWCShape();
  src_k_tensor.data = k_data;

  ::ml_drift::TensorFloat32 src_v_tensor;
  src_v_tensor.shape = src_v.tensor_desc.GetBHWCShape();
  src_v_tensor.data = src_v_data;

  std::vector<::ml_drift::TensorFloat32> src_cpu = {q_tensor, src_k_tensor,
                                                    src_v_tensor};
  if (mask_mode != MaskMode::kNone) {
    ::ml_drift::TensorFloat32 mask_tensor;
    mask_tensor.shape = mask_shape;
    mask_tensor.data = mask_data;
    src_cpu.push_back(mask_tensor);
  }

  ::ml_drift::TensorFloat32 out_tensor_cpu;
  out_tensor_cpu.shape = out_shape;
  out_tensor_cpu.data.resize(BK * T * H);
  std::vector<::ml_drift::TensorFloat32*> dst_cpu = {&out_tensor_cpu};

  ABSL_RETURN_IF_ERROR(env.ExecuteGpuModel(src_cpu, dst_cpu, &gpu_model));

  const float tolerance = (H > 16) ? 1.5e-2f : 2e-3f;
  constexpr float kRelativeTolerance = 4e-3f;
  EXPECT_THAT(out_tensor_cpu.data,
              testing::Pointwise(FloatNearWithRelativeTolerance(
                                     tolerance, kRelativeTolerance),
                                 expected_out_data));
  return absl::OkStatus();
}

TEST_P(SdpaTransposedKernelExecuteTest, SingleTokenDecodeInt4KvGqa) {
  auto status = RunSdpaTransposedInt4KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/64,
      /*H=*/256, mask_mode(), /*KV=*/2, /*flatten_output=*/true,
      /*int8_query=*/false,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), /*filled=*/20,
                                           /*cache_size=*/64));
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiTokenInt4KvGqa) {
  auto status = RunSdpaTransposedInt4KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/64,
      /*H=*/256, mask_mode(), /*KV=*/2, /*flatten_output=*/false,
      /*int8_query=*/false,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), /*filled=*/20,
                                           /*cache_size=*/64));
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest,
       SingleTokenDecodeInt8QueryInt4KvGqaScoreChunks) {
  auto status = RunSdpaTransposedInt4KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/1, /*S=*/16,
      /*H=*/64, mask_mode(), /*KV=*/2, /*flatten_output=*/true,
      /*int8_query=*/true, /*active_tokens=*/16,
      /*max_decomposed_score_bytes=*/0,
      /*max_decomposed_score_chunk_bytes=*/0, /*expected_score_chunks=*/4);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest, PrefillMultiTokenInt8QueryInt4KvGqa) {
  auto status = RunSdpaTransposedInt4KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/32,
      /*H=*/256, mask_mode(), /*KV=*/2, /*flatten_output=*/false,
      /*int8_query=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

TEST_P(SdpaTransposedKernelExecuteTest,
       Float32QueryFloat16OutputInt4KvGqa) {
  if (precision() != ::ml_drift::CalculationsPrecision::kF32) {
    GTEST_SKIP() << "Output already matches query precision.";
  }
  if (!exec_env->IsStorageSupported(storage(),
                                    ::ml_drift::DataType::kFloat16)) {
    GTEST_SKIP() << "FLOAT16 tensors are not supported.";
  }
  auto status = RunSdpaTransposedInt4KvTest(
      *exec_env, precision(), storage(), /*BK=*/8, /*T=*/4, /*S=*/64,
      /*H=*/256, mask_mode(), /*KV=*/2, /*flatten_output=*/false,
      /*int8_query=*/false,
      /*active_tokens=*/FilledCacheEntries(mask_mode(), /*filled=*/20,
                                           /*cache_size=*/64),
      /*max_decomposed_score_bytes=*/kMaxDecomposedSdpaScoreBytes,
      /*max_decomposed_score_chunk_bytes=*/kMaxDecomposedSdpaScoreChunkBytes,
      /*expected_score_chunks=*/0, /*float16_output=*/true);
  EXPECT_TRUE(status.ok()) << status.message();
}

INSTANTIATE_TEST_SUITE_P(
    SdpaTransposedKernelExecuteTestSuite, SdpaTransposedKernelExecuteTest,
    Combine(ValuesIn({::ml_drift::CalculationsPrecision::kF32,
                      ::ml_drift::CalculationsPrecision::kF16}),
            ValuesIn({::ml_drift::TensorStorageType::kTexture2D,
                      ::ml_drift::TensorStorageType::kBuffer}),
            ValuesIn({MaskMode::kBool, MaskMode::kFloatAdditive,
                      MaskMode::kNone})),
    [](const TestParamInfo<SdpaTransposedKernelExecuteTest::ParamType>& info) {
      std::string name =
          absl::StrCat(::ml_drift::ToString(std::get<0>(info.param)), "_",
                       ::ml_drift::ToString(std::get<1>(info.param)), "_",
                       ToString(std::get<2>(info.param)));
      return absl::StrReplaceAll(name, {{":", ""}});
    });

::ml_drift::GpuInfo MakeGpuInfo(::ml_drift::GpuVendor vendor,
                                ::ml_drift::GpuApi api) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.vendor = vendor;
  gpu_info.gpu_api = api;
  return gpu_info;
}

TEST(SupportsFusedSdpaKernelsTest, AppleGpuOnMetal) {
  EXPECT_TRUE(SupportsFusedSdpaKernels(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal)));
}

TEST(SupportsFusedSdpaKernelsTest, OpenClGpus) {
  EXPECT_TRUE(SupportsFusedSdpaKernels(MakeGpuInfo(
      ::ml_drift::GpuVendor::kQualcomm, ::ml_drift::GpuApi::kOpenCl)));
  EXPECT_TRUE(SupportsFusedSdpaKernels(MakeGpuInfo(
      ::ml_drift::GpuVendor::kNvidia, ::ml_drift::GpuApi::kOpenCl)));
  EXPECT_TRUE(SupportsFusedSdpaKernels(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kOpenCl)));
}

TEST(SupportsFusedSdpaKernelsTest, WebGpuGpus) {
  EXPECT_TRUE(SupportsFusedSdpaKernels(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kWebGpu)));
  EXPECT_TRUE(SupportsFusedSdpaKernels(MakeGpuInfo(
      ::ml_drift::GpuVendor::kNvidia, ::ml_drift::GpuApi::kWebGpu)));
  EXPECT_TRUE(SupportsFusedSdpaKernels(MakeGpuInfo(
      ::ml_drift::GpuVendor::kQualcomm, ::ml_drift::GpuApi::kWebGpu)));
}

TEST(SupportsFusedSdpaKernelsTest, UnsupportedApisUseFallback) {
  EXPECT_FALSE(SupportsFusedSdpaKernels(
      MakeGpuInfo(::ml_drift::GpuVendor::kAMD, ::ml_drift::GpuApi::kMetal)));
  EXPECT_FALSE(SupportsFusedSdpaKernels(MakeGpuInfo(
      ::ml_drift::GpuVendor::kQualcomm, ::ml_drift::GpuApi::kVulkan)));
}

// LFM2 1.2B attention: 32 query heads, 8 K/V heads, head dim 64.
::ml_drift::BHWC Lfm2Prefill() { return ::ml_drift::BHWC(1, 32, 1024, 64); }
::ml_drift::BHWC Lfm2Decode() { return ::ml_drift::BHWC(1, 32, 1, 64); }
::ml_drift::BHWC Lfm2Cache() { return ::ml_drift::BHWC(1, 8, 1280, 64); }
::ml_drift::BHWC Lfm2Cache32K() { return ::ml_drift::BHWC(1, 8, 32768, 64); }

TEST(UsesFusedSdpaKernelTest, MetalUsesMmaPrefillUpToHeadDim128) {
  const auto metal =
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal);
  EXPECT_TRUE(UsesFusedSdpaKernel(metal, Lfm2Prefill(), Lfm2Cache(),
                                  /*is_prefill=*/true,
                                  /*from_cache_update=*/true));
  EXPECT_TRUE(UsesFusedSdpaKernel(metal, ::ml_drift::BHWC(1, 16, 1024, 128),
                                  ::ml_drift::BHWC(1, 8, 1280, 128),
                                  /*is_prefill=*/true,
                                  /*from_cache_update=*/true));
  // Head dim 256 has no MMA prefill kernel; Metal keeps the decomposed graph.
  EXPECT_FALSE(UsesFusedSdpaKernel(metal, ::ml_drift::BHWC(1, 16, 1024, 256),
                                   ::ml_drift::BHWC(1, 8, 1280, 256),
                                   /*is_prefill=*/true,
                                   /*from_cache_update=*/true));
  EXPECT_TRUE(UsesFusedSdpaKernel(metal, Lfm2Decode(), Lfm2Cache(),
                                  /*is_prefill=*/false,
                                  /*from_cache_update=*/true));
}

// The MMA prefill kernel reads K/V head `head / (q_heads / kv_heads)` of the
// packed cache, which holds whole blocks of 4 keys. Other shapes keep the
// decomposed graph and, with it, the BOOL causal mask.
TEST(UsesFusedSdpaKernelTest, MetalMmaPrefillRequiresGqaGroupsAndKeyBlocks) {
  const auto metal =
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal);
  // 12 query heads are not a multiple of 8 K/V heads.
  EXPECT_FALSE(UsesFusedSdpaKernel(metal, ::ml_drift::BHWC(1, 12, 1024, 64),
                                   Lfm2Cache(), /*is_prefill=*/true,
                                   /*from_cache_update=*/true));
  // Fewer query heads than K/V heads, and no K/V heads.
  EXPECT_FALSE(UsesFusedSdpaKernel(metal, ::ml_drift::BHWC(1, 4, 1024, 64),
                                   Lfm2Cache(), /*is_prefill=*/true,
                                   /*from_cache_update=*/true));
  EXPECT_FALSE(UsesFusedSdpaKernel(metal, Lfm2Prefill(),
                                   ::ml_drift::BHWC(1, 0, 1280, 64),
                                   /*is_prefill=*/true,
                                   /*from_cache_update=*/true));
  // The cache does not end on a whole block of 4 keys.
  EXPECT_FALSE(UsesFusedSdpaKernel(metal, Lfm2Prefill(),
                                   ::ml_drift::BHWC(1, 8, 1281, 64),
                                   /*is_prefill=*/true,
                                   /*from_cache_update=*/true));
  // The head dim must be a positive multiple of 4.
  for (int head_dim : {0, 66}) {
    EXPECT_FALSE(UsesFusedSdpaKernel(
        metal, ::ml_drift::BHWC(1, 32, 1024, head_dim),
        ::ml_drift::BHWC(1, 8, 1280, head_dim), /*is_prefill=*/true,
        /*from_cache_update=*/true))
        << "head_dim=" << head_dim;
  }
}

TEST(DecomposedSdpaScoreBytesTest, CountsF16Scores) {
  // LFM2.5 1024-token prefill: 32 heads x 1024 x 8704 x 2 B = 544 MiB.
  EXPECT_EQ(
      DecomposedSdpaScoreBytes(Lfm2Prefill(), ::ml_drift::BHWC(1, 8, 8704, 64)),
      544ull << 20);
  // 32K cache: 2 GiB.
  EXPECT_EQ(DecomposedSdpaScoreBytes(Lfm2Prefill(), Lfm2Cache32K()),
            2ull << 30);
}

TEST(NumDecomposedSdpaScoreChunksTest, SplitsWholeQueryHeadsOfGqaGroups) {
  // Gemma 4 global attention: 16 query heads, 2 K/V heads, head dim 512, and
  // 1024-token prefill into a 32K cache: 1 GiB of scores.
  const ::ml_drift::BHWC q_shape(1, 16, 1024, 512);
  const ::ml_drift::BHWC k_shape(1, 2, 32768, 512);
  ASSERT_EQ(DecomposedSdpaScoreBytes(q_shape, k_shape), 1ull << 30);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape,
                                         kMaxDecomposedSdpaScoreChunkBytes),
            8);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, 256ull << 20), 4);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, 768ull << 20), 2);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, 1ull << 30), 1);
  // At most one chunk per query head of a GQA group.
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, 0), 8);
  // A 1280-entry cache (1K context) fits the budget: 40 MiB.
  EXPECT_EQ(
      NumDecomposedSdpaScoreChunks(q_shape, ::ml_drift::BHWC(1, 2, 1280, 512),
                                   kMaxDecomposedSdpaScoreChunkBytes),
      1);
}

TEST(NumDecomposedSdpaScoreChunksTest, UsesDivisorsOfTheGqaGroupSize) {
  // 6 query heads per K/V head; a budget for 3.5 chunks takes 6, the next
  // divisor of 6 after 3.
  const ::ml_drift::BHWC q_shape(1, 12, 4, 8);
  const ::ml_drift::BHWC k_shape(1, 2, 16, 8);
  const uint64_t score_bytes = DecomposedSdpaScoreBytes(q_shape, k_shape);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, score_bytes / 2), 2);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, score_bytes / 3), 3);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, score_bytes * 2 / 7),
            6);
}

TEST(NumDecomposedSdpaScoreChunksTest, KeepsOneChunkWithoutGqa) {
  // Multi-head attention has no whole query heads per K/V head to split.
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(Lfm2Prefill(),
                                         ::ml_drift::BHWC(1, 32, 32768, 64),
                                         /*max_chunk_bytes=*/0),
            1);
  // Invalid head counts.
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(::ml_drift::BHWC(1, 2, 8, 8),
                                         ::ml_drift::BHWC(1, 4, 8, 8),
                                         /*max_chunk_bytes=*/0),
            1);
}

TEST(NumDecomposedSdpaScoreChunksTest, SizesChunksByBytesPerScore) {
  // The Gemma 4 global attention prefill above: F32 logits (or F16 logits and
  // probabilities) take twice the bytes of F16 logits, so twice the chunks.
  const ::ml_drift::BHWC q_shape(1, 16, 1024, 512);
  const ::ml_drift::BHWC k_shape(1, 2, 32768, 512);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, 512ull << 20,
                                         /*bytes_per_score=*/2),
            2);
  EXPECT_EQ(NumDecomposedSdpaScoreChunks(q_shape, k_shape, 512ull << 20,
                                         /*bytes_per_score=*/4),
            4);
}

TEST(DecomposedSdpaBytesPerScoreTest, CountsLogitsAndProbabilities) {
  // The `odml.cache_update` layout folds the softmax into the P * V matmul.
  EXPECT_EQ(DecomposedSdpaBytesPerScore(::ml_drift::DataType::kFloat16,
                                        /*from_cache_update=*/true),
            2);
  EXPECT_EQ(DecomposedSdpaBytesPerScore(::ml_drift::DataType::kFloat32,
                                        /*from_cache_update=*/true),
            4);
  // Plain K/V tensors also keep the probabilities written by `Softmax`.
  EXPECT_EQ(DecomposedSdpaBytesPerScore(::ml_drift::DataType::kFloat16,
                                        /*from_cache_update=*/false),
            4);
  EXPECT_EQ(DecomposedSdpaBytesPerScore(::ml_drift::DataType::kFloat32,
                                        /*from_cache_update=*/false),
            8);
}

TEST(DecomposedSdpaScoreChunkBudgetTest, MetalSplitsAboveTheChunkBudget) {
  const auto metal =
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal);
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(metal),
            kMaxDecomposedSdpaScoreChunkBytes);
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(metal, kMaxDecomposedSdpaScoreBytes,
                                           /*max_chunk_bytes=*/0),
            0);
  // So do backends without the fused kernels.
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(MakeGpuInfo(
                ::ml_drift::GpuVendor::kQualcomm, ::ml_drift::GpuApi::kVulkan)),
            kMaxDecomposedSdpaScoreChunkBytes);
}

// OpenCL and WebGPU keep the score tensors that `UsesWorkGroupFlashPrefill`
// leaves to the decomposed graph on one GEMM, and only split larger ones, which
// reach it when the Flash kernel does not apply (e.g. INT8 K/V caches).
TEST(DecomposedSdpaScoreChunkBudgetTest, OpenClAndWebGpuKeepThePrefillBudget) {
  const ::ml_drift::BHWC lfm25_cache(1, 8, 8704, 64);
  for (const auto api :
       {::ml_drift::GpuApi::kOpenCl, ::ml_drift::GpuApi::kWebGpu}) {
    const auto gpu = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm, api);
    const uint64_t budget = DecomposedSdpaScoreChunkBudget(gpu);
    EXPECT_EQ(budget, kMaxDecomposedSdpaScoreBytes);
    // LFM2.5 1024-token prefill: 544 MiB of scores on one GEMM.
    EXPECT_FALSE(UsesWorkGroupFlashPrefill(gpu, Lfm2Prefill(), lfm25_cache));
    EXPECT_EQ(NumDecomposedSdpaScoreChunks(Lfm2Prefill(), lfm25_cache, budget),
              1);
    // A 32K cache: 2 GiB of scores on 4 chunks of 512 MiB.
    EXPECT_EQ(
        NumDecomposedSdpaScoreChunks(Lfm2Prefill(), Lfm2Cache32K(), budget), 4);
    // Tests lower both budgets to split small shapes.
    EXPECT_EQ(DecomposedSdpaScoreChunkBudget(gpu, /*max_score_bytes=*/0,
                                             /*max_chunk_bytes=*/0),
              0);
  }
  // On OpenCL, at most the maximum allocation of the device.
  auto opencl = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm,
                            ::ml_drift::GpuApi::kOpenCl);
  opencl.opencl_info.max_allocation_size = 512ull << 20;
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(opencl), 512ull << 20);
  // Also below `kMaxDecomposedSdpaScoreChunkBytes`.
  opencl.opencl_info.max_allocation_size = 64ull << 20;
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(opencl), 64ull << 20);
}

TEST(UsesFusedSdpaKernelTest, OpenClAndWebGpuGatePrefillOnScoreBytes) {
  for (const auto api :
       {::ml_drift::GpuApi::kOpenCl, ::ml_drift::GpuApi::kWebGpu}) {
    const auto gpu = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm, api);
    // Score tensors within the budget keep the decomposed 2D register-tiled
    // BatchedMatMul prefill graph.
    EXPECT_FALSE(UsesFusedSdpaKernel(gpu, Lfm2Prefill(), Lfm2Cache(),
                                     /*is_prefill=*/true,
                                     /*from_cache_update=*/true));
    EXPECT_FALSE(UsesFusedSdpaKernel(gpu, Lfm2Prefill(),
                                     ::ml_drift::BHWC(1, 8, 8704, 64),
                                     /*is_prefill=*/true,
                                     /*from_cache_update=*/true));
    // 4 query heads with a 32K cache: 256 MiB.
    EXPECT_FALSE(UsesFusedSdpaKernel(gpu, ::ml_drift::BHWC(1, 4, 1024, 64),
                                     ::ml_drift::BHWC(1, 1, 32768, 64),
                                     /*is_prefill=*/true,
                                     /*from_cache_update=*/true));
    // Larger score tensors switch prefill to the work-group Flash kernel.
    EXPECT_TRUE(UsesFusedSdpaKernel(gpu, Lfm2Prefill(), Lfm2Cache32K(),
                                    /*is_prefill=*/true,
                                    /*from_cache_update=*/true));
    // Qwen3 0.6B with a 32K cache: 1 GiB.
    EXPECT_TRUE(UsesFusedSdpaKernel(gpu, ::ml_drift::BHWC(1, 16, 1024, 128),
                                    ::ml_drift::BHWC(1, 8, 32768, 128),
                                    /*is_prefill=*/true,
                                    /*from_cache_update=*/true));
  }
}

// WebGPU on Apple GPUs runs long-context prefill on score chunks of the
// decomposed graph, as Metal does where the MMA kernel does not apply.
TEST(PrefersChunkedDecomposedPrefillTest, OnlyWebGpuOnAppleGpus) {
  EXPECT_TRUE(PrefersChunkedDecomposedPrefill(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kWebGpu)));
  EXPECT_FALSE(PrefersChunkedDecomposedPrefill(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal)));
  EXPECT_FALSE(PrefersChunkedDecomposedPrefill(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kOpenCl)));
  EXPECT_FALSE(PrefersChunkedDecomposedPrefill(MakeGpuInfo(
      ::ml_drift::GpuVendor::kQualcomm, ::ml_drift::GpuApi::kWebGpu)));
  EXPECT_FALSE(PrefersChunkedDecomposedPrefill(MakeGpuInfo(
      ::ml_drift::GpuVendor::kNvidia, ::ml_drift::GpuApi::kWebGpu)));
}

TEST(UsesFusedSdpaKernelTest, AppleWebGpuPrefillRunsOnScoreChunks) {
  const auto apple_webgpu =
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kWebGpu);
  const auto other_webgpu = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm,
                                        ::ml_drift::GpuApi::kWebGpu);
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(apple_webgpu),
            kMaxDecomposedSdpaScoreChunkBytes);
  EXPECT_EQ(DecomposedSdpaScoreChunkBudget(other_webgpu),
            kMaxDecomposedSdpaScoreBytes);

  // Gemma 4 26B-A4B global attention, 1024-token prefill: 16 query heads share
  // 2 K/V heads of head dim 512. 512 MiB, 1 GiB and 2 GiB of scores run on 4, 8
  // and 8 chunks of 128, 128 and 256 MiB.
  const ::ml_drift::BHWC q_shape(1, 16, 1024, 512);
  for (const auto& [cache_size, chunks] :
       {std::pair{16384, 4}, std::pair{32768, 8}, std::pair{65536, 8}}) {
    const ::ml_drift::BHWC k_shape(1, 2, cache_size, 512);
    EXPECT_FALSE(UsesWorkGroupFlashPrefill(apple_webgpu, q_shape, k_shape))
        << "cache_size=" << cache_size;
    EXPECT_FALSE(UsesFusedSdpaKernel(apple_webgpu, q_shape, k_shape,
                                     /*is_prefill=*/true,
                                     /*from_cache_update=*/true))
        << "cache_size=" << cache_size;
    EXPECT_EQ(
        NumDecomposedSdpaScoreChunks(
            q_shape, k_shape, DecomposedSdpaScoreChunkBudget(apple_webgpu)),
        chunks)
        << "cache_size=" << cache_size;
  }
  // Other WebGPU devices keep the 512 MiB on one GEMM and switch to the
  // work-group Flash kernel above 768 MiB.
  EXPECT_FALSE(UsesWorkGroupFlashPrefill(other_webgpu, q_shape,
                                         ::ml_drift::BHWC(1, 2, 16384, 512)));
  EXPECT_TRUE(UsesWorkGroupFlashPrefill(other_webgpu, q_shape,
                                        ::ml_drift::BHWC(1, 2, 32768, 512)));

  // Plain multi-head attention has no GQA group to split: 32 heads with a 32K
  // cache keep 2 GiB of scores, so they stay on the work-group Flash kernel.
  EXPECT_TRUE(UsesWorkGroupFlashPrefill(apple_webgpu,
                                        ::ml_drift::BHWC(1, 32, 1024, 64),
                                        ::ml_drift::BHWC(1, 32, 32768, 64)));
  // A GQA group of 2 with a 64K cache: 2 chunks of 1 GiB.
  EXPECT_TRUE(UsesWorkGroupFlashPrefill(apple_webgpu,
                                        ::ml_drift::BHWC(1, 16, 1024, 128),
                                        ::ml_drift::BHWC(1, 8, 65536, 128)));
  // Qwen3 0.6B with a 32K cache: 2 chunks of 512 MiB stay on the GEMM.
  EXPECT_FALSE(UsesWorkGroupFlashPrefill(apple_webgpu,
                                         ::ml_drift::BHWC(1, 16, 1024, 128),
                                         ::ml_drift::BHWC(1, 8, 32768, 128)));

  // Tests still force the work-group kernel by lowering the score budget, and
  // single-token queries never take the prefill path.
  const ::ml_drift::BHWC small_q(1, 4, 7, 128);
  const ::ml_drift::BHWC small_k(1, 2, 64, 128);
  EXPECT_FALSE(UsesWorkGroupFlashPrefill(apple_webgpu, small_q, small_k));
  EXPECT_TRUE(UsesWorkGroupFlashPrefill(apple_webgpu, small_q, small_k,
                                        /*max_score_bytes=*/0));
  EXPECT_FALSE(UsesWorkGroupFlashPrefill(apple_webgpu,
                                         ::ml_drift::BHWC(1, 4, 1, 128),
                                         small_k, /*max_score_bytes=*/0));
}

TEST(UsesFusedSdpaKernelTest, OpenClPrefillBudgetHonorsMaxAllocation) {
  auto opencl = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm,
                            ::ml_drift::GpuApi::kOpenCl);
  opencl.opencl_info.max_allocation_size = 256ull << 20;
  // 544 MiB exceeds the 256 MiB maximum allocation of the device.
  EXPECT_TRUE(UsesFusedSdpaKernel(opencl, Lfm2Prefill(),
                                  ::ml_drift::BHWC(1, 8, 8704, 64),
                                  /*is_prefill=*/true,
                                  /*from_cache_update=*/true));
}

// Tests lower the score budget to run small prefill shapes on the work-group
// Flash kernel.
TEST(UsesWorkGroupFlashPrefillTest, HonorsScoreBudget) {
  // 4 query heads x 7 tokens x 64 keys x 2 B = 3,584 B of scores.
  const ::ml_drift::BHWC q_shape(1, 4, 7, 128);
  const ::ml_drift::BHWC k_shape(1, 2, 64, 128);
  for (const auto api :
       {::ml_drift::GpuApi::kOpenCl, ::ml_drift::GpuApi::kWebGpu}) {
    const auto gpu = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm, api);
    EXPECT_FALSE(UsesWorkGroupFlashPrefill(gpu, q_shape, k_shape));
    EXPECT_FALSE(UsesWorkGroupFlashPrefill(gpu, q_shape, k_shape,
                                           /*max_score_bytes=*/3584));
    EXPECT_TRUE(UsesWorkGroupFlashPrefill(gpu, q_shape, k_shape,
                                          /*max_score_bytes=*/3583));
    EXPECT_TRUE(UsesWorkGroupFlashPrefill(gpu, q_shape, k_shape,
                                          /*max_score_bytes=*/0));
    // Single-token queries never take the prefill path.
    EXPECT_FALSE(UsesWorkGroupFlashPrefill(gpu, ::ml_drift::BHWC(1, 4, 1, 128),
                                           k_shape, /*max_score_bytes=*/0));
  }
  // Metal prefill runs on the MMA kernel whatever the budget.
  EXPECT_FALSE(UsesWorkGroupFlashPrefill(
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal),
      q_shape, k_shape, /*max_score_bytes=*/0));
}

TEST(UsesFusedSdpaKernelTest, OpenClDecodeUsesFlashDecode) {
  const auto opencl = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm,
                                  ::ml_drift::GpuApi::kOpenCl);
  EXPECT_TRUE(UsesFusedSdpaKernel(opencl, Lfm2Decode(), Lfm2Cache(),
                                  /*is_prefill=*/false,
                                  /*from_cache_update=*/true));
  EXPECT_TRUE(UsesFusedSdpaKernel(opencl, Lfm2Decode(), Lfm2Cache32K(),
                                  /*is_prefill=*/false,
                                  /*from_cache_update=*/true));
}

TEST(UsesFusedSdpaKernelTest, WebGpuDecodeRequiresWholeGqaGroupPerWorkGroup) {
  // Default 16 KB workgroup storage.
  const auto webgpu_16k =
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kWebGpu);
  // Qwen3 0.6B (group of 2, head dim 128): both heads fit (15,616 B).
  EXPECT_TRUE(UsesFusedSdpaKernel(webgpu_16k, ::ml_drift::BHWC(1, 16, 1, 128),
                                  ::ml_drift::BHWC(1, 8, 32768, 128),
                                  /*is_prefill=*/false,
                                  /*from_cache_update=*/true));
  // LFM2 (group of 4, head dim 64): only 2 of 4 heads fit (4 need 17,920 B).
  EXPECT_FALSE(UsesFusedSdpaKernel(webgpu_16k, Lfm2Decode(), Lfm2Cache(),
                                   /*is_prefill=*/false,
                                   /*from_cache_update=*/true));
  // Head dim 256, group of 4: fewer heads than the group fit.
  EXPECT_FALSE(UsesFusedSdpaKernel(webgpu_16k, ::ml_drift::BHWC(1, 8, 1, 256),
                                   ::ml_drift::BHWC(1, 2, 1280, 256),
                                   /*is_prefill=*/false,
                                   /*from_cache_update=*/true));

  // With 32 KB of workgroup storage, the whole group of 4 fits.
  auto webgpu_32k = webgpu_16k;
  webgpu_32k.webgpu_info.max_compute_workgroup_storage_size = 32 * 1024;
  EXPECT_TRUE(UsesFusedSdpaKernel(webgpu_32k, Lfm2Decode(), Lfm2Cache(),
                                  /*is_prefill=*/false,
                                  /*from_cache_update=*/true));
  EXPECT_TRUE(UsesFusedSdpaKernel(webgpu_32k, ::ml_drift::BHWC(1, 8, 1, 256),
                                  ::ml_drift::BHWC(1, 2, 1280, 256),
                                  /*is_prefill=*/false,
                                  /*from_cache_update=*/true));
}

TEST(UsesFusedSdpaKernelTest, RequiresCacheUpdateAndSupportedShapes) {
  const auto opencl = MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm,
                                  ::ml_drift::GpuApi::kOpenCl);
  // Plain K/V tensors always take the decomposed graph.
  EXPECT_FALSE(UsesFusedSdpaKernel(opencl, Lfm2Prefill(), Lfm2Cache32K(),
                                   /*is_prefill=*/true,
                                   /*from_cache_update=*/false));
  // Multi-token decode (e.g. a speculative-decoding verifier) keeps its mask.
  EXPECT_FALSE(
      UsesFusedSdpaKernel(opencl, ::ml_drift::BHWC(1, 32, 2, 64), Lfm2Cache(),
                          /*is_prefill=*/false, /*from_cache_update=*/true));
  // The packed cache layout needs whole blocks of 4 keys.
  EXPECT_FALSE(UsesFusedSdpaKernel(
      opencl, Lfm2Decode(), ::ml_drift::BHWC(1, 8, 1281, 64),
      /*is_prefill=*/false, /*from_cache_update=*/true));
  // Head dim 0 has no channel slices.
  EXPECT_FALSE(UsesFusedSdpaKernel(opencl, ::ml_drift::BHWC(1, 32, 1, 0),
                                   ::ml_drift::BHWC(1, 8, 1280, 0),
                                   /*is_prefill=*/false,
                                   /*from_cache_update=*/true));
  // Query heads must be a multiple of the K/V heads.
  EXPECT_FALSE(
      UsesFusedSdpaKernel(opencl, ::ml_drift::BHWC(1, 12, 1, 64), Lfm2Cache(),
                          /*is_prefill=*/false, /*from_cache_update=*/true));
  EXPECT_FALSE(UsesFusedSdpaKernel(MakeGpuInfo(::ml_drift::GpuVendor::kQualcomm,
                                               ::ml_drift::GpuApi::kVulkan),
                                   Lfm2Decode(), Lfm2Cache(),
                                   /*is_prefill=*/false,
                                   /*from_cache_update=*/true));
}

TEST(SdpaTransposedKernelTest,
     Metal4Apple10SelectsMppFlashPrefillForHeadDim64And128) {
  auto build_prefill_model = [](const ::ml_drift::GpuInfo& gpu_info,
                                int head_dim) -> ::ml_drift::GpuModel {
    constexpr int kQHeads = 32;
    constexpr int kKvHeads = 8;
    constexpr int kTokens = 64;
    constexpr int kCacheSize = 256;
    const ::ml_drift::DataType dtype = ::ml_drift::DataType::kFloat16;
    ::ml_drift::GpuModelBuilder builder(gpu_info, {},
                                        ::ml_drift::CalculationsPrecision::kF16,
                                        ::ml_drift::TensorStorageType::kBuffer);
    auto q = builder.AddTensor(::ml_drift::BHWC(1, kQHeads, kTokens, head_dim),
                               dtype);
    auto k = builder.AddTensor(1, kKvHeads, kCacheSize, head_dim,
                               ::ml_drift::TensorStorageType::kBuffer, dtype);
    auto v = builder.AddTensor(1, kKvHeads, head_dim, kCacheSize,
                               ::ml_drift::TensorStorageType::kBuffer, dtype);
    ::ml_drift::Tensor<::ml_drift::StrongShape<::ml_drift::Layout::kBHWC>,
                       ::ml_drift::DataType::kInt32>
        param_cpu;
    param_cpu.shape = ::ml_drift::BHWC(1, 1, 1, 7);
    param_cpu.data = {0, kTokens, kTokens, 0, 0, 0, 0};
    ::ml_drift::TensorDescriptor param_desc(
        ::ml_drift::DataType::kInt32, ::ml_drift::TensorStorageType::kBuffer,
        ::ml_drift::Layout::kBHWC);
    param_desc.UploadData(param_cpu);
    auto param = builder.AddConstantTensor(std::move(param_desc));
    auto out = builder.AddTensor(
        ::ml_drift::BHWC(1, kQHeads, kTokens, head_dim), dtype);

    SdpaTransposedAttributes attr;
    attr.runtime_check.src_end_ch_index = 2;
    attr.from_cache_update = true;
    attr.is_prefill = true;
    attr.is_causal = true;
    attr.bmm1_weights.weights_shape =
        ::ml_drift::OHWI(kCacheSize, kKvHeads, 1, head_dim);
    attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
        ::ml_drift::DataType::kFloat32, attr.bmm1_weights.weights_shape);
    attr.bmm1_weights.desc.layout =
        ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
    attr.bmm2_weights.weights_shape =
        ::ml_drift::OHWI(head_dim, kKvHeads, 1, kCacheSize);
    attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
        ::ml_drift::DataType::kFloat32, attr.bmm2_weights.weights_shape);

    EXPECT_TRUE(BuildSdpaTransposedGpuGraph({q.id, k.id, v.id, param.id},
                                            out.id, attr, &builder)
                    .ok());
    ::ml_drift::GpuModel gpu_model;
    EXPECT_TRUE(builder
                    .GetGpuModel({{q.id, 0}, {k.id, 1}, {v.id, 2}},
                                 {{out.id, 0}}, &gpu_model)
                    .ok());
    return gpu_model;
  };

  ::ml_drift::GpuInfo m5_metal4 =
      MakeGpuInfo(::ml_drift::GpuVendor::kApple, ::ml_drift::GpuApi::kMetal);
  m5_metal4.apple_info = ::ml_drift::AppleInfo("apple m5 max");
  m5_metal4.supported_wave_sizes = {32};
  m5_metal4.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal4_0;
  m5_metal4.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  m5_metal4.metal_info.has_bugs_with_mpp = false;

  for (int head_dim : {64, 128}) {
    ::ml_drift::GpuModel model = build_prefill_model(m5_metal4, head_dim);
    ASSERT_EQ(model.nodes.size(), 1u) << "head_dim=" << head_dim;
    EXPECT_EQ(model.nodes[0].name, "flash_prefill_sdpa_mpp")
        << "head_dim=" << head_dim;
    EXPECT_TRUE(absl::StrContains(model.nodes[0].gpu_operation->code_,
                                  "mpp::tensor_ops::matmul2d"))
        << "head_dim=" << head_dim;
  }

  // Unsupported head_dim (32) and Apple9 (M4) keep the 8x8 simdgroup_matrix
  // flash_prefill_sdpa kernel.
  {
    ::ml_drift::GpuModel hd32_model = build_prefill_model(m5_metal4, 32);
    ASSERT_EQ(hd32_model.nodes.size(), 1u);
    EXPECT_EQ(hd32_model.nodes[0].name, "flash_prefill_sdpa");
    EXPECT_TRUE(absl::StrContains(hd32_model.nodes[0].gpu_operation->code_,
                                  "simdgroup_multiply_accumulate"));
  }
  {
    ::ml_drift::GpuInfo m4_metal4 = m5_metal4;
    m4_metal4.apple_info = ::ml_drift::AppleInfo("apple m4 pro");
    ::ml_drift::GpuModel m4_model = build_prefill_model(m4_metal4, 64);
    ASSERT_EQ(m4_model.nodes.size(), 1u);
    EXPECT_EQ(m4_model.nodes[0].name, "flash_prefill_sdpa");
    EXPECT_TRUE(absl::StrContains(m4_model.nodes[0].gpu_operation->code_,
                                  "simdgroup_multiply_accumulate"));
  }
}

TEST(SdpaTransposedKernelTest,
     MetalFlashPrefillValidatesMaskShapeAndHandlesRowBroadcast) {
  constexpr int kQHeads = 32;
  constexpr int kKvHeads = 8;
  constexpr int kTokens = 64;
  constexpr int kCacheSize = 256;
  constexpr int kHeadDim = 64;

  auto build_masked_prefill_model =
      [](const ::ml_drift::GpuInfo& gpu_info,
         const ::ml_drift::BHWC& mask_shape) -> ::ml_drift::GpuModel {
    const ::ml_drift::DataType dtype = ::ml_drift::DataType::kFloat16;
    ::ml_drift::GpuModelBuilder builder(gpu_info, {},
                                        ::ml_drift::CalculationsPrecision::kF16,
                                        ::ml_drift::TensorStorageType::kBuffer);
    auto q = builder.AddTensor(::ml_drift::BHWC(1, kQHeads, kTokens, kHeadDim),
                               dtype);
    auto k = builder.AddTensor(1, kKvHeads, kCacheSize, kHeadDim,
                               ::ml_drift::TensorStorageType::kBuffer, dtype);
    auto v = builder.AddTensor(1, kKvHeads, kHeadDim, kCacheSize,
                               ::ml_drift::TensorStorageType::kBuffer, dtype);
    auto mask = builder.AddTensor(mask_shape, dtype);
    auto out = builder.AddTensor(
        ::ml_drift::BHWC(1, kQHeads, kTokens, kHeadDim), dtype);

    SdpaTransposedAttributes attr;
    attr.from_cache_update = true;
    attr.is_prefill = true;
    attr.is_causal = false;
    attr.bmm1_weights.weights_shape =
        ::ml_drift::OHWI(kCacheSize, kKvHeads, 1, kHeadDim);
    attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
        ::ml_drift::DataType::kFloat32, attr.bmm1_weights.weights_shape);
    attr.bmm1_weights.desc.layout =
        ::ml_drift::WeightsLayout::kOSpatialIOGroupO4I4;
    attr.bmm2_weights.weights_shape =
        ::ml_drift::OHWI(kHeadDim, kKvHeads, 1, kCacheSize);
    attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
        ::ml_drift::DataType::kFloat32, attr.bmm2_weights.weights_shape);

    EXPECT_TRUE(BuildSdpaTransposedGpuGraph({q.id, k.id, v.id, mask.id}, out.id,
                                            attr, &builder)
                    .ok());
    ::ml_drift::GpuModel gpu_model;
    EXPECT_TRUE(
        builder
            .GetGpuModel({{q.id, 0}, {k.id, 1}, {v.id, 2}, {mask.id, 3}},
                         {{out.id, 0}}, &gpu_model)
            .ok());
    return gpu_model;
  };

  ::ml_drift::GpuInfo m5_metal4;
  ::ml_drift::GetGpuInfoFromDeviceDescription(
      "Apple M5 Max", ::ml_drift::GpuApi::kMetal, &m5_metal4);
  m5_metal4.supported_wave_sizes = {32};
  m5_metal4.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal4_0;
  m5_metal4.metal_info.max_work_group_size_x = 1024;
  m5_metal4.metal_info.max_work_group_size_y = 1024;
  m5_metal4.metal_info.max_work_group_size_z = 64;
  m5_metal4.metal_info.buffer_max_size = 1ull << 30;
  m5_metal4.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  m5_metal4.metal_info.has_bugs_with_mpp = false;

  ::ml_drift::GpuInfo m4_metal4 = m5_metal4;
  m4_metal4.apple_info = ::ml_drift::AppleInfo("apple m4 pro");

  // Broadcast mask [1, 1, 1, cache_size] reads row 0 in both fused kernels.
  {
    ::ml_drift::GpuModel m5_model = build_masked_prefill_model(
        m5_metal4, ::ml_drift::BHWC(1, 1, 1, kCacheSize));
    ASSERT_EQ(m5_model.nodes.size(), 1u);
    EXPECT_EQ(m5_model.nodes[0].name, "flash_prefill_sdpa_mpp");
    EXPECT_THAT(m5_model.nodes[0].gpu_operation->code_,
                testing::ContainsRegex(R"(col_base >> 2[^\n]*\+ \(0\)\))"));
    EXPECT_THAT(
        m5_model.nodes[0].gpu_operation->code_,
        testing::Not(testing::ContainsRegex(
            R"(col_base >> 2[^\n]*\+ \(X_row[01]\)\))")));

    ::ml_drift::GpuModel m4_model = build_masked_prefill_model(
        m4_metal4, ::ml_drift::BHWC(1, 1, 1, kCacheSize));
    ASSERT_EQ(m4_model.nodes.size(), 1u);
    EXPECT_EQ(m4_model.nodes[0].name, "flash_prefill_sdpa");
    EXPECT_THAT(m4_model.nodes[0].gpu_operation->code_,
                testing::ContainsRegex(R"(msl0_0[^\n]*\+ \(0\)\))"));
    EXPECT_THAT(m4_model.nodes[0].gpu_operation->code_,
                testing::Not(testing::ContainsRegex(
                    R"(msl0_0[^\n]*\+ \(X_row\)\))")));
  }

  // Per-token mask [1, 1, T, cache_size] reads each query's row.
  {
    ::ml_drift::GpuModel m5_model = build_masked_prefill_model(
        m5_metal4, ::ml_drift::BHWC(1, 1, kTokens, kCacheSize));
    ASSERT_EQ(m5_model.nodes.size(), 1u);
    EXPECT_EQ(m5_model.nodes[0].name, "flash_prefill_sdpa_mpp");
    EXPECT_THAT(m5_model.nodes[0].gpu_operation->code_,
                testing::ContainsRegex(R"(col_base >> 2[^\n]*\+ \(X_row0\)\))"));
    EXPECT_THAT(m5_model.nodes[0].gpu_operation->code_,
                testing::ContainsRegex(R"(col_base >> 2[^\n]*\+ \(X_row1\)\))"));
    EXPECT_THAT(m5_model.nodes[0].gpu_operation->code_,
                testing::HasSubstr("m_prev0 = -1.0e10f"));
    EXPECT_THAT(m5_model.nodes[0].gpu_operation->code_,
                testing::HasSubstr("m_prev1 = -1.0e10f"));
    EXPECT_THAT(m5_model.nodes[0].gpu_operation->code_,
                testing::HasSubstr("= -1.0e20f;"));

    ::ml_drift::GpuModel m4_model = build_masked_prefill_model(
        m4_metal4, ::ml_drift::BHWC(1, 1, kTokens, kCacheSize));
    ASSERT_EQ(m4_model.nodes.size(), 1u);
    EXPECT_EQ(m4_model.nodes[0].name, "flash_prefill_sdpa");
    EXPECT_THAT(m4_model.nodes[0].gpu_operation->code_,
                testing::ContainsRegex(R"(msl0_0[^\n]*\+ \(X_row\)\))"));
  }

  // Unsupported masks (batched, per-head, mismatched width, or shorter than
  // cache) fall back to the decomposed SDPA graph instead of reading out of
  // bounds or mis-indexing a kBHWC tensor with 3-arg reads.
  for (const ::ml_drift::BHWC& bad_mask : {
           ::ml_drift::BHWC(2, 1, kTokens, kCacheSize),
           ::ml_drift::BHWC(1, kQHeads, kTokens, kCacheSize),
           ::ml_drift::BHWC(1, 1, kTokens / 2, kCacheSize),
           ::ml_drift::BHWC(1, 1, kTokens, kCacheSize / 2),
       }) {
    ::ml_drift::GpuModel m5_model =
        build_masked_prefill_model(m5_metal4, bad_mask);
    EXPECT_GT(m5_model.nodes.size(), 1u);
    for (const auto& node : m5_model.nodes) {
      EXPECT_NE(node.name, "flash_prefill_sdpa_mpp");
      EXPECT_NE(node.name, "flash_prefill_sdpa");
    }
  }
}

}  // namespace
}  // namespace litert::ml_drift
