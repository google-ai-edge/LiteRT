/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner_util.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::ml_drift_runner_internal {
namespace {

const char* ActivationReasonName(MlDriftFcActivationDecision::Reason reason) {
  using Reason = MlDriftFcActivationDecision::Reason;
  switch (reason) {
    case Reason::kSelected:
      return "selected";
    case Reason::kDisabled:
      return "disabled";
    case Reason::kMissingWeightSums:
      return "missing_weight_sums";
    case Reason::kMultipleScaleBlocks:
      return "multiple_scale_blocks";
    case Reason::kMissingAdditiveZeroPoint:
      return "missing_additive_zero_point";
    case Reason::kBelowMinTokens:
      return "below_min_tokens";
    case Reason::kPreferDirectFc:
      return "prefer_direct_fc";
    case Reason::kUnsupportedInt8Convolution:
      return "unsupported_int8_convolution";
  }
  return "unknown";
}

}  // namespace

std::string WeightPackingJson(
    const absl::flat_hash_map<std::string, MlDriftBuildContext::WeightPackStat>&
        stats) {
  // Custom ops may provide arbitrary kind strings. Group unknown kinds rather
  // than emitting them as keys, and keep the order independent of the hash map.
  std::string out = "{";
  auto append = [&](const char* kind,
                    const MlDriftBuildContext::WeightPackStat& s) {
    if (out.size() > 1) out += ',';
    absl::StrAppend(&out, "\"", kind, "\":{\"count\":", s.count,
                    ",\"bytes\":", s.bytes, ",\"time_us\":",
                    absl::ToInt64Microseconds(s.time), "}");
  };
  constexpr const char* kKinds[] = {
      "fp", "int2", "int4", "int8", "scales", "gpu_register", "gpu_convert"};
  for (const char* kind : kKinds) {
    if (auto it = stats.find(kind); it != stats.end()) append(kind, it->second);
  }
  MlDriftBuildContext::WeightPackStat other;
  bool has_other = false;
  for (const auto& [kind, stat] : stats) {
    bool known = false;
    for (const char* key : kKinds) {
      if (kind == key) known = true;
    }
    if (known) continue;
    has_other = true;
    other.time += stat.time;
    other.bytes += stat.bytes;
    other.count += stat.count;
  }
  if (has_other) append("other", other);
  out += '}';
  return out;
}

std::string FcActivationJson(
    absl::Span<const MlDriftFcActivationDecision> decisions) {
  LoweringReport report;
  for (const auto& d : decisions) report.RecordFc(d);
  return report.FcJson();
}

void LoweringReport::RecordFc(const MlDriftFcActivationDecision& decision) {
  constexpr size_t kMaxExamples = 64;
  ++fc_count;
  if (decision.reason == MlDriftFcActivationDecision::Reason::kSelected) {
    ++fc_selected;
  }
  if (examples.size() < kMaxExamples) examples.push_back(decision);
}

std::string LoweringReport::FcJson() const {
  std::string rows = "[";
  for (const auto& d : examples) {
    if (rows.size() > 1) rows += ',';
    const auto& x = d.input_shape;
    const auto& w = d.weight_shape;
    absl::StrAppend(
        &rows, R"({"operation_id":)", d.operation_id, R"(,"reason":")",
        ActivationReasonName(d.reason),
        R"(","weight_bits":)", BitSize(d.weight_type), R"(,"input_bhwc":[)",
        x.b, ",", x.h, ",", x.w, ",", x.c, R"(],"weight_ohwi":[)", w.o, ",",
        w.h, ",", w.w, ",", w.i, R"(],"min_tokens":)",
        d.min_tokens > 0 ? absl::StrCat(d.min_tokens) : "null", "}");
  }
  return absl::StrCat(R"({"count":)", fc_count, R"(,"selected":)",
                      fc_selected, R"(,"truncated":)",
                      fc_count > examples.size() ? "true" : "false",
                      R"(,"examples":)", rows, "]}");
}

std::string LoweringReport::SdpaJson() const {
  std::vector<std::string> keys;
  for (const auto& [key, count] : sdpa.counts) {
    if (!key.empty() && key.size() <= 64 &&
        key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
            std::string::npos) {
      keys.push_back(key);
    }
  }
  std::sort(keys.begin(), keys.end());
  std::string out = "{";
  for (const std::string& key : keys) {
    if (out.size() > 1) out += ',';
    absl::StrAppend(&out, "\"", key, "\":", sdpa.counts.at(key));
  }
  out += '}';
  return out;
}

std::string DispatchSummaryJson(const ml_drift::ProfilingInfo& profile) {
  // The sum of dispatch durations is not elapsed wall time. Report the index
  // so a developer can look up the slowest dispatch locally without its label.
  const auto& dispatches = profile.dispatches;
  if (dispatches.empty()) {
    return R"({"count":0,"sum_us":0,"slowest":null})";
  }
  size_t slowest = 0;
  for (size_t i = 1; i < dispatches.size(); ++i) {
    if (dispatches[i].duration > dispatches[slowest].duration) slowest = i;
  }
  return absl::StrCat(R"({"count":)", dispatches.size(), R"(,"sum_us":)",
                      absl::ToInt64Microseconds(profile.GetTotalTime()),
                      R"(,"slowest":{"index":)", slowest, R"(,"duration_us":)",
                      absl::ToInt64Microseconds(dispatches[slowest].duration),
                      "}}");
}

FcAndEmbeddingWeights CollectFcAndEmbeddingWeights(
    absl::Span<const graph::Operation* const> execution_plan) {
  FcAndEmbeddingWeights weights;
  absl::flat_hash_set<graph::Tensor> seen;
  for (const graph::Operation* op : execution_plan) {
    const bool fully_connected = op->GetName() == "FullyConnected";
    if (!fully_connected && op->GetName() != "EmbeddingLookup") continue;
    const graph::Tensor& weights_tensor = op->inputs[1];
    if (seen.insert(weights_tensor).second) {
      weights.ordered.push_back(weights_tensor);
    }
    if (fully_connected) {
      weights.used_by_fully_connected.insert(weights_tensor);
    }
  }
  return weights;
}

std::optional<GpuWeightConversionSpec> GetGpuWeightConversionSpec(
    ml_drift::GpuModelBuilder& builder, const graph::TensorInformation& info,
    bool wants_sum_i) {
  // Named constant 2D (output x input channels) weights.
  if (info.buffer == nullptr || info.name.empty() || info.shape.size() != 2 ||
      info.shape[0] <= 0 || info.shape[1] <= 0) {
    return std::nullopt;
  }
  GpuWeightConversionSpec spec;
  spec.ohwi = ml_drift::OHWI(info.shape[0], 1, 1, info.shape[1]);
  const size_t num_values = spec.ohwi.DimensionsProduct();
  // `CreateAccumulateInputChannels` (`sum_i`) reads whole groups of 4 output
  // channels and needs `i % 8 == 0` for INT4 (`i % 4 == 0` for INT8). INT2
  // `sum_i` has no raw GPU converter, so those weights keep the CPU path.
  spec.needs_sum_i = wants_sum_i;
  if (spec.needs_sum_i && spec.ohwi.o % 4 != 0) return std::nullopt;
  // The raw type and the kernel layout that the CPU path selects for it.
  if (info.type == Type::kI4) {
    // ML Drift's raw INT4 converter needs whole input bytes per row group.
    if (spec.ohwi.i % 4 != 0) return std::nullopt;
    if (spec.needs_sum_i && spec.ohwi.i % 8 != 0) return std::nullopt;
    spec.src_type = ml_drift::DataType::kInt4;
    spec.desc = builder.GetFullyConnectedInt4WeightsDesc(spec.ohwi);
    spec.raw_bytes = (num_values + 1) / 2;
  } else if (info.type == Type::kI8) {
    if (spec.needs_sum_i && spec.ohwi.i % 4 != 0) return std::nullopt;
    spec.src_type = ml_drift::DataType::kInt8;
    spec.desc = builder.GetFullyConnectedInt8WeightsDesc(spec.ohwi);
    spec.raw_bytes = num_values;
  } else if (info.type == Type::kI2) {
    if (spec.needs_sum_i || spec.ohwi.i % 4 != 0) return std::nullopt;
    spec.src_type = ml_drift::DataType::kInt2;
    spec.desc = builder.GetFullyConnectedInt2WeightsDesc(spec.ohwi);
    spec.raw_bytes = (num_values + 3) / 4;
  } else {
    return std::nullopt;
  }
  // Same storage as the CPU paths: linear layouts in a buffer, the I4O4
  // layout in one 2D texture (`GetTensorDescriptorsForWeightsLayout` gives
  // the same storage, size and bytes as the CPU paths for these layouts). The
  // CPU paths store the other layouts differently (e.g. in a buffer for
  // embeddings), so they keep the CPU paths.
  const bool texture_layout =
      spec.desc.layout ==
      ml_drift::WeightsLayout::k2DYIsSpatialIOAndXIsOGroupI4O4;
  if (!spec.desc.IsLinearLayout() && !texture_layout) return std::nullopt;
  if (spec.desc.type != ml_drift::DataType::kUint4 &&
      spec.desc.type != ml_drift::DataType::kUint8 &&
      spec.desc.type != ml_drift::DataType::kUint2) {
    return std::nullopt;
  }
  std::vector<ml_drift::TensorDescriptor> dst_descs =
      ml_drift::GetTensorDescriptorsForWeightsLayout(spec.ohwi, spec.desc);
  if (dst_descs.size() != 1) return std::nullopt;
  spec.dst_desc = std::move(dst_descs[0]);
  return spec;
}

ml_drift::TensorDescriptor GpuWeightsSumIDescriptor(int out_channels) {
  ml_drift::TensorDescriptor desc(ml_drift::DataType::kInt32,
                                  ml_drift::TensorStorageType::kBuffer,
                                  ml_drift::Layout::kLinear);
  desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, out_channels));
  return desc;
}

size_t GpuWeightConversionBatchEnd(
    absl::Span<const GpuWeightConversion> conversions, size_t begin,
    size_t max_batch_bytes) {
  size_t end = begin;
  size_t batch_bytes = 0;
  while (end < conversions.size() &&
         (end == begin ||
          batch_bytes + conversions[end].raw_bytes <= max_batch_bytes)) {
    batch_bytes += conversions[end].raw_bytes;
    ++end;
  }
  return end;
}

absl::StatusOr<GpuWeightConversionModel> CreateGpuWeightConversionModel(
    const ml_drift::GpuInfo& gpu_info,
    absl::Span<const GpuWeightConversion> batch) {
  // The weights and their `sum_i` share one raw input (same source pointer).
  ml_drift::WeightsManager weights_manager;
  for (const GpuWeightConversion& c : batch) {
    weights_manager.RegisterWeightsConversion({c.handle.id}, c.desc, c.ohwi,
                                              c.src_type, c.raw.data());
    if (c.sum_i.has_value()) {
      weights_manager.RegisterWeightsSumIConversion({c.sum_i->id}, c.ohwi,
                                                    c.src_type, c.raw.data());
    }
  }
  GpuWeightConversionModel conversion;
  LRT_TENSOR_RETURN_IF_ERROR(weights_manager.CreateConversionGpuModel(
      gpu_info, &conversion.model, &conversion.io_mapping,
      &conversion.uploads));
  return conversion;
}

absl::StatusOr<ml_drift::TensorDescriptor> RawWeightsDescriptor(
    const ml_drift::GpuModel& conversion_model,
    const ml_drift::WeightsManager::UploadWeightsInfo& upload) {
  auto desc_it = conversion_model.tensors.find(upload.input_id);
  if (desc_it == conversion_model.tensors.end()) {
    return absl::InternalError("Missing raw weights tensor");
  }
  ml_drift::TensorDescriptor raw_desc =
      CopyDescriptorWithoutData(desc_it->second);
  raw_desc.UploadDataRaw(absl::MakeConstSpan(
      static_cast<const uint8_t*>(upload.data), upload.size));
  return raw_desc;
}

}  // namespace litert::tensor::ml_drift_runner_internal
