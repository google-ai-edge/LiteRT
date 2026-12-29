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

#include "tensor/models/common/ml_drift_profile.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tensor/models/common/decoder_forward_pass.h"

namespace litert::tensor::models::common::internal {

ProfileMode ParseProfileMode(const char* env_value) {
  if (env_value == nullptr) return ProfileMode::kOff;
  const absl::string_view value(env_value);
  if (value == "1") return ProfileMode::kDetailed;
  if (value == "2") return ProfileMode::kCompact;
  return ProfileMode::kOff;
}

ProfileMode GetProfileModeFromEnv() {
  return ParseProfileMode(std::getenv("LRT_PROFILE"));
}

MutableProfileStates CollectMutableProfileStates(
    const DecoderLayout& layout, int cache_len,
    const std::vector<bool>& in_graph_kv_writes) {
  MutableProfileStates targets;
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) continue;
    if (spec.kind == LayerStateKind::kKvCache) {
      if (cache_len > 0 && l < static_cast<int>(in_graph_kv_writes.size()) &&
          in_graph_kv_writes[l]) {
        targets.kv_layers.push_back(l);
      }
      continue;
    }
    // Non-KV passes write conv_state directly only when cache_len == 0; all
    // three backends leave conv_state_<l> on an internal output tensor when
    // cache_len > 0 (even for seq_len == 1). Recurrent state aliases in-place
    // for all sequence lengths.
    if (cache_len == 0) {
      targets.conv_layers.push_back(l);
    }
    if (spec.kind == LayerStateKind::kConvRecurrent) {
      targets.recurrent_layers.push_back(l);
    }
  }
  return targets;
}

void LogCompactProfile(const ml_drift::ProfilingInfo& prof, int seq_len,
                       int cache_len) {
  const double total_ms = absl::ToDoubleMilliseconds(prof.GetTotalTime());
  ABSL_LOG(INFO) << absl::StrFormat(
      "LRT_PROF seq_len=%d cache_len=%d dispatches=%d gpu_total=%.3f ms",
      seq_len, cache_len, static_cast<int>(prof.dispatches.size()), total_ms);
  // Group by full label with trailing digits stripped (layer indices).
  absl::flat_hash_map<std::string, ml_drift::ProfilingInfo::OpTypeStatistics>
      groups;
  for (const auto& d : prof.dispatches) {
    std::string key = d.label;
    const size_t sp = key.find(' ');
    if (sp != std::string::npos) key = key.substr(0, sp);
    while (!key.empty() &&
           (std::isdigit(static_cast<unsigned char>(key.back())) ||
            key.back() == '_')) {
      key.pop_back();
    }
    auto& g = groups[key];
    g.count++;
    g.total_time += d.duration;
    g.total_flops += d.flops;
    g.total_bytes += d.read_mem_size + d.write_mem_size;
  }
  std::vector<std::pair<std::string, ml_drift::ProfilingInfo::OpTypeStatistics>>
      sorted(groups.begin(), groups.end());
  absl::c_sort(sorted, [](const auto& a, const auto& b) {
    return a.second.total_time > b.second.total_time;
  });
  for (const auto& [name, g] : sorted) {
    const double ms = absl::ToDoubleMilliseconds(g.total_time);
    const double s = ms / 1e3;
    ABSL_LOG(INFO) << absl::StrFormat(
        "LRT_PROF_OP %-40s n=%4d %8.3f ms %5.1f%% %7.1f GB/s %7.1f GFLOP/s",
        name, g.count, ms, total_ms > 0 ? 100.0 * ms / total_ms : 0.0,
        s > 0 ? g.total_bytes / s / 1e9 : 0.0,
        s > 0 ? g.total_flops / s / 1e9 : 0.0);
  }
  std::vector<const ml_drift::ProfilingInfo::DispatchInfo*> top;
  top.reserve(prof.dispatches.size());
  for (const auto& d : prof.dispatches) top.push_back(&d);
  absl::c_sort(top, [](const auto* a, const auto* b) {
    return a->duration > b->duration;
  });
  for (size_t i = 0; i < std::min<size_t>(top.size(), 25); ++i) {
    const auto& d = *top[i];
    std::string out_shape;
    if (!d.outshape.empty()) out_shape = ml_drift::ToString(d.outshape[0]);
    ABSL_LOG(INFO) << absl::StrFormat(
        "LRT_PROF_TOP %2d %8.3f ms wg=%d,%d,%d out=%s %s", static_cast<int>(i),
        absl::ToDoubleMilliseconds(d.duration), d.work_group_size.x,
        d.work_group_size.y, d.work_group_size.z, out_shape,
        d.label.substr(0, 120));
  }
}

void LogProfileResult(ProfileMode mode, absl::string_view backend_label,
                      const ml_drift::ProfilingInfo& prof, int seq_len,
                      int cache_len) {
  if (mode == ProfileMode::kCompact) {
    LogCompactProfile(prof, seq_len, cache_len);
    return;
  }
  if (mode != ProfileMode::kDetailed) return;
  const std::string report = prof.GetDetailedReport();
  std::cerr << "\n=== " << backend_label << " Profile (seq_len=" << seq_len
            << ", cache_len=" << cache_len << ") ===\n"
            << report << "\n";
  ABSL_LOG(INFO) << "=== " << backend_label << " Profile (seq_len=" << seq_len
                 << ", cache_len=" << cache_len << ") ===\n"
                 << report;
}

void LogProfileSkipped(absl::string_view backend_label, int seq_len,
                       int cache_len, absl::string_view reason) {
  ABSL_LOG(WARNING) << absl::StrFormat(
      "LRT_PROF_SKIPPED backend=%s seq_len=%d cache_len=%d reason=%s",
      backend_label, seq_len, cache_len, reason);
}

absl::Status RunProfileWithStateRestore(
    ProfileMode mode, absl::string_view backend_label, int seq_len,
    int cache_len, absl::FunctionRef<absl::Status()> snapshot,
    absl::FunctionRef<absl::Status()> restore,
    absl::FunctionRef<absl::StatusOr<ml_drift::ProfilingInfo>()> profile) {
  if (mode == ProfileMode::kOff) return absl::OkStatus();
  const absl::Status snapshot_status = snapshot();
  if (!snapshot_status.ok()) {
    LogProfileSkipped(backend_label, seq_len, cache_len,
                      snapshot_status.message());
    return absl::OkStatus();
  }
  const absl::StatusOr<ml_drift::ProfilingInfo> prof = profile();
  const absl::Status restore_status = restore();
  if (!prof.ok()) {
    ABSL_LOG(WARNING) << backend_label
                      << " profiling failed: " << prof.status();
  }
  if (!restore_status.ok()) return restore_status;
  if (!prof.ok()) return absl::OkStatus();
  LogProfileResult(mode, backend_label, *prof, seq_len, cache_len);
  return absl::OkStatus();
}

}  // namespace litert::tensor::models::common::internal
