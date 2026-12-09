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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_TRACKED_OPS_LOG_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_TRACKED_OPS_LOG_H_

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace litert::nvidia {

// The compile log counts, per signature, the ops of a few kinds that share an
// op code with many others (a composite by its name, a custom op by its
// code): how many the signature has, how many are in the partitions the
// plugin selected, and why the others are not. The lines are built here,
// without LiteRT or TensorRT, so that their format has a test.

// Why the partition function leaves out an op that the graph builder would
// lower. The builder's own reasons are the tokens of its reject-reason
// functions (TensorRtTrackedOp::reject_reason).
inline constexpr char kTrackedOpPartitionPolicy[] = "partition_policy";
inline constexpr char kTrackedOpEnvDisabledOps[] = "env_disabled_ops";
inline constexpr char kTrackedOpSelectedOpCap[] = "selected_op_cap";
inline constexpr char kTrackedOpSmallIsland[] = "small_island";
// The builder gave no reason and yet does not take the op: the two answers
// must agree, so this token in a log is a bug of the plugin.
inline constexpr char kTrackedOpBuilderDeclined[] = "builder_declined";

// The ops of one kind in one signature.
struct TrackedOpTally {
  std::string kind;
  int total = 0;
  // In the final selection of the partition function.
  int lowered = 0;
  // The other ops, by reason token.
  std::map<std::string, int> rejected;
};

// Counts one op of `kind` in `tallies`, which stay sorted by kind: lowered
// when `reject_reason` is null, else rejected for that reason.
inline void CountTrackedOp(std::vector<TrackedOpTally>& tallies,
                           const char* kind, const char* reject_reason) {
  const std::string name(kind == nullptr ? "" : kind);
  auto tally = tallies.begin();
  while (tally != tallies.end() && tally->kind < name) {
    ++tally;
  }
  if (tally == tallies.end() || tally->kind != name) {
    tally = tallies.insert(tally, TrackedOpTally{});
    tally->kind = name;
  }
  ++tally->total;
  if (reject_reason == nullptr) {
    ++tally->lowered;
  } else {
    ++tally->rejected[reject_reason];
  }
}

// The log lines of a signature: for each kind with an op,
//   NVIDIA TensorRT-RTX tracked ops: signature=<name> pass=<k> kind=<kind>
//       total=<n> lowered=<n> rejected=<n> partitions=<p>
// and then, for each reason, in the order of the tokens,
//   NVIDIA TensorRT-RTX tracked ops rejected: signature=<name> pass=<k>
//       kind=<kind> reason=<token> count=<n>
// each on one line. `pass` counts the calls of the partition function on the
// signature (LiteRT calls it again after it inlines the composites the plugin
// declined), and `partitions` the islands the plugin keeps in the signature.
// A signature without a name is "(unnamed)".
inline std::vector<std::string> TrackedOpsLogLines(
    const std::string& signature, int pass, size_t partitions,
    const std::vector<TrackedOpTally>& tallies) {
  const std::string where =
      "signature=" +
      (signature.empty() ? std::string("(unnamed)") : signature) +
      " pass=" + std::to_string(pass);
  std::vector<std::string> lines;
  for (const auto& tally : tallies) {
    if (tally.total <= 0) {
      continue;
    }
    lines.push_back("NVIDIA TensorRT-RTX tracked ops: " + where + " kind=" +
                    tally.kind + " total=" + std::to_string(tally.total) +
                    " lowered=" + std::to_string(tally.lowered) +
                    " rejected=" + std::to_string(tally.total - tally.lowered) +
                    " partitions=" + std::to_string(partitions));
    for (const auto& [reason, count] : tally.rejected) {
      if (count <= 0) {
        continue;
      }
      lines.push_back("NVIDIA TensorRT-RTX tracked ops rejected: " + where +
                      " kind=" + tally.kind + " reason=" + reason +
                      " count=" + std::to_string(count));
    }
  }
  return lines;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_TRACKED_OPS_LOG_H_
