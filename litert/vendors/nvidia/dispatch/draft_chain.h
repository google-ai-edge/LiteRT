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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DRAFT_CHAIN_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DRAFT_CHAIN_H_

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace litert::nvidia {

// Maximum number of MTP draft steps kept in flight ahead of the host (supports
// rounds of up to kDraftFeedDepth + 1 = 8 steps).
inline constexpr int kDraftFeedDepth = 7;

// Number of pinned handoff / device snapshot / device token sets: one for the
// step the host currently holds, up to kDraftFeedDepth in flight, and one spare
// for the next launch or refill.
inline constexpr int kDraftHandoffCount = kDraftFeedDepth + 2;

// Stop thresholds matching the decode step feed.
inline constexpr uint64_t kDraftFeedMaxMisses = 4;
inline constexpr uint64_t kDraftFeedMissPercent = 3;
inline constexpr uint64_t kDraftFeedMissWindow = 64;

// Parses LITERT_NVIDIA_DISPATCH_DRAFT_CHAIN_DEPTH:
//   - unset or empty: kDraftFeedDepth (chain the entire learned round)
//   - "1":            1 (legacy single-step-ahead chain)
//   - "0":            0 (disable draft chaining)
//   - integer > kDraftFeedDepth: clamped to kDraftFeedDepth
//   - negative integer:          clamped to 0
//   - non-numeric:               kDraftFeedDepth
inline int ParseDraftChainDepth(const char* value) {
  if (value == nullptr || value[0] == '\0') {
    return kDraftFeedDepth;
  }
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0') {
    return kDraftFeedDepth;
  }
  if (errno == ERANGE) {
    return parsed > 0 ? kDraftFeedDepth : 0;
  }
  if (parsed <= 0) return 0;
  if (parsed > kDraftFeedDepth) return kDraftFeedDepth;
  return static_cast<int>(parsed);
}

// Describes the next drafted step to enqueue on the device stream.
struct DraftLaunchPlan {
  int slot_index = 0;
  int handoff_set = 0;
  // Index into the draft feed's device token array whose token feeds this step,
  // or -1 when this step feeds directly from the sampler's device_result (step
  // 1's argmax).
  int source_token_set = -1;
};

// CUDA-free bookkeeping for round-deep MTP draft chaining: slot ring,
// handoff/snapshot set ring, round-length learning, burst launch, per-step
// take, miss handling, and stop thresholds.
class DraftChainState {
 public:
  void Configure(int chain_depth) {
    Reset();
    if (chain_depth < 0) chain_depth = 0;
    if (chain_depth > kDraftFeedDepth) chain_depth = kDraftFeedDepth;
    chain_depth_ = chain_depth;
  }

  void Reset() {
    head_ = 0;
    in_flight_ = 0;
    round_steps_ = 0;
    last_round_ = 0;
    round_length_ = 0;
    tail_token_enqueued_ = true;
    next_handoff_ = 0;
    host_handoff_ = -1;
    host_has_device_token_ = false;
    speculated_ = 0;
    hits_ = 0;
    misses_ = 0;
    stopped_ = false;
    for (int i = 0; i < kDraftFeedDepth; ++i) {
      slot_handoffs_[i] = -1;
    }
  }

  int chain_depth() const { return chain_depth_; }
  int handoff_count() const { return chain_depth_ + 2; }
  int head() const { return head_; }
  int tail() const {
    if (in_flight_ <= 0 || chain_depth_ <= 0) return -1;
    return (head_ + in_flight_ - 1) % chain_depth_;
  }
  int in_flight() const { return in_flight_; }
  uint32_t round_steps() const { return round_steps_; }
  uint32_t last_round() const { return last_round_; }
  uint32_t round_length() const { return round_length_; }
  int host_handoff() const { return host_handoff_; }
  bool host_has_device_token() const { return host_has_device_token_; }
  bool tail_token_enqueued() const { return tail_token_enqueued_; }
  uint64_t speculated() const { return speculated_; }
  uint64_t hits() const { return hits_; }
  uint64_t misses() const { return misses_; }
  bool stopped() const { return stopped_; }

  void SetStopped() { stopped_ = true; }

  // Records a host-executed drafter invocation (CountDraftRound): a host write
  // to the position input starts a new round; two consecutive rounds of the
  // same length (>= 2) teach round_length_, while a different length unlearns
  // it until two matching rounds occur again.
  void OnHostStep(bool position_written) {
    if (!position_written) {
      ++round_steps_;
    } else {
      const uint32_t steps = round_steps_;
      if (steps != 0) {
        round_length_ = steps >= 2 && steps == last_round_ ? steps : 0;
        last_round_ = steps;
      }
      round_steps_ = 1;
    }
    host_has_device_token_ = false;
  }

  // Acquires a handoff/snapshot set for a host-run step (e.g. step 1) so its
  // logits snapshot is preserved when subsequent steps launch ahead.
  int AcquireHostHandoff() {
    const int set = next_handoff_;
    next_handoff_ = (set + 1) % handoff_count();
    host_handoff_ = set;
    host_has_device_token_ = false;
    return set;
  }

  // How many additional draft steps may be enqueued right now, respecting
  // learned round_length_, chain_depth_, and whether the current tail step
  // successfully enqueued its argmax.
  int StepsToLaunch() const {
    if (stopped_ || chain_depth_ <= 0 || round_length_ == 0) {
      return 0;
    }
    if (in_flight_ > 0 && !tail_token_enqueued_) {
      return 0;
    }
    const uint32_t covered = round_steps_ + static_cast<uint32_t>(in_flight_);
    if (covered >= round_length_) {
      return 0;
    }
    const int remaining = static_cast<int>(round_length_ - covered);
    const int free_slots = chain_depth_ - in_flight_;
    return std::min(remaining, free_slots);
  }

  bool CanLaunch() const { return StepsToLaunch() > 0; }

  // Computes indices for the next step to launch without mutating state.
  // Caller must ensure CanLaunch() is true.
  DraftLaunchPlan PrepareLaunch() const {
    DraftLaunchPlan plan;
    plan.slot_index = (head_ + in_flight_) % chain_depth_;
    plan.handoff_set = next_handoff_;
    if (in_flight_ > 0) {
      plan.source_token_set =
          slot_handoffs_[(head_ + in_flight_ - 1) % chain_depth_];
    } else if (host_has_device_token_ && host_handoff_ >= 0) {
      plan.source_token_set = host_handoff_;
    } else {
      plan.source_token_set = -1;
    }
    return plan;
  }

  // Commits a launched step after its kernels, snapshot, and event have been
  // enqueued on the stream.
  void CommitLaunch(const DraftLaunchPlan& plan, bool token_enqueued) {
    slot_handoffs_[plan.slot_index] = plan.handoff_set;
    next_handoff_ = (plan.handoff_set + 1) % handoff_count();
    ++in_flight_;
    ++speculated_;
    tail_token_enqueued_ = token_enqueued;
  }

  // Pops the oldest in-flight slot on a verified hit and returns its handoff /
  // snapshot set index.
  int OnTaken() {
    const int taken_slot = head_;
    const int taken_handoff = slot_handoffs_[taken_slot];
    slot_handoffs_[taken_slot] = -1;
    head_ = (head_ + 1) % chain_depth_;
    --in_flight_;
    if (in_flight_ == 0) {
      tail_token_enqueued_ = true;
    }
    host_handoff_ = taken_handoff;
    host_has_device_token_ = true;
    ++hits_;
    ++round_steps_;
    return taken_handoff;
  }

  // Drops every in-flight slot as a single miss, clears round_length_ so a
  // shorter round is relearned, and applies the stop thresholds. Returns true
  // if this miss caused the chain to stop.
  bool OnMiss() {
    for (int i = 0; i < kDraftFeedDepth; ++i) {
      slot_handoffs_[i] = -1;
    }
    head_ = 0;
    in_flight_ = 0;
    tail_token_enqueued_ = true;
    ++misses_;
    round_length_ = 0;
    const uint64_t steps = hits_ + misses_;
    if ((misses_ >= kDraftFeedMaxMisses && hits_ < misses_) ||
        (steps >= kDraftFeedMissWindow &&
         misses_ * 100 > steps * kDraftFeedMissPercent)) {
      stopped_ = true;
      return true;
    }
    return false;
  }

  // Drops all in-flight state and permanently stops chaining after a CUDA
  // launch failure.
  void OnLaunchError() {
    for (int i = 0; i < kDraftFeedDepth; ++i) {
      slot_handoffs_[i] = -1;
    }
    head_ = 0;
    in_flight_ = 0;
    tail_token_enqueued_ = true;
    stopped_ = true;
  }

 private:
  int chain_depth_ = kDraftFeedDepth;
  int head_ = 0;
  int in_flight_ = 0;
  uint32_t round_steps_ = 0;
  uint32_t last_round_ = 0;
  uint32_t round_length_ = 0;
  bool tail_token_enqueued_ = true;
  int next_handoff_ = 0;
  int host_handoff_ = -1;
  bool host_has_device_token_ = false;
  int slot_handoffs_[kDraftFeedDepth] = {-1, -1, -1, -1, -1, -1, -1};
  uint64_t speculated_ = 0;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  bool stopped_ = false;
};

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DRAFT_CHAIN_H_
