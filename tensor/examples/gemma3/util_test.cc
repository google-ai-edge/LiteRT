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

#include "tensor/examples/gemma3/util.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/time/time.h"  // from @com_google_absl

namespace litert::tensor::examples {
namespace {

using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::StartsWith;

void AddLaps(Timer& timer, int count) {
  for (int i = 0; i < count; ++i) {
    Timer::LapScope lap = timer.Lap();
  }
}

TEST(TimerTest, WindowStatsIsEmptyWithoutLaps) {
  const Timer timer("decode");
  EXPECT_THAT(timer.WindowStats(), IsEmpty());
}

TEST(TimerTest, WindowStatsIsEmptyWithoutCountPerLap) {
  Timer timer("decode");
  AddLaps(timer, 10);
  timer.SetCountPerLap(0);
  EXPECT_THAT(timer.WindowStats(), IsEmpty());
}

TEST(TimerTest, WindowStatsStopsAtTheLastLap) {
  Timer timer("decode");
  AddLaps(timer, 100);
  const std::string stats = timer.WindowStats();
  EXPECT_THAT(stats, StartsWith("decode[1..100]="));
  EXPECT_THAT(stats, Not(HasSubstr(" ")));
}

TEST(TimerTest, WindowStatsSplitsLapsInGrowingWindows) {
  Timer timer("decode");
  AddLaps(timer, 1500);
  const std::string stats = timer.WindowStats();
  EXPECT_THAT(stats, AllOf(StartsWith("decode[1..128]="),
                           HasSubstr(" decode[129..512]="),
                           HasSubstr(" decode[513..1024]="),
                           HasSubstr(" decode[1025..1500]=")));
  EXPECT_THAT(stats, Not(HasSubstr("[1501")));
}

TEST(TimerTest, WindowStatsAveragesEachWindowPerCount) {
  Timer timer("decode");
  for (int lap = 1; lap <= 513; ++lap) {
    timer.AddLap(absl::Milliseconds(lap <= 128 ? 2 : lap <= 512 ? 4 : 8));
  }
  timer.SetCountPerLap(2);
  EXPECT_EQ(timer.WindowStats(),
            "decode[1..128]=1 decode[129..512]=2 decode[513..513]=4");
}

TEST(TimerTest, StatsAndPerSecUseTheCountPerLap) {
  Timer timer("run");
  timer.AddLap(absl::Milliseconds(10));
  timer.AddLap(absl::Milliseconds(30));
  timer.SetCountPerLap(4);
  EXPECT_EQ(timer.Stats(), "run=5");
  EXPECT_EQ(timer.PerSec(), "run_per_sec=200");
}

TEST(TimerTest, TotalStatsIgnoresTheCountPerLap) {
  Timer timer("run");
  timer.AddLap(absl::Milliseconds(10));
  timer.AddLap(absl::Milliseconds(30));
  timer.SetCountPerLap(4);
  EXPECT_EQ(timer.TotalStats(), "run=40");
  timer.SetCountPerLap(0);
  EXPECT_EQ(timer.TotalStats(), "run=40");
}

TEST(PrefillTimingTest, StatsPrintsEachPhaseWithItsUnit) {
  PrefillTiming timing;
  timing.prefill.AddLap(absl::Milliseconds(20));
  timing.cpu_prep.AddLap(absl::Milliseconds(1));
  timing.uploads.AddLap(absl::Milliseconds(2));
  timing.run.AddLap(absl::Milliseconds(3));
  timing.readback.AddLap(absl::Milliseconds(4));
  timing.prefill.SetCountPerLap(10);
  EXPECT_EQ(timing.Stats(),
            "Prefill breakdown prefill_per_sec=500 <=> prefill=2 ms/tok, "
            "total=20 ms { cpu_prep=1, uploads=2, run=3, readback=4 } ms");
}

}  // namespace
}  // namespace litert::tensor::examples
