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

#include "litert/vendors/nvidia/dispatch/step_graph_mode.h"

#include <cstring>
#include <initializer_list>
#include <ostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {

// Lets a failed expectation name the mode.
void PrintTo(StepGraphMode mode, std::ostream* os) {
  switch (mode) {
    case StepGraphMode::kNone:
      *os << "kNone";
      return;
    case StepGraphMode::kCapture:
      *os << "kCapture";
      return;
    case StepGraphMode::kOwn:
      *os << "kOwn";
      return;
    case StepGraphMode::kOwnRelaxed:
      *os << "kOwnRelaxed";
      return;
  }
}

namespace {

// Values of LITERT_NVIDIA_DISPATCH_CUDA_GRAPH that name a graph, and the graph.
struct ExplicitCase {
  const char* value;
  StepGraphMode mode;
};
constexpr ExplicitCase kExplicitCases[] = {
    {"own", StepGraphMode::kOwn},
    {"own-relaxed", StepGraphMode::kOwnRelaxed},
    {"1", StepGraphMode::kCapture},
    {"0", StepGraphMode::kNone},
    // Not keywords: every value that is unknown gives TensorRT-RTX's capture.
    {"2", StepGraphMode::kCapture},
    {"true", StepGraphMode::kCapture},
    {"def", StepGraphMode::kCapture},
    {"capture", StepGraphMode::kCapture},
    {"OWN", StepGraphMode::kCapture},
    {"Own", StepGraphMode::kCapture},
    {" own", StepGraphMode::kCapture},
};

// Values that begin with "own" and are neither "own" nor "own-relaxed". The
// first is what `set LITERT_NVIDIA_DISPATCH_CUDA_GRAPH=own && ...` leaves in
// cmd.exe.
constexpr const char* kUnknownOwnValues[] = {
    "own ",  "own\r",       "own\n",        "own-",
    "owned", "own_relaxed", "own-relaxed ", "own-Relaxed",
};

std::string Show(const char* value) {
  return value == nullptr ? "(unset)" : "\"" + std::string(value) + "\"";
}

std::string Show(const StepGraphFacts& facts) {
  return std::string("own_by_default=") + (facts.own_by_default ? "1" : "0") +
         " graph_allowed=" + (facts.graph_allowed ? "1" : "0") +
         " layer_profiling=" + (facts.layer_profiling ? "1" : "0") +
         " shares_process_arena=" + (facts.shares_process_arena ? "1" : "0") +
         " slots_variable_set=" + (facts.slots_variable_set ? "1" : "0");
}

// The eight combinations of what the default depends on, with a graph allowed
// and no layer profiling.
std::vector<StepGraphFacts> DefaultFactCombinations() {
  std::vector<StepGraphFacts> combinations;
  for (const bool own_by_default : {false, true}) {
    for (const bool shares_process_arena : {false, true}) {
      for (const bool slots_variable_set : {false, true}) {
        StepGraphFacts facts;
        facts.own_by_default = own_by_default;
        facts.shares_process_arena = shares_process_arena;
        facts.slots_variable_set = slots_variable_set;
        combinations.push_back(facts);
      }
    }
  }
  return combinations;
}

// The decision as dispatch_api.cc made it with UseCudaGraph() and
// OwnCudaGraph(), before a context's own step graph could be the default.
StepGraphMode FormerMode(const char* value, bool graph_allowed,
                         bool layer_profiling) {
  bool use_cuda_graph = true;
  if (layer_profiling) {
    use_cuda_graph = false;
  } else if (value != nullptr && value[0] != '\0') {
    use_cuda_graph =
        std::strcmp(value, "0") != 0 && std::strncmp(value, "own", 3) != 0;
  }
  bool own_cuda_graph = false;
  bool relaxed = false;
  if (!layer_profiling && value != nullptr) {
    if (std::strcmp(value, "own") == 0) {
      own_cuda_graph = true;
    } else if (std::strcmp(value, "own-relaxed") == 0) {
      own_cuda_graph = true;
      relaxed = true;
    }
  }
  const bool own_graph = graph_allowed && own_cuda_graph;
  if (!(graph_allowed && (use_cuda_graph || own_graph))) {
    return StepGraphMode::kNone;
  }
  if (own_graph) {
    return relaxed ? StepGraphMode::kOwnRelaxed : StepGraphMode::kOwn;
  }
  return StepGraphMode::kCapture;
}

TEST(StepGraphModeTest, UnsetOrEmptyGivesOwnOnlyByDefaultAndWithoutAGuard) {
  struct DefaultCase {
    bool own_by_default;
    bool shares_process_arena;
    bool slots_variable_set;
    StepGraphMode mode;
  };
  const DefaultCase cases[] = {
      {false, false, false, StepGraphMode::kCapture},
      {false, false, true, StepGraphMode::kCapture},
      {false, true, false, StepGraphMode::kCapture},
      {false, true, true, StepGraphMode::kCapture},
      {true, false, false, StepGraphMode::kOwn},
      {true, false, true, StepGraphMode::kCapture},
      {true, true, false, StepGraphMode::kCapture},
      {true, true, true, StepGraphMode::kCapture},
  };
  for (const DefaultCase& c : cases) {
    StepGraphFacts facts;
    facts.own_by_default = c.own_by_default;
    facts.shares_process_arena = c.shares_process_arena;
    facts.slots_variable_set = c.slots_variable_set;
    SCOPED_TRACE(Show(facts));
    EXPECT_EQ(ResolveStepGraphMode(nullptr, facts), c.mode);
    EXPECT_EQ(ResolveStepGraphMode("", facts), c.mode);
  }
}

TEST(StepGraphModeTest, ASetValueDecidesWhateverTheDefaultAndTheGuards) {
  for (const StepGraphFacts& facts : DefaultFactCombinations()) {
    for (const ExplicitCase& c : kExplicitCases) {
      SCOPED_TRACE(Show(c.value) + " " + Show(facts));
      EXPECT_EQ(ResolveStepGraphMode(c.value, facts), c.mode);
    }
  }
}

TEST(StepGraphModeTest, AnUnknownOwnValueGivesNoGraph) {
  for (const char* value : kUnknownOwnValues) {
    EXPECT_TRUE(IsUnknownOwnStepGraphValue(value)) << Show(value);
    for (const StepGraphFacts& facts : DefaultFactCombinations()) {
      SCOPED_TRACE(Show(value) + " " + Show(facts));
      EXPECT_EQ(ResolveStepGraphMode(value, facts), StepGraphMode::kNone);
    }
  }
  for (const char* value : {"", "own", "own-relaxed", "0", "1", "OWN"}) {
    EXPECT_FALSE(IsUnknownOwnStepGraphValue(value)) << Show(value);
  }
  EXPECT_FALSE(IsUnknownOwnStepGraphValue(nullptr));
}

TEST(StepGraphModeTest, LayerProfilingOrAnEngineWithoutAGraphGivesNoGraph) {
  struct Gate {
    bool graph_allowed;
    bool layer_profiling;
  };
  const Gate gates[] = {{true, true}, {false, false}, {false, true}};
  const char* const values[] = {nullptr, "", "own", "own-relaxed", "1", "0"};
  for (const Gate& gate : gates) {
    for (StepGraphFacts facts : DefaultFactCombinations()) {
      facts.graph_allowed = gate.graph_allowed;
      facts.layer_profiling = gate.layer_profiling;
      for (const char* value : values) {
        SCOPED_TRACE(Show(value) + " " + Show(facts));
        EXPECT_EQ(ResolveStepGraphMode(value, facts), StepGraphMode::kNone);
      }
    }
  }
}

TEST(StepGraphModeTest, ASlotsVariableIsSetByEveryValueButTheEmptyOne) {
  EXPECT_FALSE(SlotsVariableSet(nullptr));
  EXPECT_FALSE(SlotsVariableSet(""));
  // "0" turns the slots off and still counts as set.
  for (const char* value : {"0", "1", "2", "8", "9", "abc", " "}) {
    EXPECT_TRUE(SlotsVariableSet(value)) << Show(value);
  }
}

TEST(StepGraphModeTest, OnlyTheDefaultDiffersFromTheFormerDecision) {
  std::vector<const char*> values = {nullptr, ""};
  for (const ExplicitCase& c : kExplicitCases) {
    values.push_back(c.value);
  }
  for (const char* value : kUnknownOwnValues) {
    values.push_back(value);
  }
  for (StepGraphFacts facts : DefaultFactCombinations()) {
    for (const bool graph_allowed : {false, true}) {
      for (const bool layer_profiling : {false, true}) {
        facts.graph_allowed = graph_allowed;
        facts.layer_profiling = layer_profiling;
        for (const char* value : values) {
          SCOPED_TRACE(Show(value) + " " + Show(facts));
          const bool unset_or_empty = value == nullptr || value[0] == '\0';
          if (facts.own_by_default && unset_or_empty && graph_allowed &&
              !layer_profiling && !facts.shares_process_arena &&
              !facts.slots_variable_set) {
            // The new default: the one input whose graph changes.
            EXPECT_EQ(FormerMode(value, graph_allowed, layer_profiling),
                      StepGraphMode::kCapture);
            EXPECT_EQ(ResolveStepGraphMode(value, facts), StepGraphMode::kOwn);
            continue;
          }
          EXPECT_EQ(ResolveStepGraphMode(value, facts),
                    FormerMode(value, graph_allowed, layer_profiling));
        }
      }
    }
  }
}

TEST(StepGraphModeTest, OwnStepGraphIsTheDefaultOfEveryPlatform) {
  EXPECT_TRUE(kOwnStepGraphByDefault);
  const StepGraphFacts facts;
  EXPECT_EQ(facts.own_by_default, kOwnStepGraphByDefault);
  EXPECT_TRUE(facts.graph_allowed);
  EXPECT_FALSE(facts.layer_profiling);
  EXPECT_FALSE(facts.shares_process_arena);
  EXPECT_FALSE(facts.slots_variable_set);
  EXPECT_EQ(ResolveStepGraphMode(nullptr, facts), StepGraphMode::kOwn);
}

}  // namespace
}  // namespace litert::nvidia
