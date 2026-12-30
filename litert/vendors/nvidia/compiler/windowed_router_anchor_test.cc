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

#include "litert/vendors/nvidia/compiler/windowed_router_anchor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// (layer, input slot).
using Edge = std::pair<int32_t, int32_t>;
// (tensor, its rewired edges).
using Site = std::pair<int32_t, std::vector<Edge>>;

// A plan as text: "t3:(4,0)(6,0);t7:(8,1)" or "none:<reason>".
std::string Describe(const RouterAnchorPlan& plan) {
  if (plan.sites.empty()) {
    return std::string("none:") +
           (plan.skip_reason != nullptr ? plan.skip_reason : "<null>");
  }
  std::string text;
  for (const RouterAnchorSite& site : plan.sites) {
    if (!text.empty()) text += ";";
    text += "t" + std::to_string(site.tensor) + ":";
    for (const RouterAnchorEdge& edge : site.edges) {
      text += "(" + std::to_string(edge.layer) + "," +
              std::to_string(edge.input) + ")";
    }
  }
  if (plan.skip_reason != nullptr) {
    text += std::string(" with reason ") + plan.skip_reason;
  }
  return text;
}

std::string Sites(const std::vector<Site>& sites) {
  RouterAnchorPlan plan;
  for (const Site& site : sites) {
    RouterAnchorSite planned;
    planned.tensor = site.first;
    for (const Edge& edge : site.second) {
      planned.edges.push_back({edge.first, edge.second});
    }
    plan.sites.push_back(std::move(planned));
  }
  return Describe(plan);
}

std::string Skipped(const char* reason) {
  return std::string("none:") + reason;
}

// Tensors in lower case and layers in upper case below, as ids.
struct TestGraph {
  RouterAnchorGraph graph;

  int32_t Tensor(bool is_output = false, bool anchorable = true) {
    graph.is_network_output.push_back(is_output ? 1 : 0);
    graph.anchorable.push_back(anchorable ? 1 : 0);
    return static_cast<int32_t>(graph.is_network_output.size()) - 1;
  }

  int32_t Layer(std::vector<int32_t> inputs, std::vector<int32_t> outputs) {
    graph.layers.push_back({std::move(inputs), std::move(outputs)});
    return static_cast<int32_t>(graph.layers.size()) - 1;
  }
};

// A router R:(logits, state)->(state_out, trace, weights) and its MoE
// M:(z, trace, weights)->out, with state_out and out network outputs.
struct Group {
  int32_t router = -1;
  int32_t moe = -1;
  int32_t state = -1;
  int32_t state_out = -1;
  int32_t trace = -1;
  int32_t weights = -1;
  int32_t out = -1;
};

constexpr int32_t kStateSlot = 1;

// `z` -1: no MoE layer. `state` -1: a network input of its own.
Group AddGroup(TestGraph& g, int32_t logits, int32_t z, int32_t state = -1) {
  Group group;
  group.state = state >= 0 ? state : g.Tensor();
  group.state_out = g.Tensor(/*is_output=*/true, /*anchorable=*/false);
  group.trace = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  group.weights = g.Tensor();
  group.router = g.Layer({logits, group.state},
                         {group.state_out, group.trace, group.weights});
  group.out = g.Tensor(/*is_output=*/true);
  if (z >= 0) {
    group.moe = g.Layer({z, group.trace, group.weights}, {group.out});
  }
  return group;
}

std::string PlanOf(const TestGraph& g, const std::vector<int32_t>& routers,
                   int32_t router, const std::vector<int32_t>& moes) {
  return Describe(
      PlanWindowedRouterAnchor(g.graph, routers, router, kStateSlot, moes));
}

std::string PlanOf(const TestGraph& g, const Group& group) {
  return PlanOf(g, {group.router}, group.router, {group.moe});
}

// ---------------------------------------------------------------------------
// The definitions of the planner written out naively, over sets and with
// fixpoints: what its single passes must agree with.

struct NaiveGraph {
  bool valid = true;
  int32_t num_layers = 0;
  int32_t num_tensors = 0;
  std::vector<int32_t> producer;
  std::vector<std::vector<Edge>> consumers;
  // Strict, per layer.
  std::vector<std::set<int32_t>> ancestors;
  std::vector<std::set<int32_t>> descendants;
  std::vector<bool> live;
  std::vector<bool> constant;

  explicit NaiveGraph(const RouterAnchorGraph& graph) {
    num_layers = static_cast<int32_t>(graph.layers.size());
    num_tensors = static_cast<int32_t>(graph.is_network_output.size());
    if (graph.anchorable.size() != graph.is_network_output.size()) {
      valid = false;
      return;
    }
    producer.assign(num_tensors, -1);
    consumers.assign(num_tensors, {});
    for (int32_t layer = 0; layer < num_layers; ++layer) {
      for (const int32_t tensor : graph.layers[layer].outputs) {
        if (tensor == -1) continue;
        if (tensor < 0 || tensor >= num_tensors || producer[tensor] != -1) {
          valid = false;
          return;
        }
        producer[tensor] = layer;
      }
      const auto& inputs = graph.layers[layer].inputs;
      for (int32_t slot = 0; slot < static_cast<int32_t>(inputs.size());
           ++slot) {
        if (inputs[slot] == -1) continue;
        if (inputs[slot] < 0 || inputs[slot] >= num_tensors) {
          valid = false;
          return;
        }
        consumers[inputs[slot]].push_back({layer, slot});
      }
    }
    std::vector<std::set<int32_t>> next(num_layers);
    for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
      if (producer[tensor] < 0) continue;
      for (const Edge& edge : consumers[tensor]) {
        next[producer[tensor]].insert(edge.first);
      }
    }
    descendants.assign(num_layers, {});
    ancestors.assign(num_layers, {});
    for (int32_t layer = 0; layer < num_layers; ++layer) {
      std::vector<int32_t> stack(next[layer].begin(), next[layer].end());
      while (!stack.empty()) {
        const int32_t reached = stack.back();
        stack.pop_back();
        if (!descendants[layer].insert(reached).second) continue;
        stack.insert(stack.end(), next[reached].begin(), next[reached].end());
      }
      if (descendants[layer].count(layer) != 0) {
        valid = false;  // On a cycle.
        return;
      }
    }
    for (int32_t layer = 0; layer < num_layers; ++layer) {
      for (const int32_t descendant : descendants[layer]) {
        ancestors[descendant].insert(layer);
      }
    }
    live.assign(num_layers, false);
    constant.assign(num_layers, false);
    for (bool changed = true; changed;) {
      changed = false;
      for (int32_t layer = 0; layer < num_layers; ++layer) {
        bool is_live = false;
        bool is_constant = true;
        for (const int32_t output : graph.layers[layer].outputs) {
          if (output < 0) continue;
          is_live = is_live || graph.is_network_output[output] != 0;
          for (const Edge& edge : consumers[output]) {
            is_live = is_live || live[edge.first];
          }
        }
        for (const int32_t input : graph.layers[layer].inputs) {
          if (input < 0) continue;
          is_constant =
              is_constant && producer[input] >= 0 && constant[producer[input]];
        }
        if (is_live != live[layer] || is_constant != constant[layer]) {
          live[layer] = is_live;
          constant[layer] = is_constant;
          changed = true;
        }
      }
    }
  }
};

// The sets a plan is made of, for the checks of what was rewired.
struct NaiveSets {
  std::set<int32_t> router_or_ancestor;
  std::set<int32_t> router_descendant;
  std::set<int32_t> moe_ancestor;
  std::set<int32_t> router_only;
  // With `lut_prefetch`: the ancestors of the live layers downstream of a live
  // MoE layer, and the sites tiers 1 and 2 plan, before tier 3.
  std::set<int32_t> join_ancestor;
  std::vector<Site> lower_tier_sites;
};

RouterAnchorPlan NaivePlan(const RouterAnchorGraph& graph,
                           const std::vector<int32_t>& router_layers,
                           int32_t router, int32_t state_slot,
                           const std::vector<int32_t>& moe_layers,
                           NaiveSets* sets = nullptr,
                           bool lut_prefetch = false) {
  RouterAnchorPlan plan;
  const NaiveGraph naive(graph);
  const auto is_layer = [&](int32_t layer) {
    return layer >= 0 && layer < naive.num_layers;
  };
  bool valid = naive.valid && is_layer(router);
  for (const int32_t layer : router_layers) valid = valid && is_layer(layer);
  for (const int32_t layer : moe_layers) valid = valid && is_layer(layer);
  if (!valid) {
    plan.skip_reason = "invalid_graph";
    return plan;
  }
  NaiveSets local;
  NaiveSets& s = sets != nullptr ? *sets : local;
  s = NaiveSets();
  s.router_or_ancestor = naive.ancestors[router];
  s.router_or_ancestor.insert(router);
  s.router_descendant = naive.descendants[router];
  // Every MoE layer downstream of the router, and of them the live ones.
  int live_moes = 0;
  for (const int32_t moe : moe_layers) {
    if (s.router_descendant.count(moe) == 0) {
      plan.skip_reason = "no_moe";
      return plan;
    }
    if (!naive.live[moe]) continue;
    ++live_moes;
    s.moe_ancestor.insert(naive.ancestors[moe].begin(),
                          naive.ancestors[moe].end());
  }
  if (live_moes == 0) {
    plan.skip_reason = "no_moe";
    return plan;
  }
  const std::set<int32_t> routers(router_layers.begin(), router_layers.end());
  // With `lut_prefetch`, inputs 1 and 2 of an MoE layer are routing uses: they
  // count as router-only consumers.
  std::set<int32_t> streams;
  if (lut_prefetch) streams.insert(moe_layers.begin(), moe_layers.end());
  s.router_only = routers;
  for (bool changed = true; changed;) {
    changed = false;
    for (int32_t layer = 0; layer < naive.num_layers; ++layer) {
      if (s.router_only.count(layer) != 0 || !naive.live[layer]) continue;
      int live_consumers = 0;
      int router_only_consumers = 0;
      for (const int32_t output : graph.layers[layer].outputs) {
        if (output < 0) continue;
        for (const Edge& edge : naive.consumers[output]) {
          if (!naive.live[edge.first]) continue;
          ++live_consumers;
          const bool route = streams.count(edge.first) != 0 &&
                             (edge.second == 1 || edge.second == 2);
          router_only_consumers +=
              route ? 1 : static_cast<int>(s.router_only.count(edge.first));
        }
      }
      if (live_consumers > 0 && live_consumers == router_only_consumers) {
        s.router_only.insert(layer);
        changed = true;
      }
    }
  }
  const auto trunk = [&](int32_t tensor) {
    std::vector<Edge> edges;
    for (const Edge& edge : naive.consumers[tensor]) {
      if (naive.live[edge.first] && s.moe_ancestor.count(edge.first) != 0 &&
          s.router_or_ancestor.count(edge.first) == 0 &&
          s.router_only.count(edge.first) == 0) {
        edges.push_back(edge);
      }
    }
    return edges;
  };
  const auto eligible = [&](int32_t tensor) {
    std::vector<Edge> edges;
    for (const Edge& edge : trunk(tensor)) {
      if (s.router_descendant.count(edge.first) == 0) edges.push_back(edge);
    }
    std::sort(edges.begin(), edges.end());
    return edges;
  };
  std::set<int32_t> chain = {router};
  for (bool changed = true; changed;) {
    changed = false;
    for (const int32_t layer : std::set<int32_t>(chain)) {
      for (const int32_t input : graph.layers[layer].inputs) {
        if (input < 0) continue;
        const int32_t producer = naive.producer[input];
        if (producer >= 0 && s.router_only.count(producer) != 0 &&
            routers.count(producer) == 0 && chain.insert(producer).second) {
          changed = true;
        }
      }
    }
  }
  std::set<int32_t> sources;
  for (const int32_t layer : chain) {
    const auto& inputs = graph.layers[layer].inputs;
    for (int32_t slot = 0; slot < static_cast<int32_t>(inputs.size()); ++slot) {
      const int32_t input = inputs[slot];
      if (input < 0 || (layer == router && slot == state_slot)) continue;
      const int32_t producer = naive.producer[input];
      if (producer >= 0 &&
          (chain.count(producer) != 0 || routers.count(producer) != 0 ||
           naive.constant[producer])) {
        continue;
      }
      sources.insert(input);
    }
  }
  const auto add_sites = [&](const std::set<int32_t>& candidates) {
    for (const int32_t tensor : candidates) {
      if (!graph.anchorable[tensor]) continue;
      const std::vector<Edge> edges = eligible(tensor);
      if (edges.empty()) continue;
      RouterAnchorSite site;
      site.tensor = tensor;
      for (const Edge& edge : edges) {
        site.edges.push_back({edge.first, edge.second});
      }
      plan.sites.push_back(std::move(site));
    }
  };
  add_sites(sources);
  std::set<int32_t> fork_outputs;
  bool trunk_reads_a_source = false;
  for (const int32_t tensor : sources) {
    trunk_reads_a_source = trunk_reads_a_source || !trunk(tensor).empty();
  }
  if (!trunk_reads_a_source) {
    for (const int32_t tensor : sources) {
      if (naive.producer[tensor] < 0) continue;
      for (const int32_t output :
           graph.layers[naive.producer[tensor]].outputs) {
        if (output >= 0 && sources.count(output) == 0) {
          fork_outputs.insert(output);
        }
      }
    }
    add_sites(fork_outputs);
  }
  if (lut_prefetch) {
    for (const RouterAnchorSite& site : plan.sites) {
      std::vector<Edge> edges;
      for (const RouterAnchorEdge& edge : site.edges) {
        edges.push_back({edge.layer, edge.input});
      }
      s.lower_tier_sites.push_back({site.tensor, std::move(edges)});
    }
    // Tier 3. The layers that join the live MoE layers, and their ancestors.
    for (const int32_t moe : moe_layers) {
      if (!naive.live[moe]) continue;
      for (const int32_t join : naive.descendants[moe]) {
        if (!naive.live[join]) continue;
        s.join_ancestor.insert(naive.ancestors[join].begin(),
                               naive.ancestors[join].end());
      }
    }
    const auto bypass = [&](int32_t tensor) {
      std::vector<Edge> edges;
      for (const Edge& edge : naive.consumers[tensor]) {
        if (naive.live[edge.first] &&
            s.router_or_ancestor.count(edge.first) == 0 &&
            s.router_descendant.count(edge.first) == 0 &&
            s.router_only.count(edge.first) == 0 &&
            (s.moe_ancestor.count(edge.first) != 0 ||
             s.join_ancestor.count(edge.first) != 0)) {
          edges.push_back(edge);
        }
      }
      std::sort(edges.begin(), edges.end());
      return edges;
    };
    // The sources with the stem: what the producers of the sources read,
    // without the outputs of routers and of constants.
    std::set<int32_t> candidates = sources;
    for (const int32_t tensor : sources) {
      if (naive.producer[tensor] < 0) continue;
      for (const int32_t input : graph.layers[naive.producer[tensor]].inputs) {
        if (input < 0) continue;
        const int32_t producer = naive.producer[input];
        if (producer >= 0 &&
            (routers.count(producer) != 0 || naive.constant[producer])) {
          continue;
        }
        candidates.insert(input);
      }
    }
    // A candidate with bypass edges is a site with them, in place of the site
    // a lower tier has on it.
    std::map<int32_t, std::vector<Edge>> planned(s.lower_tier_sites.begin(),
                                                 s.lower_tier_sites.end());
    for (const int32_t tensor : candidates) {
      if (!graph.anchorable[tensor]) continue;
      std::vector<Edge> edges = bypass(tensor);
      if (!edges.empty()) planned[tensor] = std::move(edges);
    }
    plan.sites.clear();
    for (const auto& [tensor, edges] : planned) {
      RouterAnchorSite site;
      site.tensor = tensor;
      for (const Edge& edge : edges) {
        site.edges.push_back({edge.first, edge.second});
      }
      plan.sites.push_back(std::move(site));
    }
  }
  if (!plan.sites.empty()) return plan;
  if (sources.empty()) {
    plan.skip_reason = "no_source";
    return plan;
  }
  std::set<int32_t> considered = sources;
  considered.insert(fork_outputs.begin(), fork_outputs.end());
  for (const int32_t tensor : considered) {
    if (!graph.anchorable[tensor] && !trunk(tensor).empty()) {
      plan.skip_reason = "source_not_anchorable";
      return plan;
    }
  }
  plan.skip_reason = "no_trunk_consumer";
  return plan;
}

bool IsAcyclic(const RouterAnchorGraph& graph) {
  return NaiveGraph(graph).valid;
}

bool IsAncestor(const RouterAnchorGraph& graph, int32_t ancestor,
                int32_t layer) {
  const NaiveGraph naive(graph);
  return naive.valid && naive.ancestors[layer].count(ancestor) != 0;
}

// Plans with the planner, checks it against the naive definitions, and
// returns the plan.
RouterAnchorPlan CheckedPlan(const RouterAnchorGraph& graph,
                             const std::vector<int32_t>& routers,
                             int32_t router, const std::vector<int32_t>& moes) {
  RouterAnchorPlan plan =
      PlanWindowedRouterAnchor(graph, routers, router, kStateSlot, moes);
  EXPECT_EQ(Describe(plan),
            Describe(NaivePlan(graph, routers, router, kStateSlot, moes)));
  EXPECT_EQ(plan.sites.empty(), plan.skip_reason != nullptr);
  return plan;
}

// ---------------------------------------------------------------------------
// The switch and the per-router conditions.

TEST(WindowedRouterAnchorTest, SwitchIsOnUnlessExactlyZero) {
  EXPECT_STREQ(kWindowedRouterAsapAnchorVariable,
               "LITERT_NVIDIA_WINDOWED_ROUTER_ASAP_ANCHOR");
  EXPECT_TRUE(WindowedRouterAsapAnchorEnabled(nullptr));
  for (const char* value :
       {"", "1", "00", "false", " 0", "0 ", "-1", "yes", "off", "0x0"}) {
    EXPECT_TRUE(WindowedRouterAsapAnchorEnabled(value)) << "'" << value << "'";
  }
  EXPECT_FALSE(WindowedRouterAsapAnchorEnabled("0"));
}

// The route values and indices feed the stream as well as the prefetch.
// They are router inputs, not part of the trunk the prefetch should overlap.
struct PrefetchGraph {
  TestGraph g;
  int source = g.Tensor();
  int weights = g.Tensor();
  int ids = g.Tensor(false, false);
  int token = g.Tensor(false, false);
  int plan = g.Tensor(false, false);
  int mixed = g.Tensor();
  int out = g.Tensor(true);
  int route = g.Layer({source}, {weights, ids});
  int prefetch = g.Layer({ids, token}, {plan});
  int mixer = g.Layer({source}, {mixed});
  int stream = g.Layer({mixed, ids, weights, plan}, {out});

  RouterAnchorPlan Plan() const {
    return PlanWindowedRouterAnchor(g.graph, {prefetch}, prefetch,
                                    /*router_state_input=*/1, {stream},
                                    /*lut_prefetch=*/true);
  }
};

TEST(WindowedRouterAnchorTest, PrefetchOfUpToEightRowsIsAnchored) {
  for (int rows = 1; rows <= 8; ++rows) {
    EXPECT_EQ(WindowedRouterAnchorSkipReason(true, true, 1, rows, true), nullptr)
        << rows;
  }
  EXPECT_STREQ(WindowedRouterAnchorSkipReason(true, true, 1, 9, true), "rows");
  EXPECT_STREQ(WindowedRouterAnchorSkipReason(true, true, 1, 0, true), "rows");
  EXPECT_STREQ(WindowedRouterAnchorSkipReason(false, true, 1, 1, true),
               "disabled");
}

TEST(WindowedRouterAnchorTest, RouterBeforeTheMixerAnchorsTheMixerInput) {
  PrefetchGraph p;
  const auto plan = p.Plan();
  EXPECT_EQ(Describe(plan), Sites({{p.source, {{p.mixer, 0}}}}));
  ApplyWindowedRouterAnchor(&p.g.graph, plan, p.plan);
  EXPECT_TRUE(IsAncestor(p.g.graph, p.prefetch, p.mixer));
  EXPECT_FALSE(IsAncestor(p.g.graph, p.prefetch, p.route));
  EXPECT_TRUE(IsAcyclic(p.g.graph));
}

TEST(WindowedRouterAnchorTest, AdjacentRouterHasNoSite) {
  PrefetchGraph p;
  // A previous layer's stream supplies the cache token alongside its output;
  // the token must not act as a Tier-2 fork source when the router is adjacent.
  const int prev_in = p.g.Tensor();
  const int prev_out = p.g.Tensor();
  p.g.Layer({prev_in}, {prev_out, p.token});
  const int joined = p.g.Tensor();
  p.g.Layer({prev_out, p.mixed}, {joined});
  p.g.graph.layers[p.route].inputs[0] = joined;
  p.g.graph.layers[p.stream].inputs[0] = joined;
  EXPECT_EQ(Describe(p.Plan()), Skipped("no_trunk_consumer"));
}

TEST(WindowedRouterAnchorTest, SkipReasonsInOrder) {
  struct Row {
    bool enabled;
    bool paired;
    int num_moes;
    int32_t rows;
    const char* want;
  };
  const Row kRows[] = {
      {false, false, 0, 1, "disabled"}, {false, false, 0, 2, "disabled"},
      {false, false, 1, 1, "disabled"}, {false, false, 1, 2, "disabled"},
      {false, true, 0, 1, "disabled"},  {false, true, 0, 2, "disabled"},
      {false, true, 1, 1, "disabled"},  {false, true, 1, 2, "disabled"},
      {true, false, 0, 1, "unpaired"},  {true, false, 0, 2, "unpaired"},
      {true, false, 1, 1, "unpaired"},  {true, false, 1, 2, "unpaired"},
      {true, true, 0, 1, "unpaired"},   {true, true, 0, 2, "unpaired"},
      {true, true, 1, 1, nullptr},      {true, true, 1, 2, "rows"},
      {true, true, 2, 1, nullptr},      {true, true, 1, 0, "rows"},
      {true, true, 1, 8, "rows"},
  };
  for (const Row& row : kRows) {
    EXPECT_STREQ(WindowedRouterAnchorSkipReason(row.enabled, row.paired,
                                                row.num_moes, row.rows),
                 row.want)
        << row.enabled << row.paired << row.num_moes << row.rows;
  }
}

// ---------------------------------------------------------------------------
// The named graphs.

// A:x0->xp; G:xp->lg; R; T1:xp->t1; T2:t1->t2; M(t2).
struct Canonical {
  TestGraph g;
  int32_t x0, xp, lg, t1, t2;
  int32_t A, G, T1, T2;
  Group group;

  explicit Canonical(bool exposed_logits = false) {
    x0 = g.Tensor();
    xp = g.Tensor();
    A = g.Layer({x0}, {xp});
    lg = g.Tensor(/*is_output=*/exposed_logits);
    G = g.Layer({xp}, {lg});
    t1 = g.Tensor();
    T1 = g.Layer({xp}, {t1});
    t2 = g.Tensor();
    T2 = g.Layer({t1}, {t2});
    group = AddGroup(g, lg, t2);
  }
};

TEST(WindowedRouterAnchorTest, CanonicalAnchorsTheForkOnItsTrunkEdge) {
  Canonical c;
  EXPECT_EQ(PlanOf(c.g, c.group), Sites({{c.xp, {{c.T1, 0}}}}));
  const RouterAnchorPlan plan =
      CheckedPlan(c.g.graph, {c.group.router}, c.group.router, {c.group.moe});
  EXPECT_FALSE(IsAncestor(c.g.graph, c.group.router, c.T1));
  ApplyWindowedRouterAnchor(&c.g.graph, plan, c.group.trace);
  EXPECT_TRUE(IsAcyclic(c.g.graph));
  // Every trunk layer now runs after the router; the projection does not.
  EXPECT_TRUE(IsAncestor(c.g.graph, c.group.router, c.T1));
  EXPECT_TRUE(IsAncestor(c.g.graph, c.group.router, c.T2));
  EXPECT_FALSE(IsAncestor(c.g.graph, c.group.router, c.G));
  EXPECT_FALSE(IsAncestor(c.g.graph, c.group.router, c.A));
}

TEST(WindowedRouterAnchorTest, ApplyAddsOneLayerPerSite) {
  Canonical c;
  const size_t layers = c.g.graph.layers.size();
  const size_t tensors = c.g.graph.is_network_output.size();
  const RouterAnchorPlan plan =
      CheckedPlan(c.g.graph, {c.group.router}, c.group.router, {c.group.moe});
  ApplyWindowedRouterAnchor(&c.g.graph, plan, c.group.trace);
  ASSERT_EQ(c.g.graph.layers.size(), layers + 1);
  ASSERT_EQ(c.g.graph.is_network_output.size(), tensors + 1);
  ASSERT_EQ(c.g.graph.anchorable.size(), tensors + 1);
  const int32_t anchored = static_cast<int32_t>(tensors);
  EXPECT_EQ(c.g.graph.layers.back().inputs,
            (std::vector<int32_t>{c.xp, c.group.trace}));
  EXPECT_EQ(c.g.graph.layers.back().outputs, (std::vector<int32_t>{anchored}));
  EXPECT_EQ(c.g.graph.is_network_output[anchored], 0);
  EXPECT_EQ(c.g.graph.anchorable[anchored], c.g.graph.anchorable[c.xp]);
  EXPECT_EQ(c.g.graph.layers[c.T1].inputs, (std::vector<int32_t>{anchored}));
  // The projection keeps reading the fork itself.
  EXPECT_EQ(c.g.graph.layers[c.G].inputs, (std::vector<int32_t>{c.xp}));
}

TEST(WindowedRouterAnchorTest, ResidualAnchorsEveryTrunkEdgeOfTheFork) {
  // G:xp->lg; R; N:xp->n; AT:n->a; ADD:(xp,a)->x1; M(x1).
  TestGraph g;
  const int32_t xp = g.Tensor();
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t n = g.Tensor();
  const int32_t N = g.Layer({xp}, {n});
  const int32_t a = g.Tensor();
  g.Layer({n}, {a});
  const int32_t x1 = g.Tensor();
  const int32_t ADD = g.Layer({xp, a}, {x1});
  const Group group = AddGroup(g, lg, x1);
  EXPECT_EQ(PlanOf(g, group), Sites({{xp, {{N, 0}, {ADD, 0}}}}));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, ResidualOnASecondSlotKeepsItsSlot) {
  // As above with the fork in ADD's second slot: ADD:(a,xp)->x1.
  TestGraph g;
  const int32_t xp = g.Tensor();
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t n = g.Tensor();
  const int32_t N = g.Layer({xp}, {n});
  const int32_t a = g.Tensor();
  g.Layer({n}, {a});
  const int32_t x1 = g.Tensor();
  const int32_t ADD = g.Layer({a, xp}, {x1});
  const Group group = AddGroup(g, lg, x1);
  EXPECT_EQ(PlanOf(g, group), Sites({{xp, {{N, 0}, {ADD, 1}}}}));
}

TEST(WindowedRouterAnchorTest, GroupedProjectionAnchorsTheGroupsOutput) {
  // The router projection and a trunk projection in one layer GG, an
  // ancestor of the router that an anchor on its input would put on a cycle:
  // GG:xp->f; SR:f->lg; ST:f->t1; R; T2:t1->t2; M(t2).
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({x0}, {xp});
  const int32_t f = g.Tensor();
  const int32_t GG = g.Layer({xp}, {f});
  const int32_t lg = g.Tensor();
  const int32_t SR = g.Layer({f}, {lg});
  const int32_t t1 = g.Tensor();
  const int32_t ST = g.Layer({f}, {t1});
  const int32_t t2 = g.Tensor();
  g.Layer({t1}, {t2});
  const Group group = AddGroup(g, lg, t2);
  EXPECT_EQ(PlanOf(g, group), Sites({{f, {{ST, 0}}}}));
  const RouterAnchorPlan plan =
      CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  ApplyWindowedRouterAnchor(&g.graph, plan, group.trace);
  EXPECT_TRUE(IsAcyclic(g.graph));
  EXPECT_EQ(g.graph.layers[GG].inputs, (std::vector<int32_t>{xp}));
  EXPECT_EQ(g.graph.layers[SR].inputs, (std::vector<int32_t>{f}));
  EXPECT_TRUE(IsAncestor(g.graph, group.router, ST));
}

TEST(WindowedRouterAnchorTest, MultiOutputForkAnchorsTheSiblingOutput) {
  // The logits are one output of a layer whose other output the trunk reads:
  // GG:xp->(lg,t1); R; T2:t1->t2; M(t2). No source has a trunk consumer.
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({x0}, {xp});
  const int32_t lg = g.Tensor();
  const int32_t t1 = g.Tensor();
  const int32_t GG = g.Layer({xp}, {lg, t1});
  const int32_t t2 = g.Tensor();
  const int32_t T2 = g.Layer({t1}, {t2});
  const Group group = AddGroup(g, lg, t2);
  EXPECT_EQ(PlanOf(g, group), Sites({{t1, {{T2, 0}}}}));
  const RouterAnchorPlan plan =
      CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  ApplyWindowedRouterAnchor(&g.graph, plan, group.trace);
  EXPECT_TRUE(IsAcyclic(g.graph));
  EXPECT_EQ(g.graph.layers[GG].inputs, (std::vector<int32_t>{xp}));
  EXPECT_EQ(PlanOf(g, group), Skipped("no_trunk_consumer"));
}

TEST(WindowedRouterAnchorTest, MultiOutputForkWithAProtectedSibling) {
  TestGraph g;
  const int32_t xp = g.Tensor();
  const int32_t lg = g.Tensor();
  const int32_t t1 = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  g.Layer({xp}, {lg, t1});
  const int32_t t2 = g.Tensor();
  g.Layer({t1}, {t2});
  const Group group = AddGroup(g, lg, t2);
  EXPECT_EQ(PlanOf(g, group), Skipped("source_not_anchorable"));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, NetworkInputSource) {
  // The first group of a partition: IN x; G:x->lg; R; T1:x->t1; M(t1).
  TestGraph g;
  const int32_t x = g.Tensor();
  const int32_t lg = g.Tensor();
  g.Layer({x}, {lg});
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({x}, {t1});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Sites({{x, {{T1, 0}}}}));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, LogitsFedAsNetworkInputsAreNotAnchored) {
  // IN lg; IN z; R; T1:z->t1; M(t1): the trunk reads no source of the router.
  TestGraph g;
  const int32_t lg = g.Tensor();
  const int32_t z = g.Tensor();
  const int32_t t1 = g.Tensor();
  g.Layer({z}, {t1});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Skipped("no_trunk_consumer"));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, AdjacentRouterIsNotAnchored) {
  // G:xp->lg; R; M(xp): no trunk layer between the fork and the MoE.
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({x0}, {xp});
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const Group group = AddGroup(g, lg, xp);
  EXPECT_EQ(PlanOf(g, group), Skipped("no_trunk_consumer"));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, OneTrunkLayerIsEnough) {
  // G:xp->lg; R; T1:xp->t1; M(t1).
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({x0}, {xp});
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({xp}, {t1});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Sites({{xp, {{T1, 0}}}}));
}

TEST(WindowedRouterAnchorTest, NoMoeDownstreamOfTheRouter) {
  TestGraph g;
  const int32_t xp = g.Tensor();
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t t1 = g.Tensor(/*is_output=*/true);
  const int32_t T1 = g.Layer({xp}, {t1});
  const Group group = AddGroup(g, lg, /*z=*/-1);
  // Unpaired: no MoE layer at all.
  EXPECT_EQ(PlanOf(g, {group.router}, group.router, {}), Skipped("no_moe"));
  // A layer given as the MoE that is not downstream of the router.
  EXPECT_EQ(PlanOf(g, {group.router}, group.router, {T1}), Skipped("no_moe"));
  // The router given as its own MoE: descendants are strict.
  EXPECT_EQ(PlanOf(g, {group.router}, group.router, {group.router}),
            Skipped("no_moe"));
  CheckedPlan(g.graph, {group.router}, group.router, {T1});
}

TEST(WindowedRouterAnchorTest, MoeListWithALayerThatIsNotDownstream) {
  // The canonical graph plans for its MoE layer, and for nothing once the
  // list also holds a layer that is not downstream of the router: the trunk
  // layer T1, or a side layer S of the fork.
  Canonical c;
  const int32_t side = c.g.Tensor(/*is_output=*/true);
  const int32_t S = c.g.Layer({c.xp}, {side});
  const std::vector<int32_t> routers = {c.group.router};
  EXPECT_EQ(PlanOf(c.g, routers, c.group.router, {c.group.moe}),
            Sites({{c.xp, {{c.T1, 0}}}}));
  EXPECT_EQ(PlanOf(c.g, routers, c.group.router, {c.group.moe, c.T1}),
            Skipped("no_moe"));
  EXPECT_EQ(PlanOf(c.g, routers, c.group.router, {S, c.group.moe}),
            Skipped("no_moe"));
  EXPECT_EQ(PlanOf(c.g, routers, c.group.router, {S}), Skipped("no_moe"));
  CheckedPlan(c.g.graph, routers, c.group.router, {c.group.moe, S});
}

TEST(WindowedRouterAnchorTest, DeadMoeLayersAreNotPlannedFor) {
  // G:xp->lg; R; T1:xp->t1; M(t1) with nothing reading M's output, and
  // T1's output kept live as a network output.
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({x0}, {xp});
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t t1 = g.Tensor(/*is_output=*/true);
  const int32_t T1 = g.Layer({xp}, {t1});
  Group group = AddGroup(g, lg, t1);
  g.graph.is_network_output[group.out] = 0;
  const std::vector<int32_t> routers = {group.router};
  EXPECT_EQ(PlanOf(g, routers, group.router, {group.moe}), Skipped("no_moe"));
  CheckedPlan(g.graph, routers, group.router, {group.moe});
  // Beside a live MoE layer that reads the same trace, the dead one is not
  // counted: T2:xp->t2; M2(t2), live.
  const int32_t t2 = g.Tensor();
  const int32_t T2 = g.Layer({xp}, {t2});
  const int32_t out2 = g.Tensor(/*is_output=*/true);
  const int32_t M2 = g.Layer({t2, group.trace, group.weights}, {out2});
  EXPECT_EQ(PlanOf(g, routers, group.router, {group.moe, M2}),
            Sites({{xp, {{T2, 0}}}}));
  CheckedPlan(g.graph, routers, group.router, {group.moe, M2});
  // T1 is on the way to the dead MoE layer only.
  EXPECT_FALSE(IsAncestor(g.graph, T1, M2));
}

TEST(WindowedRouterAnchorTest, DeadRouterIsNotMadeLive) {
  // A router nothing live reads, with a second logits input from a branch
  // that is dead with it: G1:x->lg1; H:h->lg2; R:(lg1,st,lg2)->tr;
  // TP:lg2->tp; T1:x->t1; M:(tp,t1,tr)->dead, tp and t1 network outputs. An
  // anchor would make the router live, and its chain would then reach x.
  TestGraph g;
  const int32_t x = g.Tensor();
  const int32_t h = g.Tensor();
  const int32_t st = g.Tensor();
  const int32_t lg1 = g.Tensor();
  g.Layer({x}, {lg1});
  const int32_t lg2 = g.Tensor();
  g.Layer({h}, {lg2});
  const int32_t tr = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  const int32_t R = g.Layer({lg1, st, lg2}, {tr});
  const int32_t tp = g.Tensor(/*is_output=*/true);
  g.Layer({lg2}, {tp});
  const int32_t t1 = g.Tensor(/*is_output=*/true);
  g.Layer({x}, {t1});
  const int32_t dead = g.Tensor();
  const int32_t M = g.Layer({tp, t1, tr}, {dead});
  EXPECT_EQ(PlanOf(g, {R}, R, {M}), Skipped("no_moe"));
  CheckedPlan(g.graph, {R}, R, {M});
}

TEST(WindowedRouterAnchorTest, MoeUpstreamOfTheRouter) {
  // U:x->u; G:u->lg; R, with U given as the MoE.
  TestGraph g;
  const int32_t x = g.Tensor();
  const int32_t u = g.Tensor();
  const int32_t U = g.Layer({x}, {u});
  const int32_t lg = g.Tensor();
  g.Layer({u}, {lg});
  const int32_t t1 = g.Tensor(/*is_output=*/true);
  g.Layer({u}, {t1});
  const Group group = AddGroup(g, lg, /*z=*/-1);
  EXPECT_EQ(PlanOf(g, {group.router}, group.router, {U}), Skipped("no_moe"));
}

TEST(WindowedRouterAnchorTest, CycleTrapLeavesTheRoutersAncestorAlone) {
  // F:xp->y; G:(xp,y)->lg; R; T1:y->t1; M(t1). F reads the source xp and is
  // an ancestor of the router: rewiring it to the router's output is a cycle.
  TestGraph g;
  const int32_t xp = g.Tensor();
  const int32_t y = g.Tensor();
  const int32_t F = g.Layer({xp}, {y});
  const int32_t lg = g.Tensor();
  const int32_t G = g.Layer({xp, y}, {lg});
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({y}, {t1});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Sites({{y, {{T1, 0}}}}));
  const RouterAnchorPlan plan =
      CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  ApplyWindowedRouterAnchor(&g.graph, plan, group.trace);
  EXPECT_TRUE(IsAcyclic(g.graph));
  EXPECT_EQ(g.graph.layers[F].inputs, (std::vector<int32_t>{xp}));
  EXPECT_EQ(g.graph.layers[G].inputs, (std::vector<int32_t>{xp, y}));
  EXPECT_TRUE(IsAncestor(g.graph, group.router, T1));
}

TEST(WindowedRouterAnchorTest, ConsumerOffThePathToTheMoeIsNotRewired) {
  // xp feeds the projection, the trunk layer T1 and a side layer S whose
  // output is a network output the MoE does not read.
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({x0}, {xp});
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({xp}, {t1});
  const int32_t side = g.Tensor(/*is_output=*/true);
  const int32_t S = g.Layer({xp}, {side});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Sites({{xp, {{T1, 0}}}}));
  const RouterAnchorPlan plan =
      CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  ApplyWindowedRouterAnchor(&g.graph, plan, group.trace);
  EXPECT_EQ(g.graph.layers[S].inputs, (std::vector<int32_t>{xp}));
  EXPECT_FALSE(IsAncestor(g.graph, group.router, S));
}

TEST(WindowedRouterAnchorTest, TwoRoutersWithDistinctSources) {
  // Two groups in a chain: the second forks from the first MoE's output.
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t l1 = g.Tensor();
  g.Layer({x0}, {l1});
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({x0}, {t1});
  const Group first = AddGroup(g, l1, t1);
  g.graph.is_network_output[first.out] = 0;
  const int32_t l2 = g.Tensor();
  g.Layer({first.out}, {l2});
  const int32_t t2 = g.Tensor();
  const int32_t T2 = g.Layer({first.out}, {t2});
  const Group second = AddGroup(g, l2, t2);
  const std::vector<int32_t> routers = {first.router, second.router};

  const RouterAnchorPlan plan1 =
      CheckedPlan(g.graph, routers, first.router, {first.moe});
  EXPECT_EQ(Describe(plan1), Sites({{x0, {{T1, 0}}}}));
  ApplyWindowedRouterAnchor(&g.graph, plan1, first.trace);
  const RouterAnchorPlan plan2 =
      CheckedPlan(g.graph, routers, second.router, {second.moe});
  EXPECT_EQ(Describe(plan2), Sites({{first.out, {{T2, 0}}}}));
  ApplyWindowedRouterAnchor(&g.graph, plan2, second.trace);

  EXPECT_TRUE(IsAcyclic(g.graph));
  EXPECT_TRUE(IsAncestor(g.graph, first.router, T1));
  EXPECT_TRUE(IsAncestor(g.graph, second.router, T2));
  EXPECT_FALSE(IsAncestor(g.graph, second.router, T1));
  // Neither is planned twice.
  EXPECT_EQ(PlanOf(g, routers, first.router, {first.moe}),
            Skipped("no_trunk_consumer"));
  EXPECT_EQ(PlanOf(g, routers, second.router, {second.moe}),
            Skipped("no_trunk_consumer"));
}

// G1:x->l1; G2:x->l2; R1; R2; T1:x->t1; M1(t1); T2:out1->t2; M2(t2): both
// routers fork from x. With `shared_norm`, through one router-only layer
// N:x->n that both projections read.
struct SharedSource {
  TestGraph g;
  int32_t x, t1, T1, T2;
  Group first, second;
  std::vector<int32_t> routers;

  explicit SharedSource(bool shared_norm) {
    x = g.Tensor();
    int32_t projected = x;
    if (shared_norm) {
      projected = g.Tensor();
      g.Layer({x}, {projected});
    }
    const int32_t l1 = g.Tensor();
    g.Layer({projected}, {l1});
    const int32_t l2 = g.Tensor();
    g.Layer({projected}, {l2});
    t1 = g.Tensor();
    T1 = g.Layer({x}, {t1});
    first = AddGroup(g, l1, t1);
    g.graph.is_network_output[first.out] = 0;
    const int32_t t2 = g.Tensor();
    T2 = g.Layer({first.out}, {t2});
    second = AddGroup(g, l2, t2);
    routers = {first.router, second.router};
  }
};

TEST(WindowedRouterAnchorTest, TwoRoutersWithASharedSourceChainTheirAnchors) {
  for (const bool shared_norm : {false, true}) {
    SCOPED_TRACE(shared_norm ? "shared router-only norm" : "shared source");
    {
      // Each router alone anchors the same edge.
      SharedSource s(shared_norm);
      EXPECT_EQ(PlanOf(s.g, s.routers, s.first.router, {s.first.moe}),
                Sites({{s.x, {{s.T1, 0}}}}));
      EXPECT_EQ(PlanOf(s.g, s.routers, s.second.router, {s.second.moe}),
                Sites({{s.x, {{s.T1, 0}}}}));
    }
    for (const bool first_then_second : {true, false}) {
      SCOPED_TRACE(first_then_second ? "first, second" : "second, first");
      SharedSource s(shared_norm);
      const Group& a = first_then_second ? s.first : s.second;
      const Group& b = first_then_second ? s.second : s.first;
      const RouterAnchorPlan plan_a =
          CheckedPlan(s.g.graph, s.routers, a.router, {a.moe});
      EXPECT_EQ(Describe(plan_a), Sites({{s.x, {{s.T1, 0}}}}));
      ApplyWindowedRouterAnchor(&s.g.graph, plan_a, a.trace);
      const int32_t anchor_a =
          static_cast<int32_t>(s.g.graph.layers.size()) - 1;
      // The second anchor stands before the first: x -> b -> a -> T1.
      const RouterAnchorPlan plan_b =
          CheckedPlan(s.g.graph, s.routers, b.router, {b.moe});
      EXPECT_EQ(Describe(plan_b), Sites({{s.x, {{anchor_a, 0}}}}));
      ApplyWindowedRouterAnchor(&s.g.graph, plan_b, b.trace);
      const int32_t anchor_b =
          static_cast<int32_t>(s.g.graph.layers.size()) - 1;

      EXPECT_TRUE(IsAcyclic(s.g.graph));
      EXPECT_EQ(s.g.graph.layers[anchor_b].inputs[0], s.x);
      EXPECT_EQ(s.g.graph.layers[anchor_a].inputs[0],
                s.g.graph.layers[anchor_b].outputs[0]);
      EXPECT_EQ(s.g.graph.layers[s.T1].inputs[0],
                s.g.graph.layers[anchor_a].outputs[0]);
      EXPECT_TRUE(IsAncestor(s.g.graph, s.first.router, s.T1));
      EXPECT_TRUE(IsAncestor(s.g.graph, s.second.router, s.T1));
      // Neither router is ordered against the other.
      EXPECT_FALSE(IsAncestor(s.g.graph, s.first.router, s.second.router));
      EXPECT_FALSE(IsAncestor(s.g.graph, s.second.router, s.first.router));
      // The router planned last has nothing left to anchor. (The one planned
      // first would see the other's anchor as one more trunk consumer of x:
      // each router is planned once.)
      EXPECT_EQ(PlanOf(s.g, s.routers, b.router, {b.moe}),
                Skipped("no_trunk_consumer"));
    }
  }
}

TEST(WindowedRouterAnchorTest, ThreeRoutersWithASharedSource) {
  TestGraph g;
  const int32_t x = g.Tensor();
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({x}, {t1});
  std::vector<Group> groups;
  std::vector<int32_t> routers;
  int32_t z = t1;
  for (int i = 0; i < 3; ++i) {
    const int32_t logits = g.Tensor();
    g.Layer({x}, {logits});
    groups.push_back(AddGroup(g, logits, z));
    routers.push_back(groups.back().router);
    if (i < 2) {
      g.graph.is_network_output[groups.back().out] = 0;
      z = g.Tensor();
      g.Layer({groups.back().out}, {z});
    }
  }
  for (const int index : {2, 0, 1}) {
    const RouterAnchorPlan plan = CheckedPlan(
        g.graph, routers, groups[index].router, {groups[index].moe});
    ASSERT_EQ(plan.sites.size(), 1u);
    EXPECT_EQ(plan.sites[0].tensor, x);
    ApplyWindowedRouterAnchor(&g.graph, plan, groups[index].trace);
    EXPECT_TRUE(IsAcyclic(g.graph));
  }
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(IsAncestor(g.graph, groups[i].router, T1));
    for (int j = 0; j < 3; ++j) {
      EXPECT_FALSE(IsAncestor(g.graph, groups[i].router, groups[j].router));
    }
  }
}

TEST(WindowedRouterAnchorTest, ConstantsAreNeverSites) {
  {
    // A constant beside the source: C:->c; G:(xp,c)->lg; T1:(xp,c)->t1.
    TestGraph g;
    const int32_t c = g.Tensor();
    g.Layer({}, {c});
    const int32_t xp = g.Tensor();
    const int32_t lg = g.Tensor();
    g.Layer({xp, c}, {lg});
    const int32_t t1 = g.Tensor();
    const int32_t T1 = g.Layer({xp, c}, {t1});
    const Group group = AddGroup(g, lg, t1);
    EXPECT_EQ(PlanOf(g, group), Sites({{xp, {{T1, 0}}}}));
    CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  }
  {
    // Logits that constants alone determine: C:->c; K:c->k; G:k->lg, with the
    // trunk reading k as well.
    TestGraph g;
    const int32_t c = g.Tensor();
    g.Layer({}, {c});
    const int32_t k = g.Tensor();
    g.Layer({c}, {k});
    const int32_t lg = g.Tensor();
    g.Layer({k}, {lg});
    const int32_t z = g.Tensor();
    const int32_t t1 = g.Tensor();
    g.Layer({z, k}, {t1});
    const Group group = AddGroup(g, lg, t1);
    EXPECT_EQ(PlanOf(g, group), Skipped("no_source"));
    CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  }
}

TEST(WindowedRouterAnchorTest, SourceThatIsNotAnchorable) {
  TestGraph g;
  const int32_t xp = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  const int32_t lg = g.Tensor();
  g.Layer({xp}, {lg});
  const int32_t t1 = g.Tensor();
  g.Layer({xp}, {t1});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Skipped("source_not_anchorable"));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, OneOfTwoSourcesIsNotAnchorable) {
  // G:(xa,xb)->lg; TA:xa->ta; TB:xb->tb; J:(ta,tb)->z; M(z), xb protected:
  // the anchor on xa alone still puts the router before the MoE's input.
  TestGraph g;
  const int32_t xa = g.Tensor();
  const int32_t xb = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  const int32_t lg = g.Tensor();
  g.Layer({xa, xb}, {lg});
  const int32_t ta = g.Tensor();
  const int32_t TA = g.Layer({xa}, {ta});
  const int32_t tb = g.Tensor();
  g.Layer({xb}, {tb});
  const int32_t z = g.Tensor();
  g.Layer({ta, tb}, {z});
  const Group group = AddGroup(g, lg, z);
  EXPECT_EQ(PlanOf(g, group), Sites({{xa, {{TA, 0}}}}));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, WindowStateIsNeverASite) {
  // The state the router reads is also read by a trunk layer: IN st; IN lg;
  // T1:st->t1; R(lg, st); M(t1).
  TestGraph g;
  const int32_t st = g.Tensor();
  const int32_t lg = g.Tensor();
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({st}, {t1});
  const Group group = AddGroup(g, lg, t1, st);
  EXPECT_EQ(PlanOf(g, group), Skipped("no_trunk_consumer"));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
  // With another slot named as the state, the state is a source like any.
  EXPECT_EQ(
      Describe(PlanWindowedRouterAnchor(g.graph, {group.router}, group.router,
                                        /*router_state_input=*/0, {group.moe})),
      Sites({{st, {{T1, 0}}}}));
}

TEST(WindowedRouterAnchorTest, AnotherRoutersOutputIsNotASource) {
  // The second router's logits come from the first router's weights.
  TestGraph g;
  const int32_t x = g.Tensor();
  const int32_t l1 = g.Tensor();
  g.Layer({x}, {l1});
  const int32_t t1 = g.Tensor();
  g.Layer({x}, {t1});
  const Group first = AddGroup(g, l1, t1);
  g.graph.is_network_output[first.out] = 0;
  const int32_t l2 = g.Tensor();
  g.Layer({first.weights}, {l2});
  const int32_t t2 = g.Tensor();
  g.Layer({first.out}, {t2});
  const Group second = AddGroup(g, l2, t2);
  const std::vector<int32_t> routers = {first.router, second.router};
  EXPECT_EQ(PlanOf(g, routers, second.router, {second.moe}),
            Skipped("no_source"));
  CheckedPlan(g.graph, routers, second.router, {second.moe});
}

TEST(WindowedRouterAnchorTest, DeadAndExposedLogitsPlanAsCanonical) {
  Canonical c(/*exposed_logits=*/true);
  const int32_t dead = c.g.Tensor();
  c.g.Layer({c.lg}, {dead});
  EXPECT_EQ(PlanOf(c.g, c.group), Sites({{c.xp, {{c.T1, 0}}}}));
  CheckedPlan(c.g.graph, {c.group.router}, c.group.router, {c.group.moe});
}

TEST(WindowedRouterAnchorTest, DeadConsumersAreNotRewired) {
  Canonical c;
  const int32_t dead = c.g.Tensor();
  const int32_t DEAD = c.g.Layer({c.xp}, {dead});
  EXPECT_EQ(PlanOf(c.g, c.group), Sites({{c.xp, {{c.T1, 0}}}}));
  const RouterAnchorPlan plan =
      CheckedPlan(c.g.graph, {c.group.router}, c.group.router, {c.group.moe});
  ApplyWindowedRouterAnchor(&c.g.graph, plan, c.group.trace);
  EXPECT_EQ(c.g.graph.layers[DEAD].inputs, (std::vector<int32_t>{c.xp}));
}

TEST(WindowedRouterAnchorTest, AbsentSlotsAreSkipped) {
  // -1 slots among inputs and outputs change nothing.
  TestGraph g;
  const int32_t x0 = g.Tensor();
  const int32_t xp = g.Tensor();
  g.Layer({-1, x0}, {xp, -1});
  const int32_t lg = g.Tensor();
  g.Layer({xp, -1}, {-1, lg});
  const int32_t t1 = g.Tensor();
  const int32_t T1 = g.Layer({-1, xp}, {t1});
  const Group group = AddGroup(g, lg, t1);
  EXPECT_EQ(PlanOf(g, group), Sites({{xp, {{T1, 1}}}}));
  CheckedPlan(g.graph, {group.router}, group.router, {group.moe});
}

TEST(WindowedRouterAnchorTest, InvalidGraphs) {
  {
    // A cycle: L0:a->b; L1:b->a.
    TestGraph g;
    const int32_t a = g.Tensor();
    const int32_t b = g.Tensor();
    const int32_t L0 = g.Layer({a}, {b});
    const int32_t L1 = g.Layer({b}, {a});
    EXPECT_EQ(PlanOf(g, {L0}, L0, {L1}), Skipped("invalid_graph"));
    EXPECT_EQ(Describe(NaivePlan(g.graph, {L0}, L0, kStateSlot, {L1})),
              Skipped("invalid_graph"));
    // Layer indices out of range.
    EXPECT_EQ(PlanOf(g, {7}, 7, {L1}), Skipped("invalid_graph"));
    EXPECT_EQ(PlanOf(g, {L0}, -1, {L1}), Skipped("invalid_graph"));
    EXPECT_EQ(PlanOf(g, {L0, 2}, L0, {L1}), Skipped("invalid_graph"));
    EXPECT_EQ(PlanOf(g, {L0}, L0, {-1}), Skipped("invalid_graph"));
  }
  {
    // A layer that reads its own output.
    TestGraph g;
    const int32_t a = g.Tensor();
    const int32_t L0 = g.Layer({a}, {a});
    EXPECT_EQ(PlanOf(g, {L0}, L0, {L0}), Skipped("invalid_graph"));
  }
  {
    // Tensor ids out of range, and a tensor with two producers.
    Canonical c;
    c.g.graph.layers[c.T2].inputs[0] = 1000;
    EXPECT_EQ(PlanOf(c.g, c.group), Skipped("invalid_graph"));
    c.g.graph.layers[c.T2].inputs[0] = -2;
    EXPECT_EQ(PlanOf(c.g, c.group), Skipped("invalid_graph"));
    c.g.graph.layers[c.T2].inputs[0] = c.t1;
    EXPECT_EQ(PlanOf(c.g, c.group), Sites({{c.xp, {{c.T1, 0}}}}));
    c.g.graph.layers[c.T2].outputs.push_back(1000);
    EXPECT_EQ(PlanOf(c.g, c.group), Skipped("invalid_graph"));
    c.g.graph.layers[c.T2].outputs.back() = c.t1;
    EXPECT_EQ(PlanOf(c.g, c.group), Skipped("invalid_graph"));
    c.g.graph.layers[c.T2].outputs.pop_back();
    EXPECT_EQ(PlanOf(c.g, c.group), Sites({{c.xp, {{c.T1, 0}}}}));
    // `anchorable` shorter than the tensor count.
    c.g.graph.anchorable.pop_back();
    EXPECT_EQ(PlanOf(c.g, c.group), Skipped("invalid_graph"));
  }
  {
    // No layer at all.
    TestGraph g;
    EXPECT_EQ(PlanOf(g, {}, 0, {}), Skipped("invalid_graph"));
  }
}

TEST(WindowedRouterAnchorTest, PlanningAgainIsEmpty) {
  Canonical c;
  const RouterAnchorPlan plan =
      CheckedPlan(c.g.graph, {c.group.router}, c.group.router, {c.group.moe});
  ASSERT_EQ(plan.sites.size(), 1u);
  ApplyWindowedRouterAnchor(&c.g.graph, plan, c.group.trace);
  const RouterAnchorPlan again =
      CheckedPlan(c.g.graph, {c.group.router}, c.group.router, {c.group.moe});
  EXPECT_TRUE(again.sites.empty());
  EXPECT_STREQ(again.skip_reason, "no_trunk_consumer");
  // Applying the empty plan changes nothing.
  const size_t layers = c.g.graph.layers.size();
  ApplyWindowedRouterAnchor(&c.g.graph, again, c.group.trace);
  EXPECT_EQ(c.g.graph.layers.size(), layers);
}

// ---------------------------------------------------------------------------
// The prefetch of a streamed LUT-MoE layer whose router and experts read the
// state before the layer that mixes it.

// One block on the state `s` and the cache token `token`:
//   MR:s->m; MX:m->u; MW:(s,u)->s1: the mixer between its read and its write.
//   RD:state->h: the read; K:h->(weights,ids): the top-k.
//   P:h->x: the experts' input projection. With `separate_reads` it has a read
//   of its own, RP:state->hp; P:hp->x.
//   SR:s1->f; SH:f->sh: the shared expert.
//   prefetch:(ids,token)->plan; stream:(x,ids,weights,plan)->(y,token_out).
//   AD:(sh,y)->v; FW:(s1,v)->s2: the write of the feed-forward.
// `state` is s, or with `behind_mixer` s1. The ids, the plan and the tokens
// are not anchorable.
struct ShortcutBlock {
  int32_t s = -1, token = -1;
  int32_t m = -1, u = -1, s1 = -1, h = -1, weights = -1, ids = -1, hp = -1;
  int32_t x = -1, f = -1, sh = -1, plan = -1, y = -1, token_out = -1, v = -1;
  int32_t s2 = -1;
  int32_t MR = -1, MX = -1, MW = -1, RD = -1, K = -1, RP = -1, P = -1;
  int32_t SR = -1, SH = -1, prefetch = -1, stream = -1, AD = -1, FW = -1;
};

ShortcutBlock AddShortcutBlock(TestGraph& g, int32_t s, int32_t token,
                               bool separate_reads = false,
                               bool behind_mixer = false) {
  ShortcutBlock b;
  b.s = s;
  b.token = token;
  b.m = g.Tensor();
  b.MR = g.Layer({s}, {b.m});
  b.u = g.Tensor();
  b.MX = g.Layer({b.m}, {b.u});
  b.s1 = g.Tensor();
  b.MW = g.Layer({s, b.u}, {b.s1});
  const int32_t state = behind_mixer ? b.s1 : s;
  b.h = g.Tensor();
  b.RD = g.Layer({state}, {b.h});
  b.weights = g.Tensor();
  b.ids = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  b.K = g.Layer({b.h}, {b.weights, b.ids});
  int32_t projected = b.h;
  if (separate_reads) {
    b.hp = g.Tensor();
    b.RP = g.Layer({state}, {b.hp});
    projected = b.hp;
  }
  b.x = g.Tensor();
  b.P = g.Layer({projected}, {b.x});
  b.f = g.Tensor();
  b.SR = g.Layer({b.s1}, {b.f});
  b.sh = g.Tensor();
  b.SH = g.Layer({b.f}, {b.sh});
  b.plan = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  b.prefetch = g.Layer({b.ids, token}, {b.plan});
  b.y = g.Tensor();
  b.token_out = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
  b.stream = g.Layer({b.x, b.ids, b.weights, b.plan}, {b.y, b.token_out});
  b.v = g.Tensor();
  b.AD = g.Layer({b.sh, b.y}, {b.v});
  b.s2 = g.Tensor();
  b.FW = g.Layer({b.s1, b.v}, {b.s2});
  return b;
}

// One block whose state and token are network inputs and whose result is a
// network output.
struct Shortcut {
  TestGraph g;
  int32_t s, token;
  ShortcutBlock b;

  explicit Shortcut(bool separate_reads = false, bool behind_mixer = false,
                    bool state_anchorable = true) {
    s = g.Tensor(/*is_output=*/false, state_anchorable);
    token = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
    b = AddShortcutBlock(g, s, token, separate_reads, behind_mixer);
    g.graph.is_network_output[b.s2] = 1;
  }
};

// Plans the prefetch of `b` among `routers` with the planner, checks it
// against the naive definitions, and returns the plan.
RouterAnchorPlan PlanPrefetch(const RouterAnchorGraph& graph,
                              const std::vector<int32_t>& routers,
                              const ShortcutBlock& b,
                              bool lut_prefetch = true) {
  RouterAnchorPlan plan = PlanWindowedRouterAnchor(
      graph, routers, b.prefetch, kStateSlot, {b.stream}, lut_prefetch);
  EXPECT_EQ(Describe(plan),
            Describe(NaivePlan(graph, routers, b.prefetch, kStateSlot,
                               {b.stream}, nullptr, lut_prefetch)));
  EXPECT_EQ(plan.sites.empty(), plan.skip_reason != nullptr);
  return plan;
}

TEST(WindowedRouterAnchorTest, SharedReadAnchorsTheMixerOnTheState) {
  Shortcut c;
  const ShortcutBlock& b = c.b;
  // A windowed router has no routing uses: the top-k is no part of its
  // branch, and nothing is planned.
  EXPECT_EQ(Describe(PlanPrefetch(c.g.graph, {b.prefetch}, b,
                                  /*lut_prefetch=*/false)),
            Skipped("no_trunk_consumer"));
  // The projection reads the router's read, and the mixer reads the state
  // that read reads: the mixer's read and write on the state, the projection
  // on the read.
  const RouterAnchorPlan plan = PlanPrefetch(c.g.graph, {b.prefetch}, b);
  EXPECT_EQ(Describe(plan),
            Sites({{b.s, {{b.MR, 0}, {b.MW, 0}}}, {b.h, {{b.P, 0}}}}));
  for (const int32_t layer : {b.MR, b.MX, b.MW, b.SR, b.SH, b.P}) {
    EXPECT_FALSE(IsAncestor(c.g.graph, b.prefetch, layer)) << layer;
  }
  ApplyWindowedRouterAnchor(&c.g.graph, plan, b.plan);
  EXPECT_TRUE(IsAcyclic(c.g.graph));
  // The mixer, the shared expert behind it and the projection now run after
  // the prefetch; the router's own read and top-k do not.
  for (const int32_t layer : {b.MR, b.MX, b.MW, b.SR, b.SH, b.P}) {
    EXPECT_TRUE(IsAncestor(c.g.graph, b.prefetch, layer)) << layer;
  }
  EXPECT_FALSE(IsAncestor(c.g.graph, b.prefetch, b.RD));
  EXPECT_FALSE(IsAncestor(c.g.graph, b.prefetch, b.K));
  EXPECT_EQ(c.g.graph.layers[b.RD].inputs, (std::vector<int32_t>{b.s}));
  EXPECT_EQ(c.g.graph.layers[b.K].inputs, (std::vector<int32_t>{b.h}));
  EXPECT_EQ(Describe(PlanPrefetch(c.g.graph, {b.prefetch}, b)),
            Skipped("no_trunk_consumer"));
}

TEST(WindowedRouterAnchorTest, SeparateReadsAnchorTheMixerOnTheSource) {
  Shortcut c(/*separate_reads=*/true);
  const ShortcutBlock& b = c.b;
  // The router's read is its own, so the state is the source: the mixer's
  // read and write and the projection's read all read it.
  const RouterAnchorPlan plan = PlanPrefetch(c.g.graph, {b.prefetch}, b);
  EXPECT_EQ(Describe(plan),
            Sites({{b.s, {{b.MR, 0}, {b.MW, 0}, {b.RP, 0}}}}));
  ApplyWindowedRouterAnchor(&c.g.graph, plan, b.plan);
  EXPECT_TRUE(IsAcyclic(c.g.graph));
  for (const int32_t layer : {b.MR, b.MX, b.MW, b.RP, b.P}) {
    EXPECT_TRUE(IsAncestor(c.g.graph, b.prefetch, layer)) << layer;
  }
  EXPECT_FALSE(IsAncestor(c.g.graph, b.prefetch, b.RD));
  EXPECT_EQ(Describe(PlanPrefetch(c.g.graph, {b.prefetch}, b)),
            Skipped("no_trunk_consumer"));
}

TEST(WindowedRouterAnchorTest, RouterBehindTheMixerLeavesTheMixerAlone) {
  Shortcut c(/*separate_reads=*/false, /*behind_mixer=*/true);
  const ShortcutBlock& b = c.b;
  // The router reads the state the mixer wrote: the mixer is upstream of it.
  // The shared expert reads that state too, beside the router.
  const RouterAnchorPlan plan = PlanPrefetch(c.g.graph, {b.prefetch}, b);
  EXPECT_EQ(Describe(plan), Sites({{b.s1, {{b.SR, 0}}}, {b.h, {{b.P, 0}}}}));
  ApplyWindowedRouterAnchor(&c.g.graph, plan, b.plan);
  EXPECT_TRUE(IsAcyclic(c.g.graph));
  EXPECT_EQ(c.g.graph.layers[b.MR].inputs, (std::vector<int32_t>{b.s}));
  EXPECT_EQ(c.g.graph.layers[b.MX].inputs, (std::vector<int32_t>{b.m}));
  EXPECT_EQ(c.g.graph.layers[b.MW].inputs, (std::vector<int32_t>{b.s, b.u}));
  for (const int32_t layer : {b.MR, b.MX, b.MW}) {
    EXPECT_FALSE(IsAncestor(c.g.graph, b.prefetch, layer)) << layer;
    EXPECT_TRUE(IsAncestor(c.g.graph, layer, b.prefetch)) << layer;
  }
  EXPECT_TRUE(IsAncestor(c.g.graph, b.prefetch, b.SR));
  EXPECT_TRUE(IsAncestor(c.g.graph, b.prefetch, b.P));
}

TEST(WindowedRouterAnchorTest, SideConsumerOfTheStateIsNotRewired) {
  Shortcut c;
  const ShortcutBlock& b = c.b;
  // SIDE:s->out, a network output: live, beside the router, and on no way to
  // the MoE layer or to a layer behind it.
  const int32_t out = c.g.Tensor(/*is_output=*/true);
  const int32_t SIDE = c.g.Layer({b.s}, {out});
  const RouterAnchorPlan plan = PlanPrefetch(c.g.graph, {b.prefetch}, b);
  EXPECT_EQ(Describe(plan),
            Sites({{b.s, {{b.MR, 0}, {b.MW, 0}}}, {b.h, {{b.P, 0}}}}));
  ApplyWindowedRouterAnchor(&c.g.graph, plan, b.plan);
  EXPECT_TRUE(IsAcyclic(c.g.graph));
  EXPECT_EQ(c.g.graph.layers[SIDE].inputs, (std::vector<int32_t>{b.s}));
  EXPECT_FALSE(IsAncestor(c.g.graph, b.prefetch, SIDE));
}

TEST(WindowedRouterAnchorTest, StateThatIsNotAnchorableKeepsThePlan) {
  Shortcut c(/*separate_reads=*/false, /*behind_mixer=*/false,
             /*state_anchorable=*/false);
  const ShortcutBlock& b = c.b;
  EXPECT_EQ(Describe(PlanPrefetch(c.g.graph, {b.prefetch}, b)),
            Sites({{b.h, {{b.P, 0}}}}));
}

// Three blocks in a chain: each reads the state the block before it wrote, and
// each prefetch the cache token of the stream before it.
TEST(WindowedRouterAnchorTest, ChainedBlocksKeepTheCacheTokenOrder) {
  // The lowering order, and another one: each router is planned once.
  for (const std::vector<int>& order :
       {std::vector<int>{0, 1, 2}, std::vector<int>{2, 0, 1}}) {
    SCOPED_TRACE("first planned: block " + std::to_string(order[0]));
    TestGraph g;
    int32_t s = g.Tensor();
    int32_t token = g.Tensor(/*is_output=*/false, /*anchorable=*/false);
    std::vector<ShortcutBlock> blocks;
    std::vector<int32_t> routers;
    // The tensors of the cache token order and of the routes.
    std::set<int32_t> routing = {token};
    for (int i = 0; i < 3; ++i) {
      blocks.push_back(AddShortcutBlock(g, s, token));
      routers.push_back(blocks.back().prefetch);
      s = blocks.back().s2;
      token = blocks.back().token_out;
      routing.insert({blocks.back().ids, blocks.back().plan, token});
    }
    g.graph.is_network_output[s] = 1;
    std::vector<std::vector<int32_t>> prefetch_inputs, stream_inputs;
    for (const ShortcutBlock& b : blocks) {
      prefetch_inputs.push_back(g.graph.layers[b.prefetch].inputs);
      stream_inputs.push_back(g.graph.layers[b.stream].inputs);
    }

    for (const int i : order) {
      SCOPED_TRACE("block " + std::to_string(i));
      const ShortcutBlock& b = blocks[i];
      const std::set<int32_t> ancestors =
          NaiveGraph(g.graph).ancestors[b.prefetch];
      const RouterAnchorPlan plan = PlanPrefetch(g.graph, routers, b);
      EXPECT_EQ(Describe(plan),
                Sites({{b.s, {{b.MR, 0}, {b.MW, 0}}}, {b.h, {{b.P, 0}}}}));
      for (const RouterAnchorSite& site : plan.sites) {
        EXPECT_EQ(routing.count(site.tensor), 0u) << site.tensor;
      }
      ApplyWindowedRouterAnchor(&g.graph, plan, b.plan);
      ASSERT_TRUE(IsAcyclic(g.graph));
      EXPECT_EQ(NaiveGraph(g.graph).ancestors[b.prefetch], ancestors);
      EXPECT_EQ(Describe(PlanPrefetch(g.graph, routers, b)),
                Skipped("no_trunk_consumer"));
    }

    for (int i = 0; i < 3; ++i) {
      SCOPED_TRACE("block " + std::to_string(i));
      const ShortcutBlock& b = blocks[i];
      // No prefetch and no stream reads anything else than before: the cache
      // token still runs from each stream to the next prefetch.
      EXPECT_EQ(g.graph.layers[b.prefetch].inputs, prefetch_inputs[i]);
      EXPECT_EQ(g.graph.layers[b.stream].inputs, stream_inputs[i]);
      EXPECT_TRUE(IsAncestor(g.graph, b.prefetch, b.MR));
      EXPECT_TRUE(IsAncestor(g.graph, b.prefetch, b.MW));
      if (i > 0) {
        EXPECT_EQ(g.graph.layers[b.prefetch].inputs[kStateSlot],
                  blocks[i - 1].token_out);
        EXPECT_TRUE(IsAncestor(g.graph, blocks[i - 1].stream, b.prefetch));
      }
      if (i + 1 < 3) {
        // The mixer of a block waits for its own prefetch, not for the next.
        EXPECT_FALSE(IsAncestor(g.graph, blocks[i + 1].prefetch, b.MR));
        EXPECT_FALSE(IsAncestor(g.graph, blocks[i + 1].prefetch, b.MW));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Random graphs.

// SplitMix64: the same graphs on every platform.
class Random {
 public:
  explicit Random(uint64_t seed) : state_(seed) {}

  uint64_t Next() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  // In [lo, hi].
  int32_t Int(int32_t lo, int32_t hi) {
    return lo +
           static_cast<int32_t>(Next() % static_cast<uint64_t>(hi - lo + 1));
  }
  // True in `percent` of 100 draws.
  bool Chance(int percent) { return Int(0, 99) < percent; }

  template <typename T>
  void Shuffle(std::vector<T>* values) {
    for (size_t i = values->size(); i > 1; --i) {
      std::swap((*values)[i - 1],
                (*values)[Int(0, static_cast<int32_t>(i) - 1)]);
    }
  }
  // `count` distinct values of `values`.
  std::vector<int32_t> Sample(std::vector<int32_t> values, int32_t count) {
    Shuffle(&values);
    values.resize(std::min<size_t>(values.size(), count));
    return values;
  }

 private:
  uint64_t state_;
};

// A random DAG: every layer reads tensors made before it.
TestGraph RandomGraph(Random& random, int32_t max_layers) {
  TestGraph g;
  std::vector<int32_t> tensors;
  const int32_t num_inputs = random.Int(1, 4);
  for (int32_t i = 0; i < num_inputs; ++i) {
    tensors.push_back(g.Tensor(/*is_output=*/false, random.Chance(90)));
  }
  const int32_t num_layers = random.Int(4, max_layers);
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    // One layer in ten is a constant.
    const int32_t num_layer_inputs = random.Chance(90) ? random.Int(0, 3) : 0;
    std::vector<int32_t> inputs;
    for (int32_t i = 0; i < num_layer_inputs; ++i) {
      inputs.push_back(
          tensors[random.Int(0, static_cast<int32_t>(tensors.size()) - 1)]);
    }
    if (!inputs.empty() && random.Chance(5)) {
      inputs[random.Int(0, static_cast<int32_t>(inputs.size()) - 1)] = -1;
    }
    const int32_t num_outputs = random.Chance(20) ? random.Int(1, 3) : 1;
    std::vector<int32_t> outputs;
    for (int32_t i = 0; i < num_outputs; ++i) {
      outputs.push_back(g.Tensor(random.Chance(10), random.Chance(90)));
    }
    tensors.insert(tensors.end(), outputs.begin(), outputs.end());
    if (random.Chance(3)) outputs.push_back(-1);
    g.Layer(std::move(inputs), std::move(outputs));
  }
  // Most tensors nothing reads are network outputs.
  const NaiveGraph naive(g.graph);
  for (int32_t tensor = 0; tensor < naive.num_tensors; ++tensor) {
    if (naive.consumers[tensor].empty() && random.Chance(70)) {
      g.graph.is_network_output[tensor] = 1;
    }
  }
  return g;
}

// The plan of the same graph with its layers and tensors renumbered is the
// same plan, renumbered.
void ExpectSamePlanWhenRenumbered(const RouterAnchorGraph& graph,
                                  const std::vector<int32_t>& routers,
                                  int32_t router,
                                  const std::vector<int32_t>& moes,
                                  const RouterAnchorPlan& plan,
                                  Random& random, bool lut_prefetch = false) {
  const int32_t num_layers = static_cast<int32_t>(graph.layers.size());
  const int32_t num_tensors =
      static_cast<int32_t>(graph.is_network_output.size());
  std::vector<int32_t> new_layer(num_layers);
  std::vector<int32_t> new_tensor(num_tensors);
  for (int32_t i = 0; i < num_layers; ++i) new_layer[i] = i;
  for (int32_t i = 0; i < num_tensors; ++i) new_tensor[i] = i;
  random.Shuffle(&new_layer);
  random.Shuffle(&new_tensor);
  std::vector<int32_t> old_layer(num_layers);
  std::vector<int32_t> old_tensor(num_tensors);
  for (int32_t i = 0; i < num_layers; ++i) old_layer[new_layer[i]] = i;
  for (int32_t i = 0; i < num_tensors; ++i) old_tensor[new_tensor[i]] = i;

  const auto renumber = [&](std::vector<int32_t> tensors) {
    for (int32_t& tensor : tensors) {
      if (tensor >= 0) tensor = new_tensor[tensor];
    }
    return tensors;
  };
  RouterAnchorGraph renumbered;
  renumbered.layers.resize(num_layers);
  renumbered.is_network_output.resize(num_tensors);
  renumbered.anchorable.resize(num_tensors);
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    renumbered.layers[new_layer[layer]] = {
        renumber(graph.layers[layer].inputs),
        renumber(graph.layers[layer].outputs)};
  }
  for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
    renumbered.is_network_output[new_tensor[tensor]] =
        graph.is_network_output[tensor];
    renumbered.anchorable[new_tensor[tensor]] = graph.anchorable[tensor];
  }
  std::vector<int32_t> renumbered_routers;
  for (const int32_t layer : routers) {
    renumbered_routers.push_back(new_layer[layer]);
  }
  std::vector<int32_t> renumbered_moes;
  for (const int32_t layer : moes) renumbered_moes.push_back(new_layer[layer]);

  const RouterAnchorPlan renumbered_plan =
      PlanWindowedRouterAnchor(renumbered, renumbered_routers,
                               new_layer[router], kStateSlot, renumbered_moes,
                               lut_prefetch);
  std::vector<Site> sites;
  for (const RouterAnchorSite& site : renumbered_plan.sites) {
    std::vector<Edge> edges;
    for (const RouterAnchorEdge& edge : site.edges) {
      edges.push_back({old_layer[edge.layer], edge.input});
    }
    std::sort(edges.begin(), edges.end());
    sites.push_back({old_tensor[site.tensor], std::move(edges)});
  }
  std::sort(sites.begin(), sites.end());
  if (plan.sites.empty()) {
    EXPECT_TRUE(sites.empty());
    EXPECT_STREQ(renumbered_plan.skip_reason, plan.skip_reason);
  } else {
    EXPECT_EQ(Sites(sites), Describe(plan));
    EXPECT_EQ(renumbered_plan.skip_reason, nullptr);
  }
}

struct FuzzCounts {
  int graphs = 0;
  int plans = 0;
  int plans_with_sites = 0;
  int sites = 0;
  int edges = 0;
  // The plans with an edge that tiers 1 and 2 do not plan.
  int plans_with_bypass_edges = 0;
  std::map<std::string, int> reasons;
};

// Plans and applies the anchors of up to three routers of each of `count`
// random graphs, checking after each what the proofs of the design claim.
// With `lut_prefetch`, as the prefetches of streamed LUT-MoE layers.
void FuzzPlans(uint64_t seed, int count, int32_t max_layers,
               FuzzCounts* counts, bool lut_prefetch = false) {
  Random random(seed);
  for (int iteration = 0; iteration < count; ++iteration) {
    SCOPED_TRACE("seed " + std::to_string(seed) + " graph " +
                 std::to_string(iteration));
    TestGraph g = RandomGraph(random, max_layers);
    ++counts->graphs;
    ASSERT_TRUE(IsAcyclic(g.graph));
    const int32_t num_layers = static_cast<int32_t>(g.graph.layers.size());
    std::vector<int32_t> all_layers(num_layers);
    for (int32_t i = 0; i < num_layers; ++i) all_layers[i] = i;
    const std::vector<int32_t> routers =
        random.Sample(all_layers, random.Int(1, 3));
    for (const int32_t router : routers) {
      const NaiveGraph before(g.graph);
      ASSERT_TRUE(before.valid);
      // Up to two layers downstream of the router as its MoE layers, and at
      // times any layer.
      std::vector<int32_t> moes =
          random.Sample(std::vector<int32_t>(before.descendants[router].begin(),
                                             before.descendants[router].end()),
                        random.Int(0, 2));
      if (random.Chance(10)) moes.push_back(random.Int(0, num_layers - 1));

      const RouterAnchorPlan plan = PlanWindowedRouterAnchor(
          g.graph, routers, router, kStateSlot, moes, lut_prefetch);
      NaiveSets sets;
      ASSERT_EQ(Describe(plan),
                Describe(NaivePlan(g.graph, routers, router, kStateSlot, moes,
                                   &sets, lut_prefetch)));
      ASSERT_EQ(plan.sites.empty(), plan.skip_reason != nullptr);
      ExpectSamePlanWhenRenumbered(g.graph, routers, router, moes, plan,
                                   random, lut_prefetch);
      ASSERT_FALSE(::testing::Test::HasFailure());
      ++counts->plans;
      if (plan.sites.empty()) {
        ++counts->reasons[plan.skip_reason];
        continue;
      }
      ++counts->plans_with_sites;
      // A plan is for a live router and live MoE layers downstream of it.
      ASSERT_TRUE(before.live[router]);
      for (const int32_t moe : moes) {
        ASSERT_EQ(before.descendants[router].count(moe), 1u);
      }

      // Sorted, and only edges that read the site's tensor from layers that
      // are on the way to an MoE (for a prefetch, or to a layer downstream of
      // one), are not router-only, and are neither upstream nor downstream of
      // the router.
      std::vector<Edge> rewired;
      int32_t last_tensor = -1;
      for (const RouterAnchorSite& site : plan.sites) {
        ++counts->sites;
        ASSERT_GT(site.tensor, last_tensor);
        last_tensor = site.tensor;
        ASSERT_TRUE(g.graph.anchorable[site.tensor]);
        ASSERT_FALSE(site.edges.empty());
        Edge last_edge = {-1, -1};
        for (const RouterAnchorEdge& edge : site.edges) {
          ++counts->edges;
          const Edge current = {edge.layer, edge.input};
          ASSERT_LT(last_edge, current);
          last_edge = current;
          ASSERT_EQ(g.graph.layers[edge.layer].inputs[edge.input], site.tensor);
          ASSERT_EQ(sets.router_or_ancestor.count(edge.layer), 0u);
          ASSERT_EQ(sets.router_descendant.count(edge.layer), 0u);
          ASSERT_EQ(sets.router_only.count(edge.layer), 0u);
          ASSERT_TRUE(sets.moe_ancestor.count(edge.layer) != 0 ||
                      sets.join_ancestor.count(edge.layer) != 0);
          ASSERT_TRUE(before.live[edge.layer]);
          rewired.push_back(current);
        }
      }
      if (lut_prefetch) {
        // Tier 3 only adds: every site and edge of tiers 1 and 2 is planned.
        std::set<std::pair<int32_t, Edge>> planned;
        for (const RouterAnchorSite& site : plan.sites) {
          for (const RouterAnchorEdge& edge : site.edges) {
            planned.insert({site.tensor, {edge.layer, edge.input}});
          }
        }
        size_t lower_tier_edges = 0;
        for (const Site& site : sets.lower_tier_sites) {
          for (const Edge& edge : site.second) {
            ++lower_tier_edges;
            ASSERT_EQ(planned.count({site.first, edge}), 1u);
          }
        }
        if (planned.size() > lower_tier_edges) {
          ++counts->plans_with_bypass_edges;
        }
      }

      const int32_t trace = g.graph.layers[router].outputs[0];
      ApplyWindowedRouterAnchor(&g.graph, plan, trace);
      const NaiveGraph after(g.graph);
      // No cycle, the router's own ancestors untouched, and the router ahead
      // of every rewired consumer.
      ASSERT_TRUE(after.valid);
      ASSERT_EQ(after.ancestors[router], before.ancestors[router]);
      for (const Edge& edge : rewired) {
        ASSERT_EQ(after.ancestors[edge.first].count(router), 1u);
      }
      // Nothing left to anchor for this router, whatever the graph.
      const RouterAnchorPlan again = PlanWindowedRouterAnchor(
          g.graph, routers, router, kStateSlot, moes, lut_prefetch);
      ASSERT_TRUE(again.sites.empty()) << Describe(again);
      ASSERT_EQ(Describe(again),
                Describe(NaivePlan(g.graph, routers, router, kStateSlot, moes,
                                   nullptr, lut_prefetch)));
    }
  }
}

void LogFuzzCounts(const char* name, const FuzzCounts& counts) {
  std::string reasons;
  for (const auto& [reason, count] : counts.reasons) {
    reasons += " " + reason + "=" + std::to_string(count);
  }
  std::printf(
      "[ANCHOR_FUZZ] %s graphs=%d plans=%d plans_with_sites=%d sites=%d "
      "edges=%d%s\n",
      name, counts.graphs, counts.plans, counts.plans_with_sites, counts.sites,
      counts.edges, reasons.c_str());
}

TEST(WindowedRouterAnchorTest, RandomGraphsKeepTheInvariants) {
  FuzzCounts counts;
  for (const uint64_t seed : {1, 2, 3, 4}) {
    FuzzPlans(seed, /*count=*/3000, /*max_layers=*/40, &counts);
    if (::testing::Test::HasFailure()) return;
  }
  LogFuzzCounts("small", counts);
  EXPECT_GE(counts.graphs, 2000);
  EXPECT_GE(counts.plans_with_sites, 100);
  // Every way of having no site is met.
  for (const char* reason :
       {"no_moe", "no_source", "source_not_anchorable", "no_trunk_consumer"}) {
    EXPECT_GT(counts.reasons[reason], 0) << reason;
  }
}

TEST(WindowedRouterAnchorTest, LargerRandomGraphsKeepTheInvariants) {
  FuzzCounts counts;
  for (const uint64_t seed : {77, 78, 79, 80}) {
    FuzzPlans(seed, /*count=*/1000, /*max_layers=*/300, &counts);
    if (::testing::Test::HasFailure()) return;
  }
  LogFuzzCounts("large", counts);
  EXPECT_GE(counts.graphs, 2000);
  EXPECT_GE(counts.plans_with_sites, 100);
}

// The same graphs, planned as for the prefetches of streamed LUT-MoE layers.
TEST(WindowedRouterAnchorTest, RandomGraphsKeepTheInvariantsWithAPrefetch) {
  FuzzCounts counts;
  for (const uint64_t seed : {1, 2, 3, 4}) {
    FuzzPlans(seed, /*count=*/3000, /*max_layers=*/40, &counts,
              /*lut_prefetch=*/true);
    if (::testing::Test::HasFailure()) return;
  }
  LogFuzzCounts("small, prefetch", counts);
  std::printf("[ANCHOR_FUZZ] small, prefetch plans_with_bypass_edges=%d\n",
              counts.plans_with_bypass_edges);
  EXPECT_GE(counts.graphs, 2000);
  EXPECT_GE(counts.plans_with_sites, 100);
  // Tier 3 is met, not only tiers 1 and 2.
  EXPECT_GE(counts.plans_with_bypass_edges, 100);
}

}  // namespace
}  // namespace litert::nvidia
