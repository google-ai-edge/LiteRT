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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_ROUTER_ANCHOR_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_ROUTER_ANCHOR_H_

// Where a windowed router is anchored ahead of the trunk.
//
// An `odml.windowed_router_select` layer posts the prefetch of the experts its
// paired `odml.windowed_moe` layer reads, so the earlier it runs, the more of
// the trunk between the two the prefetch overlaps. Nothing in the network makes
// it run early: its branch (the projection to the router logits, the router)
// has no consumer before the MoE, and a scheduler is free to run it last.
//
// The anchor is a dependency of the trunk on the router: the tensor the
// router's branch forks from reaches its trunk consumers through a layer that
// also reads an output of the router and passes the tensor on unchanged. This
// header plans where: which tensors, and which of their consumer edges. It is a
// pure function of the layer graph, with no TensorRT, CUDA or LiteRT types; the
// builder extracts the graph from its network and adds the layers
// (windowed_moe_lowering.inc).
//
// The prefetch of a streamed LUT-MoE layer is anchored the same way, and
// ahead of the layers that run beside it and its experts as well.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace litert::nvidia {

// The switch of the anchor: on unless the variable's value is exactly "0".
inline constexpr char kWindowedRouterAsapAnchorVariable[] =
    "LITERT_NVIDIA_WINDOWED_ROUTER_ASAP_ANCHOR";

// The most elements of a tensor the builder anchors: the anchor's layer has an
// output of the tensor's size.
inline constexpr int64_t kWindowedRouterAnchorMaxElements = int64_t{1} << 18;

// On unless `value` is exactly "0" (null, "", "1", "00", "false", " 0": on).
inline bool WindowedRouterAsapAnchorEnabled(const char* value) {
  return value == nullptr || std::strcmp(value, "0") != 0;
}

// Null when a router qualifies for an anchor, else why not, in this order:
// "disabled" (!enabled), "unpaired" (!paired or no MoE layer), "rows"
// (a windowed router prefetches a single row; a LUT prefetch takes up to 8).
inline const char* WindowedRouterAnchorSkipReason(
    bool enabled, bool paired, int num_moes, int32_t rows,
    bool lut_prefetch = false) {
  if (!enabled) return "disabled";
  if (!paired || num_moes <= 0) return "unpaired";
  if (rows < 1 || rows > (lut_prefetch ? 8 : 1)) return "rows";
  return nullptr;
}

// A layer of the graph: the ids of the tensors of its input and output slots,
// -1 for an absent slot.
struct RouterAnchorLayer {
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
};

// The layers of a network, in any order, and per tensor (the size of
// `is_network_output` is the tensor count) whether it is an output of the
// network and whether an anchor may stand on it.
struct RouterAnchorGraph {
  std::vector<RouterAnchorLayer> layers;
  std::vector<uint8_t> is_network_output;
  std::vector<uint8_t> anchorable;
};

// Input slot `input` of layer `layer`.
struct RouterAnchorEdge {
  int32_t layer = -1;
  int32_t input = -1;
};

// A tensor to anchor, and the consumer edges that then read the anchored
// tensor instead of it.
struct RouterAnchorSite {
  int32_t tensor = -1;
  std::vector<RouterAnchorEdge> edges;
};

// The sites of one router, sorted by tensor id with edges sorted by (layer,
// input); or no site, and why not.
struct RouterAnchorPlan {
  std::vector<RouterAnchorSite> sites;
  const char* skip_reason = nullptr;
};

namespace windowed_router_anchor_internal {

struct GraphMaps {
  // Per tensor: the layer that produces it (-1: a network input), and its
  // consumer slots in (layer, input) order.
  std::vector<int32_t> producer;
  std::vector<std::vector<RouterAnchorEdge>> consumers;
  // Per layer: the layers that read its outputs, and those whose outputs it
  // reads (one entry per edge).
  std::vector<std::vector<int32_t>> successors;
  std::vector<std::vector<int32_t>> predecessors;
  // The layers, producers before consumers.
  std::vector<int32_t> order;
};

// False for a tensor id out of range, a tensor with two producers, or a cycle.
inline bool BuildGraphMaps(const RouterAnchorGraph& graph, GraphMaps* maps) {
  if (graph.layers.size() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      graph.is_network_output.size() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  const int32_t num_layers = static_cast<int32_t>(graph.layers.size());
  const int32_t num_tensors =
      static_cast<int32_t>(graph.is_network_output.size());
  maps->producer.assign(num_tensors, -1);
  maps->consumers.assign(num_tensors, {});
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    for (const int32_t tensor : graph.layers[layer].outputs) {
      if (tensor == -1) continue;
      if (tensor < 0 || tensor >= num_tensors || maps->producer[tensor] != -1) {
        return false;
      }
      maps->producer[tensor] = layer;
    }
  }
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    const auto& inputs = graph.layers[layer].inputs;
    if (inputs.size() >
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    for (int32_t slot = 0; slot < static_cast<int32_t>(inputs.size()); ++slot) {
      const int32_t tensor = inputs[slot];
      if (tensor == -1) continue;
      if (tensor < 0 || tensor >= num_tensors) return false;
      maps->consumers[tensor].push_back({layer, slot});
    }
  }
  maps->successors.assign(num_layers, {});
  maps->predecessors.assign(num_layers, {});
  std::vector<int32_t> pending(num_layers, 0);
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    for (const int32_t tensor : graph.layers[layer].inputs) {
      if (tensor < 0 || maps->producer[tensor] < 0) continue;
      maps->successors[maps->producer[tensor]].push_back(layer);
      maps->predecessors[layer].push_back(maps->producer[tensor]);
      ++pending[layer];
    }
  }
  maps->order.clear();
  maps->order.reserve(num_layers);
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    if (pending[layer] == 0) maps->order.push_back(layer);
  }
  for (size_t next = 0; next < maps->order.size(); ++next) {
    for (const int32_t successor : maps->successors[maps->order[next]]) {
      if (--pending[successor] == 0) maps->order.push_back(successor);
    }
  }
  return maps->order.size() == static_cast<size_t>(num_layers);
}

// Per layer, whether it is reached from `start` over `adjacency` in one step
// or more.
inline std::vector<uint8_t> Reach(
    int32_t start, const std::vector<std::vector<int32_t>>& adjacency) {
  std::vector<uint8_t> reached(adjacency.size(), 0);
  std::vector<int32_t> stack(adjacency[start].begin(), adjacency[start].end());
  while (!stack.empty()) {
    const int32_t layer = stack.back();
    stack.pop_back();
    if (reached[layer]) continue;
    reached[layer] = 1;
    stack.insert(stack.end(), adjacency[layer].begin(), adjacency[layer].end());
  }
  return reached;
}

}  // namespace windowed_router_anchor_internal

// Plans the anchor of the layer `router`, whose input slot
// `router_state_input` is its window state. `router_layers` are all the
// windowed routers of the graph (`router` among them) and `moe_layers` the MoE
// layers paired with `router`: each must be downstream of it, and those of
// them that are live are the ones the plan is for.
//
// With ancestors and descendants strict, and a layer live when one of its
// outputs is a network output or has a live consumer:
//  - A layer is router-only when it is a router, or when it is live, has a
//    live consumer, and each of its live consumers is router-only: the
//    branches that compute router logits and nothing else.
//  - The trunk consumers of a tensor are its live consumers that are ancestors
//    of a live MoE layer, are neither `router` nor an ancestor of it, and are
//    not router-only. A trunk consumer is eligible unless it is a descendant
//    of `router` (it then runs after it already).
//  - The chain of `router` is `router` and, backwards from it, the producers
//    that are router-only and not routers. Its sources are the tensors the
//    chain reads from outside it, without the window state of `router`, the
//    outputs of other routers and the tensors constants alone determine.
//
// Tier 1: each anchorable source with an eligible trunk consumer is a site,
// with its eligible edges. Tier 2, only when no source has a trunk consumer
// (the router's branch is one output of a layer whose other outputs the trunk
// reads): the same over the other outputs of the layers that produce the
// sources.
//
// Tier 3, for the prefetch of a streamed LUT-MoE layer only (`lut_prefetch`:
// `moe_layers` are then its stream layers, whose inputs 1 and 2 are routing
// uses). The experts of such a layer may take their own input from the tensor
// the router's branch forks from: the router reads the state before the layer
// that mixes it, and so do the experts. The mixer is then on no way to the MoE
// layer. It runs beside the router and the experts, its result meets theirs
// downstream of the MoE layer, and tiers 1 and 2 leave it free to run first.
// With
//  - a layer joining the MoE layers when it is live and a descendant of a live
//    MoE layer,
//  - the bypass consumers of a tensor being its live consumers that are
//    neither `router`, an ancestor of it nor a descendant of it, are not
//    router-only, and are ancestors of a live MoE layer or of a layer that
//    joins them (an eligible trunk consumer is one),
//  - the stem being the tensors that the layers producing the sources read,
//    without the outputs of routers and the tensors constants alone determine,
// each anchorable source or stem tensor with a bypass consumer is a site, with
// its bypass edges. Tier 3 only adds: every site and edge of tiers 1 and 2
// stays.
//
// Rewiring a site's edges to a layer that reads the site's tensor and an
// output of `router` adds no cycle and leaves the ancestors of `router` as
// they are: the tensor of a site is a network input or an output of an
// ancestor of `router`, every new path runs from `router` to a rewired
// consumer, and none of those is an ancestor of `router`. Planning `router`
// again right after that has no site: a live MoE layer downstream of `router`
// makes `router` live before, so the new layer changes which layers are live,
// router-only, on the way to an MoE layer or to a layer that joins them for
// none of the others, and it is a descendant of `router` itself. (Not so
// across routers: behind another router's anchor on the same tensor, the
// first router would be planned an anchor more. Each router is planned once.)
//
// No site, with `skip_reason`: "invalid_graph" (an index out of range, a
// tensor with two producers, a cycle), "no_moe" (an MoE layer that is not
// downstream of `router`, or none that is live), "no_source" (no source),
// "source_not_anchorable" (a source or fork output that the trunk reads is
// not anchorable), "no_trunk_consumer" (the trunk reads no source before the
// router, or is anchored already).
inline RouterAnchorPlan PlanWindowedRouterAnchor(
    const RouterAnchorGraph& graph, const std::vector<int32_t>& router_layers,
    int32_t router, int32_t router_state_input,
    const std::vector<int32_t>& moe_layers, bool lut_prefetch = false) {
  namespace internal = windowed_router_anchor_internal;
  RouterAnchorPlan plan;
  internal::GraphMaps maps;
  const auto is_layer = [&graph](int32_t layer) {
    return layer >= 0 && static_cast<size_t>(layer) < graph.layers.size();
  };
  bool valid = is_layer(router) &&
               graph.anchorable.size() == graph.is_network_output.size();
  for (const int32_t layer : router_layers) valid = valid && is_layer(layer);
  for (const int32_t layer : moe_layers) valid = valid && is_layer(layer);
  if (!valid || !internal::BuildGraphMaps(graph, &maps)) {
    plan.skip_reason = "invalid_graph";
    return plan;
  }
  const int32_t num_layers = static_cast<int32_t>(graph.layers.size());
  const int32_t num_tensors =
      static_cast<int32_t>(graph.is_network_output.size());

  // Live layers, consumers before producers.
  std::vector<uint8_t> live(num_layers, 0);
  for (auto it = maps.order.rbegin(); it != maps.order.rend(); ++it) {
    for (const int32_t output : graph.layers[*it].outputs) {
      if (output < 0 || live[*it]) continue;
      if (graph.is_network_output[output]) live[*it] = 1;
      for (const RouterAnchorEdge& edge : maps.consumers[output]) {
        if (live[edge.layer]) live[*it] = 1;
      }
    }
  }
  // Layers whose outputs constants alone determine, producers first.
  std::vector<uint8_t> constant(num_layers, 0);
  for (const int32_t layer : maps.order) {
    bool all_constant = true;
    for (const int32_t input : graph.layers[layer].inputs) {
      if (input < 0) continue;
      const int32_t producer = maps.producer[input];
      all_constant = all_constant && producer >= 0 && constant[producer];
    }
    constant[layer] = all_constant ? 1 : 0;
  }

  // The router with its ancestors, its descendants, and the ancestors of its
  // live MoE layers.
  std::vector<uint8_t> router_or_ancestor =
      internal::Reach(router, maps.predecessors);
  router_or_ancestor[router] = 1;
  const std::vector<uint8_t> router_descendant =
      internal::Reach(router, maps.successors);
  std::vector<uint8_t> moe_ancestor(num_layers, 0);
  bool all_downstream = true;
  bool has_live_moe = false;
  for (const int32_t moe : moe_layers) {
    all_downstream = all_downstream && router_descendant[moe];
    if (!live[moe]) continue;
    has_live_moe = true;
    const std::vector<uint8_t> ancestors =
        internal::Reach(moe, maps.predecessors);
    for (int32_t layer = 0; layer < num_layers; ++layer) {
      moe_ancestor[layer] |= ancestors[layer];
    }
  }
  if (!all_downstream || !has_live_moe) {
    plan.skip_reason = "no_moe";
    return plan;
  }

  // Router-only layers. Whether a layer is one depends on its consumers
  // alone, so one pass with consumers before producers settles it.
  // A LUT prefetch consumes indices, while its paired stream rereads
  // both indices and weights. These two edges are routing uses, not a
  // fork into the trunk. Keep the edges for reachability and cycle checks.
  std::vector<uint8_t> is_stream(num_layers, 0);
  if (lut_prefetch) {
    for (int32_t moe : moe_layers) is_stream[moe] = 1;
  }
  std::vector<uint8_t> is_router(num_layers, 0);
  std::vector<uint8_t> router_only(num_layers, 0);
  for (const int32_t layer : router_layers) {
    is_router[layer] = 1;
    router_only[layer] = 1;
  }
  for (auto it = maps.order.rbegin(); it != maps.order.rend(); ++it) {
    if (router_only[*it] || !live[*it]) continue;
    bool any_live_consumer = false;
    bool all_router_only = true;
    for (const int32_t output : graph.layers[*it].outputs) {
      if (output < 0) continue;
      for (const RouterAnchorEdge& edge : maps.consumers[output]) {
        if (!live[edge.layer]) continue;
        any_live_consumer = true;
        const bool route = is_stream[edge.layer] &&
                           (edge.input == 1 || edge.input == 2);
        all_router_only = all_router_only && (router_only[edge.layer] || route);
      }
    }
    if (any_live_consumer && all_router_only) router_only[*it] = 1;
  }

  const auto is_trunk_consumer = [&](int32_t layer) {
    return live[layer] && moe_ancestor[layer] && !router_or_ancestor[layer] &&
           !router_only[layer];
  };
  const auto has_trunk_consumer = [&](int32_t tensor) {
    for (const RouterAnchorEdge& edge : maps.consumers[tensor]) {
      if (is_trunk_consumer(edge.layer)) return true;
    }
    return false;
  };
  // In (layer, input) order, as the consumers are.
  const auto eligible_edges = [&](int32_t tensor) {
    std::vector<RouterAnchorEdge> edges;
    for (const RouterAnchorEdge& edge : maps.consumers[tensor]) {
      if (is_trunk_consumer(edge.layer) && !router_descendant[edge.layer]) {
        edges.push_back(edge);
      }
    }
    return edges;
  };

  // The chain of the router.
  std::vector<uint8_t> in_chain(num_layers, 0);
  in_chain[router] = 1;
  std::vector<int32_t> stack = {router};
  while (!stack.empty()) {
    const int32_t layer = stack.back();
    stack.pop_back();
    for (const int32_t input : graph.layers[layer].inputs) {
      if (input < 0) continue;
      const int32_t producer = maps.producer[input];
      if (producer >= 0 && router_only[producer] && !is_router[producer] &&
          !in_chain[producer]) {
        in_chain[producer] = 1;
        stack.push_back(producer);
      }
    }
  }
  // Its sources.
  std::vector<uint8_t> is_source(num_tensors, 0);
  bool has_source = false;
  for (int32_t layer = 0; layer < num_layers; ++layer) {
    if (!in_chain[layer]) continue;
    const auto& inputs = graph.layers[layer].inputs;
    for (int32_t slot = 0; slot < static_cast<int32_t>(inputs.size()); ++slot) {
      const int32_t input = inputs[slot];
      if (input < 0) continue;
      if (layer == router && slot == router_state_input) continue;
      const int32_t producer = maps.producer[input];
      if (producer >= 0 &&
          (in_chain[producer] || is_router[producer] || constant[producer])) {
        continue;
      }
      is_source[input] = 1;
      has_source = true;
    }
  }

  const auto add_sites = [&](const std::vector<uint8_t>& candidates) {
    for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
      if (!candidates[tensor] || !graph.anchorable[tensor]) continue;
      std::vector<RouterAnchorEdge> edges = eligible_edges(tensor);
      if (!edges.empty()) plan.sites.push_back({tensor, std::move(edges)});
    }
  };
  // Tier 1: the sources.
  add_sites(is_source);
  // Tier 2: the other outputs of the layers that produce the sources.
  std::vector<uint8_t> is_fork_output(num_tensors, 0);
  bool trunk_reads_a_source = false;
  for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
    trunk_reads_a_source = trunk_reads_a_source ||
                           (is_source[tensor] && has_trunk_consumer(tensor));
  }
  if (plan.sites.empty() && !trunk_reads_a_source) {
    for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
      if (!is_source[tensor] || maps.producer[tensor] < 0) continue;
      for (const int32_t output : graph.layers[maps.producer[tensor]].outputs) {
        if (output >= 0 && !is_source[output]) is_fork_output[output] = 1;
      }
    }
    add_sites(is_fork_output);
  }
  // Tier 3, for a LUT prefetch: the bypass consumers of the sources and of
  // the stem.
  if (lut_prefetch) {
    // The ancestors of the layers that join the MoE layers.
    std::vector<uint8_t> join_ancestor(num_layers, 0);
    std::vector<int32_t> pending;
    for (const int32_t moe : moe_layers) {
      if (!live[moe]) continue;
      const std::vector<uint8_t> downstream =
          internal::Reach(moe, maps.successors);
      for (int32_t layer = 0; layer < num_layers; ++layer) {
        if (downstream[layer] && live[layer]) pending.push_back(layer);
      }
    }
    while (!pending.empty()) {
      const int32_t layer = pending.back();
      pending.pop_back();
      for (const int32_t producer : maps.predecessors[layer]) {
        if (join_ancestor[producer]) continue;
        join_ancestor[producer] = 1;
        pending.push_back(producer);
      }
    }
    // In (layer, input) order, as the consumers are.
    const auto bypass_edges = [&](int32_t tensor) {
      std::vector<RouterAnchorEdge> edges;
      for (const RouterAnchorEdge& edge : maps.consumers[tensor]) {
        const int32_t layer = edge.layer;
        if (live[layer] && !router_or_ancestor[layer] &&
            !router_descendant[layer] && !router_only[layer] &&
            (moe_ancestor[layer] || join_ancestor[layer])) {
          edges.push_back(edge);
        }
      }
      return edges;
    };
    // The stem.
    std::vector<uint8_t> is_stem(num_tensors, 0);
    for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
      if (!is_source[tensor] || maps.producer[tensor] < 0) continue;
      for (const int32_t input : graph.layers[maps.producer[tensor]].inputs) {
        if (input < 0) continue;
        const int32_t producer = maps.producer[input];
        if (producer >= 0 && (is_router[producer] || constant[producer])) {
          continue;
        }
        is_stem[input] = 1;
      }
    }
    // The sites of tiers 1 and 2 are sorted by tensor, and so is the result.
    // The bypass edges of a site's tensor hold the site's edges, as an
    // eligible trunk consumer is a bypass consumer; a site on a tensor that
    // is neither a source nor of the stem keeps its edges.
    std::vector<RouterAnchorSite> sites;
    size_t planned = 0;
    for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
      std::vector<RouterAnchorEdge> edges;
      if ((is_source[tensor] || is_stem[tensor]) && graph.anchorable[tensor]) {
        edges = bypass_edges(tensor);
      }
      if (planned < plan.sites.size() && plan.sites[planned].tensor == tensor) {
        if (edges.empty()) edges = std::move(plan.sites[planned].edges);
        ++planned;
      }
      if (!edges.empty()) sites.push_back({tensor, std::move(edges)});
    }
    plan.sites = std::move(sites);
  }
  if (!plan.sites.empty()) return plan;

  if (!has_source) {
    plan.skip_reason = "no_source";
    return plan;
  }
  for (int32_t tensor = 0; tensor < num_tensors; ++tensor) {
    if ((is_source[tensor] || is_fork_output[tensor]) &&
        !graph.anchorable[tensor] && has_trunk_consumer(tensor)) {
      plan.skip_reason = "source_not_anchorable";
      return plan;
    }
  }
  plan.skip_reason = "no_trunk_consumer";
  return plan;
}

// Mirrors what the builder does to its network: per site one new layer with
// the inputs {the site's tensor, `trace_tensor`} and one new output tensor,
// which the site's edges then read. Edges that do not read the site's tensor
// are left as they are.
inline void ApplyWindowedRouterAnchor(RouterAnchorGraph* graph,
                                      const RouterAnchorPlan& plan,
                                      int32_t trace_tensor) {
  for (const RouterAnchorSite& site : plan.sites) {
    if (site.tensor < 0 ||
        static_cast<size_t>(site.tensor) >= graph->is_network_output.size()) {
      continue;
    }
    const int32_t anchored =
        static_cast<int32_t>(graph->is_network_output.size());
    graph->is_network_output.push_back(0);
    graph->anchorable.push_back(graph->anchorable[site.tensor]);
    for (const RouterAnchorEdge& edge : site.edges) {
      if (edge.layer < 0 ||
          static_cast<size_t>(edge.layer) >= graph->layers.size()) {
        continue;
      }
      auto& inputs = graph->layers[edge.layer].inputs;
      if (edge.input >= 0 && static_cast<size_t>(edge.input) < inputs.size() &&
          inputs[edge.input] == site.tensor) {
        inputs[edge.input] = anchored;
      }
    }
    graph->layers.push_back({{site.tensor, trace_tensor}, {anchored}});
  }
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WINDOWED_ROUTER_ANCHOR_H_
