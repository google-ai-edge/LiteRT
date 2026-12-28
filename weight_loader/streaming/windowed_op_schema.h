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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_OP_SCHEMA_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_OP_SCHEMA_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"

// The two ops of a sliding-window mixture of experts, and the one parser of
// their attributes that every consumer uses (compiler plugins, CPU kernels,
// tests).
//
// A routed group of a model has a bank of E experts, of which a window of K
// (K < E) is resident. Per token, `odml.windowed_router_select` replaces one
// expert of the window and `odml.windowed_moe` evaluates the K experts of the
// window. The window is explicit state, a tensor that enters and leaves the
// model, so the ops themselves are stateless.
//
//   odml.windowed_router_select
//     in 0   router_logits     float [..., E]; leading dimensions are T rows
//     in 1   window_state_in   int32 [1, K + 1]: K expert ids, then the step
//     out 0  window_state_out  int32 [1, K + 1]: the state after the last row
//     out 1  window_trace      int32 [T, K + 1]: the state after each row
//     out 2  combine_weights   float32 [T, K]
//
//   odml.windowed_moe
//     in 0   z_in              float [..., L]; the same T rows
//     in 1   window_trace      int32 [T, K + 1]
//     in 2   combine_weights   float32 [T, K]
//     in 3   expert_bank       uint8 [E, record_stride], constant
//     out 0  z_out             float [..., L]
//
// Both ops come as a custom op with the name below as its custom code, or as a
// StableHLO composite of that name. Either way the attributes are one
// FlexBuffer map with the keys listed at the two parse functions.
//
// The contract bounds neither K (any 1 <= K < E) nor E (anything that fits
// int32). A backend may decline what it does not support.

namespace weight_loader::streaming {

inline constexpr char kWindowedRouterSelectOp[] = "odml.windowed_router_select";
inline constexpr char kWindowedMoeOp[] = "odml.windowed_moe";

// Attribute keys.
inline constexpr char kAttrNumExperts[] = "num_experts";
inline constexpr char kAttrWindowSize[] = "window_size";
inline constexpr char kAttrCombine[] = "combine";
inline constexpr char kAttrInitialWindowIds[] = "initial_window_ids";
inline constexpr char kAttrLookaheadDistance[] = "lookahead_distance";
inline constexpr char kAttrMaxActiveExperts[] = "max_active_experts";
inline constexpr char kAttrLatentDim[] = "latent_dim";
inline constexpr char kAttrExpertFfwDim[] = "expert_ffw_dim";
inline constexpr char kAttrWeightBits[] = "weight_bits";
inline constexpr char kAttrWeightZeroPointOffset[] = "weight_zero_point_offset";
inline constexpr char kAttrRecordStride[] = "record_stride";
inline constexpr char kAttrRecordAlignment[] = "record_alignment";
inline constexpr char kAttrRecordFormat[] = "record_format";
inline constexpr char kAttrGatePackedOffset[] = "gate_packed_offset";
inline constexpr char kAttrDownPackedOffset[] = "down_packed_offset";
inline constexpr char kAttrGateScaleOffset[] = "gate_scale_offset";
inline constexpr char kAttrDownScaleOffset[] = "down_scale_offset";
inline constexpr char kAttrActivation[] = "activation";
inline constexpr char kAttrActivationQuant[] = "activation_quant";

// Attribute values.
inline constexpr char kCombineSqrtSoftmax[] = "sqrt_softmax";
inline constexpr char kCombineSoftmax[] = "softmax";
inline constexpr char kCombineSigmoid[] = "sigmoid";
inline constexpr char kActivationSilu[] = "silu";
inline constexpr char kActivationQuantNone[] = "none";
inline constexpr char kActivationQuantDynamicInt8[] = "dynamic_int8";

// What `odml.windowed_router_select` computes (windowed_router.h).
struct WindowedRouterParams {
  int32_t num_experts = 0;  // E
  int32_t window_size = 0;  // K, 1 <= K < E
  // T: the rows of router_logits. Not an attribute: the caller sets it from
  // the shape of the operand (SetRouterRowsFromShape()).
  int32_t rows = 1;
  // How the logits of the window become the weights of its experts.
  enum Combine : int32_t {
    kSqrtSoftmax = 0,  // sqrt(softmax): the squares of the weights sum to 1
    kSoftmax = 1,
    kSigmoid = 2,
  } combine = kSqrtSoftmax;
  // The window of a fresh state (step 0): K distinct ids in [0, E). Parsing
  // always fills it; an empty vector stands for 0, 1, ..., K-1.
  std::vector<int32_t> initial_window_ids;
  // Layers between this op and its odml.windowed_moe. Informational.
  int32_t lookahead_distance = 0;
  // 0: every expert of the window is active. M > 0: only the M slots with the
  // largest logits get a weight.
  int32_t max_active_experts = 0;
};

// What `odml.windowed_moe` computes (windowed_moe_reference.h).
struct WindowedMoeParams {
  // E, F, L and where the weights of an expert are in its record.
  ExpertRecordLayout layout;
  int32_t window_size = 0;  // K, 1 <= K < E
  // T: the rows of z_in. Not an attribute (SetMoeRowsFromShape()).
  int32_t rows = 1;
  // Quantization of the activations that enter the two products.
  enum ActivationQuant : int32_t {
    kNone = 0,  // float
    // Each row is rounded to symmetric 8-bit steps of its own largest
    // magnitude before a product, as hybrid fully-connected kernels do.
    kDynamicInt8 = 1,
  } activation_quant = kNone;
};

namespace schema_internal {

inline LiteRtStatus Fail(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return kLiteRtStatusErrorInvalidArgument;
}

// An integer attribute value: an int, or a float with an integral value (some
// exporters write every number as a float).
inline bool AsInteger(const flexbuffers::Reference& ref, int64_t* value) {
  if (ref.IsInt()) {
    *value = ref.AsInt64();
    return true;
  }
  if (ref.IsUInt()) {
    const uint64_t u = ref.AsUInt64();
    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return false;
    }
    *value = static_cast<int64_t>(u);
    return true;
  }
  if (ref.IsFloat()) {
    const double d = ref.AsDouble();
    // Exact for every integer of this magnitude.
    if (!(d >= -9007199254740992.0 && d <= 9007199254740992.0) ||
        d != std::floor(d)) {
      return false;
    }
    *value = static_cast<int64_t>(d);
    return true;
  }
  return false;
}

// Reads the integer attribute `key` into `*value`, which keeps its value if
// the attribute is absent and not required. The value must be in [min, max].
inline LiteRtStatus ReadInt(const flexbuffers::Map& map, const char* op,
                            const char* key, bool required, int64_t min,
                            int64_t max, int64_t* value, bool* present,
                            std::string* error) {
  const flexbuffers::Reference ref = map[key];
  if (present != nullptr) {
    *present = !ref.IsNull();
  }
  if (ref.IsNull()) {
    if (required) {
      return Fail(error,
                  std::string(op) + ": attribute '" + key + "' is required");
    }
    return kLiteRtStatusOk;
  }
  int64_t parsed = 0;
  if (!AsInteger(ref, &parsed)) {
    return Fail(error, std::string(op) + ": attribute '" + key +
                           "' must be an integer");
  }
  if (parsed < min || parsed > max) {
    return Fail(error, std::string(op) + ": attribute '" + key + "' is " +
                           std::to_string(parsed) + ", expected a value in [" +
                           std::to_string(min) + ", " + std::to_string(max) +
                           "]");
  }
  *value = parsed;
  return kLiteRtStatusOk;
}

// Reads the string attribute `key`; `*value` keeps its value if absent.
inline LiteRtStatus ReadString(const flexbuffers::Map& map, const char* op,
                               const char* key, std::string* value,
                               std::string* error) {
  const flexbuffers::Reference ref = map[key];
  if (ref.IsNull()) {
    return kLiteRtStatusOk;
  }
  if (!ref.IsString()) {
    return Fail(error,
                std::string(op) + ": attribute '" + key + "' must be a string");
  }
  const flexbuffers::String string = ref.AsString();
  value->assign(string.c_str(), string.length());
  return kLiteRtStatusOk;
}

// The elements of a vector attribute of any FlexBuffer vector kind.
template <typename Fn>
bool ForEachElement(const flexbuffers::Reference& ref, Fn&& fn) {
  if (ref.IsMap()) {
    return false;
  }
  if (ref.IsTypedVector()) {
    const flexbuffers::TypedVector vector = ref.AsTypedVector();
    for (size_t i = 0; i < vector.size(); ++i) {
      if (!fn(vector[i])) return false;
    }
    return true;
  }
  if (ref.IsFixedTypedVector()) {
    const flexbuffers::FixedTypedVector vector = ref.AsFixedTypedVector();
    for (size_t i = 0; i < vector.size(); ++i) {
      if (!fn(vector[i])) return false;
    }
    return true;
  }
  if (ref.IsUntypedVector()) {
    const flexbuffers::Vector vector = ref.AsVector();
    for (size_t i = 0; i < vector.size(); ++i) {
      if (!fn(vector[i])) return false;
    }
    return true;
  }
  return false;
}

// The root map of an attribute buffer.
inline LiteRtStatus GetAttributeMap(const uint8_t* attrs, size_t attrs_size,
                                    const char* op, flexbuffers::Map* map,
                                    std::string* error) {
  if (attrs == nullptr || attrs_size == 0) {
    return Fail(error, std::string(op) + ": the op has no attributes");
  }
  if (!flexbuffers::VerifyBuffer(attrs, attrs_size)) {
    return Fail(
        error, std::string(op) + ": the attributes are not a valid FlexBuffer");
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(attrs, attrs_size);
  if (!root.IsMap()) {
    return Fail(error,
                std::string(op) + ": the attributes are not a FlexBuffer map");
  }
  *map = root.AsMap();
  return kLiteRtStatusOk;
}

// E and K of either op: any 1 <= K < E, with E anything that fits int32.
inline LiteRtStatus ReadExpertsAndWindow(const flexbuffers::Map& map,
                                         const char* op, int32_t* num_experts,
                                         int32_t* window_size,
                                         std::string* error) {
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  int64_t experts = 0;
  int64_t window = 0;
  if (auto status = ReadInt(map, op, kAttrNumExperts, /*required=*/true, 1,
                            kInt32Max, &experts, nullptr, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (auto status = ReadInt(map, op, kAttrWindowSize, /*required=*/true, 1,
                            kInt32Max, &window, nullptr, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (window >= experts) {
    return Fail(error,
                std::string(op) + ": window_size " + std::to_string(window) +
                    " must be below num_experts " + std::to_string(experts));
  }
  *num_experts = static_cast<int32_t>(experts);
  *window_size = static_cast<int32_t>(window);
  return kLiteRtStatusOk;
}

// Rows of an operand of shape [..., last]: the product of the leading
// dimensions, which must be static and positive.
inline LiteRtStatus RowsFromShape(const int32_t* dims, size_t rank,
                                  int64_t last, const char* op,
                                  const char* operand, int32_t* rows,
                                  std::string* error) {
  if (dims == nullptr || rank == 0) {
    return Fail(error, std::string(op) + ": " + operand + " has no shape");
  }
  if (dims[rank - 1] != last) {
    return Fail(error, std::string(op) + ": the last dimension of " + operand +
                           " is " + std::to_string(dims[rank - 1]) +
                           ", expected " + std::to_string(last));
  }
  int64_t product = 1;
  for (size_t i = 0; i + 1 < rank; ++i) {
    if (dims[i] <= 0) {
      return Fail(error, std::string(op) + ": " + operand +
                             " must have a static shape");
    }
    product *= dims[i];
    if (product > std::numeric_limits<int32_t>::max()) {
      return Fail(error,
                  std::string(op) + ": " + operand + " has too many rows");
    }
  }
  *rows = static_cast<int32_t>(product);
  return kLiteRtStatusOk;
}

}  // namespace schema_internal

// Parses the attributes of `odml.windowed_router_select`:
//
//   num_experts         int, required   E
//   window_size         int, required   K, 1 <= K < E
//   combine             string          "sqrt_softmax" (default), "softmax",
//                                       "sigmoid"
//   initial_window_ids  int vector [K]  distinct ids in [0, E); default
//                                       0, 1, ..., K-1
//   lookahead_distance  int             default 0
//   max_active_experts  int             0 (default, all K), or 1..K
//
// Other keys are ignored. On success `*params` holds the attributes, with
// `initial_window_ids` filled in and `rows` left at 1. Otherwise returns
// kLiteRtStatusErrorInvalidArgument and sets `*error` (if given).
inline LiteRtStatus ParseWindowedRouterSelect(const uint8_t* attrs,
                                              size_t attrs_size,
                                              WindowedRouterParams* params,
                                              std::string* error) {
  namespace si = schema_internal;
  const char* const op = kWindowedRouterSelectOp;
  if (params == nullptr) {
    return si::Fail(error, std::string(op) + ": null params");
  }
  flexbuffers::Map map = flexbuffers::Map::EmptyMap();
  if (auto status = si::GetAttributeMap(attrs, attrs_size, op, &map, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  WindowedRouterParams parsed;
  if (auto status = si::ReadExpertsAndWindow(map, op, &parsed.num_experts,
                                             &parsed.window_size, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  const int32_t num_experts = parsed.num_experts;
  const int32_t window_size = parsed.window_size;

  std::string combine = kCombineSqrtSoftmax;
  if (auto status = si::ReadString(map, op, kAttrCombine, &combine, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (combine == kCombineSqrtSoftmax) {
    parsed.combine = WindowedRouterParams::kSqrtSoftmax;
  } else if (combine == kCombineSoftmax) {
    parsed.combine = WindowedRouterParams::kSoftmax;
  } else if (combine == kCombineSigmoid) {
    parsed.combine = WindowedRouterParams::kSigmoid;
  } else {
    return si::Fail(error,
                    std::string(op) + ": unknown combine '" + combine + "'");
  }

  const flexbuffers::Reference initial = map[kAttrInitialWindowIds];
  if (initial.IsNull()) {
    parsed.initial_window_ids.resize(window_size);
    for (int32_t k = 0; k < window_size; ++k) {
      parsed.initial_window_ids[k] = k;
    }
  } else {
    enum class IdsError { kNone, kNotIntegers, kOutOfRange, kTooMany };
    IdsError ids_error = IdsError::kNone;
    const bool complete =
        si::ForEachElement(initial, [&](const flexbuffers::Reference& ref) {
          int64_t id = 0;
          if (!si::AsInteger(ref, &id)) {
            ids_error = IdsError::kNotIntegers;
            return false;
          }
          if (id < 0 || id >= num_experts) {
            ids_error = IdsError::kOutOfRange;
            return false;
          }
          // A malformed attribute must not grow the vector without bound.
          if (parsed.initial_window_ids.size() >=
              static_cast<size_t>(window_size)) {
            ids_error = IdsError::kTooMany;
            return false;
          }
          parsed.initial_window_ids.push_back(static_cast<int32_t>(id));
          return true;
        });
    if (!complete && ids_error == IdsError::kNone) {
      ids_error = IdsError::kNotIntegers;  // Not a vector at all.
    }
    if (ids_error == IdsError::kNotIntegers) {
      return si::Fail(error, std::string(op) +
                                 ": initial_window_ids must be a vector of "
                                 "integers");
    }
    if (ids_error == IdsError::kOutOfRange) {
      return si::Fail(error, std::string(op) +
                                 ": initial_window_ids must be in [0, "
                                 "num_experts)");
    }
    if (ids_error == IdsError::kTooMany ||
        parsed.initial_window_ids.size() != static_cast<size_t>(window_size)) {
      return si::Fail(error, std::string(op) +
                                 ": initial_window_ids must have window_size "
                                 "= " +
                                 std::to_string(window_size) + " ids");
    }
    std::vector<int32_t> sorted = parsed.initial_window_ids;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
      return si::Fail(
          error, std::string(op) + ": initial_window_ids must be distinct");
    }
  }

  int64_t lookahead = 0;
  if (auto status = si::ReadInt(map, op, kAttrLookaheadDistance,
                                /*required=*/false, 0,
                                std::numeric_limits<int32_t>::max(), &lookahead,
                                nullptr, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  parsed.lookahead_distance = static_cast<int32_t>(lookahead);

  int64_t max_active = 0;
  if (auto status =
          si::ReadInt(map, op, kAttrMaxActiveExperts, /*required=*/false, 0,
                      window_size, &max_active, nullptr, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  parsed.max_active_experts = static_cast<int32_t>(max_active);

  *params = std::move(parsed);
  return kLiteRtStatusOk;
}

// What a consumer of `odml.windowed_moe` accepts beyond the bank that every
// consumer reads.
struct WindowedMoeParseOptions {
  // Whether the consumer reads a bank whose scales are in a table of the bank
  // and not in the records (record_format 2, expert_record_layout.h). A
  // consumer that does not must not get such a layout: it would take the
  // start of the bank for the records.
  bool accept_resident_scales = false;
};

// Parses the attributes of `odml.windowed_moe`:
//
//   num_experts, window_size       int, required   E and K, 1 <= K < E
//   latent_dim, expert_ffw_dim     int, required   L and F
//   weight_bits                    int             2 (default) or 4
//   weight_zero_point_offset       number          default 1.5 for 2 bits,
//                                                  8 for 4 bits
//   record_stride                  int, required   a multiple of
//                                                  record_alignment
//   record_alignment               int             default 4096; a
//                                                  power-of-two multiple of it
//   record_format                  int             1 (default): the scales
//                                                  are in the records. 2:
//                                                  they are in a table of the
//                                                  bank, which a consumer
//                                                  accepts with `options`
//   gate_packed_offset, down_packed_offset, gate_scale_offset,
//   down_scale_offset              int             each defaults to its place
//                                                  in the canonical order of
//                                                  the record format
//   activation                     string          "silu" (default)
//   activation_quant               string          "none" (default) or
//                                                  "dynamic_int8"
//
// Other keys are ignored. On success `*params` holds a layout that passed
// ValidateExpertRecordLayout() (the bank length is the caller's to check),
// with `rows` left at 1. Otherwise returns kLiteRtStatusErrorInvalidArgument
// and sets `*error` (if given).
inline LiteRtStatus ParseWindowedMoe(const uint8_t* attrs, size_t attrs_size,
                                     const WindowedMoeParseOptions& options,
                                     WindowedMoeParams* params,
                                     std::string* error) {
  namespace si = schema_internal;
  const char* const op = kWindowedMoeOp;
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  constexpr int64_t kUint32Max = std::numeric_limits<uint32_t>::max();
  if (params == nullptr) {
    return si::Fail(error, std::string(op) + ": null params");
  }
  flexbuffers::Map map = flexbuffers::Map::EmptyMap();
  if (auto status = si::GetAttributeMap(attrs, attrs_size, op, &map, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  WindowedMoeParams parsed;
  int32_t num_experts = 0;
  if (auto status = si::ReadExpertsAndWindow(map, op, &num_experts,
                                             &parsed.window_size, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  ExpertRecordLayout& layout = parsed.layout;
  layout.num_experts = static_cast<uint32_t>(num_experts);

  const auto read_u32 = [&](const char* key, bool required, int64_t min,
                            int64_t max, uint32_t* value) {
    int64_t wide = *value;
    const LiteRtStatus status =
        si::ReadInt(map, op, key, required, min, max, &wide, nullptr, error);
    if (status == kLiteRtStatusOk) {
      *value = static_cast<uint32_t>(wide);
    }
    return status;
  };
  if (auto status =
          read_u32(kAttrLatentDim, true, 1, kInt32Max, &layout.latent_dim);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (auto status =
          read_u32(kAttrExpertFfwDim, true, 1, kInt32Max, &layout.ffw_dim);
      status != kLiteRtStatusOk) {
    return status;
  }
  layout.weight_bits = 2;
  if (auto status =
          read_u32(kAttrWeightBits, false, 0, kInt32Max, &layout.weight_bits);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (layout.weight_bits != 2 && layout.weight_bits != 4) {
    return si::Fail(error, std::string(op) + ": weight_bits must be 2 or 4");
  }

  layout.weight_zero_point_offset =
      DefaultWeightZeroPointOffset(layout.weight_bits);
  if (const flexbuffers::Reference ref = map[kAttrWeightZeroPointOffset];
      !ref.IsNull()) {
    if (!ref.IsNumeric()) {
      return si::Fail(error, std::string(op) +
                                 ": weight_zero_point_offset must be a number");
    }
    const double value = ref.AsDouble();
    if (!std::isfinite(value) ||
        std::fabs(value) > std::numeric_limits<float>::max()) {
      return si::Fail(
          error, std::string(op) + ": weight_zero_point_offset must be finite");
    }
    layout.weight_zero_point_offset = static_cast<float>(value);
  }

  if (auto status = read_u32(kAttrRecordStride, true, 1, kUint32Max,
                             &layout.record_stride);
      status != kLiteRtStatusOk) {
    return status;
  }
  layout.record_alignment = kMinRecordAlignment;
  if (auto status = read_u32(kAttrRecordAlignment, false, 1, kUint32Max,
                             &layout.record_alignment);
      status != kLiteRtStatusOk) {
    return status;
  }

  // The record format before the offsets: it says which the canonical ones
  // are.
  layout.record_format = kExpertRecordFormatV1;
  if (auto status =
          read_u32(kAttrRecordFormat, false, kExpertRecordFormatV1,
                   kExpertRecordFormatV2, &layout.record_format);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (layout.resident_scales() && !options.accept_resident_scales) {
    return si::Fail(error, std::string(op) +
                               ": record_format 2 (resident scale table) is "
                               "not supported by this consumer");
  }

  // Each offset that the model does not give is the canonical one.
  layout.SetCanonicalOffsets();
  if (auto status = read_u32(kAttrGatePackedOffset, false, 0, kUint32Max,
                             &layout.gate_packed_offset);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (auto status = read_u32(kAttrDownPackedOffset, false, 0, kUint32Max,
                             &layout.down_packed_offset);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (auto status = read_u32(kAttrGateScaleOffset, false, 0, kUint32Max,
                             &layout.gate_scale_offset);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (auto status = read_u32(kAttrDownScaleOffset, false, 0, kUint32Max,
                             &layout.down_scale_offset);
      status != kLiteRtStatusOk) {
    return status;
  }

  std::string activation = kActivationSilu;
  if (auto status =
          si::ReadString(map, op, kAttrActivation, &activation, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (activation != kActivationSilu) {
    return si::Fail(
        error, std::string(op) + ": unknown activation '" + activation + "'");
  }
  std::string activation_quant = kActivationQuantNone;
  if (auto status = si::ReadString(map, op, kAttrActivationQuant,
                                   &activation_quant, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (activation_quant == kActivationQuantNone) {
    parsed.activation_quant = WindowedMoeParams::kNone;
  } else if (activation_quant == kActivationQuantDynamicInt8) {
    parsed.activation_quant = WindowedMoeParams::kDynamicInt8;
  } else {
    return si::Fail(error, std::string(op) + ": unknown activation_quant '" +
                               activation_quant + "'");
  }

  std::string layout_error;
  if (ValidateExpertRecordLayout(layout, /*bank_length=*/0, &layout_error) !=
      kLiteRtStatusOk) {
    return si::Fail(error, std::string(op) + ": " + layout_error);
  }
  *params = std::move(parsed);
  return kLiteRtStatusOk;
}

// ParseWindowedMoe() for a consumer with no options: one that reads the
// scales of an expert in its record, and so fails on record_format 2.
inline LiteRtStatus ParseWindowedMoe(const uint8_t* attrs, size_t attrs_size,
                                     WindowedMoeParams* params,
                                     std::string* error) {
  return ParseWindowedMoe(attrs, attrs_size, WindowedMoeParseOptions(), params,
                          error);
}

// Sets `params->rows` from the shape of router_logits, [..., E]: the product
// of the leading dimensions (1 for a vector). The shape must be static.
inline LiteRtStatus SetRouterRowsFromShape(const int32_t* logits_dims,
                                           size_t logits_rank,
                                           WindowedRouterParams* params,
                                           std::string* error) {
  return schema_internal::RowsFromShape(
      logits_dims, logits_rank, params->num_experts, kWindowedRouterSelectOp,
      "router_logits", &params->rows, error);
}

// Sets `params->rows` from the shape of z_in, [..., L].
inline LiteRtStatus SetMoeRowsFromShape(const int32_t* z_dims, size_t z_rank,
                                        WindowedMoeParams* params,
                                        std::string* error) {
  return schema_internal::RowsFromShape(
      z_dims, z_rank, params->layout.latent_dim, kWindowedMoeOp, "z_in",
      &params->rows, error);
}

// The attributes of `odml.windowed_router_select` for `params`, as the
// FlexBuffer map that ParseWindowedRouterSelect() reads: for exporters and
// tests. Every attribute is written.
inline std::vector<uint8_t> SerializeWindowedRouterSelect(
    const WindowedRouterParams& params) {
  flexbuffers::Builder builder;
  builder.Map([&]() {
    builder.Int(kAttrNumExperts, params.num_experts);
    builder.Int(kAttrWindowSize, params.window_size);
    builder.String(kAttrCombine,
                   params.combine == WindowedRouterParams::kSoftmax
                       ? kCombineSoftmax
                   : params.combine == WindowedRouterParams::kSigmoid
                       ? kCombineSigmoid
                       : kCombineSqrtSoftmax);
    if (!params.initial_window_ids.empty()) {
      builder.Vector(kAttrInitialWindowIds, [&]() {
        for (const int32_t id : params.initial_window_ids) {
          builder.Int(id);
        }
      });
    }
    builder.Int(kAttrLookaheadDistance, params.lookahead_distance);
    builder.Int(kAttrMaxActiveExperts, params.max_active_experts);
  });
  builder.Finish();
  return builder.GetBuffer();
}

// The attributes of `odml.windowed_moe` for `params`, as the FlexBuffer map
// that ParseWindowedMoe() reads. Every attribute is written, except
// record_format when it is 1: the attributes of such a layout are the bytes
// they were before there was a second format.
inline std::vector<uint8_t> SerializeWindowedMoe(
    const WindowedMoeParams& params) {
  const ExpertRecordLayout& layout = params.layout;
  flexbuffers::Builder builder;
  builder.Map([&]() {
    builder.Int(kAttrNumExperts, layout.num_experts);
    builder.Int(kAttrWindowSize, params.window_size);
    builder.Int(kAttrLatentDim, layout.latent_dim);
    builder.Int(kAttrExpertFfwDim, layout.ffw_dim);
    builder.Int(kAttrWeightBits, layout.weight_bits);
    builder.Float(kAttrWeightZeroPointOffset, layout.weight_zero_point_offset);
    builder.Int(kAttrRecordStride, layout.record_stride);
    builder.Int(kAttrRecordAlignment, layout.record_alignment);
    if (layout.record_format != kExpertRecordFormatV1) {
      builder.Int(kAttrRecordFormat, layout.record_format);
    }
    builder.Int(kAttrGatePackedOffset, layout.gate_packed_offset);
    builder.Int(kAttrDownPackedOffset, layout.down_packed_offset);
    builder.Int(kAttrGateScaleOffset, layout.gate_scale_offset);
    builder.Int(kAttrDownScaleOffset, layout.down_scale_offset);
    builder.String(kAttrActivation, kActivationSilu);
    builder.String(kAttrActivationQuant,
                   params.activation_quant == WindowedMoeParams::kDynamicInt8
                       ? kActivationQuantDynamicInt8
                       : kActivationQuantNone);
  });
  builder.Finish();
  return builder.GetBuffer();
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_WINDOWED_OP_SCHEMA_H_
