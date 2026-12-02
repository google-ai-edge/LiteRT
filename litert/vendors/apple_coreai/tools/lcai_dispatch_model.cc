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

#include "litert/vendors/apple_coreai/tools/lcai_dispatch_model.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/build_stamp.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_serialize.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai {
namespace {

// Maps an LCAI element type (numerically a TFLite `TensorType`) to the LiteRT
// element type of the tensor it binds.
Expected<LiteRtElementType> ToLiteRtElementType(schema::LcaiElementType type) {
  switch (type) {
    case schema::LcaiElementType_FLOAT32:
      return kLiteRtElementTypeFloat32;
    case schema::LcaiElementType_FLOAT16:
      return kLiteRtElementTypeFloat16;
    case schema::LcaiElementType_INT32:
      return kLiteRtElementTypeInt32;
    case schema::LcaiElementType_UINT8:
      return kLiteRtElementTypeUInt8;
    case schema::LcaiElementType_INT64:
      return kLiteRtElementTypeInt64;
    case schema::LcaiElementType_BOOL:
      return kLiteRtElementTypeBool;
    case schema::LcaiElementType_INT16:
      return kLiteRtElementTypeInt16;
    case schema::LcaiElementType_INT8:
      return kLiteRtElementTypeInt8;
    case schema::LcaiElementType_UINT64:
      return kLiteRtElementTypeUInt64;
    case schema::LcaiElementType_UINT32:
      return kLiteRtElementTypeUInt32;
    case schema::LcaiElementType_UINT16:
      return kLiteRtElementTypeUInt16;
    case schema::LcaiElementType_INT4:
      return kLiteRtElementTypeInt4;
    case schema::LcaiElementType_INT2:
      return kLiteRtElementTypeInt2;
  }
  return Error(
      kLiteRtStatusErrorInvalidArgument,
      absl::StrFormat("Unknown LCAI element type %d", static_cast<int>(type)));
}

// `ParseLcaiContainer` rejects ports of higher rank.
static_assert(kLcaiMaxPortRank <= LITERT_TENSOR_MAX_RANK);

// Adds a tensor described by `port` to `subgraph`.
Expected<LiteRtTensorT*> AddPortTensor(LiteRtSubgraphT& subgraph,
                                       absl::string_view function_name,
                                       absl::string_view direction,
                                       const LcaiPortSpec& port) {
  std::vector<int32_t> dims;
  dims.reserve(port.shape.size());
  for (size_t i = 0; i < port.shape.size(); ++i) {
    // `ParseLcaiContainer` guarantees non-negative dimensions.
    if (port.shape[i] > std::numeric_limits<int32_t>::max()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   absl::StrFormat(
                       "Function '%s' %s '%s' has dimension %d = %d, which "
                       "exceeds the 32-bit range of TFLite shapes",
                       function_name, direction, port.name, i, port.shape[i]));
    }
    dims.push_back(static_cast<int32_t>(port.shape[i]));
  }
  LITERT_ASSIGN_OR_RETURN(LiteRtElementType element_type,
                          ToLiteRtElementType(port.element_type));
  LiteRtTensorT& tensor = subgraph.EmplaceTensor();
  tensor.SetName(port.name);
  tensor.SetType(MakeRankedTensorType(element_type, dims));
  return &tensor;
}

// Adds the subgraph, dispatch op and signature of one function to `model`.
// The dispatch op references the asset `asset_id` under the function's name.
Expected<void> AddFunction(LiteRtModelT& model,
                           const LcaiFunctionSpec& function,
                           LiteRtModelT::BufferId asset_id) {
  if (function.outputs.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 absl::StrFormat("Function '%s' has no outputs; a dispatch op "
                                 "must produce at least one tensor",
                                 function.name));
  }
  LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
  subgraph.SetName(function.name);
  LiteRtOpT& dispatch_op = subgraph.EmplaceOp();
  MakeDispatchOp(dispatch_op);

  std::vector<std::string> input_names;
  input_names.reserve(function.inputs.size());
  for (const LcaiPortSpec& port : function.inputs) {
    LITERT_ASSIGN_OR_RETURN(
        LiteRtTensorT * tensor,
        AddPortTensor(subgraph, function.name, "input", port));
    subgraph.Inputs().push_back(tensor);
    internal::AttachInput(tensor, dispatch_op);
    input_names.push_back(port.name);
  }

  std::vector<std::string> output_names;
  output_names.reserve(function.outputs.size());
  for (const LcaiPortSpec& port : function.outputs) {
    LITERT_ASSIGN_OR_RETURN(
        LiteRtTensorT * tensor,
        AddPortTensor(subgraph, function.name, "output", port));
    subgraph.Outputs().push_back(tensor);
    internal::AttachOutput(tensor, dispatch_op);
    output_names.push_back(port.name);
  }

  // The dispatch op's name is the entry point the dispatch runtime looks up
  // in the container's port contract (see `LiteRtDispatchInvocationContextT`).
  model.AttachAssetToOp(&dispatch_op, asset_id, function.name);
  model.EmplaceSignature(&subgraph, std::move(input_names), subgraph.Inputs(),
                         std::move(output_names), subgraph.Outputs(),
                         function.name);
  return {};
}

}  // namespace

Expected<OwningBufferRef<uint8_t>> BuildDispatchModelFromLcai(
    absl::Span<const uint8_t> lcai) {
  if (lcai.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument, "LCAI container is empty");
  }
  // The model owns the container bytes anyway, and the copy is allocated with
  // `new[]`, which satisfies the base-address alignment `ParseLcaiContainer`
  // requires even when `lcai` itself is not aligned.
  OwningBufferRef<uint8_t> container(lcai.data(), lcai.size());
  LITERT_ASSIGN_OR_RETURN(LcaiContainer parsed,
                          ParseLcaiContainer(absl::MakeConstSpan(
                              container.Data(), container.Size())));
  if (parsed.functions.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "LCAI container declares no functions; a dispatch model needs "
                 "the port contract of every function it runs (write the "
                 "container with aimodel_to_lcai)");
  }

  LiteRtModelT model;
  const LiteRtModelT::BufferId asset_id =
      model.Buffers()->RegisterOwnedBuffer(std::move(container));
  for (const LcaiFunctionSpec& function : parsed.functions) {
    LITERT_RETURN_IF_ERROR(AddFunction(model, function, asset_id));
  }

  LITERT_ASSIGN_OR_RETURN(OwningBufferRef<uint8_t> build_stamp,
                          internal::MakeBuildStamp(kAppleCoreAiSocManufacturer,
                                                   kAppleCoreAiSocModel));
  if (const LiteRtStatus status = model.PushMetadata(
          internal::kLiteRtBuildStampKey, std::move(build_stamp));
      status != kLiteRtStatusOk) {
    return Error(status, "Failed to record the build stamp");
  }

  // LCAI requires its base address to be 8-byte aligned; the serializer pads
  // appended bytecode to this alignment relative to the start of the model.
  return internal::SerializeModel(std::move(model), kLcaiAlignment);
}

}  // namespace litert::apple_coreai
