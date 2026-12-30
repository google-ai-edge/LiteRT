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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_TEST_GRAPH_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_TEST_GRAPH_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/lut_op_schema.h"
#include "weight_loader/streaming/stream_packing.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::lut_ops::test {

class Switch {
 public:
  Switch(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      set_ = true;
      previous_ = previous;
    }
    setenv(name, value, 1);
  }
  ~Switch() {
    if (set_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char* name_;
  std::string previous_;
  bool set_ = false;
};

// TopK and a dense LUT mixer read the same activation. The expert op uses
// the mixer's output, but prefetch can run as soon as TopK has the indices.
//
// In the shape of a model whose router and experts read the state before the
// mixer (`model_shape`), every layer but TopK a dense LUT layer or a sum:
//   state = lut_linear(x)
//   read = lut_linear(state)             the router and the experts share it
//   (weights, indices) = TopK(read)
//   projected = lut_linear(read)         the experts' input
//   mixed = lut_linear(... state)        the mixer, kMixerLayers in a chain;
//                                        Linear() is the last
//   written = state + mixed              the mixer's write
//   shared = lut_linear(... written)     the shared expert, kSharedLayers in a
//                                        chain
//   y = shared + lut_moe(projected, indices, weights)
// The mixer is then on no way to the expert op: its result meets the expert
// op's behind it, through the shared expert. That side of the last sum is the
// longer one, as in the model, and an engine without an anchor runs it first:
// the mixer ahead of TopK and the prefetch. No sum reads a sum, so that none
// fuses with the mixer's write.
struct Graph {
  static constexpr int kDim = 64;
  static constexpr int kExperts = 64;
  static constexpr int kTopK = 2;
  static constexpr uint32_t kBuffer = 23;
  // The dense LUT ops of the shape of the model, in op order: the state, the
  // read and the projection, then the mixer, then the shared expert.
  static constexpr int kLayersAheadOfMixer = 3;
  static constexpr int kMixerLayers = 4;
  static constexpr int kSharedLayers = 4;

  weight_loader::streaming::LutMoeRecordLayout layout;
  std::vector<uint8_t> bank, codes, scales;
  int32_t k = kTopK;
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  LiteRtOpT* linear = nullptr;
  LiteRtOpT* moe = nullptr;
  WindowedMoeStreamSourceMap sources;

  LiteRtTensorT& Tensor(const char* name, LiteRtElementType type,
                        std::vector<int32_t> shape) {
    auto& t = sg->EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, std::move(shape)));
    return t;
  }

  // `count` dense LUT layers in a chain from `in`, the output of the last
  // named `name`.
  LiteRtTensorT& AddLinearChain(LiteRtTensorT& in, const char* name, int count,
                                int rows, LiteRtOpT** last_op_out = nullptr) {
    LiteRtTensorT* out = &in;
    for (int i = 1; i < count; ++i) {
      const std::string inner = std::string(name) + "_" + std::to_string(i);
      out = &AddLinear(*out, inner.c_str(), rows);
    }
    return AddLinear(*out, name, rows, last_op_out);
  }

  // A dense LUT layer that halves `in`, its output named `name`.
  LiteRtTensorT& AddLinear(LiteRtTensorT& in, const char* name, int rows,
                           LiteRtOpT** op_out = nullptr) {
    namespace ws = weight_loader::streaming;
    auto& packed = Tensor("codes", kLiteRtElementTypeUInt8, {kDim, kDim});
    auto& scale = Tensor("scale", kLiteRtElementTypeUInt8, {kDim, kDim / 32});
    SetWeightsFromUnownedBuffer(packed.Weights(),
                                BufferRef<uint8_t>(codes.data(), codes.size()));
    SetWeightsFromUnownedBuffer(scale.Weights(),
                                BufferRef<uint8_t>(scales.data(), scales.size()));
    auto& out = Tensor(name, kLiteRtElementTypeFloat32, {rows, kDim});
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflCustom);
    op.SetCustomCode(ws::kLutLinearOp);
    const auto dense = ws::SerializeLutLinear({2, 2, 32, 0.5f, 0, 0});
    op.SetCustomOptions(dense.data(), dense.size());
    ::litert::internal::AttachInput(&in, op);
    ::litert::internal::AttachInput(&packed, op);
    ::litert::internal::AttachInput(&scale, op);
    ::litert::internal::AttachOutput(&out, op);
    if (op_out != nullptr) *op_out = &op;
    return out;
  }

  // a + b, named `name`.
  LiteRtTensorT& AddSum(LiteRtTensorT& a, LiteRtTensorT& b, const char* name,
                        int rows) {
    auto& out = Tensor(name, kLiteRtElementTypeFloat32, {rows, kDim});
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflAdd);
    ::litert::internal::AttachInput(&a, op);
    ::litert::internal::AttachInput(&b, op);
    ::litert::internal::AttachOutput(&out, op);
    tflite::AddOptionsT options;
    options.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(options));
    ::litert::internal::SetTflOptions(op, std::move(u));
    return out;
  }

  void Build(int rows, bool streamed, bool composite = false,
             bool model_shape = false) {
    namespace ws = weight_loader::streaming;
    sg = &model.EmplaceSubgraph();
    auto& x = Tensor("x", kLiteRtElementTypeFloat32, {rows, kDim});
    sg->Inputs().push_back(&x);
    codes.resize(kDim * kDim);
    for (int i = 0; i < kDim; ++i) codes[i * kDim + i] = 0x38;  // E4M3 one.
    scales.assign(kDim * kDim / 32, 127);  // UE8M0 one.
    // What the mixer reads, and what TopK reads.
    LiteRtTensorT* state = &x;
    LiteRtTensorT* read = &x;
    if (model_shape) {
      state = &AddLinear(x, "state", rows);
      read = &AddLinear(*state, "read", rows);
    }
    auto& count = Tensor("k", kLiteRtElementTypeInt32, {1});
    SetWeightsFromUnownedBuffer(count.Weights(),
        BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&k), sizeof(k)));
    auto& values = Tensor("weights", kLiteRtElementTypeFloat32, {rows, kTopK});
    auto& ids = Tensor("indices", kLiteRtElementTypeInt32, {rows, kTopK});
    auto& top = sg->EmplaceOp();
    top.SetOpCode(kLiteRtOpCodeTflTopkV2);
    ::litert::internal::AttachInput(read, top);
    ::litert::internal::AttachInput(&count, top);
    ::litert::internal::AttachOutput(&values, top);
    ::litert::internal::AttachOutput(&ids, top);

    // The input of the expert op: the mixer's output, or in the shape of the
    // model a projection of what TopK reads.
    LiteRtTensorT* projected =
        model_shape ? &AddLinear(*read, "projected", rows) : nullptr;
    auto& mixed = AddLinearChain(*state, "mixed", model_shape ? kMixerLayers : 1,
                                 rows, &linear);
    // In the shape of the model, what the expert op's output is added to: the
    // shared expert, behind the mixer's write.
    LiteRtTensorT* shared = nullptr;
    if (model_shape) {
      auto& written = AddSum(*state, mixed, "written", rows);
      shared = &AddLinearChain(written, "shared", kSharedLayers, rows);
    }

    layout = ws::LutMoeRecordLayout::Canonical(kExperts, kDim, kDim, 1, 2, 32);
    layout.activation_limit = 16;
    bank.resize(layout.bank_bytes());
    ws::SerializeLutMoeBankHeader(layout, bank.data());
    for (int e = 0; e < kExperts; ++e) {
      auto* r = bank.data() + layout.record_offset(e);
      std::fill_n(r + layout.up_codes_offset, layout.up_codes_bytes(), 0x22);
      std::fill_n(r + layout.down_codes_offset, layout.down_codes_bytes(),
                  (1 + e % 4) * 0x11);
      std::fill_n(r + layout.up_scales_offset, layout.up_scales_bytes(), 123);
      std::fill_n(r + layout.down_scales_offset, layout.down_scales_bytes(), 122);
    }
    auto& records = Tensor("bank", kLiteRtElementTypeUInt8,
                           {static_cast<int32_t>(bank.size())});
    SetWeightsFromUnownedBuffer(
        records.Weights(), streamed ? BufferRef<uint8_t>()
                                    : BufferRef<uint8_t>(bank.data(), bank.size()));
    if (streamed) {
      const int id = records.Weights().GetBufferId();
      sources[id] = {kBuffer, id, layout.bank_bytes(), ws::kLutMoeRecordsPackingV1};
    }
    auto& y = Tensor(model_shape ? "experts" : "y", kLiteRtElementTypeFloat32,
                     {rows, kDim});
    moe = &sg->EmplaceOp();
    const auto attrs = ws::SerializeLutMoe({layout, kTopK});
    if (composite) {
      moe->SetOpCode(kLiteRtOpCodeShloComposite);
      tflite::StableHLOCompositeOptionsT options;
      options.name = ws::kLutMoeOp;
      options.composite_attributes = attrs;
      tflite::BuiltinOptions2Union u;
      u.Set(std::move(options));
      ::litert::internal::SetTflOptions2(*moe, std::move(u));
    } else {
      moe->SetOpCode(kLiteRtOpCodeTflCustom);
      moe->SetCustomCode(ws::kLutMoeOp);
      moe->SetCustomOptions(attrs.data(), attrs.size());
    }
    ::litert::internal::AttachInput(model_shape ? projected : &mixed, *moe);
    ::litert::internal::AttachInput(&ids, *moe);
    ::litert::internal::AttachInput(&values, *moe);
    ::litert::internal::AttachInput(&records, *moe);
    ::litert::internal::AttachOutput(&y, *moe);
    sg->Outputs().push_back(model_shape ? &AddSum(*shared, y, "y", rows) : &y);
  }

  compiler::Op Moe() const { return compiler::Op(LrtGetCompilerContext(), moe); }
  compiler::Op Linear() const { return compiler::Op(LrtGetCompilerContext(), linear); }
  compiler::Subgraph Subgraph() const {
    return compiler::Subgraph(LrtGetCompilerContext(), sg);
  }
};

}  // namespace litert::nvidia::lut_ops::test

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_TEST_GRAPH_H_
