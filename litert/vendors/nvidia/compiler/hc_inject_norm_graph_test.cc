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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/hyper_connection_plugin.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/hc_inject_norm_reference.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

namespace ref = litert::nvidia::hc_inject_norm_reference;

struct GraphHelper {
  LiteRtModelT model;
  LiteRtSubgraphT* sg = nullptr;
  int id = 0;

  GraphHelper() : sg(&model.EmplaceSubgraph()) {}

  std::string Next(const std::string& p) {
    return p + "_" + std::to_string(id++);
  }

  LiteRtTensorT& MakeTensor(const std::string& name, LiteRtElementType type,
                            std::vector<int32_t> dims) {
    auto& t = sg->EmplaceTensor();
    t.SetName(name);
    t.SetType(MakeRankedTensorType(type, std::move(dims)));
    return t;
  }

  LiteRtTensorT& MakeInput(const std::string& name, std::vector<int32_t> dims) {
    auto& t = MakeTensor(name, kLiteRtElementTypeFloat32, std::move(dims));
    sg->Inputs().push_back(&t);
    return t;
  }

  LiteRtTensorT& MakeFloatConst(const std::string& name,
                                std::vector<int32_t> dims,
                                const std::vector<float>& vals) {
    auto& t = MakeTensor(name, kLiteRtElementTypeFloat32, std::move(dims));
    std::vector<uint8_t> bytes(vals.size() * sizeof(float));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    SetWeightsFromOwnedBuffer(
        t.Weights(),
        litert::OwningBufferRef<uint8_t>(
            static_cast<const uint8_t*>(bytes.data()), bytes.size()));
    return t;
  }

  LiteRtTensorT& MakeInt32Const(const std::string& name,
                                const std::vector<int32_t>& vals) {
    auto& t = MakeTensor(name, kLiteRtElementTypeInt32,
                         {static_cast<int32_t>(vals.size())});
    std::vector<uint8_t> bytes(vals.size() * sizeof(int32_t));
    std::memcpy(bytes.data(), vals.data(), bytes.size());
    SetWeightsFromOwnedBuffer(
        t.Weights(),
        litert::OwningBufferRef<uint8_t>(
            static_cast<const uint8_t*>(bytes.data()), bytes.size()));
    return t;
  }

  LiteRtTensorT& AddReshape(LiteRtTensorT& in, std::vector<int32_t> dims) {
    auto& sh = MakeInt32Const(Next("sh"), dims);
    auto& out =
        MakeTensor(Next("r"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&sh, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  LiteRtTensorT& AddLogistic(LiteRtTensorT& in, std::vector<int32_t> dims) {
    auto& out =
        MakeTensor(Next("sig"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflLogistic);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  LiteRtTensorT& AddMul(LiteRtTensorT& a, LiteRtTensorT& b,
                        std::vector<int32_t> dims) {
    auto& out =
        MakeTensor(Next("mul"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflMul);
    litert::internal::AttachInput(&a, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachOutput(&out, op);
    tflite::MulOptionsT opts;
    opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    return out;
  }

  LiteRtTensorT& AddAdd(LiteRtTensorT& a, LiteRtTensorT& b,
                        std::vector<int32_t> dims) {
    auto& out =
        MakeTensor(Next("add"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflAdd);
    litert::internal::AttachInput(&a, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachOutput(&out, op);
    tflite::AddOptionsT opts;
    opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    return out;
  }

  LiteRtTensorT& AddSlice(LiteRtTensorT& in, const std::vector<int32_t>& begin,
                          const std::vector<int32_t>& size,
                          std::vector<int32_t> out_dims) {
    auto& b = MakeInt32Const(Next("b"), begin);
    auto& s = MakeInt32Const(Next("s"), size);
    auto& out =
        MakeTensor(Next("sl"), kLiteRtElementTypeFloat32, std::move(out_dims));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSlice);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachInput(&s, op);
    litert::internal::AttachOutput(&out, op);
    return out;
  }

  LiteRtTensorT& AddRmsNorm(LiteRtTensorT& x, std::vector<int32_t> dims,
                            float eps, int32_t width) {
    auto& out =
        MakeTensor(Next("rn"), kLiteRtElementTypeFloat32, std::move(dims));
    auto& w =
        MakeFloatConst(Next("rn_w"), {width}, std::vector<float>(width, 1.0f));
    auto& op = sg->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    litert::internal::AttachInput(&x, op);
    litert::internal::AttachInput(&w, op);
    litert::internal::AttachOutput(&out, op);
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Float("epsilon", eps); });
    fbb.Finish();
    tflite::StableHLOCompositeOptionsT opts;
    opts.name = "odml.rms_norm";
    opts.decomposition_subgraph_index = -1;
    opts.composite_attributes = fbb.GetBuffer();
    tflite::BuiltinOptions2Union u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions2(op, std::move(u));
    return out;
  }
};

std::vector<float> MakePattern(size_t n, float scale, int32_t phase) {
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    const float v =
        scale *
        std::sin(static_cast<float>(static_cast<int32_t>(i) + phase) * 0.37f);
    out[i] = ref::RoundBf16(v);
  }
  return out;
}

std::vector<uint16_t> ToBf16(const std::vector<float>& vals) {
  std::vector<uint16_t> out(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) {
    out[i] = ref::FloatToBf16Bits(vals[i]);
  }
  return out;
}

#ifdef HC_INJECT_NORM_SWITCH_OFF
int32_t Bf16UlpDiff(float a, float b) {
  const auto ord = [](uint16_t bits) -> int32_t {
    const int32_t s = static_cast<int32_t>(bits);
    return (bits & 0x8000u) ? (0x8000 - (s & 0x7fff)) : (0x8000 + s);
  };
  return std::abs(ord(ref::FloatToBf16Bits(a)) - ord(ref::FloatToBf16Bits(b)));
}
#endif

void RunAndVerify(LiteRtSubgraphT* sg,
                  const std::vector<std::vector<float>>& host_inputs,
                  const std::vector<std::vector<uint16_t>>& expected_bf16,
                  bool test_graph_capture) {
  EnsureHyperConnectionPluginRegistered();
  auto built = BuildTensorRtEngine(
      litert::compiler::Subgraph(LrtGetCompilerContext(), sg));
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();

  TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);

  std::unique_ptr<nvinfer1::IEngineInspector> inspector(
      engine->createEngineInspector());
  ASSERT_NE(inspector, nullptr);
  const std::string info = inspector->getEngineInformation(
      nvinfer1::LayerInformationFormat::kONELINE);
  const bool has_plugin =
      info.find("cuda_hc_inject_norm_") != std::string::npos;
#ifdef HC_INJECT_NORM_SWITCH_OFF
  EXPECT_FALSE(has_plugin) << info;
#else
  EXPECT_TRUE(has_plugin) << info;
#endif

  std::unique_ptr<nvinfer1::IExecutionContext> ctx(
      engine->createExecutionContext());
  ASSERT_NE(ctx, nullptr);

  ASSERT_EQ(built->input_names.size(), host_inputs.size());
  ASSERT_EQ(built->output_names.size(), expected_bf16.size());
  std::vector<void*> d_in(host_inputs.size(), nullptr);
  std::vector<void*> d_out(expected_bf16.size(), nullptr);
  for (size_t i = 0; i < host_inputs.size(); ++i) {
    const size_t bytes = host_inputs[i].size() * sizeof(float);
    ASSERT_EQ(cudaMalloc(&d_in[i], bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in[i], host_inputs[i].data(), bytes,
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_TRUE(ctx->setTensorAddress(built->input_names[i].c_str(), d_in[i]));
  }
  for (size_t o = 0; o < expected_bf16.size(); ++o) {
    const size_t bytes = expected_bf16[o].size() * sizeof(float);
    ASSERT_EQ(cudaMalloc(&d_out[o], bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_out[o], 0, bytes), cudaSuccess);
    ASSERT_TRUE(
        ctx->setTensorAddress(built->output_names[o].c_str(), d_out[o]));
  }

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_TRUE(ctx->enqueueV3(stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<std::vector<float>> first_outputs(expected_bf16.size());
  for (size_t o = 0; o < expected_bf16.size(); ++o) {
    first_outputs[o].resize(expected_bf16[o].size());
    ASSERT_EQ(cudaMemcpy(first_outputs[o].data(), d_out[o],
                         expected_bf16[o].size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (size_t i = 0; i < expected_bf16[o].size(); ++i) {
      const float exp_f = ref::Bf16BitsToFloat(expected_bf16[o][i]);
#ifdef HC_INJECT_NORM_SWITCH_OFF
      EXPECT_LE(Bf16UlpDiff(first_outputs[o][i], exp_f), 2)
          << "out=" << o << " idx=" << i;
#else
      EXPECT_EQ(ref::FloatToBf16Bits(first_outputs[o][i]), expected_bf16[o][i])
          << "out=" << o << " idx=" << i << " got=" << first_outputs[o][i]
          << " exp=" << exp_f;
#endif
    }
  }

  if (test_graph_capture) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    ASSERT_TRUE(ctx->enqueueV3(stream));
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, /*flags=*/0), cudaSuccess);
    for (size_t o = 0; o < d_out.size(); ++o) {
      ASSERT_EQ(
          cudaMemsetAsync(d_out[o], 0, expected_bf16[o].size() * sizeof(float),
                          stream),
          cudaSuccess);
    }
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t o = 0; o < expected_bf16.size(); ++o) {
      std::vector<float> replayed(expected_bf16[o].size());
      ASSERT_EQ(
          cudaMemcpy(replayed.data(), d_out[o], replayed.size() * sizeof(float),
                     cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_EQ(replayed, first_outputs[o]);
    }
    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  for (void* p : d_out) ASSERT_EQ(cudaFree(p), cudaSuccess);
  for (void* p : d_in) ASSERT_EQ(cudaFree(p), cudaSuccess);
}

TEST(HcInjectNormGraphTest, AttentionInjectSliceAndGroupedNorm) {
  constexpr int32_t kRows = 1;
  constexpr int32_t kStreams = 4;
  constexpr int32_t kWidth = 64;
  constexpr int32_t kStride = 68;
  constexpr int32_t kOffset = 64;
  constexpr float kEps = 1e-6f;

  GraphHelper g;
  auto& h_in = g.MakeInput("h_in", {1, kRows, kStreams, kWidth});
  auto& sub = g.MakeInput("sub", {1, kRows, kWidth});
  auto& down_inj = g.MakeInput("down_inj", {1, kRows, kStride});

  auto& l_slice = g.AddSlice(down_inj, {0, 0, kOffset}, {1, kRows, kStreams},
                             {1, kRows, kStreams});
  auto& sig = g.AddLogistic(l_slice, {1, kRows, kStreams});
  auto& two = g.MakeFloatConst("two", {1}, {2.0f});
  auto& gate = g.AddReshape(g.AddMul(sig, two, {1, kRows, kStreams}),
                            {1, kRows, kStreams, 1});
  auto& sub_r = g.AddReshape(sub, {1, kRows, 1, kWidth});
  auto& inj = g.AddMul(sub_r, gate, {1, kRows, kStreams, kWidth});
  auto& h_out = g.AddAdd(h_in, inj, {1, kRows, kStreams, kWidth});

  auto& rn = g.AddRmsNorm(h_out, {1, kRows, kStreams, kWidth}, kEps, kWidth);
  auto& rn_flat = g.AddReshape(rn, {1, kRows, kStreams * kWidth});
  const std::vector<float> scale_vals = MakePattern(kStreams * kWidth, 1.5f, 9);
  auto& scale = g.MakeFloatConst("scale", {kStreams * kWidth}, scale_vals);
  auto& z = g.AddMul(rn_flat, scale, {1, kRows, kStreams * kWidth});

  g.sg->Outputs().push_back(&h_out);
  g.sg->Outputs().push_back(&z);

  const std::vector<float> h_vals =
      MakePattern(kRows * kStreams * kWidth, 1.2f, 1);
  const std::vector<float> sub_vals = MakePattern(kRows * kWidth, 0.9f, 3);
  const std::vector<float> down_vals = MakePattern(kRows * kStride, 1.7f, 5);
  const auto h_b = ToBf16(h_vals);
  const auto sub_b = ToBf16(sub_vals);
  const auto down_b = ToBf16(down_vals);
  const auto sc_b = ToBf16(scale_vals);

  ref::Params rp;
  rp.rows = kRows;
  rp.streams = kStreams;
  rp.width = kWidth;
  rp.inject = 1;
  rp.norm = true;
  rp.logits_stride = kStride;
  rp.logits_offset = kOffset;
  rp.eps = kEps;
  std::vector<uint16_t> exp_h(h_b.size());
  std::vector<uint16_t> exp_z(h_b.size());
  ref::Eval(rp, h_b.data(), sub_b.data(), nullptr, nullptr, down_b.data(),
            sc_b.data(), exp_h.data(), exp_z.data());

  RunAndVerify(g.sg, {h_vals, sub_vals, down_vals}, {exp_h, exp_z},
               /*test_graph_capture=*/true);
}

TEST(HcInjectNormGraphTest, MoeSharedGateInjectAndGroupedNormPrefill) {
  constexpr int32_t kRows = 8;
  constexpr int32_t kStreams = 4;
  constexpr int32_t kWidth = 64;
  constexpr float kEps = 1e-6f;

  GraphHelper g;
  auto& h_in = g.MakeInput("h_in", {1, kRows, kStreams, kWidth});
  auto& experts = g.MakeInput("experts", {1, kRows, kWidth});
  auto& shared = g.MakeInput("shared", {1, kRows, kWidth});
  auto& gate_logit = g.MakeInput("gate_logit", {1, kRows, 1});
  auto& logits = g.MakeInput("logits", {1, kRows, kStreams});

  auto& g_sig = g.AddLogistic(gate_logit, {1, kRows, 1});
  auto& gated_sh = g.AddMul(g_sig, shared, {1, kRows, kWidth});
  auto& sub = g.AddAdd(experts, gated_sh, {1, kRows, kWidth});

  auto& sig = g.AddLogistic(logits, {1, kRows, kStreams});
  auto& two = g.MakeFloatConst("two", {1}, {2.0f});
  auto& gate = g.AddReshape(g.AddMul(sig, two, {1, kRows, kStreams}),
                            {1, kRows, kStreams, 1});
  auto& sub_r = g.AddReshape(sub, {1, kRows, 1, kWidth});
  auto& inj = g.AddMul(sub_r, gate, {1, kRows, kStreams, kWidth});
  auto& h_out = g.AddAdd(h_in, inj, {1, kRows, kStreams, kWidth});

  auto& rn = g.AddRmsNorm(h_out, {1, kRows, kStreams, kWidth}, kEps, kWidth);
  const std::vector<float> scale_vals = MakePattern(kStreams * kWidth, 1.3f, 7);
  auto& scale = g.MakeFloatConst("scale", {kStreams, kWidth}, scale_vals);
  auto& z = g.AddMul(rn, scale, {1, kRows, kStreams, kWidth});

  g.sg->Outputs().push_back(&h_out);
  g.sg->Outputs().push_back(&z);

  const std::vector<float> h_vals =
      MakePattern(kRows * kStreams * kWidth, 1.1f, 2);
  const std::vector<float> exp_vals = MakePattern(kRows * kWidth, 0.8f, 4);
  const std::vector<float> sh_vals = MakePattern(kRows * kWidth, 0.7f, 6);
  const std::vector<float> gl_vals = MakePattern(kRows, 2.0f, 8);
  const std::vector<float> l_vals = MakePattern(kRows * kStreams, 1.5f, 10);

  const auto h_b = ToBf16(h_vals);
  const auto e_b = ToBf16(exp_vals);
  const auto sh_b = ToBf16(sh_vals);
  const auto l_b = ToBf16(l_vals);
  const auto sc_b = ToBf16(scale_vals);

  ref::Params rp;
  rp.rows = kRows;
  rp.streams = kStreams;
  rp.width = kWidth;
  rp.inject = 2;
  rp.norm = true;
  rp.logits_stride = kStreams;
  rp.logits_offset = 0;
  rp.eps = kEps;
  std::vector<uint16_t> exp_h(h_b.size());
  std::vector<uint16_t> exp_z(h_b.size());
  ref::Eval(rp, h_b.data(), e_b.data(), sh_b.data(), gl_vals.data(), l_b.data(),
            sc_b.data(), exp_h.data(), exp_z.data());

  RunAndVerify(g.sg, {h_vals, exp_vals, sh_vals, gl_vals, l_vals},
               {exp_h, exp_z}, /*test_graph_capture=*/false);
}

}  // namespace
}  // namespace litert::nvidia
