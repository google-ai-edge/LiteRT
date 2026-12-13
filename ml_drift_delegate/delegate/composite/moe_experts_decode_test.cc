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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <ios>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"

#ifdef MOE_EXECUTE_METAL
#include "ml_drift/metal/testing/test_util.h"  // from @ml_drift
#endif

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::DataType;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::Layout;
using ::ml_drift::OHWI;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::ir::IrTensor;
using Attr = ir::MoeExpertsAttributes;

struct Model {
  int experts, routes, hidden, intermediate, gate_block;
  Attr::Activation activation;
  int down_block = gate_block;
};

// The CPU target assembles both complete graphs without allocating weights.
// On the Mac the identical graph builder uploads seeded packed constants.
void Build(const GpuInfo& gpu, const Model& m, CalculationsPrecision precision,
           bool fused, bool upload, bool raw, uint32_t seed, GpuModel* model,
           int op_id = 0, bool external_output = false) {
  GpuModelBuilder builder(gpu, {}, precision, TensorStorageType::kBuffer);
  const auto dtype = ::ml_drift::DeduceDataTypeFromPrecision(precision);
  ::ml_drift::ir::IrModel layer;
  auto ir_tensor = [&](const GpuModelBuilder::TensorHandle& handle) {
    auto* t = layer.add_tensor(handle.tensor_desc);
    EXPECT_EQ(t->id, handle.id);
    return *t;
  };
  auto src = ir_tensor(builder.AddTensor(BHWC(1, 1, 1, m.hidden), dtype));
  auto routes = ir_tensor(builder.AddTensor(BHWC(1, 1, 1, m.routes), dtype));
  auto dst = ir_tensor(builder.AddTensor(BHWC(1, 1, 1, m.hidden), dtype));
  std::mt19937 random(seed);
  ::ml_drift::TensorInt32 ids_cpu;
  ids_cpu.shape = BHWC(1, 1, 1, m.routes);
  for (int r = 0; r < m.routes; ++r) {
    ids_cpu.data.push_back(r < 2 ? m.experts - 1
                                 : static_cast<int>(random() % m.experts));
  }
  TensorDescriptor id_desc(DataType::kInt32, TensorStorageType::kBuffer,
                           Layout::kHWC);
  id_desc.UploadData(ids_cpu);
  auto ids = ir_tensor(builder.AddConstantTensor(std::move(id_desc)));
  TensorFloat32 multiplier;
  multiplier.shape = BHWC(1, 1, 1, m.experts);
  for (int e = 0; e < m.experts; ++e)
    multiplier.data.push_back(0.5f + (e % 17) / 16.0f);
  auto scales = ir_tensor(builder.AddConstantTensor(multiplier, dtype));
  Attr attr;
  attr.model_dim = m.hidden;
  attr.hidden_dim = m.intermediate;
  attr.num_experts = m.experts;
  attr.num_active_experts = m.routes;
  attr.weight_type = Attr::WeightType::kInt4;
  attr.activation = m.activation;
  TfLiteTensor scale_types[3]{};
  TfLiteContext context{};
  context.tensors = scale_types;
  context.tensors_size = 3;
  for (auto& t : scale_types) t.type = fused ? kTfLiteFloat16 : kTfLiteFloat32;

  auto weight = [&](int out, int in) {
    const int bytes = m.experts * out * in / 2;
    TensorDescriptor desc(raw ? DataType::kInt4 : DataType::kUint8,
                          TensorStorageType::kBuffer, Layout::kLinear);
    desc.SetBHWCShape(BHWC(1, 1, 1, bytes));
    if (upload) {
      std::vector<uint8_t> data(bytes);
      for (int i = 0; i < bytes; i += 4) {
        uint32_t bits = random();
        std::memcpy(data.data() + i, &bits, sizeof(bits));
      }
      desc.SetData(std::move(data));
    }
    return ir_tensor(builder.AddConstantTensor(std::move(desc)));
  };
  auto scale = [&](int out, int in, int block, ir::MoeScaleTensor* shape) {
    shape->shape = OHWI(out, m.experts, 1, in / block);
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
    desc.SetBHWCShape(BHWC(1, m.experts, out / 4, 4 * (in / block)));
    if (raw || upload) {
      ir::MoeScaleTensor logical;
      logical.shape = shape->shape;
      logical.data.resize(logical.shape.DimensionsProduct());
      for (float& s : logical.data) {
        s = (1024 + random() % 1024) * (in >= 1024 ? 0x1p-18f : 0x1p-17f);
      }
      if (raw) {
        // Seven-input IR form embeds the scales in the attributes.
        *shape = std::move(logical);
        return IrTensor(0);
      }
      desc = ::ml_drift::ScaleOrZeroPointToTensorDesc(gpu, logical, dtype);
    }
    return ir_tensor(builder.AddConstantTensor(std::move(desc)));
  };
  auto gate = weight(m.intermediate, m.hidden);
  auto gs = scale(m.intermediate, m.hidden, m.gate_block,
                  &attr.ff_gate_scale.emplace());
  auto up = weight(m.intermediate, m.hidden);
  auto us =
      scale(m.intermediate, m.hidden, m.gate_block, &attr.ff1_scale.emplace());
  auto down = weight(m.hidden, m.intermediate);
  auto ds = scale(m.hidden, m.intermediate, m.down_block,
                  &attr.linear_scale.emplace());
  attr.ff_gate_scale->id = 0;
  attr.ff1_scale->id = 1;
  attr.linear_scale->id = 2;
  // Keep the model's routed op number for the 40-layer selection fixture.
  while (layer.ops().size() < op_id) layer.add_op();
  auto& node = *layer.add_op();
  node.name = "moe_experts";
  node.attr = std::move(attr);
  std::vector<const IrTensor*> inputs = {&src, &routes, &ids};
  if (raw) {
    inputs.insert(inputs.end(), {&gate, &up, &down, &scales});
  } else {
    inputs.insert(inputs.end(), {&gate, &gs, &up, &us, &down, &ds, &scales});
  }
  ::ml_drift::CreateGpuModelInfo info;
  info.precision = precision;
  info.storage_type = TensorStorageType::kBuffer;
  for (auto* input : inputs) layer.AddConsumer(input->id, node.id);
  layer.SetProducer(dst.id, node.id);
  layer.add_input(src.id);
  layer.add_input(routes.id);
  if (external_output) {
    layer.add_output(dst.id);
  } else {
    auto* next = layer.add_op();
    next->name = "softmax";
    layer.AddConsumer(dst.id, next->id);
    auto* result = layer.add_tensor(dst.desc);
    layer.SetProducer(result->id, next->id);
    layer.add_output(result->id);
  }
  ir::MetalMoeOpSelector selector(&info, &gpu, &context);
  absl::flat_hash_set<::ml_drift::ir::IrOpId> consumed;
  ASSERT_FALSE(
      selector.GPUSubgraphFromIrModel(layer, node.id, {}, &consumed, &builder)
          .ok());
  ABSL_ASSERT_OK(
      selector.GPUOperationFromNode({}, inputs, {&dst}, node, &builder));
  ABSL_ASSERT_OK(builder.GetGpuModel(
      std::vector<::ml_drift::ValueId>{
          static_cast<::ml_drift::ValueId>(src.id),
          static_cast<::ml_drift::ValueId>(routes.id)},
      {static_cast<::ml_drift::ValueId>(dst.id)}, model));
  // Observe hidden after linking so the test does not change either epilogue.
  if (fused && !external_output) {
    ASSERT_EQ(model->nodes.size(), 2);
    EXPECT_TRUE(absl::StrContains(model->nodes[0].name, "moe_decode_gate_up"));
    EXPECT_TRUE(
        absl::StrContains(model->nodes[1].name, "moe_decode_down_combine"));
    ASSERT_EQ(model->nodes[1].inputs.front(), model->nodes[0].outputs.front());
    model->output_ids_and_refs.emplace_back(model->nodes[0].outputs.front(), 1);
  } else {
    int fc_count = 0;
    for (const auto& n : model->nodes) {
      if (absl::StrContains(n.name, "fc1x1_uint4_batch_ids") &&
          ++fc_count == 3) {
        model->output_ids_and_refs.emplace_back(n.inputs.front(), 1);
      }
    }
    ASSERT_EQ(fc_count, 3);
    EXPECT_TRUE(absl::StrContains(model->nodes.back().name,
                                  "moe_scale_with_batch_ids"));
  }
}

GpuInfo DecodeTestGpu() {
  GpuInfo gpu;
  ::ml_drift::GetGpuInfoFromDeviceDescription("Apple M4 Max",
                                              ::ml_drift::GpuApi::kMetal, &gpu);
  gpu.metal_info.buffer_max_size = 1ull << 30;
  gpu.metal_info.max_work_group_size_x = gpu.metal_info.max_work_group_size_y =
      1024;
  gpu.metal_info.max_work_group_size_z = 64;
  return gpu;
}

void Compare(const Model& m, CalculationsPrecision precision, bool raw = false,
             uint32_t seed = 8727) {
  SCOPED_TRACE(::testing::Message()
               << "H=" << m.hidden << " I=" << m.intermediate
               << " gate/up=" << m.gate_block << " down=" << m.down_block
               << " seed=" << seed << " " << ::ml_drift::ToString(precision));
#ifdef MOE_EXECUTE_METAL
  ::ml_drift::metal::MetalExecutionEnvironment env;
  auto* execution = &env;
  const auto& gpu = env.GetGpuInfo();
#else
  const GpuInfo gpu = DecodeTestGpu();
  ::ml_drift::TestExecutionEnvironment* execution = nullptr;
#endif
  std::vector<TensorFloat32> inputs(2);
  inputs[0].shape = BHWC(1, 1, 1, m.hidden);
  std::mt19937 random(seed ^ 0xa21b99u);
  std::uniform_real_distribution<float> token(-1.0f, 1.0f);
  for (int i = 0; i < m.hidden; ++i) inputs[0].data.push_back(token(random));
  inputs[1].shape = BHWC(1, 1, 1, m.routes);
  std::uniform_real_distribution<float> weight(0.0f, 1.0f);
  for (int r = 0; r < m.routes; ++r) inputs[1].data.push_back(weight(random));
  std::vector<uint32_t> expected[2];
  for (int fused = 0; fused < 2; ++fused) {
    GpuModel graph;
    ASSERT_NO_FATAL_FAILURE(Build(gpu, m, precision, fused,
                                  execution != nullptr, raw, seed, &graph));
    if (execution) {
      TensorFloat32 output, hidden;
      ABSL_ASSERT_OK(execution->ExecuteGpuModel(
          inputs, std::vector<TensorFloat32*>{&output, &hidden}, &graph));
      ASSERT_EQ(graph.output_ids_and_refs.size(), 2);
      for (const int edge : {1, 0}) {
        const auto& desc =
            graph.tensors.at(graph.output_ids_and_refs[edge].first);
        const auto& shape = desc.GetBHWDCShape();
        ASSERT_EQ(shape.b * shape.d, 1);
        ASSERT_EQ(shape.DimensionsProduct(),
                  edge == 0 ? m.hidden : m.intermediate * m.routes);
        ASSERT_EQ(desc.GetDataType(),
                  ::ml_drift::DeduceDataTypeFromPrecision(precision));
        const int bytes = ::ml_drift::SizeOf(desc.GetDataType());
        const auto data = desc.GetData();
        int logical = 0;
        for (int y = 0; y < shape.h; ++y) {
          for (int x = 0; x < shape.w; ++x) {
            for (int c = 0; c < shape.c; ++c, ++logical) {
              const int offset =
                  bytes * desc.GetLinearIndex(shape, 0, x, y, 0, c / 4, c % 4);
              ASSERT_GE(offset, 0);
              ASSERT_LE(offset + bytes, data.size());
              uint32_t bits = 0;
              std::memcpy(&bits, data.data() + offset, bytes);
              const uint32_t exponent = bytes == 2 ? 0x7c00u : 0x7f800000u;
              ASSERT_NE(bits & exponent, exponent)
                  << "nonfinite element " << logical;
              if (!fused) {
                expected[edge].push_back(bits);
              } else {
                ASSERT_EQ(bits, expected[edge][logical])
                    << "seed " << seed << ", "
                    << ::ml_drift::ToString(precision)
                    << (edge ? ", hidden " : ", output ") << logical << std::hex
                    << ", old 0x" << expected[edge][logical] << ", fused 0x"
                    << bits;
              }
            }
          }
        }
        if (!fused) {
          ASSERT_TRUE(std::any_of(
              expected[edge].begin(), expected[edge].end(),
              [bytes](uint32_t bits) {
                return (bits & (bytes == 2 ? 0x7fffu : 0x7fffffffu)) != 0;
              }));
        }
      }
    }
  }
}

TEST(MoeDecodeTest, IrExternalRoutedOutput) {
  Model m{9, 3, 192, 96, 32, Attr::Activation::kSilu};
  GpuModel model;
  ASSERT_NO_FATAL_FAILURE(Build(DecodeTestGpu(), m, CalculationsPrecision::kF32,
                                true, false, false, 8727, &model, 0,
                                /*external_output=*/true));
}

TEST(MoeDecodeTest, RoutedPerRow) {
  Compare({256, 8, 2048, 512, 2048, Attr::Activation::kSilu, 512},
          CalculationsPrecision::kF16);
}

TEST(MoeDecodeTest, Qwen4_35B_A3B_RoutedLayerSelection) {
  // Routed op ID and last scale dimension, in decoder order. Gate and up
  // have shape [512,256,1,G], down has shape [2048,256,1,D].
  struct Layer {
    int op, gate_up_groups, down_groups;
  };
  constexpr Layer layers[] = {
      {145, 16, 4},  {253, 1, 1},  {311, 1, 1},   {398, 1, 1},   {456, 1, 1},
      {514, 1, 1},   {572, 1, 1},  {657, 1, 1},   {715, 1, 1},   {773, 1, 1},
      {831, 1, 1},   {916, 1, 1},  {974, 1, 1},   {1032, 1, 1},  {1090, 16, 4},
      {1175, 1, 1},  {1233, 1, 1}, {1291, 1, 1},  {1349, 16, 4}, {1434, 1, 1},
      {1492, 1, 1},  {1550, 1, 1}, {1608, 1, 1},  {1693, 1, 1},  {1751, 1, 1},
      {1809, 1, 1},  {1867, 1, 1}, {1952, 1, 1},  {2010, 1, 1},  {2068, 1, 1},
      {2126, 1, 1},  {2211, 1, 1}, {2269, 1, 1},  {2327, 1, 1},  {2385, 16, 4},
      {2470, 16, 4}, {2528, 1, 1}, {2586, 16, 4}, {2644, 16, 4}, {2729, 16, 4},
  };
  const GpuInfo gpu = DecodeTestGpu();
  int pairs = 0;
  for (const auto& l : layers) {
    SCOPED_TRACE(l.op);
    Model m{256,
            8,
            2048,
            512,
            2048 / l.gate_up_groups,
            Attr::Activation::kSilu,
            512 / l.down_groups};
    GpuModel graph;
    ASSERT_NO_FATAL_FAILURE(Build(gpu, m, CalculationsPrecision::kF16, true,
                                  false, false, 8727, &graph, l.op));
    pairs += graph.nodes.size() == 2;
  }
  EXPECT_EQ(pairs, 40);
}

TEST(MoeDecodeBitwiseTest, RoutedScalePartitions) {
  for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
    for (int block : {32, 64, 128, 2048}) {
      Compare({256, 8, 2048, 512, block, Attr::Activation::kSilu,
               block == 2048 ? 512 : block},
              precision);
    }
    // Unequal widths with multiple scales in both kernels exercise the
    // independent src_group_size arguments as well as the one-scale case.
    Compare({256, 8, 2048, 512, 64, Attr::Activation::kSilu, 128}, precision);
  }
}

TEST(MoeDecodeTest, Qwen4) {
  Compare({256, 8, 2048, 512, 64, Attr::Activation::kSilu},
          CalculationsPrecision::kF16);
}

TEST(MoeDecodeTest, Gemma4) {
  Compare({128, 8, 2816, 704, 32, Attr::Activation::kGeluTanh},
          CalculationsPrecision::kF16);
}

TEST(MoeDecodeTest, LinearSignedRowsAndMixedPrecision) {
  Compare({9, 3, 192, 96, 32, Attr::Activation::kGeluTanh},
          CalculationsPrecision::kF32F16, true);
}

TEST(MoeDecodeTest, FloatIntermediates) {
  Compare({9, 3, 192, 96, 32, Attr::Activation::kSilu},
          CalculationsPrecision::kF32);
}

TEST(MoeDecodeTest, SingleBlockAndMoreThanOneSimdGroupOfFcRows) {
  Compare({9, 1, 1024, 32, 32, Attr::Activation::kSilu},
          CalculationsPrecision::kF16);
  Compare({9, 1, 32, 1024, 32, Attr::Activation::kGeluTanh},
          CalculationsPrecision::kF32F16);
}

TEST(MoeDecodeTest, WholeSlicesWithNonPowerOfTwoBlockAndOddOutputSlices) {
  Compare({9, 3, 60, 36, 12, Attr::Activation::kSilu},
          CalculationsPrecision::kF32F16, true);
}

TEST(MoeDecodeBitwiseTest, BothModelShapesAtEveryPrecision) {
  for (auto precision : ::ml_drift::GetCalculationsPrecisions()) {
    for (uint32_t seed : {8017u, 8727u, 12317u}) {
      Compare({256, 8, 2048, 512, 32, Attr::Activation::kSilu}, precision,
              false, seed);
      Compare({256, 8, 2048, 512, 128, Attr::Activation::kSilu}, precision,
              false, seed);
      Compare({128, 8, 2816, 704, 32, Attr::Activation::kGeluTanh}, precision,
              false, seed);
    }
  }
}

}  // namespace
}  // namespace litert::ml_drift
