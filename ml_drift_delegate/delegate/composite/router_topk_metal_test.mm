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

#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <random>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/metal/environment.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift/metal/inference_context_generated.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/router_topk_test_graph.h"

namespace litert::ml_drift::testing {
namespace {

using ::ml_drift::CalculationsPrecision;
using ::ml_drift::DataType;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorInt32;
using ::ml_drift::TensorStorageType;

struct MetalRouter {
  RouterGraph graph;
  ::ml_drift::metal::InferenceContext context;

  absl::Status Init(bool fused, ::ml_drift::metal::Environment* env,
                    const ::ml_drift::CreateGpuModelInfo& info) {
    ::ml_drift::GpuModel model;
    ABSL_RETURN_IF_ERROR(graph.Lower(fused, env->GetInfo(), info, &model));
    if (!std::getenv("ROUTER_TOPK_DUMP_METAL")) {
      return context.InitFromGpuModel(info, &model, env);
    }

    // The serialized Metal programs contain the source and preprocessor
    // definitions passed to the compiler after linking and argument binding.
    std::vector<uint8_t> serialized;
    ABSL_RETURN_IF_ERROR(context.InitFromGpuModel(info, &model, env, &serialized));
    const auto* compiled =
        ::ml_drift::metal::data::GetInferenceContext(serialized.data());
    const auto* programs = compiled->metal_programs();
    const auto* nodes = compiled->gpu_model()->nodes();
    for (unsigned i = 0; i < programs->size(); ++i) {
      const auto* program = programs->Get(i);
      std::fprintf(stderr, "\n[%s %s %s node %u %s]\n",
                   fused ? "fused" : "original", ToString(info.precision).c_str(),
                   ToString(info.storage_type).c_str(), i, nodes->Get(i)->name()->c_str());
      for (unsigned j = 0; j < program->define_names()->size(); ++j) {
        std::fprintf(stderr, "#define %s %s\n", program->define_names()->Get(j)->c_str(),
                     program->define_expressions()->Get(j)->c_str());
      }
      std::fprintf(stderr, "%s\n", program->code()->c_str());
    }
    return absl::OkStatus();
  }

  absl::Status Run(id<MTLCommandQueue> queue, const TensorFloat32& input,
                   TensorInt32* ids, TensorDescriptor* weights) {
    ABSL_RETURN_IF_ERROR(context.SetInputTensor(graph.logits->id, input));
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    context.EncodeWithCommandBuffer(commands);
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
      return absl::InternalError("Metal router command buffer failed");
    }
    ABSL_RETURN_IF_ERROR(context.GetOutputTensor(graph.ids->id, ids));
    return context.GetTensor(graph.weights->id)->ToDescriptor(weights, queue.device);
  }
};

template <typename Word>
void CompareWeightBits(const TensorDescriptor& original, const TensorDescriptor& fused,
                       const TensorInt32& ids) {
  // Two complete four-channel slices occupy eight consecutive words in
  // either storage layout. Read the words before any host float conversion.
  const auto expected = original.GetData();
  const auto actual = fused.GetData();
  ASSERT_EQ(expected.size(), 8 * sizeof(Word));
  ASSERT_EQ(actual.size(), expected.size());
  for (int rank = 0; rank < 8; ++rank) {
    Word old_bits, new_bits;
    std::memcpy(&old_bits, expected.data() + rank * sizeof(Word), sizeof(Word));
    std::memcpy(&new_bits, actual.data() + rank * sizeof(Word), sizeof(Word));
    ASSERT_EQ(old_bits, new_bits) << "rank " << rank + 1 << ", expert " << ids.data[rank]
                                  << ", original 0x" << std::hex << old_bits
                                  << ", fused 0x" << new_bits;
  }
}

void TestConfiguration(::ml_drift::metal::Environment* env, id<MTLCommandQueue> queue,
                       CalculationsPrecision precision, TensorStorageType storage) {
  SCOPED_TRACE(ToString(precision));
  SCOPED_TRACE(ToString(storage));
  ::ml_drift::CreateGpuModelInfo info;
  info.precision = precision;
  info.storage_type = storage;
  info.hints.Add(::ml_drift::ModelHints::kAllowSpecialKernels);
  MetalRouter old, fused;
  auto status = old.Init(false, env, info);
  ASSERT_TRUE(status.ok()) << status;
  status = fused.Init(true, env, info);
  ASSERT_TRUE(status.ok()) << status;
  const bool fp32 = precision == CalculationsPrecision::kF32;
  TensorFloat32 x;
  x.shape = ::ml_drift::BHWC(1, 1, 1, 256);
  x.data.resize(256);

  auto compare = [&] {
    @autoreleasepool {
      TensorInt32 old_ids, ids;
      TensorDescriptor old_weights, weights;
      auto status = old.Run(queue, x, &old_ids, &old_weights);
      ASSERT_TRUE(status.ok()) << status;
      status = fused.Run(queue, x, &ids, &weights);
      ASSERT_TRUE(status.ok()) << status;
      ASSERT_EQ(old_ids.data.size(), 8);
      ASSERT_EQ(old_ids.data, ids.data);
      ASSERT_EQ(old_weights.GetDataType(), fp32 ? DataType::kFloat32 : DataType::kFloat16);
      ASSERT_EQ(old_weights.GetDataType(), weights.GetDataType());
      if (fp32) {
        CompareWeightBits<uint32_t>(old_weights, weights, ids);
      } else {
        CompareWeightBits<uint16_t>(old_weights, weights, ids);
      }
    }
  };

  std::mt19937 rng(913);
  std::normal_distribution<float> dist;
  for (int test = 0; test < 36; ++test) {
    SCOPED_TRACE(test);
    for (float& v : x.data) v = dist(rng);
    if (test == 0) std::fill(x.data.begin(), x.data.end(), 0.0f);
    if (test == 1) {
      for (float& v : x.data) v = std::round(v);
    }
    if (test == 2) {
      std::fill(x.data.begin(), x.data.end(), -1000.0f);
      x.data.back() = 1000.0f;
    }
    if (test == 3) {
      std::fill(x.data.begin(), x.data.end(), 0.0f);
      x.data[8] = fp32 ? 1e-8f : 1e-4f;
    }
    ASSERT_NO_FATAL_FAILURE(compare());
  }

  x.data.assign(256, -2.0f);
  std::fill_n(x.data.begin() + 1, 7, 0.25f);
  {
    SCOPED_TRACE("exact tie across slices at ranks eight and nine");
    x.data[31] = x.data[192] = -0.75f;
    ASSERT_NO_FATAL_FAILURE(compare());
    x.data[31] = x.data[192] = -2.0f;
  }
  {
    SCOPED_TRACE("adjacent logits competing for eighth place");
    if (fp32) {
      x.data[8] = -0.75f;
      x.data[9] = std::nextafter(x.data[8], 0.0f);
      x.data[252] = -0x1.fd5d7p+0f;
    } else {
      x.data[8] = -0.0999755859375f;
      x.data[9] = -0.09991455078125f;
    }
    ASSERT_NO_FATAL_FAILURE(compare());
  }
  {
    SCOPED_TRACE("subnormal probability at eighth place");
    std::fill(x.data.begin(), x.data.end(), -1000.0f);
    std::fill_n(x.data.begin(), 7, 0.0f);
    x.data[9] = fp32 ? -95.0f : -15.0f;
    ASSERT_NO_FATAL_FAILURE(compare());
  }
  for (float nonfinite : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
    SCOPED_TRACE(nonfinite);
    std::fill(x.data.begin(), x.data.end(), 0.0f);
    x.data[9] = nonfinite;
    ASSERT_NO_FATAL_FAILURE(compare());
  }

  for (float sigma : {1.0f, 2.0f, 4.0f}) {
    SCOPED_TRACE(sigma);
    const int samples = sigma == 1.0f ? 10000 : 128;
    for (int sample = 0; sample < samples; ++sample) {
      SCOPED_TRACE(sample);
      for (float& v : x.data) v = sigma * dist(rng);
      ASSERT_NO_FATAL_FAILURE(compare());
    }
  }
}

TEST(RouterTopKMetal, ComparesWeightsAndOrderedIdsWithOriginalMetalRouter) {
  ::ml_drift::metal::Environment env;
  if (!env.GetInfo().apple_info.IsMSeries() || !env.GetInfo().IsWaveSizeEqualTo32()) {
    GTEST_SKIP() << "Requires an M-series GPU with 32-lane SIMD groups";
  }
  id<MTLCommandQueue> queue = [env.device() newCommandQueue];
  ASSERT_TRUE(queue != nil);
  for (auto precision : {CalculationsPrecision::kF32, CalculationsPrecision::kF32F16,
                         CalculationsPrecision::kF16}) {
    for (auto storage : {TensorStorageType::kBuffer, TensorStorageType::kTexture2D}) {
      TestConfiguration(&env, queue, precision, storage);
    }
  }
}

}  // namespace
}  // namespace litert::ml_drift::testing
