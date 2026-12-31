// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Runs a model that holds a single PAD, PADV2, or MIRROR_PAD operator on the
// GPU and compares the output with the padded tensor computed here. Covers
// rank-3 inputs, whose leading dimension is the batch, across both the legacy
// `GraphFloat32` pipeline and the `IrModel` pipeline.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "tflite/schema/mutable/schema_generated.h"

namespace litert::ml_drift {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Pointwise;

enum class PadOp {
  kPad,
  kPadV2,
  kMirrorPadReflect,
};

struct PadCase {
  std::string name;
  // Shape of the input; the first dimension is the batch.
  std::vector<int32_t> shape;
  // `{before, after}` for every dimension, as in the TFLite paddings tensor.
  std::vector<int32_t> paddings;
  PadOp op = PadOp::kPad;
  // Constant fill value used when `op == PadOp::kPadV2`.
  float constant_value = 0.0f;
  litert::GpuOptions::Precision precision =
      litert::GpuOptions::Precision::kFp32;
};

std::ostream& operator<<(std::ostream& os, const PadCase& pad_case) {
  return os << pad_case.name;
}

size_t NumElements(const std::vector<int32_t>& shape) {
  size_t count = 1;
  for (int32_t dim : shape) {
    count *= dim;
  }
  return count;
}

std::vector<int32_t> PaddedShape(const PadCase& pad_case) {
  std::vector<int32_t> shape = pad_case.shape;
  for (size_t d = 0; d < shape.size(); ++d) {
    shape[d] += pad_case.paddings[2 * d] + pad_case.paddings[2 * d + 1];
  }
  return shape;
}

// A serialized TFLite model holding a standalone PAD, PADV2, or MIRROR_PAD
// (`REFLECT`) op with constant `paddings` (and `constant_values` for PADV2).
std::vector<uint8_t> BuildPadModel(const PadCase& pad_case) {
  tflite::BuiltinOperator builtin_op = tflite::BuiltinOperator_PAD;
  switch (pad_case.op) {
    case PadOp::kPad:
      builtin_op = tflite::BuiltinOperator_PAD;
      break;
    case PadOp::kPadV2:
      builtin_op = tflite::BuiltinOperator_PADV2;
      break;
    case PadOp::kMirrorPadReflect:
      builtin_op = tflite::BuiltinOperator_MIRROR_PAD;
      break;
  }

  tflite::ModelT model;
  model.version = 3;
  auto code = std::make_unique<tflite::OperatorCodeT>();
  code->builtin_code = builtin_op;
  // PAD (34), PADV2 (60), and MIRROR_PAD (100) all fit in int8_t.
  code->deprecated_builtin_code = static_cast<int8_t>(builtin_op);
  code->version = 1;
  model.operator_codes.push_back(std::move(code));

  // Buffer 0 is the empty buffer by convention.
  model.buffers.push_back(std::make_unique<tflite::BufferT>());
  auto paddings_buffer = std::make_unique<tflite::BufferT>();
  paddings_buffer->data.resize(pad_case.paddings.size() * sizeof(int32_t));
  std::memcpy(paddings_buffer->data.data(), pad_case.paddings.data(),
              paddings_buffer->data.size());
  model.buffers.push_back(std::move(paddings_buffer));

  auto subgraph = std::make_unique<tflite::SubGraphT>();
  auto input = std::make_unique<tflite::TensorT>();
  input->name = "input";
  input->shape = pad_case.shape;
  input->type = tflite::TensorType_FLOAT32;
  subgraph->tensors.push_back(std::move(input));
  auto paddings = std::make_unique<tflite::TensorT>();
  paddings->name = "paddings";
  paddings->shape = {static_cast<int32_t>(pad_case.shape.size()), 2};
  paddings->type = tflite::TensorType_INT32;
  paddings->buffer = 1;
  subgraph->tensors.push_back(std::move(paddings));

  std::vector<int32_t> op_inputs = {0, 1};
  if (pad_case.op == PadOp::kPadV2) {
    auto const_buffer = std::make_unique<tflite::BufferT>();
    const_buffer->data.resize(sizeof(float));
    std::memcpy(const_buffer->data.data(), &pad_case.constant_value,
                sizeof(float));
    model.buffers.push_back(std::move(const_buffer));

    auto constant_values = std::make_unique<tflite::TensorT>();
    constant_values->name = "constant_values";
    constant_values->shape = {1};
    constant_values->type = tflite::TensorType_FLOAT32;
    constant_values->buffer = 2;
    subgraph->tensors.push_back(std::move(constant_values));
    op_inputs.push_back(2);
  }

  const int32_t output_index = static_cast<int32_t>(subgraph->tensors.size());
  auto output = std::make_unique<tflite::TensorT>();
  output->name = "output";
  output->shape = PaddedShape(pad_case);
  output->type = tflite::TensorType_FLOAT32;
  subgraph->tensors.push_back(std::move(output));

  auto pad = std::make_unique<tflite::OperatorT>();
  pad->opcode_index = 0;
  pad->inputs = std::move(op_inputs);
  pad->outputs = {output_index};
  switch (pad_case.op) {
    case PadOp::kPad:
      pad->builtin_options.Set(tflite::PadOptionsT());
      break;
    case PadOp::kPadV2:
      pad->builtin_options.Set(tflite::PadV2OptionsT());
      break;
    case PadOp::kMirrorPadReflect: {
      tflite::MirrorPadOptionsT mirror_options;
      mirror_options.mode = tflite::MirrorPadMode_REFLECT;
      pad->builtin_options.Set(mirror_options);
      break;
    }
  }
  subgraph->operators.push_back(std::move(pad));
  subgraph->inputs = {0};
  subgraph->outputs = {output_index};
  model.subgraphs.push_back(std::move(subgraph));

  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(tflite::Model::Pack(builder, &model),
                 tflite::ModelIdentifier());
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Runs the pad model on the GPU once per element of `inputs`.
litert::Expected<std::vector<std::vector<float>>> RunPadOnGpu(
    const PadCase& pad_case, bool use_ir_model,
    const std::vector<std::vector<float>>& inputs) {
  LITERT_ASSIGN_OR_RETURN(litert::Environment env,
                          litert::Environment::Create({}));
  LITERT_ASSIGN_OR_RETURN(litert::Options options, litert::Options::Create());
  LITERT_RETURN_IF_ERROR(
      options.SetHardwareAccelerators(litert::HwAccelerators::kGpu));
  LITERT_ASSIGN_OR_RETURN(litert::GpuOptions & gpu_options,
                          options.GetOptions<litert::GpuOptions>());
  LITERT_RETURN_IF_ERROR(gpu_options.SetPrecision(pad_case.precision));
  LITERT_RETURN_IF_ERROR(gpu_options.SetUseIrModel(use_ir_model));

  const std::vector<uint8_t> model_bytes = BuildPadModel(pad_case);
  LITERT_ASSIGN_OR_RETURN(
      litert::CompiledModel compiled_model,
      litert::CompiledModel::Create(
          env,
          litert::BufferRef<uint8_t>(model_bytes.data(), model_bytes.size()),
          options));
  LITERT_ASSIGN_OR_RETURN(const bool fully_accelerated,
                          compiled_model.IsFullyAccelerated());
  if (!fully_accelerated) {
    return litert::Unexpected(litert::Status::kErrorRuntimeFailure,
                              "Pad op was not delegated to GPU.");
  }
  LITERT_ASSIGN_OR_RETURN(std::vector<litert::TensorBuffer> input_buffers,
                          compiled_model.CreateInputBuffers());
  LITERT_ASSIGN_OR_RETURN(std::vector<litert::TensorBuffer> output_buffers,
                          compiled_model.CreateOutputBuffers());

  std::vector<std::vector<float>> outputs;
  for (const std::vector<float>& input : inputs) {
    LITERT_RETURN_IF_ERROR(
        input_buffers[0].Write<float>(absl::MakeConstSpan(input)));
    // The event of the previous run would otherwise still be attached.
    LITERT_RETURN_IF_ERROR(output_buffers[0].ClearEvent());
    LITERT_RETURN_IF_ERROR(compiled_model.Run(input_buffers, output_buffers));
    std::vector<float> output(NumElements(PaddedShape(pad_case)));
    LITERT_RETURN_IF_ERROR(
        output_buffers[0].Read<float>(absl::MakeSpan(output)));
    outputs.push_back(std::move(output));
  }
  return outputs;
}

// Reflects an out-of-range coordinate for TFLite `MIRROR_PAD` (`REFLECT` mode);
// callers must use padding strictly less than `size`, so `coord` stays in
// `[-(size - 1), 2 * size - 2]`.
int64_t ReflectIndex(int64_t coord, int64_t size) {
  const int64_t reflected = size - 1 - std::abs(std::abs(coord) - size + 1);
  EXPECT_GE(reflected, 0);
  EXPECT_LT(reflected, size);
  return std::clamp<int64_t>(reflected, 0, size - 1);
}

// What the pad op must produce, computed element by element.
std::vector<float> ExpectedPad(const PadCase& pad_case,
                               const std::vector<float>& input) {
  const std::vector<int32_t> out_shape = PaddedShape(pad_case);
  const int rank = out_shape.size();
  const float fill_value =
      pad_case.op == PadOp::kPadV2 ? pad_case.constant_value : 0.0f;
  std::vector<float> expected(NumElements(out_shape), fill_value);
  std::vector<int64_t> index(rank);
  for (size_t flat = 0; flat < expected.size(); ++flat) {
    int64_t rest = flat;
    for (int d = rank - 1; d >= 0; --d) {
      index[d] = rest % out_shape[d];
      rest /= out_shape[d];
    }
    int64_t source = 0;
    bool inside = true;
    for (int d = 0; d < rank; ++d) {
      const int64_t i = index[d] - pad_case.paddings[2 * d];
      if (pad_case.op == PadOp::kMirrorPadReflect) {
        source =
            source * pad_case.shape[d] + ReflectIndex(i, pad_case.shape[d]);
      } else {
        inside = inside && i >= 0 && i < pad_case.shape[d];
        source = source * pad_case.shape[d] + i;
      }
    }
    if (inside) {
      expected[flat] = input[source];
    }
  }
  return expected;
}

// Every element gets a different non-zero integer value that both float32 and
// float16 hold exactly, so a moved element can be told from a rounded one.
std::vector<float> DistinctInput(const PadCase& pad_case) {
  std::vector<float> input(NumElements(pad_case.shape));
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] =
        static_cast<float>(1 + i % 2039) * (i / 2039 % 2 == 0 ? 1.0f : -1.0f);
  }
  return input;
}

// The batch elements (indices along the first dimension) in which `a` and `b`
// differ.
std::vector<int> DifferingBatchElements(const std::vector<float>& a,
                                        const std::vector<float>& b,
                                        int batch) {
  std::vector<int> differing;
  const size_t per_element = a.size() / batch;
  for (int element = 0; element < batch; ++element) {
    if (!std::equal(a.begin() + element * per_element,
                    a.begin() + (element + 1) * per_element,
                    b.begin() + element * per_element)) {
      differing.push_back(element);
    }
  }
  return differing;
}

class PadGpuTest : public testing::TestWithParam<std::tuple<PadCase, bool>> {};

TEST_P(PadGpuTest, OutputEqualsPaddedInput) {
  const auto& [pad_case, use_ir_model] = GetParam();
  const std::vector<float> input = DistinctInput(pad_case);

  litert::Expected<std::vector<std::vector<float>>> outputs =
      RunPadOnGpu(pad_case, use_ir_model, {input});

  ASSERT_TRUE(outputs) << outputs.Error().Message();
  EXPECT_THAT((*outputs)[0], Pointwise(Eq(), ExpectedPad(pad_case, input)));
}

// A PAD that leaves the batch dimension alone must not move data between
// batch elements.
TEST_P(PadGpuTest, BatchElementsAreIndependent) {
  const auto& [pad_case, use_ir_model] = GetParam();
  const int batch = pad_case.shape[0];
  if (batch < 3 || pad_case.paddings[0] != 0 || pad_case.paddings[1] != 0) {
    GTEST_SKIP() << "needs three batch elements and no batch padding";
  }
  // Two inputs that differ only in batch element `changed`.
  const int changed = batch / 2 - 1;
  const std::vector<float> first = DistinctInput(pad_case);
  std::vector<float> second = first;
  const size_t per_element = first.size() / batch;
  for (size_t i = changed * per_element; i < (changed + 1) * per_element; ++i) {
    second[i] = -second[i];
  }

  litert::Expected<std::vector<std::vector<float>>> outputs =
      RunPadOnGpu(pad_case, use_ir_model, {first, second});

  ASSERT_TRUE(outputs) << outputs.Error().Message();
  EXPECT_THAT(DifferingBatchElements((*outputs)[0], (*outputs)[1], batch),
              ElementsAre(changed));
}

INSTANTIATE_TEST_SUITE_P(
    Pad, PadGpuTest,
    testing::Combine(
        testing::Values(
            // Relative-position attention logits of a streaming Conformer
            // encoder with an outer batch: 24 streams times 16 heads.
            PadCase{.name = "Rank3Batch384AppendChannels",
                    .shape = {384, 8, 13},
                    .paddings = {0, 0, 0, 0, 0, 8}},
            PadCase{.name = "Rank3Batch24AppendChannelsFp16",
                    .shape = {24, 8, 13},
                    .paddings = {0, 0, 0, 0, 0, 8},
                    .precision = litert::GpuOptions::Precision::kFp16},
            PadCase{.name = "Rank3Batch4PrependChannels",
                    .shape = {4, 3, 4},
                    .paddings = {0, 0, 0, 0, 4, 0}},
            PadCase{.name = "Rank3Batch4AppendOneChannel",
                    .shape = {4, 3, 4},
                    .paddings = {0, 0, 0, 0, 0, 1}},
            PadCase{.name = "Rank3Batch4PadWidth",
                    .shape = {4, 3, 4},
                    .paddings = {0, 0, 1, 2, 0, 0}},
            PadCase{.name = "Rank3Batch2PadBatch",
                    .shape = {2, 3, 4},
                    .paddings = {1, 2, 0, 0, 0, 0}},
            PadCase{.name = "Rank3Batch2PadEveryDimension",
                    .shape = {2, 3, 4},
                    .paddings = {1, 1, 2, 1, 0, 4}},
            PadCase{.name = "Rank3Batch1AppendChannels",
                    .shape = {1, 8, 13},
                    .paddings = {0, 0, 0, 0, 0, 8}},
            PadCase{.name = "Rank3Batch4PadV2Constant",
                    .shape = {4, 3, 5},
                    .paddings = {0, 0, 1, 2, 2, 3},
                    .op = PadOp::kPadV2,
                    .constant_value = -3.5f},
            PadCase{.name = "Rank3Batch2PadV2ConstantEveryDimension",
                    .shape = {2, 3, 4},
                    .paddings = {1, 1, 2, 1, 4, 4},
                    .op = PadOp::kPadV2,
                    .constant_value = -3.5f},
            PadCase{.name = "Rank3Batch4MirrorPadReflect",
                    .shape = {4, 4, 5},
                    .paddings = {0, 0, 1, 2, 2, 1},
                    .op = PadOp::kMirrorPadReflect},
            PadCase{.name = "Rank3Batch3MirrorPadReflectBatch",
                    .shape = {3, 4, 5},
                    .paddings = {1, 2, 1, 1, 2, 1},
                    .op = PadOp::kMirrorPadReflect},
            PadCase{.name = "Rank4Batch24AppendChannels",
                    .shape = {24, 8, 1, 13},
                    .paddings = {0, 0, 0, 0, 0, 0, 0, 8}},
            PadCase{.name = "Rank4Batch4PadHeightAndWidth",
                    .shape = {4, 5, 6, 3},
                    .paddings = {0, 0, 1, 1, 2, 0, 0, 0}}),
        testing::Bool()),
    [](const testing::TestParamInfo<std::tuple<PadCase, bool>>& info) {
      return std::get<0>(info.param).name +
             (std::get<1>(info.param) ? "_IrModel" : "_GraphFloat32");
    });

}  // namespace
}  // namespace litert::ml_drift
