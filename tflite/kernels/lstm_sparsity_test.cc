/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include <gtest/gtest.h>
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/core/c/common.h"
#include "tflite/core/interpreter.h"
#include "tflite/core/kernels/builtin_op_kernels.h"
#include "tflite/core/subgraph.h"
#include "tflite/kernels/lstm_shared.h"

namespace tflite {
namespace {

namespace lstm_full = ops::builtin::lstm::full;

constexpr int kBatch = 1;
constexpr int kDefaultInputSize = 256;
constexpr int kDefaultCellSize = 16;
constexpr int kDefaultOutputSize = 16;
constexpr int kSparseBlockSize = 16;
constexpr int kTwoLevelStoredBlocks = 4;

TfLiteQuantization MakeNoQuantization() {
  TfLiteQuantization quantization;
  quantization.type = kTfLiteNoQuantization;
  quantization.params = nullptr;
  return quantization;
}

TfLiteQuantization MakeAffineQuantization(float scale, int zero_point) {
  auto* affine = static_cast<TfLiteAffineQuantization*>(
      malloc(sizeof(TfLiteAffineQuantization)));
  memset(affine, 0, sizeof(TfLiteAffineQuantization));
  affine->scale = TfLiteFloatArrayCreate(1);
  affine->scale->data[0] = scale;
  affine->zero_point = TfLiteIntArrayCreate(1);
  affine->zero_point->data[0] = zero_point;
  affine->quantized_dimension = 0;
  TfLiteQuantization quantization;
  quantization.type = kTfLiteAffineQuantization;
  quantization.params = affine;
  return quantization;
}

// Builds a valid three-level 1x16 block-sparse descriptor: dense rows,
// CSR block columns, and a 16-wide dense inner block, with one stored block
// per row at block column 0.
TfLiteSparsity* MakeValid1x16Sparsity(int rows) {
  auto* sparsity =
      static_cast<TfLiteSparsity*>(malloc(sizeof(TfLiteSparsity)));
  memset(sparsity, 0, sizeof(TfLiteSparsity));
  sparsity->traversal_order = TfLiteIntArrayCreate(3);
  sparsity->traversal_order->data[0] = 0;
  sparsity->traversal_order->data[1] = 1;
  sparsity->traversal_order->data[2] = 2;
  sparsity->block_map = TfLiteIntArrayCreate(1);
  sparsity->block_map->data[0] = 1;
  sparsity->dim_metadata_size = 3;
  sparsity->dim_metadata = static_cast<TfLiteDimensionMetadata*>(
      malloc(3 * sizeof(TfLiteDimensionMetadata)));
  memset(sparsity->dim_metadata, 0, 3 * sizeof(TfLiteDimensionMetadata));
  sparsity->dim_metadata[0].format = kTfLiteDimDense;
  sparsity->dim_metadata[0].dense_size = rows;
  sparsity->dim_metadata[1].format = kTfLiteDimSparseCSR;
  sparsity->dim_metadata[1].array_segments = TfLiteIntArrayCreate(rows + 1);
  for (int i = 0; i <= rows; ++i) {
    sparsity->dim_metadata[1].array_segments->data[i] = i;
  }
  sparsity->dim_metadata[1].array_indices = TfLiteIntArrayCreate(rows);
  for (int i = 0; i < rows; ++i) {
    sparsity->dim_metadata[1].array_indices->data[i] = 0;
  }
  sparsity->dim_metadata[2].format = kTfLiteDimDense;
  sparsity->dim_metadata[2].dense_size = kSparseBlockSize;
  return sparsity;
}

// Builds a two-level CSR sparsity descriptor: dense rows and sparse columns
// with one stored element per column index. The hybrid sparse LSTM kernel
// requires three levels with a 16-wide dense inner block instead.
TfLiteSparsity* MakeTwoLevelCsrSparsity(int rows, int cols) {
  auto* sparsity =
      static_cast<TfLiteSparsity*>(malloc(sizeof(TfLiteSparsity)));
  memset(sparsity, 0, sizeof(TfLiteSparsity));
  sparsity->traversal_order = TfLiteIntArrayCreate(2);
  sparsity->traversal_order->data[0] = 0;
  sparsity->traversal_order->data[1] = 1;
  sparsity->dim_metadata_size = 2;
  sparsity->dim_metadata = static_cast<TfLiteDimensionMetadata*>(
      malloc(2 * sizeof(TfLiteDimensionMetadata)));
  memset(sparsity->dim_metadata, 0, 2 * sizeof(TfLiteDimensionMetadata));
  sparsity->dim_metadata[0].format = kTfLiteDimDense;
  sparsity->dim_metadata[0].dense_size = rows;
  TfLiteDimensionMetadata& metadata = sparsity->dim_metadata[1];
  metadata.format = kTfLiteDimSparseCSR;
  metadata.array_segments = TfLiteIntArrayCreate(rows + 1);
  for (int i = 0; i <= rows; ++i) {
    metadata.array_segments->data[i] =
        i < kTwoLevelStoredBlocks ? i : kTwoLevelStoredBlocks;
  }
  metadata.array_indices = TfLiteIntArrayCreate(kTwoLevelStoredBlocks);
  for (int i = 0; i < kTwoLevelStoredBlocks; ++i) {
    metadata.array_indices->data[i] = cols - 1;
  }
  return sparsity;
}

struct HybridSparseLstmOptions {
  int input_size = kDefaultInputSize;
  int cell_size = kDefaultCellSize;
  int output_size = kDefaultOutputSize;
  bool include_projection = true;
  bool sparse_projection = false;
  bool make_input_to_output_dense = false;
  bool use_float_weights = false;
  int target_weight_slot = lstm_full::kInputToOutputWeightsTensor;
  std::function<void(TfLiteSparsity*)> sparsity_mutator = nullptr;
  size_t weight_bytes_override = 0;
};

size_t DefaultSparseBufferBytes(const TfLiteSparsity* sparsity,
                                size_t elem_size) {
  if (sparsity != nullptr && sparsity->dim_metadata != nullptr &&
      sparsity->dim_metadata_size >= 2 &&
      sparsity->dim_metadata[1].array_indices != nullptr &&
      sparsity->dim_metadata[1].array_indices->size > 0) {
    return static_cast<size_t>(sparsity->dim_metadata[1].array_indices->size) *
           kSparseBlockSize * elem_size;
  }
  return kSparseBlockSize * elem_size;
}

TfLiteStatus AddWeightTensor(Subgraph* subgraph, int tensor_index,
                             const std::vector<int>& dims, const char* name,
                             bool is_sparse, bool use_float,
                             const std::function<void(TfLiteSparsity*)>& mutate,
                             size_t bytes_override, int8_t int8_fill,
                             std::vector<std::vector<uint8_t>>* owned_buffers) {
  const TfLiteType type = use_float ? kTfLiteFloat32 : kTfLiteInt8;
  const size_t elem_size = use_float ? sizeof(float) : sizeof(int8_t);
  const TfLiteQuantization quant =
      use_float ? MakeNoQuantization() : MakeAffineQuantization(0.01f, 0);

  TfLiteSparsity* sparsity = nullptr;
  size_t num_bytes = static_cast<size_t>(dims[0]) * dims[1] * elem_size;
  if (is_sparse) {
    sparsity = MakeValid1x16Sparsity(dims[0]);
    if (mutate) {
      mutate(sparsity);
    }
    num_bytes = bytes_override > 0
                    ? bytes_override
                    : DefaultSparseBufferBytes(sparsity, elem_size);
  }

  owned_buffers->emplace_back(num_bytes, 0);
  if (use_float) {
    const size_t count = num_bytes / sizeof(float);
    float* ptr = reinterpret_cast<float*>(owned_buffers->back().data());
    for (size_t i = 0; i < count; ++i) {
      ptr[i] = 0.1f;
    }
  } else {
    memset(owned_buffers->back().data(), static_cast<uint8_t>(int8_fill),
           num_bytes);
  }
  return subgraph->SetTensorParametersReadOnly(
      tensor_index, type, name, dims, quant,
      reinterpret_cast<const char*>(owned_buffers->back().data()), num_bytes,
      nullptr, sparsity);
}

// Builds a CIFG full LSTM according to `opts`, runs AllocateTensors(), and when
// `invoke_if_ok` is true and AllocateTensors() succeeds, runs Invoke() and
// writes output values into `outputs`.
TfLiteStatus BuildAndPrepareLstm(const HybridSparseLstmOptions& opts,
                                 bool invoke_if_ok = false,
                                 std::vector<float>* outputs = nullptr) {
  Interpreter interpreter;
  const int num_tensors = opts.include_projection ? 14 : 13;
  if (interpreter.AddTensors(num_tensors) != kTfLiteOk) {
    return kTfLiteError;
  }
  Subgraph& subgraph = interpreter.primary_subgraph();

  const int input = 0;
  const int input_to_forget = 1;
  const int input_to_cell = 2;
  const int input_to_output = 3;
  const int recurrent_to_forget = 4;
  const int recurrent_to_cell = 5;
  const int recurrent_to_output = 6;
  const int forget_bias = 7;
  const int cell_bias = 8;
  const int output_bias = 9;
  const int output_state = 10;
  const int cell_state = 11;
  const int output = 12;
  const int projection_weights = 13;

  std::vector<std::vector<uint8_t>> owned_buffers;
  owned_buffers.reserve(16);

  if (subgraph.SetTensorParametersReadWrite(
          input, kTfLiteFloat32, "input", {kBatch, opts.input_size},
          MakeNoQuantization()) != kTfLiteOk) {
    return kTfLiteError;
  }

  auto add_gate = [&](int tensor_id, int slot, const std::vector<int>& dims,
                      const char* name, bool sparse, int8_t fill) {
    const bool is_target = (slot == opts.target_weight_slot);
    return AddWeightTensor(
        &subgraph, tensor_id, dims, name, sparse, opts.use_float_weights,
        is_target ? opts.sparsity_mutator : nullptr,
        is_target ? opts.weight_bytes_override : 0, fill, &owned_buffers);
  };

  if (add_gate(input_to_forget, lstm_full::kInputToForgetWeightsTensor,
               {opts.cell_size, opts.input_size}, "input_to_forget", true,
               10) != kTfLiteOk ||
      add_gate(input_to_cell, lstm_full::kInputToCellWeightsTensor,
               {opts.cell_size, opts.input_size}, "input_to_cell", true, 10) !=
          kTfLiteOk ||
      add_gate(input_to_output, lstm_full::kInputToOutputWeightsTensor,
               {opts.cell_size, opts.input_size}, "input_to_output",
               !opts.make_input_to_output_dense, 10) != kTfLiteOk ||
      add_gate(recurrent_to_forget, lstm_full::kRecurrentToForgetWeightsTensor,
               {opts.cell_size, opts.output_size}, "recurrent_to_forget", true,
               5) != kTfLiteOk ||
      add_gate(recurrent_to_cell, lstm_full::kRecurrentToCellWeightsTensor,
               {opts.cell_size, opts.output_size}, "recurrent_to_cell", true,
               5) != kTfLiteOk ||
      add_gate(recurrent_to_output, lstm_full::kRecurrentToOutputWeightsTensor,
               {opts.cell_size, opts.output_size}, "recurrent_to_output", true,
               5) != kTfLiteOk) {
    return kTfLiteError;
  }

  std::vector<float> bias(opts.cell_size, 0.0f);
  for (int index : {forget_bias, cell_bias, output_bias}) {
    if (subgraph.SetTensorParametersReadOnly(
            index, kTfLiteFloat32, "bias", {opts.cell_size},
            MakeNoQuantization(), reinterpret_cast<const char*>(bias.data()),
            sizeof(float) * bias.size()) != kTfLiteOk) {
      return kTfLiteError;
    }
  }
  if (subgraph.SetTensorParametersReadWrite(
          output_state, kTfLiteFloat32, "output_state", {opts.output_size},
          MakeNoQuantization(), /*is_variable=*/true) != kTfLiteOk ||
      subgraph.SetTensorParametersReadWrite(
          cell_state, kTfLiteFloat32, "cell_state", {opts.cell_size},
          MakeNoQuantization(), /*is_variable=*/true) != kTfLiteOk ||
      subgraph.SetTensorParametersReadWrite(
          output, kTfLiteFloat32, "output", {kBatch, opts.output_size},
          MakeNoQuantization()) != kTfLiteOk) {
    return kTfLiteError;
  }

  if (opts.include_projection) {
    if (add_gate(projection_weights, lstm_full::kProjectionWeightsTensor,
                 {opts.output_size, opts.cell_size}, "projection",
                 opts.sparse_projection, 4) != kTfLiteOk) {
      return kTfLiteError;
    }
  }

  std::vector<int> node_inputs(24, kTfLiteOptionalTensor);
  node_inputs[lstm_full::kInputTensor] = input;
  node_inputs[lstm_full::kInputToForgetWeightsTensor] = input_to_forget;
  node_inputs[lstm_full::kInputToCellWeightsTensor] = input_to_cell;
  node_inputs[lstm_full::kInputToOutputWeightsTensor] = input_to_output;
  node_inputs[lstm_full::kRecurrentToForgetWeightsTensor] = recurrent_to_forget;
  node_inputs[lstm_full::kRecurrentToCellWeightsTensor] = recurrent_to_cell;
  node_inputs[lstm_full::kRecurrentToOutputWeightsTensor] = recurrent_to_output;
  node_inputs[lstm_full::kForgetGateBiasTensor] = forget_bias;
  node_inputs[lstm_full::kCellGateBiasTensor] = cell_bias;
  node_inputs[lstm_full::kOutputGateBiasTensor] = output_bias;
  if (opts.include_projection) {
    node_inputs[lstm_full::kProjectionWeightsTensor] = projection_weights;
  }
  node_inputs[lstm_full::kOutputStateTensor] = output_state;
  node_inputs[lstm_full::kCellStateTensor] = cell_state;

  auto* params =
      static_cast<TfLiteLSTMParams*>(malloc(sizeof(TfLiteLSTMParams)));
  memset(params, 0, sizeof(TfLiteLSTMParams));
  params->activation = kTfLiteActTanh;
  params->kernel_type = kTfLiteLSTMFullKernel;
  TfLiteRegistration lstm = *ops::builtin::Register_LSTM();
  lstm.builtin_code = BuiltinOperator_LSTM;
  if (subgraph.AddNodeWithParameters(node_inputs, {output}, {}, nullptr, 0,
                                     params, &lstm, nullptr) != kTfLiteOk ||
      interpreter.SetInputs({input, output_state, cell_state}) != kTfLiteOk ||
      interpreter.SetOutputs({output}) != kTfLiteOk) {
    return kTfLiteError;
  }

  const TfLiteStatus status = interpreter.AllocateTensors();
  if (status != kTfLiteOk || !invoke_if_ok) {
    return status;
  }

  float* input_data = interpreter.typed_tensor<float>(input);
  float* output_state_data = interpreter.typed_tensor<float>(output_state);
  float* cell_state_data = interpreter.typed_tensor<float>(cell_state);
  if (input_data == nullptr || output_state_data == nullptr ||
      cell_state_data == nullptr) {
    return kTfLiteError;
  }
  for (int i = 0; i < kBatch * opts.input_size; ++i) {
    input_data[i] = 1.0f;
  }
  memset(output_state_data, 0, sizeof(float) * opts.output_size);
  memset(cell_state_data, 0, sizeof(float) * opts.cell_size);

  const TfLiteStatus invoke_status = interpreter.Invoke();
  if (invoke_status == kTfLiteOk && outputs != nullptr) {
    const float* out_data = interpreter.typed_tensor<float>(output);
    outputs->assign(out_data, out_data + kBatch * opts.output_size);
  }
  return invoke_status;
}

TEST(SparseLstmTest, ValidHybridSparseLstmWithDenseProjectionRuns) {
  HybridSparseLstmOptions opts;
  opts.include_projection = true;
  opts.sparse_projection = false;
  std::vector<float> outputs;
  ASSERT_EQ(BuildAndPrepareLstm(opts, /*invoke_if_ok=*/true, &outputs),
            kTfLiteOk);
  ASSERT_EQ(outputs.size(), static_cast<size_t>(kDefaultOutputSize));
  for (float v : outputs) {
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GT(v, 0.0f);
  }
}

TEST(SparseLstmTest, ValidHybridSparseLstmWithSparseProjectionRuns) {
  HybridSparseLstmOptions opts;
  opts.include_projection = true;
  opts.sparse_projection = true;
  std::vector<float> outputs;
  ASSERT_EQ(BuildAndPrepareLstm(opts, /*invoke_if_ok=*/true, &outputs),
            kTfLiteOk);
  ASSERT_EQ(outputs.size(), static_cast<size_t>(kDefaultOutputSize));
  for (float v : outputs) {
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GT(v, 0.0f);
  }
}

TEST(SparseLstmTest, RejectsNullTraversalOrder) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->traversal_order);
    s->traversal_order = nullptr;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongDimMetadataSize) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) { s->dim_metadata_size = 2; };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNullBlockMap) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->block_map);
    s->block_map = nullptr;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongBlockMapSize) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->block_map);
    s->block_map = TfLiteIntArrayCreate(2);
    s->block_map->data[0] = 0;
    s->block_map->data[1] = 1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongBlockMapAxis) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) { s->block_map->data[0] = 0; };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongTraversalOrderFirstAxis) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->traversal_order->data[0] = 1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongTraversalOrderSecondAxis) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->traversal_order->data[1] = 2;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongTraversalOrderThirdAxis) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->traversal_order->data[2] = 0;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongDim0Format) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[0].format = kTfLiteDimSparseCSR;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongDim2Format) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[2].format = kTfLiteDimSparseCSR;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsMismatchedDim0DenseSize) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[0].dense_size = kDefaultCellSize - 1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongInnerBlockSize) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[2].dense_size = 8;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsColumnsNotMultipleOfBlockSize) {
  HybridSparseLstmOptions opts;
  opts.input_size = 20;
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongSegmentsSize) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->dim_metadata[1].array_segments);
    s->dim_metadata[1].array_segments = TfLiteIntArrayCreate(kDefaultCellSize);
    for (int i = 0; i < kDefaultCellSize; ++i) {
      s->dim_metadata[1].array_segments->data[i] = i;
    }
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNonZeroFirstSegment) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[1].array_segments->data[0] = 1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsSegmentEndMismatch) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[1].array_segments->data[kDefaultCellSize] =
        kDefaultCellSize - 1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNonMonotonicSegments) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[1].array_segments->data[1] = 2;
    s->dim_metadata[1].array_segments->data[2] = 1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsRowWithMoreThan255Blocks) {
  HybridSparseLstmOptions opts;
  opts.input_size = 256 * kSparseBlockSize;  // 256 block columns.
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArray* segs = s->dim_metadata[1].array_segments;
    segs->data[0] = 0;
    for (int i = 1; i < segs->size; ++i) {
      segs->data[i] = 256;
    }
    TfLiteIntArrayFree(s->dim_metadata[1].array_indices);
    s->dim_metadata[1].array_indices = TfLiteIntArrayCreate(256);
    for (int i = 0; i < 256; ++i) {
      s->dim_metadata[1].array_indices->data[i] = i;
    }
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNegativeBlockIndex) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[1].array_indices->data[0] = -1;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsBlockIndexAtOrAboveBlockColumns) {
  HybridSparseLstmOptions opts;
  // input_size = 256 -> block_columns = 16; index 16 is out of bounds.
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[1].array_indices->data[0] =
        kDefaultInputSize / kSparseBlockSize;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsBlockIndexAboveUint8Max) {
  HybridSparseLstmOptions opts;
  // 257 block columns so index 256 is < block_columns but > UINT8_MAX.
  opts.input_size = 257 * kSparseBlockSize;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[1].array_indices->data[0] = 256;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsTruncatedWeightBuffer) {
  HybridSparseLstmOptions opts;
  // 16 stored blocks need 16 * 16 = 256 bytes; 255 bytes is short by 1.
  opts.weight_bytes_override = kDefaultCellSize * kSparseBlockSize - 1;
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsInvalidSparseProjectionWeights) {
  HybridSparseLstmOptions opts;
  opts.include_projection = true;
  opts.sparse_projection = true;
  opts.target_weight_slot = lstm_full::kProjectionWeightsTensor;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    s->dim_metadata[2].dense_size = 8;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsMixedDenseOutputAndSparseForgetWeights) {
  HybridSparseLstmOptions opts;
  opts.make_input_to_output_dense = true;
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNonHybridFloatLstmWithSparseWeights) {
  HybridSparseLstmOptions opts;
  opts.use_float_weights = true;
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, BasicLstmRejectsSparseWeights) {
  const int n_batch = 1;
  const int n_input = 16;
  const int n_cell = 16;
  const int n_output = 16;
  const int total_depth = n_input + n_output;
  Interpreter interpreter;
  ASSERT_EQ(interpreter.AddTensors(9), kTfLiteOk);
  Subgraph& subgraph = interpreter.primary_subgraph();
  const int input = 0;
  const int prev_activation = 1;
  const int weights = 2;
  const int bias = 3;
  const int prev_state = 4;
  const int activation_out = 5;
  const int state_out = 6;
  const int concat_temp = 7;
  const int activation_temp = 8;

  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                input, kTfLiteFloat32, "input", {n_batch, n_input},
                MakeNoQuantization()),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                prev_activation, kTfLiteFloat32, "prev_activation",
                {n_batch, n_output}, MakeNoQuantization(),
                /*is_variable=*/true),
            kTfLiteOk);
  std::vector<std::vector<uint8_t>> owned_buffers;
  ASSERT_EQ(AddWeightTensor(&subgraph, weights, {4 * n_cell, total_depth},
                            "weights", /*is_sparse=*/true, /*use_float=*/true,
                            nullptr, 0, 0, &owned_buffers),
            kTfLiteOk);
  std::vector<float> bias_data(4 * n_cell, 0.0f);
  ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                bias, kTfLiteFloat32, "bias", {4 * n_cell},
                MakeNoQuantization(),
                reinterpret_cast<const char*>(bias_data.data()),
                sizeof(float) * bias_data.size()),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                prev_state, kTfLiteFloat32, "prev_state", {n_batch, n_cell},
                MakeNoQuantization(), /*is_variable=*/true),
            kTfLiteOk);
  for (int idx : {activation_out, state_out, concat_temp, activation_temp}) {
    ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                  idx, kTfLiteFloat32, "temp", {1}, MakeNoQuantization()),
              kTfLiteOk);
  }
  auto* params =
      static_cast<TfLiteLSTMParams*>(malloc(sizeof(TfLiteLSTMParams)));
  memset(params, 0, sizeof(TfLiteLSTMParams));
  params->activation = kTfLiteActTanh;
  params->kernel_type = kTfLiteLSTMBasicKernel;
  TfLiteRegistration lstm = *ops::builtin::Register_LSTM();
  lstm.builtin_code = BuiltinOperator_LSTM;
  ASSERT_EQ(subgraph.AddNodeWithParameters(
                {input, prev_activation, weights, bias, prev_state},
                {activation_out, state_out, concat_temp, activation_temp}, {},
                nullptr, 0, params, &lstm, nullptr),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetInputs({input, prev_activation, prev_state}),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetOutputs({activation_out}), kTfLiteOk);
  EXPECT_NE(interpreter.AllocateTensors(), kTfLiteOk);
}

TEST(SparseLstmTest, HybridLstmRejectsNonBlockSparseWeights) {
  Interpreter interpreter;
  ASSERT_EQ(interpreter.AddTensors(14), kTfLiteOk);
  Subgraph& subgraph = interpreter.primary_subgraph();

  const int input = 0;
  const int input_to_forget_weights = 1;
  const int input_to_cell_weights = 2;
  const int input_to_output_weights = 3;
  const int recurrent_to_forget_weights = 4;
  const int recurrent_to_cell_weights = 5;
  const int recurrent_to_output_weights = 6;
  const int forget_gate_bias = 7;
  const int cell_gate_bias = 8;
  const int output_gate_bias = 9;
  const int output_state = 10;
  const int cell_state = 11;
  const int output = 12;
  const int projection_weights = 13;

  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                input, kTfLiteFloat32, "input", {kBatch, kDefaultInputSize},
                MakeNoQuantization()),
            kTfLiteOk);

  std::vector<std::vector<int8_t>> owned_weights;
  auto add_two_level = [&](int tensor_index, const std::vector<int>& dims,
                           const char* name) {
    owned_weights.emplace_back(kTwoLevelStoredBlocks, 1);
    return subgraph.SetTensorParametersReadOnly(
        tensor_index, kTfLiteInt8, name, dims, MakeAffineQuantization(1.0f, 0),
        reinterpret_cast<const char*>(owned_weights.back().data()),
        kTwoLevelStoredBlocks, nullptr,
        MakeTwoLevelCsrSparsity(dims[0], dims[1]));
  };

  ASSERT_EQ(add_two_level(input_to_forget_weights,
                          {kDefaultCellSize, kDefaultInputSize},
                          "input_to_forget"),
            kTfLiteOk);
  ASSERT_EQ(add_two_level(input_to_cell_weights,
                          {kDefaultCellSize, kDefaultInputSize},
                          "input_to_cell"),
            kTfLiteOk);
  ASSERT_EQ(add_two_level(input_to_output_weights,
                          {kDefaultCellSize, kDefaultInputSize},
                          "input_to_output"),
            kTfLiteOk);
  ASSERT_EQ(add_two_level(recurrent_to_forget_weights,
                          {kDefaultCellSize, kDefaultOutputSize},
                          "recurrent_to_forget"),
            kTfLiteOk);
  ASSERT_EQ(add_two_level(recurrent_to_cell_weights,
                          {kDefaultCellSize, kDefaultOutputSize},
                          "recurrent_to_cell"),
            kTfLiteOk);
  ASSERT_EQ(add_two_level(recurrent_to_output_weights,
                          {kDefaultCellSize, kDefaultOutputSize},
                          "recurrent_to_output"),
            kTfLiteOk);

  std::vector<float> bias(kDefaultCellSize, 0.0f);
  for (int index : {forget_gate_bias, cell_gate_bias, output_gate_bias}) {
    ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                  index, kTfLiteFloat32, "bias", {kDefaultCellSize},
                  MakeNoQuantization(),
                  reinterpret_cast<const char*>(bias.data()),
                  sizeof(float) * bias.size()),
              kTfLiteOk);
  }
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                output_state, kTfLiteFloat32, "output_state",
                {kDefaultOutputSize}, MakeNoQuantization(),
                /*is_variable=*/true),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                cell_state, kTfLiteFloat32, "cell_state", {kDefaultCellSize},
                MakeNoQuantization(), /*is_variable=*/true),
            kTfLiteOk);
  ASSERT_EQ(subgraph.SetTensorParametersReadWrite(
                output, kTfLiteFloat32, "output", {kBatch, kDefaultOutputSize},
                MakeNoQuantization()),
            kTfLiteOk);
  std::vector<int8_t> projection_data(kDefaultOutputSize * kDefaultCellSize, 1);
  ASSERT_EQ(subgraph.SetTensorParametersReadOnly(
                projection_weights, kTfLiteInt8, "projection",
                {kDefaultOutputSize, kDefaultCellSize},
                MakeAffineQuantization(1.0f, 0),
                reinterpret_cast<const char*>(projection_data.data()),
                projection_data.size()),
            kTfLiteOk);

  std::vector<int> node_inputs(24, kTfLiteOptionalTensor);
  node_inputs[lstm_full::kInputTensor] = input;
  node_inputs[lstm_full::kInputToForgetWeightsTensor] = input_to_forget_weights;
  node_inputs[lstm_full::kInputToCellWeightsTensor] = input_to_cell_weights;
  node_inputs[lstm_full::kInputToOutputWeightsTensor] = input_to_output_weights;
  node_inputs[lstm_full::kRecurrentToForgetWeightsTensor] =
      recurrent_to_forget_weights;
  node_inputs[lstm_full::kRecurrentToCellWeightsTensor] =
      recurrent_to_cell_weights;
  node_inputs[lstm_full::kRecurrentToOutputWeightsTensor] =
      recurrent_to_output_weights;
  node_inputs[lstm_full::kForgetGateBiasTensor] = forget_gate_bias;
  node_inputs[lstm_full::kCellGateBiasTensor] = cell_gate_bias;
  node_inputs[lstm_full::kOutputGateBiasTensor] = output_gate_bias;
  node_inputs[lstm_full::kProjectionWeightsTensor] = projection_weights;
  node_inputs[lstm_full::kOutputStateTensor] = output_state;
  node_inputs[lstm_full::kCellStateTensor] = cell_state;

  auto* params =
      static_cast<TfLiteLSTMParams*>(malloc(sizeof(TfLiteLSTMParams)));
  memset(params, 0, sizeof(TfLiteLSTMParams));
  params->activation = kTfLiteActTanh;
  params->kernel_type = kTfLiteLSTMFullKernel;
  TfLiteRegistration lstm = *ops::builtin::Register_LSTM();
  lstm.builtin_code = BuiltinOperator_LSTM;
  ASSERT_EQ(subgraph.AddNodeWithParameters(node_inputs, {output}, {}, nullptr,
                                           0, params, &lstm, nullptr),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetInputs({input, output_state, cell_state}),
            kTfLiteOk);
  ASSERT_EQ(interpreter.SetOutputs({output}), kTfLiteOk);

  const TfLiteStatus allocate_status = interpreter.AllocateTensors();
  if (allocate_status == kTfLiteOk) {
    // Before the kernel validated its sparse weights, the model prepared and
    // the sparse matrix-vector kernel read its 16-wide blocks past the end of
    // the one-byte-per-element compressed buffers. Under AddressSanitizer this
    // Invoke reports the out-of-bounds read.
    float* input_data = interpreter.typed_tensor<float>(input);
    ASSERT_NE(input_data, nullptr);
    for (int i = 0; i < kBatch * kDefaultInputSize; ++i) {
      input_data[i] = 1.0f;
    }
    interpreter.Invoke();
  }
  EXPECT_NE(allocate_status, kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNullDimMetadata) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->dim_metadata[1].array_segments);
    TfLiteIntArrayFree(s->dim_metadata[1].array_indices);
    free(s->dim_metadata);
    s->dim_metadata = nullptr;
    s->dim_metadata_size = 0;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsWrongDim1Format) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->dim_metadata[1].array_segments);
    TfLiteIntArrayFree(s->dim_metadata[1].array_indices);
    s->dim_metadata[1].array_segments = nullptr;
    s->dim_metadata[1].array_indices = nullptr;
    s->dim_metadata[1].format = kTfLiteDimDense;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNullArraySegments) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->dim_metadata[1].array_segments);
    s->dim_metadata[1].array_segments = nullptr;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, RejectsNullArrayIndices) {
  HybridSparseLstmOptions opts;
  opts.sparsity_mutator = [](TfLiteSparsity* s) {
    TfLiteIntArrayFree(s->dim_metadata[1].array_indices);
    s->dim_metadata[1].array_indices = nullptr;
  };
  EXPECT_NE(BuildAndPrepareLstm(opts), kTfLiteOk);
}

TEST(SparseLstmTest, HybridSparseLstmWithoutProjectionRuns) {
  HybridSparseLstmOptions opts;
  opts.include_projection = false;
  std::vector<float> outputs;
  ASSERT_EQ(BuildAndPrepareLstm(opts, /*invoke_if_ok=*/true, &outputs),
            kTfLiteOk);
  ASSERT_EQ(outputs.size(), static_cast<size_t>(kDefaultOutputSize));
  for (float v : outputs) {
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GT(v, 0.0f);
  }
}

}  // namespace
}  // namespace tflite
