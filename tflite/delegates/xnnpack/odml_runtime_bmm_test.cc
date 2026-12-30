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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tflite/converter/schema/schema_conversion_utils.h"
#include "tflite/c/c_api_types.h"
#include "tflite/core/c/common.h"
#include "tflite/core/interpreter_builder.h"
#include "tflite/core/kernels/register.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"
#include "tflite/interpreter.h"
#include "tflite/kernels/kernel_util.h"
#include "tflite/schema/schema_generated.h"
#include "tflite/version.h"

namespace tflite {
namespace xnnpack {
namespace {

enum class RuntimeBmmOpKind {
  kStablehloComposite,
  kCustom,
};

struct RuntimeBmmConfig {
  RuntimeBmmOpKind kind = RuntimeBmmOpKind::kStablehloComposite;
  std::vector<int32_t> a_shape;
  std::vector<int32_t> b_shape;
  std::vector<int32_t> param_shape = {1, 1, 1, 7};
  TensorType b_type = TensorType_INT8;
  TensorType param_type = TensorType_INT32;
  float b_scale = 0.05f;
  int64_t b_zero_point = 0;
  bool static_b = false;
  bool quantize_param = false;

  std::optional<bool> is_src = false;
  std::optional<bool> is_global = true;
  std::optional<float> attr_scale;
  std::optional<int64_t> attr_sliding_window_size;
  bool invalid_is_src_attr = false;

  // When > 0 (and kind == kStablehloComposite), populates the composite's
  // decomposition subgraph with the Gemma 4 sliding-window start prefix:
  //   SLICE(param[0]) -> ADD(1) -> SUB(W) -> MAXIMUM(0).
  int32_t decomp_sliding_window_size = 0;
};

struct ParamStep {
  int64_t pos = 0;
  int64_t end = 0;
};

std::vector<int32_t> ComputeOutputShape(const std::vector<int32_t>& a_shape,
                                        const std::vector<int32_t>& b_shape) {
  const size_t rank_a = a_shape.size();
  const size_t rank_b = b_shape.size();
  const size_t rank_out = std::max(rank_a, rank_b);
  std::vector<int32_t> out(rank_out, 1);
  for (size_t d = 0; d + 2 < rank_out; ++d) {
    const int32_t da =
        (d < rank_out - rank_a) ? 1 : a_shape[d - (rank_out - rank_a)];
    const int32_t db =
        (d < rank_out - rank_b) ? 1 : b_shape[d - (rank_out - rank_b)];
    out[d] = std::max(da, db);
  }
  out[rank_out - 2] = a_shape[rank_a - 2];
  out[rank_out - 1] = b_shape[rank_b - 2];
  return out;
}

size_t NumElems(const std::vector<int32_t>& shape) {
  size_t n = 1;
  for (int32_t d : shape) n *= static_cast<size_t>(d);
  return n;
}

flatbuffers::Offset<Buffer> CreateInt32Buffer(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<int32_t>& values) {
  const auto* ptr = reinterpret_cast<const uint8_t*>(values.data());
  return CreateBuffer(
      builder, builder.CreateVector(ptr, values.size() * sizeof(int32_t)));
}

std::vector<char> CreateRuntimeBmmModel(const RuntimeBmmConfig& config) {
  const std::vector<int32_t> out_shape =
      ComputeOutputShape(config.a_shape, config.b_shape);
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes;
  if (config.kind == RuntimeBmmOpKind::kStablehloComposite) {
    operator_codes.push_back(
        CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE));
  } else {
    operator_codes.push_back(
        CreateOperatorCode(builder, BuiltinOperator_CUSTOM,
                           builder.CreateString("odml.runtime_bmm")));
  }

  std::vector<flatbuffers::Offset<Buffer>> buffers;
  // Buffer 0: empty (dynamic tensors).
  buffers.push_back(CreateBuffer(builder, builder.CreateVector({})));

  uint32_t b_buffer_idx = 0;
  if (config.static_b) {
    const size_t n = NumElems(config.b_shape);
    const size_t bytes =
        n * (config.b_type == TensorType_INT8 ? sizeof(int8_t) : sizeof(float));
    std::vector<uint8_t> zeros(bytes, 0);
    b_buffer_idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(CreateBuffer(builder, builder.CreateVector(zeros)));
  }

  auto make_b_quant = [&]() -> flatbuffers::Offset<QuantizationParameters> {
    if (config.b_type != TensorType_INT8) return 0;
    return CreateQuantizationParameters(
        builder, /*min=*/0, /*max=*/0,
        builder.CreateVector<float>({config.b_scale}),
        builder.CreateVector<int64_t>({config.b_zero_point}),
        QuantizationDetails_NONE, 0, /*quantized_dimension=*/0);
  };

  auto make_param_quant = [&]() -> flatbuffers::Offset<QuantizationParameters> {
    if (!config.quantize_param) return 0;
    return CreateQuantizationParameters(builder, /*min=*/0, /*max=*/0,
                                        builder.CreateVector<float>({1.0f}),
                                        builder.CreateVector<int64_t>({0}));
  };

  std::vector<flatbuffers::Offset<Tensor>> tensors;
  // Tensor 0: A (FP32)
  tensors.push_back(CreateTensor(builder,
                                 builder.CreateVector<int32_t>(config.a_shape),
                                 TensorType_FLOAT32));
  // Tensor 1: B (INT8 or FP32)
  tensors.push_back(CreateTensor(
      builder, builder.CreateVector<int32_t>(config.b_shape), config.b_type,
      /*buffer=*/b_buffer_idx, /*name=*/0, make_b_quant()));
  // Tensor 2: param (INT32 or INT64)
  tensors.push_back(CreateTensor(
      builder, builder.CreateVector<int32_t>(config.param_shape),
      config.param_type, /*buffer=*/0, /*name=*/0, make_param_quant()));
  // Tensor 3: output (FP32)
  tensors.push_back(CreateTensor(
      builder, builder.CreateVector<int32_t>(out_shape), TensorType_FLOAT32));

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    if (config.invalid_is_src_attr) {
      fbb.Int("is_src", 1);
    } else if (config.is_src.has_value()) {
      fbb.Bool("is_src", *config.is_src);
    }
    if (config.is_global.has_value()) {
      fbb.Bool("is_global", *config.is_global);
    }
    if (config.attr_scale.has_value()) {
      fbb.Float("scale", *config.attr_scale);
    } else if (config.b_type == TensorType_INT8) {
      fbb.Float("scale", config.b_scale);
    }
    if (config.attr_sliding_window_size.has_value()) {
      fbb.Int("sliding_window_size", *config.attr_sliding_window_size);
    }
  });
  fbb.Finish();
  std::vector<uint8_t> attr_buf = fbb.GetBuffer();

  std::vector<flatbuffers::Offset<Operator>> operators;
  if (config.kind == RuntimeBmmOpKind::kStablehloComposite) {
    auto composite_options = CreateStableHLOCompositeOptionsDirect(
        builder, "odml.runtime_bmm", /*decomposition_subgraph_index=*/1,
        &attr_buf);
    operators.push_back(CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0, 1, 2}),
        builder.CreateVector<int32_t>({3}), BuiltinOptions_NONE, 0,
        /*custom_options=*/0, CustomOptionsFormat_FLEXBUFFERS,
        /*mutating_variable_inputs=*/0, /*intermediates=*/0,
        /*large_custom_options_offset=*/0, /*large_custom_options_size=*/0,
        BuiltinOptions2_StableHLOCompositeOptions, composite_options.Union()));
  } else {
    operators.push_back(CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0, 1, 2}),
        builder.CreateVector<int32_t>({3}), BuiltinOptions_NONE, 0,
        builder.CreateVector<uint8_t>(attr_buf),
        CustomOptionsFormat_FLEXBUFFERS));
  }

  std::vector<int32_t> subgraph_inputs = {0, 1, 2};
  if (config.static_b) {
    subgraph_inputs = {0, 2};
  }

  std::vector<flatbuffers::Offset<SubGraph>> subgraphs;
  subgraphs.push_back(CreateSubGraph(
      builder, builder.CreateVector(tensors),
      builder.CreateVector<int32_t>(subgraph_inputs),
      builder.CreateVector<int32_t>({3}), builder.CreateVector(operators)));

  if (config.kind == RuntimeBmmOpKind::kStablehloComposite) {
    std::vector<flatbuffers::Offset<Tensor>> decomp_tensors;
    decomp_tensors.push_back(
        CreateTensor(builder, builder.CreateVector<int32_t>(config.a_shape),
                     TensorType_FLOAT32));
    decomp_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>(config.b_shape), config.b_type,
        /*buffer=*/0, /*name=*/0, make_b_quant()));
    decomp_tensors.push_back(
        CreateTensor(builder, builder.CreateVector<int32_t>(config.param_shape),
                     config.param_type));
    decomp_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>(out_shape), TensorType_FLOAT32));

    std::vector<flatbuffers::Offset<Operator>> decomp_ops;
    if (config.decomp_sliding_window_size > 0) {
      const uint32_t slice_opcode =
          static_cast<uint32_t>(operator_codes.size());
      operator_codes.push_back(
          CreateOperatorCode(builder, BuiltinOperator_SLICE));
      const uint32_t add_opcode = static_cast<uint32_t>(operator_codes.size());
      operator_codes.push_back(
          CreateOperatorCode(builder, BuiltinOperator_ADD));
      const uint32_t sub_opcode = static_cast<uint32_t>(operator_codes.size());
      operator_codes.push_back(
          CreateOperatorCode(builder, BuiltinOperator_SUB));
      const uint32_t max_opcode = static_cast<uint32_t>(operator_codes.size());
      operator_codes.push_back(
          CreateOperatorCode(builder, BuiltinOperator_MAXIMUM));

      const int param_rank = static_cast<int>(config.param_shape.size());
      const uint32_t begin_buf = static_cast<uint32_t>(buffers.size());
      buffers.push_back(
          CreateInt32Buffer(builder, std::vector<int32_t>(param_rank, 0)));
      const uint32_t size_buf = static_cast<uint32_t>(buffers.size());
      buffers.push_back(
          CreateInt32Buffer(builder, std::vector<int32_t>(param_rank, 1)));
      const uint32_t one_buf = static_cast<uint32_t>(buffers.size());
      buffers.push_back(CreateInt32Buffer(builder, {1}));
      const uint32_t win_buf = static_cast<uint32_t>(buffers.size());
      buffers.push_back(
          CreateInt32Buffer(builder, {config.decomp_sliding_window_size}));
      const uint32_t zero_buf = static_cast<uint32_t>(buffers.size());
      buffers.push_back(CreateInt32Buffer(builder, {0}));

      std::vector<int32_t> unit_shape(param_rank, 1);
      // 4: begin, 5: size, 6: one, 7: W, 8: zero
      // 9: pos, 10: pos+1, 11: pos+1-W, 12: start
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>({param_rank}),
                       TensorType_INT32, begin_buf));
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>({param_rank}),
                       TensorType_INT32, size_buf));
      decomp_tensors.push_back(CreateTensor(builder,
                                            builder.CreateVector<int32_t>({}),
                                            TensorType_INT32, one_buf));
      decomp_tensors.push_back(CreateTensor(builder,
                                            builder.CreateVector<int32_t>({}),
                                            TensorType_INT32, win_buf));
      decomp_tensors.push_back(CreateTensor(builder,
                                            builder.CreateVector<int32_t>({}),
                                            TensorType_INT32, zero_buf));
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>(unit_shape),
                       TensorType_INT32));
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>(unit_shape),
                       TensorType_INT32));
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>(unit_shape),
                       TensorType_INT32));
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>(unit_shape),
                       TensorType_INT32));

      decomp_ops.push_back(CreateOperator(
          builder, slice_opcode, builder.CreateVector<int32_t>({2, 4, 5}),
          builder.CreateVector<int32_t>({9})));
      decomp_ops.push_back(CreateOperator(
          builder, add_opcode, builder.CreateVector<int32_t>({9, 6}),
          builder.CreateVector<int32_t>({10}), BuiltinOptions_AddOptions,
          CreateAddOptions(builder).Union()));
      decomp_ops.push_back(CreateOperator(
          builder, sub_opcode, builder.CreateVector<int32_t>({10, 7}),
          builder.CreateVector<int32_t>({11}), BuiltinOptions_SubOptions,
          CreateSubOptions(builder).Union()));
      decomp_ops.push_back(CreateOperator(
          builder, max_opcode, builder.CreateVector<int32_t>({11, 8}),
          builder.CreateVector<int32_t>({12}),
          BuiltinOptions_MaximumMinimumOptions,
          CreateMaximumMinimumOptions(builder).Union()));
    }

    subgraphs.push_back(CreateSubGraph(
        builder, builder.CreateVector(decomp_tensors),
        builder.CreateVector<int32_t>({0, 1, 2}),
        builder.CreateVector<int32_t>({3}), builder.CreateVector(decomp_ops)));
  }

  auto model = CreateModel(builder, TFLITE_SCHEMA_VERSION,
                           builder.CreateVector(operator_codes),
                           builder.CreateVector(subgraphs),
                           builder.CreateString("odml.runtime_bmm model"),
                           builder.CreateVector(buffers));
  builder.Finish(model);
  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

TfLiteRegistration* RegisterFailCustomRuntimeBmm() {
  static TfLiteRegistration reg = {
      /*init=*/nullptr,
      /*free=*/nullptr,
      /*prepare=*/
      [](TfLiteContext* context, TfLiteNode*) -> TfLiteStatus {
        return kTfLiteOk;
      },
      /*invoke=*/
      [](TfLiteContext* context, TfLiteNode*) -> TfLiteStatus {
        TF_LITE_KERNEL_LOG(
            context,
            "odml.runtime_bmm custom op fell back instead of delegating");
        return kTfLiteError;
      },
  };
  return &reg;
}

std::pair<size_t, size_t> ExpectedWindow(const RuntimeBmmConfig& config,
                                         size_t s_max, ParamStep step) {
  size_t s_end = s_max;
  size_t s_start = 0;
  const size_t num_param = NumElems(config.param_shape);
  const int64_t active_val = (num_param >= 2) ? step.end : step.pos;
  if (active_val > 0) {
    s_end = std::min<size_t>(static_cast<size_t>(active_val), s_max);
  }
  size_t w = 0;
  if (config.attr_sliding_window_size.has_value()) {
    w = static_cast<size_t>(*config.attr_sliding_window_size);
  } else if (config.is_global.has_value() && !*config.is_global &&
             config.kind == RuntimeBmmOpKind::kStablehloComposite &&
             config.decomp_sliding_window_size > 0) {
    w = static_cast<size_t>(config.decomp_sliding_window_size);
  }
  if (w > 0 && num_param >= 2 && step.pos >= 0) {
    const uint64_t pos_plus_one = static_cast<uint64_t>(step.pos) + 1;
    if (pos_plus_one > w) {
      s_start =
          std::min<size_t>(static_cast<size_t>(pos_plus_one - w), s_end - 1);
    }
  }
  return {s_start, s_end};
}

std::vector<float> ReferenceRuntimeBmm(const std::vector<int32_t>& a_shape,
                                       const std::vector<float>& a_data,
                                       const std::vector<int32_t>& b_shape,
                                       const std::vector<float>& b_dequant,
                                       bool is_src, size_t s_start,
                                       size_t s_end) {
  const std::vector<int32_t> out_shape = ComputeOutputShape(a_shape, b_shape);
  const size_t rank_a = a_shape.size();
  const size_t rank_b = b_shape.size();
  const size_t rank_out = out_shape.size();
  const size_t m = static_cast<size_t>(out_shape[rank_out - 2]);
  const size_t n = static_cast<size_t>(out_shape[rank_out - 1]);
  const size_t k = static_cast<size_t>(a_shape[rank_a - 1]);

  std::vector<size_t> batch_dims(rank_out - 2);
  size_t total_batches = 1;
  for (size_t d = 0; d + 2 < rank_out; ++d) {
    batch_dims[d] = static_cast<size_t>(out_shape[d]);
    total_batches *= batch_dims[d];
  }

  std::vector<size_t> a_batch_strides(rank_out - 2, 0);
  std::vector<size_t> b_batch_strides(rank_out - 2, 0);
  size_t stride_a = m * k;
  for (int d = static_cast<int>(rank_a) - 3; d >= 0; --d) {
    const size_t out_d = (rank_out - rank_a) + static_cast<size_t>(d);
    a_batch_strides[out_d] = (a_shape[d] == 1) ? 0 : stride_a;
    stride_a *= static_cast<size_t>(a_shape[d]);
  }
  size_t stride_b = n * k;
  for (int d = static_cast<int>(rank_b) - 3; d >= 0; --d) {
    const size_t out_d = (rank_out - rank_b) + static_cast<size_t>(d);
    b_batch_strides[out_d] = (b_shape[d] == 1) ? 0 : stride_b;
    stride_b *= static_cast<size_t>(b_shape[d]);
  }

  std::vector<float> out(total_batches * m * n, 0.0f);
  for (size_t b_flat = 0; b_flat < total_batches; ++b_flat) {
    size_t rem = b_flat;
    size_t a_base = 0;
    size_t b_base = 0;
    for (int d = static_cast<int>(rank_out) - 3; d >= 0; --d) {
      const size_t idx = rem % batch_dims[d];
      rem /= batch_dims[d];
      a_base += idx * a_batch_strides[d];
      b_base += idx * b_batch_strides[d];
    }
    const size_t out_base = b_flat * m * n;
    for (size_t i = 0; i < m; ++i) {
      if (!is_src) {
        for (size_t j = s_start; j < s_end; ++j) {
          double acc = 0.0;
          for (size_t kk = 0; kk < k; ++kk) {
            acc += static_cast<double>(a_data[a_base + i * k + kk]) *
                   static_cast<double>(b_dequant[b_base + j * k + kk]);
          }
          out[out_base + i * n + j] = static_cast<float>(acc);
        }
      } else {
        for (size_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (size_t kk = s_start; kk < s_end; ++kk) {
            acc += static_cast<double>(a_data[a_base + i * k + kk]) *
                   static_cast<double>(b_dequant[b_base + j * k + kk]);
          }
          out[out_base + i * n + j] = static_cast<float>(acc);
        }
      }
    }
  }
  return out;
}

void WriteParamTensor(TfLiteTensor* param, ParamStep step) {
  const size_t n = static_cast<size_t>(NumElements(param));
  if (param->type == kTfLiteInt32) {
    auto* data = param->data.i32;
    std::memset(data, 0, n * sizeof(int32_t));
    if (n >= 1) data[0] = static_cast<int32_t>(step.pos);
    if (n >= 2) data[1] = static_cast<int32_t>(step.end);
    if (n >= 3) data[2] = static_cast<int32_t>(step.end);
  } else {
    auto* data = param->data.i64;
    std::memset(data, 0, n * sizeof(int64_t));
    if (n >= 1) data[0] = step.pos;
    if (n >= 2) data[1] = step.end;
    if (n >= 3) data[2] = step.end;
  }
}

void VerifyDelegatedStep(Interpreter& interpreter,
                         const RuntimeBmmConfig& config,
                         const std::vector<int32_t>& a_shape,
                         const std::vector<int32_t>& b_shape, ParamStep step,
                         std::mt19937& rng, float tol = -1.0f) {
  if (tol < 0.0f) {
    // Dynamic quantization of A (fp32 -> qdint8) has ~1/255 step size per
    // input element along K; scale tolerance accordingly for INT8 B.
    const size_t k_dim = static_cast<size_t>(a_shape.back());
    tol = (config.b_type == TensorType_INT8)
              ? std::max(0.05f, 0.02f * std::sqrt(static_cast<float>(k_dim)) *
                                    config.b_scale * 127.0f)
              : 1e-3f;
  }
  const bool is_src = config.is_src.value_or(false);
  const size_t rank_b = b_shape.size();
  const size_t s_max =
      static_cast<size_t>(is_src ? b_shape[rank_b - 1] : b_shape[rank_b - 2]);
  const auto [s_start, s_end] = ExpectedWindow(config, s_max, step);

  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> idist(-120, 120);
  const float kNan = std::numeric_limits<float>::quiet_NaN();

  const size_t a_elems = NumElems(a_shape);
  const size_t b_elems = NumElems(b_shape);
  std::vector<float> a_vals(a_elems);
  for (float& v : a_vals) v = fdist(rng);

  // Poison inactive A slots with NaN when is_src == true.
  if (is_src) {
    const size_t outer_a = a_elems / s_max;
    for (size_t r = 0; r < outer_a; ++r) {
      for (size_t s = 0; s < s_start; ++s) a_vals[r * s_max + s] = kNan;
      for (size_t s = s_end; s < s_max; ++s) a_vals[r * s_max + s] = kNan;
    }
  }

  std::vector<float> b_dequant(b_elems);
  TfLiteTensor* b_tensor = interpreter.input_tensor(1);
  if (config.b_type == TensorType_INT8) {
    int8_t* b_ptr = b_tensor->data.int8;
    for (size_t i = 0; i < b_elems; ++i) {
      const int8_t q = static_cast<int8_t>(idist(rng));
      b_ptr[i] = q;
      b_dequant[i] = static_cast<float>(q) * config.b_scale;
    }
    // Poison inactive B slots with extreme INT8 values.
    if (!is_src) {
      const size_t h = static_cast<size_t>(b_shape[rank_b - 1]);
      const size_t batch_b = b_elems / (s_max * h);
      for (size_t b = 0; b < batch_b; ++b) {
        for (size_t s = 0; s < s_start; ++s) {
          for (size_t hh = 0; hh < h; ++hh) {
            b_ptr[(b * s_max + s) * h + hh] = 127;
            b_dequant[(b * s_max + s) * h + hh] = 127.0f * config.b_scale;
          }
        }
        for (size_t s = s_end; s < s_max; ++s) {
          for (size_t hh = 0; hh < h; ++hh) {
            b_ptr[(b * s_max + s) * h + hh] = -127;
            b_dequant[(b * s_max + s) * h + hh] = -127.0f * config.b_scale;
          }
        }
      }
    } else {
      const size_t outer_b = b_elems / s_max;
      for (size_t r = 0; r < outer_b; ++r) {
        for (size_t s = 0; s < s_start; ++s) {
          b_ptr[r * s_max + s] = 127;
          b_dequant[r * s_max + s] = 127.0f * config.b_scale;
        }
        for (size_t s = s_end; s < s_max; ++s) {
          b_ptr[r * s_max + s] = -127;
          b_dequant[r * s_max + s] = -127.0f * config.b_scale;
        }
      }
    }
  } else {
    float* b_ptr = b_tensor->data.f;
    for (size_t i = 0; i < b_elems; ++i) {
      b_dequant[i] = fdist(rng);
      b_ptr[i] = b_dequant[i];
    }
    // Poison inactive FP32 B slots with NaN.
    if (!is_src) {
      const size_t h = static_cast<size_t>(b_shape[rank_b - 1]);
      const size_t batch_b = b_elems / (s_max * h);
      for (size_t b = 0; b < batch_b; ++b) {
        for (size_t s = 0; s < s_start; ++s) {
          for (size_t hh = 0; hh < h; ++hh) {
            b_ptr[(b * s_max + s) * h + hh] = kNan;
          }
        }
        for (size_t s = s_end; s < s_max; ++s) {
          for (size_t hh = 0; hh < h; ++hh) {
            b_ptr[(b * s_max + s) * h + hh] = kNan;
          }
        }
      }
    } else {
      const size_t outer_b = b_elems / s_max;
      for (size_t r = 0; r < outer_b; ++r) {
        for (size_t s = 0; s < s_start; ++s) b_ptr[r * s_max + s] = kNan;
        for (size_t s = s_end; s < s_max; ++s) b_ptr[r * s_max + s] = kNan;
      }
    }
  }

  std::memcpy(interpreter.input_tensor(0)->data.f, a_vals.data(),
              a_elems * sizeof(float));
  WriteParamTensor(interpreter.input_tensor(2), step);

  // Poison output with NaN before Invoke to verify inactive output slots are
  // cleanly zeroed rather than retaining stale bytes.
  TfLiteTensor* out_tensor = interpreter.output_tensor(0);
  const size_t out_elems = static_cast<size_t>(NumElements(out_tensor));
  std::fill(out_tensor->data.f, out_tensor->data.f + out_elems, kNan);

  ASSERT_EQ(interpreter.Invoke(), kTfLiteOk);

  const std::vector<float> expected = ReferenceRuntimeBmm(
      a_shape, a_vals, b_shape, b_dequant, is_src, s_start, s_end);
  ASSERT_EQ(expected.size(), out_elems);
  const float* actual = out_tensor->data.f;
  for (size_t i = 0; i < out_elems; ++i) {
    ASSERT_FALSE(std::isnan(actual[i]))
        << "NaN at index " << i << " (s_start=" << s_start
        << ", s_end=" << s_end << ")";
    EXPECT_NEAR(actual[i], expected[i],
                tol * std::max(1.0f, std::abs(expected[i])))
        << "mismatch at index " << i << " (s_start=" << s_start
        << ", s_end=" << s_end << ")";
  }
}

void RunAndVerifyRuntimeBmm(const RuntimeBmmConfig& config,
                            const std::vector<ParamStep>& steps,
                            uint32_t extra_delegate_flags = 0,
                            int num_threads = 0, float tol = -1.0f) {
  std::vector<char> buffer = CreateRuntimeBmmModel(config);
  const Model* model = GetModel(buffer.data());
  ASSERT_NE(model, nullptr);

  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  if (config.kind == RuntimeBmmOpKind::kCustom) {
    resolver.AddCustom("odml.runtime_bmm", RegisterFailCustomRuntimeBmm());
  }
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | extra_delegate_flags;
  if (num_threads > 0) {
    options.num_threads = num_threads;
  }
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      delegate(TfLiteXNNPackDelegateCreate(&options),
               TfLiteXNNPackDelegateDelete);
  ASSERT_NE(delegate, nullptr);

  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_FALSE(interpreter->execution_plan().empty());
  for (int node_idx : interpreter->execution_plan()) {
    const auto* node_and_reg = interpreter->node_and_registration(node_idx);
    ASSERT_NE(node_and_reg, nullptr);
    ASSERT_NE(node_and_reg->second.custom_name, nullptr);
    EXPECT_STREQ(node_and_reg->second.custom_name, "TfLiteXNNPackDelegate");
  }

  std::mt19937 rng(42);
  for (ParamStep step : steps) {
    VerifyDelegatedStep(*interpreter, config, config.a_shape, config.b_shape,
                        step, rng, tol);
  }
}

void ExpectRejected(const RuntimeBmmConfig& config,
                    uint32_t extra_delegate_flags = 0) {
  std::vector<char> buffer = CreateRuntimeBmmModel(config);
  const Model* model = GetModel(buffer.data());
  ASSERT_NE(model, nullptr);

  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  if (config.kind == RuntimeBmmOpKind::kCustom) {
    resolver.AddCustom("odml.runtime_bmm", RegisterFailCustomRuntimeBmm());
  }
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);

  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | extra_delegate_flags;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      delegate(TfLiteXNNPackDelegateCreate(&options),
               TfLiteXNNPackDelegateDelete);
  ASSERT_NE(delegate, nullptr);

  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  const TfLiteStatus status =
      interpreter->ModifyGraphWithDelegate(delegate.get());
  if (status == kTfLiteOk) {
    for (int node_idx : interpreter->execution_plan()) {
      const auto* node_and_reg = interpreter->node_and_registration(node_idx);
      ASSERT_NE(node_and_reg, nullptr);
      EXPECT_EQ(node_and_reg->first.delegate, nullptr);
    }
  } else {
    EXPECT_EQ(status, kTfLiteDelegateError);
  }
}

TEST(OdmlRuntimeBmmTest, CompositeGlobalInt8QKT) {
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 1, 8, 16};
  cfg.b_shape = {1, 1, 32, 16};
  cfg.b_type = TensorType_INT8;
  cfg.is_src = false;
  cfg.is_global = true;
  RunAndVerifyRuntimeBmm(cfg, {{0, 1},
                               {6, 7},
                               {12, 13},
                               {31, 32},
                               {2, 3},
                               {0, 0},
                               {0, -5},
                               {0, 100},
                               {16, 17}});
}

TEST(OdmlRuntimeBmmTest, CompositeGlobalInt8PV) {
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 1, 8, 32};
  cfg.b_shape = {1, 1, 16, 32};
  cfg.b_type = TensorType_INT8;
  cfg.b_scale = 0.03f;
  cfg.is_src = true;
  cfg.is_global = true;
  RunAndVerifyRuntimeBmm(
      cfg, {{0, 1}, {4, 5}, {18, 19}, {31, 32}, {1, 2}, {0, 0}, {0, 50}});
}

TEST(OdmlRuntimeBmmTest, CompositeLocalSlidingWindowFromDecompQKTAndPV) {
  const std::vector<ParamStep> steps = {
      {0, 1},    // [0, 1)
      {4, 5},    // [0, 5)
      {7, 8},    // [0, 8)
      {8, 9},    // [1, 9) - window starts sliding
      {12, 13},  // [5, 13) - steady-state W=8 (same s_len, shifted b_ptr)
      {23, 24},  // [16, 24) - s_start > 0 and s_end == S_max (ASAN boundary)
      {0, 12},   // [0, 12) - prefill chunk 0
      {12, 24},  // [5, 24) - prefill chunk 1 (W + T - 1 = 19)
      {2, 3},    // [0, 3) - shrink back
  };

  RuntimeBmmConfig qkt;
  qkt.a_shape = {1, 1, 4, 12};
  qkt.b_shape = {1, 1, 24, 12};
  qkt.b_type = TensorType_INT8;
  qkt.is_src = false;
  qkt.is_global = false;
  qkt.decomp_sliding_window_size = 8;
  RunAndVerifyRuntimeBmm(qkt, steps);

  RuntimeBmmConfig pv;
  pv.a_shape = {1, 1, 4, 24};
  pv.b_shape = {1, 1, 12, 24};
  pv.b_type = TensorType_INT8;
  pv.is_src = true;
  pv.is_global = false;
  pv.decomp_sliding_window_size = 8;
  RunAndVerifyRuntimeBmm(pv, steps);
}

TEST(OdmlRuntimeBmmTest,
     CompositeLocalWithoutSlidingWindowDecompUsesFullActive) {
  // Mirrors LoRA `odml.runtime_bmm` ops which set is_global=false without a
  // sliding-window decomposition: must attend to [0, s_end), never truncating.
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 1, 4, 8};
  cfg.b_shape = {1, 1, 20, 8};
  cfg.b_type = TensorType_INT8;
  cfg.is_src = false;
  cfg.is_global = false;
  cfg.decomp_sliding_window_size = 0;
  RunAndVerifyRuntimeBmm(cfg, {{12, 13}, {19, 20}, {5, 6}});
}

TEST(OdmlRuntimeBmmTest, CustomOpMultiBatchFp32ExplicitSlidingWindowInt64) {
  const std::vector<ParamStep> steps = {{0, 1},   {5, 6},  {6, 7},
                                        {15, 16}, {8, 12}, {2, 3}};

  RuntimeBmmConfig qkt;
  qkt.kind = RuntimeBmmOpKind::kCustom;
  qkt.a_shape = {2, 1, 3, 8};
  qkt.b_shape = {2, 1, 16, 8};
  qkt.b_type = TensorType_FLOAT32;
  qkt.param_type = TensorType_INT64;
  qkt.is_src = false;
  qkt.is_global = false;
  qkt.attr_sliding_window_size = 6;
  RunAndVerifyRuntimeBmm(qkt, steps);

  RuntimeBmmConfig pv;
  pv.kind = RuntimeBmmOpKind::kCustom;
  pv.a_shape = {2, 1, 3, 16};
  pv.b_shape = {2, 1, 8, 16};
  pv.b_type = TensorType_FLOAT32;
  pv.param_type = TensorType_INT64;
  pv.is_src = true;
  pv.is_global = false;
  pv.attr_sliding_window_size = 6;
  RunAndVerifyRuntimeBmm(pv, steps);
}

TEST(OdmlRuntimeBmmTest, SingleElemParamBroadcastAndSingleOuterRow) {
  // Broadcast batch (A=[2, 4, 8], B=[1, 16, 8]) with 1-element param.
  RuntimeBmmConfig qkt;
  qkt.a_shape = {2, 4, 8};
  qkt.b_shape = {1, 16, 8};
  qkt.param_shape = {1};
  qkt.b_type = TensorType_INT8;
  qkt.is_src = false;
  qkt.is_global = true;
  RunAndVerifyRuntimeBmm(qkt, {{1, 0}, {7, 0}, {16, 0}, {3, 0}});

  // outer_a == 1 && outer_b == 1 zero-copy path for is_src=true.
  RuntimeBmmConfig pv;
  pv.a_shape = {1, 1, 1, 16};
  pv.b_shape = {1, 1, 1, 16};
  pv.param_shape = {1, 1, 1, 7};
  pv.b_type = TensorType_INT8;
  pv.is_src = true;
  pv.is_global = false;
  pv.attr_sliding_window_size = 5;
  RunAndVerifyRuntimeBmm(pv, {{0, 1}, {4, 5}, {5, 6}, {15, 16}});
}

TEST(OdmlRuntimeBmmTest, ResizeInputTensorUpdatesSMax) {
  for (bool is_src : {false, true}) {
    RuntimeBmmConfig cfg;
    cfg.a_shape = is_src ? std::vector<int32_t>{1, 1, 4, 32}
                         : std::vector<int32_t>{1, 1, 4, 12};
    cfg.b_shape = is_src ? std::vector<int32_t>{1, 1, 12, 32}
                         : std::vector<int32_t>{1, 1, 32, 12};
    cfg.b_type = TensorType_INT8;
    cfg.is_src = is_src;
    cfg.is_global = false;
    cfg.decomp_sliding_window_size = 8;

    std::vector<char> buffer = CreateRuntimeBmmModel(cfg);
    const Model* model = GetModel(buffer.data());
    ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
    std::unique_ptr<Interpreter> interpreter;
    ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);

    TfLiteXNNPackDelegateOptions options =
        TfLiteXNNPackDelegateOptionsDefault();
    options.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8;
    std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
        delegate(TfLiteXNNPackDelegateCreate(&options),
                 TfLiteXNNPackDelegateDelete);
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

    std::mt19937 rng(7);
    VerifyDelegatedStep(*interpreter, cfg, cfg.a_shape, cfg.b_shape, {19, 20},
                        rng);

    // Resize S_max from 32 -> 16 (mirrors LiteRT-LM 32003 -> 2048 resize).
    std::vector<int32_t> resized_a = cfg.a_shape;
    std::vector<int32_t> resized_b = cfg.b_shape;
    if (is_src) {
      resized_a[3] = 16;
      resized_b[3] = 16;
    } else {
      resized_b[2] = 16;
    }
    ASSERT_EQ(interpreter->ResizeInputTensor(0, resized_a), kTfLiteOk);
    ASSERT_EQ(interpreter->ResizeInputTensor(1, resized_b), kTfLiteOk);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

    const TfLiteTensor* out = interpreter->output_tensor(0);
    EXPECT_EQ(out->dims->data[3], is_src ? 12 : 16);

    for (ParamStep step :
         std::vector<ParamStep>{{0, 1}, {8, 9}, {15, 16}, {20, 25}}) {
      VerifyDelegatedStep(*interpreter, cfg, resized_a, resized_b, step, rng);
    }
  }
}

TEST(OdmlRuntimeBmmTest, ForceFp16FlagPreservesFp32RuntimeBmm) {
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 1, 4, 16};
  cfg.b_shape = {1, 1, 16, 16};
  cfg.b_type = TensorType_INT8;
  cfg.is_src = false;
  cfg.is_global = true;
  RunAndVerifyRuntimeBmm(cfg, {{0, 1}, {7, 8}, {15, 16}},
                         TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16);
}

TEST(OdmlRuntimeBmmTest, MultiThreadedParallelScratchSlicing) {
  // Exercises parallelized scratch slicing (>= 64 KB active bytes) with a
  // multi-threaded threadpool across INT8 and FP32 B for both is_src=false
  // (multi-batch K) and is_src=true (A and V), including s_start > 0 and
  // s_end == S_max boundaries.
  const std::vector<ParamStep> steps = {{259, 260}, {511, 512}, {100, 101}};

  RuntimeBmmConfig qkt_int8;
  qkt_int8.a_shape = {4, 1, 2, 64};
  qkt_int8.b_shape = {4, 1, 512, 64};
  qkt_int8.b_type = TensorType_INT8;
  qkt_int8.is_src = false;
  qkt_int8.is_global = false;
  qkt_int8.decomp_sliding_window_size = 260;
  RunAndVerifyRuntimeBmm(qkt_int8, steps, /*extra_delegate_flags=*/0,
                         /*num_threads=*/4);

  RuntimeBmmConfig qkt_fp32;
  qkt_fp32.a_shape = {4, 1, 2, 32};
  qkt_fp32.b_shape = {4, 1, 512, 32};
  qkt_fp32.b_type = TensorType_FLOAT32;
  qkt_fp32.is_src = false;
  qkt_fp32.is_global = false;
  qkt_fp32.decomp_sliding_window_size = 260;
  RunAndVerifyRuntimeBmm(qkt_fp32, steps, /*extra_delegate_flags=*/0,
                         /*num_threads=*/4);

  RuntimeBmmConfig pv_int8;
  pv_int8.a_shape = {1, 1, 64, 512};
  pv_int8.b_shape = {1, 1, 256, 512};
  pv_int8.b_type = TensorType_INT8;
  pv_int8.is_src = true;
  pv_int8.is_global = false;
  pv_int8.decomp_sliding_window_size = 260;
  RunAndVerifyRuntimeBmm(pv_int8, steps, /*extra_delegate_flags=*/0,
                         /*num_threads=*/4);

  RuntimeBmmConfig pv_fp32;
  pv_fp32.a_shape = {1, 1, 64, 512};
  pv_fp32.b_shape = {1, 1, 64, 512};
  pv_fp32.b_type = TensorType_FLOAT32;
  pv_fp32.is_src = true;
  pv_fp32.is_global = false;
  pv_fp32.decomp_sliding_window_size = 260;
  RunAndVerifyRuntimeBmm(pv_fp32, steps, /*extra_delegate_flags=*/0,
                         /*num_threads=*/4);
}

TEST(OdmlRuntimeBmmTest, DisableDynamicQuantFallsBackToF32Qc8w) {
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 1, 4, 16};
  cfg.b_shape = {1, 1, 16, 16};
  cfg.b_type = TensorType_INT8;
  cfg.is_src = false;
  cfg.is_global = true;
  RunAndVerifyRuntimeBmm(
      cfg, {{0, 1}, {7, 8}, {15, 16}},
      TFLITE_XNNPACK_DELEGATE_FLAG_DISABLE_DYNAMICALLY_QUANTIZED_OPS,
      /*num_threads=*/0, /*tol=*/1e-3f);
}

TEST(OdmlRuntimeBmmTest, DynamicQuantInt8IsSrcReshapeShrinkAndGrow) {
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 2, 3, 16};
  cfg.b_shape = {1, 2, 12, 16};
  cfg.b_type = TensorType_INT8;
  cfg.is_src = true;
  cfg.is_global = true;
  RunAndVerifyRuntimeBmm(cfg, {{15, 16}, {3, 4}, {9, 10}, {0, 1}});
}

TEST(OdmlRuntimeBmmTest, SingleRowInt8UsesF32Qc8wAndResizesAcrossM) {
  RuntimeBmmConfig cfg;
  cfg.a_shape = {1, 2, 1, 16};
  cfg.b_shape = {1, 2, 16, 16};
  cfg.b_type = TensorType_INT8;
  cfg.is_src = false;
  cfg.is_global = true;

  std::vector<char> buffer = CreateRuntimeBmmModel(cfg);
  const Model* model = GetModel(buffer.data());
  ASSERT_NE(model, nullptr);

  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);

  TfLiteXNNPackDelegateOptions opts = TfLiteXNNPackDelegateOptionsDefault();
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      delegate(TfLiteXNNPackDelegateCreate(&opts),
               &TfLiteXNNPackDelegateDelete);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  std::mt19937 rng(123);
  // M == 1 stays on f32_qc8w (tight FP32 tolerance without dynamic quant).
  VerifyDelegatedStep(*interpreter, cfg, {1, 2, 1, 16}, cfg.b_shape, {7, 8},
                      rng, /*tol=*/1e-3f);

  // Resizing to M == 4 rebuilds the runtime to dynamically quantize A.
  ASSERT_EQ(
      interpreter->ResizeInputTensor(interpreter->inputs()[0], {1, 2, 4, 16}),
      kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  VerifyDelegatedStep(*interpreter, cfg, {1, 2, 4, 16}, cfg.b_shape, {11, 12},
                      rng);

  // Resizing back to M == 1 rebuilds back to f32_qc8w.
  ASSERT_EQ(
      interpreter->ResizeInputTensor(interpreter->inputs()[0], {1, 2, 1, 16}),
      kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  VerifyDelegatedStep(*interpreter, cfg, {1, 2, 1, 16}, cfg.b_shape, {15, 16},
                      rng, /*tol=*/1e-3f);
}

TEST(OdmlRuntimeBmmTest, RejectsUnsupportedConfigurations) {
  // Non-zero zero_point on INT8 B.
  {
    RuntimeBmmConfig cfg;
    cfg.a_shape = {1, 1, 4, 8};
    cfg.b_shape = {1, 1, 16, 8};
    cfg.b_type = TensorType_INT8;
    cfg.b_zero_point = 3;
    ExpectRejected(cfg);
  }
  // Mismatched flexbuffer scale vs tensor quantization scale.
  {
    RuntimeBmmConfig cfg;
    cfg.a_shape = {1, 1, 4, 8};
    cfg.b_shape = {1, 1, 16, 8};
    cfg.b_type = TensorType_INT8;
    cfg.b_scale = 0.05f;
    cfg.attr_scale = 0.25f;
    ExpectRejected(cfg);
  }
  // Static constant (MmapRo) B tensor.
  {
    RuntimeBmmConfig cfg;
    cfg.a_shape = {1, 1, 4, 8};
    cfg.b_shape = {1, 1, 16, 8};
    cfg.b_type = TensorType_INT8;
    cfg.static_b = true;
    ExpectRejected(cfg);
  }
  // Quantized param tensor.
  {
    RuntimeBmmConfig cfg;
    cfg.a_shape = {1, 1, 4, 8};
    cfg.b_shape = {1, 1, 16, 8};
    cfg.b_type = TensorType_INT8;
    cfg.quantize_param = true;
    ExpectRejected(cfg);
  }
  // Invalid is_src attribute type.
  {
    RuntimeBmmConfig cfg;
    cfg.a_shape = {1, 1, 4, 8};
    cfg.b_shape = {1, 1, 16, 8};
    cfg.b_type = TensorType_INT8;
    cfg.invalid_is_src_attr = true;
    ExpectRejected(cfg);
  }
  // Subgraph reshaping disabled.
  {
    RuntimeBmmConfig cfg;
    cfg.a_shape = {1, 1, 4, 8};
    cfg.b_shape = {1, 1, 16, 8};
    cfg.b_type = TensorType_INT8;
    ExpectRejected(cfg,
                   TFLITE_XNNPACK_DELEGATE_FLAG_DISABLE_SUBGRAPH_RESHAPING);
  }
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
