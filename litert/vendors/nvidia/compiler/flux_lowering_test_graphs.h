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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLUX_LOWERING_TEST_GRAPHS_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLUX_LOWERING_TEST_GRAPHS_H_

// Single-op graphs of the shapes of a FLUX.2 export, and what each op
// computes as plain loops, for the tests of the diffusion partition policy:
// flux_lowering_build_test builds plans for the graphs and checks the loops
// against hand values; flux_lowering_gpu_test runs the plans on a device and
// compares them with the loops.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::flux_test {

// Sets or clears an environment variable for a scope and restores the prior
// value on exit.
class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* current = std::getenv(name); current != nullptr) {
      previous_ = current;
    }
    if (value == nullptr) {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, 1);
    }
  }
  ~ScopedTestEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

inline constexpr char kPolicy[] = "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
inline constexpr char kActivations[] =
    "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS";
inline constexpr char kGemmType[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE";
inline constexpr char kGemmShift[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_SHIFT";
inline constexpr char kFp16Attention[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION";
inline constexpr char kHybridInputs[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS";
inline constexpr char kFoldInt8Weights[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS";
inline constexpr char kFoldInt4Weights[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS";
inline constexpr char kFp8Qdq[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ";
inline constexpr char kFp8QdqShared[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED";
inline constexpr char kFp8DynamicInputs[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS";
inline constexpr char kInt8Products[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS";
inline constexpr char kFp16RuntimeFc[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_RUNTIME_FC";
inline constexpr char kGroupNorm[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM";
inline constexpr char kHalfScores[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_HALF_SCORES";
inline constexpr char kNarrowProducts[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS";
inline constexpr char kFp16Conv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV";
inline constexpr char kFp16Islands[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS";
inline constexpr char kNchwTwins[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS";

// The values of LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS: FP32 activations,
// FP16, BF16, and unset (null).
inline constexpr const char* kActivationModes[] = {"0", "1", "bf16", nullptr};

inline std::string Printable(const char* value) {
  return value == nullptr ? "<unset>" : value;
}

// The bits of the FLOAT16 nearest to `value`, for zero and the normal values
// the tests use as scales.
inline uint16_t Fp16Bits(float value) {
  if (value == 0.0f) {
    return 0;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const uint32_t exponent = ((bits >> 23) & 0xFF) - 112;
  uint32_t half = sign | (exponent << 10) | ((bits & 0x7FFFFF) >> 13);
  const uint32_t rest = bits & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return static_cast<uint16_t>(half);
}

// Signed INT4 at element `index` of TFLite packed bytes (low nibble first).
inline int8_t Int4At(const std::vector<uint8_t>& packed, size_t index) {
  const uint8_t byte = packed[index / 2];
  const uint8_t nibble = (index % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4);
  return static_cast<int8_t>(nibble >= 8 ? static_cast<int>(nibble) - 16
                                         : static_cast<int>(nibble));
}

// Scalar reference for FULLY_CONNECTED over blockwise INT4 weights [rows, cols]
// with FLOAT16 scales [rows, cols / block] and optional bias [rows]:
// input [tokens, cols] -> output [tokens, rows].
inline std::vector<float> BlockwiseFullyConnectedReference(
    const std::vector<float>& input, int32_t tokens, int32_t rows,
    int32_t columns, int32_t block, const std::vector<uint8_t>& packed,
    const std::vector<uint16_t>& scales_fp16,
    const std::vector<float>* bias = nullptr) {
  const int32_t blocks_per_row = columns / block;
  std::vector<float> out(static_cast<size_t>(tokens) * rows, 0.0f);
  for (int32_t r = 0; r < rows; ++r) {
    const size_t weight_row = static_cast<size_t>(r) * columns;
    const size_t scale_row = static_cast<size_t>(r) * blocks_per_row;
    const double b = bias == nullptr ? 0.0 : static_cast<double>((*bias)[r]);
    for (int32_t m = 0; m < tokens; ++m) {
      const float* x = input.data() + static_cast<size_t>(m) * columns;
      double sum0 = 0.0;
      double sum1 = 0.0;
      double sum2 = 0.0;
      double sum3 = 0.0;
      for (int32_t blk = 0; blk < blocks_per_row; ++blk) {
        const double scale =
            static_cast<double>(HalfBitsToFloat(scales_fp16[scale_row + blk]));
        const int32_t k0 = blk * block;
        double block_sum0 = 0.0;
        double block_sum1 = 0.0;
        double block_sum2 = 0.0;
        double block_sum3 = 0.0;
        int32_t k = 0;
        for (; k + 3 < block; k += 4) {
          const size_t idx = weight_row + k0 + k;
          block_sum0 += static_cast<double>(x[k0 + k]) * Int4At(packed, idx);
          block_sum1 +=
              static_cast<double>(x[k0 + k + 1]) * Int4At(packed, idx + 1);
          block_sum2 +=
              static_cast<double>(x[k0 + k + 2]) * Int4At(packed, idx + 2);
          block_sum3 +=
              static_cast<double>(x[k0 + k + 3]) * Int4At(packed, idx + 3);
        }
        for (; k < block; ++k) {
          block_sum0 += static_cast<double>(x[k0 + k]) *
                        Int4At(packed, weight_row + k0 + k);
        }
        sum0 += block_sum0 * scale;
        sum1 += block_sum1 * scale;
        sum2 += block_sum2 * scale;
        sum3 += block_sum3 * scale;
      }
      out[static_cast<size_t>(m) * rows + r] =
          static_cast<float>((sum0 + sum1) + (sum2 + sum3) + b);
    }
  }
  return out;
}

// Repeats `base_rows` distinct rows of length `columns` into `tokens` rows by
// multiplying each copy by an exact binary factor from `row_scales`, so the
// GPU runs the full [1, tokens, columns] matrix while the scalar reference
// only needs the dot products of the `base_rows` rows.
inline constexpr std::array<float, 8> kRowRepeatScales = {
    1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f, 0.25f, -0.25f};

inline std::vector<float> ExpandScaledRows(const std::vector<float>& base,
                                           int32_t base_rows, int32_t tokens,
                                           int32_t columns) {
  std::vector<float> full(static_cast<size_t>(tokens) * columns);
  for (int32_t m = 0; m < tokens; ++m) {
    const float scale =
        kRowRepeatScales[(m / base_rows) %
                         static_cast<int32_t>(kRowRepeatScales.size())];
    const float* src =
        base.data() + static_cast<size_t>(m % base_rows) * columns;
    float* dst = full.data() + static_cast<size_t>(m) * columns;
    for (int32_t k = 0; k < columns; ++k) {
      dst[k] = scale * src[k];
    }
  }
  return full;
}

inline std::vector<float> ExpandScaledOutputs(
    const std::vector<float>& base_dots, int32_t base_rows, int32_t tokens,
    int32_t rows, const std::vector<float>* bias = nullptr) {
  std::vector<float> full(static_cast<size_t>(tokens) * rows);
  for (int32_t m = 0; m < tokens; ++m) {
    const double scale =
        kRowRepeatScales[(m / base_rows) %
                         static_cast<int32_t>(kRowRepeatScales.size())];
    const float* src =
        base_dots.data() + static_cast<size_t>(m % base_rows) * rows;
    float* dst = full.data() + static_cast<size_t>(m) * rows;
    for (int32_t r = 0; r < rows; ++r) {
      const double b = bias == nullptr ? 0.0 : static_cast<double>((*bias)[r]);
      dst[r] = static_cast<float>(scale * static_cast<double>(src[r]) + b);
    }
  }
  return full;
}

// Scalar reference for 3x3 SAME stride-1 NHWC CONV_2D with bias:
// input [1, size, size, in_c], filter [out_c, 3, 3, in_c], bias [out_c].
inline std::vector<float> ConvolutionReference(const std::vector<float>& input,
                                               int32_t size,
                                               int32_t in_channels,
                                               int32_t out_channels,
                                               const std::vector<float>& filter,
                                               const std::vector<float>& bias) {
  std::vector<float> out(static_cast<size_t>(size) * size * out_channels, 0.0f);
  for (int32_t oh = 0; oh < size; ++oh) {
    for (int32_t ow = 0; ow < size; ++ow) {
      float* dst =
          out.data() + (static_cast<size_t>(oh) * size + ow) * out_channels;
      for (int32_t oc = 0; oc < out_channels; ++oc) {
        double sum = static_cast<double>(bias[oc]);
        const float* f_oc =
            filter.data() + static_cast<size_t>(oc) * 9 * in_channels;
        for (int32_t kh = 0; kh < 3; ++kh) {
          const int32_t ih = oh + kh - 1;
          if (ih < 0 || ih >= size) continue;
          for (int32_t kw = 0; kw < 3; ++kw) {
            const int32_t iw = ow + kw - 1;
            if (iw < 0 || iw >= size) continue;
            const float* x =
                input.data() +
                (static_cast<size_t>(ih) * size + iw) * in_channels;
            const float* f =
                f_oc + static_cast<size_t>(kh * 3 + kw) * in_channels;
            for (int32_t ic = 0; ic < in_channels; ++ic) {
              sum += static_cast<double>(x[ic]) * static_cast<double>(f[ic]);
            }
          }
        }
        dst[oc] = static_cast<float>(sum);
      }
    }
  }
  return out;
}

// Scalar reference for SQUARED_DIFFERENCE([1, tokens, channels], [1, tokens,
// 1]).
inline std::vector<float> SquaredDifferenceReference(
    const std::vector<float>& a, const std::vector<float>& b, int32_t tokens,
    int32_t channels) {
  std::vector<float> out(static_cast<size_t>(tokens) * channels);
  for (int32_t t = 0; t < tokens; ++t) {
    const double rhs = static_cast<double>(b[t]);
    const size_t base = static_cast<size_t>(t) * channels;
    for (int32_t c = 0; c < channels; ++c) {
      const double diff = static_cast<double>(a[base + c]) - rhs;
      out[base + c] = static_cast<float>(diff * diff);
    }
  }
  return out;
}

// TFLite reference GetNearestNeighbor index (float formula of
// tflite/kernels/internal/reference/resize_nearest_neighbor.h).
inline int32_t TfLiteNearestSourceIndex(int32_t out_index, int32_t in_size,
                                        int32_t out_size, bool align_corners,
                                        bool half_pixel_centers) {
  const float scale = (align_corners && out_size > 1)
                          ? (in_size - 1) / static_cast<float>(out_size - 1)
                          : in_size / static_cast<float>(out_size);
  const float offset = half_pixel_centers ? 0.5f : 0.0f;
  const float coord = (static_cast<float>(out_index) + offset) * scale;
  int32_t idx =
      std::min(align_corners ? static_cast<int32_t>(std::round(coord))
                             : static_cast<int32_t>(std::floor(coord)),
               in_size - 1);
  if (half_pixel_centers) {
    idx = std::max<int32_t>(0, idx);
  }
  return idx;
}

// Scalar reference for NHWC RESIZE_NEAREST_NEIGHBOR:
// input [1, in_h, in_w, channels] -> output [1, out_h, out_w, channels].
inline std::vector<float> NearestResizeReference(
    const std::vector<float>& input, int32_t in_h, int32_t in_w,
    int32_t channels, int32_t out_h, int32_t out_w, bool align_corners,
    bool half_pixel_centers) {
  std::vector<float> out(static_cast<size_t>(out_h) * out_w * channels);
  for (int32_t oh = 0; oh < out_h; ++oh) {
    const int32_t ih = TfLiteNearestSourceIndex(oh, in_h, out_h, align_corners,
                                                half_pixel_centers);
    for (int32_t ow = 0; ow < out_w; ++ow) {
      const int32_t iw = TfLiteNearestSourceIndex(
          ow, in_w, out_w, align_corners, half_pixel_centers);
      const float* src =
          input.data() + (static_cast<size_t>(ih) * in_w + iw) * channels;
      float* dst =
          out.data() + (static_cast<size_t>(oh) * out_w + ow) * channels;
      std::copy(src, src + channels, dst);
    }
  }
  return out;
}

// The projections of the published FLUX.2 klein export: text encoder shards
// in blocks of 128 over 256 tokens, transformer chunks in blocks of 32 over
// 256 and 512 tokens.
struct BlockwiseCase {
  const char* name;
  int32_t tokens;
  int32_t rows;
  int32_t columns;
  int32_t block;
};
inline constexpr BlockwiseCase kBlockwiseCases[] = {
    {"text encoder k_proj", 256, 1024, 2560, 128},
    {"text encoder down_proj", 256, 2560, 9728, 128},
    {"transformer attention", 256, 3072, 3072, 32},
    {"transformer single-block out", 512, 3072, 12288, 32},
};

// The SQUARED_DIFFERENCE shapes of the transformer chunks (variance in
// decomposed layer norm: [1, tokens, 3072] minus [1, tokens, 1]).
struct SquaredDifferenceCase {
  const char* name;
  int32_t tokens;
  int32_t channels;
};
inline constexpr SquaredDifferenceCase kSquaredDifferenceCases[] = {
    {"transformer double/final", 256, 3072},
    {"transformer single", 512, 3072},
};

// The RESIZE_NEAREST_NEIGHBOR shapes of the image decoder.
struct ResizeCase {
  const char* name;
  int32_t in_h;
  int32_t in_w;
  int32_t channels;
  int32_t out_h;
  int32_t out_w;
  bool align_corners;
  bool half_pixel_centers;
};
inline constexpr ResizeCase kResizeCases[] = {
    {"image decoder 32->64", 32, 32, 512, 64, 64, false, true},
    {"image decoder 64->128", 64, 64, 512, 128, 128, false, true},
    {"image decoder 128->256", 128, 128, 256, 256, 256, false, true},
};

// A graph of one FULLY_CONNECTED over blockwise INT4 weights
// [rows, columns], with FLOAT16 scales [rows, columns / block]:
// input [1, tokens, columns] FLOAT32 -> output [1, tokens, rows] FLOAT32.
class BlockwiseFullyConnectedGraph {
 public:
  BlockwiseFullyConnectedGraph(int32_t tokens, int32_t rows, int32_t columns,
                               int32_t block, bool with_bias = false,
                               float scale = 0.01f)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        block_(block),
        with_bias_(with_bias),
        packed_((static_cast<size_t>(rows) * columns + 1) / 2),
        scales_(static_cast<size_t>(rows) * (columns / block)),
        bias_(rows) {
    // Every INT4 value, by position.
    for (size_t i = 0; i < packed_.size(); ++i) {
      packed_[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    }
    for (size_t i = 0; i < scales_.size(); ++i) {
      scales_[i] = Fp16Bits(scale * static_cast<float>(1 + i % 7));
    }
    for (int32_t r = 0; r < rows; ++r) {
      bias_[r] = 0.0625f * static_cast<float>((r % 17) - 8);
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& scales = graph.EmplaceTensor();
    scales.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                        {rows, columns / block}));
    scales.SetName("weights_scales");
    SetWeightsFromUnownedBuffer(
        scales.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(scales_.data()),
                              scales_.size() * sizeof(uint16_t)));

    auto& weights = graph.EmplaceTensor();
    weights.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt4, {rows, columns}));
    weights.SetName("weights");
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(packed_.data(), packed_.size()));
    weights.SetQarams(MakeBlockWiseQuantization(&scales, nullptr, block));

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& fc = graph.EmplaceOp();
    op_ = &fc;
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    if (with_bias) {
      auto& bias = graph.EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&output, fc);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(const std::vector<float>& input) const {
    return BlockwiseFullyConnectedReference(input, tokens_, rows_, columns_,
                                            block_, packed_, scales_,
                                            with_bias_ ? &bias_ : nullptr);
  }

  std::vector<float> HybridReference(const std::vector<float>& input) const {
    std::vector<float> q_input(input.size());
    std::vector<float> row_scales(tokens_);
    for (int32_t m = 0; m < tokens_; ++m) {
      const size_t offset = static_cast<size_t>(m) * columns_;
      const auto params = litert::nvidia::QuantizeHybridInputRow(
          input.data() + offset, columns_, q_input.data() + offset);
      row_scales[m] = params.scale;
    }
    std::vector<float> out = BlockwiseFullyConnectedReference(
        q_input, tokens_, rows_, columns_, block_, packed_, scales_,
        /*bias=*/nullptr);
    for (int32_t m = 0; m < tokens_; ++m) {
      const double scale = row_scales[m];
      for (int32_t r = 0; r < rows_; ++r) {
        const size_t idx = static_cast<size_t>(m) * rows_ + r;
        double val = static_cast<double>(out[idx]) * scale;
        if (with_bias_) {
          val += static_cast<double>(bias_[r]);
        }
        out[idx] = static_cast<float>(val);
      }
    }
    return out;
  }

  // Reference for inputs built with ExpandScaledRows(base, base_rows, tokens,
  // columns): computes dot products only on the `base_rows` rows, then scales
  // and adds bias for all `tokens_` rows.
  std::vector<float> ReferenceFromBaseRows(const std::vector<float>& base,
                                           int32_t base_rows) const {
    const std::vector<float> base_dots = BlockwiseFullyConnectedReference(
        base, base_rows, rows_, columns_, block_, packed_, scales_,
        /*bias=*/nullptr);
    return ExpandScaledOutputs(base_dots, base_rows, tokens_, rows_,
                               with_bias_ ? &bias_ : nullptr);
  }

 private:
  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  int32_t block_;
  bool with_bias_;
  std::vector<uint8_t> packed_;
  std::vector<uint16_t> scales_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// A graph of one 3x3 CONV_2D with SAME padding and a bias, FLOAT32 filter,
// and optionally a FULLY_CONNECTED with FLOAT32 weights over its result:
// input [1, size, size, in] FLOAT32 -> [1, size, size, out] FLOAT32
// (-> [1, size, size, units] FLOAT32).
class ConvolutionGraph {
 public:
  // `result_type` is the element type the model states for the result of
  // the convolution: FLOAT32, or BFLOAT16 for a graph whose convolution
  // leaves in another type than it reads.
  ConvolutionGraph(int32_t size, int32_t in_channels, int32_t out_channels,
                   int32_t fully_connected_units = 0,
                   LiteRtElementType result_type = kLiteRtElementTypeFloat32)
      : size_(size),
        in_channels_(in_channels),
        out_channels_(out_channels),
        filter_(static_cast<size_t>(out_channels) * 9 * in_channels),
        bias_(out_channels),
        fc_weights_(static_cast<size_t>(fully_connected_units) * out_channels) {
    for (size_t i = 0; i < filter_.size(); ++i) {
      filter_[i] = 0.001f * static_cast<float>(static_cast<int>(i % 41) - 20);
    }
    for (int32_t c = 0; c < out_channels; ++c) {
      bias_[c] = 0.0625f * static_cast<float>((c % 15) - 7);
    }
    for (size_t i = 0; i < fc_weights_.size(); ++i) {
      fc_weights_[i] = 0.01f * static_cast<float>(static_cast<int>(i % 13) - 6);
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, size, size, in_channels}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& filter = graph.EmplaceTensor();
    filter.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {out_channels, 3, 3, in_channels}));
    filter.SetName("filter");
    SetFloatWeights(filter, filter_);
    auto& bias = graph.EmplaceTensor();
    bias.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {out_channels}));
    bias.SetName("bias");
    SetFloatWeights(bias, bias_);

    auto& conv_output = graph.EmplaceTensor();
    conv_output.SetType(
        MakeRankedTensorType(result_type, {1, size, size, out_channels}));
    conv_output.SetName("conv_output");

    auto& conv = graph.EmplaceOp();
    conv_ = &conv;
    conv.SetOpCode(kLiteRtOpCodeTflConv2d);
    tflite::Conv2DOptionsT conv_options;
    conv_options.padding = tflite::Padding_SAME;
    conv_options.stride_w = 1;
    conv_options.stride_h = 1;
    conv_options.dilation_w_factor = 1;
    conv_options.dilation_h_factor = 1;
    tflite::BuiltinOptionsUnion conv_union;
    conv_union.Set(std::move(conv_options));
    litert::internal::SetTflOptions(conv, std::move(conv_union));
    litert::internal::AttachInput(&input, conv);
    litert::internal::AttachInput(&filter, conv);
    litert::internal::AttachInput(&bias, conv);
    litert::internal::AttachOutput(&conv_output, conv);

    if (fully_connected_units == 0) {
      graph.Outputs().push_back(&conv_output);
      return;
    }
    auto& fc_weights = graph.EmplaceTensor();
    fc_weights.SetType(MakeRankedTensorType(
        kLiteRtElementTypeFloat32, {fully_connected_units, out_channels}));
    fc_weights.SetName("fc_weights");
    SetFloatWeights(fc_weights, fc_weights_);
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(
        kLiteRtElementTypeFloat32, {1, size, size, fully_connected_units}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion fc_union;
    fc_union.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(fc_union));
    litert::internal::AttachInput(&conv_output, fc);
    litert::internal::AttachInput(&fc_weights, fc);
    litert::internal::AttachOutput(&output, fc);
  }

  bool ConvolutionSupported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), conv_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> ConvReference(const std::vector<float>& input) const {
    return ConvolutionReference(input, size_, in_channels_, out_channels_,
                                filter_, bias_);
  }

 private:
  static void SetFloatWeights(LiteRtTensorT& tensor,
                              const std::vector<float>& values) {
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(values.data()),
                              values.size() * sizeof(float)));
  }

  int32_t size_;
  int32_t in_channels_;
  int32_t out_channels_;
  std::vector<float> filter_;
  std::vector<float> bias_;
  std::vector<float> fc_weights_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* conv_ = nullptr;
};

// A graph of one SQUARED_DIFFERENCE:
// a [1, tokens, channels] FLOAT32, b [1, tokens, 1] FLOAT32
// -> output [1, tokens, channels] FLOAT32.
class SquaredDifferenceGraph {
 public:
  SquaredDifferenceGraph(int32_t tokens, int32_t channels)
      : tokens_(tokens), channels_(channels) {
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& a = graph.EmplaceTensor();
    a.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, channels}));
    a.SetName("a");
    graph.Inputs().push_back(&a);

    auto& b = graph.EmplaceTensor();
    b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, 1}));
    b.SetName("b");
    graph.Inputs().push_back(&b);

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, channels}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& op = graph.EmplaceOp();
    op_ = &op;
    op.SetOpCode(kLiteRtOpCodeTflSquaredDifference);
    tflite::BuiltinOptionsUnion options;
    options.Set(tflite::SquaredDifferenceOptionsT{});
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&a, op);
    litert::internal::AttachInput(&b, op);
    litert::internal::AttachOutput(&output, op);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(const std::vector<float>& a,
                               const std::vector<float>& b) const {
    return SquaredDifferenceReference(a, b, tokens_, channels_);
  }

 private:
  int32_t tokens_;
  int32_t channels_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// A graph of one RESIZE_NEAREST_NEIGHBOR:
// input [1, in_h, in_w, channels] FLOAT32, size [2] INT32 constant
// -> output [1, out_h, out_w, channels] FLOAT32.
class NearestResizeGraph {
 public:
  NearestResizeGraph(int32_t in_h, int32_t in_w, int32_t channels,
                     int32_t out_h, int32_t out_w, bool align_corners,
                     bool half_pixel_centers)
      : in_h_(in_h),
        in_w_(in_w),
        channels_(channels),
        out_h_(out_h),
        out_w_(out_w),
        align_corners_(align_corners),
        half_pixel_centers_(half_pixel_centers),
        size_values_{out_h, out_w} {
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, in_h, in_w, channels}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& size = graph.EmplaceTensor();
    size.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
    size.SetName("size");
    SetWeightsFromUnownedBuffer(
        size.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(size_values_.data()),
            size_values_.size() * sizeof(int32_t)));

    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, out_h, out_w, channels}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& op = graph.EmplaceOp();
    op_ = &op;
    op.SetOpCode(kLiteRtOpCodeTflResizeNearestNeighbor);
    tflite::ResizeNearestNeighborOptionsT resize_options;
    resize_options.align_corners = align_corners;
    resize_options.half_pixel_centers = half_pixel_centers;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(resize_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&size, op);
    litert::internal::AttachOutput(&output, op);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(const std::vector<float>& input) const {
    return NearestResizeReference(input, in_h_, in_w_, channels_, out_h_,
                                  out_w_, align_corners_, half_pixel_centers_);
  }

 private:
  int32_t in_h_;
  int32_t in_w_;
  int32_t channels_;
  int32_t out_h_;
  int32_t out_w_;
  bool align_corners_;
  bool half_pixel_centers_;
  std::array<int32_t, 2> size_values_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// Scalar reference for FULLY_CONNECTED over dense FLOAT16 weights [rows, cols]
// and optional FLOAT32 bias [rows]:
// input [tokens, cols] -> output [tokens, rows].
inline std::vector<float> Float16FullyConnectedReference(
    const std::vector<float>& input, int32_t tokens, int32_t rows,
    int32_t columns, const std::vector<uint16_t>& weights_fp16,
    const std::vector<float>* bias = nullptr) {
  std::vector<float> out(static_cast<size_t>(tokens) * rows, 0.0f);
  for (int32_t r = 0; r < rows; ++r) {
    const size_t weight_row = static_cast<size_t>(r) * columns;
    const double b = bias == nullptr ? 0.0 : static_cast<double>((*bias)[r]);
    for (int32_t m = 0; m < tokens; ++m) {
      const float* x = input.data() + static_cast<size_t>(m) * columns;
      double sum0 = 0.0;
      double sum1 = 0.0;
      double sum2 = 0.0;
      double sum3 = 0.0;
      int32_t k = 0;
      for (; k + 3 < columns; k += 4) {
        sum0 += static_cast<double>(x[k]) *
                HalfBitsToFloat(weights_fp16[weight_row + k]);
        sum1 += static_cast<double>(x[k + 1]) *
                HalfBitsToFloat(weights_fp16[weight_row + k + 1]);
        sum2 += static_cast<double>(x[k + 2]) *
                HalfBitsToFloat(weights_fp16[weight_row + k + 2]);
        sum3 += static_cast<double>(x[k + 3]) *
                HalfBitsToFloat(weights_fp16[weight_row + k + 3]);
      }
      for (; k < columns; ++k) {
        sum0 += static_cast<double>(x[k]) *
                HalfBitsToFloat(weights_fp16[weight_row + k]);
      }
      out[static_cast<size_t>(m) * rows + r] =
          static_cast<float>((sum0 + sum1) + (sum2 + sum3) + b);
    }
  }
  return out;
}

struct Float16FcCase {
  const char* name;
  int32_t tokens;
  int32_t rows;
  int32_t columns;
};
inline constexpr Float16FcCase kFloat16FcCases[] = {
    {"fp16_fc_9728x2560", 256, 9728, 2560},
    {"fp16_fc_2560x9728", 256, 2560, 9728},
};

inline std::vector<float> DynamicFp8FullyConnectedReference(
    const std::vector<float>& input, int32_t tokens, int32_t rows,
    int32_t columns, const std::vector<uint8_t>& weights_fp8,
    const std::vector<float>& scales, const std::vector<float>* bias = nullptr);

// A graph of DEQUANTIZE(FLOAT16 const [rows, cols] -> FLOAT32) feeding
// FULLY_CONNECTED(input [1, tokens, cols], weights [, bias]) -> [1, tokens,
// rows].
class Float16DequantizeFullyConnectedGraph {
 public:
  Float16DequantizeFullyConnectedGraph(int32_t tokens, int32_t rows,
                                       int32_t columns, bool with_bias = false,
                                       bool also_add_consumer = false)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        with_bias_(with_bias),
        weights_fp16_(static_cast<size_t>(rows) * columns),
        bias_(rows) {
    for (size_t i = 0; i < weights_fp16_.size(); ++i) {
      weights_fp16_[i] =
          Fp16Bits(0.01f * static_cast<float>(static_cast<int>(i % 41) - 20));
    }
    for (int32_t r = 0; r < rows; ++r) {
      bias_[r] = 0.0625f * static_cast<float>((r % 17) - 8);
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& weights_const = graph.EmplaceTensor();
    weights_const.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, {rows, columns}));
    weights_const.SetName("weights_fp16");
    SetWeightsFromUnownedBuffer(
        weights_const.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(weights_fp16_.data()),
            weights_fp16_.size() * sizeof(uint16_t)));

    auto& weights_fp32 = graph.EmplaceTensor();
    weights_fp32.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows, columns}));
    weights_fp32.SetName("weights_fp32");

    auto& dq = graph.EmplaceOp();
    dq_op_ = &dq;
    dq.SetOpCode(kLiteRtOpCodeTflDequantize);
    litert::internal::AttachInput(&weights_const, dq);
    litert::internal::AttachOutput(&weights_fp32, dq);

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& fc = graph.EmplaceOp();
    fc_op_ = &fc;
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights_fp32, fc);
    if (with_bias) {
      auto& bias = graph.EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&output, fc);

    if (also_add_consumer) {
      auto& extra_in = graph.EmplaceTensor();
      extra_in.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows, columns}));
      extra_in.SetName("extra_in");
      graph.Inputs().push_back(&extra_in);

      auto& extra_out = graph.EmplaceTensor();
      extra_out.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows, columns}));
      extra_out.SetName("extra_out");
      graph.Outputs().push_back(&extra_out);

      auto& add = graph.EmplaceOp();
      add.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::BuiltinOptionsUnion add_opts;
      add_opts.Set(tflite::AddOptionsT{});
      litert::internal::SetTflOptions(add, std::move(add_opts));
      litert::internal::AttachInput(&extra_in, add);
      litert::internal::AttachInput(&weights_fp32, add);
      litert::internal::AttachOutput(&extra_out, add);
    }
  }

  bool DequantizeSupported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), dq_op_));
  }

  bool FullyConnectedSupported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), fc_op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> ReferenceFromBaseRows(const std::vector<float>& base,
                                           int32_t base_rows) const {
    const std::vector<float> base_dots = Float16FullyConnectedReference(
        base, base_rows, rows_, columns_, weights_fp16_, /*bias=*/nullptr);
    return ExpandScaledOutputs(base_dots, base_rows, tokens_, rows_,
                               with_bias_ ? &bias_ : nullptr);
  }

  std::vector<float> Int8RequantizedReferenceRepeatedBaseRows(
      const std::vector<float>& base, int32_t base_rows) const {
    std::vector<int8_t> w_q(static_cast<size_t>(rows_) * columns_);
    std::vector<float> w_s(rows_);
    std::vector<float> row_real(columns_);
    for (int32_t r = 0; r < rows_; ++r) {
      const size_t offset = static_cast<size_t>(r) * columns_;
      for (int32_t k = 0; k < columns_; ++k) {
        row_real[k] = HalfBitsToFloat(weights_fp16_[offset + k]);
      }
      w_s[r] = RequantizeRowToSymmetricInt8(row_real.data(), columns_,
                                            w_q.data() + offset);
    }
    const std::vector<float> base_out = Int8DynamicProductReference(
        base.data(), base_rows, rows_, columns_, w_q.data(), w_s.data(),
        with_bias_ ? bias_.data() : nullptr);
    std::vector<float> full(static_cast<size_t>(tokens_) * rows_);
    for (int32_t m = 0; m < tokens_; ++m) {
      const int32_t src = m % base_rows;
      std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                  full.data() + static_cast<size_t>(m) * rows_);
    }
    return full;
  }

  std::vector<float> Fp8RequantizedReferenceRepeatedBaseRows(
      const std::vector<float>& base, int32_t base_rows) const {
    std::vector<uint8_t> w_q(static_cast<size_t>(rows_) * columns_);
    std::vector<float> w_s(rows_);
    std::vector<float> row_real(columns_);
    for (int32_t r = 0; r < rows_; ++r) {
      const size_t offset = static_cast<size_t>(r) * columns_;
      for (int32_t k = 0; k < columns_; ++k) {
        row_real[k] = HalfBitsToFloat(weights_fp16_[offset + k]);
      }
      w_s[r] = RequantizeRowToFp8E4M3Fn(row_real.data(), columns_,
                                        w_q.data() + offset);
    }
    const std::vector<float> base_out =
        DynamicFp8FullyConnectedReference(base, base_rows, rows_, columns_, w_q,
                                          w_s, with_bias_ ? &bias_ : nullptr);
    std::vector<float> full(static_cast<size_t>(tokens_) * rows_);
    for (int32_t m = 0; m < tokens_; ++m) {
      const int32_t src = m % base_rows;
      std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                  full.data() + static_cast<size_t>(m) * rows_);
    }
    return full;
  }

 private:
  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  bool with_bias_;
  std::vector<uint16_t> weights_fp16_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* dq_op_ = nullptr;
  LiteRtOpT* fc_op_ = nullptr;
};

// A non-FC graph (ADD or standalone output) reading DEQUANTIZE(FLOAT16 const).
class Float16DequantizeNonFcGraph {
 public:
  Float16DequantizeNonFcGraph(int32_t rows, int32_t columns, bool with_add)
      : rows_(rows),
        columns_(columns),
        with_add_(with_add),
        const_fp16_(static_cast<size_t>(rows) * columns) {
    for (size_t i = 0; i < const_fp16_.size(); ++i) {
      const_fp16_[i] =
          Fp16Bits(0.125f * static_cast<float>(static_cast<int>(i % 33) - 16));
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;

    auto& c_fp16 = graph.EmplaceTensor();
    c_fp16.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat16, {rows, columns}));
    c_fp16.SetName("const_fp16");
    SetWeightsFromUnownedBuffer(
        c_fp16.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(const_fp16_.data()),
            const_fp16_.size() * sizeof(uint16_t)));

    auto& c_fp32 = graph.EmplaceTensor();
    c_fp32.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows, columns}));
    c_fp32.SetName("const_fp32");

    auto& dq = graph.EmplaceOp();
    dq_op_ = &dq;
    dq.SetOpCode(kLiteRtOpCodeTflDequantize);
    litert::internal::AttachInput(&c_fp16, dq);
    litert::internal::AttachOutput(&c_fp32, dq);

    if (!with_add) {
      graph.Outputs().push_back(&c_fp32);
      return;
    }

    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows, columns}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& add = graph.EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::BuiltinOptionsUnion add_opts;
    add_opts.Set(tflite::AddOptionsT{});
    litert::internal::SetTflOptions(add, std::move(add_opts));
    litert::internal::AttachInput(&input, add);
    litert::internal::AttachInput(&c_fp32, add);
    litert::internal::AttachOutput(&output, add);
  }

  bool DequantizeSupported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), dq_op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(
      const std::vector<float>* input = nullptr) const {
    std::vector<float> out(const_fp16_.size());
    for (size_t i = 0; i < const_fp16_.size(); ++i) {
      const float widened = HalfBitsToFloat(const_fp16_[i]);
      out[i] =
          (with_add_ && input != nullptr) ? ((*input)[i] + widened) : widened;
    }
    return out;
  }

 private:
  int32_t rows_;
  int32_t columns_;
  bool with_add_;
  std::vector<uint16_t> const_fp16_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* dq_op_ = nullptr;
};

// Scalar reference for FULLY_CONNECTED over direct FLOAT8_E4M3FN weights
// [rows, cols] with per-tensor (scales.size() == 1) or per-row
// (scales.size() == rows) symmetric scales and optional FLOAT32 bias [rows].
inline std::vector<float> DirectFp8FullyConnectedReference(
    const std::vector<float>& input, int32_t tokens, int32_t rows,
    int32_t columns, const std::vector<uint8_t>& weights_fp8,
    const std::vector<float>& scales,
    const std::vector<float>* bias = nullptr) {
  const bool per_channel = scales.size() > 1;
  std::vector<float> out(static_cast<size_t>(tokens) * rows, 0.0f);
  for (int32_t r = 0; r < rows; ++r) {
    const size_t weight_row = static_cast<size_t>(r) * columns;
    const double scale =
        static_cast<double>(per_channel ? scales[r] : scales[0]);
    const double b = bias == nullptr ? 0.0 : static_cast<double>((*bias)[r]);
    for (int32_t m = 0; m < tokens; ++m) {
      const float* x = input.data() + static_cast<size_t>(m) * columns;
      double sum0 = 0.0;
      double sum1 = 0.0;
      double sum2 = 0.0;
      double sum3 = 0.0;
      int32_t k = 0;
      for (; k + 3 < columns; k += 4) {
        sum0 += static_cast<double>(x[k]) *
                Fp8E4M3FnBitsToFloat(weights_fp8[weight_row + k]);
        sum1 += static_cast<double>(x[k + 1]) *
                Fp8E4M3FnBitsToFloat(weights_fp8[weight_row + k + 1]);
        sum2 += static_cast<double>(x[k + 2]) *
                Fp8E4M3FnBitsToFloat(weights_fp8[weight_row + k + 2]);
        sum3 += static_cast<double>(x[k + 3]) *
                Fp8E4M3FnBitsToFloat(weights_fp8[weight_row + k + 3]);
      }
      for (; k < columns; ++k) {
        sum0 += static_cast<double>(x[k]) *
                Fp8E4M3FnBitsToFloat(weights_fp8[weight_row + k]);
      }
      out[static_cast<size_t>(m) * rows + r] =
          static_cast<float>(((sum0 + sum1) + (sum2 + sum3)) * scale + b);
    }
  }
  return out;
}

struct DirectFp8FcCase {
  const char* name;
  int32_t tokens;
  int32_t rows;
  int32_t columns;
};
inline constexpr DirectFp8FcCase kDirectFp8FcCases[] = {
    {"fp8_fc_3072x3072", 512, 3072, 3072},
    {"fp8_fc_9216x3072", 512, 9216, 3072},
};

// Scalar reference for a direct FP8 FULLY_CONNECTED with per-row dynamic
// E4M3FN activation quantization:
//   s_m = max(max_k |x[m, k]| / 448, 1e-12),
//   out[m, r] = (sum_k Fp8(x[m, k] / s_m) * W_deq[r, k]) * s_m + bias[r].
inline std::vector<float> DynamicFp8FullyConnectedReference(
    const std::vector<float>& input, int32_t tokens, int32_t rows,
    int32_t columns, const std::vector<uint8_t>& weights_fp8,
    const std::vector<float>& scales, const std::vector<float>* bias) {
  std::vector<float> q_act(input.size());
  std::vector<float> row_scales(tokens);
  for (int32_t m = 0; m < tokens; ++m) {
    const float* src = input.data() + static_cast<size_t>(m) * columns;
    float* dst = q_act.data() + static_cast<size_t>(m) * columns;
    const float scale = ComputeFp8DynamicRowScale(src, columns);
    row_scales[m] = scale;
    for (int32_t k = 0; k < columns; ++k) {
      dst[k] = Fp8E4M3FnBitsToFloat(FloatToFp8E4M3FnBits(src[k] / scale));
    }
  }
  const bool per_channel = scales.size() > 1;
  std::vector<float> out(static_cast<size_t>(tokens) * rows, 0.0f);
  for (int32_t r = 0; r < rows; ++r) {
    const size_t weight_row = static_cast<size_t>(r) * columns;
    const double w_scale =
        static_cast<double>(per_channel ? scales[r] : scales[0]);
    const double b = bias == nullptr ? 0.0 : static_cast<double>((*bias)[r]);
    for (int32_t m = 0; m < tokens; ++m) {
      const size_t in_row = static_cast<size_t>(m) * columns;
      double acc = 0.0;
      for (int32_t k = 0; k < columns; ++k) {
        acc += static_cast<double>(q_act[in_row + k]) *
               (static_cast<double>(
                    Fp8E4M3FnBitsToFloat(weights_fp8[weight_row + k])) *
                w_scale);
      }
      out[static_cast<size_t>(m) * rows + r] =
          static_cast<float>(acc * static_cast<double>(row_scales[m]) + b);
    }
  }
  return out;
}

// A graph of one FULLY_CONNECTED with direct FLOAT8_E4M3FN constant weights
// [rows, cols], symmetric per-tensor or per-row quantization, and optional
// FLOAT32 bias.
class DirectFp8FullyConnectedGraph {
 public:
  DirectFp8FullyConnectedGraph(
      int32_t tokens, int32_t rows, int32_t columns, bool per_channel,
      bool with_bias = false,
      std::optional<float> scale_override = std::nullopt,
      int64_t zero_point = 0, int32_t quantized_dim = 0,
      uint8_t inject_nan_byte = 0)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        with_bias_(with_bias),
        weights_fp8_(static_cast<size_t>(rows) * columns),
        bias_(rows) {
    for (size_t i = 0; i < weights_fp8_.size(); ++i) {
      uint8_t b = static_cast<uint8_t>((i * 29 + 7) & 0xFFu);
      // Avoid NaN encodings (0x7F, 0xFF) unless explicitly injected.
      if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
      weights_fp8_[i] = b;
    }
    if (inject_nan_byte != 0 && !weights_fp8_.empty()) {
      weights_fp8_[weights_fp8_.size() / 2] = inject_nan_byte;
    }
    if (per_channel) {
      scales_.resize(rows);
      for (int32_t r = 0; r < rows; ++r) {
        scales_[r] = scale_override.has_value()
                         ? *scale_override
                         : 0.0005f * static_cast<float>(1 + r % 5);
      }
    } else {
      scales_ = {scale_override.value_or(0.001f)};
    }
    for (int32_t r = 0; r < rows; ++r) {
      bias_[r] = 0.0625f * static_cast<float>((r % 17) - 8);
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& weights = graph.EmplaceTensor();
    weights.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN, {rows, columns}));
    weights.SetName("weights_fp8");
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(weights_fp8_.data(), weights_fp8_.size()));
    if (per_channel) {
      std::vector<int64_t> zps(rows, zero_point);
      weights.SetQarams(
          MakePerChannelQuantization(scales_, zps, quantized_dim, weights));
    } else {
      weights.SetQarams(MakePerTensorQuantization(scales_[0], zero_point));
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& fc = graph.EmplaceOp();
    op_ = &fc;
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    if (with_bias) {
      auto& bias = graph.EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&output, fc);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> ReferenceFromBaseRows(const std::vector<float>& base,
                                           int32_t base_rows) const {
    const std::vector<float> base_dots = DirectFp8FullyConnectedReference(
        base, base_rows, rows_, columns_, weights_fp8_, scales_,
        /*bias=*/nullptr);
    return ExpandScaledOutputs(base_dots, base_rows, tokens_, rows_,
                               with_bias_ ? &bias_ : nullptr);
  }

  std::vector<float> DynamicReference(const std::vector<float>& input) const {
    return DynamicFp8FullyConnectedReference(input, tokens_, rows_, columns_,
                                             weights_fp8_, scales_,
                                             with_bias_ ? &bias_ : nullptr);
  }

  std::vector<float> DynamicReferenceRepeatedBaseRows(
      const std::vector<float>& base, int32_t base_rows) const {
    const std::vector<float> base_out = DynamicFp8FullyConnectedReference(
        base, base_rows, rows_, columns_, weights_fp8_, scales_,
        with_bias_ ? &bias_ : nullptr);
    std::vector<float> full(static_cast<size_t>(tokens_) * rows_);
    for (int32_t m = 0; m < tokens_; ++m) {
      const int32_t src = m % base_rows;
      std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                  full.data() + static_cast<size_t>(m) * rows_);
    }
    return full;
  }

  size_t WeightBytes() const { return weights_fp8_.size(); }

  std::vector<float> Int8RequantizedReference(
      const std::vector<float>& input) const {
    return Int8RequantizedReferenceRepeatedBaseRows(input, tokens_);
  }

  std::vector<float> Int8RequantizedReferenceRepeatedBaseRows(
      const std::vector<float>& base, int32_t base_rows) const {
    std::vector<int8_t> w_q(static_cast<size_t>(rows_) * columns_);
    std::vector<float> w_s(rows_);
    std::vector<float> row_real(columns_);
    const bool per_channel = scales_.size() > 1;
    for (int32_t r = 0; r < rows_; ++r) {
      const size_t offset = static_cast<size_t>(r) * columns_;
      const float scale = per_channel ? scales_[r] : scales_[0];
      for (int32_t k = 0; k < columns_; ++k) {
        row_real[k] = Fp8E4M3FnBitsToFloat(weights_fp8_[offset + k]) * scale;
      }
      w_s[r] = RequantizeRowToSymmetricInt8(row_real.data(), columns_,
                                            w_q.data() + offset);
    }
    const std::vector<float> base_out = Int8DynamicProductReference(
        base.data(), base_rows, rows_, columns_, w_q.data(), w_s.data(),
        with_bias_ ? bias_.data() : nullptr);
    std::vector<float> full(static_cast<size_t>(tokens_) * rows_);
    for (int32_t m = 0; m < tokens_; ++m) {
      const int32_t src = m % base_rows;
      std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                  full.data() + static_cast<size_t>(m) * rows_);
    }
    return full;
  }

 private:
  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  bool with_bias_;
  std::vector<uint8_t> weights_fp8_;
  std::vector<float> scales_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// Scalar reference for 4D BATCH_MATMUL over [1, heads, m, k] x [1, heads, k, n]
// (with optional adj_x / adj_y transpose of the last two axes of lhs / rhs).
inline std::vector<float> BatchMatmulReference(
    const std::vector<float>& lhs, const std::vector<float>& rhs, int32_t heads,
    int32_t m, int32_t k, int32_t n, bool adj_x = false, bool adj_y = false) {
  std::vector<float> out(static_cast<size_t>(heads) * m * n, 0.0f);
  const size_t lhs_stride = static_cast<size_t>(m) * k;
  const size_t rhs_stride = static_cast<size_t>(k) * n;
  const size_t out_stride = static_cast<size_t>(m) * n;
  for (int32_t h = 0; h < heads; ++h) {
    const float* a = lhs.data() + static_cast<size_t>(h) * lhs_stride;
    const float* b = rhs.data() + static_cast<size_t>(h) * rhs_stride;
    float* c = out.data() + static_cast<size_t>(h) * out_stride;
    for (int32_t i = 0; i < m; ++i) {
      for (int32_t j = 0; j < n; ++j) {
        double sum = 0.0;
        for (int32_t p = 0; p < k; ++p) {
          const float av = adj_x ? a[static_cast<size_t>(p) * m + i]
                                 : a[static_cast<size_t>(i) * k + p];
          const float bv = adj_y ? b[static_cast<size_t>(j) * k + p]
                                 : b[static_cast<size_t>(p) * n + j];
          sum += static_cast<double>(av) * static_cast<double>(bv);
        }
        c[static_cast<size_t>(i) * n + j] = static_cast<float>(sum);
      }
    }
  }
  return out;
}

// A graph of one 4D FLOAT32 BATCH_MATMUL:
// lhs [1, heads, adj_x?k:m, adj_x?m:k] x rhs [1, heads, adj_y?n:k, adj_y?k:n]
// -> output [1, heads, m, n]. `constant_rhs` makes rhs a compile-time constant
// (to verify H2 skips constant-operand BMMs).
class BatchMatmulGraph {
 public:
  BatchMatmulGraph(int32_t heads, int32_t m, int32_t k, int32_t n,
                   bool adj_x = false, bool adj_y = false,
                   bool constant_rhs = false)
      : heads_(heads),
        m_(m),
        k_(k),
        n_(n),
        adj_x_(adj_x),
        adj_y_(adj_y),
        const_rhs_(constant_rhs ? static_cast<size_t>(heads) * k * n : 0) {
    for (size_t i = 0; i < const_rhs_.size(); ++i) {
      const_rhs_[i] = 0.05f * static_cast<float>(static_cast<int>(i % 21) - 10);
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;

    auto& lhs = graph.EmplaceTensor();
    lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {1, heads, adj_x ? k : m, adj_x ? m : k}));
    lhs.SetName("lhs");
    graph.Inputs().push_back(&lhs);

    auto& rhs = graph.EmplaceTensor();
    rhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {1, heads, adj_y ? n : k, adj_y ? k : n}));
    rhs.SetName("rhs");
    if (constant_rhs) {
      SetWeightsFromUnownedBuffer(
          rhs.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(const_rhs_.data()),
              const_rhs_.size() * sizeof(float)));
    } else {
      graph.Inputs().push_back(&rhs);
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, heads, m, n}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& op = graph.EmplaceOp();
    op_ = &op;
    op.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT bmm_options;
    bmm_options.adj_x = adj_x;
    bmm_options.adj_y = adj_y;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(bmm_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&lhs, op);
    litert::internal::AttachInput(&rhs, op);
    litert::internal::AttachOutput(&output, op);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(const std::vector<float>& lhs,
                               const std::vector<float>& rhs) const {
    return BatchMatmulReference(lhs, rhs, heads_, m_, k_, n_, adj_x_, adj_y_);
  }

 private:
  int32_t heads_;
  int32_t m_;
  int32_t k_;
  int32_t n_;
  bool adj_x_;
  bool adj_y_;
  std::vector<float> const_rhs_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// A graph of one FULLY_CONNECTED with INT8 per-channel (axis 0) constant
// weights [rows, columns] and optional FLOAT32 bias [rows]:
// input [1, tokens, columns] FLOAT32 -> output [1, tokens, rows] FLOAT32.
class Int8PerChannelFullyConnectedGraph {
 public:
  Int8PerChannelFullyConnectedGraph(int32_t tokens, int32_t rows,
                                    int32_t columns, bool with_bias = true)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        with_bias_(with_bias),
        weights_q_(static_cast<size_t>(rows) * columns),
        scales_(rows),
        bias_(rows) {
    for (size_t i = 0; i < weights_q_.size(); ++i) {
      weights_q_[i] =
          static_cast<int8_t>(static_cast<int>((i * 37 + 5) % 251) - 125);
    }
    for (int32_t r = 0; r < rows; ++r) {
      scales_[r] = 0.0005f * static_cast<float>(1 + (r % 7));
      bias_[r] = 0.0625f * static_cast<float>((r % 17) - 8);
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& weights = graph.EmplaceTensor();
    weights.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt8, {rows, columns}));
    weights.SetName("weights_int8");
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(weights_q_.data()),
            weights_q_.size()));
    std::vector<int64_t> zps(rows, 0);
    weights.SetQarams(MakePerChannelQuantization(
        scales_, zps, /*quantized_dimension=*/0, weights));

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& fc = graph.EmplaceOp();
    op_ = &fc;
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    if (with_bias) {
      auto& bias = graph.EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&output, fc);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(const std::vector<float>& input) const {
    return ComputeReference(input, /*hybrid=*/false);
  }

  std::vector<float> HybridReference(const std::vector<float>& input) const {
    return ComputeReference(input, /*hybrid=*/true);
  }

 private:
  std::vector<float> ComputeReference(const std::vector<float>& input,
                                      bool hybrid) const {
    std::vector<float> effective_input = input;
    std::vector<float> row_scales(tokens_, 1.0f);
    if (hybrid) {
      for (int32_t m = 0; m < tokens_; ++m) {
        const size_t offset = static_cast<size_t>(m) * columns_;
        const auto params = litert::nvidia::QuantizeHybridInputRow(
            input.data() + offset, columns_, effective_input.data() + offset);
        row_scales[m] = params.scale;
      }
    }
    std::vector<float> out(static_cast<size_t>(tokens_) * rows_, 0.0f);
    for (int32_t m = 0; m < tokens_; ++m) {
      const float* x =
          effective_input.data() + static_cast<size_t>(m) * columns_;
      const double row_scale = row_scales[m];
      for (int32_t r = 0; r < rows_; ++r) {
        const size_t w_row = static_cast<size_t>(r) * columns_;
        const double w_scale = scales_[r];
        double acc = 0.0;
        for (int32_t k = 0; k < columns_; ++k) {
          acc += static_cast<double>(x[k]) *
                 (w_scale * static_cast<double>(weights_q_[w_row + k]));
        }
        acc *= row_scale;
        if (with_bias_) {
          acc += static_cast<double>(bias_[r]);
        }
        out[static_cast<size_t>(m) * rows_ + r] = static_cast<float>(acc);
      }
    }
    return out;
  }

  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  bool with_bias_;
  std::vector<int8_t> weights_q_;
  std::vector<float> scales_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// Quantizes and dequantizes FP32 values through per-tensor symmetric E4M3FN
// with `act_scale`.
inline std::vector<float> QuantizeDequantizeFp8Activations(
    const std::vector<float>& input, float act_scale) {
  std::vector<float> out(input.size());
  for (size_t i = 0; i < input.size(); ++i) {
    const uint8_t code = FloatToFp8E4M3FnBits(input[i] / act_scale);
    out[i] = Fp8E4M3FnBitsToFloat(code) * act_scale;
  }
  return out;
}

// A graph of QUANTIZE(FLOAT32 -> FLOAT8_E4M3FN per-tensor symmetric) ->
// DEQUANTIZE(-> FLOAT32) -> FULLY_CONNECTED(direct FLOAT8_E4M3FN constant
// weights [rows, columns] [, FLOAT32 bias]). Optional extra consumers on the
// quantized or dequantized intermediate tensors test single-consumer gating.
class Fp8QdqFullyConnectedGraph {
 public:
  Fp8QdqFullyConnectedGraph(int32_t tokens, int32_t rows, int32_t columns,
                            bool per_channel, float act_scale = 0.25f,
                            bool with_bias = false,
                            bool extra_q_consumer = false,
                            bool extra_dq_consumer = false,
                            uint8_t inject_nan_byte = 0)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        act_scale_(act_scale),
        with_bias_(with_bias),
        weights_fp8_(static_cast<size_t>(rows) * columns),
        bias_(rows) {
    for (size_t i = 0; i < weights_fp8_.size(); ++i) {
      uint8_t b = static_cast<uint8_t>((i * 29 + 7) & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
      weights_fp8_[i] = b;
    }
    if (inject_nan_byte != 0 && !weights_fp8_.empty()) {
      weights_fp8_[weights_fp8_.size() / 2] = inject_nan_byte;
    }
    if (per_channel) {
      scales_.resize(rows);
      for (int32_t r = 0; r < rows; ++r) {
        scales_[r] = 0.0005f * static_cast<float>(1 + r % 5);
      }
    } else {
      scales_ = {0.001f};
    }
    for (int32_t r = 0; r < rows; ++r) {
      bias_[r] = 0.0625f * static_cast<float>((r % 17) - 8);
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& q_act = graph.EmplaceTensor();
    q_act.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN,
                                       {1, tokens, columns}));
    q_act.SetName("q_act");
    q_act.SetQarams(MakePerTensorQuantization(act_scale, /*zero_point=*/0));

    auto& q_op = graph.EmplaceOp();
    q_op.SetOpCode(kLiteRtOpCodeTflQuantize);
    litert::internal::AttachInput(&input, q_op);
    litert::internal::AttachOutput(&q_act, q_op);
    ops_.push_back(&q_op);

    auto& dq_act = graph.EmplaceTensor();
    dq_act.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    dq_act.SetName("dq_act");

    auto& dq_op = graph.EmplaceOp();
    dq_op.SetOpCode(kLiteRtOpCodeTflDequantize);
    litert::internal::AttachInput(&q_act, dq_op);
    litert::internal::AttachOutput(&dq_act, dq_op);
    ops_.push_back(&dq_op);

    auto& weights = graph.EmplaceTensor();
    weights.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN, {rows, columns}));
    weights.SetName("weights_fp8");
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(weights_fp8_.data(), weights_fp8_.size()));
    if (per_channel) {
      std::vector<int64_t> zps(rows, 0);
      weights.SetQarams(MakePerChannelQuantization(
          scales_, zps, /*quantized_dimension=*/0, weights));
    } else {
      weights.SetQarams(MakePerTensorQuantization(scales_[0], 0));
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&dq_act, fc);
    litert::internal::AttachInput(&weights, fc);
    if (with_bias) {
      auto& bias = graph.EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&output, fc);
    ops_.push_back(&fc);

    if (extra_q_consumer) {
      auto& extra_out = graph.EmplaceTensor();
      extra_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                             {1, tokens, columns}));
      extra_out.SetName("extra_q_out");
      graph.Outputs().push_back(&extra_out);
      auto& dq2 = graph.EmplaceOp();
      dq2.SetOpCode(kLiteRtOpCodeTflDequantize);
      litert::internal::AttachInput(&q_act, dq2);
      litert::internal::AttachOutput(&extra_out, dq2);
      ops_.push_back(&dq2);
    }
    if (extra_dq_consumer) {
      auto& extra_out = graph.EmplaceTensor();
      extra_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                             {1, tokens, columns}));
      extra_out.SetName("extra_dq_out");
      graph.Outputs().push_back(&extra_out);
      auto& add = graph.EmplaceOp();
      add.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::BuiltinOptionsUnion add_opts;
      add_opts.Set(tflite::AddOptionsT{});
      litert::internal::SetTflOptions(add, std::move(add_opts));
      litert::internal::AttachInput(&dq_act, add);
      litert::internal::AttachInput(&dq_act, add);
      litert::internal::AttachOutput(&extra_out, add);
      ops_.push_back(&add);
    }
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  std::vector<float> Reference(const std::vector<float>& input) const {
    const std::vector<float> qdq =
        QuantizeDequantizeFp8Activations(input, act_scale_);
    return DirectFp8FullyConnectedReference(qdq, tokens_, rows_, columns_,
                                            weights_fp8_, scales_,
                                            with_bias_ ? &bias_ : nullptr);
  }

  std::vector<float> Int8RequantizedReference(
      const std::vector<float>& input) const {
    std::vector<int8_t> w_q(static_cast<size_t>(rows_) * columns_);
    std::vector<float> w_s(rows_);
    std::vector<float> row_real(columns_);
    for (int32_t r = 0; r < rows_; ++r) {
      const float s = scales_.size() == 1 ? scales_[0] : scales_[r];
      const size_t offset = static_cast<size_t>(r) * columns_;
      for (int32_t k = 0; k < columns_; ++k) {
        row_real[k] = Fp8E4M3FnBitsToFloat(weights_fp8_[offset + k]) * s;
      }
      w_s[r] = RequantizeRowToSymmetricInt8(row_real.data(), columns_,
                                            w_q.data() + offset);
    }
    return Int8DynamicProductReference(input.data(), tokens_, rows_, columns_,
                                       w_q.data(), w_s.data(),
                                       with_bias_ ? bias_.data() : nullptr);
  }

  std::vector<float> DynamicFp8BypassReference(
      const std::vector<float>& input) const {
    return DynamicFp8FullyConnectedReference(input, tokens_, rows_, columns_,
                                             weights_fp8_, scales_,
                                             with_bias_ ? &bias_ : nullptr);
  }

  // Computes reference when `tokens_` rows repeat `base` (`base_rows` rows)
  // cyclically without rescaling, keeping nonlinear E4M3FN rounding exact.
  std::vector<float> ReferenceRepeatedBaseRows(const std::vector<float>& base,
                                               int32_t base_rows) const {
    const std::vector<float> base_qdq =
        QuantizeDequantizeFp8Activations(base, act_scale_);
    const std::vector<float> base_out = DirectFp8FullyConnectedReference(
        base_qdq, base_rows, rows_, columns_, weights_fp8_, scales_,
        with_bias_ ? &bias_ : nullptr);
    std::vector<float> full(static_cast<size_t>(tokens_) * rows_);
    for (int32_t m = 0; m < tokens_; ++m) {
      const int32_t src = m % base_rows;
      std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                  full.data() + static_cast<size_t>(m) * rows_);
    }
    return full;
  }

  static std::vector<float> RepeatBaseRows(const std::vector<float>& base,
                                           int32_t base_rows, int32_t tokens,
                                           int32_t columns) {
    std::vector<float> full(static_cast<size_t>(tokens) * columns);
    for (int32_t m = 0; m < tokens; ++m) {
      const int32_t src = m % base_rows;
      std::copy_n(base.data() + static_cast<size_t>(src) * columns, columns,
                  full.data() + static_cast<size_t>(m) * columns);
    }
    return full;
  }

 private:
  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  float act_scale_;
  bool with_bias_;
  std::vector<uint8_t> weights_fp8_;
  std::vector<float> scales_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// The q, k and v products of one attention stream as an FP8 export writes
// them: one QUANTIZE(FLOAT32 -> FLOAT8_E4M3FN per-tensor symmetric) ->
// DEQUANTIZE(-> FLOAT32) pair over [1, tokens, columns], read by `products`
// FULLY_CONNECTED ops, each over its own direct FLOAT8_E4M3FN constant
// weights [rows, columns] with its own per-tensor scale and no bias. Their
// results are concatenated along the last axis into the one output
// [1, tokens, products * rows], so that a test reads all of them at once.
// `extra_mul_consumer` adds a MUL that also reads the DEQUANTIZE output (a
// second subgraph output); `dequantize_is_output` makes the DEQUANTIZE output
// a subgraph output itself.
class SharedFp8QdqProductsGraph {
 public:
  SharedFp8QdqProductsGraph(int32_t tokens, int32_t rows, int32_t columns,
                            int32_t products = 3,
                            bool extra_mul_consumer = false,
                            bool dequantize_is_output = false,
                            float act_scale = 0.25f)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        products_(products),
        act_scale_(act_scale),
        weights_fp8_(products),
        scales_(products) {
    for (int32_t p = 0; p < products; ++p) {
      weights_fp8_[p].resize(static_cast<size_t>(rows) * columns);
      for (size_t i = 0; i < weights_fp8_[p].size(); ++i) {
        // A different pattern for each product, so that results that changed
        // places do not pass for each other. No E4M3FN NaN encoding.
        uint8_t b =
            static_cast<uint8_t>((i * (29 + 2 * p) + 7 + 53 * p) & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
        weights_fp8_[p][i] = b;
      }
      scales_[p] = 0.001f * static_cast<float>(1 + p);
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& q_act = graph.EmplaceTensor();
    q_act.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN,
                                       {1, tokens, columns}));
    q_act.SetName("q_act");
    q_act.SetQarams(MakePerTensorQuantization(act_scale, /*zero_point=*/0));

    auto& q_op = graph.EmplaceOp();
    q_op.SetOpCode(kLiteRtOpCodeTflQuantize);
    litert::internal::AttachInput(&input, q_op);
    litert::internal::AttachOutput(&q_act, q_op);
    ops_.push_back(&q_op);

    auto& dq_act = graph.EmplaceTensor();
    dq_act.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    dq_act.SetName("dq_act");

    auto& dq_op = graph.EmplaceOp();
    dq_op.SetOpCode(kLiteRtOpCodeTflDequantize);
    litert::internal::AttachInput(&q_act, dq_op);
    litert::internal::AttachOutput(&dq_act, dq_op);
    ops_.push_back(&dq_op);

    std::vector<LiteRtTensorT*> results;
    for (int32_t p = 0; p < products; ++p) {
      auto& weights = graph.EmplaceTensor();
      weights.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN,
                                           {rows, columns}));
      weights.SetName("weights_fp8_" + std::to_string(p));
      SetWeightsFromUnownedBuffer(
          weights.Weights(),
          litert::BufferRef<uint8_t>(weights_fp8_[p].data(),
                                     weights_fp8_[p].size()));
      weights.SetQarams(MakePerTensorQuantization(scales_[p], 0));

      auto& result = graph.EmplaceTensor();
      result.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
      result.SetName("product_" + std::to_string(p));
      results.push_back(&result);

      auto& fc = graph.EmplaceOp();
      fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(options));
      litert::internal::AttachInput(&dq_act, fc);
      litert::internal::AttachInput(&weights, fc);
      litert::internal::AttachOutput(&result, fc);
      ops_.push_back(&fc);
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, tokens, products * rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& concat = graph.EmplaceOp();
    concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
    tflite::ConcatenationOptionsT concat_options;
    concat_options.axis = 2;
    tflite::BuiltinOptionsUnion concat_union;
    concat_union.Set(std::move(concat_options));
    litert::internal::SetTflOptions(concat, std::move(concat_union));
    for (LiteRtTensorT* result : results) {
      litert::internal::AttachInput(result, concat);
    }
    litert::internal::AttachOutput(&output, concat);
    ops_.push_back(&concat);

    if (extra_mul_consumer) {
      auto& extra_out = graph.EmplaceTensor();
      extra_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                             {1, tokens, columns}));
      extra_out.SetName("extra_mul_out");
      graph.Outputs().push_back(&extra_out);
      auto& mul = graph.EmplaceOp();
      mul.SetOpCode(kLiteRtOpCodeTflMul);
      tflite::BuiltinOptionsUnion mul_opts;
      mul_opts.Set(tflite::MulOptionsT{});
      litert::internal::SetTflOptions(mul, std::move(mul_opts));
      litert::internal::AttachInput(&dq_act, mul);
      litert::internal::AttachInput(&input, mul);
      litert::internal::AttachOutput(&extra_out, mul);
      ops_.push_back(&mul);
    }
    if (dequantize_is_output) {
      graph.Outputs().push_back(&dq_act);
    }
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  // The bytes of the FP8 weights of all the products.
  size_t WeightBytes() const {
    return static_cast<size_t>(products_) * rows_ * columns_;
  }

  // The output for an input of `tokens_` rows that repeat the `base_rows`
  // rows of `base` in turn (RepeatBaseRows of Fp8QdqFullyConnectedGraph): the
  // scalar FP8 reference of each product over the quantized and dequantized
  // input, side by side.
  std::vector<float> ReferenceRepeatedBaseRows(const std::vector<float>& base,
                                               int32_t base_rows) const {
    const std::vector<float> base_qdq =
        QuantizeDequantizeFp8Activations(base, act_scale_);
    const size_t width = static_cast<size_t>(products_) * rows_;
    std::vector<float> full(static_cast<size_t>(tokens_) * width);
    for (int32_t p = 0; p < products_; ++p) {
      const std::vector<float> base_out = DirectFp8FullyConnectedReference(
          base_qdq, base_rows, rows_, columns_, weights_fp8_[p], {scales_[p]});
      for (int32_t m = 0; m < tokens_; ++m) {
        const int32_t src = m % base_rows;
        std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                    full.data() + static_cast<size_t>(m) * width +
                        static_cast<size_t>(p) * rows_);
      }
    }
    return full;
  }

  // Scalar reference when LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS
  // bypasses the static FP8 Q/DQ pair and runs per-token INT8 x per-row INT8
  // directly on the unquantized input.
  std::vector<float> Int8RequantizedReferenceRepeatedBaseRows(
      const std::vector<float>& base, int32_t base_rows) const {
    const size_t width = static_cast<size_t>(products_) * rows_;
    std::vector<float> full(static_cast<size_t>(tokens_) * width);
    std::vector<int8_t> w_q(static_cast<size_t>(rows_) * columns_);
    std::vector<float> w_s(rows_);
    std::vector<float> row_real(columns_);
    for (int32_t p = 0; p < products_; ++p) {
      for (int32_t r = 0; r < rows_; ++r) {
        const size_t offset = static_cast<size_t>(r) * columns_;
        for (int32_t k = 0; k < columns_; ++k) {
          row_real[k] =
              Fp8E4M3FnBitsToFloat(weights_fp8_[p][offset + k]) * scales_[p];
        }
        w_s[r] = RequantizeRowToSymmetricInt8(row_real.data(), columns_,
                                              w_q.data() + offset);
      }
      const std::vector<float> base_out = Int8DynamicProductReference(
          base.data(), base_rows, rows_, columns_, w_q.data(), w_s.data());
      for (int32_t m = 0; m < tokens_; ++m) {
        const int32_t src = m % base_rows;
        std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                    full.data() + static_cast<size_t>(m) * width +
                        static_cast<size_t>(p) * rows_);
      }
    }
    return full;
  }

 private:
  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  int32_t products_;
  float act_scale_;
  std::vector<std::vector<uint8_t>> weights_fp8_;
  std::vector<float> scales_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// Four (by default) direct FLOAT8_E4M3FN constant FULLY_CONNECTED ops reading
// ONE unquantized FLOAT32 input [1, tokens, columns] with no static Q/DQ
// chain, concatenated along the last axis into [1, tokens, products * rows]:
// the q, k, v and MLP-in fanout of a single-stream diffusion transformer block.
class SharedDirectFp8ProductsGraph {
 public:
  SharedDirectFp8ProductsGraph(int32_t tokens, int32_t rows, int32_t columns,
                               int32_t products = 4, bool per_channel = true,
                               bool with_bias = false,
                               tflite::ActivationFunctionType fused_activation =
                                   tflite::ActivationFunctionType_NONE)
      : tokens_(tokens),
        rows_(rows),
        columns_(columns),
        products_(products),
        with_bias_(with_bias),
        weights_fp8_(products),
        scales_(products),
        bias_(products) {
    for (int32_t p = 0; p < products; ++p) {
      weights_fp8_[p].resize(static_cast<size_t>(rows) * columns);
      for (size_t i = 0; i < weights_fp8_[p].size(); ++i) {
        uint8_t b =
            static_cast<uint8_t>((i * (29 + 2 * p) + 7 + 53 * p) & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
        weights_fp8_[p][i] = b;
      }
      if (per_channel) {
        scales_[p].resize(rows);
        for (int32_t r = 0; r < rows; ++r) {
          scales_[p][r] = 0.0005f * static_cast<float>(1 + (r + p) % 5);
        }
      } else {
        scales_[p] = {0.001f * static_cast<float>(1 + p)};
      }
      bias_[p].resize(rows);
      for (int32_t r = 0; r < rows; ++r) {
        bias_[p][r] = 0.0625f * static_cast<float>(((r + 3 * p) % 17) - 8);
      }
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    std::vector<LiteRtTensorT*> results;
    for (int32_t p = 0; p < products; ++p) {
      auto& weights = graph.EmplaceTensor();
      weights.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN,
                                           {rows, columns}));
      weights.SetName("weights_fp8_" + std::to_string(p));
      SetWeightsFromUnownedBuffer(
          weights.Weights(),
          litert::BufferRef<uint8_t>(weights_fp8_[p].data(),
                                     weights_fp8_[p].size()));
      if (per_channel) {
        std::vector<int64_t> zps(rows, 0);
        weights.SetQarams(MakePerChannelQuantization(
            scales_[p], zps, /*quantized_dimension=*/0, weights));
      } else {
        weights.SetQarams(MakePerTensorQuantization(scales_[p][0], 0));
      }

      auto& result = graph.EmplaceTensor();
      result.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
      result.SetName("product_" + std::to_string(p));
      results.push_back(&result);

      auto& fc = graph.EmplaceOp();
      fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      fc_options.fused_activation_function = fused_activation;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(options));
      litert::internal::AttachInput(&input, fc);
      litert::internal::AttachInput(&weights, fc);
      if (with_bias) {
        auto& bias = graph.EmplaceTensor();
        bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
        bias.SetName("bias_" + std::to_string(p));
        SetWeightsFromUnownedBuffer(
            bias.Weights(),
            litert::BufferRef<uint8_t>(
                reinterpret_cast<const uint8_t*>(bias_[p].data()),
                bias_[p].size() * sizeof(float)));
        litert::internal::AttachInput(&bias, fc);
      }
      litert::internal::AttachOutput(&result, fc);
      ops_.push_back(&fc);
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, tokens, products * rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& concat = graph.EmplaceOp();
    concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
    tflite::ConcatenationOptionsT concat_options;
    concat_options.axis = 2;
    tflite::BuiltinOptionsUnion concat_union;
    concat_union.Set(std::move(concat_options));
    litert::internal::SetTflOptions(concat, std::move(concat_union));
    for (LiteRtTensorT* result : results) {
      litert::internal::AttachInput(result, concat);
    }
    litert::internal::AttachOutput(&output, concat);
    ops_.push_back(&concat);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  size_t WeightBytes() const {
    return static_cast<size_t>(products_) * rows_ * columns_;
  }

  std::vector<float> DynamicReferenceRepeatedBaseRows(
      const std::vector<float>& base, int32_t base_rows) const {
    const size_t width = static_cast<size_t>(products_) * rows_;
    std::vector<float> full(static_cast<size_t>(tokens_) * width);
    for (int32_t p = 0; p < products_; ++p) {
      const std::vector<float> base_out = DynamicFp8FullyConnectedReference(
          base, base_rows, rows_, columns_, weights_fp8_[p], scales_[p],
          with_bias_ ? &bias_[p] : nullptr);
      for (int32_t m = 0; m < tokens_; ++m) {
        const int32_t src = m % base_rows;
        std::copy_n(base_out.data() + static_cast<size_t>(src) * rows_, rows_,
                    full.data() + static_cast<size_t>(m) * width +
                        static_cast<size_t>(p) * rows_);
      }
    }
    return full;
  }

 private:
  int32_t tokens_;
  int32_t rows_;
  int32_t columns_;
  int32_t products_;
  bool with_bias_;
  std::vector<std::vector<uint8_t>> weights_fp8_;
  std::vector<std::vector<float>> scales_;
  std::vector<std::vector<float>> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// Scalar reference for EMBEDDING_LOOKUP(ids [n], table [rows, columns]) ->
// [n, columns]: out[i, j] = values[ids[i], j] * scale of row ids[i], in one
// FP32 multiply as the TFLite kernel does. `values` holds the table before
// scaling (float(q) for an INT8 table); `scales` is empty for a table without
// quantization, one scale, or one per row. An id outside [0, rows) gives a row
// of zeros: the answer of the diffusion lowering, where the TFLite kernel
// fails the invoke.
inline std::vector<float> EmbeddingLookupReference(
    const std::vector<int32_t>& ids, int32_t rows, int32_t columns,
    const std::vector<float>& values, const std::vector<float>& scales) {
  std::vector<float> out(ids.size() * static_cast<size_t>(columns), 0.0f);
  for (size_t i = 0; i < ids.size(); ++i) {
    const int32_t id = ids[i];
    if (id < 0 || id >= rows) {
      continue;
    }
    const float* src = values.data() + static_cast<size_t>(id) * columns;
    float* dst = out.data() + i * static_cast<size_t>(columns);
    if (scales.empty()) {
      std::copy(src, src + columns, dst);
      continue;
    }
    const float scale = scales.size() == 1 ? scales[0] : scales[id];
    for (int32_t j = 0; j < columns; ++j) {
      dst[j] = src[j] * scale;
    }
  }
  return out;
}

// What an EmbeddingLookupGraph changes from the form the diffusion policy
// takes.
struct EmbeddingLookupVariant {
  // INT8 with a scale per row: the scales run along the columns instead
  // (per-channel quantization on axis 1, `columns` scales).
  bool scales_along_columns = false;
  // The zero point of an INT8 table (the last one, with a scale per row).
  int64_t zero_point = 0;
  // INT8 with one scale: the table is INT4 instead, two elements per byte.
  bool int4 = false;
  // INT8 with a scale per row: the row whose scale is 0, when not negative.
  int32_t zero_scale_row = -1;
};

// A graph of one EMBEDDING_LOOKUP over a constant table [rows, columns] of
// `kind`: ids [n] INT32 -> output [n, columns] FLOAT32.
class EmbeddingLookupGraph {
 public:
  EmbeddingLookupGraph(int32_t n, int32_t rows, int32_t columns,
                       litert::nvidia::EmbeddingTableKind kind,
                       const EmbeddingLookupVariant& variant = {})
      : rows_(rows),
        columns_(columns),
        values_(static_cast<size_t>(rows) * columns) {
    using litert::nvidia::EmbeddingTableKind;
    const size_t elements = values_.size();
    const bool is_float = kind == EmbeddingTableKind::kFloat32;
    if (is_float) {
      for (size_t i = 0; i < elements; ++i) {
        values_[i] = 0.001f * static_cast<float>(
                                  static_cast<int>((i * 29 + 7) % 977) - 488);
      }
      table_.resize(elements * sizeof(float));
      std::memcpy(table_.data(), values_.data(), table_.size());
    } else if (variant.int4) {
      table_.resize((elements + 1) / 2);
      for (size_t i = 0; i < table_.size(); ++i) {
        table_[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
      }
      for (size_t i = 0; i < elements; ++i) {
        values_[i] = static_cast<float>(Int4At(table_, i));
      }
    } else {
      // Every INT8 value, the two ends first.
      table_.resize(elements);
      for (size_t i = 0; i < elements; ++i) {
        const int q = i == 0   ? -128
                      : i == 1 ? 127
                               : static_cast<int>((i * 37 + 5) % 256) - 128;
        table_[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        values_[i] = static_cast<float>(q);
      }
    }
    if (kind == EmbeddingTableKind::kInt8PerTensor) {
      scales_ = {0.00390625f * 1.7f};
    } else if (kind == EmbeddingTableKind::kInt8PerRow) {
      // A scale per row, every fifth one negative.
      scales_.resize(variant.scales_along_columns ? columns : rows);
      for (size_t r = 0; r < scales_.size(); ++r) {
        scales_[r] =
            (r % 5 == 3 ? -0.0005f : 0.0005f) * static_cast<float>(1 + r % 7);
      }
      if (variant.zero_scale_row >= 0) {
        scales_[variant.zero_scale_row] = 0.0f;
      }
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& ids = graph.EmplaceTensor();
    ids.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {n}));
    ids.SetName("ids");
    graph.Inputs().push_back(&ids);

    auto& table = graph.EmplaceTensor();
    table.SetType(MakeRankedTensorType(is_float ? kLiteRtElementTypeFloat32
                                       : variant.int4 ? kLiteRtElementTypeInt4
                                                      : kLiteRtElementTypeInt8,
                                       {rows, columns}));
    table.SetName("table");
    SetWeightsFromUnownedBuffer(
        table.Weights(),
        litert::BufferRef<uint8_t>(table_.data(), table_.size()));
    if (kind == EmbeddingTableKind::kInt8PerTensor) {
      table.SetQarams(
          MakePerTensorQuantization(scales_[0], variant.zero_point));
    } else if (kind == EmbeddingTableKind::kInt8PerRow) {
      std::vector<int64_t> zero_points(scales_.size(), 0);
      zero_points.back() = variant.zero_point;
      table.SetQarams(MakePerChannelQuantization(
          scales_, zero_points,
          /*quantized_dimension=*/variant.scales_along_columns ? 1 : 0, table));
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {n, columns}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& op = graph.EmplaceOp();
    op_ = &op;
    op.SetOpCode(kLiteRtOpCodeTflEmbeddingLookup);
    litert::internal::AttachInput(&ids, op);
    litert::internal::AttachInput(&table, op);
    litert::internal::AttachOutput(&output, op);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  // The result for `ids` (n of them), of a graph of a form that is taken.
  std::vector<float> Reference(const std::vector<int32_t>& ids) const {
    return EmbeddingLookupReference(ids, rows_, columns_, values_, scales_);
  }

  // The table before scaling, and the scales (none, one, or one per row).
  const std::vector<float>& values() const { return values_; }
  const std::vector<float>& scales() const { return scales_; }

 private:
  int32_t rows_;
  int32_t columns_;
  std::vector<float> values_;
  std::vector<uint8_t> table_;
  std::vector<float> scales_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// Scalar reference for a group norm over NHWC [1, size, size, channels] with
// `groups` groups of adjacent channels, as an image decoder computes it:
// (x - mean) / sqrt(variance + epsilon) * weight[c] + bias[c], the statistics
// of a group over its channels and every pixel.
inline std::vector<float> GroupNormReference(const std::vector<float>& input,
                                             int32_t size, int32_t channels,
                                             int32_t groups, float epsilon,
                                             const std::vector<float>& weight,
                                             const std::vector<float>& bias) {
  const size_t pixels = static_cast<size_t>(size) * size;
  const int32_t per_group = channels / groups;
  std::vector<float> out(input.size());
  for (int32_t g = 0; g < groups; ++g) {
    double sum = 0.0;
    for (size_t p = 0; p < pixels; ++p) {
      for (int32_t c = g * per_group; c < (g + 1) * per_group; ++c) {
        sum += static_cast<double>(input[p * channels + c]);
      }
    }
    const double count = static_cast<double>(pixels) * per_group;
    const double mean = sum / count;
    double squares = 0.0;
    for (size_t p = 0; p < pixels; ++p) {
      for (int32_t c = g * per_group; c < (g + 1) * per_group; ++c) {
        const double d = static_cast<double>(input[p * channels + c]) - mean;
        squares += d * d;
      }
    }
    const double scale =
        1.0 / std::sqrt(squares / count + static_cast<double>(epsilon));
    for (size_t p = 0; p < pixels; ++p) {
      for (int32_t c = g * per_group; c < (g + 1) * per_group; ++c) {
        const double d = static_cast<double>(input[p * channels + c]) - mean;
        out[p * channels + c] =
            static_cast<float>(d * scale * static_cast<double>(weight[c]) +
                               static_cast<double>(bias[c]));
      }
    }
  }
  return out;
}

// What a ResnetBlockGraph has beyond its norm and SiLU.
struct ResnetBlockOptions {
  // A 3x3 CONV_2D from `in_channels` to `channels` in front of the norm.
  // Without it the norm reads the input of the graph, and `in_channels` is
  // `channels`.
  bool stem_convolution = true;
  // The 3x3 CONV_2D behind the SiLU.
  bool convolution = true;
  // The ADD of the block's input (the result of the stem convolution, or the
  // input of the graph) to its result.
  bool residual = true;
  // The second MEAN of the norm keeps its dims and no RESHAPE follows the
  // ADD of epsilon. An image decoder export writes the other form.
  bool variance_keeps_dims = false;
  // A fused activation on one op of the norm core: RELU on the SUB or on the
  // apply MUL, RELU6 on the square MUL or on the ADD of epsilon. No export
  // writes one; a norm with one is not a norm core. Reference() does not
  // model it.
  enum class NormActivation {
    kNone,
    kSubRelu,
    kSquareRelu6,
    kEpsilonAddRelu6,
    kApplyRelu,
  };
  NormActivation norm_activation = NormActivation::kNone;
  // The model states the result of the convolution behind the SiLU as
  // BFLOAT16. For a graph without the residual add, whose output it is.
  // Reference() does not model it.
  bool bfloat16_convolution_result = false;
  // Behind the SiLU, the left and right halves of the image change places:
  // two SLICE ops along W and a CONCATENATION of their results on axis 2.
  bool swap_halves = false;
  // RESIZE_NEAREST_NEIGHBOR to twice the size, half_pixel_centers.
  bool upsample = false;
  // A final TRANSPOSE {0, 3, 1, 2}: the output of the graph is NCHW.
  bool nchw_output = false;
  // Attach a second consumer to the norm core's apply output (before the
  // trailing RESHAPE) so spatial GroupNorm must reject and keep the core.
  bool norm_core_extra_consumer = false;
};

// A graph of the residual block of an image decoder, with the group norm
// written op by op as the export writes it:
//   h   = CONV_2D 3x3 (x)                                      [stem]
//   a   = RESHAPE(TRANSPOSE(h, {0, 3, 1, 2}), [1, G, C / G, S * S])
//   m   = MEAN(a, {2, 3}, keep_dims)        d = SUB(a, m)
//   v   = MEAN(MUL(d, d), {2, 3})           no keep_dims: [1, G]
//   r   = RSQRT(RESHAPE(ADD(v, epsilon), [1, G, 1, 1]))
//   n   = RESHAPE(MUL(d, r), [1, C, S, S]) * weight + bias     [1, C, 1, 1]
//   act = n' * LOGISTIC(n'), n' = TRANSPOSE(n, {0, 2, 3, 1})   SiLU
//   y   = CONV_2D 3x3 (act) + h
// then optionally RESIZE_NEAREST_NEIGHBOR x2 and a TRANSPOSE to NCHW; and
// optionally, between the SiLU and the convolution, the halves of the image
// swapped by SLICE and CONCATENATION.
// x [1, size, size, in_channels] FLOAT32 -> y FLOAT32.
class ResnetBlockGraph {
 public:
  ResnetBlockGraph(int32_t size, int32_t in_channels, int32_t channels,
                   int32_t groups, const ResnetBlockOptions& options = {})
      : size_(size),
        in_channels_(in_channels),
        channels_(channels),
        groups_(groups),
        options_(options),
        stem_filter_(static_cast<size_t>(channels) * 9 * in_channels),
        stem_bias_(channels),
        weight_(channels),
        bias_(channels),
        filter_(static_cast<size_t>(channels) * 9 * channels),
        conv_bias_(channels),
        group_shape_{1, groups, channels / groups, size * size},
        statistic_shape_{1, groups, 1, 1},
        nchw_shape_{1, channels, size, size},
        resize_size_{2 * size, 2 * size},
        half_begin_{0, 0, size / 2, 0},
        half_size_{1, size, size / 2, channels} {
    for (size_t i = 0; i < stem_filter_.size(); ++i) {
      stem_filter_[i] =
          0.01f * static_cast<float>(static_cast<int>(i % 41) - 20);
    }
    for (size_t i = 0; i < filter_.size(); ++i) {
      filter_[i] = 0.002f * static_cast<float>(static_cast<int>(i % 37) - 18);
    }
    for (int32_t c = 0; c < channels; ++c) {
      stem_bias_[c] = 0.0625f * static_cast<float>((c % 15) - 7);
      weight_[c] = 0.5f + 0.03125f * static_cast<float>(c % 17);
      bias_[c] = 0.0625f * static_cast<float>((c % 13) - 6);
      conv_bias_[c] = 0.03125f * static_cast<float>((c % 11) - 5);
    }

    graph_ = &model_.EmplaceSubgraph();
    auto& input = Float({1, size, size, in_channels}, "input");
    graph_->Inputs().push_back(&input);
    LiteRtTensorT* h = &input;
    if (options.stem_convolution) {
      h = &Convolution(input, stem_filter_, stem_bias_, in_channels, "stem");
    }

    // The norm.
    auto& nchw = Float({1, channels, size, size}, "norm_nchw");
    Shuffle(kLiteRtOpCodeTflTranspose, *h, to_nchw_, nchw);
    auto& a = Float(group_shape_, "norm_a");
    Shuffle(kLiteRtOpCodeTflReshape, nchw, group_shape_, a);
    auto& m = Float(statistic_shape_, "norm_m");
    Mean(a, /*keep_dims=*/true, m);
    using NormActivation = ResnetBlockOptions::NormActivation;
    const auto activation_at = [&options](NormActivation place, bool relu6) {
      if (options.norm_activation != place) {
        return tflite::ActivationFunctionType_NONE;
      }
      return relu6 ? tflite::ActivationFunctionType_RELU6
                   : tflite::ActivationFunctionType_RELU;
    };
    auto& d = Float(group_shape_, "norm_d");
    Binary<tflite::SubOptionsT>(
        kLiteRtOpCodeTflSub, a, m, d,
        activation_at(NormActivation::kSubRelu, /*relu6=*/false));
    auto& sq = Float(group_shape_, "norm_sq");
    Binary<tflite::MulOptionsT>(
        kLiteRtOpCodeTflMul, d, d, sq,
        activation_at(NormActivation::kSquareRelu6, /*relu6=*/true));
    const std::vector<int32_t> flat_shape = {1, groups};
    const std::vector<int32_t>& variance_shape =
        options.variance_keeps_dims ? statistic_shape_ : flat_shape;
    auto& v = Float(variance_shape, "norm_v");
    Mean(sq, options.variance_keeps_dims, v);
    auto& epsilon = graph_->EmplaceTensor();
    epsilon.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
    epsilon.SetName("norm_epsilon");
    SetWeightsFromUnownedBuffer(
        epsilon.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&epsilon_),
                                   sizeof(epsilon_)));
    auto& ve = Float(variance_shape, "norm_ve");
    Binary<tflite::AddOptionsT>(
        kLiteRtOpCodeTflAdd, v, epsilon, ve,
        activation_at(NormActivation::kEpsilonAddRelu6, /*relu6=*/true));
    LiteRtTensorT* rsqrt_input = &ve;
    if (!options.variance_keeps_dims) {
      rsqrt_input = &Float(statistic_shape_, "norm_ve_reshaped");
      Shuffle(kLiteRtOpCodeTflReshape, ve, statistic_shape_, *rsqrt_input);
    }
    auto& r = Float(statistic_shape_, "norm_r");
    Unary(kLiteRtOpCodeTflRsqrt, *rsqrt_input, r);
    auto& o = Float(group_shape_, "norm_o");
    Binary<tflite::MulOptionsT>(
        kLiteRtOpCodeTflMul, d, r, o,
        activation_at(NormActivation::kApplyRelu, /*relu6=*/false));
    auto& o_nchw = Float(nchw_shape_, "norm_o_nchw");
    Shuffle(kLiteRtOpCodeTflReshape, o, nchw_shape_, o_nchw);
    LiteRtTensorT* extra_norm_out = nullptr;
    if (options.norm_core_extra_consumer) {
      auto& extra = Float(nchw_shape_, "norm_o_extra");
      Shuffle(kLiteRtOpCodeTflReshape, o, nchw_shape_, extra);
      extra_norm_out = &extra;
    }
    auto& weight = FloatConstant(weight_, {1, channels, 1, 1}, "norm_weight");
    auto& weighted = Float(nchw_shape_, "norm_weighted");
    Binary<tflite::MulOptionsT>(kLiteRtOpCodeTflMul, o_nchw, weight, weighted);
    auto& bias = FloatConstant(bias_, {1, channels, 1, 1}, "norm_bias");
    auto& biased = Float(nchw_shape_, "norm_biased");
    Binary<tflite::AddOptionsT>(kLiteRtOpCodeTflAdd, weighted, bias, biased);
    auto& n = Float({1, size, size, channels}, "norm_nhwc");
    Shuffle(kLiteRtOpCodeTflTranspose, biased, to_nhwc_, n);

    // SiLU.
    auto& gate = Float({1, size, size, channels}, "silu_gate");
    Unary(kLiteRtOpCodeTflLogistic, n, gate);
    auto& act = Float({1, size, size, channels}, "silu");
    Binary<tflite::MulOptionsT>(kLiteRtOpCodeTflMul, n, gate, act);

    LiteRtTensorT* y = &act;
    if (options.swap_halves) {
      auto& left = Float(half_size_, "left_half");
      Slice(act, zero_begin_, left);
      auto& right = Float(half_size_, "right_half");
      Slice(act, half_begin_, right);
      auto& swapped = Float({1, size, size, channels}, "swapped_halves");
      auto& concat = graph_->EmplaceOp();
      concat.SetOpCode(kLiteRtOpCodeTflConcatenation);
      tflite::ConcatenationOptionsT concat_options;
      concat_options.axis = 2;
      tflite::BuiltinOptionsUnion concat_union;
      concat_union.Set(std::move(concat_options));
      litert::internal::SetTflOptions(concat, std::move(concat_union));
      litert::internal::AttachInput(&right, concat);
      litert::internal::AttachInput(&left, concat);
      litert::internal::AttachOutput(&swapped, concat);
      ops_.push_back(&concat);
      y = &swapped;
    }
    if (options.convolution) {
      y = &Convolution(*y, filter_, conv_bias_, channels, "conv",
                       options.bfloat16_convolution_result
                           ? kLiteRtElementTypeBFloat16
                           : kLiteRtElementTypeFloat32);
    }
    if (options.residual) {
      auto& sum = Float({1, size, size, channels}, "residual");
      Binary<tflite::AddOptionsT>(kLiteRtOpCodeTflAdd, *y, *h, sum);
      y = &sum;
    }
    if (options.upsample) {
      auto& resized = Float({1, 2 * size, 2 * size, channels}, "upsampled");
      auto& resize_size = Int32Constant(resize_size_, "resize_size");
      auto& resize = graph_->EmplaceOp();
      resize.SetOpCode(kLiteRtOpCodeTflResizeNearestNeighbor);
      tflite::ResizeNearestNeighborOptionsT resize_options;
      resize_options.align_corners = false;
      resize_options.half_pixel_centers = true;
      tflite::BuiltinOptionsUnion resize_union;
      resize_union.Set(std::move(resize_options));
      litert::internal::SetTflOptions(resize, std::move(resize_union));
      litert::internal::AttachInput(y, resize);
      litert::internal::AttachInput(&resize_size, resize);
      litert::internal::AttachOutput(&resized, resize);
      ops_.push_back(&resize);
      y = &resized;
    }
    if (options.nchw_output) {
      const int32_t out_size = options.upsample ? 2 * size : size;
      auto& out_nchw = Float({1, channels, out_size, out_size}, "output_nchw");
      Shuffle(kLiteRtOpCodeTflTranspose, *y, to_nchw_, out_nchw);
      y = &out_nchw;
    }
    y->SetName("output");
    graph_->Outputs().push_back(y);
    if (extra_norm_out != nullptr) {
      graph_->Outputs().push_back(extra_norm_out);
    }
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  // The number of elements of the input and of the output.
  size_t InputElements() const {
    return static_cast<size_t>(size_) * size_ * in_channels_;
  }
  size_t OutputElements() const {
    const size_t out_size = options_.upsample ? 2 * size_ : size_;
    return out_size * out_size * channels_;
  }

  // The result for `input`, in double precision, in the layout of the output.
  std::vector<float> Reference(const std::vector<float>& input) const {
    const std::vector<float> h =
        options_.stem_convolution
            ? ConvolutionReference(input, size_, in_channels_, channels_,
                                   stem_filter_, stem_bias_)
            : input;
    std::vector<float> y = GroupNormReference(h, size_, channels_, groups_,
                                              epsilon_, weight_, bias_);
    for (float& value : y) {
      const double x = static_cast<double>(value);
      value = static_cast<float>(x / (1.0 + std::exp(-x)));
    }
    if (options_.swap_halves) {
      std::vector<float> swapped(y.size());
      const int32_t half = size_ / 2;
      for (int32_t row = 0; row < size_; ++row) {
        for (int32_t column = 0; column < size_; ++column) {
          const size_t from =
              (static_cast<size_t>(row) * size_ + (column + half) % size_) *
              channels_;
          const size_t to =
              (static_cast<size_t>(row) * size_ + column) * channels_;
          std::copy_n(y.data() + from, channels_, swapped.data() + to);
        }
      }
      y = std::move(swapped);
    }
    if (options_.convolution) {
      y = ConvolutionReference(y, size_, channels_, channels_, filter_,
                               conv_bias_);
    }
    if (options_.residual) {
      for (size_t i = 0; i < y.size(); ++i) {
        y[i] = static_cast<float>(static_cast<double>(y[i]) +
                                  static_cast<double>(h[i]));
      }
    }
    int32_t out_size = size_;
    if (options_.upsample) {
      out_size = 2 * size_;
      y = NearestResizeReference(y, size_, size_, channels_, out_size, out_size,
                                 /*align_corners=*/false,
                                 /*half_pixel_centers=*/true);
    }
    if (options_.nchw_output) {
      const size_t pixels = static_cast<size_t>(out_size) * out_size;
      std::vector<float> nchw(y.size());
      for (size_t p = 0; p < pixels; ++p) {
        for (int32_t c = 0; c < channels_; ++c) {
          nchw[static_cast<size_t>(c) * pixels + p] = y[p * channels_ + c];
        }
      }
      y = std::move(nchw);
    }
    return y;
  }

 private:
  LiteRtTensorT& Float(const std::vector<int32_t>& dims, const char* name) {
    auto& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    tensor.SetName(name);
    return tensor;
  }

  // A FLOAT32 constant over `values`, which the graph does not own.
  LiteRtTensorT& FloatConstant(const std::vector<float>& values,
                               const std::vector<int32_t>& dims,
                               const char* name) {
    auto& tensor = Float(dims, name);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(values.data()),
                              values.size() * sizeof(float)));
    return tensor;
  }

  // An INT32 constant [n] over `values`, which the graph does not own.
  LiteRtTensorT& Int32Constant(const std::vector<int32_t>& values,
                               const char* name) {
    auto& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32,
                                        {static_cast<int32_t>(values.size())}));
    tensor.SetName(name);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(values.data()),
                              values.size() * sizeof(int32_t)));
    return tensor;
  }

  // 3x3 SAME stride-1 CONV_2D of `input` to `channels_` channels, its result
  // of `result_type`.
  LiteRtTensorT& Convolution(
      LiteRtTensorT& input, const std::vector<float>& filter_values,
      const std::vector<float>& bias_values, int32_t in_channels,
      const char* name,
      LiteRtElementType result_type = kLiteRtElementTypeFloat32) {
    auto& filter =
        FloatConstant(filter_values, {channels_, 3, 3, in_channels}, name);
    auto& bias = FloatConstant(bias_values, {channels_}, name);
    auto& output = graph_->EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(result_type, {1, size_, size_, channels_}));
    output.SetName(name);
    auto& conv = graph_->EmplaceOp();
    conv.SetOpCode(kLiteRtOpCodeTflConv2d);
    tflite::Conv2DOptionsT conv_options;
    conv_options.padding = tflite::Padding_SAME;
    conv_options.stride_w = 1;
    conv_options.stride_h = 1;
    conv_options.dilation_w_factor = 1;
    conv_options.dilation_h_factor = 1;
    tflite::BuiltinOptionsUnion conv_union;
    conv_union.Set(std::move(conv_options));
    litert::internal::SetTflOptions(conv, std::move(conv_union));
    litert::internal::AttachInput(&input, conv);
    litert::internal::AttachInput(&filter, conv);
    litert::internal::AttachInput(&bias, conv);
    litert::internal::AttachOutput(&output, conv);
    ops_.push_back(&conv);
    return output;
  }

  // TRANSPOSE or RESHAPE of `input` by the INT32 constant `argument`.
  void Shuffle(LiteRtOpCode code, LiteRtTensorT& input,
               const std::vector<int32_t>& argument, LiteRtTensorT& output) {
    auto& constant = Int32Constant(argument, "shuffle_argument");
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(code);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&constant, op);
    litert::internal::AttachOutput(&output, op);
    ops_.push_back(&op);
  }

  // SLICE of half of `input` along W, from `begin`.
  void Slice(LiteRtTensorT& input, const std::vector<int32_t>& begin,
             LiteRtTensorT& output) {
    auto& begin_constant = Int32Constant(begin, "slice_begin");
    auto& size_constant = Int32Constant(half_size_, "slice_size");
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSlice);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&begin_constant, op);
    litert::internal::AttachInput(&size_constant, op);
    litert::internal::AttachOutput(&output, op);
    ops_.push_back(&op);
  }

  // MEAN of `input` over the axes {2, 3}.
  void Mean(LiteRtTensorT& input, bool keep_dims, LiteRtTensorT& output) {
    auto& axes = Int32Constant(axes_, "mean_axes");
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflMean);
    tflite::ReducerOptionsT reducer_options;
    reducer_options.keep_dims = keep_dims;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(reducer_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&axes, op);
    litert::internal::AttachOutput(&output, op);
    ops_.push_back(&op);
  }

  void Unary(LiteRtOpCode code, LiteRtTensorT& input, LiteRtTensorT& output) {
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(code);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachOutput(&output, op);
    ops_.push_back(&op);
  }

  template <typename Options>
  void Binary(LiteRtOpCode code, LiteRtTensorT& lhs, LiteRtTensorT& rhs,
              LiteRtTensorT& output,
              tflite::ActivationFunctionType activation =
                  tflite::ActivationFunctionType_NONE) {
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(code);
    Options op_options;
    op_options.fused_activation_function = activation;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(op_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&lhs, op);
    litert::internal::AttachInput(&rhs, op);
    litert::internal::AttachOutput(&output, op);
    ops_.push_back(&op);
  }

  int32_t size_;
  int32_t in_channels_;
  int32_t channels_;
  int32_t groups_;
  ResnetBlockOptions options_;
  float epsilon_ = 1e-6f;
  std::vector<float> stem_filter_;
  std::vector<float> stem_bias_;
  std::vector<float> weight_;
  std::vector<float> bias_;
  std::vector<float> filter_;
  std::vector<float> conv_bias_;
  std::vector<int32_t> group_shape_;
  std::vector<int32_t> statistic_shape_;
  std::vector<int32_t> nchw_shape_;
  std::vector<int32_t> resize_size_;
  std::vector<int32_t> half_begin_;
  std::vector<int32_t> half_size_;
  const std::vector<int32_t> zero_begin_ = {0, 0, 0, 0};
  const std::vector<int32_t> to_nchw_ = {0, 3, 1, 2};
  const std::vector<int32_t> to_nhwc_ = {0, 2, 3, 1};
  const std::vector<int32_t> axes_ = {2, 3};
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// A graph whose tensors share values across the two layouts:
//   y = TRANSPOSE(x, {0, 2, 3, 1})        x is NCHW, y its NHWC form
//   a = TRANSPOSE(y, {0, 3, 1, 2})        x again
//   b = TRANSPOSE(y, {0, 3, 1, 2})        and again
//   c = CONV_2D 3x3 (y)
// with a, b and c its outputs. Under NCHW twins neither TRANSPOSE is a layer,
// so a and b are the input of the network itself, twice: each output still
// needs a tensor of its own.
// x [1, channels, size, size] FLOAT32 -> a, b [1, channels, size, size],
// c [1, size, size, channels], FLOAT32.
class LayoutAliasGraph {
 public:
  LayoutAliasGraph(int32_t size, int32_t channels)
      : filter_(static_cast<size_t>(channels) * 9 * channels), bias_(channels) {
    for (size_t i = 0; i < filter_.size(); ++i) {
      filter_[i] = 0.01f * static_cast<float>(static_cast<int>(i % 23) - 11);
    }
    graph_ = &model_.EmplaceSubgraph();
    auto& x = Float({1, channels, size, size}, "input");
    graph_->Inputs().push_back(&x);
    auto& y = Float({1, size, size, channels}, "nhwc");
    Transpose(x, to_nhwc_, y);
    auto& a = Float({1, channels, size, size}, "output_a");
    Transpose(y, to_nchw_, a);
    auto& b = Float({1, channels, size, size}, "output_b");
    Transpose(y, to_nchw_, b);
    auto& filter = Float({channels, 3, 3, channels}, "filter");
    SetWeightsFromUnownedBuffer(
        filter.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(filter_.data()),
                              filter_.size() * sizeof(float)));
    auto& bias = Float({channels}, "bias");
    SetWeightsFromUnownedBuffer(
        bias.Weights(), litert::BufferRef<uint8_t>(
                            reinterpret_cast<const uint8_t*>(bias_.data()),
                            bias_.size() * sizeof(float)));
    auto& c = Float({1, size, size, channels}, "output_c");
    auto& conv = graph_->EmplaceOp();
    conv.SetOpCode(kLiteRtOpCodeTflConv2d);
    tflite::Conv2DOptionsT conv_options;
    conv_options.padding = tflite::Padding_SAME;
    conv_options.stride_w = 1;
    conv_options.stride_h = 1;
    conv_options.dilation_w_factor = 1;
    conv_options.dilation_h_factor = 1;
    tflite::BuiltinOptionsUnion conv_union;
    conv_union.Set(std::move(conv_options));
    litert::internal::SetTflOptions(conv, std::move(conv_union));
    litert::internal::AttachInput(&y, conv);
    litert::internal::AttachInput(&filter, conv);
    litert::internal::AttachInput(&bias, conv);
    litert::internal::AttachOutput(&c, conv);
    graph_->Outputs().push_back(&a);
    graph_->Outputs().push_back(&b);
    graph_->Outputs().push_back(&c);
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  LiteRtTensorT& Float(const std::vector<int32_t>& dims, const char* name) {
    auto& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    tensor.SetName(name);
    return tensor;
  }

  void Transpose(LiteRtTensorT& input, const std::vector<int32_t>& permutation,
                 LiteRtTensorT& output) {
    auto& constant = graph_->EmplaceTensor();
    constant.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
    constant.SetName("permutation");
    SetWeightsFromUnownedBuffer(
        constant.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(permutation.data()),
            permutation.size() * sizeof(int32_t)));
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflTranspose);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&constant, op);
    litert::internal::AttachOutput(&output, op);
  }

  std::vector<float> filter_;
  std::vector<float> bias_;
  const std::vector<int32_t> to_nchw_ = {0, 3, 1, 2};
  const std::vector<int32_t> to_nhwc_ = {0, 2, 3, 1};
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
};

// A 3x3 SAME CONV_2D([1, size, size, channels]) followed by ADD with a rank-5
// one-element constant [1, 1, 1, 1, 1], yielding a rank-5 output
// [1, 1, size, size, channels]. Under NCHW twins the ADD raises the rank past
// 4 and therefore must leave twins rather than holding a rank-5 tensor in the
// twin map.
class ConvRankFiveBroadcastGraph {
 public:
  ConvRankFiveBroadcastGraph(int32_t size, int32_t channels,
                             bool constant_first = false)
      : filter_(static_cast<size_t>(channels) * 9 * channels), bias_(channels) {
    for (size_t i = 0; i < filter_.size(); ++i) {
      filter_[i] = 0.01f * static_cast<float>(static_cast<int>(i % 23) - 11);
    }
    graph_ = &model_.EmplaceSubgraph();
    auto& input = Float({1, size, size, channels}, "input");
    graph_->Inputs().push_back(&input);

    auto& filter = Float({channels, 3, 3, channels}, "filter");
    SetWeightsFromUnownedBuffer(
        filter.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(filter_.data()),
                              filter_.size() * sizeof(float)));
    auto& bias = Float({channels}, "bias");
    SetWeightsFromUnownedBuffer(
        bias.Weights(), litert::BufferRef<uint8_t>(
                            reinterpret_cast<const uint8_t*>(bias_.data()),
                            bias_.size() * sizeof(float)));
    auto& conv_out = Float({1, size, size, channels}, "conv_out");
    auto& conv = graph_->EmplaceOp();
    conv.SetOpCode(kLiteRtOpCodeTflConv2d);
    tflite::Conv2DOptionsT conv_options;
    conv_options.padding = tflite::Padding_SAME;
    conv_options.stride_w = 1;
    conv_options.stride_h = 1;
    conv_options.dilation_w_factor = 1;
    conv_options.dilation_h_factor = 1;
    tflite::BuiltinOptionsUnion conv_union;
    conv_union.Set(std::move(conv_options));
    litert::internal::SetTflOptions(conv, std::move(conv_union));
    litert::internal::AttachInput(&input, conv);
    litert::internal::AttachInput(&filter, conv);
    litert::internal::AttachInput(&bias, conv);
    litert::internal::AttachOutput(&conv_out, conv);
    ops_.push_back(&conv);

    auto& offset = Float({1, 1, 1, 1, 1}, "rank5_offset");
    SetWeightsFromUnownedBuffer(
        offset.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&offset_),
                                   sizeof(offset_)));
    auto& output = Float({1, 1, size, size, channels}, "output");
    auto& add = graph_->EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::BuiltinOptionsUnion add_union;
    add_union.Set(tflite::AddOptionsT{});
    litert::internal::SetTflOptions(add, std::move(add_union));
    if (constant_first) {
      litert::internal::AttachInput(&offset, add);
      litert::internal::AttachInput(&conv_out, add);
    } else {
      litert::internal::AttachInput(&conv_out, add);
      litert::internal::AttachInput(&offset, add);
    }
    litert::internal::AttachOutput(&output, add);
    ops_.push_back(&add);
    graph_->Outputs().push_back(&output);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  LiteRtTensorT& Float(const std::vector<int32_t>& dims, const char* name) {
    auto& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    tensor.SetName(name);
    return tensor;
  }

  std::vector<float> filter_;
  std::vector<float> bias_;
  float offset_ = 0.25f;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// The form of the table of a OneHotTableLookupGraph.
enum class OneHotTableForm { kFloat32, kInt8PerTensor, kInt8PerColumn };

inline const char* OneHotTableFormName(OneHotTableForm form) {
  switch (form) {
    case OneHotTableForm::kFloat32:
      return "float32";
    case OneHotTableForm::kInt8PerTensor:
      return "int8_per_tensor";
    case OneHotTableForm::kInt8PerColumn:
      return "int8_per_column";
  }
  return "unknown";
}

// A graph of ONE_HOT(ids [n], depth, on 1, off 0) along a new last axis whose
// result is the left operand of a BATCH_MATMUL with a constant table
// [depth, columns]: the row lookup that every policy lowers to a gather
// (LowerOneHotTableLookup), with the layers it shares with EMBEDDING_LOOKUP
// under the diffusion policy.
// ids [n] INT32 -> output [n, columns] FLOAT32.
class OneHotTableLookupGraph {
 public:
  OneHotTableLookupGraph(int32_t n, int32_t depth, int32_t columns,
                         OneHotTableForm form)
      : depth_(depth) {
    const size_t elements = static_cast<size_t>(depth) * columns;
    if (form == OneHotTableForm::kFloat32) {
      std::vector<float> values(elements);
      for (size_t i = 0; i < elements; ++i) {
        values[i] = 0.001f * static_cast<float>(
                                 static_cast<int>((i * 29 + 7) % 977) - 488);
      }
      table_.resize(elements * sizeof(float));
      std::memcpy(table_.data(), values.data(), table_.size());
    } else {
      table_.resize(elements);
      for (size_t i = 0; i < elements; ++i) {
        table_[i] = static_cast<uint8_t>((i * 37 + 5) & 0xFF);
      }
    }
    if (form == OneHotTableForm::kInt8PerTensor) {
      scales_ = {0.0078125f};
    } else if (form == OneHotTableForm::kInt8PerColumn) {
      scales_.resize(columns);
      for (int32_t c = 0; c < columns; ++c) {
        scales_[c] = 0.0005f * static_cast<float>(1 + c % 7);
      }
    }

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& ids = graph.EmplaceTensor();
    ids.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {n}));
    ids.SetName("ids");
    graph.Inputs().push_back(&ids);

    auto& depth_tensor = graph.EmplaceTensor();
    depth_tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {}));
    depth_tensor.SetName("depth");
    SetWeightsFromUnownedBuffer(
        depth_tensor.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&depth_),
                                   sizeof(depth_)));
    auto& on = graph.EmplaceTensor();
    on.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
    on.SetName("on");
    SetWeightsFromUnownedBuffer(
        on.Weights(), litert::BufferRef<uint8_t>(
                          reinterpret_cast<const uint8_t*>(&on_), sizeof(on_)));
    auto& off = graph.EmplaceTensor();
    off.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
    off.SetName("off");
    SetWeightsFromUnownedBuffer(
        off.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&off_),
                                   sizeof(off_)));

    auto& selection = graph.EmplaceTensor();
    selection.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {n, depth}));
    selection.SetName("selection");

    auto& one_hot = graph.EmplaceOp();
    one_hot.SetOpCode(kLiteRtOpCodeTflOneHot);
    tflite::OneHotOptionsT one_hot_options;
    one_hot_options.axis = -1;
    tflite::BuiltinOptionsUnion one_hot_union;
    one_hot_union.Set(std::move(one_hot_options));
    litert::internal::SetTflOptions(one_hot, std::move(one_hot_union));
    litert::internal::AttachInput(&ids, one_hot);
    litert::internal::AttachInput(&depth_tensor, one_hot);
    litert::internal::AttachInput(&on, one_hot);
    litert::internal::AttachInput(&off, one_hot);
    litert::internal::AttachOutput(&selection, one_hot);
    ops_.push_back(&one_hot);

    auto& table = graph.EmplaceTensor();
    table.SetType(MakeRankedTensorType(form == OneHotTableForm::kFloat32
                                           ? kLiteRtElementTypeFloat32
                                           : kLiteRtElementTypeInt8,
                                       {depth, columns}));
    table.SetName("table");
    SetWeightsFromUnownedBuffer(
        table.Weights(),
        litert::BufferRef<uint8_t>(table_.data(), table_.size()));
    if (form == OneHotTableForm::kInt8PerTensor) {
      table.SetQarams(MakePerTensorQuantization(scales_[0], /*zero_point=*/0));
    } else if (form == OneHotTableForm::kInt8PerColumn) {
      std::vector<int64_t> zero_points(columns, 0);
      table.SetQarams(MakePerChannelQuantization(
          scales_, zero_points, /*quantized_dimension=*/1, table));
    }

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {n, columns}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& product = graph.EmplaceOp();
    product.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT product_options;
    tflite::BuiltinOptionsUnion product_union;
    product_union.Set(std::move(product_options));
    litert::internal::SetTflOptions(product, std::move(product_union));
    litert::internal::AttachInput(&selection, product);
    litert::internal::AttachInput(&table, product);
    litert::internal::AttachOutput(&output, product);
    ops_.push_back(&product);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  int32_t depth_;
  float on_ = 1.0f;
  float off_ = 0.0f;
  std::vector<uint8_t> table_;
  std::vector<float> scales_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// The forms an export gives the weights of the products of a transformer
// block.
enum class BlockWeightKind {
  // FLOAT16 constants, each behind a DEQUANTIZE right in front of its
  // FULLY_CONNECTED.
  kFloat16,
  // Direct FLOAT8_E4M3FN constants with a scale per row.
  kFp8PerRow,
  // Direct FLOAT8_E4M3FN constants with one scale, and a static per-tensor
  // QUANTIZE -> DEQUANTIZE in front of each product input: the q, k, v and
  // MLP-in products of a block read one pair.
  kFp8StaticQdq,
  // Constant blockwise INT4 weights (block size 32) with FLOAT16 block scales.
  kInt4Blockwise,
};

inline const char* BlockWeightKindName(BlockWeightKind kind) {
  switch (kind) {
    case BlockWeightKind::kFloat16:
      return "fp16";
    case BlockWeightKind::kFp8PerRow:
      return "fp8_per_row";
    case BlockWeightKind::kFp8StaticQdq:
      return "fp8_static_qdq";
    case BlockWeightKind::kInt4Blockwise:
      return "int4_block32";
  }
  return "?";
}

// The sizes of a SingleStreamBlockGraph. The width of a token is
// heads * head_depth, the MLP is three times as wide.
struct SingleStreamBlockShape {
  int32_t text_tokens = 0;
  int32_t image_tokens = 0;
  int32_t heads = 0;
  int32_t head_depth = 0;
  // Blocks in the graph, each over the result of the one before.
  int32_t blocks = 1;

  int32_t tokens() const { return text_tokens + image_tokens; }
  int32_t width() const { return heads * head_depth; }
};

// The constant weights of the blocks of a SingleStreamBlockGraph:
// deterministic pseudo-random values, the norm of each row of a product near
// 1. They do not depend on the number of tokens, so graphs of several sizes
// can read one object, which has to outlive them.
class SingleStreamBlockWeights {
 public:
  // The products of a block, in the order of their ops.
  enum ProductIndex {
    kQuery = 0,
    kKey,
    kValue,
    kAttentionOut,
    kMlpIn,
    kMlpOut,
    kProductsPerBlock,
  };

  struct Product {
    int32_t rows = 0;
    int32_t columns = 0;
    // FLOAT16, FLOAT8_E4M3FN, or packed INT4 values, row by row.
    std::vector<uint8_t> bytes;
    // FP8 kinds: one scale per row, or one scale.
    std::vector<float> scales;
    // Blockwise INT4 kind: FLOAT16 scales [rows, columns / block_size].
    std::vector<uint16_t> block_scales_fp16;
    int32_t block_size = 0;
  };

  SingleStreamBlockWeights(BlockWeightKind kind, int32_t heads,
                           int32_t head_depth, int32_t blocks)
      : kind_(kind), heads_(heads), head_depth_(head_depth), blocks_(blocks) {
    const int32_t width = heads * head_depth;
    const int32_t shapes[kProductsPerBlock][2] = {
        {width, width}, {width, width},     {width, width},
        {width, width}, {6 * width, width}, {width, 3 * width},
    };
    products_.resize(static_cast<size_t>(blocks) * kProductsPerBlock);
    norm_weights_.resize(static_cast<size_t>(blocks) * 2);
    uint32_t state = 0x9E3779B9u;
    for (int32_t b = 0; b < blocks; ++b) {
      for (int p = 0; p < kProductsPerBlock; ++p) {
        Fill(shapes[p][0], shapes[p][1], &state,
             &products_[static_cast<size_t>(b) * kProductsPerBlock + p]);
      }
      for (int n = 0; n < 2; ++n) {
        std::vector<float>& weight =
            norm_weights_[static_cast<size_t>(b) * 2 + n];
        weight.resize(head_depth);
        for (float& value : weight) {
          value = 0.75f + 0.5f * NextUniform(&state);
        }
      }
    }
  }

  BlockWeightKind kind() const { return kind_; }
  int32_t heads() const { return heads_; }
  int32_t head_depth() const { return head_depth_; }
  int32_t blocks() const { return blocks_; }

  const Product& product(int32_t block, int index) const {
    return products_[static_cast<size_t>(block) * kProductsPerBlock + index];
  }

  // The weight [head_depth] of the RMS norm of q (`which` 0) or k (1).
  const std::vector<float>& norm_weight(int32_t block, int which) const {
    return norm_weights_[static_cast<size_t>(block) * 2 + which];
  }

  // The bytes of the weights of all the products.
  size_t ProductBytes() const {
    size_t bytes = 0;
    for (const Product& product : products_) {
      bytes += product.bytes.size();
    }
    return bytes;
  }

  // A value in [0, 1) of the sequence of `state`.
  static float NextUniform(uint32_t* state) {
    *state = *state * 1664525u + 1013904223u;
    return static_cast<float>(*state >> 8) * (1.0f / 16777216.0f);
  }

 private:
  // Fills `product` [rows, columns] with values of magnitude in
  // [0.1 * a, a] and either sign, a such that a row has a norm near 1.
  void Fill(int32_t rows, int32_t columns, uint32_t* state,
            Product* product) const {
    product->rows = rows;
    product->columns = columns;
    // The mean square of 0.1 + 0.9 * u, u uniform in [0, 1), is 0.37.
    const float bound = 1.0f / std::sqrt(0.37f * static_cast<float>(columns));
    const size_t count = static_cast<size_t>(rows) * columns;
    if (kind_ == BlockWeightKind::kInt4Blockwise) {
      constexpr int32_t kBlock = 32;
      product->block_size = kBlock;
      product->bytes.assign((count + 1) / 2, 0);
      const int32_t blocks_per_row = columns / kBlock;
      product->block_scales_fp16.resize(static_cast<size_t>(rows) *
                                        blocks_per_row);
      std::vector<float> row(columns);
      for (int32_t r = 0; r < rows; ++r) {
        for (float& value : row) {
          const float magnitude = bound * (0.1f + 0.9f * NextUniform(state));
          value = NextUniform(state) < 0.5f ? -magnitude : magnitude;
        }
        const size_t row_base = static_cast<size_t>(r) * columns;
        const size_t scale_base = static_cast<size_t>(r) * blocks_per_row;
        for (int32_t blk = 0; blk < blocks_per_row; ++blk) {
          float blk_max = 0.0f;
          for (int32_t j = 0; j < kBlock; ++j) {
            blk_max = std::max(blk_max, std::fabs(row[blk * kBlock + j]));
          }
          const uint16_t scale_bits =
              FloatToHalfBits(std::max(blk_max / 7.0f, 1e-4f));
          product->block_scales_fp16[scale_base + blk] = scale_bits;
          const float scale = HalfBitsToFloat(scale_bits);
          for (int32_t j = 0; j < kBlock; ++j) {
            const float rounded = std::round(row[blk * kBlock + j] / scale);
            const int q = std::max(-8, std::min(7, static_cast<int>(rounded)));
            const uint8_t nibble = static_cast<uint8_t>(q) & 0x0Fu;
            const size_t idx = row_base + static_cast<size_t>(blk) * kBlock + j;
            if (idx % 2 == 0) {
              product->bytes[idx / 2] = nibble;
            } else {
              product->bytes[idx / 2] |= static_cast<uint8_t>(nibble << 4);
            }
          }
        }
      }
      return;
    }
    const bool fp8 = kind_ != BlockWeightKind::kFloat16;
    product->bytes.resize(fp8 ? count : 2 * count);
    if (kind_ == BlockWeightKind::kFp8PerRow) {
      product->scales.resize(rows);
    } else if (kind_ == BlockWeightKind::kFp8StaticQdq) {
      product->scales = {bound / 448.0f};
    }
    std::vector<float> row(columns);
    for (int32_t r = 0; r < rows; ++r) {
      float row_max = 0.0f;
      for (float& value : row) {
        const float magnitude = bound * (0.1f + 0.9f * NextUniform(state));
        value = NextUniform(state) < 0.5f ? -magnitude : magnitude;
        row_max = std::max(row_max, magnitude);
      }
      const size_t base = static_cast<size_t>(r) * columns;
      if (!fp8) {
        for (int32_t k = 0; k < columns; ++k) {
          const uint16_t bits = Fp16Bits(row[k]);
          std::memcpy(product->bytes.data() + 2 * (base + k), &bits,
                      sizeof(bits));
        }
        continue;
      }
      float scale = product->scales[0];
      if (kind_ == BlockWeightKind::kFp8PerRow) {
        // The largest value of the row is the largest FP8 value, as a
        // per-row export scales it.
        scale = row_max / 448.0f;
        product->scales[r] = scale;
      }
      for (int32_t k = 0; k < columns; ++k) {
        product->bytes[base + k] = FloatToFp8E4M3FnBits(row[k] / scale);
      }
    }
  }

  BlockWeightKind kind_;
  int32_t heads_;
  int32_t head_depth_;
  int32_t blocks_;
  std::vector<Product> products_;
  std::vector<std::vector<float>> norm_weights_;
};

// One block of a single-stream diffusion transformer, rebuilt op for op in
// the order and with the shapes of a FLUX export (108 ops; a further block in
// the same graph reuses the six modulation slices and the two `1 + scale`
// sums of the first, 100 ops):
//   - modulation: SLICE x6 of the two [1, 1, 3 * width] inputs into shift,
//     scale and gate of the image and of the text tokens; ADD 1 to a scale;
//   - a layer norm of each stream in scale-and-shift form (MEAN keep_dims=0
//     over the width, SUB, MUL, MEAN, ADD epsilon, RSQRT, then
//     x * r + (0 - r * mean)), MUL (1 + scale), ADD shift;
//   - CONCATENATION of the text and the image tokens;
//   - four FULLY_CONNECTED ops on that one tensor: q, k, v [width, width] and
//     MLP-in [6 * width, width];
//   - an RMS norm of q and of k over the head depth (MUL x * x, MEAN
//     keep_dims=0, ADD epsilon, RESHAPE, RSQRT, MUL, MUL by a constant
//     [1, 1, 1, head_depth]);
//   - the rotation of q and of k: RESHAPE to pairs, two SLICEs, MUL -1,
//     CONCATENATION, RESHAPE, MUL by the sine table, MUL by the cosine table,
//     ADD;
//   - MUL by head_depth^(-1/4), TRANSPOSE {0, 2, 1, 3} of q and v and
//     {0, 2, 3, 1} of k, RESHAPEs, BATCH_MATMUL, ADD of the mask, SOFTMAX,
//     BATCH_MATMUL, TRANSPOSE back, the attention-out FULLY_CONNECTED;
//   - the gated MLP: two SLICEs of the MLP-in result, LOGISTIC, two MULs, the
//     MLP-out FULLY_CONNECTED [width, 3 * width];
//   - ADD of the two results, a SLICE per stream, MUL by its gate, ADD to the
//     stream.
// No product has a bias. Inputs, in order: image tokens [1, I, width], text
// tokens [1, T, width], image modulation and text modulation [1, 1, 3 * width],
// cosine and sine tables [1, T + I, 1, head_depth], mask [1, 1, 1, T + I], all
// FLOAT32. Outputs: image tokens, text tokens.
class SingleStreamBlockGraph {
 public:
  using Dims = std::vector<int32_t>;

  // `weights` has to outlive the graph and to have at least `shape.blocks`
  // blocks of the heads and head depth of `shape`.
  SingleStreamBlockGraph(const SingleStreamBlockShape& shape,
                         const SingleStreamBlockWeights& weights)
      : shape_(shape), weights_(weights) {
    graph_ = &model_.EmplaceSubgraph();
    const int32_t width = shape.width();
    const int32_t tokens = shape.tokens();
    LiteRtTensorT* image =
        &Input({1, shape.image_tokens, width}, "image_tokens");
    LiteRtTensorT* text = &Input({1, shape.text_tokens, width}, "text_tokens");
    auto& image_modulation = Input({1, 1, 3 * width}, "image_modulation");
    auto& text_modulation = Input({1, 1, 3 * width}, "text_modulation");
    cosines_ = &Input({1, tokens, 1, shape.head_depth}, "cosines");
    sines_ = &Input({1, tokens, 1, shape.head_depth}, "sines");
    mask_ = &Input({1, 1, 1, tokens}, "mask");

    const Dims part = {1, 1, width};
    auto& image_shift = Slice(image_modulation, {0, 0, 0}, part);
    auto& image_scale = Slice(image_modulation, {0, 0, width}, part);
    image_gate_ = &Slice(image_modulation, {0, 0, 2 * width}, part);
    auto& text_shift = Slice(text_modulation, {0, 0, 0}, part);
    auto& text_scale = Slice(text_modulation, {0, 0, width}, part);
    text_gate_ = &Slice(text_modulation, {0, 0, 2 * width}, part);
    image_shift_ = &image_shift;
    text_shift_ = &text_shift;

    for (int32_t block = 0; block < shape.blocks; ++block) {
      if (block == 0) {
        image_scale_plus_one_ = &Binary<tflite::AddOptionsT>(
            kLiteRtOpCodeTflAdd, image_scale, Scalar(1.0f), part);
      }
      auto& image_normed = NormAndModulate(
          *image, shape.image_tokens, *image_scale_plus_one_, *image_shift_);
      if (block == 0) {
        text_scale_plus_one_ = &Binary<tflite::AddOptionsT>(
            kLiteRtOpCodeTflAdd, text_scale, Scalar(1.0f), part);
      }
      auto& text_normed = NormAndModulate(*text, shape.text_tokens,
                                          *text_scale_plus_one_, *text_shift_);
      AddBlockBody(block, text_normed, image_normed, &text, &image);
    }
    image->SetName("image_tokens_out");
    text->SetName("text_tokens_out");
    graph_->Outputs().push_back(image);
    graph_->Outputs().push_back(text);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  // The op codes of the graph, in order.
  std::vector<LiteRtOpCode> OpCodes() const {
    std::vector<LiteRtOpCode> codes;
    codes.reserve(ops_.size());
    for (const LiteRtOpT* op : ops_) {
      codes.push_back(op->OpCode());
    }
    return codes;
  }

  // Values for the inputs of the graph, in their order: unit normal tokens,
  // small modulation values, the cosines and sines of real angles (one angle
  // for the two halves of a pair), and a mask of zeros.
  std::vector<std::vector<float>> Inputs() const {
    const int32_t width = shape_.width();
    const int32_t tokens = shape_.tokens();
    const int32_t depth = shape_.head_depth;
    uint32_t state = 0x2545F491u;
    std::vector<std::vector<float>> inputs(7);
    inputs[0] =
        Normal(static_cast<size_t>(shape_.image_tokens) * width, 1.0f, &state);
    inputs[1] =
        Normal(static_cast<size_t>(shape_.text_tokens) * width, 1.0f, &state);
    inputs[2] = Normal(static_cast<size_t>(3) * width, 0.1f, &state);
    inputs[3] = Normal(static_cast<size_t>(3) * width, 0.1f, &state);
    inputs[4].resize(static_cast<size_t>(tokens) * depth);
    inputs[5].resize(static_cast<size_t>(tokens) * depth);
    for (int32_t t = 0; t < tokens; ++t) {
      for (int32_t d = 0; d < depth; ++d) {
        const double frequency =
            std::pow(10000.0, -static_cast<double>(2 * (d / 2)) / depth);
        const double angle = static_cast<double>(t) * frequency;
        const size_t at = static_cast<size_t>(t) * depth + d;
        inputs[4][at] = static_cast<float>(std::cos(angle));
        inputs[5][at] = static_cast<float>(std::sin(angle));
      }
    }
    inputs[6].assign(tokens, 0.0f);
    return inputs;
  }

  // The elements of the outputs of the graph, in their order.
  std::vector<size_t> OutputElements() const {
    const size_t width = static_cast<size_t>(shape_.width());
    return {static_cast<size_t>(shape_.image_tokens) * width,
            static_cast<size_t>(shape_.text_tokens) * width};
  }

 private:
  // `count` values of a normal distribution of deviation `deviation`.
  static std::vector<float> Normal(size_t count, float deviation,
                                   uint32_t* state) {
    std::vector<float> values(count);
    for (float& value : values) {
      // Box-Muller, over u1 in (0, 1].
      const double u1 = 1.0 - static_cast<double>(
                                  SingleStreamBlockWeights::NextUniform(state));
      const double u2 =
          static_cast<double>(SingleStreamBlockWeights::NextUniform(state));
      value = deviation * static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                                             std::cos(6.283185307179586 * u2));
    }
    return values;
  }

  LiteRtTensorT& Float(const Dims& dims) {
    auto& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    tensor.SetName("t" + std::to_string(next_tensor_++));
    return tensor;
  }

  LiteRtTensorT& Input(const Dims& dims, const char* name) {
    auto& tensor = Float(dims);
    tensor.SetName(name);
    graph_->Inputs().push_back(&tensor);
    return tensor;
  }

  // The INT32 constant [n] of `values`: one tensor for all its uses.
  LiteRtTensorT& Ints(const Dims& values) {
    if (const auto found = int_constants_.find(values);
        found != int_constants_.end()) {
      return *found->second;
    }
    int_values_.push_back(values);
    const Dims& kept = int_values_.back();
    auto& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32,
                                        {static_cast<int32_t>(kept.size())}));
    tensor.SetName("t" + std::to_string(next_tensor_++));
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(kept.data()),
                              kept.size() * sizeof(int32_t)));
    int_constants_.emplace(values, &tensor);
    return tensor;
  }

  // A FLOAT32 constant of `dims` over `values`, which the graph does not own.
  LiteRtTensorT& FloatConstant(const float* values, size_t count,
                               const Dims& dims) {
    auto& tensor = Float(dims);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(values),
                                   count * sizeof(float)));
    return tensor;
  }

  // The FLOAT32 constant of no dimension of `value`: one tensor for all its
  // uses.
  LiteRtTensorT& Scalar(float value) {
    if (const auto found = scalar_constants_.find(value);
        found != scalar_constants_.end()) {
      return *found->second;
    }
    scalar_values_.push_back(value);
    auto& tensor = FloatConstant(&scalar_values_.back(), 1, {});
    scalar_constants_.emplace(value, &tensor);
    return tensor;
  }

  LiteRtOpT& NewOp(LiteRtOpCode code) {
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(code);
    ops_.push_back(&op);
    return op;
  }

  template <typename Options>
  LiteRtTensorT& Binary(LiteRtOpCode code, LiteRtTensorT& lhs,
                        LiteRtTensorT& rhs, const Dims& dims) {
    auto& output = Float(dims);
    auto& op = NewOp(code);
    tflite::BuiltinOptionsUnion options;
    options.Set(Options{});
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&lhs, op);
    litert::internal::AttachInput(&rhs, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  LiteRtTensorT& Add(LiteRtTensorT& lhs, LiteRtTensorT& rhs, const Dims& dims) {
    return Binary<tflite::AddOptionsT>(kLiteRtOpCodeTflAdd, lhs, rhs, dims);
  }
  LiteRtTensorT& Sub(LiteRtTensorT& lhs, LiteRtTensorT& rhs, const Dims& dims) {
    return Binary<tflite::SubOptionsT>(kLiteRtOpCodeTflSub, lhs, rhs, dims);
  }
  LiteRtTensorT& Mul(LiteRtTensorT& lhs, LiteRtTensorT& rhs, const Dims& dims) {
    return Binary<tflite::MulOptionsT>(kLiteRtOpCodeTflMul, lhs, rhs, dims);
  }

  LiteRtTensorT& Unary(LiteRtOpCode code, LiteRtTensorT& input,
                       const Dims& dims) {
    auto& output = Float(dims);
    auto& op = NewOp(code);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  // MEAN of `input` over `axes`, keep_dims = false.
  LiteRtTensorT& Mean(LiteRtTensorT& input, const Dims& axes,
                      const Dims& dims) {
    auto& output = Float(dims);
    auto& axes_constant = Ints(axes);
    auto& op = NewOp(kLiteRtOpCodeTflMean);
    tflite::ReducerOptionsT reducer_options;
    reducer_options.keep_dims = false;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(reducer_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&axes_constant, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  // RESHAPE of `input` to `dims`.
  LiteRtTensorT& Reshape(LiteRtTensorT& input, const Dims& dims) {
    auto& output = Float(dims);
    auto& shape = Ints(dims);
    auto& op = NewOp(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&shape, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  LiteRtTensorT& Transpose(LiteRtTensorT& input, const Dims& permutation,
                           const Dims& dims) {
    auto& output = Float(dims);
    auto& permutation_constant = Ints(permutation);
    auto& op = NewOp(kLiteRtOpCodeTflTranspose);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&permutation_constant, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  // SLICE of `size` elements of `input` from `begin`.
  LiteRtTensorT& Slice(LiteRtTensorT& input, const Dims& begin,
                       const Dims& size) {
    auto& output = Float(size);
    auto& begin_constant = Ints(begin);
    auto& size_constant = Ints(size);
    auto& op = NewOp(kLiteRtOpCodeTflSlice);
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(&begin_constant, op);
    litert::internal::AttachInput(&size_constant, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  LiteRtTensorT& Concatenation(LiteRtTensorT& first, LiteRtTensorT& second,
                               int32_t axis, const Dims& dims) {
    auto& output = Float(dims);
    auto& op = NewOp(kLiteRtOpCodeTflConcatenation);
    tflite::ConcatenationOptionsT concat_options;
    concat_options.axis = axis;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(concat_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&first, op);
    litert::internal::AttachInput(&second, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  LiteRtTensorT& BatchMatmul(LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                             const Dims& dims) {
    auto& output = Float(dims);
    auto& op = NewOp(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT product_options;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(product_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&lhs, op);
    litert::internal::AttachInput(&rhs, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  LiteRtTensorT& Softmax(LiteRtTensorT& input, const Dims& dims) {
    auto& output = Float(dims);
    auto& op = NewOp(kLiteRtOpCodeTflSoftmax);
    tflite::SoftmaxOptionsT softmax_options;
    softmax_options.beta = 1.0f;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(softmax_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  // QUANTIZE(FLOAT32 -> FLOAT8_E4M3FN, one scale) -> DEQUANTIZE(-> FLOAT32)
  // of `input`, whose values the scale takes up to `range`.
  LiteRtTensorT& QuantizeDequantize(LiteRtTensorT& input, const Dims& dims,
                                    float range) {
    auto& quantized = graph_->EmplaceTensor();
    quantized.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN, dims));
    quantized.SetName("t" + std::to_string(next_tensor_++));
    quantized.SetQarams(
        MakePerTensorQuantization(range / 448.0f, /*zero_point=*/0));
    auto& quantize = NewOp(kLiteRtOpCodeTflQuantize);
    litert::internal::AttachInput(&input, quantize);
    litert::internal::AttachOutput(&quantized, quantize);
    auto& output = Float(dims);
    auto& dequantize = NewOp(kLiteRtOpCodeTflDequantize);
    litert::internal::AttachInput(&quantized, dequantize);
    litert::internal::AttachOutput(&output, dequantize);
    return output;
  }

  // FULLY_CONNECTED of `input` [1, tokens, columns] with the weights of
  // product `index` of `block`, keep_num_dims, no bias.
  LiteRtTensorT& Product(LiteRtTensorT& input, int32_t block, int index) {
    const SingleStreamBlockWeights::Product& product =
        weights_.product(block, index);
    const Dims weight_dims = {product.rows, product.columns};
    const bool fp8 = weights_.kind() == BlockWeightKind::kFp8PerRow ||
                     weights_.kind() == BlockWeightKind::kFp8StaticQdq;
    const bool int4 = weights_.kind() == BlockWeightKind::kInt4Blockwise;
    auto& constant = graph_->EmplaceTensor();
    constant.SetType(MakeRankedTensorType(int4  ? kLiteRtElementTypeInt4
                                          : fp8 ? kLiteRtElementTypeFloat8E4M3FN
                                                : kLiteRtElementTypeFloat16,
                                          weight_dims));
    constant.SetName("t" + std::to_string(next_tensor_++));
    SetWeightsFromUnownedBuffer(
        constant.Weights(),
        litert::BufferRef<uint8_t>(product.bytes.data(), product.bytes.size()));
    LiteRtTensorT* weights = &constant;
    if (weights_.kind() == BlockWeightKind::kFp8PerRow) {
      std::vector<int64_t> zero_points(product.rows, 0);
      constant.SetQarams(MakePerChannelQuantization(
          product.scales, zero_points, /*quantized_dimension=*/0, constant));
    } else if (weights_.kind() == BlockWeightKind::kFp8StaticQdq) {
      constant.SetQarams(MakePerTensorQuantization(product.scales[0], 0));
    } else if (int4) {
      auto& scales = graph_->EmplaceTensor();
      scales.SetType(MakeRankedTensorType(
          kLiteRtElementTypeFloat16,
          {product.rows, product.columns / product.block_size}));
      scales.SetName("t" + std::to_string(next_tensor_++));
      SetWeightsFromUnownedBuffer(
          scales.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(
                  product.block_scales_fp16.data()),
              product.block_scales_fp16.size() * sizeof(uint16_t)));
      constant.SetQarams(
          MakeBlockWiseQuantization(&scales, nullptr, product.block_size));
    } else {
      weights = &Float(weight_dims);
      auto& dequantize = NewOp(kLiteRtOpCodeTflDequantize);
      litert::internal::AttachInput(&constant, dequantize);
      litert::internal::AttachOutput(weights, dequantize);
    }
    auto& output = Float({1, shape_.tokens(), product.rows});
    auto& op = NewOp(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(&input, op);
    litert::internal::AttachInput(weights, op);
    litert::internal::AttachOutput(&output, op);
    return output;
  }

  // The layer norm of `x` [1, n, width] over its width in scale-and-shift
  // form, then `one_plus_scale * norm + shift`.
  LiteRtTensorT& NormAndModulate(LiteRtTensorT& x, int32_t n,
                                 LiteRtTensorT& one_plus_scale,
                                 LiteRtTensorT& shift) {
    const Dims full = {1, n, shape_.width()};
    const Dims column = {1, n, 1};
    auto& mean = Mean(x, {0, 2}, {n});
    auto& mean_column = Reshape(mean, column);
    auto& centered = Sub(x, mean_column, full);
    auto& squares = Mul(centered, centered, full);
    auto& variance = Mean(squares, {0, 2}, {n});
    auto& sum = Add(variance, Scalar(1e-6f), {n});
    auto& r = Unary(kLiteRtOpCodeTflRsqrt, sum, {n});
    auto& r_mean = Mul(r, mean, {n});
    auto& offset = Sub(Scalar(0.0f), r_mean, {n});
    auto& r_column = Reshape(r, column);
    auto& scaled = Mul(x, r_column, full);
    auto& offset_column = Reshape(offset, column);
    auto& normed = Add(scaled, offset_column, full);
    auto& modulated = Mul(one_plus_scale, normed, full);
    return Add(modulated, shift, full);
  }

  // The RMS norm of `x` [1, tokens, heads, head_depth] over the head depth,
  // times the constant `weight` [1, 1, 1, head_depth].
  LiteRtTensorT& RmsNorm(LiteRtTensorT& x, const std::vector<float>& weight) {
    const int32_t tokens = shape_.tokens();
    const Dims full = {1, tokens, shape_.heads, shape_.head_depth};
    auto& squares = Mul(x, x, full);
    auto& mean = Mean(squares, {3}, {1, tokens, shape_.heads});
    auto& sum = Add(mean, Scalar(1e-6f), {1, tokens, shape_.heads});
    auto& sum_column = Reshape(sum, {1, tokens, shape_.heads, 1});
    auto& r =
        Unary(kLiteRtOpCodeTflRsqrt, sum_column, {1, tokens, shape_.heads, 1});
    auto& normed = Mul(x, r, full);
    auto& weight_constant = FloatConstant(weight.data(), weight.size(),
                                          {1, 1, 1, shape_.head_depth});
    return Mul(normed, weight_constant, full);
  }

  // The rotation of the pairs of `x` [1, tokens, heads, head_depth] by the
  // angles of the tables: x * cosines + (-x_odd, x_even) * sines.
  LiteRtTensorT& Rotate(LiteRtTensorT& x) {
    const int32_t tokens = shape_.tokens();
    const int32_t rows = tokens * shape_.heads;
    const int32_t pairs = shape_.head_depth / 2;
    const Dims full = {1, tokens, shape_.heads, shape_.head_depth};
    const Dims half = {rows, pairs, 1};
    auto& by_cosine = Mul(x, *cosines_, full);
    auto& paired = Reshape(x, {rows, pairs, 2});
    auto& odd = Slice(paired, {0, 0, 1}, half);
    auto& negated = Mul(odd, Scalar(-1.0f), half);
    auto& even = Slice(paired, {0, 0, 0}, half);
    auto& turned = Concatenation(negated, even, /*axis=*/2, {rows, pairs, 2});
    auto& turned_full = Reshape(turned, full);
    auto& by_sine = Mul(turned_full, *sines_, full);
    return Add(by_cosine, by_sine, full);
  }

  // The ops of a block behind the two norms: `*text` and `*image` are the
  // streams the block reads, and its results on return.
  void AddBlockBody(int32_t block, LiteRtTensorT& text_normed,
                    LiteRtTensorT& image_normed, LiteRtTensorT** text,
                    LiteRtTensorT** image) {
    using Weights = SingleStreamBlockWeights;
    const bool qdq = weights_.kind() == BlockWeightKind::kFp8StaticQdq;
    const int32_t tokens = shape_.tokens();
    const int32_t heads = shape_.heads;
    const int32_t depth = shape_.head_depth;
    const int32_t width = shape_.width();
    const Dims stream = {1, tokens, width};
    const Dims by_head = {1, tokens, heads, depth};

    LiteRtTensorT* x =
        &Concatenation(text_normed, image_normed, /*axis=*/1, stream);
    if (qdq) {
      x = &QuantizeDequantize(*x, stream, /*range=*/8.0f);
    }
    auto& q = Reshape(Product(*x, block, Weights::kQuery), by_head);
    auto& k = Reshape(Product(*x, block, Weights::kKey), by_head);
    auto& v = Reshape(Product(*x, block, Weights::kValue), by_head);
    auto& q_normed = RmsNorm(q, weights_.norm_weight(block, 0));
    auto& k_normed = RmsNorm(k, weights_.norm_weight(block, 1));
    auto& q_rotated = Rotate(q_normed);
    auto& k_rotated = Rotate(k_normed);

    const float scale = std::pow(static_cast<float>(depth), -0.25f);
    auto& v_heads = Transpose(v, {0, 2, 1, 3}, {1, heads, tokens, depth});
    auto& q_scaled = Mul(q_rotated, Scalar(scale), by_head);
    auto& q_heads =
        Transpose(q_scaled, {0, 2, 1, 3}, {1, heads, tokens, depth});
    auto& k_scaled = Mul(k_rotated, Scalar(scale), by_head);
    auto& k_heads =
        Transpose(k_scaled, {0, 2, 3, 1}, {1, heads, depth, tokens});
    auto& q_rows = Reshape(q_heads, {heads, tokens, depth});
    auto& k_columns = Reshape(k_heads, {heads, depth, tokens});
    auto& scores = BatchMatmul(q_rows, k_columns, {heads, tokens, tokens});
    auto& masked = Add(scores, *mask_, {1, heads, tokens, tokens});
    auto& weights = Softmax(masked, {1, heads, tokens, tokens});
    auto& weight_rows = Reshape(weights, {heads, tokens, tokens});
    auto& v_rows = Reshape(v_heads, {heads, tokens, depth});
    auto& mixed = BatchMatmul(weight_rows, v_rows, {heads, tokens, depth});
    auto& mixed_heads = Reshape(mixed, {1, heads, tokens, depth});
    auto& mixed_tokens = Transpose(mixed_heads, {0, 2, 1, 3}, by_head);
    LiteRtTensorT* attention = &Reshape(mixed_tokens, stream);
    if (qdq) {
      attention = &QuantizeDequantize(*attention, stream, /*range=*/8.0f);
    }
    auto& attention_out = Product(*attention, block, Weights::kAttentionOut);

    const Dims hidden = {1, tokens, 3 * width};
    auto& mlp_in = Product(*x, block, Weights::kMlpIn);
    auto& gate_in = Slice(mlp_in, {0, 0, 0}, hidden);
    auto& gate = Unary(kLiteRtOpCodeTflLogistic, gate_in, hidden);
    auto& gated = Mul(gate_in, gate, hidden);
    auto& linear = Slice(mlp_in, {0, 0, 3 * width}, hidden);
    LiteRtTensorT* mlp_hidden = &Mul(gated, linear, hidden);
    if (qdq) {
      mlp_hidden = &QuantizeDequantize(*mlp_hidden, hidden, /*range=*/16.0f);
    }
    auto& mlp_out = Product(*mlp_hidden, block, Weights::kMlpOut);

    auto& update = Add(attention_out, mlp_out, stream);
    const Dims text_dims = {1, shape_.text_tokens, width};
    const Dims image_dims = {1, shape_.image_tokens, width};
    auto& text_update = Slice(update, {0, 0, 0}, text_dims);
    auto& image_update = Slice(update, {0, shape_.text_tokens, 0}, image_dims);
    auto& text_gated = Mul(*text_gate_, text_update, text_dims);
    *text = &Add(**text, text_gated, text_dims);
    auto& image_gated = Mul(*image_gate_, image_update, image_dims);
    *image = &Add(**image, image_gated, image_dims);
  }

  SingleStreamBlockShape shape_;
  const SingleStreamBlockWeights& weights_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
  int next_tensor_ = 0;
  // The values of the shared constants, at addresses that do not move.
  std::deque<Dims> int_values_;
  std::deque<float> scalar_values_;
  std::map<Dims, LiteRtTensorT*> int_constants_;
  std::map<float, LiteRtTensorT*> scalar_constants_;
  LiteRtTensorT* cosines_ = nullptr;
  LiteRtTensorT* sines_ = nullptr;
  LiteRtTensorT* mask_ = nullptr;
  LiteRtTensorT* image_shift_ = nullptr;
  LiteRtTensorT* text_shift_ = nullptr;
  LiteRtTensorT* image_gate_ = nullptr;
  LiteRtTensorT* text_gate_ = nullptr;
  LiteRtTensorT* image_scale_plus_one_ = nullptr;
  LiteRtTensorT* text_scale_plus_one_ = nullptr;
};

// A graph of MAXIMUM(x [1, 1, width, channels], floor) -> LOG, as a vocoder
// writes log-magnitude clamping. `floor` is a scalar FLOAT32 constant (default
// 1e-5).
class ClampedLogGraph {
 public:
  ClampedLogGraph(int32_t width, int32_t channels, float floor = 1e-5f)
      : width_(width), channels_(channels), floor_(floor) {
    graph_ = &model_.EmplaceSubgraph();
    const std::vector<int32_t> dims = {1, 1, width, channels};

    auto& input = graph_->EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    input.SetName("input");
    graph_->Inputs().push_back(&input);

    auto& floor_const = graph_->EmplaceTensor();
    floor_const.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
    floor_const.SetName("floor");
    SetWeightsFromUnownedBuffer(
        floor_const.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&floor_),
                                   sizeof(floor_)));

    auto& clamped = graph_->EmplaceTensor();
    clamped.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    clamped.SetName("clamped");

    auto& max_op = graph_->EmplaceOp();
    max_op.SetOpCode(kLiteRtOpCodeTflMaximum);
    litert::internal::AttachInput(&input, max_op);
    litert::internal::AttachInput(&floor_const, max_op);
    litert::internal::AttachOutput(&clamped, max_op);
    ops_.push_back(&max_op);

    auto& output = graph_->EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    output.SetName("output");
    graph_->Outputs().push_back(&output);

    auto& log_op = graph_->EmplaceOp();
    log_op.SetOpCode(kLiteRtOpCodeTflLog);
    litert::internal::AttachInput(&clamped, log_op);
    litert::internal::AttachOutput(&output, log_op);
    ops_.push_back(&log_op);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  size_t Elements() const {
    return static_cast<size_t>(width_) * static_cast<size_t>(channels_);
  }

  std::vector<float> Reference(const std::vector<float>& input) const {
    std::vector<float> out(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
      out[i] = std::log(std::max(input[i], floor_));
    }
    return out;
  }

 private:
  int32_t width_;
  int32_t channels_;
  float floor_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// Options for DecoderAttentionGraph.
struct DecoderAttentionOptions {
  // Stop after the runtime-weight FULLY_CONNECTED so tests can check the score
  // product directly without softmax saturation.
  bool scores_only = false;
  // Attach a FLOAT32 bias [tokens] to the runtime-weight FULLY_CONNECTED.
  bool with_bias = false;
  // Attach a fused activation to the runtime-weight FULLY_CONNECTED.
  tflite::ActivationFunctionType fused_activation =
      tflite::ActivationFunctionType_NONE;
  // Explicit score scale for the MUL before SOFTMAX; <= 0 uses 1 / sqrt(depth).
  float scale = 0.0f;
};

// The mid-block attention sequence of an image decoder:
//   scores = FULLY_CONNECTED(q [1, 1, S, D], k [S, D])   (runtime rank-2 k)
//   scaled = MUL(scores, scale)
//   probs  = SOFTMAX(scaled)
//   probs2 = RESHAPE(probs, [S, S])
//   out    = BATCH_MATMUL(probs2, v [S, D])
// Inputs: q [1, 1, S, D], k [S, D], and (unless scores_only) v [S, D], all
// FLOAT32. Output: [1, 1, S, S] (scores_only) or [S, D] FLOAT32.
class DecoderAttentionGraph {
 public:
  DecoderAttentionGraph(int32_t tokens, int32_t depth,
                        const DecoderAttentionOptions& options = {})
      : tokens_(tokens),
        depth_(depth),
        options_(options),
        scale_(options.scale > 0.0f
                   ? options.scale
                   : 1.0f / std::sqrt(static_cast<float>(depth))),
        probs_shape_{tokens, tokens},
        bias_(tokens) {
    for (int32_t i = 0; i < tokens; ++i) {
      bias_[i] = 0.0625f * static_cast<float>((i % 13) - 6);
    }

    graph_ = &model_.EmplaceSubgraph();
    auto& q = graph_->EmplaceTensor();
    q.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, tokens, depth}));
    q.SetName("q");
    graph_->Inputs().push_back(&q);

    auto& k = graph_->EmplaceTensor();
    k.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {tokens, depth}));
    k.SetName("k");
    graph_->Inputs().push_back(&k);

    LiteRtTensorT* v = nullptr;
    if (!options_.scores_only) {
      auto& v_tensor = graph_->EmplaceTensor();
      v_tensor.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {tokens, depth}));
      v_tensor.SetName("v");
      graph_->Inputs().push_back(&v_tensor);
      v = &v_tensor;
    }

    auto& scores = graph_->EmplaceTensor();
    scores.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, 1, tokens, tokens}));
    scores.SetName("scores");

    auto& fc = graph_->EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    fc_options.fused_activation_function = options_.fused_activation;
    tflite::BuiltinOptionsUnion fc_union;
    fc_union.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(fc_union));
    litert::internal::AttachInput(&q, fc);
    litert::internal::AttachInput(&k, fc);
    if (options_.with_bias) {
      auto& bias = graph_->EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {tokens}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&scores, fc);
    ops_.push_back(&fc);

    if (options_.scores_only) {
      graph_->Outputs().push_back(&scores);
      return;
    }

    auto& scale_const = graph_->EmplaceTensor();
    scale_const.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
    scale_const.SetName("scale");
    SetWeightsFromUnownedBuffer(
        scale_const.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&scale_),
                                   sizeof(scale_)));

    auto& scaled = graph_->EmplaceTensor();
    scaled.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, 1, tokens, tokens}));
    scaled.SetName("scaled");
    auto& mul = graph_->EmplaceOp();
    mul.SetOpCode(kLiteRtOpCodeTflMul);
    tflite::MulOptionsT mul_options;
    tflite::BuiltinOptionsUnion mul_union;
    mul_union.Set(std::move(mul_options));
    litert::internal::SetTflOptions(mul, std::move(mul_union));
    litert::internal::AttachInput(&scores, mul);
    litert::internal::AttachInput(&scale_const, mul);
    litert::internal::AttachOutput(&scaled, mul);
    ops_.push_back(&mul);

    auto& probs = graph_->EmplaceTensor();
    probs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, 1, tokens, tokens}));
    probs.SetName("probs");
    auto& softmax = graph_->EmplaceOp();
    softmax.SetOpCode(kLiteRtOpCodeTflSoftmax);
    tflite::SoftmaxOptionsT sm_options;
    sm_options.beta = 1.0f;
    tflite::BuiltinOptionsUnion sm_union;
    sm_union.Set(std::move(sm_options));
    litert::internal::SetTflOptions(softmax, std::move(sm_union));
    litert::internal::AttachInput(&scaled, softmax);
    litert::internal::AttachOutput(&probs, softmax);
    ops_.push_back(&softmax);

    auto& shape_const = graph_->EmplaceTensor();
    shape_const.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {2}));
    shape_const.SetName("probs_shape");
    SetWeightsFromUnownedBuffer(
        shape_const.Weights(),
        litert::BufferRef<uint8_t>(
            reinterpret_cast<const uint8_t*>(probs_shape_.data()),
            probs_shape_.size() * sizeof(int32_t)));
    auto& probs_2d = graph_->EmplaceTensor();
    probs_2d.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {tokens, tokens}));
    probs_2d.SetName("probs_2d");
    auto& reshape = graph_->EmplaceOp();
    reshape.SetOpCode(kLiteRtOpCodeTflReshape);
    litert::internal::AttachInput(&probs, reshape);
    litert::internal::AttachInput(&shape_const, reshape);
    litert::internal::AttachOutput(&probs_2d, reshape);
    ops_.push_back(&reshape);

    auto& out = graph_->EmplaceTensor();
    out.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {tokens, depth}));
    out.SetName("output");
    graph_->Outputs().push_back(&out);
    auto& bmm = graph_->EmplaceOp();
    bmm.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT bmm_options;
    tflite::BuiltinOptionsUnion bmm_union;
    bmm_union.Set(std::move(bmm_options));
    litert::internal::SetTflOptions(bmm, std::move(bmm_union));
    litert::internal::AttachInput(&probs_2d, bmm);
    litert::internal::AttachInput(v, bmm);
    litert::internal::AttachOutput(&out, bmm);
    ops_.push_back(&bmm);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  size_t OutputElements() const {
    return options_.scores_only
               ? static_cast<size_t>(tokens_) * static_cast<size_t>(tokens_)
               : static_cast<size_t>(tokens_) * static_cast<size_t>(depth_);
  }

  std::vector<float> Reference(const std::vector<float>& q,
                               const std::vector<float>& k,
                               const std::vector<float>& v = {}) const {
    std::vector<double> scores(static_cast<size_t>(tokens_) * tokens_, 0.0);
    for (int32_t i = 0; i < tokens_; ++i) {
      const float* q_row = q.data() + static_cast<size_t>(i) * depth_;
      for (int32_t j = 0; j < tokens_; ++j) {
        const float* k_row = k.data() + static_cast<size_t>(j) * depth_;
        double acc = options_.with_bias ? static_cast<double>(bias_[j]) : 0.0;
        for (int32_t d = 0; d < depth_; ++d) {
          acc += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
        }
        if (options_.fused_activation == tflite::ActivationFunctionType_RELU) {
          acc = std::max(0.0, acc);
        }
        scores[static_cast<size_t>(i) * tokens_ + j] = acc;
      }
    }
    if (options_.scores_only) {
      std::vector<float> out(scores.size());
      for (size_t i = 0; i < scores.size(); ++i) {
        out[i] = static_cast<float>(scores[i]);
      }
      return out;
    }
    std::vector<double> probs(scores.size(), 0.0);
    for (int32_t i = 0; i < tokens_; ++i) {
      const size_t row = static_cast<size_t>(i) * tokens_;
      double max_val = scores[row] * static_cast<double>(scale_);
      for (int32_t j = 1; j < tokens_; ++j) {
        max_val =
            std::max(max_val, scores[row + j] * static_cast<double>(scale_));
      }
      double sum = 0.0;
      for (int32_t j = 0; j < tokens_; ++j) {
        const double e =
            std::exp(scores[row + j] * static_cast<double>(scale_) - max_val);
        probs[row + j] = e;
        sum += e;
      }
      for (int32_t j = 0; j < tokens_; ++j) {
        probs[row + j] /= sum;
      }
    }
    std::vector<float> out(static_cast<size_t>(tokens_) * depth_, 0.0f);
    for (int32_t i = 0; i < tokens_; ++i) {
      const size_t p_row = static_cast<size_t>(i) * tokens_;
      for (int32_t d = 0; d < depth_; ++d) {
        double acc = 0.0;
        for (int32_t j = 0; j < tokens_; ++j) {
          acc += probs[p_row + j] *
                 static_cast<double>(v[static_cast<size_t>(j) * depth_ + d]);
        }
        out[static_cast<size_t>(i) * depth_ + d] = static_cast<float>(acc);
      }
    }
    return out;
  }

 private:
  int32_t tokens_;
  int32_t depth_;
  DecoderAttentionOptions options_;
  float scale_;
  std::array<int32_t, 2> probs_shape_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// Options for MaskedAttentionGraph (P1 BMM -> [ADD mask] -> SOFTMAX ->
// [RESHAPE] -> P2 BMM).
struct MaskedAttentionOptions {
  enum class MaskMode { kNone, kRuntime, kConstant };
  MaskMode mask_mode = MaskMode::kRuntime;
  // Constant mask values [tokens] used when mask_mode == kConstant.
  std::vector<float> constant_mask;
  // Expose softmax output as an extra subgraph output (negative test: HS must
  // reject a chain with a subgraph output or extra consumer on the path).
  bool expose_softmax_output = false;
  // Add a second consumer to P1's score output (negative test).
  bool extra_scores_consumer = false;
};

// Attention graph matching transformer score/mask/softmax topology:
//   scores = BATCH_MATMUL(q [H, S, D], k_t [H, D, S]) -> [H, S, S]
//   [ADD(scores, mask [1, 1, 1, S]) -> [1, H, S, S]]
//   probs  = SOFTMAX(scores)
//   [RESHAPE(probs -> [H, S, S])]
//   out    = BATCH_MATMUL(probs, v [H, S, D]) -> [H, S, D]
class MaskedAttentionGraph {
 public:
  MaskedAttentionGraph(int32_t heads, int32_t tokens, int32_t depth,
                       const MaskedAttentionOptions& options = {})
      : heads_(heads),
        tokens_(tokens),
        depth_(depth),
        options_(options),
        probs_3d_shape_{heads, tokens, tokens},
        const_mask_(options.constant_mask) {
    if (options_.mask_mode == MaskedAttentionOptions::MaskMode::kConstant &&
        const_mask_.empty()) {
      const_mask_.assign(tokens_, 0.0f);
      for (int32_t j = tokens_ / 2; j < tokens_; ++j) {
        const_mask_[j] = -1e9f;
      }
    }

    graph_ = &model_.EmplaceSubgraph();
    auto& q = graph_->EmplaceTensor();
    q.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {heads, tokens, depth}));
    q.SetName("q");
    graph_->Inputs().push_back(&q);

    auto& k_t = graph_->EmplaceTensor();
    k_t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {heads, depth, tokens}));
    k_t.SetName("k_t");
    graph_->Inputs().push_back(&k_t);

    auto& v = graph_->EmplaceTensor();
    v.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                   {heads, tokens, depth}));
    v.SetName("v");
    graph_->Inputs().push_back(&v);

    LiteRtTensorT* mask = nullptr;
    if (options_.mask_mode == MaskedAttentionOptions::MaskMode::kRuntime) {
      auto& m = graph_->EmplaceTensor();
      m.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 1, tokens}));
      m.SetName("mask");
      graph_->Inputs().push_back(&m);
      mask = &m;
    } else if (options_.mask_mode ==
               MaskedAttentionOptions::MaskMode::kConstant) {
      auto& m = graph_->EmplaceTensor();
      m.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 1, 1, tokens}));
      m.SetName("const_mask");
      SetWeightsFromUnownedBuffer(
          m.Weights(), litert::BufferRef<uint8_t>(
                           reinterpret_cast<const uint8_t*>(const_mask_.data()),
                           const_mask_.size() * sizeof(float)));
      mask = &m;
    }

    auto& scores = graph_->EmplaceTensor();
    scores.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {heads, tokens, tokens}));
    scores.SetName("scores");
    auto& p1 = graph_->EmplaceOp();
    p1.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT bmm1_opts;
    tflite::BuiltinOptionsUnion bmm1_union;
    bmm1_union.Set(std::move(bmm1_opts));
    litert::internal::SetTflOptions(p1, std::move(bmm1_union));
    litert::internal::AttachInput(&q, p1);
    litert::internal::AttachInput(&k_t, p1);
    litert::internal::AttachOutput(&scores, p1);
    ops_.push_back(&p1);

    LiteRtTensorT* extra_out = nullptr;
    if (options_.extra_scores_consumer) {
      auto& extra = graph_->EmplaceTensor();
      extra.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                         {heads, tokens, tokens}));
      extra.SetName("extra_scores");
      auto& add_zero = graph_->EmplaceOp();
      add_zero.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::AddOptionsT add_opts;
      tflite::BuiltinOptionsUnion add_union;
      add_union.Set(std::move(add_opts));
      litert::internal::SetTflOptions(add_zero, std::move(add_union));
      auto& z = graph_->EmplaceTensor();
      z.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {}));
      z.SetName("zero");
      SetWeightsFromUnownedBuffer(
          z.Weights(),
          litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(&zero_),
                                     sizeof(zero_)));
      litert::internal::AttachInput(&scores, add_zero);
      litert::internal::AttachInput(&z, add_zero);
      litert::internal::AttachOutput(&extra, add_zero);
      ops_.push_back(&add_zero);
      extra_out = &extra;
    }

    LiteRtTensorT* sm_in = &scores;
    const bool has_mask = mask != nullptr;
    if (has_mask) {
      auto& masked = graph_->EmplaceTensor();
      masked.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                          {1, heads, tokens, tokens}));
      masked.SetName("masked");
      auto& add = graph_->EmplaceOp();
      add.SetOpCode(kLiteRtOpCodeTflAdd);
      tflite::AddOptionsT add_opts;
      tflite::BuiltinOptionsUnion add_union;
      add_union.Set(std::move(add_opts));
      litert::internal::SetTflOptions(add, std::move(add_union));
      litert::internal::AttachInput(&scores, add);
      litert::internal::AttachInput(mask, add);
      litert::internal::AttachOutput(&masked, add);
      ops_.push_back(&add);
      sm_in = &masked;
    }

    auto& probs = graph_->EmplaceTensor();
    if (has_mask) {
      probs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                         {1, heads, tokens, tokens}));
    } else {
      probs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                         {heads, tokens, tokens}));
    }
    probs.SetName("probs");
    auto& softmax = graph_->EmplaceOp();
    softmax.SetOpCode(kLiteRtOpCodeTflSoftmax);
    tflite::SoftmaxOptionsT sm_opts;
    sm_opts.beta = 1.0f;
    tflite::BuiltinOptionsUnion sm_union;
    sm_union.Set(std::move(sm_opts));
    litert::internal::SetTflOptions(softmax, std::move(sm_union));
    litert::internal::AttachInput(sm_in, softmax);
    litert::internal::AttachOutput(&probs, softmax);
    ops_.push_back(&softmax);

    LiteRtTensorT* p2_lhs = &probs;
    if (has_mask) {
      auto& shape_const = graph_->EmplaceTensor();
      shape_const.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {3}));
      shape_const.SetName("probs_3d_shape");
      SetWeightsFromUnownedBuffer(
          shape_const.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(probs_3d_shape_.data()),
              probs_3d_shape_.size() * sizeof(int32_t)));
      auto& probs_3d = graph_->EmplaceTensor();
      probs_3d.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                            {heads, tokens, tokens}));
      probs_3d.SetName("probs_3d");
      auto& reshape = graph_->EmplaceOp();
      reshape.SetOpCode(kLiteRtOpCodeTflReshape);
      litert::internal::AttachInput(&probs, reshape);
      litert::internal::AttachInput(&shape_const, reshape);
      litert::internal::AttachOutput(&probs_3d, reshape);
      ops_.push_back(&reshape);
      p2_lhs = &probs_3d;
    }

    auto& out = graph_->EmplaceTensor();
    out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                     {heads, tokens, depth}));
    out.SetName("output");
    graph_->Outputs().push_back(&out);
    if (options_.expose_softmax_output) {
      graph_->Outputs().push_back(&probs);
    }
    if (extra_out != nullptr) {
      graph_->Outputs().push_back(extra_out);
    }

    auto& p2 = graph_->EmplaceOp();
    p2.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
    tflite::BatchMatMulOptionsT bmm2_opts;
    tflite::BuiltinOptionsUnion bmm2_union;
    bmm2_union.Set(std::move(bmm2_opts));
    litert::internal::SetTflOptions(p2, std::move(bmm2_union));
    litert::internal::AttachInput(p2_lhs, p2);
    litert::internal::AttachInput(&v, p2);
    litert::internal::AttachOutput(&out, p2);
    ops_.push_back(&p2);
  }

  bool AllOpsSupported() {
    for (LiteRtOpT* op : ops_) {
      if (!litert::nvidia::IsTensorRtOpSupported(
              litert::compiler::Op(LrtGetCompilerContext(), op))) {
        return false;
      }
    }
    return true;
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

  size_t OutputElements() const {
    return static_cast<size_t>(heads_) * static_cast<size_t>(tokens_) *
           static_cast<size_t>(depth_);
  }

  std::vector<float> Reference(
      const std::vector<float>& q, const std::vector<float>& k_t,
      const std::vector<float>& v,
      const std::vector<float>& runtime_mask = {}) const {
    const std::vector<float>* mask_ptr = nullptr;
    if (options_.mask_mode == MaskedAttentionOptions::MaskMode::kRuntime) {
      mask_ptr = &runtime_mask;
    } else if (options_.mask_mode ==
               MaskedAttentionOptions::MaskMode::kConstant) {
      mask_ptr = &const_mask_;
    }
    std::vector<float> out(OutputElements(), 0.0f);
    std::vector<double> row_scores(tokens_, 0.0);
    std::vector<double> row_probs(tokens_, 0.0);
    for (int32_t h = 0; h < heads_; ++h) {
      const size_t q_head = static_cast<size_t>(h) * tokens_ * depth_;
      const size_t k_head = static_cast<size_t>(h) * depth_ * tokens_;
      const size_t v_head = static_cast<size_t>(h) * tokens_ * depth_;
      for (int32_t i = 0; i < tokens_; ++i) {
        double max_val = -std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < tokens_; ++j) {
          double acc = 0.0;
          for (int32_t d = 0; d < depth_; ++d) {
            acc += static_cast<double>(q[q_head + i * depth_ + d]) *
                   static_cast<double>(k_t[k_head + d * tokens_ + j]);
          }
          if (mask_ptr != nullptr) {
            acc += static_cast<double>((*mask_ptr)[j]);
          }
          row_scores[j] = acc;
          max_val = std::max(max_val, acc);
        }
        double sum = 0.0;
        for (int32_t j = 0; j < tokens_; ++j) {
          const double e = std::exp(row_scores[j] - max_val);
          row_probs[j] = e;
          sum += e;
        }
        for (int32_t j = 0; j < tokens_; ++j) {
          row_probs[j] /= sum;
        }
        for (int32_t d = 0; d < depth_; ++d) {
          double acc = 0.0;
          for (int32_t j = 0; j < tokens_; ++j) {
            acc +=
                row_probs[j] * static_cast<double>(v[v_head + j * depth_ + d]);
          }
          out[q_head + i * depth_ + d] = static_cast<float>(acc);
        }
      }
    }
    return out;
  }

 private:
  int32_t heads_;
  int32_t tokens_;
  int32_t depth_;
  MaskedAttentionOptions options_;
  std::array<int32_t, 3> probs_3d_shape_;
  std::vector<float> const_mask_;
  float zero_ = 0.0f;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  std::vector<LiteRtOpT*> ops_;
};

// Two private static FP8 QUANTIZE -> DEQUANTIZE -> direct FP8 FULLY_CONNECTED
// chains in one subgraph: one wide (wide_rows > cols) and one narrow
// (narrow_rows <= cols). When `share_source_input` is true, both private Q/DQ
// pairs read the same input tensor (so input_fc_consumers == 2 for both).
class WideAndNarrowFp8QdqGraph {
 public:
  WideAndNarrowFp8QdqGraph(int32_t tokens, int32_t wide_rows,
                           int32_t narrow_rows, int32_t columns,
                           bool share_source_input = false,
                           float act_scale = 0.25f)
      : wide_weights_(static_cast<size_t>(wide_rows) * columns),
        narrow_weights_(static_cast<size_t>(narrow_rows) * columns) {
    auto fill_fp8 = [](std::vector<uint8_t>& buf, uint8_t seed) {
      for (size_t i = 0; i < buf.size(); ++i) {
        uint8_t b = static_cast<uint8_t>((i * 29 + seed) & 0xFFu);
        if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
        buf[i] = b;
      }
    };
    fill_fp8(wide_weights_, 7);
    fill_fp8(narrow_weights_, 19);

    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& in_a = graph.EmplaceTensor();
    in_a.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    in_a.SetName("in_a");
    graph.Inputs().push_back(&in_a);

    LiteRtTensorT* in_b_ptr = &in_a;
    if (!share_source_input) {
      auto& in_b = graph.EmplaceTensor();
      in_b.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {1, tokens, columns}));
      in_b.SetName("in_b");
      graph.Inputs().push_back(&in_b);
      in_b_ptr = &in_b;
    }

    auto add_chain = [&](LiteRtTensorT& src, int32_t rows,
                         const std::vector<uint8_t>& w_bytes,
                         const std::string& tag) {
      auto& q_act = graph.EmplaceTensor();
      q_act.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN,
                                         {1, tokens, columns}));
      q_act.SetName("q_" + tag);
      q_act.SetQarams(MakePerTensorQuantization(act_scale, /*zero_point=*/0));
      auto& q_op = graph.EmplaceOp();
      q_op.SetOpCode(kLiteRtOpCodeTflQuantize);
      litert::internal::AttachInput(&src, q_op);
      litert::internal::AttachOutput(&q_act, q_op);

      auto& dq_act = graph.EmplaceTensor();
      dq_act.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                          {1, tokens, columns}));
      dq_act.SetName("dq_" + tag);
      auto& dq_op = graph.EmplaceOp();
      dq_op.SetOpCode(kLiteRtOpCodeTflDequantize);
      litert::internal::AttachInput(&q_act, dq_op);
      litert::internal::AttachOutput(&dq_act, dq_op);

      auto& weights = graph.EmplaceTensor();
      weights.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat8E4M3FN,
                                           {rows, columns}));
      weights.SetName("w_" + tag);
      SetWeightsFromUnownedBuffer(
          weights.Weights(),
          litert::BufferRef<uint8_t>(w_bytes.data(), w_bytes.size()));
      weights.SetQarams(MakePerTensorQuantization(0.001f, /*zero_point=*/0));

      auto& out = graph.EmplaceTensor();
      out.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
      out.SetName("out_" + tag);
      graph.Outputs().push_back(&out);

      auto& fc = graph.EmplaceOp();
      fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(options));
      litert::internal::AttachInput(&dq_act, fc);
      litert::internal::AttachInput(&weights, fc);
      litert::internal::AttachOutput(&out, fc);
    };

    add_chain(in_a, wide_rows, wide_weights_, "wide");
    add_chain(*in_b_ptr, narrow_rows, narrow_weights_, "narrow");
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  std::vector<uint8_t> wide_weights_;
  std::vector<uint8_t> narrow_weights_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
};

// A 2-conv NHWC graph exercising frames-as-batch re-indexing along axis 0
// vs channel-axis slicing/concatenation with batch > 1.
class FramesAsBatchConvGraph {
 public:
  enum class Mode {
    kSliceAndConcatAxis0,
    kSliceOnlyAxis0,
    kConcatOnlyAxis0,
    kChannelSliceAndConcat,
  };

  FramesAsBatchConvGraph(int32_t batch, int32_t size, int32_t channels,
                         Mode mode)
      : filter1_(static_cast<size_t>(channels) * 9 * channels),
        bias1_(channels),
        filter2_(static_cast<size_t>(channels) * 9 * channels),
        bias2_(channels) {
    for (size_t i = 0; i < filter1_.size(); ++i) {
      filter1_[i] = 0.01f * static_cast<float>(static_cast<int>(i % 23) - 11);
      filter2_[i] =
          0.01f * static_cast<float>(static_cast<int>((i * 5 + 3) % 23) - 11);
    }
    graph_ = &model_.EmplaceSubgraph();
    auto& input = Float({batch, size, size, channels}, "input");
    graph_->Inputs().push_back(&input);

    auto& h1 = Float({batch, size, size, channels}, "conv1_out");
    AddConv(input, filter1_, bias1_, channels, h1, "1");

    LiteRtTensorT* mid = nullptr;
    int32_t out_batch = batch;
    if (mode == Mode::kSliceAndConcatAxis0) {
      b0_ = {0, 0, 0, 0};
      s0_ = {batch - 1, size, size, channels};
      b1_ = {batch - 1, 0, 0, 0};
      s1_ = {1, size, size, channels};
      auto& p0 = Float({batch - 1, size, size, channels}, "slice0");
      auto& p1 = Float({1, size, size, channels}, "slice1");
      AddSlice(h1, b0_, s0_, p0, "0");
      AddSlice(h1, b1_, s1_, p1, "1");
      auto& merged = Float({batch, size, size, channels}, "concat_axis0");
      AddConcat({&p1, &p0}, /*axis=*/0, merged);
      mid = &merged;
    } else if (mode == Mode::kSliceOnlyAxis0) {
      b0_ = {0, 0, 0, 0};
      s0_ = {1, size, size, channels};
      auto& p0 = Float({1, size, size, channels}, "slice_axis0");
      AddSlice(h1, b0_, s0_, p0, "0");
      mid = &p0;
      out_batch = 1;
    } else if (mode == Mode::kConcatOnlyAxis0) {
      auto& merged = Float({batch * 2, size, size, channels}, "concat_axis0");
      AddConcat({&h1, &h1}, /*axis=*/0, merged);
      mid = &merged;
      out_batch = batch * 2;
    } else {
      const int32_t half = channels / 2;
      b0_ = {0, 0, 0, 0};
      s0_ = {batch, size, size, half};
      b1_ = {0, 0, 0, half};
      s1_ = {batch, size, size, half};
      auto& p0 = Float({batch, size, size, half}, "slice_c0");
      auto& p1 = Float({batch, size, size, half}, "slice_c1");
      AddSlice(h1, b0_, s0_, p0, "c0");
      AddSlice(h1, b1_, s1_, p1, "c1");
      auto& merged = Float({batch, size, size, channels}, "concat_axis3");
      AddConcat({&p1, &p0}, /*axis=*/3, merged);
      mid = &merged;
    }

    auto& output = Float({out_batch, size, size, channels}, "output");
    AddConv(*mid, filter2_, bias2_, channels, output, "2");
    graph_->Outputs().push_back(&output);
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  LiteRtTensorT& Float(const std::vector<int32_t>& dims, const char* name) {
    auto& t = graph_->EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
    t.SetName(name);
    return t;
  }

  void AddConv(LiteRtTensorT& in, const std::vector<float>& f_vals,
               const std::vector<float>& b_vals, int32_t channels,
               LiteRtTensorT& out, const std::string& tag) {
    auto& f = Float({channels, 3, 3, channels}, ("filter_" + tag).c_str());
    SetWeightsFromUnownedBuffer(
        f.Weights(), litert::BufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(f_vals.data()),
                         f_vals.size() * sizeof(float)));
    auto& b = Float({channels}, ("bias_" + tag).c_str());
    SetWeightsFromUnownedBuffer(
        b.Weights(), litert::BufferRef<uint8_t>(
                         reinterpret_cast<const uint8_t*>(b_vals.data()),
                         b_vals.size() * sizeof(float)));
    auto& conv = graph_->EmplaceOp();
    conv.SetOpCode(kLiteRtOpCodeTflConv2d);
    tflite::Conv2DOptionsT opts;
    opts.padding = tflite::Padding_SAME;
    opts.stride_w = 1;
    opts.stride_h = 1;
    opts.dilation_w_factor = 1;
    opts.dilation_h_factor = 1;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(conv, std::move(u));
    litert::internal::AttachInput(&in, conv);
    litert::internal::AttachInput(&f, conv);
    litert::internal::AttachInput(&b, conv);
    litert::internal::AttachOutput(&out, conv);
  }

  void AddSlice(LiteRtTensorT& in, const std::vector<int32_t>& begin,
                const std::vector<int32_t>& size, LiteRtTensorT& out,
                const std::string& tag) {
    auto& bt = graph_->EmplaceTensor();
    bt.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
    bt.SetName(("begin_" + tag).c_str());
    SetWeightsFromUnownedBuffer(
        bt.Weights(), litert::BufferRef<uint8_t>(
                          reinterpret_cast<const uint8_t*>(begin.data()),
                          begin.size() * sizeof(int32_t)));
    auto& st = graph_->EmplaceTensor();
    st.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32, {4}));
    st.SetName(("size_" + tag).c_str());
    SetWeightsFromUnownedBuffer(
        st.Weights(), litert::BufferRef<uint8_t>(
                          reinterpret_cast<const uint8_t*>(size.data()),
                          size.size() * sizeof(int32_t)));
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflSlice);
    litert::internal::AttachInput(&in, op);
    litert::internal::AttachInput(&bt, op);
    litert::internal::AttachInput(&st, op);
    litert::internal::AttachOutput(&out, op);
  }

  void AddConcat(const std::vector<LiteRtTensorT*>& ins, int32_t axis,
                 LiteRtTensorT& out) {
    auto& op = graph_->EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeTflConcatenation);
    tflite::ConcatenationOptionsT opts;
    opts.axis = axis;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
    for (LiteRtTensorT* in : ins) {
      litert::internal::AttachInput(in, op);
    }
    litert::internal::AttachOutput(&out, op);
  }

  std::vector<float> filter1_;
  std::vector<float> bias1_;
  std::vector<float> filter2_;
  std::vector<float> bias2_;
  std::vector<int32_t> b0_;
  std::vector<int32_t> s0_;
  std::vector<int32_t> b1_;
  std::vector<int32_t> s1_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
};

// A fingerprint of a serialized plan (FNV-1a, 64 bits), for the lines by
// which two builds of one graph are compared across binaries.
inline uint64_t PlanFingerprint(const std::vector<uint8_t>& plan) {
  uint64_t hash = 0xcbf29ce484222325ull;
  for (const uint8_t byte : plan) {
    hash = (hash ^ byte) * 0x100000001b3ull;
  }
  return hash;
}

}  // namespace litert::nvidia::flux_test

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FLUX_LOWERING_TEST_GRAPHS_H_
