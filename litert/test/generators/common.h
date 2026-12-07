// Copyright 2025 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_COMMON_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_COMMON_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_options.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/core/util/tensor_layout_util.h"
#include "litert/core/util/tensor_type_util.h"
#include "litert/test/simple_buffer.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::testing {

// Describes how ATS should compare actual outputs against the reference outputs
// produced for a generated graph.
enum class ConformanceComparatorKind {
  // Compare outputs by Mean Squared Error against `absolute_tolerance`.
  kMse,
  // Compare outputs by exact equality (element-by-element or byte-by-byte for
  // packed types).
  kExact,
  // Compare outputs by using atol and rtol against the reference output, scaled
  // by accumulation length.
  kFloatAccumulationAware,
  // Allow integers to differ by up to `bucket_tolerance` which is usually 1.
  kQuantizedBucket,
  // Compare outputs by using pure atol and rtol elementwise against reference.
  kFloatElementwise,
};

struct ConformanceSpec {
  ConformanceComparatorKind comparator_kind = ConformanceComparatorKind::kMse;
  double absolute_tolerance = 0.0;
  double relative_tolerance = 0.0;
  // Only used for kQuantizedBucket. It should be set to 1 for most cases.
  int64_t bucket_tolerance = 0;
  // Reduction length K for accumulation-aware float comparators.
  int64_t accumulation_depth = 1;
};

class DummyShapeInferenceContext
    : public ::litert::internal::ShapeInferenceContext {
 public:
  explicit DummyShapeInferenceContext(const LiteRtOpT& op) : op_(op) {}

  ::litert::internal::Dims GetInputShape(size_t index) const override {
    if (index >= op_.Inputs().size() || op_.Inputs()[index] == nullptr) {
      return {};
    }
    const auto& tensor = *op_.Inputs()[index];
    if (tensor.Type().first == kLiteRtRankedTensorType) {
      const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
      return ::litert::internal::Dims(layout.dimensions,
                                      layout.dimensions + layout.rank);
    }
    return {};
  }

  size_t GetNumInputs() const override { return op_.Inputs().size(); }

  size_t GetNumOutputs() const override { return op_.Outputs().size(); }

  absl::Span<const uint8_t> GetInputData(size_t index) const override {
    if (index >= op_.Inputs().size() || op_.Inputs()[index] == nullptr) {
      return {};
    }
    const auto& tensor = *op_.Inputs()[index];
    if (tensor.Weights().Buffer().Size() > 0) {
      auto weights = tensor.Weights().Buffer();
      return absl::MakeConstSpan(weights.Data(), weights.Size());
    }
    return {};
  }

  const ::litert::internal::TflOptions& GetOptions() const override {
    return ::litert::internal::GetTflOptions(op_);
  }

  LiteRtOpCode GetOpCode() const override { return op_.OpCode(); }

 private:
  const LiteRtOpT& op_;
};

// Helpers for defining generators and their consituent types.

// Short hand for dynamic array of i/o buffers.
using VarBuffers = std::vector<SimpleBuffer>;

// Shorthand for specifying i/o tensor names as constexpr.
template <size_t N>
using TensorNames = std::array<absl::string_view, N>;

// Convenience type for mapping litert ops to the related flatbuffer types.
template <typename Options, ::tflite::BuiltinOperator BuiltinOperator,
          ::tflite::BuiltinOptions BuiltinOptions>
struct FbOpTraits {
  using OptionsT = Options;
  static constexpr tflite::BuiltinOperator kBuiltinOperator = BuiltinOperator;
  static constexpr tflite::BuiltinOptions kBuiltinOptions = BuiltinOptions;
  static constexpr bool kHasOptions = !std::is_same_v<Options, std::monostate>;
};

template <::tflite::BuiltinOperator BuiltinOperator>
using FbOpTraitsNoOptions =
    FbOpTraits<std::monostate, BuiltinOperator, tflite::BuiltinOptions_NONE>;

// Selects the appropriate fb traits based on the op code.
// TODO finish for other op codes.
// clang-format off
template <LiteRtOpCode OpCode>
using FbOpTypes =
    SelectT<
        std::bool_constant<OpCode == kLiteRtOpCodeTflAdd>,
            FbOpTraits<tflite::AddOptionsT, tflite::BuiltinOperator_ADD,
                       tflite::BuiltinOptions_AddOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflFloor>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_FLOOR>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflLogistic>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_LOGISTIC>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflRelu>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_RELU>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReluN1To1>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_RELU_N1_TO_1>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflRelu6>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_RELU6>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflTanh>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_TANH>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSub>,
            FbOpTraits<tflite::SubOptionsT, tflite::BuiltinOperator_SUB,
                       tflite::BuiltinOptions_SubOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflExp>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_EXP>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflNeg>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_NEG>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSin>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_SIN>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflLog>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_LOG>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSqrt>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_SQRT>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflRsqrt>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_RSQRT>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSquare>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_SQUARE>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflZerosLike>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_ZEROS_LIKE>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflAbs>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_ABS>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflCeil>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_CEIL>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflCos>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_COS>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflElu>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_ELU>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflRound>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_ROUND>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflHardSwish>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_HARD_SWISH>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflGelu>,
            FbOpTraits<tflite::GeluOptionsT, tflite::BuiltinOperator_GELU,
                       tflite::BuiltinOptions_GeluOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflRelu0To1>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_RELU_0_TO_1>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSign>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_SIGN>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflConv2d>,
            FbOpTraits<tflite::Conv2DOptionsT, tflite::BuiltinOperator_CONV_2D,
                       tflite::BuiltinOptions_Conv2DOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflDepthwiseConv2d>,
            FbOpTraits<tflite::DepthwiseConv2DOptionsT,
                       tflite::BuiltinOperator_DEPTHWISE_CONV_2D,
                       tflite::BuiltinOptions_DepthwiseConv2DOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReduceMax>,
            FbOpTraits<tflite::ReducerOptionsT,
                       tflite::BuiltinOperator_REDUCE_MAX,
                       tflite::BuiltinOptions_ReducerOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReduceMin>,
            FbOpTraits<tflite::ReducerOptionsT,
                       tflite::BuiltinOperator_REDUCE_MIN,
                       tflite::BuiltinOptions_ReducerOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReduceProd>,
            FbOpTraits<tflite::ReducerOptionsT,
                       tflite::BuiltinOperator_REDUCE_PROD,
                       tflite::BuiltinOptions_ReducerOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReduceAny>,
            FbOpTraits<tflite::ReducerOptionsT,
                       tflite::BuiltinOperator_REDUCE_ANY,
                       tflite::BuiltinOptions_ReducerOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReduceAll>,
            FbOpTraits<tflite::ReducerOptionsT,
                       tflite::BuiltinOperator_REDUCE_ALL,
                       tflite::BuiltinOptions_ReducerOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSum>,
            FbOpTraits<tflite::ReducerOptionsT,
                       tflite::BuiltinOperator_SUM,
                       tflite::BuiltinOptions_ReducerOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflMaxPool2d>,
            FbOpTraits<tflite::Pool2DOptionsT,
                       tflite::BuiltinOperator_MAX_POOL_2D,
                       tflite::BuiltinOptions_Pool2DOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflAveragePool2d>,
            FbOpTraits<tflite::Pool2DOptionsT,
                       tflite::BuiltinOperator_AVERAGE_POOL_2D,
                       tflite::BuiltinOptions_Pool2DOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflMul>,
            FbOpTraits<tflite::MulOptionsT,
                       tflite::BuiltinOperator_MUL,
                       tflite::BuiltinOptions_MulOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflDiv>,
            FbOpTraits<tflite::DivOptionsT,
                       tflite::BuiltinOperator_DIV,
                       tflite::BuiltinOptions_DivOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflReshape>,
            FbOpTraits<tflite::ReshapeOptionsT, tflite::BuiltinOperator_RESHAPE,
                       tflite::BuiltinOptions_ReshapeOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflBatchMatmul>,
            FbOpTraits<tflite::BatchMatMulOptionsT,
                       tflite::BuiltinOperator_BATCH_MATMUL,
                       tflite::BuiltinOptions_BatchMatMulOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflFullyConnected>,
            FbOpTraits<tflite::FullyConnectedOptionsT,
                       tflite::BuiltinOperator_FULLY_CONNECTED,
                       tflite::BuiltinOptions_FullyConnectedOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflConcatenation>,
            FbOpTraits<tflite::ConcatenationOptionsT,
                       tflite::BuiltinOperator_CONCATENATION,
                       tflite::BuiltinOptions_ConcatenationOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflTranspose>,
            FbOpTraits<tflite::TransposeOptionsT,
                       tflite::BuiltinOperator_TRANSPOSE,
                       tflite::BuiltinOptions_TransposeOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSoftmax>,
            FbOpTraits<tflite::SoftmaxOptionsT,
                       tflite::BuiltinOperator_SOFTMAX,
                       tflite::BuiltinOptions_SoftmaxOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflLogSoftmax>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_LOG_SOFTMAX>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflPad>,
            FbOpTraits<tflite::PadOptionsT,
                       tflite::BuiltinOperator_PAD,
                       tflite::BuiltinOptions_PadOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflAddN>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_ADD_N>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflArgMin>,
            FbOpTraits<tflite::ArgMinOptionsT,
                       tflite::BuiltinOperator_ARG_MIN,
                       tflite::BuiltinOptions_ArgMinOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflMirrorPad>,
            FbOpTraits<tflite::MirrorPadOptionsT,
                       tflite::BuiltinOperator_MIRROR_PAD,
                       tflite::BuiltinOptions_MirrorPadOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSplitV>,
            FbOpTraits<tflite::SplitVOptionsT,
                       tflite::BuiltinOperator_SPLIT_V,
                       tflite::BuiltinOptions_SplitVOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflStridedSlice>,
            FbOpTraits<tflite::StridedSliceOptionsT,
                       tflite::BuiltinOperator_STRIDED_SLICE,
                       tflite::BuiltinOptions_StridedSliceOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflResizeBilinear>,
            FbOpTraits<tflite::ResizeBilinearOptionsT,
                       tflite::BuiltinOperator_RESIZE_BILINEAR,
                       tflite::BuiltinOptions_ResizeBilinearOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflResizeNearestNeighbor>,
            FbOpTraits<tflite::ResizeNearestNeighborOptionsT,
                       tflite::BuiltinOperator_RESIZE_NEAREST_NEIGHBOR,
                       tflite::BuiltinOptions_ResizeNearestNeighborOptions>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflSpaceToBatchNd>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_SPACE_TO_BATCH_ND>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflBatchToSpaceNd>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_BATCH_TO_SPACE_ND>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflBroadcastTo>,
            FbOpTraitsNoOptions<tflite::BuiltinOperator_BROADCAST_TO>,
        std::bool_constant<OpCode == kLiteRtOpCodeTflTransposeConv>,
            FbOpTraits<tflite::TransposeConvOptionsT,
                       tflite::BuiltinOperator_TRANSPOSE_CONV,
                       tflite::BuiltinOptions_TransposeConvOptions>
    >;
// clang-format on
static_assert(FbOpTypes<kLiteRtOpCodeTflAdd>::kHasOptions);
static_assert(!FbOpTypes<kLiteRtOpCodeTflRelu>::kHasOptions);

// Traits defined by individual test logics. Each generator should provide
// one of these as a public member type. Upstream glue code will use these types
// to specialize its logic. These are defined by a set of primitive input
// and output data types, as well as the Params struct that encapsulates all
// of the randomized values for the test.
template <typename InputTypes, typename OutputTypes, typename P>
struct TestLogicTraits {
 private:
  // Typing utility for defining the signature of a reference implementation
  // from a set of input and output primitive types.
  template <typename... Ts>
  static auto RefInputTypes(TypeList<Ts...>)
      -> std::tuple<SimpleBuffer::CView<Ts>...>;
  template <typename... Ts>
  static auto RefOutputTypes(TypeList<Ts...>)
      -> std::tuple<SimpleBuffer::View<Ts>...>;

  // Metaprogramming helper to grab the typed views from the tensor buffers
  // to pass to the reference implementation.
  template <typename ReferenceTensors, typename Buffers, size_t... Is>
  static Expected<ReferenceTensors> MakeReferenceInputTensors(
      Buffers& inputs, std::index_sequence<Is...>) {
    const bool types_ok =
        (true && ... &&
         (inputs[Is].ElementType() == GetElementType<InputDataType<Is>>()));
    if (!types_ok) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Input types do not match reference implementation types");
    }
    return ReferenceTensors{inputs[Is].template AsView<InputDataType<Is>>()...};
  }

  template <typename ReferenceTensors, typename Buffers, size_t... Is>
  static Expected<ReferenceTensors> MakeReferenceOutputTensors(
      Buffers& outputs, std::index_sequence<Is...>) {
    const bool types_ok =
        (true && ... &&
         (outputs[Is].ElementType() == GetElementType<OutputDataType<Is>>()));
    if (!types_ok) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Output types do not match reference implementation types");
    }
    return ReferenceTensors{
        outputs[Is].template AsView<OutputDataType<Is>>()...};
  }

 public:
  // Inputs for the reference implementation.
  using ReferenceInputs = decltype(RefInputTypes(InputTypes()));

  // Outputs for the reference implementation.
  using ReferenceOutputs = decltype(RefOutputTypes(OutputTypes()));

  // Parameters that encapsulate all of the randomized values for this test.
  using Params = P;

  // Get the primitive type for the associated input.
  template <size_t N>
  using InputDataType = typename std::tuple_element_t<N, ReferenceInputs>::Type;

  // Get the primitive type for the associated output.
  template <size_t N>
  using OutputDataType =
      typename std::tuple_element_t<N, ReferenceOutputs>::Type;

  // Number of inputs.
  static constexpr size_t kNumInputs = InputTypes::kSize;

  // Number of outputs.
  static constexpr size_t kNumOutputs = OutputTypes::kSize;

  // Get the typed reference input views from the input buffers.
  static Expected<ReferenceInputs> MakeReferenceInputs(
      const VarBuffers& inputs) {
    if (inputs.size() != kNumInputs) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   absl::StrFormat("Expected %d inputs, got %d", kNumInputs,
                                   inputs.size()));
    }
    return MakeReferenceInputTensors<ReferenceInputs>(
        inputs, std::make_index_sequence<std::tuple_size_v<ReferenceInputs>>());
  }

  // Get the typed reference output views from the output buffers.
  static Expected<ReferenceOutputs> MakeReferenceOutputs(VarBuffers& outputs) {
    if (outputs.size() != kNumOutputs) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   absl::StrFormat("Expected %d inputs, got %d", kNumOutputs,
                                   outputs.size()));
    }
    return MakeReferenceOutputTensors<ReferenceOutputs>(
        outputs,
        std::make_index_sequence<std::tuple_size_v<ReferenceOutputs>>());
  }
};

// Shorthand for compile time constants of misc types. Due to constraints
// in other metaprogramming utilities, all template parameters for test logic
// cannot be non-type, so we rely on std::integral_constant for value based
// template constants.
template <::tflite::ActivationFunctionType Fa =
              ::tflite::ActivationFunctionType_NONE>
using FaC = std::integral_constant<tflite::ActivationFunctionType, Fa>;
template <::tflite::ActivationFunctionType... Fa>
using FaListC = TypeList<FaC<Fa>...>;

template <size_t N>
using SizeC = std::integral_constant<size_t, N>;
template <size_t... Sizes>
using SizeListC = TypeList<SizeC<Sizes>...>;

template <LiteRtOpCode OpCode>
using OpCodeC = std::integral_constant<LiteRtOpCode, OpCode>;
template <LiteRtOpCode... OpCodes>
using OpCodeListC = TypeList<OpCodeC<OpCodes>...>;

// Base class for containers of test graphs and related logic.
class TestGraph {
 public:
  using Ptr = std::unique_ptr<TestGraph>;
  // Detect if this graph container implements its own custom reference
  // impl.
  virtual bool HasReference() const = 0;

  // Allows a generator to customize target compilation options per graph.
  virtual Expected<void> ConfigureOptions(Options& /*options*/) const {
    return {};
  }

  // Materializes the underlying graph if it is lazily loaded.
  virtual Expected<void> EnsureLoaded() { return {}; }

  // Returns true if the underlying model has been loaded into memory.
  bool IsLoaded() const { return model_ != nullptr; }

  // Returns the graph under test.
  LiteRtModelT& Graph() const { return *model_; }

  // Generate input buffers for the graph under test.
  virtual Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const = 0;

  // Reference implementation of the graph under test.
  virtual Expected<void> Reference(const VarBuffers& inputs,
                                   VarBuffers& outputs) const = 0;

  // Output comparison policy for the graph under test.
  virtual ConformanceSpec GetConformanceSpec() const {
    ConformanceSpec spec;
    if (HasReference()) {
      spec.comparator_kind = ConformanceComparatorKind::kFloatElementwise;
      spec.absolute_tolerance = ReferenceTolerance().value_or(1e-4);
      spec.relative_tolerance = 1e-4;
    } else {
      spec.comparator_kind = ConformanceComparatorKind::kMse;
      spec.absolute_tolerance = 1e2;
    }
    return spec;
  }

  // Optional output-comparison tolerance override for custom references.
  virtual std::optional<double> ReferenceTolerance() const {
    return std::nullopt;
  }

  virtual ~TestGraph() = default;

  TestGraph(const TestGraph&) = delete;
  TestGraph& operator=(const TestGraph&) = delete;
  TestGraph(TestGraph&&) = default;
  TestGraph& operator=(TestGraph&&) = default;

 protected:
  TestGraph() = default;
  explicit TestGraph(LiteRtModelT::Ptr model) : model_(std::move(model)) {}

  LiteRtModelT::Ptr model_;
};

inline int ComputePaddingBefore(int in_size, int filter_size, int stride,
                                int dilation, tflite::Padding padding,
                                int out_size) {
  if (padding == tflite::Padding_SAME) {
    int effective_filter_size = (filter_size - 1) * dilation + 1;
    int pad_along = (out_size - 1) * stride + effective_filter_size - in_size;
    return std::max(0, pad_along) / 2;
  }
  return 0;
}

template <typename T>
inline OwningBufferRef<uint8_t> MakeOwningBufferRef(const std::vector<T>& vec) {
  return OwningBufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(vec.data()),
                                  vec.size() * sizeof(T));
}

template <typename T>
inline std::vector<float> UnpackToFloat(absl::Span<const T> data) {
  std::vector<float> res(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    res[i] = static_cast<float>(data[i]);
  }
  return res;
}

template <typename T>
inline void PackFromFloat(absl::Span<const float> src, absl::Span<T> dst) {
  ABSL_CHECK_EQ(src.size(), dst.size());
  for (size_t i = 0; i < src.size(); ++i) {
    dst[i] = static_cast<T>(src[i]);
  }
}

using ::litert::internal::AffineQuantSpec;
using ::litert::internal::ConstTensorView;
using ::litert::internal::DequantizeValue;
using ::litert::internal::kIsFloatingPoint;
using ::litert::internal::QuantizeValue;
using ::litert::internal::QuantizeValueFromDouble;
using ::litert::internal::TensorView;

// Adapts `view` into a non-owning `TensorView<T>`. Backing storage referenced
// by `view.data` and `view.dimensions` must outlive the returned view.
template <typename T>
inline TensorView<T> ToTensorView(
    SimpleBuffer::View<T> view ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  return TensorView<T>{view.data, view.dimensions};
}

// Adapts `view` into a non-owning `ConstTensorView`. Backing storage referenced
// by `view.data` and `view.dimensions` must outlive the returned view.
template <typename T>
inline ConstTensorView<std::remove_const_t<T>> ToConstTensorView(
    SimpleBuffer::View<T> view ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  return ConstTensorView<std::remove_const_t<T>>{view.data, view.dimensions};
}

// Validates that every dimension in `dims` is strictly positive and that the
// total element count fits in `size_t`.
inline Expected<size_t> ValidatePositiveShape(
    absl::Span<const Layout::Dim> dims) {
  static_assert(std::is_same_v<Layout::Dim, int32_t>);
  for (Layout::Dim d : dims) {
    if (d <= 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Generator shape dimensions must be positive.");
    }
  }
  return litert::internal::GetNumElements(dims);
}

// Controls which operands may be broadcast to size 1 in
// `SampleBroadcastShapes`.
enum class BroadcastDirection {
  // Either `lhs` or `rhs` may be set to 1 along a broadcasted dimension.
  kBidirectional,
  // Only `rhs` may be broadcast into `lhs` (e.g., PReLU alpha or BroadcastTo).
  kRhsToLhs,
};

// Options controlling shape sampling in `SampleBroadcastShapes`.
struct BroadcastShapeOptions {
  int32_t min_dim = 1;
  int32_t max_dim = 8;
  double broadcast_prob = 0.35;
  bool force_broadcast = false;
  BroadcastDirection direction = BroadcastDirection::kBidirectional;
};

// Result of `SampleBroadcastShapes`.
template <size_t Rank1, size_t Rank2>
struct BroadcastShapes {
  std::array<Layout::Dim, Rank1> lhs{};
  std::array<Layout::Dim, Rank2> rhs{};
  std::array<Layout::Dim, std::max(Rank1, Rank2)> output{};
};

// Samples two broadcast-compatible shapes (`lhs`, `rhs`) and their broadcasted
// `output` shape.
// Preconditions: `options.min_dim >= 1`, `options.min_dim <= options.max_dim`,
// and `0.0 <= options.broadcast_prob <= 1.0`.
// TODO(b/593271961): Complement random shape sampling with deterministic
// edge-case broadcast shape tables for ATS conformance coverage.
template <size_t Rank1, size_t Rank2, typename Rng>
inline BroadcastShapes<Rank1, Rank2> SampleBroadcastShapes(
    Rng& rng, const BroadcastShapeOptions& options = {}) {
  ABSL_CHECK_GE(options.min_dim, 1);
  ABSL_CHECK_LE(options.min_dim, options.max_dim);
  ABSL_CHECK_GE(options.broadcast_prob, 0.0);
  ABSL_CHECK_LE(options.broadcast_prob, 1.0);

  constexpr size_t kMaxRank = std::max(Rank1, Rank2);
  BroadcastShapes<Rank1, Rank2> result;
  std::uniform_int_distribution<int32_t> dim_dist(options.min_dim,
                                                  options.max_dim);
  std::bernoulli_distribution bcast_dist(options.broadcast_prob);
  std::bernoulli_distribution side_dist(0.5);
  const bool unidirectional_rhs_to_lhs =
      options.direction == BroadcastDirection::kRhsToLhs;
  bool has_broadcast = (Rank1 != Rank2);

  for (size_t i = 0; i < kMaxRank; ++i) {
    result.output[i] = dim_dist(rng);
  }
  const size_t lhs_rank_offset = kMaxRank - Rank1;
  const size_t rhs_rank_offset = kMaxRank - Rank2;
  for (size_t i = 0; i < kMaxRank; ++i) {
    const bool has_lhs_dim = i >= lhs_rank_offset;
    const bool has_rhs_dim = i >= rhs_rank_offset;
    if (has_lhs_dim && has_rhs_dim) {
      if constexpr (Rank1 > 0 && Rank2 > 0) {
        const bool must_bcast =
            options.force_broadcast && !has_broadcast && (i + 1 == kMaxRank);
        if (must_bcast && result.output[i] == 1 && options.max_dim >= 2) {
          std::uniform_int_distribution<int32_t> non_unit_dist(
              std::max(options.min_dim, 2), options.max_dim);
          result.output[i] = non_unit_dist(rng);
        }
        if (must_bcast || bcast_dist(rng)) {
          if (!unidirectional_rhs_to_lhs && side_dist(rng)) {
            result.lhs[i - lhs_rank_offset] = 1;
            result.rhs[i - rhs_rank_offset] = result.output[i];
          } else {
            result.lhs[i - lhs_rank_offset] = result.output[i];
            result.rhs[i - rhs_rank_offset] = 1;
          }
          if (result.lhs[i - lhs_rank_offset] !=
              result.rhs[i - rhs_rank_offset]) {
            has_broadcast = true;
          }
        } else {
          result.lhs[i - lhs_rank_offset] = result.output[i];
          result.rhs[i - rhs_rank_offset] = result.output[i];
        }
      }
    } else if (has_lhs_dim) {
      if constexpr (Rank1 > 0) {
        result.lhs[i - lhs_rank_offset] = result.output[i];
      }
    } else if (has_rhs_dim) {
      if constexpr (Rank2 > 0) {
        result.rhs[i - rhs_rank_offset] =
            unidirectional_rhs_to_lhs ? 1 : result.output[i];
      }
    }
    Layout::Dim lhs_dim = 1;
    Layout::Dim rhs_dim = 1;
    if constexpr (Rank1 > 0) {
      if (has_lhs_dim) {
        lhs_dim = result.lhs[i - lhs_rank_offset];
      }
    }
    if constexpr (Rank2 > 0) {
      if (has_rhs_dim) {
        rhs_dim = result.rhs[i - rhs_rank_offset];
      }
    }
    result.output[i] = std::max(lhs_dim, rhs_dim);
  }
  return result;
}

// Returns a `ConformanceSpec` requiring exact element-by-element equality.
inline ConformanceSpec ExactSpec() {
  ConformanceSpec spec;
  spec.comparator_kind = ConformanceComparatorKind::kExact;
  return spec;
}

// Allocates a `SimpleBuffer` of element type `T` and `shape`, populated with
// random values. For floating-point `T` (including custom 16-bit floats such as
// `tflite::half` and `litert::tensor::bf16_t`), `[min_val, max_val]` overrides
// non-dummy float builder bounds; for non-floating-point `T`, `min_val` and
// `max_val` are ignored.
template <typename T>
inline Expected<SimpleBuffer> MakeRandomBuffer(
    absl::Span<const Layout::Dim> shape, DefaultDevice& device,
    const RandomTensorDataBuilder& data_builder, float min_val = -10.0f,
    float max_val = 10.0f) {
  RandomTensorDataBuilder b = data_builder;
  if constexpr (kIsFloatingPoint<T>) {
    if (!b.IsFloatDummy()) {
      if (min_val > max_val) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Random buffer float range requires min_val <= max_val.");
      }
      b.SetFloatRange(min_val, max_val);
    }
  }
  Expected<SimpleBuffer> buf = SimpleBuffer::Create<T>(shape);
  if (!buf) {
    return buf.Error();
  }
  if (Expected<void> status = buf->template WriteRandom<T>(b, device);
      !status) {
    return status.Error();
  }
  return buf;
}

// Convenience wrapper around `MakeRandomBuffer` that returns a single-element
// `VarBuffers`.
template <typename T>
inline Expected<VarBuffers> MakeSingleRandomInput(
    absl::Span<const Layout::Dim> shape, DefaultDevice& device,
    const RandomTensorDataBuilder& data_builder, float min_val = -10.0f,
    float max_val = 10.0f) {
  VarBuffers inputs;
  Expected<SimpleBuffer> buf =
      MakeRandomBuffer<T>(shape, device, data_builder, min_val, max_val);
  if (!buf) {
    return buf.Error();
  }
  inputs.push_back(std::move(*buf));
  return inputs;
}

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_COMMON_H_
