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

#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdlib>

#include "fp16/fp16.h"  // from @FP16
#include "ml_drift/common/selectors/convolution_selector.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#define F_OK 0
#else  // defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif  // defined(_WIN32)

#if defined(__APPLE__)
#include <Availability.h>
#endif

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/shared_memory_manager/graph_adapter.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "ml_drift_delegate/tflite/model_builder_helper.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
// clang-format off
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"
// clang-format on
#include "tflite/core/c/common.h"
#include "tflite/kernels/internal/portable_tensor_utils.h"
#include "tflite/kernels/kernel_util.h"

namespace ml_drift {
namespace {

using ::litert::ml_drift::ReleaseDataCallback;
using ::litert::ml_drift::UnownedDataTensorDescriptor;

void UnpackInt4IntoInt8(const int8_t* src, const size_t src_size,
                        ml_drift::Tensor<OHWI, DataType::kInt8>* dst) {
  constexpr int uint4_bits = 4;
  constexpr int kUint4ValuesPerUint8Value =
      std::numeric_limits<uint8_t>::digits / uint4_bits;
  const size_t bytes_unpacked = src_size * kUint4ValuesPerUint8Value;
  auto unpacked_input_data = std::make_unique<int8_t[]>(bytes_unpacked);
  tflite::tensor_utils::UnpackPackedIntToInt8(
      src, bytes_unpacked, /*bit_width=*/4, dst->data.data());
}

void UnpackInt2ToInt8(const int8_t* src, const size_t src_size,
                      ml_drift::Tensor<OHWI, DataType::kInt8>* dst) {
  constexpr int uint2_bits = 2;
  constexpr int kUint2ValuesPerUint8Value =
      std::numeric_limits<uint8_t>::digits / uint2_bits;
  const size_t elements_unpacked =
      src_size <= dst->data.size() / kUint2ValuesPerUint8Value
          ? src_size * kUint2ValuesPerUint8Value
          : dst->data.size();
  tflite::tensor_utils::UnpackPackedIntToInt8(
      src, elements_unpacked, /*bit_width=*/2, dst->data.data());
}

void MadviseTensor(TfLiteTensor& tensor) {
// Do not enable madvise on Web or Windows because it has not been tested.
#if !defined(__EMSCRIPTEN__)
  void* original_ptr = tensor.data.data;
  size_t space = tensor.bytes;
  ::ml_drift::MadviseData(original_ptr, space);
#endif  // !__EMSCRIPTEN__
}

// Checks the input shapes and gpu info if the convolution int8 is supported.
bool IsConvInt8Supported(const CreateGpuModelInfo& create_info,
                         const GpuInfo& gpu_info, const BHWC& src_shape) {
  if (create_info.hints.Check(ModelHints::kDisallow8bitConvs)) {
    return false;
  }

  return SupportsConvolutionInt8(gpu_info, src_shape);
}

// Check if the convolution int8 kernel is recommended for the computation of
// fully connected op.
bool IsConvInt8KernelRecommendedForFullyConnectedOp(
    const CreateGpuModelInfo& create_info, const GpuInfo& gpu_info,
    const BHWC& src_shape) {
  const int total_spatial_size = src_shape.b * src_shape.h * src_shape.w;

  // In case of spatial size is small, 1x1 FullyConnected kernel is more
  // performant than Convolution kernel.
  return total_spatial_size >
         GetRecommendedMaxTotalSpatialSize(gpu_info, create_info.precision);
}

// Returns true if weight scales that are denormal in FLOAT16 can't be used as
// they are: we read weight scales as fp16, and the hardware may flush denormals
// to zero.
// If this is OpenCL, check if the hardware does. For all other APIs, we always
// assume it when in FP16.
bool MustAvoidDenormalFp16Scales(const GpuInfo& gpu_info,
                                 const CreateGpuModelInfo& create_info) {
  return (!gpu_info.IsApiOpenCl() ||
          gpu_info.opencl_info.is_fp16_ftz_hardware_forced) &&
         create_info.precision != CalculationsPrecision::kF32;
}

// Returns true if weight scales that are denormal in FLOAT16 are normalized
// where that is possible (see `NormalizeDenormalFp16Scales()`), instead of
// rewritten. Only OpenCL devices that may flush FLOAT16 denormals to zero do
// that so far; the other APIs keep rewriting the scales.
bool ShouldNormalizeDenormalFp16Scales(const GpuInfo& gpu_info,
                                       const CreateGpuModelInfo& create_info) {
  return gpu_info.IsApiOpenCl() &&
         MustAvoidDenormalFp16Scales(gpu_info, create_info);
}

// The exponent of the smallest normal FLOAT16 value, `kMinNormalHalf`.
constexpr int kMinNormalHalfExponent = -14;

// Multiplies each scale that is denormal in FLOAT16 by the smallest power of
// two that makes it normal. An op that uses the multiplied scales produces
// output channels that are multiplied by the same powers of two, before its
// bias is added.
//
// Returns the inverse powers of two, the multipliers that restore the output
// channels, or an empty vector if no scale is denormal in FLOAT16. The
// multipliers are normal in FLOAT16 as well, so the scales below 2^-28 stay
// denormal.
std::vector<float> NormalizeDenormalFp16Scales(absl::Span<float> scales) {
  std::vector<float> output_multipliers;
  for (size_t i = 0; i < scales.size(); ++i) {
    const float magnitude = std::abs(scales[i]);
    if (magnitude == 0.0f || !(magnitude < kMinNormalHalf)) {
      continue;
    }
    const int exponent_shift =
        std::min(kMinNormalHalfExponent - std::ilogb(magnitude),
                 -kMinNormalHalfExponent);
    if (output_multipliers.empty()) {
      output_multipliers.assign(scales.size(), 1.0f);
    }
    scales[i] = std::ldexp(scales[i], exponent_shift);
    output_multipliers[i] = std::ldexp(1.0f, -exponent_shift);
  }
  return output_multipliers;
}

// Rewrites the weight scales that are denormal in f16 to be the smallest normal
// value, if denormal scales can't be used. This changes the scales, so the
// scales are normalized instead where that is possible (see
// `NormalizeDenormalFp16Scales()`).
void RewriteDenormalScales(const GpuInfo& gpu_info,
                           const CreateGpuModelInfo& create_info, float* scales,
                           int size) {
  if (scales == nullptr || size <= 0) {
    return;
  }
  if (MustAvoidDenormalFp16Scales(gpu_info, create_info)) {
    const float min_normal_fp16 = 6.1035e-5f;
    for (int i = 0; i < size; ++i) {
      const float val = scales[i];
      // Check if magnitude is too small for fp16, BUT is not exactly zero
      if (std::abs(val) < min_normal_fp16 && val != 0.0f) {
        // Apply the sign of the original 'val' to our minimum normal
        // threshold
        scales[i] = std::copysign(min_normal_fp16, val);
      }
    }
  }
}

// The number of inputs of a quantized FullyConnected op without a bias, before
// its quantization parameters are added: the source and the weights.
constexpr int kFullyConnectedInputCountWithoutBias = 2;

// Returns true if `attributes` are the attributes of a quantized FullyConnected
// op and hold no constant bias.
bool AreQuantizedFullyConnectedAttributesWithoutBias(
    const std::any& attributes) {
  if (const auto* int8_attr =
          std::any_cast<FullyConnectedInt8Attributes>(&attributes)) {
    return int8_attr->bias.data.empty();
  }
  if (const auto* int4_attr =
          std::any_cast<FullyConnectedInt4Attributes>(&attributes)) {
    return int4_attr->bias.data.empty();
  }
  if (const auto* int2_attr =
          std::any_cast<FullyConnectedInt2Attributes>(&attributes)) {
    return int2_attr->bias.data.empty();
  }
  return false;
}

// Returns true if `op_id` is a quantized FullyConnected op without a bias,
// neither as an input nor in its attributes, whose quantization parameters are
// not added yet. A MUL op after such an op undoes the normalization of its
// weight scales; a bias would be added before the MUL op.
bool IsQuantizedFullyConnectedOpWithoutBias(const GraphAdapter& graph_adapter,
                                            uint32_t op_id) {
  const std::string op_type_name = graph_adapter.GetOpTypeName(op_id);
  return (op_type_name == ToString(OperationType::kFullyConnectedInt8) ||
          op_type_name == ToString(OperationType::kFullyConnectedInt4) ||
          op_type_name == ToString(OperationType::kFullyConnectedInt2)) &&
         graph_adapter.GetOpInputCount(op_id) ==
             kFullyConnectedInputCountWithoutBias &&
         AreQuantizedFullyConnectedAttributesWithoutBias(
             graph_adapter.GetOpAttributes(op_id));
}

constexpr char kMoeExpertsOpType[] = "moe_experts";

// Returns true if `value_id` is consumed exclusively by one or more
// moe_experts ops (including repeated passes of a looped MoE layer).
// moe_experts receives its quantization scales as separate op inputs, so its
// shared weights are packed regardless of the TFLite quantization type (e.g.
// multi-axis quantization, which is not handled for other ops).
bool IsMoeExpertsWeights(const GraphAdapter& graph_adapter,
                         uint32_t value_id) {
  const std::vector<uint32_t> consumers =
      graph_adapter.FindConsumerOps(value_id);
  return !consumers.empty() &&
         std::all_of(consumers.begin(), consumers.end(), [&](uint32_t op_id) {
           return graph_adapter.GetOpTypeName(op_id) == kMoeExpertsOpType;
         });
}

// Returns true if `tensor` is a float block-scale input of a moe_experts op
// ([out_channels, experts, 1, blocks_per_row]). The op parser only shares the
// scale inputs, so a shared float tensor consumed by moe_experts is a scale.
bool IsMoeExpertsBlockScales(const GraphAdapter& graph_adapter,
                             uint32_t value_id, const TfLiteTensor& tensor) {
  return (tensor.type == kTfLiteFloat32 || tensor.type == kTfLiteFloat16) &&
         IsMoeExpertsWeights(graph_adapter, value_id);
}

// Returns true if `tensor` holds N-D blockwise quantized batched weights
// ([H, I, O], [H, O, I], [1, H, I, O], or [1, H, O, I]) that the quantized
// FullyConnected op `consumer_op_type` consumes as (O, H, 1, I), unlike 2-D
// FULLY_CONNECTED weights ([O, I]). Other ops keep their weights in their own
// layout: the 4-D weights of moe_experts can have the same quantization type.
bool IsBlockwiseV2BatchedWeights(const TfLiteTensor& tensor,
                                 const std::string& consumer_op_type) {
  return tensor.quantization.type ==
             TfLiteQuantizationType::kTfLiteBlockwiseQuantizationV2 &&
         tensor.dims != nullptr && tensor.dims->size != 2 &&
         (consumer_op_type == ToString(OperationType::kFullyConnectedInt8) ||
          consumer_op_type == ToString(OperationType::kFullyConnectedInt4) ||
          consumer_op_type == ToString(OperationType::kFullyConnectedInt2));
}

}  // namespace

void MadviseData(void* ptr, size_t space) {
// Do not enable madvise on Web because it has not been tested.
#if defined(__EMSCRIPTEN__)
  return;
#endif  // defined(__EMSCRIPTEN__)

#if defined(_WIN32)
  SYSTEM_INFO sysInfo;
  GetSystemInfo(&sysInfo);
  DWORD alignment = sysInfo.dwPageSize;
  // If the space is less than 1MB, skip madvise because the madvise call
  // has a small latency overhead. We must balance lower memory usage with
  // faster loading.
  // TODO: b/510899567 - This threshold should be re-evaluated on Windows.
  size_t one_megabyte = 1024 * 1024;
  if (space < one_megabyte) {
    return;
  }
#else   // defined(_WIN32)
  size_t alignment = getpagesize();
#endif  // defined(_WIN32)

  size_t minimum_space = alignment;
  void* aligned_ptr = std::align(alignment, minimum_space, ptr, space);
  if (aligned_ptr) {
    // Reduce the space to the nearest alignment to avoid swapping out
    // memory that is still in use.
    space = space / alignment * alignment;
    // Tell the kernel that we do not expect to access this memory in the
    // near future. This allows the kernel to free resources associated
    // with this memory. This is NOT the same as unmapping the memory.
    // If we do attempt to access this later, the memory will be
    // repopulated from the original file on disk which would add latency.
#if defined(_WIN32)
    // The Windows equivalent is VirtualUnlock.
    VirtualUnlock(ptr, space);
#else   // defined(_WIN32)
    // WARNING: MADV_DONTNEED will zero out anonymous memory on Linux.
    // Ensure that the memory passed here is file-backed (e.g., mmaped model
    // file) and not needed again by CPU, otherwise it might cause silent
    // corruption or crashes.
    madvise(aligned_ptr, space,
            MADV_DONTNEED);  // NOLINT because sys/mman.h is already included.
#endif  // defined(_WIN32)
  }
}

TensorDescriptor SharedMemoryManager::GetInt8TensorDesc(
    const GpuInfo& gpu_info, const CreateGpuModelInfo& create_info,
    const OHWI& shape, const int8_t* data, bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = shape;
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());
  weights_i8.data.assign(data, data + weights_i8.shape.DimensionsProduct());

  if (is_weight_sum_i_required && weights_sum_i != nullptr) {
    *weights_sum_i = GetWeightsAccumulatedInputChannels(weights_i8);
  }

  WeightsDescription weights_desc = GetFullyConnectedInt8WeightsDesc(
      gpu_info, shape,
      create_info.hints.Check(ModelHints::kPreferTextureWeights));

  return GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);
}

TensorDescriptor SharedMemoryManager::GetInt4TensorDesc(
    const GpuInfo& gpu_info, const CreateGpuModelInfo& create_info,
    const OHWI& shape, const int8_t* data, size_t bytes,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i,
    bool experimental_int4_unpacking) {
  if (experimental_int4_unpacking) {
    auto status =
        GetInt4TensorDescExperimental(gpu_info, create_info, shape, data, bytes,
                                      is_weight_sum_i_required, weights_sum_i);
    // If the experimental int4 unpacking is not successful, fall back to the
    // default int4 unpacking. This can happen if the weights are not in a
    // supported layout.
    if (status.ok()) {
      return status.value();
    }
  }
  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = shape;
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());

  UnpackInt4IntoInt8(data, bytes, &weights_i8);

  if (is_weight_sum_i_required && weights_sum_i != nullptr) {
    *weights_sum_i = GetWeightsAccumulatedInputChannels(weights_i8);
  }

  WeightsDescription weights_desc = GetFullyConnectedInt4WeightsDesc(
      gpu_info, shape,
      create_info.hints.Check(ModelHints::kPreferTextureWeights));

  return GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);
}

TensorDescriptor SharedMemoryManager::GetInt2TensorDesc(
    const GpuInfo& gpu_info, const CreateGpuModelInfo& create_info,
    const OHWI& shape, const int8_t* data, size_t bytes,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i,
    bool experimental_int2_unpacking) {
  if (experimental_int2_unpacking) {
    auto status =
        GetInt2TensorDescExperimental(gpu_info, create_info, shape, data, bytes,
                                      is_weight_sum_i_required, weights_sum_i);
    // If the experimental int2 unpacking is not successful, fall back to the
    // default int2 unpacking. This can happen if the weights are not in a
    // supported layout.
    if (status.ok()) {
      return status.value();
    }
  }
  ml_drift::Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = shape;
  weights_i8.data.resize(weights_i8.shape.DimensionsProduct());

  UnpackInt2ToInt8(data, bytes, &weights_i8);

  if (is_weight_sum_i_required && weights_sum_i != nullptr) {
    *weights_sum_i = GetWeightsAccumulatedInputChannels(weights_i8);
  }

  WeightsDescription weights_desc = GetFullyConnectedInt2WeightsDesc(
      gpu_info, shape,
      create_info.hints.Check(ModelHints::kPreferTextureWeights));

  return ml_drift::GetTensorDescriptorForWeightsLayout(weights_i8,
                                                       weights_desc);
}

absl::StatusOr<TensorDescriptor>
SharedMemoryManager::GetInt4TensorDescExperimental(
    const GpuInfo& gpu_info, const CreateGpuModelInfo& create_info,
    const OHWI& shape, const int8_t* data, size_t bytes,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  ml_drift::Tensor<OHWI, DataType::kUint8> weights_u8;
  weights_u8.shape = shape;
  // Remove const qualifier because ml_drift::Tensor requires the spanned_data
  // to be mutable. However, this function does not actually modify the data.
  weights_u8.spanned_data = absl::MakeSpan(
      reinterpret_cast<uint8_t*>(const_cast<int8_t*>(data)), bytes);

  WeightsDescription weights_desc = GetFullyConnectedInt4WeightsDesc(
      gpu_info, shape,
      create_info.hints.Check(ModelHints::kPreferTextureWeights));

  int total_elements_count =
      GetTotalElementsCountForLayout(weights_desc, shape);
  int int4_per_element = 2;
  std::vector<uint8_t> rearranged_weights(total_elements_count /
                                          int4_per_element);

  weights_sum_i->shape = Linear(shape.o);
  weights_sum_i->data.resize(shape.o);

  ABSL_RETURN_IF_ERROR(RearrangeWeightsUInt4Packed(
      weights_u8, weights_desc, absl::MakeSpan(rearranged_weights),
      absl::MakeSpan(weights_sum_i->data),
      /*pad_value=*/8u, /*swap_dims=*/false));

  TensorDescriptor weights_u8_td;
  if (weights_desc.IsLinearLayout()) {
    weights_u8_td = TensorDescriptor(
        weights_desc.type, TensorStorageType::kBuffer, Layout::kLinear);
    weights_u8_td.SetBHWDCShape(BHWDC(1, 1, 1, 1, rearranged_weights.size()));
  } else {
    weights_u8_td = TensorDescriptor(
        DataType::kUint16, TensorStorageType::kTexture2D, Layout::kHW);
    uint2 tex_size = Get2dResourceSize(weights_desc, shape);
    constexpr int uint4_bits = 4;
    constexpr int kUint4ElementsPerUint16Texel =
        std::numeric_limits<uint16_t>::digits / uint4_bits;
    tex_size.x /= kUint4ElementsPerUint16Texel;
    weights_u8_td.SetBHWDCShape(BHWDC(1, tex_size.y, tex_size.x, 1, 4));
  }
  weights_u8_td.SetData(std::move(rearranged_weights));
  return weights_u8_td;
}

absl::StatusOr<TensorDescriptor>
SharedMemoryManager::GetInt2TensorDescExperimental(
    const GpuInfo& gpu_info, const CreateGpuModelInfo& create_info,
    const OHWI& shape, const int8_t* data, size_t bytes,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  ml_drift::Tensor<OHWI, DataType::kUint8> weights_u8;
  weights_u8.shape = shape;
  // Remove const qualifier because ml_drift::Tensor requires the spanned_data
  // to be mutable. However, this function does not actually modify the data.
  weights_u8.spanned_data = absl::MakeSpan(
      reinterpret_cast<uint8_t*>(const_cast<int8_t*>(data)), bytes);

  WeightsDescription weights_desc = GetFullyConnectedInt2WeightsDesc(
      gpu_info, shape,
      create_info.hints.Check(ModelHints::kPreferTextureWeights));

  int total_elements_count =
      GetTotalElementsCountForLayout(weights_desc, shape);
  int int2_per_element = 4;
  std::vector<uint8_t> rearranged_weights(total_elements_count /
                                          int2_per_element);

  weights_sum_i->shape = Linear(shape.o);
  weights_sum_i->data.resize(shape.o);

  ABSL_RETURN_IF_ERROR(RearrangeWeightsUInt2Packed(
      weights_u8, weights_desc, absl::MakeSpan(rearranged_weights),
      absl::MakeSpan(weights_sum_i->data),
      /*pad_value=*/2u, /*swap_dims=*/false));

  TensorDescriptor weights_u8_td;
  if (weights_desc.IsLinearLayout()) {
    weights_u8_td = TensorDescriptor(
        weights_desc.type, TensorStorageType::kBuffer, Layout::kLinear);
    weights_u8_td.SetBHWDCShape(BHWDC(1, 1, 1, 1, rearranged_weights.size()));
  } else {
    weights_u8_td = TensorDescriptor(
        DataType::kUint8, TensorStorageType::kTexture2D, Layout::kHW);
    uint2 tex_size = Get2dResourceSize(weights_desc, shape);
    constexpr int uint2_bits = 2;
    constexpr int kUint2ElementsPerUint8Texel =
        std::numeric_limits<uint16_t>::digits / uint2_bits;
    tex_size.x /= kUint2ElementsPerUint8Texel;
    weights_u8_td.SetBHWDCShape(BHWDC(1, tex_size.y, tex_size.x, 1, 4));
  }
  weights_u8_td.SetData(std::move(rearranged_weights));
  return weights_u8_td;
}

namespace {

// Returns the sum of each of the `rows` rows of packed signed 2-bit weights,
// where every row covers `row_bytes` whole bytes of `data`. Summing the four
// values of a byte through a table avoids unpacking the weights to int8.
Tensor<Linear, DataType::kInt32> SumPackedInt2Rows(const int8_t* data, int rows,
                                                   int64_t row_bytes) {
  int8_t byte_sums[256];
  for (int byte = 0; byte < 256; ++byte) {
    int sum = 0;
    for (int shift = 0; shift < 8; shift += 2) {
      const int value = (byte >> shift) & 0x3;
      sum += value >= 2 ? value - 4 : value;
    }
    byte_sums[byte] = static_cast<int8_t>(sum);
  }
  Tensor<Linear, DataType::kInt32> sums;
  sums.shape = Linear(rows);
  sums.data.resize(rows);
  const uint8_t* src = reinterpret_cast<const uint8_t*>(data);
  for (int row = 0; row < rows; ++row) {
    int32_t sum = 0;
    for (int64_t i = 0; i < row_bytes; ++i) {
      sum += byte_sums[src[i]];
    }
    sums.data[row] = sum;
    src += row_bytes;
  }
  return sums;
}

// Calculates the weights_sum_i tensor (for use with int8 convs) for a shared
// constant weight of BHWC `bhwc_shape` carried by `tflite_tensor`.
absl::Status CalculateWeightsSumI(
    const TfLiteTensor& tflite_tensor, const BHWC& bhwc_shape,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  OHWI shape(bhwc_shape.b, bhwc_shape.h, bhwc_shape.w, bhwc_shape.c);
  const int8_t* data = tflite_tensor.data.int8;

  // Each branch sizes `weights_i8.data` itself, after any validation, so an
  // invalid shape is rejected before memory is allocated for it.
  Tensor<OHWI, DataType::kInt8> weights_i8;
  weights_i8.shape = shape;
  const int64_t num_elements = weights_i8.shape.DimensionsProduct();

  if (tflite_tensor.type == TfLiteType::kTfLiteInt8) {
    weights_i8.data.assign(data, data + num_elements);
  } else if (tflite_tensor.type == TfLiteType::kTfLiteInt4) {
    size_t bytes = tflite_tensor.bytes;
    constexpr int kUint4Bits = 4;
    constexpr int kUint4ValuesPerUint8Value =
        std::numeric_limits<uint8_t>::digits / kUint4Bits;
    const size_t bytes_unpacked = bytes * kUint4ValuesPerUint8Value;
    weights_i8.data.resize(bytes_unpacked);
    tflite::tensor_utils::UnpackPackedIntToInt8(
        data, bytes_unpacked, /*bit_width=*/4, weights_i8.data.data());
  } else if (tflite_tensor.type == TfLiteType::kTfLiteInt2) {
    constexpr int kUint2Bits = 2;
    constexpr int kUint2ValuesPerUint8Value =
        std::numeric_limits<uint8_t>::digits / kUint2Bits;
    if (num_elements < 0 || num_elements > std::numeric_limits<int>::max()) {
      return absl::InvalidArgumentError(
          "INT2 weight element count is out of range for weights_sum_i.");
    }
    const size_t min_packed_bytes = DivideRoundUp<size_t>(
        static_cast<size_t>(num_elements), kUint2ValuesPerUint8Value);
    if (tflite_tensor.bytes < min_packed_bytes ||
        (num_elements > 0 && data == nullptr)) {
      return absl::InvalidArgumentError(
          "INT2 weight tensor buffer is too small or null for weights_sum_i.");
    }
    // Rows that cover whole bytes are summed without unpacking them, which
    // would take 4x the memory of the packed weights and most of the time.
    const int64_t row_elements = shape.o > 0 ? num_elements / shape.o : 0;
    if (weights_sum_i != nullptr && row_elements > 0 &&
        row_elements % kUint2ValuesPerUint8Value == 0) {
      *weights_sum_i = SumPackedInt2Rows(
          data, shape.o, row_elements / kUint2ValuesPerUint8Value);
      return absl::OkStatus();
    }
    weights_i8.data.resize(num_elements);
    tflite::tensor_utils::UnpackPackedIntToInt8(
        data, static_cast<int>(num_elements), kUint2Bits,
        weights_i8.data.data());
  } else {
    return absl::InternalError(
        "Only quantized int8, int4 and int2 FC weights are supported for src "
        "quantization.");
  }

  if (weights_sum_i != nullptr) {
    *weights_sum_i = GetWeightsAccumulatedInputChannels(weights_i8);
  } else {
    return absl::InternalError("weights_sum_i should not be nullptr.");
  }

  return absl::OkStatus();
}

}  // namespace

SharedMemoryManager::SharedMemoryManager(
    const GpuInfo& gpu_info, const CreateGpuModelInfo& create_info,
    std::unique_ptr<GraphAdapter> graph_adapter,
    CreateTensorFunc create_tensor_func, TfLiteContext* context,
    ValueIdToSharedTensorMap& buffer_id_to_spatial_tensor,
    ValueIdToSharedTensorMap& quant_param_id_to_spatial_tensor,
    bool has_prepacked_tflite_tensors,
    SerializationWeightCache* serialization_cache,
    bool madvise_original_tensors, bool experimental_int4_unpacking,
    bool experimental_int2_unpacking,
    CreateTensorFromDeviceBufferFunc create_tensor_from_device_buffer_func,
    MaybeBindTensorDataFunc maybe_bind_tensor_data_func,
    PackingLookupFunc packing_lookup_func,
    MaybeGetExternalBufferIdFunc maybe_get_external_buffer_id_func,
    DiscardTensorDataFunc discard_tensor_data_func)
    : gpu_info_(gpu_info),
      create_info_(create_info),
      graph_adapter_(std::move(graph_adapter)),
      create_tensor_func_(create_tensor_func),
      context_(context),
      buffer_id_to_spatial_tensor_(buffer_id_to_spatial_tensor),
      quant_param_id_to_spatial_tensor_(quant_param_id_to_spatial_tensor),
      has_prepacked_tflite_tensors_(has_prepacked_tflite_tensors),
      serialization_cache_(serialization_cache),
      madvise_original_tensors_(madvise_original_tensors),
      experimental_int4_unpacking_(experimental_int4_unpacking),
      experimental_int2_unpacking_(experimental_int2_unpacking),
      maybe_bind_tensor_data_func_(std::move(maybe_bind_tensor_data_func)),
      packing_lookup_func_(std::move(packing_lookup_func)),
      create_tensor_from_device_buffer_func_(
          std::move(create_tensor_from_device_buffer_func)),
      maybe_get_external_buffer_id_func_(
          std::move(maybe_get_external_buffer_id_func)),
      discard_tensor_data_func_(std::move(discard_tensor_data_func)) {
  next_const_tensor_id_ = quant_param_id_to_spatial_tensor_.size();
  data_type_ = DeduceDataTypeFromPrecision(create_info_.precision);
}

absl::Status SharedMemoryManager::TryRestoringSerializedTensor(
    const uint32_t global_tensor_id,
    std::unique_ptr<GpuSpatialTensor>& gpu_spatial_tensor) {
  if (!serialization_cache_) {
    return absl::FailedPreconditionError("Serialization is not supported.");
  }

  size_t page_adjusted_offset = 0;
  ReleaseDataCallback release_data_callback;
#if defined(__APPLE__)
  // TODO: b/421171145 - Evaluate non-Apple platforms to see if this is a
  // memory or init time improvement. At the very least, Web will need to
  // continue using the old path because it does not support mmaping.
  UnownedDataTensorDescriptor tensor_desc;
  ABSL_RETURN_IF_ERROR(serialization_cache_->LookUp(
      global_tensor_id, /*is_quantization_param_tensor=*/false, tensor_desc,
      page_adjusted_offset, release_data_callback));
#else
  TensorDescriptor tensor_desc;
  ABSL_RETURN_IF_ERROR(serialization_cache_->LookUp(
      global_tensor_id, /*is_quantization_param_tensor=*/false, tensor_desc));
#endif

  // If the tensor was prepacked and serialized previously, restore it from
  // the serialized data.
  return create_tensor_func_(tensor_desc, page_adjusted_offset,
                             std::move(release_data_callback),
                             gpu_spatial_tensor);
}

absl::Status SharedMemoryManager::TryStoringSerializedTensor(
    const uint32_t global_tensor_id, const TensorDescriptor& tensor_desc) {
  // If serialization is enabled, store the prepacked tensor descriptor.
  if (serialization_cache_ && serialization_cache_->IsReadyForInsert()) {
    ABSL_RETURN_IF_ERROR(serialization_cache_->Insert(
        global_tensor_id,
        /*is_quantization_param_tensor=*/false, tensor_desc));
    stored_serialized_source_tensor_ids_.push_back(global_tensor_id);
  }
  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateQuantizedInt8WeightsTensor(
    const ValueId& shared_tensor_id, const uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor, SharedConstTensor& shared_tensor,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  BHWC bhwc_shape = graph_adapter_->GetValueShape(shared_tensor_id);
  graph_adapter_->SetValueType(shared_tensor_id, DataType::kUint8);
  OHWI shape(bhwc_shape.b, bhwc_shape.h, bhwc_shape.w, bhwc_shape.c);

  WeightsDescription weights_desc = GetFullyConnectedInt8WeightsDesc(
      gpu_info_, shape,
      create_info_.hints.Check(ModelHints::kPreferTextureWeights));

  // WebGPU binds the packed weights as one storage buffer.
  if (gpu_info_.IsApiWebGpu()) {
    const TensorDescriptor packed_desc =
        GetTensorDescriptorsForWeightsLayout(shape, weights_desc)[0];
    ABSL_RETURN_IF_ERROR(packed_desc.CanCreateTensorWithShape(
        gpu_info_, packed_desc.GetBHWDCShape()))
        << "INT8 weights tensor " << shared_tensor_id << " with shape ["
        << shape.o << ", " << shape.h << ", " << shape.w << ", " << shape.i
        << "] is not supported on this WebGPU device.";
  }

  // ML Drift's optimal performance requires the weights to be arranged in a
  // certain layout, which is typically different from TFL flatbuffer's weight
  // layouts.
  // If the packed weight tensor was serialized previously, restore from it
  // directly.
  bool serialized_tensor_found =
      TryRestoringSerializedTensor(global_tensor_id, shared_tensor.weights)
          .ok();
  if (!serialized_tensor_found) {
    if (has_prepacked_tflite_tensors_) {
      // If the tflite tensor is prepacked, restore from it directly.
      ABSL_ASSIGN_OR_RETURN(shared_tensor.weights,
                            CreatePrepackedWeightsTensorFromTfliteTensor(
                                weights_desc, shape, tflite_tensor));
    } else {
      // If weights manager is set, we will utilize Gpu to pack (rearrange) the
      // weights; otherwise, we will pack the weights on CPU.
      if (weights_manager_) {
        uint32_t external_buffer_id =
            MaybeGetExternalBufferId(shared_tensor_id);
        weight_id_to_external_buffer_id_[shared_tensor_id] = external_buffer_id;
        weights_manager_->RegisterWeightsConversion(
            {shared_tensor_id}, weights_desc, shape, DataType::kInt8,
            tflite_tensor.data.int8, {}, {});

        auto weights_i8_tensor_desc =
            GetTensorDescriptorsForWeightsLayout(shape, weights_desc)[0];
        graph_adapter_->SetValueShapeAndType(
            shared_tensor_id, weights_i8_tensor_desc.GetBHWCShape(),
            weights_i8_tensor_desc.GetDataType());
        return absl::OkStatus();
      }
      uint32_t external_buffer_id = MaybeGetExternalBufferId(shared_tensor_id);
      if (!weights_manager_ && IsValidExternalBufferId(external_buffer_id)) {
        return absl::FailedPreconditionError(
            "Externalized weights are not supported without weights manager.");
      }
      TensorDescriptor weights_i8_td = GetInt8TensorDesc(
          gpu_info_, create_info_, shape, tflite_tensor.data.int8,
          is_weight_sum_i_required, weights_sum_i);
      ABSL_RETURN_IF_ERROR(create_tensor_func_(
          weights_i8_td, /*page_adjusted_offset=*/0,
          /*release_data_callback=*/nullptr, shared_tensor.weights));

      // If serialization is enabled, store the serialized tensor descriptor.
      ABSL_RETURN_IF_ERROR(
          TryStoringSerializedTensor(global_tensor_id, weights_i8_td));
    }
  }

  graph_adapter_->SetValueShapeAndType(
      shared_tensor_id, shared_tensor.weights->GetDescriptor().GetBHWCShape(),
      shared_tensor.weights->GetDescriptor().GetDataType());
  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateQuantizedInt4WeightsTensor(
    const ValueId& shared_tensor_id, const uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor, SharedConstTensor& shared_tensor,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  BHWC bhwc_shape = graph_adapter_->GetValueShape(shared_tensor_id);
  OHWI shape(bhwc_shape.b, bhwc_shape.h, bhwc_shape.w, bhwc_shape.c);

  WeightsDescription weights_desc = GetFullyConnectedInt4WeightsDesc(
      gpu_info_, shape,
      create_info_.hints.Check(ModelHints::kPreferTextureWeights));

  // If the tensor was serialized previously, restore from it directly.
  bool serialized_tensor_found =
      TryRestoringSerializedTensor(global_tensor_id, shared_tensor.weights)
          .ok();
  if (!serialized_tensor_found) {
    if (has_prepacked_tflite_tensors_) {
      // If the tflite tensor is prepacked, restore from it directly.
      ABSL_ASSIGN_OR_RETURN(shared_tensor.weights,
                            CreatePrepackedWeightsTensorFromTfliteTensor(
                                weights_desc, shape, tflite_tensor));
    } else {
      // If weights manager is set, we will utilize Gpu to pack (rearrange) the
      // weights; otherwise, we will pack the weights on CPU.
      // TODO(linchan): Support Int4 weights conversion on Gpu for unaligned
      // shapes.
      if (weights_manager_) {
        uint32_t external_buffer_id =
            MaybeGetExternalBufferId(shared_tensor_id);
        if (shape.i % 4 != 0 && IsValidExternalBufferId(external_buffer_id)) {
          return absl::FailedPreconditionError(
              "Externalized weights with unaligned input dimension (not "
              "divisible by 4) are not supported on GPU.");
        }
        if (shape.i % 4 == 0) {
          weight_id_to_external_buffer_id_[shared_tensor_id] =
              external_buffer_id;
          weights_manager_->RegisterWeightsConversion(
              {shared_tensor_id}, weights_desc, shape, DataType::kInt4,
              tflite_tensor.data.int8, {}, {});

          auto weights_i4_tensor_desc =
              GetTensorDescriptorsForWeightsLayout(shape, weights_desc)[0];
          graph_adapter_->SetValueShapeAndType(
              shared_tensor_id, weights_i4_tensor_desc.GetBHWCShape(),
              weights_i4_tensor_desc.GetDataType());
          return absl::OkStatus();
        }
      }
      // If the tensor is not prepacked, prepack it now.
      uint32_t external_buffer_id = MaybeGetExternalBufferId(shared_tensor_id);
      if (!weights_manager_ && IsValidExternalBufferId(external_buffer_id)) {
        return absl::FailedPreconditionError(
            "Externalized weights are not supported without weights manager.");
      }
      TensorDescriptor weights_i4_td = GetInt4TensorDesc(
          gpu_info_, create_info_, shape, tflite_tensor.data.int8,
          tflite_tensor.bytes, is_weight_sum_i_required, weights_sum_i,
          experimental_int4_unpacking_);
      ABSL_RETURN_IF_ERROR(create_tensor_func_(
          weights_i4_td, /*page_adjusted_offset=*/0,
          /*release_data_callback=*/nullptr, shared_tensor.weights));

      // If serialization is enabled, store the serialized tensor descriptor.
      ABSL_RETURN_IF_ERROR(
          TryStoringSerializedTensor(global_tensor_id, weights_i4_td));
    }
  }

  graph_adapter_->SetValueShapeAndType(
      shared_tensor_id,
      shared_tensor.GetWeights()->GetDescriptor().GetBHWCShape(),
      shared_tensor.GetWeights()->GetDescriptor().GetDataType());
  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateQuantizedInt2WeightsTensor(
    const ValueId& shared_tensor_id, const uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor, SharedConstTensor& shared_tensor,
    bool is_weight_sum_i_required,
    Tensor<Linear, DataType::kInt32>* weights_sum_i) {
  BHWC bhwc_shape = graph_adapter_->GetValueShape(shared_tensor_id);
  OHWI shape(bhwc_shape.b, bhwc_shape.h, bhwc_shape.w, bhwc_shape.c);

  WeightsDescription weights_desc = GetFullyConnectedInt2WeightsDesc(
      gpu_info_, shape,
      create_info_.hints.Check(ModelHints::kPreferTextureWeights));

  // If the tensor was serialized previously, restore from it directly.
  bool serialized_tensor_found =
      TryRestoringSerializedTensor(global_tensor_id, shared_tensor.weights)
          .ok();
  if (!serialized_tensor_found) {
    if (has_prepacked_tflite_tensors_) {
      // If the tflite tensor is prepacked, restore from it directly.
      ABSL_ASSIGN_OR_RETURN(shared_tensor.weights,
                            CreatePrepackedWeightsTensorFromTfliteTensor(
                                weights_desc, shape, tflite_tensor));
    } else {
      // If the tensor is not prepacked, prepack it now.
      if (weights_manager_) {
        uint32_t external_buffer_id =
            MaybeGetExternalBufferId(shared_tensor_id);
        weight_id_to_external_buffer_id_[shared_tensor_id] = external_buffer_id;
        weights_manager_->RegisterWeightsConversion(
            {shared_tensor_id}, weights_desc, shape, DataType::kInt2,
            tflite_tensor.data.int8, {}, {});

        auto weights_i2_tensor_desc =
            GetTensorDescriptorsForWeightsLayout(shape, weights_desc)[0];
        graph_adapter_->SetValueShapeAndType(
            shared_tensor_id, weights_i2_tensor_desc.GetBHWCShape(),
            weights_i2_tensor_desc.GetDataType());
        return absl::OkStatus();
      }
      uint32_t external_buffer_id = MaybeGetExternalBufferId(shared_tensor_id);
      if (!weights_manager_ && IsValidExternalBufferId(external_buffer_id)) {
        return absl::FailedPreconditionError(
            "Externalized weights are not supported without weights manager.");
      }
      TensorDescriptor weights_i2_td = GetInt2TensorDesc(
          gpu_info_, create_info_, shape, tflite_tensor.data.int8,
          tflite_tensor.bytes, is_weight_sum_i_required, weights_sum_i,
          experimental_int2_unpacking_);
      ABSL_RETURN_IF_ERROR(create_tensor_func_(
          weights_i2_td, /*page_adjusted_offset=*/0,
          /*release_data_callback=*/nullptr, shared_tensor.weights));

      // If serialization is enabled, store the serialized tensor descriptor.
      ABSL_RETURN_IF_ERROR(
          TryStoringSerializedTensor(global_tensor_id, weights_i2_td));
    }
  }

  graph_adapter_->SetValueShapeAndType(
      shared_tensor_id,
      shared_tensor.GetWeights()->GetDescriptor().GetBHWCShape(),
      shared_tensor.GetWeights()->GetDescriptor().GetDataType());
  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateAffineQuantizationParams(
    const ValueId& shared_tensor_id, uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors,
    const std::vector<uint32_t>& weight_consumers,
    const std::vector<bool>& consumer_needs_weight_sum_i, DataType data_type,
    const OHWI& weights_shape) {
  TfLiteAffineQuantization* quant_params =
      static_cast<TfLiteAffineQuantization*>(tflite_tensor.quantization.params);
  auto* shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);

  // Copy scales and zero points.
  std::vector<float> scales(
      quant_params->scale->data,
      quant_params->scale->data + quant_params->scale->size);
  std::vector<int> zero_points(
      quant_params->zero_point->data,
      quant_params->zero_point->data + quant_params->zero_point->size);
  if (zero_points.size() != scales.size()) {
    zero_points.resize(scales.size(), zero_points[0]);
  }

  Linear scale_shape(scales.size());
  // Scales that are denormal in FLOAT16 are normalized with powers of two,
  // which a MUL op after each consuming op undoes. That is only correct after
  // a quantized FullyConnected op without a bias, so the scales are rewritten
  // instead for other consumers, like the scales that stay denormal.
  //
  // The weights have one scale for each output channel, or a single scale for
  // all of them.
  const size_t output_channels = weights_shape.o;
  const bool has_scale_of_each_output_channel =
      output_channels > 0 &&
      (scales.size() == output_channels || scales.size() == 1);
  if (ShouldNormalizeDenormalFp16Scales(gpu_info_, create_info_) &&
      has_scale_of_each_output_channel &&
      std::all_of(weight_consumers.begin(), weight_consumers.end(),
                  [&](uint32_t op_id) {
                    return IsQuantizedFullyConnectedOpWithoutBias(
                        *graph_adapter_, op_id);
                  })) {
    std::vector<float> normalized_scales = scales;
    std::vector<float> output_multipliers =
        NormalizeDenormalFp16Scales(absl::MakeSpan(normalized_scales));
    if (!output_multipliers.empty()) {
      // The MUL op has a multiplier for each output channel, also if the
      // channels share a single scale.
      output_multipliers.resize(output_channels, output_multipliers[0]);
      // Either all the consumers get the MUL op or none: the graph adapter
      // rejects the first one if it doesn't support the MUL op.
      if (graph_adapter_->MultiplyOpOutputChannels(weight_consumers[0],
                                                   output_multipliers)) {
        for (size_t i = 1; i < weight_consumers.size(); ++i) {
          if (!graph_adapter_->MultiplyOpOutputChannels(weight_consumers[i],
                                                        output_multipliers)) {
            return absl::InternalError(
                "Could not apply the output multipliers of normalized weight "
                "scales to an op that shares the weights.");
          }
        }
        scales = std::move(normalized_scales);
        shared_tensor->scale_output_multipliers = std::move(output_multipliers);
        has_normalized_weight_scales_ = true;
      }
    }
  }
  RewriteDenormalScales(gpu_info_, create_info_, scales.data(), scales.size());

  shared_tensor->scale_global_tensor_id = ++next_const_tensor_id_;
  const uint32_t scale_global_id =
      shared_tensor->scale_global_tensor_id.value();
  ABSL_ASSIGN_OR_RETURN(
      ValueId scale_value_id,
      AddInputWithData(scale_global_id, scale_shape, weight_consumers[0],
                       scales.data(), data_type));
  // We refresh the shared_tensor pointer as the object could have been moved
  // after AddInputWithData() call added a scale tensor to the
  // buffer_id_to_spatial_tensor_.
  shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);
  (*external_tensors)[scale_value_id] = GlobalId::BuildParamId(scale_global_id);
  for (size_t i = 1; i < weight_consumers.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        ValueId extra_scale_id,
        AddInputNode(scale_global_id, BHWC(1, 1, 1, scale_shape.v),
                     weight_consumers[i], data_type));
    (*external_tensors)[extra_scale_id] =
        GlobalId::BuildParamId(scale_global_id);
  }

  shared_tensor->zero_point_global_tensor_id = ++next_const_tensor_id_;
  const uint32_t zp_global_id =
      shared_tensor->zero_point_global_tensor_id.value();
  Linear zero_point_shape(zero_points.size());
  ABSL_ASSIGN_OR_RETURN(
      ValueId zero_point_value_id,
      AddInputWithData(zp_global_id, zero_point_shape, weight_consumers[0],
                       zero_points.data(), data_type));
  shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);
  (*external_tensors)[zero_point_value_id] =
      GlobalId::BuildParamId(zp_global_id);
  for (size_t i = 1; i < weight_consumers.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        ValueId extra_zp_id,
        AddInputNode(zp_global_id, BHWC(1, 1, 1, zero_point_shape.v),
                     weight_consumers[i], data_type));
    (*external_tensors)[extra_zp_id] = GlobalId::BuildParamId(zp_global_id);
  }

  // Checks serialized cache for weights_sum_i if not already populated.
  size_t first_sum_i_idx = weight_consumers.size();
  for (size_t i = 0; i < consumer_needs_weight_sum_i.size(); ++i) {
    if (consumer_needs_weight_sum_i[i]) {
      first_sum_i_idx = i;
      break;
    }
  }
  if (first_sum_i_idx < weight_consumers.size()) {
    const uint32_t first_sum_op_id = weight_consumers[first_sum_i_idx];
    shared_tensor->weights_sum_i_global_tensor_id = ++next_const_tensor_id_;
    const uint32_t sum_i_global_id =
        shared_tensor->weights_sum_i_global_tensor_id.value();
    ValueId weights_sum_i_value_id;

    TensorDescriptor serialized_tensor_desc;
    bool serialized_tensor_found =
        serialization_cache_ &&
        serialization_cache_
            ->LookUp(sum_i_global_id,
                     /*is_quantization_param_tensor=*/true,
                     serialized_tensor_desc)
            .ok();

    if (serialized_tensor_found) {
      ABSL_ASSIGN_OR_RETURN(weights_sum_i_value_id,
                            AddInputWithData<int32_t>(
                                sum_i_global_id, scale_shape, first_sum_op_id,
                                nullptr, DataType::kInt32));
    } else if (weights_manager_) {
      BHWC scale_or_zero_point_shape = BHWC(
          1, 1, 1, tflite_tensor.dims->data[quant_params->quantized_dimension]);
      ABSL_ASSIGN_OR_RETURN(
          weights_sum_i_value_id,
          AddInputNode(sum_i_global_id, scale_or_zero_point_shape,
                       first_sum_op_id, DataType::kInt32));
      DataType src_data_type = DataType::kInt4;
      if (tflite_tensor.type == TfLiteType::kTfLiteInt8) {
        src_data_type = DataType::kInt8;
      } else if (tflite_tensor.type == TfLiteType::kTfLiteInt4) {
        src_data_type = DataType::kInt4;
      } else if (tflite_tensor.type == TfLiteType::kTfLiteInt2) {
        src_data_type = DataType::kInt2;
      }
      weights_manager_->RegisterWeightsSumIConversion(
          {weights_sum_i_value_id}, weights_shape, src_data_type,
          tflite_tensor.data.int8);
    } else {
      auto* weights_sum_i_data = shared_tensor->weights_sum_i.data.empty()
                                     ? nullptr
                                     : shared_tensor->weights_sum_i.data.data();
      absl::StatusOr<ValueId> status_or_value_id =
          AddInputWithData(sum_i_global_id, scale_shape, first_sum_op_id,
                           weights_sum_i_data, DataType::kInt32);

      // If the weights_sum_i is empty and there is no entry in the cache, we
      // will get an error when trying to add the input. In this case, we
      // should just skip adding the input.
      if (!status_or_value_id.ok()) {
        if (shared_tensor->weights_sum_i.data.empty()) {
          return absl::OkStatus();
        } else {
          return status_or_value_id.status();
        }
      }
      weights_sum_i_value_id = status_or_value_id.value();
    }
    shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);
    (*external_tensors)[weights_sum_i_value_id] =
        GlobalId::BuildParamId(sum_i_global_id);
    for (size_t i = first_sum_i_idx + 1; i < weight_consumers.size(); ++i) {
      if (!consumer_needs_weight_sum_i[i]) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(
          ValueId extra_sum_i_id,
          AddInputNode(sum_i_global_id, BHWC(1, 1, 1, scale_shape.v),
                       weight_consumers[i], DataType::kInt32));
      (*external_tensors)[extra_sum_i_id] =
          GlobalId::BuildParamId(sum_i_global_id);
    }
  }
  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateBlockwiseQuantizationParams(
    const ValueId& shared_tensor_id, uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors,
    const std::vector<uint32_t>& weight_consumers, DataType data_type) {
  TfLiteBlockwiseQuantization* quant_params =
      static_cast<TfLiteBlockwiseQuantization*>(
          tflite_tensor.quantization.params);
  if (quant_params == nullptr) {
    return absl::InternalError("Blockwise quantization params are null.");
  }
  if (quant_params->scale < 0 ||
      quant_params->scale >= context_->tensors_size) {
    return absl::InternalError("Invalid blockwise scale tensor index.");
  }

  auto* shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);
  int num_channels = tflite_tensor.dims->data[0];
  int num_blocks = tflite_tensor.dims->data[1] / quant_params->blocksize;
  size_t scale_size = num_channels * num_blocks;

  // Prepare scale data. The scales are copied, never rewritten in place: the
  // tensor data is the model buffer, which may be a read-only file view
  // (KeepModelBufferReadOnlyUntilWritten on Windows).
  float* scale_data = nullptr;
  TfLiteTensor* scale_tensor = &context_->tensors[quant_params->scale];
  std::vector<float> converted_scales;
  if (scale_tensor->type == kTfLiteFloat32) {
    converted_scales.assign(scale_tensor->data.f,
                            scale_tensor->data.f + scale_size);
    scale_data = converted_scales.data();
  } else if (scale_tensor->type == kTfLiteFloat16) {
    const auto* scale_f16 =
        reinterpret_cast<TfLiteFloat16*>(scale_tensor->data.f16);
    converted_scales.resize(scale_size);
    for (int i = 0; i < scale_size; ++i) {
      converted_scales[i] = fp16_ieee_to_fp32_value(scale_f16[i].data);
    }
    scale_data = converted_scales.data();
  } else {
    return absl::InternalError(
        absl::StrCat("Unimplemented scale dtype: ", scale_tensor->type));
  }
  RewriteDenormalScales(gpu_info_, create_info_, scale_data, scale_size);

  // Prepare zero point data when an explicit zero-point tensor is provided.
  // Symmetric blockwise weights set `zero_point < 0`, in which case downstream
  // kernels consume `weights_zero_point = nullptr` without a zero buffer.
  std::vector<int> zero_points;
  const int* zero_point_data = nullptr;
  if (quant_params->zero_point < context_->tensors_size &&
      quant_params->zero_point >= 0) {
    TfLiteTensor* zero_point_tensor =
        &context_->tensors[quant_params->zero_point];
    if (zero_point_tensor->type != kTfLiteInt32) {
      return absl::InternalError(absl::StrCat(
          "Unimplemented zero point dtype: ", zero_point_tensor->type,
          ". Only Int32 is supported."));
    }
    const int32_t* zp_data = zero_point_tensor->data.i32;
    if (zp_data == nullptr) {
      return absl::InternalError("Zero point tensor data is null.");
    }
    zero_points.resize(scale_size);
    int zp_size = zero_point_tensor->bytes / sizeof(int32_t);
    if (zp_size == 1) {
      std::fill(zero_points.begin(), zero_points.end(), zp_data[0]);
    } else if (zp_size == scale_size) {
      std::copy(zp_data, zp_data + scale_size, zero_points.begin());
    } else {
      return absl::InternalError(
          absl::StrCat("Invalid zero point tensor size: ", zp_size,
                       ", expected 1 or ", scale_size));
    }
    zero_point_data = zero_points.data();
  }

  const BHWC bhwc_scale_shape =
      BHWC(1, 1, DivideRoundUp(num_channels, 4), 4 * num_blocks);
  shared_tensor->scale_global_tensor_id = ++next_const_tensor_id_;
  const uint32_t scale_global_id =
      shared_tensor->scale_global_tensor_id.value();
  ABSL_ASSIGN_OR_RETURN(
      ValueId scale_value_id,
      AddScaleNodeWithData(scale_global_id, weight_consumers[0], scale_data,
                           data_type, num_channels, num_blocks));
  shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);
  (*external_tensors)[scale_value_id] = GlobalId::BuildParamId(scale_global_id);
  for (size_t i = 1; i < weight_consumers.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(ValueId extra_scale_id,
                          AddInputNode(scale_global_id, bhwc_scale_shape,
                                       weight_consumers[i], data_type));
    (*external_tensors)[extra_scale_id] =
        GlobalId::BuildParamId(scale_global_id);
  }

  if (zero_point_data != nullptr) {
    shared_tensor->zero_point_global_tensor_id = ++next_const_tensor_id_;
    const uint32_t zp_global_id =
        shared_tensor->zero_point_global_tensor_id.value();
    ABSL_ASSIGN_OR_RETURN(
        ValueId zero_point_value_id,
        AddScaleNodeWithData(zp_global_id, weight_consumers[0], zero_point_data,
                             data_type, num_channels, num_blocks));
    shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);
    (*external_tensors)[zero_point_value_id] =
        GlobalId::BuildParamId(zp_global_id);
    for (size_t i = 1; i < weight_consumers.size(); ++i) {
      ABSL_ASSIGN_OR_RETURN(ValueId extra_zp_id,
                            AddInputNode(zp_global_id, bhwc_scale_shape,
                                         weight_consumers[i], data_type));
      (*external_tensors)[extra_zp_id] = GlobalId::BuildParamId(zp_global_id);
    }
  }

  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateBlockwiseV2BatchedWeightsTensor(
    const ValueId& shared_tensor_id, const uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor, const OHWI& shape, bool oi_transposed,
    SharedConstTensor& shared_tensor) {
  // If the tensor was serialized previously, restore from it directly.
  bool serialized_tensor_found =
      TryRestoringSerializedTensor(global_tensor_id, shared_tensor.weights)
          .ok();
  if (!serialized_tensor_found) {
    if (has_prepacked_tflite_tensors_) {
      return absl::UnimplementedError(
          "Prepacked batched blockwise quantized weights are not supported.");
    }
    if (IsValidExternalBufferId(MaybeGetExternalBufferId(shared_tensor_id))) {
      return absl::UnimplementedError(
          "Externalized batched blockwise quantized weights are not "
          "supported.");
    }
    if (tflite_tensor.data.raw_const == nullptr) {
      return absl::FailedPreconditionError(
          "Batched blockwise quantized weights tensor has no data.");
    }
    if (shape.o <= 0 || shape.h <= 0 || shape.w <= 0 || shape.i <= 0) {
      return absl::InvalidArgumentError(
          "Batched blockwise quantized weights shape dimensions must be "
          "positive.");
    }
    constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
    int64_t num_elements = shape.o;
    const int dims[] = {shape.h, shape.w, shape.i};
    for (int dim : dims) {
      if (num_elements > kMaxElements / dim) {
        return absl::InvalidArgumentError(
            "Batched blockwise quantized weights element count exceeds "
            "supported limit.");
      }
      num_elements *= dim;
    }
    if (num_elements != tflite::NumElements(&tflite_tensor)) {
      return absl::InvalidArgumentError(
          "Batched blockwise quantized weights shape does not match tensor "
          "element count.");
    }
    const bool prefer_textures =
        create_info_.hints.Check(ModelHints::kPreferTextureWeights);
    WeightsDescription weights_desc;
    int bit_width = 8;
    switch (tflite_tensor.type) {
      case kTfLiteInt8:
        weights_desc =
            GetFullyConnectedInt8WeightsDesc(gpu_info_, shape, prefer_textures);
        break;
      case kTfLiteInt4:
        weights_desc =
            GetFullyConnectedInt4WeightsDesc(gpu_info_, shape, prefer_textures);
        bit_width = 4;
        break;
      case kTfLiteInt2:
        weights_desc =
            GetFullyConnectedInt2WeightsDesc(gpu_info_, shape, prefer_textures);
        bit_width = 2;
        break;
      default:
        return absl::InternalError(
            "Only quantized int8, int4, and int2 weights are supported.");
    }

    // The GPU can only rearrange weights that are stored in OHWI order (see
    // WeightsManager), so these are reordered and rearranged on the CPU.
    const int64_t required_bytes =
        bit_width == 8 ? num_elements
                       : (bit_width == 4 ? (num_elements + 1) / 2
                                         : (num_elements + 3) / 4);
    if (tflite_tensor.bytes < static_cast<size_t>(required_bytes)) {
      return absl::InvalidArgumentError(
          "Batched blockwise quantized weights buffer is too small.");
    }
    const int8_t* src = tflite_tensor.data.int8;
    std::vector<int8_t> unpacked;
    if (bit_width != 8) {
      unpacked.resize(num_elements);
      tflite::tensor_utils::UnpackPackedIntToInt8(
          tflite_tensor.data.int8, static_cast<int>(num_elements), bit_width,
          unpacked.data());
      src = unpacked.data();
    }
    Tensor<OHWI, DataType::kInt8> weights_i8;
    weights_i8.shape = shape;
    weights_i8.data.resize(num_elements);
    if (oi_transposed) {
      // [H, I, O] -> (O, H, 1, I), one [I, O] matrix at a time.
      for (int h = 0; h < shape.h; ++h) {
        const int8_t* src_matrix =
            src + static_cast<size_t>(h) * shape.i * shape.o;
        for (int o = 0; o < shape.o; ++o) {
          int8_t* dst_row = weights_i8.data.data() +
                            (static_cast<size_t>(o) * shape.h + h) * shape.i;
          for (int i = 0; i < shape.i; ++i) {
            dst_row[i] = src_matrix[static_cast<size_t>(i) * shape.o + o];
          }
        }
      }
    } else {
      // [H, O, I] -> (O, H, 1, I), copying each contiguous [I] row directly.
      for (int h = 0; h < shape.h; ++h) {
        const int8_t* src_matrix =
            src + static_cast<size_t>(h) * shape.o * shape.i;
        for (int o = 0; o < shape.o; ++o) {
          const int8_t* src_row = src_matrix + static_cast<size_t>(o) * shape.i;
          int8_t* dst_row = weights_i8.data.data() +
                            (static_cast<size_t>(o) * shape.h + h) * shape.i;
          std::copy_n(src_row, shape.i, dst_row);
        }
      }
    }
    TensorDescriptor weights_td =
        GetTensorDescriptorForWeightsLayout(weights_i8, weights_desc);
    ABSL_RETURN_IF_ERROR(create_tensor_func_(
        weights_td, /*page_adjusted_offset=*/0,
        /*release_data_callback=*/nullptr, shared_tensor.weights));

    // If serialization is enabled, store the serialized tensor descriptor.
    ABSL_RETURN_IF_ERROR(
        TryStoringSerializedTensor(global_tensor_id, weights_td));
  }

  graph_adapter_->SetValueShapeAndType(
      shared_tensor_id, shared_tensor.weights->GetDescriptor().GetBHWCShape(),
      shared_tensor.weights->GetDescriptor().GetDataType());
  return absl::OkStatus();
}

absl::StatusOr<uint32_t>
SharedMemoryManager::CreateBlockwiseV2QuantizationParam(
    Tensor<OHWI, DataType::kFloat32> values, DataType data_type) {
  TensorDescriptor tensor_desc =
      ScaleOrZeroPointToTensorDesc(gpu_info_, values, data_type);
  const uint32_t param_global_id = ++next_const_tensor_id_;
  auto [tensor_it, tensor_inserted] =
      quant_param_id_to_spatial_tensor_.try_emplace(param_global_id);
  if (!tensor_inserted) {
    return absl::InternalError("Could not insert an input tensor.");
  }
  ABSL_RETURN_IF_ERROR(create_tensor_func_(
      tensor_desc, /*page_adjusted_offset=*/0,
      /*release_data_callback=*/nullptr, tensor_it->second.weights));
  return param_global_id;
}

bool SharedMemoryManager::SupportsInt8Convolution(
    const ::litert::ml_drift::BlockwiseV2WeightsInfo& info,
    uint32_t consumer_op_id, bool is_streamed) const {
  // The int8 convolution takes one scale and zero point per output channel,
  // and weights_sum_i is computed from the weights on the host. Limited to
  // INT2 weights, the only ones validated on device so far. Streamed external
  // weights carry sentinel/null data pointers and skip weights_sum_i.
  if (is_streamed ||
      graph_adapter_->GetOpTypeName(consumer_op_id) !=
          ToString(OperationType::kFullyConnectedInt2) ||
      !info.has_zero_point || info.weights_shape.h != 1 ||
      info.scale_shape.h != 1 || info.scale_shape.i != 1) {
    return false;
  }
  const BHWC src_shape = graph_adapter_->GetOpFirstInputShape(consumer_op_id);
  return IsConvInt8Supported(create_info_, gpu_info_, src_shape);
}

bool SharedMemoryManager::RunsAsInt8Convolution(
    const ::litert::ml_drift::BlockwiseV2WeightsInfo& info,
    uint32_t consumer_op_id, bool is_streamed) const {
  if (!SupportsInt8Convolution(info, consumer_op_id, is_streamed)) {
    return false;
  }
  // Mirrors GpuModelBuilder::FullyConnectedInt2ExternalWeights(), which keeps
  // the FullyConnected kernel for small inputs. That kernel reads the zero
  // points as `scale * (q - zero_point)`, so a consumer must only get the
  // additive offsets when ML Drift picks the convolution for every precision.
  const BHWC src_shape = graph_adapter_->GetOpFirstInputShape(consumer_op_id);
  const BHWC dst_shape(src_shape.b, src_shape.h, src_shape.w,
                       info.weights_shape.o);
  return !IsFullyConnectedRecommended(gpu_info_, CalculationsPrecision::kF16,
                                      info.weights_shape, dst_shape) &&
         !IsFullyConnectedRecommended(gpu_info_, CalculationsPrecision::kF32,
                                      info.weights_shape, dst_shape);
}

absl::StatusOr<bool> SharedMemoryManager::EnsureBlockwiseV2Int8ConvParams(
    const TfLiteTensor& tflite_tensor,
    const ::litert::ml_drift::BlockwiseV2Params& params,
    const ::litert::ml_drift::BlockwiseV2WeightsInfo& info,
    SharedConstTensor& shared_tensor) {
  if (shared_tensor.conv_zero_point_global_tensor_id.has_value() &&
      shared_tensor.weights_sum_i_global_tensor_id.has_value()) {
    return true;
  }
  const int out_channels = info.weights_shape.o;
  const BHWC sum_i_bhwc_shape(1, 1, 1, out_channels);
  const bool need_conv_zp =
      !shared_tensor.conv_zero_point_global_tensor_id.has_value();
  const uint32_t candidate_sum_i_id =
      next_const_tensor_id_ + (need_conv_zp ? 2 : 1);

  TensorDescriptor serialized_tensor_desc;
  const bool is_serialized =
      serialization_cache_ &&
      serialization_cache_
          ->LookUp(candidate_sum_i_id,
                   /*is_quantization_param_tensor=*/true,
                   serialized_tensor_desc)
          .ok() &&
      serialized_tensor_desc.GetDataType() == DataType::kInt32 &&
      serialized_tensor_desc.GetBHWCShape() == sum_i_bhwc_shape;

  if (!is_serialized && (has_prepacked_tflite_tensors_ ||
                         tflite_tensor.data.raw_const == nullptr)) {
    return false;
  }

  std::unique_ptr<GpuSpatialTensor> weights_sum_i_gpu;
  TensorDescriptor weights_sum_i_desc;
  if (is_serialized) {
    ABSL_RETURN_IF_ERROR(create_tensor_func_(
        serialized_tensor_desc, /*page_adjusted_offset=*/0,
        /*release_data_callback=*/nullptr, weights_sum_i_gpu));
  } else {
    Tensor<Linear, DataType::kInt32> weights_sum_i;
    ABSL_RETURN_IF_ERROR(CalculateWeightsSumI(
        tflite_tensor, BHWC(out_channels, 1, 1, info.weights_shape.i),
        &weights_sum_i));
    weights_sum_i_desc = TensorDescriptor(
        DataType::kInt32, create_info_.storage_type, Layout::kLinear);
    weights_sum_i_desc.SetBHWCShape(sum_i_bhwc_shape);
    ABSL_RETURN_IF_ERROR(weights_sum_i_desc.UpdateToSupportedStorageType(
        gpu_info_, weights_sum_i_desc.GetBHWCShape()));
    weights_sum_i_desc.UploadData(weights_sum_i.data.data());
    ABSL_RETURN_IF_ERROR(create_tensor_func_(
        weights_sum_i_desc, /*page_adjusted_offset=*/0,
        /*release_data_callback=*/nullptr, weights_sum_i_gpu));
  }

  if (need_conv_zp) {
    Tensor<OHWI, DataType::kFloat32> offsets;
    offsets.shape = info.scale_shape;
    offsets.data = ::litert::ml_drift::ReadBlockwiseV2WeightsParam(
        tflite_tensor, *params.scale, info);
    RewriteDenormalScales(gpu_info_, create_info_, offsets.data.data(),
                          offsets.data.size());
    const std::vector<float> zero_points =
        ::litert::ml_drift::ReadBlockwiseV2WeightsParam(
            tflite_tensor, *params.zero_point, info);
    for (size_t i = 0; i < offsets.data.size(); ++i) {
      offsets.data[i] *= -zero_points[i];
    }
    const DataType data_type =
        quant_param_id_to_spatial_tensor_
            .at(*shared_tensor.zero_point_global_tensor_id)
            .GetWeights()
            ->GetDescriptor()
            .GetDataType();
    ABSL_ASSIGN_OR_RETURN(
        shared_tensor.conv_zero_point_global_tensor_id,
        CreateBlockwiseV2QuantizationParam(std::move(offsets), data_type));
  }

  const uint32_t weights_sum_i_global_id = ++next_const_tensor_id_;
  // weights_sum_i is computed on the host above and is never registered with
  // the weights manager, so nothing else caches it when the weights themselves
  // are converted on the GPU.
  if (!is_serialized && serialization_cache_ &&
      serialization_cache_->IsReadyForInsert()) {
    ABSL_RETURN_IF_ERROR(serialization_cache_->Insert(
        weights_sum_i_global_id,
        /*is_quantization_param_tensor=*/true, weights_sum_i_desc));
  }
  auto [tensor_it, tensor_inserted] =
      quant_param_id_to_spatial_tensor_.try_emplace(weights_sum_i_global_id);
  if (!tensor_inserted) {
    return absl::InternalError("Could not insert weights_sum_i tensor.");
  }
  tensor_it->second.weights = std::move(weights_sum_i_gpu);
  shared_tensor.weights_sum_i_global_tensor_id = weights_sum_i_global_id;
  return true;
}

absl::Status SharedMemoryManager::BindBlockwiseV2QuantizationParams(
    const TfLiteTensor& tflite_tensor, uint32_t consumer_op_id,
    bool is_streamed, SharedConstTensor& shared_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors) {
  // The params are bound with the shape and type they were created with.
  auto bind_param = [&](uint32_t param_global_id) -> absl::Status {
    const TensorDescriptor param_desc =
        quant_param_id_to_spatial_tensor_.at(param_global_id)
            .GetWeights()
            ->GetDescriptor();
    ABSL_ASSIGN_OR_RETURN(
        ValueId param_value_id,
        AddInputNode(param_global_id, param_desc.GetBHWCShape(), consumer_op_id,
                     param_desc.GetDataType()));
    (*external_tensors)[param_value_id] =
        GlobalId::BuildParamId(param_global_id);
    return absl::OkStatus();
  };
  ABSL_RETURN_IF_ERROR(bind_param(*shared_tensor.scale_global_tensor_id));
  if (!shared_tensor.zero_point_global_tensor_id.has_value()) {
    return absl::OkStatus();
  }

  // Only 2-D weights can run as an int8 convolution; their info doesn't depend
  // on `oi_transposed`.
  ::litert::ml_drift::BlockwiseV2Params params;
  ::litert::ml_drift::BlockwiseV2WeightsInfo info;
  bool runs_as_int8_convolution = false;
  if (tflite_tensor.dims != nullptr && tflite_tensor.dims->size == 2) {
    ABSL_ASSIGN_OR_RETURN(
        params, ::litert::ml_drift::GetBlockwiseV2Params(
                    context_->tensors, context_->tensors_size, tflite_tensor));
    ABSL_RETURN_IF_ERROR(::litert::ml_drift::GetBlockwiseV2WeightsInfo(
        tflite_tensor, params, &info));
    runs_as_int8_convolution =
        RunsAsInt8Convolution(info, consumer_op_id, is_streamed);
  }
  if (!runs_as_int8_convolution) {
    return bind_param(*shared_tensor.zero_point_global_tensor_id);
  }

  ABSL_ASSIGN_OR_RETURN(
      const bool has_conv_params,
      EnsureBlockwiseV2Int8ConvParams(tflite_tensor, params, info,
                                      shared_tensor));
  if (!has_conv_params) {
    return bind_param(*shared_tensor.zero_point_global_tensor_id);
  }
  ABSL_RETURN_IF_ERROR(
      bind_param(*shared_tensor.conv_zero_point_global_tensor_id));
  return bind_param(*shared_tensor.weights_sum_i_global_tensor_id);
}

absl::Status SharedMemoryManager::CreateBlockwiseV2QuantizationParams(
    uint32_t global_tensor_id, const TfLiteTensor& tflite_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors,
    const std::vector<uint32_t>& weight_consumers, DataType data_type,
    bool is_streamed, bool oi_transposed) {
  ABSL_ASSIGN_OR_RETURN(
      const ::litert::ml_drift::BlockwiseV2Params params,
      ::litert::ml_drift::GetBlockwiseV2Params(
          context_->tensors, context_->tensors_size, tflite_tensor));
  ::litert::ml_drift::BlockwiseV2WeightsInfo info;
  ABSL_RETURN_IF_ERROR(::litert::ml_drift::GetBlockwiseV2WeightsInfo(
      tflite_tensor, params, &info, oi_transposed));

  SharedConstTensor& shared_tensor =
      buffer_id_to_spatial_tensor_.at(global_tensor_id);
  // The zero points are uploaded as floats, as they may be fractional.
  Tensor<OHWI, DataType::kFloat32> scales;
  scales.shape = info.scale_shape;
  scales.data = ::litert::ml_drift::ReadBlockwiseV2WeightsParam(
      tflite_tensor, *params.scale, info);
  RewriteDenormalScales(gpu_info_, create_info_, scales.data.data(),
                        scales.data.size());
  ABSL_ASSIGN_OR_RETURN(
      shared_tensor.scale_global_tensor_id,
      CreateBlockwiseV2QuantizationParam(std::move(scales), data_type));
  if (params.zero_point != nullptr) {
    Tensor<OHWI, DataType::kFloat32> zero_points;
    zero_points.shape = info.scale_shape;
    zero_points.data = ::litert::ml_drift::ReadBlockwiseV2WeightsParam(
        tflite_tensor, *params.zero_point, info);
    ABSL_ASSIGN_OR_RETURN(
        shared_tensor.zero_point_global_tensor_id,
        CreateBlockwiseV2QuantizationParam(std::move(zero_points), data_type));
  }
  // When serialization caching is enabled, allocate and cache `conv_zero_point`
  // and `weights_sum_i` based on static support alone so quantization param IDs
  // stay invariant across input token counts (e.g., resizing `--max_num_tokens`
  // or switching between decode-only and prefill signatures).
  if (serialization_cache_ != nullptr && params.zero_point != nullptr &&
      tflite_tensor.dims != nullptr && tflite_tensor.dims->size == 2 &&
      std::any_of(weight_consumers.begin(), weight_consumers.end(),
                  [&](uint32_t consumer_op_id) {
                    return SupportsInt8Convolution(info, consumer_op_id,
                                                   is_streamed);
                  })) {
    ABSL_RETURN_IF_ERROR(
        EnsureBlockwiseV2Int8ConvParams(tflite_tensor, params, info,
                                        shared_tensor)
            .status());
  }
  for (uint32_t consumer_op_id : weight_consumers) {
    ABSL_RETURN_IF_ERROR(BindBlockwiseV2QuantizationParams(
        tflite_tensor, consumer_op_id, is_streamed, shared_tensor,
        external_tensors));
  }
  return absl::OkStatus();
}

absl::Status SharedMemoryManager::CreateQuantizedTensorWithScaleAndZeroPoint(
    const ValueId& shared_tensor_id, uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors,
    bool oi_transposed) {
  if (tflite_tensor.type != TfLiteType::kTfLiteInt8 &&
      tflite_tensor.type != TfLiteType::kTfLiteInt4 &&
      tflite_tensor.type != TfLiteType::kTfLiteInt2) {
    return absl::InternalError(
        "Only quantized int8, int4, and int2 weights are supported for "
        "sharing.");
  }

  BHWC shared_const_shape = graph_adapter_->GetValueShape(shared_tensor_id);
  OHWI weights_shape(shared_const_shape.b, shared_const_shape.h,
                     shared_const_shape.w, shared_const_shape.c);
  std::vector<uint32_t> weight_consumers =
      graph_adapter_->FindConsumerOps(shared_tensor_id);
  if (weight_consumers.empty()) {
    return absl::InternalError(
        "Expected to have at least one shared weight consumer.");
  }
  uint32_t fc_op_id = weight_consumers[0];
  DataType data_type = data_type_;
  if (data_type_ == DataType::kFloat32) {
    if (graph_adapter_->OpHasInputs(fc_op_id)) {
      DataType input_type = graph_adapter_->GetOpFirstInputType(fc_op_id);
      if (IsFloatType(input_type)) {
        data_type = input_type;
      }
    }
  }
  auto* shared_tensor = &buffer_id_to_spatial_tensor_.at(global_tensor_id);

  bool is_weight_sum_i_required = false;
  std::vector<bool> consumer_needs_weight_sum_i(weight_consumers.size(), false);
  uint32_t external_buffer_id = MaybeGetExternalBufferId(shared_tensor_id);
  bool is_streamed = IsValidExternalBufferId(external_buffer_id);
  // When weights are streamed, they have null data pointers
  // (tflite_tensor.data.int8 is null). Bypassing weights_sum_i calculation is
  // required to avoid dereferencing null data during initialization.
  if (!is_streamed) {
    for (size_t i = 0; i < weight_consumers.size(); ++i) {
      const uint32_t op_id = weight_consumers[i];
      if (graph_adapter_->GetOpTypeName(op_id) ==
              ToString(OperationType::kFullyConnectedInt8) ||
          graph_adapter_->GetOpTypeName(op_id) ==
              ToString(OperationType::kFullyConnectedInt4)) {
        const BHWC fc_src_shape = graph_adapter_->GetOpFirstInputShape(op_id);
        const bool is_conv_int8_supported =
            IsConvInt8Supported(create_info_, gpu_info_, fc_src_shape) &&
            tflite_tensor.quantization.type ==
                TfLiteQuantizationType::kTfLiteAffineQuantization;

        // In case of preparing weights (repacking and computing intermediate
        // constants like weights_sum_i) on Gpu, we always compute weights_sum_i
        // for quantized FullyConnected ops if weights_sum_i is supported.
        //
        // This improves performance for preparing weights on Gpu, because it
        // puts weight-repacking and weights_sum_i computations for LLM's shared
        // weights into one single InferenceContext:
        // * The Gpu memory allocation is reduced, because in the same
        //   InferenceContext, the SRC weights on Gpu can be reused between
        //   weight-repacking and weights_sum_i computations.
        // * The latency is reduced, because (1) saves time to allocate Gpu
        //   memory for the identical SRC weights in different
        //   InferenceContexts; (2) eliminates the latency to build and execute
        //   the second InferenceContext for LLMs' weights preparation, as the
        //   first InferenceContext for weights preparation already covers all
        //   the weights preparation requests.
        const bool is_conv_int8_recommended =
            IsConvInt8KernelRecommendedForFullyConnectedOp(
                create_info_, gpu_info_, fc_src_shape) ||
            weights_manager_;

        if (is_conv_int8_supported && is_conv_int8_recommended) {
          consumer_needs_weight_sum_i[i] = true;
          is_weight_sum_i_required = true;
        }
      }
    }
  }

  if (IsBlockwiseV2BatchedWeights(tflite_tensor,
                                  graph_adapter_->GetOpTypeName(fc_op_id))) {
    ABSL_RETURN_IF_ERROR(CreateBlockwiseV2BatchedWeightsTensor(
        shared_tensor_id, global_tensor_id, tflite_tensor, weights_shape,
        oi_transposed, *shared_tensor));
  } else if (tflite_tensor.type == TfLiteType::kTfLiteInt8) {
    ABSL_RETURN_IF_ERROR(CreateQuantizedInt8WeightsTensor(
        shared_tensor_id, global_tensor_id, tflite_tensor, *shared_tensor,
        is_weight_sum_i_required, &shared_tensor->weights_sum_i));
  } else if (tflite_tensor.type == TfLiteType::kTfLiteInt4) {
    ABSL_RETURN_IF_ERROR(CreateQuantizedInt4WeightsTensor(
        shared_tensor_id, global_tensor_id, tflite_tensor, *shared_tensor,
        is_weight_sum_i_required, &shared_tensor->weights_sum_i));
  } else if (tflite_tensor.type == TfLiteType::kTfLiteInt2) {
    ABSL_RETURN_IF_ERROR(CreateQuantizedInt2WeightsTensor(
        shared_tensor_id, global_tensor_id, tflite_tensor, *shared_tensor,
        is_weight_sum_i_required, &shared_tensor->weights_sum_i));
  }

  // moe_experts consumes its block scales as separate op inputs.
  if (std::all_of(weight_consumers.begin(), weight_consumers.end(),
                  [&](uint32_t op_id) {
                    return graph_adapter_->GetOpTypeName(op_id) ==
                           kMoeExpertsOpType;
                  })) {
    return absl::OkStatus();
  }

  if (tflite_tensor.quantization.type ==
      TfLiteQuantizationType::kTfLiteAffineQuantization) {
    return CreateAffineQuantizationParams(
        shared_tensor_id, global_tensor_id, tflite_tensor, external_tensors,
        weight_consumers, consumer_needs_weight_sum_i, data_type,
        weights_shape);
  } else if (tflite_tensor.quantization.type ==
             TfLiteQuantizationType::kTfLiteBlockwiseQuantization) {
    return CreateBlockwiseQuantizationParams(shared_tensor_id, global_tensor_id,
                                             tflite_tensor, external_tensors,
                                             weight_consumers, data_type);
  } else if (tflite_tensor.quantization.type ==
             TfLiteQuantizationType::kTfLiteBlockwiseQuantizationV2) {
    return CreateBlockwiseV2QuantizationParams(
        global_tensor_id, tflite_tensor, external_tensors, weight_consumers,
        data_type, is_streamed, oi_transposed);
  } else {
    return absl::UnimplementedError(
        "Only affine quantization is supported for the shared tensors.");
  }
}

template <typename InputDataType>
absl::StatusOr<ValueId> SharedMemoryManager::AddInputWithData(
    uint32_t global_tensor_id, const Linear& shape, uint32_t consumer_op_id,
    const InputDataType* data, DataType data_type) {
  auto [tensor_it, tensor_inserted] =
      quant_param_id_to_spatial_tensor_.try_emplace(global_tensor_id);
  if (!tensor_inserted) {
    return absl::InternalError("Could not insert an input tensor.");
  }

  ABSL_ASSIGN_OR_RETURN(ValueId local_value_id,
                        AddInputNode(global_tensor_id, BHWC(1, 1, 1, shape.v),
                                     consumer_op_id, data_type));

  if (data == nullptr) {
    TensorDescriptor serialized_tensor_desc;
    bool serialized_tensor_found =
        serialization_cache_ &&
        serialization_cache_
            ->LookUp(global_tensor_id,
                     /*is_quantization_param_tensor=*/true,
                     serialized_tensor_desc)
            .ok();
    if (serialized_tensor_found) {
      // If the tensor was prepacked and serialized previously, restore it from
      // the serialized data.
      ABSL_RETURN_IF_ERROR(create_tensor_func_(
          serialized_tensor_desc, /*page_adjusted_offset=*/0,
          /*release_data_callback=*/nullptr, tensor_it->second.weights));
      return local_value_id;
    } else {
      return absl::InvalidArgumentError(
          "Tensor was not found in the cache and the data pointer is null so "
          "there is nothing to upload.");
    }
  }

  TensorDescriptor tensor_desc =
      TensorDescriptor(data_type, create_info_.storage_type, Layout::kLinear);
  tensor_desc.SetBHWCShape(graph_adapter_->GetValueShape(local_value_id));
  ABSL_RETURN_IF_ERROR(tensor_desc.UpdateToSupportedStorageType(
      gpu_info_, tensor_desc.GetBHWCShape()));

  tensor_desc.UploadData(data);
  ABSL_RETURN_IF_ERROR(create_tensor_func_(
      tensor_desc, /*page_adjusted_offset=*/0,
      /*release_data_callback=*/nullptr, tensor_it->second.weights));

  // If serialization is enabled, store the prepacked tensor descriptor.
  if (!weights_manager_) {
    if (serialization_cache_ && serialization_cache_->IsReadyForInsert()) {
      ABSL_RETURN_IF_ERROR(serialization_cache_->Insert(
          global_tensor_id,
          /*is_quantization_param_tensor=*/true, tensor_desc));
      stored_serialized_param_tensor_ids_.push_back(global_tensor_id);
    }
  }

  return local_value_id;
}

template <typename InputDataType>
absl::StatusOr<ValueId> SharedMemoryManager::AddScaleNodeWithData(
    uint32_t global_tensor_id, uint32_t consumer_op_id,
    const InputDataType* data, DataType data_type, int num_channels,
    int num_blocks) {
  auto [tensor_it, tensor_inserted] =
      quant_param_id_to_spatial_tensor_.try_emplace(global_tensor_id);
  if (!tensor_inserted) {
    return absl::InternalError("Could not insert an input tensor.");
  }

  const OHWI shape = OHWI(num_channels, 1, 1, num_blocks);
  const BHWC bhwc_shape =
      BHWC(1, 1, DivideRoundUp(num_channels, 4), 4 * num_blocks);
  ABSL_ASSIGN_OR_RETURN(
      ValueId local_value_id,
      AddInputNode(global_tensor_id, bhwc_shape, consumer_op_id, data_type));

  Tensor<OHWI, DataType::kFloat32> scale_values;
  scale_values.data.resize(shape.DimensionsProduct());
  for (int i = 0; i < shape.DimensionsProduct(); ++i) {
    scale_values.data[i] = data[i];  // implicit cast of int8 -> fp32
  }
  scale_values.shape = shape;
  TensorDescriptor tensor_desc =
      ScaleOrZeroPointToTensorDesc(gpu_info_, scale_values, data_type);

  ABSL_RETURN_IF_ERROR(create_tensor_func_(
      tensor_desc, /*page_adjusted_offset=*/0,
      /*release_data_callback=*/nullptr, tensor_it->second.weights));
  return local_value_id;
}

absl::StatusOr<ValueId> SharedMemoryManager::AddInputNode(
    uint32_t global_tensor_id, const BHWC& shape, uint32_t consumer_op_id,
    DataType data_type) {
  return graph_adapter_->AddConstantInput(global_tensor_id, shape, data_type,
                                          consumer_op_id);
}

absl::Status SharedMemoryManager::RetrieveTensorWithScaleAndZeroPoint(
    const ValueId& shared_tensor_id, uint32_t global_tensor_id,
    const TfLiteTensor& tflite_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors) {
  auto& shared_tensor = buffer_id_to_spatial_tensor_.at(global_tensor_id);
  BHWC shared_const_shape = graph_adapter_->GetValueShape(shared_tensor_id);

  std::vector<uint32_t> weight_consumers =
      graph_adapter_->FindConsumerOps(shared_tensor_id);

  if (weight_consumers.empty()) {
    return absl::InternalError(
        "Expected to have at least one weights consumer.");
  }
  if (std::all_of(weight_consumers.begin(), weight_consumers.end(),
                  [&](uint32_t op_id) {
                    return graph_adapter_->GetOpTypeName(op_id) ==
                           kMoeExpertsOpType;
                  })) {
    if (weights_manager_ &&
        !IsMoeExpertsBlockScales(*graph_adapter_, shared_tensor_id,
                                 tflite_tensor)) {
      OHWI shape(shared_const_shape.b, shared_const_shape.h,
                 shared_const_shape.w, shared_const_shape.c);
      WeightsDescription weights_desc =
          tflite_tensor.type == kTfLiteInt2
              ? GetFullyConnectedInt2WeightsDesc(
                    gpu_info_, shape,
                    create_info_.hints.Check(ModelHints::kPreferTextureWeights))
          : tflite_tensor.type == kTfLiteInt4
              ? GetFullyConnectedInt4WeightsDesc(
                    gpu_info_, shape,
                    create_info_.hints.Check(ModelHints::kPreferTextureWeights))
              : GetFullyConnectedInt8WeightsDesc(
                    gpu_info_, shape,
                    create_info_.hints.Check(
                        ModelHints::kPreferTextureWeights));
      auto weights_int_tensor_desc =
          GetTensorDescriptorsForWeightsLayout(shape, weights_desc)[0];
      graph_adapter_->SetValueShapeAndType(
          shared_tensor_id, weights_int_tensor_desc.GetBHWCShape(),
          weights_int_tensor_desc.GetDataType());
    } else {
      auto* weights = shared_tensor.GetWeights();
      graph_adapter_->SetValueShapeAndType(
          shared_tensor_id,
          BHWC(weights->Batch(), weights->Height(), weights->Width(),
               weights->Channels()),
          weights->GetDescriptor().GetDataType());
    }
    return absl::OkStatus();
  }
  if (!shared_tensor.scale_global_tensor_id.has_value()) {
    return absl::InternalError("Expected scale tensor id to be set.");
  }
  // Streamed external weights carry sentinel/null data pointers, so blockwise
  // v2 consumers of them never run as int8 convolutions.
  const bool is_streamed =
      IsValidExternalBufferId(MaybeGetExternalBufferId(shared_tensor_id));
  for (uint32_t fc_op_id : weight_consumers) {
    DataType data_type = data_type_;
    if (data_type_ == DataType::kFloat32) {
      if (graph_adapter_->OpHasInputs(fc_op_id)) {
        data_type = graph_adapter_->GetOpFirstInputType(fc_op_id);
      }
    }
    bool is_weight_sum_i_required = false;
    if (graph_adapter_->GetOpTypeName(fc_op_id) ==
            ToString(OperationType::kFullyConnectedInt8) ||
        graph_adapter_->GetOpTypeName(fc_op_id) ==
            ToString(OperationType::kFullyConnectedInt4)) {
      const BHWC fc_src_shape = graph_adapter_->GetOpFirstInputShape(fc_op_id);
      const bool is_conv_int8_supported =
          IsConvInt8Supported(create_info_, gpu_info_, fc_src_shape) &&
          tflite_tensor.quantization.type ==
              TfLiteQuantizationType::kTfLiteAffineQuantization;
      is_weight_sum_i_required = is_conv_int8_supported &&
                                 IsConvInt8KernelRecommendedForFullyConnectedOp(
                                     create_info_, gpu_info_, fc_src_shape);
    }

    if (tflite_tensor.quantization.type ==
        TfLiteQuantizationType::kTfLiteAffineQuantization) {
      if (!shared_tensor.zero_point_global_tensor_id.has_value()) {
        return absl::InternalError("Expected zero point tensor id to be set.");
      }
      TfLiteAffineQuantization* quant_params =
          static_cast<TfLiteAffineQuantization*>(
              tflite_tensor.quantization.params);
      BHWC scale_or_zero_point_shape = BHWC(
          1, 1, 1, tflite_tensor.dims->data[quant_params->quantized_dimension]);

      // The shared scales were normalized for the ops that consumed them
      // first, so the output of this op needs the same multipliers.
      if (!shared_tensor.scale_output_multipliers.empty()) {
        if (!IsQuantizedFullyConnectedOpWithoutBias(*graph_adapter_,
                                                    fc_op_id) ||
            !graph_adapter_->MultiplyOpOutputChannels(
                fc_op_id, shared_tensor.scale_output_multipliers)) {
          return absl::FailedPreconditionError(
              absl::StrCat("The normalized weight scales are shared with a ",
                           graph_adapter_->GetOpTypeName(fc_op_id),
                           " op, whose output can't be multiplied to undo the "
                           "normalization."));
        }
        has_normalized_weight_scales_ = true;
      }

      ABSL_ASSIGN_OR_RETURN(
          ValueId scale_value_id,
          AddInputNode(shared_tensor.scale_global_tensor_id.value(),
                       scale_or_zero_point_shape, fc_op_id, data_type));
      (*external_tensors)[scale_value_id] =
          GlobalId::BuildParamId(shared_tensor.scale_global_tensor_id.value());

      ABSL_ASSIGN_OR_RETURN(
          ValueId zero_point_value_id,
          AddInputNode(shared_tensor.zero_point_global_tensor_id.value(),
                       scale_or_zero_point_shape, fc_op_id, data_type));
      (*external_tensors)[zero_point_value_id] = GlobalId::BuildParamId(
          shared_tensor.zero_point_global_tensor_id.value());

      if (is_weight_sum_i_required) {
        if (shared_tensor.weights_sum_i_global_tensor_id.has_value()) {
          // If the weights_sum_i is already populated, call AddInputNode() for
          // it.
          ABSL_ASSIGN_OR_RETURN(
              ValueId weights_sum_i_value_id,
              AddInputNode(shared_tensor.weights_sum_i_global_tensor_id.value(),
                           scale_or_zero_point_shape, fc_op_id,
                           DataType::kInt32));
          (*external_tensors)[weights_sum_i_value_id] = GlobalId::BuildParamId(
              shared_tensor.weights_sum_i_global_tensor_id.value());
        } else {
          // If the weights_sum_i is not already populated, and we can support,
          // create it here. This can happen in the case the shared weight
          // creator was an op that didn't support weights_sum_i.
          shared_tensor.weights_sum_i_global_tensor_id =
              ++next_const_tensor_id_;

          ValueId weights_sum_i_value_id;
          if (weights_manager_) {
            ABSL_ASSIGN_OR_RETURN(
                weights_sum_i_value_id,
                AddInputNode(
                    shared_tensor.weights_sum_i_global_tensor_id.value(),
                    scale_or_zero_point_shape, fc_op_id, DataType::kInt32));

            OHWI weights_shape =
                OHWI(shared_const_shape.b, shared_const_shape.h,
                     shared_const_shape.w, shared_const_shape.c);
            DataType src_data_type = DataType::kInt4;
            if (tflite_tensor.type == TfLiteType::kTfLiteInt8) {
              src_data_type = DataType::kInt8;
            } else if (tflite_tensor.type == TfLiteType::kTfLiteInt4) {
              src_data_type = DataType::kInt4;
            } else if (tflite_tensor.type == TfLiteType::kTfLiteInt2) {
              src_data_type = DataType::kInt2;
            }
            weights_manager_->RegisterWeightsSumIConversion(
                {weights_sum_i_value_id}, weights_shape, src_data_type,
                tflite_tensor.data.int8);

          } else {
            if (shared_tensor.weights_sum_i.data.empty()) {
              // Check if serialized or need to calculate.
              TensorDescriptor serialized_tensor_desc;
              bool serialized_tensor_found =
                  serialization_cache_ &&
                  serialization_cache_
                      ->LookUp(
                          shared_tensor.weights_sum_i_global_tensor_id.value(),
                          /*is_quantization_param_tensor=*/true,
                          serialized_tensor_desc)
                      .ok();
              // If we do not have the weights_sum_i cached in RAM and it was
              // not serialized, calculate it here.
              if (!serialized_tensor_found) {
                ABSL_RETURN_IF_ERROR(
                    CalculateWeightsSumI(tflite_tensor, shared_const_shape,
                                         &shared_tensor.weights_sum_i));
              }
            }
            auto* weights_sum_i_data =
                (shared_tensor.weights_sum_i.data.empty())
                    ? nullptr
                    : shared_tensor.weights_sum_i.data.data();
            Linear weights_sum_i_shape = Linear(
                tflite_tensor.dims->data[quant_params->quantized_dimension]);
            absl::StatusOr<ValueId> status_or_value_id = AddInputWithData(
                shared_tensor.weights_sum_i_global_tensor_id.value(),
                weights_sum_i_shape, fc_op_id, weights_sum_i_data,
                DataType::kInt32);
            if (!status_or_value_id.ok()) {
              return status_or_value_id.status();
            }
            weights_sum_i_value_id = status_or_value_id.value();
          }
          (*external_tensors)[weights_sum_i_value_id] = GlobalId::BuildParamId(
              shared_tensor.weights_sum_i_global_tensor_id.value());
        }
      }
    } else if (tflite_tensor.quantization.type ==
               TfLiteQuantizationType::kTfLiteBlockwiseQuantization) {
      TfLiteBlockwiseQuantization* quant_params =
          static_cast<TfLiteBlockwiseQuantization*>(
              tflite_tensor.quantization.params);
      BHWC bhwc_shape =
          BHWC(1, 1, DivideRoundUp(tflite_tensor.dims->data[0], 4),
               4 * tflite_tensor.dims->data[1] / quant_params->blocksize);

      ABSL_ASSIGN_OR_RETURN(
          ValueId scale_value_id,
          AddInputNode(shared_tensor.scale_global_tensor_id.value(), bhwc_shape,
                       fc_op_id, data_type));
      (*external_tensors)[scale_value_id] =
          GlobalId::BuildParamId(shared_tensor.scale_global_tensor_id.value());

      if (shared_tensor.zero_point_global_tensor_id.has_value()) {
        ABSL_ASSIGN_OR_RETURN(
            ValueId zero_point_value_id,
            AddInputNode(shared_tensor.zero_point_global_tensor_id.value(),
                         bhwc_shape, fc_op_id, data_type));
        (*external_tensors)[zero_point_value_id] = GlobalId::BuildParamId(
            shared_tensor.zero_point_global_tensor_id.value());
      }
    } else if (tflite_tensor.quantization.type ==
               TfLiteQuantizationType::kTfLiteBlockwiseQuantizationV2) {
      // The scale and zero point tensors were created for the first signature.
      ABSL_RETURN_IF_ERROR(BindBlockwiseV2QuantizationParams(
          tflite_tensor, fc_op_id, is_streamed, shared_tensor,
          external_tensors));
    } else {
      return absl::UnimplementedError(
          "Only affine quantization is supported for the shared tensors.");
    }
  }

  // Weights that were rearranged on the CPU already exist; the others may
  // still be pending in the weights manager.
  if (weights_manager_ &&
      !IsBlockwiseV2BatchedWeights(
          tflite_tensor, graph_adapter_->GetOpTypeName(weight_consumers[0]))) {
    OHWI shape(shared_const_shape.b, shared_const_shape.h, shared_const_shape.w,
               shared_const_shape.c);
    WeightsDescription weights_desc;
    switch (tflite_tensor.type) {
      case kTfLiteInt8:
        weights_desc = GetFullyConnectedInt8WeightsDesc(
            gpu_info_, shape,
            create_info_.hints.Check(ModelHints::kPreferTextureWeights));
        break;
      case kTfLiteInt4:
        weights_desc = GetFullyConnectedInt4WeightsDesc(
            gpu_info_, shape,
            create_info_.hints.Check(ModelHints::kPreferTextureWeights));
        break;
      case kTfLiteInt2:
        weights_desc = GetFullyConnectedInt2WeightsDesc(
            gpu_info_, shape,
            create_info_.hints.Check(ModelHints::kPreferTextureWeights));
        break;
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported tensor type in SharedMemoryManager for "
                         "the FullyConnected op: ",
                         tflite_tensor.type));
    }
    auto weights_int_tensor_desc =
        GetTensorDescriptorsForWeightsLayout(shape, weights_desc)[0];
    graph_adapter_->SetValueShapeAndType(shared_tensor_id,
                                         weights_int_tensor_desc.GetBHWCShape(),
                                         weights_int_tensor_desc.GetDataType());
  } else {
    auto* weights = shared_tensor.GetWeights();
    graph_adapter_->SetValueShapeAndType(
        shared_tensor_id,
        BHWC(weights->Batch(), weights->Height(), weights->Width(),
             weights->Channels()),
        weights->GetDescriptor().GetDataType());
  }
  return absl::OkStatus();
}
absl::Status SharedMemoryManager::MaybeBindTensorData(
    const ::litert::ml_drift::SharedTfliteTensor& shared_tflite_tensor,
    TfLiteTensor& tensor) {
  if (!maybe_bind_tensor_data_func_) {
    return absl::OkStatus();
  }
  return maybe_bind_tensor_data_func_(shared_tflite_tensor, tensor);
}

absl::Status SharedMemoryManager::DiscardTensorData(
    const ::litert::ml_drift::SharedTfliteTensor& shared_tflite_tensor) {
  if (!discard_tensor_data_func_) {
    return absl::OkStatus();
  }
  return discard_tensor_data_func_(shared_tflite_tensor);
}

uint32_t SharedMemoryManager::ResolveEffectiveGlobalId(
    uint32_t base_global_id,
    const SharedConstTensor::RepresentationKey& representation) const {
  // Keep `base_global_id` directly for default consumer modes (preserving
  // SerializationWeightCache keys and existing test expectations) whenever the
  // slot is empty or already holds the same representation.
  if (!representation.dequant_forced && !representation.layout.has_value()) {
    auto it = buffer_id_to_spatial_tensor_.find(base_global_id);
    if (it == buffer_id_to_spatial_tensor_.end() ||
        (it->second.base_global_id == base_global_id &&
         it->second.representation == representation)) {
      return base_global_id;
    }
  }

  // Non-default modes (`dequant_forced` or explicit `layout`, e.g., `kLinear`)
  // or conflicting representations use a deterministic high-bit ID in
  // `[0x80000000, 0xFFFFFFFF]` disjoint from non-negative FlatBuffer buffer
  // IDs.
  const uint32_t mode_bits =
      (representation.dequant_forced ? 1u : 0u) |
      (representation.oi_transposed ? 2u : 0u) |
      (representation.is_moe_block_scales ? 4u : 0u) |
      ((representation.layout.has_value()
            ? static_cast<uint32_t>(*representation.layout) + 1u
            : 0u)
       << 3);
  uint32_t h = base_global_id ^ 0x9e3779b9u;
  h ^= mode_bits * 0x85ebca6bu;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  uint32_t candidate = 0x80000000u | (h & 0x7fffffffu);
  while (true) {
    auto it = buffer_id_to_spatial_tensor_.find(candidate);
    if (it == buffer_id_to_spatial_tensor_.end() ||
        (it->second.base_global_id == base_global_id &&
         it->second.representation == representation)) {
      return candidate;
    }
    candidate = 0x80000000u | ((candidate + 1u) & 0x7fffffffu);
  }
}

absl::Status SharedMemoryManager::CreateSharedTensor(
    const ValueId& shared_tensor_id, uint32_t global_tensor_id,
    const ::litert::ml_drift::SharedTfliteTensor& shared_tflite_tensor,
    std::unique_ptr<GpuSpatialTensor>& gpu_spatial_tensor,
    absl::flat_hash_map<ValueId, GlobalId>* external_tensors) {
  // Weights tensor is quantized and should be uploaded to GPU quantized, go
  // ahead to the early exit.
  if (shared_tflite_tensor.tflite_tensor_id >= context_->tensors_size) {
    return absl::OutOfRangeError("Tensor index is out of range.");
  }
  TfLiteTensor& tensor =
      context_->tensors[shared_tflite_tensor.tflite_tensor_id];
  ABSL_RETURN_IF_ERROR(MaybeBindTensorData(shared_tflite_tensor, tensor));
  if (IsMoeExpertsBlockScales(*graph_adapter_, shared_tensor_id, tensor) &&
      !shared_tflite_tensor.dequant_forced) {
    return CreateMoeExpertsBlockScaleTensor(shared_tensor_id, global_tensor_id,
                                            tensor, gpu_spatial_tensor);
  }
  if ((tensor.quantization.type ==
           TfLiteQuantizationType::kTfLiteAffineQuantization ||
       tensor.quantization.type ==
           TfLiteQuantizationType::kTfLiteBlockwiseQuantization ||
       tensor.quantization.type ==
           TfLiteQuantizationType::kTfLiteBlockwiseQuantizationV2 ||
       IsMoeExpertsWeights(*graph_adapter_, shared_tensor_id)) &&
      !shared_tflite_tensor.dequant_forced) {
    return CreateQuantizedTensorWithScaleAndZeroPoint(
        shared_tensor_id, global_tensor_id, tensor, external_tensors,
        shared_tflite_tensor.oi_transposed);
  }

  // If weights tensor is quantized, dequantize it. Otherwise it is float and we
  // just grab the pointer.
  std::vector<float> dequantized_weight;
  float* weights_data_ptr = tensor.data.f;
  if (tensor.quantization.type ==
          TfLiteQuantizationType::kTfLiteAffineQuantization &&
      shared_tflite_tensor.dequant_forced) {
    dequantized_weight.resize(tflite::NumElements(&tensor));
    ::litert::ml_drift::CopyData(tensor, &dequantized_weight[0]);
    weights_data_ptr = dequantized_weight.data();
  } else if ((tensor.quantization.type ==
                  TfLiteQuantizationType::kTfLiteBlockwiseQuantization ||
              tensor.quantization.type ==
                  TfLiteQuantizationType::kTfLiteBlockwiseQuantizationV2) &&
             shared_tflite_tensor.dequant_forced) {
    return absl::UnimplementedError(
        "Enforce dequant Block-wise quantized weights is not supported yet.");
  }

  // Initialize tensor descriptor and upload data.
  BHWC value_shape = graph_adapter_->GetValueShape(shared_tensor_id);
  DataType data_type =
      shared_tflite_tensor.dequant_forced
          ? data_type_
          : graph_adapter_->ResolveSharedTensorType(shared_tensor_id,
                                                    data_type_);
  ml_drift::TensorDescriptor tensor_desc;
  // Linear layout is forced for shared bias tensors. For other shared tensors,
  // prefer HWC when batch is 1 to avoid external tensor descriptors that carry
  // an unnecessary batch axis.
  Layout layout = shared_tflite_tensor.layout.has_value()
                      ? shared_tflite_tensor.layout.value()
                      : (value_shape.b == 1 ? Layout::kHWC : Layout::kBHWC);
  BHWC shape =
      layout == Layout::kLinear ? BHWC(1, 1, 1, value_shape.c) : value_shape;
  tensor_desc =
      ml_drift::TensorDescriptor(data_type, create_info_.storage_type, layout);
  tensor_desc.SetBHWCShape(shape);

  graph_adapter_->SetValueType(shared_tensor_id, tensor_desc.GetDataType());
  ABSL_RETURN_IF_ERROR(tensor_desc.UpdateToSupportedStorageType(
      gpu_info_, tensor_desc.GetBHWCShape()));
  absl::Status device_status = TryCreateTensorFromDeviceBuffer(
      shared_tflite_tensor, tensor_desc, gpu_spatial_tensor);
  if (device_status.ok()) {
    return absl::OkStatus();
  }

  graph_adapter_->UploadTensorData(tensor, weights_data_ptr, tensor_desc);
  return create_tensor_func_(tensor_desc, /*page_adjusted_offset=*/0,
                             /*release_data_callback=*/nullptr,
                             gpu_spatial_tensor);
}

absl::Status SharedMemoryManager::CreateMoeExpertsBlockScaleTensor(
    const ValueId& shared_tensor_id, const uint32_t global_tensor_id,
    const TfLiteTensor& tensor,
    std::unique_ptr<GpuSpatialTensor>& gpu_spatial_tensor) {
  // The scale tensor is [out_channels, experts, 1, blocks_per_row]; it is
  // converted to the same GPU layout the moe_experts kernel builds for
  // per-subgraph scales (ScaleOrZeroPointToTensorDesc), but only once here, so
  // every subgraph reads the same GPU tensor and no host copy is kept.
  if (tensor.dims == nullptr || tensor.dims->size != 4) {
    return absl::InvalidArgumentError(
        "moe_experts block scales must be 4-D [out_channels, experts, 1, "
        "blocks].");
  }

  // Like the quantized weights, restore the converted scales from the
  // serialization cache when they were stored there before, so they are not
  // converted on the CPU at every initialization. On Apple platforms the cached
  // data is mapped into the GPU tensor without a copy, so the scales are also
  // not charged to the process footprint; on other platforms it is uploaded
  // into a GPU-owned tensor (see TryRestoringSerializedTensor).
  //
  // The scales are a regular constant tensor (their own TFLite buffer), so the
  // cache entry is keyed by that buffer's global id in the source-tensor id
  // space, like any other weight, and cannot collide with the quantization
  // parameter ids (is_quantization_param_tensor = true).
  if (TryRestoringSerializedTensor(global_tensor_id, gpu_spatial_tensor).ok()) {
    const TensorDescriptor& restored_desc = gpu_spatial_tensor->GetDescriptor();
    graph_adapter_->SetValueShapeAndType(shared_tensor_id,
                                         restored_desc.GetBHWCShape(),
                                         restored_desc.GetDataType());
    return absl::OkStatus();
  }

  Tensor<OHWI, DataType::kFloat32> scales;
  scales.shape = OHWI(tensor.dims->data[0], tensor.dims->data[1],
                      tensor.dims->data[2], tensor.dims->data[3]);
  const int64_t num_elements = tflite::NumElements(&tensor);
  if (num_elements != scales.shape.DimensionsProduct()) {
    return absl::InternalError("moe_experts block scale size mismatch.");
  }
  scales.data.resize(num_elements);
  if (tensor.type == kTfLiteFloat32) {
    std::copy(tensor.data.f, tensor.data.f + num_elements, scales.data.begin());
  } else if (tensor.type == kTfLiteFloat16) {
    const auto* scale_f16 = reinterpret_cast<TfLiteFloat16*>(tensor.data.f16);
    for (int64_t i = 0; i < num_elements; ++i) {
      scales.data[i] = fp16_ieee_to_fp32_value(scale_f16[i].data);
    }
  } else {
    return absl::UnimplementedError(
        absl::StrCat("Unimplemented moe_experts scale dtype: ", tensor.type));
  }
  RewriteDenormalScales(gpu_info_, create_info_, scales.data.data(),
                        num_elements);

  // Match the data type the kernel uses for a per-subgraph scale tensor: the
  // inference precision (f16 scales under F16 precision), refined by the op's
  // activation type only under F32 precision, as for the other shared weights.
  DataType data_type = data_type_;
  if (data_type_ == DataType::kFloat32) {
    const std::vector<uint32_t> consumers =
        graph_adapter_->FindConsumerOps(shared_tensor_id);
    if (!consumers.empty() && graph_adapter_->OpHasInputs(consumers[0])) {
      const DataType input_type =
          graph_adapter_->GetOpFirstInputType(consumers[0]);
      if (IsFloatType(input_type)) {
        data_type = input_type;
      }
    }
  }
  TensorDescriptor tensor_desc =
      ScaleOrZeroPointToTensorDesc(gpu_info_, scales, data_type);
  graph_adapter_->SetValueShapeAndType(
      shared_tensor_id, tensor_desc.GetBHWCShape(), tensor_desc.GetDataType());
  ABSL_RETURN_IF_ERROR(create_tensor_func_(tensor_desc,
                                           /*page_adjusted_offset=*/0,
                                           /*release_data_callback=*/nullptr,
                                           gpu_spatial_tensor));

  // If serialization is enabled, store the converted scales.
  return TryStoringSerializedTensor(global_tensor_id, tensor_desc);
}

absl::Status SharedMemoryManager::TryCreateTensorFromDeviceBuffer(
    const ::litert::ml_drift::SharedTfliteTensor& shared_tflite_tensor,
    const TensorDescriptor& tensor_desc,
    std::unique_ptr<GpuSpatialTensor>& gpu_spatial_tensor) {
  if (!create_tensor_from_device_buffer_func_) {
    return absl::NotFoundError("Device buffer import not supported");
  }
  return create_tensor_from_device_buffer_func_(
      shared_tflite_tensor, tensor_desc, gpu_spatial_tensor);
}

// This function is to register a weight (carried by TfLiteTensor) to
// SharedMemoryManager, SharedMemoryManager cooks it to GpuSpatialTensor, and
// then the GpuSpatialTensor can be shared across subgraphs.
//
// About IDs:
// * shared_tensor_id is the tensor ID in the graph, only valid for the
// current subgraph.
// * shared_tflite_tensor.global_id is the global unique ID across all
// subgraphs, and will be used to index the GpuSpatialTensor object.
// * shared_tflite_tensor.tflite_tensor_id is the tensor ID in the TfLite
// context, to access the TfLiteTensor object.
// * local_to_global_id_map is used to map the local graph tensor ID (eg.
// shared_tensor_id) to the global ID for GpuSpatialTensor indexing (eg.
// shared_tflite_tensor.global_id).
absl::Status SharedMemoryManager::RegisterExternalConstantTensors(
    const ValueId& shared_tensor_id,
    const ::litert::ml_drift::SharedTfliteTensor& shared_tflite_tensor,
    absl::flat_hash_map<ValueId, GlobalId>& local_to_global_id_map) {
  if (shared_tflite_tensor.tflite_tensor_id >= context_->tensors_size) {
    return absl::OutOfRangeError("Tensor index is out of range.");
  }
  TfLiteTensor& tensor =
      context_->tensors[shared_tflite_tensor.tflite_tensor_id];
  const uint32_t base_global_id =
      static_cast<uint32_t>(shared_tflite_tensor.global_id);
  const SharedConstTensor::RepresentationKey representation{
      .dequant_forced = shared_tflite_tensor.dequant_forced,
      .layout = shared_tflite_tensor.layout,
      .oi_transposed = shared_tflite_tensor.oi_transposed,
      .is_moe_block_scales =
          IsMoeExpertsBlockScales(*graph_adapter_, shared_tensor_id, tensor) &&
          !shared_tflite_tensor.dequant_forced,
  };
  const uint32_t effective_global_id =
      ResolveEffectiveGlobalId(base_global_id, representation);

  auto [tensor_it, new_spatial_tensor_inserted] =
      buffer_id_to_spatial_tensor_.try_emplace(effective_global_id);
  if (new_spatial_tensor_inserted) {
    tensor_it->second.base_global_id = base_global_id;
    tensor_it->second.representation = representation;
  }
  local_to_global_id_map[shared_tensor_id] =
      GlobalId::BuildSourceId(effective_global_id);
  local_to_tflite_tensor_id_[shared_tensor_id] =
      shared_tflite_tensor.tflite_tensor_id;
  if (new_spatial_tensor_inserted) {
    ABSL_RETURN_IF_ERROR(CreateSharedTensor(
        shared_tensor_id, effective_global_id, shared_tflite_tensor,
        tensor_it->second.weights, &local_to_global_id_map));
    // We only call madvise here because we have touched the original tensor's
    // memory. In other cases, we have not touched the memory, the pages likely
    // have not been allocated so madvise would have no effect.
    if (madvise_original_tensors_) {
      TfLiteTensor& tensor =
          context_->tensors[shared_tflite_tensor.tflite_tensor_id];
      MadviseTensor(tensor);
      ABSL_RETURN_IF_ERROR(DiscardTensorData(shared_tflite_tensor));
    }
  } else {
    ABSL_RETURN_IF_ERROR(MaybeBindTensorData(shared_tflite_tensor, tensor));
  }
  if (!new_spatial_tensor_inserted &&
      (tensor.quantization.type ==
           TfLiteQuantizationType::kTfLiteAffineQuantization ||
       tensor.quantization.type ==
           TfLiteQuantizationType::kTfLiteBlockwiseQuantization ||
       tensor.quantization.type ==
           TfLiteQuantizationType::kTfLiteBlockwiseQuantizationV2 ||
       IsMoeExpertsWeights(*graph_adapter_, shared_tensor_id))) {
    if (!shared_tflite_tensor.dequant_forced) {
      ABSL_RETURN_IF_ERROR(RetrieveTensorWithScaleAndZeroPoint(
          shared_tensor_id, effective_global_id, tensor,
          &local_to_global_id_map));
    }
    if (shared_tflite_tensor.dequant_forced) {
      auto& shared_tensor =
          buffer_id_to_spatial_tensor_.at(effective_global_id);
      auto* weights = shared_tensor.GetWeights();
      if (weights == nullptr) {
        return absl::InternalError(
            "Expected dequantized shared weights tensor to be initialized.");
      }
      graph_adapter_->SetValueShapeAndType(
          shared_tensor_id,
          BHWC(weights->Batch(), weights->Height(), weights->Width(),
               weights->Channels()),
          weights->GetDescriptor().GetDataType());
    }
  } else if (!new_spatial_tensor_inserted) {
    // Ensure subsequent local ValueIds sharing this non-quantized GPU tensor
    // (e.g., repeated passes of a looped layer or across subgraphs) match the
    // uploaded SpatialTensor's precision/dtype.
    if (auto* weights = tensor_it->second.GetWeights(); weights != nullptr) {
      graph_adapter_->SetValueType(shared_tensor_id,
                                   weights->GetDescriptor().GetDataType());
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<ml_drift::GpuSpatialTensor*>
SharedMemoryManager::GetExternalConstantTensor(const GlobalId& global_id) {
  if (auto it = buffer_id_to_spatial_tensor_.find(global_id.value);
      global_id.IsSourceId() && it != buffer_id_to_spatial_tensor_.end()) {
    return it->second.GetWeights();
  } else if (auto it = quant_param_id_to_spatial_tensor_.find(global_id.value);
             global_id.IsParamId() &&
             it != quant_param_id_to_spatial_tensor_.end()) {
    return it->second.GetWeights();
  }

  std::string global_id_str =
      global_id.IsSourceId() ? " source"
                             : (global_id.IsParamId() ? " param" : " unknown");
  absl::StrAppend(&global_id_str, " id ", global_id.value);
  return absl::InternalError(
      absl::StrCat("Tensor with global_id: ", global_id_str, " not found."));
}

absl::StatusOr<std::unique_ptr<GpuSpatialTensor>>
SharedMemoryManager::CreatePrepackedWeightsTensorFromTfliteTensor(
    const WeightsDescription& weights_desc, const OHWI& shape,
    const TfLiteTensor& tflite_tensor) {
  DataType data_type = weights_desc.type;
  int count = shape.DimensionsProduct();
  if (data_type == DataType::kUint4) {
    count /= 2;
  } else if (data_type == DataType::kUint2 || data_type == DataType::kInt2) {
    return absl::InternalError(
        "INT2 and UINT2 data types are not supported for prepacked tensors.");
  }
  absl::Span<const uint8_t> data = absl::MakeSpan(
      reinterpret_cast<const uint8_t*>(tflite_tensor.data.data), count);

  if (weights_desc.IsLinearLayout()) {
    TensorDescriptor tensor_desc(data_type, TensorStorageType::kBuffer,
                                 Layout::kLinear);
    tensor_desc.SetBHWDCShape(BHWDC(1, 1, 1, 1, count));
    UnownedDataTensorDescriptor unowned_desc(tensor_desc, data);
    std::unique_ptr<GpuSpatialTensor> tensor;
    ABSL_RETURN_IF_ERROR(
        create_tensor_func_(unowned_desc, /*page_adjusted_offset=*/0,
                            /*release_data_callback=*/nullptr, tensor));
    return tensor;
  }

  DataType texture_type = DataType::kUint32;
  if (data_type == DataType::kUint4) {
    texture_type = DataType::kUint16;
  }
  TensorDescriptor tensor_desc(texture_type, TensorStorageType::kTexture2D,
                               Layout::kHW);
  uint2 tex_size = Get2dResourceSize(weights_desc, shape);
  // Values are packed: 4 x uint4 = uint16, 4 x uint8 = uint32.
  tex_size.x /= 4;
  tensor_desc.SetBHWDCShape(BHWDC(1, tex_size.y, tex_size.x, 1, 4));
  UnownedDataTensorDescriptor unowned_desc(tensor_desc, data);
  std::unique_ptr<GpuSpatialTensor> tensor;
  ABSL_RETURN_IF_ERROR(
      create_tensor_func_(unowned_desc, /*page_adjusted_offset=*/0,
                          /*release_data_callback=*/nullptr, tensor));
  return tensor;
}

uint32_t SharedMemoryManager::MaybeGetExternalBufferId(
    const ValueId& shared_tensor_id) {
  uint32_t external_buffer_id = kInvalidExternalBufferId;
  if (maybe_get_external_buffer_id_func_) {
    auto it = local_to_tflite_tensor_id_.find(shared_tensor_id);
    if (it != local_to_tflite_tensor_id_.end()) {
      auto status_or_external_buffer_id =
          maybe_get_external_buffer_id_func_(it->second);
      if (status_or_external_buffer_id.ok()) {
        external_buffer_id = status_or_external_buffer_id.value();
      }
    }
  }
  return external_buffer_id;
}

uint64_t GetSharedMemorySizeFromMap(
    const ::ml_drift::ValueIdToSharedTensorMap& map) {
  uint64_t size = 0;
  for (const auto& [key, shared_tensor] : map) {
    size += shared_tensor.GetWeights()->GetDescriptor().GetMemorySizeInBytes();
  }
  return size;
}

}  // namespace ml_drift
