/* Copyright 2026 Google LLC.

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
#include "tensor/examples/utils/safetensor_loader.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <regex>  // NOLINT
#include <string>
#include <system_error>  // NOLINT
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/minijson.h"
#include "tensor/examples/utils/safetensors.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/mapped_file.h"
#include "tensor/utils/parallel.h"

#if defined(LITERT_TENSOR_ENABLE_PERFETTO)
#include "tensor/examples/utils/perfetto_session.h"
#include "perfetto/tracing/track_event.h"  // from @perfetto
#else
#define TRACE_EVENT(...) ((void)0)
#endif

namespace litert::tensor::examples {

namespace {

// Elements per `ParallelFor` chunk when converting or faulting in large scale
// tensors (keeps small tensors single-threaded).
constexpr size_t kParallelGrainSize = size_t{1} << 18;

// A `SpanCpuBuffer` over a range of a read-only file-backed safetensors mmap
// that keeps the mapping alive and evicts its cold pages on
// `ReleaseMaterializedData()`.
class MappedFileCpuBuffer final : public SpanCpuBuffer {
 public:
  // `[file_offset, file_offset + bytes)` is the range of `mapped_file` that
  // `data` points to.
  MappedFileCpuBuffer(std::shared_ptr<void> owner,
                      std::shared_ptr<const MappedFile> mapped_file,
                      size_t file_offset, const std::byte* data, size_t bytes)
      : SpanCpuBuffer(data, bytes),
        owner_(std::move(owner)),
        mapped_file_(std::move(mapped_file)),
        file_offset_(file_offset),
        file_bytes_(bytes) {}

  // The view is pinned to the file mapping: rebinding it to other memory
  // would make `ReleaseMaterializedData()` evict pages it doesn't own.
  void ResetSpan(const std::byte* data, size_t bytes) = delete;

  static ::litert::tensor::internal::TypeId TypeId() {
    return ::litert::tensor::internal::TypeId::Get<MappedFileCpuBuffer>();
  }
  ::litert::tensor::internal::TypeId GetTypeId() const override {
    return TypeId();
  }
  bool IsA(::litert::tensor::internal::TypeId id) const override {
    return id == TypeId() || SpanCpuBuffer::IsA(id);
  }

  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Aliasing(owner_, data_, bytes_);
  }

  void ReleaseMaterializedData() override {
    constexpr size_t kMinAdviseBytes = 64 * 1024;
    if (file_bytes_ < kMinAdviseBytes || mapped_file_ == nullptr) return;
    // Uses the file range recorded at construction, so this only ever touches
    // this tensor's pages of the mapping.
    mapped_file_->AdviseDontNeed(file_offset_, file_bytes_);
  }

  bool HasStableAddressAfterRelease() const override { return true; }
  bool SupportsConcatMemoization() const override { return true; }

 private:
  std::shared_ptr<void> owner_;
  std::shared_ptr<const MappedFile> mapped_file_;
  size_t file_offset_;
  size_t file_bytes_;
};

// Creates a `MappedFileCpuBuffer` (`SpanCpuBuffer` subclass) over the `bytes`
// bytes at `data_start` in `storage` when they satisfy `alignment`, or copies
// into an aligned `OwningCpuBuffer` when contiguous safetensors packing leaves
// them misaligned for their element type.
//
// `storage.file_data` is kept around to keep the mmap and span lifetimes in
// sync.
std::shared_ptr<Buffer> MakeMappedBuffer(const TensorStorageInfo& storage,
                                         size_t data_start, size_t bytes,
                                         size_t alignment) {
  const std::byte* data = storage.data_base + data_start;
  if (bytes > 0 && alignment > 1 &&
      reinterpret_cast<uintptr_t>(data) % alignment != 0) {
    return OwningCpuBuffer::Copy(reinterpret_cast<const char*>(data), bytes);
  }
  return std::make_shared<MappedFileCpuBuffer>(
      storage.file_data, storage.mapped_file,
      storage.data_base_offset + data_start, data, bytes);
}

const char* ToString(safetensors::dtype dtype) {
  switch (dtype) {
    case safetensors::dtype::kBFLOAT16:
      return "BF16";
    case safetensors::dtype::kFLOAT16:
      return "F16";
    case safetensors::dtype::kFLOAT32:
      return "F32";
    case safetensors::dtype::kFLOAT64:
      return "F64";
    case safetensors::dtype::kINT32:
      return "I32";
    case safetensors::dtype::kINT64:
      return "I64";
    case safetensors::dtype::kINT16:
      return "I16";
    case safetensors::dtype::kINT8:
      return "I8";
    case safetensors::dtype::kUINT8:
      return "U8";
    case safetensors::dtype::kUINT16:
      return "U16";
    case safetensors::dtype::kUINT32:
      return "U32";
    case safetensors::dtype::kUINT64:
      return "U64";
    case safetensors::dtype::kBOOL:
      return "BOOL";
    default:
      return "UNKNOWN";
  }
}

absl::StatusOr<size_t> NumElements(const std::vector<int64_t>& shape) {
  size_t num_elements = 1;
  for (int64_t dim : shape) {
    if (dim < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Negative shape dimension: ", dim));
    }
    if (dim == 0) {
      return static_cast<size_t>(0);
    }
    if (num_elements >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      return absl::InvalidArgumentError(
          "Tensor shape overflows total element count");
    }
    num_elements *= static_cast<size_t>(dim);
  }
  return num_elements;
}

absl::StatusOr<Shape> ToTensorShape(const std::vector<int64_t>& shape,
                                    absl::string_view name) {
  Shape result;
  result.reserve(shape.size());
  for (int64_t dim : shape) {
    if (dim < 0 || dim > std::numeric_limits<int>::max()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Tensor `", name, "` has invalid shape dimension: ", dim));
    }
    result.push_back(static_cast<int>(dim));
  }
  return result;
}

absl::Status ValidateTensorRange(const SafetensorTensorInfo& info) {
  if (!info.storage) {
    return absl::FailedPreconditionError("No storage is set for tensor.");
  }
  if (info.data_end < info.data_start) {
    return absl::DataLossError(
        absl::StrCat("Invalid tensor data range for: ", info.name));
  }
  if (info.data_end > info.storage->data_size) {
    return absl::DataLossError(
        absl::StrCat("Tensor data out of range for: ", info.name));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_elements,
                              NumElements(info.shape));
  const size_t dtype_bytes = safetensors::get_dtype_bytes(info.dtype);
  if (num_elements != 0 &&
      dtype_bytes > std::numeric_limits<size_t>::max() / num_elements) {
    return absl::InvalidArgumentError(
        absl::StrCat("Tensor byte size overflows for: ", info.name));
  }
  const size_t expected_bytes = num_elements * dtype_bytes;
  if (expected_bytes != info.data_end - info.data_start) {
    return absl::DataLossError(absl::StrCat(
        "Tensor byte size mismatch for ", info.name, ": expected ",
        expected_bytes, " bytes from shape/dtype, got ",
        info.data_end - info.data_start));
  }
  return absl::OkStatus();
}

// Type trait specialized for types that we know how to convert.
template <safetensors::dtype From, class To>
struct ConvertInfo;

// Type trait to find out whether `ConvertInfo` has been specialized or not.
template <safetensors::dtype From, class To, class SFINAE = void>
struct CanConvert : std::false_type {};

template <safetensors::dtype From, class To>
struct CanConvert<From, To, std::void_t<decltype(ConvertInfo<From, To>{})>>
    : std::true_type {};

// Helper specialized to provide bound checking when converting values.
template <safetensors::dtype From, class To>
struct ConvertBoundCheck;

// Type trait to find out whether `ConvertBoundCheck` has been specialized or
// not.
template <safetensors::dtype From, class To, class SFINAE = void>
struct HasBoundCheck : std::false_type {};

template <safetensors::dtype From, class To>
struct HasBoundCheck<From, To,
                     std::void_t<decltype(ConvertBoundCheck<From, To>{})>>
    : std::true_type {};

#define CONVERT_INFO(ST_TYPE, TARGET_TYPE, STORAGE, CONVERT_FUNC)         \
  template <>                                                             \
  struct ConvertInfo<safetensors::dtype::k##ST_TYPE, TARGET_TYPE> {       \
    using Storage = STORAGE;                                              \
    static TARGET_TYPE Convert(STORAGE val) { return CONVERT_FUNC(val); } \
  }

#define CHECK_INFO(ST_TYPE, TARGET_TYPE, CHECK_EXPR)                      \
  template <>                                                             \
  struct ConvertBoundCheck<safetensors::dtype::k##ST_TYPE, TARGET_TYPE> { \
    template <class T>                                                    \
    static absl::Status Check(T val) {                                    \
      if (!(CHECK_EXPR)) {                                                \
        return absl::InvalidArgumentError(#CHECK_EXPR " is false.");      \
      }                                                                   \
      return absl::OkStatus();                                            \
    };                                                                    \
  }

inline float BoolByteToFloat(uint8_t val) { return val != 0 ? 1.0f : 0.0f; }
inline int64_t BoolByteToInt64(uint8_t val) { return val != 0 ? 1 : 0; }

CONVERT_INFO(FLOAT32, float, float, static_cast<float>);
CONVERT_INFO(BFLOAT16, float, uint16_t, safetensors::bfloat16_to_float);
CONVERT_INFO(FLOAT16, float, uint16_t, safetensors::fp16_to_float);
CONVERT_INFO(INT8, float, int8_t, static_cast<float>);
CONVERT_INFO(INT16, float, int16_t, static_cast<float>);
CONVERT_INFO(INT32, float, int32_t, static_cast<float>);
CONVERT_INFO(INT64, float, int64_t, static_cast<float>);
CONVERT_INFO(UINT8, float, uint8_t, static_cast<float>);
CONVERT_INFO(UINT16, float, uint16_t, static_cast<float>);
CONVERT_INFO(UINT32, float, uint32_t, static_cast<float>);
CONVERT_INFO(UINT64, float, uint64_t, static_cast<float>);
CONVERT_INFO(BOOL, float, uint8_t, BoolByteToFloat);

CONVERT_INFO(INT8, int64_t, int8_t, static_cast<int64_t>);
CONVERT_INFO(INT16, int64_t, int16_t, static_cast<int64_t>);
CONVERT_INFO(INT32, int64_t, int32_t, static_cast<int64_t>);
CONVERT_INFO(INT64, int64_t, int64_t, static_cast<int64_t>);
CONVERT_INFO(UINT8, int64_t, uint8_t, static_cast<int64_t>);
CONVERT_INFO(UINT16, int64_t, uint16_t, static_cast<int64_t>);
CONVERT_INFO(UINT32, int64_t, uint32_t, static_cast<int64_t>);
CONVERT_INFO(UINT64, int64_t, uint64_t, static_cast<int64_t>);
CHECK_INFO(UINT64, int64_t, val <= std::numeric_limits<int64_t>::max());
CONVERT_INFO(BOOL, int64_t, uint8_t, BoolByteToInt64);

template <class Container>
absl::StatusOr<Container> ConvertTensorTo(const SafetensorTensorInfo& info) {
  using T = typename Container::value_type;
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_elements,
                              NumElements(info.shape));
  const size_t bytes = info.data_end - info.data_start;
  LRT_TENSOR_RETURN_IF_ERROR(info.storage != nullptr &&
                             info.storage->data_base != nullptr)
      << "Invalid storage for tensor data.";
  const std::byte* data_ptr = info.storage->data_base + info.data_start;

  Container values;
  values.resize(num_elements);
  auto* values_data = values.data();

#define CONVERT_CASE(ST_TYPE)                                                  \
  case safetensors::dtype::k##ST_TYPE: {                                       \
    if constexpr (CanConvert<safetensors::dtype::k##ST_TYPE, T>::value) {      \
      using Info = ConvertInfo<safetensors::dtype::k##ST_TYPE, T>;             \
      using Storage = typename Info::Storage;                                  \
      if (bytes != num_elements * sizeof(Storage)) {                           \
        return absl::InvalidArgumentError(#ST_TYPE                             \
                                          " tensor byte size mismatch");       \
      }                                                                        \
      if constexpr (HasBoundCheck<safetensors::dtype::k##ST_TYPE, T>::value) { \
        for (size_t i = 0; i < num_elements; ++i) {                            \
          Storage src_val;                                                     \
          std::memcpy(&src_val, data_ptr + i * sizeof(Storage),                \
                      sizeof(Storage));                                        \
          LRT_TENSOR_RETURN_IF_ERROR(                                          \
              (ConvertBoundCheck<safetensors::dtype::k##ST_TYPE, T>::Check(    \
                  src_val)));                                                  \
          values_data[i] = Info::Convert(src_val);                             \
        }                                                                      \
      } else {                                                                 \
        /* Large scale tensors (~1B FP16 scales for 35B-class checkpoints) */  \
        /* convert, and fault in from the mapped file, on several threads. */  \
        ParallelFor(num_elements, kParallelGrainSize,                          \
                    [&](size_t begin, size_t end) {                            \
                      for (size_t i = begin; i < end; ++i) {                   \
                        Storage src_val;                                       \
                        std::memcpy(&src_val, data_ptr + i * sizeof(Storage),  \
                                    sizeof(Storage));                          \
                        values_data[i] = Info::Convert(src_val);               \
                      }                                                        \
                    });                                                        \
      }                                                                        \
    } else {                                                                   \
      return absl::InvalidArgumentError(                                       \
          absl::StrCat("Unsupported conversion from ", ToString(info.dtype))); \
    }                                                                          \
    break;                                                                     \
  }

  switch (info.dtype) {
    CONVERT_CASE(FLOAT32);
    CONVERT_CASE(BFLOAT16);
    CONVERT_CASE(FLOAT16);
    CONVERT_CASE(INT8);
    CONVERT_CASE(INT16);
    CONVERT_CASE(INT32);
    CONVERT_CASE(INT64);
    CONVERT_CASE(UINT8);
    CONVERT_CASE(UINT16);
    CONVERT_CASE(UINT32);
    CONVERT_CASE(UINT64);
    CONVERT_CASE(BOOL);
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported conversion dtype: ", ToString(info.dtype)));
  }
#undef CONVERT_CASE

  return values;
}

// Evicts the cold mmap pages backing `info` when they are file-backed and
// large enough to be worth an `madvise`.
void AdviseTensorDontNeed(const SafetensorTensorInfo& info) {
  constexpr size_t kMinAdviseBytes = 64 * 1024;
  if (info.storage == nullptr || info.storage->mapped_file == nullptr ||
      info.data_end < info.data_start ||
      info.data_end - info.data_start < kMinAdviseBytes) {
    return;
  }
  info.storage->mapped_file->AdviseDontNeed(
      info.storage->data_base_offset + info.data_start,
      info.data_end - info.data_start);
}

bool IsFloatDtype(safetensors::dtype dtype) {
  return dtype == safetensors::dtype::kFLOAT32 ||
         dtype == safetensors::dtype::kFLOAT16 ||
         dtype == safetensors::dtype::kBFLOAT16 ||
         dtype == safetensors::dtype::kFLOAT64;
}

// Validates the zero-point tensor `zp_info` of `module`.
absl::Status ValidateZeroPointTensor(const SafetensorTensorInfo& zp_info,
                                     absl::string_view module) {
  LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(zp_info));
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_zps,
                              NumElements(zp_info.shape));
  if (num_zps == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Zero-point tensor is empty for: ", module));
  }
  return absl::OkStatus();
}

// Converts `zp_info` to float or integer `ZeroPoints` by its dtype.
absl::StatusOr<ZeroPoints> LoadZeroPoints(const SafetensorTensorInfo& zp_info) {
  if (IsFloatDtype(zp_info.dtype)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<float> float_zps,
                                ConvertTensorTo<std::vector<float>>(zp_info));
    return ZeroPoints::Float(std::move(float_zps));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<int64_t> int_zps,
                              ConvertTensorTo<std::vector<int64_t>>(zp_info));
  return ZeroPoints::Int(std::move(int_zps));
}

bool IsLazyFloatDtype(safetensors::dtype dtype) {
  return dtype == safetensors::dtype::kFLOAT32 ||
         dtype == safetensors::dtype::kFLOAT16 ||
         dtype == safetensors::dtype::kBFLOAT16;
}

// Defers materializing large (>= 4096 blocks) groupwise scale tensors so
// multi-GB FP32 scale heaps never accumulate across layers during graph build;
// tiny tensors and unsupported dtypes fall back to eager conversion.
std::shared_ptr<Quantization> MaybeCreateLazyBlockwiseQuantization(
    int group_size, size_t num_scales, const SafetensorTensorInfo& scale_info,
    const std::optional<SafetensorTensorInfo>& zp_info) {
  constexpr size_t kLazyBlockwiseScaleThreshold = 4096;
  if (num_scales < kLazyBlockwiseScaleThreshold ||
      !IsLazyFloatDtype(scale_info.dtype) ||
      (zp_info.has_value() && !IsLazyFloatDtype(zp_info->dtype))) {
    return nullptr;
  }
  const bool has_zp = zp_info.has_value();
  // FP16 scales without zero points never exceed the FP16 range, so raising
  // non-normal values while materializing (as `QuantizedScaleHooks` would)
  // makes them pre-sanitized. The hooks then leave the scales lazy, and
  // backends that read the raw blocks never hold FP32 copies of them.
  const bool sanitize_on_materialize =
      !has_zp && scale_info.dtype == safetensors::dtype::kFLOAT16;
  return BlockwiseQuantization::CreateLazily(
      group_size, /*quantized_dimension=*/0, num_scales,
      [scale_info, zp_info, sanitize_on_materialize]()
          -> BlockwiseQuantization::MaterializedBlockwiseParams {
        BlockwiseQuantization::MaterializedBlockwiseParams params;
        if (absl::StatusOr<std::vector<float>> scales =
                ConvertTensorTo<std::vector<float>>(scale_info);
            scales.ok()) {
          params.scales = *std::move(scales);
        }
        if (sanitize_on_materialize) {
          constexpr float kMinFp16Normal = 6.103515625e-5f;
          float* s = params.scales.data();
          ParallelFor(params.scales.size(), kParallelGrainSize,
                      [s](size_t begin, size_t end) {
                        for (size_t i = begin; i < end; ++i) {
                          if (!std::isfinite(s[i]) || s[i] < kMinFp16Normal) {
                            s[i] = kMinFp16Normal;
                          }
                        }
                      });
        }
        AdviseTensorDontNeed(scale_info);
        if (zp_info.has_value()) {
          if (absl::StatusOr<std::vector<float>> zps =
                  ConvertTensorTo<std::vector<float>>(*zp_info);
              zps.ok()) {
            params.float_zero_points = *std::move(zps);
          }
          AdviseTensorDontNeed(*zp_info);
        }
        return params;
      },
      BlockwiseQuantization::LazyOptions{
          .zero_points =
              has_zp ? BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat
                     : BlockwiseQuantization::ZeroPointPresence::kNone,
          .pre_sanitized = sanitize_on_materialize,
      });
}

// Suffix given to weight tensors in checkpoints.
constexpr absl::string_view kWeightSuffix = ".weight";
// Suffix givend to quantized weights.
constexpr absl::string_view kPackedSuffix = ".weight_packed";
// Quantized weights neighbour scale tensor suffix.
constexpr absl::string_view kScaleSuffix = ".weight_scale";
// Quantized weights neighbour shape tensor suffix.
constexpr absl::string_view kShapeSuffix = ".weight_shape";
// Quantized weights neighbour zero point tensor suffix.
constexpr absl::string_view kZeroPointSuffix = ".weight_zero_point";

// Prefix marking a `targets` or `ignore` entry as a regular expression.
constexpr absl::string_view kRegexPrefix = "re:";

// Returns whether `target` names a module class, such as "Linear", rather than
// a specific module. Module names are dotted paths, class names are not.
bool IsModuleClassName(absl::string_view target) {
  return !absl::StrContains(target, '.');
}

// Returns the element type holding `num_bits` wide quantized values.
absl::StatusOr<Type> QuantizedElementType(const int num_bits) {
  switch (num_bits) {
    case 2:
      return Type::kI2;
    case 4:
      return Type::kI4;
    case 8:
      return Type::kI8;
    default:
      break;
  }
  return absl::UnimplementedError(
      absl::StrCat("Unsupported quantized weight width: ", num_bits, " bits"));
}

// Safetensor compressed-tensors shift every packed field into unsigned range by
// adding pow(2, num_bits-1) before packing it into a container.
//
// `(v + pow(2, b-1)) % pow(2, b) == v ^ pow(2, b-1)` so we can XOR the mask
// returned to apply the shift.
constexpr uint8_t OffsetMask(Type type) {
  switch (type) {
    case Type::kI2:
      return 0b10101010;
    case Type::kI4:
      return 0b10001000;
    default:
      return 0;
  }
}

// Returns the width, in bits, of the integer `compressed-tensors` packs
// quantized fields into.
absl::StatusOr<size_t> PackedContainerBits(safetensors::dtype dtype) {
  switch (dtype) {
    case safetensors::dtype::kINT32:
    case safetensors::dtype::kUINT32:
      return 32;
    case safetensors::dtype::kINT8:
    case safetensors::dtype::kUINT8:
      return 8;
    default:
      break;
  }
  return absl::UnimplementedError(absl::StrCat(
      "Unsupported packed weight container type: ", ToString(dtype)));
}

template <typename T>
struct MinijsonTypeTraits;

template <>
struct MinijsonTypeTraits<std::string> {
  using type = minijson::string;
};

template <>
struct MinijsonTypeTraits<int> {
  using type = minijson::number;
};

template <>
struct MinijsonTypeTraits<bool> {
  using type = minijson::boolean;
};

template <>
struct MinijsonTypeTraits<QuantizationConfig::Method> {
  using type = minijson::string;
};

template <>
struct MinijsonTypeTraits<QuantizationConfig::Strategy> {
  using type = minijson::string;
};

template <typename TargetType>
struct ValueParser {
  static absl::StatusOr<TargetType> Parse(
      const typename MinijsonTypeTraits<TargetType>::type& raw) {
    return static_cast<TargetType>(raw);
  }
};

template <>
struct ValueParser<QuantizationConfig::Method> {
  static absl::StatusOr<QuantizationConfig::Method> Parse(absl::string_view s) {
    if (s == "compressed-tensors") {
      return QuantizationConfig::Method::kCompressedTensors;
    }
    return QuantizationConfig::Method::kUnknown;
  }
};

template <>
struct ValueParser<QuantizationConfig::Strategy> {
  static absl::StatusOr<QuantizationConfig::Strategy> Parse(
      absl::string_view s) {
    if (s == "tensor") {
      return QuantizationConfig::Strategy::kTensor;
    }
    if (s == "channel") {
      return QuantizationConfig::Strategy::kChannel;
    }
    if (s == "group") {
      return QuantizationConfig::Strategy::kGroup;
    }
    return QuantizationConfig::Strategy::kUnknown;
  }
};

template <typename TargetType,
          typename MinijsonType = typename MinijsonTypeTraits<TargetType>::type>
absl::StatusOr<TargetType> GetJsonField(const minijson::object& obj,
                                        absl::string_view key) {
  minijson::value v;
  if (!obj.at(std::string(key), &v)) {
    return absl::NotFoundError(
        absl::StrCat("Key '", key, "' not found in JSON object"));
  }
  const MinijsonType* val_ptr = v.as<MinijsonType>();
  if (val_ptr == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Field '", key, "' is not of expected type"));
  }
  return ValueParser<TargetType>::Parse(*val_ptr);
}

#define ASSIGN_IF_OK(DECL, ...)                                             \
  if (auto status_or_##__LINE__ = (__VA_ARGS__); status_or_##__LINE__.ok()) \
  DECL = std::move(*status_or_##__LINE__)

// Returns the array stored at `key`, or nullptr when `key` is absent or does
// not hold an array. The array is owned by `holder`, which the caller must
// keep alive for as long as it uses the result.
const minijson::array* GetJsonArray(const minijson::object& obj,
                                    absl::string_view key,
                                    minijson::value& holder) {
  if (!obj.at(std::string(key), &holder)) {
    return nullptr;
  }
  return holder.as<minijson::array>();
}

template <class F>
absl::Status ParseFromStringArray(const minijson::array& arr, F&& parser) {
  for (const minijson::value& item : arr) {
    const minijson::string* str = item.as<minijson::string>();
    if (!str) {
      return absl::InvalidArgumentError("Expected an array of strings.");
    }
    LRT_TENSOR_RETURN_IF_ERROR(parser(*str));
  }
  return absl::OkStatus();
}

// Parses a single `config_groups` entry.
absl::StatusOr<QuantizationConfig::Scheme> ParseScheme(
    const minijson::object& group_obj) {
  QuantizationConfig::Scheme scheme;

  // Some checkpoints store the weight parameters directly in the group, others
  // nest them under "weights". Read both, letting the nested form win.
  ASSIGN_IF_OK(scheme.num_bits, GetJsonField<int>(group_obj, "num_bits"));
  ASSIGN_IF_OK(scheme.group_size, GetJsonField<int>(group_obj, "group_size"));
  ASSIGN_IF_OK(scheme.symmetric, GetJsonField<bool>(group_obj, "symmetric"));
  ASSIGN_IF_OK(scheme.strategy, GetJsonField<QuantizationConfig::Strategy>(
                                    group_obj, "strategy"));

  minijson::value weights_val;
  if (group_obj.at("weights", &weights_val)) {
    if (const minijson::object* weights_obj =
            weights_val.as<minijson::object>();
        weights_obj != nullptr) {
      ASSIGN_IF_OK(scheme.num_bits,
                   GetJsonField<int>(*weights_obj, "num_bits"));
      ASSIGN_IF_OK(scheme.group_size,
                   GetJsonField<int>(*weights_obj, "group_size"));
      ASSIGN_IF_OK(scheme.symmetric,
                   GetJsonField<bool>(*weights_obj, "symmetric"));
      ASSIGN_IF_OK(scheme.strategy, GetJsonField<QuantizationConfig::Strategy>(
                                        *weights_obj, "strategy"));
    }
  }

  minijson::value targets_val;
  if (const minijson::array* targets =
          GetJsonArray(group_obj, "targets", targets_val);
      targets != nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(
        ParseFromStringArray(*targets, [&scheme](absl::string_view target) {
          if (absl::ConsumePrefix(&target, kRegexPrefix)) {
            scheme.patterns.emplace_back(std::string(target),
                                         std::regex_constants::ECMAScript);
          } else if (IsModuleClassName(target)) {
            scheme.matches_any_module = true;
          } else {
            scheme.modules.emplace(target);
          }
          return absl::OkStatus();
        }));
  }
  // A group that names no module at all applies to the whole model.
  if (scheme.modules.empty() && scheme.patterns.empty()) {
    scheme.matches_any_module = true;
  }

  // `strategy` is optional in older checkpoints: a group size implies
  // group-wise quantization, and its absence implies per-channel scales.
  if (scheme.strategy == QuantizationConfig::Strategy::kUnknown) {
    scheme.strategy = scheme.group_size > 0
                          ? QuantizationConfig::Strategy::kGroup
                          : QuantizationConfig::Strategy::kChannel;
  }
  if (scheme.strategy == QuantizationConfig::Strategy::kGroup &&
      scheme.group_size <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Group-wise quantization requires a positive group_size, "
                     "got ",
                     scheme.group_size));
  }
  if (scheme.num_bits <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid quantization_config: scheme requires a positive num_bits, "
        "got ",
        scheme.num_bits));
  }
  return scheme;
}

absl::StatusOr<QuantizationConfig> ParseQuantizationConfigObject(
    const minijson::object& root_obj) {
  QuantizationConfig cfg;

  ASSIGN_IF_OK(cfg.quant_method, GetJsonField<QuantizationConfig::Method>(
                                     root_obj, "quant_method"));

  minijson::value ignore_val;
  if (const minijson::array* ignore =
          GetJsonArray(root_obj, "ignore", ignore_val);
      ignore != nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(
        ParseFromStringArray(*ignore, [&cfg](absl::string_view pattern) {
          if (absl::ConsumePrefix(&pattern, kRegexPrefix)) {
            cfg.ignore_regexes.emplace_back(pattern.data(), pattern.size());
          } else {
            cfg.ignore.emplace_back(pattern);
          }
          return absl::OkStatus();
        }));
  }

  minijson::value config_groups_val;
  if (root_obj.at("config_groups", &config_groups_val)) {
    if (const minijson::object* groups_obj =
            config_groups_val.as<minijson::object>();
        groups_obj != nullptr) {
      for (const std::string& group_name : groups_obj->keys()) {
        minijson::value group_val;
        if (!groups_obj->at(group_name, &group_val)) {
          continue;
        }
        const minijson::object* group_obj = group_val.as<minijson::object>();
        if (group_obj == nullptr) {
          continue;
        }
        LRT_TENSOR_ASSIGN_OR_RETURN(QuantizationConfig::Scheme scheme,
                                    ParseScheme(*group_obj));
        cfg.schemes.push_back(std::move(scheme));
      }
    }
  }

  // Mirror the first group into the flat fields, for callers that assume a
  // single model-wide scheme.
  if (!cfg.schemes.empty()) {
    const QuantizationConfig::Scheme& first = cfg.schemes.front();
    cfg.num_bits = first.num_bits;
    cfg.group_size = first.group_size;
    cfg.symmetric = first.symmetric;
  }

  return cfg;
}

absl::StatusOr<QuantizationConfig> ParseQuantizationConfig(
    std::string& quant_cfg_json) {
  minijson::value val;
  const char* json_str = quant_cfg_json.data();
  if (minijson::parse(json_str, val) != minijson::no_error) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse quantization_config JSON: ", quant_cfg_json));
  }

  const minijson::object* root_obj = val.as<minijson::object>();
  if (root_obj == nullptr) {
    return absl::InvalidArgumentError(
        "quantization_config in safetensors header is not a JSON object");
  }

  return ParseQuantizationConfigObject(*root_obj);
}

#undef ASSIGN_IF_OK

}  // namespace

bool QuantizationConfig::Scheme::Matches(absl::string_view module) const {
  if (modules.contains(module)) {
    return true;
  }
  for (const std::regex& pattern : patterns) {
    if (std::regex_search(module.data(), module.data() + module.size(),
                          pattern)) {
      return true;
    }
  }
  return false;
}

bool QuantizationConfig::IsIgnored(absl::string_view module) const {
  for (const std::string& pattern : ignore) {
    if (module == pattern ||
        (absl::StartsWith(module, pattern) && module[pattern.size()] == '.') ||
        (absl::EndsWith(module, pattern) &&
         module[module.size() - pattern.size() - 1] == '.')) {
      return true;
    }
  }
  for (const std::regex& pattern : ignore_regexes) {
    if (std::regex_search(module.data(), module.data() + module.size(),
                          pattern)) {
      return true;
    }
  }
  return false;
}

const QuantizationConfig::Scheme* QuantizationConfig::FindScheme(
    absl::string_view module) const {
  if (IsIgnored(module)) {
    return nullptr;
  }
  // A scheme naming the module wins over one that applies to the whole model.
  const Scheme* catch_all = nullptr;
  for (const Scheme& scheme : schemes) {
    if (scheme.Matches(module)) {
      return &scheme;
    }
    if (scheme.matches_any_module && catch_all == nullptr) {
      catch_all = &scheme;
    }
  }
  return catch_all;
}

// static
absl::StatusOr<Type> SafetensorLoader::DtypeToType(safetensors::dtype dtype) {
  switch (dtype) {
    case safetensors::dtype::kBFLOAT16:
      return Type::kBF16;
    case safetensors::dtype::kFLOAT16:
      return Type::kFP16;
    case safetensors::dtype::kFLOAT32:
      return Type::kFP32;
    case safetensors::dtype::kFLOAT64:
      return Type::kFP64;
    case safetensors::dtype::kINT16:
      return Type::kI16;
    case safetensors::dtype::kINT32:
      return Type::kI32;
    case safetensors::dtype::kINT64:
      return Type::kI64;
    case safetensors::dtype::kINT8:
      return Type::kI8;
    case safetensors::dtype::kUINT8:
      return Type::kU8;
    case safetensors::dtype::kUINT16:
      return Type::kU16;
    case safetensors::dtype::kUINT32:
      return Type::kU32;
    case safetensors::dtype::kUINT64:
      return Type::kU64;
    case safetensors::dtype::kBOOL:
      return Type::kBOOL;
    default:
      break;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported dtype: ", ToString(dtype)));
}

absl::Status SafetensorLoader::AddSafetensorFile(const std::string& path) {
  TRACE_EVENT(kTensorApiCategory, "AddSafetensorFile");
  absl::StatusOr<MappedFile> opened = MappedFile::OpenReadOnly(path);
  if (!opened.ok()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to open safetensor file: ", opened.status().message()));
  }
  auto mapped_file = std::make_shared<MappedFile>(*std::move(opened));
  // The parsed header is only needed while building `tensor_infos_`; tensors
  // keep just the mapping alive.
  safetensors::safetensors_t st;
  std::string warn, err;
  if (!safetensors::mmap_from_memory(mapped_file->data(), mapped_file->size(),
                                     path, &st, &warn, &err)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse safetensor file: ",
        err.empty() ? "invalid safetensors header" : err));
  }

  if (!warn.empty()) {
    ABSL_LOG(WARNING) << "Safetensor warning: " << warn;
  }

  // Validate data offsets
  if (!safetensors::validate_data_offsets(st, err)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid data offsets: ", err));
  }

  // The data section follows the 8-byte header length and the JSON header.
  const size_t data_base_offset = 8 + st.header_size;
  auto storage_info = std::make_shared<TensorStorageInfo>(TensorStorageInfo{
      .file_data = mapped_file,
      .data_base =
          reinterpret_cast<const std::byte*>(mapped_file->data()) +
          data_base_offset,
      .data_size = st.databuffer_size,
      .mapped_file = mapped_file,
      .data_base_offset = data_base_offset});

  // Convert safetensors-cpp tensor info to our format.
  const std::vector<std::string>& tensor_keys = st.tensors.keys();
  for (const std::string& name : tensor_keys) {
    TRACE_EVENT(kTensorApiCategory, "AddTensor");
    if (tensor_infos_.contains(name)) {
      return absl::AlreadyExistsError(absl::StrCat(
          "Duplicate tensor name across safetensor files: ", name));
    }

    safetensors::tensor_t tensor_info;
    if (!st.tensors.at(name, &tensor_info)) {
      continue;
    }

    SafetensorTensorInfo info;
    info.name = name;
    info.dtype = tensor_info.dtype;

    // Convert shape
    info.shape.reserve(tensor_info.shape.size());
    for (size_t dim : tensor_info.shape) {
      if (dim > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Tensor `", name, "` shape dimension exceeds int64_t max: ", dim));
      }
      info.shape.push_back(static_cast<int64_t>(dim));
    }

    info.data_start = tensor_info.data_offsets[0];
    info.data_end = tensor_info.data_offsets[1];
    info.storage = storage_info;

    tensor_infos_[name] = std::move(info);
  }

  // Extract quantization_config from header metadata if available
  std::string quant_cfg_json;
  if (st.metadata.at("quantization_config", &quant_cfg_json)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(quant_config_,
                                ParseQuantizationConfig(quant_cfg_json));
    ABSL_LOG(INFO) << "Parsed header quantization_config: method="
                   << quant_config_->quant_method
                   << " num_bits=" << quant_config_->num_bits
                   << " group_size=" << quant_config_->group_size;
  }

  ABSL_LOG(INFO) << "Loaded safetensor file: " << path
                 << " tensors: " << tensor_keys.size();
  return absl::OkStatus();
}

absl::Status SafetensorLoader::AddQuantizationConfigFromJsonFile(
    const std::string& path) {
  TRACE_EVENT(kTensorApiCategory, "AddQuantizationConfigFromJsonFile");
  std::ifstream file(path);
  if (!file.is_open()) {
    return absl::NotFoundError(absl::StrCat("File not found: ", path));
  }
  std::string contents((std::istreambuf_iterator<char>(file)),
                       std::istreambuf_iterator<char>());

  minijson::value val;
  const char* json_str = contents.data();
  if (minijson::parse(json_str, val) != minijson::no_error) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to parse ", path, " as JSON"));
  }
  const minijson::object* root_obj = val.as<minijson::object>();
  if (root_obj == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat(path, " does not hold a JSON object"));
  }

  minijson::value quant_cfg_val;
  if (!root_obj->at("quantization_config", &quant_cfg_val)) {
    return absl::OkStatus();
  }
  const minijson::object* quant_cfg_obj = quant_cfg_val.as<minijson::object>();
  if (quant_cfg_obj == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("quantization_config in ", path, " is not a JSON object"));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(quant_config_,
                              ParseQuantizationConfigObject(*quant_cfg_obj));
  ABSL_LOG(INFO) << "Parsed quantization_config from " << path
                 << ": method=" << quant_config_->quant_method
                 << " config groups=" << quant_config_->schemes.size();
  return absl::OkStatus();
}

absl::StatusOr<SafetensorLoader> SafetensorLoader::Load(
    const std::string& path) {
  TRACE_EVENT(kTensorApiCategory, "Initialize weight loader");
  namespace fs = std::filesystem;
  SafetensorLoader loader;

  std::error_code ec;
  const fs::path input_path(path);
  const bool is_directory = fs::is_directory(input_path, ec);
  if (ec) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to inspect path ", path, ": ", ec.message()));
  }

  // A checkpoint that does not declare its quantization config in the
  // safetensors header keeps it in a config.json next to the weights.
  const fs::path config_path =
      (is_directory ? input_path : input_path.parent_path()) / "config.json";

  if (is_directory) {
    std::vector<std::string> safetensor_files;
    for (const auto& entry : fs::directory_iterator(input_path, ec)) {
      if (ec) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Failed to read directory ", path, ": ", ec.message()));
      }
      if (!entry.is_regular_file()) {
        continue;
      }
      const std::string filename = entry.path().filename().string();
      if (!absl::EndsWith(filename, ".safetensors")) {
        continue;
      }
      safetensor_files.push_back(entry.path().string());
    }
    if (safetensor_files.empty()) {
      return absl::NotFoundError(
          absl::StrCat("No .safetensors files found in directory: ", path));
    }
    std::sort(safetensor_files.begin(), safetensor_files.end());
    for (const std::string& file : safetensor_files) {
      absl::Status status = loader.AddSafetensorFile(file);
      if (!status.ok()) {
        return status;
      }
    }
    if (!loader.quant_config_.has_value()) {
      absl::Status status =
          loader.AddQuantizationConfigFromJsonFile(config_path.string());
      // Not every checkpoint ships a config.json; those that do not are either
      // unquantized or carry the config in their header instead.
      if (!status.ok() && !absl::IsNotFound(status)) {
        return status;
      }
    }
    ABSL_LOG(INFO) << "Loaded " << safetensor_files.size()
                   << " safetensor files from directory " << path << " with "
                   << loader.tensor_infos_.size() << " tensors";
    return loader;
  }

  absl::Status status = loader.AddSafetensorFile(path);
  if (!status.ok()) {
    return status;
  }
  if (!loader.quant_config_.has_value()) {
    absl::Status config_status =
        loader.AddQuantizationConfigFromJsonFile(config_path.string());
    if (!config_status.ok() && !absl::IsNotFound(config_status)) {
      return config_status;
    }
  }
  ABSL_LOG(INFO) << "Loaded safetensor file with "
                 << loader.tensor_infos_.size()
                 << " tensors using safetensors-cpp";
  return loader;
}

std::vector<std::string> SafetensorLoader::GetTensorNames() const {
  std::vector<std::string> names;
  names.reserve(tensor_infos_.size());
  for (const auto& [name, info] : tensor_infos_) {
    names.push_back(name);
  }
  return names;
}

absl::StatusOr<const SafetensorTensorInfo&> SafetensorLoader::GetTensorInfo(
    absl::string_view name) const {
  auto it = tensor_infos_.find(name);
  if (it == tensor_infos_.end()) {
    return absl::NotFoundError(absl::StrCat("Tensor not found: ", name));
  }
  return it->second;
}

absl::StatusOr<TensorHandle> SafetensorLoader::LoadTensor(
    absl::string_view name) const {
  TRACE_EVENT(kTensorApiCategory, "LoadTensor");
  ABSL_VLOG(3) << "Loading tensor " << name;

  if (!tensor_infos_.contains(name)) {
    absl::string_view module = name;
    if (absl::ConsumeSuffix(&module, kWeightSuffix) &&
        tensor_infos_.contains(absl::StrCat(module, kPackedSuffix))) {
      return LoadPackedTensor(module, name);
    }
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const SafetensorTensorInfo info,
                              GetTensorInfo(name));
  LRT_TENSOR_ASSIGN_OR_RETURN(Type type, DtypeToType(info.dtype));

  const TensorStorageInfo& storage = *info.storage;
  if (storage.data_base == nullptr || storage.file_data == nullptr) {
    return absl::FailedPreconditionError("Safetensor storage is invalid");
  }

  LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(info));

  size_t data_size = info.data_end - info.data_start;
  const size_t dtype_alignment = safetensors::get_dtype_bytes(info.dtype);
  std::shared_ptr<Buffer> buffer;
  std::shared_ptr<Quantization> quantization;
  switch (type) {
    case Type::kU8:
    case Type::kI8:
    case Type::kI32: {
      buffer = MakeMappedBuffer(storage, info.data_start, data_size,
                                dtype_alignment);

      if (!quant_config_.has_value()) {
        break;
      }

      // `compressed-tensors` names quantization parameters after the module
      // (`<module>.weight_scale`), while checkpoints written by our own
      // converter name them after the weight (`<module>.weight.weight_scale`).
      // Accept both.
      absl::string_view module = name;
      absl::ConsumeSuffix(&module, kWeightSuffix);

      auto FindDataFor =
          [&](std::initializer_list<absl::string_view> suffixes) {
            std::string path;
            for (absl::string_view prefix : {name, module}) {
              path.assign(prefix);
              for (absl::string_view suffix : suffixes) {
                path.resize(prefix.size());
                absl::StrAppend(&path, suffix);
                if (auto it = tensor_infos_.find(path);
                    it != tensor_infos_.end()) {
                  return it;
                }
              }
            }
            return tensor_infos_.end();
          };

      // Checkpoints declaring config groups describe each module separately;
      // older ones only carry model-wide parameters.
      const QuantizationConfig::Scheme* scheme =
          quant_config_->FindScheme(module);
      const int num_bits =
          scheme != nullptr ? scheme->num_bits : quant_config_->num_bits;
      const int group_size =
          scheme != nullptr ? scheme->group_size : quant_config_->group_size;
      const QuantizationConfig::Strategy strategy =
          (scheme != nullptr &&
           scheme->strategy != QuantizationConfig::Strategy::kUnknown)
              ? scheme->strategy
              : (group_size > 0 ? QuantizationConfig::Strategy::kGroup
                                : QuantizationConfig::Strategy::kChannel);

      auto scale_it = FindDataFor(
          {".weight_scale", ".scale", ".scales", ".weight_scales"});
      if (scale_it == tensor_infos_.end()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Data is empty for ", module, ".weight_scale"));
      }
      LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(scale_it->second));
      LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_scales,
                                  NumElements(scale_it->second.shape));
      if (num_scales == 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("Data is empty for ", module, ".weight_scale"));
      }
      auto zp_it = FindDataFor({".weight_zero_point", ".zero_point"});
      std::optional<SafetensorTensorInfo> zp_info;
      if (zp_it != tensor_infos_.end()) {
        LRT_TENSOR_RETURN_IF_ERROR(
            ValidateZeroPointTensor(zp_it->second, module));
        zp_info = zp_it->second;
      }
      if (strategy == QuantizationConfig::Strategy::kGroup) {
        quantization = MaybeCreateLazyBlockwiseQuantization(
            group_size, num_scales, scale_it->second, zp_info);
      }
      if (quantization == nullptr) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            std::vector<float> scales,
            ConvertTensorTo<std::vector<float>>(scale_it->second));
        ZeroPoints zero_points;
        if (zp_info.has_value()) {
          LRT_TENSOR_ASSIGN_OR_RETURN(zero_points, LoadZeroPoints(*zp_info));
        }
        if (strategy != QuantizationConfig::Strategy::kGroup &&
            !info.shape.empty()) {
          size_t leading = 1;
          for (size_t d = 0; d + 1 < info.shape.size(); ++d) {
            leading *= static_cast<size_t>(std::max<int64_t>(info.shape[d], 0));
          }
          const size_t count = scales.size();
          if (count != 1 && count != static_cast<size_t>(info.shape[0]) &&
              count != leading) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Tensor `", name, "` has ", count,
                " per-channel scales; expected 1, ", info.shape[0], " or ",
                leading));
          }
        }
        if (strategy == QuantizationConfig::Strategy::kGroup) {
          quantization = std::make_shared<BlockwiseQuantization>(
              std::move(scales), std::move(zero_points), group_size,
              /*quantized_dimension=*/0);
        } else {
          quantization = std::make_shared<PerChannelAffineQuantization>(
              std::move(scales), std::move(zero_points),
              /*quantized_dimension=*/0);
        }
      }

      // Crumb-packed (2-bit) and nibble-packed (4-bit) weights hold four or two
      // elements per byte along the innermost dimension.
      if ((num_bits == 2 || num_bits == 4) && info.shape.size() >= 2) {
        for (const auto dim : info.shape) {
          if (dim < 0) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Tensor `", name, "` has negative shape dimension"));
          }
        }
        const size_t elements_per_byte = 8 / num_bits;
        const size_t packed_element_count =
            BufferSize(type, 1) * elements_per_byte;
        const size_t inner_packed = static_cast<size_t>(info.shape.back());
        if (packed_element_count != 0 &&
            inner_packed >
                std::numeric_limits<size_t>::max() / packed_element_count) {
          return absl::InvalidArgumentError(
              absl::StrCat("Tensor `", name, "` unpacked dimension overflows"));
        }
        const size_t inner = inner_packed * packed_element_count;
        constexpr size_t kIntMax =
            static_cast<size_t>(std::numeric_limits<int>::max());
        bool exceeds_int_max = inner > kIntMax;
        for (size_t i = 0; i + 1 < info.shape.size(); ++i) {
          exceeds_int_max |= static_cast<size_t>(info.shape[i]) > kIntMax;
        }
        if (exceeds_int_max) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Tensor `", name, "` unpacked shape exceeds int max"));
        }
        std::vector<int> unpacked_shape(info.shape.begin(), info.shape.end());
        unpacked_shape.back() = static_cast<int>(inner);

        return TensorHandle(TensorInit{
            .name = std::string(name),
            .type = num_bits == 2 ? Type::kI2 : Type::kI4,
            .shape = std::move(unpacked_shape),
            .buffer = buffer,
            .quantization = quantization});
      }
      break;
    }
    case Type::kBF16:
    case Type::kFP16:
    case Type::kFP32:
    case Type::kFP64:
    case Type::kI64:
    case Type::kI16:
    case Type::kU16:
    case Type::kU32:
    case Type::kU64:
    case Type::kBOOL:
      buffer = MakeMappedBuffer(storage, info.data_start, data_size,
                                dtype_alignment);
      break;
    default:
      return absl::UnimplementedError(
          absl::StrCat("Unsupported type for loading: ", ToString(type)));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Shape tensor_shape,
                              ToTensorShape(info.shape, name));
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = type,
                                 .shape = std::move(tensor_shape),
                                 .buffer = buffer,
                                 .quantization = quantization});
}

template <typename T>
absl::StatusOr<std::vector<T>> SafetensorLoader::ReadTensorAs(
    absl::string_view name) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const SafetensorTensorInfo& info,
                              GetTensorInfo(name));
  LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(info));
  return ConvertTensorTo<std::vector<T>>(info);
}

template absl::StatusOr<std::vector<float>>
SafetensorLoader::ReadTensorAs<float>(absl::string_view name) const;
template absl::StatusOr<std::vector<int64_t>>
SafetensorLoader::ReadTensorAs<int64_t>(absl::string_view name) const;

absl::StatusOr<std::shared_ptr<Quantization>>
SafetensorLoader::LoadQuantizationParams(
    const QuantizationConfig::Scheme& scheme, absl::string_view module) const {
  const std::string scale_name = absl::StrCat(module, kScaleSuffix);
  auto scale_it = tensor_infos_.find(scale_name);
  if (scale_it == tensor_infos_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Missing quantization scales: ", scale_name));
  }
  LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(scale_it->second));
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t num_scales,
                              NumElements(scale_it->second.shape));
  if (num_scales == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Scale tensor is empty for: ", module));
  }
  const std::string zero_point_name = absl::StrCat(module, kZeroPointSuffix);
  auto zp_it = tensor_infos_.find(zero_point_name);
  std::optional<SafetensorTensorInfo> zp_info;
  if (zp_it != tensor_infos_.end()) {
    LRT_TENSOR_RETURN_IF_ERROR(ValidateZeroPointTensor(zp_it->second, module));
    zp_info = zp_it->second;
  }
  if (scheme.strategy == QuantizationConfig::Strategy::kGroup) {
    if (std::shared_ptr<Quantization> lazy =
            MaybeCreateLazyBlockwiseQuantization(
                scheme.group_size, num_scales, scale_it->second, zp_info);
        lazy != nullptr) {
      return lazy;
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::vector<float> scales,
      ConvertTensorTo<std::vector<float>>(scale_it->second));

  // Symmetric quantization, which is the common case, stores no zero points.
  ZeroPoints zero_points;
  if (zp_info.has_value()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(zero_points, LoadZeroPoints(*zp_info));
  }

  switch (scheme.strategy) {
    case QuantizationConfig::Strategy::kGroup:
      return std::make_shared<BlockwiseQuantization>(
          std::move(scales), std::move(zero_points), scheme.group_size,
          /*quantized_dimension=*/0);
    case QuantizationConfig::Strategy::kChannel:
    case QuantizationConfig::Strategy::kTensor:
      return std::make_shared<PerChannelAffineQuantization>(
          std::move(scales), std::move(zero_points),
          /*quantized_dimension=*/0);
    default:
      break;
  }
  return absl::UnimplementedError(absl::StrCat(
      "Unsupported quantization strategy for ", module, ": ", scheme.strategy));
}

absl::StatusOr<TensorHandle> SafetensorLoader::LoadPackedTensor(
    absl::string_view module, absl::string_view name) const {
  TRACE_EVENT(kTensorApiCategory, "LoadPackedTensor");
  if (!quant_config_.has_value()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Cannot load packed weight ", module,
        ": the checkpoint declares no quantization config, neither in the "
        "safetensors header nor in a neighbouring config.json"));
  }
  const QuantizationConfig::Scheme* scheme = quant_config_->FindScheme(module);
  if (scheme == nullptr) {
    return absl::NotFoundError(absl::StrCat(
        "No quantization config group applies to packed weight ", module));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const Type type,
                              QuantizedElementType(scheme->num_bits));

  const std::string packed_name = absl::StrCat(module, kPackedSuffix);
  LRT_TENSOR_ASSIGN_OR_RETURN(SafetensorTensorInfo info,
                              GetTensorInfo(packed_name));
  const TensorStorageInfo& storage = *info.storage;
  if (storage.data_base == nullptr || storage.file_data == nullptr) {
    return absl::FailedPreconditionError("Safetensor storage is invalid");
  }
  LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(info));
  if (info.shape.size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat(packed_name, ": packed weights must be 2D, got rank ",
                     info.shape.size()));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t container_bits,
                              PackedContainerBits(info.dtype));
  const int64_t fields_per_container =
      static_cast<int64_t>(container_bits) / scheme->num_bits;
  if (info.shape[0] < 0 || info.shape[0] > std::numeric_limits<int>::max() ||
      info.shape[1] < 0 ||
      info.shape[1] > std::numeric_limits<int>::max() / fields_per_container) {
    return absl::InvalidArgumentError(
        absl::StrCat(packed_name, ": packed shape exceeds supported bounds"));
  }
  const int64_t num_rows = info.shape[0];
  const int64_t packed_row_bytes =
      info.shape[1] * static_cast<int64_t>(container_bits / 8);
  const int64_t unpacked_cols = info.shape[1] * fields_per_container;

  // The packed shape rounds the weight up to a whole number of containers;
  // `weight_shape` records the shape before that padding.
  int64_t num_cols = unpacked_cols;
  const std::string shape_name = absl::StrCat(module, kShapeSuffix);
  if (auto shape_it = tensor_infos_.find(shape_name);
      shape_it != tensor_infos_.end()) {
    LRT_TENSOR_RETURN_IF_ERROR(ValidateTensorRange(shape_it->second));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<int64_t> logical_shape,
        ConvertTensorTo<std::vector<int64_t>>(shape_it->second));
    if (logical_shape.size() != 2) {
      return absl::InvalidArgumentError(absl::StrCat(
          shape_name, ": expected 2 dimensions, got ", logical_shape.size()));
    }
    if (logical_shape[0] != num_rows || logical_shape[1] < 0 ||
        logical_shape[1] > unpacked_cols) {
      return absl::InvalidArgumentError(
          absl::StrCat(shape_name, ": logical shape [", logical_shape[0], ", ",
                       logical_shape[1], "] does not fit the packed shape [",
                       num_rows, ", ", unpacked_cols, "]"));
    }
    num_cols = logical_shape[1];
  }

  const int64_t row_bits = num_cols * scheme->num_bits;
  if (row_bits % 8 != 0) {
    return absl::UnimplementedError(
        absl::StrCat(packed_name, ": rows of ", num_cols, " ", scheme->num_bits,
                     "-bit values are not byte aligned"));
  }
  const int64_t row_bytes = row_bits / 8;
  if (static_cast<size_t>(num_rows * packed_row_bytes) >
      info.data_end - info.data_start) {
    return absl::DataLossError(
        absl::StrCat(packed_name, ": packed data is shorter than its shape"));
  }

  std::shared_ptr<OwningCpuBuffer> weights = OwningCpuBuffer::AllocateAs(
      type, static_cast<size_t>(num_rows * num_cols));
  if (weights == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate ", num_rows * row_bytes,
                     " bytes for weight ", module));
  }

  // Safetensors files store integer containers in little-endian byte order, and
  // `compressed-tensors` packs fields starting from the least significant bits
  // of each container. Thus the raw bytes in the file are already a stream of
  // fields in order regardless of host endianness, and only their offset has to
  // be undone, one XOR per byte. Rows are copied one by one to drop any padding
  // container.
  const std::byte mask{OffsetMask(type)};
  const std::byte* src = storage.data_base + info.data_start;
  std::byte* dst = weights->data();
  for (int64_t row = 0; row < num_rows; ++row) {
    const std::byte* src_row = src + row * packed_row_bytes;
    std::byte* dst_row = dst + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) {
      dst_row[i] = src_row[i] ^ mask;
    }
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(std::shared_ptr<Quantization> quantization,
                              LoadQuantizationParams(*scheme, module));

  ABSL_VLOG(3) << "Loaded packed weight " << module << " as " << ToString(type)
               << " [" << num_rows << ", " << num_cols << "]";

  return TensorHandle(TensorInit{
      .name = std::string(name),
      .type = type,
      .shape = {static_cast<int>(num_rows), static_cast<int>(num_cols)},
      .buffer = std::move(weights),
      .quantization = std::move(quantization)});
}

}  // namespace litert::tensor::examples
