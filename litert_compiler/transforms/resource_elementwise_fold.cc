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

#include "litert_compiler/transforms/resource_elementwise_fold.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "Eigen/Core"  // from @eigen_archive
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "litert_compiler/ir/tfl_ops.h"
#include "litert_compiler/transforms/resource_constant_fold_utils.h"

namespace mlir::litert_compiler::tfl {
namespace {

// Counts, for every resource buffer, how many attributes in the module refer to
// it. A buffer is only mutated in place when its count is one, and only
// released once its count drops to zero.
class ResourceRefCounts {
 public:
  explicit ResourceRefCounts(ModuleOp module) {
    module.walk([&](mlir::Operation* op) {
      for (NamedAttribute named_attr : op->getAttrs()) {
        Visit(named_attr.getValue(), /*delta=*/1, /*dead=*/nullptr);
      }
    });
  }

  int64_t Get(DenseResourceElementsAttr attr) const {
    auto it = counts_.find(GetResourceKey(attr));
    return it == counts_.end() ? 0 : it->second;
  }

  void Add(DenseResourceElementsAttr attr) { ++counts_[GetResourceKey(attr)]; }

  // Drops the references held by `op`'s attributes. Resources that are no
  // longer referenced by any attribute are appended to `dead`.
  void Remove(mlir::Operation* op,
              llvm::SmallVectorImpl<DenseResourceElementsAttr>& dead) {
    for (NamedAttribute named_attr : op->getAttrs()) {
      Visit(named_attr.getValue(), /*delta=*/-1, &dead);
    }
  }

 private:
  void Visit(Attribute attr, int64_t delta,
             llvm::SmallVectorImpl<DenseResourceElementsAttr>* dead) {
    if (auto res_attr = mlir::dyn_cast<DenseResourceElementsAttr>(attr)) {
      int64_t& count = counts_[GetResourceKey(res_attr)];
      count += delta;
      if (count == 0 && dead) dead->push_back(res_attr);
    } else if (auto array_attr = mlir::dyn_cast<ArrayAttr>(attr)) {
      for (Attribute element : array_attr) Visit(element, delta, dead);
    } else if (auto dict_attr = mlir::dyn_cast<DictionaryAttr>(attr)) {
      for (NamedAttribute element : dict_attr) {
        Visit(element.getValue(), delta, dead);
      }
    }
  }

  absl::flat_hash_map<std::string, int64_t> counts_;
};

// Read-only view of the data of a constant operand.
struct ConstantView {
  mlir::Operation* const_op = nullptr;
  mlir::ShapedType type;
  // Null for DenseElementsAttr constants.
  DenseResourceElementsAttr resource;
  AsmResourceBlob* blob = nullptr;
  // Bytes per element in the view. Booleans use one byte per element; packed
  // sub-byte integers (i2/i4) set `packed_sub_byte = true` and `element_bytes =
  // 0`.
  int64_t element_bytes = 0;
  int64_t bit_width = 0;
  bool packed_sub_byte = false;
  // Whether all elements share the single element at `Data()`.
  bool splat = false;
  // Number of bytes stored for this constant.
  int64_t stored_bytes = 0;

  const char* Data() const { return owned.empty() ? data : owned.data(); }

  const char* data = nullptr;
  // Unpacked storage for DenseElementsAttr booleans, which are bit-packed.
  std::vector<char> owned;
};

bool IsSubByteNonBool(Type element_type) {
  return element_type.isInteger() && !element_type.isInteger(1) &&
         element_type.getIntOrFloatBitWidth() < 8;
}

std::optional<ConstantView> GetConstantView(mlir::Value value) {
  ElementsAttr attr;
  if (!matchPattern(value, m_Constant(&attr))) return std::nullopt;
  auto type = mlir::dyn_cast<mlir::ShapedType>(attr.getType());
  // Rejects e.g. quantized constants whose storage type differs from the value
  // type.
  if (!type || !type.hasStaticShape() || type != value.getType()) {
    return std::nullopt;
  }
  Type element_type = type.getElementType();
  if (!element_type.isIntOrFloat()) return std::nullopt;
  const bool is_bool = element_type.isInteger(1);
  const int64_t bit_width = element_type.getIntOrFloatBitWidth();
  const bool is_sub_byte_int =
      element_type.isInteger() && (bit_width == 2 || bit_width == 4);
  if (!is_bool && !is_sub_byte_int && bit_width % 8 != 0) return std::nullopt;

  ConstantView view;
  view.const_op = value.getDefiningOp();
  if (!view.const_op || view.const_op->getNumResults() != 1) {
    return std::nullopt;
  }
  view.type = type;
  view.bit_width = bit_width;
  const int64_t num_elements = type.getNumElements();

  if (auto resource = mlir::dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob* blob = GetResourceBlob(resource);
    if (!blob) return std::nullopt;
    llvm::ArrayRef<char> data = blob->getData();
    if (is_sub_byte_int) {
      const int64_t packed_bytes = (num_elements * bit_width + 7) / 8;
      if (static_cast<int64_t>(data.size()) == packed_bytes) {
        view.packed_sub_byte = true;
        view.element_bytes = 0;
        view.stored_bytes = packed_bytes;
      } else if (static_cast<int64_t>(data.size()) == num_elements) {
        view.packed_sub_byte = false;
        view.element_bytes = 1;
        view.stored_bytes = num_elements;
      } else {
        return std::nullopt;
      }
    } else {
      view.element_bytes = is_bool ? 1 : bit_width / 8;
      const int64_t full_bytes = num_elements * view.element_bytes;
      if (static_cast<int64_t>(data.size()) != full_bytes) return std::nullopt;
      view.stored_bytes = full_bytes;
    }
    view.resource = resource;
    view.blob = blob;
    view.data = data.data();
    return view;
  }

  if (is_sub_byte_int) return std::nullopt;
  view.element_bytes = is_bool ? 1 : bit_width / 8;
  const int64_t full_bytes = num_elements * view.element_bytes;
  auto dense = mlir::dyn_cast<DenseElementsAttr>(attr);
  if (!dense) return std::nullopt;
  view.splat = dense.isSplat();
  if (is_bool) {
    if (view.splat) {
      view.owned.push_back(dense.getSplatValue<bool>() ? 1 : 0);
    } else {
      view.owned.reserve(num_elements);
      for (bool b : dense.getValues<bool>()) view.owned.push_back(b ? 1 : 0);
    }
  } else {
    llvm::ArrayRef<char> raw = dense.getRawData();
    const int64_t expected = view.splat ? view.element_bytes : full_bytes;
    if (static_cast<int64_t>(raw.size()) != expected) return std::nullopt;
    view.data = raw.data();
  }
  view.stored_bytes = view.splat ? view.element_bytes : full_bytes;
  return view;
}

//===----------------------------------------------------------------------===//
// Element access helpers.
//===----------------------------------------------------------------------===//

enum class FloatKind { kF32, kF16, kBF16 };

std::optional<FloatKind> GetFloatKind(Type type) {
  if (type.isF32()) return FloatKind::kF32;
  if (type.isF16()) return FloatKind::kF16;
  if (type.isBF16()) return FloatKind::kBF16;
  return std::nullopt;
}

// Compile-time element access for each supported float type. All arithmetic is
// carried out in f32.
template <FloatKind K>
struct FloatTraits;

template <>
struct FloatTraits<FloatKind::kF32> {
  static constexpr int64_t kBytes = 4;
  static float Load(const char* ptr) {
    float value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
  }
  static void Store(char* ptr, float value) {
    std::memcpy(ptr, &value, sizeof(value));
  }
};

template <>
struct FloatTraits<FloatKind::kF16> {
  static constexpr int64_t kBytes = 2;
  static float Load(const char* ptr) {
    uint16_t bits;
    std::memcpy(&bits, ptr, sizeof(bits));
    return static_cast<float>(Eigen::numext::bit_cast<Eigen::half>(bits));
  }
  static void Store(char* ptr, float value) {
    const uint16_t bits = Eigen::numext::bit_cast<uint16_t>(Eigen::half(value));
    std::memcpy(ptr, &bits, sizeof(bits));
  }
};

template <>
struct FloatTraits<FloatKind::kBF16> {
  static constexpr int64_t kBytes = 2;
  static float Load(const char* ptr) {
    uint16_t bits;
    std::memcpy(&bits, ptr, sizeof(bits));
    return static_cast<float>(Eigen::numext::bit_cast<Eigen::bfloat16>(bits));
  }
  static void Store(char* ptr, float value) {
    const uint16_t bits =
        Eigen::numext::bit_cast<uint16_t>(Eigen::bfloat16(value));
    std::memcpy(ptr, &bits, sizeof(bits));
  }
};

// Invokes `fn(FloatTraits<K>{})` for the runtime `kind`, so that the body is
// instantiated once per element type and the per-element accesses have no
// type dispatch.
template <typename Fn>
void DispatchFloatKind(FloatKind kind, Fn&& fn) {
  switch (kind) {
    case FloatKind::kF32:
      fn(FloatTraits<FloatKind::kF32>{});
      return;
    case FloatKind::kF16:
      fn(FloatTraits<FloatKind::kF16>{});
      return;
    case FloatKind::kBF16:
      fn(FloatTraits<FloatKind::kBF16>{});
      return;
  }
}

// Returns the element strides that map an index of `out_shape` to an index of
// an operand of `shape` under numpy-style broadcasting.
std::optional<SmallVector<int64_t>> GetBroadcastStrides(
    llvm::ArrayRef<int64_t> shape, llvm::ArrayRef<int64_t> out_shape) {
  if (shape.size() > out_shape.size()) return std::nullopt;
  SmallVector<int64_t> strides(out_shape.size(), 0);
  const int64_t rank_offset = out_shape.size() - shape.size();
  int64_t stride = 1;
  for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
    const int64_t out_dim = out_shape[i + rank_offset];
    if (shape[i] == out_dim) {
      strides[i + rank_offset] = stride;
    } else if (shape[i] != 1) {
      return std::nullopt;
    }
    stride *= shape[i];
  }
  return strides;
}

std::optional<SmallVector<int64_t>> GetOperandStrides(
    const ConstantView& view, llvm::ArrayRef<int64_t> out_shape) {
  if (view.splat) return SmallVector<int64_t>(out_shape.size(), 0);
  return GetBroadcastStrides(view.type.getShape(), out_shape);
}

template <size_t N>
using OperandStrides = std::array<SmallVector<int64_t>, N>;

template <size_t N>
std::optional<OperandStrides<N>> GetAllOperandStrides(
    llvm::ArrayRef<ConstantView> views, llvm::ArrayRef<int64_t> out_shape) {
  if (views.size() != N) return std::nullopt;
  OperandStrides<N> strides;
  for (size_t k = 0; k < N; ++k) {
    std::optional<SmallVector<int64_t>> s =
        GetOperandStrides(views[k], out_shape);
    if (!s) return std::nullopt;
    strides[k] = std::move(*s);
  }
  return strides;
}

// Calls `fn(out_index, operand_indices)` for every element of `out_shape` in
// row-major order, where `operand_indices[k]` is the element index of operand
// `k` under `strides[k]`.
template <size_t N, typename Fn>
void ForEachElement(llvm::ArrayRef<int64_t> out_shape,
                    const OperandStrides<N>& strides, Fn&& fn) {
  const int64_t rank = out_shape.size();
  int64_t num_elements = 1;
  for (int64_t dim : out_shape) num_elements *= dim;
  if (num_elements == 0) return;

  std::array<int64_t, N> indices{};
  if (rank == 0) {
    fn(int64_t{0}, indices);
    return;
  }

  // Fast path: every operand is either laid out like the output (step 1) or a
  // scalar (step 0), so the whole output is a single flat row.
  SmallVector<int64_t> out_strides(rank, 1);
  for (int64_t d = rank - 2; d >= 0; --d) {
    out_strides[d] = out_strides[d + 1] * out_shape[d + 1];
  }
  std::array<int64_t, N> steps{};
  bool flat = true;
  for (size_t k = 0; k < N && flat; ++k) {
    bool contiguous = true;
    bool scalar = true;
    for (int64_t d = 0; d < rank; ++d) {
      if (out_shape[d] == 1) continue;
      if (strides[k][d] != 0) scalar = false;
      if (strides[k][d] != out_strides[d]) contiguous = false;
    }
    steps[k] = contiguous ? 1 : 0;
    flat = contiguous || scalar;
  }
  if (flat) {
    for (int64_t i = 0; i < num_elements; ++i) {
      for (size_t k = 0; k < N; ++k) indices[k] = i * steps[k];
      fn(i, indices);
    }
    return;
  }

  // General broadcasting: iterate the innermost dimension in a tight loop and
  // advance the outer dimensions once per row.
  const int64_t inner = out_shape[rank - 1];
  std::array<int64_t, N> inner_strides;
  for (size_t k = 0; k < N; ++k) inner_strides[k] = strides[k][rank - 1];
  std::array<int64_t, N> row_base{};
  SmallVector<int64_t> counter(rank - 1, 0);
  const int64_t num_rows = num_elements / inner;
  for (int64_t row = 0; row < num_rows; ++row) {
    indices = row_base;
    const int64_t row_offset = row * inner;
    for (int64_t j = 0; j < inner; ++j) {
      fn(row_offset + j, indices);
      for (size_t k = 0; k < N; ++k) indices[k] += inner_strides[k];
    }
    for (int64_t d = rank - 2; d >= 0; --d) {
      ++counter[d];
      for (size_t k = 0; k < N; ++k) row_base[k] += strides[k][d];
      if (counter[d] < out_shape[d]) break;
      for (size_t k = 0; k < N; ++k) {
        row_base[k] -= strides[k][d] * out_shape[d];
      }
      counter[d] = 0;
    }
  }
}

enum class Activation { kNone, kRelu, kRelu6, kReluN1To1 };

std::optional<Activation> ParseActivation(StringRef name) {
  if (name == "NONE") return Activation::kNone;
  if (name == "RELU") return Activation::kRelu;
  if (name == "RELU6") return Activation::kRelu6;
  if (name == "RELU_N1_TO_1") return Activation::kReluN1To1;
  return std::nullopt;
}

// Clamps the `num_elements` values at `out` according to `activation`. The
// clamp bounds are exactly representable in every supported type, so clamping
// after rounding equals clamping before rounding.
template <typename T>
void ApplyActivation(Activation activation, char* out, int64_t num_elements) {
  float lo, hi;
  switch (activation) {
    case Activation::kNone:
      return;
    case Activation::kRelu:
      lo = 0.0f;
      hi = std::numeric_limits<float>::infinity();
      break;
    case Activation::kRelu6:
      lo = 0.0f;
      hi = 6.0f;
      break;
    case Activation::kReluN1To1:
      lo = -1.0f;
      hi = 1.0f;
      break;
  }
  for (int64_t i = 0; i < num_elements; ++i) {
    char* ptr = out + i * T::kBytes;
    const float value = T::Load(ptr);
    T::Store(ptr, value < lo ? lo : (value > hi ? hi : value));
  }
}

//===----------------------------------------------------------------------===//
// Per-op folding plans.
//===----------------------------------------------------------------------===//

// Describes how to compute the folded result of an op into a raw buffer.
struct FoldPlan {
  // Whether output element `i` only depends on element `i` of every operand
  // whose type equals the result type. Such an operand's buffer may be reused
  // for the result.
  bool elementwise = false;
  // Invoked once per fold; the per-element work inside is fully specialized.
  std::function<void(char* out)> compute;
};

// The `Visit*Fn` helpers call `visitor(fn)` with a concrete (non type-erased)
// functor implementing `op`, and return whether `op` is of the visited kind.

template <typename Visitor>
bool VisitUnaryFn(mlir::Operation* op, Visitor&& visitor) {
  if (isa<ExpOp>(op)) {
    visitor([](float x) { return std::exp(x); });
  } else if (isa<LogOp>(op)) {
    visitor([](float x) { return std::log(x); });
  } else if (isa<SinOp>(op)) {
    visitor([](float x) { return std::sin(x); });
  } else if (isa<CosOp>(op)) {
    visitor([](float x) { return std::cos(x); });
  } else if (isa<NegOp>(op)) {
    visitor([](float x) { return -x; });
  } else if (isa<AbsOp>(op)) {
    visitor([](float x) { return std::fabs(x); });
  } else if (isa<SqrtOp>(op)) {
    visitor([](float x) { return std::sqrt(x); });
  } else if (isa<RsqrtOp>(op)) {
    visitor([](float x) { return 1.0f / std::sqrt(x); });
  } else if (isa<TanhOp>(op)) {
    visitor([](float x) { return std::tanh(x); });
  } else if (isa<LogisticOp>(op)) {
    visitor([](float x) { return 1.0f / (1.0f + std::exp(-x)); });
  } else if (auto gelu = dyn_cast<GeluOp>(op)) {
    if (gelu.getApproximate()) {
      visitor([](float x) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + std::tanh(inner));
      });
    } else {
      visitor([](float x) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return 0.5f * x * std::erfc(-x * kInvSqrt2);
      });
    }
  } else {
    return false;
  }
  return true;
}

template <typename Visitor>
bool VisitBinaryFn(mlir::Operation* op, Visitor&& visitor) {
  if (isa<AddOp>(op)) {
    visitor([](float a, float b) { return a + b; });
  } else if (isa<SubOp>(op)) {
    visitor([](float a, float b) { return a - b; });
  } else if (isa<MulOp>(op)) {
    visitor([](float a, float b) { return a * b; });
  } else if (isa<DivOp>(op)) {
    visitor([](float a, float b) { return a / b; });
  } else if (isa<MaximumOp>(op)) {
    // Matches the TFLite reference kernels.
    visitor([](float a, float b) { return a > b ? a : b; });
  } else if (isa<MinimumOp>(op)) {
    visitor([](float a, float b) { return a < b ? a : b; });
  } else {
    return false;
  }
  return true;
}

template <typename Visitor>
bool VisitCompareFn(mlir::Operation* op, Visitor&& visitor) {
  if (isa<GreaterOp>(op)) {
    visitor([](float a, float b) { return a > b; });
  } else if (isa<GreaterEqualOp>(op)) {
    visitor([](float a, float b) { return a >= b; });
  } else if (isa<LessOp>(op)) {
    visitor([](float a, float b) { return a < b; });
  } else if (isa<LessEqualOp>(op)) {
    visitor([](float a, float b) { return a <= b; });
  } else if (isa<EqualOp>(op)) {
    visitor([](float a, float b) { return a == b; });
  } else if (isa<NotEqualOp>(op)) {
    visitor([](float a, float b) { return a != b; });
  } else {
    return false;
  }
  return true;
}

std::optional<StringRef> GetFusedActivation(mlir::Operation* op) {
  if (auto add = dyn_cast<AddOp>(op)) return add.getFusedActivationFunction();
  if (auto sub = dyn_cast<SubOp>(op)) return sub.getFusedActivationFunction();
  if (auto mul = dyn_cast<MulOp>(op)) return mul.getFusedActivationFunction();
  if (auto div = dyn_cast<DivOp>(op)) return div.getFusedActivationFunction();
  return std::nullopt;
}

bool IsSupportedOp(mlir::Operation* op) {
  auto ignore = [](auto) {};
  return VisitUnaryFn(op, ignore) || VisitBinaryFn(op, ignore) ||
         VisitCompareFn(op, ignore) ||
         isa<SelectOp, SelectV2Op, ConcatenationOp, CastOp, SliceOp>(op);
}

template <typename Fn>
std::optional<FoldPlan> PlanUnary(llvm::ArrayRef<ConstantView> views,
                                  mlir::ShapedType result_type, Fn fn) {
  if (views.size() != 1 || views[0].type != result_type) return std::nullopt;
  std::optional<FloatKind> kind = GetFloatKind(result_type.getElementType());
  if (!kind) return std::nullopt;
  const ConstantView* in = &views[0];
  const int64_t num_elements = result_type.getNumElements();
  FoldPlan plan;
  plan.elementwise = true;
  plan.compute = [=, kind = *kind](char* out) {
    DispatchFloatKind(kind, [&](auto traits) {
      using T = decltype(traits);
      // The single operand of a resource fold is never a splat.
      const char* src = in->Data();
      for (int64_t i = 0; i < num_elements; ++i) {
        T::Store(out + i * T::kBytes, fn(T::Load(src + i * T::kBytes)));
      }
    });
  };
  return plan;
}

template <typename Fn>
std::optional<FoldPlan> PlanBinary(mlir::Operation* op,
                                   llvm::ArrayRef<ConstantView> views,
                                   mlir::ShapedType result_type, Fn fn) {
  if (views.size() != 2) return std::nullopt;
  Type element_type = result_type.getElementType();
  std::optional<FloatKind> kind = GetFloatKind(element_type);
  if (!kind || views[0].type.getElementType() != element_type ||
      views[1].type.getElementType() != element_type) {
    return std::nullopt;
  }
  Activation activation = Activation::kNone;
  if (std::optional<StringRef> name = GetFusedActivation(op)) {
    std::optional<Activation> parsed = ParseActivation(*name);
    if (!parsed) return std::nullopt;
    activation = *parsed;
  }
  SmallVector<int64_t> out_shape(result_type.getShape());
  std::optional<OperandStrides<2>> strides =
      GetAllOperandStrides<2>(views, out_shape);
  if (!strides) return std::nullopt;
  const ConstantView* lhs = &views[0];
  const ConstantView* rhs = &views[1];
  const int64_t num_elements = result_type.getNumElements();
  FoldPlan plan;
  plan.elementwise = true;
  plan.compute = [=, kind = *kind, strides = std::move(*strides)](char* out) {
    DispatchFloatKind(kind, [&](auto traits) {
      using T = decltype(traits);
      const char* a = lhs->Data();
      const char* b = rhs->Data();
      ForEachElement<2>(out_shape, strides,
                        [&](int64_t i, const std::array<int64_t, 2>& idx) {
                          T::Store(out + i * T::kBytes,
                                   fn(T::Load(a + idx[0] * T::kBytes),
                                      T::Load(b + idx[1] * T::kBytes)));
                        });
      ApplyActivation<T>(activation, out, num_elements);
    });
  };
  return plan;
}

template <typename Fn>
std::optional<FoldPlan> PlanCompare(llvm::ArrayRef<ConstantView> views,
                                    mlir::ShapedType result_type, Fn fn) {
  if (views.size() != 2 || !result_type.getElementType().isInteger(1)) {
    return std::nullopt;
  }
  Type element_type = views[0].type.getElementType();
  std::optional<FloatKind> kind = GetFloatKind(element_type);
  if (!kind || views[1].type.getElementType() != element_type) {
    return std::nullopt;
  }
  SmallVector<int64_t> out_shape(result_type.getShape());
  std::optional<OperandStrides<2>> strides =
      GetAllOperandStrides<2>(views, out_shape);
  if (!strides) return std::nullopt;
  const ConstantView* lhs = &views[0];
  const ConstantView* rhs = &views[1];
  FoldPlan plan;
  // The result type differs from the operand types, so no operand buffer can
  // be reused.
  plan.elementwise = false;
  plan.compute = [=, kind = *kind, strides = std::move(*strides)](char* out) {
    DispatchFloatKind(kind, [&](auto traits) {
      using T = decltype(traits);
      const char* a = lhs->Data();
      const char* b = rhs->Data();
      ForEachElement<2>(out_shape, strides,
                        [&](int64_t i, const std::array<int64_t, 2>& idx) {
                          out[i] = fn(T::Load(a + idx[0] * T::kBytes),
                                      T::Load(b + idx[1] * T::kBytes))
                                       ? 1
                                       : 0;
                        });
    });
  };
  return plan;
}

// Copies `size` bytes from `src` to `dst`, which may be the same address when
// folding in place.
template <int64_t kSize>
void CopyElement(char* dst, const char* src, int64_t /*size*/) {
  char tmp[kSize];
  std::memcpy(tmp, src, kSize);
  std::memcpy(dst, tmp, kSize);
}

template <>
void CopyElement<0>(char* dst, const char* src, int64_t size) {
  std::memmove(dst, src, size);
}

// Runs the select loop with a copy specialized for `kSize`-byte elements, or a
// generic copy when `kSize` is 0.
template <int64_t kSize>
void SelectLoop(llvm::ArrayRef<int64_t> out_shape,
                const OperandStrides<3>& strides, const char* cond,
                const char* x, const char* y, int64_t element_bytes,
                char* out) {
  ForEachElement<3>(
      out_shape, strides, [&](int64_t i, const std::array<int64_t, 3>& idx) {
        const char* src = cond[idx[0]] ? x + idx[1] * element_bytes
                                       : y + idx[2] * element_bytes;
        CopyElement<kSize>(out + i * element_bytes, src, element_bytes);
      });
}

std::optional<FoldPlan> PlanSelect(mlir::Operation* op,
                                   llvm::ArrayRef<ConstantView> views,
                                   mlir::ShapedType result_type) {
  if (views.size() != 3) return std::nullopt;
  const ConstantView& cond = views[0];
  if (!cond.type.getElementType().isInteger(1)) return std::nullopt;
  Type element_type = result_type.getElementType();
  if (IsSubByteNonBool(element_type) ||
      views[1].type.getElementType() != element_type ||
      views[2].type.getElementType() != element_type) {
    return std::nullopt;
  }
  SmallVector<int64_t> out_shape(result_type.getShape());
  OperandStrides<3> strides;
  if (isa<SelectV2Op>(op)) {
    std::optional<OperandStrides<3>> s =
        GetAllOperandStrides<3>(views, out_shape);
    if (!s) return std::nullopt;
    strides = std::move(*s);
  } else {
    // tfl.select requires `x` and `y` to have the result shape. `condition`
    // either has the result shape, is a scalar, or is a rank-1 tensor that
    // selects along the first dimension.
    for (int k = 1; k < 3; ++k) {
      if (views[k].type.getShape() != llvm::ArrayRef<int64_t>(out_shape)) {
        return std::nullopt;
      }
    }
    llvm::ArrayRef<int64_t> cond_shape = cond.type.getShape();
    SmallVector<int64_t> cond_strides(out_shape.size(), 0);
    if (cond.splat || cond_shape.empty()) {
      // All zero strides.
    } else if (cond_shape == llvm::ArrayRef<int64_t>(out_shape)) {
      cond_strides = *GetBroadcastStrides(cond_shape, out_shape);
    } else if (cond_shape.size() == 1 && !out_shape.empty() &&
               cond_shape[0] == out_shape[0]) {
      cond_strides[0] = 1;
    } else {
      return std::nullopt;
    }
    strides[0] = std::move(cond_strides);
    for (int k = 1; k < 3; ++k) {
      strides[k] = *GetOperandStrides(views[k], out_shape);
    }
  }
  const ConstantView* c = &views[0];
  const ConstantView* x = &views[1];
  const ConstantView* y = &views[2];
  const int64_t element_bytes = x->element_bytes;
  FoldPlan plan;
  plan.elementwise = true;
  plan.compute = [=, strides = std::move(strides)](char* out) {
    const char* cond_data = c->Data();
    const char* x_data = x->Data();
    const char* y_data = y->Data();
    switch (element_bytes) {
      case 1:
        SelectLoop<1>(out_shape, strides, cond_data, x_data, y_data,
                      element_bytes, out);
        break;
      case 2:
        SelectLoop<2>(out_shape, strides, cond_data, x_data, y_data,
                      element_bytes, out);
        break;
      case 4:
        SelectLoop<4>(out_shape, strides, cond_data, x_data, y_data,
                      element_bytes, out);
        break;
      case 8:
        SelectLoop<8>(out_shape, strides, cond_data, x_data, y_data,
                      element_bytes, out);
        break;
      default:
        SelectLoop<0>(out_shape, strides, cond_data, x_data, y_data,
                      element_bytes, out);
        break;
    }
  };
  return plan;
}

std::optional<FoldPlan> PlanConcatenation(ConcatenationOp op,
                                          llvm::ArrayRef<ConstantView> views,
                                          mlir::ShapedType result_type) {
  if (op.getFusedActivationFunction() != "NONE" || views.empty()) {
    return std::nullopt;
  }
  llvm::ArrayRef<int64_t> out_shape = result_type.getShape();
  const int64_t rank = out_shape.size();
  int64_t axis = static_cast<int32_t>(op.getAxis());
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) return std::nullopt;

  Type element_type = result_type.getElementType();
  if (IsSubByteNonBool(element_type)) return std::nullopt;
  int64_t axis_total = 0;
  for (const ConstantView& view : views) {
    if (view.type.getElementType() != element_type) {
      return std::nullopt;
    }
    llvm::ArrayRef<int64_t> shape = view.type.getShape();
    if (static_cast<int64_t>(shape.size()) != rank) return std::nullopt;
    for (int64_t d = 0; d < rank; ++d) {
      if (d != axis && shape[d] != out_shape[d]) return std::nullopt;
    }
    axis_total += shape[axis];
  }
  if (axis_total != out_shape[axis]) return std::nullopt;

  int64_t outer = 1;
  for (int64_t d = 0; d < axis; ++d) outer *= out_shape[d];
  int64_t inner = 1;
  for (int64_t d = axis + 1; d < rank; ++d) inner *= out_shape[d];

  SmallVector<const ConstantView*> inputs;
  for (const ConstantView& view : views) inputs.push_back(&view);
  const int64_t element_bytes = views[0].element_bytes;
  FoldPlan plan;
  plan.elementwise = false;
  plan.compute = [=](char* out) {
    char* dst = out;
    for (int64_t o = 0; o < outer; ++o) {
      for (const ConstantView* in : inputs) {
        const int64_t chunk_bytes =
            in->type.getDimSize(axis) * inner * element_bytes;
        if (in->splat) {
          for (int64_t j = 0; j < chunk_bytes; j += element_bytes) {
            std::memcpy(dst + j, in->Data(), element_bytes);
          }
        } else {
          std::memcpy(dst, in->Data() + o * chunk_bytes, chunk_bytes);
        }
        dst += chunk_bytes;
      }
    }
  };
  return plan;
}

// Extracts the raw low `bit_width` bits for element `index` from a sub-byte
// (i2 or i4) integer `ConstantView` (packed or unpacked).
uint8_t LoadSubByteRaw(const ConstantView& view, int64_t index) {
  const char* src = view.Data();
  const uint8_t mask = static_cast<uint8_t>((1u << view.bit_width) - 1u);
  if (view.packed_sub_byte) {
    const int64_t elems_per_byte = 8 / view.bit_width;
    const uint8_t byte = static_cast<uint8_t>(src[index / elems_per_byte]);
    return (byte >> ((index % elems_per_byte) * view.bit_width)) & mask;
  }
  return static_cast<uint8_t>(src[index]) & mask;
}

// Loads element `index` from a signed/signless integer `ConstantView` (width >=
// 2) as a sign-extended int64.
int64_t LoadSignedInt(const ConstantView& view, int64_t index) {
  const char* src = view.Data();
  switch (view.bit_width) {
    case 2:
    case 4: {
      const uint8_t raw = LoadSubByteRaw(view, index);
      const int shift = 8 - static_cast<int>(view.bit_width);
      return static_cast<int64_t>(static_cast<int8_t>(raw << shift) >> shift);
    }
    case 8: {
      int8_t v;
      std::memcpy(&v, src + index, sizeof(v));
      return v;
    }
    case 16: {
      int16_t v;
      std::memcpy(&v, src + index * 2, sizeof(v));
      return v;
    }
    case 32: {
      int32_t v;
      std::memcpy(&v, src + index * 4, sizeof(v));
      return v;
    }
    case 64: {
      int64_t v;
      std::memcpy(&v, src + index * 8, sizeof(v));
      return v;
    }
    default:
      return 0;
  }
}

// Loads element `index` from an unsigned or i1 `ConstantView` as a
// zero-extended uint64.
uint64_t LoadUnsignedInt(const ConstantView& view, int64_t index) {
  const char* src = view.Data();
  switch (view.bit_width) {
    case 1:
      return static_cast<uint8_t>(src[index]) != 0 ? 1u : 0u;
    case 2:
    case 4:
      return LoadSubByteRaw(view, index);
    case 8: {
      uint8_t v;
      std::memcpy(&v, src + index, sizeof(v));
      return v;
    }
    case 16: {
      uint16_t v;
      std::memcpy(&v, src + index * 2, sizeof(v));
      return v;
    }
    case 32: {
      uint32_t v;
      std::memcpy(&v, src + index * 4, sizeof(v));
      return v;
    }
    case 64: {
      uint64_t v;
      std::memcpy(&v, src + index * 8, sizeof(v));
      return v;
    }
    default:
      return 0;
  }
}

void StoreInt(char* out, int64_t index, int64_t out_bit_width, uint64_t bits) {
  switch (out_bit_width) {
    case 1:
      out[index] = bits != 0 ? 1 : 0;
      break;
    case 8: {
      uint8_t v = static_cast<uint8_t>(bits);
      std::memcpy(out + index, &v, sizeof(v));
      break;
    }
    case 16: {
      uint16_t v = static_cast<uint16_t>(bits);
      std::memcpy(out + index * 2, &v, sizeof(v));
      break;
    }
    case 32: {
      uint32_t v = static_cast<uint32_t>(bits);
      std::memcpy(out + index * 4, &v, sizeof(v));
      break;
    }
    case 64: {
      std::memcpy(out + index * 8, &bits, sizeof(bits));
      break;
    }
    default:
      break;
  }
}

// Folds `tfl.cast` on integer resource constants (including packed sub-byte
// i2/i4 weights) to integer or float types. Float-to-float casts are left to
// `ResourceOpFolder<CastOp>` so `fold_fp16_resource_casts` continues to govern
// fp16/bf16 weight casts.
std::optional<FoldPlan> PlanCast(CastOp /*op*/,
                                 llvm::ArrayRef<ConstantView> views,
                                 mlir::ShapedType result_type) {
  if (views.size() != 1) return std::nullopt;
  const ConstantView& in = views[0];
  if (in.type.getShape() != result_type.getShape()) return std::nullopt;

  auto in_int = mlir::dyn_cast<IntegerType>(in.type.getElementType());
  if (!in_int) return std::nullopt;
  const int64_t in_bits = in_int.getWidth();
  if (in_bits != 1 && in_bits != 2 && in_bits != 4 && in_bits != 8 &&
      in_bits != 16 && in_bits != 32 && in_bits != 64) {
    return std::nullopt;
  }
  const bool in_unsigned = in_int.isUnsigned() || in_bits == 1;

  Type out_elem = result_type.getElementType();
  const int64_t num_elements = result_type.getNumElements();
  const ConstantView* in_ptr = &in;

  if (std::optional<FloatKind> out_float = GetFloatKind(out_elem)) {
    FoldPlan plan;
    plan.elementwise = false;
    plan.compute = [=, kind = *out_float](char* out) {
      DispatchFloatKind(kind, [&](auto traits) {
        using T = decltype(traits);
        for (int64_t i = 0; i < num_elements; ++i) {
          const float f = in_unsigned
                              ? static_cast<float>(LoadUnsignedInt(*in_ptr, i))
                              : static_cast<float>(LoadSignedInt(*in_ptr, i));
          T::Store(out + i * T::kBytes, f);
        }
      });
    };
    return plan;
  }

  if (auto out_int = mlir::dyn_cast<IntegerType>(out_elem)) {
    if (!out_int.isSignless()) return std::nullopt;
    const int64_t out_bits = out_int.getWidth();
    if (out_bits != 1 && out_bits != 8 && out_bits != 16 && out_bits != 32 &&
        out_bits != 64) {
      return std::nullopt;
    }
    FoldPlan plan;
    plan.elementwise = false;
    plan.compute = [=](char* out) {
      for (int64_t i = 0; i < num_elements; ++i) {
        const uint64_t bits =
            in_unsigned
                ? LoadUnsignedInt(*in_ptr, i)
                : static_cast<uint64_t>(LoadSignedInt(*in_ptr, i));
        StoreInt(out, i, out_bits, bits);
      }
    };
    return plan;
  }

  return std::nullopt;
}

std::optional<FoldPlan> PlanSlice(SliceOp op,
                                  llvm::ArrayRef<ConstantView> views,
                                  mlir::ShapedType result_type) {
  if (views.size() != 3) return std::nullopt;
  const ConstantView& in = views[0];
  const ConstantView& begin_view = views[1];
  const ConstantView& size_view = views[2];

  Type element_type = result_type.getElementType();
  if (in.type.getElementType() != element_type ||
      IsSubByteNonBool(element_type)) {
    return std::nullopt;
  }

  llvm::ArrayRef<int64_t> in_shape = in.type.getShape();
  llvm::ArrayRef<int64_t> out_shape = result_type.getShape();
  const int64_t rank = in_shape.size();
  if (static_cast<int64_t>(out_shape.size()) != rank) return std::nullopt;

  auto is_index_tensor = [rank](const ConstantView& v) {
    auto int_type = mlir::dyn_cast<IntegerType>(v.type.getElementType());
    return v.type.getRank() == 1 && v.type.getNumElements() == rank &&
           int_type && int_type.isSignless() &&
           (int_type.getWidth() == 32 || int_type.getWidth() == 64);
  };
  if (!is_index_tensor(begin_view) || !is_index_tensor(size_view)) {
    return std::nullopt;
  }

  SmallVector<int64_t> begins(rank);
  for (int64_t d = 0; d < rank; ++d) {
    const int64_t b = LoadSignedInt(begin_view, begin_view.splat ? 0 : d);
    if (b < 0 || b > in_shape[d]) return std::nullopt;
    int64_t s = LoadSignedInt(size_view, size_view.splat ? 0 : d);
    if (s == -1) s = in_shape[d] - b;
    if (s < 0 || s > in_shape[d] - b || s != out_shape[d]) {
      return std::nullopt;
    }
    begins[d] = b;
  }

  const ConstantView* in_ptr = &in;
  const int64_t element_bytes = in.element_bytes;
  const int64_t out_elements = result_type.getNumElements();

  FoldPlan plan;
  plan.elementwise = false;
  if (out_elements == 0) {
    plan.compute = [](char*) {};
    return plan;
  }
  if (in.splat) {
    plan.compute = [=](char* out) {
      for (int64_t i = 0; i < out_elements; ++i) {
        std::memcpy(out + i * element_bytes, in_ptr->Data(), element_bytes);
      }
    };
    return plan;
  }
  if (rank == 0) {
    plan.compute = [=](char* out) {
      std::memcpy(out, in_ptr->Data(), element_bytes);
    };
    return plan;
  }

  // Coalesce trailing dimensions that are copied in full (or the innermost
  // slice dimension) into a single contiguous memcpy chunk.
  int64_t split_dim = rank - 1;
  while (split_dim > 0 && begins[split_dim] == 0 &&
         out_shape[split_dim] == in_shape[split_dim]) {
    --split_dim;
  }
  int64_t chunk_elems = 1;
  for (int64_t d = split_dim; d < rank; ++d) chunk_elems *= out_shape[d];
  const int64_t chunk_bytes = chunk_elems * element_bytes;

  SmallVector<int64_t> in_strides(rank, 1);
  for (int64_t d = rank - 2; d >= 0; --d) {
    in_strides[d] = in_strides[d + 1] * in_shape[d + 1];
  }
  const int64_t inner_offset_elems = begins[split_dim] * in_strides[split_dim];
  const int64_t outer_chunks = out_elements / chunk_elems;
  SmallVector<int64_t> outer_shape(out_shape.begin(),
                                   out_shape.begin() + split_dim);
  SmallVector<int64_t> outer_begins(begins.begin(), begins.begin() + split_dim);
  SmallVector<int64_t> outer_in_strides(in_strides.begin(),
                                        in_strides.begin() + split_dim);

  plan.compute = [=](char* out) {
    const char* src = in_ptr->Data();
    char* dst = out;
    SmallVector<int64_t> coords(split_dim, 0);
    for (int64_t c = 0; c < outer_chunks; ++c) {
      int64_t src_elem = inner_offset_elems;
      for (int64_t d = 0; d < split_dim; ++d) {
        src_elem += (outer_begins[d] + coords[d]) * outer_in_strides[d];
      }
      std::memcpy(dst, src + src_elem * element_bytes, chunk_bytes);
      dst += chunk_bytes;
      for (int64_t d = split_dim - 1; d >= 0; --d) {
        if (++coords[d] < outer_shape[d]) break;
        coords[d] = 0;
      }
    }
  };
  return plan;
}

std::optional<FoldPlan> PlanFold(mlir::Operation* op,
                                 llvm::ArrayRef<ConstantView> views,
                                 mlir::ShapedType result_type) {
  std::optional<FoldPlan> plan;
  if (VisitUnaryFn(
          op, [&](auto fn) { plan = PlanUnary(views, result_type, fn); })) {
    return plan;
  }
  if (VisitBinaryFn(op, [&](auto fn) {
        plan = PlanBinary(op, views, result_type, fn);
      })) {
    return plan;
  }
  if (VisitCompareFn(
          op, [&](auto fn) { plan = PlanCompare(views, result_type, fn); })) {
    return plan;
  }
  if (isa<SelectOp, SelectV2Op>(op)) {
    return PlanSelect(op, views, result_type);
  }
  if (auto concat = dyn_cast<ConcatenationOp>(op)) {
    return PlanConcatenation(concat, views, result_type);
  }
  if (auto cast_op = dyn_cast<CastOp>(op)) {
    return PlanCast(cast_op, views, result_type);
  }
  if (auto slice_op = dyn_cast<SliceOp>(op)) {
    return PlanSlice(slice_op, views, result_type);
  }
  return std::nullopt;
}

// Returns whether the buffer behind `view` can hold the result of `op` without
// any other part of the module observing the mutation.
bool CanReuseBuffer(const ConstantView& view, mlir::Operation* op,
                    mlir::ShapedType result_type,
                    const ResourceRefCounts& refs) {
  if (!view.resource || !view.blob || !view.blob->isMutable()) return false;
  if (view.type != result_type) return false;
  if (refs.Get(view.resource) != 1) return false;
  return llvm::all_of(view.const_op->getUsers(),
                      [&](mlir::Operation* user) { return user == op; });
}

void TryFold(mlir::Operation* op, ResourceRefCounts& refs,
             int64_t max_growth_bytes) {
  if (op->getNumResults() != 1) return;
  auto result_type =
      mlir::dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!result_type || !result_type.hasStaticShape()) return;

  SmallVector<ConstantView> views;
  views.reserve(op->getNumOperands());
  bool has_resource = false;
  int64_t input_bytes = 0;
  for (mlir::Value operand : op->getOperands()) {
    std::optional<ConstantView> view = GetConstantView(operand);
    if (!view) return;
    has_resource |= static_cast<bool>(view->resource);
    input_bytes += view->stored_bytes;
    views.push_back(std::move(*view));
  }
  // Ops on DenseElementsAttr only are left to the regular folders.
  if (!has_resource) return;

  // `views` must not be resized after this point: the plan keeps pointers into
  // it.
  std::optional<FoldPlan> plan = PlanFold(op, views, result_type);
  if (!plan) return;

  Type element_type = result_type.getElementType();
  if (IsSubByteNonBool(element_type)) return;
  const int64_t element_bytes =
      element_type.isInteger(1) ? 1 : element_type.getIntOrFloatBitWidth() / 8;
  const int64_t output_bytes = result_type.getNumElements() * element_bytes;
  if (output_bytes > input_bytes && output_bytes > max_growth_bytes) return;

  const ConstantView* reused = nullptr;
  if (plan->elementwise) {
    for (const ConstantView& view : views) {
      if (CanReuseBuffer(view, op, result_type, refs)) {
        reused = &view;
        break;
      }
    }
  }

  mlir::Value replacement;
  if (reused) {
    plan->compute(reused->blob->getMutableData().data());
    replacement = reused->const_op->getResult(0);
  } else {
    AsmResourceBlob blob = HeapAsmResourceBlob::allocate(
        output_bytes, /*align=*/64, /*dataIsMutable=*/true);
    if (output_bytes > 0) plan->compute(blob.getMutableData().data());
    std::string base_key;
    for (const ConstantView& view : views) {
      if (view.resource) {
        base_key = view.resource.getRawHandle().getKey().str();
        break;
      }
    }
    auto new_attr = DenseResourceElementsAttr::get(
        result_type,
        absl::StrCat(base_key, "_", op->getName().stripDialect().str()),
        std::move(blob));
    refs.Add(new_attr);
    OpBuilder builder(op);
    replacement =
        arith::ConstantOp::create(builder, op->getLoc(), result_type, new_attr);
  }

  llvm::SmallSetVector<mlir::Operation*, 3> const_ops;
  for (const ConstantView& view : views) const_ops.insert(view.const_op);
  views.clear();

  op->getResult(0).replaceAllUsesWith(replacement);
  op->erase();

  // Erase constants that became dead and release buffers that are no longer
  // referenced by any attribute in the module.
  for (mlir::Operation* const_op : const_ops) {
    if (!const_op->use_empty()) continue;
    SmallVector<DenseResourceElementsAttr> dead;
    refs.Remove(const_op, dead);
    const_op->erase();
    for (DenseResourceElementsAttr attr : dead) {
      if (AsmResourceBlob* blob = GetResourceBlob(attr))
        *blob = AsmResourceBlob();
    }
  }
}

}  // namespace

LogicalResult FoldResourceElementwiseOps(ModuleOp module,
                                         int64_t max_growth_bytes) {
  ResourceRefCounts refs(module);
  // Pre-order visits producers before their consumers within a block, so a
  // chain of foldable ops collapses in a single sweep.
  SmallVector<mlir::Operation*> worklist;
  module.walk<WalkOrder::PreOrder>([&](mlir::Operation* op) {
    if (IsSupportedOp(op)) worklist.push_back(op);
  });
  for (mlir::Operation* op : worklist) TryFold(op, refs, max_growth_bytes);
  return success();
}

}  // namespace mlir::litert_compiler::tfl
