/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h"  // IWYU pragma: keep
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace litert_compiler {

#define GEN_PASS_DEF_BUILDSTABLEHLOCOMPOSITEPASS
#include "litert_compiler/stablehlo/transforms/stablehlo_passes.h.inc"

namespace {

// Checks if this operation is a MarkTensor operation used to mark the
// boundaries of a composite.
static bool IsMarkTensorOp(mlir::Operation* op) {
  if (op == nullptr) {
    return false;
  }
  if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
    return false;
  }
  if (!llvm::isa<mlir::stablehlo::CustomCallOp>(op)) {
    return false;
  }
  auto target_name =
      mlir::dyn_cast<mlir::StringAttr>(op->getAttr("call_target_name"));
  if (target_name == nullptr || target_name.str() != "mark_tensor") {
    return false;
  }
  return true;
}

// Lightweight RFC 8259 JSON parser that enforces a maximum nesting depth and
// preserves the lexical distinction between integer and floating-point numbers
// (e.g. `1` vs `1.0`), avoiding a dependency on jsoncpp.
struct JsonValue {
  enum class Kind { kNull, kBool, kInt, kFloat, kString, kArray, kObject };

  Kind kind = Kind::kNull;
  bool bool_val = false;
  int64_t int_val = 0;
  double float_val = 0.0;
  std::string str_val;
  std::vector<JsonValue> array_val;
  std::unordered_map<std::string, JsonValue> object_val;
};

class JsonParser {
 public:
  static constexpr int kMaxDepth = 128;

  static std::optional<JsonValue> Parse(llvm::StringRef input) {
    JsonParser parser(input);
    std::optional<JsonValue> val = parser.ParseValue();
    if (!val) {
      return std::nullopt;
    }
    parser.SkipWhitespace();
    if (parser.pos_ != parser.input_.size()) {
      return std::nullopt;
    }
    return val;
  }

 private:
  explicit JsonParser(llvm::StringRef input) : input_(input) {}

  void SkipWhitespace() {
    while (pos_ < input_.size()) {
      char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool ConsumeLiteral(llvm::StringRef literal) {
    if (input_.substr(pos_).starts_with(literal)) {
      pos_ += literal.size();
      return true;
    }
    return false;
  }

  std::optional<JsonValue> ParseValue() {
    SkipWhitespace();
    if (pos_ >= input_.size()) {
      return std::nullopt;
    }
    char c = input_[pos_];
    if (c == 'n') {
      if (!ConsumeLiteral("null")) return std::nullopt;
      return JsonValue{};
    }
    if (c == 't') {
      if (!ConsumeLiteral("true")) return std::nullopt;
      JsonValue v;
      v.kind = JsonValue::Kind::kBool;
      v.bool_val = true;
      return v;
    }
    if (c == 'f') {
      if (!ConsumeLiteral("false")) return std::nullopt;
      JsonValue v;
      v.kind = JsonValue::Kind::kBool;
      v.bool_val = false;
      return v;
    }
    if (c == '"') {
      auto str = ParseString();
      if (!str) return std::nullopt;
      JsonValue v;
      v.kind = JsonValue::Kind::kString;
      v.str_val = std::move(*str);
      return v;
    }
    if (c == '[') {
      return ParseArray();
    }
    if (c == '{') {
      return ParseObject();
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return ParseNumber();
    }
    return std::nullopt;
  }

  static void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  std::optional<uint16_t> ParseHex4() {
    if (pos_ + 4 > input_.size()) return std::nullopt;
    uint16_t val = 0;
    for (int i = 0; i < 4; ++i) {
      char c = input_[pos_++];
      val <<= 4;
      if (c >= '0' && c <= '9') {
        val |= static_cast<uint16_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<uint16_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<uint16_t>(c - 'A' + 10);
      } else {
        return std::nullopt;
      }
    }
    return val;
  }

  std::optional<std::string> ParseString() {
    if (pos_ >= input_.size() || input_[pos_] != '"') return std::nullopt;
    ++pos_;
    std::string out;
    while (pos_ < input_.size()) {
      unsigned char uc = static_cast<unsigned char>(input_[pos_++]);
      if (uc == '"') return out;
      if (uc < 0x20) return std::nullopt;
      if (uc != '\\') {
        out.push_back(static_cast<char>(uc));
        continue;
      }
      if (pos_ >= input_.size()) return std::nullopt;
      char esc = input_[pos_++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          auto hi = ParseHex4();
          if (!hi) return std::nullopt;
          uint32_t cp = *hi;
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (pos_ + 2 > input_.size() || input_[pos_] != '\\' ||
                input_[pos_ + 1] != 'u') {
              return std::nullopt;
            }
            pos_ += 2;
            auto lo = ParseHex4();
            if (!lo || *lo < 0xDC00 || *lo > 0xDFFF) return std::nullopt;
            cp = 0x10000 + (((cp - 0xD800) << 10) | (*lo - 0xDC00));
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            return std::nullopt;
          }
          AppendUtf8(out, cp);
          break;
        }
        default:
          return std::nullopt;
      }
    }
    return std::nullopt;
  }

  std::optional<JsonValue> ParseNumber() {
    size_t start = pos_;
    if (pos_ < input_.size() && input_[pos_] == '-') ++pos_;
    if (pos_ >= input_.size()) return std::nullopt;
    if (input_[pos_] == '0') {
      ++pos_;
    } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      return std::nullopt;
    }

    bool is_float = false;
    if (pos_ < input_.size() && input_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        return std::nullopt;
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < input_.size() &&
          (input_[pos_] == '+' || input_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        return std::nullopt;
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    }

    llvm::StringRef token = input_.slice(start, pos_);
    if (!is_float) {
      int64_t int_val = 0;
      auto [ptr, ec] =
          std::from_chars(token.data(), token.data() + token.size(), int_val);
      if (ec == std::errc() && ptr == token.data() + token.size()) {
        JsonValue v;
        v.kind = JsonValue::Kind::kInt;
        v.int_val = int_val;
        return v;
      }
    }
    double float_val = 0.0;
    auto [ptr, ec] =
        std::from_chars(token.data(), token.data() + token.size(), float_val);
    if (ec != std::errc() || ptr != token.data() + token.size() ||
        !std::isfinite(float_val)) {
      return std::nullopt;
    }
    JsonValue v;
    v.kind = JsonValue::Kind::kFloat;
    v.float_val = float_val;
    return v;
  }

  std::optional<JsonValue> ParseArray() {
    if (++depth_ > kMaxDepth) return std::nullopt;
    ++pos_;  // consume '['
    JsonValue v;
    v.kind = JsonValue::Kind::kArray;
    SkipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == ']') {
      ++pos_;
      --depth_;
      return v;
    }
    while (true) {
      auto elem = ParseValue();
      if (!elem) return std::nullopt;
      v.array_val.push_back(std::move(*elem));
      SkipWhitespace();
      if (pos_ >= input_.size()) return std::nullopt;
      if (input_[pos_] == ']') {
        ++pos_;
        --depth_;
        return v;
      }
      if (input_[pos_] != ',') return std::nullopt;
      ++pos_;
    }
  }

  std::optional<JsonValue> ParseObject() {
    if (++depth_ > kMaxDepth) return std::nullopt;
    ++pos_;  // consume '{'
    JsonValue v;
    v.kind = JsonValue::Kind::kObject;
    SkipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == '}') {
      ++pos_;
      --depth_;
      return v;
    }
    while (true) {
      SkipWhitespace();
      auto key = ParseString();
      if (!key) return std::nullopt;
      SkipWhitespace();
      if (pos_ >= input_.size() || input_[pos_] != ':') return std::nullopt;
      ++pos_;
      auto val = ParseValue();
      if (!val) return std::nullopt;
      v.object_val[std::move(*key)] = std::move(*val);
      SkipWhitespace();
      if (pos_ >= input_.size()) return std::nullopt;
      if (input_[pos_] == '}') {
        ++pos_;
        --depth_;
        return v;
      }
      if (input_[pos_] != ',') return std::nullopt;
      ++pos_;
    }
  }

  llvm::StringRef input_;
  size_t pos_ = 0;
  int depth_ = 0;
};

struct BoundaryMetadata {
  std::string name;
  std::string id;
  int64_t pos;
  bool is_input;
  std::unordered_map<std::string, JsonValue> attrs;

  auto boundary_key() const { return absl::StrCat(name, "__@@__", id); }

  auto uid() const { return std::forward_as_tuple(name, id, pos, is_input); }

  bool operator==(const BoundaryMetadata& other) const {
    return uid() == other.uid();
  }
  bool operator<(const BoundaryMetadata& other) const {
    return uid() < other.uid();
  }

  static std::unique_ptr<BoundaryMetadata> Parse(llvm::StringRef str_ref) {
    std::optional<JsonValue> root = JsonParser::Parse(str_ref);
    if (!root || root->kind != JsonValue::Kind::kObject) {
      return nullptr;
    }
    return Build(root->object_val);
  }

 private:
  static std::unique_ptr<BoundaryMetadata> Build(
      const std::unordered_map<std::string, JsonValue>& json) {
    BoundaryMetadata metadata;

    auto name_it = json.find("name");
    auto id_it = json.find("id");
    auto pos_it = json.find("pos");
    auto is_input_it = json.find("is_input");
    if (name_it == json.end() ||
        name_it->second.kind != JsonValue::Kind::kString ||
        id_it == json.end() || id_it->second.kind != JsonValue::Kind::kString ||
        pos_it == json.end() || pos_it->second.kind != JsonValue::Kind::kInt ||
        pos_it->second.int_val < 0 || is_input_it == json.end() ||
        is_input_it->second.kind != JsonValue::Kind::kBool) {
      return nullptr;
    }
    metadata.name = name_it->second.str_val;
    metadata.id = id_it->second.str_val;
    metadata.pos = pos_it->second.int_val;
    metadata.is_input = is_input_it->second.bool_val;

    auto attrs_it = json.find("attr");
    if (attrs_it != json.end() &&
        attrs_it->second.kind == JsonValue::Kind::kObject) {
      metadata.attrs = attrs_it->second.object_val;
    }
    return std::make_unique<BoundaryMetadata>(std::move(metadata));
  }
};

class BuildStableHLOCompositePass
    : public impl::BuildStableHLOCompositePassBase<
          BuildStableHLOCompositePass> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BuildStableHLOCompositePass);

  void runOnOperation() override {
    mlir::ModuleOp module_op = getOperation();
    llvm::SmallVector<mlir::func::FuncOp> func_ops(
        module_op.getOps<mlir::func::FuncOp>());
    for (mlir::func::FuncOp& func_op : func_ops) {
      llvm::DenseMap<const mlir::Operation*, size_t> op_order_map =
          BuildOpOrderMap(func_op);
      llvm::SmallVector<llvm::SmallVector<mlir::Operation*>>
          boundary_output_ops_map = BuildBoundaryOutputOpsMap(func_op);

      for (const auto& ops : boundary_output_ops_map) {
        if (mlir::failed(BuildStableHLOComposite(ops, op_order_map))) {
          func_op.emitError() << "failed to build composite.";
          return signalPassFailure();
        }
      }
    }

    // Remove mark_tensor custom_call ops.
    getOperation()->walk([](mlir::stablehlo::CustomCallOp op) {
      if (!IsMarkTensorOp(op.getOperation())) {
        return;
      }
      mlir::Value original_value = op.getOperand(0);

      for (mlir::Value result : op.getResults()) {
        result.replaceAllUsesWith(original_value);
      }
      op.erase();
    });

    getOperation()->walk([&](mlir::stablehlo::CompositeOp composite_op) {
      if (IsCompositeOpOutlined(composite_op)) {
        // According to the design of torch API, each boundary has one and only
        // one usage in the entire model, which corresponds to one unique
        // composite op in module. If the composite op is marked as
        // outlined, there should be a same composite op nested in another
        // composite op, and this composite op should be unused and safe to
        // erase.
        EraseCompositeOp(composite_op);
      }
    });
  }

 private:
  void MarkCompositeOpOutlined(mlir::stablehlo::CompositeOp composite_op) {
    composite_op->setAttr("_outlined_to_be_erased",
                          mlir::UnitAttr::get(composite_op.getContext()));
  }

  bool IsCompositeOpOutlined(mlir::stablehlo::CompositeOp composite_op) {
    return composite_op->hasAttr("_outlined_to_be_erased");
  }

  void EraseCompositeOp(mlir::stablehlo::CompositeOp composite_op) {
    // CompositeOps have side effects and are not eligible for CSE. This
    // function replaces a CompositeOp with a semantically equivalent
    // 'dummy_to_be_erased' CustomCallOp that *lacks* side effects. This allows
    // the CSE pass to eliminate the dummy op and, transitively, any users of
    // the original CompositeOp.
    mlir::OpBuilder builder(&getContext());

    builder.setInsertionPointAfter(composite_op);
    auto dummy_op = mlir::stablehlo::CustomCallOp::create(
        builder, composite_op.getLoc(), composite_op.getResultTypes(),
        composite_op.getOperands(),
        llvm::SmallVector<NamedAttribute>{
            builder.getNamedAttr("call_target_name",
                                 builder.getStringAttr("dummy_to_be_erased")),
            builder.getNamedAttr(
                "has_side_effect",
                builder.getIntegerAttr(builder.getI1Type(), 0)),
        });

    for (auto [old_result, new_result] :
         llvm::zip(composite_op.getResults(), dummy_op.getResults())) {
      old_result.replaceAllUsesWith(new_result);
    }
    composite_op.erase();
  }

  llvm::DenseMap<const mlir::Operation*, size_t> BuildOpOrderMap(
      mlir::func::FuncOp func_op) const {
    llvm::DenseMap<const mlir::Operation*, size_t> op_order_map;
    for (const auto& op : llvm::enumerate(func_op.getOps())) {
      op_order_map[&op.value()] = op.index();
    }
    return op_order_map;
  }

  llvm::SmallVector<llvm::SmallVector<mlir::Operation*>>
  BuildBoundaryOutputOpsMap(mlir::func::FuncOp func_op) {
    std::unordered_map<std::string, llvm::SmallVector<mlir::Operation*>>
        boundary_output_ops;

    llvm::SetVector<std::string, std::vector<std::string>,
                    std::unordered_set<std::string>>
        ordered_boundary_keys;

    for (auto op : func_op.getOps<mlir::stablehlo::CustomCallOp>()) {
      auto metadata_or = GetBoundaryMetadata(op);
      if (mlir::failed(metadata_or)) {
        continue;
      }

      std::unique_ptr<BoundaryMetadata> metadata = std::move(*metadata_or);
      if (metadata == nullptr || metadata->is_input) {
        continue;
      }

      std::string boundary_key = metadata->boundary_key();
      auto& output_ops = boundary_output_ops[boundary_key];
      if (metadata->pos >= output_ops.size()) {
        output_ops.resize(metadata->pos + 1, nullptr);
      }
      output_ops[metadata->pos] = op.getOperation();

      // Update the boundary order, which is determined by the order of the
      // last output op of each boundary.
      ordered_boundary_keys.remove(boundary_key);
      ordered_boundary_keys.insert(boundary_key);
    }

    llvm::SmallVector<llvm::SmallVector<mlir::Operation*>>
        ordered_boundary_output_ops;
    for (const auto& boundary_key : ordered_boundary_keys) {
      ordered_boundary_output_ops.push_back(
          std::move(boundary_output_ops[boundary_key]));
    }
    return ordered_boundary_output_ops;
  }

  mlir::FailureOr<std::unique_ptr<BoundaryMetadata>> GetBoundaryMetadata(
      mlir::Operation* op) {
    if (!IsMarkTensorOp(op)) {
      return mlir::FailureOr<std::unique_ptr<BoundaryMetadata>>(nullptr);
    }
    auto backend_config =
        mlir::dyn_cast<mlir::StringAttr>(op->getAttr("backend_config"));
    if (backend_config == nullptr) {
      return mlir::FailureOr<std::unique_ptr<BoundaryMetadata>>(nullptr);
    }
    std::unique_ptr<BoundaryMetadata> metadata =
        BoundaryMetadata::Parse(backend_config);
    if (metadata == nullptr) {
      return op->emitError() << "invalid boundary metadata JSON.";
    }
    return metadata;
  }

  mlir::FailureOr<mlir::Attribute> BuildAttrFromJson(
      mlir::OpBuilder& builder, mlir::Operation* op,
      const JsonValue& json_value) {
    switch (json_value.kind) {
      case JsonValue::Kind::kInt:
        return builder.getI64IntegerAttr(json_value.int_val);
      case JsonValue::Kind::kFloat:
        return builder.getF32FloatAttr(
            static_cast<float>(json_value.float_val));
      case JsonValue::Kind::kBool:
        return builder.getBoolAttr(json_value.bool_val);
      case JsonValue::Kind::kString:
        return builder.getStringAttr(json_value.str_val);
      case JsonValue::Kind::kArray: {
        const std::vector<JsonValue>& arr = json_value.array_val;
        if (arr.empty()) {
          return builder.getArrayAttr({});
        }
        JsonValue::Kind head_kind = arr[0].kind;
        bool is_homogeneous = llvm::all_of(
            arr, [&](const JsonValue& el) { return el.kind == head_kind; });
        if (!is_homogeneous) {
          return op->emitError()
                 << "invalid JSON to MLIR, arrays must be homogeneous";
        }

        switch (head_kind) {
          case JsonValue::Kind::kInt: {
            llvm::SmallVector<int64_t> int_values;
            int_values.reserve(arr.size());
            for (const JsonValue& el : arr) {
              int_values.push_back(el.int_val);
            }
            return builder.getI64TensorAttr(int_values);
          }
          case JsonValue::Kind::kFloat: {
            llvm::SmallVector<float> float_values;
            float_values.reserve(arr.size());
            for (const JsonValue& el : arr) {
              float_values.push_back(static_cast<float>(el.float_val));
            }
            return mlir::DenseFPElementsAttr::get(
                mlir::RankedTensorType::get(arr.size(), builder.getF32Type()),
                float_values);
          }
          case JsonValue::Kind::kBool: {
            llvm::SmallVector<bool> bool_values;
            bool_values.reserve(arr.size());
            for (const JsonValue& el : arr) {
              bool_values.push_back(el.bool_val);
            }
            return mlir::DenseIntElementsAttr::get(
                mlir::RankedTensorType::get(arr.size(), builder.getI1Type()),
                bool_values);
          }
          default:
            return op->emitError()
                   << "invalid JSON to MLIR: invalid array type. arrays must "
                      "be "
                      "1-D homogeneous arrays of supported primitive types";
        }
      }
      default:
        return op->emitError()
               << "invalid JSON to MLIR: unsupported json value type";
    }
  }

  mlir::FailureOr<mlir::DictionaryAttr> BuildDictionaryAttrFromJsonMap(
      mlir::OpBuilder& builder, mlir::Operation* op,
      const std::unordered_map<std::string, JsonValue>& json_map) {
    llvm::SmallVector<mlir::NamedAttribute> named_attrs;
    for (auto& [key, json] : json_map) {
      mlir::FailureOr<mlir::Attribute> attribute_or =
          BuildAttrFromJson(builder, op, json);
      if (mlir::failed(attribute_or)) {
        return mlir::failure();
      }
      named_attrs.push_back({builder.getStringAttr(key), *attribute_or});
    }
    return builder.getDictionaryAttr(named_attrs);
  }

  mlir::LogicalResult BuildStableHLOComposite(
      const llvm::SmallVector<mlir::Operation*>& output_ops,
      llvm::DenseMap<const mlir::Operation*, size_t>& op_order_map) {
    if (output_ops.empty()) {
      return mlir::success();
    }

    // Get the output op with minimum order num as the representative.
    mlir::Operation* first_output_op = output_ops[0];
    for (mlir::Operation* op : output_ops) {
      if (op_order_map.at(op) < op_order_map.at(first_output_op)) {
        first_output_op = op;
      }
    }

    auto metadata_or = GetBoundaryMetadata(first_output_op);
    if (mlir::failed(metadata_or)) {
      return mlir::failure();
    }

    std::unique_ptr<BoundaryMetadata> metadata = std::move(*metadata_or);
    if (metadata == nullptr || metadata->is_input) {
      // There should always be a valid boundary output metadata associated with
      // each op in output_ops.
      return mlir::failure();
    }

    auto args_ops_or =
        GetBoundaryArgsAndOps(output_ops, *metadata, op_order_map);
    if (mlir::failed(args_ops_or)) {
      return mlir::failure();
    }

    auto [args, impl_ops] = *args_ops_or;

    mlir::func::FuncOp impl_func = BuildStableHLOCompositeImplFunc(
        output_ops, absl::StrCat(metadata->name, ".impl"), args, impl_ops);
    mlir::FailureOr<mlir::Operation*> composite_op_or =
        BuildStableHLOCompositeOp(first_output_op, impl_func, args, *metadata);
    if (mlir::failed(composite_op_or)) {
      return mlir::failure();
    }
    mlir::Operation* composite_op = *composite_op_or;

    // Updates all users of this op's result(s) to use the results(s) of impl
    // func call.
    size_t composite_result_i = 0;
    for (mlir::Operation* op : output_ops) {
      for (size_t i = 0; i < op->getNumResults(); ++i) {
        mlir::OpResult result = op->getResult(i);
        result.replaceAllUsesWith(
            composite_op->getResult(composite_result_i++));
      }
    }

    // Composite op inherits the order of the first output op. The output ops
    // are not going to be used after this anyway so the duplication is fine.
    op_order_map[composite_op] = op_order_map[first_output_op];

    if (!mlir::sortTopologically(composite_op->getBlock())) {
      composite_op->emitError()
          << "The graph is not acyclic after BuildStableHLOCompositePass pass.";
      return mlir::failure();
    }
    // The unused impl_ops will be eliminated with canonicalizer.
    return mlir::success();
  }

  mlir::FailureOr<std::pair<llvm::SmallVector<mlir::Value>,
                            llvm::SmallVector<mlir::Operation*>>>
  GetBoundaryArgsAndOps(
      const llvm::SmallVector<mlir::Operation*> boundary_output_ops,
      const BoundaryMetadata& metadata,
      const llvm::DenseMap<const mlir::Operation*, size_t>& op_order_map) {
    llvm::SetVector<mlir::Operation*> impl_ops_setvec;
    llvm::SetVector<std::pair<mlir::Value, int64_t>> arg_pos_setvec;
    llvm::SmallVector<mlir::Operation*> processing(boundary_output_ops.begin(),
                                                   boundary_output_ops.end());

    // Reverse graph traversal: from boundary output op to boundary input op,
    // global function arg, or stablehlo constant.
    while (!processing.empty()) {
      mlir::Operation* curr_op = processing.back();
      processing.pop_back();
      if (impl_ops_setvec.contains(curr_op)) {
        continue;
      }

      auto curr_metadata_or = GetBoundaryMetadata(curr_op);
      if (mlir::failed(curr_metadata_or)) {
        return mlir::failure();
      }
      std::unique_ptr<BoundaryMetadata> curr_metadata =
          std::move(*curr_metadata_or);
      if (curr_metadata != nullptr) {
        if (curr_metadata->is_input &&
            curr_metadata->boundary_key() == metadata.boundary_key()) {
          // Terminal condition: boundary input op.

          arg_pos_setvec.insert(
              {mlir::dyn_cast<mlir::Value>(curr_op->getResult(0)),
               curr_metadata->pos});
          continue;
        }
      }

      impl_ops_setvec.insert(curr_op);
      for (mlir::Value value : curr_op->getOperands()) {
        mlir::Operation* def_op = value.getDefiningOp();
        if (def_op == nullptr) {
          // Terminal condition: global function arg
          arg_pos_setvec.insert({value, std::numeric_limits<int64_t>::max()});
        } else if (def_op->hasTrait<OpTrait::ConstantLike>()) {
          // Terminal condition: constant
          impl_ops_setvec.insert(def_op);
        } else {
          processing.push_back(def_op);
        }
      }
    }
    // Sorts all ops within the boundary by their line numbers in the input
    // MLIR. The ops will be duplicated to the impl function following this
    // order.
    llvm::SmallVector<mlir::Operation*> impl_ops = impl_ops_setvec.takeVector();
    for (auto& op : impl_ops) {
      if (!op_order_map.contains(op)) {
        return op->emitError()
               << "does not have a ordering number in its outer func.";
      }
    }
    std::sort(impl_ops.begin(), impl_ops.end(),
              [&op_order_map](const auto& a, const auto& b) {
                return op_order_map.at(a) < op_order_map.at(b);
              });

    // Sorts boundary args by their positions. Note that the args of the
    // composite and impl function may be more than the boundary inputs, because
    // the MLIR is lowered from the functionalized graph and additional args may
    // be Pytorch constants. In such case the position of those args would be
    // undetermined, while they would always come after boundary inputs.
    auto arg_pos_pairs = arg_pos_setvec.takeVector();
    std::stable_sort(
        arg_pos_pairs.begin(), arg_pos_pairs.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });
    llvm::SmallVector<mlir::Value> args;
    args.reserve(arg_pos_pairs.size());
    for (auto& [arg, unused] : arg_pos_pairs) {
      args.push_back(arg);
    }

    return std::make_pair(std::move(args), std::move(impl_ops));
  }

  mlir::func::FuncOp BuildStableHLOCompositeImplFunc(
      const llvm::SmallVector<mlir::Operation*> boundary_output_ops,
      llvm::StringRef func_name, const llvm::SmallVector<mlir::Value>& args,
      const llvm::SmallVector<mlir::Operation*>& impl_ops) {
    mlir::ModuleOp module_op = getOperation();
    mlir::MLIRContext* context = &getContext();
    mlir::OpBuilder builder(context);

    // Creates composite impl function and duplicates all ops within the
    // boundary in the function.
    llvm::SmallVector<mlir::Location> arg_locs;
    llvm::SmallVector<mlir::Type> arg_types;
    for (auto& arg : args) {
      arg_types.push_back(arg.getType());
      arg_locs.push_back(arg.getLoc());
    }
    llvm::SmallVector<mlir::Type> result_types;
    for (mlir::Operation* op : boundary_output_ops) {
      result_types.append(op->getResultTypes().begin(),
                          op->getResultTypes().end());
    }

    mlir::func::FuncOp impl_func = mlir::func::FuncOp::create(
        builder, module_op.getLoc(), func_name,
        mlir::FunctionType::get(context, arg_types, result_types));
    mlir::IRMapping mapping;
    builder.createBlock(&impl_func.getBody(), impl_func.begin(), arg_types,
                        arg_locs);
    for (const auto& arg : llvm::enumerate(args)) {
      mapping.map(arg.value(), impl_func.getArgument(arg.index()));
    }
    for (mlir::Operation* original_op : impl_ops) {
      mlir::Operation* cloned_op = builder.clone(*original_op, mapping);
      mapping.map(original_op, cloned_op);
      if (auto original_composite_op =
              mlir::dyn_cast<mlir::stablehlo::CompositeOp>(original_op);
          original_composite_op != nullptr) {
        MarkCompositeOpOutlined(original_composite_op);
      }
    }

    llvm::SmallVector<mlir::Value> results;
    for (mlir::Operation* op : boundary_output_ops) {
      results.append(mapping.lookup(op)->getResults().begin(),
                     mapping.lookup(op)->getResults().end());
    }
    mlir::func::ReturnOp::create(builder, impl_func.getBody().getLoc(),
                                 results);

    // Adds the new function to symbol table.
    mlir::SymbolTable symbol_table(module_op);
    impl_func.setPrivate();
    symbol_table.insert(impl_func);

    return impl_func;
  }

  mlir::FailureOr<mlir::Operation*> BuildStableHLOCompositeOp(
      mlir::Operation* boundary_output_op, mlir::func::FuncOp impl_func,
      const llvm::SmallVector<mlir::Value>& args,
      const BoundaryMetadata& metadata) {
    mlir::MLIRContext* context = &getContext();
    mlir::OpBuilder builder(context);

    mlir::FailureOr<mlir::DictionaryAttr> attributes_or =
        BuildDictionaryAttrFromJsonMap(builder, boundary_output_op,
                                       metadata.attrs);
    if (mlir::failed(attributes_or)) {
      return boundary_output_op->emitError()
             << "failed to transform boundary attr "
                "JSON into composite attributes.";
    }

    // Creates and inserts composite call op.
    builder.setInsertionPointAfter(boundary_output_op);
    mlir::Operation* composite_op = mlir::stablehlo::CompositeOp::create(
        builder, boundary_output_op->getLoc(),
        impl_func.getFunctionType().getResults(), args, metadata.name,
        *attributes_or, impl_func.getSymName());
    return composite_op;
  }
};

static PassRegistration<BuildStableHLOCompositePass> pass;

}  // namespace
}  // namespace litert_compiler
}  // namespace mlir
