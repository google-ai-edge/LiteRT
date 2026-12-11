// Copyright 2026 Intel Corporation.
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

#include "litert/vendors/intel_openvino/compiler/npudsl_compiler.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <system_error>  // NOLINT
#include <thread>
#include <utility>
#include <vector>

#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/cc/litert_model.h"

namespace litert::openvino::npudsl {
namespace {

constexpr char kBundleMagic[8] = {'N', 'P', 'U', 'D', 'S', 'L', '\0', '\0'};
constexpr uint32_t kBundleVersion = 1;
constexpr uint64_t kFileAlign = 64;

// ---- minimal dependency-free JSON parser (for model.json) ----

struct JsonValue {
  enum Kind { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = kNull;
  std::string str;
  std::vector<JsonValue> arr;
  std::map<std::string, JsonValue> obj;

  const JsonValue* Get(const std::string& key) const {
    if (kind != kObject) return nullptr;
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
  const std::string* AsString() const {
    return kind == kString ? &str : nullptr;
  }
};

class JsonParser {
 public:
  explicit JsonParser(absl::string_view s) : s_(s) {}

  std::optional<JsonValue> Parse() {
    auto v = ParseValue();
    if (!v) return std::nullopt;
    SkipWs();
    if (pos_ != s_.size()) return std::nullopt;
    return v;
  }

 private:
  void SkipWs() {
    while (pos_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
  }

  std::optional<std::string> ParseString() {
    if (pos_ >= s_.size() || s_[pos_] != '"') return std::nullopt;
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) return std::nullopt;
        const char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > s_.size()) return std::nullopt;
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              const char h = s_[pos_++];
              code <<= 4;
              if (h >= '0' && h <= '9') code |= (h - '0');
              else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
              else return std::nullopt;
            }
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default: return std::nullopt;
        }
      } else {
        out.push_back(c);
      }
    }
    return std::nullopt;
  }

  std::optional<JsonValue> ParseValue() {
    SkipWs();
    if (pos_ >= s_.size()) return std::nullopt;
    const char c = s_[pos_];
    if (c == '"') {
      auto str = ParseString();
      if (!str) return std::nullopt;
      JsonValue v;
      v.kind = JsonValue::kString;
      v.str = std::move(*str);
      return v;
    }
    if (c == '{') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::kObject;
      SkipWs();
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        return v;
      }
      for (;;) {
        SkipWs();
        auto key = ParseString();
        if (!key) return std::nullopt;
        SkipWs();
        if (pos_ >= s_.size() || s_[pos_] != ':') return std::nullopt;
        ++pos_;
        auto val = ParseValue();
        if (!val) return std::nullopt;
        v.obj[std::move(*key)] = std::move(*val);
        SkipWs();
        if (pos_ >= s_.size()) return std::nullopt;
        if (s_[pos_] == '}') {
          ++pos_;
          return v;
        }
        if (s_[pos_] != ',') return std::nullopt;
        ++pos_;
      }
    }
    if (c == '[') {
      ++pos_;
      JsonValue v;
      v.kind = JsonValue::kArray;
      SkipWs();
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        return v;
      }
      for (;;) {
        auto val = ParseValue();
        if (!val) return std::nullopt;
        v.arr.push_back(std::move(*val));
        SkipWs();
        if (pos_ >= s_.size()) return std::nullopt;
        if (s_[pos_] == ']') {
          ++pos_;
          return v;
        }
        if (s_[pos_] != ',') return std::nullopt;
        ++pos_;
      }
    }
    if (s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::kBool;
      return v;
    }
    if (s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      JsonValue v;
      v.kind = JsonValue::kBool;
      return v;
    }
    if (s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::kNull;
      return v;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos_;
      if (s_[pos_] == '-') ++pos_;
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
      if (pos_ < s_.size() && s_[pos_] == '.') {
        ++pos_;
        while (pos_ < s_.size() &&
               std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
          ++pos_;
        }
      }
      if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
        ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        while (pos_ < s_.size() &&
               std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
          ++pos_;
        }
      }
      if (pos_ == start) return std::nullopt;
      JsonValue v;
      v.kind = JsonValue::kNumber;
      v.str = std::string(s_.substr(start, pos_ - start));
      return v;
    }
    return std::nullopt;
  }

  absl::string_view s_;
  size_t pos_ = 0;
};

bool NameMatches(absl::string_view name, absl::string_view exact) {
  const std::string lower = absl::AsciiStrToLower(name);
  return lower == exact || absl::EndsWith(lower, absl::StrCat("_", exact)) ||
         absl::EndsWith(lower, absl::StrCat(":", exact));
}

bool IsIntIndexTensor(const litert::compiler::Tensor& t) {
  const auto et = t.ElementType();
  return et == litert::ElementType::Int32 || et == litert::ElementType::Int64;
}

bool IsFloatLogitsTensor(const litert::compiler::Tensor& t) {
  const auto et = t.ElementType();
  return et == litert::ElementType::Float32 ||
         et == litert::ElementType::Float16;
}

std::vector<std::filesystem::path> ExpandPackageDirs(
    const std::vector<std::string>& paths) {
  namespace fs = std::filesystem;
  std::vector<fs::path> dirs;
  std::error_code ec;
  for (const auto& raw : paths) {
    if (raw.empty()) continue;
    const fs::path p(raw);
    if (fs::is_regular_file(p / "model.json", ec)) {
      dirs.push_back(p);
      continue;
    }
    if (!fs::is_directory(p, ec)) continue;
    std::vector<fs::path> nested;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
      if (entry.is_directory(ec) &&
          fs::is_regular_file(entry.path() / "model.json", ec)) {
        nested.push_back(entry.path());
      }
    }
    std::sort(nested.begin(), nested.end());
    dirs.insert(dirs.end(), nested.begin(), nested.end());
  }
  return dirs;
}

litert::Expected<std::string> ReadFileString(
    const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    return litert::Unexpected(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("NPU DSL: cannot open ", path.string()));
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  if (f.bad()) {
    return litert::Unexpected(
        kLiteRtStatusErrorFileIO,
        absl::StrCat("NPU DSL: failed to read ", path.string()));
  }
  return ss.str();
}

litert::Expected<std::vector<std::string>> CollectPackageFiles(
    const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  LITERT_ASSIGN_OR_RETURN(const std::string text,
                          ReadFileString(dir / "model.json"));
  auto root = JsonParser(text).Parse();
  if (!root || root->kind != JsonValue::kObject) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("NPU DSL: malformed JSON in ", (dir / "model.json").string()));
  }
  const auto* fmt = root->Get("format");
  if (!fmt || !fmt->AsString() || *fmt->AsString() != "npudsl-model") {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("NPU DSL: ", (dir / "model.json").string(),
                     " is not an npudsl-model manifest"));
  }
  const auto* target = root->Get("target");
  const auto* dev_key = target ? target->Get("device_key") : nullptr;
  if (!dev_key || !dev_key->AsString() || dev_key->AsString()->empty()) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "NPU DSL: model.json missing target.device_key");
  }
  const std::string& key = *dev_key->AsString();

  std::vector<std::string> files = {"model.json"};
  const auto* kernels = root->Get("kernels");
  if (!kernels || kernels->kind != JsonValue::kObject) {
    return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                              "NPU DSL: model.json missing kernels");
  }
  for (const auto& [stage, desc] : kernels->obj) {
    const auto* kname = desc.Get("name");
    if (!kname || !kname->AsString()) continue;
    files.push_back(absl::StrCat("npu", key, "_", *kname->AsString(), ".elf"));
  }

  const auto* pkg = root->Get("package");
  if (!pkg || pkg->kind != JsonValue::kObject) {
    return litert::Unexpected(
        kLiteRtStatusErrorInvalidArgument,
        absl::StrCat("NPU DSL: ", dir.string(), " has no blob package"));
  }
  auto add_field = [&](const JsonValue* obj, const char* field) {
    if (!obj) return;
    if (const auto* v = obj->Get(field); v && v->AsString() && !v->str.empty()) {
      files.push_back(v->str);
    }
  };
  add_field(pkg, "index");
  add_field(pkg, "globals");
  add_field(pkg, "kinds");
  if (const auto* layers = pkg->Get("layers");
      layers && layers->kind == JsonValue::kArray) {
    for (const auto& l : layers->arr) {
      if (l.AsString() && !l.str.empty()) files.push_back(l.str);
    }
  }

  if (const auto* pl = root->Get("pipeline");
      pl && pl->kind == JsonValue::kObject) {
    add_field(pl->Get("long_rope"), "file");
    if (const auto* ng = pl->Get("ngram_embedding");
        ng && ng->kind == JsonValue::kObject) {
      if (const auto* idx = ng->Get("index");
          idx && idx->AsString() && !idx->str.empty()) {
        files.push_back(idx->str);
        LITERT_ASSIGN_OR_RETURN(const std::string idx_text,
                                ReadFileString(dir / idx->str));
        std::istringstream iss(idx_text);
        std::string first_line;
        if (std::getline(iss, first_line)) {
          while (!first_line.empty() &&
                 (first_line.back() == '\r' || first_line.back() == ' ')) {
            first_line.pop_back();
          }
          if (!first_line.empty()) files.push_back(first_line);
        }
      }
    }
  }

  // Deduplicate preserving order and verify existence.
  std::vector<std::string> unique;
  std::set<std::string> seen;
  std::error_code ec;
  for (const auto& name : files) {
    if (!seen.insert(name).second) continue;
    if (!fs::is_regular_file(dir / name, ec)) {
      return litert::Unexpected(
          kLiteRtStatusErrorFileIO,
          absl::StrCat("NPU DSL: ", dir.string(), " is missing ", name));
    }
    unique.push_back(name);
  }
  return unique;
}

void AppendLe32(std::string& out, uint32_t v) {
  char buf[4];
  std::memcpy(buf, &v, 4);
  out.append(buf, 4);
}

void AppendLe64(std::string& out, uint64_t v) {
  char buf[8];
  std::memcpy(buf, &v, 8);
  out.append(buf, 8);
}

void WriteLe32(char* dst, uint32_t v) { std::memcpy(dst, &v, 4); }
void WriteLe64(char* dst, uint64_t v) { std::memcpy(dst, &v, 8); }

// ---- IEEE-754 binary32 <-> binary16 (round-to-nearest-even) ----

uint16_t FloatToHalf(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127;
  uint32_t man = x & 0x7FFFFFu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x0200u : 0u));
  }
  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp >= -14) {
    uint32_t h = sign | (static_cast<uint32_t>(exp + 15) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
      ++h;
    }
    return static_cast<uint16_t>(h);
  }
  if (exp < -24) {
    return static_cast<uint16_t>(sign);
  }
  man |= 0x800000u;
  const int shift = -exp - 1;  // 14 .. 23
  uint32_t h = sign | (man >> shift);
  const uint32_t half = 1u << (shift - 1);
  const uint32_t rem = man & ((1u << shift) - 1u);
  if (rem > half || (rem == half && (h & 1u))) {
    ++h;
  }
  return static_cast<uint16_t>(h);
}

float HalfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t man = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (man == 0) {
      out = sign;
    } else {
      float v = std::ldexp(static_cast<float>(man), -24);
      return (h & 0x8000u) ? -v : v;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (man << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (man << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, 4);
  return f;
}

// ---- online TFLite weight extraction for Qwen3.5-4B mixed int4 (g32 + i8 head) ----

constexpr uint64_t kBlobAlign = 4096;

uint64_t AlignUp(uint64_t v, uint64_t a) { return ((v + a - 1) / a) * a; }

bool ShapeEquals(const litert::compiler::Tensor& t,
                 std::initializer_list<int32_t> want) {
  auto rt = t.RankedTensorType();
  if (!rt.HasValue()) return false;
  const auto dims = rt.Value().Layout().Dimensions();
  if (dims.size() != want.size()) return false;
  size_t i = 0;
  for (int32_t w : want) {
    if (dims[i++] != w) return false;
  }
  return true;
}

int64_t NumElements(const litert::compiler::Tensor& t) {
  auto rt = t.RankedTensorType();
  if (!rt.HasValue()) return 0;
  int64_t n = 1;
  for (int32_t d : rt.Value().Layout().Dimensions()) {
    if (d <= 0) return 0;
    n *= d;
  }
  return n;
}

struct I4G32View {
  int64_t n = 0;
  int64_t k = 0;
  const uint8_t* q = nullptr;      // [n, k/2]
  const uint16_t* scales = nullptr;  // [n, k/32] fp16
};

std::optional<I4G32View> AsI4G32(const litert::compiler::Tensor& t) {
  if (t.Get() == nullptr || t.ElementType() != litert::ElementType::Int4) {
    return std::nullopt;
  }
  auto rt = t.RankedTensorType();
  if (!rt.HasValue()) return std::nullopt;
  const auto dims = rt.Value().Layout().Dimensions();
  if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0 || (dims[1] % 32) != 0) {
    return std::nullopt;
  }
  if (t.QTypeId() != kLiteRtQuantizationBlockWise) return std::nullopt;
  const auto bq = t.BlockWiseQuantization();
  if (bq.block_size != 32 || bq.scales == nullptr ||
      bq.zero_points != nullptr) {
    return std::nullopt;
  }
  litert::compiler::Tensor st(t.ctx(), bq.scales);
  if (st.ElementType() != litert::ElementType::Float16) return std::nullopt;
  const auto q_bytes = t.Weights().Bytes();
  const auto s_bytes = st.Weights().Bytes();
  const int64_t n = dims[0], k = dims[1];
  if (q_bytes.size() != static_cast<size_t>(n * (k / 2)) ||
      s_bytes.size() != static_cast<size_t>(n * (k / 32) * 2)) {
    return std::nullopt;
  }
  return I4G32View{n, k, q_bytes.data(),
                   reinterpret_cast<const uint16_t*>(s_bytes.data())};
}

bool CheckFloatTensor(const litert::compiler::Tensor& t, int64_t count) {
  if (t.Get() == nullptr || !t.HasWeights()) return false;
  const auto et = t.ElementType();
  const auto bytes = t.Weights().Bytes();
  if (et == litert::ElementType::Float32) {
    return bytes.size() == static_cast<size_t>(count * 4);
  }
  if (et == litert::ElementType::Float16) {
    return bytes.size() == static_cast<size_t>(count * 2);
  }
  return false;
}

std::vector<float> ReadFloatTensor(const litert::compiler::Tensor& t) {
  const auto bytes = t.Weights().Bytes();
  if (t.ElementType() == litert::ElementType::Float32) {
    const size_t n = bytes.size() / 4;
    std::vector<float> out(n);
    std::memcpy(out.data(), bytes.data(), n * 4);
    return out;
  }
  const size_t n = bytes.size() / 2;
  std::vector<float> out(n);
  const auto* h = reinterpret_cast<const uint16_t*>(bytes.data());
  for (size_t i = 0; i < n; ++i) out[i] = HalfToFloat(h[i]);
  return out;
}

void WriteZeroCentredFp16(uint8_t* dst, const litert::compiler::Tensor& t) {
  const auto vals = ReadFloatTensor(t);
  auto* out = reinterpret_cast<uint16_t*>(dst);
  for (size_t i = 0; i < vals.size(); ++i) {
    out[i] = FloatToHalf(vals[i] - 1.0f);
  }
}

void WriteFp16(uint8_t* dst, const litert::compiler::Tensor& t) {
  const auto vals = ReadFloatTensor(t);
  auto* out = reinterpret_cast<uint16_t*>(dst);
  for (size_t i = 0; i < vals.size(); ++i) {
    out[i] = FloatToHalf(vals[i]);
  }
}

// Writes group-major INT4 [G, N, 16] and scales [G, N] directly into dst_q/dst_s.
void PackI4G32Direct(uint8_t* dst_q, uint16_t* dst_s,
                     const std::vector<I4G32View>& parts, int64_t interleave) {
  const int64_t k = parts[0].k;
  const int64_t g_cnt = k / 32;
  int64_t total_n = 0;
  for (const auto& p : parts) total_n += p.n;

  if (interleave > 0) {
    // 2 parts (gate, up), alternating blocks of `interleave` rows.
    const int64_t n0 = parts[0].n;
    const int64_t blocks = n0 / interleave;
    for (int64_t g = 0; g < g_cnt; ++g) {
      uint8_t* qg = dst_q + g * total_n * 16;
      uint16_t* sg = dst_s + g * total_n;
      for (int64_t blk = 0; blk < blocks; ++blk) {
        const int64_t src_base = blk * interleave;
        const int64_t dst_g = (2 * blk) * interleave;
        const int64_t dst_u = (2 * blk + 1) * interleave;
        for (int64_t j = 0; j < interleave; ++j) {
          const int64_t sr = src_base + j;
          std::memcpy(qg + (dst_g + j) * 16,
                      parts[0].q + (sr * g_cnt + g) * 16, 16);
          sg[dst_g + j] = parts[0].scales[sr * g_cnt + g];
          std::memcpy(qg + (dst_u + j) * 16,
                      parts[1].q + (sr * g_cnt + g) * 16, 16);
          sg[dst_u + j] = parts[1].scales[sr * g_cnt + g];
        }
      }
    }
    return;
  }

  for (int64_t g = 0; g < g_cnt; ++g) {
    uint8_t* qg = dst_q + g * total_n * 16;
    uint16_t* sg = dst_s + g * total_n;
    int64_t row_off = 0;
    for (const auto& p : parts) {
      for (int64_t r = 0; r < p.n; ++r) {
        std::memcpy(qg + (row_off + r) * 16, p.q + (r * g_cnt + g) * 16, 16);
        sg[row_off + r] = p.scales[r * g_cnt + g];
      }
      row_off += p.n;
    }
  }
}

void DequantI4G32ToFp16(uint16_t* dst, const I4G32View& p) {
  const int64_t g_cnt = p.k / 32;
  for (int64_t r = 0; r < p.n; ++r) {
    uint16_t* row_out = dst + r * p.k;
    for (int64_t g = 0; g < g_cnt; ++g) {
      const float s = HalfToFloat(p.scales[r * g_cnt + g]);
      const uint8_t* qb = p.q + (r * g_cnt + g) * 16;
      uint16_t* go = row_out + g * 32;
      for (int64_t j = 0; j < 16; ++j) {
        const uint8_t b = qb[j];
        const int lo = static_cast<int>((b & 0x0Fu) ^ 8u) - 8;
        const int hi = static_cast<int>(((b >> 4) & 0x0Fu) ^ 8u) - 8;
        go[2 * j] = FloatToHalf(static_cast<float>(lo) * s);
        go[2 * j + 1] = FloatToHalf(static_cast<float>(hi) * s);
      }
    }
  }
}

struct Qwen35LayerTensors {
  bool is_gdn = false;
  litert::compiler::Tensor in_norm, post_norm;
  I4G32View gate_proj, up_proj, down_proj;
  // GDN
  I4G32View qkv, z, b, a, out_proj;
  litert::compiler::Tensor conv_w, dt_bias, neg_exp_a, g_norm;
  // Attention
  I4G32View q_proj, k_proj, v_proj, o_proj;
  litert::compiler::Tensor q_norm, k_norm;
};

struct Qwen35TfliteWeights {
  std::vector<Qwen35LayerTensors> layers;
  litert::compiler::Tensor final_norm;
  const int8_t* lm_head_q = nullptr;   // [248320, 2560]
  const float* lm_head_s = nullptr;    // [248320]
};

std::optional<Qwen35TfliteWeights> ExtractQwen35_4BG32(
    const litert::compiler::Subgraph& sg) {
  struct OpRec {
    enum Kind { kFc, kDwConv, kMul } kind;
    litert::compiler::Tensor w;
    litert::compiler::Tensor bias;
  };
  std::vector<OpRec> ops;
  for (const auto& op : sg.Ops()) {
    const auto code = op.Code();
    const auto ins = op.Inputs();
    if (code == kLiteRtOpCodeTflFullyConnected) {
      if (ins.size() < 2 || ins[1].Get() == nullptr || !ins[1].HasWeights()) {
        continue;
      }
      litert::compiler::Tensor bias;
      if (ins.size() >= 3 && ins[2].Get() != nullptr && ins[2].HasWeights()) {
        bias = ins[2];
      }
      ops.push_back({OpRec::kFc, ins[1], bias});
    } else if (code == kLiteRtOpCodeTflDepthwiseConv2d) {
      if (ins.size() < 2 || ins[1].Get() == nullptr || !ins[1].HasWeights()) {
        continue;
      }
      ops.push_back({OpRec::kDwConv, ins[1], {}});
    } else if (code == kLiteRtOpCodeTflMul) {
      for (const auto& t : ins) {
        if (t.Get() == nullptr || !t.HasWeights()) continue;
        if (NumElements(t) >= 32) {
          ops.push_back({OpRec::kMul, t, {}});
        }
      }
    }
  }

  size_t idx = 0;
  auto need = [&](size_t k) { return idx + k <= ops.size(); };
  if (!need(1) || ops[idx].kind != OpRec::kMul ||
      !ShapeEquals(ops[idx].w, {1, 1, 32})) {
    return std::nullopt;
  }
  ++idx;  // skip RoPE inv_freq

  Qwen35TfliteWeights out;
  out.layers.reserve(32);
  for (int li = 0; li < 32; ++li) {
    if (!need(3) || ops[idx].kind != OpRec::kMul ||
        !ShapeEquals(ops[idx].w, {1, 1, 2560}) ||
        !CheckFloatTensor(ops[idx].w, 2560)) {
      return std::nullopt;
    }
    Qwen35LayerTensors L;
    L.in_norm = ops[idx++].w;

    if (ops[idx + 1].kind == OpRec::kFc &&
        ShapeEquals(ops[idx + 1].w, {32, 2560})) {
      if (!need(8)) return std::nullopt;
      L.is_gdn = true;
      auto qkv = AsI4G32(ops[idx++].w);
      auto b = AsI4G32(ops[idx++].w);
      if (!qkv || qkv->n != 8192 || qkv->k != 2560 || !b || b->n != 32 ||
          b->k != 2560) {
        return std::nullopt;
      }
      if (ops[idx].kind != OpRec::kDwConv ||
          !ShapeEquals(ops[idx].w, {1, 4, 1, 8192}) ||
          !CheckFloatTensor(ops[idx].w, 4 * 8192)) {
        return std::nullopt;
      }
      L.conv_w = ops[idx++].w;
      auto a = AsI4G32(ops[idx].w);
      if (!a || a->n != 32 || a->k != 2560 ||
          !CheckFloatTensor(ops[idx].bias, 32)) {
        return std::nullopt;
      }
      L.dt_bias = ops[idx++].bias;
      if (ops[idx].kind != OpRec::kMul ||
          !ShapeEquals(ops[idx].w, {1, 1, 32}) ||
          !CheckFloatTensor(ops[idx].w, 32)) {
        return std::nullopt;
      }
      L.neg_exp_a = ops[idx++].w;
      auto z = AsI4G32(ops[idx++].w);
      if (!z || z->n != 4096 || z->k != 2560) return std::nullopt;
      if (ops[idx].kind != OpRec::kMul || !ShapeEquals(ops[idx].w, {1, 128}) ||
          !CheckFloatTensor(ops[idx].w, 128)) {
        return std::nullopt;
      }
      L.g_norm = ops[idx++].w;
      auto o = AsI4G32(ops[idx++].w);
      if (!o || o->n != 2560 || o->k != 4096) return std::nullopt;
      L.qkv = *qkv;
      L.b = *b;
      L.a = *a;
      L.z = *z;
      L.out_proj = *o;
    } else {
      if (!need(6)) return std::nullopt;
      L.is_gdn = false;
      auto qp = AsI4G32(ops[idx++].w);
      if (!qp || qp->n != 8192 || qp->k != 2560) return std::nullopt;
      if (ops[idx].kind != OpRec::kMul ||
          !ShapeEquals(ops[idx].w, {1, 1, 1, 256}) ||
          !CheckFloatTensor(ops[idx].w, 256)) {
        return std::nullopt;
      }
      L.q_norm = ops[idx++].w;
      auto kp = AsI4G32(ops[idx++].w);
      if (!kp || kp->n != 1024 || kp->k != 2560) return std::nullopt;
      if (ops[idx].kind != OpRec::kMul ||
          !ShapeEquals(ops[idx].w, {1, 1, 1, 256}) ||
          !CheckFloatTensor(ops[idx].w, 256)) {
        return std::nullopt;
      }
      L.k_norm = ops[idx++].w;
      auto vp = AsI4G32(ops[idx++].w);
      auto op_w = AsI4G32(ops[idx++].w);
      if (!vp || vp->n != 1024 || vp->k != 2560 || !op_w || op_w->n != 2560 ||
          op_w->k != 4096) {
        return std::nullopt;
      }
      L.q_proj = *qp;
      L.k_proj = *kp;
      L.v_proj = *vp;
      L.o_proj = *op_w;
    }

    if (!need(4) || ops[idx].kind != OpRec::kMul ||
        !ShapeEquals(ops[idx].w, {1, 1, 2560}) ||
        !CheckFloatTensor(ops[idx].w, 2560)) {
      return std::nullopt;
    }
    L.post_norm = ops[idx++].w;
    auto gp = AsI4G32(ops[idx++].w);
    auto up = AsI4G32(ops[idx++].w);
    auto dp = AsI4G32(ops[idx++].w);
    if (!gp || gp->n != 9216 || gp->k != 2560 || !up || up->n != 9216 ||
        up->k != 2560 || !dp || dp->n != 2560 || dp->k != 9216) {
      return std::nullopt;
    }
    L.gate_proj = *gp;
    L.up_proj = *up;
    L.down_proj = *dp;
    out.layers.push_back(L);
  }

  if (!need(2) || ops[idx].kind != OpRec::kMul ||
      !ShapeEquals(ops[idx].w, {1, 1, 2560}) ||
      !CheckFloatTensor(ops[idx].w, 2560)) {
    return std::nullopt;
  }
  out.final_norm = ops[idx++].w;
  if (ops[idx].kind != OpRec::kFc ||
      !ShapeEquals(ops[idx].w, {248320, 2560}) ||
      ops[idx].w.ElementType() != litert::ElementType::Int8 ||
      ops[idx].w.QTypeId() != kLiteRtQuantizationPerChannel) {
    return std::nullopt;
  }
  const auto lm_t = ops[idx++].w;
  const auto pc = lm_t.PerChannelQuantization();
  if (pc.quantized_dimension != 0 || pc.num_channels != 248320 ||
      pc.scales == nullptr) {
    return std::nullopt;
  }
  if (pc.zero_points != nullptr) {
    for (uint64_t r = 0; r < pc.num_channels; ++r) {
      if (pc.zero_points[r] != 0) return std::nullopt;
    }
  }
  const auto lm_bytes = lm_t.Weights().Bytes();
  if (lm_bytes.size() != static_cast<size_t>(248320ULL * 2560ULL)) {
    return std::nullopt;
  }
  if (idx != ops.size()) return std::nullopt;
  out.lm_head_q = reinterpret_cast<const int8_t*>(lm_bytes.data());
  out.lm_head_s = pc.scales;
  return out;
}

struct BlobTensorPlan {
  std::string name;
  uint64_t offset;
  uint64_t bytes;
};

struct BlobPlan {
  std::string filename;
  std::vector<BlobTensorPlan> tensors;
  uint64_t total_bytes = 0;

  uint64_t Add(const std::string& name, uint64_t bytes,
               std::string& manifest_out) {
    total_bytes = AlignUp(total_bytes, kBlobAlign);
    const uint64_t off = total_bytes;
    tensors.push_back({name, off, bytes});
    absl::StrAppend(&manifest_out, filename, " ", name, " ", off, " ", bytes,
                    "\n");
    total_bytes += bytes;
    return off;
  }
};

// Packs a weightless qwen35_4b_g32 package directory (model.json + ELFs) +
// TFLite weights into one NPUDSL v1 bundle directly (zero intermediate copies).
litert::Expected<std::string> BuildBundleFromWeightlessAndTflite(
    const std::vector<std::filesystem::path>& dirs,
    const Qwen35TfliteWeights& w) {
  namespace fs = std::filesystem;
  struct StaticEntry {
    std::string name;
    fs::path path;
    std::string inline_bytes;
    uint64_t size = 0;
    uint64_t offset = 0;
  };
  struct DynamicBlob {
    std::string name;
    BlobPlan plan;
    int layer_idx = -1;  // -1 => globals.bin, 0..31 => layer_XX.bin
    uint64_t offset = 0;
  };

  std::vector<StaticEntry> statics;
  std::vector<DynamicBlob> dynamics;
  std::set<std::string> labels;
  std::error_code ec;

  for (const auto& d : dirs) {
    const fs::path resolved = fs::weakly_canonical(d, ec);
    const std::string label =
        (ec ? d.filename() : resolved.filename()).string();
    if (!labels.insert(label).second) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("NPU DSL: two packages named ", label));
    }
    LITERT_ASSIGN_OR_RETURN(const std::string text,
                            ReadFileString(d / "model.json"));
    auto root = JsonParser(text).Parse();
    if (!root || root->kind != JsonValue::kObject) {
      return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                                "NPU DSL: malformed model.json");
    }
    const auto* name_v = root->Get("name");
    const auto* limits_v = root->Get("limits");
    const auto* vocab_v = limits_v ? limits_v->Get("vocab") : nullptr;
    if (!name_v || !name_v->AsString() || !vocab_v ||
        vocab_v->kind != JsonValue::kNumber || vocab_v->str != "248320") {
      return litert::Unexpected(
          kLiteRtStatusErrorUnsupported,
          "NPU DSL: weightless package does not match Qwen3.5-4B (vocab 248320)");
    }
    const auto* target = root->Get("target");
    const auto* dev_key = target ? target->Get("device_key") : nullptr;
    const auto* kernels = root->Get("kernels");
    if (!dev_key || !dev_key->AsString() || !kernels ||
        kernels->kind != JsonValue::kObject) {
      return litert::Unexpected(kLiteRtStatusErrorInvalidArgument,
                                "NPU DSL: model.json missing target/kernels");
    }
    // Static files: model.json + ELFs
    std::vector<std::string> disk_files = {"model.json"};
    for (const auto& [stage, desc] : kernels->obj) {
      const auto* kn = desc.Get("name");
      if (kn && kn->AsString()) {
        disk_files.push_back(
            absl::StrCat("npu", *dev_key->AsString(), "_", *kn->AsString(), ".elf"));
      }
    }
    for (const auto& f : disk_files) {
      const fs::path fp = d / f;
      if (!fs::is_regular_file(fp, ec)) {
        return litert::Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat("NPU DSL: weightless package missing ", fp.string()));
      }
      statics.push_back({absl::StrCat(label, "/", f), fp, "",
                         fs::file_size(fp, ec), 0});
    }

    // Plan globals.bin + layer_00..31.bin + manifest.txt + layer_types.txt
    std::string manifest;
    std::string kinds_txt;
    {
      BlobPlan gp{"globals.bin"};
      gp.Add("Embed", 248320ULL * 2560ULL * 2ULL, manifest);
      gp.Add("FinalNorm", 2560ULL * 2ULL, manifest);
      gp.Add("LmHead", 248320ULL * 2560ULL, manifest);
      gp.Add("LmHeadS", 248320ULL * 2ULL, manifest);
      dynamics.push_back(
          {absl::StrCat(label, "/globals.bin"), std::move(gp), -1, 0});
    }
    for (int i = 0; i < 32; ++i) {
      const auto& L = w.layers[i];
      absl::StrAppend(&kinds_txt,
                      L.is_gdn ? "linear_attention\n" : "full_attention\n");
      char fname[32];
      std::snprintf(fname, sizeof(fname), "layer_%02d.bin", i);
      BlobPlan lp{fname};
      lp.Add("InNorm", 2560ULL * 2ULL, manifest);
      lp.Add("PostNorm", 2560ULL * 2ULL, manifest);
      lp.Add("WGU", 18432ULL * 2560ULL / 2ULL, manifest);
      lp.Add("WGUS", 18432ULL * (2560ULL / 32ULL) * 2ULL, manifest);
      lp.Add("WD", 2560ULL * 9216ULL / 2ULL, manifest);
      lp.Add("WDS", 2560ULL * (9216ULL / 32ULL) * 2ULL, manifest);
      if (L.is_gdn) {
        lp.Add("WIn", 12288ULL * 2560ULL / 2ULL, manifest);
        lp.Add("WInS", 12288ULL * (2560ULL / 32ULL) * 2ULL, manifest);
        lp.Add("WBA", 64ULL * 2560ULL * 2ULL, manifest);
        lp.Add("ConvW", 8192ULL * 4ULL * 2ULL, manifest);
        lp.Add("ALog", 32ULL * 4ULL, manifest);
        lp.Add("DtBias", 32ULL * 4ULL, manifest);
        lp.Add("GNorm", 128ULL * 2ULL, manifest);
        lp.Add("WOut", 2560ULL * 4096ULL / 2ULL, manifest);
        lp.Add("WOutS", 2560ULL * (4096ULL / 32ULL) * 2ULL, manifest);
      } else {
        lp.Add("WQkv", 10240ULL * 2560ULL / 2ULL, manifest);
        lp.Add("WQkvS", 10240ULL * (2560ULL / 32ULL) * 2ULL, manifest);
        lp.Add("QNorm", 256ULL * 2ULL, manifest);
        lp.Add("KNorm", 256ULL * 2ULL, manifest);
        lp.Add("WO", 2560ULL * 4096ULL / 2ULL, manifest);
        lp.Add("WOS", 2560ULL * (4096ULL / 32ULL) * 2ULL, manifest);
      }
      dynamics.push_back(
          {absl::StrCat(label, "/", fname), std::move(lp), i, 0});
    }
    statics.push_back({absl::StrCat(label, "/manifest.txt"), {}, manifest,
                       manifest.size(), 0});
    statics.push_back({absl::StrCat(label, "/layer_types.txt"), {}, kinds_txt,
                       kinds_txt.size(), 0});
  }

  // Compute exact NPUDSL v1 bundle layout.
  const uint32_t total_files =
      static_cast<uint32_t>(statics.size() + dynamics.size());
  uint64_t table_bytes = 16;
  for (const auto& s : statics) {
    table_bytes += ((20 + static_cast<uint64_t>(s.name.size()) + 7) / 8) * 8;
  }
  for (const auto& d : dynamics) {
    table_bytes += ((20 + static_cast<uint64_t>(d.name.size()) + 7) / 8) * 8;
  }
  uint64_t at = AlignUp(table_bytes, kFileAlign);
  for (auto& s : statics) {
    s.offset = at;
    at = AlignUp(at + s.size, kFileAlign);
  }
  for (auto& d : dynamics) {
    d.offset = at;
    at = AlignUp(at + d.plan.total_bytes, kFileAlign);
  }

  std::string out(static_cast<size_t>(at), '\0');
  // Write bundle header + directory table.
  std::memcpy(&out[0], kBundleMagic, 8);
  WriteLe32(&out[8], kBundleVersion);
  WriteLe32(&out[12], total_files);
  size_t pos = 16;
  auto write_entry = [&](const std::string& name, uint64_t off, uint64_t sz) {
    WriteLe64(&out[pos], off);
    WriteLe64(&out[pos + 8], sz);
    WriteLe32(&out[pos + 16], static_cast<uint32_t>(name.size()));
    std::memcpy(&out[pos + 20], name.data(), name.size());
    pos += ((20 + name.size() + 7) / 8) * 8;
  };
  for (const auto& s : statics) write_entry(s.name, s.offset, s.size);
  for (const auto& d : dynamics) {
    write_entry(d.name, d.offset, d.plan.total_bytes);
  }

  // Populate static files.
  for (const auto& s : statics) {
    if (!s.inline_bytes.empty()) {
      std::memcpy(&out[s.offset], s.inline_bytes.data(), s.size);
    } else if (s.size > 0) {
      std::ifstream in(s.path, std::ios::binary);
      if (!in ||
          !in.read(&out[s.offset], static_cast<std::streamsize>(s.size))) {
        return litert::Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat("NPU DSL: failed reading ", s.path.string()));
      }
    }
  }

  // Populate dynamic weight blobs directly in parallel.
  const unsigned n_threads =
      std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::function<void()>> tasks;
  for (const auto& d : dynamics) {
    uint8_t* base = reinterpret_cast<uint8_t*>(&out[d.offset]);
    if (d.layer_idx < 0) {
      // Split Embed fp16 conversion across chunks for speed.
      constexpr uint64_t kRows = 248320;
      constexpr uint64_t kCols = 2560;
      constexpr uint64_t kChunk = 16384;
      uint16_t* emb_dst =
          reinterpret_cast<uint16_t*>(base + d.plan.tensors[0].offset);
      for (uint64_t r0 = 0; r0 < kRows; r0 += kChunk) {
        const uint64_t r1 = std::min(kRows, r0 + kChunk);
        tasks.push_back([=, &w]() {
          for (uint64_t r = r0; r < r1; ++r) {
            const float sc = w.lm_head_s[r];
            const int8_t* src = w.lm_head_q + r * kCols;
            uint16_t* dst = emb_dst + r * kCols;
            for (uint64_t c = 0; c < kCols; ++c) {
              dst[c] = FloatToHalf(static_cast<float>(src[c]) * sc);
            }
          }
        });
      }
      tasks.push_back([base, plan = d.plan, &w]() {
        WriteZeroCentredFp16(base + plan.tensors[1].offset, w.final_norm);
        std::memcpy(base + plan.tensors[2].offset, w.lm_head_q,
                    248320ULL * 2560ULL);
        auto* sc_dst =
            reinterpret_cast<uint16_t*>(base + plan.tensors[3].offset);
        for (uint64_t r = 0; r < 248320; ++r) {
          sc_dst[r] = FloatToHalf(w.lm_head_s[r]);
        }
      });
    } else {
      const int li = d.layer_idx;
      tasks.push_back([base, plan = d.plan, li, &w]() {
        const auto& L = w.layers[li];
        WriteZeroCentredFp16(base + plan.tensors[0].offset, L.in_norm);
        WriteZeroCentredFp16(base + plan.tensors[1].offset, L.post_norm);
        PackI4G32Direct(
            base + plan.tensors[2].offset,
            reinterpret_cast<uint16_t*>(base + plan.tensors[3].offset),
            {L.gate_proj, L.up_proj}, /*interleave=*/64);
        PackI4G32Direct(
            base + plan.tensors[4].offset,
            reinterpret_cast<uint16_t*>(base + plan.tensors[5].offset),
            {L.down_proj}, /*interleave=*/0);
        if (L.is_gdn) {
          PackI4G32Direct(
              base + plan.tensors[6].offset,
              reinterpret_cast<uint16_t*>(base + plan.tensors[7].offset),
              {L.qkv, L.z}, /*interleave=*/0);
          auto* wba =
              reinterpret_cast<uint16_t*>(base + plan.tensors[8].offset);
          DequantI4G32ToFp16(wba, L.b);
          DequantI4G32ToFp16(wba + 32ULL * 2560ULL, L.a);
          const auto conv_f = ReadFloatTensor(L.conv_w);
          auto* cw =
              reinterpret_cast<uint16_t*>(base + plan.tensors[9].offset);
          for (size_t ch = 0; ch < 8192; ++ch) {
            for (size_t k = 0; k < 4; ++k) {
              cw[ch * 4 + k] = FloatToHalf(conv_f[k * 8192 + ch]);
            }
          }
          const auto nea = ReadFloatTensor(L.neg_exp_a);
          auto* alog =
              reinterpret_cast<float*>(base + plan.tensors[10].offset);
          for (size_t i = 0; i < 32; ++i) {
            alog[i] = static_cast<float>(std::log(-static_cast<double>(nea[i])));
          }
          const auto dtb = ReadFloatTensor(L.dt_bias);
          std::memcpy(base + plan.tensors[11].offset, dtb.data(), 32 * 4);
          WriteFp16(base + plan.tensors[12].offset, L.g_norm);
          PackI4G32Direct(
              base + plan.tensors[13].offset,
              reinterpret_cast<uint16_t*>(base + plan.tensors[14].offset),
              {L.out_proj}, /*interleave=*/0);
        } else {
          PackI4G32Direct(
              base + plan.tensors[6].offset,
              reinterpret_cast<uint16_t*>(base + plan.tensors[7].offset),
              {L.q_proj, L.k_proj, L.v_proj}, /*interleave=*/0);
          WriteZeroCentredFp16(base + plan.tensors[8].offset, L.q_norm);
          WriteZeroCentredFp16(base + plan.tensors[9].offset, L.k_norm);
          PackI4G32Direct(
              base + plan.tensors[10].offset,
              reinterpret_cast<uint16_t*>(base + plan.tensors[11].offset),
              {L.o_proj}, /*interleave=*/0);
        }
      });
    }
  }

  std::atomic<size_t> next_task{0};
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (unsigned t = 0; t < n_threads; ++t) {
    workers.emplace_back([&]() {
      for (;;) {
        const size_t i = next_task.fetch_add(1, std::memory_order_relaxed);
        if (i >= tasks.size()) break;
        tasks[i]();
      }
    });
  }
  for (auto& th : workers) th.join();
  return out;
}

bool HasPreExportedBlobs(const std::vector<std::filesystem::path>& dirs) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const auto& d : dirs) {
    if (!fs::is_regular_file(d / "globals.bin", ec)) return false;
  }
  return !dirs.empty();
}

}  // namespace

std::vector<std::string> ConfiguredModelPaths() {
  const char* env = std::getenv("NPUDSL_MODELS");
  if (!env || !*env) return {};
#if defined(_WIN32)
  constexpr char kSep = ';';
#else
  constexpr char kSep = ':';
#endif
  std::vector<std::string> out;
  const std::string s(env);
  size_t start = 0;
  while (start <= s.size()) {
    const size_t end = std::min(s.find(kSep, start), s.size());
    if (end > start) out.push_back(s.substr(start, end - start));
    start = end + 1;
  }
  return out;
}

std::optional<LlmSubgraphInfo> MatchLlmSubgraph(
    const litert::compiler::Subgraph& subgraph) {
  LlmSubgraphInfo info;
  const auto inputs = subgraph.Inputs();
  const auto outputs = subgraph.Outputs();
  bool has_prefill_name = false;
  bool has_decode_name = false;

  for (int i = 0; i < static_cast<int>(inputs.size()); ++i) {
    const auto name = inputs[i].Name();
    const std::string lower = absl::AsciiStrToLower(name);
    if (absl::StartsWith(lower, "prefill")) has_prefill_name = true;
    if (absl::StartsWith(lower, "decode")) has_decode_name = true;

    if (info.token_ids_index < 0 && IsIntIndexTensor(inputs[i]) &&
        (NameMatches(name, "token_ids") || NameMatches(name, "tokens"))) {
      info.token_ids_index = i;
      if (auto rt = inputs[i].RankedTensorType(); rt.HasValue()) {
        const auto dims = rt.Value().Layout().Dimensions();
        if (!dims.empty()) info.num_tokens = dims.back();
      }
    } else if (info.positions_index < 0 && IsIntIndexTensor(inputs[i]) &&
               (NameMatches(name, "positions") ||
                NameMatches(name, "input_pos") || NameMatches(name, "pos"))) {
      info.positions_index = i;
    }
  }

  for (int i = 0; i < static_cast<int>(outputs.size()); ++i) {
    const auto name = outputs[i].Name();
    const std::string lower = absl::AsciiStrToLower(name);
    if (absl::StartsWith(lower, "prefill")) has_prefill_name = true;
    if (absl::StartsWith(lower, "decode")) has_decode_name = true;

    if (info.logits_index < 0 && IsFloatLogitsTensor(outputs[i]) &&
        (NameMatches(name, "logits") || NameMatches(name, "logits_output"))) {
      info.logits_index = i;
      if (auto rt = outputs[i].RankedTensorType(); rt.HasValue()) {
        const auto dims = rt.Value().Layout().Dimensions();
        if (!dims.empty() && dims.back() > 0) info.vocab_size = dims.back();
      }
    }
  }

  if (info.token_ids_index < 0 || info.positions_index < 0) {
    return std::nullopt;
  }

  if (info.num_tokens == 1 && !has_prefill_name) {
    info.is_decode = true;
  } else if (info.num_tokens > 1 || info.num_tokens < 0 || has_prefill_name) {
    info.is_decode = false;
  } else {
    info.is_decode = has_decode_name || info.logits_index >= 0;
  }

  if (info.is_decode && info.logits_index < 0) {
    return std::nullopt;
  }
  return info;
}

std::string FormatCallInfo(const LlmSubgraphInfo& info) {
  const std::string base = info.is_decode ? "decode" : "prefill";
  const bool default_indices =
      info.token_ids_index == 0 && info.positions_index == 1 &&
      (!info.is_decode || info.logits_index == 0);
  if (default_indices) return base;
  if (info.is_decode) {
    return absl::StrCat(base, ";", info.token_ids_index, ",",
                        info.positions_index, ",", info.logits_index);
  }
  return absl::StrCat(base, ";", info.token_ids_index, ",",
                      info.positions_index);
}

litert::Expected<std::string> BuildBundleFromPackages(
    const std::vector<std::string>& paths) {
  namespace fs = std::filesystem;
  const auto dirs = ExpandPackageDirs(paths);
  if (dirs.empty()) {
    return litert::Unexpected(kLiteRtStatusErrorNotFound,
                              "NPU DSL: no model package found in NPUDSL_MODELS");
  }

  struct Entry {
    std::string name;
    fs::path path;
    uint64_t size;
    uint64_t offset;
  };
  std::vector<Entry> entries;
  std::set<std::string> labels;
  std::error_code ec;
  for (const auto& d : dirs) {
    const fs::path resolved = fs::weakly_canonical(d, ec);
    const std::string label =
        (ec ? d.filename() : resolved.filename()).string();
    if (!labels.insert(label).second) {
      return litert::Unexpected(
          kLiteRtStatusErrorInvalidArgument,
          absl::StrCat("NPU DSL: two packages named ", label));
    }
    LITERT_ASSIGN_OR_RETURN(const auto files, CollectPackageFiles(d));
    for (const auto& f : files) {
      const fs::path fp = d / f;
      const uint64_t sz = fs::file_size(fp, ec);
      if (ec) {
        return litert::Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat("NPU DSL: cannot stat ", fp.string()));
      }
      entries.push_back({absl::StrCat(label, "/", f), fp, sz, 0});
    }
  }

  uint64_t table_bytes = 16;
  for (const auto& e : entries) {
    table_bytes += ((20 + static_cast<uint64_t>(e.name.size()) + 7) / 8) * 8;
  }
  uint64_t at = ((table_bytes + kFileAlign - 1) / kFileAlign) * kFileAlign;
  for (auto& e : entries) {
    e.offset = at;
    at = ((at + e.size + kFileAlign - 1) / kFileAlign) * kFileAlign;
  }

  std::string out;
  out.reserve(static_cast<size_t>(at));
  out.append(kBundleMagic, sizeof(kBundleMagic));
  AppendLe32(out, kBundleVersion);
  AppendLe32(out, static_cast<uint32_t>(entries.size()));
  for (const auto& e : entries) {
    AppendLe64(out, e.offset);
    AppendLe64(out, e.size);
    AppendLe32(out, static_cast<uint32_t>(e.name.size()));
    out.append(e.name);
    const size_t pad = (8 - (out.size() % 8)) % 8;
    out.append(pad, '\0');
  }
  for (const auto& e : entries) {
    if (out.size() < e.offset) {
      out.append(static_cast<size_t>(e.offset - out.size()), '\0');
    }
    std::ifstream in(e.path, std::ios::binary);
    if (!in) {
      return litert::Unexpected(
          kLiteRtStatusErrorFileIO,
          absl::StrCat("NPU DSL: cannot read ", e.path.string()));
    }
    const size_t before = out.size();
    out.resize(before + static_cast<size_t>(e.size));
    if (e.size > 0 &&
        !in.read(&out[before], static_cast<std::streamsize>(e.size))) {
      return litert::Unexpected(
          kLiteRtStatusErrorFileIO,
          absl::StrCat("NPU DSL: short read on ", e.path.string()));
    }
  }
  return out;
}

bool TryPartition(const litert::compiler::Subgraph& subgraph,
                  LiteRtOpList selected_ops, LiteRtStatus* status) {
  if (ConfiguredModelPaths().empty()) return false;
  const auto info = MatchLlmSubgraph(subgraph);
  if (!info.has_value()) return false;

  const auto ops = subgraph.Ops();
  if (ops.empty()) return false;
  for (const auto& op : ops) {
    const LiteRtStatus st = op.ctx()->push_op(selected_ops, op.Get(), 0);
    if (st != kLiteRtStatusOk) {
      *status = st;
      return true;
    }
  }
  LITERT_LOG(LITERT_INFO,
             "NPU DSL compiler: selected whole %s subgraph (%zu ops, "
             "tokens_in=%d, pos_in=%d, logits_out=%d)",
             info->is_decode ? "decode" : "prefill", ops.size(),
             info->token_ids_index, info->positions_index, info->logits_index);
  *status = kLiteRtStatusOk;
  return true;
}

bool TryCompile(const litert::compiler::Model& model,
                std::vector<std::string>* byte_code,
                std::vector<std::string>* graph_names, LiteRtStatus* status) {
  const auto paths = ConfiguredModelPaths();
  if (paths.empty()) return false;

  const auto num_partitions = model.NumSubgraphs();
  if (num_partitions == 0) return false;

  std::vector<LlmSubgraphInfo> matched;
  matched.reserve(num_partitions);
  int decode_partition = -1;
  for (size_t p = 0; p < num_partitions; ++p) {
    auto sg = model.Subgraph(p);
    if (!sg.HasValue()) return false;
    auto info = MatchLlmSubgraph(sg.Value());
    if (!info.has_value()) return false;
    if (info->is_decode && decode_partition < 0) {
      decode_partition = static_cast<int>(p);
    }
    matched.push_back(*info);
  }

  const auto dirs = ExpandPackageDirs(paths);
  if (dirs.empty()) return false;

  litert::Expected<std::string> bundle =
      litert::Unexpected(kLiteRtStatusErrorNotFound);
  if (HasPreExportedBlobs(dirs)) {
    bundle = BuildBundleFromPackages(paths);
  } else {
    if (decode_partition < 0) return false;
    auto dec_sg = model.Subgraph(decode_partition);
    if (!dec_sg.HasValue()) return false;
    auto tflite_weights = ExtractQwen35_4BG32(dec_sg.Value());
    if (!tflite_weights.has_value()) {
      LITERT_LOG(LITERT_INFO,
                 "NPU DSL compiler: TFLite graph does not match weightless "
                 "package fingerprint; falling back to OpenVINO");
      return false;
    }
    LITERT_LOG(LITERT_INFO,
               "NPU DSL compiler: matched Qwen3.5-4B mixed int4 (32 layers, "
               "g32 + i8 head); packing weights directly from TFLite");
    bundle = BuildBundleFromWeightlessAndTflite(dirs, *tflite_weights);
  }
  if (!bundle.HasValue()) {
    LITERT_LOG(LITERT_ERROR, "%s", bundle.Error().Message().c_str());
    *status = kLiteRtStatusErrorCompilation;
    return true;
  }

  // Store the shared NPUDSL bundle once in byte_code[0]; every partition's
  // call_info points at byte_code_idx 0 (same sharing mechanism as OV
  // GlobalGraph in LiteRtGetCompiledResultCallInfo).
  byte_code->assign(1, std::move(bundle.Value()));
  graph_names->clear();
  graph_names->reserve(num_partitions);
  for (const auto& info : matched) {
    graph_names->push_back(FormatCallInfo(info));
  }
  LITERT_LOG(LITERT_INFO,
             "NPU DSL compiler: packed %zu partitions into 1 shared NPUDSL "
             "bundle (%zu bytes)",
             num_partitions, (*byte_code)[0].size());
  *status = kLiteRtStatusOk;
  return true;
}

}  // namespace litert::openvino::npudsl
