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
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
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
  for (size_t p = 0; p < num_partitions; ++p) {
    auto sg = model.Subgraph(p);
    if (!sg.HasValue()) return false;
    auto info = MatchLlmSubgraph(sg.Value());
    if (!info.has_value()) return false;
    matched.push_back(*info);
  }

  auto bundle = BuildBundleFromPackages(paths);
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
