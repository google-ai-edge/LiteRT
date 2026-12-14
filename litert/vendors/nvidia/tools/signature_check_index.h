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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_INDEX_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_INDEX_H_

// What a signature_check run leaves in its directory (signature_check.h):
// index.jsonl, one line per tensor of a call or per failed call, and the
// tensors' packed bytes.

#include <cstddef>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"

namespace litert::nvidia::signature_check {

inline constexpr absl::string_view kStatePrefix = "kv_cache_";
inline constexpr absl::string_view kStepStatePrefix = "kv_cache_vstep";
inline constexpr absl::string_view kRingName = "idx_ring_k";

inline Error Invalid(const std::string& message) {
  return Error(kLiteRtStatusErrorInvalidArgument, message);
}

inline Expected<std::string> ReadFile(const std::string& path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) {
    return Error(kLiteRtStatusErrorFileIO, path + " is not a file");
  }
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = in ? std::streamoff(in.tellg()) : -1;
  if (size < 0) return Error(kLiteRtStatusErrorFileIO, "Cannot open " + path);
  std::string bytes(static_cast<size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(bytes.data(), static_cast<std::streamsize>(size))) {
    return Error(kLiteRtStatusErrorFileIO, "Cannot read " + path);
  }
  return bytes;
}

inline Expected<void> WriteFile(const std::string& path,
                                const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) return Error(kLiteRtStatusErrorFileIO, "Cannot write " + path);
  return {};
}

// ---------------------------------------------------------------------------
// The index: one line per tensor of a call, or per failed call.
// ---------------------------------------------------------------------------

struct Record {
  int call = 0;
  std::string signature;
  std::string tensor;
  std::string kind;   // "output", or "state" with the state's name in `state`
  std::string state;  // (a per-row copy is a state under the state's name)
  std::string dtype;
  std::vector<int> shape;
  int pos = 0;         // the position of the call's first row
  int rows = 0;        // the call's rows
  int width = 0;       // the signature's rows
  int next_pos = 0;    // a state: the first position it has not read
  bool stale = false;  // a state that a rollback before the call left alone
  std::string file;
  std::string error;
};

// `text` as a JSON string, its control characters as spaces.
inline std::string Quoted(const std::string& text) {
  std::string quoted = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') quoted.push_back('\\');
    quoted.push_back(static_cast<unsigned char>(c) < 0x20 ? ' ' : c);
  }
  return quoted + "\"";
}

inline std::string ToJson(const Record& record) {
  std::string line = absl::StrCat("{\"call\":", record.call,
                                  ",\"signature\":", Quoted(record.signature));
  if (!record.error.empty()) {
    return absl::StrCat(line, ",\"error\":", Quoted(record.error), "}");
  }
  absl::StrAppend(&line, ",\"tensor\":", Quoted(record.tensor),
                  ",\"kind\":", Quoted(record.kind),
                  ",\"state\":", Quoted(record.state),
                  ",\"dtype\":", Quoted(record.dtype), ",\"shape\":[");
  for (size_t i = 0; i < record.shape.size(); ++i) {
    absl::StrAppend(&line, i == 0 ? "" : ",", record.shape[i]);
  }
  return absl::StrCat(line, "],\"pos\":", record.pos, ",\"rows\":", record.rows,
                      ",\"width\":", record.width,
                      ",\"next_pos\":", record.next_pos,
                      ",\"stale\":", record.stale ? "true" : "false",
                      ",\"file\":", Quoted(record.file), "}");
}

// A line as ToJson writes it: a flat object of strings, integers, bools and
// one array of integers.
inline Expected<Record> ParseRecord(const std::string& line) {
  Record record;
  size_t i = 0;
  const auto skip = [&]() {
    while (i < line.size() &&
           (line[i] == ' ' || line[i] == ',' || line[i] == ':')) {
      ++i;
    }
  };
  const auto quoted = [&](std::string* out) {
    if (i >= line.size() || line[i] != '"') return false;
    for (++i; i < line.size() && line[i] != '"'; ++i) {
      if (line[i] == '\\' && i + 1 < line.size()) ++i;
      out->push_back(line[i]);
    }
    return i++ < line.size();
  };
  const auto integer = [&](int* out) {
    const size_t first = i;
    while (i < line.size() &&
           (line[i] == '-' || (line[i] >= '0' && line[i] <= '9'))) {
      ++i;
    }
    return absl::SimpleAtoi(line.substr(first, i - first), out);
  };
  const Error malformed = Invalid("Malformed index line: " + line);
  if (line.empty() || line[0] != '{') return malformed;
  for (i = 1;;) {
    skip();
    if (i < line.size() && line[i] == '}') {
      // A tensor's line names its file and type, and its call has rows.
      bool sound = record.kind == "output" || record.kind == "state";
      sound &= !record.file.empty() && !record.dtype.empty();
      sound &= record.rows >= 1 && record.rows <= record.width;
      for (const int dim : record.shape) sound &= dim >= 0;
      if (record.error.empty() && !sound) return malformed;
      return record;
    }
    std::string key, text;
    if (!quoted(&key)) return malformed;
    skip();
    if (i >= line.size()) return malformed;
    int number = 0;
    if (line[i] == '"') {
      if (!quoted(&text)) return malformed;
    } else if (line[i] == '[') {
      for (++i;;) {
        skip();
        if (i < line.size() && line[i] == ']') break;
        if (!integer(&number)) return malformed;
        record.shape.push_back(number);
      }
      ++i;
    } else if (line.compare(i, 4, "true") == 0) {
      number = 1;
      i += 4;
    } else if (line.compare(i, 5, "false") == 0) {
      i += 5;
    } else if (!integer(&number)) {
      return malformed;
    }
    if (key == "call") record.call = number;
    if (key == "signature") record.signature = text;
    if (key == "tensor") record.tensor = text;
    if (key == "kind") record.kind = text;
    if (key == "state") record.state = text;
    if (key == "dtype") record.dtype = text;
    if (key == "pos") record.pos = number;
    if (key == "rows") record.rows = number;
    if (key == "width") record.width = number;
    if (key == "next_pos") record.next_pos = number;
    if (key == "stale") record.stale = number != 0;
    if (key == "file") record.file = text;
    if (key == "error") record.error = text;
  }
}

inline Expected<std::vector<Record>> ReadIndex(const std::string& dir) {
  std::ifstream in(dir + "/index.jsonl");
  if (!in) {
    return Error(kLiteRtStatusErrorFileIO,
                 "Cannot open " + dir + "/index.jsonl");
  }
  std::vector<Record> records;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    LITERT_ASSIGN_OR_RETURN(Record record, ParseRecord(line));
    records.push_back(std::move(record));
  }
  return records;
}

// `kv_cache_vstep<row>_<suffix>`: the state `kv_cache_<suffix>` after the
// rows up to `row` of its call.
inline bool IsStepState(absl::string_view name, int* row, std::string* state) {
  if (!absl::ConsumePrefix(&name, kStepStatePrefix)) return false;
  const size_t underscore = name.find('_');
  if (underscore == absl::string_view::npos ||
      !absl::SimpleAtoi(name.substr(0, underscore), row) || *row < 0) {
    return false;
  }
  *state = absl::StrCat(kStatePrefix, name.substr(underscore + 1));
  return true;
}

inline std::string Label(const Record& record) {
  return absl::StrCat("call ", record.call, " ", record.signature, " ",
                      record.tensor);
}

}  // namespace litert::nvidia::signature_check

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_INDEX_H_
