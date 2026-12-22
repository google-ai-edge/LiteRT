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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/nvidia/tools/signature_check.h"
#include "litert/vendors/nvidia/tools/signature_check_index.h"

namespace litert::nvidia::signature_check {
namespace {

size_t ElementSize(const std::string& dtype) {
  if (dtype == "float32" || dtype == "int32") return 4;
  if (dtype == "int64") return 8;
  if (dtype == "float16" || dtype == "int16") return 2;
  return 1;
}

float HalfValue(uint16_t half) {
  const int exponent = (half >> 10) & 0x1f;
  const int mantissa = half & 0x3ff;
  float value = 0.0f;
  if (exponent == 0) {
    value = std::ldexp(static_cast<float>(mantissa), -24);
  } else if (exponent == 31) {
    value = mantissa == 0 ? std::numeric_limits<float>::infinity()
                          : std::numeric_limits<float>::quiet_NaN();
  } else {
    value = std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
  }
  return (half & 0x8000) != 0 ? -value : value;
}

// The elements of a tensor that are compared: all, but for the open block of
// an indexer ([batch, ring, width]), of which the slots from (the position
// after the call) % ring on are never read: a backend may keep what it likes
// there.
struct Region {
  size_t inner = 1;
  int ring = 0;
  int live = 0;
  bool Has(size_t element) const {
    return ring == 0 || static_cast<int>((element / inner) % ring) < live;
  }
};

Region RegionOf(const Record& record) {
  Region region;
  if (record.kind == "state" &&
      record.tensor.find(std::string(kRingName)) != std::string::npos &&
      record.shape.size() >= 2 && record.shape[1] > 0) {
    region.ring = record.shape[1];
    for (size_t i = 2; i < record.shape.size(); ++i) {
      region.inner *= static_cast<size_t>(std::max(record.shape[i], 1));
    }
    region.live = record.next_pos % region.ring;
  }
  return region;
}

struct Difference {
  bool ok = false;
  std::string text;  // for the report
  std::string json;  // the same as fields
};

// The bytes `test` against the reference's `ref`, both of type `dtype`.
Difference Differ(const std::string& dtype, absl::string_view ref,
                  absl::string_view test, const Region& region,
                  double tolerance) {
  Difference difference;
  if (ref.size() != test.size()) {
    difference.text = absl::StrCat("sizes differ: ", ref.size(), " and ",
                                   test.size(), " bytes (!)");
    difference.json = "\"sizes_differ\":true";
    return difference;
  }
  const size_t width = ElementSize(dtype);
  const size_t count = ref.size() / width;
  if (dtype == "int8") {
    size_t differing = 0;
    int max_delta = 0;
    int max_abs_ref = 0;
    for (size_t i = 0; i < count; ++i) {
      if (!region.Has(i)) continue;
      const int a = static_cast<int>(static_cast<int8_t>(ref[i]));
      const int b = static_cast<int>(static_cast<int8_t>(test[i]));
      max_abs_ref = std::max(max_abs_ref, std::abs(a));
      const int delta = std::abs(a - b);
      if (delta != 0) {
        ++differing;
        max_delta = std::max(max_delta, delta);
      }
    }
    int allowed = 0;
    if (tolerance > 0.0) {
      const double limit = 1.0 + std::floor(tolerance * max_abs_ref);
      allowed = !(limit < static_cast<double>(std::numeric_limits<int>::max()))
                    ? std::numeric_limits<int>::max()
                    : static_cast<int>(limit);
    }
    difference.ok = max_delta <= allowed;
    difference.text = absl::StrCat(differing, " of ", count,
                                   " differ, max delta ", max_delta,
                                   " (allowed ", allowed, ")",
                                   difference.ok ? "" : " (!)");
    difference.json = absl::StrCat("\"differing\":", differing,
                                   ",\"max_delta\":", max_delta,
                                   ",\"allowed\":", allowed);
    return difference;
  }
  if (dtype != "float32" && dtype != "float16") {
    size_t differing = 0;
    for (size_t i = 0; i < count; ++i) {
      differing +=
          region.Has(i) && std::memcmp(ref.data() + i * width,
                                       test.data() + i * width, width) != 0;
    }
    difference.ok = differing == 0;
    difference.text = absl::StrCat(differing, " of ", count, " differ",
                                   difference.ok ? "" : " (!)");
    difference.json = absl::StrCat("\"differing\":", differing);
    return difference;
  }
  const auto value = [&](absl::string_view bytes, size_t i) -> double {
    if (width == 4) {
      float x = 0.0f;
      std::memcpy(&x, bytes.data() + i * 4, 4);
      return x;
    }
    uint16_t half = 0;
    std::memcpy(&half, bytes.data() + i * 2, 2);
    return HalfValue(half);
  };
  double largest = 0.0, error = 0.0;
  bool finite = true, equal = true;
  for (size_t i = 0; i < count; ++i) {
    if (!region.Has(i)) continue;
    const double x = value(ref, i), y = value(test, i);
    equal &= std::memcmp(ref.data() + i * width, test.data() + i * width,
                         width) == 0;
    if (!std::isfinite(x) || !std::isfinite(y)) {
      // An infinity matches itself only, a NaN nothing: two runs that both
      // went wrong do not agree.
      finite &= std::isinf(x) && x == y;
      continue;
    }
    largest = std::max(largest, std::fabs(x));
    error = std::max(error, std::fabs(x - y));
  }
  const double relative = largest > 0.0 ? error / largest : error;
  difference.ok = finite && relative <= tolerance;
  difference.text =
      absl::StrCat("relative ", relative, " (", error, " of ", largest, ")",
                   equal ? " equal bits" : "", finite ? "" : " not finite",
                   difference.ok ? "" : " (!)");
  difference.json = absl::StrCat("\"relative\":", relative,
                                 ",\"error\":", error, ",\"largest\":", largest,
                                 ",\"equal_bits\":", equal ? "true" : "false");
  return difference;
}

// The rows of a float32 tensor whose last dimension is `width`: the index of
// each row's largest value (the lowest, of equal ones), the gap to its second
// largest, and with `other` the largest difference to that tensor's row.
struct Top {
  std::vector<int> index;
  std::vector<double> margin, error;
};

Top TopOf(absl::string_view bytes, absl::string_view other, int width) {
  Top top;
  const size_t rows = width > 0 ? bytes.size() / 4 / width : 0;
  const auto value = [](absl::string_view from, size_t i) {
    float x = 0.0f;
    std::memcpy(&x, from.data() + i * 4, 4);
    return static_cast<double>(x);
  };
  for (size_t r = 0; r < rows; ++r) {
    int best = 0;
    double first = value(bytes, r * width), second = -HUGE_VAL, error = 0.0;
    for (int i = 0; i < width; ++i) {
      const double x = value(bytes, r * width + i);
      if (other.size() == bytes.size()) {
        error = std::max(error, std::fabs(x - value(other, r * width + i)));
      }
      if (i == 0) continue;
      if (x > first) {
        second = first;
        first = x;
        best = i;
      } else {
        second = std::max(second, x);
      }
    }
    top.index.push_back(best);
    top.margin.push_back(first - second);
    top.error.push_back(error);
  }
  return top;
}

bool ReportsTop1(absl::string_view name,
                 const std::vector<std::string>& top1_outputs) {
  return name == "logits" ||
         std::any_of(top1_outputs.begin(), top1_outputs.end(),
                     [name](const std::string& extra) { return extra == name; });
}

// As Differ, and for the rows of `logits` (or any output listed in
// `top1_outputs`), as wide as the vocabulary: in how many the largest value is
// elsewhere in the test, and the smallest gap of the reference between its two
// largest.
Difference DifferRows(const Record& record, absl::string_view ref,
                      absl::string_view test, const Region& region,
                      double tolerance,
                      const std::vector<std::string>& top1_outputs) {
  Difference d = Differ(record.dtype, ref, test, region, tolerance);
  if (!ReportsTop1(record.tensor, top1_outputs) || record.dtype != "float32" ||
      record.shape.empty() || ref.size() != test.size()) {
    return d;
  }
  const Top a = TopOf(ref, test, record.shape.back());
  const Top b = TopOf(test, ref, record.shape.back());
  int differing = 0;
  double margin = HUGE_VAL;
  for (size_t r = 0; r < a.index.size(); ++r) {
    differing += a.index[r] != b.index[r];
    margin = std::min(margin, a.margin[r]);
  }
  absl::StrAppend(&d.text, "; top-1 differs in ", differing, " of ",
                  a.index.size(), " rows, smallest margin ", margin);
  // A row of one value has no second largest, and a NaN no order: no number.
  absl::StrAppend(
      &d.json, ",\"rows\":", a.index.size(), ",\"top1_differing\":", differing,
      ",\"margin\":", std::isfinite(margin) ? absl::StrCat(margin) : "null");
  return d;
}

// Whether the int32 indices `ids` and `other_ids` of the largest of each row
// of the logits `x` and `y` differ at near ties only: in a row where they
// differ, each is its own logits' largest (the lowest index of equal ones),
// the logits differ, and the two largest of `x` are no further apart than
// twice the row's largest difference.
bool AtNearTies(absl::string_view ids, absl::string_view other_ids,
                absl::string_view x, absl::string_view y, int width) {
  const Top top = TopOf(x, y, width), other = TopOf(y, x, width);
  const size_t rows = ids.size() / 4;
  if (ids.size() != other_ids.size() || top.index.size() != rows) return false;
  for (size_t r = 0; r < rows; ++r) {
    int32_t id = 0, other_id = 0;
    std::memcpy(&id, ids.data() + r * 4, 4);
    std::memcpy(&other_id, other_ids.data() + r * 4, 4);
    if (id == other_id) continue;
    if (id != top.index[r] || other_id != other.index[r] ||
        !(top.error[r] > 0.0) || !(top.margin[r] <= 2.0 * top.error[r])) {
      return false;
    }
  }
  return true;
}

void Add(Verdict* verdict, const std::string& label, const Difference& d) {
  verdict->ok &= d.ok;
  ++verdict->compared;
  absl::StrAppend(&verdict->report, label, ": ", d.text, "\n");
}

void Fail(Verdict* verdict, const std::string& line) {
  verdict->ok = false;
  absl::StrAppend(&verdict->report, line, " (!)\n");
}

// The tensors' files of a directory, each read once.
class Files {
 public:
  explicit Files(std::string dir) : dir_(std::move(dir)) {}

  // The bytes of `record`'s tensor: as many as its type and shape say, and
  // not none.
  Expected<const std::string*> Get(const Record& record) {
    auto it = bytes_.find(record.file);
    if (it == bytes_.end()) {
      LITERT_ASSIGN_OR_RETURN(std::string bytes,
                              ReadFile(dir_ + "/" + record.file));
      it = bytes_.emplace(record.file, std::move(bytes)).first;
    }
    size_t expected = ElementSize(record.dtype);
    for (const int dim : record.shape) expected *= static_cast<size_t>(dim);
    const size_t size = it->second.size();
    if (size == 0 || (record.dtype != "other" && size != expected)) {
      return Invalid(absl::StrCat(dir_, "/", record.file, " holds ", size,
                                  " bytes, the tensor ", expected));
    }
    return &it->second;
  }

 private:
  std::string dir_;
  std::map<std::string, std::string> bytes_;
};

// A tensor's type and shape, from dimension `first` on.
std::string TypeOf(const Record& record, size_t first = 0) {
  std::string type = record.dtype + " [";
  for (size_t i = first; i < record.shape.size(); ++i) {
    absl::StrAppend(&type, i == first ? "" : ",", record.shape[i]);
  }
  return type + "]";
}

// Whether the first dimension after the batch counts the signature's rows.
bool HasRows(const Record& record) {
  return record.width > 0 && record.shape.size() >= 2 && record.shape[0] == 1 &&
         record.shape[1] == record.width;
}

}  // namespace

Expected<Verdict> Compare(const std::string& ref_dir,
                          const std::string& test_dir, double tolerance,
                          const std::string& json_path,
                          const std::vector<std::string>& top1_outputs) {
  LITERT_ASSIGN_OR_RETURN(const auto ref, ReadIndex(ref_dir));
  LITERT_ASSIGN_OR_RETURN(const auto test, ReadIndex(test_dir));
  Files ref_files(ref_dir), test_files(test_dir);
  std::map<std::pair<int, std::string>, const Record*> tested, referred;
  Verdict verdict;
  std::string json;
  for (const Record& record : ref) {
    referred[{record.call, record.tensor}] = &record;
  }
  for (const Record& record : test) {
    tested[{record.call, record.tensor}] = &record;
    if (!record.error.empty()) {
      Fail(&verdict, absl::StrCat("call ", record.call, " ", record.signature,
                                  ": the test failed: ", record.error));
    }
  }
  for (const Record& record : ref) {
    if (!record.error.empty()) {
      Fail(&verdict, absl::StrCat("call ", record.call, " ", record.signature,
                                  ": the reference failed: ", record.error));
      continue;
    }
    const auto found = tested.find({record.call, record.tensor});
    if (found == tested.end()) {
      Fail(&verdict, Label(record) + ": the test has no such tensor");
      continue;
    }
    const Record& other = *found->second;
    if (other.signature != record.signature ||
        TypeOf(other) != TypeOf(record)) {
      Fail(&verdict, absl::StrCat(Label(record), ": ", TypeOf(record),
                                  ", the test's is of ", other.signature, ": ",
                                  TypeOf(other)));
      continue;
    }
    const auto a = ref_files.Get(record);
    const auto b = test_files.Get(other);
    if (!a || !b) {
      Fail(&verdict,
           absl::StrCat(Label(record), ": ", (!a ? a : b).Error().Message()));
      continue;
    }
    Difference d = DifferRows(record, **a, **b, RegionOf(record), tolerance,
                              top1_outputs);
    // The indices of the largest logits (`draft_ids`, int32, one per row of
    // the call's `logits`) may differ at near ties, if the logits themselves
    // compare: a backend whose logits are wrong has no ties to plead.
    const auto logits = referred.find({record.call, "logits"});
    const auto other_logits = tested.find({record.call, "logits"});
    if (!d.ok && record.tensor == "draft_ids" && record.dtype == "int32" &&
        logits != referred.end() && other_logits != tested.end() &&
        logits->second->dtype == "float32" && !logits->second->shape.empty() &&
        TypeOf(*logits->second) == TypeOf(*other_logits->second)) {
      const auto x = ref_files.Get(*logits->second);
      const auto y = test_files.Get(*other_logits->second);
      if (x && y && Differ("float32", **x, **y, Region(), tolerance).ok &&
          AtNearTies(**a, **b, **x, **y, logits->second->shape.back())) {
        d.ok = true;
        d.text = d.text.substr(0, d.text.find(" (!)")) +
                 ", at near ties of the logits";
        absl::StrAppend(&d.json, ",\"near_ties\":true");
      }
    }
    Add(&verdict, Label(record), d);
    absl::StrAppend(&json, "{\"call\":", record.call,
                    ",\"signature\":", Quoted(record.signature),
                    ",\"tensor\":", Quoted(record.tensor),
                    ",\"ok\":", d.ok ? "true" : "false", ",", d.json, "}\n");
  }
  if (verdict.compared == 0) Fail(&verdict, "nothing to compare");
  if (!json_path.empty()) LITERT_RETURN_IF_ERROR(WriteFile(json_path, json));
  return verdict;
}

Expected<Verdict> Consistency(const std::string& dir, const std::string& with,
                              double tolerance,
                              const std::vector<std::string>& top1_outputs) {
  LITERT_ASSIGN_OR_RETURN(const auto ref, ReadIndex(dir));
  LITERT_ASSIGN_OR_RETURN(const auto test, ReadIndex(with));
  Files ref_files(dir), test_files(with);
  // The reference's rows by (tensor, position) (row -1: the whole tensor of a
  // call from that position) and its states by (state, positions read).
  std::map<std::pair<std::string, int>, std::pair<const Record*, int>> rows;
  std::map<std::pair<std::string, int>, const Record*> states;
  Verdict verdict;
  for (const Record& record : ref) {
    if (!record.error.empty()) {
      Fail(&verdict, absl::StrCat("call ", record.call, " ", record.signature,
                                  " of ", dir, " failed: ", record.error));
    } else if (record.kind == "state") {
      if (!record.stale)
        states.emplace(std::make_pair(record.state, record.next_pos), &record);
    } else if (!HasRows(record)) {
      rows.emplace(std::make_pair(record.tensor, record.pos),
                   std::make_pair(&record, -1));
    } else {
      for (int r = 0; r < record.rows; ++r) {
        rows.emplace(std::make_pair(record.tensor, record.pos + r),
                     std::make_pair(&record, r));
      }
    }
  }
  for (const Record& record : test) {
    if (!record.error.empty()) {
      Fail(&verdict, absl::StrCat("call ", record.call, " ", record.signature,
                                  " of ", with, " failed: ", record.error));
      continue;
    }
    if (record.kind == "state" && record.stale) continue;
    const auto b = test_files.Get(record);
    if (!b) {
      Fail(&verdict, absl::StrCat(Label(record), ": ", b.Error().Message()));
      continue;
    }
    if (record.kind == "state") {
      const std::string label =
          absl::StrCat(Label(record), " (", record.state, " before position ",
                       record.next_pos, ")");
      const auto found = states.find({record.state, record.next_pos});
      if (found == states.end() || TypeOf(*found->second) != TypeOf(record)) {
        Fail(&verdict, absl::StrCat(label, ": ", dir, " has no such state"));
        continue;
      }
      const auto a = ref_files.Get(*found->second);
      if (!a) {
        Fail(&verdict, absl::StrCat(label, ": ", a.Error().Message()));
        continue;
      }
      Add(&verdict, label,
          Differ(record.dtype, **a, **b, RegionOf(record), tolerance));
      continue;
    }
    // A row against a row: the shapes after the rows' dimension are equal.
    const bool by_row = HasRows(record);
    const size_t inner = by_row ? 2 : 0;
    for (int r = 0; r < (by_row ? record.rows : 1); ++r) {
      const std::string label = absl::StrCat(
          Label(record), by_row ? absl::StrCat(" row ", r) : std::string(),
          " (position ", record.pos + r, ")");
      const auto found = rows.find({record.tensor, record.pos + r});
      if (found == rows.end() || (found->second.second < 0) == by_row ||
          TypeOf(*found->second.first, inner) != TypeOf(record, inner)) {
        Fail(&verdict, absl::StrCat(label, ": ", dir, " has no such row"));
        continue;
      }
      const Record& other = *found->second.first;
      const auto a = ref_files.Get(other);
      if (!a) {
        Fail(&verdict, absl::StrCat(label, ": ", a.Error().Message()));
        continue;
      }
      absl::string_view x = **a, y = **b;
      if (by_row) {
        const size_t a_row = x.size() / other.width;
        const size_t b_row = y.size() / record.width;
        x = x.substr(found->second.second * a_row, a_row);
        y = y.substr(r * b_row, b_row);
      }
      Add(&verdict, label,
          DifferRows(record, x, y, Region(), tolerance, top1_outputs));
    }
  }
  if (verdict.compared == 0) Fail(&verdict, "nothing to compare");
  return verdict;
}

}  // namespace litert::nvidia::signature_check
