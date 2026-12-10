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

#include "tensor/models/common/hf_config.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/minijson.h"

namespace litert::tensor::models::common {

namespace {

constexpr absl::string_view kTextConfig = "text_config";
constexpr absl::string_view kModelType = "model_type";

template <class Num>
absl::Status ReadNumberInto(const minijson::value& v, absl::string_view key,
                            Num* dst) {
  const minijson::number* num = v.as<minijson::number>();
  if (num == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("config field '", key, "' is not a number"));
  }
  *dst = static_cast<Num>(*num);
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<HfConfigReader> HfConfigReader::Parse(absl::string_view json) {
  const std::string json_str(json);
  auto root = std::make_shared<minijson::value>();
  const char* cursor = json_str.c_str();
  if (minijson::parse(cursor, *root) != minijson::no_error) {
    return absl::InvalidArgumentError("config.json is not valid JSON");
  }
  if (root->as<minijson::object>() == nullptr) {
    return absl::InvalidArgumentError("config.json root is not an object");
  }
  std::shared_ptr<const minijson::value> shared = std::move(root);
  return HfConfigReader(shared, shared);
}

const minijson::object* HfConfigReader::obj() const {
  return self_ == nullptr ? nullptr : self_->as<minijson::object>();
}

bool HfConfigReader::Lookup(absl::string_view key, minijson::value* out) const {
  const minijson::object* o = obj();
  if (o == nullptr || !o->at(std::string(key), out)) return false;
  return !out->is<minijson::null_t>();
}

HfConfigReader HfConfigReader::root() const {
  return HfConfigReader(root_, root_);
}

HfConfigReader HfConfigReader::text() const {
  HfConfigReader r = root();
  absl::StatusOr<HfConfigReader> text = r.Object(kTextConfig);
  if (text.ok() && text->obj() != nullptr) return *text;
  return r;
}

absl::StatusOr<HfConfigReader> HfConfigReader::Object(
    absl::string_view key) const {
  minijson::value v;
  if (!Lookup(key, &v)) return HfConfigReader(root_, nullptr);
  if (v.as<minijson::object>() == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("config field '", key, "' is not an object"));
  }
  return HfConfigReader(root_,
                        std::make_shared<const minijson::value>(std::move(v)));
}

bool HfConfigReader::Has(absl::string_view key) const {
  minijson::value unused;
  return Lookup(key, &unused);
}

absl::Status HfConfigReader::Read(absl::string_view key, int* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  return ReadNumberInto(v, key, dst);
}

absl::Status HfConfigReader::Read(absl::string_view key, float* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  return ReadNumberInto(v, key, dst);
}

absl::Status HfConfigReader::Read(absl::string_view key, double* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  return ReadNumberInto(v, key, dst);
}

absl::Status HfConfigReader::Read(absl::string_view key, bool* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  const minijson::boolean* b = v.as<minijson::boolean>();
  if (b == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("config field '", key, "' is not a boolean"));
  }
  *dst = *b;
  return absl::OkStatus();
}

absl::Status HfConfigReader::Read(absl::string_view key,
                                  std::string* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  const minijson::string* s = v.as<minijson::string>();
  if (s == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("config field '", key, "' is not a string"));
  }
  *dst = *s;
  return absl::OkStatus();
}

absl::Status HfConfigReader::Read(absl::string_view key,
                                  std::vector<std::string>* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  const minijson::array* items = v.as<minijson::array>();
  if (items == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("config field '", key, "' is not an array"));
  }
  std::vector<std::string> out;
  out.reserve(items->size());
  for (const minijson::value& item : *items) {
    const minijson::string* s = item.as<minijson::string>();
    if (s == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("config field '", key, "' entries must be strings"));
    }
    out.push_back(*s);
  }
  *dst = std::move(out);
  return absl::OkStatus();
}

absl::Status HfConfigReader::Read(absl::string_view key,
                                  std::vector<int>* dst) const {
  minijson::value v;
  if (!Lookup(key, &v)) return absl::OkStatus();
  const minijson::array* items = v.as<minijson::array>();
  if (items == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("config field '", key, "' is not an array"));
  }
  std::vector<int> out;
  out.reserve(items->size());
  for (const minijson::value& item : *items) {
    const minijson::number* n = item.as<minijson::number>();
    if (n == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("config field '", key, "' entries must be numbers"));
    }
    out.push_back(static_cast<int>(*n));
  }
  *dst = std::move(out);
  return absl::OkStatus();
}

absl::Status HfConfigReader::RequireKeys(
    absl::Span<const absl::string_view> keys) const {
  for (absl::string_view key : keys) {
    if (!Has(key)) {
      return absl::InvalidArgumentError(
          absl::StrCat("config.json missing required field '", key, "'"));
    }
  }
  return absl::OkStatus();
}

absl::Status HfConfigReader::ExpectModelType(
    absl::Span<const absl::string_view> accepted, bool required) const {
  bool found = false;
  auto check = [&](const HfConfigReader& r) -> absl::Status {
    if (!r.Has(kModelType)) return absl::OkStatus();
    found = true;
    std::string model_type;
    if (absl::Status s = r.Read(kModelType, &model_type); !s.ok()) return s;
    for (absl::string_view a : accepted) {
      if (model_type == a) return absl::OkStatus();
    }
    return absl::InvalidArgumentError(
        absl::StrCat("unsupported model_type '", model_type, "'; expected ",
                     absl::StrJoin(accepted, " or ",
                                   [](std::string* out, absl::string_view a) {
                                     absl::StrAppend(out, "'", a, "'");
                                   })));
  };
  const HfConfigReader r = root();
  if (absl::Status s = check(r); !s.ok()) return s;
  absl::StatusOr<HfConfigReader> text = r.Object(kTextConfig);
  if (text.ok() && text->obj() != nullptr) {
    if (absl::Status s = check(*text); !s.ok()) return s;
  }
  if (required && !found) {
    return absl::InvalidArgumentError(absl::StrCat(
        "config.json missing required field 'model_type' (expected ",
        absl::StrJoin(accepted, " or ",
                      [](std::string* out, absl::string_view a) {
                        absl::StrAppend(out, "'", a, "'");
                      }),
        ")"));
  }
  return absl::OkStatus();
}

absl::Status HfConfigReader::ReadRopeParameters(
    float* rope_theta, float* partial_rotary_factor) const {
  absl::StatusOr<HfConfigReader> rope = Object("rope_parameters");
  if (!rope.ok()) return rope.status();
  const HfConfigReader& src = rope->obj() != nullptr ? *rope : *this;
  if (absl::Status s = src.Read("rope_theta", rope_theta); !s.ok()) return s;
  if (partial_rotary_factor != nullptr) {
    if (absl::Status s =
            src.Read("partial_rotary_factor", partial_rotary_factor);
        !s.ok()) {
      return s;
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor::models::common
