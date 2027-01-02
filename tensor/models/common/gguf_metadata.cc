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

#include "tensor/models/common/gguf_metadata.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>  // NOLINT
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "gguf.h"  // from @llama_cpp
#include "tensor/examples/gguf/gguf_header_reader.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/mapped_file.h"
#include "sentencepiece_model.pb.h"  // from @sentencepiece

namespace litert::tensor::models::common {
namespace {

struct GgufArchRegistryState {
  absl::Mutex mu;
  absl::flat_hash_map<std::string, std::shared_ptr<const GgufArchHandler>>
      by_model_type ABSL_GUARDED_BY(mu);
  absl::flat_hash_map<std::string, std::shared_ptr<const GgufArchHandler>>
      by_alias ABSL_GUARDED_BY(mu);
};

GgufArchRegistryState& ArchRegistryState() {
  static absl::NoDestructor<GgufArchRegistryState> state;
  return *state;
}

std::shared_ptr<const GgufArchHandler> FindCustomArchByAlias(
    absl::string_view alias) {
  GgufArchRegistryState& state = ArchRegistryState();
  absl::MutexLock lock(state.mu);
  if (auto it = state.by_alias.find(alias); it != state.by_alias.end()) {
    return it->second;
  }
  if (auto it = state.by_model_type.find(alias);
      it != state.by_model_type.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<const GgufArchHandler> FindCustomArchByModelType(
    absl::string_view model_type) {
  GgufArchRegistryState& state = ArchRegistryState();
  absl::MutexLock lock(state.mu);
  auto it = state.by_model_type.find(model_type);
  return it != state.by_model_type.end() ? it->second : nullptr;
}

// Callback for `gguf_init_from_callback`. `ScopedGgufHeader::Open` maps the
// file and passes the address of an `absl::Span<const uint8_t>` over the whole
// mapping, carrying both base pointer and byte length, as `userdata`.
size_t ReadHeaderCallback(void* userdata, void* output, uint64_t offset,
                          size_t len) {
  const auto span = *static_cast<const absl::Span<const uint8_t>*>(userdata);
  if (offset < span.size()) {
    const size_t avail = span.size() - static_cast<size_t>(offset);
    const size_t to_copy = std::min(len, avail);
    std::memcpy(output, span.data() + offset, to_copy);
    if (to_copy < len) {
      std::memset(static_cast<uint8_t*>(output) + to_copy, 0, len - to_copy);
    }
  } else {
    std::memset(output, 0, len);
  }
  return len;
}

struct GgufHeaderView {
  const FastGgufHeader* fast = nullptr;
  const gguf_context* ctx = nullptr;
  absl::Span<const FastGgufHeader> extra_fast;

  explicit GgufHeaderView(const gguf_context* c) : ctx(c) {}
  explicit GgufHeaderView(const FastGgufHeader* f,
                          absl::Span<const FastGgufHeader> extra = {})
      : fast(f), extra_fast(extra) {}
};

class ScopedGgufHeader {
 public:
  static absl::StatusOr<ScopedGgufHeader> Open(absl::string_view file_path) {
    return OpenImpl(file_path, /*prefer_fast=*/false,
                    /*load_split_shards=*/false);
  }

  // Parses the header with `FastGgufHeader` when possible. With
  // `load_split_shards`, also maps and parses every sibling shard of a split
  // GGUF set so tensor shapes can be read across shards.
  static absl::StatusOr<ScopedGgufHeader> OpenFast(absl::string_view file_path,
                                                   bool load_split_shards) {
    return OpenImpl(file_path, /*prefer_fast=*/true, load_split_shards);
  }

  ScopedGgufHeader(ScopedGgufHeader&& other) noexcept
      : mapped_(std::move(other.mapped_)),
        fast_(std::move(other.fast_)),
        extra_mapped_(std::move(other.extra_mapped_)),
        extra_fast_(std::move(other.extra_fast_)),
        ctx_(std::exchange(other.ctx_, nullptr)) {}

  ScopedGgufHeader& operator=(ScopedGgufHeader&& other) noexcept {
    if (this != &other) {
      Reset();
      mapped_ = std::move(other.mapped_);
      fast_ = std::move(other.fast_);
      extra_mapped_ = std::move(other.extra_mapped_);
      extra_fast_ = std::move(other.extra_fast_);
      ctx_ = std::exchange(other.ctx_, nullptr);
    }
    return *this;
  }

  ~ScopedGgufHeader() { Reset(); }

  const gguf_context* ctx() const { return ctx_; }
  GgufHeaderView view() const {
    return fast_.has_value()
               ? GgufHeaderView(&*fast_, absl::MakeConstSpan(extra_fast_))
               : GgufHeaderView(ctx_);
  }

 private:
  static absl::StatusOr<ScopedGgufHeader> OpenImpl(absl::string_view file_path,
                                                   bool prefer_fast,
                                                   bool load_split_shards) {
    std::string effective_path(file_path);
    const std::vector<std::string> split_paths = ParseGgufSplitPaths(file_path);
    if (split_paths.size() > 1 && split_paths[0] != file_path) {
      // The requested shard itself must exist; otherwise a typo'd shard path
      // would silently return the primary shard's metadata.
      std::error_code ec;
      if (!std::filesystem::exists(std::string(file_path), ec) || ec) {
        return absl::NotFoundError(
            absl::StrCat("GGUF split shard not found: ", file_path));
      }
      if (!std::filesystem::exists(split_paths[0], ec) || ec) {
        return absl::NotFoundError(
            absl::StrCat("GGUF split primary shard not found: ", split_paths[0],
                         " (requested via ", file_path, ")"));
      }
      effective_path = split_paths[0];
    }
    absl::StatusOr<MappedFile> mapped =
        MappedFile::OpenReadOnly(effective_path);
    if (!mapped.ok()) {
      return mapped.status();
    }
    absl::Span<const uint8_t> mapped_bytes = mapped->span();
    if (prefer_fast) {
      if (absl::StatusOr<FastGgufHeader> fast =
              FastGgufHeader::Parse(mapped_bytes);
          fast.ok()) {
        std::vector<MappedFile> extra_mapped;
        std::vector<FastGgufHeader> extra_fast;
        if (load_split_shards && split_paths.size() > 1) {
          // Same shard policy as `GgufLoader::Load`: missing or unparseable
          // required shards are errors, not silently partial metadata.
          LRT_TENSOR_ASSIGN_OR_RETURN(
              const std::vector<std::string> shards,
              ResolveGgufSplitShards(
                  file_path, split_paths,
                  fast->GetInt(fast->FindKey("split.count"))));
          for (size_t s = 1; s < shards.size(); ++s) {
            LRT_TENSOR_ASSIGN_OR_RETURN(MappedFile shard_map,
                                        MappedFile::OpenReadOnly(shards[s]));
            absl::StatusOr<FastGgufHeader> shard_fast =
                FastGgufHeader::Parse(shard_map.span());
            if (!shard_fast.ok()) {
              return absl::InvalidArgumentError(
                  absl::StrCat("Failed to parse GGUF split shard ", shards[s],
                               ": ", shard_fast.status().message()));
            }
            extra_mapped.push_back(std::move(shard_map));
            extra_fast.push_back(*std::move(shard_fast));
          }
        }
        return ScopedGgufHeader(*std::move(mapped), *std::move(fast),
                                std::move(extra_mapped), std::move(extra_fast));
      }
    }
    gguf_init_params params = {.no_alloc = true, .ctx = nullptr};
    gguf_context* ctx = gguf_init_from_callback(
        ReadHeaderCallback, &mapped_bytes, /*max_chunk_read=*/0,
        mapped_bytes.size() + GGUF_DEFAULT_ALIGNMENT, params);
    if (ctx == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Failed to parse GGUF header: ", file_path));
    }
    return ScopedGgufHeader(*std::move(mapped), ctx);
  }

  ScopedGgufHeader(MappedFile mapped, gguf_context* ctx)
      : mapped_(std::move(mapped)), ctx_(ctx) {}
  ScopedGgufHeader(MappedFile mapped, FastGgufHeader fast,
                   std::vector<MappedFile> extra_mapped,
                   std::vector<FastGgufHeader> extra_fast)
      : mapped_(std::move(mapped)),
        fast_(std::move(fast)),
        extra_mapped_(std::move(extra_mapped)),
        extra_fast_(std::move(extra_fast)) {}

  void Reset() {
    extra_fast_.clear();
    extra_mapped_.clear();
    fast_.reset();
    if (ctx_ != nullptr) {
      gguf_free(ctx_);
      ctx_ = nullptr;
    }
    mapped_.Reset();
  }

  MappedFile mapped_;
  std::optional<FastGgufHeader> fast_;
  std::vector<MappedFile> extra_mapped_;
  std::vector<FastGgufHeader> extra_fast_;
  gguf_context* ctx_ = nullptr;
};

int64_t FindKey(GgufHeaderView h, const char* key) {
  return h.fast != nullptr ? h.fast->FindKey(key) : gguf_find_key(h.ctx, key);
}

std::optional<size_t> GetArrayLen(GgufHeaderView h, int64_t id) {
  if (id < 0) return std::nullopt;
  if (h.fast != nullptr) {
    if (static_cast<uint64_t>(id) >= h.fast->kvs().size()) return std::nullopt;
    const FastGgufHeader::KvEntry& kv =
        h.fast->kvs()[static_cast<size_t>(id)];
    return kv.type == GGUF_TYPE_ARRAY ? std::optional<size_t>(kv.array_len)
                                      : std::nullopt;
  }
  if (id >= gguf_get_n_kv(h.ctx)) return std::nullopt;
  return gguf_get_kv_type(h.ctx, id) == GGUF_TYPE_ARRAY
             ? std::optional<size_t>(gguf_get_arr_n(h.ctx, id))
             : std::nullopt;
}

// Returns the element type of the array KV `id`, or `std::nullopt` if `id` is
// not an array.
std::optional<gguf_type> GetArrayElementType(GgufHeaderView h, int64_t id) {
  if (!GetArrayLen(h, id).has_value()) return std::nullopt;
  if (h.fast != nullptr) {
    return h.fast->kvs()[static_cast<size_t>(id)].array_elem_type;
  }
  return gguf_get_arr_type(h.ctx, id);
}

// Note: `gguf_find_key` and `gguf_find_tensor` require NUL-terminated
// `const char*` strings (`absl::string_view` is not NUL-terminated), so these
// helpers accept `const char*` directly to avoid `std::string` copies on
// string-literal keys.
std::optional<std::string> GetKvString(GgufHeaderView h, const char* key) {
  if (h.fast != nullptr) {
    const std::optional<absl::string_view> val =
        h.fast->GetString(h.fast->FindKey(key));
    return val.has_value() ? std::optional<std::string>(*val) : std::nullopt;
  }
  const int64_t id = gguf_find_key(h.ctx, key);
  if (id < 0 || gguf_get_kv_type(h.ctx, id) != GGUF_TYPE_STRING) {
    return std::nullopt;
  }
  const char* val = gguf_get_val_str(h.ctx, id);
  return val != nullptr ? std::optional<std::string>(val) : std::nullopt;
}

bool IsGgufIntegerType(gguf_type type) {
  switch (type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
      return true;
    default:
      return false;
  }
}

std::optional<int64_t> ReadArrayIntElement(GgufHeaderView h, int64_t id,
                                           size_t idx) {
  if (id < 0) return std::nullopt;
  if (h.fast != nullptr) {
    return h.fast->GetArrayInt(id, idx);
  }
  if (id >= gguf_get_n_kv(h.ctx) ||
      gguf_get_kv_type(h.ctx, id) != GGUF_TYPE_ARRAY ||
      idx >= gguf_get_arr_n(h.ctx, id)) {
    return std::nullopt;
  }
  const gguf_type arr_type = gguf_get_arr_type(h.ctx, id);
  // `gguf_get_arr_data` aborts on string arrays, so check the type first.
  if (!IsGgufIntegerType(arr_type)) return std::nullopt;
  const void* data = gguf_get_arr_data(h.ctx, id);
  if (data == nullptr) return std::nullopt;
  switch (arr_type) {
    case GGUF_TYPE_UINT8:
      return static_cast<const uint8_t*>(data)[idx];
    case GGUF_TYPE_INT8:
      return static_cast<const int8_t*>(data)[idx];
    case GGUF_TYPE_UINT16:
      return static_cast<const uint16_t*>(data)[idx];
    case GGUF_TYPE_INT16:
      return static_cast<const int16_t*>(data)[idx];
    case GGUF_TYPE_UINT32:
      return static_cast<const uint32_t*>(data)[idx];
    case GGUF_TYPE_INT32:
      return static_cast<const int32_t*>(data)[idx];
    case GGUF_TYPE_UINT64:
      return static_cast<int64_t>(static_cast<const uint64_t*>(data)[idx]);
    case GGUF_TYPE_INT64:
      return static_cast<const int64_t*>(data)[idx];
    default:
      return std::nullopt;
  }
}

std::optional<bool> ReadArrayBoolElement(GgufHeaderView h, int64_t id,
                                         size_t idx) {
  if (id < 0) return std::nullopt;
  if (h.fast != nullptr) {
    return h.fast->GetArrayBool(id, idx);
  }
  if (id >= gguf_get_n_kv(h.ctx) ||
      gguf_get_kv_type(h.ctx, id) != GGUF_TYPE_ARRAY ||
      idx >= gguf_get_arr_n(h.ctx, id)) {
    return std::nullopt;
  }
  const gguf_type elem_type = gguf_get_arr_type(h.ctx, id);
  if (elem_type == GGUF_TYPE_BOOL) {
    const void* data = gguf_get_arr_data(h.ctx, id);
    if (data != nullptr) {
      return static_cast<const int8_t*>(data)[idx] != 0;
    }
    return std::nullopt;
  }
  if (const auto v = ReadArrayIntElement(h, id, idx); v.has_value()) {
    return *v != 0;
  }
  return std::nullopt;
}

std::optional<int64_t> GetKvInt(GgufHeaderView h, const char* key) {
  if (h.fast != nullptr) {
    return h.fast->GetInt(h.fast->FindKey(key));
  }
  const int64_t id = gguf_find_key(h.ctx, key);
  if (id < 0) return std::nullopt;
  switch (gguf_get_kv_type(h.ctx, id)) {
    case GGUF_TYPE_UINT8:
      return gguf_get_val_u8(h.ctx, id);
    case GGUF_TYPE_INT8:
      return gguf_get_val_i8(h.ctx, id);
    case GGUF_TYPE_UINT16:
      return gguf_get_val_u16(h.ctx, id);
    case GGUF_TYPE_INT16:
      return gguf_get_val_i16(h.ctx, id);
    case GGUF_TYPE_UINT32:
      return gguf_get_val_u32(h.ctx, id);
    case GGUF_TYPE_INT32:
      return gguf_get_val_i32(h.ctx, id);
    case GGUF_TYPE_UINT64:
      return static_cast<int64_t>(gguf_get_val_u64(h.ctx, id));
    case GGUF_TYPE_INT64:
      return gguf_get_val_i64(h.ctx, id);
    case GGUF_TYPE_ARRAY:
      if (gguf_get_arr_n(h.ctx, id) > 0) {
        return ReadArrayIntElement(h, id, 0);
      }
      return std::nullopt;
    default:
      return std::nullopt;
  }
}

std::optional<double> GetKvFloat(GgufHeaderView h, const char* key) {
  if (h.fast != nullptr) {
    return h.fast->GetFloat(h.fast->FindKey(key));
  }
  const int64_t id = gguf_find_key(h.ctx, key);
  if (id < 0) return std::nullopt;
  switch (gguf_get_kv_type(h.ctx, id)) {
    case GGUF_TYPE_FLOAT32:
      return gguf_get_val_f32(h.ctx, id);
    case GGUF_TYPE_FLOAT64:
      return gguf_get_val_f64(h.ctx, id);
    default:
      if (const std::optional<int64_t> iv = GetKvInt(h, key); iv.has_value()) {
        return static_cast<double>(*iv);
      }
      return std::nullopt;
  }
}

std::optional<bool> GetKvBool(GgufHeaderView h, const char* key) {
  if (h.fast != nullptr) {
    return h.fast->GetBool(h.fast->FindKey(key));
  }
  const int64_t id = gguf_find_key(h.ctx, key);
  if (id < 0) return std::nullopt;
  if (gguf_get_kv_type(h.ctx, id) == GGUF_TYPE_BOOL) {
    return gguf_get_val_bool(h.ctx, id);
  }
  if (const std::optional<int64_t> iv = GetKvInt(h, key); iv.has_value()) {
    return *iv != 0;
  }
  return std::nullopt;
}

void AppendKvIntIds(GgufHeaderView h, const char* key, std::vector<int>* out) {
  const int64_t id = FindKey(h, key);
  if (id < 0) return;
  if (const std::optional<size_t> n = GetArrayLen(h, id); n.has_value()) {
    for (size_t i = 0; i < *n; ++i) {
      if (const std::optional<int64_t> v = ReadArrayIntElement(h, id, i);
          v.has_value() && *v >= 0 && *v <= std::numeric_limits<int>::max()) {
        out->push_back(static_cast<int>(*v));
      }
    }
    return;
  }
  if (const std::optional<int64_t> v = GetKvInt(h, key);
      v.has_value() && *v >= 0 && *v <= std::numeric_limits<int>::max()) {
    out->push_back(static_cast<int>(*v));
  }
}

// Appends `<end_of_turn>` / `<turn|>` token IDs from `tokenizer.ggml.tokens`
// to `eos_ids` if not already present (matching HF `config.json` `[1, 106]`).
void AppendTurnEndEosTokenIdsFromVocab(GgufHeaderView h,
                                       std::vector<int>* eos_ids) {
  auto maybe_add = [&](size_t i, absl::string_view tok) {
    if (tok == "<end_of_turn>" || tok == "<turn|>") {
      const int id = static_cast<int>(i);
      if (absl::c_find(*eos_ids, id) == eos_ids->end()) {
        eos_ids->push_back(id);
      }
    }
  };
  if (h.fast != nullptr) {
    const int64_t tokens_id = h.fast->FindKey("tokenizer.ggml.tokens");
    h.fast->ForEachArrayString(tokens_id, 256,
                               [&](size_t i, absl::string_view tok) {
                                 maybe_add(i, tok);
                                 return true;
                               });
    return;
  }
  const int64_t tokens_id = gguf_find_key(h.ctx, "tokenizer.ggml.tokens");
  if (tokens_id < 0 || gguf_get_kv_type(h.ctx, tokens_id) != GGUF_TYPE_ARRAY ||
      gguf_get_arr_type(h.ctx, tokens_id) != GGUF_TYPE_STRING) {
    return;
  }
  const size_t n_tok = std::min<size_t>(gguf_get_arr_n(h.ctx, tokens_id), 256);
  for (size_t i = 0; i < n_tok; ++i) {
    const char* raw_tok = gguf_get_arr_str(h.ctx, tokens_id, i);
    if (raw_tok == nullptr) continue;
    maybe_add(i, raw_tok);
  }
}

const int64_t* FindTensorNe(GgufHeaderView h, const char* name) {
  if (h.fast != nullptr) {
    if (const int64_t tid = h.fast->FindTensor(name); tid >= 0) {
      return h.fast->tensors()[static_cast<size_t>(tid)].ne.data();
    }
    for (const FastGgufHeader& shard : h.extra_fast) {
      if (const int64_t tid = shard.FindTensor(name); tid >= 0) {
        return shard.tensors()[static_cast<size_t>(tid)].ne.data();
      }
    }
    return nullptr;
  }
  const int64_t tid = gguf_find_tensor(h.ctx, name);
  return tid >= 0 ? gguf_get_tensor_ne(h.ctx, tid) : nullptr;
}

struct InferredArch {
  std::string gguf_arch;
  std::string hf_model_type;
};

InferredArch DetectArchitecture(GgufHeaderView ctx) {
  std::string arch = GetKvString(ctx, "general.architecture").value_or("");
  if (arch.empty()) {
    return InferredArch{};
  }
  std::string model_type = arch;
  for (const char* raw_key :
       {"general.config_json", "huggingface.config_json"}) {
    if (auto raw = GetKvString(ctx, raw_key);
        raw.has_value() && !raw->empty()) {
      const nlohmann::json cfg = nlohmann::json::parse(
          *raw, /*cb=*/nullptr, /*allow_exceptions=*/false);
      if (cfg.is_object()) {
        if (auto it = cfg.find("model_type");
            it != cfg.end() && it->is_string() &&
            !it->get_ref<const std::string&>().empty()) {
          model_type = it->get<std::string>();
          break;
        }
      }
    }
  }
  if (model_type == "qwen35" || model_type == "qwen3_5" ||
      model_type == "qwen3_5_text") {
    model_type = "qwen3_5";
    arch = "qwen35";
  } else if (model_type == "qwen35moe") {
    model_type = "qwen3_5_moe";
  } else if (model_type == "lfm2moe" || model_type == "lfm2_moe") {
    model_type = "lfm2_moe";
    arch = "lfm2moe";
  } else if (model_type == "gemma4" || model_type == "gemma4_text") {
    model_type = "gemma4";
    arch = "gemma4";
  } else if (std::shared_ptr<const GgufArchHandler> custom =
                 FindCustomArchByAlias(model_type);
             custom != nullptr) {
    model_type = custom->hf_model_type;
  }
  return InferredArch{.gguf_arch = arch, .hf_model_type = model_type};
}

int64_t FindArchKey(GgufHeaderView ctx, const InferredArch& arch,
                    absl::string_view suffix) {
  if (!arch.gguf_arch.empty()) {
    const int64_t id =
        FindKey(ctx, absl::StrCat(arch.gguf_arch, ".", suffix).c_str());
    if (id >= 0) return id;
  }
  if (!arch.hf_model_type.empty() && arch.hf_model_type != arch.gguf_arch) {
    const int64_t id =
        FindKey(ctx, absl::StrCat(arch.hf_model_type, ".", suffix).c_str());
    if (id >= 0) return id;
  }
  return -1;
}

// Reads `<gguf_arch>.<suffix>` with `get`, falling back to
// `<hf_model_type>.<suffix>` when the former is absent or of another type.
template <typename T>
std::optional<T> GetArchValue(
    GgufHeaderView ctx, const InferredArch& arch, absl::string_view suffix,
    std::optional<T> (*get)(GgufHeaderView, const char*)) {
  if (!arch.gguf_arch.empty()) {
    if (std::optional<T> v =
            get(ctx, absl::StrCat(arch.gguf_arch, ".", suffix).c_str());
        v.has_value()) {
      return v;
    }
  }
  if (!arch.hf_model_type.empty() && arch.hf_model_type != arch.gguf_arch) {
    return get(ctx, absl::StrCat(arch.hf_model_type, ".", suffix).c_str());
  }
  return std::nullopt;
}

std::optional<std::string> GetArchString(GgufHeaderView ctx,
                                         const InferredArch& arch,
                                         absl::string_view suffix) {
  return GetArchValue<std::string>(ctx, arch, suffix, &GetKvString);
}

std::optional<bool> GetArchBool(GgufHeaderView ctx, const InferredArch& arch,
                                absl::string_view suffix) {
  return GetArchValue<bool>(ctx, arch, suffix, &GetKvBool);
}

std::optional<int64_t> GetArchInt(GgufHeaderView ctx, const InferredArch& arch,
                                  absl::string_view suffix) {
  return GetArchValue<int64_t>(ctx, arch, suffix, &GetKvInt);
}

std::optional<double> GetArchFloat(GgufHeaderView ctx, const InferredArch& arch,
                                   absl::string_view suffix) {
  return GetArchValue<double>(ctx, arch, suffix, &GetKvFloat);
}

int InferNumLayersFromTensors(GgufHeaderView h) {
  int max_idx = -1;
  auto scan_name = [&](absl::string_view name) {
    for (absl::string_view prefix :
         {"blk.", "model.layers.", "language_model.model.layers."}) {
      if (absl::StartsWith(name, prefix)) {
        const absl::string_view rest = name.substr(prefix.size());
        const size_t dot = rest.find('.');
        int idx = -1;
        if (dot != absl::string_view::npos &&
            absl::SimpleAtoi(rest.substr(0, dot), &idx) && idx > max_idx) {
          max_idx = idx;
        }
      }
    }
  };
  if (h.fast != nullptr) {
    for (const FastGgufHeader::TensorEntry& t : h.fast->tensors()) {
      scan_name(t.name);
    }
    for (const FastGgufHeader& shard : h.extra_fast) {
      for (const FastGgufHeader::TensorEntry& t : shard.tensors()) {
        scan_name(t.name);
      }
    }
    return max_idx + 1;
  }
  const size_t n_tensors = static_cast<size_t>(gguf_get_n_tensors(h.ctx));
  for (size_t i = 0; i < n_tensors; ++i) {
    scan_name(gguf_get_tensor_name(h.ctx, static_cast<int64_t>(i)));
  }
  return max_idx + 1;
}

// Fallback special-token heuristic used when `tokenizer.ggml.token_type` is
// absent. Matches both symmetric `<|...|>` chat control tokens and Gemma 4's
// asymmetric `<|turn>` / `<turn|>` turn delimiters.
bool LooksLikeSpecialToken(absl::string_view tok) {
  return (absl::StartsWith(tok, "<|") && absl::EndsWith(tok, ">")) ||
         (absl::StartsWith(tok, "<") && absl::EndsWith(tok, "|>")) ||
         tok == "<s>" || tok == "</s>" || tok == "<unk>" || tok == "<pad>" ||
         tok == "<bos>" || tok == "<eos>" || tok == "<mask>" ||
         tok == "<start_of_turn>" || tok == "<end_of_turn>";
}

absl::Status MissingMetadataError(absl::string_view gguf_path,
                                  const InferredArch& arch,
                                  absl::string_view field) {
  return absl::InvalidArgumentError(absl::StrCat(
      "GGUF file ", gguf_path, " (architecture '", arch.hf_model_type,
      "') is missing required metadata for ", field));
}

// Returns whether `s` is well-formed UTF-8 (RFC 3629: no overlong forms,
// surrogates, or code points above U+10FFFF), i.e. the strings that
// `nlohmann::json::dump()` accepts.
bool IsValidUtf8(absl::string_view s) {
  const auto byte = [s](size_t i) { return static_cast<unsigned char>(s[i]); };
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = byte(i);
    if (c < 0x80) {
      ++i;
      continue;
    }
    size_t len = 0;
    unsigned char lo = 0x80;
    unsigned char hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
      len = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
      len = 3;
      if (c == 0xE0) lo = 0xA0;
      if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
      len = 4;
      if (c == 0xF0) lo = 0x90;
      if (c == 0xF4) hi = 0x8F;
    } else {
      return false;
    }
    if (s.size() - i < len || byte(i + 1) < lo || byte(i + 1) > hi) {
      return false;
    }
    for (size_t k = 2; k < len; ++k) {
      if ((byte(i + k) & 0xC0) != 0x80) return false;
    }
    i += len;
  }
  return true;
}

// Appends `s` to `out` as a JSON string literal, escaped byte-for-byte like
// `nlohmann::json::dump()` (default `ensure_ascii = false`): `"` and `\`, the
// short escapes `\b \t \n \f \r`, and `\u00xx` for the remaining control
// characters; all other bytes (including UTF-8 sequences) are copied verbatim.
void AppendJsonString(absl::string_view s, std::string& out) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.push_back('"');
  size_t run_start = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    out.append(s, run_start, i - run_start);
    run_start = i + 1;
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\t':
        out.append("\\t");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\r':
        out.append("\\r");
        break;
      default: {
        const char esc[] = {'\\', 'u', '0', '0', kHex[c >> 4], kHex[c & 0xF]};
        out.append(esc, sizeof(esc));
        break;
      }
    }
  }
  out.append(s, run_start, s.size() - run_start);
  out.push_back('"');
}

// Splices the pre-serialized BPE `vocab_body` (`"tok":id,...`) and
// `merges_body` (`"a b",...`) into the `"vocab":{}` and `"merges":[]`
// placeholders of the dumped tokenizer `skeleton`. Neither placeholder can
// occur inside a serialized JSON string because `"` is always escaped there.
absl::StatusOr<std::string> SpliceVocabAndMerges(
    absl::string_view skeleton, absl::string_view vocab_body,
    absl::string_view merges_body) {
  constexpr absl::string_view kVocab = "\"vocab\":{}";
  constexpr absl::string_view kMerges = "\"merges\":[]";
  const size_t vocab_pos = skeleton.find(kVocab);
  const size_t merges_pos = skeleton.find(kMerges);
  if (vocab_pos == absl::string_view::npos ||
      merges_pos == absl::string_view::npos) {
    return absl::InternalError(
        "Tokenizer JSON skeleton is missing the vocab/merges placeholders");
  }
  // Insertion points sit just before the closing `}` / `]`.
  struct Insertion {
    size_t pos;
    absl::string_view body;
  };
  Insertion first = {.pos = vocab_pos + kVocab.size() - 1, .body = vocab_body};
  Insertion second = {.pos = merges_pos + kMerges.size() - 1,
                      .body = merges_body};
  if (second.pos < first.pos) std::swap(first, second);
  std::string out;
  absl::StrAppend(&out, skeleton.substr(0, first.pos), first.body,
                  skeleton.substr(first.pos, second.pos - first.pos),
                  second.body, skeleton.substr(second.pos));
  return out;
}

class GgufHeaderMetadataReader final : public GgufMetadataReader {
 public:
  GgufHeaderMetadataReader(GgufHeaderView ctx, const InferredArch& arch,
                           absl::string_view gguf_path)
      : ctx_(ctx), arch_(arch), gguf_path_(gguf_path) {}

  absl::string_view gguf_path() const override { return gguf_path_; }
  absl::string_view gguf_arch() const override { return arch_.gguf_arch; }
  absl::string_view hf_model_type() const override {
    return arch_.hf_model_type;
  }

  std::optional<int64_t> GetArchInt(absl::string_view suffix) const override {
    return common::GetArchInt(ctx_, arch_, suffix);
  }
  std::optional<double> GetArchFloat(absl::string_view suffix) const override {
    return common::GetArchFloat(ctx_, arch_, suffix);
  }
  std::optional<bool> GetArchBool(absl::string_view suffix) const override {
    return common::GetArchBool(ctx_, arch_, suffix);
  }
  std::optional<std::string> GetArchString(
      absl::string_view suffix) const override {
    return common::GetArchString(ctx_, arch_, suffix);
  }

  std::optional<std::vector<int64_t>> GetArchIntArray(
      absl::string_view suffix) const override {
    const int64_t key_id = common::FindArchKey(ctx_, arch_, suffix);
    const std::optional<size_t> len = common::GetArrayLen(ctx_, key_id);
    if (!len.has_value()) return std::nullopt;
    // Reject non-integer arrays (even empty ones) before reserving `*len`
    // elements.
    const std::optional<gguf_type> elem_type =
        common::GetArrayElementType(ctx_, key_id);
    if (!elem_type.has_value() || !common::IsGgufIntegerType(*elem_type)) {
      return std::nullopt;
    }
    std::vector<int64_t> out;
    out.reserve(*len);
    for (size_t i = 0; i < *len; ++i) {
      const std::optional<int64_t> v =
          common::ReadArrayIntElement(ctx_, key_id, i);
      if (!v.has_value()) return std::nullopt;
      out.push_back(*v);
    }
    return out;
  }
  std::optional<std::vector<bool>> GetArchBoolArray(
      absl::string_view suffix) const override {
    const int64_t key_id = common::FindArchKey(ctx_, arch_, suffix);
    const std::optional<size_t> len = common::GetArrayLen(ctx_, key_id);
    if (!len.has_value()) return std::nullopt;
    // Accept bool and integer arrays, matching `ReadArrayBoolElement`.
    const std::optional<gguf_type> elem_type =
        common::GetArrayElementType(ctx_, key_id);
    if (!elem_type.has_value() || (*elem_type != GGUF_TYPE_BOOL &&
                                   !common::IsGgufIntegerType(*elem_type))) {
      return std::nullopt;
    }
    std::vector<bool> out;
    out.reserve(*len);
    for (size_t i = 0; i < *len; ++i) {
      const std::optional<bool> v =
          common::ReadArrayBoolElement(ctx_, key_id, i);
      if (!v.has_value()) return std::nullopt;
      out.push_back(*v);
    }
    return out;
  }

  const int64_t* FindTensorNe(const char* name) const override {
    return common::FindTensorNe(ctx_, name);
  }

  absl::Status MissingMetadataError(absl::string_view field) const override {
    return common::MissingMetadataError(gguf_path_, arch_, field);
  }

 private:
  GgufHeaderView ctx_;
  const InferredArch& arch_;
  absl::string_view gguf_path_;
};

}  // namespace

GgufArchRegistry& GgufArchRegistry::Instance() {
  static GgufArchRegistry* const instance = new GgufArchRegistry();
  return *instance;
}

void GgufArchRegistry::Register(GgufArchHandler handler) {
  if (handler.hf_model_type.empty()) return;
  auto shared = std::make_shared<const GgufArchHandler>(std::move(handler));
  GgufArchRegistryState& state = ArchRegistryState();
  absl::MutexLock lock(state.mu);
  if (auto prev_it = state.by_model_type.find(shared->hf_model_type);
      prev_it != state.by_model_type.end()) {
    const std::shared_ptr<const GgufArchHandler> prev = prev_it->second;
    for (auto alias_it = state.by_alias.begin();
         alias_it != state.by_alias.end();) {
      if (alias_it->second == prev) {
        state.by_alias.erase(alias_it++);
      } else {
        ++alias_it;
      }
    }
  }
  state.by_model_type[shared->hf_model_type] = shared;
  state.by_alias[shared->hf_model_type] = shared;
  for (const std::string& alias : shared->arch_aliases) {
    if (!alias.empty()) state.by_alias[alias] = shared;
  }
}

void GgufArchRegistry::Unregister(absl::string_view hf_model_type) {
  GgufArchRegistryState& state = ArchRegistryState();
  absl::MutexLock lock(state.mu);
  auto it = state.by_model_type.find(hf_model_type);
  if (it == state.by_model_type.end()) return;
  const std::shared_ptr<const GgufArchHandler> target = it->second;
  state.by_model_type.erase(it);
  for (auto alias_it = state.by_alias.begin();
       alias_it != state.by_alias.end();) {
    if (alias_it->second == target) {
      state.by_alias.erase(alias_it++);
    } else {
      ++alias_it;
    }
  }
}

bool IsGgufFile(absl::string_view path) {
  return absl::EndsWithIgnoreCase(path, ".gguf");
}

std::string ResolveGgufFile(absl::string_view model_path,
                            absl::string_view gguf_path) {
  if (!gguf_path.empty()) return std::string(gguf_path);
  if (IsGgufFile(model_path)) return std::string(model_path);
  return "";
}

absl::StatusOr<std::string> SynthesizeHfConfigJsonFromGguf(
    absl::string_view gguf_path) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const ScopedGgufHeader header,
      ScopedGgufHeader::OpenFast(gguf_path, /*load_split_shards=*/true));
  const GgufHeaderView ctx = header.view();

  for (const char* raw_key :
       {"general.config_json", "huggingface.config_json"}) {
    if (auto raw = GetKvString(ctx, raw_key);
        raw.has_value() && !raw->empty()) {
      return *std::move(raw);
    }
  }

  const InferredArch arch = DetectArchitecture(ctx);
  if (arch.hf_model_type.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "GGUF file is missing required 'general.architecture' metadata: ",
        gguf_path));
  }

  // Only synthesize configs for decoder architectures with a verified Tensor
  // API implementation (`models/<family>`) or a registered custom handler.
  // Reject all other GGUF architectures up front instead of emitting a generic
  // catch-all config.
  const std::shared_ptr<const GgufArchHandler> custom_handler =
      FindCustomArchByModelType(arch.hf_model_type);
  if (custom_handler == nullptr && arch.hf_model_type != "qwen3_5" &&
      arch.hf_model_type != "lfm2" && arch.hf_model_type != "lfm2_moe" &&
      arch.hf_model_type != "qwen3" && arch.hf_model_type != "gemma4") {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported GGUF architecture '", arch.hf_model_type,
                     "' in ", gguf_path,
                     "; supported built-in Tensor API GGUF architectures: "
                     "[gemma4, lfm2, lfm2_moe, qwen3, qwen3_5]"));
  }

  int num_hidden_layers =
      static_cast<int>(GetArchInt(ctx, arch, "block_count").value_or(0));
  if (num_hidden_layers <= 0) {
    num_hidden_layers = InferNumLayersFromTensors(ctx);
  }
  if (num_hidden_layers <= 0) {
    return MissingMetadataError(gguf_path, arch, "block_count");
  }

  int hidden_size =
      static_cast<int>(GetArchInt(ctx, arch, "embedding_length").value_or(0));
  int vocab_size =
      static_cast<int>(GetArchInt(ctx, arch, "vocab_size").value_or(0));
  for (const char* emb_name : {"token_embd.weight", "model.embed_tokens.weight",
                               "language_model.model.embed_tokens.weight"}) {
    if (const int64_t* ne = FindTensorNe(ctx, emb_name); ne != nullptr) {
      if (hidden_size <= 0 && ne[0] > 0) {
        hidden_size = static_cast<int>(ne[0]);
      }
      if (vocab_size <= 0 && ne[1] > 1) {
        vocab_size = static_cast<int>(ne[1]);
      }
      break;
    }
  }
  if (vocab_size <= 0) {
    const int64_t tok_id = FindKey(ctx, "tokenizer.ggml.tokens");
    if (const auto tok_n = GetArrayLen(ctx, tok_id);
        tok_n.has_value() &&
        *tok_n <= static_cast<size_t>(std::numeric_limits<int>::max())) {
      vocab_size = static_cast<int>(*tok_n);
    }
  }
  if (hidden_size <= 0) {
    return MissingMetadataError(gguf_path, arch, "embedding_length");
  }
  if (vocab_size <= 0) {
    return MissingMetadataError(gguf_path, arch, "vocab_size");
  }

  int intermediate_size = static_cast<int>(
      GetArchInt(ctx, arch, "feed_forward_length").value_or(0));
  if (intermediate_size <= 0) {
    for (int l = 0; l < num_hidden_layers; ++l) {
      if (const int64_t* ne = FindTensorNe(
              ctx, absl::StrCat("blk.", l, ".ffn_gate.weight").c_str());
          ne != nullptr && ne[1] > 1) {
        intermediate_size = static_cast<int>(ne[1]);
        break;
      }
      if (const int64_t* ne = FindTensorNe(
              ctx, absl::StrCat("blk.", l, ".ffn_up.weight").c_str());
          ne != nullptr && ne[1] > 1) {
        intermediate_size = static_cast<int>(ne[1]);
        break;
      }
    }
  }
  if (intermediate_size <= 0) {
    const bool allow_missing_ff_for_moe =
        custom_handler != nullptr &&
        custom_handler->allow_missing_feed_forward_length_for_moe &&
        (GetArchInt(ctx, arch, "expert_count").value_or(0) > 0 ||
         FindTensorNe(ctx, "blk.0.ffn_gate_exps.weight") != nullptr ||
         FindTensorNe(ctx, "blk.0.ffn_gate_up_exps.weight") != nullptr);
    if (!allow_missing_ff_for_moe) {
      return MissingMetadataError(gguf_path, arch, "feed_forward_length");
    }
  }

  const bool has_output_weight =
      FindTensorNe(ctx, "output.weight") != nullptr ||
      FindTensorNe(ctx, "lm_head.weight") != nullptr;
  const bool tie_word_embeddings =
      GetKvBool(ctx,
                absl::StrCat(arch.gguf_arch, ".tie_word_embeddings").c_str())
          .value_or(!has_output_weight);

  int head_dim = static_cast<int>(
      GetArchInt(ctx, arch, "attention.key_length").value_or(0));
  int num_attention_heads = static_cast<int>(
      GetArchInt(ctx, arch, "attention.head_count").value_or(0));
  int num_key_value_heads = static_cast<int>(
      GetArchInt(ctx, arch, "attention.head_count_kv").value_or(0));
  const bool require_explicit_head_dim =
      arch.hf_model_type == "qwen3_5" ||
      (custom_handler != nullptr && custom_handler->require_explicit_head_dim);
  bool attn_output_gate =
      arch.hf_model_type == "qwen3_5" ||
      (custom_handler != nullptr && custom_handler->default_attn_output_gate);

  for (int l = 0; l < num_hidden_layers; ++l) {
    const int64_t* q_ne =
        FindTensorNe(ctx, absl::StrCat("blk.", l, ".attn_q.weight").c_str());
    if (q_ne == nullptr) continue;
    const int64_t* q_norm_ne = FindTensorNe(
        ctx, absl::StrCat("blk.", l, ".attn_q_norm.weight").c_str());
    const int64_t* k_ne =
        FindTensorNe(ctx, absl::StrCat("blk.", l, ".attn_k.weight").c_str());
    const int64_t* out_ne = FindTensorNe(
        ctx, absl::StrCat("blk.", l, ".attn_output.weight").c_str());
    if (head_dim <= 0 && q_norm_ne != nullptr && q_norm_ne[0] > 0) {
      head_dim = static_cast<int>(q_norm_ne[0]);
    }
    if (out_ne != nullptr && out_ne[0] > 0) {
      if (num_attention_heads <= 0 && head_dim > 0) {
        num_attention_heads = static_cast<int>(out_ne[0]) / head_dim;
      } else if (head_dim <= 0 && num_attention_heads > 0) {
        head_dim = static_cast<int>(out_ne[0]) / num_attention_heads;
      }
      if (q_ne[1] > 1) {
        attn_output_gate = (q_ne[1] == 2 * out_ne[0]);
      }
    }
    if (!require_explicit_head_dim && head_dim <= 0 &&
        num_attention_heads > 0 && hidden_size % num_attention_heads == 0) {
      head_dim = hidden_size / num_attention_heads;
    }
    if (num_key_value_heads <= 0 && k_ne != nullptr && k_ne[1] > 1 &&
        head_dim > 0) {
      num_key_value_heads = static_cast<int>(k_ne[1]) / head_dim;
    }
    break;
  }
  if (!require_explicit_head_dim && head_dim <= 0 && num_attention_heads > 0 &&
      hidden_size % num_attention_heads == 0) {
    head_dim = hidden_size / num_attention_heads;
  }
  if (num_attention_heads <= 0) {
    return MissingMetadataError(gguf_path, arch, "attention.head_count");
  }
  if (num_key_value_heads <= 0) {
    return MissingMetadataError(gguf_path, arch, "attention.head_count_kv");
  }
  if (head_dim <= 0) {
    return MissingMetadataError(gguf_path, arch, "attention.key_length");
  }

  const int max_position_embeddings =
      static_cast<int>(GetArchInt(ctx, arch, "context_length").value_or(0));
  std::vector<int> eos_ids;
  AppendKvIntIds(ctx, "tokenizer.ggml.eos_token_id", &eos_ids);

  nlohmann::json config = nlohmann::json::object();
  config["model_type"] = arch.hf_model_type;
  config["vocab_size"] = vocab_size;
  config["hidden_size"] = hidden_size;
  config["intermediate_size"] = intermediate_size;
  config["num_hidden_layers"] = num_hidden_layers;
  config["num_attention_heads"] = num_attention_heads;
  config["num_key_value_heads"] = num_key_value_heads;
  config["tie_word_embeddings"] = tie_word_embeddings;
  if (max_position_embeddings > 0) {
    config["max_position_embeddings"] = max_position_embeddings;
  }
  if (const auto bos_id = GetKvInt(ctx, "tokenizer.ggml.bos_token_id");
      bos_id.has_value() && *bos_id >= 0 &&
      *bos_id <= std::numeric_limits<int>::max()) {
    config["bos_token_id"] = static_cast<int>(*bos_id);
  }
  if (eos_ids.size() == 1) {
    config["eos_token_id"] = eos_ids[0];
  } else if (eos_ids.size() > 1) {
    config["eos_token_id"] = eos_ids;
  }

  if (custom_handler != nullptr && custom_handler->synthesize_config_json) {
    const GgufHeaderMetadataReader reader(ctx, arch, gguf_path);
    const GgufCommonConfig common_cfg{
        .num_hidden_layers = num_hidden_layers,
        .hidden_size = hidden_size,
        .head_dim = head_dim,
        .attn_output_gate = attn_output_gate,
        .base_config_json = config.dump(),
    };
    return custom_handler->synthesize_config_json(reader, common_cfg);
  }

  if (arch.hf_model_type == "qwen3_5") {
    int conv_kernel =
        static_cast<int>(GetArchInt(ctx, arch, "ssm.conv_kernel").value_or(0));
    int num_v_heads = static_cast<int>(
        GetArchInt(ctx, arch, "ssm.time_step_rank").value_or(0));
    int inner_size =
        static_cast<int>(GetArchInt(ctx, arch, "ssm.inner_size").value_or(0));
    int k_head_dim =
        static_cast<int>(GetArchInt(ctx, arch, "ssm.state_size").value_or(0));
    int num_k_heads =
        static_cast<int>(GetArchInt(ctx, arch, "ssm.group_count").value_or(0));
    for (int l = 0; l < num_hidden_layers; ++l) {
      const int64_t* conv_ne = FindTensorNe(
          ctx, absl::StrCat("blk.", l, ".ssm_conv1d.weight").c_str());
      const int64_t* a_ne =
          FindTensorNe(ctx, absl::StrCat("blk.", l, ".ssm_a").c_str());
      const int64_t* out_ne =
          FindTensorNe(ctx, absl::StrCat("blk.", l, ".ssm_out.weight").c_str());
      if (conv_ne == nullptr && a_ne == nullptr) continue;
      if (conv_kernel <= 0 && conv_ne != nullptr && conv_ne[0] > 0) {
        conv_kernel = static_cast<int>(conv_ne[0]);
      }
      if (num_v_heads <= 0 && a_ne != nullptr && a_ne[0] > 0) {
        num_v_heads = static_cast<int>(a_ne[0]);
      }
      if (inner_size <= 0 && out_ne != nullptr && out_ne[0] > 0) {
        inner_size = static_cast<int>(out_ne[0]);
      }
      if (conv_ne != nullptr && conv_ne[1] > inner_size && inner_size > 0) {
        const int two_k_dim = static_cast<int>(conv_ne[1]) - inner_size;
        if (num_k_heads <= 0 && k_head_dim > 0 &&
            two_k_dim % (2 * k_head_dim) == 0) {
          num_k_heads = two_k_dim / (2 * k_head_dim);
        } else if (k_head_dim <= 0 && num_k_heads > 0 &&
                   two_k_dim % (2 * num_k_heads) == 0) {
          k_head_dim = two_k_dim / (2 * num_k_heads);
        }
      }
      break;
    }
    if (conv_kernel <= 0) {
      return MissingMetadataError(gguf_path, arch, "ssm.conv_kernel");
    }
    if (num_v_heads <= 0) {
      return MissingMetadataError(gguf_path, arch, "ssm.time_step_rank");
    }
    if (inner_size <= 0 || inner_size % num_v_heads != 0) {
      return MissingMetadataError(gguf_path, arch, "ssm.inner_size");
    }
    if (k_head_dim <= 0) {
      return MissingMetadataError(gguf_path, arch, "ssm.state_size");
    }
    if (num_k_heads <= 0) {
      return MissingMetadataError(gguf_path, arch, "ssm.group_count");
    }
    const int v_head_dim = inner_size / num_v_heads;

    const std::optional<int64_t> interval_opt =
        GetArchInt(ctx, arch, "full_attention_interval");
    std::vector<std::string> layer_types;
    layer_types.reserve(num_hidden_layers);
    for (int l = 0; l < num_hidden_layers; ++l) {
      if (FindTensorNe(ctx,
                       absl::StrCat("blk.", l, ".attn_q.weight").c_str()) !=
          nullptr) {
        layer_types.push_back("full_attention");
      } else if (FindTensorNe(ctx, absl::StrCat("blk.", l, ".ssm_a").c_str()) !=
                     nullptr ||
                 FindTensorNe(
                     ctx,
                     absl::StrCat("blk.", l, ".ssm_conv1d.weight").c_str()) !=
                     nullptr ||
                 FindTensorNe(
                     ctx,
                     absl::StrCat("blk.", l, ".attn_qkv.weight").c_str()) !=
                     nullptr) {
        layer_types.push_back("linear_attention");
      } else if (interval_opt.has_value() && *interval_opt > 0) {
        layer_types.push_back((l + 1) % static_cast<int>(*interval_opt) == 0
                                  ? "full_attention"
                                  : "linear_attention");
      } else {
        return MissingMetadataError(gguf_path, arch, "full_attention_interval");
      }
    }

    config["head_dim"] = head_dim;
    config["attn_output_gate"] = attn_output_gate;
    config["linear_num_key_heads"] = num_k_heads;
    config["linear_num_value_heads"] = num_v_heads;
    config["linear_key_head_dim"] = k_head_dim;
    config["linear_value_head_dim"] = v_head_dim;
    config["linear_conv_kernel_dim"] = conv_kernel;
    config["layer_types"] = std::move(layer_types);
    if (interval_opt.has_value() && *interval_opt > 0) {
      config["full_attention_interval"] = static_cast<int>(*interval_opt);
    }
    if (const auto eps =
            GetArchFloat(ctx, arch, "attention.layer_norm_rms_epsilon");
        eps.has_value()) {
      config["rms_norm_eps"] = *eps;
    }
    if (const auto theta = GetArchFloat(ctx, arch, "rope.freq_base");
        theta.has_value()) {
      config["rope_theta"] = *theta;
    }
    if (const auto rope_dim = GetArchInt(ctx, arch, "rope.dimension_count");
        rope_dim.has_value() && *rope_dim > 0) {
      config["partial_rotary_factor"] =
          static_cast<double>(*rope_dim) / head_dim;
    }
    return config.dump();
  }

  if (arch.hf_model_type == "lfm2" || arch.hf_model_type == "lfm2_moe") {
    const bool is_moe = (arch.hf_model_type == "lfm2_moe");
    int conv_l_cache =
        static_cast<int>(GetArchInt(ctx, arch, "ssm.conv_kernel").value_or(0));
    bool conv_bias = false;
    for (int l = 0; l < num_hidden_layers; ++l) {
      if (const int64_t* conv_ne = FindTensorNe(
              ctx, absl::StrCat("blk.", l, ".shortconv.conv.weight").c_str());
          conv_ne != nullptr && conv_ne[0] > 1) {
        if (conv_l_cache <= 0) conv_l_cache = static_cast<int>(conv_ne[0]);
        conv_bias =
            FindTensorNe(
                ctx, absl::StrCat("blk.", l, ".shortconv.conv.bias").c_str()) !=
            nullptr;
        break;
      }
    }

    std::vector<int> full_attn_idxs;
    AppendKvIntIds(ctx, absl::StrCat(arch.gguf_arch, ".full_attn_idxs").c_str(),
                   &full_attn_idxs);
    const absl::flat_hash_set<int> full_attn_set(full_attn_idxs.begin(),
                                                 full_attn_idxs.end());
    const bool has_full_attn_kv =
        FindKey(ctx, absl::StrCat(arch.gguf_arch, ".full_attn_idxs").c_str()) >=
        0;

    std::vector<std::string> layer_types;
    layer_types.reserve(num_hidden_layers);
    bool has_conv_layer = false;
    for (int l = 0; l < num_hidden_layers; ++l) {
      if (FindTensorNe(ctx,
                       absl::StrCat("blk.", l, ".attn_q.weight").c_str()) !=
          nullptr) {
        layer_types.push_back("full_attention");
      } else if (FindTensorNe(ctx,
                              absl::StrCat("blk.", l, ".shortconv.conv.weight")
                                  .c_str()) != nullptr ||
                 FindTensorNe(
                     ctx, absl::StrCat("blk.", l, ".shortconv.in_proj.weight")
                              .c_str()) != nullptr) {
        layer_types.push_back("conv");
        has_conv_layer = true;
      } else if (has_full_attn_kv) {
        if (full_attn_set.contains(l)) {
          layer_types.push_back("full_attention");
        } else {
          layer_types.push_back("conv");
          has_conv_layer = true;
        }
      } else {
        return MissingMetadataError(gguf_path, arch,
                                    "per-layer operator tensors");
      }
    }
    if (has_conv_layer && conv_l_cache <= 1) {
      return MissingMetadataError(gguf_path, arch, "ssm.conv_kernel");
    }

    if (is_moe) {
      int num_dense_layers = static_cast<int>(
          GetArchInt(ctx, arch, "leading_dense_block_count").value_or(-1));
      int moe_inter = static_cast<int>(
          GetArchInt(ctx, arch, "expert_feed_forward_length").value_or(0));
      int num_experts =
          static_cast<int>(GetArchInt(ctx, arch, "expert_count").value_or(0));
      int num_experts_per_tok = static_cast<int>(
          GetArchInt(ctx, arch, "expert_used_count").value_or(0));
      bool has_exp_bias = false;
      for (int l = 0; l < num_hidden_layers; ++l) {
        if (const int64_t* exps_ne = FindTensorNe(
                ctx, absl::StrCat("blk.", l, ".ffn_gate_exps.weight").c_str());
            exps_ne != nullptr) {
          if (num_dense_layers < 0) num_dense_layers = l;
          if (moe_inter <= 0 && exps_ne[1] > 1) {
            moe_inter = static_cast<int>(exps_ne[1]);
          }
          if (num_experts <= 0 && exps_ne[2] > 1) {
            num_experts = static_cast<int>(exps_ne[2]);
          }
          if (FindTensorNe(
                  ctx, absl::StrCat("blk.", l, ".exp_probs_b.bias").c_str()) !=
              nullptr) {
            has_exp_bias = true;
          }
          break;
        }
      }
      if (num_dense_layers < 0) {
        return MissingMetadataError(gguf_path, arch,
                                    "leading_dense_block_count");
      }
      if (moe_inter <= 0) {
        return MissingMetadataError(gguf_path, arch,
                                    "expert_feed_forward_length");
      }
      if (num_experts <= 0) {
        return MissingMetadataError(gguf_path, arch, "expert_count");
      }
      if (num_experts_per_tok <= 0) {
        return MissingMetadataError(gguf_path, arch, "expert_used_count");
      }
      const bool use_expert_bias =
          GetKvBool(ctx,
                    absl::StrCat(arch.gguf_arch, ".use_expert_bias").c_str())
              .value_or(has_exp_bias);
      config["num_dense_layers"] = num_dense_layers;
      config["moe_intermediate_size"] = moe_inter;
      config["num_experts"] = num_experts;
      config["num_experts_per_tok"] = num_experts_per_tok;
      config["use_expert_bias"] = use_expert_bias;
      if (const auto norm_topk = GetKvBool(
              ctx,
              absl::StrCat(arch.gguf_arch, ".expert_weights_norm").c_str());
          norm_topk.has_value()) {
        config["norm_topk_prob"] = *norm_topk;
      } else if (const auto norm_topk_alt = GetKvBool(
                     ctx,
                     absl::StrCat(arch.gguf_arch, ".norm_topk_prob").c_str());
                 norm_topk_alt.has_value()) {
        config["norm_topk_prob"] = *norm_topk_alt;
      }
      if (const auto routed_scale =
              GetArchFloat(ctx, arch, "expert_weights_scale");
          routed_scale.has_value()) {
        config["routed_scaling_factor"] = *routed_scale;
      }
    }

    // In GGUF checkpoints, `<arch>.feed_forward_length` and `ffn_gate.weight`
    // store the already-adjusted SwiGLU dimension (`FfnDim()`), so disable HF's
    // `2/3` `block_auto_adjust_ff_dim` rescaling in the synthesized JSON.
    config["block_auto_adjust_ff_dim"] = false;
    config["tie_embedding"] = tie_word_embeddings;
    if (conv_l_cache > 1) {
      config["conv_L_cache"] = conv_l_cache;
    }
    config["conv_bias"] = conv_bias;
    config["layer_types"] = std::move(layer_types);
    if (const auto eps =
            GetArchFloat(ctx, arch, "attention.layer_norm_rms_epsilon");
        eps.has_value()) {
      config["norm_eps"] = *eps;
    }
    if (const auto theta = GetArchFloat(ctx, arch, "rope.freq_base");
        theta.has_value()) {
      config["rope_theta"] = *theta;
    }
    return config.dump();
  }

  // `qwen3` GQA text decoder architecture.
  if (arch.hf_model_type == "gemma4") {
    int global_head_dim = head_dim;
    int swa_head_dim = static_cast<int>(
        GetArchInt(ctx, arch, "attention.key_length_swa").value_or(0));
    for (int l = 0; l < num_hidden_layers; ++l) {
      const int64_t* q_norm_ne = FindTensorNe(
          ctx, absl::StrCat("blk.", l, ".attn_q_norm.weight").c_str());
      const int64_t* out_ne = FindTensorNe(
          ctx, absl::StrCat("blk.", l, ".attn_output.weight").c_str());
      int layer_hd = 0;
      if (q_norm_ne != nullptr && q_norm_ne[0] > 0) {
        layer_hd = static_cast<int>(q_norm_ne[0]);
      } else if (out_ne != nullptr && out_ne[0] > 0 &&
                 num_attention_heads > 0) {
        layer_hd = static_cast<int>(out_ne[0]) / num_attention_heads;
      }
      if (layer_hd > 0) {
        if (swa_head_dim <= 0) swa_head_dim = layer_hd;
        swa_head_dim = std::min(swa_head_dim, layer_hd);
        global_head_dim = std::max(global_head_dim, layer_hd);
      }
    }
    if (swa_head_dim <= 0) swa_head_dim = global_head_dim;

    std::vector<std::string> layer_types;
    layer_types.reserve(num_hidden_layers);
    const int64_t swp_id =
        FindKey(ctx, "gemma4.attention.sliding_window_pattern");
    const std::optional<size_t> swp_n = GetArrayLen(ctx, swp_id);
    if (swp_n.has_value() && *swp_n == static_cast<size_t>(num_hidden_layers)) {
      for (int l = 0; l < num_hidden_layers; ++l) {
        const bool is_swa = ReadArrayBoolElement(ctx, swp_id, l).value_or(true);
        layer_types.push_back(is_swa ? "sliding_attention" : "full_attention");
      }
    } else {
      for (int l = 0; l < num_hidden_layers; ++l) {
        const int64_t* q_norm_ne = FindTensorNe(
            ctx, absl::StrCat("blk.", l, ".attn_q_norm.weight").c_str());
        const int64_t* out_ne = FindTensorNe(
            ctx, absl::StrCat("blk.", l, ".attn_output.weight").c_str());
        int layer_hd = 0;
        if (q_norm_ne != nullptr && q_norm_ne[0] > 0) {
          layer_hd = static_cast<int>(q_norm_ne[0]);
        } else if (out_ne != nullptr && out_ne[0] > 0 &&
                   num_attention_heads > 0) {
          layer_hd = static_cast<int>(out_ne[0]) / num_attention_heads;
        }
        if (global_head_dim > swa_head_dim && layer_hd == global_head_dim) {
          layer_types.push_back("full_attention");
        } else {
          layer_types.push_back("sliding_attention");
        }
      }
    }

    int swa_kv_heads = num_key_value_heads;
    int global_kv_heads = 0;
    const int64_t kv_arr_id = FindKey(ctx, "gemma4.attention.head_count_kv");
    const std::optional<size_t> kv_arr_n = GetArrayLen(ctx, kv_arr_id);
    const bool has_kv_arr = kv_arr_n.has_value() &&
                            *kv_arr_n == static_cast<size_t>(num_hidden_layers);
    for (int l = 0; l < num_hidden_layers; ++l) {
      const bool is_full = (layer_types[l] == "full_attention");
      int l_kv = 0;
      if (has_kv_arr) {
        l_kv = static_cast<int>(
            ReadArrayIntElement(ctx, kv_arr_id, l).value_or(0));
      }
      if (l_kv <= 0) {
        if (const int64_t* k_ne = FindTensorNe(
                ctx, absl::StrCat("blk.", l, ".attn_k.weight").c_str());
            k_ne != nullptr && k_ne[1] > 1) {
          const int hd = is_full ? global_head_dim : swa_head_dim;
          if (hd > 0) l_kv = static_cast<int>(k_ne[1]) / hd;
        }
      }
      if (l_kv > 0) {
        if (is_full && global_kv_heads <= 0) global_kv_heads = l_kv;
        if (!is_full) swa_kv_heads = l_kv;
      }
    }

    const std::optional<bool> kv_k_eq_v =
        GetKvBool(ctx, "gemma4.attention.k_eq_v");
    bool attention_k_eq_v = kv_k_eq_v.value_or(false);
    if (!kv_k_eq_v.has_value()) {
      for (int l = 0; l < num_hidden_layers; ++l) {
        if (layer_types[l] != "full_attention") continue;
        if (FindTensorNe(ctx,
                         absl::StrCat("blk.", l, ".attn_k.weight").c_str()) !=
            nullptr) {
          attention_k_eq_v =
              (FindTensorNe(
                   ctx, absl::StrCat("blk.", l, ".attn_v.weight").c_str()) ==
               nullptr);
          break;
        }
      }
    }

    int num_kv_shared_layers = static_cast<int>(
        GetArchInt(ctx, arch, "attention.shared_kv_layers").value_or(-1));
    if (num_kv_shared_layers < 0) {
      // Standard `llama.cpp` (`convert_hf_to_gguf.py`) Gemma 4 exports do not
      // emit `gemma4.attention.shared_kv_layers` in the GGUF KV header;
      // instead they omit `blk.<l>.attn_k.weight` and `blk.<l>.attn_v.weight`
      // on KV-shared layers. Derive the count from the tensor directory when
      // the metadata key is absent.
      int shared_count = 0;
      for (int l = 0; l < num_hidden_layers; ++l) {
        const bool has_attn =
            FindTensorNe(ctx,
                         absl::StrCat("blk.", l, ".attn_q.weight").c_str()) !=
                nullptr ||
            FindTensorNe(
                ctx, absl::StrCat("blk.", l, ".attn_output.weight").c_str()) !=
                nullptr;
        const bool has_k =
            FindTensorNe(ctx,
                         absl::StrCat("blk.", l, ".attn_k.weight").c_str()) !=
            nullptr;
        if (has_attn && !has_k) ++shared_count;
      }
      num_kv_shared_layers = shared_count;
    }

    bool use_double_wide_mlp =
        GetKvBool(ctx, "gemma4.use_double_wide_mlp").value_or(false);
    if (!use_double_wide_mlp && num_kv_shared_layers > 0) {
      const int last_l = num_hidden_layers - 1;
      if (const int64_t* gate_ne = FindTensorNe(
              ctx, absl::StrCat("blk.", last_l, ".ffn_gate.weight").c_str());
          gate_ne != nullptr && gate_ne[1] == 2 * intermediate_size) {
        use_double_wide_mlp = true;
      }
      const int64_t ff_id = FindKey(ctx, "gemma4.feed_forward_length");
      if (const auto ff_n = GetArrayLen(ctx, ff_id);
          ff_n.has_value() && *ff_n > 0) {
        const auto last_ff = ReadArrayIntElement(ctx, ff_id, *ff_n - 1);
        if (last_ff.has_value() && *last_ff == 2 * intermediate_size) {
          use_double_wide_mlp = true;
        }
      }
    }

    int hidden_size_per_layer_input = static_cast<int>(
        GetArchInt(ctx, arch, "embedding_length_per_layer_input").value_or(-1));
    if (hidden_size_per_layer_input < 0) {
      if (const int64_t* ple_norm_ne =
              FindTensorNe(ctx, "per_layer_proj_norm.weight");
          ple_norm_ne != nullptr && ple_norm_ne[0] > 0) {
        hidden_size_per_layer_input = static_cast<int>(ple_norm_ne[0]);
      } else if (const int64_t* ple_emb_ne =
                     FindTensorNe(ctx, "per_layer_token_embd.weight");
                 ple_emb_ne != nullptr && ple_emb_ne[0] > 0 &&
                 num_hidden_layers > 0) {
        hidden_size_per_layer_input =
            static_cast<int>(ple_emb_ne[0]) / num_hidden_layers;
      } else {
        hidden_size_per_layer_input = 0;
      }
    }
    int vocab_size_per_layer_input = vocab_size;
    if (const int64_t* ple_emb_ne =
            FindTensorNe(ctx, "per_layer_token_embd.weight");
        ple_emb_ne != nullptr && ple_emb_ne[1] > 1) {
      vocab_size_per_layer_input = static_cast<int>(ple_emb_ne[1]);
    }

    int num_experts =
        static_cast<int>(GetArchInt(ctx, arch, "expert_count").value_or(0));
    int top_k_experts = static_cast<int>(
        GetArchInt(ctx, arch, "expert_used_count").value_or(0));
    int moe_inter = static_cast<int>(
        GetArchInt(ctx, arch, "expert_feed_forward_length").value_or(0));
    if (num_experts <= 0 || moe_inter <= 0) {
      if (const int64_t* down_ne =
              FindTensorNe(ctx, "blk.0.ffn_down_exps.weight");
          down_ne != nullptr && down_ne[0] > 1 && down_ne[2] > 1) {
        if (moe_inter <= 0) moe_inter = static_cast<int>(down_ne[0]);
        if (num_experts <= 0) num_experts = static_cast<int>(down_ne[2]);
      } else if (const int64_t* gu_ne =
                     FindTensorNe(ctx, "blk.0.ffn_gate_up_exps.weight");
                 gu_ne != nullptr && gu_ne[1] > 1 && gu_ne[2] > 1) {
        if (moe_inter <= 0) moe_inter = static_cast<int>(gu_ne[1]) / 2;
        if (num_experts <= 0) num_experts = static_cast<int>(gu_ne[2]);
      }
    }
    const bool enable_moe_block = (num_experts > 0);

    AppendTurnEndEosTokenIdsFromVocab(ctx, &eos_ids);
    if (eos_ids.size() == 1) {
      config["eos_token_id"] = eos_ids[0];
    } else if (eos_ids.size() > 1) {
      config["eos_token_id"] = eos_ids;
    }

    config["head_dim"] = swa_head_dim;
    config["global_head_dim"] = global_head_dim;
    config["num_key_value_heads"] = swa_kv_heads;
    if (global_kv_heads > 0 && global_kv_heads != swa_kv_heads) {
      config["num_global_key_value_heads"] = global_kv_heads;
    } else {
      config["num_global_key_value_heads"] = nullptr;
    }
    config["attention_k_eq_v"] = attention_k_eq_v;
    config["num_kv_shared_layers"] = num_kv_shared_layers;
    config["use_double_wide_mlp"] = use_double_wide_mlp;
    config["hidden_size_per_layer_input"] = hidden_size_per_layer_input;
    config["vocab_size_per_layer_input"] = vocab_size_per_layer_input;
    config["enable_moe_block"] = enable_moe_block;
    if (enable_moe_block) {
      config["num_experts"] = num_experts;
      config["top_k_experts"] = top_k_experts;
      config["moe_intermediate_size"] = moe_inter;
      config["expert_intermediate_size"] = moe_inter;
    } else {
      config["num_experts"] = nullptr;
      config["top_k_experts"] = nullptr;
      config["expert_intermediate_size"] = nullptr;
    }
    if (const auto sw = GetArchInt(ctx, arch, "attention.sliding_window");
        sw.has_value() && *sw > 0) {
      config["sliding_window"] = static_cast<int>(*sw);
    }
    if (const auto cap = GetArchFloat(ctx, arch, "final_logit_softcapping");
        cap.has_value() && *cap > 0.0) {
      config["final_logit_softcapping"] = *cap;
    }
    if (const auto eps =
            GetArchFloat(ctx, arch, "attention.layer_norm_rms_epsilon");
        eps.has_value()) {
      config["rms_norm_eps"] = *eps;
    }
    const double full_theta =
        GetArchFloat(ctx, arch, "rope.freq_base").value_or(1000000.0);
    const double swa_theta =
        GetArchFloat(ctx, arch, "rope.freq_base_swa").value_or(10000.0);
    const int64_t rope_dim =
        GetArchInt(ctx, arch, "rope.dimension_count").value_or(0);
    const double partial_rotary_factor =
        (rope_dim > 0 && rope_dim < global_head_dim && global_head_dim > 0)
            ? (static_cast<double>(rope_dim) / global_head_dim)
            : 0.25;
    config["rope_parameters"] = {
        {"full_attention",
         {
             {"partial_rotary_factor", partial_rotary_factor},
             {"rope_theta", full_theta},
             {"rope_type", "proportional"},
         }},
        {"sliding_attention",
         {
             {"rope_theta", swa_theta},
             {"rope_type", "default"},
         }},
    };
    config["layer_types"] = std::move(layer_types);
    return config.dump();
  }

  config["head_dim"] = head_dim;
  if (const auto eps =
          GetArchFloat(ctx, arch, "attention.layer_norm_rms_epsilon");
      eps.has_value()) {
    config["rms_norm_eps"] = *eps;
  }
  if (const auto theta = GetArchFloat(ctx, arch, "rope.freq_base");
      theta.has_value()) {
    config["rope_theta"] = *theta;
  }
  return config.dump();
}

absl::StatusOr<std::string> SynthesizeHfTokenizerJsonFromGguf(
    absl::string_view gguf_path) {
  // TODO(b/577601974): Unify GGUF tokenizer metadata helpers with
  // `third_party/odml/litert/agent/runner/components/gguf_tokenizer`.
  LRT_TENSOR_ASSIGN_OR_RETURN(const ScopedGgufHeader header,
                              ScopedGgufHeader::Open(gguf_path));
  const gguf_context* ctx = header.ctx();
  const GgufHeaderView header_view = header.view();

  if (auto hf_tok = GetKvString(header_view, "tokenizer.huggingface.json");
      hf_tok.has_value() && !hf_tok->empty()) {
    return *std::move(hf_tok);
  }

  const int64_t tokens_id = gguf_find_key(ctx, "tokenizer.ggml.tokens");
  if (tokens_id < 0 || gguf_get_kv_type(ctx, tokens_id) != GGUF_TYPE_ARRAY ||
      gguf_get_arr_type(ctx, tokens_id) != GGUF_TYPE_STRING ||
      gguf_get_arr_n(ctx, tokens_id) == 0) {
    return absl::NotFoundError(absl::StrCat(
        "GGUF file ", gguf_path,
        " has no embedded tokenizer metadata (`tokenizer.huggingface.json` or "
        "`tokenizer.ggml.tokens`)"));
  }

  const std::string tok_model =
      GetKvString(header_view, "tokenizer.ggml.model").value_or("");
  if (!tok_model.empty() && tok_model != "gpt2" && tok_model != "gemma4") {
    return absl::UnimplementedError(absl::StrCat(
        "Unsupported GGUF `tokenizer.ggml.model` \"", tok_model, "\" in ",
        gguf_path,
        "; only \"gpt2\" and \"gemma4\" BPE tokenizers can be synthesized "
        "without `tokenizer.huggingface.json`"));
  }

  const size_t n_tokens = gguf_get_arr_n(ctx, tokens_id);
  const int64_t types_id = gguf_find_key(ctx, "tokenizer.ggml.token_type");
  const bool has_types = types_id >= 0 &&
                         gguf_get_kv_type(ctx, types_id) == GGUF_TYPE_ARRAY &&
                         gguf_get_arr_n(ctx, types_id) == n_tokens;

  // Read every token string and type once up front; the views stay valid for
  // the lifetime of `header`.
  std::vector<absl::string_view> tokens(n_tokens);
  std::vector<int> token_types(n_tokens, 1);
  for (size_t i = 0; i < n_tokens; ++i) {
    const char* raw_tok = gguf_get_arr_str(ctx, tokens_id, i);
    if (raw_tok != nullptr) tokens[i] = raw_tok;
    if (has_types) {
      token_types[i] = static_cast<int>(
          ReadArrayIntElement(header_view, types_id, i).value_or(1));
    }
  }

  // Reconstruct the Hugging Face `tokenizers` v1.0 JSON schema produced by
  // `PreTrainedTokenizerFast` (`Qwen2TokenizerFast` / `LlamaTokenizerFast` /
  // `GPT2TokenizerFast`) prior to `llama.cpp` `convert_hf_to_gguf.py`
  // (`HfVocab` -> `tokenizer.ggml.model = "gpt2"`):
  //   1. `added_tokens`: special (`UNKNOWN = 2`, `CONTROL = 3`) and
  //      user-defined (`USER_DEFINED = 4`) tokens with their exact GGUF IDs.
  //   2. `normalizer` & `pre_tokenizer`: selected from `tokenizer.ggml.pre`
  //      (`llama.cpp`'s pre-tokenizer identifier in `llama-vocab.cpp`):
  //        - `"qwen2"` / `"qwen35"` (and `qwen*` default): NFC normalizer +
  //          Qwen2/Llama-3 contraction/Unicode-category regex split;
  //        - `"gpt2"`: no normalizer + GPT-2 regex split;
  //        - `"inkling2"` / `"llama4"` / `"gpt-4o"` / `"o200k_base"`: no
  //          normalizer + o200k_base regex split (3-digit chunks and CamelCase
  //          splitting);
  //        - `"llama-bpe"` / `"llama3"` / `"smollm"` / default BPE: no
  //          normalizer + Llama-3/Qwen2 contraction/Unicode-category regex;
  //      followed by `ByteLevel(add_prefix_space=false, trim_offsets=false,
  //      use_regex=false)` to map UTF-8 bytes onto the GPT-2 printable table.
  //   3. `post_processor` & `decoder`: `ByteLevel` (`add_prefix_space=false`,
  //      `trim_offsets=false`) so byte-level tokens decode losslessly.
  //   4. `model`: standard GPT-2 byte-level `BPE` (`vocab` + `merges`) without
  //      subword prefixes, suffixes, or SentencePiece `byte_fallback`.
  const InferredArch arch = DetectArchitecture(header_view);
  const bool is_gemma4 = tok_model == "gemma4" ||
                         (tok_model.empty() && arch.hf_model_type == "gemma4");

  nlohmann::json added_tokens = nlohmann::json::array();
  for (size_t i = 0; i < n_tokens; ++i) {
    const absl::string_view tok = tokens[i];
    const int ttype = token_types[i];
    // GGUF token types (`gguf.TokenType`): 1 = NORMAL, 2 = UNKNOWN,
    // 3 = CONTROL, 4 = USER_DEFINED, 5 = UNUSED, 6 = BYTE.
    // For Gemma 4 SentencePiece BPE, exclude `UNKNOWN` (`ttype == 2`, e.g.
    // `<unk>`) from `added_tokens` so literal `"<unk>"` splits into subwords
    // identically to SentencePiece (`SpPiece::UNKNOWN`) and `.litertlm`.
    const bool is_added =
        ((!is_gemma4 && ttype == 2) || ttype == 3 || ttype == 4) ||
        (!has_types && LooksLikeSpecialToken(tok) &&
         (!is_gemma4 || tok != "<unk>"));
    if (!is_added) continue;
    const bool is_special = (ttype == 2 || ttype == 3) || !has_types;
    added_tokens.push_back({
        {"id", i},
        {"content", std::string(tok)},
        {"single_word", false},
        {"lstrip", false},
        {"rstrip", false},
        {"normalized", false},
        {"special", is_special},
    });
  }

  // GGUF stores `tokenizer.ggml.tokens` as a positional array `[0 .. V-1]`,
  // often padded to embedding-matrix alignment (e.g. a multiple of 64/256) with
  // empty `""` or repeated placeholder entries marked `UNUSED` (`ttype == 5`).
  // Hugging Face `tokenizer.json` stores `model.vocab` as a JSON map
  // (`token_string -> id`) whose keys must be unique, and Rust `tokenizers`
  // (`Tokenizer::from_str` -> `add_tokens`) reassigns added-token IDs if
  // `model.vocab` omits intermediate indices. We therefore emit a unique
  // placeholder key `<|unused_gguf_token_i|>` strictly for `UNUSED`
  // (`ttype == 5`) or empty padding slots, and reject duplicate non-unused
  // tokens as malformed metadata.
  //
  // `vocab` and `merges` hold ~10^5-10^6 entries, so they are serialized
  // directly instead of through an `nlohmann::json` DOM (whose `std::map`
  // inserts, key sorting and `dump()` dominate synthesis time), then spliced
  // into the dumped skeleton with `dump()`'s string escaping. Vocab keys are
  // emitted in token-ID order (like Hugging Face `tokenizer.json`); JSON
  // object key order carries no meaning, so the document is semantically
  // identical to dumping the full DOM.
  std::vector<std::pair<absl::string_view, size_t>> vocab;
  vocab.reserve(n_tokens);
  absl::flat_hash_map<absl::string_view, size_t> vocab_slot;
  vocab_slot.reserve(n_tokens);
  std::deque<std::string> placeholder_keys;  // Stable storage for keys.
  for (size_t i = 0; i < n_tokens; ++i) {
    absl::string_view tok = tokens[i];
    const int ttype = token_types[i];
    if (!IsValidUtf8(tok)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Token at index ", i, " in `tokenizer.ggml.tokens` of ",
                       gguf_path, " is not valid UTF-8"));
    }
    if (tok.empty() && ttype == 5) {
      tok = placeholder_keys.emplace_back(
          absl::StrCat("<|unused_gguf_token_", i, "|>"));
    }
    if (!vocab_slot.try_emplace(tok, vocab.size()).second) {
      if (ttype != 5 && !tok.empty()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Duplicate non-unused token \"", tok, "\" at index ",
                         i, " in `tokenizer.ggml.tokens` of ", gguf_path));
      }
      tok = placeholder_keys.emplace_back(
          absl::StrCat("<|unused_gguf_token_", i, "|>"));
      if (const auto [it, inserted] = vocab_slot.try_emplace(tok, vocab.size());
          !inserted) {
        // Same as `json_vocab[tok] = i` overwriting an existing key.
        vocab[it->second].second = i;
        continue;
      }
    }
    vocab.emplace_back(tok, i);
  }
  const bool has_unk = vocab_slot.contains("<unk>");
  std::string vocab_body;
  size_t vocab_bytes = 0;
  for (const auto& [key, id] : vocab) vocab_bytes += key.size() + 16;
  vocab_body.reserve(vocab_bytes);
  for (const auto& [key, id] : vocab) {
    if (!vocab_body.empty()) vocab_body.push_back(',');
    AppendJsonString(key, vocab_body);
    vocab_body.push_back(':');
    char id_buf[24];
    const std::to_chars_result id_end =
        std::to_chars(id_buf, id_buf + sizeof(id_buf), id);
    vocab_body.append(id_buf, id_end.ptr);
  }

  std::string merges_body;
  const int64_t merges_id = gguf_find_key(ctx, "tokenizer.ggml.merges");
  if (merges_id >= 0 && gguf_get_kv_type(ctx, merges_id) == GGUF_TYPE_ARRAY &&
      gguf_get_arr_type(ctx, merges_id) == GGUF_TYPE_STRING) {
    const size_t n_merges = gguf_get_arr_n(ctx, merges_id);
    std::vector<absl::string_view> merges(n_merges);
    size_t merges_bytes = 0;
    for (size_t i = 0; i < n_merges; ++i) {
      const char* m = gguf_get_arr_str(ctx, merges_id, i);
      if (m != nullptr) merges[i] = m;
      if (!IsValidUtf8(merges[i])) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Merge at index ", i, " in `tokenizer.ggml.merges` of ", gguf_path,
            " is not valid UTF-8"));
      }
      merges_bytes += merges[i].size() + 4;
    }
    merges_body.reserve(merges_bytes);
    for (size_t i = 0; i < n_merges; ++i) {
      if (i > 0) merges_body.push_back(',');
      AppendJsonString(merges[i], merges_body);
    }
  }

  if (is_gemma4) {
    const nlohmann::json unk_tok =
        has_unk ? nlohmann::json("<unk>") : nlohmann::json(nullptr);
    nlohmann::json tokenizer_json = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", std::move(added_tokens)},
        {"normalizer",
         {
             {"type", "Replace"},
             {"pattern", {{"String", " "}}},
             {"content", "\xe2\x96\x81"},
         }},
        {"pre_tokenizer", nullptr},
        {"post_processor", nullptr},
        {"decoder",
         {
             {"type", "Sequence"},
             {"decoders", nlohmann::json::array({
                              {
                                  {"type", "Replace"},
                                  {"pattern", {{"String", "\xe2\x96\x81"}}},
                                  {"content", " "},
                              },
                              {{"type", "ByteFallback"}},
                              {{"type", "Fuse"}},
                          })},
         }},
        {"model",
         {
             {"type", "BPE"},
             {"dropout", nullptr},
             {"unk_token", unk_tok},
             {"continuing_subword_prefix", ""},
             {"end_of_word_suffix", ""},
             {"fuse_unk", true},
             {"byte_fallback", true},
             {"ignore_merges", false},
             {"vocab", nlohmann::json::object()},
             {"merges", nlohmann::json::array()},
         }},
    };
    return SpliceVocabAndMerges(tokenizer_json.dump(), vocab_body, merges_body);
  }

  const std::string pre_type =
      GetKvString(header_view, "tokenizer.ggml.pre").value_or("");
  const std::shared_ptr<const GgufArchHandler> custom_handler =
      FindCustomArchByModelType(arch.hf_model_type);
  const bool custom_nfc =
      custom_handler != nullptr &&
      custom_handler->use_nfc_tokenizer_normalizer &&
      (pre_type.empty() || pre_type == custom_handler->hf_model_type ||
       absl::c_linear_search(custom_handler->arch_aliases, pre_type));
  const bool use_nfc_normalizer =
      pre_type == "qwen2" || pre_type == "qwen35" || custom_nfc ||
      (pre_type.empty() && absl::StartsWith(arch.hf_model_type, "qwen"));
  constexpr absl::string_view kQwenLlama3Regex =
      R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  constexpr absl::string_view kGpt2Regex =
      R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
  constexpr absl::string_view kO200kBaseRegex =
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  absl::string_view split_regex = kQwenLlama3Regex;
  if (pre_type == "gpt2") {
    split_regex = kGpt2Regex;
  } else if (pre_type == "inkling2" || pre_type == "llama4" ||
             pre_type == "gpt-4o" || pre_type == "o200k_base") {
    split_regex = kO200kBaseRegex;
  }

  const nlohmann::json byte_level = {
      {"type", "ByteLevel"},
      {"add_prefix_space", false},
      {"trim_offsets", false},
      {"use_regex", false},
  };

  nlohmann::json tokenizer_json = {
      {"version", "1.0"},
      {"truncation", nullptr},
      {"padding", nullptr},
      {"added_tokens", std::move(added_tokens)},
      {"normalizer", use_nfc_normalizer ? nlohmann::json({{"type", "NFC"}})
                                        : nlohmann::json(nullptr)},
      {"pre_tokenizer",
       {
           {"type", "Sequence"},
           {"pretokenizers",
            nlohmann::json::array({
                {
                    {"type", "Split"},
                    {"pattern", {{"Regex", std::string(split_regex)}}},
                    {"behavior", "Isolated"},
                    {"invert", false},
                },
                byte_level,
            })},
       }},
      {"post_processor", byte_level},
      {"decoder", byte_level},
      {"model",
       {
           {"type", "BPE"},
           {"dropout", nullptr},
           {"unk_token", nullptr},
           {"continuing_subword_prefix", ""},
           {"end_of_word_suffix", ""},
           {"fuse_unk", false},
           {"byte_fallback", false},
           {"ignore_merges", false},
           {"vocab", nlohmann::json::object()},
           {"merges", nlohmann::json::array()},
       }},
  };
  return SpliceVocabAndMerges(tokenizer_json.dump(), vocab_body, merges_body);
}

namespace {

// Returns the byte length of the UTF-8 codepoint starting with `lead` (assumes
// the containing string has already passed `IsValidUtf8`).
size_t Utf8CodepointLen(unsigned char lead) {
  if (lead < 0x80) return 1;
  if (lead < 0xE0) return 2;
  if (lead < 0xF0) return 3;
  return 4;
}

// Parses a canonical SentencePiece byte piece `"<0x00>"`..`"<0xFF>"` (uppercase
// hex, matching SentencePiece's `ByteToPiece`), returning -1 otherwise.
int ParseSentencePieceByteToken(absl::string_view tok) {
  if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' ||
      tok[5] != '>') {
    return -1;
  }
  auto hex_digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  const int hi = hex_digit(tok[3]);
  const int lo = hex_digit(tok[4]);
  if (hi < 0 || lo < 0) return -1;
  return (hi << 4) | lo;
}

// If `s` consists of `count >= 2` repetitions of a single valid UTF-8 codepoint
// `unit`, stores `unit` and `count` and returns true.
bool ParseHomogeneousRepeat(absl::string_view s, absl::string_view* unit,
                            size_t* count) {
  if (s.empty()) return false;
  const size_t ulen = Utf8CodepointLen(static_cast<unsigned char>(s[0]));
  if (ulen >= s.size() || s.size() % ulen != 0) return false;
  const absl::string_view first = s.substr(0, ulen);
  for (size_t pos = ulen; pos < s.size(); pos += ulen) {
    if (s.substr(pos, ulen) != first) return false;
  }
  *unit = first;
  *count = s.size() / ulen;
  return true;
}

}  // namespace

absl::StatusOr<std::string> SynthesizeSentencePieceModelFromGguf(
    absl::string_view gguf_path) {
  using SpPiece = ::sentencepiece::ModelProto::SentencePiece;

  LRT_TENSOR_ASSIGN_OR_RETURN(const ScopedGgufHeader header,
                              ScopedGgufHeader::Open(gguf_path));
  const gguf_context* ctx = header.ctx();
  const GgufHeaderView header_view = header.view();

  if (auto hf_tok = GetKvString(header_view, "tokenizer.huggingface.json");
      hf_tok.has_value() && !hf_tok->empty()) {
    return absl::UnimplementedError(
        "GGUF embeds `tokenizer.huggingface.json`; skipping SentencePiece "
        "synthesis");
  }

  const int64_t tokens_id = gguf_find_key(ctx, "tokenizer.ggml.tokens");
  if (tokens_id < 0 || gguf_get_kv_type(ctx, tokens_id) != GGUF_TYPE_ARRAY ||
      gguf_get_arr_type(ctx, tokens_id) != GGUF_TYPE_STRING ||
      gguf_get_arr_n(ctx, tokens_id) == 0) {
    return absl::NotFoundError(
        absl::StrCat("GGUF file ", gguf_path,
                     " has no embedded `tokenizer.ggml.tokens` metadata"));
  }

  const std::string tok_model =
      GetKvString(header_view, "tokenizer.ggml.model").value_or("");
  const InferredArch arch = DetectArchitecture(header_view);
  if (tok_model != "gemma4" &&
      !(tok_model.empty() && arch.hf_model_type == "gemma4")) {
    return absl::UnimplementedError(absl::StrCat(
        "SentencePiece synthesis only supports `gemma4` BPE tokenizers, got \"",
        tok_model, "\" in ", gguf_path));
  }
  if (GetKvBool(header_view, "tokenizer.ggml.add_space_prefix")
          .value_or(false)) {
    return absl::UnimplementedError(
        "SentencePiece synthesis does not support `add_space_prefix=true`");
  }

  const size_t n_tokens = gguf_get_arr_n(ctx, tokens_id);
  if (n_tokens > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return absl::InvalidArgumentError("GGUF vocabulary exceeds int32 limit");
  }
  const int64_t types_id = gguf_find_key(ctx, "tokenizer.ggml.token_type");
  const bool has_types = types_id >= 0 &&
                         gguf_get_kv_type(ctx, types_id) == GGUF_TYPE_ARRAY &&
                         IsGgufIntegerType(gguf_get_arr_type(ctx, types_id)) &&
                         gguf_get_arr_n(ctx, types_id) == n_tokens;

  std::vector<absl::string_view> piece_views(n_tokens);
  std::vector<int> token_types(n_tokens, 1);
  absl::flat_hash_map<absl::string_view, size_t> vocab_map;
  vocab_map.reserve(n_tokens);
  std::deque<std::string> placeholder_keys;  // Stable storage for unused keys.
  for (size_t i = 0; i < n_tokens; ++i) {
    const char* raw_tok = gguf_get_arr_str(ctx, tokens_id, i);
    absl::string_view tok =
        raw_tok != nullptr ? absl::string_view(raw_tok) : absl::string_view();
    const int ttype =
        has_types
            ? static_cast<int>(
                  ReadArrayIntElement(header_view, types_id, i).value_or(1))
            : 1;
    token_types[i] = ttype;
    if (!IsValidUtf8(tok)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Token at index ", i, " in `tokenizer.ggml.tokens` of ",
                       gguf_path, " is not valid UTF-8"));
    }
    if (tok.empty()) {
      if (ttype != 5) {
        return absl::UnimplementedError(absl::StrCat(
            "Empty non-unused token at index ", i, " in ", gguf_path));
      }
      tok = placeholder_keys.emplace_back(
          absl::StrCat("<|unused_gguf_token_", i, "|>"));
    }
    if (tok.size() >= 8000) {
      return absl::UnimplementedError(absl::StrCat(
          "Token at index ", i, " exceeds SentencePiece 8000-byte limit"));
    }
    if (!vocab_map.try_emplace(tok, i).second) {
      if (ttype != 5) {
        return absl::InvalidArgumentError(
            absl::StrCat("Duplicate non-unused token \"", tok, "\" at index ",
                         i, " in `tokenizer.ggml.tokens` of ", gguf_path));
      }
      tok = placeholder_keys.emplace_back(
          absl::StrCat("<|unused_gguf_token_", i, "|>"));
      if (!vocab_map.try_emplace(tok, i).second) {
        return absl::UnimplementedError(
            absl::StrCat("Duplicate unused placeholder token at index ", i));
      }
    }
    piece_views[i] = tok;
  }

  // Resolve the single SentencePiece UNKNOWN piece (required by
  // SentencePieceProcessor). Prefer `tokenizer.ggml.unknown_token_id`, else
  // look up `"<unk>"`.
  int unk_id = -1;
  if (const auto kv_unk =
          GetKvInt(header_view, "tokenizer.ggml.unknown_token_id");
      kv_unk.has_value() && *kv_unk >= 0 &&
      static_cast<size_t>(*kv_unk) < n_tokens) {
    unk_id = static_cast<int>(*kv_unk);
  } else if (const auto it = vocab_map.find("<unk>"); it != vocab_map.end()) {
    unk_id = static_cast<int>(it->second);
  }
  if (unk_id < 0) {
    return absl::UnimplementedError(
        "GGUF tokenizer has no `<unk>` / `unknown_token_id` piece");
  }

  std::vector<SpPiece::Type> sp_types(n_tokens, SpPiece::NORMAL);
  std::array<bool, 256> seen_byte = {};
  int byte_count = 0;
  for (size_t i = 0; i < n_tokens; ++i) {
    const absl::string_view tok = piece_views[i];
    const int ttype = token_types[i];
    if (static_cast<int>(i) == unk_id) {
      sp_types[i] = SpPiece::UNKNOWN;
      continue;
    }
    if (ttype == 6 || (!has_types && ParseSentencePieceByteToken(tok) >= 0)) {
      const int byte_val = ParseSentencePieceByteToken(tok);
      if (byte_val < 0 || seen_byte[byte_val]) {
        return absl::UnimplementedError(absl::StrCat(
            "Invalid or duplicate byte piece \"", tok, "\" at index ", i));
      }
      seen_byte[byte_val] = true;
      ++byte_count;
      sp_types[i] = SpPiece::BYTE;
      continue;
    }
    const bool is_added = (ttype == 2 || ttype == 3 || ttype == 4) ||
                          (!has_types && LooksLikeSpecialToken(tok));
    if (is_added) {
      // SentencePiece normalizes ASCII `' '` to U+2581 before BPE matching
      // whereas HF added_tokens (`normalized: false`) match raw text before
      // normalization. Reject added tokens containing `' '` or U+2581.
      if (absl::StrContains(tok, ' ') ||
          absl::StrContains(tok, "\xe2\x96\x81")) {
        return absl::UnimplementedError(absl::StrCat(
            "Added token \"", tok, "\" contains ASCII space or U+2581"));
      }
      // Emit GGUF CONTROL (`ttype == 3`, which includes `<|turn>`/`<turn|>`
      // chat delimiters) as `USER_DEFINED` so SentencePiece `Encode()` matches
      // them identically to HF `added_tokens` (`CONTROL` pieces are never
      // matched during `Encode()`).
      sp_types[i] = SpPiece::USER_DEFINED;
      continue;
    }
    if (ttype == 5) {
      sp_types[i] = SpPiece::UNUSED;
      continue;
    }
    if (absl::StrContains(tok, ' ')) {
      return absl::UnimplementedError(
          absl::StrCat("Normal token \"", tok, "\" contains ASCII space"));
    }
    sp_types[i] = SpPiece::NORMAL;
  }
  if (byte_count != 256) {
    return absl::UnimplementedError(absl::StrCat(
        "SentencePiece synthesis requires 256 BYTE pieces for exact "
        "byte-fallback parity, found ",
        byte_count));
  }
  const bool byte_fallback = true;

  // Derive SentencePiece piece scores from HF BPE merge order. Every unique
  // merge target gets a strictly decreasing negative dense rank
  // `-1.0f, -2.0f, ...` in first-occurrence order so SentencePiece's
  // highest-score-merge priority queue reproduces HF's lowest-rank-merge queue.
  struct ParsedMerge {
    size_t a;
    size_t b;
    size_t target;
  };
  std::vector<ParsedMerge> parsed_merges;
  const int64_t merges_id = gguf_find_key(ctx, "tokenizer.ggml.merges");
  if (merges_id >= 0 && gguf_get_kv_type(ctx, merges_id) == GGUF_TYPE_ARRAY &&
      gguf_get_arr_type(ctx, merges_id) == GGUF_TYPE_STRING) {
    const size_t n_merges = gguf_get_arr_n(ctx, merges_id);
    if (n_merges > static_cast<size_t>(std::numeric_limits<int>::max())) {
      return absl::UnimplementedError("GGUF merge table exceeds int limit");
    }
    parsed_merges.reserve(n_merges);
    absl::flat_hash_set<uint64_t> seen_pairs;
    seen_pairs.reserve(n_merges);
    std::string concat_buf;
    concat_buf.reserve(64);
    for (size_t rank = 0; rank < n_merges; ++rank) {
      const char* raw_m = gguf_get_arr_str(ctx, merges_id, rank);
      const absl::string_view m =
          raw_m != nullptr ? absl::string_view(raw_m) : absl::string_view();
      if (!IsValidUtf8(m)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Merge at index ", rank, " in `tokenizer.ggml.merges` of ",
            gguf_path, " is not valid UTF-8"));
      }
      const size_t sp_pos = m.find(' ');
      if (sp_pos == absl::string_view::npos || sp_pos == 0 ||
          sp_pos + 1 >= m.size() ||
          m.find(' ', sp_pos + 1) != absl::string_view::npos) {
        return absl::UnimplementedError(
            absl::StrCat("Malformed merge entry \"", m, "\" at index ", rank));
      }
      const absl::string_view a = m.substr(0, sp_pos);
      const absl::string_view b = m.substr(sp_pos + 1);
      const auto it_a = vocab_map.find(a);
      const auto it_b = vocab_map.find(b);
      if (it_a == vocab_map.end() || it_b == vocab_map.end() ||
          sp_types[it_a->second] != SpPiece::NORMAL ||
          sp_types[it_b->second] != SpPiece::NORMAL) {
        return absl::UnimplementedError(absl::StrCat(
            "Merge \"", m, "\" references non-normal or OOV piece"));
      }
      const uint64_t pair_key = (static_cast<uint64_t>(it_a->second) << 32) |
                                static_cast<uint64_t>(it_b->second);
      if (!seen_pairs.insert(pair_key).second) {
        return absl::UnimplementedError(
            absl::StrCat("Duplicate merge rule \"", m, "\" at index ", rank));
      }
      concat_buf.assign(a.data(), a.size());
      concat_buf.append(b.data(), b.size());
      const auto it_ab = vocab_map.find(concat_buf);
      if (it_ab == vocab_map.end() ||
          sp_types[it_ab->second] != SpPiece::NORMAL) {
        return absl::UnimplementedError(absl::StrCat(
            "Merge target \"", concat_buf, "\" is missing or non-normal"));
      }
      parsed_merges.push_back(
          {.a = it_a->second, .b = it_b->second, .target = it_ab->second});
    }
  }

  // Fixed-point BPE reachability: a NORMAL token is reachable in HF BPE iff it
  // is a single UTF-8 codepoint or the target of a merge rule whose operands
  // are both reachable.
  std::vector<uint8_t> reachable(n_tokens, 0);
  std::vector<size_t> worklist;
  worklist.reserve(n_tokens);
  for (size_t i = 0; i < n_tokens; ++i) {
    if (sp_types[i] != SpPiece::NORMAL) continue;
    const absl::string_view tok = piece_views[i];
    if (Utf8CodepointLen(static_cast<unsigned char>(tok[0])) == tok.size()) {
      reachable[i] = 1;
      worklist.push_back(i);
    }
  }
  {
    std::vector<uint32_t> op_counts(n_tokens, 0);
    for (const ParsedMerge& m : parsed_merges) {
      ++op_counts[m.a];
      if (m.b != m.a) ++op_counts[m.b];
    }
    std::vector<uint32_t> op_offsets(n_tokens + 1, 0);
    for (size_t i = 0; i < n_tokens; ++i) {
      op_offsets[i + 1] = op_offsets[i] + op_counts[i];
    }
    std::vector<uint32_t> op_merges(op_offsets.back());
    std::vector<uint32_t> op_cursor = op_offsets;
    for (size_t idx = 0; idx < parsed_merges.size(); ++idx) {
      const ParsedMerge& m = parsed_merges[idx];
      op_merges[op_cursor[m.a]++] = static_cast<uint32_t>(idx);
      if (m.b != m.a) {
        op_merges[op_cursor[m.b]++] = static_cast<uint32_t>(idx);
      }
    }
    for (size_t head = 0; head < worklist.size(); ++head) {
      const size_t tok_id = worklist[head];
      for (uint32_t pos = op_offsets[tok_id]; pos < op_offsets[tok_id + 1];
           ++pos) {
        const ParsedMerge& m = parsed_merges[op_merges[pos]];
        if (!reachable[m.target] && reachable[m.a] && reachable[m.b]) {
          reachable[m.target] = 1;
          worklist.push_back(m.target);
        }
      }
    }
  }

  std::vector<int> dense_rank(n_tokens, -1);
  std::vector<int> first_rank(n_tokens, -1);
  std::vector<int> last_rank(n_tokens, -1);
  std::vector<int> merge_count(n_tokens, 0);
  absl::flat_hash_set<uint64_t> active_merge_pairs;
  active_merge_pairs.reserve(parsed_merges.size());
  int next_dense_rank = 0;
  int active_rank = 0;
  for (const ParsedMerge& m : parsed_merges) {
    if (!reachable[m.a] || !reachable[m.b]) continue;
    active_merge_pairs.insert((static_cast<uint64_t>(m.a) << 32) |
                              static_cast<uint64_t>(m.b));
    if (dense_rank[m.target] < 0) {
      dense_rank[m.target] = next_dense_rank++;
      first_rank[m.target] = active_rank;
    }
    last_rank[m.target] = active_rank;
    ++merge_count[m.target];
    ++active_rank;
  }
  // IEEE 754 float32 represents all integers up to 2^24 exactly.
  if (next_dense_rank >= (1 << 23)) {
    return absl::UnimplementedError(
        "Too many unique merge targets for exact float32 SentencePiece scores");
  }

  // Unreachable multi-codepoint NORMAL tokens (e.g. GGUFs exported without
  // merges for `-1000.0`-scored pieces) can never be produced by HF BPE.
  // Demoting them to `SpPiece::UNUSED` at a score strictly below every active
  // merge causes SentencePiece `bpe_model.cc` to resegment any lowest-priority
  // temporary merge back into the exact HF BPE pieces while still decoding
  // their token IDs.
  std::vector<uint8_t> has_demoted_unused(n_tokens, 0);
  // Returns an error unless every character of `tok` is a single-char NORMAL
  // piece.
  const auto check_single_char_coverage =
      [&](absl::string_view tok) -> absl::Status {
    for (size_t pos = 0; pos < tok.size();) {
      const size_t clen =
          Utf8CodepointLen(static_cast<unsigned char>(tok[pos]));
      const auto ch_it = vocab_map.find(tok.substr(pos, clen));
      if (ch_it == vocab_map.end() ||
          sp_types[ch_it->second] != SpPiece::NORMAL) {
        return absl::UnimplementedError(absl::StrCat(
            "Normal token \"", tok,
            "\" contains a character absent from single-char vocab"));
      }
      pos += clen;
    }
    return absl::OkStatus();
  };
  for (size_t i = 0; i < n_tokens; ++i) {
    if (sp_types[i] != SpPiece::NORMAL || reachable[i]) continue;
    const absl::string_view tok = piece_views[i];
    const size_t first_cp =
        Utf8CodepointLen(static_cast<unsigned char>(tok[0]));
    if (first_cp == tok.size()) continue;
    if (byte_fallback) {
      LRT_TENSOR_RETURN_IF_ERROR(check_single_char_coverage(tok));
    }
    sp_types[i] = SpPiece::UNUSED;
    has_demoted_unused[i] = 1;
  }

  // Structural exactness verification:
  //   1. Every character inside a NORMAL piece must itself be a single-char
  //      NORMAL piece (when `byte_fallback` is enabled, HF replaces OOV chars
  //      with `<0xXX>` before BPE whereas SPM does so after BPE).
  //   2. Every reachable multi-codepoint NORMAL piece must have ALL of its
  //      valid `(reachable, reachable)` splits present in
  //      `tokenizer.ggml.merges`, and any split involving a demoted `UNUSED`
  //      half must be blocked by an active higher-priority boundary merge so
  //      the `UNUSED` piece can never trigger a spurious merge into a NORMAL
  //      piece.
  //   3. Every mergeable piece must have a contiguous active rank interval
  //      `[first_rank, last_rank]`, except homogeneous single-codepoint repeats
  //      `c^k` (such as Gemma 4's `\n^k`, `▁^k`, `\t^k` runs), for which
  //      `k` is contiguous from 2, `first_rank(c^k)` is strictly decreasing,
  //      `last_rank(c^k) < first_rank(c^2)`, and no non-repeat merge containing
  //      `c` has `first_rank <= max_last(c)`.
  constexpr size_t kMaxNormalTokenSplitCheckBytes = 512;
  constexpr size_t kMaxSplitCheckWorkBytes = 64 * 1024 * 1024;
  size_t split_check_work_bytes = 0;
  const auto check_unused_boundary = [&](size_t unused_id, size_t other_id,
                                         bool unused_is_left) -> bool {
    const absl::string_view utok = piece_views[unused_id];
    if (utok.size() > kMaxNormalTokenSplitCheckBytes) return false;
    const size_t u_first =
        Utf8CodepointLen(static_cast<unsigned char>(utok[0]));
    bool saw_split = false;
    for (size_t upos = u_first; upos < utok.size();
         upos += Utf8CodepointLen(static_cast<unsigned char>(utok[upos]))) {
      split_check_work_bytes += utok.size();
      if (split_check_work_bytes > kMaxSplitCheckWorkBytes) return false;
      const auto ita = vocab_map.find(utok.substr(0, upos));
      const auto itb = vocab_map.find(utok.substr(upos));
      if (ita == vocab_map.end() || itb == vocab_map.end()) continue;
      const size_t x = ita->second;
      const size_t y = itb->second;
      if ((!reachable[x] && sp_types[x] != SpPiece::UNUSED) ||
          (!reachable[y] && sp_types[y] != SpPiece::UNUSED)) {
        continue;
      }
      saw_split = true;
      // Require both operands of the split to be reachable and the adjacent
      // boundary pair with `other_id` to be an active higher-priority merge.
      if (!reachable[x] || !reachable[y]) return false;
      const uint64_t adj_key = unused_is_left
                                   ? ((static_cast<uint64_t>(y) << 32) |
                                      static_cast<uint64_t>(other_id))
                                   : ((static_cast<uint64_t>(other_id) << 32) |
                                      static_cast<uint64_t>(x));
      if (!active_merge_pairs.contains(adj_key)) return false;
    }
    return saw_split;
  };
  absl::flat_hash_map<absl::string_view,
                      std::vector<std::pair<size_t, std::pair<int, int>>>>
      non_contig_repeats;
  for (size_t i = 0; i < n_tokens; ++i) {
    if (sp_types[i] != SpPiece::NORMAL && sp_types[i] != SpPiece::UNUSED) {
      continue;
    }
    const absl::string_view tok = piece_views[i];
    const size_t first_cp =
        Utf8CodepointLen(static_cast<unsigned char>(tok[0]));
    if (first_cp == tok.size()) continue;
    if (tok.size() > kMaxNormalTokenSplitCheckBytes) {
      return absl::UnimplementedError(absl::StrCat(
          "Multi-codepoint token at index ", i, " exceeds ",
          kMaxNormalTokenSplitCheckBytes, "-byte split-verification limit"));
    }

    if (sp_types[i] == SpPiece::NORMAL && byte_fallback) {
      LRT_TENSOR_RETURN_IF_ERROR(check_single_char_coverage(tok));
    }

    int valid_splits = 0;
    bool has_unused_or_reachable_split = false;
    for (size_t pos = first_cp; pos < tok.size();
         pos += Utf8CodepointLen(static_cast<unsigned char>(tok[pos]))) {
      split_check_work_bytes += tok.size();
      if (split_check_work_bytes > kMaxSplitCheckWorkBytes) {
        return absl::UnimplementedError(
            "GGUF tokenizer split-verification work exceeds safety limit");
      }
      const auto it_a = vocab_map.find(tok.substr(0, pos));
      if (it_a == vocab_map.end()) continue;
      const auto it_b = vocab_map.find(tok.substr(pos));
      if (it_b == vocab_map.end()) continue;
      const size_t a_id = it_a->second;
      const size_t b_id = it_b->second;
      const bool a_unused = sp_types[a_id] == SpPiece::UNUSED;
      const bool b_unused = sp_types[b_id] == SpPiece::UNUSED;
      if ((reachable[a_id] || a_unused) && (reachable[b_id] || b_unused)) {
        has_unused_or_reachable_split = true;
      }
      if (reachable[a_id] && reachable[b_id]) {
        ++valid_splits;
        continue;
      }
      if (sp_types[i] == SpPiece::NORMAL && (a_unused || b_unused)) {
        if (a_unused && b_unused) {
          return absl::UnimplementedError(
              absl::StrCat("Mergeable token \"", tok,
                           "\" splits into two unused pieces"));
        }
        const bool ok =
            a_unused
                ? (reachable[b_id] &&
                   check_unused_boundary(a_id, b_id, /*unused_is_left=*/true))
                : (reachable[a_id] &&
                   check_unused_boundary(b_id, a_id, /*unused_is_left=*/false));
        if (!ok) {
          return absl::UnimplementedError(absl::StrCat(
              "Mergeable token \"", tok,
              "\" has an unblocked split involving an unused piece"));
        }
      }
    }

    if (sp_types[i] == SpPiece::UNUSED) {
      if (!has_demoted_unused[i] && has_unused_or_reachable_split) {
        return absl::UnimplementedError(
            absl::StrCat("Unused token \"", tok,
                         "\" has a reachable or unused vocab split"));
      }
      continue;
    }

    if (dense_rank[i] < 0) {
      if (valid_splits > 0) {
        return absl::UnimplementedError(
            absl::StrCat("Unmergeable multi-char token \"", tok, "\" has ",
                         valid_splits, " reachable vocab splits"));
      }
    } else {
      if (valid_splits != merge_count[i]) {
        return absl::UnimplementedError(absl::StrCat(
            "Mergeable token \"", tok, "\" has ", merge_count[i],
            " merge rules but ", valid_splits, " reachable vocab splits"));
      }
      if (last_rank[i] - first_rank[i] + 1 != merge_count[i]) {
        absl::string_view unit;
        size_t repeat_len = 0;
        if (!ParseHomogeneousRepeat(tok, &unit, &repeat_len)) {
          return absl::UnimplementedError(absl::StrCat(
              "Non-contiguous merge ranks for non-repeat token \"", tok, "\""));
        }
        non_contig_repeats[unit].push_back(
            {repeat_len, {first_rank[i], last_rank[i]}});
      }
    }
  }

  if (!non_contig_repeats.empty()) {
    // Include contiguous repeats (such as `c^2`) of the same character so the
    // monotonicity and overlap checks cover the full repeat chain from k = 2.
    for (size_t i = 0; i < n_tokens; ++i) {
      if (dense_rank[i] < 0 ||
          last_rank[i] - first_rank[i] + 1 != merge_count[i]) {
        continue;
      }
      absl::string_view unit;
      size_t repeat_len = 0;
      if (ParseHomogeneousRepeat(piece_views[i], &unit, &repeat_len)) {
        if (auto it = non_contig_repeats.find(unit);
            it != non_contig_repeats.end()) {
          it->second.push_back({repeat_len, {first_rank[i], last_rank[i]}});
        }
      }
    }
    // Under Hugging Face `tokenizers`'s `(rank, pos)` min-heap BPE, once all
    // splits of `c^3..c^K` outrank `(c, c)` and no non-repeat merge touching
    // `c` has rank <= `max_last`, the leftmost `(c, c)` pops first and grows
    // greedily `c^2 -> c^3 -> ... -> c^K` before any remaining `(c, c)` pops,
    // matching SentencePiece score-ordered greedy BPE identically.
    absl::flat_hash_map<absl::string_view, int> max_last_by_unit;
    for (auto& [unit, entries] : non_contig_repeats) {
      absl::c_sort(entries);
      int max_last = -1;
      for (size_t j = 0; j < entries.size(); ++j) {
        if (entries[j].first != j + 2) {
          return absl::UnimplementedError(
              "Homogeneous repeat lengths are not contiguous starting at 2");
        }
        max_last = std::max(max_last, entries[j].second.second);
        if (j > 0 && entries[j].second.first >= entries[j - 1].second.first) {
          return absl::UnimplementedError(
              "Homogeneous repeat merge ranks are not strictly decreasing in "
              "length");
        }
        if (j > 0 && entries[j].second.second >= entries[0].second.first) {
          return absl::UnimplementedError(
              "Homogeneous repeat merge rank overlaps base pair merge rank");
        }
      }
      max_last_by_unit[unit] = max_last;
    }
    for (size_t i = 0; i < n_tokens; ++i) {
      if (dense_rank[i] < 0) continue;
      const absl::string_view tok = piece_views[i];
      absl::string_view unit;
      size_t repeat_len = 0;
      const bool is_repeat = ParseHomogeneousRepeat(tok, &unit, &repeat_len);
      for (size_t pos = 0; pos < tok.size();) {
        const size_t cp_len =
            Utf8CodepointLen(static_cast<unsigned char>(tok[pos]));
        const absl::string_view cp = tok.substr(pos, cp_len);
        pos += cp_len;
        if (is_repeat && unit == cp) continue;
        if (const auto it = max_last_by_unit.find(cp);
            it != max_last_by_unit.end() && first_rank[i] <= it->second) {
          return absl::UnimplementedError(absl::StrCat(
              "Merge \"", tok, "\" overlaps homogeneous repeat rank range"));
        }
      }
    }
  }

  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  // Tag synthesized protos so downstream consumers (such as
  // `Gemma4DataProcessor` under FST constraints) can distinguish GGUF-
  // synthesized vocabularies from standard `.litertlm` SentencePiece models.
  trainer_spec->set_model_prefix("litert_gguf_synthesized");
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_vocab_size(static_cast<int32_t>(n_tokens));
  trainer_spec->set_byte_fallback(byte_fallback);
  trainer_spec->set_unk_id(unk_id);
  // Protobuf before 22 has no `string_view` setters; the CMake build uses 3.21.
  const std::string unk_piece(piece_views[unk_id]);
  trainer_spec->set_unk_piece(unk_piece);
  // Emit the literal `<unk>` token on decode to match Hugging Face's
  // `TokenIdsToText({unk_id}, skip_special_tokens=false)`.
  trainer_spec->set_unk_surface(unk_piece);

  auto set_special_meta = [&](const char* key, auto set_id, auto set_piece) {
    if (const auto id = GetKvInt(header_view, key);
        id.has_value() && *id >= 0 && static_cast<size_t>(*id) < n_tokens) {
      set_id(static_cast<int32_t>(*id));
      set_piece(std::string(piece_views[static_cast<size_t>(*id)]));
    } else {
      set_id(-1);
    }
  };
  set_special_meta(
      "tokenizer.ggml.bos_token_id",
      [&](int32_t id) { trainer_spec->set_bos_id(id); },
      [&](std::string s) { trainer_spec->set_bos_piece(std::move(s)); });
  set_special_meta(
      "tokenizer.ggml.eos_token_id",
      [&](int32_t id) { trainer_spec->set_eos_id(id); },
      [&](std::string s) { trainer_spec->set_eos_piece(std::move(s)); });
  set_special_meta(
      "tokenizer.ggml.padding_token_id",
      [&](int32_t id) { trainer_spec->set_pad_id(id); },
      [&](std::string s) { trainer_spec->set_pad_piece(std::move(s)); });

  // Equivalent to HF `Replace(" " -> "\u2581")` with no NFKC, no dummy prefix,
  // and no whitespace collapsing.
  auto* normalizer_spec = model_proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(false);
  normalizer_spec->set_remove_extra_whitespaces(false);
  normalizer_spec->set_escape_whitespaces(true);

  const float unmergeable_score = -static_cast<float>(next_dense_rank + 1000);
  model_proto.mutable_pieces()->Reserve(static_cast<int>(n_tokens));
  for (size_t i = 0; i < n_tokens; ++i) {
    SpPiece* sp = model_proto.add_pieces();
    sp->set_piece(piece_views[i].data(), piece_views[i].size());
    sp->set_type(sp_types[i]);
    if (sp_types[i] == SpPiece::NORMAL) {
      sp->set_score(dense_rank[i] >= 0 ? -static_cast<float>(dense_rank[i] + 1)
                                       : unmergeable_score);
    } else if (sp_types[i] == SpPiece::UNUSED) {
      sp->set_score(unmergeable_score);
    } else {
      sp->set_score(0.0f);
    }
  }

  std::string serialized;
  if (!model_proto.SerializeToString(&serialized)) {
    return absl::InternalError(
        "Failed to serialize synthesized SentencePiece ModelProto");
  }
  return serialized;
}

absl::StatusOr<GgufChatMetadata> ReadGgufChatMetadata(
    absl::string_view gguf_path) {
  // Chat metadata lives in the primary shard, so skip sibling shards.
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const ScopedGgufHeader header,
      ScopedGgufHeader::OpenFast(gguf_path, /*load_split_shards=*/false));
  const GgufHeaderView ctx = header.view();
  const InferredArch arch = DetectArchitecture(ctx);
  if (arch.hf_model_type.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "GGUF file is missing required 'general.architecture' metadata: ",
        gguf_path));
  }

  GgufChatMetadata meta;
  meta.model_type = arch.hf_model_type;
  meta.max_position_embeddings =
      static_cast<int>(GetArchInt(ctx, arch, "context_length").value_or(0));

  if (auto tmpl = GetKvString(ctx, "tokenizer.chat_template");
      tmpl.has_value()) {
    meta.chat_template = *std::move(tmpl);
  }

  if (const auto bos_id = GetKvInt(ctx, "tokenizer.ggml.bos_token_id");
      bos_id.has_value() && *bos_id >= 0 &&
      *bos_id <= std::numeric_limits<int>::max()) {
    meta.bos_token_id = static_cast<int>(*bos_id);
  }
  meta.add_bos_token = GetKvBool(ctx, "tokenizer.ggml.add_bos_token")
                           .value_or(meta.bos_token_id >= 0);

  absl::flat_hash_set<int> seen_eos;
  auto add_eos = [&](int id) {
    if (id >= 0 && seen_eos.insert(id).second) {
      meta.eos_token_ids.push_back(id);
    }
  };
  std::vector<int> raw_eos;
  AppendKvIntIds(ctx, "tokenizer.ggml.eos_token_id", &raw_eos);
  AppendKvIntIds(ctx, "tokenizer.ggml.eot_token_id", &raw_eos);
  for (int id : raw_eos) add_eos(id);

  if (ctx.fast != nullptr) {
    const int64_t tokens_id = ctx.fast->FindKey("tokenizer.ggml.tokens");
    const int initial_first_eos =
        meta.eos_token_ids.empty() ? -1 : meta.eos_token_ids.front();
    // Token IDs are `int`; never visit indices that would wrap when narrowed
    // (`FastGgufHeader::Parse` already caps arrays at 2^30 elements).
    ctx.fast->ForEachArrayString(
        tokens_id, static_cast<size_t>(std::numeric_limits<int>::max()) + 1,
        [&](size_t i, absl::string_view tok) {
          const int id = static_cast<int>(i);
          if (id == meta.bos_token_id) {
            meta.bos_token_str = std::string(tok);
          }
          if (id == initial_first_eos) {
            meta.eos_token_str = std::string(tok);
          }
          if (tok.size() >= 7 && tok.size() <= 13 &&
              (tok == "<|im_end|>" || tok == "<|endoftext|>" ||
               tok == "<end_of_turn>" || tok == "<turn|>")) {
            const bool was_empty = meta.eos_token_ids.empty();
            add_eos(id);
            if (was_empty && !meta.eos_token_ids.empty()) {
              meta.eos_token_str = std::string(tok);
            }
          }
          return true;
        });
    return meta;
  }

  const int64_t tokens_id = gguf_find_key(ctx.ctx, "tokenizer.ggml.tokens");
  const size_t n_tokens =
      (tokens_id >= 0 &&
       gguf_get_kv_type(ctx.ctx, tokens_id) == GGUF_TYPE_ARRAY &&
       gguf_get_arr_type(ctx.ctx, tokens_id) == GGUF_TYPE_STRING)
          ? gguf_get_arr_n(ctx.ctx, tokens_id)
          : 0;
  auto token_str_at = [&](int id) -> std::string {
    if (id < 0 || static_cast<size_t>(id) >= n_tokens) return "";
    const char* s =
        gguf_get_arr_str(ctx.ctx, tokens_id, static_cast<size_t>(id));
    return s != nullptr ? std::string(s) : "";
  };
  if (meta.bos_token_id >= 0) {
    meta.bos_token_str = token_str_at(meta.bos_token_id);
  }
  for (size_t i = 0; i < n_tokens; ++i) {
    const char* raw_tok = gguf_get_arr_str(ctx.ctx, tokens_id, i);
    if (raw_tok == nullptr) continue;
    const absl::string_view tok(raw_tok);
    if (tok == "<|im_end|>" || tok == "<|endoftext|>" ||
        tok == "<end_of_turn>" || tok == "<turn|>") {
      add_eos(static_cast<int>(i));
    }
  }
  if (!meta.eos_token_ids.empty()) {
    meta.eos_token_str = token_str_at(meta.eos_token_ids.front());
  }
  return meta;
}

}  // namespace litert::tensor::models::common
