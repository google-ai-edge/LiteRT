// Copyright 2025 Google LLC.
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

#include "litert/core/cache/compilation_cache.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif  // __ANDROID__

#if !defined(_WIN32)
#include <sys/stat.h>
#endif  // !defined(_WIN32)

#include <algorithm>

#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/compiler/plugin/compiler_plugin.h"
#include "litert/core/cache/hash_util.h"
#include "litert/core/filesystem.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/options.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/converter/allocation.h"

namespace litert::internal {

namespace {

std::string GetCachedModelFilePath(absl::string_view cache_root_path,
                                   CompilationCache::CacheKey cache_key,
                                   absl::string_view model_name) {
  std::string model_dir = model_name.empty() ? "mem" : std::string(model_name);
  return litert::internal::Join(
      {cache_root_path, model_dir, absl::StrCat(cache_key.content_hash),
       absl::StrCat(cache_key.config_hash, ".tflite")});
}

Expected<std::vector<litert::internal::CompilationCache::CompilerPluginInfo>>
GetPluginInfo(
    const std::vector<litert::internal::CompilerPlugin>& compiler_plugins) {
  std::vector<litert::internal::CompilationCache::CompilerPluginInfo>
      cache_info(compiler_plugins.size());
  for (int i = 0; i < compiler_plugins.size(); ++i) {
    const auto& plugin = compiler_plugins[i];
    LITERT_ASSIGN_OR_RETURN(LiteRtApiVersion api_version, plugin.ApiVersion());
    LITERT_ASSIGN_OR_RETURN(LiteRtHwAcceleratorSet hw_accelerators,
                            plugin.SupportedHardware());
    absl::string_view manufacturer = plugin.SocManufacturer();
    LITERT_ASSIGN_OR_RETURN(std::string sdk_version, plugin.SdkVersion());
    cache_info[i] = {
        .api_version = api_version,
        .hw_accelerators = (LiteRtHwAccelerators)hw_accelerators,
        .manufacturer = manufacturer,
        .sdk_version = std::move(sdk_version),
    };
  }
  return cache_info;
}

uint64_t GetHash(const LiteRtOptionsT& options) {
  uint64_t seed = 0;
  HashCombine(
      seed, options.hardware_accelerators,
      options.version.major  // Minor updates should not invalid the cache.
  );
  HashCombine(seed, options.selected_signature_keys.size());
  for (const std::string& signature_key :
       options.selected_signature_keys) {
    HashCombine(seed, signature_key);
  }

  std::vector<std::pair<std::string_view, uint64_t>> opaque_option_hashes;
  for (LiteRtOpaqueOptions it = options.options; it;) {
    uint64_t opaque_hash = 0;
    const char* identifier = nullptr;
    // It's fine if an opaque option doesn't implement hashing; we skip it.
    if (LiteRtGetOpaqueOptionsHash(it, &opaque_hash) == kLiteRtStatusOk &&
        LiteRtGetOpaqueOptionsIdentifier(it, &identifier) == kLiteRtStatusOk) {
      opaque_option_hashes.emplace_back(identifier, opaque_hash);
    }
    if (LiteRtGetNextOpaqueOptions(&it) != kLiteRtStatusOk) break;
  }

  std::sort(opaque_option_hashes.begin(), opaque_option_hashes.end());
  for (const auto& [identifier, opaque_hash] : opaque_option_hashes) {
    HashCombine(seed, identifier, opaque_hash);
  }

  return seed;
}

uint64_t GetHash(const LiteRtApiVersion& api_version) {
  std::string_view api_version_str(reinterpret_cast<const char*>(&api_version),
                                   sizeof(api_version));
  std::hash<std::string_view> hasher;
  return hasher(api_version_str);
}

uint64_t GetHash(
    const CompilationCache::CompilerPluginInfo& compiler_plugin_info) {
  uint64_t ans = GetHash(compiler_plugin_info.api_version);
  HashCombine(ans, compiler_plugin_info.hw_accelerators);
  HashCombine(ans, compiler_plugin_info.manufacturer);
  HashCombine(ans, compiler_plugin_info.sdk_version);
  return ans;
}

// Returns the hash of the identity of the file that the FlatBuffer of `model`
// is mapped from, or nullopt if it is not mapped from a file. The bytes are not
// read, so the file metadata stands in for them: the device and inode identify
// the file, the mapped range identifies the model within it (e.g. an asset of
// an APK), and the size and times change when the file is rewritten. Replacing
// the file changes its inode, and writing it in place changes its status change
// time, which (unlike the modification time) cannot be set back.
std::optional<uint64_t> GetMappedFileHash(const LiteRtModelT& model) {
#if defined(_WIN32)
  // TODO(b/593140181): Identify the file on Windows too, e.g. with
  // GetFileInformationByHandleEx().
  return std::nullopt;
#else
  const tflite::Allocation* allocation =
      litert::internal::GetTflFlatbuffer(model).FlatbufferModel().allocation();
  if (allocation == nullptr ||
      allocation->type() != tflite::Allocation::Type::kMMap) {
    return std::nullopt;
  }
  const auto& mapping = static_cast<const tflite::MMAPAllocation&>(*allocation);
  struct stat file_stat;
  if (mapping.fd() < 0 || fstat(mapping.fd(), &file_stat) != 0) {
    return std::nullopt;
  }
#if defined(__APPLE__)
  const timespec& mtime = file_stat.st_mtimespec;
  const timespec& ctime = file_stat.st_ctimespec;
#else
  const timespec& mtime = file_stat.st_mtim;
  const timespec& ctime = file_stat.st_ctim;
#endif  // defined(__APPLE__)
  const size_t offset_in_file =
      mapping.mmapped_buffer_offset_in_file() +
      (static_cast<const char*>(mapping.base()) -
       static_cast<const char*>(mapping.mmapped_buffer()));
  uint64_t hash = 0;
  HashCombine(hash, file_stat.st_dev, file_stat.st_ino, file_stat.st_size,
              mtime.tv_sec, mtime.tv_nsec, ctime.tv_sec, ctime.tv_nsec,
              offset_in_file, mapping.bytes());
  return hash;
#endif  // defined(_WIN32)
}

Expected<uint64_t> GetHash(const LiteRtModelT& model) {
  if (!model.FlatbufferModified()) {
    if (std::optional<uint64_t> file_hash = GetMappedFileHash(model)) {
      return *file_hash;
    }
  }
  const ::litert::internal::FlatbufferWrapper& tfl_wrapper =
      litert::internal::GetTflFlatbuffer(model);
  const litert::BufferRef<uint8_t>& tfl_buf = tfl_wrapper.Buf();
  if (tfl_buf.Data() == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound, "Model buffer is null");
  }

  std::string_view tfl_buf_str(reinterpret_cast<const char*>(tfl_buf.StrData()),
                               tfl_buf.Size());
  std::hash<std::string_view> hasher;
  const uint64_t model_hash = hasher(tfl_buf_str);
  return model_hash;
}
}  // namespace

Expected<CompilationCache> CompilationCache::Create(
    absl::string_view cache_root_path) {
  if (!Exists(cache_root_path)) {
    return Unexpected(kLiteRtStatusErrorNotFound,
                      "Cache root path does not exist");
  }
  return CompilationCache(cache_root_path);
}

Expected<CompilationCache::CacheKey> CompilationCache::GetModelHash(
    const LiteRtModelT& model, const LiteRtOptionsT& options,
    const CompilerPluginInfo& compiler_plugin_info) {
  std::vector<CompilerPluginInfo> compiler_plugin_infos{compiler_plugin_info};
  return GetModelHash(model, options, compiler_plugin_infos);
}

Expected<CompilationCache::CacheKey> CompilationCache::GetModelHash(
    const LiteRtModelT& model, const LiteRtOptionsT& options,
    const std::vector<CompilerPluginInfo>& compiler_plugin_infos) {
  uint64_t config_hash = 0;
  for (const auto& compiler_plugin_info : compiler_plugin_infos) {
    HashCombine(config_hash, GetHash(compiler_plugin_info));
  }

#ifdef __ANDROID__
  char build_fingerprint[PROP_VALUE_MAX];
  if (__system_property_get("ro.build.fingerprint", build_fingerprint)) {
    HashCombine(config_hash, std::string(build_fingerprint));
  }
#endif  // __ANDROID__

  LITERT_ASSIGN_OR_RETURN(uint64_t content_hash, GetHash(model));
  HashCombine(config_hash, GetHash(options));

  return CacheKey{.content_hash = content_hash, .config_hash = config_hash};
}

litert::Expected<CompilationCache::CacheKey> CompilationCache::TryGetModelHash(
    LiteRtModelT& model, LiteRtOptions options,
    Expected<std::vector<litert::internal::CompilerPlugin>>& compiler_plugins) {
  if (!compiler_plugins) {
    return compiler_plugins.Error();
  }
  LITERT_ASSIGN_OR_RETURN(
      std::vector<litert::internal::CompilationCache::CompilerPluginInfo>
          compiler_plugin_infos,
      GetPluginInfo(compiler_plugins.Value()));
  return litert::internal::CompilationCache::GetModelHash(
      model, *options, compiler_plugin_infos);
}

Expected<void> CompilationCache::SaveModel(const LiteRtModelT& model,
                                           CacheKey cache_key,
                                           absl::string_view model_name) {
  const ::litert::internal::FlatbufferWrapper& tfl_wrapper =
      litert::internal::GetTflFlatbuffer(model);
  const litert::BufferRef<uint8_t>& tfl_buf = tfl_wrapper.Buf();
  return SaveModel(tfl_buf, cache_key, model_name);
}

Expected<void> CompilationCache::SaveModel(
    const litert::BufferRef<uint8_t>& model_buffer, CacheKey cache_key,
    absl::string_view model_name) {
  const std::string cached_model_file_path =
      GetCachedModelFilePath(cache_root_path_, cache_key, model_name);

  // Create directories if needed!
  LITERT_ASSIGN_OR_RETURN(std::string parent_dir,
                          Parent(cached_model_file_path));
  LITERT_RETURN_IF_ERROR(MkDir(parent_dir));

  {
    std::FILE* output_file = std::fopen(cached_model_file_path.c_str(), "wb");
    if (output_file == nullptr) {
      LITERT_LOG(LITERT_ERROR, "Failed to open cache file for writing: %s",
                 cached_model_file_path.c_str());
      return Unexpected(kLiteRtStatusErrorFileIO,
                        "Failed to open cache file for writing");
    }

    size_t data_size = model_buffer.Size();
    const char* data = reinterpret_cast<const char*>(model_buffer.Data());
    const size_t bytes_written = std::fwrite(data, 1, data_size, output_file);
    const int close_status = std::fclose(output_file);

    if (bytes_written != data_size || close_status != 0) {
      LITERT_LOG(LITERT_ERROR, "Failed to write all data to cache file: %s",
                 cached_model_file_path.c_str());
      return Unexpected(kLiteRtStatusErrorFileIO,
                        "Failed to write all data to cache file");
    }
  }

  LITERT_ASSIGN_OR_RETURN(auto inventory, BuildInventory());

  // Case 1 Cleanup: Limit configurations per model content.
  std::vector<CacheEntry> same_model_content_entries;
  const absl::string_view current_model_id =
      model_name.empty() ? absl::string_view("mem") : model_name;
  auto is_current_entry = [&](const CacheEntry& entry) {
    return entry.model_id == current_model_id &&
           entry.content_hash == cache_key.content_hash &&
           entry.config_hash == cache_key.config_hash;
  };
  auto eviction_order = [&](const CacheEntry& a, const CacheEntry& b) {
    // Always order the entry just saved last so coarse timestamp ties cannot
    // cause SaveModel to evict the file it just wrote.
    return std::make_pair(is_current_entry(a), a.last_modified) <
           std::make_pair(is_current_entry(b), b.last_modified);
  };

  for (const auto& entry : inventory) {
    if (entry.model_id == current_model_id &&
        entry.content_hash == cache_key.content_hash) {
      same_model_content_entries.push_back(entry);
    }
  }

  if (same_model_content_entries.size() > max_configs_per_model_) {
    std::sort(same_model_content_entries.begin(),
              same_model_content_entries.end(), eviction_order);

    size_t num_to_remove =
        same_model_content_entries.size() - max_configs_per_model_;
    for (size_t i = 0; i < num_to_remove; ++i) {
      LITERT_RETURN_IF_ERROR(RemoveFile(same_model_content_entries[i].path));
    }
  }

  // Case 2 Cleanup: Remove old content directories for named models.
  if (!model_name.empty()) {
    LITERT_ASSIGN_OR_RETURN(auto inventory, BuildInventory());
    for (const auto& entry : inventory) {
      if (entry.model_id == model_name &&
          entry.content_hash != cache_key.content_hash) {
        std::string dir_path = litert::internal::Join(
            {cache_root_path_, model_name, absl::StrCat(entry.content_hash)});
        LITERT_RETURN_IF_ERROR(RmDir(dir_path));
      }
    }
  }

  // Case 3 Cleanup: Global LRU eviction.
  if (max_total_size_ > 0) {
    // Rebuild inventory to get the current state.
    LITERT_ASSIGN_OR_RETURN(auto inventory, BuildInventory());
    size_t total_size = 0;
    for (const auto& entry : inventory) {
      total_size += entry.size;
    }

    if (total_size > max_total_size_) {
      std::sort(inventory.begin(), inventory.end(), eviction_order);

      for (const auto& entry : inventory) {
        if (total_size <= max_total_size_) {
          break;
        }
        LITERT_RETURN_IF_ERROR(RemoveFile(entry.path));
        total_size -= entry.size;
      }
    }
  }

  return Expected<void>();
}

Expected<std::optional<LiteRtModelT::Ptr>> CompilationCache::TryLoadModel(
    CacheKey cache_key, absl::string_view model_name) {
  std::string expected_model_file_path =
      GetCachedModelFilePath(cache_root_path_, cache_key, model_name);
  if (!Exists(expected_model_file_path)) {
    if (!model_name.empty()) {
      std::string fallback_path =
          GetCachedModelFilePath(cache_root_path_, cache_key, "");
      if (Exists(fallback_path)) {
        expected_model_file_path = fallback_path;
      } else {
        return Expected<std::optional<LiteRtModelT::Ptr>>(std::nullopt);
      }
    } else {
      return Expected<std::optional<LiteRtModelT::Ptr>>(std::nullopt);
    }
  }

  LITERT_RETURN_IF_ERROR(TouchFile(expected_model_file_path));

  auto cached_model_expected =
      litert::internal::LoadModelFromFile(expected_model_file_path);
  if (!cached_model_expected.HasValue()) {
    LITERT_LOG(LITERT_WARNING,
               "Failed to load model from cache, removing corrupted file: %s",
               expected_model_file_path.c_str());
    (void)RemoveFile(expected_model_file_path);
    return Expected<std::optional<LiteRtModelT::Ptr>>(std::nullopt);
  }
  return std::make_optional(std::move(cached_model_expected.Value()));
}

CompilationCache::CompilationCache(absl::string_view cache_root_path)
    : cache_root_path_(cache_root_path) {}

Expected<std::vector<CompilationCache::CacheEntry>>
CompilationCache::BuildInventory() const {
  LITERT_ASSIGN_OR_RETURN(auto maybe_files, RecursiveListDir(cache_root_path_));

  std::vector<CacheEntry> inventory;
  for (const auto& file_path : maybe_files) {
    auto maybe_rel = Relative(file_path, cache_root_path_);
    if (!maybe_rel) {
      continue;
    }
    std::string rel_path = std::move(*maybe_rel);

    std::vector<absl::string_view> parts = absl::StrSplit(rel_path, '/');
    if (parts.size() != 3) {
      continue;
    }

    absl::string_view model_id = parts[0];
    absl::string_view content_hash_str = parts[1];
    absl::string_view config_hash_str = parts[2];

    size_t last_dot = config_hash_str.find_last_of('.');
    if (last_dot != absl::string_view::npos) {
      config_hash_str = config_hash_str.substr(0, last_dot);
    }

    uint64_t content_hash = 0;
    uint64_t config_hash = 0;

    if (!absl::SimpleAtoi(content_hash_str, &content_hash) ||
        !absl::SimpleAtoi(config_hash_str, &config_hash)) {
      continue;
    }

    LITERT_ASSIGN_OR_RETURN(size_t size, Size(file_path));
    LITERT_ASSIGN_OR_RETURN(auto mtime, GetLastWriteTime(file_path));

    inventory.push_back({
        .path = file_path,
        .size = size,
        .last_modified = mtime,
        .model_id = std::string(model_id),
        .content_hash = content_hash,
        .config_hash = config_hash,
    });
  }

  // Return the inventory.
  return inventory;
}

}  // namespace litert::internal
