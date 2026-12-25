// Copyright 2026 Amlogic, Inc.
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

#include "litert/vendors/amlogic/core/adla_compiler_version.h"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "litert/vendors/amlogic/core/adla_version_generated.h"

namespace {

constexpr uint8_t kSupportedNnsdkMajor = 1;
constexpr uint8_t kSupportedNnsdkMinor = 1;
constexpr uint8_t kSupportedNnsdkPatch = 0;
constexpr uint8_t kSupportedAdlaMajor = 3;
constexpr uint8_t kSupportedAdlaMinor = 6;
constexpr uint8_t kOldAdlaMajor = 3;
constexpr uint8_t kOldAdlaMinor = 5;
constexpr uint8_t kOldAdlaPatch = 3;

std::string FlatStringOrEmpty(const flatbuffers::String* str) {
  return str != nullptr ? str->str() : std::string();
}

bool SameVersion(uint8_t major, uint8_t minor, uint8_t patch,
                 uint8_t expect_major, uint8_t expect_minor,
                 uint8_t expect_patch) {
  return major == expect_major && minor == expect_minor && patch == expect_patch;
}

int CompareVersion(uint8_t major, uint8_t minor, uint8_t patch,
                   uint8_t expect_major, uint8_t expect_minor,
                   uint8_t expect_patch) {
  if (major != expect_major) {
    return major < expect_major ? -1 : 1;
  }
  if (minor != expect_minor) {
    return minor < expect_minor ? -1 : 1;
  }
  if (patch != expect_patch) {
    return patch < expect_patch ? -1 : 1;
  }
  return 0;
}

}  // namespace

bool ParseAdlaCompilerVersion(const void* data, size_t size,
                              AdlaCompilerVersion* version) {
  if (data == nullptr || version == nullptr || size == 0) {
    return false;
  }
  *version = AdlaCompilerVersion{};

  const auto* buf = static_cast<const uint8_t*>(data);
  if (!adla::loadable::ModelBufferHasIdentifier(buf)) {
    return false;
  }

  flatbuffers::Verifier::Options opts;
  opts.max_size = size + 1;
  opts.max_tables = 10000000;
  opts.max_depth = 128;
  opts.check_alignment = true;
  flatbuffers::Verifier verifier(buf, size, opts);
  if (!adla::loadable::VerifyModelBuffer(verifier)) {
    return false;
  }

  const auto* model = adla::loadable::GetModel(buf);
  if (model == nullptr) {
    return false;
  }
  const auto* options = model->compiler_options();
  if (options == nullptr) {
    return false;
  }

  const uint32_t packed = options->compiler_version();
  version->major = static_cast<uint8_t>((packed >> 16) & 0xFF);
  version->minor = static_cast<uint8_t>((packed >> 8) & 0xFF);
  version->patch = static_cast<uint8_t>(packed & 0xFF);
  version->branch = FlatStringOrEmpty(options->branch());
  version->commit = FlatStringOrEmpty(options->commit());
  return true;
}

bool ParseNnsdk2Version(const char* sdk2_api_version, Nnsdk2Version* version) {
  if (sdk2_api_version == nullptr || version == nullptr) {
    return false;
  }
  *version = Nnsdk2Version{};

  const char* p = sdk2_api_version;
  while (*p != '\0') {
    if ((*p == 'v' || *p == 'V') &&
        std::isdigit(static_cast<unsigned char>(p[1]))) {
      ++p;
      break;
    }
    ++p;
  }
  if (*p == '\0') {
    p = sdk2_api_version;
    while (*p != '\0' && !std::isdigit(static_cast<unsigned char>(*p))) {
      ++p;
    }
  }

  unsigned major = 0;
  unsigned minor = 0;
  unsigned patch = 0;
  if (std::sscanf(p, "%u.%u.%u", &major, &minor, &patch) != 3) {
    return false;
  }
  if (major > 255 || minor > 255 || patch > 255) {
    return false;
  }
  version->major = static_cast<uint8_t>(major);
  version->minor = static_cast<uint8_t>(minor);
  version->patch = static_cast<uint8_t>(patch);
  return true;
}

AdlaNnsdkMatchResult CheckAdlaNnsdkCompatibility(
    const Nnsdk2Version& nnsdk, const AdlaCompilerVersion& adla) {
  const int nnsdk_cmp =
      CompareVersion(nnsdk.major, nnsdk.minor, nnsdk.patch, kSupportedNnsdkMajor,
                     kSupportedNnsdkMinor, kSupportedNnsdkPatch);
  if (nnsdk_cmp < 0) {
    return AdlaNnsdkMatchResult::kUnsupportedNnsdk;
  }

  // Any 3.6.x patch is accepted, including 3.6.0 and 3.6.1. 3.7.0 and
  // newer need a dispatch update before they can load.
  if (adla.major > kSupportedAdlaMajor ||
      (adla.major == kSupportedAdlaMajor &&
       adla.minor > kSupportedAdlaMinor)) {
    return AdlaNnsdkMatchResult::kIncompatibleAdla;
  }

  const bool current_adla = adla.major == kSupportedAdlaMajor &&
                            adla.minor == kSupportedAdlaMinor;
  const bool old_adla =
      SameVersion(adla.major, adla.minor, adla.patch, kOldAdlaMajor,
                  kOldAdlaMinor, kOldAdlaPatch);
  if (!current_adla && !old_adla) {
    return AdlaNnsdkMatchResult::kIncompatibleAdla;
  }

  if (nnsdk_cmp > 0) {
    return AdlaNnsdkMatchResult::kNewerNnsdkAllowed;
  }
  if (old_adla) {
    return AdlaNnsdkMatchResult::kOldAdlaAllowed;
  }
  return AdlaNnsdkMatchResult::kCompatible;
}
