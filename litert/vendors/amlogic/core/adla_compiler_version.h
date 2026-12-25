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

#ifndef ODML_LITERT_LITERT_VENDORS_AMLOGIC_CORE_ADLA_COMPILER_VERSION_H_
#define ODML_LITERT_LITERT_VENDORS_AMLOGIC_CORE_ADLA_COMPILER_VERSION_H_

#include <cstddef>
#include <cstdint>
#include <string>

/// @file
/// @brief Read compiler3 ADLA compiler_options from an in-memory loadable.

struct AdlaCompilerVersion {
  uint8_t major = 0;
  uint8_t minor = 0;
  uint8_t patch = 0;
  std::string branch;
  std::string commit;
};

struct Nnsdk2Version {
  uint8_t major = 0;
  uint8_t minor = 0;
  uint8_t patch = 0;
};

enum class AdlaNnsdkMatchResult {
  kCompatible,
  kOldAdlaAllowed,
  kNewerNnsdkAllowed,
  kUnsupportedNnsdk,
  kIncompatibleAdla,
};

/**
 * @brief Parse compiler_options.compiler_version from an ADLA buffer.
 * @param data ADLA FlatBuffer bytes.
 * @param size Buffer length.
 * @param[out] version Receives major.minor.patch plus branch/commit.
 * @return true on success. compiler3 loadables must carry compiler_options.
 */
bool ParseAdlaCompilerVersion(const void* data, size_t size,
                              AdlaCompilerVersion* version);

/**
 * @brief Parse major.minor.patch from an NNSDK2 version string.
 * @param sdk2_api_version Example: "NNSDK2 Version: v1.1.0, 2026.09".
 * @param[out] version Receives 1.1.0 from that string.
 * @return true if three numeric fields were found.
 */
bool ParseNnsdk2Version(const char* sdk2_api_version, Nnsdk2Version* version);

/**
 * @brief Match NNSDK 1.1.0 against ADLA compiler 3.6.x / 3.5.3.
 * @note Perfect match is NNSDK 1.1.0 + ADLA 3.6.x (including 3.6.0 and
 *       3.6.1). NNSDK newer than 1.1.0 (for example 1.2.0 / 1.3.0) is
 *       allowed with kNewerNnsdkAllowed. ADLA 3.5.3 is allowed with
 *       kOldAdlaAllowed. ADLA newer than 3.6.x is kIncompatibleAdla until
 *       dispatch is updated. NNSDK older than 1.1.0 is kUnsupportedNnsdk.
 */
AdlaNnsdkMatchResult CheckAdlaNnsdkCompatibility(
    const Nnsdk2Version& nnsdk, const AdlaCompilerVersion& adla);

#endif  // ODML_LITERT_LITERT_VENDORS_AMLOGIC_CORE_ADLA_COMPILER_VERSION_H_
