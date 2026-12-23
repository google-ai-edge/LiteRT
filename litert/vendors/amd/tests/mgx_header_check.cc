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

// Compile-time conformance check of migraphx_api.h against the real
// <migraphx/migraphx.h>. Build it with -DMIGRAPHX_INCLUDE_DIR=<rocm>/include; a
// failed static_assert means the dlopen declarations no longer match the
// installed MIGraphX C API.

#include <migraphx/migraphx.h>

#include <array>
#include <cstddef>
#include <type_traits>

#include "litert/vendors/amd/migraphx_api.h"

namespace {

using amd::mgx::CHandle;
using amd::mgx::Handle;

template <class T>
constexpr int Depth() {
  using U = std::remove_cv_t<T>;
  if constexpr (std::is_pointer_v<U>)
    return 1 + Depth<std::remove_pointer_t<U>>();
  else
    return 0;
}

// Pointer depth for pointers; a scalar class otherwise (bool / size_t /
// int-or-enum).
template <class T>
constexpr int Kind() {
  using U = std::remove_cv_t<T>;
  if constexpr (std::is_pointer_v<U>)
    return 10 * Depth<U>();
  else if constexpr (std::is_same_v<U, bool>)
    return 1;
  else if constexpr (std::is_same_v<U, size_t>)
    return 2;
  else if constexpr (std::is_enum_v<U> || std::is_same_v<U, int>)
    return 3;
  else
    return 0;
}

template <class R, class... A>
constexpr auto Kinds(R (*)(A...)) {
  return std::array<int, sizeof...(A) + 1>{Kind<R>(), Kind<A>()...};
}
template <class R, class... A>
constexpr auto Kinds(R (*)(A...,
                           ...)) {  // trailing -1 marks a variadic function
  return std::array<int, sizeof...(A) + 2>{Kind<R>(), Kind<A>()..., -1};
}

#define AMD_MGX_CHECK(name, args)                                          \
  static_assert(                                                           \
      Kinds(&migraphx_##name) == Kinds(static_cast<int(*) args>(nullptr)), \
      "signature mismatch: migraphx_" #name);
AMD_MGX_API(AMD_MGX_CHECK)
AMD_MGX_OPTIONAL_API(AMD_MGX_CHECK)
#undef AMD_MGX_CHECK

// The data-type enum shifts between releases; the loader probes for one of
// these two layouts.
constexpr bool kLayoutWithFp4x2 =
    migraphx_shape_bool_type == 2 && migraphx_shape_half_type == 3 &&
    migraphx_shape_float_type == 4 && migraphx_shape_uint8_type == 6 &&
    migraphx_shape_int8_type == 7 && migraphx_shape_int32_type == 10 &&
    migraphx_shape_int64_type == 11;
constexpr bool kLayoutWithoutFp4x2 =
    migraphx_shape_bool_type == 1 && migraphx_shape_half_type == 2 &&
    migraphx_shape_float_type == 3 && migraphx_shape_uint8_type == 5 &&
    migraphx_shape_int8_type == 6 && migraphx_shape_int32_type == 9 &&
    migraphx_shape_int64_type == 10;
static_assert(
    kLayoutWithFp4x2 || kLayoutWithoutFp4x2,
    "migraphx_shape_datatype_t is not one of the layouts probed by the HAL");
static_assert(migraphx_status_success == amd::mgx::kSuccess,
              "status code mismatch");
// ResolveTypes probes these at fixed offsets from uint8 and int64.
static_assert(
    migraphx_shape_double_type == migraphx_shape_float_type + 1 &&
        migraphx_shape_uint16_type == migraphx_shape_uint8_type + 2 &&
        migraphx_shape_int16_type == migraphx_shape_uint8_type + 3 &&
        migraphx_shape_uint32_type == migraphx_shape_int64_type + 1 &&
        migraphx_shape_uint64_type == migraphx_shape_int64_type + 2 &&
        migraphx_shape_fp8e4m3fn_type == migraphx_shape_int64_type + 4 &&
        migraphx_shape_fp8e5m2_type == migraphx_shape_int64_type + 5 &&
        migraphx_shape_bf16_type == migraphx_shape_int64_type + 6,
    "migraphx_shape_datatype_t order differs from the HAL's probe offsets");

}  // namespace
