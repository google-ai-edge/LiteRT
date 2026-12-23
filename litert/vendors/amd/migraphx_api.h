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

#ifndef LITERT_VENDORS_AMD_MIGRAPHX_API_H_
#define LITERT_VENDORS_AMD_MIGRAPHX_API_H_

// Runtime-loaded subset of the MIGraphX C API (migraphx/migraphx.h). Loading
// with dlopen keeps ROCm out of the link line so the vendor libraries load on
// hosts without MIGraphX.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "litert/c/litert_model_types.h"

namespace amd::mgx {

using Handle = void*;
using CHandle = const void*;

constexpr int kSuccess = 0;  // migraphx_status_success

// migraphx_shape_datatype_t values shift between releases, so they are probed
// at load time. -1 marks a type the loaded release does not have (the fp8 and
// bf16 types are newer).
struct TypeMap {
  int k_bool = -1, k_half = -1, k_float = -1, k_int8 = -1, k_uint8 = -1,
      k_int32 = -1, k_int64 = -1;
  int k_double = -1, k_uint16 = -1, k_int16 = -1, k_uint32 = -1, k_uint64 = -1,
      k_fp8e4m3fn = -1, k_fp8e5m2 = -1, k_bf16 = -1;
};

#define AMD_MGX_API(X)                                             \
  X(shape_create, (Handle*, int, size_t*, size_t))                 \
  X(shape_destroy, (Handle))                                       \
  X(shape_bytes, (size_t*, CHandle))                               \
  X(shape_standard, (bool*, CHandle))                              \
  X(argument_create, (Handle*, CHandle, void*))                    \
  X(argument_destroy, (Handle))                                    \
  X(argument_buffer, (char**, CHandle))                            \
  X(argument_shape, (CHandle*, CHandle))                           \
  X(program_create, (Handle*))                                     \
  X(program_destroy, (Handle))                                     \
  X(program_get_main_module, (Handle*, Handle))                    \
  X(module_add_parameter, (Handle*, Handle, const char*, CHandle)) \
  X(module_add_literal, (Handle*, Handle, CHandle, const char*))   \
  X(module_add_instruction, (Handle*, Handle, Handle, Handle))     \
  X(module_add_return, (Handle*, Handle, Handle))                  \
  X(instruction_destroy, (Handle))                                 \
  X(instructions_create, (Handle*, const CHandle*, size_t))        \
  X(instructions_destroy, (Handle))                                \
  X(operation_create, (Handle*, const char*, const char*, ...))    \
  X(operation_destroy, (Handle))                                   \
  X(target_create, (Handle*, const char*))                         \
  X(target_destroy, (Handle))                                      \
  X(compile_options_create, (Handle*))                             \
  X(compile_options_destroy, (Handle))                             \
  X(compile_options_set_offload_copy, (Handle, bool))              \
  X(program_compile, (Handle, Handle, Handle))                     \
  X(program_get_parameter_shapes, (Handle*, Handle))               \
  X(program_get_output_shapes, (Handle*, Handle))                  \
  X(program_parameter_shapes_size, (size_t*, Handle))              \
  X(program_parameter_shapes_get, (CHandle*, Handle, const char*)) \
  X(program_parameter_shapes_names, (const char**, Handle))        \
  X(program_parameter_shapes_destroy, (Handle))                    \
  X(shapes_size, (size_t*, Handle))                                \
  X(shapes_get, (CHandle*, Handle, size_t))                        \
  X(shapes_destroy, (Handle))                                      \
  X(program_parameters_create, (Handle*))                          \
  X(program_parameters_add, (Handle, const char*, CHandle))        \
  X(program_parameters_destroy, (Handle))                          \
  X(program_run, (Handle*, Handle, Handle))                        \
  X(arguments_size, (size_t*, Handle))                             \
  X(arguments_get, (CHandle*, Handle, size_t))                     \
  X(arguments_destroy, (Handle))                                   \
  X(file_options_create, (Handle*))                                \
  X(file_options_destroy, (Handle))                                \
  X(save, (Handle, const char*, Handle))                           \
  X(load, (Handle*, const char*, Handle))

// Entry points the library may lack; their members stay nullptr when it does.
#define AMD_MGX_OPTIONAL_API(X)                                                \
  X(program_run_async, (Handle*, Handle, Handle, void*, const char*))          \
  X(quantize_fp16, (Handle)) /* program -> FP16 compute, all ops */            \
  X(quantize_op_names_create, (Handle*))                                       \
  X(quantize_op_names_destroy, (Handle))                                       \
  X(quantize_op_names_add, (Handle, const char*))                              \
  X(quantize_fp16_with_op_names, (Handle, Handle))                             \
  /* Experimental custom operators (amd_int4_gemv). Callback parameters are */ \
  /* passed as void*; see amd_int4_gemv_op.cc for the real signatures. */      \
  X(experimental_custom_op_create,                                             \
    (Handle*, void*, void*, void*, const char*, const char*))                  \
  X(experimental_custom_op_destroy, (Handle))                                  \
  X(experimental_custom_op_set_compute, (Handle, void*))                       \
  X(experimental_custom_op_set_compute_shape, (Handle, void*))                 \
  X(experimental_custom_op_set_output_alias, (Handle, void*))                  \
  X(experimental_custom_op_set_runs_on_offload_target, (Handle, void*))        \
  X(experimental_custom_op_register, (Handle))                                 \
  X(context_get_queue, (void**, Handle))                                       \
  X(argument_assign_to, (Handle, CHandle))                                     \
  X(shape_assign_to, (Handle, CHandle))                                        \
  X(shape_lengths, (const size_t**, size_t*, CHandle))                         \
  X(shape_strides, (const size_t**, size_t*, CHandle))                         \
  X(shape_type, (int*, CHandle))                                               \
  X(module_add_allocation, (Handle*, Handle, CHandle))                         \
  X(shape_create_with_strides, (Handle*, int, size_t*, size_t, size_t*, size_t))

// Each member `name` is the C function `migraphx_<name>`; all return
// migraphx_status.
struct Api {
#define AMD_MGX_DECLARE(name, args) int(*name) args = nullptr;
  AMD_MGX_API(AMD_MGX_DECLARE)
  AMD_MGX_OPTIONAL_API(AMD_MGX_DECLARE)
#undef AMD_MGX_DECLARE
  TypeMap types;
  void* handle = nullptr;  // the loaded libmigraphx_c, for symbol lookups (HIP)
};

// Loads MIGraphX once per process. Search order: $LITERT_AMD_MIGRAPHX_LIB, then
// the system loader, then /opt/rocm/lib. Returns nullptr on failure; see
// ApiError().
const Api* GetApi();
const std::string& ApiError();

// File name of the MIGraphX core library the loaded libmigraphx_c is linked
// to, for example "libmigraphx.so.2016000" (MIGraphX 2.16.0). The C API has no
// version query, but the core library's soname carries the version. Empty if
// MIGraphX is not loaded.
std::string LibraryVersion();

// Owns a MIGraphX handle and releases it with the matching *_destroy function.
class Owned {
 public:
  using Deleter = int (*)(Handle);
  explicit Owned(Deleter deleter = nullptr) : deleter_(deleter) {}
  Owned(Owned&& o) noexcept : handle_(o.handle_), deleter_(o.deleter_) {
    o.handle_ = nullptr;
  }
  Owned& operator=(Owned&& o) noexcept {
    if (this != &o) {
      Reset();
      handle_ = o.handle_;
      deleter_ = o.deleter_;
      o.handle_ = nullptr;
    }
    return *this;
  }
  Owned(const Owned&) = delete;
  Owned& operator=(const Owned&) = delete;
  ~Owned() { Reset(); }

  Handle get() const { return handle_; }
  explicit operator bool() const { return handle_ != nullptr; }
  Handle* out() {  // for `api.xxx_create(owned.out(), ...)`
    Reset();
    return &handle_;
  }
  Handle Release() {
    Handle h = handle_;
    handle_ = nullptr;
    return h;
  }

 private:
  void Reset() {
    if (handle_ && deleter_) deleter_(handle_);
    handle_ = nullptr;
  }
  Handle handle_ = nullptr;
  Deleter deleter_ = nullptr;
};

bool ToMigraphxType(const Api& api, LiteRtElementType type, int* out);

// The value of MIGraphX's C++ shape::type_t, which operator attributes such as
// convert's "target_type" use. It is not the C enum value: the C enum has
// tuple_type (and on newer releases fp4x2_type) in front of bool_type, which is
// 0 in shape::type_t, and the other types keep the C enum's order.
bool ToMigraphxTypeIndex(const Api& api, LiteRtElementType type, int* out);

// Packed (standard strides) shape for a statically shaped LiteRT tensor.
bool MakeShapeStrided(const Api& api, LiteRtElementType type,
                      const int32_t* dims, const int64_t* strides, int rank,
                      Owned* shape);
bool MakeShape(const Api& api, LiteRtElementType type, const int32_t* dims,
               int rank, Owned* shape);

// MIGraphX only saves/loads through file paths, so these round-trip via an
// unlinked temp file.
bool SaveProgram(const Api& api, Handle program, std::string* blob);
bool LoadProgram(const Api& api, std::string_view blob, Owned* program);

}  // namespace amd::mgx

#endif  // LITERT_VENDORS_AMD_MIGRAPHX_API_H_
