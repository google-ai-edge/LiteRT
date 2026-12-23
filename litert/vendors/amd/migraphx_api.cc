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

#include "litert/vendors/amd/migraphx_api.h"

#include <dlfcn.h>
#include <link.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/amd_int4_gemv_op.h"
#include "litert/vendors/amd/amd_kv_ops.h"

namespace amd::mgx {
namespace {

struct Loaded {
  Api api;
  std::string error;
  bool ok = false;
};

size_t ProbeBytes(const Api& api, int type) {
  size_t len = 1;
  Owned shape(api.shape_destroy);
  if (api.shape_create(shape.out(), type, &len, 1) != kSuccess) return 0;
  size_t bytes = 0;
  if (api.shape_bytes(&bytes, shape.get()) != kSuccess) return 0;
  return bytes;
}

bool ResolveTypes(Api& api) {
  struct Layout {
    int b, h, f, d, u8, i8, i32, i64;
  };
  // Without/with fp4x2_type inserted after tuple_type in
  // migraphx_shape_datatype_t.
  static const Layout kLayouts[] = {{2, 3, 4, 5, 6, 7, 10, 11},
                                    {1, 2, 3, 4, 5, 6, 9, 10}};
  for (const Layout& l : kLayouts) {
    if (ProbeBytes(api, l.f) == 4 && ProbeBytes(api, l.h) == 2 &&
        ProbeBytes(api, l.d) == 8 && ProbeBytes(api, l.b) == 1 &&
        ProbeBytes(api, l.u8) == 1 && ProbeBytes(api, l.i8) == 1 &&
        ProbeBytes(api, l.i32) == 4 && ProbeBytes(api, l.i64) == 8) {
      api.types = {l.b, l.h, l.f, l.i8, l.u8, l.i32, l.i64};
      // The rest of shape::type_t follows int64: uint32, uint64, fp8e4m3fnuz,
      // fp8e4m3fn, fp8e5m2, bf16. A type the release lacks fails the probe
      // (shape_create rejects it) and stays -1.
      auto probe = [&](int type, size_t bytes) {
        return ProbeBytes(api, type) == bytes ? type : -1;
      };
      api.types.k_double = l.d;
      api.types.k_uint16 = probe(l.u8 + 2, 2);
      api.types.k_int16 = probe(l.u8 + 3, 2);
      api.types.k_uint32 = probe(l.i64 + 1, 4);
      api.types.k_uint64 = probe(l.i64 + 2, 8);
      api.types.k_fp8e4m3fn = probe(l.i64 + 4, 1);
      api.types.k_fp8e5m2 = probe(l.i64 + 5, 1);
      api.types.k_bf16 = probe(l.i64 + 6, 2);
      return true;
    }
  }
  return false;
}

void* OpenLibrary(std::string* tried) {
  std::vector<std::string> names;
  if (const char* env = GetEnv("LITERT_AMD_MIGRAPHX_LIB"); env && *env) {
    names.push_back(env);
  } else {
    names = {"libmigraphx_c.so.3", "libmigraphx_c.so",
             "/opt/rocm/lib/libmigraphx_c.so.3",
             "/opt/rocm/lib/libmigraphx_c.so"};
  }
  for (const std::string& n : names) {
    if (void* h = dlopen(n.c_str(), RTLD_NOW | RTLD_LOCAL)) return h;
    *tried += " " + n;
  }
  return nullptr;
}

Loaded Load() {
  Loaded r;
  std::string tried;
  void* dl = OpenLibrary(&tried);
  if (!dl) {
    r.error = "cannot load libmigraphx_c; tried:" + tried;
    return r;
  }
#define AMD_MGX_RESOLVE(name, args)                                         \
  r.api.name =                                                              \
      reinterpret_cast<decltype(r.api.name)>(dlsym(dl, "migraphx_" #name)); \
  if (!r.api.name) {                                                        \
    r.error = "missing symbol migraphx_" #name;                             \
    return r;                                                               \
  }
  AMD_MGX_API(AMD_MGX_RESOLVE)
#undef AMD_MGX_RESOLVE
#define AMD_MGX_RESOLVE_OPTIONAL(name, args) \
  r.api.name =                               \
      reinterpret_cast<decltype(r.api.name)>(dlsym(dl, "migraphx_" #name));
  AMD_MGX_OPTIONAL_API(AMD_MGX_RESOLVE_OPTIONAL)
#undef AMD_MGX_RESOLVE_OPTIONAL
  r.api.handle = dl;
  if (!ResolveTypes(r.api)) {
    r.error = "migraphx_shape_datatype_t layout not recognised";
    return r;
  }
  r.ok = true;
  return r;
}

Loaded& Holder() {
  static Loaded loaded = Load();
  // Optional custom GPU operators (the registry keeps a pointer to the final,
  // static Api); a library without the entry points just keeps the generic
  // paths.
  static const bool registered = loaded.ok && RegisterInt4GemvOp(loaded.api);
  static const bool kv_registered = loaded.ok && RegisterKvOps(loaded.api);
  (void)kv_registered;
  (void)registered;
  return loaded;
}

// RAII for the temp file used to move programs in and out of MIGraphX.
struct TempFile {
  std::string path;
  int fd = -1;
  ~TempFile() {
    if (fd >= 0) close(fd);
    if (!path.empty()) unlink(path.c_str());
  }
};

// MIGraphX saves and loads only through paths. Android has no /tmp, and an app
// must point TMPDIR at a directory it can write (e.g. its cache dir).
bool MakeTempFile(TempFile* f) {
  std::vector<std::string> dirs;
  if (const char* dir = GetEnv("TMPDIR"); dir && *dir) dirs.push_back(dir);
#ifdef __ANDROID__
  dirs.push_back("/data/local/tmp");
#endif
  dirs.push_back("/tmp");
  for (const std::string& dir : dirs) {
    const std::string tmpl = dir + "/amd_mgx_XXXXXX.mxr";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = mkstemps(buf.data(), 4);
    if (fd < 0) continue;
    f->fd = fd;
    f->path = buf.data();
    return true;
  }
  return false;
}

}  // namespace

const Api* GetApi() {
  Loaded& h = Holder();
  return h.ok ? &h.api : nullptr;
}

const std::string& ApiError() { return Holder().error; }

std::string LibraryVersion() {
  if (!GetApi()) return "";
  std::string version;
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* data) {
        std::string_view path = info->dlpi_name ? info->dlpi_name : "";
        const size_t slash = path.rfind('/');
        const std::string_view name =
            slash == std::string_view::npos ? path : path.substr(slash + 1);
        if (name.rfind("libmigraphx.so", 0) != 0) return 0;
        *static_cast<std::string*>(data) = std::string(name);
        return 1;
      },
      &version);
  return version;
}

bool ToMigraphxType(const Api& api, LiteRtElementType type, int* out) {
  switch (type) {
    case kLiteRtElementTypeBool:
      *out = api.types.k_bool;
      return true;
    case kLiteRtElementTypeFloat16:
      *out = api.types.k_half;
      return true;
    case kLiteRtElementTypeFloat32:
      *out = api.types.k_float;
      return true;
    case kLiteRtElementTypeInt8:
      *out = api.types.k_int8;
      return true;
    case kLiteRtElementTypeUInt8:
      *out = api.types.k_uint8;
      return true;
    case kLiteRtElementTypeInt32:
      *out = api.types.k_int32;
      return true;
    case kLiteRtElementTypeInt64:
      *out = api.types.k_int64;
      break;
    case kLiteRtElementTypeFloat64:
      *out = api.types.k_double;
      break;
    case kLiteRtElementTypeUInt16:
      *out = api.types.k_uint16;
      break;
    case kLiteRtElementTypeInt16:
      *out = api.types.k_int16;
      break;
    case kLiteRtElementTypeUInt32:
      *out = api.types.k_uint32;
      break;
    case kLiteRtElementTypeUInt64:
      *out = api.types.k_uint64;
      break;
    case kLiteRtElementTypeFloat8E4M3FN:
      *out = api.types.k_fp8e4m3fn;
      break;
    case kLiteRtElementTypeFloat8E5M2:
      *out = api.types.k_fp8e5m2;
      break;
    case kLiteRtElementTypeBFloat16:
      *out = api.types.k_bf16;
      break;
    default:
      return false;  // int4/uint4 have no shape type: they travel packed in
                     // int8/uint8
  }
  return *out >= 0;
}

bool ToMigraphxTypeIndex(const Api& api, LiteRtElementType type, int* out) {
  int c_type = 0;
  if (!ToMigraphxType(api, type, &c_type)) return false;
  *out = c_type - api.types.k_bool;
  return true;
}

bool MakeShape(const Api& api, LiteRtElementType type, const int32_t* dims,
               int rank, Owned* shape) {
  int mgx_type = 0;
  if (!ToMigraphxType(api, type, &mgx_type) || rank < 1 ||
      rank > LITERT_TENSOR_MAX_RANK) {
    return false;
  }
  size_t lengths[LITERT_TENSOR_MAX_RANK];
  for (int i = 0; i < rank; ++i) {
    if (dims[i] < 0) return false;
    lengths[i] = static_cast<size_t>(dims[i]);
  }
  return api.shape_create(shape->out(), mgx_type, lengths,
                          static_cast<size_t>(rank)) == kSuccess;
}

bool MakeShapeStrided(const Api& api, LiteRtElementType type,
                      const int32_t* dims, const int64_t* strides, int rank,
                      Owned* shape) {
  int mgx_type = 0;
  if (!api.shape_create_with_strides || !ToMigraphxType(api, type, &mgx_type) ||
      rank < 1 || rank > LITERT_TENSOR_MAX_RANK) {
    return false;
  }
  size_t lengths[LITERT_TENSOR_MAX_RANK], st[LITERT_TENSOR_MAX_RANK];
  for (int i = 0; i < rank; ++i) {
    if (dims[i] < 0 || strides[i] < 0) return false;
    lengths[i] = static_cast<size_t>(dims[i]);
    st[i] = static_cast<size_t>(strides[i]);
  }
  return api.shape_create_with_strides(shape->out(), mgx_type, lengths,
                                       static_cast<size_t>(rank), st,
                                       static_cast<size_t>(rank)) == kSuccess;
}

bool SaveProgram(const Api& api, Handle program, std::string* blob) {
  TempFile tmp;
  if (!MakeTempFile(&tmp)) return false;
  Owned options(api.file_options_destroy);
  if (api.file_options_create(options.out()) != kSuccess) return false;
  if (api.save(program, tmp.path.c_str(), options.get()) != kSuccess)
    return false;
  std::ifstream in(tmp.path, std::ios::binary);
  if (!in) return false;
  blob->assign(std::istreambuf_iterator<char>(in),
               std::istreambuf_iterator<char>());
  return !blob->empty();
}

bool LoadProgram(const Api& api, std::string_view blob, Owned* program) {
  TempFile tmp;
  if (!MakeTempFile(&tmp)) return false;
  size_t off = 0;
  while (off < blob.size()) {
    const ssize_t n = write(tmp.fd, blob.data() + off, blob.size() - off);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  Owned options(api.file_options_destroy);
  if (api.file_options_create(options.out()) != kSuccess) return false;
  return api.load(program->out(), tmp.path.c_str(), options.get()) == kSuccess;
}

}  // namespace amd::mgx
