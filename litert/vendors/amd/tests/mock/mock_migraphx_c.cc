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

// In-process stand-in for libmigraphx_c so the backend can be exercised without
// ROCm. It implements only the C API subset used by the AMD vendor backend,
// with fp32 reference execution. "ref" compiles everywhere; "gpu" fails with
// migraphx_status_unknown_target unless MIGRAPHX_MOCK_GPU is set (it then still
// runs on the CPU).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#define MOCK_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr int kOk = 0, kBadParam = 1, kUnknownTarget = 3, kUnknownError = 4;

// Same numbering as a ROCm release that has fp4x2_type after tuple_type.
constexpr int kTypeFloat = 4;
constexpr int kTypeInt32 =
    10;  // evaluated as float: exact for the small index values used
// 2 bool, 3 half, 4 float, 5 double, 6 uint8, 7 int8, 8 uint16, 9 int16, 10
// int32, 11 int64, 12 uint32, 13 uint64, 14 fp8e4m3fnuz, 15 fp8e4m3fn, 16
// fp8e5m2, 17 bf16. convert's target_type is this value minus 2 (MIGraphX's
// shape::type_t).
constexpr int kTypeBool = 2;
size_t TypeSize(int t) {
  switch (t) {
    case 2:
    case 6:
    case 7:
    case 14:
    case 15:
    case 16:
      return 1;
    case 3:
    case 8:
    case 9:
    case 17:
      return 2;
    case 4:
    case 10:
    case 12:
      return 4;
    case 5:
    case 11:
    case 13:
      return 8;
    default:
      return 0;
  }
}

std::atomic<int> g_live{0};  // handles the caller still has to destroy
std::atomic<int> g_runs{0};  // successful migraphx_program_run calls
std::atomic<int> g_async_runs{
    0};  // of which through migraphx_program_run_async

template <class T, class... A>
T* New(A&&... a) {
  ++g_live;
  return new T(std::forward<A>(a)...);
}
template <class T>
int Delete(T* p) {
  if (p) {
    --g_live;
    delete p;
  }
  return kOk;
}

struct Shape {
  int type = 0;
  std::vector<size_t> lens;
  size_t elements() const {
    size_t n = 1;
    for (size_t l : lens) n *= l;
    return n;
  }
  size_t bytes() const { return elements() * TypeSize(type); }
};

struct Argument {
  Shape shape;
  char* data = nullptr;
  std::vector<char> storage;
};

enum Kind { kParam, kLiteral, kOp, kReturn };

struct Instr {
  int kind = kParam;
  std::string name;
  std::string
      attrs;  // operator attributes as passed to migraphx_operation_create
  Shape shape;
  std::vector<char> literal;
  std::vector<int> args;
};

struct Program;
struct Module {
  Program* program;
};
struct Program {
  std::vector<Instr> instrs;
  bool compiled = false;
  bool output_params = false;  // "gpu" without offload_copy: results go to
                               // "main:#output_<j>" parameters
  std::string target;
  Module main{this};
};
struct InstrRef {
  Program* program;
  int index;
};
struct InstrList {
  std::vector<int> indices;
};
struct Operation {
  std::string name;
  std::string attrs;
};
struct Target {
  std::string name;
};
struct CompileOptions {
  bool offload_copy = false;
};
struct ParamShapes {
  std::vector<std::string> names;
  std::map<std::string, Shape> shapes;
};
struct ShapeList {
  std::vector<Shape> shapes;
};
struct ParamMap {
  std::map<std::string, Argument> params;
};
struct ArgList {
  std::vector<Argument> args;
};
struct FileOptions {
  int unused = 0;
};

// MIGraphX names the output parameters "main:#output_<j>", or
// "main:#output_:<nnnnn>" for several.
std::string OutputParamName(size_t j, size_t count) {
  if (count == 1) return "main:#output_" + std::to_string(j);
  char suffix[16];
  std::snprintf(suffix, sizeof(suffix), "%05zu", j);
  return std::string("main:#output_:") + suffix;
}

bool IsUnary(const std::string& n) {
  return n == "relu" || n == "sigmoid" || n == "tanh" || n == "exp" ||
         n == "log" || n == "sqrt" || n == "rsqrt" || n == "neg" ||
         n == "abs" || n == "sin";
}
bool IsBinary(const std::string& n) {
  return n == "add" || n == "sub" || n == "mul" || n == "div" || n == "max" ||
         n == "min";
}

int AddInstr(Module* m, Instr instr, InstrRef** out) {
  if (!m || !out) return kBadParam;
  m->program->instrs.push_back(std::move(instr));
  *out = New<InstrRef>(
      InstrRef{m->program, static_cast<int>(m->program->instrs.size()) - 1});
  return kOk;
}

float Apply(const std::string& op, float a, float b) {
  if (op == "add") return a + b;
  if (op == "sub") return a - b;
  if (op == "mul") return a * b;
  if (op == "div") return a / b;
  if (op == "max") return std::fmax(a, b);
  if (op == "min") return std::fmin(a, b);
  if (op == "relu") return a > 0.f ? a : 0.f;
  if (op == "sigmoid") return 1.f / (1.f + std::exp(-a));
  if (op == "exp") return std::exp(a);
  if (op == "log") return std::log(a);
  if (op == "sqrt") return std::sqrt(a);
  if (op == "rsqrt") return 1.f / std::sqrt(a);
  if (op == "neg") return -a;
  if (op == "abs") return std::fabs(a);
  if (op == "sin") return std::sin(a);
  return std::tanh(a);
}

// ---- Operators beyond element-wise math: attributes, shape inference and
// reference kernels ----

using Attrs = std::map<std::string, std::vector<int64_t>>;
using Vec = std::vector<float>;

// Parses the relaxed JSON the real API accepts, restricted to integers and
// integer arrays.
bool ParseAttrs(const std::string& s, Attrs* out) {
  size_t i = 0;
  auto ws = [&] {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  };
  auto number = [&](int64_t* v) {
    ws();
    const size_t st = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i == st) return false;
    *v = std::strtoll(s.substr(st, i - st).c_str(), nullptr, 10);
    return true;
  };
  ws();
  if (i == s.size()) return true;
  if (s[i++] != '{') return false;
  for (;;) {
    ws();
    if (i < s.size() && s[i] == '}') return true;
    const size_t st = i;
    while (i < s.size() &&
           (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_'))
      ++i;
    if (i == st) return false;
    const std::string key = s.substr(st, i - st);
    ws();
    if (i >= s.size() || s[i++] != ':') return false;
    ws();
    std::vector<int64_t> v;
    int64_t x = 0;
    if (i < s.size() && s[i] == '[') {
      ++i;
      for (;;) {
        ws();
        if (i < s.size() && s[i] == ']') {
          ++i;
          break;
        }
        if (!number(&x)) return false;
        v.push_back(x);
        ws();
        if (i < s.size() && s[i] == ',') ++i;
      }
    } else {
      if (!number(&x)) return false;
      v.push_back(x);
    }
    (*out)[key] = v;
    ws();
    if (i < s.size() && s[i] == ',') ++i;
  }
}

const std::vector<int64_t>* Attr(const Attrs& a, const char* key) {
  auto it = a.find(key);
  return it == a.end() ? nullptr : &it->second;
}

std::vector<size_t> Strides(const std::vector<size_t>& lens) {
  std::vector<size_t> s(lens.size(), 1);
  for (size_t i = lens.size(); i-- > 1;) s[i - 1] = s[i] * lens[i];
  return s;
}

int64_t Normalize(int64_t axis, size_t rank) {
  const int64_t r = static_cast<int64_t>(rank);
  return axis < 0 ? axis + r : axis;
}

// Padding as {begin..., end...} for `n` spatial dims; accepts n or 2n values
// like MIGraphX.
bool SpatialPadding(const Attrs& a, size_t n, std::vector<int64_t>* pad) {
  const auto* p = Attr(a, "padding");
  if (!p || (p->size() != n && p->size() != 2 * n)) return false;
  *pad = *p;
  if (pad->size() == n) pad->insert(pad->end(), p->begin(), p->end());
  return true;
}

bool WindowSizes(int64_t in, int64_t pad_b, int64_t pad_e, int64_t span,
                 int64_t stride, size_t* out) {
  const int64_t padded = in + pad_b + pad_e - span;
  if (stride < 1 || padded < 0) return false;
  *out = static_cast<size_t>(padded / stride + 1);
  return true;
}

// ---- Operators of the op-coverage pass (custom ops, StableHLO, 3-D
// convolutions, ...) ----

bool IsCoverageUnary(const std::string& n) {
  return n == "floor" || n == "cos" || n == "atan" || n == "not";
}
bool IsCoverageBinary(const std::string& n) {
  return n == "pow" || n == "fmod" || n == "mod" || n == "bitwise_and" ||
         n == "logical_and" || n == "logical_or";
}
bool IsCoverageCompare(const std::string& n) {
  return n == "equal" || n == "less" || n == "greater";
}

// -1: not one of these operators; otherwise whether the shape could be
// inferred.
int InferCoverage(const std::string& op, const Attrs& a,
                  const std::vector<const Shape*>& in, Shape* out) {
  const size_t n = in.size();
  const std::vector<size_t>& lens = in[0]->lens;
  const size_t rank = lens.size();
  auto same = [&](size_t from) {
    for (size_t i = from; i < n; ++i) {
      if (in[i]->lens != in[from]->lens || in[i]->type != in[from]->type)
        return false;
    }
    return true;
  };
  *out = *in[0];
  if (IsCoverageUnary(op)) return n == 1;
  if (IsCoverageBinary(op)) return n == 2 && same(0);
  if (IsCoverageCompare(op)) {
    out->type = kTypeBool;
    return n == 2 && same(0);
  }
  if (op == "where") {
    *out = *in[1];
    return n == 3 && same(1) && in[0]->lens == in[1]->lens;
  }
  if (op == "bit_cast") {
    const auto* t = Attr(a, "target_type");
    if (n != 1 || !t || t->empty()) return 0;
    out->type = static_cast<int>((*t)[0]) + kTypeBool;
    return TypeSize(out->type) == TypeSize(in[0]->type) &&
           (in[0]->type == kTypeFloat || in[0]->type == kTypeInt32) &&
           (out->type == kTypeFloat || out->type == kTypeInt32);
  }
  if (op == "prefix_scan_sum") {
    const auto* ax = Attr(a, "axis");
    return n == 1 && ax && !ax->empty() && Normalize((*ax)[0], rank) >= 0 &&
           Normalize((*ax)[0], rank) < static_cast<int64_t>(rank);
  }
  if (op == "argmax" || op == "argmin") {  // keeps the axis; int64 result
    const auto* ax = Attr(a, "axis");
    const int64_t axis = ax && !ax->empty() ? Normalize((*ax)[0], rank) : -1;
    if (n != 1 || axis < 0 || axis >= static_cast<int64_t>(rank)) return 0;
    out->lens[static_cast<size_t>(axis)] = 1;
    out->type = 11;
    return 1;
  }
  if (op == "reduce_min" || op == "reduce_max") {
    const auto* ax = Attr(a, "axes");
    if (n != 1 || !ax || ax->empty()) return 0;
    for (int64_t v : *ax) {
      const int64_t axis = Normalize(v, rank);
      if (axis < 0 || axis >= static_cast<int64_t>(rank)) return 0;
      out->lens[static_cast<size_t>(axis)] = 1;
    }
    return 1;
  }
  const bool backwards = op == "convolution_backwards";
  if ((op == "convolution" && rank == 5) || backwards) {
    const std::vector<size_t>& w = n == 2 ? in[1]->lens : lens;
    const size_t sd = rank - 2;
    const auto *st = Attr(a, "stride"), *di = Attr(a, "dilation"),
               *g = Attr(a, "group");
    std::vector<int64_t> pad;
    if (n != 2 || rank < 3 || w.size() != rank || !st || st->size() != sd ||
        !di || di->size() != sd || (g && (g->empty() || (*g)[0] != 1)) ||
        !SpatialPadding(a, sd, &pad) || w[backwards ? 0 : 1] != lens[1] ||
        in[1]->type != in[0]->type) {
      return 0;
    }
    out->lens[1] = w[backwards ? 1 : 0];
    for (size_t k = 0; k < sd; ++k) {
      const int64_t span = (*di)[k] * (static_cast<int64_t>(w[2 + k]) - 1) + 1;
      if (backwards) {
        const int64_t size =
            (*st)[k] * (static_cast<int64_t>(lens[2 + k]) - 1) + span - pad[k] -
            pad[sd + k];
        if (size < 1) return 0;
        out->lens[2 + k] = static_cast<size_t>(size);
      } else if (!WindowSizes(static_cast<int64_t>(lens[2 + k]), pad[k],
                              pad[sd + k], span, (*st)[k], &out->lens[2 + k])) {
        return 0;
      }
    }
    return 1;
  }
  return -1;
}

// N-D convolution (group 1) and its transpose. Both pair an input position p
// with an output position q through kernel offset k: the forward input is at q
// * stride - pad + k * dilation, the transpose's output at p * stride - pad + k
// * dilation.
void ConvNd(bool backwards, const Attrs& a, const Shape& xs, const Vec& x,
            const Shape& ws, const Vec& w, const Shape& os, Vec* out) {
  const size_t sd = xs.lens.size() - 2;
  std::vector<int64_t> pad;
  SpatialPadding(a, sd, &pad);
  const std::vector<int64_t>& st = *Attr(a, "stride");
  const std::vector<int64_t>& di = *Attr(a, "dilation");
  const size_t batch = xs.lens[0], in_ch = xs.lens[1], out_ch = os.lens[1];
  const std::vector<size_t> xsp(xs.lens.begin() + 2, xs.lens.end()),
      osp(os.lens.begin() + 2, os.lens.end()),
      ksp(ws.lens.begin() + 2, ws.lens.end());
  auto count = [](const std::vector<size_t>& d) {
    size_t c = 1;
    for (size_t v : d) c *= v;
    return c;
  };
  const size_t xn = count(xsp), on = count(osp), kn = count(ksp);
  const std::vector<size_t>& from = backwards ? xsp : osp;
  const std::vector<size_t>& to = backwards ? osp : xsp;
  std::vector<size_t> pc(sd), kc(sd);
  for (size_t ip = 0; ip < count(from); ++ip) {
    for (size_t d = sd, r = ip; d-- > 0; r /= from[d]) pc[d] = r % from[d];
    for (size_t ik = 0; ik < kn; ++ik) {
      for (size_t d = sd, r = ik; d-- > 0; r /= ksp[d]) kc[d] = r % ksp[d];
      size_t other = 0;
      bool inside = true;
      for (size_t d = 0; d < sd; ++d) {
        const int64_t v = static_cast<int64_t>(pc[d]) * st[d] - pad[d] +
                          static_cast<int64_t>(kc[d]) * di[d];
        if (v < 0 || v >= static_cast<int64_t>(to[d])) inside = false;
        other = other * to[d] + static_cast<size_t>(std::max<int64_t>(v, 0));
      }
      if (!inside) continue;
      const size_t xpos = backwards ? ip : other, opos = backwards ? other : ip;
      for (size_t b = 0; b < batch; ++b)
        for (size_t o = 0; o < out_ch; ++o)
          for (size_t c = 0; c < in_ch; ++c) {
            const size_t wi =
                (backwards ? c * out_ch + o : o * in_ch + c) * kn + ik;
            (*out)[(b * out_ch + o) * on + opos] +=
                x[(b * in_ch + c) * xn + xpos] * w[wi];
          }
    }
  }
}

bool EvalCoverage(const std::string& op, const Attrs& a,
                  const std::vector<const Shape*>& is,
                  const std::vector<const Vec*>& iv, const Shape& os,
                  Vec* out) {
  const size_t n_out = os.elements();
  const Vec& x = *iv[0];
  const std::vector<size_t>& xl = is[0]->lens;
  const size_t rank = xl.size();
  if (IsCoverageUnary(op)) {
    for (size_t k = 0; k < n_out; ++k) {
      const float v = x[k];
      (*out)[k] = op == "floor"  ? std::floor(v)
                  : op == "cos"  ? std::cos(v)
                  : op == "atan" ? std::atan(v)
                                 : v == 0.f;
    }
  } else if (IsCoverageBinary(op) || IsCoverageCompare(op)) {
    const Vec& y = *iv[1];
    for (size_t k = 0; k < n_out; ++k) {
      const float u = x[k], v = y[k];
      float r = 0.f;
      if (op == "pow")
        r = std::pow(u, v);
      else if (op == "fmod")
        r = std::fmod(u, v);
      else if (op == "mod") {  // the sign of the divisor; double keeps int64
                               // operands exact
        double m = std::fmod(static_cast<double>(u), static_cast<double>(v));
        if (m != 0 && (m < 0) != (v < 0)) m += v;
        r = static_cast<float>(m);
      } else if (op == "bitwise_and")
        r = static_cast<float>(static_cast<int64_t>(u) &
                               static_cast<int64_t>(v));
      else if (op == "logical_and")
        r = u != 0.f && v != 0.f;
      else if (op == "logical_or")
        r = u != 0.f || v != 0.f;
      else if (op == "equal")
        r = u == v;
      else if (op == "less")
        r = u < v;
      else
        r = u > v;
      (*out)[k] = r;
    }
  } else if (op == "div" && os.type >= 6 &&
             os.type <= 13) {  // integer division truncates
    for (size_t k = 0; k < n_out; ++k)
      (*out)[k] = std::trunc(x[k] / (*iv[1])[k]);
  } else if (op == "where") {
    for (size_t k = 0; k < n_out; ++k)
      (*out)[k] = x[k] != 0.f ? (*iv[1])[k] : (*iv[2])[k];
  } else if (op == "bit_cast") {
    for (size_t k = 0; k < n_out; ++k) {
      if (os.type == kTypeInt32) {
        int32_t bits = 0;
        std::memcpy(&bits, &x[k], 4);
        (*out)[k] = static_cast<float>(bits);
      } else {
        const int32_t bits = static_cast<int32_t>(x[k]);
        std::memcpy(&(*out)[k], &bits, 4);
      }
    }
  } else if (op == "prefix_scan_sum") {
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    const auto* ex = Attr(a, "exclusive");
    const auto* rev = Attr(a, "reverse");
    const bool exclusive = ex && !ex->empty() && (*ex)[0],
               reverse = rev && !rev->empty() && (*rev)[0];
    const size_t stride = Strides(xl)[axis], dim = xl[axis];
    for (size_t k = 0; k < n_out; ++k) {
      if ((k / stride) % dim != 0)
        continue;  // one scan per line, started at its first element
      float sum = 0.f;
      for (size_t i = 0; i < dim; ++i) {
        const size_t at = k + (reverse ? dim - 1 - i : i) * stride;
        if (exclusive) (*out)[at] = sum;
        sum += x[at];
        if (!exclusive) (*out)[at] = sum;
      }
    }
  } else if (op == "argmax" ||
             op == "argmin") {  // the first extreme index along the axis
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    const size_t stride = Strides(xl)[axis], dim = xl[axis];
    for (size_t k = 0; k < n_out; ++k) {
      const size_t base = (k / stride) * stride * dim + k % stride;
      size_t best = 0;
      for (size_t i = 1; i < dim; ++i) {
        const float v = x[base + i * stride], b = x[base + best * stride];
        if (op == "argmax" ? v > b : v < b) best = i;
      }
      (*out)[k] = static_cast<float>(best);
    }
  } else if (op == "reduce_min" || op == "reduce_max") {
    const bool is_min = op == "reduce_min";
    out->assign(n_out, is_min ? INFINITY : -INFINITY);
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(os.lens);
    for (size_t k = 0; k < x.size(); ++k) {
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        if (os.lens[d] != 1 || xl[d] == 1)
          idx += ((k / xs[d]) % xl[d]) * os_strides[d];
      }
      (*out)[idx] =
          is_min ? std::fmin((*out)[idx], x[k]) : std::fmax((*out)[idx], x[k]);
    }
  } else if ((op == "convolution" && rank == 5) ||
             op == "convolution_backwards") {
    ConvNd(op == "convolution_backwards", a, *is[0], x, *is[1], *iv[1], os,
           out);
  } else {
    return false;
  }
  return true;
}

bool InferShape(const std::string& op, const Attrs& a,
                const std::vector<const Shape*>& in, Shape* out) {
  if (const int known = InferCoverage(op, a, in, out); known >= 0)
    return known == 1;
  const size_t n = in.size();
  *out = *in[0];
  if ((IsUnary(op) && n == 1) || (op == "contiguous" && n == 1)) return true;
  auto same = [&] {
    for (const Shape* s : in) {
      if (s->lens != in[0]->lens || s->type != in[0]->type) return false;
    }
    return true;
  };
  if (IsBinary(op)) return n == 2 && same();
  if (op == "clip") return n == 3 && same();
  const std::vector<size_t>& lens = in[0]->lens;
  const size_t rank = lens.size();
  if (op == "multibroadcast" && n == 1) {
    const auto* o = Attr(a, "out_lens");
    if (!o || o->size() < rank) return false;
    for (size_t i = 0; i < rank; ++i) {
      const size_t from = lens[rank - 1 - i],
                   to = static_cast<size_t>((*o)[o->size() - 1 - i]);
      if (from != to && from != 1) return false;
    }
    out->lens.assign(o->begin(), o->end());
    return true;
  }
  if (op == "broadcast" && n == 1) {
    const auto* o = Attr(a, "out_lens");
    const auto* ax = Attr(a, "axis");
    if (!o || !ax || ax->empty() ||
        static_cast<size_t>((*ax)[0]) + rank > o->size())
      return false;
    for (size_t i = 0; i < rank; ++i) {
      if (lens[i] !=
          static_cast<size_t>((*o)[static_cast<size_t>((*ax)[0]) + i]))
        return false;
    }
    out->lens.assign(o->begin(), o->end());
    return true;
  }
  if (op == "transpose" && n == 1) {
    const auto* p = Attr(a, "permutation");
    if (!p || p->size() != rank) return false;
    std::vector<bool> seen(rank, false);
    for (size_t i = 0; i < rank; ++i) {
      const int64_t d = (*p)[i];
      if (d < 0 || static_cast<size_t>(d) >= rank ||
          seen[static_cast<size_t>(d)])
        return false;
      seen[static_cast<size_t>(d)] = true;
      out->lens[i] = lens[static_cast<size_t>(d)];
    }
    return true;
  }
  if (op == "reshape" && n == 1) {
    const auto* d = Attr(a, "dims");
    if (!d || d->empty()) return false;
    out->lens.clear();
    for (int64_t v : *d) {
      if (v < 1) return false;
      out->lens.push_back(static_cast<size_t>(v));
    }
    return out->elements() == in[0]->elements();
  }
  if (op == "dot" && n == 2) {
    const std::vector<size_t>& b = in[1]->lens;
    if (rank < 2 || b.size() != rank || in[1]->type != in[0]->type ||
        lens[rank - 1] != b[rank - 2])
      return false;
    for (size_t i = 0; i + 2 < rank; ++i) {
      if (lens[i] != b[i]) return false;
    }
    out->lens.back() = b[rank - 1];
    return true;
  }
  if (op == "convolution" && n == 2) {
    const std::vector<size_t>& w = in[1]->lens;
    const auto *st = Attr(a, "stride"), *di = Attr(a, "dilation"),
               *g = Attr(a, "group");
    std::vector<int64_t> pad;
    if (rank != 4 || w.size() != 4 || !st || st->size() != 2 || !di ||
        di->size() != 2 || !g || g->empty() || !SpatialPadding(a, 2, &pad)) {
      return false;
    }
    const size_t groups = static_cast<size_t>((*g)[0]);
    if (groups < 1 || w[1] * groups != lens[1] || w[0] % groups != 0)
      return false;
    out->lens = {lens[0], w[0], 0, 0};
    for (size_t k = 0; k < 2; ++k) {
      const int64_t span = (*di)[k] * (static_cast<int64_t>(w[2 + k]) - 1) + 1;
      if (!WindowSizes(static_cast<int64_t>(lens[2 + k]), pad[k], pad[2 + k],
                       span, (*st)[k], &out->lens[2 + k])) {
        return false;
      }
    }
    return true;
  }
  if (op == "pooling" && n == 1) {
    const auto *st = Attr(a, "stride"), *le = Attr(a, "lengths"),
               *mode = Attr(a, "mode");
    std::vector<int64_t> pad;
    if (rank != 4 || !st || st->size() != 2 || !le || le->size() != 2 ||
        !mode || mode->empty() || ((*mode)[0] != 0 && (*mode)[0] != 1) ||
        !SpatialPadding(a, 2, &pad)) {
      return false;
    }
    for (size_t k = 0; k < 2; ++k) {
      if (!WindowSizes(static_cast<int64_t>(lens[2 + k]), pad[k], pad[2 + k],
                       (*le)[k], (*st)[k], &out->lens[2 + k])) {
        return false;
      }
    }
    return true;
  }
  if (op == "softmax" && n == 1) {
    const auto* ax = Attr(a, "axis");
    return ax && !ax->empty() && Normalize((*ax)[0], rank) >= 0 &&
           Normalize((*ax)[0], rank) < static_cast<int64_t>(rank);
  }
  if (op == "concat") {
    const auto* ax = Attr(a, "axis");
    if (!ax || ax->empty()) return false;
    const int64_t axis = Normalize((*ax)[0], rank);
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) return false;
    out->lens[static_cast<size_t>(axis)] = 0;
    for (const Shape* s : in) {
      if (s->lens.size() != rank || s->type != in[0]->type) return false;
      for (size_t i = 0; i < rank; ++i) {
        if (i != static_cast<size_t>(axis) && s->lens[i] != lens[i])
          return false;
      }
      out->lens[static_cast<size_t>(axis)] +=
          s->lens[static_cast<size_t>(axis)];
    }
    return true;
  }
  if (op == "pad" && n == 1) {
    const auto* pads = Attr(a, "pads");
    if (!pads || pads->size() != 2 * rank) return false;
    for (size_t i = 0; i < rank; ++i) {
      const int64_t b = (*pads)[i], e = (*pads)[rank + i];
      if (b < 0 || e < 0) return false;
      out->lens[i] = lens[i] + static_cast<size_t>(b + e);
    }
    return true;
  }
  if (op == "slice" && n == 1) {
    const auto *ax = Attr(a, "axes"), *st = Attr(a, "starts"),
               *en = Attr(a, "ends");
    if (!ax || !st || !en || ax->size() != st->size() ||
        ax->size() != en->size())
      return false;
    for (size_t i = 0; i < ax->size(); ++i) {
      const int64_t axis = Normalize((*ax)[i], rank);
      if (axis < 0 || axis >= static_cast<int64_t>(rank)) return false;
      const int64_t from = (*st)[i],
                    to = std::min<int64_t>(
                        (*en)[i],
                        static_cast<int64_t>(lens[static_cast<size_t>(axis)]));
      if (from < 0 || to <= from) return false;
      out->lens[static_cast<size_t>(axis)] = static_cast<size_t>(to - from);
    }
    return true;
  }
  if (op == "scatter_none" && n == 3) {
    const auto* ax = Attr(a, "axis");
    const int64_t axis = ax && !ax->empty() ? Normalize((*ax)[0], rank) : -1;
    return axis >= 0 && axis < static_cast<int64_t>(rank) &&
           in[1]->lens == in[2]->lens && in[2]->lens.size() == rank &&
           in[2]->type == in[0]->type;
  }
  if ((op == "reduce_mean" || op == "reduce_sum") && n == 1) {
    const auto* ax = Attr(a, "axes");
    if (!ax || ax->empty()) return false;
    for (int64_t v : *ax) {
      const int64_t axis = Normalize(v, rank);
      if (axis < 0 || axis >= static_cast<int64_t>(rank)) return false;
      out->lens[static_cast<size_t>(axis)] = 1;
    }
    return true;
  }
  if (op == "convert" && n == 1) {
    const auto* t = Attr(a, "target_type");
    if (!t || t->empty() ||
        TypeSize(static_cast<int>((*t)[0]) + kTypeBool) == 0)
      return false;
    out->type = static_cast<int>((*t)[0]) + kTypeBool;
    return true;
  }
  // The zero point of dequantizelinear is optional.
  if ((op == "quantizelinear" && n == 3) ||
      (op == "dequantizelinear" && (n == 2 || n == 3))) {
    if (in[1]->lens != lens || (n == 3 && in[2]->lens != lens)) return false;
    if (op == "quantizelinear") {
      if (in[1]->type != in[0]->type) return false;
      out->type = in[2]->type;
    } else {
      if (n == 3 && in[2]->type != in[0]->type) return false;
      out->type = in[1]->type;
    }
    return true;
  }
  if (op == "unpack_int4" && n == 1) {
    const auto* ax = Attr(a, "axis");
    const int64_t axis = ax && !ax->empty() ? Normalize((*ax)[0], rank) : -1;
    if (axis < 0 || axis >= static_cast<int64_t>(rank) ||
        (in[0]->type != 6 && in[0]->type != 7))
      return false;
    out->lens[static_cast<size_t>(axis)] *= 2;
    return true;
  }
  if (op == "gather" && n == 2) {
    const auto* ax = Attr(a, "axis");
    const int64_t axis = ax && !ax->empty() ? Normalize((*ax)[0], rank) : -1;
    if (axis < 0 || axis >= static_cast<int64_t>(rank) ||
        (in[1]->type != kTypeInt32 && in[1]->type != 11))
      return false;
    out->lens.assign(lens.begin(), lens.begin() + axis);
    out->lens.insert(out->lens.end(), in[1]->lens.begin(), in[1]->lens.end());
    out->lens.insert(out->lens.end(), lens.begin() + axis + 1, lens.end());
    return true;
  }
  return false;
}

float Representable(int type, float v);

// Reference kernels on dense row-major data; `out` has the inferred shape.
void EvalOp(const std::string& op, const Attrs& a,
            const std::vector<const Shape*>& is,
            const std::vector<const Vec*>& iv, const Shape& os, Vec* out) {
  const size_t n_out = os.elements();
  out->assign(n_out, 0.f);
  if (EvalCoverage(op, a, is, iv, os, out)) return;
  const Vec& x = *iv[0];
  const std::vector<size_t>& xl = is[0]->lens;
  const size_t rank = xl.size();
  if (IsUnary(op) || IsBinary(op)) {
    for (size_t k = 0; k < n_out; ++k)
      (*out)[k] = Apply(op, x[k], iv.size() > 1 ? (*iv[1])[k] : 0.f);
  } else if (op == "contiguous" || op == "reshape") {
    *out = x;
  } else if (op == "clip") {
    for (size_t k = 0; k < n_out; ++k)
      (*out)[k] = std::fmin(std::fmax(x[k], (*iv[1])[k]), (*iv[2])[k]);
  } else if (op == "multibroadcast" || op == "broadcast") {
    const std::vector<size_t>& ol = os.lens;
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(ol);
    const size_t offset = op == "broadcast"
                              ? static_cast<size_t>((*Attr(a, "axis"))[0])
                              : ol.size() - rank;
    for (size_t k = 0; k < n_out; ++k) {
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        const size_t coord = (k / os_strides[offset + d]) % ol[offset + d];
        if (xl[d] != 1) idx += coord * xs[d];
      }
      (*out)[k] = x[idx];
    }
  } else if (op == "transpose") {
    const auto& perm = *Attr(a, "permutation");
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(os.lens);
    for (size_t k = 0; k < n_out; ++k) {
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        idx += ((k / os_strides[d]) % os.lens[d]) *
               xs[static_cast<size_t>(perm[d])];
      }
      (*out)[k] = x[idx];
    }
  } else if (op == "dot") {
    const Vec& w = *iv[1];
    const size_t m = xl[rank - 2], kk = xl[rank - 1],
                 nn = is[1]->lens[rank - 1];
    const size_t batches = n_out / (m * nn);
    for (size_t b = 0; b < batches; ++b)
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < nn; ++j) {
          float acc = 0.f;
          for (size_t t = 0; t < kk; ++t)
            acc += x[(b * m + i) * kk + t] * w[(b * kk + t) * nn + j];
          (*out)[(b * m + i) * nn + j] = acc;
        }
  } else if (op == "convolution") {
    const Vec& w = *iv[1];
    const std::vector<size_t>& wl = is[1]->lens;
    std::vector<int64_t> pad;
    SpatialPadding(a, 2, &pad);
    const auto &st = *Attr(a, "stride"), &di = *Attr(a, "dilation");
    const size_t groups = static_cast<size_t>((*Attr(a, "group"))[0]);
    const size_t N = xl[0], C = xl[1], H = xl[2], W = xl[3], O = wl[0],
                 CG = wl[1], KH = wl[2], KW = wl[3];
    const size_t OH = os.lens[2], OW = os.lens[3];
    for (size_t b = 0; b < N; ++b)
      for (size_t o = 0; o < O; ++o)
        for (size_t oy = 0; oy < OH; ++oy)
          for (size_t ox = 0; ox < OW; ++ox) {
            float acc = 0.f;
            const size_t group = o / (O / groups);
            for (size_t c = 0; c < CG; ++c)
              for (size_t ky = 0; ky < KH; ++ky)
                for (size_t kx = 0; kx < KW; ++kx) {
                  const int64_t iy = static_cast<int64_t>(oy) * st[0] - pad[0] +
                                     static_cast<int64_t>(ky) * di[0];
                  const int64_t ix = static_cast<int64_t>(ox) * st[1] - pad[1] +
                                     static_cast<int64_t>(kx) * di[1];
                  if (iy < 0 || iy >= static_cast<int64_t>(H) || ix < 0 ||
                      ix >= static_cast<int64_t>(W))
                    continue;
                  acc += x[((b * C + group * CG + c) * H +
                            static_cast<size_t>(iy)) *
                               W +
                           static_cast<size_t>(ix)] *
                         w[((o * CG + c) * KH + ky) * KW + kx];
                }
            (*out)[((b * O + o) * OH + oy) * OW + ox] = acc;
          }
  } else if (op == "pooling") {
    std::vector<int64_t> pad;
    SpatialPadding(a, 2, &pad);
    const auto &st = *Attr(a, "stride"), &le = *Attr(a, "lengths");
    const bool average = (*Attr(a, "mode"))[0] == 0;
    const size_t NC = xl[0] * xl[1], H = xl[2], W = xl[3], OH = os.lens[2],
                 OW = os.lens[3];
    for (size_t p = 0; p < NC; ++p)
      for (size_t oy = 0; oy < OH; ++oy)
        for (size_t ox = 0; ox < OW; ++ox) {
          float sum = 0.f, best = -INFINITY;
          int count = 0;
          for (int64_t ky = 0; ky < le[0]; ++ky)
            for (int64_t kx = 0; kx < le[1]; ++kx) {
              const int64_t iy = static_cast<int64_t>(oy) * st[0] - pad[0] + ky;
              const int64_t ix = static_cast<int64_t>(ox) * st[1] - pad[1] + kx;
              if (iy < 0 || iy >= static_cast<int64_t>(H) || ix < 0 ||
                  ix >= static_cast<int64_t>(W))
                continue;
              const float v = x[(p * H + static_cast<size_t>(iy)) * W +
                                static_cast<size_t>(ix)];
              sum += v, best = std::fmax(best, v), ++count;
            }
          (*out)[(p * OH + oy) * OW + ox] =
              average ? sum / static_cast<float>(count) : best;
        }
  } else if (op == "softmax") {
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    const std::vector<size_t> xs = Strides(xl);
    for (size_t k = 0; k < n_out; ++k) {
      const size_t coord = (k / xs[axis]) % xl[axis],
                   base = k - coord * xs[axis];
      float mx = -INFINITY, sum = 0.f;
      for (size_t t = 0; t < xl[axis]; ++t)
        mx = std::fmax(mx, x[base + t * xs[axis]]);
      for (size_t t = 0; t < xl[axis]; ++t)
        sum += std::exp(x[base + t * xs[axis]] - mx);
      (*out)[k] = std::exp(x[k] - mx) / sum;
    }
  } else if (op == "concat") {
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    size_t outer = 1, inner = 1;
    for (size_t i = 0; i < axis; ++i) outer *= os.lens[i];
    for (size_t i = axis + 1; i < rank; ++i) inner *= os.lens[i];
    size_t at = 0;
    for (size_t t = 0; t < iv.size(); ++t) {
      const size_t chunk = is[t]->lens[axis] * inner;
      for (size_t o = 0; o < outer; ++o) {
        std::copy_n(
            iv[t]->begin() + static_cast<std::ptrdiff_t>(o * chunk), chunk,
            out->begin() +
                static_cast<std::ptrdiff_t>(o * os.lens[axis] * inner + at));
      }
      at += chunk;
    }
  } else if (op == "pad") {
    const auto& pads = *Attr(a, "pads");
    if (const auto* value = Attr(a, "value"); value && !value->empty()) {
      out->assign(n_out, static_cast<float>(
                             (*value)[0]));  // integer padding values only
    }
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(os.lens);
    for (size_t k = 0; k < x.size(); ++k) {
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        idx += (((k / xs[d]) % xl[d]) + static_cast<size_t>(pads[d])) *
               os_strides[d];
      }
      (*out)[idx] = x[k];
    }
  } else if (op == "slice") {
    std::vector<size_t> begin(rank, 0);
    const auto &ax = *Attr(a, "axes"), &st = *Attr(a, "starts");
    for (size_t i = 0; i < ax.size(); ++i)
      begin[static_cast<size_t>(Normalize(ax[i], rank))] =
          static_cast<size_t>(st[i]);
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(os.lens);
    for (size_t k = 0; k < n_out; ++k) {
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d)
        idx += (((k / os_strides[d]) % os.lens[d]) + begin[d]) * xs[d];
      (*out)[k] = x[idx];
    }
  } else if (op == "scatter_none") {
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    const Vec &indices = *iv[1], &updates = *iv[2];
    const std::vector<size_t>& ul = is[2]->lens;
    const std::vector<size_t> us = Strides(ul), os_strides = Strides(os.lens);
    *out = x;
    for (size_t k = 0; k < updates.size(); ++k) {
      int64_t at = static_cast<int64_t>(indices[k]);
      if (at < 0) at += static_cast<int64_t>(os.lens[axis]);
      if (at < 0 || at >= static_cast<int64_t>(os.lens[axis])) continue;
      size_t dst = 0;
      for (size_t d = 0; d < rank; ++d) {
        dst += (d == axis ? static_cast<size_t>(at) : (k / us[d]) % ul[d]) *
               os_strides[d];
      }
      (*out)[dst] = updates[k];
    }
  } else if (op == "reduce_mean" || op == "reduce_sum") {
    std::vector<bool> reduced(rank, false);
    size_t count = 1;
    for (int64_t v : *Attr(a, "axes")) {
      reduced[static_cast<size_t>(Normalize(v, rank))] = true;
    }
    for (size_t d = 0; d < rank; ++d) count *= reduced[d] ? xl[d] : 1;
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(os.lens);
    for (size_t k = 0; k < x.size(); ++k) {
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        if (!reduced[d]) idx += ((k / xs[d]) % xl[d]) * os_strides[d];
      }
      (*out)[idx] += x[k];
    }
    if (op == "reduce_mean") {
      for (float& v : *out) v /= static_cast<float>(count);
    }
  } else if (op == "convert") {
    for (size_t k = 0; k < n_out; ++k) (*out)[k] = Representable(os.type, x[k]);
  } else if (op == "quantizelinear") {
    // Halves round to even, then saturate to the result type.
    double lo = 0, hi = 0;
    switch (os.type) {
      case 6:
        lo = 0, hi = 255;
        break;
      case 7:
        lo = -128, hi = 127;
        break;
      case 8:
        lo = 0, hi = 65535;
        break;
      case 9:
        lo = -32768, hi = 32767;
        break;
      default:
        lo = -2147483648.0, hi = 2147483647.0;
        break;
    }
    for (size_t k = 0; k < n_out; ++k) {
      const double q =
          std::nearbyint(static_cast<double>(x[k]) / (*iv[1])[k]) + (*iv[2])[k];
      (*out)[k] = static_cast<float>(std::min(hi, std::max(lo, q)));
    }
  } else if (op == "dequantizelinear") {
    for (size_t k = 0; k < n_out; ++k) {
      const auto zero = iv.size() > 2 ? (*iv[2])[k] : 0;
      (*out)[k] = Representable(os.type, (x[k] - zero) * (*iv[1])[k]);
    }
  } else if (op == "unpack_int4") {
    // Two values per byte along `axis`, the low nibble first; int8 nibbles are
    // sign-extended.
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    const std::vector<size_t> xs = Strides(xl), os_strides = Strides(os.lens);
    for (size_t k = 0; k < x.size(); ++k) {
      const int byte = static_cast<int>(x[k]) & 0xff;
      int low = byte & 0xf, high = byte >> 4;
      if (is[0]->type == 7) {
        low = low >= 8 ? low - 16 : low;
        high = high >= 8 ? high - 16 : high;
      }
      size_t idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        const size_t coord = (k / xs[d]) % xl[d];
        idx += (d == axis ? 2 * coord : coord) * os_strides[d];
      }
      (*out)[idx] = static_cast<float>(low);
      (*out)[idx + os_strides[axis]] = static_cast<float>(high);
    }
  } else if (op == "gather") {
    const size_t axis =
        static_cast<size_t>(Normalize((*Attr(a, "axis"))[0], rank));
    const Vec& indices = *iv[1];
    size_t outer = 1, inner = 1;
    for (size_t d = 0; d < axis; ++d) outer *= xl[d];
    for (size_t d = axis + 1; d < rank; ++d) inner *= xl[d];
    const size_t m = indices.size(), dim = xl[axis];
    for (size_t o = 0; o < outer; ++o)
      for (size_t i = 0; i < m; ++i) {
        int64_t at = static_cast<int64_t>(indices[i]);
        if (at < 0) at += static_cast<int64_t>(dim);
        if (at < 0 || at >= static_cast<int64_t>(dim)) continue;
        for (size_t t = 0; t < inner; ++t) {
          (*out)[(o * m + i) * inner + t] =
              x[(o * dim + static_cast<size_t>(at)) * inner + t];
        }
      }
  }
}

// Element data in the program's type <-> the float vectors the reference
// kernels use. Integers wrap like a C++ conversion; fp16 and bf16 round to
// nearest even. fp8 is not evaluated.
bool LoadValue(int type, const char* src, float* v) {
  auto get = [&](auto x) {
    std::memcpy(&x, src, sizeof(x));
    *v = static_cast<float>(x);
    return true;
  };
  switch (type) {
    case kTypeBool:
      *v = *src != 0;
      return true;
    case 3: {
      uint16_t h;
      std::memcpy(&h, src, 2);
      const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
      const float a = e == 0 ? std::ldexp(static_cast<float>(m), -24)
                      : e == 31
                          ? (m ? NAN : INFINITY)
                          : std::ldexp(static_cast<float>(m | 0x400), e - 25);
      *v = (h & 0x8000) ? -a : a;
      return true;
    }
    case kTypeFloat:
      return get(float());
    case 5:
      return get(double());
    case 6:
      return get(uint8_t());
    case 7:
      return get(int8_t());
    case 8:
      return get(uint16_t());
    case 9:
      return get(int16_t());
    case kTypeInt32:
      return get(int32_t());
    case 11:
      return get(int64_t());
    case 12:
      return get(uint32_t());
    case 13:
      return get(uint64_t());
    case 17: {
      uint16_t h;
      std::memcpy(&h, src, 2);
      const uint32_t bits = static_cast<uint32_t>(h) << 16;
      std::memcpy(v, &bits, 4);
      return true;
    }
    default:
      return false;
  }
}

bool StoreValue(int type, float v, char* dst) {
  auto put = [&](auto x) {
    std::memcpy(dst, &x, sizeof(x));
    return true;
  };
  auto wrap = [&](auto x) {
    return put(static_cast<decltype(x)>(static_cast<int64_t>(v)));
  };
  switch (type) {
    case kTypeBool:
      return put(static_cast<uint8_t>(v != 0));
    case 3: {
      const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
      const float a = std::fabs(v);
      if (std::isnan(a)) return put(static_cast<uint16_t>(sign | 0x7e00));
      int e = 0;
      std::frexp(a, &e);
      const float ulp = std::ldexp(1.f, std::max(e - 11, -24));
      const float r =
          std::nearbyint(a / ulp) * ulp;  // exact in fp16 (or a power of two)
      if (r >= 65520.f) return put(static_cast<uint16_t>(sign | 0x7c00));
      if (r < std::ldexp(1.f, -14))
        return put(static_cast<uint16_t>(
            sign | static_cast<uint16_t>(r / std::ldexp(1.f, -24))));
      std::frexp(r, &e);
      const uint32_t mant =
          static_cast<uint32_t>(r / std::ldexp(1.f, e - 11)) - 1024;
      return put(static_cast<uint16_t>(sign | ((e + 14) << 10) | mant));
    }
    case kTypeFloat:
      return put(v);
    case 5:
      return put(static_cast<double>(v));
    case 6:
      return wrap(uint8_t());
    case 7:
      return wrap(int8_t());
    case 8:
      return wrap(uint16_t());
    case 9:
      return wrap(int16_t());
    case kTypeInt32:
      return wrap(int32_t());
    case 11:
      return wrap(int64_t());
    case 12:
      return wrap(uint32_t());
    case 13:
      return put(static_cast<uint64_t>(v));
    case 17: {
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      bits += 0x7fff + ((bits >> 16) & 1);
      return put(static_cast<uint16_t>(bits >> 16));
    }
    default:
      return false;
  }
}

// `v` after a round trip through `type`.
float Representable(int type, float v) {
  char buf[8];
  float r = v;
  return StoreValue(type, v, buf) && LoadValue(type, buf, &r) ? r : v;
}

bool LoadValues(int type, const void* src, size_t n, Vec* out) {
  out->resize(n);
  const size_t size = TypeSize(type);
  for (size_t k = 0; k < n; ++k) {
    if (!LoadValue(type, static_cast<const char*>(src) + k * size, &(*out)[k]))
      return false;
  }
  return true;
}

void StoreValues(int type, const Vec& values, char* dst) {
  const size_t size = TypeSize(type);
  for (size_t k = 0; k < values.size(); ++k)
    StoreValue(type, values[k], dst + k * size);
}

int Evaluate(const Program& p, const ParamMap& params, ArgList* out) {
  if (!p.compiled) return kUnknownError;
  std::vector<std::vector<float>> vals(p.instrs.size());
  for (size_t i = 0; i < p.instrs.size(); ++i) {
    const Instr& in = p.instrs[i];
    const size_t n = in.shape.elements();
    switch (in.kind) {
      case kParam: {
        auto it = params.params.find(in.name);
        if (it == params.params.end() ||
            it->second.shape.lens != in.shape.lens || !it->second.data ||
            !LoadValues(in.shape.type, it->second.data, n, &vals[i])) {
          return kUnknownError;
        }
        break;
      }
      case kLiteral:
        if (!LoadValues(in.shape.type, in.literal.data(), n, &vals[i]))
          return kUnknownError;
        break;
      case kOp: {
        Attrs attrs;
        std::vector<const Shape*> shapes;
        std::vector<const Vec*> data;
        for (int a : in.args) {
          shapes.push_back(&p.instrs[a].shape);
          data.push_back(&vals[a]);
        }
        if (!ParseAttrs(in.attrs, &attrs)) return kUnknownError;
        EvalOp(in.name, attrs, shapes, data, in.shape, &vals[i]);
        break;
      }
      case kReturn:
        for (size_t j = 0; j < in.args.size(); ++j) {
          const int a = in.args[j];
          out->args.emplace_back();
          Argument& arg = out->args.back();
          arg.shape = p.instrs[a].shape;
          if (p.output_params) {
            auto it = params.params.find(OutputParamName(j, in.args.size()));
            if (it == params.params.end() || !it->second.data)
              return kUnknownError;
            arg.data = it->second.data;
            StoreValues(arg.shape.type, vals[a], arg.data);
            continue;
          }
          arg.storage.resize(arg.shape.bytes());
          StoreValues(arg.shape.type, vals[a], arg.storage.data());
          arg.data = arg.storage.data();
        }
        break;
    }
  }
  return kOk;
}

template <class T>
void Put(std::ostream& o, const T& v) {
  o.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
template <class T>
bool Get(std::istream& i, T& v) {
  return static_cast<bool>(i.read(reinterpret_cast<char*>(&v), sizeof(v)));
}
void PutBytes(std::ostream& o, const void* d, uint64_t n) {
  Put<uint64_t>(o, n);
  o.write(static_cast<const char*>(d), static_cast<std::streamsize>(n));
}
bool GetBytes(std::istream& i, std::vector<char>* v) {
  uint64_t n = 0;
  if (!Get(i, n) || n > (1ull << 33)) return false;
  v->resize(n);
  return n == 0 ||
         static_cast<bool>(i.read(v->data(), static_cast<std::streamsize>(n)));
}

constexpr char kMagic[8] = {'M', 'O', 'C', 'K', 'M', 'G', 'X', '2'};

}  // namespace

// Stand-ins for the HIP runtime: Dispatch finds them through the library handle
// like the real ones.
MOCK_EXPORT int hipMalloc(void** p, size_t n) {
  *p = std::malloc(n ? n : 1);
  return *p ? 0 : 2;
}
MOCK_EXPORT int hipFree(void* p) {
  std::free(p);
  return 0;
}
MOCK_EXPORT int hipMemcpy(void* dst, const void* src, size_t n, int) {
  std::memcpy(dst, src, n);
  return 0;
}
MOCK_EXPORT int hipDeviceSynchronize() { return 0; }
// The stream entry points exist unless MIGRAPHX_MOCK_NO_STREAMS is set
// (Dispatch then takes its synchronous path); work runs at once, so a stream is
// only a token.
MOCK_EXPORT int hipStreamCreateWithFlags(void** s, unsigned) {
  if (std::getenv("MIGRAPHX_MOCK_NO_STREAMS")) return 1;
  *s = std::malloc(1);
  return *s ? 0 : 2;
}
MOCK_EXPORT int hipStreamDestroy(void* s) {
  std::free(s);
  return 0;
}
MOCK_EXPORT int hipStreamSynchronize(void*) { return 0; }
MOCK_EXPORT int hipMemcpyAsync(void* dst, const void* src, size_t n, int,
                               void*) {
  std::memcpy(dst, src, n);
  return 0;
}
MOCK_EXPORT int hipMemset(void* p, int v, size_t n) {
  std::memset(p, v, n);
  return 0;
}
MOCK_EXPORT int hipHostMalloc(void** p, size_t n, unsigned) {
  return hipMalloc(p, n);
}
MOCK_EXPORT int hipHostFree(void* p) { return hipFree(p); }

MOCK_EXPORT int mock_migraphx_live_handles() { return g_live.load(); }
MOCK_EXPORT int mock_migraphx_run_count() { return g_runs.load(); }

MOCK_EXPORT int migraphx_shape_create(Shape** out, int type, size_t* lengths,
                                      size_t n) {
  if (!out || !lengths || n == 0 || TypeSize(type) == 0) return kBadParam;
  auto* s = New<Shape>();
  s->type = type;
  s->lens.assign(lengths, lengths + n);
  *out = s;
  return kOk;
}
MOCK_EXPORT int migraphx_shape_destroy(Shape* s) { return Delete(s); }
MOCK_EXPORT int migraphx_shape_bytes(size_t* out, const Shape* s) {
  if (!out || !s) return kBadParam;
  *out = s->bytes();
  return kOk;
}
MOCK_EXPORT int migraphx_shape_standard(bool* out, const Shape* s) {
  if (!out || !s) return kBadParam;
  *out = true;
  return kOk;
}

MOCK_EXPORT int migraphx_argument_create(Argument** out, const Shape* shape,
                                         void* buffer) {
  if (!out || !shape || !buffer) return kBadParam;
  auto* a = New<Argument>();
  a->shape = *shape;
  a->data = static_cast<char*>(buffer);
  *out = a;
  return kOk;
}
MOCK_EXPORT int migraphx_argument_destroy(Argument* a) { return Delete(a); }
MOCK_EXPORT int migraphx_argument_buffer(char** out, const Argument* a) {
  if (!out || !a) return kBadParam;
  *out = a->data;
  return kOk;
}
MOCK_EXPORT int migraphx_argument_shape(const Shape** out, const Argument* a) {
  if (!out || !a) return kBadParam;
  *out = &a->shape;
  return kOk;
}

MOCK_EXPORT int migraphx_program_create(Program** out) {
  if (!out) return kBadParam;
  *out = New<Program>();
  return kOk;
}
MOCK_EXPORT int migraphx_program_destroy(Program* p) { return Delete(p); }
MOCK_EXPORT int migraphx_program_get_main_module(Module** out, Program* p) {
  if (!out || !p) return kBadParam;
  *out = &p->main;  // borrowed, like the real API
  return kOk;
}

MOCK_EXPORT int migraphx_module_add_parameter(InstrRef** out, Module* m,
                                              const char* name,
                                              const Shape* shape) {
  if (!name || !shape) return kBadParam;
  Instr i;
  i.kind = kParam;
  i.name = name;
  i.shape = *shape;
  return AddInstr(m, std::move(i), out);
}
MOCK_EXPORT int migraphx_module_add_literal(InstrRef** out, Module* m,
                                            const Shape* shape,
                                            const char* buffer) {
  if (!shape || !buffer) return kBadParam;
  Instr i;
  i.kind = kLiteral;
  i.shape = *shape;
  i.literal.assign(buffer, buffer + shape->bytes());
  return AddInstr(m, std::move(i), out);
}
MOCK_EXPORT int migraphx_module_add_instruction(InstrRef** out, Module* m,
                                                Operation* op,
                                                InstrList* args) {
  if (!m || !op || !args || args->indices.empty()) return kBadParam;
  const auto& instrs = m->program->instrs;
  Attrs attrs;
  std::vector<const Shape*> shapes;
  for (int a : args->indices) shapes.push_back(&instrs[a].shape);
  Instr i;
  i.kind = kOp;
  i.name = op->name;
  i.attrs = op->attrs;
  i.args = args->indices;
  // Rejects what the real MIGraphX rejects at this point, e.g. element-wise ops
  // on mismatched shapes.
  if (!ParseAttrs(op->attrs, &attrs) ||
      !InferShape(op->name, attrs, shapes, &i.shape))
    return kBadParam;
  return AddInstr(m, std::move(i), out);
}
MOCK_EXPORT int migraphx_module_add_return(InstrRef** out, Module* m,
                                           InstrList* args) {
  if (!args || args->indices.empty()) return kBadParam;
  Instr i;
  i.kind = kReturn;
  i.args = args->indices;
  return AddInstr(m, std::move(i), out);
}

MOCK_EXPORT int migraphx_instruction_destroy(InstrRef* i) { return Delete(i); }
MOCK_EXPORT int migraphx_instructions_create(InstrList** out,
                                             const InstrRef* const* ptr,
                                             size_t n) {
  if (!out || (!ptr && n)) return kBadParam;
  auto* l = New<InstrList>();
  for (size_t k = 0; k < n; ++k) l->indices.push_back(ptr[k]->index);
  *out = l;
  return kOk;
}
MOCK_EXPORT int migraphx_instructions_destroy(InstrList* l) {
  return Delete(l);
}

MOCK_EXPORT int migraphx_operation_create(Operation** out, const char* name,
                                          const char* attributes, ...) {
  if (!out || !name) return kBadParam;
  *out = New<Operation>(Operation{name, attributes ? attributes : ""});
  return kOk;
}
MOCK_EXPORT int migraphx_operation_destroy(Operation* o) { return Delete(o); }

MOCK_EXPORT int migraphx_target_create(Target** out, const char* name) {
  if (!out || !name) return kBadParam;
  *out = New<Target>(Target{name});
  return kOk;
}
MOCK_EXPORT int migraphx_target_destroy(Target* t) { return Delete(t); }

MOCK_EXPORT int migraphx_compile_options_create(CompileOptions** out) {
  if (!out) return kBadParam;
  *out = New<CompileOptions>();
  return kOk;
}
MOCK_EXPORT int migraphx_compile_options_destroy(CompileOptions* o) {
  return Delete(o);
}
MOCK_EXPORT int migraphx_compile_options_set_offload_copy(CompileOptions* o,
                                                          bool v) {
  if (!o) return kBadParam;
  o->offload_copy = v;
  return kOk;
}

MOCK_EXPORT int migraphx_program_compile(Program* p, Target* t,
                                         CompileOptions* o) {
  if (!p || !t || !o) return kBadParam;
  const bool known = t->name == "ref" ||
                     (t->name == "gpu" && std::getenv("MIGRAPHX_MOCK_GPU"));
  if (!known) return kUnknownTarget;
  p->compiled = true;
  p->output_params = t->name == "gpu" && !o->offload_copy;
  p->target = t->name;
  return kOk;
}

MOCK_EXPORT int migraphx_program_get_parameter_shapes(ParamShapes** out,
                                                      Program* p) {
  if (!out || !p) return kBadParam;
  auto* ps = New<ParamShapes>();
  for (const Instr& i : p->instrs) {
    if (i.kind != kParam) continue;
    ps->names.push_back(i.name);
    ps->shapes[i.name] = i.shape;
  }
  if (p->output_params) {
    for (const Instr& i : p->instrs) {
      if (i.kind != kReturn) continue;
      for (size_t j = 0; j < i.args.size(); ++j) {
        const std::string name = OutputParamName(j, i.args.size());
        ps->names.push_back(name);
        ps->shapes[name] = p->instrs[static_cast<size_t>(i.args[j])].shape;
      }
    }
  }
  *out = ps;
  return kOk;
}
MOCK_EXPORT int migraphx_program_parameter_shapes_size(size_t* out,
                                                       ParamShapes* ps) {
  if (!out || !ps) return kBadParam;
  *out = ps->names.size();
  return kOk;
}
MOCK_EXPORT int migraphx_program_parameter_shapes_get(const Shape** out,
                                                      ParamShapes* ps,
                                                      const char* name) {
  if (!out || !ps || !name) return kBadParam;
  auto it = ps->shapes.find(name);
  if (it == ps->shapes.end()) return kBadParam;
  *out = &it->second;
  return kOk;
}
MOCK_EXPORT int migraphx_program_parameter_shapes_names(const char** out,
                                                        ParamShapes* ps) {
  if (!out || !ps) return kBadParam;
  for (size_t i = 0; i < ps->names.size(); ++i) out[i] = ps->names[i].c_str();
  return kOk;
}
MOCK_EXPORT int migraphx_program_parameter_shapes_destroy(ParamShapes* ps) {
  return Delete(ps);
}

MOCK_EXPORT int migraphx_program_get_output_shapes(ShapeList** out,
                                                   Program* p) {
  if (!out || !p) return kBadParam;
  auto* l = New<ShapeList>();
  for (const Instr& i : p->instrs) {
    if (i.kind != kReturn) continue;
    for (int a : i.args) l->shapes.push_back(p->instrs[a].shape);
  }
  *out = l;
  return kOk;
}
MOCK_EXPORT int migraphx_shapes_size(size_t* out, ShapeList* l) {
  if (!out || !l) return kBadParam;
  *out = l->shapes.size();
  return kOk;
}
MOCK_EXPORT int migraphx_shapes_get(const Shape** out, ShapeList* l,
                                    size_t idx) {
  if (!out || !l || idx >= l->shapes.size()) return kBadParam;
  *out = &l->shapes[idx];
  return kOk;
}
MOCK_EXPORT int migraphx_shapes_destroy(ShapeList* l) { return Delete(l); }

MOCK_EXPORT int migraphx_program_parameters_create(ParamMap** out) {
  if (!out) return kBadParam;
  *out = New<ParamMap>();
  return kOk;
}
MOCK_EXPORT int migraphx_program_parameters_add(ParamMap* m, const char* name,
                                                const Argument* a) {
  if (!m || !name || !a) return kBadParam;
  Argument copy;
  copy.shape = a->shape;
  copy.data = a->data;
  m->params[name] = std::move(copy);
  return kOk;
}
MOCK_EXPORT int migraphx_program_parameters_destroy(ParamMap* m) {
  return Delete(m);
}

MOCK_EXPORT int migraphx_program_run(ArgList** out, Program* p,
                                     ParamMap* params) {
  if (!out || !p || !params) return kBadParam;
  auto* result = New<ArgList>();
  const int status = Evaluate(*p, *params, result);
  if (status != kOk) {
    Delete(result);
    return status;
  }
  ++g_runs;
  *out = result;
  return kOk;
}
MOCK_EXPORT int migraphx_program_run_async(ArgList** out, Program* p,
                                           ParamMap* params, void* s,
                                           const char* name) {
  if (!s || !name || std::strcmp(name, "ihipStream_t") != 0) return kBadParam;
  const int status = migraphx_program_run(out, p, params);
  if (status == kOk) ++g_async_runs;
  return status;
}
MOCK_EXPORT int mock_migraphx_async_run_count() { return g_async_runs.load(); }
MOCK_EXPORT int migraphx_arguments_size(size_t* out, ArgList* l) {
  if (!out || !l) return kBadParam;
  *out = l->args.size();
  return kOk;
}
MOCK_EXPORT int migraphx_arguments_get(const Argument** out, ArgList* l,
                                       size_t idx) {
  if (!out || !l || idx >= l->args.size()) return kBadParam;
  *out = &l->args[idx];
  return kOk;
}
MOCK_EXPORT int migraphx_arguments_destroy(ArgList* l) { return Delete(l); }

MOCK_EXPORT int migraphx_file_options_create(FileOptions** out) {
  if (!out) return kBadParam;
  *out = New<FileOptions>();
  return kOk;
}
MOCK_EXPORT int migraphx_file_options_destroy(FileOptions* o) {
  return Delete(o);
}

MOCK_EXPORT int migraphx_save(Program* p, const char* name, FileOptions* o) {
  if (!p || !name || !o) return kBadParam;
  std::ofstream f(name, std::ios::binary | std::ios::trunc);
  if (!f) return kBadParam;
  f.write(kMagic, sizeof(kMagic));
  Put<uint8_t>(f, static_cast<uint8_t>(p->compiled | (p->output_params << 1)));
  PutBytes(f, p->target.data(), p->target.size());
  Put<uint64_t>(f, p->instrs.size());
  for (const Instr& i : p->instrs) {
    Put<int32_t>(f, i.kind);
    PutBytes(f, i.name.data(), i.name.size());
    PutBytes(f, i.attrs.data(), i.attrs.size());
    Put<int32_t>(f, i.shape.type);
    PutBytes(f, i.shape.lens.data(), i.shape.lens.size() * sizeof(size_t));
    PutBytes(f, i.literal.data(), i.literal.size());
    PutBytes(f, i.args.data(), i.args.size() * sizeof(int));
  }
  return f ? kOk : kUnknownError;
}

MOCK_EXPORT int migraphx_load(Program** out, const char* name, FileOptions* o) {
  if (!out || !name || !o) return kBadParam;
  std::ifstream f(name, std::ios::binary);
  char magic[8];
  uint8_t compiled = 0;
  uint64_t count = 0;
  std::vector<char> bytes;
  if (!f || !f.read(magic, sizeof(magic)) ||
      std::memcmp(magic, kMagic, sizeof(magic)) != 0 || !Get(f, compiled) ||
      !GetBytes(f, &bytes) || !Get(f, count) || count > (1u << 20)) {
    return kBadParam;
  }
  auto* p = New<Program>();
  p->compiled = compiled & 1;
  p->output_params = (compiled & 2) != 0;
  p->target.assign(bytes.begin(), bytes.end());
  for (uint64_t k = 0; k < count; ++k) {
    Instr i;
    int32_t kind = 0, type = 0;
    std::vector<char> name_bytes, attr_bytes, lens, args;
    if (!Get(f, kind) || !GetBytes(f, &name_bytes) ||
        !GetBytes(f, &attr_bytes) || !Get(f, type) || !GetBytes(f, &lens) ||
        !GetBytes(f, &i.literal) || !GetBytes(f, &args) ||
        lens.size() % sizeof(size_t) || args.size() % sizeof(int)) {
      Delete(p);
      return kBadParam;
    }
    i.kind = kind;
    i.name.assign(name_bytes.begin(), name_bytes.end());
    i.attrs.assign(attr_bytes.begin(), attr_bytes.end());
    i.shape.type = type;
    i.shape.lens.resize(lens.size() / sizeof(size_t));
    if (!lens.empty())
      std::memcpy(i.shape.lens.data(), lens.data(), lens.size());
    i.args.resize(args.size() / sizeof(int));
    if (!args.empty()) std::memcpy(i.args.data(), args.data(), args.size());
    for (int a : i.args) {
      if (a < 0 || static_cast<size_t>(a) >= p->instrs.size()) {
        Delete(p);
        return kBadParam;
      }
    }
    p->instrs.push_back(std::move(i));
  }
  *out = p;
  return kOk;
}
